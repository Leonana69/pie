//! The pictures a request is drawn in the look of (`look`): an IP-Adapter's.
//!
//! A model that holds one states it (its meta's `look`): how a picture is
//! sized for its image encoder (`image`, as [`compat::look`] reads it), the
//! `rows` it makes of one, `width` wide, the `most` pictures it reads at
//! once, and the ways it `reads` one, each how strongly every attention block
//! of the denoiser reads its rows. Its `look` reading turns a picture into
//! those rows, `look`, and into those no picture makes, `unseen`, which a
//! guided picture's unconditional reads in their place. They are bound to a
//! lane of the `denoise` stream `look` in every group: each picture's rows
//! after the one's before it, each row at its picture's strength in each
//! block (`look_strength`).

use std::collections::BTreeMap;

use compat::ApiError;
use compat::images::{ImageRequest, Reads};
use inferlet::latent::prelude::*;
use inferlet::media::Frames;
use serde_json::Value;

use crate::{Failed, lane, on, reference, sampler};

/// The reading that sees a picture, the stream its rows are read in, and
/// the input they are bound as.
const LOOK: &str = "look";

fn refused(why: impl Into<String>) -> ApiError {
    ApiError::openai(why, Some(LOOK))
}

/// What a model states of the pictures it is drawn in the look of.
#[derive(Debug, PartialEq)]
struct Stated {
    rows: u32,
    width: u32,
    most: usize,
    /// How strongly each block reads a row, by the way it is read.
    reads: BTreeMap<String, Vec<f32>>,
}

impl Stated {
    /// `meta`'s `look`; `None` where it states none.
    fn of(meta: &Value) -> std::result::Result<Option<Stated>, String> {
        let Some(look) = meta.get(LOOK) else {
            return Ok(None);
        };
        let count = |key: &str| {
            (look.get(key).and_then(Value::as_u64))
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("the model's `look.{key}` is a count"))
        };
        let reads = (look.get("reads").and_then(Value::as_object))
            .ok_or("the model's `look` states no `reads`")?;
        let reads = (reads.iter())
            .map(|(name, blocks)| {
                let blocks: Option<Vec<f32>> = (blocks.as_array())
                    .and_then(|b| b.iter().map(|v| v.as_f64().map(|v| v as f32)).collect());
                let blocks = (blocks.filter(|b| !b.is_empty())).ok_or_else(|| {
                    format!("the model's `look.reads.{name}` is a list of numbers")
                })?;
                Ok((name.clone(), blocks))
            })
            .collect::<std::result::Result<_, String>>()?;
        Ok(Some(Stated {
            rows: count("rows")?,
            width: count("width")?,
            most: count("most")? as usize,
            reads,
        }))
    }
}

/// What the rows of pictures read `asked` ways (each its blocks, and its
/// strength) are bound with: a row a line, a block a column.
fn strengths(asked: &[(&[f32], f32)], rows: u32) -> Vec<f32> {
    (asked.iter())
        .flat_map(|(blocks, strength)| {
            (0..rows).flat_map(move |_| blocks.iter().map(move |block| block * strength))
        })
        .collect()
}

/// The pictures a request is drawn in the look of, sized for the encoder.
pub struct Opened {
    frames: Vec<Frames>,
    stated: Stated,
    strengths: Vec<f32>,
}

/// The pictures `req` is drawn in the look of; `None` where it names none. A
/// model that holds no look refuses them before any is fetched.
pub async fn open(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
) -> std::result::Result<Option<Opened>, Failed> {
    if req.looks.is_empty() {
        return Ok(None);
    }
    let meta = inferlet::meta::meta_value()?;
    let stated = Stated::of(&meta)?.ok_or_else(|| {
        refused(
            "this model reads no picture's look: it holds no IP-Adapter (`ztensor import --look` \
             lays one beside it)",
        )
    })?;
    if req.looks.len() > stated.most {
        let (asked, most) = (req.looks.len(), stated.most);
        let why = format!("`look` names {asked} pictures, and this model reads {most} at most");
        return Err(refused(why).into());
    }
    let sized = compat::look::Look::of_meta(&meta[LOOK])?;
    let (mut frames, mut asked) = (Vec::new(), Vec::new());
    for look in &req.looks {
        let reads = match look.reads {
            Reads::All => "all",
            Reads::Style => "style",
        };
        let blocks = (stated.reads.get(reads))
            .ok_or_else(|| refused(format!("this model reads no picture's `{reads}`")))?;
        asked.push((blocks.as_slice(), look.strength));
        let bytes = (reference::fetched(&look.picture, body).await)
            .map_err(refused)?
            .bytes();
        frames.push(sized.frames(&bytes).map_err(refused)?);
    }
    let strengths = strengths(&asked, stated.rows);
    Ok(Some(Opened {
        frames,
        stated,
        strengths,
    }))
}

impl Opened {
    pub fn pictures(&self) -> usize {
        self.frames.len()
    }

    /// Adds the pictures' rows to what each group's prompt made (`made`: a
    /// picture's group, then under `cfg` its unconditional's), and the lane
    /// that reads them to `streams`.
    pub async fn read(
        &self,
        pipe: &Pipeline,
        streams: &mut Vec<sampler::Stream>,
        made: &mut [BTreeMap<String, Channel>],
        cfg: bool,
    ) -> std::result::Result<(), Failed> {
        let Stated { rows, width, .. } = self.stated;
        let (mut looks, mut unseen) = (Vec::new(), Vec::new());
        for picture in &self.frames {
            let [of_it, of_none] = seen(pipe, picture, rows * width).await?;
            looks.extend(of_it);
            unseen.extend(of_none);
        }
        let lines = rows * self.frames.len() as u32;
        let blocks = self.strengths.len() as u32 / lines;
        let looks = Channel::from_shaped([lines, width], looks);
        let unseen = Channel::from_shaped([lines, width], unseen);
        let strengths = Channel::from_shaped([lines, blocks], self.strengths.clone());
        for (g, inputs) in made.iter_mut().enumerate() {
            let guiding = cfg && g % 2 == 1;
            inputs.insert(LOOK.into(), if guiding { unseen } else { looks });
            inputs.insert("look_strength".into(), strengths);
        }
        streams.push(sampler::Stream {
            name: LOOK.into(),
            decl: lane("denoise", LOOK)?,
            sample: None,
            given: Vec::new(),
            switches: Vec::new(),
        });
        Ok(())
    }
}

/// The rows of `picture`, side by side, and those no picture makes.
async fn seen(
    pipe: &Pipeline,
    picture: &Frames,
    wide: u32,
) -> std::result::Result<[Vec<f32>; 2], Failed> {
    let pixels = Channel::seeded([1, picture.height(), picture.width(), 3], dtype::f32);
    pixels.set_frames(picture)?;
    let pass = ForwardPass::new();
    on(&pass, 0, LOOK, "latents")?;
    pass.input(0, "pixels", &pixels)?;
    pass.readout(&Channel::from([0u32]))?;
    let out = ["look", "unseen"].map(|name| (name, Channel::new([1, wide], dtype::f32)));
    pass.epilogue(move || {
        for (name, ch) in out {
            ch.put(intrinsics::output_rows(0, name, 1));
        }
    });
    pass.submit(pipe)?;
    let [(_, look), (_, unseen)] = out;
    Ok([look.take_host().await?, unseen.take_host().await?])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_picture_s_rows_are_each_at_its_strength_in_each_block() {
        let (all, style) = ([1.0, 1.0, 1.0], [0.0, 1.0, 0.0]);
        let bound = strengths(&[(&all, 0.5), (&style, 2.0)], 2);
        let want = [
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            [0.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ];
        assert_eq!(bound, want.concat());
    }

    #[test]
    fn a_model_states_the_ways_it_reads_a_picture() {
        assert_eq!(Stated::of(&json!({})), Ok(None));
        let mut meta = json!({"look": {
            "rows": 4, "width": 2048, "most": 4, "reads": {"all": [1, 1], "style": [0, 1]},
        }});
        let stated = Stated::of(&meta).unwrap().unwrap();
        assert_eq!((stated.rows, stated.width, stated.most), (4, 2048, 4));
        assert_eq!(stated.reads["style"], [0.0, 1.0]);
        meta["look"]["reads"]["style"] = json!([]);
        let why = Stated::of(&meta).unwrap_err();
        assert!(why.contains("look.reads.style"), "{why}");
    }
}

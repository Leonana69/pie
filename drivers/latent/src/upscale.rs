//! A finished picture made larger (`upscale` of a request): by an ESRGAN laid
//! in the slot of the model that is of its depth, one of the files the
//! deployment reads its LoRAs from. It reads the picture's pixels alone, so no
//! prompt is read and nothing is drawn.
//!
//! The model states them (its meta's `upscale`): the `slots`, by the value of
//! the switch `upscaler` each is read by, how many times as large a side
//! (`scale`) they make a picture, and the most a side (`tile`) of what a pass
//! reads, neighbours sharing `shared` pixels of it. A picture is read a tile
//! at a time and each blended into those before it ([`restore::Band`]), so the
//! card holds a tile, whatever the picture's size. One asked for at half the
//! scale has each tile shrunk to it before.

use compat::ApiError;
use compat::images::ImageRequest;
use inferlet::latent::prelude::*;
use inferlet::media::{Filter, Frames};
use serde_json::Value;

use crate::restore::{Band, tile_positions};
use crate::{Failed, on, reference};

/// The reading, and the key a request asks by.
const UPSCALE: &str = "upscale";

/// The most pixels a picture is made: what a PNG of it and the bands of it
/// this guest holds stay within.
const MOST: u64 = 8192 * 8192;

fn refused(why: impl Into<String>) -> ApiError {
    ApiError::openai(why, Some(UPSCALE))
}

/// What a model states of the upscalers it holds.
#[derive(Debug, PartialEq)]
struct Stated {
    /// Each slot, and the switch's value it is read by.
    slots: Vec<(String, String)>,
    scale: u32,
    tile: u32,
    shared: u32,
}

impl Stated {
    /// `meta`'s `upscale`; `None` where it states none.
    fn of(meta: &Value) -> std::result::Result<Option<Stated>, String> {
        let Some(at) = meta.get(UPSCALE) else {
            return Ok(None);
        };
        let count = |key: &str| {
            (at.get(key).and_then(Value::as_u64))
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("the model's `upscale` states no `{key}`"))
        };
        let slots: Vec<(String, String)> = (at["slots"].as_object().into_iter().flatten())
            .filter_map(|(name, slot)| Some((slot.as_str()?.to_string(), name.clone())))
            .collect();
        let stated = Stated {
            slots,
            scale: count("scale")?,
            tile: count("tile")?,
            shared: count("shared")?,
        };
        if stated.slots.is_empty() || stated.shared >= stated.tile {
            return Err(format!("the model's `upscale` is unreadable: {at}"));
        }
        Ok(Some(stated))
    }

    /// Lays the upscaler `name` in the slot of its depth, and answers the
    /// switch's value that slot is read by. Which it is of no request says: a
    /// slot a file does not fit refuses it, and leaves it to the next.
    fn lay(&self, name: &str) -> std::result::Result<&str, ApiError> {
        let mut why = None;
        for (slot, value) in &self.slots {
            let fill = inferlet::loras::Fill {
                slot: slot.clone(),
                name: name.to_string(),
                kind: None,
            };
            match crate::with_loras(&[], &[fill]) {
                Ok(()) => return Ok(value),
                Err(refusal) => why = why.or(Some(refusal)),
            }
        }
        Err(why.unwrap_or_else(|| refused("this model holds no upscaler")))
    }
}

/// A tile submitted and not yet read: its cell (row, column) and its pixels,
/// as they were and larger.
struct Submitted {
    cell: (usize, usize),
    pixels: Channel,
    larger: Channel,
}

/// The one picture of `req`, larger as its `upscale` asks: its PNG and size.
pub async fn draw(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
) -> std::result::Result<(Vec<u8>, (u32, u32)), Failed> {
    let asked = req
        .upscale
        .as_ref()
        .ok_or("the request asks no `upscale`")?;
    let stated = Stated::of(&inferlet::meta::meta_value()?)?.ok_or_else(|| {
        refused(
            "this model makes no picture larger: it is served for no upscaler (`-a upscaler=1`)",
        )
    })?;
    if asked.scale > stated.scale || !stated.scale.is_multiple_of(asked.scale) {
        let why = format!(
            "`upscale` makes a picture at most {} times as large",
            stated.scale
        );
        return Err(refused(why).into());
    }
    let picture = reference::picture(0, &req.references[0], body).await?;
    let (width, height) = (picture.width(), picture.height());
    let (tw, th) = (width * asked.scale, height * asked.scale);
    if u64::from(tw) * u64::from(th) > MOST {
        let why = format!(
            "a {width}x{height} picture {} times as large is {tw}x{th}: one of {} million pixels \
             is the most made here",
            asked.scale,
            MOST / 1_000_000
        );
        return Err(refused(why).into());
    }
    let value = stated.lay(&asked.name)?;
    let source: Vec<u8> = (picture.encode(inferlet::frames::ImageFormat::RawRgb8, None)?).bytes();

    let (tile_h, tile_w) = (stated.tile.min(height), stated.tile.min(width));
    let stride = stated.tile - stated.shared;
    let (tops, lefts) = (
        tile_positions(height, stated.tile, stride),
        tile_positions(width, stated.tile, stride),
    );
    let cells: Vec<(usize, usize)> = (0..tops.len())
        .flat_map(|r| (0..lefts.len()).map(move |col| (r, col)))
        .collect();
    let (large_h, large_w) = (tile_h * stated.scale, tile_w * stated.scale);
    let (out_h, out_w) = (tile_h * asked.scale, tile_w * asked.scale);
    let mut out = vec![0u8; (tw * th * 3) as usize];
    let mut band = Band::new(out_h, tw).rounding();
    let pipe = Pipeline::new();
    // (each tile is submitted before the one ahead of it is read, so that this
    // host's work runs beside the card's)
    let mut ahead: Option<Submitted> = None;
    for next in cells.iter().map(Some).chain([None]) {
        let submitted = match next {
            Some(&(r, col)) => {
                let mut cut = Vec::with_capacity((tile_h * tile_w * 3) as usize);
                for y in tops[r]..tops[r] + tile_h {
                    let from = ((y * width + lefts[col]) * 3) as usize;
                    let row = &source[from..from + (tile_w * 3) as usize];
                    cut.extend(row.iter().map(|&b| f32::from(b) / 127.5 - 1.0));
                }
                let pixels = Channel::from_shaped([1, tile_h, tile_w, 3], cut);
                let larger = submit(&pipe, value, pixels, [large_h, large_w])?;
                Some(Submitted {
                    cell: (r, col),
                    pixels,
                    larger,
                })
            }
            None => None,
        };
        if let Some(done) = ahead.take() {
            let (r, col) = done.cell;
            let mut values: Vec<f32> = done.larger.take_host().await?;
            done.pixels.release();
            done.larger.release();
            if asked.scale != stated.scale {
                let bytes: Vec<u8> = (values.iter())
                    .map(|v| ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8)
                    .collect();
                let shrunk = Frames::from_rgb8(&bytes, large_w, large_h, 1, 24.0)?
                    .resize(out_w, out_h, Filter::Lanczos)?
                    .encode(inferlet::frames::ImageFormat::RawRgb8, None)?;
                values = (shrunk.bytes().iter())
                    .map(|&b| f32::from(b) / 127.5 - 1.0)
                    .collect();
            }
            // (a row's first tile: every tile above it is in the band)
            if col == 0 {
                band.settle(tops[r] * asked.scale, &mut out, [th, tw]);
            }
            band.add(
                &values,
                [out_h, out_w],
                [tops[r] * asked.scale, lefts[col] * asked.scale],
                [
                    (r == 0, r + 1 == tops.len()),
                    (col == 0, col + 1 == lefts.len()),
                ],
            );
        }
        ahead = submitted;
    }
    band.settle(u32::MAX, &mut out, [th, tw]);
    pipe.close();
    let png = Frames::from_rgb8(&out, tw, th, 1, 24.0)?
        .encode(inferlet::frames::ImageFormat::Png, None)?
        .bytes();
    Ok((png, (tw, th)))
}

/// One tile's pass: `pixels` read by the upscaler `value` names, into
/// `[height, width]` of them.
fn submit(
    pipe: &Pipeline,
    value: &str,
    pixels: Channel,
    [height, width]: [u32; 2],
) -> std::result::Result<Channel, Failed> {
    let pass = ForwardPass::new();
    on(&pass, 0, UPSCALE, "latents")?;
    pass.switch(0, "upscaler", value)?;
    pass.input(0, "pixels", &pixels)?;
    let larger = Channel::new([1, height, width, 3], dtype::f32);
    pass.epilogue(move || {
        larger.put(reshape(
            intrinsics::output_rows(0, "pixels", height * width),
            [1, height, width, 3],
        ));
    });
    pass.submit(pipe)?;
    Ok(larger)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_model_states_the_upscalers_it_holds() {
        assert_eq!(Stated::of(&json!({})), Ok(None));
        let mut meta = json!({"upscale": {
            "slots": {"deep": "upscaler.deep"}, "scale": 4, "tile": 288, "shared": 32,
        }});
        let want = Stated {
            slots: vec![("upscaler.deep".into(), "deep".into())],
            scale: 4,
            tile: 288,
            shared: 32,
        };
        assert_eq!(Stated::of(&meta), Ok(Some(want)));
        meta["upscale"]["shared"] = json!(288);
        assert!(Stated::of(&meta).is_err());
        meta["upscale"]["scale"] = json!(null);
        assert!(Stated::of(&meta).unwrap_err().contains("`scale`"));
    }
}

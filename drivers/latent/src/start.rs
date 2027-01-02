//! A drawing that starts from what a request sends, an edit's picture, a clip
//! or a sound: its latent, noised as far as the request's `strength` says, where a
//! drawing of the prompt alone starts from noise, and the steps past there;
//! under an edit's `mask`, what it does not cover is laid back after every step,
//! and its own pixels over the picture drawn, as a VAE gives none back exactly.
//! A mask that is transparent by degrees is read softly: each latent is let go at a
//! step of its own, the clearer the earlier, so that new and old meet in one
//! picture, not in a seam.
//!
//! A model states it (`sampling.from_picture`, `sampling.from_clip`,
//! `sampling.from_sound`): the `strength` a request naming none is drawn at, and whether the steps a
//! fraction of them comes to round `up` or `down`, as its release's pipeline
//! counts them, or are begun where it falls, `exact`. Where the model reads references too, an edit's pictures are
//! those unless it names a `strength`; one whose release does both at once
//! states `reference`: under a `mask` the first picture is drawn over and
//! read, beside any others; a `strength` alone draws over its one picture.

use compat::error::ApiError;
use compat::images::ImageRequest;
use inferlet::frames::ImageFormat;
use inferlet::lane::{Clip, Held, Lane};
use inferlet::latent::prelude::*;
use inferlet::media::{Clip as Sent, Filter, Frames};
use serde_json::Value;

use crate::audio::AudioRequest;
use crate::video::{FrameGrid, VideoRequest};
use crate::{Failed, lane, on, reference, tile};

/// How much of what a drawing starts from is drawn anew: a fraction of its
/// steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Over {
    strength: f64,
    steps: Steps,
}

/// What becomes of a strength that falls between two steps.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Steps {
    /// The step before it runs too, whole.
    Up,
    /// Only the steps after it run.
    Down,
    /// The first step begins where it falls ([`SamplingSchedule::begun`]): of
    /// a few steps alone, whole ones are strengths far apart.
    Exact,
}

/// The picture a drawing starts from, its mask, and how much is drawn anew.
pub struct From {
    pub picture: Frames,
    pub over: Over,
    mask: Option<Frames>,
    /// Whether the model reads the edit's pictures too, this one the first.
    pub read: bool,
}

/// The start `req` asks of the model of `meta`, which `reads` references or
/// does not: `None` for a request whose pictures are references, or none.
pub async fn asked(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
    meta: &Value,
    reads: bool,
) -> std::result::Result<Option<From>, Failed> {
    let stated = meta.pointer("/sampling/from_picture");
    let Some(over) = chosen(req, stated, reads)? else {
        return Ok(None);
    };
    let picture = reference::picture(0, &req.references[0], body).await?;
    let mask = match &req.mask {
        None => None,
        Some(mask) => Some(
            (reference::decoded(mask, body, true).await)
                .map_err(|why| ApiError::openai(format!("the mask: {why}"), Some("mask")))?,
        ),
    };
    Ok(Some(From {
        picture,
        over,
        mask,
        read: req.mask.is_some() && stated.is_some_and(both),
    }))
}

/// Whether a model reads as a reference the picture it draws over.
fn both(stated: &Value) -> bool {
    stated.get("reference").and_then(Value::as_bool) == Some(true)
}

/// Whether `req` starts from its picture, and how much of it is drawn anew, by
/// what the model states (`stated`).
fn chosen(
    req: &ImageRequest,
    stated: Option<&Value>,
    reads: bool,
) -> std::result::Result<Option<Over>, Failed> {
    let refused = |why: &str, param| Err(ApiError::openai(why, Some(param)).into());
    let named = if req.strength.is_some() {
        "strength"
    } else {
        "mask"
    };
    let asks = req.strength.is_some() || req.mask.is_some();
    if req.references.is_empty() {
        return match asks {
            true => refused(
                &format!("`{named}` is an edit's: send the picture it is drawn over"),
                named,
            ),
            false => Ok(None),
        };
    }
    let Some(stated) = stated else {
        return match asks {
            true => refused(
                &format!("this model draws over no picture: `{named}` is not served"),
                named,
            ),
            false => Ok(None),
        };
    };
    if both(stated) && req.mask.is_some() {
        return Ok(Some(Over::of(stated, req.strength)?));
    }
    if reads && req.strength.is_none() {
        return match asks {
            true => refused(
                "this model reads a picture as a reference, whole: name a `strength` to draw \
                 over it under a `mask`",
                "mask",
            ),
            false => Ok(None),
        };
    }
    if req.references.len() > 1 {
        return refused(
            "a drawing starts from one picture: send one `image`",
            "image",
        );
    }
    Ok(Some(Over::of(stated, req.strength)?))
}

impl Over {
    /// What a model states (`stated`, its `strength` and how its `steps`
    /// round), at the `strength` a request names.
    fn of(stated: &Value, strength: Option<f64>) -> std::result::Result<Over, String> {
        let own = (stated.get("strength").and_then(Value::as_f64))
            .ok_or("what a drawing starts from states its `strength`, a number (`sampling`)")?;
        let steps = match stated.get("steps").and_then(Value::as_str) {
            Some("up") => Steps::Up,
            Some("down") => Steps::Down,
            Some("exact") => Steps::Exact,
            _ => {
                let why = "the `steps` of a drawing's start round `up` or `down`, or are `exact`";
                return Err(why.into());
            }
        };
        Ok(Over {
            strength: strength.unwrap_or(own),
            steps,
        })
    }

    /// What is left of `sched` from where its strength begins.
    pub fn begun(&self, sched: &SamplingSchedule) -> std::result::Result<SamplingSchedule, Failed> {
        let steps = sched.steps();
        let up = match self.steps {
            Steps::Up => true,
            Steps::Down => false,
            Steps::Exact => {
                let trained = TrainedSigmas::of(&inferlet::model::meta_value()?)?;
                let strength = self.strength as f32;
                let run = ((steps as f32 * strength).round() as u32).clamp(1, steps.max(1));
                return Ok(sched.begun(run, strength, trained.as_ref()));
            }
        };
        let left_out = skipped(steps, self.strength, up).ok_or_else(|| {
            ApiError::openai(
                format!(
                    "`strength` {} of {steps} steps is none: name a larger one, or more `steps`",
                    self.strength
                ),
                Some("strength"),
            )
        })?;
        Ok(sched.skip(left_out))
    }
}

impl From {
    /// The picture at the size drawn, stretched to it.
    pub fn sized(&self, width: u32, height: u32) -> std::result::Result<Frames, String> {
        stretched(&self.picture, width, height)
    }

    /// The picture and its mask at the size drawn, stretched to it.
    pub fn laid(&self, width: u32, height: u32) -> std::result::Result<Laid, Failed> {
        let (clear, soft) = match &self.mask {
            None => (None, false),
            Some(mask) => (
                Some(clear(&stretched(mask, width, height)?)?),
                clear(mask)?.iter().any(|clear| (1..255).contains(clear)),
            ),
        };
        Ok(Laid {
            picture: self.sized(width, height)?,
            clear,
            soft,
        })
    }
}

/// How far each pixel of `mask` is transparent, 255 wholly: what shows of a
/// fill behind it is what its alpha lets through.
fn clear(mask: &Frames) -> std::result::Result<Vec<u8>, String> {
    let (white, black) = (
        rgb(&mask.over((255, 255, 255)))?,
        rgb(&mask.over((0, 0, 0)))?,
    );
    let reds = |of: Vec<u8>| of.into_iter().step_by(3);
    Ok((reds(white).zip(reds(black)))
        .map(|(white, black)| white.saturating_sub(black))
        .collect())
}

fn rgb(picture: &Frames) -> std::result::Result<Vec<u8>, String> {
    Ok(picture.encode(ImageFormat::RawRgb8, None)?.bytes())
}

/// What a drawing starts from, at the size drawn.
pub struct Laid {
    pub picture: Frames,
    /// How far each pixel of its mask is transparent ([`clear`]).
    clear: Option<Vec<u8>>,
    /// Whether the mask sent is transparent by degrees, and read so.
    soft: bool,
}

impl Laid {
    /// The mask as `[height * width, 1]` latents of `sc` pixels a side: 1
    /// where the cell is drawn anew, 0 where the picture stays, and between
    /// them how much of the steps a soft mask draws it in; a 400 where it
    /// stays everywhere.
    pub fn covered(&self, sc: u32) -> std::result::Result<Option<Channel>, Failed> {
        let Some(clear) = &self.clear else {
            return Ok(None);
        };
        let read = if self.soft { graded } else { cells };
        let drawn = read(clear, self.picture.width(), sc);
        if drawn.iter().all(|&drawn| drawn == 0.0) {
            return Err(ApiError::openai(
                "the mask is opaque: its transparent pixels are where the picture is drawn anew",
                Some("mask"),
            )
            .into());
        }
        Ok(Some(Channel::from_shaped([drawn.len() as u32, 1], drawn)))
    }

    /// The picture `drawn`, with the pixels its mask keeps laid over it.
    pub fn kept_over(&self, drawn: Frames) -> std::result::Result<Frames, String> {
        let Some(clear) = &self.clear else {
            return Ok(drawn);
        };
        let (width, height) = (drawn.width(), drawn.height());
        let (kept, rgb) = (rgb(&self.picture)?, rgb(&drawn)?);
        let whole = if self.soft {
            // (where it is clear by less than a quarter the drawing has
            // changed little: no two pictures are seen through each other)
            let most: Vec<u8> = clear.iter().map(|&clear| clear.saturating_mul(4)).collect();
            laid_over(&kept, &rgb, &most)
        } else {
            let whole: Vec<u8> = (clear.iter())
                .map(|&clear| if clear > 127 { 255 } else { 0 })
                .collect();
            laid_over(&kept, &rgb, &whole)
        };
        Frames::from_rgb8(&whole, width, height, 1, drawn.fps())
    }
}

/// A mask's latents, row by row, of its `clear` pixels, `width` a row and
/// `sc` a side of a latent: 1 where the pixel at the cell's corner is
/// transparent, 0 elsewhere.
fn cells(clear: &[u8], width: u32, sc: u32) -> Vec<f32> {
    let sc = sc as usize;
    (clear.chunks(width as usize).step_by(sc))
        .flat_map(|row| row.iter().step_by(sc))
        .map(|&clear| f32::from(u8::from(clear > 127)))
        .collect()
}

/// As [`cells`], how far the pixels of each cell are transparent, on average.
fn graded(clear: &[u8], width: u32, sc: u32) -> Vec<f32> {
    let (width, sc) = (width as usize, sc as usize);
    let across = width / sc;
    let mut sums = vec![0u32; clear.len() / width / sc * across];
    for (i, &clear) in clear.iter().enumerate() {
        sums[i / width / sc * across + i % width / sc] += u32::from(clear);
    }
    let whole = (sc * sc * 255) as f32;
    sums.into_iter().map(|sum| sum as f32 / whole).collect()
}

/// RGB8 `drawn` over `kept` as far as each pixel is `clear`: their own bytes
/// where it is wholly, or not at all.
fn laid_over(kept: &[u8], drawn: &[u8], clear: &[u8]) -> Vec<u8> {
    let mix = |kept: u8, drawn: u8, by: u32| {
        ((u32::from(kept) * (255 - by) + u32::from(drawn) * by + 127) / 255) as u8
    };
    (kept.as_chunks::<3>().0.iter())
        .zip(drawn.as_chunks::<3>().0)
        .zip(clear)
        .flat_map(|((kept, drawn), &by)| [0, 1, 2].map(|c| mix(kept[c], drawn[c], by.into())))
        .collect()
}

fn stretched(picture: &Frames, width: u32, height: u32) -> std::result::Result<Frames, String> {
    picture.resize(width, height, Filter::Lanczos)
}

/// The steps `strength` leaves out of `steps`, as diffusers counts them: its
/// flow pipelines `int(steps - min(steps * strength, steps))`, its Stable
/// Diffusion and SDXL ones `steps - int(steps * strength)`. `None` where no
/// step is left.
fn skipped(steps: u32, strength: f64, up: bool) -> Option<usize> {
    let run = (f64::from(steps) * strength).min(f64::from(steps));
    let left_out = if up {
        (f64::from(steps) - run) as u32
    } else {
        steps - run as u32
    };
    (left_out < steps).then_some(left_out as usize)
}

/// The frames `range` of `frames`.
fn part(frames: &Frames, range: std::ops::Range<u32>) -> std::result::Result<Frames, String> {
    let part = range.map(|i| frames.frame(i));
    let part = part.collect::<std::result::Result<Vec<_>, _>>()?;
    Frames::concat(&part.iter().collect::<Vec<_>>())
}

/// The clip a drawing starts from, and how much is drawn anew.
pub struct Reel {
    pub clip: Sent,
    pub over: Over,
}

impl Reel {
    /// The clip `req` starts from, decoded, over the model of `meta`.
    pub async fn asked(
        req: &VideoRequest,
        meta: &Value,
    ) -> std::result::Result<Option<Reel>, Failed> {
        let refused = |why: String, param| ApiError::openai(why, Some(param));
        let Some(clip) = &req.video else {
            return match req.strength {
                Some(_) => Err(refused(
                    "`strength` is of a clip drawn over: send it as `video`".into(),
                    "strength",
                )
                .into()),
                None => Ok(None),
            };
        };
        let stated = meta.pointer("/sampling/from_clip").ok_or_else(|| {
            refused(
                "this model draws over no clip: `video` is not served".into(),
                "video",
            )
        })?;
        let over = Over::of(stated, req.strength)?;
        let none = inferlet::serve::Blob::from_bytes(&[], "");
        let bytes = reference::fetched(clip, &none).await;
        let clip = bytes.and_then(|bytes| Sent::open(&bytes));
        let clip = clip.map_err(|why| refused(format!("the video: {why}"), "video"))?;
        Ok(Some(Reel { clip, over }))
    }

    /// Its first `count` frames, at `width` x `height`.
    fn opening(
        &self,
        count: u32,
        (width, height): (u32, u32),
    ) -> std::result::Result<Frames, String> {
        let at: Vec<u32> = (0..count).collect();
        self.clip.frames(&at, width, height, Filter::Lanczos)
    }

    /// Its first frames as the latent `[frames, height, width, channels]`,
    /// `sc` pixels a side of one, by the model's `vae.encode`: a latent frame
    /// a pass over the state its lane keeps, or, of one that keeps none, in
    /// the runs its decode is read in.
    pub async fn encoded(
        &self,
        pipe: &Pipeline,
        grid: FrameGrid,
        lat: [u32; 4],
        sc: u32,
    ) -> std::result::Result<Channel, Failed> {
        if (grid.first_latents, grid.latent_period) != (1, 1) {
            return Err("a clip is encoded a latent frame a period of its frames".into());
        }
        let vae = lane("vae.encode", "latents")?;
        if vae.state {
            self.by_frame(pipe, grid, lat, sc)
        } else {
            self.by_runs(pipe, grid, lat, sc).await
        }
    }

    fn by_frame(
        &self,
        pipe: &Pipeline,
        grid: FrameGrid,
        [lt, lh, lw, c]: [u32; 4],
        sc: u32,
    ) -> std::result::Result<Channel, Failed> {
        let (set, cells) = (WorkingSet::new(), lh * lw);
        let latent = Channel::new([lt, lh, lw, c], dtype::f32).queued();
        let frames = self.opening(grid.at(lt - 1).0, (lw * sc, lh * sc))?;
        let mut from = 0;
        for j in 0..lt {
            let to = grid.at(j).0;
            let pass = ForwardPass::new();
            on(&pass, 0, "vae.encode", "latents")?;
            pass.state(&[&set], StateGeometry::default())?;
            let part = part(&frames, from..to)?;
            let pixels = Channel::seeded([to - from, lh * sc, lw * sc, 3], dtype::f32);
            pixels.set_frames(&part)?;
            pass.input(0, "pixels", &pixels)?;
            pass.epilogue(move || {
                let held = if j == 0 {
                    broadcast(Tensor::constant([0f32]), [lt * cells, c])
                } else {
                    reshape(latent.take(), [lt * cells, c])
                };
                let own = intrinsics::output_rows(0, "pixels", cells);
                let all = scatter_set(held, &iota(cells) + j * cells, own);
                latent.put(reshape(all, [lt, lh, lw, c]));
            });
            pass.submit(pipe)?;
            from = to;
        }
        Ok(latent)
    }

    async fn by_runs(
        &self,
        pipe: &Pipeline,
        grid: FrameGrid,
        [lt, lh, lw, c]: [u32; 4],
        sc: u32,
    ) -> std::result::Result<Channel, Failed> {
        let (most, tiling) = reference::encode_seat(&lane("vae.encode", "latents")?, sc)?;
        let period = grid.frame_period;
        let runs = tile::ClipTiling::stated(&tile::args(), period)?;
        let all = |n| vec![(0, n)];
        let mut out = tile::Pixels {
            frames: lt as usize,
            height: lh as usize,
            width: lw as usize,
            colours: c as usize,
            values: vec![0.0; (lt * lh * lw * c) as usize],
        };
        let frames = self.opening(grid.at(lt - 1).0, (lw * sc, lh * sc))?;
        let mut before: Option<tile::Pixels> = None;
        for (at, n) in runs.map_or_else(|| all(lt), |runs| runs.runs(lt)) {
            let (first, count) = (at * period, grid.at(n - 1).0);
            let part = part(&frames, first..first + count)?;
            let mut run = encoded_run(pipe, &part, [n, lh, lw, c], sc, (most, tiling)).await?;
            let (mut to, mut kept) = (0, runs.map_or(lt, |runs| runs.stride + 1));
            if at > 0 {
                run.drop_first();
                (to, kept) = (at + 1, kept - 1);
            }
            if let (Some(before), Some(runs)) = (&before, runs) {
                tile::blend_on(before, &mut run, (runs.blend / period) as usize);
            }
            out.lay(&run, to as usize, kept as usize);
            before = Some(run);
        }
        Ok(Channel::from_shaped([lt, lh, lw, c], out.values))
    }
}

/// The sound a clip is made over, its samples interleaved, and how much is made
/// anew.
pub struct Sound {
    samples: Vec<f32>,
    rate: u32,
    channels: u32,
    pub over: Over,
}

impl Sound {
    /// The sound `req` starts from, over the model of `meta` whose latent
    /// decodes to `audio`: a mono one put on each channel of a stereo model's,
    /// a stereo one mixed for a mono model.
    pub async fn asked(
        req: &AudioRequest,
        meta: &Value,
        audio: &inferlet::model::AudioSpace,
    ) -> std::result::Result<Option<Sound>, Failed> {
        let refused = |why: String, param| Failed::from(ApiError::openai(why, Some(param)));
        let Some(sound) = &req.audio else {
            return match req.strength {
                Some(_) => Err(refused(
                    "`strength` is of a sound made over: send it as `audio`".into(),
                    "strength",
                )),
                None => Ok(None),
            };
        };
        let stated = meta.pointer("/sampling/from_sound").ok_or_else(|| {
            refused(
                "this model makes over no sound: `audio` is not served".into(),
                "audio",
            )
        })?;
        let over = Over::of(stated, req.strength)?;
        let none = inferlet::serve::Blob::from_bytes(&[], "");
        let bytes = reference::fetched(sound, &none).await;
        let wav = bytes.and_then(|blob| compat::wav::read(&blob.bytes()));
        let wav = wav.map_err(|why| refused(format!("the audio: {why}"), "audio"))?;
        if wav.rate != audio.sample_rate {
            return Err(refused(
                format!(
                    "the audio is at {} Hz; this model reads {}: resample it",
                    wav.rate, audio.sample_rate
                ),
                "audio",
            ));
        }
        let samples = match (wav.channels, audio.channels) {
            (sent, read) if sent == read => wav.samples,
            (1, 2) => wav.samples.iter().flat_map(|&s| [s, s]).collect(),
            (2, 1) => wav
                .samples
                .chunks(2)
                .map(|s| s.iter().sum::<f32>() / 2.0)
                .collect(),
            (sent, read) => {
                return Err(refused(
                    format!("the audio has {sent} channels; this model reads {read}"),
                    "audio",
                ));
            }
        };
        Ok(Some(Sound {
            samples,
            rate: audio.sample_rate,
            channels: audio.channels,
            over,
        }))
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn seconds(&self) -> f32 {
        (self.samples.len() as u32 / self.channels) as f32 / self.rate as f32
    }

    /// Refused where this deployment encodes no sound of `samples` a channel,
    /// not even in pieces.
    pub fn read_at(&self, samples: u32) -> std::result::Result<(), ApiError> {
        let cut = Lane::on("vae.encode", Some("latents"))
            .and_then(|vae| vae.cut("audio", "latents", [samples, 1, 1], 0));
        cut.map(drop)
            .map_err(|why| ApiError::openai(why.trim_start_matches("[never_fits] "), Some("audio")))
    }

    /// Its latent, `[frames, width]` of `hop` samples a frame, by the model's
    /// `vae.encode`: cut to them, or silence past its end.
    pub async fn encoded(
        &self,
        pipe: &Pipeline,
        [frames, width]: [u32; 2],
        hop: u32,
    ) -> std::result::Result<Channel, Failed> {
        let n = frames * hop;
        let mut samples = self.samples.clone();
        samples.resize((n * self.channels) as usize, 0.0);
        let clip = Clip {
            rows: Held::Host(&samples),
            extent: [n, 1, 1],
            made: 0,
        };
        let vae = Lane::on("vae.encode", Some("latents"))?;
        let mut latent = Vec::<f32>::with_capacity((frames * width) as usize);
        vae.read("audio", clip, "latents", pipe, |part| {
            latent.extend(part.values);
            Ok(())
        })
        .await?;
        Ok(Channel::from_shaped([frames, width], latent))
    }
}

/// `part`'s pixels encoded as `[n, lh, lw, c]` latents: whole where a fire
/// seats them (`most`), else a tile a fire.
async fn encoded_run(
    pipe: &Pipeline,
    part: &Frames,
    [n, lh, lw, c]: [u32; 4],
    sc: u32,
    (most, tiling): (Option<u32>, Option<tile::Tiling>),
) -> std::result::Result<tile::Pixels, Failed> {
    let count = part.count();
    let whole = tile::Tiling::strided(lh.max(lw), lh.max(lw), 0, 1);
    let tiling = match (most, tiling) {
        (Some(most), Some(tiling)) if count * lh * lw * sc * sc > most => {
            tiling.seated(most / (count * sc * sc), lh, lw)
        }
        _ => whole,
    };
    let mut out = tile::Pixels {
        frames: n as usize,
        height: lh as usize,
        width: lw as usize,
        colours: c as usize,
        values: vec![0.0; (n * lh * lw * c) as usize],
    };
    let mut above: Option<Vec<tile::Pixels>> = None;
    for row in tiling.tiles(lh, lw) {
        let mut made = Vec::with_capacity(row.len());
        for t in &row {
            let (height, width) = (t.height * sc, t.width * sc);
            let (left, top) = ((t.left * sc) as i32, (t.top * sc) as i32);
            let pixels = Channel::seeded([count, height, width, 3], dtype::f32);
            pixels.set_frames(&part.crop(left, top, width, height, (0, 0, 0))?)?;
            let pass = ForwardPass::new();
            on(&pass, 0, "vae.encode", "latents")?;
            pass.input(0, "pixels", &pixels)?;
            let rows = n * t.height * t.width;
            let latent = Channel::new([rows, c], dtype::f32);
            pass.epilogue(move || latent.put(intrinsics::output_rows(0, "pixels", rows)));
            pass.submit(pipe)?;
            made.push(tile::Pixels {
                frames: n as usize,
                height: t.height as usize,
                width: t.width as usize,
                colours: c as usize,
                values: latent.take_host::<Vec<f32>>().await?,
            });
            latent.release();
            pixels.release();
        }
        above = Some(tile::blend_row(
            &tiling,
            &row,
            above.as_deref(),
            made,
            &mut out,
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_strength_leaves_out_the_steps_its_release_does() {
        // diffusers' FluxImg2ImgPipeline and StableDiffusionXLImg2ImgPipeline
        assert_eq!(skipped(28, 0.6, true), Some(11));
        assert_eq!(skipped(28, 0.6, false), Some(12));
        assert_eq!(skipped(8, 1.0, true), Some(0));
        assert_eq!(skipped(4, 0.1, true), Some(3));
        assert_eq!(skipped(4, 0.1, false), None);
    }

    #[test]
    fn a_mask_is_read_at_each_cell_s_corner_and_keeps_its_picture_s_pixels() {
        // 4x2 pixels, 2 a cell: the second cell's corner is transparent.
        let clear = [0, 255, 200, 0, 255, 255, 0, 0];
        assert_eq!(cells(&clear, 4, 2), [0.0, 1.0]);
        // read softly, by the mean of its pixels
        let soft = [0, 255, 255, 255, 0, 255, 255, 255];
        assert_eq!(graded(&soft, 4, 2), [0.5, 1.0]);
        let (kept, drawn) = ([10u8; 9], [210u8; 9]);
        let laid = laid_over(&kept, &drawn, &[0, 255, 128]);
        assert_eq!((laid[0], laid[3], laid[6]), (10, 210, 110));
    }

    #[test]
    fn a_strength_chooses_the_start_where_a_model_reads_references_too() {
        let stated = json!({"strength": 0.6, "steps": "up"});
        let of = |extra: Value| {
            let mut body =
                json!({"prompt": "x", "images": [{"image_url": "data:image/png;base64,AA=="}]});
            (body.as_object_mut().unwrap()).extend(extra.as_object().unwrap().clone());
            compat::images::parse(&body).unwrap()
        };
        let at = |strength| Over {
            strength,
            steps: Steps::Up,
        };
        let chosen = |extra, stated, reads| chosen(&of(extra), stated, reads).ok();
        assert_eq!(chosen(json!({}), Some(&stated), false), Some(Some(at(0.6))));
        assert_eq!(chosen(json!({}), Some(&stated), true), Some(None));
        let half = json!({"strength": 0.5});
        assert_eq!(
            chosen(half.clone(), Some(&stated), true),
            Some(Some(at(0.5)))
        );
        assert_eq!(chosen(half, None, true), None);
        let masked = json!({"mask": {"image_url": "data:image/png;base64,AA=="}});
        assert_eq!(chosen(masked.clone(), Some(&stated), true), None);
        // one that reads what it draws over does so under a mask
        let both = json!({"strength": 0.8, "steps": "up", "reference": true});
        assert_eq!(chosen(masked, Some(&both), true), Some(Some(at(0.8))));
        assert_eq!(chosen(json!({}), Some(&both), true), Some(None));
        let over = json!({"strength": 0.5});
        assert_eq!(chosen(over, Some(&both), true), Some(Some(at(0.5))));
    }
}

//! What a diffusion model's meta says a request to it may be: what its latent
//! decodes to ([`Modality`]), what it is sampled at where a request names
//! nothing ([`Sampling`]), the sizes it draws, and all of a picture's in one
//! ([`Drawing`]). It reads a meta it is given and asks nothing of a host, so
//! the driver that answers a request and a program that offers a model's
//! settings before it is loaded read the same.

use serde::Serialize;
use serde_json::Value;

use crate::meta::{AudioSpace, ClipSkip, Condition, Guidance, LatentSpace, ScheduleFact, Solver};

/// The size a picture whose request names none (or `auto`) gets, of a model
/// that states none.
pub const DEFAULT_SIZE: (u32, u32) = (1024, 1024);

/// The release's sampler defaults a model's meta states (`sampling`), each
/// where it states it: what its pipeline samples a request naming none of
/// them at.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sampling {
    pub steps: Option<u32>,
    /// `guidance`: its number, or the first of one an expert
    /// ([`guidance_by_expert`]).
    pub guidance: Option<f32>,
    /// `size`, `{"width", "height"}` in pixels: read by pictures and clips.
    pub size: Option<(u32, u32)>,
    /// `frames`: a clip's, where a request names none.
    pub frames: Option<u32>,
    /// `least_frames`: the fewest such a clip is cut to.
    pub least_frames: Option<u32>,
}

impl Sampling {
    /// What `meta` states of it.
    ///
    /// # Errors
    ///
    /// A `size` that is not a width and a height, or a `guidance` as
    /// [`guidance_by_expert`] refuses it.
    pub fn of(meta: &Value) -> Result<Sampling, String> {
        let at = |key: &str| meta.get("sampling").and_then(|s| s.get(key));
        let count = |key: &str| (at(key)?.as_u64()).and_then(|v| u32::try_from(v).ok());
        let size = match at("size") {
            None => None,
            Some(size) => {
                let side = |key: &str| {
                    (size.get(key))
                        .and_then(Value::as_u64)
                        .and_then(|v| u32::try_from(v).ok())
                        .filter(|&v| v > 0)
                };
                let (Some(width), Some(height)) = (side("width"), side("height")) else {
                    return Err(format!(
                        "`sampling.size` is `{{\"width\", \"height\"}}` in pixels, not {size}"
                    ));
                };
                Some((width, height))
            }
        };
        Ok(Sampling {
            steps: count("steps"),
            guidance: guidance_by_expert(meta)?
                .first()
                .copied()
                .or_else(|| at("guidance").and_then(single)),
            size,
            frames: count("frames"),
            least_frames: count("least_frames"),
        })
    }

    /// The steps a picture naming none takes: as many as a distilled model's
    /// schedule pins sigmas (`pinned`), which a stated count does not
    /// override, else the stated count.
    #[must_use]
    pub fn own_steps(&self, pinned: u32) -> Option<u32> {
        (pinned > 0).then_some(pinned).or(self.steps)
    }

    /// The guidance a picture naming none is drawn at: 1, unguided, of a
    /// model that states none.
    #[must_use]
    pub fn own_guidance(&self) -> f32 {
        self.guidance.unwrap_or(1.0)
    }

    /// The size of a picture naming none.
    #[must_use]
    pub fn own_size(&self) -> (u32, u32) {
        self.size.unwrap_or(DEFAULT_SIZE)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a stated guidance is read at the f32 the guest computes in"
)]
fn single(v: &Value) -> Option<f32> {
    v.as_f64().map(|g| g as f32)
}

/// The guidance `meta` states one an expert (`sampling.guidance` a list, in
/// its experts' order: Wan 2.2 A14B's high-noise expert's, then its low-noise
/// one's); empty where it states one number, or none.
///
/// # Errors
///
/// A list that is empty, or holds anything but numbers.
pub fn guidance_by_expert(meta: &Value) -> Result<Vec<f32>, String> {
    match meta.get("sampling").and_then(|s| s.get("guidance")) {
        Some(Value::Array(each)) => (each.iter())
            .map(single)
            .collect::<Option<Vec<f32>>>()
            .filter(|each| !each.is_empty())
            .ok_or_else(|| {
                format!("`sampling.guidance` is a number or one an expert, not {each:?}")
            }),
        _ => Ok(Vec::new()),
    }
}

/// What a model's latent decodes to, read from its facts in this one place:
/// the route it is served at and the sampler that answers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modality {
    /// Pictures: a latent that decodes to pixels.
    Image,
    /// A waveform: a latent whose meta states the `audio` it decodes to.
    Audio,
    /// A clip: a latent that compresses time (`temporal_compression`),
    /// whatever else the model decodes beside it.
    Video,
}

impl Modality {
    /// A latent of pictures over time (compressing both space and time) is
    /// a clip's, whatever it decodes beside it; else one whose model states
    /// the `audio` it decodes to is a waveform's (its time compressed, no
    /// space); else a picture's.
    #[must_use]
    pub fn of(latent: Option<LatentSpace>, audio: bool) -> Modality {
        match latent {
            Some(space) if space.temporal_compression > 1 && space.spatial_compression > 1 => {
                Modality::Video
            }
            _ if audio => Modality::Audio,
            _ => Modality::Image,
        }
    }

    /// The routes it is served at, the first its own.
    #[must_use]
    pub fn routes(self) -> &'static [&'static str] {
        match self {
            Modality::Image => &["/v1/images/generations", "/v1/images/edits"],
            Modality::Audio => &["/v1/audio/generations"],
            Modality::Video => &["/v1/videos/generations"],
        }
    }
}

/// Whether a picture guided so at `guidance` is drawn beside an unconditional,
/// which reads a negative prompt.
#[must_use]
pub fn reads_negative(guided: Guidance, guidance: f32) -> bool {
    guided == Guidance::Cfg && guidance > 1.0
}

/// What each side of a picture is a multiple of, in latents of `sc` pixels
/// (`latent.size_multiple`, in pixels; a latent where `meta` states none).
///
/// # Errors
///
/// One that is no multiple of `sc`.
pub fn size_grid(meta: &Value, sc: u32) -> Result<u32, String> {
    let Some(stated) = meta.pointer("/latent/size_multiple") else {
        return Ok(1);
    };
    stated
        .as_u64()
        .and_then(|m| u32::try_from(m).ok())
        .filter(|&m| m > 0 && sc > 0 && m % sc == 0)
        .map(|m| m / sc)
        .ok_or_else(|| {
            format!("`latent.size_multiple` is pixels, a multiple of {sc}, not {stated}")
        })
}

/// The largest picture a model's meta states (`largest`): its latents, its
/// pixels, the source stating it, and whether its release's code refuses a
/// larger one (`enforced`) or it is its makers' word, past which a
/// deployment serves what its rows hold.
#[derive(Clone, Copy, Debug)]
pub struct Largest<'a> {
    pub latents: u32,
    pub pixels: u64,
    pub source: &'a str,
    pub enforced: bool,
}

impl Largest<'_> {
    /// The one `meta` states, its latents at the meta's compression; `None`
    /// where it states none.
    ///
    /// # Errors
    ///
    /// One stated without its `pixels`, its `source` or whether it is
    /// `enforced`.
    pub fn of(meta: &Value) -> Result<Option<Largest<'_>>, String> {
        let Some(largest) = meta.get("largest").filter(|l| l.is_object()) else {
            return Ok(None);
        };
        let pixels = largest["pixels"].as_u64().ok_or_else(|| {
            format!(
                "`largest.pixels` is a count of pixels, not {}",
                largest["pixels"]
            )
        })?;
        let source = largest["source"]
            .as_str()
            .ok_or_else(|| format!("`largest.source` names a source, not {}", largest["source"]))?;
        let enforced = largest["enforced"].as_bool().ok_or_else(|| {
            format!(
                "`largest.enforced` says whether its release's code refuses a larger picture, \
                 not {}",
                largest["enforced"]
            )
        })?;
        let f = meta
            .pointer("/latent/spatial_compression")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1);
        Ok(Some(Largest {
            latents: u32::try_from(pixels / (f * f)).unwrap_or(u32::MAX),
            pixels,
            source,
            enforced,
        }))
    }
}

/// What a model with a latent space makes, and of what.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Makes {
    /// Pictures, from a prompt.
    Pictures,
    /// A given picture, larger (`latent.restore`): it reads no prompt.
    LargerPictures,
    Sound,
    Clips,
}

/// The sizes of a model's pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sizes {
    /// Each side is a multiple of this many pixels.
    pub step: u32,
    /// The pixels of a picture whose request names no size.
    pub own: u64,
    /// The most pixels its makers state, or its own where they state none.
    /// What memory there is may hold fewer.
    pub most: u64,
}

/// What a request for a picture may ask of a model, and what it gets where it
/// asks nothing: all a program needs to offer the model's settings.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Drawing {
    pub makes: Makes,
    /// The channels of its latents: a VAE of as many may decode them.
    pub channels: u32,
    /// The steps of a request naming none; none where one must.
    pub steps: Option<u32>,
    /// The guidance of a request naming none; none of a model whose release
    /// samples without, which refuses any but 1.
    pub guidance: Option<f32>,
    /// Whether it reads a negative prompt, at a guidance past 1. (A model may
    /// be guided and read none, its guidance an input of its denoiser.)
    pub negative: bool,
    /// The samplers a request may name, its own first; none where it states
    /// none beside its own.
    pub samplers: Vec<String>,
    /// The layers its prompt may be read at; none of a model that reads it by
    /// no CLIP.
    pub clip_skip: Option<ClipSkip>,
    /// The sizes it draws a prompt's picture at; none where it makes anything
    /// else.
    pub sizes: Option<Sizes>,
}

impl Drawing {
    /// What the model `meta` is of can be asked; `None` of one with no latent
    /// space, which draws nothing.
    ///
    /// # Errors
    ///
    /// What the driver refuses a request to such a model with: a fact stated
    /// unreadably.
    pub fn of(meta: &Value) -> Result<Option<Drawing>, String> {
        let Some(space) = LatentSpace::of(meta)? else {
            return Ok(None);
        };
        let makes = match Modality::of(Some(space), AudioSpace::of(meta).is_some()) {
            Modality::Video => Makes::Clips,
            Modality::Audio => Makes::Sound,
            Modality::Image if meta.pointer("/latent/restore").is_some() => Makes::LargerPictures,
            Modality::Image => Makes::Pictures,
        };
        let stated = Sampling::of(meta)?;
        let pinned = ScheduleFact::of(meta).map_or(0, |fact| fact.pinned_sigmas.len());
        let pinned = u32::try_from(pinned).unwrap_or(u32::MAX);
        let mut samplers = Vec::new();
        if meta.pointer("/sampling/solvers").is_some() {
            samplers.extend(Solver::offered(meta)?.into_iter().map(|(name, _)| name));
        }
        let sc = space.spatial_compression.max(1);
        let (width, height) = stated.own_size();
        let own = u64::from(width) * u64::from(height);
        let largest = Largest::of(meta)?.map_or(own, |largest| largest.pixels);
        Ok(Some(Drawing {
            makes,
            channels: space.channels,
            steps: stated.own_steps(pinned),
            guidance: (space.guidance != Guidance::Unguided).then(|| stated.own_guidance()),
            negative: space.guidance == Guidance::Cfg,
            samplers,
            clip_skip: ClipSkip::of(&Condition::all_of(meta)),
            sizes: (makes == Makes::Pictures).then_some(Sizes {
                step: sc * size_grid(meta, sc)?,
                own,
                most: largest.max(own),
            }),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn drawn(meta: &Value) -> Drawing {
        Drawing::of(meta).unwrap().unwrap()
    }

    fn latent(guidance: &str, spatial: u32, temporal: u32) -> Value {
        json!({"latent": {
            "channels": 16, "spatial_compression": spatial, "temporal_compression": temporal,
            "first_frames": 1, "guidance": guidance,
        }})
    }

    #[test]
    fn a_plain_model_draws_at_the_apis_size_unguided() {
        let sizes = Sizes {
            step: 8,
            own: 1024 * 1024,
            most: 1024 * 1024,
        };
        let expected = Drawing {
            makes: Makes::Pictures,
            channels: 16,
            steps: None,
            guidance: Some(1.0),
            negative: true,
            samplers: Vec::new(),
            clip_skip: None,
            sizes: Some(sizes),
        };
        assert_eq!(drawn(&latent("cfg", 8, 1)), expected);
        assert_eq!(Drawing::of(&json!({"sampling": {"steps": 8}})), Ok(None));
    }

    #[test]
    fn a_model_draws_as_it_states() {
        let mut meta = latent("cfg", 8, 1);
        meta["latent"]["size_multiple"] = 16.into();
        meta["sampling"] = json!({
            "steps": 28, "guidance": [4.5, 3.0], "size": {"width": 512, "height": 768},
            "solver": "dpmpp_2m", "solvers": ["euler", "dpmpp_2m", "euler_karras"],
        });
        meta["largest"] = json!({"pixels": 4_194_304, "source": "its card", "enforced": false});
        let said = drawn(&meta);
        assert_eq!((said.steps, said.guidance), (Some(28), Some(4.5)));
        assert_eq!(said.samplers, ["dpmpp_2m", "euler", "euler_karras"]);
        let sizes = Sizes {
            step: 16,
            own: 512 * 768,
            most: 4_194_304,
        };
        assert_eq!(said.sizes, Some(sizes));
        // a distilled schedule counts its own steps
        meta["schedule"] = json!({
            "kind": "flow", "shift": 1.0, "train_steps": 1000, "pinned_sigmas": [1.0, 0.75, 0.5],
        });
        assert_eq!(drawn(&meta).steps, Some(3));
        // a fact stated unreadably is said, as the driver says it
        meta["latent"]["size_multiple"] = 12.into();
        assert!(Drawing::of(&meta).unwrap_err().contains("size_multiple"));
    }

    #[test]
    fn a_model_takes_the_guidance_and_the_negative_its_release_does() {
        let embedded = drawn(&latent("embedded", 8, 1));
        assert_eq!((embedded.guidance, embedded.negative), (Some(1.0), false));
        let distilled = drawn(&latent("none", 8, 1));
        assert_eq!((distilled.guidance, distilled.negative), (None, false));
        assert!(reads_negative(Guidance::Cfg, 1.5));
        assert!(!reads_negative(Guidance::Cfg, 1.0));
        assert!(!reads_negative(Guidance::Embedded, 3.5));
    }

    #[test]
    fn only_a_picture_drawn_from_a_prompt_is_one() {
        let clip = drawn(&latent("cfg", 8, 4));
        assert_eq!((clip.makes, clip.sizes), (Makes::Clips, None));
        let mut song = latent("cfg", 1, 2048);
        song["audio"] = json!({"sample_rate": 44100, "channels": 2});
        assert_eq!(drawn(&song).makes, Makes::Sound);
        let mut larger = latent("none", 8, 1);
        larger["latent"]["restore"] = json!({"tile": 512});
        assert_eq!(drawn(&larger).makes, Makes::LargerPictures);
    }
}

//! `/v1/images/generations` and `/v1/images/edits`: a prompt in,
//! and the pictures it edits, `n` pictures out as base64 PNGs (`b64_json`).
//!
//! An edit's pictures are its references: the files of its form (`image[]`,
//! or `image`), or, in a JSON body, `images`, each `{"image_url": ...}`, a
//! base64 `data:` URL or an http(s) one ([`Reference`]). `images_fit: true`
//! has them read smaller where they do not fit beside the picture asked,
//! which is refused without it.
//! `init_image` (a file of the form, or one `{"image_url": ...}`) is no
//! reference but the picture the drawing starts from: laid onto the size
//! drawn, given the noise of a later step and denoised from there, the
//! `strength` (0 to 1, 0.6 by default) saying how much of the way is run. A
//! `mask` beside it, a PNG of its size, is white where it is painted again
//! and black where it is kept ([`crate::start`]); without it, `strength`
//! and `mask` are the edit's own: the drawing starts from its picture, noised
//! that far, and a `mask`, a picture like it, keeps to its transparent pixels
//! what is drawn anew. `extend`, `{"left": ...,
//! "top": ..., "right": ..., "bottom": ...}` in its pixels, draws on past its
//! edges ([`crate::start::Margins`]), at a `strength` of 1 by default. Beyond the API's own
//! fields a request may name the sampler's `seed` (0 by default; picture `i` is seeded
//! `seed + i`), its `steps` and `guidance`, the `sampler` that steps it (one
//! the model states it samples with), a `negative_prompt` (the empty
//! one by default) the sampler guides away from, and `trace: true`, which returns
//! what the sampler handed the host. `response_format: "url"` is refused:
//! nothing here hosts a file. `width` and `height` each stand in for their
//! side of `size`, as on the clip route, a `size` saying otherwise refused.
//! `look` names the pictures it is drawn in the look of, each
//! `{"image_url": ..., "strength": ..., "reads": ...}` ([`Look`]); a form
//! states it as the same JSON.
//! `control` names pictures it is told what to draw by, a list of
//! `{"name": ..., "image_url": ..., "strength": ..., "start": ..., "end": ...}`
//! ([`Control`]), the same way.
//! `vae` names the VAE that decodes its pictures, of those the model holds.
//! `clip_skip` is the layer its prompt's CLIP is read at, counted from the
//! last, 1.
//! `loras` names the LoRAs added to the model's weights while they are drawn,
//! each `{"name": ..., "weight": ...}` ([`Lora`]); a form states it as the
//! same JSON.
//! `stream` answers in events, each picture shown as it is drawn as
//! `partial_images` or `partial_every` says ([`crate::partial`]).
//! What asks for a picture this route does not draw is refused by name
//! (an `output_compression` below 100,
//! `input_fidelity: high`, and another API's `num_inference_steps` or
//! `guidance_scale`); any other key it does not read passes, named in a log.

use serde_json::{Map, Value, json};

use crate::error::ApiError;
use crate::image::{Picture, to_base64};
use crate::multipart::{Form, Part, Source};
use crate::partial::{self, Partials};
use crate::start::{MAX_PAGE_SIDE, Margins};

/// The most pictures one request makes, as OpenAI's DALL·E 2 allows.
pub const MAX_IMAGES: u32 = 10;
pub use inferlet::drawing::{DEFAULT_SIZE, Largest};

/// A LoRA a request names: how strongly it is added is its `weight`, 1 (as
/// it was trained) where unstated.
#[derive(Clone, Debug, PartialEq)]
pub struct Lora {
    pub name: String,
    pub weight: f32,
}

/// What of a picture a drawing takes the look of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reads {
    /// All the model reads in it: its style, and something of what it shows
    /// and how that is laid out.
    #[default]
    All,
    /// Its style, and little of what it shows.
    Style,
}

/// A picture a request is drawn in the look of: how strongly, 0.6 where it
/// does not say ([`DEFAULT_LOOK`]), and what of it is read.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub picture: Reference,
    pub strength: f32,
    pub reads: Reads,
}

/// The strength of a look that states none: past it a picture's subject
/// starts to stand in for the prompt's.
pub const DEFAULT_LOOK: f32 = 0.6;
/// The most a look's strength is.
pub const MOST_LOOK: f32 = 2.0;

/// A picture a request is told what to draw by, its lines, a pose or a depth: the
/// ControlNet that reads it, how strongly, 1 where it does not say, and in which part of the drawing's
/// steps, from 0 to 1, all of them where it does not.
#[derive(Clone, Debug, PartialEq)]
pub struct Control {
    /// Its ControlNet's file in the folder the deployment reads them from.
    pub name: String,
    /// The kind of picture it is, for a ControlNet that reads many.
    pub kind: Option<String>,
    pub picture: Reference,
    pub strength: f32,
    pub start: f32,
    pub end: f32,
}

/// The most a control's strength is.
pub const MOST_CONTROL: f32 = 2.0;

/// What a request asks behind its picture (`background`): whatever the model
/// draws, no transparency, or transparency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Background {
    #[default]
    Auto,
    Opaque,
    Transparent,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImageRequest {
    pub prompt: String,
    /// The text its pictures are guided away from, where named.
    pub negative_prompt: Option<String>,
    /// The VAE its pictures are decoded by, where named.
    pub vae: Option<String>,
    /// The LoRAs its pictures are drawn with, all together.
    pub loras: Vec<Lora>,
    pub n: u32,
    pub width: u32,
    pub height: u32,
    pub seed: u32,
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    /// The solver it is stepped with, by its name; the model's own where
    /// it names none.
    pub sampler: Option<String>,
    /// The layer its prompt's CLIP is read at, counted from the last, 1; the
    /// model's own where it names none.
    pub clip_skip: Option<u32>,
    pub trace: bool,
    /// Whether the request names its `size` (`auto` names none).
    pub sized: bool,
    pub background: Background,
    /// The pictures it edits, in order.
    pub references: Vec<Reference>,
    /// Whether those are read smaller where they do not all fit beside the
    /// picture asked.
    pub images_fit: bool,
    /// The picture it starts from, where it names one.
    pub init: Option<Reference>,
    /// How far the picture it starts from is noised before the drawing goes on
    /// from it, in (0, 1]: `init`'s ([`Self::init_strength`]), or else an
    /// edit's, which so named is where the drawing starts, no reference.
    pub strength: Option<f64>,
    /// Where its start is drawn anew, all of it where it names none: what is
    /// white of `init`'s, what is transparent of an edit's.
    pub mask: Option<Reference>,
    /// How far past its edges the start is drawn on.
    pub extend: Option<Margins>,
    /// The pictures it is drawn in the look of.
    pub looks: Vec<Look>,
    /// The pictures it is told what to draw by.
    pub controls: Vec<Control>,
    /// What it is shown of its pictures as they are drawn; answered whole
    /// where `None`.
    pub stream: Option<Partials>,
    /// The keys it names that nothing here reads (a log names them, never
    /// their values, which may hold a user's text).
    pub unread: Vec<String>,
}

/// The keys of a request the route reads, or passes as nothing to do
/// (`user`, `moderation`); any other is unread, and logged by name.
const KEYS: [&str; 35] = [
    "model",
    "prompt",
    "negative_prompt",
    "vae",
    "loras",
    "n",
    "size",
    "width",
    "height",
    "mask",
    "extend",
    "init_image",
    "strength",
    "images",
    "images_fit",
    "look",
    "control",
    "response_format",
    "output_format",
    "guidance",
    "trace",
    "seed",
    "steps",
    "sampler",
    "clip_skip",
    "background",
    "stream",
    "partial_images",
    "partial_every",
    "output_compression",
    "input_fidelity",
    "num_inference_steps",
    "guidance_scale",
    "user",
    "moderation",
];

/// A 400 where `key` names a value other than what this route serves
/// (`default`, which passes, as null does): `why` it is not served.
fn only(body: &Map<String, Value>, key: &str, default: &Value, why: &str) -> Result<(), ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(value) if value == default => Ok(()),
        Some(value) => Err(invalid(
            format!("`{key}` {value} is not served: {why}"),
            key,
        )),
    }
}

/// A picture a request edits.
#[derive(Clone, Debug, PartialEq)]
pub enum Reference {
    /// Named in its JSON: bytes, or a URL to fetch.
    Picture(Picture),
    /// A file of its form, where its bytes sit in the body.
    Part(Part),
}

fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::openai(message, Some(param))
}

fn uint(body: &Map<String, Value>, key: &str) -> Result<Option<u32>, ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| invalid(format!("`{key}` must be a non-negative integer"), key)),
    }
}

/// The clip or the sound `clip` names under `key` (`{"video_url": ...}`,
/// `{"audio_url": ...}`), as [`named_picture`].
pub fn named_clip(clip: &Value, key: &str, param: &str) -> Result<Reference, ApiError> {
    let url = (clip.get(key).and_then(Value::as_str)).ok_or_else(|| {
        invalid(
            format!("`{param}` is `{{\"{key}\": ...}}`, a `data:` or http(s) URL"),
            param,
        )
    })?;
    crate::image::url(url)
        .map(Reference::Picture)
        .map_err(|why| invalid(why, param))
}

/// How much of what a request starts from is drawn anew (`strength`), a
/// fraction above 0.
pub fn strength(body: &Map<String, Value>) -> Result<Option<f64>, ApiError> {
    match body.get("strength") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => (v.as_f64().filter(|s| *s > 0.0 && *s <= 1.0))
            .map(Some)
            .ok_or_else(|| {
                invalid(
                    "`strength` is a number above 0 and at most 1: how much is drawn anew",
                    "strength",
                )
            }),
    }
}

/// The picture `image` names (`{"image_url": ...}`), `what` the request
/// calls it, a 400 naming `param` where it names none.
pub fn named_picture(image: &Value, what: &str, param: &str) -> Result<Reference, ApiError> {
    let url = match image.get("image_url") {
        Some(Value::String(url)) => Some(url.as_str()),
        Some(Value::Object(o)) => o.get("url").and_then(Value::as_str),
        _ => None,
    };
    let url = url.ok_or_else(|| {
        invalid(
            format!("{what} is `{{\"image_url\": ...}}`, a `data:` or http(s) URL"),
            param,
        )
    })?;
    crate::image::url(url)
        .map(Reference::Picture)
        .map_err(|why| invalid(why, param))
}

/// `WIDTHxHEIGHT`, or `auto`.
fn size(text: &str) -> Option<(u32, u32)> {
    if text == "auto" {
        return Some(DEFAULT_SIZE);
    }
    let (w, h) = text.split_once('x')?;
    let (w, h) = (w.parse().ok()?, h.parse().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

pub fn parse(body: &Value) -> Result<ImageRequest, ApiError> {
    started(fields(body)?)
}

/// [`parse`], but for what its pictures ask of one another: a form's are not
/// among its fields.
fn fields(body: &Value) -> Result<ImageRequest, ApiError> {
    let Some(body) = body.as_object() else {
        return Err(ApiError::openai("the body must be a JSON object", None));
    };
    let extend = margins(body)?;
    let prompt = match body.get("prompt") {
        Some(Value::String(p)) if !p.is_empty() || extend.is_some() => p.clone(),
        // What is past a picture's edges a model that edits sees for itself.
        None if extend.is_some() => String::new(),
        Some(Value::String(_)) => return Err(invalid("`prompt` is empty", "prompt")),
        _ => return Err(invalid("`prompt` is required", "prompt")),
    };
    let n = uint(body, "n")?.unwrap_or(1);
    if !(1..=MAX_IMAGES).contains(&n) {
        return Err(invalid(format!("`n` must be 1 to {MAX_IMAGES}"), "n"));
    }
    let by_size = !matches!(body.get("size"), None | Some(Value::Null))
        && body.get("size").and_then(Value::as_str) != Some("auto");
    let (width, height) = match body.get("size") {
        None | Some(Value::Null) => DEFAULT_SIZE,
        Some(Value::String(s)) => size(s)
            .ok_or_else(|| invalid(format!("`size` is `WIDTHxHEIGHT`, not `{s}`"), "size"))?,
        Some(_) => return Err(invalid("`size` must be a string", "size")),
    };
    // `width` and `height` as the clip route reads them: each in place of
    // its side of `size` (or of the default), never one `size` says
    // otherwise of.
    let sides = [("width", width), ("height", height)].map(|(key, of_size)| {
        let side = uint(body, key)?;
        match side {
            Some(0) => Err(invalid(format!("`{key}` must be more than 0"), key)),
            Some(side) if by_size && side != of_size => Err(invalid(
                format!("`{key}` {side} says otherwise than `size` {width}x{height}"),
                key,
            )),
            _ => Ok(side),
        }
    });
    let [named_width, named_height] = sides;
    let (named_width, named_height) = (named_width?, named_height?);
    let sized = by_size || named_width.is_some() || named_height.is_some();
    let (width, height) = (named_width.unwrap_or(width), named_height.unwrap_or(height));
    for (alias, key) in [
        ("num_inference_steps", "steps"),
        ("guidance_scale", "guidance"),
    ] {
        if !matches!(body.get(alias), None | Some(Value::Null)) {
            return Err(invalid(
                format!("`{alias}` is not read here: name `{key}`"),
                alias,
            ));
        }
    }
    let background = match body.get("background") {
        None | Some(Value::Null) => Background::Auto,
        Some(Value::String(said)) if said == "auto" => Background::Auto,
        Some(Value::String(said)) if said == "opaque" => Background::Opaque,
        Some(Value::String(said)) if said == "transparent" => Background::Transparent,
        Some(_) => {
            return Err(invalid(
                "`background` is `auto`, `opaque` or `transparent`",
                "background",
            ));
        }
    };
    let stream = partial::asked(body)?;
    only(
        body,
        "output_compression",
        &json!(100),
        "a `png` is written whole, uncompressed by quality",
    )?;
    only(
        body,
        "input_fidelity",
        &json!("low"),
        "an edit here reads its pictures as references, at no fidelity of its own",
    )?;
    let unread = (body.keys())
        .filter(|key| !KEYS.contains(&key.as_str()))
        .cloned()
        .collect();
    let references = match body.get("images") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(images)) => images
            .iter()
            .map(|image| named_picture(image, "each of `images`", "images"))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(invalid("`images` must be an array", "images")),
    };
    let one = |key: &str| match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(image) => named_picture(image, &format!("`{key}`"), key).map(Some),
    };
    let (init, mask) = (one("init_image")?, one("mask")?);
    match body.get("response_format").and_then(Value::as_str) {
        None | Some("b64_json") => {}
        Some("url") => {
            return Err(invalid(
                "`response_format: url` is not served; ask for `b64_json`",
                "response_format",
            ));
        }
        Some(other) => {
            return Err(invalid(
                format!("unknown `response_format` `{other}`"),
                "response_format",
            ));
        }
    }
    match body.get("output_format").and_then(Value::as_str) {
        None | Some("png") => {}
        Some(other) => {
            return Err(invalid(
                format!("`output_format` `{other}` is not served; ask for `png`"),
                "output_format",
            ));
        }
    }
    let guidance = match body.get("guidance") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_f64()
                .ok_or_else(|| invalid("`guidance` must be a number", "guidance"))?
                as f32,
        ),
    };
    let flag = |key: &str| match body.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(invalid(format!("`{key}` must be a boolean"), key)),
    };
    let (trace, images_fit) = (flag("trace")?, flag("images_fit")?);
    let vae = match body.get("vae") {
        None | Some(Value::Null) => None,
        Some(Value::String(name)) => Some(name.clone()),
        Some(_) => return Err(invalid("`vae` must be a string", "vae")),
    };
    let negative_prompt = match body.get("negative_prompt") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => {
            return Err(invalid(
                "`negative_prompt` must be a string",
                "negative_prompt",
            ));
        }
    };
    let sampler = match body.get("sampler") {
        None | Some(Value::Null) => None,
        Some(Value::String(name)) => Some(name.clone()),
        Some(_) => return Err(invalid("`sampler` must be a string", "sampler")),
    };
    Ok(ImageRequest {
        prompt,
        negative_prompt,
        vae,
        loras: loras(body)?,
        n,
        width,
        height,
        seed: uint(body, "seed")?.unwrap_or(0),
        steps: uint(body, "steps")?,
        guidance,
        sampler,
        clip_skip: uint(body, "clip_skip")?,
        trace,
        sized,
        background,
        references,
        images_fit,
        init,
        strength: strength(body)?,
        mask,
        extend,
        looks: looks(body)?,
        controls: controls(body)?,
        stream,
        unread,
    })
}

/// What a request draws on past the edges of is the picture it starts from:
/// an `extend` without one is refused. (Whether a `mask` or a `strength`
/// without one is an edit's is the model's to say.)
fn started(req: ImageRequest) -> Result<ImageRequest, ApiError> {
    if req.init.is_none() && req.extend.is_some() {
        return Err(invalid(
            "`extend` draws on past the edges of `init_image`, and this request names none",
            "extend",
        ));
    }
    Ok(req)
}

impl ImageRequest {
    /// How much of the way from noise its `init` is denoised over, in (0, 1]:
    /// [`crate::start::DEFAULT_STRENGTH`] where it names none, or one drawn
    /// on past its edges [`crate::start::EXTEND_STRENGTH`].
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a strength is read at the f32 the steps are counted in"
    )]
    pub fn init_strength(&self) -> f32 {
        let own = match self.extend {
            Some(_) => crate::start::EXTEND_STRENGTH,
            None => crate::start::DEFAULT_STRENGTH,
        };
        self.strength.map_or(own, |v| v as f32)
    }
}

/// The pictures a request names to be drawn in the look of, in order.
fn looks(body: &Map<String, Value>) -> Result<Vec<Look>, ApiError> {
    let wrong = |why: &str| invalid(format!("`look` {why}"), "look");
    let listed = match body.get("look") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(listed)) => listed,
        Some(_) => {
            return Err(wrong(
                "must be a list of `{\"image_url\", \"strength\", \"reads\"}`",
            ));
        }
    };
    (listed.iter())
        .map(|look| {
            let held = (look.as_object()).ok_or_else(|| wrong("must hold objects"))?;
            // (a misspelt strength would draw at another, unsaid)
            if let Some(key) = held
                .keys()
                .find(|key| !["image_url", "strength", "reads"].contains(&key.as_str()))
            {
                return Err(wrong(&format!(
                    "holds a picture with a `{key}`, which is not read"
                )));
            }
            let strength = match held.get("strength") {
                None | Some(Value::Null) => DEFAULT_LOOK,
                Some(strength) => (strength.as_f64().map(|v| v as f32))
                    .filter(|v| *v > 0.0 && *v <= MOST_LOOK)
                    .ok_or_else(|| {
                        wrong(&format!(
                            "must give each `strength` as a number past 0, {MOST_LOOK} at most"
                        ))
                    })?,
            };
            let reads = match held.get("reads") {
                None | Some(Value::Null) => Reads::All,
                Some(Value::String(reads)) if reads == "all" => Reads::All,
                Some(Value::String(reads)) if reads == "style" => Reads::Style,
                Some(_) => return Err(wrong("must give each `reads` as `all` or `style`")),
            };
            Ok(Look {
                picture: named_picture(look, "each of `look`", "look")?,
                strength,
                reads,
            })
        })
        .collect()
}

/// The pictures a request names to be told what to draw by, in order.
fn controls(body: &Map<String, Value>) -> Result<Vec<Control>, ApiError> {
    let wrong = |why: &str| invalid(format!("`control` {why}"), "control");
    let listed = match body.get("control") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(listed)) => listed,
        Some(_) => {
            return Err(wrong(
                "must be a list of `{\"name\", \"kind\", \"image_url\", \"strength\", \"start\", \
                 \"end\"}`",
            ));
        }
    };
    (listed.iter())
        .map(|control| {
            let held = (control.as_object()).ok_or_else(|| wrong("must hold objects"))?;
            // (a misspelt key would draw another picture, unsaid)
            if let Some(key) = (held.keys()).find(|key| {
                !["name", "kind", "image_url", "strength", "start", "end"].contains(&key.as_str())
            }) {
                return Err(wrong(&format!(
                    "holds a picture with a `{key}`, which is not read"
                )));
            }
            let name = (held.get("name").and_then(Value::as_str))
                .filter(|name| !name.is_empty())
                .ok_or_else(|| wrong("must give each `name`, the ControlNet that reads it"))?;
            let kind = match held.get("kind") {
                None | Some(Value::Null) => None,
                Some(Value::String(kind)) if !kind.is_empty() => Some(kind.clone()),
                Some(_) => return Err(wrong("must give a `kind` as the name of one")),
            };
            let number = |key: &str, unsaid: f32| match held.get(key) {
                None | Some(Value::Null) => Some(unsaid),
                Some(said) => said.as_f64().map(|v| v as f32),
            };
            let strength = number("strength", 1.0)
                .filter(|v| *v > 0.0 && *v <= MOST_CONTROL)
                .ok_or_else(|| {
                    wrong(&format!(
                        "must give each `strength` as a number past 0, {MOST_CONTROL} at most"
                    ))
                })?;
            let (Some(start), Some(end)) = (number("start", 0.0), number("end", 1.0)) else {
                return Err(wrong("must give each `start` and `end` as a number"));
            };
            if !(0.0 <= start && start < end && end <= 1.0) {
                return Err(wrong(
                    "must give each `start` before its `end`, both from 0 to 1",
                ));
            }
            Ok(Control {
                name: name.to_string(),
                kind,
                picture: named_picture(control, "each of `control`", "control")?,
                strength,
                start,
                end,
            })
        })
        .collect()
}

/// How far past its edges a request has its start drawn on (`extend`).
fn margins(body: &Map<String, Value>) -> Result<Option<Margins>, ApiError> {
    let wrong = |why: &str| invalid(format!("`extend` {why}"), "extend");
    let sides = match body.get("extend") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(sides)) => sides,
        Some(_) => {
            let why =
                "must be `{\"left\", \"top\", \"right\", \"bottom\"}`, in pixels of `init_image`";
            return Err(wrong(why));
        }
    };
    let mut margins = Margins::default();
    for (key, value) in sides {
        let side = match key.as_str() {
            "left" => &mut margins.left,
            "top" => &mut margins.top,
            "right" => &mut margins.right,
            "bottom" => &mut margins.bottom,
            // (a misspelt side would be left as it is, unsaid)
            other => return Err(wrong(&format!("holds no `{other}`"))),
        };
        *side = (value.as_u64().and_then(|v| u32::try_from(v).ok()))
            .filter(|&v| v < MAX_PAGE_SIDE)
            .ok_or_else(|| wrong(&format!("adds under {MAX_PAGE_SIDE} pixels to a side")))?;
    }
    if margins == Margins::default() {
        return Err(wrong("adds to no side"));
    }
    Ok(Some(margins))
}

/// The `loras` a request names, in order.
fn loras(body: &Map<String, Value>) -> Result<Vec<Lora>, ApiError> {
    let wrong = |why: &str| invalid(format!("`loras` {why}"), "loras");
    let listed = match body.get("loras") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(listed)) => listed,
        Some(_) => return Err(wrong("must be a list of `{\"name\", \"weight\"}`")),
    };
    (listed.iter())
        .map(|lora| {
            let lora = (lora.as_object()).ok_or_else(|| wrong("must hold objects"))?;
            // (a misspelt weight would draw at another strength, unsaid)
            if let Some(key) = lora
                .keys()
                .find(|key| !["name", "weight"].contains(&key.as_str()))
            {
                return Err(wrong(&format!(
                    "holds a LoRA with a `{key}`, which is not read"
                )));
            }
            let name = (lora.get("name").and_then(Value::as_str))
                .filter(|name| !name.is_empty())
                .ok_or_else(|| wrong("must give each LoRA's `name`"))?;
            let weight = match lora.get("weight") {
                None | Some(Value::Null) => 1.0,
                Some(weight) => (weight.as_f64().map(|weight| weight as f32))
                    .filter(|weight| weight.is_finite())
                    .ok_or_else(|| wrong("must give each `weight` as a number"))?,
            };
            Ok(Lora {
                name: name.to_string(),
                weight,
            })
        })
        .collect()
}

/// A 400 for a `vae` the model is not served with, naming those it is
/// (`held`; none, its own alone).
#[must_use]
pub fn vae_refused(name: &str, held: &[String]) -> ApiError {
    let held = match held {
        [] => "it is served with its own alone, which a request leaves unnamed".to_string(),
        held => format!("its `vae` is one of `{}`", held.join("`, `")),
    };
    invalid(format!("this model has no VAE `{name}`: {held}"), "vae")
}

/// The form fields read as numbers, as a JSON body states them.
const NUMBERS: [&str; 11] = [
    "n",
    "seed",
    "steps",
    "guidance",
    "clip_skip",
    "strength",
    "width",
    "height",
    "partial_images",
    "partial_every",
    "output_compression",
];

/// An edit sent as `multipart/form-data` of `content_type`: its text fields
/// read as [`parse`] reads a JSON body's (a number as a number, `trace` as a
/// boolean), its files `image[]` (or `image`) its references, in order, and
/// `mask` its mask.
pub fn parse_form<S: Source + ?Sized>(
    content_type: &str,
    body: &S,
) -> Result<ImageRequest, ApiError> {
    let form = Form::parse(content_type, body)?;
    let mut fields = Map::new();
    let mut references = Vec::new();
    let (mut init, mut mask) = (None, None);
    for part in &form.parts {
        match part.name.as_str() {
            "image" | "image[]" => {
                if part.len == 0 {
                    return Err(invalid("an `image` of the form is empty", "image"));
                }
                references.push(Reference::Part(part.clone()));
            }
            name @ ("init_image" | "mask") => {
                let held = if name == "mask" { &mut mask } else { &mut init };
                if part.len == 0 || held.is_some() {
                    return Err(invalid(format!("the form's `{name}` is one picture"), name));
                }
                *held = Some(Reference::Part(part.clone()));
            }
            name => {
                let text = form.text_of(part)?;
                let text = text.trim();
                let value = match name {
                    _ if NUMBERS.contains(&name) => text
                        .parse::<serde_json::Number>()
                        .map_or_else(|_| Value::String(text.into()), Value::Number),
                    "trace" | "stream" | "images_fit" => match text {
                        "true" => Value::Bool(true),
                        "false" => Value::Bool(false),
                        other => Value::String(other.into()),
                    },
                    "loras" | "look" | "control" | "extend" => serde_json::from_str(text)
                        .map_err(|_| invalid(format!("`{name}` must be JSON"), name))?,
                    _ => Value::String(text.into()),
                };
                fields.insert(name.into(), value);
            }
        }
    }
    let mut req = self::fields(&Value::Object(fields))?;
    (req.references, req.init, req.mask) = (references, init, mask);
    started(req)
}

/// A 400 for a request that names no `steps`, of a model that states no count
/// of its own.
#[must_use]
pub fn steps_required() -> ApiError {
    invalid(
        "`steps` is required: this model states no number of its own",
        "steps",
    )
}

/// A 400 for a `sampler` the model does not sample with, naming those it
/// does (`offered`, its own first).
#[must_use]
pub fn sampler_refused(name: &str, offered: &[&str]) -> ApiError {
    let offered: Vec<String> = offered.iter().map(|name| format!("`{name}`")).collect();
    invalid(
        format!(
            "this model does not sample with `{name}`; its `sampler` is {}",
            offered.join(", ")
        ),
        "sampler",
    )
}

/// A 400 for a `clip_skip` the model reads no prompt at: it reads its by the
/// layers `offered` of a CLIP, or by none (`None`).
#[must_use]
pub fn clip_skip_refused(asked: u32, offered: Option<(u32, u32)>) -> ApiError {
    let why = match offered {
        Some((least, most)) => {
            format!("`clip_skip` must be {least} to {most} for this model, not {asked}")
        }
        None => "this model reads no prompt by a CLIP; leave `clip_skip` out".to_string(),
    };
    invalid(why, "clip_skip")
}

/// A 400 for a size whose denoising pass binds more rows than one fire of
/// this deployment carries (`max`, `model.max-pass-rows()`), or more in one
/// lane than a lane's seat holds (`seat`, `model.max-sequence-tokens()`; 0:
/// unbounded), naming the figures: a request too large for the deployment,
/// not a server fault. (Its driver names the size that is drawn.)
pub fn rows_fit(total: u32, widest: u32, max: u32, seat: u32) -> Result<(), ApiError> {
    if total > max {
        return Err(invalid(
            format!(
                "this `size` denoises {total} rows in one pass; this deployment carries at \
                 most {max}"
            ),
            "size",
        ));
    }
    if seat > 0 && widest > seat {
        return Err(invalid(
            format!(
                "this `size` denoises {widest} rows in one picture; a sequence of this \
                 deployment holds at most {seat}"
            ),
            "size",
        ));
    }
    Ok(())
}

/// A 400 for a pass one group of which (a prompt's lanes: its latent and
/// the references read beside it) binds more pictures or clips than one
/// fire of this deployment carries (`most`, `model.max-pass-clips()`; 0:
/// unbounded), naming both: its driver fires a request's groups apart past
/// the seat, so only a group alone past it is refused.
pub fn clips_fit(clips: u32, most: u32) -> Result<(), ApiError> {
    if most > 0 && clips > most {
        return Err(ApiError::openai(
            format!(
                "this request denoises {clips} pictures or clips at once (its output and the \
                 references read beside it); this deployment carries at most {most} in one \
                 pass: a larger memory budget serves it, as do fewer references where it has any"
            ),
            None,
        ));
    }
    Ok(())
}

/// A 400 for a pass one group of which reads more voxel rows (its picture's
/// latents and its references') than one fire of this deployment carries
/// (`most`, `model.max-pass-voxels()`; 0: unbounded), naming both.
pub fn pass_voxels_fit(voxels: u32, most: u32) -> Result<(), ApiError> {
    if most > 0 && voxels > most {
        return Err(invalid(
            format!(
                "this `size` denoises {voxels} latents in one pass; this deployment carries at \
                 most {most}"
            ),
            "size",
        ));
    }
    Ok(())
}

/// A 400 for a size whose `voxels` latents a lane are past the `most` the
/// model's `reading` reads a lane (its `latents` input's `most`), naming
/// both: a request too large for the model, not a server fault (its driver
/// names the size that is drawn). `largest` is the largest picture its meta
/// states: the model's own bound where its release's code refuses past it,
/// else this deployment's seat is.
pub fn voxels_fit(
    reading: &str,
    voxels: u32,
    most: u32,
    largest: Option<Largest<'_>>,
) -> Result<(), ApiError> {
    if voxels <= most {
        return Ok(());
    }
    let bound = match largest {
        // The deployment seats less than the release documents: the room
        // its card leaves past the model's token top.
        Some(Largest {
            latents,
            pixels,
            source,
            enforced,
        }) if most < latents => format!(
            "this deployment's `{reading}` seats at most {most}, what its card's room leaves \
             past the model's token top (the {} {latents}, a picture of {}: {source})",
            if enforced {
                "release documents"
            } else {
                "makers state"
            },
            picture(pixels)
        ),
        // Its makers' largest refuses nothing: what this deployment lays
        // a lane for does.
        Some(Largest {
            latents,
            pixels,
            source,
            enforced: false,
        }) => format!(
            "this deployment's `{reading}` seats at most {most}, what it lays a lane for (its \
             makers state {latents}, a picture of {}: {source}; its release refuses none \
             larger)",
            picture(pixels)
        ),
        Some(Largest { source, .. }) => format!(
            "this model's `{reading}` reads at most {most} (its largest picture, as {source} \
             states it)"
        ),
        None => format!("this model's `{reading}` reads at most {most}"),
    };
    Err(invalid(
        format!("this `size` is {voxels} latents a picture; {bound}"),
        "size",
    ))
}

/// `pixels` as a picture's size: its side where it is a square's, else
/// its megapixels.
fn picture(pixels: u64) -> String {
    let side = pixels.isqrt();
    if side * side == pixels {
        format!("{side}x{side} pixels")
    } else {
        format!("{:.1} megapixels", pixels as f64 / 1e6)
    }
}

/// The reply: each PNG as `b64_json`, the `size` drawn (`WIDTHxHEIGHT`: the
/// request's, or what a request naming none is drawn at), and the trace
/// where one was asked for.
pub fn body(
    created: u64,
    pngs: &[Vec<u8>],
    (width, height): (u32, u32),
    trace: Option<Value>,
) -> String {
    let data: Vec<Value> = pngs
        .iter()
        .map(|png| json!({"b64_json": to_base64(png)}))
        .collect();
    let mut reply = json!({"created": created, "data": data, "size": format!("{width}x{height}")});
    if let Some(trace) = trace {
        reply["trace"] = trace;
    }
    reply.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_wider_than_the_deployment_is_refused_naming_both_figures() {
        assert_eq!(rows_fit(4118, 4096, 65536, 4096), Ok(()));
        assert_eq!(rows_fit(16406, 16384, 65536, 0), Ok(()));
        for (refused, figures) in [
            (rows_fit(65558, 65536, 65536, 4096), ["65558", "65536"]),
            (rows_fit(16406, 16384, 65536, 4096), ["16384", "4096"]),
        ] {
            let refused = refused.unwrap_err();
            assert_eq!(refused.status, 400);
            let message = refused.body["error"]["message"].as_str().unwrap();
            assert!(figures.iter().all(|f| message.contains(f)), "{message}");
            assert_eq!(refused.body["error"]["param"], "size");
        }
    }

    #[test]
    fn a_picture_past_the_latents_a_reading_reads_is_refused_naming_both() {
        assert_eq!(voxels_fit("denoise", 16384, 16384, None), Ok(()));
        let message = |refused: Result<(), ApiError>| {
            let refused = refused.unwrap_err();
            assert_eq!(refused.status, 400);
            assert_eq!(refused.body["error"]["param"], "size");
            refused.body["error"]["message"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        // past the release's own bound: it names the release's source
        let largest = |enforced| {
            Some(Largest {
                latents: 16384,
                pixels: 1048576,
                source: "the card",
                enforced,
            })
        };
        let release = message(voxels_fit("vae.decode", 16641, 16384, largest(true)));
        assert!(
            [
                "16641",
                "16384",
                "vae.decode",
                "the card",
                "largest picture"
            ]
            .iter()
            .all(|f| release.contains(f)),
            "{release}"
        );
        // past what this deployment seats, under the release's: it names
        // both, the deployment's room first
        let seated = message(voxels_fit("vae.decode", 9000, 8192, largest(true)));
        assert!(
            [
                "9000",
                "8192",
                "16384",
                "1024x1024 pixels",
                "the card",
                "this deployment",
                "token top"
            ]
            .iter()
            .all(|f| seated.contains(f)),
            "{seated}"
        );
        // past its makers' largest, which its release does not refuse: the
        // deployment's seat bounds it, named as its, not the model's
        let sized = message(voxels_fit("denoise", 25600, 16384, largest(false)));
        assert!(
            [
                "25600",
                "16384",
                "this deployment",
                "makers state",
                "1024x1024 pixels",
                "refuses none larger"
            ]
            .iter()
            .all(|f| sized.contains(f)),
            "{sized}"
        );
        assert!(!sized.contains("this model's"), "{sized}");
    }

    #[test]
    fn a_prompt_is_read_at_the_layer_asked() {
        let skip = |body: Value| parse(&body).unwrap().clip_skip;
        assert_eq!(skip(json!({"prompt": "x"})), None);
        assert_eq!(skip(json!({"prompt": "x", "clip_skip": null})), None);
        assert_eq!(skip(json!({"prompt": "x", "clip_skip": 2})), Some(2));
        let said = |offered| clip_skip_refused(5, offered).body["error"].clone();
        assert_eq!(said(Some((2, 4)))["param"], "clip_skip");
        assert!(
            said(Some((2, 4)))["message"]
                .as_str()
                .unwrap()
                .contains("2 to 4")
        );
        assert!(said(None)["message"].as_str().unwrap().contains("CLIP"));
    }

    #[test]
    fn what_cannot_be_served_is_refused() {
        let param = |body: Value| parse(&body).unwrap_err().body["error"]["param"].clone();
        assert_eq!(param(json!({})), "prompt");
        assert_eq!(param(json!({"prompt": "x", "n": 0})), "n");
        assert_eq!(param(json!({"prompt": "x", "n": 11})), "n");
        assert_eq!(param(json!({"prompt": "x", "size": "big"})), "size");
        assert_eq!(
            param(json!({"prompt": "x", "response_format": "url"})),
            "response_format"
        );
        assert_eq!(
            param(json!({"prompt": "x", "output_format": "jpeg"})),
            "output_format"
        );
        assert_eq!(param(json!({"prompt": "x", "trace": 1})), "trace");
        assert_eq!(
            param(json!({"prompt": "x", "images_fit": "yes"})),
            "images_fit"
        );
        assert_eq!(
            param(json!({"prompt": "x", "images": [{"file_id": "f"}]})),
            "images"
        );
        assert_eq!(
            param(json!({"prompt": "x", "mask": {"image_url": "data:,"}})),
            "mask"
        );
        assert_eq!(param(json!({"prompt": "x", "strength": 1.5})), "strength");
        assert_eq!(
            param(json!({"prompt": "x", "negative_prompt": 1})),
            "negative_prompt"
        );
        assert_eq!(param(json!({"prompt": "x", "sampler": 1})), "sampler");
        assert_eq!(param(json!({"prompt": "x", "clip_skip": "2"})), "clip_skip");
    }

    #[test]
    fn a_start_is_extended_by_the_sides_named_and_needs_no_prompt() {
        let png = json!({"image_url": "data:image/png;base64,AAEC"});
        let asked = |extend: Value| parse(&json!({"init_image": png, "extend": extend}));
        let req = asked(json!({"left": 64, "bottom": 128})).unwrap();
        let margins = Margins {
            left: 64,
            bottom: 128,
            ..Margins::default()
        };
        assert_eq!((req.extend, req.prompt.as_str()), (Some(margins), ""));
        assert_eq!(req.init_strength(), crate::start::EXTEND_STRENGTH);
        assert!(req.unread.is_empty());
        for wrong in [
            json!({}),
            json!({"left": 0}),
            json!({"left": -1}),
            json!({"left": 1.5}),
            json!({"left": MAX_PAGE_SIDE}),
            json!({"west": 64}),
            json!([0, 0, 64, 0]),
            json!(64),
        ] {
            let refused = asked(wrong.clone()).unwrap_err();
            assert_eq!(refused.body["error"]["param"], "extend", "{wrong}");
        }
        let alone = parse(&json!({"prompt": "x", "extend": {"left": 64}})).unwrap_err();
        assert_eq!(alone.body["error"]["param"], "extend");
        let none = parse(&json!({"init_image": png, "extend": null})).unwrap_err();
        assert_eq!(none.body["error"]["param"], "prompt");
    }

    #[test]
    fn a_start_is_read_with_its_strength_and_mask_which_are_an_edit_s_without_it() {
        let png = json!({"image_url": "data:image/png;base64,AAEC"});
        let picture = Some(Reference::Picture(Picture::Bytes(vec![0, 1, 2])));
        let req = parse(&json!({"prompt": "x", "init_image": png})).unwrap();
        assert!(req.unread.is_empty() && req.references.is_empty());
        assert_eq!(req.init_strength(), crate::start::DEFAULT_STRENGTH);
        assert_eq!((req.init, req.mask), (picture.clone(), None));
        let req = parse(&json!({"prompt": "x", "init_image": png, "mask": png, "strength": 1}));
        let req = req.unwrap();
        assert_eq!(req.init_strength(), 1.0);
        assert_eq!((req.init, req.mask), (picture.clone(), picture.clone()));
        let refused = |body: Value| parse(&body).unwrap_err().body["error"]["param"].clone();
        for strength in [json!(0), json!(1.5), json!(-0.1), json!("half")] {
            let body = json!({"prompt": "x", "init_image": png, "strength": strength});
            assert_eq!(refused(body), "strength");
        }
        let edit = parse(&json!({"prompt": "x", "images": [png], "mask": png, "strength": 0.5}));
        let edit = edit.unwrap();
        assert_eq!((edit.init, edit.mask), (None, picture));
        assert_eq!((edit.references.len(), edit.strength), (1, Some(0.5)));
        assert_eq!(
            refused(json!({"prompt": "x", "init_image": "a.png"})),
            "init_image"
        );

        let form = |names: &[&str]| {
            let mut form = String::from(
                "--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n\
                 --b\r\nContent-Disposition: form-data; name=\"strength\"\r\n\r\n0.4\r\n",
            );
            for name in names {
                form.push_str(&format!(
                    "--b\r\nContent-Disposition: form-data; name=\"{name}\"; \
                     filename=\"a.png\"\r\n\r\nPNG\r\n"
                ));
            }
            form.push_str("--b--\r\n");
            parse_form("multipart/form-data; boundary=b", form.as_bytes())
        };
        let req = form(&["init_image", "mask"]).unwrap();
        assert!(req.init.is_some() && req.mask.is_some() && req.references.is_empty());
        assert_eq!(req.init_strength(), 0.4);
        let req = form(&["image", "mask"]).unwrap();
        assert!(req.init.is_none() && req.mask.is_some() && req.references.len() == 1);
        for (names, param) in [
            (["init_image", "init_image"], "init_image"),
            (["mask", "mask"], "mask"),
        ] {
            assert_eq!(form(&names).unwrap_err().body["error"]["param"], param);
        }
    }

    #[test]
    fn a_look_is_read_with_its_strength_and_what_of_it_is_read() {
        const URL: &str = "data:image/png;base64,AAEC";
        let look = |strength, reads| Look {
            picture: Reference::Picture(Picture::Bytes(vec![0, 1, 2])),
            strength,
            reads,
        };
        let asked = json!([
            {"image_url": URL},
            {"image_url": URL, "strength": 1.5, "reads": "style"},
        ]);
        let want = [look(DEFAULT_LOOK, Reads::All), look(1.5, Reads::Style)];
        let req = parse(&json!({"prompt": "x", "look": asked})).unwrap();
        assert!(req.unread.is_empty() && req.references.is_empty());
        assert_eq!(req.looks, want);
        assert_eq!(parse(&json!({"prompt": "x"})).unwrap().looks, []);

        let form = format!(
            "--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n\
             --b\r\nContent-Disposition: form-data; name=\"look\"\r\n\r\n{asked}\r\n--b--\r\n"
        );
        let form = parse_form("multipart/form-data; boundary=b", form.as_bytes());
        assert_eq!(form.unwrap().looks, want);

        for wrong in [
            json!({"image_url": URL}),
            json!([{"strength": 1}]),
            json!([{"image_url": URL, "strength": 0}]),
            json!([{"image_url": URL, "strength": 2.5}]),
            json!([{"image_url": URL, "reads": "colour"}]),
            json!([{"image_url": URL, "weight": 0.5}]),
        ] {
            let refused = parse(&json!({"prompt": "x", "look": wrong})).unwrap_err();
            assert_eq!(refused.body["error"]["param"], "look", "{wrong}");
        }
    }

    #[test]
    fn a_control_is_read_with_its_strength_and_the_steps_it_counts_in() {
        const URL: &str = "data:image/png;base64,AAEC";
        let control = |kind: Option<&str>, strength, start, end| Control {
            name: "pose".into(),
            kind: kind.map(Into::into),
            picture: Reference::Picture(Picture::Bytes(vec![0, 1, 2])),
            strength,
            start,
            end,
        };
        let asked = json!([
            {"name": "pose", "image_url": URL},
            {"name": "pose", "image_url": URL, "strength": 0.5, "start": 0.25, "end": 0.75,
             "kind": "depth"},
        ]);
        let want = [
            control(None, 1.0, 0.0, 1.0),
            control(Some("depth"), 0.5, 0.25, 0.75),
        ];
        let req = parse(&json!({"prompt": "x", "control": asked})).unwrap();
        assert!(req.unread.is_empty() && req.references.is_empty());
        assert_eq!(req.controls, want);
        assert_eq!(parse(&json!({"prompt": "x"})).unwrap().controls, []);

        let form = format!(
            "--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n\
             --b\r\nContent-Disposition: form-data; name=\"control\"\r\n\r\n{asked}\r\n--b--\r\n"
        );
        let form = parse_form("multipart/form-data; boundary=b", form.as_bytes());
        assert_eq!(form.unwrap().controls, want);

        for wrong in [
            json!({"name": "a", "image_url": URL}),
            json!([{"image_url": URL}]),
            json!([{"name": "a", "strength": 1}]),
            json!([{"name": "a", "image_url": URL, "strength": 0}]),
            json!([{"name": "a", "image_url": URL, "strength": 2.5}]),
            json!([{"name": "a", "image_url": URL, "start": 0.5, "end": 0.5}]),
            json!([{"name": "a", "image_url": URL, "end": 1.5}]),
            json!([{"name": "a", "image_url": URL, "start": "0"}]),
            json!([{"name": "a", "image_url": URL, "weight": 0.5}]),
            json!([{"name": "a", "image_url": URL, "kind": 1}]),
        ] {
            let refused = parse(&json!({"prompt": "x", "control": wrong})).unwrap_err();
            assert_eq!(refused.body["error"]["param"], "control", "{wrong}");
        }
    }

    #[test]
    fn a_sampler_is_read_by_name_and_refused_naming_those_there_are() {
        let sampler = |body: Value| {
            let req = parse(&body).unwrap();
            assert!(req.unread.is_empty(), "{:?}", req.unread);
            req.sampler
        };
        assert_eq!(sampler(json!({"prompt": "x"})), None);
        assert_eq!(sampler(json!({"prompt": "x", "sampler": null})), None);
        assert_eq!(
            sampler(json!({"prompt": "x", "sampler": "dpmpp_2m"})).as_deref(),
            Some("dpmpp_2m")
        );
        let refused = sampler_refused("ddim", &["euler", "dpmpp_2m"]);
        assert_eq!(refused.status, 400);
        assert_eq!(refused.body["error"]["param"], "sampler");
        let message = refused.body["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("`ddim`") && message.ends_with("`euler`, `dpmpp_2m`"),
            "{message}"
        );
    }

    /// `width` and `height` stand in for their sides of `size` (or of the
    /// default), never against it; the fields this route cannot serve are
    /// refused by name where they ask for it, their defaults and null
    /// passing; a key nothing reads is named as unread.
    #[test]
    fn the_fields_a_picture_is_drawn_by_are_read_or_refused_by_name() {
        let req = |body: Value| parse(&body).unwrap();
        let refused = |body: Value| parse(&body).unwrap_err().body["error"]["param"].clone();
        let side = |body: Value| {
            let req = req(body);
            (req.width, req.height, req.sized)
        };
        assert_eq!(
            side(json!({"prompt": "x", "width": 512})),
            (512, 1024, true)
        );
        assert_eq!(
            side(json!({"prompt": "x", "height": 512, "size": "auto"})),
            (1024, 512, true)
        );
        assert_eq!(
            side(json!({"prompt": "x", "size": "768x512", "width": 768, "height": 512})),
            (768, 512, true)
        );
        assert_eq!(
            refused(json!({"prompt": "x", "size": "768x512", "width": 512})),
            "width"
        );
        assert_eq!(refused(json!({"prompt": "x", "height": 0})), "height");
        assert_eq!(
            refused(json!({"prompt": "x", "num_inference_steps": 4})),
            "num_inference_steps"
        );
        assert_eq!(
            refused(json!({"prompt": "x", "guidance_scale": 4.0})),
            "guidance_scale"
        );
        for (key, served, not) in [
            ("background", json!("opaque"), json!("red")),
            ("background", json!("transparent"), json!(true)),
            ("stream", json!(false), json!("yes")),
            ("partial_images", json!(0), json!(2)),
            ("output_compression", json!(100), json!(80)),
            ("input_fidelity", json!("low"), json!("high")),
        ] {
            for passes in [served, Value::Null] {
                assert!(parse(&json!({"prompt": "x", key: passes})).is_ok(), "{key}");
            }
            assert_eq!(refused(json!({"prompt": "x", key: not})), key);
        }
        let mut unread = req(json!({
            "prompt": "x", "quality": "hd", "style": "vivid", "user": "u", "moderation": "low",
            "seeds": 3
        }))
        .unread;
        unread.sort();
        assert_eq!(unread, ["quality", "seeds", "style"]);
    }

    /// A negative prompt is read as written, spaces and all; an empty one is
    /// as none is to the sampler, which reads the empty prompt for both.
    #[test]
    fn a_vae_is_read_by_name_and_refused_naming_those_there_are() {
        let vae = |body: Value| parse(&body).unwrap().vae;
        assert_eq!(vae(json!({"prompt": "x"})), None);
        assert_eq!(vae(json!({"prompt": "x", "vae": null})), None);
        let named = vae(json!({"prompt": "x", "vae": "soft"}));
        assert_eq!(named.as_deref(), Some("soft"));
        let wrong = parse(&json!({"prompt": "x", "vae": 1})).unwrap_err();
        assert_eq!(wrong.body["error"]["param"], "vae");
        for (held, says) in [(vec![], "its own alone"), (vec!["soft".into()], "`soft`")] {
            let refused = vae_refused("sharp", &held);
            assert_eq!(refused.status, 400);
            assert_eq!(refused.body["error"]["param"], "vae");
            let message = refused.body["error"]["message"].as_str().unwrap();
            assert!(message.contains(says), "{message}");
        }
    }

    #[test]
    fn loras_are_read_by_name_and_weight() {
        let lora = |name: &str, weight: f32| Lora {
            name: name.into(),
            weight,
        };
        let loras = |loras: Value| parse(&json!({"prompt": "x", "loras": loras}));
        assert_eq!(parse(&json!({"prompt": "x"})).unwrap().loras, []);
        assert_eq!(loras(Value::Null).unwrap().loras, []);
        assert_eq!(loras(json!([])).unwrap().loras, []);
        assert_eq!(
            loras(json!([{"name": "ink", "weight": 0.8}, {"name": "pixel"}, {"name": "x", "weight": -1}]))
                .unwrap()
                .loras,
            [lora("ink", 0.8), lora("pixel", 1.0), lora("x", -1.0)]
        );
        for wrong in [
            json!("ink"),
            json!(["ink"]),
            json!([{"weight": 1}]),
            json!([{"name": ""}]),
            json!([{"name": "ink", "weight": "strong"}]),
            json!([{"name": "ink", "weight": 1e300}]),
            json!([{"name": "ink", "strength": 0.5}]),
        ] {
            let refused = loras(wrong.clone()).expect_err(&wrong.to_string());
            assert_eq!(refused.status, 400);
            assert_eq!(refused.body["error"]["param"], "loras", "{wrong}");
        }
        let form = |loras: &str| {
            let part = |name: &str, text: &str| {
                format!("--b\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{text}\r\n")
            };
            let form = format!("{}{}--b--\r\n", part("prompt", "x"), part("loras", loras));
            parse_form("multipart/form-data; boundary=b", form.as_bytes())
        };
        assert_eq!(
            form(r#"[{"name": "ink", "weight": 0.5}]"#).unwrap().loras,
            [lora("ink", 0.5)]
        );
        assert_eq!(form("ink").unwrap_err().body["error"]["param"], "loras");
    }

    #[test]
    fn a_negative_prompt_is_read_as_written() {
        let negative = |body: Value| parse(&body).unwrap().negative_prompt;
        assert_eq!(negative(json!({"prompt": "x"})), None);
        assert_eq!(
            negative(json!({"prompt": "x", "negative_prompt": null})),
            None
        );
        for text in ["", "  ", "red"] {
            assert_eq!(
                negative(json!({"prompt": "x", "negative_prompt": text})),
                Some(text.to_string())
            );
        }
    }

    #[test]
    fn an_edit_reads_its_pictures_from_json_or_its_form() {
        let req = parse(&json!({
            "prompt": "make it red",
            "images": [{"image_url": "data:image/png;base64,AAEC"}, {"image_url": "https://x/y.png"}],
        }))
        .unwrap();
        assert!(!req.sized && !req.images_fit);
        assert_eq!(
            req.references,
            [
                Reference::Picture(Picture::Bytes(vec![0, 1, 2])),
                Reference::Picture(Picture::Remote("https://x/y.png".into())),
            ]
        );

        let form = concat!(
            "--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nmake it red\r\n",
            "--b\r\nContent-Disposition: form-data; name=\"size\"\r\n\r\n512x384\r\n",
            "--b\r\nContent-Disposition: form-data; name=\"seed\"\r\n\r\n7\r\n",
            "--b\r\nContent-Disposition: form-data; name=\"images_fit\"\r\n\r\ntrue\r\n",
            "--b\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"a.png\"\r\n",
            "Content-Type: image/png\r\n\r\nPNG1\r\n",
            "--b\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"b.png\"\r\n\r\nPNG22\r\n",
            "--b--\r\n",
        );
        let req = parse_form("multipart/form-data; boundary=b", form.as_bytes()).unwrap();
        assert_eq!(
            (req.prompt.as_str(), req.width, req.height, req.seed),
            ("make it red", 512, 384, 7)
        );
        assert!(req.sized && req.images_fit);
        let lens: Vec<u64> = (req.references.iter())
            .map(|r| match r {
                Reference::Part(part) => part.len,
                Reference::Picture(_) => 0,
            })
            .collect();
        assert_eq!(lens, [4, 5]);

        // a mask of references, which are not painted on
        let masked = concat!(
            "--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n",
            "--b\r\nContent-Disposition: form-data; name=\"mask\"; filename=\"m.png\"\r\n\r\nM\r\n",
            "--b--\r\n",
        );
        let req = parse_form("multipart/form-data; boundary=b", masked.as_bytes()).unwrap();
        assert!(matches!(req.mask, Some(Reference::Part(part)) if part.len == 1));
    }
}

//! `/v1/images/generations` and `/v1/images/edits`: a prompt in,
//! and the pictures it edits, `n` pictures out as base64 PNGs (`b64_json`).
//!
//! An edit's pictures are its references: the files of its form (`image[]`,
//! or `image`), or, in a JSON body, `images`, each `{"image_url": ...}`, a
//! base64 `data:` URL or an http(s) one ([`Reference`]). `strength`, a
//! fraction, starts the drawing from its picture noised that far instead, and
//! `mask`, a picture like them, keeps to its transparent pixels what is drawn
//! anew. `loras` names adapters of the server's folder of them to draw with,
//! all together, each `{"name": ..., "weight": ...}` ([`Lora`]), and `control`
//! the pictures it is told what to draw by, each beside the ControlNet that
//! reads it ([`Control`]); `look` those it is drawn in the look of ([`Look`]); a form states each as
//! the same JSON in a field. `vae`
//! names the VAE its pictures are decoded by in place of the model's own. Beyond the API's own fields a request may name the sampler's `seed` (0 by default, or, of
//! one that sends pictures, one made of them ([`seed_of`]); the reply states
//! it; picture `i` is seeded `seed + i`), its `steps` and `guidance`, the `sampler` that steps it (one the model states it samples with), `clip_skip`, the layer its CLIP is read at, counted from the last, 1, a `negative_prompt` (the model's
//! release's own by default, where its driver knows one, else the empty one) the sampler guides away from, the blocks that negative skips
//! (`negative_skip_layers`) and `skip_layer_guidance`, of a model whose program skips any, and `trace: true`, which returns
//! what the sampler handed the host. `response_format: "url"` is refused:
//! nothing here hosts a file. `width` and `height` each stand in for their
//! side of `size`, as on the clip route, a `size` saying otherwise refused.
//! `stream` answers in events, each picture shown as it is drawn as
//! `partial_images` or `partial_every` says ([`crate::partial`]).
//! What asks for a picture this route does not draw is refused by name
//! (an `output_compression` below 100, `input_fidelity: high`, another
//! API's `num_inference_steps` or `guidance_scale`, and in a JSON body a
//! form's `image`), and so is an edit that sends no picture
//! ([`ImageRequest::edits`]); any other key it does not read passes, named in
//! a log.

use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};

use crate::error::ApiError;
use crate::image::{Picture, to_base64};
use crate::multipart::{Form, Part, Source};
use crate::numbers;
use crate::partial::{self, Partials};

/// The most pictures one request makes, as OpenAI's DALL·E 2 allows.
pub const MAX_IMAGES: u32 = 10;
/// The size a request that names none (or `auto`) gets.
pub const DEFAULT_SIZE: (u32, u32) = (1024, 1024);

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
    /// The model it names: an adapter served beside the route's own, or that.
    pub model: Option<String>,
    /// The adapters of the server's folder it is drawn with, all together.
    pub loras: Vec<Lora>,
    pub prompt: String,
    /// The text its pictures are guided away from, where named.
    pub negative_prompt: Option<String>,
    pub n: u32,
    pub width: u32,
    pub height: u32,
    pub seed: u32,
    /// Whether the request names its `seed`.
    pub seeded: bool,
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    /// The blocks its unconditional skips in place of the model's own
    /// (`[]`: none).
    pub negative_skip_layers: Option<Vec<u32>>,
    pub skip_layer_guidance: Option<SkipLayerGuidance>,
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
    /// How far its picture is noised before the drawing goes on from it, in
    /// (0, 1]: a picture so named is where the drawing starts, no reference.
    pub strength: Option<f64>,
    /// The picture whose transparent pixels say what is drawn anew.
    pub mask: Option<Reference>,
    /// The pictures it is told what to draw by.
    pub controls: Vec<Control>,
    /// The pictures it is drawn in the look of (`look`).
    pub looks: Vec<Look>,
    /// The VAE that decodes its pictures (`vae`), by its file's name in the
    /// server's folder; `None`, the model's own.
    pub vae: Option<String>,
    /// What it is shown of its pictures as they are drawn; answered whole
    /// where `None`.
    pub stream: Option<Partials>,
    /// The keys it names that nothing here reads (a log names them, never
    /// their values, which may hold a user's text).
    pub unread: Vec<String>,
}

/// An adapter a request picks by its file's name in the server's folder, and
/// how strongly it is added (1, where not stated: as it was trained).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lora {
    pub name: String,
    #[serde(default = "whole")]
    pub weight: f32,
}

/// A picture a request is told what to draw by (its lines, a pose, a depth),
/// how strongly, and in which part of the steps, from 0 to 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Control {
    /// The ControlNet that reads it, by its file's name in the server's folder.
    pub name: String,
    /// The kind of picture it is, for a ControlNet that reads many.
    pub kind: Option<String>,
    pub picture: Reference,
    pub strength: f32,
    pub start: f32,
    pub end: f32,
}

/// What of a picture a drawing takes the look of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reads {
    /// All the model reads in it: its style, and something of what it shows and
    /// how that is laid out.
    #[default]
    All,
    /// Its style, and little of what it shows.
    Style,
}

impl Reads {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Reads::All => "all",
            Reads::Style => "style",
        }
    }
}

/// A picture a request is drawn in the look of, and how strongly.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    /// The IP-Adapter that reads it, by its file's name in the server's folder.
    pub name: String,
    pub picture: Reference,
    pub strength: f32,
    pub reads: Reads,
}

/// The strength of a look that states none: past it a picture's subject starts to
/// stand in for the prompt's.
pub const DEFAULT_LOOK: f32 = 0.6;
/// The most a look's strength is.
pub const MOST_LOOK: f32 = 2.0;

/// The most a control's strength is.
pub const MOST_CONTROL: f32 = 2.0;

/// Skip-layer guidance: the prompt denoised once more without `layers`, and
/// pushed away from by `scale` (either left out: no such pass), from `start`
/// to `stop`, fractions of the steps, in which the unconditional skips its
/// own too.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkipLayerGuidance {
    #[serde(default)]
    pub layers: Vec<u32>,
    #[serde(default)]
    pub scale: f32,
    #[serde(default)]
    pub start: f32,
    #[serde(default = "whole")]
    pub stop: f32,
}

fn whole() -> f32 {
    1.0
}

/// What `key` names, read as `T`: a value, or, in a form, its JSON.
fn read_as<T: DeserializeOwned>(
    body: &Map<String, Value>,
    key: &str,
    what: &str,
) -> Result<Option<T>, ApiError> {
    let read = match body.get(key) {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(text)) => serde_json::from_str(text),
        Some(value) => T::deserialize(value),
    };
    read.map(Some)
        .map_err(|why| invalid(format!("`{key}` is {what}: {why}"), key))
}

/// The `loras` a request names, in order.
fn loras(body: &Map<String, Value>) -> Result<Vec<Lora>, ApiError> {
    const KEY: &str = "loras";
    let what = "a list of `{\"name\", \"weight\"}`";
    let read: Vec<Lora> = read_as(body, KEY, what)?.unwrap_or_default();
    match read
        .iter()
        .any(|lora| lora.name.is_empty() || !lora.weight.is_finite())
    {
        true => Err(invalid(
            format!("`{KEY}` is {what}: a name, and a number"),
            KEY,
        )),
        false => Ok(read),
    }
}

/// The pictures a request names to be told what to draw by, in order.
fn controls(body: &Map<String, Value>) -> Result<Vec<Control>, ApiError> {
    const KEY: &str = "control";
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Named {
        name: String,
        kind: Option<String>,
        image_url: String,
        #[serde(default = "whole")]
        strength: f32,
        #[serde(default)]
        start: f32,
        #[serde(default = "whole")]
        end: f32,
    }
    let what = "a list of `{\"name\", \"kind\", \"image_url\", \"strength\", \"start\", \"end\"}`";
    let read: Vec<Named> = read_as(body, KEY, what)?.unwrap_or_default();
    (read.into_iter())
        .map(|control| {
            let (strength, start, end) = (control.strength, control.start, control.end);
            let why = if control.name.is_empty() {
                "each `name` is the ControlNet that reads the picture".to_string()
            } else if !(strength > 0.0 && strength <= MOST_CONTROL) {
                format!("each `strength` is a number past 0, {MOST_CONTROL} at most")
            } else if !(0.0 <= start && start < end && end <= 1.0) {
                "each `start` and `end` are fractions of the steps, in that order".to_string()
            } else {
                let named = json!({"image_url": control.image_url});
                return Ok(Control {
                    name: control.name,
                    kind: control.kind.filter(|kind| !kind.is_empty()),
                    picture: named_picture(&named, "each of `control`", KEY)?,
                    strength,
                    start,
                    end,
                });
            };
            Err(invalid(format!("`{KEY}`: {why}"), KEY))
        })
        .collect()
}

/// The pictures a request names to be drawn in the look of, in order.
fn looks(body: &Map<String, Value>) -> Result<Vec<Look>, ApiError> {
    const KEY: &str = "look";
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Named {
        name: String,
        image_url: String,
        #[serde(default = "default_look")]
        strength: f32,
        #[serde(default)]
        reads: Reads,
    }
    fn default_look() -> f32 {
        DEFAULT_LOOK
    }
    let what = "a list of `{\"name\", \"image_url\", \"strength\", \"reads\"}`";
    let read: Vec<Named> = read_as(body, KEY, what)?.unwrap_or_default();
    let one = read.first().map(|look| look.name.clone());
    (read.into_iter())
        .map(|look| {
            let why = if look.name.is_empty() {
                "each `name` is the IP-Adapter that reads the picture".to_string()
            } else if Some(&look.name) != one.as_ref() {
                "one IP-Adapter reads all of a request's pictures: each `name` is the same"
                    .to_string()
            } else if !(look.strength > 0.0 && look.strength <= MOST_LOOK) {
                format!("each `strength` is a number past 0, {MOST_LOOK} at most")
            } else {
                let named = json!({"image_url": look.image_url});
                return Ok(Look {
                    name: look.name,
                    picture: named_picture(&named, "each of `look`", KEY)?,
                    strength: look.strength,
                    reads: look.reads,
                });
            };
            Err(invalid(format!("`{KEY}`: {why}"), KEY))
        })
        .collect()
}

fn skip_layer_guidance(body: &Map<String, Value>) -> Result<Option<SkipLayerGuidance>, ApiError> {
    const KEY: &str = "skip_layer_guidance";
    let what = "`{\"layers\", \"scale\", \"start\", \"stop\"}`";
    let read: Option<SkipLayerGuidance> = read_as(body, KEY, what)?;
    let Some(slg) = &read else {
        return Ok(None);
    };
    let why = if !(slg.scale.is_finite() && slg.scale >= 0.0) {
        "its `scale` is a number from 0"
    } else if !(0.0 <= slg.start && slg.start <= slg.stop && slg.stop <= 1.0) {
        "its `start` and `stop` are fractions of the steps, in that order"
    } else if slg.layers.is_empty() != (slg.scale == 0.0) {
        "its `layers` and its `scale` come together"
    } else {
        return Ok(read);
    };
    Err(invalid(format!("`{KEY}`: {why}"), KEY))
}

impl ImageRequest {
    /// That it sends what `path` asks of it: an edit, a picture. One without
    /// would be drawn of its prompt alone, as if its picture had been read.
    pub fn edits(&self, path: &str) -> Result<(), ApiError> {
        if path.trim_end_matches('/') == "/v1/images/edits" && self.references.is_empty() {
            return Err(invalid(
                "an edit sends the pictures it edits: `images`, each `{\"image_url\": ...}`, or \
                 a form's files `image[]`; `/v1/images/generations` draws a prompt alone",
                "images",
            ));
        }
        Ok(())
    }
}

/// The keys of a request the route reads, or passes as nothing to do
/// (`user`, `moderation`); any other is unread, and logged by name.
const KEYS: [&str; 34] = [
    "loras",
    "control",
    "look",
    "vae",
    "negative_skip_layers",
    "skip_layer_guidance",
    "strength",
    "model",
    "prompt",
    "negative_prompt",
    "n",
    "size",
    "width",
    "height",
    "mask",
    "images",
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

/// Whether a request names its `seed`.
#[must_use]
pub fn names_seed(body: &Map<String, Value>) -> bool {
    body.get("seed").is_some_and(|seed| !seed.is_null())
}

/// The seed of a drawing that reads `read` (a picture, a clip, a sound) and
/// names none: made of what the request sends of them, a URL as it is
/// written, and of its `prompt`, so the same request draws the same. At the
/// default an edit of a picture drawn at the default would start from the
/// very noise that picture was made of, and is ruined. `body` is the
/// request's, which a form's files are slices of.
pub fn seed_of(
    prompt: &str,
    read: &[&Reference],
    body: &inferlet::serve::Blob,
) -> Result<u32, String> {
    let mut parts = vec![prompt.as_bytes().to_vec()];
    for reference in read {
        parts.push(match reference {
            Reference::Picture(Picture::Bytes(bytes)) => bytes.clone(),
            Reference::Picture(Picture::Remote(url)) => url.clone().into_bytes(),
            Reference::Part(part) => part.blob(body).map_err(|e| e.0)?.bytes(),
        });
    }
    Ok(seed_over(&parts))
}

/// FNV-1a over `parts`, each behind its length, folded into 31 bits (picture
/// `i` adds `i`) and never the default, 0.
fn seed_over(parts: &[Vec<u8>]) -> u32 {
    let turned = |hash: u64, byte: &u8| (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
    let hash = parts.iter().fold(0xcbf2_9ce4_8422_2325, |hash, part| {
        let hash = (part.len() as u64).to_le_bytes().iter().fold(hash, turned);
        part.iter().fold(hash, turned)
    });
    (((hash >> 32) ^ hash) as u32 >> 1).max(1)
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
    let Some(body) = body.as_object() else {
        return Err(ApiError::openai("the body must be a JSON object", None));
    };
    let prompt = match body.get("prompt") {
        Some(Value::String(p)) if !p.is_empty() => p.clone(),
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
        // (a form's names for its files, which a JSON body's pictures lack)
        ("image", "images"),
        ("image[]", "images"),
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
    let mask = match body.get("mask") {
        None | Some(Value::Null) => None,
        Some(mask) => Some(named_picture(mask, "`mask`", "mask")?),
    };
    let references = match body.get("images") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(images)) => images
            .iter()
            .map(|image| named_picture(image, "each of `images`", "images"))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(invalid("`images` must be an array", "images")),
    };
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
    let guidance = numbers::read(body, "guidance", &numbers::GUIDANCE)?;
    let trace = match body.get("trace") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(invalid("`trace` must be a boolean", "trace")),
    };
    let vae = match body.get("vae") {
        None | Some(Value::Null) => None,
        Some(Value::String(name)) if name.is_empty() => None,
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
        n,
        width,
        height,
        seed: uint(body, "seed")?.unwrap_or(0),
        seeded: names_seed(body),
        steps: uint(body, "steps")?,
        guidance,
        model: body
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string),
        negative_skip_layers: read_as(body, "negative_skip_layers", "a list of blocks, by number")?,
        skip_layer_guidance: skip_layer_guidance(body)?,
        sampler,
        clip_skip: uint(body, "clip_skip")?,
        trace,
        sized,
        background,
        references,
        loras: loras(body)?,
        controls: controls(body)?,
        looks: looks(body)?,
        vae,
        strength: strength(body)?,
        mask,
        stream,
        unread,
    })
}

/// The form fields read as numbers, as a JSON body states them.
const NUMBERS: [&str; 11] = [
    "n",
    "strength",
    "seed",
    "steps",
    "guidance",
    "clip_skip",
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
    let mut mask = None;
    for part in &form.parts {
        match part.name.as_str() {
            "image" | "image[]" => {
                if part.len == 0 {
                    return Err(invalid("an `image` of the form is empty", "image"));
                }
                references.push(Reference::Part(part.clone()));
            }
            "mask" => {
                if part.len == 0 {
                    return Err(invalid("the `mask` of the form is empty", "mask"));
                }
                mask = Some(Reference::Part(part.clone()));
            }
            name => {
                let text = form.text_of(part)?;
                let text = text.trim();
                let value = match name {
                    _ if NUMBERS.contains(&name) => text
                        .parse::<serde_json::Number>()
                        .map_or_else(|_| Value::String(text.into()), Value::Number),
                    "trace" | "stream" => match text {
                        "true" => Value::Bool(true),
                        "false" => Value::Bool(false),
                        other => Value::String(other.into()),
                    },
                    _ => Value::String(text.into()),
                };
                fields.insert(name.into(), value);
            }
        }
    }
    let mut req = parse(&Value::Object(fields))?;
    (req.references, req.mask) = (references, mask);
    Ok(req)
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
/// request's, or what a request naming none is drawn at), `drawn_smaller`
/// where that is `smaller` than its default, `reference_smaller` where its
/// references were `read_smaller` than their model reads them, the `seed` the first was drawn
/// at, where it was drawn from noise, and the trace where one was asked for.
pub fn body(
    created: u64,
    pngs: &[Vec<u8>],
    (width, height): (u32, u32),
    smaller: Option<Value>,
    read_smaller: Option<Value>,
    seed: Option<u32>,
    trace: Option<Value>,
) -> String {
    let data: Vec<Value> = pngs
        .iter()
        .map(|png| json!({"b64_json": to_base64(png)}))
        .collect();
    let mut reply = json!({"created": created, "data": data, "size": format!("{width}x{height}")});
    if let Some(smaller) = smaller {
        reply["drawn_smaller"] = smaller;
    }
    if let Some(smaller) = read_smaller {
        reply["reference_smaller"] = smaller;
    }
    if let Some(seed) = seed {
        reply["seed"] = seed.into();
    }
    if let Some(trace) = trace {
        reply["trace"] = trace;
    }
    reply.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An edit naming no seed is drawn at one of its own: the same for the
    /// same request, another for another picture or prompt, never the
    /// default a picture naming none is drawn at.
    #[test]
    fn an_edit_s_seed_is_made_of_what_it_reads() {
        let of = |prompt: &str, pictures: &[&[u8]]| {
            let read = pictures.iter().map(|picture| picture.to_vec());
            seed_over(
                &[prompt.as_bytes().to_vec()]
                    .into_iter()
                    .chain(read)
                    .collect::<Vec<_>>(),
            )
        };
        let edit = of("make the apple green", &[b"apple"]);
        assert_eq!(edit, of("make the apple green", &[b"apple"]));
        assert_ne!(edit, of("make the apple green", &[b"plate"]));
        assert_ne!(edit, of("make the apple red", &[b"apple"]));
        assert_ne!(of("x", &[b"ab", b"c"]), of("x", &[b"a", b"bc"]));
        assert!((1..1 << 31).contains(&edit));
    }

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
    fn a_request_names_the_model_it_is_drawn_by() {
        let model = |body: Value| parse(&body).unwrap().model;
        assert_eq!(model(json!({"prompt": "x"})), None);
        let named = model(json!({"prompt": "x", "model": "watercolor"}));
        assert_eq!(named.as_deref(), Some("watercolor"));
    }

    #[test]
    fn a_request_names_the_loras_it_is_drawn_with() {
        let loras = |body: Value| parse(&body).map(|read| read.loras);
        let lora = |name: &str, weight: f32| Lora {
            name: name.into(),
            weight,
        };
        assert_eq!(loras(json!({"prompt": "x"})).unwrap(), []);
        let stated = json!([{"name": "ink", "weight": -0.5}, {"name": "pixel"}]);
        let named = [lora("ink", -0.5), lora("pixel", 1.0)];
        for stated in [json!(stated.to_string()), stated] {
            let read = loras(json!({"prompt": "x", "loras": stated}));
            assert_eq!(read.unwrap(), named);
        }
        for wrong in [
            json!("ink"),
            json!(["ink"]),
            json!([{"weight": 1}]),
            json!([{"name": ""}]),
            json!([{"name": "ink", "weight": "1"}]),
            json!([{"name": "ink", "weight": 1e39}]),
            json!([{"name": "ink", "strength": 1}]),
        ] {
            let refused = loras(json!({"prompt": "x", "loras": wrong})).unwrap_err();
            assert_eq!(refused.body["error"]["param"], "loras", "{wrong}");
        }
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
    fn a_look_is_read_with_its_strength_and_what_of_it_is_read() {
        const URL: &str = "data:image/png;base64,AAEC";
        let look = |strength, reads| Look {
            name: "plain".into(),
            picture: Reference::Picture(Picture::Bytes(vec![0, 1, 2])),
            strength,
            reads,
        };
        let asked = json!([
            {"name": "plain", "image_url": URL},
            {"name": "plain", "image_url": URL, "strength": 1.5, "reads": "style"},
        ]);
        let want = [look(DEFAULT_LOOK, Reads::All), look(1.5, Reads::Style)];
        let req = parse(&json!({"prompt": "x", "look": asked})).unwrap();
        assert!(req.unread.is_empty() && req.references.is_empty());
        assert_eq!(req.looks, want);
        assert_eq!(parse(&json!({"prompt": "x"})).unwrap().looks, []);
        let form = parse(&json!({"prompt": "x", "look": asked.to_string()}));
        assert_eq!(form.unwrap().looks, want);

        for wrong in [
            json!({"name": "plain", "image_url": URL}),
            json!([{"image_url": URL}]),
            json!([{"name": "plain"}]),
            json!([{"name": "", "image_url": URL}]),
            json!([{"name": "plain", "image_url": URL, "strength": 0}]),
            json!([{"name": "plain", "image_url": URL, "strength": 2.5}]),
            json!([{"name": "plain", "image_url": URL, "reads": "colour"}]),
            json!([{"name": "plain", "image_url": URL, "weight": 0.5}]),
            json!([{"name": "a", "image_url": URL}, {"name": "b", "image_url": URL}]),
        ] {
            let refused = parse(&json!({"prompt": "x", "look": wrong})).unwrap_err();
            assert_eq!(refused.body["error"]["param"], "look", "{wrong}");
        }
    }

    #[test]
    fn a_vae_is_read_by_name() {
        let vae = |body: Value| parse(&body).unwrap().vae;
        assert_eq!(vae(json!({"prompt": "x"})), None);
        assert_eq!(vae(json!({"prompt": "x", "vae": null})), None);
        let named = vae(json!({"prompt": "x", "vae": "soft"}));
        assert_eq!(named.as_deref(), Some("soft"));
        let wrong = parse(&json!({"prompt": "x", "vae": 1})).unwrap_err();
        assert_eq!(wrong.body["error"]["param"], "vae");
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

        // (a form states it as the same JSON in a field)
        let form = parse(&json!({"prompt": "x", "control": asked.to_string()}));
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
        // a form's name for its files, which would be drawn past
        for key in ["image", "image[]"] {
            assert_eq!(refused(json!({"prompt": "x", key: "data:,"})), key);
        }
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

    /// An edit that sends no picture is refused, and is no drawing of its
    /// prompt alone; a generation needs none.
    #[test]
    fn an_edit_without_a_picture_is_refused() {
        let plain = parse(&json!({"prompt": "x"})).unwrap();
        for path in ["/v1/images/edits", "/v1/images/edits/"] {
            let why = plain.edits(path).unwrap_err();
            assert_eq!((why.status, why.param()), (400, Some("images")));
        }
        assert_eq!(plain.edits("/v1/images/generations"), Ok(()));
        let picture = json!([{"image_url": "data:image/png;base64,AAEC"}]);
        let edit = parse(&json!({"prompt": "x", "images": picture})).unwrap();
        assert_eq!(edit.edits("/v1/images/edits"), Ok(()));
    }

    /// A negative prompt is read as written, spaces and all; an empty one is
    /// as none is to the sampler, which reads the empty prompt for both.
    #[test]
    fn the_blocks_a_request_skips_are_read_of_json_and_of_a_form() {
        let slg = json!({"layers": [7, 8, 9], "scale": 2.5, "stop": 0.2});
        for slg in [slg.clone(), Value::String(slg.to_string())] {
            let body =
                json!({"prompt": "x", "negative_skip_layers": [], "skip_layer_guidance": slg});
            let read = parse(&body).unwrap();
            assert_eq!(read.negative_skip_layers, Some(vec![]));
            let slg = read.skip_layer_guidance.unwrap();
            assert_eq!((slg.scale, slg.start, slg.stop), (2.5, 0.0, 0.2));
            assert_eq!(slg.layers, [7, 8, 9]);
        }
        for (key, value) in [
            ("negative_skip_layers", json!(22)),
            ("skip_layer_guidance", json!({"layers": [7]})),
            ("skip_layer_guidance", json!({"scale": 2.5})),
            ("skip_layer_guidance", json!({"start": 0.5, "stop": 0.2})),
        ] {
            let mut body = json!({"prompt": "x"});
            body[key] = value;
            assert_eq!(parse(&body).unwrap_err().param(), Some(key), "{body}");
        }
    }

    #[test]
    fn an_edit_reads_its_pictures_from_json_or_its_form() {
        let req = parse(&json!({
            "prompt": "make it red",
            "images": [{"image_url": "data:image/png;base64,AAEC"}, {"image_url": "https://x/y.png"}],
        }))
        .unwrap();
        assert!(!req.sized);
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
        assert!(req.sized);
        let lens: Vec<u64> = (req.references.iter())
            .map(|r| match r {
                Reference::Part(part) => part.len,
                Reference::Picture(_) => 0,
            })
            .collect();
        assert_eq!(lens, [4, 5]);

        let masked = concat!(
            "--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n",
            "--b\r\nContent-Disposition: form-data; name=\"mask\"; filename=\"m.png\"\r\n\r\nM\r\n",
            "--b--\r\n",
        );
        let req = parse_form("multipart/form-data; boundary=b", masked.as_bytes()).unwrap();
        assert!(matches!(req.mask, Some(Reference::Part(part)) if part.len == 1));
    }
}

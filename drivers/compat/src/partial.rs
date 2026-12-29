//! A picture sent as it is drawn (`stream`): what a request asks to be shown
//! of it on the way, and the events it is answered in, OpenAI's own
//! (`image_generation.partial_image`, then `image_generation.completed`; an
//! edit's are `image_edit`'s).
//!
//! OpenAI's `partial_images` asks for up to three pictures on the way. Beside
//! it, `partial_every` asks for one as often as that many seconds (0: each
//! step), however many steps there are: a client that shows a drawing's
//! progress names it in place of a count. Either is answered with small
//! pictures, a pixel a latent, and says the step each is of (`step` of
//! `steps`).

use serde_json::{Map, Value, json};

use crate::error::ApiError;
use crate::image::to_base64;

/// The most `partial_images` asks for, as OpenAI's.
pub const MOST_PARTIAL: u64 = 3;

/// The longest between two of `partial_every`, in seconds.
const LONGEST: f64 = 60.0;

/// What a request asks to be shown of its pictures on the way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Partials {
    /// So many, evenly over the steps.
    Count(u32),
    /// One each time so many seconds are past.
    Every(f32),
}

impl Partials {
    /// Whether step `step` of `steps`, counted from 1, may be shown. The last
    /// is the picture itself, which only one shown by time gets a sight of
    /// while it is decoded.
    #[must_use]
    pub fn shows(self, step: u32, steps: u32) -> bool {
        match self {
            Partials::Every(_) => true,
            Partials::Count(n) => {
                (1..=n).any(|k| step == (k * steps).div_ceil(n + 1)) && step < steps
            }
        }
    }
}

/// What `body` asks of a stream; `None` where it is answered whole.
pub fn asked(body: &Map<String, Value>) -> Result<Option<Partials>, ApiError> {
    let wrong = |why: String, key: &str| Err(ApiError::openai(why, Some(key)));
    let named = |key: &str| body.get(key).filter(|v| !v.is_null());
    let stream = match named("stream") {
        None => false,
        Some(Value::Bool(stream)) => *stream,
        Some(_) => return wrong("`stream` must be true or false".into(), "stream"),
    };
    let count = match named("partial_images") {
        None => None,
        Some(v) => match v.as_u64().filter(|&n| n <= MOST_PARTIAL) {
            Some(n) => Some(n as u32),
            None => {
                let why = format!("`partial_images` must be 0 to {MOST_PARTIAL}, not {v}");
                return wrong(why, "partial_images");
            }
        },
    };
    let every = match named("partial_every") {
        None => None,
        Some(v) => match v.as_f64().filter(|s| (0.0..=LONGEST).contains(s)) {
            Some(s) => Some(s as f32),
            None => {
                let why = format!("`partial_every` must be seconds, 0 to {LONGEST}, not {v}");
                return wrong(why, "partial_every");
            }
        },
    };
    let key = match (count.unwrap_or(0), every) {
        (1.., Some(_)) => {
            let why = "`partial_images` counts the pictures shown on the way and `partial_every` \
                       times them: name one";
            return wrong(why.into(), "partial_every");
        }
        (1.., None) => "partial_images",
        (0, Some(_)) => "partial_every",
        (0, None) => return Ok(stream.then_some(Partials::Count(0))),
    };
    if !stream {
        let why = format!("`{key}` shows a picture on the way, which only a `stream` does");
        return wrong(why, key);
    }
    Ok(Some(every.map_or(
        Partials::Count(count.unwrap_or(0)),
        Partials::Every,
    )))
}

/// The events of one request.
#[derive(Clone, Debug)]
pub struct Events {
    /// Whether it is an edit.
    pub edit: bool,
    /// When it was asked, in Unix seconds.
    pub created: u64,
    /// How many pictures it asks for: past one, each event says which its is
    /// of (`image_index`).
    pub pictures: u32,
}

impl Events {
    fn event(&self, what: &str, png: &[u8], (width, height): (u32, u32), at: u32) -> Value {
        let of = match self.edit {
            true => "image_edit",
            false => "image_generation",
        };
        let mut event = json!({
            "type": format!("{of}.{what}"), "b64_json": to_base64(png), "created_at": self.created,
            "size": format!("{width}x{height}"), "quality": "auto", "background": "opaque",
            "output_format": "png",
        });
        if self.pictures > 1 {
            event["image_index"] = at.into();
        }
        event
    }

    /// Picture `at`, on its way to `size`, seen after `step` of `steps`; the
    /// `index`-th sent of it.
    #[must_use]
    pub fn partial(
        &self,
        png: &[u8],
        size: (u32, u32),
        at: u32,
        index: u32,
        (step, steps): (u32, u32),
    ) -> Value {
        let mut event = self.event("partial_image", png, size, at);
        event["partial_image_index"] = index.into();
        event["step"] = step.into();
        event["steps"] = steps.into();
        event
    }

    /// Picture `at`, drawn.
    #[must_use]
    pub fn completed(&self, png: &[u8], size: (u32, u32), at: u32) -> Value {
        self.event("completed", png, size, at)
    }
}

/// The event a stream already begun ends with where the drawing fails.
#[must_use]
pub fn failed(error: &ApiError) -> Value {
    json!({"type": "error", "error": error.body["error"]})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(body: Value) -> Result<Option<Partials>, String> {
        asked(body.as_object().unwrap())
            .map_err(|e| e.body["error"]["param"].as_str().unwrap().to_owned())
    }

    #[test]
    fn a_picture_is_shown_on_the_way_only_as_a_stream() {
        assert_eq!(read(json!({})), Ok(None));
        assert_eq!(
            read(json!({"stream": false, "partial_images": 0})),
            Ok(None)
        );
        let stream = |more: Value| {
            let mut body = json!({"stream": true});
            body.as_object_mut()
                .unwrap()
                .extend(more.as_object().unwrap().clone());
            read(body)
        };
        assert_eq!(stream(json!({})), Ok(Some(Partials::Count(0))));
        assert_eq!(
            stream(json!({"partial_images": 3})),
            Ok(Some(Partials::Count(3)))
        );
        assert_eq!(
            stream(json!({"partial_every": 1})),
            Ok(Some(Partials::Every(1.0)))
        );
        assert_eq!(
            stream(json!({"partial_every": 0})),
            Ok(Some(Partials::Every(0.0)))
        );
        for (body, param) in [
            (json!({"stream": "yes"}), "stream"),
            (json!({"partial_images": 2}), "partial_images"),
            (json!({"partial_every": 1}), "partial_every"),
            (
                json!({"stream": true, "partial_images": 4}),
                "partial_images",
            ),
            (
                json!({"stream": true, "partial_images": 1.5}),
                "partial_images",
            ),
            (
                json!({"stream": true, "partial_every": -1}),
                "partial_every",
            ),
            (
                json!({"stream": true, "partial_every": "1s"}),
                "partial_every",
            ),
            (
                json!({"stream": true, "partial_every": 1, "partial_images": 2}),
                "partial_every",
            ),
        ] {
            assert_eq!(read(body.clone()), Err(param.to_owned()), "{body}");
        }
    }

    #[test]
    fn a_count_is_spread_over_the_steps_short_of_the_last() {
        let shown = |partials: Partials, steps: u32| -> Vec<u32> {
            (1..=steps)
                .filter(|&step| partials.shows(step, steps))
                .collect()
        };
        assert_eq!(shown(Partials::Count(3), 28), [7, 14, 21]);
        assert_eq!(shown(Partials::Count(1), 9), [5]);
        assert_eq!(shown(Partials::Count(3), 2), [1]);
        assert!(shown(Partials::Count(3), 1).is_empty());
        assert!(shown(Partials::Count(0), 28).is_empty());
        assert_eq!(shown(Partials::Every(1.0), 3), [1, 2, 3]);
    }

    #[test]
    fn events_are_openais_and_say_the_step() {
        let mut events = Events {
            edit: false,
            created: 7,
            pictures: 1,
        };
        let partial = events.partial(b"x", (1024, 768), 0, 2, (5, 28));
        assert_eq!(partial["type"], "image_generation.partial_image");
        assert_eq!(partial["partial_image_index"], 2);
        assert_eq!(
            (&partial["step"], &partial["steps"]),
            (&json!(5), &json!(28))
        );
        assert_eq!(partial["size"], "1024x768");
        assert_eq!(partial["image_index"], Value::Null);
        (events.edit, events.pictures) = (true, 2);
        let done = events.completed(b"x", (1024, 768), 1);
        assert_eq!(done["type"], "image_edit.completed");
        assert_eq!(
            (&done["image_index"], &done["b64_json"]),
            (&json!(1), &json!("eA=="))
        );
        let error = ApiError::openai("too large", Some("size")).stating("code", "size_too_large");
        assert_eq!(failed(&error)["error"]["code"], "size_too_large");
    }
}

//! The opening for an inferlet that draws a picture by this driver's loop with
//! more laid beside it than a request to the driver can name: lanes of its own
//! in each picture's group, its own reading of the prompt, LoRAs it is made
//! with ([`Stage`]). Such an inferlet takes this crate without its `driver`,
//! is mounted at a route of its own, and answers as `/v1/images/generations`
//! does ([`serve`]): everything a request to that names, it takes too, and what
//! is the inferlet's own is under `plugin`.

use compat::image::Picture;
use compat::{ApiError, Incoming, images};
use inferlet::latent::prelude::*;
use inferlet::media::Frames;
use serde_json::Value;

use inferlet::drawing::Modality;

pub use crate::Failed;
pub use crate::reference::encode;
pub use crate::restore::{Band, tile_positions};
pub use crate::sampler::Stream;
pub use crate::slots::{Fill, lay};

/// The key of a request that holds what is the inferlet's own.
pub const PLUGIN: &str = "plugin";

/// What an inferlet lays beside what its request names. Each is asked for once
/// a request, in the order written here.
#[expect(
    async_fn_in_trait,
    reason = "an inferlet runs its futures on one thread"
)]
pub trait Stage {
    /// The LoRAs it draws with, beside those the request names.
    fn loras(&self) -> Vec<images::Lora> {
        Vec::new()
    }

    /// The rows the denoiser reads of `text` as its `context`, and their count;
    /// `None` where it is read as the model states. Asked for each prompt, and
    /// each negative.
    ///
    /// # Errors
    /// The text, or what is read beside it, is refused, or its pass fails.
    fn read(
        &self,
        _pipe: &Pipeline,
        _text: &str,
    ) -> std::result::Result<Option<(Channel, Channel)>, Failed> {
        Ok(None)
    }

    /// The lanes laid in the group of each picture, of `size` (its width and
    /// height, in pixels), past its prompt's and its own.
    ///
    /// # Errors
    /// What they are made of is refused, or a pass that makes them fails.
    async fn lanes(
        &self,
        _pipe: &Pipeline,
        _size: (u32, u32),
    ) -> std::result::Result<Vec<Stream>, Failed> {
        Ok(Vec::new())
    }
}

/// A picture as its request alone says: the driver's own.
pub(crate) struct Plain;

impl Stage for Plain {}

/// Answers the image request `http` with a picture drawn beside what `open`
/// makes of its `plugin` (null where it names none). `args` are the driver's own,
/// as a route that mounts it states them.
///
/// # Errors
/// The response that says why no picture was drawn.
pub async fn serve<S: Stage>(
    http: inferlet::Request,
    args: Value,
    open: impl AsyncFnOnce(Value) -> std::result::Result<S, ApiError>,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let mut incoming = Incoming::of(&http).await?;
    let own = (incoming.body.as_object_mut()).and_then(|body| body.remove(PLUGIN));
    crate::streamed(model::switch("stream").is_some())?;
    let meta = inferlet::meta::meta_value().map_err(ApiError::openai_unservable)?;
    if !matches!(crate::modality_of_model(), Ok(Modality::Image)) {
        return Err(ApiError::openai_unservable("this model draws no pictures").into());
    }
    let args = crate::tile::held(args);
    let template = crate::template::stated(&meta, &args).map_err(ApiError::openai_unservable)?;
    let stage = open(own.unwrap_or_default()).await?;
    crate::serve_image(&incoming, &http, &args, &template, &stage).await
}

/// The pictures of `images`, a list of `{"image_url": "data:…"}`, decoded. One
/// that is at an address is refused: an inferlet reaches none.
///
/// # Errors
/// A picture is not one, or `images` is no such list.
pub fn pictures(images: &Value) -> std::result::Result<Vec<Frames>, ApiError> {
    let refused = |i: usize, why: &str| {
        ApiError::openai(format!("`{PLUGIN}.images` {i}: {why}"), Some(PLUGIN))
    };
    let list = images
        .as_array()
        .ok_or_else(|| refused(0, "no list of images"))?;
    let decoded = list.iter().enumerate().map(|(i, image)| {
        let url = (image["image_url"].as_str()).ok_or_else(|| refused(i, "no `image_url`"))?;
        match compat::image::url(url).map_err(|why| refused(i, &why))? {
            Picture::Bytes(bytes) => {
                Frames::decode(&inferlet::frames::Blob::from_bytes(&bytes, ""))
                    .and_then(|frames| match frames.count() {
                        1 => Ok(frames),
                        _ => frames.frame(0),
                    })
                    .map_err(|why| refused(i, &why))
            }
            Picture::Remote(_) => Err(refused(i, "an image is sent as its bytes")),
        }
    });
    decoded.collect()
}

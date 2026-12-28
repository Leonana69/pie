//! The picture a request starts from (`init_image`), and the region of it
//! that is painted again (`mask`).
//!
//! The picture is laid onto the size drawn (scaled to cover it, its middle
//! kept) and encoded by the VAE that decodes the result. Its latent `x0` is
//! then given the noise of a later step of the schedule, the flow's
//! `(1 - s) · x0 + s · eps` at that step's sigma `s`, and only the steps from
//! there on are run ([`compat::start::steps_run`]). An epsilon model's start
//! at unit variance ([`inferlet::meta::Start`]) is not read here: that is the
//! scale of a sample that is noise alone.
//!
//! Where a mask is given, the latents it keeps are denoised to `x0` at every
//! evaluation, whatever the model predicts there (their velocity is
//! `(x - x0) / s`), so each solver steps them as its own and lands them on
//! `x0`. A VAE does not give a picture back to the byte: the pixels the mask
//! keeps are laid over the drawn ones at the end.

use compat::ApiError;
use compat::images::{ImageRequest, Reference};
use compat::start::{cover, mask_format, over, repainted, size_of};
use inferlet::frames::ImageFormat;
use inferlet::latent::prelude::*;
use inferlet::media::{Filter, Frames};

use crate::{Failed, reference};

fn refused(why: impl Into<String>, param: &str) -> ApiError {
    ApiError::openai(why, Some(param))
}

/// The picture a request starts from and its mask, as sent.
pub struct Opened {
    picture: Frames,
    mask: Option<Frames>,
}

/// The two laid onto the size drawn.
pub struct Laid {
    pub picture: Frames,
    mask: Option<Vec<u8>>,
}

/// What the loop reads of it: the latent it starts from,
/// `[1, h, w, channels]`, and which latents are painted again,
/// `[h · w, 1]` of 1 or 0 (all of them where `None`).
#[derive(Clone, Copy)]
pub struct Start {
    pub latent: Channel,
    pub repaint: Option<Channel>,
}

/// The picture `req` starts from, decoded; `None` where it names none. A
/// model that encodes no picture refuses it by name, before it is fetched.
pub async fn open(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
) -> std::result::Result<Option<Opened>, Failed> {
    let Some(init) = &req.init else {
        return Ok(None);
    };
    if crate::lane("vae.encode", "latents").is_err() {
        let why = "this model starts from no picture: it has no `vae.encode` reading";
        return Err(refused(why, "init_image").into());
    }
    let picture = decoded(init, "init_image", body).await?;
    let mask = match &req.mask {
        None => None,
        Some(mask) => {
            let bytes = reference::fetched(mask, "mask", body).await?;
            mask_format(&bytes.bytes()).map_err(|why| refused(why, "mask"))?;
            let mask = Frames::decode(&bytes).map_err(|why| refused(why, "mask"))?;
            let sides = |of: &Frames| (of.width(), of.height());
            if sides(&mask) != sides(&picture) {
                let ((mw, mh), (w, h)) = (sides(&mask), sides(&picture));
                let why = format!(
                    "a `mask` is as large as its `init_image`: this one is {mw}x{mh}, the \
                     picture {w}x{h}"
                );
                return Err(refused(why, "mask").into());
            }
            Some(mask)
        }
    };
    Ok(Some(Opened { picture, mask }))
}

pub async fn decoded(
    of: &Reference,
    param: &str,
    body: &inferlet::serve::Blob,
) -> std::result::Result<Frames, ApiError> {
    let blob = reference::fetched(of, param, body).await?;
    let frames = Frames::decode(&blob).map_err(|why| refused(why, param))?;
    if frames.count() > 1 {
        return frames.frame(0).map_err(|why| refused(why, param));
    }
    Ok(frames)
}

impl Opened {
    /// The size drawn of it where the request names none
    /// ([`compat::start::size_of`]).
    pub fn size(&self, most: u64, multiple: u32) -> (u32, u32) {
        size_of(
            (self.picture.width(), self.picture.height()),
            most,
            multiple,
        )
    }

    /// Both laid onto `size`. A mask with nothing to paint is refused.
    pub fn laid(self, size: (u32, u32)) -> std::result::Result<Laid, Failed> {
        let picture = covering(self.picture, size, Filter::Lanczos)?;
        let mask = match self.mask {
            None => None,
            // (a filter that rings would paint past the edge of what is asked)
            Some(mask) => {
                let mask = rgb(&covering(mask, size, Filter::Bilinear)?)?;
                if mask.iter().all(|&v| v == 0) {
                    let why = "the `mask` is black all over: white is where it paints";
                    return Err(refused(why, "mask").into());
                }
                Some(mask)
            }
        };
        Ok(Laid { picture, mask })
    }
}

pub fn covering(
    picture: Frames,
    (width, height): (u32, u32),
    filter: Filter,
) -> std::result::Result<Frames, String> {
    let at = cover((picture.width(), picture.height()), (width, height));
    let picture = if at.resize == (picture.width(), picture.height()) {
        picture
    } else {
        picture.resize(at.resize.0, at.resize.1, filter)?
    };
    if at.resize == (width, height) {
        return Ok(picture);
    }
    picture.crop(at.left as i32, at.top as i32, width, height, (0, 0, 0))
}

fn rgb(picture: &Frames) -> std::result::Result<Vec<u8>, String> {
    Ok(picture.encode(ImageFormat::RawRgb8, None)?.bytes())
}

impl Laid {
    /// Its latent, encoded by the VAE `vae` names (the model's own where
    /// `None`), and what its mask repaints, at `sc` pixels a latent.
    pub async fn encoded(
        &self,
        pipe: &Pipeline,
        vae: Option<&str>,
        sc: u32,
    ) -> std::result::Result<Start, Failed> {
        let repaint = self.mask.as_deref().map(|mask| {
            let cells = repainted(mask, self.picture.width(), sc);
            Channel::from_shaped([cells.len() as u32, 1], cells)
        });
        Ok(Start {
            latent: reference::encode(pipe, &self.picture, vae).await?,
            repaint,
        })
    }

    /// `drawn` with what the mask keeps laid over it; as it is without one.
    pub fn over(&self, drawn: Frames) -> std::result::Result<Frames, String> {
        let Some(mask) = &self.mask else {
            return Ok(drawn);
        };
        let whole = over(&rgb(&self.picture)?, &rgb(&drawn)?, mask);
        Frames::from_rgb8(&whole, drawn.width(), drawn.height(), 1, 0.0)
    }
}

//! The small picture a latent looks like before it is decoded: each latent's
//! channels mixed into a red, a green and a blue (`latent.preview`), a pixel
//! a latent. What a model that draws states it by, so that a client is shown
//! a picture while its noise is taken out, with no decode of it.

use serde_json::Value;

/// How a model's latents, as its denoiser reads them, are seen: a colour in
/// [-1, 1] is `bias` and every channel times its `factors`.
#[derive(Clone, Debug, PartialEq)]
pub struct Preview {
    /// What each channel adds of red, green and blue, in the channels' order.
    pub factors: Vec<[f32; 3]>,
    pub bias: [f32; 3],
}

impl Preview {
    /// The one `meta` states (`latent.preview`), of a latent of `channels`;
    /// `None` where it states none.
    ///
    /// # Errors
    ///
    /// One whose `factors` are not three numbers a channel, or its `bias` not
    /// three.
    pub fn of(meta: &Value, channels: u32) -> Result<Option<Preview>, String> {
        let Some(stated) = meta.pointer("/latent/preview") else {
            return Ok(None);
        };
        let factors: Option<Vec<[f32; 3]>> = (stated["factors"].as_array())
            .and_then(|rows| rows.iter().map(colour).collect())
            .filter(|rows: &Vec<_>| u32::try_from(rows.len()) == Ok(channels));
        let (Some(factors), Some(bias)) = (factors, colour(&stated["bias"])) else {
            return Err(format!(
                "`latent.preview` states `factors`, a red, a green and a blue for each of the \
                 latent's {channels} channels, and a `bias` of three, not {stated}"
            ));
        };
        Ok(Some(Preview { factors, bias }))
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a stated factor is read at the f32 the guest computes in"
)]
fn colour(stated: &Value) -> Option<[f32; 3]> {
    let each: Vec<f32> = (stated.as_array()?.iter())
        .map(|v| v.as_f64().map(|v| v as f32))
        .collect::<Option<_>>()?;
    each.try_into().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_latent_is_seen_by_three_numbers_a_channel() {
        let of = |preview: Value| Preview::of(&json!({"latent": {"preview": preview}}), 2);
        assert_eq!(Preview::of(&json!({"latent": {}}), 2), Ok(None));
        let two = json!({"factors": [[0.5, 0, -0.5], [1, 1, 1]], "bias": [0, 0.25, 0]});
        let seen = Preview {
            factors: vec![[0.5, 0.0, -0.5], [1.0, 1.0, 1.0]],
            bias: [0.0, 0.25, 0.0],
        };
        assert_eq!(of(two), Ok(Some(seen)));
        for wrong in [
            json!({"factors": [[1, 1, 1]], "bias": [0, 0, 0]}),
            json!({"factors": [[1, 1], [1, 1]], "bias": [0, 0, 0]}),
            json!({"factors": [[1, 1, 1], [1, 1, 1]]}),
        ] {
            assert!(of(wrong).unwrap_err().contains("2 channels"));
        }
    }
}

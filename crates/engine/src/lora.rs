//! LoRAs merged into the model's own weights ([`crate::WeightCache::merge`]):
//! what a diffusion model is served with, whose every layer one touches and
//! whose lanes all read one set at a time. (An adapter a lane carries of its
//! own, beside lanes that carry others, is [`crate::adapter`]'s.)

use std::path::PathBuf;

use poem_ir::Dtype;
use serde::{Deserialize, Serialize};

/// The suffixes of the two planes a LoRA's artifact holds for the weight
/// `w` it adds to: `w.lora_a`, `[rank, in]`, and `w.lora_b`, `[out, rank]`.
/// It adds `b x a`: what its release scales that by (its `alpha` over its
/// rank) is in `lora_b` already.
pub const PLANES: [&str; 2] = [".lora_a", ".lora_b"];

/// The one coded format a LoRA is merged into: 8 bits, a scale and a zero
/// point each 64 columns. What one adds is far under the step of fewer bits.
pub const CODED: Dtype = Dtype::U8g64;

/// Whether a LoRA is merged into weights imported to `dtype`: plain ones, and
/// those of [`CODED`].
#[must_use]
pub fn merges_into(dtype: Dtype) -> bool {
    dtype == CODED || matches!(dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
}

/// One LoRA: its artifact, and how strongly it is added.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lora {
    pub artifact: PathBuf,
    pub strength: f32,
}

/// One slot of the model (`program(..., slots = ...)`) laid from `artifact`,
/// which holds its weights each by its name within the slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fill {
    pub slot: String,
    pub artifact: PathBuf,
}

/// The LoRAs the weights hold from the next fire on, all of them each time:
/// each weight is the checkpoint's own plus what every one adds to it. None:
/// the checkpoint's own weights. And the slots laid from then on, all of them
/// too: one not named is empty, and no fire may read it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Merge {
    pub loras: Vec<Lora>,
    #[serde(default)]
    pub fills: Vec<Fill>,
}

/// What a merge left: the weights that differ from the checkpoint's, the
/// bytes they take (in place of its own, where a backend reads those from the
/// serving file), and whether any was computed or any slot laid (`false`: the
/// weights held these very LoRAs and slots already).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Merged {
    pub weights: u32,
    pub bytes: u64,
    pub computed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lora_is_merged_into_plain_weights_and_one_kind_of_codes() {
        for dtype in [Dtype::Bf16, Dtype::F16, Dtype::F32, Dtype::U8g64] {
            assert!(merges_into(dtype), "{dtype:?}");
        }
        for dtype in [Dtype::U4g64, Dtype::U8g32, Dtype::U4g32, Dtype::Nvfp4] {
            assert!(!merges_into(dtype), "{dtype:?}");
        }
    }
}

//! LoRAs merged into the model's own weights ([`crate::WeightCache::merge`]):
//! what a diffusion model is served with, whose every layer one touches and
//! whose lanes all read one set at a time. (An adapter a lane carries of its
//! own, beside lanes that carry others, is [`crate::adapter`]'s.)

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// The suffixes of the two planes a LoRA's artifact holds for the weight
/// `w` it adds to: `w.lora_a`, `[rank, in]`, and `w.lora_b`, `[out, rank]`.
/// It adds `b x a`: what its release scales that by (its `alpha` over its
/// rank) is in `lora_b` already.
pub const PLANES: [&str; 2] = [".lora_a", ".lora_b"];

/// One LoRA: its artifact, and how strongly it is added.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lora {
    pub artifact: PathBuf,
    pub strength: f32,
}

/// The LoRAs the weights hold from the next fire on, all of them each time:
/// each weight is the checkpoint's own plus what every one adds to it. None:
/// the checkpoint's own weights.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Merge {
    pub loras: Vec<Lora>,
}

/// What a merge left: the weights that differ from the checkpoint's, the
/// bytes they take (in place of its own, where a backend reads those from the
/// serving file), and whether any was computed (`false`: the weights held
/// these very LoRAs already).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Merged {
    pub weights: u32,
    pub bytes: u64,
    pub computed: bool,
}

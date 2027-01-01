//! The slots of a model (`program(..., slots = ...)`): weights no artifact of it
//! holds, each slot's laid from a file of its own while the model serves.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// One slot laid from `artifact`, which holds its weights, each by its name
/// within the slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fill {
    pub slot: String,
    pub artifact: PathBuf,
}

//! A ControlNet for a diffusion model, told from its weights: a plain one and a
//! union are laid in the slots `control` of a model (`models/lib/control.poem`),
//! and what else draws by a picture is refused by what it is.

use std::collections::HashSet;

use anyhow::{Result, bail};

use checkpoint::file::{Metadata, RawTensor};
use poem::Arg;
use poem::star::Program;

use crate::slot::Kind;

pub const KIND: Kind = Kind {
    name: "control",
    one: "a ControlNet",
    none: "no ControlNet",
    with: None,
    alike: false,
    opens: |_| Arg::Int(1),
    is: is_control,
    plain,
    made_for,
    reads: kinds,
};

/// Where the file a ControlNet's makers' code writes keeps its weights.
const KEPT_AT: &str = "control_model.";

/// What reads the picture first, by diffusers' name and by its makers'.
const FIRST: &[&str] = &[
    "controlnet_cond_embedding.conv_in.weight",
    "input_hint_block.0.weight",
];

/// How a weight's name begins where its file draws by a picture and is no
/// plain ControlNet, and what it is.
const OTHER_KINDS: &[(&str, &str)] = &[
    (
        "lora_controlnet",
        "a Control-LoRA, what a ControlNet adds to the U-Net's own weights",
    ),
    ("lllite_", "a ControlNet-LLLite"),
    ("body.0.resnets.0.block1.weight", "a T2I-Adapter"),
    ("adapter.body.0.resnets.0.block1.weight", "a T2I-Adapter"),
];

/// What a union ControlNet, one that draws by many kinds of picture, tells
/// them apart by: a row a kind.
const KINDS: &str = "task_embedding";

/// The one layer a union reads its picture's kind by, and the second that pie
/// reads none of.
const SECOND_LAYER: &str = "transformer_layes.1.";

fn bare(name: &str) -> &str {
    name.strip_prefix(KEPT_AT).unwrap_or(name)
}

/// What `metadata` describes, of those told by a picture that are none pie
/// draws under.
fn other_kind(metadata: &Metadata) -> Option<&'static str> {
    metadata.weights().find_map(|raw| {
        let marked = |(mark, what): &(&str, &'static str)| {
            bare(&raw.name).starts_with(mark).then_some(*what)
        };
        OTHER_KINDS.iter().find_map(marked)
    })
}

/// The first weight of the ControlNet `metadata` describes.
fn first(metadata: &Metadata) -> Option<&RawTensor> {
    (metadata.weights()).find(|raw| FIRST.contains(&bare(&raw.name)))
}

/// Whether what `metadata` describes is a ControlNet by itself, or one of its
/// kind: no model beside it.
fn is_control(metadata: &Metadata) -> bool {
    let names: HashSet<&str> = metadata.weights().map(|raw| raw.name.as_str()).collect();
    // (a ControlNet has no way up: a U-Net beside it does)
    let model = names.iter().any(|name| {
        [".up_blocks.", ".output_blocks."]
            .iter()
            .any(|up| format!(".{}", bare(name)).contains(up))
    });
    !model && (first(metadata).is_some() || other_kind(metadata).is_some())
}

/// The family that reads prompts `width` wide, as a person knows it.
pub fn family(width: u64) -> String {
    match width {
        768 => "Stable Diffusion 1.5".to_string(),
        1024 => "Stable Diffusion 2".to_string(),
        2048 => "SDXL".to_string(),
        other => format!("a model of {other}-wide prompts"),
    }
}

/// The family the ControlNet `metadata` describes was made for, by how wide a
/// prompt it reads.
fn made_for(metadata: &Metadata) -> Option<String> {
    let width = (metadata.weights())
        .filter(|raw| raw.name.ends_with(".attn2.to_k.weight"))
        .find_map(|raw| raw.shape.get(1).copied())?;
    Some(family(u64::try_from(width).unwrap_or(0)))
}

/// Refuses one pie draws under no model by, whatever it was made for.
fn plain(metadata: &Metadata) -> Result<()> {
    if let Some(what) = other_kind(metadata) {
        bail!("it is {what}: pie draws under a ControlNet alone, a plain one or a union");
    }
    if metadata
        .weights()
        .any(|raw| bare(&raw.name).starts_with(SECOND_LAYER))
    {
        bail!("it is a union ControlNet of several layers, and pie reads one of one");
    }
    if let Some(channels) = first(metadata).and_then(|raw| raw.shape.get(1))
        && *channels != 3
    {
        bail!("it reads a picture of {channels} channels, and pie gives one of 3");
    }
    Ok(())
}

/// The kinds of picture the ControlNet `metadata` describes draws by, by the
/// names `program` gives them: none of a plain one.
fn kinds(program: &Program, metadata: &Metadata) -> Result<Vec<String>> {
    let table = metadata.weights().find(|raw| bare(&raw.name) == KINDS);
    let Some(held) = table.and_then(|raw| raw.shape.first()) else {
        return Ok(Vec::new());
    };
    let meta: serde_json::Value = serde_json::from_str(&program.meta())?;
    let Some(named) = meta["control"]["kinds"].as_object() else {
        bail!("it is a union ControlNet, and this model is drawn under none");
    };
    let mut kinds: Vec<(i64, &String)> = (named.iter())
        .filter_map(|(kind, at)| Some((at.as_i64()?, kind)))
        .filter(|(at, _)| at < held)
        .collect();
    kinds.sort();
    Ok(kinds.into_iter().map(|(_, kind)| kind.clone()).collect())
}

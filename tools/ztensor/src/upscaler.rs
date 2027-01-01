//! An upscaler by itself, told from its weights: an ESRGAN, which makes a
//! picture larger by its pixels alone. It reads nothing of the model that holds
//! the slots it is laid in (`upscaler`, `models/lib/upscale.poem`), so one file
//! is laid in any.

use anyhow::{Result, bail};

use checkpoint::file::Metadata;
use poem::Arg;

use crate::slot::Kind;

pub const KIND: Kind = Kind {
    name: "upscaler",
    one: "an upscaler",
    none: "no upscaler",
    with: None,
    alike: true,
    opens: |_| Arg::Int(1),
    is: is_upscaler,
    plain,
    made_for: |_| None,
    reads: |_, _| Ok(Vec::new()),
};

/// What the names of a release start with, where they start with anything.
const KEPT_AT: &[&str] = &["params_ema.", "params."];

/// A weight of an ESRGAN's first block, by each of the names it goes by.
const FIRST_BLOCK: &[&str] = &[
    "body.0.rdb1.conv1.weight",
    "model.1.sub.0.RDB1.conv1.0.weight",
];

/// How many blocks deep the ESRGANs are that the slots hold (`DEPTHS` of
/// `models/lib/upscale.poem`).
const DEPTHS: &[usize] = &[23, 6];

/// Weights of the upscalers people use that are no ESRGAN, and what each is:
/// one of them that a file holds all of names it.
const OTHER_KINDS: &[(&[&str], &str)] = &[
    (
        &[
            "conv_first.weight",
            "layers.0.residual_group.blocks.0.norm1.weight",
        ],
        "an upscaler made of attention (SwinIR, HAT)",
    ),
    (
        &["conv_first.weight", "before_RG.1.weight"],
        "an upscaler made of attention (DAT)",
    ),
    (
        &[
            "body.0.weight",
            "body.1.weight",
            "body.2.weight",
            "body.2.bias",
        ],
        "a compact upscaler (SRVGGNet)",
    ),
    (
        &["feats.0.weight", "feats.1.lk.conv.weight"],
        "a PLKSR upscaler",
    ),
    (
        &["feats.0.weight", "feats.1.channe_mixer.0.weight"],
        "a PLKSR upscaler",
    ),
    (&["block_1.c1_r.eval_conv.weight"], "a SPAN upscaler"),
];

fn bare(name: &str) -> &str {
    (KEPT_AT.iter().find_map(|at| name.strip_prefix(at))).unwrap_or(name)
}

fn holds(metadata: &Metadata, name: &str) -> bool {
    metadata.weights().any(|raw| bare(&raw.name) == name)
}

/// What `metadata` describes, of the upscalers that are no ESRGAN.
fn other_kind(metadata: &Metadata) -> Option<&'static str> {
    (OTHER_KINDS.iter())
        .find(|(marks, _)| marks.iter().all(|mark| holds(metadata, mark)))
        .map(|(_, what)| *what)
}

/// Whether what `metadata` describes is an upscaler by itself.
fn is_upscaler(metadata: &Metadata) -> bool {
    FIRST_BLOCK.iter().any(|name| holds(metadata, name)) || other_kind(metadata).is_some()
}

/// Refuses an upscaler pie does not run, saying what it is.
fn plain(metadata: &Metadata) -> Result<()> {
    if let Some(what) = other_kind(metadata) {
        bail!("it is {what}: pie makes a picture larger with an ESRGAN (Real-ESRGAN) alone");
    }
    let first = (metadata.weights())
        .find(|raw| ["conv_first.weight", "model.0.weight"].contains(&bare(&raw.name)));
    let shape = first.map_or(&[][..], |raw| &raw.shape);
    if let [width, reads, ..] = shape {
        // (one that makes a picture 2 times as large reads four pixels as one)
        if *reads != 3 {
            bail!(
                "it reads a picture of {reads} channels, as an ESRGAN that makes one 2 times as \
                 large or none does: pie runs those of 3, which make one 4 times as large"
            );
        }
        if *width != 64 {
            bail!("it is an ESRGAN {width} channels wide, and pie runs those of 64");
        }
    }
    let deep = (metadata.weights())
        .filter(|raw| {
            let name = bare(&raw.name);
            (name.starts_with("body.") && name.ends_with(".rdb1.conv1.weight"))
                || (name.starts_with("model.1.sub.") && name.ends_with(".RDB1.conv1.0.weight"))
        })
        .count();
    if !DEPTHS.contains(&deep) {
        bail!("it is an ESRGAN {deep} blocks deep, and pie runs those of 23 or 6");
    }
    let last = ["conv_last.weight", "model.10.weight"];
    if !last.iter().any(|name| holds(metadata, name)) {
        bail!("it is an ESRGAN that does not make a picture 4 times as large, as pie's do");
    }
    Ok(())
}

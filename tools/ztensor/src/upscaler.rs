//! An upscaler for a diffusion model, imported: the ESRGAN its makers wrote,
//! landed as the weights of the slot of its depth
//! (`models/lib/upscale.poem`). It reads a picture's pixels and nothing of the
//! model, so one file is laid in any family that holds the slots, whose
//! importer reads it (`upscalers(b, s, m)`).

use anyhow::{Context, Result, anyhow, bail};

use checkpoint::contract::ModelContract;
use checkpoint::file::Metadata;
use checkpoint::file::serve::UPSCALER_KEY;
use poem::star::Knobs;
use poem::{Arg, Args};

use crate::import::{ImportOptions, Outcome, Source, SpecTarget};
use crate::slot;

const KIND: slot::Kind = slot::Kind {
    one: "an upscaler",
    none: "no upscaler",
    key: UPSCALER_KEY,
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
pub fn is_upscaler(metadata: &Metadata) -> bool {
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

/// What an import takes the upscaler `opened`, described by `metadata`, for:
/// every entry that holds one, or why for none.
pub fn told(opened: &ztensor::Source, metadata: &Metadata) -> Result<Vec<String>> {
    plain(metadata)?;
    read(None, opened)?;
    Ok(fits())
}

/// The entries an upscaler is laid in.
pub fn fits() -> Vec<String> {
    (runtime::catalog::upscaler_entries().iter())
        .map(|stem| format!("{stem}.poem"))
        .collect()
}

/// The slot `source` is laid in, and how it is read: by the program `spec`
/// names, else by any that holds one, as all hold the same.
fn read(spec: Option<&SpecTarget>, source: &ztensor::Source) -> Result<(String, ModelContract)> {
    runtime::catalog::require().map_err(|why| anyhow!("{why}"))?;
    let entries = runtime::catalog::upscaler_entries();
    let (entry, args, importer) = match spec {
        Some(spec) => (
            spec.arch.file.clone(),
            spec.arch.args.clone(),
            spec.importer.as_deref(),
        ),
        None => {
            let entry = (entries.first()).ok_or_else(|| anyhow!("no model installed takes one"))?;
            (entry.clone(), Args::new(), None)
        }
    };
    let mut args = args;
    args.set("upscaler", Arg::Int(1));
    let program = runtime::catalog::open_entry(&entry, &args, importer)
        .map_err(|why| anyhow!("{}", why.0))
        .with_context(|| format!("it is an upscaler, and `{entry}` takes none"))?;
    let contract = program
        .import_slot(source, "upscalers", &Knobs::default())
        .map_err(|why| anyhow!("{why}"))?
        .ok_or_else(|| {
            anyhow!(
                "it is an upscaler, and pie reads none for `{entry}`, only for: {}",
                entries.join(", ")
            )
        })?;
    let of = |slot: &String| {
        let within = |name: &str| {
            name.strip_prefix(slot.as_str())
                .is_some_and(|n| n.starts_with('.'))
        };
        (contract.tensors.first()).is_some_and(|tensor| within(&tensor.name))
    };
    let slot = (program.slots().into_iter().find(of))
        .ok_or_else(|| anyhow!("`{entry}` reads it onto no slot of its own"))?;
    Ok((slot, contract))
}

/// Imports `source`, opened as `opened` and described by `metadata`.
pub fn import(
    args: &ImportOptions,
    spec: Option<&SpecTarget>,
    source: &Source,
    opened: &ztensor::Source,
    metadata: &Metadata,
) -> Result<Outcome> {
    let at = crate::ui::short_path(&source.path);
    slot::takes(args, &KIND).with_context(|| at.clone())?;
    plain(metadata).with_context(|| at.clone())?;
    let started = std::time::Instant::now();
    let (laid, contract) = read(spec, opened).with_context(|| at.clone())?;
    let out = slot::place(args, source, &KIND)?;
    let to = crate::ui::short_path(&out);
    let what = format!("{} — an upscaler", source.name);
    if args.dry_run {
        return Ok(Outcome::noop(format!(
            "dry run: would import {what} to {to}"
        )));
    }
    let bytes = slot::write(
        source,
        metadata,
        (&laid, &contract),
        &out,
        &[(KIND.key, &laid)],
    )?;
    Ok(Outcome::did(format!(
        "imported {what}, {} in {} → {to}",
        crate::ui::bytes(bytes),
        crate::ui::duration(started.elapsed()),
    )))
}

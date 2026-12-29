//! A ControlNet for a diffusion model, imported: the release its makers
//! wrote, landed as the weights of one of the model's slots
//! (`program(..., slots = ...)`), each by its name within the slot. The
//! family's importer reads it (`controls(b, s, m)`), so what is laid while the
//! model is served is what an import beside the model's own weights would be.

use std::collections::{BTreeMap, HashSet};

use anyhow::{Context, Result, anyhow, bail};

use checkpoint::contract::ModelContract;
use checkpoint::executor::sink::MemorySink;
use checkpoint::file::emit::{self, Object};
use checkpoint::file::serve::{
    CONTROL_KEY, CONTROL_KINDS_KEY, SOURCE_KEY, VERSION_KEY, is_artifact,
};
use checkpoint::file::zt::read_attributes;
use checkpoint::file::{Metadata, RawTensor};
use checkpoint::types::{DType, Encoding};
use poem::star::{Knobs, Program};
use poem::{Arg, Args};

use crate::import::{ImportOptions, Outcome, Source, SpecTarget, artifact_path, pie_version};

/// The bytes a weight is laid at a multiple of: a load reads each into a
/// buffer of its own, so none is mapped where it lies.
const ALIGN: u64 = 4096;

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
pub fn is_control(metadata: &Metadata) -> bool {
    let names: HashSet<&str> = metadata.weights().map(|raw| raw.name.as_str()).collect();
    // (a ControlNet has no way up: a U-Net beside it does)
    let model = names.iter().any(|name| {
        [".up_blocks.", ".output_blocks."]
            .iter()
            .any(|up| format!(".{}", bare(name)).contains(up))
    });
    !model && (first(metadata).is_some() || other_kind(metadata).is_some())
}

/// The program of `entry` served under one ControlNet.
fn opened(entry: &str, args: &Args, importer: Option<&std::path::Path>) -> Result<Program> {
    let mut args = args.clone();
    args.set("controls", Arg::Int(1));
    runtime::catalog::open_entry(entry, &args, importer).map_err(|why| anyhow!("{}", why.0))
}

/// The family that reads prompts `width` wide, as a person knows it.
fn family(width: u64) -> String {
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

/// A ControlNet as an import reads it.
struct Read {
    /// The program it is of, by its stem.
    arch: String,
    slot: String,
    contract: ModelContract,
    /// The kinds of picture a union draws by; none of a plain one.
    kinds: Vec<String>,
}

/// What the ControlNet `opened`, described by `metadata`, is: the family it
/// was made for, and the entry an import takes it for and the kinds of picture
/// a union draws by, or why it takes it for none.
pub fn told(
    opened: &ztensor::Source,
    metadata: &Metadata,
) -> (Option<String>, Result<(String, Vec<String>)>) {
    let fits = plain(metadata)
        .and_then(|()| read(None, opened, metadata))
        .map(|read| (format!("{}.poem", read.arch), read.kinds));
    (made_for(metadata), fits)
}

/// The program `source` is a ControlNet of, by its stem, and how it is read:
/// the one `spec` names, else the one installed that reads all of it.
fn read(spec: Option<&SpecTarget>, source: &ztensor::Source, metadata: &Metadata) -> Result<Read> {
    let made_for = made_for(metadata).unwrap_or_else(|| "another model".to_string());
    let named = |program: &Program| {
        let stem = std::path::Path::new(program.entry()).file_stem();
        (stem.and_then(|stem| stem.to_str()))
            .unwrap_or(program.entry())
            .to_string()
    };
    let of = |program: &Program| -> Result<Option<Read>> {
        let contract = program
            .import_slot(source, &Knobs::default())
            .map_err(|why| anyhow!("{why}"))?;
        let Some((slot, contract)) = (program.slots().into_iter().next()).zip(contract) else {
            return Ok(None);
        };
        Ok(Some(Read {
            arch: named(program),
            slot,
            contract,
            kinds: kinds(program, metadata)?,
        }))
    };
    runtime::catalog::require().map_err(|why| anyhow!("{why}"))?;
    let entries = runtime::catalog::control_entries();
    if let Some(spec) = spec {
        let program = opened(&spec.arch.file, &spec.arch.args, spec.importer.as_deref())
            .with_context(|| format!("it is a ControlNet, and `{}` takes none", spec.arch.file))?;
        return of(&program)
            .with_context(|| format!("it is made for {made_for}"))?
            .ok_or_else(|| {
                anyhow!(
                    "it is a ControlNet, and pie reads none for `{}`, only for: {}",
                    spec.arch.file,
                    entries.join(", ")
                )
            });
    }
    let mut misread = Vec::new();
    for entry in &entries {
        let program = opened(entry, &Args::new(), None)?;
        match of(&program) {
            Ok(Some(read)) => return Ok(read),
            Ok(None) => {}
            Err(why) => misread.push(format!("`{entry}`: {why:#}")),
        }
    }
    bail!(
        "it is a ControlNet made for {made_for}, and no model installed reads it: {}",
        misread.join("; ")
    )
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
    for (asked, option) in [
        (args.aux.is_some(), "--aux"),
        (!args.vaes.is_empty(), "--vae"),
        (args.look.is_some(), "--look"),
        (args.precision.is_some(), "--precision"),
        (args.consume_source, "--consume-source"),
        (args.delete_source, "--delete-source"),
    ] {
        if asked {
            bail!("{at}: it is a ControlNet, and an import of one takes no `{option}`");
        }
    }
    plain(metadata).with_context(|| at.clone())?;
    let started = std::time::Instant::now();
    let Read {
        arch,
        slot,
        contract,
        kinds,
    } = read(spec, opened, metadata).with_context(|| at.clone())?;

    let out = match &args.out {
        Some(out) => artifact_path(out, &source.name),
        None => crate::import::default_out_path(&source.name),
    };
    let to = crate::ui::short_path(&out);
    // An earlier import of a ControlNet is replaced; a model, or a file of
    // another kind, is not taken for one.
    if out.exists() && !args.force {
        let ours = is_artifact(&out)
            && read_attributes(&out).is_ok_and(|held| held.contains_key(CONTROL_KEY));
        if !ours {
            bail!(
                "{to} is there already and is no ControlNet: name another file with `--out`, or \
                 replace it with `--force`"
            );
        }
    }
    let what = match kinds.is_empty() {
        true => format!("{} — a ControlNet of `{arch}`", source.name),
        false => format!(
            "{} — a union ControlNet of `{arch}` (its `kind` {})",
            source.name,
            kinds.join(", ")
        ),
    };
    if args.dry_run {
        return Ok(Outcome::noop(format!(
            "dry run: would import {what} to {to}"
        )));
    }

    let plan = crate::import::compile_decode(metadata, &contract)?;
    let base = match source.path.is_dir() {
        true => source.path.as_path(),
        false => source.path.parent().unwrap_or(std::path::Path::new(".")),
    };
    let mut landed = MemorySink::default();
    checkpoint::executor::Execution::new(&plan, base)
        .streaming()
        .sink(&mut landed)
        .run()
        .map_err(|why| anyhow!("{at}: decoding failed: {why}"))?;
    let mut objects = BTreeMap::new();
    for tensor in &contract.tensors {
        let name = &tensor.name;
        let within = (name.strip_prefix(&slot))
            .and_then(|name| name.strip_prefix('.'))
            .ok_or_else(|| anyhow!("{at}: `{name}` is read, and is no weight of `{slot}`"))?;
        let leaf = match &tensor.encoding {
            Encoding::Raw(DType::Bf16) => ztensor::Leaf::BF16,
            Encoding::Raw(DType::F16) => ztensor::Leaf::F16,
            Encoding::Raw(DType::F32) => ztensor::Leaf::F32,
            other => bail!("{at}: `{name}` lands as {other:?}, and a slot's weights are plain"),
        };
        let bytes =
            (landed.tensors.get(name)).ok_or_else(|| anyhow!("{at}: `{name}` was not decoded"))?;
        let shape = (tensor.shape.iter().flatten())
            .map(|&side| u64::try_from(side))
            .collect::<Result<Vec<_>, _>>()?;
        objects.insert(within, Object::leaf(within, shape, leaf, bytes));
    }
    let objects: Vec<Object<'_>> = objects.into_values().collect();
    let bytes: u64 = landed.tensors.values().map(|held| held.len() as u64).sum();
    let mut provenance = BTreeMap::from([
        (VERSION_KEY.to_string(), pie_version().to_string()),
        (SOURCE_KEY.to_string(), source.origin.clone()),
        (CONTROL_KEY.to_string(), arch),
    ]);
    if !kinds.is_empty() {
        provenance.insert(CONTROL_KINDS_KEY.to_string(), kinds.join(","));
    }
    emit::write(
        &out,
        &checkpoint::layout::Records::canonical(),
        &provenance,
        ALIGN,
        &objects,
        |_, _, _| Ok(()),
    )
    .map_err(|why| anyhow!("cannot write {to}: {why}"))?;
    Ok(Outcome::did(format!(
        "imported {what}, {} in {} → {to}",
        crate::ui::bytes(bytes),
        crate::ui::duration(started.elapsed()),
    )))
}

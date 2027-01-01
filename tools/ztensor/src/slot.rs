//! What a model holds in a slot (`program(..., slots = ...)`), imported by
//! itself: a ControlNet of a diffusion model, an IP-Adapter, a VAE beside its
//! own, or an upscaler. The release its makers wrote is
//! landed as the weights of the slot, each by its name within it, in a file a
//! server lays there (`[slots] folder`). The family's importer reads it
//! (`slots = {"control": controls}`), so what is laid while the model is served
//! is what an import beside the model's own weights would be.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use checkpoint::contract::{ModelContract, Visibility};
use checkpoint::executor::sink::MemorySink;
use checkpoint::file::Metadata;
use checkpoint::file::emit::{self, Object};
use checkpoint::file::serve::{Pointers, SlotPointer, is_artifact};
use checkpoint::types::{DType, Encoding};
use poem::star::{Knobs, Program};
use poem::{Arg, Args};
use runtime::arch::Arch;

use crate::import::{ImportOptions, Outcome, Source, SpecTarget, artifact_path};

/// The bytes a weight is laid at a multiple of: a load reads each into a
/// buffer of its own, so none is mapped where it lies.
const ALIGN: u64 = 4096;

/// A kind of slot, and how a release of what one holds is told and read.
pub struct Kind {
    /// The slots' first field, and the argument that opens them (`opens`).
    pub name: &'static str,
    /// "a ControlNet".
    pub one: &'static str,
    /// "no ControlNet".
    pub none: &'static str,
    /// What a release of one is read together with, another file that `--parts`
    /// names; `None` where it is whole by itself.
    pub with: Option<&'static str>,
    /// Whether every program that holds one holds the same, so that a file of it
    /// is laid in any.
    pub alike: bool,
    /// The value of that argument that opens one for a release.
    pub opens: fn(&Metadata) -> Arg,
    /// Whether a release is one by itself, or something of its kind: no model
    /// beside it.
    pub is: fn(&Metadata) -> bool,
    /// Refuses one pie lays in no model, whatever it was made for.
    pub plain: fn(&Metadata) -> Result<()>,
    /// The family it was made for, as a person knows it.
    pub made_for: fn(&Metadata) -> Option<String>,
    /// The kinds of input it reads, by the names the program gives them, where
    /// it reads several.
    pub reads: fn(&Program, &Metadata) -> Result<Vec<String>>,
}

const KINDS: &[Kind] = &[
    crate::control::KIND,
    crate::look::KIND,
    crate::upscaler::KIND,
    crate::vae::KIND,
];

/// The kind of slot what `metadata` describes is laid in; `None` for a model.
pub fn of(metadata: &Metadata) -> Option<&'static Kind> {
    KINDS.iter().find(|kind| (kind.is)(metadata))
}

/// The program of `arch` with one slot of `kind`, opened for `metadata`.
fn opened(
    kind: &Kind,
    metadata: &Metadata,
    arch: &Arch,
    importer: Option<&Path>,
) -> Result<Option<Program>> {
    let mut arch = arch.clone();
    arch.args.set(kind.name, (kind.opens)(metadata));
    let program = arch.open_with_importer(importer);
    let program = program.map_err(|why| anyhow!("{}", why.0))?;
    let first = |slot: &String| slot.split('.').next() == Some(kind.name);
    Ok(program.slots().iter().any(first).then_some(program))
}

/// What a slot holds, as an import reads it.
struct Read {
    /// The program it is of.
    entry: String,
    slot: String,
    contract: ModelContract,
    /// The kinds of input it reads, where it reads several.
    reads: Vec<String>,
}

/// How `program` reads `source`, one of `kind`; `None` where it reads none.
fn read_by(
    kind: &Kind,
    program: &Program,
    source: &ztensor::Source,
    metadata: &Metadata,
) -> Result<Option<Read>> {
    let contract = program
        .import_slot(source, kind.name, &Knobs::default())
        .map_err(|why| anyhow!("{why}"))?;
    let Some(contract) = contract else {
        return Ok(None);
    };
    let within = |slot: &str, name: &str| {
        (name.strip_prefix(slot)).is_some_and(|name| name.starts_with('.'))
    };
    // (a slot stated below another is a part of it)
    let slot = (program.slots().into_iter())
        .find(|slot| (contract.tensors.iter()).all(|held| within(slot, &held.name)))
        .ok_or_else(|| anyhow!("`{}` reads it onto no one slot", program.entry()))?;
    Ok(Some(Read {
        entry: program.entry().to_string(),
        slot,
        contract,
        reads: (kind.reads)(program, metadata)?,
    }))
}

/// The program `source`, one of `kind`, is laid in, and how it is read: the one
/// `spec` names, else the one installed that reads it. Where several do, and it
/// says nothing that tells them apart, which is for whoever imports it to say.
fn read(
    kind: &Kind,
    spec: Option<&SpecTarget>,
    source: &ztensor::Source,
    metadata: &Metadata,
) -> Result<Read> {
    (kind.plain)(metadata)?;
    let made_for = (kind.made_for)(metadata).unwrap_or_else(|| "another model".to_string());
    runtime::catalog::require().map_err(|why| anyhow!("{why}"))?;
    let entries = runtime::catalog::entries_laying(kind.name);
    if let Some(SpecTarget { arch, importer }) = spec {
        let read = match opened(kind, metadata, arch, importer.as_deref()) {
            Ok(Some(program)) => read_by(kind, &program, source, metadata)
                .with_context(|| format!("it is made for {made_for}"))?,
            // (an entry of no such argument holds no such slot)
            Ok(None) | Err(_) => None,
        };
        return read.ok_or_else(|| {
            anyhow!(
                "it is {}, and `{}` holds none: it is laid in one of {}",
                kind.one,
                arch.file,
                (entries.iter().map(|entry| format!("`{entry}.poem`")))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        });
    }
    let (mut found, mut misread) = (Vec::new(), Vec::new());
    for entry in &entries {
        if kind.alike && !found.is_empty() {
            break;
        }
        let program = opened(
            kind,
            metadata,
            &Arch::new(&format!("{entry}.poem"), Args::new()),
            None,
        )?;
        let read = program.map(|program| read_by(kind, &program, source, metadata));
        match read.transpose() {
            Ok(read) => found.extend(read.flatten()),
            Err(why) => misread.push(format!("`{entry}`: {why:#}")),
        }
    }
    if found.len() > 1 {
        let readers: Vec<_> = found
            .iter()
            .map(|read| format!("`{}`", read.entry))
            .collect();
        bail!(
            "it is {}, and nothing in it says which model it was made for: name one by `--arch`, \
             of {}",
            kind.one,
            readers.join(", ")
        );
    }
    if let Some(read) = found.pop() {
        return Ok(read);
    }
    bail!(
        "it is {} made for {made_for}, and no model installed reads it: {}",
        kind.one,
        misread.join("; ")
    )
}

/// Refuses the options an import of `kind` does not read.
fn takes(args: &ImportOptions, kind: &Kind) -> Result<()> {
    for (asked, option) in [
        (args.aux.is_some(), "--aux"),
        (kind.with.is_none() && !args.parts.is_empty(), "--parts"),
        (!args.without.is_empty(), "--without"),
        (args.precision.is_some(), "--precision"),
        (args.consume_source, "--consume-source"),
        (args.delete_source, "--delete-source"),
    ] {
        if asked {
            bail!(
                "it is {}, and an import of one takes no `{option}`",
                kind.one
            );
        }
    }
    Ok(())
}

/// Where `source` is written. An earlier import of its kind is replaced; a
/// model, or a file of another kind, is not taken for one.
fn place(args: &ImportOptions, source: &Source, kind: &Kind) -> Result<PathBuf> {
    let out = match &args.out {
        Some(out) => artifact_path(out, &source.name),
        None => crate::import::default_out_path(&source.name),
    };
    let ours = |held: Pointers| held.slot.is_some_and(|slot| slot.kind == kind.name);
    if out.exists() && !args.force && !(is_artifact(&out) && Pointers::of(&out).is_ok_and(ours)) {
        bail!(
            "{} is there already and is {}: name another file with `--out`, or replace it with \
             `--force`",
            crate::ui::short_path(&out),
            kind.none
        );
    }
    Ok(out)
}

/// Imports `source`, one of `kind`, opened as `opened` and described by
/// `metadata`.
pub fn import(
    kind: &Kind,
    args: &ImportOptions,
    spec: Option<&SpecTarget>,
    source: &Source,
    opened: &ztensor::Source,
    metadata: &Metadata,
) -> Result<Outcome> {
    let at = crate::ui::short_path(&source.path);
    takes(args, kind).with_context(|| at.clone())?;
    let started = std::time::Instant::now();
    let read = read(kind, spec, opened, metadata).with_context(|| at.clone())?;
    let out = place(args, source, kind)?;
    let to = crate::ui::short_path(&out);
    let many = match read.reads.is_empty() {
        true => String::new(),
        false => format!(" (its `kind` {})", read.reads.join(", ")),
    };
    let of = match kind.alike {
        true => String::new(),
        false => format!(" of `{}`", read.entry),
    };
    let what = format!("{}, {}{of}{many}", source.name, kind.one);
    if args.dry_run {
        return Ok(Outcome::noop(format!(
            "dry run: would import {what} to {to}"
        )));
    }
    let bytes = write(kind, source, metadata, &read, &out).with_context(|| at)?;
    Ok(Outcome::did(format!(
        "imported {what}, {} in {} → {to}",
        crate::ui::bytes(bytes),
        crate::ui::duration(started.elapsed()),
    )))
}

/// Writes what `read` reads of `source` to `out`; its weights' bytes.
fn write(
    kind: &Kind,
    source: &Source,
    metadata: &Metadata,
    read: &Read,
    out: &Path,
) -> Result<u64> {
    let Read { slot, contract, .. } = read;
    let plan = crate::import::compile_decode(metadata, contract)?;
    let base = source.base();
    let mut landed = MemorySink::default();
    checkpoint::executor::Execution::new(&plan, &base)
        .streaming()
        .sink(&mut landed)
        .run()
        .map_err(|why| anyhow!("decoding failed: {why}"))?;
    let (mut objects, mut written) = (BTreeMap::new(), 0);
    // (what a weight is computed through is none itself)
    let weights = (contract.tensors.iter()).filter(|held| held.visibility == Visibility::Public);
    for tensor in weights {
        let name = &tensor.name;
        let within = (name.strip_prefix(slot.as_str()))
            .and_then(|name| name.strip_prefix('.'))
            .ok_or_else(|| anyhow!("`{name}` is read, and is no weight of `{slot}`"))?;
        let leaf = match &tensor.encoding {
            Encoding::Raw(DType::Bf16) => ztensor::Leaf::BF16,
            Encoding::Raw(DType::F16) => ztensor::Leaf::F16,
            Encoding::Raw(DType::F32) => ztensor::Leaf::F32,
            other => bail!("`{name}` lands as {other:?}, and a slot's weights are plain"),
        };
        let bytes = (landed.tensors.get(name)).ok_or_else(|| anyhow!("`{name}` is not decoded"))?;
        let shape = (tensor.shape.iter().flatten())
            .map(|&side| u64::try_from(side))
            .collect::<Result<Vec<_>, _>>()?;
        written += bytes.len() as u64;
        objects.insert(within, Object::leaf(within, shape, leaf, bytes));
    }
    let objects: Vec<Object<'_>> = objects.into_values().collect();
    let pointers = Pointers {
        poem: (!kind.alike).then(|| Arch::new(&read.entry, Args::new()).pointer()),
        driver: None,
        slot: Some(SlotPointer {
            kind: kind.name.to_string(),
            reads: read.reads.clone(),
        }),
    };
    emit::write(
        out,
        &checkpoint::layout::Records::canonical(),
        &pointers,
        ALIGN,
        &objects,
        |_, _, _| Ok(()),
    )
    .map_err(|why| anyhow!("cannot write {}: {why}", crate::ui::short_path(out)))?;
    Ok(written)
}

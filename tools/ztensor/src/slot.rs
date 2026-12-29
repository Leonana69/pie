//! What a model holds in a slot (`program(..., slots = ...)`), imported by
//! itself: the weights an importer read off a release of it, written to a file
//! of their own, each by its name within the slot, for a server to lay there.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Result, anyhow, bail};

use checkpoint::contract::ModelContract;
use checkpoint::executor::sink::MemorySink;
use checkpoint::file::Metadata;
use checkpoint::file::emit::{self, Object};
use checkpoint::file::serve::{SOURCE_KEY, VERSION_KEY, is_artifact};
use checkpoint::file::zt::read_attributes;
use checkpoint::types::{DType, Encoding};

use crate::import::{ImportOptions, Source, artifact_path, pie_version};

/// The bytes a weight is laid at a multiple of: a load reads each into a
/// buffer of its own, so none is mapped where it lies.
const ALIGN: u64 = 4096;

/// What a file of one kind of slot is called, and how it is marked.
pub struct Kind {
    /// "a ControlNet".
    pub one: &'static str,
    /// "no ControlNet".
    pub none: &'static str,
    pub key: &'static str,
}

/// Refuses the options an import of `kind` does not read.
pub fn takes(args: &ImportOptions, kind: &Kind) -> Result<()> {
    for (asked, option) in [
        (args.aux.is_some(), "--aux"),
        (!args.vaes.is_empty(), "--vae"),
        (args.look.is_some(), "--look"),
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
pub fn place(args: &ImportOptions, source: &Source, kind: &Kind) -> Result<std::path::PathBuf> {
    let out = match &args.out {
        Some(out) => artifact_path(out, &source.name),
        None => crate::import::default_out_path(&source.name),
    };
    if out.exists() && !args.force {
        let ours = is_artifact(&out)
            && read_attributes(&out).is_ok_and(|held| held.contains_key(kind.key));
        if !ours {
            bail!(
                "{} is there already and is {}: name another file with `--out`, or replace it \
                 with `--force`",
                crate::ui::short_path(&out),
                kind.none
            );
        }
    }
    Ok(out)
}

/// Writes what `contract` reads of `source`, described by `metadata`, onto
/// `slot` to `out`, marked with `marks`, each a key and what it says; its
/// weights' bytes.
pub fn write(
    source: &Source,
    metadata: &Metadata,
    (slot, contract): (&str, &ModelContract),
    out: &Path,
    marks: &[(&str, &str)],
) -> Result<u64> {
    let at = crate::ui::short_path(&source.path);
    let plan = crate::import::compile_decode(metadata, contract)?;
    let base = match source.path.is_dir() {
        true => source.path.as_path(),
        false => source.path.parent().unwrap_or(Path::new(".")),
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
        let within = (name.strip_prefix(slot))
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
    let mut provenance = BTreeMap::from([
        (VERSION_KEY.to_string(), pie_version().to_string()),
        (SOURCE_KEY.to_string(), source.origin.clone()),
    ]);
    provenance.extend((marks.iter()).map(|(key, says)| (key.to_string(), says.to_string())));
    emit::write(
        out,
        &checkpoint::layout::Records::canonical(),
        &provenance,
        ALIGN,
        &objects,
        |_, _, _| Ok(()),
    )
    .map_err(|why| anyhow!("cannot write {}: {why}", crate::ui::short_path(out)))?;
    Ok(landed.tensors.values().map(|held| held.len() as u64).sum())
}

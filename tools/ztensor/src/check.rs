//! Local checkpoint, `.zt` artifact, or adapter compatibility checking (`ztensor families`, `ztensor check`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use checkpoint::file::pieces::Pieces;
use runtime::engine::load::Platform;
use serde::{Deserialize, Serialize};

/// The checks `--many` runs at once.
const AT_ONCE: usize = 8;

/// What a local source folder is.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Kind {
    /// A whole model.
    Model,
    /// Weights that ride on a base model.
    Adapter,
    /// What a model holds in a slot, by itself: a ControlNet, an IP-Adapter, a
    /// VAE or an upscaler ([`Checked::slot`]).
    Slot,
}

/// What this build does with a source.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Verdict {
    /// An import takes it as stored (or the `.zt` artifact is ready to serve).
    Ready,
    /// An import takes it only by quantizing it again, for the deployment named.
    Convert,
    /// Nothing here loads it; `reason` says why.
    Unsupported,
    /// It is a model, and which one was not asked ([`Asked::Kind`]).
    Unasked,
}

/// How much a check says of a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Asked {
    /// All: which model it is, which takes seconds to find, and whether it loads.
    All,
    /// What kind of thing it is, and of a model no more.
    Kind,
}

/// An adapter's facts, as its own files state them.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Adapter {
    /// The kind of adapter: `lora`.
    #[serde(rename = "type")]
    pub kind: String,
    /// What it attaches to.
    pub targets: Vec<String>,
    /// Its rank, where it has one.
    pub rank: Option<u64>,
    /// The models installed that take it whole, where none was named to check
    /// it against.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
}

/// One local check's answer.
#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Checked {
    /// The local source path as given.
    pub source: String,
    /// A model or an adapter.
    pub kind: Kind,
    /// What this build does with it.
    pub verdict: Verdict,
    /// Why it is unsupported.
    pub reason: Option<String>,
    /// What a load may still refuse a ready model for.
    pub unchecked: Option<String>,
    /// The stored formats of a `.zt` its platform's kernels do not read as they
    /// are, and what each lands as there.
    pub reads: Option<String>,
    /// That it was imported by other rules than are held now, and should be
    /// again.
    pub stale: Option<String>,
    /// The package whose model it is.
    pub package: Option<String>,
    /// The deployment an import builds (or the `.zt` artifact serves).
    pub deployment: Option<String>,
    /// The target backend platform (`cuda`, `metal`, `vulkan`, `wgpu`, ...).
    pub backend: Option<String>,
    /// The deployment's weight dtype, as its name spells it.
    pub quant: Option<String>,
    /// The model an adapter rides on.
    pub base: Option<String>,
    /// An adapter's facts.
    pub adapter: Option<Adapter>,
    /// What the model is read with, where the source is only what draws in it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<String>,
    /// The slot it goes in, and the models that have one it fits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<crate::slot::Told>,
    /// Whether what draws in a diffusion model is in it, where which model it is
    /// was not asked.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub draws: bool,
}

/// Checks local folder paths concurrently (`AT_ONCE` worker threads) and invokes `on_each`
/// with `(source, Result<Checked>)` as each finishes.
pub fn check_many<S, F>(
    lines: &[S],
    engine: Engine,
    arch: Option<&runtime::arch::Arch>,
    asked: Asked,
    on_each: F,
) where
    S: AsRef<str> + Sync,
    F: Fn(&str, Result<Checked>) + Sync,
{
    let next = std::sync::Mutex::new(
        lines
            .iter()
            .map(|l| l.as_ref().trim())
            .filter(|l| !l.is_empty()),
    );
    std::thread::scope(|scope| {
        for _ in 0..AT_ONCE {
            scope.spawn(|| {
                loop {
                    let Some(source) = next.lock().expect("sources poisoned").next() else {
                        return;
                    };
                    on_each(source, check(source, engine, arch, asked));
                }
            });
        }
    });
}

/// Every family this build ships an entry for.
#[derive(Serialize)]
pub struct Families {
    /// One entry per family.
    pub families: Vec<Family>,
}

/// One family's entry.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Family {
    /// The family: its entry's stem, as `--arch` names its file.
    pub model_type: String,
    /// The entry's file.
    pub package: String,
    /// The sizes its `def model(size = ...)` takes, none for an entry of one.
    pub models: Vec<String>,
    /// Its models make images rather than text.
    pub generative: bool,
}

pub fn families() -> Families {
    let families = runtime::catalog::entries()
        .into_iter()
        .filter_map(|stem| {
            let program = runtime::catalog::open_entry(&stem, &poem::Args::new(), None).ok()?;
            let generative = serde_json::from_str::<serde_json::Value>(&program.meta())
                .is_ok_and(|meta| meta.get("latent").is_some());
            Some(Family {
                package: format!("{stem}.poem"),
                models: program.sizes(),
                model_type: stem,
                generative,
            })
        })
        .collect();
    Families { families }
}

/// An engine a load is for: the platform its trace is of, and whether it is
/// ROCm's, which runs CUDA's traces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Engine {
    pub platform: Platform,
    pub rocm: bool,
}

impl From<Platform> for Engine {
    fn from(platform: Platform) -> Engine {
        Engine {
            platform,
            rocm: false,
        }
    }
}

/// The engine `word` names.
pub fn parse_engine(word: &str) -> Result<Engine> {
    Ok(Engine {
        platform: crate::import::parse_platform(word)?,
        rocm: word.trim().eq_ignore_ascii_case("rocm"),
    })
}

/// The engine a check asks about: `--platform`, else the config's
/// `[engine] type`, else this host's.
pub fn platform_of(explicit: Option<&str>, config: Option<&Path>) -> Result<Engine> {
    Ok(named_platform(explicit, config)?
        .unwrap_or_else(|| crate::import::default_host_platform().into()))
}

/// The platform the user names: `explicit`, else the `[engine].type` of the
/// config at `config`; none where neither names one.
pub fn named_platform(explicit: Option<&str>, config: Option<&Path>) -> Result<Option<Engine>> {
    if let Some(word) = explicit {
        return parse_engine(word).map(Some);
    }
    let Some(path) = config else {
        return Ok(None);
    };
    let doc = std::fs::read_to_string(path)
        .map_err(|why| anyhow::anyhow!("cannot read config {}: {why}", path.display()))?;
    configured_platform(&doc)
        .map_err(|why| anyhow::anyhow!("the config at {}: {why:#}", path.display()))
}

fn configured_platform(doc: &str) -> Result<Option<Engine>> {
    let file: toml::Value =
        toml::from_str(doc).map_err(|why| anyhow::anyhow!("the config is not TOML: {why}"))?;
    let Some(kind) = file
        .get("engine")
        .and_then(|e| e.get("type"))
        .and_then(toml::Value::as_str)
    else {
        return Ok(None);
    };
    parse_engine(kind).map(Some)
}

/// Checks a local checkpoint/adapter directory, LoRA file or packed `.zt` artifact at
/// `source`: a `.zt` as the architecture `arch` serves it. Of a model, as much as
/// is `asked`.
pub fn check(
    source: &str,
    engine: Engine,
    arch: Option<&runtime::arch::Arch>,
    asked: Asked,
) -> Result<Checked> {
    runtime::catalog::require().map_err(|why| anyhow::anyhow!("{why}"))?;
    let path = Path::new(source);
    if path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("zt"))
    {
        return Ok(match (of_slot_file(source, path), asked) {
            (Some(checked), _) => checked,
            (None, Asked::All) => of_zt_file(source, path, engine, arch),
            (None, Asked::Kind) => unasked(source, false),
        });
    }
    if runtime::adapters::Adapter::is_one(path) {
        return Ok(adapter(source, path, engine, arch));
    }
    let checkpoint = |ext: &std::ffi::OsStr| {
        ["safetensors", "gguf"]
            .iter()
            .any(|held| ext.eq_ignore_ascii_case(held))
    };
    if path.is_file() && path.extension().is_some_and(checkpoint) {
        let held = crate::import::checkpoint_metadata(path);
        if let Some(checked) = held
            .as_ref()
            .ok()
            .and_then(|held| in_slot(source, path, held))
        {
            return Ok(checked);
        }
        return Ok(match asked {
            Asked::All => model(source, path, engine, arch),
            Asked::Kind => unasked(
                source,
                held.is_ok_and(|held| checkpoint::file::pieces::holds_denoiser(path, &held)),
            ),
        });
    }
    if !path.is_dir() {
        bail!(
            "{source}: expected a local checkpoint/adapter directory, `.zt` artifact, \
             checkpoint file or LoRA file"
        );
    }
    Ok(match asked {
        Asked::All => of_folder(source, path, engine, arch),
        Asked::Kind => unasked(source, false),
    })
}

/// A model that no more is said of ([`Asked::Kind`]).
fn unasked(source: &str, draws: bool) -> Checked {
    Checked {
        verdict: Verdict::Unasked,
        draws,
        ..blank(source, Kind::Model)
    }
}

/// The checkpoint file at `path`, which `held` describes, where it is for a
/// model's slot; `None` of a model.
fn in_slot(source: &str, path: &Path, held: &checkpoint::file::Metadata) -> Option<Checked> {
    let opened = runtime::engine::load::open_source(path, None).ok()?;
    let (told, taken) = crate::slot::told(&opened, held)?;
    let half = told.half.is_some();
    let checked = Checked {
        verdict: Verdict::Ready,
        unchecked: half.then(|| "what only reading it with its other half tells".to_string()),
        slot: Some(told),
        ..blank(source, Kind::Slot)
    };
    Some(match taken {
        Ok(()) => checked,
        Err(why) => unsupported(checked, &format!("{why:#}")),
    })
}

/// The `.zt` at `path`, where it is what an import wrote for a model's slot.
fn of_slot_file(source: &str, path: &Path) -> Option<Checked> {
    let held = checkpoint::file::serve::Pointers::of(path).ok()?;
    let slot = held.slot?;
    let fits = match &held.poem {
        Some(poem) => vec![poem.file.clone()],
        None => (runtime::catalog::entries_laying(&slot.kind).iter())
            .map(|entry| format!("{entry}.poem"))
            .collect(),
    };
    Some(Checked {
        verdict: Verdict::Ready,
        slot: Some(crate::slot::Told {
            kind: slot.kind,
            fits,
            reads: slot.reads,
            ..crate::slot::Told::default()
        }),
        ..blank(source, Kind::Slot)
    })
}

pub(crate) fn of_zt_file(
    source: &str,
    path: &Path,
    engine: Engine,
    arch: Option<&runtime::arch::Arch>,
) -> Checked {
    let platform = engine.platform;
    let checked = blank(source, Kind::Model);
    let arch = match runtime::arch::Arch::serving(path, arch) {
        Ok(arch) => arch,
        Err(why) => return unsupported(checked, &why.0),
    };
    let entry = match arch.open() {
        Ok(program) => program.identity(),
        Err(why) => {
            return unsupported(
                checked,
                &format!(
                    "`{}{}` is no program this build serves: {}",
                    arch.file,
                    arch.flags(),
                    why.0
                ),
            );
        }
    };
    match entry_serves(&arch, path, platform) {
        Ok(served) => {
            if let Some(why) = driver_refuses(path, &served, platform) {
                return unsupported(checked, &why);
            }
            let checked = Checked {
                package: Some(entry),
                reads: reads(path, &served, platform),
                stale: checkpoint::file::snapshot::open(path)
                    .ok()
                    .and_then(|source| served.held_apart(&source)),
                ..checked
            };
            let formats = checkpoint::file::snapshot::open(path)
                .ok()
                .and_then(|src| poem_compiler::catalog::artifact_formats(&src).ok())
                .unwrap_or_default();
            admitted(checked, &served, engine, &formats)
        }
        Err(e) => unsupported(checked, &format!("{e:#}")),
    }
}

/// What the driver the artifact at `path` names says against the arguments it
/// names beside it, as a load would ask it; nothing where it names none, or
/// the driver is not here to be asked.
fn driver_refuses(
    path: &Path,
    served: &runtime::catalog::Deployment,
    platform: Platform,
) -> Option<String> {
    let (_, driver) = runtime::arch::Arch::of_artifact(path).ok()?;
    let driver = driver.filter(|driver| driver.args != serde_json::json!({}))?;
    let (_, component) = daemon::paths::driver_component(&driver.file).ok()?;
    let asked = runtime::inferlet::passes::Asked {
        driver: driver.file,
        component: component.leak(),
        args: driver.args,
    };
    let mut trace = served.try_trace(platform).ok()?;
    let stated = runtime::inferlet::passes::state_alone(&mut trace, &served.meta(), &asked);
    stated.err().map(|why| format!("{why:#}"))
}

/// [`Checked::reads`] of the artifact at `path`: `i8g32 as u8g32 (170
/// weights)`, `i8g32 widened (4 weights)`, a table by what its gather reads.
fn reads(path: &Path, served: &runtime::catalog::Deployment, platform: Platform) -> Option<String> {
    let source = checkpoint::file::snapshot::open(path).ok()?;
    let formats = poem_compiler::catalog::artifact_formats(&source).ok()?;
    let trace = served.trace(platform);
    let tables: Vec<&str> = trace.gathered_tables().map(|p| p.name.as_str()).collect();
    let mut told = std::collections::BTreeMap::<String, usize>::new();
    for (name, stored) in formats {
        let shape = (source.tensor(&name)).map_or(Vec::new(), |t| t.shape().to_vec());
        let word = |dtype: poem_ir::Dtype| poem::star::precision_word(dtype.into());
        let read = (platform.reads_stored(stored, shape.len()))
            .filter(|read| platform.reads_extents(*read, &shape))
            .filter(|read| !tables.contains(&name.as_str()) || platform.gathers_stored(*read));
        let lands = match read {
            Some(read) if read == stored => continue,
            Some(read) => format!("{} as {}", word(stored), word(read)),
            None => format!("{} widened", word(stored)),
        };
        *told.entry(lands).or_default() += 1;
    }
    let told: Vec<String> = (told.into_iter())
        .map(|(lands, weights)| format!("{lands} ({weights} weights)"))
        .collect();
    (!told.is_empty()).then(|| told.join(", "))
}

/// The architecture `arch` serving the artifact at `path` imported to a
/// target of it, every plane it reads held.
fn entry_serves(
    arch: &runtime::arch::Arch,
    path: &Path,
    platform: Platform,
) -> Result<runtime::catalog::Deployment> {
    let served = runtime::catalog::serve_program(arch, path, Some(platform), &[])
        .map_err(|why| anyhow::anyhow!("{}", why.0))?;
    runtime::catalog::clear_program();
    let source =
        runtime::engine::load::open_source(path, served.program().program.files_read_at(path))?;
    let contract = served
        .contract(&source, platform)
        .map_err(|why| anyhow::anyhow!("{why}"))?;
    // What the engine's load compiles of it first.
    let target = checkpoint::plan::StorageTarget::for_backend(storage(platform), 0, 1);
    checkpoint::plan::compile(
        &crate::import::checkpoint_metadata(path)?,
        &contract,
        target,
    )?;
    Ok(served)
}

pub(crate) fn storage(platform: Platform) -> checkpoint::types::BackendKind {
    use checkpoint::types::BackendKind;
    match platform {
        Platform::Cuda => BackendKind::Cuda,
        Platform::Metal => BackendKind::Metal,
        Platform::Vulkan => BackendKind::Vulkan,
        Platform::Wgpu => BackendKind::Wgpu,
        Platform::Xla => BackendKind::Xla,
        Platform::Cerebras => BackendKind::Cerebras,
    }
}

/// The precision an entry's deployment is packed at: the last it states.
fn quant_of(served: &runtime::catalog::Deployment) -> Option<String> {
    let last = served.deploy.weights.iter().last()?;
    Some(poem::star::precision_word(*last))
}

fn of_folder(
    source: &str,
    dir: &Path,
    engine: Engine,
    arch: Option<&runtime::arch::Arch>,
) -> Checked {
    if !dir.join("config.json").is_file() {
        let zts = checkpoint::file::read::discover_zt_files(dir);
        if let [only] = zts.as_slice() {
            return of_zt_file(source, only, engine, arch);
        }
    }
    model(source, dir, engine, arch)
}

fn blank(source: &str, kind: Kind) -> Checked {
    Checked {
        source: source.to_string(),
        kind,
        verdict: Verdict::Unsupported,
        reason: None,
        unchecked: None,
        reads: None,
        stale: None,
        package: None,
        deployment: None,
        backend: None,
        quant: None,
        base: None,
        adapter: None,
        parts: Vec::new(),
        slot: None,
        draws: false,
    }
}

fn unsupported(mut checked: Checked, reason: &str) -> Checked {
    checked.verdict = Verdict::Unsupported;
    checked.reason = Some(reason.to_string());
    checked.deployment = None;
    checked.backend = None;
    checked.unchecked = None;
    checked
}

/// What `trace`, `platform`'s, asks that its engine refuses before it reads a
/// weight ([`poem_compiler::swept_on`], [`poem_exec::admit_on`]). `trace` is `served`'s, its weights stored
/// at `formats`, by name.
pub(crate) fn lacks_a_kernel(
    served: &runtime::catalog::Deployment,
    engine: Engine,
    trace: poem_ir::Trace,
    formats: &BTreeMap<String, poem_ir::Dtype>,
) -> Option<String> {
    let platform = engine.platform;
    if let Err(why) = poem_compiler::swept_on(platform, trace.clone()) {
        return Some(why.to_string());
    }
    // A weight the platform reads joined is stored as its legs are, where
    // the file holds those.
    let joins = served.lowering(platform).joins;
    let streams = |format| platform.reads_stored(format, 3).is_some();
    let at = |name: &str| {
        let leg = || {
            let legs = &joins.iter().find(|join| join.name == name)?.legs;
            (legs.iter().filter_map(|leg| formats.get(leg))).find(|format| !streams(**format))
        };
        formats.get(name).or_else(leg).copied()
    };
    let imports_at = |target| {
        let held = &served.served;
        let knobs = poem::star::Knobs {
            kv: held.knobs.kv,
            parts: held.knobs.parts.clone(),
            recodes: true,
            ..poem::star::Knobs::default()
        };
        let program = held.program.as_values();
        (program.and_then(|program| program.laid(target, &knobs))).is_ok_and(|laid| {
            (formats.iter())
                .filter(|(_, format)| !streams(**format))
                .all(|(name, _)| laid.get(name).is_none_or(|to| streams(to.dtype)))
        })
    };
    let stored = poem_exec::Stored {
        at: &at,
        imports_at: &imports_at,
    };
    let why = (served.lacks_f16(platform, &trace))
        .or_else(|| poem_exec::admit_on(platform, trace, &stored).err())?;
    Some(format!("this model asks for what no kernel runs: {why}"))
}

/// What the release `served` reads stores each weight at, by name.
pub(crate) fn formats_of(
    served: &runtime::catalog::Deployment,
) -> BTreeMap<String, poem_ir::Dtype> {
    let held = &served.served.knobs.precisions;
    (held.iter())
        .map(|(name, at)| (name.clone(), at.dtype))
        .collect()
}

/// `served` as `platform`'s engine would load it: ready, or refused by what
/// that load refuses before it reads a weight, its weights stored at `formats`.
fn admitted(
    checked: Checked,
    served: &runtime::catalog::Deployment,
    engine: Engine,
    formats: &BTreeMap<String, poem_ir::Dtype>,
) -> Checked {
    let platform = engine.platform;
    let ready = Checked {
        verdict: Verdict::Ready,
        backend: Some(format!("{platform:?}").to_lowercase()),
        deployment: Some(served.name.clone()),
        quant: quant_of(served),
        ..checked
    };
    let trace = match served.try_trace(platform) {
        Ok(trace) => trace,
        Err(why) => return unsupported(ready, &why.0),
    };
    if let Some(why) = lacks_a_kernel(served, engine, trace, formats) {
        return unsupported(ready, &why);
    }
    let unchecked = match platform {
        Platform::Metal | Platform::Cerebras => {
            "whether it fits in memory, the kernels attention reads its KV cache by, and what \
             only reading the weights tells"
        }
        _ => {
            "whether it fits in memory, and whether this engine has a kernel for every op at \
             these weights"
        }
    };
    Checked {
        unchecked: Some(unchecked.to_string()),
        ..ready
    }
}

/// The release `served` reads of `source`, as an import lands it and
/// `platform`'s engine then loads it: refused by the plan of the import, or by
/// what that load refuses.
fn released(
    checked: Checked,
    served: &runtime::catalog::Deployment,
    engine: Engine,
    source: &ztensor::Source,
    metadata: &checkpoint::file::Metadata,
) -> Checked {
    if let Err(why) = crate::import::lands(served, source, metadata) {
        return unsupported(checked, &format!("no import lands it: {why:#}"));
    }
    match served.as_landed(engine.platform) {
        Ok(landed) => admitted(checked, &landed, engine, &formats_of(served)),
        Err(why) => unsupported(checked, &why.0),
    }
}

fn model(
    source_name: &str,
    dir: &Path,
    engine: Engine,
    arch: Option<&runtime::arch::Arch>,
) -> Checked {
    let platform = engine.platform;
    let mut checked = blank(source_name, Kind::Model);
    let pieces = match Pieces::find(dir, &[], &[dir.to_path_buf()]) {
        Ok(pieces) => pieces,
        Err(lacking) => return unsupported(checked, &format!("{lacking} beside it")),
    };
    if let Some(pieces) = &pieces {
        let named = |path: PathBuf| path.display().to_string();
        checked.parts = pieces.rest().into_iter().map(named).collect();
    }
    // (the release the rest of it is of states what is no weight)
    let home = pieces.as_ref().and_then(Pieces::release).unwrap_or(dir);
    // As an import reads it: the files its entry names, wherever they lie.
    let by_files =
        |why: String| match arch.map_or_else(|| crate::beside::named_by_files(dir), |_| None) {
            Some(arch) => model(source_name, dir, engine, Some(&arch)),
            None => unsupported(blank(source_name, Kind::Model), &why),
        };
    let files = match arch.map(|arch| read_of(arch, dir)) {
        None => None,
        Some(Ok(Some(beside))) => beside.files,
        Some(Ok(None)) => {
            return Checked {
                verdict: Verdict::Ready,
                backend: Some(format!("{platform:?}").to_lowercase()),
                package: arch.map(|arch| arch.file.clone()),
                unchecked: Some(
                    "its weights: some lie in another release, which `ztensor import` fetches \
                     (`--dry-run` says which)"
                        .into(),
                ),
                ..checked
            };
        }
        Some(Err(why)) => return unsupported(checked, &format!("{why:#}")),
    };
    let opened = match &pieces {
        Some(pieces) => pieces.open().map_err(anyhow::Error::from),
        None => runtime::engine::load::open_source(dir, files.as_deref()),
    };
    let opened = opened.and_then(|source| {
        let metadata = match &files {
            Some(files) => checkpoint::file::read::parse_metadata_files(dir, files)?,
            None => match &pieces {
                Some(pieces) => pieces.metadata()?,
                None => crate::import::checkpoint_metadata(dir)?,
            },
        };
        Ok((source, metadata))
    });
    let (source, metadata) = match &opened {
        Ok(opened) => opened,
        Err(why) => return by_files(format!("{why:#}")),
    };
    // The one named, or a model entry that reads it as it is stored, or
    // several alike: one is then the import's to name (`--arch`).
    if let Some(arch) = arch {
        return match crate::import::read_as(arch, home, source, metadata) {
            Ok(served) => {
                let checked = Checked {
                    package: Some(served.origin_name().to_string()),
                    ..checked
                };
                released(checked, &served, engine, source, metadata)
            }
            Err(why) => unsupported(checked, &format!("{why:#}")),
        };
    }
    use runtime::catalog::Unidentified;
    match runtime::catalog::identify_entry(home, source, metadata) {
        Ok(served) => {
            let program = &served.program().program;
            if program.files_read_at(dir).is_some() {
                // One that names the files it reads is read by those.
                let arch = runtime::arch::Arch::new(served.origin_name(), program.args().clone());
                return model(source_name, dir, engine, Some(&arch));
            }
            let checked = Checked {
                package: Some(served.origin_name().to_string()),
                ..checked
            };
            released(checked, &served, engine, source, metadata)
        }
        Err(several @ Unidentified::Several { .. }) => Checked {
            verdict: Verdict::Ready,
            backend: Some(format!("{platform:?}").to_lowercase()),
            reason: Some(several.naming_each(|entry| crate::import::naming(dir, entry))),
            unchecked: Some("which of them it is, and all a load asks of that one".into()),
            ..checked
        },
        Err(Unidentified::None { closest: None }) => by_files(no_deployment(dir)),
        Err(none) => by_files(none.to_string()),
    }
}

/// What an import by `arch` reads of the release at `dir`; none where some of
/// it is still to be fetched.
fn read_of(arch: &runtime::arch::Arch, dir: &Path) -> Result<Option<crate::beside::Beside>> {
    if dir.is_file() {
        return Ok(Some(crate::beside::Beside::default()));
    }
    let program = arch.open().map_err(|why| anyhow::anyhow!("{}", why.0))?;
    crate::beside::gather(&program, dir, crate::beside::Fetch::Unasked)
}

fn no_deployment(dir: &Path) -> String {
    let config: serde_json::Value = (std::fs::read_to_string(dir.join("config.json")).ok())
        .and_then(|text| {
            serde_json::from_str(&checkpoint::file::snapshot::python_literals(&text)).ok()
        })
        .unwrap_or_default();
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let quantized = config
        .get("quantization_config")
        .or_else(|| config.get("quantization"));
    match quantized {
        Some(quantization) => format!(
            "no deployment of the `{model_type}` models reads its quantization ({})",
            quantization_words(quantization)
        ),
        None => format!(
            "no deployment of the `{model_type}` models reads its weights as stored \
             (another size or layout than this build's models)"
        ),
    }
}

fn quantization_words(quantization: &serde_json::Value) -> String {
    let words: Vec<String> = ["quant_method", "bits", "group_size"]
        .iter()
        .filter_map(|key| {
            let value = quantization.get(*key)?;
            Some(match value {
                serde_json::Value::String(text) => text.clone(),
                other => format!("{key} {other}"),
            })
        })
        .collect();
    if words.is_empty() {
        "stated in its configuration".to_string()
    } else {
        words.join(", ")
    }
}

/// The LoRA adapter at `path`, read as a server reads one; and, where `arch`
/// names the model it is to ride on, laid onto that model.
fn adapter(
    source: &str,
    path: &Path,
    engine: Engine,
    arch: Option<&runtime::arch::Arch>,
) -> Checked {
    let checked = blank(source, Kind::Adapter);
    let read = match runtime::adapters::Adapter::read(path) {
        Ok(read) => read,
        Err(why) => return unsupported(checked, &why.0),
    };
    let mut targets: Vec<String> = (read.modules())
        .map(|module| match module.rsplit_once('.') {
            Some((_, leaf)) => leaf.to_string(),
            // (a trainer's flat name: its layers told as one)
            None => (module.split('_'))
                .map(|word| match word.parse::<usize>() {
                    Ok(_) => "*",
                    Err(_) => word,
                })
                .collect::<Vec<_>>()
                .join("_"),
        })
        .collect();
    targets.sort_unstable();
    targets.dedup();
    let mut checked = Checked {
        base: read.base.clone(),
        adapter: Some(Adapter {
            kind: "lora".to_string(),
            targets,
            rank: Some(read.rank() as u64),
            models: Vec::new(),
        }),
        ..checked
    };
    if matches!(engine.platform, Platform::Xla | Platform::Cerebras) {
        let engine = engine.platform.backend();
        return unsupported(checked, &format!("the {engine} engine serves no adapters"));
    }
    let Some(arch) = arch else {
        let models = read.models();
        checked.verdict = Verdict::Ready;
        if models.is_empty() {
            checked.unchecked = Some(
                "whether its base model takes it: no model installed does as its releases are \
                 named; name one by `--arch` to read why"
                    .into(),
            );
        }
        checked.adapter.as_mut().expect("set above").models = models;
        return checked;
    };
    checked.package = Some(arch.stem().to_string());
    match arch.open().and_then(|program| read.onto(&program)) {
        Ok(_) => Checked {
            verdict: Verdict::Ready,
            ..checked
        },
        Err(why) => unsupported(checked, &why.0),
    }
}

#[cfg(test)]
mod platform_tests {
    use super::*;

    /// A check refuses what the engine's load does, on a host of any kind, and
    /// a ready one says what is left to the load.
    #[test]
    fn a_check_refuses_what_a_metal_load_refuses() {
        let asked = |name: &str, platform| {
            let served = poem_compiler::catalog::deployment(name).expect("the catalog holds it");
            let formats = BTreeMap::new();
            admitted(
                blank(name, Kind::Model),
                served,
                Engine::from(platform),
                &formats,
            )
        };
        let ready = asked("f5_tts(size=base)-f16-kv-bf16", Platform::Metal);
        assert_eq!((ready.verdict, ready.reason), (Verdict::Ready, None));
        assert!(ready.unchecked.is_some());
        let refused = asked("f5_tts(size=base)-bf16-kv-bf16", Platform::Metal);
        assert_eq!(refused.verdict, Verdict::Unsupported);
        assert!(refused.reason.is_some_and(|why| why.contains("F16")));
    }

    /// A table of hashed rows in codes the platform would widen is refused
    /// beside the import that stores it in ones it reads.
    #[test]
    fn a_hashed_table_no_gather_reads_is_refused_with_its_cure() {
        let served = poem_compiler::catalog::deployment("qwen4(size=35b_a3b)-bf16-kv-bf16")
            .expect("the catalog holds it");
        let why = |held| {
            let formats = BTreeMap::from([("ple.table".to_string(), held)]);
            let metal = Engine::from(Platform::Metal);
            let trace = served.try_trace(metal.platform).expect("it traces");
            lacks_a_kernel(served, metal, trace, &formats)
        };
        let refused = why(poem_ir::Dtype::E4m3tensor).expect("held whole, it fits no device");
        for told in ["`ple.table`", "e4m3tensor", "--precision u8g64 --recode"] {
            assert!(refused.contains(told), "{refused}: does not say {told}");
        }
        assert_eq!(why(poem_ir::Dtype::U8g64), None);
    }

    /// A check asks of the engine the config boots, not this build's first.
    #[test]
    fn the_config_engine_names_the_engine_checked() {
        for (kind, want) in [
            ("vulkan", Platform::Vulkan),
            ("wgpu", Platform::Wgpu),
            ("cuda", Platform::Cuda),
            ("metal", Platform::Metal),
        ] {
            let doc = format!("[engine]\ntype = \"{kind}\"\ndevice = [\"{kind}:0\"]\n");
            assert_eq!(
                configured_platform(&doc).unwrap(),
                Some(want.into()),
                "{kind}"
            );
        }
        assert_eq!(configured_platform("").unwrap(), None);
        assert_eq!(
            configured_platform("[server]\nlisten = \"127.0.0.1:1\"\n").unwrap(),
            None
        );
        assert!(configured_platform("[engine]\ntype = \"abacus\"\n").is_err());
    }
}

#[cfg(test)]
mod kind_tests {
    use super::*;

    /// What a file of `tensors` (names and shapes, their values zeros) is said to
    /// be where no more than its kind is asked.
    fn kind_of(tensors: &[(&str, &[usize])]) -> Checked {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("it.safetensors");
        let (mut header, mut end) = (serde_json::Map::new(), 0);
        for (name, shape) in tensors {
            let start = end;
            end += shape.iter().product::<usize>() * 4;
            let held = serde_json::json!({
                "dtype": "F32", "shape": shape, "data_offsets": [start, end],
            });
            header.insert((*name).to_string(), held);
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.resize(bytes.len() + end, 0);
        std::fs::write(&file, bytes).unwrap();
        let metal = Engine::from(Platform::Metal);
        check(file.to_str().unwrap(), metal, None, Asked::Kind).unwrap()
    }

    #[test]
    fn half_of_an_ip_adapter_tells_the_models_it_is_for_and_its_encoder() {
        let adapter = |prompt: usize, picture: usize| {
            kind_of(&[
                ("image_proj.proj.weight", &[4, picture]),
                ("ip_adapter.1.to_k_ip.weight", &[2, prompt]),
            ])
        };
        for (prompt, picture, fits, opens) in [
            (2048, 1280, "sdxl.poem", "bigg"),
            (2048, 1024, "sdxl.poem", "vit_h"),
            (768, 1024, "sd15.poem", "vit_h"),
        ] {
            let said = adapter(prompt, picture);
            assert_eq!((said.kind, said.verdict), (Kind::Slot, Verdict::Ready));
            let slot = said.slot.unwrap();
            assert_eq!(slot.fits, [fits]);
            assert_eq!(slot.opens.as_deref(), Some(opens));
            assert_eq!(slot.half.as_deref(), Some("first"));
        }
        let encoder = kind_of(&[("visual_projection.weight", &[1024, 1280])]);
        let slot = encoder.slot.unwrap();
        assert_eq!(
            (slot.kind.as_str(), slot.half.as_deref()),
            ("look", Some("with"))
        );
        assert_eq!(slot.opens.as_deref(), Some("vit_h"));
        // a whole CLIP, its words' half beside it, is none
        let clip: [(&str, &[usize]); 2] = [
            ("visual_projection.weight", &[1024, 1280]),
            ("text_model.final_layer_norm.weight", &[8]),
        ];
        assert_eq!(kind_of(&clip).kind, Kind::Model);
    }

    #[test]
    fn what_no_slot_holds_is_refused_by_what_it_is() {
        for (name, shape, kind, what) in [
            (
                "lllite_unet_input_blocks_4.depth.0.weight",
                &[2, 2][..],
                "control",
                "ControlNet-LLLite",
            ),
            (
                "ip_adapter.1.to_k_ip.weight",
                &[2, 2048],
                "look",
                "Plus or FaceID",
            ),
        ] {
            let said = kind_of(&[(name, shape)]);
            assert_eq!(
                (said.kind, said.verdict),
                (Kind::Slot, Verdict::Unsupported)
            );
            assert_eq!(said.slot.unwrap().kind, kind);
            assert!(
                said.reason.as_ref().unwrap().contains(what),
                "{:?}",
                said.reason
            );
        }
    }

    #[test]
    fn a_model_is_said_to_draw_without_asking_which_it_is() {
        for (name, draws) in [
            ("model.diffusion_model.input_blocks.0.0.weight", true),
            ("net.llm_adapter.blocks.0.cross_attn.q_proj.weight", true),
            ("model.layers.0.self_attn.q_proj.weight", false),
        ] {
            let said = kind_of(&[(name, &[2, 2])]);
            assert_eq!((said.kind, said.verdict), (Kind::Model, Verdict::Unasked));
            assert_eq!(said.draws, draws, "{name}");
        }
    }
}

#[cfg(test)]
mod drawing_tests {
    use inferlet::drawing::{Drawing, Makes};

    /// Each model the latent driver answers for states what a request may ask
    /// of it, and what it gets where it asks nothing, at every size it has.
    #[test]
    fn every_model_that_draws_states_what_it_takes() {
        runtime::catalog::require().unwrap();
        let read = |stem: &String| -> Vec<(String, Drawing)> {
            let open = |args: &poem::Args| runtime::catalog::open_entry(stem, args, None).unwrap();
            let plain = open(&poem::Args::new());
            let meta = |program: &poem::star::Program| -> serde_json::Value {
                serde_json::from_str(&program.meta()).unwrap_or_default()
            };
            if meta(&plain).get("latent").is_none() {
                return Vec::new();
            }
            let at_size = |size: String| {
                let args = poem::Args::parse([format!("size={size}").as_str()]).unwrap();
                (format!("{stem} {size}"), meta(&open(&args)))
            };
            let mut metas: Vec<_> = plain.sizes().into_iter().map(at_size).collect();
            if metas.is_empty() {
                metas.push((stem.clone(), meta(&plain)));
            }
            // (a family may draw at some of its sizes alone)
            let said = |(name, meta): (String, serde_json::Value)| {
                let said = Drawing::of(&meta).unwrap_or_else(|why| panic!("{name}: {why}"));
                Some((name, said?))
            };
            metas.into_iter().filter_map(said).collect()
        };
        let stems = runtime::catalog::entries();
        let workers = std::thread::available_parallelism().map_or(1, usize::from);
        let said: Vec<_> = std::thread::scope(|scope| {
            let read = &read;
            let each: Vec<_> = stems
                .chunks(stems.len().div_ceil(workers))
                .map(|stems| scope.spawn(move || stems.iter().flat_map(read).collect::<Vec<_>>()))
                .collect();
            (each.into_iter())
                .flat_map(|one| one.join().unwrap())
                .collect()
        });
        assert!(said.len() > 20, "{} models", said.len());
        for (name, said) in &said {
            // (a restorer takes its one step, whatever is asked)
            let steps = said.steps.is_some() || said.makes == Makes::LargerPictures;
            assert!(steps, "{name}");
            let sizes = said.sizes.is_some_and(|sizes| sizes.step > 0);
            assert_eq!(sizes, said.makes == Makes::Pictures, "{name}: {said:?}");
        }
        let of = |size: &str| &said.iter().find(|(name, _)| name == size).unwrap().1;
        let krea = of("krea2 12b");
        assert_eq!((krea.guidance, krea.negative), (Some(1.0), true));
        assert_eq!(of("kandinsky_sr 2p0").makes, Makes::LargerPictures);
    }
}

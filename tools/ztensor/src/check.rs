//! Local checkpoint, `.zt` artifact, or adapter compatibility checking (`ztensor families`, `ztensor check`).

#[cfg(test)]
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use checkpoint::file::pieces::Pieces;
use checkpoint::file::serve::{CONTROL_KEY, CONTROL_KINDS_KEY, LORA_KEY, UPSCALER_KEY};
use runtime::engine::load::Platform;
use serde::{Deserialize, Serialize};

use crate::overlay::Told;

/// The checks `--many` runs at once.
const AT_ONCE: usize = 8;

/// What a local source is.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Kind {
    /// A whole model.
    Model,
    /// Weights that ride on a base model.
    Adapter,
    /// A diffusion model's LoRA.
    Lora,
    /// A ControlNet.
    ControlNet,
    /// What makes a finished picture larger.
    Upscaler,
    /// A VAE by itself.
    Vae,
    /// An IP-Adapter, which draws in the look of a picture.
    Look,
    /// The image encoder an IP-Adapter reads a picture by.
    LookEncoder,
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
    /// It is none of what goes with a model, and only that was asked.
    Unasked,
}

/// An adapter's facts, as its own files state them.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Adapter {
    /// The kind of adapter: `lora` and the rest, or a Stanza program's name.
    #[serde(rename = "type")]
    pub kind: String,
    /// What it attaches to.
    pub targets: Vec<String>,
    /// Its rank, where it has one.
    pub rank: Option<u64>,
    /// The one model whose layers a LoRA adds to, at its size (`flux2(size=klein_9b)`).
    #[serde(default)]
    pub model: Option<String>,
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
    /// The model an adapter rides on, or that a file says it was made for.
    pub base: Option<String>,
    /// An adapter's facts, or a LoRA's.
    pub adapter: Option<Adapter>,
    /// The entries an import takes it for, where it is no model of its own.
    pub fits: Vec<String>,
    /// The channels of the latents a VAE decodes.
    pub channels: Option<u64>,
    /// The kinds of picture a union ControlNet draws by, each by the name a
    /// request gives it; none of one that draws by a single kind.
    pub kinds: Vec<String>,
    /// The image encoder of a look, as the argument `look` names it.
    pub look: Option<String>,
    /// What the model is read with, where the source is only what draws in it.
    pub parts: Vec<String>,
    /// Whether a file that goes with no model holds what draws in a diffusion
    /// one, where which model it is was not asked.
    pub draws: bool,
}

/// Checks local folder paths concurrently (`AT_ONCE` worker threads) and invokes `on_each`
/// with `(source, Result<Checked>)` as each finishes.
pub fn check_many<S, F>(
    lines: &[S],
    platform: Platform,
    arch: Option<&runtime::arch::Arch>,
    beside: bool,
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
                    let checked = match beside {
                        true => check_beside(source),
                        false => check(source, platform, arch),
                    };
                    on_each(source, checked);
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

/// The engine a check asks about: `--platform`, else the config's
/// `[engine] type`, else this host's.
pub fn platform_of(explicit: Option<&str>, config: Option<&Path>) -> Result<Platform> {
    Ok(named_platform(explicit, config)?.unwrap_or_else(crate::import::default_host_platform))
}

/// The platform the user names: `explicit`, else the `[engine].type` of the
/// config at `config`; none where neither names one.
pub fn named_platform(explicit: Option<&str>, config: Option<&Path>) -> Result<Option<Platform>> {
    if let Some(word) = explicit {
        return crate::import::parse_platform(word).map(Some);
    }
    let Some(path) = config else {
        return Ok(None);
    };
    let doc = std::fs::read_to_string(path)
        .map_err(|why| anyhow::anyhow!("cannot read config {}: {why}", path.display()))?;
    configured_platform(&doc)
        .map_err(|why| anyhow::anyhow!("the config at {}: {why:#}", path.display()))
}

fn configured_platform(doc: &str) -> Result<Option<Platform>> {
    let file: toml::Value =
        toml::from_str(doc).map_err(|why| anyhow::anyhow!("the config is not TOML: {why}"))?;
    let Some(kind) = file
        .get("engine")
        .and_then(|e| e.get("type"))
        .and_then(toml::Value::as_str)
    else {
        return Ok(None);
    };
    crate::import::parse_platform(kind).map(Some)
}

/// Checks what is at `source`: a folder or a file of weights, whatever its
/// name says, or a packed `.zt` artifact, as the architecture `arch` serves it.
pub fn check(
    source: &str,
    platform: Platform,
    arch: Option<&runtime::arch::Arch>,
) -> Result<Checked> {
    runtime::catalog::require().map_err(|why| anyhow::anyhow!("{why}"))?;
    let path = Path::new(source);
    if path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("zt"))
    {
        return Ok(of_zt_file(source, path, platform, arch));
    }
    if path.is_dir() {
        return Ok(of_folder(source, path, platform, arch));
    }
    if !path.is_file() {
        bail!("{source}: there is no such file or folder");
    }
    Ok(beside_a_model(source, path).unwrap_or_else(|| model(source, path, platform)))
}

/// Checks what is at `source` as [`check`] does where it goes with a model (a
/// LoRA, a ControlNet, a VAE, an IP-Adapter). Anything else is said to be a
/// model, and which one reads it is not looked for, which takes seconds: only
/// whether it holds what draws in one ([`Checked::draws`]).
pub fn check_beside(source: &str) -> Result<Checked> {
    runtime::catalog::require().map_err(|why| anyhow::anyhow!("{why}"))?;
    let path = Path::new(source);
    if !path.exists() {
        bail!("{source}: there is no such file or folder");
    }
    let zt = path
        .extension()
        .is_some_and(|kind| kind.eq_ignore_ascii_case("zt"));
    let told = match zt {
        true => imported(source, path),
        false => beside_a_model(source, path),
    };
    Ok(told.unwrap_or_else(|| {
        let held = (!zt && path.is_file())
            .then(|| crate::import::checkpoint_metadata(path).ok())
            .flatten();
        Checked {
            verdict: Verdict::Unasked,
            draws: held.is_some_and(|held| checkpoint::file::pieces::holds_denoiser(path, &held)),
            ..blank(source, Kind::Model)
        }
    }))
}

/// What is at `path`, where it is no model but what goes with one: told as an
/// import tells it, by its weights.
fn beside_a_model(source: &str, path: &Path) -> Option<Checked> {
    if checkpoint::file::diffusers::is_pipeline(path) {
        return None;
    }
    let metadata = crate::import::checkpoint_metadata(path).ok()?;
    let opened = || runtime::engine::load::open_source(path, None).ok();
    let taken = |checked: Checked, fits: Result<Vec<String>>| match fits {
        Ok(fits) => Checked {
            verdict: Verdict::Ready,
            fits,
            ..checked
        },
        Err(why) => unsupported(checked, &format!("{why:#}")),
    };
    if crate::lora::is_lora(&metadata) {
        let told = crate::lora::told(path, &opened()?);
        let checked = Checked {
            base: told.made_for,
            adapter: Some(Adapter {
                kind: told.kind.to_string(),
                targets: Vec::new(),
                rank: told.rank,
                model: told.model,
            }),
            ..blank(source, Kind::Lora)
        };
        return Some(taken(checked, told.fits));
    }
    if crate::control::is_control(&metadata) {
        let (base, told) = crate::control::told(&opened()?, &metadata);
        let (fits, kinds) = match told {
            Ok((entry, kinds)) => (Ok(vec![entry]), kinds),
            Err(why) => (Err(why), Vec::new()),
        };
        let checked = Checked {
            base,
            kinds,
            ..blank(source, Kind::ControlNet)
        };
        return Some(taken(checked, fits));
    }
    if crate::upscaler::is_upscaler(&metadata) {
        let fits = crate::upscaler::told(&opened()?, &metadata);
        return Some(taken(blank(source, Kind::Upscaler), fits));
    }
    let some = |fits: Vec<String>, what: &str| match fits.is_empty() {
        true => Err(anyhow::anyhow!(
            "no model here takes {what} of another file"
        )),
        false => Ok(fits),
    };
    Some(match crate::overlay::told(&metadata)? {
        Told::Vae { channels, fits } => {
            let checked = Checked {
                channels: Some(channels),
                unchecked: Some(
                    "whether it is made for the model it is given to: SD 1.5's and SDXL's differ \
                     in their numbers alone"
                        .to_string(),
                ),
                ..blank(source, Kind::Vae)
            };
            let what = format!("a VAE of {channels} channels");
            taken(checked, some(fits, &what))
        }
        Told::Look(Ok((look, entry))) => {
            let checked = Checked {
                look: Some(look.to_string()),
                ..blank(source, Kind::Look)
            };
            taken(checked, Ok(vec![entry]))
        }
        Told::Look(Err(why)) => taken(blank(source, Kind::Look), Err(why)),
        Told::LookEncoder { name, fits } => {
            let checked = Checked {
                look: Some(name.to_string()),
                ..blank(source, Kind::LookEncoder)
            };
            taken(checked, some(fits, "an image encoder"))
        }
    })
}

/// What an import of a LoRA, a ControlNet or an upscaler wrote at `path`, by what it says
/// of itself; `None` for a model.
fn imported(source: &str, path: &Path) -> Option<Checked> {
    let held = checkpoint::file::zt::read_attributes(path).ok()?;
    if held.contains_key(UPSCALER_KEY) {
        return Some(Checked {
            verdict: Verdict::Ready,
            fits: crate::upscaler::fits(),
            ..blank(source, Kind::Upscaler)
        });
    }
    let (kind, made_for) = [(Kind::Lora, LORA_KEY), (Kind::ControlNet, CONTROL_KEY)]
        .into_iter()
        .find_map(|(kind, key)| Some((kind, held.get(key)?)))?;
    // (a LoRA says its model with its arguments, `anima(size=2b)`)
    let stem = made_for.split('(').next().unwrap_or(made_for);
    Some(Checked {
        verdict: Verdict::Ready,
        fits: vec![format!("{stem}.poem")],
        kinds: (held.get(CONTROL_KINDS_KEY))
            .map(|kinds| kinds.split(',').map(str::to_string).collect())
            .unwrap_or_default(),
        ..blank(source, kind)
    })
}

pub(crate) fn of_zt_file(
    source: &str,
    path: &Path,
    platform: Platform,
    arch: Option<&runtime::arch::Arch>,
) -> Checked {
    if let Some(checked) = imported(source, path) {
        return checked;
    }
    let checked = blank(source, Kind::Model);
    // A `.zt` is served by the architecture that binds its tensors.
    let Some(arch) = arch else {
        return unsupported(
            checked,
            "it is served by the architecture that reads it: state it with `--arch \
             <family>.poem` and its `-a` arguments",
        );
    };
    let entry = match arch.open() {
        Ok(program) => program.identity(),
        Err(why) => {
            return unsupported(
                checked,
                &format!(
                    "`--arch {}{}` is no program this build serves: {}",
                    arch.file,
                    arch.flags(),
                    why.0
                ),
            );
        }
    };
    match entry_serves(arch, path, platform) {
        Ok(served) => {
            let checked = Checked {
                package: Some(entry),
                reads: reads(path, &served, platform),
                stale: runtime::catalog::rules_changed(arch, path).or_else(|| {
                    let source = checkpoint::file::snapshot::open(path).ok()?;
                    served.held_apart(&source)
                }),
                ..checked
            };
            admitted(checked, &served, platform)
        }
        Err(e) => unsupported(checked, &format!("{e:#}")),
    }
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
        let axes = source.tensor(&name).map_or(0, |t| t.shape().len());
        let word = |dtype: poem_ir::Dtype| poem::star::precision_word(dtype.into());
        let read = (platform.reads_stored(stored, axes))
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
        runtime::engine::load::open_source(path, served.program().program.checkpoint_files())?;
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

fn storage(platform: Platform) -> checkpoint::types::BackendKind {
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
    platform: Platform,
    arch: Option<&runtime::arch::Arch>,
) -> Checked {
    if dir.join("stanza.json").is_file() {
        return stanza(source, dir, platform);
    }
    // A diffusion model's LoRA is written so too, and an import takes it.
    let beside = beside_a_model(source, dir);
    if dir.join("adapter_config.json").is_file() {
        return (beside.filter(|checked| checked.verdict == Verdict::Ready))
            .unwrap_or_else(|| peft(source, dir));
    }
    if let Some(checked) = beside {
        return checked;
    }
    if !dir.join("config.json").is_file() {
        let zts = checkpoint::file::read::discover_zt_files(dir);
        if let [only] = zts.as_slice() {
            return of_zt_file(source, only, platform, arch);
        }
    }
    model(source, dir, platform)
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
        fits: Vec::new(),
        channels: None,
        kinds: Vec::new(),
        look: None,
        parts: Vec::new(),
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

/// What `trace`, `platform`'s, asks that no kernel of that engine runs, where
/// a shared crate tells it: all of Metal's, and f16 rows on an engine that
/// computes none. `None` says nothing of the rest.
pub(crate) fn lacks_a_kernel(platform: Platform, trace: poem_ir::Trace) -> Option<String> {
    let why = match platform {
        Platform::Metal => poem_exec::metal::admit(&poem_exec::metal::a16(trace)).err()?,
        Platform::Vulkan | Platform::Wgpu | Platform::Xla => {
            format!("`{}` lands f16 rows", trace.computes_f16()?)
        }
        Platform::Cuda | Platform::Cerebras => return None,
    };
    Some(format!("this model asks for what no kernel runs: {why}"))
}

/// `served` as `platform`'s engine would load it: ready, or refused by what
/// that load refuses before it reads a weight.
fn admitted(
    checked: Checked,
    served: &runtime::catalog::Deployment,
    platform: Platform,
) -> Checked {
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
    if let Some(why) = lacks_a_kernel(platform, trace) {
        return unsupported(ready, &why);
    }
    let unchecked = match platform {
        Platform::Metal => {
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

/// The model in the folder `dir`, or in the one file there.
fn model(source_name: &str, dir: &Path, platform: Platform) -> Checked {
    let mut checked = blank(source_name, Kind::Model);
    let pieces = match Pieces::find(dir, &[], &[dir.to_path_buf()]) {
        Ok(pieces) => pieces,
        Err(lacking) => return unsupported(checked, &format!("{lacking} beside it")),
    };
    if let Some(pieces) = &pieces {
        let named = |path: PathBuf| path.display().to_string();
        checked.parts = pieces.rest().into_iter().map(named).collect();
    }
    let home = pieces.as_ref().and_then(Pieces::release).unwrap_or(dir);
    let config: Option<serde_json::Value> = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|text| {
            serde_json::from_str(&checkpoint::file::snapshot::python_literals(&text)).ok()
        });
    // (a diffusers pipeline states what its folders hold, and one file nothing)
    let states = dir.is_file() || checkpoint::file::diffusers::is_pipeline(dir);
    if config.is_none() && !states {
        return unsupported(checked, "it states no `config.json`");
    }
    let opened = match &pieces {
        Some(pieces) => (pieces.open().map_err(anyhow::Error::from))
            .and_then(|source| Ok((source, pieces.metadata()?))),
        None => runtime::engine::load::open_source(dir, None)
            .and_then(|source| Ok((source, crate::import::checkpoint_metadata(dir)?))),
    };
    // A model entry reads it as it is stored, or several alike: one is then
    // the import's to name (`--arch`).
    if let Ok((source, metadata)) = &opened {
        use runtime::catalog::Unidentified;
        match runtime::catalog::identify_entry(home, source, metadata) {
            Ok(served) => {
                let checked = Checked {
                    package: Some(served.origin_name().to_string()),
                    ..checked
                };
                return admitted(checked, &served, platform);
            }
            Err(several @ Unidentified::Several { .. }) => {
                return Checked {
                    verdict: Verdict::Ready,
                    backend: Some(format!("{platform:?}").to_lowercase()),
                    reason: Some(several.naming_each(|entry| crate::import::naming(dir, entry))),
                    unchecked: Some("which of them it is, and all a load asks of that one".into()),
                    ..checked
                };
            }
            Err(none @ Unidentified::NoImporters) => {
                return unsupported(checked, &none.to_string());
            }
            Err(none @ Unidentified::None { .. }) if config.is_none() => {
                return unsupported(checked, &none.to_string());
            }
            Err(Unidentified::None { .. }) => {}
        }
    }
    if let Err(why) = opened {
        return unsupported(checked, &format!("{why:#}"));
    }
    unsupported(checked, &no_deployment(&config.unwrap_or_default()))
}

fn no_deployment(config: &serde_json::Value) -> String {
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

#[derive(Deserialize)]
struct Stanza {
    model: String,
    package: String,
    stanza: String,
    banks: Vec<Bank>,
}

#[derive(Deserialize)]
struct Bank {
    name: String,
    shape: Vec<u64>,
}

fn stanza(source: &str, dir: &Path, platform: Platform) -> Checked {
    let checked = blank(source, Kind::Adapter);
    let stated: Stanza = match std::fs::read(dir.join("stanza.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
    {
        Some(stated) => stated,
        None => return unsupported(checked, "its `stanza.json` cannot be read"),
    };
    let mut targets: Vec<String> = Vec::new();
    for bank in &stated.banks {
        let target = bank
            .name
            .split('.')
            .skip_while(|word| *word == "layers" || word.bytes().all(|b| b.is_ascii_digit()))
            .collect::<Vec<_>>();
        let target = target[..target.len().saturating_sub(1)].join(".");
        if !targets.contains(&target) {
            targets.push(target);
        }
    }
    let checked = Checked {
        base: Some(stated.model.clone()),
        package: Some(stated.package.clone()),
        adapter: Some(Adapter {
            kind: stated.stanza.clone(),
            targets,
            model: None,
            rank: stated
                .banks
                .iter()
                .find(|bank| bank.name.ends_with(".lora_a"))
                .and_then(|bank| bank.shape.first().copied()),
        }),
        ..checked
    };
    let Ok(base) = runtime::catalog::open_spec(&stated.model) else {
        return unsupported(
            checked,
            &format!("this build ships no `{}` for it to ride on", stated.model),
        );
    };
    let trace = match base.trace(&stated.model, platform, &poem::star::Knobs::default()) {
        Ok(trace) => trace,
        Err(why) => return unsupported(checked, &format!("{why:#}")),
    };
    let registered: Vec<&str> = trace
        .banks
        .iter()
        .filter(|bank| bank.kind == poem_ir::BankKind::Adapter)
        .map(|bank| bank.name.as_str())
        .collect();
    match stated
        .banks
        .iter()
        .find(|bank| !registered.contains(&bank.name.as_str()))
    {
        Some(bank) => unsupported(
            checked,
            &format!(
                "`{}`'s program has no attachment point for its bank `{}`",
                stated.model, bank.name
            ),
        ),
        None => Checked {
            verdict: Verdict::Ready,
            ..checked
        },
    }
}

#[derive(Deserialize)]
struct Peft {
    base_model_name_or_path: Option<String>,
    peft_type: Option<String>,
    #[serde(default)]
    target_modules: serde_json::Value,
    r: Option<u64>,
}

fn peft(source: &str, dir: &Path) -> Checked {
    let checked = blank(source, Kind::Adapter);
    let stated: Peft = match std::fs::read(dir.join("adapter_config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
    {
        Some(stated) => stated,
        None => return unsupported(checked, "its `adapter_config.json` cannot be read"),
    };
    let targets = match stated.target_modules {
        serde_json::Value::Array(items) => items
            .iter()
            .filter_map(|item| item.as_str().map(str::to_string))
            .collect(),
        serde_json::Value::String(pattern) => vec![pattern],
        _ => Vec::new(),
    };
    let kind = stated
        .peft_type
        .unwrap_or_else(|| "lora".to_string())
        .to_ascii_lowercase();
    let checked = Checked {
        base: stated.base_model_name_or_path,
        adapter: Some(Adapter {
            kind: kind.clone(),
            targets,
            rank: stated.r,
            model: None,
        }),
        ..checked
    };
    unsupported(
        checked,
        &format!(
            "this build reads no PEFT {kind} adapter: no program here names its target modules \
             as attachment points"
        ),
    )
}

#[cfg(test)]
mod kind_tests {
    use super::*;

    /// A tensor of a file: its name and shape.
    type Tensor<'a> = (&'a str, &'a [u64]);

    /// A safetensors file at `dir` of `tensors`, every value of them zero, its
    /// header stating `says`.
    fn file(dir: &Path, name: &str, says: serde_json::Value, tensors: &[Tensor<'_>]) -> String {
        use std::io::Write;
        let (mut header, mut end) = (serde_json::Map::new(), 0);
        header.insert("__metadata__".to_string(), says);
        for (name, shape) in tensors {
            let from = end;
            end += 2 * shape.iter().product::<u64>();
            let entry = serde_json::json!({
                "dtype": "F16", "shape": shape, "data_offsets": [from, end],
            });
            header.insert((*name).to_string(), entry);
        }
        let header = serde_json::to_vec(&header).unwrap();
        let path = dir.join(name);
        let mut out = std::fs::File::create(&path).unwrap();
        out.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        out.write_all(&header).unwrap();
        out.set_len(8 + header.len() as u64 + end).unwrap();
        path.display().to_string()
    }

    /// What `check` says of a file of `tensors` whose header states `says`.
    fn told(says: serde_json::Value, tensors: &[Tensor<'_>]) -> Checked {
        let dir = tempfile::tempdir().unwrap();
        let at = file(dir.path(), "a.safetensors", says, tensors);
        check(&at, Platform::Metal, None).unwrap()
    }

    fn none() -> serde_json::Value {
        serde_json::json!({})
    }

    /// Each kind of file is told by its weights, with the entries that take it.
    #[test]
    fn a_file_is_told_by_what_it_holds() {
        let first: Tensor<'_> = ("decoder.conv_in.weight", &[512, 4, 3, 3]);
        let vae = told(none(), &[first]);
        assert_eq!((vae.kind, vae.verdict), (Kind::Vae, Verdict::Ready));
        assert_eq!(vae.channels, Some(4));
        assert_eq!(vae.fits, ["sd15.poem", "sdxl.poem"]);
        let kept = told(
            none(),
            &[("first_stage_model.decoder.conv_in.weight", first.1)],
        );
        assert_eq!((kept.kind, kept.fits), (Kind::Vae, vae.fits));

        let adapter = |rows: u64, embeds: u64| {
            let look: [Tensor<'_>; 2] = [
                ("image_proj.proj.weight", &[rows, embeds]),
                ("ip_adapter.1.to_k_ip.weight", &[1, 1]),
            ];
            told(none(), &look)
        };
        for (rows, embeds, look, entry) in [
            (8192, 1280, "bigg", "sdxl.poem"),
            (8192, 1024, "vit_h", "sdxl.poem"),
            (3072, 1024, "vit_h", "sd15.poem"),
        ] {
            let said = adapter(rows, embeds);
            assert_eq!((said.kind, said.verdict), (Kind::Look, Verdict::Ready));
            assert_eq!(
                (said.look.as_deref(), &*said.fits),
                (Some(look), &[entry.to_string()][..])
            );
        }

        let encoder: Tensor<'_> = ("visual_projection.weight", &[1024, 1280]);
        let said = told(none(), &[encoder]);
        assert_eq!(
            (said.kind, said.verdict),
            (Kind::LookEncoder, Verdict::Ready)
        );
        assert_eq!(said.look.as_deref(), Some("vit_h"));

        let q = "lora_unet_middle_block_1_transformer_blocks_0_attn2_to_k";
        let (down, up) = (
            format!("{q}.lora_down.weight"),
            format!("{q}.lora_up.weight"),
        );
        let says = serde_json::json!({"ss_base_model_version": "sd_v1"});
        let said = told(says, &[(&down, &[4, 768]), (&up, &[1280, 4])]);
        assert_eq!(
            (said.kind, said.verdict),
            (Kind::Lora, Verdict::Ready),
            "{:?}",
            said.reason
        );
        assert_eq!(
            (&*said.fits, said.base.as_deref()),
            (&["sd15.poem".to_string()][..], Some("sd_v1"))
        );
        let adapter = said.adapter.unwrap();
        assert_eq!(
            (adapter.rank, adapter.model.as_deref()),
            (Some(4), Some("sd15"))
        );
    }

    /// One that no import takes still says what it is, and why not.
    #[test]
    fn a_file_no_import_takes_says_what_it_is() {
        let q = "lora_unet_middle_block_1_transformer_blocks_0_attn2_to_k";
        let (down, up) = (
            format!("{q}.lora_down.weight"),
            format!("{q}.lora_up.weight"),
        );
        let scale = format!("{q}.dora_scale");
        let cases: &[(&[Tensor<'_>], Kind, &str)] = &[
            (
                &[(&down, &[4, 768]), (&up, &[1280, 4]), (&scale, &[1, 768])],
                Kind::Lora,
                "DoRA",
            ),
            (
                &[
                    ("lora_unet_nowhere.lora_down.weight", &[4, 8]),
                    ("lora_unet_nowhere.lora_up.weight", &[8, 4]),
                ],
                Kind::Lora,
                "layers it adds to",
            ),
            (
                &[
                    ("controlnet_cond_embedding.conv_in.weight", &[16, 3, 3, 3]),
                    ("task_embedding", &[6, 320]),
                    ("transformer_layes.1.ln_1.bias", &[320]),
                ],
                Kind::ControlNet,
                "several layers",
            ),
            (
                &[
                    ("image_proj.latents", &[1, 16, 1280]),
                    ("ip_adapter.1.to_k_ip.weight", &[1, 1]),
                ],
                Kind::Look,
                "Plus or FaceID",
            ),
            (
                &[
                    ("image_proj.proj.weight", &[4096, 1024]),
                    ("ip_adapter.1.to_k_ip.weight", &[1, 1]),
                ],
                Kind::Look,
                "another model's prompts",
            ),
            (
                &[("decoder.conv1.weight", &[384, 16, 3, 3, 3])],
                Kind::Vae,
                "16 channels",
            ),
            (&[("a.weight", &[2, 2])], Kind::Model, "no model entry"),
            // (a model beside its VAE is no VAE)
            (
                &[
                    ("decoder.conv_in.weight", &[512, 4, 3, 3]),
                    ("blocks.0.weight", &[2, 2]),
                    ("blocks.1.weight", &[2, 2]),
                ],
                Kind::Model,
                "no model entry",
            ),
        ];
        for (tensors, kind, why) in cases {
            let said = told(none(), tensors);
            assert_eq!(
                (said.kind, said.verdict),
                (*kind, Verdict::Unsupported),
                "{tensors:?}"
            );
            assert!(
                said.reason
                    .as_deref()
                    .is_some_and(|said| said.contains(why)),
                "{said:?}"
            );
            assert!(said.fits.is_empty());
        }
        let beside = |tensors: &[Tensor<'_>]| {
            let dir = tempfile::tempdir().unwrap();
            let at = file(dir.path(), "a.safetensors", none(), tensors);
            check_beside(&at).unwrap()
        };
        for (tensors, kind, _) in cases {
            let said = beside(tensors);
            let verdict = match kind {
                Kind::Model => Verdict::Unasked,
                _ => Verdict::Unsupported,
            };
            assert_eq!((said.kind, said.verdict), (*kind, verdict), "{tensors:?}");
            assert!(!said.draws, "{tensors:?}");
        }
        // (which model it is of is not asked, only that it is one that draws)
        for name in [
            "model.diffusion_model.input_blocks.0.0.weight",
            "net.llm_adapter.blocks.0.cross_attn.q_proj.weight",
        ] {
            let said = beside(&[(name, &[2, 2])]);
            assert_eq!((said.kind, said.draws), (Kind::Model, true), "{name}");
        }
        let said = told(none(), cases[0].0);
        assert_eq!(said.adapter.unwrap().kind, "DoRA");
    }

    /// What an import of a LoRA wrote says so, a file of no weights is no
    /// model, and one that is not there is an error.
    #[test]
    fn an_imported_lora_is_told_and_other_files_are_not_taken_for_one() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a.zt");
        let says = BTreeMap::from([(LORA_KEY.to_string(), "sdxl".to_string())]);
        checkpoint::file::write::Writer::create(&out, &says)
            .unwrap()
            .finish()
            .unwrap();
        let said = check(&out.display().to_string(), Platform::Metal, None).unwrap();
        assert_eq!((said.kind, said.verdict), (Kind::Lora, Verdict::Ready));
        assert_eq!(said.fits, ["sdxl.poem"]);

        let text = dir.path().join("a.safetensors");
        std::fs::write(&text, "no weights").unwrap();
        let said = check(&text.display().to_string(), Platform::Metal, None).unwrap();
        assert_eq!(
            (said.kind, said.verdict),
            (Kind::Model, Verdict::Unsupported)
        );
        assert!(check("/nowhere/a.safetensors", Platform::Metal, None).is_err());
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
        let drawn = |stem: &String| {
            let driver = daemon::drivers::listed(&format!("{stem}.poem"), |_| None);
            driver.as_deref() == Some("latent.wasm")
        };
        let stems: Vec<_> = (runtime::catalog::entries().into_iter())
            .filter(drawn)
            .collect();
        assert!(stems.len() > 15, "{stems:?}");
        let read = |stem: &str| -> Vec<(String, Drawing)> {
            let open = |args: &poem::Args| runtime::catalog::open_entry(stem, args, None).unwrap();
            let sizes = open(&poem::Args::new()).sizes();
            let sizes = sizes.into_iter().map(|size| {
                let args = poem::Args::parse([format!("size={size}").as_str()]).unwrap();
                (format!("{stem} {size}"), open(&args).meta())
            });
            sizes
                .map(|(name, meta)| {
                    let meta = serde_json::from_str(&meta).unwrap();
                    let said = Drawing::of(&meta).unwrap_or_else(|why| panic!("{name}: {why}"));
                    let said = said.unwrap_or_else(|| panic!("{name} states no latent space"));
                    (name, said)
                })
                .collect()
        };
        let said: Vec<_> = std::thread::scope(|scope| {
            let read = &read;
            let each: Vec<_> = stems
                .iter()
                .map(|stem| scope.spawn(move || read(stem)))
                .collect();
            each.into_iter()
                .flat_map(|one| one.join().unwrap())
                .collect()
        });
        for (name, said) in &said {
            // (a restorer takes its one step, whatever is asked)
            assert!(
                said.steps.is_some() || said.makes == Makes::LargerPictures,
                "{name}"
            );
            let sizes = said.sizes.is_some_and(|sizes| sizes.step > 0);
            assert_eq!(sizes, said.makes == Makes::Pictures, "{name}: {said:?}");
        }
        let of = |size: &str| &said.iter().find(|(name, _)| name == size).unwrap().1;
        let krea = of("krea2 12b");
        assert_eq!((krea.guidance, krea.negative), (Some(1.0), true));
        assert_eq!(of("flux schnell").guidance, None);
        assert_eq!(of("kandinsky_sr 2p0").makes, Makes::LargerPictures);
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
            admitted(blank(name, Kind::Model), served, platform)
        };
        let ready = asked("f5_tts(size=base)-f16-kv-bf16", Platform::Metal);
        assert_eq!((ready.verdict, ready.reason), (Verdict::Ready, None));
        assert!(ready.unchecked.is_some());
        let refused = asked("f5_tts(size=base)-bf16-kv-bf16", Platform::Metal);
        assert_eq!(refused.verdict, Verdict::Unsupported);
        assert!(refused.reason.is_some_and(|why| why.contains("F16")));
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
            assert_eq!(configured_platform(&doc).unwrap(), Some(want), "{kind}");
        }
        assert_eq!(configured_platform("").unwrap(), None);
        assert_eq!(
            configured_platform("[server]\nlisten = \"127.0.0.1:1\"\n").unwrap(),
            None
        );
        assert!(configured_platform("[engine]\ntype = \"abacus\"\n").is_err());
    }
}

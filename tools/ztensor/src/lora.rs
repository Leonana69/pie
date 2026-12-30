//! A LoRA for a diffusion model, imported: the release a training tool wrote,
//! landed as the planes an engine merges into the model's weights
//! ([`engine::lora`]). Its tensors go by the tool's names for the model's
//! layers, which the family's importer states beside its own reads
//! (`loras(b, s, m)`). What its file scales it by (`alpha` over its rank) is
//! folded into its planes, so the artifact holds nothing but them.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};

use checkpoint::file::Metadata;
use checkpoint::file::emit::{self, Object};
use checkpoint::file::serve::{LORA_KEY, SOURCE_KEY, VERSION_KEY, is_artifact};
use checkpoint::file::zt::read_attributes;
use engine::lora::PLANES;
use half::{bf16, f16};
use ztensor::format::cbor::Value;
use ztensor::{Leaf, Term};

use crate::import::{ImportOptions, Outcome, Source, SpecTarget, artifact_path, pie_version};

/// The bytes a plane is laid at a multiple of: a merge copies each out, so
/// none is mapped on its own.
const ALIGN: u64 = 4096;

/// What a tensor of a LoRA's file is to the layer its name begins with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plane {
    Down,
    Up,
    Alpha,
}

/// How the tools that write LoRAs end their tensors' names: kohya's, PEFT's
/// and those diffusers wrote before it used PEFT.
const ENDINGS: &[(&str, Plane)] = &[
    (".lora_down.weight", Plane::Down),
    (".lora_up.weight", Plane::Up),
    (".lora_A.weight", Plane::Down),
    (".lora_B.weight", Plane::Up),
    (".lora_A.default.weight", Plane::Down),
    (".lora_B.default.weight", Plane::Up),
    (".lora_linear_layer.down.weight", Plane::Down),
    (".lora_linear_layer.up.weight", Plane::Up),
    (".lora.down.weight", Plane::Down),
    (".lora.up.weight", Plane::Up),
    ("_lora.down.weight", Plane::Down),
    ("_lora.up.weight", Plane::Up),
    (".alpha", Plane::Alpha),
];

/// What a name holds where its file is of another kind than a LoRA that adds
/// `up x down`, that kind's name, and what it is.
const OTHER_KINDS: &[(&str, &str, &str)] = &[
    (
        ".dora_scale",
        "DoRA",
        "a DoRA, which rescales the weight it adds to",
    ),
    (
        ".lora_magnitude_vector",
        "DoRA",
        "a DoRA, which rescales the weight it adds to",
    ),
    (".hada_", "LoHa", "a LoHa, a product of two LoRAs"),
    (".lokr_", "LoKr", "a LoKr, a Kronecker product"),
    (
        ".lora_mid.",
        "LoCon",
        "a LoCon in Tucker form, whose kernel is a third factor",
    ),
    (".oft_", "OFT", "an OFT, which rotates the weight"),
];

/// The layer the tensor `name` is of, and which plane of its LoRA.
fn plane_of(name: &str) -> Option<(&str, Plane)> {
    (ENDINGS.iter()).find_map(|&(ending, plane)| Some((name.strip_suffix(ending)?, plane)))
}

/// The other kind of LoRA the tensor `name` is of: its name, and what it is.
fn other_kind(name: &str) -> Option<(&'static str, &'static str)> {
    (OTHER_KINDS.iter()).find_map(|&(held, kind, what)| name.contains(held).then_some((kind, what)))
}

/// Whether what `metadata` describes is a LoRA by itself: it holds factors, and no weight
/// beside them. (A release that ships adapters of its own holds both.)
pub fn is_lora(metadata: &Metadata) -> bool {
    let names: HashSet<&str> = (metadata.tensors.iter())
        .map(|raw| raw.name.as_str())
        .collect();
    let mut factors = false;
    for &name in &names {
        let layer = match plane_of(name) {
            Some((_, Plane::Alpha)) => continue,
            Some((layer, _)) => layer,
            None if other_kind(name).is_some() => {
                factors = true;
                continue;
            }
            None => continue,
        };
        factors = true;
        let holds = |leaf: &str| names.contains(format!("{layer}.{leaf}").as_str());
        if holds("weight") || holds("base_layer.weight") {
            return false;
        }
    }
    factors
}

/// `layer` as the names an importer states are compared: PEFT's wrapper taken
/// off, an attention's leg by its own name where diffusers once named the
/// processor or the patch it hung its LoRA on, and each `.` the `_` kohya
/// writes for it.
fn spelled(layer: &str) -> String {
    let layer = layer.strip_prefix("base_model.model.").unwrap_or(layer);
    let layer = match layer.split_once(".processor.") {
        Some((at, "to_out")) => format!("{at}.to_out.0"),
        Some((at, leg)) => format!("{at}.{leg}"),
        None => match layer.split_once(".self_attn.to_") {
            Some((at, leg)) => format!("{at}.self_attn.{leg}_proj"),
            None => layer.to_string(),
        },
    };
    layer.replace('.', "_")
}

/// One layer's LoRA, by its tensors' names.
#[derive(Default)]
struct Layer<'a> {
    down: Option<&'a str>,
    up: Option<&'a str>,
    alpha: Option<&'a str>,
}

/// The layers `source` holds a LoRA of, each as it names it.
fn layers(source: &ztensor::Source) -> Result<BTreeMap<&str, Layer<'_>>> {
    let mut layers: BTreeMap<&str, Layer<'_>> = BTreeMap::new();
    for name in source.names() {
        if let Some((_, what)) = other_kind(name) {
            bail!("it is {what} (`{name}`); pie merges plain LoRAs alone");
        }
        let Some((layer, plane)) = plane_of(name) else {
            bail!(
                "it holds `{name}`, no factor of a LoRA, and importing it without would change it"
            );
        };
        let held = layers.entry(layer).or_default();
        let place = match plane {
            Plane::Down => &mut held.down,
            Plane::Up => &mut held.up,
            Plane::Alpha => &mut held.alpha,
        };
        if let Some(before) = place.replace(name) {
            bail!("it holds both `{before}` and `{name}`");
        }
    }
    Ok(layers)
}

/// Rows or columns of a layer, from the first to before the second.
type Run = (u64, u64);

/// A part of a LoRA's layer a program holds as a weight of its own: its rows
/// there, the runs of them in the weight's order, and its columns.
#[derive(Debug)]
struct Part {
    weight: poem::Weight,
    rows: Vec<Run>,
    columns: Run,
}

/// The rows and the columns a weight is of a layer, `None` for all of them.
type Cut = (Option<Vec<Run>>, Option<Run>);

/// What an importer states a weight by, read: its layer, and the rows and
/// columns of it that the weight is, `None` for all.
///
/// `layer.weight` is the whole, `layer.weight[0:8]` eight of its rows,
/// `layer.weight[8:16+0:8]` sixteen, the first eight after the others,
/// `layer.weight[:, 0:8]` eight of its columns, `layer.weight[:, 3]` the one.
fn stated_part(name: &str) -> Result<Option<(&str, Cut)>> {
    let (whole, cut) = match name
        .strip_suffix(']')
        .and_then(|name| name.rsplit_once('['))
    {
        Some((whole, cut)) => (whole, Some(cut)),
        None => (name, None),
    };
    // (a norm's scale and a bias are no product of factors)
    let Some(layer) = whole.strip_suffix(".weight") else {
        return Ok(None);
    };
    let run = |text: &str| {
        let (from, to) = match text.split_once(':') {
            Some((from, to)) => (from.parse().ok()?, to.parse().ok()?),
            None => {
                let at: u64 = text.parse().ok()?;
                (at, at.checked_add(1)?)
            }
        };
        (from < to).then_some((from, to))
    };
    let cut = match cut {
        None => Some((None, None)),
        Some(cut) => match cut.strip_prefix(":, ") {
            Some(columns) => run(columns).map(|columns| (None, Some(columns))),
            None => {
                let rows: Option<Vec<Run>> = cut.split('+').map(run).collect();
                rows.map(|rows| (Some(rows), None))
            }
        },
    };
    let cut = cut.ok_or_else(|| anyhow!("`{name}` is no part of a layer"))?;
    Ok(Some((layer, cut)))
}

impl Part {
    /// The part `[rows, columns]` of a layer that `weight` is; `None` for one
    /// of another shape, which no product of factors adds to.
    fn of(weight: poem::Weight, (rows, columns): Cut) -> Option<Part> {
        let held = match (&weight.shape[..], columns) {
            (&[rows, columns], _) => [rows, columns],
            // (one column of a layer is a weight of one axis)
            (&[rows], Some((from, to))) if to - from == 1 => [rows, 1],
            _ => return None,
        };
        Some(Part {
            weight,
            rows: rows.unwrap_or_else(|| vec![(0, held[0])]),
            columns: columns.unwrap_or((0, held[1])),
        })
    }

    fn sides(&self) -> [u64; 2] {
        let long = |&(from, to): &Run| to - from;
        [self.rows.iter().map(long).sum(), long(&self.columns)]
    }

    fn meets(&self, other: &Part) -> bool {
        let over = |a: &Run, b: &Run| a.0 < b.1 && b.0 < a.1;
        let rows = |run| other.rows.iter().any(|held| over(run, held));
        self.rows.iter().any(rows) && over(&self.columns, &other.columns)
    }
}

/// The rows and columns of the layer `parts` are, where they are it whole:
/// each of its places in one of them, and each part as large as its weight.
fn sides_of(parts: &[Part]) -> Option<[u64; 2]> {
    let rows = (parts.iter().flat_map(|part| &part.rows)).map(|run| run.1);
    let rows = rows.max()?;
    let columns = parts.iter().map(|part| part.columns.1).max()?;
    let area = |[rows, columns]: [u64; 2]| rows * columns;
    let whole = (parts.iter().enumerate()).all(|(at, part)| {
        let runs = &part.rows;
        let once = |(at, run): (usize, &Run)| {
            (runs[..at].iter()).all(|other| run.0 >= other.1 || other.0 >= run.1)
        };
        area(part.sides()) == part.weight.shape.iter().product::<u64>()
            && runs.iter().enumerate().all(once)
            && parts[..at].iter().all(|other| !part.meets(other))
    });
    let held: u64 = parts.iter().map(|part| area(part.sides())).sum();
    (whole && held == rows * columns).then_some([rows, columns])
}

/// The weights a program takes a LoRA's layers for, each layer as
/// [`spelled`]: one, or the parts of it that are each a weight.
struct Names(BTreeMap<String, Vec<Part>>);

impl Names {
    /// Those `program`'s importer states; None where it states none.
    fn of(program: &poem::star::Program) -> Result<Option<Names>> {
        let Some(stated) = program.lora_names()? else {
            return Ok(None);
        };
        let mut names: BTreeMap<String, Vec<Part>> = BTreeMap::new();
        for (name, weight) in stated {
            let read = stated_part(&name).with_context(|| program.entry().to_string())?;
            let Some((layer, cut)) = read else { continue };
            let Some(part) = Part::of(weight, cut) else {
                continue;
            };
            let parts = names.entry(spelled(layer)).or_default();
            // (several names are often spelled alike)
            let same = |held: &Part| {
                held.weight.name == part.weight.name
                    && (&held.rows, held.columns) == (&part.rows, part.columns)
            };
            if !parts.iter().any(same) {
                parts.push(part);
            }
        }
        for (layer, parts) in &names {
            if sides_of(parts).is_none() {
                let held: Vec<&str> = parts.iter().map(|part| &*part.weight.name).collect();
                bail!(
                    "`{}`: a LoRA's `{layer}` is stated as `{}`, which are not it whole and once",
                    program.entry(),
                    held.join("` and `")
                );
            }
        }
        Ok(Some(Names(names)))
    }

    /// How many of `layers` the program holds, and the first it does not.
    fn held<'a>(&self, layers: &BTreeMap<&'a str, Layer<'_>>) -> (usize, Option<&'a str>) {
        let missed = |layer: &&&str| !self.0.contains_key(&spelled(layer));
        let missing = layers.keys().filter(missed).count();
        (layers.len() - missing, layers.keys().find(missed).copied())
    }
}

/// The program a LoRA is read for.
struct Target {
    entry: String,
    /// It with its arguments, as a config spells it (`sdxl`).
    spelling: String,
    names: Names,
}

impl Target {
    fn of(program: &poem::star::Program) -> Result<Option<Target>> {
        let entry = program.entry();
        let stem = Path::new(entry).file_stem().and_then(|stem| stem.to_str());
        let spelling =
            poem_compiler::catalog::program_spelling(stem.unwrap_or(entry), program.args());
        Ok(Names::of(program)?.map(|names| Target {
            entry: format!("{}.poem", stem.unwrap_or(entry)),
            spelling,
            names,
        }))
    }
}

/// Why `target` is not the program of the LoRA `source`: it holds `held` of its
/// `of` layers, and none it names `missed`.
fn unheld(
    target: &Target,
    source: &ztensor::Source,
    (held, of): (usize, usize),
    missed: &str,
) -> anyhow::Error {
    let made_for = match made_for(source) {
        Some(base) => format!("its file says it was made for `{base}`"),
        None => "it was made for another model".to_string(),
    };
    anyhow!(
        "`{}` holds {held} of the {of} layers it adds to, and no `{missed}`: {made_for}",
        target.spelling,
    )
}

/// `program`, an entry at the size it takes where none is named, and it at
/// each other size its file names.
fn at_each_size(program: poem::star::Program) -> Result<Vec<poem::star::Program>> {
    let Some(default) = program.argument("size").cloned() else {
        return Ok(vec![program]);
    };
    let others = program.sizes().into_iter().map(poem::Arg::Str);
    let others = others.filter(|size| *size != default).map(|size| {
        let args = program.args().clone().with("size", size);
        program.with_args(&args)
    });
    let others = others.collect::<Result<Vec<_>>>()?;
    Ok(std::iter::once(program).chain(others).collect())
}

/// The programs installed that hold every layer of `layers`, and why the one
/// that holds the most of them is not one, where none does. Of several, those
/// that hold them at the sizes of the LoRA `source`, at `path`: SDXL and SD 1.5
/// name some layers alike.
fn holders(
    path: &Path,
    source: &ztensor::Source,
    layers: &BTreeMap<&str, Layer<'_>>,
) -> Result<(Vec<Target>, anyhow::Error)> {
    runtime::catalog::require().map_err(|why| anyhow!("{why}"))?;
    let (mut whole, mut nearest) = (Vec::new(), None::<(usize, anyhow::Error)>);
    for entry in runtime::catalog::lora_entries() {
        let program = runtime::catalog::open_entry(&entry, &poem::Args::new(), None)
            .map_err(|why| anyhow!("{}", why.0))?;
        for program in at_each_size(program)? {
            let Some(target) = Target::of(&program)? else {
                break;
            };
            match target.names.held(layers) {
                (_, None) => whole.push(target),
                (held, Some(missed)) => {
                    if nearest.as_ref().is_none_or(|(most, _)| held > *most) {
                        let why = unheld(&target, source, (held, layers.len()), missed);
                        nearest = Some((held, why));
                    }
                    // (none of its names: no other size of it holds one)
                    if held == 0 {
                        break;
                    }
                }
            }
        }
    }
    let mut why = nearest.map_or_else(
        || anyhow!("it is a LoRA, and no model installed reads any"),
        |(_, why)| why,
    );
    if whole.len() > 1 {
        whole.retain(|target| {
            let read = planes_for(target, layers, path, source);
            read.map_err(|unread| why = unread).is_ok()
        });
    }
    Ok((whole, why))
}

/// The program `spec` names, else the one installed that holds every layer
/// of `layers`.
fn target(
    spec: Option<&SpecTarget>,
    path: &Path,
    source: &ztensor::Source,
    layers: &BTreeMap<&str, Layer<'_>>,
) -> Result<Target> {
    if let Some(spec) = spec {
        let program = (spec.arch.open_with_importer(spec.importer.as_deref()))
            .map_err(|why| anyhow!("--arch {}", why.0))?;
        let target = Target::of(&program)?.ok_or_else(|| {
            let read_for = match &runtime::catalog::lora_entries()[..] {
                [] => String::new(),
                entries => format!(", only for: {}", entries.join(", ")),
            };
            anyhow!(
                "it is a LoRA, and pie reads none for `{}`{read_for}",
                spec.arch.file,
            )
        })?;
        return match target.names.held(layers) {
            (_, None) => Ok(target),
            (held, Some(missed)) => Err(unheld(&target, source, (held, layers.len()), missed)),
        };
    }
    let (mut whole, nearest) = holders(path, source, layers)?;
    if whole.len() > 1 {
        let named: Vec<&str> = whole.iter().map(|t| t.spelling.as_str()).collect();
        bail!(
            "it is a LoRA that {} hold every layer of: name its model with `--arch`",
            named.join(" and ")
        );
    }
    whole.pop().ok_or(nearest)
}

/// The text `source`'s file states under `key` in its header.
fn stated<'a>(source: &'a ztensor::Source, key: &str) -> Option<&'a str> {
    let Value::Map(entries) = source.attributes()? else {
        return None;
    };
    entries
        .iter()
        .find_map(|(name, value)| match (name, value) {
            (Value::Text(name), Value::Text(value)) if name == key => Some(value.as_str()),
            _ => None,
        })
}

/// The model a LoRA's file says it was trained on.
fn made_for(source: &ztensor::Source) -> Option<&str> {
    ["ss_base_model_version", "modelspec.architecture"]
        .into_iter()
        .find_map(|key| stated(source, key))
        .filter(|base| !base.is_empty())
}

/// What PEFT keeps beside a LoRA's factors and not in them: what scales it.
#[derive(Debug, Default, serde::Deserialize)]
struct Peft {
    lora_alpha: Option<f64>,
    #[serde(default)]
    alpha_pattern: BTreeMap<String, f64>,
    #[serde(default)]
    use_rslora: bool,
}

impl Peft {
    /// What scales the LoRA of `layer`, of `rank`.
    fn scale(&self, layer: &str, rank: u64) -> Result<f64> {
        let mut alpha = self.lora_alpha;
        for (pattern, stated) in &self.alpha_pattern {
            let (whole, plain) = match pattern.strip_prefix('^') {
                Some(plain) => (true, plain),
                None => (false, pattern.as_str()),
            };
            if !(plain.chars()).all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.')) {
                bail!(
                    "its configuration states an `alpha` by the pattern `{pattern}`, which pie does not read"
                );
            }
            let within = layer.strip_suffix(plain);
            if within.is_some_and(|at| at.is_empty() || (!whole && at.ends_with('.'))) {
                alpha = Some(*stated);
            }
        }
        let rank = rank as f64;
        Ok(match alpha {
            Some(alpha) if self.use_rslora => alpha / rank.sqrt(),
            Some(alpha) => alpha / rank,
            None => 1.0,
        })
    }
}

/// The configurations a LoRA states its scales in, by what the layers each
/// is of begin with (`unet.`; nothing, for all of them).
struct Stated(Vec<(String, Peft)>);

impl Stated {
    /// PEFT's `adapter_config.json` beside the weights, or the one diffusers
    /// writes in their header, its keys under each component's name.
    fn of(at: &Path, source: &ztensor::Source) -> Result<Stated> {
        let beside = match at.is_dir() {
            true => Some(at),
            false => (at
                .file_name()
                .is_some_and(|name| name == "adapter_model.safetensors"))
            .then(|| at.parent())
            .flatten(),
        };
        let file = beside.map(|dir| dir.join("adapter_config.json"));
        if let Some(file) = file.filter(|file| file.is_file()) {
            let text = std::fs::read_to_string(&file)
                .with_context(|| format!("cannot read {}", file.display()))?;
            let peft = serde_json::from_str(&text)
                .with_context(|| format!("cannot read {}", file.display()))?;
            return Ok(Stated(vec![(String::new(), peft)]));
        }
        let Some(text) = stated(source, "lora_adapter_metadata") else {
            return Ok(Stated(Vec::new()));
        };
        let unread = "cannot read the configuration in its header";
        let flat: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(text).context(unread)?;
        let mut parts: BTreeMap<String, serde_json::Map<String, serde_json::Value>> =
            BTreeMap::new();
        for (key, value) in flat {
            let (part, field) = match key.split_once('.') {
                Some((part, field)) => (format!("{part}."), field.to_string()),
                None => (String::new(), key),
            };
            parts.entry(part).or_default().insert(field, value);
        }
        let parts = parts.into_iter().map(|(part, fields)| {
            let peft = serde_json::from_value(serde_json::Value::Object(fields));
            Ok((part, peft.context(unread)?))
        });
        Ok(Stated(parts.collect::<Result<_>>()?))
    }

    fn scale(&self, layer: &str, rank: u64) -> Result<f64> {
        let layer = layer.strip_prefix("base_model.model.").unwrap_or(layer);
        let found = (self.0.iter())
            .filter_map(|(part, peft)| Some((layer.strip_prefix(part.as_str())?, peft)))
            .min_by_key(|(within, _)| within.len());
        found.map_or(Ok(1.0), |(within, peft)| peft.scale(within, rank))
    }
}

/// The float `tensor` stores its values as, of those a merge reads.
fn float_of(tensor: &ztensor::read::Tensor<'_>) -> Result<Leaf> {
    match tensor.term() {
        Some(Term::Leaf(leaf @ (Leaf::F32 | Leaf::F16 | Leaf::BF16))) => Ok(*leaf),
        stored => bail!(
            "it stores `{}` as {stored:?}; pie reads a LoRA's factors at f32, f16 or bf16",
            tensor.name()
        ),
    }
}

fn values(leaf: Leaf, bytes: &[u8]) -> Vec<f32> {
    let halves = || (bytes.as_chunks::<2>().0.iter()).copied();
    match leaf {
        Leaf::F16 => halves().map(|at| f16::from_le_bytes(at).to_f32()).collect(),
        Leaf::BF16 => halves()
            .map(|at| bf16::from_le_bytes(at).to_f32())
            .collect(),
        _ => (bytes.as_chunks::<4>().0.iter())
            .map(|&at| f32::from_le_bytes(at))
            .collect(),
    }
}

/// `values` at `leaf`, where every one of them is a number it holds.
fn exactly(leaf: Leaf, values: &[f32]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &value in values {
        let (bytes, held) = match leaf {
            Leaf::F16 => (
                f16::from_f32(value).to_le_bytes(),
                f16::from_f32(value).to_f32(),
            ),
            Leaf::BF16 => (
                bf16::from_f32(value).to_le_bytes(),
                bf16::from_f32(value).to_f32(),
            ),
            _ => return None,
        };
        if held != value {
            return None;
        }
        out.extend(bytes);
    }
    Some(out)
}

/// The number the tensor `name` of one value holds.
fn alpha_of(source: &ztensor::Source, name: &str) -> Result<f64> {
    let tensor = source.tensor(name)?;
    let bytes = tensor.bytes()?;
    let one = match tensor.term() {
        Some(Term::Leaf(Leaf::F64)) => (bytes.as_ref().try_into()).ok().map(f64::from_le_bytes),
        #[allow(clippy::cast_precision_loss, reason = "a rank, or near one")]
        Some(Term::Leaf(Leaf::I(64))) => {
            (bytes.as_ref().try_into().ok()).map(|at| i64::from_le_bytes(at) as f64)
        }
        _ => match values(float_of(&tensor)?, &bytes)[..] {
            [one] => Some(f64::from(one)),
            _ => None,
        },
    };
    one.filter(|alpha| alpha.is_finite())
        .ok_or_else(|| anyhow!("its `{name}` is no one number"))
}

/// A plane of the artifact.
struct Landed<'a> {
    name: String,
    shape: [u64; 2],
    leaf: Leaf,
    bytes: Cow<'a, [u8]>,
}

/// The planes `layer`'s LoRA lands as, on the weights that are its `parts`.
fn landed<'a>(
    source: &'a ztensor::Source,
    stated: &Stated,
    name: &str,
    layer: &Layer<'_>,
    parts: &[Part],
) -> Result<Vec<Landed<'a>>> {
    let (Some(down), Some(up)) = (layer.down, layer.up) else {
        bail!("it holds one factor of `{name}`'s two, or its `alpha` alone");
    };
    let (down, up) = (source.tensor(down)?, source.tensor(up)?);
    // A convolution's: the kernel in one factor's trailing axes, `1x1` in
    // the other's, each a matrix as its weight is one.
    let sides = |tensor: &ztensor::read::Tensor<'_>| match tensor.shape() {
        [rows, across @ ..] if !across.is_empty() => Some([*rows, across.iter().product()]),
        _ => None,
    };
    let (Some([rank, columns]), Some([rows, across])) = (sides(&down), sides(&up)) else {
        bail!("its `{name}` is no pair of matrices");
    };
    let Some(whole) = sides_of(parts) else {
        bail!("its `{name}` is no weight of the model");
    };
    if rank == 0 || across != rank || [rows, columns] != whole {
        let made_for = made_for(source).map_or_else(
            || "it was made for another model".to_string(),
            |base| format!("its file says it was made for `{base}`"),
        );
        bail!(
            "its `{name}` is {:?} x {:?}, and `{}` is {:?}: {made_for}",
            up.shape(),
            down.shape(),
            parts[0].weight.name,
            whole
        );
    }
    let scale = match layer.alpha {
        Some(alpha) => alpha_of(source, alpha)? / rank as f64,
        None => stated.scale(name, rank)?,
    };
    let (a, b) = (float_of(&down)?, float_of(&up)?);
    let (down, up) = (down.bytes()?, up.bytes()?);
    let mut scaled = values(b, &up);
    if !(values(a, &down).iter().chain(&scaled)).all(|value| value.is_finite()) {
        bail!("its `{name}` holds values that are no numbers: the file is damaged");
    }
    let (b, up) = if scale == 1.0 {
        (b, up)
    } else {
        for value in &mut scaled {
            #[allow(clippy::cast_possible_truncation, reason = "rounded once, to f32")]
            let by = (f64::from(*value) * scale) as f32;
            *value = by;
        }
        // Kept as small as it came where that loses nothing, as it does for
        // most: an `alpha` is often half its rank, or a quarter.
        match exactly(b, &scaled) {
            Some(bytes) => (b, Cow::Owned(bytes)),
            None => {
                let wide = scaled.iter().flat_map(|value| value.to_le_bytes());
                (Leaf::F32, Cow::Owned(wide.collect()))
            }
        }
    };
    let bytes_of = |leaf| if leaf == Leaf::F32 { 4 } else { 2 };
    let mut planes = Vec::with_capacity(2 * parts.len());
    for part in parts {
        // A part's rows are the second factor's, its columns the first's.
        let down = columns_of(&down, columns, part.columns, bytes_of(a))?;
        let pitch = rank * bytes_of(b);
        let run = |&(from, to): &Run| -> Result<_> {
            Ok(usize::try_from(from * pitch)?..usize::try_from(to * pitch)?)
        };
        let up = match (&up, &part.rows[..]) {
            (Cow::Borrowed(all), [rows]) => Cow::Borrowed(&all[run(rows)?]),
            (all, runs) => {
                let mut rows = Vec::new();
                for at in runs {
                    rows.extend_from_slice(&all[run(at)?]);
                }
                Cow::Owned(rows)
            }
        };
        let [at_a, at_b] = PLANES.map(|plane| format!("{}{plane}", part.weight.name));
        let [rows, columns] = part.sides();
        planes.push(Landed {
            name: at_a,
            shape: [rank, columns],
            leaf: a,
            bytes: down,
        });
        planes.push(Landed {
            name: at_b,
            shape: [rows, rank],
            leaf: b,
            bytes: up,
        });
    }
    Ok(planes)
}

/// The columns `from..to` of the rows `all` holds, each of `columns`.
fn columns_of<'a>(
    all: &Cow<'a, [u8]>,
    columns: u64,
    (from, to): (u64, u64),
    element: u64,
) -> Result<Cow<'a, [u8]>> {
    if (from, to) == (0, columns) {
        return Ok(all.clone());
    }
    let pitch: usize = (columns * element).try_into()?;
    let run = usize::try_from(from * element)?..usize::try_from(to * element)?;
    let rows = all.chunks_exact(pitch);
    Ok(rows.flat_map(|row| &row[run.clone()]).copied().collect())
}

/// The planes `target` reads of the LoRA `opened`, at `path`: its `layers`,
/// each of which the target holds.
fn planes_for<'a>(
    target: &Target,
    layers: &BTreeMap<&'a str, Layer<'a>>,
    path: &Path,
    opened: &'a ztensor::Source,
) -> Result<Vec<Landed<'a>>> {
    let stated = Stated::of(path, opened)?;
    let mut planes = Vec::with_capacity(2 * layers.len());
    let mut landed_by: BTreeMap<&str, &str> = BTreeMap::new();
    for (name, layer) in layers {
        let parts = &target.names.0[&spelled(name)];
        for Part { weight, .. } in parts {
            if let Some(other) = landed_by.insert(&weight.name, name) {
                bail!(
                    "its `{other}` and `{name}` are one layer, `{}`",
                    weight.name
                );
            }
        }
        planes.extend(landed(opened, &stated, name, layer, parts)?);
    }
    Ok(planes)
}

/// What the LoRA `opened`, at `path`, is, read as an import reads it.
pub fn told(path: &Path, opened: &ztensor::Source) -> Told {
    let read = || -> Result<Vec<Target>> {
        let layers = layers(opened)?;
        let (holders, nearest) = holders(path, opened, &layers)?;
        if holders.is_empty() {
            return Err(nearest);
        }
        // (several were read to tell them from others)
        if let [only] = &holders[..] {
            planes_for(only, &layers, path, opened)?;
        }
        Ok(holders)
    };
    let fits = read();
    let model = match fits.as_deref() {
        Ok([only]) => Some(only.spelling.clone()),
        _ => None,
    };
    let kind = opened.names().find_map(other_kind);
    let ranks = opened.tensors().filter_map(|tensor| {
        let (_, plane) = plane_of(tensor.name())?;
        (plane == Plane::Down).then(|| tensor.shape().first().copied())?
    });
    Told {
        kind: kind.map_or("LoRA", |(kind, _)| kind),
        rank: ranks.max(),
        made_for: made_for(opened).map(str::to_string),
        model,
        fits: fits.map(|fits| fits.into_iter().map(|holder| holder.entry).collect()),
    }
}

/// What a LoRA's file is.
pub struct Told {
    /// `LoRA`, or the name of the other kind it is.
    pub kind: &'static str,
    /// The largest rank its layers have.
    pub rank: Option<u64>,
    /// The model its file says it was trained on.
    pub made_for: Option<String>,
    /// The one model that holds every layer of it, at its size
    /// (`flux2(size=klein_9b)`).
    pub model: Option<String>,
    /// The entries that hold every layer of it (`sdxl.poem`), or why an import
    /// takes it for none.
    pub fits: Result<Vec<String>>,
}

/// Imports the LoRA `opened`, of `source`, as `args` ask.
pub fn import(
    args: &ImportOptions,
    spec: Option<&SpecTarget>,
    source: &Source,
    opened: &ztensor::Source,
) -> Result<Outcome> {
    let at = crate::ui::short_path(&source.path);
    for (asked, option) in [
        (args.aux.is_some(), "--aux"),
        (!args.vaes.is_empty(), "--vae"),
        (args.precision.is_some(), "--precision"),
        (args.consume_source, "--consume-source"),
        (args.delete_source, "--delete-source"),
    ] {
        if asked {
            bail!("{at}: it is a LoRA, and an import of one takes no `{option}`");
        }
    }
    let started = std::time::Instant::now();
    let read = || -> Result<(String, usize, Vec<Landed<'_>>)> {
        let layers = layers(opened)?;
        let target = target(spec, &source.path, opened, &layers)?;
        let planes = planes_for(&target, &layers, &source.path, opened)?;
        Ok((target.spelling, layers.len(), planes))
    };
    let (arch, count, mut planes) = read().with_context(|| at.clone())?;
    planes.sort_by(|a, b| a.name.cmp(&b.name));

    let out = match &args.out {
        Some(out) => artifact_path(out, &source.name),
        None => crate::import::default_out_path(&source.name),
    };
    let to = crate::ui::short_path(&out);
    // An earlier import of a LoRA is replaced; a model, or a file of another
    // kind, is not taken for one.
    if out.exists() && !args.force {
        let ours = is_artifact(&out)
            && read_attributes(&out).is_ok_and(|held| held.contains_key(LORA_KEY));
        if !ours {
            bail!(
                "{to} is there already and is no LoRA: name another file with `--out`, or replace it with `--force`"
            );
        }
    }
    let bytes: u64 = planes.iter().map(|plane| plane.bytes.len() as u64).sum();
    let what = format!("{} — a LoRA of `{arch}`, {count} layers", source.name);
    if args.dry_run {
        return Ok(Outcome::noop(format!(
            "dry run: would import {what}, {}, to {to}",
            crate::ui::bytes(bytes)
        )));
    }
    let provenance = BTreeMap::from([
        (VERSION_KEY.to_string(), pie_version().to_string()),
        (SOURCE_KEY.to_string(), source.origin.clone()),
        (LORA_KEY.to_string(), arch.clone()),
    ]);
    let objects: Vec<Object<'_>> = (planes.iter())
        .map(|plane| Object::leaf(&plane.name, plane.shape.to_vec(), plane.leaf, &plane.bytes))
        .collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::resolve_source;

    /// A tensor of a LoRA's file, every value of it one number.
    type Tensor<'a> = (&'a str, Leaf, &'a [u64], f32);

    /// What a file's header states, its tensors, and what its refusal says.
    type Case<'a> = (&'a [(&'a str, &'a str)], &'a [Tensor<'a>], &'a [&'a str]);

    /// A safetensors file at `path` of `tensors`, its header stating `says`.
    fn release(path: &Path, says: &[(&str, &str)], tensors: &[Tensor<'_>]) {
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        let says: BTreeMap<_, _> = says.iter().copied().collect();
        header.insert("__metadata__".to_string(), serde_json::json!(says));
        for (name, leaf, shape, value) in tensors {
            let at = data.len();
            for _ in 0..shape.iter().product() {
                match leaf {
                    Leaf::BF16 => data.extend(bf16::from_f32(*value).to_le_bytes()),
                    Leaf::F16 => data.extend(f16::from_f32(*value).to_le_bytes()),
                    _ => data.extend(value.to_le_bytes()),
                }
            }
            let dtype = format!("{leaf:?}");
            let entry = serde_json::json!({
                "dtype": dtype, "shape": shape, "data_offsets": [at, data.len()],
            });
            header.insert((*name).to_string(), entry);
        }
        let header = serde_json::to_string(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        std::fs::write(path, bytes).unwrap();
    }

    /// Imports the LoRA at `from` to `out` for `arch`, as `ztensor import`
    /// does.
    fn imported(from: &Path, arch: &str, out: &Path) -> Result<Outcome> {
        let file = format!("{}/../../models/{arch}", env!("CARGO_MANIFEST_DIR"));
        let args = ImportOptions {
            source: from.display().to_string(),
            out: Some(out.to_path_buf()),
            spec: Some(SpecTarget {
                arch: runtime::arch::Arch::new(&file, poem::Args::new()),
                importer: None,
            }),
            ..ImportOptions::default()
        };
        crate::import::run(args, &mut crate::import::NoopObserver)
    }

    /// The planes of the artifact at `path`: each one's shape, float and the
    /// one value it holds throughout.
    fn planes(path: &Path) -> BTreeMap<String, (Vec<u64>, Leaf, f32)> {
        let source = ztensor::Source::open(path).unwrap();
        (source.tensors())
            .map(|tensor| {
                let leaf = float_of(&tensor).unwrap();
                let held = values(leaf, &tensor.bytes().unwrap());
                assert!(held.iter().all(|value| *value == held[0]));
                let plane = (tensor.shape().to_vec(), leaf, held[0]);
                (tensor.name().to_string(), plane)
            })
            .collect()
    }

    /// Each tool's file lands as the planes a merge reads: a linear's and a
    /// convolution's, of the U-Net and of an encoder, `alpha` over the rank
    /// in `lora_b`, at the file's own float where that holds it.
    #[test]
    fn a_lora_lands_as_its_factors_by_whichever_tool_it_is_written() {
        let dir = tempfile::tempdir().unwrap();
        let (from, out) = (dir.path().join("a.safetensors"), dir.path().join("a.zt"));
        let q = "lora_unet_middle_block_1_transformer_blocks_0_attn1_to_q";
        let conv = "lora_unet_input_blocks_3_0_op";
        let te = "lora_te2_text_model_encoder_layers_31_mlp_fc1";
        let named = |stem: &str, ending: &str| format!("{stem}{ending}");
        let kohya = [
            (
                named(q, ".lora_down.weight"),
                Leaf::BF16,
                vec![4, 1280],
                3.0,
            ),
            (named(q, ".lora_up.weight"), Leaf::BF16, vec![1280, 4], 5.0),
            (named(q, ".alpha"), Leaf::BF16, vec![], 2.0),
            (
                named(conv, ".lora_down.weight"),
                Leaf::F16,
                vec![2, 320, 3, 3],
                1.0,
            ),
            (
                named(conv, ".lora_up.weight"),
                Leaf::F16,
                vec![320, 2, 1, 1],
                1.0,
            ),
            // (a sixth is no f16)
            (named(conv, ".alpha"), Leaf::F32, vec![], 1.0 / 3.0),
            (
                named(te, ".lora_down.weight"),
                Leaf::F32,
                vec![1, 1280],
                1.0,
            ),
            (named(te, ".lora_up.weight"), Leaf::F32, vec![5120, 1], 2.0),
        ];
        let tensors: Vec<Tensor<'_>> = (kohya.iter())
            .map(|(name, leaf, shape, value)| (name.as_str(), *leaf, &shape[..], *value))
            .collect();
        release(&from, &[], &tensors);
        imported(&from, "sdxl.poem", &out).unwrap();
        let sixth = (f64::from(1.0f32 / 3.0) / 2.0) as f32;
        let want = [
            (
                "te2.layers.31.fc1.w.lora_a",
                (vec![1, 1280], Leaf::F32, 1.0),
            ),
            (
                "te2.layers.31.fc1.w.lora_b",
                (vec![5120, 1], Leaf::F32, 2.0),
            ),
            ("unet.down_conv.0.w.lora_a", (vec![2, 2880], Leaf::F16, 1.0)),
            (
                "unet.down_conv.0.w.lora_b",
                (vec![320, 2], Leaf::F32, sixth),
            ),
            (
                "unet.mid_attn.blocks.0.attn1_q.lora_a",
                (vec![4, 1280], Leaf::BF16, 3.0),
            ),
            (
                "unet.mid_attn.blocks.0.attn1_q.lora_b",
                (vec![1280, 4], Leaf::BF16, 2.5),
            ),
        ];
        assert_eq!(
            planes(&out),
            want.map(|(name, plane)| (name.to_string(), plane)).into()
        );
        let says = read_attributes(&out).unwrap();
        assert_eq!(says.get(LORA_KEY).map(String::as_str), Some("sdxl"));

        // diffusers', its `alpha` in a configuration the header holds; and
        // the names it wrote before it used PEFT, which state none.
        let config = r#"{"unet.r": 4, "unet.lora_alpha": 2, "unet.alpha_pattern":
            {"mid_block.attentions.0.proj_in": 8}, "text_encoder.lora_alpha": 1}"#;
        let block = "unet.mid_block.attentions.0";
        let leg = named(block, ".transformer_blocks.0.attn1.to_out.0");
        let te = "text_encoder.text_model.encoder.layers.3.self_attn.to_out";
        let old = named(block, ".transformer_blocks.0.attn2.processor.to_out");
        let proj = named(block, ".proj_in");
        let tensors = [
            (
                &*named(&leg, ".lora_A.weight"),
                Leaf::F32,
                &[4, 1280][..],
                1.0,
            ),
            (&*named(&leg, ".lora_B.weight"), Leaf::F32, &[1280, 4], 1.0),
            (&*named(&proj, ".lora_A.weight"), Leaf::F32, &[4, 1280], 1.0),
            (&*named(&proj, ".lora_B.weight"), Leaf::F32, &[1280, 4], 1.0),
        ];
        release(&from, &[("lora_adapter_metadata", config)], &tensors);
        imported(&from, "sdxl.poem", &out).unwrap();
        let held = planes(&out);
        assert_eq!(held["unet.mid_attn.blocks.0.attn1_out.w.lora_b"].2, 0.5);
        assert_eq!(held["unet.mid_attn.proj_in.w.lora_b"].2, 2.0);
        let tensors = [
            (
                &*named(&old, "_lora.down.weight"),
                Leaf::F32,
                &[4, 1280][..],
                1.0,
            ),
            (&*named(&old, "_lora.up.weight"), Leaf::F32, &[1280, 4], 1.0),
            (&*named(te, "_lora.down.weight"), Leaf::F32, &[4, 768], 1.0),
            (&*named(te, "_lora.up.weight"), Leaf::F32, &[768, 4], 1.0),
        ];
        release(&from, &[], &tensors);
        imported(&from, "sdxl.poem", &out).unwrap();
        let held = planes(&out);
        assert_eq!(held["unet.mid_attn.blocks.0.attn2_out.w.lora_b"].2, 1.0);
        assert_eq!(held["te1.layers.3.o.w.lora_b"].2, 1.0);

        // PEFT's own folder.
        let peft = dir.path().join("peft");
        std::fs::create_dir(&peft).unwrap();
        let leg = "base_model.model.mid_block.attentions.0.transformer_blocks.0.attn2.to_k";
        let tensors = [
            (
                &*named(leg, ".lora_A.weight"),
                Leaf::F32,
                &[4, 2048][..],
                1.0,
            ),
            (&*named(leg, ".lora_B.weight"), Leaf::F32, &[1280, 4], 1.0),
        ];
        release(&peft.join("adapter_model.safetensors"), &[], &tensors);
        let config = r#"{"peft_type": "LORA", "r": 4, "lora_alpha": 6, "use_rslora": true}"#;
        std::fs::write(peft.join("adapter_config.json"), config).unwrap();
        imported(&peft, "sdxl.poem", &out).unwrap();
        assert_eq!(planes(&out)["unet.mid_attn.blocks.0.attn2_k.lora_b"].2, 3.0);
    }

    /// A layer the model holds as a weight a column lands on each: its column
    /// of the first factor, the whole of the second.
    #[test]
    fn a_layer_of_several_weights_lands_on_each() {
        let dir = tempfile::tempdir().unwrap();
        let (from, out) = (dir.path().join("a.safetensors"), dir.path().join("a.zt"));
        let stem = "transformer.text_fusion.projector";
        let [down, up, alpha] =
            [".lora_A.weight", ".lora_B.weight", ".alpha"].map(|end| format!("{stem}{end}"));
        let tensors: [Tensor<'_>; 3] = [
            (&down, Leaf::BF16, &[2, 12], 3.0),
            (&up, Leaf::BF16, &[1, 2], 5.0),
            (&alpha, Leaf::F32, &[], 1.0),
        ];
        release(&from, &[], &tensors);
        imported(&from, "krea2.poem", &out).unwrap();
        let held = planes(&out);
        assert_eq!(held.len(), 24);
        for tap in 0..12 {
            let of = |plane: &str| held[&format!("dit.txtfusion.proj_w.{tap}{plane}")].clone();
            assert_eq!(of(".lora_a"), (vec![2, 1], Leaf::BF16, 3.0));
            assert_eq!(of(".lora_b"), (vec![1, 2], Leaf::BF16, 2.5));
        }
        let short: [Tensor<'_>; 2] = [
            (&down, Leaf::BF16, &[2, 11], 3.0),
            (&up, Leaf::BF16, &[1, 2], 5.0),
        ];
        release(&from, &[], &short);
        let why = format!("{:#}", imported(&from, "krea2.poem", &out).unwrap_err());
        assert!(why.contains("[1, 12]"), "{why}");
    }

    /// A layer whose rows the model holds in another order lands with them so,
    /// and one made for another size of an entry is taken for that size.
    #[test]
    fn a_layer_of_other_rows_lands_in_the_models_order() {
        let dir = tempfile::tempdir().unwrap();
        let (from, out) = (dir.path().join("a.safetensors"), dir.path().join("a.zt"));
        let stem = "diffusion_model.final_layer.adaLN_modulation.1";
        for (size, dim) in [("klein_4b", 3072u64), ("klein_9b", 4096)] {
            // The file's first `dim` rows are 1, and the rest 2.
            let mut header = serde_json::Map::new();
            let mut data: Vec<u8> = Vec::new();
            for (ending, shape, value) in [
                ("lora_A", [1, dim], None),
                ("lora_B", [2 * dim, 1], Some(dim)),
            ] {
                let at = data.len();
                for row in 0..shape[0] * shape[1] {
                    let later = value.is_some_and(|dim| row >= dim);
                    data.extend(if later { 2.0f32 } else { 1.0 }.to_le_bytes());
                }
                let entry = serde_json::json!({
                    "dtype": "F32", "shape": shape, "data_offsets": [at, data.len()],
                });
                header.insert(format!("{stem}.{ending}.weight"), entry);
            }
            let header = serde_json::to_string(&header).unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header.as_bytes());
            bytes.extend(data);
            std::fs::write(&from, bytes).unwrap();
            let models = format!("{}/../../models/flux2.poem", env!("CARGO_MANIFEST_DIR"));
            let args = poem::Args::new().with("size", poem::Arg::Str(size.to_string()));
            let args = ImportOptions {
                source: from.display().to_string(),
                out: Some(out.clone()),
                force: true,
                spec: Some(SpecTarget {
                    arch: runtime::arch::Arch::new(&models, args),
                    importer: None,
                }),
                ..ImportOptions::default()
            };
            crate::import::run(args, &mut crate::import::NoopObserver).unwrap();
            let source = ztensor::Source::open(&out).unwrap();
            let up = (source.tensors()).find(|t| t.name() == "dit.norm_out.lora_b");
            let up = values(Leaf::F32, &up.unwrap().bytes().unwrap());
            let (first, last) = up.split_at(usize::try_from(dim).unwrap());
            assert!(first.iter().all(|v| *v == 2.0) && last.iter().all(|v| *v == 1.0));
        }
    }

    /// The parts of a layer an importer states are read as they are written,
    /// each with its own rows or columns, and are to be it whole and once.
    #[test]
    fn a_layers_parts_are_it_whole_and_once() {
        let part = |name: &str, shape: &[u64]| {
            let (layer, cut) = stated_part(name).unwrap().unwrap();
            assert_eq!(layer, "x");
            Part::of(
                poem::Weight::sym("w", shape.to_vec(), poem::Dtype::Bf16),
                cut,
            )
            .unwrap()
        };
        let halves = || {
            vec![
                part("x.weight[0:4]", &[4, 6]),
                part("x.weight[4:8]", &[4, 6]),
            ]
        };
        assert_eq!(sides_of(&halves()), Some([8, 6]));
        let beside = [
            part("x.weight[:, 0:2]", &[3, 2]),
            part("x.weight[:, 2]", &[3]),
        ];
        assert_eq!(sides_of(&beside), Some([3, 3]));
        assert_eq!(sides_of(&[part("x.weight", &[8, 6])]), Some([8, 6]));
        // (all of its rows, the later ones first)
        let turned = [part("x.weight[4:8+0:4]", &[8, 6])];
        assert_eq!(sides_of(&turned), Some([8, 6]));
        for wrong in [
            vec![part("x.weight[4:8]", &[4, 6])],
            vec![
                part("x.weight[0:4]", &[4, 6]),
                part("x.weight[2:6]", &[4, 6]),
            ],
            vec![part("x.weight[0:4]", &[5, 6])],
            vec![part("x.weight[0:4+2:6]", &[8, 6])],
            vec![part("x.weight", &[8, 6]), part("x.weight[0:4]", &[4, 6])],
            vec![],
        ] {
            assert_eq!(sides_of(&wrong), None, "{wrong:?}");
        }
        for wrong in [
            "x.weight[4:4]",
            "x.weight[a]",
            "x.weight[0:4+]",
            "x.weight[:, 1:]",
            "x.weight[1, 2]",
        ] {
            assert!(stated_part(wrong).is_err(), "{wrong}");
        }
        assert!(stated_part("x.bias").unwrap().is_none());

        // Rows are cut off the second factor, columns off the first.
        let all = Cow::Owned((0u8..12).collect::<Vec<_>>());
        let cut = columns_of(&all, 3, (1, 3), 2).unwrap();
        assert_eq!(cut.as_ref(), [2, 3, 4, 5, 8, 9, 10, 11]);
    }

    /// What is no plain LoRA of the model is refused by what it is, before
    /// anything is written; and a file of another kind is not written over.
    #[test]
    fn what_a_merge_would_get_wrong_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let (from, out) = (dir.path().join("a.safetensors"), dir.path().join("a.zt"));
        let q = |ending: &str| {
            format!("lora_unet_middle_block_1_transformer_blocks_0_attn1_to_q{ending}")
        };
        let (down, up) = (q(".lora_down.weight"), q(".lora_up.weight"));
        let a: Tensor<'_> = (&down, Leaf::F32, &[4, 1280], 1.0);
        let b: Tensor<'_> = (&up, Leaf::F32, &[1280, 4], 1.0);
        let (dora, loha, lokr) = (q(".dora_scale"), q(".hada_w1_a"), q(".lokr_w1"));
        let (mid, bias) = (q(".lora_mid.weight"), q(".diff_b"));
        let flux = "lora_unet_double_blocks_0_img_attn_proj";
        let flux = [".lora_down.weight", ".lora_up.weight"].map(|end| format!("{flux}{end}"));
        let base = [("ss_base_model_version", "flux1")];
        let nan = f32::NAN;
        let one: &[u64] = &[1, 1280];
        let cases: &[Case<'_>] = &[
            (&[], &[a, b, (&dora, Leaf::F32, one, 1.0)], &["DoRA"]),
            (&[], &[(&loha, Leaf::F32, one, 1.0)], &["LoHa"]),
            (&[], &[(&lokr, Leaf::F32, one, 1.0)], &["LoKr"]),
            (&[], &[a, b, (&mid, Leaf::F32, one, 1.0)], &["Tucker"]),
            (
                &[],
                &[a, b, (&bias, Leaf::F32, one, 1.0)],
                &["diff_b", "no factor"],
            ),
            (&[], &[a], &["one factor"]),
            (
                &[],
                &[a, (&up, Leaf::F32, &[1280, 8], 1.0)],
                &["another model"],
            ),
            (
                &[("ss_base_model_version", "sd_v1")],
                &[(&down, Leaf::F32, &[4, 320], 1.0), b],
                &["[4, 320]", "[1280, 1280]", "made for `sd_v1`"],
            ),
            (
                &base,
                &[
                    a,
                    b,
                    (&flux[0], Leaf::F32, &[4, 3072], 1.0),
                    (&flux[1], Leaf::F32, &[3072, 4], 1.0),
                ],
                &[
                    "holds 1 of the 2 layers",
                    "double_blocks_0",
                    "made for `flux1`",
                ],
            ),
            (&[], &[a, (&up, Leaf::F32, &[1280, 4], nan)], &["damaged"]),
        ];
        for (says, tensors, wanted) in cases {
            release(&from, says, tensors);
            let why = imported(&from, "sdxl.poem", &out).expect_err(wanted[0]);
            let why = format!("{why:#}");
            for want in *wanted {
                assert!(why.contains(want), "{want:?} is not said: {why}");
            }
            assert!(!out.exists(), "{why}");
        }
        release(&from, &[], &[a, b]);
        let why = format!("{:#}", imported(&from, "flux.poem", &out).unwrap_err());
        assert!(why.contains("reads none for"), "{why}");

        std::fs::write(&out, "a model").unwrap();
        let why = format!("{:#}", imported(&from, "sdxl.poem", &out).unwrap_err());
        assert!(why.contains("is no LoRA"), "{why}");
        assert_eq!(std::fs::read(&out).unwrap(), b"a model");
        std::fs::remove_file(&out).unwrap();
        imported(&from, "sdxl.poem", &out).unwrap();
        imported(&from, "sdxl.poem", &out).expect("an earlier import is replaced");
    }

    /// A release that ships an adapter beside the weights it adds to is a
    /// model's.
    #[test]
    fn a_release_with_adapters_of_its_own_is_no_lora() {
        let dir = tempfile::tempdir().unwrap();
        let from = dir.path().join("a.safetensors");
        let is = |names: &[&str]| {
            let tensors: Vec<Tensor<'_>> = (names.iter())
                .map(|name| (*name, Leaf::F32, &[1, 1][..], 1.0))
                .collect();
            release(&from, &[], &tensors);
            let source = resolve_source(&from.display().to_string()).unwrap();
            is_lora(&checkpoint::file::read::parse_metadata(&source.path).unwrap())
        };
        let (a, b) = ("x.q.lora_A.weight", "x.q.lora_B.weight");
        assert!(is(&[a, b]));
        assert!(is(&["x.lokr_w1", "x.lokr_w2", "x.alpha"]));
        assert!(!is(&[a, b, "x.q.weight"]));
        assert!(!is(&[a, b, "x.q.base_layer.weight"]));
        assert!(!is(&["x.q.weight", "x.alpha"]));
    }
}

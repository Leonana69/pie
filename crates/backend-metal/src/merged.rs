//! LoRAs merged into the weights ([`engine::lora`]): each weight one touches
//! is computed whole, the checkpoint's own plus what every LoRA adds, into a
//! buffer of its own, and the weight's handle points there. The serving
//! file's pages are never written, and those of a weight that differs are let
//! go of ([`crate::windowed`]), so the model takes about what it took: the
//! next merge reads the checkpoint's own back from the file, and so does
//! taking the LoRAs off. (A weight the load derived, a convolution's, is the
//! one kept beside its buffer: no plane of the file is it.)
//!
//! A weight held as 8-bit codes under scales and zero points is coded again
//! with the sum, in the planes' own place and size. Codes of fewer bits are
//! refused: what a LoRA adds is far under their step.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use checkpoint::contract::{Expr, ModelContract};
use checkpoint::file::serve::{Artifact, is_artifact};
use checkpoint::file::zt;
use checkpoint::types::{Axis, DType, Encoding};
use engine::lora::{Merge, Merged, PLANES};
use poem_ir::{BIASES, Def, Dtype, Gather, Operation, ParamLayout, SCALES, Trace, gate_up_row};

use crate::device::alloc::FileWriter;
use crate::device::{Binding, Buffer, Context, Handles, Pipelines};
use crate::encode::Sink;
use crate::error::{Fault, Result};
use crate::kernels_metal::encode::{Arg, Encode, Fire, Grid};
use crate::kernels_metal::{Bank, Tensor};
use crate::mapping::Mapping;
use crate::run::WeightRow;
use crate::weights::Weights;
use crate::windowed::{Recut, Span, Windows};

/// The bytes of factors one command buffer reads, at most: all a merge takes
/// beside the weights it computes.
const STAGED: u64 = 256 << 20;

const FILE: &str = "linear/lora_merge.metal";

/// Where the checkpoint's own of a weight lies: in the serving file, or in
/// memory the load wrote it to.
#[derive(Debug, Clone)]
enum Own {
    Filed(Span),
    Held(Binding),
}

/// A plane of a weight that differs from the checkpoint's: its handle, where
/// the checkpoint's own lies, and the buffer it is read from now.
#[derive(Debug)]
struct Overlaid {
    handle: u32,
    own: Own,
    buffer: Buffer,
}

/// The planes a weight a LoRA adds to is read by.
#[derive(Debug, Clone, Copy)]
enum Planes {
    Plain(Tensor),
    Coded {
        codes: Tensor,
        scales: Tensor,
        biases: Tensor,
    },
}

/// The columns one scale and one zero point of a coded weight are of.
const GROUP: u32 = 64;
// (what a program told by `merges_into` that a LoRA is taken relies on)
const _: () = assert!(matches!(engine::lora::CODED, Dtype::U8g64));

impl Planes {
    /// `bank`'s, where its codes are 8 bits wide in groups of [`GROUP`].
    fn of(bank: &Bank) -> Option<Planes> {
        let (codes, scales, biases) = (bank.codes, bank.scales, bank.biases?);
        let coded = (bank.bits, bank.group, bank.ld) == (8, GROUP, codes.width)
            && codes.width.is_multiple_of(GROUP)
            && [scales, biases]
                .iter()
                .all(|plane| plane.dtype == Dtype::Bf16)
            && bank.gains.is_none()
            && bank.mpp_codes.is_none();
        coded.then_some(Planes::Coded {
            codes,
            scales,
            biases,
        })
    }

    /// The one its rows and columns are read off.
    fn whole(&self) -> Tensor {
        match *self {
            Planes::Plain(plane) | Planes::Coded { codes: plane, .. } => plane,
        }
    }

    /// Each plane and the bytes it takes.
    fn each(&self) -> Vec<(Tensor, u64)> {
        let whole = self.whole();
        let elements = u64::from(whole.rows) * u64::from(whole.width);
        match *self {
            Planes::Plain(plane) => {
                let element = arm(plane.dtype).map_or(0, |(bytes, _)| bytes);
                vec![(plane, elements * element)]
            }
            Planes::Coded {
                codes,
                scales,
                biases,
            } => {
                let factors = elements / u64::from(GROUP) * 2;
                vec![(codes, elements), (scales, factors), (biases, factors)]
            }
        }
    }
}

/// The LoRAs the weights hold, and the weights that differ for them.
#[derive(Debug, Default)]
pub struct Overlay {
    holds: Vec<Held>,
    weights: BTreeMap<usize, Vec<Overlaid>>,
    /// The artifacts read before, which were checked against their digests.
    checked: BTreeSet<Stamp>,
    /// The weights the load reads joined in one another, by the names the
    /// model declares them under: the names a LoRA is written for.
    legs: BTreeMap<String, Leg>,
}

/// The rows of parameter `param` that a weight joined in it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Leg {
    param: usize,
    first: usize,
    rows: usize,
}

/// A file as it was when read: one written over since is another.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Stamp {
    path: PathBuf,
    bytes: u64,
    modified: Option<SystemTime>,
}

impl Stamp {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn of(path: &Path) -> Result<Stamp> {
        let stated = std::fs::metadata(path)
            .map_err(|why| refused(path, format!("cannot be read ({why})")))?;
        Ok(Stamp {
            path: path.to_path_buf(),
            bytes: stated.len(),
            modified: stated.modified().ok(),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Held {
    file: Stamp,
    strength: f32,
}

/// What one LoRA adds to a weight: which of the merge's it is, its rank, the
/// row of the weight its first lands on, and the names of its planes there.
#[derive(Debug)]
struct Part {
    lora: usize,
    rank: usize,
    first: usize,
    a: String,
    b: String,
}

/// A weight a merge computes, and its LoRAs there.
#[derive(Debug)]
struct Target {
    param: usize,
    planes: Planes,
    parts: Vec<Part>,
}

impl Target {
    fn rank(&self) -> usize {
        self.parts.iter().map(|part| part.rank).sum()
    }

    /// The runs of 4 columns its rows are, the last padded.
    fn runs(&self) -> usize {
        (self.planes.whole().width as usize).div_ceil(4)
    }

    /// The bytes it takes.
    fn bytes(&self) -> u64 {
        self.planes.each().iter().map(|(_, bytes)| bytes).sum()
    }

    fn floats(&self) -> usize {
        self.rank() * (self.runs() * 4 + self.planes.whole().rows as usize)
    }

    /// The bytes its factors take, as the kernel reads them.
    fn staged(&self) -> u64 {
        self.floats() as u64 * 4
    }
}

fn refused(path: &Path, why: impl std::fmt::Display) -> Fault {
    Fault::Lora {
        artifact: path.display().to_string(),
        why: why.to_string(),
    }
}

/// The bytes one element of `dtype` takes, and the kernel that adds to it:
/// `None` for a weight stored as codes, which no sum lands in.
fn arm(dtype: Dtype) -> Option<(u64, &'static str)> {
    match dtype {
        Dtype::Bf16 => Some((2, "lora_merge_bf16")),
        Dtype::F16 => Some((2, "lora_merge_f16")),
        Dtype::F32 => Some((4, "lora_merge_f32")),
        _ => None,
    }
}

/// A LoRA's open artifact and its planes by name, `[rows, columns]` and
/// element.
struct Opened {
    artifact: Artifact,
    planes: BTreeMap<String, ([usize; 2], DType)>,
}

impl Opened {
    fn of(path: &Path, checked: bool) -> Result<Opened> {
        if !is_artifact(path) {
            return Err(refused(path, "is no `.zt` artifact"));
        }
        let artifact = Artifact::open(path)?;
        let mut planes = BTreeMap::new();
        for raw in zt::parse(path)?.weights() {
            let (&[rows, columns], Encoding::Raw(dtype @ (DType::F32 | DType::F16 | DType::Bf16))) =
                (raw.shape.as_slice(), &raw.encoding)
            else {
                return Err(refused(
                    path,
                    format!("holds `{}`, which is no plane of a LoRA", raw.name),
                ));
            };
            let sides = [rows, columns].map(|side| usize::try_from(side).unwrap_or(0));
            planes.insert(raw.name.clone(), (sides, *dtype));
        }
        if !checked {
            // (a plane stating no block digests is passed over, as a load
            // passes it)
            let objects = &artifact.manifest().objects;
            let stated = (planes.keys())
                .filter(|name| objects.get(*name).is_some_and(|o| o.blob.blocks.is_some()))
                .map(String::as_str);
            (artifact.verify(&stated.collect::<Vec<_>>())).map_err(|why| {
                tracing::warn!(%why, "backend-metal: a LoRA's file is damaged");
                refused(
                    path,
                    "is damaged: its file no longer holds what was written; import it again",
                )
            })?;
        }
        Ok(Opened { artifact, planes })
    }

    /// The values of plane `name`, row by row.
    fn values(&self, name: &str) -> Result<Vec<f32>> {
        let bytes = self.artifact.plane(name)?;
        let halves = || (bytes.as_chunks::<2>().0.iter()).map(|&at| u16::from_le_bytes(at));
        Ok(match self.planes.get(name) {
            Some((_, DType::F32)) => (bytes.as_chunks::<4>().0.iter())
                .map(|&at| f32::from_le_bytes(at))
                .collect(),
            Some((_, DType::F16)) => halves().map(f16_value).collect(),
            _ => halves()
                .map(|bits| f32::from_bits(u32::from(bits) << 16))
                .collect(),
        })
    }
}

fn f16_value(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let (exponent, fraction) = (u32::from(bits >> 10) & 0x1f, u32::from(bits & 0x3ff));
    let magnitude = match exponent {
        // (a subnormal: `fraction` units of 2^-24)
        0 => (fraction as f32 * f32::from_bits(0x3380_0000)).to_bits(),
        0x1f => 0x7f80_0000 | (fraction << 13),
        _ => ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// Where column `column` of a weight as a release lays it is stored: the
/// load lays a convolution's taps first (`Weights::relabel_conv_weights`).
fn stored_column(layout: &ParamLayout, column: usize) -> usize {
    match *layout {
        ParamLayout::ConvTapsMajor { c_in, taps } => {
            let (c_in, taps) = (c_in as usize, taps as usize);
            (column % taps) * c_in + column / taps
        }
        _ => column,
    }
}

/// Where row `row` of `rows` is stored.
fn stored_row(layout: &ParamLayout, row: usize, rows: usize) -> usize {
    match *layout {
        ParamLayout::GateUpBlocks { block } => {
            gate_up_row(row as u64, rows as u64, u64::from(block)) as usize
        }
        _ => row,
    }
}

/// The weights `opened`'s LoRAs add to, each checked against what the model
/// holds: a plane of no weight, or of another shape, is refused.
fn targets(trace: &Trace, weights: &Weights, opened: &[(PathBuf, Opened)]) -> Result<Vec<Target>> {
    let params: BTreeMap<&str, usize> = (trace.params.iter().enumerate())
        .map(|(at, param)| (param.name.as_str(), at))
        .collect();
    let mut found: BTreeMap<usize, Target> = BTreeMap::new();
    for (lora, (path, held)) in opened.iter().enumerate() {
        for name in held.planes.keys() {
            let of = PLANES.iter().find_map(|plane| name.strip_suffix(plane));
            let Some(weight) = of else {
                return Err(refused(path, format!("holds `{name}`, no plane of a LoRA")));
            };
            let whole = params.get(weight).map(|&param| Leg {
                param,
                first: 0,
                rows: trace.params[param]
                    .shape
                    .first()
                    .map_or(0, |&rows| rows as usize),
            });
            let Some(leg) = whole.or_else(|| weights.overlay.legs.get(weight).copied()) else {
                return Err(refused(
                    path,
                    format!("adds to `{weight}`, which this model does not hold"),
                ));
            };
            let [a, b] = PLANES.map(|plane| format!("{weight}{plane}"));
            // (its other plane found with this one)
            if *name == b && held.planes.contains_key(&a) {
                continue;
            }
            let (Some(&([rank, columns], _)), Some(&([rows, across], _))) =
                (held.planes.get(&a), held.planes.get(&b))
            else {
                return Err(refused(
                    path,
                    format!("holds one plane of `{weight}`'s two"),
                ));
            };
            let param = leg.param;
            let Some(planes) = weights.planes(trace, param) else {
                return Err(refused(
                    path,
                    format!(
                        "adds to `{weight}`, which this load holds as codes of its own kind or \
                         streams by its rows; a LoRA is merged into plain weights and 8-bit \
                         codes in groups of {GROUP} alone"
                    ),
                ));
            };
            let holds = [leg.rows, planes.whole().width as usize];
            if rank == 0 || across != rank || [rows, columns] != holds {
                return Err(refused(
                    path,
                    format!(
                        "adds [{rows}, {across}] x [{rank}, {columns}] to `{weight}`, which is \
                         {holds:?}: it was made for another model"
                    ),
                ));
            }
            let part = Part {
                lora,
                rank,
                first: leg.first,
                a,
                b,
            };
            (found.entry(param))
                .or_insert_with(|| Target {
                    param,
                    planes,
                    parts: Vec::new(),
                })
                .parts
                .push(part);
        }
    }
    Ok(found.into_values().collect())
}

/// `target`'s factors as the kernel reads them: `a`, its rows padded, then
/// `b`, each LoRA's rank after the last's and its strength in `b`.
fn stage(
    into: &mut [f32],
    target: &Target,
    layout: &ParamLayout,
    opened: &[(PathBuf, Opened)],
    strengths: &[f32],
) -> Result<()> {
    let whole = target.planes.whole();
    let (rows, width) = (whole.rows as usize, whole.width as usize);
    let (rank, stride) = (target.rank(), target.runs() * 4);
    into.fill(0.0);
    let (a, b) = into.split_at_mut(rank * stride);
    let columns: Vec<usize> = (0..width).map(|c| stored_column(layout, c)).collect();
    let mut before = 0;
    for part in &target.parts {
        let (from, strength) = (&opened[part.lora].1, strengths[part.lora]);
        for (i, row) in from.values(&part.a)?.chunks_exact(width).enumerate() {
            let into = &mut a[(before + i) * stride..][..width];
            for (&at, &value) in columns.iter().zip(row) {
                into[at] = value;
            }
        }
        for (n, row) in from.values(&part.b)?.chunks_exact(part.rank).enumerate() {
            let at = stored_row(layout, part.first + n, rows) * rank + before;
            for (into, &value) in b[at..][..part.rank].iter_mut().zip(row) {
                *into = value * strength;
            }
        }
        before += part.rank;
    }
    Ok(())
}

/// A weight's own to read from the serving file: the buffer it goes in, and
/// `(into, from, bytes)`.
type Read = (FileWriter, (u64, u64, u64));

/// Stages `now`'s factors in `into`, one weight's after another's, by as many
/// threads as there are performance cores, while as many read `reads` from the
/// serving file: the weights' own, each into its buffer.
fn read(
    into: &mut [f32],
    trace: &Trace,
    now: &[Target],
    opened: &[(PathBuf, Opened)],
    strengths: &[f32],
    file: Option<&Mapping>,
    reads: Vec<Read>,
) -> Result<()> {
    let cores = (crate::chip::perf_cores() as usize).max(1);
    let mut shares: Vec<Vec<Read>> = (0..cores).map(|_| Vec::new()).collect();
    for (at, read) in reads.into_iter().enumerate() {
        shares[at % cores].push(read);
    }
    let mut rest = into;
    let mut seats: Vec<Vec<(&Target, &mut [f32])>> = Vec::new();
    for run in now.chunks(now.len().div_ceil(cores).max(1)) {
        let mut seated = Vec::with_capacity(run.len());
        for target in run {
            let (own, after) = std::mem::take(&mut rest).split_at_mut(target.floats());
            rest = after;
            seated.push((target, own));
        }
        seats.push(seated);
    }
    let done: Vec<Result<()>> = std::thread::scope(|scope| {
        let mut working = Vec::new();
        for share in shares {
            working.push(scope.spawn(move || {
                let Some(file) = file else { return Ok(()) };
                (share.iter()).try_for_each(|&(ref writer, (into, from, len))| {
                    let (file, from) = file.file_at(from);
                    writer.pread(file, &[(into, from, len)], 1)
                })
            }));
        }
        for seated in seats {
            working.push(scope.spawn(move || {
                (seated.into_iter()).try_for_each(|(target, into)| {
                    let layout = &trace.params[target.param].layout;
                    stage(into, target, layout, opened, strengths)
                })
            }));
        }
        (working.into_iter())
            .map(|thread| {
                thread
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    done.into_iter().collect()
}

/// `targets` in runs whose factors take [`STAGED`] bytes at most, or of one.
fn batches(targets: &[Target]) -> Vec<&[Target]> {
    let mut batches = Vec::new();
    let mut rest = targets;
    while !rest.is_empty() {
        let mut staged = 0;
        let count = (rest.iter())
            .take_while(|target| {
                staged += target.staged();
                staged <= STAGED
            })
            .count();
        let (now, later) = rest.split_at(count.max(1));
        batches.push(now);
        rest = later;
    }
    batches
}

impl Overlay {
    /// The bytes the weights that differ take.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        let held = self.weights.values().flatten();
        held.map(|held| held.buffer.bytes()).sum()
    }

    fn merged(&self, computed: bool) -> Merged {
        Merged {
            weights: u32::try_from(self.weights.len()).unwrap_or(u32::MAX),
            bytes: self.bytes(),
            computed,
        }
    }
}

/// The rows of weight `param` each result is made by where the program splits
/// what a product with it makes, in their order: a query's, a key's, a
/// value's. `None` where nothing splits it.
fn split_rows(trace: &Trace, param: usize) -> Option<Vec<usize>> {
    let split = |value| {
        trace.nodes.iter().find_map(|node| match &node.op {
            Operation::Gather(Gather::SplitCols { x, widths, outs }) if *x == value => {
                Some((widths, outs))
            }
            _ => None,
        })
    };
    let made = trace.nodes.iter().find_map(|node| {
        crate::legs::matmuls(&node.op).find_map(|(_, w, y)| {
            let read = &trace.values[w.0 as usize].def;
            matches!(read, Def::Weight(at) if *at as usize == param).then_some(y)
        })
    })?;
    // (the first of more than three is split again)
    let mut rows = Vec::new();
    let mut left = vec![(made, 0)];
    while let Some((value, width)) = left.pop() {
        match split(value) {
            Some((widths, outs)) => {
                let legs = outs.iter().copied().zip(widths.iter().copied());
                left.extend(legs.rev());
            }
            None => rows.push(width as usize),
        }
    }
    (rows.len() > 1).then_some(rows)
}

/// The weights a load reads joined in one another: those the artifact at
/// `path` stores so, and those `contract` joins as it lands them.
fn legs(trace: &Trace, contract: &ModelContract, path: &Path) -> BTreeMap<String, Leg> {
    let mut legs = BTreeMap::new();
    let Ok(source) = ztensor::Source::open(path) else {
        return legs;
    };
    let stored: BTreeMap<String, Vec<String>> = (poem::import::stated_joins(&source).into_iter())
        .filter(|join| join.axis == 0)
        .map(|join| (join.name, join.legs))
        .collect();
    for (param, declared) in trace.params.iter().enumerate() {
        let rows = declared.shape.first().map_or(0, |&rows| rows as usize);
        // An artifact states a join's legs and not their rows, which the
        // program says where it splits what the joined weight makes. Those
        // of one it never splits (a gate and its up, which one unit reads
        // together) are taken as equal; a LoRA of other rows is refused.
        if let Some(of) = stored.get(&declared.name) {
            let count = of.len().max(1);
            let equal = || (rows.is_multiple_of(count)).then(|| vec![rows / count; count]);
            let split = split_rows(trace, param)
                .filter(|split| split.len() == count && split.iter().sum::<usize>() == rows);
            let mut first = 0;
            for (leg, rows) in of.iter().zip(split.or_else(equal).unwrap_or_default()) {
                legs.insert(leg.clone(), Leg { param, first, rows });
                first += rows;
            }
            continue;
        }
        let landed = contract.tensors.iter().find(|t| t.name == declared.name);
        let Some(Expr::Concat {
            axis: Axis(0),
            parts,
        }) = landed.map(|t| &t.expr)
        else {
            continue;
        };
        let mut first = 0;
        for part in parts {
            let Expr::Src(leg) = part else { break };
            let held = source
                .tensor(leg)
                .ok()
                .and_then(|t| t.shape().first().copied());
            let Some(rows) = held.map(|rows| rows as usize) else {
                break;
            };
            legs.insert(leg.clone(), Leg { param, first, rows });
            first += rows;
        }
    }
    legs
}

impl Weights {
    /// Notes the weights this load reads joined in one another, for a LoRA
    /// names each by its own.
    pub(crate) fn note_joins(&mut self, trace: &Trace, contract: &ModelContract, path: &Path) {
        self.overlay.legs = legs(trace, contract, path);
    }

    /// Holds the checkpoint's weights with `merge`'s LoRAs added. No fire is
    /// in flight: the caller waited for them. A merge refused for what it
    /// names leaves the weights as they were; one that fails on the device or
    /// the file leaves the checkpoint's own, or, where they do not come back
    /// either, the weights `torn`.
    pub fn merge(
        &mut self,
        device: &Context,
        handles: &Handles,
        trace: &Trace,
        merge: &Merge,
        torn: &mut bool,
    ) -> Result<Merged> {
        let mut holds = Vec::new();
        for lora in &merge.loras {
            if !lora.strength.is_finite() {
                return Err(refused(
                    &lora.artifact,
                    "is asked for at no finite strength",
                ));
            }
            // (one at no strength adds nothing)
            if lora.strength != 0.0 {
                holds.push(Held {
                    file: Stamp::of(&lora.artifact)?,
                    strength: lora.strength,
                });
            }
        }
        if holds == self.overlay.holds {
            return Ok(self.overlay.merged(false));
        }

        // All that can be refused is, before a weight moves.
        if let Some(windows) = &self.mapped {
            windows.unchanged()?;
        }
        let mut opened = Vec::with_capacity(holds.len());
        for held in &holds {
            let checked = self.overlay.checked.contains(&held.file);
            opened.push((
                held.file.path.clone(),
                Opened::of(&held.file.path, checked)?,
            ));
            self.overlay.checked.insert(held.file.clone());
        }
        let targets = targets(trace, self, &opened)?;
        let need: u64 = targets.iter().map(Target::bytes).sum();
        // (a fire's own handles, which the last left, bind the weights too)
        if handles.sealed() > 0 {
            handles.rewind();
        }
        // What the weights hold beside what this merge replaces.
        let beside = (device.allocated())
            .saturating_sub(self.overlay.bytes())
            .saturating_sub(self.mapped_bytes());
        let next = match &mut self.mapped {
            Some(windows) => {
                windows.note(handles);
                let gone = (targets.iter().flat_map(|target| target.planes.each()))
                    .map(|(plane, _)| plane.buf)
                    .filter(|&handle| windows.home(handle).is_some())
                    .collect();
                Some(windows.recut(device, gone)?)
            }
            None => None,
        };
        let have = (device.working_set())
            .saturating_sub(beside)
            .saturating_sub(next.as_ref().map_or(0, Recut::bytes));
        if !holds.is_empty() && need > have {
            return Err(Fault::DoesNotFit {
                needed: need,
                room: have,
                why: "the weights these LoRAs change".into(),
            });
        }

        let strengths: Vec<f32> = holds.iter().map(|held| held.strength).collect();
        self.overlay.holds.clear();
        let minted = handles.len();
        *torn = true;
        let laid = (self.make_room(device, handles, &targets, next))
            .and_then(|()| self.lay(device, handles, trace, &targets, &opened, &strengths));
        handles.truncate(minted);
        if let Err(why) = laid {
            // The checkpoint's own again, as the load laid them.
            let next = match &self.mapped {
                Some(windows) => Some(windows.recut(device, BTreeSet::new())?),
                None => None,
            };
            self.make_room(device, handles, &[], next)?;
            *torn = false;
            return Err(why);
        }
        *torn = false;
        self.overlay.holds = holds;
        Ok(self.overlay.merged(true))
    }

    /// Lets go of the file's planes of the weights `targets` computes, and of
    /// the buffers of those no longer among them, which are the checkpoint's
    /// own again. The buffers left are computed in again; a target of the file
    /// with none binds no memory until it is laid.
    fn make_room(
        &mut self,
        device: &Context,
        handles: &Handles,
        targets: &[Target],
        next: Option<Recut>,
    ) -> Result<()> {
        let kept = &mut self.overlay.weights;
        let stay: BTreeSet<usize> = targets.iter().map(|target| target.param).collect();
        let off: Vec<Overlaid> = (kept.extract_if(.., |param, _| !stay.contains(param)))
            .flat_map(|(_, held)| held)
            .collect();
        for held in &off {
            if let Own::Held(own) = &held.own {
                handles.point(held.handle, own.clone())?;
            }
        }
        device.hold_resident(off.iter().map(|held| held.buffer.slab()), false)?;
        if let (Some(windows), Some(next)) = (&mut self.mapped, next) {
            let nowhere = Buffer::zeroed(device, 0)?;
            for target in (targets.iter()).filter(|target| !kept.contains_key(&target.param)) {
                for (plane, _) in target.planes.each() {
                    if windows.home(plane.buf).is_some() {
                        handles.rebind(plane.buf, &nowhere)?;
                    }
                }
            }
            windows.turn(device, handles, next, move || drop(off))?;
        }
        Ok(())
    }

    /// Computes `targets` into buffers of their own, those they have or new
    /// ones, and points their handles there.
    fn lay(
        &mut self,
        device: &Context,
        handles: &Handles,
        trace: &Trace,
        targets: &[Target],
        opened: &[(PathBuf, Opened)],
        strengths: &[f32],
    ) -> Result<()> {
        let laid = &mut self.overlay.weights;
        let windows = self.mapped.as_ref();
        let pipelines = Pipelines::new();
        let batches = batches(targets);
        let staged = |run: &&[Target]| run.iter().map(Target::staged).sum();
        let most = batches.iter().map(staged).max().unwrap_or(0);
        let mut factors = Buffer::unwritten(device, most)?;
        for now in batches {
            let mut reads = Vec::new();
            for target in now {
                let held = match laid.entry(target.param) {
                    Entry::Occupied(held) => held.into_mut(),
                    Entry::Vacant(seat) => {
                        let mut held = Vec::new();
                        for (plane, bytes) in target.planes.each() {
                            let handle = plane.buf;
                            let filed = windows.and_then(|windows| windows.home(handle));
                            let own = match (filed, handles.get(handle)) {
                                (Some(span), _) => Own::Filed(span),
                                (None, Some(own)) => Own::Held(own.clone()),
                                (None, None) => {
                                    let name = &trace.params[target.param].name;
                                    return Err(Fault::Unbound {
                                        what: format!("a handle of `{name}`"),
                                    });
                                }
                            };
                            let buffer = Buffer::unwritten(device, bytes)?;
                            held.push(Overlaid {
                                handle,
                                own,
                                buffer,
                            });
                        }
                        seat.insert(held)
                    }
                };
                for held in held {
                    if let Own::Filed((from, _)) = held.own {
                        let job = (0, from, held.buffer.bytes());
                        reads.push((held.buffer.file_writer(&[job])?, job));
                    }
                }
            }
            let file = windows.map(Windows::files);
            let staged = factors.floats_mut(now.iter().map(Target::floats).sum())?;
            read(staged, trace, now, opened, strengths, file, reads)?;

            let frame = device.frame()?;
            let sink = Sink::new(device, &frame, &pipelines, handles);
            let mut at = 0u64;
            for target in now {
                let Some(held) = laid.get(&target.param) else {
                    continue;
                };
                let Tensor { rows, width, .. } = target.planes.whole();
                let (rank, runs) = (target.rank() as u32, target.runs() as u32);
                let split = u64::from(rank) * u64::from(runs) * 16;
                let end = at + target.staged();
                let a = Tensor::new(
                    handles.bind(&factors, at, split)?,
                    rank,
                    runs * 4,
                    Dtype::F32,
                );
                let b = Tensor::new(
                    handles.bind(&factors, at + split, end - at - split)?,
                    rows,
                    rank,
                    Dtype::F32,
                );
                // Each plane where the checkpoint's own is read, and where it
                // is written: a file's was read into the buffer, and is
                // summed there.
                let (mut from, mut into) = (Vec::new(), Vec::new());
                for (held, (plane, bytes)) in held.iter().zip(target.planes.each()) {
                    let at = |handle| Tensor::new(handle, plane.rows, plane.width, plane.dtype);
                    let out = at(handles.bind(&held.buffer, 0, bytes)?);
                    from.push(match &held.own {
                        Own::Filed(_) => out.arg(),
                        Own::Held(own) => {
                            let handle = handles.bind(&held.buffer, 0, 0)?;
                            handles.point(handle, own.clone())?;
                            at(handle).arg()
                        }
                    });
                    into.push(out.arg_mut());
                }
                let (entry, across) = match target.planes {
                    Planes::Plain(plane) => (arm(plane.dtype).map_or("", |(_, entry)| entry), runs),
                    Planes::Coded { .. } => ("lora_merge_u8g64", width / GROUP),
                };
                let mut args = from;
                args.extend([a.arg(), b.arg()]);
                args.extend(into);
                args.extend([width.arg(), runs.arg(), rank.arg()]);
                sink.fire(
                    Fire::at(FILE, entry).apply(Grid::of([across, rows, 1], [32, 8, 1])),
                    &args,
                )?;
                at = end;
            }
            frame.commit()?;
        }
        let held = || laid.values().flatten();
        device.hold_resident(held().map(|held| held.buffer.slab()), true)?;
        for held in held() {
            handles.rebind(held.handle, &held.buffer)?;
        }
        Ok(())
    }

    /// The planes of weight `param` a merge computes: `None` for one stored as
    /// codes it does not, or read through more than their handles.
    fn planes(&self, trace: &Trace, param: usize) -> Option<Planes> {
        if let Some(plane) = self.dense(param) {
            return arm(plane.dtype).map(|_| Planes::Plain(plane));
        }
        let Some(WeightRow::Planes(bank)) = self.table().0.get(param).copied().flatten() else {
            return None;
        };
        let name = &trace.params[param].name;
        let beside = [SCALES, BIASES].map(|plane| format!("{name}{plane}"));
        let streamed = (trace.params.iter().enumerate())
            .filter(|(at, held)| *at == param || beside.contains(&held.name))
            .any(|(at, _)| self.streamed(at));
        (!streamed).then(|| Planes::of(&bank))?
    }

    /// Weight `param` where it lies whole as one plane every fire reads
    /// through its handle.
    pub(crate) fn dense(&self, param: usize) -> Option<Tensor> {
        if self.streamed(param) {
            return None;
        }
        match self.table().0.get(param).copied().flatten() {
            Some(WeightRow::Dense(plane)) => Some(plane),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_half_reads_as_its_value() {
        for (bits, value) in [
            (0x0000, 0.0),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x0001, 2f32.powi(-24)),
            (0x03ff, 1023.0 * 2f32.powi(-24)),
            (0x7bff, 65504.0),
            (0x3555, 0.333_251_95),
        ] {
            assert_eq!(f16_value(bits), value, "{bits:#06x}");
        }
        assert!(f16_value(0x7e00).is_nan());
        assert_eq!(f16_value(0xfc00), f32::NEG_INFINITY);
    }

    /// Two weights the model declares apart and a load reads as one lie in it
    /// one after the other, whether the artifact stores them joined or the
    /// contract joins them as it lands them.
    #[test]
    fn a_weight_joined_in_another_is_its_rows() {
        struct Joined;
        impl poem::ForwardHybrid for Joined {
            fn states(&self) -> poem::StateRows {
                poem::StateRows::new()
            }
            fn forward(&self, inputs: poem::Input) {
                let sym = |name, rows| poem::Weight::sym(name, [rows, 8], Dtype::Bf16);
                let x = poem::ops::gather::embed(&inputs.tokens(), &sym("embed", 4), 4);
                let x = poem::ops::linear::matmul(&x, &sym("qv", 12));
                poem::output("logits", &x, None);
            }
        }
        let trace = poem::trace_hybrid("joined", &Joined, poem::Platform::Metal);
        let param = trace
            .params
            .iter()
            .position(|p| p.name == "qv")
            .expect("it is read");
        let dir = std::env::temp_dir().join(format!("pie-metal-legs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let leaf = |writer: &mut ztensor::Writer, name: &str, rows: u64| {
            let bytes = vec![0u8; rows as usize * 16];
            (writer.add(name, vec![rows, 8], ztensor::Leaf::BF16, &bytes)).expect("a weight");
        };

        let apart = dir.join("apart.zt");
        let mut writer = ztensor::Writer::create(&apart).expect("the container opens");
        leaf(&mut writer, "q", 8);
        leaf(&mut writer, "v", 4);
        writer.finish().expect("the container closes");
        let parts = vec![Expr::src("q"), Expr::src("v")];
        let contract = ModelContract {
            alignment: 64,
            tensors: vec![checkpoint::contract::TensorContract::new(
                "qv",
                Expr::concat(0, parts),
                vec![12, 8],
                Encoding::Raw(DType::Bf16),
            )],
            groups: Vec::new(),
            factors: BTreeMap::new(),
        };
        let leg = |first, rows| Leg { param, first, rows };
        let want = [("q".to_string(), leg(0, 8)), ("v".to_string(), leg(8, 4))];
        assert_eq!(legs(&trace, &contract, &apart), BTreeMap::from(want));

        let stored = dir.join("stored.zt");
        let mut writer = ztensor::Writer::create(&stored).expect("the container opens");
        let join = poem::Join {
            name: "qv".into(),
            legs: vec!["q".into(), "v".into()],
            axis: 0,
        };
        let stated = ztensor::format::cbor::map([(
            checkpoint::file::serve::JOINED_KEY,
            poem::import::stating_join(&join),
        )]);
        let bytes = vec![0u8; 12 * 16];
        writer
            .object("qv", |o| {
                o.shape(vec![12, 8])
                    .term(ztensor::Term::parse("bf16").expect("a type"))
                    .planes([bytes.as_slice()])
                    .attributes(stated)
            })
            .expect("the weight");
        writer.finish().expect("the container closes");
        let contract = ModelContract {
            tensors: Vec::new(),
            ..contract
        };
        let want = [("q".to_string(), leg(0, 6)), ("v".to_string(), leg(6, 6))];
        assert_eq!(legs(&trace, &contract, &stored), BTreeMap::from(want));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_convolutions_columns_and_a_gated_units_rows_go_where_the_load_lays_them() {
        // Two channels of three taps: `[c0t0 c0t1 c0t2 c1t0 ..]` is stored
        // `[c0t0 c1t0 c0t1 ..]`.
        let taps = ParamLayout::ConvTapsMajor { c_in: 2, taps: 3 };
        let columns: Vec<usize> = (0..6).map(|c| stored_column(&taps, c)).collect();
        assert_eq!(columns, [0, 2, 4, 1, 3, 5]);
        let gated = ParamLayout::GateUpBlocks { block: 2 };
        let rows: Vec<usize> = (0..8).map(|r| stored_row(&gated, r, 8)).collect();
        assert_eq!(rows, [0, 1, 4, 5, 2, 3, 6, 7]);
        assert_eq!(stored_column(&ParamLayout::Natural, 5), 5);
        assert_eq!(stored_row(&ParamLayout::Natural, 5, 8), 5);
    }
}

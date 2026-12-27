//! LoRAs merged into the weights ([`engine::lora`]): each weight one touches
//! is computed whole, the checkpoint's own plus what every LoRA adds, into a
//! buffer beside it, and the weight's handle points there. The checkpoint's
//! planes, most of them the serving file's own pages, are never written, so
//! taking the LoRAs off points the handles back at them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use checkpoint::contract::{Expr, ModelContract};
use checkpoint::file::serve::{Artifact, is_artifact};
use checkpoint::file::zt;
use checkpoint::types::{Axis, DType, Encoding};
use engine::lora::{Merge, Merged, PLANES};
use poem_ir::{Dtype, ParamLayout, Trace, gate_up_row};

use crate::device::handles::Binding;
use crate::device::{Buffer, Context, Handles, Pipelines};
use crate::encode::Sink;
use crate::error::{Fault, Result};
use crate::kernels_metal::Tensor;
use crate::kernels_metal::encode::{Arg, Encode, Fire, Grid};
use crate::run::WeightRow;
use crate::weights::Weights;

/// The factors one command buffer reads, at most: what the host holds of
/// them at a time beside the merged weights.
const STAGED: u64 = 256 << 20;

const FILE: &str = "linear/lora_merge.metal";

/// A weight that differs from the checkpoint's: its handle, where the
/// checkpoint's own lies, and the buffer it is read from now.
#[derive(Debug)]
struct Overlaid {
    handle: u32,
    own: Binding,
    buffer: Buffer,
}

/// The LoRAs the weights hold, and the weights that differ for them.
#[derive(Debug, Default)]
pub struct Overlay {
    holds: Vec<Held>,
    weights: BTreeMap<usize, Overlaid>,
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
struct Stamp {
    path: PathBuf,
    bytes: u64,
    modified: Option<SystemTime>,
}

impl Stamp {
    fn of(path: &Path) -> Result<Stamp> {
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
    plane: Tensor,
    parts: Vec<Part>,
}

impl Target {
    fn rank(&self) -> usize {
        self.parts.iter().map(|part| part.rank).sum()
    }

    /// The runs of 4 columns its rows are, the last padded.
    fn runs(&self) -> usize {
        (self.plane.width as usize).div_ceil(4)
    }

    fn staged(&self) -> u64 {
        let floats = self.rank() * (self.runs() * 4 + self.plane.rows as usize);
        floats as u64 * 4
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
            artifact.verify(&stated.collect::<Vec<_>>())?;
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
            let Some(plane) = weights.dense(param).filter(|p| arm(p.dtype).is_some()) else {
                return Err(refused(
                    path,
                    format!(
                        "adds to `{weight}`, which this load holds as codes or streams by its \
                         rows; a LoRA is merged into plain weights alone"
                    ),
                ));
            };
            let holds = [leg.rows, plane.width as usize];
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
                    plane,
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
    into: &mut Vec<f32>,
    target: &Target,
    layout: &ParamLayout,
    opened: &[(PathBuf, Opened)],
    strengths: &[f32],
) -> Result<()> {
    let (rows, width) = (target.plane.rows as usize, target.plane.width as usize);
    let (rank, stride) = (target.rank(), target.runs() * 4);
    let start = into.len();
    into.resize(start + rank * (stride + rows), 0.0);
    let (a, b) = into[start..].split_at_mut(rank * stride);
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

impl Overlay {
    /// The bytes the weights that differ take beside the checkpoint's.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.weights.values().map(|held| held.buffer.bytes()).sum()
    }

    fn merged(&self, computed: bool) -> Merged {
        Merged {
            weights: u32::try_from(self.weights.len()).unwrap_or(u32::MAX),
            bytes: self.bytes(),
            computed,
        }
    }

    /// Points every weight back at the checkpoint's own.
    fn take_off(&mut self, device: &Context, handles: &Handles) -> Result<()> {
        self.holds.clear();
        for held in self.weights.values() {
            handles.point(held.handle, held.own.clone())?;
        }
        device.hold_resident(self.weights.values().map(|held| held.buffer.slab()), false)?;
        self.weights.clear();
        Ok(())
    }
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
        // An artifact states a join's legs and not their rows, which are
        // taken as equal: a query, key and value of unequal rows, or a gate
        // and its up, never have the mean's, so a LoRA of one is refused
        // rather than laid on another's.
        if let Some(of) = stored.get(&declared.name) {
            if rows.is_multiple_of(of.len().max(1)) {
                let each = rows / of.len().max(1);
                for (at, leg) in of.iter().enumerate() {
                    let first = at * each;
                    let rows = each;
                    legs.insert(leg.clone(), Leg { param, first, rows });
                }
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
    /// names leaves the weights as they were; one that fails on the device
    /// leaves the checkpoint's own.
    pub fn merge(
        &mut self,
        device: &Context,
        handles: &Handles,
        trace: &Trace,
        merge: &Merge,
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
        if holds.is_empty() {
            self.overlay.take_off(device, handles)?;
            return Ok(self.overlay.merged(true));
        }

        // All that can be refused is, before a weight moves.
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
        let needs = |target: &Target| {
            let element = arm(target.plane.dtype).map_or(0, |(bytes, _)| bytes);
            u64::from(target.plane.rows) * u64::from(target.plane.width) * element
        };
        let need: u64 = targets.iter().map(needs).sum();
        // The last merge's buffers go first: what they held is room.
        let have = (device.working_set().saturating_sub(device.allocated()))
            .saturating_add(self.overlay.bytes());
        if need > have {
            return Err(Fault::Ceiling {
                what: "bytes beside the model for the weights these LoRAs change",
                need,
                have,
            });
        }

        self.overlay.take_off(device, handles)?;
        let strengths: Vec<f32> = holds.iter().map(|held| held.strength).collect();
        let minted = handles.len();
        let laid = self.lay(device, handles, trace, &targets, &opened, &strengths, needs);
        handles.truncate(minted);
        let laid = laid?;
        device.hold_resident(laid.values().map(|held| held.buffer.slab()), true)?;
        for held in laid.values() {
            handles.rebind(held.handle, &held.buffer)?;
        }
        self.overlay.weights = laid;
        self.overlay.holds = holds;
        Ok(self.overlay.merged(true))
    }

    /// Computes `targets` into buffers of their own, binding no weight.
    #[allow(clippy::too_many_arguments)]
    fn lay(
        &self,
        device: &Context,
        handles: &Handles,
        trace: &Trace,
        targets: &[Target],
        opened: &[(PathBuf, Opened)],
        strengths: &[f32],
        needs: impl Fn(&Target) -> u64,
    ) -> Result<BTreeMap<usize, Overlaid>> {
        let pipelines = Pipelines::new();
        let mut laid = BTreeMap::new();
        let mut rest = targets;
        while !rest.is_empty() {
            let mut staged = 0;
            let batch = (rest.iter())
                .take_while(|target| {
                    staged += target.staged();
                    staged <= STAGED
                })
                .count()
                .max(1);
            let (now, later) = rest.split_at(batch);
            rest = later;

            // The factors of a batch, staged by as many threads as there are
            // performance cores, each a run of its weights.
            let threads = (crate::chip::perf_cores() as usize).clamp(1, now.len());
            let parts: Vec<Result<Vec<f32>>> = std::thread::scope(|scope| {
                let working: Vec<_> = (now.chunks(now.len().div_ceil(threads)))
                    .map(|run| {
                        scope.spawn(move || {
                            let mut into = Vec::new();
                            for target in run {
                                let layout = &trace.params[target.param].layout;
                                stage(&mut into, target, layout, opened, strengths)?;
                            }
                            Ok(into)
                        })
                    })
                    .collect();
                (working.into_iter())
                    .map(|thread| {
                        thread
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect()
            });
            let bytes: u64 = now.iter().map(Target::staged).sum();
            let mut factors = Buffer::unwritten(device, bytes)?;
            let mut at = 0;
            for part in parts {
                let part = part?;
                factors.write_floats(at, &part)?;
                at += part.len() as u64 * 4;
            }

            let frame = device.frame()?;
            let sink = Sink::new(device, &frame, &pipelines, handles);
            let mut at = 0u64;
            for target in now {
                let plane = target.plane;
                let (rank, runs) = (target.rank() as u32, target.runs() as u32);
                let split = u64::from(rank) * u64::from(runs) * 16;
                let end = at + target.staged();
                let bytes = needs(target);
                let buffer = Buffer::unwritten(device, bytes)?;
                let a = Tensor::new(
                    handles.bind(&factors, at, split)?,
                    rank,
                    runs * 4,
                    Dtype::F32,
                );
                let b = Tensor::new(
                    handles.bind(&factors, at + split, end - at - split)?,
                    plane.rows,
                    rank,
                    Dtype::F32,
                );
                let out = handles.bind(&buffer, 0, bytes)?;
                let out = Tensor::new(out, plane.rows, plane.width, plane.dtype);
                let entry = arm(plane.dtype).map_or("", |(_, entry)| entry);
                sink.fire(
                    Fire::at(FILE, entry).apply(Grid::of([runs, plane.rows, 1], [32, 8, 1])),
                    &[
                        plane.arg(),
                        a.arg(),
                        b.arg(),
                        out.arg_mut(),
                        plane.width.arg(),
                        runs.arg(),
                        rank.arg(),
                    ],
                )?;
                at = end;
                let own = handles.get(plane.buf).ok_or_else(|| Fault::Unbound {
                    what: format!("the handle of `{}`", trace.params[target.param].name),
                })?;
                laid.insert(
                    target.param,
                    Overlaid {
                        handle: plane.buf,
                        own: own.clone(),
                        buffer,
                    },
                );
            }
            frame.commit()?;
        }
        Ok(laid)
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

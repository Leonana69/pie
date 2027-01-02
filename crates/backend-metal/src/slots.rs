//! The slots a program states (`program(..., slots = ...)`), each laid while
//! the model is served from a file of its own ([`engine::Fill`]): a diffusion
//! model's ControlNets. One not laid binds no memory, and a fire
//! that would read it is refused. A file is read into one buffer, a
//! convolution's taps first as the load lays the model's own, and let go of
//! once no slot is laid from it. One that leaves out a part of its slot
//! ([`ParamPlacement::SlotPart`]) is read as if the slot had none, and only a
//! fire that would read that part is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use checkpoint::file::serve::{Artifact, Pointers, is_artifact};
use engine::Fill;
use poem_ir::{ParamLayout, ParamPlacement, Trace};

use crate::device::{Buffer, Context, Handles};
use crate::error::{Fault, Result};
use crate::run::WeightRow;
use crate::weights::{ALIGN, Weights, plane_len};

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

/// A weight of a file read: its shape and element as the program declares
/// them, and where it lies in the buffer.
#[derive(Debug, Clone, PartialEq)]
struct Laid {
    shape: Vec<u64>,
    dtype: poem_ir::Dtype,
    layout: ParamLayout,
    at: u64,
    bytes: u64,
}

#[derive(Debug)]
struct Net {
    /// Each weight by its name within the slot.
    weights: BTreeMap<String, Laid>,
    buffer: Buffer,
}

/// What each slot is laid from, and the files read.
#[derive(Debug, Default)]
pub struct Slots {
    laid: BTreeMap<String, Stamp>,
    /// The parts of the slots laid that their files leave out, by name.
    left_out: BTreeSet<String>,
    nets: BTreeMap<Stamp, Net>,
    /// The files read before, which were checked against their digests.
    checked: BTreeSet<Stamp>,
}

fn refused(path: &Path, why: impl std::fmt::Display) -> Fault {
    Fault::Slot {
        artifact: path.display().to_string(),
        why: why.to_string(),
    }
}

/// The weights of `trace` in the slot `slot`, each by its name within it.
fn of_slot<'a>(trace: &'a Trace, slot: &str) -> BTreeMap<&'a str, usize> {
    (trace.params.iter().enumerate())
        .filter(|(_, param)| param.placement.in_slot())
        .filter_map(|(at, param)| {
            let name = param.name.strip_prefix(slot)?.strip_prefix('.')?;
            Some((name, at))
        })
        .collect()
}

/// The slot `slot`'s weights as a file of it is read, one after another; those
/// of a part of it only where the file holds them (`whole`).
fn seats(trace: &Trace, slot: &str, whole: bool) -> Result<BTreeMap<String, Laid>> {
    let mut at = 0;
    let mut seats = BTreeMap::new();
    for (name, param) in of_slot(trace, slot) {
        let param = &trace.params[param];
        if param.placement == ParamPlacement::SlotPart && !whole {
            continue;
        }
        let bytes = plane_len(param)?;
        let laid = Laid {
            shape: param.shape.clone(),
            dtype: param.dtype,
            layout: param.layout,
            at,
            bytes,
        };
        at += bytes.next_multiple_of(ALIGN);
        seats.insert(name.to_string(), laid);
    }
    Ok(seats)
}

/// Whether the file at `path` holds any weight of a part of the slot `slot`.
fn holds_part(trace: &Trace, slot: &str, path: &Path) -> bool {
    let parts: Vec<&str> = (of_slot(trace, slot).into_iter())
        .filter(|(_, param)| trace.params[*param].placement == ParamPlacement::SlotPart)
        .map(|(name, _)| name)
        .collect();
    if parts.is_empty() || !is_artifact(path) {
        return false;
    }
    let source = ztensor::Source::open(path);
    source.is_ok_and(|source| parts.iter().any(|name| source.tensor(name).is_ok()))
}

/// The artifact at `path`, holding the weights `seats` names and no other.
fn open(path: &Path, seats: &BTreeMap<String, Laid>, checked: bool) -> Result<Artifact> {
    if !is_artifact(path) {
        return Err(refused(path, "is no `.zt` artifact"));
    }
    let artifact = Artifact::open(path)?;
    let source = ztensor::Source::open(path)
        .map_err(|why| refused(path, format!("cannot be read ({why})")))?;
    let another = match Pointers::of(path) {
        Ok(Pointers {
            slot: Some(_),
            poem,
            ..
        }) => match poem {
            Some(of) => format!(
                "it was imported for `{}`, or by another version of pie",
                of.file
            ),
            None => "it was imported by another version of pie".to_string(),
        },
        _ => "it was made for another model".to_string(),
    };
    for (name, laid) in seats {
        let Ok(held) = source.tensor(name) else {
            return Err(refused(path, format!("holds no `{name}`: {another}")));
        };
        let length = artifact.locate(name)?.plane.len;
        if held.shape() != laid.shape || length != laid.bytes {
            return Err(refused(
                path,
                format!(
                    "holds `{name}` as {:?} in {length} bytes, which this model reads as {:?} \
                     in {}: {another}",
                    held.shape(),
                    laid.shape,
                    laid.bytes
                ),
            ));
        }
    }
    let count = artifact.manifest().objects.len();
    if count != seats.len() {
        return Err(refused(
            path,
            format!(
                "holds {count} weights where this model reads {}: {another}",
                seats.len()
            ),
        ));
    }
    if !checked {
        let names: Vec<&str> = seats.keys().map(String::as_str).collect();
        artifact.verify(&names).map_err(|why| {
            tracing::warn!(%why, "backend-metal: a slot's file is damaged");
            refused(
                path,
                "is damaged: its file no longer holds what was written; import it again",
            )
        })?;
    }
    Ok(artifact)
}

/// `bytes`, a convolution's 16-bit weight as a release lays it, its taps
/// first in each row.
fn taps_first(bytes: &[u8], c_in: usize, taps: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len()];
    let pitch = c_in * taps * 2;
    for (from, into) in bytes.chunks_exact(pitch).zip(out.chunks_exact_mut(pitch)) {
        for (c, run) in from.chunks_exact(taps * 2).enumerate() {
            for (tap, value) in run.as_chunks::<2>().0.iter().enumerate() {
                into[(tap * c_in + c) * 2..][..2].copy_from_slice(value);
            }
        }
    }
    out
}

/// The file at `path` read into a buffer of its own.
fn read(
    device: &Context,
    path: &Path,
    artifact: &Artifact,
    weights: BTreeMap<String, Laid>,
) -> Result<Net> {
    let bytes = extent(&weights);
    let mut buffer = Buffer::zeroed(device, bytes)?;
    let cores = usize::try_from(crate::chip::perf_cores())
        .unwrap_or(1)
        .max(1);
    let (mut as_stored, mut turned) = (Vec::new(), Vec::new());
    for (name, laid) in &weights {
        match laid.layout {
            ParamLayout::ConvTapsMajor { c_in, taps } if taps > 1 => {
                turned.push((name, laid.at, c_in as usize, taps as usize));
            }
            _ => {
                let located = artifact.locate(name)?;
                as_stored.push((laid.at, located.at + located.plane.offset, laid.bytes));
            }
        }
    }
    let file = std::fs::File::open(path)
        .map_err(|why| refused(path, format!("cannot be read ({why})")))?;
    buffer.write_from_file(&file, &as_stored, cores)?;
    for run in turned.chunks(cores) {
        let rows: Vec<Result<Vec<u8>>> = std::thread::scope(|scope| {
            let turning: Vec<_> = (run.iter())
                .map(|&(name, _, c_in, taps)| {
                    scope.spawn(move || Ok(taps_first(artifact.plane(name)?, c_in, taps)))
                })
                .collect();
            (turning.into_iter())
                .map(|thread| {
                    thread
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect()
        });
        for (&(_, at, ..), rows) in run.iter().zip(rows) {
            buffer.write(at, &rows?)?;
        }
    }
    Ok(Net { weights, buffer })
}

fn extent(weights: &BTreeMap<String, Laid>) -> u64 {
    (weights.values())
        .map(|laid| laid.at + laid.bytes.next_multiple_of(ALIGN))
        .max()
        .unwrap_or(0)
}

impl Slots {
    /// The bytes the files read take.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.nets.values().map(|net| net.buffer.bytes()).sum()
    }

    /// Whether the weight `name` of `trace` is in a slot laid from no file.
    #[must_use]
    pub fn vacant(&self, param: &poem_ir::Param) -> bool {
        let laid = |slot: &String| {
            (param.name.strip_prefix(slot.as_str())).is_some_and(|rest| rest.starts_with('.'))
        };
        param.placement.in_slot()
            && (!self.laid.keys().any(laid) || self.left_out.contains(&param.name))
    }
}

impl Weights {
    /// Lays each slot `fills` names from its file, and no other: whether any
    /// file was read. No fire is in flight: the caller waited for them. One
    /// refused for what it names leaves the slots as they were; one that fails
    /// on the device or the file leaves those it lays empty.
    pub fn lay(
        &mut self,
        device: &Context,
        handles: &Handles,
        trace: &Trace,
        fills: &[Fill],
    ) -> Result<bool> {
        let mut laid = BTreeMap::new();
        for fill in fills {
            let stamp = Stamp::of(&fill.artifact)?;
            if laid.insert(fill.slot.clone(), stamp).is_some() {
                let why = format!("is not the only one asked for in `{}`", fill.slot);
                return Err(refused(&fill.artifact, why));
            }
        }
        if laid == self.slots.laid {
            return Ok(false);
        }

        // All that can be refused is, before a slot changes.
        let mut opened: BTreeMap<Stamp, (Artifact, BTreeMap<String, Laid>)> = BTreeMap::new();
        for (slot, stamp) in &laid {
            let path = &stamp.path;
            let seats = seats(trace, slot, holds_part(trace, slot, path))?;
            if seats.is_empty() {
                let why = format!("is asked for in `{slot}`, which this model has no slot of");
                return Err(refused(path, why));
            }
            let read = (self.slots.nets.get(stamp).map(|net| &net.weights))
                .or_else(|| opened.get(stamp).map(|(_, seats)| seats));
            match read {
                Some(read) if *read == seats => {}
                Some(_) => {
                    let why = format!("is asked for in `{slot}` and in a slot of another shape");
                    return Err(refused(path, why));
                }
                None => {
                    let checked = self.slots.checked.contains(stamp);
                    let artifact = open(path, &seats, checked)?;
                    self.slots.checked.insert(stamp.clone());
                    opened.insert(stamp.clone(), (artifact, seats));
                }
            }
        }
        let gone: BTreeSet<Stamp> = (self.slots.nets.keys())
            .filter(|held| !laid.values().any(|stamp| stamp == *held))
            .cloned()
            .collect();
        let freed: u64 = (gone.iter())
            .map(|stamp| self.slots.nets[stamp].buffer.bytes())
            .sum();
        let need: u64 = opened.values().map(|(_, seats)| extent(seats)).sum();
        let have = (device.working_set()).saturating_sub(device.allocated().saturating_sub(freed));
        if need > have {
            return Err(Fault::DoesNotFit {
                needed: need,
                room: have,
                why: "the files asked for in the model's slots".into(),
            });
        }

        // (a fire's own handles, which the last left, bind the weights too)
        if handles.sealed() > 0 {
            handles.rewind();
        }
        let nowhere = Buffer::zeroed(device, 0)?;
        self.slots.left_out.clear();
        for slot in std::mem::take(&mut self.slots.laid).into_keys() {
            for param in of_slot(trace, &slot).into_values() {
                handles.rebind(self.handle(trace, param)?, &nowhere)?;
            }
        }
        for stamp in gone {
            if let Some(net) = self.slots.nets.remove(&stamp) {
                device.hold_resident([net.buffer.slab()], false)?;
            }
        }
        let computed = !opened.is_empty();
        for (stamp, (artifact, seats)) in opened {
            let net = read(device, &stamp.path, &artifact, seats)?;
            device.hold_resident([net.buffer.slab()], true)?;
            self.slots.nets.insert(stamp, net);
        }
        for (slot, stamp) in laid {
            let net = &self.slots.nets[&stamp];
            for (name, param) in of_slot(trace, &slot) {
                let Some(&Laid { at, .. }) = net.weights.get(name) else {
                    (self.slots.left_out).insert(trace.params[param].name.clone());
                    continue;
                };
                handles.rebind_at(self.handle(trace, param)?, &net.buffer, at)?;
            }
            self.slots.laid.insert(slot, stamp);
        }
        Ok(computed)
    }

    /// The handle the slot's weight `param` is read by.
    fn handle(&self, trace: &Trace, param: usize) -> Result<u32> {
        match self.table().0.get(param).copied().flatten() {
            Some(WeightRow::Dense(plane)) => Ok(plane.buf),
            _ => Err(Fault::Param {
                name: trace.params[param].name.clone(),
                why: "is a slot's and is read as codes: a slot's weights are plain",
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_convolution_is_laid_taps_first() {
        // Two rows of two channels of three taps.
        let stored: Vec<u8> = (0..12u8).flat_map(|at| [at, 0]).collect();
        let laid: Vec<u8> = taps_first(&stored, 2, 3).into_iter().step_by(2).collect();
        assert_eq!(laid, [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]);
    }
}

//! The windows a load reads the serving file's planes through, all held
//! resident. A plane whose weight is read from elsewhere for now (one with
//! LoRAs merged, [`crate::merged`]) is let go of: the windows are cut again
//! around the others, so its pages are the page cache's to drop, and it is
//! read back from the file when it is asked for.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::SystemTime;

use crate::device::{Binding, Buffer, Context, Handles};
use crate::error::{Fault, Result};
use crate::mapping::{self, Cut, Mapping};

/// Where a plane lies in the serving file: its first byte and its bytes.
pub(crate) type Span = (u64, u64);

#[derive(Debug)]
pub(crate) struct Windows {
    map: Arc<Mapping>,
    /// The file as the load found it: one written over since holds other
    /// weights than the load checked.
    modified: Option<SystemTime>,
    /// The cuts the load made, and those the planes are read through now.
    whole: Vec<Cut>,
    cuts: Vec<Cut>,
    buffers: Vec<Buffer>,
    /// The planes kept out of every window (`Weights::filed`).
    apart: Vec<Span>,
    /// Every handle the load bound in a window, and its plane: noted when
    /// the first is let go of, before one points elsewhere.
    homes: BTreeMap<u32, Span>,
    gone: BTreeSet<u32>,
}

/// Windows cut around the planes but those of the handles `gone`, which
/// nothing reads yet ([`Windows::turn`]).
pub(crate) struct Recut {
    cuts: Vec<Cut>,
    buffers: Vec<Buffer>,
    gone: BTreeSet<u32>,
}

fn bytes(buffers: &[Buffer]) -> u64 {
    buffers.iter().map(Buffer::bytes).sum()
}

impl Recut {
    pub(crate) fn bytes(&self) -> u64 {
        bytes(&self.buffers)
    }
}

impl Windows {
    pub(crate) fn of(
        map: Arc<Mapping>,
        cuts: Vec<Cut>,
        buffers: Vec<Buffer>,
        apart: Vec<Span>,
    ) -> Windows {
        Windows {
            modified: modified(&map),
            map,
            whole: cuts.clone(),
            cuts,
            buffers,
            apart,
            homes: BTreeMap::new(),
            gone: BTreeSet::new(),
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.buffers.len()
    }

    pub(crate) fn bytes(&self) -> u64 {
        bytes(&self.buffers)
    }

    pub(crate) fn file(&self) -> &std::fs::File {
        self.map.file()
    }

    /// Notes the plane of every handle of `handles` that lies in a window.
    /// No fire's own handles are among them.
    pub(crate) fn note(&mut self, handles: &Handles) {
        if !self.homes.is_empty() {
            return;
        }
        let ids: BTreeMap<u64, usize> = (self.buffers.iter().enumerate())
            .map(|(at, buffer)| (crate::device::alloc::slab_id(buffer.slab()), at))
            .collect();
        for handle in 0..handles.len() as u32 {
            let Some(binding) = handles.get(handle) else {
                continue;
            };
            if let Some(&at) = ids.get(&crate::device::alloc::slab_id(binding.slab())) {
                let from = self.cuts[at].base() as u64 + binding.offset();
                self.homes.insert(handle, (from, binding.len()));
            }
        }
    }

    /// Where `handle`'s plane lies in the file; `None` for one the load holds
    /// in memory of its own.
    pub(crate) fn home(&self, handle: u32) -> Option<Span> {
        self.homes.get(&handle).copied()
    }

    /// Refuses a file that is no longer the one the load read: what would be
    /// read back from it is not the model.
    pub(crate) fn unchanged(&self) -> Result<()> {
        if self.map.backing() == Some(self.map.len()) && modified(&self.map) == self.modified {
            return Ok(());
        }
        Err(Fault::Mapped {
            step: "read back",
            what: self.map.path().display().to_string(),
            why: "the file was written over, or cannot be reached, since the model was \
                  loaded: load the model again"
                .into(),
        })
    }

    /// The windows without the planes of `gone`, all of them noted.
    pub(crate) fn recut(&self, device: &Context, gone: BTreeSet<u32>) -> Result<Recut> {
        let cuts = if gone.is_empty() {
            self.whole.clone()
        } else {
            let (mut bound, mut apart) = (Vec::new(), self.apart.clone());
            for (handle, &(from, len)) in &self.homes {
                if gone.contains(handle) {
                    apart.push((from, len));
                } else {
                    bound.push(("a plane", from, len.max(1)));
                }
            }
            if bound.is_empty() {
                Vec::new()
            } else {
                mapping::cut(
                    &self.map,
                    mapping::ceiling(device.max_buffer()),
                    &bound,
                    &apart,
                )?
            }
        };
        let buffers = (cuts.iter())
            .map(|&cut| Buffer::window(device, Arc::clone(&self.map), cut))
            .collect::<Result<_>>()?;
        Ok(Recut {
            cuts,
            buffers,
            gone,
        })
    }

    /// Reads the planes through `next` from now on, and lets go of the
    /// windows before it. The handles of the planes it leaves out are the
    /// caller's to point: at none of these windows. `between` runs once
    /// nothing reads the planes from elsewhere and before they are read back
    /// in: what held them is room for them.
    pub(crate) fn turn(
        &mut self,
        device: &Context,
        handles: &Handles,
        next: Recut,
        between: impl FnOnce(),
    ) -> Result<()> {
        for (&handle, &(from, len)) in &self.homes {
            if next.gone.contains(&handle) {
                continue;
            }
            let seat = (next.cuts.iter())
                .rposition(|cut| cut.holds(from, len))
                .and_then(|at| Some((at, next.cuts[at].view(from)?)));
            let Some((at, view)) = seat else {
                return Err(Fault::Unbound {
                    what: format!("a window over the {len} bytes at {from} of the serving file"),
                });
            };
            handles.point(handle, Binding::cut(&next.buffers[at], view, len))?;
        }
        let back: Vec<(&str, u64, u64)> = (self.gone.difference(&next.gone))
            .filter_map(|handle| self.homes.get(handle))
            .map(|&(from, len)| ("a plane", from, len))
            .collect();
        device.hold_resident(self.buffers.iter().map(Buffer::slab), false)?;
        self.cuts = next.cuts;
        self.buffers = next.buffers;
        self.gone = next.gone;
        between();
        // Read in by as many threads as read fastest, not by the one that
        // wires the windows.
        if !back.is_empty() {
            mapping::prefault(&self.map, &back);
        }
        device.hold_resident(self.buffers.iter().map(Buffer::slab), true)?;
        Ok(())
    }
}

fn modified(map: &Mapping) -> Option<SystemTime> {
    map.file().metadata().ok()?.modified().ok()
}

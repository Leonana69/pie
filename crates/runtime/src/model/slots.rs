//! What the model's slots (`program(..., slots = ...)`) are laid from, a
//! process at a time (`forward.lay`): files of the folder the configuration
//! names (`[slots]`). Every process reads the one copy of a slot, so one takes a
//! [`Lease`] of the set it asks for: those of one set run together, and one of
//! another waits until they are done. A process that asks for none waits for
//! nobody: no lane of its reads a slot.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use anyhow::Result;
use checkpoint::file::serve::{Pointers, SlotPointer, is_artifact};

use crate::scheduler::worker::HostKvOp;
use crate::store::kv::hash::Hash256;

static DIR: crate::slot::Slot<PathBuf> = crate::slot::Slot::new();

static SLOTS: Slots = Slots::new();

/// Reads the files of slots from `dir`, or from nowhere.
pub fn serve(dir: Option<PathBuf>) {
    match dir {
        Some(dir) => DIR.replace(dir),
        None => DIR.clear(),
    }
}

/// The next boot holds none of this one's.
pub(crate) fn reset() {
    DIR.clear();
    *SLOTS.held.lock().unwrap() = Held::new();
}

/// What a file of a slot of `kind` is called.
fn said(kind: &str) -> &str {
    match kind {
        "control" => "ControlNet",
        "look" => "IP-Adapter",
        "upscaler" => "upscaler",
        "vaes" => "VAE",
        other => other,
    }
}

/// One slot a process asks for.
#[derive(Debug, Clone)]
pub(crate) struct Asked {
    pub slot: String,
    /// The file's name in the folder, without its extension.
    pub name: String,
    /// The kind of input it is given, of those the file reads.
    pub reads: Option<String>,
}

/// A file as it was when asked for: one written over since is another.
#[derive(Debug, Clone, PartialEq)]
struct One {
    slot: String,
    name: String,
    file: PathBuf,
    bytes: u64,
    modified: Option<SystemTime>,
}

/// What the slots are laid from, in the slots' order; of none, they are empty.
#[derive(Debug, Clone, Default, PartialEq)]
struct Set(Vec<One>);

impl Set {
    /// What `asked` names as the folder `dir` holds it now, for the model whose
    /// .poem is `model`.
    fn of(dir: &Path, model: Option<&str>, asked: &[Asked]) -> Result<Set, String> {
        let files = files(dir, model);
        let mut set: Vec<One> = Vec::with_capacity(asked.len());
        for Asked { slot, name, reads } in asked {
            let kind = slot.split('.').next().unwrap_or(slot);
            if set.iter().any(|one| one.slot == *slot) {
                return Err(format!("`{slot}` is asked to hold two {}s", said(kind)));
            }
            // (looked up among the names there are, never as a path)
            let (_, file, held) = (files.iter())
                .find(|(held, _, at)| held == name && at.kind == kind)
                .ok_or_else(|| no_such(kind, name, &files))?;
            if let Some(why) = misread(said(kind), name, &held.reads, reads.as_deref()) {
                return Err(why);
            }
            let stat = std::fs::metadata(file)
                .map_err(|why| format!("the {} `{name}` cannot be read: {why}", said(kind)))?;
            set.push(One {
                slot: slot.clone(),
                name: name.clone(),
                file: file.clone(),
                bytes: stat.len(),
                modified: stat.modified().ok(),
            });
        }
        set.sort_by(|a, b| a.slot.cmp(&b.slot));
        Ok(Set(set))
    }

    /// What tells rows computed under this set from another's.
    fn identity(&self) -> Hash256 {
        let mut hasher = blake3::Hasher::new_derive_key("pie slots v1");
        for one in &self.0 {
            let since = (one.modified)
                .and_then(|at| at.duration_since(SystemTime::UNIX_EPOCH).ok())
                .map_or(0, |since| since.as_nanos());
            for field in [
                one.slot.as_bytes(),
                one.file.as_os_str().as_encoded_bytes(),
                &one.bytes.to_le_bytes(),
                &since.to_le_bytes(),
            ] {
                hasher.update(&(field.len() as u64).to_le_bytes());
                hasher.update(field);
            }
        }
        hasher.finalize().into()
    }

    /// `why` an engine refused this set, each file by the name its request
    /// knows it by.
    fn named(&self, why: &str) -> String {
        self.0.iter().fold(why.to_string(), |why, one| {
            let kind = one.slot.split('.').next().unwrap_or(&one.slot);
            let file = format!("the file {}", one.file.display());
            why.replace(&file, &format!("the {} `{}`", said(kind), one.name))
        })
    }
}

/// The files of slots in `dir` that the model of `model` is laid from, by name:
/// none where it cannot be read.
fn files(dir: &Path, model: Option<&str>) -> Vec<(String, PathBuf, SlotPointer)> {
    let mut files: Vec<_> = (std::fs::read_dir(dir).into_iter().flatten().flatten())
        .filter_map(|entry| {
            let file = entry.path();
            let name = file.file_stem()?.to_str()?.to_string();
            if file.extension()? != "zt" || !is_artifact(&file) {
                return None;
            }
            let Pointers { poem, slot, .. } = Pointers::of(&file).ok()?;
            let own = poem.is_none_or(|of| Some(of.file.as_str()) == model);
            Some((name, file, slot.filter(|_| own)?))
        })
        .collect();
    files.sort_by(|(a, ..), (b, ..)| a.cmp(b));
    files
}

fn no_such(kind: &str, name: &str, files: &[(String, PathBuf, SlotPointer)]) -> String {
    let held: Vec<String> = (files.iter())
        .filter(|(_, _, slot)| slot.kind == kind)
        .map(|(name, ..)| format!("`{name}`"))
        .collect();
    let said = said(kind);
    if held.is_empty() {
        return format!("no {said} `{name}`: the server's folder holds none for this model");
    }
    format!(
        "no {said} `{name}` for this model: the server's folder holds {}",
        held.join(", ")
    )
}

/// Why the file `name`, a `said`, is not given an input of the kind `asked`,
/// where it reads those of `reads`; `None` where it is.
fn misread(said: &str, name: &str, reads: &[String], asked: Option<&str>) -> Option<String> {
    let held = || {
        let held: Vec<_> = reads.iter().map(|kind| format!("`{kind}`")).collect();
        held.join(", ")
    };
    match asked {
        None if reads.is_empty() => None,
        Some(kind) if reads.iter().any(|held| held == kind) => None,
        Some(kind) if reads.is_empty() => Some(format!(
            "the {said} `{name}` reads one kind of picture, the one it was made for: give it no \
             `kind` (`{kind}`)"
        )),
        Some(kind) => Some(format!(
            "the {said} `{name}` reads no `{kind}`: its kinds are {}",
            held()
        )),
        None => Some(format!(
            "the {said} `{name}` reads many kinds of picture: say which its picture is (`kind`), \
             one of {}",
            held()
        )),
    }
}

/// What the engines' slots are laid from, and how many processes read it.
struct Held {
    /// `None` while they are laid, and after a laying that failed or was let
    /// go of.
    set: Option<Set>,
    leases: usize,
}

impl Held {
    const fn new() -> Held {
        Held {
            set: Some(Set(Vec::new())),
            leases: 0,
        }
    }
}

struct Slots {
    held: Mutex<Held>,
    /// Held by the first in line, those behind it in the order they came.
    turn: tokio::sync::Mutex<()>,
    /// Told as the last lease of a set is given back.
    free: tokio::sync::Notify,
}

/// A process's hold on the set it reads: no other is laid until it drops. The
/// fires it sent are ahead of whatever is laid next.
pub(crate) struct Lease {
    of: &'static Slots,
    identity: Hash256,
}

impl Lease {
    pub(crate) fn identity(&self) -> Hash256 {
        self.identity
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut held = self.of.held.lock().unwrap();
        held.leases -= 1;
        if held.leases == 0 {
            self.of.free.notify_one();
        }
    }
}

impl Slots {
    const fn new() -> Slots {
        Slots {
            held: Mutex::new(Held::new()),
            turn: tokio::sync::Mutex::const_new(()),
            free: tokio::sync::Notify::const_new(),
        }
    }

    /// The slots holding `set`: at once where they do and nobody waits for
    /// another, else once those before have had theirs and every reader is
    /// done, `lay` then laying it.
    async fn lease<F: Future<Output = Result<()>>>(
        &'static self,
        set: Set,
        lay: impl FnOnce(Set) -> F,
    ) -> Result<Lease> {
        let identity = set.identity();
        // (made once it is counted: its drop counts it off)
        let counted = || Lease { of: self, identity };
        let _turn = self.turn.lock().await;
        loop {
            {
                let mut held = self.held.lock().unwrap();
                if held.set.as_ref() == Some(&set) {
                    held.leases += 1;
                    return Ok(counted());
                }
                if held.leases == 0 {
                    // Let go of from here on, or refused, what the slots hold
                    // is unknown: the next lease lays its own.
                    held.set = None;
                    break;
                }
            }
            self.free.notified().await;
        }
        lay(set.clone()).await?;
        let mut held = self.held.lock().unwrap();
        held.set = Some(set);
        held.leases = 1;
        Ok(counted())
    }

    /// Empties the slots where nobody reads them or is about to.
    async fn empty<F: Future<Output = Result<()>>>(
        &'static self,
        lay: impl FnOnce(Set) -> F,
    ) -> Result<()> {
        let Ok(_turn) = self.turn.try_lock() else {
            return Ok(());
        };
        {
            let mut held = self.held.lock().unwrap();
            if held.leases > 0 || held.set.as_ref().is_some_and(|set| set.0.is_empty()) {
                return Ok(());
            }
            held.set = None;
        }
        lay(Set::default()).await?;
        self.held.lock().unwrap().set = Some(Set::default());
        Ok(())
    }
}

/// `set` in every engine's slots.
async fn lay(set: Set) -> Result<()> {
    let fills: Vec<_> = (set.0.iter())
        .map(|one| ::engine::Fill {
            slot: one.slot.clone(),
            artifact: one.file.clone(),
        })
        .collect();
    for engine in crate::scheduler::schedulers() {
        let laid = engine.host_kv(HostKvOp::Lay(fills.clone())).await;
        let Err(why) = laid else { continue };
        let why = match why.downcast_ref::<::engine::Error>() {
            Some(::engine::Error::Unsupported { engine, .. }) => {
                format!("the {engine} engine lays nothing in a model's slots")
            }
            Some(::engine::Error::Invalid(why)) => set.named(why),
            Some(&::engine::Error::DoesNotFit { needed, room, .. }) => {
                let gb = |bytes: u64| bytes as f64 / 1e9;
                format!(
                    "[never_fits] what is asked for beside the model takes {:.1} GB, and the \
                     device has room for {:.1} GB",
                    gb(needed),
                    gb(room)
                )
            }
            _ => return Err(why),
        };
        anyhow::bail!("{why}");
    }
    Ok(())
}

/// The model's slots laid as `asked`, for as long as the lease is held; none
/// where nothing is asked for.
///
/// # Errors
///
/// What the request is to change, in words for its client, or what an engine
/// refused.
pub(crate) async fn laid(asked: Vec<Asked>) -> Result<Option<Lease>, String> {
    if asked.is_empty() {
        let emptied = SLOTS.empty(lay).await;
        return emptied.map(|()| None).map_err(|why| format!("{why:#}"));
    }
    let dir = DIR.get().ok_or(
        "this server holds no files for the model's slots: its configuration names no folder of \
         them (`[slots] folder`)",
    )?;
    let set = crate::rt::spawn_blocking(move || {
        let served = crate::catalog::served_program();
        let model = served.as_ref().map(|it| it.program().program.entry());
        Set::of(&dir, model, &asked)
    });
    let set = (set.await).map_err(|why| format!("reading the files asked for: {why}"))??;
    let lease = SLOTS.lease(set, lay).await;
    lease.map(Some).map_err(|why| format!("{why:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn set(names: &[&str]) -> Set {
        let one = |name: &&str| One {
            slot: format!("control.{name}"),
            name: (*name).to_string(),
            file: PathBuf::from(format!("/nets/{name}.zt")),
            bytes: 1,
            modified: None,
        };
        Set(names.iter().map(one).collect())
    }

    fn slots() -> &'static Slots {
        Box::leak(Box::new(Slots::new()))
    }

    /// Lets every task that can run do so.
    async fn settle() {
        for _ in 0..32 {
            tokio::task::yield_now().await;
        }
    }

    /// A lease of `names`, its laying counted in `laid`.
    async fn leased(
        slots: &'static Slots,
        names: &'static [&'static str],
        laid: &Arc<AtomicUsize>,
    ) -> Result<Lease> {
        let laid = laid.clone();
        slots
            .lease(set(names), |_| async move {
                laid.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
            .await
    }

    #[tokio::test]
    async fn one_set_is_shared_and_another_waits_for_every_reader() {
        let (slots, laid) = (slots(), Arc::default());
        let first = leased(slots, &["a"], &laid).await.unwrap();
        let second = leased(slots, &["a"], &laid).await.unwrap();
        assert_eq!(laid.load(Ordering::SeqCst), 1);
        let count = laid.clone();
        let other = tokio::spawn(async move { leased(slots, &["b"], &count).await.unwrap() });
        settle().await;
        drop(first);
        settle().await;
        assert!(!other.is_finished(), "one still reads the first");
        // One that reads what the slots hold comes after the one in line.
        let count = laid.clone();
        let late = tokio::spawn(async move { leased(slots, &["a"], &count).await.unwrap() });
        settle().await;
        assert!(!late.is_finished());
        drop(second);
        let other = other.await.unwrap();
        settle().await;
        assert!(!late.is_finished());
        drop(other);
        drop(late.await.unwrap());
        assert_eq!(laid.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn one_that_leaves_the_line_holds_up_nobody() {
        let (slots, laid) = (slots(), Arc::default());
        let first = leased(slots, &["a"], &laid).await.unwrap();
        let count = laid.clone();
        let gone = tokio::spawn(async move { leased(slots, &["b"], &count).await.is_ok() });
        settle().await;
        gone.abort();
        assert!(gone.await.is_err());
        // The slots still hold what the first reads.
        let second = leased(slots, &["a"], &laid).await.unwrap();
        drop((first, second));
        assert_eq!(laid.load(Ordering::SeqCst), 1);
        drop(leased(slots, &["b"], &laid).await.unwrap());
    }

    #[tokio::test]
    async fn what_a_laying_let_go_of_or_refused_left_is_taken_for_no_set() {
        let (slots, laid) = (slots(), Arc::default());
        drop(leased(slots, &["a"], &laid).await.unwrap());
        let refused = (slots.lease(set(&["b"]), |_| async { anyhow::bail!("no") })).await;
        assert!(refused.is_err());
        drop(leased(slots, &["a"], &laid).await.unwrap());
        assert_eq!(laid.load(Ordering::SeqCst), 2, "laid again");
        let cut = tokio::spawn(async move {
            (slots.lease(set(&["b"]), |_| std::future::pending()))
                .await
                .is_ok()
        });
        settle().await;
        cut.abort();
        assert!(cut.await.is_err());
        drop(leased(slots, &["a"], &laid).await.unwrap());
        assert_eq!(laid.load(Ordering::SeqCst), 3, "and again");
    }

    #[tokio::test]
    async fn they_are_emptied_once_nobody_reads_them() {
        let (slots, laid) = (slots(), Arc::default());
        let emptied = Arc::new(AtomicUsize::new(0));
        let empty = async || {
            let count = emptied.clone();
            let lay = |set: Set| async move {
                assert!(set.0.is_empty());
                count.fetch_add(1, Ordering::SeqCst);
                Ok(())
            };
            slots.empty(lay).await.unwrap();
            emptied.load(Ordering::SeqCst)
        };
        assert_eq!(empty().await, 0, "they are empty");
        let first = leased(slots, &["a"], &laid).await.unwrap();
        assert_eq!(empty().await, 0, "one reads them");
        drop(first);
        assert_eq!(empty().await, 1);
        assert_eq!(empty().await, 1);
    }

    #[test]
    fn a_set_is_what_the_folder_holds_for_the_model_when_asked() {
        let dir = tempfile::tempdir().unwrap();
        let laid = |name: &str, kind: &str, model: Option<&str>, reads: &[&str]| {
            let pointers = Pointers {
                poem: model.map(|file| checkpoint::file::serve::PoemPointer {
                    file: file.to_string(),
                    args: Vec::new(),
                }),
                slot: Some(SlotPointer {
                    kind: kind.to_string(),
                    reads: reads.iter().map(ToString::to_string).collect(),
                }),
                driver: None,
            };
            let object =
                checkpoint::file::emit::Object::leaf("w", vec![1], ztensor::Leaf::U8, b"x");
            checkpoint::file::emit::write(
                &dir.path().join(format!("{name}.zt")),
                &checkpoint::layout::Records::canonical(),
                &pointers,
                4096,
                &[object],
                |_, _, _| Ok(()),
            )
            .unwrap();
        };
        laid("lines", "control", Some("sdxl.poem"), &[]);
        laid("union", "control", Some("sdxl.poem"), &["pose", "depth"]);
        laid("other", "control", Some("sd15.poem"), &[]);
        laid("large", "upscaler", None, &[]);
        std::fs::write(dir.path().join("note.zt"), b"no artifact").unwrap();
        let of = |asked: &[(&str, &str, Option<&str>)]| {
            let asked: Vec<_> = (asked.iter())
                .map(|(slot, name, reads)| Asked {
                    slot: slot.to_string(),
                    name: name.to_string(),
                    reads: reads.map(str::to_string),
                })
                .collect();
            Set::of(dir.path(), Some("sdxl.poem"), &asked)
        };
        let both = [
            ("control.1", "lines", None),
            ("control.0", "union", Some("pose")),
        ];
        let held = of(&both).unwrap();
        assert_eq!(held.0[0].name, "union");
        let turned = of(&[both[1], both[0]]).unwrap();
        assert_eq!((&held, held.identity()), (&turned, turned.identity()));
        assert_ne!(held.identity(), of(&both[..1]).unwrap().identity());
        assert!(of(&[("upscaler.deep", "large", None)]).is_ok());
        for (slot, name, reads, why) in [
            ("control.0", "other", None, "holds `lines`, `union`"),
            ("control.0", "large", None, "no ControlNet `large`"),
            ("control.0", "note", None, "no ControlNet `note`"),
            ("look.0", "lines", None, "holds none for this model"),
            ("control.0", "lines", Some("pose"), "give it no `kind`"),
            ("control.0", "union", None, "one of `pose`, `depth`"),
            ("control.0", "union", Some("seg"), "reads no `seg`"),
        ] {
            let said = of(&[(slot, name, reads)]).unwrap_err();
            assert!(said.contains(why), "{said}");
        }
        let twice = of(&[("control.0", "lines", None), ("control.0", "lines", None)]);
        assert!(twice.unwrap_err().contains("two ControlNets"));
        let refused = format!("the file {} is damaged", held.0[1].file.display());
        assert_eq!(held.named(&refused), "the ControlNet `lines` is damaged");
    }
}

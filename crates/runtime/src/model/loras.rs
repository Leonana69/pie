//! The LoRAs merged into the model's weights, chosen a process at a time
//! (`loras.merge`). An engine's weights hold one set at once and every lane
//! reads them, so a process takes a [`Lease`] of the set it reads before it is
//! seated, and gives it back once torn down: those that read one set run
//! together, and one that reads another waits until they are all done. Under
//! `[runtime] loras_dir` alone; without, the weights are the checkpoint's
//! throughout and nothing here is asked.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use anyhow::Result;

use crate::store::kv::hash::Hash256;

/// A LoRA's file name's extension: its name is what comes before it.
const EXTENSION: &str = "zt";

static DIR: crate::slot::Slot<PathBuf> = crate::slot::Slot::new();

static WEIGHTS: Weights = Weights::new();

/// Reads LoRAs from `dir` (`[runtime] loras_dir`), `None` for no such folder.
pub(crate) fn set_dir(dir: Option<PathBuf>) {
    match dir {
        Some(dir) => DIR.replace(dir),
        None => DIR.clear(),
    }
}

/// Whether a folder of LoRAs is read: processes may read different weights.
pub(crate) fn served() -> bool {
    DIR.get().is_some()
}

/// The next boot's weights are its own checkpoint's.
pub(crate) fn reset() {
    DIR.clear();
    *WEIGHTS.held.lock().unwrap() = Held::new();
}

/// One LoRA of a set: its name, the file it was when asked for, and how
/// strongly it is added.
#[derive(Debug, Clone, PartialEq)]
struct One {
    name: String,
    file: PathBuf,
    bytes: u64,
    modified: Option<SystemTime>,
    strength: f32,
}

/// The LoRAs a process reads the weights with, by name, so that one set asked
/// for in two orders is one; none, the checkpoint's own.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Set(Vec<One>);

impl Set {
    /// The set `asked` names, `(name, strength)` each, as the folder holds
    /// them now: a file laid there since the boot is found.
    ///
    /// # Errors
    ///
    /// What the request is to change, in words for its client.
    pub(crate) fn asked(asked: &[(String, f32)]) -> Result<Set, String> {
        if asked.is_empty() {
            return Ok(Set::default());
        }
        let dir = DIR.get().ok_or(
            "this server reads no LoRAs: its config names no folder of them (`[runtime] \
             loras_dir`)",
        )?;
        Set::among(&dir, asked)
    }

    fn among(dir: &Path, asked: &[(String, f32)]) -> Result<Set, String> {
        let files = files(dir);
        let mut set: Vec<One> = Vec::with_capacity(asked.len());
        for (name, strength) in asked {
            if !strength.is_finite() {
                return Err(format!(
                    "the LoRA `{name}` is asked for at no finite weight"
                ));
            }
            if set.iter().any(|one| one.name == *name) {
                return Err(format!("the LoRA `{name}` is named twice"));
            }
            // (looked up among the names there are, never as a path)
            let file = (files.iter().find(|(held, _)| held == name))
                .map(|(_, file)| file)
                .filter(|file| is_lora(file))
                .ok_or_else(|| no_such(name, &files))?;
            let stat = std::fs::metadata(file)
                .map_err(|why| format!("the LoRA `{name}` cannot be read: {why}"))?;
            set.push(One {
                name: name.clone(),
                file: file.clone(),
                bytes: stat.len(),
                modified: stat.modified().ok(),
                strength: *strength,
            });
        }
        // (one at no strength adds nothing: the set is that of the others)
        set.retain(|one| one.strength != 0.0);
        set.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Set(set))
    }

    fn merge(&self) -> ::engine::lora::Merge {
        let loras = (self.0.iter())
            .map(|one| ::engine::lora::Lora {
                artifact: one.file.clone(),
                strength: one.strength,
            })
            .collect();
        ::engine::lora::Merge { loras }
    }

    /// What tells the state these weights compute from another set's; `None`
    /// for the checkpoint's own.
    fn key(&self) -> Option<Hash256> {
        if self.0.is_empty() {
            return None;
        }
        let mut seed = Vec::new();
        for one in &self.0 {
            let file = one.file.as_os_str().as_encoded_bytes();
            let since = (one.modified)
                .and_then(|at| at.duration_since(SystemTime::UNIX_EPOCH).ok())
                .map_or(0, |since| since.as_nanos());
            seed.extend_from_slice(&(file.len() as u64).to_le_bytes());
            seed.extend_from_slice(file);
            seed.extend_from_slice(&one.bytes.to_le_bytes());
            seed.extend_from_slice(&since.to_le_bytes());
            seed.extend_from_slice(&one.strength.to_bits().to_le_bytes());
        }
        Some(crate::store::kv::hash::cache_domain(&seed))
    }

    /// `why` an engine refused this set, each LoRA by the name its request
    /// knows it by.
    fn named(&self, why: &str) -> String {
        (self.0.iter()).fold(why.to_string(), |why, one| {
            why.replace(&one.file.display().to_string(), &format!("`{}`", one.name))
        })
    }
}

/// The `.zt` files of `dir` by name; none where it cannot be read.
fn files(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut files: Vec<(String, PathBuf)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let file = entry.ok()?.path();
            let name = file.file_stem()?.to_str()?.to_string();
            (file.extension()? == EXTENSION && file.is_file()).then_some((name, file))
        })
        .collect();
    files.sort();
    files
}

/// Whether the artifact `file` is a LoRA, as `ztensor import` marks one.
fn is_lora(file: &Path) -> bool {
    checkpoint::file::serve::is_artifact(file)
        && checkpoint::file::zt::read_attributes(file)
            .is_ok_and(|held| held.contains_key(checkpoint::file::serve::LORA_KEY))
}

fn no_such(name: &str, files: &[(String, PathBuf)]) -> String {
    let held: Vec<String> = (files.iter())
        .filter(|(_, file)| is_lora(file))
        .map(|(name, _)| format!("`{name}`"))
        .collect();
    if held.is_empty() {
        return format!("there is no LoRA `{name}`: the server's folder of them holds none");
    }
    format!(
        "there is no LoRA `{name}`: the server's folder holds {}",
        held.join(", ")
    )
}

/// What the engines' weights hold, and how many processes read it.
struct Held {
    /// `None` while a merge runs, and after one that failed or was let go.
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

struct Weights {
    held: Mutex<Held>,
    /// Held by the first in line, those behind it in the order they came.
    turn: tokio::sync::Mutex<()>,
    /// Told as the last lease of a set is given back.
    free: tokio::sync::Notify,
}

/// A process's hold on the set it reads: no other is merged until it drops.
pub(crate) struct Lease(&'static Weights);

impl Drop for Lease {
    fn drop(&mut self) {
        let mut held = self.0.held.lock().unwrap();
        held.leases -= 1;
        if held.leases == 0 {
            self.0.free.notify_one();
        }
    }
}

impl Weights {
    const fn new() -> Weights {
        Weights {
            held: Mutex::new(Held::new()),
            turn: tokio::sync::Mutex::const_new(()),
            free: tokio::sync::Notify::const_new(),
        }
    }

    /// Weights holding `set`: at once where they hold it and nobody waits for
    /// another, else once those before have had theirs and every reader is
    /// done, `lay` then merging it.
    async fn lease<F: Future<Output = Result<()>>>(
        &'static self,
        set: Set,
        lay: impl FnOnce(Set) -> F,
    ) -> Result<Lease> {
        let _turn = self.turn.lock().await;
        loop {
            {
                let mut held = self.held.lock().unwrap();
                if held.set.as_ref() == Some(&set) {
                    held.leases += 1;
                    return Ok(Lease(self));
                }
                if held.leases == 0 {
                    // Let go of from here on, or refused, what the weights
                    // hold is unknown: the next lease merges its own.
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
        Ok(Lease(self))
    }
}

/// `set` in every engine's weights, and the state computed under it keyed
/// apart from any other's.
async fn lay(set: Set) -> Result<()> {
    let key = set.key();
    for engine in crate::scheduler::schedulers() {
        let Err(why) = crate::scheduler::merge_loras(&engine, set.merge()).await else {
            continue;
        };
        match why.downcast_ref::<::engine::Error>() {
            // It merges none, so its weights are the checkpoint's already.
            Some(::engine::Error::Unsupported { .. }) if key.is_none() => {}
            Some(::engine::Error::Unsupported { engine, .. }) => {
                anyhow::bail!("[invalid_request] the {engine} engine merges no LoRA into a model")
            }
            Some(::engine::Error::Invalid(why)) if key.is_some() => {
                anyhow::bail!("[invalid_request] {}", set.named(why))
            }
            Some(&::engine::Error::DoesNotFit { needed, room, .. }) if key.is_some() => {
                let gb = |bytes: u64| bytes as f64 / 1e9;
                anyhow::bail!(
                    "[never_fits] the weights these LoRAs change take {:.1} GB, and the device \
                     has room for {:.1} GB",
                    gb(needed),
                    gb(room)
                )
            }
            _ => return Err(why),
        }
    }
    for stores in crate::store::registry::all_for_model(0) {
        crate::store::registry::with_kv_lock(&stores.kv, "loras-key", |kv| kv.set_loras(key));
    }
    Ok(())
}

/// A lease of `set`; `None` where no folder of LoRAs is read, so that no set
/// but the checkpoint's own is ever merged.
pub(crate) async fn lease(set: Set) -> Result<Option<Lease>> {
    if !served() {
        return Ok(None);
    }
    WEIGHTS.lease(set, lay).await.map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn set(names: &[&str]) -> Set {
        let one = |name: &&str| One {
            name: (*name).to_string(),
            file: PathBuf::from(format!("/loras/{name}.zt")),
            bytes: 1,
            modified: None,
            strength: 1.0,
        };
        Set(names.iter().map(one).collect())
    }

    fn weights() -> &'static Weights {
        Box::leak(Box::new(Weights::new()))
    }

    /// Lets every task that can run do so.
    async fn settle() {
        for _ in 0..32 {
            tokio::task::yield_now().await;
        }
    }

    /// A lease of `names`, its merge counted in `laid`.
    async fn leased(
        weights: &'static Weights,
        names: &'static [&'static str],
        laid: &Arc<AtomicUsize>,
    ) -> Result<Lease> {
        let laid = laid.clone();
        weights
            .lease(set(names), |_| async move {
                laid.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
            .await
    }

    #[tokio::test]
    async fn one_set_is_shared_and_another_waits_for_every_reader() {
        let (weights, laid) = (weights(), Arc::default());
        let first = leased(weights, &[], &laid).await.unwrap();
        let second = leased(weights, &[], &laid).await.unwrap();
        assert_eq!(laid.load(Ordering::SeqCst), 0, "the checkpoint's own");
        let count = laid.clone();
        let other = tokio::spawn(async move { leased(weights, &["a"], &count).await.unwrap() });
        settle().await;
        drop(first);
        settle().await;
        assert!(!other.is_finished(), "one still reads the checkpoint's own");
        // One that reads what the weights hold comes after the one in line.
        let count = laid.clone();
        let late = tokio::spawn(async move { leased(weights, &[], &count).await.unwrap() });
        settle().await;
        assert!(!late.is_finished());
        drop(second);
        let other = other.await.unwrap();
        settle().await;
        assert!(!late.is_finished());
        drop(other);
        drop(late.await.unwrap());
        assert_eq!(laid.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn one_that_leaves_the_line_holds_up_nobody() {
        let (weights, laid) = (weights(), Arc::default());
        let first = leased(weights, &[], &laid).await.unwrap();
        let count = laid.clone();
        let gone = tokio::spawn(async move { leased(weights, &["a"], &count).await.is_ok() });
        settle().await;
        gone.abort();
        assert!(gone.await.is_err());
        // The weights still hold what the first reads: no merge.
        let second = leased(weights, &[], &laid).await.unwrap();
        drop((first, second));
        assert_eq!(laid.load(Ordering::SeqCst), 0);
        drop(leased(weights, &["b"], &laid).await.unwrap());
    }

    #[tokio::test]
    async fn what_a_merge_let_go_of_or_refused_left_is_taken_for_no_set() {
        let (weights, laid) = (weights(), Arc::default());
        let refused = (weights.lease(set(&["a"]), |_| async { anyhow::bail!("no") })).await;
        assert!(refused.is_err());
        drop(leased(weights, &[], &laid).await.unwrap());
        assert_eq!(laid.load(Ordering::SeqCst), 1, "its own laid again");
        let cut = tokio::spawn(async move {
            (weights.lease(set(&["a"]), |_| std::future::pending()))
                .await
                .is_ok()
        });
        settle().await;
        cut.abort();
        assert!(cut.await.is_err());
        drop(leased(weights, &[], &laid).await.unwrap());
        assert_eq!(laid.load(Ordering::SeqCst), 2, "and again");
    }

    #[test]
    fn a_set_is_what_the_folder_holds_when_asked() {
        let dir = std::env::temp_dir().join(format!("pie-loras-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let lora = |name: &str, marked: bool| {
            let mut says = std::collections::BTreeMap::new();
            if marked {
                let key = checkpoint::file::serve::LORA_KEY;
                says.insert(key.to_string(), "sdxl".to_string());
            }
            let file = dir.join(format!("{name}.zt"));
            let writer = checkpoint::file::write::Writer::create(&file, &says).unwrap();
            writer.finish().unwrap();
        };
        let of = |asked: &[(&str, f32)]| {
            let asked: Vec<_> = asked.iter().map(|(n, s)| (n.to_string(), *s)).collect();
            Set::among(&dir, &asked)
        };
        assert!(of(&[("ink", 1.0)]).unwrap_err().contains("holds none"));
        lora("model", false);
        lora("ink", true);
        lora("pixel", true);
        assert_eq!(of(&[("ink", 1.0)]).unwrap().0.len(), 1);
        // In either order one set, and what is at no strength is not in it.
        let both = of(&[("ink", 1.0), ("pixel", 0.5)]).unwrap();
        assert_eq!(both, of(&[("pixel", 0.5), ("ink", 1.0)]).unwrap());
        assert_ne!(
            both.key(),
            of(&[("pixel", 1.0), ("ink", 1.0)]).unwrap().key()
        );
        assert_eq!(of(&[("ink", 0.0)]).unwrap(), Set::default());
        assert_eq!(Set::default().key(), None);
        // A model, a path and a name there is none of are refused alike.
        for name in ["model", "../ink", "ink.zt", "", "gone"] {
            let why = of(&[(name, 1.0)]).unwrap_err();
            assert!(
                why.contains("`ink`, `pixel`") && !why.contains("`model`,"),
                "{why}"
            );
        }
        assert!(
            of(&[("ink", 1.0), ("ink", 0.5)])
                .unwrap_err()
                .contains("twice")
        );
        assert!(of(&[("ink", f32::NAN)]).unwrap_err().contains("finite"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

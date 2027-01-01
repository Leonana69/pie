//! A part of a model kept in a file of its own, which others of its family are
//! served with too: their text encoder, or their VAE. An artifact links to it
//! by name and states the digests of what it reads there, so a load refuses
//! any other file in its place.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use checkpoint::contract::ModelContract;
use checkpoint::executor::Progress;
use checkpoint::file::serve::Artifact;
use checkpoint::file::write::{check_copy, of_part, part_path, split};

use crate::import::{Observer, Outcome};

/// A part `--apart NAME[=PATH]` names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartArg {
    /// Its weights are those named `NAME.…`.
    pub name: String,
    /// The file an earlier import wrote it to; none, it is written anew.
    pub path: Option<PathBuf>,
}

impl std::str::FromStr for PartArg {
    type Err = String;

    fn from_str(text: &str) -> Result<PartArg, String> {
        let (name, path) = match text.split_once('=') {
            Some((name, path)) => (name, Some(PathBuf::from(path))),
            None => (text, None),
        };
        let of_a_name = |c: char| c.is_ascii_alphanumeric() || c == '_';
        if name.is_empty() || !name.chars().all(of_a_name) {
            return Err(format!(
                "`{name}` is no part of a model: one is named as its weights begin (`te`)"
            ));
        }
        Ok(PartArg {
            name: name.to_string(),
            path,
        })
    }
}

/// `contract` without the weights of the `parts` that are there already, each
/// checked to hold them by name. Whether they are of the shape and form it reads
/// is told with the rest, once the artifact is written.
pub fn without(contract: &ModelContract, parts: &[PartArg]) -> Result<ModelContract> {
    let mut left = contract.clone();
    for PartArg { name, path } in parts {
        let mine = |weight: &str| of_part(weight, name);
        if !contract.tensors.iter().any(|weight| mine(&weight.name)) {
            bail!("--apart {name}: the model has no weight named `{name}.…`");
        }
        let Some(path) = path else { continue };
        let part = Artifact::open(path).with_context(|| format!("--apart {name}"))?;
        if let Some(other) = part.manifest().objects.keys().find(|weight| !mine(weight)) {
            bail!(
                "--apart {name}: {} holds `{other}`, which is no weight of that part",
                crate::ui::short_path(path)
            );
        }
        let read = (contract.tensors.iter())
            .filter(|weight| mine(&weight.name) && weight.visibility.is_public());
        for weight in read {
            part.locate(&weight.name).map_err(|_| {
                anyhow!(
                    "--apart {name}: {} lacks `{}`, so it is another model's",
                    crate::ui::short_path(path),
                    weight.name
                )
            })?;
        }
        left.tensors.retain(|weight| !mine(&weight.name));
    }
    Ok(left)
}

/// The files of an artifact while it is written: any that did not come to its
/// place is removed.
pub struct Staged(Vec<PathBuf>);

impl Staged {
    /// Of the artifact at `root` and its `parts`, one that is there already
    /// linked to in its place.
    pub fn of(root: &Path, parts: &[PartArg]) -> Result<Staged> {
        let mut staged = Staged(vec![root.to_path_buf()]);
        for PartArg { name, path } in parts {
            let at = part_path(root, name);
            if let Some(path) = path {
                let _ = std::fs::remove_file(&at);
                // (a disk that knows no links holds a copy)
                std::fs::hard_link(path, &at)
                    .or_else(|_| std::fs::copy(path, &at).map(|_| ()))
                    .with_context(|| format!("cannot link to {}", path.display()))?;
            }
            staged.0.push(at);
        }
        Ok(staged)
    }

    /// Moves them to be the artifact at `out` and its `parts`, itself last.
    pub fn publish(self, out: &Path, parts: &[PartArg]) -> Result<()> {
        let places = parts.iter().map(|part| part_path(out, &part.name));
        let moved = self.0[1..].iter().zip(places);
        for (from, to) in moved.chain([(&self.0[0], out.to_path_buf())]) {
            std::fs::rename(from, &to)
                .with_context(|| format!("cannot move artifact into {}", to.display()))?;
        }
        Ok(())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Writes the artifact at `source` as `out`, each of `parts` in a file of its
/// own beside it, and reads that back: it is there only where it holds all the
/// source does. The source stays as it is.
pub fn run(
    source: &Path,
    parts: &[PartArg],
    out: &Path,
    observer: &mut dyn Observer,
) -> Result<Outcome> {
    if let Some(part) = parts.iter().find(|part| part.path.is_some()) {
        bail!(
            "--apart {}: a split writes each part, so it takes no file of one",
            part.name
        );
    }
    let bytes = std::fs::metadata(source)
        .with_context(|| format!("cannot read {}", source.display()))?
        .len();
    if out.exists() {
        bail!("{} is there already", crate::ui::short_path(out));
    }
    let named = out.file_name().unwrap_or_default().to_string_lossy();
    let staging = out.with_file_name(format!(".{named}.{}.partial.zt", std::process::id()));
    let staged = Staged::of(&staging, parts)?;
    let names: Vec<String> = parts.iter().map(|part| part.name.clone()).collect();
    // It is written, then read back.
    let mut told = |done: u64| {
        observer.on_convert_progress(&Progress {
            read_bytes: done.min(2 * bytes),
            total_read_bytes: 2 * bytes,
            finalized: None,
        });
    };
    split(source, &names, &staging, &mut told)
        .and_then(|_| check_copy(source, &staging, |read| told(bytes + read)))
        .map_err(|why| anyhow!("cannot split {}: {why}", source.display()))?;
    observer.on_convert_finish();
    staged.publish(out, parts)?;
    Ok(Outcome::did(format!(
        "split {} into {} and {}",
        crate::ui::short_path(source),
        crate::ui::short_path(out),
        names.join(", ")
    )))
}

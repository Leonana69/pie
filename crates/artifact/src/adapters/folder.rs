//! A folder of adapters a request picks from, several at once and each at a
//! strength of its own: they are read as they are asked for, so one laid in the
//! folder while the model serves is found.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use poem::star::Program;

use super::{Adapter, Fitted, Refused};

/// The rank places are kept at where none is stated: what several wide LoRAs
/// are together.
pub const RANK: u32 = 2048;

/// A folder asked for: where it is, the linear layers its adapters may
/// correct (each whose path ends in one of `linears`, or every one), and the
/// most rank those of one request may have together.
#[derive(Debug, Clone, Copy)]
pub struct Shelf<'a> {
    pub dir: &'a Path,
    pub linears: &'a [String],
    pub rank: u32,
}

/// A folder served beside a model.
#[derive(Debug, Clone)]
pub struct Folder {
    pub(super) dir: PathBuf,
    pub(super) program: Arc<Program>,
    /// The places kept, each by its linear's path, and their ranks.
    pub(super) places: BTreeMap<String, u32>,
}

/// An adapter of the folder as it is now, and how strongly it is added (1: as
/// it was trained).
#[derive(Debug, Clone, PartialEq)]
pub struct Pick {
    name: String,
    path: PathBuf,
    strength: f32,
    /// What its file was when it was picked.
    bytes: u64,
    modified: Option<SystemTime>,
}

impl Folder {
    /// The adapters it holds, by name: a file's without its extension, or a
    /// PEFT folder's own.
    fn held(&self) -> BTreeMap<String, PathBuf> {
        (std::fs::read_dir(&self.dir).into_iter().flatten().flatten())
            .map(|entry| entry.path())
            .filter(|path| match path.is_dir() {
                true => path.join("adapter_config.json").is_file(),
                false => path.extension().is_some_and(|ext| ext == "safetensors"),
            })
            .filter_map(|path| {
                let name = if path.is_dir() {
                    path.file_name()
                } else {
                    path.file_stem()
                };
                Some((name?.to_str()?.to_string(), path))
            })
            .collect()
    }

    /// The adapters `asked` names, `(name, strength)` each, in one order
    /// whatever order they are asked for in; one of no strength adds nothing
    /// and is left out.
    ///
    /// # Errors
    ///
    /// What the request is to change, in words for its client.
    pub fn pick(&self, asked: &[(String, f32)]) -> Result<Vec<Pick>, Refused> {
        let held = self.held();
        let mut picks: Vec<Pick> = Vec::with_capacity(asked.len());
        for (name, strength) in asked {
            if !strength.is_finite() {
                return Err(Refused(format!(
                    "the adapter `{name}` is asked for at no finite strength"
                )));
            }
            if picks.iter().any(|pick| pick.name == *name) {
                return Err(Refused(format!("the adapter `{name}` is named twice")));
            }
            // (looked up among the names there are, never as a path)
            let path = held.get(name).ok_or_else(|| self.no_such(name, &held))?;
            let file = match path.is_dir() {
                true => path.join("adapter_model.safetensors"),
                false => path.clone(),
            };
            let stat = std::fs::metadata(file)
                .map_err(|why| Refused(format!("the adapter `{name}` cannot be read: {why}")))?;
            picks.push(Pick {
                name: name.clone(),
                path: path.clone(),
                strength: *strength,
                bytes: stat.len(),
                modified: stat.modified().ok(),
            });
        }
        picks.retain(|pick| pick.strength != 0.0);
        picks.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(picks)
    }

    fn no_such(&self, name: &str, held: &BTreeMap<String, PathBuf>) -> Refused {
        let names: Vec<String> = held.keys().map(|name| format!("`{name}`")).collect();
        Refused(match names.is_empty() {
            true => format!("no adapter `{name}`: the server's folder of them holds none"),
            false => format!(
                "no adapter `{name}`: the server's folder of them holds {}",
                names.join(", ")
            ),
        })
    }

    /// What `picks` correct together, each at its strength.
    ///
    /// # Errors
    ///
    /// One that does not read or is of another model, or that corrects a
    /// linear layer with no place kept, or none as wide.
    pub fn read(&self, picks: &[Pick]) -> Result<Fitted, Refused> {
        let mut parts = Vec::with_capacity(picks.len());
        for pick in picks {
            let fitted = Adapter::read(&pick.path).and_then(|read| read.onto(&self.program));
            // (its client knows it by name, and not where the server holds it)
            let fitted = fitted.map_err(|Refused(why)| {
                let path = pick.path.display().to_string();
                let own = format!("the adapter {path}: ");
                let why = why
                    .strip_prefix(&own)
                    .unwrap_or(&why)
                    .replace(&path, &pick.name);
                Refused(format!("the adapter `{}`: {why}", pick.name))
            })?;
            parts.push((fitted, pick.strength));
        }
        let joined = Fitted::joined(parts);
        for (path, rank) in joined.ranks() {
            match self.places.get(path) {
                Some(&most) if rank <= most => {}
                Some(most) => {
                    return Err(Refused(format!(
                        "the adapters asked for correct `{path}` at rank {rank} together, and \
                         the server keeps room for {most} (`[[adapters]] rank`): ask for fewer"
                    )));
                }
                None => {
                    return Err(Refused(format!(
                        "the adapters asked for correct `{path}`, where the server keeps no \
                         place for one (`[[adapters]] linears`)"
                    )));
                }
            }
        }
        Ok(joined)
    }
}

impl Fitted {
    /// `parts`, each at its strength, as one: a linear several correct is
    /// corrected by the sum of what they add, which is one correction of their
    /// ranks together.
    #[must_use]
    pub fn joined(parts: Vec<(Fitted, f32)>) -> Fitted {
        let mut hasher = blake3::Hasher::new();
        let mut joined = Fitted {
            identity: [0; 32],
            sites: BTreeMap::new(),
            own: BTreeMap::new(),
        };
        for (part, strength) in parts {
            hasher.update(&part.identity);
            hasher.update(&strength.to_bits().to_le_bytes());
            for (path, mut pages) in part.sites {
                for page in &mut pages {
                    page.b.iter_mut().for_each(|x| *x *= strength);
                }
                match joined.sites.entry(path) {
                    std::collections::btree_map::Entry::Vacant(site) => {
                        site.insert(pages);
                    }
                    std::collections::btree_map::Entry::Occupied(mut site) => {
                        for (held, page) in site.get_mut().iter_mut().zip(&pages) {
                            held.widen(page);
                        }
                    }
                }
            }
        }
        joined.identity = hasher.finalize().into();
        joined
    }
}

impl super::Module {
    /// Corrects by what `other` adds too, of the same linear.
    fn widen(&mut self, other: &super::Module) {
        assert_eq!((self.inputs, self.outputs), (other.inputs, other.outputs));
        self.a.extend_from_slice(&other.a);
        let rows = self.b.chunks(self.rank).zip(other.b.chunks(other.rank));
        self.b = rows
            .flat_map(|(own, more)| own.iter().chain(more).copied())
            .collect();
        self.rank += other.rank;
    }
}

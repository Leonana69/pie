//! A file that is only a piece of a model: what draws in it by itself, as
//! ComfyUI saves a tune. The rest, a text encoder and a VAE, are other files,
//! or a full release's. Such a file is read together with them, each under the
//! prefix a pipeline's component goes by, as one checkpoint.

use std::path::{Path, PathBuf};

use crate::error::Error;
use crate::file::{Metadata, diffusers, snapshot, zt};

/// The models whose tunes come so.
#[derive(Debug)]
pub struct Family {
    /// The model entry that reads them (`anima.poem`).
    pub entry: &'static str,
    /// Weights only its denoiser has, by the names the tools that save one
    /// give them: any of them tells it.
    told_by: &'static [&'static str],
    rest: Rest,
}

/// Where the rest of a model is.
#[derive(Debug)]
enum Rest {
    /// In the folder of a full release, a pipeline of this class.
    Release(&'static str),
    /// In files of their own.
    Files(&'static [Piece]),
}

/// A file every tune of a family is read with.
#[derive(Debug)]
struct Piece {
    /// The component it is.
    folder: &'static str,
    /// What its release calls it.
    name: &'static str,
    /// Tensors it holds, and one that a larger model of its kind holds too.
    holds: &'static [(&'static str, &'static [i64])],
    lacks: Option<&'static str>,
}

const FAMILIES: [Family; 2] = [
    Family {
        entry: "moss_image.poem",
        told_by: &["model.diffusion_model.layers.0.proj.ffn_up_gate.weight"],
        rest: Rest::Release("MOSSImagePipeline"),
    },
    Family {
        entry: "anima.poem",
        // (as `importers/anima.poem` reads it: its trainer's name, ComfyUI's, and none before it)
        told_by: &[
            "net.llm_adapter.blocks.0.cross_attn.q_proj.weight",
            "model.diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj.weight",
            "llm_adapter.blocks.0.cross_attn.q_proj.weight",
        ],
        rest: Rest::Files(&[
            Piece {
                folder: "text_encoder",
                name: "qwen_3_06b_base.safetensors",
                // Qwen 3 0.6B: no other Qwen 3 is as narrow.
                holds: &[
                    ("model.embed_tokens.weight", &[151_936, 1024]),
                    ("model.layers.27.self_attn.q_norm.weight", &[128]),
                ],
                lacks: Some("model.layers.28.self_attn.q_norm.weight"),
            },
            Piece {
                folder: "vae",
                name: "qwen_image_vae.safetensors",
                holds: &[
                    ("decoder.conv1.weight", &[384, 16, 3, 3, 3]),
                    ("decoder.middle.0.residual.0.gamma", &[384, 1, 1, 1]),
                ],
                lacks: None,
            },
        ]),
    },
];

const DENOISER: &str = "transformer";
/// The folders ComfyUI keeps a model's other files in, beside the one with
/// what draws.
const COMFYUI: [&str; 3] = ["text_encoders", "clip", "vae"];

impl Family {
    /// The family of the file at `file`, where it is a denoiser alone.
    #[must_use]
    pub fn of(file: &Path) -> Option<&'static Family> {
        let held = held(file)?;
        let whole = held.tensors.iter().any(|raw| raw.name.starts_with("te."));
        FAMILIES.iter().find(|family| {
            !whole
                && family
                    .told_by
                    .iter()
                    .any(|name| shape(&held, name).is_some())
        })
    }

    /// Whether the rest is a full release's, rather than files of their own.
    #[must_use]
    pub fn completed_by_a_release(&self) -> bool {
        matches!(self.rest, Rest::Release(_))
    }
}

/// What the tools that save a diffusion model as one file put before the names
/// of what draws in it.
const SAVED_DENOISER: &str = "diffusion_model.";

/// Whether the file at `file` holds what draws in a diffusion model: a whole
/// one's, or that alone ([`Family::of`]). A LoRA for one is named alike, so
/// this is asked of a file that is known to be none.
#[must_use]
pub fn holds_denoiser(file: &Path, held: &Metadata) -> bool {
    (held.tensors.iter()).any(|raw| raw.name.contains(SAVED_DENOISER)) || Family::of(file).is_some()
}

/// What the safetensors file at `file` holds.
fn held(file: &Path) -> Option<Metadata> {
    let safetensors = file.extension()?.eq_ignore_ascii_case("safetensors");
    (safetensors && file.is_file()).then(|| zt::parse(file).ok())?
}

fn shape<'a>(held: &'a Metadata, name: &str) -> Option<&'a [i64]> {
    Some(&held.tensor_by_name(name)?.shape)
}

impl Piece {
    fn is(&self, held: &Metadata) -> bool {
        let holds = |(name, of): &(&str, &[i64])| shape(held, name) == Some(*of);
        self.holds.iter().all(holds) && self.lacks.is_none_or(|name| shape(held, name).is_none())
    }
}

/// A model whose denoiser is a file of its own, and all it is read from.
#[derive(Debug)]
pub struct Pieces {
    pub family: &'static Family,
    components: Vec<diffusers::Component>,
    /// The full release the rest is of.
    release: Option<PathBuf>,
}

/// A denoiser whose rest was not found.
#[derive(Debug)]
pub struct Lacking {
    pub family: &'static Family,
    /// What of it, in words.
    what: String,
}

impl std::fmt::Display for Lacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "it is a piece of a model alone, what draws in one that `{}` reads; {} not found",
            self.family.entry, self.what
        )
    }
}

impl std::error::Error for Lacking {}

/// What is at `place` and near it: itself, what is beside it (in it, for a
/// folder) and in the folders there, and where ComfyUI keeps the rest of a
/// model.
fn near(place: &Path) -> Vec<PathBuf> {
    let within = |folder: &Path| {
        let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
        let mut paths: Vec<_> = entries
            .filter(|entry| !entry.file_name().to_string_lossy().starts_with('.'))
            .map(|entry| entry.path())
            .collect();
        paths.sort();
        paths
    };
    let folder = match place.is_dir() {
        true => place,
        false => place.parent().unwrap_or(place),
    };
    let beside = within(folder);
    let kept = folder.parent().into_iter();
    let kept = kept.flat_map(|parent| COMFYUI.map(|name| parent.join(name)));
    let folders = beside.iter().filter(|path| path.is_dir()).cloned();
    let nested: Vec<_> = folders.chain(kept).flat_map(|at| within(&at)).collect();
    std::iter::once(place.to_path_buf())
        .chain(beside)
        .chain(nested)
        .collect()
}

/// The release of the pipeline class `class` in `folder`, but for its
/// denoiser, where it holds that.
fn completing(folder: &Path, class: &str) -> Option<Vec<diffusers::Component>> {
    let index = std::fs::read(folder.join(diffusers::PIPELINE_INDEX)).ok()?;
    let index: serde_json::Value = serde_json::from_slice(&index).ok()?;
    if index["_class_name"] != class {
        return None;
    }
    let mut found = diffusers::components(folder).ok()?;
    found.retain(|component| component.folder != DENOISER);
    let has = |folder: &str| found.iter().any(|component| component.folder == folder);
    (has("text_encoder") && has("vae") && folder.join("tokenizer").is_dir()).then_some(found)
}

fn component(folder: &str, file: &Path, config: Option<PathBuf>) -> diffusers::Component {
    diffusers::Component {
        folder: folder.to_string(),
        prefix: diffusers::prefix_of(folder),
        library: String::new(),
        class: String::new(),
        dir: file.parent().unwrap_or(file).to_path_buf(),
        weights: vec![file.to_path_buf()],
        config,
    }
}

impl Pieces {
    /// All of the model whose denoiser alone is the file at `file`: the rest
    /// is any of `named`, or else near one of those, or else near one of
    /// `places`, each in turn. `None` where the file is no such piece.
    pub fn find(
        file: &Path,
        named: &[PathBuf],
        places: &[PathBuf],
    ) -> Result<Option<Pieces>, Lacking> {
        let Some(family) = Family::of(file) else {
            return Ok(None);
        };
        let around = named.iter().chain(places).flat_map(|place| near(place));
        let near = named.iter().cloned().chain(around);
        let (mut components, release) = match family.rest {
            Rest::Release(class) => {
                let found = near
                    .filter(|path| path.is_dir())
                    .find_map(|folder| Some((completing(&folder, class)?, folder)));
                let (rest, folder) = found.ok_or_else(|| Lacking {
                    family,
                    what: format!("the rest, in the folder of a full release (`{class}`), was"),
                })?;
                (rest, Some(folder))
            }
            Rest::Files(pieces) => {
                let mut found: Vec<Option<PathBuf>> = vec![None; pieces.len()];
                for path in near {
                    if found.iter().all(Option::is_some) {
                        break;
                    }
                    let Some(held) = held(&path) else { continue };
                    let is = pieces.iter().position(|piece| piece.is(&held));
                    if let Some(at) = is {
                        found[at].get_or_insert(path);
                    }
                }
                let lacks: Vec<_> = (pieces.iter().zip(&found))
                    .filter(|(_, found)| found.is_none())
                    .map(|(piece, _)| format!("its {} (`{}`)", piece.folder, piece.name))
                    .collect();
                if !lacks.is_empty() {
                    let was = if lacks.len() == 1 { "was" } else { "were" };
                    let what = format!("{} {was}", lacks.join(" and "));
                    return Err(Lacking { family, what });
                }
                let rest = pieces.iter().zip(found.into_iter().flatten());
                let rest = rest.map(|(piece, path)| component(piece.folder, &path, None));
                (rest.collect(), None)
            }
        };
        let config = release
            .as_ref()
            .map(|at| at.join(DENOISER).join("config.json"));
        let config = config.filter(|config| config.is_file());
        components.insert(0, component(DENOISER, file, config));
        Ok(Some(Pieces {
            family,
            components,
            release,
        }))
    }

    /// The full release the rest of the model is of: its tokenizer and its
    /// configuration are the model's too.
    #[must_use]
    pub fn release(&self) -> Option<&Path> {
        self.release.as_deref()
    }

    /// What the denoiser is read with: the release, or each file. Named to
    /// [`Pieces::find`], they are found again.
    #[must_use]
    pub fn rest(&self) -> Vec<PathBuf> {
        match &self.release {
            Some(release) => vec![release.clone()],
            None => self.components[1..]
                .iter()
                .flat_map(|component| component.weights.iter().cloned())
                .collect(),
        }
    }

    /// The bytes of all the files it is read from.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        let files = self.components.iter().flat_map(|part| &part.weights);
        files
            .filter_map(|file| Some(std::fs::metadata(file).ok()?.len()))
            .sum()
    }

    /// The model as one source, its configuration attached.
    pub fn open(&self) -> Result<ztensor::Source, Error> {
        snapshot::open_components(&self.components, self.components[0].weights[0].as_path())
    }

    /// The tensors of [`Pieces::open`].
    pub fn metadata(&self) -> Result<Metadata, Error> {
        zt::describe(&self.open()?)
    }
}

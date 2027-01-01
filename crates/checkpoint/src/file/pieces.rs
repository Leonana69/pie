//! A file that is only a piece of a model: what draws in it by itself, as
//! ComfyUI saves a tune. The rest, a text encoder and a VAE, are other files,
//! or a full release's. Such a file is read together with them, each under the
//! prefix a pipeline's component goes by, as one checkpoint.

use std::path::{Path, PathBuf};

use crate::error::Error;
use crate::file::{Metadata, diffusers, snapshot, zt};
use crate::types::{DType, Encoding};

/// The models whose tunes come so.
#[derive(Debug)]
pub struct Family {
    /// The model entry that reads them (`anima.poem`).
    pub entry: &'static str,
    /// Weights only its denoiser has, by the names the tools that save one
    /// give them: any of them tells it.
    told_by: &'static [&'static str],
    /// Which size of the entry it is (`klein_9b`), and the shape of that weight in it, where
    /// the sizes of a model differ in what they are read with.
    sized: Option<(&'static str, &'static [i64])>,
    /// The formats an import reads one in that was made smaller, as the tools call them (`int8`).
    codes: &'static [&'static str],
    /// The files the rest of it is in.
    pieces: &'static [Piece],
    /// The class of the pipeline a full release of it is, where the rest is read from the
    /// folder of one too.
    release: Option<&'static str>,
}

/// A file every tune of a family is read with.
#[derive(Debug)]
pub struct Piece {
    /// The component it is.
    pub folder: &'static str,
    /// What its release calls it.
    pub name: &'static str,
    /// Tensors it holds, and one that a larger model of its kind holds too.
    holds: &'static [(&'static str, &'static [i64])],
    lacks: Option<&'static str>,
    /// What else a model may hold of it.
    pub also: Option<Also>,
}

/// A part of a piece that a model holds only where it is imported with an
/// argument for it, and that it may be served without.
#[derive(Debug)]
pub struct Also {
    /// What its weights are named by (`tower.…`).
    pub part: &'static str,
    /// The argument (`vision=1`).
    pub arg: (&'static str, i64),
}

/// Qwen-Image's VAE, which others draw by too.
const QWEN_IMAGE_VAE: Piece = Piece {
    folder: "vae",
    name: "qwen_image_vae.safetensors",
    holds: &[
        ("decoder.conv1.weight", &[384, 16, 3, 3, 3]),
        ("decoder.middle.0.residual.0.gamma", &[384, 1, 1, 1]),
    ],
    lacks: None,
    also: None,
};

/// FLUX.2's VAE, by its makers' names or diffusers'. (MOSS-Image's has a narrower decoder.)
const FLUX2_VAE: Piece = Piece {
    folder: "vae",
    name: "flux2-vae.safetensors",
    holds: &[
        ("bn.running_mean", &[128]),
        ("decoder.conv_in.weight", &[512, 32, 3, 3]),
    ],
    lacks: None,
    also: None,
};

/// (as `importers/flux2.poem` reads it: ComfyUI's name, its makers' and diffusers')
const FLUX2: &[&str] = &[
    "model.diffusion_model.double_stream_modulation_img.lin.weight",
    "double_stream_modulation_img.lin.weight",
    "double_stream_modulation_img.linear.weight",
];

static FAMILIES: [Family; 6] = [
    Family {
        entry: "moss_image.poem",
        told_by: &["model.diffusion_model.layers.0.proj.ffn_up_gate.weight"],
        sized: None,
        codes: &["int8"],
        pieces: &[
            Piece {
                folder: "text_encoder",
                name: "qwen3.5_9b_bf16.safetensors",
                // Qwen 3.5 9B: 4B is narrower and 27B wider.
                holds: &[
                    ("model.language_model.embed_tokens.weight", &[248_320, 4096]),
                    (
                        "model.language_model.layers.31.self_attn.q_norm.weight",
                        &[256],
                    ),
                ],
                lacks: None,
                also: None,
            },
            // FLUX.2's with a narrower decoder.
            Piece {
                folder: "vae",
                name: "flux2-vae_small.safetensors",
                holds: &[
                    ("bn.running_mean", &[128]),
                    ("decoder.conv_in.weight", &[384, 32, 3, 3]),
                ],
                lacks: None,
                also: None,
            },
        ],
        release: Some("MOSSImagePipeline"),
    },
    Family {
        entry: "anima.poem",
        // (as `importers/anima.poem` reads it: its trainer's name, ComfyUI's, and none before it)
        told_by: &[
            "net.llm_adapter.blocks.0.cross_attn.q_proj.weight",
            "model.diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj.weight",
            "llm_adapter.blocks.0.cross_attn.q_proj.weight",
        ],
        sized: None,
        codes: &[],
        pieces: &[
            Piece {
                folder: "text_encoder",
                name: "qwen_3_06b_base.safetensors",
                // Qwen 3 0.6B: no other Qwen 3 is as narrow.
                holds: &[
                    ("model.embed_tokens.weight", &[151_936, 1024]),
                    ("model.layers.27.self_attn.q_norm.weight", &[128]),
                ],
                lacks: Some("model.layers.28.self_attn.q_norm.weight"),
                also: None,
            },
            QWEN_IMAGE_VAE,
        ],
        release: None,
    },
    Family {
        entry: "krea2.poem",
        // (as `importers/krea2.poem` reads it: ComfyUI's name, and none before it)
        told_by: &[
            "model.diffusion_model.txtfusion.projector.weight",
            "txtfusion.projector.weight",
        ],
        sized: None,
        codes: &[],
        pieces: &[
            Piece {
                folder: "text_encoder",
                name: "qwen3vl_4b_bf16.safetensors",
                // Qwen3-VL 4B: 2B is narrower and 8B wider.
                holds: &[
                    ("model.language_model.embed_tokens.weight", &[151_936, 2560]),
                    (
                        "model.language_model.layers.35.self_attn.q_norm.weight",
                        &[128],
                    ),
                    ("model.visual.pos_embed.weight", &[2304, 1024]),
                ],
                lacks: None,
                // (what it reads images by)
                also: Some(Also {
                    part: "tower",
                    arg: ("vision", 1),
                }),
            },
            QWEN_IMAGE_VAE,
        ],
        release: None,
    },
    // Qwen-Image 2.1.
    Family {
        entry: "qwen_image.poem",
        // (as `importers/qwen_image.poem` reads it: ComfyUI's name, and none before it)
        told_by: &[
            "model.diffusion_model.txt_in.text_norm.weight",
            "txt_in.text_norm.weight",
        ],
        sized: None,
        codes: &["int8", "fp8"],
        pieces: &[
            Piece {
                folder: "text_encoder",
                name: "qwen3vl_8b_bf16.safetensors",
                // Qwen3-VL 8B: 4B is narrower and 32B wider, and Qwen 3 8B sees nothing.
                holds: &[
                    ("model.embed_tokens.weight", &[151_936, 4096]),
                    ("model.layers.35.self_attn.q_norm.weight", &[128]),
                    ("model.visual.pos_embed.weight", &[2304, 1152]),
                ],
                lacks: None,
                also: None,
            },
            // (four channels: it draws what is transparent too)
            Piece {
                folder: "vae",
                name: "qwen_image_2.1_vae_bf16.safetensors",
                holds: &[
                    ("decoder.conv1.weight", &[1152, 64, 1, 3, 3]),
                    ("decoder.head.2.weight", &[4, 144, 1, 3, 3]),
                ],
                lacks: None,
                also: None,
            },
        ],
        release: None,
    },
    // [klein] 4B.
    Family {
        entry: "flux2.poem",
        told_by: FLUX2,
        sized: Some(("klein_4b", &[6 * 3072, 3072])),
        codes: &[],
        pieces: &[
            Piece {
                folder: "text_encoder",
                name: "qwen_3_4b.safetensors",
                holds: &[
                    ("model.embed_tokens.weight", &[151_936, 2560]),
                    ("model.layers.35.self_attn.q_norm.weight", &[128]),
                ],
                lacks: None,
                also: None,
            },
            FLUX2_VAE,
        ],
        release: None,
    },
    // [klein] 9B.
    Family {
        entry: "flux2.poem",
        told_by: FLUX2,
        sized: Some(("klein_9b", &[6 * 4096, 4096])),
        codes: &[],
        pieces: &[
            Piece {
                folder: "text_encoder",
                name: "qwen_3_8b.safetensors",
                holds: &[
                    ("model.embed_tokens.weight", &[151_936, 4096]),
                    ("model.layers.35.self_attn.q_norm.weight", &[128]),
                ],
                // Qwen3-VL 8B is another, though its layers are named and shaped alike.
                lacks: Some("model.visual.pos_embed.weight"),
                also: None,
            },
            FLUX2_VAE,
        ],
        release: None,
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
                    .filter_map(|name| shape(&held, name))
                    .any(|held| family.sized.is_none_or(|(_, of)| held == of))
        })
    }

    /// What the tools call the format of the denoiser at `file`, where that is one no import of
    /// the family reads (`fp8`).
    #[must_use]
    pub fn unread(&self, file: &Path) -> Option<&'static str> {
        codes(&held(file)?).filter(|format| !self.codes.contains(format))
    }

    /// Every family whose tunes come so.
    #[must_use]
    pub fn all() -> &'static [Family] {
        &FAMILIES
    }

    /// Which size of its entry it is (`klein_9b`), where its sizes are read with other files.
    #[must_use]
    pub fn size(&self) -> Option<&'static str> {
        self.sized.map(|(size, _)| size)
    }

    /// The first of `files` that is each of its pieces.
    fn among(&self, files: &[PathBuf]) -> Vec<Option<PathBuf>> {
        let mut found: Vec<Option<PathBuf>> = vec![None; self.pieces.len()];
        for path in files {
            if found.iter().all(Option::is_some) {
                break;
            }
            let Some(held) = held(path) else { continue };
            if let Some(at) = self.pieces.iter().position(|piece| piece.is(&held)) {
                found[at].get_or_insert_with(|| path.clone());
            }
        }
        found
    }

    /// The files a tune of it is read with.
    #[must_use]
    pub fn pieces(&self) -> &'static [Piece] {
        self.pieces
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

/// What the tools call the format of the codes that `held`, a file made smaller, keeps its layers
/// in. `None` where they are floats as they were trained.
fn codes(held: &Metadata) -> Option<&'static str> {
    let wide = [DType::Bf16, DType::F16, DType::F32].map(Encoding::Raw);
    let mut layers = held.weights().filter(|raw| raw.shape.len() > 1);
    let coded = layers.find(|raw| !wide.contains(&raw.encoding))?;
    let scaled = |by: &str| shape(held, &format!("{}{by}", coded.name)).is_some();
    Some(match coded.encoding.dtype() {
        DType::I8 => "int8",
        _ if scaled("_scale_2") => "nvfp4",
        _ => "fp8",
    })
}

impl Piece {
    /// What the weights of it are named by in the model that is read with it
    /// (`te.…`).
    #[must_use]
    pub fn part(&self) -> &'static str {
        match self.folder {
            "text_encoder" => "te",
            folder => folder,
        }
    }

    fn is(&self, held: &Metadata) -> bool {
        let holds = |(name, of): &(&str, &[i64])| shape(held, name) == Some(*of);
        self.holds.iter().all(holds)
            && self.lacks.is_none_or(|name| shape(held, name).is_none())
            && codes(held).is_none()
    }

    /// Whether the file at `file` is one.
    #[must_use]
    pub fn is_at(&self, file: &Path) -> bool {
        held(file).is_some_and(|held| self.is(&held))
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
    /// Each file of its own it is read with, and where that is, if it was found.
    pub pieces: Vec<(&'static Piece, Option<PathBuf>)>,
}

impl Lacking {
    fn new(family: &'static Family, found: Vec<Option<PathBuf>>) -> Self {
        let pieces: Vec<_> = family.pieces.iter().zip(found).collect();
        let lacks: Vec<_> = (pieces.iter())
            .filter(|(_, found)| found.is_none())
            .map(|(piece, _)| format!("its {} (`{}`)", piece.folder, piece.name))
            .collect();
        let was = if lacks.len() == 1 { "was" } else { "were" };
        let what = format!("{} {was}", lacks.join(" and "));
        Self {
            family,
            what,
            pieces,
        }
    }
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
    /// `places`, each in turn: files of their own that are `named`, or else the
    /// folder of a full release, or else files. `None` where the file is no such
    /// piece.
    pub fn find(
        file: &Path,
        named: &[PathBuf],
        places: &[PathBuf],
    ) -> Result<Option<Pieces>, Lacking> {
        let Some(family) = Family::of(file) else {
            return Ok(None);
        };
        let around = named.iter().chain(places).flat_map(|place| near(place));
        let near: Vec<_> = named.iter().cloned().chain(around).collect();
        let release = || {
            let class = family.release?;
            let folders = near.iter().filter(|path| path.is_dir());
            let mut whole = folders.filter_map(|at| Some((completing(at, class)?, at.clone())));
            whole.next()
        };
        let all = |found: &[Option<PathBuf>]| found.iter().all(Option::is_some);
        let mut found = family.among(named);
        let whole = (!all(&found)).then(release).flatten();
        let (mut components, release) = match whole {
            Some((rest, folder)) => (rest, Some(folder)),
            None => {
                if !all(&found) {
                    found = family.among(&near);
                }
                if !all(&found) {
                    return Err(Lacking::new(family, found));
                }
                let rest = family.pieces.iter().zip(found.into_iter().flatten());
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

    /// Each file of its own the denoiser is read with, and where that is: none where the rest
    /// is a release's.
    #[must_use]
    pub fn pieces(&self) -> Vec<(&'static Piece, &Path)> {
        if self.release.is_some() {
            return Vec::new();
        }
        let files = self.components[1..]
            .iter()
            .flat_map(|component| &component.weights);
        let files = files.map(PathBuf::as_path);
        self.family.pieces().iter().zip(files).collect()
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

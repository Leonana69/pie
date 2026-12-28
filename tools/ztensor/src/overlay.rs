//! What an import lays over the checkpoint it reads, from a checkpoint of its
//! own: a draft head (`--aux`), its tensors beside the release's, a VAE
//! (`--vae`), its tensors in place of the release's, or beside them under a
//! name a picture chooses it by, an IP-Adapter and its image encoder
//! (`--look`), or a ControlNet (`--control`), beside them. Each is staged as a copy beside the artifact,
//! under the prefix the importers read it at: an import that consumes or
//! deletes its source leaves the files named here as they are.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use checkpoint::file::snapshot::{CONFIG, json_file};
use checkpoint::file::write::Writer;
use checkpoint::file::{Metadata, RawTensor, diffusers, read, zt};
use checkpoint::types::{FileId, TensorDecl, TensorId, Visibility};
use ztensor::format::cbor::Value;

use crate::import::{Source, read_exact_at};

/// A part of a model a checkpoint of its own may hold.
struct Part {
    /// Where the importers read it (`vae`: the tensors `vae.*`).
    path: String,
    /// Where a whole checkpoint keeps its own. One given for the part that
    /// holds any of these is such a whole one, and the part is what it holds
    /// there.
    kept_at: &'static [&'static str],
    /// Whether it stands in place of the release's own.
    replaces: bool,
}

/// Where a diffusers pipeline and the one file Stability's code writes keep
/// their VAE.
const VAE_KEPT_AT: &[&str] = &["vae.", "first_stage_model."];

/// Where the file a ControlNet's makers' code writes keeps its weights.
const CONTROL_KEPT_AT: &[&str] = &["control_model."];

impl Part {
    fn prefix(&self) -> String {
        format!("{}.", self.path)
    }

    /// Whether the release's tensor `name` is one this part stands in place of.
    fn takes_over(&self, name: &str) -> bool {
        self.replaces && self.kept_at.iter().any(|at| name.starts_with(at))
    }
}

/// A VAE `--vae [NAME=]PATH` names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaeArg {
    /// What a picture chooses it by; none, it stands in place of the release's.
    pub name: Option<String>,
    pub path: String,
}

impl std::str::FromStr for VaeArg {
    type Err = std::convert::Infallible;

    /// What stands before a `=` is a name where it could be one: a path that
    /// holds a `=` is read whole where it is there.
    fn from_str(text: &str) -> Result<VaeArg, Self::Err> {
        let nameable = |name: &str| {
            let of_a_name = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
            !name.is_empty() && name.chars().all(of_a_name)
        };
        let named =
            (text.split_once('=')).filter(|(name, _)| nameable(name) && !Path::new(text).exists());
        Ok(match named {
            Some((name, path)) => VaeArg {
                name: Some(name.to_string()),
                path: path.to_string(),
            },
            None => VaeArg {
                name: None,
                path: text.to_string(),
            },
        })
    }
}

/// A part staged to be laid over a checkpoint; its copy is gone when dropped.
pub struct Overlay {
    part: Part,
    path: PathBuf,
    metadata: Metadata,
    /// The `config.json` the part ships, where it ships one.
    config: Option<PathBuf>,
}

impl Drop for Overlay {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Overlay {
    /// The draft head `head` holds, staged beside `out_file`.
    pub fn head(head: &Source, out_file: &Path) -> Result<Overlay> {
        let unread = |err| anyhow!("cannot read {}: {err}", head.path.display());
        let metadata = read::parse_metadata(&head.path).map_err(unread)?;
        let groups = read::parse_groups(&head.path).map_err(unread)?;
        let part = Part {
            path: "aux".to_string(),
            kept_at: &[],
            replaces: false,
        };
        Overlay::stage(part, &head.path, metadata, groups, None, out_file)
    }

    /// The VAE `vae` holds, staged beside `out_file`: a file's, a component
    /// folder's (`config.json` beside its weights), or a whole checkpoint's.
    /// Under a `name` it stands beside the release's, else in place of it.
    pub fn vae(vae: &Source, name: Option<&str>, out_file: &Path) -> Result<Overlay> {
        let unread = |err| anyhow!("cannot read {}: {err}", vae.path.display());
        let (weights, config) = vae_files(&vae.path)?;
        let metadata = zt::parse_files(&weights).map_err(unread)?;
        let mut groups = Vec::new();
        for file in &weights {
            groups.extend(zt::parse_groups(file).map_err(unread)?);
        }
        let part = Part {
            path: name.map_or_else(|| "vae".to_string(), |name| format!("vaes.{name}")),
            kept_at: VAE_KEPT_AT,
            replaces: name.is_none(),
        };
        Overlay::stage(part, &vae.path, metadata, groups, config, out_file)
    }

    /// The IP-Adapter `adapter` holds and the image encoder it reads a picture
    /// by, `encoder`, staged as one part beside `out_file`; and that encoder's
    /// name, as a program's argument `look`.
    pub fn look(
        adapter: &Source,
        encoder: &Source,
        out_file: &Path,
    ) -> Result<(Overlay, &'static str)> {
        let encoder = if encoder.path.is_dir() {
            encoder.path.join("model.safetensors")
        } else {
            encoder.path.clone()
        };
        let read = |path: &Path| {
            zt::parse_files(&[path.to_path_buf()])
                .map_err(|err| anyhow!("cannot read {}: {err}", path.display()))
        };
        let read_by = encoder_of(&read(&adapter.path)?, &adapter.path)?;
        is_encoder(&read(&encoder)?, read_by, &encoder)?;
        let files = [adapter.path.clone(), encoder];
        let mut metadata = zt::parse_files(&files)
            .map_err(|err| anyhow!("cannot read the look's files together: {err}"))?;
        // (what a trainer saved a second time under the names of its own
        // code, and the encoder's table of places, which is counted)
        (metadata.tensors).retain(|raw| {
            !["adapter_modules.", "image_proj_model."]
                .iter()
                .any(|copy| raw.name.starts_with(copy))
                && !raw.name.ends_with(".position_ids")
        });
        let part = Part {
            path: "look".to_string(),
            kept_at: &[],
            replaces: false,
        };
        let laid = Overlay::stage(part, &adapter.path, metadata, Vec::new(), None, out_file)?;
        Ok((laid, read_by.argument))
    }

    /// The ControlNet `control` holds, a file or a component folder, staged
    /// beside `out_file` as the `at`-th of the model `of` holds.
    pub fn control(control: &Source, at: usize, of: &Metadata, out_file: &Path) -> Result<Overlay> {
        let weights = part_files(&control.path, "ControlNet")?.0;
        let metadata = zt::parse_files(&weights)
            .map_err(|err| anyhow!("cannot read {}: {err}", control.path.display()))?;
        is_control(&metadata, &control.path)?;
        made_for(&metadata, of, &control.path)?;
        let part = Part {
            path: format!("control.{at}"),
            kept_at: CONTROL_KEPT_AT,
            replaces: false,
        };
        Overlay::stage(part, &control.path, metadata, Vec::new(), None, out_file)
    }

    fn stage(
        part: Part,
        from: &Path,
        metadata: Metadata,
        groups: Vec<(String, Vec<String>)>,
        config: Option<PathBuf>,
        out_file: &Path,
    ) -> Result<Overlay> {
        let kept_at = (part.kept_at.iter())
            .find(|at| metadata.weights().any(|raw| raw.name.starts_with(**at)))
            .map_or("", |at| *at);
        let laid = |name: &str| Some(format!("{}.{}", part.path, name.strip_prefix(kept_at)?));

        if let Some(parent) = out_file.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("cannot create {}", parent.display()))?;
        }
        let path = out_file.with_file_name(format!(
            ".{}.{}.{}.zt",
            out_file
                .file_stem()
                .map_or_else(|| "out".into(), |stem| stem.to_string_lossy()),
            std::process::id(),
            part.path
        ));
        let mut writer = Writer::create(&path, &BTreeMap::new())
            .map_err(|err| anyhow!("cannot stage the overlay at {}: {err}", path.display()))?;
        for (object, planes) in groups {
            let Some(name) = laid(&object) else { continue };
            writer
                .group(name, planes.iter().filter_map(|plane| laid(plane)))
                .map_err(|err| anyhow!("cannot stage '{object}': {err}"))?;
        }
        let mut tensors: Vec<(String, &RawTensor)> = (metadata.weights())
            .filter_map(|raw| Some((laid(&raw.name)?, raw)))
            .collect();
        tensors.sort_by_cached_key(|(name, _)| writer.order_key(name));
        let mut copied = 0u64;
        for (id, (name, raw)) in tensors.iter().enumerate() {
            let file = metadata
                .files
                .iter()
                .find(|file| file.id == raw.file_id)
                .ok_or_else(|| anyhow!("'{}' points at a file the overlay lacks", raw.name))?;
            let mut bytes = vec![0u8; usize::try_from(raw.span_bytes)?];
            std::fs::File::open(&file.path)
                .and_then(|f| read_exact_at(&f, &mut bytes, raw.file_offset))
                .with_context(|| format!("cannot read '{}' from {}", raw.name, file.path))?;
            let decl = TensorDecl {
                id: TensorId(u32::try_from(id)?),
                name: name.clone(),
                shape: raw.shape.clone(),
                encoding: raw.encoding.clone(),
                alignment: 1,
                visibility: Visibility::default(),
            };
            writer
                .add_tensor(&decl, &bytes)
                .map_err(|err| anyhow!("cannot stage '{}': {err}", decl.name))?;
            copied += raw.span_bytes;
        }
        writer
            .finish()
            .map_err(|err| anyhow!("cannot stage the overlay: {err}"))?;
        let staged = zt::parse(&path)
            .map_err(|err| anyhow!("cannot read back {}: {err}", path.display()))?;
        eprintln!(
            "convert: overlaying {} tensor(s) ({}) from {} under `{}`{}",
            tensors.len(),
            crate::ui::bytes(copied),
            crate::ui::short_path(from),
            part.prefix(),
            if part.replaces {
                ", in place of the release's"
            } else {
                ""
            },
        );
        Ok(Overlay {
            part,
            path,
            metadata: staged,
            config,
        })
    }

    /// `opened`, and the `metadata` of it, with this part laid over: what the
    /// release keeps where it stands is gone from both, and the configuration
    /// it ships is the one `opened` states of it.
    pub fn over(
        &self,
        opened: ztensor::Source,
        metadata: &mut Metadata,
    ) -> Result<ztensor::Source> {
        let replaced = |name: &str| self.part.takes_over(name);
        let laid = ztensor::Source::open(&self.path)
            .with_context(|| format!("open {}", self.path.display()))?;
        let opened = ztensor::Source::merge(vec![opened.without(replaced), laid])
            .with_context(|| "merge the overlay into the checkpoint's name space")?;
        metadata.tensors.retain(|raw| !replaced(&raw.name));
        merge_metadata(metadata, self.metadata.clone());
        let Some(config) = &self.config else {
            return Ok(opened);
        };
        let configs = opened.attributes().and_then(|held| held.get(CONFIG));
        let path: Vec<&str> = self.part.path.split('.').collect();
        let configs = with_at(configs, &path, json_file(config)?);
        Ok(opened.with_attribute(CONFIG, configs))
    }

    /// Whether the tensor `name` of the checkpoint laid over is this part's.
    pub fn holds(&self, name: &str) -> bool {
        name.starts_with(&self.part.prefix())
    }

    /// `configs`, the `config.json` of each component folder of the release,
    /// with the one this part ships, in place of the release's where it stands
    /// there.
    pub fn configs_over(&self, configs: &mut Vec<(String, Vec<u8>)>) -> Result<()> {
        if let Some(config) = &self.config {
            let bytes = std::fs::read(config)
                .with_context(|| format!("cannot read {}", config.display()))?;
            configs.retain(|(folder, _)| diffusers::prefix_of(folder) != self.part.prefix());
            configs.push((self.part.path.replace('.', "/"), bytes));
        }
        Ok(())
    }
}

/// An image encoder an adapter's rows are made by.
struct LookEncoder {
    /// As a program's argument `look` names it (`models/lib/look.poem`'s
    /// `LOOKS`).
    argument: &'static str,
    title: &'static str,
    /// The width it embeds a picture at, and that of its layers.
    embeds: i64,
    hidden: i64,
}

const LOOK_ENCODERS: [LookEncoder; 2] = [
    LookEncoder {
        argument: "bigg",
        title: "CLIP ViT-bigG/14",
        embeds: 1280,
        hidden: 1664,
    },
    LookEncoder {
        argument: "vit_h",
        title: "CLIP ViT-H/14",
        embeds: 1024,
        hidden: 1280,
    },
];

fn shape_of<'a>(held: &'a Metadata, name: &str) -> Option<&'a [i64]> {
    (held.weights())
        .find(|raw| raw.name == name)
        .map(|raw| raw.shape.as_slice())
}

/// The encoder the adapter `held` reads a picture by. Refuses what is no
/// IP-Adapter of the plain kind, one linear over the embedding of one of
/// [`LOOK_ENCODERS`]: its other kinds hold the same keys and values, and read
/// a picture another way.
fn encoder_of(held: &Metadata, path: &Path) -> Result<&'static LookEncoder> {
    let path = path.display();
    if !(held.weights()).any(|raw| raw.name.starts_with("ip_adapter.")) {
        bail!("--look: {path} holds no `ip_adapter.*` tensors, so it is no IP-Adapter");
    }
    let Some([_, width]) = shape_of(held, "image_proj.proj.weight") else {
        bail!(
            "--look: {path} is an IP-Adapter of another kind (Plus or FaceID): the plain one \
             is served, whose `image_proj.proj` is one linear over a picture's embedding"
        );
    };
    (LOOK_ENCODERS.iter())
        .find(|encoder| encoder.embeds == *width)
        .ok_or_else(|| {
            let served = (LOOK_ENCODERS.iter())
                .map(|encoder| format!("{} ({} wide)", encoder.title, encoder.embeds))
                .collect::<Vec<_>>()
                .join(" or ");
            anyhow!(
                "--look: {path} reads a picture embedded {width} wide, and those served are \
                 embedded by {served}"
            )
        })
}

/// Refuses an image encoder at `path` other than `encoder`.
fn is_encoder(held: &Metadata, encoder: &LookEncoder, path: &Path) -> Result<()> {
    if shape_of(held, "visual_projection.weight") == Some(&[encoder.embeds, encoder.hidden]) {
        return Ok(());
    }
    bail!(
        "--look-encoder: {} is not the image encoder this adapter reads a picture by ({} with \
         its projection, as transformers names it)",
        path.display(),
        encoder.title
    )
}

/// What a file told a picture's lines by holds where it is another thing than a
/// ControlNet, and what it is.
const OTHER_CONTROLS: &[(&str, &str)] = &[
    (
        "task_embedding",
        "a union ControlNet, one of many kinds of picture",
    ),
    (
        "lora_controlnet",
        "a Control-LoRA, what a ControlNet adds to the U-Net's own weights",
    ),
    ("lllite_", "a ControlNet-LLLite"),
    ("body.0.resnets.0.block1.weight", "a T2I-Adapter"),
    ("adapter.body.0.resnets.0.block1.weight", "a T2I-Adapter"),
];

/// Refuses what is no ControlNet that reads one picture of three channels.
fn is_control(held: &Metadata, path: &Path) -> Result<()> {
    let path = path.display();
    let other = (held.weights()).find_map(|raw| {
        (OTHER_CONTROLS.iter()).find(|(mark, _)| {
            raw.name
                .trim_start_matches("control_model.")
                .starts_with(mark)
        })
    });
    if let Some((_, what)) = other {
        bail!("--control: {path} is {what}: a ControlNet of one kind of picture is served");
    }
    let first = [
        "controlnet_cond_embedding.conv_in.weight",
        "input_hint_block.0.weight",
        "control_model.input_hint_block.0.weight",
    ];
    match first.iter().find_map(|name| shape_of(held, name)) {
        Some([_, 3, ..]) => Ok(()),
        Some([_, channels, ..]) => bail!(
            "--control: {path} reads a picture of {channels} channels, and one of 3 is served"
        ),
        _ => bail!("--control: {path} holds none of a ControlNet's weights"),
    }
}

/// Refuses a ControlNet of another family than the model `of` holds: one that
/// reads a prompt in rows of another width.
fn made_for(held: &Metadata, of: &Metadata, path: &Path) -> Result<()> {
    let width = |held: &Metadata| {
        (held
            .weights()
            .filter(|raw| raw.name.ends_with(".attn2.to_k.weight")))
        .find_map(|raw| raw.shape.get(1).copied())
    };
    let family = |width| match width {
        768 => "Stable Diffusion 1.5".to_string(),
        1024 => "Stable Diffusion 2".to_string(),
        2048 => "SDXL".to_string(),
        other => format!("a model of {other}-wide prompts"),
    };
    match (width(held), width(of)) {
        (Some(theirs), Some(own)) if theirs != own => bail!(
            "--control: {} is made for {}, and this model is {}",
            path.display(),
            family(theirs),
            family(own)
        ),
        _ => Ok(()),
    }
}

/// The weight files of the VAE at `path`, and the `config.json` beside them.
fn vae_files(path: &Path) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    if path.is_file() {
        return Ok((vec![path.to_path_buf()], None));
    }
    if diffusers::is_pipeline(path) {
        return (diffusers::components(path)?.into_iter())
            .find(|component| VAE_KEPT_AT.contains(&component.prefix.as_str()))
            .map(|vae| (vae.weights, vae.config))
            .ok_or_else(|| anyhow!("{} is a pipeline that holds no VAE", path.display()));
    }
    part_files(path, "VAE")
}

/// The weight files of the part `what` at `path`, a file or a component folder,
/// and the `config.json` beside them.
fn part_files(path: &Path, what: &str) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    if path.is_file() {
        return Ok((vec![path.to_path_buf()], None));
    }
    let weights = diffusers::weight_files(path)?;
    if weights.is_empty() {
        bail!(
            "{} holds no `diffusion_pytorch_model.safetensors`; name the {what}'s own file",
            path.display()
        );
    }
    let config = path.join("config.json");
    Ok((weights, config.is_file().then_some(config)))
}

/// `held` (a map, else nothing) with `value` at `path` into it.
fn with_at(held: Option<&Value>, path: &[&str], value: Value) -> Value {
    let Some((key, rest)) = path.split_first() else {
        return value;
    };
    let mut entries = match held {
        Some(Value::Map(entries)) => entries.clone(),
        _ => Vec::new(),
    };
    let own = entries.iter().position(|(k, _)| k.as_text() == Some(key));
    let own = own.map(|at| entries.remove(at).1);
    let value = with_at(own.as_ref(), rest, value);
    entries.push((Value::Text((*key).to_string()), value));
    Value::Map(entries)
}

/// `extra`'s files and tensors after `base`'s, each id its place among them.
fn merge_metadata(base: &mut Metadata, extra: Metadata) {
    let files = u32::try_from(base.files.len()).expect("a file count inside u32");
    for mut file in extra.files {
        file.id = FileId(file.id.0 + files);
        base.files.push(file);
    }
    for mut tensor in extra.tensors {
        tensor.file_id = FileId(tensor.file_id.0 + files);
        base.tensors.push(tensor);
    }
    for (at, tensor) in base.tensors.iter_mut().enumerate() {
        tensor.id = TensorId(u32::try_from(at).expect("a tensor count inside u32"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::resolve_source;

    /// A safetensors file at `path` of one-element tensors, each its value.
    fn weights(path: &Path, tensors: &[(&str, f32)]) {
        let header: serde_json::Map<String, serde_json::Value> = (tensors.iter().enumerate())
            .map(|(i, (name, _))| {
                let at = serde_json::json!({
                    "dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4],
                });
                ((*name).to_string(), at)
            })
            .collect();
        let header = serde_json::to_string(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(tensors.iter().flat_map(|(_, value)| value.to_le_bytes()));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    /// The tensors of the checkpoint `release` with the VAE at `vae` laid
    /// over, and the scale its configuration states for its VAE.
    fn with_vae(release: &Path, vae: &Path) -> (Vec<(String, f32)>, Option<f64>) {
        let (held, opened) = laid(|vae, out| Overlay::vae(vae, None, out), release, vae);
        let scale = poem::import::format::stated(&opened, "vae.scaling_factor");
        (held, scale)
    }

    /// The tensors of the checkpoint `release` with the part at `from` staged
    /// by `stage` and laid over, each its value, as the source and its
    /// metadata alike hold them, and that source.
    fn laid(
        stage: fn(&Source, &Path) -> Result<Overlay>,
        release: &Path,
        from: &Path,
    ) -> (Vec<(String, f32)>, ztensor::Source) {
        let out = tempfile::tempdir().unwrap();
        let from = resolve_source(from.to_str().unwrap()).unwrap();
        let overlay = stage(&from, &out.path().join("model.zt")).unwrap();
        let mut metadata = read::parse_metadata(release).unwrap();
        let opened = checkpoint::file::snapshot::open(release).unwrap();
        let opened = overlay.over(opened, &mut metadata).unwrap();

        let value = |bytes: &[u8]| f32::from_le_bytes(bytes.try_into().unwrap());
        let held: Vec<(String, f32)> = (opened.tensors())
            .map(|t| (t.name().to_string(), value(&t.bytes().unwrap())))
            .collect();
        let mut described: Vec<(String, f32)> = (metadata.tensors.iter().enumerate())
            .map(|(at, raw)| {
                assert_eq!(raw.id.0 as usize, at, "a tensor's id is its place");
                let file = &metadata.files[raw.file_id.0 as usize];
                let bytes = std::fs::read(&file.path).unwrap();
                let at = raw.file_offset as usize;
                (raw.name.clone(), value(&bytes[at..at + 4]))
            })
            .collect();
        described.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(held, described);

        drop(overlay);
        let left = std::fs::read_dir(out.path()).unwrap().count();
        assert_eq!(left, 0, "the staged copy is gone");
        (held, opened)
    }

    fn named(tensors: &[(&str, f32)]) -> Vec<(String, f32)> {
        (tensors.iter())
            .map(|(name, value)| ((*name).to_string(), *value))
            .collect()
    }

    #[test]
    fn a_vae_stands_in_place_of_a_single_files_own() {
        let dir = tempfile::tempdir().unwrap();
        let (release, vae) = (
            dir.path().join("a.safetensors"),
            dir.path().join("b.safetensors"),
        );
        weights(
            &release,
            &[
                ("first_stage_model.x", 1.0),
                ("model.diffusion_model.x", 2.0),
            ],
        );
        let want = named(&[("model.diffusion_model.x", 2.0), ("vae.x", 3.0)]);

        weights(&vae, &[("x", 3.0)]);
        assert_eq!(with_vae(&release, &vae), (want.clone(), None));
        // A whole checkpoint's: its VAE alone.
        weights(
            &vae,
            &[
                ("first_stage_model.x", 3.0),
                ("model.diffusion_model.x", 4.0),
            ],
        );
        assert_eq!(with_vae(&release, &vae), (want, None));
    }

    #[test]
    fn a_vae_stands_in_place_of_a_pipelines_component() {
        let dir = tempfile::tempdir().unwrap();
        let pipeline = |name: &str, vae: f32, scale: f64| {
            let at = dir.path().join(name);
            for (folder, value) in [("unet", 1.0), ("vae", vae)] {
                let file = at.join(folder).join("diffusion_pytorch_model.safetensors");
                weights(&file, &[("x", value)]);
            }
            let config = serde_json::json!({ "scaling_factor": scale }).to_string();
            std::fs::write(at.join("vae/config.json"), config).unwrap();
            let index = r#"{"unet": ["diffusers", "U"], "vae": ["diffusers", "V"]}"#;
            std::fs::write(at.join("model_index.json"), index).unwrap();
            at
        };
        let (release, other) = (pipeline("release", 2.0, 0.5), pipeline("other", 3.0, 0.25));
        let want = named(&[("unet.x", 1.0), ("vae.x", 3.0)]);

        assert_eq!(with_vae(&release, &other), (want.clone(), Some(0.25)));
        // Its folder, the same weights beside them for another tool.
        weights(
            &other.join("vae/for_another_tool.safetensors"),
            &[("y", 4.0)],
        );
        assert_eq!(
            with_vae(&release, &other.join("vae")),
            (want.clone(), Some(0.25))
        );
        // A file states no scale: the release's holds.
        let file = other.join("vae/diffusion_pytorch_model.safetensors");
        assert_eq!(with_vae(&release, &file), (want, Some(0.5)));
    }

    #[test]
    fn a_head_stands_beside_what_the_release_holds() {
        let dir = tempfile::tempdir().unwrap();
        let (release, head) = (dir.path().join("release"), dir.path().join("head"));
        weights(
            &release.join("model.safetensors"),
            &[("x", 1.0), ("vae.x", 2.0)],
        );
        weights(
            &head.join("model.safetensors"),
            &[("x", 3.0), ("vae.x", 4.0)],
        );
        let want = [
            ("aux.vae.x", 4.0),
            ("aux.x", 3.0),
            ("vae.x", 2.0),
            ("x", 1.0),
        ];
        assert_eq!(laid(Overlay::head, &release, &head).0, named(&want));
    }

    #[test]
    fn a_named_vae_stands_beside_the_releases_own() {
        let dir = tempfile::tempdir().unwrap();
        let (release, vae) = (dir.path().join("a.safetensors"), dir.path().join("vae"));
        weights(&release, &[("first_stage_model.x", 1.0), ("unet.x", 2.0)]);
        weights(
            &vae.join("diffusion_pytorch_model.safetensors"),
            &[("x", 3.0)],
        );
        std::fs::write(vae.join("config.json"), r#"{"scaling_factor": 0.25}"#).unwrap();
        let stage = |vae: &Source, out: &Path| Overlay::vae(vae, Some("soft"), out);
        let (held, opened) = laid(stage, &release, &vae);
        let want = [
            ("first_stage_model.x", 1.0),
            ("unet.x", 2.0),
            ("vaes.soft.x", 3.0),
        ];
        assert_eq!(held, named(&want));
        let scale = |path| poem::import::format::stated(&opened, path);
        assert_eq!(scale("vaes.soft.scaling_factor"), Some(0.25));
        assert_eq!(scale("vae.scaling_factor"), None);
    }

    /// A safetensors file at `path` of zeros, of the shapes `tensors` states.
    fn shaped(path: &Path, tensors: &[(&str, &[u64])]) {
        let mut end = 0;
        let header: serde_json::Map<String, serde_json::Value> = (tensors.iter())
            .map(|(name, shape)| {
                let start = end;
                end += 2 * shape.iter().product::<u64>();
                let at = serde_json::json!({
                    "dtype": "BF16", "shape": shape, "data_offsets": [start, end],
                });
                ((*name).to_string(), at)
            })
            .collect();
        let header = serde_json::to_string(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        std::fs::write(path, &bytes).unwrap();
        let file = std::fs::File::options().write(true).open(path).unwrap();
        file.set_len(bytes.len() as u64 + end).unwrap();
    }

    #[test]
    fn a_look_is_an_adapter_and_the_encoder_it_reads_by() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(format!("{name}.safetensors"));
        let adapter = |name: &str, width: u64| {
            shaped(
                &at(name),
                &[
                    ("adapter_modules.1.to_k_ip.weight", &[1]),
                    ("image_proj.proj.weight", &[8, width]),
                    ("image_proj_model.proj.weight", &[1]),
                    ("ip_adapter.1.to_k_ip.weight", &[1]),
                ],
            );
        };
        for (name, width) in [("of_bigg", 1280), ("of_vit_h", 1024), ("of_vit_l", 768)] {
            adapter(name, width);
        }
        let encoder = |path: &Path, shape: &[u64]| {
            let places = "vision_model.embeddings.position_ids";
            shaped(path, &[(places, &[1]), ("visual_projection.weight", shape)]);
        };
        // (one as its folder, one as its file)
        std::fs::create_dir(dir.path().join("bigg")).unwrap();
        encoder(&dir.path().join("bigg/model.safetensors"), &[1280, 1664]);
        encoder(&at("vit_h"), &[1024, 1280]);
        shaped(&at("lora"), &[("lora_unet_x.lora_up.weight", &[1])]);
        shaped(
            &at("plus"),
            &[
                ("image_proj.latents", &[1]),
                ("ip_adapter.1.to_k_ip.weight", &[1]),
            ],
        );
        let look = |adapter: &str, encoder: &str| {
            let of = |path: PathBuf| resolve_source(path.to_str().unwrap()).unwrap();
            let folder = dir.path().join(encoder);
            let encoder = if folder.is_dir() { folder } else { at(encoder) };
            Overlay::look(
                &of(at(adapter)),
                &of(encoder),
                &dir.path().join("out/model.zt"),
            )
        };

        for (adapter, encoder) in [("of_bigg", "bigg"), ("of_vit_h", "vit_h")] {
            let (laid, argument) = look(adapter, encoder).unwrap();
            assert_eq!(argument, encoder);
            let mut held: Vec<&str> = (laid.metadata.weights())
                .map(|raw| raw.name.as_str())
                .collect();
            held.sort_unstable();
            let want = [
                "look.image_proj.proj.weight",
                "look.ip_adapter.1.to_k_ip.weight",
                "look.visual_projection.weight",
            ];
            assert_eq!(held, want, "what is saved twice, or counted, is left out");
        }

        for (adapter, encoder, why) in [
            ("lora", "bigg", "no IP-Adapter"),
            ("plus", "bigg", "another kind"),
            ("of_vit_l", "bigg", "768 wide"),
            ("of_bigg", "of_bigg", "(CLIP ViT-bigG/14"),
            ("of_bigg", "vit_h", "(CLIP ViT-bigG/14"),
            ("of_vit_h", "bigg", "(CLIP ViT-H/14"),
        ] {
            let refused = look(adapter, encoder).err().expect("refused").to_string();
            assert!(refused.contains(why), "{refused}");
        }
    }
}

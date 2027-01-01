//! An adapter as its trainer's one file holds it: a LoRA of a diffusion model,
//! passed around as a `.safetensors` by itself. Its tensors go by the
//! trainer's names for the model's layers: kohya's (`lora_unet_..`, each `.`
//! of a layer's name a `_`), PEFT's, or those diffusers wrote before it used
//! PEFT; and the layers by the names of either codebase a release is written
//! by. Each is found among the tensors the program's importer reads.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::Value;
use ztensor::format::cbor;

use super::{Adapter, Matrix, Module, Refused, Scales, hashed, refused, values_of};

/// How a trainer ends the name of a layer's tensor.
const ENDINGS: &[(&str, Part)] = &[
    (".lora_down.weight", Part::Half(0)),
    (".lora_up.weight", Part::Half(1)),
    (".lora_A.weight", Part::Half(0)),
    (".lora_B.weight", Part::Half(1)),
    (".lora_A.default.weight", Part::Half(0)),
    (".lora_B.default.weight", Part::Half(1)),
    (".lora_linear_layer.down.weight", Part::Half(0)),
    (".lora_linear_layer.up.weight", Part::Half(1)),
    (".lora.down.weight", Part::Half(0)),
    (".lora.up.weight", Part::Half(1)),
    ("_lora.down.weight", Part::Half(0)),
    ("_lora.up.weight", Part::Half(1)),
    (".alpha", Part::Alpha),
];

/// What a name holds where its file is of another kind than `b · a`, and what
/// that is.
const OTHER_KINDS: &[(&str, &str)] = &[
    (
        ".dora_scale",
        "a DoRA, which rescales the weight it corrects",
    ),
    (
        ".lora_magnitude_vector",
        "a DoRA, which rescales the weight it corrects",
    ),
    (".hada_", "a LoHa, a product of two LoRAs"),
    (".lokr_", "a LoKr, a Kronecker product"),
    (
        ".lora_mid.",
        "a LoCon in Tucker form, whose kernel is a third factor",
    ),
    (".oft_", "an OFT, which rotates the weight"),
];

/// What trainers call the part of a pipeline a layer is of, before its name.
const PARTS: &[(&str, Of)] = &[
    ("lora_unet_", Of::Denoiser),
    ("lora_transformer_", Of::Denoiser),
    ("lora_te_", Of::Text(0)),
    ("lora_te1_", Of::Text(0)),
    ("lora_te2_", Of::Text(1)),
    ("lora_te3_", Of::Text(2)),
    ("model.diffusion_model.", Of::Denoiser),
    ("diffusion_model.", Of::Denoiser),
    ("transformer.", Of::Denoiser),
    ("unet.", Of::Denoiser),
    ("text_encoder.", Of::Text(0)),
    ("text_encoder_2.", Of::Text(1)),
    ("text_encoder_3.", Of::Text(2)),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Half(usize),
    Alpha,
}

/// The part of a pipeline a layer is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Of {
    Denoiser,
    /// Its text encoders, in order.
    Text(usize),
    Unsaid,
}

impl Of {
    /// Whether the program's weight `weight` may be of it, a model's text
    /// encoders being its `te`, or its `te1`, `te2`, ...
    fn holds(self, weight: &str) -> bool {
        let root = weight.split('.').next().unwrap_or(weight);
        let text = (root.strip_prefix("te")).and_then(|nth| match nth {
            "" => Some(0),
            nth => nth.parse::<usize>().ok()?.checked_sub(1),
        });
        match self {
            Of::Denoiser => text.is_none(),
            Of::Text(nth) => text == Some(nth),
            Of::Unsaid => true,
        }
    }
}

fn part_of(name: &str) -> Option<(&str, Part)> {
    (ENDINGS.iter()).find_map(|&(ending, part)| Some((name.strip_suffix(ending)?, part)))
}

/// What the tensor `name` is of, where that is another kind of adapter.
pub(super) fn other_kind(name: &str) -> Option<&'static str> {
    (OTHER_KINDS.iter()).find_map(|&(held, what)| name.contains(held).then_some(what))
}

/// Whether what holds the tensors `names` is an adapter by itself: it holds
/// halves of corrections, and no weight beside them. (A release that ships
/// adapters of its own holds both.)
pub(super) fn is_one<'a>(names: impl IntoIterator<Item = &'a str>) -> bool {
    let names: BTreeSet<&str> = names.into_iter().collect();
    let mut halves = false;
    for &name in &names {
        match part_of(name) {
            Some((_, Part::Alpha)) => {}
            Some((layer, Part::Half(_))) => {
                halves = true;
                if names.contains(format!("{layer}.weight").as_str()) {
                    return false;
                }
            }
            None => halves |= other_kind(name).is_some(),
        }
    }
    halves
}

/// The adapter in the file `file`, its modules by its trainer's names.
pub(super) fn read(file: &Path, source: &ztensor::Source) -> Result<Adapter, Refused> {
    let said = |why: String| refused(file, why);
    let stated = Stated::of(source).map_err(said)?;
    let mut layers: BTreeMap<&str, ([Option<Matrix>; 2], Option<f32>)> = BTreeMap::new();
    for name in source.names() {
        if let Some(what) = other_kind(name) {
            return Err(said(format!(
                "it is {what} (`{name}`), and LoRA alone is read"
            )));
        }
        let (layer, part) =
            part_of(name).ok_or_else(|| said(format!("`{name}` is no part of a LoRA")))?;
        let tensor = (source.tensor(name)).map_err(|e| said(format!("`{name}`: {e}")))?;
        let held = layers.entry(layer).or_default();
        let twice = match part {
            Part::Half(half) => {
                let matrix = Matrix::of_pixel(&tensor).map_err(said)?;
                held.0[half].replace(matrix).is_some()
            }
            Part::Alpha => match values_of(&tensor).map_err(said)?[..] {
                [alpha] => held.1.replace(alpha).is_some(),
                _ => return Err(said(format!("`{name}` is no one number"))),
            },
        };
        if twice {
            return Err(said(format!("it holds `{name}` under two names")));
        }
    }
    let mut modules = BTreeMap::new();
    for (layer, (halves, alpha)) in layers {
        let [Some(a), Some(b)] = halves else {
            return Err(said(format!("`{layer}` holds one half of a pair")));
        };
        let scale = match alpha {
            Some(alpha) => alpha / a.rows as f32,
            None => stated.scale(layer, a.rows),
        };
        let module = Module::of(layer, a, b, scale).map_err(said)?;
        modules.insert(layer.to_string(), module);
    }
    if modules.is_empty() {
        return Err(said("it holds no tensor".to_string()));
    }
    Ok(Adapter {
        base: ["ss_base_model_version", "modelspec.architecture"]
            .into_iter()
            .find_map(|key| text(source, key))
            .filter(|base| !base.is_empty())
            .map(str::to_string),
        identity: hashed(&modules),
        turned: false,
        trained: true,
        modules,
    })
}

/// The text a file's header states under `key`.
fn text<'a>(source: &'a ztensor::Source, key: &str) -> Option<&'a str> {
    let cbor::Value::Map(entries) = source.attributes()? else {
        return None;
    };
    (entries.iter()).find_map(|(name, value)| match (name, value) {
        (cbor::Value::Text(name), cbor::Value::Text(value)) if name == key => Some(value.as_str()),
        _ => None,
    })
}

/// What a file's header states its products are scaled by, where no tensor
/// beside a layer's says: PEFT's configuration, as diffusers writes it there,
/// by what the layers each is of begin with (`unet.`).
struct Stated(Vec<(String, Scales)>);

impl Stated {
    fn of(source: &ztensor::Source) -> Result<Stated, String> {
        let Some(text) = text(source, "lora_adapter_metadata") else {
            return Ok(Stated(Vec::new()));
        };
        let flat: serde_json::Map<String, Value> = serde_json::from_str(text)
            .map_err(|e| format!("the configuration in its header: {e}"))?;
        let mut parts: BTreeMap<String, serde_json::Map<String, Value>> = BTreeMap::new();
        for (key, value) in flat {
            let (part, field) = match key.split_once('.') {
                Some((part, field)) => (format!("{part}."), field.to_string()),
                None => (String::new(), key),
            };
            parts.entry(part).or_default().insert(field, value);
        }
        (parts.into_iter())
            .map(|(part, config)| Ok((part, Scales::of(&Value::Object(config))?)))
            .collect::<Result<_, String>>()
            .map(Stated)
    }

    fn scale(&self, layer: &str, rank: usize) -> f32 {
        (self.0.iter())
            .filter_map(|(part, scales)| Some((layer.strip_prefix(part.as_str())?, scales)))
            .min_by_key(|(within, _)| within.len())
            .map_or(1.0, |(within, scales)| scales.of_module(within, rank))
    }
}

/// `layer` as names are compared: an attention's leg by its own name where
/// diffusers once named the processor or the patch it hung its LoRA on, and
/// each `.` the `_` kohya writes for it.
fn spelled(layer: &str) -> String {
    let layer = match layer.split_once(".processor.") {
        Some((at, "to_out")) => format!("{at}.to_out.0"),
        Some((at, leg)) => format!("{at}.{leg}"),
        None => match layer.split_once(".self_attn.to_") {
            Some((at, leg)) => format!("{at}.self_attn.{leg}_proj"),
            None => layer.to_string(),
        },
    };
    layer.replace('.', "_")
}

/// The module of a release each of `layers` is, a trainer's names: the tensor
/// of `read` ([`poem::star::Program::released`]) that ends in the layer's name,
/// of the part of the pipeline the trainer says, with the least before it. A
/// layer no tensor is keeps its name.
pub(super) fn released<'a>(
    read: &BTreeMap<String, String>,
    layers: impl IntoIterator<Item = &'a str>,
) -> BTreeMap<String, String> {
    // Every tail of a tensor's name, and how much of it is before the tail.
    let mut tails: BTreeMap<String, Vec<(usize, &str, &str)>> = BTreeMap::new();
    for (tensor, weight) in read {
        let Some(module) = tensor.strip_suffix(".weight") else {
            continue;
        };
        let starts = std::iter::once(0).chain(module.match_indices('.').map(|(at, _)| at + 1));
        for at in starts {
            let tail = module[at..].replace('.', "_");
            tails.entry(tail).or_default().push((at, module, weight));
        }
    }
    let module_of = |layer: &str| {
        let own = layer.strip_prefix("base_model.model.").unwrap_or(layer);
        let (of, own) = (PARTS.iter())
            .find_map(|&(part, of)| Some((of, own.strip_prefix(part)?)))
            .unwrap_or((Of::Unsaid, own));
        (tails.get(&spelled(own))?.iter())
            .filter(|(_, _, weight)| of.holds(weight))
            .min_by_key(|(before, ..)| *before)
            .map(|(_, module, _)| (*module).to_string())
    };
    (layers.into_iter())
        .map(|layer| {
            let module = module_of(layer).unwrap_or_else(|| layer.to_string());
            (layer.to_string(), module)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file of `tensors`, every value of one of them one number, stating
    /// `says` in its header.
    fn file(tensors: &[(&str, &[usize], f32)], says: &[(&str, &str)]) -> tempfile::NamedTempFile {
        let (mut header, mut bytes) = (serde_json::Map::new(), Vec::<u8>::new());
        let says: BTreeMap<_, _> = says.iter().copied().collect();
        header.insert("__metadata__".to_string(), serde_json::json!(says));
        for (name, shape, value) in tensors {
            let from = bytes.len();
            bytes.extend((0..shape.iter().product()).flat_map(|_: usize| value.to_le_bytes()));
            let entry = serde_json::json!({
                "dtype": "F32", "shape": shape, "data_offsets": [from, bytes.len()],
            });
            header.insert((*name).to_string(), entry);
        }
        let header = serde_json::to_vec(&header).unwrap();
        let file = tempfile::Builder::new()
            .suffix(".safetensors")
            .tempfile()
            .unwrap();
        let whole = [&(header.len() as u64).to_le_bytes()[..], &header, &bytes].concat();
        std::fs::write(file.path(), whole).unwrap();
        file
    }

    const SCALED: &str = r#"{"unet.r": 2, "unet.lora_alpha": 1, "unet.use_rslora": false}"#;

    /// SDXL's U-Net by either codebase's names and by each way a trainer
    /// writes them, and its two text encoders, whose layers are named alike:
    /// the second's as the single file holds them too, three in one tensor.
    #[test]
    fn a_trainer_s_names_find_the_layers_they_are_of() {
        let program = crate::catalog::open_spec("sdxl").unwrap();
        let q = "transformer_blocks_0_attn2_to_q";
        for (layer, halves, says, path, scale) in [
            (
                format!("lora_unet_input_blocks_4_1_{q}"),
                ["lora_down", "lora_up"],
                None,
                "unet.down_attn.1.0.blocks.0.attn2_q",
                1.0,
            ),
            (
                format!("lora_unet_down_blocks_1_attentions_0_{q}"),
                ["lora_down", "lora_up"],
                None,
                "unet.down_attn.1.0.blocks.0.attn2_q",
                1.0,
            ),
            (
                "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_q".to_string(),
                ["lora_A", "lora_B"],
                Some(SCALED),
                "unet.down_attn.1.0.blocks.0.attn2_q",
                0.5,
            ),
            (
                "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.processor.to_q"
                    .to_string(),
                ["lora.down", "lora.up"],
                None,
                "unet.down_attn.1.0.blocks.0.attn2_q",
                1.0,
            ),
            (
                "lora_te1_text_model_encoder_layers_3_self_attn_q_proj".to_string(),
                ["lora_down", "lora_up"],
                None,
                "te1.layers.3.q",
                1.0,
            ),
            (
                "text_encoder_2.text_model.encoder.layers.3.self_attn.q_proj".to_string(),
                ["lora_linear_layer.down", "lora_linear_layer.up"],
                None,
                "te2.layers.3.q",
                1.0,
            ),
        ] {
            let linears = program.read_linears().unwrap();
            let [outputs, inputs] = linears.iter().find(|at| at.path == path).unwrap().shape;
            let [down, up] = halves.map(|half| format!("{layer}.{half}.weight"));
            let says: Vec<_> = says
                .map(|text| ("lora_adapter_metadata", text))
                .into_iter()
                .collect();
            let held = file(
                &[(&down, &[2, inputs], 1.0), (&up, &[outputs, 2], 3.0)],
                &says,
            );
            assert!(Adapter::is_one(held.path()), "{layer}");
            let fitted = Adapter::read(held.path()).unwrap().onto(&program);
            let fitted = fitted.unwrap_or_else(|why| panic!("{layer}: {}", why.0));
            assert_eq!(fitted.ranks().collect::<Vec<_>>(), [(path, 2)], "{layer}");
            let up = fitted
                .plane(&format!("{path}.lora_b"), &[outputs, 2])
                .unwrap();
            assert!(up.iter().all(|&x| x == 3.0 * scale), "{layer}");
        }
    }

    /// The models that take a file are those with a layer of each name and
    /// shape in it: SDXL and SD 1.5 name some layers alike, of other widths.
    #[test]
    fn a_file_s_models_are_those_that_take_every_layer() {
        let layer = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k";
        let (a, b) = (
            format!("{layer}.lora_down.weight"),
            format!("{layer}.lora_up.weight"),
        );
        for (context, model) in [(2048, "sdxl"), (768, "sd15")] {
            let held = file(&[(&a, &[4, context], 1.0), (&b, &[640, 4], 1.0)], &[]);
            assert_eq!(Adapter::read(held.path()).unwrap().models(), [model]);
        }
    }

    /// `alpha` over the rank scales a layer, a convolution of one pixel is the
    /// matrix it is, and what no matrix product is corrected by is refused by
    /// what it is.
    #[test]
    fn a_trainer_s_file_is_read_as_it_says_or_refused() {
        let program = crate::catalog::open_spec("sd15").unwrap();
        let layer = "lora_unet_down_blocks_0_attentions_0_proj_in";
        let of = |name: &str| format!("{layer}.{name}");
        let pair = |tail: &[usize], outputs: usize| {
            let down = [&[4, 320], tail].concat();
            let up = [&[outputs, 4][..], &vec![1; tail.len()]].concat();
            let (a, b) = (of("lora_down.weight"), of("lora_up.weight"));
            file(
                &[(&a, &down, 1.0), (&b, &up, 1.0), (&of("alpha"), &[], 2.0)],
                &[],
            )
        };
        let held = pair(&[1, 1], 320);
        let fitted = Adapter::read(held.path()).unwrap().onto(&program).unwrap();
        let up = fitted
            .plane("unet.down_attn.0.0.proj_in.lora_b", &[320, 4])
            .unwrap();
        assert!(up.iter().all(|&x| x == 0.5));

        let refused = |file: &tempfile::NamedTempFile| {
            let read = Adapter::read(file.path()).and_then(|held| held.onto(&program));
            read.expect_err("it is refused").0
        };
        assert!(refused(&pair(&[3, 3], 320)).contains("a convolution's kernel of 3 x 3"));
        assert!(refused(&pair(&[1, 1], 640)).contains("proj_in"));
        for (name, what) in [
            (of("dora_scale"), "a DoRA"),
            (of("hada_w1_a"), "a LoHa"),
            (of("lora_down.weight"), "one half of a pair"),
            ("model.norm.weight".to_string(), "no part of a LoRA"),
        ] {
            let said = refused(&file(&[(&name, &[4, 320], 1.0)], &[]));
            assert!(said.contains(what), "{said}");
        }
        let strange = "lora_unet_nowhere_7";
        let (a, b) = (
            format!("{strange}.lora_down.weight"),
            format!("{strange}.lora_up.weight"),
        );
        let said = refused(&file(&[(&a, &[4, 8], 1.0), (&b, &[8, 4], 1.0)], &[]));
        assert!(
            said.contains(strange) && said.contains("reads no such tensor"),
            "{said}"
        );
    }
}

//! A diffusion family (FLUX, as a diffusers pipeline): read whole from a
//! release of its smallest size, its tensors spelled as its published
//! release names them, each at the shape its weight is declared at, values
//! zero.

use poem::star::Knobs;

use crate::common::{Dtype, Release, lands, reads_slot, reads_whole, reads_whole_but};

/// A program's weights, by their canonical names: each one's shape and
/// dtype as the program declares them.
pub type Params = std::collections::BTreeMap<String, (Vec<u64>, poem::Dtype)>;

/// The weights the program `models/<arch>` makes of `args` declares.
fn params_of(arch: &str, args: &[&str]) -> Params {
    crate::common::program(arch, args)
        .declared_weights(&Knobs::default(), &[])
        .unwrap_or_else(|why| panic!("{arch} {args:?} declares its weights: {why}"))
        .into_iter()
        .map(|w| (w.name, (w.shape, w.dtype)))
        .collect()
}

/// A release's tensors as they are spelled, each at its dtype.
#[derive(Default)]
pub struct Tensors(pub Vec<(String, Vec<u64>, &'static str)>);

impl Tensors {
    pub fn put_as(&mut self, name: impl Into<String>, shape: &[u64], dtype: &'static str) {
        self.0.push((name.into(), shape.to_vec(), dtype));
    }

    /// These, zero-valued, as a release on disk.
    pub fn written(self) -> Release {
        let mut held = crate::common::Tensors::new("");
        for (name, shape, dtype) in self.0 {
            let dtype = match dtype {
                "F32" => Dtype::F32,
                "BF16" => Dtype::BF16,
                other => panic!("`{name}` is stored at {other}"),
            };
            let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            held.put_as(name, &shape, dtype);
        }
        held.release()
    }
}

/// The program `models/<arch>` of `args` reads the release `spelled`
/// spells of its weights whole.
fn reads_spelled(arch: &str, args: &[&str], spelled: impl Fn(&Params) -> Tensors) {
    let release = spelled(&params_of(arch, args)).written();
    reads_whole(arch, args, &release);
}

#[test]
fn flux() {
    reads_spelled("flux.poem", &["size=dev"], flux_spelled);
}

/// A release's tensors spelled from a deployment's weights: `names` gives,
/// for each weight (its path and shape), the tensors the release stores it
/// in (none for a weight no checkpoint holds: a constant), each at its
/// shape; a tensor two weights read is written once. Each is stored f32
/// where its weight is, bf16 otherwise.
pub fn release(
    params: &Params,
    names: impl Fn(&Params, &str, &[u64]) -> Vec<(String, Vec<u64>)>,
) -> Tensors {
    let mut seen: std::collections::BTreeMap<String, Vec<u64>> = Default::default();
    let mut t = Tensors::default();
    for (path, (shape, dtype)) in params {
        for (name, at) in names(params, path, shape) {
            if let Some(was) = seen.get(&name) {
                assert_eq!(was, &at, "`{name}` is stored at two shapes");
                continue;
            }
            seen.insert(name.clone(), at.clone());
            let stored = if *dtype == poem::Dtype::F32 {
                "F32"
            } else {
                "BF16"
            };
            t.put_as(name, &at, stored);
        }
    }
    t
}

/// The shape of the weight at `path`.
pub fn shape<'a>(params: &'a Params, path: &str) -> &'a [u64] {
    &params
        .get(path)
        .unwrap_or_else(|| panic!("no weight `{path}`"))
        .0
}

/// `path` renamed by the first of `rules` (a weight's path pattern, the
/// release's name for it) whose pattern it matches: each `{}` in a pattern
/// matches one dot-separated segment of digits, and fills the next `{}` of
/// the name, in order.
pub fn renamed(path: &str, rules: &[(&str, &str)]) -> Option<String> {
    let segments: Vec<&str> = path.split('.').collect();
    'rule: for (pattern, name) in rules {
        let want: Vec<&str> = pattern.split('.').collect();
        if want.len() != segments.len() {
            continue;
        }
        let mut caught = Vec::new();
        for (w, s) in want.iter().zip(&segments) {
            if *w == "{}" {
                if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                    continue 'rule;
                }
                caught.push(*s);
            } else if w != s {
                continue 'rule;
            }
        }
        let mut out = String::new();
        let mut rest = *name;
        for c in caught {
            let at = rest
                .find("{}")
                .expect("a name fills each `{}` its pattern catches");
            out.push_str(&rest[..at]);
            out.push_str(c);
            rest = &rest[at + 2..];
        }
        out.push_str(rest);
        return Some(out);
    }
    None
}

/// Owned rules as borrowed pairs.
pub fn borrowed(rules: &[(String, String)]) -> Vec<(&str, &str)> {
    rules
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect()
}

/// The release's name of the weight at `path` by `stems`, rules on a
/// module's path: a weight `stem.w` (or the bare `stem`, a projection with
/// no bias) is the release's `name.weight`, `stem.bias` its `name.bias`.
pub fn stemmed(path: &str, stems: &[(&str, &str)]) -> Option<String> {
    if let Some(name) = renamed(path, stems) {
        return Some(format!("{name}.weight"));
    }
    let (stem, leaf) = path.rsplit_once('.')?;
    let suffix = match leaf {
        "w" => "weight",
        "bias" => "bias",
        _ => return None,
    };
    renamed(stem, stems).map(|name| format!("{name}.{suffix}"))
}

/// Each weight named by `exact` (whole paths, the release's whole names;
/// an empty name for a weight no release holds) or else by `stems`
/// ([`stemmed`]), stored at its own shape; one neither names panics.
pub fn by_names<'r>(
    exact: &'r [(&'r str, &'r str)],
    stems: &'r [(&'r str, &'r str)],
) -> impl Fn(&Params, &str, &[u64]) -> Vec<(String, Vec<u64>)> + 'r {
    move |_, path, shape| {
        let name = renamed(path, exact)
            .or_else(|| stemmed(path, stems))
            .unwrap_or_else(|| panic!("no rule names `{path}`"));
        if name.is_empty() {
            return Vec::new();
        }
        vec![(name, shape.to_vec())]
    }
}

/// Stems of a diffusers AutoencoderKL (group-normed resnets, a mid block
/// attending with `to_q`/`to_k`/`to_v`/`to_out.0`) under `vae.`.
pub const VAE_KL: &[(&str, &str)] = &[
    ("vae.dec_in", "vae.decoder.conv_in"),
    ("vae.dec_norm", "vae.decoder.conv_norm_out"),
    ("vae.dec_out", "vae.decoder.conv_out"),
    (
        "vae.dec_up_conv.{}",
        "vae.decoder.up_blocks.{}.upsamplers.0.conv",
    ),
    (
        "vae.dec_up_res.{}.{}.norm1",
        "vae.decoder.up_blocks.{}.resnets.{}.norm1",
    ),
    (
        "vae.dec_up_res.{}.{}.norm2",
        "vae.decoder.up_blocks.{}.resnets.{}.norm2",
    ),
    (
        "vae.dec_up_res.{}.{}.conv1",
        "vae.decoder.up_blocks.{}.resnets.{}.conv1",
    ),
    (
        "vae.dec_up_res.{}.{}.conv2",
        "vae.decoder.up_blocks.{}.resnets.{}.conv2",
    ),
    (
        "vae.dec_up_res.{}.{}.shortcut",
        "vae.decoder.up_blocks.{}.resnets.{}.conv_shortcut",
    ),
    ("vae.enc_in", "vae.encoder.conv_in"),
    ("vae.enc_norm", "vae.encoder.conv_norm_out"),
    ("vae.enc_out", "vae.encoder.conv_out"),
    (
        "vae.enc_dn_conv.{}",
        "vae.encoder.down_blocks.{}.downsamplers.0.conv",
    ),
    (
        "vae.enc_dn_res.{}.{}.norm1",
        "vae.encoder.down_blocks.{}.resnets.{}.norm1",
    ),
    (
        "vae.enc_dn_res.{}.{}.norm2",
        "vae.encoder.down_blocks.{}.resnets.{}.norm2",
    ),
    (
        "vae.enc_dn_res.{}.{}.conv1",
        "vae.encoder.down_blocks.{}.resnets.{}.conv1",
    ),
    (
        "vae.enc_dn_res.{}.{}.conv2",
        "vae.encoder.down_blocks.{}.resnets.{}.conv2",
    ),
    (
        "vae.enc_dn_res.{}.{}.shortcut",
        "vae.encoder.down_blocks.{}.resnets.{}.conv_shortcut",
    ),
    (
        "vae.dec_mid.res0.norm1",
        "vae.decoder.mid_block.resnets.0.norm1",
    ),
    (
        "vae.dec_mid.res0.norm2",
        "vae.decoder.mid_block.resnets.0.norm2",
    ),
    (
        "vae.dec_mid.res0.conv1",
        "vae.decoder.mid_block.resnets.0.conv1",
    ),
    (
        "vae.dec_mid.res0.conv2",
        "vae.decoder.mid_block.resnets.0.conv2",
    ),
    (
        "vae.dec_mid.res1.norm1",
        "vae.decoder.mid_block.resnets.1.norm1",
    ),
    (
        "vae.dec_mid.res1.norm2",
        "vae.decoder.mid_block.resnets.1.norm2",
    ),
    (
        "vae.dec_mid.res1.conv1",
        "vae.decoder.mid_block.resnets.1.conv1",
    ),
    (
        "vae.dec_mid.res1.conv2",
        "vae.decoder.mid_block.resnets.1.conv2",
    ),
    (
        "vae.dec_mid.norm",
        "vae.decoder.mid_block.attentions.0.group_norm",
    ),
    ("vae.dec_mid.q", "vae.decoder.mid_block.attentions.0.to_q"),
    ("vae.dec_mid.k", "vae.decoder.mid_block.attentions.0.to_k"),
    ("vae.dec_mid.v", "vae.decoder.mid_block.attentions.0.to_v"),
    (
        "vae.dec_mid.out",
        "vae.decoder.mid_block.attentions.0.to_out.0",
    ),
    (
        "vae.enc_mid.res0.norm1",
        "vae.encoder.mid_block.resnets.0.norm1",
    ),
    (
        "vae.enc_mid.res0.norm2",
        "vae.encoder.mid_block.resnets.0.norm2",
    ),
    (
        "vae.enc_mid.res0.conv1",
        "vae.encoder.mid_block.resnets.0.conv1",
    ),
    (
        "vae.enc_mid.res0.conv2",
        "vae.encoder.mid_block.resnets.0.conv2",
    ),
    (
        "vae.enc_mid.res1.norm1",
        "vae.encoder.mid_block.resnets.1.norm1",
    ),
    (
        "vae.enc_mid.res1.norm2",
        "vae.encoder.mid_block.resnets.1.norm2",
    ),
    (
        "vae.enc_mid.res1.conv1",
        "vae.encoder.mid_block.resnets.1.conv1",
    ),
    (
        "vae.enc_mid.res1.conv2",
        "vae.encoder.mid_block.resnets.1.conv2",
    ),
    (
        "vae.enc_mid.norm",
        "vae.encoder.mid_block.attentions.0.group_norm",
    ),
    ("vae.enc_mid.q", "vae.encoder.mid_block.attentions.0.to_q"),
    ("vae.enc_mid.k", "vae.encoder.mid_block.attentions.0.to_k"),
    ("vae.enc_mid.v", "vae.encoder.mid_block.attentions.0.to_v"),
    (
        "vae.enc_mid.out",
        "vae.encoder.mid_block.attentions.0.to_out.0",
    ),
];

/// Stems of a CLIP text model under the state's `clip.` (or `field.`),
/// the release's `te.text_model.` (or `prefix`).
pub fn clip_stems(field: &str, prefix: &str) -> Vec<(String, String)> {
    let mut out = vec![
        (
            format!("{field}.embed"),
            format!("{prefix}embeddings.token_embedding"),
        ),
        (
            format!("{field}.pos_embed"),
            format!("{prefix}embeddings.position_embedding"),
        ),
        (
            format!("{field}.final_norm"),
            format!("{prefix}final_layer_norm"),
        ),
    ];
    for (a, b) in [
        ("norm1", "layer_norm1"),
        ("norm2", "layer_norm2"),
        ("q", "self_attn.q_proj"),
        ("k", "self_attn.k_proj"),
        ("v", "self_attn.v_proj"),
        ("o", "self_attn.out_proj"),
        ("fc1", "mlp.fc1"),
        ("fc2", "mlp.fc2"),
    ] {
        out.push((
            format!("{field}.layers.{{}}.{a}"),
            format!("{prefix}encoder.layers.{{}}.{b}"),
        ));
    }
    out
}

/// Stems of a T5 encoder under the state's `field.`, the release's `prefix`.
pub fn t5_stems(field: &str, prefix: &str) -> Vec<(String, String)> {
    let mut out = vec![
        (format!("{field}.embed"), format!("{prefix}shared")),
        (
            format!("{field}.rel_bias"),
            format!("{prefix}encoder.block.0.layer.0.SelfAttention.relative_attention_bias"),
        ),
        (
            format!("{field}.final_norm"),
            format!("{prefix}encoder.final_layer_norm"),
        ),
    ];
    for (a, b) in [
        ("attn_norm", "layer.0.layer_norm"),
        ("q", "layer.0.SelfAttention.q"),
        ("k", "layer.0.SelfAttention.k"),
        ("v", "layer.0.SelfAttention.v"),
        ("o", "layer.0.SelfAttention.o"),
        ("ffn_norm", "layer.1.layer_norm"),
        ("wi_0", "layer.1.DenseReluDense.wi_0"),
        ("wi_1", "layer.1.DenseReluDense.wi_1"),
        ("wo", "layer.1.DenseReluDense.wo"),
    ] {
        out.push((
            format!("{field}.layers.{{}}.{a}"),
            format!("{prefix}encoder.block.{{}}.{b}"),
        ));
    }
    out
}

/// Stems of FLUX.1's diffusers transformer under `dit.`.
const FLUX_DIT: &[(&str, &str)] = &[
    ("dit.x_embed", "dit.x_embedder"),
    ("dit.context_embed", "dit.context_embedder"),
    (
        "dit.t_embed.linear_1",
        "dit.time_text_embed.timestep_embedder.linear_1",
    ),
    (
        "dit.t_embed.linear_2",
        "dit.time_text_embed.timestep_embedder.linear_2",
    ),
    (
        "dit.vec_embed.linear_1",
        "dit.time_text_embed.text_embedder.linear_1",
    ),
    (
        "dit.vec_embed.linear_2",
        "dit.time_text_embed.text_embedder.linear_2",
    ),
    (
        "dit.g_embed.linear_1",
        "dit.time_text_embed.guidance_embedder.linear_1",
    ),
    (
        "dit.g_embed.linear_2",
        "dit.time_text_embed.guidance_embedder.linear_2",
    ),
    (
        "dit.double.{}.img.mod",
        "dit.transformer_blocks.{}.norm1.linear",
    ),
    ("dit.double.{}.img.q", "dit.transformer_blocks.{}.attn.to_q"),
    ("dit.double.{}.img.k", "dit.transformer_blocks.{}.attn.to_k"),
    ("dit.double.{}.img.v", "dit.transformer_blocks.{}.attn.to_v"),
    (
        "dit.double.{}.img.q_norm",
        "dit.transformer_blocks.{}.attn.norm_q",
    ),
    (
        "dit.double.{}.img.k_norm",
        "dit.transformer_blocks.{}.attn.norm_k",
    ),
    (
        "dit.double.{}.img.out",
        "dit.transformer_blocks.{}.attn.to_out.0",
    ),
    (
        "dit.double.{}.img.ff_in",
        "dit.transformer_blocks.{}.ff.net.0.proj",
    ),
    (
        "dit.double.{}.img.ff_out",
        "dit.transformer_blocks.{}.ff.net.2",
    ),
    (
        "dit.double.{}.txt.mod",
        "dit.transformer_blocks.{}.norm1_context.linear",
    ),
    (
        "dit.double.{}.txt.q",
        "dit.transformer_blocks.{}.attn.add_q_proj",
    ),
    (
        "dit.double.{}.txt.k",
        "dit.transformer_blocks.{}.attn.add_k_proj",
    ),
    (
        "dit.double.{}.txt.v",
        "dit.transformer_blocks.{}.attn.add_v_proj",
    ),
    (
        "dit.double.{}.txt.q_norm",
        "dit.transformer_blocks.{}.attn.norm_added_q",
    ),
    (
        "dit.double.{}.txt.k_norm",
        "dit.transformer_blocks.{}.attn.norm_added_k",
    ),
    (
        "dit.double.{}.txt.out",
        "dit.transformer_blocks.{}.attn.to_add_out",
    ),
    (
        "dit.double.{}.txt.ff_in",
        "dit.transformer_blocks.{}.ff_context.net.0.proj",
    ),
    (
        "dit.double.{}.txt.ff_out",
        "dit.transformer_blocks.{}.ff_context.net.2",
    ),
    (
        "dit.single.{}.mod",
        "dit.single_transformer_blocks.{}.norm.linear",
    ),
    (
        "dit.single.{}.q",
        "dit.single_transformer_blocks.{}.attn.to_q",
    ),
    (
        "dit.single.{}.k",
        "dit.single_transformer_blocks.{}.attn.to_k",
    ),
    (
        "dit.single.{}.v",
        "dit.single_transformer_blocks.{}.attn.to_v",
    ),
    (
        "dit.single.{}.q_norm",
        "dit.single_transformer_blocks.{}.attn.norm_q",
    ),
    (
        "dit.single.{}.k_norm",
        "dit.single_transformer_blocks.{}.attn.norm_k",
    ),
    (
        "dit.single.{}.mlp_in",
        "dit.single_transformer_blocks.{}.proj_mlp",
    ),
    ("dit.norm_out", "dit.norm_out.linear"),
    ("dit.proj_out", "dit.proj_out"),
];

pub fn flux_spelled(params: &Params) -> Tensors {
    let mut stems: Vec<(String, String)> = FLUX_DIT
        .iter()
        .chain(VAE_KL)
        .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
        .collect();
    stems.extend(clip_stems("clip", "te.text_model."));
    stems.extend(t5_stems("te", "te2."));
    let stems = borrowed(&stems);
    let plain = by_names(&[], &stems);
    release(
        params,
        kernels(
            |p, path, at| {
                single_proj_out(p, path, at, "dit.single", "dit.single_transformer_blocks")
                    .unwrap_or_else(|| plain(p, path, at))
            },
            2,
        ),
    )
}

/// A VAE weight's shape as its release stores it, from the flattened shape
/// the state holds it at: a convolution's kernel `[out, in, k..]` (`dims`
/// spatial axes, `3` wide but for a shortcut's, a quant conv's, a Wan
/// attention's and a Wan VAE's top-level `conv1`/`conv2`, which are `1`
/// wide; a Wan resampler's `resample.1` is 2D), a Wan RMS norm's `gamma`
/// `[c, 1, ..]`. Any other tensor (a linear, a group norm's) as it is.
pub fn natural(name: &str, at: &[u64], dims: usize) -> Vec<u64> {
    if dims == 0 || !name.starts_with("vae.") {
        return at.to_vec();
    }
    let attention = name.contains("middle.1.") || name.contains(".attentions.");
    if name.ends_with(".gamma") {
        let ones = if attention { 2 } else { dims };
        return [&at[..1], &vec![1; ones][..]].concat();
    }
    let linear = [
        "to_q.",
        "to_k.",
        "to_v.",
        "to_out.",
        ".transformer_blocks.",
        ".proj_in.",
        ".proj_out.",
    ]
    .iter()
    .any(|l| name.contains(l));
    if !name.ends_with(".weight") || at.len() != 2 || linear {
        return at.to_vec();
    }
    if name.contains(".time_conv.") {
        // A Wan resampler's temporal convolution, `[3, 1, 1]`.
        assert_eq!(at[1] % 3, 0, "`{name}` {at:?} is no temporal kernel");
        return vec![at[0], at[1] / 3, 3, 1, 1];
    }
    let pointwise = name.contains("shortcut")
        || name.contains("quant_conv")
        || name.contains("to_qkv")
        || name.contains(".proj.")
        || matches!(name, "vae.conv1.weight" | "vae.conv2.weight");
    let dims = if attention || name.contains("resample.") {
        2
    } else {
        dims
    };
    let k: u64 = if pointwise { 1 } else { 3 };
    let window = k.pow(dims as u32);
    assert_eq!(
        at[1] % window,
        0,
        "`{name}` {at:?} is no {dims}D kernel {k} wide"
    );
    [&[at[0], at[1] / window][..], &vec![k; dims][..]].concat()
}

/// `names` with each VAE weight stored at its [`natural`] shape.
pub fn kernels<'n>(
    names: impl Fn(&Params, &str, &[u64]) -> Vec<(String, Vec<u64>)> + 'n,
    dims: usize,
) -> impl Fn(&Params, &str, &[u64]) -> Vec<(String, Vec<u64>)> + 'n {
    move |p, path, at| {
        names(p, path, at)
            .into_iter()
            .map(|(name, at)| {
                let at = natural(&name, &at, dims);
                (name, at)
            })
            .collect()
    }
}

/// A single-stream block's attention and MLP output projections as the one
/// `proj_out` a diffusers release stores (`[dim, dim + inter]`, the
/// attention's columns first, its bias the attention's), for the state's
/// `{field}.{i}.out_attn` and `.out_mlp`, the release's `{block}.{i}.`.
fn single_proj_out(
    params: &Params,
    path: &str,
    at: &[u64],
    field: &str,
    block: &str,
) -> Option<Vec<(String, Vec<u64>)>> {
    let rest = path.strip_prefix(field)?.strip_prefix('.')?;
    let (i, tail) = rest.split_once('.')?;
    let name = |leaf: &str| format!("{block}.{i}.proj_out.{leaf}");
    match tail {
        "out_attn.w" | "out_mlp" => {
            let attn = shape(params, &format!("{field}.{i}.out_attn.w"));
            let mlp = shape(params, &format!("{field}.{i}.out_mlp"));
            Some(vec![(name("weight"), vec![attn[0], attn[1] + mlp[1]])])
        }
        "out_attn.bias" => Some(vec![(name("bias"), at.to_vec())]),
        _ => None,
    }
}

#[test]
fn sdxl() {
    reads_spelled("sdxl.poem", &[], |params| sdxl_spelled(params, false));
}

/// Stability's one file of it: its U-Net's blocks counted in two runs, its
/// second encoder as OpenCLIP names it, its VAE as the code it was trained
/// by does.
#[test]
fn sdxl_single_file() {
    reads_spelled("sdxl.poem", &[], |params| sdxl_spelled(params, true));
}

/// A LoRA of the family names a layer of the U-Net as either codebase does
/// and one of an encoder as transformers does, under what each tool puts
/// before the part's: every matrix of the three is reached by them all.
#[test]
fn sdxl_loras_name_its_layers() {
    let program = crate::common::program("sdxl.poem", &[]);
    let names = (program.lora_names())
        .expect("its importer states them")
        .expect("it reads LoRAs");
    let unet = [false, true].map(|single_file| {
        let at = if single_file {
            "model.diffusion_model."
        } else {
            "unet."
        };
        (at, sdxl_unet_stems(single_file))
    });
    let encoder = |te: &str| [("", clip_stems(te, "text_model."))];
    let tools = |part: &str| -> &[&str] {
        match part {
            "unet" => &["lora_unet_", "unet.", "diffusion_model.", ""],
            "te1" => &["lora_te1_", "text_encoder."],
            _ => &["lora_te2_", "text_encoder_2."],
        }
    };
    let (te1, te2) = (encoder("te1"), encoder("te2"));
    let mut reached = 0;
    for (path, (shape, _)) in &params_of("sdxl.poem", &[]) {
        let part = path.split('.').next().expect("a path has a first field");
        let spellings: &[(&str, Vec<(String, String)>)] = match part {
            "unet" => &unet,
            "te1" => &te1,
            "te2" if path != "te2.text_proj" => &te2,
            _ => continue,
        };
        if shape.len() != 2 || path.ends_with("pos_embed") {
            continue;
        }
        for (at, stems) in spellings {
            let name = stemmed(path, &borrowed(stems))
                .unwrap_or_else(|| panic!("no codebase names `{path}`"));
            let name = name.strip_prefix(at).expect("it is under its prefix");
            for tool in tools(part) {
                let held = names.get(&format!("{tool}{name}"));
                let held = held.map(|w| (w.name.as_str(), &w.shape));
                assert_eq!(held, Some((path.as_str(), shape)), "`{tool}{name}`");
                reached += 1;
            }
        }
    }
    assert!(reached > 8 * 700, "it reached {reached} names");
    let none = crate::common::program("flux.poem", &["size=dev"]).lora_names();
    assert!(none.expect("it is asked").is_none(), "FLUX states none yet");
}

/// A tune that predicts velocity holds SDXL Base's weights and says what it
/// is by one more tensor, named for it: it is refused, not read as Base.
#[test]
#[should_panic(expected = "predicts velocity")]
fn sdxl_single_file_of_another_schedule_is_refused() {
    reads_spelled("sdxl.poem", &[], |params| {
        let mut held = sdxl_spelled(params, true);
        held.put_as("v_pred", &[0], "F32");
        held
    });
}

/// The single file with a VAE imported in place of its own (`ztensor import
/// --vae`): the VAE is read where a pipeline's is, as diffusers names it.
#[test]
fn sdxl_single_file_with_another_vae() {
    reads_spelled("sdxl.poem", &[], sdxl_with_another_vae);
}

/// SD 1.5's VAE has SDXL's very shapes, and decodes latents of another
/// scale: one that states its scale is refused.
#[test]
#[should_panic(expected = "`vae.scaling_factor` as 0.18215")]
fn sdxl_refuses_a_vae_of_another_scale() {
    let release = sdxl_with_another_vae(&params_of("sdxl.poem", &[]))
        .written()
        .with_file("config.json", r#"{"vae": {"scaling_factor": 0.18215}}"#);
    reads_whole("sdxl.poem", &[], &release);
}

/// A VAE imported beside the release's own under a name (`ztensor import
/// --vae NAME=PATH`), onto the program holding one of that name, whichever
/// way either is spelled.
#[test]
fn sdxl_with_a_named_vae() {
    for (single_file, named_as_file) in [(true, false), (false, true)] {
        let release = sdxl_beside_a_named_vae(single_file, named_as_file).written();
        reads_whole("sdxl.poem", &["vaes=soft"], &release);
    }
}

#[test]
#[should_panic(expected = "`vaes.soft.scaling_factor` as 0.18215")]
fn sdxl_refuses_a_named_vae_of_another_scale() {
    let release = sdxl_beside_a_named_vae(true, false).written().with_file(
        "config.json",
        r#"{"vaes": {"soft": {"scaling_factor": 0.18215}}}"#,
    );
    reads_whole("sdxl.poem", &["vaes=soft"], &release);
}

/// An IP-Adapter and its image encoder imported beside the release (`ztensor
/// import --look PATH`), onto the program holding one: each attention's keys
/// and values by its number among diffusers' processors, the middle block's
/// after the up blocks'.
#[test]
fn sdxl_with_a_look() {
    let blocks = [
        ("unet.down_attn.1.0", 2),
        ("unet.down_attn.1.1", 2),
        ("unet.down_attn.2.0", 10),
        ("unet.down_attn.2.1", 10),
        ("unet.up_attn.0.0", 10),
        ("unet.up_attn.0.1", 10),
        ("unet.up_attn.0.2", 10),
        ("unet.up_attn.1.0", 2),
        ("unet.up_attn.1.1", 2),
        ("unet.up_attn.1.2", 2),
        ("unet.mid_attn", 10),
    ];
    let look = look_spelled("sdxl.poem", "look=bigg", &blocks);
    for (n, width) in [(1, 640), (9, 1280), (49, 1280), (119, 640), (139, 1280)] {
        assert_eq!(keys_of(&look, n), [width, 2048], "{n}");
    }
    for single_file in [true, false] {
        let mut held = sdxl_spelled(&params_of("sdxl.poem", &[]), single_file);
        (held.0).extend(look.0.iter().cloned());
        reads_whole("sdxl.poem", &["look=bigg"], &held.written());
    }
}

/// The same of SD 1.5, whose adapters read a picture by the smaller encoder or by SDXL's.
#[test]
fn sd15_with_a_look() {
    let blocks = [
        ("unet.down_attn.0.0", 1),
        ("unet.down_attn.0.1", 1),
        ("unet.down_attn.1.0", 1),
        ("unet.down_attn.1.1", 1),
        ("unet.down_attn.2.0", 1),
        ("unet.down_attn.2.1", 1),
        ("unet.up_attn.1.0", 1),
        ("unet.up_attn.1.1", 1),
        ("unet.up_attn.1.2", 1),
        ("unet.up_attn.2.0", 1),
        ("unet.up_attn.2.1", 1),
        ("unet.up_attn.2.2", 1),
        ("unet.up_attn.3.0", 1),
        ("unet.up_attn.3.1", 1),
        ("unet.up_attn.3.2", 1),
        ("unet.mid_attn", 1),
    ];
    for encoder in ["look=vit_h", "look=bigg"] {
        let look = look_spelled("sd15.poem", encoder, &blocks);
        // (as h94/IP-Adapter's `ip-adapter_sd15` holds them)
        for (n, width) in [
            (1, 320),
            (5, 640),
            (13, 1280),
            (19, 640),
            (29, 320),
            (31, 1280),
        ] {
            assert_eq!(keys_of(&look, n), [width, 768], "{n}");
        }
        for single_file in [true, false] {
            let mut held = sd15_as(&params_of("sd15.poem", &[]), single_file, "text_model.");
            (held.0).extend(look.0.iter().cloned());
            reads_whole("sd15.poem", &[encoder], &held.written());
        }
    }
}

/// A ControlNet of SDXL and of SD 1.5 by itself, by the names diffusers writes
/// and by its makers' code's, under `control_model.` or under nothing: all of
/// it is read, onto every weight of the program's first slot. The release of
/// the model the slot is in holds none of it.
#[test]
fn a_control_by_itself_is_what_a_slot_holds() {
    for entry in ["sdxl.poem", "sd15.poem"] {
        for (makers, kept_at) in [(false, ""), (true, "control_model."), (true, "")] {
            let held = control_spelled(entry, makers, kept_at).written();
            reads_slot(
                entry,
                &["controls=2"],
                &held,
                "controls",
                "control.0",
                false,
            );
        }
    }
}

/// A union ControlNet of SDXL, of six kinds of picture and of eight, as its makers write it: a
/// plain one's weights by diffusers' names, and the part that reads which kind a picture is.
#[test]
fn a_union_control_holds_the_part_of_a_slot_others_leave_out() {
    for kinds in [6, 8] {
        let mut held = control_spelled("sdxl.poem", false, "");
        let mut put = |name: &str, shape: &[u64]| {
            held.put_as(name, shape, "BF16");
        };
        let layer = "transformer_layes.0";
        put("task_embedding", &[kinds, 320]);
        put(&format!("{layer}.attn.in_proj_weight"), &[960, 320]);
        put(&format!("{layer}.attn.in_proj_bias"), &[960]);
        for norm in ["ln_1", "ln_2"] {
            put(&format!("{layer}.{norm}.weight"), &[320]);
            put(&format!("{layer}.{norm}.bias"), &[320]);
        }
        for (stem, wide, from) in [
            (format!("{layer}.attn.out_proj"), 320, 320),
            (format!("{layer}.mlp.c_fc"), 1280, 320),
            (format!("{layer}.mlp.c_proj"), 320, 1280),
            ("spatial_ch_projs".into(), 320, 320),
            ("control_add_embedding.linear_1".into(), 1280, kinds * 256),
            ("control_add_embedding.linear_2".into(), 1280, 1280),
        ] {
            put(&format!("{stem}.weight"), &[wide, from]);
            put(&format!("{stem}.bias"), &[wide]);
        }
        let held = held.written();
        reads_slot(
            "sdxl.poem",
            &["controls=2"],
            &held,
            "controls",
            "control.0",
            true,
        );
    }
}

/// An upscaler of each depth by itself, by BasicSR's names, under `params_ema.` or under nothing,
/// and by those of the ESRGAN before it: all of it is read, onto every weight of the slot of its
/// depth, by every family that holds one.
#[test]
fn an_upscaler_by_itself_is_what_a_slot_holds() {
    for entry in [
        "sdxl.poem",
        "sd15.poem",
        "krea2.poem",
        "moss_image.poem",
        "anima.poem",
        "flux2.poem",
    ] {
        for (slot, blocks) in [("deep", 23), ("shallow", 6)] {
            for (counted, kept_at) in [(false, ""), (false, "params_ema."), (true, "")] {
                let held = upscaler_spelled(blocks, counted, kept_at).written();
                let slot = format!("upscaler.{slot}");
                reads_slot(entry, &["upscaler=1"], &held, "upscalers", &slot, true);
            }
        }
    }
}

/// An ESRGAN of `blocks`: its layers named under `kept_at`, or, `counted`, in the order they run.
fn upscaler_spelled(blocks: u64, counted: bool, kept_at: &str) -> Tensors {
    let mut held = Tensors(Vec::new());
    let mut put = |named: String, in_order: String, wide: [u64; 2]| {
        let name = if counted {
            in_order
        } else {
            format!("{kept_at}{named}")
        };
        let [to, from] = wide;
        held.put_as(format!("{name}.weight"), &[to, from, 3, 3], "F32");
        held.put_as(format!("{name}.bias"), &[to], "F32");
    };
    put("conv_first".into(), "model.0".into(), [64, 3]);
    for block in 0..blocks {
        for dense in 1..=3 {
            for conv in 1..=5 {
                put(
                    format!("body.{block}.rdb{dense}.conv{conv}"),
                    format!("model.1.sub.{block}.RDB{dense}.conv{conv}.0"),
                    [if conv == 5 { 64 } else { 32 }, 64 + 32 * (conv - 1)],
                );
            }
        }
    }
    put(
        "conv_body".into(),
        format!("model.1.sub.{blocks}"),
        [64, 64],
    );
    put("conv_up1".into(), "model.3".into(), [64, 64]);
    put("conv_up2".into(), "model.6".into(), [64, 64]);
    put("conv_hr".into(), "model.8".into(), [64, 64]);
    put("conv_last".into(), "model.10".into(), [3, 64]);
    held
}

/// A ControlNet of the program `entry`: by its makers' names (`makers`) under
/// `kept_at`, or by diffusers'.
fn control_spelled(entry: &str, makers: bool, kept_at: &str) -> Tensors {
    let (sdxl, at) = (entry == "sdxl.poem", "control.0.");
    let stems = if sdxl {
        sdxl_unet_stems(makers)
    } else {
        sd15_unet_stems(makers)
    };
    let mut stems: Vec<(String, String)> = (stems.into_iter())
        .map(|(field, name)| {
            let bare = name.trim_start_matches("model.diffusion_model.");
            (
                field.replacen("unet.", at, 1),
                format!("{kept_at}{}", bare.trim_start_matches("unet.")),
            )
        })
        .collect();
    let mut put = |field: String, theirs: String, diffusers: String| {
        let name = if makers { theirs } else { diffusers };
        stems.push((format!("{at}{field}"), format!("{kept_at}{name}")));
    };
    let hint = "controlnet_cond_embedding";
    // (the convolutions of its picture, and the places its makers' code keeps them in)
    put(
        "hint_in".into(),
        "input_hint_block.0".into(),
        format!("{hint}.conv_in"),
    );
    for i in 0..3 {
        let block = |of: usize| format!("{hint}.blocks.{of}");
        put(
            format!("hint_keep.{i}"),
            format!("input_hint_block.{}", 4 * i + 2),
            block(2 * i),
        );
        put(
            format!("hint_halve.{i}"),
            format!("input_hint_block.{}", 4 * i + 4),
            block(2 * i + 1),
        );
    }
    put(
        "hint_out".into(),
        "input_hint_block.14".into(),
        format!("{hint}.conv_out"),
    );
    for i in 0..if sdxl { 9 } else { 12 } {
        put(
            format!("zero_down.{i}"),
            format!("zero_convs.{i}.0"),
            format!("controlnet_down_blocks.{i}"),
        );
    }
    put(
        "zero_mid".into(),
        "middle_block_out.0".into(),
        "controlnet_mid_block".into(),
    );

    let stems = borrowed(&stems);
    let plain = by_names(&[], &stems);
    let own: Params = (crate::common::slotted(entry, &["controls=1"]).into_iter())
        .filter(|param| param.placement == poem_ir::ParamPlacement::Slot)
        .map(|param| (param.name, (param.shape, param.dtype)))
        .collect();
    release(&own, |p, path, shape| {
        (plain(p, path, shape).into_iter())
            .map(|(name, shape)| {
                let one_wide = [
                    "zero_convs",
                    "middle_block_out",
                    "controlnet_down_blocks",
                    "controlnet_mid_block",
                ];
                let kernel = name.ends_with(".weight") && shape.len() == 2;
                let shape = if kernel && path.contains(".hint_") {
                    vec![shape[0], shape[1] / 9, 3, 3]
                } else if kernel
                    && (one_wide.iter().any(|zero| name.contains(zero))
                        || !sdxl
                            && (name.ends_with(".proj_in.weight")
                                || name.ends_with(".proj_out.weight")))
                {
                    vec![shape[0], shape[1], 1, 1]
                } else {
                    sdxl_stored(&name, &shape)
                };
                (name, shape)
            })
            .collect()
    })
}

/// What the program `entry` of the look `argument` holds of it, as it is stored under `look.`:
/// `blocks` its attention blocks and how many layers each has, in the order diffusers lists them.
fn look_spelled(entry: &str, argument: &str, blocks: &[(&str, u32)]) -> Tensors {
    let of_the_look: Params = (params_of(entry, &[argument]).iter())
        .filter(|(path, _)| path.starts_with("look.") || path.contains(".look_"))
        .map(|(path, held)| (path.clone(), held.clone()))
        .collect();
    release(&of_the_look, |_, path, at| {
        let (name, at) = look_stored(path, at, blocks);
        vec![(format!("look.{name}"), at)]
    })
}

/// The shape of the keys a look holds for the attention numbered `n`.
fn keys_of(look: &Tensors, n: u32) -> &[u64] {
    let numbered = format!("look.ip_adapter.{n}.to_k_ip.weight");
    let held = look.0.iter().find(|(name, ..)| *name == numbered);
    &held.expect("an attention's keys").1
}

/// Where the weight at `path` of a look is stored, and at which shape.
fn look_stored(path: &str, at: &[u64], blocks: &[(&str, u32)]) -> (String, Vec<u64>) {
    let path = path.strip_suffix(".w").unwrap_or(path);
    if let Some((block, leaf)) = path.split_once(".blocks.") {
        // (the cross-attentions before a block's first)
        let before = blocks.iter().position(|(held, _)| *held == block);
        let before = before.unwrap_or_else(|| panic!("no attention at `{block}`"));
        let before: u32 = blocks[..before].iter().map(|(_, layers)| layers).sum();
        let (layer, leaf) = leaf.split_once('.').expect("a block's weight");
        let n = 2 * (before + layer.parse::<u32>().expect("a layer")) + 1;
        let leaf = match leaf {
            "look_k" => "to_k_ip",
            "look_v" => "to_v_ip",
            other => panic!("a look reads no `{other}`"),
        };
        return (format!("ip_adapter.{n}.{leaf}.weight"), at.to_vec());
    }
    let vision = "vision_model.";
    let exact = [
        ("look.vision.class_embed", "embeddings.class_embedding"),
        ("look.vision.stem.proj", "embeddings.patch_embedding.weight"),
        (
            "look.vision.pos_embed",
            "embeddings.position_embedding.weight",
        ),
    ];
    if path == "look.vision.visual_proj" {
        return ("visual_projection.weight".to_string(), at.to_vec());
    }
    if let Some((_, name)) = exact.iter().find(|(held, _)| *held == path) {
        let at = if path.contains(".stem.") {
            vec![at[0], 3, 14, 14]
        } else {
            at.to_vec()
        };
        return (format!("{vision}{name}"), at);
    }
    let mut stems = vec![
        ("look.proj".to_string(), "image_proj.proj".to_string()),
        ("look.norm".to_string(), "image_proj.norm".to_string()),
        (
            "look.vision.pre_ln".to_string(),
            format!("{vision}pre_layrnorm"),
        ),
        (
            "look.vision.post_ln".to_string(),
            format!("{vision}post_layernorm"),
        ),
    ];
    for (field, name) in [
        ("ln1", "layer_norm1"),
        ("ln2", "layer_norm2"),
        ("q", "self_attn.q_proj"),
        ("k", "self_attn.k_proj"),
        ("v", "self_attn.v_proj"),
        ("o", "self_attn.out_proj"),
        ("fc1", "mlp.fc1"),
        ("fc2", "mlp.fc2"),
    ] {
        stems.push((
            format!("look.vision.layers.{{}}.{field}"),
            format!("{vision}encoder.layers.{{}}.{name}"),
        ));
    }
    let named = by_names(&[], &borrowed(&stems))(&Params::default(), path, at);
    named.into_iter().next().expect("a stored name")
}

fn sdxl_with_another_vae(params: &Params) -> Tensors {
    let mut held = sdxl_spelled(params, true).0;
    held.retain(|(name, ..)| !name.starts_with("first_stage_model."));
    held.extend(sdxl_vae(params, false, "vae."));
    Tensors(held)
}

fn sdxl_beside_a_named_vae(single_file: bool, named_as_file: bool) -> Tensors {
    let params = params_of("sdxl.poem", &[]);
    let mut held = sdxl_spelled(&params, single_file);
    (held.0).extend(sdxl_vae(&params, named_as_file, "vaes.soft."));
    held
}

/// The tensors of SDXL's VAE as Stability's code (`single_file`) or as
/// diffusers names them, under `prefix`.
fn sdxl_vae(
    params: &Params,
    single_file: bool,
    prefix: &str,
) -> Vec<(String, Vec<u64>, &'static str)> {
    let own = if single_file {
        "first_stage_model."
    } else {
        "vae."
    };
    (sdxl_spelled(params, single_file).0.into_iter())
        .filter_map(|(name, shape, dtype)| {
            Some((format!("{prefix}{}", name.strip_prefix(own)?), shape, dtype))
        })
        .collect()
}

/// SD 1.5's pipeline, alone and with a VAE imported beside its own.
#[test]
fn sd15_with_a_named_vae() {
    let params = params_of("sd15.poem", &[]);
    reads_whole("sd15.poem", &[], &sd15_spelled(&params).written());
    let mut held = sd15_spelled(&params).0;
    let named: Vec<_> = (held.iter())
        .filter_map(|(name, shape, dtype)| {
            let name = name.strip_prefix("vae.")?;
            Some((format!("vaes.soft.{name}"), shape.clone(), *dtype))
        })
        .collect();
    held.extend(named);
    reads_whole("sd15.poem", &["vaes=soft"], &Tensors(held).written());
}

/// Stability's one file of it, its text encoder with and without the level
/// some of its writers leave out.
#[test]
fn sd15_single_file() {
    for te in ["text_model.", ""] {
        reads_spelled("sd15.poem", &[], |params| sd15_as(params, true, te));
    }
}

/// The pipeline as transformers 5 writes its text encoder.
#[test]
fn sd15_with_a_text_encoder_of_transformers_5() {
    reads_spelled("sd15.poem", &[], |params| sd15_as(params, false, ""));
}

/// An inpainting model's U-Net reads the masked picture and its mask beside
/// the latents: it is refused by what it is.
#[test]
#[should_panic(expected = "reads 9 channels")]
fn sd15_inpainting_single_file_is_refused() {
    reads_spelled("sd15.poem", &[], |params| {
        let mut held = sd15_as(params, true, "text_model.");
        let first = "model.diffusion_model.input_blocks.0.0.weight";
        let first = held.0.iter_mut().find(|(name, ..)| name == first);
        first.expect("the file holds its first convolution").1[1] = 9;
        held
    });
}

/// A LoRA of the family names a layer as either codebase does, under what
/// each tool puts before the part's: every matrix is reached by them all.
#[test]
fn sd15_loras_name_its_layers() {
    let program = crate::common::program("sd15.poem", &[]);
    let names = (program.lora_names())
        .expect("its importer states them")
        .expect("it reads LoRAs");
    let unet = [&["lora_unet_", "unet.", "diffusion_model.", ""][..]; 2];
    let te = &["lora_te_", "lora_te1_", "text_encoder."][..];
    let spellings = [
        ("unet.", unet[0], "unet.", sd15_unet_stems(false)),
        (
            "unet.",
            unet[1],
            "model.diffusion_model.",
            sd15_unet_stems(true),
        ),
        ("te.", te, "", clip_stems("te", "text_model.")),
    ];
    let mut reached = 0;
    for (path, (shape, _)) in &params_of("sd15.poem", &[]) {
        if shape.len() != 2 || path.ends_with("pos_embed") {
            continue;
        }
        for (_, tools, at, stems) in (spellings.iter()).filter(|(part, ..)| path.starts_with(part))
        {
            let name = stemmed(path, &borrowed(stems))
                .unwrap_or_else(|| panic!("no codebase names `{path}`"));
            let name = name.strip_prefix(at).expect("it is under its prefix");
            for tool in *tools {
                let held = names.get(&format!("{tool}{name}"));
                let held = held.map(|w| (w.name.as_str(), &w.shape));
                assert_eq!(held, Some((path.as_str(), shape)), "`{tool}{name}`");
                reached += 1;
            }
        }
    }
    assert!(reached > 8 * 200, "it reached {reached} names");
}

/// SD 1.5's release: a diffusers pipeline's components under their prefixes.
fn sd15_spelled(params: &Params) -> Tensors {
    sd15_as(params, false, "text_model.")
}

/// SD 1.5's release as a diffusers pipeline or (`single_file`) as the one
/// file Stability's code writes, its text encoder's layers under `te`.
fn sd15_as(params: &Params, single_file: bool, te: &str) -> Tensors {
    let mut stems = sd15_unet_stems(single_file);
    if single_file {
        let at = format!("cond_stage_model.transformer.{te}");
        stems.extend(clip_stems("te", &at));
        stems.extend(sdxl_vae_stems());
    } else {
        stems.extend(clip_stems("te", &format!("te.{te}")));
        for (field, name) in VAE_KL {
            stems.push((field.to_string(), name.to_string()));
        }
        for conv in ["vae.quant_conv", "vae.post_quant_conv"] {
            stems.push((conv.to_string(), conv.to_string()));
        }
    }
    let stems = borrowed(&stems);
    let plain = by_names(&[], &stems);
    release(params, |p, path, at| {
        (plain(p, path, at).into_iter())
            .map(|(name, at)| {
                let mut at = sdxl_stored(&name, &at);
                // (its transformers' projections are convolutions of one pixel)
                if name.ends_with(".proj_in.weight") || name.ends_with(".proj_out.weight") {
                    at.extend([1, 1]);
                }
                (name, at)
            })
            .collect()
    })
}

/// The modules of a U-Net's transformer block, as the program and as every
/// release names them.
const TRANSFORMER_BLOCK: [(&str, &str); 13] = [
    ("norm1", "norm1"),
    ("attn1_q", "attn1.to_q"),
    ("attn1_k", "attn1.to_k"),
    ("attn1_v", "attn1.to_v"),
    ("attn1_out", "attn1.to_out.0"),
    ("norm2", "norm2"),
    ("attn2_q", "attn2.to_q"),
    ("attn2_k", "attn2.to_k"),
    ("attn2_v", "attn2.to_v"),
    ("attn2_out", "attn2.to_out.0"),
    ("norm3", "norm3"),
    ("ff_in", "ff.net.0.proj"),
    ("ff_out", "ff.net.2"),
];

/// SDXL Base's release: a diffusers pipeline's components under their
/// prefixes, or (`single_file`) the one file Stability's code writes.
fn sdxl_spelled(params: &Params, single_file: bool) -> Tensors {
    let mut stems = sdxl_unet_stems(single_file);
    let mut exact: Vec<(String, String)> = Vec::new();
    if single_file {
        const TE2: &str = "conditioner.embedders.1.model.";
        stems.extend(clip_stems(
            "te1",
            "conditioner.embedders.0.transformer.text_model.",
        ));
        stems.extend(sdxl_vae_stems());
        stems.push(("te2.embed".into(), format!("{TE2}token_embedding")));
        stems.push(("te2.final_norm".into(), format!("{TE2}ln_final")));
        for (field, name) in [
            ("norm1", "ln_1"),
            ("norm2", "ln_2"),
            ("o", "attn.out_proj"),
            ("fc1", "mlp.c_fc"),
            ("fc2", "mlp.c_proj"),
        ] {
            stems.push((
                format!("te2.layers.{{}}.{field}"),
                format!("{TE2}transformer.resblocks.{{}}.{name}"),
            ));
        }
        exact.push(("te2.pos_embed".into(), format!("{TE2}positional_embedding")));
        exact.push(("te2.text_proj".into(), format!("{TE2}text_projection")));
    } else {
        stems.extend(clip_stems("te1", "te.text_model."));
        stems.extend(clip_stems("te2", "te2.text_model."));
        stems.extend(
            VAE_KL
                .iter()
                .map(|(a, b)| ((*a).to_string(), (*b).to_string())),
        );
        for conv in ["quant_conv", "post_quant_conv"] {
            stems.push((format!("vae.{conv}"), format!("vae.{conv}")));
        }
        exact.push(("te2.text_proj".into(), "te2.text_projection.weight".into()));
    }
    let (stems, exact) = (borrowed(&stems), borrowed(&exact));
    let plain = by_names(&exact, &stems);
    release(params, |p, path, at| {
        let named = match open_clip_in_proj(path, at).filter(|_| single_file) {
            Some(joined) => vec![joined],
            None => plain(p, path, at),
        };
        (named.into_iter())
            .map(|(name, at)| {
                let at = sdxl_stored(&name, &at);
                (name, at)
            })
            .collect()
    })
}

/// A layer's query, key or value projection of SDXL's second encoder as
/// OpenCLIP stores the three: one `in_proj_weight` and one `in_proj_bias`,
/// three times as tall.
fn open_clip_in_proj(path: &str, at: &[u64]) -> Option<(String, Vec<u64>)> {
    let (layer, leaf) = path.strip_prefix("te2.layers.")?.split_once('.')?;
    let leaf = match leaf {
        "q.w" | "k.w" | "v.w" => "weight",
        "q.bias" | "k.bias" | "v.bias" => "bias",
        _ => return None,
    };
    let mut tall = at.to_vec();
    tall[0] *= 3;
    Some((
        format!("conditioner.embedders.1.model.transformer.resblocks.{layer}.attn.in_proj_{leaf}"),
        tall,
    ))
}

/// SDXL Base's: three stages, attention in the two deeper ones.
fn sdxl_unet_stems(single_file: bool) -> Vec<(String, String)> {
    let mut out = unet_stems(&[false, true, true], single_file);
    for (linear, diffusers, stability) in [
        ("linear_1", "unet.add_embedding.linear_1", "label_emb.0.0"),
        ("linear_2", "unet.add_embedding.linear_2", "label_emb.0.2"),
    ] {
        let name = if single_file {
            format!("model.diffusion_model.{stability}")
        } else {
            diffusers.to_string()
        };
        out.push((format!("unet.add_embed.{linear}"), name));
    }
    out
}

/// SD 1.5's: four stages, attention in all but the deepest.
fn sd15_unet_stems(single_file: bool) -> Vec<(String, String)> {
    unet_stems(&[true, true, true, false], single_file)
}

/// The module stems of a U-Net of a stage (two resnets down, three up) for
/// each of `attends`, which says whether it has attention, as diffusers
/// names its blocks under `unet.`, or as Stability's code counts them
/// under `model.diffusion_model.`: `input_blocks` from its `conv_in`, a
/// downsampler a block of its own, and `output_blocks`, an upsampler the
/// last module of its stage's last block.
fn unet_stems(attends: &[bool], single_file: bool) -> Vec<(String, String)> {
    let stages = attends.len();
    let p = if single_file {
        "model.diffusion_model."
    } else {
        "unet."
    };
    let resnet = |out: &mut Vec<(String, String)>, field: String, stem: String| {
        for (leaf, diffusers, stability) in [
            ("norm1", "norm1", "in_layers.0"),
            ("conv1", "conv1", "in_layers.2"),
            ("time_proj", "time_emb_proj", "emb_layers.1"),
            ("norm2", "norm2", "out_layers.0"),
            ("conv2", "conv2", "out_layers.3"),
            ("shortcut", "conv_shortcut", "skip_connection"),
        ] {
            let name = if single_file { stability } else { diffusers };
            out.push((format!("{field}.{leaf}"), format!("{p}{stem}.{name}")));
        }
    };
    let attention = |out: &mut Vec<(String, String)>, field: String, stem: String| {
        for leaf in ["norm", "proj_in", "proj_out"] {
            out.push((format!("{field}.{leaf}"), format!("{p}{stem}.{leaf}")));
        }
        for (leaf, name) in TRANSFORMER_BLOCK {
            out.push((
                format!("{field}.blocks.{{}}.{leaf}"),
                format!("{p}{stem}.transformer_blocks.{{}}.{name}"),
            ));
        }
    };
    let pick = |diffusers: &str, stability: &str| {
        let name = if single_file { stability } else { diffusers };
        format!("{p}{name}")
    };
    let mut out = vec![
        (
            "unet.time_embed.linear_1".to_string(),
            pick("time_embedding.linear_1", "time_embed.0"),
        ),
        (
            "unet.time_embed.linear_2".to_string(),
            pick("time_embedding.linear_2", "time_embed.2"),
        ),
        (
            "unet.conv_in".to_string(),
            pick("conv_in", "input_blocks.0.0"),
        ),
        (
            "unet.conv_norm_out".to_string(),
            pick("conv_norm_out", "out.0"),
        ),
        ("unet.conv_out".to_string(), pick("conv_out", "out.2")),
    ];
    let mut block = 1;
    for (stage, &attends) in attends.iter().enumerate() {
        for r in 0..2 {
            let (res, attn) = if single_file {
                (
                    format!("input_blocks.{block}.0"),
                    format!("input_blocks.{block}.1"),
                )
            } else {
                (
                    format!("down_blocks.{stage}.resnets.{r}"),
                    format!("down_blocks.{stage}.attentions.{r}"),
                )
            };
            resnet(&mut out, format!("unet.down_res.{stage}.{r}"), res);
            if attends {
                attention(&mut out, format!("unet.down_attn.{stage}.{r}"), attn);
            }
            block += 1;
        }
        if stage + 1 < stages {
            let conv = if single_file {
                format!("input_blocks.{block}.0.op")
            } else {
                format!("down_blocks.{stage}.downsamplers.0.conv")
            };
            out.push((format!("unet.down_conv.{stage}"), format!("{p}{conv}")));
            block += 1;
        }
    }
    for (field, diffusers, stability) in [
        ("mid_res0", "mid_block.resnets.0", "middle_block.0"),
        ("mid_res1", "mid_block.resnets.1", "middle_block.2"),
    ] {
        let stem = if single_file { stability } else { diffusers };
        resnet(&mut out, format!("unet.{field}"), stem.to_string());
    }
    let mid = if single_file {
        "middle_block.1"
    } else {
        "mid_block.attentions.0"
    };
    attention(&mut out, "unet.mid_attn".to_string(), mid.to_string());
    for (stage, &attends) in attends.iter().rev().enumerate() {
        for r in 0..3 {
            let block = 3 * stage + r;
            let (res, attn) = if single_file {
                (
                    format!("output_blocks.{block}.0"),
                    format!("output_blocks.{block}.1"),
                )
            } else {
                (
                    format!("up_blocks.{stage}.resnets.{r}"),
                    format!("up_blocks.{stage}.attentions.{r}"),
                )
            };
            resnet(&mut out, format!("unet.up_res.{stage}.{r}"), res);
            if attends {
                attention(&mut out, format!("unet.up_attn.{stage}.{r}"), attn);
            }
        }
        if stage + 1 < stages {
            let conv = if single_file {
                format!(
                    "output_blocks.{}.{}.conv",
                    3 * stage + 2,
                    1 + u8::from(attends)
                )
            } else {
                format!("up_blocks.{stage}.upsamplers.0.conv")
            };
            out.push((format!("unet.up_conv.{stage}"), format!("{p}{conv}")));
        }
    }
    out
}

/// The module stems of SDXL's and SD 1.5's VAE under `first_stage_model.`, as the code
/// it was trained by names them: its decoder's stages counted from the
/// widest picture back, a mid block's attention `attn_1`.
fn sdxl_vae_stems() -> Vec<(String, String)> {
    const P: &str = "first_stage_model.";
    let mut out = Vec::new();
    for conv in ["quant_conv", "post_quant_conv"] {
        out.push((format!("vae.{conv}"), format!("{P}{conv}")));
    }
    for (side, coder) in [("dec", "decoder"), ("enc", "encoder")] {
        for (field, name) in [("in", "conv_in"), ("norm", "norm_out"), ("out", "conv_out")] {
            out.push((format!("vae.{side}_{field}"), format!("{P}{coder}.{name}")));
        }
        let mid = format!("vae.{side}_mid");
        for (field, name) in [
            ("norm", "attn_1.norm"),
            ("q", "attn_1.q"),
            ("k", "attn_1.k"),
            ("v", "attn_1.v"),
            ("out", "attn_1.proj_out"),
        ] {
            out.push((format!("{mid}.{field}"), format!("{P}{coder}.mid.{name}")));
        }
        for (res, block) in [("res0", "block_1"), ("res1", "block_2")] {
            for leaf in ["norm1", "conv1", "norm2", "conv2"] {
                out.push((
                    format!("{mid}.{res}.{leaf}"),
                    format!("{P}{coder}.mid.{block}.{leaf}"),
                ));
            }
        }
    }
    for (leaf, name) in [
        ("norm1", "norm1"),
        ("conv1", "conv1"),
        ("norm2", "norm2"),
        ("conv2", "conv2"),
        ("shortcut", "nin_shortcut"),
    ] {
        out.push((
            format!("vae.enc_dn_res.{{}}.{{}}.{leaf}"),
            format!("{P}encoder.down.{{}}.block.{{}}.{name}"),
        ));
        for stage in 0..4 {
            out.push((
                format!("vae.dec_up_res.{stage}.{{}}.{leaf}"),
                format!("{P}decoder.up.{}.block.{{}}.{name}", 3 - stage),
            ));
        }
    }
    out.push((
        "vae.enc_dn_conv.{}".to_string(),
        format!("{P}encoder.down.{{}}.downsample.conv"),
    ));
    for stage in 0..4 {
        out.push((
            format!("vae.dec_up_conv.{stage}"),
            format!("{P}decoder.up.{}.upsample.conv", 3 - stage),
        ));
    }
    out
}

/// The shape a release of SDXL stores the tensor `name` at, from the shape
/// `at` the state holds its weight at: a convolution's kernel
/// `[out, in, k, k]` (3 wide; a shortcut's, a quant conv's and the
/// original VAE's attention are 1 wide), and the VAE's `quant_conv`
/// twice as tall as the rows read of it (a mean and a variance).
fn sdxl_stored(name: &str, at: &[u64]) -> Vec<u64> {
    let has = |parts: &[&str]| parts.iter().any(|part| name.contains(part));
    let mut at = at.to_vec();
    if has(&[".quant_conv."]) {
        at[0] *= 2;
    }
    if !name.ends_with(".weight") || at.len() != 2 {
        return at;
    }
    let attention = has(&[".attn_1."]) && !has(&[".norm."]);
    let k: u64 = if has(&["shortcut", "skip_connection", "quant_conv"]) || attention {
        1
    } else if has(&[
        "conv_in.",
        "conv_out.",
        ".conv1.",
        ".conv2.",
        ".conv.",
        ".op.",
        ".in_layers.2.",
        ".out_layers.3.",
        ".input_blocks.0.0.",
        ".out.2.",
    ]) {
        3
    } else {
        return at;
    };
    assert_eq!(at[1] % (k * k), 0, "`{name}` {at:?} is no kernel {k} wide");
    vec![at[0], at[1] / (k * k), k, k]
}

/// A LoRA of MOSS-Image names a layer of its denoiser as the release does, under what each tool
/// puts before it, its q, k and v apart or as one: every matrix of the denoiser is reached, one
/// that is part of a layer by the rows it is.
#[test]
fn moss_image_loras_name_its_layers() {
    let program = crate::common::program("moss_image.poem", &MOSS_IMAGE);
    let names = (program.lora_names())
        .expect("its importer states them")
        .expect("it reads LoRAs");
    let params = params_of("moss_image.poem", &MOSS_IMAGE);
    let mut matrices: std::collections::BTreeSet<&str> = (params.iter())
        .filter(|(path, (shape, _))| path.starts_with("dit.") && shape.len() == 2)
        .map(|(path, _)| path.as_str())
        .collect();
    let (dim, inter) = (
        params["dit.blocks.0.q"].0[0],
        params["dit.blocks.0.ffn_up"].0[0],
    );
    let part = |stem: &str, at: u64, each: u64| {
        format!("{stem}.weight[{}:{}]", at * each, (at + 1) * each)
    };
    for tool in ["diffusion_model.", "transformer.", "lora_unet_", ""] {
        let block = format!("{tool}layers.0.proj");
        let up_gate = format!("{block}.ffn_up_gate");
        let qkv = format!("{block}.qkv");
        for (name, weight) in [
            (format!("{block}.q.weight"), "dit.blocks.0.q"),
            (format!("{block}.o.weight"), "dit.blocks.0.out"),
            (part(&qkv, 1, dim), "dit.blocks.0.k"),
            (part(&qkv, 2, dim), "dit.blocks.0.v"),
            (part(&up_gate, 0, inter), "dit.blocks.0.ffn_up"),
            (part(&up_gate, 1, inter), "dit.blocks.0.ffn_gate"),
            (
                format!("{tool}text_embedder.blocks.0.qkv.weight"),
                "dit.refiner.0.qkv.w",
            ),
            (
                format!("{tool}shared_block_modulation.weight"),
                "dit.modulation.w",
            ),
        ] {
            let held = names.get(&name).map(|w| w.name.as_str());
            assert_eq!(held, Some(weight), "`{name}`");
        }
    }
    for weight in names.values() {
        matrices.remove(weight.name.as_str());
    }
    assert!(matrices.is_empty(), "no LoRA reaches {matrices:?}");
}

/// MOSS-Image as OpenMOSS' diffusers pipeline stores it, narrow and few blocks deep: its blocks'
/// up and gate sides one tensor, its text encoder a `Qwen3_5Model`, its VAE's decoder narrower
/// than its encoder.
#[test]
fn moss_image() {
    reads_whole(
        "moss_image.poem",
        &MOSS_IMAGE,
        &moss_image_release(false, false),
    );
}

/// Its denoiser as ComfyUI saves it, in the pipeline's place: q, k and v one tensor, and the
/// blocks' projections its rotated int8, how each is quantized noted beside it.
#[test]
fn moss_image_saved_by_comfyui() {
    let note = |name: &str| name.ends_with(".comfy_quant") || name.ends_with("attention.config");
    let release = moss_image_release(true, false);
    reads_whole_but("moss_image.poem", &MOSS_IMAGE, &release, note);
}

/// A tune ComfyUI saves, alone in its file, with the text encoder of a whole Qwen 3.5 in a file
/// of its own.
#[test]
fn moss_image_in_files_of_their_own() {
    let note = |name: &str| name.ends_with(".comfy_quant") || name.ends_with("attention.config");
    let release = moss_image_release(true, true);
    reads_whole_but("moss_image.poem", &MOSS_IMAGE, &release, note);
}

/// ComfyUI's rotated int8 lands turned back: a row of one code lands as that row of the turn,
/// which is +-1/16, minus once for each base-4 digit the row's place and the column's sum to 3
/// in (comfy-kitchen's `_build_hadamard`), times the code and the row's scale.
#[test]
fn comfyui_s_rotated_int8_lands_turned_back() {
    let (rows, turn) = (3 * 256usize, 256usize);
    let place = |row: usize| (row * 37 + 5) % turn;
    let scale = |row: usize| if row.is_multiple_of(2) { 0.5f32 } else { 0.25 };
    let mut codes = vec![0u8; rows * turn];
    for row in 0..rows {
        codes[row * turn + place(row)] = if row.is_multiple_of(3) {
            64
        } else {
            -64i8 as u8
        };
    }
    let stem = "dit.model.diffusion_model.layers.0.proj.qkv.weight";
    let scales: Vec<u8> = (0..rows).flat_map(|row| scale(row).to_le_bytes()).collect();
    let release = moss_image_release(true, false)
        .holding(stem, &codes)
        .holding(&format!("{stem}_scale"), &scales);
    let legs = ["dit.blocks.0.q", "dit.blocks.0.k", "dit.blocks.0.v"];
    let landed = lands("moss_image.poem", &MOSS_IMAGE, &release, &legs).concat();
    let got: Vec<f32> = (landed.as_chunks::<2>().0.iter())
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect();
    assert_eq!(got.len(), rows * turn);
    for (at, &got) in got.iter().enumerate() {
        let (row, col) = (at / turn, at % turn);
        let threes = (0..4).filter(|d| (place(row) >> (2 * d) & 3) + (col >> (2 * d) & 3) == 3);
        let sign = if threes.count().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let code = if row.is_multiple_of(3) { 64.0 } else { -64.0 };
        let want = sign * code * scale(row) / 16.0;
        assert!(got == want, "row {row} column {col}: {got}, not {want}");
    }
}

const MOSS_IMAGE: [&str; 8] = [
    "size=5b",
    "layers=2",
    "dim=256",
    "heads=2",
    "inter=512",
    "te_hidden=256",
    "te_inter=512",
    "te_layers=4",
];

/// A release of [`MOSS_IMAGE`], its denoiser as its pipeline stores it or, `comfy`, as ComfyUI
/// saves it, its text encoder the pipeline's or, `alone`, that of a whole model.
fn moss_image_release(comfy: bool, alone: bool) -> Release {
    let (dim, inter, head, te) = (256, 512, 128, 256);
    let mut t = crate::common::Tensors::new(if comfy {
        "dit.model.diffusion_model."
    } else {
        "dit."
    });
    t.biased("video_embedder", dim, 128);
    t.biased("text_embedder.proj", dim, te);
    for i in 0..2 {
        let s = format!("text_embedder.blocks.{i}.");
        for (norm, width) in [
            ("norm1", dim),
            ("norm2", dim),
            ("q_norm", head),
            ("k_norm", head),
        ] {
            t.put(format!("{s}{norm}.weight"), &[width]);
            t.put(format!("layers.{i}.{norm}.weight"), &[width]);
        }
        t.biased(format!("{s}qkv"), 3 * dim, dim);
        t.biased(format!("{s}proj"), dim, dim);
        t.biased(format!("{s}ffn_gate"), inter, dim);
        t.biased(format!("{s}ffn_up"), inter, dim);
        t.biased(format!("{s}ffn_down"), dim, inter);
        if comfy {
            for (leg, out, inp) in [
                ("qkv", 3 * dim, dim),
                ("o", dim, dim),
                ("ffn_up_gate", 2 * inter, dim),
                ("ffn_down", dim, inter),
            ] {
                let s = format!("layers.{i}.proj.{leg}");
                t.put_as(format!("{s}.weight"), &[out, inp], Dtype::I8);
                t.put_as(format!("{s}.weight_scale"), &[out, 1], Dtype::F32);
                t.put_as(format!("{s}.comfy_quant"), &[72], Dtype::U8);
            }
            t.put_as(
                format!("layers.{i}.comfy_attention.config"),
                &[35],
                Dtype::U8,
            );
        } else {
            for leg in ["q", "k", "v", "o"] {
                t.linear(format!("layers.{i}.proj.{leg}"), dim, dim);
            }
            t.linear(format!("layers.{i}.proj.ffn_up_gate"), 2 * inter, dim);
            t.linear(format!("layers.{i}.proj.ffn_down"), dim, inter);
        }
    }
    t.biased("time_embedding.0", dim, 256);
    t.biased("time_embedding.2", dim, dim);
    t.biased("shared_block_modulation", 6 * dim, dim);
    t.put("final_norm_video.weight", &[dim]);
    t.biased("video_head_modulation", 2 * dim, dim);
    t.linear("final_linear_video", 128, dim);

    t.under(if alone {
        "te.model.language_model."
    } else {
        "te.language_model."
    });
    t.linear("embed_tokens", 248_320, te);
    t.put("norm.weight", &[te]);
    for l in 0..4 {
        let s = format!("layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[te]);
        t.put(format!("{s}post_attention_layernorm.weight"), &[te]);
        t.linear(format!("{s}mlp.gate_proj"), 512, te);
        t.linear(format!("{s}mlp.up_proj"), 512, te);
        t.linear(format!("{s}mlp.down_proj"), te, 512);
        if l == 3 {
            t.linear(format!("{s}self_attn.q_proj"), 2 * 16 * 256, te);
            t.linear(format!("{s}self_attn.k_proj"), 4 * 256, te);
            t.linear(format!("{s}self_attn.v_proj"), 4 * 256, te);
            t.linear(format!("{s}self_attn.o_proj"), te, 16 * 256);
            t.put(format!("{s}self_attn.q_norm.weight"), &[256]);
            t.put(format!("{s}self_attn.k_norm.weight"), &[256]);
        } else {
            let g = format!("{s}linear_attn.");
            t.linear(format!("{g}in_proj_qkv"), 8192, te);
            t.linear(format!("{g}in_proj_z"), 4096, te);
            t.linear(format!("{g}in_proj_b"), 32, te);
            t.linear(format!("{g}in_proj_a"), 32, te);
            t.conv1d(format!("{g}conv1d"), 8192, 1, 4, false);
            t.put(format!("{g}dt_bias"), &[32]);
            t.put_as(format!("{g}A_log"), &[32], Dtype::F32);
            let kept = if alone { Dtype::F32 } else { Dtype::BF16 };
            t.put_as(format!("{g}norm.weight"), &[128], kept);
            t.linear(format!("{g}out_proj"), te, 4096);
        }
    }

    let mut t = t.at(Dtype::F32);
    t.under("vae.");
    flux2_vae(&mut t, [128, 256, 512, 512], [96, 192, 384, 384]);
    t.release()
}

/// FLUX.2's VAE as diffusers stores it (`AutoencoderKLFlux2`), its encoder's and decoder's stages these many channels
/// wide.
fn flux2_vae(t: &mut crate::common::Tensors, encoder: [usize; 4], decoder: [usize; 4]) {
    let conv = |t: &mut crate::common::Tensors, stem: &str, out, inp, side| {
        t.put(format!("{stem}.weight"), &[out, inp, side, side]);
        t.put(format!("{stem}.bias"), &[out]);
    };
    let resnet = |t: &mut crate::common::Tensors, stem: &str, inp, out| {
        t.norm(format!("{stem}.norm1"), inp);
        conv(t, &format!("{stem}.conv1"), out, inp, 3);
        t.norm(format!("{stem}.norm2"), out);
        conv(t, &format!("{stem}.conv2"), out, out, 3);
        if inp != out {
            conv(t, &format!("{stem}.conv_shortcut"), out, inp, 1);
        }
    };
    let ends = |t: &mut crate::common::Tensors, half: &str, top: usize, last: usize| {
        for i in 0..2 {
            resnet(t, &format!("{half}.mid_block.resnets.{i}"), top, top);
        }
        let attn = format!("{half}.mid_block.attentions.0.");
        t.norm(format!("{attn}group_norm"), top);
        for leg in ["to_q", "to_k", "to_v", "to_out.0"] {
            t.biased(format!("{attn}{leg}"), top, top);
        }
        t.norm(format!("{half}.conv_norm_out"), last);
    };
    t.put("bn.running_mean", &[128]);
    t.put("bn.running_var", &[128]);
    conv(t, "quant_conv", 64, 64, 1);
    conv(t, "post_quant_conv", 32, 32, 1);

    conv(t, "encoder.conv_in", encoder[0], 3, 3);
    let mut from = encoder[0];
    for (i, to) in encoder.into_iter().enumerate() {
        for r in 0..2 {
            let stem = format!("encoder.down_blocks.{i}.resnets.{r}");
            resnet(t, &stem, from, to);
            from = to;
        }
        if i < 3 {
            let stem = format!("encoder.down_blocks.{i}.downsamplers.0.conv");
            conv(t, &stem, to, to, 3);
        }
    }
    ends(t, "encoder", encoder[3], encoder[3]);
    conv(t, "encoder.conv_out", 64, encoder[3], 3);

    conv(t, "decoder.conv_in", decoder[3], 32, 3);
    ends(t, "decoder", decoder[3], decoder[0]);
    let mut from = decoder[3];
    for (i, to) in decoder.into_iter().rev().enumerate() {
        for r in 0..3 {
            let stem = format!("decoder.up_blocks.{i}.resnets.{r}");
            resnet(t, &stem, from, to);
            from = to;
        }
        if i < 3 {
            let stem = format!("decoder.up_blocks.{i}.upsamplers.0.conv");
            conv(t, &stem, to, to, 3);
        }
    }
    conv(t, "decoder.conv_out", 3, decoder[0], 3);
}

const ANIMA: [&str; 18] = [
    "size=2b",
    "adaln=32",
    "adapter_inter=256",
    "adapter_layers=2",
    "dim=256",
    "dit_layers=2",
    "heads=2",
    "inter=512",
    "layers=2",
    "t5_vocab=64",
    "te_head_dim=64",
    "te_hidden=128",
    "te_inter=256",
    "te_kv_heads=1",
    "te_layers=2",
    "te_q_heads=2",
    "te_vocab=64",
    "text_dim=128",
];

/// Anima as ComfyUI's three files store it, narrow and two layers a stack: its denoiser and
/// adapter one file, under its trainer's `net.`, ComfyUI's own prefix or none. What its VAE steps
/// a clip's frames by, a picture never reads.
#[test]
fn anima() {
    let frames = |name: &str| name.contains(".time_conv.");
    for prefix in ["net.", "model.diffusion_model.", ""] {
        reads_whole_but("anima.poem", &ANIMA, &anima_release(prefix), frames);
    }
}

/// A LoRA of Anima names a layer as its files do, under what each tool puts before a part's: every
/// matrix of its blocks, its modulations, its adapter's layers and its text encoder's is reached.
#[test]
fn anima_loras_name_its_layers() {
    let program = crate::common::program("anima.poem", &ANIMA);
    let names = (program.lora_names())
        .expect("its importer states them")
        .expect("it reads LoRAs");
    let is = |name: String, weight: &str| {
        let held = names.get(&name).map(|w| w.name.as_str());
        assert_eq!(held, Some(weight), "`{name}`");
    };
    for tool in ["lora_unet_", "diffusion_model.", "transformer.", "net.", ""] {
        for (name, weight) in [
            ("blocks.0.self_attn.q_proj", "dit.blocks.0.self_attn.q"),
            (
                "blocks.1.cross_attn.output_proj",
                "dit.blocks.1.cross_attn.out",
            ),
            ("blocks.1.mlp.layer1", "dit.blocks.1.up"),
            ("blocks.0.adaln_modulation_mlp.2", "dit.blocks.0.mlp_mod.up"),
            ("t_embedder.1.linear_2", "dit.t_embed_2"),
            (
                "llm_adapter.blocks.1.cross_attn.o_proj",
                "adapter.layers.1.cross_attn.out",
            ),
        ] {
            is(format!("{tool}{name}.weight"), weight);
        }
    }
    for tool in [
        "lora_te_",
        "lora_te1_",
        "text_encoder.",
        "text_encoder.model.",
    ] {
        is(
            format!("{tool}layers.1.mlp.up_proj.weight"),
            "te.layers.1.mlp.up",
        );
        is(
            format!("{tool}layers.0.self_attn.o_proj.weight"),
            "te.layers.0.o",
        );
    }
    let params = params_of("anima.poem", &ANIMA);
    let mut matrices: std::collections::BTreeSet<&str> = (params.iter())
        .filter(|(path, (shape, _))| !path.starts_with("vae.") && shape.len() == 2)
        .map(|(path, _)| path.as_str())
        // (a patch's channels lie otherwise there, and the mask is a constant)
        .filter(|path| !["dit.x_embed", "dit.proj_out", "te.causal"].contains(path))
        .collect();
    for weight in names.values() {
        matrices.remove(weight.name.as_str());
    }
    assert!(matrices.is_empty(), "no LoRA reaches {matrices:?}");
}

/// A release of [`ANIMA`], its denoiser's names after `prefix`.
fn anima_release(prefix: &str) -> Release {
    let (dim, inter, adaln, text) = (256, 512, 32, 128);
    let mut t = crate::common::Tensors::new(&format!("dit.{prefix}"));
    // (a patch's 16 channels and the padding mask's one)
    t.linear("x_embedder.proj.1", dim, 17 * 4);
    t.linear("t_embedder.1.linear_1", dim, dim);
    t.linear("t_embedder.1.linear_2", 3 * dim, dim);
    t.put("t_embedding_norm.weight", &[dim]);
    t.linear("final_layer.linear", 16 * 4, dim);
    t.linear("final_layer.adaln_modulation.1", adaln, dim);
    t.linear("final_layer.adaln_modulation.2", 2 * dim, adaln);
    let attention = |t: &mut crate::common::Tensors, s: String, dim, over, head, out: &str| {
        t.linear(format!("{s}.q_proj"), dim, dim);
        t.linear(format!("{s}.k_proj"), dim, over);
        t.linear(format!("{s}.v_proj"), dim, over);
        t.linear(format!("{s}.{out}"), dim, dim);
        t.put(format!("{s}.q_norm.weight"), &[head]);
        t.put(format!("{s}.k_norm.weight"), &[head]);
    };
    for i in 0..2 {
        let s = format!("blocks.{i}.");
        for part in ["self_attn", "cross_attn", "mlp"] {
            t.linear(format!("{s}adaln_modulation_{part}.1"), adaln, dim);
            t.linear(format!("{s}adaln_modulation_{part}.2"), 3 * dim, adaln);
        }
        let out = "output_proj";
        attention(&mut t, format!("{s}self_attn"), dim, dim, 128, out);
        attention(&mut t, format!("{s}cross_attn"), dim, text, 128, out);
        t.linear(format!("{s}mlp.layer1"), inter, dim);
        t.linear(format!("{s}mlp.layer2"), dim, inter);

        let s = format!("llm_adapter.blocks.{i}.");
        for norm in ["norm_self_attn", "norm_cross_attn", "norm_mlp"] {
            t.put(format!("{s}{norm}.weight"), &[text]);
        }
        attention(&mut t, format!("{s}self_attn"), text, text, 64, "o_proj");
        attention(&mut t, format!("{s}cross_attn"), text, 128, 64, "o_proj");
        t.biased(format!("{s}mlp.0"), 256, text);
        t.biased(format!("{s}mlp.2"), text, 256);
    }
    t.put("llm_adapter.embed.weight", &[64, text]);
    t.biased("llm_adapter.out_proj", text, text);
    t.put("llm_adapter.norm.weight", &[text]);

    let te = 128;
    t.under("te.model.");
    t.linear("embed_tokens", 64, te);
    t.put("norm.weight", &[te]);
    for l in 0..2 {
        let s = format!("layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[te]);
        t.put(format!("{s}post_attention_layernorm.weight"), &[te]);
        t.linear(format!("{s}self_attn.q_proj"), 128, te);
        t.linear(format!("{s}self_attn.k_proj"), 64, te);
        t.linear(format!("{s}self_attn.v_proj"), 64, te);
        t.linear(format!("{s}self_attn.o_proj"), te, 128);
        t.put(format!("{s}self_attn.q_norm.weight"), &[64]);
        t.put(format!("{s}self_attn.k_norm.weight"), &[64]);
        t.linear(format!("{s}mlp.gate_proj"), 256, te);
        t.linear(format!("{s}mlp.up_proj"), 256, te);
        t.linear(format!("{s}mlp.down_proj"), te, 256);
    }

    t.under("vae.");
    qwen_image_vae(&mut t);
    t.release()
}

/// Qwen-Image 2.1, small but for its VAE.
const QWEN_IMAGE: [&str; 12] = [
    "size=2p1",
    "layers=2",
    "dim=256",
    "heads=2",
    "inter=512",
    "context_in=256",
    "dit_layers=2",
    "te_hidden=256",
    "te_vocab=512",
    "te_layers=2",
    "te_q_heads=2",
    "te_inter=512",
];

/// How a release of [`QWEN_IMAGE`] stores its denoiser.
#[derive(Clone, Copy, PartialEq)]
enum Stored {
    /// As its pipeline does.
    Release,
    /// The same alone, its projections FP8 codes with a scale each.
    Fp8,
    /// As ComfyUI does: a block's gate and up sides one tensor, and its projections rotated int8.
    Rotated,
}

/// What of a release of Qwen-Image 2.1 a model that draws from a prompt has no use for.
fn qwen_image_leaves(name: &str) -> bool {
    name.ends_with(".comfy_quant")
        || name.contains(".visual.")
        || name.contains(".time_conv.")
        || name.ends_with("model.norm.weight")
        || name.ends_with("language_model.norm.weight")
}

#[test]
fn qwen_image() {
    for stored in [Stored::Release, Stored::Fp8, Stored::Rotated] {
        let release = qwen_image_release(stored);
        reads_whole_but("qwen_image.poem", &QWEN_IMAGE, &release, qwen_image_leaves);
    }
}

/// A projection stored as FP8 lands as its codes times its scale. The tensor ComfyUI makes of two
/// lands as the gate's rows, then the up side's.
#[test]
fn a_qwen_image_made_smaller_lands_as_what_it_stands_for() {
    let block = "dit.transformer_blocks.0.";
    let one = 0x38; // (1.0 at e4m3)
    let lands = |release: &Release, names: &[&str]| -> Vec<Vec<f32>> {
        let landed = lands("qwen_image.poem", &QWEN_IMAGE, release, names);
        let values = |bytes: Vec<u8>| {
            let halves = bytes.as_chunks::<2>().0.iter();
            halves
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect()
        };
        landed.into_iter().map(values).collect()
    };
    let all = |values: &[f32], value: f32| values.iter().all(|&v| v == value);

    let gate = format!("{block}img_mlp.gate_layer.weight");
    let up = format!("{block}img_mlp.proj.weight");
    let release = qwen_image_release(Stored::Fp8)
        .holding(&gate, &vec![one; 512 * 256])
        .holding(&format!("{gate}_scale"), &0.5f32.to_le_bytes())
        .holding(&up, &vec![one | 0x80; 512 * 256])
        .holding(&format!("{up}_scale"), &3.0f32.to_le_bytes());
    let legs = ["dit.blocks.0.mlp_gate", "dit.blocks.0.mlp_up"];
    let landed = lands(&release, &legs);
    assert_eq!(landed[0].len(), 512 * 256);
    assert!(all(&landed[0], 0.5) && all(&landed[1], -3.0));

    // (a row of one code turned back is as large all along: the code times the scale, over 16)
    let joined = "dit.model.diffusion_model.transformer_blocks.0.img_mlp.gate_up.weight";
    let mut codes = vec![0u8; 1024 * 256];
    codes.iter_mut().step_by(256).for_each(|code| *code = 64);
    let scale = |row: usize| if row < 512 { 0.5f32 } else { 0.25 };
    let scales: Vec<u8> = (0..1024).flat_map(|row| scale(row).to_le_bytes()).collect();
    let release = qwen_image_release(Stored::Rotated)
        .holding(joined, &codes)
        .holding(&format!("{joined}_scale"), &scales);
    let landed = lands(&release, &legs).into_iter();
    let sizes: Vec<Vec<f32>> = landed
        .map(|leg| leg.iter().map(|v| v.abs()).collect())
        .collect();
    assert!(all(&sizes[0], 2.0) && all(&sizes[1], 1.0));
}

/// A release of [`QWEN_IMAGE`].
fn qwen_image_release(stored: Stored) -> Release {
    let (dim, inter, te) = (256, 512, 256);
    let mut t = crate::common::Tensors::new(match stored {
        Stored::Rotated => "dit.model.diffusion_model.",
        _ => "dit.",
    });
    let small = |t: &mut crate::common::Tensors, stem: String, out: usize, inp: usize| {
        let (dtype, scale, said) = match stored {
            Stored::Release => return t.linear(stem, out, inp),
            Stored::Fp8 => (Dtype::F8E4M3, vec![], 26),
            Stored::Rotated => (Dtype::I8, vec![out, 1], 72),
        };
        t.put_as(format!("{stem}.weight"), &[out, inp], dtype);
        t.put_as(format!("{stem}.weight_scale"), &scale, Dtype::F32);
        t.put_as(format!("{stem}.comfy_quant"), &[said], Dtype::U8);
    };
    t.linear("img_in", dim, 64);
    t.put("txt_in.text_norm.weight", &[te]);
    small(&mut t, "txt_in.in_layer".into(), dim, te);
    small(&mut t, "txt_in.out_layer".into(), dim, dim);
    t.linear("time_text_embed.timestep_embedder.linear_1", dim, 256);
    t.linear("time_text_embed.timestep_embedder.linear_2", dim, dim);
    t.linear("modulation.1", 4 * dim, dim);
    for l in 0..2 {
        let s = format!("transformer_blocks.{l}.");
        for leg in ["to_q", "to_k", "to_v", "to_out.0"] {
            small(&mut t, format!("{s}attn.{leg}"), dim, dim);
        }
        t.put(format!("{s}attn.norm_q.weight"), &[128]);
        t.put(format!("{s}attn.norm_k.weight"), &[128]);
        if stored == Stored::Rotated {
            small(&mut t, format!("{s}img_mlp.gate_up"), 2 * inter, dim);
        } else {
            small(&mut t, format!("{s}img_mlp.gate_layer"), inter, dim);
            small(&mut t, format!("{s}img_mlp.proj"), inter, dim);
        }
        small(&mut t, format!("{s}img_mlp.out"), dim, inter);
    }
    t.linear("norm_out.linear", dim, dim);
    t.linear("proj_out", 64, dim);

    let comfy = stored != Stored::Release;
    t.under("te.model.");
    t.put("visual.pos_embed.weight", &[2304, 1152]);
    t.under(if comfy {
        "te.model."
    } else {
        "te.model.language_model."
    });
    t.linear("embed_tokens", 512, te);
    t.put("norm.weight", &[te]);
    for l in 0..2 {
        let s = format!("layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[te]);
        t.put(format!("{s}post_attention_layernorm.weight"), &[te]);
        t.linear(format!("{s}self_attn.q_proj"), 256, te);
        t.linear(format!("{s}self_attn.k_proj"), 1024, te);
        t.linear(format!("{s}self_attn.v_proj"), 1024, te);
        t.linear(format!("{s}self_attn.o_proj"), te, 256);
        t.put(format!("{s}self_attn.q_norm.weight"), &[128]);
        t.put(format!("{s}self_attn.k_norm.weight"), &[128]);
        t.linear(format!("{s}mlp.gate_proj"), 512, te);
        t.linear(format!("{s}mlp.up_proj"), 512, te);
        t.linear(format!("{s}mlp.down_proj"), te, 512);
    }
    t.under("vae.");
    qwen_image_2p1_vae(&mut t, comfy);
    t.release()
}

/// Qwen-Image 2.1's VAE as diffusers stores it (`AutoencoderKLQwenImage21`) or, `comfy`, by the
/// names ComfyUI gives it, and with the axis of a clip's frames.
fn qwen_image_2p1_vae(t: &mut crate::common::Tensors, comfy: bool) {
    let named =
        |release: &'static str, comfyui: &'static str| if comfy { comfyui } else { release };
    let conv = |t: &mut crate::common::Tensors, stem: String, out, inp, side: usize| {
        let framed: &[usize] = if comfy { &[1] } else { &[] };
        t.put(
            format!("{stem}.weight"),
            &[&[out, inp], framed, &[side, side]].concat(),
        );
        t.put(format!("{stem}.bias"), &[out]);
    };
    let flat = |t: &mut crate::common::Tensors, stem: String, out, inp, side: usize| {
        t.put(format!("{stem}.weight"), &[out, inp, side, side]);
        t.put(format!("{stem}.bias"), &[out]);
    };
    let res = |t: &mut crate::common::Tensors, stem: String, out: usize, inp: usize| {
        let at = |release, comfyui| format!("{stem}.{}", named(release, comfyui));
        t.put(at("norm1.gamma", "residual.0.gamma"), &[inp, 1, 1, 1]);
        conv(t, at("conv1", "residual.2"), out, inp, 3);
        t.put(at("norm2.gamma", "residual.3.gamma"), &[out, 1, 1, 1]);
        conv(t, at("conv2", "residual.6"), out, out, 3);
        if out != inp {
            conv(t, at("conv_shortcut", "shortcut"), out, inp, 1);
        }
    };
    conv(t, named("quant_conv", "conv1").into(), 128, 128, 1);
    conv(t, named("post_quant_conv", "conv2").into(), 64, 64, 1);
    // (each half: its channels in and out, its stages' widths, the blocks a stage, and which of
    // the steps between two stages are of a clip's frames too)
    let halves = [
        ("encoder", [4, 128], [96, 192, 384, 768, 768], 2, 1..4),
        ("decoder", [64, 4], [1152, 1152, 576, 288, 144], 3, 0..3),
    ];
    for (half, [inp, out], widths, blocks, framed) in halves {
        let at = |release, comfyui| format!("{half}.{}", named(release, comfyui));
        let encodes = half == "encoder";
        let last = widths[4];
        let middle = if encodes { last } else { widths[0] };
        conv(t, at("conv_in", "conv1"), widths[0], inp, 3);
        t.put(at("norm_out.gamma", "head.0.gamma"), &[last, 1, 1, 1]);
        conv(t, at("conv_out", "head.2"), out, last, 3);
        res(t, at("mid_block.resnets.0", "middle.0"), middle, middle);
        res(t, at("mid_block.resnets.1", "middle.2"), middle, middle);
        let attention = at("mid_block.attentions.0", "middle.1");
        t.put(format!("{attention}.norm.gamma"), &[middle, 1, 1]);
        flat(t, format!("{attention}.to_qkv"), 3 * middle, middle, 1);
        flat(t, format!("{attention}.proj"), middle, middle, 1);
        let (down, steps) = if encodes {
            ("down", "downsamples")
        } else {
            ("up", "upsamples")
        };
        for (stage, &width) in widths.iter().enumerate() {
            let block = |nth: usize| {
                if comfy {
                    format!("{half}.{steps}.{stage}.{steps}.{nth}")
                } else {
                    format!("{half}.{down}_blocks.{stage}.resnets.{nth}")
                }
            };
            for nth in 0..blocks {
                let from = if nth == 0 && stage > 0 {
                    widths[stage - 1]
                } else {
                    width
                };
                res(t, block(nth), width, from);
            }
            if stage == 4 {
                continue;
            }
            let step = if comfy {
                block(blocks)
            } else {
                format!("{half}.{down}_blocks.{stage}.{down}sampler")
            };
            flat(t, format!("{step}.resample.1"), width, width, 3);
            if framed.contains(&stage) {
                let out = if encodes { width } else { 2 * width };
                conv(t, format!("{step}.time_conv"), out, width, 1);
            }
        }
    }
}

/// Qwen-Image's VAE (`qwen_image_vae.safetensors`), Wan 2.1's by its layers: each step of a side
/// but the finest steps a clip's frames too.
fn qwen_image_vae(t: &mut crate::common::Tensors) {
    let conv = |t: &mut crate::common::Tensors, stem: String, out, inp, kernel: &[usize]| {
        t.put(format!("{stem}.weight"), &[&[out, inp], kernel].concat());
        t.put(format!("{stem}.bias"), &[out]);
    };
    let res = |t: &mut crate::common::Tensors, stem: String, out: usize, inp: usize| {
        t.put(format!("{stem}.residual.0.gamma"), &[inp, 1, 1, 1]);
        conv(t, format!("{stem}.residual.2"), out, inp, &[3, 3, 3]);
        t.put(format!("{stem}.residual.3.gamma"), &[out, 1, 1, 1]);
        conv(t, format!("{stem}.residual.6"), out, out, &[3, 3, 3]);
        if out != inp {
            conv(t, format!("{stem}.shortcut"), out, inp, &[1, 1, 1]);
        }
    };
    conv(t, "conv1".into(), 32, 32, &[1, 1, 1]);
    conv(t, "conv2".into(), 16, 16, &[1, 1, 1]);
    // (each half: its first width and its last, its channels in and out, its stages' widths in
    // and out, the blocks a stage, and the width each step between two stages leaves)
    type Half<'a> = (
        &'a str,
        &'a str,
        [usize; 4],
        [(usize, usize); 4],
        usize,
        [usize; 3],
    );
    let halves: [Half<'_>; 2] = [
        (
            "encoder",
            "downsamples",
            [96, 3, 32, 384],
            [(96, 96), (96, 192), (192, 384), (384, 384)],
            2,
            [96, 192, 384],
        ),
        (
            "decoder",
            "upsamples",
            [384, 16, 3, 96],
            [(384, 384), (192, 384), (192, 192), (96, 96)],
            3,
            [192, 192, 96],
        ),
    ];
    for (half, steps, [first, inp, out, last], stages, blocks, between) in halves {
        conv(t, format!("{half}.conv1"), first, inp, &[3, 3, 3]);
        conv(t, format!("{half}.head.2"), out, last, &[3, 3, 3]);
        t.put(format!("{half}.head.0.gamma"), &[last, 1, 1, 1]);
        res(t, format!("{half}.middle.0"), 384, 384);
        res(t, format!("{half}.middle.2"), 384, 384);
        t.put(format!("{half}.middle.1.norm.gamma"), &[384, 1, 1]);
        conv(t, format!("{half}.middle.1.to_qkv"), 1152, 384, &[1, 1]);
        conv(t, format!("{half}.middle.1.proj"), 384, 384, &[1, 1]);
        let mut at = 0;
        for (stage, (from, to)) in stages.into_iter().enumerate() {
            for block in 0..blocks {
                let from = if block == 0 { from } else { to };
                res(t, format!("{half}.{steps}.{at}"), to, from);
                at += 1;
            }
            let Some(&leaves) = between.get(stage) else {
                continue;
            };
            let stem = format!("{half}.{steps}.{at}");
            conv(t, format!("{stem}.resample.1"), leaves, to, &[3, 3]);
            let framed = if half == "encoder" {
                stage > 0
            } else {
                stage < 2
            };
            if framed {
                let out = if half == "encoder" { to } else { 2 * to };
                conv(t, format!("{stem}.time_conv"), out, to, &[3, 1, 1]);
            }
            at += 1;
        }
    }
}

/// Krea 2 as ComfyUI's three files store it: its denoiser one file, under ComfyUI's own prefix or
/// none. The last layer of its text encoder, and the norm after it, are past what it reads.
#[test]
fn krea2() {
    let past = |name: &str| {
        let text = name.strip_prefix("te.model.language_model.");
        text.is_some_and(|name| name.starts_with("layers.35.") || name == "norm.weight")
            || name.contains(".time_conv.")
    };
    for prefix in ["model.diffusion_model.", ""] {
        reads_whole_but("krea2.poem", &["size=12b"], &krea2_release(prefix), past);
    }
}

/// A release of Krea 2, its denoiser's names after `prefix`.
fn krea2_release(prefix: &str) -> Release {
    let (dim, text) = (6144, 2560);
    let mut t = crate::common::Tensors::new(&format!("dit.{prefix}"));
    let block = |t: &mut crate::common::Tensors, s: String, dim, over, inter| {
        for (leg, out) in [
            ("wq", dim),
            ("wk", over),
            ("wv", over),
            ("gate", dim),
            ("wo", dim),
        ] {
            t.linear(format!("{s}.attn.{leg}"), out, dim);
        }
        for (leg, out, inp) in [
            ("gate", inter, dim),
            ("up", inter, dim),
            ("down", dim, inter),
        ] {
            t.linear(format!("{s}.mlp.{leg}"), out, inp);
        }
        for norm in ["qnorm", "knorm"] {
            t.put(format!("{s}.attn.qknorm.{norm}.scale"), &[128]);
        }
        for norm in ["prenorm", "postnorm"] {
            t.put(format!("{s}.{norm}.scale"), &[dim]);
        }
    };
    for i in 0..28 {
        block(&mut t, format!("blocks.{i}"), dim, 1536, 16384);
        t.put(format!("blocks.{i}.mod.lin"), &[6 * dim]);
    }
    for i in 0..2 {
        for blocks in ["layerwise_blocks", "refiner_blocks"] {
            block(&mut t, format!("txtfusion.{blocks}.{i}"), text, text, 6912);
        }
    }
    t.linear("txtfusion.projector", 1, 12);
    t.put("txtmlp.0.scale", &[text]);
    t.biased("txtmlp.1", dim, text);
    t.biased("txtmlp.3", dim, dim);
    t.biased("first", dim, 64);
    t.biased("tmlp.0", dim, 256);
    t.biased("tmlp.2", dim, dim);
    t.biased("tproj.1", 6 * dim, dim);
    t.put("last.norm.scale", &[dim]);
    t.put("last.modulation.lin", &[2, dim]);
    t.biased("last.linear", 64, dim);

    t.under("te.model.language_model.");
    t.linear("embed_tokens", 151_936, text);
    t.put("norm.weight", &[text]);
    for l in 0..36 {
        let s = format!("layers.{l}.");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            t.put(format!("{s}{norm}.weight"), &[text]);
        }
        for (leg, out, inp) in [
            ("q", 4096, text),
            ("k", 1024, text),
            ("v", 1024, text),
            ("o", text, 4096),
        ] {
            t.linear(format!("{s}self_attn.{leg}_proj"), out, inp);
        }
        for norm in ["q_norm", "k_norm"] {
            t.put(format!("{s}self_attn.{norm}.weight"), &[128]);
        }
        t.linear(format!("{s}mlp.gate_proj"), 9728, text);
        t.linear(format!("{s}mlp.up_proj"), 9728, text);
        t.linear(format!("{s}mlp.down_proj"), text, 9728);
    }

    t.under("vae.");
    qwen_image_vae(&mut t);
    t.release()
}

/// A LoRA of Krea 2 names every layer of its transformer as either codebase
/// does, whatever the tool puts before them; the projector over the encoder's
/// taps, one row there, is a weight a tap here.
#[test]
fn krea2_loras_name_its_layers() {
    let program = crate::common::program("krea2.poem", &["size=12b"]);
    let names = (program.lora_names())
        .expect("its importer names them")
        .expect("it reads LoRAs");
    let is = |name: &str, weight: &str, shape: &[u64]| {
        for tool in ["diffusion_model.", "lora_unet_", "transformer.", ""] {
            let held = &names[&format!("{tool}{name}")];
            assert_eq!((&*held.name, &held.shape[..]), (weight, shape), "{name}");
        }
    };
    for (own, theirs, weight, shape) in [
        ("first", "img_in", "dit.first.w", [6144, 64]),
        (
            "tmlp.2",
            "time_embed.linear_2",
            "dit.tmlp_2.w",
            [6144, 6144],
        ),
        ("tproj.1", "time_mod_proj", "dit.tproj.w", [36864, 6144]),
        (
            "txtmlp.1",
            "txt_in.linear_1",
            "dit.txtfusion.txt_fc1.w",
            [6144, 2560],
        ),
        (
            "last.linear",
            "final_layer.linear",
            "dit.last_linear.w",
            [64, 6144],
        ),
        (
            "blocks.27.attn.wv",
            "transformer_blocks.27.attn.to_v",
            "dit.blocks.27.wv",
            [1536, 6144],
        ),
        (
            "blocks.0.attn.wo",
            "transformer_blocks.0.attn.to_out.0",
            "dit.blocks.0.wo",
            [6144, 6144],
        ),
        (
            "blocks.3.mlp.down",
            "transformer_blocks.3.ff.down",
            "dit.blocks.3.mlp.down",
            [6144, 16384],
        ),
        (
            "txtfusion.refiner_blocks.1.attn.gate",
            "text_fusion.refiner_blocks.1.attn.to_gate",
            "dit.txtfusion.refiners.1.gate",
            [2560, 2560],
        ),
        (
            "txtfusion.layerwise_blocks.0.mlp.up",
            "text_fusion.layerwise_blocks.0.ff.up",
            "dit.txtfusion.layerwise.0.mlp.up",
            [6912, 2560],
        ),
    ] {
        is(&format!("{own}.weight"), weight, &shape);
        is(&format!("{theirs}.weight"), weight, &shape);
    }
    for tap in 0..12 {
        let weight = format!("dit.txtfusion.proj_w.{tap}");
        is(
            &format!("txtfusion.projector.weight[:, {tap}]"),
            &weight,
            &[1],
        );
        is(
            &format!("text_fusion.projector.weight[:, {tap}]"),
            &weight,
            &[1],
        );
    }
    // Every product of the transformer, and nothing else.
    let mut held: Vec<&str> = names.values().map(|weight| &*weight.name).collect();
    held.sort_unstable();
    held.dedup();
    assert_eq!(held.len(), 8 * (28 + 2 + 2) + 7 + 12);
}

/// FLUX.2 [klein] 4B, its denoiser and its VAE by diffusers' names, and by their makers', after
/// ComfyUI's prefix and after none. What its text encoder holds past the last layer it takes is
/// passed over.
#[test]
fn flux2() {
    let past = |name: &str| {
        let layer = name.strip_prefix("te.model.layers.");
        let layer = layer.and_then(|name| name.split('.').next()?.parse::<u32>().ok());
        layer.is_some_and(|layer| layer >= 27) || name == "te.model.norm.weight"
    };
    for named in [None, Some(""), Some("model.diffusion_model.")] {
        reads_whole_but(
            "flux2.poem",
            &["size=klein_4b"],
            &flux2_release(named),
            past,
        );
    }
}

/// A release of [klein] 4B: by diffusers' names, or by its makers', the denoiser's after `own`.
fn flux2_release(own: Option<&str>) -> Release {
    let (dim, inter, text) = (3072, 9216, 2560);
    let mut t = crate::common::Tensors::new(&format!("dit.{}", own.unwrap_or_default()));
    let is = |ours: &str, theirs: &str| (if own.is_some() { ours } else { theirs }).to_string();
    let embeds = "time_guidance_embed.timestep_embedder.linear_";
    for (ours, theirs, out, inp) in [
        ("img_in", "x_embedder", dim, 128),
        ("txt_in", "context_embedder", dim, 3 * text),
        ("time_in.in_layer", &*format!("{embeds}1"), dim, 256),
        ("time_in.out_layer", &*format!("{embeds}2"), dim, dim),
        (
            "double_stream_modulation_img.lin",
            "double_stream_modulation_img.linear",
            6 * dim,
            dim,
        ),
        (
            "double_stream_modulation_txt.lin",
            "double_stream_modulation_txt.linear",
            6 * dim,
            dim,
        ),
        (
            "single_stream_modulation.lin",
            "single_stream_modulation.linear",
            3 * dim,
            dim,
        ),
        (
            "final_layer.adaLN_modulation.1",
            "norm_out.linear",
            2 * dim,
            dim,
        ),
        ("final_layer.linear", "proj_out", 128, dim),
    ] {
        t.linear(is(ours, theirs), out, inp);
    }
    for i in 0..5 {
        let (ours, theirs) = (
            format!("double_blocks.{i}."),
            format!("transformer_blocks.{i}."),
        );
        for (side, legs, norms, back, ff) in [
            (
                "img",
                ["to_q", "to_k", "to_v"],
                ["norm_q", "norm_k"],
                "to_out.0",
                "ff",
            ),
            (
                "txt",
                ["add_q_proj", "add_k_proj", "add_v_proj"],
                ["norm_added_q", "norm_added_k"],
                "to_add_out",
                "ff_context",
            ),
        ] {
            let (attn, mlp) = (format!("{ours}{side}_attn."), format!("{ours}{side}_mlp."));
            if own.is_some() {
                t.linear(format!("{attn}qkv"), 3 * dim, dim);
                for norm in ["query_norm", "key_norm"] {
                    t.put(format!("{attn}norm.{norm}.scale"), &[128]);
                }
            } else {
                for leg in legs {
                    t.linear(format!("{theirs}attn.{leg}"), dim, dim);
                }
                for norm in norms {
                    t.put(format!("{theirs}attn.{norm}.weight"), &[128]);
                }
            }
            let back = format!("{theirs}attn.{back}");
            t.linear(is(&format!("{attn}proj"), &back), dim, dim);
            let (into, out) = (
                format!("{theirs}{ff}.linear_in"),
                format!("{theirs}{ff}.linear_out"),
            );
            t.linear(is(&format!("{mlp}0"), &into), 2 * inter, dim);
            t.linear(is(&format!("{mlp}2"), &out), dim, inter);
        }
    }
    for i in 0..20 {
        let (ours, theirs) = (
            format!("single_blocks.{i}."),
            format!("single_transformer_blocks.{i}.attn."),
        );
        let into = format!("{theirs}to_qkv_mlp_proj");
        t.linear(
            is(&format!("{ours}linear1"), &into),
            3 * dim + 2 * inter,
            dim,
        );
        let out = format!("{theirs}to_out");
        t.linear(is(&format!("{ours}linear2"), &out), dim, dim + inter);
        for (norm, their) in [("query_norm", "norm_q"), ("key_norm", "norm_k")] {
            let (norm, their) = (
                format!("{ours}norm.{norm}.scale"),
                format!("{theirs}{their}.weight"),
            );
            t.put(is(&norm, &their), &[128]);
        }
    }

    t.under("te.model.");
    t.linear("embed_tokens", 151_936, text);
    t.put("norm.weight", &[text]);
    for l in 0..36 {
        let s = format!("layers.{l}.");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            t.put(format!("{s}{norm}.weight"), &[text]);
        }
        for (leg, out, inp) in [
            ("q", 4096, text),
            ("k", 1024, text),
            ("v", 1024, text),
            ("o", text, 4096),
        ] {
            t.linear(format!("{s}self_attn.{leg}_proj"), out, inp);
        }
        for norm in ["q_norm", "k_norm"] {
            t.put(format!("{s}self_attn.{norm}.weight"), &[128]);
        }
        t.linear(format!("{s}mlp.gate_proj"), 9728, text);
        t.linear(format!("{s}mlp.up_proj"), 9728, text);
        t.linear(format!("{s}mlp.down_proj"), text, 9728);
    }

    let mut t = t.at(Dtype::F32);
    t.under("vae.");
    if own.is_some() {
        flux2_vae_of_its_makers(&mut t, [128, 256, 512, 512]);
    } else {
        flux2_vae(&mut t, [128, 256, 512, 512], [128, 256, 512, 512]);
    }
    t.release()
}

/// FLUX.2's VAE as its makers store it, its stages these many channels wide.
fn flux2_vae_of_its_makers(t: &mut crate::common::Tensors, stages: [usize; 4]) {
    let conv = |t: &mut crate::common::Tensors, stem: &str, out, inp, side| {
        t.put(format!("{stem}.weight"), &[out, inp, side, side]);
        t.put(format!("{stem}.bias"), &[out]);
    };
    let resnet = |t: &mut crate::common::Tensors, stem: &str, inp, out| {
        t.norm(format!("{stem}.norm1"), inp);
        conv(t, &format!("{stem}.conv1"), out, inp, 3);
        t.norm(format!("{stem}.norm2"), out);
        conv(t, &format!("{stem}.conv2"), out, out, 3);
        if inp != out {
            conv(t, &format!("{stem}.nin_shortcut"), out, inp, 1);
        }
    };
    let top = stages[3];
    t.put("bn.running_mean", &[128]);
    t.put("bn.running_var", &[128]);
    conv(t, "encoder.quant_conv", 64, 64, 1);
    conv(t, "decoder.post_quant_conv", 32, 32, 1);
    conv(t, "encoder.conv_in", stages[0], 3, 3);
    conv(t, "encoder.conv_out", 64, top, 3);
    conv(t, "decoder.conv_in", top, 32, 3);
    conv(t, "decoder.conv_out", 3, stages[0], 3);
    for (half, last) in [("encoder", top), ("decoder", stages[0])] {
        for i in 1..3 {
            resnet(t, &format!("{half}.mid.block_{i}"), top, top);
        }
        t.norm(format!("{half}.mid.attn_1.norm"), top);
        for leg in ["q", "k", "v", "proj_out"] {
            conv(t, &format!("{half}.mid.attn_1.{leg}"), top, top, 1);
        }
        t.norm(format!("{half}.norm_out"), last);
    }
    let mut from = stages[0];
    for (i, to) in stages.into_iter().enumerate() {
        for r in 0..2 {
            resnet(t, &format!("encoder.down.{i}.block.{r}"), from, to);
            from = to;
        }
        if i < 3 {
            conv(t, &format!("encoder.down.{i}.downsample.conv"), to, to, 3);
        }
    }
    let mut from = top;
    for (i, to) in stages.into_iter().enumerate().rev() {
        for r in 0..3 {
            resnet(t, &format!("decoder.up.{i}.block.{r}"), from, to);
            from = to;
        }
        if i > 0 {
            conv(t, &format!("decoder.up.{i}.upsample.conv"), to, to, 3);
        }
    }
}

/// A LoRA of FLUX.2 names every layer of its denoiser as its makers or diffusers do, whatever
/// the tool puts before them. A layer that is several weights here is named by the part each is,
/// and one whose rows lie otherwise by those rows in turn.
#[test]
fn flux2_loras_name_its_layers() {
    for (size, dim, inter) in [("klein_4b", 3072u64, 9216u64), ("klein_9b", 4096, 12288)] {
        let args = [format!("size={size}")];
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let program = crate::common::program("flux2.poem", &args);
        let names = (program.lora_names())
            .expect("its importer names them")
            .expect("it reads LoRAs");
        let run = |at: u64| format!("{}:{}", at * dim, (at + 1) * dim);
        let turned = |order: &[u64]| {
            let runs: Vec<String> = order.iter().map(|&at| run(at)).collect();
            format!("[{}]", runs.join("+"))
        };
        let (q, v) = (turned(&[0]), turned(&[2]));
        let (three, six) = (turned(&[1, 0, 2]), turned(&[1, 0, 2, 4, 3, 5]));
        let back = format!("[:, {dim}:{}]", dim + inter);
        for (ours, theirs, weight) in [
            ("img_in.weight", "x_embedder.weight", "dit.x_embed"),
            (
                &*format!("double_blocks.0.img_attn.qkv.weight{v}"),
                "transformer_blocks.0.attn.to_v.weight",
                "dit.double.0.img.attn.v",
            ),
            (
                &*format!("double_blocks.4.txt_attn.qkv.weight{q}"),
                "transformer_blocks.4.attn.add_q_proj.weight",
                "dit.double.4.txt.attn.q",
            ),
            (
                "double_blocks.1.txt_mlp.2.weight",
                "transformer_blocks.1.ff_context.linear_out.weight",
                "dit.double.1.txt.ff.linear_out",
            ),
            (
                "single_blocks.19.linear1.weight",
                "single_transformer_blocks.19.attn.to_qkv_mlp_proj.weight",
                "dit.single.19.in_proj",
            ),
            (
                &*format!("single_blocks.0.linear2.weight{back}"),
                &*format!("single_transformer_blocks.0.attn.to_out.weight{back}"),
                "dit.single.0.out_mlp",
            ),
            (
                &*format!("double_stream_modulation_img.lin.weight{six}"),
                &*format!("double_stream_modulation_img.linear.weight{six}"),
                "dit.mod_img",
            ),
            (
                &*format!("single_stream_modulation.lin.weight{three}"),
                &*format!("single_stream_modulation.linear.weight{three}"),
                "dit.mod_single",
            ),
            (
                &*format!("final_layer.adaLN_modulation.1.weight{}", turned(&[1, 0])),
                "norm_out.linear.weight",
                "dit.norm_out",
            ),
        ] {
            for tool in ["diffusion_model.", "lora_unet_", "transformer.", ""] {
                for name in [ours, theirs] {
                    let held = names.get(&format!("{tool}{name}"));
                    assert_eq!(held.map(|held| &*held.name), Some(weight), "{name}");
                }
            }
        }
        let params = params_of("flux2.poem", &args);
        let mut matrices: std::collections::BTreeSet<&str> = (params.iter())
            .filter(|(path, (shape, _))| {
                (path.starts_with("dit.") || path.starts_with("te.proj.")) && shape.len() == 2
            })
            .map(|(path, _)| path.as_str())
            .collect();
        for weight in names.values() {
            matrices.remove(weight.name.as_str());
        }
        assert!(matrices.is_empty(), "no LoRA reaches {matrices:?}");
    }
}

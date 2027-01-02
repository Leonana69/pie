//! A diffusion model as the tools people draw with keep it: its denoiser a file of its own, by its
//! makers' names and after ComfyUI's prefix, with its text encoder and its VAE each a file near it
//! (`checkpoint::file::pieces`). Each is read whole, as its diffusers pipeline is.

use crate::common::{Dtype, Release, lands, reads_whole, reads_whole_but};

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
    "blocks=2",
    "dim=256",
    "heads=2",
    "inter=512",
    "context_in=1024",
    "encoder=d0p8b",
    "encoder_layers=4",
];

/// A release of [`MOSS_IMAGE`], its denoiser as its pipeline stores it or, `comfy`, as ComfyUI
/// saves it, its text encoder the pipeline's or, `alone`, that of a whole model.
fn moss_image_release(comfy: bool, alone: bool) -> Release {
    let (dim, inter, head, te, te_inter) = (256, 512, 128, 1024, 3584);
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
        t.linear(format!("{s}mlp.gate_proj"), te_inter, te);
        t.linear(format!("{s}mlp.up_proj"), te_inter, te);
        t.linear(format!("{s}mlp.down_proj"), te, te_inter);
        if l == 3 {
            t.linear(format!("{s}self_attn.q_proj"), 2 * 8 * 256, te);
            t.linear(format!("{s}self_attn.k_proj"), 2 * 256, te);
            t.linear(format!("{s}self_attn.v_proj"), 2 * 256, te);
            t.linear(format!("{s}self_attn.o_proj"), te, 8 * 256);
            t.put(format!("{s}self_attn.q_norm.weight"), &[256]);
            t.put(format!("{s}self_attn.k_norm.weight"), &[256]);
        } else {
            let g = format!("{s}linear_attn.");
            t.linear(format!("{g}in_proj_qkv"), 6144, te);
            t.linear(format!("{g}in_proj_z"), 2048, te);
            t.linear(format!("{g}in_proj_b"), 16, te);
            t.linear(format!("{g}in_proj_a"), 16, te);
            t.conv1d(format!("{g}conv1d"), 6144, 1, 4, false);
            t.put(format!("{g}dt_bias"), &[16]);
            t.put_as(format!("{g}A_log"), &[16], Dtype::F32);
            let kept = if alone { Dtype::F32 } else { Dtype::BF16 };
            t.put_as(format!("{g}norm.weight"), &[128], kept);
            t.linear(format!("{g}out_proj"), te, 2048);
        }
    }

    let mut t = t.at(Dtype::F32);
    t.under("vae.");
    flux2_vae(&mut t, [128, 256, 512, 512], [96, 192, 384, 384]);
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

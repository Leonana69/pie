//! A diffusion model as the tools people draw with keep it: its denoiser a file of its own, by its
//! makers' names and after ComfyUI's prefix, with its text encoder and its VAE each a file near it
//! (`checkpoint::file::pieces`). Each is read whole, as its diffusers pipeline is.

use crate::common::{Dtype, Release, reads_whole_but};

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

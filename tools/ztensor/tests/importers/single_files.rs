//! A diffusion model as the tools people draw with keep it: its denoiser a file of its own, by its
//! makers' names and after ComfyUI's prefix, with its text encoder and its VAE each a file near it
//! (`checkpoint::file::pieces`). Each is read whole, as its diffusers pipeline is.

use crate::common::{Release, reads_whole_but};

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

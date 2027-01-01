//! Anima answers what its release's own code does (ComfyUI comfy/ldm/anima/model.py,
//! comfy/ldm/cosmos/predict2.py and comfy/text_encoders/llama.py): a miniature of two layers a
//! stack runs on the host over weights drawn here by their names. Its denoiser takes one step, on
//! a picture taller than it is wide, each row placed by the program itself; its text rows are a
//! prompt read by both encoders in one pass, the adapter's pieces beside its Qwen words. The
//! numbers below are that code's, over the same weights in f32.

use crate::common::bf16;
use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::star::{Knobs, Source};
use poem::{Dtype, Platform};
use poem_ir::Request;

const ENTRY: &str = "anima(adaln=32,adapter_inter=256,adapter_layers=2,dim=256,dit_layers=2,\
                     heads=2,inter=512,layers=2,size=2b,t5_vocab=64,te_head_dim=64,te_hidden=128,\
                     te_inter=256,te_kv_heads=1,te_layers=2,te_q_heads=2,te_vocab=64,text_dim=128)";

/// The prompt's rows the denoiser reads and the latent's frames, height and width.
const TEXT: usize = 5;
const CLIP: [u32; 3] = [1, 6, 4];
const CHANNELS: usize = 16;
const CONTEXT: usize = 128;
const TIMESTEP: f32 = 717.0;

/// The velocity's channels 0, 5, 10 and 15 at each of these latents (row, column).
const VELOCITY: [((usize, usize), [f32; 4]); 5] = [
    ((0, 0), [-0.4891, -0.5055, -0.1278, -1.1158]),
    ((0, 3), [1.1021, 0.2327, -0.5569, 0.7320]),
    ((1, 0), [0.4007, 0.6119, 0.7592, -0.4033]),
    ((3, 2), [0.8277, 1.0276, 0.3459, -0.8335]),
    ((5, 3), [0.1660, 0.9142, 0.3319, 1.2045]),
];

/// A prompt as Qwen's words and as T5's pieces.
const WORDS: [u32; 4] = [3, 41, 7, 60];
const PIECES: [u32; 6] = [9, 22, 5, 5, 48, 1];

/// The most rows a prompt holds.
const LONGEST: usize = 512;

/// The adapter's columns 0, 40, 80 and 127 at each piece.
const ROWS: [[f32; 4]; 6] = [
    [0.0265, 0.3756, -0.9665, 0.0557],
    [-0.0660, 0.4098, -0.8989, 0.1141],
    [-0.1854, 0.2868, -0.8294, 0.4851],
    [-0.1310, 0.2703, -0.8363, 0.5002],
    [-0.3089, 0.4199, -0.5273, 0.1707],
    [-0.4477, 0.5715, -0.1103, 0.1304],
];

/// `count` numbers in [-0.5, 0.5), drawn of `name`.
fn units(name: &str, count: usize) -> Vec<f32> {
    let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    let mut seed = hash | 1;
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 40) as i64 - (1 << 23)) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

/// The weight `name`: a norm's gains about 1; an attention's products and a vocabulary's rows
/// wide, so that where each row sits tells; the rest an eighth as wide.
fn plane(name: &str, len: usize) -> Vec<f32> {
    // (the one the program states: of a key past its query, nothing)
    if name == "te.causal" {
        let head = |at| if at < LONGEST { 0.0 } else { -1e30 };
        return (0..len).map(|at| head(at % (2 * LONGEST - 1))).collect();
    }
    let norm = name.contains("norm");
    let wide = (name.rsplit('.').take(2)).any(|n| ["q", "k", "v", "o", "out"].contains(&n))
        || ["te.embed", "adapter.embed"].contains(&name);
    let scale = if wide { 1.0 } else { 0.125 };
    (units(name, len).into_iter())
        .map(|u| bf16(if norm { 1.0 + u } else { u * scale }))
        .collect()
}

/// What the step `step` makes of the miniature's trace reads out as `output`.
fn read_out(
    output: &str,
    step: impl Fn(&dyn Fn(&[(&str, &str)], usize) -> u64) -> StreamStep,
) -> Vec<f32> {
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let knobs = Knobs {
        compute: Some(Dtype::Bf16),
        ..Default::default()
    };
    let trace = poem_compiler::catalog::open_spelled(&Source::dir(models), ENTRY)
        .unwrap_or_else(|why| panic!("{}", why.0))
        .trace("anima_mini", Platform::Cuda, &knobs)
        .expect("the miniature traces");
    let mut host = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
    let word = |switches: &[(&str, &str)], rows: usize| {
        let asked = Request::new(rows as u32, false).switched("positions", "computed");
        let asked = (switches.iter()).fold(asked, |asked, (name, at)| asked.switched(name, at));
        trace.facts.word(&asked)
    };
    let outs = host
        .stream(&step(&word))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let Some(Output {
        values: Values::F32(got),
        ..
    }) = outs.into_iter().rfind(|o| o.name == output)
    else {
        panic!("the step reads out no {output}");
    };
    got
}

#[test]
fn one_step_answers_its_release_s_velocity() {
    let patches = (CLIP[1] / 2 * CLIP[2] / 2) as usize;
    let voxels = CLIP.iter().product::<u32>() as usize;
    let drawn = |name: &str, count| -> Vec<f32> {
        (units(name, count).iter()).map(|u| bf16(4.0 * u)).collect()
    };
    let mut context = drawn("context", TEXT * CONTEXT);
    context.resize((TEXT + patches) * CONTEXT, 0.0);
    let got = read_out("velocity", |word| StreamStep {
        lanes: vec![
            StreamLane {
                word: word(&[("reading", "denoise"), ("stream", "context")], TEXT),
                rows: TEXT,
                clip: None,
            },
            StreamLane {
                word: word(&[("reading", "denoise"), ("stream", "latents")], patches),
                rows: patches,
                clip: Some(CLIP),
            },
        ],
        inputs: vec![
            ("timestep", vec![TIMESTEP; 2]),
            ("context", context.clone()),
            ("latents", drawn("latents", voxels * CHANNELS)),
        ],
        tokens: Vec::new(),
    });
    assert_eq!(got.len(), voxels * CHANNELS);
    for ((h, w), want) in VELOCITY {
        let at = (h * CLIP[2] as usize + w) * CHANNELS;
        for (ch, want) in [0, 5, 10, 15].into_iter().zip(want) {
            let got = got[at + ch];
            assert!(
                (got - want).abs() < 0.02,
                "latent ({h}, {w}) channel {ch}: {got} for the release's {want}"
            );
        }
    }
}

#[test]
fn a_prompt_read_twice_over_answers_its_release_s_rows() {
    let got = read_out("hidden", |word| StreamStep {
        lanes: vec![
            StreamLane {
                word: word(&[("reading", "text")], WORDS.len()),
                rows: WORDS.len(),
                clip: None,
            },
            StreamLane {
                word: word(&[("reading", "text_2")], PIECES.len()),
                rows: PIECES.len(),
                clip: None,
            },
        ],
        inputs: Vec::new(),
        tokens: [&WORDS[..], &PIECES[..]].concat(),
    });
    let pieces = &got[got.len() - PIECES.len() * CONTEXT..];
    for (row, want) in ROWS.iter().enumerate() {
        for (at, want) in [0, 40, 80, 127].into_iter().zip(want) {
            let got = pieces[row * CONTEXT + at];
            assert!(
                (got - want).abs() < 0.05,
                "piece {row} column {at}: {got} for the release's {want}"
            );
        }
    }
}

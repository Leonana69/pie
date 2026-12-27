//! MOSS-Image's denoiser answers what its release's does (`MOSSImageTransformer`,
//! OpenMOSS-Team/MOSS-Image-SFT pipeline_moss_image.py): a miniature of two blocks runs one
//! denoise step on the host over weights drawn here by their names, on a picture taller than it
//! is wide, each row placed by the program itself. The velocities below are the release's own
//! code's, over the same weights in f32.

use crate::common::bf16;
use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::star::{Knobs, Source};
use poem::{Dtype, Platform};
use poem_ir::Request;

const ENTRY: &str =
    "moss_image(dim=256,heads=2,inter=512,layers=2,size=5b,te_hidden=256,te_layers=1)";
/// The prompt's rows and the latent's frames, height and width.
const TEXT: usize = 5;
const CLIP: [u32; 3] = [1, 6, 4];
const CHANNELS: usize = 32;
const CONTEXT: usize = 256;
const TIMESTEP: f32 = 717.0;

/// The velocity's channels 0, 7, 15 and 31 at each of these latents (row, column).
const WANT: [((usize, usize), [f32; 4]); 5] = [
    ((0, 0), [0.7419, 0.2219, -0.0186, -0.1548]),
    ((0, 3), [1.3317, -0.7385, -0.7190, -0.5631]),
    ((1, 0), [-0.1055, -0.0931, -0.1357, -0.0849]),
    ((3, 2), [0.3529, 0.2139, -0.0413, -0.0390]),
    ((5, 3), [-0.3865, 0.0323, 0.0125, -0.4881]),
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

/// The weight `name`: a norm's gains about 1; an attention's products wide, so that where each
/// row sits tells; the rest an eighth as wide.
fn plane(name: &str, len: usize) -> Vec<f32> {
    let norm = name.contains("norm");
    let attention = (name.rsplit('.').take(2)).any(|n| ["q", "k", "v", "out", "qkv"].contains(&n));
    let scale = if attention { 1.0 } else { 0.125 };
    (units(name, len).into_iter())
        .map(|u| bf16(if norm { 1.0 + u } else { u * scale }))
        .collect()
}

#[test]
fn one_step_answers_the_release_s_velocity() {
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let knobs = Knobs {
        kv: Some(Dtype::Bf16),
        compute: Some(Dtype::Bf16),
        ..Default::default()
    };
    let trace = poem_compiler::catalog::open_spelled(&Source::dir(models), ENTRY)
        .unwrap_or_else(|why| panic!("{}", why.0))
        .trace("moss_image_mini", Platform::Cuda, &knobs)
        .expect("the miniature traces");
    let mut host = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
    let word = |stream: &str| {
        let asked = Request::new(TEXT as u32, false).switched("reading", "denoise");
        (trace.facts).word(
            &asked
                .switched("stream", stream)
                .switched("positions", "computed"),
        )
    };
    let patches = (CLIP[1] / 2 * CLIP[2] / 2) as usize;
    let voxels = CLIP.iter().product::<u32>() as usize;
    let mut context: Vec<f32> = (units("context", TEXT * CONTEXT).iter())
        .map(|u| bf16(4.0 * u))
        .collect();
    context.resize((TEXT + patches) * CONTEXT, 0.0);
    let latents: Vec<f32> = (units("latents", voxels * CHANNELS).iter())
        .map(|u| bf16(4.0 * u))
        .collect();
    let step = StreamStep {
        lanes: vec![
            StreamLane {
                word: word("context"),
                rows: TEXT,
                clip: None,
            },
            StreamLane {
                word: word("latents"),
                rows: patches,
                clip: Some(CLIP),
            },
        ],
        inputs: vec![
            ("timestep", vec![TIMESTEP; 2]),
            ("context", context),
            ("latents", latents),
        ],
        tokens: Vec::new(),
    };
    let outs = host.stream(&step).unwrap_or_else(|e| panic!("{e:#}"));
    let Some(Output {
        values: Values::F32(got),
        ..
    }) = outs.iter().find(|o| o.name == "velocity")
    else {
        panic!("the step reads out no velocity");
    };
    assert_eq!(got.len(), voxels * CHANNELS);
    for ((h, w), want) in WANT {
        let at = (h * CLIP[2] as usize + w) * CHANNELS;
        for (ch, want) in [0, 7, 15, 31].into_iter().zip(want) {
            let got = got[at + ch];
            assert!(
                (got - want).abs() < 0.02,
                "latent ({h}, {w}) channel {ch}: {got} for the release's {want}"
            );
        }
    }
}

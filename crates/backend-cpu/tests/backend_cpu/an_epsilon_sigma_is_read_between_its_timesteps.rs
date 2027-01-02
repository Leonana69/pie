//! An epsilon model's sigma (`models/lib/schedules.poem` `epsilon_sigma`) at
//! a timestep between two whole ones is k-diffusion's (`DiscreteSchedule`'s
//! `t_to_sigma`), the log of the sigma a line between theirs, and the one the
//! guest reads that timestep of (`inferlet::latent::TrainedSigmas`); at a
//! whole timestep it is the trained one.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

const PROGRAM: &str = r#"
load("./lib/schedules.poem", "epsilon_sigma", "scaled_linear_betas")

def model():
    def forward(s, inputs):
        t = inputs.input("t", "row", 1, dtype.f32)
        output("sigma", epsilon_sigma(t, 1, scaled_linear_betas(0.00085, 0.012)))

    return program(struct(), forward)
"#;

fn sigma(t: f32) -> f32 {
    let source = Source::files([
        ("sigma.poem", PROGRAM),
        (
            "lib/schedules.poem",
            include_str!("../../../../models/lib/schedules.poem"),
        ),
    ])
    .unwrap();
    let trace = Program::open_with_args(&source, "sigma.poem", &poem::Args::new())
        .and_then(|p| p.trace("sigma", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mut fwd = Forward::new(trace.clone(), None, &|_: &str, _: usize| Vec::new())
        .expect("the host forward builds");
    let outs = fwd
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: trace.facts.word(&poem_ir::Request::new(1, false)),
                rows: 1,
                clip: None,
            }],
            inputs: vec![("t", vec![t])],
            tokens: vec![],
        })
        .expect("the lane runs");
    let Values::F32(v) = &outs[0].values else {
        panic!("a float sigma");
    };
    v[0]
}

#[test]
fn an_epsilon_sigma_is_read_between_its_timesteps() {
    // (torch f64: `betas = linspace(sqrt(0.00085), sqrt(0.012), 1000)²`)
    for (t, want) in [
        (0.0, 0.029_167_158),
        (1.0, 0.041_314_412),
        (999.0, 14.614_641_229),
        (0.080_863_33, 0.03),
        (169.314_77, 0.5),
        (795.173_1, 5.0),
        (991.884_4, 14.0),
    ] {
        let got = f64::from(sigma(t));
        assert!(
            (got - want).abs() <= 2e-5 * want,
            "timestep {t}: {got}, not {want}"
        );
    }
}

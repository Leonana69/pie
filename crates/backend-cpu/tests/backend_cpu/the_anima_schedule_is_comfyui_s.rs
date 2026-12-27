//! Anima's `schedule` reading, run on the host with no weights, is the static shift of 3 its
//! release samples under (ComfyUI comfy/supported_models.py `Anima`, comfy/model_sampling.py
//! `ModelSamplingDiscreteFlow`, comfy/samplers.py `simple_scheduler`), whatever the picture's
//! size. The values below are what that scheduler answers.

use crate::schedule::Schedule;

/// A case: steps and the release's sigmas.
type Case = (u32, &'static [f64]);

const CASES: &[Case] = &[
    (1, &[1.0000000]),
    (4, &[1.0000000, 0.9000000, 0.7500000, 0.5000000]),
    (
        8,
        &[
            1.0000000, 0.9545454, 0.9000000, 0.8333333, 0.7500000, 0.6428571, 0.5000000, 0.3000000,
        ],
    ),
    (
        10,
        &[
            1.0000000, 0.9642857, 0.9230770, 0.8749999, 0.8181818, 0.7500000, 0.6666667, 0.5625000,
            0.4285715, 0.2500000,
        ],
    ),
    (
        20,
        &[
            1.0000000, 0.9827586, 0.9642857, 0.9444445, 0.9230770, 0.9000000, 0.8749999, 0.8478261,
            0.8181818, 0.7857144, 0.7500000, 0.7105263, 0.6666667, 0.6176470, 0.5625000, 0.5000000,
            0.4285715, 0.3461539, 0.2500000, 0.1363636,
        ],
    ),
];

#[test]
fn anima_samples_under_a_static_shift() {
    let mut lane = Schedule::of("anima(size=2b)");
    for &(steps, want) in CASES {
        for cells in [4 * 1024, 4 * 9216] {
            for (row, scale) in [("sigmas", 1.0), ("timesteps", 1000.0)] {
                let got = lane.row(row, steps, cells);
                for (i, &w) in want.iter().enumerate() {
                    assert!(
                        (f64::from(got[i]) - w * scale).abs() < 1e-5 * scale,
                        "{cells} cells, {steps} steps: {row} {i} is {} for the release's {}",
                        got[i],
                        w * scale
                    );
                }
                assert!(
                    got[steps as usize..].iter().all(|x| *x == 0.0),
                    "0 past the steps"
                );
            }
        }
    }
}

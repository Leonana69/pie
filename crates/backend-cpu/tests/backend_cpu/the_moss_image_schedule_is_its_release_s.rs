//! MOSS-Image's `schedule` reading, run on the host with no weights, is its release's
//! `MOSSImageScheduler` (OpenMOSS-Team/MOSS-Image-SFT pipeline_moss_image.py): a static shift of
//! 5 over times from 1 to the least it trained at, each sigma then the nearest of its 1000 train
//! steps', whatever the picture's size. The values below are what that scheduler answers.

use crate::schedule::Schedule;

/// A case: steps and the release's sigmas.
type Case = (u32, &'static [f64]);

const CASES: &[Case] = &[
    (1, &[1.0]),
    (4, &[1.0, 0.910, 0.717, 0.024]),
    (8, &[1.0, 0.968, 0.926, 0.871, 0.791, 0.671, 0.463, 0.024]),
    (
        50,
        &[
            1.0, 0.996, 0.992, 0.987, 0.983, 0.978, 0.973, 0.968, 0.963, 0.957, 0.952, 0.946,
            0.939, 0.933, 0.926, 0.919, 0.912, 0.905, 0.897, 0.888, 0.880, 0.871, 0.861, 0.851,
            0.840, 0.829, 0.817, 0.805, 0.791, 0.777, 0.762, 0.746, 0.729, 0.711, 0.692, 0.671,
            0.648, 0.623, 0.597, 0.568, 0.536, 0.501, 0.463, 0.421, 0.373, 0.321, 0.261, 0.193,
            0.115, 0.024,
        ],
    ),
];

#[test]
fn moss_image_samples_on_its_train_steps() {
    let mut lane = Schedule::of("moss_image(size=5b)");
    for &(steps, want) in CASES {
        for cells in [4 * 1024, 4 * 4096] {
            for (row, scale) in [("sigmas", 1.0), ("timesteps", 1000.0)] {
                let got = lane.row(row, steps, cells);
                for (i, &w) in want.iter().enumerate() {
                    assert!(
                        (f64::from(got[i]) - w * scale).abs() < 1e-6 * scale,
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

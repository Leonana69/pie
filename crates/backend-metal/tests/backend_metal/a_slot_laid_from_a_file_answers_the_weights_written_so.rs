#![cfg(target_vendor = "apple")]

//! A slot of a model laid from a file of its own answers, bit for bit, what the
//! model does whose own artifact holds those weights, and another file what
//! another such model does. A lane that reads a slot nothing is laid in is
//! refused, and one that does not is served. So is a part of a slot that a file
//! leaves out.

use std::path::{Path, PathBuf};

use backend_metal::serve::Seated;
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::{Engine, Fill};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Trace, Weight, ops};
use poem_ir::ParamPlacement;

use crate::common::{bf16_bytes, vals};

const VOCAB: usize = 40;
/// (no multiple of 4: the kernel's last run of a row is a part)
const WIDTH: usize = 30;
const OUT: usize = 50;

/// The weights, `(name, rows, columns)`.
const WEIGHTS: [(&str, usize, usize); 4] = [
    ("mid", WIDTH, WIDTH),
    ("proj", OUT, WIDTH),
    ("embed", VOCAB, WIDTH),
    ("more", WIDTH, WIDTH),
];

type Planes = (String, [usize; 2], Vec<f32>);

fn sym(at: usize) -> Weight {
    let (name, rows, columns) = WEIGHTS[at];
    Weight::sym(name, [rows as u64, columns as u64], Dtype::Bf16)
}

/// A token table and a weight read out as a lane's logits, a net between them
/// read by the lanes that turn `net` `on` or to `more`, and a second weight of
/// it by the latter alone.
struct Parted;

impl ForwardHybrid for Parted {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("net", &["off", "on", "more"]);
        let is = |case| poem::fact::switch_is("net", case);
        let x = ops::gather::embed(&inputs.tokens(), &sym(2), VOCAB as u32);
        let x = poem::switch(&x)
            .case(is("on"), |x| ops::linear::matmul(x, &sym(0)))
            .case(is("more"), |x| {
                ops::linear::matmul(&ops::linear::matmul(x, &sym(0)), &sym(3))
            })
            .otherwise(poem::Value::clone);
        let x = ops::linear::matmul(&x, &sym(1));
        let x = ops::gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &x, None);
    }
}

/// The model's own weights.
fn own() -> Vec<Planes> {
    ([1, 2].into_iter())
        .map(|at| {
            let (name, rows, columns) = WEIGHTS[at];
            (
                name.to_string(),
                [rows, columns],
                vals(rows * columns, at as u64),
            )
        })
        .collect()
}

/// The square weight `name`, of values by `seed`.
fn square(name: &str, seed: u64) -> Planes {
    (name.to_string(), [WIDTH, WIDTH], vals(WIDTH * WIDTH, seed))
}

fn write(path: &Path, planes: &[Planes]) {
    let mut planes: Vec<_> = planes.iter().collect();
    planes.sort_by_key(|(name, ..)| name);
    let mut writer = (ztensor::Writer::options()
        .canonical(false)
        .blocks(checkpoint::BLOCK_BYTES))
    .create(path)
    .expect("the container opens");
    for (name, shape, values) in planes {
        let shape: Vec<u64> = shape.iter().map(|&side| side as u64).collect();
        (writer.add(name, shape, ztensor::Leaf::BF16, &bf16_bytes(values))).expect("the plane");
    }
    writer.finish().expect("the container closes");
}

fn load(path: PathBuf, trace: &Trace) -> backend_metal::Metal {
    let boot = backend_metal::DeviceBoot {
        top: Some(backend_metal::Top::EveryRung),
        measure: engine::rates::Measuring::Skip,
        ..backend_metal::DeviceBoot::default()
    };
    let contract_for = super::a_refused_lane_is_refused_alone::contract_for;
    let mut engine = backend_metal::Metal::new(boot, contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 4,
                max_tokens: 16,
                buckets: vec![16],
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 4,
                max_patches: None,
                max_images: None,
                max_voxels: Some(256),
                max_clips: Some(1),
            },
            residency: Residency {
                device: engine::Allowance::WHOLE,
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .expect("the miniature loads");
    let shell = engine.shell_mut().expect("loaded");
    shell.raise_whole().expect("the widest rung");
    engine
}

/// The rows three lanes of `request` read out.
fn rows(
    engine: &mut backend_metal::Metal,
    trace: &Trace,
    request: &Request,
) -> backend_metal::Result<Vec<Vec<f32>>> {
    let shell = engine.shell_mut().expect("loaded");
    let tokens = [vec![5u32], vec![39u32], vec![0u32]];
    let lanes: Vec<Seated<'_>> = (tokens.iter().enumerate())
        .map(|(slot, tokens)| Seated {
            replay_stated: None,
            kv_less: true,
            refs: true,
            ..Seated::of(backend_metal::Lane {
                slot: slot as u32,
                word: trace.facts.word(request),
                tokens,
            })
        })
        .collect();
    shell.fire_seated(&lanes)
}

/// `trace`, its weight `name` that of the slot `net.0`, or of a part of it.
fn slotted(mut trace: Trace, name: &str, placement: ParamPlacement) -> Trace {
    let param = (trace.params.iter_mut())
        .find(|param| param.name == name)
        .expect("it is read");
    param.name = format!("net.0.{name}");
    param.placement = placement;
    trace
}

/// Lays each of `fills`, a slot and the file of `dir` it is laid from.
fn lay(
    engine: &mut backend_metal::Metal,
    dir: &Path,
    fills: &[(&str, &str)],
) -> engine::Result<()> {
    let fills: Vec<_> = (fills.iter())
        .map(|(slot, name)| Fill {
            slot: (*slot).to_string(),
            artifact: dir.join(format!("{name}.zt")),
        })
        .collect();
    engine.programs().expect("it runs programs").lay(&fills)
}

fn asks(case: &str) -> Request {
    Request::new(1, false).switched("net", case)
}

#[test]
fn a_slot_laid_from_a_file_answers_the_weights_written_so() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-slot-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let at = |name: &str| dir.join(format!("{name}.zt"));
    let trace = poem::trace_hybrid("slot-rows", &Parted, Platform::Metal);
    let (on, off) = (asks("on"), asks("off"));
    let mid = |seed| square("mid", seed);
    let mut own = own();
    own.push(square("more", 900));
    let whole = |seed: u64| {
        let name = format!("whole-{seed}");
        let mut planes = own.clone();
        planes.push(mid(seed));
        write(&at(&name), &planes);
        write(&at(&format!("net-{seed}")), &[mid(seed)]);
        rows(&mut load(at(&name), &trace), &trace, &on).expect("the lanes fire")
    };
    let (one, two) = (whole(700), whole(800));
    let plain = rows(&mut load(at("whole-700"), &trace), &trace, &off).expect("the lanes fire");
    assert_ne!(one, two);

    let trace = slotted(trace, "mid", ParamPlacement::Slot);
    write(&at("apart"), &own);
    let mut engine = load(at("apart"), &trace);
    let vacant = |engine: &mut backend_metal::Metal| {
        let refused = rows(engine, &trace, &on).expect_err("nothing is laid there");
        let said = refused.to_string();
        assert!(said.contains("nothing is laid in"), "{said}");
        // (one that does not read it is served)
        assert_eq!(rows(engine, &trace, &off).expect("the lanes fire"), plain);
    };
    let hold = |engine: &mut backend_metal::Metal, fills: &[(&str, &str)]| lay(engine, &dir, fills);
    vacant(&mut engine);
    hold(&mut engine, &[("net.0", "net-700")]).expect("a file is laid");
    assert_eq!(rows(&mut engine, &trace, &on).expect("the lanes fire"), one);
    hold(&mut engine, &[("net.0", "net-800")]).expect("another is laid");
    assert_eq!(rows(&mut engine, &trace, &on).expect("the lanes fire"), two);

    // What is none of the slot's is refused, the slot as it was.
    let narrow = (
        "mid".to_string(),
        [WIDTH, WIDTH - 1],
        vals(WIDTH * (WIDTH - 1), 1),
    );
    write(&at("other-shape"), &[narrow]);
    write(
        &at("more"),
        &[mid(1), ("more".to_string(), [1, 4], vals(4, 1))],
    );
    for (fills, why) in [
        (&[("net.0", "other-shape")][..], "made for another model"),
        (&[("net.0", "more")], "holds 2 weights"),
        (&[("net.0", "apart")], "holds no `mid`"),
        (&[("net.0", "absent")], "cannot be read"),
        (&[("net.1", "net-700")], "no slot of"),
        (
            &[("net.0", "net-700"), ("net.0", "net-800")],
            "not the only one",
        ),
    ] {
        let said = hold(&mut engine, fills).expect_err(why).to_string();
        assert!(said.contains(why), "{fills:?}: {said}");
        assert_eq!(rows(&mut engine, &trace, &on).expect("the lanes fire"), two);
    }
    hold(&mut engine, &[]).expect("the slot is let go of");
    vacant(&mut engine);

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A token table, or another where a lane turns `net` `on`, its rows read out as logits.
struct Tabled;

impl ForwardHybrid for Tabled {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("net", &["off", "on"]);
        let (own, other) = (
            sym(2),
            Weight::sym("other", [VOCAB as u64, WIDTH as u64], Dtype::Bf16),
        );
        let x = poem::switch(&inputs.tokens())
            .case(poem::fact::switch_is("net", "on"), |ids| {
                ops::gather::embed(ids, &other, VOCAB as u32)
            })
            .otherwise(|ids| ops::gather::embed(ids, &own, VOCAB as u32));
        let x = ops::linear::matmul(&x, &sym(1));
        let x = ops::gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &x, None);
    }
}

/// A token table of a slot is no table an engine streams by its rows, as it does the model's
/// own: each file laid answers by its rows, none of the one before.
#[test]
fn a_token_table_of_a_slot_is_the_one_laid_last() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-slot-table-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let at = |name: &str| dir.join(format!("{name}.zt"));
    let trace = poem::trace_hybrid("slot-table", &Tabled, Platform::Metal);
    let table = |seed| {
        (
            "other".to_string(),
            [VOCAB, WIDTH],
            vals(VOCAB * WIDTH, seed),
        )
    };
    let on = asks("on");
    let whole = |seed: u64| {
        let name = format!("whole-{seed}");
        let mut planes = own();
        planes.push(table(seed));
        write(&at(&name), &planes);
        write(&at(&format!("net-{seed}")), &[table(seed)]);
        rows(&mut load(at(&name), &trace), &trace, &on).expect("the lanes fire")
    };
    let answers = [700, 800].map(|seed| (format!("net-{seed}"), whole(seed)));
    assert_ne!(answers[0].1, answers[1].1);

    let trace = slotted(trace, "other", ParamPlacement::Slot);
    write(&at("apart"), &own());
    let mut engine = load(at("apart"), &trace);
    for (name, answer) in answers.iter().chain(&answers) {
        lay(&mut engine, &dir, &[("net.0", name)]).expect("a file is laid");
        assert_eq!(&rows(&mut engine, &trace, &on).unwrap(), answer, "{name}");
    }

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A file that leaves out the part of a slot stated below it answers the lanes that do not read
/// that part, bit for bit as the one that holds it; those that do are refused while it is laid. A
/// file that holds some of the part is none of the slot's.
#[test]
fn a_part_of_a_slot_a_file_leaves_out_is_refused_to_the_lanes_that_read_it() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-slot-part-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let at = |name: &str| dir.join(format!("{name}.zt"));
    let trace = poem::trace_hybrid("slot-parts", &Parted, Platform::Metal);
    let mut planes = own();
    planes.extend([square("mid", 700), square("more", 900)]);
    write(&at("whole"), &planes);
    let mut whole = load(at("whole"), &trace);
    let [on, more] = ["on", "more"].map(|case| rows(&mut whole, &trace, &asks(case)).unwrap());
    assert_ne!(on, more);
    drop(whole);

    let trace = slotted(trace, "mid", ParamPlacement::Slot);
    let trace = slotted(trace, "more", ParamPlacement::SlotPart);
    write(&at("apart"), &own());
    write(&at("plain"), &[square("mid", 700)]);
    write(&at("both"), &[square("mid", 700), square("more", 900)]);
    write(&at("part"), &[square("more", 900)]);
    let mut engine = load(at("apart"), &trace);
    let lay = |engine: &mut backend_metal::Metal, name: &str| lay(engine, &dir, &[("net.0", name)]);
    // (either way round: what the file before held is let go of)
    for _ in 0..2 {
        lay(&mut engine, "plain").expect("a file without the part is laid");
        assert_eq!(rows(&mut engine, &trace, &asks("on")).unwrap(), on);
        let refused = rows(&mut engine, &trace, &asks("more")).expect_err("the part is left out");
        assert!(refused.to_string().contains("nothing is laid in"));
        lay(&mut engine, "both").expect("a file with it is laid");
        assert_eq!(rows(&mut engine, &trace, &asks("on")).unwrap(), on);
        assert_eq!(rows(&mut engine, &trace, &asks("more")).unwrap(), more);
    }
    let refused = lay(&mut engine, "part").expect_err("it lacks the rest");
    assert!(refused.to_string().contains("holds no `mid`"), "{refused}");

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

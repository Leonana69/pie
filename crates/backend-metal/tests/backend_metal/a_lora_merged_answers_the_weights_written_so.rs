#![cfg(target_vendor = "apple")]

//! A model with LoRAs merged into its weights holds and answers, bit for
//! bit, what the same model written with those sums does: linear weights and
//! a convolution, one LoRA and two of other ranks over the same weights, and
//! one of a weight stored joined with another. Taken off, the model is the checkpoint's own again. A LoRA
//! made for another model is refused, and leaves the weights as they were. So
//! does one with a slot of it laid from a file of its own; a lane that reads a
//! slot nothing is laid in is refused, and another is not.

use std::path::{Path, PathBuf};

use backend_metal::serve::Seated;
use checkpoint::file::serve::JOINED_KEY;
use engine::Engine;
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::lora::{Fill, Lora, Merge};
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Trace, Weight, ops};
use poem_ir::InputAxis;

use crate::common::{bf16_bytes, vals};

const VOCAB: usize = 40;
/// (no multiple of 4: the kernel's last run of a row is a part)
const WIDTH: usize = 30;
const OUT: usize = 50;
const CHANNELS: usize = 6;
const TAPS: usize = 9;

/// The weights, `(name, rows, columns)`.
const WEIGHTS: [(&str, usize, usize); 9] = [
    ("mid", WIDTH, WIDTH),
    ("proj", OUT, WIDTH),
    ("conv", CHANNELS, CHANNELS * TAPS),
    ("embed", VOCAB, WIDTH),
    ("wide.0", WIDE, WIDE),
    ("wide.1", WIDE, WIDE),
    ("wide.2", WIDE, WIDE),
    ("wide.table", VOCAB, WIDE),
    ("more", WIDTH, WIDTH),
];
/// (a weight of many pages)
const WIDE: usize = 768;

fn sym(at: usize) -> Weight {
    let (name, rows, columns) = WEIGHTS[at];
    Weight::sym(name, [rows as u64, columns as u64], Dtype::Bf16)
}

/// Two linear weights behind a token table, read out as a lane's logits.
struct Rows;

impl ForwardHybrid for Rows {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &sym(3), VOCAB as u32);
        let x = ops::linear::matmul(&x, &sym(0));
        let x = ops::linear::matmul(&x, &sym(1));
        let x = ops::gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &x, None);
    }
}

/// [`Rows`], its first weight read by the lanes that turn `net` on alone.
struct Under;

impl ForwardHybrid for Under {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("net", &["off", "on"]);
        let x = ops::gather::embed(&inputs.tokens(), &sym(3), VOCAB as u32);
        let x = poem::switch(&x)
            .case(poem::fact::switch_is("net", "on"), |x| {
                ops::linear::matmul(x, &sym(0))
            })
            .otherwise(poem::Value::clone);
        let x = ops::linear::matmul(&x, &sym(1));
        let x = ops::gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &x, None);
    }
}

/// [`Under`], its net read by the lanes that turn it `on` or to `more`, and a
/// second weight of it by the latter alone.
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
        let x = ops::gather::embed(&inputs.tokens(), &sym(3), VOCAB as u32);
        let x = poem::switch(&x)
            .case(is("on"), |x| ops::linear::matmul(x, &sym(0)))
            .case(is("more"), |x| {
                ops::linear::matmul(&ops::linear::matmul(x, &sym(0)), &sym(8))
            })
            .otherwise(poem::Value::clone);
        let x = ops::linear::matmul(&x, &sym(1));
        let x = ops::gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &x, None);
    }
}

/// Three weights of many pages each, one after another in the file.
struct Wide;

impl ForwardHybrid for Wide {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let mut x = ops::gather::embed(&inputs.tokens(), &sym(7), VOCAB as u32);
        for at in 4..7 {
            x = ops::linear::matmul(&x, &sym(at));
        }
        let x = ops::gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &x, None);
    }
}

/// A convolution, whose stored order is not its release's.
struct Taps;

impl ForwardHybrid for Taps {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let channels = CHANNELS as u32;
        let voxels = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, channels, None);
        let w = sym(2).conv_taps_major(channels, TAPS as u32);
        let shape = ConvShape::conv3d([1, 3, 3], [1, 1, 1], [0, 1, 1]);
        let (y, to) = conv::conv3d(&voxels, &grid, &w, None, shape, None);
        poem::output("pixels", &y, Some(&to));
    }
}

/// A LoRA's factors of one weight, as its artifact holds them.
struct Factors {
    weight: usize,
    rank: usize,
    a: Vec<f32>,
    b: Vec<f32>,
}

fn factors(weight: usize, rank: usize, seed: u64) -> Factors {
    let (_, rows, columns) = WEIGHTS[weight];
    Factors {
        weight,
        rank,
        a: vals(rank * columns, seed),
        b: vals(rows * rank, seed + 1),
    }
}

/// `proj` is stated as two weights joined, as an artifact stores a query and
/// value one product reads.
const JOINED: (&str, [&str; 2]) = ("proj", ["q", "v"]);

fn write(path: &Path, planes: &[(String, [usize; 2], Vec<f32>)]) {
    let mut planes: Vec<_> = planes.iter().collect();
    planes.sort_by_key(|(name, ..)| name);
    let mut writer = (ztensor::Writer::options()
        .canonical(false)
        .blocks(checkpoint::BLOCK_BYTES))
    .create(path)
    .expect("the container opens");
    for (name, shape, values) in planes {
        let shape: Vec<u64> = shape.iter().map(|&side| side as u64).collect();
        let join = (name == JOINED.0).then(|| poem::Join {
            name: name.clone(),
            legs: JOINED.1.map(str::to_string).to_vec(),
            axis: 0,
        });
        let bytes = bf16_bytes(values);
        let stated = join.map(|join| (JOINED_KEY, poem::import::stating_join(&join)));
        writer
            .object(name, |o| {
                o.shape(shape)
                    .term(ztensor::Term::parse("bf16").expect("a type"))
                    .planes([bytes.as_slice()])
                    .attributes(ztensor::format::cbor::map(stated))
            })
            .expect("the plane");
    }
    writer.finish().expect("the container closes");
}

fn write_lora(path: &Path, parts: &[Factors]) {
    let mut planes = Vec::new();
    for part in parts {
        let (name, rows, columns) = WEIGHTS[part.weight];
        planes.push((
            format!("{name}.lora_a"),
            [part.rank, columns],
            part.a.clone(),
        ));
        planes.push((format!("{name}.lora_b"), [rows, part.rank], part.b.clone()));
    }
    write(path, &planes);
}

/// Weights `of` with `loras` added at their strengths, summed as the
/// kernel sums: in f32, the factors first, rank by rank.
fn sums(of: &[usize], loras: &[(&[Factors], f32)]) -> Vec<(String, [usize; 2], Vec<f32>)> {
    (of.iter())
        .map(|&at| {
            let (name, rows, columns) = WEIGHTS[at];
            let mut own = vals(rows * columns, at as u64);
            for r in 0..rows {
                for c in 0..columns {
                    let mut sum = 0.0f32;
                    for (parts, strength) in loras {
                        for part in parts.iter().filter(|part| part.weight == at) {
                            for i in 0..part.rank {
                                let up = part.b[r * part.rank + i] * strength;
                                sum += up * part.a[i * columns + c];
                            }
                        }
                    }
                    own[r * columns + c] += sum;
                }
            }
            (name.to_string(), [rows, columns], own)
        })
        .collect()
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
                max_adapters: 0,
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

/// The bytes weights `of` hold.
fn held(engine: &mut backend_metal::Metal, of: &[usize]) -> Vec<Vec<u8>> {
    let shell = engine.shell_mut().expect("loaded");
    (of.iter())
        .map(|&at| {
            let (name, ..) = WEIGHTS[at];
            let held = shell.weight_bytes(name).expect("it reads");
            held.unwrap_or_else(|| panic!("{name} is one plane"))
        })
        .collect()
}

/// The linear weights' bytes, and the rows three lanes read
/// out.
fn answers(engine: &mut backend_metal::Metal, trace: &Trace) -> (Vec<Vec<u8>>, Vec<Vec<f32>>) {
    let weights = held(engine, &[0, 1]);
    let request = Request::new(1, false);
    let rows = rows(engine, trace, &request).expect("the lanes fire");
    (weights, rows)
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

fn merge(dir: &Path, loras: &[(&str, f32)]) -> Merge {
    Merge {
        loras: (loras.iter())
            .map(|&(name, strength)| Lora {
                artifact: dir.join(format!("{name}.zt")),
                strength,
            })
            .collect(),
        fills: Vec::new(),
    }
}

#[test]
fn a_lora_merged_answers_the_weights_written_so() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-lora-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let at = |name: &str| dir.join(format!("{name}.zt"));
    let trace = poem::trace_hybrid("lora-rows", &Rows, Platform::Metal);

    let one = [factors(0, 3, 100), factors(1, 8, 200)];
    let two = [factors(1, 5, 400)];
    write_lora(&at("one"), &one);
    write_lora(&at("two"), &two);
    let written = |name: &str, loras: &[(&[Factors], f32)]| {
        write(&at(name), &sums(&[0, 1, 3], loras));
        answers(&mut load(at(name), &trace), &trace)
    };
    let own = written("own", &[]);
    let with_one = written("with-one", &[(&one, 0.75)]);
    let with_both = written("with-both", &[(&one, 0.75), (&two, -1.5)]);
    assert_ne!(own, with_one);
    assert_ne!(with_one, with_both);

    let mut engine = load(at("own"), &trace);
    assert_eq!(answers(&mut engine, &trace), own);
    let hold = |engine: &mut backend_metal::Metal, loras: &[(&str, f32)]| {
        let weights = engine.weights().expect("a loaded engine's weights");
        weights.merge(&merge(&dir, loras))
    };

    let merged = hold(&mut engine, &[("one", 0.75)]).expect("one LoRA merges");
    assert_eq!((merged.weights, merged.computed), (2, true));
    assert_eq!(answers(&mut engine, &trace), with_one);
    let again = hold(&mut engine, &[("one", 0.75), ("two", 0.0)]).expect("nothing to do");
    assert!(!again.computed, "the weights held these already");

    // From one set to another, computed from the checkpoint's own weights.
    hold(&mut engine, &[("one", 0.75), ("two", -1.5)]).expect("two LoRAs merge");
    assert_eq!(answers(&mut engine, &trace), with_both);
    let merged = hold(&mut engine, &[("two", 1.0)]).expect("another set merges");
    assert_eq!(
        merged.weights, 1,
        "the weights only the first touched are let go"
    );
    hold(&mut engine, &[("one", 0.75)]).expect("one LoRA merges again");
    assert_eq!(answers(&mut engine, &trace), with_one);

    // One of a weight's two joined ones: its rows alone, written as a LoRA
    // whose other rows add nothing.
    let v = Factors {
        weight: 1,
        rank: 3,
        a: vals(3 * WIDTH, 600),
        b: vals(OUT / 2 * 3, 601),
    };
    let planes = [
        ("v.lora_a".into(), [3, WIDTH], v.a.clone()),
        ("v.lora_b".into(), [OUT / 2, 3], v.b.clone()),
    ];
    write(&at("leg"), &planes);
    let v = [Factors {
        b: [vec![0.0; OUT / 2 * 3], v.b].concat(),
        ..v
    }];
    let with_leg = written("with-leg", &[(&one, 0.75), (&v, 1.0)]);
    hold(&mut engine, &[("one", 0.75), ("leg", 1.0)]).expect("a joined weight's LoRA merges");
    assert_eq!(answers(&mut engine, &trace), with_leg);
    hold(&mut engine, &[("one", 0.75)]).expect("one LoRA merges again");

    // What the model does not hold is refused, the weights as they were.
    let narrow = Factors {
        weight: 1,
        rank: 2,
        a: vals(2 * WIDTH, 1),
        b: vals((OUT - 1) * 2, 2),
    };
    write(
        &at("other-shape"),
        &[
            ("proj.lora_a".into(), [2, WIDTH], narrow.a),
            ("proj.lora_b".into(), [OUT - 1, 2], narrow.b),
        ],
    );
    write(
        &at("other-model"),
        &[
            ("blocks.0.q.lora_a".into(), [1, 4], vals(4, 1)),
            ("blocks.0.q.lora_b".into(), [4, 1], vals(4, 2)),
        ],
    );
    // (a token table's rows are streamed, not one plane)
    write_lora(&at("table"), &[factors(3, 2, 500)]);
    write(
        &at("half"),
        &[("proj.lora_a".into(), [2, WIDTH], vals(2 * WIDTH, 1))],
    );
    for (name, why) in [
        ("other-shape", "made for another model"),
        (
            "other-model",
            "`blocks.0.q`, which this model does not hold",
        ),
        ("table", "streams by its rows"),
        ("half", "one plane of `proj`'s two"),
        ("own", "no plane of a LoRA"),
        ("absent", "cannot be read"),
    ] {
        let refused = hold(&mut engine, &[("two", 1.0), (name, 1.0)]);
        let said = refused.expect_err(name).to_string();
        assert!(said.contains(why), "{name}: {said}");
    }
    let refused = hold(&mut engine, &[("one", f32::NAN)]).expect_err("no number");
    assert!(refused.to_string().contains("no finite strength"));
    assert_eq!(answers(&mut engine, &trace), with_one);

    // A reload this load refuses leaves them on too.
    let reload = engine::load::Reload {
        checkpoint: at("own"),
    };
    let weights = engine.weights().expect("a loaded engine's weights");
    weights
        .reload(&reload)
        .expect_err("its planes are the file's own pages");
    assert_eq!(answers(&mut engine, &trace), with_one);

    let merged = hold(&mut engine, &[]).expect("the LoRAs come off");
    assert_eq!((merged.weights, merged.bytes), (0, 0));
    assert_eq!(answers(&mut engine, &trace), own);

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `trace`, its weight `name` that of the slot `net.0`.
fn slotted(mut trace: Trace, name: &str) -> Trace {
    let param = (trace.params.iter_mut())
        .find(|param| param.name == name)
        .expect("it is read");
    param.name = format!("net.0.{name}");
    param.placement = poem_ir::ParamPlacement::Slot;
    trace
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
    let trace = poem::trace_hybrid("slot-rows", &Under, Platform::Metal);
    let on = Request::new(1, false).switched("net", "on");
    let off = Request::new(1, false);
    let mid = |seed| ("mid".to_string(), [WIDTH, WIDTH], vals(WIDTH * WIDTH, seed));
    let whole = |seed: u64| {
        let name = format!("whole-{seed}");
        let mut planes = sums(&[1, 3], &[]);
        planes.push(mid(seed));
        write(&at(&name), &planes);
        write(&at(&format!("net-{seed}")), &[mid(seed)]);
        rows(&mut load(at(&name), &trace), &trace, &on).expect("the lanes fire")
    };
    let (one, two) = (whole(700), whole(800));
    let plain = rows(&mut load(at("whole-700"), &trace), &trace, &off).expect("the lanes fire");
    assert_ne!(one, two);

    let trace = slotted(trace, "mid");
    write(&at("apart"), &sums(&[1, 3], &[]));
    let mut engine = load(at("apart"), &trace);
    let vacant = |engine: &mut backend_metal::Metal| {
        let refused = rows(engine, &trace, &on).expect_err("nothing is laid there");
        let said = refused.to_string();
        assert!(said.contains("nothing is laid in"), "{said}");
        // (one that does not read it is served)
        assert_eq!(rows(engine, &trace, &off).expect("the lanes fire"), plain);
    };
    let hold = |engine: &mut backend_metal::Metal, fills: &[(&str, &str)]| {
        let fills = (fills.iter())
            .map(|(slot, name)| Fill {
                slot: (*slot).to_string(),
                artifact: at(name),
            })
            .collect();
        let weights = engine.weights().expect("a loaded engine's weights");
        weights.merge(&Merge {
            loras: Vec::new(),
            fills,
        })
    };
    vacant(&mut engine);
    let laid = hold(&mut engine, &[("net.0", "net-700")]).expect("a file is laid");
    assert!(laid.computed);
    assert_eq!(rows(&mut engine, &trace, &on).expect("the lanes fire"), one);
    let again = hold(&mut engine, &[("net.0", "net-700")]).expect("nothing to do");
    assert!(!again.computed, "the slot held this already");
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
    let asks = |case| Request::new(1, false).switched("net", case);
    let square = |name: &str, seed| {
        let shape = [WIDTH, WIDTH];
        (name.to_string(), shape, vals(WIDTH * WIDTH, seed))
    };
    let mut planes = sums(&[1, 3], &[]);
    planes.extend([square("mid", 700), square("more", 900)]);
    write(&at("whole"), &planes);
    let mut whole = load(at("whole"), &trace);
    let [on, more] = ["on", "more"].map(|case| rows(&mut whole, &trace, &asks(case)).unwrap());
    assert_ne!(on, more);
    drop(whole);

    let mut trace = slotted(trace, "mid");
    let part = (trace.params.iter_mut()).find(|param| param.name == "more");
    let part = part.expect("it is read");
    part.name = "net.0.more".to_string();
    part.placement = poem_ir::ParamPlacement::SlotPart;
    write(&at("apart"), &sums(&[1, 3], &[]));
    write(&at("plain"), &[square("mid", 700)]);
    write(&at("both"), &[square("mid", 700), square("more", 900)]);
    write(&at("part"), &[square("more", 900)]);
    let mut engine = load(at("apart"), &trace);
    let lay = |engine: &mut backend_metal::Metal, name: &str| {
        let fills = vec![Fill {
            slot: "net.0".to_string(),
            artifact: at(name),
        }];
        let weights = engine.weights().expect("a loaded engine's weights");
        weights.merge(&Merge {
            loras: Vec::new(),
            fills,
        })
    };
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

/// The file's pages of the weights that differ are let go of, and read back:
/// the model takes with LoRAs about what it takes without.
#[test]
fn a_weight_a_lora_changes_is_held_once() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-lora-once-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let at = |name: &str| dir.join(format!("{name}.zt"));
    let trace = poem::trace_hybrid("lora-wide", &Wide, Platform::Metal);
    let wide = [4, 5, 6];
    let middle = [factors(5, 2, 700)];
    let ends = [factors(4, 3, 710), factors(6, 1, 720)];
    write_lora(&at("middle"), &middle);
    write_lora(&at("ends"), &ends);
    write(&at("own"), &sums(&[4, 5, 6, 7], &[]));
    let want = |loras: &[(&[Factors], f32)]| -> Vec<Vec<u8>> {
        (sums(&wide, loras).iter())
            .map(|(_, _, values)| bf16_bytes(values))
            .collect()
    };

    let mut engine = load(at("own"), &trace);
    let mapped = |engine: &mut backend_metal::Metal| {
        let shell = engine.shell_mut().expect("loaded");
        shell.mapped_weight_bytes()
    };
    let whole = mapped(&mut engine);
    // Two pages of each weight it shares with what lies beside it.
    let (each, slack) = ((WIDE * WIDE * 2) as u64, 6 * 16384);
    for (loras, sums, gone) in [
        (&[("middle", 0.5)][..], &[(&middle[..], 0.5)][..], 1),
        (&[("ends", 1.0)], &[(&ends[..], 1.0)], 2),
        (
            &[("ends", 1.0), ("middle", -2.0)],
            &[(&ends[..], 1.0), (&middle[..], -2.0)],
            3,
        ),
        (&[("middle", 1.0)], &[(&middle[..], 1.0)], 1),
        (&[], &[], 0),
        (&[("ends", 0.25)], &[(&ends[..], 0.25)], 2),
    ] {
        let weights = engine.weights().expect("a loaded engine's weights");
        let merged = weights.merge(&merge(&dir, loras)).expect("it merges");
        assert_eq!(merged.bytes, gone * each);
        assert!(held(&mut engine, &wide) == want(sums), "{loras:?}");
        let now = mapped(&mut engine);
        assert!(
            now.abs_diff(whole - gone * each) <= slack,
            "{loras:?}: {now} of {whole} bytes held through windows"
        );
    }

    // A merge the device fails leaves the checkpoint's own.
    {
        backend_metal::device::fail_next_frame();
        let weights = engine.weights().expect("a loaded engine's weights");
        weights
            .merge(&merge(&dir, &[("middle", 1.0)]))
            .expect_err("the device failed it");
        assert!(held(&mut engine, &wide) == want(&[]));
        assert_eq!(mapped(&mut engine), whole);
        let weights = engine.weights().expect("a loaded engine's weights");
        let again = weights.merge(&merge(&dir, &[("ends", 0.25)]));
        again.expect("and the next merges");
        assert!(held(&mut engine, &wide) == want(&[(&ends, 0.25)]));
    }

    // A LoRA whose bytes are not those written is refused, not merged.
    let mut bytes = std::fs::read(at("middle")).expect("the LoRA's file");
    let plane = bf16_bytes(&middle[0].a);
    let at_plane = (bytes.windows(plane.len()))
        .position(|held| held == plane)
        .expect("the LoRA's own numbers");
    bytes[at_plane] ^= 1;
    std::fs::write(at("damaged"), bytes).expect("a damaged copy");
    let refused = (engine.weights().expect("a loaded engine's weights"))
        .merge(&merge(&dir, &[("damaged", 1.0)]))
        .expect_err("a damaged file");
    assert!(refused.to_string().contains("damaged"), "{refused}");
    assert!(held(&mut engine, &wide) == want(&[(&ends, 0.25)]));

    // A file written over since the load no longer holds the model to read
    // back: refused, whatever is asked, and the weights are as they were.
    let file = std::fs::File::options().write(true).open(at("own"));
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    (file.expect("the artifact opens").set_modified(later)).expect("its time is set");
    for loras in [&[][..], &[("middle", 1.0)]] {
        let weights = engine.weights().expect("a loaded engine's weights");
        let refused = weights
            .merge(&merge(&dir, loras))
            .expect_err("another file");
        assert!(refused.to_string().contains("written over"), "{refused}");
        assert!(held(&mut engine, &wide) == want(&[(&ends, 0.25)]));
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_lora_merged_into_a_convolution_lies_as_its_taps_do() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-lora-taps-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let at = |name: &str| dir.join(format!("{name}.zt"));
    let trace = poem::trace_hybrid("lora-taps", &Taps, Platform::Metal);
    let lora = [factors(2, 4, 300)];
    write_lora(&at("lora"), &lora);
    write(&at("own"), &sums(&[2], &[]));
    write(&at("written"), &sums(&[2], &[(&lora, 0.5)]));

    let written = held(&mut load(at("written"), &trace), &[2]);
    let mut engine = load(at("own"), &trace);
    let own = held(&mut engine, &[2]);
    assert_ne!(own, written);
    for (loras, want) in [(&[("lora", 0.5)][..], &written), (&[], &own)] {
        let weights = engine.weights().expect("a loaded engine's weights");
        weights.merge(&merge(&dir, loras)).expect("it merges");
        assert_eq!(&held(&mut engine, &[2]), want);
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The parts of the weight held as codes, joined: a query's rows, a key's and
/// a value's, as an artifact stores them that one product reads.
const LEGS: [(&str, usize); 3] = [("q", 96), ("k", 32), ("v", 32)];
/// (three groups of 64 to a row)
const CODED: usize = 192;

/// A product of a weight held as `dtype` codes, split into three.
struct Coded(Dtype);

impl ForwardHybrid for Coded {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let table = Weight::sym("table", [VOCAB as u64, CODED as u64], Dtype::Bf16);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB as u32);
        let rows: usize = LEGS.iter().map(|(_, rows)| rows).sum();
        let w = Weight::sym("qkv", [rows as u64, CODED as u64], self.0);
        let y = ops::linear::matmul(&x, &w);
        let (q, k, v) = ops::gather::split_qkv(&y, LEGS[0].1 as u32, LEGS[1].1 as u32);
        let y = ops::gather::concat_cols(&[&v, &k, &q]);
        let y = ops::gather::gather_rows(&y, &inputs.readout_rows());
        poem::output("logits", &y, None);
    }
}

/// `values` as codes of `bits`: the codes, their scales and their zero points.
fn coded(values: &[f32], bits: u32) -> [Vec<u8>; 3] {
    let [mut codes, mut scales, mut biases] = [const { Vec::new() }; 3];
    for group in values.as_chunks::<64>().0 {
        let mut run = vec![0u8; 8 * bits as usize];
        let (scale, bias) = checkpoint::codec::mlx::encode_mlx_affine_group(group, bits, &mut run);
        codes.extend(run);
        scales.extend(bf16_bytes(&[scale]));
        biases.extend(bf16_bytes(&[bias]));
    }
    [codes, scales, biases]
}

fn write_coded(path: &Path, values: &[f32], bits: u32) {
    let mut writer = (ztensor::Writer::options()
        .canonical(false)
        .blocks(checkpoint::BLOCK_BYTES))
    .create(path)
    .expect("the container opens");
    let join = poem::Join {
        name: "qkv".into(),
        legs: LEGS.map(|(leg, _)| leg.to_string()).to_vec(),
        axis: 0,
    };
    let planes = coded(values, bits);
    let term = ztensor::Term::parse(&format!("g64_u{bits}_bf16_b_bf16")).expect("a type");
    writer
        .object("qkv", |o| {
            let stated = (JOINED_KEY, poem::import::stating_join(&join));
            o.shape(vec![(values.len() / CODED) as u64, CODED as u64])
                .term(term)
                .planes(planes.each_ref().map(Vec::as_slice))
                .attributes(ztensor::format::cbor::map([stated]))
        })
        .expect("the codes");
    let table = bf16_bytes(&vals(VOCAB * CODED, 9));
    (writer.add(
        "table",
        vec![VOCAB as u64, CODED as u64],
        ztensor::Leaf::BF16,
        &table,
    ))
    .expect("the table");
    writer.finish().expect("the container closes");
}

/// A weight held as 8-bit codes takes a LoRA in codes of its own size: on
/// average the whole of what is added, though that is under half a step; a
/// joined weight's part on its own rows, the others' bytes as they were. Off,
/// the codes are the file's again, and on again they are the same. Codes of 4
/// bits are refused.
#[test]
fn a_lora_merges_into_eight_bit_codes() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-lora-codes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let at = |name: &str| dir.join(format!("{name}.zt"));
    let rows: usize = LEGS.iter().map(|(_, rows)| rows).sum();
    let own = vals(rows * CODED, 3);
    write_coded(&at("own"), &own, 8);
    // (of values within 2 of 0, coded in steps of a 64th)
    let step = 4.0 / 255.0;

    // Each part's, by the part's own name: rank 2, a change of 0.2 of a step.
    let part = |leg: usize, seed: u64| {
        let (name, rows) = LEGS[leg];
        let first: usize = LEGS[..leg].iter().map(|(_, rows)| rows).sum();
        let a: Vec<f32> = vals(2 * CODED, seed);
        // (an eighth of a step, and a number bf16 holds)
        let b: Vec<f32> = (vals(rows * 2, seed + 1).iter())
            .map(|v| v / 512.0)
            .collect();
        let planes = [
            (format!("{name}.lora_a"), [2, CODED], a.clone()),
            (format!("{name}.lora_b"), [rows, 2], b.clone()),
        ];
        let mut added = vec![0.0f32; own.len()];
        for r in 0..rows {
            for c in 0..CODED {
                let sum = (0..2).map(|i| b[r * 2 + i] * a[i * CODED + c]).sum();
                added[(first + r) * CODED + c] = sum;
            }
        }
        (planes, added)
    };
    let (q, to_q) = part(0, 800);
    let (v, to_v) = part(2, 820);
    write(&at("q"), &q);
    write(&at("v"), &v);

    let trace = poem::trace_hybrid("lora-codes", &Coded(Dtype::U8g64), Platform::Metal);
    let mut engine = load(at("own"), &trace);
    let bytes = |engine: &mut backend_metal::Metal| {
        let shell = engine.shell_mut().expect("loaded");
        (shell.weight_bytes("qkv").expect("it reads")).expect("its planes")
    };
    let elements = own.len();
    let values = |bytes: &[u8]| -> Vec<f32> {
        let factor = |at: usize| {
            let at = elements + at * 2;
            f32::from_bits(u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])) << 16)
        };
        (0..elements)
            .map(|i| f32::from(bytes[i]) * factor(i / 64) + factor(elements / 64 + i / 64))
            .collect()
    };
    let logits = |engine: &mut backend_metal::Metal| {
        let shell = engine.shell_mut().expect("loaded");
        let lane = Seated {
            replay_stated: None,
            kv_less: true,
            refs: true,
            ..Seated::of(backend_metal::Lane {
                slot: 0,
                word: trace.facts.word(&Request::new(1, false)),
                tokens: &[5],
            })
        };
        shell.fire_seated(&[lane]).expect("it fires").remove(0)
    };
    let whole = bytes(&mut engine);
    assert_eq!(whole, coded(&own, 8).concat(), "the file's own codes");
    let (base, plain) = (values(&whole), logits(&mut engine));

    let mut seen: Vec<Vec<u8>> = Vec::new();
    for (loras, strengths) in [
        (&[("q", 1.0)][..], [1.0, 0.0]),
        (&[("v", -1.0)], [0.0, -1.0]),
        (&[("q", 1.0), ("v", 0.5)], [1.0, 0.5]),
        (&[], [0.0, 0.0]),
        (&[("q", 1.0)], [1.0, 0.0]),
    ] {
        let weights = engine.weights().expect("a loaded engine's weights");
        let merged = weights.merge(&merge(&dir, loras)).expect("it merges");
        let held = bytes(&mut engine);
        if loras.is_empty() {
            assert_eq!(held, whole);
            assert_eq!(logits(&mut engine), plain);
            continue;
        }
        assert_eq!((merged.weights, merged.bytes), (1, whole.len() as u64));
        let now = values(&held);
        let mut first = 0;
        for ((leg, rows), strength) in LEGS.iter().zip([strengths[0], 0.0, strengths[1]]) {
            let run = first * CODED..(first + rows) * CODED;
            first += rows;
            if strength == 0.0 {
                assert_eq!(held[run.clone()], whole[run.clone()], "{leg}: its codes");
                assert_eq!(now[run.clone()], base[run], "{leg}: its values");
                continue;
            }
            let added = if *leg == "q" { &to_q } else { &to_v };
            let (mut kept, mut of) = (0.0f64, 0.0f64);
            for i in run {
                let sum = added[i] * strength;
                let took = now[i] - base[i];
                // (up or down a step, and a group's outermost cut where its
                // bf16 scale and zero point end short of them)
                assert!((took - sum).abs() <= 1.6 * step, "{leg}: {took} for {sum}");
                kept += f64::from(took) * f64::from(sum);
                of += f64::from(sum) * f64::from(sum);
            }
            // (rounded to the nearest, next to nothing of it is)
            let part = kept / of;
            assert!((0.9..1.1).contains(&part), "{leg}: {part} of it is kept");
        }
        assert_ne!(logits(&mut engine), plain);
        seen.push(held);
    }
    assert_eq!(seen[0], seen[3], "one set is one model");
    drop(engine);

    write_coded(&at("four"), &own, 4);
    let trace = poem::trace_hybrid("lora-codes-4", &Coded(Dtype::U4g64), Platform::Metal);
    let mut engine = load(at("four"), &trace);
    let weights = engine.weights().expect("a loaded engine's weights");
    let refused = weights.merge(&merge(&dir, &[("q", 1.0)]));
    let said = refused.expect_err("4 bits").to_string();
    assert!(said.contains("8-bit codes"), "{said}");
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

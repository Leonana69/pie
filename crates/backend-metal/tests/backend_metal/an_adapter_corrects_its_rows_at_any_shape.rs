use std::collections::HashMap;

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::encode::{ArgValue, Encode};
use backend_metal::plugins::{launch_pass_to_metal_fire, metal_dev_snapshot};
use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
use poem_ir::{Dtype, KernelImpl, LaunchArg, PassOp};

use crate::common::noise;

const ADAPTERS: usize = 2;

/// A small value a bf16 holds as it is.
fn small(at: u64) -> f32 {
    let v = (f32::from(noise(at)) - 127.5) / 256.0;
    f32::from_bits(v.to_bits() & 0xffff_0000)
}

fn bytes(of: &[f32]) -> Vec<u8> {
    (of.iter())
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// `y + B (A x)` of each row by the adapter it is routed to, on both kernels
/// a device may run: over whole blocks of one adapter's rows, a block two
/// adapters and none share, a last block part full, ranks and widths that
/// leave a tail, more ranks than are corrected by at once, and an adapter of
/// a lower rank than the other.
#[test]
fn an_adapter_corrects_its_rows_at_any_shape() {
    let Some(_device) = crate::device_alone() else {
        return;
    };
    let device = Context::bind().expect("the device binds");
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    for tensor_ops in [false, true] {
        if tensor_ops && device.family() < 10 {
            continue;
        }
        let dev = DevSnapshot {
            tensor_ops,
            ..metal_dev_snapshot()
        };
        // (input width, output width, rank, rows, the kernel's own file)
        for (k, n, rank, m, tiled) in [
            (64, 32, 4, 1, true),
            (320, 640, 32, 200, true),
            (640, 320, 50, 130, true),
            (1280, 64, 128, 75, true),
            (128, 96, 200, 50, true),
            (64, 32, 1000, 21, true),
            (100, 52, 12, 70, false),
        ] {
            let call = CallSnapshot {
                symbol: "fused.lora_shrink_expand".into(),
                bucket_rows: m,
                rows: [("x", m), ("bank_a", rank), ("bank_b", n), ("routes", m)]
                    .map(|(slot, rows)| (slot.to_owned(), rows))
                    .into_iter()
                    .chain(["y", "y_out"].map(|slot| (slot.to_owned(), m)))
                    .collect(),
                cols: [("x", k), ("bank_a", k), ("bank_b", rank), ("routes", 1)]
                    .into_iter()
                    .chain([("y", n), ("y_out", n)])
                    .map(|(slot, cols)| (slot.to_owned(), cols))
                    .collect(),
                dtypes: ["x", "bank_a", "bank_b", "y", "y_out"]
                    .map(|slot| (slot.to_owned(), Dtype::Bf16))
                    .into_iter()
                    .chain([("routes".to_owned(), Dtype::I32)])
                    .collect(),
                ..CallSnapshot::default()
            };
            let spec = (poem_compiler::kernels::builtin_specs("metal").iter())
                .find(|spec| spec.symbol == call.symbol)
                .expect("the correction's kernel");
            let KernelImpl::PoemConfigure(configure) = &spec.impl_ else {
                panic!("a configured kernel");
            };
            let plan = eval_configure_variants(configure, &call, &dev)
                .expect("it configures")
                .expect("a launch");
            let [PassOp::Launch(pass)] = &plan.passes[..] else {
                panic!("one launch");
            };
            assert_eq!(pass.source.contains("mpp"), tensor_ops && tiled);

            let (k, n, rank, m) = (k as usize, n as usize, rank as usize, m as usize);
            let of = |salt: u64, count: usize| -> Vec<f32> {
                (0..count as u64)
                    .map(|at| small(at ^ (salt << 40)))
                    .collect()
            };
            let (x, y) = (of(1, m * k), of(2, m * n));
            // (the first adapter of a lower rank than its banks have places for)
            let ranks: [_; ADAPTERS] = [rank.div_ceil(3), rank];
            let down: [_; ADAPTERS] = [0, 1].map(|id| of(3 + id as u64, ranks[id] * k));
            let up: [_; ADAPTERS] = [0, 1].map(|id| of(5 + id as u64, n * ranks[id]));
            // One adapter's to row 64, then each of a block's rows its own.
            let routes: Vec<i32> = (0..m as i32)
                .map(|row| if row < 64 { 1 } else { row % 3 - 1 })
                .collect();

            let upload = |bytes: &[u8]| {
                let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a buffer");
                buffer.write(0, bytes).expect("upload");
                buffer
            };
            // (a bank's planes behind the table of where they lie)
            let bank = |planes: &[Vec<f32>; ADAPTERS], held: [[usize; 2]; ADAPTERS]| {
                let each = planes[1].len() * 2;
                let mut buffer =
                    Buffer::zeroed(&device, (256 + ADAPTERS * each) as u64).expect("a bank");
                for (id, plane) in planes.iter().enumerate() {
                    let at = (256 + id * each) as u64;
                    buffer.write(at, &bytes(plane)).expect("a plane");
                    let lies = buffer.address_at(at).expect("an address");
                    buffer
                        .write(16 * id as u64, &lies.to_le_bytes())
                        .expect("its address");
                    let held = held[id].map(|n| (n as u32).to_le_bytes()).concat();
                    (buffer.write(16 * id as u64 + 8, &held)).expect("its extents");
                }
                buffer
            };
            let out = (m * n * 2) as u64;
            let held = [
                ("x", upload(&bytes(&x))),
                ("bank_a", bank(&down, ranks.map(|rank| [rank, k]))),
                ("bank_b", bank(&up, ranks.map(|rank| [n, rank]))),
                (
                    "routes",
                    upload(
                        &routes
                            .iter()
                            .flat_map(|r| r.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    ),
                ),
                ("y", upload(&bytes(&y))),
                ("y_out", upload(&vec![0xa5; out as usize + 256])),
            ];
            let bound: HashMap<&str, u32> = (held.iter())
                .map(|(slot, b)| (*slot, handles.bind(b, 0, b.bytes()).expect("bind")))
                .collect();
            let args: Vec<ArgValue> = (pass.args.iter())
                .map(|arg| match arg {
                    LaunchArg::InPtr { slot, .. } => ArgValue::Buffer(bound[slot.as_str()]),
                    LaunchArg::OutPtr { slot, .. } => ArgValue::BufferMut(bound[slot.as_str()]),
                    LaunchArg::ConstI32(v) => ArgValue::I32(*v),
                    LaunchArg::ConstF32(v) => ArgValue::F32(*v),
                    other => panic!("an argument of no plane: {other:?}"),
                })
                .collect();
            let mut fire = launch_pass_to_metal_fire(pass);
            fire.file = match tensor_ops && tiled {
                true => "linear/lora_mpp.metal",
                false => "linear/lora.metal",
            };
            let frame = device.frame().expect("frame");
            (Sink::new(&device, &frame, &pipelines, &handles).fire(fire, &args)).expect("it fires");
            frame.commit().expect("commit");

            let got = handles.read(bound["y_out"], out + 256).expect("read");
            assert!(
                got[out as usize..].iter().all(|&b| b == 0xa5),
                "past the rows"
            );
            for row in 0..m {
                let corrected = usize::try_from(routes[row]).ok().map(|id| {
                    (0..ranks[id])
                        .map(|r| {
                            let at = |c| f64::from(x[row * k + c]) * f64::from(down[id][r * k + c]);
                            ((0..k).map(at).sum::<f64>(), id)
                        })
                        .collect::<Vec<_>>()
                });
                for col in 0..n {
                    let terms = (corrected.iter().flatten().enumerate())
                        .map(|(r, &(waist, id))| waist * f64::from(up[id][col * ranks[id] + r]));
                    let (sum, scale) = terms.fold((0.0, 0.0), |(s, a), t| (s + t, a + t.abs()));
                    let want = f64::from(y[row * n + col]) + sum;
                    let at = 2 * (row * n + col);
                    let have = f64::from(f32::from_bits(
                        u32::from(u16::from_le_bytes([got[at], got[at + 1]])) << 16,
                    ));
                    assert!(
                        (have - want).abs() <= 0.008 * want.abs() + 1e-3 * scale + 1e-6,
                        "{} K={k} N={n} R={rank} M={m} row={row} col={col}: {have} vs {want}",
                        pass.source
                    );
                }
            }
        }
    }
}

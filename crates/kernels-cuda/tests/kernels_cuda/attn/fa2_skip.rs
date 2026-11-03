//! Hidden 64-token tiles must be skipped; wholly hidden split-KV chunks must
//! contribute neutral partials. Exercise
//! unaligned ranges, per-row masks, out-of-order pages and a decode-shaped fire.
use crate::common::attn_ref::{attend, col, near, pool, ten, wide};
use crate::common::{Gpu, Lcg};
use dtype::Dtype::{Bf16, I32, U8};
use kernels_cuda::attn::{
    self,
    plan::{self, Device, Live, Shape, Toggles, Workspace},
};
use kernels_cuda::tensor::{KvPool, RaggedTensor};
use kernels_cuda::tuning::Tuning;
#[test]
fn masked_split_chunks_match_selected_keys_before_qk() {
    for (rows, len) in [(1usize, 2048usize), (33, 4096), (65, 8192)] {
        check(rows, len);
    }
}
fn check(rows: usize, len: usize) {
    let (qh, kh, d, page) = (24usize, 4usize, 256usize, 16usize);
    let scale = (d as f32).sqrt().recip();
    let mut gpu = Gpu::open();
    let mut rng = Lcg::seeded(0x5e1ec7);
    let (qr, q) = rng.row(rows * qh * d);
    let (kr, k) = rng.row(len * kh * d);
    let (mut vr, v) = rng.row(len * kh * d);
    // Poison wholly excluded interior values. A dense PV product touches these
    // NaNs even at zero attention weight; a skipped tile never reads them.
    // 960..1024 is a single hidden tile near a partially visible interval.
    for c in (len / 2..3 * len / 4).chain(960..1024) {
        vr[c * kh * d..(c + 1) * kh * d].fill(0x7fc0);
    }
    let keep = |r: usize, c: usize| {
        c < 73 || (701..913).contains(&c) && r % 2 == 0 || c >= len - rows && c <= len - rows + r
    };
    let pages: Vec<i32> = (0..len / page).rev().map(|x| x as i32).collect();
    let physical = |raw: &[u16]| {
        let mut out = vec![0u16; raw.len()];
        for c in 0..len {
            let dst = (pages[c / page] as usize * page + c % page) * kh * d;
            out[dst..dst + kh * d].copy_from_slice(&raw[c * kh * d..(c + 1) * kh * d]);
        }
        out
    };
    let ids = col(&mut gpu, &pages, I32);
    let ip = col(&mut gpu, &[0i32, pages.len() as i32], I32);
    let last = col(&mut gpu, &[page as i32], I32);
    let keys = ten(gpu.up(&physical(&kr)), len, kh * d, Bf16);
    let values = ten(gpu.up(&physical(&vr)), len, kh * d, Bf16);
    let kv = KvPool {
        values,
        last_page_lens: last,
        head_stride: d as i64,
        ..pool(keys, ids, ip, page)
    };
    let mut bits = vec![0u8; (rows * len).div_ceil(8)];
    for r in 0..rows {
        for c in 0..len {
            if keep(r, c) {
                let b = r * len + c;
                bits[b / 8] |= 1 << (b % 8);
            }
        }
    }
    let mask = col(&mut gpu, &bits, U8);
    let mip = col(&mut gpu, &[0i32, bits.len() as i32], I32);
    let qi = col(&mut gpu, &[0i32, rows as i32], I32);
    let query = RaggedTensor {
        data: ten(gpu.up(&qr), rows, qh * d, Bf16),
        indptr: qi,
    };
    let at = gpu.zeros(rows * qh * d * 2);
    let mut out = ten(at, rows, qh * d, Bf16);
    let work = Workspace {
        int_ptr: gpu.zeros(64 << 20),
        int_bytes: 64 << 20,
        float_ptr: gpu.zeros(64 << 20),
        float_bytes: 64 << 20,
    };
    let ctx = gpu.ctx().with_tuning(Tuning::DEFAULT);
    let device = Device::probe(&ctx).unwrap();
    let shape = Shape {
        num_requests: 1,
        lane_offset: 0,
        num_q_heads: qh as u32,
        num_kv_heads: kh as u32,
        head_dim: d as u32,
        page_size: page as u32,
        hnd_layout: false,
    };
    let live = Live {
        requests: 1,
        lane_offset: 0,
        row_offset: 0,
        rows: rows as u32,
    };
    let plan = plan::plan_prefill(
        &[0, rows as i32],
        &[0, pages.len() as i32],
        &[len as i32],
        rows as u32,
        shape,
        live,
        None,
        true,
        false,
        Some(mip),
        &device,
        Toggles::of(Tuning::DEFAULT),
        work,
    )
    .unwrap();
    assert!(plan.info.split_kv, "test must exercise split-KV partials");
    plan.stage(&ctx).unwrap();
    attn::masked(
        &ctx, query, &plan, mask, &kv, None, d as u32, scale, &mut out,
    )
    .unwrap();
    gpu.sync();
    let got = wide(&gpu.down::<u16>(at, rows * qh * d));
    assert!(
        got.iter().all(|x| x.is_finite()),
        "masked partials must be finite"
    );
    let (want, _) = attend([&q, &k, &v], [qh, kh, d, d], scale, None, |r, _| {
        (0..len).filter(|&c| keep(r, c)).collect()
    });
    near(
        &got,
        &want,
        0.015,
        1.0,
        &format!("masked split {rows} x {len}"),
    );
}

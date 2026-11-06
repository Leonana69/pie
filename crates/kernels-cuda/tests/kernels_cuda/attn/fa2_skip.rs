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

#[test]
fn compact_block_lookup_matches_selected_keys_and_skips_poison() {
    for (qh,d) in [(32usize,128usize),(24,256)] {
        for rows in [1usize,9,65] { check_compact(rows,2048,qh,d); }
    }
}
fn check_compact(rows: usize, len: usize, qh: usize, d: usize) {
    let (kh, page) = (4usize, 16usize);
    let scale = (d as f32).sqrt().recip();
    let mut gpu = Gpu::open();
    let mut rng = Lcg::seeded(0x5e1ec7);
    let (qr, q) = rng.row(rows * qh * d);
    let (kr, k) = rng.row(len * kh * d);
    let (mut vr, v) = rng.row(len * kh * d);
    // Poison wholly excluded interior values. A dense PV product touches these
    // NaNs even at zero attention weight; a skipped tile never reads them.
    // 960..1024 is a single hidden tile near a partially visible interval.
    for c in len / 2..3 * len / 4 {
        vr[c * kh * d..(c + 1) * kh * d].fill(0x7fc0);
    }
    let keep = |r: usize, c: usize| {
        c < 73 || (701..913).contains(&c) || c >= len - rows && c <= len - rows + r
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
    let row_bytes = len.div_ceil(8);
    let blocks = len.div_ceil(64);
    let table = (8+row_bytes).next_multiple_of(4);
    let mut bits = vec![0u8; table+(blocks+1)*4];
    bits[..4].copy_from_slice(&((len-rows) as u32).to_le_bytes());
    bits[4..8].copy_from_slice(&(blocks as u32).to_le_bytes());
    for c in 0..len { if c < 73 || (701..913).contains(&c) || c >= len-rows { bits[8+c/8] |= 1 << (c%8); } }
    let mut next = blocks as u32;
    for b in (0..=blocks).rev() {
        if b < blocks && bits[8+b*8..8+((b+1)*8).min(row_bytes)].iter().any(|&x| x != 0) {next = b as u32;}
        bits[table+b*4..table+b*4+4].copy_from_slice(&next.to_le_bytes());
    }
    let mask = col(&mut gpu, &bits, U8);
    let mip = col(&mut gpu, &[-1i32, bits.len() as i32], I32);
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

#[test]
fn compact_view_exact_pages_and_boundaries() {
    for len in [10001usize,10257] { for pattern in 0..4 { check_view(len,pattern); } }
}
fn check_view(len: usize, pattern: usize) {
    let rows=1usize;
    let alloc_len=len.div_ceil(16)*16;
    let (qh, kh, d, page) = (24usize, 4usize, 256usize, 16usize);
    let scale = (d as f32).sqrt().recip();
    let mut gpu = Gpu::open();
    let mut rng = Lcg::seeded(0x5e1ec7);
    let (qr, q) = rng.row(rows * qh * d);
    let (mut kr, k) = rng.row(alloc_len * kh * d);
    let (mut vr, v) = rng.row(alloc_len * kh * d);
    let keep = |_r: usize, c: usize| match pattern {
        0 => c<1000 || c==len-1,
        1 => c%131 < 17 || c==len-1,
        2 => true,
        _ => false,
    };
    // Poison only whole invisible pages; retained boundary pages remain finite.
    for page in 0..len.div_ceil(16) {
        if !(page*16..((page+1)*16).min(len)).any(|c| keep(0,c)) {
            vr[page*16*kh*d..(page+1)*16*kh*d].fill(0x7fc0);
        }
    }
    for c in len..alloc_len {
        kr[c*kh*d..(c+1)*kh*d].fill(0x7fc0);
        vr[c*kh*d..(c+1)*kh*d].fill(0x7fc0);
    }
    let pages: Vec<i32> = (0..len.div_ceil(page)).rev().map(|x| x as i32).collect();
    let physical = |raw: &[u16]| {
        let mut out = vec![0u16; raw.len()];
        for c in 0..alloc_len {
            let dst = (pages[c / page] as usize * page + c % page) * kh * d;
            out[dst..dst + kh * d].copy_from_slice(&raw[c * kh * d..(c + 1) * kh * d]);
        }
        out
    };
    let ids = col(&mut gpu, &pages, I32);
    let ip = col(&mut gpu, &[0i32, pages.len() as i32], I32);
    let last = col(&mut gpu, &[((len-1)%page+1) as i32], I32);
    let keys = ten(gpu.up(&physical(&kr)), alloc_len, kh * d, Bf16);
    let values = ten(gpu.up(&physical(&vr)), alloc_len, kh * d, Bf16);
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
    let mut plan = plan::plan_prefill(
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
    let view=attn::compact_view::build(&ctx,&plan,qi,ids,ip,last,mask,mip).unwrap().expect("view must be built");
    plan.compact_view=Some(view);
    gpu.sync();
    let metadata=gpu.down::<u32>(view.base,11);
    let expected=(0..len.div_ceil(page)).filter(|&p| (p*page..((p+1)*page).min(len)).any(|c|keep(0,c))).count();
    assert_eq!(metadata[1] as usize,expected,"visible page count");
    assert_eq!(metadata[9] as usize,expected.div_ceil((metadata[5]/16) as usize),"reduction excludes hidden pages");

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
    let (mut want, _) = attend([&q, &k, &v], [qh, kh, d, d], scale, None, |r, _| {
        (0..len).filter(|&c| keep(r, c)).collect()
    });
    if pattern==3 { want.fill(0.); }
    println!("VIEW_REFERENCE len={len} pattern={pattern} max_abs={}", got.iter().zip(&want).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max));
    near(
        &got,
        &want,
        0.003,
        1.0,
        &format!("masked split {rows} x {len}"),
    );
    // Replay must consume updated device mask contents, not a stale table
    // from graph capture. Keep all source allocation addresses unchanged.
    let graph = crate::common::captured(&ctx, || {
        let rebuilt = attn::compact_view::build(
            &ctx, &plan, qi, ids, ip, last, mask, mip,
        ).unwrap();
        assert_eq!(rebuilt, plan.compact_view);
        attn::masked(&ctx, query, &plan, mask, &kv, None, d as u32, scale, &mut out).unwrap();
    });
    crate::common::host::upload_to(mask.ptr, &vec![0u8; bits.len()]);
    crate::common::replay(&ctx, graph);
    gpu.sync();
    assert_eq!(gpu.down::<u32>(view.base, 11)[1], 0);
    assert!(wide(&gpu.down::<u16>(at, rows * qh * d)).iter().all(|x| *x == 0.));
    crate::common::host::upload_to(mask.ptr, &bits);
    crate::common::replay(&ctx, graph);
    gpu.sync();
    assert_eq!(gpu.down::<u32>(view.base, 11)[1] as usize, expected);
    assert_eq!(wide(&gpu.down::<u16>(at, rows * qh * d)), got);
    crate::common::forget(graph);
}


/// Diagnostic GPU-event benchmark, opt-in; excludes allocation, packing and planning.
#[test]
#[ignore]
#[allow(unsafe_code)]
fn compact_view_latency() {
    use crate::common::{captured, replay, forget};
    use kernels_cuda::cudarc::runtime::sys as rt;

    for (label, len) in [("all_visible_10k",10001usize),("mask90_10k",10001),("compact_1k",1001)] {
        let (qh, kh, d, page) = (24usize,4usize,256usize,16usize);
        let mut gpu=Gpu::open();
        let mut rng=Lcg::seeded(0x5e1ec7);
        let (qr, _)=rng.row(qh*d);
        let alloc_len=len.div_ceil(page)*page;
        let (kr, _)=rng.row(alloc_len*kh*d);
        let (vr, _)=rng.row(alloc_len*kh*d);
        let pages:Vec<i32>=(0..len.div_ceil(page)).map(|x|x as i32).collect();
        let ids=col(&mut gpu,&pages,I32);
        let ip=col(&mut gpu,&[0i32,pages.len() as i32],I32);
        let last=col(&mut gpu,&[((len-1)%page+1) as i32],I32);
        let mut pools=Vec::new();
        for _ in 0..16 {
            let keys=ten(gpu.up(&kr),alloc_len,kh*d,Bf16);
            let values=ten(gpu.up(&vr),alloc_len,kh*d,Bf16);
            pools.push(KvPool {values,last_page_lens:last,head_stride:d as i64,..pool(keys,ids,ip,page)});
        }
        let mut bits=vec![0u8;len.div_ceil(8)];
        for c in 0..len {
            let keep=match label {"mask90_10k"=>c<1000||c==len-1,_=>true};
            if keep {bits[c/8]|=1<<(c%8);}
        }
        let mask=col(&mut gpu,&bits,U8);
        let mip=col(&mut gpu,&[0i32,bits.len() as i32],I32);
        let qi=col(&mut gpu,&[0i32,1],I32);
        let query=RaggedTensor{data:ten(gpu.up(&qr),1,qh*d,Bf16),indptr:qi};
        let at=gpu.zeros(qh*d*2);let mut out=ten(at,1,qh*d,Bf16);
        let work=Workspace{int_ptr:gpu.zeros(64<<20),int_bytes:64<<20,float_ptr:gpu.zeros(64<<20),float_bytes:64<<20};
        let ctx=gpu.ctx().with_tuning(Tuning::DEFAULT);
        let device=Device::probe(&ctx).unwrap();
        let shape=Shape{num_requests:1,lane_offset:0,num_q_heads:qh as u32,num_kv_heads:kh as u32,head_dim:d as u32,page_size:page as u32,hnd_layout:false};
        let live=Live{requests:1,lane_offset:0,row_offset:0,rows:1};
        let mut plan=plan::plan_prefill(&[0,1],&[0,pages.len() as i32],&[len as i32],1,shape,live,None,true,true,Some(mip),&device,Toggles::of(Tuning::DEFAULT),work).unwrap();
        let offset=plan.info.kv_chunk_size_ptr_offset.unwrap() as usize;
        let chunk=i32::from_ne_bytes(plan.int_upload[offset..offset+4].try_into().unwrap());
        println!("MICRO_PLAN label={label} len={len} padded={} chunk={chunk} tile_q={} split={}",plan.info.padded_batch_size,plan.info.cta_tile_q,plan.info.split_kv);
        plan.stage(&ctx).unwrap();
        if attn::compact_view::enabled() {
            plan.compact_view=attn::compact_view::build(&ctx,&plan,qi,ids,ip,last,mask,mip).unwrap();
            assert!(plan.compact_view.is_some());
            gpu.sync();let meta=gpu.down::<u32>(plan.compact_view.unwrap().base,11);
            println!("VIEW pages={} chunks={} chunk_tokens={}",meta[1],meta[9],meta[5]);
        }
        let scale=(d as f32).sqrt().recip();
        for kv in &pools {attn::masked(&ctx,query,&plan,mask,kv,None,d as u32,scale,&mut out).unwrap();}
        gpu.sync();
        for rotating in [false,true] {
            let graph=captured(&ctx,||{
                for i in 0..64 {
                    if i%16==0 && attn::compact_view::enabled() {
                        let view=attn::compact_view::build(&ctx,&plan,qi,ids,ip,last,mask,mip).unwrap();
                        assert_eq!(view,plan.compact_view);
                    }
                    attn::masked(&ctx,query,&plan,mask,&pools[if rotating{i%16}else{0}],None,d as u32,scale,&mut out).unwrap();}
            });
            for _ in 0..5 {replay(&ctx,graph);}gpu.sync();
            unsafe {
                let (mut start,mut end)=(core::ptr::null_mut(),core::ptr::null_mut());
                assert_eq!(rt::cudaEventCreate(&raw mut start),rt::cudaError::cudaSuccess);
                assert_eq!(rt::cudaEventCreate(&raw mut end),rt::cudaError::cudaSuccess);
                for rep in 0..3 {
                    rt::cudaEventRecord(start,ctx.stream().cast());
                    for _ in 0..30 {replay(&ctx,graph);}
                    rt::cudaEventRecord(end,ctx.stream().cast());rt::cudaEventSynchronize(end);
                    let mut ms=0.;rt::cudaEventElapsedTime(&raw mut ms,start,end);
                    println!("MICRO label={label} rotating={rotating} rep={rep} us={:.6}",ms*1000./(30.*64.));
                }
                rt::cudaEventDestroy(start);rt::cudaEventDestroy(end);
            }
            gpu.sync();forget(graph);
        }
        let got=wide(&gpu.down::<u16>(at,qh*d));assert!(got.iter().all(|v|v.is_finite()));
        println!("MICRO_OUTPUT label={label} first={:?}",&got[..8]);
    }
}

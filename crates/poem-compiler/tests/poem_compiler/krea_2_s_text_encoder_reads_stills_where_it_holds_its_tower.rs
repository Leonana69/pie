//! Krea-2's text encoder is a Qwen3-VL: of `vision` it holds that model's own tower and reads a
//! prompt's stills by it, its denoiser and VAE as they were. Without it the program reads no
//! still and holds no weight of one, so a deployment that draws from words alone pays nothing.

use std::collections::BTreeSet;

use poem::Trace;
use poem::star::Knobs;
use poem_compiler::{Budget, Budgets, DeviceProfile, PatchLadder, VoxelLadder, compile_axes};
use poem_ir::{Dim, Platform, Ty};

fn traced(entry: &str) -> Trace {
    crate::programs::program(entry)
        .trace(entry, Platform::Metal, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"))
}

/// The names of the weights `trace` reads.
fn weights(trace: &Trace) -> BTreeSet<String> {
    trace.params.iter().map(|p| p.name.clone()).collect()
}

/// Whether a value of `trace` is a plane over a still's patches.
fn reads_patches(trace: &Trace) -> bool {
    trace.values.iter().any(|decl| match &decl.ty {
        Ty::Tensor { shape, .. } => shape.first() == Some(&Dim::Patches),
        _ => false,
    })
}

#[test]
fn krea_2_s_text_encoder_reads_stills_where_it_holds_its_tower() {
    let (words, stills) = (traced("krea2.poem"), traced("krea2(vision=1).poem"));
    assert!(!reads_patches(&words));
    assert!(reads_patches(&stills));
    assert_eq!(stills.patch_fold(), 4);

    let (plain, with) = (weights(&words), weights(&stills));
    assert!(plain.is_subset(&with));
    let tower: Vec<&String> = with.difference(&plain).collect();
    assert!(tower.iter().all(|name| name.starts_with("tower.")));
    // (the patch embedding's two, the position table, 24 blocks of 12, and four mergers of 6)
    assert_eq!(tower.len(), 2 + 1 + 24 * 12 + 4 * 6);

    // What a driver binds and reads back is the same of both.
    let names = |trace: &Trace| -> (BTreeSet<String>, BTreeSet<String>) {
        (
            trace.inputs.iter().map(|i| i.name.clone()).collect(),
            trace.outputs.iter().map(|o| o.name.clone()).collect(),
        )
    };
    assert_eq!(names(&words), names(&stills));

    // (a prompt's stills take rows of its sequence, which has room for them)
    let context = |entry: &str| -> u64 {
        let meta = crate::programs::program(entry).meta();
        let meta: serde_json::Value = serde_json::from_str(&meta).expect("meta is JSON");
        meta["context"].as_u64().expect("a context")
    };
    assert_eq!(
        context("krea2(vision=1).poem"),
        context("krea2.poem") + 1024
    );

    let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(65536, 4));
    compile_axes(&words, &budgets, &DeviceProfile::default()).unwrap_or_else(|e| panic!("{e}"));
    let budgets = budgets.with_patches(PatchLadder::new(4096, 4));
    compile_axes(&stills, &budgets, &DeviceProfile::default()).unwrap_or_else(|e| panic!("{e}"));
}

use engine::fire::{Mask, Masking};

use crate::error::{Fault, Result};

#[derive(Debug, Clone, Copy)]
pub struct LaneMask<'a> {
    pub mask: Option<&'a Masking>,
    pub have: u32,
    pub rows: u32,
    /// Attends both ways: no causal bound, and with no mask every held key is kept.
    pub wide: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Staged {
    pub bits: Vec<u8>,
    pub indptr: Vec<i32>,
}

pub fn stage(lanes: &[LaneMask<'_>]) -> Result<Option<Staged>> {
    stage_impl(lanes, false)
}

/// CUDA paged custom attention: a negative lane offset encodes one visibility
/// bit-row plus a next-visible-64-key-block table. Causality stays in the kernel.
/// Single-row/device-injected masks and wide masks retain their original format.
pub fn stage_compact(lanes: &[LaneMask<'_>]) -> Result<Option<Staged>> {
    stage_impl(lanes, true)
}

fn set_range(bits: &mut [u8], start: usize, end: usize) {
    if start >= end { return; }
    let first = start / 8;
    let last = (end - 1) / 8;
    if first == last {
        bits[first] |= (((1u16 << (end - start)) - 1) << (start % 8)) as u8;
    } else {
        bits[first] |= 0xffu8 << (start % 8);
        bits[first + 1..last].fill(0xff);
        bits[last] |= ((1u16 << ((end - 1) % 8 + 1)) - 1) as u8;
    }
}

fn stage_impl(lanes: &[LaneMask<'_>], compact: bool) -> Result<Option<Staged>> {
    if lanes.iter().all(|lane| lane.mask.is_none() && !lane.wide) {
        return Ok(None);
    }
    let mut bits: Vec<u8> = Vec::new();
    let mut indptr: Vec<i32> = Vec::with_capacity(lanes.len() + 1);
    indptr.push(0);
    for (at, lane) in lanes.iter().enumerate() {
        let kv = u64::from(lane.have) + u64::from(lane.rows);
        if lane.mask.is_none() && lane.wide {
            let cells = u64::from(lane.rows) * kv;
            let bytes = usize::try_from(cells.div_ceil(8)).unwrap_or(usize::MAX);
            let base = bits.len();
            bits.resize(base + bytes, 0);
            for cell in 0..cells {
                bits[base + (cell / 8) as usize] |= 1 << (cell % 8);
            }
        }
        if let Some(masking) = lane.mask {
            let stated: &[Mask] = masking.masks();
            if let Some(bad) = stated.iter().find(|mask| mask.total < kv) {
                return Err(Fault::Mask {
                    lane: at as u32,
                    stated: bad.total,
                    extent: kv,
                });
            }
            if let Some(stated) = masking.stated_rows()
                && stated as u64 != u64::from(lane.rows)
            {
                return Err(Fault::MaskRows {
                    lane: at as u32,
                    stated: stated as u64,
                    rows: lane.rows,
                });
            }
            let cells = u64::from(lane.rows) * kv;
            let bytes = usize::try_from(cells.div_ceil(8)).unwrap_or(usize::MAX);
            if compact && !lane.wide && lane.rows > 1
                && let Masking::Extent(mask) = masking
            {
                let keys = kv as usize;
                let blocks = keys.div_ceil(64);
                let row_bytes = keys.div_ceil(8);
                let table_at = (8 + row_bytes).next_multiple_of(4);
                let size = table_at + (blocks + 1) * 4;
                let start = bits.len().next_multiple_of(4);
                // Never exceed the existing dense-mask input allocation.
                if start + size - bits.len() <= bytes && start < i32::MAX as usize {
                    bits.resize(start + size, 0);
                    bits[start..start+4].copy_from_slice(&lane.have.to_le_bytes());
                    bits[start+4..start+8].copy_from_slice(&(blocks as u32).to_le_bytes());
                    let mut pos = 0usize;
                    for (i, &run) in mask.runs.iter().enumerate() {
                        let end = pos.saturating_add(run as usize).min(keys);
                        if i % 2 == 1 { set_range(&mut bits[start+8..start+8+row_bytes], pos, end); }
                        pos = end;
                        if pos == keys { break; }
                    }
                    let mut next = blocks as u32;
                    for block in (0..=blocks).rev() {
                        if block < blocks && bits[start+8+block*8..start+8+((block+1)*8).min(row_bytes)].iter().any(|&x| x != 0) {
                            next = block as u32;
                        }
                        let offset = start + table_at + block*4;
                        bits[offset..offset+4].copy_from_slice(&next.to_le_bytes());
                    }
                    *indptr.last_mut().unwrap() = -(start as i32) - 1;
                    indptr.push(i32::try_from(bits.len()).unwrap_or(i32::MAX));
                    continue;
                }
            }
            let base = bits.len();
            bits.resize(base + bytes, 0);
            let mut set = |cell: u64| {
                let byte = base + usize::try_from(cell / 8).unwrap_or(usize::MAX);
                if let Some(word) = bits.get_mut(byte) {
                    *word |= 1 << (cell % 8);
                }
            };
            match masking {
                Masking::Extent(mask) => {
                    let mut at_position = 0u64;
                    for (index, &run) in mask.runs.iter().enumerate() {
                        let end = at_position.saturating_add(u64::from(run)).min(kv);
                        if index % 2 == 1 {
                            for key in at_position..end {
                                let first = if lane.wide {
                                    0
                                } else {
                                    key.saturating_sub(u64::from(lane.have))
                                };
                                for q in first..u64::from(lane.rows) {
                                    set(q * kv + key);
                                }
                            }
                        }
                        if end == kv {
                            break;
                        }
                        at_position = end;
                    }
                }
                Masking::Rows(rows) => {
                    for (q, mask) in rows.iter().enumerate() {
                        let q = q as u64;
                        let bound = if lane.wide {
                            kv
                        } else {
                            u64::from(lane.have) + q
                        };
                        let mut at_position = 0u64;
                        for (index, &run) in mask.runs.iter().enumerate() {
                            let end = at_position.saturating_add(u64::from(run)).min(kv);
                            if index % 2 == 1 {
                                for key in at_position..end.min(bound + 1) {
                                    set(q * kv + key);
                                }
                            }
                            if end == kv {
                                break;
                            }
                            at_position = end;
                        }
                    }
                }
            }
        }
        indptr.push(i32::try_from(bits.len()).unwrap_or(i32::MAX));
    }
    Ok(Some(Staged { bits, indptr }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_rows_match_dense_and_next_block_table() {
        for have in [63u32, 64, 65, 127, 128, 129, 4096] {
            for rows in [2u32, 9, 65, 512] {
                let kv = have + rows;
                let visible: Vec<bool> = (0..kv).map(|k| k < 65 || k % 257 >= 129).collect();
                let mut runs = vec![0u32]; let mut bit = false;
                for &v in &visible { if v != bit { runs.push(0); bit=v; } *runs.last_mut().unwrap() += 1; }
                let mask = Masking::Extent(Mask::new(runs, kv as u64));
                let lanes = [LaneMask { mask: Some(&mask), have, rows, wide: false }];
                let compact = stage_compact(&lanes).unwrap().unwrap();
                let dense = stage(&lanes).unwrap().unwrap();
                if compact.indptr[0] >= 0 { assert_eq!(compact, dense); continue; }
                let bytes = kv.div_ceil(8) as usize;
                let table = (8 + bytes).next_multiple_of(4);
                let blocks = kv.div_ceil(64) as usize;
                assert!(compact.bits.len() <= dense.bits.len());
                for q in 0..rows { for k in 0..kv {
                    let got = (compact.bits[8+k as usize/8] >> (k%8)) & 1 != 0 && k <= have+q;
                    assert_eq!(got, keeps(&dense,0,kv as u64,q as u64,k as u64), "{have}/{rows}: {q}/{k}");
                }}
                for b in 0..=blocks {
                    let expected = (b..blocks).find(|&i| visible[i*64..((i+1)*64).min(kv as usize)].iter().any(|&x| x)).unwrap_or(blocks);
                    let off = table + 4*b;
                    assert_eq!(u32::from_le_bytes(compact.bits[off..off+4].try_into().unwrap()) as usize, expected);
                }
            }
        }
    }
    #[test]
    fn compact_keeps_single_row_wide_and_explicit_masks_in_dense_format() {
        let ext = Masking::Extent(Mask::new(vec![0,4096],4096));
        for (rows,wide) in [(1,false),(8,true)] {
            let lane = [LaneMask { mask: Some(&ext), have: 2048, rows, wide }];
            assert_eq!(stage_compact(&lane).unwrap(), stage(&lane).unwrap());
        }
        let explicit = Masking::Rows(vec![Mask::new(vec![0,4096],4096);8]);
        let lane = [LaneMask { mask: Some(&explicit), have:2048,rows:8,wide:false }];
        assert_eq!(stage_compact(&lane).unwrap(), stage(&lane).unwrap());
        let mixed = [LaneMask { mask:Some(&ext),have:2048,rows:1,wide:false }, LaneMask {mask:Some(&ext),have:2048,rows:8,wide:false}];
        let packed = stage_compact(&mixed).unwrap().unwrap();
        assert_eq!(packed.indptr[0],0); assert!(packed.indptr[1]<0);
        assert_eq!((-packed.indptr[1]-1)%4,0);
    }

    fn keeps(staged: &Staged, lane: usize, kv: u64, q: u64, k: u64) -> bool {
        let base = staged.indptr[lane] as usize;
        let cell = q * kv + k;
        (staged.bits[base + (cell / 8) as usize] >> (cell % 8)) & 1 == 1
    }

    #[test]
    fn shared_extent_and_explicit_causal_rows_pack_identical_bits() {
        fn runs(bits: &[bool]) -> Vec<u32> {
            let mut out = vec![0];
            let mut current = false;
            for &bit in bits {
                if bit != current {
                    out.push(0);
                    current = bit;
                }
                *out.last_mut().unwrap() += 1;
            }
            out
        }
        // Include unaligned byte and 64/128-token tile boundaries.
        for have in [0u32, 63, 4096] {
            for rows in [1u32, 3, 64, 65, 127, 128, 512] {
                let kv = have + rows;
                let keep: Vec<bool> = (0..kv).map(|k| k % 131 >= 65 || k >= have).collect();
                let run = runs(&keep);
                let shared = Masking::Extent(Mask::new(run, kv as u64));
                let explicit = Masking::Rows(
                    (0..rows)
                        .map(|q| {
                            let row: Vec<bool> = keep
                                .iter()
                                .enumerate()
                                .map(|(k, &v)| v && k as u32 <= have + q)
                                .collect();
                            let run = runs(&row);
                            Mask::new(run, kv as u64)
                        })
                        .collect(),
                );
                let a = stage(&[LaneMask {
                    mask: Some(&shared),
                    have,
                    rows,
                    wide: false,
                }])
                .unwrap();
                let b = stage(&[LaneMask {
                    mask: Some(&explicit),
                    have,
                    rows,
                    wide: false,
                }])
                .unwrap();
                assert_eq!(a, b, "have={have}, rows={rows}");
            }
        }
    }

    #[test]
    fn mask_every_case() {
        the_runs_and_the_causal_bound_intersect();
        a_windowed_prefill_expands_row_by_row();
        a_mask_short_of_its_lanes_extent_is_refused();
        a_wide_lane_keeps_every_key_its_mask_shows();
    }

    fn the_runs_and_the_causal_bound_intersect() {
        let mask = Masking::Extent(Mask::new(vec![1, 3, 1], 5));
        let staged = stage(&[LaneMask {
            mask: Some(&mask),
            have: 2,
            rows: 3,
            wide: false,
        }])
        .expect("the mask covers the lane's extent")
        .expect("a masked fire stages bits");
        for q in 0..3u64 {
            for k in 0..5u64 {
                let want = (1..4).contains(&k) && k <= 2 + q;
                assert_eq!(keeps(&staged, 0, 5, q, k), want, "cell ({q}, {k})");
            }
        }
    }

    fn a_windowed_prefill_expands_row_by_row() {
        const N: u64 = 6;
        let rows: Vec<Mask> = (0..N)
            .map(|q| {
                let front = q.saturating_sub(1);
                Mask::new(vec![front as u32, (q + 1 - front) as u32], N)
            })
            .collect();
        let mask = Masking::Rows(rows);
        let staged = stage(&[LaneMask {
            mask: Some(&mask),
            have: 0,
            rows: N as u32,
            wide: false,
        }])
        .expect("every row covers the lane's extent")
        .expect("a masked fire stages bits");
        assert_eq!(staged.indptr, vec![0, 5], "36 cells is five bytes");
        for q in 0..N {
            for k in 0..N {
                assert_eq!(
                    keeps(&staged, 0, N, q, k),
                    k + 1 >= q && k <= q,
                    "cell ({q}, {k}) of a two-wide sliding window"
                );
            }
        }
    }

    fn a_mask_short_of_its_lanes_extent_is_refused() {
        let mask = Masking::Extent(Mask::new(vec![0, 4], 4));
        let refused = stage(&[LaneMask {
            mask: Some(&mask),
            have: 7,
            rows: 1,
            wide: false,
        }]);
        assert!(
            matches!(
                refused,
                Err(Fault::Mask {
                    lane: 0,
                    stated: 4,
                    extent: 8
                })
            ),
            "a 4-position mask on an 8-position lane is refused: {refused:?}"
        );
    }

    fn a_wide_lane_keeps_every_key_its_mask_shows() {
        let mask = Masking::Extent(Mask::new(vec![1, 4], 5));
        let staged = stage(&[
            LaneMask {
                mask: None,
                have: 2,
                rows: 3,
                wide: true,
            },
            LaneMask {
                mask: Some(&mask),
                have: 2,
                rows: 3,
                wide: true,
            },
        ])
        .expect("both lanes cover their extent")
        .expect("a wide fire stages bits");
        for q in 0..3u64 {
            for k in 0..5u64 {
                assert!(keeps(&staged, 0, 5, q, k), "maskless cell ({q}, {k})");
                assert_eq!(keeps(&staged, 1, 5, q, k), k >= 1, "masked cell ({q}, {k})");
            }
        }
    }
}

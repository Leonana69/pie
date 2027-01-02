use super::*;
use ::engine::chunk::ShapeId;
use ::engine::fire::{FoldLen, Lineage, RsVerb};

#[test]
fn a_window_fold_counts_buffered_rows_only_where_replayed() {
    let buffer = crate::store::shared::TokenShape {
        id: ShapeId(6),
        pool: 0,
        tokens: 4,
        slot_bytes: 1024,
        slots_per_chunk: 1,
    };
    let prepared = PreparedRs {
        verbs: vec![RsVerb::Buffer {
            pages: vec![1, 2, 3],
            base: 4,
            folded: 5,
            fold: FoldLen::Host(9),
            lineage: Lineage::Set,
        }],
        ..Default::default()
    };
    for (recurrent, carried) in [(false, 0), (true, 9)] {
        let mut req = crate::engine::FireRequest {
            lanes: vec![crate::engine::fire::lane_of(0, vec![7; 8], 14, vec![])],
            ..Default::default()
        };
        prepared.apply_to(&mut req);
        let lane = &mut req.lanes[0].lane;
        lane.kv.folded = 5;
        lane.record = ::engine::LaneRecord::Pieces(vec![(ShapeId(1), vec![[1, 1]])]);
        lower_window(lane, buffer, Some((4, vec![1, 2, 3])), recurrent);
        assert_eq!(lane.window.unwrap().fold, FoldLen::Host(9));
        assert_eq!(::engine::StepComposition::of([&*lane]).carried, carried);
    }
}

#[test]
fn model_exposes_row_rollback_capability() {
    let _: fn() -> bool = inferlet::model::takes_rows_back;
}

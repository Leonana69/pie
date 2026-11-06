//! Exact single-row attention over a GPU-compacted list of original KV pages.
//! The model's write slots, RoPE positions and recurrent state are untouched.
use crate::attn::{fa2, merge};
use crate::attn::fa2::abi::{Partials, PrefillPagedParams};
use crate::attn::plan::PrefillPlan;
use crate::error::Error;
use crate::jit::{Arg, ArgValue, Ctx, Fire, Launch, kernel};
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View { pub base: u64, pub capacity: u32, pub splits: u32, pub source: [u64; 6] }
impl View {
    fn indices(self) -> u64 { self.base + 64 }
    fn bits(self) -> u64 { self.indices() + u64::from(self.capacity)*4 }
    fn requests(self) -> u64 { self.bits() + u64::from((self.capacity*2).div_ceil(4)*4) }
    fn qo_tiles(self) -> u64 { self.requests() + u64::from(self.splits)*4 }
    fn kv_tiles(self) -> u64 { self.qo_tiles() + u64::from(self.splits)*4 }
    fn valid(self) -> u64 { self.kv_tiles() + u64::from(self.splits)*4 }
}
pub fn enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("PIE_COMPACT_VIEW").is_some_and(|s| s=="1"));
    *ON
}
#[allow(clippy::too_many_arguments)]
pub fn build(ctx: &Ctx, plan: &PrefillPlan, qo: Tensor, indices: Tensor,
    indptr: Tensor, last: Tensor, bits: Tensor, mask_indptr: Tensor) -> Result<Option<View>,Error> {
    let shape=&plan.shape;
    if shape.num_requests!=1 || shape.lane_offset!=0 || shape.page_size!=16
        || plan.total_tokens!=1 || !plan.info.split_kv || plan.window.is_some()
        || !matches!(shape.head_dim,128|256) || plan.cta_tile_q()!=16
        || bits.ptr==0 || mask_indptr.ptr==0 { return Ok(None); }
    let capacity=u64::from(indices.rows)*u64::from(indices.width);
    if capacity==0 || capacity>16384 {return Ok(None);}
    let capacity=capacity as u32;
    let splits=plan.info.padded_batch_size as u32;
    if splits==0 || splits>4096 {return Ok(None);}
    let bytes=64+capacity as usize*4+(capacity as usize*2).next_multiple_of(4)+splits as usize*12+(splits as usize).next_multiple_of(4);
    let base=ctx.scratch("attn.compact_view", "attn.compact_view.metadata", bytes)? as u64;
    ctx.fire("attn.compact_view",Fire::at(kernel("attn/compact_view.cu", "::pie::attn::compact_view::build"))
        .apply(Launch::grid([1,1,1],[256,1,1])), &[
            qo.arg(),indices.arg(),indptr.arg(),last.arg(),bits.arg(),mask_indptr.arg(),
            ArgValue::Ptr(base),capacity.arg(),splits.arg(),ctx.stage(),
        ])?;
    Ok(Some(View{base,capacity,splits,source:[qo.ptr,indices.ptr,indptr.ptr,last.ptr,bits.ptr,mask_indptr.ptr]}))
}
pub(crate) fn run(ctx:&Ctx,op:&'static str,plan:&PrefillPlan,mut p:PrefillPagedParams,mut split:Partials,v:View)->Result<bool,Error>{
    p.paged_kv.indices=v.indices();p.paged_kv.indptr=v.base;p.paged_kv.last_page_len=v.base+8;
    p.maybe_custom_mask=v.bits();p.maybe_mask_indptr=v.base+12;
    p.request_indices=v.requests();p.qo_tile_indices=v.qo_tiles();p.kv_tile_indices=v.kv_tiles();
    p.block_valid_mask=v.valid();p.kv_chunk_size_ptr=v.base+20;p.o_indptr=v.base+24;
    p.merge_indptr=v.base+32;p.total_num_rows=v.base+40;p.max_total_num_rows=1;
    p.padded_batch_size=v.splits;p.partition_kv=true;
    split.indptr=p.merge_indptr;split.seq_len=p.total_num_rows;split.max_seq_len=1;
    fa2::prefill(ctx,op,fa2::PrefillPoint{head_dim:plan.shape.head_dim,widths:[plan.shape.head_dim;2],
        cta_tile_q:16,arm:fa2::PrefillArm::CompactView,kv:fa2::KvWidth::BF16,
        padded_batch_size:v.splits,num_kv_heads:plan.shape.num_kv_heads,device:plan.device},&p)?;
    merge::fold(ctx,op,&split)
}

//! PIE 0.6 port: prior-plan tokens are proposals, never target prompt content.
use inferlet::eta::prelude::*;
use plan_bench_common::{Options,RunMetrics};
use serde::{Deserialize,Serialize};
#[derive(Deserialize)]
struct Input {
    #[serde(default="request")] current_request:String,
    #[serde(default)] raw_request:bool,
    #[serde(default="system")] system:String,
    #[serde(default="previous")] previous_plan:String,
    #[serde(default)] previous_plan_tokens:Option<Vec<u32>>,
    #[serde(default="mode")] mode:String,
    #[serde(default="budget")] max_tokens:usize,
    #[serde(default="chunk")] prefill_chunk_size:usize,
    #[serde(default="draft")] draft_len:usize,
    #[serde(default="matching")] match_tokens:usize,
    #[serde(default="yes")] disable_thinking:bool,
    #[serde(default)] ignore_eos:bool,
}
fn request()->String { "Add email verification to account signup, including rollout and tests.".into() }
fn system()->String { "You are a software-planning assistant. Return only a concise numbered implementation plan.".into() }
fn previous()->String { "1. Inspect the existing password-reset flow.\n2. Add the data-model changes.\n3. Implement the API handlers.\n4. Add metrics, rollout, and tests.".into() }
fn mode()->String { "both".into() }
fn budget()->usize { 256 }
fn chunk()->usize { 512 }
fn draft()->usize { 8 }
fn matching()->usize { 2 }
fn yes()->bool { true }
#[derive(Serialize)]
struct Comparison { outputs_match:bool,decode_speedup:f64,end_to_end_speedup:f64 }
#[derive(Serialize)]
struct Output { model:String,mode:String,previous_plan_tokens:usize,input_tokens:usize,baseline:Option<RunMetrics>,speculated:Option<RunMetrics>,comparison:Option<Comparison> }
#[inferlet::main]
async fn main(input:Input)->Result<Output> {
    if input.max_tokens==0 || input.prefill_chunk_size==0 || input.draft_len==0 || input.match_tokens==0 { return Err("budgets, chunk size and matching lengths must be nonzero".into()); }
    let mode=input.mode.to_ascii_lowercase();
    if !matches!(mode.as_str(),"both"|"baseline"|"plain"|"speculated"|"spec") { return Err(format!("unknown mode: {mode}")); }
    let previous=input.previous_plan_tokens.unwrap_or_else(||model::encode(&input.previous_plan));
    let request=if input.raw_request { input.current_request } else { format!("Create an implementation plan for this request:\n\n{}",input.current_request) };
    let mut prompt=inferlet::chat::system_user(&input.system,&request);prompt.extend(inferlet::chat::cue_thinking(!input.disable_thinking));
    let options=Options { max_tokens:input.max_tokens,ignore_eos:input.ignore_eos,prefill_chunk_size:input.prefill_chunk_size,
        previous:previous.clone(),draft_len:input.draft_len,match_tokens:input.match_tokens,keep_prefix:None,kv_bound:(prompt.len()+input.max_tokens+input.draft_len+1) as u32 };
    let baseline=if matches!(mode.as_str(),"both"|"baseline"|"plain") { Some(plan_bench_common::generate(&WorkingSet::new(),&Pipeline::new(),&prompt,0,&options,false).await?) } else { None };
    let speculated=if matches!(mode.as_str(),"both"|"speculated"|"spec") {
        if previous.is_empty() { return Err("previous plan must contain tokens".into()); }
        Some(plan_bench_common::generate(&WorkingSet::new(),&Pipeline::new(),&prompt,0,&options,true).await?)
    } else { None };
    let comparison=baseline.as_ref().zip(speculated.as_ref()).map(|(a,b)|Comparison { outputs_match:a.token_ids==b.token_ids,
        decode_speedup:a.decode_ms/b.decode_ms.max(1e-9),end_to_end_speedup:a.total_ms/b.total_ms.max(1e-9) });
    Ok(Output { model:model::name(),mode,previous_plan_tokens:previous.len(),input_tokens:prompt.len(),baseline,speculated,comparison })
}

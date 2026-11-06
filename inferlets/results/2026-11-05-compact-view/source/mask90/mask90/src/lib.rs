use inferlet::eta::prelude::*;
use plan_bench_common::{Options,RunMetrics};
use serde::{Serialize,Deserialize};
#[derive(Deserialize)]
struct Input { text: String, repeats: usize, decode_tokens: usize }
#[derive(Serialize)]
struct Row { mode: String, repeat: usize, warmup: bool, prefix_tokens: u32, visible_prefix_tokens: u32, #[serde(flatten)] run:RunMetrics }
#[derive(Serialize)]
struct Output { build_ms:f64, forced_token:u32, prefix_first_tokens:Vec<u32>, results:Vec<Row> }
#[inferlet::main]
async fn main(input:Input)->Result<Output> {
 let seed=model::encode(&input.text);if seed.is_empty(){return Err("empty source".into());}
 let prefix:Vec<u32>=seed.iter().copied().cycle().take(10000).collect();
 let forced=model::encode(" robot")[0];
 let bound=10000+input.decode_tokens as u32+64;
 let pipe=Pipeline::new();let short=WorkingSet::new();let t=inferlet::monotonic_now_ns();let mut at=0;
 for chunk in prefix[..1000].chunks(512){plan_bench_common::feed(&short,&pipe,chunk,at,None,bound).await?;at+=chunk.len() as u32;}
 let long=short.fork(&pipe)?;
 for chunk in prefix[1000..].chunks(512){plan_bench_common::feed(&long,&pipe,chunk,at,None,bound).await?;at+=chunk.len() as u32;}
 let build_ms=(inferlet::monotonic_now_ns()-t) as f64/1e6;
 let modes=["unmasked_10k","all_visible_mask_10k","mask90_10k","short_1k"];
 let mut jobs=Vec::new();
 for round in 0..=input.repeats {
  for j in 0..modes.len(){
   let mode=modes[(j+round)%modes.len()];
   let base=if mode=="short_1k"{1000}else{10000};
   let ws=if base==1000{short.fork(&pipe)?}else{long.fork(&pipe)?};
   jobs.push((ws,mode,base,round));
  }
 }
 pipe.close();
 let mut results=Vec::new();
 for (ws,mode,base,round) in jobs {
   let warmup=round==0;
   let keep=match mode {"all_visible_mask_10k"=>Some(vec![true;10000]),"mask90_10k"=>Some((0..10000).map(|i|i<1000).collect()),_=>None};
   let o=Options{forced_token:Some(forced),record_trace:false,shared_mask:true,max_tokens:input.decode_tokens+1,ignore_eos:true,prefill_chunk_size:512,previous:vec![],draft_len:8,match_tokens:2,keep_prefix:keep,kv_bound:bound};
   let query_pipe=Pipeline::new();
   let run=plan_bench_common::generate(&ws,&query_pipe,&[forced],base,&o,false).await?;
   results.push(Row{mode:mode.into(),repeat:round.saturating_sub(1),warmup,prefix_tokens:base,visible_prefix_tokens:if mode=="mask90_10k"{1000}else{base},run});
 }
 Ok(Output{build_ms,forced_token:forced,prefix_first_tokens:prefix[..16].to_vec(),results})
}

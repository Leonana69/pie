//! PIE 0.6 port of the six document-cache attention-mask cases.
//! Masks control full-attention layers. Recurrent state is not erased and the
//! current SDK has no explicit page-drop API; physical residency is not inferred.
use inferlet::eta::prelude::*;
use plan_bench_common::{Options,RunMetrics};
use serde::{Deserialize,Serialize};
use std::collections::HashSet;

const SYSTEM:&str="You are a precise question-answering assistant. You are given several numbered documents and then asked two questions. Use ONLY the documents to answer. Each answer must be the shortest exact span the documents support (a name, a year, a number, or a city). Reply with exactly two lines and nothing else, in this format:\nA1: <answer to question 1>\nA2: <answer to question 2>";
#[derive(Deserialize)] struct Item { info:String,question:String,answer:String }
#[derive(Deserialize)] struct Round { round_id:u64,items:Vec<Item>,asks:Vec<Vec<usize>>,#[serde(default)]sys_extra:Option<String> }
#[derive(Deserialize)] struct Input {
    case:usize,round:Round,#[serde(default)]max_tokens:Option<usize>,
    #[serde(default="chunk")]prefill_chunk_size:usize,
    #[serde(default="yes")]disable_thinking:bool,
    #[serde(default)]ignore_eos:bool,
    #[serde(default="mask_control")]mask_control:String,
    #[serde(default)]previous_plans:Vec<String>,
    #[serde(default)]speculate:bool,
    #[serde(default="draft")]draft_len:usize,
    #[serde(default="matching")]match_tokens:usize,
}
fn mask_control()->String{"selected".into()}
fn chunk()->usize{512} fn yes()->bool{true} fn draft()->usize{8} fn matching()->usize{2}
struct Slot { start:u32,real:u32,span:u32,tokens:Vec<u32> }
#[derive(Serialize)] struct Ask {
    round_id:u64,case:usize,ask_idx:usize,used:Vec<usize>,q1_idx:usize,q2_idx:usize,
    answer1:String,answer2:String,expected1:String,expected2:String,correct1:bool,correct2:bool,
    register_ms:f64,sys_tokens:u32,info_tokens:u32,attended_tokens:u32,kv_logical_tokens:u32,
    kv_resident_tokens:Option<u32>,physical_page_drop_applied:bool,prompt_tokens:u32,
    #[serde(flatten)]run:RunMetrics,
}
#[derive(Serialize)] struct Output {
    model:String,architecture:String,case:usize,round_id:u64,rs_state_size:u64,
    mask_scope:&'static str,recurrent_history_erased:bool,physical_page_drop_supported:bool,
    page_size:u32,mask_control:String,results:Vec<Ask>,
}
fn pad(n:u32,page:u32)->u32 { n.div_ceil(page)*page }
fn answers(text:&str)->(String,String) {
    let mut clean=text.to_string();
    while let Some(start)=clean.find("<think>") {
        if let Some(end)=clean[start..].find("</think>"){clean.replace_range(start..start+end+8,"");}else{clean.truncate(start);break;}
    }
    let get=|tag:&str|clean.find(tag).map_or(String::new(),|p|clean[p+tag.len()..].lines().next().unwrap_or("").trim().to_string());
    (get("A1:"),get("A2:"))
}
fn norm(s:&str)->String { s.trim().trim_matches(|c:char|c.is_ascii_punctuation()).to_ascii_lowercase() }

#[inferlet::main]
async fn main(input:Input)->Result<Output> {
    let round=&input.round;
    if !(1..=6).contains(&input.case) || round.items.is_empty() || round.asks.is_empty() || input.prefill_chunk_size==0 {return Err("invalid case, empty round or zero chunk size".into());}
    for used in &round.asks { if used.len()!=2 || used[0]==used[1] || used.iter().any(|&i|i>=round.items.len()){return Err("each ask must select two distinct valid items".into());} }
    if input.speculate && input.previous_plans.len()!=round.asks.len(){return Err("speculated mode needs one previous plan per ask".into());}
    if !matches!(input.mask_control.as_str(),"selected"|"all_visible"|"disabled"){return Err("unknown mask_control".into());}
    if input.mask_control!="selected" && !matches!(input.case,1|5){return Err("mask controls require contiguous cascade case 1 or 5".into());}
    let max_out=input.max_tokens.unwrap_or(128).max(1);
    let page=model::kv_page_size().max(1);
    let slotted=matches!(input.case,2|3);let exclusive=matches!(input.case,3|6);let masked=matches!(input.case,2|3|5|6);
    let system=match &round.sys_extra {Some(s)if !s.is_empty()=>format!("{SYSTEM}\n\n{s}"),_=>SYSTEM.to_string()};
    let system_tokens=inferlet::chat::system(&system);let sys_real=system_tokens.len() as u32;
    let sys_span=if slotted{pad(sys_real,page)}else{sys_real};
    let mut slots=Vec::new();let mut base_len=sys_span;
    if input.case!=4 {
        for(i,item)in round.items.iter().enumerate(){
            let tokens=inferlet::chat::user(&format!("Document {}:\n{}",i+1,item.info));
            let real=tokens.len() as u32;let span=if slotted{pad(real,page)}else{real};
            slots.push(Slot{start:base_len,real,span,tokens});base_len+=span;
        }
    }
    let mut queries=Vec::new();
    for used in &round.asks {
        let mut tokens=Vec::new();
        if input.case==4 {
            for &i in used {tokens.extend(inferlet::chat::user(&format!("Document {}:\n{}",i+1,round.items[i].info)));}
        }
        tokens.extend(inferlet::chat::user(&format!("Q1: {}\nQ2: {}\n/no_think",round.items[used[0]].question,round.items[used[1]].question)));
        tokens.extend(inferlet::chat::cue_thinking(!input.disable_thinking));queries.push(tokens);
    }
    let bound=base_len+queries.iter().map(Vec::len).max().unwrap_or(0) as u32+max_out as u32+input.draft_len as u32+1;
    let root=WorkingSet::new();let build=Pipeline::new();let registered=inferlet::monotonic_now_ns();
    let mut at=0u32;
    for part in system_tokens.chunks(input.prefill_chunk_size){plan_bench_common::feed(&root,&build,part,at,None,bound).await?;at+=part.len() as u32;}
    if sys_span>at {let zeros=vec![0u32;(sys_span-at)as usize];plan_bench_common::feed(&root,&build,&zeros,at,None,bound).await?;at=sys_span;}
    for(index,slot)in slots.iter().enumerate(){
        let prefix=if slotted||exclusive {
            let mut keep=vec![false;at as usize];keep[..sys_real as usize].fill(true);
            if !exclusive {for previous in &slots[..index]{keep[previous.start as usize..(previous.start+previous.real)as usize].fill(true);}}
            Some(keep)
        }else{None};
        for part in slot.tokens.chunks(input.prefill_chunk_size){plan_bench_common::feed(&root,&build,part,at,prefix.as_deref(),bound).await?;at+=part.len()as u32;}
        if slot.span>slot.real {let zeros=vec![0u32;(slot.span-slot.real)as usize];plan_bench_common::feed(&root,&build,&zeros,at,None,bound).await?;at+=zeros.len()as u32;}
    }
    let register_ms=(inferlet::monotonic_now_ns()-registered)as f64/1e6;
    let mut forks=Vec::new();
    for _ in &round.asks {forks.push(root.fork(&build)?);}
    build.close();
    let mut results=Vec::new();
    for((ask_idx,(used,tokens)),ws)in round.asks.iter().zip(&queries).enumerate().zip(forks){
        let selected:HashSet<usize>=used.iter().copied().collect();
        let keep=if input.mask_control=="all_visible" {Some(vec![true;base_len as usize])}else if masked && input.mask_control!="disabled" {
            let mut keep=vec![false;base_len as usize];keep[..sys_real as usize].fill(true);
            for(i,slot)in slots.iter().enumerate(){if selected.contains(&i){keep[slot.start as usize..(slot.start+slot.real)as usize].fill(true);}}
            Some(keep)
        }else{None};
        let info_tokens=if input.case==4 {used.iter().map(|&i|inferlet::chat::user(&format!("Document {}:\n{}",i+1,round.items[i].info)).len()as u32).sum()}else{used.iter().map(|&i|slots[i].real).sum()};
        let attended=keep.as_ref().map_or(base_len,|k|k.iter().filter(|v|**v).count()as u32)+tokens.len()as u32;
        let pipe=Pipeline::new();
        let previous=input.previous_plans.get(ask_idx).map_or_else(Vec::new,|s|model::encode(s));
        let options=Options {max_tokens:max_out,ignore_eos:input.ignore_eos,prefill_chunk_size:input.prefill_chunk_size,previous,draft_len:input.draft_len,match_tokens:input.match_tokens,keep_prefix:keep,kv_bound:bound};
        let run=plan_bench_common::generate(&ws,&pipe,tokens,base_len,&options,input.speculate).await?;
        let(a1,a2)=answers(&run.text);let(e1,e2)=(&round.items[used[0]].answer,&round.items[used[1]].answer);
        results.push(Ask {round_id:round.round_id,case:input.case,ask_idx,used:used.clone(),q1_idx:used[0],q2_idx:used[1],
            correct1:norm(&a1)==norm(e1),correct2:norm(&a2)==norm(e2),answer1:a1,answer2:a2,expected1:e1.clone(),expected2:e2.clone(),
            register_ms,sys_tokens:sys_real,info_tokens,attended_tokens:attended,kv_logical_tokens:base_len+tokens.len()as u32,
            kv_resident_tokens:None,physical_page_drop_applied:false,prompt_tokens:tokens.len()as u32,run});
    }
    build.close();
    Ok(Output {model:model::name(),architecture:model::architecture(),case:input.case,round_id:round.round_id,rs_state_size:model::rs_state_size(),
        mask_scope:"full_attention_layers",recurrent_history_erased:false,physical_page_drop_supported:false,page_size:page,mask_control:input.mask_control,results})
}

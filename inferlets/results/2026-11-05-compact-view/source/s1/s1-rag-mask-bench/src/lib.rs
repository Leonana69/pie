use inferlet::eta::prelude::*;
use plan_bench_common::{Options, RunMetrics, VerifyCall};
use serde::{Deserialize, Serialize};
#[derive(Deserialize)]
struct Task {
    #[serde(default)] replay_calls: Vec<VerifyCall>,
    #[serde(default)] previous: String,
    case: String,
    selected: Vec<usize>,
    dynamic: String,
}
#[derive(Deserialize)]
struct Input {
    #[serde(default)] record_trace: bool,
    #[serde(default)] replay: bool,
    #[serde(default)] assistant_prefix: String,
    #[serde(default)] shared_mask: bool,
    #[serde(default)] speculate: bool,
    #[serde(default = "draft_default")] draft_len: usize,
    strategy: usize,
    repeat: usize,
    system: String,
    header: String,
    examples: Vec<String>,
    tasks: Vec<Task>,
    max_tokens: usize,
}
fn draft_default() -> usize { 8 }
struct Slot {
    start: u32,
    real: u32,
    span: u32,
    tokens: Vec<u32>,
}
#[derive(Serialize)]
struct Row {
    case: String,
    strategy: usize,
    repeat: usize,
    warmup: bool,
    build_ms: f64,
    base_tokens: u32,
    prompt_tokens: usize,
    attended_prompt_tokens: usize,
    #[serde(flatten)]
    run: RunMetrics,
}
#[derive(Serialize)]
struct Output {
    model: String,
    mask_scope: &'static str,
    physical_page_drop: bool,
    recurrent_history_erased: bool,
    results: Vec<Row>,
}
async fn append(
    ws: &WorkingSet,
    pipe: &Pipeline,
    tokens: &[u32],
    at: &mut u32,
    keep: Option<&[bool]>,
    bound: u32,
) -> Result<()> {
    for chunk in tokens.chunks(512) {
        plan_bench_common::feed(ws, pipe, chunk, *at, keep, bound).await?;
        *at += chunk.len() as u32;
    }
    Ok(())
}
#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    if !(1..=6).contains(&input.strategy) || input.tasks.is_empty() || input.max_tokens < 2 {
        return Err("invalid settings".into());
    }
    for task in &input.tasks {
        if task.selected.is_empty() || task.selected.iter().any(|&i| i >= input.examples.len()) {
            return Err("invalid selected indexes".into());
        }
    }
    let marker = "S1_RAG_MESSAGE_BOUNDARY_73f5";
    let mt = model::encode(marker);
    let wrapped = inferlet::chat::user(marker);
    let hits: Vec<_> = wrapped
        .windows(mt.len())
        .enumerate()
        .filter(|(_, w)| *w == mt.as_slice())
        .map(|(i, _)| i)
        .collect();
    if hits.len() != 1 {
        return Err("cannot split user template".into());
    }
    let split = hits[0];
    let mut prefix = inferlet::chat::system(&input.system);
    prefix.extend_from_slice(&wrapped[..split]);
    prefix.extend(model::encode(&input.header));
    let mut suffix = wrapped[split + mt.len()..].to_vec();
    suffix.extend(inferlet::chat::cue_thinking(false));
    suffix.extend(model::encode(&input.assistant_prefix));
    let aligned = matches!(input.strategy, 2 | 3);
    let exclusive = matches!(input.strategy, 3 | 6);
    let masked = matches!(input.strategy, 2 | 3 | 5 | 6);
    let inline = input.strategy == 4;
    let page = model::kv_page_size().max(1);
    let common = prefix.len() as u32;
    let common_span = if aligned {
        common.div_ceil(page) * page
    } else {
        common
    };
    let mut base = common_span;
    let mut slots = Vec::new();
    if !inline {
        for (i, example) in input.examples.iter().enumerate() {
            let text = if i + 1 < input.examples.len() {
                format!("{example}\n\n------------\n")
            } else {
                example.clone()
            };
            let tokens = model::encode(&text);
            let real = tokens.len() as u32;
            let span = if aligned {
                real.div_ceil(page) * page
            } else {
                real
            };
            slots.push(Slot {
                start: base,
                real,
                span,
                tokens,
            });
            base += span;
        }
    }
    let queries: Vec<Vec<u32>> = input
        .tasks
        .iter()
        .map(|task| {
            let mut text = String::new();
            if inline {
                text = task
                    .selected
                    .iter()
                    .map(|&i| input.examples[i].as_str())
                    .collect::<Vec<_>>()
                    .join("\n\n------------\n");
            }
            text.push_str("\n\n");
            text.push_str(&task.dynamic);
            let mut tokens = model::encode(&text);
            tokens.extend_from_slice(&suffix);
            tokens
        })
        .collect();
    let bound =
        base + queries.iter().map(Vec::len).max().unwrap() as u32 + input.max_tokens as u32 + 1;
    let root = WorkingSet::new();
    let build = Pipeline::new();
    let started = inferlet::monotonic_now_ns();
    let mut at = 0;
    append(&root, &build, &prefix, &mut at, None, bound).await?;
    if common_span > at {
        let zeros = vec![0; (common_span - at) as usize];
        append(&root, &build, &zeros, &mut at, None, bound).await?;
    }
    for (index, slot) in slots.iter().enumerate() {
        let keep = if aligned || exclusive {
            let mut k = vec![false; at as usize];
            k[..common as usize].fill(true);
            if !exclusive {
                for previous in &slots[..index] {
                    k[previous.start as usize..(previous.start + previous.real) as usize]
                        .fill(true);
                }
            }
            Some(k)
        } else {
            None
        };
        append(&root, &build, &slot.tokens, &mut at, keep.as_deref(), bound).await?;
        if slot.span > slot.real {
            append(
                &root,
                &build,
                &vec![0; (slot.span - slot.real) as usize],
                &mut at,
                None,
                bound,
            )
            .await?;
        }
    }
    let build_ms = (inferlet::monotonic_now_ns() - started) as f64 / 1e6;
    let mut forks=Vec::new();
    for _ in 0..input.tasks.len()+1 {forks.push(root.fork(&build)?);}
    build.close();
    let mut results = Vec::new();
    let n = input.tasks.len();
    let order = std::iter::once((0, true)).chain((0..n).map(|i| ((i + input.repeat) % n, false)));
    for ((i, warmup), ws) in order.zip(forks) {
        let task = &input.tasks[i];
        let tokens = &queries[i];
        let keep = if masked {
            let mut k = vec![false; base as usize];
            k[..common as usize].fill(true);
            for &j in &task.selected {
                let s = &slots[j];
                k[s.start as usize..(s.start + s.real) as usize].fill(true);
            }
            Some(k)
        } else {
            None
        };
        let attended = keep
            .as_ref()
            .map_or(base as usize, |k| k.iter().filter(|v| **v).count())
            + tokens.len();
        let pipe = Pipeline::new();
        let options = Options {
            record_trace: input.record_trace,
            shared_mask: input.shared_mask,
            max_tokens: input.max_tokens,
            ignore_eos: false,
            prefill_chunk_size: 512,
            previous: model::encode(&task.previous),
            draft_len: input.draft_len,
            match_tokens: 2,
            keep_prefix: keep,
            kv_bound: bound,
        };
        let mut run = if input.replay {
            plan_bench_common::replay(&ws, &pipe, tokens, base, &options, &task.replay_calls).await?
        } else {
            plan_bench_common::generate(&ws, &pipe, tokens, base, &options, input.speculate).await?
        };
        if !input.replay { run.text = format!("{}{}", input.assistant_prefix, run.text); }
        results.push(Row {
            case: task.case.clone(),
            strategy: input.strategy,
            repeat: input.repeat,
            warmup,
            build_ms,
            base_tokens: base,
            prompt_tokens: tokens.len(),
            attended_prompt_tokens: attended,
            run,
        });
    }
    Ok(Output {
        model: model::name(),
        mask_scope: "full_attention_layers",
        physical_page_drop: false,
        recurrent_history_erased: false,
        results,
    })
}

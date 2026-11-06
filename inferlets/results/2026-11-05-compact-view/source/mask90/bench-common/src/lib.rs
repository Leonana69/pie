//! Current-SDK generation primitives: pipelined control and verified prior drafts.
pub mod draft;
use inferlet::eta::prelude::*;
use serde::{Serialize, Deserialize};

#[derive(Clone)]
pub struct Options {
    pub forced_token: Option<u32>,
    pub record_trace: bool,
    pub shared_mask: bool,
    pub max_tokens: usize,
    pub ignore_eos: bool,
    pub prefill_chunk_size: usize,
    pub previous: Vec<u32>,
    pub draft_len: usize,
    pub match_tokens: usize,
    pub keep_prefix: Option<Vec<bool>>,
    pub kv_bound: u32,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct VerifyCall {
    pub input: Vec<i32>,
    pub base: u32,
    pub survivors: u32,
    pub plain: bool,
}
#[derive(Serialize)]
pub struct RunMetrics {
    pub replay: bool,
    pub replay_input_tokens: usize,
    pub verifier_trace: Vec<VerifyCall>,
    pub call_times_ms: Vec<f64>,
    pub text: String,
    pub token_ids: Vec<u32>,
    pub generated_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_after_first_ms: f64,
    pub decode_accounted_tokens: usize,
    pub total_ms: f64,
    pub decode_tokens_per_second: f64,
    pub average_tokens_per_step: f64,
    pub verifier_steps: usize,
    pub draft_rounds: usize,
    pub drafts_proposed: usize,
    pub drafts_accepted: usize,
    pub draft_acceptance_rate: f64,
    pub longest_accepted_draft: usize,
    pub cached_prompt_tokens: u32,
    pub finish_reason: String,
    pub baseline_pipelined: bool,
}
fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}
fn allowed(keep: Option<&[bool]>, row: u32, col: u32) -> bool {
    col <= row && keep.is_none_or(|k| k.get(col as usize).copied().unwrap_or(true))
}

/// Append and freeze a prefix chunk; the final logit prediction is its completion fence.
pub async fn feed(ws: &WorkingSet, pipe: &Pipeline, tokens: &[u32], base: u32, keep: Option<&[bool]>, bound: u32) -> Result<i32> {
    feed_impl(ws, pipe, tokens, base, keep, bound, false).await
}
async fn feed_impl(
    ws: &WorkingSet,
    pipe: &Pipeline,
    tokens: &[u32],
    base: u32,
    keep: Option<&[bool]>,
    bound: u32,
    shared_mask: bool,
) -> Result<i32> {
    if tokens.is_empty() {
        return Err("empty prefix chunk".into());
    }
    let n = tokens.len() as u32;
    let input = Channel::from_iter(tokens.iter().map(|&t| t as i32));
    let lane = Channel::from([0u32, n]);
    let slots = Channel::from_iter(base..base + n);
    let readout = Channel::from([n - 1]);
    let out = Channel::new([1], dtype::i32);
    let fwd = ForwardPass::new();
    fwd.embed(&input, &lane)?;
    fwd.readout(&readout)?;
    attach_mask(&fwd, n, base, keep, bound, shared_mask)?;
    fwd.state(
        &[ws],
        StateGeometry {
            slots: Some(&slots),
            fold: Fold::All,
            ..StateGeometry::default()
        },
    )?;
    fwd.epilogue(move || out.put(reshape(reduce_argmax(intrinsics::output(0, "logits")), [1])));
    fwd.submit(pipe).context("prefix submit")?;
    out.take_host::<i32>().await.context("prefix drain")
}


/// A shared visibility row; runtime applies causal bounds per query row.
fn attach_mask(fwd: &ForwardPass, n: u32, base: u32, keep: Option<&[bool]>, bound: u32, shared: bool) -> Result<()> {
    let Some(keep) = keep else { return Ok(()); };
    if shared {
        let mask = Channel::from_shaped([1, bound],
            (0..bound).map(|c| keep.get(c as usize).copied().unwrap_or(true)).collect::<Vec<bool>>());
        fwd.mask(&mask)?;
    } else {
        let mask = Channel::from_shaped([n, bound],
            (0..n).flat_map(|r| (0..bound).map(move |c| allowed(Some(keep), base+r, c))).collect::<Vec<bool>>());
        fwd.mask(&mask)?;
    }
    Ok(())
}

async fn verify(
    ws: &WorkingSet,
    pipe: &Pipeline,
    input: &[i32],
    base: u32,
    survivors: u32,
    plain: bool,
    o: &Options,
) -> Result<Vec<i32>> {
    let n = input.len() as u32;
    let toks = Channel::from(input);
    let lane = Channel::from([0u32, n]);
    let slots = Channel::from_iter(base..base + n);
    let readout = Channel::from_iter(0..n);
    let fold = Channel::from([survivors]);
    let out = Channel::new([n], dtype::i32);
    let fwd = ForwardPass::new();
    fwd.embed(&toks, &lane)?;
    fwd.readout(&readout)?;
    attach_mask(&fwd, n, base, o.keep_prefix.as_deref(), o.kv_bound, o.shared_mask)?;
    fwd.state(
        &[ws],
        StateGeometry {
            slots: Some(&slots),
            fold: if plain { Fold::All } else { Fold::Count(&fold) },
            ..StateGeometry::default()
        },
    )?;
    fwd.epilogue(move || out.put(reshape(reduce_argmax(intrinsics::output(0, "logits")), [n])));
    fwd.submit(pipe).context("verifier submit")?;
    out.take_host::<Vec<i32>>().await.context("verifier drain")
}

pub async fn generate(
    ws: &WorkingSet,
    pipe: &Pipeline,
    tokens: &[u32],
    base: u32,
    o: &Options,
    speculate: bool,
) -> Result<RunMetrics> {
    if tokens.is_empty() || o.max_tokens == 0 || o.prefill_chunk_size == 0 {
        return Err("prompt, budget and chunk size must be nonzero".into());
    }
    let started = inferlet::monotonic_now_ns();
    let mut first = 0;
    let mut pos = base;
    for chunk in tokens.chunks(o.prefill_chunk_size) {
        first = feed_impl(ws, pipe, chunk, pos, o.keep_prefix.as_deref(), o.kv_bound, o.shared_mask).await?;
        pos += chunk.len() as u32;
    }
    let prefill_ns = inferlet::monotonic_now_ns() - started;
    let cached = ws.cached_tokens();
    let decode_started = inferlet::monotonic_now_ns();
    let stop = inferlet::chat::stop_tokens();
    let is_stop = |t: u32| !o.ignore_eos && stop.contains(&t);
    let mut sampled = vec![first as u32];
    let mut verifier_trace = Vec::new();
    let (mut steps, mut rounds, mut proposed, mut accepted, mut longest) =
        (1usize, 0usize, 0usize, 0usize, 0usize);
    if !is_stop(first as u32) && sampled.len() < o.max_tokens {
        if !speculate {
            let forced = o.forced_token;
            let token_in = Channel::from([forced.map_or(first, |t| t as i32)]);
            let lane = Channel::from([0u32, 1]);
            let token_out = Channel::new([1], dtype::i32).capacity(channel_capacity() as u32);
            let position = Channel::from([pos]);
            let (keep, mask) = match &o.keep_prefix {
                Some(prefix) => {
                    let keep = (0..o.kv_bound)
                        .map(|c| prefix.get(c as usize).copied().unwrap_or(true))
                        .collect::<Vec<bool>>();
                    let mask = (0..o.kv_bound)
                        .map(|c| allowed(Some(prefix), pos, c))
                        .collect::<Vec<bool>>();
                    (
                        Some(Channel::from_shaped([1, o.kv_bound], keep)),
                        Some(Channel::from_shaped([1, o.kv_bound], mask)),
                    )
                }
                None => (None, None),
            };
            let fwd = ForwardPass::new();
            fwd.embed(&token_in, &lane)?;
            if let Some(mask) = &mask {
                fwd.mask(mask)?;
            }
            fwd.state(&[ws], StateGeometry::folding())?;
            let bound = o.kv_bound;
            fwd.epilogue(move || {
                let token = reshape(reduce_argmax(intrinsics::output(0, "logits")), [1]);
                if let Some(t) = forced { token_in.put(&token * 0i32 + t as i32); } else { token_in.put(&token); }
                token_out.put(&token);
                if let (Some(keep), Some(mask)) = (keep, mask) {
                    let next = &position.take() + 1u32;
                    let k = keep.take();
                    mask.put(and(
                        reshape(le(iota(bound), broadcast(&next, [bound])), [1, bound]),
                        &k,
                    ));
                    keep.put(&k);
                    position.put(&next);
                }
            });
            run_ahead(pipe, &fwd, o.max_tokens - 1, async || {
                let t = token_out.take_host::<i32>().await? as u32;
                sampled.push(t);
                steps += 1;
                Ok(if is_stop(t) {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                })
            })
            .await?;
        } else {
            let mut anchor = first;
            let mut survivors = 0;

            while sampled.len() < o.max_tokens {
                let remaining = o.max_tokens - sampled.len();
                let drafts = draft::continuation(
                    &o.previous,
                    &sampled,
                    o.match_tokens,
                    o.draft_len.min(remaining.saturating_sub(1)),
                );
                let mut inputs = vec![anchor];
                inputs.extend(drafts.iter().map(|&t| t as i32));
                let truth = verify(ws, pipe, &inputs, pos, survivors, drafts.is_empty(), o).await?;
                if o.record_trace { verifier_trace.push(VerifyCall { input: inputs.clone(), base: pos, survivors, plain: drafts.is_empty() }); }
                steps += 1;
                let kept = draft::accepted_prefix(&drafts, &truth);
                if !drafts.is_empty() {
                    rounds += 1;
                    proposed += drafts.len();
                    accepted += kept;
                    longest = longest.max(kept);
                }
                let next = truth[kept];
                let mut done = false;
                for token in drafts[..kept]
                    .iter()
                    .copied()
                    .chain(std::iter::once(next as u32))
                {
                    sampled.push(token);
                    if is_stop(token) || sampled.len() == o.max_tokens {
                        done = true;
                        break;
                    }
                }
                if done {
                    break;
                }
                if drafts.is_empty() {
                    pos += 1;
                    survivors = 0;
                } else {
                    survivors = kept as u32 + 1;
                    pos += survivors;
                }
                anchor = next;
            }
        }
    }
    let decode_ns = inferlet::monotonic_now_ns() - decode_started;
    pipe.close();
    let ended = sampled.last().copied().is_some_and(is_stop);
    let visible = if ended {
        &sampled[..sampled.len() - 1]
    } else {
        &sampled[..]
    };
    let counted = sampled.len().saturating_sub(1);
    Ok(RunMetrics {
        replay: false, replay_input_tokens: 0, verifier_trace, call_times_ms: Vec::new(),
        text: model::decode(visible)?,
        token_ids: sampled.clone(),
        generated_tokens: visible.len(),
        completion_tokens: sampled.len(),
        prefill_ms: ms(prefill_ns),
        decode_ms: ms(decode_ns),
        decode_after_first_ms: ms(decode_ns),
        decode_accounted_tokens: counted,
        total_ms: ms(prefill_ns + decode_ns),
        decode_tokens_per_second: counted as f64 / (decode_ns as f64 / 1e9).max(1e-9),
        average_tokens_per_step: sampled.len() as f64 / steps.max(1) as f64,
        verifier_steps: steps,
        draft_rounds: rounds,
        drafts_proposed: proposed,
        drafts_accepted: accepted,
        draft_acceptance_rate: accepted as f64 / proposed.max(1) as f64,
        longest_accepted_draft: longest,
        cached_prompt_tokens: cached,
        finish_reason: if ended { "stop" } else { "length" }.into(),
        baseline_pipelined: !speculate,
    })
}

/// Teacher-forced replay of an actual verifier schedule. Predictions are drained
/// but cannot change later inputs, commits or positions. Not generation throughput.
pub async fn replay(ws: &WorkingSet, pipe: &Pipeline, tokens: &[u32], base: u32,
                    o: &Options, calls: &[VerifyCall]) -> Result<RunMetrics> {
    if calls.is_empty() || calls[0].base != base + tokens.len() as u32 {
        return Err("replay trace has wrong query boundary".into());
    }
    let started = inferlet::monotonic_now_ns();
    let mut pos = base;
    for chunk in tokens.chunks(o.prefill_chunk_size) {
        feed_impl(ws, pipe, chunk, pos, o.keep_prefix.as_deref(), o.kv_bound, o.shared_mask).await?;
        pos += chunk.len() as u32;
    }
    let prefill_ns = inferlet::monotonic_now_ns() - started;
    let cached = ws.cached_tokens();
    let mut times = Vec::with_capacity(calls.len());
    let decode_started = inferlet::monotonic_now_ns();
    for c in calls {
        let t = inferlet::monotonic_now_ns();
        verify(ws, pipe, &c.input, c.base, c.survivors, c.plain, o).await?;
        times.push(ms(inferlet::monotonic_now_ns() - t));
    }
    let decode_ns = inferlet::monotonic_now_ns() - decode_started;
    pipe.close();
    let rows = calls.iter().map(|c| c.input.len()).sum::<usize>();
    Ok(RunMetrics {
        replay: true, replay_input_tokens: rows, verifier_trace: calls.to_vec(), call_times_ms: times,
        text: String::new(), token_ids: Vec::new(), generated_tokens: 0, completion_tokens: 0,
        prefill_ms: ms(prefill_ns), decode_ms: ms(decode_ns), decode_after_first_ms: ms(decode_ns),
        decode_accounted_tokens: 0, total_ms: ms(prefill_ns + decode_ns), decode_tokens_per_second: 0.0,
        average_tokens_per_step: 0.0, verifier_steps: calls.len(), draft_rounds: 0,
        drafts_proposed: 0, drafts_accepted: 0, draft_acceptance_rate: 0.0,
        longest_accepted_draft: 0, cached_prompt_tokens: cached, finish_reason: "replay".into(),
        baseline_pipelined: false,
    })
}

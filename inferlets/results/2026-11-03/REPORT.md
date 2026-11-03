# S1 robot-plan benchmark — 2026-11-03

Dataset confirmed by the user: `/workspace/pie-runpod-setup/dataset/s1_rag`. Ten tasks, three measured repetitions, concurrency **1**. Qwen/Qwen3.8-27B-FP8 on one H200; PIE e988e613 plus the FP8 importer fix, BF16 activations/KV. Thinking disabled, greedy decoding, 1024-token cap.

## Prior-plan comparison

|Mode|Prefill tok/s|TTFT ms|Decode tok/s|End-to-end output tok/s|
|---|---:|---:|---:|---:|
|baseline|10861.8|665.6|86.1|54.6|
|speculated|10840.7|666.9|112.5|64.0|

Decode gain: **30.6%**. End-to-end throughput gain: **17.1%**. Exact paired token IDs: **30/30**. Draft length 8, suffix match length 2. Accepted 1272/1638 draft tokens (77.7%).

Each prior is the first JSON queue in the top-ranked retrieved example; it is independent of the measured output and never appended to the target prompt. Baseline uses the pipelined device loop. End-to-end throughput includes prefill and external invocation overhead.

## Cache and mask comparison

|Strategy|Plans|Build ms / 10 plans|Query prefill tok/s|Query TTFT ms|Decode tok/s|Output tok/s incl. build|
|---|---:|---:|---:|---:|---:|---:|
|1: All cached|30|1307.7|5675.5|138.1|83.5|68.8|
|2: Aligned cascade mask|30|4306.6|2028.5|386.4|83.8|51.0|
|3: Aligned exclusive mask|30|4261.7|1993.6|393.2|84.2|51.2|
|4: Selected examples inline|30|533.6|6927.4|201.1|85.8|71.0|
|5: Contiguous cascade mask|30|1290.4|2044.5|383.4|84.1|59.4|
|6: Contiguous exclusive mask|30|3587.1|1972.1|397.5|84.3|52.6|

Contiguous cascade mask vs all cached: decode +0.8%; throughput including amortized build -13.7%.

Structurally parseable queue: 180/180 measured outputs; length capped: 0. This is a structural check, not semantic plan validation.

Mask build cost is charged once per ten measured plans. Mask total throughput includes internal generation plus amortized cache build, excluding discarded warmup and external invocation overhead. It is not the same denominator as the prior-plan wall throughput. Cached cases include all 27 examples; inline includes retrieved examples only. Separators, order, positions and padding can change outputs. Gains from the two experiments must not be multiplied.

## Scope and validation

Masks apply to full-attention layers only. Qwen3.8 recurrent history persists; exclusive masks do not provide full document isolation. The current SDK has no physical page-drop API: aligned cases retain alignment but do not reclaim pages. Padding also enters recurrent state. Physical residency is unknown.

Prefill/TTFT includes the first prediction. Decode excludes it and counts the EOS step. Query TTFT excludes cache registration, which is shown separately. Tokenization/text decoding are outside the internal generation timers. The report is an intra-PIE comparison; vLLM was not rerun.

Validation: both active benchmark inferlets compile; six draft-matching unit tests pass; accepted/rejected draft controls preserve token IDs; all-visible and disabled mask controls preserve causal baseline outputs. Cache forks are made before closing the cache-build pipeline, following the current SDK example.

The original fork branch histories are preserved by migration merges onto the tested runtime. The main prior-plan benchmark, QA mask benchmark and S1 mask benchmark are ported. Historical HTTP service inferlets remain available for reference and are not yet migrated.

Earlier concurrency experiments are retained locally for audit but excluded from this requested concurrency-1 report.

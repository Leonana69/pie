# Selective-mask block skipping on S1

Qwen3.8-27B-FP8, H200, BF16 KV, concurrency 1; ten S1 robot tasks × three repetitions. Same saved WASM, model artifact, server configuration and warmup procedure. Original server measured first, modified server second.

|Server|Case|Build ms|Query TTFT ms|Prefill tok/s|Decode tok/s|Output tok/s incl. build|
|---|---|---:|---:|---:|---:|---:|
|dense|1|1294.0|138.0|5680.8|83.5|68.8|
|dense|5|1288.7|380.8|2058.7|84.1|59.4|
|sparse|1|1289.7|138.2|5670.5|83.5|68.8|
|sparse|5|1303.5|385.3|2034.6|84.2|59.3|

For selective masking (case 5): query TTFT +1.18%; decode throughput +0.15%; throughput including cache build -0.25%.

Token identity against original masked execution:

```json
[
  {
    "strategy": 1,
    "pairs": 30,
    "identical_token_ids": 30,
    "mismatch_cases": []
  },
  {
    "strategy": 5,
    "pairs": 30,
    "identical_token_ids": 30,
    "mismatch_cases": []
  }
]
```

The patch scans existing packed mask bits before a paged FA2 split-KV work item loads Q/K/V. Fully excluded blocks publish zero output and negative-infinite LSE, then return before QK/PV. The first KV chunk retains the normal path for sink handling. Partially selected blocks and unsplit work items use the original kernel. This is scheduled-block skipping, not a compact selected-page API. It preserves logical positions and stored KV.

Dense mask construction and packing remain, including their cost in prefill/TTFT. Recurrent layers and feed-forward work are unchanged. This does not erase previously incorporated recurrent history. Case 1 is all-visible cached attention, a control; case 5 caches all examples and selects relevant examples through its custom mask.

Tests compare CUDA output to CPU softmax with 24 query heads/4 KV heads, 256 dimensions, reversed page tables, per-row masks, unaligned visible ranges and decode/prefill lengths. Excluded interior V blocks contain NaNs: finite outputs check that they are bypassed. Existing masked/biased BF16/FP8-pool tests also run.

Timing: query TTFT includes first prediction, excludes cache build. Decode excludes first token, includes EOS. Total throughput charges cache build once per ten plans and excludes external invocation overhead.

Per-repetition selective-mask decode throughput:
- dense: 84.055 tok/s, 84.068 tok/s, 84.119 tok/s
- sparse: 84.189 tok/s, 84.176 tok/s, 84.258 tok/s

Result: no meaningful S1 throughput improvement. This prototype establishes correctness of skipping fully excluded scheduled blocks; it is not an optimized compact-block selection implementation. In particular, mixed visible/hidden chunks are still processed in full. Dense mask construction is unchanged. The measurements do not isolate the GPU attention time.

Compute Sanitizer memcheck passed with zero memory errors using `--report-api-errors no`. The initial run reported three expected `cuFuncGetParamInfo` invalid-value responses: PIE intentionally queries past the last parameter to terminate enumeration (kernels-cuda/src/jit/cache.rs:137). Both logs are retained.

# S1 selective masking with 64-token KV tiles

Model: Qwen/Qwen3.8-27B-FP8 (revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a). GPU: H200; BF16 KV; concurrency 1. Ten TypeGo/S1 robot tasks, three measured repetitions per strategy after warmup. Same saved WASM, model artifact and server configuration. Original and earlier chunk-skip results were collected earlier on the same pod; the 64-token results are a new run.

The implementation demonstrably skips hidden KV tiles, but no reproducible end-to-end speedup was established. The final three-repeat run measured selective TTFT 398.8 ms versus 380.8 ms original, decode 84.22 versus 84.08 tok/s, and output throughput including cache build 59.38 versus 59.43 tok/s. An earlier three-repeat run reached 366.2 ms TTFT, which did not reproduce.

## Behavior

All 27 examples are prefilled into the cache. During each real request, case 5 selects the related examples. A 64-token tile is skipped only when every key is excluded for every query row represented by its CUDA work item. Mixed tiles retain element-wise masking. Skipped tiles bypass K/V loads and QK/PV matrix products; absolute token positions are preserved. The first tile of the first split remains on the normal path for attention-sink handling. Split boundaries are aligned to 64 tokens when the page size permits this. The fine-grained path applies to custom-mask paged FA2 instantiations with CTA_TILE_KV=64; other instantiations retain the earlier whole-split skip.

## Timing

Case 1 = cached all-visible control. Case 5 = cached selective masking. TTFT includes mask construction/packing, query prefill and first prediction; excludes initial cache build. Prefill tok/s counts newly submitted query tokens divided by that TTFT. Decode excludes the first token and includes EOS. End-to-end throughput charges one cache build per ten plans, excluding external invocation overhead.

| Runtime | Case | Cache build ms | Query TTFT ms | Prefill tok/s | Decode tok/s | Output tok/s incl. cache build |
|---|---|---:|---:|---:|---:|---:|
| original | 1 | 1294.0 | 138.0 | 5680.8 | 83.48 | 68.83 |
| original | 5 | 1288.7 | 380.8 | 2058.7 | 84.08 | 59.43 |
| chunk_skip | 1 | 1289.7 | 138.2 | 5670.5 | 83.47 | 68.84 |
| chunk_skip | 5 | 1303.5 | 385.3 | 2034.6 | 84.21 | 59.28 |
| first_tile64 | 1 | 1294.2 | 138.2 | 5671.4 | 83.47 | 68.81 |
| first_tile64 | 5 | 1296.5 | 366.2 | 2140.4 | 84.41 | 60.65 |
| tile64 | 1 | 1325.0 | 138.6 | 5656.4 | 83.45 | 68.64 |
| tile64 | 5 | 1311.1 | 398.8 | 1965.7 | 84.22 | 59.38 |

Selective case 5 versus original: TTFT +4.73%; decode +0.17%; output throughput including cache build -0.08%.

Per-repetition selective results:

| Runtime | Repeat | TTFT ms | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| original | 0 | 394.7 | 1986.0 | 84.06 |
| original | 1 | 374.1 | 2095.3 | 84.07 |
| original | 2 | 373.5 | 2098.8 | 84.12 |
| chunk_skip | 0 | 402.2 | 1948.9 | 84.19 |
| chunk_skip | 1 | 396.3 | 1978.2 | 84.18 |
| chunk_skip | 2 | 357.3 | 2193.8 | 84.26 |
| first_tile64 | 0 | 370.6 | 2115.0 | 84.37 |
| first_tile64 | 1 | 363.1 | 2158.9 | 84.44 |
| first_tile64 | 2 | 365.0 | 2147.9 | 84.42 |
| tile64 | 0 | 377.8 | 2074.8 | 84.26 |
| tile64 | 1 | 416.6 | 1881.8 | 84.21 |
| tile64 | 2 | 402.0 | 1950.2 | 84.20 |

## GPU evidence and correctness

A separate, untimed audit used the first S1 task (strict_turn_bark), with four output tokens, once warmup and once measured. GPU counters printed only for the first query tile and first KV head of each attention launch. Counts below are that sample, not counts for every query/head or every dataset task. Audit logging was disabled by restarting the server before all timed runs.

```json
{
  "prefill": {
    "records": 96,
    "total": 12576,
    "skipped": 5536,
    "skipped_percent": 44.020356234096695
  },
  "decode": {
    "records": 4800,
    "total": 19104,
    "skipped": 7680,
    "skipped_percent": 40.20100502512563
  }
}
```

Output token IDs compared against original execution:

```json
[
  {
    "server": "chunk_skip",
    "strategy": 1,
    "pairs": 30,
    "identical": 30,
    "mismatch": []
  },
  {
    "server": "chunk_skip",
    "strategy": 5,
    "pairs": 30,
    "identical": 30,
    "mismatch": []
  },
  {
    "server": "tile64",
    "strategy": 1,
    "pairs": 30,
    "identical": 30,
    "mismatch": []
  },
  {
    "server": "tile64",
    "strategy": 5,
    "pairs": 30,
    "identical": 9,
    "mismatch": [
      [
        0,
        5,
        "strict_turn_bark"
      ],
      [
        0,
        5,
        "weather_report"
      ],
      [
        0,
        5,
        "open_greet_calm"
      ],
      [
        0,
        5,
        "photo_of_chair"
      ],
      [
        0,
        5,
        "patrol_room"
      ],
      [
        0,
        5,
        "memory_waypoints_visited"
      ],
      [
        0,
        5,
        "follow_me"
      ],
      [
        1,
        5,
        "weather_report"
      ],
      [
        1,
        5,
        "open_greet_calm"
      ],
      [
        1,
        5,
        "photo_of_chair"
      ],
      [
        1,
        5,
        "patrol_room"
      ],
      [
        1,
        5,
        "memory_waypoints_visited"
      ],
      [
        1,
        5,
        "follow_me"
      ],
      [
        1,
        5,
        "strict_turn_bark"
      ],
      [
        2,
        5,
        "weather_report"
      ],
      [
        2,
        5,
        "open_greet_calm"
      ],
      [
        2,
        5,
        "photo_of_chair"
      ],
      [
        2,
        5,
        "patrol_room"
      ],
      [
        2,
        5,
        "memory_waypoints_visited"
      ],
      [
        2,
        5,
        "follow_me"
      ],
      [
        2,
        5,
        "strict_turn_bark"
      ]
    ]
  }
]
```

CUDA correctness tests compare against CPU softmax at 24 query heads, four KV heads, head dimension 256, reversed pages, row-dependent masks, and decode/prefill shapes. Hidden V regions contain NaNs, including an individual 64-token tile next to a partially visible interval; finite correct outputs verify those values are bypassed. The existing FP8 KV-pool masked/biased test also passed. Compute Sanitizer memcheck reported zero errors; API-error reporting was disabled because the JIT intentionally probes cuFuncGetParamInfo until CUDA returns INVALID_VALUE.

## Limits and interpretation

The first optimized run (`first_tile64`) and the final repeat (`tile64`) are both reported to expose timing variability; do not interpret the best run as a reproducible speedup. Skipping KV work does not remove the dense per-query mask construction/packing cost, mask-bit scans, synchronization, feed-forward work, or linear/recurrent layers. Qwen3.8 has 16 full-attention layers among its 64 layers. Cached examples already avoid repeated projection/feed-forward work. Thus the skipped attention-tile percentage is not an expected whole-model throughput percentage. This implementation still scans mask bits inside each attention work item; a precomputed compact block list would avoid repeated scans and is a further optimization, not implemented here.

Masks apply to full-attention layers. They do not erase unrelated examples from recurrent state or physically release their cached pages. Token identity in these tests does not establish all model/kernel combinations are correct. This is an experimental CUDA branch; ROCm is unchanged.

## Diagnostics and output differences

`PIE_MASK_TILE_AUDIT=1` enables GPU tile counts (slow; never use for timing). The separate diagnostic build (`diagnostic-gate.patch`) supports `PIE_DISABLE_MASK_TILE_SKIP=1`, which disables both skip paths while retaining aligned splits. It was used to isolate output differences. The runtime gate is absent from the final implementation. The first optimized timing run was faster than subsequent runs; the later optimized repeat did not reproduce that lower TTFT, so the difference cannot confidently be attributed to the diagnostic gate. Its timings are not directly interchangeable with the optimized build. Restart after changing audit settings.

Robot-action JSON equality versus original:

```json
{
  "1": {
    "total": 30,
    "same_json": 30,
    "different_cases": []
  },
  "5": {
    "total": 30,
    "same_json": 30,
    "different_cases": []
  }
}
```

Aligned dense numerical control (one diagnostic repetition, ten plans; separate warmup). The diagnostic variant and optimized variant matched token-for-token; this supports split alignment, rather than omitted visible keys, as the cause of original-versus-new wording differences. This control includes the diagnostic gate and is not a clean estimate of isolated skip speedup:

```json
{
  "pairs": 10,
  "identical_token_ids": 10,
  "mismatches": [],
  "aligned_dense_summary": [
    {
      "strategy": 5,
      "plans": 10,
      "decode_tok_s": 84.28307832328993,
      "prefill_tok_s": 1960.4401469779116,
      "mean_prefill_ms": 399.8591853,
      "mean_build_ms": 1324.847378,
      "mean_decode_ms": 1225.6315509,
      "total_tok_s_including_build": 59.32961041980953,
      "mean_attended_tokens": 7233.8,
      "mean_base_tokens": 11879.0,
      "capped": 0
    }
  ],
  "same_binary_diagnostic_pairs": 30,
  "same_binary_diagnostic_identical_token_ids": 30
}
```

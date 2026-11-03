# Prior-plan speculative decoding — PIE 0.6

This port uses the tested upstream e988e613552865437c505cd6ffe775b24806b19e
runtime plus the Qwen3.8 block-FP8 importer fix. The original branch history
is preserved as the second parent of the migration merge.

Build from the repository root:

```sh
cargo +nightly-2026-10-18 build --manifest-path inferlets/prior-plan-spec/Cargo.toml --target wasm32-wasip3 --release
pip install ./packages/python/client
python inferlets/prior-plan-spec/run.py --wasm inferlets/prior-plan-spec/target/wasm32-wasip3/release/prior_plan_spec.wasm --output /tmp/prior-plan-spec-results --dataset /path/to/s1_rag --server ws://127.0.0.1:18091 --repeats 3 --concurrency 1 4 8
```

The server must already be running with the intended model. Install the pinned
nightly's wasm32-wasip3 target first. CARGO_TARGET_DIR overrides the artifact path.
The runner discards warmups, rotates execution order, retains token IDs and raw
metrics, and saves summary.json. Concurrency counts independent invocations;
a final incomplete wave can contain fewer requests. Do not compare wall throughput
across datasets with different wave sizes.

Prefill/TTFT runs from prompt submission through the first prediction. Decode
excludes that first token and counts EOS when produced. Prefill tokens/s and decode
tokens/s are separate. Wall throughput includes invocation overhead. These are
inferlet timings, not streaming HTTP client TTFT measurements.

The previous plan is the first JSON queue from the top-ranked retrieved example.
It supplies draft tokens only and is never appended to the target prompt. This is
a proxy for a previous similar-request plan. The baseline uses PIE's pipelined
device loop; the speculative path follows the current built-in verification and
state-folding pattern. Every proposed token is verified. Exact paired token IDs
must match before a measured gain can be described as lossless; wide FP8 passes
can produce different greedy choices. The runner reports all mismatches.

The other inferlets retained in this branch (mask-serving, openai-spec-service,
openai-plan-mask-service) are historical implementations for the old SDK. Their
HTTP service migration is outside this benchmark port; their old build commands
are not supported by PIE 0.6. Use prior-plan-spec/run.py for this version.

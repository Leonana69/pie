# Document-cache attention masks — PIE 0.6

This port uses the tested upstream e988e613552865437c505cd6ffe775b24806b19e
runtime plus the Qwen3.8 block-FP8 importer fix. The original branch history
is preserved as the second parent of the migration merge.

Build from the repository root:

```sh
cargo +nightly-2026-10-18 build --manifest-path inferlets/qa-mask-bench/Cargo.toml --target wasm32-wasip3 --release
pip install ./packages/python/client
python inferlets/qa-mask-bench/run.py --wasm inferlets/qa-mask-bench/target/wasm32-wasip3/release/qa_mask_bench.wasm --output /tmp/qa-mask-bench-results --rounds-json inferlets/qa-mask-bench/rounds.json --server ws://127.0.0.1:18091 --repeats 3 --concurrency 1 4 8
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

Cases: 1 = all cached, contiguous cascade; 2 = page-aligned cascade mask;
3 = page-aligned exclusive mask; 4 = system cached, selected documents inline;
5 = contiguous cascade mask; 6 = contiguous exclusive mask.

PIE 0.6 exposes attention masks but no explicit page-drop operation. Cases 2/3
therefore retain their alignment/mask layout but do not drop physical pages.
Physical residency is reported as null, never inferred from attended tokens.
On Qwen3.8, masks affect full-attention layers only; recurrent history is not
erased. Exclusive masks are not complete document isolation on this hybrid model.
Registration builds the reusable cache once per round; the evaluator amortizes
that cost across its asks. Accuracy is reported alongside speed.

mask_control=all_visible and mask_control=disabled are causal-identity controls
for cases 1/5. Older results*.jsonl, report.md and eval.pdf files are historical;
new runs belong in a fresh output directory and use the current JSON schema.

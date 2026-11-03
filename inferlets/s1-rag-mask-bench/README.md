# S1 robot-plan cache and mask benchmark

Port of the local S1 RAG experiment to PIE 0.6. The dataset is supplied externally
with `--dataset`; on the benchmark pod it lives at
`/workspace/pie-runpod-setup/dataset/s1_rag`.

```sh
cargo +nightly-2026-10-18 build --manifest-path inferlets/s1-rag-mask-bench/Cargo.toml --target wasm32-wasip3 --release
pip install ./packages/python/client
python inferlets/s1-rag-mask-bench/run.py --dataset /path/to/s1_rag --wasm inferlets/s1-rag-mask-bench/target/wasm32-wasip3/release/s1_rag_mask_bench.wasm --output /tmp/s1-mask-results --repeats 3
```

Uses concurrency 1, a 1024-token cap, greedy decoding and disabled thinking.
Validates the ten supplied prompt compositions and catalog index/ID mappings.
One common cache per strategy/repetition is reused for ten tasks. All six
strategies get a full discarded warmup invocation; each measured invocation
also starts with a discarded warmup plan. Strategy/task order rotates.

1. All 27 examples cached, contiguous cascade.
2. Page-aligned cascade mask selecting retrieved examples.
3. Page-aligned exclusive mask selecting retrieved examples.
4. Common prefix cached; retrieved examples inline in retrieval order.
5. Contiguous cascade mask selecting retrieved examples.
6. Contiguous exclusive mask selecting retrieved examples.

The system is one message. Format examples, the task catalog and dynamic context
share one user message. The format examples always remain visible. Cached
catalog segments retain separators and catalog order, so their positions and
outputs may differ from the inline prompt. Text is independently tokenized at
cache boundaries. Compare this mask experiment within its own baseline, not by
multiplying its gains with the separate prior-plan experiment.

Masks affect full-attention layers only; Qwen3.8 recurrent history persists.
The SDK has no physical page-drop operation. Aligned cases retain padding,
which enters recurrent state, but claim no page reclamation or full isolation.

Cache build, dynamic prefill/TTFT, and decode have separate timers. Decode
excludes the first sampled token and counts the stop-token step. Summary total
tokens/s charges cache build once per ten measured plans, excluding discarded
warmup generation and external invocation overhead. Raw text/token IDs are
retained; a parsed queue is a structural check, not a robot-action safety or
semantic correctness evaluation.

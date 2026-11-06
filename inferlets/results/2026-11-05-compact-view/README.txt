Compact visible-KV attention: implementation and measurement bundle

Branch: feat/compact-visible-kv-bench
Implementation commit: eb38b0763
Base: 47b511e29a218631dc331a359e303c956924018f

Result
Qwen3.8-27B FP8, BF16 KV, one H200, concurrency 1; cache construction excluded.
The initial run and two subsequent comparisons show a stable attention-kernel
benefit but a small, variable full-model benefit. Each comparison includes
three measured repetitions following warmup.

                                        Initial      Repeat 1     Repeat 2
Masked attention latency reduction       29.24%        28.56%       28.33%
10K / 9K-masked decode speed gain          1.46%         1.00%        0.62%
Unmasked-control-normalized decode gain   0.66%         1.03%        1.41%
S1 mask-only decode speed gain            1.00%         0.60%        0.33%
S1 mask-only prefill speed gain           1.77%         0.87%       -0.59%

The last two comparisons reversed order: baseline/compact then compact/baseline.
Normalization is a diagnostic, not a confidence interval. Prefill has no
consistent gain. All 30 S1 mask-only outputs match within each comparison and
pass the frozen rubric. Ten unique scenarios repeated three times are not
thirty independent tasks. Full-model synthetic argmax outputs are not bitwise
identical; read initial/REPORT.txt for the numerical limitations. Prior-plan
ablations are in the initial run; the repeat study only reruns neither/mask-only.

Implementation
PIE_COMPACT_VIEW=1 enables GPU compaction of original KV page IDs and visibility
bits, then attention over retained pages with fewer live split-KV reductions.
K/V tensors, RoPE positions and recurrent history are preserved. Metadata is
rebuilt per forward plan, not cached across requests; that cost is timed.
Single-row, single-request, page-16, BF16 full-width head-128/256 attention uses
the fast path when eligible. Unsupported cases fall back. PIE_COMPACT_MASK is
a separate inherited shared-mask experiment and is set to 0 in these tests.
See crates/kernels-cuda/src/attn/compact_view.rs and its CUDA kernel.

Contents
- initial/REPORT.txt: detailed implementation, method, initial ablation, limits.
- repeats/REPORT.txt: two additional paired comparisons and their limitations.
- initial/ and repeats/: raw inputs, generated token IDs/text, aggregate results,
  frozen rubric results, microbenchmark logs, build/test log and provenance.
- harness/: portable runners using the exact frozen payloads; offline evaluator.
- wasm/: exact measured inferlet binaries, small enough to version with results.
- source/: corresponding benchmark sources and lockfiles; inferlet dependency
  paths made relative. Separate common libraries preserve their distinct logic.
- original-scripts/: unchanged pod-specific launch scripts for audit ONLY.
- bundle-sha256.json: integrity manifest for the packaged files.

Historical reports/manifests intentionally retain their original absolute paths
and hashes, including references to files not shipped (native binary, models,
old control or aborted runs). Use this file and harness/ for portable reruns.
Only final initial control/compact and the two final repeat pairs are packaged.
No native server binary, model weights, credentials, or obsolete runs are shipped.

Rerun (from repository root, with your CUDA/Rust environment configured)
1. Build the native server:
   cargo +1.98.1 build -p pie --release --features cuda --bin pie
   Install the Python client into a virtual environment:
   pip install -e packages/python/client

2. Supply your model config and start the baseline in a separate terminal:
   PIE_COMPACT_MASK=0 PIE_COMPACT_VIEW=0 target/release/pie --config /path/to/pie-config.toml serve
   This experiment used an FP8 .zt checkpoint, BF16 activations/KV, max_model_len
   32768 and max_forward_tokens 8192, on cuda:0. The runner connects to port 18091;
   use --url if your server listens elsewhere. Model name was default.

3. Run on the warm reusable cache (construction timed separately, excluded from
   headline results). Set a convenient shell variable:
   bench_dir=inferlets/results/2026-11-05-compact-view
   python "$bench_dir/harness/run-mask90.py" --output /tmp/pie-result/control/mask90
   python "$bench_dir/harness/run-s1.py" --output /tmp/pie-result/control/json-only --modes neither mask_only --repeats 3
   python "$bench_dir/harness/evaluate.py" /tmp/pie-result/control/json-only
   Use --modes neither mask_only prior_only both for the initial four-way ablation.

4. Stop that server, restart the SAME binary/config with PIE_COMPACT_VIEW=1 and
   PIE_COMPACT_MASK=0, and rerun with /tmp/pie-result/compact/... output paths.
   Output directories must be new. Repeat a second pair in reversed order.
   Runners do not manage server processes or stop any existing service.

5. GPU correctness tests:
   PIE_COMPACT_VIEW=1 cargo +1.98.1 test -p kernels-cuda --release --features cuda --test kernels_cuda -- attn::fa2_skip --nocapture --test-threads=1
   Isolated attention timing: run once with each flag value (0 and 1):
   PIE_COMPACT_VIEW=1 cargo +1.98.1 test -p kernels-cuda --release --features cuda --test kernels_cuda -- compact_view_latency --ignored --nocapture --test-threads=1
   Run microbenchmarks with the model server stopped to isolate GPU activity.

6. Recompute the archived comparisons without a GPU:
   python "$bench_dir/initial/analyze.py"
   python "$bench_dir/repeats/analyze.py"
   These write deterministic comparison.json beside their archived inputs.
   For new fixed-input runs, aggregate decode speed as 1000*sum(decode tokens)/
   sum(decode_ms), excluding warmup. S1 runners write summary.json directly.

Optional inferlet rebuild (exact recorded .wasm files are already supplied):
   cargo +nightly-2026-10-18 build --manifest-path "$bench_dir/source/mask90/mask90/Cargo.toml" --target wasm32-wasip3 --release
   cargo +nightly-2026-10-18 build --manifest-path "$bench_dir/source/s1/s1-rag-mask-bench/Cargo.toml" --target wasm32-wasip3 --release
The original WASM was built against the earlier sparse64 inferlet checkout.
Source manifests now reference this branch's inferlet crate; a rebuild is not
claimed byte-identical. Use the supplied measured WASM for exact input-program
provenance. No new performance claims are made for rebuilt binaries.

Packaging checks
The original implementation passed GPU reference, hidden-page poison, partial-
page and changing-mask graph-replay tests (3 passed). Packaging is validated by
Python syntax/CLI checks, exact frozen-payload comparisons, regenerated aggregate
comparisons and offline rubric checks against the archived results. The server
remains on the previously restored version; this branch is not deployed.

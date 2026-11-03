# Migration to the tested FP8 runtime

The runtime tree is upstream e988e613552865437c505cd6ffe775b24806b19e plus
the block-FP8 importer fix. Upstream and the original fork have unrelated Git
roots. This migration uses a two-parent merge: the tested runtime is the first
parent, the original feature branch is the second. Feature sources were ported
explicitly to the new SDK. Thus updating the original branch is a fast-forward
and retains its old history without reviving obsolete runtime files.

The active ports are prior-plan-spec (on its branch) and qa-mask-bench (on its
branch), sharing bench-common generation primitives. They use wasm32-wasip3,
nightly-2026-10-18 and the current Python client. Other restored inferlets are
historical SDK implementations, retained for reference, not migrated services.

Metrics and reproducible runner commands are documented in each active inferlet.
The prior-plan baseline uses run_ahead; verification follows the built-in
speculative implementation, including explicit slots and accepted-state folding.
The mask port records attention visibility separately from physical residency;
page dropping is not available in this SDK. Qwen3.8 recurrent history persists.

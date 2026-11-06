#!/bin/bash
set -euo pipefail
export RUSTUP_HOME=/tmp/pie-feature-update-20261103/rustup
export CARGO_HOME=/tmp/pie-feature-update-20261103/cargo
export CARGO_TARGET_DIR=/tmp/pie-feature-update-20261103/native-target
export PIE_BUILTINS_TARGET_DIR=/tmp/pie-feature-update-20261103/builtins-target
export PATH="$CARGO_HOME/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH=/tmp/pie-feature-update-20261103/cuda13-lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/tmp/pie-feature-update-20261103/cuda13-lib:${LIBRARY_PATH:-}
export CARGO_BUILD_JOBS=8
export PIE_COMPACT_VIEW="${1:-0}"
cd /tmp/pie-compact-view-20261105
cargo +1.98.1 test -p kernels-cuda --release --features cuda --test kernels_cuda --offline -- compact_view_latency --ignored --nocapture --test-threads=1

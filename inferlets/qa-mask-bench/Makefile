HERE := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
OUTPUT ?= /tmp/qa-mask-results
WASM ?= $(HERE)/target/wasm32-wasip3/release/qa_mask_bench.wasm
.PHONY: build run eval
build:
	cargo +nightly-2026-10-18 build --manifest-path $(HERE)/Cargo.toml --target wasm32-wasip3 --release
run:
	python $(HERE)/run.py --wasm $(WASM) --output $(OUTPUT)
eval:
	python $(HERE)/eval.py $(OUTPUT)

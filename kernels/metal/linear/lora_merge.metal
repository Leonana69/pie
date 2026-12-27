#include <metal_stdlib>

using namespace metal;

// One weight with every LoRA of a merge added: `out = base + b x a`, `a`
// `[rank, in]` (its rows padded to `stride`, a multiple of 4), `b`
// `[out, rank]`, the LoRAs' ranks one after another and their strengths in
// `b`. The sum is taken in f32 and rounded to the weight's element once,
// however many there are. A thread a run of 4 columns of a row.
template <typename T>
[[kernel]] void lora_merge(
    const device T* base       [[buffer(0)]],
    const device float4* a     [[buffer(1)]],
    const device float* b      [[buffer(2)]],
    device T* out              [[buffer(3)]],
    const constant uint& width [[buffer(4)]],
    const constant uint& runs  [[buffer(5)]],
    const constant uint& rank  [[buffer(6)]],
    uint2 at                   [[thread_position_in_grid]]) {
  const device float* up = b + size_t(at.y) * size_t(rank);
  float4 sum = 0.0f;
  for (uint i = 0; i < rank; ++i) {
    sum += up[i] * a[size_t(i) * size_t(runs) + at.x];
  }
  const size_t row = size_t(at.y) * size_t(width);
  const uint first = at.x * 4;
  for (uint c = first; c < min(first + 4, width); ++c) {
    out[row + c] = static_cast<T>(float(base[row + c]) + sum[c - first]);
  }
}

#define DEFINE_LORA_MERGE(NAME, T) \
  template [[host_name(NAME)]] [[kernel]] decltype(lora_merge<T>) lora_merge<T>;

DEFINE_LORA_MERGE("lora_merge_bf16", bfloat)
DEFINE_LORA_MERGE("lora_merge_f16", half)
DEFINE_LORA_MERGE("lora_merge_f32", float)

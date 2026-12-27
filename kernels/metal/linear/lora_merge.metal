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

// Where in `[0, 1)` the value at `at` is rounded up: the same for every merge,
// and unlike its neighbours' (PCG2D, Jarzynski and Olano, JCGT 9(3), 2020).
static inline float threshold_at(uint2 at) {
  uint2 v = at * 1664525u + 1013904223u;
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v ^= v >> 16u;
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v ^= v >> 16u;
  return float(v.x >> 8u) * 0x1p-24f;
}

// The same of a weight held as 8-bit codes, `code * scale + bias` in groups of
// 64 columns, a thread a group: its sum is coded again as an import codes one
// (`encode_mlx_affine_group`). The weight's own values lie on the codes' very
// grid, so what is added is mostly under half a step and a sum rounded to the
// nearest would lose it; each is rounded up as often as it is far along its
// step, which keeps the whole of it on average. A group nothing is added to
// is left as it is. `base_*` may be what `codes`, `scales` and `biases` are.
[[kernel]] void lora_merge_u8g64(
    const device uchar* base_codes   [[buffer(0)]],
    const device bfloat* base_scales [[buffer(1)]],
    const device bfloat* base_biases [[buffer(2)]],
    const device float4* a           [[buffer(3)]],
    const device float* b            [[buffer(4)]],
    device uchar* codes              [[buffer(5)]],
    device bfloat* scales            [[buffer(6)]],
    device bfloat* biases            [[buffer(7)]],
    const constant uint& width       [[buffer(8)]],
    const constant uint& runs        [[buffer(9)]],
    const constant uint& rank        [[buffer(10)]],
    uint2 at                         [[thread_position_in_grid]]) {
  constexpr uint kGroup = 64;
  constexpr uint kRuns = kGroup / 4;
  const device float* up = b + size_t(at.y) * size_t(rank);
  float4 sums[kRuns];
  for (uint r = 0; r < kRuns; ++r) {
    sums[r] = 0.0f;
  }
  for (uint i = 0; i < rank; ++i) {
    const float by = up[i];
    const device float4* row = a + size_t(i) * size_t(runs) + at.x * kRuns;
    for (uint r = 0; r < kRuns; ++r) {
      sums[r] += by * row[r];
    }
  }
  const size_t group = size_t(at.y) * size_t(width / kGroup) + at.x;
  const size_t first = size_t(at.y) * size_t(width) + at.x * kGroup;
  const float base_scale = float(base_scales[group]);
  const float base_bias = float(base_biases[group]);
  float low = INFINITY;
  float high = 0.0f;
  bool added = false;
  float values[kGroup];
  for (uint c = 0; c < kGroup; ++c) {
    const float sum = sums[c / 4][c % 4];
    added = added || sum != 0.0f;
    values[c] = float(base_codes[first + c]) * base_scale + base_bias + sum;
    low = min(low, values[c]);
    high = max(high, values[c]);
  }
  if (!added) {
    for (uint c = 0; c < kGroup; ++c) {
      codes[first + c] = base_codes[first + c];
    }
    scales[group] = base_scales[group];
    biases[group] = base_biases[group];
    return;
  }
  const bool below = abs(low) > abs(high);
  float scale = max((high - low) / 255.0f, 1e-7f);
  scale = below ? scale : -scale;
  const float edge = below ? low : high;
  const float steps = rint(edge / scale);
  float bias = 0.0f;
  if (steps != 0.0f) {
    scale = edge / steps;
    bias = edge;
  }
  const bfloat stored_scale = static_cast<bfloat>(scale);
  const bfloat stored_bias = static_cast<bfloat>(bias);
  scale = float(stored_scale);
  bias = float(stored_bias);
  for (uint c = 0; c < kGroup; ++c) {
    const float along = (values[c] - bias) / scale;
    const float code = floor(along + threshold_at(uint2(at.x * kGroup + c, at.y)));
    codes[first + c] = uchar(clamp(code, 0.0f, 255.0f));
  }
  scales[group] = stored_scale;
  biases[group] = stored_bias;
}

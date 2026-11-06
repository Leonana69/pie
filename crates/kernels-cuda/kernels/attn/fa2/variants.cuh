/*
 * Copyright (c) 2024 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef PIE_FA2_ATTENTION_VARIANTS_CUH_
#define PIE_FA2_ATTENTION_VARIANTS_CUH_
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "attn/fa2/math.cuh"
#include "attn/fa2/utils.cuh"
#include "attn/fa2/variant_helper.cuh"

namespace pie::attn::fa2 {

DEFINE_HAS_MEMBER(maybe_mask_indptr)

template <bool use_custom_mask, bool use_sliding_window, bool use_logits_soft_cap, bool use_alibi>
struct DefaultAttention : AttentionVariantBase {
  static constexpr bool use_softmax = true;
  // PIE: a decode row sees only the window's keys, nothing else masks them.
  static constexpr bool skips_decode_window = use_sliding_window && !use_custom_mask;

  uint8_t* custom_mask_ptr;
  const uint32_t* visible_next = nullptr;
  uint32_t shared_have = 0, visible_blocks = 0;
  __device__ __forceinline__ bool HasCompactMask() const { return visible_next != nullptr; }
  __device__ __forceinline__ uint32_t NextVisibleBlock(uint32_t block) const {
    return block < visible_blocks ? visible_next[block] : visible_blocks;
  }
  // A warp's whole key span can bypass per-logit masking when every bit is
  // visible and its last key precedes the earliest query's causal boundary.
  template <uint32_t N>
  __device__ __forceinline__ bool FullyVisible(uint32_t q, uint32_t k) const {
    if constexpr (!use_custom_mask || use_sliding_window) return false;
    if (!visible_next || (k % 8) != 0 || k + N > kv_len || k + N > shared_have + q + 1) return false;
    bool full = true;
#pragma unroll
    for (uint32_t i = 0; i < N / 8; ++i) full &= custom_mask_ptr[k / 8 + i] == 255;
    return full;
  }
  uint32_t qo_len, kv_len;
  uint32_t window_left;
  float sm_scale_log2;
  float soft_cap_pre_tanh_scale;

  template <typename Params>
  __device__ __host__ DefaultAttention(const Params& params, uint32_t batch_idx,
                                       uint8_t* smem_ptr) {
    qo_len = params.get_qo_len(batch_idx);
    kv_len = params.get_kv_len(batch_idx);
    if constexpr (use_logits_soft_cap) {
      soft_cap_pre_tanh_scale = params.sm_scale * math::ptx_rcp(params.logits_soft_cap);
      sm_scale_log2 = math::log2e * params.logits_soft_cap;
    } else {
      if constexpr (use_alibi) {
        sm_scale_log2 = math::log2e;
      } else {
        sm_scale_log2 = params.sm_scale * math::log2e;
      }
    }
    if constexpr (use_custom_mask) {
      if constexpr (has_maybe_mask_indptr_v<Params>) {
        const int32_t offset = params.maybe_mask_indptr[batch_idx];
        if (offset < 0) {
          const uint8_t* header = params.maybe_custom_mask + (-int64_t(offset) - 1);
          shared_have = reinterpret_cast<const uint32_t*>(header)[0];
          visible_blocks = reinterpret_cast<const uint32_t*>(header)[1];
          custom_mask_ptr = const_cast<uint8_t*>(header + 8);
          const uint32_t table_at = (8 + (kv_len + 7) / 8 + 3) & ~3u;
          visible_next = reinterpret_cast<const uint32_t*>(header + table_at);
        } else {
          custom_mask_ptr = params.maybe_custom_mask + offset;
        }
      } else {
        custom_mask_ptr = params.maybe_custom_mask;
      }
    }
    window_left = (params.window_left >= 0) ? params.window_left : kv_len;
  }

  REGISTER_LOGITS_TRANSFORM(params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
    if constexpr (use_alibi) {
      logits = logits * params.sm_scale +
               params.maybe_alibi_slopes[qo_head_idx] * float(int(kv_idx) - int(qo_idx));
    }
    if constexpr (use_logits_soft_cap) {
      logits = float(math::tanh(logits * soft_cap_pre_tanh_scale));
    }
    return logits;
  })

  REGISTER_LOGITS_MASK(params, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
    bool mask = true;
    if constexpr (use_custom_mask) {
      if (qo_idx >= qo_len || kv_idx >= kv_len) {
        mask = false;
      } else {
        const uint64_t offset = visible_next ? kv_idx : static_cast<uint64_t>(qo_idx) * kv_len + kv_idx;
        mask &= (!visible_next || kv_idx <= shared_have + qo_idx);
        mask &= ((custom_mask_ptr[offset / 8] >> (offset % 8)) & 1);
      }
    }
    if constexpr (use_sliding_window) {
      mask &= (kv_idx + qo_len + window_left >= kv_len + qo_idx);
    }
    return mask;
  })
};

};

#endif

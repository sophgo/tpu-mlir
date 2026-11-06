//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Support/DynBqMm2Fp4.h"
#include "tpu_mlir/Support/Float16.h"
#include "tpu_mlir/Support/Float4.h"
#include "tpu_mlir/Support/Float8.h"
#include "tpu_mlir/Support/MathUtils.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace tpu_mlir {

namespace {

// DQFP4_MAX / DQFP4_EPS in lib/PplBackend/src/dyn_bq_mm2_fp4.pl.
constexpr float kFp4Max = 6.0f;
constexpr float kAmaxFloor = 1e-4f;

float bits_to_f32(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// The stored activation block scale, and the reciprocal the kernel multiplies
// the activation by to get the fp4 codes.
struct ActScale {
  float value;
  float inv;
};

ActScale act_scale(float amax, float gxs, bool e8m0) {
  // The kernel hoists both reciprocals out of the K loop and computes the scale
  // as `amax * (1/(6*gxs))`, so do the same: dividing instead would round
  // differently and move the stored byte for an amax near a scale boundary.
  const float inv_max_gxs = 1.0f / (kFp4Max * gxs);
  const float inv_gxs = 1.0f / gxs;
  const float s = std::max(amax, kAmaxFloor) * inv_max_gxs;
  ActScale r{};
  if (e8m0) {
    const int e = e8m0_ceil_log2(s); // already clamped to [-127, 126]
    r.value = e8m0_byte_to_f32(e8m0_exponent_to_byte(e));
    // 2^-e straight out of the exponent field, then one fp32 rounding to fold
    // in inv_gxs - the kernel's order, and the reason this path is bit exact.
    r.inv = bits_to_f32((uint32_t)(127 - e) << 23) * inv_gxs;
  } else {
    const uint8_t byte = f32_to_f8e4m3(s, true); // ROUNDING_HALF_TO_EVEN
    r.value = f8e4m3_to_f32(byte);
    // The device takes this divide with tiu::fdiv, which is tiu.tunable_div -
    // an iterative reciprocal (rsqrt refined num_iter times, squared, then
    // multiplied), not an IEEE divide. This is the closest exact analogue, so
    // a ratio that is an exact fp4 midpoint in real arithmetic can land on
    // either side of it and round either way. That is the known tie divergence
    // of the e4m3 family; the e8m0 path above has none.
    r.inv = inv_gxs / r.value;
  }
  return r;
}

} // namespace

float dyn_bq_mm2_fp4_scale_to_f32(float byte, bool e8m0_scale) {
  // The interpreter hands a uint8 tensor over as one f32 slot per byte, but a
  // signed or signless i8 tensor would arrive sign extended; mask so either
  // gives back the original byte.
  const uint8_t raw = (uint8_t)((int32_t)byte & 0xFF);
  return e8m0_scale ? e8m0_byte_to_f32(raw) : f8e4m3_to_f32(raw);
}

void dyn_bq_mm2_fp4_scale_to_bytes(const std::vector<float> &scale,
                                   float global_w_scale, bool e8m0_scale,
                                   std::vector<uint8_t> &bytes) {
  bytes.resize(scale.size());
  for (size_t i = 0; i < scale.size(); i++) {
    // Undo the division the W4A16 path baked in, then re-encode. Both encodings
    // map a zero scale to the zero byte on their own: e4m3 has a 0.0 code, and
    // e8m0_ceil_log2 clamps a non-positive input to -127, whose byte is 0.
    const float value = scale[i] * global_w_scale;
    bytes[i] = e8m0_scale ? e8m0_exponent_to_byte(e8m0_ceil_log2(value))
                          : f32_to_f8e4m3(value, true);
  }
}

float dyn_bq_mm2_fp4_act_scale(float amax, float global_x_scale,
                               bool e8m0_scale) {
  return act_scale(amax, global_x_scale, e8m0_scale).value;
}

void dyn_bq_mm2_fp4_ref(float *out, const float *x, const float *w,
                        const float *ws, int64_t M, int64_t K, int64_t N,
                        int64_t block, bool e8m0_scale, float global_x_scale,
                        float global_w_scale, const float *bias,
                        bool bias_native_t, bool out_f16) {
  const int64_t groups = K / block;
  // One float slot per packed byte, which is how WeightOp::read_as_float()
  // hands a uint8 tensor to the interpreter.
  const int64_t w_row_slots = K / 2;
  // The requant operand the instruction receives. The kernel hoists this single
  // fp32 divide out of every loop, so fold it here too and multiply by the
  // quotient rather than dividing per element: the two round differently.
  const float out_scale = global_x_scale / global_w_scale;

#pragma omp parallel
  {
    std::vector<float> xq((size_t)K);
    std::vector<float> xs((size_t)groups);
#pragma omp for schedule(static, omp_schedule((int)M))
    for (int64_t m = 0; m < M; m++) {
      const float *x_row = x + m * K;
      // 1. quantize the row: absmax -> stored scale -> fp4 codes.
      for (int64_t g = 0; g < groups; g++) {
        const float *x_block = x_row + g * block;
        float amax = 0.0f;
        for (int64_t i = 0; i < block; i++) {
          amax = std::max(amax, std::abs(x_block[i]));
        }
        const ActScale scale = act_scale(amax, global_x_scale, e8m0_scale);
        xs[(size_t)g] = scale.value;
        float *q_block = &xq[(size_t)(g * block)];
        for (int64_t i = 0; i < block; i++) {
          q_block[i] = f4e2m1_to_f32(f32_to_f4e2m1_rne(x_block[i] * scale.inv));
        }
      }
      // 2. block-scaled accumulation in the instruction's order: each block's
      //    dot product, times both block scales, summed into one fp32
      //    accumulator; the requant operand is applied once at the end.
      float *out_row = out + m * N;
      for (int64_t n = 0; n < N; n++) {
        const float *w_row = w + n * w_row_slots;
        const float *ws_row = ws + n * groups;
        float acc = 0.0f;
        for (int64_t g = 0; g < groups; g++) {
          const float *q_block = &xq[(size_t)(g * block)];
          const int64_t k_base = g * block;
          float part = 0.0f;
          for (int64_t i = 0; i < block; i++) {
            const int64_t k = k_base + i;
            const uint8_t byte = (uint8_t)((int32_t)w_row[k / 2] & 0xFF);
            const uint8_t code =
                (k & 1) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0F);
            part += q_block[i] * f4e2m1_to_f32(code);
          }
          acc += part * xs[(size_t)g] *
                 dyn_bq_mm2_fp4_scale_to_f32(ws_row[g], e8m0_scale);
        }
        // Bias: the fp32-bias kernel path (bias_native_t == false) accumulates
        // in fp32, adds the fp32 bias there, then drains to the output dtype,
        // so a plain fp32 add here matches bit for bit. The T-bias path
        // (bias_native_t) has the mm2 round to the output dtype FIRST and then
        // adds the (already T-valued) bias in T, so emulate that: round the
        // requantized accumulator to bf16/f16 before the add - the caller's
        // final round to T then reproduces the kernel's single T add exactly.
        // bias may be null.
        float res = acc * out_scale;
        if (bias) {
          if (bias_native_t) {
            res = (out_f16 ? F16(res) : BF16(res)) + bias[n];
          } else {
            res = res + bias[n];
          }
        }
        out_row[n] = res;
      }
    }
  }
}

} // namespace tpu_mlir

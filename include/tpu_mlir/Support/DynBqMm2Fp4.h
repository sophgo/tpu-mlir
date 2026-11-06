//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cstdint>
#include <vector>

namespace tpu_mlir {

/*
  Host reference model of the dyn_bq_mm2_fp4 PPL kernel (BQ_MM2_NT_FP4), shared
  by the Top and Tpu inference implementations.

  It follows the device step for step so the two agree bit for bit: per K block
  the activation is reduced to an absmax, that becomes a block scale in the
  scale dtype, the activation is divided by the *stored* scale and cast to fp4
  with round-half-to-even, each block's dot product is scaled by both block
  scales, and the requant operand (global_x_scale / global_w_scale) is applied
  once after the whole accumulation.

  Block partial sums are exact in fp32 - e2m1 codes are multiples of 0.5 with
  |code| <= 6, so a block of at most 128 products is a multiple of 0.25 well
  inside the 24-bit mantissa - which makes the result independent of how K is
  tiled. Only the cross-block accumulation order can differ, and that is
  absorbed by the cast to bf16/fp16.

    x    f32 activation values, M x K row major
    w    packed fp4 weight, one float slot per byte, N x (K/2); the low nibble
         holds the even k, matching the packer in the front end
    ws   weight block scale, one float slot per raw byte, N x (K/block), read
         as fp8e4m3 or as e8m0 according to e8m0_scale
    out  f32, M x N; the caller rounds it to the output dtype
*/
void dyn_bq_mm2_fp4_ref(float *out, const float *x, const float *w,
                        const float *ws, int64_t M, int64_t K, int64_t N,
                        int64_t block, bool e8m0_scale, float global_x_scale,
                        float global_w_scale, const float *bias,
                        bool bias_native_t, bool out_f16);

// The two block scale encodings, as raw bytes.
float dyn_bq_mm2_fp4_scale_to_f32(float byte, bool e8m0_scale);

// The inverse of dyn_bq_mm2_fp4_scale_to_f32 for a whole scale tensor.
//
// The W4A16 matmul carries the *materialized dequant factor* (f32, i.e. the
// quantization scale already divided by the per-tensor weight global scale),
// while the kernel wants the raw quantization byte. Multiplying the f32 value
// by global_w_scale recovers that byte: for e4m3 the product is an exact fp8
// value again (f32 has far more mantissa than e4m3, so the round trip cannot
// move it across a rounding boundary), and for e8m0 it is already a power of
// two, so the ceil-log2 scan reads the exponent back off unchanged.
void dyn_bq_mm2_fp4_scale_to_bytes(const std::vector<float> &scale,
                                   float global_w_scale, bool e8m0_scale,
                                   std::vector<uint8_t> &bytes);

// absmax of one block -> the stored activation scale, as a value. amax_floor
// is the eps the kernel clamps the absmax to before dividing.
float dyn_bq_mm2_fp4_act_scale(float amax, float global_x_scale,
                               bool e8m0_scale);

} // namespace tpu_mlir

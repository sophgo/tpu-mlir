//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <stdint.h>

namespace tpu_mlir {

float get_f4e2m1_max();

/*
convert f32 to f4e2m1 by uint8
*/
uint8_t f32_to_f4e2m1(float src);
float f4e2m1_to_f32(uint8_t src);

/*
  f32 to f4e2m1 with round-half-to-even, which is what the bm1684x2 cast does
  and therefore what dyn_bq_mm2_fp4 produces on device. f32_to_f4e2m1() keeps
  the smaller magnitude on an exact midpoint, so the two disagree for every
  value that lands exactly between two codes; a host model that has to match
  the device bit for bit must use this one. f32_to_f4e2m1() is left alone
  because the existing A16MatMul host and CUDA models are written against it.
*/
uint8_t f32_to_f4e2m1_rne(float src);
float F4E2M1_RNE(float src, float step);

/*
  e8m0 block scale, the OCP MXFP4 scale format: the byte holds a biased base-2
  exponent and the value is 2^(byte-127). 0xFF is NaN and is never produced,
  so the exponent is clamped to [-127, 126].

  e8m0_ceil_log2() is ceil(log2(s)) taken from the fp32 bit pattern - floor
  from the exponent field, plus one when any mantissa bit is set - which is
  both exact and branch free. Ceil rather than round so s/2^e stays in
  (0.5, 1] and a value divided by the stored scale can never exceed fp4_max,
  i.e. the codes cannot saturate; the price is up to one bit of unused range.
*/
int e8m0_ceil_log2(float s);
uint8_t e8m0_exponent_to_byte(int exponent);
float e8m0_byte_to_f32(uint8_t byte);

/*
  convert f32 to f8e4m3 and back to f32
*/
float F4E2M1(float src, float step);
void F4E2M1(const float *p_src, float *p_dst, int num, float step);

/*
  NVF4 two-level scaling:
  - global_scale = FP8_E4M3_MAX * FP4_E2M1_MAX / tensor_amax
  - per-block scale quantized to FP8 E4M3
*/
float compute_nvf4_global_scale(float tensor_amax);
float compute_nvf4_output_scale(float block_amax, float global_scale);
float NVF4_E4M3(float src, float block_amax, float global_scale);
void NVF4_E4M3(const float *p_src, float *p_dst, int num, float block_amax,
               float global_scale);

/*
  NVF4 UE5M3 two-level scaling:
  - global_scale = FP8_UE5M3_MAX * FP4_E2M1_MAX / tensor_amax
  - per-block scale quantized to unsigned FP8 UE5M3
*/
float compute_nvf4_ue5m3_global_scale(float tensor_amax);
float compute_nvf4_ue5m3_output_scale(float block_amax, float global_scale);
float NVF4_UE5M3(float src, float block_amax, float global_scale);
void NVF4_UE5M3(const float *p_src, float *p_dst, int num, float block_amax,
                float global_scale);

} // namespace tpu_mlir

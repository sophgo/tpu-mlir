//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Support/DynBqMm2Fp4.h"
#include "cnpy.h"
#include "tpu_mlir/Support/Dnnl/Dnnl.h"

dyn_bq_mm2_fp4_attr_t top::DynBqMm2Fp4Op::parseParam() {
  dyn_bq_mm2_fp4_attr_t p = {0};
  auto a_s = SmallVector<int64_t>(module::getShape(getInput()));
  auto w_s = SmallVector<int64_t>(module::getShape(getWeight()));
  auto ws_s = SmallVector<int64_t>(module::getShape(getWeightScale()));

  // The weight is packed fp4, two codes per byte, so K has to come from the
  // scale - which is one entry per block along K - or be doubled back out.
  ASSERT_THIS(w_s.size() == 2);
  ASSERT_THIS(ws_s.size() == 2);
  ASSERT_THIS(a_s.size() >= 2);

  p.block_size = getBlockSize();
  p.e8m0_scale = getScaleDtype() == "e8m0";
  p.global_x_scale = getGlobalXScale().convertToFloat();
  p.global_w_scale = getGlobalWScale().convertToFloat();
  p.ktile = getKtile();
  p.with_bias = !module::isNone(getBias());
  p.batch = 1;
  p.N = w_s[0];
  p.K = w_s[1] * 2;
  ASSERT_THIS(ws_s[0] == p.N);
  ASSERT_THIS(ws_s[1] * p.block_size == (uint64_t)p.K);
  p.M = std::accumulate(a_s.begin(), a_s.end() - 1, (int64_t)1,
                        std::multiplies<int64_t>());
  ASSERT_THIS(a_s.back() == p.K);

  for (auto d : a_s) {
    p.L_shape.push_back(d);
  }
  for (auto d : w_s) {
    p.R_shape.push_back(d);
  }
  for (auto d : ws_s) {
    p.scale_shape.push_back(d);
  }
  return p;
}

int64_t top::DynBqMm2Fp4Op::getFLOPs() {
  auto p = parseParam();
  auto extra = p.with_bias ? 1 : 0;
  return p.batch * (2 * p.K + extra) * p.N * p.M;
}

LogicalResult top::DynBqMm2Fp4Op::init(InferenceParameter &p) {
  return success();
}

void top::DynBqMm2Fp4Op::deinit(InferenceParameter &p) {}

LogicalResult top::DynBqMm2Fp4Op::inference(InferenceParameter &p) {
  auto a = parseParam();
  // inputs[0] is the activation as f32, inputs[1] the packed fp4 weight and
  // inputs[2] the block scale, both one f32 slot per raw byte (that is what
  // WeightOp::read_as_float() does with a uint8 tensor); inputs[3] is the [N]
  // bias when present (read as f32, matching the kernel's fp32 bias epilogue).
  dyn_bq_mm2_fp4_ref(p.outputs[0], p.inputs[0], p.inputs[1], p.inputs[2], a.M,
                     a.K, a.N, a.block_size, a.e8m0_scale, a.global_x_scale,
                     a.global_w_scale, a.with_bias ? p.inputs[3] : nullptr,
                     /*bias_native_t=*/false, /*out_f16=*/false);
  return success();
}

void top::DynBqMm2Fp4Op::shape_inference() {
  auto in_shape = module::getShape(getInput());
  ASSERT_THIS(in_shape.size() >= 2);
  auto w_shape = module::getShape(getWeight());
  ASSERT_THIS(w_shape.size() == 2);
  // The weight is [N, K/2] packed fp4; every leading activation dim is a row.
  std::vector<int64_t> out_shape(in_shape.begin(), in_shape.end());
  out_shape.back() = w_shape[0];
  module::setShapeOrVerify(getOutput(), out_shape);
}

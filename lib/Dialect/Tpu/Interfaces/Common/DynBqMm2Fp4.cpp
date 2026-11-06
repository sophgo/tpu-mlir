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
#include "tpu_mlir/Support/MathUtils.h"

LogicalResult tpu::DynBqMm2Fp4Op::init(InferenceParameter &p) {
  return success();
}

void tpu::DynBqMm2Fp4Op::deinit(InferenceParameter &p) {}

LogicalResult tpu::DynBqMm2Fp4Op::inference(InferenceParameter &p) {
  const bool has_bias = !module::isNone(getBias());
  auto in_shape = module::getShape(getInput());
  auto w_shape = module::getShape(getWeight());
  if (in_shape.size() < 2 || w_shape.size() != 2) {
    return failure();
  }
  // The weight is [N, K/2] packed fp4, two codes per byte.
  const int64_t N = w_shape[0];
  const int64_t K = w_shape[1] * 2;
  int64_t M = 1;
  for (size_t i = 0; i + 1 < in_shape.size(); i++) {
    M *= in_shape[i];
  }
  const int64_t block = getBlockSize();
  if (block != 16 && block != 32 && block != 64 && block != 128) {
    return failure();
  }
  if (K % block != 0) {
    return failure();
  }

  // The device T-bias path (bias in bf16/f16) rounds the matmul to the output
  // dtype and adds the bias there; the fp32-bias path adds in fp32. Tell the
  // reference which, so the interpreter golden matches the board bit for bit.
  auto out_dtype = module::getStorageType(getOutput());
  bool bias_native_t = false;
  if (has_bias) {
    auto bet = getBias().getType().cast<RankedTensorType>().getElementType();
    bias_native_t = !bet.isF32();
  }
  dyn_bq_mm2_fp4_ref(
      p.outputs[0], p.inputs[0], p.inputs[1], p.inputs[2], M, K, N, block,
      getScaleDtype() == "e8m0", getGlobalXScale().convertToFloat(),
      getGlobalWScale().convertToFloat(), has_bias ? p.inputs[3] : nullptr,
      bias_native_t, out_dtype.isF16());

  // The output dtype always matches the activation, and the kernel rounds the
  // fp32 accumulator on the way out, so round here too.
  auto num_elem = module::getNumElements(getOutput());
  if (out_dtype.isF16()) {
    F16(p.outputs[0], p.outputs[0], num_elem);
  } else if (out_dtype.isBF16()) {
    BF16(p.outputs[0], p.outputs[0], num_elem);
  }
  return success();
}

ArrayAttr tpu::DynBqMm2Fp4Op::getIndexingMaps() {
  MLIRContext *ctx = getContext();
  // The op is never in a layer group - it has no LocalGenInterface - so there
  // are no indexing maps to describe.
  return Builder(ctx).getAffineMapArrayAttr({});
}

bool tpu::DynBqMm2Fp4Op::support_multi_core() {
  // The kernel splits M over the cores itself (set_block_num_max() plus the
  // host supplied core_num), so there is nothing for the framework to split.
  return module::isCV84X6() && !module::isOpInGroupParallel(*this);
}

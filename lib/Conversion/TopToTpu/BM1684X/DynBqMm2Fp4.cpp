//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Conversion/TopToTpu/LoweringBM1684X.h"

namespace tpu_mlir {
namespace bm1684x {

static void lowering_common(PatternRewriter &rewriter, top::DynBqMm2Fp4Op op,
                            Type out_type) {
  // Everything the kernel cannot serve is rejected here rather than in the PPL
  // host api, which can only exit(-1) once codegen is already under way.
  if (!module::isCV84X6()) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 needs the BQ_MM2_NT_FP4 instruction, which "
                   "only cv84x6 (bm1684x2) has",
                   op);
  }
  const int64_t block = op.getBlockSize();
  if (block != 16 && block != 32 && block != 64 && block != 128) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 block_size must be 16, 32, 64 or 128", op);
  }
  const auto scale_dtype = op.getScaleDtype();
  if (scale_dtype != "e4m3" && scale_dtype != "e8m0") {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 scale_dtype must be \"e4m3\" or \"e8m0\"",
                   op);
  }
  if (!(op.getGlobalXScale().convertToFloat() > 0.0f)) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 global_x_scale must be > 0", op);
  }
  if (!(op.getGlobalWScale().convertToFloat() > 0.0f)) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 global_w_scale must be > 0", op);
  }

  // The weight is packed fp4 in a uint8 [N, K/2] tensor and the block scale is
  // one raw byte per block, so K is recovered from either of them.
  const auto w_shape = module::getShape(op.getWeight());
  const auto ws_shape = module::getShape(op.getWeightScale());
  if (w_shape.size() != 2 || ws_shape.size() != 2) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 wants weight [N, K/2] and weight_scale "
                   "[N, K/block_size], both 2-D",
                   op);
  }
  const int64_t K = w_shape[1] * 2;
  if (K % block != 0) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 K must be a multiple of block_size", op);
  }
  if (ws_shape[0] != w_shape[0] || ws_shape[1] * block != K) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 weight_scale shape does not match the "
                   "weight and block_size",
                   op);
  }

  // N < 16 is legal and needs no rewrite here: the PPL host clamps the n_tile
  // rungs onto a 16-row LMEM block and the kernel runs the REAL narrow N -
  // R_col_num = N goes straight to the BQ_MM2_NT_FP4 instruction (cmodel
  // verified 2026-11-06: M1024/M1 K2048 N=1 numerics green through the raw
  // path; the [m_tile, N] output store is contiguous and the single weight
  // row starts at NPU 0). See dyn_bq_mm2_fp4.cpp's n_cap clamp.
  std::vector<Value> operands;
  // Unlike the fp8 matmul, nothing is cloned into the activation dtype: both
  // operands already arrive in the exact byte layout the instruction consumes.
  operands.push_back(op.getInput());
  operands.push_back(op.getWeight());
  operands.push_back(op.getWeightScale());
  // bias (optional, must stay the LAST operand): a per-output-channel [N]
  // vector. The kernel has a NATIVE variant per bias dtype - BM=1 adds a bias
  // in the output/activation dtype T to the T output tile (no accumulator);
  // BM=2 adds an fp32 bias to an fp32 accumulator (full precision) - so the
  // bias is passed through as fp32 or the output dtype, and the host picks the
  // variant from spec.bias_dtype. Any other dtype is cast to the output dtype
  // (a tiny [N] constant). None keeps the no-bias variants.
  Value bias = op.getBias();
  if (module::isNone(bias)) {
    operands.push_back(module::getNoneOp(op));
  } else {
    if (module::getNumElements(bias) != (uint64_t)w_shape[0]) {
      UNREACHABLE_OP("dyn_bq_mm2_fp4 bias must have exactly N elements", op);
    }
    auto bt = bias.getType().cast<RankedTensorType>();
    auto et = bt.getElementType();
    auto out_et = out_type.cast<RankedTensorType>().getElementType();
    if (!et.isF32() && et != out_et) {
      auto ty = RankedTensorType::get(bt.getShape(), out_et);
      bias = rewriter.create<tpu::CastOp>(op.getLoc(), ty, bias);
    }
    operands.push_back(bias);
  }

  std::vector<NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("block_size", op.getBlockSizeAttr()));
  attrs.push_back(rewriter.getNamedAttr("scale_dtype", op.getScaleDtypeAttr()));
  attrs.push_back(
      rewriter.getNamedAttr("global_x_scale", op.getGlobalXScaleAttr()));
  attrs.push_back(
      rewriter.getNamedAttr("global_w_scale", op.getGlobalWScaleAttr()));
  attrs.push_back(rewriter.getNamedAttr("ktile", op.getKtileAttr()));

  rewriter.replaceOpWithNewOp<tpu::DynBqMm2Fp4Op>(op, out_type, operands,
                                                  attrs);
}

void DynBqMm2Fp4Lowering::LoweringBF16(PatternRewriter &rewriter,
                                       top::DynBqMm2Fp4Op op) const {
  lowering_common(rewriter, op, getQuantBF16Type(op->getResult(0)));
}

void DynBqMm2Fp4Lowering::LoweringF16(PatternRewriter &rewriter,
                                      top::DynBqMm2Fp4Op op) const {
  lowering_common(rewriter, op, getQuantF16Type(op->getResult(0)));
}

// The kernel quantizes the activation to fp4 and reads a bf16 or fp16 input;
// there is no int or f32 variant.
void DynBqMm2Fp4Lowering::LoweringF32(PatternRewriter &rewriter,
                                      top::DynBqMm2Fp4Op op) const {
  llvm_unreachable("Not implement");
}

void DynBqMm2Fp4Lowering::LoweringINT8(PatternRewriter &rewriter,
                                       top::DynBqMm2Fp4Op op,
                                       bool asymmetric) const {
  llvm_unreachable("Not implement");
}

void DynBqMm2Fp4Lowering::LoweringINT4(PatternRewriter &rewriter,
                                       top::DynBqMm2Fp4Op op,
                                       bool asymmetric) const {
  llvm_unreachable("Not implement");
}

void DynBqMm2Fp4Lowering::LoweringF8(PatternRewriter &rewriter,
                                     top::DynBqMm2Fp4Op op) const {
  llvm_unreachable("Not implement");
}

void DynBqMm2Fp4Lowering::LoweringQuantized(PatternRewriter &rewriter,
                                            top::DynBqMm2Fp4Op op) const {
  llvm_unreachable("Not implement");
}

} // namespace bm1684x
} // namespace tpu_mlir

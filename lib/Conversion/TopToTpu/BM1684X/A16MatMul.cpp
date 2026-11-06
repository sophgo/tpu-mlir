//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Conversion/TopToTpu/LoweringBM1684X.h"
#include "tpu_mlir/Support/DynBqMm2Fp4.h"
#include "tpu_mlir/Support/Float4.h"
#include "tpu_mlir/Support/Float8.h"
namespace tpu_mlir {
namespace bm1684x {

// A pre-quantized fp4 Linear cannot use the W4A16 group dequant matmul:
//
//  - the group size is a two bit instruction field, so the backend group
//    dequant only encodes 32/64/128/256 (both atomic_dq_half_prec_gen_cmd and
//    atomic_dq2_mm2_gen_cmd compute `opd2_n_str = log2(gsize) - 5`). NVFP4
//    mandates a block of 16, and feeding 16 aborts inside libbackend during
//    codegen with no op name attached.
//  - the fp4 e2m1 codes would be read as signed int4 (`sign` is forced true for
//    weight_bits == 4) and the scale truncated to bf16, so the route is also
//    wrong numerically.
//
// BQ_MM2_NT_FP4 is the instruction that can serve it: its group base is
// get_quant_group_size(FP4, s) = 1 << (s + 4), i.e. 16/32/64/128, exactly what
// the dyn_bq_mm2_fp4 PPL kernel exposes. So the op is rewritten here.
//
// The block scale changes representation on the way. A16MatMul carries the
// materialized dequant factor (f32, e4m3_value / global_w_scale); the kernel
// wants the raw quantization byte. Multiplying by the op's
// nvf4_global_scale_right recovers that byte exactly, and the global scale
// itself moves to the global_w_scale attribute, which the kernel divides back
// out through the instruction's requant operand.
//
// The two global scales are reciprocals of each other by convention: the
// nvf4_global_scale_* attrs are `2688 / amax` (Float4.h), while the kernel's
// global_x_scale is the `amax / 2688` divisor that sizes the block scale. Pass
// the wrong one and every activation block scale lands below e4m3's smallest
// subnormal, flushes to zero, and the layer silently emits zeros.
//
// Returns true when the op was rewritten.
static bool lowering_fp4_dyn_quant(PatternRewriter &rewriter,
                                   top::A16MatMulOp op, Type out_type) {
  const auto dq_type = op.getDqType();
  bool e8m0_scale;
  if (dq_type == "NVF4") {
    e8m0_scale = false;
  } else if (dq_type == "MXF4") {
    e8m0_scale = true;
  } else if (dq_type == "F4" || dq_type == "NVF4_UE5M3" ||
             dq_type == "NVF4_FIXONE") {
    UNREACHABLE_OP(
        "dyn_bq_mm2_fp4 has no kernel variant for this fp4 scale "
        "dtype: F4 stores a plain f32 block scale and NVF4_UE5M3 / "
        "NVF4_FIXONE store ue5m3, neither of which the BQ_MM2_NT_FP4 "
        "instruction accepts",
        op);
  } else {
    return false;
  }

  if (!module::isCV84X6()) {
    UNREACHABLE_OP("fp4 dynamic quantization needs the BQ_MM2_NT_FP4 "
                   "instruction, which only cv84x6 (bm1684x2) has",
                   op);
  }
  if (op.getWeightBits() != 4) {
    UNREACHABLE_OP("an fp4 dq_type requires weight_bits == 4", op);
  }

  const int64_t block = op.getQGroupSize();
  if (block != 16 && block != 32 && block != 64 && block != 128) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 block_size must be 16, 32, 64 or 128", op);
  }

  // The packed weight already arrives in the exact byte layout the instruction
  // consumes: uint8 [N, K/2], low nibble = even k. Pass it through untouched.
  auto weight_value = op.getWeight();
  const auto w_shape = module::getShape(weight_value);
  if (w_shape.size() != 2) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 wants a packed fp4 weight [N, K/2]", op);
  }
  const int64_t K = w_shape[1] * 2;
  if (K % block != 0) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 K must be a multiple of block_size", op);
  }

  // Global scales. Both default to 1.0 (single level scaling) when the front
  // end did not attach them, which keeps global_x_scale at the neutral value
  // the kernel requires to be > 0.
  float act_gs = 1.0f;
  if (auto attr = op->getAttrOfType<FloatAttr>("nvf4_global_scale_left")) {
    act_gs = (float)attr.getValueAsDouble();
  }
  float weight_gs = 1.0f;
  if (auto attr = op->getAttrOfType<FloatAttr>("nvf4_global_scale_right")) {
    weight_gs = (float)attr.getValueAsDouble();
  }
  if (!(act_gs > 0.0f) || !(weight_gs > 0.0f)) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 global scales must be > 0", op);
  }

  // Block scale: f32 dequant factor -> raw e4m3 / e8m0 bytes.
  auto scale_op = op.getScale().getDefiningOp<top::WeightOp>();
  if (!scale_op) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 needs a constant weight block scale", op);
  }
  const auto s_shape = module::getShape(scale_op.getOutput());
  if (s_shape.size() != 2 || s_shape[0] != w_shape[0] ||
      s_shape[1] * block != K) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 weight_scale shape does not match the "
                   "weight and block_size",
                   op);
  }
  auto scale_type = module::getStorageType(scale_op.getOutput());
  std::vector<uint8_t> scale_bytes;
  if (scale_type.isUnsignedInteger(8) || scale_type.isInteger(8)) {
    // Already raw bytes; nothing to recover.
    scale_bytes = *scale_op.read<uint8_t>();
  } else if (scale_type.isF32()) {
    dyn_bq_mm2_fp4_scale_to_bytes(*scale_op.read<float>(), weight_gs,
                                  e8m0_scale, scale_bytes);
  } else {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 wants the weight block scale as f32 "
                   "dequant factors or as raw e4m3 / e8m0 bytes",
                   op);
  }
  auto new_scale_type =
      RankedTensorType::get(ArrayRef<int64_t>(s_shape.begin(), s_shape.end()),
                            rewriter.getIntegerType(8, /*signed=*/false));
  auto new_scale_value =
      top::WeightOp::create(op, "fp4_scale", scale_bytes, new_scale_type);

  // bias (optional, must stay the LAST operand): a per-output-channel [N]
  // vector. The kernel has a native variant per bias dtype, so pass it through
  // as fp32 or the output dtype and cast anything else.
  std::vector<Value> operands;
  operands.push_back(op.getInput());
  operands.push_back(weight_value);
  operands.push_back(new_scale_value);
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
  attrs.push_back(
      rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(block)));
  attrs.push_back(rewriter.getNamedAttr(
      "scale_dtype", rewriter.getStringAttr(e8m0_scale ? "e8m0" : "e4m3")));
  // The kernel divides the activation by global_x_scale and multiplies the
  // result back, so it wants the checkpoint's scale_2 (amax / 2688), which is
  // the reciprocal of the nvf4_global_scale_left attribute (2688 / amax).
  attrs.push_back(rewriter.getNamedAttr(
      "global_x_scale", rewriter.getF32FloatAttr(1.0f / act_gs)));
  attrs.push_back(rewriter.getNamedAttr("global_w_scale",
                                        rewriter.getF32FloatAttr(weight_gs)));
  attrs.push_back(
      rewriter.getNamedAttr("ktile", rewriter.getI64IntegerAttr(0)));

  rewriter.replaceOpWithNewOp<tpu::DynBqMm2Fp4Op>(op, out_type, operands,
                                                  attrs);
  return true;
}

void transform_from_int32_to_int8(
    int length, std::shared_ptr<std::vector<int32_t>> &int32_data,
    std::shared_ptr<std::vector<int8_t>> &int8_data) {
  for (int index = 0; index < length * 4; index++) {
    int32_t value = int32_data->at(index / 4);
    for (int i = 0; i < 4; i++) {
      int8_t int4_1 = static_cast<int8_t>((value >> (i * 8)) & 0xF);
      int8_t int4_2 = static_cast<int8_t>((value >> (i * 8 + 4)) & 0xF);
      int8_t int8_value = static_cast<int8_t>((int4_2 << 4) | int4_1);
      int8_data->at(index + i) = int8_value;
    }
    index += 3;
  }
}

void A16MatMulLowering::LoweringF32(PatternRewriter &rewriter,
                                    top::A16MatMulOp op) const {
  llvm_unreachable("Not implement");
}

void A16MatMulLowering::LoweringINT8(PatternRewriter &rewriter,
                                     top::A16MatMulOp op,
                                     bool asymmetric) const {
  llvm_unreachable("Not implement");
}

void A16MatMulLowering::LoweringINT4(PatternRewriter &rewriter,
                                     top::A16MatMulOp op,
                                     bool asymmetric) const {
  llvm_unreachable("Not implement");
}

void A16MatMulLowering::LoweringBF16(PatternRewriter &rewriter,
                                     top::A16MatMulOp op) const {
  auto newType = getQuantBF16Type(op->getResult(0));
  if (lowering_fp4_dyn_quant(rewriter, op, newType)) {
    return;
  }
  std::vector<Value> operands;

  // add input
  operands.push_back(op->getOperand(0));

  // lowering weights
  auto weight_value = op.getWeight();
  auto weight_op = dyn_cast<top::WeightOp>(weight_value.getDefiningOp());
  auto weight_stype = module::getStorageType(weight_value);
  bool is_unsigned = weight_stype.isUnsignedInteger(8);
  auto weight_data = weight_op.read<uint8_t>();
  auto new_weight_type = RankedTensorType::get(
      weight_op.getType().cast<RankedTensorType>().getShape(),
      rewriter.getIntegerType(8, !is_unsigned));
  auto new_weight_value =
      top::WeightOp::create(op, "weight", *weight_data, new_weight_type);
  operands.push_back(new_weight_value);

  // lowering scales
  auto scale_value = op.getScale();
  auto scale_op = dyn_cast<top::WeightOp>(scale_value.getDefiningOp());
  auto new_scale_value = scale_op.clone_bf16(op);
  operands.push_back(new_scale_value);

  // lowering zps
  auto zp_op = op.getZp().getDefiningOp<top::WeightOp>();
  auto zp_data = zp_op.read<uint8_t>();
  auto new_zp_type = RankedTensorType::get(
      // {N, K * 8 / (int)q_group_size},
      zp_op.getType().cast<RankedTensorType>().getShape(),
      rewriter.getIntegerType(8, false));
  auto new_zp_value = top::WeightOp::create(op, "zp", *zp_data, new_zp_type)
                          .getDefiningOp<top::WeightOp>();
  operands.push_back(new_zp_value);

  // lowering bias
  auto bias_value = op.getBias();
  auto bias_op = dyn_cast<top::WeightOp>(bias_value.getDefiningOp());
  if (bias_op) {
    operands.push_back(bias_op.clone_bf16(op));
  } else {
    auto noneOp = module::getNoneOp(op);
    operands.push_back(noneOp);
  }

  std::vector<NamedAttribute> attrs;
  auto weight_bits_attr =
      rewriter.getNamedAttr("weight_bits", op.getWeightBitsAttr());
  attrs.push_back(weight_bits_attr);

  auto w_transpose_attr =
      rewriter.getNamedAttr("w_transpose", op.getRightTransposeAttr());
  attrs.push_back(w_transpose_attr);

  auto q_group_size_attr =
      rewriter.getNamedAttr("q_group_size", op.getQGroupSizeAttr());
  attrs.push_back(q_group_size_attr);

  bool is_4bit = op.getWeightBits() == 4;
  bool has_nonzero_zp = false;
  if (is_unsigned && !is_4bit) {
    auto zp_data = op.getZp().getDefiningOp<top::WeightOp>().read<uint8_t>();
    for (auto z : *zp_data) {
      if (z != 0) {
        has_nonzero_zp = true;
        break;
      }
    }
  }
  auto sign_attr = rewriter.getNamedAttr(
      "sign", rewriter.getBoolAttr(is_4bit || !is_unsigned || has_nonzero_zp));
  attrs.push_back(sign_attr);

  rewriter.replaceOpWithNewOp<tpu::A16MatMulOp>(op, newType, operands, attrs);
}

void A16MatMulLowering::LoweringF16(PatternRewriter &rewriter,
                                    top::A16MatMulOp op) const {
  auto newType = getQuantF16Type(op->getResult(0));
  if (lowering_fp4_dyn_quant(rewriter, op, newType)) {
    return;
  }
  std::vector<Value> operands;

  // add input
  operands.push_back(op->getOperand(0));

  // lowering weights
  auto weight_value = op.getWeight();
  auto weight_op = dyn_cast<top::WeightOp>(weight_value.getDefiningOp());
  auto weight_stype = module::getStorageType(weight_value);
  bool is_unsigned = weight_stype.isUnsignedInteger(8);
  auto weight_data = weight_op.read<uint8_t>();
  auto new_weight_type = RankedTensorType::get(
      weight_op.getType().cast<RankedTensorType>().getShape(),
      rewriter.getIntegerType(8, !is_unsigned));
  auto new_weight_value =
      top::WeightOp::create(op, "weight", *weight_data, new_weight_type);
  operands.push_back(new_weight_value);

  // lowering scales
  auto scale_value = op.getScale();
  auto scale_op = dyn_cast<top::WeightOp>(scale_value.getDefiningOp());
  auto new_scale_value = scale_op.clone_f16(op);
  operands.push_back(new_scale_value);

  // lowering zps
  auto zp_op = op.getZp().getDefiningOp<top::WeightOp>();
  auto zp_data = zp_op.read<uint8_t>();
  auto new_zp_type = RankedTensorType::get(
      // {N, K * 8 / (int)q_group_size},
      zp_op.getType().cast<RankedTensorType>().getShape(),
      rewriter.getIntegerType(8, false));
  auto new_zp_value = top::WeightOp::create(op, "zp", *zp_data, new_zp_type)
                          .getDefiningOp<top::WeightOp>();
  operands.push_back(new_zp_value);

  // lowering bias
  auto bias_value = op.getBias();
  auto bias_op = dyn_cast<top::WeightOp>(bias_value.getDefiningOp());
  if (bias_op) {
    operands.push_back(bias_op.clone_f16(op));
  } else {
    auto noneOp = module::getNoneOp(op);
    operands.push_back(noneOp);
  }

  std::vector<NamedAttribute> attrs;
  auto weight_bits_attr =
      rewriter.getNamedAttr("weight_bits", op.getWeightBitsAttr());
  attrs.push_back(weight_bits_attr);

  auto w_transpose_attr =
      rewriter.getNamedAttr("w_transpose", op.getRightTransposeAttr());
  attrs.push_back(w_transpose_attr);

  auto q_group_size_attr =
      rewriter.getNamedAttr("q_group_size", op.getQGroupSizeAttr());
  attrs.push_back(q_group_size_attr);

  bool is_4bit = op.getWeightBits() == 4;
  bool has_nonzero_zp = false;
  if (is_unsigned && !is_4bit) {
    auto zp_data = op.getZp().getDefiningOp<top::WeightOp>().read<uint8_t>();
    for (auto z : *zp_data) {
      if (z != 0) {
        has_nonzero_zp = true;
        break;
      }
    }
  }
  auto sign_attr = rewriter.getNamedAttr(
      "sign", rewriter.getBoolAttr(is_4bit || !is_unsigned || has_nonzero_zp));
  attrs.push_back(sign_attr);

  rewriter.replaceOpWithNewOp<tpu::A16MatMulOp>(op, newType, operands, attrs);
}

void A16MatMulLowering::LoweringF8(PatternRewriter &rewriter,
                                   top::A16MatMulOp op) const {
  llvm_unreachable("Not implement");
}

void A16MatMulLowering::LoweringQuantized(PatternRewriter &rewriter,
                                          top::A16MatMulOp op) const {
  llvm_unreachable("Not implement");
}

} // namespace bm1684x
} // namespace tpu_mlir

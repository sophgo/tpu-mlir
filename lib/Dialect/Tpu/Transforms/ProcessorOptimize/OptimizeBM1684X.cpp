//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "Common.h"
#include "tpu_mlir/Backend/BM168x/BM168x.h"
#include "tpu_mlir/Dialect/Tpu/Transforms/DevParallel/DistributeUtils.h"
#include "tpu_mlir/Support/Float16.h"
#include "tpu_mlir/Support/LutFunc.h"
#include "tpu_mlir/Support/RewriterConfigUtils.h"
#include <cmath>
#include <limits>

using namespace llvm;
using namespace tpu_mlir::backend;
namespace tpu_mlir {

namespace bm1684x {
// Two consecutive int8 LUTs compose into one: the backend indexes signed
// values as bytes, so the 256-entry tables merge without changing results.
class FuseLutLutPattern : public OpRewriterPatternEx<tpu::LutOp> {
public:
  FuseLutLutPattern(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::LutOp>(context, "FuseLutLutPattern", benefit) {
  }

protected:
  LogicalResult
  matchAndRewriteImpl(tpu::LutOp op,
                      mlir::PatternRewriter &rewriter) const override {
    auto first = op.getInput().getDefiningOp<tpu::LutOp>();
    if (!first || !first->hasOneUse())
      return failure();

    auto first_input_type = module::getStorageType(first.getInput());
    auto first_output_type = module::getStorageType(first.getOutput());
    auto second_input_type = module::getStorageType(op.getInput());
    auto second_output_type = module::getStorageType(op.getOutput());
    if (!first_input_type.isInteger(8) || !first_output_type.isInteger(8) ||
        !second_input_type.isInteger(8) || !second_output_type.isInteger(8)) {
      return failure();
    }

    // Signedness must match the LUT interpreter; unsigned tables use a
    // different index convention and are left untouched.
    auto first_input_int = first_input_type.dyn_cast<IntegerType>();
    auto first_output_int = first_output_type.dyn_cast<IntegerType>();
    auto second_input_int = second_input_type.dyn_cast<IntegerType>();
    auto second_output_int = second_output_type.dyn_cast<IntegerType>();
    if (!first_input_int || !first_output_int || !second_input_int ||
        !second_output_int || !first_input_int.isSigned() ||
        !first_output_int.isSigned() || !second_input_int.isSigned() ||
        !second_output_int.isSigned()) {
      return failure();
    }

    auto first_table = first.getTable().getDefiningOp<top::WeightOp>();
    auto second_table = op.getTable().getDefiningOp<top::WeightOp>();
    if (!first_table || !second_table)
      return failure();
    auto first_table_type =
        first.getTable().getType().cast<RankedTensorType>().getElementType();
    auto second_table_type =
        op.getTable().getType().cast<RankedTensorType>().getElementType();
    auto first_table_int = first_table_type.dyn_cast<IntegerType>();
    auto second_table_int = second_table_type.dyn_cast<IntegerType>();
    if (!first_table_int || !second_table_int || !first_table_int.isSigned() ||
        !second_table_int.isSigned() || first_table_int.getWidth() != 8 ||
        second_table_int.getWidth() != 8) {
      return failure();
    }

    auto first_data = first_table.read<int8_t>();
    auto second_data = second_table.read<int8_t>();
    if (!first_data || !second_data || first_data->size() != 256 ||
        second_data->size() != 256)
      return failure();

    std::vector<int8_t> composed(256);
    for (int i = 0; i < 256; ++i) {
      int next = static_cast<int>(first_data->at(i));
      if (next < 0)
        next += 256;
      composed[i] = second_data->at(next);
    }

    auto table_type = op.getTable().getType().cast<RankedTensorType>();
    auto composed_table =
        top::WeightOp::create(op, "composed", composed, table_type);
    rewriter.updateRootInPlace(op, [&]() {
      op->setOperand(0, first.getInput());
      op->setOperand(1, composed_table);
    });
    rewriter.eraseOp(first);
    return success();
  }
};

// A quantized LUT followed only by dequantizing Cast can use an F16 table
// directly, removing the full-size int8 result and the Cast kernel.
class FuseLutCastPattern : public OpRewriterPatternEx<tpu::LutOp> {
public:
  FuseLutCastPattern(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::LutOp>(context, "FuseLutCastPattern",
                                        benefit) {}

protected:
  LogicalResult
  matchAndRewriteImpl(tpu::LutOp op,
                      mlir::PatternRewriter &rewriter) const override {
    if (!op.getOutput().hasOneUse() ||
        !module::isUniformQuantized(op.getOutput()))
      return failure();
    auto cast = dyn_cast<tpu::CastOp>(*op.getOutput().user_begin());
    if (!cast || !cast->hasOneUse() || !cast.getWithScale() ||
        !module::getStorageType(cast.getOutput()).isF16())
      return failure();

    auto lut_type = module::getStorageType(op.getOutput());
    if (!lut_type.isSignedInteger(8))
      return failure();
    auto table = op.getTable().getDefiningOp<top::WeightOp>();
    if (!table || !module::getStorageType(op.getTable()).isSignedInteger(8))
      return failure();
    auto table_data = table.read<int8_t>();
    if (!table_data || table_data->size() != 256)
      return failure();

    auto qtype = module::getUniformQuantizedType(op.getOutput());
    std::vector<float> f16_table(256);
    const float scale = F16(static_cast<float>(qtype.getScale()));
    const float zero_point = static_cast<float>(qtype.getZeroPoint());
    for (int i = 0; i < 256; ++i) {
      // This is exactly the Common Cast INT8 -> F16 expression:
      // F16(F16(scale) * F16(raw - zero_point)).
      f16_table[i] =
          F16(scale * F16(static_cast<float>(table_data->at(i)) - zero_point));
    }

    auto f16_table_value = top::WeightOp::create_float(
        op, "dequant", f16_table, module::getShape(op.getTable()),
        rewriter.getF16Type());
    rewriter.setInsertionPoint(op);
    auto new_lut = rewriter.create<tpu::LutOp>(
        op.getLoc(), cast.getOutput().getType(),
        ArrayRef<Value>{op.getInput(), f16_table_value});
    rewriter.replaceOp(cast, new_lut.getOutput());
    rewriter.eraseOp(op);
    return success();
  }
};

class MatMulHdimBatchPattern : public OpRewriterPatternEx<tpu::MatMulOp> {
  // Case0: MatMul -> Reshape -> Permute(0213)   (Swin/ViT QKV head split etc.)
  // Case1: Permute -> MatMul <- Permute
  // Case2: Reshape -> MatMul <- Permute
  // Case3: Left    -> MatMul <- Permute
  // Case4: Permute -> MatMul <- Tile <- Permute
public:
  MatMulHdimBatchPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::MatMulOp>(context, "MatMulHdimBatchPattern",
                                           benifit) {}

protected:
  LogicalResult
  matchAndRewriteImpl(tpu::MatMulOp op,
                      mlir::PatternRewriter &rewriter) const override {
    auto userIt = op.getOutput().user_begin();
    if (userIt != op.getOutput().user_end()) {
      auto _nextOp_ = *userIt;
      if (_nextOp_ && isa<tpu::RequantIntAxisOp>(
                          _nextOp_)) { // First do MatMulRequantIntFusion and
                                       // then do MatMulHdimBatchPattern
        auto RequantIntAxis_Op = dyn_cast<tpu::RequantIntAxisOp>(_nextOp_);
        auto Fuse_Rq_Axis = RequantIntAxis_Op.getFuseRqAxis();
        if (Fuse_Rq_Axis)
          return failure();
      }
    }
    int flag_swap = 0;

    //  if (module::isAsymmetric()) {
    //    return failure();
    //  }

    // 1. Define Left and Right
    auto left = op.getInput();
    auto right = op.getRight();
    auto stype = module::getStorageType(left);
    auto hdim_is_batch = op.getHdimIsBatch();

    // Case0: fold trailing Reshape + Permute(0213) into MatMul with
    // hdim_is_batch. Top canonicalize (e.g. MatmulWithPermuteAndSplit) may
    // erase an inner Permute; this output-side chain must still be recognized
    // for weight MatMuls where inputs are not wrapped by Permute.
    if (!stype.isF32() && !hdim_is_batch && op->hasOneUse()) {
      auto reshape_op = dyn_cast<tpu::ReshapeOp>(*op->user_begin());
      if (reshape_op && reshape_op->hasOneUse()) {
        auto permute_op = dyn_cast<tpu::PermuteOp>(*reshape_op->user_begin());
        if (permute_op) {
          auto order = module::getI64Array(permute_op.getOrder());
          if (order && order->size() == 4 && order->at(0) == 0 &&
              order->at(1) == 2 && order->at(2) == 1 && order->at(3) == 3) {
            auto mshape = module::getShape(op.getOutput());
            auto rshape = module::getShape(reshape_op.getOutput());
            auto pshape = module::getShape(permute_op.getOutput());
            if (mshape.size() == 4 && rshape.size() == 4 &&
                mshape[0] == rshape[0] && mshape[1] == rshape[1] &&
                mshape[3] == rshape[2] * rshape[3] && pshape.size() == 4 &&
                pshape[0] == rshape[0] && pshape[1] == rshape[2] &&
                pshape[2] == rshape[1] && pshape[3] == rshape[3]) {
              op->setAttr("hdim_is_batch", rewriter.getBoolAttr(true));
              module::setShape(op->getResult(0), pshape);
              permute_op.getOutput().replaceAllUsesWith(op.getOutput());
              rewriter.eraseOp(permute_op);
              rewriter.eraseOp(reshape_op);
              module::setLocSuffix(op, "hdim_is_batch");
              return success();
            }
          }
        }
      }
    }

    if (stype.isF32() || hdim_is_batch) {
      return failure();
    }

    // 2. Check Left and Right
    auto l_is_weight = module::isWeight(left);
    auto r_is_weight = module::isWeight(right);
    if (l_is_weight && r_is_weight) {
      return failure();
    }
    auto l_op = left.getDefiningOp();
    auto r_op = right.getDefiningOp();
    if (!isa<tpu::PermuteOp>(l_op) && !isa<tpu::PermuteOp>(r_op)) {
      return failure();
    }
    // eliminate Tile
    if (isa<tpu::TileOp>(r_op)) {
      auto tile_op = dyn_cast<tpu::TileOp>(r_op);
      if (!isa<tpu::PermuteOp>(tile_op.getOperand(0).getDefiningOp())) {
        return failure();
      }
      auto permute_op =
          dyn_cast<tpu::PermuteOp>(tile_op.getOperand(0).getDefiningOp());
      rewriter.replaceAllUsesWith(tile_op->getResult(0),
                                  permute_op->getResult(0));
      rewriter.eraseOp(tile_op);
      r_op = permute_op;
    }

    // 3. Convert MatMul to HdimBatch MatMul
    if (!l_is_weight && !r_is_weight) {
      // When Left and Right is Tensor

      auto l_output_shape = module::getShape(l_op->getResult(0));
      auto r_output_shape = module::getShape(r_op->getResult(0));
      if (l_output_shape.size() < 3 || r_output_shape.size() < 3) {
        return failure();
      }
      // Swap Left and Right
      if (isa<tpu::PermuteOp>(l_op) && !isa<tpu::PermuteOp>(r_op) &&
          l_output_shape[2] == r_output_shape[2]) {
        std::swap(l_op, r_op);
        flag_swap = 1;
      }

      if (isa<tpu::PermuteOp>(l_op) && isa<tpu::PermuteOp>(r_op)) {
        // Case1
        // Left  -> Permute -\              Left  -\
        //                   ->  MatMul ->         -> MatMul
        // Right -> Permute -/              Right -/
        auto l_trans_op = dyn_cast<tpu::PermuteOp>(l_op);
        auto r_trans_op = dyn_cast<tpu::PermuteOp>(r_op);
        if (!l_trans_op->hasOneUse() || !r_trans_op->hasOneUse()) {
          return failure();
        }
        auto l_order = module::getI64Array(l_trans_op.getOrder());
        auto r_order = module::getI64Array(r_trans_op.getOrder());
        if (false == (l_order->size() == 4 && l_order->at(0) == 0 &&
                      l_order->at(1) == 2 && r_order->size() == 4 &&
                      r_order->at(0) == 0 && r_order->at(1) == 2)) {
          return failure();
        }
        auto l_trans = op.getLeftTranspose();
        auto r_trans = op.getRightTranspose();
        if (l_order->at(2) == 3 && l_order->at(3) == 1) {
          l_trans = !l_trans;
        }
        if (r_order->at(2) == 3 && r_order->at(3) == 1) {
          r_trans = !r_trans;
        }
        if (l_trans == true && r_trans == false) {
          std::vector<int64_t> new_l_order = {0, 3, 2, 1};
          l_trans_op->setAttr("order", rewriter.getI64ArrayAttr(new_l_order));
          auto l_input_type =
              l_trans_op.getInput().getType().cast<RankedTensorType>();
          auto l_input_shape = module::getShape(l_trans_op.getInput());
          std::vector<int64_t> new_l_output_shape;
          for (auto idx : new_l_order) {
            new_l_output_shape.push_back(l_input_shape[idx]);
          }
          auto new_l_output_type = RankedTensorType::get(
              new_l_output_shape, l_input_type.getElementType());
          l_trans_op.getResult().setType(new_l_output_type);
          module::setLocSuffix(l_trans_op, "reorder");
          op->setAttr("hdim_is_batch", rewriter.getBoolAttr(!hdim_is_batch));
          op->setOperand(1, r_trans_op.getInput());
          rewriter.eraseOp(r_trans_op);
        } else {
          op->setAttr("hdim_is_batch", rewriter.getBoolAttr(!hdim_is_batch));
          op->setAttr("left_transpose", rewriter.getBoolAttr(l_trans));
          op->setAttr("right_transpose", rewriter.getBoolAttr(r_trans));
          op->setOperand(0, l_trans_op.getInput());
          op->setOperand(1, r_trans_op.getInput());
          rewriter.eraseOp(l_trans_op);
          rewriter.eraseOp(r_trans_op);
        }
      } else if (isa<tpu::PermuteOp>(l_op) && isa<tpu::CastOp>(r_op)) {
        // Case1.1
        // Left  ->       Permute -\              Left        -\
        //                          ->  MatMul ->               -> MatMul
        // Right -> Permute(cast) -/              Right (cast)-/

        auto l_trans_op = dyn_cast<tpu::PermuteOp>(l_op);
        auto r_cast_op = dyn_cast<tpu::CastOp>(r_op);
        auto r_trans_op =
            dyn_cast<tpu::PermuteOp>(r_cast_op.getInput().getDefiningOp());
        if (!r_trans_op) {
          return failure();
        }
        if (!l_trans_op->hasOneUse() || !r_trans_op->hasOneUse()) {
          return failure();
        }
        auto l_order = module::getI64Array(l_trans_op.getOrder());
        auto r_order = module::getI64Array(r_trans_op.getOrder());
        if (false == (l_order->size() == 4 && l_order->at(0) == 0 &&
                      l_order->at(1) == 2 && r_order->size() == 4 &&
                      r_order->at(0) == 0 && r_order->at(1) == 2)) {
          return failure();
        }
        auto l_trans = op.getLeftTranspose();
        auto r_trans = op.getRightTranspose();
        if (l_order->at(2) == 3 && l_order->at(3) == 1) {
          l_trans = !l_trans;
        }
        if (r_order->at(2) == 3 && r_order->at(3) == 1) {
          r_trans = !r_trans;
        }
        auto r_cast_output_type =
            r_cast_op.getResult().getType().cast<RankedTensorType>();
        auto r_permute_input = r_trans_op.getInput();
        auto r_permute_input_shape = module::getShape(r_permute_input);
        auto target_elem_type = r_cast_output_type.getElementType();
        auto new_r_castop = rewriter.create<tpu::CastOp>(
            r_cast_op.getLoc(),
            RankedTensorType::get(r_permute_input_shape, target_elem_type),
            r_permute_input);
        if (l_trans == true && r_trans == false) {
          std::vector<int64_t> new_l_order = {0, 3, 2, 1};
          l_trans_op->setAttr("order", rewriter.getI64ArrayAttr(new_l_order));
          auto l_input_type =
              l_trans_op.getInput().getType().cast<RankedTensorType>();
          auto l_input_shape = module::getShape(l_trans_op.getInput());
          std::vector<int64_t> new_l_output_shape;
          for (auto idx : new_l_order) {
            new_l_output_shape.push_back(l_input_shape[idx]);
          }
          auto new_l_output_type = RankedTensorType::get(
              new_l_output_shape, l_input_type.getElementType());
          l_trans_op.getResult().setType(new_l_output_type);
          module::setLocSuffix(l_trans_op, "reorder");
          op->setAttr("hdim_is_batch", rewriter.getBoolAttr(!hdim_is_batch));
          op->setOperand(1, new_r_castop.getInput());
          rewriter.eraseOp(r_cast_op);
          rewriter.eraseOp(r_trans_op);
        } else {
          op->setAttr("hdim_is_batch", rewriter.getBoolAttr(!hdim_is_batch));
          op->setAttr("left_transpose", rewriter.getBoolAttr(l_trans));
          op->setAttr("right_transpose", rewriter.getBoolAttr(r_trans));
          op->setOperand(0, l_trans_op.getInput());
          op->setOperand(1, new_r_castop.getOutput());
          rewriter.eraseOp(r_cast_op);
          rewriter.eraseOp(l_trans_op);
          rewriter.eraseOp(r_trans_op);
        }
      }

      else if (isa<tpu::ReshapeOp>(l_op) && isa<tpu::PermuteOp>(r_op)) {
        // Case2
        // Left  -> Reshape -\              Left(+ Reshape)-\
        //                   ->  MatMul ->                  -> MatMul
        // Right -> Permute -/              Right          -/
        auto l_trans_op = dyn_cast<tpu::ReshapeOp>(l_op);
        auto r_trans_op = dyn_cast<tpu::PermuteOp>(r_op);
        if (!l_trans_op->hasOneUse() || !r_trans_op->hasOneUse()) {
          return failure();
        }

        auto r_order = module::getI64Array(r_trans_op.getOrder());
        auto r_shape = module::getShape(r_trans_op.getOutput());
        auto r_in_shape = module::getShape(r_trans_op.getInput());
        auto l_in_shape = module::getShape(l_trans_op.getInput());
        auto l_out_shape = module::getShape(l_trans_op.getOutput());
        if (false == (r_order->size() == 4 && r_order->at(0) == 0 &&
                      r_order->at(1) == 2 && l_out_shape[1] == r_shape[1] &&
                      l_in_shape[1] == l_out_shape[2])) {
          return failure();
        }

        auto l_trans = op.getLeftTranspose();
        auto r_trans = op.getRightTranspose();
        if (r_order->at(2) == 3 && r_order->at(3) == 1) {
          r_trans = !r_trans;
        }

        // Check Shape (left.shape[-1] == right.shape[-2])
        bool remove_reshape = l_in_shape.size() == l_out_shape.size();
        if (!(l_in_shape.size() >= 2 && r_in_shape.size() >= 2))
          return failure();
        int l_K_dim = l_in_shape.size() - 1 - l_trans - l_trans * hdim_is_batch;
        int r_K_dim = r_in_shape.size() - 2 + r_trans +
                      r_trans * hdim_is_batch - hdim_is_batch;
        if (l_in_shape[l_K_dim] != r_in_shape[r_K_dim]) {
          if (l_out_shape.size() == 4 && l_out_shape[2] == 1) {
            std::vector<int64_t> new_l_shape = l_out_shape;
            new_l_shape[2] = l_out_shape[1];
            new_l_shape[1] = 1;
            module::setShape(l_trans_op.getOutput(), new_l_shape);
            l_trans_op.getOutput().dump();
            remove_reshape = false;
            l_out_shape = module::getShape(l_trans_op.getOutput());
          } else {
            return failure();
          }
        }

        if (!hdim_is_batch && l_in_shape.size() > 2 && r_in_shape.size() > 2) {
          int min_len = std::min(remove_reshape * l_in_shape.size() +
                                     (1 - remove_reshape) * l_out_shape.size(),
                                 r_in_shape.size());
          for (int i = 0; i < min_len - 2; i++) {
            int ls;
            if (remove_reshape)
              ls = l_in_shape[l_in_shape.size() - 3 - i];
            else
              ls = l_out_shape[l_out_shape.size() - 3 - i];
            int rs = r_in_shape[r_in_shape.size() - 3 - i];
            if (!(ls == rs || ls == 1 || rs == 1)) {
              return failure();
            }
          }
        }

        // Define Param
        op->setAttr("hdim_is_batch", rewriter.getBoolAttr(!hdim_is_batch));
        op->setAttr("left_transpose", rewriter.getBoolAttr(false));
        op->setAttr("right_transpose", rewriter.getBoolAttr(r_trans));
        if (remove_reshape) {
          op->setOperand(0, l_trans_op.getInput());
          rewriter.eraseOp(l_trans_op);
        }
        op->setOperand(1, r_trans_op.getInput());
        rewriter.eraseOp(r_trans_op);
      } else if (!isa<tpu::PermuteOp>(l_op) && isa<tpu::PermuteOp>(r_op)) {
        // Case3
        // Left  ->         -\              Left  Permute -\
        //                   ->  MatMul ->                -> MatMul
        // Right -> Permute -/              Right         -/
        auto l_trans_op = l_op;
        auto r_trans_op = dyn_cast<tpu::PermuteOp>(r_op);
        if (!l_trans_op->hasOneUse() || !r_trans_op->hasOneUse()) {
          return failure();
        }

        auto r_order = module::getI64Array(r_trans_op.getOrder());
        auto r_shape = module::getShape(r_trans_op.getOutput());
        auto l_shape = module::getShape(l_trans_op->getResult(0));
        if (false == (r_order->size() == 4 && r_order->at(0) == 0 &&
                      r_order->at(1) == 2 && l_shape[1] == r_shape[1])) {
          return failure();
        }
        auto op_name = module::getName(l_op->getResult(0)).str();
        // Add ReshapeOp or PermuteOp
        Operation *new_l_trans_op;

        std::vector<NamedAttribute> attrs;
        std::vector<int64_t> out_order = {0, 2, 1, 3};
        auto l_trans_type = RankedTensorType::get(
            {l_shape[0], l_shape[2], l_shape[1], l_shape[3]},
            module::getElementType(left));
        attrs.push_back(rewriter.getNamedAttr(
            "order", rewriter.getI64ArrayAttr(out_order)));
        new_l_trans_op = rewriter.create<tpu::PermuteOp>(
            NameLoc::get(rewriter.getStringAttr(op_name + "_permute")),
            l_trans_type,
            ValueRange{l_trans_op->getResult(0), module::getNoneOp(op)}, attrs);
        auto r_trans = op.getRightTranspose();
        if (r_order->at(2) == 3 && r_order->at(3) == 1) {
          r_trans = !r_trans;
        }

        // Define Param
        op->setAttr("hdim_is_batch", rewriter.getBoolAttr(!hdim_is_batch));
        op->setAttr("left_transpose", rewriter.getBoolAttr(false));
        op->setAttr("right_transpose", rewriter.getBoolAttr(r_trans));
        op->setOperand(0, new_l_trans_op->getResult(0));
        op->setOperand(1, r_trans_op.getInput());
        rewriter.eraseOp(r_trans_op);
      } else {
        return failure();
      }
    } else if (l_is_weight || r_is_weight) {
      // When Left or Right is weight
      auto trans_op = r_is_weight
                          ? dyn_cast<tpu::PermuteOp>(left.getDefiningOp())
                          : dyn_cast<tpu::PermuteOp>(right.getDefiningOp());
      auto weight_op = l_is_weight ? left.getDefiningOp<top::WeightOp>()
                                   : right.getDefiningOp<top::WeightOp>();
      if (!weight_op->hasOneUse()) {
        return failure();
      }
      if (!(trans_op && trans_op->hasOneUse())) {
        return failure();
      }

      auto order = module::getI64Array(trans_op.getOrder());
      if (false ==
          (order->size() == 4 && order->at(0) == 0 && order->at(1) == 2)) {
        return failure();
      }
      auto l_trans = op.getLeftTranspose();
      auto r_trans = op.getRightTranspose();
      if (r_is_weight && order->at(2) == 3 && order->at(3) == 1) {
        l_trans = !l_trans;
      }
      if (l_is_weight && order->at(2) == 3 && order->at(3) == 1) {
        r_trans = !r_trans;
      }
      if (l_trans == true && r_trans == false) {
        // mm2 not support l_trans && !r_trans
        return failure();
      }

      // transpose the weight
      auto weight_type = module::getStorageType(weight_op.getOutput());
      auto weight_shape = module::getShape(weight_op.getOutput());
      if (weight_shape.size() != 4) {
        return failure();
      }
      if (weight_type.isInteger(8)) {
        auto weight_data = weight_op.read<uint8_t>();
        auto weight_trans =
            std::make_shared<std::vector<uint8_t>>(weight_data->size(), 0);
        function_permute(weight_data->data(), weight_trans->data(),
                         weight_shape, {0, 2, 1, 3});
        std::vector<int64_t> weight_new_shape = {
            weight_shape[0], weight_shape[2], weight_shape[1], weight_shape[3]};
        rewriter.setInsertionPointAfter(op);
        auto type = RankedTensorType::get(weight_new_shape, weight_type);
        auto new_weight = top::WeightOp::create<uint8_t>(op, "transposed",
                                                         *weight_trans, type);
        op->setOperand(0, l_is_weight ? new_weight : trans_op.getInput());
        op->setOperand(1, r_is_weight ? new_weight : trans_op.getInput());
      } else if (weight_type.isF16() || weight_type.isBF16()) {
        auto weight_data = weight_op.read<uint16_t>();
        auto weight_trans =
            std::make_shared<std::vector<uint16_t>>(weight_data->size(), 0);
        function_permute(weight_data->data(), weight_trans->data(),
                         weight_shape, {0, 2, 1, 3});
        std::vector<int64_t> weight_new_shape = {
            weight_shape[0], weight_shape[2], weight_shape[1], weight_shape[3]};
        rewriter.setInsertionPointAfter(op);
        auto type = RankedTensorType::get(weight_new_shape, weight_type);
        auto new_weight = top::WeightOp::create<uint16_t>(op, "transposed",
                                                          *weight_trans, type);
        op->setOperand(0, l_is_weight ? new_weight : trans_op.getInput());
        op->setOperand(1, r_is_weight ? new_weight : trans_op.getInput());
      } else {
        llvm_unreachable("Weight type error!");
      }

      op->setAttr("hdim_is_batch", rewriter.getBoolAttr(!hdim_is_batch));
      op->setAttr("left_transpose", rewriter.getBoolAttr(l_trans));
      op->setAttr("right_transpose", rewriter.getBoolAttr(r_trans));

      rewriter.eraseOp(trans_op);
      rewriter.eraseOp(weight_op);
    } else {
      return failure();
    }

    // 4. Modify matmul out shape and name
    auto mat_out = op->getResult(0);
    auto trans_type = mat_out.getType();
    auto out_shape = module::getShape(mat_out);
    std::vector<int64_t> new_out_shape(4, 0);
    new_out_shape[0] = out_shape[0];
    new_out_shape[1] = out_shape[2];
    new_out_shape[2] = out_shape[1];
    new_out_shape[3] = out_shape[3];
    module::setShape(mat_out, new_out_shape);
    auto ori_loc = op->getLoc();
    module::setLocSuffix(op, "hdim_is_batch");

    // 5. Add Transpose(0,2,1,3) to output
    rewriter.setInsertionPointAfter(op);
    std::vector<NamedAttribute> attrs;
    std::vector<int64_t> out_order = {0, 2, 1, 3};
    if (flag_swap && !hdim_is_batch) {
      out_order[2] = 3;
      out_order[3] = 1;
    }
    attrs.push_back(
        rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(out_order)));
    auto trans_op = rewriter.create<tpu::PermuteOp>(
        ori_loc, trans_type, ValueRange{mat_out, module::getNoneOp(op)}, attrs);
    rewriter.replaceAllUsesExcept(mat_out, trans_op->getResult(0), trans_op);
    return success();
  }
};

class MatMulLeftReusePattern : public OpRewriterPatternEx<tpu::MatMulOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  MatMulLeftReusePattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::MatMulOp>(context, "MatMulLeftReusePattern",
                                           benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::MatMulOp op,
                                    PatternRewriter &rewriter) const override {
    auto in_op = op.getInput().getDefiningOp();
    if (in_op->hasOneUse()) {
      op.setLeftReuse(0);
    } else {
      op.setLeftReuse(1);
    }
    return failure();
  }
};

/*
  Do:
    Reshape
            + MatMul -->>  MatMul
    Reshape

  When:
      Reshape (1,N,K) -> (1,1,N,K) or (1,N,K) -> (1,N,1,K)
*/
class MatMulRemoveReshapePattern : public OpRewriterPatternEx<tpu::MatMulOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  MatMulRemoveReshapePattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::MatMulOp>(
            context, "MatMulRemoveReshapePattern", benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::MatMulOp op,
                                    PatternRewriter &rewriter) const override {
    auto hdim_is_batch = op.getHdimIsBatch();
    if (hdim_is_batch) {
      return failure();
    }
    auto left_op =
        dyn_cast_or_null<tpu::ReshapeOp>(op.getInput().getDefiningOp());
    auto right_op =
        dyn_cast_or_null<tpu::ReshapeOp>(op.getRight().getDefiningOp());
    if (!(left_op && left_op->hasOneUse()))
      return failure();
    if (!(right_op && right_op->hasOneUse()))
      return failure();

    if (module::getShape(left_op.getInput()).size() !=
        module::getShape(right_op.getInput()).size())
      return failure();

    if (module::getShape(left_op.getInput()).size() <= 2) {
      return failure();
    }

    auto reshape_is_unsqueeze = [](tpu::ReshapeOp reshape_op) {
      std::vector<int64_t> in_shape = module::getShape(reshape_op.getInput());
      std::vector<int64_t> out_shape = module::getShape(reshape_op.getOutput());
      std::vector<int64_t> in_set;
      for (auto in : in_shape) {
        if (in != 1)
          in_set.emplace_back(in);
      }
      std::vector<int64_t> out_set;
      for (auto out : out_shape) {
        if (out != 1)
          out_set.emplace_back(out);
      }
      return (out_shape.size() > in_shape.size() && in_set == out_set);
    };

    if (!reshape_is_unsqueeze(left_op) || !reshape_is_unsqueeze(right_op))
      return failure();

    op.setOperand(0, left_op.getInput());
    op.setOperand(1, right_op.getInput());
    rewriter.eraseOp(left_op);
    rewriter.eraseOp(right_op);
    return success();
  }
};

/**
 * Improve uArchRate of matmul: significant perf benefit in f16/bf16 case
 * A @ B = (B^T @ A^T)^T
 *
 * original input shape = (1, 1, K)
 * original weight shape = (1, K, N)
 * original output shape = (1, 1, N)
 * step1. Matmul(input, weight, bias) -> Reshape(Matmul(Transpose(weight),
 * Reshape(input), bias))
 *
 *
 * after apply pattern:
 * new weight shape = (1, N, K)
 * new input shape = (1, K, 1)
 * new output shape = (1, N, 1) -reshape-> (1, 1, N)
 */
class MatmulUsePermutePattern : public OpRewriterPatternEx<tpu::MatMulOp> {
public:
  MatmulUsePermutePattern(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::MatMulOp>(context, "MatmulUsePermutePattern",
                                           benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::MatMulOp op,
                                    PatternRewriter &rewriter) const override {
    Value input = op.getInput();
    if (!module::getElementType(input).isa<Float16Type, BFloat16Type>()) {
      return failure();
    }
    if (op.getLeftTranspose() || op.getRightTranspose() ||
        op.getOutputTranspose() || op.getHdimIsBatch()) {
      return failure();
    }
    std::vector<tpu::MatMulOp> sameMatmuls;
    auto inputShape = module::getShape(input);
    if (!isa<top::WeightOp>(op->getOperand(1).getDefiningOp()) ||
        inputShape.size() != 3 || inputShape[0] != 1 || inputShape[1] != 1) {
      return failure();
    }

    // Find all MatMulOps with the same input
    for (auto user : input.getUsers()) {
      if (auto matmulOp = dyn_cast<tpu::MatMulOp>(user)) {
        if (matmulOp.getInput() == input) {
          if (!isa<top::WeightOp>(matmulOp->getOperand(1).getDefiningOp())) {
            continue;
          }
          sameMatmuls.push_back(matmulOp);
        }
      } else {
        return failure();
      }
    }

    if (sameMatmuls.size() == 0) {
      return failure();
    }

    for (auto matmul : sameMatmuls) {
      auto right = matmul.getRight();
      auto right_name = module::getName(right).str();
      auto rightShape = module::getShape(right);
      if (rightShape.size() != 2) {
        return failure();
      }
      auto row = rightShape[0];
      auto col = rightShape[1];
      auto new_right_type =
          RankedTensorType::get({col, row}, module::getElementType(right));
      auto weight_data = right.getDefiningOp<top::WeightOp>().read<uint16_t>();
      // transpose the weight data
      auto trans_weight =
          std::make_shared<std::vector<uint16_t>>(weight_data->size());
      for (int i = 0; i < col; ++i) {
        for (int j = 0; j < row; ++j) {
          (*trans_weight)[i * row + j] = (*weight_data)[j * col + i];
        }
      }

      auto new_right = top::WeightOp::create(matmul, right_name + "_trans",
                                             *trans_weight, new_right_type);
      matmul.setOperand(0, new_right);
    }

    rewriter.setInsertionPointAfter(input.getDefiningOp());
    auto in_reshape_op = rewriter.create<tpu::ReshapeOp>(
        NameLoc::get(
            rewriter.getStringAttr(module::getName(input) + "_reshape")),
        RankedTensorType::get({inputShape[0], inputShape[2], inputShape[1]},
                              module::getElementType(input)),
        ValueRange{input, module::getNoneOp(op)});

    for (auto matmul : sameMatmuls) {
      matmul.setOperand(1, in_reshape_op.getOutput());

      auto resultShape = module::getShape(matmul.getResult());
      // auto oriType = matmul.getResult().getType();
      matmul.getResult().setType(RankedTensorType::get(
          {resultShape[0], resultShape[2], resultShape[1]},
          module::getElementType(matmul.getResult())));

      rewriter.setInsertionPointAfter(matmul);

      auto reshapeType = RankedTensorType::get(
          resultShape, module::getElementType(matmul.getResult()));
      auto matmul_name = module::getName(matmul.getOutput());
      module::setLoc(matmul.getResult(), NameLoc::get(rewriter.getStringAttr(
                                             matmul_name + "_prereshape")));
      auto mm_reshape_op = rewriter.create<tpu::ReshapeOp>(
          NameLoc::get(rewriter.getStringAttr(matmul_name)), reshapeType,
          ValueRange{matmul.getOutput()});

      matmul.getOutput().replaceAllUsesExcept(mm_reshape_op.getOutput(),
                                              {mm_reshape_op});
    }

    return success();
  }
};

/**
 * Use together with MatmulUsePermutePattern
 *
 * Matmul(weight1, input1, bias1) - \                                        /
 * ... Matmul(weight2, input2, bias2) -  | -> concat(B1..Bn) X A -> Slice x n ->
 * - ... Matmul(weight3, input3, bias3) - / \ ...
 *
 */
class MultipleSameActivationMatmulMergePattern
    : public OpRewriterPatternEx<tpu::MatMulOp> {
public:
  MultipleSameActivationMatmulMergePattern(mlir::MLIRContext *context,
                                           int benefit)
      : OpRewriterPatternEx<tpu::MatMulOp>(
            context, "MultipleSameActivationMatmulMergePattern", benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::MatMulOp op,
                                    PatternRewriter &rewriter) const override {
    auto none = module::getNoneOp(op);
    if (op->getUsers().empty()) {
      return failure();
    }

    auto input = op.getOperand(1);
    if (!module::getElementType(input).isa<BFloat16Type, Float16Type>()) {
      return failure();
    }
    if (isa<top::WeightOp>(input.getDefiningOp())) {
      return failure();
    }
    auto inputShape = module::getShape(input);
    if (inputShape.size() != 3 || inputShape[2] != 1 || inputShape[0] != 1) {
      return failure();
    }

    // weight shape may differ
    std::vector<int> weight_rows;
    auto weight_col = inputShape[1];
    std::vector<tpu::MatMulOp> sameMatmuls;
    std::vector<Value> mmWeights;
    std::vector<Value> mmBiases;

    std::vector<std::shared_ptr<std::vector<uint16_t>>> weight_data_set;
    std::vector<std::shared_ptr<std::vector<uint16_t>>> bias_data_set;
    // Find all MatMulOps with the same input
    bool is_first_mm = true;
    Operation *first_mm = none;
    for (auto user : input.getUsers()) {
      if (auto matmulOp = dyn_cast<tpu::MatMulOp>(user)) {
        if (matmulOp.getRight() == input &&
            !module::isNone(matmulOp.getBias()) &&
            isa<top::WeightOp>((matmulOp.getBias()).getDefiningOp())) {
          if (auto cur_weight_op = dyn_cast<top::WeightOp>(
                  (matmulOp.getOperands()[0]).getDefiningOp())) {
            if (is_first_mm) {
              is_first_mm = false;
              first_mm = user;
            } else if (!module::areAttributesEqual(first_mm, user)) {
              return failure();
            }
            weight_rows.push_back(
                module::getShape(cur_weight_op.getResult())[0]);
            weight_data_set.push_back(cur_weight_op.read<uint16_t>());
            auto bias_op =
                cast<top::WeightOp>((matmulOp.getBias()).getDefiningOp());
            std::shared_ptr<std::vector<uint16_t>> bias_data;
            if (module::getElementType(bias_op.getOutput())
                    .isa<Float32Type>()) {
              auto f32_bias = bias_op.read<float>();
              auto count = f32_bias->size();
              bias_data = std::make_shared<std::vector<uint16_t>>(count);
#pragma omp parallel for schedule(static, omp_schedule(count))
              for (uint32_t i = 0; i < count; i++) {
                bias_data->at(i) =
                    module::getElementType(input).isa<Float16Type>()
                        ? f32_to_f16(f32_bias->at(i))
                        : f32_to_bf16(f32_bias->at(i));
              }
            } else {
              bias_data = bias_op.read<uint16_t>();
            }
            bias_data_set.push_back(bias_data);
            sameMatmuls.push_back(matmulOp);
            mmWeights.push_back(matmulOp.getOperand(0));
            mmBiases.push_back(matmulOp.getBias());
          } else {
            return failure();
          }

        } else {
          return failure();
        }
      } else {
        return failure();
      }
    }

    if (sameMatmuls.size() <= 1) {
      return failure();
    }

    rewriter.setInsertionPointAfter(input.getDefiningOp());
    // step1. concat weight, get shape (size*N) x K
    std::string weight_name =
        module::getName(op.getOperands()[0]).str() + "_merged_weight";
    auto new_weight_row =
        std::accumulate(weight_rows.begin(), weight_rows.end(), 0);
    auto weight_type =
        RankedTensorType::get({new_weight_row, weight_col},
                              module::getElementType(op.getOperands()[0]));
    auto weight_size = weight_type.getNumElements();
    auto weight_data = std::make_shared<std::vector<uint16_t>>(weight_size, 0);

    int offset = 0;
    for (int i = 0; i < weight_rows.size(); i++) {
      std::copy_n(weight_data_set[i]->begin(), weight_rows[i] * weight_col,
                  weight_data->begin() + offset);
      offset += weight_rows[i] * weight_col;
    }
    offset = 0;
    auto wret = module::weightFile().addTensor(
        weight_name, (uint16_t *)weight_data->data(), weight_type);
    assert(succeeded(wret));
    auto weight_value = rewriter.create<top::WeightOp>(
        NameLoc::get(rewriter.getStringAttr(weight_name)), weight_type,
        ValueRange{});

    // step2. concat bias, get shape (size*N)
    std::string bias_name =
        module::getName(op.getBias()).str() + "_merged_bias";
    auto bias_type = RankedTensorType::get(
        {new_weight_row}, module::getElementType(op.getOperands()[0]));
    auto bias_size = bias_type.getNumElements();
    auto bias_data = std::make_shared<std::vector<uint16_t>>(bias_size, 0);
    for (int i = 0; i < weight_rows.size(); i++) {
      std::copy_n(bias_data_set[i]->begin(), weight_rows[i],
                  bias_data->begin() + offset);
      offset += weight_rows[i];
    }
    auto bret = module::weightFile().addTensor(
        bias_name, (uint16_t *)bias_data->data(), bias_type);
    assert(succeeded(bret));
    auto bias_value = rewriter.create<top::WeightOp>(
        NameLoc::get(rewriter.getStringAttr(bias_name)), bias_type,
        ValueRange{});
    // step3. create new large MatMulOp, W(N_new x K) @ Ipt(1 x K x 1) +
    // B(N_new) => R(1 x N_new)
    auto newMatmulOp = rewriter.create<tpu::MatMulOp>(
        NameLoc::get(rewriter.getStringAttr(
            module::getName(op.getOutput()).str() + "_merged")),
        RankedTensorType::get({1, new_weight_row, 1},
                              module::getElementType(op.getOutput())),
        ValueRange{weight_value, input, none, none, none}, op->getAttrs());

    auto resultShape = module::getShape(newMatmulOp.getResult());
    rewriter.setInsertionPointAfter(newMatmulOp);
    auto reshapeType =
        RankedTensorType::get({resultShape[0], resultShape[2], resultShape[1]},
                              module::getElementType(newMatmulOp.getResult()));
    auto reshapeOp = rewriter.create<tpu::ReshapeOp>(
        NameLoc::get(rewriter.getStringAttr(
            module::getName(newMatmulOp.getOutput()) + "_new_reshape")),
        reshapeType, ValueRange{newMatmulOp.getOutput()});

    auto add_loc = NameLoc::get(rewriter.getStringAttr(
        module::getName(reshapeOp.getOperation()).str() + "_add"));
    auto add_op = rewriter.create<tpu::AddOp>(
        add_loc, reshapeType,
        mlir::ValueRange{reshapeOp.getOutput(), bias_value});
    // step4. slice each original MatMulOp
    std::vector<Operation *> operands;
    auto sliceOffset = 0;
    for (size_t i = 0; i < sameMatmuls.size(); ++i) {
      std::vector<NamedAttribute> attrs;
      attrs.push_back(
          rewriter.getNamedAttr("axes", rewriter.getI64ArrayAttr({0, 1, 2})));
      attrs.push_back(rewriter.getNamedAttr(
          "ends", rewriter.getI64ArrayAttr({1, 1, weight_rows[i]})));
      attrs.push_back(rewriter.getNamedAttr(
          "offset", rewriter.getI64ArrayAttr({0, 0, sliceOffset})));
      attrs.push_back(
          rewriter.getNamedAttr("steps", rewriter.getI64ArrayAttr({1, 1, 1})));
      rewriter.setInsertionPointAfter(add_op);

      auto slice_type = RankedTensorType::get(
          {1, 1, weight_rows[i]}, module::getElementType(add_op.getOutput()));
      auto slice_value =
          rewriter
              .create<tpu::SliceOp>(
                  sameMatmuls[i]->getLoc(), slice_type,
                  ValueRange{add_op.getOutput(), none, none, none, none}, attrs)
              .getResult();

      auto reshape_op = dyn_cast<tpu::ReshapeOp>(
          *sameMatmuls[i].getOutput().getUsers().begin());
      reshape_op.getOutput().replaceAllUsesWith(slice_value);
      auto ori_loc = reshape_op.getLoc();
      rewriter.eraseOp(reshape_op);
      slice_value.setLoc(ori_loc);
      sliceOffset += weight_rows[i];
    }

    for (auto op : sameMatmuls) {
      rewriter.eraseOp(op);
    }

    for (auto operand : mmWeights) {
      rewriter.eraseOp(operand.getDefiningOp());
    }

    for (auto operand : mmBiases) {
      rewriter.eraseOp(operand.getDefiningOp());
    }

    return success();
  }
};

// transform group conv to normal conv, when int8/f16/bf16 &&
// input_c<=ic_parallel && isBM1684XFamily()
class GroupConv2NormalConv : public OpRewriterPatternEx<tpu::Conv2DOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;

  GroupConv2NormalConv(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::Conv2DOp>(context, "GroupConv2NormalConv",
                                           benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::Conv2DOp op,
                                    PatternRewriter &rewriter) const override {
    if (!(module::isBM1684XFamily() || module::isBM1690Family()) ||
        !module::isWeight(op.getFilter())) {
      return failure();
    }
    auto data_type = module::getStorageType(op.getFilter());
    if (!(data_type.isBF16() || data_type.isF16() || data_type.isInteger(8))) {
      return failure();
    }
    auto attrs = op.parseParam();
    if (attrs.groups == 1) {
      return failure();
    }
    int ic_parallel = BM168x::ic_num(data_type.getIntOrFloatBitWidth() / 8);
    if (attrs.ic > ic_parallel) {
      return failure();
    }

    if (data_type.isUnsignedInteger(8)) {
      updateFilter<uint8_t>(op, attrs);
    } else if (data_type.isInteger(8)) {
      updateFilter<int8_t>(op, attrs);
    } else {
      updateFilter<uint16_t>(op, attrs);
    }
    op.setGroup(1);
    return success();
  }

private:
  template <typename T>
  void updateFilter(tpu::Conv2DOp op, const conv_attr_t &p) const {
    int gic = p.ic / p.groups;
    int goc = p.oc / p.groups;
    int old_ic_num = gic * p.kh * p.kw;
    int new_ic_num = p.ic * p.kh * p.kw;
    auto filterOp = cast<top::WeightOp>(op.getFilter().getDefiningOp());
    auto filter_data = filterOp.read<T>();
    auto filter_size = filter_data->size();
    auto new_data = std::make_shared<std::vector<T>>(filter_size * p.groups,
                                                     op.getKernelZp());
    for (int i = 0; i < p.oc; i++) {
      auto begin = filter_data->begin() + old_ic_num * i;
      auto end = begin + old_ic_num;
      int group_idx = i / goc;
      auto to = new_data->begin() + new_ic_num * i + old_ic_num * group_idx;
      std::copy(begin, end, to);
    }
    auto new_type =
        module::getTypeLike(op.getFilter(), {p.oc, p.ic, p.kh, p.kw});
    auto new_filter =
        top::WeightOp::create(op, "filter_g2normal", *new_data, new_type);
    op->setOperand(1, new_filter);
  }
};

// reorder op when transpose is before mulconst/cast/softmax to optimize bert
// TODO: may be merged into PermuteReorderPattern
class PermuteAddWeightReorderPattern
    : public OpRewriterPatternEx<tpu::PermuteOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  PermuteAddWeightReorderPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(
            context, "PermuteAddWeightReorderPattern", benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {
    //  if (module::isAsymmetric()) {
    //    return failure();
    //  }

    if (op->hasOneUse() == false) {
      return failure();
    }
    std::vector<int64_t> ps = {0, 2, 1, 3};
    auto order = module::getI64Array(op.getOrder());
    if (*order != ps) {
      return failure();
    }

    auto in_shape = module::getShape(op.getInput());
    auto out_shape = module::getShape(op.getOutput());
    auto nextOp = *op.getOutput().user_begin();
    if (nextOp->hasOneUse() == false) {
      return failure();
    }
    if (auto add_op = dyn_cast<tpu::AddOp>(nextOp)) {
      /**
       * weight        ->         permuted_weight   ->
       *               -> Add =>                    -> Add -> perm
       * input -> perm ->         input             ->
       *
       */
      auto inB = add_op.getInputs()[1];
      if (!module::isWeight(inB)) {
        return failure();
      }
      std::vector<int64_t> inB_shape = module::getShape(inB);
      std::vector<int64_t> new_inB_shape = {inB_shape[0], inB_shape[2],
                                            inB_shape[1], inB_shape[3]};
      auto newType = module::getTypeLike(inB, new_inB_shape);
      auto weight_op = inB.getDefiningOp<top::WeightOp>();
      auto weight_type = module::getElementType(weight_op.getOutput());
      if (weight_type.isF16() || weight_type.isBF16()) {
        auto weight_data = weight_op.read<uint16_t>();
        auto weight_tp =
            std::make_shared<std::vector<uint16_t>>(weight_data->size(), 0);
        function_permute(weight_data->data(), weight_tp->data(), inB_shape, ps);
        auto weight = tpu_mlir::top::WeightOp::create<uint16_t>(
            add_op, "transposed_add_weight", *weight_tp, newType);
        add_op.setOperand(1, weight);
      } else if (weight_type.isF32()) {
        auto weight_data = weight_op.read<float>();
        auto weight_tp =
            std::make_shared<std::vector<float>>(weight_data->size(), 0);
        function_permute(weight_data->data(), weight_tp->data(), inB_shape, ps);
        auto weight = tpu_mlir::top::WeightOp::create<float>(
            add_op, "transposed_add_weight", *weight_tp, newType);
        add_op.setOperand(1, weight);
      } else if (weight_type.isInteger(8)) {
        auto weight_data = weight_op.read<uint8_t>();
        auto weight_tp =
            std::make_shared<std::vector<uint8_t>>(weight_data->size(), 0);
        function_permute(weight_data->data(), weight_tp->data(), inB_shape, ps);
        auto weight = tpu_mlir::top::WeightOp::create<uint8_t>(
            add_op, "transposed_add_weight", *weight_tp, newType);
        add_op.setOperand(1, weight);
      }

      newType = RankedTensorType::get(
          in_shape, module::getElementType(add_op.getOutput()));
      add_op.getOutput().setType(newType);
      op.replaceAllUsesWith(op.getInput());
      rewriter.setInsertionPointAfter(add_op);
      newType = RankedTensorType::get(
          out_shape, module::getElementType(add_op.getOutput()));
      auto out_loc = add_op.getLoc(); // keep out location unchanged.
      module::setLocSuffix(add_op, "_trans");
      std::vector<NamedAttribute> attrs;
      attrs.push_back(
          rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(ps)));
      auto new_op = rewriter.create<tpu::PermuteOp>(
          out_loc, newType,
          ValueRange{add_op.getOutput(), module::getNoneOp(add_op)}, attrs);
      rewriter.replaceAllUsesExcept(add_op.getOutput(), new_op.getOutput(),
                                    {new_op});
      rewriter.eraseOp(op);
      return success();
    } else if (auto mul_op = dyn_cast<tpu::MulOp>(nextOp)) {
      auto inB = mul_op.getInputs()[1];
      if (!module::isWeight(inB)) {
        return failure();
      }
      auto inB_shape = module::getShape(inB);
      if (inB_shape.size() < 2) {
        return failure();
      }
      std::vector<int64_t> new_inB_shape = {inB_shape[0], inB_shape[2],
                                            inB_shape[1], inB_shape[3]};
      module::setShape(inB, new_inB_shape);
      Value mul_out = mul_op.getOutput();
      module::setShape(mul_out, in_shape);

      op.replaceAllUsesWith(op.getInput());
      rewriter.setInsertionPointAfter(mul_op);
      auto newType = module::getTypeLike(mul_out, out_shape);
      auto out_loc = mul_op.getLoc(); // keep out location unchanged.
      module::setLocSuffix(mul_op, "trans");
      std::vector<NamedAttribute> attrs;
      attrs.push_back(
          rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(ps)));
      auto new_op = rewriter.create<tpu::PermuteOp>(
          out_loc, newType, ValueRange{mul_out, module::getNoneOp(mul_op)},
          attrs);
      rewriter.replaceAllUsesExcept(mul_out, new_op.getOutput(), {new_op});
      rewriter.eraseOp(op);
      return success();
    }

    return failure();
  }
};

class PermuteRopeWeightReorderPattern
    : public OpRewriterPatternEx<tpu::PermuteOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  PermuteRopeWeightReorderPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(
            context, "PermuteRopeWeightReorderPattern", benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {
    //  if (module::isAsymmetric()) {
    //    return failure();
    //  }

    if (op->hasOneUse() == false) {
      return failure();
    }
    std::vector<int64_t> ps = {0, 2, 1, 3};
    auto order = module::getI64Array(op.getOrder());
    if (*order != ps) {
      return failure();
    }

    auto in_shape = module::getShape(op.getInput());
    auto out_shape = module::getShape(op.getOutput());
    auto nextOp = *op.getOutput().user_begin();
    if (nextOp->hasOneUse() == false) {
      return failure();
    }
    if (auto rope_op = dyn_cast<tpu::RopeOp>(nextOp)) {
      if (rope_op.getIsPermuteOptimize()) {
        return failure();
      }
      /**
       * weight        ->         permuted_weight   ->
       *               -> Rope =>                    -> Rope -> perm
       * input -> perm ->         input             ->
       *
       */
      // #############################  inW0   ###############################
      auto inW0 = rope_op.getInput2();
      std::vector<int64_t> inW0_shape = module::getShape(inW0);
      std::vector<int64_t> new_inW0_shape = {inW0_shape[0], inW0_shape[2],
                                             inW0_shape[1], inW0_shape[3]};
      auto newType = module::getTypeLike(inW0, new_inW0_shape);

      if (module::isWeight(inW0)) {
        auto weight0_op = inW0.getDefiningOp<top::WeightOp>();
        auto weight0_type = module::getElementType(weight0_op.getOutput());
        if (weight0_type.isF16() || weight0_type.isBF16()) {
          auto weight0_data = weight0_op.read<uint16_t>();
          auto weight0_tp =
              std::make_shared<std::vector<uint16_t>>(weight0_data->size(), 0);
          function_permute(weight0_data->data(), weight0_tp->data(), inW0_shape,
                           ps);
          auto weight0 = tpu_mlir::top::WeightOp::create<uint16_t>(
              rope_op, "transposed_rope_weight0", *weight0_tp, newType);
          rope_op.setOperand(1, weight0);
        } else if (weight0_type.isF32()) {
          auto weight0_data = weight0_op.read<float>();
          auto weight0_tp =
              std::make_shared<std::vector<float>>(weight0_data->size(), 0);
          function_permute(weight0_data->data(), weight0_tp->data(), inW0_shape,
                           ps);
          auto weight0 = tpu_mlir::top::WeightOp::create<float>(
              rope_op, "transposed_rope_weight0", *weight0_tp, newType);
          rope_op.setOperand(1, weight0);
        } else if (weight0_type.isInteger(8)) {
          auto weight0_data = weight0_op.read<uint8_t>();
          auto weight0_tp =
              std::make_shared<std::vector<uint8_t>>(weight0_data->size(), 0);
          function_permute(weight0_data->data(), weight0_tp->data(), inW0_shape,
                           ps);
          auto weight0 = tpu_mlir::top::WeightOp::create<uint8_t>(
              rope_op, "transposed_rope_weight0", *weight0_tp, newType);
          rope_op.setOperand(1, weight0);
        }
      } else {
        auto rope_name = module::getName(rope_op.getOutput()).str();
        auto reshape_loc =
            module::getLocLike(inW0, "_reshape_" + rope_name + "_w0");

        rewriter.setInsertionPoint(rope_op);
        auto reshape_op = rewriter.create<tpu::ReshapeOp>(reshape_loc, newType,
                                                          ValueRange{inW0});
        rope_op.setOperand(1, reshape_op.getOutput());
      }

      // #############################  inW1   ###############################
      auto inW1 = rope_op.getInput3();
      std::vector<int64_t> inW1_shape = module::getShape(inW1);
      std::vector<int64_t> new_inW1_shape = {inW1_shape[0], inW1_shape[2],
                                             inW1_shape[1], inW1_shape[3]};
      auto newType1 = module::getTypeLike(inW1, new_inW1_shape);

      if (module::isWeight(inW1)) {
        auto weight1_op = inW1.getDefiningOp<top::WeightOp>();
        auto weight1_type = module::getElementType(weight1_op.getOutput());
        if (weight1_type.isF16() || weight1_type.isBF16()) {
          auto weight1_data = weight1_op.read<uint16_t>();
          auto weight1_tp =
              std::make_shared<std::vector<uint16_t>>(weight1_data->size(), 0);
          function_permute(weight1_data->data(), weight1_tp->data(), inW1_shape,
                           ps);
          auto weight1 = tpu_mlir::top::WeightOp::create<uint16_t>(
              rope_op, "transposed_rope_weight1", *weight1_tp, newType1);
          rope_op.setOperand(2, weight1);
        } else if (weight1_type.isF32()) {
          auto weight1_data = weight1_op.read<float>();
          auto weight1_tp =
              std::make_shared<std::vector<float>>(weight1_data->size(), 0);
          function_permute(weight1_data->data(), weight1_tp->data(), inW1_shape,
                           ps);
          auto weight1 = tpu_mlir::top::WeightOp::create<float>(
              rope_op, "transposed_rope_weight1", *weight1_tp, newType1);
          rope_op.setOperand(2, weight1);
        } else if (weight1_type.isInteger(8)) {
          auto weight1_data = weight1_op.read<uint8_t>();
          auto weight1_tp =
              std::make_shared<std::vector<uint8_t>>(weight1_data->size(), 0);
          function_permute(weight1_data->data(), weight1_tp->data(), inW1_shape,
                           ps);
          auto weight1 = tpu_mlir::top::WeightOp::create<uint8_t>(
              rope_op, "transposed_rope_weight1", *weight1_tp, newType1);
          rope_op.setOperand(2, weight1);
        }
      } else {
        auto rope_name = module::getName(rope_op.getOutput()).str();
        auto reshape_loc =
            module::getLocLike(inW1, "_reshape_" + rope_name + "_w1");

        rewriter.setInsertionPoint(rope_op);
        auto reshape_op = rewriter.create<tpu::ReshapeOp>(reshape_loc, newType1,
                                                          ValueRange{inW1});
        rope_op.setOperand(2, reshape_op.getOutput());
      }

      rope_op->setAttr("is_permute_optimize", rewriter.getBoolAttr(true));

      newType = RankedTensorType::get(
          in_shape, module::getElementType(rope_op.getOutput()));
      rope_op.getOutput().setType(newType);
      op.replaceAllUsesWith(op.getInput());
      rewriter.setInsertionPointAfter(rope_op);
      newType = RankedTensorType::get(
          out_shape, module::getElementType(rope_op.getOutput()));
      auto out_loc = rope_op.getLoc(); // keep out location unchanged.
      module::setLocSuffix(rope_op, "_trans");
      std::vector<NamedAttribute> attrs;
      attrs.push_back(
          rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(ps)));
      auto new_op = rewriter.create<tpu::PermuteOp>(
          out_loc, newType,
          ValueRange{rope_op.getOutput(), module::getNoneOp(rope_op)}, attrs);
      rewriter.replaceAllUsesExcept(rope_op.getOutput(), new_op.getOutput(),
                                    {new_op});
      rewriter.eraseOp(op);
      return success();
    }
    return failure();
  }
};

// reorder op when transpose is before mulconst
// permute order = {0,2,3,1}
class PermuteMulconstSwap : public OpRewriterPatternEx<tpu::PermuteOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  PermuteMulconstSwap(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(context, "PermuteMulconstSwap",
                                            benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {

    if (op->hasOneUse() == false) {
      return failure();
    }
    std::vector<int64_t> ps = {0, 2, 3, 1};
    auto order = module::getI64Array(op.getOrder());
    if (*order != ps) {
      return failure();
    }

    auto in_shape = module::getShape(op.getInput());
    auto out_shape = module::getShape(op.getOutput());
    auto nextOp = *op.getOutput().user_begin();
    if (nextOp->hasOneUse() == false) {
      return failure();
    }
    if (nextOp->getNumResults() != 1) {
      return failure();
    }
    auto next_nextOp = *nextOp->getResult(0).getUsers().begin();
    auto matmul_op = dyn_cast_or_null<tpu::MatMulOp>(next_nextOp);
    if (matmul_op) {
      auto matmul_op = dyn_cast<tpu::MatMulOp>(next_nextOp);
      auto left = matmul_op.getInput();
      if (!isa<tpu::PermuteOp>(left.getDefiningOp())) {
        return failure();
      }
    } else {
      return failure();
    }

    if (isa<tpu::MulShiftOp, tpu::MulConstOp>(nextOp)) {
      auto mulconst_or_mulshift_op = nextOp;
      Value mulconst_or_mulshift_out = nextOp->getOpResult(0);
      module::setShape(mulconst_or_mulshift_out, in_shape);
      op.replaceAllUsesWith(op.getInput());
      rewriter.setInsertionPointAfter(mulconst_or_mulshift_op);
      auto newType = module::getTypeLike(mulconst_or_mulshift_out, out_shape);
      auto out_loc =
          mulconst_or_mulshift_op->getLoc(); // keep out location unchanged.
      module::setLocSuffix(mulconst_or_mulshift_op, "trans");
      std::vector<NamedAttribute> attrs;
      attrs.push_back(
          rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(ps)));
      auto new_op = rewriter.create<tpu::PermuteOp>(
          out_loc, newType,
          ValueRange{mulconst_or_mulshift_out,
                     module::getNoneOp(mulconst_or_mulshift_op)},
          attrs);
      rewriter.replaceAllUsesExcept(mulconst_or_mulshift_out,
                                    new_op.getOutput(), {new_op});
      rewriter.eraseOp(op);
      return success();
    }
    return failure();
  }
};

/**
 * input0 + Permute \              => input0           \
 *                   => MaskedFill =>                   => MaskedFill + Permute
 * input1           /              => input1 + Permute /
 */
class MaskedFillPermuteMove : public OpRewriterPatternEx<tpu::MaskedFillOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  MaskedFillPermuteMove(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::MaskedFillOp>(context, "MaskedFillPermuteMove",
                                               benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::MaskedFillOp op,
                                    PatternRewriter &rewriter) const override {
    auto input_shape = module::getShape(op.getBrn());
    auto condition_shape = module::getShape(op.getCond());
    if (input_shape != condition_shape) {
      return failure();
    }
    auto op_name = module::getName(op.getOutput()).str();
    if (op_name.find("_masked_fill") != std::string::npos) {
      return failure();
    }
    auto none_op = module::getNoneOp(op);
    std::vector<bool> is_permute;
    assert(op->getNumOperands() == 2);
    tpu::PermuteOp permute_op;
    for (auto opd : op->getOperands()) {
      Operation *op_ = opd.getDefiningOp();
      if (isa<tpu::PermuteOp>(op_)) {
        is_permute.push_back(true);
        permute_op = dyn_cast<tpu::PermuteOp>(op_);
      } else {
        is_permute.push_back(false);
      }
    }
    if (is_permute[0] == is_permute[1]) {
      return failure();
    }
    auto permute_attr = permute_op->getAttrs();
    auto permute_order = *module::getI64Array(permute_op.getOrder());
    std::vector<int64_t> inv_order(permute_order.size());
    for (int i = 0; i < permute_order.size(); ++i) {
      inv_order[permute_order[i]] = i;
    }
    int need_permute = is_permute[0] ? 1 : 0;
    auto need_permute_op = op->getOperand(need_permute);

    auto type = permute_op.getInput().getType();
    auto name = module::getName(need_permute_op);
    std::vector<NamedAttribute> attrs;

    attrs.push_back(
        rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(inv_order)));

    int user_count = 0;
    for (auto j : need_permute_op.getUsers()) {
      if (isa<tpu::PermuteOp>(j)) {
        user_count++;
      }
    }
    auto loc = NameLoc::get(rewriter.getStringAttr(name.str() + "_permute" +
                                                   std::to_string(user_count)));
    auto new_permute_op = rewriter.create<tpu::PermuteOp>(
        loc, type, ValueRange{need_permute_op, none_op}, attrs);
    auto masked_fill_attrs = op->getAttrs();
    loc = NameLoc::get(
        rewriter.getStringAttr(module::getName(need_permute_op).str() +
                               "_masked_fill" + std::to_string(user_count)));
    Value cond, brn;
    if (is_permute[0]) {
      cond = permute_op.getInput();
      brn = new_permute_op.getOutput();
    } else {
      cond = new_permute_op.getOutput();
      brn = permute_op.getInput();
    }
    rewriter.setInsertionPointAfterValue(new_permute_op.getOutput());
    auto new_masked_fill_op = rewriter.create<tpu::MaskedFillOp>(
        loc, type, ValueRange{cond, brn}, masked_fill_attrs);
    rewriter.replaceAllUsesWith(permute_op, new_masked_fill_op.getOutput());
    rewriter.eraseOp(permute_op);
    rewriter.setInsertionPointAfterValue(new_masked_fill_op.getOutput());
    auto post_permute_op = rewriter.create<tpu::PermuteOp>(
        op.getLoc(), op.getOutput().getType(),
        ValueRange{new_masked_fill_op.getOutput(),
                   module::getNoneOp(new_masked_fill_op)},
        permute_attr);
    rewriter.replaceAllUsesWith(op.getOutput(), post_permute_op.getOutput());
    rewriter.eraseOp(op);
    return success();
  }
};

/**
 * Optimize for permute fuse in sam-vit-base encoder
 *
 * permute -> (reshape) -> \
 *                          Add => Add -> permute
 * permute -> (reshape) -> /
 */
class MovePermuteAfterAdd : public OpRewriterPatternEx<tpu::AddOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  MovePermuteAfterAdd(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::AddOp>(context, "MovePermuteAfterAdd",
                                        benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::AddOp op,
                                    PatternRewriter &rewriter) const override {
    auto l_op = op.getOperand(0).getDefiningOp();
    auto r_op = op.getOperand(1).getDefiningOp();

    if (isa<tpu::ReshapeOp>(l_op) && isa<tpu::ReshapeOp>(r_op)) {
      auto l_reshape_op = cast<tpu::ReshapeOp>(l_op);
      auto r_reshape_op = cast<tpu::ReshapeOp>(r_op);
      if (!isa<tpu::PermuteOp>(l_reshape_op.getInput().getDefiningOp()) ||
          !isa<tpu::PermuteOp>(r_reshape_op.getInput().getDefiningOp())) {
        return failure();
      }
      if (!MoveReshapeAfterAdd(l_reshape_op, r_reshape_op, op, rewriter)) {
        return failure();
      }
      l_op = op.getOperand(0).getDefiningOp();
      r_op = op.getOperand(1).getDefiningOp();
    }

    auto l_permute_op = dyn_cast<tpu::PermuteOp>(l_op);
    auto r_permute_op = dyn_cast<tpu::PermuteOp>(r_op);
    if (!l_permute_op || !r_permute_op)
      return failure();
    auto l_in_shape = module::getShape(l_permute_op.getInput()).vec();
    auto r_in_shape = module::getShape(r_permute_op.getInput()).vec();
    if (l_in_shape.size() != r_in_shape.size())
      return failure();
    auto l_permute_order = *module::getI64Array(l_permute_op.getOrder());
    auto r_permute_order = *module::getI64Array(r_permute_op.getOrder());
    if (l_permute_order != r_permute_order)
      return failure();
    auto loc = op.getLoc();
    op.setOperand(0, l_permute_op.getInput());
    op.setOperand(1, r_permute_op.getInput());
    auto output = op.getOutput();
    auto output_type = output.getType();
    std::vector<int64_t> new_shape;
    for (int i = 0; i < l_in_shape.size(); ++i) {
      new_shape.push_back(std::max(l_in_shape[i], r_in_shape[i]));
    }
    module::setShape(output, new_shape);
    module::setLocSuffix(op, "before_permute");

    if (l_permute_op.getOutput().getUsers().empty()) {
      rewriter.eraseOp(l_permute_op);
    }
    if (r_permute_op.getOutput().getUsers().empty()) {
      rewriter.eraseOp(r_permute_op);
    }

    rewriter.setInsertionPointAfterValue(output);
    std::vector<NamedAttribute> attrs;
    attrs.emplace_back(rewriter.getNamedAttr(
        "order", rewriter.getI64ArrayAttr(l_permute_order)));
    auto new_permute_op = rewriter.create<tpu::PermuteOp>(
        loc, output_type, ValueRange{output, module::getNoneOp(op)}, attrs);
    rewriter.replaceAllUsesExcept(output, new_permute_op.getOutput(),
                                  new_permute_op);
    return success();
  }

private:
  bool MoveReshapeAfterAdd(tpu::ReshapeOp &l_reshape_op,
                           tpu::ReshapeOp &r_reshape_op, tpu::AddOp &add_op,
                           PatternRewriter &rewriter) const {
    if (l_reshape_op.getOutput().hasOneUse() == false ||
        r_reshape_op.getOutput().hasOneUse() == false) {
      return false;
    }
    auto l_in_shape = module::getShape(l_reshape_op.getInput()).vec();
    auto r_in_shape = module::getShape(r_reshape_op.getInput()).vec();
    if (l_in_shape != r_in_shape)
      return false;
    auto l_out_shape = module::getShape(l_reshape_op.getOutput()).vec();
    auto r_out_shape = module::getShape(r_reshape_op.getOutput()).vec();
    if (l_out_shape != r_out_shape)
      return false;
    auto loc = add_op.getLoc();
    add_op.setOperand(0, l_reshape_op.getInput());
    add_op.setOperand(1, r_reshape_op.getInput());
    auto output = add_op.getOutput();
    module::setShape(output, l_in_shape);
    module::setLocSuffix(add_op, "before_reshape");

    rewriter.setInsertionPointAfterValue(output);
    auto reshape_type = module::getTypeLike(output, l_out_shape);
    auto new_reshape_op =
        rewriter.create<tpu::ReshapeOp>(loc, reshape_type, ValueRange{output});
    rewriter.replaceAllUsesExcept(output, new_reshape_op.getOutput(),
                                  new_reshape_op);
    rewriter.eraseOp(l_reshape_op);
    rewriter.eraseOp(r_reshape_op);
    return true;
  }
};

// reorder op when reshapeOp is before matmul/mulconst/cast/softmax op to
// eliminate reshapeOp
// copied from lib/Dialect/Top/Transforms/ProcessorOptimize/OptimizeBM1684X.cpp
class TpuReshapeReorderPattern : public OpRewriterPatternEx<tpu::ReshapeOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  TpuReshapeReorderPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::ReshapeOp>(context, "TpuReshapeReorderPattern",
                                            benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::ReshapeOp op,
                                    PatternRewriter &rewriter) const override {
    auto output = op.getOutput();
    if (!output.hasOneUse()) {
      return failure();
    }
    auto next_op_ = *output.user_begin();
    auto ishape = module::getShape(op.getInput());
    auto oshape = module::getShape(op.getOutput());
    if (ishape.size() == 4 && ishape[0] == 1 && ishape[1] == 1 &&
        oshape.size() == 3 && ishape[2] == oshape[1] &&
        ishape[3] == oshape[2]) {
      // InsertReshape optimize, do not shape reorder
      return failure();
    }

    if (auto next_op = dyn_cast<tpu::MatMulOp>(next_op_)) {
      // right is from Reshape too
      auto left = next_op.getInput();
      auto right = next_op.getRight();
      auto right_op_ = right.getDefiningOp();
      auto right_op = dyn_cast<tpu::ReshapeOp>(right_op_);
      if (op != left.getDefiningOp() || !right_op) {
        return failure();
      }
      // check left and right are both Reshape(n, c, h, w) --> (nxc, h, w)
      auto lshape_ = SmallVector<int64_t>(module::getShape(op.getInput()));
      auto lshape = module::getShape(left);
      if (!(lshape.size() == 3 && lshape_.size() == 4 &&
            lshape[0] == lshape_[0] * lshape_[1] && lshape[1] == lshape_[2] &&
            lshape[2] == lshape_[3])) {
        return failure();
      }
      auto rshape_ = module::getShape(right_op.getInput());
      auto rshape = SmallVector<int64_t>(module::getShape(right));
      if (!(rshape.size() == 3 && rshape_.size() == 4 &&
            rshape[0] == rshape_[0] * rshape_[1] && rshape[1] == rshape_[2] &&
            rshape[2] == rshape_[3])) {
        return failure();
      }
      if (lshape_[0] != rshape_[0] || lshape_[1] != rshape_[1]) {
        return failure();
      }

      // remove left and right ReshapeOp
      op.replaceAllUsesWith(op.getInput());
      right_op.replaceAllUsesWith(right_op.getInput());

      // Update MatMul output shape
      // and update loc to avoid comparing
      auto next_out = next_op.getOutput();
      auto ori_out_type = next_out.getType();
      auto oshape = module::getShape(next_out);
      std::vector<int64_t> new_oshape{lshape_[0], lshape_[1], oshape[1],
                                      oshape[2]};
      module::setShape(next_out, new_oshape);
      auto ori_loc = next_op.getLoc();
      module::setLocSuffix(next_op, "Reshape");

      // Add ReshapeOp after MatMul
      rewriter.setInsertionPointAfterValue(next_out);
      auto new_reshape_op = rewriter.create<tpu::ReshapeOp>(
          ori_loc, ori_out_type, ValueRange{next_out});
      rewriter.replaceAllUsesExcept(next_out, new_reshape_op.getOutput(),
                                    new_reshape_op);
      rewriter.eraseOp(op);
      rewriter.eraseOp(right_op);
      return success();
    } else if (isa<tpu::MulConstOp, tpu::CastOp, tpu::SoftmaxOp>(next_op_)) {
      // check input is Reshape(n, c, h, w) --> (nxc, h, w)
      auto next_ishape = module::getShape(op.getOutput());
      if (!(next_ishape.size() == 3 && ishape.size() == 4 &&
            next_ishape[0] == ishape[0] * ishape[1] &&
            next_ishape[1] == ishape[2] && next_ishape[2] == ishape[3])) {
        return failure();
      }
      // check next_op param
      if (auto next_op = dyn_cast<tpu::SoftmaxOp>(next_op_)) {
        int64_t axis = next_op.getAxis();
        if (axis != 2 || axis == -1) {
          return failure();
        }
      }

      // remove ReshapeOp
      op.replaceAllUsesWith(op.getInput());

      // update next_op output shape and modify loc name to avoid comparing
      auto next_out = next_op_->getResult(0);
      auto ori_out_type = next_out.getType();
      auto ori_loc = next_op_->getLoc();
      module::setShape(next_out, ishape);
      module::setLocSuffix(next_op_, "Reshape");

      // Add ReshapeOp after MulConst/Cast/Softmax
      rewriter.setInsertionPointAfterValue(next_out);
      auto new_reshape_op = rewriter.create<tpu::ReshapeOp>(
          ori_loc, ori_out_type, ValueRange{next_out});
      rewriter.replaceAllUsesExcept(next_out, new_reshape_op.getOutput(),
                                    new_reshape_op);

      if (auto next_op = dyn_cast<tpu::SoftmaxOp>(next_op_)) {
        next_op->setAttr("axis", rewriter.getSI32IntegerAttr(3));
      }
      rewriter.eraseOp(op);
      return success();
    } else if (auto next_op = dyn_cast<tpu::ReshapeOp>(next_op_)) {
      auto next_oshape = module::getShape(next_op.getOutput());
      if (ishape != next_oshape) {
        return failure();
      }

      op.replaceAllUsesWith(op.getInput());
      next_op.replaceAllUsesWith(next_op.getInput());
      rewriter.eraseOp(op);
      rewriter.eraseOp(next_op);
      return success();
    }

    return failure();
  }
};

// permute + permute or permute + reshape + permute
// copied from lib/Dialect/Top/Canonicalize/Permute.cpp (e41cc7c5)
struct PermuteFuse : public OpRewriterPatternEx<tpu::PermuteOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  PermuteFuse(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(context, "PermuteFuse", benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {
    auto in = op.getInput();
    if (in.hasOneUse() == false) {
      return failure();
    }
    auto rop = dyn_cast<tpu::ReshapeOp>(in.getDefiningOp());
    if (rop) {
      in = rop.getInput();
      if (in.hasOneUse() == false) {
        return failure();
      }
    }
    auto permute_op = dyn_cast<tpu::PermuteOp>(in.getDefiningOp());
    if (!permute_op) {
      return failure();
    }
    // op order
    std::vector<int64_t> in0_shape = module::getShape(permute_op.getInput());
    auto in0_order = module::getI64Array(permute_op.getOrder());
    std::vector<int64_t> in1_shape = module::getShape(op.getInput());
    auto in1_order = module::getI64Array(op.getOrder());
    std::vector<int64_t> out1_shape = module::getShape(op.getOutput());
    std::vector<int64_t> in0_shape_fix;
    std::vector<int64_t> in0_order_fix;
    std::vector<int64_t> out0_shape_fix;
    std::vector<int64_t> in1_shape_fix;
    std::vector<int64_t> in1_order_fix;
    int to_dim;
    for (to_dim = 2; to_dim <= 5; to_dim++) {
      auto ret = permute_reset(in0_shape, *in0_order, in0_shape_fix,
                               in0_order_fix, to_dim);
      if (ret == false) {
        continue;
      }
      ret = permute_reset(in1_shape, *in1_order, in1_shape_fix, in1_order_fix,
                          to_dim);
      if (ret == false) {
        continue;
      }
      break;
    }
    if (to_dim > 5) {
      return failure();
    }
    for (auto o : in0_order_fix) {
      out0_shape_fix.push_back(in0_shape_fix[o]);
    }
    if (in1_shape_fix != out0_shape_fix) {
      return failure();
    }
    // test
    std::vector<int64_t> origin_data;
    for (int64_t i = 0; i < to_dim; i++) {
      origin_data.push_back(i);
    }
    std::vector<int64_t> result0_data;
    for (auto o : in0_order_fix) {
      result0_data.push_back(origin_data[o]);
    }
    std::vector<int64_t> result1_data;
    for (auto o : in1_order_fix) {
      result1_data.push_back(result0_data[o]);
    }
    if (result1_data != origin_data) {
      return failure();
    }
    // bingo !
    if (out1_shape == in0_shape) {
      op.getOutput().replaceAllUsesWith(permute_op.getInput());
      rewriter.eraseOp(op);
      rewriter.eraseOp(permute_op);
    } else {
      auto loc = module::getLocLike(permute_op.getInput(), "Reshape");
      rewriter.setInsertionPoint(op);
      auto rs_op = rewriter.create<tpu::ReshapeOp>(
          loc, op.getOutput().getType(), ValueRange{permute_op.getInput()});
      op.getOutput().replaceAllUsesWith(rs_op.getOutput());
      rewriter.eraseOp(op);
    }
    if (rop) {
      rewriter.eraseOp(rop);
    }
    return success();
  }
};

// permute1 + permute2 => permute
struct PermuteFuse2 : public OpRewriterPatternEx<tpu::PermuteOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  PermuteFuse2(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(context, "PermuteFuse2", benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {
    auto in = op.getInput();
    if (in.hasOneUse() == false) {
      return failure();
    }
    auto permute_op = dyn_cast<tpu::PermuteOp>(in.getDefiningOp());
    if (!permute_op) {
      return failure();
    }
    // op order
    auto in0_order = module::getI64Array(permute_op.getOrder());
    auto in1_order = module::getI64Array(op.getOrder());
    if (in0_order == in1_order || in0_order->size() != in1_order->size()) {
      return failure();
    }
    // strict restrictions
    // if (in1_order->size() == 4) {
    //   if (false == (in1_order->at(0) == 0 && in1_order->at(1) == 1 &&
    //                 in1_order->at(2) == 3 && in1_order->at(3) == 2) ||
    //       false == (in0_order->at(0) == 0 && in0_order->at(1) == 2 &&
    //                 in0_order->at(2) == 1 && in0_order->at(3) == 3)) {
    //     return failure();
    //   }
    // }
    std::vector<int64_t> new_order;
    for (auto o : *in1_order) {
      new_order.push_back((*in0_order)[o]);
    }
    op->setAttr("order", rewriter.getI64ArrayAttr(new_order));
    permute_op.getOutput().replaceAllUsesWith(permute_op.getInput());
    rewriter.eraseOp(permute_op);
    return success();
  }
};

// Calculate `indices_coeff` for GatherElementsOp when axis != indices_dims - 1
//               / 1, i = axis
// axis_flag[i] =
//               \ 0, else
// input_stride[i] = input_shape[i-1] * ... * input_shape[0]
// indices_coeff[i0][i1]...[in-1] = i0 * input_stride[0] * axis_flag[i] + ... +
// in-1 * input_stride[n-1] * axis_flag[n-1]
struct GatherElementsPattern
    : public OpRewriterPatternEx<tpu::GatherElementsOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;

  GatherElementsPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::GatherElementsOp>(
            context, "GatherElementsPattern", benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::GatherElementsOp op,
                                    PatternRewriter &rewriter) const override {

    auto indices = op.getIndices();
    auto indices_shape = module::getShape(indices);
    auto indices_dims = indices_shape.size();
    auto axis = op.getAxis();
    if (axis == indices_dims - 1) {
      return failure();
    }
    if (!op.getIndicesCoeff().getType().isa<NoneType>()) {
      return failure();
    }
    auto input = op.getInput();
    auto input_shape = module::getShape(input);
    std::vector<Value> operands;
    operands.push_back(op.getInput());
    operands.push_back(indices);

    auto indice_type = module::getElementType(indices);
    auto type = RankedTensorType::get(indices_shape, indice_type);
    int indices_shape8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    int input_shape8[8] = {1, 1, 1, 1, 1, 1, 1, 1};

    for (int i = 0; i < indices_dims; ++i) {
      indices_shape8[i] = indices_shape[i];
      input_shape8[i] = input_shape[i];
    }
    std::vector<int> indices_coeff;

    int tmp = 0;
    // loop for 8 times
    for (int i0 = 0; i0 < indices_shape8[0]; ++i0) {
      int tmp0 = 0;
      tmp0 += axis == 0 ? 0 : i0;
      tmp0 *= input_shape8[1];
      for (int i1 = 0; i1 < indices_shape8[1]; ++i1) {
        int tmp1 = tmp0;
        tmp1 += axis == 1 ? 0 : i1;
        tmp1 *= input_shape8[2];
        for (int i2 = 0; i2 < indices_shape8[2]; ++i2) {
          int tmp2 = tmp1;
          tmp2 += axis == 2 ? 0 : i2;
          tmp2 *= input_shape8[3];
          for (int i3 = 0; i3 < indices_shape8[3]; ++i3) {
            int tmp3 = tmp2;
            tmp3 += axis == 3 ? 0 : i3;
            tmp3 *= input_shape8[4];
            for (int i4 = 0; i4 < indices_shape8[4]; ++i4) {
              int tmp4 = tmp3;
              tmp4 += axis == 4 ? 0 : i4;
              tmp4 *= input_shape8[5];
              for (int i5 = 0; i5 < indices_shape8[5]; ++i5) {
                int tmp5 = tmp4;
                tmp5 += axis == 5 ? 0 : i5;
                tmp5 *= input_shape8[6];
                for (int i6 = 0; i6 < indices_shape8[6]; ++i6) {
                  int tmp6 = tmp5;
                  tmp6 += axis == 6 ? 0 : i6;
                  tmp6 *= input_shape8[7];
                  for (int i7 = 0; i7 < indices_shape8[7]; ++i7) {
                    tmp++;
                    int tmp7 = tmp6;
                    tmp7 += i7;
                    indices_coeff.push_back(tmp7);
                    // llvm::outs() << tmp << " " << tmp7 << "\n";
                  }
                }
              }
            }
          }
        }
      }
    }

    auto indices_coeff_op =
        top::WeightOp::create(op, "indices_coeff", indices_coeff, type);
    operands.push_back(indices_coeff_op);

    operands.push_back(op.getBuffer());
    rewriter.setInsertionPointAfter(op);
    auto new_op = rewriter.create<tpu::GatherElementsOp>(
        op.getLoc(), op.getResult().getType(), operands, op->getAttrs());
    op.getOutput().replaceAllUsesWith(new_op.getOutput());
    rewriter.eraseOp(op);
    return success();
  }
};

/**
 * @brief Try insert tile since shapes cannot merge to 4d in some case
 */
template <typename TyOp>
struct TryInsertTileBinaryPattern : public OpRewriterPatternEx<TyOp> {
  // using OpRewriterPatternEx<TyOp>::OpRewriterPatternEx;
  TryInsertTileBinaryPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<TyOp>(context, "TryInsertTileBinaryPattern",
                                  benifit) {}

  bool can_be_merged(int64_t a1, int64_t a2, int64_t b1, int64_t b2) const {
    // case 0: both dims are same --- always true
    if (a1 == b1 && a2 == b2)
      return true;
    // case 1: only one dim is same --- only when another is 1 can be merged
    if ((a1 == b1 && a2 != b2 && a1 == 1) || (a1 != b1 && a2 == b2 && a2 == 1))
      return true;
    // case 2: both dims are not same --- only a or b broadcast can be merged
    if (a1 != b1 && a2 != b2 && (a1 == a2 || b1 == b2))
      return true;
    return false;
  }

  static inline void merge_two_dims(std::vector<int64_t> &ashape,
                                    std::vector<int64_t> &bshape, int dims,
                                    int d_th) {
    ashape[d_th] *= ashape[d_th + 1];
    bshape[d_th] *= bshape[d_th + 1];
    for (int i = d_th + 1; i < dims - 1; i++) {
      ashape[i] = ashape[i + 1];
      bshape[i] = bshape[i + 1];
    }
  }

  bool canMergeTo4D(const std::vector<int64_t> &ashape,
                    const std::vector<int64_t> &bshape, int shape_dim) const {
    std::vector<int64_t> ashape_(8, 1);
    std::vector<int64_t> bshape_(8, 1);
    for (int i = 0; i < ashape.size(); i++) {
      ashape_[i] = ashape[i];
    }
    for (int i = 0; i < bshape.size(); i++) {
      bshape_[i] = bshape[i];
    }
    if (shape_dim > 4) {
      int i = 0;
      while (i < shape_dim - 1) {
        if (can_be_merged(ashape_[i], ashape_[i + 1], bshape_[i],
                          bshape_[i + 1])) {
          merge_two_dims(ashape_, bshape_, shape_dim, i);
          --shape_dim;
        } else {
          ++i;
        }
        if (shape_dim == 4)
          break;
      }
    }
    return shape_dim <= 4;
  }

  bool needBroadcast(const std::vector<int64_t> &shape1,
                     const std::vector<int64_t> &shape2) const {
    int dim1 = shape1.size();
    int dim2 = shape2.size();
    int maxDim = std::max(dim1, dim2);
    for (int i = 1; i <= maxDim; ++i) {
      int size1 = (dim1 - i >= 0) ? shape1[dim1 - i] : 1;
      int size2 = (dim2 - i >= 0) ? shape2[dim2 - i] : 1;
      if (size1 != size2 && (size1 != 1 || size2 != 1)) {
        return true;
      }
    }
    return false;
  }

  static void try_insert_tile(TyOp &op, PatternRewriter &rewriter, int idx,
                              int axis, int tile) {
    Value opd = op.getOperand(idx);
    auto def_op = opd.getDefiningOp();
    auto input_shape = module::getShape(opd);
    auto newType =
        RankedTensorType::get(input_shape, module::getStorageType(opd));
    auto name = module::getName(opd).str();
    if (opd && !isa<ReturnOp>(def_op)) {
      name += "_" + module::getName(op.getOperation()).str();
    }
    name += "_tile";
    auto loc = NameLoc::get(rewriter.getStringAttr(name));
    std::vector<NamedAttribute> attrs;
    std::vector<int64_t> weight_tile(input_shape.size(), 1);
    weight_tile[axis] = tile;
    attrs.emplace_back(
        rewriter.getNamedAttr("tile", rewriter.getI64ArrayAttr(weight_tile)));
    auto tileOp = rewriter.create<tpu::TileOp>(
        loc, newType, ValueRange{opd, module::getNoneOp(opd.getDefiningOp())},
        attrs);
    op->setOperand(idx, tileOp);
    std::vector<int64_t> output_shape = input_shape;
    output_shape[axis] = tile;
    module::setShape(tileOp.getOutput(), output_shape);
  }

  static std::vector<int64_t>
  get_acscending_order_to_broadcast(const std::vector<int64_t> shape1,
                                    const std::vector<int64_t> shape2) {
    std::vector<int64_t> broadcast_axes;

    // to support different dims
    for (size_t i = 0; i < shape1.size(); ++i) {
      if ((shape1[i] != shape2[i]) && (shape1[i] == 1 || shape2[i] == 1)) {
        broadcast_axes.push_back(i);
      }
    }
    std::sort(broadcast_axes.begin(), broadcast_axes.end(),
              [&](int64_t a, int64_t b) {
                return std::max(shape1[a], shape2[a]) <
                       std::max(shape1[b], shape2[b]);
              });
    return broadcast_axes;
  }

  LogicalResult matchAndRewriteImpl(TyOp op,
                                    PatternRewriter &rewriter) const override {
    int max_allow_dim_backend = 4;
    Value out = op.getOutput();
    if (isa<ReturnOp>(op))
      return failure();
    int opd_num = op.getNumOperands();
    if (opd_num != 2)
      return failure();

    Value opd1 = op.getOperand(0);
    Value opd2 = op.getOperand(1);
    const std::vector<int64_t> shape1 = module::getShape(opd1);
    const std::vector<int64_t> shape2 = module::getShape(opd2);
    int shape_dim = std::max(shape1.size(), shape2.size());
    if (needBroadcast(shape1, shape2) &&
        !canMergeTo4D(shape1, shape2, shape_dim)) {

      for (int i = 0; i <= shape_dim - max_allow_dim_backend; ++i) {
        if (shape1[i] == shape2[i]) {
          continue;
        } else if (shape1[i] == 1) {
          try_insert_tile(op, rewriter, 0, i, shape2[i]);
        } else if (shape2[i] == 1) {
          try_insert_tile(op, rewriter, 1, i, shape1[i]);
        }
      }
      return success();
    }
    return failure();
  }
};

class Concat5dto4d : public OpRewriterPatternEx<tpu::ConcatOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  Concat5dto4d(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::ConcatOp>(context, "Concat5dto4d", benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::ConcatOp op,
                                    PatternRewriter &rewriter) const override {
    auto dims = module::getShape(op.getInputs()[0]).size();
    if (dims != 5 || op.getAxis() != 3)
      return failure();
    auto output = op.getOutput();
    auto output_shape = module::getShape(output);
    // add reshape before concat
    int i = 0;
    std::vector<Value> operands;
    // TODO: case not genaral enough, need to match all cases
    for (auto input : op.getInputs()) {
      auto input_shape = module::getShape(input);
      auto name = module::getName(input);
      if (input_shape.size() != 5 || input_shape[3] != 1) {
        return failure();
      }
      std::vector<int64_t> reshape_shape = {input_shape[0], input_shape[1],
                                            input_shape[2], input_shape[4]};
      auto reshape_type = module::getTypeLike(output, reshape_shape);
      auto loc = NameLoc::get(rewriter.getStringAttr(name.str() + "_reshape" +
                                                     std::to_string(i++)));
      rewriter.setInsertionPointAfterValue(input);
      auto reshape_op =
          rewriter.create<tpu::ReshapeOp>(loc, reshape_type, ValueRange{input});
      // input.replaceAllUsesWith(reshape_op.getOutput());
      operands.push_back(reshape_op.getOutput());
    }
    // renew concat
    rewriter.setInsertionPoint(op);
    // int64_t = op.getAxis();
    std::vector<NamedAttribute> new_attrs;
    // Assert(op.getAxis()>=2);
    std::vector<int64_t> concat_shape = {
        output_shape[0], output_shape[1], output_shape[2],
        output_shape[4] * static_cast<long>(op.getInputs().size())};
    auto concat_type = module::getTypeLike(output, concat_shape);
    new_attrs.emplace_back(rewriter.getNamedAttr(
        "axis", rewriter.getSI32IntegerAttr(op.getAxis())));
    auto concat_loc = NameLoc::get(rewriter.getStringAttr(
        module::getName(op.getOutput()).str() + "_reshape_before"));
    auto new_concat_op = rewriter.create<tpu::ConcatOp>(concat_loc, concat_type,
                                                        operands, new_attrs);
    // rewriter.replaceOp(op, new_concat_op.getOutput());
    auto reshape_type = module::getTypeLike(output, output_shape);
    rewriter.setInsertionPointAfterValue(new_concat_op.getOutput());
    auto reshape_op = rewriter.create<tpu::ReshapeOp>(
        op.getLoc(), reshape_type, ValueRange{new_concat_op.getOutput()});
    // rewriter.replaceAllUsesExcept(op.getOutput(), reshape_op.getOutput(),
    // reshape_op);
    rewriter.replaceAllUsesWith(op.getOutput(), reshape_op.getOutput());
    rewriter.eraseOp(op);

    return success();
  }
};

struct ScatterElementsPattern
    : public OpRewriterPatternEx<tpu::ScatterElementsOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;

  ScatterElementsPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::ScatterElementsOp>(
            context, "ScatterElementsPattern", benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::ScatterElementsOp op,
                                    PatternRewriter &rewriter) const override {

    auto indices = op.getIndices();
    auto indices_shape = module::getShape(indices);
    auto indices_dims = indices_shape.size();
    auto axis = op.getAxis();
    if (axis == indices_dims - 1) {
      return failure();
    }
    if (!op.getIndicesCoeff().getType().isa<NoneType>()) {
      return failure();
    }
    auto input = op.getInput();
    auto input_shape = module::getShape(input);
    std::vector<Value> operands;
    operands.push_back(op.getInput());
    operands.push_back(indices);
    operands.push_back(op.getUpdates());

    auto indice_type = module::getElementType(indices);
    auto type = RankedTensorType::get(indices_shape, indice_type);
    int indices_shape8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    int input_shape8[8] = {1, 1, 1, 1, 1, 1, 1, 1};

    for (int i = 0; i < indices_dims; ++i) {
      indices_shape8[i] = indices_shape[i];
      input_shape8[i] = input_shape[i];
    }
    std::vector<int> indices_coeff;

    int tmp = 0;
    // loop for 8 times
    for (int i0 = 0; i0 < indices_shape8[0]; ++i0) {
      int tmp0 = 0;
      tmp0 += axis == 0 ? 0 : i0;
      tmp0 *= input_shape8[1];
      for (int i1 = 0; i1 < indices_shape8[1]; ++i1) {
        int tmp1 = tmp0;
        tmp1 += axis == 1 ? 0 : i1;
        tmp1 *= input_shape8[2];
        for (int i2 = 0; i2 < indices_shape8[2]; ++i2) {
          int tmp2 = tmp1;
          tmp2 += axis == 2 ? 0 : i2;
          tmp2 *= input_shape8[3];
          for (int i3 = 0; i3 < indices_shape8[3]; ++i3) {
            int tmp3 = tmp2;
            tmp3 += axis == 3 ? 0 : i3;
            tmp3 *= input_shape8[4];
            for (int i4 = 0; i4 < indices_shape8[4]; ++i4) {
              int tmp4 = tmp3;
              tmp4 += axis == 4 ? 0 : i4;
              tmp4 *= input_shape8[5];
              for (int i5 = 0; i5 < indices_shape8[5]; ++i5) {
                int tmp5 = tmp4;
                tmp5 += axis == 5 ? 0 : i5;
                tmp5 *= input_shape8[6];
                for (int i6 = 0; i6 < indices_shape8[6]; ++i6) {
                  int tmp6 = tmp5;
                  tmp6 += axis == 6 ? 0 : i6;
                  tmp6 *= input_shape8[7];
                  for (int i7 = 0; i7 < indices_shape8[7]; ++i7) {
                    tmp++;
                    int tmp7 = tmp6;
                    tmp7 += i7;
                    indices_coeff.push_back(tmp7);
                    // llvm::outs() << tmp << " " << tmp7 << "\n";
                  }
                }
              }
            }
          }
        }
      }
    }

    auto indices_coeff_op =
        top::WeightOp::create(op, "indices_coeff", indices_coeff, type);
    operands.push_back(indices_coeff_op);

    operands.push_back(op.getBuffer());
    rewriter.setInsertionPointAfter(op);
    auto new_op = rewriter.create<tpu::ScatterElementsOp>(
        op.getLoc(), op.getResult().getType(), operands, op->getAttrs());
    op.getOutput().replaceAllUsesWith(new_op.getOutput());
    rewriter.eraseOp(op);
    return success();
  }
};

// permute + (mulconst) + add + cast + softmax + cast + permute
// -> add + cast + softmax + cast
struct PermuteFuseAddSoftmax : public OpRewriterPatternEx<tpu::PermuteOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;

  PermuteFuseAddSoftmax(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(context, "PermuteFuseAddSoftmax",
                                            benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {
    auto in = op.getInput();
    auto out = op->getResult(0);
    if (in.hasOneUse() == false) {
      return failure();
    }
    if (!op->hasOneUse()) {
      return failure();
    }
    Operation *cast_bottom_op = nullptr;
    Operation *cast_top_op = nullptr;
    auto softmax_op = dyn_cast<tpu::SoftmaxOp>(in.getDefiningOp());
    Operation *pre_op = softmax_op;
    if (!softmax_op) {
      cast_bottom_op = in.getDefiningOp();
      if (!isa<tpu::CastOp>(cast_bottom_op)) {
        return failure();
      }
      softmax_op = dyn_cast<tpu::SoftmaxOp>(
          cast_bottom_op->getOperand(0).getDefiningOp());
      if (!softmax_op) {
        return failure();
      }
      cast_top_op = softmax_op->getOperand(0).getDefiningOp();
      if (!isa<tpu::CastOp>(cast_top_op)) {
        return failure();
      }
      pre_op = cast_top_op;
    }

    auto add_op = dyn_cast<tpu::AddOp>(pre_op->getOperand(0).getDefiningOp());
    if (!add_op) {
      return failure();
    }
    auto mul_const_op =
        dyn_cast<tpu::MulConstOp>(add_op->getOperand(0).getDefiningOp());
    auto permute_op =
        dyn_cast<tpu::PermuteOp>(add_op->getOperand(0).getDefiningOp());
    if (mul_const_op) {
      permute_op =
          dyn_cast<tpu::PermuteOp>(mul_const_op->getOperand(0).getDefiningOp());
    }
    if (!permute_op) {
      return failure();
    }
    auto top_order = module::getI64Array(permute_op.getOrder());
    auto bottom_order = module::getI64Array(op.getOrder());
    if (false == (top_order->size() == 4 && top_order->at(0) == 0 &&
                  top_order->at(1) == 2 && top_order->at(2) == 1 &&
                  top_order->at(3) == 3)) {
      return failure();
    }
    if (false == (bottom_order->size() == 4 && bottom_order->at(0) == 0 &&
                  bottom_order->at(1) == 2 && bottom_order->at(2) == 1 &&
                  bottom_order->at(3) == 3)) {
      return failure();
    }
    // Define Param
    auto ori_shape = module::getShape(out);
    auto mask_shape = module::getShape(add_op->getOperand(1));
    auto mask_name = module::getName(add_op->getOperand(1)).str();
    auto add_name = module::getName(add_op.getOutput());
    if (mask_shape[1] != 1) {
      return failure();
    }

    // MulConstOp
    if (mul_const_op) {
      module::setShape(mul_const_op->getOperand(0), ori_shape);
      module::setShape(mul_const_op->getResult(0), ori_shape);
    }
    // AddOp
    module::setShape(add_op->getOperand(0), ori_shape);
    module::setShape(add_op->getResult(0), ori_shape);
    // CastOp
    if (cast_top_op) {
      module::setShape(cast_top_op->getOperand(0), ori_shape);
      module::setShape(cast_top_op->getResult(0), ori_shape);
    }
    // SoftmaxOp
    module::setShape(softmax_op->getOperand(0), ori_shape);
    module::setShape(softmax_op->getResult(0), ori_shape);
    // CastOp
    if (cast_bottom_op) {
      module::setShape(cast_bottom_op->getOperand(0), ori_shape);
      module::setShape(cast_bottom_op->getResult(0), ori_shape);
    }

    // AddOp
    rewriter.setInsertionPoint(add_op);
    auto out_add = add_op->getResult(0);
    auto new_mask_type = RankedTensorType::get(
        {mask_shape[0], mask_shape[2], mask_shape[1], mask_shape[3]},
        module::getElementType(out_add));
    if (mask_shape[1] == 1 && mask_shape[2] == 1) {
      // nothing to do
    } else {
      auto reshape_op = rewriter.create<tpu::ReshapeOp>(
          NameLoc::get(rewriter.getStringAttr(mask_name + "_" + add_name)),
          new_mask_type, add_op->getOperand(1));
      add_op->setOperand(1, reshape_op->getResult(0));
    }
    if (mul_const_op) {
      mul_const_op->setOperand(0, permute_op->getOperand(0));
    } else {
      add_op->setOperand(0, permute_op->getOperand(0));
    }
    rewriter.eraseOp(permute_op);

    // PermuteOp
    auto next_op = *op->getResult(0).user_begin();
    next_op->setOperand(0, op->getOperand(0));
    rewriter.eraseOp(op);
    return success();
  }
};

// Commute inverse 0213 permutes across a statically proven mask/Softmax
// region. This is layout motion only: no MatMul layout or arithmetic changes.
struct PermuteFuseBatchedMaskSoftmax
    : public OpRewriterPatternEx<tpu::PermuteOp> {
  PermuteFuseBatchedMaskSoftmax(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::PermuteOp>(
            context, "PermuteFuseBatchedMaskSoftmax", benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::PermuteOp last,
                                    PatternRewriter &rewriter) const override {
    auto last_order = module::getI64Array(last.getOrder());
    if (!last_order || last_order->size() != 4 || !last->hasOneUse() ||
        last_order->at(0) != 0 || last_order->at(1) != 2 ||
        last_order->at(2) != 1 || last_order->at(3) != 3 ||
        !isa<tpu::MatMulOp>(*last->user_begin()))
      return failure();

    // Match Reshape -> Add(mask) -> Reshape -> [Cast] -> Softmax
    // -> [Cast] -> Permute, backwards from the second permute.
    Operation *cast_bottom = nullptr;
    auto softmax = dyn_cast<tpu::SoftmaxOp>(last.getInput().getDefiningOp());
    Operation *pre_softmax = softmax;
    if (!softmax) {
      cast_bottom = last.getInput().getDefiningOp();
      if (!isa<tpu::CastOp>(cast_bottom))
        return failure();
      softmax =
          dyn_cast<tpu::SoftmaxOp>(cast_bottom->getOperand(0).getDefiningOp());
      if (!softmax)
        return failure();
      pre_softmax = softmax->getOperand(0).getDefiningOp();
      if (!isa<tpu::CastOp>(pre_softmax))
        return failure();
    }
    auto reshape_out =
        dyn_cast<tpu::ReshapeOp>(pre_softmax->getOperand(0).getDefiningOp());
    if (!reshape_out || !reshape_out->hasOneUse())
      return failure();
    auto add = dyn_cast<tpu::AddOp>(reshape_out.getOperand(0).getDefiningOp());
    if (!add || !add->hasOneUse())
      return failure();
    auto reshape_in =
        dyn_cast<tpu::ReshapeOp>(add.getOperand(0).getDefiningOp());
    if (!reshape_in || !reshape_in->hasOneUse())
      return failure();
    auto first =
        dyn_cast<tpu::PermuteOp>(reshape_in.getOperand(0).getDefiningOp());
    if (!first || !first->hasOneUse() || !reshape_in.getOutput().hasOneUse() ||
        !pre_softmax->hasOneUse() || !softmax->hasOneUse() ||
        (cast_bottom && !cast_bottom->hasOneUse()))
      return failure();
    auto first_order = module::getI64Array(first.getOrder());
    if (!first_order || *first_order != *last_order)
      return failure();

    auto input_shape = module::getShape(first.getInput()).vec();
    auto permuted_shape = module::getShape(first.getOutput()).vec();
    auto add_shape = module::getShape(add.getOutput()).vec();
    auto mask_shape = module::getShape(add.getOperand(1)).vec();
    if (input_shape.size() != 4 || permuted_shape.size() != 4 ||
        add_shape.size() != 5 || permuted_shape[0] != input_shape[0] ||
        permuted_shape[1] != input_shape[2] ||
        permuted_shape[2] != input_shape[1] ||
        permuted_shape[3] != input_shape[3])
      return failure();
    // The first reshape only splits the leading batch. The following three
    // dimensions remain exactly the permuted H/M/N dimensions.
    if (add_shape[0] * add_shape[1] != permuted_shape[0] ||
        add_shape[2] != permuted_shape[1] ||
        add_shape[3] != permuted_shape[2] ||
        add_shape[4] != permuted_shape[3] ||
        module::getShape(reshape_out.getOutput()).vec() != permuted_shape)
      return failure();
    std::vector<int64_t> new_add_shape = {
        add_shape[0], add_shape[1], add_shape[3], add_shape[2], add_shape[4]};
    std::vector<int64_t> new_mask_shape;
    if (mask_shape.size() > add_shape.size() ||
        !isa<top::WeightOp>(add.getOperand(1).getDefiningOp()))
      return failure();
    size_t offset = add_shape.size() - mask_shape.size();
    for (size_t i = 0; i < mask_shape.size(); ++i)
      if (mask_shape[i] != 1 && mask_shape[i] != add_shape[offset + i])
        return failure();
    std::vector<int64_t> expanded(add_shape.size(), 1);
    std::copy(mask_shape.begin(), mask_shape.end(), expanded.begin() + offset);
    if (expanded[2] != 1)
      return failure();
    new_mask_shape = {expanded[0], expanded[1], expanded[3], expanded[2],
                      expanded[4]};
    for (size_t i = 0; i < expanded.size(); ++i)
      if (new_mask_shape[i] != 1 && new_mask_shape[i] != new_add_shape[i])
        return failure();
    int64_t axis = softmax.getAxis();
    if (axis < 0)
      axis += permuted_shape.size();
    if (axis < 0 || axis >= 4 || last_order->at(axis) != axis)
      return failure();

    // Preserve every quantized element type and change only shapes/dataflow.
    module::setShape(reshape_in.getOutput(), new_add_shape);
    module::setShape(add.getOutput(), new_add_shape);
    module::setShape(reshape_out.getOutput(), input_shape);
    if (pre_softmax != softmax)
      module::setShape(pre_softmax->getResult(0), input_shape);
    module::setShape(softmax.getOutput(), input_shape);
    if (cast_bottom)
      module::setShape(cast_bottom->getResult(0), input_shape);
    reshape_in.setOperand(0, first.getInput());
    rewriter.setInsertionPoint(add);
    auto mask_reshape = rewriter.create<tpu::ReshapeOp>(
        NameLoc::get(rewriter.getStringAttr(
            module::getName(add.getOperand(1)).str() + "_batched_layout")),
        module::getTypeLike(add.getOperand(1), new_mask_shape),
        ValueRange{add.getOperand(1)});
    add.setOperand(1, mask_reshape.getOutput());
    last.replaceAllUsesWith(last.getInput());
    rewriter.eraseOp(last);
    rewriter.eraseOp(first);
    return success();
  }
};

// CV84X6: merge the 5D rel-pos bias Add into 4D (replicating the bias along
// the batch dim) so it passes LocalGenSupport and joins the layer group.
struct MergeBiasAdd5dTo4d : public OpRewriterPatternEx<tpu::AddOp> {
  MergeBiasAdd5dTo4d(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::AddOp>(context, "MergeBiasAdd5dTo4d",
                                        benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::AddOp add,
                                    PatternRewriter &rewriter) const override {
    if (!module::isCV84X6() || add->getNumOperands() != 2 || !add->hasOneUse())
      return failure();
    auto out_shape = module::getShape(add.getOutput()).vec();
    if (out_shape.size() != 5)
      return failure();
    // Only rewrite an Add the layer group currently rejects; this also keeps
    // the pattern inert until PermuteFuseBatchedMaskSoftmax has relabeled it.
    if (succeeded(
            cast<LocalGenInterface>(add.getOperation()).LocalGenSupport()))
      return failure();

    // Split the operands into the full-shape activation and the broadcast bias.
    Value act, bias;
    for (int i = 0; i < 2; ++i) {
      if (module::getShape(add->getOperand(i)).vec() == out_shape)
        act = add->getOperand(i);
      else
        bias = add->getOperand(i);
    }
    if (!act || !bias)
      return failure();

    // Activation must be a single-use 4D -> 5D view Reshape whose 4D shape is
    // exactly the merged layout.
    auto act_reshape = act.getDefiningOp<tpu::ReshapeOp>();
    if (!act_reshape || !act.hasOneUse())
      return failure();
    auto frame_shape = module::getShape(act_reshape.getInput()).vec();
    int64_t N = out_shape[0], W = out_shape[1], Q = out_shape[2],
            S = out_shape[3], K = out_shape[4];
    if (frame_shape != std::vector<int64_t>{N * W, Q, S, K})
      return failure();

    // Bias is (optionally through a view Reshape) a Weight broadcast on the
    // batch and S dims only.
    Value weight = bias;
    tpu::ReshapeOp bias_reshape;
    if (auto r = bias.getDefiningOp<tpu::ReshapeOp>()) {
      if (!r->hasOneUse())
        return failure();
      bias_reshape = r;
      weight = r.getInput();
    }
    auto wop = dyn_cast_or_null<top::WeightOp>(weight.getDefiningOp());
    if (!wop)
      return failure();
    auto bias_shape = module::getShape(bias).vec();
    if (bias_shape.size() != 5 || bias_shape[0] != 1 || bias_shape[1] != W ||
        bias_shape[2] != Q || bias_shape[3] != 1 || bias_shape[4] != K)
      return failure();
    auto stype = module::getStorageType(weight);
    if (!stype.isInteger(8))
      return failure();
    auto out_reshape = dyn_cast<tpu::ReshapeOp>(*add->user_begin());
    if (!out_reshape || module::getShape(out_reshape.getOutput()).vec() !=
                            std::vector<int64_t>{N * W, Q, S, K})
      return failure();

    // Replicate the per-window bias block N times along the new leading dim.
    auto data = wop.read<int8_t>();
    int64_t block = data->size();
    std::vector<int8_t> repeated(block * N);
    for (int64_t n = 0; n < N; ++n)
      std::copy(data->begin(), data->end(), repeated.begin() + n * block);
    auto new_bias_type =
        RankedTensorType::get(std::vector<int64_t>{N * W, Q, 1, K}, stype);

    rewriter.setInsertionPoint(add);
    auto new_bias = top::WeightOp::create<int8_t>(wop.getOperation(), "bias4d",
                                                  repeated, new_bias_type);

    // Rewire the Add to the merged 4D form and the direct 4D activation.
    int act_idx = (add->getOperand(0) == act) ? 0 : 1;
    add->setOperand(act_idx, act_reshape.getInput());
    add->setOperand(1 - act_idx, new_bias);
    module::setShape(add.getOutput(), {N * W, Q, S, K});

    // Drop the now-identity output view Reshape, then the two input views.
    out_reshape.getOutput().replaceAllUsesWith(add.getOutput());
    rewriter.eraseOp(out_reshape);
    rewriter.eraseOp(act_reshape);
    if (bias_reshape)
      rewriter.eraseOp(bias_reshape);
    if (wop->use_empty())
      rewriter.eraseOp(wop);
    return success();
  }
};

// CV84X6: hoist a quantizing Cast above a pure-view Reshape (they commute)
// so the Cast joins the producer layer group and stores int8 instead of f16.
struct HoistCastBeforeViewReshape : public OpRewriterPatternEx<tpu::CastOp> {
  HoistCastBeforeViewReshape(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::CastOp>(context, "HoistCastBeforeViewReshape",
                                         benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::CastOp op,
                                    PatternRewriter &rewriter) const override {
    if (!module::isCV84X6() || !op.getWithScale())
      return failure();
    // Restrict to the quantizing f16 -> int8 Cast; float <-> float casts and
    // int8 -> f16 dequantization stay untouched.
    if (!module::getStorageType(op.getInput()).isF16() ||
        !module::getStorageType(op.getOutput()).isInteger(8) ||
        !module::isUniformQuantized(op.getOutput()))
      return failure();

    auto rs = op.getInput().getDefiningOp<tpu::ReshapeOp>();
    if (!rs || !op.getInput().hasOneUse() || !rs->hasOneUse())
      return failure();
    // Pure view only: no scratch buffer, same element count, rank increases.
    auto buffer = rs.getBuffer();
    if (buffer && !isa<top::NoneOp>(buffer.getDefiningOp()))
      return failure();
    auto rs_in = rs.getInput();
    auto in_shape = module::getShape(rs_in);
    auto view_shape = module::getShape(rs.getOutput());
    if (in_shape.size() >= view_shape.size())
      return failure();
    if (module::getNumElements(rs_in) != module::getNumElements(rs.getOutput()))
      return failure();
    // Skip when a consumer could absorb this Cast into its own group:
    // hoisting would strand the Cast behind the view and make it global.
    for (auto user : op.getOutput().getUsers()) {
      auto lg_user = dyn_cast<LocalGenInterface>(user);
      if (lg_user && mlir::succeeded(lg_user.LocalGenSupport()))
        return failure();
    }

    auto cast_out_type = op.getOutput().getType().cast<RankedTensorType>();
    auto new_cast_type = RankedTensorType::get(
        in_shape, cast_out_type.getElementType(), cast_out_type.getEncoding());
    rewriter.setInsertionPoint(op);
    auto new_cast = rewriter.create<tpu::CastOp>(op.getLoc(), new_cast_type,
                                                 ValueRange{rs_in});
    for (auto &attr : op->getAttrs())
      new_cast->setAttr(attr.getName(), attr.getValue());
    // The created pair would otherwise duplicate the old NameLocs.
    module::setLocSuffix(new_cast, "hoist");
    auto new_view = rewriter.create<tpu::ReshapeOp>(
        rs.getLoc(), cast_out_type, ValueRange{new_cast.getOutput()});
    for (auto &attr : rs->getAttrs())
      new_view->setAttr(attr.getName(), attr.getValue());
    rewriter.replaceOp(op, new_view.getOutput());
    rewriter.eraseOp(rs);
    return success();
  }
};

// permute + (mulconst) + add + cast + softmax + cast + slice + permute
// -> add + cast + softmax + cast + slice
struct PermuteFuseAddSoftmaxSlice : public OpRewriterPatternEx<tpu::ReshapeOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;

  PermuteFuseAddSoftmaxSlice(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::ReshapeOp>(
            context, "PermuteFuseAddSoftmaxSlice", benifit) {}

  tpu::ReshapeOp move_reshape_after_add(tpu::AddOp &op,
                                        PatternRewriter &rewriter) const {
    auto l_reshape_op = op.getOperand(0).getDefiningOp<tpu::ReshapeOp>();
    auto r_reshape_op = op.getOperand(1).getDefiningOp<tpu::ReshapeOp>();
    if (!l_reshape_op || !r_reshape_op)
      return nullptr;
    auto l_in_shape = module::getShape(l_reshape_op.getInput()).vec();
    auto r_in_shape = module::getShape(r_reshape_op.getInput()).vec();
    if (l_in_shape != r_in_shape)
      return nullptr;
    auto l_out_shape = module::getShape(l_reshape_op.getOutput()).vec();
    auto r_out_shape = module::getShape(r_reshape_op.getOutput()).vec();
    if (l_out_shape != r_out_shape)
      return nullptr;
    auto loc = op.getLoc();
    op.setOperand(0, l_reshape_op.getInput());
    op.setOperand(1, r_reshape_op.getInput());
    auto output = op.getOutput();
    module::setShape(output, l_in_shape);
    module::setLocSuffix(op, "before_reshape");

    rewriter.setInsertionPointAfterValue(output);
    auto reshape_type = module::getTypeLike(output, l_out_shape);
    auto new_reshape_op =
        rewriter.create<tpu::ReshapeOp>(loc, reshape_type, ValueRange{output});
    rewriter.replaceAllUsesExcept(output, new_reshape_op.getOutput(),
                                  new_reshape_op);
    return new_reshape_op;
  }

  std::vector<int64_t> modify_top_matmul(tpu::MatMulOp &op,
                                         tpu::MulConstOp &mulconst_op,
                                         Value &left, Value &right,
                                         PatternRewriter &rewriter) const {
    op.setOperand(0, left);
    op.setOperand(1, right);
    auto matmul_output_shape = module::getShape(op.getOutput()).vec();
    int64_t batch_size = matmul_output_shape[0];
    int64_t num_head = matmul_output_shape[1];
    int64_t seq_length = matmul_output_shape[3];
    std::vector<int64_t> new_shape = {batch_size, 1, num_head, seq_length};
    module::setShape(op->getResult(0), {batch_size, 1, num_head, seq_length});
    module::setShape(mulconst_op->getOperand(0), new_shape);
    module::setShape(mulconst_op->getResult(0), new_shape);
    op->setAttr("hdim_is_batch", rewriter.getBoolAttr(true));
    op->setAttr("right_transpose", rewriter.getBoolAttr(true));

    auto add_op =
        dyn_cast<tpu::AddOp>(*mulconst_op.getOutput().getUsers().begin());
    if (add_op) {
      module::setShape(add_op->getOperand(0), new_shape);
      module::setShape(add_op->getResult(0), new_shape);
    }
    return new_shape;
  }

  std::vector<int64_t> modify_matmul(tpu::MatMulOp &op,
                                     PatternRewriter &rewriter) const {
    // auto permute_input_shape =
    // module::getShape(permute_op->getOperand(0)).vec();
    auto output_shape = module::getShape(op.getOutput()).vec();
    auto new_out_shape = {output_shape[0], output_shape[2], output_shape[1],
                          output_shape[3]};
    // module::setShape(op->getOperand(0), permute_input_shape);
    module::setShape(op->getResult(0), new_out_shape);
    op->setAttr("hdim_is_batch", rewriter.getBoolAttr(true));
    return new_out_shape;
  }

  template <typename TyOp>
  void modify_shape(TyOp &op, std::vector<std::vector<int64_t>> in_shapes,
                    std::vector<std::vector<int64_t>> out_shapes,
                    PatternRewriter &rewriter) const {
    for (size_t i = 0; i < in_shapes.size(); i++) {
      module::setShape(op->getOperand(i), in_shapes[i]);
    }
    for (size_t i = 0; i < out_shapes.size(); i++) {
      module::setShape(op->getResult(i), out_shapes[i]);
    }
    return;
  }

  template <>
  void modify_shape(tpu::SliceOp &op,
                    std::vector<std::vector<int64_t>> in_shapes,
                    std::vector<std::vector<int64_t>> out_shapes,
                    PatternRewriter &rewriter) const {
    for (size_t i = 0; i < in_shapes.size(); i++) {
      module::setShape(op->getOperand(i), in_shapes[i]);
    }
    for (size_t i = 0; i < out_shapes.size(); i++) {
      module::setShape(op->getResult(i), out_shapes[i]);
    }
    auto ends = module::getI64Array(op.getEnds());
    std::vector<int64_t> ends_v(ends->data(), ends->data() + ends->size());
    op->setAttr("ends", rewriter.getI64ArrayAttr(
                            {ends_v[0], ends_v[2], ends_v[1], ends_v[3]}));
    return;
  }

  LogicalResult matchAndRewriteImpl(tpu::ReshapeOp op,
                                    PatternRewriter &rewriter) const override {
    auto add_op = dyn_cast<tpu::AddOp>(op->getOperand(0).getDefiningOp());
    if (!add_op) {
      return failure();
    }
    int opd_num = add_op->getNumOperands();
    if (opd_num != 2)
      return failure();

    // 1. Match Pattern
    // share branch & unshare branch & self branch
    auto share_unshare_branch =
        dyn_cast<tpu::AddOp>(add_op->getOperand(0).getDefiningOp());
    auto self_branch =
        dyn_cast<tpu::MatMulOp>(add_op->getOperand(1).getDefiningOp());
    if (!share_unshare_branch || !self_branch) {
      return failure();
    }
    auto share_branch = dyn_cast<tpu::MatMulOp>(
        share_unshare_branch->getOperand(0).getDefiningOp());
    auto unshare_branch = dyn_cast<tpu::MatMulOp>(
        share_unshare_branch->getOperand(1).getDefiningOp());
    if (!share_branch || !unshare_branch) {
      return failure();
    }

    // share branch
    auto share_slice_op =
        dyn_cast<tpu::SliceOp>(share_branch->getOperand(0).getDefiningOp());
    auto share_tile_op =
        dyn_cast<tpu::TileOp>(share_branch->getOperand(1).getDefiningOp());
    if (!share_slice_op || !share_tile_op) {
      return failure();
    }
    auto share_permute_op =
        dyn_cast<tpu::PermuteOp>(share_tile_op->getOperand(0).getDefiningOp());
    if (!share_permute_op) {
      return failure();
    }

    // unshare branch
    auto unshare_slice_op =
        dyn_cast<tpu::SliceOp>(unshare_branch->getOperand(0).getDefiningOp());
    auto unshare_permute_op =
        dyn_cast<tpu::PermuteOp>(unshare_branch->getOperand(1).getDefiningOp());
    if (!unshare_slice_op || !unshare_permute_op) {
      return failure();
    }

    auto softmax_op = dyn_cast<tpu::SoftmaxOp>(
        unshare_slice_op->getOperand(0).getDefiningOp());
    if (!softmax_op) {
      return failure();
    }

    // self branch
    auto self_slice_op =
        dyn_cast<tpu::SliceOp>(self_branch->getOperand(0).getDefiningOp());
    auto _self_reshape_op = self_branch->getOperand(1).getDefiningOp();
    tpu::ReshapeOp self_reshape_op;
    if (isa<tpu::CastOp>(_self_reshape_op)) {
      self_reshape_op = dyn_cast<tpu::ReshapeOp>(
          _self_reshape_op->getOperand(0).getDefiningOp());
    } else {
      self_reshape_op = dyn_cast<tpu::ReshapeOp>(_self_reshape_op);
    }
    if (!self_slice_op || !self_reshape_op) {
      return failure();
    }

    // Softmax
    auto concat_op =
        dyn_cast<tpu::ConcatOp>(softmax_op->getOperand(0).getDefiningOp());
    if (!concat_op) {
      return failure();
    }
    auto share_add_op =
        dyn_cast<tpu::AddOp>(concat_op->getOperand(0).getDefiningOp());
    auto unshare_add_op =
        dyn_cast<tpu::AddOp>(concat_op->getOperand(1).getDefiningOp());
    auto self_mulconst_op =
        dyn_cast<tpu::MulConstOp>(concat_op->getOperand(2).getDefiningOp());
    if (!share_add_op || !unshare_add_op || !self_mulconst_op) {
      return failure();
    }

    // share branch & unshare branch
    // MulConst
    auto share_mulconst_op =
        dyn_cast<tpu::MulConstOp>(share_add_op->getOperand(0).getDefiningOp());
    auto unshare_mulconst_op = dyn_cast<tpu::MulConstOp>(
        unshare_add_op->getOperand(0).getDefiningOp());
    if (!share_mulconst_op || !unshare_mulconst_op) {
      return failure();
    }

    // MatMul
    auto share_top_matmul_op = dyn_cast<tpu::MatMulOp>(
        share_mulconst_op->getOperand(0).getDefiningOp());
    auto unshare_top_matmul_op = dyn_cast<tpu::MatMulOp>(
        unshare_mulconst_op->getOperand(0).getDefiningOp());
    auto self_top_matmul_op = dyn_cast<tpu::MatMulOp>(
        self_mulconst_op->getOperand(0).getDefiningOp());
    if (!share_top_matmul_op || !unshare_top_matmul_op || !self_top_matmul_op) {
      return failure();
    }

    // share branch
    auto top_add_op = dyn_cast<tpu::AddOp>(
        share_top_matmul_op->getOperand(0).getDefiningOp());
    auto share_top_tile_op = dyn_cast<tpu::TileOp>(
        share_top_matmul_op->getOperand(1).getDefiningOp());
    if (!top_add_op || !share_top_tile_op) {
      return failure();
    }
    auto share_top_permute_op = dyn_cast<tpu::PermuteOp>(
        share_top_tile_op->getOperand(0).getDefiningOp());
    if (!share_top_permute_op) {
      return failure();
    }

    // unshare branch
    auto unshare_top_permute_op = dyn_cast<tpu::PermuteOp>(
        unshare_top_matmul_op->getOperand(1).getDefiningOp());
    if (!unshare_top_permute_op) {
      return failure();
    }

    // self branch
    auto self_top_permute_op = dyn_cast<tpu::PermuteOp>(
        self_top_matmul_op->getOperand(1).getDefiningOp());
    if (!self_top_permute_op) {
      return failure();
    }

    // move reshape
    auto new_top_reshape_op = move_reshape_after_add(top_add_op, rewriter);

    // 2. Set Shape & Operand
    // share branch
    // TileOp
    auto share_top_permute_input_shape =
        module::getShape(share_top_permute_op->getOperand(0));
    auto share_top_tile_output_shape =
        module::getShape(share_top_tile_op->getResult(0));
    std::vector<int64_t> new_share_top_tile_output_shape =
        share_top_permute_input_shape;
    new_share_top_tile_output_shape[0] = share_top_tile_output_shape[0];
    module::setShape(share_top_tile_op->getResult(0),
                     new_share_top_tile_output_shape);
    share_top_tile_op->setOperand(0, share_top_permute_op->getOperand(0));
    // ReshapeOp
    Value top_reshape_input = new_top_reshape_op->getOperand(0);
    // Value share_top_tile_output = share_top_tile_op->getResult(0);
    // auto share_top_shape = modify_top_matmul(share_top_matmul_op,
    // share_mulconst_op, top_reshape_input, share_top_tile_output, rewriter);
    Value share_top_permute_input = share_top_permute_op->getOperand(0);
    auto share_top_shape =
        modify_top_matmul(share_top_matmul_op, share_mulconst_op,
                          top_reshape_input, share_top_permute_input, rewriter);

    // unshare branch
    Value unshare_top_permute_input = unshare_top_permute_op->getOperand(0);
    auto unshare_top_shape = modify_top_matmul(
        unshare_top_matmul_op, unshare_mulconst_op, top_reshape_input,
        unshare_top_permute_input, rewriter);

    // self branch
    Value self_top_permute_input = self_top_permute_op->getOperand(0);
    auto self_top_shape =
        modify_top_matmul(self_top_matmul_op, self_mulconst_op,
                          top_reshape_input, self_top_permute_input, rewriter);

    // ConcatOp
    auto concat_shape = module::getShape(concat_op->getResult(0)).vec();
    std::vector<int64_t> new_concat_shape = {concat_shape[0], concat_shape[2],
                                             concat_shape[1], concat_shape[3]};
    modify_shape<tpu::ConcatOp>(
        concat_op, {share_top_shape, unshare_top_shape, self_top_shape},
        {new_concat_shape}, rewriter);

    // SoftmaxOp
    modify_shape<tpu::SoftmaxOp>(softmax_op, {new_concat_shape},
                                 {new_concat_shape}, rewriter);

    // SliceOp
    auto unshare_slice_shape =
        module::getShape(unshare_slice_op->getResult(0)).vec();
    auto share_slice_shape =
        module::getShape(share_slice_op->getResult(0)).vec();
    auto self_slice_shape = module::getShape(self_slice_op->getResult(0)).vec();
    std::vector<int64_t> new_unshare_slice_shape = {
        unshare_slice_shape[0], unshare_slice_shape[2], unshare_slice_shape[1],
        unshare_slice_shape[3]};
    std::vector<int64_t> new_share_slice_shape = {
        share_slice_shape[0], share_slice_shape[2], share_slice_shape[1],
        share_slice_shape[3]};
    std::vector<int64_t> new_self_slice_shape = {
        self_slice_shape[0], self_slice_shape[2], self_slice_shape[1],
        self_slice_shape[3]};
    modify_shape<tpu::SliceOp>(unshare_slice_op, {new_concat_shape},
                               {new_unshare_slice_shape}, rewriter);
    modify_shape<tpu::SliceOp>(share_slice_op, {new_concat_shape},
                               {new_share_slice_shape}, rewriter);
    modify_shape<tpu::SliceOp>(self_slice_op, {new_concat_shape},
                               {new_self_slice_shape}, rewriter);

    // MatMulOp
    // share branch
    auto share_permute_input_shape =
        module::getShape(share_permute_op->getOperand(0));
    auto share_tile_output_shape =
        module::getShape(share_tile_op->getResult(0));
    std::vector<int64_t> new_share_tile_output_shape =
        share_permute_input_shape;
    new_share_tile_output_shape[0] = share_tile_output_shape[0];
    module::setShape(share_tile_op->getResult(0), new_share_tile_output_shape);
    share_tile_op->setOperand(0, share_permute_op->getOperand(0));
    share_branch->setOperand(1, share_permute_op->getOperand(0));
    modify_matmul(share_branch, rewriter);

    // unshare branch
    unshare_branch->setOperand(1, unshare_permute_op->getOperand(0));
    modify_matmul(unshare_branch, rewriter);

    // self branch
    self_branch->setOperand(1, self_reshape_op->getOperand(0));
    auto new_add_shape = modify_matmul(self_branch, rewriter);

    // AddOp
    modify_shape<tpu::AddOp>(share_unshare_branch, {new_add_shape},
                             {new_add_shape}, rewriter);
    modify_shape<tpu::AddOp>(add_op, {new_add_shape}, {new_add_shape},
                             rewriter);
    return success();
  }
};

// reshape + permute -> permute
struct ReshapePermuteFuse : public OpRewriterPatternEx<tpu::PermuteOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  ReshapePermuteFuse(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(context, "ReshapePermuteFuse",
                                            benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {
    auto in = op.getInput();
    if (in.hasOneUse() == false) {
      return failure();
    }
    if (!op->hasOneUse()) {
      return failure();
    }
    auto reshape_op = dyn_cast<tpu::ReshapeOp>(op.getInput().getDefiningOp());
    if (!reshape_op) {
      return failure();
    }
    auto order = module::getI64Array(op.getOrder());
    if (!(order->size() == 4 && order->at(0) == 0 && order->at(1) == 2 &&
          order->at(2) == 1 && order->at(3) == 3)) {
      return failure();
    }
    auto input_shape = module::getShape(in);
    if (!(input_shape[0] == 1 && input_shape[2] == 1)) {
      return failure();
    }
    auto pre_input_shape = module::getShape(reshape_op.getInput());
    auto out_shape = module::getShape(op.getOutput());
    if (pre_input_shape != out_shape) {
      return failure();
    }

    // ReshapeOp
    op.getOutput().replaceAllUsesWith(reshape_op.getInput());
    rewriter.eraseOp(op);
    rewriter.eraseOp(reshape_op);
    return success();
  }
};

// permute + reshape -> reshape
struct PermuteReshapeFuse : public OpRewriterPatternEx<tpu::PermuteOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  PermuteReshapeFuse(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(context, "PermuteReshapeFuse",
                                            benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {
    auto in = op.getInput();
    if (in.hasOneUse() == false) {
      return failure();
    }
    if (!op->hasOneUse()) {
      return failure();
    }
    auto reshape_op = dyn_cast<tpu::ReshapeOp>(*op->getResult(0).user_begin());
    if (!reshape_op) {
      return failure();
    }
    auto order = module::getI64Array(op.getOrder());
    if (false ==
        (order->size() == 4 && order->at(0) == 0 && order->at(1) == 2 &&
         order->at(2) == 1 && order->at(3) == 3)) {
      return failure();
    }
    auto input_shape = module::getShape(in);
    if (false == (input_shape[0] == 1 && input_shape[1] == 1)) {
      return failure();
    }
    // ReshapeOp
    module::setShape(reshape_op->getOperand(0), input_shape);
    reshape_op->setOperand(0, op->getOperand(0));
    rewriter.eraseOp(op);
    return success();
  }
};

// cast (int2float) + ... + cast (float2int) + gatherelements() -> ... +
// gatherelements
struct EliminateCastBeforeGatherElements
    : public OpRewriterPatternEx<tpu::CastOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  EliminateCastBeforeGatherElements(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::CastOp>(
            context, "EliminateCastBeforeGatherElements", benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::CastOp op,
                                    PatternRewriter &rewriter) const override {
    auto in = op.getInput();
    auto stype = module::getStorageType(in);
    if (!stype.isInteger(32)) {
      return failure();
    }

    auto unsqueeze_op =
        dyn_cast_or_null<tpu::UnsqueezeOp>(*op.getOutput().getUsers().begin());
    if (!unsqueeze_op)
      return failure();
    auto tile_op = dyn_cast_or_null<tpu::TileOp>(
        *unsqueeze_op.getOutput().getUsers().begin());
    if (!tile_op) {
      return failure();
    }
    auto cast_op =
        dyn_cast_or_null<tpu::CastOp>(*tile_op.getOutput().getUsers().begin());
    if (!cast_op ||
        !module::getStorageType(cast_op->getResult(0)).isInteger(32)) {
      return failure();
    }

    unsqueeze_op->setOperand(0, in);
    auto unsqueeze_shape = module::getShape(unsqueeze_op->getResult(0));
    auto unsqueeze_new_type = module::getTypeLike(in, unsqueeze_shape);
    unsqueeze_op->getResult(0).setType(unsqueeze_new_type);

    auto tile_shape = module::getShape(tile_op->getResult(0));
    auto tile_new_shape =
        module::getTypeLike(tile_op->getOperand(0), tile_shape);
    tile_op->getResult(0).setType(tile_new_shape);
    cast_op->getResult(0).replaceAllUsesWith(tile_op->getResult(0));
    rewriter.eraseOp(op);
    rewriter.eraseOp(cast_op);
    return success();
  }
};

} // namespace bm1684x

//  reshape + permute + reshape + permute -> reshape + permute
//            3D(0,2,1) 6D        6D case1:(0,2,4,3,5,1)
//                                   case2:(0,2,4,1,3,5)
struct PermuteReshapeFuse2 : public OpRewriterPatternEx<tpu::PermuteOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  PermuteReshapeFuse2(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(context, "PermuteReshapeFuse2",
                                            benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {
    auto in = op.getInput();

    int pattern_case = -1;
    // return failure();
    if (in.hasOneUse() == false) {
      return failure();
    }
    if (!op->hasOneUse()) {
      return failure();
    }
    auto reshape_op = dyn_cast<tpu::ReshapeOp>(*op->getResult(0).user_begin());
    if (!reshape_op) {
      return failure();
    }

    auto permute_op =
        dyn_cast<tpu::PermuteOp>(*reshape_op->getResult(0).user_begin());
    if (!permute_op) {
      return failure();
    }

    if (!reshape_op->hasOneUse()) {
      return failure();
    }
    auto op_shape = module::getShape(op);

    auto shape = module::getShape(reshape_op);
    if (false == (shape.size() == 6 &&
                  (shape[2] * shape[3] * shape[4] * shape[5] == op_shape[2]))) {
      return failure();
    }

    auto order = module::getI64Array(permute_op.getOrder());
    if (order->size() == 6 && order->at(0) == 0 && order->at(1) == 2 &&
        order->at(2) == 4 && order->at(3) == 3 && order->at(4) == 5 &&
        order->at(5) == 1) {
      pattern_case = 1;
    }
    if (order->size() == 6 && order->at(0) == 0 && order->at(1) == 2 &&
        order->at(2) == 4 && order->at(3) == 1 && order->at(4) == 3 &&
        order->at(5) == 5) {
      pattern_case = 2;
    }
    if (pattern_case < 0) {
      return failure();
    }

    std::vector<int64_t> new_shape = shape;
    // ReshapeOp
    new_shape[0] = shape[0];
    new_shape[1] = shape[2];
    new_shape[2] = shape[3];
    new_shape[3] = shape[4];
    new_shape[4] = shape[5];
    new_shape[5] = shape[1];
    auto loc = module::getLocLike(op.getOutput(), "Reshape");
    rewriter.setInsertionPoint(op);
    auto rs_op = rewriter.create<tpu::ReshapeOp>(
        loc, reshape_op.getOutput().getType(), ValueRange{op.getInput()});
    reshape_op.getOutput().replaceAllUsesWith(rs_op.getOutput());

    module::setShape(rs_op, new_shape);
    rewriter.eraseOp(reshape_op);
    rewriter.eraseOp(op);
    std::vector<NamedAttribute> attrs;
    std::vector<int64_t> new_order;
    if (pattern_case == 1) {
      new_order = {0, 1, 3, 2, 4, 5};
    }
    if (pattern_case == 2) {
      new_order = {0, 1, 3, 5, 2, 4};
    }
    permute_op->setAttr("order", rewriter.getI64ArrayAttr(new_order));
    return success();
  }
};

struct FitPermute2Hdim : public OpRewriterPatternEx<tpu::MatMulOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  FitPermute2Hdim(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::MatMulOp>(context, "FitPermute2Hdim",
                                           benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::MatMulOp op,
                                    PatternRewriter &rewriter) const override {

    int pattern_case = -1;
    auto left = op.getInput();
    auto right = op.getRight();
    auto l_is_weight = module::isWeight(left);
    auto r_is_weight = module::isWeight(right);
    if (l_is_weight && r_is_weight) {
      return failure();
    }
    auto l_op = left.getDefiningOp();
    auto r_op = right.getDefiningOp();

    auto l_permute_op = dyn_cast<tpu::PermuteOp>(l_op);
    auto r_reshape_op = dyn_cast<tpu::ReshapeOp>(r_op);

    if (l_permute_op && r_reshape_op) {
      pattern_case = 1;
    }
    auto l_reshape_op = dyn_cast<tpu::ReshapeOp>(l_op);
    auto r_permute_op = dyn_cast<tpu::PermuteOp>(r_op);

    if (l_reshape_op && r_permute_op) {
      pattern_case = 2; // to do
    }

    if (pattern_case < 0) {
      return failure();
    }
    if (pattern_case == 1) {

      auto order = module::getI64Array(l_permute_op.getOrder());
      if (false ==
          (order->size() == 4 && order->at(0) == 0 && order->at(1) == 2 &&
           order->at(2) == 1 && order->at(3) == 3)) {
        return failure();
      }
      // check forward
      // slice(slc) -- reshape(ori_rs_op) -- permute(in_pm_op) --
      // reshape(in_rs_op) -- reshape(r_reshape_op) -- matmul(op)
      //                                                               |
      //                                                            conv2d ...

      auto in_rs = r_reshape_op.getInput();
      auto in_rs_op = dyn_cast<tpu::ReshapeOp>(in_rs.getDefiningOp());
      if (!in_rs_op) {
        return failure();
      }
      if (in_rs_op->hasOneUse()) {
        return failure();
      }

      auto in_pm = in_rs_op.getInput();
      auto in_pm_op = dyn_cast<tpu::PermuteOp>(in_pm.getDefiningOp());
      if (!in_pm_op) {
        return failure();
      }
      if (!in_pm_op->hasOneUse()) {
        return failure();
      }

      auto ori_rs = in_pm_op.getInput();
      auto ori_rs_op = dyn_cast<tpu::ReshapeOp>(ori_rs.getDefiningOp());
      if (!in_rs_op) {
        return failure();
      }
      if (!ori_rs_op->hasOneUse()) {
        return failure();
      }
      auto ori_shape = module::getShape(ori_rs_op);

      auto in_pm_order = module::getI64Array(in_pm_op.getOrder());
      if (false == (in_pm_order->size() == 6 && in_pm_order->at(0) == 0 &&
                    in_pm_order->at(1) == 1 && in_pm_order->at(2) == 3 &&
                    in_pm_order->at(3) == 5 && in_pm_order->at(4) == 2 &&
                    in_pm_order->at(5) == 4)) {
        return failure();
      }

      auto slc = ori_rs_op.getInput();
      auto slc_op = dyn_cast<tpu::SliceOp>(slc.getDefiningOp());
      if (!slc_op) {
        return failure();
      }
      if (!slc_op->hasOneUse()) {
        return failure();
      }

      // check over

      // set new right permute op order
      std::vector<int64_t> new_order = {0, 2, 3, 1};

      // set new right reshape op shape
      auto shape = module::getShape(r_reshape_op);
      std::vector<int64_t> new_shape(4);
      new_shape[0] = shape[0];
      new_shape[1] = shape[3];
      new_shape[2] = shape[1];
      new_shape[3] = shape[2];

      /**
       *                                                             conv2d ...
       *                                                                |
       * slice(slc) -- reshape(ori_rs_op) -- permute(in_pm_op) --
       * reshape(in_rs_op) -- reshape(r_reshape_op) => matmul(op) <=
       * permute(l_permute_op)
       *
       * transformed into:
       *
       * slice(slc) -- reshape(ori_rs_op) -- ...
       *                   |                                            =>
       * matmul(op) <= permute(l_permute_op) permute     --    reshape     --
       * permute   / (new_permute_op_1)  (new_reshape_op)  (new_permute_op_2)
       */
      if (ori_shape[1] == 1) {
        rewriter.setInsertionPointAfter(ori_rs_op);
        std::vector<int64_t> first_permute_order = {0, 1, 3, 2, 4, 5};

        auto new_permute_op_1_loc =
            module::getLocLike(ori_rs_op.getOutput(), "new_Transpose_1");
        auto new_permute_op_1 = rewriter.create<tpu::PermuteOp>(
            new_permute_op_1_loc, ori_rs_op.getOutput().getType(),
            ValueRange{ori_rs_op.getOutput(), module::getNoneOp(ori_rs_op)});
        new_permute_op_1->setAttr(
            "order", rewriter.getI64ArrayAttr(first_permute_order));

        rewriter.setInsertionPointAfter(new_permute_op_1);
        auto new_reshape_op_loc =
            module::getLocLike(ori_rs_op.getOutput(), "new_Reshape");
        auto new_reshape_op = rewriter.create<tpu::ReshapeOp>(
            new_reshape_op_loc, new_permute_op_1.getOutput().getType(),
            new_permute_op_1.getOutput());
        new_reshape_op.setOperand(0, new_permute_op_1.getOutput());
        module::setShape(new_reshape_op.getOutput(), new_shape);

        rewriter.setInsertionPointAfter(new_reshape_op);
        auto new_permute_op_2_loc =
            module::getLocLike(ori_rs_op.getOutput(), "new_Transpose_2");
        auto new_permute_op_2 = rewriter.create<tpu::PermuteOp>(
            new_permute_op_2_loc, r_reshape_op.getOutput().getType(),
            ValueRange{new_reshape_op.getOutput(),
                       module::getNoneOp(new_reshape_op)});
        new_permute_op_2->setAttr("order", rewriter.getI64ArrayAttr(new_order));

        op.setOperand(1, new_permute_op_2.getOutput());
        rewriter.eraseOp(r_reshape_op);

        return success();
      } else {
        // ReshapeOp
        rewriter.setInsertionPointAfter(slc_op);
        auto new_reshape_loc =
            module::getLocLike(slc_op.getOutput(), "Reshape");
        auto rs_op = rewriter.create<tpu::ReshapeOp>(
            new_reshape_loc, slc_op.getOutput().getType(), slc_op.getOutput());
        rs_op.setOperand(0, slc_op.getOutput());
        module::setShape(rs_op.getOutput(), new_shape);

        rewriter.setInsertionPointAfter(rs_op);
        auto new_permute_loc =
            module::getLocLike(rs_op.getOutput(), "Transpose");
        auto new_permute_op = rewriter.create<tpu::PermuteOp>(
            new_permute_loc, r_reshape_op.getOutput().getType(),
            ValueRange{rs_op.getOutput(), module::getNoneOp(rs_op)});
        new_permute_op->setAttr("order", rewriter.getI64ArrayAttr(new_order));

        op.setOperand(1, new_permute_op.getOutput());
        rewriter.eraseOp(r_reshape_op);

        return success();
      }
    }
    return failure();
  }
};

/**
 * permute \                            \
 *          => Add ->permute =>         -> Add ->
 * permute /                    permute /
 */

struct ErasePermuteAroundAdd : public OpRewriterPatternEx<tpu::AddOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  ErasePermuteAroundAdd(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::AddOp>(context, "ErasePermuteAroundAdd",
                                        benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::AddOp op,
                                    PatternRewriter &rewriter) const override {

    auto l_permute_op = op.getOperand(0).getDefiningOp<tpu::PermuteOp>();
    auto r_permute_op = op.getOperand(1).getDefiningOp<tpu::PermuteOp>();
    if (!l_permute_op || !r_permute_op) {
      return failure();
    }
    auto l_in_shape = module::getShape(l_permute_op.getInput()).vec();
    auto r_in_shape = module::getShape(r_permute_op.getInput()).vec();

    if (l_in_shape.size() != r_in_shape.size()) {
      return failure();
    }

    std::vector<int64_t> new_order(l_in_shape.size());

    auto next_op = *op->getResult(0).getUsers().begin();
    auto out_permute_op = dyn_cast<tpu::PermuteOp>(next_op);

    if (!out_permute_op) {
      return failure();
    }
    if (!out_permute_op->hasOneUse()) {
      return failure();
    }

    auto l_permute_order = *module::getI64Array(l_permute_op.getOrder());
    auto r_permute_order = *module::getI64Array(r_permute_op.getOrder());
    auto out_permute_order = *module::getI64Array(out_permute_op.getOrder());
    if (l_permute_order != out_permute_order &&
        r_permute_order != out_permute_order) {
      return failure();
    }

    if (r_permute_order == out_permute_order) {
      for (int i = 0; i < l_in_shape.size(); i++) {
        new_order[i] = l_permute_order[r_permute_order[i]];
      }
      op.setOperand(0, r_permute_op.getInput());
      rewriter.replaceAllUsesExcept(out_permute_op.getOutput(), op.getOutput(),
                                    op);

      l_permute_op->setAttr("order", rewriter.getI64ArrayAttr(new_order));
      auto new_shape = module::getShape(out_permute_op.getOutput()).vec();
      module::setShape(op.getOutput(), new_shape);
      module::setShape(l_permute_op.getOutput(), new_shape);
      rewriter.eraseOp(r_permute_op);
      rewriter.eraseOp(out_permute_op);
      return success();
    }

    if (l_permute_order == out_permute_order) {
      for (int i = 0; i < l_in_shape.size(); i++) {
        new_order[i] = r_permute_order[l_permute_order[i]];
      }
      op.setOperand(0, l_permute_op.getInput());
      rewriter.replaceAllUsesExcept(out_permute_op.getOutput(), op.getOutput(),
                                    op);

      r_permute_op->setAttr("order", rewriter.getI64ArrayAttr(new_order));
      auto new_shape = module::getShape(out_permute_op.getOutput()).vec();
      module::setShape(op.getOutput(), new_shape);
      module::setShape(r_permute_op.getOutput(), new_shape);
      rewriter.eraseOp(l_permute_op);
      rewriter.eraseOp(out_permute_op);
      return success();
    }
    return failure();
  }
};

/**
 * A ---------------------------------\
 *                                     => MatMulHidmBatch => ...
 * B -- Reshape2 -- Tile -- Reshape1  /
 *
 * NOTE: This is typical for Group-Query-Attention(GQA) and B is Key or Value
 *
 */
class TileMatMulHdimBatchPattern : public OpRewriterPatternEx<tpu::MatMulOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  TileMatMulHdimBatchPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::MatMulOp>(
            context, "TileMatMulHdimBatchPattern", benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::MatMulOp op,
                                    PatternRewriter &rewriter) const override {

    auto left = op.getInput();
    auto right = op.getRight();

    auto stype = module::getStorageType(left);
    if (stype.isF32() || stype.isInteger(8)) {
      return failure();
    }
    auto l_is_weight = module::isWeight(left);
    auto r_is_weight = module::isWeight(right);
    if (l_is_weight && r_is_weight) {
      return failure();
    }

    if (!l_is_weight && !r_is_weight) {
      auto r_reshape1_op = dyn_cast<tpu::ReshapeOp>(right.getDefiningOp());
      if (!(r_reshape1_op && r_reshape1_op->hasOneUse())) {
        return failure();
      }
      auto r_reshape1_input = r_reshape1_op.getInput();

      auto tile_op = dyn_cast<tpu::TileOp>(r_reshape1_input.getDefiningOp());
      if (!(tile_op && tile_op->hasOneUse())) {
        return failure();
      }
      auto tile_input = tile_op.getInput();

      auto r_reshape2_op = dyn_cast<tpu::ReshapeOp>(tile_input.getDefiningOp());
      if (!(r_reshape2_op && r_reshape2_op->hasOneUse())) {
        return failure();
      }
      auto r_reshape2_input = r_reshape2_op.getInput();
      auto shape = module::getShape(r_reshape2_input);
      // num_head of Key/Value must be 1 to do broadcast
      if (shape[2] != 1) {
        return failure();
      }
      auto hdim_is_batch = op.getHdimIsBatch();
      if (hdim_is_batch == false) {
        return failure();
      }

      r_reshape1_op.replaceAllUsesWith(r_reshape1_input);
      tile_op.replaceAllUsesWith(tile_input);
      r_reshape2_op.replaceAllUsesWith(r_reshape2_input);

      // op->setAttr("hdim_is_batch",
      // rewriter.getBoolAttr(!hdim_is_batch));
      return success();
    }
    return failure();
  }
};

#if 0
/* for to reduce the data move, mark on the Redundancy SliceOp if match below pattern:
          /--->SliceOp
   reshape---->SliceOp
         \---->SliceOp
      */
class MarkRedundancySlicePattern : public OpRewriterPatternEx<tpu::SliceOp> {
public:
  using OpRewriterPatternEx::OpRewriterPatternEx;
  LogicalResult matchAndRewriteImpl(tpu::SliceOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<tpu::ReshapeOp>(op.getInput().getDefiningOp())) {
      return failure();
    }

    auto srcOp = op.getInput().getDefiningOp();
    for (Operation *user: srcOp->getUsers()) {
      if (!isa<tpu::SliceOp>(user))
        return failure();
    }
    //indicate don;t codegen later
    op->setAttr("discard", rewriter.getBoolAttr(true));
  }
};
#endif

#if 1
//  split the pattern if batch=1
class MatMulActiveMatMulPattern : public OpRewriterPatternEx<tpu::MatMulOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  MatMulActiveMatMulPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::MatMulOp>(context, "MatMulActiveMatMulPattern",
                                           benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::MatMulOp op,
                                    PatternRewriter &rewriter) const override {

    auto left0 = op.getInput();
    auto right0 = op.getRight();
    auto stype = module::getStorageType(left0);
    auto mm0_left_shape = module::getShape(left0);
    if (!isa<Float16Type, BFloat16Type>(stype) ||
        !isa<top::WeightOp>(right0.getDefiningOp()) || mm0_left_shape[0] > 1) {
      return failure();
    }

    auto cast0 = dyn_cast<tpu::CastOp>(left0.getDefiningOp());
    if (!cast0) {
      return failure();
    }
    auto active0 = dyn_cast<tpu::ActiveOp>(cast0.getInput().getDefiningOp());
    if (!active0) {
      return failure();
    }
    auto cast1 = dyn_cast<tpu::CastOp>(active0.getInput().getDefiningOp());
    if (!cast1) {
      return failure();
    }
    auto mm1 = dyn_cast<tpu::MatMulOp>(cast1.getInput().getDefiningOp());
    if (!mm1) {
      return failure();
    }
    auto left1 = mm1.getInput();
    auto right1 = mm1.getRight();
    if (!isa<top::WeightOp>(right1.getDefiningOp())) {
      return failure();
    }
    if (!left1.hasOneUse()) {
      return failure();
    }

    // split the pattern
    std::vector<Value> operands;
    for (int i = 0; i < 2; ++i) {
      auto cur_out = left1;
      Operation *next_op = mm1.getOperation();
      auto suffix = std::to_string(i);
      next_op =
          tpu::cloneColParallelMatMul(rewriter, next_op, cur_out, 2, i, 0);
      next_op = tpu::cloneCommonOp(rewriter, next_op, cur_out, suffix);
      next_op =
          tpu::cloneRowParallelMatMul(rewriter, next_op, cur_out, 2, i, 0);
      operands.push_back(cur_out);
    }

    rewriter.setInsertionPointAfterValue(operands[0]);
    std::string suffix = std::string("add_");
    auto loc = module::getLocLike(operands[1], suffix);
    auto add = rewriter.create<tpu::AddOp>(
        loc, operands[0].getType(), mlir::ValueRange{operands[0], operands[1]});
    op.getOutput().replaceAllUsesWith(add.getOutput());
    return success();
  }
};
#endif

Operation *get_next_op(Operation *op,
                       std::vector<mlir::Operation *> &mulshifts) {
  auto next_op = *op->getResult(0).getUsers().begin();
  // if (!isa<tpu::MulShiftOp, tpu::CastOp>(next_op)) {
  //   return next_op;
  // }
  if (!isa<tpu::MulShiftOp>(next_op)) {
    return next_op;
  }
  mulshifts.emplace_back(next_op);
  // if (isa<tpu::MulShiftOp>(next_op)) {
  //   mulshifts.emplace_back(next_op);
  // }
  return *next_op->getResult(0).getUsers().begin();
}

class RotaryPosEmbPattern : public OpRewriterPatternEx<tpu::PermuteOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
public:
  RotaryPosEmbPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::PermuteOp>(context, "RotaryPosEmbPattern",
                                            benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::PermuteOp op,
                                    PatternRewriter &rewriter) const override {
    // check topo
    if (op->hasOneUse())
      return failure();
    std::vector<mlir::Operation *> permute_users;
    for (auto user : op.getOutput().getUsers()) {
      permute_users.emplace_back(user);
    }
    if (permute_users.size() != 2) {
      return failure();
    }
    auto slice_l_op = dyn_cast_or_null<tpu::SliceOp>(permute_users[1]);
    auto slice_r_op = dyn_cast_or_null<tpu::SliceOp>(permute_users[0]);
    if (!(slice_l_op && slice_r_op))
      return failure();
    if (!slice_l_op->hasOneUse() || slice_r_op->hasOneUse())
      return failure();
    std::vector<mlir::Operation *> slice_users;
    for (auto user : slice_r_op.getOutput().getUsers()) {
      slice_users.emplace_back(user);
    }
    if (slice_users.size() != 3) {
      return failure();
    }
    auto mul_0_op = dyn_cast_or_null<tpu::MulOp>(slice_users[2]);
    auto slice_1_op = dyn_cast_or_null<tpu::SliceOp>(slice_users[1]);
    auto slice_2_op = dyn_cast_or_null<tpu::SliceOp>(slice_users[0]);
    std::vector<mlir::Operation *> mulshifts;

    if (!(mul_0_op && slice_1_op && slice_2_op))
      return failure();
    auto mulconst_op = dyn_cast_or_null<tpu::MulConstOp>(
        *slice_1_op.getOutput().getUsers().begin());
    auto mulshift_op = dyn_cast_or_null<tpu::MulShiftOp>(
        *slice_1_op.getOutput().getUsers().begin());
    if ((!mulconst_op || !mulconst_op->hasOneUse()) &&
        (!mulshift_op || !mulshift_op->hasOneUse()))
      return failure();
    auto mulconst_or_mulshift_op = mulconst_op ? mulconst_op : mulshift_op;
    auto unsqueeze_0_op = dyn_cast_or_null<tpu::UnsqueezeOp>(
        *get_next_op(mulconst_or_mulshift_op, mulshifts));
    if (!unsqueeze_0_op || !unsqueeze_0_op->hasOneUse())
      return failure();
    auto unsqueeze_1_op =
        dyn_cast_or_null<tpu::UnsqueezeOp>(*get_next_op(slice_2_op, mulshifts));
    if (!unsqueeze_1_op || !unsqueeze_1_op->hasOneUse())
      return failure();
    auto concat_0_op = dyn_cast_or_null<tpu::ConcatOp>(
        *get_next_op(unsqueeze_0_op, mulshifts));
    if (!concat_0_op || !concat_0_op->hasOneUse())
      return failure();
    if (concat_0_op.getOperation() != get_next_op(unsqueeze_1_op, mulshifts))
      return failure();
    auto reshape_op =
        dyn_cast_or_null<tpu::ReshapeOp>(*get_next_op(concat_0_op, mulshifts));
    if (!reshape_op || !reshape_op->hasOneUse())
      return failure();
    auto mul_1_op =
        dyn_cast_or_null<tpu::MulOp>(*get_next_op(reshape_op, mulshifts));
    if (!mul_1_op || !mul_1_op->hasOneUse())
      return failure();
    auto add_op =
        dyn_cast_or_null<tpu::AddOp>(*get_next_op(mul_0_op, mulshifts));
    if (!add_op || !add_op->hasOneUse())
      return failure();
    if (add_op.getOperand(1) != mul_1_op.getOutput())
      return failure();
    auto concat_1_op =
        dyn_cast_or_null<tpu::ConcatOp>(*get_next_op(slice_l_op, mulshifts));
    if (!concat_1_op || !concat_1_op->hasOneUse())
      return failure();
    if (concat_1_op.getOperand(1) != add_op.getOutput())
      return failure();
    // check params
    auto order = *module::getI64Array(op.getOrder());
    std::vector<int64_t> order_0213{0, 2, 1, 3};
    if (order != order_0213)
      return failure();
    if (*module::getI64Array(slice_l_op.getSteps()) !=
        std::vector<int64_t>{1, 1, 1, 1})
      return failure();
    if (*module::getI64Array(slice_r_op.getSteps()) !=
        std::vector<int64_t>{1, 1, 1, 1})
      return failure();
    if (*module::getI64Array(slice_r_op.getOffset()) !=
        std::vector<int64_t>{0, 0, 1, 0})
      return failure();
    if (*module::getI64Array(slice_1_op.getSteps()) !=
        std::vector<int64_t>{1, 1, 1, 2})
      return failure();
    if (*module::getI64Array(slice_1_op.getOffset()) !=
        std::vector<int64_t>{0, 0, 0, 1})
      return failure();
    if (*module::getI64Array(slice_2_op.getSteps()) !=
        std::vector<int64_t>{1, 1, 1, 2})
      return failure();
    auto slice_r_outshape = module::getShape(slice_r_op.getOutput());
    int64_t h = slice_r_outshape[2];
    auto mulconst_or_mulshift_output = mulconst_or_mulshift_op->getResult(0);
    auto mulconst_or_mulshift_shape =
        module::getShape(mulconst_or_mulshift_output);
    if (h != mulconst_or_mulshift_shape[2])
      return failure();
    if (*module::getI64Array(unsqueeze_0_op.getAxes()) !=
        std::vector<int64_t>{-1})
      return failure();
    if (*module::getI64Array(unsqueeze_1_op.getAxes()) !=
        std::vector<int64_t>{-1})
      return failure();
    if ((concat_0_op.getAxis()) != 4)
      return failure();
    auto reshape_outshape = module::getShape(reshape_op.getOutput());
    if (reshape_outshape.size() != 4 || reshape_outshape[2] != h)
      return failure();
    auto mul_0_outshape = module::getShape(mul_0_op.getOutput());
    if (h != mul_0_outshape[2])
      return failure();
    auto mul_1_outshape = module::getShape(mul_1_op.getOutput());
    if (h != mul_1_outshape[2])
      return failure();
    auto add_outshape = module::getShape(add_op.getOutput());
    if (h != add_outshape[2])
      return failure();
    if ((concat_1_op.getAxis()) != 2)
      return failure();
    // get rid of this permute op
    auto output = op.getInput();
    op.getOutput().replaceAllUsesWith(output);
    auto permute_outshape = module::getShape(op.getOutput());
    rewriter.eraseOp(op);
    int64_t batch, head_n, hw, head_sz;
    batch = permute_outshape[0];
    head_n = permute_outshape[1];
    hw = permute_outshape[2];
    head_sz = permute_outshape[3];
    std::vector<int64_t> slice_l_shape{batch, 1, head_n, head_sz};
    module::setShape(slice_l_op.getOutput(), slice_l_shape);
    slice_l_op->setAttr("ends", rewriter.getI64ArrayAttr(slice_l_shape));
    std::vector<int64_t> common_shape{batch, hw - 1, head_n, head_sz};
    module::setShape(slice_r_op.getOutput(), common_shape);
    std::vector<int64_t> new_ends{batch, hw, head_n, head_sz};
    slice_r_op->setAttr("ends", rewriter.getI64ArrayAttr(new_ends));
    std::vector<int64_t> new_offsets{0, 1, 0, 0};
    slice_r_op->setAttr("offset", rewriter.getI64ArrayAttr(new_offsets));
    module::setShape(mul_0_op.getOutput(), common_shape);
    auto mul_0_weight = mul_0_op.getInputs()[1];
    if (module::isWeight(mul_0_weight)) {
      auto weight_0_shape = module::getShape(mul_0_weight);
      std::vector<int64_t> new_0_shape{weight_0_shape[0], weight_0_shape[2],
                                       weight_0_shape[1], weight_0_shape[3]};
      module::setShape(mul_0_weight, new_0_shape);
    }
    std::vector<int64_t> slice_1_shape{batch, hw - 1, head_n, head_sz / 2};
    module::setShape(slice_1_op.getOutput(), slice_1_shape);
    slice_1_op->setAttr("ends", rewriter.getI64ArrayAttr(common_shape));
    module::setShape(slice_2_op.getOutput(), slice_1_shape);
    slice_2_op->setAttr("ends", rewriter.getI64ArrayAttr(common_shape));
    module::setShape(mulconst_or_mulshift_op->getResult(0), slice_1_shape);
    std::vector<int64_t> unsqueeze_0_shape{batch, hw - 1, head_n, head_sz / 2,
                                           1};
    module::setShape(unsqueeze_0_op.getOutput(), unsqueeze_0_shape);

    // reshape_after_unsqueeze_0: 1*576*6*32*1->1*576*(6*32)*1
    std::vector<int64_t> reshape_after_unsqueeze_shape{batch, hw - 1,
                                                       head_n * head_sz / 2, 1};
    auto reshape_after_unsqueeze_0_type = RankedTensorType::get(
        reshape_after_unsqueeze_shape,
        module::getElementType(unsqueeze_0_op.getOutput()));
    auto reshape_after_unsqueeze_0_loc = NameLoc::get(rewriter.getStringAttr(
        module::getName(unsqueeze_0_op.getOutput()).str() +
        "_reshape__after_unsqueeze_0"));
    rewriter.setInsertionPointAfter(unsqueeze_0_op);
    auto reshape_after_unsqueeze_0_op = rewriter.create<tpu::ReshapeOp>(
        reshape_after_unsqueeze_0_loc, reshape_after_unsqueeze_0_type,
        ValueRange{unsqueeze_0_op.getOutput()});
    rewriter.replaceAllUsesExcept(unsqueeze_0_op.getOutput(),
                                  reshape_after_unsqueeze_0_op.getOutput(),
                                  reshape_after_unsqueeze_0_op);
    module::setShape(unsqueeze_1_op.getOutput(), unsqueeze_0_shape);
    auto reshape_after_unsqueeze_1_type = RankedTensorType::get(
        reshape_after_unsqueeze_shape,
        module::getElementType(unsqueeze_1_op.getOutput()));
    auto reshape_after_unsqueeze_1_loc = NameLoc::get(rewriter.getStringAttr(
        module::getName(unsqueeze_1_op.getOutput()).str() +
        "_reshape__after_unsqueeze_1"));
    rewriter.setInsertionPointAfter(unsqueeze_1_op);
    auto reshape_after_unsqueeze_1_op = rewriter.create<tpu::ReshapeOp>(
        reshape_after_unsqueeze_1_loc, reshape_after_unsqueeze_1_type,
        ValueRange{unsqueeze_1_op.getOutput()});
    rewriter.replaceAllUsesExcept(unsqueeze_1_op.getOutput(),
                                  reshape_after_unsqueeze_1_op.getOutput(),
                                  reshape_after_unsqueeze_1_op);
    std::vector<int64_t> concat_0_shape{batch, hw - 1, head_n * head_sz / 2, 2};
    module::setShape(concat_0_op.getOutput(), concat_0_shape);
    concat_0_op->setAttr("axis", rewriter.getSI32IntegerAttr(3));
    std::vector<int64_t> reshape_after_concat_0_shape{batch, hw - 1, head_n,
                                                      head_sz / 2, 2};
    auto reshape_after_concat_0_type =
        RankedTensorType::get(reshape_after_concat_0_shape,
                              module::getElementType(concat_0_op.getOutput()));
    auto reshape_after_concat_0_loc = NameLoc::get(
        rewriter.getStringAttr(module::getName(concat_0_op.getOutput()).str() +
                               "_reshape__after_concat_0"));
    rewriter.setInsertionPointAfter(concat_0_op);
    auto reshape_after_concat_0_op = rewriter.create<tpu::ReshapeOp>(
        reshape_after_concat_0_loc, reshape_after_concat_0_type,
        ValueRange{concat_0_op.getOutput()});
    rewriter.replaceAllUsesExcept(concat_0_op.getOutput(),
                                  reshape_after_concat_0_op.getOutput(),
                                  reshape_after_concat_0_op);
    module::setShape(reshape_op.getOutput(), common_shape);
    module::setShape(mul_1_op.getOutput(), common_shape);
    auto mul_1_weight = mul_1_op.getInputs()[1];
    if (module::isWeight(mul_1_weight)) {
      auto weight_1_shape = module::getShape(mul_1_weight);
      std::vector<int64_t> new_1_shape{weight_1_shape[0], weight_1_shape[2],
                                       weight_1_shape[1], weight_1_shape[3]};
      module::setShape(mul_1_weight, new_1_shape);
    }
    module::setShape(add_op.getOutput(), common_shape);
    std::vector<int64_t> concat_1_shape{batch, hw, head_n, head_sz};
    module::setShape(concat_1_op.getOutput(), concat_1_shape);
    concat_1_op->setAttr("axis", rewriter.getSI32IntegerAttr(1));
    // create permute: 1x577x6x64 -> 1x6x577x64
    std::vector<NamedAttribute> attrs;
    attrs.push_back(
        rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(order_0213)));
    auto permute_loc = NameLoc::get(rewriter.getStringAttr(
        module::getName(concat_1_op.getOutput()).str() + "_permute"));
    auto permute_type = RankedTensorType::get(
        concat_1_shape, module::getElementType(concat_1_op.getOutput()));
    rewriter.setInsertionPointAfter(concat_1_op);
    auto permute_op = rewriter.create<tpu::PermuteOp>(
        permute_loc, permute_type,
        ValueRange{concat_1_op.getOutput(), module::getNoneOp(concat_1_op)},
        attrs);
    std::vector<int64_t> permute_shape{batch, head_n, hw, head_sz};
    module::setShape(permute_op.getOutput(), permute_shape);
    rewriter.replaceAllUsesExcept(concat_1_op.getOutput(),
                                  permute_op.getOutput(), permute_op);
    for (auto mulshift_op : mulshifts) {
      module::setShape(mulshift_op->getResult(0),
                       module::getShape(mulshift_op->getOperand(0)));
    }
    return success();
  }
};

/**
 *               -> Slice -> squeeze -> ...        -> Slice -> ...
 *              /                                 /
 * A -> Reshape --> Slice -> squeeze -> ... => A  --> Slice -> ...
 */
class ReshapeSliceSqueezePattern : public OpRewriterPatternEx<tpu::ReshapeOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;
public:
  ReshapeSliceSqueezePattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::ReshapeOp>(
            context, "ReshapeSliceSqueezePattern", benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::ReshapeOp op,
                                    PatternRewriter &rewriter) const override {
    auto in = op.getInput();
    auto shape = module::getShape(in);
    auto users = std::vector<Operation *>(op->user_begin(), op->user_end());
    int idx = 0;
    LogicalResult change = failure();
    for (auto user : users) {
      if (!isa<tpu::SliceOp>(user) || !user->hasOneUse()) {
        continue;
      }
      auto next_op = *user->user_begin();
      if (!isa<tpu::SqueezeOp>(next_op) || !next_op->hasOneUse()) {
        continue;
      }
      auto slice = cast<tpu::SliceOp>(user);
      auto squeeze = cast<tpu::SqueezeOp>(next_op);
      auto offset = module::getI64Array(slice.getOffset());
      auto steps = module::getI64Array(slice.getSteps());
      auto ends = module::getI64Array(slice.getEnds());
      auto in_shape = module::getShape(slice.getInput());
      auto out_shape = module::getShape(slice.getOutput());
      int ax = -1;
      int inner_size = 1;
      for (int i = 0; i < in_shape.size(); ++i) {
        if (in_shape[i] != out_shape[i]) {
          if (ax == -1) {
            ax = i;
          } else {
            ax = -2;
          }
        }
        if (ax > -1 && i >= ax) {
          inner_size *= in_shape[i];
        }
      }
      if (ax < 0 || ax >= steps->size() || steps->at(ax) != 1 ||
          ax >= shape.size() || inner_size != shape[ax]) {
        break;
      }
      auto noneOp = module::getNoneOp(op);
      std::vector<Value> operands{in, noneOp, noneOp, noneOp, noneOp};
      std::vector<int64_t> new_offset(shape.size(), 0);
      std::vector<int64_t> new_steps(shape.size(), 1);
      std::vector<int64_t> new_ends(shape.size(), -1);
      new_offset[ax] = offset->at(ax) * inner_size / in_shape[ax];
      new_ends[ax] = inner_size / in_shape[ax] + new_offset[ax];
      std::vector<NamedAttribute> attrs;
      attrs.push_back(rewriter.getNamedAttr(
          "offset", rewriter.getI64ArrayAttr(new_offset)));
      attrs.push_back(
          rewriter.getNamedAttr("steps", rewriter.getI64ArrayAttr(new_steps)));
      attrs.push_back(
          rewriter.getNamedAttr("ends", rewriter.getI64ArrayAttr(new_ends)));

      rewriter.setInsertionPointAfterValue(in);
      const std::string name_slice =
          module::getName(in).str() + "_slice_" + std::to_string(idx++);
      const auto &loc_slice = NameLoc::get(rewriter.getStringAttr(name_slice));
      auto new_slice = rewriter.create<tpu::SliceOp>(
          loc_slice, squeeze.getOutput().getType(), operands, attrs);
      squeeze.getOutput().replaceAllUsesWith(new_slice.getOutput());
      rewriter.eraseOp(squeeze);
      rewriter.eraseOp(slice);
      change = success();
    }
    if (std::distance(op->user_begin(), op->user_end()) == 0) {
      rewriter.eraseOp(op);
    }
    return change;
  }
};

// merge_mode = 1: only merge weight oc
// merge_mode = 2: merge weight ic and oc
static Value merge_conv_weight(PatternRewriter &rewriter, Operation *op,
                               Value w0, Value w1, int merge_mode,
                               std::string suffix) {
  auto op0 = w0.getDefiningOp();
  auto op1 = w1.getDefiningOp();
  auto weight0 = dyn_cast<top::WeightOp>(op0);
  auto weight1 = dyn_cast<top::WeightOp>(op1);
  auto data0 = weight0.read<int8_t>();
  auto data1 = weight1.read<int8_t>();

  auto wshape0 = module::getShape(weight0.getOutput());
  // auto wshape1 = module::getShape(weight1.getOutput());
  std::shared_ptr<std::vector<int8_t>> new_data;
  std::vector<int64_t> new_shape{wshape0[0], wshape0[1], wshape0[2],
                                 wshape0[3]};
  if (merge_mode == 1) {
    new_shape[0] = wshape0[0] * 2;
    int size = data0->size() + data1->size();
    new_data = std::make_shared<std::vector<int8_t>>(size, 0);
    std::copy(data0->data(), data0->data() + data0->size(), new_data->data());
    std::copy(data1->data(), data1->data() + data1->size(),
              new_data->data() + data0->size());
  } else if (merge_mode == 2) {
    new_shape[0] = wshape0[0] * 2;
    new_shape[1] = wshape0[1] * 2;
    int size = (data0->size() + data1->size()) * 2;
    new_data = std::make_shared<std::vector<int8_t>>(size, 0);
    int size0 = data0->size() * 2;
    int offset = wshape0[1] * wshape0[2] * wshape0[3];
    for (int i = 0; i < wshape0[0]; ++i) {
      std::copy(data0->data() + offset * i, data0->data() + offset * (i + 1),
                new_data->data() + offset * i * 2);
      std::copy(data1->data() + offset * i, data1->data() + offset * (i + 1),
                new_data->data() + size0 + offset * i * 2 + offset);
    }
  } else {
    return nullptr;
  }
  // auto stype = module::getStorageType(weight0.getOutput());
  rewriter.setInsertionPointAfter(op);
  auto new_type = RankedTensorType::get(
      new_shape, module::getElementType(weight0.getOutput()));
  return top::WeightOp::create<int8_t>(op0, suffix, *new_data, new_type);
}

static Value merge_conv_bias(PatternRewriter &rewriter, Operation *op, Value b0,
                             Value b1, std::string suffix) {
  auto op0 = b0.getDefiningOp();
  auto op1 = b1.getDefiningOp();
  auto bias0 = dyn_cast<top::WeightOp>(op0);
  auto bias1 = dyn_cast<top::WeightOp>(op1);
  auto data0 = bias0.read<int32_t>();
  auto data1 = bias1.read<int32_t>();

  auto bshape0 = module::getShape(bias0.getOutput());
  std::vector<int64_t> new_shape{bshape0[0], bshape0[1] * 2, bshape0[2],
                                 bshape0[3]};
  std::shared_ptr<std::vector<int32_t>> new_data =
      std::make_shared<std::vector<int32_t>>(new_shape[1], 0);
  std::copy(data0->data(), data0->data() + data0->size(), new_data->data());
  std::copy(data1->data(), data1->data() + data1->size(),
            new_data->data() + data0->size());
  // auto stype = module::getStorageType(bias0.getOutput());
  rewriter.setInsertionPointAfter(op);
  auto new_type = RankedTensorType::get(
      new_shape, module::getElementType(bias0.getOutput()));
  return top::WeightOp::create<int32_t>(op0, suffix, *new_data, new_type);
}

static tpu::SliceOp create_slice_op(PatternRewriter &rewriter, Operation *op,
                                    Value input, int offset, int end,
                                    std::string suffix) {
  auto name = module::getName(input);
  auto new_name = name.str() + "_" + suffix;
  auto new_loc = NameLoc::get(rewriter.getStringAttr(new_name));
  rewriter.setInsertionPointAfterValue(input);
  std::vector<int64_t> new_shape = module::getShape(input);
  std::vector<int64_t> offset_v(new_shape.size(), 0);
  std::vector<int64_t> step_v(new_shape.size(), 1);
  std::vector<int64_t> end_v = new_shape;
  offset_v[1] = offset;
  end_v[1] = end;
  new_shape[1] = end - offset;
  std::vector<NamedAttribute> attrs;
  attrs.push_back(
      rewriter.getNamedAttr("offset", rewriter.getI64ArrayAttr(offset_v)));
  attrs.push_back(
      rewriter.getNamedAttr("steps", rewriter.getI64ArrayAttr(step_v)));
  attrs.push_back(
      rewriter.getNamedAttr("ends", rewriter.getI64ArrayAttr(end_v)));
  attrs.push_back(rewriter.getNamedAttr("axis", rewriter.getI64IntegerAttr(1)));
  auto new_type = module::getTypeLike(input, new_shape);
  auto none = module::getNoneOp(input.getDefiningOp());
  auto new_op = rewriter.create<tpu::SliceOp>(
      new_loc, new_type, ValueRange{input, none, none, none, none}, attrs);

  return new_op;
}

// Conv merge requant
class ConvMergeRequant : public OpRewriterPatternEx<tpu::Conv2DOp> {
private:
  enum class ConvInt32OverflowRisk { None, Bias, Accumulator, Unknown };

  static ConvInt32OverflowRisk get_conv_int32_overflow_risk(tpu::Conv2DOp op);
  static void rewrite_conv_bias_overflow(tpu::Conv2DOp op,
                                         PatternRewriter &rewriter);

public:
  using OpRewriterPatternEx::OpRewriterPatternEx;
  ConvMergeRequant(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::Conv2DOp>(context, "ConvMergeRequant",
                                           benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::Conv2DOp op,
                                    PatternRewriter &rewriter) const override {
    auto left = op.getInput();
    auto right = op.getFilter();
    auto bias = op.getBias();

    auto stype = module::getStorageType(left);
    if (!stype.isInteger(8)) {
      return failure();
    }

    if (op->hasOneUse() == false) {
      return failure();
    }

    auto *user = *op.getOutput().getUsers().begin();
    const bool has_requant_user =
        isa<tpu::RequantIntOp>(user) || isa<tpu::RequantIntAxisOp>(user);
    if (has_requant_user && op.getWithBias() && !op.getCoeffMerged() &&
        !op.getDoRelu() &&
        module::getStorageType(op.getFilter()).isInteger(8) &&
        module::getStorageType(op.getOutput()).isInteger(32) &&
        module::getStorageType(op.getBias()).isInteger(32) &&
        op.getUseWinograd().value_or(0) == 0 &&
        !op.getDoLeakyRelu().value_or(false)) {
      const auto risk = get_conv_int32_overflow_risk(op);
      if (risk == ConvInt32OverflowRisk::Accumulator) {
        op.emitError("BM1688 convolution accumulator may overflow INT32 before "
                     "bias; splitting bias cannot preserve the result");
        return failure();
      }
      if (risk == ConvInt32OverflowRisk::Bias) {
        rewrite_conv_bias_overflow(op, rewriter);
        return success();
      }
    }

    std::vector<int64_t> rshift_v;
    std::vector<int64_t> multiplier_v;
    auto shape = module::getShape(op.getOutput());
    if (auto requant_op =
            dyn_cast<tpu::RequantIntOp>(*(op.getOutput().getUsers().begin()))) {
      if (requant_op.getQuantMode() != tpu::RequantMode::MultiplierShift)
        return failure();
      // if (!module::getStorageType(requant_op.getOutput()).isInteger(8))
      //   return failure();
      // Conv merge requant_int
      multiplier_v.assign(shape[1], requant_op.getMultiplier());
      rshift_v.assign(shape[1], requant_op.getRshift());
      op.setMultiplierAttr(
          rewriter.getI64ArrayAttr(ArrayRef<int64_t>{multiplier_v}));
      op.setRshiftAttr(rewriter.getI64ArrayAttr(ArrayRef<int64_t>{rshift_v}));
      op.setQuantModeAttr(requant_op.getQuantModeAttr());
      op.setRoundModeAttr(requant_op.getRoundModeAttr());
      rewriter.setInsertionPointAfter(op);
      auto s_op = rewriter.create<tpu::Conv2DOp>(
          requant_op->getLoc(), requant_op.getOutput().getType(),
          ValueRange{left, right, bias}, op->getAttrs());
      requant_op.replaceAllUsesWith(s_op.getOutput());
      return success();
    }

    if (auto requant_op = dyn_cast<tpu::RequantIntAxisOp>(
            *(op.getOutput().getUsers().begin()))) {
      if (requant_op.getQuantMode() != tpu::RequantMode::MultiplierShift)
        return failure();
      // if (!module::getStorageType(requant_op.getOutput()).isInteger(8))
      //   return failure();
      // Conv merge requant_int_axis
      auto requant =
          dyn_cast<top::WeightOp>(requant_op.getQuant().getDefiningOp());
      auto data = requant.read<int32_t>();
      if (module::isBM1688() || module::isSG2380() || module::isCV184X() ||
          module::isSGTPUV8() || module::isCV84X6()) {
        for (int i = 0; i < shape[1]; ++i) {
          multiplier_v.push_back(data->data()[i * 2]);
          rshift_v.push_back(-(data->data()[i * 2 + 1] & 0xffff));
        }
      } else {
        for (int i = 0; i < shape[1]; ++i) {
          multiplier_v.push_back(data->data()[i * 3]);
          rshift_v.push_back(-(data->data()[i * 3 + 1]));
        }
      }
      op.setMultiplierAttr(
          rewriter.getI64ArrayAttr(ArrayRef<int64_t>{multiplier_v}));
      op.setRshiftAttr(rewriter.getI64ArrayAttr(ArrayRef<int64_t>{rshift_v}));
      op.setQuantModeAttr(requant_op.getQuantModeAttr());
      op.setRoundModeAttr(requant_op.getRoundModeAttr());
      rewriter.setInsertionPointAfter(op);
      auto s_op = rewriter.create<tpu::Conv2DOp>(
          requant_op->getLoc(), requant_op.getOutput().getType(),
          ValueRange{left, right, bias}, op->getAttrs());
      requant_op.replaceAllUsesWith(s_op.getOutput());
      return success();
    }

    return failure();
  }
};

ConvMergeRequant::ConvInt32OverflowRisk
ConvMergeRequant::get_conv_int32_overflow_risk(tpu::Conv2DOp op) {
  auto filter_op = dyn_cast<top::WeightOp>(op.getFilter().getDefiningOp());
  auto bias_op = dyn_cast<top::WeightOp>(op.getBias().getDefiningOp());
  if (!filter_op || !bias_op || !module::isUniformQuantized(op.getInput())) {
    return ConvInt32OverflowRisk::Unknown;
  }

  auto input_qtype = module::getUniformQuantizedType(op.getInput());
  int64_t input_min = std::min<int64_t>(input_qtype.getStorageTypeMin(), 0);
  int64_t input_max = std::max<int64_t>(input_qtype.getStorageTypeMax(), 0);
  auto filter_stype = module::getStorageType(op.getFilter());
  auto filter_data = filter_op.read<int8_t>();
  auto bias_data = bias_op.read<int32_t>();
  auto output_shape = module::getShape(op.getOutput());
  if (output_shape.size() < 2 || output_shape[1] <= 0 ||
      filter_data->size() % output_shape[1] != 0 ||
      bias_data->size() != output_shape[1]) {
    return ConvInt32OverflowRisk::Unknown;
  }

  const int64_t int32_min = std::numeric_limits<int32_t>::min();
  const int64_t int32_max = std::numeric_limits<int32_t>::max();
  const int64_t kernel_size = filter_data->size() / output_shape[1];
  const int64_t kernel_zp = op.getKernelZp();
  bool bias_overflow = false;
  for (int64_t oc = 0; oc < output_shape[1]; ++oc) {
    int64_t dot_min = 0;
    int64_t dot_max = 0;
    for (int64_t k = 0; k < kernel_size; ++k) {
      const auto raw = filter_data->at(oc * kernel_size + k);
      const int64_t weight =
          (filter_stype.isUnsignedInteger(8) ? static_cast<uint8_t>(raw)
                                             : raw) -
          kernel_zp;
      const int64_t product0 = input_min * weight;
      const int64_t product1 = input_max * weight;
      dot_min += std::min(product0, product1);
      dot_max += std::max(product0, product1);
    }
    if (dot_min < int32_min || dot_max > int32_max) {
      return ConvInt32OverflowRisk::Accumulator;
    }
    const int64_t with_bias_min = dot_min + bias_data->at(oc);
    const int64_t with_bias_max = dot_max + bias_data->at(oc);
    bias_overflow |= with_bias_min < int32_min || with_bias_max > int32_max;
  }
  return bias_overflow ? ConvInt32OverflowRisk::Bias
                       : ConvInt32OverflowRisk::None;
}

void ConvMergeRequant::rewrite_conv_bias_overflow(tpu::Conv2DOp op,
                                                  PatternRewriter &rewriter) {
  auto bias_op = cast<top::WeightOp>(op.getBias().getDefiningOp());
  auto bias_data = bias_op.read<int32_t>();
  auto output_shape = module::getShape(op.getOutput());
  auto bias_type =
      RankedTensorType::get({1, output_shape[1], 1, 1}, rewriter.getI32Type());
  auto broadcast_bias =
      top::WeightOp::create(op, "bias_add", *bias_data, bias_type);

  rewriter.setInsertionPoint(op);
  auto *new_conv_op = rewriter.clone(*op);
  auto new_conv = cast<tpu::Conv2DOp>(new_conv_op);
  new_conv_op->setOperand(2, module::getNoneOp(op));
  new_conv_op->setAttr("with_bias", rewriter.getBoolAttr(false));
  module::setLocSuffix(new_conv_op, "no_bias");

  rewriter.setInsertionPointAfter(new_conv_op);
  auto add = rewriter.create<tpu::AddOp>(
      op.getLoc(), op.getOutput().getType(),
      ValueRange{new_conv.getOutput(), broadcast_bias});
  rewriter.replaceOp(op, add.getOutput());
}

class ConvMergePattern : public OpRewriterPatternEx<tpu::Conv2DOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  ConvMergePattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::Conv2DOp>(context, "ConvMergePattern",
                                           benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::Conv2DOp op,
                                    PatternRewriter &rewriter) const override {
    auto in = op.getInput();
    if (!module::isUniformQuantized(in)) {
      return failure();
    }
    auto pre_op = in.getDefiningOp();

    auto ins = pre_op->getOperands();
    if (!isa<tpu::ConcatOp>(pre_op) || ins.size() != 3) {
      return failure();
    }

    tpu::Conv2DOp conv1 = nullptr, conv2 = nullptr, conv3 = nullptr;
    for (size_t i = 0; i < ins.size(); ++i) {
      if (!isa<tpu::Conv2DOp>(ins[i].getDefiningOp())) {
        return failure();
      }

      auto op_ = ins[i].getDefiningOp();
      int num_conv = 1;
      int num_users = std::distance(op_->user_begin(), op_->user_end());
      while (num_users == 1) {
        op_ = op_->getOperand(0).getDefiningOp();
        num_users = std::distance(op_->user_begin(), op_->user_end());
        if (num_users == 1) {
          if (!isa<tpu::Conv2DOp>(op_)) {
            return failure();
          }
          num_conv++;
        }
      }
      if (num_conv == 1) {
        conv1 = cast<tpu::Conv2DOp>(ins[i].getDefiningOp());
      } else if (num_conv == 2) {
        conv2 = cast<tpu::Conv2DOp>(ins[i].getDefiningOp());
      } else if (num_conv == 3) {
        conv3 = cast<tpu::Conv2DOp>(ins[i].getDefiningOp());
      } else {
        return failure();
      }
    }
    if (conv1 == nullptr || conv2 == nullptr || conv3 == nullptr) {
      return failure();
    }
    auto conv2_ishape = module::getShape(conv2->getOperand(0));
    auto conv2_wshape = module::getShape(conv2->getOperand(1));
    auto conv3_ishape = module::getShape(conv3->getOperand(0));
    auto conv3_wshape = module::getShape(conv3->getOperand(1));
    if (conv2_ishape[1] != 32 || conv2_wshape[0] != 32 ||
        conv3_ishape[1] != 32 || conv3_wshape[0] != 32) {
      return failure();
    }
    auto conv4 = dyn_cast<tpu::Conv2DOp>(conv2->getOperand(0).getDefiningOp());
    auto conv5 = dyn_cast<tpu::Conv2DOp>(conv3->getOperand(0).getDefiningOp());
    auto conv4_ishape = module::getShape(conv4->getOperand(0));
    auto conv4_wshape = module::getShape(conv4->getOperand(1));
    auto conv5_ishape = module::getShape(conv5->getOperand(0));
    auto conv5_wshape = module::getShape(conv5->getOperand(1));
    if (conv4_ishape[1] != 256 || conv4_wshape[0] != 32 ||
        conv5_ishape[1] != 32 || conv5_wshape[0] != 32) {
      return failure();
    }
    auto conv6 = dyn_cast<tpu::Conv2DOp>(conv5->getOperand(0).getDefiningOp());
    auto conv6_ishape = module::getShape(conv6->getOperand(0));
    auto conv6_wshape = module::getShape(conv6->getOperand(1));
    if (conv6_ishape[1] != 256 || conv6_wshape[0] != 32) {
      return failure();
    }
    auto src_op = conv6.getInput().getDefiningOp();

    // merge conv4 and conv6
    auto new_weight0 = merge_conv_weight(rewriter, src_op, conv4->getOperand(1),
                                         conv6->getOperand(1), 1, "merge_0");
    auto new_bias0 =
        merge_conv_bias(rewriter, new_weight0.getDefiningOp(),
                        conv4->getOperand(2), conv6->getOperand(2), "merge_0");
    auto multi4 =
        module::getI64Array(conv4.getMultiplier(), conv4_wshape[0], 1);
    auto multi6 =
        module::getI64Array(conv6.getMultiplier(), conv6_wshape[0], 1);
    auto rshift4 = module::getI64Array(conv4.getRshift(), conv4_wshape[0], 0);
    auto rshift6 = module::getI64Array(conv6.getRshift(), conv6_wshape[0], 0);
    std::vector<int64_t> new_multi0(conv4_wshape[0] * 2, 0);
    std::vector<int64_t> new_rshift0(conv4_wshape[0] * 2, 0);
    std::copy(multi4->begin(), multi4->end(), new_multi0.begin());
    std::copy(rshift4->begin(), rshift4->end(), new_rshift0.begin());
    std::copy(multi6->begin(), multi6->end(),
              new_multi0.begin() + conv4_wshape[0]);
    std::copy(rshift6->begin(), rshift6->end(),
              new_rshift0.begin() + conv4_wshape[0]);

    std::vector<int64_t> conv6_oshape = module::getShape(conv6.getOutput());
    conv6_oshape[1] = conv4_wshape[0] + conv6_wshape[0];
    std::string conv_name6 =
        module::getName(conv6.getOperation()).str() + "_merge_0";
    auto new_loc0 = NameLoc::get(rewriter.getStringAttr(conv_name6));
    auto new_type0 = module::getTypeLike(conv6.getOutput(), conv6_oshape);
    std::vector<Value> operands0{src_op->getResult(0), new_weight0, new_bias0};
    std::vector<NamedAttribute> attrs0;
    for (auto &attr : conv6->getAttrs()) {
      attrs0.push_back(attr);
    }
    rewriter.setInsertionPointAfter(src_op);
    auto new_conv0 =
        rewriter.create<tpu::Conv2DOp>(new_loc0, new_type0, operands0, attrs0);
    new_conv0.setMultiplierAttr(rewriter.getI64ArrayAttr(new_multi0));
    new_conv0.setRshiftAttr(rewriter.getI64ArrayAttr(new_rshift0));
    new_weight0.getDefiningOp()->moveBefore(new_conv0);
    new_bias0.getDefiningOp()->moveBefore(new_conv0);

    // merge conv2 and conv5
    auto new_weight1 =
        merge_conv_weight(rewriter, new_conv0, conv2->getOperand(1),
                          conv5->getOperand(1), 2, "merge_1");
    auto new_bias1 =
        merge_conv_bias(rewriter, new_weight1.getDefiningOp(),
                        conv2->getOperand(2), conv5->getOperand(2), "merge_1");
    auto multi2 =
        module::getI64Array(conv2.getMultiplier(), conv2_wshape[0], 1);
    auto multi5 =
        module::getI64Array(conv5.getMultiplier(), conv5_wshape[0], 1);
    auto rshift2 = module::getI64Array(conv2.getRshift(), conv2_wshape[0], 0);
    auto rshift5 = module::getI64Array(conv5.getRshift(), conv5_wshape[0], 0);
    std::vector<int64_t> new_multi1(conv2_wshape[0] * 2, 0);
    std::vector<int64_t> new_rshift1(conv5_wshape[0] * 2, 0);
    std::copy(multi2->begin(), multi2->end(), new_multi1.begin());
    std::copy(rshift2->begin(), rshift2->end(), new_rshift1.begin());
    std::copy(multi5->begin(), multi5->end(),
              new_multi1.begin() + conv5_wshape[0]);
    std::copy(rshift5->begin(), rshift5->end(),
              new_rshift1.begin() + conv5_wshape[0]);
    std::vector<int64_t> conv5_oshape = module::getShape(conv5.getOutput());
    conv5_oshape[1] = conv2_wshape[0] + conv5_wshape[0];
    std::string conv_name5 =
        module::getName(conv5.getOperation()).str() + "_merge_1";
    auto new_loc1 = NameLoc::get(rewriter.getStringAttr(conv_name5));
    auto new_type1 = module::getTypeLike(conv5.getOutput(), conv5_oshape);
    std::vector<Value> operands1{new_conv0.getResult(), new_weight1, new_bias1};
    std::vector<NamedAttribute> attrs1;
    for (auto &attr : conv2->getAttrs()) {
      attrs1.push_back(attr);
    }
    rewriter.setInsertionPointAfter(new_conv0);
    auto new_conv1 =
        rewriter.create<tpu::Conv2DOp>(new_loc1, new_type1, operands1, attrs1);
    new_conv1.setMultiplierAttr(rewriter.getI64ArrayAttr(new_multi1));
    new_conv1.setRshiftAttr(rewriter.getI64ArrayAttr(new_rshift1));
    new_weight1.getDefiningOp()->moveBefore(new_conv1);
    new_bias1.getDefiningOp()->moveBefore(new_conv1);

    // create SliceOp
    auto slice0 = create_slice_op(rewriter, new_conv1, new_conv1.getResult(), 0,
                                  32, "slice_0");
    auto slice1 = create_slice_op(rewriter, slice0, new_conv1.getResult(), 32,
                                  64, "slice_1");

    // replace
    conv2.replaceAllUsesWith(slice0.getResult());
    conv5.replaceAllUsesWith(slice1.getResult());
    rewriter.eraseOp(conv5);
    rewriter.eraseOp(conv2);
    rewriter.eraseOp(conv6);
    rewriter.eraseOp(conv4);
    return success();
  }
};

class NoneZeroFixRowMajor : public OpRewriterPatternEx<tpu::NonZeroOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  NoneZeroFixRowMajor(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::NonZeroOp>(context, "NoneZeroFixRowMajor",
                                            benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::NonZeroOp op,
                                    PatternRewriter &rewriter) const override {
    const int order = op.getOrder().str() == "ColMajor" ? 0 : 1;
    if (order == 0) {
      return failure();
    }
    auto type = op.getResult().getType();
    op->setAttr("order", rewriter.getStringAttr("ColMajor"));
    auto out_shape = module::getShape(op.getOutput());
    std::vector<int64_t> new_out_shape = {out_shape[1], out_shape[0]};
    module::setShape(op.getOutput(), new_out_shape);

    rewriter.setInsertionPointAfter(op);
    auto permute_out = NameLoc::get(rewriter.getStringAttr(
        module::getName(op.getOutput()).str() + "_permute"));
    std::vector<NamedAttribute> attrs;
    std::vector<int64_t> Porder = {1, 0};
    attrs.push_back(
        rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(Porder)));
    auto permute_op = rewriter.create<tpu::PermuteOp>(
        permute_out, type, ValueRange{op.getOutput(), module::getNoneOp(op)},
        attrs);
    rewriter.replaceAllUsesExcept(op.getOutput(), permute_op.getOutput(),
                                  permute_op);
    return success();
  }
};

class SplitReduceL2Pattern : public OpRewriterPatternEx<tpu::ReduceOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  SplitReduceL2Pattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::ReduceOp>(context, "SplitReduceL2Pattern",
                                           benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::ReduceOp op,
                                    PatternRewriter &rewriter) const override {
    /* ReduceL2(1x6x8x65536)->Reshape(1x48x256x256)+ReduceL2(1x48x256x1)+ReduceL2(1x48x1x1)+Reshape(1x6x8x1)
     * ReduceL2(1x48x65536)->Reshape(48x256x256)+ReduceL2(48x256x1)+ReduceL2(48x1x1)+Reshape(1x48x1)
     */
    // TODO : support quant type; consider the divisor of the reduced dim;
    auto mode = op.getMode();
    auto input = op.getInput();
    auto output = op.getOutput();
    auto input_shape = module::getShape(input);
    int input_dim = input_shape.size();
    // if (input_shape.size() != 3) {
    //   return failure();
    // }
    auto axes = module::getI64Array(op.getAxes());
    if (axes->size() != 1)
      return failure();
    int split_dim = axes->at(0);
    if (input_dim < 3 || split_dim != (input_dim - 1) ||
        input_shape[split_dim] != 65536)
      return failure();

    auto name = module::getName(input);
    std::vector<Value> operands;
    std::vector<int64_t> reshape0_shape = input_shape;
    reshape0_shape[split_dim - 2] *= reshape0_shape[split_dim - 1];
    reshape0_shape[split_dim - 1] = reshape0_shape[split_dim] = 256;
    auto reshape0_type = module::getTypeLike(output, reshape0_shape);
    auto loc_reshape0 =
        NameLoc::get(rewriter.getStringAttr(name.str() + "_reshape0"));
    rewriter.setInsertionPointAfterValue(input);
    auto reshape_op0 = rewriter.create<tpu::ReshapeOp>(
        loc_reshape0, reshape0_type, ValueRange{input});

    std::vector<int64_t> reducel2_0_shape = reshape0_shape;
    reducel2_0_shape[split_dim] = 1;
    auto reducel2_type0 = module::getTypeLike(output, reducel2_0_shape);
    auto loc_reduce0 =
        NameLoc::get(rewriter.getStringAttr(name.str() + "_reduce0"));
    rewriter.setInsertionPointAfter(reshape_op0);
    operands.push_back(reshape_op0.getOutput());
    auto noneOp = module::getNoneOp(op);
    for (int i = operands.size(); i < 3; i++) {
      operands.push_back(noneOp);
    }
    std::vector<NamedAttribute> attrs;
    attrs.push_back(
        rewriter.getNamedAttr("mode", rewriter.getStringAttr(mode)));
    attrs.push_back(rewriter.getNamedAttr("axes", op.getAxes()));
    attrs.push_back(rewriter.getNamedAttr(
        "keepdims", rewriter.getBoolAttr(op.getKeepdims())));
    auto reducel2_op0 = rewriter.create<tpu::ReduceOp>(
        loc_reduce0, reducel2_type0, operands, attrs);

    operands.clear();
    attrs.clear();
    std::vector<int64_t> reducel2_1_shape = reducel2_0_shape;
    reducel2_1_shape[split_dim - 1] = 1;
    auto reducel2_type1 = module::getTypeLike(output, reducel2_1_shape);
    auto loc_reduce1 =
        NameLoc::get(rewriter.getStringAttr(name.str() + "_reduce1"));
    rewriter.setInsertionPointAfter(reducel2_op0);
    operands.push_back(reducel2_op0.getOutput());
    for (int i = operands.size(); i < 3; i++) {
      operands.push_back(noneOp);
    }
    attrs.push_back(
        rewriter.getNamedAttr("mode", rewriter.getStringAttr(mode)));
    // op.setAxesAttr(rewriter.getI64ArrayAttr({axes->at(0) - 1}));
    attrs.push_back(rewriter.getNamedAttr(
        "axes", rewriter.getI64ArrayAttr({axes->at(0) - 1})));
    attrs.push_back(rewriter.getNamedAttr(
        "keepdims", rewriter.getBoolAttr(op.getKeepdims())));
    auto reducel2_op1 = rewriter.create<tpu::ReduceOp>(
        loc_reduce1, reducel2_type1, operands, attrs);

    std::vector<int64_t> reshape1_shape = input_shape;
    reshape1_shape[split_dim] = 1;
    auto reshape1_type = module::getTypeLike(output, reshape1_shape);
    auto loc_reshape1 =
        NameLoc::get(rewriter.getStringAttr(name.str() + "_reshape1"));
    rewriter.setInsertionPointAfter(reducel2_op1);
    auto reshape_op1 = rewriter.create<tpu::ReshapeOp>(
        loc_reshape1, reshape1_type, ValueRange{reducel2_op1.getOutput()});
    rewriter.replaceAllUsesWith(op.getOutput(), reshape_op1.getOutput());

    rewriter.eraseOp(op);
    return success();
  }
};

class Reduce2AxesPattern : public OpRewriterPatternEx<tpu::ReduceOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  Reduce2AxesPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::ReduceOp>(context, "Reduce2AxesPattern",
                                           benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::ReduceOp op,
                                    PatternRewriter &rewriter) const override {
    /* ReduceL2(1x4x256x256,axes[2,3],keep_dims=false)->ReduceL2(1x4x256x256)+ReduceL2(1x4x256)
     */
    if (!(module::isBM1688() || module::isSG2380() || module::isCV184X() ||
          module::isSGTPUV8())) {
      return failure();
    }
    auto mode = op.getMode();
    auto input = op.getInput();
    auto output = op.getOutput();
    auto input_shape = module::getShape(input);
    int input_dim = input_shape.size();
    auto axes = module::getI64Array(op.getAxes());
    if (op.getKeepdims() || axes->size() != 2 || input_dim < 3 ||
        axes->at(0) != input_dim - 2 || axes->at(1) != input_dim - 1 ||
        input_shape[axes->at(0)] * input_shape[axes->at(1)] < 65536)
      return failure();

    auto name = module::getName(input);
    std::vector<Value> operands;

    std::vector<int64_t> reducel2_0_shape = input_shape;
    if (!reducel2_0_shape.empty()) {
      reducel2_0_shape.resize(reducel2_0_shape.size() - 1);
    }
    auto reducel2_type0 = module::getTypeLike(output, reducel2_0_shape);
    auto loc_reduce0 =
        NameLoc::get(rewriter.getStringAttr(name.str() + "_reduce0"));
    // rewriter.setInsertionPointAfterValue(input);
    operands.push_back(input);
    auto noneOp = module::getNoneOp(op);
    for (int i = operands.size(); i < 3; i++) {
      operands.push_back(noneOp);
    }
    std::vector<NamedAttribute> attrs;
    attrs.push_back(
        rewriter.getNamedAttr("mode", rewriter.getStringAttr(mode)));
    attrs.push_back(
        rewriter.getNamedAttr("axes", rewriter.getI64ArrayAttr({axes->at(1)})));
    attrs.push_back(rewriter.getNamedAttr(
        "keepdims", rewriter.getBoolAttr(op.getKeepdims())));
    auto reducel2_op0 = rewriter.create<tpu::ReduceOp>(
        loc_reduce0, reducel2_type0, operands, attrs);

    operands.clear();
    attrs.clear();
    std::vector<int64_t> reducel2_1_shape = reducel2_0_shape;
    if (!reducel2_1_shape.empty()) {
      reducel2_1_shape.resize(reducel2_1_shape.size() - 1);
    }
    auto reducel2_type1 = module::getTypeLike(output, reducel2_1_shape);
    auto loc_reduce1 =
        NameLoc::get(rewriter.getStringAttr(name.str() + "_reduce1"));
    // rewriter.setInsertionPointAfterValue(reducel2_op0.getOutput());
    operands.push_back(reducel2_op0.getOutput());
    for (int i = operands.size(); i < 3; i++) {
      operands.push_back(noneOp);
    }
    attrs.push_back(
        rewriter.getNamedAttr("mode", rewriter.getStringAttr(mode)));
    attrs.push_back(
        rewriter.getNamedAttr("axes", rewriter.getI64ArrayAttr({axes->at(0)})));
    attrs.push_back(rewriter.getNamedAttr(
        "keepdims", rewriter.getBoolAttr(op.getKeepdims())));
    auto reducel2_op1 = rewriter.create<tpu::ReduceOp>(
        loc_reduce1, reducel2_type1, operands, attrs);

    rewriter.replaceAllUsesWith(op.getOutput(), reducel2_op1.getOutput());

    rewriter.eraseOp(op);
    return success();
  }
};

/**
 *                 Slice
 *  \                   \
 *    MatMul   ->         MatMul => Add
 *  /                   /
 *                 Slice
 */
class SplitMatmulPattern : public OpRewriterPatternEx<tpu::MatMulOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  SplitMatmulPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::MatMulOp>(context, "SplitMatmulPattern",
                                           benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::MatMulOp op,
                                    PatternRewriter &rewriter) const override {
    /*
     * MatMul(1x1x48x65536,1x1x65536x48) -> Slice =>
     * MatMul(1x1x48x16384,1x1x16384x48) => Add
     */
    /*
     * MatMul(1x48x65536,1x65536x48) -> Slice =>
     * MatMul(1x48x16384,1x16384x48) => Add
     */
    // TODO : judge whether K is splited; what if other shape > 65535
    // if (!module::isBM1688()) {
    //   return failure();
    // }
    auto left = op.getInput();
    auto right = op.getRight();
    auto left_shape = module::getShape(left);
    auto right_shape = module::getShape(right);
    auto output_shape = module::getShape(op.getOutput());
    int left_dim = left_shape.size();
    int right_dim = right_shape.size();
    auto l_trans = op.getLeftTranspose();
    auto r_trans = op.getRightTranspose();

    if ((left_dim != 4 && left_dim != 3) || left_dim != right_dim ||
        left_shape[left_dim - 1] < 16384 || l_trans || !r_trans) {
      return failure();
    }
    int left_K_size = left_shape[left_dim - 1];
    std::vector<int64_t> left_offset(left_dim, 0);
    std::vector<int64_t> left_steps(left_dim, 1);
    std::vector<int64_t> left_ends(left_dim, -1);
    std::vector<int64_t> right_offset(right_dim, 0);
    std::vector<int64_t> right_steps(right_dim, 1);
    std::vector<int64_t> right_ends(right_dim, -1);
    auto left_name = module::getName(left);
    auto right_name = module::getName(right);

    auto name = module::getName(op.getOutput());
    std::vector<Value> operands;

    int secs = 8;
    if (left_shape[left_dim - 1] % 8 != 0)
      return failure();
    std::vector<int64_t> new_left_shapes = left_shape;
    new_left_shapes[left_dim - 1] /= secs;
    std::vector<int64_t> new_right_shapes = right_shape;
    new_right_shapes[right_dim - 1] /= secs;
    std::vector<NamedAttribute> attrs;
    for (int i = 0; i < secs; i++) {
      left_offset[left_dim - 1] = left_K_size * i / secs;
      left_ends[left_dim - 1] = left_K_size * (i + 1) / secs;
      attrs.push_back(rewriter.getNamedAttr(
          "axes", rewriter.getI64ArrayAttr(left_dim - 1)));
      attrs.push_back(rewriter.getNamedAttr(
          "offset", rewriter.getI64ArrayAttr(left_offset)));
      attrs.push_back(
          rewriter.getNamedAttr("steps", rewriter.getI64ArrayAttr(left_steps)));
      attrs.push_back(
          rewriter.getNamedAttr("ends", rewriter.getI64ArrayAttr(left_ends)));

      auto loc = NameLoc::get(rewriter.getStringAttr(
          left_name.str() + "_slice" + std::to_string(i)));
      auto left_type = module::getTypeLike(left, new_left_shapes);
      rewriter.setInsertionPointAfterValue(left);
      auto none = module::getNoneOp(left.getDefiningOp());
      auto left_op = rewriter.create<tpu::SliceOp>(
          loc, left_type, ValueRange{left, none, none, none, none}, attrs);

      attrs.clear();
      right_offset[right_dim - 1] = left_K_size * i / secs;
      right_ends[right_dim - 1] = left_K_size * (i + 1) / secs;
      attrs.push_back(rewriter.getNamedAttr(
          "axes", rewriter.getI64ArrayAttr(right_dim - 1)));
      attrs.push_back(rewriter.getNamedAttr(
          "offset", rewriter.getI64ArrayAttr(right_offset)));
      attrs.push_back(rewriter.getNamedAttr(
          "steps", rewriter.getI64ArrayAttr(right_steps)));
      attrs.push_back(
          rewriter.getNamedAttr("ends", rewriter.getI64ArrayAttr(right_ends)));
      loc = NameLoc::get(rewriter.getStringAttr(right_name.str() + "_slice" +
                                                std::to_string(i)));
      auto right_type = module::getTypeLike(right, new_right_shapes);
      rewriter.setInsertionPointAfterValue(right);
      auto right_op = rewriter.create<tpu::SliceOp>(
          loc, right_type, ValueRange{right, none, none, none, none}, attrs);

      attrs.clear();
      rewriter.setInsertionPointAfter(op);
      auto new_matmul_op = rewriter.clone(*op);
      module::setLocSuffix(new_matmul_op, std::to_string(i));
      new_matmul_op->setOperand(0, left_op->getResult(0));
      new_matmul_op->setOperand(1, right_op->getResult(0));
      module::setShape(new_matmul_op->getResult(0), output_shape);

      operands.push_back(new_matmul_op->getResult(0));
    }
    // Value insertpoint = operands[0];
    // if(operands[1].getDefiningOp()->getLoc() >
    // operands[0].getDefiningOp()->getLoc())
    //   insertpoint = operands[1];
    rewriter.setInsertionPointAfterValue(operands[0]);
    auto loc = NameLoc::get(
        rewriter.getStringAttr(name.str() + "_add" + std::to_string(0)));
    auto add_op = rewriter.create<tpu::AddOp>(
        loc, operands[0].getType(), mlir::ValueRange{operands[0], operands[1]});
    for (int i = 1; i < operands.size() - 1; i++) {
      // if(operands[i+1].getDefiningOp()->getLoc() > add_op->getLoc())
      //   insertpoint = operands[1];
      rewriter.setInsertionPointAfterValue(add_op);
      loc = NameLoc::get(
          rewriter.getStringAttr(name.str() + "_add" + std::to_string(i)));
      add_op = rewriter.create<tpu::AddOp>(
          loc, operands[i].getType(),
          mlir::ValueRange{add_op.getOutput(), operands[i + 1]});
    }

    rewriter.replaceAllUsesWith(op.getOutput(), add_op.getOutput());
    rewriter.eraseOp(op);
    return success();
  }
};

struct GridSamplerFusePattern : public OpRewriterPatternEx<tpu::GridSamplerOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;

  GridSamplerFusePattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::GridSamplerOp>(
            context, "GridSamplerFusePattern", benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::GridSamplerOp op,
                                    PatternRewriter &rewriter) const override {
    auto dims = module::getShape(op.getInput()).size();
    if (dims != 5) {
      return failure();
    }
    auto grid = op.getGrid();
    auto pre_op = grid.getDefiningOp();
    if (!pre_op->hasOneUse()) {
      return failure();
    }
    if (isa<tpu::PermuteOp>(pre_op)) {
      auto permute = cast<tpu::PermuteOp>(pre_op);
      auto order = module::getI64Array(permute.getOrder());
      std::vector<int64_t> ps = {0, 2, 3, 4, 1};
      if (*order != ps) {
        return failure();
      }
      op->setAttr("need_permute", rewriter.getBoolAttr(true));
      op->setOperand(1, permute.getInput());
      rewriter.eraseOp(permute);
    } else if (isa<tpu::MulConstOp>(pre_op)) {
      auto scale = op.getScale().convertToDouble();
      auto mean = op.getMean().convertToDouble();
      if (scale != 1.0 || mean != 0.0) {
        return failure();
      }
      auto mulconst = cast<tpu::MulConstOp>(pre_op);
      auto const_val = mulconst.getConstVal().convertToDouble();
      op->setAttr("scale", rewriter.getF64FloatAttr(const_val));
      op->setOperand(1, mulconst.getInput());
      rewriter.eraseOp(mulconst);
    } else if (isa<tpu::AddConstOp>(pre_op)) {
      auto mean = op.getMean().convertToDouble();
      if (mean != 0.0) {
        return failure();
      }
      auto addconst = cast<tpu::AddConstOp>(pre_op);
      auto const_val = addconst.getConstVal().convertToDouble();
      op->setAttr("mean", rewriter.getF64FloatAttr(const_val));
      op->setOperand(1, addconst.getInput());
      rewriter.eraseOp(addconst);
    } else {
      return failure();
    }
    return success();
  }
};

// Some special gridsampler with a large batch size and H = 1
//
// input_data -> permute            ->
//         mulconst                    gridsample -> permute
// grid -> addconst (Normalization) ->
//         concat
struct CanCutGridSamplerFusePattern
    : public OpRewriterPatternEx<tpu::GridSamplerOp> {

  CanCutGridSamplerFusePattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::GridSamplerOp>(
            context, "CanCutGridSamplerFusePattern", benifit) {}

  bool isSupportedSplitGridSampler(tpu::GridSamplerOp op,
                                   tpu::PermuteOp before_permute,
                                   tpu::PermuteOp next_permute) const {
    if (!module::isBM1684XFamily() || op.getMode() != 0 ||
        op.getPaddingMode() != 0 || !op.getAlignCorners() ||
        op.getNeedPermute()) {
      return false;
    }
    auto before_order = module::getI64Array(before_permute.getOrder());
    auto next_order = module::getI64Array(next_permute.getOrder());
    if (!before_order || !next_order || before_order->size() != 4 ||
        next_order->size() != 4) {
      return false;
    }
    if (*before_order != std::vector<int64_t>{3, 1, 0, 2} ||
        *next_order != std::vector<int64_t>{2, 1, 3, 0}) {
      return false;
    }
    auto input_shape = module::getShape(before_permute.getInput());
    auto grid_shape = module::getShape(op.getGrid());
    auto output_shape = module::getShape(next_permute.getOutput());
    if (input_shape.size() != 4 || grid_shape.size() != 4 ||
        output_shape.size() != 4) {
      return false;
    }
    return input_shape[0] == 1 && grid_shape[0] == input_shape[3] &&
           grid_shape[1] == 1 && grid_shape[2] == output_shape[2] &&
           grid_shape[3] == 2 && output_shape[0] == 1 &&
           output_shape[1] == input_shape[1] &&
           output_shape[3] == input_shape[3];
  }

  bool isSupportedDirectGridSampler(tpu::GridSamplerOp op,
                                    tpu::PermuteOp next_permute) const {
    if (!module::isBM1684XFamily() || op.getMode() != 0 ||
        op.getPaddingMode() != 0 || !op.getAlignCorners() ||
        op.getNeedPermute()) {
      return false;
    }
    auto next_order = module::getI64Array(next_permute.getOrder());
    if (!next_order || next_order->size() != 4 ||
        *next_order != std::vector<int64_t>{2, 1, 3, 0}) {
      return false;
    }
    auto input_shape = module::getShape(op.getInput());
    auto grid_shape = module::getShape(op.getGrid());
    auto output_shape = module::getShape(next_permute.getOutput());
    if (input_shape.size() != 4 || grid_shape.size() != 4 ||
        output_shape.size() != 4) {
      return false;
    }
    return input_shape[0] == grid_shape[0] && input_shape[2] == 1 &&
           grid_shape[1] == 1 && grid_shape[3] == 2 && output_shape[0] == 1 &&
           output_shape[1] == input_shape[1] &&
           output_shape[2] == grid_shape[2] &&
           output_shape[3] == input_shape[0];
  }

  bool isZeroWeight(Value value) const {
    auto weight = value.getDefiningOp<top::WeightOp>();
    if (!weight) {
      return false;
    }
    auto stype = module::getStorageType(value);
    if (stype.isF32()) {
      auto data = weight.read<float>();
      return llvm::all_of(*data, [](float v) { return v == 0.0f; });
    }
    if (stype.isF16() || stype.isBF16()) {
      auto data = weight.read<uint16_t>();
      return llvm::all_of(*data, [](uint16_t v) { return v == 0; });
    }
    return false;
  }

  bool isScatterUpdateFirstGridDim(tpu::ScatterNDOp scatter) const {
    if (scatter.getReduction() != 0) {
      return false;
    }
    auto data_shape = module::getShape(scatter.getInputData());
    auto update_shape = module::getShape(scatter.getUpdates());
    auto indices_shape = module::getShape(scatter.getIndices());
    if (data_shape.size() != 4 || update_shape.size() != 4 ||
        indices_shape.size() != 5 || data_shape[1] != 1 || data_shape[3] != 2 ||
        update_shape[0] != data_shape[0] || update_shape[1] != 1 ||
        update_shape[2] != data_shape[2] || update_shape[3] != 1 ||
        indices_shape[0] != data_shape[0] || indices_shape[1] != 1 ||
        indices_shape[2] != data_shape[2] || indices_shape[3] != 1 ||
        indices_shape[4] != 4) {
      return false;
    }
    auto indices = scatter.getIndices().getDefiningOp<top::WeightOp>();
    if (!indices ||
        !module::getStorageType(scatter.getIndices()).isInteger(32)) {
      return false;
    }
    auto data = indices.read<int32_t>();
    auto *ptr = data->data();
    for (int64_t n = 0; n < indices_shape[0]; ++n) {
      for (int64_t h = 0; h < indices_shape[2]; ++h) {
        auto offset = (n * indices_shape[2] + h) * 4;
        if (ptr[offset + 0] != n || ptr[offset + 1] != 0 ||
            ptr[offset + 2] != h || ptr[offset + 3] != 0) {
          return false;
        }
      }
    }
    return true;
  }

  Value getRawGridBeforeNormalize(Value value, int64_t sample_width) const {
    if (sample_width <= 1) {
      return nullptr;
    }
    if (auto reshape = value.getDefiningOp<tpu::ReshapeOp>()) {
      value = reshape.getInput();
    }
    auto add_const = value.getDefiningOp<tpu::AddConstOp>();
    if (!add_const || add_const.getConstVal().convertToDouble() != -1.0) {
      return nullptr;
    }
    auto mul_const = add_const.getInput().getDefiningOp<tpu::MulConstOp>();
    if (!mul_const) {
      return nullptr;
    }
    auto scale = mul_const.getConstVal().convertToDouble();
    auto expect_scale = 2.0 / static_cast<double>(sample_width - 1);
    if (!std::isfinite(scale) ||
        std::abs(scale - expect_scale) > std::abs(expect_scale) * 1e-6) {
      return nullptr;
    }
    auto raw = mul_const.getInput();
    if (auto squeeze = raw.getDefiningOp<tpu::SqueezeOp>()) {
      raw = squeeze.getInput();
    }
    return raw;
  }

  Value getRawGridFromConcat(tpu::ConcatOp concat, int64_t sample_width) const {
    if (concat.getInputs().size() != 2 || concat.getAxis() != 3) {
      return nullptr;
    }
    auto concat_shape = module::getShape(concat.getOutput());
    if (concat_shape.size() != 4 || concat_shape[1] != 1 ||
        concat_shape[3] != 2 || !isZeroWeight(concat.getInputs()[1])) {
      return nullptr;
    }
    return getRawGridBeforeNormalize(concat.getInputs()[0], sample_width);
  }

  Value getRawGridFromScatter(tpu::ScatterNDOp scatter,
                              int64_t sample_width) const {
    if (!isScatterUpdateFirstGridDim(scatter)) {
      return nullptr;
    }
    auto input_concat = scatter.getInputData().getDefiningOp<tpu::ConcatOp>();
    if (!input_concat || input_concat.getInputs().size() != 2 ||
        input_concat.getAxis() != 3 ||
        !isZeroWeight(input_concat.getInputs()[1])) {
      return nullptr;
    }
    return getRawGridBeforeNormalize(scatter.getUpdates(), sample_width);
  }

  Value createPermutedRawGrid(tpu::GridSamplerOp op, Value raw_grid,
                              PatternRewriter &rewriter) const {
    auto raw_shape_ref = module::getShape(raw_grid);
    std::vector<int64_t> raw_shape(raw_shape_ref.begin(), raw_shape_ref.end());
    auto needs_reshape = raw_shape.size() == 3;
    if (raw_shape.size() == 3) {
      raw_shape.push_back(1);
    } else if (raw_shape.size() != 4) {
      return nullptr;
    }
    auto output_shape = module::getShape(op.getOutput());
    if (raw_shape.size() != 4 || output_shape.size() != 4 ||
        raw_shape[0] != output_shape[0] || raw_shape[1] != 1 ||
        raw_shape[2] != output_shape[3] || raw_shape[3] != 1) {
      return nullptr;
    }
    Value raw4 = raw_grid;
    if (needs_reshape) {
      auto raw4_type = module::getTypeLike(raw_grid, raw_shape);
      raw4 = rewriter.create<tpu::ReshapeOp>(
          NameLoc::get(rewriter.getStringAttr(
              module::getName(op.getOperation(), 0).str() + "_raw_grid_4d")),
          raw4_type, ValueRange{raw_grid});
    }
    std::vector<int64_t> order = {1, 3, 2, 0};
    std::vector<int64_t> new_shape = {1, 1, raw_shape[2], raw_shape[0]};
    auto new_type = module::getTypeLike(raw4, new_shape);
    std::vector<NamedAttribute> attrs;
    attrs.push_back(
        rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(order)));
    return rewriter
        .create<tpu::PermuteOp>(
            NameLoc::get(rewriter.getStringAttr(
                module::getName(op.getOperation(), 0).str() +
                "_raw_grid_permute")),
            new_type, ValueRange{raw4, module::getNoneOp(op)}, attrs)
        .getOutput();
  }

  Value createPermutedSamplerInput(tpu::GridSamplerOp op,
                                   PatternRewriter &rewriter) const {
    auto input_shape = module::getShape(op.getInput());
    if (input_shape.size() != 4 || input_shape[2] != 1) {
      return nullptr;
    }
    std::vector<int64_t> order = {2, 1, 3, 0};
    std::vector<int64_t> new_shape = {1, input_shape[1], input_shape[3],
                                      input_shape[0]};
    auto new_type = module::getTypeLike(op.getInput(), new_shape);
    std::vector<NamedAttribute> attrs;
    attrs.push_back(
        rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(order)));
    return rewriter
        .create<tpu::PermuteOp>(
            NameLoc::get(rewriter.getStringAttr(
                module::getName(op.getOperation(), 0).str() +
                "_input_permute")),
            new_type, ValueRange{op.getInput(), module::getNoneOp(op)}, attrs)
        .getOutput();
  }

  void eraseIfUnused(Operation *op, PatternRewriter &rewriter) const {
    if (!op || !op->use_empty() || isa<top::NoneOp>(op)) {
      return;
    }
    SmallVector<Operation *> operands;
    for (auto operand : op->getOperands()) {
      if (auto def = operand.getDefiningOp()) {
        operands.push_back(def);
      }
    }
    rewriter.eraseOp(op);
    for (auto def : operands) {
      eraseIfUnused(def, rewriter);
    }
  }

  LogicalResult matchAndRewriteImpl(tpu::GridSamplerOp op,
                                    PatternRewriter &rewriter) const override {
    if (!op.getOutput().hasOneUse()) {
      return failure();
    }
    auto before_op = op.getInput().getDefiningOp();
    auto next_op = *op.getOutput().user_begin();

    if (!isa<tpu::PermuteOp>(before_op) && isa<tpu::PermuteOp>(next_op)) {
      auto next_permute = cast<tpu::PermuteOp>(next_op);
      if (isSupportedDirectGridSampler(op, next_permute)) {
        auto input_shape = module::getShape(op.getInput());
        Value raw_grid = nullptr;
        if (auto scatter = op.getGrid().getDefiningOp<tpu::ScatterNDOp>()) {
          raw_grid = getRawGridFromScatter(scatter, input_shape[3]);
        } else if (auto concat = op.getGrid().getDefiningOp<tpu::ConcatOp>()) {
          raw_grid = getRawGridFromConcat(concat, input_shape[3]);
        }
        if (raw_grid) {
          rewriter.setInsertionPoint(op);
          auto permuted_grid = createPermutedRawGrid(op, raw_grid, rewriter);
          if (!permuted_grid) {
            return failure();
          }
          auto permuted_input = createPermutedSamplerInput(op, rewriter);
          if (!permuted_input) {
            return failure();
          }
          auto old_input = op.getInput();
          auto old_grid = op.getGrid();
          op->setOperand(0, permuted_input);
          op->setOperand(1, permuted_grid);
          op->getResult(0).setType(next_permute.getOutput().getType());
          op->setAttr("need_permute", rewriter.getBoolAttr(true));

          rewriter.replaceOp(next_op, ArrayRef<Value>{op.getResult()});
          eraseIfUnused(old_grid.getDefiningOp(), rewriter);
          eraseIfUnused(old_input.getDefiningOp(), rewriter);
          return success();
        }
      }
    }

    if (!isa<tpu::PermuteOp>(before_op) || !isa<tpu::PermuteOp>(next_op)) {
      auto before_cast = dyn_cast<tpu::CastOp>(before_op);
      auto next_cast = dyn_cast<tpu::CastOp>(next_op);
      if (!before_cast || !next_cast || !next_cast->hasOneUse()) {
        return failure();
      }
      auto before_permute =
          dyn_cast<tpu::PermuteOp>(before_cast.getInput().getDefiningOp());
      auto next_permute =
          dyn_cast<tpu::PermuteOp>(*next_cast.getOutput().user_begin());
      auto grid_cast = dyn_cast<tpu::CastOp>(op.getGrid().getDefiningOp());
      if (!before_permute || !next_permute || !grid_cast) {
        return failure();
      }
      auto concat_tail =
          dyn_cast<tpu::ConcatOp>(grid_cast.getInput().getDefiningOp());
      if (!concat_tail || concat_tail.getInputs().size() != 2) {
        return failure();
      }

      auto getSliceSource = [](Value branch) -> tpu::CastOp {
        auto branch_op = branch.getDefiningOp();
        for (int depth = 0; depth < 8 && branch_op; ++depth) {
          if (auto slice = dyn_cast<tpu::SliceOp>(branch_op)) {
            return dyn_cast<tpu::CastOp>(slice.getInput().getDefiningOp());
          }
          if (auto add_const = dyn_cast<tpu::AddConstOp>(branch_op)) {
            branch_op = add_const.getInput().getDefiningOp();
            continue;
          }
          if (auto mul_shift = dyn_cast<tpu::MulShiftOp>(branch_op)) {
            branch_op = mul_shift.getInput().getDefiningOp();
            continue;
          }
          break;
        }
        return nullptr;
      };

      auto slice_source_a = getSliceSource(concat_tail.getInputs()[0]);
      auto slice_source_b = getSliceSource(concat_tail.getInputs()[1]);
      if (!slice_source_a || slice_source_a != slice_source_b) {
        return failure();
      }
      auto concat_head =
          dyn_cast<tpu::ConcatOp>(slice_source_a.getInput().getDefiningOp());
      if (!concat_head) {
        return failure();
      }
      tpu::PermuteOp permute = nullptr;
      for (auto input : concat_head.getInputs()) {
        auto input_op = input.getDefiningOp();
        if (!input_op) {
          continue;
        }
        if (auto cast_op = dyn_cast<tpu::CastOp>(input_op)) {
          input_op = cast_op.getInput().getDefiningOp();
        }
        if (auto v = dyn_cast<tpu::PermuteOp>(input_op)) {
          permute = v;
          break;
        }
      }
      if (!permute) {
        return failure();
      }

      auto makeCastName = [&](StringRef suffix) {
        return module::getName(op.getOperation(), 0).str() + suffix.str();
      };

      rewriter.setInsertionPoint(op);
      auto input_cast_type = module::getTypeLike(
          op.getInput(), module::getShape(before_permute.getInput()));
      auto new_input_cast = rewriter.create<tpu::CastOp>(
          NameLoc::get(
              rewriter.getStringAttr(makeCastName("_need_permute_input_cast"))),
          input_cast_type, ValueRange{before_permute.getInput()});
      new_input_cast->setAttrs(before_cast->getAttrs());

      auto grid_cast_type = module::getTypeLike(
          op.getGrid(), module::getShape(permute.getInput()));
      auto new_grid_cast = rewriter.create<tpu::CastOp>(
          NameLoc::get(
              rewriter.getStringAttr(makeCastName("_need_permute_grid_cast"))),
          grid_cast_type, ValueRange{permute.getInput()});
      new_grid_cast->setAttrs(grid_cast->getAttrs());

      op->setOperand(0, new_input_cast.getOutput());
      op->setOperand(1, new_grid_cast.getOutput());
      op->getResult(0).setType(module::getTypeLike(
          op.getOutput(), module::getShape(next_permute.getOutput())));
      op->setAttr("need_permute", rewriter.getBoolAttr(true));

      rewriter.setInsertionPointAfter(op);
      auto new_output_cast = rewriter.create<tpu::CastOp>(
          NameLoc::get(rewriter.getStringAttr(
              makeCastName("_need_permute_output_cast"))),
          next_permute.getOutput().getType(), ValueRange{op.getOutput()});
      new_output_cast->setAttrs(next_cast->getAttrs());

      if (before_cast->use_empty()) {
        rewriter.eraseOp(before_cast);
      }
      if (before_permute->use_empty()) {
        rewriter.eraseOp(before_permute);
      }
      rewriter.replaceOp(next_permute,
                         ArrayRef<Value>{new_output_cast.getOutput()});
      if (next_cast->use_empty()) {
        rewriter.eraseOp(next_cast);
      }
      return success();
    }

    auto before_permute = cast<tpu::PermuteOp>(before_op);
    auto next_permute = cast<tpu::PermuteOp>(next_op);
    if (isSupportedSplitGridSampler(op, before_permute, next_permute)) {
      auto input_shape = module::getShape(before_permute.getInput());
      Value raw_grid = nullptr;
      if (auto scatter = op.getGrid().getDefiningOp<tpu::ScatterNDOp>()) {
        raw_grid = getRawGridFromScatter(scatter, input_shape[2]);
      } else if (auto concat = op.getGrid().getDefiningOp<tpu::ConcatOp>()) {
        raw_grid = getRawGridFromConcat(concat, input_shape[2]);
      }
      if (raw_grid) {
        rewriter.setInsertionPoint(op);
        auto permuted_grid = createPermutedRawGrid(op, raw_grid, rewriter);
        if (!permuted_grid) {
          return failure();
        }
        auto old_grid = op.getGrid();
        op->setOperand(0, before_permute.getInput());
        op->setOperand(1, permuted_grid);
        op->getResult(0).setType(next_permute.getOutput().getType());
        op->setAttr("need_permute", rewriter.getBoolAttr(true));

        bool hasOtherUsers = false;
        for (auto *user : before_op->getResult(0).getUsers()) {
          if (user != op.getOperation() && user != next_op) {
            hasOtherUsers = true;
            break;
          }
        }
        if (!hasOtherUsers) {
          rewriter.replaceOp(before_op, before_op->getOperand(0));
        }
        rewriter.replaceOp(next_op, ArrayRef<Value>{op.getResult()});
        eraseIfUnused(old_grid.getDefiningOp(), rewriter);
        return success();
      }
    }

    auto grid = op.getGrid();
    auto concat_tail = dyn_cast<tpu::ConcatOp>(grid.getDefiningOp());
    if (!concat_tail || concat_tail.getInputs().size() != 2) {
      return failure();
    }
    tpu::SliceOp split = nullptr;
    for (auto input : concat_tail.getInputs()) {
      if (auto v = dyn_cast<tpu::SliceOp>(input.getDefiningOp())) {
        split = v;
      }
    }
    if (!split) {
      return failure();
    }
    auto concat_head = split.getInput().getDefiningOp<tpu::ConcatOp>();
    if (!concat_head) {
      return failure();
    }
    tpu::PermuteOp permute = nullptr;
    for (auto input : concat_head.getInputs()) {
      if (auto v = dyn_cast<tpu::PermuteOp>(input.getDefiningOp())) {
        permute = v;
      }
    }
    if (!permute) {
      return failure();
    }

    if (!next_op->getResult(0).use_empty()) {
      auto next_next_op = *next_op->getResult(0).user_begin();
      next_next_op->setOperand(0, op.getOutput());
    }
    op->setOperand(0, before_op->getOperand(0));
    op->setOperand(1, permute.getInput());
    op->getResult(0).setType(next_op->getResult(0).getType());
    op->setAttr("need_permute", rewriter.getBoolAttr(true));
    bool hasOtherUsers = false;
    for (auto *user : before_op->getResult(0).getUsers()) {
      if (user != op.getOperation() && user != next_op) {
        hasOtherUsers = true;
        break;
      }
    }
    if (!hasOtherUsers) {
      rewriter.replaceOp(before_op, before_op->getOperand(0));
    }
    rewriter.replaceOp(next_op, ArrayRef<Value>{op.getResult()});
    return success();
  }
};

// MatMul  +  RequantIntAxis ->  MatMul
class MatMulRequantIntFusion : public OpRewriterPatternEx<tpu::MatMulOp> {
public:
  MatMulRequantIntFusion(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::MatMulOp>(context, "MatMulRequantIntFusion",
                                           benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::MatMulOp op,
                                    PatternRewriter &rewriter) const override {
    bool m_fuse_rq = op.getFuseRq();
    if (m_fuse_rq) // If matmul supports per-channel quantization in the
                   // lowering stage, don't fuse rq!
      return failure();

    if (!(module::isBM1684X() || module::isBM1688() || module::isCV84X6()) ||
        !op->hasOneUse()) {
      return failure();
    }

    auto nextOp = *op.getOutput().user_begin();
    if (!isa<tpu::RequantIntAxisOp>(nextOp))
      return failure();

    auto requantIntAxisOp = dyn_cast<tpu::RequantIntAxisOp>(nextOp);
    bool fuse_rq_axis = requantIntAxisOp.getFuseRqAxis();
    if (!fuse_rq_axis ||
        requantIntAxisOp.getQuantMode() != tpu::RequantMode::MultiplierShift)
      return failure();
    auto shape = module::getShape(requantIntAxisOp.getOutput());
    auto quantValueOp =
        requantIntAxisOp.getQuant().getDefiningOp<top::WeightOp>();
    auto quantDataPtr = quantValueOp.read<int32_t>();
    auto &quantData = *quantDataPtr;

    int channels = shape[shape.size() - 1];
    std::vector<int64_t> new_multi0(channels);
    std::vector<int64_t> new_rshift0(channels);

    for (int i = 0; i < channels; ++i) {
      int32_t raw_shift_in_quant;
      if (module::isBM1684X()) {
        new_multi0[i] = quantData[i * 3]; // multi
        raw_shift_in_quant = quantData[i * 3 + 1];
      } else if (module::isBM1688() || module::isCV84X6()) {
        new_multi0[i] = quantData[i * 2]; // multi
        raw_shift_in_quant = static_cast<int32_t>(
            static_cast<int16_t>(quantData[i * 2 + 1] & 0xffff));
      }
      new_rshift0[i] = std::abs(raw_shift_in_quant);
      // Fused MatMul passes a single shift to the backend. Keep per-channel
      // shifts on the standalone RequantIntAxis path when they differ.
      if (i > 0 && new_rshift0[i] != new_rshift0[0])
        return failure();
    }

    rewriter.setInsertionPoint(op);
    std::vector<int32_t> reshaped_multi0(channels);
    std::copy(new_multi0.begin(), new_multi0.end(), reshaped_multi0.begin());
    std::vector<int64_t> multi_shape = {1, channels};
    multi_shape.insert(multi_shape.begin(), shape.size() - multi_shape.size(),
                       1);
    auto multi_type = mlir::RankedTensorType::get(
        multi_shape, rewriter.getIntegerType(32, true));
    auto weight_op =
        top::WeightOp::create(op, "i32", reshaped_multi0, multi_type);

    std::vector<mlir::Value> operands(op.getOperands().begin(),
                                      op.getOperands().end());
    operands[operands.size() - 2] = weight_op;

    auto newMatmulOp = rewriter.create<tpu::MatMulOp>(
        requantIntAxisOp->getLoc(), requantIntAxisOp.getOutput().getType(),
        operands, op->getAttrs());

    // Keep N-entry attributes for the existing CPU MatMul reference. The
    // backend still reads the per-channel multipliers from the weight operand
    // and uses the first (shared) shift.
    newMatmulOp.setMultipliersAttr(rewriter.getI64ArrayAttr(new_multi0));
    newMatmulOp.setRshiftsAttr(rewriter.getI64ArrayAttr(new_rshift0));
    newMatmulOp.setFuseRqAttr(rewriter.getBoolAttr(true));
    auto round_mode = requantIntAxisOp.getRoundModeAttr().getValue();
    newMatmulOp.setRoundMode(round_mode);
    rewriter.replaceOp(requantIntAxisOp, newMatmulOp.getResult());
    rewriter.eraseOp(op);
    return success();
  }
};

// Expose the feature axis of a quantized gated activation chain to layer-group
// H slicing without changing element order or activation/cast arithmetic.
// Derive all extents from the operands; no model-specific feature/token sizes
// or tile counts are required:
//
//   [S,F], [B,S,F] or [B,1,S,F] -> [B,S,F,1] -> chain -> original layout
//
// The singleton axis in the four-dimensional form is intentional: only batch
// and token counts may vary at runtime, while F is fixed by the projections.
// More general/broadcast layouts keep their original graph. Reshapes remain
// address-only boundaries; the existing layer-group allocator chooses tiles.
class ReshapeQuantizedFfnActivationForLocalPattern
    : public OpRewriterPatternEx4<tpu::ActiveOp> {
public:
  ReshapeQuantizedFfnActivationForLocalPattern(
      mlir::MLIRContext *context, int benefit,
      const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::ActiveOp>(
            context, "ReshapeQuantizedFfnActivationForLocalPattern", rules,
            benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::ActiveOp tanh_op,
                                    PatternRewriter &rewriter) const override {
    if (getPatternRules().empty() ||
        (!module::isBM1684X() && !module::isBM1688() && !module::isCV84X6()) ||
        tanh_op.getMode() != tpu::ActiveMode::TANH || !tanh_op->hasOneUse())
      return failure();

    auto output_cast = dyn_cast<tpu::CastOp>(*tanh_op.getOutput().user_begin());
    if (!output_cast)
      return failure();

    // Preserve either supported placement of the FP32 cast; do not move it
    // across SiLU, since that would change rounding:
    //   i8 -> f16 -> f32 -> SiLU(f32) -> Tanh(f32)
    //   i8 -> f16 -> SiLU(f16) -> f32 -> Tanh(f32)
    tpu::ActiveOp silu_op = nullptr;
    tpu::CastOp f32_cast = nullptr;
    bool silu_is_f32 = false;
    if (auto direct_silu = tanh_op.getInput().getDefiningOp<tpu::ActiveOp>()) {
      silu_op = direct_silu;
      f32_cast = silu_op.getInput().getDefiningOp<tpu::CastOp>();
      silu_is_f32 = true;
    } else if (auto cast_before_tanh =
                   tanh_op.getInput().getDefiningOp<tpu::CastOp>()) {
      f32_cast = cast_before_tanh;
      silu_op = f32_cast.getInput().getDefiningOp<tpu::ActiveOp>();
    }
    if (!silu_op || silu_op.getMode() != tpu::ActiveMode::SILU ||
        !silu_op->hasOneUse() || !f32_cast || !f32_cast->hasOneUse())
      return failure();

    auto f16_cast = (silu_is_f32 ? f32_cast.getInput() : silu_op.getInput())
                        .getDefiningOp<tpu::CastOp>();
    if (!f16_cast || !f16_cast->hasOneUse())
      return failure();

    auto quantized_input = f16_cast.getInput();
    auto input_type = quantized_input.getType().dyn_cast<RankedTensorType>();
    auto activation_matmul = quantized_input.getDefiningOp<tpu::MatMulOp>();
    if (!input_type || input_type.getRank() < 2 || input_type.getRank() > 4 ||
        !input_type.getElementType().isa<quant::UniformQuantizedType>() ||
        !module::getStorageType(quantized_input).isSignedInteger(8) ||
        !activation_matmul || !module::isWeight(activation_matmul.getRight()) ||
        activation_matmul.getHdimIsBatch() ||
        activation_matmul.getOutputTranspose())
      return failure();

    auto shape = module::getShape(quantized_input);
    if (llvm::any_of(shape, [](int64_t dim) { return dim <= 0; }) ||
        (shape.size() == 4 && shape[1] != 1) || shape.back() <= 1 ||
        module::getShape(f16_cast.getOutput()) != shape ||
        module::getShape(f32_cast.getOutput()) != shape ||
        module::getShape(silu_op.getOutput()) != shape ||
        module::getShape(tanh_op.getOutput()) != shape ||
        module::getShape(output_cast.getOutput()) != shape ||
        !f16_cast.getWithScale() || !f32_cast.getWithScale() ||
        !output_cast.getWithScale() ||
        !module::getStorageType(f16_cast.getOutput()).isF16() ||
        !module::getStorageType(f32_cast.getOutput()).isF32() ||
        (silu_is_f32 ? !module::getStorageType(silu_op.getOutput()).isF32()
                     : !module::getStorageType(silu_op.getOutput()).isF16()) ||
        !module::getStorageType(tanh_op.getOutput()).isF32() ||
        !module::getStorageType(output_cast.getOutput()).isF16() ||
        !output_cast.getOutput().hasOneUse())
      return failure();

    auto mul_op = dyn_cast<tpu::MulOp>(*output_cast.getOutput().user_begin());
    if (!mul_op || mul_op.getInputs().size() != 2 ||
        module::getShape(mul_op.getOutput()) != shape ||
        !module::getStorageType(mul_op.getOutput()).isF16())
      return failure();
    Value other_input = mul_op.getInputs()[0] == output_cast.getOutput()
                            ? mul_op.getInputs()[1]
                            : mul_op.getInputs()[0];
    auto gate_f16_cast = other_input.getDefiningOp<tpu::CastOp>();
    if (module::getShape(other_input) != shape || !other_input.hasOneUse() ||
        !gate_f16_cast || !gate_f16_cast.getWithScale() ||
        !module::getStorageType(other_input).isF16())
      return failure();
    auto gate_quantized_input = gate_f16_cast.getInput();
    auto gate_input_type =
        gate_quantized_input.getType().dyn_cast<RankedTensorType>();
    auto gate_matmul = gate_quantized_input.getDefiningOp<tpu::MatMulOp>();
    if (module::getShape(gate_quantized_input) != shape || !gate_input_type ||
        !module::getStorageType(gate_quantized_input).isSignedInteger(8) ||
        !gate_input_type.getElementType().isa<quant::UniformQuantizedType>() ||
        !gate_matmul || !module::isWeight(gate_matmul.getRight()) ||
        gate_matmul.getHdimIsBatch() || gate_matmul.getOutputTranspose() ||
        gate_matmul->getBlock() != f16_cast->getBlock() ||
        !gate_matmul->isBeforeInBlock(f16_cast))
      return failure();

    const int64_t batch = shape.size() == 2 ? 1 : shape[0];
    const int64_t tokens = shape[shape.size() - 2];
    const int64_t features = shape.back();
    const std::vector<int64_t> local_shape = {batch, tokens, features, 1};
    // Explicit inference/copy markers avoid guessing axes by equal extents
    // (e.g. B == S) and preserve shorter runtime token/batch dimensions.
    const std::vector<int64_t> input_reshape_shape = {shape.size() == 2 ? 1 : 0,
                                                      -1, features, 1};
    std::vector<int64_t> output_reshape_shape(shape.begin(), shape.end());
    if (shape.size() != 2)
      output_reshape_shape[0] = 0;
    output_reshape_shape[shape.size() - 2] = -1;
    auto none = module::getNoneOp(tanh_op);
    auto make_reshape = [&](Value input, llvm::ArrayRef<int64_t> out_shape,
                            llvm::ArrayRef<int64_t> reshape_shape,
                            llvm::StringRef suffix) {
      auto loc = module::getLocLike(input, suffix);
      return rewriter.create<tpu::ReshapeOp>(
          loc, module::getTypeLike(input, out_shape), ValueRange{input, none},
          ArrayRef<NamedAttribute>{rewriter.getNamedAttr(
              "shape", rewriter.getI64ArrayAttr(reshape_shape))});
    };

    // Keep reshape operations outside the candidate local group. In
    // particular, placing the gate reshape immediately before Mul splits the
    // otherwise local-capable Cast/Active/Mul chain because this reshape
    // changes N/C and therefore fails ReshapeOp::LocalGenSupport(). Move the
    // independent gate Cast before the activation-input reshape instead; its
    // result is then simply another group input loaded from global memory.
    rewriter.setInsertionPoint(f16_cast);
    auto gate_input =
        make_reshape(gate_quantized_input, local_shape, input_reshape_shape,
                     "_ffn_local_gate_input");
    gate_f16_cast->setOperand(0, gate_input.getOutput());
    gate_f16_cast.getOutput().setType(
        module::getTypeLike(gate_f16_cast.getOutput(), local_shape));
    gate_f16_cast->moveBefore(f16_cast);

    auto activation_input =
        make_reshape(quantized_input, local_shape, input_reshape_shape,
                     "_ffn_local_activation_input");
    f16_cast->setOperand(0, activation_input.getOutput());
    f16_cast.getOutput().setType(
        module::getTypeLike(f16_cast.getOutput(), local_shape));
    f32_cast.getOutput().setType(
        module::getTypeLike(f32_cast.getOutput(), local_shape));
    silu_op.getOutput().setType(
        module::getTypeLike(silu_op.getOutput(), local_shape));
    tanh_op.getOutput().setType(
        module::getTypeLike(tanh_op.getOutput(), local_shape));
    output_cast.getOutput().setType(
        module::getTypeLike(output_cast.getOutput(), local_shape));

    mul_op.getOutput().setType(
        module::getTypeLike(mul_op.getOutput(), local_shape));

    rewriter.setInsertionPointAfter(mul_op);
    auto output = make_reshape(mul_op.getOutput(), shape, output_reshape_shape,
                               "_ffn_local_output");
    // Keep the graph's public output name on the restored-layout value. The
    // internal Mul owns the diagnostic suffix instead of changing the model IO.
    auto original_output_loc = mul_op.getLoc();
    mul_op->setLoc(output.getLoc());
    output->setLoc(original_output_loc);
    mul_op.getOutput().replaceAllUsesExcept(output.getOutput(), {output});
    return success();
  }
};

class SplitQuantizedMLP2Pattern : public OpRewriterPatternEx4<tpu::MatMulOp> {
public:
  SplitQuantizedMLP2Pattern(mlir::MLIRContext *context, int benefit,
                            const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::MatMulOp>(
            context, "SplitQuantizedMLP2Pattern", rules, benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::MatMulOp matMulOp,
                                    PatternRewriter &rewriter) const override {
    if (!module::isBM1684X() && !module::isBM1688()) {
      return failure();
    }
    bool f_fuse_rq = matMulOp.getFuseRq();
    if (!f_fuse_rq)
      return failure();
    if (!isa<top::WeightOp>(matMulOp.getRight().getDefiningOp())) {
      return failure();
    }
    auto lut_op = dyn_cast<tpu::LutOp>(matMulOp.getOperand(0).getDefiningOp());
    if (!lut_op) {
      return failure();
    }
    auto prevMatMulOp =
        dyn_cast<tpu::MatMulOp>(lut_op->getOperand(0).getDefiningOp());
    if (!prevMatMulOp) {
      return failure();
    }
    if (!isa<top::WeightOp>(prevMatMulOp.getRight().getDefiningOp())) {
      return failure();
    }
    bool l_fuse_rq = prevMatMulOp.getFuseRq();
    if (!l_fuse_rq)
      return failure();
    int split_num = 1;
    auto use_config = false;
    if (!getPatternRules().empty()) {
      // get shape of inputb, w0 and w1
      auto shape_input = module::getShape(prevMatMulOp.getInput());
      auto shape_w0 = module::getShape(prevMatMulOp.getRight());
      auto shape_w1 = module::getShape(matMulOp.getRight());
      auto pattern_rules = getPatternRules();
      // check shape dim
      for (auto rule : pattern_rules) {
        auto params = rule.params;
        auto config_shape_input = getParamVector<int>(params, "shape_input");
        auto config_shape_w0 = getParamVector<int>(params, "shape_w0");
        auto config_shape_w1 = getParamVector<int>(params, "shape_w1");
        // check shape dims
        if (shape_input.size() != config_shape_input.size() ||
            shape_w0.size() != config_shape_w0.size() ||
            shape_w1.size() != config_shape_w1.size()) {
          continue;
        }
        // check shape values
        bool match = true;
        for (size_t i = 0; i < shape_input.size(); ++i) {
          if (shape_input[i] != config_shape_input[i]) {
            match = false;
            break;
          }
        }
        for (size_t i = 0; i < shape_w0.size(); ++i) {
          if (shape_w0[i] != config_shape_w0[i]) {
            match = false;
            break;
          }
        }
        for (size_t i = 0; i < shape_w1.size(); ++i) {
          if (shape_w1[i] != config_shape_w1[i]) {
            match = false;
            break;
          }
        }
        if (!match) {
          continue;
        } else {
          use_config = true;
          split_num = getParam(params, "split_num", 1);
          // llvm::outs() << "SplitQuantizedMLP2Pattern : rewriter config
          // matching succeed!\n"; dumpRewriterRule(rule, llvm::outs());
          configMatchSuccess(matMulOp, rule);
          break;
        }
      }
    }
    if (!use_config) {
      auto in_size = module::getNumElements(prevMatMulOp.getInput());
      auto out_size =
          module::getNumElements(matMulOp.getOutput()) *
          4; // stored as INT32 before sumed together and requantized.
      auto w_shape = module::getShape(matMulOp.getRight());
      auto dim = w_shape.size();
      auto w_size = module::getNumElements(matMulOp.getRight());
      auto ceilDiv = [](int64_t a, int64_t b) -> int64_t {
        return (a + b - 1) / b;
      };
      // at tpu.Add(BinaryShift) timestep, min_Lmem = 3 x outsize + insize.
      if (BM168x::LMEM_BANKS <
          ceilDiv(3 * out_size / BM168x::NPU_NUM, BM168x::LMEM_BANK_BYTES) +
              ceilDiv(in_size / BM168x::NPU_NUM, BM168x::LMEM_BANK_BYTES)) {
        return failure();
      }
      // get split number
      // at tpu.matmul timestep, min_Lmem = 2 x outsize + insize + bias,lut size
      // + 2 * weightsize
      auto max_weight_banks =
          BM168x::LMEM_BANKS -
          ceilDiv(in_size / BM168x::NPU_NUM, BM168x::LMEM_BANK_BYTES) -
          ceilDiv(2 * out_size / BM168x::NPU_NUM, BM168x::LMEM_BANK_BYTES) - 1;
      auto max_weight_size = (int64_t)(max_weight_banks / 2) *
                             BM168x::LMEM_BANK_BYTES * BM168x::NPU_NUM;
      while (w_size > max_weight_size) {
        split_num *= 2;
        w_size /= 2;
        if (module::isBM1688() && split_num >= 16) {
          return failure();
        }
        if (w_shape[dim - 1] / split_num < BM168x::NPU_NUM ||
            w_shape[dim - 1] % split_num != 0) {
          return failure();
        }
      }
    }
    const auto hidden_size = module::getShape(prevMatMulOp.getRight()).back();
    if (hidden_size % split_num != 0) {
      return failure();
    }
    if (split_num == 1) {
      return failure();
    }

    rewriter.setInsertionPointAfter(matMulOp);
    auto nativeVar_0 = tpu_mlir::tpu::createSplitQuantizedMLP2(
        rewriter, prevMatMulOp, prevMatMulOp->getOperand(0), split_num);
    rewriter.replaceOp(matMulOp, nativeVar_0);
    return success();
  }
};

// Fuse unmasked quantized dot-product Attention with scalar QK requantization:
//
//   QK(i8) -> Cast(f32) -> MulConst(scale) -> Cast(f16) -> Softmax
//           -> PV(f16)
// or
//   QK(i8) -> Cast(f16) -> MulConst(scale) -> Softmax -> PV(f16)
// becomes
//   FAttention(Q(i8), K(i8), V, quantized_qk=true)
//
// Read B, Sq, Sk, H and D from rank-four operands (no fixed token/head counts).
// The supported layouts are logical BSHD and the equivalent explicit BHSD
// permutations. Q/K/V must have matching batch/head/feature dimensions; query
// and key lengths may differ. Keep the conservative D <= 128 kernel envelope.
// Quantized QK keeps INT8 saturation and Half-Up rounding. The kernel tiles
// query rows, retains a complete key row for Softmax and avoids a global
// [B,H,Sq,Sk] score tensor. Unsupported precision/layout/side uses are
// rejected.
class FuseQuantizedAttentionToFAttentionPattern
    : public OpRewriterPatternEx4<tpu::MatMulOp> {
public:
  FuseQuantizedAttentionToFAttentionPattern(
      mlir::MLIRContext *context, int benefit,
      const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::MatMulOp>(
            context, "FuseQuantizedAttentionToFAttentionPattern", rules,
            benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::MatMulOp pv_matmul,
                                    PatternRewriter &rewriter) const override {
    if (getPatternRules().empty() ||
        (!module::isBM1684X() && !module::isBM1688() && !module::isCV84X6()))
      return failure();

    const bool cv84x6_explicit_layout =
        module::isCV84X6() && !pv_matmul.getHdimIsBatch();
    tpu::PermuteOp output_permute = nullptr;
    tpu::PermuteOp value_permute = nullptr;

    // BM1684X/BM1688 retain the logical [B,S,H,D] hdim MatMul. CV84X6
    // lowering expands it to explicit [B,H,S,D] Permute + MatMul operations,
    // so accept that equivalent form and remove the final output Permute.
    if (!cv84x6_explicit_layout) {
      if (!pv_matmul.getHdimIsBatch() || pv_matmul.getLeftTranspose() ||
          pv_matmul.getRightTranspose() || pv_matmul.getOutputTranspose() ||
          pv_matmul.getDoRelu())
        return failure();
    } else {
      if (pv_matmul.getHdimIsBatch() || pv_matmul.getLeftTranspose() ||
          pv_matmul.getRightTranspose() || pv_matmul.getOutputTranspose() ||
          pv_matmul.getDoRelu() || !pv_matmul->hasOneUse())
        return failure();
      output_permute = dyn_cast<tpu::PermuteOp>(*pv_matmul->getUsers().begin());
      if (!output_permute || *module::getI64Array(output_permute.getOrder()) !=
                                 std::vector<int64_t>({0, 2, 1, 3}))
        return failure();
      value_permute = pv_matmul.getRight().getDefiningOp<tpu::PermuteOp>();
      if (!value_permute || !value_permute->hasOneUse() ||
          *module::getI64Array(value_permute.getOrder()) !=
              std::vector<int64_t>({0, 2, 1, 3}))
        return failure();
    }
    if (!module::getStorageType(pv_matmul.getInput()).isF16() ||
        !module::getStorageType(pv_matmul.getRight()).isF16() ||
        !module::getStorageType(pv_matmul.getOutput()).isF16() ||
        !module::isNone(pv_matmul.getBias()) || pv_matmul.getFuseRq())
      return failure();

    auto softmax = pv_matmul.getInput().getDefiningOp<tpu::SoftmaxOp>();
    if (!softmax || !softmax->hasOneUse() || softmax.getLog() ||
        softmax.getBeta().convertToDouble() != 1.0)
      return failure();

    // Supported graphs place the FP16 cast on either side of the scale:
    //   QK -> Cast(f32) -> Scale(f32) -> Cast(f16) -> Softmax
    //   QK -> Cast(f16) -> Scale(f16) -> Softmax
    // Both retain the same INT8 QK MatMul and requantization semantics.
    tpu::CastOp score_f16_cast = nullptr;
    tpu::MulConstOp scale_op = nullptr;
    tpu::CastOp score_f32_cast = nullptr;
    tpu::MatMulOp qk_matmul = nullptr;
    bool score_scale_fp16 = false;
    if (auto direct_scale =
            softmax.getInput().getDefiningOp<tpu::MulConstOp>()) {
      scale_op = direct_scale;
      if (!scale_op->hasOneUse() || scale_op.getDoRelu() ||
          !module::getStorageType(scale_op.getOutput()).isF16())
        return failure();
      score_f16_cast = scale_op.getInput().getDefiningOp<tpu::CastOp>();
      if (!score_f16_cast || !score_f16_cast->hasOneUse() ||
          !score_f16_cast.getWithScale() ||
          !module::getStorageType(score_f16_cast.getOutput()).isF16())
        return failure();
      qk_matmul = score_f16_cast.getInput().getDefiningOp<tpu::MatMulOp>();
      score_scale_fp16 = true;
    } else {
      score_f16_cast = softmax.getInput().getDefiningOp<tpu::CastOp>();
      if (!score_f16_cast || !score_f16_cast->hasOneUse() ||
          !score_f16_cast.getWithScale() ||
          !module::getStorageType(score_f16_cast.getOutput()).isF16())
        return failure();
      scale_op = score_f16_cast.getInput().getDefiningOp<tpu::MulConstOp>();
      if (!scale_op || !scale_op->hasOneUse() || scale_op.getDoRelu() ||
          !module::getStorageType(scale_op.getOutput()).isF32())
        return failure();
      score_f32_cast = scale_op.getInput().getDefiningOp<tpu::CastOp>();
      if (!score_f32_cast || !score_f32_cast->hasOneUse() ||
          !score_f32_cast.getWithScale() ||
          !module::getStorageType(score_f32_cast.getOutput()).isF32())
        return failure();
      qk_matmul = score_f32_cast.getInput().getDefiningOp<tpu::MatMulOp>();
    }
    if (!qk_matmul || !qk_matmul->hasOneUse() || qk_matmul.getLeftTranspose() ||
        qk_matmul.getOutputTranspose() || qk_matmul.getDoRelu() ||
        !module::isNone(qk_matmul.getBias()) || qk_matmul.getFuseRq() ||
        qk_matmul.getInputZp() != 0 || qk_matmul.getRightZp() != 0)
      return failure();
    if ((!cv84x6_explicit_layout &&
         (!qk_matmul.getHdimIsBatch() || !qk_matmul.getRightTranspose())) ||
        (cv84x6_explicit_layout &&
         (qk_matmul.getHdimIsBatch() || qk_matmul.getRightTranspose())))
      return failure();

    auto q_type = qk_matmul.getInput().getType().dyn_cast<RankedTensorType>();
    auto k_type = qk_matmul.getRight().getType().dyn_cast<RankedTensorType>();
    auto v_type = (cv84x6_explicit_layout ? value_permute.getInput()
                                          : pv_matmul.getRight())
                      .getType()
                      .dyn_cast<RankedTensorType>();
    auto score_type =
        softmax.getOutput().getType().dyn_cast<RankedTensorType>();
    auto out_type = (cv84x6_explicit_layout ? output_permute.getOutput()
                                            : pv_matmul.getOutput())
                        .getType()
                        .dyn_cast<RankedTensorType>();
    if (!q_type || !k_type || !v_type || !score_type || !out_type ||
        q_type.getRank() != 4 || k_type.getRank() != 4 ||
        v_type.getRank() != 4 || score_type.getRank() != 4 ||
        out_type.getRank() != 4)
      return failure();

    if (!q_type.getElementType().isa<quant::UniformQuantizedType>() ||
        !k_type.getElementType().isa<quant::UniformQuantizedType>() ||
        !module::getStorageType(qk_matmul.getInput()).isSignedInteger(8) ||
        !module::getStorageType(qk_matmul.getRight()).isSignedInteger(8) ||
        !module::getStorageType(qk_matmul.getOutput()).isSignedInteger(8) ||
        !module::isUniformQuantized(qk_matmul.getOutput()) ||
        q_type.getElementType()
                .cast<quant::UniformQuantizedType>()
                .getZeroPoint() != 0 ||
        k_type.getElementType()
                .cast<quant::UniformQuantizedType>()
                .getZeroPoint() != 0)
      return failure();

    auto score_qtype = qk_matmul.getOutput()
                           .getType()
                           .cast<RankedTensorType>()
                           .getElementType()
                           .cast<quant::UniformQuantizedType>();
    int qk_multiplier = 1;
    int qk_rshift = 0;
    if (qk_matmul.getQuantMode() == tpu::RequantMode::MultiplierShift) {
      // Inspect lengths before accepting scalar requantization; the counted
      // helper would assert on an unsupported per-channel attribute array.
      auto multipliers = module::getI64Array(qk_matmul.getMultipliers());
      auto rshifts = module::getI64Array(qk_matmul.getRshifts());
      if (multipliers->size() != 1 || rshifts->size() != 1)
        return failure();
      qk_multiplier = multipliers->at(0);
      qk_rshift = rshifts->at(0);
    } else if (module::isCV84X6() &&
               qk_matmul.getQuantMode() == tpu::RequantMode::OnlyScale) {
      if (!qk_matmul.getOutScales().has_value())
        return failure();
      auto scales = module::getF64Array(qk_matmul.getOutScales().value());
      if (scales->size() != 1)
        return failure();
      get_scale_and_shift(scales->at(0), qk_multiplier, qk_rshift, 32);
      if (std::abs(
              get_fscale_from_multiplier_and_rshift(qk_multiplier, qk_rshift) -
              scales->at(0)) > 1e-12)
        return failure();
    } else {
      return failure();
    }
    if (qk_matmul.getRoundMode() != tpu::RoundMode::HalfUp ||
        score_qtype.getZeroPoint() != 0)
      return failure();

    std::vector<int64_t> q_shape(module::getShape(qk_matmul.getInput()).begin(),
                                 module::getShape(qk_matmul.getInput()).end());
    std::vector<int64_t> k_shape(module::getShape(qk_matmul.getRight()).begin(),
                                 module::getShape(qk_matmul.getRight()).end());
    std::vector<int64_t> v_shape(
        module::getShape(cv84x6_explicit_layout ? value_permute.getInput()
                                                : pv_matmul.getRight())
            .begin(),
        module::getShape(cv84x6_explicit_layout ? value_permute.getInput()
                                                : pv_matmul.getRight())
            .end());
    const auto score_shape = module::getShape(softmax.getOutput());
    const auto out_shape_ref =
        module::getShape(cv84x6_explicit_layout ? output_permute.getOutput()
                                                : pv_matmul.getOutput());
    std::vector<int64_t> out_shape(out_shape_ref.begin(), out_shape_ref.end());
    if (cv84x6_explicit_layout) {
      if (q_shape[0] != k_shape[0] || q_shape[1] != k_shape[1] ||
          q_shape[3] != k_shape[2])
        return failure();
      q_shape = {q_shape[0], q_shape[2], q_shape[1], q_shape[3]};
      k_shape = {k_shape[0], k_shape[3], k_shape[1], k_shape[2]};
    }
    if (k_shape != v_shape || q_shape != out_shape ||
        q_shape[0] != k_shape[0] || q_shape[2] != k_shape[2] ||
        q_shape[3] != k_shape[3] ||
        llvm::any_of(q_shape, [](int64_t dim) { return dim <= 0; }) ||
        k_shape[1] <= 0 || q_shape[3] > 128)
      return failure();
    if ((!cv84x6_explicit_layout &&
         (score_shape[0] != q_shape[0] || score_shape[1] != q_shape[1] ||
          score_shape[2] != q_shape[2] || score_shape[3] != k_shape[1])) ||
        (cv84x6_explicit_layout &&
         (score_shape[0] != q_shape[0] || score_shape[1] != q_shape[2] ||
          score_shape[2] != q_shape[1] || score_shape[3] != k_shape[1])))
      return failure();

    int64_t softmax_axis = softmax.getAxis();
    if (softmax_axis < 0)
      softmax_axis += score_type.getRank();
    if (softmax_axis != score_type.getRank() - 1)
      return failure();

    const double attention_scale = scale_op.getConstVal().convertToDouble();
    if (!std::isfinite(attention_scale) || attention_scale <= 0.0)
      return failure();

    rewriter.setInsertionPoint(pv_matmul);
    auto none = module::getNoneOp(pv_matmul);
    Value fa_q = qk_matmul.getInput();
    Value fa_k = qk_matmul.getRight();
    Value fa_v = pv_matmul.getRight();
    if (cv84x6_explicit_layout) {
      auto make_bshd_permute = [&](Value input, ArrayRef<int64_t> order,
                                   ArrayRef<int64_t> shape,
                                   StringRef suffix) -> Value {
        auto input_type = input.getType().cast<RankedTensorType>();
        auto output_type = RankedTensorType::get(
            shape, input_type.getElementType(), input_type.getEncoding());
        SmallVector<NamedAttribute> permute_attrs;
        permute_attrs.push_back(
            rewriter.getNamedAttr("order", rewriter.getI64ArrayAttr(order)));
        auto loc = NameLoc::get(rewriter.getStringAttr(
            module::getName(pv_matmul.getOperation()).str() + suffix.str()));
        return rewriter
            .create<tpu::PermuteOp>(loc, output_type, ValueRange{input, none},
                                    permute_attrs)
            .getOutput();
      };
      fa_q = make_bshd_permute(fa_q, {0, 2, 1, 3}, q_shape, "_q_bshd");
      fa_k = make_bshd_permute(fa_k, {0, 3, 1, 2}, k_shape, "_k_bshd");
      fa_v = value_permute.getInput();
    }
    SmallVector<Value> operands{fa_q, fa_k, fa_v, none, none};
    SmallVector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr(
        "scale",
        rewriter.getF64FloatAttr(score_scale_fp16 ? attention_scale
                                                  : score_qtype.getScale() *
                                                        attention_scale)));
    attrs.push_back(
        rewriter.getNamedAttr("batch", rewriter.getI64IntegerAttr(q_shape[0])));
    attrs.push_back(rewriter.getNamedAttr(
        "q_head", rewriter.getI64IntegerAttr(q_shape[2])));
    attrs.push_back(rewriter.getNamedAttr(
        "kv_head", rewriter.getI64IntegerAttr(k_shape[2])));
    attrs.push_back(
        rewriter.getNamedAttr("dim", rewriter.getI64IntegerAttr(q_shape[3])));
    attrs.push_back(
        rewriter.getNamedAttr("mq", rewriter.getI64IntegerAttr(q_shape[1])));
    attrs.push_back(
        rewriter.getNamedAttr("mk", rewriter.getI64IntegerAttr(k_shape[1])));
    attrs.push_back(
        rewriter.getNamedAttr("keep_dims", rewriter.getBoolAttr(true)));
    attrs.push_back(
        rewriter.getNamedAttr("mask_size", rewriter.getSI32IntegerAttr(0)));
    attrs.push_back(
        rewriter.getNamedAttr("quantized_qk", rewriter.getBoolAttr(true)));
    attrs.push_back(rewriter.getNamedAttr(
        "score_scale_fp16", rewriter.getBoolAttr(score_scale_fp16)));
    attrs.push_back(rewriter.getNamedAttr(
        "qk_output_scale", rewriter.getF64FloatAttr(score_qtype.getScale())));
    attrs.push_back(rewriter.getNamedAttr(
        "qk_multiplier", rewriter.getI64IntegerAttr(qk_multiplier)));
    attrs.push_back(rewriter.getNamedAttr(
        "qk_rshift", rewriter.getI64IntegerAttr(qk_rshift)));
    attrs.push_back(rewriter.getNamedAttr(
        "qk_output_zp",
        rewriter.getI64IntegerAttr(score_qtype.getZeroPoint())));

    auto fattention = rewriter.create<tpu::FAttentionOp>(
        pv_matmul.getLoc(), out_type, operands, attrs);
    if (cv84x6_explicit_layout) {
      rewriter.replaceOp(output_permute, fattention.getOutput());
      rewriter.eraseOp(pv_matmul);
      rewriter.eraseOp(value_permute);
    } else {
      rewriter.replaceOp(pv_matmul, fattention.getOutput());
    }

    // All matched score-chain values are required to have one use, so the
    // replaced chain can be removed immediately and cannot retain a Sq x Sk
    // address allocation until a later cleanup pass.
    rewriter.eraseOp(softmax);
    if (score_f32_cast) {
      rewriter.eraseOp(score_f16_cast);
      rewriter.eraseOp(scale_op);
      rewriter.eraseOp(score_f32_cast);
    } else {
      // In the direct FP16 layout Scale consumes Cast, so erase the consumer
      // first to keep MLIR use-def verification valid.
      rewriter.eraseOp(scale_op);
      rewriter.eraseOp(score_f16_cast);
    }
    rewriter.eraseOp(qk_matmul);
    return success();
  }
};

namespace ttp = tpu::tpu_dialect_tiling_primitives;

// Pattern: split full attention chain along an axis into N tiles.
// Chain: MatMul(QxK^T) -> Cast -> MulConst -> Cast -> Softmax -> MatMul(PxV)
// Params from RewriterRule: "axis" (default 2), "num_tiles" (default 1)
class SliceAttentionChainPattern : public OpRewriterPatternEx4<tpu::MatMulOp> {
public:
  SliceAttentionChainPattern(mlir::MLIRContext *context, int benefit,
                             const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::MatMulOp>(
            context, "SliceAttentionChainPattern", rules, benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::MatMulOp pv_matmul,
                                    PatternRewriter &rewriter) const override {
    // match: Softmax must be the direct producer of PV MatMul input
    auto softmax =
        dyn_cast_or_null<tpu::SoftmaxOp>(pv_matmul.getInput().getDefiningOp());
    if (!softmax || !softmax.getOutput().hasOneUse())
      return failure();
    if (softmax.getLog())
      return failure();

    // match: QK MatMul before Softmax (skip Cast/MulConst chain)
    auto qk_matmul = ttp::get_prev_op<tpu::MatMulOp>(
        softmax.getInput(),
        {TypeID::get<tpu::CastOp>(), TypeID::get<tpu::MulConstOp>()});
    if (!qk_matmul || !qk_matmul.getOutput().hasOneUse())
      return failure();

    // QK MatMul output must be quantized (dequantize Cast follows)
    auto qk_out_type =
        qk_matmul.getOutput().getType().dyn_cast<RankedTensorType>();
    if (!qk_out_type ||
        !qk_out_type.getElementType().isa<quant::UniformQuantizedType>())
      return failure();

    // match rules: read axis and num_tiles from config
    int axis = 2;
    int num_tiles = 1;
    for (auto &rule : getPatternRules()) {
      axis = getParam<int>(rule.params, "axis", 2);
      num_tiles = getParam<int>(rule.params, "num_tiles", 1);
      break;
    }
    if (num_tiles <= 1)
      return failure();

    // validate axis and shape
    Value Q = qk_matmul.getInput();
    Value K = qk_matmul.getRight();
    Value V = pv_matmul.getRight();
    auto q_shape = module::getShape(Q);
    int ndims = q_shape.size();
    if (axis < 0)
      axis += ndims;
    if (axis < 0 || axis >= ndims)
      return failure();
    if (q_shape[axis] % num_tiles != 0 || q_shape[axis] == 0)
      return failure();

    int sm_axis = softmax.getAxis();
    if (sm_axis < 0)
      sm_axis += ndims;
    if (sm_axis == axis)
      return failure();

    // rewrite: split Q, K, V along axis
    int tile_len = q_shape[axis] / num_tiles;
    auto q_tiles = ttp::split_value(Q, axis, tile_len, "_q", rewriter);
    auto k_tiles = ttp::split_value(K, axis, tile_len, "_k", rewriter);
    auto v_tiles = ttp::split_value(V, axis, tile_len, "_v", rewriter);
    if (q_tiles.size() != k_tiles.size() || q_tiles.size() != v_tiles.size())
      return failure();

    // rewrite: build each tile's attention chain
    llvm::SmallVector<Value> tile_outputs;
    for (size_t i = 0; i < q_tiles.size(); i++) {
      std::string suffix = "_t" + std::to_string(i);
      Value new_qk = ttp::clone_matmul(qk_matmul, q_tiles[i], k_tiles[i],
                                       nullptr, nullptr, rewriter, suffix);
      Value new_sm = ttp::clone_common_ops_between(qk_matmul, pv_matmul, new_qk,
                                                   rewriter, suffix);
      Value new_pv = ttp::clone_matmul(pv_matmul, new_sm, v_tiles[i], nullptr,
                                       nullptr, rewriter, suffix);
      tile_outputs.push_back(new_pv);
    }

    // rewrite: concat all tile outputs along axis
    Value result = ttp::concat_values(tile_outputs, axis, rewriter);
    result.setType(pv_matmul.getOutput().getType());
    module::setLoc(result, module::getLoc(pv_matmul.getOutput()));
    rewriter.replaceOp(pv_matmul, result);
    return success();
  }
};

class SelfAttnTileHeadPattern : public OpRewriterPatternEx4<tpu::SoftmaxOp> {
public:
  SelfAttnTileHeadPattern(mlir::MLIRContext *context, int benefit,
                          const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::SoftmaxOp>(context, "SelfAttnTileHeadPattern",
                                             rules, benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::SoftmaxOp softmaxOp,
                                    PatternRewriter &rewriter) const override {
    // ----- match pattern -----
    if (module::getShape(softmaxOp.getInput()).size() != 4 ||
        softmaxOp.getAxis() != 3) {
      return failure();
    }
    auto mm_qk = ttp::get_prev_op<tpu::MatMulOp>(softmaxOp.getInput(),
                                                 {TypeID::get<tpu::CastOp>()});
    if (!mm_qk || !mm_qk.getHdimIsBatch()) {
      return failure();
    }
    auto mm_av = ttp::get_succ_op<tpu::MatMulOp>(softmaxOp.getResult(),
                                                 {TypeID::get<tpu::CastOp>()});
    if (!mm_av || !mm_av.getHdimIsBatch()) {
      return failure();
    }
    auto reshape_context = ttp::get_succ_op<tpu::ReshapeOp>(
        mm_av.getOutput(),
        {TypeID::get<tpu::CastOp>(), TypeID::get<tpu::MulShiftOp>()});
    if (!reshape_context ||
        module::getShape(reshape_context.getOutput()).size() != 3) {
      return failure();
    }
    auto mm_context =
        ttp::get_succ_op<tpu::MatMulOp>(reshape_context.getOutput(), {});
    if (!mm_context || !module::isWeight(mm_context.getRight()) ||
        mm_context->use_empty()) {
      return failure();
    }
    auto rshifts = module::getI64Array(mm_context.getRshifts());
    auto multipliers = module::getI64Array(mm_context.getMultipliers());
    auto reshape_q = ttp::get_prev_op<tpu::ReshapeOp>(
        mm_qk.getInput(),
        {TypeID::get<tpu::CastOp>(), TypeID::get<tpu::MulShiftOp>(),
         TypeID::get<tpu::RopeOp>()});
    auto reshape_k = ttp::get_prev_op<tpu::ReshapeOp>(
        mm_qk.getRight(),
        {TypeID::get<tpu::CastOp>(), TypeID::get<tpu::RopeOp>()});
    auto reshape_v = ttp::get_prev_op<tpu::ReshapeOp>(
        mm_av.getRight(), {TypeID::get<tpu::CastOp>()});
    if (!reshape_q || !reshape_k || !reshape_v) {
      return failure();
    }
    auto mm_q = ttp::get_prev_op<tpu::MatMulOp>(reshape_q.getInput(),
                                                {TypeID::get<tpu::CastOp>()});
    auto mm_k = ttp::get_prev_op<tpu::MatMulOp>(reshape_k.getInput(),
                                                {TypeID::get<tpu::CastOp>()});
    auto mm_v = ttp::get_prev_op<tpu::MatMulOp>(reshape_v.getInput(),
                                                {TypeID::get<tpu::CastOp>()});
    if (!mm_q || !mm_k || !mm_v || mm_q.getInput() != mm_k.getInput() ||
        mm_q.getInput() != mm_v.getInput()) {
      return failure();
    }
    Value input = mm_q.getInput();

    /* ----- match rules -----*/
    int heads = module::getShape(reshape_q.getOutput())[2];
    int head_per_tile = -1;
    int head_per_tile_mlp = -1;
    for (auto &rule : getPatternRules()) {
      auto exp_shape = getParamVector<int>(rule.params, "out_feature_shape");
      if (!ttp::is_same_shape(module::getShape(softmaxOp.getOutput()),
                              exp_shape))
        continue;
      head_per_tile = getParam(rule.params, "head_per_tile_attn", 2);
      head_per_tile_mlp = getParam(rule.params, "head_per_tile_mlp", 8);
      break;
    }
    if (head_per_tile < 0 || head_per_tile_mlp < 0)
      return failure();

    /* ----- rewrite -----*/
    assert(heads % head_per_tile == 0);
    assert(head_per_tile_mlp % head_per_tile == 0);

    rewriter.setInsertionPointAfter(mm_context);
    // ===== Loop1, for Attention.
    auto mm_q_weight_shape = module::getShape(mm_q.getRight());
    int tile_len = mm_q_weight_shape[mm_q_weight_shape.size() - 1] /
                   (heads / head_per_tile);
    auto weight_q_tiles =
        ttp::split_value(mm_q.getRight(), -1, tile_len, "", rewriter);
    auto bias_q_tiles =
        ttp::split_value(mm_q.getBias(), -1, tile_len, "", rewriter);
    auto multi_q_tiles =
        ttp::split_value(mm_q.getMulti(), -1, tile_len, "", rewriter);
    auto weight_k_tiles =
        ttp::split_value(mm_k.getRight(), -1, tile_len, "", rewriter);
    auto bias_k_tiles =
        ttp::split_value(mm_k.getBias(), -1, tile_len, "", rewriter);
    auto multi_k_tiles =
        ttp::split_value(mm_k.getMulti(), -1, tile_len, "", rewriter);
    auto weight_v_tiles =
        ttp::split_value(mm_v.getRight(), -1, tile_len, "", rewriter);
    auto bias_v_tiles =
        ttp::split_value(mm_v.getBias(), -1, tile_len, "", rewriter);
    auto multi_v_tiles =
        ttp::split_value(mm_v.getMulti(), -1, tile_len, "", rewriter);

    llvm::SmallVector<Value> context_tiles;
    for (int i = 0; i < weight_q_tiles.size(); i++) {
      std::string suffix = "_tile" + std::to_string(i);
      Value new_q, new_k, new_v, new_act, new_ctx;

      std::vector<int64_t> new_q_shape4d =
          module::getShape(reshape_q.getOutput());
      new_q_shape4d[new_q_shape4d.size() - 2] = head_per_tile;
      new_q = ttp::clone_matmul(
          mm_q, input, weight_q_tiles[i],
          bias_q_tiles.empty() ? nullptr : bias_q_tiles[i],
          multi_q_tiles.empty() ? nullptr : multi_q_tiles[i], rewriter, suffix);
      new_q = ttp::clone_common_ops_between(mm_q, reshape_q, new_q, rewriter,
                                            suffix);
      new_q =
          ttp::clone_reshape(reshape_q, new_q, new_q_shape4d, rewriter, suffix);

      new_k = ttp::clone_matmul(
          mm_k, input, weight_k_tiles[i],
          bias_k_tiles.empty() ? nullptr : bias_k_tiles[i],
          multi_k_tiles.empty() ? nullptr : multi_k_tiles[i], rewriter, suffix);
      new_k = ttp::clone_common_ops_between(mm_k, reshape_k, new_k, rewriter,
                                            suffix);
      new_k =
          ttp::clone_reshape(reshape_k, new_k, new_q_shape4d, rewriter, suffix);

      new_q = ttp::clone_common_ops_between(reshape_q, mm_qk, new_q, rewriter,
                                            suffix);
      new_k = ttp::clone_common_ops_between(reshape_k, mm_qk, new_k, rewriter,
                                            suffix);
      new_act = ttp::clone_matmul(mm_qk, new_q, new_k, nullptr, nullptr,
                                  rewriter, suffix);
      new_act = ttp::clone_common_ops_between(mm_qk, mm_av, new_act, rewriter,
                                              suffix);
      new_v = ttp::clone_matmul(
          mm_v, input, weight_v_tiles[i],
          bias_v_tiles.empty() ? nullptr : bias_v_tiles[i],
          multi_v_tiles.empty() ? nullptr : multi_v_tiles[i], rewriter, suffix);
      new_v = ttp::clone_common_ops_between(mm_v, reshape_v, new_v, rewriter,
                                            suffix);
      new_v =
          ttp::clone_reshape(reshape_v, new_v, new_q_shape4d, rewriter, suffix);

      new_v = ttp::clone_common_ops_between(reshape_v, mm_av, new_v, rewriter,
                                            suffix);
      std::vector<int64_t> new_ctx_shape3d =
          module::getShape(reshape_context.getOutput());
      new_ctx_shape3d[new_ctx_shape3d.size() - 1] /= (heads / head_per_tile);
      new_ctx = ttp::clone_matmul(mm_av, new_act, new_v, nullptr, nullptr,
                                  rewriter, suffix);
      new_ctx = ttp::clone_common_ops_between(mm_av, reshape_context, new_ctx,
                                              rewriter, suffix);
      new_ctx = ttp::clone_reshape(reshape_context, new_ctx, new_ctx_shape3d,
                                   rewriter, suffix);
      new_ctx = ttp::clone_common_ops_between(reshape_context, mm_context,
                                              new_ctx, rewriter, suffix);
      context_tiles.push_back(new_ctx);
    }
    // Loop2, for matmul after attention.
    auto mm_ctx_ishape = module::getShape(mm_context.getInput());
    int mm_ctx_ifeatlen = mm_ctx_ishape[mm_ctx_ishape.size() - 1];
    int mm_ctx_tiles = heads / head_per_tile_mlp;
    int feats_per_tile = mm_ctx_ifeatlen / mm_ctx_tiles;
    assert(context_tiles.size() % mm_ctx_tiles == 0);

    auto weight_ctx_tiles = ttp::split_value(mm_context.getRight(), -2,
                                             feats_per_tile, "", rewriter);
    auto inner_tiles = context_tiles.size() / mm_ctx_tiles;
    llvm::SmallVector<llvm::SmallVector<Value>> input_tiles;
    input_tiles.resize(mm_ctx_tiles);
    for (int i = 0; i < mm_ctx_tiles; i++) {
      input_tiles[i].resize(inner_tiles);
      for (int j = 0; j < inner_tiles; j++) {
        input_tiles[i][j] = context_tiles[i * inner_tiles + j];
      }
    }
    auto none = module::getNoneOp(softmaxOp)->getResult(0);
    Value result;

    if (mm_ctx_tiles > 1 && (multipliers->size() > 1 || rshifts->size() > 1)) {
      // llvm::errs() << "not support yet." << "\n";
      return failure();
    }
    for (auto i = 0; i < input_tiles.size(); i++) {
      auto input_value = ttp::concat_values(input_tiles[i], -1, rewriter);
      std::string suffix = "_tile" + std::to_string(i);
      auto out_tile = ttp::clone_splitK_matmul(
          mm_context, input_value, weight_ctx_tiles[i],
          i == 0 ? mm_context.getBias() : none, rewriter, suffix);
      result = i == 0 ? out_tile : ttp::reduce_add(result, out_tile, rewriter);
    }
    result =
        ttp::apply_multipliers(result, mm_context.getMulti(),
                               multipliers->at(0), -rshifts->at(0), rewriter);
    result.setType(mm_context.getOutput().getType());
    // Replace mm_context output with result, but keep the operation
    module::setLoc(result, module::getLoc(mm_context.getOutput()));
    mm_context.getOutput().replaceAllUsesWith(result);
    // rewriter.eraseOp(mm_context);

    return success();
  }
};

class SelfAttnTileHeadPattern2 : public OpRewriterPatternEx4<tpu::SoftmaxOp> {
public:
  SelfAttnTileHeadPattern2(mlir::MLIRContext *context, int benefit,
                           const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::SoftmaxOp>(
            context, "SelfAttnTileHeadPattern2", rules, benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::SoftmaxOp softmaxOp,
                                    PatternRewriter &rewriter) const override {
    // ----- match pattern -----
    if (module::getShape(softmaxOp.getInput()).size() != 4 ||
        softmaxOp.getAxis() != 3) {
      return failure();
    }
    auto mm_qk = ttp::get_prev_op<tpu::MatMulOp>(
        softmaxOp.getInput(), {TypeID::get<tpu::MulConstOp>()});
    if (!mm_qk || !mm_qk.getHdimIsBatch()) {
      return failure();
    }
    auto mm_av = ttp::get_succ_op<tpu::MatMulOp>(softmaxOp.getResult(),
                                                 {TypeID::get<tpu::CastOp>()});
    if (!mm_av || !mm_av.getHdimIsBatch()) {
      return failure();
    }
    auto reshape_context = ttp::get_succ_op<tpu::ReshapeOp>(
        mm_av.getOutput(),
        {TypeID::get<tpu::CastOp>(), TypeID::get<tpu::MulShiftOp>()});
    if (!reshape_context ||
        module::getShape(reshape_context.getOutput()).size() != 3) {
      return failure();
    }
    auto reshape_q = ttp::get_prev_op<tpu::ReshapeOp>(
        mm_qk.getInput(),
        {TypeID::get<tpu::CastOp>(), TypeID::get<tpu::MulShiftOp>(),
         TypeID::get<tpu::RopeOp>()});
    auto reshape_k = ttp::get_prev_op<tpu::ReshapeOp>(
        mm_qk.getRight(),
        {TypeID::get<tpu::CastOp>(), TypeID::get<tpu::RopeOp>()});
    auto reshape_v = ttp::get_prev_op<tpu::ReshapeOp>(
        mm_av.getRight(), {TypeID::get<tpu::CastOp>()});
    if (!reshape_q || !reshape_k || !reshape_v) {
      return failure();
    }
    auto mm_q = ttp::get_prev_op<tpu::MatMulOp>(reshape_q.getInput(),
                                                {TypeID::get<tpu::CastOp>()});
    auto mm_k = ttp::get_prev_op<tpu::MatMulOp>(reshape_k.getInput(),
                                                {TypeID::get<tpu::CastOp>()});
    auto mm_v = ttp::get_prev_op<tpu::MatMulOp>(reshape_v.getInput(),
                                                {TypeID::get<tpu::CastOp>()});
    if (!mm_q || !mm_k || !mm_v || mm_q.getInput() != mm_k.getInput() ||
        mm_q.getInput() != mm_v.getInput()) {
      return failure();
    }
    Value input = mm_q.getInput();

    /* ----- match rules -----*/
    int heads = module::getShape(reshape_q.getOutput())[2];
    int head_per_tile = -1;
    int head_per_tile_mlp = -1;
    for (auto &rule : getPatternRules()) {
      auto exp_shape = getParamVector<int>(rule.params, "out_feature_shape");
      if (!ttp::is_same_shape(module::getShape(softmaxOp.getOutput()),
                              exp_shape))
        continue;
      head_per_tile = getParam(rule.params, "head_per_tile_attn", 2);
      head_per_tile_mlp = getParam(rule.params, "head_per_tile_mlp", 8);
      break;
    }
    if (head_per_tile < 0 || head_per_tile_mlp < 0)
      return failure();

    /* ----- rewrite -----*/
    assert(heads % head_per_tile == 0);
    assert(head_per_tile_mlp % head_per_tile == 0);

    rewriter.setInsertionPointAfter(reshape_context);
    // ===== Loop1, for Attention.
    auto mm_q_weight_shape = module::getShape(mm_q.getRight());
    int tile_len = mm_q_weight_shape[mm_q_weight_shape.size() - 1] /
                   (heads / head_per_tile);
    auto weight_q_tiles =
        ttp::split_value(mm_q.getRight(), -1, tile_len, "", rewriter);
    auto bias_q_tiles =
        ttp::split_value(mm_q.getBias(), -1, tile_len, "", rewriter);
    auto multi_q_tiles =
        ttp::split_value(mm_q.getMulti(), -1, tile_len, "", rewriter);
    auto weight_k_tiles =
        ttp::split_value(mm_k.getRight(), -1, tile_len, "", rewriter);
    auto bias_k_tiles =
        ttp::split_value(mm_k.getBias(), -1, tile_len, "", rewriter);
    auto multi_k_tiles =
        ttp::split_value(mm_k.getMulti(), -1, tile_len, "", rewriter);
    auto weight_v_tiles =
        ttp::split_value(mm_v.getRight(), -1, tile_len, "", rewriter);
    auto bias_v_tiles =
        ttp::split_value(mm_v.getBias(), -1, tile_len, "", rewriter);
    auto multi_v_tiles =
        ttp::split_value(mm_v.getMulti(), -1, tile_len, "", rewriter);

    llvm::SmallVector<Value> context_tiles;
    for (int i = 0; i < weight_q_tiles.size(); i++) {
      std::string suffix = "_tile" + std::to_string(i);
      Value new_q, new_k, new_v, new_act, new_ctx;

      std::vector<int64_t> new_q_shape4d =
          module::getShape(reshape_q.getOutput());
      new_q_shape4d[new_q_shape4d.size() - 2] = head_per_tile;
      new_q = ttp::clone_matmul(
          mm_q, input, weight_q_tiles[i],
          bias_q_tiles.empty() ? nullptr : bias_q_tiles[i],
          multi_q_tiles.empty() ? nullptr : multi_q_tiles[i], rewriter, suffix);
      new_q = ttp::clone_common_ops_between(mm_q, reshape_q, new_q, rewriter,
                                            suffix);
      new_q =
          ttp::clone_reshape(reshape_q, new_q, new_q_shape4d, rewriter, suffix);

      new_k = ttp::clone_matmul(
          mm_k, input, weight_k_tiles[i],
          bias_k_tiles.empty() ? nullptr : bias_k_tiles[i],
          multi_k_tiles.empty() ? nullptr : multi_k_tiles[i], rewriter, suffix);
      new_k = ttp::clone_common_ops_between(mm_k, reshape_k, new_k, rewriter,
                                            suffix);
      new_k =
          ttp::clone_reshape(reshape_k, new_k, new_q_shape4d, rewriter, suffix);

      new_q = ttp::clone_common_ops_between(reshape_q, mm_qk, new_q, rewriter,
                                            suffix);
      new_k = ttp::clone_common_ops_between(reshape_k, mm_qk, new_k, rewriter,
                                            suffix);
      new_act = ttp::clone_matmul(mm_qk, new_q, new_k, nullptr, nullptr,
                                  rewriter, suffix);
      new_act = ttp::clone_common_ops_between(mm_qk, mm_av, new_act, rewriter,
                                              suffix);
      new_v = ttp::clone_matmul(
          mm_v, input, weight_v_tiles[i],
          bias_v_tiles.empty() ? nullptr : bias_v_tiles[i],
          multi_v_tiles.empty() ? nullptr : multi_v_tiles[i], rewriter, suffix);
      new_v = ttp::clone_common_ops_between(mm_v, reshape_v, new_v, rewriter,
                                            suffix);
      new_v =
          ttp::clone_reshape(reshape_v, new_v, new_q_shape4d, rewriter, suffix);

      new_v = ttp::clone_common_ops_between(reshape_v, mm_av, new_v, rewriter,
                                            suffix);
      std::vector<int64_t> new_ctx_shape3d =
          module::getShape(reshape_context.getOutput());
      new_ctx_shape3d[new_ctx_shape3d.size() - 1] /= (heads / head_per_tile);
      new_ctx = ttp::clone_matmul(mm_av, new_act, new_v, nullptr, nullptr,
                                  rewriter, suffix);
      new_ctx = ttp::clone_common_ops_between(mm_av, reshape_context, new_ctx,
                                              rewriter, suffix);
      new_ctx = ttp::clone_reshape(reshape_context, new_ctx, new_ctx_shape3d,
                                   rewriter, suffix);
      context_tiles.push_back(new_ctx);
    }
    Value result = ttp::concat_values(context_tiles, -1, rewriter);
    result.setType(reshape_context.getOutput().getType());
    module::setLoc(result, module::getLoc(reshape_context.getOutput()));
    rewriter.replaceOp(reshape_context, result);
    return success();
  }
};

/** tile FC1 layer of TrV-MLP structure
 *  MM1 -- Active \
 *                 -> Mul ; for each matmul, tile_N and concat.
 *  MM2 -- Active / */
class TileTrVPattern : public OpRewriterPatternEx4<tpu::MulOp> {
public:
  TileTrVPattern(mlir::MLIRContext *context, int benefit,
                 const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::MulOp>(context, "TileTrVPattern", rules,
                                         benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::MulOp mulOp,
                                    PatternRewriter &rewriter) const override {
    /* ----- match atttern-----*/
    if (mulOp->getNumOperands() != 2 ||
        module::isWeight(mulOp->getOperand(0)) ||
        module::isWeight(mulOp->getOperand(1))) {
      return failure();
    }
    auto mm_l = ttp::get_prev_op<tpu::MatMulOp>(
        mulOp->getOperand(0),
        {TypeID::get<tpu::LutOp>(), TypeID::get<tpu::ActiveOp>()});
    auto mm_r = ttp::get_prev_op<tpu::MatMulOp>(
        mulOp->getOperand(1),
        {TypeID::get<tpu::LutOp>(), TypeID::get<tpu::ActiveOp>()});
    if (!mm_l || !mm_r || mm_l.getRightTranspose() ||
        mm_l.getInput() != mm_r.getInput() ||
        !module::isWeight(mm_l.getRight()) ||
        !module::isWeight(mm_r.getRight())) {
      return failure();
    }
    Value input = mm_l.getInput();
    std::vector<int64_t> wshape_l = module::getShape(mm_l.getRight());
    std::vector<int64_t> wshape_r = module::getShape(mm_r.getRight());

    /* ----- match rules -----*/
    int tile_len = -1;
    for (auto &rule : getPatternRules()) {
      auto exp_wshape = getParamVector<int>(rule.params, "mm_weight_shape");
      auto exp_oshape = getParamVector<int>(rule.params, "out_feature_shape");
      if (!ttp::is_same_shape(module::getShape(mulOp.getOutput()), exp_oshape))
        continue;
      if (!ttp::is_same_shape(wshape_l, exp_wshape) ||
          !ttp::is_same_shape(wshape_r, exp_wshape))
        continue;
      tile_len = getParam(rule.params, "tile_len", 64);
      break;
    }
    if (tile_len < 0)
      return failure();

    /* ----- rewrite -----*/
    auto num_tiles = (wshape_l[1] + tile_len - 1) / tile_len;
    std::vector<int64_t> tile_lens(num_tiles, tile_len);
    tile_lens[num_tiles - 1] = wshape_l[1] - (num_tiles - 1) * tile_len;

    auto weight_l_tiles =
        ttp::split_value(mm_l.getRight(), -1, tile_lens, "_trv_fc1_", rewriter);
    auto bias_l_tiles =
        ttp::split_value(mm_l.getBias(), -1, tile_lens, "_trv_fc1_", rewriter);
    auto multi_l_tiles =
        ttp::split_value(mm_l.getMulti(), -1, tile_lens, "_trv_fc1_", rewriter);
    auto weight_r_tiles =
        ttp::split_value(mm_r.getRight(), -1, tile_lens, "_trv_fc1_", rewriter);
    auto bias_r_tiles =
        ttp::split_value(mm_r.getBias(), -1, tile_lens, "_trv_fc1_", rewriter);
    auto multi_r_tiles =
        ttp::split_value(mm_r.getMulti(), -1, tile_lens, "_trv_fc1_", rewriter);

    llvm::SmallVector<Value> result_tiles;
    for (int i = 0; i < weight_l_tiles.size(); i++) {
      std::string suffix = "_tile" + std::to_string(i);
      Value new_l, new_r;
      new_l = ttp::clone_matmul(
          mm_l, input, weight_l_tiles[i],
          bias_l_tiles.empty() ? nullptr : bias_l_tiles[i],
          multi_l_tiles.empty() ? nullptr : multi_l_tiles[i], rewriter, suffix);
      new_l =
          ttp::clone_common_ops_between(mm_l, mulOp, new_l, rewriter, suffix);
      new_r = ttp::clone_matmul(
          mm_r, input, weight_r_tiles[i],
          bias_r_tiles.empty() ? nullptr : bias_r_tiles[i],
          multi_r_tiles.empty() ? nullptr : multi_r_tiles[i], rewriter, suffix);
      new_r =
          ttp::clone_common_ops_between(mm_r, mulOp, new_r, rewriter, suffix);
      auto new_mul = rewriter.clone(*mulOp);
      new_mul->setOperand(0, new_l);
      new_mul->setOperand(1, new_r);
      module::setLocSuffix(new_mul, suffix);
      module::setShape(new_mul->getResult(0), module::getShape(new_r));
      result_tiles.push_back(new_mul->getResult(0));
    }
    Value result = ttp::concat_values(result_tiles, -1, rewriter);
    module::setLoc(result, module::getLoc(mulOp.getOutput()));
    rewriter.replaceOp(mulOp, result);
    return success();
  }
};

class MatMulTilePattern : public OpRewriterPatternEx4<tpu::LayerNormOp> {
public:
  MatMulTilePattern(mlir::MLIRContext *context, int benefit,
                    const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::LayerNormOp>(context, "MatMulTilePattern",
                                               rules, benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::LayerNormOp layernormOp,
                                    PatternRewriter &rewriter) const override {
    /* ----- match atttern-----*/
    auto mm = ttp::get_succ_op<tpu::MatMulOp>(layernormOp.getResult(),
                                              {TypeID::get<tpu::CastOp>()});
    if (!mm) {
      return failure();
    }
    /* ----- match rules -----*/
    int tile_len = -1;
    std::vector<int64_t> wshape = module::getShape(mm.getRight());
    for (auto &rule : getPatternRules()) {
      auto exp_wshape = getParamVector<int>(rule.params, "mm_weight_shape");
      auto exp_oshape = getParamVector<int>(rule.params, "out_feature_shape");
      if (!ttp::is_same_shape(wshape, exp_wshape))
        continue;
      if (!ttp::is_same_shape(module::getShape(mm.getOutput()), exp_oshape))
        continue;
      tile_len = getParam(rule.params, "tile_len", 64);
      break;
    }
    if (tile_len < 0)
      return failure();
    /* ----- rewrite -----*/
    rewriter.setInsertionPointAfter(mm);
    auto num_tiles = (wshape[1] + tile_len - 1) / tile_len;
    std::vector<int64_t> tile_lens(num_tiles, tile_len);
    tile_lens[num_tiles - 1] = wshape[1] - (num_tiles - 1) * tile_len;
    auto weight_tiles =
        ttp::split_value(mm.getRight(), -1, tile_lens, "", rewriter);
    auto bias_tiles =
        ttp::split_value(mm.getBias(), -1, tile_lens, "", rewriter);
    auto multi_tiles =
        ttp::split_value(mm.getMulti(), -1, tile_lens, "", rewriter);
    llvm::SmallVector<Value> new_mm_tiles;
    for (int i = 0; i < weight_tiles.size(); i++) {
      std::string suffix = "_tile" + std::to_string(i);
      if (i > 0 && !new_mm_tiles.empty()) {
        rewriter.setInsertionPointAfter(new_mm_tiles.back().getDefiningOp());
      }
      auto new_mm = ttp::clone_matmul(
          mm, mm.getInput(), weight_tiles[i],
          bias_tiles.empty() ? nullptr : bias_tiles[i],
          multi_tiles.empty() ? nullptr : multi_tiles[i], rewriter, suffix);
      new_mm_tiles.push_back(new_mm);
    }
    if (!new_mm_tiles.empty()) {
      rewriter.setInsertionPointAfter(new_mm_tiles.back().getDefiningOp());
    }
    auto result = ttp::concat_values(new_mm_tiles, -1, rewriter);
    module::setLoc(result, module::getLoc(mm.getOutput()));
    rewriter.replaceOp(mm, result);
    return success();
  }
};

/**  MatMul tile K, and reduceSum */
class MatmulTileKPattern : public OpRewriterPatternEx4<tpu::MatMulOp> {
public:
  MatmulTileKPattern(mlir::MLIRContext *context, int benefit,
                     const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::MatMulOp>(context, "MatmulTileKPattern",
                                            rules, benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::MatMulOp matMulOp,
                                    PatternRewriter &rewriter) const override {
    /* ----- get rules-----*/
    if (!module::isWeight(matMulOp.getRight()) ||
        matMulOp.getRightTranspose()) {
      return failure();
    }
    auto rshifts = module::getI64Array(matMulOp.getRshifts());
    auto multipliers = module::getI64Array(matMulOp.getMultipliers());
    if (multipliers->size() > 1 || rshifts->size() > 1) {
      // llvm::errs() << "not support yet." << "\n";
      return failure();
    }
    int tile_len = -1;
    for (auto &rule : getPatternRules()) {
      auto exp_wshape = getParamVector<int>(rule.params, "mm_weight_shape");
      auto exp_oshape = getParamVector<int>(rule.params, "out_feature_shape");
      if (!ttp::is_same_shape(module::getShape(matMulOp.getRight()),
                              exp_wshape))
        continue;
      if (!ttp::is_same_shape(module::getShape(matMulOp.getOutput()),
                              exp_oshape))
        continue;
      tile_len = getParam(rule.params, "tile_len", 64);
      break;
    }
    if (tile_len < 0)
      return failure();
    /* ----- rewrite -----*/
    auto input = matMulOp.getInput();
    auto none = module::getNoneOp(matMulOp)->getResult(0);
    auto input_tiles =
        ttp::split_value(input, -1, tile_len, "_trv_fc2_", rewriter);
    auto weight_tiles = ttp::split_value(matMulOp.getRight(), -2, tile_len,
                                         "_trv_fc2_", rewriter);
    Value result;
    for (int i = 0; i < weight_tiles.size(); i++) {
      auto imm_var =
          ttp::clone_splitK_matmul(matMulOp, input_tiles[i], weight_tiles[i],
                                   i == 0 ? matMulOp.getBias() : none, rewriter,
                                   "_tile" + std::to_string(i));
      result = i == 0 ? imm_var : ttp::reduce_add(result, imm_var, rewriter);
    }
    result =
        ttp::apply_multipliers(result, matMulOp.getMulti(), multipliers->at(0),
                               -rshifts->at(0), rewriter);
    result.setType(matMulOp.getOutput().getType());
    module::setLoc(result, module::getLoc(matMulOp.getOutput()));
    rewriter.replaceOp(matMulOp, result);
    return success();
  }
};

class TileLayerNormPattern : public OpRewriterPatternEx4<tpu::LayerNormOp> {
public:
  TileLayerNormPattern(mlir::MLIRContext *context, int benefit,
                       const std::vector<RewriterRule> &rules)
      : OpRewriterPatternEx4<tpu::LayerNormOp>(context, "TileLayerNormPattern",
                                               rules, benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::LayerNormOp layerNormOp,
                                    PatternRewriter &rewriter) const override {
    /* ----- get rules -----*/
    int tile_len = -1;
    for (auto &rule : getPatternRules()) {
      auto exp_oshape = getParamVector<int>(rule.params, "out_feature_shape");
      if (!ttp::is_same_shape(module::getShape(layerNormOp.getOutput()),
                              exp_oshape))
        continue;
      tile_len = getParam(rule.params, "tile_len", 64);
      break;
    }
    if (tile_len < 0)
      return failure();
    /*  ----- match pattern ----- */
    auto ori_shape = module::getShape(layerNormOp.getInput());
    if (layerNormOp.getAxis() < 2 || ori_shape[1] <= tile_len) {
      return failure();
    }
    Operation *prev_cast =
        ttp::get_prev_op<tpu::CastOp>(layerNormOp.getInput(), {});
    if (prev_cast && module::getBytes(prev_cast->getOperand(0)) >
                         module::getBytes(layerNormOp.getInput())) {
      prev_cast = nullptr;
    }
    Operation *post_cast =
        ttp::get_succ_op<tpu::CastOp>(layerNormOp.getOutput(), {});
    if (post_cast && module::getBytes(post_cast->getResult(0)) >
                         module::getBytes(layerNormOp.getOutput())) {
      post_cast = nullptr;
    }
    Value input = prev_cast ? prev_cast->getOperand(0) : layerNormOp.getInput();
    Operation *end_op = post_cast ? post_cast : layerNormOp;
    rewriter.setInsertionPointAfter(end_op);
    /* ----- rewrite pattern ----- */
    auto input_tiles = ttp::split_value(input, 1, tile_len, "_ln_", rewriter);
    llvm::SmallVector<Value> result_tiles;
    for (int i = 0; i < input_tiles.size(); i++) {
      std::string suffix = "_tile" + std::to_string(i);
      Value imm_var = input_tiles[i];
      if (prev_cast)
        imm_var = ttp::clone_common_op(prev_cast, imm_var, rewriter, suffix);
      imm_var = ttp::clone_common_op(layerNormOp, imm_var, rewriter, suffix);
      if (post_cast)
        imm_var = ttp::clone_common_op(post_cast, imm_var, rewriter, suffix);
      result_tiles.push_back(imm_var);
    }
    Value result = ttp::concat_values(result_tiles, 1, rewriter);
    module::setLoc(result, module::getLoc(end_op->getResult(0)));
    rewriter.replaceOp(end_op, result);
    if (post_cast)
      rewriter.eraseOp(layerNormOp);
    if (!prev_cast)
      rewriter.eraseOp(prev_cast);
    return success();
  }
};

class SplitMixedQuantizedMLPPattern
    : public OpRewriterPatternEx<tpu::MatMulOp> {
public:
  SplitMixedQuantizedMLPPattern(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::MatMulOp>(
            context, "SplitMixedQuantizedMLPPattern", benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::MatMulOp matMulOp,
                                    PatternRewriter &rewriter) const override {
    bool f_fuse_rq = matMulOp.getFuseRq();
    if (f_fuse_rq)
      return failure();
    auto castOp = matMulOp->getOperand(0).getDefiningOp();
    if (!castOp || !isa<tpu::CastOp>(castOp)) {
      return failure();
    }

    auto lutOp = castOp->getOperand(0).getDefiningOp();
    if (!lutOp || !isa<tpu::LutOp>(lutOp)) {
      return failure();
    }

    auto prevMatMulOp = castOp->getOperand(0).getDefiningOp();
    if (!prevMatMulOp || !isa<tpu::MatMulOp>(prevMatMulOp)) {
      return failure();
    }
    auto prevMatMulOp_ = dyn_cast<tpu::MatMulOp>(prevMatMulOp);
    bool l_fuse_rq = prevMatMulOp_.getFuseRq();
    if (!prevMatMulOp->getOperand(0).hasOneUse() || l_fuse_rq) {
      return failure();
    }

    if (!isa<quant::UniformQuantizedType>(prevMatMulOp->getOperand(0)
                                              .getType()
                                              .cast<mlir::ShapedType>()
                                              .getElementType())) {
      return failure();
    }

    if (!isa<quant::CalibratedQuantizedType>(matMulOp->getResult(0)
                                                 .getType()
                                                 .cast<mlir::ShapedType>()
                                                 .getElementType())) {
      return failure();
    }

    if (!isa<top::WeightOp>(prevMatMulOp->getOperand(1).getDefiningOp())) {
      return failure();
    }

    auto nativeVar_0 = tpu_mlir::tpu::createSplitQuantizedMLP(
        rewriter, prevMatMulOp, prevMatMulOp->getOperand(0));

    rewriter.replaceOp(matMulOp, nativeVar_0);
    return success();
  }
};
class CastGradWeight : public OpRewriterPatternEx<tpu::ConvbwdOp> {
public:
  CastGradWeight(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::ConvbwdOp>(context, "CastGradWeight",
                                            benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::ConvbwdOp op,
                                    PatternRewriter &rewriter) const override {
    if (!module::isBM1690Family())
      return failure();
    auto attr = op.parseParam();
    auto grad_weight_enable = op.getGradWeightEnable();
    if (!grad_weight_enable) {
      return failure();
    }
    auto target_type = op.getResult(1).getType().cast<RankedTensorType>();
    auto target_shape = target_type.getShape();
    if (target_shape[2] != attr.kw && target_shape[3] != attr.kw) {
      return failure();
    }
    auto input_type = op.getOperand(0).getType().cast<RankedTensorType>();
    auto input_etype = input_type.getElementType();
    rewriter.setInsertionPointAfter(op);
    std::vector<Value> operands;
    for (auto &&in : op.getOperands())
      operands.emplace_back(in);
    std::vector<Type> new_types;
    std::vector<int64_t> gradweight_shape;
    int n = op->getNumResults();
    for (int i = 0; i < n; i++) {
      if (i == 1) {
        if (input_etype.isF32()) {
          gradweight_shape = {1, attr.oc, attr.ic * attr.kh * attr.kw, 1};
        } else if (input_etype.isF16()) {
          const int IC_PARALLEL = BM168x::ic_num(2);
          int64_t dw_h = ceiling_func(attr.ic, IC_PARALLEL) * attr.kh * attr.kw;
          gradweight_shape = {1, attr.oc, dw_h, IC_PARALLEL};
        }
        auto f16_type =
            RankedTensorType::get(gradweight_shape, rewriter.getF16Type());
        new_types.push_back(f16_type);
      } else {
        auto out = op.getResult(i);
        new_types.push_back(out.getType());
      }
    }
    auto module_fp16 = module::getMode() == module::Mode::F16;
    auto new_convbwd_op = rewriter.create<tpu::ConvbwdOp>(
        op.getLoc(), new_types, operands, op->getAttrs());
    if (module_fp16) {
      // auto op_name = module::getName(op.getResult(1));
      // auto cast_loc = NameLoc::get(
      //     rewriter.getStringAttr(op_name.str() + "cast_grad_weight"));
      // auto cast_type =
      //     RankedTensorType::get(gradweight_shape, rewriter.getF16Type());
      // auto cast_op = rewriter.create<tpu::CastOp>(
      //     cast_loc, cast_type, ValueRange{new_convbwd_op.getResult(1)});
      rewriter.replaceAllUsesWith(op.getResult(0), new_convbwd_op.getResult(0));
      rewriter.replaceAllUsesWith(op.getResult(1), new_convbwd_op.getResult(1));
      rewriter.replaceAllUsesWith(op.getResult(2), new_convbwd_op.getResult(2));
      rewriter.eraseOp(op);
    } else {
      rewriter.replaceOp(op, new_convbwd_op.getResults());
    }
    // update func result type
    module::updateModuleTypes();
    return success();
  }
};

class SwapDimMerge : public OpRewriterPatternEx<tpu::SwapDimInnerOp> {
public:
  SwapDimMerge(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::SwapDimInnerOp>(context, "SwapDimMerge",
                                                 benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::SwapDimInnerOp op,
                                    PatternRewriter &rewriter) const override {
    if (!(module::isCV184X() || module::isSGTPUV8())) {
      return failure();
    }

    auto nextOp = dyn_cast<tpu::SwapDimInnerOp>(*op.getOutput().user_begin());
    if (!nextOp || !nextOp->hasOneUse()) {
      return failure();
    }

    auto offset_lv0 = *module::getI64Array(op.getOffset());
    auto offset_lv1 = *module::getI64Array(nextOp.getOffset());
    if (offset_lv0.size() != offset_lv1.size()) {
      return failure();
    }

    int offset_nonzero_lv0 = 0;
    int num_nonzero_lv0 = 0;
    int index_lv0 = 0;
    for (int i = 0; i < offset_lv0.size(); ++i) {
      if (offset_lv0[i] > 0)
        num_nonzero_lv0 += 1;
    }
    if (num_nonzero_lv0 > 1)
      return failure();

    int offset_nonzero_lv1 = 0;
    int num_nonzero_lv1 = 0;
    int index_lv1 = 0;
    for (int i = 0; i < offset_lv1.size(); ++i) {
      if (offset_lv1[i] > 0)
        num_nonzero_lv1 += 1;
    }
    if (num_nonzero_lv1 > 1)
      return failure();

    for (int i = 0; i < offset_lv0.size(); ++i) {
      if (offset_lv0[i] > 0) {
        offset_nonzero_lv0 = offset_lv0[i];
        index_lv0 = i;
        break;
      }
    }
    for (int i = 0; i < offset_lv1.size(); ++i) {
      if (offset_lv1[i] > 0) {
        offset_nonzero_lv1 = offset_lv1[i];
        index_lv1 = i;
        break;
      }
    }
    if (std::abs(index_lv1 - index_lv0) != 1)
      return failure();

    auto shape_0 = module::getShape(op.getInput());
    auto shape_1 = module::getShape(nextOp.getInput());
    if (shape_0.size() != shape_1.size())
      return failure();
    if (shape_0[index_lv0] != shape_0[index_lv1])
      return failure();
    if (shape_1[index_lv0] != shape_1[index_lv1])
      return failure();

    std::vector<int64_t> new_offset(offset_lv0.size(), 0);
    new_offset[index_lv0] = offset_nonzero_lv0;
    new_offset[index_lv1] = offset_nonzero_lv1;

    std::vector<mlir::Value> operands(op->getOperands().begin(),
                                      op->getOperands().end());

    auto newSwapDimOp = rewriter.create<tpu::SwapDimInnerOp>(
        nextOp->getLoc(), nextOp.getOutput().getType(), operands,
        op->getAttrs());

    newSwapDimOp.setOffsetAttr(rewriter.getI64ArrayAttr(new_offset));
    rewriter.replaceOp(nextOp, newSwapDimOp.getResult());
    rewriter.eraseOp(op);
    return success();
  }
};

// reshape -> cast -> layernorm -> cast ==> cast -> layernorm -> cast -> reshape
class MoveReshapeInSubGraphPattern
    : public OpRewriterPatternEx<tpu::ReshapeOp> {
public:
  MoveReshapeInSubGraphPattern(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::ReshapeOp>(
            context, "MoveReshapeInSubGraphPattern", benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::ReshapeOp reshapeOp,
                                    PatternRewriter &rewriter) const override {
    if (!reshapeOp->hasOneUse()) {
      return failure();
    }

    auto output = reshapeOp.getOutput();
    if (!output) {
      return failure();
    }

    auto userIt = output.user_begin();
    if (userIt == output.user_end()) {
      return failure();
    }

    Operation *castOp = *userIt;
    if (!isa<tpu::CastOp>(castOp)) {
      return failure();
    }

    auto castOpInst = dyn_cast<tpu::CastOp>(castOp);
    if (!castOpInst || !castOpInst->hasOneUse()) {
      return failure();
    }

    auto nextUserIt = castOpInst.getOutput().user_begin();
    if (nextUserIt == castOpInst.getOutput().user_end()) {
      return failure();
    }

    Operation *nextOp = *nextUserIt;
    if (!nextOp) {
      return failure();
    }

    auto ori_loc = reshapeOp.getLoc();
    auto ishape = module::getShape(reshapeOp.getInput());
    if (isa<tpu::LayerNormOp>(nextOp)) {
      auto layerNormOpInst = dyn_cast<tpu::LayerNormOp>(nextOp);
      if (!layerNormOpInst || !layerNormOpInst->hasOneUse()) {
        return failure();
      }

      auto afterLayerNormUserIt = layerNormOpInst.getOutput().user_begin();
      if (afterLayerNormUserIt == layerNormOpInst.getOutput().user_end()) {
        return failure();
      }
      Operation *afterLayerNormOp = *afterLayerNormUserIt;
      auto layerNorm_out = layerNormOpInst.getResult();
      auto axis = layerNormOpInst.getAxis();
      ReshapeResult CanReshapeDown_Param =
          canReshapeSinkAfter(layerNormOpInst, reshapeOp);
      if (CanReshapeDown_Param.CanReshapeDown) {
        axis = CanReshapeDown_Param.out_axis;
        layerNormOpInst->setAttr("axis", rewriter.getSI32IntegerAttr(axis));
      }
      if (afterLayerNormOp && isa<tpu::CastOp>(afterLayerNormOp)) {
        auto castOpInst_2 = dyn_cast<tpu::CastOp>(afterLayerNormOp);
        if (CanReshapeDown_Param.CanReshapeDown) {
          reshapeOp.replaceAllUsesWith(reshapeOp.getInput());
          auto next_out = castOpInst_2.getResult();
          ori_loc = castOpInst_2.getLoc();
          module::setLocSuffix(castOpInst_2, "reshape_down");
          auto castOpInst_out = castOpInst.getResult();
          module::setShape(castOpInst_out, ishape);
          module::setShape(layerNorm_out, ishape);
          module::setShape(next_out, ishape);
          rewriter.setInsertionPointAfterValue(next_out);
          auto out_shape = module::getShape(reshapeOp.getOutput()).vec();
          auto reshape_type = module::getTypeLike(next_out, out_shape);
          auto shapeAttr = reshapeOp.getShape();
          auto new_reshape_op = rewriter.create<tpu::ReshapeOp>(
              ori_loc, reshape_type, ValueRange{next_out},
              rewriter.getNamedAttr("shape", shapeAttr));
          rewriter.replaceAllUsesExcept(next_out, new_reshape_op.getOutput(),
                                        new_reshape_op);
          rewriter.eraseOp(reshapeOp);
          return success();
        } else {
          return failure();
        }
      } else {
        if (CanReshapeDown_Param.CanReshapeDown) {
          reshapeOp.replaceAllUsesWith(reshapeOp.getInput());
          rewriter.setInsertionPointAfter(layerNormOpInst);
          ori_loc = layerNormOpInst.getLoc();
          module::setLocSuffix(layerNormOpInst, "reshape_down");
          auto newReshapeOp = rewriter.create<tpu::ReshapeOp>(
              ori_loc, layerNormOpInst.getResult().getType(),
              layerNormOpInst.getResult());
          module::setShape(layerNorm_out, ishape);
          auto castOpInst_out = castOpInst.getResult();
          module::setShape(castOpInst_out, ishape);
          rewriter.replaceAllUsesExcept(layerNorm_out, newReshapeOp.getOutput(),
                                        newReshapeOp);
          rewriter.eraseOp(reshapeOp);
          return success();
        } else {
          return failure();
        }
      }
    }
    return failure();
  }

private:
  struct ReshapeResult {
    bool CanReshapeDown;
    int out_axis;
  };

  ReshapeResult canReshapeSinkAfter(tpu::LayerNormOp layerNormOp,
                                    tpu::ReshapeOp reshapeOp) const {
    ReshapeResult result = {false, -1};
    auto axis = layerNormOp.getAxis();
    auto inputShape = module::getShape(reshapeOp.getInput());
    auto outputShape = module::getShape(reshapeOp.getOutput());
    std::vector<int> unchangedDims;
    size_t inputIndex = 0, outputIndex = 0;
    int64_t inputProduct = 1, outputProduct = 1;
    bool inputContinue = true, outputContinue = true;
    while (inputIndex < inputShape.size() && outputIndex < outputShape.size()) {
      if (inputContinue) {
        inputProduct *= inputShape[inputIndex];
      }
      if (outputContinue) {
        outputProduct *= outputShape[outputIndex];
      }

      if (inputProduct == outputProduct) {
        if (inputShape[inputIndex] == outputShape[outputIndex]) {
          if (inputIndex != 0 && outputIndex != 0 &&
              inputShape[inputIndex] != 1 && outputIndex == axis) {
            result.CanReshapeDown = true;
            result.out_axis = inputIndex;
            break;
          }
        }
        inputProduct = 1;
        outputProduct = 1;
        inputIndex++;
        outputIndex++;
        inputContinue = true;
        outputContinue = true;
      } else if (inputProduct < outputProduct) {
        inputIndex++;
        inputContinue = true;
        outputContinue = false;
      } else {
        outputIndex++;
        inputContinue = false;
        outputContinue = true;
      }
    }

    return result;
  }
};
struct WhereBnbwdFusePattern : public OpRewriterPatternEx<tpu::BatchNormBwdOp> {
  // using OpRewriterPatternEx::OpRewriterPatternEx;

  WhereBnbwdFusePattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::BatchNormBwdOp>(
            context, "WhereBnbwdFusePattern", benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::BatchNormBwdOp op,
                                    PatternRewriter &rewriter) const override {
    if (!module::isBM1690Family())
      return failure();
    auto where_op =
        dyn_cast_or_null<tpu::WhereOp>(op.getOperand(0).getDefiningOp());
    if (!where_op)
      return failure();
    auto batchnormfwd_op = dyn_cast_or_null<tpu::BatchNormTrainOp>(
        where_op.getOperand(0).getDefiningOp());
    // auto input_shape = module::getShape(where_op.getOperand(0));
    // if(input_shape.size() != 4 || input_shape[3] < 56)
    //   return failure();
    std::vector<Value> operands;
    if (!batchnormfwd_op) {
      return failure();
      operands.push_back(where_op.getOperand(0));
    } else {
      operands.push_back(module::getNoneOp(op));
    }
    operands.push_back(where_op.getOperand(1));
    operands.push_back(op.getOperand(1));
    operands.push_back(op.getOperand(2));
    if (!batchnormfwd_op) {
      operands.push_back(module::getNoneOp(op));
    } else {
      operands.push_back(batchnormfwd_op.getOperand(4));
    }
    operands.push_back(op.getOperand(3));
    operands.push_back(op.getOperand(4));
    operands.push_back(module::getNoneOp(op));
    std::vector<Type> new_types;
    new_types.reserve(3);
    for (int i = 0; i < 3; i++) {
      new_types.push_back(op.getResult(i).getType());
    }
    auto whereBnbwdOp = rewriter.create<tpu::WhereBnbwdOp>(
        op->getLoc(), new_types, operands, op->getAttrs());
    whereBnbwdOp->setAttr("do_recompute",
                          rewriter.getBoolAttr(batchnormfwd_op != NULL));
    rewriter.replaceAllUsesWith(op->getResult(0), whereBnbwdOp.getResult(0));
    rewriter.replaceAllUsesWith(op->getResult(1), whereBnbwdOp.getResult(1));
    rewriter.replaceAllUsesWith(op->getResult(2), whereBnbwdOp.getResult(2));
    rewriter.eraseOp(op);
    rewriter.eraseOp(where_op);
    return success();
  }
};

// conv => reshape(in0)+reshape(in1)+matmul(right_transpose=true)+reshape(out)
// matmul extend do_relu from conv
// condition: kh, kw = ih, iw and pad_shape is [0,0,0,0]
struct ConvToMatMulPattern : public OpRewriterPatternEx<tpu::Conv2DOp> {
  ConvToMatMulPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::Conv2DOp>(context, "ConvToMatMulPattern",
                                           benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::Conv2DOp convOp,
                                    PatternRewriter &rewriter) const override {
    // get conv input
    auto input = convOp.getInput();
    auto filter = convOp.getFilter();
    auto bias = convOp.getBias();
    // get pad shape
    auto pad_top =
        convOp.getPadsAttr().getValue()[0].cast<mlir::IntegerAttr>().getInt();
    auto pad_left =
        convOp.getPadsAttr().getValue()[1].cast<mlir::IntegerAttr>().getInt();
    auto pad_bottom =
        convOp.getPadsAttr().getValue()[2].cast<mlir::IntegerAttr>().getInt();
    auto pad_right =
        convOp.getPadsAttr().getValue()[3].cast<mlir::IntegerAttr>().getInt();
    // pad must be 0
    if (pad_top != 0 || pad_left != 0 || pad_bottom != 0 || pad_right != 0) {
      return failure();
    }

    // group must be 1 and weight is coeff and not merged and not
    // use_3icOptimize
    if (convOp.getGroup() != 1 || convOp.getWeightIsCoeff() != true ||
        convOp.getCoeffMerged() || convOp.getUse_3icOptimize()) {
      return failure();
    }
    // dialation must be 1
    if (auto dilations = convOp.getDilations()) {
      auto values = dilations.value().getValue();
      if (values[0].cast<mlir::IntegerAttr>().getInt() != 1 ||
          values[1].cast<mlir::IntegerAttr>().getInt() != 1) {
        return failure();
      }
    }

    // use_winograd must be 0
    if (auto use_winograd = convOp.getUseWinograd()) {
      if (use_winograd.value()) {
        return failure();
      }
    }

    // multiplier must be 1
    if (auto multiplier = convOp.getMultiplier()) {
      if (multiplier.value().getValue()[0].cast<mlir::IntegerAttr>().getInt() !=
          1) {
        return failure();
      }
    }

    // rshift must be 0
    if (auto rshift = convOp.getRshift()) {
      if (rshift.value().getValue()[0].cast<mlir::IntegerAttr>().getInt() !=
          0) {
        return failure();
      }
    }

    // do_leaky_relu must be 0
    if (auto do_leaky_relu = convOp.getDoLeakyRelu()) {
      if (do_leaky_relu.value()) {
        return failure();
      }
    }

    // get input shape
    auto inputShape = module::getShape(input);
    auto filterShape = module::getShape(filter);
    // check shape.size()
    if (inputShape.size() < 4 || filterShape.size() < 4) {
      return failure();
    }
    // get nchw
    auto batchSize = inputShape[0];
    int64_t inChannel = inputShape[1];
    int64_t inHeight = inputShape[2];
    int64_t inWidth = inputShape[3];
    int64_t outChannel = filterShape[0];
    int64_t kernelHeight = filterShape[2];
    int64_t kernelWidth = filterShape[3];
    // condition: kh, kw = ih, iw
    if (kernelHeight != inHeight || kernelWidth != inWidth) {
      return failure();
    }
    if (!module::isBM1688()) {
      return failure();
    }
    auto input_type = module::getStorageType(input);
    // if (!input_type.isInteger(8)) {
    if (input_type.isF16()) {
      return failure();
    }
    // reshape input and filter
    auto inputName = module::getName(input);
    auto filterName = module::getName(filter);
    auto outputName = module::getName(convOp.getOutput());
    auto reshapeL_loc = NameLoc::get(rewriter.getStringAttr(
        inputName.str() + outputName.str() + "_matmalL_reshape"));
    auto reshapeR_loc = NameLoc::get(rewriter.getStringAttr(
        filterName.str() + outputName.str() + "_matmalR_reshape"));
    std::vector<int64_t> reshapeL_shape = {1, batchSize,
                                           inChannel * inHeight * inWidth};
    std::vector<int64_t> reshapeR_shape = {
        1, outChannel, inChannel * kernelHeight * kernelWidth};
    // std::vector<int64_t> reshapeL_shape = {1, batchSize, -1};
    // std::vector<int64_t> reshapeR_shape = {1, outChannel, -1};
    auto reshapeL_type = module::getTypeLike(input, reshapeL_shape);
    auto reshapeR_type = module::getTypeLike(filter, reshapeR_shape);
    rewriter.setInsertionPointAfter(convOp);
    std::vector<NamedAttribute> attrs;
    attrs.emplace_back(rewriter.getNamedAttr(
        "shape", rewriter.getI64ArrayAttr({-1, -1, reshapeL_shape[2]})));
    auto reshapeL_op = rewriter.create<tpu::ReshapeOp>(
        reshapeL_loc, reshapeL_type, ValueRange{input}, attrs);
    attrs.clear();
    rewriter.setInsertionPointAfter(reshapeL_op);
    auto reshapeR_op = rewriter.create<tpu::ReshapeOp>(
        reshapeR_loc, reshapeR_type, ValueRange{filter});
    // matmul
    auto none = module::getNoneOp(convOp);
    auto matmul_loc =
        module::getLocLike(reshapeR_op.getOutput(), "conv2matmul");
    std::vector<int64_t> matmul_shape = {1, batchSize, outChannel};
    auto matmul_type = RankedTensorType::get(
        matmul_shape, module::getElementType(convOp.getOutput()));
    rewriter.setInsertionPointAfter(reshapeR_op);
    // right_transpose
    attrs.push_back(
        rewriter.getNamedAttr("right_transpose", rewriter.getBoolAttr(true)));
    // do_relu
    attrs.push_back(rewriter.getNamedAttr("do_relu", convOp.getDoReluAttr()));
    // relu_limit
    attrs.push_back(
        rewriter.getNamedAttr("relu_limit", convOp.getReluLimitAttr()));
    // kernel_zp
    attrs.push_back(
        rewriter.getNamedAttr("right_zp", convOp.getKernelZpAttr()));
    // quant mode
    attrs.push_back(
        rewriter.getNamedAttr("quant_mode", convOp.getQuantModeAttr()));
    // round_mode
    attrs.push_back(
        rewriter.getNamedAttr("round_mode", convOp.getRoundModeAttr()));

    auto matmul_op = rewriter.create<tpu::MatMulOp>(
        matmul_loc, matmul_type,
        ValueRange{reshapeL_op.getOutput(), reshapeR_op.getOutput(), bias, none,
                   none},
        attrs);
    // reshape output
    std::vector<int64_t> reshape_matmul_shape = {batchSize, outChannel, 1, 1};
    auto reshape_matmul_type = RankedTensorType::get(
        reshape_matmul_shape, module::getElementType(matmul_op.getOutput()));
    rewriter.setInsertionPointAfter(matmul_op);
    auto reshape_matmul_op =
        rewriter.create<tpu::ReshapeOp>(convOp.getLoc(), reshape_matmul_type,
                                        ValueRange{matmul_op.getOutput()});
    // rewrite
    rewriter.replaceAllUsesWith(convOp.getOutput(),
                                reshape_matmul_op.getOutput());
    // rewriter.replaceAllUsesExcept(convOp.getOutput(),
    // reshape_matmul_op.getOutput(), reshape_matmul_op);
    rewriter.eraseOp(convOp);
    return success();
  }
};

class DeconvPadPattern : public OpRewriterPatternEx<tpu::DeconvOp> {
public:
  // using OpRewriterPatternEx::OpRewriterPatternEx;
  DeconvPadPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::DeconvOp>(context, "DeconvPadPattern",
                                           benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::DeconvOp op,
                                    PatternRewriter &rewriter) const override {
    if (module::isCV184X())
      return failure();
    auto in_shape = module::getShape(op.getInput());
    int dims = in_shape.size() - 2;
    int conv_padding_h_top = 0, conv_padding_w_left = 0;
    int conv_padding_h_bottom = 0, conv_padding_w_right = 0;
    int conv_insert_zero_x = 0, conv_insert_zero_y = 0;
    deconv_attr_t attrs = op.parseParam();
    conv_padding_h_top = attrs.kh - 1 - attrs.pad_h;
    conv_padding_w_left = attrs.kw - 1 - attrs.pad_w;
    conv_padding_h_bottom = attrs.kh - 1 - attrs.pad_h_after;
    conv_padding_w_right = attrs.kw - 1 - attrs.pad_w_after;
    auto output_shape_pad = llvm::SmallVector<int64_t>(in_shape);
    llvm::SmallVector<int64_t> pad_paddings(in_shape.size() * 2, 0);
    std::vector<int64_t> insert_zeros;
    if (dims == 3) {
      // to do convtranspose3d
      return failure();
    } else if (dims == 2) { // for convtranspose2d
      if (conv_padding_h_top > 15 || conv_padding_h_bottom > 15 ||
          conv_padding_w_left > 15 || conv_padding_w_right > 15) {
        attrs.oh = attrs.ih + conv_padding_h_top + conv_padding_h_bottom;
        attrs.ow = attrs.iw + conv_padding_w_left + conv_padding_w_right;
        if (attrs.sh > 1) {
          conv_insert_zero_y = attrs.sh - 1;
          attrs.oh = attrs.oh + conv_insert_zero_y * (attrs.ih - 1);
        }
        if (attrs.sw > 1) {
          conv_insert_zero_x = attrs.sw - 1;
          attrs.ow = attrs.ow + conv_insert_zero_x * (attrs.iw - 1);
        }
        output_shape_pad[2] = attrs.oh;
        output_shape_pad[3] = attrs.ow;
        pad_paddings[2] = conv_padding_h_top;
        pad_paddings[3] = conv_padding_w_left;
        pad_paddings[6] = conv_padding_h_bottom;
        pad_paddings[7] = conv_padding_w_right;
        insert_zeros.emplace_back(conv_insert_zero_y);
        insert_zeros.emplace_back(conv_insert_zero_x);
      } else {
        return failure();
      }
    } else if (dims == 1) { // convtranspose1d
      if (conv_padding_h_top > 15 || conv_padding_h_bottom > 15) {
        attrs.oh = attrs.ih + conv_padding_h_top + conv_padding_h_bottom;
        if (attrs.sh > 1) {
          conv_insert_zero_y = attrs.sh - 1;
          attrs.oh = attrs.oh + conv_insert_zero_y * (attrs.ih - 1);
        }
        output_shape_pad[2] = attrs.oh;
        pad_paddings[2] = conv_padding_h_top;
        pad_paddings[5] = conv_padding_h_bottom;
        insert_zeros.emplace_back(conv_insert_zero_y);
      } else {
        return failure();
      }
    } else {
      return failure();
    }
    auto output_name = module::getName(op.getInput());
    auto input_ele_type = module::getElementType(op.getInput());
    std::string name_pad = output_name.str() + "_pad";
    auto loc_pad = NameLoc::get(rewriter.getStringAttr(name_pad));
    std::vector<Value> operands_pad;
    operands_pad.push_back(op.getInput());
    operands_pad.push_back(module::getNoneOp(op));
    operands_pad.push_back(module::getNoneOp(op));
    operands_pad.push_back(module::getNoneOp(op));
    operands_pad.push_back(module::getNoneOp(op));
    std::vector<NamedAttribute> attrs_pad;
    attrs_pad.push_back(rewriter.getNamedAttr(
        "paddings", rewriter.getI64ArrayAttr(pad_paddings)));
    attrs_pad.push_back(rewriter.getNamedAttr(
        "mode",
        tpu::PaddingModeAttr::get(getContext(), tpu::PaddingMode::constant)));
    attrs_pad.push_back(
        rewriter.getNamedAttr("with_insert_zero", rewriter.getBoolAttr(true)));
    attrs_pad.push_back(rewriter.getNamedAttr(
        "insert_zeros", rewriter.getI64ArrayAttr(insert_zeros)));
    auto op_pad = rewriter.create<tpu::PadOp>(
        loc_pad, RankedTensorType::get(output_shape_pad, input_ele_type),
        operands_pad, attrs_pad);
    std::vector<NamedAttribute> conv_attrs;
    int size = op->getAttrs().size();
    std::cout << size;
    conv_attrs.push_back(
        rewriter.getNamedAttr("kernel_shape", op.getKernelShapeAttr()));
    conv_attrs.emplace_back(
        rewriter.getNamedAttr("strides", rewriter.getI64ArrayAttr({1, 1})));
    conv_attrs.emplace_back(
        rewriter.getNamedAttr("pads", rewriter.getI64ArrayAttr({0, 0, 0, 0})));
    conv_attrs.push_back(rewriter.getNamedAttr("group", op.getGroupAttr()));
    conv_attrs.push_back(
        rewriter.getNamedAttr("dilations", op.getDilationsAttr()));
    conv_attrs.emplace_back(
        rewriter.getNamedAttr("inserts", rewriter.getI64ArrayAttr({0, 0})));
    conv_attrs.emplace_back(
        rewriter.getNamedAttr("do_kernel_rotate", rewriter.getBoolAttr(true)));
    // conv_attrs.emplace_back(rewriter.getNamedAttr("output_padding",rewriter.getI64ArrayAttr({0,
    // 0})));
    conv_attrs.push_back(rewriter.getNamedAttr("do_relu", op.getDoReluAttr()));
    conv_attrs.push_back(
        rewriter.getNamedAttr("relu_limit", op.getReluLimitAttr()));
    bool with_bias = !module::isNone(op.getBias());
    conv_attrs.push_back(
        rewriter.getNamedAttr("with_bias", rewriter.getBoolAttr(with_bias)));
    conv_attrs.push_back(
        rewriter.getNamedAttr("quant_mode", op.getQuantModeAttr()));

    auto s_op = rewriter.create<tpu::Conv2DOp>(
        op->getLoc(), op.getOutput().getType(),
        ValueRange{op_pad, op.getFilter(), op.getBias()}, conv_attrs);

    op.replaceAllUsesWith(s_op.getOutput());
    rewriter.eraseOp(op);
    return success();
  }
};

// uses Lut to calculate EXP(quant(x))
// cast -> softmax -> cast ---> Quantized softmax ->  cast
class QuantizedSoftmaxPattern : public OpRewriterPatternEx<tpu::SoftmaxOp> {
public:
  QuantizedSoftmaxPattern(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::SoftmaxOp>(context, "QuantizedSoftmaxPattern",
                                            benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::SoftmaxOp op,
                                    PatternRewriter &rewriter) const override {
    if (op.getLog()) {
      return failure();
    }
    if (!op.getInput().getDefiningOp() ||
        !isa<tpu::CastOp>(op.getInput().getDefiningOp()) ||
        !module::isUniformQuantized(
            op.getInput().getDefiningOp()->getOperand(0))) {
      return failure();
    }
    if (!op.getOutput().hasOneUse() ||
        !isa<tpu::CastOp>(*op.getOutput().user_begin())) {
      return failure();
    }
    auto input_shape = module::getShape(op.getInput());
    if (input_shape.size() != 4 || op.getAxis() != 2 && op.getAxis() != 3) {
      return failure();
    }
    // NOTE: here is a TEMPORARY solution, because
    // hdim-is-batch-pattern must be applied before this pattern,
    if (input_shape[1] < input_shape[2]) {
      return failure();
    }
    if (input_shape[op.getAxis()] > 10000) {
      return failure(); // avoid FP16 overflow
    }
    // NOTE: above is the TEMPORARY solution.
    if (!module::isAsymmetric()) {
      return failure();
    }
    // Rewrite:
    auto pre_cast_op = dyn_cast<tpu::CastOp>(op.getInput().getDefiningOp());
    auto beta_v = op.getBeta().convertToDouble();
    rewriter.setInsertionPointAfter(pre_cast_op);

    // ReduceMax:
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr(
        "axes", rewriter.getI64ArrayAttr({op.getAxis()})));
    attrs.push_back(
        rewriter.getNamedAttr("keepdims", rewriter.getBoolAttr(true)));
    attrs.push_back(
        rewriter.getNamedAttr("mode", rewriter.getStringAttr("ReduceMax")));
    std::vector<int64_t> reduced_shape = input_shape;
    reduced_shape[op.getAxis()] = 1;
    auto noneOp = module::getNoneOp(op);
    auto reduceMaxOp = rewriter.create<tpu::ReduceOp>(
        NameLoc::get(rewriter.getStringAttr(
            module::getName(pre_cast_op.getInput()).str() + "_reduceMax")),
        module::getTypeLike(pre_cast_op.getInput(), reduced_shape),
        ValueRange{pre_cast_op.getInput(), noneOp, noneOp}, attrs);

    // BinaryShiftOp:
    attrs.clear();
    attrs.push_back(
        rewriter.getNamedAttr("mode", rewriter.getStringAttr("Sub")));
    attrs.push_back(
        rewriter.getNamedAttr("shift", rewriter.getSI32IntegerAttr(0)));
    auto binary_shiftOp = rewriter.create<tpu::BinaryShiftOp>(
        NameLoc::get(rewriter.getStringAttr(
            module::getName(reduceMaxOp, 0).str() + "_binaryShift")),
        module::getTypeLike(pre_cast_op.getInput(), input_shape),
        ValueRange{pre_cast_op.getInput(), reduceMaxOp.getOutput()}, attrs);

    // LutOp:
    auto table = create_lookup_table_fp16(
        binary_shiftOp.getOutput(),
        [&beta_v](double x) { return std::exp(x * beta_v); });
    auto lutOp = rewriter.create<tpu::LutOp>(
        NameLoc::get(rewriter.getStringAttr(
            module::getName(binary_shiftOp, 0).str() + "_lut")),
        RankedTensorType::get(input_shape, rewriter.getF16Type()),
        ValueRange{binary_shiftOp.getOutput(), table});

    // ReduceSum:
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr(
        "axes", rewriter.getI64ArrayAttr({op.getAxis()})));
    attrs.push_back(
        rewriter.getNamedAttr("keepdims", rewriter.getBoolAttr(true)));
    attrs.push_back(
        rewriter.getNamedAttr("mode", rewriter.getStringAttr("ReduceSum")));
    auto reduceSumOp = rewriter.create<tpu::ReduceOp>(
        NameLoc::get(rewriter.getStringAttr(module::getName(lutOp, 0).str() +
                                            "_reduceSum")),
        module::getTypeLike(lutOp.getOutput(), reduced_shape),
        ValueRange{lutOp.getOutput(), noneOp, noneOp}, attrs);

    // ReciprocalOp:
    mlir::Value reciprocal_expsum;
    if (module::getChip() == module::Chip::BM1684X) {
      // Cast to F32 before reciprocal
      auto castToF32Op = rewriter.create<tpu::CastOp>(
          NameLoc::get(rewriter.getStringAttr(
              module::getName(reduceSumOp, 0).str() + "_toF32")),
          RankedTensorType::get(reduced_shape, rewriter.getF32Type()),
          ValueRange{reduceSumOp.getOutput()});

      // Reciprocal in F32
      auto reciprocalOp = rewriter.create<tpu::ReciprocalOp>(
          NameLoc::get(rewriter.getStringAttr(
              module::getName(castToF32Op, 0).str() + "_reciprocal")),
          RankedTensorType::get(reduced_shape, rewriter.getF32Type()),
          ValueRange{castToF32Op.getOutput()});
      reciprocalOp.setConstVal(APFloat(1.0));

      // Cast back to original type
      auto castBackOp = rewriter.create<tpu::CastOp>(
          NameLoc::get(rewriter.getStringAttr(
              module::getName(reciprocalOp, 0).str() + "_toF16")),
          module::getTypeLike(lutOp.getOutput(), reduced_shape),
          ValueRange{reciprocalOp.getOutput()});
      reciprocal_expsum = castBackOp.getOutput();
    } else {
      auto reciprocalOp = rewriter.create<tpu::ReciprocalOp>(
          NameLoc::get(rewriter.getStringAttr(
              module::getName(reduceSumOp, 0).str() + "_reciprocal")),
          module::getTypeLike(lutOp.getOutput(), reduced_shape),
          ValueRange{reduceSumOp.getOutput()});
      reciprocalOp.setConstVal(APFloat(1.0));
      reciprocal_expsum = reciprocalOp.getOutput();
    }

    // MulOp:
    rewriter.replaceOpWithNewOp<tpu::MulOp>(
        op, module::getTypeLike(lutOp.getOutput(), input_shape),
        ValueRange{lutOp.getOutput(), reciprocal_expsum});
    return success();
  }
};

struct GridSampleInDeformableAttnFusionPattern
    : public OpRewriterPatternEx<tpu::ReduceOp> {

  GridSampleInDeformableAttnFusionPattern(mlir::MLIRContext *context,
                                          int benifit)
      : OpRewriterPatternEx<tpu::ReduceOp>(
            context, "GridSampleInDeformableAttnFusionPattern", benifit) {}

  LogicalResult matchAndRewriteImpl(tpu::ReduceOp op,
                                    PatternRewriter &rewriter) const override {
    // Fused backend_api_grid_sample_in_deformable_attn is not correct on
    // cv84x6 yet; keep decomposed GridSampler path for that chip.
    if (module::isCV84X6())
      return failure();
    if (!op->hasOneUse())
      return failure();
    if (op.getMode() != "ReduceSum")
      return failure();
    auto inputOp = op.getInput().getDefiningOp();
    if (!isa<tpu::AddOp>(inputOp) && !inputOp->hasOneUse())
      return failure();

    unsigned num_grid_samples = 0;
    SmallVector<Value> gridsampleInputs;
    SmallVector<Value> gridsampleGrids;
    SmallVector<Value> attnWeight; // MulOp another input

    SmallVector<int64_t> input_n;
    SmallVector<int64_t> input_c;
    SmallVector<int64_t> input_h;
    SmallVector<int64_t> input_w;
    int64_t grid_hout;
    int64_t grid_wout;
    int64_t interp_mode;
    int64_t padding_mode;
    bool align_corners;
    Value buffer = nullptr;

    SmallVector<Operation *> worklist;
    worklist.push_back(inputOp);
    bool modesCollected = false;
    while (!worklist.empty()) {
      auto currentOp = worklist.pop_back_val();
      if (!isa<tpu::AddOp>(currentOp) || !currentOp->hasOneUse()) {
        return failure();
      }
      for (auto operand : currentOp->getOperands()) {
        auto defOp = operand.getDefiningOp();
        if (!defOp)
          continue;
        if (isa<tpu::MulOp>(defOp) && defOp->hasOneUse()) {
          bool foundGridsample = false;
          Value MulInput;
          for (auto mulOperand : defOp->getOperands()) {
            auto mulDefOp = mulOperand.getDefiningOp();
            if (mulDefOp && isa<tpu::GridSamplerOp>(mulDefOp)) {
              auto gridSampleOp = cast<tpu::GridSamplerOp>(mulDefOp);
              auto inputType = gridSampleOp.getInput()
                                   .getType()
                                   .dyn_cast<RankedTensorType>();
              auto input_dims = inputType.getRank();
              // only support dim=4 and bilinear
              if (input_dims != 4 || gridSampleOp.getMode() != 0)
                return failure();
              gridsampleInputs.push_back(gridSampleOp.getInput());
              auto grid_input = gridSampleOp->getOperand(1);
              auto permuteOp =
                  dyn_cast<tpu::PermuteOp>(grid_input.getDefiningOp());
              if (!permuteOp)
                return failure();
              gridsampleGrids.push_back(permuteOp.getInput());
              auto input_shapes = inputType.getShape();
              input_n.push_back(input_shapes[0]);
              input_c.push_back(input_shapes[1]);
              input_h.push_back(input_shapes[2]);
              input_w.push_back(input_shapes[3]);
              if (!modesCollected) {
                buffer = module::getNoneOp(gridSampleOp);
                auto gridType = gridSampleOp.getGrid()
                                    .getType()
                                    .dyn_cast<RankedTensorType>();
                grid_hout = gridType.getShape()[1];
                grid_wout = gridType.getShape()[2];
                interp_mode = gridSampleOp.getMode();
                padding_mode = gridSampleOp.getPaddingMode();
                align_corners = gridSampleOp.getAlignCorners();
                modesCollected = true;
              } else {
                if (gridSampleOp.getMode() != interp_mode ||
                    gridSampleOp.getPaddingMode() != padding_mode ||
                    gridSampleOp.getAlignCorners() != align_corners) {
                  return failure();
                }
              }
              foundGridsample = true;
              num_grid_samples++;
              // only support num_grid_samples <= 5
              if (num_grid_samples > 5) {
                return failure();
              }
            } else {
              MulInput = mulOperand;
            }
          }
          if (!foundGridsample) {
            return failure();
          }
          attnWeight.push_back(MulInput);
        } else if (isa<tpu::AddOp>(defOp) && defOp->hasOneUse()) {
          worklist.push_back(defOp);
        } else {
          return failure();
        }
      }
    }
    rewriter.setInsertionPointAfter(op);
    auto new_op = rewriter.create<tpu::GridSampleInDeformableAttnOp>(
        op.getLoc(), op.getOutput().getType(), gridsampleInputs,
        gridsampleGrids, attnWeight,
        rewriter.getI64IntegerAttr(num_grid_samples),
        rewriter.getI64IntegerAttr(4), rewriter.getI64ArrayAttr(input_n),
        rewriter.getI64ArrayAttr(input_c),
        rewriter.getI64ArrayAttr({0, 0, 0, 0, 0}),
        rewriter.getI64ArrayAttr(input_h), rewriter.getI64ArrayAttr(input_w),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(grid_hout),
        rewriter.getI64IntegerAttr(grid_wout),
        rewriter.getI64IntegerAttr(interp_mode),
        rewriter.getI64IntegerAttr(padding_mode),
        rewriter.getBoolAttr(align_corners), buffer);

    op.replaceAllUsesWith(new_op.getOperation());
    rewriter.eraseOp(op);
    return success();
  }
};

// To allow upsample to access the local layer at any segmentation
// point, the coordinate data is encoded as weights for processing.
class UpsampleAddWeightPattern : public OpRewriterPatternEx<tpu::UpsampleOp> {
public:
  UpsampleAddWeightPattern(mlir::MLIRContext *context, int benifit)
      : OpRewriterPatternEx<tpu::UpsampleOp>(
            context, "UpsampleAddWeightPattern", benifit) {}
  LogicalResult matchAndRewriteImpl(tpu::UpsampleOp op,
                                    PatternRewriter &rewriter) const override {

    if (!module::isBM1684XFamily() && !module::isCV84X6()) {
      return failure();
    }
    auto input = op.getInput();
    auto input_type = input.getType().cast<RankedTensorType>();
    auto dims = input_type.getShape();
    if (dims.size() != 4)
      return failure();

    int64_t H_in = dims[2];
    int64_t W_in = dims[3];
    int64_t scale_h = op.getScaleH();
    float scale_factor = static_cast<float>(scale_h);
    int64_t H_out = static_cast<int>(std::floor(H_in * scale_factor));
    int64_t W_out = static_cast<int>(std::floor(W_in * scale_factor));

    std::vector<uint16_t> idx_data(H_out * W_out * 2);
    for (int64_t h = 0; h < H_out; ++h) {
      int64_t src_h = std::min<int64_t>(std::floor(h / scale_factor), H_in - 1);
      for (int64_t w = 0; w < W_out; ++w) {
        int64_t src_w =
            std::min<int64_t>(std::floor(w / scale_factor), W_in - 1);
        size_t c = h * W_out + w;
        idx_data[c * 2 + 0] = static_cast<uint16_t>(src_h);
        idx_data[c * 2 + 1] = static_cast<uint16_t>(src_w);
      }
    }
    SmallVector<int64_t> weight_shape{1, H_out * W_out, 1, 2};
    auto elem_type = rewriter.getIntegerType(16);
    auto weight_type = RankedTensorType::get(weight_shape, elem_type);
    auto weight_op =
        top::WeightOp::create<uint16_t>(op, "indices", idx_data, weight_type);
    op->setOperand(1, weight_op);
    return success();
  }
};

class A16MatMulToMatMul : public OpRewriterPatternEx<tpu::A16MatMulOp> {
public:
  A16MatMulToMatMul(mlir::MLIRContext *context, int benefit)
      : OpRewriterPatternEx<tpu::A16MatMulOp>(context, "A16MatMulToMatMul",
                                              benefit) {}

  LogicalResult matchAndRewriteImpl(tpu::A16MatMulOp op,
                                    PatternRewriter &rewriter) const override {
    auto weight_op = op.getWeight().getDefiningOp<top::WeightOp>();
    if (!weight_op) {
      return failure();
    }
    auto scale_op = op.getScale().getDefiningOp<top::WeightOp>();
    if (!scale_op) {
      return failure();
    }
    auto scale_shape = module::getShape(scale_op.getResult());
    int N = scale_shape[0];
    if (N % backend::Arch::NPU_NUM == 0) {
      return failure();
    }

    auto input_value = op.getInput();
    auto ele_type = module::getElementType(input_value);
    if (!ele_type.isF16() && !ele_type.isBF16()) {
      return failure();
    }

    auto bitwidth = op.getWeightBits();
    auto w_transpose = op.getWTranspose();
    auto sign = op.getSign();
    auto q_group_size = op.getQGroupSize();

    // Read scale as float
    auto scale_data = scale_op.read_as_float();

    // Read zp as float
    std::shared_ptr<std::vector<float>> zp_data;
    auto zp_op = op.getZp().getDefiningOp<top::WeightOp>();
    if (zp_op) {
      auto zpDtype = module::getStorageType(zp_op.getResult());
      if (zpDtype.isInteger(8)) {
        auto zp_u8 = zp_op.read<uint8_t>();
        zp_data = std::make_shared<std::vector<float>>(zp_u8->size());
        for (size_t i = 0; i < zp_u8->size(); i++) {
          zp_data->at(i) = static_cast<float>(zp_u8->at(i));
        }
      } else {
        zp_data = zp_op.read_as_float();
      }
    }

    // Read quantized weight
    auto weight_shape = weight_op.getType().cast<RankedTensorType>().getShape();
    int64_t row = weight_shape[0];
    int64_t stored_col = weight_shape[1];
    int64_t col = (bitwidth == 4) ? stored_col * 2 : stored_col;

    auto weight_u8 = weight_op.read<uint8_t>();

    // Dequantize weight to float32
    int64_t total = row * col;
    auto dequant_weight = std::make_shared<std::vector<float>>(total, 0.0f);

    if (q_group_size > 0) {
      int actual_group_size = (q_group_size == -1) ? col : q_group_size;
      for (int64_t i = 0; i < total; i++) {
        int quant_idx = i / actual_group_size;
        float s = scale_data->at(quant_idx);
        float z = zp_data ? zp_data->at(quant_idx) : 0.0f;
        float qval;
        if (bitwidth == 8) {
          qval = static_cast<float>(weight_u8->at(i));
        } else {
          int packed_idx = i / 2;
          if (i % 2 == 0) {
            qval = static_cast<float>(weight_u8->at(packed_idx) & 0x0F);
          } else {
            qval = static_cast<float>((weight_u8->at(packed_idx) >> 4) & 0x0F);
          }
        }
        dequant_weight->at(i) = (qval - z) * s;
      }
    } else {
      // Per-channel: scale/zp indexed by row
      for (int64_t r = 0; r < row; r++) {
        float s = scale_data->at(r);
        float z = zp_data ? zp_data->at(r) : 0.0f;
        for (int64_t c = 0; c < col; c++) {
          int64_t i = r * col + c;
          float qval;
          if (bitwidth == 8) {
            if (sign) {
              qval = static_cast<float>(
                  reinterpret_cast<const int8_t *>(weight_u8->data())[i]);
            } else {
              qval = static_cast<float>(weight_u8->at(i));
            }
          } else {
            int packed_idx = r * stored_col + c / 2;
            if (c % 2 == 0) {
              qval = static_cast<float>(weight_u8->at(packed_idx) & 0x0F);
            } else {
              qval =
                  static_cast<float>((weight_u8->at(packed_idx) >> 4) & 0x0F);
            }
          }
          dequant_weight->at(i) = (qval - z) * s;
        }
      }
    }

    // If weight was transposed during quantization, transpose back: [N,K] ->
    // [K,N]
    std::shared_ptr<std::vector<float>> final_weight;
    int64_t out_row, out_col;
    if (w_transpose) {
      out_row = col; // N
      out_col = row; // K
      final_weight = std::make_shared<std::vector<float>>(total);
      for (int64_t i = 0; i < row; i++) {
        for (int64_t j = 0; j < col; j++) {
          final_weight->at(j * row + i) = dequant_weight->at(i * col + j);
        }
      }
    } else {
      out_row = row;
      out_col = col;
      final_weight = dequant_weight;
    }

    // Create F32 weight then convert to F16/BF16
    rewriter.setInsertionPoint(op);
    std::vector<int64_t> new_weight_shape = {out_row, out_col};
    auto f32_type =
        RankedTensorType::get(new_weight_shape, rewriter.getF32Type());
    auto f32_weight_op =
        top::WeightOp::create(op, "dequant", *final_weight, f32_type)
            .getDefiningOp<top::WeightOp>();
    auto new_weight_value = ele_type.isF16() ? f32_weight_op.clone_f16(op)
                                             : f32_weight_op.clone_bf16(op);

    // Handle bias
    auto bias_value = op.getBias();

    // Build operands: input, right, bias, multi, buffer
    std::vector<Value> operands;
    operands.push_back(input_value);
    operands.push_back(new_weight_value);
    if (module::isBM1688()) {
      auto wOp = bias_value.getDefiningOp<top::WeightOp>();
      operands.push_back(wOp.clone_f32(op));
    } else {
      operands.push_back(bias_value);
    }
    operands.push_back(module::getNoneOp(op)); // multi
    operands.push_back(module::getNoneOp(op)); // buffer

    // Build attributes
    std::vector<NamedAttribute> attrs;
    attrs.push_back(
        rewriter.getNamedAttr("right_transpose", rewriter.getBoolAttr(false)));
    attrs.push_back(
        rewriter.getNamedAttr("left_transpose", rewriter.getBoolAttr(false)));
    attrs.push_back(
        rewriter.getNamedAttr("output_transpose", rewriter.getBoolAttr(false)));
    attrs.push_back(
        rewriter.getNamedAttr("hdim_is_batch", rewriter.getBoolAttr(false)));
    attrs.push_back(
        rewriter.getNamedAttr("keep_dims", rewriter.getBoolAttr(true)));
    attrs.push_back(
        rewriter.getNamedAttr("do_relu", rewriter.getBoolAttr(false)));
    attrs.push_back(
        rewriter.getNamedAttr("relu_limit", rewriter.getF64FloatAttr(-1.0)));

    rewriter.replaceOpWithNewOp<tpu::MatMulOp>(op, op.getOutput().getType(),
                                               operands, attrs);
    return success();
  }
};

namespace tpu {
using namespace bm1684x;
void populateOptimizeBM1684XPatterns(RewritePatternSet *patterns,
                                     const std::vector<RewriterRule> &rules) {
  auto ctx = patterns->getContext();
  patterns->add<FuseLutLutPattern, FuseLutCastPattern>(ctx, 10);
  patterns->add<MatMulRequantIntFusion>(ctx, 10);
  patterns->add<LargePadConvPattern, ConvToMatMulPattern>(ctx, 9);
  // clang-format off
  patterns->add<MatMulHdimBatchPattern,
                MatMulRemoveReshapePattern,
                MatMulLeftReusePattern,
                GroupConv2NormalConv,
                MovePermuteAfterAdd,
                TpuReshapeReorderPattern,
                PermuteAddWeightReorderPattern,
                PermuteRopeWeightReorderPattern,
                MaskedFillPermuteMove,
                PermuteFuse,
                PermuteFuse2,
                PermuteFuseBatchedMaskSoftmax,
                MergeBiasAdd5dTo4d,
                HoistCastBeforeViewReshape,
                PermuteFuseAddSoftmax,
                PermuteFuseAddSoftmaxSlice,
                patterns::FuseRepeatPattern<tpu::ReshapeOp>,
                PermuteReshapeFuse,
                ReshapePermuteFuse,
                PermuteReshapeFuse2,
                GatherElementsPattern,
                ScatterElementsPattern,
                PermuteReorderPattern,
                PermutePadSwap,
                FitPermute2Hdim,
                ErasePermuteAroundAdd,
                PermuteMulconstSwap,
                MatMulActiveMatMulPattern,
                RotaryPosEmbPattern,
                ReshapeSliceSqueezePattern,
                NoneZeroFixRowMajor,
                SplitReduceL2Pattern,
                Reduce2AxesPattern,
                SplitMatmulPattern,
                GridSamplerFusePattern,
                CanCutGridSamplerFusePattern,
                GridSampleInDeformableAttnFusionPattern,
                TryInsertTileBinaryPattern<tpu::AddOp>,
                TryInsertTileBinaryPattern<tpu::MulOp>,
                Concat5dto4d,
                EliminateCastBeforeGatherElements,
                ConvMergeRequant,
                // CastGradWeight,
                RemoveReshape,
                MoveReshapeInSubGraphPattern,
                SwapDimMerge,
                MatMulRequantIntFusion,
                WhereBnbwdFusePattern,
                UpsampleAddWeightPattern,
                // ConvMergePattern
                DeconvPadPattern,
                A16MatMulToMatMul
                >(ctx, 8);
  // clang-format on
  patterns->add<TileMatMulHdimBatchPattern>(ctx, 7);
  // patterns->add<SplitQuantizedMLP2Pattern>(ctx, 3);
  patterns->add<SplitQuantizedMLP2Pattern, SelfAttnTileHeadPattern,
                SelfAttnTileHeadPattern2, TileTrVPattern, MatMulTilePattern,
                MatmulTileKPattern, TileLayerNormPattern,
                SliceAttentionChainPattern>(ctx, 3, rules);
  patterns->add<SplitMixedQuantizedMLPPattern>(ctx, 4);
  // Run before MatMulHdimBatchPattern (benefit 8). Once surrounding Permutes
  // are folded, CV84X6 no longer exposes the explicit Q/K layouts needed by
  // the quantized FAttention matcher.
  patterns->add<FuseQuantizedAttentionToFAttentionPattern>(ctx, 9, rules);
  patterns->add<ReshapeQuantizedFfnActivationForLocalPattern>(ctx, 4, rules);
  // patterns->add<MatmulUsePermutePattern>(ctx, 4);
  patterns->add<MultipleSameActivationMatmulMergePattern>(ctx, 3);
  patterns->add<QuantizedSoftmaxPattern>(ctx, 5);
}
} // namespace tpu

} // namespace tpu_mlir

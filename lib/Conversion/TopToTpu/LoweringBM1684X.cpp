//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Conversion/TopToTpu/LoweringBM1684X.h"

namespace tpu_mlir {
namespace bm1684x {

template <typename OpTy>
struct ShapeArithConvert : public OpRewriterPatternEx<OpTy> {
public:
  ShapeArithConvert(mlir::MLIRContext *context)
      : OpRewriterPatternEx<OpTy>(context, "ShapeArithConvert") {}

  LogicalResult matchAndRewriteImpl(OpTy op,
                                    PatternRewriter &rewriter) const override {
    Value out = op.getOutput();
    if (isa<ReturnOp>(op))
      return failure();

    for (uint32_t idx = 0; idx < op.getNumOperands(); idx++) {
      Value opd = op.getOperand(idx);
      auto def_op = opd.getDefiningOp();
      if (!def_op || !def_op->hasTrait<trait::ShapeProducer>())
        return failure();
    }
    // Check whether the next op is d2s, if so, delete the next d2s
    auto users = op->getUsers();
    for (auto i = users.begin(); i != users.end(); ++i) {
      auto user = *i;
      if (!isa<tpu::Device2HostOp>(user)) {
        continue;
      }
      auto next_d2sOp = dyn_cast<tpu::Device2HostOp>(user);
      next_d2sOp.getOutput().replaceAllUsesWith(next_d2sOp.getInput());
      rewriter.eraseOp(next_d2sOp);
    }

    std::vector<NamedAttribute> attrs;
    std::string op_name = op.getOperationName().str();
    int pos = op_name.find("top.");
    op_name = op_name.erase(pos, 4);
    attrs.emplace_back(
        rewriter.getNamedAttr("type", rewriter.getStringAttr(op_name)));
    for (auto &attr : op->getAttrs()) {
      attrs.push_back(attr);
    }
    rewriter.replaceOpWithNewOp<tpu::ShapeArithOp>(op, out.getType(),
                                                   op.getOperands(), attrs);
    return success();
  }
  bool shouldPrint(OpTy opTy) const override { return false; }
};

void populateTopCfOpToTpuConversionPatterns(RewritePatternSet &patterns,
                                            TypeConverter &typeConverter,
                                            MLIRContext *ctx) {
  patterns.insert<IfOpLowering, LoopOpLowering>(typeConverter, ctx);
}

void populateTopShapeToTpuConversionPatterns(RewritePatternSet *patterns) {
  patterns->add<
      // clang-format off
      ShapeTryLowering,
      ConcatTryLowering,
      UnsqueezeTryLowering,
      SqueezeTryLowering,
      SliceTryLowering,
      MinConstTryLowering,
      MaxConstTryLowering,
      CompareConstTryLowering,
      MulTryLowering,
      DivTryLowering,
      AddTryLowering,
      SubTryLowering,
      AddConstTryLowering,
      SubConstTryLowering,
      MulConstTryLowering,
      DivConstTryLowering,
      ReduceTryLowering,
      ClipTryLowering,
      PowTryLowering,
      PermuteTryLowering,
      ReshapeTryLowering,
      TileTryLowering,
      ScatterElementsTryLowering,
      ReverseTryLowering,
      CastTryLowering
      // clang-format on
      >(patterns->getContext());
  // TODO: GT LT GE LE MIN MAX SQRT ...
  patterns->add<ShapeArithConvert<top::AddOp>, ShapeArithConvert<top::SubOp>,
                ShapeArithConvert<top::MulOp>, ShapeArithConvert<top::DivOp>>(
      patterns->getContext());
}

void populateTopIntToTpuConversionPatterns(RewritePatternSet *patterns) {
  patterns->add<
      // clang-format off
      CastIntLowering,
      AddIntLowering,
      MulConstIntLowering
      // clang-format on
      >(patterns->getContext());
}

void populateTopToTpuConversionPatterns(RewritePatternSet *patterns) {
  patterns->add<
      // clang-format off
      AbsLowering,
      AddLowering,
      ArccosLowering,
      ArctanhLowering,
      ArgLowering,
      AddConstLowering,
      AvgPoolLowering,
      CastLowering,
      CeilLowering,
      ChunkGatedDeltaRuleLowering,
      RecurrentGatedDeltaRuleLowering,
      ConcatSliceLowering,
      ClipLowering,
      ConcatLowering,
      ConstantFillLowering,
      ConvLowering,
      CorrelationLowering,
      ConcatVolumeLowering,
      CosLowering,
      CoshLowering,
      CustomLowering,
      CumSumLowering,
      C2CAllReduceLowering,
      C2CBroadcastLowering,
      DeconvLowering,
      DeformConv2DLowering,
      DepackRawLowering,
      DtypeCastLowering,
      Depth2SpaceLowering,
      DivLowering,
      EluLowering,
      ExpLowering,
      FAttentionLowering,
      FAttentionLseLowering,
      FlexAttentionLowering,
      FloorLowering,
      GatherLowering,
      GatherElementsLowering,
      GridSamplerLowering,
      GRULowering,
      GELULowering,
      IndexPutLowering,
      LeakyReluLowering,
      LogLowering,
      LogBLowering,
      LRNLowering,
      LSTMLowering,
      LutLowering,
      MatMulLowering,
      A16MatMulLowering,
      Fp8MatMulLowering,
      DynBqMm2Fp4Lowering,
      A16GatherLowering,
      MaxLowering,
      MaxConstLowering,
      MaxPoolLowering,
      MaxPoolWithMaskLowering,
      MaxUnpoolLowering,
      MinLowering,
      MinConstLowering,
      MishLowering,
      Mmap2RgbmapLowering,
      ModLowering,
      MulLowering,
      MulConstLowering,
      NonZeroLowering,
      PadLowering,
      PermuteLowering,
      PReluLowering,
      PreprocessLowering,
      PowLowering,
      Pow2Lowering,
      Pow3Lowering,
      ReciprocalLowering,
      ReluLowering,
      RemainderLowering,
      ReshapeLowering,
      RoiAlignLowering,
      RoiExtractorLowering,
      RoundLowering,
      ScaleLowering,
      ScaleLutLowering,
      ScatterElementsLowering,
      ScatterNDLowering,
      SinLowering,
      SinhLowering,
      SigmoidLowering,
      SignLowering,
      SiLULowering,
      SliceLowering,
      SoftmaxLowering,
      SoftplusLowering,
      SoftsignLowering,
      SortLowering,
      SwapChannelLowering,
      SwishLowering,
      TileLowering,
      UnsqueezeLowering,
      UpsampleLowering,
      InterpLowering,
      StridedSliceLowering,
      ReduceLowering,
      PackLowering,
      SubLowering,
      SubConstLowering,
      SqrtLowering,
      SqueezeLowering,
      SwapDimInnerLowering,
      InsertLowering,
      WhereLowering,
      MaskedFillLowering,
      CompareLowering,
      CompareConstLowering,
      ErfLowering,
      HardSigmoidLowering,
      HardSwishLowering,
      LayerNormLowering,
      SelectiveScanLowering,
      TanLowering,
      TanhLowering,
      TopKLowering,
      AttentionLowering,
      ReverseLowering,
      PixelNormLowering,
      YoloDetectionLowering,
      InstanceNormLowering,
      GroupNormLowering,
      DetectionOutputLowering,
      ShuffleChannelLowering,
      NmsLowering,
      RMSNormLowering,
      LayerNormTrainLowering,
      LayerNormBwdLowering,
      BatchNormTrainLowering,
      BatchNormBwdLowering,
      EmbDenseBwdLowering,
      SoftmaxBwdLowering,
      WeightReorderLowering,
      RandnLikeLowering,
      RangeLowering,
      ConvBwdWeightLowering,
      GatherNDLowering,
      TriluLowering,
      RequantIntLowering,
      DequantIntLowering,
      CopyLowering,
      RsqrtLowering,
      RequantFpLowering,
      BinaryShiftLowering,
      BinaryConstShiftLowering,
      MeanRstdLowering,
	    GroupNormTrainLowering,
      Yuv2rgbFormulaLowering,
	    LogicalAndLowering,
      MeanStdScaleLowering,
      ConvbwdLowering,
      MaskRCNNRPNGetBboxesLowering,
      MaskRCNNBboxPoolerLowering,
      MaskRCNNGetBboxBLowering,
      MaskRCNNMaskPoolerLowering,
      RopeLowering,
      MaxPoolingIndicesBwdLowering,
      MlpLowering
      // clang-format on
      >(patterns->getContext());
}
} // namespace bm1684x
} // namespace tpu_mlir

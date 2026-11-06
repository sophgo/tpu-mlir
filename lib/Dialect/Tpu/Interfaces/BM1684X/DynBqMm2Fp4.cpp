//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Support/DynBqMm2Fp4.h"
#include "tpu_mlir/Dialect/Tpu/Transforms/Codegen/Dynamic/DynamicLayer.hpp"

using namespace tpu_mlir::backend;

namespace {

// BQ_MM2_NT_FP4 only exists on bm1684x2, whose toolchain chip string is
// cv84x6. Every other chip in the bm168x/bm1690 families reaches this
// codegen through the shared bm168x dispatch but has no kernel - the
// PplBackend .pl compiles to a no-op stub there - so reject it loudly rather
// than emit a layer that does nothing.
void assert_chip(Operation *op) {
  if (!module::isCV84X6()) {
    UNREACHABLE_OP("dyn_bq_mm2_fp4 needs the BQ_MM2_NT_FP4 instruction, which "
                   "only cv84x6 (bm1684x2) has",
                   op);
  }
}

dyn_bq_mm2_fp4_spec_t spec_of(tpu::DynBqMm2Fp4Op op) {
  dyn_bq_mm2_fp4_spec_t spec;
  memset(&spec, 0, sizeof(spec));
  spec.block = (int)op.getBlockSize();
  spec.ktile = (int)op.getKtile();
  spec.global_x_scale = op.getGlobalXScale().convertToFloat();
  spec.global_w_scale = op.getGlobalWScale().convertToFloat();
  // The host api picks the kernel variant from this, not from the tensor spec:
  // both scale families are carried as uint8 bytes, and the dynamic IR has no
  // FW_DTYPE for fp8e4m3 anyway.
  spec.scale_dtype = op.getScaleDtype() == "e8m0" ? DTYPE_UINT8 : DTYPE_F8E4M3;
  // bias is the last operand; its dtype selects the kernel variant: fp32 -> 2
  // (fp32 accumulator), the activation dtype bf16/f16 -> 1 (added to the T
  // output tile), none -> 0. It is marshalled as the 4th input address.
  auto bias = op.getBias();
  if (module::isNone(bias)) {
    spec.bias_dtype = 0;
  } else {
    auto et = bias.getType().cast<RankedTensorType>().getElementType();
    spec.bias_dtype = et.isF32() ? 2 : 1;
  }
  return spec;
}

} // namespace

// =========================================
// GlobalGenInterface
// =========================================

void tpu::DynBqMm2Fp4Op::codegen_global_bm1684x() {
  auto op = getOperation();
  assert_chip(op);
  auto spec = spec_of(*this);
  auto input_spec = BM168x::get_input_spec(op);
  auto output_spec = BM168x::get_output_spec(op);
  BM168x::call_ppl_global_func("api_dyn_bq_mm2_fp4_global", &spec, sizeof(spec),
                               input_spec->data(), output_spec->data());
}

int64_t tpu::DynBqMm2Fp4Op::get_fw_type_bm1684x() {
  return PPL_FW_DYN_BQ_MM2_FP4;
}

// ======================================
// Dynamic GlobalGenInterface
// ======================================
int64_t tpu::DynBqMm2Fp4Op::dyn_codegen_global_bm1684x(void *buffer) {
  auto op = getOperation();
  assert_chip(op);
  auto spec = spec_of(*this);
  auto input_spec = BM168x::get_input_spec(op);
  auto output_spec = BM168x::get_output_spec(op);
  // Unlike the sibling PPL apis this is not short-circuited when buffer is
  // null: the api returns the exact payload length it will write, and
  // SubnetIr::write_global_layer_info_buffer_v2 asserts that the two agree.
  return BM168x::call_ppl_dyn_func("api_dyn_dyn_bq_mm2_fp4_global", &spec,
                                   input_spec->data(), output_spec->data(),
                                   buffer);
}

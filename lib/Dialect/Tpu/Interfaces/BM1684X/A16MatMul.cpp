//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Dialect/Tpu/Transforms/Codegen/Dynamic/DynamicLayer.hpp"

using namespace tpu_mlir::backend;

namespace {

// Reject what the W4A16 group dequant instruction cannot encode, here rather
// than in libbackend: the firmware asserts and aborts the process, which
// surfaces as a bare `tpuc-opt --codegen` failure with no op name attached.
//
//  - fp4 block scales have no group dequant variant at all (it reads int4/int8
//    codes). fp4 belongs to tpu::DynBqMm2Fp4, whose BQ_MM2_NT_FP4 instruction
//    has a group base of 16; see the routing in
//    lib/Conversion/TopToTpu/BM1684X/A16MatMul.cpp.
//  - the group size is a two bit field, `opd2_n_str = log2(gsize) - 5`, so only
//    32/64/128/256 exist. NVFP4's block of 16 is unreachable by construction.
void assert_group_dequant_support(tpu::A16MatMulOp op) {
  const auto dq_type = op.getDqType();
  if (dq_type == "F4" || dq_type == "MXF4" || dq_type == "NVF4" ||
      dq_type == "NVF4_UE5M3" || dq_type == "NVF4_FIXONE") {
    UNREACHABLE_OP("the W4A16 group dequant matmul has no fp4 variant; an fp4 "
                   "dq_type must be routed to tpu.DynBqMm2Fp4 (the "
                   "dyn_bq_mm2_fp4 PPL kernel) during TopToTpu",
                   op);
  }
  const int64_t gsize = op.getQGroupSize();
  if (gsize != 0 && gsize != 32 && gsize != 64 && gsize != 128 &&
      gsize != 256) {
    UNREACHABLE_OP(
        "the W4A16 group dequant instruction encodes the group size "
        "in a two bit field, so q_group_size must be 0 (per channel) "
        "or 32/64/128/256",
        op);
  }
}

} // namespace

// =========================================
// GlobalGenInterface
// =========================================

void tpu::A16MatMulOp::codegen_global_bm1684x() {
  assert_group_dequant_support(*this);
  a16_matmul_spec_t spec;
  spec.has_bias = !module::isNone(getBias());
  spec.R_trans = getWTranspose();
  spec.sign = getSign();
  spec.weight_bits = getWeightBits();
  spec.has_zp = !module::isNone(getZp());
  spec.q_group_size = getQGroupSize();
  auto op = getOperation();
  auto input_spec = BM168x::get_input_spec(op);
  auto output_spec = BM168x::get_output_spec(op);
  if (supportMultiCore(*this)) {
    spec.use_multi_core = 1;
  } else {
    spec.use_multi_core = 0;
  }
  BM168x::call_global_func("backend_api_a16_matmul_global", &spec, sizeof(spec),
                           input_spec->data(), output_spec->data());
}

// ======================================
// Dynamic GlobalGenInterface
// ======================================
int64_t tpu::A16MatMulOp::dyn_codegen_global_bm1684x(void *buffer) {
  if (!buffer)
    return sizeof(a16_matmul_spec_t);
  assert_group_dequant_support(*this);
  a16_matmul_spec_t spec;
  memset(&spec, 0, sizeof(a16_matmul_spec_t));
  spec.has_bias = !module::isNone(getBias());
  spec.R_trans = getWTranspose();
  spec.sign = getSign();
  spec.weight_bits = getWeightBits();
  spec.has_zp = !module::isNone(getZp());
  spec.q_group_size = getQGroupSize();
  if (supportMultiCore(*this)) {
    spec.use_multi_core = 1;
  } else {
    spec.use_multi_core = 0;
  }
  return BM168x::dynamic_spec_to_buffer(buffer, spec);
}

int64_t tpu::A16MatMulOp::get_fw_type_bm1684x() { return FW_BMNET_A16_MATMUL; }

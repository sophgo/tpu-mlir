//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Dialect/Tpu/Transforms/Codegen/Dynamic/DynamicLayer.hpp"
#include "tpu_mlir/Support/MathUtils.h"
using namespace tpu_mlir::backend;

// =========================================
// GlobalGenInterface
// =========================================
void tpu::FAttentionOp::codegen_global_bm1684x() {
  auto op = getOperation();
  auto input_spec = BM168x::get_input_spec(op);
  auto output_spec = BM168x::get_output_spec(op);

  flash_attention_global_spec_t param = {0};
  auto &common = param.common;
  common.batch = getBatch();
  common.q_head = getQHead();
  common.kv_head = getKvHead();
  common.mq = getMq();
  common.mk = getMk();
  common.dim = getDim();
  common.scale = getScale().convertToDouble();
  common.hasmask = !module::isNone(getMask());
  common.high_precision = module::isHighPrecision();
  common.keep_dim = getKeepDims();
  common.mask_size = getMaskSize();
  common.quantized_qk = getQuantizedQk();
  common.score_scale_fp16 = getScoreScaleFp16();
  common.qk_output_scale = getQkOutputScale().convertToDouble();
  common.qk_multiplier = getQkMultiplier();
  common.qk_rshift = getQkRshift();
  common.qk_output_zp = getQkOutputZp();
  if (!module::isNone(getBuffer())) {
    // Split-K merge scratch (see FAttentionGlobalBuffer)
    param.buffer_addr = module::getAddress(getBuffer());
  }

  BM168x::call_ppl_global_func("api_fattention_global", &param, sizeof(param),
                               input_spec->data(), output_spec->data());
}

int64_t tpu::FAttentionOp::get_fw_type_bm1684x() {
  if (getQuantizedQk()) {
    // Reuse the high-precision controller slot; it dispatches the INT8 input
    // dtype to qfattention_v1_f16_entry.
    return PPL_FW_FLASH_ATTENTION_HEIGH_PRECISION;
  }
  int mask_size = getMaskSize();
  if (mask_size != 0) {
    return PPL_FW_FATTENTION_PREFILL;
  } else if (module::isHighPrecision()) {
    return PPL_FW_FLASH_ATTENTION_HEIGH_PRECISION;
  } else {
    return PPL_FW_FLASH_ATTENTION;
  }
}

// ======================================
// Dynamic GlobalGenInterface
// ======================================
int64_t tpu::FAttentionOp::dyn_codegen_global_bm1684x(void *buffer) {
  auto op = getOperation();
  auto input_spec = BM168x::get_input_spec(op);
  auto output_spec = BM168x::get_output_spec(op);
  flash_attention_global_spec_t param = {0};
  auto &common = param.common;
  common.high_precision = module::isHighPrecision();
  // These fields select the kernel path inside api_dyn_fattention_global and
  // thus the size of the param struct it produces. They must agree between
  // the size-query call (buffer==nullptr) and the actual write call
  // (buffer!=nullptr), otherwise `expect_len != wrote` in the dynamic IR
  // writer. Set them unconditionally.
  common.hasmask = !module::isNone(getMask());
  common.mask_size = getMaskSize();
  common.batch = getBatch();
  common.q_head = getQHead();
  common.kv_head = getKvHead();
  common.mq = getMq();
  common.mk = getMk();
  common.dim = getDim();
  common.scale = getScale().convertToDouble();
  common.keep_dim = getKeepDims();
  common.quantized_qk = getQuantizedQk();
  common.score_scale_fp16 = getScoreScaleFp16();
  common.qk_output_scale = getQkOutputScale().convertToDouble();
  common.qk_multiplier = getQkMultiplier();
  common.qk_rshift = getQkRshift();
  common.qk_output_zp = getQkOutputZp();
  return BM168x::call_ppl_dyn_func("api_dyn_fattention_global", &param,
                                   input_spec->data(), output_spec->data(),
                                   buffer);
}

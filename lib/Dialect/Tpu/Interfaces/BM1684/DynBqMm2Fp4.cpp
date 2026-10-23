//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Backend/BM168x/BM1684.h"
#include "tpu_mlir/Dialect/Tpu/IR/TpuOps.h"

using namespace tpu_mlir::backend;

void tpu::DynBqMm2Fp4Op::codegen_global_bm1684() {
  llvm_unreachable("dyn_bq_mm2_fp4 needs BQ_MM2_NT_FP4, cv84x6 only");
}

uint32_t tpu::DynBqMm2Fp4Op::dyn_codegen_global_bm1684(void *ir_layer_info) {
  UNREACHABLE_THIS("dyn_bq_mm2_fp4 needs BQ_MM2_NT_FP4, cv84x6 only");
  return 0;
}

int64_t tpu::DynBqMm2Fp4Op::get_fw_type_bm1684() { return -1; }

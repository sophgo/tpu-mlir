//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "dyn_bq_mm2_fp4.c"
#include "ppl_dyn_fw.h"

// Payload layout shared with src/dyn_bq_mm2_fp4.cpp: the variant tag first,
// then the generated api struct at offset 8 so its address fields stay
// aligned.
#define DYN_BQ_MM2_FP4_PAYLOAD_HEADER 8

// global
//
// Firmware side of dyn_bq_mm2_fp4. The host api (src/dyn_bq_mm2_fp4.cpp)
// already picked the kernel variant and the K tile at compile time and baked
// both into the payload, so all that is left here is refreshing the addresses
// and the shapes for this run.
//
// The tiling is *not* recomputed: m_tile/n_tile/wt are derived from
// (M, K, N, block, ktile) inside the kernel, so a runtime shape that grows
// past the compiled one can outgrow LMEM. The compiled shape is the contract,
// exactly as for w8a8_block_matmul.
void dynamic_glb_dyn_bq_mm2_fp4_ctrl(void *ctx, void *param,
                                     global_tensor_spec_t *input_spec,
                                     global_tensor_spec_t *output_spec) {
  // Input spec layout: input_spec[0] = activation (bf16|fp16),
  //                    input_spec[1] = packed fp4 weight, uint8 [N, K/2],
  //                    input_spec[2] = weight block scale [N, K/block],
  //                                    fp8e4m3 or uint8 e8m0.
  // The activation and the weight may carry leading batch dims; the kernel
  // sees {1, M, 1, K}, so M folds every leading dim together. This must stay
  // in step with leading_product() on the host side.
  const int variant = ((int32_t *)param)[0];
  char *api_buf = (char *)param + DYN_BQ_MM2_FP4_PAYLOAD_HEADER;

  int m = 1;
  for (int i = 0; i + 1 < input_spec[0].dims; i++) {
    m *= input_spec[0].shape[i];
  }
  int n = 1;
  for (int i = 0; i + 1 < input_spec[1].dims; i++) {
    n *= input_spec[1].shape[i];
  }
  const int k = input_spec[0].shape[input_spec[0].dims - 1];
  const int cores = tpu_core_num();

  // The output dtype follows the activation, and only the last axis changes.
  output_spec[0].dtype = input_spec[0].dtype;
  output_spec[0].dims = input_spec[0].dims;
  memcpy(output_spec[0].shape, input_spec[0].shape,
         input_spec[0].dims * sizeof(int));
  output_spec[0].shape[input_spec[0].dims - 1] = n;
  int elem_num = 1;
  for (int i = 0; i < output_spec[0].dims; i++) {
    elem_num *= output_spec[0].shape[i];
  }
  output_spec[0].elem_num = elem_num;

  const uint64_t out = output_spec[0].addr;
  const uint64_t x = input_spec[0].addr;
  const uint64_t w = input_spec[1].addr;
  const uint64_t ws = input_spec[2].addr;

// ptr_xq stays null and dump_xq stays 0: the quantized activation is an
// internal LMEM buffer and the op has no debug output.
#define DQFP4_LAUNCH(SUFFIX)                                                   \
  do {                                                                         \
    tpu_kernel_api_dyn_bq_mm2_fp4_##SUFFIX##_t *api =                          \
        (tpu_kernel_api_dyn_bq_mm2_fp4_##SUFFIX##_t *)api_buf;                 \
    api->ptr_out = out;                                                        \
    api->ptr_xq = 0;                                                           \
    api->ptr_x = x;                                                            \
    api->ptr_w = w;                                                            \
    api->ptr_ws = ws;                                                          \
    api->M = m;                                                                \
    api->K = k;                                                                \
    api->N = n;                                                                \
    api->dump_xq = 0;                                                          \
    if (api->core_num > cores) {                                               \
      api->core_num = cores;                                                   \
    }                                                                          \
    dyn_bq_mm2_fp4_##SUFFIX##_entry(api);                                      \
  } while (0)

  // Variant tags, mirroring the enum in src/dyn_bq_mm2_fp4.cpp.
  switch (variant) {
  case 0:
    DQFP4_LAUNCH(bf16);
    break;
  case 1:
    DQFP4_LAUNCH(fp16);
    break;
  case 2:
    DQFP4_LAUNCH(bf16_e8m0);
    break;
  case 3:
    DQFP4_LAUNCH(fp16_e8m0);
    break;
  case 4:
    DQFP4_LAUNCH(bf16_bias);
    break;
  case 5:
    DQFP4_LAUNCH(fp16_bias);
    break;
  case 6:
    DQFP4_LAUNCH(bf16_e8m0_bias);
    break;
  case 7:
    DQFP4_LAUNCH(fp16_e8m0_bias);
    break;
  case 8:
    DQFP4_LAUNCH(bf16_biasf32);
    break;
  case 9:
    DQFP4_LAUNCH(fp16_biasf32);
    break;
  case 10:
    DQFP4_LAUNCH(bf16_e8m0_biasf32);
    break;
  case 11:
    DQFP4_LAUNCH(fp16_e8m0_biasf32);
    break;
  default:
    TPUKERNEL_ERR("%s, invalid dyn_bq_mm2_fp4 variant=%d\n", __func__, variant);
  }
#undef DQFP4_LAUNCH
}

REGISTER_PPL_DYN_OP(PPL_FW_DYN_BQ_MM2_FP4, dynamic_glb_dyn_bq_mm2_fp4_ctrl, 0);
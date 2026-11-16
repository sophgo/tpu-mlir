//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "ppl.h"
#include "ppl_wrapper_func.h"
using namespace ppl;

// Quantized row-buffered Attention.
//
// Q/K and the intermediate Score retain the original INT8 semantics.  A small
// number of query rows and the complete K dimension live in LMEM, so no SxS
// tensor is written to DDR.  block_k is the compile-time capacity for the
// dynamic K dimension; the runtime kvm may be smaller than that capacity.
void quantized_flash_attention_v1(
    fp16 *ptr_out, int8 *ptr_q, int8 *ptr_k, fp16 *ptr_v, int b, int qm,
    int kvm, int q_head, int kv_head, float score_scale, float qk_output_scale,
    int score_scale_fp16, int qk_multiplier, int qk_rshift, int qk_output_zp,
    const int core_num, const int d, const int keep_dim, const int block_m,
    const int block_k, const int block_qh, const int block_kh) {
  if (block_k < kvm)
    return;

  int head_rep = q_head / kv_head;
  int core_index = get_core_index();
  if (core_index >= core_num)
    return;

  int kv_head_per_core = div_up(kv_head, core_num);
  int q_head_per_core = kv_head_per_core * head_rep;
  int q_head_start = core_index * q_head_per_core;
  int q_head_end = min(q_head_start + q_head_per_core, q_head);

  dim4 q_shape = {block_qh, block_m, 1, d};
  dim4 k_shape = {block_kh, block_k, 1, d};
  dim4 qk_shape = {block_qh, block_m, 1, block_k};
  dim4 mi_shape = {block_qh, block_m, 1, 1};
  dim4 acc_shape = {block_qh, block_m, 1, d};

  dim4 q_global_shape = {b, qm, q_head, d};
  dim4 kv_global_shape = {b, kvm, kv_head, d};
  auto q_global_tensor = gtensor<int8>(q_global_shape, GLOBAL, ptr_q);
  auto k_global_tensor = gtensor<int8>(kv_global_shape, GLOBAL, ptr_k);
  auto v_global_tensor = gtensor<fp16>(kv_global_shape, GLOBAL, ptr_v);
  auto out_global_tensor = gtensor<fp16>(q_global_shape, GLOBAL, ptr_out);

  for (int _b = 0; _b < b; ++_b) {
    dim4 q_sub_shape = {1, qm, q_head, d};
    dim4 q_sub_reshape = {qm, q_head, 1, d};
    dim4 kv_sub_shape = {1, kvm, kv_head, d};
    dim4 kv_sub_reshape = {kvm, kv_head, 1, d};
    dim4 batch_offset = {_b, 0, 0, 0};
    auto q_sub_global =
        q_global_tensor.sub_view(q_sub_shape, batch_offset).view(q_sub_reshape);
    auto k_sub_global = k_global_tensor.sub_view(kv_sub_shape, batch_offset)
                            .view(kv_sub_reshape);
    auto v_sub_global = v_global_tensor.sub_view(kv_sub_shape, batch_offset)
                            .view(kv_sub_reshape);
    auto out_sub_global = out_global_tensor.sub_view(q_sub_shape, batch_offset)
                              .view(q_sub_reshape);

    for (int _h = q_head_start; _h < q_head_end; _h += block_qh) {
      int real_q_h = min(block_qh, q_head_end - _h);
      int real_kv_h = real_q_h / head_rep;
      dim4 kv_real_shape = {real_kv_h, kvm, 1, d};
      dim4 kv_global_real_shape = {kvm, real_kv_h, 1, d};
      dim4 kv_offset = {0, _h / head_rep, 0, 0};
      auto ki_tensor = make_tensor<int8>(k_shape, kv_real_shape);
      auto vi_tensor = make_tensor<fp16>(k_shape, kv_real_shape);
      dma::load_transpose_nc(
          ki_tensor, k_sub_global.sub_view(kv_global_real_shape, kv_offset));
      dma::load_transpose_nc(
          vi_tensor, v_sub_global.sub_view(kv_global_real_shape, kv_offset));

      for (int _m = 0; _m < qm; _m += block_m) {
        int real_m = min(block_m, qm - _m);
        dim4 q_real_shape = {real_q_h, real_m, 1, d};
        dim4 q_global_real_shape = {real_m, real_q_h, 1, d};
        dim4 q_offset = {_m, _h, 0, 0};
        auto qi_tensor = make_tensor<int8>(q_shape, q_real_shape);
        dma::load_transpose_nc(
            qi_tensor, q_sub_global.sub_view(q_global_real_shape, q_offset));

        dim4 qk_real_shape = {real_q_h, real_m, 1, kvm};
        dim4 qk_batch_shape = {1, real_m, 1, kvm};
        dim4 qi_batch_shape = {1, real_m, 1, d};
        dim4 ki_batch_shape = {1, kvm, 1, d};
        auto qk_i32 = make_tensor<int32>(qk_shape, qk_real_shape);
        auto qk_i8 = make_tensor<int8>(qk_shape, qk_real_shape);

        for (int i = 0; i < real_q_h; ++i) {
          dim4 q_head_offset = {i, 0, 0, 0};
          dim4 k_head_offset = {i / head_rep, 0, 0, 0};
          auto qk_batch = qk_i32.sub_view(qk_batch_shape, q_head_offset);
          auto q_batch = qi_tensor.sub_view(qi_batch_shape, q_head_offset);
          auto k_batch = ki_tensor.sub_view(ki_batch_shape, k_head_offset);
          // Keep PPL codegen from inferring a fused requant descriptor.
          int bias = 0;
          int r_zp = 0;
          int requant = 0;
          tiu::mm2_nt(qk_batch, q_batch, k_batch, bias, false, DT_NONE, false,
                      r_zp, requant, 1, 0, 0, false,
                      RM_HALF_AWAY_FROM_ZERO);
        }
        // PPL RQ1 encodes right shifts as negative values, while the MLIR
        // MatMul attribute stores a positive rshift count.
        tiu::rq1(qk_i8, qk_i32, qk_multiplier, (int8)(-qk_rshift),
                 (int16)qk_output_zp, RM_HALF_UP);

        auto qk_f16 = make_tensor<fp16>(qk_shape, qk_real_shape);
        if (score_scale_fp16) {
          // Cast(i8->f16) performs dequantization and rounds once, then an
          // FP16 Attention scale rounds a second time.
          auto qk_dequant_f16 = make_tensor<fp16>(qk_shape, qk_real_shape);
          tiu::cast(qk_dequant_f16, qk_i8);
          tiu::fmul(qk_dequant_f16, qk_dequant_f16, qk_output_scale);
          tiu::fmul(qk_f16, qk_dequant_f16, score_scale);
        } else {
          // Dequantize and Attention-scale in FP32, then cast the combined
          // result to FP16.
          auto qk_fp32 = make_tensor<fp32>(qk_shape, qk_real_shape);
          auto qk_scaled_fp32 = make_tensor<fp32>(qk_shape, qk_real_shape);
          tiu::cast(qk_fp32, qk_i8);
          tiu::fmul(qk_scaled_fp32, qk_fp32, score_scale);
          tiu::cast(qk_f16, qk_scaled_fp32);
        }

        // Match nodechip_softmax_last_dim precisely: max/sub/exp stay FP16;
        // the complete exp tile is cast to FP32 only for reduce-sum and
        // reciprocal; the reciprocal is then cast back to FP16 before the
        // final normalization multiply.
        dim4 mi_real_shape = {real_q_h, real_m, 1, 1};
        auto row_max = make_tensor<fp16>(mi_shape, mi_real_shape);
        quick_pooling(row_max, qk_f16, &qk_shape, &qk_real_shape, -65504.0f, 0);
        auto centered = make_tensor<fp16>(qk_shape, qk_real_shape);
        tiu::fsub(centered, qk_f16, row_max);
        auto probability = make_tensor<fp16>(qk_shape, qk_real_shape);
        exp_no_overflow(probability, centered, &qk_shape, &qk_real_shape);

        auto probability_fp32 = make_tensor<fp32>(qk_shape, qk_real_shape);
        tiu::cast(probability_fp32, probability);
        auto row_sum_fp32 = make_tensor<fp32>(mi_shape, mi_real_shape);
        quick_pooling(row_sum_fp32, probability_fp32, &qk_shape, &qk_real_shape,
                      0, 1);
        auto reciprocal_fp32 = make_tensor<fp32>(mi_shape, mi_real_shape);
        tiu::fdiv(reciprocal_fp32, 1.0f, row_sum_fp32, 3);
        auto reciprocal_f16 = make_tensor<fp16>(mi_shape, mi_real_shape);
        tiu::cast(reciprocal_f16, reciprocal_fp32);
        auto normalized_probability =
            make_tensor<fp16>(qk_shape, qk_real_shape);
        tiu::fmul(normalized_probability, probability, reciprocal_f16);

        dim4 acc_real_shape = {real_q_h, real_m, 1, d};
        dim4 pv_batch_shape = {1, real_m, 1, d};
        dim4 p_batch_shape = {1, real_m, 1, kvm};
        dim4 v_batch_shape = {1, kvm, 1, d};
        auto output = make_tensor<fp16>(acc_shape, acc_real_shape);
        for (int i = 0; i < real_q_h; ++i) {
          dim4 p_head_offset = {i, 0, 0, 0};
          dim4 v_head_offset = {i / head_rep, 0, 0, 0};
          auto output_batch = output.sub_view(pv_batch_shape, p_head_offset);
          auto p_batch =
              normalized_probability.sub_view(p_batch_shape, p_head_offset);
          auto v_batch = vi_tensor.sub_view(v_batch_shape, v_head_offset);
          tiu::fmm2(output_batch, p_batch, v_batch);
        }
        dim4 output_offset = {_m, _h, 0, 0};
        dma::store_transpose_nc(
            out_sub_global.sub_view(q_global_real_shape, output_offset),
            output);
      }
    }
  }
}

__KERNEL__ void qfattention_v1_f16(
    fp16 *ptr_out, int8 *ptr_q, int8 *ptr_k, fp16 *ptr_v, int b, int qm,
    int kvm, int q_head, int kv_head, float score_scale, float qk_output_scale,
    int score_scale_fp16, int qk_multiplier, int qk_rshift, int qk_output_zp,
    const int g_core_num, const int d, const int keep_dim, const int block_m,
    const int block_k, const int block_qh, const int block_kh) {
  quantized_flash_attention_v1(
      ptr_out, ptr_q, ptr_k, ptr_v, b, qm, kvm, q_head, kv_head, score_scale,
      qk_output_scale, score_scale_fp16, qk_multiplier, qk_rshift, qk_output_zp,
      g_core_num, d, keep_dim, block_m, block_k, block_qh, block_kh);
}

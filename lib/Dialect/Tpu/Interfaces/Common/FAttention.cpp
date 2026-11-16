//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Support/Float16.h"
#include "tpu_mlir/Support/MathUtils.h"

LogicalResult tpu::FAttentionOp::init(InferenceParameter &p) {
  return success();
}

void tpu::FAttentionOp::deinit(InferenceParameter &p) {}

LogicalResult tpu::FAttentionOp::inference(InferenceParameter &p) {
  auto out_type = module::getStorageType(getOutput());
  bool is_bf16 = out_type.isBF16();
  // Use runtime operand shapes so dynamic-shape inference (partial K/V cache)
  // reads the correct number of rows instead of the compiled `mk` attribute.
  auto q_shape = module::getShape(getQueries());
  auto k_shape = module::getShape(getKeys());
  int batch = q_shape[0];
  int M_q = q_shape[1];
  uint64_t q_head = q_shape[2];
  uint64_t d = q_shape[3];
  int M_k = k_shape[1];
  auto kv_head = k_shape[2];
  float scale = getScale().convertToDouble();
  bool quantized_qk = getQuantizedQk();
  bool score_scale_fp16 = getScoreScaleFp16();
  float qk_output_scale = getQkOutputScale().convertToDouble();
  int64_t m_size = (int64_t)batch * q_head * M_q * M_k;
  bool has_mask = !module::isNone(getMask());
  int mask_size = getMaskSize();
  bool full_mask = (mask_size == 0);
  // Causal: query at row m attends to keys k <= m + q_pos_offset, where
  // q_pos_offset = M_k - M_q (prefix-cache + new prompt layout).
  int q_pos_offset = M_k - M_q;
  auto qk_buffer = new float[m_size];
  auto a16_f = [&](float data) { return is_bf16 ? BF16(data) : F16(data); };
  // Q * K
  dnnl_mm_gqa(p.inputs[0], p.inputs[1], qk_buffer, batch, q_head, kv_head, M_q,
              d, M_k, 0);
  // Quantized ViT path: preserve QK's original integer requantization before
  // converting the Score tile to FP16. Some graphs perform dequantization and
  // Attention scaling as two distinct FP16 operations; retain the intermediate
  // FP16 rounding for those graphs instead of folding both scales in FP32.
  if (quantized_qk) {
    int64_t multiplier = getQkMultiplier();
    int64_t rshift = getQkRshift();
    int64_t output_zp = getQkOutputZp();
#pragma omp parallel for schedule(static, omp_schedule(m_size))
    for (int64_t i = 0; i < m_size; i++) {
      auto accumulator = static_cast<int64_t>(qk_buffer[i]);
      auto value = applyMultiplierAndRShift(accumulator, multiplier, rshift,
                                            tpu::RequantMode::MultiplierShift,
                                            ROUNDING_HALF_UP) +
                   output_zp;
      value = std::max<int64_t>(-128, std::min<int64_t>(127, value));
      if (score_scale_fp16) {
        auto dequant =
            F16(F16(qk_output_scale) * F16(static_cast<float>(value)));
        qk_buffer[i] = F16(dequant * scale);
      } else {
        qk_buffer[i] = F16(static_cast<float>(value) * scale);
      }
    }
  } else if (!is_bf16) {
    // * scale
    scale = a16_f(scale);
    F16(qk_buffer, qk_buffer, m_size);
  }
#pragma omp parallel for schedule(static, omp_schedule(m_size))
  for (int64_t i = 0; i < m_size; i++) {
    if (!quantized_qk)
      qk_buffer[i] *= scale;
    if (has_mask) {
      if (full_mask) {
        int64_t mask_offset = i % ((int64_t)M_q * M_k);
        qk_buffer[i] += p.inputs[3][mask_offset];
      } else {
        int mk = (int)(i % M_k);
        int mq = (int)((i / M_k) % M_q);
        if (mk > mq + q_pos_offset) {
          qk_buffer[i] += -1.0e9f;
        }
      }
    }
  }
  if (!is_bf16 && !quantized_qk) {
    F16(qk_buffer, qk_buffer, m_size);
  }
  // do softmax
  int64_t outer_dim = (int64_t)batch * q_head * M_q;
#pragma omp parallel for schedule(static, omp_schedule(outer_dim))
  for (int64_t i = 0; i < outer_dim; i++) {
    int64_t offset = i * M_k;
    // find max
    float max = is_bf16 ? a16_f(qk_buffer[offset]) : qk_buffer[offset];
    for (int j = 1; j < M_k; j++) {
      float data =
          is_bf16 ? a16_f(qk_buffer[offset + j]) : qk_buffer[offset + j];
      if (max < data) {
        max = data;
      }
    }
    // exp(x- max), sum
    std::vector<float> sub_buffer(M_k, 0.0f);
    float sum = 0;
    for (int j = 0; j < M_k; j++) {
      sub_buffer[j] = a16_f(qk_buffer[offset + j] - max);
      sub_buffer[j] = a16_f(std::exp(sub_buffer[j]));
      sum = sum + sub_buffer[j];
    }
    // divided by sum
    for (int j = 0; j < M_k; j++) {
      qk_buffer[offset + j] = a16_f(sub_buffer[j] * a16_f(1.0f / a16_f(sum)));
    }
  }
  // * V
  float *temp = new float[batch * q_head * M_q * d];
  assert(temp != nullptr);
  dnnl_mm_gqa(qk_buffer, p.inputs[2], temp, batch, q_head, kv_head, M_q, M_k, d,
              1);
  delete[] qk_buffer;
  // * transpose output
  tensor_hc_transpose(p.outputs[0], temp, batch, q_head, M_q, d);
  delete[] temp;

  int out_num = module::getNumElements(getOutput());
  if (is_bf16) {
    BF16(p.outputs[0], p.outputs[0], out_num);
  } else {
    F16(p.outputs[0], p.outputs[0], out_num);
  }

  return success();
}

mlir::Type tpu::FAttentionOp::type_verify(uint64_t opd_idx,
                                          TypeCastMode &mode) {
  if (getQuantizedQk() && opd_idx < 2)
    return do_nothing(mode);
  auto mask_size = getMaskSize();
  if (opd_idx == 3 && mask_size > 0) {
    // mask type should be fp32
    auto dtype = module::getStorageType(getMask());
    if (!dtype.isF32()) {
      mode = TypeCastMode::DO_CAST;
      return mlir::Float32Type::get(getContext());
    } else {
      return do_nothing(mode);
    }
  } else {
    return type_verify_case_same(getOperation(), opd_idx, mode);
  }
}

bool tpu::FAttentionOp::support_multi_core() { return true; }

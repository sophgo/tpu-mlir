//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Dialect/Tpu/Transforms/Codegen/Dynamic/DynamicLayer.hpp"
#include "tpu_mlir/Dialect/Tpu/Transforms/LayerGroup/LayerGroupUtil.h"
#include "tpu_mlir/Support/MathUtils.h"

using namespace tpu_mlir::backend;

#define DIV_UP(a, b) ((a) == 0 ? 0 : ((a)-1) / (b) + 1)
#define ALIGN(x, a) ((((x) + (a)-1) / (a)) * (a))

static int64_t sd_gt_15_buffer(const conv_attr_t &p, double dtype_len,
                               int64_t in_cslice, int64_t in_hslice,
                               int64_t in_dslice, int64_t in_wslice,
                               int64_t out_nslice, int64_t out_cslice,
                               int64_t out_hslice, int64_t out_dslice,
                               int64_t out_wslice) {
  int64_t sz = 0;
  int cell_num_h = 1, cell_num_w = 1;
  int max_cell_h = p.kh, max_cell_w = p.kw;
  if (p.sh > 15) {
    cell_num_h = DIV_UP(p.kh, 15);
    max_cell_h = DIV_UP(p.kh, cell_num_h);
  }
  if (p.sw > 15) {
    cell_num_w = DIV_UP(p.kw, 15);
    max_cell_w = DIV_UP(p.kw, cell_num_w);
  }
  bool use_buffer_h = (p.dh < 16 && p.sh < 16) ? false : true;
  bool use_buffer_w = (p.dw < 16 && p.sw < 16) ? false : true;
  int64_t buffer_h_sz = use_buffer_h
                            ? (1 * DIV_UP(p.ic / p.groups, BM168x::NPU_NUM) *
                               ALIGN(max_cell_h * out_hslice * in_wslice,
                                     BM168x::eu_num(dtype_len)) *
                               dtype_len)
                            : 0;
  int64_t buffer_w_sz =
      use_buffer_w
          ? (1 * DIV_UP(p.ic / p.groups, BM168x::NPU_NUM) *
             ALIGN((use_buffer_h ? (max_cell_h * out_hslice) : in_hslice) *
                       max_cell_w * out_wslice,
                   BM168x::eu_num(dtype_len)) *
             dtype_len)
          : 0;
  auto f32_len = BM168x::getFmtBytes(DTYPE_FP32);
  int64_t output_buffer_sz =
      DIV_UP(p.oc, BM168x::NPU_NUM) *
      ALIGN(out_hslice * out_wslice, BM168x::eu_num(f32_len)) * f32_len;
  sz += buffer_h_sz;
  sz += buffer_w_sz;
  sz += output_buffer_sz;
  return sz;
}

// ======================================
// GlobalGenInterface
// ======================================

void tpu::Conv2DOp::codegen_global_bm1684x() {
  auto attr = parseParam();
  auto op = getOperation();
  auto input_spec = BM168x::get_input_spec(op);
  auto output_spec = BM168x::get_output_spec(op);
  if (attr.dims == 1) {
    BM168x::fix_shape(input_spec->at(0), {attr.n, attr.ic, attr.ih, attr.iw});
    BM168x::fix_shape(output_spec->at(0), {attr.n, attr.oc, attr.oh, attr.ow});
  }
  conv_global_spec_t spec = {0};
  memset(&spec, 0, sizeof(spec));
  auto &common = spec.common;
  common.input_c = attr.ic;
  common.output_c = attr.oc;
  common.if_relu = attr.do_relu;
  common.upper_limit = attr.relu_limit;
  common.kh = attr.kh;
  common.kw = attr.kw;
  common.dh = attr.dh;
  common.dw = attr.dw;
  common.stride_h = attr.sh;
  common.stride_w = attr.sw;
  common.groups = attr.groups;
  common.pad_h_t = attr.pht;
  common.pad_h_b = attr.phb;
  common.pad_w_l = attr.pwl;
  common.pad_w_r = attr.pwr;
  common.round_mode = round_mode_convert(getRoundMode());
  common.has_bias = attr.has_bias;
  common.bias_sign = true;
  common.ipad_is_const = true;
  common.kzp_is_const = true;
  common.kzp_value = attr.kernel_zp;
  common.use_3ic_optimize = getUse_3icOptimize();
  common.weight_is_coeff = attr.weight_is_coeff;
  if (getWeightBits().has_value()) {
    common.weight_bits = getWeightBits().value();
  }
  if (supportMultiCore(*this)) {
    spec.using_multicore = true;
  } else {
    spec.using_multicore = false;
  }
  common.ipad_value = 0;
  if (module::getStorageType(getInput()).isIntOrIndex()) {
    if (module::isUniformQuantized(getInput())) {
      auto in_qtype = module::getUniformQuantizedType(getInput());
      common.ipad_value = in_qtype.getZeroPoint();
    }
    auto out_etype = module::getStorageType(getOutput());
    if (out_etype.isUnsignedInteger()) {
      common.if_relu = true;
    }
    if (out_etype.isInteger(32)) {
      bool coeff_merge = getCoeffMerged();
      spec.merge_coeff = coeff_merge ? 1 : 0;
    } else {
      spec.merge_coeff = 2;
    }
    common.is_asym = true;
  } else if (module::getStorageType(getOutput()).isFloat8E4M3FN() ||
             module::getStorageType(getOutput()).isFloat8E5M2()) {
    spec.merge_coeff = 2;
  }
  if (op->hasAttr("compress_info")) {
    auto cinfo = getCompressInfo();
    common.nnvlc_param = {cinfo->getDoCompress(), cinfo->getDoDecompress(),
                          cinfo->getBias0(), cinfo->getBias1(),
                          cinfo->getZeroGuard()};
  }
#if 0
  if (module::getStorageType(getOutput()).isF16() && common.groups == 1) {
    BM168x::call_ppl_global_func("api_conv_global", &spec, sizeof(spec),
                                 input_spec->data(), output_spec->data());

  } else {
    BM168x::call_global_func("backend_api_conv_global", &spec, sizeof(spec),
                             input_spec->data(), output_spec->data());
  }
#else
  BM168x::call_global_func("backend_api_conv_global", &spec, sizeof(spec),
                           input_spec->data(), output_spec->data());
#endif
}

// ======================================
// LocalGenInterface
// ======================================

int64_t tpu::Conv2DOp::getBufferSize_bm1684x(
    int64_t in_lmem_bytes, int64_t out_lmem_bytes, int64_t in_nslice,
    int64_t in_cslice, int64_t in_hslice, int64_t in_dslice, int64_t in_wslice,
    int64_t out_nslice, int64_t out_cslice, int64_t out_hslice,
    int64_t out_dslice, int64_t out_wslice, group_type_t group_type,
    bool with_hw_margins) {

  auto &p = getConv2DParam(*this);
  int64_t sz = 0;
  auto input_stype = module::getStorageType(getInput());
  auto in_type = BM168x::getDataType(getInput());
  auto out_type = BM168x::getDataType(getOutput());
  auto in_type_len = BM168x::getFmtBytes(in_type);
  auto out_type_len = BM168x::getFmtBytes(out_type);
  auto eu_num = BM168x::eu_num(in_type_len);
  int oc_per_npu = ceiling_func(p.oc, BM168x::NPU_NUM);
  int ic_per_npu = ceiling_func(p.ic / p.groups, BM168x::NPU_NUM);
  int int32_size = out_lmem_bytes * sizeof(int32_t) / out_type_len;
  int use_3ic_optimize = getUse_3icOptimize();
  int64_t IC_PARALLEL = BM168x::ic_num(1);
  bool is_depthwise = p.groups == p.ic && p.groups == p.oc && p.groups > 1;
  int64_t kh_ext = (p.kh - 1) * p.dh + 1;
  int64_t kw_ext = (p.kw - 1) * p.dw + 1;
  int64_t crop_h =
      std::min<int64_t>(in_hslice, (out_hslice - 1) * p.sh + kh_ext);
  int64_t crop_w =
      std::min<int64_t>(in_wslice, (out_wslice - 1) * p.sw + kw_ext);
  bool has_dw_crop = is_depthwise && (with_hw_margins || crop_h < in_hslice ||
                                      crop_w < in_wslice);
  int64_t dw_crop_buffer =
      has_dw_crop ? in_nslice * ceiling_func(in_cslice, BM168x::NPU_NUM) *
                        align_up(crop_h * crop_w, eu_num) * in_type_len
                  : 0;
  int64_t int_dw_crop_buffer = dw_crop_buffer > 0 && input_stype.isIntOrIndex()
                                   ? int32_size * 3 + in_lmem_bytes
                                   : 0;
  int64_t fp_dw_crop_buffer =
      dw_crop_buffer > 0 &&
              (input_stype.isF32() || input_stype.isF16() ||
               input_stype.isBF16() || input_stype.isFloat8E4M3FN() ||
               input_stype.isFloat8E5M2())
          ? dw_crop_buffer
          : 0;
  int64_t hw_margin_crop_buffer =
      std::max(int_dw_crop_buffer, fp_dw_crop_buffer);

  if (getWeightBits().has_value() && getWeightBits().value() == 4) {
    // unpack_weight to 8bits.
    assert(!p.is_dw && "not support now.");
    // for 3ic kernel.
    int kh_ext = use_3ic_optimize & 0x1 ? 1 : p.kh;
    int kw_ext = use_3ic_optimize & 0x2 ? 1 : p.kw;
    int ic_ext = p.ic * (use_3ic_optimize & 0x1 ? p.kh : 1) *
                 (use_3ic_optimize & 0x2 ? p.kw : 1);
    sz += oc_per_npu *
          align_up(ic_ext / p.groups, BM168x::ic_num(in_type_len)) * kh_ext *
          kw_ext;
  }
  if ((module::isCV184X()) && p.groups > 1 && !is_depthwise) {
    sz += align_up(out_hslice * out_wslice, eu_num) * out_type_len;
  }

  if ((module::isBM1688() || module::isCV184X() || module::isSGTPUV8()) &&
      getCoeffMerged()) {
    if (input_stype.isIntOrIndex() && p.kernel_zp != 0)
      return std::max<int64_t>(int32_size * 2, hw_margin_crop_buffer);
    if (p.groups > 1) {
      if (module::isCV184X() && !is_depthwise) {
        // inputs
        sz += in_nslice * p.ic / p.groups *
              align_up(in_hslice * in_wslice, eu_num) * in_type_len;
        sz += ic_per_npu * 2 * in_type_len;
        // outputs
        sz += p.oc / p.groups * align_up(out_hslice * out_wslice, eu_num) *
              out_type_len;
        // weights
        sz += p.oc / p.groups * p.kh * p.kw *
              align_up(p.ic / p.groups, IC_PARALLEL) * sizeof(int8_t);
        // rq
        int w_align = BM168x::eu_num(sizeof(int32_t));
        sz += p.oc / p.groups * w_align * sizeof(int32_t);
        // bias
        if (p.has_bias) {
          sz += p.oc / p.groups * w_align * sizeof(int32_t);
        }
      } else {
        sz += in_nslice * ic_per_npu * align_up(in_hslice * in_wslice, eu_num) *
              in_type_len;
        sz += ic_per_npu * 2 * in_type_len;
      }
      sz = std::max(sz, hw_margin_crop_buffer);
      return sz;
    }
    if (use_3ic_optimize == 0 &&
        !(p.sh > 15 || p.sw > 15 || p.dh > 15 || p.dw > 15))
      return sz;
  }
  if (p.sh > 15 || p.sw > 15 || p.dh > 15 || p.dw > 15) {
    sz += sd_gt_15_buffer(p, in_type_len, in_cslice, in_cslice, in_dslice,
                          in_wslice, out_nslice, out_cslice, out_hslice,
                          out_dslice, out_wslice);
  }

  if (getCoeffMerged()) {
    sz += int32_size;
  }
  if (p.groups > 1) {
    sz += in_nslice * ic_per_npu * align_up(in_hslice * in_wslice, eu_num) *
          in_type_len;
    sz += ic_per_npu * 2 * in_type_len;
  }

  if (p.is_dw) {
    sz += int32_size;               // conv_kzp_buffer_addr
    sz += oc_per_npu * p.kh * p.kw; // kzp_is_const
    sz = std::max(sz, hw_margin_crop_buffer);
  }

  int use_3ic = (use_3ic_optimize & 0x3);
  int dw_out_size = 0;
  int kernel_len = 0;
  // The firmware derives the depthwise output from the actually loaded input
  // slice (which contains hw margins), so it can be larger than the conv
  // output slice.
  int64_t dw_oh = (use_3ic_optimize & 0x1)
                      ? (in_hslice + p.pht + p.phb - kh_ext) / p.sh + 1
                      : in_hslice;
  int64_t dw_ow = (use_3ic_optimize & 0x2)
                      ? (in_wslice + p.pwl + p.pwr - kw_ext) / p.sw + 1
                      : in_wslice;
  if (use_3ic == 1) { // merge kh to ic
    dw_out_size = dw_oh * in_wslice;
    kernel_len = p.kh;
  } else if (use_3ic == 2) { // merge kw to ic
    dw_out_size = in_hslice * dw_ow;
    kernel_len = p.kw;
  } else if (use_3ic == 3) { // merge kh and kw to ic
    dw_out_size = dw_oh * dw_ow;
    kernel_len = p.kh * p.kw;
  }
  if (use_3ic_optimize & 0x20) {
    // used for broadcast input
    sz += align_up(in_hslice * in_wslice, eu_num) * in_nslice *
          ceiling_func(in_cslice * kernel_len, Arch::NPU_NUM) * in_type_len;
  }
  if (use_3ic_optimize) {
    if ((module::isCV184X() || module::isSGTPUV8())) {
      sz += align_up(align_up(dw_out_size, eu_num) *
                         ceiling_func(in_cslice * kernel_len, Arch::NPU_NUM) *
                         in_nslice,
                     in_type_len); // depthwise_oaddr
      sz += BM168x::EU_BYTES * ceiling_func(kernel_len, Arch::NPU_NUM) *
            2; // serial_addr / param_addr
      sz += align_up(kernel_len, eu_num) *
            ceiling_func(kernel_len * (in_cslice), Arch::NPU_NUM) *
            in_type_len; // depthwise_waddr
    } else {
      sz += align_up(dw_out_size, eu_num) *
            ceiling_func(in_cslice * kernel_len, Arch::NPU_NUM) * in_nslice *
            in_type_len; // depthwise_oaddr
      sz += BM168x::EU_BYTES * ceiling_func(kernel_len, Arch::NPU_NUM) *
            2; // serial_addr / param_addr
      sz += align_up(kernel_len, eu_num) *
            ceiling_func(kernel_len * (in_cslice), Arch::NPU_NUM) *
            in_type_len; // depthwise_waddr
    }
  }
  auto Filter_type = BM168x::getDataType(getFilter());
  auto Filter_type_len = BM168x::getFmtBytes(Filter_type);
  if (!module::isWeight(getFilter())) {
    if (Filter_type == DTYPE_FP16 || Filter_type == DTYPE_BFP16 ||
        Filter_type == DTYPE_INT8 || Filter_type == DTYPE_UINT8 ||
        Filter_type == DTYPE_F8E4M3 || Filter_type == DTYPE_F8E5M2) {
      sz += p.kh * p.kw * p.oc * align_up(p.ic / p.groups, eu_num) *
            Filter_type_len;
    }
  }
  return sz;
}

void tpu::Conv2DOp::codegen_local_bm1684x_kernel(
    std::vector<group_info_t> &in_group_infos,
    std::vector<group_info_t> &out_group_infos, local_sec_info_t &sec_info,
    std::shared_ptr<std::vector<tensor_spec_t>> input_spec,
    std::shared_ptr<std::vector<tensor_spec_t>> output_spec) {
  auto attr = parseParam();
  if (attr.dims == 1) {
    BM168x::fix_shape(input_spec->at(0), {attr.n, attr.ic, attr.ih, attr.iw});
    BM168x::fix_shape(output_spec->at(0), {attr.n, attr.oc, attr.oh, attr.ow});
  }
  auto gi = out_group_infos[0];
  auto in_gi = in_group_infos[0];
  conv_local_param_t p;
  memset(&p, 0, sizeof(p));
  p.spec.buffer_local_addr = gi.buffer_addr;
  auto &common = p.spec.common;
  common.input_c = attr.ic;
  common.output_c = attr.oc;
  common.if_relu = attr.do_relu;
  common.upper_limit = attr.relu_limit;
  common.kh = attr.kh;
  common.kw = attr.kw;
  common.dh = attr.dh;
  common.dw = attr.dw;
  common.stride_h = attr.sh;
  common.stride_w = attr.sw;
  common.groups = attr.groups;
  common.pad_h_t = (in_gi.h_idx == 0 ? attr.pht : 0);
  common.pad_h_b = (in_gi.h_idx + in_gi.h_slice == attr.ih ? attr.phb : 0);
  common.pad_w_l = (in_gi.w_idx == 0 ? attr.pwl : 0);
  common.pad_w_r = (in_gi.w_idx + in_gi.w_slice == attr.iw ? attr.pwr : 0);
  common.pad_h_t = (sec_info.h_idx == 0 ? attr.pht : 0);
  common.pad_h_b =
      (sec_info.h_idx + sec_info.h_slice == attr.ih ? attr.phb : 0);
  common.pad_w_l = (sec_info.w_idx == 0 ? attr.pwl : 0);
  common.pad_w_r =
      (sec_info.w_idx + sec_info.w_slice == attr.iw ? attr.pwr : 0);
  common.round_mode = round_mode_convert(getRoundMode());
  common.has_bias = attr.has_bias;
  common.bias_sign = true;
  common.ipad_is_const = true;
  common.kzp_is_const = true;
  common.kzp_value = attr.kernel_zp;
  common.use_3ic_optimize = getUse_3icOptimize();
  common.weight_is_coeff = attr.weight_is_coeff;
  if (getWeightBits().has_value()) {
    common.weight_bits = getWeightBits().value();
  }
  p.spec.unused_ht_for_input = 0;
  p.spec.unused_hb_for_input = 0;
  p.spec.unused_wl_for_input = 0;
  p.spec.unused_wr_for_input = 0;
  int64_t N, C, H, W;
  module::getNCHW(getInput(), N, C, H, W);
  if (sec_info.h_slice != H) {
    int kh_consider_dh = (attr.kh - 1) * (attr.dh) + 1;
    int req_h_start = sec_info.out_h_idx * attr.sh - attr.pht;
    int req_h_end =
        req_h_start + (sec_info.out_h_slice - 1) * attr.sh + kh_consider_dh;
    p.spec.unused_ht_for_input = std::max(0, req_h_start - sec_info.h_idx);
    p.spec.unused_hb_for_input =
        std::max(0, sec_info.h_idx + sec_info.h_slice - req_h_end);
  }

  if (sec_info.w_slice != W) {
    int kw_consider_dw = (attr.kw - 1) * (attr.dw) + 1;
    int req_w_start = sec_info.out_w_idx * attr.sw - attr.pwl;
    int req_w_end =
        req_w_start + (sec_info.out_w_slice - 1) * attr.sw + kw_consider_dw;
    p.spec.unused_wl_for_input = std::max(0, req_w_start - sec_info.w_idx);
    p.spec.unused_wr_for_input =
        std::max(0, sec_info.w_idx + sec_info.w_slice - req_w_end);
  }

  common.ipad_value = 0;
  if (module::getStorageType(getInput()).isIntOrIndex()) {
    if (module::isUniformQuantized(getInput())) {
      auto in_qtype = module::getUniformQuantizedType(getInput());
      common.ipad_value = in_qtype.getZeroPoint();
    }
    common.is_asym = true;
    auto out_etype = module::getStorageType(getOutput());
    common.if_relu = out_etype.isUnsignedInteger();
    if (out_etype.isInteger(32)) {
      bool coeff_merge = getCoeffMerged();
      p.spec.merge_coeff = coeff_merge ? 1 : 0;
      p.spec.with_requant = 0;
    } else {
      p.spec.merge_coeff = 2;
      p.spec.with_requant = 1;
    }
  } else if (module::getStorageType(getOutput()).isFloat8E4M3FN() ||
             module::getStorageType(getOutput()).isFloat8E5M2()) {
    p.spec.merge_coeff = 2;
    p.spec.with_requant = 1;
  }
  BM168x::call_local_func("backend_api_conv_local", &p, sizeof(p), &sec_info,
                          input_spec->data(), output_spec->data());
}

// dynamic codegen
int64_t tpu::Conv2DOp::dyn_codegen_local_bm1684x(void *buffer) {
  if (!buffer)
    return sizeof(conv_local_param_t);
  conv_local_param_t param = {0};
  memset(&param, 0, sizeof(param));
  auto attr = parseParam();
  auto op = getOperation();
  auto input_spec = BM168x::get_input_spec(op);
  auto output_spec = BM168x::get_output_spec(op);
  if (attr.dims == 1) {
    BM168x::fix_shape(input_spec->at(0), {attr.n, attr.ic, attr.ih, attr.iw});
    BM168x::fix_shape(output_spec->at(0), {attr.n, attr.oc, attr.oh, attr.ow});
  }
  auto gi = getGroupInfo(0, 0, 0, 0, 0);

  param.spec.buffer_local_addr = gi.buffer_addr;
  auto &common = param.spec.common;
  common.input_c = attr.ic;
  common.output_c = attr.oc;
  common.if_relu = attr.do_relu;
  common.upper_limit = attr.relu_limit;
  common.kh = attr.kh;
  common.kw = attr.kw;
  common.dh = attr.dh;
  common.dw = attr.dw;
  common.stride_h = attr.sh;
  common.stride_w = attr.sw;
  common.groups = attr.groups;
  common.pad_h_t = attr.pht;
  common.pad_h_b = attr.phb;
  common.pad_w_l = attr.pwl;
  common.pad_w_r = attr.pwr;
  common.round_mode = round_mode_convert(getRoundMode());
  common.has_bias = attr.has_bias;
  common.bias_sign = true;
  common.ipad_is_const = true;
  common.kzp_is_const = true;
  common.kzp_value = attr.kernel_zp;
  common.use_3ic_optimize = getUse_3icOptimize();
  common.weight_is_coeff = attr.weight_is_coeff;
  if (getWeightBits().has_value()) {
    common.weight_bits = getWeightBits().value();
  }
  common.ipad_value = 0;
  if (module::getStorageType(getInput()).isIntOrIndex()) {
    if (module::isUniformQuantized(getInput())) {
      auto in_qtype = module::getUniformQuantizedType(getInput());
      common.ipad_value = in_qtype.getZeroPoint();
    }
    common.is_asym = true;
    auto out_etype = module::getStorageType(getOutput());
    common.if_relu = out_etype.isUnsignedInteger();
    if (out_etype.isInteger(32)) {
      bool coeff_merge = getCoeffMerged();
      param.spec.merge_coeff = coeff_merge ? 1 : 0;
      param.spec.with_requant = 0;
    } else {
      param.spec.merge_coeff = 2;
      param.spec.with_requant = 1;
    }
  } else if (module::getStorageType(getOutput()).isFloat8E4M3FN() ||
             module::getStorageType(getOutput()).isFloat8E5M2()) {
    param.spec.merge_coeff = 2;
    param.spec.with_requant = 1;
  }
  param.spec.reference_id = get_tensor_id(op->getResult(0));
  param.spec.concat_c = attr.oc;
  return BM168x::dynamic_spec_to_buffer(buffer, param);
}

// ======================================
// Dynamic GlobalGenInterface
// ======================================
int64_t tpu::Conv2DOp::dyn_codegen_global_bm1684x(void *buffer) {
  if (!buffer)
    return sizeof(conv_global_spec_t);
  conv_global_spec_t spec = {0};
  memset(&spec, 0, sizeof(spec));
  auto dyn = getDynMulticoreAttr();
  spec.using_multicore = dyn && dyn.getValue();
  auto attr = parseParam();
  auto &common = spec.common;
  common.input_c = attr.ic;
  common.output_c = attr.oc;
  common.if_relu = attr.do_relu;
  common.upper_limit = attr.relu_limit;
  common.kh = attr.kh;
  common.kw = attr.kw;
  common.dh = attr.dh;
  common.dw = attr.dw;
  common.stride_h = attr.sh;
  common.stride_w = attr.sw;
  common.groups = attr.groups;
  common.pad_h_t = attr.pht;
  common.pad_h_b = attr.phb;
  common.pad_w_l = attr.pwl;
  common.pad_w_r = attr.pwr;
  common.round_mode = round_mode_convert(getRoundMode());
  common.has_bias = attr.has_bias;
  common.bias_sign = true;
  common.ipad_is_const = true;
  common.kzp_is_const = true;
  common.kzp_value = attr.kernel_zp;
  common.use_3ic_optimize = getUse_3icOptimize();
  common.weight_is_coeff = attr.weight_is_coeff;
  if (getWeightBits().has_value()) {
    common.weight_bits = getWeightBits().value();
  }
  common.ipad_value = 0;
  if (module::getStorageType(getInput()).isIntOrIndex()) {
    if (module::isUniformQuantized(getInput())) {
      auto in_qtype = module::getUniformQuantizedType(getInput());
      common.ipad_value = in_qtype.getZeroPoint();
    }
    common.is_asym = true;
    auto out_etype = module::getStorageType(getOutput());
    common.if_relu = out_etype.isUnsignedInteger();
    if (out_etype.isInteger(32)) {
      bool coeff_merge = getCoeffMerged();
      spec.merge_coeff = coeff_merge ? 1 : 0;
    } else {
      spec.merge_coeff = 2;
    }
  } else if (module::getStorageType(getOutput()).isFloat8E4M3FN() ||
             module::getStorageType(getOutput()).isFloat8E5M2()) {
    spec.merge_coeff = 2;
  }
  return BM168x::dynamic_spec_to_buffer(buffer, spec);
}

int64_t tpu::Conv2DOp::get_fw_type_bm1684x() { return FW_BMNET_CONV; }

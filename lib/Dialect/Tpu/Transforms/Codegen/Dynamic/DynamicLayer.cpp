//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "tpu_mlir/Dialect/Tpu/Transforms/Codegen/Dynamic/DynamicLayer.hpp"
#include "tpu_mlir/Dialect/Tpu/Transforms/Codegen/Support.h"
using namespace llvm;

using namespace tpu_mlir::backend;
using namespace std;
namespace tpu_mlir {
namespace tpu {
// global information for multisubnet
int g_tensor_id = 0;
map<Value, int, value_cmp> tensor_ID;
// llvm::DenseMap<Value, int> tensor_ID;

void DynCodegenInit() {
  g_tensor_id = 0;
  tensor_ID.clear();
}

bool is_net_input(Value v) { return v.isa<BlockArgument>(); }

bool is_net_output(Value v) {
  for (auto user : v.getUsers()) {
    if (isa<ReturnOp>(user)) {
      return true;
    } else if (auto yield_op = dyn_cast<tpu::YieldOp>(user)) {
      // check if the storeOp's output is output tensor(returnOp)
      for (auto out : yield_op->getOperands()) {
        if (out == v) {
          auto parent = yield_op->getParentOp();
          if (parent != nullptr && isa<tpu::GroupOp>(parent)) {
            for (auto val : parent->getResults()) {
              if (module::getName(val).str() == module::getName(out).str()) {
                for (auto dst_op : val.getUsers()) {
                  if (isa<ReturnOp>(dst_op)) {
                    return true;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return false;
}

#if 1
int get_tensor_id(Value v) {
  if (tensor_ID.count(v))
    return tensor_ID[v];
  else {
    tensor_ID[v] = g_tensor_id++;
    return tensor_ID[v];
  }
}
#else
int get_tensor_id(Value v) {
  if (tensor_ID.find(v) != tensor_ID.end())
    return tensor_ID[v];
  else {
    tensor_ID[v] = llvm::hash_value(v.getAsOpaquePointer());
    return tensor_ID[v];
  }
}
#endif

#define write_var(var)                                                         \
  do {                                                                         \
    if (!feign)                                                                \
      reinterpret_cast<std::decay<decltype(var)>::type &>(*u8_buffer) = var;   \
    u8_buffer += sizeof(var);                                                  \
  } while (0)

template <dynamic_layer::IOType io, typename T>
size_t copy_spec_to_buffer(void *buffer, const T &spec, bool feign = false);

template <>
size_t copy_spec_to_buffer<dynamic_layer::INPUT>(
    void *buffer, const dynamic_local_tensor_spec &spec, bool feign) {
  auto u8_buffer = static_cast<uint8_t *>(buffer);

  write_var(spec.type);
  write_var(spec.id);
  write_var(spec.addr);
  if (spec.type != DYNAMIC_NEURON) {
    write_var(spec.dtype);
    write_var(spec.dims);
    for (int i = 0; i < spec.dims; ++i)
      write_var(spec.shape[i]);
  }
  return u8_buffer - static_cast<uint8_t *>(buffer);
}

template <>
size_t copy_spec_to_buffer<dynamic_layer::OUTPUT>(
    void *buffer, const dynamic_local_tensor_spec &spec, bool feign) {
  auto u8_buffer = static_cast<uint8_t *>(buffer);

  write_var(spec.type);
  write_var(spec.id);
  write_var(spec.addr);
  write_var(spec.dtype);
  write_var(spec.consume_num);

  return u8_buffer - static_cast<uint8_t *>(buffer);
}

template <>
size_t copy_spec_to_buffer<dynamic_layer::INPUT>(
    void *buffer, const dynamic_global_tensor_spec &spec, bool feign) {
  auto u8_buffer = static_cast<uint8_t *>(buffer);
  write_var(spec.type);
  write_var(spec.id);
  write_var(spec.dtype);
  write_var(spec.dims);
  size_t volume = 1;
  for (int i = 0; i < spec.dims; ++i) {
    volume *= spec.shape[i];
    write_var(spec.shape[i]);
  }
  if (spec.type == DYNAMIC_NEURON) {
    write_var(spec.is_net_io);
  } else if (spec.type != DYNAMIC_SHAPE) {
    write_var(spec.addr);
  }

  return u8_buffer - static_cast<uint8_t *>(buffer);
}

template <>
size_t copy_spec_to_buffer<dynamic_layer::OUTPUT>(
    void *buffer, const dynamic_global_tensor_spec &spec, bool feign) {
  auto u8_buffer = static_cast<uint8_t *>(buffer);

  write_var(spec.type);
  write_var(spec.id);
  write_var(spec.dtype);
  write_var(spec.addr);
  if (spec.type == DYNAMIC_NEURON) {
    write_var(spec.is_net_io);
  }

  return u8_buffer - static_cast<uint8_t *>(buffer);
}

template <dynamic_layer::IOType io, typename T>
size_t dynamic_layer::copy_tensors_to_buffer(void *buffer, const T *specs,
                                             size_t n, bool feign) {
  size_t wrote;
  auto u32_buffer = static_cast<uint32_t *>(buffer);
  if (!feign)
    *u32_buffer = n;
  auto u8_buffer = reinterpret_cast<uint8_t *>(++u32_buffer);
  for (int i = 0; i < n; ++i) {
    wrote = copy_spec_to_buffer<io>(u8_buffer, specs[i], feign);
    u8_buffer += wrote;
  }
  return u8_buffer - static_cast<uint8_t *>(buffer);
}

#define explicit_instanciate(spec_type, io)                                    \
  template size_t dynamic_layer::copy_tensors_to_buffer<dynamic_layer::io>(    \
      void *buffer, const spec_type *, size_t n, bool feign);

explicit_instanciate(dynamic_global_tensor_spec, OUTPUT)
    explicit_instanciate(dynamic_global_tensor_spec, INPUT)
        explicit_instanciate(dynamic_local_tensor_spec, INPUT)
            explicit_instanciate(dynamic_local_tensor_spec, OUTPUT)

                size_t dynamic_layer::write_global_tensor_specs(void *buffer,
                                                                bool feign) {
  auto u8_buffer = static_cast<uint8_t *>(buffer);
  auto input_specs = this->get_input_global_tensor_specs();
  u8_buffer += this->copy_tensors_to_buffer<INPUT>(
      u8_buffer, input_specs.data(), input_specs.size(), feign);
  auto output_specs = this->get_output_global_tensor_specs();
  u8_buffer += this->copy_tensors_to_buffer<OUTPUT>(
      u8_buffer, output_specs.data(), output_specs.size(), feign);
  return u8_buffer - static_cast<uint8_t *>(buffer);
}

DynamicTensorType to_dynamic_tensor_type(Value v) {
  auto op = v.getDefiningOp();
  if (op == nullptr) {
    return DYNAMIC_NEURON;
  }
  if (isa<top::WeightOp>(op)) {
    return DYNAMIC_COEFF;
  }
  const auto def_op = v.getDefiningOp();
  if (def_op->hasTrait<trait::ShapeProducer>()) {
    return DYNAMIC_SHAPE;
  }
  for (const auto use_op : v.getUsers()) {
    if (use_op->hasTrait<trait::ShapeConsumer>()) {
      return DYNAMIC_SHAPE;
    }
  }
  if (auto load_op = dyn_cast<tpu::LoadOp>(op)) {
    // TODO: LoadOp belong to weight ?
    if (module::isWeight(load_op.getInput())) {
      return DYNAMIC_COEFF;
    }
  }
  return DYNAMIC_NEURON;
}

static void __dump_id_name_dict(Value v, std::string prefix) {
  // printf("dynamic %s: %d:\"%s\" \n", prefix.c_str(), get_tensor_id(v),
  //             module::getName(v).str().c_str());
  const char *need = getenv("NEED_DUMP_DYNAMIC_LAYER_OUTPUT_DATA");
  if (!need)
    return;
  if (strcmp(need, "1") == 0) {
    const char *path = getenv("DYNAMIC_LAYER_OUTPUT_ID_DICT_PATH");
    if (path) {
      FILE *fp = fopen(path, "a");
      fprintf(fp, "%d:\"%s\",", get_tensor_id(v),
              module::getName(v).str().c_str());
      fclose(fp);
    }
  }
}

std::vector<dynamic_global_tensor_spec>
dynamic_layer::get_input_global_tensor_specs() {
  std::vector<dynamic_global_tensor_spec> specs;
  for (auto v : op_->getOperands()) {
    if (isa_and_nonnull<top::NoneOp, tpu::BufferOp>(v.getDefiningOp()))
      continue;
    dynamic_global_tensor_spec spec = {0};
    spec.type = to_dynamic_tensor_type(v);
    spec.id = get_tensor_id(v);
    spec.is_net_io = is_net_input(v) || is_net_output(v);
    spec.dtype = BM168x::getDataType(v);
    spec.addr = module::getAddress(v);
    auto shape = module::getShape(v);
    spec.dims = shape.size();
    for (int j = 0; j < spec.dims; j++) {
      spec.shape[j] = shape[j];
    }
    spec.host_data = nullptr;
    spec.elem_num = module::getNumElements(v);
    specs.emplace_back(spec);
    __dump_id_name_dict(v, "input");
  }
  return specs;
}

std::vector<dynamic_global_tensor_spec>
dynamic_layer::get_output_global_tensor_specs() {
  std::vector<dynamic_global_tensor_spec> specs;
  for (auto v : op_->getResults()) {
    if (module::isNone(v))
      continue;
    dynamic_global_tensor_spec spec = {0};
    spec.type = to_dynamic_tensor_type(v);
    spec.id = get_tensor_id(v);
    spec.is_net_io = is_net_output(v);
    spec.dtype = BM168x::getDataType(v);
    spec.addr = module::getAddress(v);
    auto shape = module::getShape(v);
    spec.dims = shape.size();
    for (int j = 0; j < spec.dims; j++) {
      spec.shape[j] = shape[j];
    }
    spec.host_data = nullptr;
    spec.elem_num = module::getNumElements(v);
    specs.emplace_back(spec);
    __dump_id_name_dict(v, "output");
  }
  return specs;
}

std::vector<dynamic_local_tensor_spec>
dynamic_layer::get_input_local_tensor_specs() {
  std::vector<dynamic_local_tensor_spec> specs;
  for (auto v : op_->getOperands()) {
    if (isa_and_nonnull<top::NoneOp, tpu::BufferOp>(v.getDefiningOp()))
      continue;
    dynamic_local_tensor_spec spec = {0};
    spec.id = get_tensor_id(v);
    spec.type = to_dynamic_tensor_type(v);
    spec.dtype = BM168x::getDataType(v);
    auto gi = DynLocalGenInterface::DynGetGroupInfo(v);
    spec.addr = gi.out_addr;
    auto shape = module::getShape(v);
    spec.dims = shape.size();
    for (int j = 0; j < spec.dims; j++) {
      spec.shape[j] = shape[j];
    }
    spec.host_data = nullptr;
    spec.elem_num = module::getNumElements(v);
    specs.emplace_back(spec);
  }
  return specs;
}

std::vector<dynamic_local_tensor_spec>
dynamic_layer::get_output_local_tensor_specs() {
  std::vector<dynamic_local_tensor_spec> specs;
  for (auto v : op_->getResults()) {
    if (module::isNone(v))
      continue;
    dynamic_local_tensor_spec spec = {0};
    spec.id = get_tensor_id(v);
    spec.type = to_dynamic_tensor_type(v);
    spec.dtype = BM168x::getDataType(v);
    auto shape = module::getShape(v);
    spec.dims = shape.size();
    for (int j = 0; j < spec.dims; j++) {
      spec.shape[j] = shape[j];
    }
    auto gi = DynLocalGenInterface::DynGetGroupInfo(v);
    spec.addr = gi.out_addr;
    spec.host_data = nullptr;
    spec.elem_num = module::getNumElements(v);
    specs.emplace_back(spec);
  }

  return specs;
}

size_t dynamic_layer::write_local_tensor_specs(
    void *buffer, const std::map<int, int> &consume_table, bool feign) {
  auto u8_buffer = static_cast<uint8_t *>(buffer);
  auto input_specs = this->get_input_local_tensor_specs();
  u8_buffer += this->copy_tensors_to_buffer<INPUT>(
      u8_buffer, input_specs.data(), input_specs.size(), feign);
  auto output_specs = this->get_output_local_tensor_specs();
  if (!feign) {
    for (auto &spec : output_specs) {
      auto it = consume_table.find(spec.id);
      if (it != consume_table.end()) {
        spec.consume_num = it->second;
      }
    }
  }
  u8_buffer += this->copy_tensors_to_buffer<OUTPUT>(
      u8_buffer, output_specs.data(), output_specs.size(), feign);
  return u8_buffer - static_cast<uint8_t *>(buffer);
}

size_t dynamic_layer::get_global_ir_length() {
  size_t overhead = sizeof(ir_op_header_t);
  return overhead + this->write_global_ir_impl(nullptr, true);
}

size_t dynamic_layer::get_local_ir_length() {
  size_t overhead = sizeof(uint32_t) * 2; // Magic + Len
  return overhead + this->write_local_ir_impl(nullptr, {}, true);
}

size_t dynamic_layer::write_local_ir_impl(
    void *buffer, const std::map<int, int> &consume_table, bool feign) {
  auto tensor_info_size =
      write_local_tensor_specs(buffer, consume_table, feign);

  if (auto castOp = dyn_cast<DynLocalGenInterface>(op_)) {
    return tensor_info_size +
           (size_t)castOp.dyn_codegen_local_bm1684x(
               feign ? nullptr
                     : (static_cast<char *>(buffer) + tensor_info_size));
  } else {
    assert(0);
  }
}

size_t dynamic_layer::write_global_ir_impl(void *buffer, bool feign) {
  auto tensor_info_size = write_global_tensor_specs(buffer, feign);
  if (auto castOp = dyn_cast<DynGlobalGenInterface>(op_)) {
    return tensor_info_size +
           (size_t)castOp.dyn_codegen_global_bm1684x(
               feign ? nullptr
                     : (static_cast<char *>(buffer) + tensor_info_size));
  } else {
    assert(0);
  }
}

// Firmware validates runtime shapes, addresses and parameters before splitting.
static bool isDynMultiCoreFloat(Value value) {
  auto type = module::getStorageType(value);
  return type.isF32() || type.isF16() || type.isBF16();
}

static bool isDynMultiCoreShape(Value value) {
  auto shape = module::getShape(value);
  if (shape.empty() || shape.size() > 8)
    return false;
  int64_t elements = 1;
  for (auto dim : shape) {
    if (dim <= 0 || dim > INT32_MAX / elements)
      return false;
    elements *= dim;
  }
  return true;
}

static bool isDynMultiCoreConv(Operation *op) {
  auto conv = dyn_cast<tpu::Conv2DOp>(op);
  return conv && supportMultiCore(op) && conv.support_multi_core() &&
         isDynMultiCoreFloat(conv.getInput());
}

static bool isDynMultiCoreFC(Operation *op) {
  auto fc = dyn_cast<tpu::MatMulOp>(op);
  if (!fc || fc.getLeftTranspose() || fc.getRightTranspose() ||
      fc.getOutputTranspose() || fc.getHdimIsBatch() || fc.getDoRelu() ||
      !module::isNone(fc.getBuffer()) ||
      fc.get_fw_type_bm1684x() != FW_BMNET_FC)
    return false;
  auto dtype = module::getStorageType(fc.getInput());
  if (dtype.isInteger(8) && module::isUniformQuantized(fc.getInput()))
    return module::getStorageType(fc.getRight()).isInteger(8) &&
           module::getStorageType(fc.getOutput()).isInteger(8) &&
           (fc.getFuseRq() == !module::isNone(fc.getMulti()));
  return (dtype.isF16() || dtype.isBF16()) && !fc.getFuseRq() &&
         module::isNone(fc.getMulti());
}

static bool isDynMultiCoreBatchMatMul(Operation *op) {
  auto mm = dyn_cast<tpu::MatMulOp>(op);
  if (!mm || mm.getLeftTranspose() || mm.getRightTranspose() ||
      mm.getOutputTranspose() || mm.getHdimIsBatch() || mm.getDoRelu() ||
      mm.getFuseRq() || !module::isNone(mm.getBias()) ||
      !module::isNone(mm.getMulti()) || !module::isNone(mm.getBuffer()) ||
      mm.get_fw_type_bm1684x() != FW_BMNET_BATCH_MATMUL)
    return false;
  return module::getShape(mm.getInput()).size() == 3 &&
         module::getShape(mm.getRight()).size() == 3 &&
         module::getStorageType(mm.getInput()).isF16() &&
         module::getStorageType(mm.getRight()).isF16() &&
         module::getStorageType(mm.getOutput()).isF16();
}

static bool isDynMultiCoreSoftmax(Operation *op) {
  auto softmax = dyn_cast<tpu::SoftmaxOp>(op);
  if (!softmax || softmax.getLog() || !module::isNone(softmax.getTable()))
    return false;
  auto input = softmax.getInput();
  auto shape = module::getShape(input);
  auto dtype = module::getStorageType(input);
  return shape.size() >= 2 && softmax.getAxis() == int64_t(shape.size() - 1) &&
         isDynMultiCoreFloat(input) &&
         dtype == module::getStorageType(softmax.getOutput());
}

// Keep Cast element widths in sync with firmware ew_dtype_bytes().
static bool isDynMultiCoreCastType(Value value) {
  auto type = module::getStorageType(value);
  return type.isF32() || type.isF16() || type.isBF16() || type.isInteger(8) ||
         type.isInteger(16) || type.isInteger(32);
}

static bool isDynMultiCoreEW(Operation *op) {
  if (op->getNumResults() != 1 ||
      !isa<tpu::ActiveOp, tpu::CastOp, tpu::AddOp, tpu::LayerNormOp, tpu::MulOp,
           tpu::SubOp, tpu::DivOp, tpu::MulConstOp>(op))
    return false;
  if (isa<tpu::ActiveOp, tpu::CastOp, tpu::MulConstOp>(op) &&
      op->getNumOperands() != 1)
    return false;
  if (isa<tpu::AddOp, tpu::MulOp, tpu::SubOp, tpu::DivOp>(op) &&
      op->getNumOperands() != 2)
    return false;
  auto input = op->getOperand(0);
  auto output = op->getResult(0);
  const bool castLike = isa<tpu::CastOp>(op);
  auto okType = [&](Value v) {
    return castLike ? isDynMultiCoreCastType(v) : isDynMultiCoreFloat(v);
  };
  if (!okType(input) || !okType(output) || !isDynMultiCoreShape(output))
    return false;
  auto shape = module::getShape(output);
  if (shape.size() < 2)
    return false;
  size_t axis = 0;
  while (axis + 1 < shape.size() && shape[axis] == 1)
    ++axis;
  if (shape[axis] < module::getCoreNum())
    return false;
  int64_t rowElements = module::getNumElements(output) / shape[axis];

  if (isa<tpu::AddOp, tpu::SubOp, tpu::MulOp, tpu::DivOp>(op)) {
    auto rhs = op->getOperand(1);
    auto lhsShape = module::getShape(input);
    auto rhsShape = module::getShape(rhs);
    if (lhsShape != rhsShape) {
      auto dtype = module::getStorageType(output);
      if (lhsShape.size() != shape.size() || rhsShape.size() != shape.size() ||
          module::getStorageType(input) != dtype ||
          module::getStorageType(rhs) != dtype)
        return false;
      // Firmware checks slice alignment for both operands at runtime.
      int64_t perCore = shape[axis] / module::getCoreNum();
      return perCore * rowElements * (int64_t)module::getDtypeSize(output) %
                 64 ==
             0;
    }
  }

  int64_t inputBytes = rowElements * (int64_t)module::getDtypeSize(input);
  int64_t outputBytes = rowElements * (int64_t)module::getDtypeSize(output);
  return inputBytes % 64 == 0 && outputBytes % 64 == 0;
}

bool hasDynMultiCoreApi(Operation *op) {
  auto cores = module::getCoreNum();
  if (!module::isMultiCoreArch() || cores < 2 || cores >= 64) {
    return false;
  }
  return isDynMultiCoreConv(op) || isDynMultiCoreFC(op) ||
         isDynMultiCoreBatchMatMul(op) || isDynMultiCoreSoftmax(op) ||
         isDynMultiCoreEW(op);
}

uint64_t dynamic_layer::get_core_mask() {
  if (module::isOpInGroup(op_)) {
    // layer group not use core mask
    return 0;
  }
  if (module::isOpInBlock(op_) == true) {
    UNREACHABLE_OP("dynamic_layer::get_core_mask not support op in block", op_);
  }
  // Dynamic params omit num_core; static multicore would race on buffers.
  if (op_->hasAttrOfType<IntegerAttr>(CodegenAttr::CORE_ID)) {
    int core_id =
        op_->getAttrOfType<IntegerAttr>(CodegenAttr::CORE_ID).getInt();
    return (1ULL << core_id);
  }

  if (auto dyn = op_->getAttrOfType<BoolAttr>("dyn_multicore");
      dyn && dyn.getValue()) {
    return (1ULL << module::getCoreNum()) - 1;
  }

  // default only execute in core 0
  return 1ULL;
}

uint32_t dynamic_layer::get_global_flag() {
  uint32_t flag = 0;
  if (op_->hasAttrOfType<BoolAttr>(CodegenAttr::SYNC_ALL_BEGIN)) {
    bool sync_all_begin =
        op_->getAttrOfType<BoolAttr>(CodegenAttr::SYNC_ALL_BEGIN).getValue();
    if (sync_all_begin) {
      flag |= IR_SYNC_ALL_BEGIN;
    }
  }
  if (op_->hasAttrOfType<BoolAttr>(CodegenAttr::SYNC_ALL_END)) {
    bool sync_all_end =
        op_->getAttrOfType<BoolAttr>(CodegenAttr::SYNC_ALL_END).getValue();
    if (sync_all_end) {
      flag |= IR_SYNC_ALL_END;
    }
  }
  if (op_->hasAttrOfType<BoolAttr>(CodegenAttr::ADDR_JOIN_START)) {
    bool addr_join_start =
        op_->getAttrOfType<BoolAttr>(CodegenAttr::ADDR_JOIN_START).getValue();
    if (addr_join_start) {
      flag |= IR_ADDR_JOIN_START;
    }
  }
  if (op_->hasAttrOfType<BoolAttr>(CodegenAttr::ADDR_JOIN_NEXT)) {
    bool addr_join_next =
        op_->getAttrOfType<BoolAttr>(CodegenAttr::ADDR_JOIN_NEXT).getValue();
    if (addr_join_next) {
      flag |= IR_ADDR_JOIN_NEXT;
    }
  }
  return flag;
}

size_t dynamic_layer::write_local_ir(void *buffer,
                                     const std::map<int, int> &consume_table) {
  auto buffer_u32 = static_cast<uint32_t *>(buffer);
  buffer_u32[0] = get_local_magic();
  auto len = this->write_local_ir_impl(&buffer_u32[2], consume_table);
  buffer_u32[1] = len;
  return len + 2 * sizeof(uint32_t);
}

size_t dynamic_layer::write_global_ir(void *buffer) {
  ir_op_header_t *header = (ir_op_header_t *)buffer;
  header->magic = get_global_magic();
  header->context_len = this->write_global_ir_impl(header + 1);
  header->core_mask = get_core_mask();
  header->flag = get_global_flag();
  return header->context_len + sizeof(ir_op_header_t);
}

uint32_t dynamic_layer::get_global_ir_length(ir_layer_info_t *ir_layer_info) {
  uint32_t fw_ir_length = 0;
  if (auto tpuOp = dyn_cast<DynGlobalGenInterface>(op_)) {
    fw_ir_length += tpuOp.dyn_codegen_global_bm1684((void *)ir_layer_info);
    ir_layer_info->fw_layer_type = (FW_LAYER_TYPE_T)tpuOp.get_fw_type_bm1684();
    if (tpuOp.get_fw_type_bm1684() == -1) {
      llvm_unreachable("Dynamic Layer Type Error");
    }
    if (!fw_ir_length) {
      llvm_unreachable("fw_ir_length error");
    }
  } else {
    llvm_unreachable("Operation not support DynGlobalGenInterface");
  }
  return fw_ir_length;
}

int32_t dynamic_layer::get_local_ir_length(ir_layer_info_t *ir_layer_info) {
  int32_t fw_ir_length = 0;
  if (auto tpuOp = dyn_cast<DynLocalGenInterface>(op_)) {
    fw_ir_length += tpuOp.dyn_codegen_local_bm1684((void *)ir_layer_info);
    if (!fw_ir_length) {
      llvm_unreachable("fw_ir_length error");
    }
  } else {
    llvm_unreachable("Operation not support DynLocalGenInterface");
  }
  if (auto tpuOp = dyn_cast<DynGlobalGenInterface>(op_)) {
    ir_layer_info->fw_layer_type = (FW_LAYER_TYPE_T)tpuOp.get_fw_type_bm1684();
    if (tpuOp.get_fw_type_bm1684() == -1) {
      llvm_unreachable("Dynamic Layer Type Error");
    }
  }

  return fw_ir_length;
}

uint32_t push_back_layer_global_tensor(
    Value v, vector<ir_tensor_info_t> &ir_tensor_info_v, bool is_layer_in) {
  uint32_t fw_ir_length = 0;
  ir_tensor_info_t ir_tensor_info;

  /*TODO only support is_neuron and ShapeOp*/
  bool is_neuron = true;
  bool is_shape = module::isShapeRelatedOp(v) ? true : false;
  bool is_array = false;
  bool is_flow = false;

  if (is_flow) {
    return fw_ir_length;
  }

  /*TODO process shape layer*/
  ir_tensor_info.tensor_type = module::isWeight(v) ? IR_TENSOR_TYPE_COEFF
                               : module::isShapeRelatedOp(v)
                                   ? IR_TENSOR_TYPE_SHAPE
                                   : IR_TENSOR_TYPE_NEURON;

  ir_tensor_info.is_io_tensor = 0;
  if (is_layer_in) {
    if (is_net_input(v) && is_neuron) {
      ir_tensor_info.is_io_tensor = 1;
    }
  } else {
    if (is_net_output(v)) {
      ir_tensor_info.is_io_tensor = 1;
    }
  }

  if (is_neuron) {
    fw_ir_length += sizeof(uint32_t);
  }

  ir_tensor_info.tensor_id = (uint32_t)get_tensor_id(v);
  if (is_neuron || is_shape) {
    fw_ir_length += sizeof(uint32_t);
  }
  if (is_array) {
    fw_ir_length += sizeof(uint64_t);
  }

  /*TODO ELTWISE coeff need special process*/
  if (!ir_tensor_info.is_io_tensor && !is_shape) {
    ir_tensor_info.global_mem_offset = module::getAddress(v);
    fw_ir_length += sizeof(uint64_t);
  } else {
    ir_tensor_info.global_mem_offset = 0;
  }

  ir_tensor_info.local_mem_offset = 0;
  ir_tensor_info_v.push_back(ir_tensor_info);
  return fw_ir_length;
}

void dynamic_push_back_local_tensor(vector<ir_tensor_info_t> &ir_tensor_info_v,
                                    Value v) {
  ir_tensor_info_t ir_tensor_info = TENSOR_INFO_INIT_VALUE;
  auto g_info = LocalGenInterface::getGroupInfo(v);
  ir_tensor_info.tensor_id = get_tensor_id(v);
  ir_tensor_info.local_mem_offset = g_info.out_addr;
  ir_tensor_info_v.push_back(ir_tensor_info);
}

void dynamic_push_back_local_buffer(vector<ir_tensor_info_t> &ir_tensor_info_v,
                                    int tensor_id, Value output) {
  ir_tensor_info_t ir_tensor_info = TENSOR_INFO_INIT_VALUE;
  auto g_info = LocalGenInterface::getGroupInfo(output);
  ir_tensor_info.tensor_id = tensor_id;
  ir_tensor_info.local_mem_offset = g_info.buffer_addr;
  ir_tensor_info_v.push_back(ir_tensor_info);
}

void dynamic_common_ir_layer_info(ir_layer_info_t *ir_layer_info, Value input,
                                  Value output) {
  ir_layer_info->data_size = get_dynamic_compiler_tensor_datasize(input);
  ir_layer_info->intensor_store_mode = BM168x::getStoreMode(input);
  ir_layer_info->outtensor_store_mode = BM168x::getStoreMode(output);
}

} // namespace tpu
} // namespace tpu_mlir

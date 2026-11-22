//===----------------------------------------------------------------------===//
//
// Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "BM168xCodegen.hpp"

#include "tpu_mlir/Backend/BM168x/BM1684X.h"
#include "tpu_mlir/Backend/BM168x/BM1688.h"
#include "tpu_mlir/Backend/BM168x/BM1690.h"
#include "tpu_mlir/Backend/BM168x/BM1690E.h"
#include "tpu_mlir/Backend/BM168x/BackendInterfaces.h"
#include "tpu_mlir/Backend/BM168x/CV84X6.h"
#include "tpu_mlir/Backend/BM168x/SGTPUV8.h"
#include "tpu_mlir/Backend/CV18xx/CV184X.h"
#include "tpu_mlir/Dialect/Tpu/Transforms/Codegen/Support.h"
#include "tpu_mlir/Support/GenericCpuFunc.h"
#include "tpu_mlir/Support/MathUtils.h"
#include <algorithm>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SHA256.h>

#define DEBUG_TYPE "bm_codegen"

using namespace llvm;

using namespace tpu_mlir::backend;

using namespace flatbuffers;
namespace tpu_mlir {
namespace tpu {

static bmodel::Binary CreateBinaryFromFile(bmodel::ModelGen *model_gen,
                                           FILE *fp) {
  std::vector<u8> data;
  fseek(fp, 0, SEEK_END);
  uint32_t size = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  data.resize(size);
  fread(data.data(), 1, size, fp);
  fclose(fp);
  auto binary = model_gen->WriteBinary(data.size(), data.data());
  return binary;
}

static bmodel::Binary CreateBinaryFromFile(bmodel::ModelGen *model_gen,
                                           const std::string &filename) {
  auto fp = fopen(filename.c_str(), "rb");
  if (!fp) {
    llvm_unreachable((std::string("can't find file: ") + filename).c_str());
    return bmodel::Binary();
  }
  return CreateBinaryFromFile(model_gen, fp);
}

void setupMultiCoreCodegen() {
  auto multi_core = dyn_cast<MultiCoreInterface>(BM168x::instance());
  auto core_num = module::getCoreNum();
  if (core_num < 2)
    return;
  if (!multi_core)
    llvm_unreachable("This chip lacks multi-core capabilities.");
  if (multi_core->getCoreNum() != core_num) {
    assert(multi_core->getCoreNum() == 1 &&
           "The core_num should be set only once, and can not be changed.");
    multi_core->setupMultiCoreContext(0, core_num, 0);
    multi_core->setCoreNum(module::getCoreNum());
  }
}

std::string BMCodegen::getKernelModuleName(bool is_rvti) {
  // chip support rvti first
  if (is_rvti) {
    if (module::isBM1690E()) {
      return backend::BM1690E::LIB_RVTI_KERNEL_NAME.str();
    } else if (module::isCV84X6()) {
      return backend::CV84X6::LIB_RVTI_KERNEL_NAME.str();
    }
    llvm_unreachable("Only BM1690E and CV84X6 support RVTI kernel module.");
    return "";
  }
  if (module::isBM1684X()) {
    return backend::BM1684X::LIB_KERNEL_NAME.str();
  } else if (module::isBM1688()) {
    return backend::BM1688::LIB_KERNEL_NAME.str();
  } else if (module::isSGTPUV8()) {
    return backend::SGTPUV8::LIB_KERNEL_NAME.str();
  } else if (module::isBM1690()) {
    return backend::BM1690::LIB_KERNEL_NAME.str();
  } else if (module::isCV84X6()) {
    return backend::CV84X6::LIB_KERNEL_NAME.str();
  } else if (module::isBM1690E()) {
    return backend::BM1690E::LIB_KERNEL_NAME.str();
  }
  return ""; // no kernel module
}

void BMCodegen::init(ModuleOp m, const std::string &filename, bool bmodel_only,
                     bool is_rvti) {
  this->filename = filename;
  llvm::raw_null_ostream os;
  AsmState state(m, OpPrintingFlags(), &opToLineCol);
  m->print(os, state);
  auto chip_ = module::getChip();
  auto num_device = module::getDeviceNum();
  chip = module::stringifyChip(chip_).upper();
  tensor_loc = TensorLocation(!bmodel_only, &opToLineCol, filename + ".json");
  profile_ctx = ProfileCtx(&opToLineCol, !bmodel_only);
  bm168x = BM168x::instance();
  bm168x->set_profile_dump(!bmodel_only);
  model_gen = std::make_shared<bmodel::ModelGen>();
  // add chip name
  model_gen->AddChip(chip);
  model_gen->AddNumDevice(num_device);
  auto kernel_name = getKernelModuleName(is_rvti);
  if (!kernel_name.empty()) {
    std::string root_path = getenv("TPUC_ROOT");
    std::string kernel_path = root_path + std::string("/lib/") + kernel_name;
    bmodel::Binary kernel_module =
        CreateBinaryFromFile(&(*model_gen), kernel_path);
    model_gen->AddKernelModule(kernel_name, kernel_module, is_rvti);
  }
  input_names = module::getInputs();
  output_names = module::getOutputs();
  if (module::isAddrMode(module::AddrMode::IO_RELOC)) {
    assert(module::isBM1684X());
    updateFullnetIOAddress();
  }
  hidden_names.clear();
  current_step = 0;
  current_device = 0;
  updateAllHidden();
}

void BMCodegen::run(ModuleOp s, bool embed_debug_info, bool gdma_check) {
  // record the line number of operation in module.
  DynCodegenInit();
  if (module::getDeviceNum() > 1 && module::isCV84X6()) {
    static_cast<backend::CV84X6 *>(bm168x)->dl_tpu_reset_c2c_msg_id();
  }
  // patterns for easy codegen by dynamic
  DoPatternsForDynamic(s);

  std::vector<Value> inputs;
  std::vector<Value> outputs;
  module::getInputsOutputs(s, inputs, outputs);
  bmodel::ModelGen::CASCADE_INFO_T cascade = {0, 0, ""};
  if (module::getDeviceNum() > 1) {
    module::getSubModuleId(s, cascade.device_id, cascade.step);
  }

  // checkAndUpdateHidden(inputs, outputs);

  auto coeff_addr = module::getCoeffAddr(s);
  auto coeff_size = module::getCoeffSize(s);
  auto neuron_addr = module::getNeuronAddr(s);
  auto neuron_size = module::getNeuronSize(s);
  auto io_addr = module::getIOAddr(s);
  auto io_size = module::getIOSize(s);
  auto dynamic_coeff_offset = module::getDynamicOffset(s);

  auto addr_mode = module::getAddrMode();
  typedef struct cmd_check_param {
    int64_t neuron_base_addr;
    int64_t neuron_size;
    int64_t coeff_base_addr;
    int64_t coeff_size;
    int64_t io_addr;
    int64_t io_size;
    int addr_mode;
  } cmd_check_param_t;

  cmd_check_param_t check_param = {neuron_addr,   neuron_size, coeff_addr,
                                   coeff_size,    io_addr,     io_size,
                                   (int)addr_mode};

  bm168x->dl_set_cmd_check_param((void *)&check_param, gdma_check);

  auto &builder = model_gen->Builder();
  // if tensor not in device 0, will be hidden
  auto input_tensor = CreateTensorVector(inputs, cascade.device_id);
  auto output_tensor = CreateTensorVector(outputs, cascade.device_id);
  auto coeff_mem = CreateCoeffMem(s, coeff_addr, coeff_size);
  std::vector<uint64_t> neuron_sizes = {(uint64_t)neuron_size};
  auto neuron_sizes_fb = builder.CreateVector(neuron_sizes);
  // codegen all subnet
  cmd_group_all = std::make_shared<std::vector<Offset<bmodel::CmdGroup>>>();
  std::vector<Offset<bmodel::SubNet>> subnet_v;
  auto context = std::make_unique<Context>();
  int dynamic_mode = module::isBM1684Family() ? 1 : 2;
  bool first_dynamic = false;
  uint32_t max_run_core = 1;

  s.walk<WalkOrder::PreOrder>([&](func::FuncOp func) {
    if (func == module::getMainFuncOp(s)) {
      return WalkResult::advance();
    }
    if (auto call = module::getCallOp(func)) {
      auto mode = getRunMode(func);
      int subnet_id = func->getAttrOfType<IntegerAttr>("id").getInt();
      if (subnet_id == 0 && mode == RunMode::TPU_DYNAMIC) {
        first_dynamic = true;
      }

      switch (mode) {
      case RunMode::TPU_STATIC: {
        uint32_t run_core = 1;
        profile_ctx.set_profile_start(subnet_id);
        auto subnet = CreateSubNet(s, call, run_core);
        max_run_core = std::max(max_run_core, run_core);
        subnet_v.push_back(subnet);
        profile_ctx.set_profile_end(subnet_id);
      } break;
      case RunMode::TPU_DYNAMIC: {
        uint32_t run_core = 1;
        auto subnet_ir_ = std::make_unique<SubnetIr>(dynamic_mode);
        auto subnet =
            CreateSubNet(s, call, std::move(subnet_ir_), context, run_core);
        max_run_core = std::max(max_run_core, run_core);
        subnet_v.push_back(subnet);
      } break;
      case RunMode::CPU: {
        auto subnet = CreateCPUSubNet(s, call);
        subnet_v.push_back(subnet);
      } break;
      // actually use switch subnet
      case RunMode::LOOP:
      case RunMode::SWITCH: {
        auto subnet = CreateSwitchSubNet(s, call);
        subnet_v.push_back(subnet);
      } break;
      case RunMode::MERGE: {
        auto subnet = CreateMergeSubNet(s, call);
        subnet_v.push_back(subnet);
      } break;
      default:
        llvm_unreachable("Not Implemented");
        break;
      }
    }

    return WalkResult::advance();
  });

  auto subnets = builder.CreateVector(subnet_v);
  auto cmd_group = builder.CreateVector(*cmd_group_all);
  bmodel::Binary binary_ir;
  uint32_t ir_info_len = context->get_cur_net_ir_len();
  uint32_t ir_info_len_word =
      (ir_info_len + sizeof(uint32_t) - 1) / sizeof(uint32_t);
  stage_param_t stage_param = {ir_info_len_word, 0, 0, 0, 0};
  context->set_stage_param(stage_param);
  auto stage_ir = CreateStageIRVector(
      context->get_stage_param(context->get_cur_net_idx()),
      context->get_binary_ir(),
      context->get_cur_net_offset() * sizeof(uint32_t), binary_ir);
  bmodel::NetParameterBuilder npb(builder);
  npb.add_input_tensor(input_tensor);
  npb.add_output_tensor(output_tensor);
  npb.add_ctx_addr(neuron_addr);
  npb.add_ctx_size(neuron_size);
  npb.add_ctx_sizes(std::move(neuron_sizes_fb));
  npb.add_coeff_mem(coeff_mem);
  npb.add_is_dynamic(first_dynamic);
  npb.add_n_dynamic(first_dynamic);
  npb.add_h_w_dynamic(first_dynamic);
  npb.add_cmd_group(cmd_group);
  npb.add_stage_ir(stage_ir);
  npb.add_binary_ir(&binary_ir);
  // create subnet
  npb.add_sub_net(subnets);
  npb.add_cpu_mem_size(0);
  // multi-core, max run core in all subnets
  npb.add_core_num(max_run_core);

  // io alone
  npb.add_io_addr(io_addr);
  npb.add_io_size(io_size);
  // dynamic
  npb.add_dynamic_ctx_addr(neuron_addr);
  npb.add_dynamic_coeff_offset(dynamic_coeff_offset);
  npb.add_dynamic_combined_coeff_offset(dynamic_coeff_offset);

  if (embed_debug_info && !first_dynamic) {
    auto save_profile_info = [&](StringRef pfname, auto fun) -> bool {
      llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> fileOrErr =
          llvm::MemoryBuffer::getFileOrSTDIN(pfname);
      if (std::error_code ec = fileOrErr.getError()) {
        llvm::errs() << "Could not open file: '" << pfname << "'"
                     << ec.message() << "\n";
        return false;
      }
      auto profile_data =
          model_gen->WriteBinary((*fileOrErr)->getBufferSize(),
                                 (uint8_t *)(*fileOrErr)->getBufferStart());
      fun(&profile_data);
      return true;
    };
    using namespace std::placeholders;
    int cur_net_idx = profile_ctx.get_cur_net_idx();
    save_profile_info(
        "net_" + std::to_string(cur_net_idx) + ".profile",
        std::bind(&bmodel::NetParameterBuilder::add_net_profile, &npb, _1));
    save_profile_info(
        BMCodegen::getfilename() + ".json",
        std::bind(&bmodel::NetParameterBuilder::add_tensor_loc, &npb, _1));
    if (!save_profile_info(
            "compiler_profile_0.txt",
            std::bind(&bmodel::NetParameterBuilder::add_net_stat, &npb, _1))) {
      save_profile_info(
          "compiler_profile_0.dat",
          std::bind(&bmodel::NetParameterBuilder::add_net_stat, &npb, _1));
    };
  }
  if (module::getDeviceNum() > 1) {
    // make sure the order is by step and device id
    if (cascade.step == current_step) {
      assert(cascade.device_id >= current_device);
      current_device = cascade.device_id + 1;
    } else {
      assert(cascade.step == current_step + 1 && cascade.device_id == 0);
      current_step++;
      current_device = 1;
    }
    cascade.main_name = module::getName(module::getModuleOp());
  }
  model_gen->AddNet(module::getName(s).str(), cascade, npb.Finish(),
                    static_cast<int32_t>(module::getAddrMode()));
}

void BMCodegen::store() {
  if (module::isSG2380()) {
    const char *filename = "libbmodel_cmd.so";
    char command[1024];
    snprintf(command, sizeof(command), "riscv64-unknown-linux-gnu-clang \
              -march=rv64imafdcv_zicsr_zifencei_zfh_zba_zbb_zvfh_xsfvfnrclipxfqf_xsfvfwmaccqqq_xsfvqmaccqoq_xsfvcp_xsgmat \
              -mabi=lp64d -Wno-implicit-function-declaration -g -shared -fPIC riscv_code.c -o %s",
             filename);
    if (system(command) == 0) {
      bmodel::Binary lib_backend =
          CreateBinaryFromFile(&(*model_gen), filename);
      model_gen->AddLibBackend(lib_backend);
    } else {
      llvm::errs() << "compile auto-generated riscv code error!\n";
    }
  }
  model_gen->Finish();
  model_gen->Save(filename);
}

Offset<Vector<Offset<bmodel::Shape>>>
BMCodegen::CreateShapeVector(const ArrayRef<int64_t> &shape) {
  auto &builder = model_gen->Builder();
  std::vector<Offset<bmodel::Shape>> stage_shape_v;
  std::vector<uint64_t> dims;
  for (auto dim : shape) {
    dims.push_back(dim);
  }
  auto dim_vector = builder.CreateVector(dims);
  auto shapes = bmodel::CreateShape(builder, dim_vector);
  stage_shape_v.push_back(shapes);
  return builder.CreateVector(stage_shape_v);
}

std::shared_ptr<bmodel::RelEntry>
BMCodegen::CreateTensorRelentry(const uint64_t &addr, const uint64_t &bytes) {
  for (u32 id = 0; id < fullnet_io_addrs.size(); id++) {
    if (addr >= fullnet_io_addrs[id].first &&
        addr < fullnet_io_addrs[id].second) {
      assert(addr + bytes <= fullnet_io_addrs[id].second);
      return std::make_shared<bmodel::RelEntry>(
          id, (u32)(addr - fullnet_io_addrs[id].first), 0);
    }
  }
  return nullptr;
}

Offset<Vector<Offset<bmodel::Tensor>>>
BMCodegen::CreateTensorVector(const std::vector<Value> &values, int devid) {
  auto &builder = model_gen->Builder();
  std::vector<Offset<bmodel::Tensor>> tensor_v;
  int index = 0;
  for (auto v : values) {
    auto s_name = module::getName(v);
    auto v_name = s_name.str();
    auto type = module::getStorageType(v);
    auto shape = module::getShape(v);
    auto data_type = BM168x::getDataType(type);
    auto gmem_stmode = BM168x::getStoreMode(v);
    // shape info
    auto name = builder.CreateString(v_name);
    auto stage_shape = CreateShapeVector(shape);
    bmodel::TensorBuilder tb(builder);
    tb.add_name(name);
    tb.add_data_type(data_type);
    tb.add_gmem_stmode(gmem_stmode);
    tb.add_shape(stage_shape);
    if (isHiddenTensor(s_name)) {
      tb.add_hidden(0);
    } else if (isSpecialInputTensor(s_name)) {
      tb.add_hidden(3);
      std::string suffix = "_" + std::to_string(devid);
      auto ss_name = s_name.substr(0, s_name.size() - suffix.size());
      auto in_iter =
          std::find(input_names->begin(), input_names->end(), ss_name);
      tb.add_index(std::distance(input_names->begin(), in_iter));
    } else if (isSpecialOutputTensor(s_name)) {
      tb.add_hidden(4);
      std::string suffix = "_" + std::to_string(devid);
      auto ss_name = s_name.substr(0, s_name.size() - suffix.size());
      auto out_iter =
          std::find(output_names->begin(), output_names->end(), ss_name);
      tb.add_index(std::distance(output_names->begin(), out_iter));
    } else {
      auto in_iter =
          std::find(input_names->begin(), input_names->end(), s_name);
      auto out_iter =
          std::find(output_names->begin(), output_names->end(), s_name);
      if (in_iter != input_names->end()) {
        tb.add_hidden(1); // input
        tb.add_index(std::distance(input_names->begin(), in_iter));
      } else if (out_iter != output_names->end()) {
        tb.add_hidden(2); // output
        tb.add_index(std::distance(output_names->begin(), out_iter));
      } else {
        tb.add_hidden(5); // others
        // llvm_unreachable("tensor should be input/output here");
      }
    }

    /*
+--------------------------+     +-----------------------------------------+
| TPU_LAYER (MEM_TYPE_ALL) | --> | (MEM_TYPE_ALL) CPU_LAYER (MEM_TYPE_ALL) |
+--------------------------+     +-----------------------------------------+
                                                  |
                                                  |
                                                  |
                                                  |
                                                  |
                                                  |
                                                  |
                                                  v
                                 +-----------------------------------------+
                                 |        (MEM_TYPE_ALL) TPU_LAYER)        |
                                 +-----------------------------------------+
     */
    float scale = 1.0f;
    int zero_point = 0;
    if (module::isUniformQuantized(v)) {
      auto qtype = module::getUniformQuantizedType(v);
      scale = qtype.getScale();
      if (isa<top::InputOp>(v.getDefiningOp())) {
        scale = 1.0 / qtype.getScale();
      }
      zero_point = qtype.getZeroPoint();
      tb.add_scale(scale);
      tb.add_zero_point(zero_point);
    } else {
      tb.add_scale(scale);
    }
    if (!tensor_is_cpu.count(v_name) || tensor_is_cpu[v_name].empty()) {
      tb.add_mem_type(MEM_TYPE_TPU);
    } else {
      int mem_type = 0;
      for (int i = 0; i < tensor_is_cpu[v_name].size(); i++) {
        mem_type |= tensor_is_cpu[v_name][i] ? MEM_TYPE_ALL : MEM_TYPE_TPU;
      }
      tb.add_mem_type(mem_type);
    }
    tb.add_device_addr(module::getAddress(v));
    tb.add_size(Arch::get_gmem_bytes(v));
    auto relentry =
        CreateTensorRelentry(module::getAddress(v), module::getBytes(v));
    if (relentry) {
      tb.add_relentry(relentry.get());
    }
    tensor_v.push_back(tb.Finish());
    ++index;
  }
  return builder.CreateVector(tensor_v);
}

Offset<bmodel::CoeffMem> BMCodegen::CreateCoeffMem(ModuleOp s,
                                                   uint64_t coeff_addr,
                                                   uint64_t coeff_size) {
  if (coeff_size == 0) {
    return 0;
  }
  auto &builder = model_gen->Builder();
  std::vector<location_t> added_locations;
  std::vector<Offset<bmodel::Location>> locations;
  for (auto func : s.getOps<FuncOp>()) {
    func.walk([&](top::WeightOp op) {
      auto v = op.getOutput();
      auto addr = module::getAddress(v);
      auto size = align_up(module::getBytes(v), BM168x::ALIGNMENT);
      if (size == 0 || addr < coeff_addr ||
          (addr + size) > (coeff_addr + coeff_size)) {
        return;
      }
      if (op.getPath().has_value() == false) {
        return;
      }
      auto name = builder.CreateString(op.getPath().value().str());
      bmodel::LocationBuilder lb(builder);
      lb.add_name(name);
      lb.add_offset(addr - coeff_addr);
      lb.add_size(size);
      locations.push_back(lb.Finish());
    });
  }
  auto coeff_location = builder.CreateVector(locations);
  auto data_u8 = std::make_shared<std::vector<uint8_t>>(coeff_size, 0);
  uint64_t total_size_ = 0;
  for (auto func : s.getOps<FuncOp>()) {
    func.walk([&](top::WeightOp weightOp) {
      auto data = weightOp.read_as_byte();
      uint64_t offset = module::getAddress(weightOp.getOutput()) - coeff_addr;
      memcpy(data_u8->data() + offset, data->data(), data->size());
      total_size_ += align_up((int64_t)data->size(), BM168x::ALIGNMENT);
    });
  }
  if (total_size_ != coeff_size) {
    llvm::errs() << "Warning: coeff size is not correct\n";
  }
  auto sha256 = llvm::SHA256::hash(llvm::ArrayRef(data_u8->data(), coeff_size));
  auto binary_coeff = model_gen->WriteBinary(coeff_size, data_u8->data());
  auto coeff_sha256 = builder.CreateVector(sha256.data(), sha256.size());
  bmodel::CoeffMemBuilder cmb(builder);
  cmb.add_address(coeff_addr);
  cmb.add_check_code(coeff_sha256);
  cmb.add_binary_coeff(&binary_coeff);
  cmb.add_location(coeff_location);
  return cmb.Finish();
}

std::shared_ptr<std::vector<Offset<bmodel::CmdGroup>>>
BMCodegen::CreateCmdGroupVector() {
  auto cmd_group_v = std::make_shared<std::vector<Offset<bmodel::CmdGroup>>>();
  auto gdma_ptr = (uint8_t *)bm168x->get_inst_data("gdma:0:0");
  auto bdc_ptr = (uint8_t *)bm168x->get_inst_data("tiu:0:0");
  int bdc_offset = 0, gdma_offset = 0;
  for (int group_idx = 0; group_idx < bm168x->get_group_number(); group_idx++) {
    auto bdc_num = bm168x->get_inst_number_per_group("tiu:0:0", group_idx);
    auto gdma_num = bm168x->get_inst_number_per_group("gdma:0:0", group_idx);
    bmodel::Binary binary_bdc;
    bmodel::Binary binary_gdma;
    auto bdc_len = bm168x->get_bdc_len(bdc_num, group_idx);
    if (bdc_num != 0) {
      binary_bdc = model_gen->WriteBinary(bdc_len, bdc_ptr + bdc_offset);
      bdc_offset += bdc_len;
    }
    auto gdma_len = bm168x->get_gdma_len(gdma_num, group_idx);
    std::shared_ptr<std::vector<bmodel::RelEntry>> cmd_reloc_entries;
    if (gdma_num != 0) {
      binary_gdma = model_gen->WriteBinary(gdma_len, gdma_ptr + gdma_offset);
      cmd_reloc_entries =
          CreateGdmaRelEntryVector(gdma_num, gdma_ptr + gdma_offset);
      gdma_offset += gdma_len;
    }
    Offset<Vector<const bmodel::RelEntry *>> reloc_entries_v;
    if (cmd_reloc_entries) {
      reloc_entries_v = model_gen->Builder().CreateVectorOfStructs(
          cmd_reloc_entries->data(), cmd_reloc_entries->size());
      llvm::outs() << "[io_reloc] TOTALLY " << cmd_reloc_entries->size()
                   << " reloc entries\n";
    }
    bmodel::CmdGroupBuilder cgb(model_gen->Builder());
    cgb.add_bdc_num(bdc_num);
    cgb.add_gdma_num(gdma_num);
    cgb.add_bdc_cmd_byte(bdc_len);
    cgb.add_gdma_cmd_byte(gdma_len);
    if (bdc_num != 0) {
      cgb.add_binary_bdc(&binary_bdc);
    }
    if (gdma_num != 0) {
      cgb.add_binary_gdma(&binary_gdma);
    }
    if (cmd_reloc_entries) {
      cgb.add_reloc_entries(reloc_entries_v);
    }
    cmd_group_v->push_back(cgb.Finish());
  }
  if (cmd_group_v->size() == 0) {
    return 0;
  }
  return std::move(cmd_group_v);
}

// IO_RELOC: cmd-io-addr will be relocated to user-io-addr.
std::shared_ptr<std::vector<bmodel::RelEntry>>
BMCodegen::CreateGdmaRelEntryVector(u32 cmd_num, u8 *cmd_buffer) {
  if (!module::isAddrMode(module::AddrMode::IO_RELOC))
    return nullptr;
  using RelEntryVec = std::vector<bmodel::RelEntry>;
  auto reloc_entries_v = std::make_shared<RelEntryVec>();
  auto get_gdma_cmd_len = []() -> u32 {
    return 96;
  }; // for 1684x, except sys-end cmd.
  auto try_add_reloc_entry =
      [this](std::shared_ptr<RelEntryVec> reloc_entries_v, u64 ori_addr,
             u64 cmd_offset) -> bool {
    for (u32 id = 0; id < fullnet_io_addrs.size(); id++) {
      if (ori_addr >= fullnet_io_addrs[id].first &&
          ori_addr < fullnet_io_addrs[id].second) {
        bmodel::RelEntry rel_entry(
            id, (u32)(ori_addr - fullnet_io_addrs[id].first), cmd_offset);
        reloc_entries_v->push_back(rel_entry);
        return true; // success.
      }
    }
    return false;
  };
  // walk through each cmd (except sys-end cmd).
  u32 cmd_cur = 0;
  for (u32 cmd_idx = 0; cmd_idx < cmd_num - 1; cmd_idx++) {
    u32 cmd_bytes = get_gdma_cmd_len();
    u32 *cmd = reinterpret_cast<u32 *>(cmd_buffer + cmd_cur);
    u64 src_addr = (u64)(cmd[17] & 0xff) << 32 | ((u64)cmd[16]);
    try_add_reloc_entry(reloc_entries_v, src_addr, cmd_cur + 64);
    u64 dst_addr = (u64)(cmd[19] & 0xff) << 32 | ((u64)cmd[18]);
    try_add_reloc_entry(reloc_entries_v, dst_addr, cmd_cur + 72);
    u32 cmd_type = cmd[1] & 0xf;
    if (cmd_type == 2 || cmd_type == 7 || cmd_type == 8) {
      u64 index_addr = ((u64)(cmd[21] & 0xff) << 32 | ((u64)cmd[20]));
      try_add_reloc_entry(reloc_entries_v, index_addr, cmd_cur + 80);
    }
    cmd_cur += cmd_bytes;
  }
  return reloc_entries_v;
}

std::shared_ptr<std::vector<bmodel::Binary>>
BMCodegen::CreateCmdVector(const char *engine_name) {
  auto cmd_v = std::make_shared<std::vector<bmodel::Binary>>();
  // auto &builder = model_gen->Builder();
  auto inst_ptr = (uint8_t *)bm168x->get_inst_data(engine_name);

  auto inst_num = bm168x->get_inst_number_per_group(engine_name, 0);
  auto inst_len = bm168x->get_inst_size(engine_name);
  if (inst_ptr == nullptr || inst_num == 0)
    return cmd_v;
  // auto binary_engine_cmd = std::make_shared<bmodel::Binary>();
  // if (inst_num != 0) {
  bmodel::Binary binary_engine_cmd;
  binary_engine_cmd = model_gen->WriteBinary(inst_len, inst_ptr);
  cmd_v->push_back(binary_engine_cmd);
  return cmd_v;
}

Offset<bmodel::SwitchParam>
BMCodegen::CreateSwitchParamVector(vector<int> &output_from,
                                   vector<int> &output_branch) {
  auto &builder = model_gen->Builder();
  auto out_from = builder.CreateVector(output_from);
  auto out_branch = builder.CreateVector(output_branch);
  bmodel::SwitchParamBuilder mpb(builder);
  mpb.add_output_from(out_from);
  mpb.add_output_branch(out_branch);
  return mpb.Finish();
}

Offset<bmodel::MergeParam>
BMCodegen::CreateMergeParamVector(vector<vector<int>> &output_from) {
  auto &builder = model_gen->Builder();
  vector<Offset<Vector<int>>> indice_v;
  for (auto &indice : output_from) {
    indice_v.push_back(builder.CreateVector(indice));
  }
  vector<Offset<bmodel::OutputFrom>> output_from_v;
  for (auto idx : indice_v) {
    bmodel::OutputFromBuilder ofb(builder);
    ofb.add_indice(idx);
    output_from_v.push_back(ofb.Finish());
  }
  auto output_froms = builder.CreateVector(output_from_v);
  bmodel::MergeParamBuilder mpb(builder);
  mpb.add_output_from(output_froms);
  return mpb.Finish();
}

void BMCodegen::codegen_for_overlap_ops(
    std::map<int64_t, std::vector<Operation *>> cur_other_downs,
    std::map<int64_t, std::vector<Operation *>> cur_other_ups,
    Operation *prev_op, Operation *next_op, int64_t cur_ts,
    bool first_compute_loop, bool last_compute_loop) {

  local_sec_info_t sec_info;
  if (last_compute_loop) {
    auto iter = cur_other_ups.find(cur_ts);
    if (iter != cur_other_ups.end()) {
      auto castOp = cast<GroupOp>(next_op);
      auto next_group_type = static_cast<group_type_t>(castOp.getGroupType());
      auto &cur_ops = iter->second;
      for (auto op : cur_ops) {
        auto lgOp = cast<LocalGenInterfaceDecorator>(op);
        auto pid_node = (CMD_ID_NODE *)(*BM168x::instance())->bdc_node;
        if (isa<LoadOp, StoreOp>(op)) {
          pid_node = (CMD_ID_NODE *)(*BM168x::instance())->gdma_node;
        }
        BM168x::instance()->dl_set_cmd_id_prefix(pid_node,
                                                 gen_op_id(op).c_str());
        lgOp.assign_sec_info(0l, 0l, 0l, 0l, 0l, next_group_type, sec_info);
        LLVM_DEBUG(llvm::dbgs()
                   << "codegen op: '" << module::getName(lgOp) << "'\n");
        profile_ctx.log_local_layer(op, 0, 0);
        lgOp.codegen_local_bm168x(0l, 0l, 0l, 0l, 0l, next_group_type,
                                  sec_info);
      }
    }
  }

  if (first_compute_loop) {
    auto iter = cur_other_downs.find(cur_ts);
    if (iter != cur_other_downs.end()) {
      auto castOp = cast<GroupOp>(prev_op);
      auto prev_group_type = static_cast<group_type_t>(castOp.getGroupType());
      auto nsecs = castOp.getNsecs();
      auto hsecs = castOp.getHsecs();
      auto dsecs = castOp.getDsecs();
      auto wsecs = castOp.getWsecs();
      auto csecs = castOp.getCsecs();
      auto &cur_ops = iter->second;
      for (auto op : cur_ops) {
        auto lgOp = cast<LocalGenInterfaceDecorator>(op);
        auto pid_node = (CMD_ID_NODE *)(*BM168x::instance())->bdc_node;
        if (isa<LoadOp, StoreOp>(op)) {
          pid_node = (CMD_ID_NODE *)(*BM168x::instance())->gdma_node;
        }
        BM168x::instance()->dl_set_cmd_id_prefix(pid_node,
                                                 gen_op_id(op).c_str());
        lgOp.assign_sec_info(nsecs - 1, csecs - 1, hsecs - 1, dsecs - 1,
                             wsecs - 1, prev_group_type, sec_info);
        LLVM_DEBUG(llvm::dbgs()
                   << "codegen op: '" << module::getName(lgOp) << "'\n");
        profile_ctx.log_local_layer(op, nsecs - 1, hsecs - 1);
        lgOp.codegen_local_bm168x(nsecs - 1, csecs - 1, hsecs - 1, dsecs - 1,
                                  wsecs - 1, prev_group_type, sec_info);
      }
    }
  }
}

void BMCodegen::codegen_for_group(GroupOp gOp, Operation *prev_op,
                                  Operation *next_op) {

  auto nsecs = gOp.getNsecs();
  auto hsecs = gOp.getHsecs();
  auto dsecs = gOp.getDsecs();
  auto wsecs = gOp.getWsecs();
  auto csecs = gOp.getCsecs();
  auto swpipl_stage_num = gOp.getSwpiplStageNum();
  auto &body = gOp.getBody().front();
  auto flow = module::getI64Array(gOp.getFlow());
  auto group_type = static_cast<group_type_t>(gOp.getGroupType());
  // 1. restore timestep_table from flow
  std::vector<std::vector<int64_t>> timestep_table;
  std::vector<int64_t> ts_row;
  int64_t max_id = 0;
  for (size_t i = 1; i < flow->size(); ++i) {
    if (flow->at(i) < 0) {
      timestep_table.push_back(ts_row);
      ts_row.clear();
      continue;
    }
    ts_row.push_back(flow->at(i));
    max_id = std::max(max_id, flow->at(i));
  }
  timestep_table.push_back(ts_row);
  // 2. create a vector to map id to op
  std::vector<Operation *> group_ops(max_id + 1);
  body.walk([&](Operation *op) {
    if (auto lgOp = dyn_cast<LocalGenInterface>(op)) {
      auto ginfo = lgOp.getGroupInfo((int64_t)0, (int64_t)0, (int64_t)0,
                                     (int64_t)0, (int64_t)0);
      group_ops[ginfo.id] = op;
    }
  });
  // 3. recover overlap ops that will be executed in this group
  int64_t tmp_ts = 0;
  // <timestep_idx, prev_group_op>
  std::map<int64_t, std::vector<Operation *>> cur_other_downs;
  if (auto castOp = dyn_cast_or_null<GroupOp>(prev_op)) {
    auto other_down_overlap_op =
        module::getI64Array(gOp.getOtherDownOverlapOp());

    auto &prev_body = castOp.getBody().front();
    for (size_t i = 0; i < other_down_overlap_op->size(); ++i) {
      if (other_down_overlap_op->at(i) < 0) {
        tmp_ts = -other_down_overlap_op->at(i) - 1;
        cur_other_downs[tmp_ts] = std::vector<Operation *>();
      } else {
        int64_t id = other_down_overlap_op->at(i);
        prev_body.walk([&](Operation *op) {
          if (auto lgOp = dyn_cast<LocalGenInterface>(op)) {
            auto ginfo = lgOp.getGroupInfo((int64_t)0, (int64_t)0, (int64_t)0,
                                           (int64_t)0, (int64_t)0);
            if (ginfo.id == id) {
              cur_other_downs[tmp_ts].push_back(op);
            }
          }
        });
      }
    }
  }
  // <timestep_idx, next_group_op>
  std::map<int64_t, std::vector<Operation *>> cur_other_ups;
  if (auto castOp = dyn_cast_or_null<GroupOp>(next_op)) {
    auto other_up_overlap_op = module::getI64Array(gOp.getOtherUpOverlapOp());
    auto &next_body = castOp.getBody().front();
    for (size_t i = 0; i < other_up_overlap_op->size(); ++i) {
      if (other_up_overlap_op->at(i) < 0) {
        tmp_ts = -other_up_overlap_op->at(i) - 1;
        cur_other_ups[tmp_ts] = std::vector<Operation *>();
      } else {
        int64_t id = other_up_overlap_op->at(i);
        next_body.walk([&](Operation *op) {
          if (auto lgOp = dyn_cast<LocalGenInterface>(op)) {
            auto ginfo = lgOp.getGroupInfo((int64_t)0, (int64_t)0, (int64_t)0,
                                           (int64_t)0, (int64_t)0);
            if (ginfo.id == id) {
              cur_other_ups[tmp_ts].push_back(op);
            }
          }
        });
      }
    }
  }

  auto self_up_overlap_op = module::getI64Array(gOp.getSelfUpOverlapOp());
  auto self_down_overlap_op = module::getI64Array(gOp.getSelfDownOverlapOp());

  // 4. codegen for group
  int64_t stage_idx = 0;
  int64_t draining_idx = 0;
  bool draining_period = false;
  SoftwarePipeline timestep_swpipl;
  local_sec_info_t sec_info;
  int64_t timestep_num = timestep_table.size();
  // multi-core-setup
  auto core_num = module::getCoreNum();
  bool useMuliCore = core_num > 1;
  auto secs = nsecs * csecs * dsecs * hsecs * wsecs;
  auto max_task_per_core = (secs + core_num - 1) / core_num;
  int core_id = 0;
  auto multi_core = dyn_cast<MultiCoreInterface>(bm168x);
  useMuliCore &= (secs > 1) && multi_core;
  if (useMuliCore)
    setupMultiCoreCodegen();
  // multi-core-setup END
  int cur_core_id = 0;
  for (uint64_t nstep = 0, cstep = 0, hstep = 0, dstep = 0, wstep = 0;
       nstep < nsecs || draining_period;) {
    if (useMuliCore && stage_idx == 0) {
      cur_core_id = core_id;
      multi_core->useCore(core_id++);
      multi_core->syncAll();
    }
    // llvm::dbgs() << "core_id: " << cur_core_id << ", stage_idx: " <<
    // stage_idx
    //              << ", draining_idx: " << draining_idx << ", nstep: " <<
    //              nstep
    //              << ", cstep: " << cstep << ", hstep: " << hstep
    //              << ", dstep: " << dstep << ", wstep: " << wstep
    //              << ", draining_period: " << draining_period << "\n";
    /* add for software pipeline */
    timestep_swpipl.write_swloop_buffer(nstep, cstep, hstep, dstep, wstep,
                                        swpipl_stage_num);
    for (int64_t ts = 0; ts < timestep_num; ++ts) {
      bm168x->divide_sync_id();
      auto cur_op_ids = timestep_table[ts];
      for (auto id : cur_op_ids) {

        auto lgOp = cast<LocalGenInterfaceDecorator>(group_ops[id]);
        auto ginfo = lgOp.getGroupInfo(nstep, hstep, dstep, wstep, cstep);
        if ((!draining_period && ginfo.stage > stage_idx) ||
            (draining_period &&
             (ginfo.stage < draining_idx || ginfo.stage > stage_idx))) {
          continue;
        }
        const tensor_step_t *tensor_step =
            timestep_swpipl.read_swloop_buffer(ginfo.stage);

        // only consider first loop load
        if (stage_idx == 0 &&
            std::find(self_up_overlap_op->begin(), self_up_overlap_op->end(),
                      id) != self_up_overlap_op->end()) {
          continue;
        }
        // only consider last loop store
        if (draining_period && draining_idx == 2 &&
            std::find(self_down_overlap_op->begin(),
                      self_down_overlap_op->end(),
                      id) != self_down_overlap_op->end()) {
          continue;
        }

        ginfo = lgOp.getGroupInfo(tensor_step->nstep, tensor_step->hstep,
                                  tensor_step->dstep, tensor_step->wstep,
                                  tensor_step->cstep);
        if (ginfo.overstepped == false || stage_idx == ginfo.stage) {
          ginfo.overstepped = true;
          auto pid_node = (CMD_ID_NODE *)(*BM168x::instance())->bdc_node;
          if (isa<LoadOp, StoreOp>(*group_ops[id])) {
            pid_node = (CMD_ID_NODE *)(*BM168x::instance())->gdma_node;
          }
          BM168x::instance()->dl_set_cmd_id_prefix(
              pid_node, gen_op_id(group_ops[id]).c_str());
          lgOp.assign_sec_info(tensor_step->nstep, tensor_step->cstep,
                               tensor_step->hstep, tensor_step->dstep,
                               tensor_step->wstep, group_type, sec_info);
          LLVM_DEBUG(llvm::dbgs()
                     << "codegen op: '" << module::getName(lgOp) << "'\n");
          auto op = group_ops[id];
          profile_ctx.log_local_layer(op, tensor_step->nstep,
                                      tensor_step->hstep);
          lgOp.codegen_local_bm168x(tensor_step->nstep, tensor_step->cstep,
                                    tensor_step->hstep, tensor_step->dstep,
                                    tensor_step->wstep, group_type, sec_info);
        }
      } // ops, include Load/Store op

      // process overlap ops
      bool first_compute_loop = stage_idx == 1;
      bool last_compute_loop = (draining_period && draining_idx == 1);
      codegen_for_overlap_ops(cur_other_downs, cur_other_ups, prev_op, next_op,
                              ts, first_compute_loop, last_compute_loop);

      bm168x->merge_sync_id();
    } // timestep

    if (!draining_period) {
      cstep++;
      if (cstep >= csecs) {
        cstep = 0;
        wstep++;
      }
      if (wstep >= wsecs) {
        wstep = 0;
        hstep++;
      }
      if (hstep >= hsecs) {
        hstep = 0;
        dstep++;
      }
      if (dstep >= dsecs) {
        dstep = 0;
        nstep++;
        if (nstep >= nsecs) { // && swpipl_stage_num > 1
          draining_period = true;
        }
      }
      if (useMuliCore && ((stage_idx + 1) % max_task_per_core) == 0 &&
          nstep < nsecs) {
        draining_period = true;
        draining_idx = 0;
      }
    }
    stage_idx++;
    if (draining_period) {
      draining_idx++;
      if (draining_idx >= swpipl_stage_num) {
        draining_period = false;
        stage_idx = 0;
        draining_idx = 0;
        if (useMuliCore) {
          multi_core->syncAll();
        }
      }
    }
  }
  { // consume all the MSG send/wait.
    for (; useMuliCore && core_id < core_num; core_id++) {
      multi_core->useCore(core_id);
      multi_core->syncAll();
      multi_core->syncAll();
    }
    if (useMuliCore)
      multi_core->useCore(0);
  }
}

void BMCodegen::codegen_for_group2(GroupOp gOp, int &syncall_num,
                                   std::pair<int, int> &core_num_idx) {
  llvm::errs() << "codegen_for_group2 start\n";
  auto first_op_name = module::getName(gOp.getResult(0)).str();
  if (module::isDebugCmdEnable("skip_group_codegen_with_first_name_" +
                               first_op_name)) {
    return;
  }

  bool valid_softmax_group = true, first_mm = true;
  for (Operation &op : gOp.getBody().front().getOperations()) {
    if (!isa<tpu::SoftmaxOp, tpu::MatMulOp, StoreOp, LoadOp, YieldOp,
             SliceMergeOp, LoadToL2MOp>(op)) {
      valid_softmax_group = false;
      break;
    }
    if (isa<tpu::MatMulOp>(op)) {
      if (!first_mm) {
        if (op.getAttr(LocalGenInterface::kLayerGroupAttrName)
                .cast<tpu::LayerGroupAttr>()
                .getHSlice()
                .size() == 1) {
          valid_softmax_group = false;
        }
        break;
      }
      first_mm = false;
    }
  }

  auto group_type = static_cast<group_type_t>(gOp.getGroupType());
  auto run_core_id = *module::getI64Array(gOp.getRunCoreId());
  auto multi_core = dyn_cast<MultiCoreInterface>(bm168x);
  local_sec_info_t sec_info;
  bool have_more_groupOp =
      isa<SliceMergeOp>(*(gOp.getResult(0).getUsers().begin())) ? true : false;
  bool useMuliCore =
      (run_core_id.size() > 1 || have_more_groupOp) && multi_core;
  int tmp_syncall_num = 0;

  std::map<int, std::vector<std::vector<int>>> map_core_slice_ncdhw;
  for (auto id : run_core_id) {
    map_core_slice_ncdhw[id] = std::vector<std::vector<int>>();
  }

  auto core_slice_ncdhw = *module::getI64Array(gOp.getCoreSliceNcdhw());
  assert(core_slice_ncdhw.size() % (6 * run_core_id.size()) == 0);
  int slice_num_per_core = core_slice_ncdhw.size() / (6 * run_core_id.size());
  int offset = 0;
  for (auto id : run_core_id) {
    for (int j = 0; j < slice_num_per_core; j++) {
      std::vector<int> nchwd_idx;
      for (int k = 0; k < 5; k++) {
        nchwd_idx.push_back(core_slice_ncdhw[offset++]);
      }
      offset++;
      map_core_slice_ncdhw[id].push_back(nchwd_idx);
    }
  }

  bool first_core = true;
  if (valid_softmax_group) {
    llvm::errs() << "valid_softmax_group\n";
    std::vector<Operation *> tmp_ops;
    std::vector<std::vector<Operation *>> new_pipeline_ops;
    bool first_mm = true, second_mm_ts_finish = true;
    int his_timestep_idx = -1, timestep_idx;
    Operation *mm_storeOp = nullptr;
    for (Operation &op : gOp.getBody().front().getOperations()) {
      if (isa<YieldOp, SliceMergeOp>(op)) {
        continue;
      }
      if (isa<MoveOp>(op)) {
        timestep_idx = op.getAttr("ts_id").cast<IntegerAttr>().getInt();
      } else if (isa<LoadToL2MOp>(op)) {
        timestep_idx = op.getAttr("id").cast<IntegerAttr>().getInt();
      } else {
        assert(op.hasAttr(LocalGenInterface::kLayerGroupAttrName));
        auto g_param = op.getAttr(LocalGenInterface::kLayerGroupAttrName)
                           .cast<tpu::LayerGroupAttr>();
        timestep_idx = g_param.getId();
      }
      if (isa<tpu::MatMulOp>(op)) {
        if (first_mm) {
          first_mm = false;
        } else {
          second_mm_ts_finish = false;
          mm_storeOp = *(op.getUsers().begin());
          // A stream has multiple slices, 2 in a group,
          // and only the second one needs column segmentation to clone matmul
          // op
          first_mm = true;
          int h_slice_size = op.getAttr(LocalGenInterface::kLayerGroupAttrName)
                                 .cast<tpu::LayerGroupAttr>()
                                 .getHSlice()
                                 .size();
          for (int i = 0; i < h_slice_size; i++) {
            if (i < h_slice_size - 1) {
              tmp_ops.push_back(op.getOperand(1).getDefiningOp());
            }
            tmp_ops.push_back(&op);
            if (i != 0) {
              tmp_ops.push_back(mm_storeOp);
            }
            new_pipeline_ops.push_back(tmp_ops);
            tmp_ops.clear();
          }
          continue;
        }
      }
      if (timestep_idx != his_timestep_idx && his_timestep_idx != -1) {
        if (!second_mm_ts_finish) {
          auto &it = new_pipeline_ops.back();
          it.insert(it.end(), tmp_ops.begin(), tmp_ops.end());
          second_mm_ts_finish = true;
        } else {
          new_pipeline_ops.push_back(tmp_ops);
        }
        tmp_ops.clear();
      }
      tmp_ops.push_back(&op);
      his_timestep_idx = timestep_idx;
    }

    for (auto [timestep_idx, op2] : llvm::enumerate(new_pipeline_ops)) {
      for (auto op3 : op2) {
        llvm::errs() << "timestep_idx:" << timestep_idx << show_op_info(op3)
                     << "\n";
      }
    }
    for (auto id : run_core_id) {
      llvm::errs() << " codegen for run_core_id:" << id << "\n";
      core_num_idx.second++;
      bool async_status = false;
      int timestep_idx_his = -1;
      if (useMuliCore) {
        multi_core->useCore(id);
        llvm::errs() << "useCore:" << id << "\n";
        multi_core->syncAll();
        llvm::errs() << "first syncAll\n";
      }
      std::vector<Operation *> vec_loadToL2mOp;
      for (auto [timestep_idx, op2] : llvm::enumerate(new_pipeline_ops)) {
        for (auto op : op2) {
          if (isa<YieldOp, SliceMergeOp>(op)) {
            continue;
          }

          std::vector<int> ncdhw_steps;
          if (!isa<LoadToL2MOp>(op)) {
            auto g_param = op->getAttr(LocalGenInterface::kLayerGroupAttrName)
                               .cast<tpu::LayerGroupAttr>();
            ncdhw_steps = map_core_slice_ncdhw[id][g_param.getSliceIdx()];
          }
          if (timestep_idx != timestep_idx_his) {
            if (async_status) {
              bm168x->merge_sync_id();
              llvm::errs() << "merge_sync_id\n";
            }
            if (timestep_idx_his != -1) {
              for (auto it2 : vec_loadToL2mOp) {
                auto castOp = dyn_cast<tpu::LoadToL2MOp>(*it2);
                castOp.codegen_only_for_LoadToL2MOp(core_num_idx);
              }
              if (vec_loadToL2mOp.size()) {
                if (first_core) {
                  tmp_syncall_num++;
                }
                multi_core->syncAll();
                llvm::errs() << "syncAll for loadToL2mOp\n";
                vec_loadToL2mOp.clear();
              }
            }
            bm168x->divide_sync_id();
            llvm::errs() << "divide_sync_id\n";
            timestep_idx_his = timestep_idx;
            async_status = true;
          }
          llvm::errs() << " codegen, for " << show_op_info(op) << "\n";
          if (isa<LoadToL2MOp>(op)) {
            vec_loadToL2mOp.push_back(op);
            continue;
          }
          auto pid_node = (CMD_ID_NODE *)(*BM168x::instance())->bdc_node;
          if (isa<LoadOp, StoreOp>(op)) {
            pid_node = (CMD_ID_NODE *)(*BM168x::instance())->gdma_node;
          }
          BM168x::instance()->dl_set_cmd_id_prefix(pid_node,
                                                   gen_op_id(op).c_str());
          auto lgOp = cast<LocalGenInterfaceDecorator>(op);
          lgOp.assign_sec_info(ncdhw_steps[0], ncdhw_steps[1], ncdhw_steps[3],
                               ncdhw_steps[2], ncdhw_steps[4], group_type,
                               sec_info);
          lgOp.codegen_local_bm168x(ncdhw_steps[0], ncdhw_steps[1],
                                    ncdhw_steps[3], ncdhw_steps[2],
                                    ncdhw_steps[4], group_type, sec_info);
        }
      }
      if (syncall_num > 0) {
        for (int i = 0; i < syncall_num - tmp_syncall_num; i++) {
          multi_core->syncAll();
          llvm::errs() << "extra syncAll, for core:" << id << "\n";
        }
      } else {
        syncall_num = tmp_syncall_num;
      }
      bm168x->merge_sync_id();
      llvm::errs() << "merge_sync_id\n";
      if (useMuliCore) {
        multi_core->syncAll();
        llvm::errs() << "last syncAll\n";
      }
      first_core = false;
    }
    return;
  }

  for (auto id : run_core_id) {
    llvm::errs() << " codegen for run_core_id:" << id << "\n";
    core_num_idx.second++;
    bool async_status = false;
    int timestep_idx_his = -1;
    if (useMuliCore) {
      multi_core->useCore(id);
      llvm::errs() << "useCore:" << id << "\n";
      multi_core->syncAll();
      llvm::errs() << "first syncAll\n";
    }
    std::vector<Operation *> vec_loadToL2mOp;
    for (Operation &op : gOp.getBody().front().getOperations()) {
      if (isa<SliceMergeOp>(op)) {
        continue;
      }
      if (isa<YieldOp>(op)) {
        bm168x->merge_sync_id();
        llvm::errs() << "merge_sync_id\n";
        for (auto v : op.getOperands()) {
          auto storeOp = v.getDefiningOp();
          if (isa<SliceMergeOp>(storeOp)) {
            storeOp = storeOp->getOperand(0).getDefiningOp();
          }
          if (!module::isNone(dyn_cast<StoreOp>(storeOp).getBuffer())) {
            multi_core->syncAll();
            llvm::errs() << "syncAll store_to_l2m_op\n";
            codegen_for_store_to_l2m_op(storeOp, core_num_idx);
          }
        }
        continue;
      }

      std::vector<int> ncdhw_steps = {0, 0, 0, 0, 0};
      int timestep_idx = -1, slice_idx = -1;
      bool can_merge = false;
      if (isa<MoveOp>(op)) {
        timestep_idx = op.getAttr("ts_id").cast<IntegerAttr>().getInt();
      } else if (isa<LoadToL2MOp>(op)) {
        timestep_idx = op.getAttr("id").cast<IntegerAttr>().getInt();
      } else {
        assert(op.hasAttr(LocalGenInterface::kLayerGroupAttrName));
        auto g_param = op.getAttr(LocalGenInterface::kLayerGroupAttrName)
                           .cast<tpu::LayerGroupAttr>();
        timestep_idx = g_param.getId();
        slice_idx = g_param.getSliceIdx();
        ncdhw_steps = map_core_slice_ncdhw[id][slice_idx];
        can_merge = g_param.getCanMerge();
      }

      assert(timestep_idx >= 0);
      if (timestep_idx != timestep_idx_his) {
        if (async_status && !can_merge) {
          bm168x->merge_sync_id();
          llvm::errs() << "merge_sync_id\n";
        }
        if (timestep_idx_his != -1) {
          for (auto it2 : vec_loadToL2mOp) {
            auto castOp = dyn_cast<tpu::LoadToL2MOp>(*it2);
            castOp.codegen_only_for_LoadToL2MOp(core_num_idx);
          }
          if (vec_loadToL2mOp.size()) {
            if (first_core) {
              tmp_syncall_num++;
            }
            multi_core->syncAll();
            llvm::errs() << "syncAll for loadToL2mOp\n";
            vec_loadToL2mOp.clear();
          }
        }
        if (!can_merge) {
          bm168x->divide_sync_id();
          llvm::errs() << "divide_sync_id\n";
        }

        timestep_idx_his = timestep_idx;
        async_status = true;
      }

      llvm::errs() << " codegen, for " << module::getName(&op).str()
                   << ", type:" << op.getName() << "\n";
      if (isa<LoadToL2MOp>(op)) {
        vec_loadToL2mOp.push_back(&op);
        continue;
      }

      auto pid_node = (CMD_ID_NODE *)(*BM168x::instance())->bdc_node;
      if (isa<LoadOp, StoreOp>(op)) {
        pid_node = (CMD_ID_NODE *)(*BM168x::instance())->gdma_node;
      }
      BM168x::instance()->dl_set_cmd_id_prefix(pid_node,
                                               gen_op_id(&op).c_str());
      if (!isa<MoveOp>(op)) {
        auto lgOp = cast<LocalGenInterfaceDecorator>(op);
        lgOp.assign_sec_info(ncdhw_steps[0], ncdhw_steps[1], ncdhw_steps[3],
                             ncdhw_steps[2], ncdhw_steps[4], group_type,
                             sec_info);
      }
      // profile_ctx.log_local_layer(&op, ncdhw_steps[0], ncdhw_steps[3]);
      if (isa<MoveOp>(op)) {
        auto moveOp = dyn_cast<tpu::MoveOp>(op);
        auto vec_move_dest_addr = *module::getI64Array(moveOp.getMoveDestAdd());
        auto vec_move_src_addr = *module::getI64Array(moveOp.getMoveSrcAdd());
        auto vec_move_size = *module::getI64Array(moveOp.getMoveSize());
        moveOp.codegen_only_for_moveOp(vec_move_src_addr, vec_move_dest_addr,
                                       vec_move_size);
      } else {
        auto lgOp = cast<LocalGenInterfaceDecorator>(op);
        lgOp.codegen_local_bm168x(ncdhw_steps[0], ncdhw_steps[1],
                                  ncdhw_steps[3], ncdhw_steps[2],
                                  ncdhw_steps[4], group_type, sec_info);
      }
    }
    if (syncall_num > 0) {
      for (int i = 0; i < syncall_num - tmp_syncall_num; i++) {
        multi_core->syncAll();
        llvm::errs() << "extra syncAll, for core:" << id << "\n";
      }
    } else {
      syncall_num = tmp_syncall_num;
    }
    if (useMuliCore) {
      multi_core->syncAll();
      llvm::errs() << "last syncAll\n";
    }
    first_core = false;
  }
}

void codegenCoreParallelOp(
    CoreParallelOp parallelOp, BM168x *bm168x,
    const std::function<void(GlobalGenInterfaceDecorator)>
        &codegenGlobalLayer) {
  auto multi_core = cast<MultiCoreInterface>(bm168x);
  // For the sync-all method, we can use two message IDs to represent all
  // the dependencies in a single run. We can try the following sequence:
  // send0, wait0, send1, wait1. If any of the wait0 operations succeed,
  // it confirms that all the send0 operations have finished. Similarly,
  // if any of the wait1 operations succeed, it confirms that all the
  // send1 operations have finished, which also implies that all the wait0
  // operations have been completed. After this, it is safe to reuse
  // message0.
  int id = parallelOp.getOffset();
  for (auto globalOp : parallelOp.getOps<GlobalGenInterfaceDecorator>()) {
    if (isa<tpu::CoreSplitOp, tpu::CoreJoinOp>(globalOp.getOperation())) {
      continue;
    }
    multi_core->useCore(id++);
    multi_core->syncAll(); // begin compute sync-all
    codegenGlobalLayer(globalOp);
    multi_core->syncAll(); // end compute sync-all
  }
  for (int n = parallelOp.getSize() + parallelOp.getOffset(); id < n;
       id++) { // consume all the MSG send/wait.
    multi_core->useCore(id);
    // core_0: 0 -> code    -> 1 -> 0 -> nothing -> 1
    //         ^               ^    ^               ^
    //         |               |    |               |
    // core_1: 0 -> nothing -> 1 -> 0 -> code    -> 1
    multi_core->syncAll();
    // do nothing. just generate sync message.
    multi_core->syncAll();
  }
  multi_core->useCore(0); // reset the command buffer to 0
}

void codegenMultiCoreOp(GlobalGenInterfaceDecorator parallelOp, BM168x *bm168x,
                        const std::function<void(GlobalGenInterfaceDecorator)>
                            &codegenGlobalLayer) {
  auto multi_core = cast<MultiCoreInterface>(bm168x);
  auto core_num = module::getCoreNum();
  if (core_num < 2) {
    multi_core->useCore(0);
    codegenGlobalLayer(parallelOp);
    return;
  }
  for (int i = 0; i < core_num; ++i) {
    multi_core->useCore(i);
    multi_core->syncAll(); // begin compute sync-all
    codegenGlobalLayer(parallelOp);
    multi_core->syncAll(); // end compute sync-all
  }
  multi_core->useCore(0); // reset the command buffer to 0
}

void codegenGroupParallelOp(
    tpu::GroupParallelOp groupParallelOp, BM168x *bm168x,
    const std::function<void(GlobalGenInterfaceDecorator)>
        &codegenGlobalLayer) {
  // The begin of the parallel, and keep all the core in sync.
  auto core_num = module::getCoreNum();
  auto multi_core = dyn_cast<MultiCoreInterface>(bm168x);
  for (int i = 0; i < core_num; i++) {
    multi_core->useCore(i);
    multi_core->syncAll();
  }
  // Region codegen 0 ~ N
  int regionNum = groupParallelOp.getNumRegions();
  int coresInOneRegion = core_num / regionNum;
  int remaining = core_num % regionNum;
  int start = 0;
  for (auto [index, region] : llvm::enumerate(groupParallelOp.getParallel())) {
    int jobs = coresInOneRegion + (index < remaining);
    for (auto &op : region.getOps()) {
      if (auto parallelOp = dyn_cast<CoreParallelOp>(op)) {
        codegenCoreParallelOp(parallelOp, bm168x, codegenGlobalLayer);
      } else if (auto globalOp = dyn_cast<GlobalGenInterfaceDecorator>(op)) {
        multi_core->useCore(start);
        codegenGlobalLayer(globalOp);
      }
    }
    start += jobs;
  }
  for (int i = 0; i < core_num; i++) {
    multi_core->useCore(i);
    multi_core->syncAll();
  }
  multi_core->useCore(0); // reset the command buffer to 0
}

void BMCodegen::codegen_for_store_to_l2m_op(Operation *store_to_l2m_op,
                                            std::pair<int, int> &core_num_idx) {
  if (module::getChip() != module::Chip::BM1690 &&
      module::getChip() != module::Chip::BM1690E) {
    return;
  }

  if (module::getChip() == module::Chip::BM1690) {
    auto src_addr = module::getAddress(store_to_l2m_op->getOperand(1));
    auto res = store_to_l2m_op->getResult(0);
    auto user = *(res.getUsers().begin());
    auto dst_addr = module::getAddress(res);
    if (isa<tpu::SliceMergeOp>(user)) {
      dst_addr = module::getAddress(user->getResult(0)); // fix me !!!!
    }
    llvm::errs() << "store_to_l2m_op src_addr:" << src_addr
                 << " dst_addr:" << dst_addr
                 << " tmp_op:" << module::getName(store_to_l2m_op).str()
                 << "\n";
    int total_size = module::getNumElements(res);
    int num_per_core = ceiling_func(total_size, core_num_idx.first);
    auto move_size = std::min(
        num_per_core, (int)(total_size - num_per_core * core_num_idx.second));
    auto data_type = BM1690::getDataType(res);
    auto fmt_bytes = BM1690::getFmtBytes(data_type);
    auto gdma_format = BM1690::getGdmaFormat(data_type);
    auto pid_node = (CMD_ID_NODE *)BM1690::instance()->cmdid_node;
    int slice_c = move_size, slice_h = 1;
    if (slice_c > 65535) {
      slice_c = 65535;
      slice_h = ceiling_func(move_size, 65535);
    }
    BM1690::instance().dl_sdma_tensor_general_move_gen_cmd(
        src_addr + num_per_core * core_num_idx.second * fmt_bytes, 1, slice_c,
        slice_h, 1, slice_c * slice_h, slice_h, 1, 1, gdma_format,
        dst_addr + num_per_core * core_num_idx.second * fmt_bytes, 1, slice_c,
        slice_h, 1, slice_c * slice_h, slice_h, 1, 1,
        0,  // transpose
        -1, // port
        pid_node);
  } else {
    auto src_addr = module::getAddress(store_to_l2m_op->getOperand(1));
    auto res = store_to_l2m_op->getResult(0);
    auto user = *(res.getUsers().begin());
    auto dst_addr = module::getAddress(res);
    if (isa<tpu::SliceMergeOp>(user)) {
      dst_addr = module::getAddress(user->getResult(0)); // fix me !!!!
    }
    llvm::errs() << "store_to_l2m_op src_addr:" << src_addr
                 << " dst_addr:" << dst_addr
                 << " tmp_op:" << module::getName(store_to_l2m_op).str()
                 << "\n";
    int total_size = module::getNumElements(res);
    int num_per_core = ceiling_func(total_size, core_num_idx.first);
    auto move_size = std::min(
        num_per_core, (int)(total_size - num_per_core * core_num_idx.second));
    auto data_type = BM1690E::getDataType(res);
    auto fmt_bytes = BM1690E::getFmtBytes(data_type);
    auto gdma_format = BM1690E::getGdmaFormat(data_type);
    auto pid_node = (CMD_ID_NODE *)BM1690E::instance()->cmdid_node;
    int slice_c = move_size, slice_h = 1;
    if (slice_c > 65535) {
      slice_c = 65535;
      slice_h = ceiling_func(move_size, 65535);
    }
    BM1690E::instance().dl_sdma_tensor_general_move_gen_cmd(
        src_addr + num_per_core * core_num_idx.second * fmt_bytes, 1, slice_c,
        slice_h, 1, slice_c * slice_h, slice_h, 1, 1, gdma_format,
        dst_addr + num_per_core * core_num_idx.second * fmt_bytes, 1, slice_c,
        slice_h, 1, slice_c * slice_h, slice_h, 1, 1,
        0,  // transpose
        -1, // port
        pid_node);
  }
}

void reset_bm1688_gdma_bw(BM168x *bm168x, float bw) {
  if (module::isBM1688()) {
    auto bm1688 = (BM1688 *)bm168x;
    bm1688->dl_set_gdma_bw_s2l(bw);
    bm1688->dl_set_gdma_bw_l2s(bw);
  }
}

void BMCodegen::codegen(FuncOp funcOp) {

  auto codegenGlobalLayer = [&](GlobalGenInterfaceDecorator globalOp) {
    auto pid_node = (CMD_ID_NODE *)(*bm168x)->cmdid_node;
    BM168x::instance()->dl_set_cmd_id_prefix(pid_node,
                                             gen_op_id(globalOp).c_str());
    LLVM_DEBUG(llvm::dbgs()
               << "codegen op: '" << module::getName(globalOp) << "'\n");
    profile_ctx.log_global_layer(globalOp);
    globalOp.codegen_global_bm168x();
  };

  funcOp.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto sliceMergeOp = dyn_cast<tpu::SliceMergeOp>(op)) {
      llvm::errs() << "meet multi groupOp\n";
      std::vector<int64_t> core_ids;
      for (auto opd : sliceMergeOp->getOperands()) {
        if (auto castOp = dyn_cast<GroupOp>(opd.getDefiningOp())) {
          auto run_core_id = module::getI64Array(castOp.getRunCoreId());
          core_ids.insert(core_ids.begin(), run_core_id->begin(),
                          run_core_id->end());
        }
      }
      int used_core_num = core_ids.size();
      auto core_num = module::getCoreNum();
      auto multi_core = dyn_cast<MultiCoreInterface>(bm168x);
      if (multi_core) {
        if (multi_core->getCoreNum() != core_num) {
          assert(
              multi_core->getCoreNum() == 1 &&
              "The core_num should be set only once, and can not be changed.");
          multi_core->setupMultiCoreContext(0, core_num, 0);
          multi_core->setCoreNum(core_num);
          llvm::errs() << "setCoreNum:" << core_num << "\n";
        }
      }
      int max_syncall_num = 0, max_syncall_idx = 0;
      int idx = 0;
      for (auto opd : sliceMergeOp->getOperands()) {
        if (auto castOp = dyn_cast<GroupOp>(opd.getDefiningOp())) {
          std::map<int, int> map_id_to_l2mOp_count;
          for (Operation &op : castOp.getBody().front().getOperations()) {
            if (isa<LoadToL2MOp>(op)) {
              int ts_id = op.getAttr("id").cast<IntegerAttr>().getInt();
              if (map_id_to_l2mOp_count.find(ts_id) ==
                  map_id_to_l2mOp_count.end()) {
                map_id_to_l2mOp_count[ts_id] = 1;
              }
              map_id_to_l2mOp_count[ts_id] += 1;
            }
          }
          int sync_count = map_id_to_l2mOp_count.size();
          llvm::errs() << "find sync_count:" << sync_count << " for in" << idx
                       << "\n";
          if (sync_count > max_syncall_num) {
            max_syncall_num = sync_count;
            max_syncall_idx = idx;
          }
          idx++;
        }
      }
      llvm::errs() << "max_syncall_idx:" << max_syncall_idx
                   << " max_syncall_num:" << max_syncall_num << "\n";
      idx = 0;
      auto core_num_idx = std::make_pair(used_core_num, -1);
      for (auto opd : sliceMergeOp->getOperands()) {
        if (auto castOp = dyn_cast<GroupOp>(opd.getDefiningOp())) {
          // bool l2mop_codegen = idx++ == max_syncall_idx?true:false;
          codegen_for_group2(castOp, max_syncall_num, core_num_idx);
        }
      }
      { // consume all the MSG send/wait.
        for (int core_id = used_core_num; core_id < core_num; core_id++) {
          multi_core->useCore(core_id);
          multi_core->syncAll();
          llvm::errs() << "unused, useCore:" << core_id
                       << ", max_syncall_num:" << max_syncall_num << "\n";
          for (int i = 0; i < max_syncall_num; i++) {
            multi_core->syncAll();
          }
          multi_core->syncAll();
        }
        if (multi_core)
          multi_core->useCore(0);
      }
      return WalkResult::skip();
    }

    if (auto castOp = dyn_cast<GroupOp>(op)) {
      Operation *prev_op = op->getPrevNode();
      while (prev_op && !isa<GroupOp, GlobalGenInterfaceDecorator>(prev_op)) {
        prev_op = prev_op->getPrevNode();
      }
      Operation *next_op = op->getNextNode();
      while (next_op && !isa<GroupOp, GlobalGenInterfaceDecorator>(next_op)) {
        next_op = next_op->getNextNode();
      }
      static bool opt3 = true;
      auto flow = module::getI64Array(castOp.getFlow());
      if (flow->size() > 1) {
        opt3 = false;
      }
      if (opt3) {
        if (!isa<SliceMergeOp>(*(castOp->getUsers().begin()))) {
          auto run_core_id = module::getI64Array(castOp.getRunCoreId());
          auto multi_core = dyn_cast<MultiCoreInterface>(bm168x);
          auto core_num = module::getCoreNum();
          int used_core_num = run_core_id->size();
          // int core_num = used_core_num;
          if (used_core_num > 1) {
            if (multi_core) {
              if (multi_core->getCoreNum() != core_num) {
                llvm::errs()
                    << "meet single groupOp, setCoreNum:" << core_num << "\n";
                multi_core->setupMultiCoreContext(0, core_num, 0);
                multi_core->setCoreNum(core_num);
              }
            }
          }
          int syncall_num = 0;
          auto core_num_idx = std::make_pair(used_core_num, -1);
          codegen_for_group2(castOp, syncall_num, core_num_idx);
          if (used_core_num > 1) { // consume all the MSG send/wait.
            for (int core_id = used_core_num; core_id < core_num; core_id++) {
              multi_core->useCore(core_id);
              multi_core->syncAll();
              for (int i = 0; i < syncall_num; i++) {
                multi_core->syncAll();
              }
              llvm::errs() << "unused, useCore:" << core_id << "\n";
              multi_core->syncAll();
            }
            // multi_core->syncAll();
            if (multi_core) {
              multi_core->useCore(0);
              // multi_core->syncAll();
            }
          }
        }
      } else {
        reset_bm1688_gdma_bw(bm168x, 15.f);
        codegen_for_group(castOp, prev_op, next_op);
        reset_bm1688_gdma_bw(bm168x, 24.f);
      }
      return WalkResult::skip();
    }

    if (auto groupParallelOp = dyn_cast<tpu::GroupParallelOp>(op)) {
      setupMultiCoreCodegen();
      codegenGroupParallelOp(groupParallelOp, bm168x, codegenGlobalLayer);
      return WalkResult::skip();
    }

    if (auto parallelOp = dyn_cast<CoreParallelOp>(op)) {
      reset_bm1688_gdma_bw(bm168x, 15.f);
      setupMultiCoreCodegen();
      codegenCoreParallelOp(parallelOp, bm168x, codegenGlobalLayer);
      reset_bm1688_gdma_bw(bm168x, 24.f);
      return WalkResult::skip();
    }

    auto globalOp = dyn_cast<GlobalGenInterfaceDecorator>(op);
    if (!globalOp) {
      return WalkResult::advance();
    }
    if (supportMultiCore(op)) {
      setupMultiCoreCodegen();
      codegenMultiCoreOp(op, bm168x, codegenGlobalLayer);
      return WalkResult::skip();
    }
    codegenGlobalLayer(globalOp);
    return WalkResult::advance();
  });
}

Offset<bmodel::SubNet> BMCodegen::CreateSubNet(ModuleOp s, func::CallOp call,
                                               uint32_t &run_core) {
  bm168x->before_codegen();
  auto func = module::getFuncOp(s, call.getCallee());
  codegen(func);
  bm168x->after_codegen(module::getFLOPs());
  int subnet_id = func->getAttrOfType<IntegerAttr>("id").getInt();
  LLVM_DEBUG(llvm::dbgs() << "subnet id: '" << subnet_id << "'\n");
  std::vector<Value> inputs;
  std::vector<Value> outputs;
  module::getInputsOutputs(call, inputs, outputs);
  auto next_index = func->getAttrOfType<DenseI32ArrayAttr>("next_index");
  std::vector<int> next_id_v(next_index.asArrayRef());
  // for net input directly link to cpu subnet
  for (auto v : llvm::enumerate(inputs)) {
    auto v_name = module::getName(v.value()).str();
    // if v_name do not in tensor_is_cpu, means it is a net input
    if (tensor_is_cpu.count(v_name) && !tensor_is_cpu[v_name].empty()) {
      continue;
    }
    std::vector<bool> user_is_cpu;
    tensor_is_cpu[v_name] = user_is_cpu;
    for (auto user : v.value().getUsers()) {
      if (isa<tpu::YieldOp, ReturnOp>(user)) {
        tensor_is_cpu[v_name].push_back(false);
      } else if (auto call = dyn_cast<func::CallOp>(user)) {
        auto func = module::getFuncOp(s, call.getCallee());
        auto mode = getRunMode(func);
        tensor_is_cpu[v_name].push_back(mode == RunMode::CPU);
      }
    }
  }
  for (auto v : llvm::enumerate(call.getResults())) {
    std::string v_name = module::getName(outputs[v.index()]).str();
    std::vector<bool> user_is_cpu;
    tensor_is_cpu[v_name] = user_is_cpu;
    for (auto user : v.value().getUsers()) {
      if (isa<tpu::YieldOp, ReturnOp>(user)) {
        tensor_is_cpu[v_name].push_back(false);
      } else if (auto call = dyn_cast<func::CallOp>(user)) {
        auto func = module::getFuncOp(s, call.getCallee());
        auto mode = getRunMode(func);
        tensor_is_cpu[v_name].push_back(mode == RunMode::CPU);
      }
    }
  }

  auto input_tensor = CreateTensorVector(inputs);
  auto output_tensor = CreateTensorVector(outputs);
  auto &builder = model_gen->Builder();
  auto next_ids = builder.CreateVector(next_id_v);

  std::vector<Offset<bmodel::CmdGroup>> cmd_group_vs;
  std::vector<Offset<bmodel::CoreCommands>> core_commands;
  auto multi_core = dyn_cast<MultiCoreInterface>(bm168x);
  if (multi_core && multi_core->getCodebuffer().size() > 1) {
    auto code_buffers = multi_core->getCodebuffer();
    for (int i = 0, n = code_buffers.size(); i < n; i++) {
      multi_core->useCore(i);
      auto cmd_group_v = CreateCmdGroupVector();
      auto cmd_group = builder.CreateVector(*cmd_group_v);
      // for bm1690/cv84x6
      auto sdma_cmds_bin = CreateCmdVector("sdma:0:0");
      auto hau_cmds_bin = CreateCmdVector("hau:0:0");
      auto cdma_cmds_bin = CreateCmdVector("cdma:0:0");
      auto sdma_cmds = builder.CreateVectorOfStructs(sdma_cmds_bin->data(),
                                                     sdma_cmds_bin->size());
      auto hau_cmds = builder.CreateVectorOfStructs(hau_cmds_bin->data(),
                                                    hau_cmds_bin->size());
      auto cdma_cmds = builder.CreateVectorOfStructs(cdma_cmds_bin->data(),
                                                     cdma_cmds_bin->size());
      bmodel::CoreCommandsBuilder ccb(builder);
      ccb.add_gdma_tiu_commands(cmd_group);
      if (sdma_cmds_bin->size())
        ccb.add_sdma_commands(sdma_cmds);
      if (hau_cmds_bin->size())
        ccb.add_hau_commands(hau_cmds);
      if (cdma_cmds_bin->size())
        ccb.add_cdma_commands(cdma_cmds);

      core_commands.push_back(ccb.Finish());
    }
  } else {
    auto sdma_cmds_bin = CreateCmdVector("sdma:0:0");
    auto hau_cmds_bin = CreateCmdVector("hau:0:0");
    auto cdma_cmds_bin = CreateCmdVector("cdma:0:0");
    if (sdma_cmds_bin->size() || hau_cmds_bin->size() ||
        cdma_cmds_bin->size()) {
      // Support HAU, SDMA or CDMA in single core
      auto cmd_group_v = CreateCmdGroupVector();
      auto cmd_group = builder.CreateVector(*cmd_group_v);
      auto sdma_cmds = builder.CreateVectorOfStructs(sdma_cmds_bin->data(),
                                                     sdma_cmds_bin->size());
      auto hau_cmds = builder.CreateVectorOfStructs(hau_cmds_bin->data(),
                                                    hau_cmds_bin->size());
      auto cdma_cmds = builder.CreateVectorOfStructs(cdma_cmds_bin->data(),
                                                     cdma_cmds_bin->size());
      bmodel::CoreCommandsBuilder ccb(builder);
      ccb.add_gdma_tiu_commands(cmd_group);
      if (sdma_cmds_bin->size())
        ccb.add_sdma_commands(sdma_cmds);
      if (hau_cmds_bin->size())
        ccb.add_hau_commands(hau_cmds);
      if (cdma_cmds_bin->size())
        ccb.add_cdma_commands(cdma_cmds);

      core_commands.push_back(ccb.Finish());
    } else {
      auto cmd_group_v = CreateCmdGroupVector();
      cmd_group_vs.insert(cmd_group_vs.end(), cmd_group_v->begin(),
                          cmd_group_v->end());
    }
  }
  run_core = std::max(uint32_t(core_commands.size()), 1u);
  cmd_group_all->insert(cmd_group_all->end(), cmd_group_vs.begin(),
                        cmd_group_vs.end());
  auto cmd_group = builder.CreateVector(cmd_group_vs);
  auto core_cmds = builder.CreateVector(core_commands);
  bmodel::SubNetBuilder snb(builder);
  if (cmd_group_vs.size() > 0)
    snb.add_cmd_group(cmd_group);
  if (core_commands.size() > 0)
    snb.add_core_commands(core_cmds);
  snb.add_is_dynamic(false);
  snb.add_subnet_mode(SUBNET_MODE_TPU);
  snb.add_input_tensor(input_tensor);
  snb.add_output_tensor(output_tensor);
  snb.add_id(subnet_id);
  snb.add_next_subnet_ids(next_ids);
  snb.add_run_core(run_core);
  return snb.Finish();
}

typedef union {
  int int_t;
  float float_t;
  // max size of int and float array is set as 16
  int int_arr_t[16];
  float float_arr_t[16];
} custom_param_t;

Offset<bmodel::SubNet> BMCodegen::CreateCPUSubNet(ModuleOp s,
                                                  func::CallOp call) {
  bm168x->before_codegen();
  auto func = module::getFuncOp(s, call.getCallee());
  bm168x->after_codegen(module::getFLOPs());
  int subnet_id = func->getAttrOfType<IntegerAttr>("id").getInt();
  LLVM_DEBUG(llvm::dbgs() << "subnet id: '" << subnet_id << "'\n");
  std::vector<Value> inputs;
  std::vector<Value> outputs;
  module::getInputsOutputs(call, inputs, outputs);
  inputs.clear();
  func.walk([&](Operation *op) {
    if (isa<tpu::GenericCpuOp>(op) || isa<tpu::CustomOp>(op)) {
      for (auto opd : op->getOperands()) {
        if (!module::isNone(opd))
          inputs.push_back(opd);
      }
    }
  });

  auto next_index = func->getAttrOfType<DenseI32ArrayAttr>("next_index");
  std::vector<int> next_id_v(next_index.asArrayRef());

  for (auto input : inputs) {
    auto input_name = module::getName(input).str();
    if (!tensor_is_cpu.count(input_name) || tensor_is_cpu[input_name].empty()) {
      tensor_is_cpu[input_name] = std::vector<bool>(1, true);
    }
  }

  for (auto v : llvm::enumerate(call.getResults())) {
    std::string v_name = module::getName(outputs[v.index()]).str();
    std::vector<bool> user_is_cpu;
    tensor_is_cpu[v_name] = user_is_cpu;
    for (auto user : v.value().getUsers()) {
      (void)user;
      tensor_is_cpu[v_name].push_back(true);
    }
  }
  auto input_tensor = CreateTensorVector(inputs);
  auto output_tensor = CreateTensorVector(outputs);
  auto &builder = model_gen->Builder();
  auto next_ids = builder.CreateVector(next_id_v);

  vector<Offset<bmodel::CpuParam>> cpu_param_v;

  /* currently only 1 cpu layer per subnet, but it should to able to support
   * multiple cpu layers in 1 subnet soon.
   */
  vector<Offset<bmodel::CpuConst>> tmp;
  auto cpu_const_v = builder.CreateVector(tmp);
  bmodel::CpuParamBuilder cpb(builder);
  void *param = nullptr;
  int op_type;
  int param_size;
  int is_custom = 0;
  func.walk([&](Operation *op) {
    if (isa<tpu::GenericCpuOp>(op)) {
      tpu::GenericCpuOp op_ = dyn_cast<tpu::GenericCpuOp>(op);
      BMCpuOp cpuOp(op_);
      param = malloc(cpuOp.param_size);
      memcpy(param, cpuOp.param, cpuOp.param_size);
      uint32_t io_size = 0;
      for (int i = 0; i < op_.getInputs().size(); ++i) {
        io_size += module::getNumElements(op_.getInputs()[i]) * sizeof(float);
      }
      for (int i = 0; i < op_.getOutputs().size(); ++i) {
        io_size += module::getNumElements(op_.getOutputs()[i]) * sizeof(float);
      }
      op_type = cpuOp.op_type;
      param_size = cpuOp.param_size;
    } else if (isa<tpu::CustomOp>(op)) {
      tpu::CustomOp op_ = dyn_cast<tpu::CustomOp>(op);
      mlir::ArrayAttr params = op_.getParams();
      std::vector<custom_param_t> values;
      values.push_back({0});
      param_size = sizeof(custom_param_t);
      for (auto param_dict : params) {
        DictionaryAttr dict = param_dict.dyn_cast<DictionaryAttr>();
        for (auto it = dict.begin(); it != dict.end(); ++it) {
          // here is the code of mlir dictionary to cpuop.so bin buffer
          // llvm::outs() << "Key: " << it->getName().str() << "\n";
          // llvm::outs() << "Value: " <<
          // it->getValue().cast<IntegerAttr>().getInt() << "\n";
          custom_param_t value = {0};
          Attribute value_param = it->getValue();
          if (auto int_attr = value_param.dyn_cast<IntegerAttr>()) {
            value.int_t = int_attr.getInt();
          } else if (auto float_attr = value_param.dyn_cast<FloatAttr>()) {
            value.float_t = float_attr.getValueAsDouble();
          } else if (auto bool_attr = value_param.dyn_cast<BoolAttr>()) {
            value.int_t = bool_attr.getValue();
          } else if (auto array_attr = value_param.dyn_cast<ArrayAttr>()) {
            int num = array_attr.size();
            for (int i = 0; i < num; i++) {
              if (auto tmp_value = array_attr[i].dyn_cast<IntegerAttr>()) {
                value.int_arr_t[i] = tmp_value.getInt();
              } else if (auto tmp_value = array_attr[i].dyn_cast<FloatAttr>()) {
                value.float_arr_t[i] = tmp_value.getValueAsDouble();
              } else {
                llvm_unreachable("Only int and float vector supported now");
              }
            }
          } else {
            llvm_unreachable("Type of parameter unsupported");
          }
          values.push_back(value);
          param_size += sizeof(custom_param_t);
        }
      }
      param = malloc(param_size);
      memcpy(param, values.data(), param_size);
      is_custom = 1;
      std::string op_name = op_.getName().str();
      std::transform(
          op_name.begin(), op_name.end(), op_name.begin(),
          [](unsigned char c) -> unsigned char { return std::toupper(c); });
      std::string to_replace = "AP.";
      size_t start_pos = op_name.find(to_replace);
      if (start_pos != std::string::npos) {
        op_name.replace(start_pos, to_replace.size(), "");
      }
      op_type = GetCustomLayerType(op_name.c_str());
    }
  });
  cpb.add_op_type(op_type);
  cpb.add_is_custom(is_custom);
  bmodel::Binary binary_cpu_param =
      model_gen->WriteBinary(param_size, (u8 *)param);
  cpb.add_binary_param(&binary_cpu_param);
  cpb.add_cpu_const(cpu_const_v);
  cpu_param_v.push_back(cpb.Finish());
  auto cpu_param = builder.CreateVector(cpu_param_v);
  bmodel::SubNetBuilder snb(builder);
  snb.add_cpu_param(cpu_param);
  snb.add_subnet_mode(SUBNET_MODE_CPU);
  snb.add_input_tensor(input_tensor);
  snb.add_output_tensor(output_tensor);
  snb.add_id(subnet_id);
  snb.add_next_subnet_ids(next_ids);
  free(param);
  return snb.Finish();
}

Offset<bmodel::SubNet> BMCodegen::CreateSwitchSubNet(ModuleOp s,
                                                     func::CallOp call) {
  auto func = module::getFuncOp(s, call.getCallee());
  std::vector<Value> inputs;
  std::vector<Value> outputs;
  auto next_index = func->getAttrOfType<DenseI32ArrayAttr>("next_index");
  std::vector<int> next_id_v(next_index.asArrayRef());
  std::reverse(next_id_v.begin(), next_id_v.end());
  func.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<tpu::IfOp>(op)) {
      inputs.emplace_back(module::getOriValue(op->getOperand(0)));
    } else if (isa<tpu::LoopOp>(op)) {
      // the last operand is the condition Operation
      inputs.emplace_back(
          module::getOriValue(op->getOperand(op->getNumOperands() - 1)));
    }
  });

  int subnet_id = func->getAttrOfType<IntegerAttr>("id").getInt();
  LLVM_DEBUG(llvm::dbgs() << "subnet id: '" << subnet_id << "'\n");

  auto input_tensor = CreateTensorVector(inputs);
  auto output_tensor = CreateTensorVector(outputs);

  auto &builder = model_gen->Builder();
  auto next_ids = builder.CreateVector(next_id_v);
  vector<int> output_from;
  vector<int> output_branch;
  Offset<bmodel::SwitchParam> switch_param =
      CreateSwitchParamVector(output_from, output_branch);

  bmodel::SubNetBuilder snb(builder);
  snb.add_switch_param(switch_param);
  snb.add_is_dynamic(false);
  snb.add_subnet_mode(SUBNET_MODE_SWITCH);
  snb.add_input_tensor(input_tensor);
  snb.add_output_tensor(output_tensor);
  snb.add_id(subnet_id);
  snb.add_next_subnet_ids(next_ids);
  return snb.Finish();
}

Offset<bmodel::SubNet> BMCodegen::CreateMergeSubNet(ModuleOp s,
                                                    func::CallOp call) {
  std::vector<Value> inputs;
  std::vector<Value> outputs;
  auto func = module::getFuncOp(s, call.getCallee());
  int subnet_id = func->getAttrOfType<IntegerAttr>("id").getInt();
  LLVM_DEBUG(llvm::dbgs() << "subnet id: '" << subnet_id << "'\n");
  auto next_index = func->getAttrOfType<DenseI32ArrayAttr>("next_index");
  std::vector<int> next_id_v(next_index.asArrayRef());

  module::getInputsOutputs(call, inputs, outputs);
  for (auto v : llvm::enumerate(call.getResults())) {
    std::string v_name = module::getName(outputs[v.index()]).str();
    std::vector<bool> user_is_cpu;
    tensor_is_cpu[v_name] = user_is_cpu;
    for (auto user : v.value().getUsers()) {
      if (isa<tpu::YieldOp, ReturnOp>(user)) {
        tensor_is_cpu[v_name].push_back(false);
      } else if (auto call = dyn_cast<func::CallOp>(user)) {
        auto func = module::getFuncOp(s, call.getCallee());
        auto mode = getRunMode(func);
        tensor_is_cpu[v_name].push_back(mode == RunMode::CPU);
      }
    }
  }

  if (isa<tpu::LoopOp>(call->getParentOp())) {
    std::vector<Value> tmp;
    std::copy(inputs.begin(), inputs.end(), std::back_inserter(tmp));
    std::vector<Value>().swap(inputs);
    for (int i = 0; i < tmp.size(); i++) {
      inputs.insert(inputs.begin() + 2 * i, {tmp[i], tmp[i]});
    }

    int32_t out_num = outputs.size();
    std::vector<Value>().swap(outputs);
    Operation *loopop = cast<tpu::LoopOp>(call->getParentOp());
    // replace the actual output for next iteration
    for (int i = 0; i < out_num; i++) {
      outputs.emplace_back(module::getOriValue(loopop->getOperand(i + 1)));
    }
  } else {
    if (isa<tpu::IfOp>(module::getOriValue(inputs[0]).getDefiningOp())) {
      auto ifOp =
          dyn_cast<tpu::IfOp>(module::getOriValue(inputs[0]).getDefiningOp());
      inputs.clear();
      for (int k = 0; k < ifOp.getNumResults(); k++) {
        for (int i = 0; i < ifOp.getNumRegions(); i++) {
          Region &region = ifOp.getRegion(i);
          Operation *yieldOp = region.back().getTerminator();
          inputs.emplace_back(module::getOriValue(yieldOp->getOperand(k)));
        }
      }
    } else {
      // loopOp
      auto loopOp =
          dyn_cast<tpu::LoopOp>(module::getOriValue(inputs[0]).getDefiningOp());
      inputs.clear();
      Operation *yieldOp = loopOp.getBody().back().getTerminator();
      for (int k = 0; k < loopOp.getNumResults(); k++) {
        inputs.emplace_back(module::getOriValue(yieldOp->getOperand(k + 1)));
        inputs.emplace_back(module::getOriValue(loopOp.getOperand(k + 2)));
      }
    }
  }

  auto input_tensor = CreateTensorVector(inputs);
  auto output_tensor = CreateTensorVector(outputs);
  auto &builder = model_gen->Builder();
  auto next_ids = builder.CreateVector(next_id_v);
  vector<vector<int>> output_from;
  int index = 0;
  for (int i = 0; i < outputs.size(); i++) {
    output_from.emplace_back(vector{index++, index++});
  }
  Offset<bmodel::MergeParam> merge_param = CreateMergeParamVector(output_from);

  bmodel::SubNetBuilder snb(builder);
  snb.add_merge_param(merge_param);
  snb.add_is_dynamic(false);
  snb.add_subnet_mode(SUBNET_MODE_MERGE);
  snb.add_input_tensor(input_tensor);
  snb.add_output_tensor(output_tensor);
  snb.add_id(subnet_id);
  snb.add_next_subnet_ids(next_ids);
  return snb.Finish();
}

void BMCodegen::codegen_ir(Operation *op, SubnetIr *subnet_ir_) {
  if (module::isOpInGroup(op) || isa_and_nonnull<top::WeightOp>(op)) {
    return;
  } else if (dyn_cast<GroupOp>(op) || dyn_cast<DynGlobalGenInterface>(op)) {
    subnet_ir_->generate_crop_layer_shape_tensor_record();
    subnet_ir_->generate_group_time_step_ir(op);
  }
}

static bool run_multi_core(FuncOp func) {
  const bool isDynamic = getRunMode(func) == RunMode::TPU_DYNAMIC;
  // Runtime dependent shapes diverge on cores that skip the producing ops,
  // they corrupt the shared tensors.
  if (isDynamic) {
    bool data_dependent_shape = false;
    func.walk([&](Operation *op) {
      if (isa<tpu::NonZeroOp, tpu::NmsOp, tpu::SortOp, tpu::YoloDetectionOp,
              tpu::DetectionOutputOp, tpu::RoiAlignOp>(op) ||
          op->hasTrait<trait::ShapeProducer>() ||
          op->hasTrait<trait::ShapeConsumer>()) {
        data_dependent_shape = true;
        return WalkResult::interrupt();
      }
      // TopK with a compile-time constant K (kT operand is empty) has a
      // statically known output shape and is not a runtime shape producer.
      if (auto topkOp = dyn_cast<tpu::TopKOp>(op)) {
        if (topkOp.getKT()) {
          data_dependent_shape = true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (data_dependent_shape) {
      return false;
    }
  }
  bool multi_core = false;
  func.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isDynamic) {
      auto dyn = op->getAttrOfType<BoolAttr>("dyn_multicore");
      auto core = op->getAttrOfType<IntegerAttr>(CodegenAttr::CORE_ID);
      if ((dyn && dyn.getValue()) ||
          (core && core.getInt() > 0 && isa<DynGlobalGenInterface>(op) &&
           !module::isOpInBlock(op))) {
        multi_core = true;
        return WalkResult::interrupt();
      }
    }
    if (isa<tpu::GroupParallelOp, tpu::CoreParallelOp, tpu::CoreSplitOp,
            tpu::CoreJoinOp>(op)) {
      multi_core = true;
      return WalkResult::interrupt();
    }
    if (auto g_op = dyn_cast<GroupOp>(op)) {
      auto total_secs = g_op.getNsecs() * g_op.getCsecs() * g_op.getHsecs() *
                        g_op.getWsecs() * g_op.getDsecs();
      if (total_secs > 1) {
        multi_core = true;
        return WalkResult::interrupt();
      }
    }
    if (op->hasAttrOfType<BoolAttr>("multicore") &&
        op->getAttrOfType<BoolAttr>("multicore").getValue()) {
      multi_core = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return multi_core;
}

Offset<bmodel::SubNet>
BMCodegen::CreateSubNet(ModuleOp s, func::CallOp call,
                        std::unique_ptr<SubnetIr> subnet_ir_,
                        std::unique_ptr<Context> &context, uint32_t &run_core) {
  auto func = module::getFuncOp(s, call.getCallee());
  std::vector<Value> inputs;
  std::vector<Value> outputs;
  module::getInputsOutputs(call, inputs, outputs);
  auto next_index = func->getAttrOfType<DenseI32ArrayAttr>("next_index");
  std::vector<int> next_id_v(next_index.asArrayRef());
  // for net input directly link to cpu subnet
  for (auto v : llvm::enumerate(inputs)) {
    auto v_name = module::getName(v.value()).str();
    // if v_name do not in tensor_is_cpu, means it is a net input
    if (tensor_is_cpu.count(v_name) && !tensor_is_cpu[v_name].empty()) {
      continue;
    }
    std::vector<bool> user_is_cpu;
    tensor_is_cpu[v_name] = user_is_cpu;
    for (auto user : v.value().getUsers()) {
      if (isa<tpu::YieldOp, ReturnOp>(user)) {
        tensor_is_cpu[v_name].push_back(false);
      } else if (auto call = dyn_cast<func::CallOp>(user)) {
        auto func = module::getFuncOp(s, call.getCallee());
        auto mode = getRunMode(func);
        tensor_is_cpu[v_name].push_back(mode == RunMode::CPU);
      }
    }
  }
  for (auto v : llvm::enumerate(call.getResults())) {
    std::string v_name = module::getName(outputs[v.index()]).str();
    std::vector<bool> user_is_cpu;
    tensor_is_cpu[v_name] = user_is_cpu;
    for (auto user : v.value().getUsers()) {
      if (isa<tpu::YieldOp, ReturnOp>(user)) {
        tensor_is_cpu[v_name].push_back(false);
      } else if (auto call = dyn_cast<func::CallOp>(user)) {
        auto func = module::getFuncOp(s, call.getCallee());
        auto mode = getRunMode(func);
        tensor_is_cpu[v_name].push_back(mode == RunMode::CPU);
      }
    }
  }

  run_core = 1;
  if (module::getCoreNum() > 1 && run_multi_core(func)) {
    run_core = module::getCoreNum();
  }
  auto input_tensor = CreateTensorVector(inputs);
  auto output_tensor = CreateTensorVector(outputs);
  std::function<void(Operation *, SubnetIr *)> task =
      std::bind(&BMCodegen::codegen_ir, this, std::placeholders::_1,
                std::placeholders::_2);
  subnet_ir_->generate_compiler_ir(s, call, task);
  subnet_ir_->write_binary_ir_to_buffer(context);
  int subnet_id = func->getAttrOfType<IntegerAttr>("id").getInt();

  LLVM_DEBUG(llvm::dbgs() << "subnet id: '" << subnet_id << "'\n");

  auto &builder = model_gen->Builder();
  auto next_ids = builder.CreateVector(next_id_v);

  bmodel::SubNetBuilder snb(builder);
  snb.add_is_dynamic(true);
  snb.add_subnet_mode(SUBNET_MODE_TPU);
  snb.add_input_tensor(input_tensor);
  snb.add_output_tensor(output_tensor);
  snb.add_ir_offset(subnet_ir_->get_ir_offset());
  snb.add_ir_len(subnet_ir_->get_ir_len());
  snb.add_id(subnet_id);
  snb.add_next_subnet_ids(next_ids);
  snb.add_run_core(run_core);
  return snb.Finish();
}

Offset<Vector<Offset<bmodel::StageIR>>>
BMCodegen::CreateStageIRVector(const vector<stage_param_t> &stage_param_v,
                               const vector<uint32_t> &binary_ir_v,
                               uint32_t ir_offset, bmodel::Binary &binary_ir) {
  auto &builder = model_gen->Builder();
  vector<Offset<bmodel::StageIR>> stage_ir_v;
  u32 ir_len = 0;
  for (auto &stage_param : stage_param_v) {
    ir_len += stage_param.ir_info_len;
    bmodel::StageIRBuilder sirb(builder);
    sirb.add_ir_info_len(stage_param.ir_info_len);
    sirb.add_height_high(stage_param.height_high);
    sirb.add_height_low(stage_param.height_low);
    sirb.add_width_high(stage_param.width_high);
    sirb.add_width_low(stage_param.width_low);
    stage_ir_v.push_back(sirb.Finish());
  }
  if (stage_ir_v.size() == 0) {
    return 0;
  }
  auto stage_ir = builder.CreateVector(stage_ir_v);

  // ir binary
  u32 ir_size = ir_len * sizeof(u32);
  assert((ir_offset + ir_size) <= (binary_ir_v.size() * sizeof(u32)));
  u8 *buffer = (u8 *)binary_ir_v.data();
  binary_ir = model_gen->WriteBinary(ir_size, buffer + ir_offset);
  return stage_ir;
}

SmallString<128> BMCodegen::gen_op_id(Operation *op) {
  int64_t line_num = -1; // unknown location
  auto it = opToLineCol.find(op);
  if (it != opToLineCol.end()) {
    line_num = it->second.first;
  }
  SmallString<128> prefix = op->getName().getStringRef().substr(4);
  prefix.append({"_", std::to_string(line_num)});
  return prefix;
}

bool BMCodegen::isHiddenTensor(StringRef name) {
  return std::find(hidden_names.begin(), hidden_names.end(), name) !=
         hidden_names.end();
}

bool BMCodegen::isSpecialInputTensor(StringRef name) {
  return std::find(special_in_names.begin(), special_in_names.end(), name) !=
         special_in_names.end();
}

bool BMCodegen::isSpecialOutputTensor(StringRef name) {
  return std::find(special_out_names.begin(), special_out_names.end(), name) !=
         special_out_names.end();
}

void BMCodegen::checkAndUpdateHidden(const std::vector<Value> &inputs,
                                     const std::vector<Value> &outputs) {
  for (auto in : inputs) {
    auto name = module::getName(in);
    if (std::find(input_names->begin(), input_names->end(), name) !=
        input_names->end()) {
      continue;
    }
    if (std::find(outputs.begin(), outputs.end(), in) == outputs.end()) {
      special_out_names.push_back(name);
    }
  }
  for (auto out : outputs) {
    auto name = module::getName(out);
    if (std::find(output_names->begin(), output_names->end(), name) !=
        output_names->end()) {
      continue;
    }
    if (std::find(inputs.begin(), inputs.end(), out) != inputs.end()) {
      hidden_names.push_back(name);
    } else {
      special_in_names.push_back(name);
    }
  }
}

/** FullNetIOAddr is used as base_addrs for relocation */
void BMCodegen::updateFullnetIOAddress() {
  fullnet_io_addrs.clear();
  std::vector<Value> io_v;
  {
    std::vector<Value> cur_io_v;
    auto modules = module::getAllModules();
    assert(modules->size() == 1);
    for (auto s : *modules) {
      module::getInputsOutputs(s, cur_io_v, cur_io_v);
    }
    // double-check for correct order
    for (auto name : *this->input_names) {
      for (auto v : cur_io_v) {
        if (module::getName(v) == name) {
          io_v.push_back(v);
          break;
        }
      }
      llvm::errs() << "input not found: " << name.str() << "\n";
    }
    for (auto name : *this->output_names) {
      for (auto v : cur_io_v) {
        if (module::getName(v) == name) {
          io_v.push_back(v);
          break;
        }
      }
      llvm::errs() << "output not found: " << name.str() << "\n";
    }
    assert(io_v.size() == input_names->size() + output_names->size());
  }
  for (auto var : io_v) {
    uint64_t addr_begin = module::getAddress(var);
    uint64_t addr_end = addr_begin + module::getBytes(var);
    fullnet_io_addrs.push_back(std::make_pair(addr_begin, addr_end));
  }
}

void BMCodegen::updateAllHidden() {
  auto modules = module::getAllModules();
  std::vector<Value> inputs, outputs;
  for (auto s : *modules) {
    module::getInputsOutputs(s, inputs, outputs);
  }

  std::set<StringRef> s_in_names, s_out_names;
  for (auto in : inputs) {
    auto name = module::getName(in);
    s_in_names.insert(name);
  }
  for (auto out : outputs) {
    auto name = module::getName(out);
    s_out_names.insert(name);
  }

  for (auto name : s_out_names) {
    if (std::find(output_names->begin(), output_names->end(), name) !=
        output_names->end()) {
      continue;
    }
    if (s_in_names.find(name) != s_in_names.end()) {
      hidden_names.push_back(name);
    } else {
      special_out_names.push_back(name);
    }
  }

  for (auto name : s_in_names) {
    if (std::find(input_names->begin(), input_names->end(), name) !=
        input_names->end()) {
      continue;
    }
    if (std::find(hidden_names.begin(), hidden_names.end(), name) !=
        hidden_names.end()) {
      continue;
    }
    if (s_out_names.find(name) == s_out_names.end()) {
      special_in_names.push_back(name);
    }
  }
}

std::string BMCodegen::getfilename() { return filename; }

} // namespace tpu
} // namespace tpu_mlir

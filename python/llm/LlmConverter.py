# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================
import torch
import os
import json
import logging

logger = logging.getLogger(__name__)
from transform.MLIRImporter import MLIRImporter, Platform
from transform.BaseConverter import BaseConverter
from utils.tpu_info import get_tpu_info
from .LlmInfo import *
from .LlmLoad import *
from .ModelHandle import ModelHandle, SafetensorsModelHandle, GGUFModelHandle
import numpy as np
from tqdm import tqdm
from datetime import datetime
import math

import concurrent.futures
import subprocess
import sys
from mlir.ir import *
import mlir.dialects.top as top
import re


class LlmConverter(BaseConverter):

    # Weight key name for the small attention mask
    ATTN_MASK_WEIGHT = "attention_mask.weight"

    _TP_OUTER_ATTR_KEYS = (
        "module.FLOPs",
        "module.addr_mode",
        "module.asymmetric",
        "module.chip",
        "module.cores",
        "module.high_precision",
        "module.mode",
        "module.platform",
        "module.q_group_size",
        "module.q_symmetric",
        "module.state",
        "module.top_run_mode",
    )
    _TP_INNER_ATTR_KEYS = (
        "module.coeff_addr",
        "module.coeff_size",
        "module.neuron_addr",
        "module.neuron_size",
        "module.dynamic_coeff_offset",
        "module.io_addr",
        "module.io_size",
    )

    def __init__(self, args, config, loader=None):
        super().__init__()
        self.model_path = os.path.normpath(args.model_path)
        self.seq_length = args.seq_length
        self.max_input_length = args.max_input_length if (
            args.max_input_length > 0
            and args.max_input_length < self.seq_length) else self.seq_length
        self.chunk_length = args.chunk_length
        self.decode_chunk_list = []
        if self.chunk_length > 0:
            len = self.chunk_length
            while len < self.seq_length:
                self.decode_chunk_list.append(len)
                len = len * 2
            self.decode_chunk_list.reverse()
        self.quantize = args.quantize
        self.num_device = args.num_device
        self.distribute_strategy = getattr(args, 'distribute_strategy', 'tp')
        self.batch = args.batch
        self.use_insert = self.batch > 1
        self.q_group_size = args.q_group_size
        self.high_precision = True
        self.symmetric = args.symmetric
        self.chip = args.chip
        self.tpu_info = get_tpu_info(self.chip)
        self.MASK_SIZE = self.tpu_info.npu_num * 8
        self.embedding_disk = args.embedding_disk
        self.dynamic = args.dynamic
        self.use_history_kv = args.use_history_kv
        self.debug = args.debug
        self.gen_test_input = getattr(args, "gen_test_input", False)
        self.only_mlir = args.only_mlir
        self.lora_rank = args.lora_max_rank
        self.do_lora = self.lora_rank > 0
        # MTP (multi-token prediction / NextN) speculative decoding support.
        # mtp_k = draft_len + 1 is the number of tokens verified per step.
        self.do_mtp = bool(getattr(args, "mtp", False))
        self.mtp_draft_len = int(getattr(args, "mtp_draft_len", 1) or 1)
        self.mtp_k = self.mtp_draft_len + 1
        self.mtp_vocab_size = int(getattr(args, "mtp_vocab_size", 0) or 0)
        self.rmsnorm_type = WeightType.RMSNORM
        self.platform = Platform.LLM
        self.lmhead_with_topk = False if args.do_sample or self.do_lora else True
        self.position_shape = [1, 1, self.max_input_length
                               ] if self.use_insert else [1, self.max_input_length]
        self.num_core = args.num_core if args.num_core > 0 else self.tpu_info.max_core_num
        self.loader = loader
        self.quant_mode = None
        self.nvfp4 = False
        self.quant_bits = 0
        self.vit_f16_out_bf16 = False  # force vit f16, output bf16
        self.activation_scheme = None
        self.fmt = None
        self.block_size = []
        # init config
        self.load_pretrained(config)
        self.llm_config.max_position_embeddings = self.seq_length
        if not hasattr(self.llm_config, "rope_scaling"):
            self.llm_config.rope_scaling = None  # no need rope scaling
        # get attributes
        self.init_config()
        self.do_vit = False
        self.again = args.again
        self.cos, self.sin = self.rotary_embedding()
        cpu_count = os.cpu_count()
        self.max_workers = max(cpu_count, 4)

        # get file path
        self.out_dir = os.path.abspath(args.out_dir)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.model_name = os.path.basename(self.model_path).lower()
        batch_str = f"_{self.batch}b" if self.batch > 1 else ""
        history_str = f"_history" if self.use_history_kv else ""
        llm_only_str = "_llm_only" if getattr(args, "llm_only", False) else ""
        mtp_str = f"_mtp{self.mtp_draft_len}" if self.do_mtp else ""
        if self.only_mlir:
            folder_name = f"tmp_mlir_analyse"
        elif args.chip == "bm1684x":
            folder_name = f"{self.model_name}_{self.quantize}_seq{self.seq_length}_{self.chip}_{self.num_device}dev{batch_str}{history_str}{llm_only_str}{mtp_str}"
            folder_name += "_dynamic" if args.dynamic else "_static"
        else:
            folder_name = f"{self.model_name}_{self.quantize}_seq{self.seq_length}_{self.chip}_{self.num_core}core{batch_str}{history_str}{llm_only_str}{mtp_str}"
            folder_name += "_dynamic" if args.dynamic else "_static"
        self.out_bmodel = os.path.join(self.out_dir, f"{folder_name}_{timestamp}.bmodel")
        self.bmodel_dir = os.path.join(self.out_dir, folder_name)
        self.config_dir = os.path.join(self.out_dir, "config")
        if self.distribute_strategy == "pp":
            self.num_device_pp = args.num_device
            self.num_device = 1
        self.commands = []
        self.all_gen_mlirs = []
        self.all_compiles = []
        self.all_bmodels = []
        self.all_bmodels_without_bytes = []
        self.tp_blocks = []
        self.extern_block_weights = {}
        self.vit_quantize = None
        # Optional user override for the ViT quant mode ('auto' = detect from weights).
        self.vit_quantize_override = getattr(args, 'vit_quantize', 'auto') or 'auto'
        self.vit_calibration_table = getattr(args, 'vit_calibration_table', None)
        # store all weights name because some weights like qkv.weights may be splitted
        self.weight_keys = []
        self.fused_mlp = True
        if args.chip not in ["bm1690"]:
            self.fused_mlp = False
        if self.quant_mode is not None:
            if self.quant_mode not in ["gptq", "awq"] or self.quant_bits != 4:
                self.fused_mlp = False

    def use_small_mask(self):
        # use small attention for dynamic
        return self.dynamic

    def run(self):
        os.makedirs(self.bmodel_dir, exist_ok=True)
        self.gen_config()
        ori_path = os.getcwd()
        os.chdir(self.bmodel_dir)
        if not self.again:
            self.gen_all_mlir()
        if self.vit_quantize_override and self.vit_quantize_override != 'auto':
            self.vit_quantize = self.vit_quantize_override
        else:
            self.vit_quantize = self._detect_vit_quantize()
        del self.model
        self.compile_all()
        os.chdir(ori_path)
        logger.info("Success: %s has converted to %s", self.model_path, self.out_dir)

    def get_dtype(self):
        if hasattr(self.llm_config, "dtype"):
            dtype = self.llm_config.dtype
        elif hasattr(self.llm_config, "torch_dtype"):
            dtype = self.llm_config.torch_dtype
        else:
            dtype = None
        # Convert string dtype to torch dtype
        if isinstance(dtype, str):
            import torch
            _str_to_torch = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32
            }
            dtype = _str_to_torch.get(dtype, dtype)
        return dtype

    def is_key_quantized(self, key: str):
        if not self.quant_mode:
            return False
        if self.model.is_exist(key + ".qweight"):
            return True
        if self.model.is_exist(key + ".weight_packed"):
            return True
        # modelopt nvfp4 stores the packed weight under ".weight"
        if self.model.is_exist(key + ".weight_scale_2"):
            return True
        if key + ".qweight" in self.weight_keys:
            return True
        if hasattr(self.model, 'quantized_tensors') and isinstance(
                self.model.quantized_tensors, dict) and key in self.model.quantized_tensors:
            return True
        return False

    def gen_config(self):
        self.loader.gen_config(self)
        if self.do_mtp:
            self._patch_config_for_mtp()

    def _patch_config_for_mtp(self):
        """Record the MTP compile settings in config.json so the runtime demo can
        read the draft length / draft vocab without probing the bmodel."""
        config_path = os.path.join(self.config_dir, "config.json")
        if not os.path.exists(config_path):
            return
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        target = data.get("text_config", data)
        target["mtp_num_hidden_layers"] = int(
            getattr(self.llm_config, "mtp_num_hidden_layers", 1) or 1)
        data["tpu_mtp"] = {
            "draft_len": self.mtp_draft_len,
            "verify_len": self.mtp_k,
            "vocab_size": self.mtp_vocab_size if self.mtp_vocab_size > 0 else self.vocab_size,
        }
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def check_experts_gate_up(self, path):
        numbers = list(re.finditer(r'\d+', path))
        if len(numbers) != 2:
            return False
        start = numbers[1].start()
        end = numbers[1].end()
        if end >= len(path) - 1:
            return False
        prefix = path[:start]
        suffix = path[end:]
        new_path = prefix + "expert_id" + suffix
        if self.model_info.weights[LlmList.EXPERTS_GATE] in new_path or self.model_info.weights[
                LlmList.EXPERTS_UP] in new_path:
            return True
        else:
            return False

    def check_experts_down(self, path):
        numbers = list(re.finditer(r'\d+', path))
        if len(numbers) != 2:
            return False
        start = numbers[1].start()
        end = numbers[1].end()
        if end >= len(path) - 1:
            return False
        prefix = path[:start]
        suffix = path[end:]
        new_path = prefix + "expert_id" + suffix
        if self.model_info.weights[LlmList.EXPERTS_DOWN] in new_path:
            return True
        else:
            return False

    @staticmethod
    def save_mlir_module(mlir_module, name: str):
        """Print an MLIRImporter module and write it to ``{name}/{name}.mlir``.

        Creates the output directory if it does not already exist. This
        encapsulates the boilerplate previously duplicated across every
        ``gen_*_mlir`` helper in the LLM converters.
        """
        mlir_txt = mlir_module.print_module()
        os.makedirs(name, exist_ok=True)
        mlir_path = os.path.join(name, f"{name}.mlir")
        with open(mlir_path, "w") as f:
            f.write(mlir_txt)
        # Run shape-infer as a sanity check on the generated mlir.
        try:
            subprocess.run(
                ["tpuc-opt", "--shape-infer", f"{name}.mlir", "-o", f"{name}_test.mlir"],
                cwd=name,
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"shape-infer failed for {mlir_path}:\n"
                               f"stdout: {e.stdout}\nstderr: {e.stderr}") from e

    def register_bmodel(self, name: str, with_size: bool = True) -> bool:
        """Register ``{name}/{name}.bmodel`` for the final ``model_tool --combine``
        step and report whether compilation should be skipped.

        ``with_size=True`` appends to ``all_bmodels`` (its size contributes to
        the combined byte count); ``with_size=False`` appends to
        ``all_bmodels_without_bytes`` (e.g. tied / shared weight bmodels).

        Returns ``True`` when the bmodel already exists on disk so the caller
        can ``return`` early; otherwise returns ``False``.
        """
        model_path = f"{name}/{name}.bmodel"
        if with_size:
            self.all_bmodels.append(model_path)
        else:
            self.all_bmodels_without_bytes.append(model_path)
        if os.path.exists(model_path):
            print(f"{model_path} already exists. Skipping compilation.")
            return True
        return False

    def _deploy_num_device(self, name: str) -> int:
        if self.distribute_strategy == "tp" and self.num_device > 1:
            if name.startswith(("block_", "block_cache_", "block_prompt_")):
                return self.num_device
            return 1
        return self.num_device

    def _is_tp_split_name(self, name: str) -> bool:
        return False

    def _deploy_common_flags(self,
                             extra_args,
                             symmetric: bool,
                             dynamic: bool,
                             force_dynamic: bool = False):
        flags = list(extra_args)
        if self.only_mlir:
            # only_mlir contract: lower to *_tpu.mlir but skip bmodel codegen
            # (some quant modes, e.g. Fp8MatMul, crash in codegen). model_deploy
            # --not_gen_bmodel runs lowering() then exit(0) before build_model.
            flags.append('--not_gen_bmodel')
        flags.append('--high_precision')
        if symmetric:
            flags.append('--q_symmetric')
        if force_dynamic or (dynamic and self.dynamic):
            flags.append('--dynamic')
        if self.debug:
            flags.append('--debug')
        if self.gen_test_input:
            flags.append('--gen_test_input')
        flags.append('--disable_gdma_check')
        return flags

    def submit_deploy_task(self,
                           name: str,
                           extra_args=(),
                           *,
                           multi_device: bool = True,
                           symmetric: bool = False,
                           dynamic: bool = False,
                           force_dynamic: bool = False,
                           addr_mode: str = 'basic'):
        """Build a ``pushd {name} && model_deploy.py ... && popd`` command and
        queue it for parallel execution under ``{name}.log``.

        The fixed prefix (``pushd``, ``model_deploy.py``, ``--mlir``,
        ``--chip``, ``--model``) and the optional ``--num_core``/
        ``--num_device`` flags are emitted automatically; ``extra_args``
        carries call-specific options like ``--quantize``, ``--quant_input``,
        ``--quant_output``, ``--q_group_size``, ``--disable_layer_group``,
        ``--same_addr ...``, etc.

        Under TP, ``--num_device`` is only emitted for block / block_cache /
        block_prompt (see ``_deploy_num_device``); PP has no such restriction.

        When ``_is_tp_split_name(name)`` is true the net is instead tensor-split
        into per-device deploys (``_submit_tp_split_deploy``) and merged later.

        The boolean kwargs opt into the common conditional flags shared by
        most ``compile_*`` helpers:

        * ``symmetric``       -> append ``--q_symmetric``     if ``self.symmetric``
        * ``dynamic``         -> append ``--dynamic``         if ``self.dynamic``
        * ``force_dynamic``   -> always append ``--dynamic``  (ignore ``self.dynamic``)
        * ``addr_mode``       -> append ``--addr_mode {addr_mode}`` (``basic``
          by default; pass ``'io_alone'`` for cache-style layouts)
        """
        if self._is_tp_split_name(name):
            self._submit_tp_split_deploy(name,
                                         extra_args,
                                         symmetric=symmetric,
                                         dynamic=dynamic,
                                         addr_mode=addr_mode)
            return
        deploy_args = [
            f'pushd {name} && ',
            'model_deploy.py',
            f'--mlir {name}.mlir',
            f'--chip {self.chip}',
            f'--model {name}.bmodel',
            f'--addr_mode {addr_mode}',
        ]
        if multi_device:
            deploy_args.append(f'--num_core {self.num_core}')
            num_device = self._deploy_num_device(name)
            if num_device > 1:
                deploy_args.append(f'--num_device {num_device}')
        deploy_args += self._deploy_common_flags(extra_args,
                                                symmetric,
                                                dynamic,
                                                force_dynamic=force_dynamic)
        deploy_args.append('&& popd')
        self.add_task(deploy_args, f"{name}.log")

    def _submit_tp_split_deploy(self, name, extra_args, *, symmetric, dynamic, addr_mode):
        """Front-end tensor-parallel: enqueue N per-device ``--final_only`` deploys
        (one per rank) instead of a single merged deploy.

        Each device is a normal single-module ``model_deploy.py`` run over
        ``{name}_dev{r}.mlir`` that stops at ``final.mlir`` (skips codegen). The N
        per-device finals are merged into one multi-submodule ``{name}_final.mlir``
        and codegen'd once in ``_tp_merge_all`` (run after these deploys finish).
        """
        N = self.num_device
        # record (name, is_dynamic) so the codegen round matches each net's
        # per-device deploy (prefill blocks are dynamic, cache blocks static).
        is_dynamic = bool(dynamic and self.dynamic)
        self.tp_blocks.append((name, is_dynamic))
        common = self._deploy_common_flags(extra_args, symmetric, dynamic)
        for r in range(N):
            deploy_args = [
                f'pushd {name} && ',
                'model_deploy.py',
                f'--mlir {name}_dev{r}.mlir',
                f'--chip {self.chip}',
                f'--model {name}_dev{r}.bmodel',
                f'--addr_mode {addr_mode}',
                f'--num_core {self.num_core}',
                f'--num_device {N}',
                '--final_only',
                f'--final_mlir {name}_dev{r}_final.mlir',
            ]
            deploy_args += common
            deploy_args.append('&& popd')
            self.add_task(deploy_args, f"{name}_dev{r}.log")

    def _tp_merge_all(self):
        """After the per-device ``--final_only`` deploys finish, merge each TP
        net's N per-device finals into one multi-submodule ``{name}_final.mlir``
        (+ merged weight npz) and enqueue a single ``--codegen_only`` deploy per
        net. The caller runs a second ``execute_tasks()`` round for the codegens.
        """
        for name, is_dynamic in self.tp_blocks:
            self._tp_merge_device_finals(name)
            deploy_args = [
                f'pushd {name} && ',
                'model_deploy.py',
                f'--chip {self.chip}',
                f'--model {name}.bmodel',
                '--codegen_only',
                f'--final_mlir {name}_final.mlir',
            ]
            if is_dynamic:
                deploy_args.append('--dynamic')
            if self.debug:
                deploy_args.append('--debug')
            deploy_args.append('--disable_gdma_check')
            deploy_args.append('&& popd')
            self.add_task(deploy_args, f"{name}_codegen.log")

    def _tp_merge_device_finals(self, name):
        """Merge the N single-module (``@main``) per-device finals of ``name`` into
        one multi-submodule ``{name}_final.mlir`` (+ merged weight npz) laid out as
        codegen expects::

            module @NAME {<outer: chip/mode/devices/state/weight_file/inputs/outputs>} {
              module @NAME_dev0 {device_id=0, step=0, <addr attrs>} { @main }
              module @NAME_dev1 {device_id=1, step=0, <addr attrs>} { @main }
            }
        """
        from utils.mlir_parser import MlirParser
        N = self.num_device
        dev_finals = [f"{name}_dev{r}_final.mlir" for r in range(N)]
        out_mlir = f"{name}_final.mlir"
        out_weight = f"{name}_final_weights.npz"

        def in_dir(p):
            return os.path.join(name, p)

        # 1) merge weight npzs referenced by each dev final's module.weight_file.
        merged = {}
        for r, f in enumerate(dev_finals):
            with open(in_dir(f)) as fh:
                head = fh.read()
            m = re.search(r'module\.weight_file\s*=\s*"([^"]*)"', head)
            if not m:
                continue
            npz = m.group(1)
            if not os.path.exists(in_dir(npz)):
                raise FileNotFoundError(f"weight npz '{npz}' referenced by {name}/{f} not found")
            data = np.load(in_dir(npz))
            for k in data.files:
                new_k = k if re.search(r'\.dev\d+', k) else f"{k}.dev{r}"
                if new_k in merged:
                    raise RuntimeError(f"weight key collision '{new_k}' while merging {name}/{f}; "
                                       f"check TP weight naming")
                merged[new_k] = data[k]
        np.savez(in_dir(out_weight), **merged)

        # 2) net-level inputs/outputs (skipped by the per-device deploys) -- take
        #    from the parsed dev0 top mlir; identical across devices.
        top0 = MlirParser(in_dir(f"{name}_dev0.mlir"))
        input_names = [op.name for op in top0.inputs]
        output_names = top0.get_output_op_names()
        keep_loc_names = set(input_names)
        in_attr = ", ".join(f'"{n}"' for n in input_names)
        out_attr = ", ".join(f'"{n}"' for n in output_names)

        # 3) stitch: split each dev final's attrs into outer/inner, rename loc
        #    aliases per rank, move alias defs to the end.
        alias_defs = []
        module_blocks = []
        outer_attr_map = None
        for r, f in enumerate(dev_finals):
            with open(in_dir(f)) as fh:
                txt = fh.read()

            def _loc_repl(mo, _r=r):
                name = mo.group(1)
                if name in keep_loc_names or re.search(r'\.dev\d+', name):
                    return mo.group(0)
                return f'loc("{name}.dev{_r}")'

            txt = re.sub(r'loc\("([^"]+)"\)', _loc_repl, txt)
            m = re.search(r'module @("?)[^"\n]*\1 attributes \{([^}]*)\}', txt)
            attr_items = [a.strip() for a in (m.group(2) if m else "").split(',') if a.strip()]

            def key_of(item):
                return item.split('=', 1)[0].strip()

            if outer_attr_map is None:
                outer = [a for a in attr_items if key_of(a) in self._TP_OUTER_ATTR_KEYS]
                outer.append(f'module.devices = {N} : i64')
                outer.append(f'module.inputs = [{in_attr}]')
                outer.append(f'module.outputs = [{out_attr}]')
                outer.append(f'module.weight_file = "{out_weight}"')
                outer_attr_map = ", ".join(outer)
            inner = [a for a in attr_items if key_of(a) in self._TP_INNER_ATTR_KEYS]
            inner = [f'module.device_id = {r} : i64', 'module.step = 0 : i64'] + inner
            inner_attrs = ", ".join(inner)

            # rename #loc aliases per rank so they don't collide
            txt = re.sub(r'#loc(\d*)\b', lambda mo, r=r: f'#d{r}loc{mo.group(1)}', txt)
            body_lines, defs = [], []
            for line in txt.splitlines():
                if re.match(r'\s*#d\d+loc\d*\s*=', line):
                    defs.append(line.strip())
                else:
                    body_lines.append(line)
            block = "\n".join(body_lines).strip()
            # replace the whole inner module attribute list with the split-out set
            block = re.sub(r'module @("?)[^"\n]*\1 attributes \{[^}]*\}',
                           f'module @"{name}_dev{r}" attributes {{{inner_attrs}}}',
                           block,
                           count=1)
            module_blocks.append(block)
            alias_defs.extend(defs)

        parts = [f'module @"{name}" attributes {{{outer_attr_map}}} {{']
        for block in module_blocks:
            parts.append("\n".join("  " + ln for ln in block.splitlines()))
        parts.append('}')
        parts.extend(alias_defs)  # #loc aliases at the end, like top/tpu mlir
        with open(in_dir(out_mlir), "w") as fh:
            fh.write("\n".join(parts) + "\n")

    def gen_all_mlir(self):
        if self.do_vit:
            self.all_gen_mlirs.append(self.gen_vit_mlir)
        self.all_gen_mlirs.append(self.gen_embedding_lmhead_mlir)
        if not self.lmhead_with_topk:
            self.all_gen_mlirs.append(self.gen_sample_head_mlir)
        if self.do_mtp:
            self.all_gen_mlirs.append(self.gen_mtp_mlir)
        if not self.only_mlir:
            for i in range(self.num_layers):
                self.all_gen_mlirs.append(lambda i=i: self.gen_block_mlir(i))
        else:
            self.all_gen_mlirs.append(lambda i=0: self.gen_block_mlir(i))
            if self.llm_type in (LlmType.QWEN3_5, LlmType.QWEN3_5_MOE):
                self.all_gen_mlirs.append(lambda i=3: self.gen_block_mlir(i))
            # UOCR: also gen block_1 (first MoE) under --only_mlir for SE9 testing
            if os.environ.get("UOCR_UNFUSE") and os.environ.get("UOCR_DENSE"):
                self.all_gen_mlirs.append(lambda i=1: self.gen_block_mlir(i))

        if self.debug:
            for func in self.all_gen_mlirs:
                func()
            return

        with concurrent.futures.ThreadPoolExecutor(
                max_workers=int(os.environ.get("LLM_GEN_MLIR_WORKERS", "4"))) as executor:
            futures = []

            for func in self.all_gen_mlirs:
                futures.append(executor.submit(func))

            # Wait for all threads to complete
            for future in tqdm(concurrent.futures.as_completed(futures),
                               total=len(futures),
                               desc="generate mlir"):
                try:
                    # This will raise exceptions if any occurred during thread execution
                    future.result()
                except Exception as e:
                    import traceback
                    for future in futures:
                        if not future.done():
                            future.cancel()
                    logger.error("gen mlir failed: %s", e)
                    traceback.print_exc()
                    sys.exit(1)

    def load_pretrained(self, config):
        self.config = config
        if self.loader is None:
            self.loader = SafetensorsModelHandle(self.model_path)
        self.model = self.loader
        self.model_type = self.config.model_type
        self.model_info = COMMON_INFO
        # default llm_config is model config; but in vlm, maybe it is not the same
        if hasattr(self.config, "text_config"):
            self.llm_config = self.config.text_config
        else:
            self.llm_config = config
        self.llm_type = self.llm_config.model_type

    def rotary_embedding(self):
        if isinstance(self.loader, GGUFModelHandle):
            rope_theta = getattr(self.llm_config, 'rope_theta', 1000000.0)
            inv_freq = 1.0 / (rope_theta
                              **(np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
            t = np.arange(self.seq_length, dtype=np.float32)
            freqs = np.outer(t, inv_freq)
            cos = np.cos(freqs).astype(np.float32)
            sin = np.sin(freqs).astype(np.float32)
            cos = np.concatenate([cos, cos], axis=1)
            sin = np.concatenate([sin, sin], axis=1)
            cos = cos.reshape(self.seq_length, 1, self.head_dim)
            sin = sin.reshape(self.seq_length, 1, self.head_dim)
            return cos, sin
        from .transformers_compat import text_rotary_cos_sin
        return text_rotary_cos_sin(self.llm_config, self.seq_length)  #[seq, 1, 64]

    def rms_norm(self, mlir_gen, in_op, norm_path: str, name: str = "", eps=None):
        if not self.model.is_exist(norm_path + ".weight"):
            return in_op
        input_shape = list(in_op.type.shape)
        norm_shape = [1] * (len(input_shape) - 1) + [input_shape[-1]]
        weight_op = mlir_gen.create_weight_op(norm_path + ".weight", norm_shape)
        loc_name = name if name else norm_path
        eps = self.rms_norm_eps if eps is None else eps
        weight_keep_f32 = True if self.llm_type in [LlmType.GEMMA3, LlmType.GEMMA4] else False
        return top.RMSNormOp(mlir_gen.get_tensor_type(input_shape),
                             in_op,
                             weight_op,
                             eps=eps,
                             weight_keep_f32=weight_keep_f32,
                             loc=self.get_loc(loc_name, mlir_gen),
                             ip=mlir_gen.insert_point).output

    def layer_norm(self, mlir_gen, in_op, norm_path: str, eps, name: str = ""):
        if not self.model.is_exist(norm_path + ".weight"):
            return in_op
        input_shape = list(in_op.type.shape)
        norm_shape = [1] * (len(input_shape) - 1) + [input_shape[-1]]
        weight_op = mlir_gen.create_weight_op(norm_path + ".weight", norm_shape)
        bias_op = mlir_gen.create_weight_op(norm_path + ".bias", norm_shape)
        loc_name = name if name else norm_path
        return top.LayerNormOp(mlir_gen.get_tensor_type(input_shape),
                               in_op,
                               weight_op,
                               bias_op,
                               normalized_shape=[input_shape[-1]],
                               axis=len(input_shape) - 1,
                               eps=eps,
                               loc=self.get_loc(loc_name, mlir_gen),
                               ip=mlir_gen.insert_point).output

    def activate(self, mlir_gen, in_op, act_type: ActType, path: str):
        input_shape = list(in_op.type.shape)
        if act_type == ActType.SILU:
            return top.SiLUOp(mlir_gen.get_tensor_type(input_shape),
                              in_op,
                              loc=self.get_loc(path + ".silu", mlir_gen),
                              ip=mlir_gen.insert_point).output
        elif act_type == ActType.GELU_PYTORCH_TANH:
            return top.GELUOp(mlir_gen.get_tensor_type(input_shape),
                              in_op,
                              approx_mode=StringAttr.get("tanh"),
                              loc=self.get_loc(path + ".gelu", mlir_gen),
                              ip=mlir_gen.insert_point).output
        elif act_type == ActType.QUICK_GELU:
            return top.SwishOp(mlir_gen.get_tensor_type(input_shape),
                               in_op,
                               beta=1.702,
                               loc=self.get_loc(path + ".swish", mlir_gen),
                               ip=mlir_gen.insert_point).output
        elif act_type == ActType.GELU:
            return top.GELUOp(mlir_gen.get_tensor_type(input_shape),
                              in_op,
                              loc=self.get_loc(path + ".gelu", mlir_gen),
                              ip=mlir_gen.insert_point).output
        elif act_type == ActType.RELU:
            return top.ReluOp(mlir_gen.get_tensor_type(input_shape),
                              in_op,
                              loc=self.get_loc(path + ".relu", mlir_gen),
                              ip=mlir_gen.insert_point).output
        else:
            raise NotImplementedError(f"Unsupported activation type: {act_type}")

    def l2norm(self, mlir_gen, in_op, name, eps=1e-6):
        # x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
        input_shape = list(in_op.type.shape)
        new_shape = list(input_shape)
        new_shape[-1] = 1
        new_op = top.MulOp(mlir_gen.get_tensor_type(input_shape), [in_op, in_op],
                           loc=self.get_loc(name + ".mul", mlir_gen),
                           ip=mlir_gen.insert_point).output
        new_op = top.ReduceOp(mlir_gen.get_tensor_type(new_shape),
                              new_op,
                              axes=[len(input_shape) - 1],
                              keepdims=True,
                              mode=StringAttr.get("ReduceSum"),
                              loc=self.get_loc(name + ".reduce", mlir_gen),
                              ip=mlir_gen.insert_point).output
        new_op = top.AddConstOp(mlir_gen.get_tensor_type(new_shape),
                                new_op,
                                const_val=eps,
                                loc=self.get_loc(name + ".eps", mlir_gen),
                                ip=mlir_gen.insert_point).output
        new_op = top.RsqrtOp(mlir_gen.get_tensor_type(new_shape),
                             new_op,
                             loc=self.get_loc(name + ".rsqrt", mlir_gen),
                             ip=mlir_gen.insert_point).output
        new_op = top.MulOp(mlir_gen.get_tensor_type(input_shape), [in_op, new_op],
                           loc=self.get_loc(name + ".l2norm", mlir_gen),
                           ip=mlir_gen.insert_point).output
        return new_op

    def init_config(self):
        c = self.model_info.config
        self.num_layers = getattr(self.llm_config, c.num_hidden_layers)
        self.rope_theta = getattr(self.llm_config, c.rope_theta, 10000.0)
        self.num_attention_heads = getattr(self.llm_config, c.num_attention_heads)
        self.num_key_value_heads = getattr(self.llm_config, c.num_key_value_heads,
                                           self.num_attention_heads)
        self.hidden_size = getattr(self.llm_config, c.hidden_size)
        self.vocab_size = getattr(self.llm_config, c.vocab_size)
        if c.intermediate_size in self.llm_config:
            self.intermediate_size = getattr(self.llm_config, c.intermediate_size)
        else:
            self.intermediate_size = getattr(self.llm_config, "shared_expert_intermediate_size")
        self.rms_norm_eps = getattr(self.llm_config, c.rms_norm_eps)
        self.head_dim = getattr(self.llm_config, "head_dim",
                                self.hidden_size // self.num_attention_heads)
        self.hidden_act = getattr(self.llm_config, c.hidden_act, ActType.SILU)
        self.kv_dim = self.num_key_value_heads * self.head_dim
        self.kv_tile = self.num_attention_heads // self.num_key_value_heads
        # for moe
        self.num_experts = getattr(self.llm_config, "num_experts", 1)
        self.num_experts_per_tok = getattr(self.llm_config, "num_experts_per_tok", 1)
        self.moe_intermediate_size = getattr(self.llm_config, "moe_intermediate_size", 1)
        self.shared_expert_intermediate_size = getattr(self.llm_config,
                                                       "shared_expert_intermediate_size", 1)
        self.mlp_only_layers = getattr(self.llm_config, "mlp_only_layers", [])
        self.decoder_sparse_step = getattr(self.llm_config, "decoder_sparse_step", 1)
        self.norm_topk_prob = getattr(self.llm_config, "norm_topk_prob", True)
        # for minicpm4
        self.scale_emb = getattr(self.llm_config, "scale_emb", 1.)
        if self.llm_type in [LlmType.GEMMA3, LlmType.GEMMA4]:
            self.scale_emb = self.hidden_size**0.5
        self.scale_depth = getattr(self.llm_config, "scale_depth", 1.)
        self.dim_model_base = getattr(self.llm_config, "dim_model_base", 1.)
        # whether llm head and embedding share weight
        self.tie_word_embeddings = getattr(self.llm_config, 'tie_word_embeddings', None)
        if self.tie_word_embeddings is None:
            self.tie_word_embeddings = getattr(self.config, 'tie_word_embeddings', False)
        # whether to merge lm_head and embedding in bmodel.  Set in the base so
        # converters that gate on it (ChatGLM3 / Phi3 / Llama3.2-V / GLM4V) are
        # defined; Gemma3/4 re-derive the same value in their own init_config.
        self.do_lmhead_merge = self.tie_word_embeddings and not self.embedding_disk and self.num_device < 2
        self.init_quantization()

    def get_qtype(self, dtype, bits):
        if dtype is None:
            # Fallback: infer from self.quantize
            if hasattr(self, 'quantize') and 'bf16' in self.quantize:
                dtype = torch.bfloat16
            else:
                dtype = torch.float16
        if dtype in (torch.float16, "float16"):
            if bits == 4:
                return "w4f16"
            elif bits == 8:
                return "w8f16"
            elif bits == 16:
                return "f16"
        elif dtype in (torch.bfloat16, "bfloat16"):
            if bits == 4:
                return "w4bf16"
            elif bits == 8:
                return "w8bf16"
            elif bits == 16:
                return "bf16"
        raise NotImplementedError(f"Not support quantize type: {dtype} with bits: {bits}")

    def _detect_vit_quantize(self):
        if getattr(self, 'vit_gguf_float', False):
            return self.half_precision_quantize
        if not hasattr(self.model, 'quantized_tensors') or not self.model.quantized_tensors:
            return self.half_precision_quantize
        for key in self.model.quantized_tensors:
            if key.startswith("model.visual."):
                info = self.model.quantized_tensors[key]
                bits = info.get('converted_bits', 8)
                dtype = torch.bfloat16 if self.half_precision_quantize == 'bf16' else torch.float16
                return self.get_qtype(dtype, bits)
        return self.half_precision_quantize

    def init_quantization(self):
        self.loader.init_quantization(self)

    def get_loc(self, names, mlir):
        if isinstance(names, str):
            return Location.fused([Location.name(names)], context=mlir.ctx)
        elif isinstance(names, list):
            return Location.fused([Location.name(n) for n in names], context=mlir.ctx)
        else:
            raise RuntimeError("Unknown names:{}".format(names))

    def lora_path(self, weight_path: str, dim: int = 0):
        # dim: which dim the lora rank is
        return f"lora.{self.lora_rank}.{dim}.{weight_path}"

    def gen_embedding_bin(self, embedding_data):
        embedding_file = os.path.join(self.config_dir, 'embedding.bin')
        if os.path.exists(embedding_file):
            logger.info("%s already exists. Skipping export.", embedding_file)
            return
        import ctypes
        weight = torch.from_numpy(embedding_data)
        if 'bf16' in self.quantize:
            tensor_data = weight.to(torch.bfloat16)
        elif 'f16' in self.quantize:
            tensor_data = weight.to(torch.float16)
        else:
            raise NotImplementedError("Not support now")
        data_ptr = tensor_data.untyped_storage().data_ptr()
        buffer = (ctypes.c_byte * (tensor_data.numel() * 2)).from_address(data_ptr)
        with open(embedding_file, 'wb') as f:
            f.write(buffer)

    def gen_embedding_lmhead_mlir(self):
        tqdm.write("generate embedding and lm_head mlir ...")
        if isinstance(self.loader, GGUFModelHandle):
            self.loader.check_lmhead_quant_consistency(self)
            self.loader.save_quantized_embedding(self)
            self.loader.save_quantized_lmhead(self)
        embedding = self.model_info.weights[LlmList.EMBEDING]
        embedding_data = self.model.read(embedding + ".weight")
        if self.embedding_disk:
            self.gen_embedding_bin(embedding_data)
        else:
            # read embedding weights
            embedding_weights = {embedding + ".weight": embedding_data}
            embedding_npz = "embedding_top_weights.npz"
            np.savez(embedding_npz, **embedding_weights)

        # read lm_head weights
        lmhead = self.model_info.weights[LlmList.LMHEAD]
        lmhead_path = lmhead + ".weight"
        norm = self.model_info.weights[LlmList.NORM]
        if self.tie_word_embeddings:
            lmhead_data = embedding_data
        else:
            lmhead_data = self.model.read(lmhead_path)
        lmhead_weights = {lmhead_path: lmhead_data}
        if self.num_device > 1 and self.model.is_exist(norm + ".weight"):
            self.set_common_weight(norm, lmhead_weights, self.rmsnorm_type)
        lmhead_npz = "lm_head_top_weights.npz"
        np.savez(lmhead_npz, **lmhead_weights)

        if self.do_lora:
            embedding_lora_weights = {}
            self.set_lora_weight(embedding_lora_weights, embedding,
                                 (self.vocab_size, self.lora_rank),
                                 (self.lora_rank, self.hidden_size))
            np.savez("embedding_lora_top_weights.npz", **embedding_lora_weights)
            lmhead_lora_weights = {}
            self.set_linear_lora_weight(lmhead_lora_weights, lmhead, self.hidden_size,
                                        self.vocab_size)
            # walkaround: avoid lmhead_lora merged with embedding_lora
            lmhead_lora_weights[f"{lmhead}.lora_A.weight"].fill(1.0)
            np.savez("lm_head_lora_top_weights.npz", **lmhead_lora_weights)

        # gen embedding mlir
        def gen_embedding_by_length(name: str, seq_length: int):
            out_shape = [1, seq_length, self.hidden_size]
            embedding_mlir = MLIRImporter([[1, seq_length]], [out_shape],
                                          name,
                                          self.platform,
                                          input_types=["INT32"],
                                          weight_file=f"../{embedding_npz}")
            input_op = embedding_mlir.create_input_op(self.get_loc("input_ids", embedding_mlir), 0)
            weight_op = embedding_mlir.create_weight_op(embedding + ".weight",
                                                        [self.vocab_size, self.hidden_size])
            new_op = top.GatherOp(embedding_mlir.get_tensor_type(out_shape),
                                  weight_op,
                                  input_op,
                                  axis=0,
                                  loc=self.get_loc(name, embedding_mlir),
                                  ip=embedding_mlir.insert_point).output
            if self.scale_emb != 1.0:
                new_op = top.MulConstOp(embedding_mlir.get_tensor_type(out_shape),
                                        new_op,
                                        const_val=self.scale_emb,
                                        loc=self.get_loc(name + ".scale", embedding_mlir),
                                        ip=embedding_mlir.insert_point).output
            embedding_mlir.create_return_op([new_op])
            self.save_mlir_module(embedding_mlir, name)

        def gen_embedding_lora_by_length(name: str, seq_length: int):
            hidden_shape = [1, seq_length, self.hidden_size]
            lora_mlir = MLIRImporter([[1, seq_length], hidden_shape], [hidden_shape],
                                     name,
                                     self.platform,
                                     input_types=["INT32", "F32"],
                                     weight_file="../embedding_lora_top_weights.npz")
            input_op = lora_mlir.create_input_op(self.get_loc("input_ids", lora_mlir), 0)
            state_op = lora_mlir.create_input_op(self.get_loc("input_states", lora_mlir), 1)
            lora_a_weight = f"{embedding}.lora_A.weight"
            weight_op = lora_mlir.create_weight_op(lora_a_weight, [self.vocab_size, self.lora_rank],
                                                   path=self.lora_path(lora_a_weight, 1))
            a_op = top.GatherOp(lora_mlir.get_tensor_type([1, seq_length, self.lora_rank]),
                                weight_op,
                                input_op,
                                axis=0,
                                loc=self.get_loc(f"{name}.lora_A", lora_mlir),
                                ip=lora_mlir.insert_point).output
            lora_b_weight = f"{embedding}.lora_B.weight"
            weight_op = lora_mlir.create_weight_op(lora_b_weight,
                                                   [self.lora_rank, self.hidden_size],
                                                   path=self.lora_path(lora_b_weight))
            b_op = top.MatMulOp(lora_mlir.get_tensor_type(hidden_shape),
                                a_op,
                                weight_op,
                                lora_mlir.none_op,
                                do_relu=False,
                                is_lora=True,
                                loc=self.get_loc(f"{name}.lora_B", lora_mlir),
                                ip=lora_mlir.insert_point).output
            if self.scale_emb != 1.0:
                b_op = top.MulConstOp(lora_mlir.get_tensor_type(hidden_shape),
                                      b_op,
                                      const_val=self.scale_emb,
                                      loc=self.get_loc(name + ".scale", lora_mlir),
                                      ip=lora_mlir.insert_point).output
            new_op = top.AddOp(lora_mlir.get_tensor_type(hidden_shape), [state_op, b_op],
                               loc=self.get_loc(f"{name}.lora_add", lora_mlir),
                               ip=lora_mlir.insert_point).output
            lora_mlir.create_return_op([new_op])
            self.save_mlir_module(lora_mlir, name)

        # gen lm_head mlir
        def gen_lm_head(name="lm_head", rows=1, vocab=None, npz=lmhead_npz):
            vocab = vocab or self.vocab_size
            out_shape = [[rows, vocab]]
            if self.lmhead_with_topk:
                out_shape = [[rows, 1]]
            lmhead_mlir = MLIRImporter([[rows, self.hidden_size]],
                                       out_shape,
                                       name,
                                       self.platform,
                                       weight_file=f"../{npz}")
            input_op = lmhead_mlir.create_input_op(self.get_loc("hidden_states", lmhead_mlir), 0)
            if self.llm_type == LlmType.MINICPM4:
                input_op = top.MulConstOp(lmhead_mlir.get_tensor_type([rows, self.hidden_size]),
                                          input_op,
                                          const_val=self.dim_model_base / self.hidden_size,
                                          loc=self.get_loc(lmhead + ".scale", lmhead_mlir),
                                          ip=lmhead_mlir.insert_point).output
            if self.num_device > 1:
                input_op = self.rms_norm(lmhead_mlir, input_op, norm)

            # weight stays [vocab, H] as the left operand so its memory layout is
            # identical to the embedding table (tied weights are deduplicated by
            # model_tool --combine).
            w_shape = [vocab, self.hidden_size]
            weight_op = lmhead_mlir.create_weight_op(lmhead + ".weight", w_shape)
            lmhead_op = top.MatMulOp(lmhead_mlir.get_tensor_type([vocab, rows]),
                                     weight_op,
                                     input_op,
                                     lmhead_mlir.none_op,
                                     do_relu=False,
                                     right_transpose=True,
                                     loc=self.get_loc(lmhead, lmhead_mlir),
                                     ip=lmhead_mlir.insert_point).output
            if rows == 1:
                lmhead_op = top.ReshapeOp(lmhead_mlir.get_tensor_type([1, vocab]),
                                          lmhead_op,
                                          loc=self.get_loc(lmhead + ".reshape", lmhead_mlir),
                                          ip=lmhead_mlir.insert_point).output
            else:
                lmhead_op = top.PermuteOp(lmhead_mlir.get_tensor_type([rows, vocab]),
                                          lmhead_op,
                                          order=[1, 0],
                                          loc=self.get_loc(lmhead + ".permute", lmhead_mlir),
                                          ip=lmhead_mlir.insert_point).output
            # Gemma4 logit softcapping
            if self.llm_type == LlmType.GEMMA4:
                softcap = getattr(self.llm_config, 'final_logit_softcapping', None)
                if softcap is not None:
                    lmhead_op = top.MulConstOp(lmhead_mlir.get_tensor_type([rows, vocab]),
                                               lmhead_op,
                                               const_val=1.0 / softcap,
                                               loc=self.get_loc(lmhead + ".softcap_div",
                                                                lmhead_mlir),
                                               ip=lmhead_mlir.insert_point).output
                    lmhead_op = top.TanhOp(lmhead_mlir.get_tensor_type([rows, vocab]),
                                           lmhead_op,
                                           loc=self.get_loc(lmhead + ".softcap_tanh", lmhead_mlir),
                                           ip=lmhead_mlir.insert_point).output
                    lmhead_op = top.MulConstOp(lmhead_mlir.get_tensor_type([rows, vocab]),
                                               lmhead_op,
                                               const_val=softcap,
                                               loc=self.get_loc(lmhead + ".softcap_mul",
                                                                lmhead_mlir),
                                               ip=lmhead_mlir.insert_point).output

            if self.lmhead_with_topk:
                topk_op = top.TopKOp(*lmhead_mlir.get_tensor_type([[rows, 1], [rows, 1]]),
                                     lmhead_op,
                                     axis=1,
                                     K=1,
                                     loc=self.get_loc(["token_value", "token_id"], lmhead_mlir),
                                     ip=lmhead_mlir.insert_point)
                # topk_op.values, topk_op.indices
                lmhead_mlir.create_return_op([topk_op.indices])
            else:
                lmhead_mlir.create_return_op([lmhead_op])

            self.save_mlir_module(lmhead_mlir, name)

        def gen_lm_head_lora():
            name = "lm_head_lora"
            out_shape = [1, self.vocab_size]
            lmhead_mlir = MLIRImporter([[1, self.hidden_size], out_shape], [out_shape],
                                       name,
                                       self.platform,
                                       input_types=["F32", "F32"],
                                       weight_file="../lm_head_lora_top_weights.npz")
            input_op = lmhead_mlir.create_input_op(self.get_loc("input_states", lmhead_mlir), 0)
            state_op = lmhead_mlir.create_input_op(self.get_loc("input_logits", lmhead_mlir), 1)
            if self.llm_type == LlmType.MINICPM4:
                input_op = top.MulConstOp(lmhead_mlir.get_tensor_type([1, self.hidden_size]),
                                          input_op,
                                          const_val=self.dim_model_base / self.hidden_size,
                                          loc=self.get_loc(lmhead + ".scale", lmhead_mlir),
                                          ip=lmhead_mlir.insert_point).output
            lora_a_weight = f"{lmhead}.lora_A.weight"
            a_weight_op = lmhead_mlir.create_weight_op(lora_a_weight,
                                                       [self.lora_rank, self.hidden_size],
                                                       path=self.lora_path(lora_a_weight))
            a_op = top.MatMulOp(lmhead_mlir.get_tensor_type([1, self.lora_rank]),
                                input_op,
                                a_weight_op,
                                lmhead_mlir.none_op,
                                do_relu=False,
                                right_transpose=True,
                                is_lora=True,
                                loc=self.get_loc(f"{name}.lora_A", lmhead_mlir),
                                ip=lmhead_mlir.insert_point).output
            lora_b_weight = f"{lmhead}.lora_B.weight"
            b_weight_op = lmhead_mlir.create_weight_op(lora_b_weight,
                                                       [self.lora_rank, self.vocab_size],
                                                       path=self.lora_path(lora_b_weight))
            b_op = top.MatMulOp(lmhead_mlir.get_tensor_type([1, self.vocab_size]),
                                a_op,
                                b_weight_op,
                                lmhead_mlir.none_op,
                                do_relu=False,
                                is_lora=True,
                                loc=self.get_loc(f"{name}.lora_B", lmhead_mlir),
                                ip=lmhead_mlir.insert_point).output
            new_op = top.AddOp(lmhead_mlir.get_tensor_type([1, self.vocab_size]), [state_op, b_op],
                               loc=self.get_loc(f"{name}.lora_add", lmhead_mlir),
                               ip=lmhead_mlir.insert_point).output
            lmhead_mlir.create_return_op([new_op])
            self.save_mlir_module(lmhead_mlir, name)

        if not self.embedding_disk:
            gen_embedding_by_length("embedding", self.max_input_length)
            gen_embedding_by_length("embedding_cache", 1)
        if self.do_mtp:
            # Trunk verify head: full vocabulary, K rows. Draft head: one row,
            # optionally the first mtp_vocab_size token ids.
            gen_lm_head(rows=self.mtp_k)
            if self.mtp_vocab_size > 0:
                mtp_lmhead_npz = "mtp_lm_head_top_weights.npz"
                np.savez(mtp_lmhead_npz, **{lmhead_path: lmhead_data[:self.mtp_vocab_size]})
                gen_lm_head("mtp_lm_head", rows=1, vocab=self.mtp_vocab_size, npz=mtp_lmhead_npz)
            else:
                gen_lm_head("mtp_lm_head", rows=1)
        else:
            gen_lm_head()
        if self.do_lora:
            gen_embedding_lora_by_length("embedding_lora", self.max_input_length)
            gen_embedding_lora_by_length("embedding_cache_lora", 1)
            gen_lm_head_lora()

    def gen_sample_head_mlir(self, max_top_k=50, min_tokens_to_keep=5):
        tqdm.write("generate greedy head and sample head mlir ...")
        name = "greedy_head"
        # greedy head
        greedy_head_mlir = MLIRImporter([[1, self.vocab_size]], [[1, 1]],
                                        name,
                                        self.platform,
                                        weight_file=None)
        input_op = greedy_head_mlir.create_input_op(self.get_loc("m_logits", greedy_head_mlir), 0)
        topk_op = top.TopKOp(*greedy_head_mlir.get_tensor_type([[1, 1], [1, 1]]),
                             input_op,
                             axis=1,
                             K=1,
                             loc=self.get_loc(["token_value", "token_id"], greedy_head_mlir),
                             ip=greedy_head_mlir.insert_point)
        greedy_head_mlir.create_return_op([topk_op.indices])
        self.save_mlir_module(greedy_head_mlir, name)

        # sample head
        constant0 = []
        constant1 = []
        for i in range(min_tokens_to_keep):
            constant0.append([0, i])
            constant1.append(1)
        sample_head_weights = {}
        sample_head_weights["Constant0"] = np.array([1.]).astype(np.float32)
        sample_head_weights["Constant1"] = np.array([constant0]).astype(np.float32)
        sample_head_weights["Constant2"] = np.array([constant1]).astype(np.float32)
        np.savez("sample_head_top_weights.npz", **sample_head_weights)

        name = "sample_head"
        sample_head_mlir = MLIRImporter(
            [[1, self.vocab_size], [1, self.seq_length], [1], [1], [1], [1]],
            [[1, max_top_k], [1, max_top_k]],
            name,
            self.platform,
            input_types=['F32', 'INT32', 'F32', 'F32', 'INT32', 'F32'],
            weight_file="../sample_head_top_weights.npz")
        ip = sample_head_mlir.insert_point

        T = sample_head_mlir.get_tensor_type
        L = lambda name: self.get_loc(name, sample_head_mlir)

        kwargs = {}
        kwargs['shape_tensor'] = [max_top_k]
        in0_op = sample_head_mlir.create_input_op(L("m_logits"), 0)
        in1_op = sample_head_mlir.create_input_op(L("input_ids"), 1)
        in2_op = sample_head_mlir.create_input_op(L("penalty"), 2)
        in3_op = sample_head_mlir.create_input_op(L("temperature"), 3)
        in4_op = sample_head_mlir.create_input_op(L("top_k"), 4, kwargs)
        in5_op = sample_head_mlir.create_input_op(L("top_p"), 5)
        gather_op = top.GatherElementsOp(T([1, self.seq_length]),
                                         in0_op,
                                         in1_op,
                                         axis=1,
                                         loc=L("GatherElements"),
                                         ip=ip).output
        cmpconst_op = top.CompareConstOp(T([1, self.seq_length]),
                                         gather_op,
                                         mode=StringAttr.get("Less"),
                                         const_val=0.,
                                         inversed=False,
                                         loc=L("CompareConst"),
                                         ip=ip).output
        mul_op = top.MulOp(T([1, self.seq_length]), [gather_op, in2_op], loc=L("Mul"), ip=ip).output
        div0_op = top.DivOp(T([1, self.seq_length]), [gather_op, in2_op], loc=L("Div0"),
                            ip=ip).output
        where0_op = top.WhereOp(T([1, self.seq_length]),
                                cmpconst_op,
                                mul_op,
                                div0_op,
                                loc=L("Where0"),
                                ip=ip).output
        scatter_op = top.ScatterElementsOp(T([1, self.vocab_size]),
                                           in0_op,
                                           in1_op,
                                           where0_op,
                                           axis=1,
                                           loc=L("ScatterElements"),
                                           ip=ip).output
        topk_op = top.TopKOp(*T([[1, max_top_k], [1, max_top_k]]),
                             scatter_op,
                             kT=in4_op,
                             axis=1,
                             K=max_top_k,
                             loc=L(["token_value", "token_idx"]),
                             ip=ip)
        div1_op = top.DivOp(T([1, max_top_k]), [topk_op.values, in3_op], loc=L("Div1"),
                            ip=ip).output
        softmax0_op = top.SoftmaxOp(T([1, max_top_k]), div1_op, axis=1, loc=L("Softmax0"),
                                    ip=ip).output
        weight0_op = sample_head_mlir.create_weight_op("Constant0", [1])
        cumsum_op = top.CumSumOp(T([1, max_top_k]),
                                 softmax0_op,
                                 weight0_op,
                                 axis=1,
                                 loc=L("CumSum"),
                                 ip=ip).output
        compare_op = top.CompareOp(T([1, max_top_k]),
                                   cumsum_op,
                                   in5_op,
                                   mode=StringAttr.get("Less"),
                                   loc=L("Compare"),
                                   ip=ip).output
        weight1_op = sample_head_mlir.create_weight_op("Constant1", [1, min_tokens_to_keep, 2])
        weight2_op = sample_head_mlir.create_weight_op("Constant2", [1, min_tokens_to_keep])
        scatternd_op = top.ScatterNDOp(T([1, max_top_k]),
                                       compare_op,
                                       weight1_op,
                                       weight2_op,
                                       reduction=0,
                                       loc=L("ScatterND"),
                                       ip=ip).output
        where1_op = top.WhereOp(T([1, max_top_k]),
                                scatternd_op,
                                div1_op,
                                sample_head_mlir.none_op,
                                y_is_const=True,
                                y_const_val=-1000.,
                                loc=L("Where1"),
                                ip=ip).output
        softmax1_op = top.SoftmaxOp(T([1, max_top_k]), where1_op, axis=1, loc=L("Softmax1"),
                                    ip=ip).output
        sample_head_mlir.create_return_op([softmax1_op, topk_op.indices])
        self.save_mlir_module(sample_head_mlir, name)

    def repeat_kv(self, mlir_gen, kv_op, len: int, prefix: str):
        unsqueeze = top.UnsqueezeOp(mlir_gen.get_tensor_type(
            [1, len, self.num_key_value_heads, 1, self.head_dim]),
                                    kv_op,
                                    loc=self.get_loc(prefix + ".unsqueeze", mlir_gen),
                                    ip=mlir_gen.insert_point,
                                    axes=[3]).output
        tile = top.TileOp(mlir_gen.get_tensor_type(
            [1, len, self.num_key_value_heads, self.kv_tile, self.head_dim]),
                          unsqueeze,
                          tile=[1, 1, 1, self.kv_tile, 1],
                          loc=self.get_loc(prefix + ".tile", mlir_gen),
                          ip=mlir_gen.insert_point).output
        rs = top.ReshapeOp(mlir_gen.get_tensor_type(
            [1, len, self.num_attention_heads, self.head_dim]),
                           tile,
                           shape=[1, -1, self.num_attention_heads, self.head_dim],
                           loc=self.get_loc(prefix + ".tile.reshape", mlir_gen),
                           ip=mlir_gen.insert_point).output
        return rs

    def mlp(self,
            mlir_gen,
            proj_gate: str,
            proj_up: str,
            proj_down: str,
            input_op,
            experts_id,
            seq_len,
            hidden_size,
            intermediate_size,
            act_type: ActType,
            is_expert: bool = False,
            num_experts: int = 1,
            num_experts_per_tok: int = 1,
            force_bias: bool = False,
            do_lora: bool = False):
        # to do: code optimize
        assert (act_type == "silu")
        proj_list = [proj_gate, proj_up, proj_down]
        if is_expert:
            weight_shape_gate, weight_shape_up, weight_shape_down = [
                num_experts, hidden_size, intermediate_size
            ], [num_experts, hidden_size,
                intermediate_size], [num_experts, intermediate_size, hidden_size]
        else:
            weight_shape_gate, weight_shape_up, weight_shape_down = [
                hidden_size, intermediate_size
            ], [hidden_size, intermediate_size], [intermediate_size, hidden_size]
        weight_shape_list = [weight_shape_gate, weight_shape_up, weight_shape_down]
        if is_expert:
            out_shape_gate, out_shape_up, out_shape_down = [
                seq_len, num_experts_per_tok, intermediate_size
            ], [seq_len, num_experts_per_tok,
                intermediate_size], [seq_len, num_experts_per_tok, hidden_size]
        else:
            out_shape_gate, out_shape_up, out_shape_down = [1, seq_len, intermediate_size
                                                            ], [1, seq_len, intermediate_size
                                                                ], [1, seq_len, hidden_size]
        out_shape_list = [out_shape_gate, out_shape_up, out_shape_down]
        bias_op_list, weight_op_list, qweight_op_list, scale_op_list, zp_op_list = [], [], [], [], []
        for i in range(len(proj_list)):
            proj, weight_shape, out_shape = proj_list[i], weight_shape_list[i], out_shape_list[i]
            if self.model.is_exist(proj + ".bias") or force_bias:
                bias_shape = [1] * (len(out_shape) - 1) + [out_shape[-1]]
                bias_op = mlir_gen.create_weight_op(proj + ".bias", bias_shape)
            else:
                bias_op = mlir_gen.none_op
            bias_op_list.append(bias_op)
            # if self.is_key_quantized(proj):
            if self.quant_mode in ["gptq", "awq", "compressed-tensors"]:
                if i in [2]:
                    if is_expert:
                        qweight_op = mlir_gen.create_weight_op(proj + ".qweight", [
                            weight_shape[0], weight_shape[2], weight_shape[1] //
                            (8 // self.quant_bits)
                        ], 'UINT8')
                        scale_shape = [
                            weight_shape[0], weight_shape[1] // self.q_group_size, weight_shape[2]
                        ]
                        scale_op = mlir_gen.create_weight_op(proj + ".scales", scale_shape)
                        zero_shape = [
                            weight_shape[0],
                            weight_shape[1] // self.q_group_size // (8 // self.quant_bits),
                            weight_shape[2]
                        ]
                        zp_op = mlir_gen.create_weight_op(proj + ".qzeros", zero_shape, 'UINT8')
                    else:
                        qweight_op = mlir_gen.create_weight_op(proj + ".qweight", [
                            weight_shape[0] // (8 // self.quant_bits) // self.q_group_size,
                            weight_shape[1] * self.q_group_size
                        ], 'UINT8')
                        scale_shape = [weight_shape[0] // self.q_group_size, weight_shape[1]
                                       ] if self.q_group_size > 0 else [1, weight_shape[1]]
                        scale_op = mlir_gen.create_weight_op(proj + ".scales", scale_shape)
                        zero_shape = [
                            weight_shape[0] // self.q_group_size //
                            (8 // self.quant_bits), weight_shape[1]
                        ] if self.q_group_size > 0 else [1, weight_shape[1]]
                        zp_op = mlir_gen.create_weight_op(proj + ".qzeros", zero_shape, 'UINT8')
                else:
                    if is_expert:
                        qweight_op = mlir_gen.create_weight_op(proj + ".qweight", [
                            weight_shape[0], weight_shape[2], weight_shape[1] //
                            (8 // self.quant_bits)
                        ], 'UINT8')
                        scale_shape = [
                            weight_shape[0], self.tpu_info.npu_num, weight_shape[2] //
                            self.tpu_info.npu_num * (weight_shape[1] // self.q_group_size)
                        ]
                        assert weight_shape[2] % self.tpu_info.npu_num == 0, \
                            f"intermediate_size={weight_shape[2]} must be divisible by npu_num={self.tpu_info.npu_num}"
                        scale_op = mlir_gen.create_weight_op(proj + ".scales", scale_shape)
                        zero_shape = [
                            weight_shape[0], self.tpu_info.npu_num,
                            weight_shape[2] // self.tpu_info.npu_num *
                            (weight_shape[1] // self.q_group_size) // (8 // self.quant_bits)
                        ]
                        zp_op = mlir_gen.create_weight_op(proj + ".qzeros", zero_shape, 'UINT8')
                    else:
                        qweight_op = mlir_gen.create_weight_op(
                            proj + ".qweight",
                            [weight_shape[1], weight_shape[0] // (8 // self.quant_bits)], 'UINT8')
                        scale_shape = [weight_shape[1], weight_shape[0] // self.q_group_size
                                       ] if self.q_group_size > 0 else [weight_shape[1], 1]
                        scale_op = mlir_gen.create_weight_op(proj + ".scales", scale_shape)
                        zero_shape = [
                            weight_shape[1], weight_shape[0] // self.q_group_size //
                            (8 // self.quant_bits)
                        ] if self.q_group_size > 0 else [weight_shape[1], 1]
                        zp_op = mlir_gen.create_weight_op(proj + ".qzeros", zero_shape, 'UINT8')
                qweight_op_list.append(qweight_op)
                scale_op_list.append(scale_op)
                zp_op_list.append(zp_op)
            else:
                if i in [0, 1]:
                    if is_expert:
                        weight_op = mlir_gen.create_weight_op(
                            proj + ".weight", [weight_shape[0], weight_shape[2], weight_shape[1]])
                    else:
                        weight_op = mlir_gen.create_weight_op(proj + ".weight",
                                                              [weight_shape[1], weight_shape[0]])
                else:
                    weight_op = mlir_gen.create_weight_op(proj + ".weight", weight_shape)
                weight_op_list.append(weight_op)
        assert (len(weight_op_list) == 3 or len(weight_op_list) == 0)
        if len(weight_op_list) == 3:
            new_op = top.MlpOp(mlir_gen.get_tensor_type(out_shape),
                               input_op,
                               weight_op_list[0],
                               weight_op_list[1],
                               weight_op_list[2],
                               bias_op_list[0],
                               bias_op_list[1],
                               bias_op_list[2],
                               experts_id,
                               right_transpose_gate=True,
                               right_transpose_up=True,
                               right_transpose_down=False,
                               is_expert=is_expert,
                               quantized=False,
                               q_group_size=self.q_group_size,
                               weight_bits=self.quant_bits,
                               num_expert=num_experts,
                               num_expert_per_tok=num_experts_per_tok,
                               scale_gate=mlir_gen.none_op,
                               scale_up=mlir_gen.none_op,
                               scale_down=mlir_gen.none_op,
                               zp_gate=mlir_gen.none_op,
                               zp_up=mlir_gen.none_op,
                               zp_down=mlir_gen.none_op,
                               loc=self.get_loc(proj_list[0] + "_mlp", mlir_gen),
                               ip=mlir_gen.insert_point).output
        else:
            new_op = top.MlpOp(mlir_gen.get_tensor_type(out_shape),
                               input_op,
                               qweight_op_list[0],
                               qweight_op_list[1],
                               qweight_op_list[2],
                               bias_op_list[0],
                               bias_op_list[1],
                               bias_op_list[2],
                               experts_id,
                               right_transpose_gate=True,
                               right_transpose_up=True,
                               right_transpose_down=False,
                               is_expert=is_expert,
                               quantized=True,
                               q_group_size=self.q_group_size,
                               weight_bits=self.quant_bits,
                               num_expert=num_experts,
                               num_expert_per_tok=num_experts_per_tok,
                               scale_gate=scale_op_list[0],
                               scale_up=scale_op_list[1],
                               scale_down=scale_op_list[2],
                               zp_gate=zp_op_list[0],
                               zp_up=zp_op_list[1],
                               zp_down=zp_op_list[2],
                               loc=self.get_loc(proj_list[0] + "_mlp", mlir_gen),
                               ip=mlir_gen.insert_point).output
        if not do_lora:
            return new_op
        else:
            raise NotImplementedError("Lora with mlp is not supported yet.")

    def linear(self,
               mlir_gen,
               proj: str,
               input_op,
               weight_shape: list,
               out_shape: list,
               force_bias: bool = False,
               do_lora: bool = False):
        if self.model.is_exist(proj + ".bias") or force_bias:
            bias_shape = [1] * (len(out_shape) - 1) + [out_shape[-1]]
            bias_op = mlir_gen.create_weight_op(proj + ".bias", bias_shape)
        else:
            bias_op = mlir_gen.none_op
        if self.quant_mode == "fp8" and self.model.is_exist(proj + ".weight_scale_inv"):
            weight_op = mlir_gen.create_weight_op(proj + ".weight",
                                                  [weight_shape[1], weight_shape[0]], "F8E4M3")
            scale_op = mlir_gen.create_weight_op(
                proj + ".weight_scale_inv",
                [weight_shape[1] // self.block_size[1], weight_shape[0] // self.block_size[0]])
            new_op = top.Fp8MatMulOp(mlir_gen.get_tensor_type(out_shape),
                                     input_op,
                                     weight_op,
                                     scale_op,
                                     bias_op,
                                     weight_transpose=True,
                                     block_size=self.block_size[0],
                                     loc=self.get_loc(proj, mlir_gen),
                                     ip=mlir_gen.insert_point).output
        elif self.quant_mode == "fp8":
            # Weight in modules_to_not_convert (e.g. vision tower) is not
            # FP8-quantized: emit a plain MatMul instead of Fp8MatMul.
            weight_op = mlir_gen.create_weight_op(proj + ".weight", weight_shape)
            new_op = top.MatMulOp(mlir_gen.get_tensor_type(out_shape),
                                  input_op,
                                  weight_op,
                                  bias_op,
                                  do_relu=False,
                                  loc=self.get_loc(proj, mlir_gen),
                                  ip=mlir_gen.insert_point).output
        elif self.is_key_quantized(proj):
            if self.nvfp4:
                # Pre-quantized NVFP4 (W4A4) linear: weight stays packed fp4
                # (u8 [N, K/2], two E2M1 codes per byte, low nibble first),
                # scale operand is the materialized dequant factor
                # (f32 [N, K/16] = e4m3_val / global_scale), zp is an
                # all-zero placeholder (nvfp4 is symmetric).
                packed_shape = [weight_shape[1], weight_shape[0] // 2]
                scale_shape = [weight_shape[1], weight_shape[0] // self.q_group_size
                               ] if self.q_group_size > 0 else [weight_shape[1], 1]
                qweight_op = mlir_gen.create_weight_op(proj + ".weight_packed", packed_shape,
                                                       'UINT8')
                scale_op = mlir_gen.create_weight_op(proj + ".weight_scale", scale_shape)
                zp_op = mlir_gen.create_weight_op(proj + ".qzeros", scale_shape, 'UINT8')
                new_op = top.A16MatMulOp(mlir_gen.get_tensor_type(out_shape),
                                         input_op,
                                         qweight_op,
                                         scale_op,
                                         zp_op,
                                         bias_op,
                                         right_transpose=True,
                                         q_group_size=self.q_group_size,
                                         weight_bits=4,
                                         dq_type=StringAttr.get('NVF4'),
                                         loc=self.get_loc(proj, mlir_gen),
                                         ip=mlir_gen.insert_point)
                # per-tensor global scales (gs = 2688 / amax units), consumed
                # by the runtime paths / future pl backend
                act_gs = getattr(self.loader, "nvfp4_act_scales", {}).get(proj)
                w_gs = getattr(self.loader, "nvfp4_weight_scales", {}).get(proj)
                if act_gs is not None:
                    new_op.operation.attributes['nvf4_global_scale_left'] = FloatAttr.get_f32(
                        act_gs)
                if w_gs is not None:
                    new_op.operation.attributes['nvf4_global_scale_right'] = FloatAttr.get_f32(w_gs)
                new_op = new_op.output
            else:
                quant_info = self.model.quantized_tensors.get(proj, {}) \
                    if hasattr(self.model, 'quantized_tensors') else {}
                weight_bits = quant_info.get('converted_bits', self.quant_bits)
                qweight_shape = [weight_shape[1], weight_shape[0] // (8 // weight_bits)]
                scale_shape = [weight_shape[1], weight_shape[0] // self.q_group_size
                               ] if self.q_group_size > 0 else [weight_shape[1], 1]
                right_transpose = True
                qweight_op = mlir_gen.create_weight_op(proj + ".qweight", qweight_shape, 'UINT8')
                scale_op = mlir_gen.create_weight_op(proj + ".scales", scale_shape)
                zp_op = mlir_gen.create_weight_op(proj + ".qzeros", scale_shape, 'UINT8')
                new_op = top.A16MatMulOp(mlir_gen.get_tensor_type(out_shape),
                                         input_op,
                                         qweight_op,
                                         scale_op,
                                         zp_op,
                                         bias_op,
                                         right_transpose=right_transpose,
                                         q_group_size=self.q_group_size,
                                         weight_bits=weight_bits,
                                         loc=self.get_loc(proj, mlir_gen),
                                         ip=mlir_gen.insert_point).output
        else:
            weight_op = mlir_gen.create_weight_op(proj + ".weight", weight_shape)
            new_op = top.MatMulOp(mlir_gen.get_tensor_type(out_shape),
                                  input_op,
                                  weight_op,
                                  bias_op,
                                  do_relu=False,
                                  loc=self.get_loc(proj, mlir_gen),
                                  ip=mlir_gen.insert_point).output
        if not do_lora:
            return new_op
        if bias_op is not mlir_gen.none_op:
            raise NotImplementedError("Lora with bias is not supported yet.")
        # add lora
        lora_a_weight = f"{proj}.lora_A.weight"
        lora_b_weight = f"{proj}.lora_B.weight"
        weight_op = mlir_gen.create_weight_op(lora_a_weight, [self.lora_rank, weight_shape[0]],
                                              path=self.lora_path(lora_a_weight))
        lora_a_shape = list(out_shape)
        lora_a_shape[-1] = self.lora_rank
        lora_op = top.MatMulOp(mlir_gen.get_tensor_type(lora_a_shape),
                               input_op,
                               weight_op,
                               mlir_gen.none_op,
                               do_relu=False,
                               right_transpose=True,
                               is_lora=True,
                               loc=self.get_loc(f"{proj}.lora_A", mlir_gen),
                               ip=mlir_gen.insert_point).output
        weight_op = mlir_gen.create_weight_op(lora_b_weight, [self.lora_rank, weight_shape[1]],
                                              path=self.lora_path(lora_b_weight))
        lora_op = top.MatMulOp(mlir_gen.get_tensor_type(out_shape),
                               lora_op,
                               weight_op,
                               mlir_gen.none_op,
                               do_relu=False,
                               is_lora=True,
                               loc=self.get_loc(f"{proj}.lora_B", mlir_gen),
                               ip=mlir_gen.insert_point).output
        new_op = top.AddOp(mlir_gen.get_tensor_type(out_shape), [new_op, lora_op],
                           loc=self.get_loc(proj + ".lora_add", mlir_gen),
                           ip=mlir_gen.insert_point).output
        return new_op

    def moe(self,
            mlir_gen,
            proj_shared_gate: str,
            proj_shared_expert_gate: str,
            proj_shared_expert_up: str,
            proj_shared_expert_down: str,
            proj_gate: str,
            proj_experts_gate: str,
            proj_experts_up: str,
            proj_experts_down: str,
            input_op,
            seq_len,
            act_type: ActType,
            num_split_fused_moe: 1,
            force_bias: bool = False,
            do_lora: bool = False):
        need_shared_output = True
        if not proj_shared_gate and not proj_shared_expert_gate and not proj_shared_expert_up and not proj_shared_expert_down:
            need_shared_output = False
        assert (act_type == "silu")
        if need_shared_output:
            # shared gate
            shared_gate = self.linear(mlir_gen, proj_shared_gate, input_op, [self.hidden_size, 1],
                                      [1, seq_len, 1])
            sigmoid = top.SigmoidOp(mlir_gen.get_tensor_type([1, seq_len, 1]),
                                    shared_gate,
                                    loc=self.get_loc(proj_shared_gate + "_sigmoid", mlir_gen),
                                    ip=mlir_gen.insert_point).output
            # shared mlp
            if self.fused_mlp:
                shared_mlp = self.mlp(mlir_gen,
                                      proj_shared_expert_gate,
                                      proj_shared_expert_up,
                                      proj_shared_expert_down,
                                      input_op,
                                      mlir_gen.none_op,
                                      seq_len,
                                      self.hidden_size,
                                      self.intermediate_size,
                                      act_type,
                                      is_expert=False)
            else:
                shared_mlp_gate = self.linear(mlir_gen, proj_shared_expert_gate, input_op,
                                              [self.hidden_size, self.intermediate_size],
                                              [1, seq_len, self.intermediate_size])
                shared_mlp_up = self.linear(mlir_gen, proj_shared_expert_up, input_op,
                                            [self.hidden_size, self.intermediate_size],
                                            [1, seq_len, self.intermediate_size])
                shared_mlp_silu = self.activate(mlir_gen, shared_mlp_gate, act_type,
                                                proj_shared_expert_gate)
                shared_mlp_mul = top.MulOp(mlir_gen.get_tensor_type(
                    [1, seq_len, self.intermediate_size]), [shared_mlp_silu, shared_mlp_up],
                                           loc=self.get_loc(proj_shared_expert_gate + "_mul",
                                                            mlir_gen),
                                           ip=mlir_gen.insert_point).output
                shared_mlp = self.linear(mlir_gen, proj_shared_expert_down, shared_mlp_mul,
                                         [self.intermediate_size, self.hidden_size],
                                         [1, seq_len, self.hidden_size])
            shared_output = top.MulOp(mlir_gen.get_tensor_type([1, seq_len, self.hidden_size]),
                                      [shared_mlp, sigmoid],
                                      loc=self.get_loc(proj_shared_gate + "_mul", mlir_gen),
                                      ip=mlir_gen.insert_point).output

        # gate
        gate = self.linear(mlir_gen, proj_gate, input_op, [self.hidden_size, self.num_experts],
                           [1, seq_len, self.num_experts])
        softmax = top.SoftmaxOp(mlir_gen.get_tensor_type([1, seq_len, self.num_experts]),
                                gate,
                                axis=2,
                                loc=self.get_loc(proj_gate + "_softmax", mlir_gen),
                                ip=mlir_gen.insert_point).output

        topk = top.TopKOp(mlir_gen.get_tensor_type([1, seq_len, self.num_experts_per_tok]),
                          mlir_gen.get_tensor_type([1, seq_len, self.num_experts_per_tok]),
                          softmax,
                          axis=2,
                          K=self.num_experts_per_tok,
                          use_hau=seq_len > 1,
                          loc=self.get_loc([proj_gate + "_values", proj_gate + "_indices"],
                                           mlir_gen),
                          ip=mlir_gen.insert_point)
        routing_scores, expert_ids = topk.values, topk.indices

        # experts mlp
        if num_split_fused_moe < 2:
            experts_mlp = self.mlp(mlir_gen,
                                   proj_experts_gate,
                                   proj_experts_up,
                                   proj_experts_down,
                                   input_op,
                                   expert_ids,
                                   seq_len,
                                   self.hidden_size,
                                   self.moe_intermediate_size,
                                   act_type,
                                   is_expert=True,
                                   num_experts=self.num_experts,
                                   num_experts_per_tok=self.num_experts_per_tok
                                   )  #[batch(1) * seq_len, num_experts_per_tok, hidden_size]
        else:
            split_size = math.ceil(self.moe_intermediate_size / num_split_fused_moe)
            for split_id in range(num_split_fused_moe):
                if split_id == num_split_fused_moe - 1:
                    split_size = self.moe_intermediate_size - split_id * split_size
                experts_mlp_split = self.mlp(mlir_gen,
                                             proj_experts_gate + ".split" + str(split_id),
                                             proj_experts_up + ".split" + str(split_id),
                                             proj_experts_down + ".split" + str(split_id),
                                             input_op,
                                             expert_ids,
                                             seq_len,
                                             self.hidden_size,
                                             split_size,
                                             act_type,
                                             is_expert=True,
                                             num_experts=self.num_experts,
                                             num_experts_per_tok=self.num_experts_per_tok)
                if split_id == 0:
                    experts_mlp = experts_mlp_split
                else:
                    experts_mlp = top.AddOp(mlir_gen.get_tensor_type(
                        [seq_len, self.num_experts_per_tok, self.hidden_size]),
                                            [experts_mlp, experts_mlp_split],
                                            loc=self.get_loc(
                                                proj_experts_gate + "_experts_mlp" + str(split_id),
                                                mlir_gen),
                                            ip=mlir_gen.insert_point).output
        if self.norm_topk_prob:
            routing_scores_sum = top.ReduceOp(mlir_gen.get_tensor_type([1, seq_len, 1]),
                                              routing_scores,
                                              axes=[2],
                                              keepdims=True,
                                              mode=StringAttr.get("ReduceSum"),
                                              loc=self.get_loc(proj_experts_gate + "_reducesum1",
                                                               mlir_gen),
                                              ip=mlir_gen.insert_point).output
            routing_scores = top.DivOp(mlir_gen.get_tensor_type(
                [1, seq_len, self.num_experts_per_tok]), [routing_scores, routing_scores_sum],
                                       loc=self.get_loc(proj_experts_gate + "_div", mlir_gen),
                                       ip=mlir_gen.insert_point).output
        routing_scores_reshape = top.ReshapeOp(
            mlir_gen.get_tensor_type([seq_len, self.num_experts_per_tok, 1]),
            routing_scores,
            shape=[-1, self.num_experts_per_tok, 1],
            loc=self.get_loc(proj_experts_gate + "_routing_scores", mlir_gen),
            ip=mlir_gen.insert_point).output
        experts_mlp_scores = top.MulOp(
            mlir_gen.get_tensor_type([seq_len, self.num_experts_per_tok,
                                      self.hidden_size]), [experts_mlp, routing_scores_reshape],
            loc=self.get_loc(proj_experts_gate + "_experts_mlp_scores", mlir_gen),
            ip=mlir_gen.insert_point).output
        experts_mlp_reduce = top.ReduceOp(mlir_gen.get_tensor_type([seq_len, self.hidden_size]),
                                          experts_mlp_scores,
                                          axes=[1],
                                          keepdims=False,
                                          mode=StringAttr.get("ReduceSum"),
                                          loc=self.get_loc(proj_experts_gate + "_reducesum2",
                                                           mlir_gen),
                                          ip=mlir_gen.insert_point).output
        experts_mlp_output = top.ReshapeOp(mlir_gen.get_tensor_type([1, seq_len, self.hidden_size]),
                                           experts_mlp_reduce,
                                           shape=[1, -1, self.hidden_size],
                                           loc=self.get_loc(
                                               proj_experts_gate + "_experts_mlp_output", mlir_gen),
                                           ip=mlir_gen.insert_point).output
        if need_shared_output:
            # moe block res
            moe_block_res = top.AddOp(mlir_gen.get_tensor_type([1, seq_len, self.hidden_size]),
                                      [shared_output, experts_mlp_output],
                                      loc=self.get_loc(proj_experts_gate + "_moe_block_res",
                                                       mlir_gen),
                                      ip=mlir_gen.insert_point).output
            return moe_block_res
        else:
            return experts_mlp_output

    # q_embed = (q * cos) + (rotate_half(q) * sin)
    # k_embed = (k * cos) + (rotate_half(k) * sin)
    def rotary_pos(self, mlir_gen, in_op, cos_op, sin_op, out_name: str):
        in_shape = in_op.type.shape
        prefix = f"{out_name}.rotary_pos"
        half_shape = list(in_shape)
        half_shape[-1] = half_shape[-1] // 2
        mul_q_proj = top.MulOp(mlir_gen.get_tensor_type(in_shape), [in_op, cos_op],
                               loc=self.get_loc(prefix + ".mul0", mlir_gen),
                               ip=mlir_gen.insert_point).output
        half_q0 = top.SliceOp(mlir_gen.get_tensor_type(half_shape),
                              in_op,
                              mlir_gen.none_op,
                              mlir_gen.none_op,
                              mlir_gen.none_op,
                              offset=[0, 0, 0, 0],
                              steps=[1, 1, 1, 1],
                              ends=half_shape,
                              axes=[],
                              loc=self.get_loc(prefix + ".slice1", mlir_gen),
                              ip=mlir_gen.insert_point).output

        half_q1 = top.SliceOp(mlir_gen.get_tensor_type(half_shape),
                              in_op,
                              mlir_gen.none_op,
                              mlir_gen.none_op,
                              mlir_gen.none_op,
                              offset=[0, 0, 0, half_shape[-1]],
                              steps=[1, 1, 1, 1],
                              ends=in_shape,
                              axes=[],
                              loc=self.get_loc(prefix + ".slice2", mlir_gen),
                              ip=mlir_gen.insert_point).output

        neg_half_q1 = top.MulConstOp(mlir_gen.get_tensor_type(half_shape),
                                     half_q1,
                                     const_val=-1.0,
                                     loc=self.get_loc(prefix + ".neg3", mlir_gen),
                                     ip=mlir_gen.insert_point).output
        new_q = top.ConcatOp(mlir_gen.get_tensor_type(in_shape), [neg_half_q1, half_q0],
                             axis=3,
                             loc=self.get_loc(prefix + ".concat4", mlir_gen),
                             ip=mlir_gen.insert_point).output
        new_q = top.MulOp(mlir_gen.get_tensor_type(in_shape), [new_q, sin_op],
                          loc=self.get_loc(prefix + ".mul5", mlir_gen),
                          ip=mlir_gen.insert_point).output
        new_q = top.AddOp(mlir_gen.get_tensor_type(in_shape), [mul_q_proj, new_q],
                          loc=self.get_loc(out_name, mlir_gen),
                          ip=mlir_gen.insert_point).output
        return new_q

    def apply_rotary_pos(self,
                         mlir_gen,
                         pos_op,
                         q_op,
                         k_op,
                         rotary_cos: str,
                         rotary_sin: str,
                         seq_length: int = None):
        # seq_length defaults to self.seq_length; pass an explicit value when the
        # rotary cos/sin weight shape must differ from the model's full SEQLEN
        # (e.g. a per-frame KV cache sized to a shorter history). Do NOT mutate
        # self.seq_length instead — MLIR gen runs in a ThreadPoolExecutor under
        # --no-debug, so an instance-state swap races with sibling net gen.
        sl = self.seq_length if seq_length is None else seq_length
        dim = pos_op.type.shape[-1]
        weight_op = mlir_gen.create_weight_op(rotary_cos + ".weight", [sl, 1, self.head_dim])
        cos_op = top.GatherOp(mlir_gen.get_tensor_type([1, dim, 1, self.head_dim]),
                              weight_op,
                              pos_op,
                              axis=0,
                              loc=self.get_loc(rotary_cos, mlir_gen),
                              ip=mlir_gen.insert_point).output
        weight_op = mlir_gen.create_weight_op(rotary_sin + ".weight", [sl, 1, self.head_dim])
        sin_op = top.GatherOp(mlir_gen.get_tensor_type([1, dim, 1, self.head_dim]),
                              weight_op,
                              pos_op,
                              axis=0,
                              loc=self.get_loc(rotary_sin, mlir_gen),
                              ip=mlir_gen.insert_point).output
        q_op_shape = q_op.type.shape
        q_op = top.RopeOp(mlir_gen.get_tensor_type(q_op_shape),
                          q_op,
                          sin_op,
                          cos_op,
                          rope_mode=StringAttr.get("contiguous_halves"),
                          loc=self.get_loc("q_proj", mlir_gen),
                          ip=mlir_gen.insert_point).output
        k_op_shape = k_op.type.shape
        k_op = top.RopeOp(mlir_gen.get_tensor_type(k_op_shape),
                          k_op,
                          sin_op,
                          cos_op,
                          rope_mode=StringAttr.get("contiguous_halves"),
                          loc=self.get_loc("k_cache", mlir_gen),
                          ip=mlir_gen.insert_point).output
        return q_op, k_op

    def set_linear_lora_weight(self, weight_dict: dict, path: str, K: int, N: int):
        self.set_lora_weight(weight_dict, path, (self.lora_rank, K), (self.lora_rank, N))

    def set_lora_weight(self, weight_dict: dict, path: str, A_shape: tuple[int],
                        B_shape: tuple[int]):
        lora_a_path = path + ".lora_A.weight"
        lora_b_path = path + ".lora_B.weight"
        weight_dict[lora_a_path] = np.zeros(A_shape, dtype=np.float32)
        weight_dict[lora_b_path] = np.zeros(B_shape, dtype=np.float32)

    def set_linear_weight(self, path: str, weight_dict: dict, do_lora: bool = False):
        self.loader.set_linear_weight(self, path, weight_dict, do_lora)

    def set_common_weight(self, path: str, weight_dict: dict, type=WeightType.NORMAL):
        self.loader.set_common_weight(self, path, weight_dict, type)

    def create_small_attn_mask(self):
        """Create a small upper-triangular mask for dynamic prefill FAttentionOp.

        Returns a MASK_SIZE x MASK_SIZE upper-triangular matrix filled with -1e9
        below the diagonal, suitable for use as a static weight in FAttentionOp
        when dynamic mode is enabled (eliminating the need for a dynamic mask input).
        """
        return np.triu(
            np.ones((self.MASK_SIZE, self.MASK_SIZE), dtype=np.float32) * (-1.0e9),
            k=1,
        )

    def save_small_attn_mask_weight(self, weight_dict: dict):
        """Save the small attention mask into the weight dict if dynamic mode is on.

        When self.dynamic is True, adds a small upper-triangular mask weight so
        the prefill FAttentionOp can reference it as a static weight instead of
        a dynamic input. This reduces MLIR input complexity (2 inputs vs 3).
        """
        if self.use_small_mask():
            weight_dict[self.ATTN_MASK_WEIGHT] = self.create_small_attn_mask()

    def get_fattention_mask_op(self, block_mlir, in2_op=None):
        """Get the mask operand for FAttentionOp in prefill phase.

        In dynamic mode, uses a static weight op (small 256x256 upper-triangular mask).
        In static mode, uses the dynamic mask input (in2_op).
        Returns (mask_op, mask_size) tuple.
        """
        if self.use_small_mask():
            mask_op = block_mlir.create_weight_op(self.ATTN_MASK_WEIGHT,
                                                  [self.MASK_SIZE, self.MASK_SIZE])
            mask_size = self.MASK_SIZE
        else:
            mask_op = in2_op
            mask_size = 0
        return mask_op, mask_size

    def create_decode_mask_placeholder(self, block_mlir):
        """Create a placeholder weight op for the attention mask in decode phase.

        When dynamic mode is on, prefill uses the small mask as a weight, which
        gets saved in the shared weight file. The decode block must also reference
        this weight (as a placeholder) so the weight file layout stays consistent
        between prefill and decode blocks.
        """
        if self.use_small_mask():
            block_mlir.create_weight_op(
                self.ATTN_MASK_WEIGHT,
                [self.MASK_SIZE, self.MASK_SIZE],
                placeholder="F32",
            )

    def split_fused_moe(self):

        def align(x, a):
            return int((x + a - 1) / a) * a

        batch = 1
        num_split = 1
        dtype = self.quantize
        if self.quant_mode:
            return num_split
        assert dtype in ["bf16", "f16"]
        _info = get_tpu_info(self.chip)
        _npu_num = _info.npu_num
        dtype_size = {"bf16": 2, "f16": 2, "f32": 4}
        sfu_taylor_exp_len = {"bf16": 7, "f16": 7, "f32": 10}
        _tpu_eu_num = {
            dtype: _info.eu_num(bytesize)
            for dtype, bytesize in [("bf16", 2), ("f16", 2), ("f32", 4)]
        }
        _local_mem_size = _info.lmem_bytes

        def local_mem_need(batch, input_w, middle_w, dtype):
            input_size = math.ceil(batch / _npu_num) * align(1 * input_w,
                                                             _tpu_eu_num[dtype]) * dtype_size[dtype]
            weight0_size = math.ceil(middle_w / _npu_num) * align(
                1 * input_w, _tpu_eu_num[dtype]) * dtype_size[dtype]
            weight1_size = weight0_size
            weight2_size = weight0_size
            middle_buffer_f16_size = math.ceil(batch / _npu_num) * align(
                1 * middle_w, _tpu_eu_num[dtype]) * dtype_size[dtype]
            middle_buffer_f32_size = math.ceil(batch / _npu_num) * align(
                1 * middle_w, _tpu_eu_num["f32"]) * dtype_size["f32"]
            exp_coeff_size = align(1 * sfu_taylor_exp_len["f32"],
                                   _tpu_eu_num["f32"]) * dtype_size["f32"]
            output_size = math.ceil(batch / _npu_num) * align(
                1 * input_w, _tpu_eu_num["f32"]) * dtype_size["f32"]
            middle_buffer_w_f16_size = math.ceil(middle_w / _npu_num) * align(
                1 * input_w, _tpu_eu_num[dtype]) * dtype_size[dtype]
            return input_size + weight0_size + weight1_size + weight2_size + middle_buffer_f16_size + middle_buffer_f32_size * 5 + exp_coeff_size + output_size + middle_buffer_w_f16_size

        while (num_split < self.moe_intermediate_size):
            middle_w = math.ceil(self.moe_intermediate_size / num_split)
            mem_need = local_mem_need(batch, self.hidden_size, middle_w, dtype)
            if (mem_need < _local_mem_size):
                break
            num_split += 1
        return num_split

    def gen_mtp_mlir(self):
        """Generate the MTP (NextN draft head) nets ``mtp_block`` /
        ``mtp_block_cache``. Only converters whose model ships an MTP head
        override this; the default rejects ``--mtp``."""
        raise NotImplementedError(f"--mtp is not supported for {self.llm_type}")

    def gen_block_mlir(self, idx: int):
        return self._gen_block_mlir_impl(idx)

    @staticmethod
    def _pack_int4_along_last(data):
        """Pack uint8 values 0..15 into int4 pairs along the last axis.

        Even indices occupy the low nibble and odd indices the high nibble,
        matching the GPTQ/AWQ expert zero-point layout consumed by fused Mlp.
        """
        if data.shape[-1] % 2 != 0:
            raise RuntimeError("qzeros last dim {} is not even, cannot pack int4".format(
                data.shape[-1]))
        low = data[..., 0::2].astype(np.uint8)
        high = data[..., 1::2].astype(np.uint8)
        return np.ascontiguousarray(low | (high << 4))

    def _set_moe_expert_weights(self, weight_dict, shared_gate, shared_expert_gate,
                                shared_expert_up, shared_expert_down, gate, experts_gate,
                                experts_up, experts_down):
        """Set MoE expert weights (shared + per-expert) into weight_dict,
        combining per-expert weights according to quant_mode."""
        self.set_linear_weight(shared_gate, weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(shared_expert_gate, weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(shared_expert_up, weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(shared_expert_down, weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(gate, weight_dict, do_lora=self.do_lora)
        gate_prefix, gate_suffix = experts_gate.split("expert_id")
        up_prefix, up_suffix = experts_up.split("expert_id")
        down_prefix, down_suffix = experts_down.split("expert_id")
        # set every single expert weight
        experts_gate_weight_list, experts_up_weight_list, experts_down_weight_list = [], [], []
        experts_gate_qweight_list, experts_up_qweight_list, experts_down_qweight_list = [], [], []
        experts_gate_scales_list, experts_up_scales_list, experts_down_scales_list = [], [], []
        experts_gate_qzeros_list, experts_up_qzeros_list, experts_down_qzeros_list = [], [], []
        for expert_id in range(self.num_experts):
            real_experts_gate = gate_prefix + str(expert_id) + gate_suffix
            real_experts_up = up_prefix + str(expert_id) + up_suffix
            real_experts_down = down_prefix + str(expert_id) + down_suffix
            self.set_linear_weight(real_experts_gate, weight_dict, do_lora=self.do_lora)
            self.set_linear_weight(real_experts_up, weight_dict, do_lora=self.do_lora)
            self.set_linear_weight(real_experts_down, weight_dict, do_lora=self.do_lora)
            if not self.quant_mode:
                experts_gate_weight_list.append(weight_dict[real_experts_gate + ".weight"])
                experts_up_weight_list.append(weight_dict[real_experts_up + ".weight"])
                experts_down_weight_list.append(weight_dict[real_experts_down + ".weight"])
                del weight_dict[real_experts_gate + ".weight"]
                del weight_dict[real_experts_up + ".weight"]
                del weight_dict[real_experts_down + ".weight"]
            elif self.quant_mode in ["gptq", "awq", "compressed-tensors"]:
                experts_gate_qweight_list.append(weight_dict[real_experts_gate + ".qweight"])
                experts_up_qweight_list.append(weight_dict[real_experts_up + ".qweight"])
                experts_down_qweight_list.append(weight_dict[real_experts_down + ".qweight"])
                del weight_dict[real_experts_gate + ".qweight"]
                del weight_dict[real_experts_up + ".qweight"]
                del weight_dict[real_experts_down + ".qweight"]
                experts_gate_scales_list.append(weight_dict[real_experts_gate + ".scales"])
                experts_up_scales_list.append(weight_dict[real_experts_up + ".scales"])
                experts_down_scales_list.append(weight_dict[real_experts_down + ".scales"])
                del weight_dict[real_experts_gate + ".scales"]
                del weight_dict[real_experts_up + ".scales"]
                del weight_dict[real_experts_down + ".scales"]
                # compressed-tensors keeps one uint8 zero per group. Fused Mlp
                # expects the GPTQ/AWQ layout: two int4 zeros packed per byte.
                gate_z = weight_dict[real_experts_gate + ".qzeros"]
                up_z = weight_dict[real_experts_up + ".qzeros"]
                down_z = weight_dict[real_experts_down + ".qzeros"]
                if self.quant_bits == 4:
                    gate_groups = self.hidden_size // self.q_group_size
                    down_groups = self.moe_intermediate_size // self.q_group_size
                    if (self.quant_mode == "compressed-tensors" or gate_z.shape[-1] == gate_groups):
                        gate_z = self._pack_int4_along_last(gate_z)
                        up_z = self._pack_int4_along_last(up_z)
                    if (self.quant_mode == "compressed-tensors" or down_z.shape[-1] == down_groups):
                        down_z = self._pack_int4_along_last(down_z)
                experts_gate_qzeros_list.append(gate_z)
                experts_up_qzeros_list.append(up_z)
                experts_down_qzeros_list.append(down_z)
                del weight_dict[real_experts_gate + ".qzeros"]
                del weight_dict[real_experts_up + ".qzeros"]
                del weight_dict[real_experts_down + ".qzeros"]
        # combine experts weight as one
        if not self.quant_mode:
            experts_gate_weight = (np.concatenate(experts_gate_weight_list,
                                                  axis=0)).reshape(self.num_experts,
                                                                   self.hidden_size,
                                                                   self.moe_intermediate_size)
            experts_up_weight = (np.concatenate(experts_up_weight_list,
                                                axis=0)).reshape(self.num_experts, self.hidden_size,
                                                                 self.moe_intermediate_size)
            experts_down_weight = (np.concatenate(experts_down_weight_list,
                                                  axis=0)).reshape(self.num_experts,
                                                                   self.moe_intermediate_size,
                                                                   self.hidden_size)
            weight_dict[experts_gate + ".weight"] = np.ascontiguousarray(
                np.transpose(experts_gate_weight, (0, 2, 1)))
            weight_dict[experts_up + ".weight"] = np.ascontiguousarray(
                np.transpose(experts_up_weight, (0, 2, 1)))
            weight_dict[experts_down + ".weight"] = np.ascontiguousarray(experts_down_weight)
            del experts_gate_weight_list, experts_up_weight_list, experts_down_weight_list
        elif self.quant_mode in ["gptq", "awq", "compressed-tensors"]:
            experts_gate_qweight = (np.concatenate(experts_gate_qweight_list, axis=0)).reshape(
                self.num_experts, self.moe_intermediate_size,
                self.hidden_size // (8 // self.quant_bits))
            experts_up_qweight = (np.concatenate(experts_up_qweight_list, axis=0)).reshape(
                self.num_experts, self.moe_intermediate_size,
                self.hidden_size // (8 // self.quant_bits))
            experts_down_qweight = (np.concatenate(experts_down_qweight_list, axis=0)).reshape(
                self.num_experts, self.hidden_size,
                self.moe_intermediate_size // (8 // self.quant_bits))
            weight_dict[experts_gate + ".qweight"] = np.ascontiguousarray(experts_gate_qweight)
            weight_dict[experts_up + ".qweight"] = np.ascontiguousarray(experts_up_qweight)
            weight_dict[experts_down + ".qweight"] = np.ascontiguousarray(experts_down_qweight)
            del experts_gate_qweight_list, experts_up_qweight_list, experts_down_qweight_list
            experts_gate_scales = (np.concatenate(experts_gate_scales_list, axis=0)).reshape(
                self.num_experts, self.moe_intermediate_size, self.hidden_size // self.q_group_size)
            experts_up_scales = (np.concatenate(experts_up_scales_list, axis=0)).reshape(
                self.num_experts, self.moe_intermediate_size, self.hidden_size // self.q_group_size)
            experts_down_scales = (np.concatenate(experts_down_scales_list, axis=0)).reshape(
                self.num_experts, self.hidden_size, self.moe_intermediate_size // self.q_group_size)
            assert self.moe_intermediate_size % self.tpu_info.npu_num == 0, \
                f"moe_intermediate_size={self.moe_intermediate_size} must be divisible by npu_num={self.tpu_info.npu_num}"
            weight_dict[experts_gate + ".scales"] = np.ascontiguousarray(
                experts_gate_scales.reshape(self.num_experts,
                                            self.moe_intermediate_size // self.tpu_info.npu_num,
                                            self.tpu_info.npu_num,
                                            self.hidden_size // self.q_group_size).transpose(
                                                0, 2, 1,
                                                3).reshape(self.num_experts,
                                                           self.moe_intermediate_size,
                                                           self.hidden_size // self.q_group_size))
            weight_dict[experts_up + ".scales"] = np.ascontiguousarray(
                experts_up_scales.reshape(self.num_experts,
                                          self.moe_intermediate_size // self.tpu_info.npu_num,
                                          self.tpu_info.npu_num,
                                          self.hidden_size // self.q_group_size).transpose(
                                              0, 2, 1,
                                              3).reshape(self.num_experts,
                                                         self.moe_intermediate_size,
                                                         self.hidden_size // self.q_group_size))
            weight_dict[experts_down + ".scales"] = np.ascontiguousarray(
                np.transpose(experts_down_scales, (0, 2, 1)))
            del experts_gate_scales_list, experts_up_scales_list, experts_down_scales_list
            experts_gate_qzeros = (np.concatenate(experts_gate_qzeros_list, axis=0)).reshape(
                self.num_experts, self.moe_intermediate_size,
                self.hidden_size // self.q_group_size // (8 // self.quant_bits))
            experts_up_qzeros = (np.concatenate(experts_up_qzeros_list, axis=0)).reshape(
                self.num_experts, self.moe_intermediate_size,
                self.hidden_size // self.q_group_size // (8 // self.quant_bits))
            experts_down_qzeros = (np.concatenate(experts_down_qzeros_list, axis=0)).reshape(
                self.num_experts, self.hidden_size,
                self.moe_intermediate_size // self.q_group_size // (8 // self.quant_bits))
            weight_dict[experts_gate + ".qzeros"] = np.ascontiguousarray(
                experts_gate_qzeros.reshape(
                    self.num_experts, self.moe_intermediate_size // self.tpu_info.npu_num,
                    self.tpu_info.npu_num,
                    self.hidden_size // self.q_group_size // (8 // self.quant_bits)).transpose(
                        0, 2, 1,
                        3).reshape(self.num_experts, self.moe_intermediate_size,
                                   self.hidden_size // self.q_group_size // (8 // self.quant_bits)))
            weight_dict[experts_up + ".qzeros"] = np.ascontiguousarray(
                experts_up_qzeros.reshape(
                    self.num_experts, self.moe_intermediate_size // self.tpu_info.npu_num,
                    self.tpu_info.npu_num,
                    self.hidden_size // self.q_group_size // (8 // self.quant_bits)).transpose(
                        0, 2, 1,
                        3).reshape(self.num_experts, self.moe_intermediate_size,
                                   self.hidden_size // self.q_group_size // (8 // self.quant_bits)))
            weight_dict[experts_down + ".qzeros"] = np.ascontiguousarray(
                np.transpose(experts_down_qzeros, (0, 2, 1)))
            del experts_gate_qzeros_list, experts_up_qzeros_list, experts_down_qzeros_list

    def _gen_block_mlir_impl(self, idx: int):
        tqdm.write(f"generate block_{idx} mlir ...")
        # torch path
        TOP_PATH = f'{self.model_info.weights[LlmList.LAYERS]}.{idx}.'
        input_ln = TOP_PATH + self.model_info.weights[LlmList.INPUT_LN]
        q_proj = TOP_PATH + self.model_info.weights[LlmList.Q_PROJ]
        q_norm = TOP_PATH + self.model_info.weights[LlmList.Q_NORM]
        k_proj = TOP_PATH + self.model_info.weights[LlmList.K_PROJ]
        k_norm = TOP_PATH + self.model_info.weights[LlmList.K_NORM]
        v_proj = TOP_PATH + self.model_info.weights[LlmList.V_PROJ]
        o_proj = TOP_PATH + self.model_info.weights[LlmList.O_PROJ]
        post_attn_ln = TOP_PATH + self.model_info.weights[LlmList.POST_ATTN_LN]
        if self.llm_type in [LlmType.QWEN2_MOE] and (idx not in self.mlp_only_layers):
            shared_gate = TOP_PATH + self.model_info.weights[LlmList.SHARED_GATE]
            shared_expert_gate = TOP_PATH + self.model_info.weights[LlmList.SHARED_EXPERT_GATE]
            shared_expert_up = TOP_PATH + self.model_info.weights[LlmList.SHARED_EXPERT_UP]
            shared_expert_down = TOP_PATH + self.model_info.weights[LlmList.SHARED_EXPERT_DOWN]
            gate = TOP_PATH + self.model_info.weights[LlmList.GATE]
            experts_gate = TOP_PATH + self.model_info.weights[LlmList.EXPERTS_GATE]
            experts_up = TOP_PATH + self.model_info.weights[LlmList.EXPERTS_UP]
            experts_down = TOP_PATH + self.model_info.weights[LlmList.EXPERTS_DOWN]
        else:
            mlp_gate = TOP_PATH + self.model_info.weights[LlmList.MLP_GATE]
            mlp_up = TOP_PATH + self.model_info.weights[LlmList.MLP_UP]
            mlp_down = TOP_PATH + self.model_info.weights[LlmList.MLP_DOWN]
        if self.llm_type in [LlmType.GEMMA3]:
            pre_mlp_ln = TOP_PATH + self.model_info.weights[LlmList.PRE_MLP_LN]
            post_mlp_ln = TOP_PATH + self.model_info.weights[LlmList.POST_MLP_LN]
        norm = self.model_info.weights[LlmList.NORM]
        do_norm = self.num_device < 2 and idx == self.num_layers - 1
        rotary_cos = "rotary_cos"
        rotary_sin = "rotary_sin"

        # save weight
        weight_file = f"block_{idx}_top_weights.npz"
        weight_dict = {
            rotary_cos + ".weight": self.cos,
            rotary_sin + ".weight": self.sin,
        }
        self.save_small_attn_mask_weight(weight_dict)
        self.set_common_weight(input_ln, weight_dict, self.rmsnorm_type)
        self.set_linear_weight(q_proj, weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(k_proj, weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(v_proj, weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(o_proj, weight_dict, do_lora=self.do_lora)
        if self.llm_type in [LlmType.QWEN3, LlmType.GEMMA3]:
            self.set_common_weight(q_norm, weight_dict, self.rmsnorm_type)
            self.set_common_weight(k_norm, weight_dict, self.rmsnorm_type)
        if self.llm_type in [LlmType.GEMMA3]:
            self.set_common_weight(pre_mlp_ln, weight_dict, self.rmsnorm_type)
            self.set_common_weight(post_mlp_ln, weight_dict, self.rmsnorm_type)
        self.set_common_weight(post_attn_ln, weight_dict, self.rmsnorm_type)
        if self.llm_type in [LlmType.QWEN2_MOE] and (idx not in self.mlp_only_layers) and (
                self.num_experts > 0) and ((idx + 1) % self.decoder_sparse_step == 0):
            self._set_moe_expert_weights(weight_dict, shared_gate, shared_expert_gate,
                                         shared_expert_up, shared_expert_down, gate, experts_gate,
                                         experts_up, experts_down)
            # split experts weight if need
            num_split_fused_moe = self.split_fused_moe()
            if num_split_fused_moe > 1:
                for split_id in range(num_split_fused_moe):
                    split_size = math.ceil(self.moe_intermediate_size / num_split_fused_moe)
                    start = split_id * split_size
                    end = (split_id + 1) * split_size if (
                        (split_id + 1) *
                        split_size) <= self.moe_intermediate_size else self.moe_intermediate_size
                    weight_dict[experts_gate + ".split" + str(split_id) +
                                ".weight"] = np.ascontiguousarray(
                                    weight_dict[experts_gate + ".weight"][:, start:end, :])
                    weight_dict[experts_up + ".split" + str(split_id) +
                                ".weight"] = np.ascontiguousarray(
                                    weight_dict[experts_up + ".weight"][:, start:end, :])
                    weight_dict[experts_down + ".split" + str(split_id) +
                                ".weight"] = np.ascontiguousarray(
                                    weight_dict[experts_down + ".weight"][:, start:end, :])
                del weight_dict[experts_gate + ".weight"]
                del weight_dict[experts_up + ".weight"]
                del weight_dict[experts_down + ".weight"]
        else:
            self.set_linear_weight(mlp_gate, weight_dict, do_lora=self.do_lora)
            self.set_linear_weight(mlp_up, weight_dict, do_lora=self.do_lora)
            self.set_linear_weight(mlp_down, weight_dict, do_lora=self.do_lora)
        if do_norm:
            self.set_common_weight(norm, weight_dict, self.rmsnorm_type)
        if self.extern_block_weights:
            weight_dict.update(self.extern_block_weights)
        self.weight_keys.extend(list(weight_dict.keys()))
        np.savez(weight_file, **weight_dict)

        def gen_mlp(mlir_gen, input_shape, in_op):
            ip = mlir_gen.insert_point
            batch = input_shape[0]
            len = input_shape[1]
            new_op = in_op
            if self.llm_type in [LlmType.GEMMA3]:
                new_op = self.rms_norm(mlir_gen, in_op, pre_mlp_ln)
            else:
                new_op = self.rms_norm(mlir_gen, in_op, post_attn_ln)

            if self.llm_type in [LlmType.QWEN2_MOE] and (idx not in self.mlp_only_layers) and (
                    self.num_experts > 0) and ((idx + 1) % self.decoder_sparse_step == 0):
                down_op = self.moe(mlir_gen,
                                   shared_gate,
                                   shared_expert_gate,
                                   shared_expert_up,
                                   shared_expert_down,
                                   gate,
                                   experts_gate,
                                   experts_up,
                                   experts_down,
                                   new_op,
                                   len,
                                   self.hidden_act,
                                   num_split_fused_moe=num_split_fused_moe,
                                   do_lora=self.do_lora)
            else:
                if not self.fused_mlp:
                    gate_op = self.linear(mlir_gen,
                                          mlp_gate,
                                          new_op, [self.hidden_size, self.intermediate_size],
                                          [batch, len, self.intermediate_size],
                                          do_lora=self.do_lora)
                    up_op = self.linear(mlir_gen,
                                        mlp_up,
                                        new_op, [self.hidden_size, self.intermediate_size],
                                        [batch, len, self.intermediate_size],
                                        do_lora=self.do_lora)
                    act_op = self.activate(mlir_gen, gate_op, self.hidden_act, mlp_gate)
                    new_op = top.MulOp(mlir_gen.get_tensor_type(
                        [batch, len, self.intermediate_size]), [act_op, up_op],
                                       loc=self.get_loc(mlp_up + ".mul", mlir_gen),
                                       ip=ip).output
                    down_op = self.linear(mlir_gen,
                                          mlp_down,
                                          new_op, [self.intermediate_size, self.hidden_size],
                                          input_shape,
                                          do_lora=self.do_lora)
                else:
                    # TODO: support multi batch
                    down_op = self.mlp(mlir_gen,
                                       mlp_gate,
                                       mlp_up,
                                       mlp_down,
                                       new_op,
                                       mlir_gen.none_op,
                                       len,
                                       self.hidden_size,
                                       self.intermediate_size,
                                       self.hidden_act,
                                       do_lora=self.do_lora)
            if self.llm_type in [LlmType.GEMMA3]:
                down_op = self.rms_norm(mlir_gen, down_op, post_mlp_ln)
            if self.llm_type == LlmType.MINICPM4:
                down_op = top.MulConstOp(mlir_gen.get_tensor_type(input_shape),
                                         down_op,
                                         const_val=self.scale_depth / np.sqrt(self.num_layers),
                                         loc=self.get_loc(mlp_down + ".scale", mlir_gen),
                                         ip=ip).output
            last_name = "output_states"
            if self.llm_type in [LlmType.QWEN2_MOE] and (idx not in self.mlp_only_layers) and (
                    self.num_experts > 0) and ((idx + 1) % self.decoder_sparse_step == 0):
                new_name = last_name if idx != self.num_layers - 1 else f"{experts_down}.add"
            else:
                new_name = last_name if idx != self.num_layers - 1 else f"{mlp_down}.add"
            new_op = top.AddOp(mlir_gen.get_tensor_type(input_shape), [in_op, down_op],
                               loc=self.get_loc(new_name, mlir_gen),
                               ip=ip).output
            if do_norm:
                new_op = self.rms_norm(mlir_gen, new_op, norm, last_name)

            return new_op

        # create block mlir
        def gen_block_by_length(name: str, input_len: int, with_history: bool = False):
            input_shape = [1, input_len, self.hidden_size]
            id_shape = list(self.position_shape)
            id_shape[-1] = input_len

            q_shape = [1, input_len, self.num_attention_heads, self.head_dim]
            kv_shape = [1, input_len, self.num_key_value_heads, self.head_dim]
            # with history kv, the key/value cache is concatenated in front of the
            # current token, so the effective kv length covers the whole sequence.
            max_kv_len = self.seq_length + input_len if with_history else input_len
            mask_shape = [1, 1, input_len, max_kv_len]
            input_shapes = [input_shape, id_shape
                            ] if self.use_small_mask() else [input_shape, id_shape, mask_shape]
            input_types = ["F32", "INT32"] if self.use_small_mask() else ["F32", "INT32", "F32"]
            if with_history:
                history_shape = [1, self.seq_length, self.num_key_value_heads, self.head_dim]
                input_shapes.append(history_shape)  # k cache
                input_shapes.append(history_shape)  # v cache
                input_types.append("F32")
                input_types.append("F32")
            block_mlir = MLIRImporter(input_shapes, [input_shape, kv_shape, kv_shape],
                                      name,
                                      self.platform,
                                      input_types,
                                      lora_rank=self.lora_rank,
                                      weight_file=f"../{weight_file}")

            T = block_mlir.get_tensor_type
            L = lambda name: self.get_loc(name, block_mlir)

            ip = block_mlir.insert_point

            in0_op = block_mlir.create_input_op(L("input_states"), 0)
            in1_op = block_mlir.create_input_op(L("position_ids"), 1)
            in2_op = block_mlir.create_input_op(L("attention_mask"), 2) \
                if not self.use_small_mask() else None
            if with_history:
                # k/v cache inputs sit right after the (optional) attention_mask input
                index = 3 if not self.use_small_mask() else 2
                in3_op = block_mlir.create_input_op(L("history_k"), index)
                in4_op = block_mlir.create_input_op(L("history_v"), index + 1)
            return_ops = []
            ln_op = self.rms_norm(block_mlir, in0_op, input_ln)

            # q_proj
            q_dim = self.num_attention_heads * self.head_dim
            q_op = self.linear(block_mlir,
                               q_proj,
                               ln_op, [self.hidden_size, q_dim], [1, input_len, q_dim],
                               do_lora=self.do_lora)
            # k_proj
            k_op = self.linear(block_mlir,
                               k_proj,
                               ln_op, [self.hidden_size, self.kv_dim], [1, input_len, self.kv_dim],
                               do_lora=self.do_lora)

            # v_proj
            v_op = self.linear(block_mlir,
                               v_proj,
                               ln_op, [self.hidden_size, self.kv_dim], [1, input_len, self.kv_dim],
                               do_lora=self.do_lora)
            # reshape q,k,v
            q_op = top.ReshapeOp(T(q_shape),
                                 q_op,
                                 shape=[1, -1, self.num_attention_heads, self.head_dim],
                                 loc=L(q_proj + ".reshape"),
                                 ip=ip).output
            k_op = top.ReshapeOp(T(kv_shape),
                                 k_op,
                                 shape=[1, -1, self.num_key_value_heads, self.head_dim],
                                 loc=L(k_proj + ".reshape"),
                                 ip=ip).output
            v_op = top.ReshapeOp(T(kv_shape),
                                 v_op,
                                 shape=[1, -1, self.num_key_value_heads, self.head_dim],
                                 loc=L("v_cache"),
                                 ip=ip).output
            if self.llm_type in [LlmType.QWEN3, LlmType.GEMMA3]:
                q_op = self.rms_norm(block_mlir, q_op, q_norm)
                k_op = self.rms_norm(block_mlir, k_op, k_norm)

            # rotary cos/sin
            q_op, k_op = self.apply_rotary_pos(block_mlir, in1_op, q_op, k_op, rotary_cos,
                                               rotary_sin)
            return_ops.append(k_op)
            return_ops.append(v_op)
            # ====== kv concat ========
            if with_history:
                k_op = top.ConcatOp(T([1, max_kv_len, self.num_key_value_heads, self.head_dim]),
                                    [in3_op, k_op],
                                    axis=1,
                                    only_merge=True,
                                    loc=L(k_proj + ".concat"),
                                    ip=ip).output
                v_op = top.ConcatOp(T([1, max_kv_len, self.num_key_value_heads, self.head_dim]),
                                    [in4_op, v_op],
                                    axis=1,
                                    only_merge=True,
                                    loc=L(v_proj + ".concat"),
                                    ip=ip).output
            # ======= fattention =========
            mask_op, mask_size = self.get_fattention_mask_op(block_mlir, in2_op)
            fa_op = top.FAttentionOp(T([1, input_len, q_dim]),
                                     q_op,
                                     k_op,
                                     v_op,
                                     mask_op,
                                     block_mlir.none_op,
                                     scale=self.head_dim**-0.5,
                                     batch=1,
                                     q_head=self.num_attention_heads,
                                     kv_head=self.num_key_value_heads,
                                     dim=self.head_dim,
                                     mq=input_len,
                                     mk=max_kv_len,
                                     keep_dims=False,
                                     mask_size=mask_size,
                                     loc=L(TOP_PATH + "fattention"),
                                     ip=ip).output
            o_op = self.linear(block_mlir,
                               o_proj,
                               fa_op, [q_dim, self.hidden_size],
                               input_shape,
                               do_lora=self.do_lora)
            if self.llm_type == LlmType.GEMMA3:
                o_op = self.rms_norm(block_mlir, o_op, post_attn_ln)
            if self.llm_type == LlmType.MINICPM4:
                o_op = top.MulConstOp(T(input_shape),
                                      o_op,
                                      const_val=self.scale_depth / np.sqrt(self.num_layers),
                                      loc=L(o_proj + ".scale"),
                                      ip=ip).output
            o_op = top.AddOp(T(input_shape), [in0_op, o_op], loc=L(o_proj + ".add"), ip=ip).output
            # ========== mlp =============
            new_op = gen_mlp(block_mlir, input_shape, o_op)
            block_mlir.create_return_op([new_op] + return_ops)
            self.save_mlir_module(block_mlir, name)

        def gen_block():
            gen_block_by_length(f"block_{idx}", self.max_input_length)
            return

        def gen_block_kv():
            # Generate block with kv cache related operations
            gen_block_by_length(f"block_kv_{idx}", self.max_input_length, with_history=True)
            return

        def gen_block_cache_by_length(kv_length: int, stage_idx: int = 0):
            name = f"block_cache_{idx}"
            input_shape = [self.batch, 1, self.hidden_size]
            id_shape = list(self.position_shape)
            mask_len = kv_length if self.use_insert else kv_length + 1
            if self.use_insert:
                id_shape[0] = self.batch
            id_shape[-1] = 1
            mask_shape = [self.batch, 1, 1, mask_len]
            history_shape = [self.batch, kv_length, self.num_key_value_heads, self.head_dim]

            q_shape = [self.batch, 1, self.num_attention_heads, self.head_dim]
            kv_shape = [self.batch, 1, self.num_key_value_heads, self.head_dim]
            output_shapes = [input_shape] if self.use_insert else [input_shape, kv_shape, kv_shape]
            block_mlir = MLIRImporter(
                [input_shape, id_shape, mask_shape, history_shape, history_shape],
                output_shapes,
                name,
                self.platform, ["F32", "INT32", "F32", "F32", "F32"],
                lora_rank=self.lora_rank,
                weight_file=f"../{weight_file}")

            T = block_mlir.get_tensor_type
            L = lambda name: self.get_loc(name, block_mlir)

            ip = block_mlir.insert_point

            in0_op = block_mlir.create_input_op(L("input_states"), 0)
            in1_op = block_mlir.create_input_op(L("position_ids"), 1)
            in2_op = block_mlir.create_input_op(L("attention_mask"), 2)
            in3_op = block_mlir.create_input_op(L("history_k"), 3)
            in4_op = block_mlir.create_input_op(L("history_v"), 4)
            return_ops = []
            ln_op = self.rms_norm(block_mlir, in0_op, input_ln)

            # q_proj
            q_dim = self.num_attention_heads * self.head_dim
            q_op = self.linear(block_mlir,
                               q_proj,
                               ln_op, [self.hidden_size, q_dim], [self.batch, 1, q_dim],
                               do_lora=self.do_lora)
            # k_proj
            k_op = self.linear(block_mlir,
                               k_proj,
                               ln_op, [self.hidden_size, self.kv_dim], [self.batch, 1, self.kv_dim],
                               do_lora=self.do_lora)
            # v_proj
            v_op = self.linear(block_mlir,
                               v_proj,
                               ln_op, [self.hidden_size, self.kv_dim], [self.batch, 1, self.kv_dim],
                               do_lora=self.do_lora)
            # reshape q,k,v
            q_op = top.ReshapeOp(T(q_shape), q_op, loc=L(q_proj + ".reshape"), ip=ip).output
            k_op = top.ReshapeOp(T(kv_shape), k_op, loc=L(k_proj + ".reshape"), ip=ip).output
            v_op = top.ReshapeOp(T(kv_shape), v_op, loc=L("v_cache"), ip=ip).output
            if self.llm_type in [LlmType.QWEN3, LlmType.GEMMA3]:
                q_op = self.rms_norm(block_mlir, q_op, q_norm)
                k_op = self.rms_norm(block_mlir, k_op, k_norm)
            # rotary cos/sin
            q_op, k_op = self.apply_rotary_pos(block_mlir, in1_op, q_op, k_op, rotary_cos,
                                               rotary_sin)
            if not self.use_insert:
                return_ops.append(k_op)
                return_ops.append(v_op)
            # ====== kv concat ========
            if not self.use_insert:
                k_op = top.ConcatOp(T([1, kv_length + 1, self.num_key_value_heads, self.head_dim]),
                                    [in3_op, k_op],
                                    axis=1,
                                    only_merge=True,
                                    loc=L(k_proj + ".concat"),
                                    ip=ip).output
                v_op = top.ConcatOp(T([1, kv_length + 1, self.num_key_value_heads, self.head_dim]),
                                    [in4_op, v_op],
                                    axis=1,
                                    only_merge=True,
                                    loc=L(v_proj + ".concat"),
                                    ip=ip).output
            else:
                k_op = top.InsertOp(T(
                    [self.batch, kv_length, self.num_key_value_heads, self.head_dim]),
                                    in3_op,
                                    rhs=k_op,
                                    axis=1,
                                    offset=kv_length - 1,
                                    loc=L(k_proj + ".insert"),
                                    ip=ip).output
                v_op = top.InsertOp(T(
                    [self.batch, kv_length, self.num_key_value_heads, self.head_dim]),
                                    in4_op,
                                    rhs=v_op,
                                    axis=1,
                                    offset=kv_length - 1,
                                    loc=L(v_proj + ".insert"),
                                    ip=ip).output
            # ======= fattention =========
            self.create_decode_mask_placeholder(block_mlir)
            fa_op = top.FAttentionOp(T([self.batch, 1, q_dim]),
                                     q_op,
                                     k_op,
                                     v_op,
                                     in2_op,
                                     block_mlir.none_op,
                                     scale=self.head_dim**-0.5,
                                     batch=self.batch,
                                     q_head=self.num_attention_heads,
                                     kv_head=self.num_key_value_heads,
                                     dim=self.head_dim,
                                     mq=1,
                                     mk=mask_len,
                                     keep_dims=False,
                                     loc=L(TOP_PATH + "fattention"),
                                     ip=ip).output
            o_op = self.linear(block_mlir,
                               o_proj,
                               fa_op, [q_dim, self.hidden_size],
                               input_shape,
                               do_lora=self.do_lora)
            if self.llm_type == LlmType.GEMMA3:
                o_op = self.rms_norm(block_mlir, o_op, post_attn_ln)
            if self.llm_type == LlmType.MINICPM4:
                o_op = top.MulConstOp(T(input_shape),
                                      o_op,
                                      const_val=self.scale_depth / np.sqrt(self.num_layers),
                                      loc=L(o_proj + ".scale0"),
                                      ip=ip).output
            o_op = top.AddOp(T(input_shape), [in0_op, o_op], loc=L(o_proj + ".add"), ip=ip).output
            # ========== mlp =============
            new_op = gen_mlp(block_mlir, input_shape, o_op)
            block_mlir.create_return_op([new_op] + return_ops)
            if stage_idx == 0:
                self.save_mlir_module(block_mlir, name)
            else:
                self.save_mlir_module(block_mlir, f"{name}_{stage_idx}")

        def gen_block_cache():
            # largest
            gen_block_cache_by_length(self.seq_length)
            if len(self.decode_chunk_list) > 0:
                for stage_idx, kv_length in enumerate(self.decode_chunk_list):
                    gen_block_cache_by_length(kv_length, stage_idx + 1)

        gen_block()
        gen_block_cache()
        if self.use_history_kv:
            gen_block_kv()

    def gen_vit_mlir(self):
        pass

    # ============= compile all code =============
    def add_task(self, command: list[str], log_file: str):
        command.append(f") > {log_file}\n")
        cmd = "(" + ' '.join(command)
        self.commands.append(cmd)

    def run_command(self, command):
        GREEN_COLOR = "\033[92m"  # ANSI escape code for green text
        RED_COLOR = "\033[91m"
        RESET_COLOR = "\033[0m"
        try:
            print(f"{GREEN_COLOR}Executing command: \n{' '.join(command)}{RESET_COLOR}"
                  )  # Print the command in green
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as e:
            # Print the error message in red
            print(f"{RED_COLOR}Error: Command failed with return code {e.returncode}{RESET_COLOR}")
            print(f"{RED_COLOR}Failed command: {' '.join(command)}{RESET_COLOR}")
            # Exit the program with the same return code as the failed command
            sys.exit(e.returncode)

    def execute_tasks(self):
        task_file = "task.txt"
        with open(task_file, "w") as f:
            f.writelines(self.commands)
        self.commands.clear()
        parallel_cmd = [
            "parallel", f"-j {self.max_workers}", "--halt now,fail=1", "--progress",
            f"--joblog {task_file}.log", f"< {task_file}"
        ]
        self.run_command(['bash', '-c', ' '.join(parallel_cmd)])

    def compile_lm_head(self):
        name = "lm_head"
        if self.register_bmodel(name, with_size=not self.tie_word_embeddings):
            return
        self.submit_deploy_task(name, [
            f'--quantize {self.half_precision_quantize}',
            '--quant_input',
        ])

    def compile_mtp_lm_head(self):
        name = "mtp_lm_head"
        if self.register_bmodel(name):
            return
        self.submit_deploy_task(name, [
            f'--quantize {self.half_precision_quantize}',
            '--quant_input',
        ])

    def compile_lm_head_full(self):
        # full-vocab fallback verify head for the truncated-vocab MTP path:
        # the runtime launches it only when a verify token is out of range.
        # Its weight is the tied-embedding prefix of lm_head's (identical
        # bytes), so model_tool --combine dedups it and the bmodel stores
        # one copy.
        name = "lm_head_full"
        if self.register_bmodel(name, with_size=False):
            return
        self.submit_deploy_task(name, [
            f'--quantize {self.half_precision_quantize}',
            '--quant_input',
        ])

    def compile_mtp(self):
        """Compile the MTP draft-head nets (``mtp_block`` prefill, ``mtp_block_cache``
        decode). Both share ``mtp_top_weights.npz`` and use the same GGUF-aware
        quantize args as the trunk blocks (pseudo layer id ``"mtp"``)."""
        quantize_param = self.quantize
        extra_deploy_args = []
        if isinstance(self.loader, GGUFModelHandle):
            quantize_param, extra_deploy_args = self.loader.compile_block_args(self, "mtp")
        base_args = [f'--quantize {quantize_param}']
        if not isinstance(self.loader, GGUFModelHandle):
            base_args.append(f'--q_group_size {self.q_group_size}')
        common = base_args + extra_deploy_args + ['--quant_input', '--quant_output']
        symmetric = self._get_block_symmetric("mtp")
        name = "mtp_block"
        if not self.register_bmodel(name, with_size=False):
            self.submit_deploy_task(name, common, symmetric=symmetric, dynamic=True)
        name = "mtp_block_cache"
        if not self.register_bmodel(name):
            self.submit_deploy_task(name, common, symmetric=symmetric, addr_mode='io_alone')

    def compile_block_verify(self, layer_id):
        """Compile ``block_verify_{layer_id}`` (K-token speculative verification
        net). Shares the block weight file; weights are counted once via
        ``block_cache``. No ``--same_addr``: the state inputs must stay intact so
        the runtime can pick one of the per-step state outputs to commit."""
        name = f"block_verify_{layer_id}"
        if not os.path.exists(os.path.join(name, f"{name}.mlir")):
            return
        if self.register_bmodel(name, with_size=False):
            return
        quantize_param = self.quantize
        extra_deploy_args = []
        if isinstance(self.loader, GGUFModelHandle):
            quantize_param, extra_deploy_args = self.loader.compile_block_args(self,
                                                                               layer_id,
                                                                               is_cache=True)
        base_args = [f'--quantize {quantize_param}']
        if not isinstance(self.loader, GGUFModelHandle):
            base_args.append(f'--q_group_size {self.q_group_size}')
        self.submit_deploy_task(
            name,
            base_args + extra_deploy_args + ['--quant_input', '--quant_output'],
            symmetric=self._get_block_symmetric(layer_id),
            addr_mode='io_alone',
        )

    def compile_greedy_head(self):
        name = "greedy_head"
        if self.register_bmodel(name):
            return
        self.submit_deploy_task(name, multi_device=False, addr_mode='io_alone')

    def compile_sample_head(self):
        name = "sample_head"
        if self.register_bmodel(name):
            return
        self.submit_deploy_task(name, ['--dynamic'], multi_device=False, addr_mode='io_alone')

    def _get_block_symmetric(self, layer_id):
        if isinstance(self.loader, GGUFModelHandle):
            info = self.loader._block_quant_info.get(layer_id)
            if info and info.quant_bits != 16:
                return info.symmetric
        return self.symmetric

    def _deploy_block_phase(self, name: str, layer_id):
        """Submit a block / block_kv deploy task with GGUF-aware per-layer
        quantize args (full-float fallback, per-layer quant bits)."""
        quantize_param = self.quantize
        extra_deploy_args = []
        if isinstance(self.loader, GGUFModelHandle):
            quantize_param, extra_deploy_args = self.loader.compile_block_args(self, layer_id)
        base_args = [
            f'--quantize {quantize_param}',
        ]
        if not isinstance(self.loader, GGUFModelHandle):
            base_args.append(f'--q_group_size {self.q_group_size}')
        self.submit_deploy_task(
            name,
            base_args + extra_deploy_args + [
                '--quant_input',
                '--quant_output',
            ],
            symmetric=self._get_block_symmetric(layer_id),
            dynamic=True,
        )

    def compile_block(self, layer_id):
        # prompt phase (prefill over the full input)
        name = f"block_{layer_id}"
        if self.register_bmodel(name, with_size=False):
            return
        self._deploy_block_phase(name, layer_id)

    def compile_block_kv(self, layer_id):
        # kv phase (prefill concatenating history K/V); only generated when
        # use_history_kv is on
        name = f"block_kv_{layer_id}"
        # Some converters override gen_block_mlir without emitting a block_kv
        # phase (history-KV is unsupported for those models). Skip silently
        # when the mlir was never generated, instead of failing later in
        # model_deploy.py on a missing input. The check must happen before
        # register_bmodel, otherwise we would register a bmodel that the final
        # combine step cannot find.
        if not os.path.exists(os.path.join(name, f"{name}.mlir")):
            return
        if self.register_bmodel(name, with_size=False):
            return
        self._deploy_block_phase(name, layer_id)

    def compile_block_cache(self, layer_id):
        quantize_param = self.quantize
        extra_deploy_args = []
        if isinstance(self.loader, GGUFModelHandle):
            quantize_param, extra_deploy_args = self.loader.compile_block_args(self,
                                                                               layer_id,
                                                                               is_cache=True)
        base_args = [
            f'--quantize {quantize_param}',
        ]
        if not isinstance(self.loader, GGUFModelHandle):
            base_args.append(f'--q_group_size {self.q_group_size}')

        if len(self.decode_chunk_list) > 0:
            base_args.append('--save_io_alone_config io_alone_config.json')

        # compile block cache
        name = f"block_cache_{layer_id}"
        if not self.register_bmodel(name):
            self.submit_deploy_task(
                name,
                base_args + extra_deploy_args + [
                    '--quant_input',
                    '--quant_output',
                ],
                symmetric=self._get_block_symmetric(layer_id),
                addr_mode='io_alone',
            )

    def compile_block_cache_chunk(self, layer_id):
        quantize_param = self.quantize
        extra_deploy_args = []
        if isinstance(self.loader, GGUFModelHandle):
            quantize_param, extra_deploy_args = self.loader.compile_block_args(self,
                                                                               layer_id,
                                                                               is_cache=True)
        # search final mlir in block_cache_{layer_id} folder
        block_cache_dir = os.path.join(self.bmodel_dir, f"block_cache_{layer_id}")
        io_alone_config = os.path.join(block_cache_dir, "io_alone_config.json")
        if not os.path.exists(io_alone_config):
            raise RuntimeError(f"io_alone_config.json not found in {block_cache_dir}")
        base_args = [f'--quantize {quantize_param}', f'--use_io_alone_config {io_alone_config}']
        if not isinstance(self.loader, GGUFModelHandle):
            base_args.append(f'--q_group_size {self.q_group_size}')
        # compile block cache chunk
        if len(self.decode_chunk_list) > 0:
            for stage_idx, _ in enumerate(self.decode_chunk_list):
                name = f"block_cache_{layer_id}_{stage_idx+1}"
                if not self.register_bmodel(name, with_size=False):
                    self.submit_deploy_task(
                        name,
                        base_args + extra_deploy_args + [
                            '--quant_input',
                            '--quant_output',
                        ],
                        symmetric=self._get_block_symmetric(layer_id),
                        addr_mode='io_alone',
                    )

    def _detect_vit_symmetric(self):
        """Determine whether ViT weights use symmetric quantization.

        Priority:
          1. vit_quant_info (set by gen_vit_mlir for GGUF Qwen3VL-style quantized ViT)
          2. GGUFModelHandle._block_quant_info for ViT (if available, GGUF path)
          3. vit_gguf_float flag – ViT stored as float (no quant → symmetric moot)
          4. Quantized-tensor scan in self.model.quantized_tensors (GGUF path)
          5. self.symmetric (command-line flag, default False)
        """
        vit_info = getattr(self, 'vit_quant_info', None)
        if vit_info:
            return vit_info.symmetric

        if hasattr(self.loader, 'quantized_tensors') and self.loader.quantized_tensors:
            all_sym = True
            for key, info in self.loader.quantized_tensors.items():
                if key.startswith("model.visual.") or key.startswith("vision_model."):
                    qt = info.get('quant_type')
                    if qt is not None and hasattr(self.loader, '_is_quant_type_symmetric') \
                            and not self.loader._is_quant_type_symmetric(qt):
                        all_sym = False
                        break
            return all_sym

        if getattr(self, 'vit_gguf_float', False):
            return False

        return self.symmetric

    def _ensure_vit_int8_cali_table(self, name, extra_args):
        """Make sure a calibration table is available for full W8A8 int8 ViT.

        INT8 lowering needs every activation tensor to carry a CalibratedType,
        which only ``--import-calibration-table`` attaches. Without one,
        ``tpuc-opt`` aborts at ``getScaleAndZeroPoint`` ("can't get scale and
        zeropoint"). For roofline *estimation* the exact scales are irrelevant —
        timing only depends on shapes/dtypes/FLOPs — so a *synthetic* uniform
        table (threshold 1.0 for every tensor) is enough: it lets the lowering
        complete and emit a real i8 ``*_tpu.mlir`` with correct 1-byte tensors.

        If the caller passed ``--vit_calibration_table``, use it verbatim.
        Otherwise derive ``{name}/synthetic.cali`` from the loc names of the
        already-generated ``{name}/{name}.mlir`` and warn that it is for
        estimation only.
        """
        if self.vit_calibration_table:
            extra_args.append(f'--calibration_table {self.vit_calibration_table}')
            return
        mlir_path = os.path.join(name, f"{name}.mlir")
        if not os.path.exists(mlir_path):
            # No top MLIR to derive tensor names from; skip and let the
            # lowering fail loudly with the real error.
            return
        with open(mlir_path, "r", encoding="utf-8") as f:
            content = f.read()
        names, seen = [], set()
        for n in re.findall(r'loc\("([^"]+)"\)', content):
            if n not in seen:
                seen.add(n)
                names.append(n)
        if not names:
            return
        cali_path = os.path.join(name, "synthetic.cali")
        with open(cali_path, "w", encoding="utf-8") as o:
            o.write("# genetated time: synthetic (int8 estimation only; scales are placeholders)\n")
            o.write("# histogram number: 0\n# sample number: 0\n# tune number: 0\n###\n")
            o.write("# op_name    threshold    min    max\n")
            for n in names:
                o.write(f"{n} 1.0 -1.0 1.0\n")
        logger.warning(
            "vit int8: no calibration table given; wrote synthetic table '%s' "
            "(%d tensors, uniform threshold 1.0). Scales are placeholders — use "
            "for roofline estimation only, NOT for real deployment.", cali_path, len(names))
        # model_deploy runs under ``pushd {name}``, so a bare filename resolves
        # next to {name}.mlir where we just wrote it.
        extra_args.append('--calibration_table synthetic.cali')

    def compile_vit(self):
        if not self.do_vit:
            return
        name = "vit"
        if self.register_bmodel(name):
            return
        vit_q = self.vit_quantize or self.half_precision_quantize
        if self.half_precision_quantize == 'bf16' and self.vit_f16_out_bf16 and vit_q in ('f16',
                                                                                          'bf16'):
            extra_args = ['--quantize f16', '--quant_output_bf16']
        else:
            extra_args = [f'--quantize {vit_q}', '--quant_output']
        vit_info = getattr(self, 'vit_quant_info', None)
        if vit_q == 'int8':
            # full W8A8 int8 ViT: needs a calibration table; per-group size is N/A
            self._ensure_vit_int8_cali_table(name, extra_args)
        elif vit_info and vit_info.quant_bits != 16:
            extra_args.append(f'--q_group_size {vit_info.q_group_size}')
        elif isinstance(self.loader,
                        GGUFModelHandle) and not getattr(self, 'vit_gguf_float', False):
            extra_args.append(f'--q_group_size {self.q_group_size}')
        elif self.quant_mode is not None:
            extra_args.append(f'--q_group_size {self.q_group_size}')
        self.submit_deploy_task(
            name,
            extra_args,
            dynamic=True,
            symmetric=self._detect_vit_symmetric(),
        )

    def compile_common(self, name, with_size=False, io_alone=False):
        if self.register_bmodel(name, with_size=with_size):
            return
        self.submit_deploy_task(
            name,
            [
                f'--quantize {self.half_precision_quantize}',
                '--quant_input',
                '--quant_output',
            ],
            addr_mode='io_alone' if io_alone else 'basic',
        )

    def combine(self):
        bmodel_list = []
        total_bytes = 0
        for bmodel in self.all_bmodels:
            bmodel_list += [bmodel]
            total_bytes += os.path.getsize(bmodel) * self.num_device
        for bmodel in self.all_bmodels_without_bytes:
            bmodel_list += [bmodel]

        # PP distribute: split into num_device groups and combine separately
        if self.distribute_strategy == 'pp' and self.num_device_pp > 1:
            self._pp_combine(bmodel_list)
            return

        combine_args = ['model_tool', '--combine', ' '.join(bmodel_list), '-o', self.out_bmodel]
        self.run_command(['bash', '-c', ' '.join(combine_args)])
        # Get the size of the combined bmodel
        bmodel_size = os.path.getsize(self.out_bmodel)
        logger.info("Combined bmodel size: %.2f GB", bmodel_size / (1024.0**3))
        if bmodel_size > total_bytes * 1.2:
            raise RuntimeError("Combined bmodel size is too large, please check the model.")

        get_info_args = ['model_tool', '--info', self.out_bmodel, '> ../model.log']
        self.run_command(['bash', '-c', ' '.join(get_info_args)])

    def _pp_combine(self, bmodel_list):
        # PP distribute: group bmodels by num_device_pp (embedding+vit /
        # blocks / lmhead), write {out_base}_combine.json next to the output
        # bmodel, then combine each group and tar the results. The config can
        # be edited and re-applied with `llm_combine.py --config <config>`.
        from tools.llm_combine import combine_by_num_device, default_config_path
        generated_bmodels = combine_by_num_device(bmodel_list, self.num_device_pp, self.out_bmodel)
        logger.info("PP combine done: %d bmodels, config: %s", len(generated_bmodels),
                    default_config_path(self.out_bmodel))

    def compile_all(self):
        ## ============= main compile ================
        if self.do_vit:
            self.all_compiles.append(self.compile_vit)

        if not self.embedding_disk:
            self.all_compiles.append(lambda: self.compile_common("embedding", with_size=True))
            self.all_compiles.append(
                lambda: self.compile_common("embedding_cache", with_size=False))

        if self.do_lora:
            self.all_compiles.append(
                lambda: self.compile_common("lm_head_lora", with_size=True, io_alone=True))
            self.all_compiles.append(
                lambda: self.compile_common("embedding_lora", with_size=True, io_alone=True))
            self.all_compiles.append(
                lambda: self.compile_common("embedding_cache_lora", with_size=False, io_alone=True))

        self.all_compiles.append(self.compile_lm_head)
        if self.do_mtp:
            self.all_compiles.append(self.compile_mtp_lm_head)
            self.all_compiles.append(self.compile_mtp)

        if not self.lmhead_with_topk:
            self.all_compiles.append(self.compile_greedy_head)
            self.all_compiles.append(self.compile_sample_head)

        if not self.only_mlir:
            for i in range(self.num_layers):
                self.all_compiles.append(lambda i=i: self.compile_block(i))
                self.all_compiles.append(lambda i=i: self.compile_block_cache(i))
                if self.use_history_kv:
                    self.all_compiles.append(lambda i=i: self.compile_block_kv(i))
                if self.do_mtp:
                    self.all_compiles.append(lambda i=i: self.compile_block_verify(i))
        else:
            self.all_compiles.append(lambda i=0: self.compile_block(i))
            self.all_compiles.append(lambda i=0: self.compile_block_cache(i))
            if self.do_mtp:
                self.all_compiles.append(lambda i=0: self.compile_block_verify(i))
            if self.llm_type in (LlmType.QWEN3_5, LlmType.QWEN3_5_MOE):
                self.all_compiles.append(lambda i=3: self.compile_block(i))
                self.all_compiles.append(lambda i=3: self.compile_block_cache(i))
                if self.do_mtp:
                    self.all_compiles.append(lambda i=3: self.compile_block_verify(i))
        for func in self.all_compiles:
            func()

        self.execute_tasks()

        # ============ Secondary compile ==============
        # Skipped under only_mlir: only block_0/block_3 are generated, so
        # iterating all layers for chunked cache compile would miss inputs.
        secondary_compiles = []
        if not self.only_mlir and len(self.decode_chunk_list) > 0:
            for i in range(self.num_layers):
                secondary_compiles.append(lambda i=i: self.compile_block_cache_chunk(i))
        for func in secondary_compiles:
            func()
        self.execute_tasks()

        if self.tp_blocks:
            self._tp_merge_all()
            self.execute_tasks()

        # Combine all bmodel files
        if not self.only_mlir:
            self.combine()

        # Remove any .npz files
        if not self.debug:
            # validation/test artifacts produced by model_deploy --gen_test_input:
            # keep them for offline inspection (bmodel output, tpu-mlir output,
            # mlir reference, input npz). Weight npz still get cleaned as usual.
            _keep_suffixes = ()
            if self.gen_test_input:
                _keep_suffixes = (
                    '_model_outputs.npz',
                    '_tpu_outputs.npz',
                    '_top_outputs.npz',
                    '_in_f32.npz',
                    '_gen_in.npz',
                )
            for dirpath, _, filenames in os.walk('.'):
                if dirpath.startswith("./config"):
                    continue
                for filename in filenames:
                    if filename.endswith('.npz'):
                        if _keep_suffixes and filename.endswith(_keep_suffixes):
                            continue
                        file_path = os.path.join(dirpath, filename)
                        os.remove(file_path)

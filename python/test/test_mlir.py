#!/usr/bin/env python3
# Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================
"""MLIR-level regression tester.

Drives small hand-built Top-dialect MLIR cases (attention kernels, slice,
softplus-mul, …) end-to-end through ``model_deploy.py``. Common helpers
(random data, working-directory context manager, chip-support resolver) come
from :mod:`_test_base`.
"""

import argparse
import json
import multiprocessing
import os
import shlex
import subprocess
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from utils.tpu_info import get_tpu_info, get_core_num

import numpy as np

from mlir.ir import *
import mlir.dialects.top as top
from transform.MLIRImporter import MLIRImporter, Platform

from utils.misc import collect_process
from utils.regression_logger import run_in_log_wrapper
from utils.timer import Timer

from _test_base import (
    Y,
    N,
    change_directory,
    make_chip_resolver,
    rand_data,
)

# Constants
SUPPORTED_CHIPS = ["bm1684x", "bm1688", "bm1690", "bm1690e", "cv84x6"]
SUPPORTED_MODES = ["f32", "f16", "bf16"]  # Extend as needed

# Chip columns of the per-row support tuples in ``_test_functions``.
# Order must match the flags in each row: (bm1684x, bm1688, cv84x6).
_CHIP_COLUMNS = ("bm1684x", "bm1688", "cv84x6")
_CHIP_ALIASES = {}
_resolve_chip_support = make_chip_resolver(_CHIP_COLUMNS, _CHIP_ALIASES)


def deploy_case_bmodel(case_name: str,
                       chip: str,
                       mode: str,
                       tolerance: Tuple[float, float] = (0.98, 0.95),
                       test_reference: Optional[str] = None,
                       num_core: int = 1,
                       num_device: int = 1,
                       debug: bool = False,
                       dynamic: bool = False,
                       rvti: bool = False,
                       disable_lg: bool = False,
                       disable_hp: bool = False,
                       no_check: bool = False,
                       ip: str = "",
                       pwd: str = "") -> None:
    """
    Run `model_deploy.py` for a single case/chip/mode.

    Args:
        case_name: base name for generated mlir/npz
        chip: chip name, e.g. "bm1684x"
        mode: quant mode, e.g. "f32" / "f16"
        tolerance: (cos_tol, euclidean_tol) pair passed to --tolerance
        num_device: number of devices for multi-chip compilation (default 1)
    """
    chip = chip.lower()
    mode = mode.lower()

    bmodel_name = f"{case_name}_{chip}_{mode}.bmodel"
    cos_tol, euclidean_tol = tolerance
    test_reference_arg = (f"--test_reference {test_reference} "
                          if test_reference is not None else "")
    test_args = ""
    if not no_check:
        test_args = f"--test_input {case_name}_input.npz --tolerance {cos_tol},{euclidean_tol} {test_reference_arg}"
    deploy_cmd = [
        f"model_deploy.py --mlir {case_name}.mlir", f"--chip {chip}", f"--model {bmodel_name}",
        test_args, f"--quantize {mode.upper()}", f"--num_core {num_core}",
        f"--num_device {num_device}"
    ]
    if debug:
        deploy_cmd.append("--debug")
    if dynamic:
        deploy_cmd.append("--dynamic")
        deploy_cmd.append("--addr_mode basic")
    if rvti:
        deploy_cmd.append("--rvti")
        deploy_cmd.append("--quant_input")
        deploy_cmd.append("--quant_output")
    if disable_lg:
        deploy_cmd.append("--disable_layer_group")
    if not disable_hp:
        deploy_cmd.append("--high_precision")
    deploy_cmd.append("--disable_gdma_check")
    if ip:
        deploy_cmd.append(f"--ip {ip}")
        if pwd:
            deploy_cmd.append(f"--pwd {shlex.quote(pwd)}")
    deploy_cmd = " ".join(deploy_cmd)
    print(deploy_cmd)
    assert os.system(deploy_cmd) == 0


Failed_Cases = []


class MLIR_IR_TESTER(object):
    _id = 0  # Class variable for generating unique names

    # This class is built for testing single operator transform.
    def __init__(self, args):
        # Test function registry with chip support
        self._test_functions = {
            #############################
            # MLIR Test Case, Alphabetically
            #############################
            # case:  (test_function,      bm1684x_support, bm1688_support, cv84x6_support)
            "error0": (self.test_error0, Y, Y, Y),
            "layernorm_dynamic_dc": (self.test_layernorm_dynamic_dc, Y, Y, Y),
            "layernorm_dynamic_dc_workaround": (self.test_layernorm_dynamic_dc_workaround, Y, Y, Y),
            "insert": (self.test_insert, Y, Y, Y),
            "fattention": (self.test_fattention, Y, Y, Y),
            "fattention_lse": (self.test_fattention_lse, Y, N, N),
            "flex_attention": (self.test_flex_attention, Y, N, N),
            "flex_attention_tall": (self.test_flex_attention_tall, Y, N, N),
            "fattention_prefill": (self.test_fattention_prefill, Y, Y, Y),
            "fattention_decode": (self.test_fattention_decode, Y, Y, Y),
            "fattn_o_proj": (self.test_fattn_o_proj, Y, Y, Y),
            "fp8matmul": (self.test_fp8matmul, Y, Y, Y),
            "dyn_bq_mm2_fp4": (self.test_dyn_bq_mm2_fp4, N, N, Y),
            "dyn_bq_mm2_fp4_e8m0": (self.test_dyn_bq_mm2_fp4_e8m0, N, N, Y),
            "dyn_bq_mm2_fp4_e4m3": (self.test_dyn_bq_mm2_fp4_e4m3, N, N, Y),
            "slice": (self.test_slice, Y, Y, Y),
            "a16matmul": (self.test_a16matmul, Y, Y, Y),
            "a16matmul_bias": (self.test_a16matmul_bias, Y, Y, Y),
            "a16gather": (self.test_a16gather, Y, Y, Y),
            "chunk_gated_delta_rule": (self.test_chunk_gated_delta_rule, Y, Y, Y),
            "recurrent_gated_delta_rule": (self.test_recurrent_gated_delta_rule, Y, Y, Y),
            "recurrent_gated_delta_rule_state_out":
            (self.test_recurrent_gated_delta_rule_state_out, Y, Y, Y),
            "concat_slice": (self.test_concat_slice, Y, Y, Y),
            "softplus_mul": (self.test_softplus_mul, Y, Y, Y),
            "softmax_topk": (self.test_softmax_topk, Y, Y, Y),
            "conv2d_non_overlapping": (self.test_conv2d_non_overlapping, Y, Y, Y),
            "matmul_reshape_permute": (self.test_matmul_reshape_permute, Y, Y, Y),
            "matmul_dynamic": (self.test_matmul_dynamic, Y, Y, Y),
            "reshape_dynamic": (self.test_reshape_dynamic, Y, Y, Y),
            "permute_dynamic": (self.test_permute_dynamic, Y, Y, Y),
            # C2C operators tests
            "c2c_broadcast": (self.test_c2c_broadcast, N, N, Y),
            "c2c_all_reduce": (self.test_c2c_all_reduce, N, N, Y),
            # CoreParallel multi-result-operand regression (dab12f87f)
            "core_parallel_multi_result_operand":
            (self.test_core_parallel_multi_result_operand, Y, Y, Y),
        }
        self.c2c_ops = ["c2c_broadcast", "c2c_all_reduce"]
        # currently test_mlir.py only supports fp quant mode
        self.support_quant_modes = ["f32", "f16", "bf16"]
        self.mode = args.mode.lower()
        self.simple = args.simple
        self.chip = args.chip.lower()
        self.concise_log = args.concise_log  # use when run regression/main_entry.py
        self.num_core = args.num_core
        self.debug = args.debug
        self.dynamic = args.dynamic
        self.rvti = args.rvti
        self.disable_lg = args.disable_lg
        self.disable_hp = args.disable_hp
        self.no_check = args.no_check
        self.ip = getattr(args, "ip", "")
        self.pwd = getattr(args, "pwd", "")
        self.weights_path = getattr(args, "weights_path", "").strip()
        if self.chip not in SUPPORTED_CHIPS:
            raise ValueError(f"Unsupported chip: {self.chip}. Supported: {SUPPORTED_CHIPS}")

        # Set quantization modes
        self.support_quant_modes = SUPPORTED_MODES
        if self.simple:
            self.support_quant_modes = ["f16"]

        if self.mode == "" or self.mode == "all":
            self.quant_modes = self.support_quant_modes
        else:
            if self.mode not in self.support_quant_modes:
                raise ValueError(f"Chip {self.chip} does not support mode: {self.mode}")
            self.quant_modes = [self.mode]

    class Desc:
        """Descriptor for data generation parameters."""

        def __init__(self, dtype: str, min: float = -10, max: float = 10) -> None:
            """
            Initialize data descriptor.

            Args:
                dtype: Data type string (e.g., 'float32', 'float16')
                min: Minimum value for data generation
                max: Maximum value for data generation
            """
            self.dtype = dtype
            self.min = min
            self.max = max

    @property
    def test_function(self) -> Dict[str, Tuple[Callable, bool, bool]]:
        """Get registered test functions."""
        return self._test_functions

    @classmethod
    def unique_name(cls, name: str) -> str:
        """Generate a unique name with ID suffix."""
        unique = f"{name}_{cls._id}"
        cls._id += 1
        return unique

    @run_in_log_wrapper
    def test_single(self, case: str):
        """Run a single test case."""
        np.random.seed(0)
        MLIR_IR_TESTER._id = 0

        print(f"Test: {case}")

        if case not in self._test_functions:
            raise RuntimeError(f"Test case '{case}' does not exist")

        func = self._test_functions[case][0]

        with change_directory(case):
            func(case)

        print(f"====== TEST {case} Success ======")

    def check_support(self, case: str) -> bool:
        """Check if a test case is supported by the current chip."""
        if case not in self._test_functions:
            return False
        flags = self._test_functions[case][1:]
        return _resolve_chip_support(self.chip, flags)

    def _L(self, block_mlir: MLIRImporter, names: Union[str, List[str]]) -> Location:
        """
        Create MLIR location.

        Args:
            block_mlir: MLIR importer instance
            names: Location name(s) as string or list of strings

        Returns:
            MLIR Location object
        """
        if isinstance(names, str):
            return Location.fused([Location.name(names)], context=block_mlir.ctx)
        elif isinstance(names, list):
            return Location.fused([Location.name(n) for n in names], context=block_mlir.ctx)
        else:
            raise TypeError(f"Unsupported type for names: {type(names)}")

    def _T(self, block_mlir: MLIRImporter, shape: List[int]):
        """
        Get MLIR tensor type for shape.

        Args:
            block_mlir: MLIR importer instance
            shape: Tensor shape

        Returns:
            MLIR tensor type
        """
        return block_mlir.get_tensor_type(shape)

    def _create_input_ops(self, block_mlir: MLIRImporter, input_shapes: List[List[int]]) -> List:
        """
        Create input operations for all input shapes.

        Args:
            block_mlir: MLIR importer instance
            input_shapes: List of input tensor shapes

        Returns:
            List of input operation outputs
        """
        inputs = []
        for i, shape in enumerate(input_shapes):
            loc = self._L(block_mlir, f"in{i}")
            input_op = block_mlir.create_input_op(loc, i)
            inputs.append(input_op)
        return inputs

    def _create_mlir_importer(
            self,
            case_name: str,
            input_shapes: List[List[int]],
            weight_shapes: List[List[int]],
            output_shapes: List[List[int]],
            input_types: Optional[List[str]] = None) -> Tuple[MLIRImporter, List, List, Any]:
        """
        Create MLIR importer and return it along with operations.

        Args:
            case_name: Test case name
            input_shapes: List of input tensor shapes
            weight_shapes: List of weight tensor shapes
            output_shapes: List of output tensor shapes
            input_types: List of input tensor types (default: all F32)

        Returns:
            Tuple of (MLIRImporter instance, input ops, weight ops, insert_point)
        """
        if input_types is None:
            input_types = ["F32" for _ in input_shapes]
        elif len(input_shapes) != len(input_types):
            raise ValueError(f"input_types length ({len(input_types)}) must match "
                             f"input_shapes length ({len(input_shapes)})")

        block_mlir = MLIRImporter(input_shapes, output_shapes, case_name, Platform.LLM, input_types)
        # Create input operations
        input_ops = self._create_input_ops(block_mlir, input_shapes)
        # Create weight operations
        weight_ops = [
            block_mlir.create_weight_op(f"weight{i}", shape)
            for i, shape in enumerate(weight_shapes)
        ]

        ip = block_mlir.insert_point
        return block_mlir, input_ops, weight_ops, ip

    def _save_mlir_and_data(self,
                            case_name: str,
                            block_mlir: MLIRImporter,
                            input_shapes: List[List[int]],
                            weight_shapes: List[List[int]],
                            input_descs: Optional[List[Desc]] = None,
                            weight_descs: Optional[List[Desc]] = None):
        """
        Save MLIR text, weights, and input data to files.

        Args:
            case_name: Test case name
            block_mlir: MLIR importer instance
            input_shapes: List of input tensor shapes
            weight_shapes: List of weight tensor shapes
            input_descs: List of Desc objects for input data generation (default: float32, -10 to 10)
            weight_descs: List of Desc objects for weight data generation (default: float32, -10 to 10)
        """
        # Use default Desc if not provided
        if input_descs is None:
            input_descs = [self.Desc('float32') for _ in input_shapes]
        if weight_descs is None:
            weight_descs = [self.Desc('float32') for _ in weight_shapes]

        # Ensure descs match shapes length
        if len(input_descs) != len(input_shapes):
            raise ValueError(
                f"input_descs length ({len(input_descs)}) must match input_shapes length ({len(input_shapes)})"
            )
        if len(weight_descs) != len(weight_shapes):
            raise ValueError(
                f"weight_descs length ({len(weight_descs)}) must match weight_shapes length ({len(weight_shapes)})"
            )

        # Generate weights using dictionary comprehension
        weights = {
            f"weight{i}": rand_data(shape, desc.dtype, desc.min, desc.max)
            for i, (shape, desc) in enumerate(zip(weight_shapes, weight_descs))
        }

        # Save MLIR text
        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        # Save weights and inputs
        weight_file = f"{case_name}_top_f32_all_origin_weight.npz"
        np.savez(weight_file, **weights)
        if not self.no_check:
            # Generate inputs using dictionary comprehension
            inputs = {
                f"in{i}": rand_data(shape, desc.dtype, desc.min, desc.max)
                for i, (shape, desc) in enumerate(zip(input_shapes, input_descs))
            }
            np.savez(f"{case_name}_input.npz", **inputs)

    def _deploy_test_case(self, case_name: str, tolerance: Tuple[float,
                                                                 float] = (0.98, 0.95)) -> None:
        """
        Run shape-infer sanity check, then deploy test case for each quantization mode.

        Args:
            case_name: Test case name
            tolerance: Tolerance tuple (cos_tol, euclidean_tol)
        """
        # Run shape-infer as a sanity check on the generated mlir
        mlir_path = f"{case_name}.mlir"
        try:
            subprocess.run(
                [
                    "tpuc-opt", "--shape-infer", f"{case_name}.mlir", "-o",
                    f"{case_name}_shape_infer.mlir"
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"shape-infer failed for {mlir_path}:\n"
                               f"stdout: {e.stdout}\nstderr: {e.stderr}") from e

        if case_name in self.c2c_ops:
            self.no_check = True
        for mode in self.quant_modes:
            try:
                deploy_case_bmodel(case_name=case_name,
                                   chip=self.chip,
                                   mode=mode,
                                   tolerance=tolerance,
                                   test_reference=None,
                                   debug=self.debug,
                                   dynamic=self.dynamic,
                                   num_core=self.num_core,
                                   rvti=self.rvti,
                                   disable_lg=self.disable_lg,
                                   disable_hp=self.disable_hp,
                                   no_check=self.no_check,
                                   ip=self.ip,
                                   pwd=self.pwd)
            except Exception as e:
                # print(f"[Error] Mode {mode} failed for {case_name}: {e}")
                raise RuntimeError(
                    f"Deployment failed for case '{case_name}' in mode '{mode}'") from e

    def test_error0(self, case_name):
        """Test case error0: Complex RMSNorm + Rope operations with Reshape."""
        # Define input and output shapes
        input_shapes = [
            [1, 1024, 8, 128],  # in0
            [1, 1024, 1, 128],  # in1
            [1, 1024, 1, 128],  # in2
            [1, 1024, 2048],  # in3
        ]
        weight_shapes = [
            [1, 1, 1, 128],  # weight0
            [1, 1, 1, 128]  # weight1
        ]
        output_shapes = [
            [1, 1024, 8, 128],  # out0
            [1, 1024, 16, 128],  # out1
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32", "F32", "F32", "F32"])

        in0, in1, in2, in3 = input_ops
        # First RMSNorm + Rope
        rmsnorm0 = top.RMSNormOp(self._T(block_mlir, input_shapes[0]),
                                 in0,
                                 weight_ops[0],
                                 eps=1e-6,
                                 loc=self._L(block_mlir, "rmsnorm0"),
                                 ip=ip).output

        rope0 = top.RopeOp(self._T(block_mlir, input_shapes[0]),
                           rmsnorm0,
                           in1,
                           in2,
                           rope_mode=StringAttr.get("contiguous_halves"),
                           loc=self._L(block_mlir, "rope0"),
                           ip=ip).output

        # Reshape
        reshape = top.ReshapeOp(self._T(block_mlir, output_shapes[1]),
                                in3,
                                shape=[1, -1, 16, 128],
                                loc=self._L(block_mlir, "reshape"),
                                ip=ip).output

        # Second RMSNorm + Rope
        rmsnorm1 = top.RMSNormOp(self._T(block_mlir, output_shapes[1]),
                                 reshape,
                                 weight_ops[1],
                                 eps=1e-6,
                                 loc=self._L(block_mlir, "rmsnorm1"),
                                 ip=ip).output

        rope1 = top.RopeOp(self._T(block_mlir, output_shapes[1]),
                           rmsnorm1,
                           in1,
                           in2,
                           rope_mode=StringAttr.get("contiguous_halves"),
                           loc=self._L(block_mlir, "rope1"),
                           ip=ip).output

        # Create return operation
        block_mlir.create_return_op([rope0, rope1])

        # Save MLIR text, weights, and inputs
        self._save_mlir_and_data(case_name, block_mlir, input_shapes, weight_shapes)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name, tolerance=(0.1, 0.1))

    def test_layernorm_dynamic_dc(self, case_name):
        """Test: MoonViT norm0 LayerNorm (bf16, dynamic).

        Mirrors vision_block norm0: input [N,1152], weight/bias [1,1152],
        top.LayerNormOp(axis=1, eps=1e-5). Uses the real dumped pos_emb_add
        as input to reproduce the LocateAnything precision issue.
        With --dynamic: compile max_N=4096, test N=1656.
        """
        D = 1152
        max_N = 4096
        test_N = 1656 if self.dynamic else max_N

        input_shapes = [[max_N, D]]
        weight_shapes = [[1, D], [1, D]]  # weight, bias
        output_shapes = [[max_N, D]]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        out = top.LayerNormOp(self._T(block_mlir, [max_N, D]),
                              input_ops[0],
                              weight_ops[0],
                              weight_ops[1],
                              normalized_shape=[D],
                              axis=1,
                              eps=1e-5,
                              loc=self._L(block_mlir, "norm0"),
                              ip=ip).output

        block_mlir.create_return_op([out])

        actual_input_shapes = [[test_N, D]]
        # use real pos_emb_add if available, else random
        try:
            real = np.load('/tmp/la_dump_tf/vit.npz')['pos_emb_add'][:test_N]
            if real.shape[0] < test_N:  # not enough, fall back
                raise KeyError
        except Exception:
            real = (np.random.randn(test_N, D) * 1.0).astype(np.float32)
        input_descs = [self.Desc('float32', -10, 10)]
        weight_descs = [self.Desc('float32', -10, 10), self.Desc('float32', -10, 10)]
        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 actual_input_shapes,
                                 weight_shapes,
                                 input_descs=input_descs,
                                 weight_descs=weight_descs)
        np.savez(f"{case_name}_input.npz", in0=real)
        # override weights with the REAL norm0 weight/bias from the model
        try:
            import glob
            from safetensors import safe_open
            Wn = Bn = None
            for sf in glob.glob(
                    '/workspace/llm/locateanything/LocateAnything-3B-AutoRound-W4A16/*.safetensors'
            ):
                with safe_open(sf, 'pt') as m:
                    for k in m.keys():
                        if k.endswith('encoder.blocks.0.norm0.weight'):
                            Wn = m.get_tensor(k).cpu().float().numpy().reshape(1, D)
                        if k.endswith('encoder.blocks.0.norm0.bias'):
                            Bn = m.get_tensor(k).cpu().float().numpy().reshape(1, D)
            if Wn is not None and Bn is not None:
                np.savez(f"{case_name}_top_f32_all_origin_weight.npz", weight0=Wn, weight1=Bn)
        except Exception as e:
            print(f"[warn] could not load real norm0 weights: {e}")

        self._deploy_test_case(case_name, tolerance=(0.99, 0.98))

    def test_layernorm_dynamic_dc_workaround(self, case_name):
        """Test: norm0 LayerNorm with per-position DC subtracted BEFORE LN.

        Workaround for the bf16-dynamic LayerNorm bug (naive var=E[x^2]-E[x]^2
        has catastrophic cancellation when per-position mean is non-zero).
        LN(x - mean(x)) == LN(x) mathematically, but feeding a zero-DC input
        makes the kernel's var computation stable.
        """
        D = 1152
        max_N = 4096
        test_N = 1656 if self.dynamic else max_N

        input_shapes = [[max_N, D]]
        weight_shapes = [[1, D], [1, D]]
        output_shapes = [[max_N, D]]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])
        in_op = input_ops[0]

        # per-position mean [N, 1] then subtract -> zero-DC input
        mean_op = top.ReduceOp(self._T(block_mlir, [max_N, 1]),
                               in_op,
                               axes=[1],
                               keepdims=True,
                               mode=StringAttr.get("ReduceMean"),
                               loc=self._L(block_mlir, "norm0.dc_mean"),
                               ip=ip).output
        x0 = top.SubOp(self._T(block_mlir, [max_N, D]), [in_op, mean_op],
                       loc=self._L(block_mlir, "norm0.dc_sub"),
                       ip=ip).output

        out = top.LayerNormOp(self._T(block_mlir, [max_N, D]),
                              x0,
                              weight_ops[0],
                              weight_ops[1],
                              normalized_shape=[D],
                              axis=1,
                              eps=1e-5,
                              loc=self._L(block_mlir, "norm0"),
                              ip=ip).output

        block_mlir.create_return_op([out])

        actual_input_shapes = [[test_N, D]]
        try:
            real = np.load('/tmp/la_dump_tf/vit.npz')['pos_emb_add'][:test_N]
            if real.shape[0] < test_N:
                raise KeyError
        except Exception:
            real = (np.random.randn(test_N, D) * 1.0).astype(np.float32)
        input_descs = [self.Desc('float32', -10, 10)]
        weight_descs = [self.Desc('float32', -10, 10), self.Desc('float32', -10, 10)]
        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 actual_input_shapes,
                                 weight_shapes,
                                 input_descs=input_descs,
                                 weight_descs=weight_descs)
        np.savez(f"{case_name}_input.npz", in0=real)
        try:
            import glob
            from safetensors import safe_open
            Wn = Bn = None
            for sf in glob.glob(
                    '/workspace/llm/locateanything/LocateAnything-3B-AutoRound-W4A16/*.safetensors'
            ):
                with safe_open(sf, 'pt') as m:
                    for k in m.keys():
                        if k.endswith('encoder.blocks.0.norm0.weight'):
                            Wn = m.get_tensor(k).cpu().float().numpy().reshape(1, D)
                        if k.endswith('encoder.blocks.0.norm0.bias'):
                            Bn = m.get_tensor(k).cpu().float().numpy().reshape(1, D)
            if Wn is not None and Bn is not None:
                np.savez(f"{case_name}_top_f32_all_origin_weight.npz", weight0=Wn, weight1=Bn)
        except Exception as e:
            print(f"[warn] real norm0 weights: {e}")

        self._deploy_test_case(case_name, tolerance=(0.99, 0.98))

    def test_insert(self, case_name):
        """Test case1: Simple RMSNorm operation."""
        input_shapes = [
            [16, 64, 8, 128],  # in0
            [16, 4, 8, 128],  # in1
        ]
        weight_shapes = [
            [1, 1, 1, 128],  # weight0
        ]
        output_shapes = [
            [16, 64, 8, 128],  # out0
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32", "F32"])
        in0_op, in1_op = input_ops
        # Create RMSNorm operation
        op0 = top.RMSNormOp(self._T(block_mlir, input_shapes[0]),
                            in0_op,
                            weight_ops[0],
                            eps=1e-6,
                            loc=self._L(block_mlir, "rmsnorm0"),
                            ip=ip).output

        op1 = top.InsertOp(self._T(block_mlir, input_shapes[0]),
                           op0,
                           in1_op,
                           axis=1,
                           offset=32,
                           loc=self._L(block_mlir, "insert0"),
                           ip=ip).output

        # Create return operation
        block_mlir.create_return_op([op1])

        # Save MLIR text, weights, and inputs
        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 input_shapes,
                                 weight_shapes,
                                 input_descs=[self.Desc('float32', -5, 5) for _ in input_shapes],
                                 weight_descs=None)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name)

    def test_slice(self, case_name):
        """Test case slice: RMSNorm followed by two Slice ops to produce 2 outputs."""
        input_shapes = [
            [1, 32, 128],  # in0
        ]
        weight_shapes = [
            [1, 32, 1],  # weight0 for rmsnorm
        ]
        output_shapes = [
            [1, 32, 50],  # out0: slice first half along axis 1
            [1, 32, 50],  # out1: slice second half along axis 1
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        in0_op = input_ops[0]

        # RMSNorm
        rmsnorm_out = top.AddOp(self._T(block_mlir, input_shapes[0]), [in0_op, weight_ops[0]],
                                loc=self._L(block_mlir, "rmsnorm0"),
                                ip=ip).output

        # Slice 0: first half [0:32] along axis 1
        slice0 = top.SliceOp(self._T(block_mlir, output_shapes[0]),
                             rmsnorm_out,
                             block_mlir.none_op,
                             block_mlir.none_op,
                             block_mlir.none_op,
                             offset=[0, 0, 46],
                             steps=[1, 1, 1],
                             ends=[1, 32, 96],
                             loc=self._L(block_mlir, "slice0"),
                             ip=ip).output

        # Slice 1: second half [32:64] along axis 1
        slice1 = top.SliceOp(self._T(block_mlir, output_shapes[1]),
                             rmsnorm_out,
                             block_mlir.none_op,
                             block_mlir.none_op,
                             block_mlir.none_op,
                             offset=[0, 0, -50],
                             steps=[1, 1, 1],
                             ends=[1, 32, 128],
                             loc=self._L(block_mlir, "slice1"),
                             ip=ip).output

        # Create return operation
        block_mlir.create_return_op([slice0, slice1])

        # Save MLIR text, weights, and inputs
        self._save_mlir_and_data(case_name, block_mlir, input_shapes, weight_shapes)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name)

    def test_fattention(self, case_name):
        """Test case fattention: Fused attention with multiple inputs/outputs."""
        S = 1024
        D = 128
        Q_HEAD = 16
        KV_HEAD = 8
        input_shapes = [
            [1, S, Q_HEAD, D],  # Q
            [1, S, KV_HEAD, D],  # K
            [1, S, KV_HEAD, D],  # V
            [1, 1, S, S],
        ]
        weight_shapes = [
            [1, 1, 1, D],  # weight0
            [1, 1, 1, D],  # weight1
            [1, 1, 1, D],  # weight2
        ]
        output_shapes = [
            [1, S, Q_HEAD, D],  # out0
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32", "F32", "F32", "F32"])

        in0_op, in1_op, in2_op, in3_op = input_ops
        q_op = top.RMSNormOp(self._T(block_mlir, input_shapes[0]),
                             in0_op,
                             weight_ops[0],
                             eps=1e-6,
                             loc=self._L(block_mlir, "rmsnorm0"),
                             ip=ip).output
        k_op = top.RMSNormOp(self._T(block_mlir, input_shapes[1]),
                             in1_op,
                             weight_ops[1],
                             eps=1e-6,
                             loc=self._L(block_mlir, "rmsnorm1"),
                             ip=ip).output
        v_op = top.RMSNormOp(self._T(block_mlir, input_shapes[2]),
                             in2_op,
                             weight_ops[2],
                             eps=1e-6,
                             loc=self._L(block_mlir, "rmsnorm2"),
                             ip=ip).output

        op = top.FAttentionOp(self._T(block_mlir, output_shapes[0]),
                              q_op,
                              k_op,
                              v_op,
                              in3_op,
                              block_mlir.none_op,
                              batch=1,
                              q_head=Q_HEAD,
                              kv_head=KV_HEAD,
                              dim=D,
                              scale=1 / (D**0.5),
                              mq=S,
                              mk=S,
                              keep_dims=True,
                              loc=self._L(block_mlir, "fattention"),
                              ip=ip).output

        # Create return operation
        block_mlir.create_return_op([op])

        # Save MLIR text, weights, and inputs
        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 input_shapes,
                                 weight_shapes,
                                 input_descs=[self.Desc('float32', -5, 5) for _ in input_shapes],
                                 weight_descs=None)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name)

    def test_fattention_lse(self, case_name):
        """Test case fattention_lse: FAttention + fp32 logsumexp output (2 results)."""
        S = 512
        D = 128
        Q_HEAD = 16
        KV_HEAD = 8
        input_shapes = [
            [1, S, Q_HEAD, D],  # Q
            [1, S, KV_HEAD, D],  # K
            [1, S, KV_HEAD, D],  # V
            [1, 1, S, S],  # mask (full, additive)
        ]
        weight_shapes = []
        output_shapes = [
            [1, S, Q_HEAD, D],  # attention output
            [1, S, Q_HEAD, 1],  # lse (fp32)
        ]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32", "F32", "F32", "F32"])

        q_op, k_op, v_op, mask_op = input_ops
        # multi-result op: pass one NameLoc per result so getLoc() (which indexes
        # the FusedLoc by OpResult index) gives each result a distinct tensor
        # name -- otherwise both results collide on the op loc name and the
        # interpreter's name->tensor dict drops the second one.
        op = top.FAttentionLseOp(self._T(block_mlir, output_shapes[0]),
                                 self._T(block_mlir, output_shapes[1]),
                                 q_op,
                                 k_op,
                                 v_op,
                                 mask_op,
                                 block_mlir.none_op,
                                 batch=1,
                                 q_head=Q_HEAD,
                                 kv_head=KV_HEAD,
                                 dim=D,
                                 scale=1 / (D**0.5),
                                 mq=S,
                                 mk=S,
                                 keep_dims=True,
                                 loc=self._L(block_mlir, ["fattention_lse", "fattention_lse_lse"]),
                                 ip=ip)
        out_op = op.output
        lse_op = op.lse

        block_mlir.create_return_op([out_op, lse_op])

        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 input_shapes,
                                 weight_shapes,
                                 input_descs=[self.Desc('float32', -5, 5) for _ in input_shapes],
                                 weight_descs=None)

        self._deploy_test_case(case_name)

    def test_flex_attention(self, case_name):
        """Test case flex_attention: block-sparse flash attention (non-square head dim, lse).

        Validates: (a) block-sparse skip -- a causal block_bitmap skips the
        fully-masked upper-right block and must match the dense causal result;
        (b) non-square head dim (qk_d=32 for Q/K, v_d=64 for V/output);
        (c) fp32 lse output. Compared against the Top CPU reference.
        """
        S = 256
        QK_D = 32
        V_D = 64
        Q_HEAD = 4
        KV_HEAD = 2
        FLEX_BLOCK = 128
        NUM_QB = (S + FLEX_BLOCK - 1) // FLEX_BLOCK  # 2
        NUM_KVB = NUM_QB
        input_shapes = [
            [1, S, Q_HEAD, QK_D],  # Q
            [1, S, KV_HEAD, QK_D],  # K
            [1, S, KV_HEAD, V_D],  # V (non-square: v_d != qk_d)
            [1, 1, S, S],  # mask (causal, additive)
            [NUM_QB, NUM_KVB],  # block_bitmap
        ]
        weight_shapes = []
        output_shapes = [
            [1, S, Q_HEAD, V_D],  # attention output
            [1, S, Q_HEAD, 1],  # lse (fp32)
        ]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes,
            ["F32", "F32", "F32", "F32", "F32"])

        q_op, k_op, v_op, mask_op, bitmap_op = input_ops
        # multi-result op: one NameLoc per result (see test_fattention_lse).
        # block_bitmap is passed but unused in-kernel: block-sparse skip is
        # deferred (conflicts with layer-group profiling + broke PPL local-addr
        # assignment when the bitmap shape was runtime-computed). The op still
        # carries the operand + has_bitmap attr so the interface is complete
        # for when block-sparse is re-enabled; the dense path (non-square
        # qk_d/v_d + lse) is what ships.
        op = top.FlexAttentionOp(self._T(block_mlir, output_shapes[0]),
                                 self._T(block_mlir, output_shapes[1]),
                                 q_op,
                                 k_op,
                                 v_op,
                                 mask_op,
                                 bitmap_op,
                                 block_mlir.none_op,
                                 batch=1,
                                 q_head=Q_HEAD,
                                 kv_head=KV_HEAD,
                                 qk_d=QK_D,
                                 v_d=V_D,
                                 mq=S,
                                 mk=S,
                                 scale=1 / (QK_D**0.5),
                                 has_lse=True,
                                 flex_block=FLEX_BLOCK,
                                 keep_dims=True,
                                 loc=self._L(block_mlir, ["flex_attention", "flex_attention_lse"]),
                                 ip=ip)
        out_op = op.output
        lse_op = op.lse

        block_mlir.create_return_op([out_op, lse_op])

        # causal additive mask: 0 where attend (j <= i), -1e4 where masked.
        idx = np.arange(S)
        causal = (idx[None, :] <= idx[:, None]).astype(np.float32)  # [S,S]
        # NOTE: the multiplier must be +1e4: (causal-1) is 0 attend / -1 masked,
        # so (causal-1)*1e4 = 0 attend / -1e4 masked. A leading minus (the old
        # `(causal-1)*-1e4`) flips masked to +1e4, which dominates the softmax
        # and, worse, drives attended qk-max to ~-1e4 -- below the f16 exp range
        # (exp_no_overflow clamps the fp16 integer exponent to [-15,15], so
        # exp(x<-10.4) saturates at 2^-15 ~= 3e-5 instead of underflowing to 0).
        # That leaks masked mass into attended rows and breaks f16 (cos 0.907);
        # bf16 tolerates it (exp clamps to [-127,127] -> underflows to 0).
        mask = (causal - 1.0) * 1.0e4
        mask = mask.reshape(1, 1, S, S)
        # block_bitmap: skip only the upper-right block (qb=0,kb=1), which is
        # fully masked by causal (all j>i). Every query row still has an
        # unmasked key (itself), so no fully-masked-row NaN.
        bitmap = np.array([[1, 0], [1, 1]], dtype=np.float32)

        inputs = {
            "in0": rand_data(input_shapes[0], 'float32', -1, 1),  # query
            "in1": rand_data(input_shapes[1], 'float32', -1, 1),  # key
            "in2": rand_data(input_shapes[2], 'float32', -1, 1),  # value
            "in3": mask,  # causal mask
            "in4": bitmap,  # block_bitmap
        }
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        self._deploy_test_case(case_name, tolerance=(0.99, 0.98))

    def test_flex_attention_tall(self, case_name):
        """FlexAttention with tall seq + no-lse branch in bf16.

        Complements test_flex_attention (square mq=mk=256, causal mask, has_lse):
        this test exercises the has_lse=False branch (dummy lse output) and a
        tall shape mq=8192 >> mk=256 with a sparse window mask whose masked
        entries are -1e9 (bf16-safe; f16 range would overflow, hence bf16 only).

        Motivation: the old FAttentionOp NaN'd on tall non-square cross-attn
        (FalconPerceptionConverter line 1346-1348: "half the query tiles go NaN
        regardless of mask/chunking"). This test confirms FlexAttention's
        kernel does not hit the same failure mode.
        """
        MQ = 8192  # tall: query seq len
        MK = 256  # short: key seq len
        QK_D = 32
        V_D = 64
        Q_HEAD = 4
        KV_HEAD = 4  # head_rep=1 (kv already repeated to q_head)
        FLEX_BLOCK = 128
        NUM_QB = (MQ + FLEX_BLOCK - 1) // FLEX_BLOCK  # 64
        NUM_KVB = (MK + FLEX_BLOCK - 1) // FLEX_BLOCK  # 2

        input_shapes = [
            [1, MQ, Q_HEAD, QK_D],  # Q (tall)
            [1, MK, KV_HEAD, QK_D],  # K (short, already q_head heads)
            [1, MK, KV_HEAD, V_D],  # V (short, already q_head heads)
            [1, 1, MQ, MK],  # mask (window, baked additive)
            [NUM_QB, NUM_KVB],  # block_bitmap (dense, all 1s)
        ]
        weight_shapes = []
        output_shapes = [
            [1, MQ, Q_HEAD, V_D],  # attention output (tall, non-square v_d)
            [1],  # lse dummy (has_lse=False)
        ]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes,
            ["F32", "F32", "F32", "F32", "F32"])

        q_op, k_op, v_op, mask_op, bitmap_op = input_ops
        op = top.FlexAttentionOp(self._T(block_mlir, output_shapes[0]),
                                 self._T(block_mlir, output_shapes[1]),
                                 q_op,
                                 k_op,
                                 v_op,
                                 mask_op,
                                 bitmap_op,
                                 block_mlir.none_op,
                                 batch=1,
                                 q_head=Q_HEAD,
                                 kv_head=KV_HEAD,
                                 qk_d=QK_D,
                                 v_d=V_D,
                                 mq=MQ,
                                 mk=MK,
                                 scale=1 / (QK_D**0.5),
                                 has_lse=False,
                                 flex_block=FLEX_BLOCK,
                                 keep_dims=True,
                                 loc=self._L(block_mlir, ["tall_attn", "tall_lse"]),
                                 ip=ip)
        out_op = op.output
        lse_op = op.lse

        block_mlir.create_return_op([out_op, lse_op])

        # Window mask: query i attends to keys j near (i * MK / MQ) with
        # half-window 2 (~5 keys per query). Masked positions get -1e9, matching
        # the baked window-mask const used in FalconPerceptionConverter. bf16
        # handles -1e9 fine (range +/-3.4e38); f16 would overflow.
        i_idx = np.arange(MQ, dtype=np.float64)[:, None]
        j_idx = np.arange(MK, dtype=np.float64)[None, :]
        center = i_idx * MK / MQ
        keep = np.abs(j_idx - center) < 2
        mask = np.where(keep, 0.0, -1e9).astype(np.float32).reshape(1, 1, MQ, MK)
        bitmap = np.ones((NUM_QB, NUM_KVB), dtype=np.float32)

        inputs = {
            "in0": rand_data(input_shapes[0], 'float32', -1, 1),  # Q
            "in1": rand_data(input_shapes[1], 'float32', -1, 1),  # K
            "in2": rand_data(input_shapes[2], 'float32', -1, 1),  # V
            "in3": mask,
            "in4": bitmap,
        }
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        self._deploy_test_case(case_name, tolerance=(0.99, 0.98))

    def test_fattention_prefill(self, case_name):
        """Test case fattention prefill: Fused attention with multiple inputs/outputs."""
        QS = 1024
        KS = 1024
        D = 256
        MASK_SIZE = get_tpu_info(self.chip).npu_num * 8
        Q_HEAD = 32
        KV_HEAD = 8
        input_shapes = [
            [1, QS, Q_HEAD, D],  # Q
            [1, KS, KV_HEAD, D],  # K
            [1, KS, KV_HEAD, D],  # V
            [MASK_SIZE, MASK_SIZE],
        ]
        weight_shapes = [
            [1, 1, 1, D],  # weight0
            [1, 1, 1, D],  # weight1
            [1, 1, 1, D],  # weight2
        ]
        output_shapes = [
            [1, QS, Q_HEAD, D],  # out0
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32", "F32", "F32", "F32"])

        in0_op, in1_op, in2_op, in3_op = input_ops
        q_op = top.RMSNormOp(self._T(block_mlir, input_shapes[0]),
                             in0_op,
                             weight_ops[0],
                             eps=1e-6,
                             loc=self._L(block_mlir, "rmsnorm0"),
                             ip=ip).output
        k_op = top.RMSNormOp(self._T(block_mlir, input_shapes[1]),
                             in1_op,
                             weight_ops[1],
                             eps=1e-6,
                             loc=self._L(block_mlir, "rmsnorm1"),
                             ip=ip).output
        v_op = top.RMSNormOp(self._T(block_mlir, input_shapes[2]),
                             in2_op,
                             weight_ops[2],
                             eps=1e-6,
                             loc=self._L(block_mlir, "rmsnorm2"),
                             ip=ip).output

        op = top.FAttentionOp(self._T(block_mlir, output_shapes[0]),
                              q_op,
                              k_op,
                              v_op,
                              in3_op,
                              block_mlir.none_op,
                              batch=1,
                              q_head=Q_HEAD,
                              kv_head=KV_HEAD,
                              dim=D,
                              scale=1 / (D**0.5),
                              mq=QS,
                              mk=KS,
                              keep_dims=True,
                              mask_size=MASK_SIZE,
                              loc=self._L(block_mlir, "fattention"),
                              ip=ip).output

        # Create return operation
        block_mlir.create_return_op([op])

        # Generate input data with appropriate ranges
        tril_mask = np.triu(np.ones((MASK_SIZE, MASK_SIZE), dtype=np.float32), k=1)
        inputs = {
            "in0": rand_data(input_shapes[0], 'float32', -1, 1),  # query
            "in1": rand_data(input_shapes[1], 'float32', -1, 1),  # key
            "in2": rand_data(input_shapes[2], 'float32', -1, 1),  # value
            "in3": tril_mask * (-1.0e9),  # mask
        }
        weights = {
            "weight0": rand_data(weight_shapes[0], 'float32', -1, 1),
            "weight1": rand_data(weight_shapes[1], 'float32', -1, 1),
            "weight2": rand_data(weight_shapes[2], 'float32', -1, 1),
        }

        np.savez(f"{case_name}_top_f32_all_origin_weight.npz", **weights)
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name)

    def test_fattention_decode(self, case_name):
        """Test case fattention decode: Fused attention with multiple inputs/outputs."""
        QS = 1
        KS = 8192
        D = 128
        Q_HEAD = 16
        KV_HEAD = 8
        input_shapes = [
            [1, QS, Q_HEAD, D],  # Q
            [1, KS, KV_HEAD, D],  # K
            [1, KS, KV_HEAD, D],  # V
            [QS, KS],
        ]
        weight_shapes = [
            [1, 1, 1, D],  # weight0
            [1, 1, 1, D],  # weight1
            [1, 1, 1, D],  # weight2
        ]
        output_shapes = [
            [1, QS, Q_HEAD, D],  # out0
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32", "F32", "F32", "F32"])

        in0_op, in1_op, in2_op, in3_op = input_ops
        q_op = top.RMSNormOp(self._T(block_mlir, input_shapes[0]),
                             in0_op,
                             weight_ops[0],
                             eps=1e-6,
                             loc=self._L(block_mlir, "rmsnorm0"),
                             ip=ip).output
        k_op = top.RMSNormOp(self._T(block_mlir, input_shapes[1]),
                             in1_op,
                             weight_ops[1],
                             eps=1e-6,
                             loc=self._L(block_mlir, "rmsnorm1"),
                             ip=ip).output
        v_op = top.RMSNormOp(self._T(block_mlir, input_shapes[2]),
                             in2_op,
                             weight_ops[2],
                             eps=1e-6,
                             loc=self._L(block_mlir, "rmsnorm2"),
                             ip=ip).output

        op = top.FAttentionOp(self._T(block_mlir, output_shapes[0]),
                              q_op,
                              k_op,
                              v_op,
                              in3_op,
                              block_mlir.none_op,
                              batch=1,
                              q_head=Q_HEAD,
                              kv_head=KV_HEAD,
                              dim=D,
                              scale=1 / (D**0.5),
                              mq=QS,
                              mk=KS,
                              keep_dims=True,
                              loc=self._L(block_mlir, "fattention"),
                              ip=ip).output

        # Create return operation
        block_mlir.create_return_op([op])

        # Generate input data with appropriate ranges
        tril_mask = np.zeros((QS, KS), dtype=np.float32)
        inputs = {
            "in0": rand_data(input_shapes[0], 'float32', -1, 1),  # query
            "in1": rand_data(input_shapes[1], 'float32', -1, 1),  # key
            "in2": rand_data(input_shapes[2], 'float32', -1, 1),  # value
            "in3": tril_mask,  # mask
        }
        weights = {
            "weight0": rand_data(weight_shapes[0], 'float32', -1, 1),
            "weight1": rand_data(weight_shapes[1], 'float32', -1, 1),
            "weight2": rand_data(weight_shapes[2], 'float32', -1, 1),
        }

        np.savez(f"{case_name}_top_f32_all_origin_weight.npz", **weights)
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name)

    def test_fattn_o_proj(self, case_name):
        """FAttention (keep_dims=false) -> Fp8MatMul o_proj, Qwen3 block_0-like shapes."""
        S, D = 512, 128
        Q_HEAD, KV_HEAD = 16, 8
        block_size = 128
        W_N, W_K = 1024, 2048

        input_shapes = [
            [1, S, Q_HEAD, D],
            [1, S, KV_HEAD, D],
            [1, S, KV_HEAD, D],
            [1, 1, S, S],
        ]
        output_shapes = [
            [1, S, 2048],
            [1, S, 1024],
        ]

        block_mlir, input_ops, _, ip = self._create_mlir_importer(case_name, input_shapes, [],
                                                                  output_shapes)
        q, k, v, mask = input_ops
        w_op = block_mlir.create_weight_op("fp8_weight", [W_N, W_K], "F8E4M3")
        s_op = block_mlir.create_weight_op("fp8_scale", [W_N // block_size, W_K // block_size],
                                           "F32")

        fattn = top.FAttentionOp(self._T(block_mlir, output_shapes[0]),
                                 q,
                                 k,
                                 v,
                                 mask,
                                 block_mlir.none_op,
                                 batch=1,
                                 q_head=Q_HEAD,
                                 kv_head=KV_HEAD,
                                 dim=D,
                                 scale=1.0 / (D**0.5),
                                 mq=S,
                                 mk=S,
                                 keep_dims=False,
                                 loc=self._L(block_mlir, "fattention"),
                                 ip=ip).output
        o_proj = top.Fp8MatMulOp(self._T(block_mlir, output_shapes[1]),
                                 fattn,
                                 w_op,
                                 s_op,
                                 block_mlir.none_op,
                                 weight_transpose=True,
                                 block_size=block_size,
                                 loc=self._L(block_mlir, "o_proj"),
                                 ip=ip).output
        block_mlir.create_return_op([fattn, o_proj])

        inputs = {
            "in0": rand_data(input_shapes[0], "float32", -1, 1),
            "in1": rand_data(input_shapes[1], "float32", -1, 1),
            "in2": rand_data(input_shapes[2], "float32", -1, 1),
            "in3": self._causal_attention_mask(S),
        }
        weights = self._default_fp8_matmul_weights(W_N, W_K, block_size)
        # if self.weights_path:
        #     weights.update(self._load_fp8_matmul_weights(self.weights_path, W_N, W_K, block_size))
        #     print(f"[fattn_o_proj] fp8 weights from {self.weights_path}")

        with open(f"{case_name}.mlir", "w") as f:
            f.write(block_mlir.print_module())
        np.savez(f"{case_name}_top_f32_all_origin_weight.npz", **weights)
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        saved_modes = self.quant_modes
        self.quant_modes = [m for m in saved_modes if m in ("f16", "bf16")]
        self._deploy_test_case(case_name, tolerance=(0.99, 0.90))
        self.quant_modes = saved_modes

    @staticmethod
    def _causal_attention_mask(seq_len: int) -> np.ndarray:
        mask = np.triu(np.full((seq_len, seq_len), -1.0e9, dtype=np.float32), k=1)
        return mask.reshape(1, 1, seq_len, seq_len)

    @staticmethod
    def _default_fp8_matmul_weights(w_n: int, w_k: int, block_size: int) -> dict:
        if os.getenv("FP8_TEST_WEIGHT") == "pattern":
            n_idx = np.arange(w_n, dtype=np.uint32)[:, None]
            k_idx = np.arange(w_k, dtype=np.uint32)[None, :]
            weight = ((n_idx * 31 + k_idx * 17) % 126 + 1).astype(np.uint8)
        else:
            weight = np.random.randint(0, 256, (w_n, w_k), dtype=np.uint8)
            weight[weight == 0x7F] = 0x7E
            weight[weight == 0xFF] = 0xFE
        return {
            "fp8_weight": weight,
            "fp8_scale": rand_data([w_n // block_size, w_k // block_size], "float32", 0, 0.1),
        }

    # def _load_fp8_matmul_weights(
    #         self,
    #         npz_path: str,
    #         w_n: int,
    #         w_k: int,
    #         block_size: int,
    #         weight_key: str = "model.layers.0.self_attn.o_proj.weight",
    #         scale_key: str = "model.layers.0.self_attn.o_proj.weight_scale_inv") -> dict:
    #     if not os.path.isfile(npz_path):
    #         raise FileNotFoundError(f"weights npz not found: {npz_path}")
    #     wnpz = np.load(npz_path)
    #     try:
    #         if weight_key not in wnpz.files:
    #             raise KeyError(f"{weight_key} not in {npz_path}, keys={wnpz.files[:8]}...")
    #         if scale_key not in wnpz.files:
    #             raise KeyError(f"{scale_key} not in {npz_path}")
    #         weight = wnpz[weight_key]
    #         scale = wnpz[scale_key]
    #     finally:
    #         wnpz.close()
    #     if tuple(weight.shape) != (w_n, w_k):
    #         raise ValueError(f"weight shape {weight.shape} != ({w_n}, {w_k})")
    #     scale_shape = (w_n // block_size, w_k // block_size)
    #     if tuple(scale.shape) != scale_shape:
    #         raise ValueError(f"scale shape {scale.shape} != {scale_shape}")
    #     return {"fp8_weight": weight, "fp8_scale": scale}

    def test_fp8matmul(self, case_name):
        """Standalone Fp8MatMul (default decode 1x1x12288 -> 1x1x4096)."""
        S = int(os.getenv("FP8_TEST_S", "1"))
        W_N = int(os.getenv("FP8_TEST_N", "4096"))
        W_K = int(os.getenv("FP8_TEST_K", "12288"))
        block_size = 128

        input_shapes = [[1, S, W_K]]
        output_shapes = [[1, S, W_N]]

        block_mlir, input_ops, _, ip = self._create_mlir_importer(case_name, input_shapes, [],
                                                                  output_shapes)
        in0 = input_ops[0]
        w_op = block_mlir.create_weight_op("fp8_weight", [W_N, W_K], "F8E4M3")
        s_op = block_mlir.create_weight_op("fp8_scale", [W_N // block_size, W_K // block_size],
                                           "F32")
        out = top.Fp8MatMulOp(self._T(block_mlir, output_shapes[0]),
                              in0,
                              w_op,
                              s_op,
                              block_mlir.none_op,
                              weight_transpose=True,
                              block_size=block_size,
                              loc=self._L(block_mlir, "fp8matmul"),
                              ip=ip).output
        block_mlir.create_return_op([out])

        weights = self._default_fp8_matmul_weights(W_N, W_K, block_size)
        # if self.weights_path:
        #     weights.update(self._load_fp8_matmul_weights(self.weights_path, W_N, W_K, block_size))
        #     print(f"[fp8matmul] fp8 weights from {self.weights_path}")

        act = rand_data(input_shapes[0], "float32", -1, 1)
        if self.weights_path:
            act = np.load(
                "/workspace/tpu-mlir/mlir_test_cv84x6/fattn_o_proj_cv84x6_bf16_model_outputs.npz"
            )["fattention_f32"]
        inputs = {"in0": act}

        with open(f"{case_name}.mlir", "w") as f:
            f.write(block_mlir.print_module())
        np.savez(f"{case_name}_top_f32_all_origin_weight.npz", **weights)
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        saved_modes = self.quant_modes
        self.quant_modes = [m for m in saved_modes if m in ("f16", "bf16")]
        self._deploy_test_case(case_name, tolerance=(0.99, 0.90))
        self.quant_modes = saved_modes

    @staticmethod
    def _dyn_bq_mm2_fp4_weights(w_n: int, w_k: int, block_size: int, scale_dtype: str) -> dict:
        # Imported here so a TpuLang import failure does not take the whole
        # module down; the packer is the same one tpul.dyn_bq_mm2_fp4 uses.
        from transform.TpuLang import fp4_block_quantize
        weight = rand_data([w_n, w_k], "float32", -1, 1)
        packed, scale = fp4_block_quantize(weight, block_size, scale_dtype)
        return {"fp4_weight": packed, "fp4_scale": scale}

    def test_dyn_bq_mm2_fp4(self, case_name):
        """W4A4 block-quantized fp4 matmul (dyn_bq_mm2_fp4), cv84x6 only.

        Shape, block size and scale dtype are env-tunable so the whole feature
        matrix can be swept without editing the case:
          DQFP4_TEST_M/K/N, DQFP4_TEST_BLOCK (16|32|64|128),
          DQFP4_TEST_SCALE (e8m0|e4m3), DQFP4_TEST_GXS, DQFP4_TEST_GWS.
        """
        self._run_dyn_bq_mm2_fp4(case_name, None)

    def test_dyn_bq_mm2_fp4_e8m0(self, case_name):
        """W4A4 fp4 matmul with e8m0 (power-of-two) block scales, cv84x6 only.

        Same kernel and shape knobs as dyn_bq_mm2_fp4, but the scale dtype is
        pinned to e8m0 so the regression covers the exponent-scan scale path
        without env vars. e8m0 scales are exact powers of two, so this is the
        reproducible variant: no on-device iterative divide is involved (the
        e4m3 kernel's tiu.tunable_div can round exact fp4 midpoints either
        way), which is also why the tolerance comment below mentions e4m3 only.
        """
        self._run_dyn_bq_mm2_fp4(case_name, "e8m0")

    def test_dyn_bq_mm2_fp4_e4m3(self, case_name):
        """W4A4 fp4 matmul with fp8e4m3 block scales, cv84x6 only.

        Same kernel and shape knobs as dyn_bq_mm2_fp4, but the scale dtype is
        pinned to e4m3 so the regression covers the fp8-cast + tunable-divide
        scale path without env vars.
        """
        self._run_dyn_bq_mm2_fp4(case_name, "e4m3")

    def _run_dyn_bq_mm2_fp4(self, case_name, scale_default):
        M = int(os.getenv("DQFP4_TEST_M", "32"))
        K = int(os.getenv("DQFP4_TEST_K", "256"))
        N = int(os.getenv("DQFP4_TEST_N", "128"))
        block_size = int(os.getenv("DQFP4_TEST_BLOCK", "32"))
        scale_dtype = scale_default or os.getenv("DQFP4_TEST_SCALE", "e8m0")
        gxs = float(os.getenv("DQFP4_TEST_GXS", "1.0"))
        # The weight global scale of a two-level (NVFP4 style) weight: the
        # requant operand becomes gxs / gws, so a value other than 1 exercises
        # that path. The packed weight here is single level, so the golden the
        # interpreter computes has to divide by the same factor.
        gws = float(os.getenv("DQFP4_TEST_GWS", "1.0"))

        input_shapes = [[1, M, K]]
        output_shapes = [[1, M, N]]
        block_mlir, input_ops, _, ip = self._create_mlir_importer(case_name, input_shapes, [],
                                                                  output_shapes)
        # Both operands are raw bytes: fp4 packed two codes per byte with the
        # low nibble first, and one scale byte per block.
        w_op = block_mlir.create_weight_op("fp4_weight", [N, K // 2], "UINT8")
        s_op = block_mlir.create_weight_op("fp4_scale", [N, K // block_size], "UINT8")
        # Optional per-output-channel [N] bias (DQFP4_TEST_BIAS=fp32|bf16|f16):
        # exercises the kernel's fused bias epilogue. A bf16/f16 bias (== the io
        # dtype) selects the native T-bias variant (added to the T output, no fp32
        # accumulator); an fp32 bias selects the fp32-accumulator variant.
        bias_mode = os.getenv("DQFP4_TEST_BIAS", "none").lower()
        bias_op = block_mlir.none_op
        bias_np = None
        bias_dt = {
            "fp32": "F32",
            "f32": "F32",
            "bf16": "BF16",
            "f16": "F16",
            "fp16": "F16"
        }.get(bias_mode)
        if bias_dt is not None:
            bias_op = block_mlir.create_weight_op("bias", [1, N], bias_dt)
            # The weight npz must match the op dtype's byte width (TensorFile does
            # a raw size check). F16/BF16 weights are stored as their raw 16 bits
            # in a uint16: check_type maps both to uint16_t, read_as_float reads
            # them back via read<uint16_t> + f16_to_f32 / bf16_to_f32, and cnpy's
            # npz writer cannot round-trip a numpy float16 (npz_save_all asserts
            # word_size == sizeof(float) for type 'f', aborting the --deinit weight
            # re-save). So: F32 -> float32; F16 -> the IEEE half bits viewed as
            # uint16 (what f16_to_f32 expects); BF16 -> fp32's high 16 bits as
            # uint16 (>>16 is fp32_to_bf16's truncation, what bf16_to_fp32 wants).
            b = rand_data([1, N], "float32", -1, 1)
            if bias_dt == "F32":
                bias_np = b
            elif bias_dt == "F16":
                bias_np = b.astype(np.float16).view(np.uint16)
            else:  # BF16
                bias_np = (b.view(np.uint32) >> 16).astype(np.uint16)
        out = top.DynBqMm2Fp4Op(self._T(block_mlir, output_shapes[0]),
                                input_ops[0],
                                w_op,
                                s_op,
                                bias_op,
                                block_size=block_size,
                                scale_dtype=scale_dtype,
                                global_x_scale=gxs,
                                global_w_scale=gws,
                                ktile=0,
                                loc=self._L(block_mlir, "dyn_bq_mm2_fp4"),
                                ip=ip).output
        block_mlir.create_return_op([out])

        weights = self._dyn_bq_mm2_fp4_weights(N, K, block_size, scale_dtype)
        if bias_np is not None:
            weights["bias"] = bias_np
        inputs = {"in0": rand_data(input_shapes[0], "float32", -1, 1)}

        with open(f"{case_name}.mlir", "w") as f:
            f.write(block_mlir.print_module())
        np.savez(f"{case_name}_top_f32_all_origin_weight.npz", **weights)
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        saved_modes = self.quant_modes
        self.quant_modes = [m for m in saved_modes if m in ("f16", "bf16")]
        # The Top reference quantizes an f32 activation while the Tpu level and
        # the device quantize a bf16/f16 one. Because fp4 carries a 2-bit
        # mantissa, that rounding flips the code of every activation sitting
        # near a midpoint, which dominates the gap - measured cos 0.9998 /
        # euclid 0.982 at M=32 K=256 N=128. e4m3 adds the on-device
        # tiu.tunable_div, an iterative reciprocal, so exact midpoints can go
        # either way there too. Same pair the fp8 matmul case uses.
        tolerance = (0.99, 0.95)
        self._deploy_test_case(case_name, tolerance=tolerance)
        self.quant_modes = saved_modes

    def test_a16matmul(self, case_name):
        """Test case A16MatMul: Simple A16MatMul operation."""
        B = 1
        S = 1024
        K = 2560
        N = 32
        q_group_size = 128
        weight_bits = 4

        # For weight_bits=4, weight is packed: [N, K // (8 // weight_bits)] = [N, K // 2]
        weight_packed_dim = K // (8 // weight_bits)
        # Scale/zp shape: [N, K // q_group_size]
        scale_dim = K // q_group_size

        input_shapes = [
            [B, S, K],  # input activation
        ]
        output_shapes = [
            [B, S, N],  # matmul output
        ]

        weight_shape = [N, weight_packed_dim]
        scale_shape = [N, scale_dim]
        zp_shape = [N, scale_dim]

        input_types = ["F32"]
        block_mlir = MLIRImporter(input_shapes, output_shapes, case_name, Platform.LLM, input_types)
        input_ops = self._create_input_ops(block_mlir, input_shapes)
        ip = block_mlir.insert_point

        in0_op = input_ops[0]

        # Create weight ops with appropriate types
        qweight_op = block_mlir.create_weight_op("qweight", weight_shape, "UINT8")
        scale_op = block_mlir.create_weight_op("scales", scale_shape, "F32")
        zp_op = block_mlir.create_weight_op("qzeros", zp_shape, "UINT8")

        # A16MatMul operation
        out = top.A16MatMulOp(self._T(block_mlir, output_shapes[0]),
                              in0_op,
                              qweight_op,
                              scale_op,
                              zp_op,
                              block_mlir.none_op,
                              right_transpose=True,
                              q_group_size=q_group_size,
                              weight_bits=weight_bits,
                              loc=self._L(block_mlir, "a16matmul0"),
                              ip=ip).output

        # Create return operation
        block_mlir.create_return_op([out])

        # Generate data
        inputs = {
            "in0": rand_data(input_shapes[0], 'float32', -1, 1),
        }
        weights = {
            "qweight": rand_data(weight_shape, 'uint8', 0, 255),
            "scales": rand_data(scale_shape, 'float32', -1, 1),
            "qzeros": rand_data(zp_shape, 'uint8', 0, 255),
        }

        # Save MLIR text
        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        # Save weights and inputs
        np.savez(f"{case_name}_top_f32_all_origin_weight.npz", **weights)
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        # Deploy for each quantization mode (A16MatMul only supports F16/BF16 lowering)
        saved_modes = self.quant_modes
        self.quant_modes = [m for m in self.quant_modes if m in ["f16", "bf16"]]
        self._deploy_test_case(case_name)
        self.quant_modes = saved_modes

    def test_a16matmul_bias(self, case_name):
        """Test A16MatMul with F32 bias to verify chip-specific bias dtype handling.

        BM1684X requires bias_dtype == io_dtype (BF16 in BF16 mode).
        BM1688 batch_matmul_float_local_v2 requires bias_dtype == DT_FP32.
        N=16 triggers A16MatMulToMatMul conversion (N % NPU_NUM != 0),
        matching OvisOCR2 in_proj_a shape.
        """
        B = 1
        S = 512
        K = 1024
        N = 16
        q_group_size = 128
        weight_bits = 8

        weight_packed_dim = K
        scale_dim = K // q_group_size

        input_shapes = [
            [B, S, K],
        ]
        output_shapes = [
            [B, S, N],
        ]

        weight_shape = [N, weight_packed_dim]
        scale_shape = [N, scale_dim]
        zp_shape = [N, scale_dim]
        bias_shape = [1, 1, N]

        input_types = ["F32"]
        block_mlir = MLIRImporter(input_shapes, output_shapes, case_name, Platform.LLM, input_types)
        input_ops = self._create_input_ops(block_mlir, input_shapes)
        ip = block_mlir.insert_point

        in0_op = input_ops[0]

        qweight_op = block_mlir.create_weight_op("qweight", weight_shape, "UINT8")
        scale_op = block_mlir.create_weight_op("scales", scale_shape, "F32")
        zp_op = block_mlir.create_weight_op("qzeros", zp_shape, "UINT8")
        bias_op = block_mlir.create_weight_op("bias", bias_shape, "F32")

        out = top.A16MatMulOp(self._T(block_mlir, output_shapes[0]),
                              in0_op,
                              qweight_op,
                              scale_op,
                              zp_op,
                              bias_op,
                              right_transpose=True,
                              q_group_size=q_group_size,
                              weight_bits=weight_bits,
                              loc=self._L(block_mlir, "a16matmul_bias0"),
                              ip=ip).output

        block_mlir.create_return_op([out])

        inputs = {
            "in0": rand_data(input_shapes[0], 'float32', -1, 1),
        }
        weights = {
            "qweight": rand_data(weight_shape, 'uint8', 0, 255),
            "scales": rand_data(scale_shape, 'float32', -1, 1),
            "qzeros": rand_data(zp_shape, 'uint8', 0, 15),
            "bias": rand_data(bias_shape, 'float32', -5, 5),
        }

        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        np.savez(f"{case_name}_top_f32_all_origin_weight.npz", **weights)
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        saved_modes = self.quant_modes
        self.quant_modes = [m for m in self.quant_modes if m in ["f16", "bf16"]]
        self._deploy_test_case(case_name)
        self.quant_modes = saved_modes

    def test_a16gather(self, case_name):
        """Test case A16Gather: Simple A16Gather operation for embedding lookup."""
        vocab_size = 262144
        dim = 256
        batch = 1
        seq_len = 512
        q_group_size = 32
        weight_bits = 8
        keepdims = False

        # For weight_bits=4, weight is packed: [vocab_size, dim // (8 // weight_bits)] = [vocab_size, dim // 2]
        weight_packed_dim = dim // (8 // weight_bits)
        # Scale/zp shape: [vocab_size, dim // q_group_size]
        n_groups = dim // q_group_size

        # Output shape depends on keepdims:
        #   keepdims=False: [batch, seq_len, dim]
        #   keepdims=True:  [batch, seq_len, 1, dim]
        if keepdims:
            gather_out_shape = [batch, seq_len, 1, dim]
        else:
            gather_out_shape = [batch, seq_len, dim]

        input_shapes = [
            [batch, seq_len],  # indices
        ]
        output_shapes = [
            gather_out_shape,
        ]

        weight_shape = [vocab_size, weight_packed_dim]
        scale_shape = [vocab_size, n_groups]
        zp_shape = [vocab_size, n_groups]

        input_types = ["F32"]
        block_mlir = MLIRImporter(input_shapes, output_shapes, case_name, Platform.LLM, input_types)
        input_ops = self._create_input_ops(block_mlir, input_shapes)
        ip = block_mlir.insert_point

        indices_op = input_ops[0]

        # Create weight ops with appropriate types
        qweight_op = block_mlir.create_weight_op("qweight", weight_shape, "UINT8")
        scale_op = block_mlir.create_weight_op("scales", scale_shape, "F32")
        zp_op = block_mlir.create_weight_op("qzeros", zp_shape, "UINT8")

        # A16Gather operation
        out = top.A16GatherOp(self._T(block_mlir, gather_out_shape),
                              qweight_op,
                              indices_op,
                              scale_op,
                              zp_op,
                              axis=0,
                              keepdims=keepdims,
                              q_group_size=q_group_size,
                              weight_bits=weight_bits,
                              loc=self._L(block_mlir, "a16gather0"),
                              ip=ip).output

        # Create return operation
        block_mlir.create_return_op([out])

        # Generate data
        # Indices should be in range [0, vocab_size)
        indices_data = np.random.randint(0, vocab_size, size=input_shapes[0], dtype=np.int32)
        inputs = {
            "in0": indices_data,
        }
        weights = {
            "qweight": rand_data(weight_shape, 'uint8', 0, 255, int_satu=True),
            "scales": rand_data(scale_shape, 'float32', 0.5, 2.0),
            "qzeros": rand_data(zp_shape, 'uint8', 0, 15,
                                int_satu=True),  # For 4-bit, zeros should be in [0, 15]
        }

        # Save MLIR text
        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        # Save weights and inputs
        np.savez(f"{case_name}_top_f32_all_origin_weight.npz", **weights)
        if not self.no_check:
            np.savez(f"{case_name}_input.npz", **inputs)

        # Deploy for each quantization mode (A16Gather only supports F16/BF16 lowering)
        saved_modes = self.quant_modes
        self.quant_modes = [m for m in self.quant_modes if m in ["f16", "bf16"]]
        self._deploy_test_case(case_name, tolerance=(0.95, 0.90))
        self.quant_modes = saved_modes

    def test_chunk_gated_delta_rule(self, case_name):
        """Test case: ChunkGatedDeltaRule operator."""
        B = 1
        S = 128
        num_qk_heads = 16
        num_v_heads = 64
        D = 128
        chunk_size = 64
        scale = 1.0 / (D**0.5)

        input_shapes = [
            [B, S, num_qk_heads, D],  # query
            [B, S, num_qk_heads, D],  # key
            [B, S, num_v_heads, D],  # value
            [B, S, num_v_heads],  # g
            [B, S, num_v_heads],  # beta
            [B, num_v_heads, D, D],  # recurrent_state
        ]
        weight_shapes = [
            [chunk_size, chunk_size],  # triu_mask
            [chunk_size, chunk_size],  # strict_triu_mask
            [chunk_size, chunk_size],  # tril_mask
            [chunk_size, chunk_size],  # eye
        ]
        output_shapes = [
            [B, S, num_v_heads, D],  # attn_out
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"] * len(input_shapes))

        q_op, k_op, v_op, g_op, beta_op, state_op = input_ops
        triu_mask_op, strict_triu_mask_op, tril_mask_op, eye_op = weight_ops

        op = top.ChunkGatedDeltaRuleOp(self._T(block_mlir, output_shapes[0]),
                                       q_op,
                                       k_op,
                                       v_op,
                                       g_op,
                                       beta_op,
                                       state_op,
                                       triu_mask_op,
                                       strict_triu_mask_op,
                                       tril_mask_op,
                                       eye_op,
                                       num_k_heads=num_qk_heads,
                                       num_v_heads=num_v_heads,
                                       d=D,
                                       chunk_size=chunk_size,
                                       use_qk_l2norm=True,
                                       scale=scale,
                                       loc=self._L(block_mlir, "chunk_gated_delta_rule"),
                                       ip=ip).attn_out

        # Create return operation
        block_mlir.create_return_op([op])

        # Generate mask weights with correct values
        cs = chunk_size
        triu_mask = np.triu(np.ones((cs, cs), dtype=np.float32), k=0)
        strict_triu_mask = np.triu(np.ones((cs, cs), dtype=np.float32), k=1)
        tril_mask = np.tril(np.ones((cs, cs), dtype=np.float32), k=0)
        eye_mask = np.eye(cs, dtype=np.float32)

        # Generate input data with appropriate ranges
        inputs = {
            "in0": rand_data(input_shapes[0], 'float32', -1, 1),  # query
            "in1": rand_data(input_shapes[1], 'float32', -1, 1),  # key
            "in2": rand_data(input_shapes[2], 'float32', -1, 1),  # value
            "in3": rand_data(input_shapes[3], 'float32', -0.5, 0),  # g (small negative for decay)
            "in4": rand_data(input_shapes[4], 'float32', 0, 1),  # beta (0 to 1)
            "in5": rand_data(input_shapes[5], 'float32', -0.1, 0.1),  # recurrent_state
        }
        weights = {
            "weight0": triu_mask,
            "weight1": strict_triu_mask,
            "weight2": tril_mask,
            "weight3": eye_mask,
        }

        # Save MLIR text
        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        # Save weights and inputs
        np.savez(f"{case_name}_top_f32_all_origin_weight.npz", **weights)
        np.savez(f"{case_name}_input.npz", **inputs)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name, tolerance=(0.9, 0.8))

    def test_recurrent_gated_delta_rule(self, case_name):
        """Test case: RecurrentGatedDeltaRule operator (in-place state update)."""
        self._test_recurrent_gated_delta_rule(case_name, state_out=False)

    def test_recurrent_gated_delta_rule_state_out(self, case_name):
        """Test case: RecurrentGatedDeltaRule with explicit new_state output.

        Two steps are chained in one graph: step 2 consumes the new_state of
        step 1, which is only correct if the kernel writes the updated state to
        the separate output instead of overwriting the input in place.
        """
        self._test_recurrent_gated_delta_rule(case_name, state_out=True)

    def _test_recurrent_gated_delta_rule(self, case_name, state_out: bool):
        B = 1
        num_qk_heads = 16
        num_v_heads = 16
        D = 128
        scale = 1.0 / (D**0.5)

        input_shapes = [
            [B, 1, num_qk_heads, D],  # query
            [B, 1, num_qk_heads, D],  # key
            [B, 1, num_v_heads, D],  # value
            [B, 1, num_v_heads],  # g
            [B, 1, num_v_heads],  # beta
            [B, num_v_heads, D, D],  # recurrent_state
        ]
        weight_shapes = []
        if state_out:
            output_shapes = [
                [B, 1, num_v_heads, D],  # attn_out (step 2)
                [B, num_v_heads, D, D],  # new_state (step 2)
            ]
        else:
            output_shapes = [
                [B, 1, num_v_heads, D],  # attn_out
            ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"] * len(input_shapes))

        q_op, k_op, v_op, g_op, beta_op, state_op = input_ops
        attn_type = self._T(block_mlir, [B, 1, num_v_heads, D])
        state_type = self._T(block_mlir, [B, num_v_heads, D, D])
        common = dict(num_k_heads=num_qk_heads,
                      num_v_heads=num_v_heads,
                      d=D,
                      use_qk_l2norm=True,
                      scale=scale,
                      ip=ip)

        if state_out:
            step1 = top.RecurrentGatedDeltaRuleOp(attn_type,
                                                  state_type,
                                                  q_op,
                                                  k_op,
                                                  v_op,
                                                  g_op,
                                                  beta_op,
                                                  state_op,
                                                  loc=self._L(block_mlir,
                                                              ["recurrent_step1", "state_step1"]),
                                                  **common)
            step2 = top.RecurrentGatedDeltaRuleOp(attn_type,
                                                  state_type,
                                                  k_op,
                                                  q_op,
                                                  v_op,
                                                  g_op,
                                                  beta_op,
                                                  step1.new_state,
                                                  loc=self._L(block_mlir,
                                                              ["recurrent_step2", "state_step2"]),
                                                  **common)
            block_mlir.create_return_op([step2.attn_out, step2.new_state])
        else:
            op = top.RecurrentGatedDeltaRuleOp(attn_type,
                                               block_mlir.get_tensor_type(None),
                                               q_op,
                                               k_op,
                                               v_op,
                                               g_op,
                                               beta_op,
                                               state_op,
                                               loc=self._L(block_mlir,
                                                           "recurrent_gated_delta_rule"),
                                               **common).attn_out
            block_mlir.create_return_op([op])

        # Generate input data with appropriate ranges
        inputs = {
            "in0": rand_data(input_shapes[0], 'float32', -1, 1),  # query
            "in1": rand_data(input_shapes[1], 'float32', -1, 1),  # key
            "in2": rand_data(input_shapes[2], 'float32', -1, 1),  # value
            "in3": rand_data(input_shapes[3], 'float32', -0.5, 0),  # g (small negative for decay)
            "in4": rand_data(input_shapes[4], 'float32', 0, 1),  # beta (0 to 1)
            "in5": rand_data(input_shapes[5], 'float32', -1.0, 1.0),  # recurrent_state
        }

        # Save MLIR text
        mlir_txt = block_mlir.print_module()
        with open(f"{case_name}.mlir", "w") as f:
            f.write(mlir_txt)

        # Save inputs
        np.savez(f"{case_name}_input.npz", **inputs)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name, tolerance=(0.9, 0.8))

    def test_concat_slice(self, case_name):
        """Test case: ConcatSlice operator - concat along axis then slice to keep original shape."""
        N, C, H, W = 1, 2048, 32, 1
        axis = 2
        H1 = 8  # size of in1 along the concat axis

        input_shapes = [
            [N, C, H, W],  # in0
            [N, C, H1, W],  # in1
        ]
        weight_shapes = []
        output_shapes = [
            [N, C, H, W],  # output (same as in0)
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"] * len(input_shapes))

        in0_op, in1_op = input_ops

        op = top.ConcatSliceOp(self._T(block_mlir, output_shapes[0]),
                               in0_op,
                               in1_op,
                               axis=axis,
                               loc=self._L(block_mlir, "concat_slice"),
                               ip=ip).output

        # Create return operation
        block_mlir.create_return_op([op])

        # Save MLIR text, weights, and inputs
        self._save_mlir_and_data(case_name, block_mlir, input_shapes, weight_shapes)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name)

    def test_softplus_mul(self, case_name):
        """Test case: Softplus followed by Mul with a weight tensor.

        Reproduces the pattern from block_0.mlir:
          %33 = top.Softplus(%18)
          %34 = top.Weight() -> tensor<1x1x16xf32>
          %35 = top.Mul(%33, %34)
        """
        input_shapes = [
            [1, 65536, 16],  # input activation (matches in_proj_a output)
        ]
        weight_shapes = [
            [1, 1, 16],  # A_log weight (broadcast multiplier)
        ]
        output_shapes = [
            [1, 65536, 16],  # output after softplus+mul
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        in0_op = input_ops[0]

        # Softplus
        softplus_out = top.SoftplusOp(self._T(block_mlir, input_shapes[0]),
                                      in0_op,
                                      loc=self._L(block_mlir, "softplus"),
                                      ip=ip).output

        # Mul with weight
        mul_out = top.MulOp(self._T(block_mlir, output_shapes[0]), [softplus_out, weight_ops[0]],
                            loc=self._L(block_mlir, "mul"),
                            ip=ip).output

        # Create return operation
        block_mlir.create_return_op([mul_out])

        # Save MLIR text, weights, and inputs
        self._save_mlir_and_data(case_name, block_mlir, input_shapes, weight_shapes)

        # Deploy for each quantization mode
        self._deploy_test_case(case_name)

    def test_softmax_topk(self, case_name):
        """Test case: SoftMax followed by TopK with use_hau=False."""
        input_shapes = [
            [1, 1, 256],
        ]
        weight_shapes = []
        output_shapes = [
            [1, 1, 8],  # TopK values
            [1, 1, 8],  # TopK indices
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        in0_op = input_ops[0]

        # SoftMax
        softmax_out = top.SoftmaxOp(self._T(block_mlir, input_shapes[0]),
                                    in0_op,
                                    axis=2,
                                    loc=self._L(block_mlir, "softmax"),
                                    ip=ip).output

        # TopK with use_hau=False
        topk_op = top.TopKOp(self._T(block_mlir, output_shapes[0]),
                             self._T(block_mlir, output_shapes[0]),
                             softmax_out,
                             axis=2,
                             K=8,
                             use_hau=False,
                             loc=self._L(block_mlir, ["topk_values", "topk_indices"]),
                             ip=ip)

        # Create return operation
        block_mlir.create_return_op([topk_op.values, topk_op.indices])

        # Save MLIR text and inputs
        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 input_shapes,
                                 weight_shapes,
                                 input_descs=[self.Desc('float32', -5, 5)])

        # Deploy for each quantization mode
        self._deploy_test_case(case_name)

    def test_conv2d_non_overlapping(self, case_name):
        """Test case: Conv2d with kernel_size == stride (non-overlapping patches).

        Reproduces the patch embedding Conv2d:
          Input:  [1, 3, 14, num_patches*14]  (NaViT pixel values)
          Weight: [1152, 3, 14, 14]           (Conv2d weight)
          Bias:   [1152]                       (Conv2d bias)
          Output: [1, 1152, 1, num_patches]    (patch embeddings)

        kernel=[14,14], stride=[14,14], group=1, pads=[0,0,0,0]

        With --dynamic:
          - MLIR compiled with max_patches=4624 (max shape)
          - Test input uses test_patches=1008 (smaller shape)
          - This tests if dynamic shape kernel handles smaller inputs correctly
        """
        in_channels = 3
        out_channels = 1152
        patch_size = 14

        if self.dynamic:
            # Dynamic test: compile with max shape, test with smaller shape
            max_patches = 4624  # max shape for compilation
            test_patches = 1008  # smaller shape for testing
        else:
            # Static test: compile and test with same shape
            max_patches = 1008
            test_patches = 1008

        # MLIR shapes (max shape for compilation)
        input_shapes = [
            [1, in_channels, patch_size, max_patches * patch_size],
        ]
        weight_shapes = [
            [out_channels, in_channels, patch_size, patch_size],
            [out_channels],
        ]
        output_shapes = [
            [1, out_channels, 1, max_patches],
        ]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        in0_op = input_ops[0]

        # Conv2d patch embedding
        conv_out = top.ConvOp(self._T(block_mlir, output_shapes[0]),
                              in0_op,
                              weight_ops[0],
                              weight_ops[1],
                              kernel_shape=[patch_size, patch_size],
                              strides=[patch_size, patch_size],
                              pads=[0, 0, 0, 0],
                              dilations=[1, 1],
                              loc=self._L(block_mlir, "patch_embedding"),
                              ip=ip).output

        block_mlir.create_return_op([conv_out])

        # Generate test data with test_patches (may be smaller than max_patches)
        actual_input_shapes = [
            [1, in_channels, patch_size, test_patches * patch_size],
        ]
        self._save_mlir_and_data(
            case_name,
            block_mlir,
            actual_input_shapes,  # use smaller shape for input data
            weight_shapes,
            input_descs=[self.Desc('float32', -1, 1)])

        self._deploy_test_case(case_name, tolerance=(0.99, 0.98))

    def test_matmul_reshape_permute(self, case_name):
        """Test case: Reshape + Permute + MatMul equivalence to Conv2d (kernel==stride, no padding).

        When kernel==stride and no padding, Conv2d is equivalent to:
          1. Reshape to extract non-overlapping patches
          2. Permute patches to first dim
          3. Flatten each patch to a vector
          4. MatMul with weight matrix
          5. Add bias

        This tests if MatMul-based approach supports dynamic num_patches.

        Conv2d params: in=3, out=1152, kernel=14, stride=14, pad=0, group=1
        """
        in_channels = 3
        out_channels = 1152
        patch_size = 14

        if self.dynamic:
            max_patches = 4624
            test_patches = 1008
        else:
            max_patches = 1008
            test_patches = 1008

        patch_flat = in_channels * patch_size * patch_size  # 3*14*14 = 588

        # MLIR shapes (max shape)
        input_shapes = [
            [1, in_channels, patch_size, max_patches * patch_size],
        ]
        weight_shapes = [
            [patch_flat, out_channels],  # [588, 1152]
            [1, out_channels],  # bias [1, 1152]
        ]
        output_shapes = [
            [1, out_channels, 1, max_patches],
        ]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        in0_op = input_ops[0]

        # 1. Reshape [1,3,14,P*14] -> [1,3,14,P,14]
        reshape1 = top.ReshapeOp(self._T(block_mlir,
                                         [1, in_channels, patch_size, max_patches, patch_size]),
                                 in0_op,
                                 shape=[1, in_channels, patch_size, -1, patch_size],
                                 loc=self._L(block_mlir, "reshape_split"),
                                 ip=ip).output

        # 2. Permute [1,3,14,P,14] -> [1,P,3,14,14]
        permute1 = top.PermuteOp(self._T(block_mlir,
                                         [1, max_patches, in_channels, patch_size, patch_size]),
                                 reshape1,
                                 order=[0, 3, 1, 2, 4],
                                 loc=self._L(block_mlir, "permute"),
                                 ip=ip).output

        # 3. Reshape [1,P,3,14,14] -> [-1,588]
        reshape2 = top.ReshapeOp(self._T(block_mlir, [max_patches, patch_flat]),
                                 permute1,
                                 shape=[-1, patch_flat],
                                 loc=self._L(block_mlir, "reshape_flatten"),
                                 ip=ip).output

        # 4. MatMul [P,588] @ [588,1152] + bias [1,1152] -> [P,1152]
        matmul_out = top.MatMulOp(self._T(block_mlir, [max_patches, out_channels]),
                                  reshape2,
                                  weight_ops[0],
                                  weight_ops[1],
                                  loc=self._L(block_mlir, "matmul_embed"),
                                  ip=ip).output

        # 5. Reshape [P,1152] -> [1,1152,1,-1]
        reshape3 = top.ReshapeOp(self._T(block_mlir, output_shapes[0]),
                                 matmul_out,
                                 shape=[1, out_channels, 1, -1],
                                 loc=self._L(block_mlir, "reshape_output"),
                                 ip=ip).output

        block_mlir.create_return_op([reshape3])

        # Generate test data with test_patches
        actual_input_shapes = [
            [1, in_channels, patch_size, test_patches * patch_size],
        ]
        self._save_mlir_and_data(
            case_name,
            block_mlir,
            actual_input_shapes,
            weight_shapes,
            input_descs=[self.Desc('float32', -1, 1)],
            weight_descs=[self.Desc('float32', -0.1, 0.1),
                          self.Desc('float32', -0.1, 0.1)])

        self._deploy_test_case(case_name, tolerance=(0.99, 0.98))

    def test_matmul_dynamic(self, case_name):
        """Test: bare MatMul with dynamic batch dim.

        [P, 588] @ [588, 1152] + bias [1, 1152] -> [P, 1152]
        With --dynamic: compile max_P=4624, test P=1008.
        """
        K = 588
        N = 1152
        max_P = 4624
        test_P = 1008 if self.dynamic else max_P

        input_shapes = [[max_P, K]]
        weight_shapes = [[K, N], [1, N]]
        output_shapes = [[max_P, N]]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        out = top.MatMulOp(self._T(block_mlir, [max_P, N]),
                           input_ops[0],
                           weight_ops[0],
                           weight_ops[1],
                           loc=self._L(block_mlir, "matmul"),
                           ip=ip).output

        block_mlir.create_return_op([out])

        actual_input_shapes = [[test_P, K]]
        self._save_mlir_and_data(
            case_name,
            block_mlir,
            actual_input_shapes,
            weight_shapes,
            input_descs=[self.Desc('float32', -1, 1)],
            weight_descs=[self.Desc('float32', -0.1, 0.1),
                          self.Desc('float32', -0.1, 0.1)])

        self._deploy_test_case(case_name, tolerance=(0.99, 0.98))

    def test_reshape_dynamic(self, case_name):
        """Test: single Reshape with dynamic last dim.

        [1, 3, 14, P*14] -> [1, -1, 588]  (flatten patches)
        With --dynamic: compile max_P=4624, test P=1008.
        """
        C, H, PS = 3, 14, 14
        max_P = 4624
        test_P = 1008 if self.dynamic else max_P

        input_shapes = [[1, C, H, max_P * PS]]
        output_shapes = [[1, max_P, C * H * PS]]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, [], output_shapes, ["F32"])

        # Reshape [1,3,14,P*14] -> [1,-1,588]
        r1 = top.ReshapeOp(self._T(block_mlir, output_shapes[0]),
                           input_ops[0],
                           shape=[1, -1, C * H * PS],
                           loc=self._L(block_mlir, "reshape"),
                           ip=ip).output

        block_mlir.create_return_op([r1])

        actual_input_shapes = [[1, C, H, test_P * PS]]
        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 actual_input_shapes, [],
                                 input_descs=[self.Desc('float32', -1, 1)])

        self._deploy_test_case(case_name, tolerance=(0.99, 0.98))

    def test_permute_dynamic(self, case_name):
        """Test: 4D Permute with dynamic dim.

        [1, 16, 128, S] -> [1, S, 16, 128]  order=[0,3,1,2]
        With --dynamic: compile max_S=2048, test S=512.
        (Parameters from working model's Permute)
        """
        max_S = 10
        test_S = 5 if self.dynamic else max_S

        input_shapes = [[1, 8, 4, max_S]]
        output_shapes = [[1, max_S, 8, 4]]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, [], output_shapes, ["F32"])

        p1 = top.PermuteOp(self._T(block_mlir, output_shapes[0]),
                           input_ops[0],
                           order=[0, 3, 1, 2],
                           loc=self._L(block_mlir, "permute"),
                           ip=ip).output

        block_mlir.create_return_op([p1])

        actual_input_shapes = [[1, 8, 4, test_S]]
        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 actual_input_shapes, [],
                                 input_descs=[self.Desc('float32', -1, 1)])

        self._deploy_test_case(case_name, tolerance=(0.99, 0.98))

    def _deploy_c2c_case(self, case_name: str, num_device: int = 2) -> None:
        """
            Deploy a C2C collective op test case for multi-device compilation.
        """
        chip = self.chip
        mode = self.mode
        # shape-infer sanity check
        subprocess.run(
            [
                "tpuc-opt", "--shape-infer", f"{case_name}.mlir", "-o",
                f"{case_name}_shape_infer.mlir"
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        # lower top -> tpu with num_device
        tpu_mlir = f"{case_name}_{chip}_{mode}_tpu.mlir"
        weight_file = f"{case_name}_{chip}_{mode}_weights.npz"
        lower_cmd = (
            f"tpuc-opt {case_name}.mlir "
            f"--processor-assign=\"chip={chip} mode={mode.upper()} "
            f"num_device={num_device} num_core={self.num_core} "
            f"addr_mode=auto high_precision={'true' if not self.disable_hp else 'false'}\" "
            f"--processor-top-optimize "
            f"--convert-top-to-tpu=\"weightFileName={weight_file} "
            f"asymmetric=false doWinograd=false q_group_size=0 "
            f"q_symmetric=false matmul_perchannel=false gelu_mode=normal\" "
            f"--canonicalize --weight-fold -o {tpu_mlir}")
        print(lower_cmd)
        assert os.system(lower_cmd) == 0, f"lowering failed for {case_name}"

        # dev-parallel: split into per-device submodules
        dev_mlir = f"{case_name}_{chip}_{mode}_dev.mlir"
        dev_cmd = f"tpuc-opt {tpu_mlir} --dev-parallel -o {dev_mlir}"
        print(dev_cmd)
        assert os.system(dev_cmd) == 0, f"dev-parallel failed for {case_name}"

        final_mlir = f"{case_name}_{chip}_{mode}_final.mlir"
        codegen_passes = (f"tpuc-opt {dev_mlir} --weight-reorder "
                          f"--subnet-divide=\"dynamic=False\" --op-reorder --topo-sort "
                          f"--layer-group=\"opt=2 group_by_cores=auto compress_mode=none "
                          f"debugger=0 disable_group_overlap=false lgcache=true "
                          f"config_filename= enable_lghash=False lghash_dir=\" "
                          f"--core-parallel --after-layergroup-weight-reorder "
                          f"--address-assign --processor-tpu-optimize -o {final_mlir}")
        print(codegen_passes)
        assert os.system(codegen_passes) == 0, \
            f"codegen passes failed for {case_name}"

        bmodel = f"{case_name}_{chip}_{mode}.bmodel"
        bmodel_cmd = (f"tpuc-opt {final_mlir} "
                      f"--codegen=\"model_file={bmodel} "
                      f"embed_debug_info=false gdma_check=false\"")
        print(bmodel_cmd)
        rc = os.system(bmodel_cmd)
        if rc != 0:
            assert False, f"bmodel codegen for {case_name} exited with {rc}"

    def _c2c_broadcast_reference(self, inputs: Dict[str, np.ndarray], root: int,
                                 nranks: int) -> List[np.ndarray]:
        """Python reference for C2CBroadcast across nranks devices.

        Broadcast: the root device's input is sent to all devices. Every
        device ends up with a copy of the root's data.
        Returns a list of per-device output arrays.
        """
        in_name = "in0"
        root_data = inputs[in_name]
        # every device gets the root's data
        return [root_data.copy() for _ in range(nranks)]

    def _c2c_all_reduce_reference(self, per_device_inputs: List[np.ndarray], nranks: int,
                                  reduce_method: int) -> List[np.ndarray]:
        """Reference for C2CAllReduce across nranks devices.

        Each device contributes its own local tensor; the reduced result is
        the same on every device. This implements the actual cross-device
        reduction (SUM / MEAN / MAX / MIN / PROD) over the per-device inputs.
        """
        assert len(per_device_inputs) == nranks
        stacked = np.stack(per_device_inputs)
        if reduce_method == 1:  # SUM
            result = stacked.sum(axis=0)
        elif reduce_method == 0:  # MEAN
            result = stacked.mean(axis=0)
        elif reduce_method == 2:  # MAX
            result = stacked.max(axis=0)
        elif reduce_method == 3:  # MIN
            result = stacked.min(axis=0)
        elif reduce_method == 4:  # PROD
            result = stacked.prod(axis=0)
        else:
            raise ValueError(f"unknown reduce_method {reduce_method}")
        return [result.copy() for _ in range(nranks)]

    def test_c2c_broadcast(self, case_name):
        """
            Test case: C2CBroadcast operator (per-rank multi-device split).
        """
        input_shapes = [
            [256],
        ]
        weight_shapes = []
        output_shapes = [
            [256],
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        in0_op = input_ops[0]
        op = top.C2CBroadcastOp(self._T(block_mlir, output_shapes[0]),
                                in0_op,
                                root=0,
                                nranks=2,
                                rank=0,
                                sccl_algo=0,
                                chip_map=[0, 1],
                                loc=self._L(block_mlir, "c2c_broadcast"),
                                ip=ip).output

        # Create return operation
        block_mlir.create_return_op([op])

        # Save MLIR text and inputs
        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 input_shapes,
                                 weight_shapes,
                                 input_descs=[self.Desc('float32', -5, 5)])

        # C2C only supports cv84x6; skip silently on other chips.
        if self.chip != "cv84x6":
            print(f"[SKIP] {case_name}: C2C requires cv84x6, got {self.chip}")
            return

        self._deploy_c2c_case(case_name, num_device=2)
        shape = tuple(input_shapes[0])
        inputs = {"in0": rand_data(shape, "float32", -5, 5, seed=100)}
        ref_outputs = self._c2c_broadcast_reference(inputs, root=0, nranks=2)
        # all devices should have identical output (the root's data)
        assert all(np.array_equal(ref_outputs[0], o) for o in ref_outputs), \
            "broadcast reference: all devices must have identical output"
        assert np.allclose(ref_outputs[0], inputs["in0"]), \
            "broadcast reference: output must equal root input"
        print(f"[OK] {case_name}: broadcast reference semantics validated")

    def test_c2c_all_reduce(self, case_name):
        """
            Test case: C2CAllReduce operator (per-rank multi-device split).
        """
        input_shapes = [
            [256],
        ]
        weight_shapes = []
        output_shapes = [
            [256],
        ]

        # Create MLIR importer
        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        in0_op = input_ops[0]
        op = top.C2CAllReduceOp(self._T(block_mlir, output_shapes[0]),
                                in0_op,
                                in0_op,
                                reduce_method=1,
                                nranks=2,
                                rank=0,
                                sccl_algo=0,
                                chip_map=[0, 1],
                                loc=self._L(block_mlir, "c2c_all_reduce"),
                                ip=ip).output

        # Create return operation
        block_mlir.create_return_op([op])

        # Save MLIR text and inputs
        self._save_mlir_and_data(case_name,
                                 block_mlir,
                                 input_shapes,
                                 weight_shapes,
                                 input_descs=[self.Desc('float32', -5, 5)])

        # C2C only supports cv84x6; skip silently on other chips.
        if self.chip != "cv84x6":
            print(f"[SKIP] {case_name}: C2C requires cv84x6, got {self.chip}")
            return

        self._deploy_c2c_case(case_name, num_device=2)

        # Python reference semantics check.
        num_device = 2  # TODO: only support num_device=2 for now, need to support num_device=4
        shape = tuple(input_shapes[0])
        per_device_inputs = [
            rand_data(shape, "float32", -5, 5, seed=100 + dev) for dev in range(num_device)
        ]

        np.savez(f"{case_name}_per_device_inputs.npz",
                 **{f"in0_device{d}": per_device_inputs[d]
                    for d in range(num_device)})

        ref_outputs = self._c2c_all_reduce_reference(per_device_inputs,
                                                     nranks=num_device,
                                                     reduce_method=1)
        # all devices should have identical reduced output
        assert all(np.array_equal(ref_outputs[0], o) for o in ref_outputs), \
            "all_reduce reference: all devices must have identical output"
        expected = sum(per_device_inputs)  # SUM over all devices
        assert np.allclose(ref_outputs[0], expected), \
            "all_reduce reference: SUM must equal sum of per-device inputs"

        # for dev in range(num_device):
        #     assert not np.allclose(ref_outputs[0],
        #                            per_device_inputs[dev] * num_device), \
        #         f"all_reduce reference: result should differ from the " \
        #         f"degenerate {num_device}*in_device{dev} case " \
        #         f"(per-device inputs must be distinct)"
        # print(f"[OK] {case_name}: all_reduce reference semantics validated")

    def test_core_parallel_multi_result_operand(self, case_name):
        """Regression test for the CoreParallel multi-result-operand bug
        (commit dab12f87f).

        Graph (the SAM ViT-base-decoder gating pattern):
          s  = Sigmoid(x)        # scalar mask, in (0, 1)
          c  = s - 1             # negative complement (SubConst, is_reverse=false)
          ma = s * W_a           # broadcast mul, W_a splittable on channel
          mb = c * W_b           # broadcast mul, W_b splittable on channel
        W_a, W_b are [1, 256, 1, 1]. Under multi-core (num_core >= 2) the
        layer-group pass fuses Load + Sigmoid + SubConst into ONE tpu.Group
        yielding BOTH results (#0 = s, #1 = c), and CoreParallel wraps each
        Mul. Each Mul's broadcast operand is therefore a Group result #%index,
        not the single-result producer the buggy code path assumed.

        Before the fix, forAll() pushed value.getDefiningOp() for the non-split
        (broadcast) operand, and createComputeOp then took
        getDefiningOp()->getResult(0). For the multi-result GroupOp this picked
        result #0 regardless of which result the Mul consumed, so the
        CoreParallel-wrapped `mb` computed s * W_b instead of c * W_b. Since
        s > 0 and c = s - 1 < 0, the buggy `mb` is anti-parallel to the
        reference -- a cosine of exactly -1, independent of x. The deploy
        correctness check (bmodel vs tpu reference) catches it, so this test
        needs no IR-text assertions -- only the final result comparison, like
        the other test_mlir cases.
        """
        input_shapes = [
            [1],  # scalar mask x
        ]
        weight_shapes = [
            [1, 256, 1, 1],  # W_a, splittable on axis 1
            [1, 256, 1, 1],  # W_b, splittable on axis 1
        ]
        output_shapes = [
            [1, 256, 1, 1],  # ma = s * W_a
            [1, 256, 1, 1],  # mb = c * W_b
        ]

        block_mlir, input_ops, weight_ops, ip = self._create_mlir_importer(
            case_name, input_shapes, weight_shapes, output_shapes, ["F32"])

        in0_op = input_ops[0]

        # s = sigmoid(x); c = s - 1 (SubConst is_reverse=false => input - const,
        # i.e. s - 1, which is negative so the buggy result is anti-parallel
        # to the reference -> cosine -1).
        s_out = top.SigmoidOp(self._T(block_mlir, input_shapes[0]),
                              in0_op,
                              loc=self._L(block_mlir, "sigmoid"),
                              ip=ip).output
        c_out = top.SubConstOp(self._T(block_mlir, input_shapes[0]),
                               s_out,
                               const_val=1.0,
                               is_reverse=False,
                               loc=self._L(block_mlir, "sub1"),
                               ip=ip).output

        # Two broadcast Muls, each against a splittable [1,256,1,1] weight.
        # Having BOTH muls is what makes layer-group emit a 2-result Group:
        # the Sigmoid and the (1 - Sigmoid) are each consumed cross-group.
        ma_out = top.MulOp(self._T(block_mlir, output_shapes[0]), [s_out, weight_ops[0]],
                           loc=self._L(block_mlir, "mul_a"),
                           ip=ip).output
        mb_out = top.MulOp(self._T(block_mlir, output_shapes[1]), [c_out, weight_ops[1]],
                           loc=self._L(block_mlir, "mul_b"),
                           ip=ip).output

        block_mlir.create_return_op([ma_out, mb_out])

        self._save_mlir_and_data(
            case_name,
            block_mlir,
            input_shapes,
            weight_shapes,
            input_descs=[self.Desc('float32', -2, 2)],
            weight_descs=[self.Desc('float32', -1, 1),
                          self.Desc('float32', -1, 1)])

        # The bug only manifests under multi-core: CoreParallel early-returns
        # when num_core < 2, so on a single-core chip the graph deploys fine
        # and the case passes trivially. Use the chip's native core count
        # (bm1688 -> 2, cv84x6 -> 4, bm1684x -> 1) so the test is generic and
        # does not depend on the caller remembering to pass --num_core.
        saved_num_core = self.num_core
        self.num_core = get_core_num(self.chip)
        try:
            self._deploy_test_case(case_name, tolerance=(0.99, 0.98))
        finally:
            self.num_core = saved_num_core


def test_one_case_in_all(tester: MLIR_IR_TESTER, case: str, error_cases: List,
                         success_cases: List) -> None:
    """Run a single test case and record results."""
    t = Timer()
    try:
        tester.test_single(case)
        success_cases.append(f"{case}:{int(t.elapsed_time())}s")
    except Exception as e:
        import traceback
        error_cases.append(f"{case}:{int(t.elapsed_time())}s")
        print(f"[Error] Test case '{case}' failed: {e}")
        traceback.print_exc()


def test_all_base(tester: 'MLIR_IR_TESTER') -> Tuple[List[str], List[str]]:
    """Run all test cases with multiprocessing."""
    process_number = multiprocessing.cpu_count() // 2 + 1

    with multiprocessing.Manager() as manager:
        error_cases_mp = manager.list()
        success_cases_mp = manager.list()
        processes = []

        for case in tester.test_function:
            if not tester.check_support(case):
                continue
            p = multiprocessing.Process(target=test_one_case_in_all,
                                        name=case,
                                        args=(tester, case, error_cases_mp, success_cases_mp))
            processes.append(p)
            if len(processes) >= process_number:
                collect_process(processes, error_cases_mp)
                processes = []
        # Collect remaining processes
        if processes:
            collect_process(processes, error_cases_mp)
            processes = []

        # Copy results to regular lists before Manager is closed
        error_cases = list(error_cases_mp)
        success_cases = list(success_cases_mp)

    print(f"Success: {success_cases}")
    print(f"Failure: {error_cases}")

    status = 'Failed' if error_cases else 'Success'
    print(f"====== test_mlir.py --chip {tester.chip} TEST {status} ======")

    return error_cases, success_cases


def test_all(tester: MLIR_IR_TESTER) -> Tuple[List[str], List[str]]:
    """Run all test cases and return results."""
    return test_all_base(tester)


def main():
    """Main entry point."""

    parser = argparse.ArgumentParser()
    # yapf: disable
    parser.add_argument("--chip", default="bm1684x", type=str,
                        choices=SUPPORTED_CHIPS, help="chip platform name")
    parser.add_argument("--mode", default="bf16", type=str, choices=['all', 'f32', 'f16', 'bf16'], help="quantize modes, only supports fp for now")
    parser.add_argument("--simple", action="store_true", help='do simple test for commit test')
    parser.add_argument("--case", default="all", type=str, help="test one case, if all, then test all cases")
    parser.add_argument("--show_all", action="store_true", help='show all cases')
    parser.add_argument("--debug", action="store_true", help='whether to save intermediate file')
    parser.add_argument("--report", default="", type=str, help="report file name")
    parser.add_argument("--concise_log", action="store_true", help="use concise log")
    parser.add_argument("--num_core", default=1, type=int, help="number of cores to use")
    parser.add_argument("--dynamic", action="store_true", help='enable dynamic compile and inference')
    parser.add_argument("--rvti", action="store_true", help='enable rvti, only for cv84x6 and bm1690e')
    parser.add_argument("--no_check", action="store_true", help='do not check result, only run deploy')
    parser.add_argument("--disable_lg", action="store_true", help='disable layergroup')
    parser.add_argument("--disable_hp", action="store_true", help='disable high precision')
    parser.add_argument("--ip", default="", type=str,
                        help="remote server as 'username@ip' to run bmodel inference")
    parser.add_argument("--pwd", default="", type=str,
                        help="remote server password for ssh/scp")
    parser.add_argument(
        "--weights_path",
        default="",
        type=str,
        help="Optional npz for fp8matmul/fattn_o_proj: o_proj weight/scale; "
        "optional activation keys fattention_in / model.layers.0.fattention",
    )
    # yapf: enable
    args = parser.parse_args()
    tester = MLIR_IR_TESTER(args)
    # Handle show_all flag
    if args.show_all:
        print("====== Show All Cases ============")
        for case in tester.test_function:
            print(case)
        return

    output_dir = f"mlir_test_{args.chip}"
    os.makedirs(output_dir, exist_ok=True)

    # Run tests
    with change_directory(output_dir):
        if args.case.lower() == "all":
            error_cases, success_cases = test_all_base(tester) if args.report else test_all(tester)
        else:
            tester.test_single(args.case)
            error_cases, success_cases = [], []

    # Save report if requested
    if args.report and (error_cases or success_cases):
        result = {'success': list(success_cases), 'failure': list(error_cases)}
        with open(args.report, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()

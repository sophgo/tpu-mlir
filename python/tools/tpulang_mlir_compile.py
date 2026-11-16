#!/usr/bin/env python3
# ==============================================================================
#
# Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================

import json
import numpy as np
import os, sys
import transform.TpuLang as tpul
from typing import List
import math
import argparse
import time
from utils.tpu_info import normalize_chip


def main():
    parser = argparse.ArgumentParser(description='TpuLang MLIR compile Script')
    parser.add_argument('-p',
                        '--model_path',
                        type=str,
                        default="./tmp_model_origin.mlir",
                        help='Path to the model file')
    parser.add_argument('-c',
                        '--chip',
                        type=str,
                        default="bm1688",
                        choices=["bm1688", "bm1684x", "cv84x6"],
                        help='bm1688, bm1684x or cv84x6')
    parser.add_argument(
        '-t',
        '--tag',
        type=str,
        default="",
        help="compile tag, useful for compiling same mlir with different tpu-mlir version")
    parser.add_argument('-m',
                        '--mode',
                        type=str,
                        default="int8",
                        choices=["f32", "f16", "int8"],
                        help="compile mode")
    parser.add_argument('-l',
                        '--layer_group_config',
                        type=str,
                        default="./",
                        help="layer_group_config_path")
    parser.add_argument('-d',
                        '--dynamic',
                        action='store_true',
                        default=False,
                        help='set if the model is dynamic, default is false')
    parser.add_argument('-n',
                        '--num-core',
                        type=int,
                        default=1,
                        help='core num for current model, default is 1 '
                        '(bm1684x: 1; bm1688: 1 or 2; cv84x6: 1 or 4)')
    parser.add_argument(
        '--layer-group-opt',
        type=int,
        default=2,
        choices=[0, 1, 2],
        help='layer-group mode: 0 disabled, 1 greedy, 2 dynamic programming (default)')
    parser.add_argument('--enable_lghash',
                        action='store_true',
                        default=False,
                        help='enable layer group hash')
    parser.add_argument('--lghash_dir', type=str, default="", help='layer group hash dir')
    parser.add_argument('--enable_affine',
                        action='store_true',
                        default=False,
                        help='enable affine optimization')
    parser.add_argument('--embed_debug_info',
                        action='store_true',
                        default=False,
                        help='embed debug info in bmodel')
    parser.add_argument('--spec_op_mode',
                        type=json.loads,
                        default=None,
                        help='specific op mode in JSON format, e.g. \'{"mean_std_scale": "f16"}\'')
    args = parser.parse_args()
    args.chip = normalize_chip(args.chip)

    print(f"Model path: {args.model_path}")
    start_time = time.perf_counter()
    tpul.init(args.chip)
    if args.tag:
        name = f"tmp_model_{args.tag}_{args.chip}"
    else:
        name = f"tmp_model_{args.chip}"
    if args.mode == "f32":
        tpul.mlir_compile_f32(name,
                              args.model_path,
                              opt=args.layer_group_opt,
                              layer_group_config=args.layer_group_config,
                              dynamic=args.dynamic,
                              num_core=args.num_core,
                              enable_lghash=args.enable_lghash,
                              lghash_dir=args.lghash_dir,
                              enable_affine=args.enable_affine,
                              embed_debug_info=args.embed_debug_info,
                              spec_op_mode=args.spec_op_mode)
    elif args.mode == "f16":
        tpul.mlir_compile_f32(name,
                              args.model_path,
                              mode='f16',
                              opt=args.layer_group_opt,
                              layer_group_config=args.layer_group_config,
                              dynamic=args.dynamic,
                              num_core=args.num_core,
                              enable_lghash=args.enable_lghash,
                              lghash_dir=args.lghash_dir,
                              enable_affine=args.enable_affine,
                              embed_debug_info=args.embed_debug_info,
                              spec_op_mode=args.spec_op_mode)
    elif args.mode == "int8":
        tpul.mlir_compile(name,
                          args.model_path,
                          opt=args.layer_group_opt,
                          layer_group_config=args.layer_group_config,
                          dynamic=args.dynamic,
                          num_core=args.num_core,
                          enable_lghash=args.enable_lghash,
                          lghash_dir=args.lghash_dir,
                          enable_affine=args.enable_affine,
                          embed_debug_info=args.embed_debug_info)
    tpul.deinit()
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(f"Model path: {args.model_path}")
    print(f"chip: {args.chip}")
    print(f"tag: {args.tag}")
    print(f"mode: {args.mode}")
    print(f"layer_group_config: {args.layer_group_config}")
    print(f"dynamic: {args.dynamic}")
    print(f"num_core: {args.num_core}")
    print(f"layer_group_opt: {args.layer_group_opt}")
    print(f"enable_lghash: {args.enable_lghash}")
    print(f"lghash_dir: {args.lghash_dir}")
    print(f"enable_affine: {args.enable_affine}")
    print(f"embed_debug_info: {args.embed_debug_info}")
    print(f"spec_op_mode: {args.spec_op_mode}")
    print(f" Processing completed!")
    print(f" Total time: {elapsed_time:.4f} seconds")


if __name__ == "__main__":
    main()

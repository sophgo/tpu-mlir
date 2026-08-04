# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================
"""Shared helpers for front-end LLM tensor-parallel converters.

Used by ``Qwen3TPConverter`` / ``Qwen3_5TPConverter``. Expects the host class to
provide ``self.tp``, ``self.loader``, ``self.quant_mode``, ``self.quant_bits``,
``self.q_group_size``, and ``self.get_loc``.  The optional 3-way qkv path
(``split='qkv'`` / ``_slice_qkv_out``) additionally needs
``self.key_dim`` / ``self.key_dim_r`` / ``self.value_dim_r``.
"""

import os
import subprocess
import numpy as np
import mlir.dialects.top as top


class TpMixin:
    """Weight-slice / linear / AllReduce / per-device mlir IO helpers for TP."""

    @staticmethod
    def _slice(w, r, N, axis):
        """Slice numpy array `w` into N pieces along `axis`, return piece `r`."""
        assert w.shape[axis] % N == 0, \
            f"slice: dim{axis} {w.shape[axis]} not divisible by {N}"
        step = w.shape[axis] // N
        sl = [slice(None)] * w.ndim
        sl[axis] = slice(r * step, (r + 1) * step)
        return np.ascontiguousarray(w[tuple(sl)])

    def _slice_qkv_out(self, arr, r, axis):
        """3-way head split for a fused linear-attn qkv layout.

        The fused output dim (conv_dim) is laid out as three contiguous regions
        ``[q: key_dim | k: key_dim | v: value_dim]`` (each region head-major). We
        slice each region by its own head count for rank `r` and concatenate.

        `axis` is the fused-dim axis (f16 weight: out=axis1; gptq/awq
        qweight/scales/qzeros: out=axis0; conv1d channels: axis0).
        """
        kd, kdr, vdr = self.key_dim, self.key_dim_r, self.value_dim_r
        segs = [(0, kdr), (kd, kdr), (2 * kd, vdr)]
        parts = []
        for base, step in segs:
            sl = [slice(None)] * arr.ndim
            sl[axis] = slice(base + r * step, base + (r + 1) * step)
            parts.append(arr[tuple(sl)])
        return np.ascontiguousarray(np.concatenate(parts, axis=axis))

    def _dev_key(self, base: str, rank: int) -> str:
        return f"{base}.dev{rank}"

    def _store_linear_tp(self, weight_dict, proj, split, rank):
        """Read one proj's weights via the loader, slice for `rank`, and store
        them into `weight_dict` under dev-suffixed keys.

        split:
          * ``'col'`` -- q/k/v/gate/up (split output/N)
          * ``'row'`` -- o/down (split input/K)
          * ``'qkv'`` -- fused linear-attn qkv (3-way head split of fused out)

        Layout (matches SafetensorsModelHandle.set_linear_weight npz):
          bf16/f16 : {proj}.weight  [in, out]  -> col=axis1, row=axis0
          gptq/awq : {proj}.qweight [out, in_packed]
                     {proj}.scales  [out, in//group]
                     {proj}.qzeros  [out, in//group]  -> col=axis0, row=axis1
        """
        N = self.tp
        tmp_weight = {}
        self.loader.set_linear_weight(self, proj, tmp_weight, do_lora=False)

        def put(base_key, arr):
            weight_dict[self._dev_key(base_key, rank)] = arr

        if split == 'qkv':
            if self.quant_mode in ["gptq", "awq"]:
                put(proj + ".qweight",
                    self._slice_qkv_out(tmp_weight[proj + ".qweight"], rank, axis=0))
                put(proj + ".scales", self._slice_qkv_out(tmp_weight[proj + ".scales"],
                                                          rank,
                                                          axis=0))
                put(proj + ".qzeros", self._slice_qkv_out(tmp_weight[proj + ".qzeros"],
                                                          rank,
                                                          axis=0))
            else:
                put(proj + ".weight", self._slice_qkv_out(tmp_weight[proj + ".weight"],
                                                          rank,
                                                          axis=1))
            return

        if self.quant_mode in ["gptq", "awq"]:
            axis = 0 if split == 'col' else 1
            put(proj + ".qweight", self._slice(tmp_weight[proj + ".qweight"], rank, N, axis))
            put(proj + ".scales", self._slice(tmp_weight[proj + ".scales"], rank, N, axis))
            put(proj + ".qzeros", self._slice(tmp_weight[proj + ".qzeros"], rank, N, axis))
        else:
            # bf16/f16 weight is [in, out] after loader transpose
            axis = 1 if split == 'col' else 0
            put(proj + ".weight", self._slice(tmp_weight[proj + ".weight"], rank, N, axis))

        bias_key = proj + ".bias"
        if bias_key in tmp_weight:
            if split == 'col':
                put(proj + ".bias", self._slice(tmp_weight[bias_key], rank, N, 0))
            else:
                raise NotImplementedError(f"row-split proj '{proj}' carries a bias; TP post-reduce "
                                          "bias-add is not implemented")

    def linear_tp(self, mlir_gen, proj, input_op, weight_shape, out_shape, rank, with_bias=False):
        key = lambda base: self._dev_key(base, rank)
        loc_name = self._dev_key(proj, rank)
        if with_bias:
            bias_shape = [1] * (len(out_shape) - 1) + [out_shape[-1]]
            bias_op = mlir_gen.create_weight_op(key(proj + ".bias"),
                                                bias_shape,
                                                path=key(proj + ".bias"))
        else:
            bias_op = mlir_gen.none_op
        if self.quant_mode in ["gptq", "awq"]:
            bits = self.quant_bits
            group = self.q_group_size
            qweight_shape = [weight_shape[1], weight_shape[0] // (8 // bits)]
            scale_shape = [weight_shape[1], weight_shape[0] //
                           group] if group > 0 else [weight_shape[1], 1]
            qweight_op = mlir_gen.create_weight_op(key(proj + ".qweight"),
                                                   qweight_shape,
                                                   'UINT8',
                                                   path=key(proj + ".qweight"))
            scale_op = mlir_gen.create_weight_op(key(proj + ".scales"),
                                                 scale_shape,
                                                 path=key(proj + ".scales"))
            zp_op = mlir_gen.create_weight_op(key(proj + ".qzeros"),
                                              scale_shape,
                                              'UINT8',
                                              path=key(proj + ".qzeros"))
            return top.A16MatMulOp(mlir_gen.get_tensor_type(out_shape),
                                   input_op,
                                   qweight_op,
                                   scale_op,
                                   zp_op,
                                   bias_op,
                                   right_transpose=True,
                                   q_group_size=group,
                                   weight_bits=bits,
                                   loc=self.get_loc(loc_name, mlir_gen),
                                   ip=mlir_gen.insert_point).output
        else:
            weight_op = mlir_gen.create_weight_op(key(proj + ".weight"),
                                                  weight_shape,
                                                  path=key(proj + ".weight"))
            return top.MatMulOp(mlir_gen.get_tensor_type(out_shape),
                                input_op,
                                weight_op,
                                bias_op,
                                do_relu=False,
                                loc=self.get_loc(loc_name, mlir_gen),
                                ip=mlir_gen.insert_point).output

    def all_reduce(self, mlir_gen, in_op, shape, rank, name):
        return top.C2CAllReduceOp(
            mlir_gen.get_tensor_type(shape),
            in_op,
            in_op,
            reduce_method=1,  # SUM
            nranks=self.tp,
            rank=rank,
            sccl_algo=0,
            chip_map=list(range(self.tp)),
            loc=self.get_loc(name, mlir_gen),
            ip=mlir_gen.insert_point).output

    def _save_tp_dev_mlir(self, mlir_module, block_name: str, rank: int):
        os.makedirs(block_name, exist_ok=True)
        fname = f"{block_name}_dev{rank}"
        mlir_path = os.path.join(block_name, f"{fname}.mlir")
        with open(mlir_path, "w") as f:
            f.write(mlir_module.print_module())
        proc = subprocess.run(
            ["tpuc-opt", "--shape-infer", f"{fname}.mlir", "-o", f"{fname}_test.mlir"],
            cwd=block_name,
            capture_output=True,
            text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"shape-infer failed for {mlir_path}:\n"
                               f"stdout: {proc.stdout}\nstderr: {proc.stderr}")

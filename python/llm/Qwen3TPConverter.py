# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================
"""Qwen3 multi-chip Tensor-Parallel (TP) converter for bm1684x2.

Implements front-end tensor parallelism per QWEN3_TP_PLAN.md:

  * Attention: q/k/v_proj column-split (切 N), o_proj row-split (切 K) + C2CAllReduce
  * MLP:       gate/up_proj column-split, down_proj row-split (切 K) + C2CAllReduce
  * FAttention head count is divided per rank (q_head/N, kv_head/N)
  * RMSNorm / rotary weights are NOT split
  * Each block is emitted as N INDEPENDENT single-module top mlirs
    (block_{i}_dev{r}.mlir), one per rank, each already tensor-split and
    carrying its own C2CAllReduce{rank=r}.

Merging into one multi-submodule model is done by the converter itself
(LlmConverter._tp_merge_all): each device mlir is deployed independently through
model_deploy.py --final_only (single module, so no pass needs to be
submodule-aware), producing one final.mlir per rank; the N per-device finals are
then merged into one multi-submodule final.mlir (one device_id submodule per
rank) and codegen'd once via model_deploy.py --codegen_only.  The whole flow
relies only on the permanent C2C op infrastructure (commit 8f2843345); it does
NOT use the DevParallel auto-split pass.
"""

import numpy as np

from .LlmConverter import *  # noqa: F401,F403  (top, MLIRImporter, LlmType, ...)
from .LlmInfo import *  # noqa: F401,F403
from .TpMixin import TpMixin
from typing_extensions import override


class Qwen3TPConverter(TpMixin, LlmConverter):

    def __init__(self, args, config, loader=None):
        super().__init__(args, config, loader=loader)
        self.tp = self.num_device
        assert self.tp > 1, "Qwen3TPConverter requires num_device > 1"
        assert self.distribute_strategy == 'tp', "Qwen3TPConverter only supports tp strategy"
        assert self.llm_type == LlmType.QWEN3, \
            f"Qwen3TPConverter targets dense Qwen3, got {self.llm_type}"
        self._check_tp_constraints()

    # ------------------------------------------------------------------
    # constraint check (QWEN3_TP_PLAN.md §3) -- fail early with a clear msg
    # ------------------------------------------------------------------
    def _check_tp_constraints(self):
        N = self.tp
        assert self.num_attention_heads % N == 0, \
            f"num_attention_heads({self.num_attention_heads}) must be divisible by num_device({N})"
        assert self.num_key_value_heads % N == 0, \
            f"num_key_value_heads({self.num_key_value_heads}) must be divisible by num_device({N})"
        assert self.intermediate_size % N == 0, \
            f"intermediate_size({self.intermediate_size}) must be divisible by num_device({N})"
        q_dim = self.num_attention_heads * self.head_dim
        if self.quant_mode in ["gptq", "awq"] and self.q_group_size > 0:
            g = self.q_group_size
            # row-split (o/down) slices the K(=in) dim; every rank needs
            # in_r % group == 0  <=>  in % (N*group) == 0.  o_proj in=q_dim, down in=I.
            assert q_dim % (N * g) == 0, \
                (f"q_dim({q_dim}) must be divisible by num_device*q_group_size({N}*{g}) "
                 f"for o_proj row-split group alignment")
            assert self.intermediate_size % (N * g) == 0, \
                (f"intermediate_size({self.intermediate_size}) must be divisible by "
                 f"num_device*q_group_size({N}*{g}) for down_proj row-split group alignment")
        # per-rank dims
        self.nH_r = self.num_attention_heads // N
        self.nKV_r = self.num_key_value_heads // N
        self.I_r = self.intermediate_size // N
        self.q_dim_r = self.nH_r * self.head_dim
        self.kv_dim_r = self.nKV_r * self.head_dim

    # ==================================================================
    #  deploy: route the tensor-split blocks through the converter-side
    #  per-device -> merge -> codegen flow (LlmConverter._tp_merge_all)
    # ==================================================================
    @override
    def _is_tp_split_name(self, name):
        # Dense Qwen3: every transformer block (prefill / cache / prompt) is
        # tensor-split into per-device mlirs and merged by the converter.
        # Embedding / lm_head / heads stay single-device.
        return (self.distribute_strategy == "tp" and self.num_device > 1 and name.startswith(
            ("block_", "block_cache_", "block_prompt_")))

    # ==================================================================
    #  block generation (override)
    # ==================================================================
    @override
    def gen_block_mlir(self, idx: int):
        self._gen_tp_block(idx)

    def _gen_tp_block(self, idx: int):
        tqdm.write(f"generate TP block_{idx} mlir (tp={self.tp}) ...")
        w = self.model_info.weights
        TOP = f'{w[LlmList.LAYERS]}.{idx}.'
        paths = dict(
            input_ln=TOP + w[LlmList.INPUT_LN],
            q_proj=TOP + w[LlmList.Q_PROJ],
            q_norm=TOP + w[LlmList.Q_NORM],
            k_proj=TOP + w[LlmList.K_PROJ],
            k_norm=TOP + w[LlmList.K_NORM],
            v_proj=TOP + w[LlmList.V_PROJ],
            o_proj=TOP + w[LlmList.O_PROJ],
            post_attn_ln=TOP + w[LlmList.POST_ATTN_LN],
            mlp_gate=TOP + w[LlmList.MLP_GATE],
            mlp_up=TOP + w[LlmList.MLP_UP],
            mlp_down=TOP + w[LlmList.MLP_DOWN],
        )
        rotary_cos, rotary_sin = "rotary_cos", "rotary_sin"

        # ---- build the shared weight npz (sliced per rank) --------------
        weight_file = f"block_{idx}_top_weights.npz"
        weight_dict = {
            rotary_cos + ".weight": self.cos,
            rotary_sin + ".weight": self.sin,
        }
        self.save_small_attn_mask_weight(weight_dict)
        # non-split weights (shared by all ranks): norms
        self.set_common_weight(paths['input_ln'], weight_dict, self.rmsnorm_type)
        self.set_common_weight(paths['q_norm'], weight_dict, self.rmsnorm_type)
        self.set_common_weight(paths['k_norm'], weight_dict, self.rmsnorm_type)
        self.set_common_weight(paths['post_attn_ln'], weight_dict, self.rmsnorm_type)
        # NOTE: final norm is NOT folded here; with num_device>1 the parent emits it
        # in lm_head (see LlmConverter.gen_lm_head / do_norm logic).
        # split weights, per rank
        for r in range(self.tp):
            self._store_linear_tp(weight_dict, paths['q_proj'], 'col', r)
            self._store_linear_tp(weight_dict, paths['k_proj'], 'col', r)
            self._store_linear_tp(weight_dict, paths['v_proj'], 'col', r)
            self._store_linear_tp(weight_dict, paths['o_proj'], 'row', r)
            self._store_linear_tp(weight_dict, paths['mlp_gate'], 'col', r)
            self._store_linear_tp(weight_dict, paths['mlp_up'], 'col', r)
            self._store_linear_tp(weight_dict, paths['mlp_down'], 'row', r)
        self.weight_keys.extend(list(weight_dict.keys()))
        np.savez(weight_file, **weight_dict)

        for r in range(self.tp):
            m = self._gen_tp_block_per_dev(idx,
                                           r,
                                           paths,
                                           rotary_cos,
                                           rotary_sin,
                                           weight_file,
                                           is_decode=False)
            self._save_tp_dev_mlir(m, f"block_{idx}", r)
            mc = self._gen_tp_block_per_dev(idx,
                                            r,
                                            paths,
                                            rotary_cos,
                                            rotary_sin,
                                            weight_file,
                                            is_decode=True)
            self._save_tp_dev_mlir(mc, f"block_cache_{idx}", r)

    def _gen_tp_block_per_dev(self, idx, rank, paths, rotary_cos, rotary_sin, weight_file,
                              is_decode):
        """Build a single-device (rank) block as an independent single-module
        MLIRImporter and return it.

        Structure mirrors LlmConverter.gen_block_by_length / gen_block_cache but
        every proj is sliced and two C2CAllReduce(SUM) are inserted before the
        residual adds.  The module name encodes the rank (block_{idx}_dev{r}).
        """
        r = rank
        TOP = f'{self.model_info.weights[LlmList.LAYERS]}.{idx}.'
        q_dim_r, kv_dim_r = self.q_dim_r, self.kv_dim_r
        H, hd = self.hidden_size, self.head_dim

        if not is_decode:
            input_len = self.max_input_length
            name = f"block_{idx}_dev{r}"
            input_shape = [1, input_len, H]
            id_shape = list(self.position_shape)
            id_shape[-1] = input_len
            q_shape = [1, input_len, self.nH_r, hd]
            kv_shape = [1, input_len, self.nKV_r, hd]
            mask_shape = [1, 1, input_len, input_len]
            input_shapes = ([input_shape, id_shape]
                            if self.use_small_mask() else [input_shape, id_shape, mask_shape])
            input_types = (["F32", "INT32"] if self.use_small_mask() else ["F32", "INT32", "F32"])
            out_shapes = [input_shape, kv_shape, kv_shape]
        else:
            input_len = 1
            name = f"block_cache_{idx}_dev{r}"
            input_shape = [self.batch, 1, H]
            id_shape = list(self.position_shape)
            id_shape[-1] = 1
            if self.use_insert:
                id_shape[0] = self.batch
            mask_len = self.seq_length if self.use_insert else self.seq_length + 1
            mask_shape = [self.batch, 1, 1, mask_len]
            history_shape = [self.batch, self.seq_length, self.nKV_r, hd]
            q_shape = [self.batch, 1, self.nH_r, hd]
            kv_shape = [self.batch, 1, self.nKV_r, hd]
            out_shapes = [input_shape] if self.use_insert else [input_shape, kv_shape, kv_shape]
            input_shapes = [input_shape, id_shape, mask_shape, history_shape, history_shape]
            input_types = ["F32", "INT32", "F32", "F32", "F32"]

        m = MLIRImporter(input_shapes,
                         out_shapes,
                         name,
                         self.platform,
                         input_types,
                         weight_file=f"../{weight_file}")
        T = m.get_tensor_type
        L = lambda n: self.get_loc(n, m)
        ip = m.insert_point

        in0 = m.create_input_op(L("input_states"), 0)
        in1 = m.create_input_op(L("position_ids"), 1)
        if not is_decode:
            in2 = m.create_input_op(L("attention_mask"), 2) if not self.use_small_mask() else None
        else:
            in2 = m.create_input_op(L("attention_mask"), 2)
            in3 = m.create_input_op(L("history_k"), 3)
            in4 = m.create_input_op(L("history_v"), 4)
        return_ops = []

        ln = self.rms_norm(m, in0, paths['input_ln'])

        # q/k/v proj (column split)
        q = self.linear_tp(m, paths['q_proj'], ln, [H, q_dim_r], [1, input_len, q_dim_r], r)
        k = self.linear_tp(m, paths['k_proj'], ln, [H, kv_dim_r], [1, input_len, kv_dim_r], r)
        v = self.linear_tp(m, paths['v_proj'], ln, [H, kv_dim_r], [1, input_len, kv_dim_r], r)
        q = top.ReshapeOp(T(q_shape),
                          q,
                          shape=[1, -1, self.nH_r, hd],
                          loc=L(self._dev_key(paths['q_proj'], r) + ".reshape"),
                          ip=ip).output
        k = top.ReshapeOp(T(kv_shape),
                          k,
                          shape=[1, -1, self.nKV_r, hd],
                          loc=L(self._dev_key(paths['k_proj'], r) + ".reshape"),
                          ip=ip).output
        v = top.ReshapeOp(T(kv_shape), v, shape=[1, -1, self.nKV_r, hd], loc=L("v_cache"),
                          ip=ip).output
        # q_norm / k_norm act on head_dim -> NOT split (shared weight)
        q = self.rms_norm(m, q, paths['q_norm'])
        k = self.rms_norm(m, k, paths['k_norm'])
        # rotary
        q, k = self.apply_rotary_pos(m, in1, q, k, rotary_cos, rotary_sin)

        if is_decode:
            if not self.use_insert:
                return_ops += [k, v]
                k = top.ConcatOp(T([1, self.seq_length + 1, self.nKV_r, hd]), [in3, k],
                                 axis=1,
                                 only_merge=True,
                                 loc=L(paths['k_proj'] + ".concat"),
                                 ip=ip).output
                v = top.ConcatOp(T([1, self.seq_length + 1, self.nKV_r, hd]), [in4, v],
                                 axis=1,
                                 only_merge=True,
                                 loc=L(paths['v_proj'] + ".concat"),
                                 ip=ip).output
            else:
                k = top.InsertOp(T([self.batch, self.seq_length, self.nKV_r, hd]),
                                 in3,
                                 rhs=k,
                                 axis=1,
                                 offset=self.seq_length - 1,
                                 loc=L(paths['k_proj'] + ".insert"),
                                 ip=ip).output
                v = top.InsertOp(T([self.batch, self.seq_length, self.nKV_r, hd]),
                                 in4,
                                 rhs=v,
                                 axis=1,
                                 offset=self.seq_length - 1,
                                 loc=L(paths['v_proj'] + ".insert"),
                                 ip=ip).output
            self.create_decode_mask_placeholder(m)
            fa = top.FAttentionOp(T([self.batch, 1, q_dim_r]),
                                  q,
                                  k,
                                  v,
                                  in2,
                                  m.none_op,
                                  scale=hd**-0.5,
                                  batch=self.batch,
                                  q_head=self.nH_r,
                                  kv_head=self.nKV_r,
                                  dim=hd,
                                  mq=1,
                                  mk=mask_len,
                                  keep_dims=False,
                                  loc=L(TOP + "fattention"),
                                  ip=ip).output
        else:
            return_ops += [k, v]
            mask_op, mask_size = self.get_fattention_mask_op(m, in2)
            fa = top.FAttentionOp(T([1, input_len, q_dim_r]),
                                  q,
                                  k,
                                  v,
                                  mask_op,
                                  m.none_op,
                                  scale=hd**-0.5,
                                  batch=1,
                                  q_head=self.nH_r,
                                  kv_head=self.nKV_r,
                                  dim=hd,
                                  mq=input_len,
                                  mk=input_len,
                                  keep_dims=False,
                                  mask_size=mask_size,
                                  loc=L(TOP + "fattention"),
                                  ip=ip).output

        # o_proj (row split) -> partial sum -> AllReduce -> residual
        o = self.linear_tp(m, paths['o_proj'], fa, [q_dim_r, H], input_shape, r)
        o = self.all_reduce(m, o, input_shape, r, self._dev_key(paths['o_proj'], r) + ".all_reduce")
        o = top.AddOp(T(input_shape), [in0, o], loc=L(paths['o_proj'] + ".add"), ip=ip).output

        # ---- MLP ----
        ln2 = self.rms_norm(m, o, paths['post_attn_ln'])
        gate = self.linear_tp(m, paths['mlp_gate'], ln2, [H, self.I_r], [1, input_len, self.I_r], r)
        act = self.activate(m, gate, self.hidden_act, self._dev_key(paths['mlp_gate'], r))
        up = self.linear_tp(m, paths['mlp_up'], ln2, [H, self.I_r], [1, input_len, self.I_r], r)
        mul = top.MulOp(T([1, input_len, self.I_r]), [act, up],
                        loc=L(self._dev_key(paths['mlp_up'], r) + ".mul"),
                        ip=ip).output
        down = self.linear_tp(m, paths['mlp_down'], mul, [self.I_r, H], input_shape, r)
        down = self.all_reduce(m, down, input_shape, r,
                               self._dev_key(paths['mlp_down'], r) + ".all_reduce")
        last_name = "output_states"
        out = top.AddOp(T(input_shape), [o, down], loc=L(last_name), ip=ip).output

        m.create_return_op([out] + return_ops)
        return m

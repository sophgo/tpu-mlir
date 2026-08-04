# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================
"""Qwen3.5 multi-chip Tensor-Parallel (TP) converter for bm1684x2.

Both ``full_attention`` and ``linear_attention`` (Gated DeltaNet) blocks are
tensor-split. MoE layers (full or linear) raise NotImplementedError.

Splitting logic (Megatron column->row), shared helpers live in ``TpMixin``:

  * full attention: q(+gate)/k/v col-split, o_proj row-split + C2CAllReduce;
    FAttention heads are per-rank (q_head=nH_r, kv_head=nKV_r).
  * linear attention: head-split on ``num_k_heads`` / ``num_v_heads``; fused
    ``in_proj_qkv`` / ``conv1d`` use a 3-way gather (not a plain /N of
    conv_dim); ``out_proj`` row-split + C2CAllReduce. Chunk/Recurrent
    GatedDeltaRule attrs use nK_r / nV_r. Persistent conv/recurrent states
    are sharded per rank (io_alone / same_addr preserved on cache deploy).
  * MLP (dense): gate/up col-split, down row-split + C2CAllReduce.
  * RMSNorm / rotary(mrope) / linear_norm / chunk masks are NOT split.

Each block is emitted as N independent single-module top mlirs
(``block_{i}_dev{r}.mlir`` etc.). Merging is done by
``LlmConverter._tp_merge_all`` (per-device ``--final_only`` -> merge finals ->
``--codegen_only``).
"""

import logging
import re

import numpy as np

from .Qwen3_5Converter import Qwen3_5Converter
from .LlmConverter import *  # noqa: F401,F403  (top, MLIRImporter, LlmType, StringAttr, tqdm, ...)
from .LlmInfo import *  # noqa: F401,F403
from .TpMixin import TpMixin
from typing_extensions import override

logger = logging.getLogger(__name__)


class Qwen3_5TPConverter(TpMixin, Qwen3_5Converter):

    def __init__(self, args, config, loader=None):
        super().__init__(args, config, loader=loader)
        self.tp = self.num_device
        assert self.tp > 1, "Qwen3_5TPConverter requires num_device > 1"
        assert self.distribute_strategy == 'tp', \
            "Qwen3_5TPConverter only supports the tp strategy"
        assert self.llm_type in [LlmType.QWEN3_5, LlmType.QWEN3_5_MOE], \
            f"Qwen3_5TPConverter targets qwen3_5, got {self.llm_type}"
        assert not self.do_lora, "TP + LoRA is not supported yet"
        # bm1684x2 defaults to non-fused MLP
        assert not self.fused_mlp, \
            "Qwen3_5TPConverter expects non-fused MLP (bm1684x2 default)"
        if self.quant_mode not in (None, "gptq", "awq"):
            raise NotImplementedError(
                f"TP split for quant_mode={self.quant_mode} is not supported yet "
                "(only bf16/f16 and gptq/awq)")
        self._check_tp_constraints()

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
            # in_r % group == 0  <=>  in % (N*group) == 0.
            assert q_dim % (N * g) == 0, \
                (f"q_dim({q_dim}) must be divisible by num_device*q_group_size({N}*{g}) "
                 f"for o_proj row-split group alignment")
            assert self.intermediate_size % (N * g) == 0, \
                (f"intermediate_size({self.intermediate_size}) must be divisible by "
                 f"num_device*q_group_size({N}*{g}) for down_proj row-split group alignment")
        # per-rank dims (full attention)
        self.nH_r = self.num_attention_heads // N
        self.nKV_r = self.num_key_value_heads // N
        self.I_r = self.intermediate_size // N
        self.q_dim_r = self.nH_r * self.head_dim
        self.kv_dim_r = self.nKV_r * self.head_dim
        if self.num_core > 1 and self.nH_r % self.num_core != 0:
            logger.warning(
                "nH_r(%d) is not divisible by num_core(%d); "
                "on-chip multi-core head split may be unbalanced under TP", self.nH_r,
                self.num_core)

        # linear attention (Gated DeltaNet) dims
        llm_config = self.llm_config
        if getattr(llm_config, "linear_num_key_heads", None) is not None:
            self.lin_nK = llm_config.linear_num_key_heads
            self.lin_nV = llm_config.linear_num_value_heads
            self.lin_d = llm_config.linear_key_head_dim
            assert llm_config.linear_key_head_dim == llm_config.linear_value_head_dim, \
                "linear attention with different key/value head dim is not supported"
            self.lin_conv_k = llm_config.linear_conv_kernel_dim
            assert self.lin_nK % N == 0, \
                f"linear_num_key_heads({self.lin_nK}) must be divisible by num_device({N})"
            assert self.lin_nV % N == 0, \
                f"linear_num_value_heads({self.lin_nV}) must be divisible by num_device({N})"
            self.lin_nK_r = self.lin_nK // N
            self.lin_nV_r = self.lin_nV // N
            self.key_dim = self.lin_nK * self.lin_d
            self.value_dim = self.lin_nV * self.lin_d
            self.conv_dim = self.key_dim * 2 + self.value_dim
            self.key_dim_r = self.lin_nK_r * self.lin_d
            self.value_dim_r = self.lin_nV_r * self.lin_d
            self.conv_dim_r = self.key_dim_r * 2 + self.value_dim_r
            self.lin_scale = 1.0 / (self.lin_d**0.5)
            if self.quant_mode in ["gptq", "awq"] and self.q_group_size > 0:
                g = self.q_group_size
                assert self.value_dim % (N * g) == 0, \
                    (f"value_dim({self.value_dim}) must be divisible by "
                     f"num_device*q_group_size({N}*{g}) for out_proj row-split "
                     f"group alignment")
            if self.num_core > 1 and self.lin_nV_r % self.num_core != 0:
                logger.warning(
                    "lin_nV_r(%d) is not divisible by num_core(%d); "
                    "on-chip multi-core head split may be unbalanced under TP", self.lin_nV_r,
                    self.num_core)

    # ==================================================================
    #  per-rank rotary (mrope) -- head-count aware version
    # ==================================================================
    def _apply_rotary_pos_tp(self, m, pos_op, q_op, k_op, nH, nKV, rotary_cos, rotary_sin):
        """Same as Qwen3_5Converter.apply_rotary_pos but with per-rank head
        counts (nH/nKV).  self.mrope() is head-independent so it is reused."""
        T = m.get_tensor_type
        L = lambda n: self.get_loc(n, m)
        ip = m.insert_point
        q_shape = list(q_op.type.shape)
        k_shape = list(k_op.type.shape)
        seqlen = q_shape[1]
        cos_op = self.mrope(m, pos_op, rotary_cos)
        sin_op = self.mrope(m, pos_op, rotary_sin)
        mrope_dim = sum(self.mrope_section) * 2
        pass_dim = q_shape[-1] - mrope_dim
        # ---- q ----
        q_rot_shape = [1, seqlen, nH, mrope_dim]
        q_pass_shape = [1, seqlen, nH, pass_dim]
        q_rot = top.SliceOp(T(q_rot_shape),
                            q_op,
                            m.none_op,
                            m.none_op,
                            m.none_op,
                            offset=[0, 0, 0, 0],
                            steps=[1, 1, 1, 1],
                            ends=q_rot_shape,
                            loc=L("q_proj.slice"),
                            ip=ip).output
        q_pass = top.SliceOp(T(q_pass_shape),
                             q_op,
                             m.none_op,
                             m.none_op,
                             m.none_op,
                             offset=[0, 0, 0, mrope_dim],
                             steps=[1, 1, 1, 1],
                             ends=q_shape,
                             loc=L("q_proj.slice2"),
                             ip=ip).output
        q_embed = top.RopeOp(T(q_rot_shape),
                             q_rot,
                             sin_op,
                             cos_op,
                             rope_mode=StringAttr.get("contiguous_halves"),
                             loc=L("q_proj.rope"),
                             ip=ip).output
        q_op = top.ConcatOp(T(q_shape), [q_embed, q_pass], axis=3, loc=L("q_proj"), ip=ip).output
        # ---- k ----
        k_rot_shape = [1, seqlen, nKV, mrope_dim]
        k_pass_shape = [1, seqlen, nKV, pass_dim]
        k_rot = top.SliceOp(T(k_rot_shape),
                            k_op,
                            m.none_op,
                            m.none_op,
                            m.none_op,
                            offset=[0, 0, 0, 0],
                            steps=[1, 1, 1, 1],
                            ends=k_rot_shape,
                            loc=L("k_proj.slice"),
                            ip=ip).output
        k_pass = top.SliceOp(T(k_pass_shape),
                             k_op,
                             m.none_op,
                             m.none_op,
                             m.none_op,
                             offset=[0, 0, 0, mrope_dim],
                             steps=[1, 1, 1, 1],
                             ends=k_shape,
                             loc=L("k_proj.slice2"),
                             ip=ip).output
        k_embed = top.RopeOp(T(k_rot_shape),
                             k_rot,
                             sin_op,
                             cos_op,
                             rope_mode=StringAttr.get("contiguous_halves"),
                             loc=L("k_proj.rope"),
                             ip=ip).output
        k_op = top.ConcatOp(T(k_shape), [k_embed, k_pass], axis=3, loc=L("k_cache"), ip=ip).output
        return q_op, k_op

    # ==================================================================
    #  dispatch overrides
    # ==================================================================
    @override
    def gen_block_mlir(self, idx: int):
        layer_type = self.llm_config.layer_types[idx]
        if layer_type == "full_attention":
            self._gen_tp_full_attn_block(idx)
        elif layer_type == "linear_attention":
            self._gen_tp_linear_attn_block(idx)
        else:
            raise ValueError(f"Unsupported layer type {layer_type} at index {idx}")

    def _is_tp_block_name(self, name: str) -> bool:
        """Any transformer block that is tensor-split under TP (both
        full_attention and linear_attention). MoE-linear is still raised as
        NotImplemented inside the block generator, not here."""
        m = re.fullmatch(r'(?:block|block_cache|block_prompt)_(\d+)', name)
        if not m:
            return False
        idx = int(m.group(1))
        return self.llm_config.layer_types[idx] in ("full_attention", "linear_attention")

    @override
    def _deploy_num_device(self, name: str) -> int:
        if self.distribute_strategy == "tp" and self.num_device > 1:
            if self._is_tp_block_name(name):
                return self.num_device
            return 1
        return self.num_device

    @override
    def _is_tp_split_name(self, name):
        return (self.distribute_strategy == "tp" and self.num_device > 1
                and self._is_tp_block_name(name))

    # ==================================================================
    #  full-attention block generation (per-device tensor split)
    # ==================================================================
    def _gen_tp_full_attn_block(self, idx: int):
        tqdm.write(f"generate TP full-attn block_{idx} (tp={self.tp}) ...")
        w = self.model_info.weights
        TOP = f'{w[LlmList.LAYERS]}.{idx}.'

        is_moe = (self.llm_type == LlmType.QWEN3_5_MOE
                  and idx not in getattr(self, 'mlp_only_layers', [])
                  and getattr(self, 'num_experts', 1) > 0
                  and (idx + 1) % getattr(self, 'decoder_sparse_step', 1) == 0)
        if is_moe:
            raise NotImplementedError(
                f"TP split for a MoE full-attention layer ({idx}) is not supported yet; "
                "step 1 handles dense full-attention blocks only")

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
        # non-split (shared) weights: the four RMSNorms (zero-centered for Qwen3.5)
        self.set_common_weight(paths['input_ln'], weight_dict, self.rmsnorm_type)
        self.set_common_weight(paths['q_norm'], weight_dict, self.rmsnorm_type)
        self.set_common_weight(paths['k_norm'], weight_dict, self.rmsnorm_type)
        self.set_common_weight(paths['post_attn_ln'], weight_dict, self.rmsnorm_type)
        # NOTE: with num_device > 1 the final norm is emitted in lm_head (parent),
        # so it is NOT folded into the last block here.
        # split weights, per rank
        for r in range(self.tp):
            self._store_linear_tp(weight_dict, paths['q_proj'], 'col', r)
            self._store_linear_tp(weight_dict, paths['k_proj'], 'col', r)
            self._store_linear_tp(weight_dict, paths['v_proj'], 'col', r)
            self._store_linear_tp(weight_dict, paths['o_proj'], 'row', r)
            self._store_linear_tp(weight_dict, paths['mlp_gate'], 'col', r)
            self._store_linear_tp(weight_dict, paths['mlp_up'], 'col', r)
            self._store_linear_tp(weight_dict, paths['mlp_down'], 'row', r)
        if self.extern_block_weights:
            weight_dict.update(self.extern_block_weights)  # mrope_interleave_idx
        self.weight_keys.extend(list(weight_dict.keys()))
        np.savez(weight_file, **weight_dict)

        # ---- one INDEPENDENT single-module top.mlir per rank ----
        for r in range(self.tp):
            if self.use_block_with_kv:
                m = self._build_prefill_dev(idx,
                                            r,
                                            f"block_{idx}_dev{r}",
                                            paths,
                                            rotary_cos,
                                            rotary_sin,
                                            weight_file,
                                            with_history=True)
                self._save_tp_dev_mlir(m, f"block_{idx}", r)
                mp = self._build_prefill_dev(idx,
                                             r,
                                             f"block_prompt_{idx}_dev{r}",
                                             paths,
                                             rotary_cos,
                                             rotary_sin,
                                             weight_file,
                                             with_history=False)
                self._save_tp_dev_mlir(mp, f"block_prompt_{idx}", r)
            else:
                m = self._build_prefill_dev(idx,
                                            r,
                                            f"block_{idx}_dev{r}",
                                            paths,
                                            rotary_cos,
                                            rotary_sin,
                                            weight_file,
                                            with_history=False)
                self._save_tp_dev_mlir(m, f"block_{idx}", r)
            mc = self._build_decode_dev(idx, r, f"block_cache_{idx}_dev{r}", paths, rotary_cos,
                                        rotary_sin, weight_file)
            self._save_tp_dev_mlir(mc, f"block_cache_{idx}", r)

    # ------------------------------------------------------------------
    #  dense MLP (column gate/up -> row down) + AllReduce #2
    # ------------------------------------------------------------------
    def _gen_mlp_tp(self, m, input_shape, in_op, rank, paths, idx):
        r = rank
        T = m.get_tensor_type
        L = lambda n: self.get_loc(n, m)
        ip = m.insert_point
        H, I_r = self.hidden_size, self.I_r
        batch, length = input_shape[0], input_shape[1]

        ln2 = self.rms_norm(m, in_op, paths['post_attn_ln'])
        gate = self.linear_tp(m, paths['mlp_gate'], ln2, [H, I_r], [batch, length, I_r], r)
        act = self.activate(m, gate, self.hidden_act, self._dev_key(paths['mlp_gate'], r))
        up = self.linear_tp(m, paths['mlp_up'], ln2, [H, I_r], [batch, length, I_r], r)
        mul = top.MulOp(T([batch, length, I_r]), [act, up],
                        loc=L(self._dev_key(paths['mlp_up'], r) + ".mul"),
                        ip=ip).output
        down = self.linear_tp(m, paths['mlp_down'], mul, [I_r, H], input_shape, r)
        down = self.all_reduce(m, down, input_shape, r,
                               self._dev_key(paths['mlp_down'], r) + ".all_reduce")
        # match parent naming: last layer's block output is named after mlp_down
        # (final norm lives in lm_head when num_device > 1).
        out_name = "output_states" if idx != self.num_layers - 1 else f"{paths['mlp_down']}.add"
        out = top.AddOp(T(input_shape), [in_op, down], loc=L(out_name), ip=ip).output
        return out

    # ------------------------------------------------------------------
    #  prefill block (NORMAL / SHARE_PROMPT / WITH_HISTORY), per device
    # ------------------------------------------------------------------
    def _build_prefill_dev(self, idx, rank, name, paths, rotary_cos, rotary_sin, weight_file,
                           with_history):
        r = rank
        H, hd = self.hidden_size, self.head_dim
        nH_r, nKV_r = self.nH_r, self.nKV_r
        q_dim_r, kv_dim_r = self.q_dim_r, self.kv_dim_r
        TOP = f'{self.model_info.weights[LlmList.LAYERS]}.{idx}.'
        input_len = self.max_input_length

        input_shape = [1, input_len, H]
        id_shape = list(self.position_shape)
        id_shape[-1] = input_len
        q_shape = [1, input_len, nH_r, hd]
        kv_shape = [1, input_len, nKV_r, hd]
        max_kv_len = input_len if not with_history else self.max_prefill_kv_length + input_len
        mask_shape = [1, 1, input_len, max_kv_len]
        small = self.use_small_mask()
        input_shapes = [input_shape, id_shape] if small else [input_shape, id_shape, mask_shape]
        input_types = ["F32", "INT32"] if small else ["F32", "INT32", "F32"]
        if with_history:
            history_shape = [1, self.max_prefill_kv_length, nKV_r, hd]
            input_shapes.append(history_shape)  # k cache
            input_shapes.append(history_shape)  # v cache
            input_types.append("F32")
            input_types.append("F32")

        m = MLIRImporter(input_shapes, [input_shape, kv_shape, kv_shape],
                         name,
                         self.platform,
                         input_types,
                         lora_rank=self.lora_rank,
                         weight_file=f"../{weight_file}")
        T = m.get_tensor_type
        L = lambda n: self.get_loc(n, m)
        ip = m.insert_point

        in0 = m.create_input_op(L("input_states"), 0)
        in1 = m.create_input_op(L("position_ids"), 1)
        in2 = m.create_input_op(L("attention_mask"), 2) if not small else None
        if with_history:
            base = 3 if not small else 2
            in3 = m.create_input_op(L("k_cache"), base)
            in4 = m.create_input_op(L("v_cache"), base + 1)
        return_ops = []

        ln = self.rms_norm(m, in0, paths['input_ln'])

        # fused q_proj (q + output gate), column split by heads
        q_gate = self.linear_tp(m, paths['q_proj'], ln, [H, q_dim_r * 2],
                                [1, input_len, q_dim_r * 2], r)
        q_gate = top.ReshapeOp(T([1, input_len, nH_r, 2 * hd]),
                               q_gate,
                               shape=[1, -1, nH_r, 2 * hd],
                               loc=L(self._dev_key(paths['q_proj'], r) + ".reshape"),
                               ip=ip).output
        q = top.SliceOp(T(q_shape),
                        q_gate,
                        m.none_op,
                        m.none_op,
                        m.none_op,
                        offset=[0, 0, 0, 0],
                        steps=[1, 1, 1, 1],
                        ends=[1, input_len, nH_r, hd],
                        loc=L(self._dev_key(paths['q_proj'], r) + ".q_slice"),
                        ip=ip).output
        gate = top.SliceOp(T(q_shape),
                           q_gate,
                           m.none_op,
                           m.none_op,
                           m.none_op,
                           offset=[0, 0, 0, hd],
                           steps=[1, 1, 1, 1],
                           ends=[1, input_len, nH_r, 2 * hd],
                           loc=L(self._dev_key(paths['q_proj'], r) + ".gate_slice"),
                           ip=ip).output
        gate = top.SigmoidOp(T(q_shape),
                             gate,
                             loc=L(self._dev_key(paths['mlp_gate'], r) + ".gate_sigmoid"),
                             ip=ip).output

        # k / v proj (column split)
        k = self.linear_tp(m, paths['k_proj'], ln, [H, kv_dim_r], [1, input_len, kv_dim_r], r)
        v = self.linear_tp(m, paths['v_proj'], ln, [H, kv_dim_r], [1, input_len, kv_dim_r], r)
        k = top.ReshapeOp(T(kv_shape),
                          k,
                          shape=[1, -1, nKV_r, hd],
                          loc=L(self._dev_key(paths['k_proj'], r) + ".reshape"),
                          ip=ip).output
        v = top.ReshapeOp(T(kv_shape), v, shape=[1, -1, nKV_r, hd], loc=L("v_cache"), ip=ip).output
        q = self.rms_norm(m, q, paths['q_norm'])
        k = self.rms_norm(m, k, paths['k_norm'])
        q, k = self._apply_rotary_pos_tp(m, in1, q, k, nH_r, nKV_r, rotary_cos, rotary_sin)
        return_ops.append(k)
        return_ops.append(v)

        if with_history:
            k = top.ConcatOp(T([1, max_kv_len, nKV_r, hd]), [in3, k],
                             axis=1,
                             only_merge=True,
                             loc=L(paths['k_proj'] + ".concat"),
                             ip=ip).output
            v = top.ConcatOp(T([1, max_kv_len, nKV_r, hd]), [in4, v],
                             axis=1,
                             only_merge=True,
                             loc=L(paths['v_proj'] + ".concat"),
                             ip=ip).output
        mask_op, mask_size = self.get_fattention_mask_op(m, in2)
        fa = top.FAttentionOp(T([1, input_len, q_dim_r]),
                              q,
                              k,
                              v,
                              mask_op,
                              m.none_op,
                              scale=hd**-0.5,
                              batch=1,
                              q_head=nH_r,
                              kv_head=nKV_r,
                              dim=hd,
                              mq=input_len,
                              mk=input_len,
                              keep_dims=False,
                              mask_size=mask_size,
                              loc=L(TOP + "fattention"),
                              ip=ip).output
        gate = top.ReshapeOp(T([1, input_len, q_dim_r]),
                             gate,
                             shape=[1, -1, q_dim_r],
                             loc=L(self._dev_key(paths['mlp_gate'], r) + ".gate_reshape"),
                             ip=ip).output
        fa = top.MulOp(T([1, input_len, q_dim_r]), [fa, gate],
                       loc=L(self._dev_key(paths['mlp_gate'], r) + ".gate_mul"),
                       ip=ip).output

        # o_proj (row split) -> partial sum -> AllReduce #1 -> residual
        o = self.linear_tp(m, paths['o_proj'], fa, [q_dim_r, H], input_shape, r)
        o = self.all_reduce(m, o, input_shape, r, self._dev_key(paths['o_proj'], r) + ".all_reduce")
        o = top.AddOp(T(input_shape), [in0, o], loc=L(paths['o_proj'] + ".add"), ip=ip).output

        out = self._gen_mlp_tp(m, input_shape, o, r, paths, idx)
        m.create_return_op([out] + return_ops)
        return m

    # ------------------------------------------------------------------
    #  decode block (cache), per device
    # ------------------------------------------------------------------
    def _build_decode_dev(self, idx, rank, name, paths, rotary_cos, rotary_sin, weight_file):
        r = rank
        H, hd = self.hidden_size, self.head_dim
        nH_r, nKV_r = self.nH_r, self.nKV_r
        q_dim_r, kv_dim_r = self.q_dim_r, self.kv_dim_r
        TOP = f'{self.model_info.weights[LlmList.LAYERS]}.{idx}.'
        batch = self.batch

        input_shape = [batch, 1, H]
        id_shape = list(self.position_shape)
        mask_len = self.seq_length if self.use_insert else self.seq_length + 1
        if self.use_insert:
            id_shape[0] = batch
        id_shape[-1] = 1
        mask_shape = [batch, 1, 1, mask_len]
        history_shape = [batch, self.seq_length, nKV_r, hd]
        kv_shape = [batch, 1, nKV_r, hd]
        out_shapes = [input_shape] if self.use_insert else [input_shape, kv_shape, kv_shape]

        m = MLIRImporter([input_shape, id_shape, mask_shape, history_shape, history_shape],
                         out_shapes,
                         name,
                         self.platform, ["F32", "INT32", "F32", "F32", "F32"],
                         lora_rank=self.lora_rank,
                         weight_file=f"../{weight_file}")
        T = m.get_tensor_type
        L = lambda n: self.get_loc(n, m)
        ip = m.insert_point

        in0 = m.create_input_op(L("input_states"), 0)
        in1 = m.create_input_op(L("position_ids"), 1)
        in2 = m.create_input_op(L("attention_mask"), 2)
        in3 = m.create_input_op(L("history_k"), 3)
        in4 = m.create_input_op(L("history_v"), 4)
        return_ops = []

        ln = self.rms_norm(m, in0, paths['input_ln'])

        q_gate = self.linear_tp(m, paths['q_proj'], ln, [H, q_dim_r * 2], [batch, 1, q_dim_r * 2],
                                r)
        q_gate = top.ReshapeOp(T([1, 1, nH_r, 2 * hd]),
                               q_gate,
                               shape=[1, -1, nH_r, 2 * hd],
                               loc=L(self._dev_key(paths['q_proj'], r) + ".reshape"),
                               ip=ip).output
        q = top.SliceOp(T([batch, 1, nH_r, hd]),
                        q_gate,
                        m.none_op,
                        m.none_op,
                        m.none_op,
                        offset=[0, 0, 0, 0],
                        steps=[1, 1, 1, 1],
                        ends=[batch, 1, nH_r, hd],
                        loc=L(self._dev_key(paths['q_proj'], r) + ".q_slice"),
                        ip=ip).output
        gate = top.SliceOp(T([batch, 1, nH_r, hd]),
                           q_gate,
                           m.none_op,
                           m.none_op,
                           m.none_op,
                           offset=[0, 0, 0, hd],
                           steps=[1, 1, 1, 1],
                           ends=[batch, 1, nH_r, 2 * hd],
                           loc=L(self._dev_key(paths['q_proj'], r) + ".gate_slice"),
                           ip=ip).output
        gate = top.SigmoidOp(T([batch, 1, nH_r, hd]),
                             gate,
                             loc=L(self._dev_key(paths['mlp_gate'], r) + ".gate_sigmoid"),
                             ip=ip).output

        k = self.linear_tp(m, paths['k_proj'], ln, [H, kv_dim_r], [batch, 1, kv_dim_r], r)
        v = self.linear_tp(m, paths['v_proj'], ln, [H, kv_dim_r], [batch, 1, kv_dim_r], r)
        k = top.ReshapeOp(T(kv_shape),
                          k,
                          loc=L(self._dev_key(paths['k_proj'], r) + ".reshape"),
                          ip=ip).output
        v = top.ReshapeOp(T(kv_shape), v, loc=L("v_cache"), ip=ip).output
        q = self.rms_norm(m, q, paths['q_norm'])
        k = self.rms_norm(m, k, paths['k_norm'])
        q, k = self._apply_rotary_pos_tp(m, in1, q, k, nH_r, nKV_r, rotary_cos, rotary_sin)

        if not self.use_insert:
            return_ops.append(k)
            return_ops.append(v)
            k = top.ConcatOp(T([1, self.seq_length + 1, nKV_r, hd]), [in3, k],
                             axis=1,
                             only_merge=True,
                             loc=L(paths['k_proj'] + ".concat"),
                             ip=ip).output
            v = top.ConcatOp(T([1, self.seq_length + 1, nKV_r, hd]), [in4, v],
                             axis=1,
                             only_merge=True,
                             loc=L(paths['v_proj'] + ".concat"),
                             ip=ip).output
        else:
            k = top.InsertOp(T([batch, self.seq_length, nKV_r, hd]),
                             in3,
                             rhs=k,
                             axis=1,
                             offset=self.seq_length - 1,
                             loc=L(paths['k_proj'] + ".insert"),
                             ip=ip).output
            v = top.InsertOp(T([batch, self.seq_length, nKV_r, hd]),
                             in4,
                             rhs=v,
                             axis=1,
                             offset=self.seq_length - 1,
                             loc=L(paths['v_proj'] + ".insert"),
                             ip=ip).output
        self.create_decode_mask_placeholder(m)
        fa = top.FAttentionOp(T([batch, 1, q_dim_r]),
                              q,
                              k,
                              v,
                              in2,
                              m.none_op,
                              scale=hd**-0.5,
                              batch=batch,
                              q_head=nH_r,
                              kv_head=nKV_r,
                              dim=hd,
                              mq=1,
                              mk=mask_len,
                              keep_dims=False,
                              loc=L(TOP + "fattention"),
                              ip=ip).output
        gate = top.ReshapeOp(T([batch, 1, q_dim_r]),
                             gate,
                             shape=[batch, 1, q_dim_r],
                             loc=L(self._dev_key(paths['mlp_gate'], r) + ".gate_reshape"),
                             ip=ip).output
        fa = top.MulOp(T([batch, 1, q_dim_r]), [fa, gate],
                       loc=L(self._dev_key(paths['mlp_gate'], r) + ".gate_mul"),
                       ip=ip).output

        o = self.linear_tp(m, paths['o_proj'], fa, [q_dim_r, H], input_shape, r)
        o = self.all_reduce(m, o, input_shape, r, self._dev_key(paths['o_proj'], r) + ".all_reduce")
        o = top.AddOp(T(input_shape), [in0, o], loc=L(paths['o_proj'] + ".add"), ip=ip).output

        out = self._gen_mlp_tp(m, input_shape, o, r, paths, idx)
        m.create_return_op([out] + return_ops)
        return m

    # ==================================================================
    #  linear-attention block generation (per-device head split)
    # ==================================================================
    def _gen_tp_linear_attn_block(self, idx: int):
        tqdm.write(f"generate TP linear-attn block_{idx} (tp={self.tp}) ...")
        w = self.model_info.weights
        TOP = f'{w[LlmList.LAYERS]}.{idx}.'

        # MoE linear-attention layer is out of scope (dense only).
        is_moe = (self.llm_type == LlmType.QWEN3_5_MOE
                  and idx not in getattr(self, 'mlp_only_layers', [])
                  and getattr(self, 'num_experts', 1) > 0
                  and (idx + 1) % getattr(self, 'decoder_sparse_step', 1) == 0)
        if is_moe:
            raise NotImplementedError(
                f"TP split for a MoE linear-attention layer ({idx}) is not supported yet; "
                "only dense linear-attention blocks are handled")

        chunk_size = 64
        paths = dict(
            input_ln=TOP + w[LlmList.INPUT_LN],
            post_attn_ln=TOP + w[LlmList.POST_ATTN_LN],
            mlp_gate=TOP + w[LlmList.MLP_GATE],
            mlp_up=TOP + w[LlmList.MLP_UP],
            mlp_down=TOP + w[LlmList.MLP_DOWN],
            A_log=TOP + "linear_attn.A_log",
            conv1d=TOP + "linear_attn.conv1d",
            dt_bias=TOP + "linear_attn.dt_bias",
            in_proj_a=TOP + "linear_attn.in_proj_a",
            in_proj_b=TOP + "linear_attn.in_proj_b",
            in_proj_qkv=TOP + "linear_attn.in_proj_qkv",
            in_proj_z=TOP + "linear_attn.in_proj_z",
            linear_norm=TOP + "linear_attn.norm",
            out_proj=TOP + "linear_attn.out_proj",
            triu_mask=TOP + "linear_attn.triu_mask",
            strict_triu_mask=TOP + "linear_attn.strict_triu_mask",
            tril_mask=TOP + "linear_attn.tril_mask",
            eye=TOP + "linear_attn.eye",
            chunk_size=chunk_size,
        )

        # ---- build the shared weight npz (sliced per rank) --------------
        weight_file = f"block_{idx}_top_weights.npz"
        weight_dict = {}
        # non-split (shared) weights
        self.set_common_weight(paths['input_ln'], weight_dict, self.rmsnorm_type)
        self.set_common_weight(paths['post_attn_ln'], weight_dict, self.rmsnorm_type)
        # RmsNormGated over head_dim -- not zero-centered, not split
        self.set_common_weight(paths['linear_norm'], weight_dict, WeightType.RMSNORM)
        # chunk masks (only depend on chunk_size) -- shared
        ones = np.ones((chunk_size, chunk_size), dtype=np.float32)
        weight_dict[paths['triu_mask']] = np.triu(ones, k=0)
        weight_dict[paths['strict_triu_mask']] = np.triu(ones, k=1)
        weight_dict[paths['tril_mask']] = np.tril(ones, k=0)
        weight_dict[paths['eye']] = np.eye(chunk_size, dtype=np.float32)

        # per-head-split scalar weights read once, sliced per rank below
        A_log_data = self.model.read(paths['A_log'])
        if not isinstance(self.loader, GGUFModelHandle):
            A_log_data = -np.exp(A_log_data)
        dt_bias_data = self.model.read(paths['dt_bias'])
        conv_tmp = {}
        self.set_common_weight(paths['conv1d'], conv_tmp)
        conv_w_full = conv_tmp[paths['conv1d'] + ".weight"]  # [conv_dim, 1, conv_k]

        N = self.tp
        for r in range(N):
            # fused qkv (3-way head split) + matching conv1d channel split
            self._store_linear_tp(weight_dict, paths['in_proj_qkv'], 'qkv', r)
            weight_dict[self._dev_key(paths['conv1d'] + ".weight", r)] = \
                self._slice_qkv_out(conv_w_full, r, axis=0)
            # v-head column splits
            self._store_linear_tp(weight_dict, paths['in_proj_z'], 'col', r)
            self._store_linear_tp(weight_dict, paths['in_proj_b'], 'col', r)
            self._store_linear_tp(weight_dict, paths['in_proj_a'], 'col', r)
            # in_proj_a's bias is dt_bias (not a real .bias in the model)
            weight_dict[self._dev_key(paths['in_proj_a'] + ".bias", r)] = \
                self._slice(dt_bias_data, r, N, 0)
            weight_dict[self._dev_key(paths['A_log'] + ".weight", r)] = \
                self._slice(A_log_data, r, N, 0)
            # out_proj row split (+ AllReduce at graph build)
            self._store_linear_tp(weight_dict, paths['out_proj'], 'row', r)
            # dense MLP
            self._store_linear_tp(weight_dict, paths['mlp_gate'], 'col', r)
            self._store_linear_tp(weight_dict, paths['mlp_up'], 'col', r)
            self._store_linear_tp(weight_dict, paths['mlp_down'], 'row', r)
        self.weight_keys.extend(list(weight_dict.keys()))
        np.savez(weight_file, **weight_dict)

        # ---- one INDEPENDENT single-module top.mlir per rank ----
        for r in range(N):
            m = self._build_linear_prefill_dev(idx,
                                               r,
                                               f"block_{idx}_dev{r}",
                                               paths,
                                               weight_file,
                                               with_history=self.use_block_with_kv)
            self._save_tp_dev_mlir(m, f"block_{idx}", r)
            mc = self._build_linear_decode_dev(idx, r, f"block_cache_{idx}_dev{r}", paths,
                                               weight_file)
            self._save_tp_dev_mlir(mc, f"block_cache_{idx}", r)

    # ------------------------------------------------------------------
    #  prefill (Chunk) linear-attn block, per device
    # ------------------------------------------------------------------
    def _build_linear_prefill_dev(self, idx, rank, name, paths, weight_file, with_history):
        r = rank
        H = self.hidden_size
        nK_r, nV_r, d = self.lin_nK_r, self.lin_nV_r, self.lin_d
        value_dim_r, conv_dim_r = self.value_dim_r, self.conv_dim_r
        conv_k = self.lin_conv_k
        cs = paths['chunk_size']
        TOP = f'{self.model_info.weights[LlmList.LAYERS]}.{idx}.'
        input_len = self.max_input_length

        input_shape = [1, input_len, H]
        recurrent_shape = [1, nV_r, d, d]
        conv_shape = [1, conv_dim_r, conv_k]
        input_shapes = ([input_shape, recurrent_shape]
                        if not with_history else [input_shape, recurrent_shape, conv_shape])
        input_types = ["F32", "F32"] if not with_history else ["F32", "F32", "F32"]

        m = MLIRImporter(input_shapes, [input_shape, conv_shape],
                         name,
                         self.platform,
                         input_types,
                         lora_rank=self.lora_rank,
                         weight_file=f"../{weight_file}")
        T = m.get_tensor_type
        L = lambda n: self.get_loc(n, m)
        ip = m.insert_point

        def dk(base):
            return self._dev_key(base, r)

        in0 = m.create_input_op(L("input_states"), 0)
        in1 = m.create_input_op(L("recurrent_states"), 1)
        in2 = m.create_input_op(L("conv_states"), 2) if with_history else m.none_op

        ln = self.rms_norm(m, in0, paths['input_ln'])
        mixed = self.linear_tp(m, paths['in_proj_qkv'], ln, [H, conv_dim_r],
                               [1, input_len, conv_dim_r], r)
        z = self.linear_tp(m, paths['in_proj_z'], ln, [H, value_dim_r], [1, input_len, value_dim_r],
                           r)
        z = self.activate(m, z, ActType.SILU, dk(paths['in_proj_z']))
        b = self.linear_tp(m, paths['in_proj_b'], ln, [H, nV_r], [1, input_len, nV_r], r)
        a = self.linear_tp(m,
                           paths['in_proj_a'],
                           ln, [H, nV_r], [1, input_len, nV_r],
                           r,
                           with_bias=True)

        qkv_dim = input_len
        mixed = top.PermuteOp(T([1, conv_dim_r, qkv_dim]),
                              mixed,
                              order=[0, 2, 1],
                              loc=L(dk(paths['in_proj_qkv']) + ".permute"),
                              ip=ip).output
        if with_history:
            qkv_dim = conv_k + input_len
            mixed = top.ConcatOp(T([1, conv_dim_r, qkv_dim]), [in2, mixed],
                                 axis=2,
                                 loc=L(dk("concat_conv_states")),
                                 ip=ip).output
        conv_state = top.SliceOp(T([1, conv_dim_r, conv_k]),
                                 mixed,
                                 m.none_op,
                                 m.none_op,
                                 m.none_op,
                                 offset=[0, 0, -conv_k],
                                 steps=[1, 1, 1],
                                 ends=[1, conv_dim_r, qkv_dim],
                                 loc=L("conv_states"),
                                 ip=ip).output
        return_ops = [conv_state]
        mixed = top.ReshapeOp(T([1, conv_dim_r, 1, qkv_dim]),
                              mixed,
                              shape=[1, conv_dim_r, 1, -1],
                              loc=L(dk(paths['in_proj_qkv']) + ".reshape_to_conv2d"),
                              ip=ip).output
        conv_w = m.create_weight_op(dk(paths['conv1d'] + ".weight"), [conv_dim_r, 1, 1, conv_k],
                                    path=dk(paths['conv1d'] + ".weight"))
        conv = top.ConvOp(T([1, conv_dim_r, 1, qkv_dim]),
                          mixed,
                          conv_w,
                          m.none_op,
                          kernel_shape=[1, conv_k],
                          strides=[1, 1],
                          group=conv_dim_r,
                          pads=[0, conv_k - 1, 0, 0],
                          loc=L(dk(paths['conv1d'])),
                          ip=ip).output
        if with_history:
            conv = top.SliceOp(T([1, conv_dim_r, 1, input_len]),
                               conv,
                               m.none_op,
                               m.none_op,
                               m.none_op,
                               offset=[0, 0, 0, conv_k],
                               steps=[1, 1, 1, 1],
                               ends=[1, conv_dim_r, 1, qkv_dim],
                               loc=L(dk("conv_output_slice")),
                               ip=ip).output
        conv = self.activate(m, conv, ActType.SILU, dk(paths['conv1d']))
        conv = top.ReshapeOp(T([1, 2 * nK_r + nV_r, d, input_len]),
                             conv,
                             shape=[1, 2 * nK_r + nV_r, d, -1],
                             loc=L(dk(paths['conv1d']) + ".reshape_after_conv"),
                             ip=ip).output
        q = top.SliceOp(T([1, nK_r, d, input_len]),
                        conv,
                        m.none_op,
                        m.none_op,
                        m.none_op,
                        offset=[0, 0, 0, 0],
                        steps=[1, 1, 1, 1],
                        ends=[1, nK_r, d, input_len],
                        loc=L(dk(paths['in_proj_qkv']) + ".q_slice_after_conv"),
                        ip=ip).output
        k = top.SliceOp(T([1, nK_r, d, input_len]),
                        conv,
                        m.none_op,
                        m.none_op,
                        m.none_op,
                        offset=[0, nK_r, 0, 0],
                        steps=[1, 1, 1, 1],
                        ends=[1, 2 * nK_r, d, input_len],
                        loc=L(dk(paths['in_proj_qkv']) + ".k_slice_after_conv"),
                        ip=ip).output
        v = top.SliceOp(T([1, nV_r, d, input_len]),
                        conv,
                        m.none_op,
                        m.none_op,
                        m.none_op,
                        offset=[0, 2 * nK_r, 0, 0],
                        steps=[1, 1, 1, 1],
                        ends=[1, 2 * nK_r + nV_r, d, input_len],
                        loc=L(dk(paths['in_proj_qkv']) + ".v_slice_after_conv"),
                        ip=ip).output
        q = top.PermuteOp(T([1, input_len, nK_r, d]),
                          q,
                          order=[0, 3, 1, 2],
                          loc=L(dk(paths['in_proj_qkv']) + ".q_permute_after_conv"),
                          ip=ip).output
        k = top.PermuteOp(T([1, input_len, nK_r, d]),
                          k,
                          order=[0, 3, 1, 2],
                          loc=L(dk(paths['in_proj_qkv']) + ".k_permute_after_conv"),
                          ip=ip).output
        v = top.PermuteOp(T([1, input_len, nV_r, d]),
                          v,
                          order=[0, 3, 1, 2],
                          loc=L(dk(paths['in_proj_qkv']) + ".v_permute_after_conv"),
                          ip=ip).output
        beta = top.SigmoidOp(T([1, input_len, nV_r]),
                             b,
                             loc=L(dk(paths['in_proj_b']) + ".sigmoid"),
                             ip=ip).output
        a = top.SoftplusOp(T([1, input_len, nV_r]),
                           a,
                           loc=L(dk(paths['in_proj_a']) + ".softplus"),
                           ip=ip).output
        A_log_op = m.create_weight_op(dk(paths['A_log'] + ".weight"), [1, 1, nV_r],
                                      path=dk(paths['A_log'] + ".weight"))
        g = top.MulOp(T([1, input_len, nV_r]), [a, A_log_op],
                      loc=L(dk(paths['in_proj_a']) + ".mul"),
                      ip=ip).output

        triu = m.create_weight_op(paths['triu_mask'], [cs, cs])
        striu = m.create_weight_op(paths['strict_triu_mask'], [cs, cs])
        tril = m.create_weight_op(paths['tril_mask'], [cs, cs])
        eye = m.create_weight_op(paths['eye'], [cs, cs])
        core = top.ChunkGatedDeltaRuleOp(T([1, input_len, nV_r, d]),
                                         q,
                                         k,
                                         v,
                                         g,
                                         beta,
                                         in1,
                                         triu,
                                         striu,
                                         tril,
                                         eye,
                                         num_k_heads=nK_r,
                                         num_v_heads=nV_r,
                                         d=d,
                                         chunk_size=cs,
                                         use_qk_l2norm=True,
                                         scale=self.lin_scale,
                                         loc=L(TOP + "chunk_gated_delta_rule"),
                                         ip=ip).attn_out
        core = self.rms_norm(m, core, paths['linear_norm'], eps=self.rms_norm_eps)
        core = top.ReshapeOp(T([1, input_len, value_dim_r]),
                             core,
                             shape=[1, -1, value_dim_r],
                             loc=L(dk(paths['in_proj_qkv']) + ".core_attn_reshape"),
                             ip=ip).output
        core = top.MulOp(T([1, input_len, value_dim_r]), [core, z],
                         loc=L(dk(paths['in_proj_z']) + ".core_attn_mul"),
                         ip=ip).output

        # out_proj (row split) -> partial sum -> AllReduce -> residual
        o = self.linear_tp(m, paths['out_proj'], core, [value_dim_r, H], input_shape, r)
        o = self.all_reduce(m, o, input_shape, r, dk(paths['out_proj']) + ".all_reduce")
        o = top.AddOp(T(input_shape), [in0, o], loc=L(paths['out_proj'] + ".add"), ip=ip).output

        out = self._gen_mlp_tp(m, input_shape, o, r, paths, idx)
        m.create_return_op([out] + return_ops)
        return m

    # ------------------------------------------------------------------
    #  decode (Recurrent) linear-attn block, per device
    # ------------------------------------------------------------------
    def _build_linear_decode_dev(self, idx, rank, name, paths, weight_file):
        r = rank
        H = self.hidden_size
        nK_r, nV_r, d = self.lin_nK_r, self.lin_nV_r, self.lin_d
        key_dim_r, value_dim_r, conv_dim_r = self.key_dim_r, self.value_dim_r, self.conv_dim_r
        conv_k = self.lin_conv_k
        cs = paths['chunk_size']
        TOP = f'{self.model_info.weights[LlmList.LAYERS]}.{idx}.'
        batch = self.batch

        input_shape = [batch, 1, H]
        conv_state_shape = [batch, conv_dim_r, conv_k]
        recurrent_state_shape = [batch, nV_r, d, d]

        m = MLIRImporter([input_shape, conv_state_shape, recurrent_state_shape],
                         [input_shape, conv_state_shape],
                         name,
                         self.platform, ["F32", "F32", "F32"],
                         lora_rank=self.lora_rank,
                         weight_file=f"../{weight_file}")
        T = m.get_tensor_type
        L = lambda n: self.get_loc(n, m)
        ip = m.insert_point

        def dk(base):
            return self._dev_key(base, r)

        in0 = m.create_input_op(L("input_states"), 0)
        in1 = m.create_input_op(L("conv_state"), 1)
        in2 = m.create_input_op(L("recurrent_state"), 2)
        # mask placeholders -- share the prefill weight file layout (unused here)
        m.create_weight_op(paths['triu_mask'], [cs, cs], placeholder="Auto")
        m.create_weight_op(paths['strict_triu_mask'], [cs, cs], placeholder="Auto")
        m.create_weight_op(paths['tril_mask'], [cs, cs], placeholder="Auto")
        m.create_weight_op(paths['eye'], [cs, cs], placeholder="Auto")

        ln = self.rms_norm(m, in0, paths['input_ln'])
        z = self.linear_tp(m, paths['in_proj_z'], ln, [H, value_dim_r], [batch, 1, value_dim_r], r)
        a = self.linear_tp(m,
                           paths['in_proj_a'],
                           ln, [H, nV_r], [batch, 1, nV_r],
                           r,
                           with_bias=True)
        b = self.linear_tp(m, paths['in_proj_b'], ln, [H, nV_r], [batch, 1, nV_r], r)
        mixed = self.linear_tp(m, paths['in_proj_qkv'], ln, [H, conv_dim_r], [batch, 1, conv_dim_r],
                               r)
        mixed = top.ReshapeOp(T([batch, conv_dim_r, 1]),
                              mixed,
                              loc=L(dk(paths['in_proj_qkv']) + ".reshape"),
                              ip=ip).output
        # causal_conv1d_update: append new column, keep last conv_k
        mixed = top.ConcatSliceOp(T([batch, conv_dim_r, conv_k]),
                                  in1,
                                  mixed,
                                  axis=2,
                                  loc=L(dk(paths['conv1d']) + ".concat"),
                                  ip=ip).output
        return_ops = [mixed]  # new conv state
        conv_w = m.create_weight_op(dk(paths['conv1d'] + ".weight"), [1, conv_dim_r, conv_k],
                                    path=dk(paths['conv1d'] + ".weight"))
        mixed = top.MulOp(T([batch, conv_dim_r, conv_k]), [mixed, conv_w],
                          loc=L(dk(paths['conv1d']) + ".mul"),
                          ip=ip).output
        mixed = top.ReduceOp(T([batch, conv_dim_r]),
                             mixed,
                             axes=[2],
                             keepdims=False,
                             mode=StringAttr.get("ReduceSum"),
                             loc=L(dk(paths['conv1d']) + ".reduce_sum"),
                             ip=ip).output

        beta = top.SigmoidOp(T([batch, 1, nV_r]),
                             b,
                             loc=L(dk(paths['in_proj_b']) + ".sigmoid"),
                             ip=ip).output
        a = top.SoftplusOp(T([batch, 1, nV_r]),
                           a,
                           loc=L(dk(paths['in_proj_a']) + ".softplus"),
                           ip=ip).output
        A_log_op = m.create_weight_op(dk(paths['A_log'] + ".weight"), [1, 1, nV_r],
                                      path=dk(paths['A_log'] + ".weight"))
        g = top.MulOp(T([batch, 1, nV_r]), [a, A_log_op],
                      loc=L(dk(paths['in_proj_a']) + ".mul"),
                      ip=ip).output
        mixed = self.activate(m, mixed, ActType.SILU, dk(paths['conv1d']))
        q = top.SliceOp(T([1, key_dim_r]),
                        mixed,
                        m.none_op,
                        m.none_op,
                        m.none_op,
                        offset=[0, 0],
                        steps=[1, 1],
                        ends=[1, key_dim_r],
                        loc=L(dk(paths['in_proj_qkv']) + ".q_slice"),
                        ip=ip).output
        k = top.SliceOp(T([1, key_dim_r]),
                        mixed,
                        m.none_op,
                        m.none_op,
                        m.none_op,
                        offset=[0, key_dim_r],
                        steps=[1, 1],
                        ends=[1, key_dim_r * 2],
                        loc=L(dk(paths['in_proj_qkv']) + ".k_slice"),
                        ip=ip).output
        v = top.SliceOp(T([1, value_dim_r]),
                        mixed,
                        m.none_op,
                        m.none_op,
                        m.none_op,
                        offset=[0, key_dim_r * 2],
                        steps=[1, 1],
                        ends=[1, conv_dim_r],
                        loc=L(dk(paths['in_proj_qkv']) + ".v_slice"),
                        ip=ip).output
        core = top.RecurrentGatedDeltaRuleOp(T([batch, 1, nV_r, d]),
                                             q,
                                             k,
                                             v,
                                             g,
                                             beta,
                                             in2,
                                             num_k_heads=nK_r,
                                             num_v_heads=nV_r,
                                             d=d,
                                             use_qk_l2norm=True,
                                             scale=self.lin_scale,
                                             loc=L(TOP + "recurrent_gated_delta_rule"),
                                             ip=ip).attn_out
        core = self.rms_norm(m, core, paths['linear_norm'], eps=self.rms_norm_eps)
        core = top.ReshapeOp(T([batch, 1, value_dim_r]),
                             core,
                             loc=L(TOP + ".core_attn_reshape"),
                             ip=ip).output
        z = self.activate(m, z, ActType.SILU, dk(paths['in_proj_z']))
        o = top.MulOp(T([batch, 1, value_dim_r]), [core, z], loc=L(TOP + ".core_attn_mul"),
                      ip=ip).output

        o = self.linear_tp(m, paths['out_proj'], o, [value_dim_r, H], input_shape, r)
        o = self.all_reduce(m, o, input_shape, r, dk(paths['out_proj']) + ".all_reduce")
        o = top.AddOp(T(input_shape), [in0, o], loc=L(paths['out_proj'] + ".add"), ip=ip).output

        out = self._gen_mlp_tp(m, input_shape, o, r, paths, idx)
        m.create_return_op([out] + return_ops)
        return m

//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "dyn_bq_mm2_fp4.h"
#include "ppl_static_host.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Host side of dyn_bq_mm2_fp4.pl: W4A4 block-quantized matmul with in-kernel
// dynamic quantization of the activation, bm1684x2 (cv84x6) only.
//
//   out[M,N] = (dynquant_fp4(x[M,K]) . w_fp4[N,K]) * gxs / gws
//
// The activation is quantized on device per K block, so the caller supplies
// only the pre-quantized weight and its block scales:
//   x   [.., M, K]      bf16 or fp16; every leading dim is folded into M
//   w   [N, K/2]        fp4 (e2m1), two codes per byte, low nibble first
//   ws  [N, K/block]    fp8e4m3, or uint8 e8m0 (value = 2^(byte-127))
//
// global_x_scale (gxs) is the activation global scale: it positions the block
// scale inside the scale dtype's range and is divided out again by the requant
// operand, so on its own it does not change the result. global_w_scale (gws) is
// the per-tensor weight global scale of a two-level (NVFP4 style) weight, i.e.
// 1/weight_scale_2: such a weight stores the raw quantization byte, which still
// carries that factor, so the requant operand becomes gxs/gws. gws == 1 keeps
// the single-level behaviour.
//
// The instruction requires xs.dtype == ws.dtype, so the weight scale dtype
// selects one of four kernel variants and the activation side follows it.
//
// Tiling is decided HERE, not in the kernel: the host searches
// (m_tile, n_tile, ktile, wt) and passes all four down. The kernel still
// derives every LMEM allocation shape from them, and the generated check_mem
// oracle mirrors those same expressions, so a candidate is accepted only if the
// device agrees it fits. Passing 0 for any of them falls back to the in-kernel
// ladder for that one, which is what __TEST__ and the ppl_operator copy still
// do.

namespace {

// ---------------------------------------------------------------- calibration
// bm1684x2 / cv84x6, TDI, DESCRIPTOR mode (tpu-mlir's dynamic path bakes the
// descriptors at compile time; the runtime only dispatches them). The bandwidth
// numbers are measured from this kernel's profiles (profile/v4, result0=opt-5,
// v6=opt-6, reg=opt-B-fallback); the per-command issue cost is NOT the old PIO
// 2.7us (that was the control-core descriptor BUILD, which descriptor mode does
// at compile time) but the much smaller runtime dispatch - and since the kernel
// is now bandwidth-bound (~127 cmds/core) its exact value barely affects
// prefill.
//
// Effective DDR GB/s depends on the transfer class AND the contiguous run
// length:
//   READS (DDR->LMEM) tolerate short runs: contiguous ~26 (weight 26.7-29.3);
//     a strided ws read at an 80B run still measured 14.96 GB/s.
//   WRITES (LMEM->DDR, the output store) are run-length-bound with a sharp
//     threshold at a 2048B run (a DRAM burst/page alignment): 512B->5.0,
//     1024B->9.8, 1536B->12.4, 2048B->21.2, contiguous->~26. The old linear
//     run/strided_div model missed the threshold and over-credited mid runs
//     (predicted 15.4 at 1536B where 12.4 was measured).
// Every scalar is env-overridable without a rebuild (PPL_DQFP4_*).
struct Calib {
  double bw_contig; // contiguous DDR GB/s per core (loads and full-row store)
  double bw_act;    // M-chunk contiguous activation-load GB/s
  double bw_strided_load; // strided READ GB/s at a SHORT run (ws at wt/block)
  double bw_read_long;    // strided READ GB/s at a LONG run (weight at wt/2)
  double issue_us;        // descriptor-mode per-command dispatch cost
  double dma_cmd_us;      // per-DMA-command dead time, ADDITIVE to the bytes
  double quant_cmds;      // commands per quantization chunk
  double mm2_cmds;        // commands per mm2 iteration
  double mm2_tmacs;       // per-core fp4 mm2 rate, TMAC/s (MACs, not ops)
};

double env_double(const char *name, double fallback) {
  const char *v = getenv(name);
  if (!v || !*v) {
    return fallback;
  }
  const double d = atof(v);
  return d > 0.0 ? d : fallback;
}

int env_int(const char *name, int fallback) {
  const char *v = getenv(name);
  return (v && *v) ? atoi(v) : fallback;
}

// One cv84x6/TDI/descriptor table today. Prefill (large m_slice) is
// bandwidth-bound and decode (small m_slice) leans on the issue term; cost_us
// takes max(gdma, issue), so the regime emerges without a second table. Add a
// decode / RV table here (keyed off the Query) once those are board-calibrated.
Calib default_calib() {
  Calib c;
  c.bw_contig = env_double("PPL_DQFP4_BW_CONTIG", 26.0);
  c.bw_act = env_double("PPL_DQFP4_BW_ACT", 22.0);
  // Strided READ bandwidth is run-length dependent (board-measured on gate/up
  // M1024 multi-span, bmodel_base): the 80B-run ws read (wt/block) hits ~15
  // GB/s, but the 640B-run weight read (wt/2) hits ~34 GB/s (short strided
  // bursts pipeline at the per-core DDR roof). The old flat 15 overcharged the
  // dominant weight term by ~2.3x, which - once the exposed-mm2 term landed -
  // wrongly flipped gate/up/gate_up off the board-faster multi-span.
  c.bw_strided_load = env_double("PPL_DQFP4_BW_STRIDED_LOAD", 15.0);
  c.bw_read_long = env_double("PPL_DQFP4_BW_READ_LONG", 34.0);
  // Board-measured (PerfDoc inter-command gaps, serial multi-span cases): the
  // descriptor chain dispatches back-to-back commands with a ~6 ns median gap;
  // per-command dead time averages 0.1-0.44 us once phase-boundary dependency
  // stalls are included. 0.1 prices that average; the old 0.5 was an
  // uncalibrated placeholder that overpriced descriptor mode ~5x.
  c.issue_us = env_double("PPL_DQFP4_ISSUE_US", 0.1);
  // Per-DMA-command dead time on the GDMA stream, ADDITIVE to the byte transfer
  // (unlike issue_us, which is the control core's dispatch and is overlapped).
  // Board-fitted 2026-11-02 from the PerfDoc per-class load table of gate
  // (n512, 19-20 commands/class) and gate_up (n128, 152 commands/class),
  // solving busy = bytes/BW + n*t per class:
  //   bias  (0.25-1 KB/cmd)  48.4us/152 and 7.1us/19  -> t = 0.32 / 0.34 us
  //   ws    (20 / 80 KB)     166.4us/152, 55.3us/19   -> BW 26.8 / 31.8 at
  //   t=.33 weight(160 / 640 KB)   960.7us/152, 425.3us/19  -> BW 27.4 / 29.7
  //   at t=.33
  // i.e. one t ~= 0.33 us fits every class, and what looked like "the load BW
  // drops from 29.4 to 23.6 GB/s when n_tile halves" is that term: 152 commands
  // x 0.33 = 50 us on gate_up's weight stream alone. Without it the search
  // prefers a narrow n_tile (more, smaller commands) that the board measures
  // 2.9% SLOWER (gate n128/Nc4864 946.9us vs n256/Nc4864 919.8us). Set
  // PPL_DQFP4_DMA_CMD_NS=0 to restore the former bytes-only pricing.
  // Nanoseconds, via env_int: env_double() rejects 0 (it treats a non-positive
  // parse as "unset"), and 0 is exactly what "restore the former bytes-only
  // pricing" needs. PPL_DQFP4_DMA_CMD_NS=0 disables the term.
  c.dma_cmd_us = env_int("PPL_DQFP4_DMA_CMD_NS", 330) / 1000.0;
  c.quant_cmds = env_double("PPL_DQFP4_QUANT_CMDS", 14.0);
  c.mm2_cmds = env_double("PPL_DQFP4_MM2_CMDS", 7.0);
  // fp4 cube rate per core: 64 ic_parallel x 8 cube_w x 16 lanes x 2.0 GHz
  // (CV84X6) = 16.384e12 MAC/s. Measured mm2 efficiency is ~94% of peak on a
  // [256,768,K=2560] tile; kept at peak - the exposed-mm2 term in cost_us is a
  // ranking signal, not an absolute predictor.
  c.mm2_tmacs = env_double("PPL_DQFP4_MM2_TMACS", 16.384);
  return c;
}

// Effective GB/s for a READ whose contiguous run per row is run_bytes. Reads do
// NOT follow the write (store) curve: board-measured, a short 80B run (ws at
// wt/block) gets ~15 GB/s while a long 640B run (weight at wt/2) reaches ~34
// GB/s (the per-core DDR roof). Piecewise-linear between those two anchors,
// clamped; non-strided (contiguous, wt==K) reads use bw_contig.
double bw_gbs(double run_bytes, bool strided, const Calib &c) {
  if (!strided) {
    return c.bw_contig;
  }
  const double r0 = 80.0, b0 = c.bw_strided_load; // ~15 GB/s at an 80B run
  const double r1 = 640.0, b1 = c.bw_read_long;   // ~34 GB/s at a 640B run
  if (run_bytes <= r0) {
    return b0;
  }
  if (run_bytes >= r1) {
    return b1;
  }
  return b0 + (b1 - b0) * (run_bytes - r0) / (r1 - r0);
}

// Effective GB/s for a WRITE (the output store). TWO independent limits, both
// board-measured; the effective rate is the worse of the two.
//
// 1. RUN length (contiguous bytes per row) - the original curve, piecewise
//    linear over the opt-5 n512 / reg n768 / v6 n1024 measurements. The jump at
//    a 2048B run is a DRAM burst/page alignment.
// 2. PITCH/RUN ratio (how much DDR is skipped between two runs) - a strided
//    store cannot keep a DRAM row buffer open across the gap, so the wider the
//    gap the more activate/precharge the write path eats. Measured on cv84x6
//    with 4 cores storing concurrently (PerfDoc DMA_tensor tensorSt, bf16,
//    M1024, all at a 4096B run unless noted):
//      pitch/run  1.0  contiguous full row (q N4096, m256 opt-B)   29.0 GB/s
//      pitch/run  2.0  q     N=4096  opt-Bc Nc=2048                33.7
//      pitch/run  3.0  qkv   N=6144  opt-Bc Nc=2048                21.8
//      pitch/run  4.75 gate  N=9728  opt-Bc Nc=2048                12.8
//      pitch/run  9.5  gate_up N=19456 opt-Bc Nc=2048              10.9
//      pitch/run 19    gate_up n1024 multi-span, 2048B run          8.0
//    So the 10.2 claim "a >= 2048B run reaches the roof whatever the pitch" is
//    NOT reproducible under 4-core concurrency: at the pitches the large-N
//    shapes really have, a 4096B run delivers 11-13 GB/s. Pricing it at the
//    roof is what made the search prefer a chunked store over a contiguous
//    full-row one on q/down (+4-5% on the board) and what under-predicted the
//    opt-Bc kernel time by ~25% on gate (model 790 vs measured 1124).
double bw_store_gbs(double run_bytes, double pitch_bytes, bool strided,
                    const Calib &c) {
  if (!strided || pitch_bytes <= run_bytes) {
    return c.bw_contig; // one contiguous DDR range per row: the roof
  }
  // 1. run-length limit
  static const double kRuns[6] = {0.0, 512.0, 1024.0, 1536.0, 2048.0, 4096.0};
  static const double kBw[6] = {0.0, 5.0, 9.8, 12.4, 21.2, 26.0};
  double run_bw = c.bw_contig;
  if (run_bytes <= kRuns[0]) {
    run_bw = kBw[0];
  } else {
    for (int i = 1; i < 6; i++) {
      if (run_bytes <= kRuns[i]) {
        const double f = (run_bytes - kRuns[i - 1]) / (kRuns[i] - kRuns[i - 1]);
        run_bw = kBw[i - 1] + f * (kBw[i] - kBw[i - 1]);
        break;
      }
    }
  }
  // 2. pitch/run limit (piecewise linear over the measured points above)
  static const double kRatio[5] = {2.0, 3.0, 4.75, 9.5, 19.0};
  static const double kRbw[5] = {33.7, 21.8, 12.8, 10.9, 8.0};
  const double ratio = pitch_bytes / run_bytes;
  double pitch_bw = kRbw[4];
  if (ratio <= kRatio[0]) {
    pitch_bw = kRbw[0];
  } else if (ratio < kRatio[4]) {
    int i = 1;
    while (ratio > kRatio[i]) {
      i++;
    }
    const double f = (ratio - kRatio[i - 1]) / (kRatio[i] - kRatio[i - 1]);
    pitch_bw = kRbw[i - 1] + f * (kRbw[i] - kRbw[i - 1]);
  }
  return run_bw < pitch_bw ? run_bw : pitch_bw;
}

// ------------------------------------------------------------------- plumbing
struct Query {
  uint64_t out;
  uint64_t x;
  uint64_t w;
  uint64_t ws;
  uint64_t bias;  // per-output-channel [N] bias; 0 when bias_dtype == 0
  int bias_dtype; // 0 = none, 1 = activation dtype T, 2 = fp32
  int m;
  int k;
  int n;
  int core_num;
  int block;
  int m_slice;
  int asz; // activation/output element size; the scale is always one byte
  float gxs;
  float gws; // weight global scale; the requant operand is gxs / gws
};

struct Tiling {
  int m_tile;
  int n_tile;
  int ktile;
  int wt; // mm2 K span; a multiple of ktile that divides K
};

// All four kernel variants share one C signature: the generated entry points
// take every tensor as an address and every scalar as float/int32_t, so a
// variant is just its three generated functions plus the payload size.
using launch_fn = int (*)(unsigned long long, unsigned long long,
                          unsigned long long, unsigned long long,
                          unsigned long long, unsigned long long, float, float,
                          int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                          int32_t, int32_t, int32_t, int32_t);
using fill_fn = int (*)(unsigned long long, unsigned long long,
                        unsigned long long, unsigned long long,
                        unsigned long long, unsigned long long, float, float,
                        int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                        int32_t, int32_t, int32_t, int32_t, void *);

// The LMEM oracle. This goes through <kernel>_check_mem_s(struct *) rather than
// <kernel>_check_mem(...): the latter grew a trailing `int32_t *addrs`
// out-parameter in the per-chip (--mode 5) builds but not in the chip-agnostic
// (--desc) build that produces libppl_host.so, so taking its address directly
// would not compile against both. check_mem_s has one signature in either mode
// and fills the struct's own addrs[], which is what fill_*_struct wants anyway.
//
// ptr_xq stays 0 and dump_xq stays 0: the quantized activation is an internal
// LMEM buffer and the op has no debug output, so the kernel gates its store off
// and the null address is never dereferenced.
using check_fn = int (*)(const Query &, const Tiling &);

#define DQFP4_PROBE(NAME)                                                      \
  static int NAME##_probe(const Query &q, const Tiling &t) {                   \
    tpu_kernel_api_##NAME##_t api{};                                           \
    api.ptr_out = q.out;                                                       \
    api.ptr_xq = 0;                                                            \
    api.ptr_x = q.x;                                                           \
    api.ptr_w = q.w;                                                           \
    api.ptr_ws = q.ws;                                                         \
    api.ptr_bias = q.bias;                                                     \
    api.global_x_scale = q.gxs;                                                \
    api.global_w_scale = q.gws;                                                \
    api.M = q.m;                                                               \
    api.K = q.k;                                                               \
    api.N = q.n;                                                               \
    api.core_num = q.core_num;                                                 \
    api.block = q.block;                                                       \
    api.ktile = t.ktile;                                                       \
    api.m_tile_req = t.m_tile;                                                 \
    api.n_tile_req = t.n_tile;                                                 \
    api.wt_req = t.wt;                                                         \
    api.dump_xq = 0;                                                           \
    return NAME##_check_mem_s(&api);                                           \
  }

DQFP4_PROBE(dyn_bq_mm2_fp4_bf16)
DQFP4_PROBE(dyn_bq_mm2_fp4_fp16)
DQFP4_PROBE(dyn_bq_mm2_fp4_bf16_e8m0)
DQFP4_PROBE(dyn_bq_mm2_fp4_fp16_e8m0)
DQFP4_PROBE(dyn_bq_mm2_fp4_bf16_bias)
DQFP4_PROBE(dyn_bq_mm2_fp4_fp16_bias)
DQFP4_PROBE(dyn_bq_mm2_fp4_bf16_e8m0_bias)
DQFP4_PROBE(dyn_bq_mm2_fp4_fp16_e8m0_bias)
DQFP4_PROBE(dyn_bq_mm2_fp4_bf16_biasf32)
DQFP4_PROBE(dyn_bq_mm2_fp4_fp16_biasf32)
DQFP4_PROBE(dyn_bq_mm2_fp4_bf16_e8m0_biasf32)
DQFP4_PROBE(dyn_bq_mm2_fp4_fp16_e8m0_biasf32)
#undef DQFP4_PROBE

// Variant tags. Must stay in sync with the switch in
// lib/PplBackend/src_dyn/dyn_bq_mm2_fp4_ctrl.c, which re-derives nothing: the
// tag travels in the payload.
enum {
  VARIANT_BF16 = 0,
  VARIANT_FP16 = 1,
  VARIANT_BF16_E8M0 = 2,
  VARIANT_FP16_E8M0 = 3,
  VARIANT_BF16_BIAS = 4, // T-bias (bias dtype == activation dtype)
  VARIANT_FP16_BIAS = 5,
  VARIANT_BF16_E8M0_BIAS = 6,
  VARIANT_FP16_E8M0_BIAS = 7,
  VARIANT_BF16_BIASF32 = 8, // fp32 bias
  VARIANT_FP16_BIASF32 = 9,
  VARIANT_BF16_E8M0_BIASF32 = 10,
  VARIANT_FP16_E8M0_BIASF32 = 11,
  VARIANT_COUNT = 12,
};

struct Variant {
  launch_fn launch;
  check_fn fits;
  fill_fn fill_struct;
  size_t param_size;
  const char *name;
};

const Variant kVariants[VARIANT_COUNT] = {
    {dyn_bq_mm2_fp4_bf16, dyn_bq_mm2_fp4_bf16_probe,
     fill_dyn_bq_mm2_fp4_bf16_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_bf16_t), "bf16"},
    {dyn_bq_mm2_fp4_fp16, dyn_bq_mm2_fp4_fp16_probe,
     fill_dyn_bq_mm2_fp4_fp16_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_fp16_t), "fp16"},
    {dyn_bq_mm2_fp4_bf16_e8m0, dyn_bq_mm2_fp4_bf16_e8m0_probe,
     fill_dyn_bq_mm2_fp4_bf16_e8m0_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_bf16_e8m0_t), "bf16_e8m0"},
    {dyn_bq_mm2_fp4_fp16_e8m0, dyn_bq_mm2_fp4_fp16_e8m0_probe,
     fill_dyn_bq_mm2_fp4_fp16_e8m0_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_fp16_e8m0_t), "fp16_e8m0"},
    {dyn_bq_mm2_fp4_bf16_bias, dyn_bq_mm2_fp4_bf16_bias_probe,
     fill_dyn_bq_mm2_fp4_bf16_bias_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_bf16_bias_t), "bf16_bias"},
    {dyn_bq_mm2_fp4_fp16_bias, dyn_bq_mm2_fp4_fp16_bias_probe,
     fill_dyn_bq_mm2_fp4_fp16_bias_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_fp16_bias_t), "fp16_bias"},
    {dyn_bq_mm2_fp4_bf16_e8m0_bias, dyn_bq_mm2_fp4_bf16_e8m0_bias_probe,
     fill_dyn_bq_mm2_fp4_bf16_e8m0_bias_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_bf16_e8m0_bias_t), "bf16_e8m0_bias"},
    {dyn_bq_mm2_fp4_fp16_e8m0_bias, dyn_bq_mm2_fp4_fp16_e8m0_bias_probe,
     fill_dyn_bq_mm2_fp4_fp16_e8m0_bias_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_fp16_e8m0_bias_t), "fp16_e8m0_bias"},
    {dyn_bq_mm2_fp4_bf16_biasf32, dyn_bq_mm2_fp4_bf16_biasf32_probe,
     fill_dyn_bq_mm2_fp4_bf16_biasf32_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_bf16_biasf32_t), "bf16_biasf32"},
    {dyn_bq_mm2_fp4_fp16_biasf32, dyn_bq_mm2_fp4_fp16_biasf32_probe,
     fill_dyn_bq_mm2_fp4_fp16_biasf32_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_fp16_biasf32_t), "fp16_biasf32"},
    {dyn_bq_mm2_fp4_bf16_e8m0_biasf32, dyn_bq_mm2_fp4_bf16_e8m0_biasf32_probe,
     fill_dyn_bq_mm2_fp4_bf16_e8m0_biasf32_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_bf16_e8m0_biasf32_t),
     "bf16_e8m0_biasf32"},
    {dyn_bq_mm2_fp4_fp16_e8m0_biasf32, dyn_bq_mm2_fp4_fp16_e8m0_biasf32_probe,
     fill_dyn_bq_mm2_fp4_fp16_e8m0_biasf32_struct,
     sizeof(tpu_kernel_api_dyn_bq_mm2_fp4_fp16_e8m0_biasf32_t),
     "fp16_e8m0_biasf32"},
};

// The dynamic payload leads with the variant tag so the firmware ctrl can cast
// to the matching generated struct; the struct itself starts at offset 8 to
// keep its address fields aligned. Must match
// DYN_BQ_MM2_FP4_PAYLOAD_HEADER in the ctrl.
constexpr size_t kPayloadHeader = 8;

// How many ranked tilings the static path may fall back through when
// check_mem turns out to have been optimistic about the head of the list.
constexpr int kMaxRanked = 8;

// n_tile search strategy (see pick_tilings). 1 = score EVERY feasible rung of
// kNTiles, i.e. a true combination search over (m_tile, ktile, wt, n_tile);
// 0 = the historical representative-point ladder, which keeps only "the largest
// feasible n_tile satisfying property P" for five hand-picked properties P and
// then breaks out of the rung scan. The ladder is what lost three
// board-measured points in a row (10.1-#5 opt-B vs strided, 10.7 tfull
// full-row, 10.9 twide wide-chunk): each time the winning combination existed
// and was feasible, it just was not one of the five representatives.
// Compile-time default, and runtime-overridable so the two strategies can be
// A/B'd without a rebuild:
//   PPL_DQFP4_SCAN_ALL_NTILES=0   (back to the ladder)
#ifndef DQFP4_SCAN_ALL_NTILES
#define DQFP4_SCAN_ALL_NTILES 1
#endif

// Scored-candidate capacity. The exhaustive scan can reach
// |mtile| x |ktile| x |kNTiles| (gate M1024: 7 x 13 x 6 = 546), and the scan
// order is m_tile-descending, so a cap only ever drops the small-m_tile tail.
constexpr int kMaxScored = 1024;

int div_up(int a, int b) { return (a + b - 1) / b; }

// opt-B/opt-Bc: does a resident [m_tile, ob_n] output block fit alongside the
// weight/ws ping-pong and the single natural-pitch out_local at this tiling?
// Mirrors dqfp4_ob_fits in the .pl (F30) with N generalized to ob_n: ob_n ==
// q.n is the classic full-row opt-B; ob_n < q.n is a column chunk (opt-Bc),
// stored as one long-run strided store per chunk. The kernel takes the block
// path exactly when this holds for the chosen Nc, else the per-tile strided
// store.
bool oblock_fits_n(const Query &q, const Tiling &t, int ob_n) {
  int npu_num = 0, npu_size = 0;
  get_chip_info(&npu_num, &npu_size);
  const int lanes = npu_num > 0 ? npu_num : 16;
  const int lane_bytes = (npu_size > 0 ? npu_size : 262144) - 16384;
  const int ml = div_up(t.m_tile, lanes);
  const int nl = div_up(t.n_tile, lanes);
  const int ssz = 1;
  const int resident = ml * (q.k / 2 + (q.k / q.block) * ssz);
  // Quant scratch MUST mirror the kernel's dqfp4_ob_fits expression EXACTLY
  // (F30): ml*(dbuf*(kt*12 + kt*3/2 + kt/2 + (kt/block)*(17+ssz)) + 2*kt*asz),
  // dbuf=1 in production (the .pl sets 2 only under DQFP4_PIPELINE, which the
  // build never defines). The old simplified "2 fp32 + x_local" term
  // undercounted ~2-3x at large ktile, so oblock_fits claimed opt-B where the
  // kernel really fell back to the strided per-tile store: down_proj M1024
  // (n64/kt608) was priced at the 26 GB/s contiguous roof while the board ran
  // 128B-run stores at 4.4 GB/s (kernel 1173us vs model 815.6); o_proj
  // (n256/kt1024) ran 512B-run stores at ~10 GB/s. With the true expression the
  // search drops to a ktile whose quant scratch leaves room for the resident
  // out_block (real opt-B).
  const int dbuf = 1;
  const int quant = ml * (dbuf * (t.ktile * 12 + t.ktile * 3 / 2 + t.ktile / 2 +
                                  (t.ktile / q.block) * (17 + ssz)) +
                          2 * t.ktile * q.asz);
  // Bias (mirrors dqfp4_ob_fits): fp32 bias (bias_dtype==2) adds an fp32
  // accumulator; any bias adds the per-tile bias row. Ternary branches are
  // plain names (see the .pl note).
  const int asz_bias = (q.bias_dtype == 2) ? 4 : q.asz;
  const int acc_sz = ml * t.n_tile * 4;
  // Block-wide resident bias row (mirrors dqfp4_ob_fits): [1,1,1,ob_n] loaded
  // once per chunk, lane-replicated, so it costs ob_n*asz_bias PER LANE and the
  // ladder trades it against the out_block width.
  const int bias_sz = ob_n * asz_bias;
  const int bias_acc = (q.bias_dtype == 2) ? acc_sz : 0;
  const int bias_tile = (q.bias_dtype > 0) ? bias_sz : 0;
  const int mm = 2 * nl * (t.wt / 2 + (t.wt / q.block) * ssz) +
                 ml * (ob_n * q.asz + t.n_tile * q.asz) + bias_acc + bias_tile;
  return resident + (quant > mm ? quant : mm) <= lane_bytes;
}

bool oblock_fits(const Query &q, const Tiling &t) {
  return oblock_fits_n(q, t, q.n);
}

// opt-Bc: the block width the kernel will pick - q.n for the classic full-row
// opt-B, else the widest fitting column chunk in {2048,1024,512,256} (< q.n),
// else 0 (per-tile strided store). MUST match the kernel's Nc ladder and
// dqfp4_fits' acceptance ladder exactly (F30).
int obc_n(const Query &q, const Tiling &t) {
  if (t.wt < q.k) {
    return 0; // block modes are single-span only
  }
  if (oblock_fits_n(q, t, q.n)) {
    return q.n;
  }
  // opt-Bc (column chunks) lives OUTSIDE the kernel's m0 loop - a pipelined
  // loop two for-levels deep is rejected by the PPL pipeliner (see the .pl) -
  // so the kernel only takes it on a SINGLE M pass. With more than one pass it
  // falls back to the per-tile strided store, and pricing that as a chunk store
  // is the 10.1-#5 class of silent host/device divergence. m_slice, not m: the
  // kernel gates on div_up(M, core_num) <= m_tile, the same expression.
  if (q.m_slice > t.m_tile) {
    return 0;
  }
  // Divisor rungs N/d (d ascending == Nc descending), mirroring the kernel
  // ladder and dqfp4_fits exactly (F30). See the .pl comment for why divisors
  // and why this only matters for large N.
  if (q.n / 2 * 2 == q.n && q.n / 2 > 2048 && oblock_fits_n(q, t, q.n / 2)) {
    return q.n / 2;
  }
  if (q.n / 3 * 3 == q.n && q.n / 3 > 2048 && oblock_fits_n(q, t, q.n / 3)) {
    return q.n / 3;
  }
  if (q.n / 4 * 4 == q.n && q.n / 4 > 2048 && oblock_fits_n(q, t, q.n / 4)) {
    return q.n / 4;
  }
  if (q.n / 5 * 5 == q.n && q.n / 5 > 2048 && oblock_fits_n(q, t, q.n / 5)) {
    return q.n / 5;
  }
  if (q.n / 6 * 6 == q.n && q.n / 6 > 2048 && oblock_fits_n(q, t, q.n / 6)) {
    return q.n / 6;
  }
  if (q.n / 8 * 8 == q.n && q.n / 8 > 2048 && oblock_fits_n(q, t, q.n / 8)) {
    return q.n / 8;
  }
  if (q.n / 10 * 10 == q.n && q.n / 10 > 2048 &&
      oblock_fits_n(q, t, q.n / 10)) {
    return q.n / 10;
  }
  if (q.n / 12 * 12 == q.n && q.n / 12 > 2048 &&
      oblock_fits_n(q, t, q.n / 12)) {
    return q.n / 12;
  }
  if (q.n / 16 * 16 == q.n && q.n / 16 > 2048 &&
      oblock_fits_n(q, t, q.n / 16)) {
    return q.n / 16;
  }
  if (q.n / 20 * 20 == q.n && q.n / 20 > 2048 &&
      oblock_fits_n(q, t, q.n / 20)) {
    return q.n / 20;
  }
  if (q.n / 24 * 24 == q.n && q.n / 24 > 2048 &&
      oblock_fits_n(q, t, q.n / 24)) {
    return q.n / 24;
  }
  if (q.n / 32 * 32 == q.n && q.n / 32 > 2048 &&
      oblock_fits_n(q, t, q.n / 32)) {
    return q.n / 32;
  }
  if (q.n / 48 * 48 == q.n && q.n / 48 > 2048 &&
      oblock_fits_n(q, t, q.n / 48)) {
    return q.n / 48;
  }
  if (q.n / 64 * 64 == q.n && q.n / 64 > 2048 &&
      oblock_fits_n(q, t, q.n / 64)) {
    return q.n / 64;
  }
  if (2048 < q.n && oblock_fits_n(q, t, 2048)) {
    return 2048;
  }
  if (1024 < q.n && oblock_fits_n(q, t, 1024)) {
    return 1024;
  }
  if (512 < q.n && oblock_fits_n(q, t, 512)) {
    return 512;
  }
  if (256 < q.n && oblock_fits_n(q, t, 256)) {
    return 256;
  }
  return 0;
}

// The kernel sees {1, M, 1, K}; tpu-mlir hands over [B, S, K], [M, K] or
// [G, M, 1, K]. All are row-major, so M is the product of the leading dims.
// The ctrl folds the dims the same way.
int leading_product(const tensor_spec_t &spec) {
  int rows = 1;
  for (int i = 0; i + 1 < spec.dims; i++) {
    rows *= spec.shape[i];
  }
  return rows;
}

int variant_of(const tensor_spec_t *in_spec,
               const dyn_bq_mm2_fp4_spec_t *spec) {
  int act;
  switch (in_spec[0].dtype) {
  case DTYPE_BFP16:
    act = VARIANT_BF16;
    break;
  case DTYPE_FP16:
    act = VARIANT_FP16;
    break;
  default:
    return -1;
  }
  // The scale dtype comes from the spec rather than from the tensor spec: the
  // dynamic IR has no FW_DTYPE for fp8e4m3, so on that path both scale
  // families would look like plain bytes.
  int base;
  switch (spec->scale_dtype) {
  case DTYPE_F8E4M3:
    base = act;
    break;
  case DTYPE_UINT8: // e8m0
    base = act + 2;
    break;
  default:
    return -1;
  }
  // Variant layout: [0..3] no bias, [4..7] T-bias, [8..11] fp32-bias, each
  // block ordered {bf16, fp16, bf16_e8m0, fp16_e8m0} (see the VARIANT enum,
  // kVariants and the ctrl switch). bias_dtype is 0/1/2.
  return base + spec->bias_dtype * 4;
}

Query query_of(const tensor_spec_t *in_spec, const tensor_spec_t *out_spec,
               const dyn_bq_mm2_fp4_spec_t *spec) {
  Query q{};
  q.out = out_spec[0].addr;
  q.x = in_spec[0].addr;
  q.w = in_spec[1].addr;
  q.ws = in_spec[2].addr;
  // bias is the 4th input operand when present (the lowering keeps it last and
  // passes a none otherwise); bias_dtype (0/1/2) comes from the spec.
  q.bias_dtype = spec->bias_dtype;
  q.bias = spec->bias_dtype ? in_spec[3].addr : 0;
  q.m = leading_product(in_spec[0]);
  q.k = in_spec[0].shape[in_spec[0].dims - 1];
  q.n = leading_product(in_spec[1]);
  const int core_num = get_core_num();
  q.core_num = core_num > 0 ? core_num : 1;
  q.block = spec->block;
  q.m_slice = div_up(q.m, q.core_num);
  q.asz = (in_spec[0].dtype == DTYPE_BFP16 || in_spec[0].dtype == DTYPE_FP16)
              ? 2
              : 4;
  q.gxs = spec->global_x_scale;
  q.gws = spec->global_w_scale;
  return q;
}

// Smallest K tile the kernels accept. A tile must divide K and be a multiple
// of `block` so it never splits a scale group; on the rv path it must also hold
// more than one group, because a single group (ktile == block) trips an assert
// in the prebuilt cmodel. The macro comes from the generated header, so it
// always matches the kernels this file is linked against. The --desc build is
// chip-agnostic and the static JIT has no rv mode, so `block` is right there.
#if defined(__tpub_9_3_rv__)
int min_ktile(int block) { return 2 * block; }
#else
int min_ktile(int block) { return block; }
#endif

// ------------------------------------------------------------------- search
// Modelled cost of one candidate, in microseconds (opt-A). Each GDMA transfer
// class is priced at its MEASURED effective bandwidth - a function of the
// contiguous run length per row and whether the transfer is strided - instead
// of one flat rate. This is what lets the model see that an n_tile=512 output
// store (1024B run, 9.8 GB/s) costs ~2x an n_tile=1024 one (2048B run, 21.2
// GB/s) for the same bytes, and that a wt<K weight/ws load (strided) costs more
// than wt=K (contiguous). The issue term is the descriptor-mode dispatch cost.
// The two OVERLAP (descriptor dispatch runs under the pipelined parallel
// regions), so the backbone is max(gdma, issue), not their sum. On top of the
// backbone, the exposed-mm2 term (below) prices the compute the pipeline
// CANNOT hide: the whole mm2 time on the unpipelined multi-span path, and the
// un-prefetchable tail/prologue of shallow (1-2 iteration) single-span N loops.
// See default_calib() for the numbers.
double cost_us(const Query &q, const Tiling &t, const Calib &c,
               double *bytes_out, double *cmds_out) {
  const double passes = div_up(q.m_slice, t.m_tile);
  const double n_tiles = div_up(q.n, t.n_tile);
  // Bytes per class (per core). Weight and weight scale are re-read once per M
  // pass; the activation and the output are touched once whatever the tiling.
  const double w_bytes = passes * q.n * (q.k / 2);
  const double ws_bytes = passes * q.n * (q.k / q.block);
  const double act_bytes = (double)q.m_slice * q.k * q.asz;
  const double out_bytes = (double)q.m_slice * q.n * q.asz;
  // Effective bandwidth per class. weight/ws are contiguous whole-row loads at
  // wt == K and strided (run = wt/2 resp. wt/block) at wt < K. The activation
  // is the M-chunk contiguous full-K load (opt-4). The output store: on the
  // single-span classic path with the resident out_block (opt-B, oblock_fits)
  // it is one CONTIGUOUS full-row block; otherwise it is an n_tile-wide column
  // slice of [M,N] at an N*asz pitch, priced by the measured write curve.
  const bool w_strided = (t.wt < q.k);
  const double w_bw = bw_gbs(t.wt / 2.0, w_strided, c);
  const double ws_bw = bw_gbs(t.wt / (double)q.block, w_strided, c);
  const double act_bw = c.bw_act;
#if defined(__tpub_9_3_rv__)
  const bool out_strided = true; // RV row-chunked rotation store
  const double out_run = t.n_tile * (double)q.asz;
  const int loop_n = q.n; // one flat (rotated) N loop per M pass
#else
  // opt-B: ONE contiguous full-row store (run = N*asz, out_strided false).
  // opt-Bc: one store per Nc-wide column chunk (run = Nc*asz at the N*asz row
  // pitch of out_g - priced by BOTH the run and the pitch/run curve, see
  // bw_store_gbs: a 4096B run measures 33.7 GB/s at pitch/run 2 but only 12.8
  // at 4.75 and 10.9 at 9.5). No block mode: the per-tile strided store.
  const int obc = obc_n(q, t);
  const bool out_strided = (t.wt < q.k) || obc == 0 || obc < q.n;
  const double out_run =
      (t.wt >= q.k && obc > 0) ? obc * (double)q.asz : t.n_tile * (double)q.asz;
  // opt-Bc runs the pipelined tile loop INSIDE the chunk loop (the .pl has to:
  // two for-levels is the deepest the pipeliner accepts a nested
  // enable_pipeline loop at, and the chunk loop must be the outer one), so the
  // pipeline restarts every obc columns - one prologue/epilogue per chunk,
  // priced below.
  const int loop_n = (t.wt >= q.k && obc > 0 && obc < q.n) ? obc : q.n;
#endif
  // Every strided store writes a column slice of out_g, so the row pitch is the
  // full N rows' stride whatever the run length is.
  const double out_pitch = q.n * (double)q.asz;
  const double out_bw = bw_store_gbs(out_run, out_pitch, out_strided, c);
  const double chunks = passes * (q.k / t.ktile);
  const double mm2_iters = passes * n_tiles * (q.k / t.wt);
  const int tiles_per_loop = div_up(loop_n, t.n_tile);
  const double nloops = passes * div_up(q.n, loop_n);
  const bool chunked =
      (nloops > passes); // opt-Bc: one pipelined loop per chunk
  // One weight load and one ws load per mm2 iteration; their per-command dead
  // time is serial with the byte stream on the single GDMA engine, so it is
  // additive here, not overlapped like issue_us. The activation loads keep
  // their cost inside bw_act (already calibrated). The BIAS row is no longer
  // per tile: the block modes hoist it into a [1,1,1,Nc] resident row loaded
  // once per chunk (flat opt-B: once per row tile, where nloops == passes),
  // while the strided / multi-span paths still load it per tile. Mirrors the
  // .pl (F30).
#if defined(__tpub_9_3_rv__)
  const double bias_cmds = (q.bias_dtype > 0) ? mm2_iters : 0.0;
#else
  const double bias_cmds =
      (q.bias_dtype > 0) ? ((obc > 0) ? nloops : mm2_iters) : 0.0;
#endif
  const double ld_cmds = mm2_iters * 2 + bias_cmds;
  const double gdma_us = w_bytes / (w_bw * 1e3) + ws_bytes / (ws_bw * 1e3) +
                         act_bytes / (act_bw * 1e3) +
                         out_bytes / (out_bw * 1e3) + ld_cmds * c.dma_cmd_us;
  const double cmds = chunks * c.quant_cmds + mm2_iters * c.mm2_cmds;
  const double issue_us = cmds * c.issue_us;
  // Exposed-mm2 penalty. max(gdma, issue) assumes every mm2 hides under the
  // GDMA stream, which needs enough pipelined iterations. Board-measured:
  //  - multi-span (wt < K) has NO pipeliner (the loop-carried fp32 accumulator
  //    forbids ping-pong, see the .pl): TIU and DMA run strictly serial, so
  //    the whole mm2 time is exposed (gate/up M1024: 424 us mm2, 0.0 overlap).
  //  - single-span with only 1-2 N-loop iterations (N=1024 -> n_tile 768+256)
  //    has a single prefetch window: exposed = sum max(0, C_i - L_{i+1}) + C_n
  //    (k/v_proj M1024: 30 us exposed of 43.6 us mm2, measured).
  //  - single-span with >=3 iterations: the boundary amortizes into the
  //    inter-phase DMA (act loads, out stores) the backbone already prices
  //    (q_proj@4 iters: ~11 us exposed), so charge tail-only max(0, C_n - L_n)
  //    and do not demote board-proven tilings.
  // The unit of repetition is one pipelined N loop: q.n wide (flat opt-B /
  // strided) or obc wide (opt-Bc, one loop per column chunk), so a chunk that
  // only holds 1-2 tiles pays the shallow-loop penalty once PER CHUNK - which
  // is what keeps the search off a wide n_tile with a narrow chunk (gate M1024
  // n768/Nc1024: 10 chunks x 2 tiles models ~270 us of exposed mm2 vs 0 for
  // n512/Nc2048's 5 chunks x 4 tiles).
  // A chunked loop also loses the ">=3 iterations amortizes the boundary"
  // credit the single-loop case was calibrated with: each chunk's LAST mm2 has
  // no load left to hide under (the chunk store is built after it and waits for
  // it, and the next chunk's first load queues behind that store on the same
  // GDMA engine), so charge the full tail mm2 once per chunk loop. Board check:
  // gate M1024 chunk mode = 790 gdma + 5 x 20.5 tail = 892 modelled, and the
  // store re-priced at its measured 12.8 GB/s brings it to ~1090 vs 1124
  // measured.
  const double mm2_total_us =
      mm2_iters * t.m_tile * (double)t.n_tile * t.wt / (c.mm2_tmacs * 1e6);
  double exposed_us;
  if (t.wt < q.k) {
    exposed_us = mm2_total_us; // unpipelined: every mm2 serial with the DMA
  } else {
    double per_loop = 0.0, c_prev = 0.0, l_last = 0.0;
    for (int i = 0; i < tiles_per_loop; i++) {
      const int rem = loop_n - i * t.n_tile;
      const int ni = rem < t.n_tile ? rem : t.n_tile;
      const double cc = t.m_tile * (double)ni * t.wt / (c.mm2_tmacs * 1e6);
      const double ll = ni * (t.wt / 2.0) / (w_bw * 1e3) +
                        ni * (t.wt / (double)q.block) / (ws_bw * 1e3);
      if (i > 0 && tiles_per_loop <= 2 && c_prev > ll) {
        per_loop += c_prev - ll; // tile i-1's mm2 not hidden by tile i's load
      }
      c_prev = cc;
      l_last = ll;
    }
    if (tiles_per_loop <= 2 || chunked) {
      per_loop += c_prev; // tail mm2 fully exposed: nothing left to prefetch
    } else if (c_prev > l_last) {
      per_loop += c_prev - l_last;
    }
    exposed_us = per_loop * nloops;
  }
  if (bytes_out) {
    *bytes_out = w_bytes + ws_bytes + act_bytes + out_bytes;
  }
  if (cmds_out) {
    *cmds_out = cmds;
  }
  const double base = gdma_us > issue_us ? gdma_us : issue_us;
  return base + exposed_us;
}

// GDMA speed guard (opt-B1): reject a tiling whose strided output-store run is
// so short that the store craters (measured 5.0/9.8/12.4/21.2 GB/s at
// 512/1024/1536/2048B runs). The floor is ~50% of the contiguous roof: 1024B
// runs are rejected, 2048B pass. A single-span tiling whose opt-B out_block
// fits stores full rows contiguously, so it always passes. pick_tilings retries
// WITHOUT the guard if it would empty the candidate set, so it can never turn a
// feasible shape into "fits no tiling".
bool speed_ok(const Query &q, const Tiling &t, const Calib &c) {
  // Every strided store writes a column slice of out_g: pitch = one full row.
  const double pitch = q.n * (double)q.asz;
#if !defined(__tpub_9_3_rv__)
  const int obc = obc_n(q, t);
  if (t.wt >= q.k && obc > 0) {
    if (obc >= q.n) {
      return true; // opt-B: contiguous full-row store, always passes
    }
    // opt-Bc: guard the RUN length only (a 256-wide chunk still craters at
    // 5 GB/s), not the pitch. Passing pitch == run makes bw_store_gbs apply the
    // run-length curve alone: an absolute floor on the real (large-pitch) rate
    // would reject every large-N shape - gate N9728 measures 12.8 GB/s at
    // pitch/run 4.75 and gate_up N19456 10.9 at 9.5 - and throw them back onto
    // the multi-span two-pass weight stream the board measured 21-35% SLOWER.
    // Whether the chunk store is worth its bytes is cost_us' job.
    const double run = obc * (double)q.asz;
    return bw_store_gbs(run, run, true, c) >= 0.5 * c.bw_contig;
  }
#endif
  if (t.n_tile < q.n) { // strided column-slice store
    const double run = t.n_tile * (double)q.asz;
    if (bw_store_gbs(run, pitch, true, c) < 0.5 * c.bw_contig) {
      return false; // store below ~50% of the contiguous roof
    }
  }
  return true;
}

// K tiles worth trying: the divisors of K that are multiples of `block`,
// largest first, floored at min_ktile.
int ktile_candidates(const Query &q, int *out, int max_out) {
  int n = 0;
  const int kt_min = min_ktile(q.block);
  for (int div = 1; q.k / div >= kt_min && n < max_out; ++div) {
    if (q.k % div != 0) {
      continue;
    }
    const int kt = q.k / div;
    if (kt % q.block != 0) {
      continue;
    }
    out[n++] = kt;
  }
  return n;
}

// mm2 K spans worth trying at a given ktile: the multiples of ktile that divide
// K, largest first. wt = K makes both the weight and the weight-scale loads
// fully contiguous and minimises the mm2 count, so it is the preferred end.
int wt_candidates(const Query &q, int kt, int *out, int max_out) {
  int n = 0;
  const int nchunks = q.k / kt;
  for (int div = 1; div <= nchunks && n < max_out; ++div) {
    if (nchunks % div != 0) {
      continue;
    }
    out[n++] = kt * (nchunks / div); // descending
  }
  return n;
}

// m_tile values worth trying: only those that change the weight-pass count,
// since passes = div_up(m_slice, m_tile) is what the traffic scales with. Each
// is rounded up to a LANE_NUM multiple - the folded resident buffers are sliced
// at row offset ci*m_tile, which has to land on NPU 0.
int mtile_candidates(const Query &q, int *out, int max_out) {
  int n = 0;
  for (int p = 1; p <= q.m_slice && n < max_out; ++p) {
    int mt = div_up(div_up(q.m_slice, p), 16) * 16;
    if (mt < 16) {
      mt = 16;
    }
    if (n > 0 && out[n - 1] == mt) {
      continue; // same pass count as the previous candidate
    }
    out[n++] = mt;
  }
  return n;
}

// Necessary condition on the per-lane LMEM footprint, used to prune candidates
// before paying a check_mem - and, on the dynamic path, before baking a tiling
// into the firmware payload where nothing can retry.
//
// check_mem is an allocator *model* and it is optimistic at the extremes. At
// M=4096/K=1024/N=1024/4 cores it accepted m_tile=1024 with ktile=1024, whose
// quantization scratch alone is 3*1024*1024*4 B over 16 lanes = 786 KB/lane
// against 256 KB/lane of LMEM; the real device compile then failed local
// address assignment, which the JIT reports silently because
// PplLocalAddrAssignErr is one of the codes ppl_jit.cpp swallows.
//
// The bound is physical, not fitted. The .pl bills three fp32 scratch buffers
// (x_f32, abs_f32, q_f32) for the quantization phase, but abs_f32 is dead by
// the time q_f32 is written - the chain is cast -> fabs -> pool -> scale ->
// fmul(q_f32, x_f32, inv) -> cast to fp4 - so only TWO are live at the peak.
// The quantization and mm2 phases do not overlap, so the peak is the persistent
// term plus the larger of the two: the same shape as dqfp4_fits() in the .pl
// with the scratch halved. Against the four tilings the real compiler has
// adjudicated for these shapes it separates them exactly, on a 245,760 B/lane
// budget (256 KB minus the .pl's 16 KB bank-padding guard):
//   accepted, and ran correct:  m256/n1024/kt1280 -> 213,504 B/lane
//                               m352/n1024/kt1024 -> 192,192 B/lane
//   rejected, and the compiler rejected them too:
//                               m512/n512/kt1024  -> 279,552 B/lane
//                               m1024/n256/kt1024 -> 559,104 B/lane
// It stays a *bound*: check_mem plus the launch retry remain the authority, and
// this only stops the search from proposing the impossible.
bool budget_ok(const Query &q, const Tiling &t, int lanes, int lane_bytes) {
  const int ml = div_up(t.m_tile, lanes);
  const int nl = div_up(t.n_tile, lanes);
  const int ssz = 1; // fp8e4m3 and e8m0 are both one byte
  // Persistently live: the folded resident codes and block scales (m_tile rows,
  // over the WHOLE K - they stay resident so the N loop never re-quantizes),
  // the weight and weight-scale tiles (n_tile rows over one wt span), and the
  // fp32 accumulator plus the output tile (m_tile x n_tile).
  const int resident = ml * (q.k / 2 + (q.k / q.block) * ssz);
  // Resident-code cap (board-calibrated 2026-11-05/06, root cause pinned by
  // the AddressAssign dump --debug-only=addr-assign). The sum below is NOT the
  // whole story: the quantization phase allocates its chunk buffers over the
  // WHOLE K (opt-4 M-chunks of mqc = max(16, m_tile*kt/K) rows), so once
  // m_tile*kt < 16*K (K=12288 @ m256: every kt) the fp32 chunk pair costs
  // 2*K*4 B/lane and the ping-pong activation tile 2*K*2, INDEPENDENT of kt.
  // Device truth at K=12288/m256: resident 110,592 + quant-phase 147,456 +
  // xq_c/xs_c/inv ~10K = ~268K > 262,144 physical - dead for EVERY kt/Nc/wt
  // (measured RC=17 at raw model sums 202,752 / 228,096 / 233-237,568), while
  // K=9728/m256 peaks ~222K and runs (4B down, board-proven at a 244,224
  // modelled sum). The modelled quant term (m_tile*kt products) undercounts
  // the mqc-clamped whole-K buffers, so no modelled total separates them -
  // the resident size does: reject m-tile rungs whose resident codes exceed
  // 40% of the lane budget (98,304 B; K<=10,922 at m256, K<=5,461 at m512).
  // Campaign K<=9728 keeps resident <=87,552 (35.6%) => zero impact on any
  // verified shape; K=12288 falls to m128 (resident 55,296, quant chunks
  // still 16 clamped rows but the resident leaves room: peak ~213K, board
  // verified 2601 us). Only budget_ok gets this cap - oblock_fits_n must
  // keep mirroring the kernel's dqfp4_ob_fits EXACTLY (F30). Making m256
  // reachable at K>=12288 needs kt-chunked quant loads instead of whole-K
  // M-chunks (opt-4 rework) - see opt-summary §10.14 Fix-4'.
  if (resident * 5 > lane_bytes * 2) {
    return false;
  }
  // Mirrors dqfp4_fits in the .pl exactly (F30). opt-2: a single K span
  // (wt == K) emits the activation dtype straight out of the mm2, so there is
  // no fp32 accumulator to bill. opt-1: that single-span classic/TDI path runs
  // the flat pipelined N loop, where enable_pipeline() ping-pongs the weight /
  // weight scale AND out_local (a single out_local races with the deferred
  // store on the board), so pbuf doubles the whole mm2 term. n_tile is
  // therefore capped where two copies of weight+output fit (the 768 rung). The
  // RV build rotates one buffer, never doubles.
  const int accb = (t.wt < q.k || q.bias_dtype == 2) ? 4 : 0;
#if defined(__tpub_9_3_rv__)
  const int pbuf = 1;
#else
  const int pbuf = (t.wt >= q.k) ? 2 : 1;
#endif
  // Bias (mirrors dqfp4_fits): the per-tile bias row (sub_bias, ping-ponged
  // with the N loop). The fp32 accumulator for bias_dtype==2 is already billed
  // via accb above.
  const int asz_bias = (q.bias_dtype == 2) ? 4 : q.asz;
  const int bias_tile = (q.bias_dtype > 0) ? pbuf * t.n_tile * asz_bias : 0;
  const int mm = pbuf * nl * (t.wt / 2 + (t.wt / q.block) * ssz) +
                 pbuf * ml * t.n_tile * (accb + q.asz) + bias_tile;
  // Peak of the quantization phase: two live fp32 buffers of m_tile x ktile.
  // opt-4: the classic single-span path quantizes in M-chunks of mqc =
  // m_tile*ktile/K rows over the WHOLE K, so its scratch is mqc*K =
  // m_tile*ktile
  // - the same product this already bills - just loaded as one contiguous run
  // per chunk instead of a strided kt-wide slice. opt-5: that M-chunk loop is
  // now pipelined, so enable_pipeline() ping-pongs the activation tile x_local,
  // adding one copy of ml*ktile*asz (mirrors abuf in dqfp4_fits). Multi-span
  // keeps the unpipelined K-chunk loop, so it adds nothing.
  int quant = 2 * ml * t.ktile * 4;
#if !defined(__tpub_9_3_rv__)
  if (t.wt >= q.k) {
    quant += ml * t.ktile * q.asz;
  }
#endif
  // opt-B: a single-span classic tiling is feasible in EITHER store mode - the
  // kernel assembles a resident [m_tile, N] out_block (contiguous full-row
  // store; out_block + a single out_local) when that fits, else the ping-ponged
  // strided store above. Mirrors dqfp4_fits / dqfp4_ob_fits (F30).
#if !defined(__tpub_9_3_rv__)
  if (t.wt >= q.k) {
    const int mm_ob = 2 * nl * (t.wt / 2 + (t.wt / q.block) * ssz) +
                      ml * (q.n * q.asz + t.n_tile * q.asz) +
                      ((q.bias_dtype > 0) ? q.n * asz_bias : 0);
    if (resident + (mm_ob > quant ? mm_ob : quant) <= lane_bytes) {
      return true;
    }
  }
#endif
  return resident + (mm > quant ? mm : quant) <= lane_bytes;
}

// Joint search over (m_tile, n_tile, ktile, wt), ranked by modelled cost. They
// are coupled through LMEM: the quantization scratch scales with m_tile * ktile
// and the weight tile with n_tile * wt, so a bigger m_tile forces a smaller
// ktile - which is exactly why picking the largest feasible ktile first and
// letting the kernel's ladders choose m_tile and wt under it cannot reach the
// one-pass, full-K-span tiling.
//
// The caller gets a ranked list, not a single answer, because check_mem can
// still be optimistic: the static path walks the list until a launch succeeds.
int pick_tilings(const Variant &v, const Query &q, int pinned_ktile,
                 Tiling *out, int max_out) {
  // 768 is the largest rung whose weight AND output both fit two ping-pong
  // copies in LMEM at wt=K (1024 does not); it gives a 1536B store run (~15
  // GB/s) vs 512's 1024B (~10 GB/s). See speed_ok / budget_ok.
  static const int kNTiles[] = {1024, 768, 512, 256, 128, 64};
  const int kNTileCount = (int)(sizeof(kNTiles) / sizeof(kNTiles[0]));
  const Calib calib = default_calib();
  const int pin_m = env_int("PPL_DQFP4_MTILE", 0);
  const int pin_n = env_int("PPL_DQFP4_NTILE", 0);
  const int pin_wt = env_int("PPL_DQFP4_WT", 0);
  // PPL_DQFP4_KTILE: env probe for the ktile axis (the op attribute ktile,
  // routed through pinned_ktile, still wins) - same override pattern as the
  // MTILE/NTILE/WT pins above.
  const int pin_kt = env_int("PPL_DQFP4_KTILE", 0);
  int npu_num = 0, npu_size = 0;
  get_chip_info(&npu_num, &npu_size); // 84X2: 16 lanes, 256 KB per lane
  const int lanes = npu_num > 0 ? npu_num : 16;
  const int lane_bytes = (npu_size > 0 ? npu_size : 262144) - 16384;

  int mts[64];
  int nmts = pin_m > 0 ? 1 : mtile_candidates(q, mts, 64);
  if (pin_m > 0) {
    mts[0] = pin_m;
  }
  int kts[64];
  int nkts;
  const int kt_pin = pinned_ktile > 0 ? pinned_ktile : pin_kt;
  if (kt_pin > 0 && kt_pin < q.k) {
    kts[0] = kt_pin;
    nkts = 1;
  } else {
    nkts = ktile_candidates(q, kts, 64);
  }

  struct Scored {
    Tiling t;
    double cost;
    // Tie-break key: among exactly-equal model costs prefer fewer commands.
    // cost_us' issue term sits under max(gdma, issue), so on byte-bound shapes
    // every ktile variant of one structure models to the SAME cost (K=12288:
    // eight ktiles, 896..5824 cmds, all 1523.0 us) - the ranking must still
    // order them deterministically by the work the model does not price.
    double cmds;
  };
  Scored scored[kMaxScored];
  int nscored = 0;
  const bool scan_all =
      env_int("PPL_DQFP4_SCAN_ALL_NTILES", DQFP4_SCAN_ALL_NTILES) != 0;
  // Two passes (opt-B1): first WITH the GDMA speed guard, then - only if that
  // leaves nothing feasible - WITHOUT it, so a shape whose sole LMEM-feasible
  // n_tile has a short store run still gets a tiling instead of "fits no
  // tiling".
  for (int pass = 0; pass < 2 && nscored == 0; pass++) {
    const bool guard = (pass == 0);
    for (int i = 0; i < nmts && nscored < kMaxScored; i++) {
      for (int j = 0; j < nkts && nscored < kMaxScored; j++) {
        // Largest wt first (contiguous weight/ws loads, fewest mm2), then the
        // largest n_tile that fits. n_tile is NOT free: it sets the
        // output-store run length (n_tile*asz at an N*asz pitch), and a short
        // run craters the store (9.8 GB/s at 1024B vs 21.2 at 2048B, measured)
        // - so cost_us now prices it and speed_ok floors it, replacing the old
        // "the store is at 99.3% of the roof, nothing left there" assumption
        // (which was wrong).
        int wts[16];
        const int nwts = pin_wt > 0 ? 1 : wt_candidates(q, kts[j], wts, 16);
        if (pin_wt > 0) {
          wts[0] = pin_wt;
        }
        Tiling t{0, 0, 0, 0};   // largest feasible n_tile (either store mode)
        Tiling tob{0, 0, 0, 0}; // largest n_tile in the opt-B/opt-Bc block mode
        // Shallow-loop alternative: the largest feasible n_tile that still
        // gives >= 3 N-loop iterations. cost_us's exposed-mm2 term penalizes a
        // 1-2 iteration loop (nothing to prefetch: k/v_proj N=1024 at n_tile
        // 768 exposed 30 of 43.6 us mm2 on the board), but the penalty can
        // only take effect if a deeper rung is actually scored.
        Tiling tdeep{0, 0, 0, 0};
        // Full-row alternative: the largest feasible n_tile whose COMPLETE
        // [m_tile, N] out_block fits, i.e. the classic opt-B with ONE
        // contiguous full-row store at the DDR roof. Distinct from tob, which
        // since opt-Bc also accepts a COLUMN-CHUNK block: a chunk store is
        // strided, and at the pitch/run ratios the mid-N shapes have it
        // measures well below the roof (q N4096 pitch/run 2 -> 33.7 GB/s but
        // down N2560 -> 26.0 and gate N9728 -> 12.8), so the search must see
        // the full-row point too or it silently trades a contiguous store for a
        // strided one (board: q +3%, down +3% when n256/n64 full-row lost to
        // n512/n128 chunked).
        Tiling tfull{0, 0, 0, 0};
        // Widest-chunk alternative: the largest feasible n_tile whose opt-Bc
        // column chunk is WIDER than the 2048 rung (ideally N/2, i.e. two
        // chunks and no narrow tail). The strided-write rate is set by
        // pitch/run, so this is the point the store curve likes best: gate
        // N9728 measures 8-12 GB/s at Nc=2048 (pitch/run 4.75) but the ratio-2
        // pattern measured 18.5-30.3 GB/s on q. It needs its own candidate
        // because the n_tile scan stops at the first feasible block-mode rung
        // (tob) and the wide chunk only fits at a NARROWER n_tile (gate:
        // Nc=4864 needs n_tile<=256, 232,960 B/lane; at n512 the same block is
        // 262,656 and does not fit).
        Tiling twide{0, 0, 0, 0};
        int wide_ob = 0; // widest chunk seen at any rung (fallback)
        Tiling wide_cand{0, 0, 0, 0};
        for (int a = 0; a < nwts && t.wt == 0; a++) {
          const bool ob_scope = (wts[a] >= q.k); // opt-B applies to single span
          int last_nt = 0; // dedup of the clamped rungs, see below
          for (int c = 0; c < kNTileCount; c++) {
            // Keep scanning below the first feasible n_tile until the out_block
            // candidate is found too (oblock n_tile <= any-mode n_tile, so it
            // can only be smaller): the strided and out_block modes trade
            // n_tile against store bandwidth, and cost_us must see both to rank
            // them. Same for the deep-rung candidate (<= both).
            if (!scan_all && t.wt != 0 && tdeep.wt != 0 &&
                (!ob_scope ||
                 (tob.wt != 0 && tfull.wt != 0 && twide.wt != 0))) {
              break;
            }
            // Clamp every rung to the widest n_tile the shape can express: the
            // kernel computes n_tile = min((n_tile_req / 16) * 16, N), so rungs
            // above N collapse onto the 16-aligned N - mirrored here - and an
            // N below the 64 rung still yields that one candidate instead of
            // emptying the set. Qwen3.5's in_proj_a/b (N=16/32) used to skip
            // every rung here and die as "fits no tiling in LMEM" with LMEM
            // never consulted (their footprint is ~30% of the budget). Dedup
            // keeps the scored set and its order identical to the old
            // "nt > q.n -> skip" rule for N >= 64 - the clamped duplicates
            // land exactly where the skip fired before - so no existing
            // shape's ranking or share of the kMaxScored slots changes.
            // N < 16 clamps the rungs onto a 16-row LMEM block (not zero):
            // the kernel then runs the REAL narrow N - the BQ_MM2_NT_FP4
            // instruction takes R_col_num = N < 16 (cmodel-verified
            // 2026-11-06: M1024/M1 K2048 N=1 numerics green through the raw
            // path, no host padding), the [m_tile, N] output store is fully
            // contiguous, and the single weight row starts at NPU 0.
            const int n_cap = (q.n < 16) ? 16 : (q.n / 16) * 16;
            const int nt =
                pin_n > 0 ? pin_n : (kNTiles[c] < n_cap ? kNTiles[c] : n_cap);
            if (pin_n <= 0 && (nt < 16 || nt == last_nt)) {
              continue; // below LANE_NUM, or a duplicate of a wider rung
            }
            last_nt = nt;
            const Tiling cand{mts[i], nt, kts[j], wts[a]};
            if (q.k % cand.wt != 0 || cand.wt % cand.ktile != 0) {
              continue;
            }
            if (budget_ok(q, cand, lanes, lane_bytes) && v.fits(q, cand) == 0 &&
                (!guard || speed_ok(q, cand, calib))) {
              if (t.wt == 0) {
                t = cand;
              }
              if (scan_all) {
                // exhaustive: every feasible rung is a candidate, ranked by
                // cost_us below - no representative-point guessing.
                if (nscored < kMaxScored) {
                  scored[nscored].t = cand;
                  scored[nscored].cost =
                      cost_us(q, cand, calib, nullptr, &scored[nscored].cmds);
                  nscored++;
                }
                if (pin_n > 0) {
                  break;
                }
                continue;
              }
              if (tdeep.wt == 0 && div_up(q.n, nt) >= 3) {
                tdeep = cand;
              }
              if (ob_scope && tfull.wt == 0 && obc_n(q, cand) >= q.n) {
                tfull = cand; // full-row block fits: one contiguous store
              }
              if (ob_scope) {
                const int obw = obc_n(q, cand);
                if (obw > 0 && obw < q.n) {
                  // <= 2 chunks is the target; the old "obw > 2048" test
                  // latched onto n512/Nc=2432 on gate (board 1102us) and the
                  // scan then broke out before reaching n256/Nc=4864 (board
                  // 919.8us).
                  if (obw * 2 >= q.n) {
                    if (twide.wt == 0) {
                      twide = cand;
                    }
                  } else if (obw > wide_ob) {
                    wide_ob = obw; // fallback: the widest chunk seen anywhere
                    wide_cand = cand;
                  }
                }
              }
              if (ob_scope && tob.wt == 0) {
                const int ob = obc_n(q, cand);
                // opt-Bc: the pipelined tile loop restarts at every chunk, so a
                // chunk that only holds 1-2 tiles pays the shallow-loop penalty
                // once PER CHUNK (cost_us) - keep scanning down for a rung
                // whose chunk loop is at least 3 deep. The classic full-row
                // opt-B (ob == q.n) loops over the whole N and needs no such
                // floor (tdeep already covers the shallow-loop case there).
                if (ob > 0 && (ob >= q.n || div_up(ob, nt) >= 3)) {
                  tob = cand;
                }
              }
            }
            if (pin_n > 0) {
              break; // pinned: one shot, no fallback
            }
          }
        }
        if (twide.wt == 0 && wide_ob > 0) {
          twide =
              wide_cand; // no rung halved the row: take the widest available
        }
        if (t.wt == 0) {
          continue;
        }
        if (scan_all) {
          continue; // every feasible rung is already scored
        }
        scored[nscored].t = t;
        scored[nscored].cost =
            cost_us(q, t, calib, nullptr, &scored[nscored].cmds);
        nscored++;
        // The opt-B candidate (smaller n_tile, contiguous full-row store) is a
        // different point in the trade-off space - score it too so cost_us can
        // rank it against the strided-mode candidate.
        if (tob.wt != 0 && tob.n_tile != t.n_tile && nscored < kMaxScored) {
          scored[nscored].t = tob;
          scored[nscored].cost =
              cost_us(q, tob, calib, nullptr, &scored[nscored].cmds);
          nscored++;
        }
        // Score the full-row (contiguous store) candidate too, when distinct:
        // it is the only point in the space whose store is NOT strided, and on
        // the measured write curve that is worth up to 2x a chunk store.
        if (tfull.wt != 0 && nscored < kMaxScored && tfull.n_tile != t.n_tile &&
            (tob.wt == 0 || tfull.n_tile != tob.n_tile) &&
            (tdeep.wt == 0 || tfull.n_tile != tdeep.n_tile)) {
          scored[nscored].t = tfull;
          scored[nscored].cost =
              cost_us(q, tfull, calib, nullptr, &scored[nscored].cmds);
          nscored++;
        }
        // Score the widest-chunk candidate too (when distinct): same store
        // bytes as tob but a longer run, so cost_us ranks it purely on the
        // measured (run, pitch/run) write curve.
        if (twide.wt != 0 && nscored < kMaxScored && twide.n_tile != t.n_tile &&
            (tob.wt == 0 || twide.n_tile != tob.n_tile) &&
            (tfull.wt == 0 || twide.n_tile != tfull.n_tile) &&
            (tdeep.wt == 0 || twide.n_tile != tdeep.n_tile)) {
          scored[nscored].t = twide;
          scored[nscored].cost =
              cost_us(q, twide, calib, nullptr, &scored[nscored].cmds);
          nscored++;
        }
        // Score the deep-rung candidate too (when distinct), so the exposed-mm2
        // penalty can rank a >=3-iteration loop against a shallow one.
        if (tdeep.wt != 0 && tdeep.n_tile != t.n_tile && nscored < kMaxScored &&
            (tob.wt == 0 || tdeep.n_tile != tob.n_tile)) {
          scored[nscored].t = tdeep;
          scored[nscored].cost =
              cost_us(q, tdeep, calib, nullptr, &scored[nscored].cmds);
          nscored++;
        }
      }
    }
  }
  // Insertion sort: nscored is small and this runs once per layer at compile
  // time, but a layer with a pinned shape is probed repeatedly by check_mem's
  // memo table anyway, so keep it cheap and deterministic. Order key is
  // (cost, cmds): exact cost ties - the byte-bound ktile clones, whose issue
  // term is masked by max(gdma, issue) - resolve toward fewer commands, i.e.
  // the largest feasible ktile of a structure.
  for (int a = 1; a < nscored; a++) {
    const Scored key = scored[a];
    int b = a - 1;
    while (b >= 0 &&
           (scored[b].cost > key.cost ||
            (scored[b].cost == key.cost && scored[b].cmds > key.cmds))) {
      scored[b + 1] = scored[b];
      b--;
    }
    scored[b + 1] = key;
  }
  // Truncate with structural dedup: the kMaxRanked slots are the static path's
  // launch-retry ladder, whose whole purpose is to survive the device
  // allocator rejecting the head - so the slots must cover structurally
  // DISTINCT LMEM layouts. (m_tile, n_tile, wt) is the structural key: it
  // fixes the resident codes, the weight/ws tiles, the store mode and the
  // out/acc buffers, while ktile only rescales the quant scratch. At K=12288
  // the eight slots all went to ktile clones of one point and every retry died
  // on the same device-side "local mem not enough". Keeping the top-ranked
  // entry per key leaves ranked[0] unchanged (the head is always the first
  // entry of its own key), so every shape whose head launches today keeps its
  // exact tiling.
  int n = 0;
  for (int a = 0; a < nscored && n < max_out; a++) {
    const Tiling &t = scored[a].t;
    bool dup = false;
    for (int b = 0; b < n; b++) {
      if (out[b].m_tile == t.m_tile && out[b].n_tile == t.n_tile &&
          out[b].wt == t.wt) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      out[n++] = t;
    }
  }
  return n;
}

int launch(const Variant &v, const Query &q, const Tiling &t) {
  return v.launch(q.out, 0, q.x, q.w, q.ws, q.bias, q.gxs, q.gws, q.m, q.k, q.n,
                  q.core_num, q.block, t.ktile, t.m_tile, t.n_tile, t.wt, 0);
}

[[noreturn]] void fail(const char *why, const Query &q, const Variant *v) {
  printf("Error: dyn_bq_mm2_fp4 %s (M=%d K=%d N=%d block=%d core_num=%d "
         "variant=%s)\n",
         why, q.m, q.k, q.n, q.block, q.core_num, v ? v->name : "none");
  fflush(stdout);
  exit(-1);
}

// Why pick_tilings came back empty. With the rung clamp in place, N >= 16
// always forms candidates, so an empty set there means the LMEM budget or
// check_mem rejected every combination. (N < 16 no longer empties the set:
// the n_cap clamp puts every rung onto a 16-row block and the kernel runs the
// real narrow N - cmodel-verified 2026-11-06 - so an empty set means LMEM
// for every combination, whatever N is.)
const char *no_tiling_why(const Query &q) {
  (void)q;
  return "fits no tiling in LMEM; reduce M/N/K or the block size";
}

void trace(const char *stage, const Query &q, const Variant &v,
           const Tiling &t) {
  if (!getenv("PPL_DQFP4_DEBUG")) {
    return;
  }
  double bytes = 0.0, cmds = 0.0;
  const double cost = cost_us(q, t, default_calib(), &bytes, &cmds);
  printf(
      "[dyn_bq_mm2_fp4] %s variant=%s M=%d K=%d N=%d block=%d core_num=%d "
      "gxs=%g gws=%g | m_tile=%d n_tile=%d ktile=%d wt=%d passes=%d chunks=%d "
      "spans=%d mm2=%d | %.2f MB/core %.0f cmds -> model %.1f us\n",
      stage, v.name, q.m, q.k, q.n, q.block, q.core_num, q.gxs, q.gws, t.m_tile,
      t.n_tile, t.ktile, t.wt, div_up(q.m_slice, t.m_tile),
      div_up(q.m_slice, t.m_tile) * (q.k / t.ktile), q.k / t.wt,
      div_up(q.m_slice, t.m_tile) * div_up(q.n, t.n_tile) * (q.k / t.wt),
      bytes / 1e6, cmds, cost);
  fflush(stdout);
}

// Shared prologue: specs -> query -> variant. Exits the process on a shape or
// dtype the kernel cannot serve, which is how the sibling PPL apis report a
// codegen-time failure.
struct Prepared {
  Query q;
  const Variant *v;
  int id;
};

Prepared prepare(void *param, void *input, void *output) {
  const auto *spec = (const dyn_bq_mm2_fp4_spec_t *)param;
  const auto *in_spec = (const tensor_spec_t *)input;
  const auto *out_spec = (const tensor_spec_t *)output;
  Prepared p{};
  p.q = query_of(in_spec, out_spec, spec);
  p.id = variant_of(in_spec, spec);
  p.v = p.id >= 0 ? &kVariants[p.id] : nullptr;
  const Query &q = p.q;
  if (q.m <= 0 || q.k <= 0 || q.n <= 0) {
    fail("has an empty tensor", q, p.v);
  }
  if (spec->block != 16 && spec->block != 32 && spec->block != 64 &&
      spec->block != 128) {
    fail("needs block 16/32/64/128", q, p.v);
  }
  if (q.k % q.block != 0) {
    fail("needs K to be a multiple of block", q, p.v);
  }
  if (!(spec->global_x_scale > 0.0f)) {
    fail("needs global_x_scale > 0", q, p.v);
  }
  if (!(spec->global_w_scale > 0.0f)) {
    fail("needs global_w_scale > 0", q, p.v);
  }
  if (p.id < 0) {
    // Only bf16/fp16 activations - which also fix the output dtype - and
    // fp8e4m3 or e8m0 block scales are supported.
    fail("has an unsupported activation or scale dtype", q, nullptr);
  }
  return p;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

// Static path: decide the tiling and launch through the generated host entry,
// which JIT-compiles the kernel on first use.
void api_dyn_bq_mm2_fp4_global(void *param, size_t param_size, void *input,
                               void *output) {
  (void)param_size;
  const auto *spec = (const dyn_bq_mm2_fp4_spec_t *)param;
  const Prepared p = prepare(param, input, output);
  Tiling ranked[kMaxRanked];
  const int n = pick_tilings(*p.v, p.q, spec->ktile, ranked, kMaxRanked);
  if (n == 0) {
    fail(no_tiling_why(p.q), p.q, p.v);
  }
  // Walk the ranking instead of trusting its head: check_mem is an allocator
  // model, and the generated entry re-runs it and returns non-zero *without
  // launching* when the real assignment fails, so a false positive costs one
  // attempt rather than the layer.
  for (int i = 0; i < n; i++) {
    trace("launch", p.q, *p.v, ranked[i]);
    if (launch(*p.v, p.q, ranked[i]) == 0) {
      return;
    }
  }
  fail("failed local address assignment for every candidate tiling", p.q, p.v);
}

// Dynamic path: the tiling is decided here, at compile time, and baked into the
// firmware payload; the ctrl on device only refreshes addresses and shapes.
// Returns the payload length, and with buffer == nullptr the length it would
// write - SubnetIr asserts the two agree, so both have to be exact. int64_t
// matches the ppl_dyn_backend_api_t this symbol gets cast to.
int64_t api_dyn_dyn_bq_mm2_fp4_global(void *param, void *input, void *output,
                                      void *buffer) {
  const auto *spec = (const dyn_bq_mm2_fp4_spec_t *)param;
  const Prepared p = prepare(param, input, output);
  if (!buffer) {
    return (int64_t)(kPayloadHeader + p.v->param_size);
  }
  Tiling ranked[kMaxRanked];
  const int n = pick_tilings(*p.v, p.q, spec->ktile, ranked, kMaxRanked);
  if (n == 0) {
    fail(no_tiling_why(p.q), p.q, p.v);
  }
  // No retry here: the device has no allocator to consult at runtime, so the
  // head of the ranking is baked in. budget_ok() is what makes that safe: it
  // bounds the peak per-lane footprint physically, where check_mem alone was
  // optimistic enough to propose a tiling the device compile rejects.
  const Tiling t = ranked[0];
  trace("dyn", p.q, *p.v, t);
  memset(buffer, 0, kPayloadHeader);
  ((int32_t *)buffer)[0] = p.id;
  // fill_*_struct re-runs the memoized oracle to obtain the local addresses and
  // then memcpy's the generated api struct; it returns the struct size.
  const int wrote = p.v->fill_struct(
      p.q.out, 0, p.q.x, p.q.w, p.q.ws, p.q.bias, p.q.gxs, p.q.gws, p.q.m,
      p.q.k, p.q.n, p.q.core_num, p.q.block, t.ktile, t.m_tile, t.n_tile, t.wt,
      0, (char *)buffer + kPayloadHeader);
  return (int64_t)(kPayloadHeader + (size_t)wrote);
}

#ifdef __cplusplus
}
#endif

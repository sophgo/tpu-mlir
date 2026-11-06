//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

// dyn_bq_mm2_fp4: W4A4 block-quantized matmul with in-kernel dynamic
// quantization of the activation. bm1684x2 (cv84x6) only.
//
// Ported from ppl_operator cpp/math/dyn_quant_fp4_matmul (commit be5e550),
// which is where the original correctness evidence lives: 25/25 cases EQUAL
// against the dyn_quant_fp4_matmul.py golden on both the classic (TDI) and the
// RV instruction path, plus an end-to-end host-API run. Every delta introduced
// by this port is marked "PplBackend port:" below.
//
// DIVERGENCE: this copy now takes two extra kernel arguments, m_tile_req and
// n_tile_req, so its ABI is 15 scalars where ppl_operator's is 13. Both default
// to the in-kernel ladders when passed 0, so the compute path and every
// numerical result are unchanged - only who picks the tiles moved. Mirroring it
// back means the same two arguments plus a joint search in
// ppl_dyn_quant_fp4_matmul_async; until then the ppl_operator regression still
// exercises the ladder-only tiling (m_tile <= 64).
//
// Needs a ppl toolchain that carries the fp4 block-quant matmul, i.e. at or
// after the ppl change "feat: add dyn_bq_mm_fp4 for 84x2":
//   - tiu::fmm2_bq_f4 with a *scalar* requant operand (float os),
//   - MM2FpBqFp4Op::emitBM1684x2 for the classic path,
//   - DT_FP4 in the rvt_api PRECISION() switch for the rv path.
//
// NO BACKTICKS AND NO DOLLAR SIGNS ANYWHERE IN THIS FILE, comments included.
// The static build embeds the whole source in libppl_host.so and hands it to
// 'sh -c' at run time: ppl_jit.cpp:269 wraps it with std::quoted, which escapes
// quotes and backslashes but leaves the two characters the shell still expands
// inside double quotes. Either one starts a substitution and the JIT dies with
// a shell syntax error that surfaces as a bogus "local address assignment"
// failure plus a constant retry code. Use single quotes for emphasis.

#include "ppl.h"
#include "ppl_wrapper_func.h"

using namespace ppl;

// PplBackend port: lib/PplBackend/build.sh compiles every src/*.pl for all
// seven chip targets, so the bm1684x2-only body is guarded and the other
// chips get linkable no-op stubs at the bottom of this file (same shape
// as w8a8_block_matmul.pl).
#if defined(__bm1684x2__)

// Kernel arguments (the four variants below share them):
//
//   x       : activation, (1, M, 1, K), bf16 or fp16, in global memory
//   w       : weight, fp4 (e2m1) packed two per byte, (1, N, 1, K/2) as uint8
//   ws      : weight block scale, (1, N, 1, K/block), fp8e4m3 (kernels
//             dyn_bq_mm2_fp4_{bf16,fp16}) or e8m0/uint8 (kernels
//             dyn_bq_mm2_fp4_{bf16,fp16}_e8m0). The instruction requires
//             xs.dtype == ws.dtype, so the activation block scale follows ws.
//   out     : result, same dtype as x, (1, M, 1, N)
//   block   : fp4 quantization block, 16/32/64/128, must divide K
//   ktile   : K tile, must divide K and be a multiple of block; <= 0 or >= K
//             means "one tile" (the whole K)
//   core_num: cores to split M over; the host passes get_core_num() and the
//             launch grid is sized to it
//   wt_req  : host-chosen mm2 K span; must be a multiple of ktile and divide
//             K. <= 0 falls back to the in-kernel doubling ladder.
//   m_tile_req, n_tile_req : host-chosen tile sizes, both rounded down to a
//             LANE_NUM multiple. <= 0 falls back to the in-kernel ladders,
//             which is what __TEST__ passes and what the ppl_operator copy of
//             this kernel still does (see the divergence note at the top).
//             The host picks them with a joint search over
//             (m_tile, n_tile, ktile) - see pick_tilings in
//             src/dyn_bq_mm2_fp4.cpp - because the three are coupled through
//             LMEM and the traffic optimum is not reachable by maximising
//             ktile first.
//   xq, dump_xq : verification-only dump of the quantized activation. The
//             host API passes dump_xq = 0 (and no buffer), which skips the
//             store; __TEST__ passes 1 so the golden model can be driven from
//             the codes the device really produced.
//
// Per row m and per K-block g, the activation is quantized on device with the
// usual two-level (NVFP4-style) scaling: 'global_x_scale' is part of the
// *quantization*, so the stored fp4 codes represent x/global_x_scale, and the
// same value then cancels it again through the requant operand:
//   amax[m,g] = max_k |x[m, g*block + k]|
//   s[m,g]    = max(amax[m,g], EPS) / (FP4_MAX * global_x_scale)
//   xs[m,g]   = fp8e4m3(s[m,g])            <- stored block scale, fp8 kernels
//             = e8m0(2^ceil(log2(s[m,g])))  <- stored block scale, e8m0 kernels
//   xq[m,k]   = fp4(x[m,k] / (fp32(xs[m,g]) * global_x_scale))
// The block scale is what positions the codes: |xq| <= FP4_MAX for any
// global_x_scale, because the global scale divides x and s in the same measure.
// The matmul is the block-quant instruction, whose requant operand carries the
// global activation scale back:
//   acc[m,n]  = sum_g( (sum_{k in g} xq[m,k]*w[n,k]) * xs[m,g] * ws[n,g] )
//   out[m,n]  = cast(acc[m,n] * os)   ~= sum_k x[m,k]*w[n,k]*ws / global_w_scale
// Note the instruction's internal dequant only knows xs, so the requant operand
// MUST ride on 'os'. Because one argument feeds both the pre-scale and 'os',
// global_x_scale cancels and cannot itself express a weight side global scale -
// hence the second argument:
//   os = global_x_scale / global_w_scale
// global_w_scale is the per-tensor weight global scale of a two-level (NVFP4
// style) weight, i.e. 1/weight_scale_2. Such a weight stores the RAW
// quantization byte, which still carries that factor, so os divides it back out.
// It is 1.0 for a single-level weight, which reduces os to global_x_scale and
// leaves every pre-existing caller bit-identical.
//
// K is processed in tiles: every tile quantizes its own slice, and M and N are
// tiled inside each core as well (see "in-core M/N tiling" in the impl), so the
// LMEM footprint is bounded by the tile sizes rather than by M/N. Each (M,N)
// tile accumulates along K into one fp32 LMEM accumulator with result_add.
// requant is applied *after* the accumulation, so the intermediate K tiles pass
// a literal 0 os (which makes the emitter drop the requant operand entirely) and
// only the last one passes out_scale.
//
// Scope: any (M, K, N) whose per-core row-tile working set fits LMEM (the tile
// sizes are derived from an explicit byte budget), any supported block size,
// either scale dtype, 4-core M split plus in-core M/N and K tiling.
//
// e8m0 note: the stored scale is a power of two, so the ratio r = s/2^e is in
// (0.5, 1] and cannot be represented. It is NOT folded into the requant
// operand: os has per-row (M) granularity only, while r is per (row, block),
// and the instruction has no per-block or per-N requant. Quantizing with the
// stored 2^e (OCP MXFP4 style) keeps the instruction's internal dequant exact
// and costs at most one bit of fp4 headroom. Weights must therefore be
// quantized offline with power-of-two scales too.

#define DQFP4_MAX 6.0f // fp4 (e2m1) largest magnitude
#define DQFP4_EPS 1e-4f

// amax[m,g] = max_k |x[m, g*block + k]|, produced straight in the
// {1, m, 1, kt/block} layout the matmul wants, so no reshaping between the
// {1,m,1,kt} and {1,m,kt/block,1} views of the same buffer is needed.
//
// 'tiu::reduce(.., REDUCE_AMAX)' would be one command instead of the staged
// pools below, but it is NOT usable here: ReduceOp::check_static rejects
// opcode >= 5 (REDUCE_AMAX) and requires a GLOBAL/L2 dst on bm1684x2
// (ppl lib/Dialect/Ppl/IR/CheckStatic.cpp:2252,2266-2268), and at run time the
// firmware asserts 'R_store_mode & (1 << ALIGN_STRIDE)' in tpu_bdc_w_reduce
// (TPU1686/bm1684x2/firmware_base/src/kernel/tpu_kernel.c:16809) and crashes
// the cmodel. So the reduction stays a strided max-pool cascade.
//
// pool's stride_w must stay below 16 and every factor must stay in [2, 8], so
// 'block' is reduced in strided stages: 16 -> 8*2, 32 -> 8*4, 64 -> 8*8 (two
// commands), and only 128 needs a third (8*8*2). The stage count is runtime
// data, so the third stage is guarded by an 'if'; no scalar is assigned inside
// the branches (that would need an scf.if yield, F20).
// m_block sizes the allocation, m_cur is this iteration's real row count.
static void dqfp4_block_absmax(tensor<fp32> &amax, tensor<fp32> &abs_f32,
                               const int m_block, const int m_cur,
                               const int kt, const int block) {
  pool_param pad_param = pool::param::padding(0.0f, 0, 0, 0, 0);
  const int s1 = min(8, block / 2);
  const int s2 = min(8, block / s1);
  const int s3 = block / (s1 * s2);
  dim4 mid1_block = {1, m_block, 1, kt / s1};
  dim4 mid1_real = {1, m_cur, 1, kt / s1};
  dim4 mid2_block = {1, m_block, 1, kt / (s1 * s2)};
  dim4 mid2_real = {1, m_cur, 1, kt / (s1 * s2)};
  auto mid1 = make_tensor<fp32>(mid1_block, mid1_real);
  auto mid2 = make_tensor<fp32>(mid2_block, mid2_real);
  tiu::fpool_max(mid1, abs_f32, pool::param::kernel(1, s1, 1, s1), pad_param);
  if (s3 > 1) {
    tiu::fpool_max(mid2, mid1, pool::param::kernel(1, s2, 1, s2), pad_param);
    tiu::fpool_max(amax, mid2, pool::param::kernel(1, s3, 1, s3), pad_param);
  } else {
    tiu::fpool_max(amax, mid1, pool::param::kernel(1, s2, 1, s2), pad_param);
  }
}

// Stored block scale + the multiplier that turns x into the fp4 codes, for the
// two scale dtypes the instruction accepts (xs.dtype must equal ws.dtype):
//   TS = fp8e4m3 : xs = fp8e4m3(s), inv = inv_gxs/fp32(xs) via tiu::fdiv
//   TS = uint8   : e8m0. xs = e + 127 with e = ceil(log2(s)) taken from the
//                  fp32 bit pattern, and inv = 2^-e * inv_gxs with 2^-e built
//                  back from exponent bits. No transcendental and no divide, so
//                  both the byte and the reciprocal are exact and the python
//                  golden can replicate them bit for bit (it must mirror the
//                  order: fp32(2^-e) * fp32(1/gxs), then x * inv).
// 'inv_gxs' is 1/global_x_scale: the codes represent x/global_x_scale, which the
// requant operand multiplies back after the accumulation. It is applied here, on
// the small {1,m,1,kt/block} scale tensor, so the m*kt-element path stays a
// single multiply.
// Idioms: cpp_old/llm/fused_indexer_q_mxfp4 (ue8m0_msb_scan_int32) for the
// exponent scan, cpp_old/llm/situ_and_mul (exp_fp32_fast) for the exponent-bit
// construction. Neither is registered for any chip, so both were re-verified on
// bm1684x2 classic + rv before use.
template <typename TS>
static void dqfp4_block_scale(tensor<TS> &xs, tensor<fp32> &inv_scale,
                              tensor<fp32> &scale, const dim4 &s_block,
                              const dim4 &s_real, const float inv_gxs) {
  if constexpr (std::is_same<TS, uint8>::value) {
    auto bits = make_tensor<int32>(s_block, s_real);
    tiu::move(bits, scale.view<int32>(s_real));
    // RM_TOWARDS_ZERO is load-bearing: tiu::shift rounds with every other mode,
    // so a -23 shift with RM_HALF_AWAY_FROM_ZERO adds 1 to the exponent field
    // whenever the mantissa is >= 0x400000 (F32).
    auto shifted = make_tensor<int32>(s_block, s_real);
    tiu::shift(shifted, bits, (int8_t)(-23), RM_TOWARDS_ZERO);
    auto exp_field = make_tensor<int32>(s_block, s_real);
    tiu::bitwise_and(exp_field, shifted, (int32)0xFF);
    auto e_floor = make_tensor<int32>(s_block, s_real);
    tiu::sub(e_floor, exp_field, (int32)127);
    auto mant = make_tensor<int32>(s_block, s_real);
    tiu::bitwise_and(mant, bits, (int32)0x7FFFFF);
    auto zero_i32 = make_tensor<int32>(s_block, s_real);
    tiu::fill(zero_i32, (int32)0);
    auto e_up = make_tensor<int32>(s_block, s_real);
    tiu::add(e_up, e_floor, (int32)1);
    // ceil, not round: 2^e >= s keeps x*2^-e inside the fp4 range, so no code
    // ever saturates (the classic instruction path always saturates, D2).
    auto e = make_tensor<int32>(s_block, s_real);
    tiu::gt_select(e, mant, zero_i32, e_up, e_floor);
    // never emit the byte 0xFF (e8m0 NaN)
    auto e_c = make_tensor<int32>(s_block, s_real);
    tiu::clamp(e_c, e, (int32)(-127), (int32)126);
    auto byte_i32 = make_tensor<int32>(s_block, s_real);
    tiu::add(byte_i32, e_c, (int32)127);
    tiu::cast(xs, byte_i32);

    auto neg_e = make_tensor<int32>(s_block, s_real);
    tiu::sub(neg_e, (int32)0, e_c);
    auto inv_bits = make_tensor<int32>(s_block, s_real);
    tiu::add(inv_bits, neg_e, (int32)127, (int8_t)23, RM_HALF_AWAY_FROM_ZERO,
             true);
    tiu::move(inv_scale, inv_bits.view<fp32>(s_real));
    // 2^-e is exact; folding inv_gxs in is one fp32 rounding on the small scale
    // tensor, which keeps the m*kt path a single multiply and stays bit-exact
    // against the golden as long as it multiplies in the same order.
    tiu::fmul(inv_scale, inv_scale, inv_gxs);
  } else {
    tiu::cast(xs, scale, RM_HALF_TO_EVEN);
    // Quantize with the reciprocal of the scale that is actually stored (times
    // 1/global_x_scale), so the matmul dequantizes with exactly the same number.
    auto scale_q = make_tensor<fp32>(s_block, s_real);
    tiu::cast(scale_q, xs);
    // tiu::fdiv is tiu.tunable_div (rsqrt + num_iter refinements + square +
    // multiply, ~5 EU passes at the default num_iter=3) while fmul is 1, so the
    // divide is taken on the small (1, m, 1, kt/block) scale tensor and the
    // m*kt-element path only multiplies - the trick used by
    // cpp/llm/fp8_quant/fp8_quant.pl:79-84.
    tiu::fdiv(inv_scale, inv_gxs, scale_q);
  }
}

// Dynamic quantization of one K tile: x_local {1,m_cur,1,kt} -> packed fp4 in
// xq_bytes {1,m_cur,1,kt/2} plus the block scale xs_local {1,m_cur,1,kt/block}.
// inv_max_gxs (1/(FP4_MAX*global_x_scale)) sizes the block scale and inv_gxs
// (1/global_x_scale) is folded into the quantization multiply; both are hoisted
// out of the tile loop by the caller.
// Every buffer is allocated with the m_block shape and operated on with the
// m_cur one (make_tensor(block, real), the act_requant idiom), so the LMEM
// footprint never depends on which core is running.
template <typename T, typename TS>
void dqfp4_quant_tile(tensor<uint8> &xq_bytes, tensor<TS> &xs_local,
                      tensor<T> &x_local, const int m_block, const int m_cur,
                      const int kt, const int block, const float inv_max_gxs,
                      const float inv_gxs) {
  dim4 t_block = {1, m_block, 1, kt};
  dim4 t_real = {1, m_cur, 1, kt};
  dim4 s_block = {1, m_block, 1, kt / block};
  dim4 s_real = {1, m_cur, 1, kt / block};
  auto x_f32 = make_tensor<fp32>(t_block, t_real);
  auto abs_f32 = make_tensor<fp32>(t_block, t_real);
  auto q_f32 = make_tensor<fp32>(t_block, t_real);
  auto amax = make_tensor<fp32>(s_block, s_real);
  auto scale = make_tensor<fp32>(s_block, s_real);
  auto inv_scale = make_tensor<fp32>(s_block, s_real);

  tiu::cast(x_f32, x_local);
  tiu::fabs(abs_f32, x_f32);
  dqfp4_block_absmax(amax, abs_f32, m_block, m_cur, kt, block);
  tiu::fmax(amax, amax, DQFP4_EPS);
  tiu::fmul(scale, amax, inv_max_gxs);
  dqfp4_block_scale<TS>(xs_local, inv_scale, scale, s_block, s_real, inv_gxs);

  // Quantize the whole tile in ONE multiply: the reciprocal is viewed as
  // {1,m_cur,kt/block,block} with a 0 stride on w, so each group's value
  // broadcasts over its own block (cpp/llm/fp8_quant/fp8_quant.pl:63,83). The
  // stride must come from get_stride<TPU_ALIGN>: the LMEM row pitch is padded to
  // the fp32 EU width, so a compact kt/block stride reads the wrong row for
  // every lane group after the first (F23).
  // NOTE (fp8e4m3 path only): the divide there is tiu.tunable_div - an
  // iterative reciprocal (rsqrt(b, num_iter) squared, then a multiply), num_iter
  // defaults to 3 - not an IEEE divide. A ratio that is an exact fp4 midpoint in
  // real arithmetic can therefore land slightly off it and round either way, so
  // the verification script accepts either neighbour at exact ties. The e8m0
  // path multiplies by an exact power of two instead, so its only ties are the
  // ones the fp4 conversion itself produces.
  dim4 q_view_shape = {1, m_cur, kt / block, block};
  dim4 sc_stride = get_stride<fp32>(s_real, TPU_ALIGN);
  dim4 inv_bcast_stride = {sc_stride.n, sc_stride.c, sc_stride.w, 0};
  tiu::fmul(q_f32.view(q_view_shape), x_f32.view(q_view_shape),
            inv_scale.view(q_view_shape, inv_bcast_stride));
  tiu::cast(xq_bytes.view<fp4>(t_real), q_f32);
}

// LMEM budget model for the in-core tiling (pure arithmetic on the kernel
// arguments, so the generated host-side <kernel>_check_mem() mirror can
// re-evaluate it - F30).
//
// The two phases do not overlap: the quantization scratch of a row tile is dead
// by the time its mm2 loop starts, and only the resident codes/scales span both,
// so the peak is 'resident + max(quant, mm2)' rather than the sum. (Measured:
// 89 KB of real allocator peak where charging both phases at once claimed
// 216 KB.) 'dbuf' is how many copies of the *quantization* scratch are live: 1
// normally, 2 when enable_pipeline() multi-buffers the quantization loop (the
// only loop long enough to be worth pipelining - see DQFP4_PIPELINE below).
//
// UNITS - item 40 (RV), item 47 (classic/TDI): BOTH paths bill PER LANE.
// bm1684x2 LMEM is 16 lanes x 256 KB **per lane**:
// 'ArchBm1684x2' sets npu_num = 16 and lmem_bytes = 1<<18 (ppl
// lib/Support/Arch.cpp:193-207), and the firmware's own macro is
// 'LOCAL_MEM_SIZE = tpu_local_mem_size_per_npu()'
// (deps/chip/tpub_9_3/TPU1686/kernel/include/tpu_kernel.h:142). The compiler's
// allocator agrees: AddressAssign.cpp bills every tensor its PER-LANE footprint
// against 'lmem_max = arch->get_lmem_bytes()', and the bank report it prints for
// this kernel lists 'w_t' as 7,680 B for a 96x1280 (= 122,880 B) tile. Three
// board runs confirm the hardware follows that convention, not a 256 KB total:
// item11/item15/item30 are green at a per-lane peak of 82.3-82.6 KB (31%) and v1
// was green at 134 KB (51%) - 5-8x past the 16 KB/lane a total-bytes budget
// implies. 'fmm2_bq_fp4_plan.md' F36 independently records that check_mem almost
// never fails here and that the README's '3*m_slice*ktile*4 <= 256KB' rule of
// thumb is pessimistic ~4x (it also notes the allocator reuses addresses across
// disjoint lifetimes and may spill to the 1 MB L2).
// This is a CHIP property, not an RV one, so item 47 removes the RV gate: the
// classic/TDI path was being throttled by the same 16x-too-tight model (its
// quantization scratch, not the silicon, is what pinned ktile to 128 and n_tile
// to 128). What TDI buys is different from what RV buys, because the two paths
// price work differently - board-measured:
//   TDI  : ~2.7 us PER COMMAND, independent of bytes and of strided-ness
//          (v4base: 2536 cmds x 2.70 = 6847 us vs 6852.9 us measured; the most
//          strided transfer in the stream, ws at 80 B payload / 160 B pitch, is
//          the CHEAPEST to issue at 177 ns, while an 81,920 B load costs 3096 ns)
//          => TDI wants the FEWEST COMMANDS: kt = K collapses the quantization
//          phase from 80 chunks x ~13 ops to 4 x ~13, and n_tile can go to 512
//          (m64/n512/kt=K/wt=K models at 181,120 B/lane).
//   RV   : ~0.02 ns/B for contiguous transfers but 0.44-0.54 ns/B for strided
//          ones, so its out-store alone is a ~0.9 ms tiling-invariant tax
//          => RV wants big contiguous transfers and a balanced tile (m64/n96).
// The compiler's allocator stays the hard gate (it errors with "local mem not
// enough" at build time), and the host check_mem mirror re-evaluates this same
// expression, so host and device cannot diverge (F30).
// opt-B (classic, single span): peak per-lane LMEM when the N loop assembles
// every tile into a resident [m_tile, N] out_block (single copy - written by TIU
// moves only) plus the single natural-pitch out_local, alongside the weight/ws
// ping-pong and the (pipelined, abuf=2) quantization scratch. Pure arithmetic on
// the kernel arguments, so the generated check_mem mirror and the host budget_ok
// re-evaluate the same expression (F30). 16 is spelled out, not LANE_NUM.
// Returns the peak per-lane footprint of the opt-B mode at block width ob_N as an
// INT (not bool): a bool return used directly in the branch conditions below makes
// the frontend materialize the ladder-selected value as a region value (%v#0),
// which then poisons the inner pipelined loop bound - the loop gets lowered with
// a counter+floor-reconstructed induction and an explicit carried variable, which
// the pipeliner rejects ("only support loop carried dependency with a distance of
// 1"). Returning the total and comparing "<= budget" at each call site lowers the
// same value as plain SSA (board-repro'd in ppl repros rt/ry vs rw/rx, 2026-10-30).
static int dqfp4_ob_fits(int m_tile, int n_tile, int wt, int kt, int K, int N,
                          int block, int asz, int ssz, int dbuf, int bm,
                          int budget) {
  const int ml = (m_tile + 15) / 16;
  const int nl = (n_tile + 15) / 16;
  const int asz_bias = (bm == 2) ? 4 : asz;
  const int resident = ml * (K / 2 + (K / block) * ssz);
  const int quant = ml * (dbuf * (kt * 12 + kt * 3 / 2 + kt / 2 +
                                  (kt / block) * (17 + ssz)) +
                          2 * kt * asz);
  const int acc_sz = ml * n_tile * 4;
  // The bias lives in a block-wide resident row [1,1,1,ob_N] loaded ONCE per
  // chunk (not a per-tile [1,1,1,n_tile] row re-loaded every tile): the fadd
  // operand has to be lane-replicated, so this costs ob_N*asz_bias PER LANE -
  // which is exactly why it is sized by the block width and billed here, so the
  // Nc ladder trades it against the out_block automatically (gate Nc=4864:
  // 9,728 B/lane, 98.8% of budget; a full [N] row would be 19,456 and does NOT
  // fit). Saves one GDMA command per tile: 0.33 us each, board-measured, i.e.
  // 99.9 us of pure dead time for the 300 bias loads at N=76800.
  const int bias_sz = N * asz_bias;
  const int bias_acc = (bm == 2) ? acc_sz : 0;
  const int bias_tile = (bm > 0) ? bias_sz : 0;
  const int bias = bias_acc + bias_tile;
  const int mm = 2 * nl * (wt / 2 + (wt / block) * ssz) +
                 ml * (N * asz + n_tile * asz) + bias;
  return resident + max(quant, mm);
}

static bool dqfp4_fits(int m_tile, int n_tile, int wt, int kt, int K, int N,
                       int block, int asz, int ssz, int dbuf, int bm,
                       int budget) {
  const int groupK_t = kt / block;
  // Item 30 / opt-2 (BOTH paths now): the fp32 accumulator only exists to carry
  // result_add between K spans. At wt == K there is ONE span, so the mm2 emits the
  // activation dtype straight out (item 19, now ported to the classic/TDI path)
  // and acc_local is never touched - do not bill m_tile*4 per column. At wt < K
  // the multi-span loop still accumulates into fp32, so it stays 4 B/element.
  // bm==2 (fp32 bias) ALSO forces the fp32 accumulator on the single-span path
  // (the bias is added at fp32 before the drain to T); bm==1 (T bias) adds to the
  // direct-T out_local, so it needs no accumulator.
  const int accb = (wt < K || bm == 2) ? 4 : 0;
  const int asz_bias = (bm == 2) ? 4 : asz;
#if defined(__rv__)
  // RV overlaps by N-loop ROTATION into a single hoisted weight buffer (item 15),
  // so no loop-local buffer is ping-ponged and the footprint is not doubled.
  const int pbuf = 1;
#else
  // opt-1 (classic/TDI): the single-span path runs the FLAT pipelined N loop,
  // where enable_pipeline() ping-pongs w_t / ws_t (two live copies) so the weight
  // load of tile i+1 overlaps the mm2 of tile i, AND out_local (two live copies) so
  // the deferred store of tile i reads a different buffer than the mm2 of tile i+1
  // writes - a single out_local races on the board (see the N loop). So pbuf doubles
  // the whole mm2 phase. The multi-span path keeps the unpipelined nested loop
  // (single buffers). Mirrored by budget_ok() on the host so the search cannot
  // diverge (F30).
  const int pbuf = (wt >= K) ? 2 : 1;
#endif
  // Item 40 (both paths): per-lane billing. Every buffer here is row-major with
  // its rows spread over the 16 lanes, so its per-lane footprint is
  // div_up(rows, 16) * row_pitch. The resident codes/scales, the quantization
  // scratch and the accumulator/output are indexed by m_tile rows; the weight and
  // weight-scale tiles by n_tile rows. 16 is spelled out (not LANE_NUM) because
  // this function is mirrored into host check_mem, which may not call
  // device-only helpers (F30).
  const int ml = (m_tile + 15) / 16;
  const int nl = (n_tile + 15) / 16;
  const int resident = ml * (K / 2 + (K / block) * ssz);
  // quantization phase: 3 fp32 scratch + the activation tile + the pool cascade
  // intermediates + the packed chunk + the per-block scale tensors.
  // opt-5: the classic single-span path pipelines the M-chunk quant loop, so
  // enable_pipeline() ping-pongs the activation tile x_local - one extra copy of
  // ml*kt*asz (mqc*K == m_tile*kt). Only x_local crosses the DMA->TIU stage
  // boundary; the fp32 scratch is single-stage TIU and is never cloned, so abuf
  // multiplies just the activation (asz) term, not the whole scratch.
#if defined(__rv__)
  const int abuf = 1;
#else
  const int abuf = (wt >= K) ? 2 : 1;
#endif
  const int quant = ml * (dbuf * (kt * 12 + kt * 3 / 2 + kt / 2 +
                                  groupK_t * (17 + ssz)) +
                          abuf * kt * asz);
  // mm2 phase: packed weight + weight scales (n_tile rows) and the fp32
  // accumulator + output tile (m_tile rows). pbuf doubles BOTH the weight/scale and
  // the output tile when the single-span TDI loop is pipelined with per-tile
  // strided stores: enable_pipeline ping-pongs w_t/ws_t (load(i+1)||mm2(i)) AND
  // out_local (store(i) must read a different buffer than mm2(i+1) writes - a
  // single out_local races on the board, see the N loop).
  const int bias_sz = pbuf * n_tile * asz_bias;
  const int bias_tile = (bm > 0) ? bias_sz : 0;
  const int mm = pbuf * nl * (wt / 2 + (wt / block) * ssz) +
                 pbuf * ml * n_tile * (accb + asz) + bias_tile;
  // opt-B (classic, single span): the kernel instead assembles every tile into a
  // resident [m_tile, N] block (TIU moves only, so out_block and the natural-pitch
  // out_local are single-copy) and stores the whole row block once, contiguously,
  // whenever that fits - the store then leaves the run-length-bound strided
  // regime entirely. Accept the candidate if EITHER mode fits; the kernel's ob
  // branch picks the block mode under the same arithmetic (dqfp4_ob_fits, F30
  // mirror in budget_ok on the host).
  // opt-Bc (chunked block): when the full [m_tile, N] block busts the budget
  // (large N: gate/up/gate_up), accept if the widest column chunk [m_tile, Nc],
  // Nc in {2048,1024,512,256}, Nc < N, fits - the kernel stores one long-run
  // (Nc*asz) strided store per chunk instead of per-tile n_tile*asz runs
  // (board-measured 4-8 GB/s at 128-1536B runs on gate/up/gate_up). Straight-line
  // ladder: it must match the kernel's Nc selection and the host obc_n EXACTLY
  // (F30), and stay re-emittable by the check_mem mirror (no loops).
#if !defined(__rv__)
  if (wt >= K &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N, block, asz, ssz,
                   dbuf, bm, budget) <= budget) {
    return true;
  }
  // Divisor rungs N/d, d ascending (== Nc descending, so the first that fits IS
  // the widest): a divisor leaves NO narrow tail chunk, which a fixed power-of-two
  // rung does (N=9728 with Nc=4096 would strand 1536 columns at pitch/run 6.3,
  // measured ~10 GB/s vs 21-26 for the 4864-wide run). The fixed 2048/1024/512/256
  // rungs below stay as the fallback for N with no useful divisor. This matters
  // only for large N: at N=76800 the N/2 and N/4 blocks are 3-6x over budget, so
  // the old ladder fell straight to 2048 (run 4096B at pitch 153,600B = ratio
  // 37.5, board-measured 9.3 GB/s and 47.7% of the kernel), while N/16=4800
  // (run 9600B) fits at 94-98% of budget. For every shape in test_4b.sh the
  // widest fitting rung is unchanged (N<=6144 -> full row or N/2; 9728 -> N/2;
  // 19456 -> N/4), so this is a no-op there by construction.
  if (wt >= K && N / 2 * 2 == N && N / 2 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 2, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 3 * 3 == N && N / 3 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 3, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 4 * 4 == N && N / 4 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 4, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 5 * 5 == N && N / 5 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 5, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 6 * 6 == N && N / 6 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 6, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 8 * 8 == N && N / 8 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 8, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 10 * 10 == N && N / 10 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 10, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 12 * 12 == N && N / 12 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 12, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 16 * 16 == N && N / 16 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 16, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 20 * 20 == N && N / 20 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 20, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 24 * 24 == N && N / 24 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 24, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 32 * 32 == N && N / 32 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 32, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 48 * 48 == N && N / 48 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 48, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && N / 64 * 64 == N && N / 64 > 2048 &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 64, block, asz, ssz,
                    dbuf, bm, budget) <= budget) {
    return true;
  }
  if (wt >= K && 2048 < N &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, 2048, block, asz, ssz, dbuf, bm,
                    budget) <= budget) {
    return true;
  }
  if (wt >= K && 1024 < N &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, 1024, block, asz, ssz, dbuf, bm,
                    budget) <= budget) {
    return true;
  }
  if (wt >= K && 512 < N &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, 512, block, asz, ssz, dbuf, bm,
                    budget) <= budget) {
    return true;
  }
  if (wt >= K && 256 < N &&
      dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, 256, block, asz, ssz, dbuf, bm,
                    budget) <= budget) {
    return true;
  }
#endif
  return resident + max(quant, mm) <= budget;
}

// ---------------------------------------------------------------------------
// RV (RVTI/IFE) GDMA transfer-span cap - board-measured hardware limit
// (bm1684x2 soc, 2026-10-19; bisect ladder: ppl/fm_trial/_bisect/{spanladder*,
// contig_b*,rows128*,b2p17,iters_*,envchunk}, wedge captures: ppl/fm_trial/
// {rv_tag_monitor_20261019_111229,tagmon_lmemprobe,iter512,rows128x2}.txt):
//
//   A GDMA tensor transfer issued through the TXP/IFE instruction-translation
//   path leaks an internal per-transfer resource when its span (end address
//   of the last byte minus start address) reaches 2^17 = 131,072 bytes. The
//   FIRST such transfer within one launch survives; every later one either
//   silently CORRUPTS data or HARD-WEDGES the engine stream (IFE sync tag
//   never lands -> bounded tpu_poll spin -> silent firmware assert -> host
//   120 s api timeout -> driver Oops -> power-cycle):
//     - span 130,816 B, 34 repeats : green + bit-exact golden   (k4352)
//     - span 131,072 B,  4 repeats : WEDGE                      (b2p17)
//     - span 163,840 B: 1x green+golden (b160/rows128); 2x COMPLETES BUT
//       CORRUPTS (rows128x2, golden cosine 0.694); 4x/32x WEDGE
//       (iters_lmn512/lmemprobe); 327,680 B strided: WEDGE (Qwen3 case,
//       m256x4).
//   No documented limit covers this (spec/skill refs only bound per-dim
//   sizes to 16 bits and strides to 32 bits - all satisfied here); the
//   TDI/BD-descriptor path is unaffected at every size measured (identical
//   streams green up to 516 KB spans), and cmodel's rvt_sim does not model
//   the IFE at all - only RV BOARD runs can validate. Owner escalation
//   pending; until an authoritative limit/erratum exists, span >= 2^17 is
//   treated as unsafe on RV.
//
// Everything below is pure arithmetic on the kernel arguments, so the
// generated host-side <kernel>_check_mem() mirror re-evaluates the same
// expressions (F30) and host/device tile choices cannot diverge; it is all
// gated on __rv__, so non-RV builds preprocess to the unchanged v4 tiling
// (TDI keeps its aggressive m64/n128/wt1280 tiles and 6.9 ms).
//
// EMITTER CONSTRAINT (learned the hard way - two prior versions of this fix
// OOM'd ppl-compile, >43 GB RSS, dying in emitDynArithIR or even earlier
// depending on size): the C emitter / RV lowering recurse through the SSA
// expression tree per value, so the cap enforcement must use ONLY the shapes
// this file already compiles with: flat named constants, leaf comparisons
// ('cand <= rv_*_cap') inside the existing ladder conditions, and single
// 2-argument min() clamps. What does NOT compile: chained demotion ternaries
// whose conditions re-evaluate a predicate on the previous link (the tree
// nests multiplicatively), post-ladder re-assignment sequences over computed
// caps, and predicate-function calls inside assert/conditions.
// ---------------------------------------------------------------------------
#if defined(__rv__)
#define RV_GDMA_SPAN_LIMIT 131072 // 2^17 bytes; a span >= this is unsafe

#endif

template <typename T, typename TS, typename TB, int BM>
void dyn_bq_mm2_fp4_impl(T *ptr_out, uint8 *ptr_xq, T *ptr_x, uint8 *ptr_w,
                         TS *ptr_ws, TB *ptr_bias, float global_x_scale,
                         float global_w_scale,
                         const int M, const int K, const int N,
                         const int core_num, const int block, const int ktile,
                         const int m_tile_req, const int n_tile_req,
                         const int wt_req, const int dump_xq) {
  // BM (bias mode) / TB (bias element type): BM=0 no bias (TB is an unused fp32
  // placeholder, ptr_bias is 0); BM=1 bias in the activation dtype T (TB=T), added
  // to the T output tile - the single-span path keeps the item-19 direct-T mm2, no
  // accumulator; BM=2 fp32 bias (TB=fp32), the mm2 drains to an fp32 accumulator,
  // the bias is added there at full precision, then cast to T.
  // No string literals in these asserts: the frontend lowers the literal to a
  // multi-index llvm.getelementptr, which ToPPL.cpp rejects (F21).
  assert(M > 0 && K > 0 && N > 0);
  // The block scale is a magnitude: it is derived from amax and divided into x,
  // and the e8m0 exponent scan reads the fp32 exponent field of a *positive*
  // value, so the global scale must be positive.
  assert(global_x_scale > 0.0f);
  // The weight global scale divides the requant operand, so it is a denominator
  // and must be positive for the same reason.
  assert(global_w_scale > 0.0f);
  // block is the fp4 quantization block: 16, 32, 64 or 128, and it must divide K
  assert(block == 16 || block == 32 || block == 64 || block == 128);
  assert(K % block == 0);

  // Multi-core: M is split across the cores in equal row counts. Both the
  // quantization and the matmul are per-row, so the split needs no cross-core
  // reduction; a core whose rows are all out of range returns early (the idiom
  // of cpp_old/nn/matmul/matmul.pl:9-18, which is registered for bm1684x2).
  // PplBackend port: core_num is a kernel argument - the host passes
  // get_core_num(), which tpu-mlir sets from --num_core - where upstream read
  // get_block_num() and the compiler folded it to 4. The launch grid is sized
  // to match (add_const_fp.pl:81 does the same) rather than maxed out, so no
  // core has to be spun up just to return here.
  set_block_num(core_num);
  const int core_idx = get_block_index();
  if (core_idx >= core_num) {
    return;
  }
  // Core split. DEFAULT (prefill): split M across cores - M is large, so every
  // core gets a full row-tile and reuses the weight stream it loads across its
  // rows. DECODE (M <= 16, i.e. a single m-tile, so M-split would either idle
  // cores - M < core_num - or pad each core's few rows up to m_tile while EVERY
  // core still loads the WHOLE weight): split N instead. Then each core takes all
  // M rows over a DISJOINT N-slice, so all core_num cores stream weight in
  // parallel and the whole weight is read from DDR exactly ONCE (N-split) instead
  // of once PER CORE (M-split) - decode is bound by the weight DDR stream, and a
  // single core only reaches ~43% of the ~104 GB/s aggregate bus (measured:
  // profile/decode/result0, 5.9 MB in 130 us on one core, three cores idle). The
  // slices are disjoint output columns, so there is NO cross-core reduce. The
  // activation quant is redundant per core but is TIU work that hides under the
  // weight GDMA, and at M <= 16 it is a single m-tile so the weight is never
  // re-streamed. Gated to M <= 16 to keep m_cur one m-tile (m_tile >= 16); widen
  // to div_up(M,16) < core_num only together with an m_tile ladder that accounts
  // for m_cur (else N-split re-streams the weight per m-tile).
  //
  // m_slice is the same on every core, and it is the only M-derived value that
  // reaches an LMEM *allocation*: core_idx must not feed a shape, because the
  // host-side check_mem mirror re-emits the shape expressions and cannot call
  // the device-only tpu_workitem_index(). The tail core simply runs fewer rows
  // (m_cur) through the real shapes of make_tensor(block, real). Ns/n_cur are the
  // N-split analogue: they feed only DMA offsets and make_tensor(block, real)
  // real shapes, never an allocation, so the host check_mem mirror - which bills
  // the core-independent block shapes m_tile/n_tile - is unaffected (F30).
  const int m_slice = div_up(M, core_num);
  const int n_slice = div_up(N, core_num);
#if defined(__rv__)
  // The RV build keeps its row-chunked M-split (its GDMA span caps and rotation
  // are written around it); N-split is classic-path only.
  const int use_nsplit = 0;
#else
  const int use_nsplit =
      (core_num > 1 && M <= 16 && N >= core_num * 16) ? 1 : 0;
#endif
  const int Ms = use_nsplit ? 0 : core_idx * m_slice;
  const int m_cur = use_nsplit ? M : min(m_slice, M - Ms);
  const int Ns = use_nsplit ? core_idx * n_slice : 0;
  const int n_cur = use_nsplit ? min(n_slice, N - Ns) : N;
  if (m_cur <= 0 || n_cur <= 0) {
    return;
  }

  // K tile: <= 0 or >= K means a single tile. It must divide K and be a multiple
  // of block, so every tile holds a whole number of scale groups and the tiles
  // never split a block. NOT const: the __rv__ span fixup below may demote it.
  int kt = (ktile <= 0 || ktile >= K) ? K : ktile;
  assert(K % kt == 0);
  assert(kt % block == 0);
#if defined(__rv__)
  // Each instruction call sees kt/block scale groups; a single group (kt ==
  // block) trips an assert in the prebuilt cmodel on the rv path (F12).
  assert(kt > block);
  // RV x-load span cap, part 1 (see RV_GDMA_SPAN_LIMIT block): the x-load
  // pitch is the full K and m_tile is floored at LANE_NUM=16 by the folded
  // resident layout's NPU-0 requirement, so the smallest achievable x-load
  // span is 15*K*asz + kt*asz; solve it for kt (closed form - the emitter
  // chokes on chained predicate calls, see EMITTER CONSTRAINT). Demote kt
  // while over the cap. Guards keep the invariants: kt%(2*block)==0 => kt/2
  // stays a multiple of block; kt > 2*block => kt/2 > block (F12); halving
  // keeps K%kt==0. A K so wide that no kt fits (bf16: K >= ~4369, i.e.
  // 15*K*2 already >= 2^17) needs x-load ROW-CHUNKING - not implemented
  // (TODO); the final spans assert below makes the host check_mem mirror
  // reject such a launch with an error instead of hanging the board.
  const int rv_kt_cap =
      (RV_GDMA_SPAN_LIMIT - 1 - 15 * K * (int)sizeof(T)) / (int)sizeof(T);
  kt = (kt > rv_kt_cap && kt > 2 * block && kt % (2 * block) == 0) ? kt / 2
                                                                   : kt;
  kt = (kt > rv_kt_cap && kt > 2 * block && kt % (2 * block) == 0) ? kt / 2
                                                                   : kt;
  kt = (kt > rv_kt_cap && kt > 2 * block && kt % (2 * block) == 0) ? kt / 2
                                                                   : kt;
#endif
  const int groupK_t = kt / block;
  const int groupK = K / block;
  // fmm2_bq_f4's gsize operand is the shift on the fp4 block base (16), i.e.
  // log2(block/16): 16/32/64/128 -> 0/1/2/3. Branchless because a scalar
  // assigned inside if-branches needs an scf.if yield (F20).
  const int gshift =
      min(1, block / 32) + min(1, block / 64) + min(1, block / 128);

  // ---- in-core tiling: two K granularities + M/N tiles ---------------------
  // K tiling alone cannot bound LMEM: the fp32 accumulator and the output are
  // m_tile x n_tile, so a wide N (Qwen3-4B q_proj at seq 1024: M=1024, K=2560,
  // N=4096 -> 4 MiB of accumulator per core at m_slice x N) fits no ktile. As in
  // cpp/math/scaled_matmul/w8a8_block_matmul_decode.pl:704-723, the tile sizes
  // come from an explicit per-core byte budget (bm1684x2: 256KB LMEM per core,
  // 4 cores - ppl lib/Support/Arch.cpp ArchBm1684x2) and are plain arithmetic on
  // the kernel arguments, so the ABI is unchanged and the generated
  // <kernel>_check_mem() oracle re-evaluates the same expressions (F30).
  //
  // Two K granularities, because they cost different things:
  //   kt ('ktile' arg) - the *quantization* chunk. Its fp32 scratch is
  //      3 * m_tile * kt * 4 bytes, so it must stay small.
  //   wt - the *mm2* K span, a multiple of kt that divides K. Every mm2 call
  //      costs one firmware command slot (~2 us of control-core descriptor build
  //      on bm1684x2, and one cross-engine dependency handoff: the TDI firmware
  //      stamps each descriptor with the *other* engine's current cmd id -
  //      gen_cmd.c:17-18, gen_cmd_bd.h:26-32, gen_cmd_gdma.h:27-33), so the
  //      command count, not the byte count, is what dominates the runtime.
  //      Making wt as large as the weight tile allows cuts mm2/DMA commands
  //      without enlarging the quantization scratch.
  // Loop order per core: M tile -> quantize that row tile over the WHOLE K (the
  // packed codes stay resident, folded per wt chunk, so no row is ever quantized
  // twice and an mm2 operand is just a row slice) -> N tile -> K span
  // (fmm2_bq_f4 with result_add).
  // Item 40/47: these 262,144 B are PER LANE on both instruction paths and
  // dqfp4_fits bills per-lane footprints (see its UNITS note) - the same numbers
  // the old total-bytes model used, i.e. 16x the real headroom. The guard stays
  // 16 KB/lane: the observed real-vs-modelled overhead is ~1 KB/lane of bank
  // padding, so it is still ~16x slack, and the compiler's allocator remains the
  // hard gate at build time.
  const int lmem_per_core = 262144;
  const int guard = 16384; // alignment / bank padding slack
  const int budget = lmem_per_core - guard;
  const int asz = (int)sizeof(T);
  const int ssz = (int)sizeof(TS); // fp8e4m3 and e8m0 are both one byte
#ifdef DQFP4_PIPELINE
  // enable_pipeline() multi-buffers the loop-local allocations, so the weight
  // tile is charged twice. Build with --extra_plflags -DDQFP4_PIPELINE.
  const int dbuf = 2;
#else
  const int dbuf = 1;
#endif

  // What is being minimised is the COMMAND COUNT (see above):
  //   mm2 iterations = (m_slice/m_tile) * (N/n_tile) * (K/wt)
  // plus one cast+store pair per (m_tile, n_tile) and ~14 commands per
  // quantization chunk. Under the byte budget the product n_tile*wt grows with
  // wt, so wt is grown first - probed at n_tile = 128 so the drain cost
  // (proportional to N/n_tile) does not blow up - and n_tile is picked after.
  const int n_probe = min(N, 128);
  const int n_min = min(N, 64);
  const int wt_probe = min(2 * kt, K);
#if defined(__rv__)
  // Item 14 (RV): the wt ladder probes LMEM at n_probe = min(N,128) - v4's TDI
  // convention, where n_tile=128 is reachable. Under RV the span caps bound
  // n_tile to <= rv_n_cap (~102 at K=2560, since a 128-row w-load spans
  // 127*Kh + wt/2 >= 2^17), so the achievable optimum is (n64, wt=K):
  // probing the wt ladder at n_ref=64 lets wt reach K - contiguous 81,920 B
  // w-loads (p1-proven green x16), ONE k-iteration, mm2 count halved. Safety
  // is unchanged: rv_n_cap below re-validates the FINAL (wt, n_tile) pair and
  // the flat asserts backstop. TDI keeps the v4 n_probe=128 convention.
  const int wt_n_ref = min(n_probe, 64);
#else
  const int wt_n_ref = n_probe;
#endif

  // m_tile: the largest of {16,32,48,64} that fits. It must be a multiple of
  // LANE_NUM: the folded resident buffers are sliced at row offset ci*m_tile and
  // the firmware requires a TIU operand to start at NPU 0
  // ('get_npu_index(A_addr) == get_npu_index(R_addr)',
  // TPU1686/bm1684x2/firmware_base/src/atomic/atomic_tensor_arithmetic_gen_cmd.c:1749),
  // so the floor is 16 even when this core owns fewer rows - the *block* shape
  // then simply over-allocates rows while the real row count stays clamped by
  // m_t. A bigger m_tile also means fewer passes over the weight, cutting DDR
  // traffic proportionally (weight bytes per core = (m_slice/m_tile)*N*K/2).
#if defined(__rv__)
  // RV cap on m_tile, closed form (flat for the emitter - see the EMITTER
  // CONSTRAINT note). With the row-chunked x-load/out-store below, neither of
  // those scales with m_tile any more; the ONLY m_tile-scaling GDMA left is
  // the dump-xq store ((m-1)*K/2 + wt/2). Bound m_tile at the worst-case
  // wt=K; rv_wt_cap_dq below then refines wt for the chosen m_tile, and the
  // final asserts backstop. A K so wide that even m_tile=16 fails (bf16:
  // K >= ~4369 via the kt floor below) is rejected host-side.
  const int rv_m_cap = 1 + (RV_GDMA_SPAN_LIMIT - 1 - K / 2) / (K / 2);
#endif
  // Host-driven tiling. m_tile_req / n_tile_req > 0 override the ladders
  // below; <= 0 keeps them, which is what __TEST__ passes.
  //
  // The ladders alone cannot reach the traffic optimum. They maximise m_tile at
  // a ktile the host has already fixed, and the host used to take the LARGEST
  // feasible ktile - but a large m_tile needs a small ktile, because the
  // quantization scratch is 3 * m_tile * kt * 4 bytes. The two have to be chosen
  // together, which is what pick_tiling() on the host now does (scored by
  // modelled DDR traffic plus command count, gated by the generated check_mem
  // oracle that mirrors these very expressions, so host and device cannot
  // diverge - F30).
  //
  // Why it matters: weight bytes per core are div_up(m_slice, m_tile) * N * K/2,
  // and the reference profile (cmodel, cv84x6, Qwen3-4B q_proj 1024x2560x4096,
  // block 16, 4 cores) measured 24.90 MB/core of DDR->LMEM loads, of which
  // 20.97 MB is weight re-read across the 4 passes that the m_tile <= 64 cap
  // forces at m_slice = 256. Those loads run at 32.0 GB/s per core = 94% of the
  // 136 GB/s chip DDR roof, so the only way to cut their 795 us is to cut bytes:
  // m_tile = 256 with ktile = 640 is ONE pass and 7.21 MB/core, and it still
  // fits the budget at 213,504 of 245,760 B/lane.
  //
  // RV ignores the request: there the tile sizes are bound by the GDMA span caps
  // (rv_m_cap / rv_n_cap below), which the host search does not model.
#if defined(__rv__)
  const int m_req = 0;
#else
  const int m_req = (m_tile_req / 16) * 16; // LANE_NUM multiple; 0 = ladder
#endif
  int m_tile = (m_req >= 16) ? m_req : 16;
  m_tile = (m_req < 16 && m_slice >= 32 &&
            dqfp4_fits(32, n_probe, wt_probe, kt, K, N, block, asz, ssz, dbuf,
                       BM, budget)
#if defined(__rv__)
            && rv_m_cap >= 32
#endif
            )
               ? 32
               : m_tile;
  m_tile = (m_req < 16 && m_slice >= 48 &&
            dqfp4_fits(48, n_probe, wt_probe, kt, K, N, block, asz, ssz, dbuf,
                       BM, budget)
#if defined(__rv__)
            && rv_m_cap >= 48
#endif
            )
               ? 48
               : m_tile;
  m_tile = (m_req < 16 && m_slice >= 64 &&
            dqfp4_fits(64, n_probe, wt_probe, kt, K, N, block, asz, ssz, dbuf,
                       BM, budget)
#if defined(__rv__)
            && rv_m_cap >= 64
#endif
            )
               ? 64
               : m_tile;

#if defined(__rv__)
  // RV span cap on wt, closed form, consumed below as LEAF COMPARISONS inside
  // the existing ladder conditions (the only emitter-safe shape - see the
  // EMITTER CONSTRAINT note; post-ladder re-assignment chains over computed
  // caps OOM ppl-compile even in flattened form). Constraints solved for wt
  // at n_ref = n_min, the SMALLEST n_tile the ladder can end at: the w-load
  // ((n-1)*Kh + wt/2), dump-xq store ((m_tile-1)*Kh + wt/2) and ws-load
  // ((n-1)*groupK_ss + (wt/block)*ssz) must stay < RV_GDMA_SPAN_LIMIT. Safety
  // for a LARGER final n_tile comes from the rv_n_cap guards on the n_tile
  // ladder (computed at the final wt) plus the flat asserts after it; using
  // n_min here only keeps wt as large as the smallest-n case allows (using
  // n_probe=128 instead would collapse wt to kt at K=2560 and multiply the
  // mm2 count ~20x for no safety gain).
  const int Kh = K / 2;               // fp4-packed row pitch, bytes
  const int groupK_ss = groupK * ssz; // scale row pitch, bytes
  const int rv_wt_cap_w = 2 * (RV_GDMA_SPAN_LIMIT - 1 - (n_min - 1) * Kh);
  const int rv_wt_cap_dq = 2 * (RV_GDMA_SPAN_LIMIT - 1 - (m_tile - 1) * Kh);
  const int rv_wt_cap_ws =
      block * ((RV_GDMA_SPAN_LIMIT - 1 - (n_min - 1) * groupK_ss) / ssz);
  int rv_wt_cap = rv_wt_cap_w;
  rv_wt_cap = min(rv_wt_cap, rv_wt_cap_dq);
  rv_wt_cap = min(rv_wt_cap, rv_wt_cap_ws);
  // Item 31 (RV): second wt probe at a narrower n. The ladder below probes wt at
  // wt_n_ref = min(N,64) and only picks n_tile afterwards, so a full-K span that
  // fits at n = 48 but not at n = 64 is rejected, and the kernel settles for
  // wt = K/2 with n_chunks = 2 - which doubles the mm2 count and the w/ws loads
  // and brings the drain cast back. Measured on o_proj (M1024 K4096 N2560 b16):
  // wt=K/2,n64 = 5508 cmds vs wt=K,n48 = 5034 (-9%) under the item-15 issue-cost
  // model. wt_full_narrow records exactly that case (K fits at 48, not at 64);
  // the extra rung at the end of the wt ladder consumes it, rv_wt_cap2 is the
  // span cap re-solved at n = 48, and n_cap_wt clamps the n_tile ladder to the n
  // the span was budgeted at. Flat named constants + single ternaries only (see
  // EMITTER CONSTRAINT).
  const int wt_n_ref2 = min(n_probe, 48);
  const int wt_full_narrow =
      (dqfp4_fits(m_tile, wt_n_ref2, K, kt, K, N, block, asz, ssz, dbuf, BM, budget) &&
       !dqfp4_fits(m_tile, wt_n_ref, K, kt, K, N, block, asz, ssz, dbuf, BM, budget))
          ? 1
          : 0;
  const int rv_wt_cap2_w =
      2 * (RV_GDMA_SPAN_LIMIT - 1 - (wt_n_ref2 - 1) * Kh);
  const int rv_wt_cap2_dq = 2 * (RV_GDMA_SPAN_LIMIT - 1 - (m_tile - 1) * Kh);
  const int rv_wt_cap2_ws =
      block * ((RV_GDMA_SPAN_LIMIT - 1 - (wt_n_ref2 - 1) * groupK_ss) / ssz);
  int rv_wt_cap2 = rv_wt_cap2_w;
  rv_wt_cap2 = min(rv_wt_cap2, rv_wt_cap2_dq);
  rv_wt_cap2 = min(rv_wt_cap2, rv_wt_cap2_ws);
  const int n_cap_wt = wt_full_narrow ? wt_n_ref2 : 512;
#endif
  // wt: the mm2 K span - doubling, then the two big divisors K/2 and K, or
  // wt_req when the host picked one (see the m_req note above).
  //
  // The ladder cannot reach wt = K once the host requests a large m_tile, and
  // that costs real bandwidth. Its dqfp4_fits gate bills THREE fp32 scratch
  // buffers, whose kt term alone is 332,288 B/lane at m_tile=256/kt=1280 - over
  // the 245,760 B/lane budget for any wt, since the term does not depend on wt.
  // So every rung is dead and wt collapses to kt. Measured consequence on
  // Qwen3-4B q_proj (cmodel, cv84x6, 4 cores): wt=1280 makes the weight-scale
  // tile 1024 rows of only wt/block = 80 B at a K/block = 160 B pitch, i.e. 1.25
  // DDR bursts per row, and it runs at 14.96 GB/s per core (44% of the 136 GB/s
  // chip roof) against 26.90 GB/s for the contiguous wt=K shape and 32.56 GB/s
  // for the weight itself - 43.8 us for 0.655 MB. wt=K also halves the mm2
  // count (8 -> 4) and removes every result_add accumulate, which the profile
  // shows costing 1,024 cycles (2.3%) per mm2.
  // Only check_mem - the mirror of the real allocation list - is authoritative
  // at these tile sizes (dqfp4_fits is documented as ~4x pessimistic), which is
  // why the host now proposes wt and check_mem adjudicates it.
  // RV keeps the ladder: there wt is bound by the GDMA span caps below.
#if defined(__rv__)
  const int wt_req_use = 0;
#else
  const int wt_req_use = wt_req;
#endif
  int wt = (wt_req_use > 0) ? wt_req_use : kt;
  // A host-requested wt still has to tile K exactly and hold whole quantization
  // chunks; check_mem evaluates these too, so a bad request is rejected before
  // any device code runs rather than silently mis-tiling.
  assert(K % wt == 0);
  assert(wt % kt == 0);
  wt = (wt_req_use <= 0 && K % (wt * 2) == 0 &&
        dqfp4_fits(m_tile, wt_n_ref, wt * 2, kt, K, N, block, asz, ssz, dbuf,
                   BM, budget)
#if defined(__rv__)
        && wt * 2 <= rv_wt_cap
#endif
        )
           ? wt * 2
           : wt;
  wt = (wt_req_use <= 0 && K % (wt * 2) == 0 &&
        dqfp4_fits(m_tile, wt_n_ref, wt * 2, kt, K, N, block, asz, ssz, dbuf,
                   BM, budget)
#if defined(__rv__)
        && wt * 2 <= rv_wt_cap
#endif
        )
           ? wt * 2
           : wt;
  wt = (wt_req_use <= 0 && K % (wt * 2) == 0 &&
        dqfp4_fits(m_tile, wt_n_ref, wt * 2, kt, K, N, block, asz, ssz, dbuf,
                   BM, budget)
#if defined(__rv__)
        && wt * 2 <= rv_wt_cap
#endif
        )
           ? wt * 2
           : wt;
  wt = (wt_req_use <= 0 && K % (K / 2) == 0 && K / 2 > wt &&
        dqfp4_fits(m_tile, wt_n_ref, K / 2, kt, K, N, block, asz, ssz, dbuf, BM, budget)
#if defined(__rv__)
        && K / 2 <= rv_wt_cap
#endif
        )
           ? K / 2
           : wt;
  // NB: 'K * 1', not a bare 'K' - a ternary mixing a raw kernel parameter with a
  // local int makes the frontend emit an arith.select whose operands disagree on
  // type ('arith.select' op failed to verify ... same type). Any arithmetic on
  // the parameter gives it the local int type.
  wt = (wt_req_use <= 0 && K > wt &&
        dqfp4_fits(m_tile, wt_n_ref, K, kt, K, N, block, asz, ssz, dbuf, BM, budget)
#if defined(__rv__)
        && K * 1 <= rv_wt_cap
#endif
        )
           ? K * 1
           : wt;
#if defined(__rv__)
  // Item 31 (RV): the narrow-n full-K rung - see wt_full_narrow / rv_wt_cap2.
  // Fires only when the rung above could not take wt = K at n = 64 but the span
  // and the budget both allow it at n = 48, where n_cap_wt then pins n_tile.
  wt = (K > wt && wt_full_narrow > 0 && K * 1 <= rv_wt_cap2) ? K * 1 : wt;
#endif

#if defined(__rv__)
  // RV span cap on n_tile at the FINAL wt and m_tile, closed form: the w-load
  // ((n-1)*Kh + wt/2), ws-load ((n-1)*groupK_ss + (wt/block)*ssz) and
  // out-store ((m_tile-1)*N*asz + n*asz) solved for n. Consumed as leaf
  // comparisons in the ladder below plus one min() clamp - the same shapes
  // the v4 ladders already use (see EMITTER CONSTRAINT).
  const int rv_n_cap_w = 1 + (RV_GDMA_SPAN_LIMIT - 1 - wt / 2) / Kh;
  const int rv_n_cap_ws =
      1 + (RV_GDMA_SPAN_LIMIT - 1 - (wt / block) * ssz) / groupK_ss;
  // out-store is row-chunked to <=16 rows (see the store loop), so its span
  // is bounded by 15 rows of pitch, independent of m_tile.
  const int rv_n_cap_out = (RV_GDMA_SPAN_LIMIT - 1 - 15 * N * asz) / asz;
  int rv_n_cap = rv_n_cap_w;
  rv_n_cap = min(rv_n_cap, rv_n_cap_ws);
  rv_n_cap = min(rv_n_cap, rv_n_cap_out);
#endif

  // n_tile: the largest of {64,128,256,512,1024} that fits at the chosen wt,
  // or n_tile_req when the host picked one (see the m_req note above).
#if defined(__rv__)
  const int n_req = 0;
#else
  const int n_req = (n_tile_req / 16) * 16; // 0 = ladder
#endif
  int n_tile = (n_req >= 16) ? min(n_req, N) : n_min;
#if defined(__rv__)
  // Item 12 (RV): extra 96 rung. At K=2560/wt=1280 the w-load span is
  // 95*Kh + wt/2 = 122,880 B - inside the proven-green envelope (130,816 B
  // repeated x34) - while 128 rows would span 163,840 B (>= 2^17: 2nd
  // instance corrupts, 4th wedges). Selected only when LMEM fits AND
  // rv_n_cap allows. Since item 30 stopped billing the dead fp32 accumulator
  // at wt == K, this rung is LIVE for the Qwen3 shape (m64/n96/kt128/wt=K:
  // 92,160 + 150,528 = 242,688 <= 245,760) and is the top reachable RV rung -
  // rv_n_cap_w = 102 at wt=K/K=2560, so 128 would need the w-load row-chunked
  // into 2 and costs more than it saves (decode: n128 0.80 ms vs n96 0.62 ms
  // under the item-15 issue-cost model). Non-RV builds unaffected.
  n_tile = (n_req < 16 && N >= 96 &&
            dqfp4_fits(m_tile, 96, wt, kt, K, N, block, asz, ssz, dbuf, BM, budget) &&
            96 <= rv_n_cap)
               ? 96
               : n_tile;
#endif
  n_tile = (n_req < 16 && N >= 128 &&
            dqfp4_fits(m_tile, 128, wt, kt, K, N, block, asz, ssz, dbuf, BM, budget)
#if defined(__rv__)
            && 128 <= rv_n_cap
#endif
            )
               ? 128
               : n_tile;
  n_tile = (n_req < 16 && N >= 256 &&
            dqfp4_fits(m_tile, 256, wt, kt, K, N, block, asz, ssz, dbuf, BM, budget)
#if defined(__rv__)
            && 256 <= rv_n_cap
#endif
            )
               ? 256
               : n_tile;
  n_tile = (n_req < 16 && N >= 512 &&
            dqfp4_fits(m_tile, 512, wt, kt, K, N, block, asz, ssz, dbuf, BM, budget)
#if defined(__rv__)
            && 512 <= rv_n_cap
#endif
            )
               ? 512
               : n_tile;
  // 1024 rung. The output store is the second-largest DMA cost in the
  // reference profile and the least efficient: 2.10 MB in 377 us, 5.56 GB/s per
  // core against 32.0 GB/s for the contiguous weight loads, i.e. 16% of the DDR
  // roof. Each store command writes m_tile rows of n_tile * 2 bytes at an
  // N * 2-byte pitch, so n_tile sets the contiguous run length - 1 KB at
  // n_tile = 512 for N = 4096. Doubling it doubles the run and halves the store
  // command count.
  n_tile = (n_req < 16 && N >= 1024 &&
            dqfp4_fits(m_tile, 1024, wt, kt, K, N, block, asz, ssz, dbuf, BM, budget)
#if defined(__rv__)
            && 1024 <= rv_n_cap
#endif
            )
               ? 1024
               : n_tile;
  n_tile = min(N, n_tile);
  // Decode N-split: force MULTIPLE N-tiles per core so the strided N-loop's
  // enable_pipeline() overlaps the weight DMA of tile i+1 with the mm2 TIU of
  // tile i (they are independent engines; the pipeliner is the only construct
  // that relaxes the classic path's GDMA<->TIU build-order stamp). With a single
  // tile (n_tile == n_cur) there is nothing to pipeline, so the mm2 (~2.9 us
  // measured) sits serially AFTER the whole ~62.8 us DDR-bound weight+scale
  // stream; ~4 tiles hide every mm2 but the last under the weight load. n_tile
  // only SHRINKS here, so the host check_mem mirror (budget_ok bills the larger
  // pre-cap n_tile with the same pbuf=2 ping-pong) stays a safe over-estimate and
  // cannot diverge (F30). The cap is derived from n_slice (= div_up(N, core_num),
  // CORE-INDEPENDENT), NOT n_cur: n_tile feeds the wt_b/ot_b *block* shapes that
  // check_mem re-emits on the host, so it must never transitively reach core_idx
  // (tpu_workitem_index is device-only - the same reason m_slice, not m_cur,
  // sizes the allocations). The tail core simply runs fewer tiles via n_cur in
  // the loop bound. Floored at 64 columns so each weight tile is still a large
  // contiguous DMA (64*wt/2 bytes); at M <= 16 the per-tile output store is a few
  // KB, so the shorter store run is irrelevant (unlike prefill, item 1024).
  const int nsplit_n_cap = max(64, (n_slice / 4 / 16) * 16);
  n_tile = use_nsplit ? min(n_tile, nsplit_n_cap) : n_tile;
#if defined(__rv__)
  // Clamp the n_min floor itself (huge N: even n_tile=64 can overshoot the
  // out-store span) - identical shape to the min() one line above.
  n_tile = min(n_tile, rv_n_cap);
  // Item 31 (RV): when the full-K span was affordable only at the narrow probe n
  // (wt_full_narrow), n_tile must stay there - both the LMEM budget and the
  // w-load span were solved at that n. n_cap_wt is 512 (a no-op) otherwise.
  n_tile = min(n_tile, n_cap_wt);
  // Final host-visible gate: flat per-span asserts, no helper calls. The
  // check_mem mirror evaluates the same expressions and rejects the launch
  // with an error return BEFORE any device code runs (on device under RV an
  // assert is a silent hang, so these must never fire there). They fire only
  // when the shape cannot fit under the cap at all - K too wide for the
  // m_tile=16/kt floor (x-load row-chunking TODO), or N so wide that even
  // n_tile=1 overshoots the out-store span (N-splitting TODO) - or on a bug
  // in the caps above.
  assert(n_tile > 0);
  // x-load and out-store are 16-row-chunked under RV: 15-row pitch spans.
  assert(15 * (K * asz) + kt * asz < RV_GDMA_SPAN_LIMIT);        // x-load
  assert((n_tile - 1) * Kh + wt / 2 < RV_GDMA_SPAN_LIMIT);       // w-load
  assert((n_tile - 1) * groupK_ss + (wt / block) * ssz <
         RV_GDMA_SPAN_LIMIT);                                    // ws-load
  assert((m_tile - 1) * Kh + wt / 2 < RV_GDMA_SPAN_LIMIT);       // dump-xq
  assert(15 * (N * asz) + n_tile * asz < RV_GDMA_SPAN_LIMIT);    // out-store
#endif


  const int groupW_t = wt / block;
  const int n_chunks = K / wt; // wt divides K by construction above

  // whole-tensor shapes, for the global side (every core addresses its own row
  // slice of the same global tensors)
  dim4 x_shape = {1, M, 1, K};
  dim4 xb_shape = {1, M, 1, K / 2};
  dim4 wb_shape = {1, N, 1, K / 2};
  dim4 ws_shape = {1, N, 1, groupK};
  dim4 out_shape = {1, M, 1, N};
  auto x_g = gtensor<T>(x_shape, GLOBAL, ptr_x);
  auto w_g = gtensor<uint8>(wb_shape, GLOBAL, ptr_w);
  auto ws_g = gtensor<TS>(ws_shape, GLOBAL, ptr_ws);
  auto out_g = gtensor<T>(out_shape, GLOBAL, ptr_out);
  auto xq_g = gtensor<uint8>(xb_shape, GLOBAL, ptr_xq);
  // bias (BM>0 variants only): a per-output-channel [N] vector in TB (T for
  // BM==1, fp32 for BM==2), added to each output tile right before its store via
  // tiu::fadd (broadcast over the m_t rows - the w8a16_matmul per-channel idiom).
  // ptr_bias is 0 for BM==0, where bias_g is built but never loaded (same
  // null-safe idiom as xq_g under dump_xq=0).
  dim4 bias_shape = {1, 1, 1, N};
  auto bias_g = gtensor<TB>(bias_shape, GLOBAL, ptr_bias);

  // tile shapes: _b allocates with the core-independent tile sizes (F30), _r is
  // the real row/column count of the tile being processed, _c buffers one kt-wide
  // quantization chunk.
  //
  // The resident codes/scales FOLD the wt-chunk index into the C dimension
  // ({1, m_tile*n_chunks, 1, wt/2} instead of {1, m_tile, 1, K/2}), so a k-chunk
  // slice has exactly the natural TPU_ALIGN row pitch that fmm2_bq_f4 assumes and
  // can be handed to the instruction directly - the emitter passes addresses plus
  // L_rows/L_cols/R_cols only, never a stride
  // (ppl lib/Dialect/Ppl/IR/BM1684x2/MM2.cpp:110-141), so an operand must
  // physically carry the instruction's own layout. Each slice also starts at row
  // ci*m_tile, a multiple of LANE_NUM, so it begins at NPU 0 as the firmware
  // asserts. This removes the two operand copies per mm2 call.
  dim4 xt_b = {1, m_tile, 1, kt};
  dim4 xqc_b = {1, m_tile, 1, kt / 2};
  dim4 xsc_b = {1, m_tile, 1, groupK_t};
  dim4 xqa_b = {1, m_tile * n_chunks, 1, wt / 2};
  dim4 xsa_b = {1, m_tile * n_chunks, 1, groupW_t};
  dim4 wt_b = {1, n_tile, 1, wt / 2};
  dim4 wst_b = {1, n_tile, 1, groupW_t};
  dim4 ot_b = {1, m_tile, 1, n_tile};
  // bias tile block shape (BIAS variants): one row of n_tile fp32, broadcast over
  // the m_t output rows by tiu::fadd (the w8a16_matmul per-channel-bias idiom).
  dim4 bias_b = {1, 1, 1, n_tile};
  // parent strides, for writing a kt-wide chunk into its (possibly narrower)
  // slot inside a wt-wide chunk row (F23: never assume a compact pitch)
  dim4 xqa_stride = get_stride<uint8>(xqa_b, TPU_ALIGN);
  dim4 xsa_stride = get_stride<TS>(xsa_b, TPU_ALIGN);
#if defined(__rv__)
  // RV row-chunked transfers (see RV_GDMA_SPAN_LIMIT): parent row pitches for
  // the 16-row sub-slices of x_local / out_local (same F23 idiom as above -
  // a slice must carry the parent's TPU_ALIGN pitch, and 16-row offsets keep
  // every sub-slice starting at NPU 0).
  dim4 xt_stride = get_stride<T>(xt_b, TPU_ALIGN);
  dim4 ot_stride = get_stride<T>(ot_b, TPU_ALIGN);
#endif

  const float inv_max_gxs = 1.0f / (DQFP4_MAX * global_x_scale);
  // The codes represent x/global_x_scale and the requant operand multiplies it
  // back, so the global scale takes part in the quantization itself and |xq|
  // stays within FP4_MAX whatever its value. Both scalars are device-side fp32
  // divisions evaluated once, outside the tile loops.
  const float inv_gxs = 1.0f / global_x_scale;
  // The requant operand. global_x_scale alone would cancel: the codes carry
  // x/global_x_scale and the instruction multiplies it back, so the op is a
  // plain matmul of x against wq*ws. A two-level (NVFP4 style) weight stores
  // the RAW quantization byte, which still carries the per-tensor weight global
  // scale, so divide that back out here. One device-side fp32 division, hoisted
  // out of every loop, and the instruction's requant operand is a scalar it
  // already takes - no extra work anywhere.
  const float out_scale = global_x_scale / global_w_scale;

  // opt-Bc block-width selection, hoisted OUT of the m0 loop (see the opt-Bc
  // comment below for why). Every input is an m0-invariant kernel argument, so
  // this is semantics-preserving; the straight-line ladder must match dqfp4_fits'
  // acceptance ladder and the host obc_n exactly (F30).
  int Nc = 0;
  if (!use_nsplit && n_chunks == 1) {
    if (dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N, block, asz, ssz, dbuf,
                      BM, budget) <= budget) {
      Nc = N;
    } else if (N / 2 * 2 == N && N / 2 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 2, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 2;
    } else if (N / 3 * 3 == N && N / 3 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 3, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 3;
    } else if (N / 4 * 4 == N && N / 4 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 4, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 4;
    } else if (N / 5 * 5 == N && N / 5 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 5, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 5;
    } else if (N / 6 * 6 == N && N / 6 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 6, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 6;
    } else if (N / 8 * 8 == N && N / 8 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 8, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 8;
    } else if (N / 10 * 10 == N && N / 10 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 10, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 10;
    } else if (N / 12 * 12 == N && N / 12 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 12, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 12;
    } else if (N / 16 * 16 == N && N / 16 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 16, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 16;
    } else if (N / 20 * 20 == N && N / 20 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 20, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 20;
    } else if (N / 24 * 24 == N && N / 24 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 24, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 24;
    } else if (N / 32 * 32 == N && N / 32 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 32, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 32;
    } else if (N / 48 * 48 == N && N / 48 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 48, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 48;
    } else if (N / 64 * 64 == N && N / 64 > 2048 &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, N / 64, block, asz,
                             ssz, dbuf, BM, budget) <= budget) {
      Nc = N / 64;
    } else if (2048 < N &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, 2048, block, asz, ssz,
                             dbuf, BM, budget) <= budget) {
      Nc = 2048;
    } else if (1024 < N &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, 1024, block, asz, ssz,
                             dbuf, BM, budget) <= budget) {
      Nc = 1024;
    } else if (512 < N &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, 512, block, asz, ssz,
                             dbuf, BM, budget) <= budget) {
      Nc = 512;
    } else if (256 < N &&
               dqfp4_ob_fits(m_tile, n_tile, wt, kt, K, 256, block, asz, ssz,
                             dbuf, BM, budget) <= budget) {
      Nc = 256;
    }
  }
  // opt-Bc (chunked out_block) MUST run OUTSIDE the m0 loop: a pipelined
  // (enable_pipeline) loop two for-levels deep - the tile loop inside the chunk
  // loop inside the m0 loop - is lowered by the frontend with an explicit
  // iter_arg (a counter plus a floor-reconstructed induction), and the pipeliner
  // rejects every yield operand it has not staged with "only support loop
  // carried dependency with a distance of 1" (ppl
  // lib/Dialect/Ppl/Transforms/Pipeline.cpp:305-316). ONE for-level is fine (the
  // flat opt-B and strided loops inside the m0 loop below), two are not: repros
  // tg/tc (chunk loop at kernel scope) PASS while tb/sb (the same code inside a
  // runtime-bound m0 loop) FAIL, 2026-10-31. So the chunk path is gated to a
  // SINGLE M pass and quantizes here once instead of per m0 tile; a multi-pass
  // shape keeps the per-tile strided store below (its budget is n_tile-based, so
  // the fallback always fits whenever the block mode does not). m_slice, NOT
  // m_cur: the gate has to be core-independent, and the host obc_n mirrors it
  // exactly (F30).
  // Block width: the widest column chunk [m_tile, Nc] that fits, Nc in
  // {2048,1024,512,256} (largest first, Nc < N) - one store per chunk, run =
  // Nc*asz >= 2048B for Nc >= 1024, i.e. at or past the DRAM burst/page
  // threshold the measured write curve jumps at (4.4 GB/s at a 128B run on down,
  // 7.9 at a 1536B run on gate_up, 21-29 at >= 2048B). The alternatives were a
  // per-tile strided store or an m128 two-pass full block (2x weight re-read:
  // +45% on the board).
  // Chunk-store WAR safety with a SINGLE block buffer (no ping-pong): the store
  // is built after all of its chunk's moves (the build-order stamp waits for
  // them), and the next chunk's first weight load queues behind the store on the
  // single GDMA engine while the moves that would rewrite the block depend on
  // that load via their mm2 - so the 9.3-1-style WAR cannot arise, and the store
  // bytes ride the same single engine as the loads (no extra serial time).
#if !defined(__rv__)
  const int obc_mode = (Nc > 0 && Nc < N && m_slice <= m_tile) ? 1 : 0;
  if (obc_mode != 0) {
    const int m_t = min(m_tile, m_cur); // single M pass, so this is m0 == 0
    const int rows = Ms;                // first global row of this tile
    dim4 xqa_r = {1, m_t, 1, wt / 2};
    dim4 xsa_r = {1, m_t, 1, groupW_t};
    dim4 xq_fp4_r = {1, m_t, 1, wt};
    auto xq_all = tensor<uint8>(xqa_b);
    auto xs_all = tensor<TS>(xsa_b);
    // opt-4/opt-5 quantization, DUPLICATED from the m0 loop body below (same
    // expressions, so the same command stream): the copy is what buys the flat
    // single-for-level chunk loop. n_chunks == 1 here, so only the M-chunk form
    // applies. KEEP THE TWO COPIES IN SYNC.
    {
      const int mqc_raw = (m_tile * kt / K) / 16 * 16; // LANE_NUM multiple
      const int mqc = (mqc_raw < 16) ? 16 : mqc_raw;
      dim4 xtm_b = {1, mqc, 1, K};
      dim4 xqcm_b = {1, mqc, 1, K / 2};
      dim4 xscm_b = {1, mqc, 1, groupK};
      for (int mq0 = 0; mq0 < m_t; mq0 += mqc) {
        // opt-5: overlap the next M-chunk's contiguous full-K activation load
        // with this chunk's quantize TIU (see the m0 loop body).
        enable_pipeline();
        const int mqr = min(mqc, m_t - mq0);
        dim4 xtm_r = {1, mqr, 1, K};
        dim4 xqcm_r = {1, mqr, 1, K / 2};
        dim4 xscm_r = {1, mqr, 1, groupK};
        auto x_local = make_tensor<T>(xtm_b, xtm_r);
        auto xq_c = make_tensor<uint8>(xqcm_b, xqcm_r);
        auto xs_c = make_tensor<TS>(xscm_b, xscm_r);
        dim4 x_off = {0, rows + mq0, 0, 0};
        dma::load(x_local, x_g.sub_view(xtm_r, x_off));
        dqfp4_quant_tile<T, TS>(xq_c, xs_c, x_local, mqc, mqr, K, block,
                                inv_max_gxs, inv_gxs);
        dim4 xq_off = {0, mq0, 0, 0};
        tiu::move(xq_all.sub_view(xqcm_r, xq_off).view(xqcm_r, xqa_stride),
                  xq_c);
        tiu::move(xs_all.sub_view(xscm_r, xq_off).view(xscm_r, xsa_stride),
                  xs_c);
      }
    }
    // verification-only dump (see the m0 loop body). n_chunks == 1 here, and
    // Nc > 0 implies M-split, so every core dumps its own row slice.
    if (dump_xq != 0) {
      dim4 sl_off = {0, 0, 0, 0};
      dim4 g_off = {0, rows, 0, 0};
      dma::store(xq_g.sub_view(xqa_r, g_off),
                 xq_all.sub_view(xqa_r, sl_off).view(TPU_ALIGN));
    }
    // ONE resident [m_tile, Nc] block buffer for all chunks (single copy: the
    // TIU moves write it, the chunk store reads it).
    dim4 ob_b = {1, m_tile, 1, Nc};
    auto out_block = make_tensor<T>(ob_b, ob_b);
    dim4 ob_stride = get_stride<T>(ob_b, TPU_ALIGN);
    // ONE resident bias row per CHUNK ([1,1,1,Nc], loaded once per chunk). The
    // fadd operand has to be lane-replicated, so it costs Nc*asz_bias PER LANE
    // and is billed block-wide in dqfp4_ob_fits - i.e. the Nc ladder itself
    // decides whether the kernel can afford it (gate/up Nc=4864 -> 9,728 B/lane,
    // 98.8% of budget; a full [N] row would be 19,456 and does not fit, which is
    // why this is sized by Nc and not by N). Unused/DCE'd for BM==0.
    dim4 bb_b = {1, 1, 1, Nc};
    auto bias_all = make_tensor<TB>(bb_b, bb_b);
    dim4 bb_stride = get_stride<TB>(bb_b, TPU_ALIGN);
    for (int c0 = 0; c0 < N; c0 += Nc) {
      const int Ncur = min(Nc, N - c0);
      if constexpr (BM > 0) {
        // ONE GDMA command for this chunk's bias columns, replacing Ncur/n_tile
        // per-tile loads (board-measured 0.33 us of GDMA dead time per command:
        // 300 bias loads cost 99.9 us at N=76800, 1.2% of the kernel).
        dim4 bc_r = {1, 1, 1, Ncur};
        dim4 bc_off = {0, 0, 0, c0};
        dma::load(bias_all.view(bc_r), bias_g.sub_view(bc_r, bc_off));
      }
      // The tile loop is chunk-RELATIVE (induction j from 0, block offsets
      // in j only) so the pipeliner's distance-1 analysis sees exactly the
      // flat opt-B pattern; c0 appears only in the GLOBAL load/store
      // offsets (no LMEM loop-carried dependency touches it).
      for (int j = 0; j < Ncur; j += n_tile) {
        enable_pipeline();
        const int n_t = min(n_tile, Ncur - j);
        dim4 wt_r = {1, n_t, 1, wt / 2};
        dim4 w_fp4_r = {1, n_t, 1, wt};
        dim4 wst_r = {1, n_t, 1, groupW_t};
        dim4 ot_r = {1, m_t, 1, n_t};
        auto w_t = make_tensor<uint8>(wt_b, wt_r);
        auto ws_t = make_tensor<TS>(wst_b, wst_r);
        auto out_local = make_tensor<T>(ot_b, ot_r);
        // single span: k1 == 0 and wt == K, so weight and scale start at K offset 0
        dim4 w_off = {0, c0 + j, 0, 0};
        dim4 ws_g_off = {0, c0 + j, 0, 0};
        dma::load(w_t, w_g.sub_view(wt_r, w_off));
        dma::load(ws_t, ws_g.sub_view(wst_r, ws_g_off));
        // the resident chunk-0 slice IS the whole-K operand - no copy (natural
        // TPU_ALIGN pitch, row offset 0 starts at NPU 0).
        dim4 sl_off = {0, 0, 0, 0};
        auto xq_local = xq_all.sub_view(xqa_r, sl_off)
                            .view(TPU_ALIGN)
                            .view<fp4>(xq_fp4_r);
        auto xs_local = xs_all.sub_view(xsa_r, sl_off).view(TPU_ALIGN);
        auto w_local = w_t.view<fp4>(w_fp4_r);
        // opt-2: no accumulation, so the mm2 emits the activation dtype straight
        // out - no fp32 accumulator round-trip and no drain cast (see item 19).
        // BIAS: route through an fp32 accumulator so the fp32 bias is added at
        // full precision, then drain to T (the item-19 shortcut is skipped).
        if constexpr (BM == 2) {
          auto acc_b = make_tensor<fp32>(ot_b, ot_r);
          tiu::fmm2_bq_f4(acc_b, xq_local, w_local, xs_local, ws_t,
                          out_scale, gshift, false, true);
          dim4 bs_r = {1, 1, 1, n_t};
          dim4 bs_off = {0, 0, 0, j};
          // slice of the resident block-wide bias row (no DMA here)
          auto sub_bias =
              bias_all.sub_view(bs_r, bs_off).view(bs_r, bb_stride);
          tiu::fadd(acc_b, acc_b, sub_bias);
          tiu::cast(out_local, acc_b);
        } else {
          tiu::fmm2_bq_f4(out_local, xq_local, w_local, xs_local, ws_t,
                          out_scale, gshift, false, true);
          if constexpr (BM == 1) {
            dim4 bs_r = {1, 1, 1, n_t};
            dim4 bs_off = {0, 0, 0, j};
            // slice of the resident block-wide bias row (no DMA here)
            auto sub_bias =
                bias_all.sub_view(bs_r, bs_off).view(bs_r, bb_stride);
            tiu::fadd(out_local, out_local, sub_bias);
          }
        }
        // this tile's column slice of the resident chunk block - the same
        // parent-stride move idiom as the xq_all writes in the quant loop
        dim4 os_off = {0, 0, 0, j};
        tiu::move(out_block.sub_view(ot_r, os_off).view(ot_r, ob_stride),
                  out_local);
      }
      // one store per chunk: [rows, rows+m_t) x [c0, c0+Ncur) of out_g - a
      // single long-run (Ncur*asz) strided store instead of Ncur/n_tile short
      // per-tile runs; the block slice keeps the parent pitch
      dim4 ob_sr = {1, m_t, 1, Ncur};
      dim4 zb_off = {0, 0, 0, 0};
      dim4 out_off = {0, rows, 0, c0};
      dma::store(out_g.sub_view(ob_sr, out_off),
                 out_block.sub_view(ob_sr, zb_off).view(ob_sr, ob_stride));
    }
  } else
#endif
  for (int m0 = 0; m0 < m_cur; m0 += m_tile) {
    const int m_t = min(m_tile, m_cur - m0);
    const int rows = Ms + m0; // first global row of this tile
    dim4 xt_r = {1, m_t, 1, kt};
    dim4 xqc_r = {1, m_t, 1, kt / 2};
    dim4 xsc_r = {1, m_t, 1, groupK_t};
    // one wt chunk of the folded resident buffers: this is exactly the
    // fmm2_bq_f4 operand shape, at row offset ci * m_tile
    dim4 xqa_r = {1, m_t, 1, wt / 2};
    dim4 xsa_r = {1, m_t, 1, groupW_t};
    dim4 xq_fp4_r = {1, m_t, 1, wt};

    // the resident quantized activation of this row tile: the whole K, folded
    // per wt chunk, so the N loop below reuses it instead of quantizing the same
    // rows again
    auto xq_all = tensor<uint8>(xqa_b);
    auto xs_all = tensor<TS>(xsa_b);
#if !defined(__rv__)
    // opt-4 (classic/TDI, single K span): quantize in M-CHUNKS over the WHOLE K
    // instead of in K-chunks over all m_tile rows. Reason: the activation lives in
    // global memory as [M, K] row-major, so a K-chunk load is m_tile rows of only
    // kt*asz contiguous bytes at a K*asz row stride (measured 14 GB/s at kt=640,
    // 22.7 at kt=1280 - short strided runs), while an M-chunk load is mqc FULL-K
    // rows = one contiguous mqc*K*asz run (the DDR roof). The fp32 scratch is
    // mqc*K per chunk, and mqc = m_tile*kt/K makes that product equal the
    // m_tile*kt the K-chunk path (and the host budget_ok / check_mem oracle)
    // already bill, so this is free in LMEM and needs no host or ABI change; the
    // chunk COUNT is also unchanged (m_tile/mqc == K/kt), so cost_us still holds.
    // 'kt' here is the host-chosen quant chunk, reused purely as the scratch-size
    // knob. The codes cover the whole K, exactly the single wt=K span the mm2
    // consumes, so no wt-chunk folding is needed (n_chunks == 1).
    if (n_chunks == 1) {
      const int mqc_raw = (m_tile * kt / K) / 16 * 16; // LANE_NUM multiple
      const int mqc = (mqc_raw < 16) ? 16 : mqc_raw;
      dim4 xtm_b = {1, mqc, 1, K};
      dim4 xqcm_b = {1, mqc, 1, K / 2};
      dim4 xscm_b = {1, mqc, 1, groupK};
      for (int mq0 = 0; mq0 < m_t; mq0 += mqc) {
        // opt-5 (quant parallel): overlap the next M-chunk's contiguous full-K
        // activation load with this chunk's quantize TIU. enable_pipeline()
        // ping-pongs x_local (charged via abuf in dqfp4_fits / budget_ok) and
        // wraps the body in parallel_start/parallel_stop - the only construct
        // that relaxes the classic path's cross-engine dependency stamp. Unlike
        // pipelining the K-chunk loop (which forces a smaller kt and thus SHORTER
        // STRIDED loads - the measured task-1 regression), shrinking mqc to afford
        // the second buffer keeps each load a single contiguous mqc*K run, so the
        // overlap costs no load efficiency.
        enable_pipeline();
        const int mqr = min(mqc, m_t - mq0);
        dim4 xtm_r = {1, mqr, 1, K};
        dim4 xqcm_r = {1, mqr, 1, K / 2};
        dim4 xscm_r = {1, mqr, 1, groupK};
        auto x_local = make_tensor<T>(xtm_b, xtm_r);
        auto xq_c = make_tensor<uint8>(xqcm_b, xqcm_r);
        auto xs_c = make_tensor<TS>(xscm_b, xscm_r);
        // one contiguous run: mqr full-K rows starting at global row rows+mq0
        dim4 x_off = {0, rows + mq0, 0, 0};
        dma::load(x_local, x_g.sub_view(xtm_r, x_off));
        dqfp4_quant_tile<T, TS>(xq_c, xs_c, x_local, mqc, mqr, K, block,
                                inv_max_gxs, inv_gxs);
        // row-slice of the resident codes/scales: mq0 is a LANE_NUM multiple so the
        // slice starts at NPU 0, and xqa_stride/xsa_stride carry the parent pitch
        dim4 xq_off = {0, mq0, 0, 0};
        tiu::move(xq_all.sub_view(xqcm_r, xq_off).view(xqcm_r, xqa_stride), xq_c);
        tiu::move(xs_all.sub_view(xscm_r, xq_off).view(xscm_r, xsa_stride), xs_c);
      }
    } else
#endif
    {
      // K-chunked quantization: the RV path always (its GDMA span caps row-chunk
      // the load below), and the classic multi-span path (wt < K), where the codes
      // must be folded per wt chunk so each mm2 K-span slice carries the
      // instruction's own layout. One DMA stage (activation chunk) then one TIU
      // stage (quantize chain + the two moves into the resident buffers).
      auto x_local = make_tensor<T>(xt_b, xt_r);
      auto xq_c = make_tensor<uint8>(xqc_b, xqc_r);
      auto xs_c = make_tensor<TS>(xsc_b, xsc_r);
      for (int k0 = 0; k0 < K; k0 += kt) {
#ifdef DQFP4_PIPELINE
        // Experimental (build with --extra_plflags -DDQFP4_PIPELINE): overlap the
        // activation DMA with the quantize TIU by ping-ponging x_local. Off by
        // default - on the classic path it forces a smaller ktile (dbuf=2), whose
        // shorter strided loads cost more than the overlap saves (measured: kt
        // 1280->640 dropped the act load from 22.7 to 14 GB/s). opt-4 removes the
        // strided-load penalty at the source instead.
        enable_pipeline();
#endif
#if defined(__rv__)
        // RV row-chunked x-load: a full-m_tile strided load spans
        // (m_tile-1)*K*asz bytes (322,816 at m64/K2560 - >= 2^17 wedges the
        // IFE-translated GDMA from the 2nd instance on). 16-row sub-loads cap
        // the span at 15*K*asz + kt*asz (77,056 at K2560 - proven green x34
        // repeats). The TIU chain below still runs on the FULL m_t rows of
        // x_local, so quant command count follows the chunk count, not the
        // sub-load count.
        for (int j0 = 0; j0 < m_t; j0 += 16) {
          const int jr = min(16, m_t - j0);
          dim4 xj_r = {1, jr, 1, kt};
          dim4 xj_l_off = {0, j0, 0, 0};
          dim4 xj_g_off = {0, rows + j0, 0, k0};
          dma::load(x_local.sub_view(xj_r, xj_l_off).view(xj_r, xt_stride),
                    x_g.sub_view(xj_r, xj_g_off));
        }
#else
        dim4 x_off = {0, rows, 0, k0};
        dma::load(x_local, x_g.sub_view(xt_r, x_off));
#endif
        dqfp4_quant_tile<T, TS>(xq_c, xs_c, x_local, m_tile, m_t, kt, block,
                                inv_max_gxs, inv_gxs);
        // this kt chunk's slot: row ci*m_tile of the folded buffer, at a column
        // offset inside that chunk's wt-wide rows (kt <= wt)
        const int ci = k0 / wt;
        const int in_chunk = k0 - ci * wt;
        dim4 xq_off = {0, ci * m_tile, 0, in_chunk / 2};
        tiu::move(xq_all.sub_view(xqc_r, xq_off).view(xqc_r, xqa_stride), xq_c);
        dim4 xs_off = {0, ci * m_tile, 0, in_chunk / block};
        tiu::move(xs_all.sub_view(xsc_r, xs_off).view(xsc_r, xsa_stride), xs_c);
      }
    }

    // Verification-only dump of the quantized activation, skipped when the
    // caller passes dump_xq = 0 (the production host API does, and then never
    // supplies a buffer). The block scale itself is consumed by the matmul - the
    // instruction dequantizes with it internally - and is deliberately not
    // exported: it is reproducible bit for bit from x on the host. The resident
    // buffer is folded per wt chunk, so this is n_chunks stores per row tile.
    // Under N-split every core holds the SAME full-M codes, so only core 0 dumps
    // (the others would write identical bytes to the same global range).
    if (dump_xq != 0 && (!use_nsplit || core_idx == 0)) {
      for (int ci = 0; ci < n_chunks; ci++) {
        dim4 sl_off = {0, ci * m_tile, 0, 0};
        dim4 g_off = {0, rows, 0, ci * (wt / 2)};
        dma::store(xq_g.sub_view(xqa_r, g_off),
                   xq_all.sub_view(xqa_r, sl_off).view(TPU_ALIGN));
      }
    }

    // 3. block-quant fp4 matmul over the N tiles, accumulating along K into a
    //    per-tile fp32 accumulator. requant is applied after the accumulation,
    //    so only the last K span carries global_x_scale; the intermediate ones
    //    pass a literal 0 os, which makes the emitter use the no-requant
    //    instruction (CR0 on the rv path). A *runtime* zero would instead
    //    multiply the accumulator by zero.
#if defined(__rv__)
    // Item 15/16 (RV): weight prefetch by N-loop ROTATION - the only form of
    // GDMA/TIU overlap this kernel can afford.
    //
    // Board evidence (ppl/test_dyn_quant_fp4_matmul/profiling/result0, the RV
    // item-11 build: 4038.8 us, 4184 cmds/core, tile m64/n64/kt128/wt1280):
    //   span 3.90 ms = engine-busy 1.43 ms + BOTH-ENGINES-IDLE 2.47 ms (63%),
    //   GDMA/TIU overlap 1.4 us, span/cmd 0.93 us. Per class: w-load 40,960 B
    //   x512 = 685.2 us (avg 1338 ns), ws-load 5,120 B x512 = 276.8 us,
    //   out-store 2,048 B x1024 = 175.6 us (avg 171 ns, but ~1.0 us of ISSUE
    //   gap each), x-load 4,096 B x320 = 128.7 us. So 962 us of the 1.27 ms of
    //   GDMA time is the weight stream, and it is fully exposed: the load for
    //   tile i+1 is only built after tile i's four out-store descriptors, so it
    //   lands immediately before the mm2 that consumes it (measured at a tile
    //   boundary: 1507 ns of gap, then a 1434 ns w-load, then the mm2 206 ns
    //   after the ws-load ends).
    // Rotating the loop - prologue load for tile 0, and prefetch tile i+1 at
    // the END of body i - puts ~5 us of out-store descriptor building between
    // issue and use, so the transfer completes inside the issue shadow of the
    // commands that follow it instead of stretching the critical path.
    // Cost: ZERO extra LMEM (the same single w/ws tile buffer, hoisted out of
    // the N loop and re-viewed per tile exactly as make_tensor(block, real)
    // does) and zero extra commands (the k1 == 0 load moves, it is not
    // duplicated). The prefetch overwrites the tile the mm2 has just read, and
    // that WAR is enforced by the IFE: in the unrotated stream the k1 = 1
    // w-load already starts 82 ns after the mm2 that read the same buffer
    // ends, i.e. the translation path does stamp TIU -> GDMA dependencies.
    //
    // enable_pipeline() is deliberately NOT used for this: it multi-buffers
    // EVERY loop-local allocation, so a second weight tile
    // (n_tile*(wt/2 + (wt/block)*ssz) = 92,160 B at m64/n64/wt=K) plus the
    // doubled fp32 quantization scratch take the modelled peak to 301 KB
    // against a 245 KB budget, which demotes m_tile to 32 and doubles the
    // command count - the measured TDI v4pipe regression (14.81 ms vs
    // 6.90 ms, overlap still 0.0003 ms). Cross-m-pass pipelining (quant of
    // pass i+1 hidden in pass i's weight stream) is likewise unaffordable: it
    // needs a SECOND resident code/scale buffer, +92,160 B at m64.
    // TDI cannot use rotation: its descriptors carry a full cross-engine
    // dependency stamp on every command (gen_cmd.c:17-18, cmd_id_proc.h), which
    // totally orders GDMA against TIU by BUILD sequence - whoever is emitted later
    // waits for the earlier one, so a hand-rotated prefetch into a second buffer
    // still serializes. The classic path therefore overlaps through the pipeliner
    // instead: enable_pipeline() on the single-span N loop (see the non-RV branch
    // below), which ping-pongs the buffers and wraps the body in
    // parallel_start/parallel_stop, the only construct that relaxes that order.
    auto w_all = tensor<uint8>(wt_b);
    auto ws_all = tensor<TS>(wst_b);
    const int n_t0 = min(n_tile, N);
    dim4 wt_r0 = {1, n_t0, 1, wt / 2};
    dim4 wst_r0 = {1, n_t0, 1, groupW_t};
    dim4 w_goff0 = {0, 0, 0, 0};
    dma::load(w_all.view(wt_r0), w_g.sub_view(wt_r0, w_goff0));
    dma::load(ws_all.view(wst_r0), ws_g.sub_view(wst_r0, w_goff0));
#endif
#if defined(__rv__)
    for (int n0 = 0; n0 < N; n0 += n_tile) {
      const int n_t = min(n_tile, N - n0);
      dim4 wt_r = {1, n_t, 1, wt / 2};
      dim4 w_fp4_r = {1, n_t, 1, wt};
      dim4 wst_r = {1, n_t, 1, groupW_t};
      dim4 ot_r = {1, m_t, 1, n_t};
      // same buffers the prologue/prefetch filled: make_tensor(block, real) is
      // tensor(block).view(real), so re-viewing the hoisted allocation is
      // byte-for-byte the same operand.
      auto w_t = w_all.view(wt_r);
      auto ws_t = ws_all.view(wst_r);
      // Item 30: with a single K span there is no accumulation - item 19 writes
      // the activation dtype straight out of the mm2 - so the fp32 accumulator is
      // never touched. Allocate one row instead of m_tile; dqfp4_fits stops
      // billing m_tile*4 per column in that case (see accb), so model and
      // allocation agree.
      const int acc_rows_b = (n_chunks > 1 || BM == 2) ? m_tile : 1;
      const int acc_rows_r = (n_chunks > 1 || BM == 2) ? m_t : 1;
      dim4 acc_b = {1, acc_rows_b, 1, n_tile};
      dim4 acc_r = {1, acc_rows_r, 1, n_t};
      auto acc_local = make_tensor<fp32>(acc_b, acc_r);
      auto out_local = make_tensor<T>(ot_b, ot_r);

      for (int k1 = 0; k1 < K; k1 += wt) {
        // w/ws only advance along this tile's N range and along K
        dim4 w_off = {0, n0, 0, k1 / 2};
        dim4 ws_g_off = {0, n0, 0, k1 / block};
        // Item 15/16 (RV): k1 == 0 is already resident - the prologue loaded it
        // for the first tile and every later body prefetched it at its end. Only
        // the k1 > 0 spans of a multi-chunk K still load here. The branch holds
        // DMA calls only, no scalar assignment (F20).
        if (k1 > 0) {
          dma::load(w_t, w_g.sub_view(wt_r, w_off));
          dma::load(ws_t, ws_g.sub_view(wst_r, ws_g_off));
        }
        // this K span's operands ARE the resident chunk slices - no copy: the
        // folded layout gives the slice the natural TPU_ALIGN row pitch the
        // instruction assumes, and ci*m_tile is a multiple of LANE_NUM so it
        // starts at NPU 0.
        dim4 sl_off = {0, (k1 / wt) * m_tile, 0, 0};
        auto xq_local = xq_all.sub_view(xqa_r, sl_off)
                            .view(TPU_ALIGN)
                            .view<fp4>(xq_fp4_r);
        auto xs_local = xs_all.sub_view(xsa_r, sl_off).view(TPU_ALIGN);
        auto w_local = w_t.view<fp4>(w_fp4_r);
        if (k1 + wt >= K) {
          if (k1 == 0) {
            // Item 19: single K span (wt == K, n_chunks == 1) => there is no
            // result_add accumulation, so the instruction may emit the activation
            // dtype directly: MM2.cpp:40 keeps Y a float type FP32/FP16/BFP16 and
            // only result_add forces fp32 (CheckStatic.cpp "result_add is only
            // supported when output is fp32"). Kills the per-(m,n)-tile drain cast
            // and the acc round-trip. Rounding is unchanged: global_x_scale rides
            // on os inside the mm2, and the deleted cast was the single
            // fp32->bf16 rounding the instruction now performs itself.
            if constexpr (BM == 2) {
              tiu::fmm2_bq_f4(acc_local, xq_local, w_local, xs_local, ws_t,
                              out_scale, gshift, false, true);
            } else {
              tiu::fmm2_bq_f4(out_local, xq_local, w_local, xs_local, ws_t,
                              out_scale, gshift, false, true);
            }
          } else {
            tiu::fmm2_bq_f4(acc_local, xq_local, w_local, xs_local, ws_t,
                            out_scale, gshift, true, true);
          }
        } else {
          tiu::fmm2_bq_f4(acc_local, xq_local, w_local, xs_local, ws_t, 0.0f,
                          gshift, k1 > 0, true);
        }
      }

      // Item 19: the drain cast only exists for the accumulating path; with a
      // single K span the last mm2 wrote out_local directly (above). BIAS always
      // accumulates in fp32 (acc_local is full-size above), so it adds the fp32
      // bias to acc_local and always drains to T.
      if constexpr (BM == 2) {
        dim4 bs_r = {1, 1, 1, n_t};
        dim4 bs_off = {0, 0, 0, n0};
        auto sub_bias = make_tensor<TB>(bias_b, bs_r);
        dma::load(sub_bias, bias_g.sub_view(bs_r, bs_off));
        tiu::fadd(acc_local, acc_local, sub_bias);
        tiu::cast(out_local, acc_local);
      } else {
        if (n_chunks > 1) {
          tiu::cast(out_local, acc_local);
        }
        if constexpr (BM == 1) {
          dim4 bs_r = {1, 1, 1, n_t};
          dim4 bs_off = {0, 0, 0, n0};
          auto sub_bias = make_tensor<TB>(bias_b, bs_r);
          dma::load(sub_bias, bias_g.sub_view(bs_r, bs_off));
          tiu::fadd(out_local, out_local, sub_bias);
        }
      }
      // Item 15/16 (RV): the rotated load - bring the NEXT tile's first K span in
      // now, so its 1.3-2.4 us of GDMA time runs inside the issue shadow of the
      // four out-store descriptors below (~1.0 us of RISC-V work each, measured)
      // instead of sitting on the critical path in front of the next mm2. The mm2
      // of this tile has already read w_all/ws_all; the IFE enforces that WAR (see
      // the rotation note above). Guarded, and the branch holds DMA calls plus
      // their shape/offset constants only (F20).
      if (n0 + n_tile < N) {
        const int n_tp = min(n_tile, N - n0 - n_tile);
        dim4 wt_rp = {1, n_tp, 1, wt / 2};
        dim4 wst_rp = {1, n_tp, 1, groupW_t};
        dim4 w_goffp = {0, n0 + n_tile, 0, 0};
        dma::load(w_all.view(wt_rp), w_g.sub_view(wt_rp, w_goffp));
        dma::load(ws_all.view(wst_rp), ws_g.sub_view(wst_rp, w_goffp));
      }
      // RV row-chunked out-store: the full-m_tile store spans (m_tile-1)*N*asz
      // (516,352 at m64/N4096); 16-row chunks cap it at 15*N*asz + n_t*asz =
      // 123,008 (st4096-proven green).
      for (int j0 = 0; j0 < m_t; j0 += 16) {
        const int jr = min(16, m_t - j0);
        dim4 oj_r = {1, jr, 1, n_t};
        dim4 oj_l_off = {0, j0, 0, 0};
        dim4 oj_g_off = {0, rows + j0, 0, n0};
        dma::store(out_g.sub_view(oj_r, oj_g_off),
                   out_local.sub_view(oj_r, oj_l_off).view(oj_r, ot_stride));
      }
    }
#else
    // opt-1 (classic/TDI): overlap GDMA and TIU. The firmware stamps every
    // descriptor with the other engine's current cmd id (gen_cmd.c:17-18,
    // cmd_id_proc.h), which totally orders GDMA against TIU by BUILD sequence -
    // the later-built command always waits for the earlier one - so a hand-rotated
    // prefetch into a second buffer still serializes. The only construct that
    // relaxes it is the pipeliner: enable_pipeline() ping-pongs the loop-local
    // buffers and wraps the body in parallel_start/parallel_stop, inside which the
    // two engines run concurrently (Pipeline.cpp createKernel, has_tiu_and_dma).
    // This is the matmul.pl idiom.
    //
    // It is applied ONLY to the single-K-span case (wt == K, n_chunks == 1), which
    // pick_tilings prefers and which opt-2 reduces to an accumulation-free
    // load -> mm2 -> store body. Pipelining the multi-span loop would ping-pong the
    // loop-carried fp32 accumulator and break result_add, so that path keeps the
    // unrotated nested loop below.
    // The store paths below are SEQUENTIAL ifs (one nesting level each), NOT
    // nested: a pipelined loop sitting behind TWO scf.if levels inside the m0
    // loop makes the frontend thread its induction as an explicit iter_arg
    // (counter + floor-reconstruction), which the pipeliner rejects with
    // "only support loop carried dependency with a distance of 1" (isolated in
    // /tmp/opencode repros: rs 1-level PASS vs sa/sb 2-level FAIL, 2026-10-30).
    // opt-B: assemble every tile into a resident [m_tile, N] row block with TIU
    // moves and store the block ONCE, contiguously, so the store leaves the
    // run-length-bound strided regime (measured 5.0/9.8/12.4/21.2 GB/s at
    // 512/1024/1536/2048B runs; a 1536B run on a 38912B pitch measured even
    // worse, 7.9 GB/s). [rows, rows+m_t) x [0, N) of out_g is ONE DDR range, so
    // the store runs at the contiguous roof; the move is TIU and hides under the
    // GDMA weight stream; out_local becomes TIU-only (mm2 writes it, the move
    // reads it, both in order on one engine), so it is NOT ping-ponged and there
    // is no cross-iteration store race by construction (contrast 9.3-1).
    // Nc == N selects exactly this mode (dqfp4_ob_fits, mirrored by budget_ok /
    // obc_n - F30). A NARROWER block (opt-Bc, Nc < N) cannot live here: its
    // chunk loop would put the pipelined tile loop TWO for-levels deep, which
    // the pipeliner rejects - see the opt-Bc branch above the m0 loop.
    // N-split stores a disjoint column slice per core, so a resident full-row
    // block does not apply (it is sized to N and would race across cores);
    // decode takes the strided per-tile store below, whose LMEM budget is
    // n_tile-based and therefore split-independent (the host check_mem mirror is
    // unchanged, F30). At M <= 16 the store is tiny.
    if (n_chunks == 1 && Nc == N) {
      dim4 ob_b = {1, m_tile, 1, N};
      dim4 ob_r = {1, m_t, 1, N};
      auto out_block = make_tensor<T>(ob_b, ob_r);
      dim4 ob_stride = get_stride<T>(ob_b, TPU_ALIGN);
      // ONE resident bias row for the whole [m_tile, N] block, loaded once per
      // row tile instead of once per n_tile (see the opt-Bc branch for why this
      // is billed block-wide in dqfp4_ob_fits). Unused/DCE'd for BM==0.
      dim4 bb_b = {1, 1, 1, N};
      auto bias_all = make_tensor<TB>(bb_b, bb_b);
      dim4 bb_stride = get_stride<TB>(bb_b, TPU_ALIGN);
      if constexpr (BM > 0) {
        dma::load(bias_all, bias_g);
      }
      for (int n0 = 0; n0 < N; n0 += n_tile) {
        enable_pipeline();
        const int n_t = min(n_tile, N - n0);
        dim4 wt_r = {1, n_t, 1, wt / 2};
        dim4 w_fp4_r = {1, n_t, 1, wt};
        dim4 wst_r = {1, n_t, 1, groupW_t};
        dim4 ot_r = {1, m_t, 1, n_t};
        auto w_t = make_tensor<uint8>(wt_b, wt_r);
        auto ws_t = make_tensor<TS>(wst_b, wst_r);
        auto out_local = make_tensor<T>(ot_b, ot_r);
        // single span: k1 == 0 and wt == K, so weight and scale start at K offset 0
        dim4 w_off = {0, n0, 0, 0};
        dim4 ws_g_off = {0, n0, 0, 0};
        dma::load(w_t, w_g.sub_view(wt_r, w_off));
        dma::load(ws_t, ws_g.sub_view(wst_r, ws_g_off));
        // the resident chunk-0 slice IS the whole-K operand - no copy (natural
        // TPU_ALIGN pitch, row offset 0 starts at NPU 0).
        dim4 sl_off = {0, 0, 0, 0};
        auto xq_local = xq_all.sub_view(xqa_r, sl_off)
                            .view(TPU_ALIGN)
                            .view<fp4>(xq_fp4_r);
        auto xs_local = xs_all.sub_view(xsa_r, sl_off).view(TPU_ALIGN);
        auto w_local = w_t.view<fp4>(w_fp4_r);
        // opt-2: no accumulation, so the mm2 emits the activation dtype straight
        // out - no fp32 accumulator round-trip and no drain cast (see item 19).
        // BIAS: route through an fp32 accumulator so the fp32 bias is added at
        // full precision, then drain to T (the item-19 shortcut is skipped).
        if constexpr (BM == 2) {
          auto acc_b = make_tensor<fp32>(ot_b, ot_r);
          tiu::fmm2_bq_f4(acc_b, xq_local, w_local, xs_local, ws_t,
                          out_scale, gshift, false, true);
          dim4 bs_r = {1, 1, 1, n_t};
          dim4 bs_off = {0, 0, 0, n0};
          // slice of the resident block-wide bias row (no DMA here)
          auto sub_bias =
              bias_all.sub_view(bs_r, bs_off).view(bs_r, bb_stride);
          tiu::fadd(acc_b, acc_b, sub_bias);
          tiu::cast(out_local, acc_b);
        } else {
          tiu::fmm2_bq_f4(out_local, xq_local, w_local, xs_local, ws_t,
                          out_scale, gshift, false, true);
          if constexpr (BM == 1) {
            dim4 bs_r = {1, 1, 1, n_t};
            dim4 bs_off = {0, 0, 0, n0};
            // slice of the resident block-wide bias row (no DMA here)
            auto sub_bias =
                bias_all.sub_view(bs_r, bs_off).view(bs_r, bb_stride);
            tiu::fadd(out_local, out_local, sub_bias);
          }
        }
        // this tile's column slice of the resident block - the same
        // parent-stride move idiom as the xq_all writes in the quant loop
        dim4 os_off = {0, 0, 0, n0};
        tiu::move(out_block.sub_view(ot_r, os_off).view(ot_r, ob_stride),
                  out_local);
      }
      // one contiguous full-row store: [rows, rows+m_t) x [0, N) of out_g
      dim4 out_off = {0, rows, 0, 0};
      dma::store(out_g.sub_view(ob_r, out_off), out_block);
    }
    if (n_chunks == 1 && Nc != N) {
        // Strided fallback (out_block does not fit - e.g. very large N).
        // opt-6 tried disable_pingpong(out_local) to free LMEM for n_tile=1024,
        // but that is UNSAFE on the board: enable_pipeline emits the store as a
        // deferred stage that runs CONCURRENT with the next tile's mm2 in the same
        // parallel region, so with a single out_local the next mm2 overwrites the
        // buffer the store is still reading -> the board stored tile i+1 into tile
        // i's output (golden mismatch: out[r,c] == ref[r,c+n_tile]). cmodel did
        // not catch it (functional, no async WAR). A barrier cannot fix it - the
        // pipeliner emits mm2 before store in the body and cannot reorder stages.
        // So out_local MUST ping-pong here; n_tile is capped by that (see the 768
        // rung in the host search). weight/ws ping-pong too, so load(i+1)||mm2(i)
        // and store(i) reads a different buffer than mm2(i+1) writes.
        // N-loop runs over THIS core's N-slice [Ns, Ns+n_cur): Ns=0/n_cur=N under
        // M-split (unchanged), the disjoint decode slice under N-split.
        for (int n0 = Ns; n0 < Ns + n_cur; n0 += n_tile) {
          enable_pipeline();
          const int n_t = min(n_tile, Ns + n_cur - n0);
          dim4 wt_r = {1, n_t, 1, wt / 2};
          dim4 w_fp4_r = {1, n_t, 1, wt};
          dim4 wst_r = {1, n_t, 1, groupW_t};
          dim4 ot_r = {1, m_t, 1, n_t};
          auto w_t = make_tensor<uint8>(wt_b, wt_r);
          auto ws_t = make_tensor<TS>(wst_b, wst_r);
          auto out_local = make_tensor<T>(ot_b, ot_r);
          dim4 w_off = {0, n0, 0, 0};
          dim4 ws_g_off = {0, n0, 0, 0};
          dma::load(w_t, w_g.sub_view(wt_r, w_off));
          dma::load(ws_t, ws_g.sub_view(wst_r, ws_g_off));
          dim4 sl_off = {0, 0, 0, 0};
          auto xq_local = xq_all.sub_view(xqa_r, sl_off)
                              .view(TPU_ALIGN)
                              .view<fp4>(xq_fp4_r);
          auto xs_local = xs_all.sub_view(xsa_r, sl_off).view(TPU_ALIGN);
          auto w_local = w_t.view<fp4>(w_fp4_r);
          if constexpr (BM == 2) {
            auto acc_b = make_tensor<fp32>(ot_b, ot_r);
            tiu::fmm2_bq_f4(acc_b, xq_local, w_local, xs_local, ws_t,
                            out_scale, gshift, false, true);
            dim4 bs_r = {1, 1, 1, n_t};
            dim4 bs_off = {0, 0, 0, n0};
            auto sub_bias = make_tensor<TB>(bias_b, bs_r);
            dma::load(sub_bias, bias_g.sub_view(bs_r, bs_off));
            tiu::fadd(acc_b, acc_b, sub_bias);
            tiu::cast(out_local, acc_b);
          } else {
            tiu::fmm2_bq_f4(out_local, xq_local, w_local, xs_local, ws_t,
                            out_scale, gshift, false, true);
            if constexpr (BM == 1) {
              dim4 bs_r = {1, 1, 1, n_t};
              dim4 bs_off = {0, 0, 0, n0};
              auto sub_bias = make_tensor<TB>(bias_b, bs_r);
              dma::load(sub_bias, bias_g.sub_view(bs_r, bs_off));
              tiu::fadd(out_local, out_local, sub_bias);
            }
          }
          dim4 out_off = {0, rows, 0, n0};
          dma::store(out_g.sub_view(ot_r, out_off), out_local);
        }
      }
    if (n_chunks != 1) {
      // Multi-span: nested K loop accumulating into a per-tile fp32 accumulator,
      // unpipelined (see above). requant is applied only on the last span; the
      // intermediate ones pass a literal 0 os so the emitter drops the operand.
      // N-loop over THIS core's N-slice [Ns, Ns+n_cur) (Ns=0/n_cur=N under
      // M-split, so unchanged; the disjoint decode slice under N-split).
      for (int n0 = Ns; n0 < Ns + n_cur; n0 += n_tile) {
        const int n_t = min(n_tile, Ns + n_cur - n0);
        dim4 wt_r = {1, n_t, 1, wt / 2};
        dim4 w_fp4_r = {1, n_t, 1, wt};
        dim4 wst_r = {1, n_t, 1, groupW_t};
        dim4 ot_r = {1, m_t, 1, n_t};
        auto w_t = make_tensor<uint8>(wt_b, wt_r);
        auto ws_t = make_tensor<TS>(wst_b, wst_r);
        auto acc_local = make_tensor<fp32>(ot_b, ot_r);
        auto out_local = make_tensor<T>(ot_b, ot_r);
        for (int k1 = 0; k1 < K; k1 += wt) {
          dim4 w_off = {0, n0, 0, k1 / 2};
          dim4 ws_g_off = {0, n0, 0, k1 / block};
          dma::load(w_t, w_g.sub_view(wt_r, w_off));
          dma::load(ws_t, ws_g.sub_view(wst_r, ws_g_off));
          dim4 sl_off = {0, (k1 / wt) * m_tile, 0, 0};
          auto xq_local = xq_all.sub_view(xqa_r, sl_off)
                              .view(TPU_ALIGN)
                              .view<fp4>(xq_fp4_r);
          auto xs_local = xs_all.sub_view(xsa_r, sl_off).view(TPU_ALIGN);
          auto w_local = w_t.view<fp4>(w_fp4_r);
          if (k1 + wt >= K) {
            tiu::fmm2_bq_f4(acc_local, xq_local, w_local, xs_local, ws_t,
                            out_scale, gshift, k1 > 0, true);
          } else {
            tiu::fmm2_bq_f4(acc_local, xq_local, w_local, xs_local, ws_t, 0.0f,
                            gshift, k1 > 0, true);
          }
        }
        if constexpr (BM == 2) {
          dim4 bs_r = {1, 1, 1, n_t};
          dim4 bs_off = {0, 0, 0, n0};
          auto sub_bias = make_tensor<TB>(bias_b, bs_r);
          dma::load(sub_bias, bias_g.sub_view(bs_r, bs_off));
          tiu::fadd(acc_local, acc_local, sub_bias);
        }
        tiu::cast(out_local, acc_local);
        if constexpr (BM == 1) {
          dim4 bs_r = {1, 1, 1, n_t};
          dim4 bs_off = {0, 0, 0, n0};
          auto sub_bias = make_tensor<TB>(bias_b, bs_r);
          dma::load(sub_bias, bias_g.sub_view(bs_r, bs_off));
          tiu::fadd(out_local, out_local, sub_bias);
        }
        dim4 out_off = {0, rows, 0, n0};
        dma::store(out_g.sub_view(ot_r, out_off), out_local);
      }
    }
#endif
  }
}

// Kernel entries. THREE bias modes per (activation dtype, scale dtype), selected
// by the host from the bias operand: BM=0 none; BM=1 bias in the activation dtype
// T (added to the T output tile - the single-span path keeps the item-19 direct-T
// mm2, no accumulator); BM=2 fp32 bias (the mm2 drains to an fp32 accumulator, the
// bias is added there at full precision, then cast to T). ABI: ptr_bias sits right
// after ptr_ws (grouped with the other addresses) and is unused (0) for BM=0.
#define DQFP4_KV(NAME, T, TS, BM, BT)                                          \
  __KERNEL__ void NAME(T *ptr_out, uint8 *ptr_xq, T *ptr_x, uint8 *ptr_w,      \
                       TS *ptr_ws, BT *ptr_bias, float global_x_scale,         \
                       float global_w_scale, const int M, const int K,         \
                       const int N, const int core_num, const int block,       \
                       const int ktile, const int m_tile_req,                  \
                       const int n_tile_req, const int wt_req,                 \
                       const int dump_xq) {                                    \
    dyn_bq_mm2_fp4_impl<T, TS, BT, BM>(                                        \
        ptr_out, ptr_xq, ptr_x, ptr_w, ptr_ws, ptr_bias, global_x_scale,       \
        global_w_scale, M, K, N, core_num, block, ktile, m_tile_req,           \
        n_tile_req, wt_req, dump_xq);                                          \
  }
// {bf16,fp16} x {e4m3,e8m0} x {none, T-bias, fp32-bias} = 12 entries.
DQFP4_KV(dyn_bq_mm2_fp4_bf16, bf16, fp8e4m3, 0, float)
DQFP4_KV(dyn_bq_mm2_fp4_bf16_bias, bf16, fp8e4m3, 1, bf16)
DQFP4_KV(dyn_bq_mm2_fp4_bf16_biasf32, bf16, fp8e4m3, 2, float)
DQFP4_KV(dyn_bq_mm2_fp4_fp16, fp16, fp8e4m3, 0, float)
DQFP4_KV(dyn_bq_mm2_fp4_fp16_bias, fp16, fp8e4m3, 1, fp16)
DQFP4_KV(dyn_bq_mm2_fp4_fp16_biasf32, fp16, fp8e4m3, 2, float)
DQFP4_KV(dyn_bq_mm2_fp4_bf16_e8m0, bf16, uint8, 0, float)
DQFP4_KV(dyn_bq_mm2_fp4_bf16_e8m0_bias, bf16, uint8, 1, bf16)
DQFP4_KV(dyn_bq_mm2_fp4_bf16_e8m0_biasf32, bf16, uint8, 2, float)
DQFP4_KV(dyn_bq_mm2_fp4_fp16_e8m0, fp16, uint8, 0, float)
DQFP4_KV(dyn_bq_mm2_fp4_fp16_e8m0_bias, fp16, uint8, 1, fp16)
DQFP4_KV(dyn_bq_mm2_fp4_fp16_e8m0_biasf32, fp16, uint8, 2, float)
#undef DQFP4_KV

// PplBackend port: the core count is an explicit kernel argument now,
// so the test states it instead of relying on get_block_num().
#define DQFP4_CORES 4
// 0 = let the in-kernel ladders pick the tiles, which keeps the long-standing
// regression definition. A production host passes the values its own search
// chose (see pick_tiling in src/dyn_bq_mm2_fp4.cpp).
#define DQFP4_MTILE 0
#define DQFP4_NTILE 0
#define DQFP4_WT 0

// One case per (dtype, shape, block, K tile). The active case is the W4A4 shape
// this op exists for - Qwen3-4B q_proj at seq_len 1024 - which only fits LMEM
// thanks to the in-core M/N tiling; the v2 feature matrix (every block size,
// both scale dtypes, both activation dtypes, 1/2/3/4 K tiles, 1..4 cores) is
// kept commented out below and in dyn_quant_fp4_matmul.py's CASES. Sizes must
// stay inside the 256KB/core LMEM budget: the fp32 working set per K tile is
// roughly 3 * m_tile * KTILE * 4 bytes (x_f32 / abs_f32 / q_f32), and
// KTILE = 0 means the whole K in one tile.
#define DQFP4_CASE(TAG, T, KERNEL, M, K, N, BLOCK, KTILE, GXS)                 \
  dim4 x_shape_##TAG = {1, M, 1, K};                                           \
  dim4 xb_shape_##TAG = {1, M, 1, K / 2};                                      \
  dim4 w_shape_##TAG = {1, N, 1, K / 2};                                       \
  dim4 ws_shape_##TAG = {1, N, 1, K / BLOCK};                                  \
  dim4 out_shape_##TAG = {1, M, 1, N};                                         \
  auto ptr_x_##TAG = rand<T>(&x_shape_##TAG, -1.0f, 1.0f);                     \
  auto ptr_w_##TAG = rand<uint8>(&w_shape_##TAG, 0, 255);                      \
  auto ptr_ws_##TAG = rand<fp8e4m3>(&ws_shape_##TAG, 0.5f, 2.0f);              \
  auto ptr_out_##TAG = malloc<T>(&out_shape_##TAG);                            \
  auto ptr_xq_##TAG = malloc<uint8>(&xb_shape_##TAG);                          \
  float gxs_##TAG = GXS;                                                       \
  // The __TEST__ weight vectors are single level (the scale byte is the whole \
  // dequant factor), so the weight global scale stays at its neutral value.   \
  float gws_##TAG = 1.0f;                                                      \
  int dump_##TAG = 1;                                                          \
  KERNEL(ptr_out_##TAG, ptr_xq_##TAG, ptr_x_##TAG, ptr_w_##TAG,                \
         ptr_ws_##TAG, (float *)0, gxs_##TAG, gws_##TAG, M, K, N, DQFP4_CORES, \
         BLOCK, KTILE, DQFP4_MTILE, DQFP4_NTILE, DQFP4_WT, dump_##TAG);        \

// Same, with e8m0 weight scales: the bytes are 125..129, i.e. 2^-2..2^2, which
// mirrors the 0.5..2.0 magnitude range of the fp8e4m3 cases.
#define DQFP4_CASE_E8M0(TAG, T, KERNEL, M, K, N, BLOCK, KTILE, GXS)            \
  dim4 x_shape_##TAG = {1, M, 1, K};                                           \
  dim4 xb_shape_##TAG = {1, M, 1, K / 2};                                      \
  dim4 w_shape_##TAG = {1, N, 1, K / 2};                                       \
  dim4 ws_shape_##TAG = {1, N, 1, K / BLOCK};                                  \
  dim4 out_shape_##TAG = {1, M, 1, N};                                         \
  auto ptr_x_##TAG = rand<T>(&x_shape_##TAG, -1.0f, 1.0f);                     \
  auto ptr_w_##TAG = rand<uint8>(&w_shape_##TAG, 0, 255);                      \
  auto ptr_ws_##TAG = rand<uint8>(&ws_shape_##TAG, 125, 129);                  \
  auto ptr_out_##TAG = malloc<T>(&out_shape_##TAG);                            \
  auto ptr_xq_##TAG = malloc<uint8>(&xb_shape_##TAG);                          \
  float gxs_##TAG = GXS;                                                       \
  // The __TEST__ weight vectors are single level (the scale byte is the whole \
  // dequant factor), so the weight global scale stays at its neutral value.   \
  float gws_##TAG = 1.0f;                                                      \
  int dump_##TAG = 1;                                                          \
  KERNEL(ptr_out_##TAG, ptr_xq_##TAG, ptr_x_##TAG, ptr_w_##TAG,                \
         ptr_ws_##TAG, (float *)0, gxs_##TAG, gws_##TAG, M, K, N, DQFP4_CORES, \
         BLOCK, KTILE, DQFP4_MTILE, DQFP4_NTILE, DQFP4_WT, dump_##TAG);        \

__TEST__ void dyn_bq_mm2_fp4_test() {
  // Qwen3-4B q_proj at seq_len 1024: M = 1024 tokens, K = hidden 2560,
  // N = 32 heads x head_dim 128 = 4096, fp8e4m3 block scales with
  // block (groupsize) 16. Per core (4 cores): m_slice 256. Derived tiles -
  // classic/TDI: m64 / n128 / kt128 / wt1280 (v4, board 6.90 ms); rv: m64 /
  // n96 / kt128 / wt=K with the 2^17 span caps (item30, board 2.749 ms).
  //
  // Quantization-chunk probe: the production host API passes ktile = 0
  // ('dqfp4_launch_tiled' walks K's divisors descending and takes the first that
  // check_mem accepts), so with the item-40 per-lane budget it lands on kt = K -
  // one chunk per m-pass, 4 x 17 commands instead of 80 x 17 per core. The
  // board packages for that variant are built from the snapshot
  // ppl/fm_trial/_item40kta_dqfp4.pl (this file with the KTILE constant below set
  // to 0); '--extra_plflags' cannot be used for it because ppl_compile.py parses
  // that flag (python/tool/ppl_compile.py:912) and never passes it on. The
  // default here keeps the long-standing ktile=128 regression definition.
  DQFP4_CASE(qwen3_4b_q, bf16, dyn_bq_mm2_fp4_bf16, 1024, 2560, 4096, 16,
             0, 1.0f)

  // e8m0 twin of the shape above (power-of-two block scales, bytes 125..129 =
  // 2^-2..2^2): covers the exponent-scan scale path end to end. Unlike the
  // e4m3 case, the only fp4 midpoints are the ones the conversion itself
  // produces (no on-device divide in the quantize multiply), so the golden
  // comparison has no tie ambiguity at all.
  DQFP4_CASE_E8M0(qwen3_4b_q_e8m0, bf16, dyn_bq_mm2_fp4_bf16_e8m0, 1024,
                   2560, 4096, 16, 0, 1.0f)

  // ---- v2 feature matrix (25 cases), commented out; re-enable together with
  // ---- the matching CASES entries in dyn_quant_fp4_matmul.py ----
  // baselines (block 32, single K tile), one per activation dtype
  // DQFP4_CASE(bf16, bf16, dyn_bq_mm2_fp4_bf16, 16, 128, 32, 32, 0, 1.0f)
  // DQFP4_CASE(fp16, fp16, dyn_bq_mm2_fp4_fp16, 16, 128, 32, 32, 0, 0.25f)
  // every block size the instruction supports
  // DQFP4_CASE(b16, bf16, dyn_bq_mm2_fp4_bf16, 16, 128, 32, 16, 0, 1.0f)
  // DQFP4_CASE(b64, bf16, dyn_bq_mm2_fp4_bf16, 16, 256, 32, 64, 0, 0.5f)
  // DQFP4_CASE(b128, fp16, dyn_bq_mm2_fp4_fp16, 16, 512, 32, 128, 0, 1.0f)
  // taller M / wider N
  // DQFP4_CASE(m32, bf16, dyn_bq_mm2_fp4_bf16, 32, 256, 64, 32, 0, 1.0f)
  // DQFP4_CASE(n128, bf16, dyn_bq_mm2_fp4_bf16, 32, 128, 128, 64, 0, 2.0f)
  // K tiling: 4 tiles, 2 tiles (2 scale groups per tile), 3 tiles, and a tiled
  // case with M > LANE_NUM
  // DQFP4_CASE(kt64, bf16, dyn_bq_mm2_fp4_bf16, 16, 256, 32, 32, 64, 1.0f)
  // DQFP4_CASE(kt2g, fp16, dyn_bq_mm2_fp4_fp16, 16, 512, 32, 128, 256,
  //            0.25f)
  // DQFP4_CASE(kt3, bf16, dyn_bq_mm2_fp4_bf16, 16, 384, 32, 32, 128, 2.0f)
  // DQFP4_CASE(ktm32, bf16, dyn_bq_mm2_fp4_bf16, 32, 256, 64, 64, 128,
  //            0.5f)
  // multi-core: M is split in whole lane groups, so M=64/128 use 4 cores and
  // M=48 uses 3 (the M=32 cases above use 2, the M=16 ones a single core)
  // DQFP4_CASE(mc64, bf16, dyn_bq_mm2_fp4_bf16, 64, 128, 32, 32, 0, 1.0f)
  // DQFP4_CASE(mc128, bf16, dyn_bq_mm2_fp4_bf16, 128, 256, 64, 32, 64,
  //            0.5f)
  // DQFP4_CASE(m48, bf16, dyn_bq_mm2_fp4_bf16, 48, 128, 32, 64, 0, 1.0f)
  // e8m0 (uint8) block scales: the same feature matrix - both activation
  // dtypes, all four block sizes, M > LANE_NUM, K tiling and the 4-core split
  // DQFP4_CASE_E8M0(e8bf16, bf16, dyn_bq_mm2_fp4_bf16_e8m0, 16, 128, 32,
  //                 32, 0, 1.0f)
  // DQFP4_CASE_E8M0(e8fp16, fp16, dyn_bq_mm2_fp4_fp16_e8m0, 16, 128, 32,
  //                 32, 0, 0.25f)
  // DQFP4_CASE_E8M0(e8b16, bf16, dyn_bq_mm2_fp4_bf16_e8m0, 16, 128, 32,
  //                 16, 0, 1.0f)
  // DQFP4_CASE_E8M0(e8b64, bf16, dyn_bq_mm2_fp4_bf16_e8m0, 16, 256, 32,
  //                 64, 0, 0.5f)
  // DQFP4_CASE_E8M0(e8b128, fp16, dyn_bq_mm2_fp4_fp16_e8m0, 16, 512, 32,
  //                 128, 0, 1.0f)
  // DQFP4_CASE_E8M0(e8m32, bf16, dyn_bq_mm2_fp4_bf16_e8m0, 32, 256, 64,
  //                 32, 0, 1.0f)
  // DQFP4_CASE_E8M0(e8g2, bf16, dyn_bq_mm2_fp4_bf16_e8m0, 32, 128, 128,
  //                 64, 0, 2.0f)
  // DQFP4_CASE_E8M0(e8kt64, bf16, dyn_bq_mm2_fp4_bf16_e8m0, 16, 256, 32,
  //                 32, 64, 1.0f)
  // DQFP4_CASE_E8M0(e8kt3, fp16, dyn_bq_mm2_fp4_fp16_e8m0, 16, 384, 32,
  //                 32, 128, 0.5f)
  // DQFP4_CASE_E8M0(e8mc64, bf16, dyn_bq_mm2_fp4_bf16_e8m0, 64, 128, 32,
  //                 32, 0, 1.0f)
  // DQFP4_CASE_E8M0(e8mc128, bf16, dyn_bq_mm2_fp4_bf16_e8m0, 128, 256, 64,
  //                 32, 64, 0.5f)
}

#else
// Stubs so the five non-bm1684x2 chip targets still link: fmm2_bq_f4
// (BQ_MM2_NT_FP4) exists only on bm1684x2, and nothing ever routes here
// because tpu::DynBqMm2Fp4Op has no codegen for the other archs.
#define DQFP4_STUB(NAME, T, TS)                                                \
  __KERNEL__ void NAME(T *ptr_out, uint8 *ptr_xq, T *ptr_x, uint8 *ptr_w,      \
                       TS *ptr_ws, float *ptr_bias, float global_x_scale,      \
                       float global_w_scale, const int M, const int K,         \
                       const int N, const int core_num, const int block,       \
                       const int ktile, const int m_tile_req,                  \
                       const int n_tile_req, const int wt_req,                 \
                       const int dump_xq) {                                    \
    return;                                                                    \
  }
DQFP4_STUB(dyn_bq_mm2_fp4_bf16, bf16, fp8e4m3)
DQFP4_STUB(dyn_bq_mm2_fp4_bf16_bias, bf16, fp8e4m3)
DQFP4_STUB(dyn_bq_mm2_fp4_bf16_biasf32, bf16, fp8e4m3)
DQFP4_STUB(dyn_bq_mm2_fp4_fp16, fp16, fp8e4m3)
DQFP4_STUB(dyn_bq_mm2_fp4_fp16_bias, fp16, fp8e4m3)
DQFP4_STUB(dyn_bq_mm2_fp4_fp16_biasf32, fp16, fp8e4m3)
DQFP4_STUB(dyn_bq_mm2_fp4_bf16_e8m0, bf16, uint8)
DQFP4_STUB(dyn_bq_mm2_fp4_bf16_e8m0_bias, bf16, uint8)
DQFP4_STUB(dyn_bq_mm2_fp4_bf16_e8m0_biasf32, bf16, uint8)
DQFP4_STUB(dyn_bq_mm2_fp4_fp16_e8m0, fp16, uint8)
DQFP4_STUB(dyn_bq_mm2_fp4_fp16_e8m0_bias, fp16, uint8)
DQFP4_STUB(dyn_bq_mm2_fp4_fp16_e8m0_biasf32, fp16, uint8)
#undef DQFP4_STUB
#endif

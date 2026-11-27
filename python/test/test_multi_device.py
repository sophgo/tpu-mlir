#!/usr/bin/env python3
# Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================
"""Run an existing multi-device (TP) LLM bmodel on N cmodel ranks and check
its outputs against a CPU golden produced from the single-device top mlir.

Scope: only ``block_*`` (prefill) and ``block_cache_*`` (decode) bmodels.
 is compiled here -- the multi-device bmodel must already exist.

Typical usage::

    # from the directory that holds block_0/ and block_cache_0/
    test_multi_device.py --model_dir /path/to/qwen3-..._cv84x6_4core_static

    # only the prefill block, only dump outputs (no comparison)
    test_multi_device.py --model_dir ... --case block_0 --skip_compare

How it works
------------
1. For ``block_{i}.bmodel`` and ``block_cache_{i}.bmodel`` under ``--model_dir``,
   read the input tensor layout out of the bmodel itself (name/shape/dtype), so
   inputs are always written in the exact order and dtype the net expects.
2. ``model_deploy.py --codegen_only`` is NOT needed: the bmodel is run directly
   by ``bmrt_test`` under ``mpirun -np <num_device>`` with
   ``BMRT_CASCADE_FILTER_DEV_ID=$OMPI_COMM_WORLD_RANK`` so each rank loads only
   its own cascade nets (dev0 loads dev0 slices, dev1 loads dev1 slices).
3. Each rank writes ``output.dat.dev<rank>`` next to the bmodel.
4. Unless ``--skip_compare`` is given, the corresponding single-device top mlir
   is executed by the CPU interpreter (``mlir_inference``) to get a golden, and
-device outputs are compared against it (cos / euclid).

Requires:
  * bmrt_test built from libsophon/tpu-runtime (--bmrt_test)
  * cmodel firmware libcmodel_firmware.so from TPU1686 (--firmware)
  * single-device top mlirs for the golden (--single_mlir_dir), matching weights
"""

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import debugger.disassembler as dis  # noqa: E402
from tools.model_runner import mlir_inference  # noqa: E402

DTYPE_TO_NP = {
    "DType.f32": np.float32,
    "DType.f16": np.float16,
    "DType.bf16": np.float16,
    "DType.si32": np.int32,
    "DType.si64": np.int64,
    "DType.ui8": np.uint8,
    "DType.si8": np.int8,
    "DType.ui16": np.uint16,
    "DType.si16": np.int16,
}


@dataclass
class TensorLayout:
    name: str
    shape: tuple
    dtype: str
    devid: int

    @property
    def count(self) -> int:
        return int(np.prod(self.shape))

    @property
    def bytes(self) -> int:
        return self.count * np.dtype(DTYPE_TO_NP[self.dtype]).itemsize


def read_bmodel_layout(bmodel_path: str):
    """Return (num_device, [TensorLayout...], [(out_name, shape, dtype)])."""
    model = dis.BModel(bmodel_path)
    inputs = []
    outputs = []
    for net in model.net:
        cascade = net.cascade
        devid = cascade.DeviceId() if cascade else 0
        param = net.parameter[0]
        for t in param.input_tensor:
            inputs.append(TensorLayout(t.name, tuple(t.shape[0]), str(t.dtype), devid))
        for t in param.output_tensor:
            outputs.append((t.name, tuple(t.shape[0]), str(t.dtype), devid))
    num_device = 1 + max(t.devid for t in inputs)
    return num_device, inputs, outputs


def gen_inputs(inputs, seed=0):
    """Build the cpu-side input dict for the golden interpreter.

    Data is generated in the exact shapes the bmodel declares; ``position_ids``
    is 0..L-1, ``attention_mask`` is causal, everything else is normal noise.
    """
    rng = np.random.default_rng(seed)
    cpu_inputs = {}
    for t in unique_inputs(inputs):
        if t.name == "position_ids":
            data = np.arange(t.shape[-1], dtype=np.int32).reshape(t.shape)
        elif t.name == "attention_mask":
            data = gen_attention_mask(t.shape)
        else:
            data = rng.standard_normal(t.shape, dtype=np.float32)
        cpu_inputs[t.name] = np.ascontiguousarray(data)
    return cpu_inputs


def unique_inputs(inputs):
    """Drop the per-device duplicates of the same input tensor.

    A TP bmodel declares each logical input once per rank (identical name/shape).
    Under ``BMRT_CASCADE_FILTER_DEV_ID`` each rank reads only its own inputs, so
    the ``--input`` blob must contain one copy of each logical input.
    """
    seen = {}
    for t in inputs:
        seen.setdefault((t.name, t.shape, t.dtype), t)
    return list(seen.values())


def pack_inputs(inputs, cpu_inputs) -> bytes:
    """Serialize the cpu inputs into bmodel order and declared dtypes."""
    chunks = []
    for t in unique_inputs(inputs):
        np_dtype = DTYPE_TO_NP[t.dtype]
        chunks.append(np.ascontiguousarray(cpu_inputs[t.name]).astype(np_dtype).tobytes())
    blob = b"".join(chunks)
    expected = sum(t.bytes for t in unique_inputs(inputs))
    if len(blob) != expected:
        raise RuntimeError(f"input blob {len(blob)} bytes != expected {expected}")
    return blob


def gen_attention_mask(shape):
    """Causal mask for prefill ([1,1,L,L]); all-zero for decode ([1,1,1,L+1])."""
    mask = np.full(shape, -1000.0, dtype=np.float32)
    if len(shape) == 4 and shape[-2] == shape[-1]:
        for i in range(shape[-2]):
            mask[..., i, :i + 1] = 0.0
    else:
        mask = np.zeros(shape, dtype=np.float32)
    return mask


def golden_inputs(cpu_inputs, num_device):
    """Inputs for the single-device golden interpreter.

    ``history_k``/``history_v`` are head-split per rank in a TP bmodel; the
    single-device net expects them at full head count, so tile them back.
    """
    full = {}
    for name, data in cpu_inputs.items():
        if name in ("history_k", "history_v") and num_device > 1:
            full[name] = np.concatenate([data] * num_device, axis=-2)
        else:
            full[name] = data
    return full


def merge_tp_weights(model_dir, out_npz):
    """Reassemble full (non-TP) weights from a TP ``block_0_top_weights.npz``.

    Column-split linears (q/k/v/gate/up) concatenate on axis 0; row-split
    (o/down) concatenate on axis 1. Everything else is copied verbatim.
    Returns True when an npz was produced.
    """
    src_path = os.path.join(model_dir, "block_0_top_weights.npz")
    if not os.path.isfile(src_path):
        return False
    src = np.load(src_path)
    out = {k: src[k] for k in src.files if not k.endswith((".dev0", ".dev1"))}
    bases = sorted({k.rsplit(".", 2)[0] for k in src.files if k.endswith(".dev0")})
    for base in bases:
        for suffix in ("qweight", "scales", "qzeros"):
            k0 = f"{base}.{suffix}.dev0"
            k1 = f"{base}.{suffix}.dev1"
            if k0 not in src.files or k1 not in src.files:
                continue
            axis = 1 if any(s in base for s in ("o_proj", "down_proj")) else 0
            out[f"{base}.{suffix}"] = np.concatenate([src[k0], src[k1]], axis=axis)
    np.savez(out_npz, **out)
    return True


def find_mpirun():
    """Locate mpirun: PATH first, then the TPU1686 install tree (built by
    ``rebuild_firmware_cmodel``), which is where cmodel runs usually get it."""
    found = shutil.which("mpirun")
    if found:
        return found
    for cand in ("/workspace/TPU1686/install/bin/mpirun", ):
        if os.path.isfile(cand):
            return cand
    raise RuntimeError("mpirun not found; add TPU1686/install/bin to PATH "
                       "or pass --mpirun")


def run_mpirun(bmodel, num_device, input_bin, out_dir, bmrt_test, firmware, mpirun, timeout=900):
    """Run one bmodel on `num_device` ranks; return list of output files."""
    # Kill leftovers and drop stale cmodel sockets before starting, otherwise
    # a previous aborted run can wedge the CDMA handshake of this one.
    for name in ("bmrt_test", "prterun"):
        subprocess.run(["pkill", "-9", "-x", name],
                       stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    for f in os.listdir(out_dir):
        if f.startswith("output.dat") or (f.startswith(".dev.") and f.endswith(".sock")):
            os.remove(os.path.join(out_dir, f))
    env = os.environ.copy()
    env["TPUKERNEL_FIRMWARE_PATH"] = firmware
    env["BMRUNTIME_USING_FIRMWARE"] = firmware
    # bmrt_test links libbmrt/libbmlib from the build tree; make sure they win
    # over any installed copy.
    runtime_lib_dir = os.path.dirname(os.path.abspath(bmrt_test))
    thirdparty_lib = os.path.join(os.path.dirname(runtime_lib_dir), "build_thirdparty", "lib")
    lib_dirs = [d for d in (runtime_lib_dir, thirdparty_lib) if os.path.isdir(d)]
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [env.get("LD_LIBRARY_PATH", "")])
    cmd = [
        mpirun,
        "-np",
        str(num_device),
        "--allow-run-as-root",
        "-x",
        "LD_LIBRARY_PATH",
        "-x",
        "TPUKERNEL_FIRMWARE_PATH",
        "-x",
        "BMRUNTIME_USING_FIRMWARE",
        "bash",
        "-c",
        f"export BMRT_CASCADE_FILTER_DEV_ID=$OMPI_COMM_WORLD_RANK\n"
        f"exec {bmrt_test} --bmodel {os.path.abspath(bmodel)} "
        f"--devid $OMPI_COMM_WORLD_RANK --input {input_bin} --export_output",
    ]
    print(" ".join(cmd))
    try:
        proc = subprocess.run(cmd,
                              env=env,
                              cwd=out_dir,
                              timeout=timeout,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,
                              text=True)
        out_text = proc.stdout
    except subprocess.TimeoutExpired as e:
        out_text = (e.stdout or "")
        if isinstance(out_text, bytes):
            out_text = out_text.decode(errors="ignore")
        out_text += f"\n[TIMEOUT after {timeout}s] cmodel multi-process hang; " \
                    "see the note in docs/cv84x6_multi_chip_verify.md section 8.1"
    log_path = os.path.join(out_dir, "bmrt_test.log")
    with open(log_path, "w") as f:
        f.write(out_text)
    print(out_text[-2000:] if len(out_text) > 2000 else out_text)
    print(f"(full log: {log_path})")
    outputs = [os.path.join(out_dir, f"output.dat.dev{r}") for r in range(num_device)]
    missing = [p for p in outputs if not os.path.exists(p) or os.path.getsize(p) == 0]
    if missing:
        raise RuntimeError(f"missing/empty output files: {missing}")
    return outputs


def compare(outputs, golden, tolerance):
    """Compare each rank's output blob to the single-device golden."""
    ref = np.load(golden)
    names = [k for k in ("output_states", "k_cache", "v_cache") if k in ref.files]
    for dev, path in enumerate(outputs):
        raw = np.fromfile(path, dtype=np.float16).astype(np.float32)
        offset = 0
        for name in names:
            # golden holds full tensors; TP caches are head-split per device.
            ref_arr = ref[name].astype(np.float32)
            if name == "output_states":
                expected_shape = ref_arr.shape
                ref_slice = ref_arr
            else:
                heads = ref_arr.shape[-2]
                expected_shape = list(ref_arr.shape)
                expected_shape[-2] = heads // len(outputs)
                ref_slice = ref_arr[..., dev * heads // len(outputs):(dev + 1) * heads //
                                    len(outputs), :]
            count = int(np.prod(expected_shape))
            got = raw[offset:offset + count].reshape(expected_shape)
            offset += count
            a = got.reshape(-1)
            b = np.ascontiguousarray(ref_slice).reshape(-1).astype(np.float32)
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            euclid = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-9))
            ok = cos >= tolerance[0] and euclid <= tolerance[1]
            print(f"  dev{dev} {name:14s} cos={cos:.6f} euclid={euclid:.6f} "
                  f"{'PASS' if ok else 'FAIL'}")
            if not ok:
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_dir",
                        required=True,
                        help="dir holding block_0/ and block_cache_0/")
    parser.add_argument("--case",
                        default="all",
                        choices=["all", "block_0", "block_cache_0"],
                        help="which bmodel to run")
    parser.add_argument("--single_mlir_dir",
                        default="",
                        help="dir with the single-device top mlir for golden "
                        "(.../block_0/block_0.mlir); empty means infer from model_dir")
    parser.add_argument("--bmrt_test", default="/workspace/libsophon/tpu-runtime/build/bmrt_test")
    parser.add_argument(
        "--firmware",
        default="/workspace/TPU1686/build_runtime/firmware_core/libcmodel_firmware.so")
    parser.add_argument("--tolerance", default="0.99,0.9", help="cos,euclid thresholds")
    parser.add_argument("--skip_compare",
                        action="store_true",
                        help="only run and dump outputs, no golden comparison")
    parser.add_argument("--mpirun", default="", help="mpirun path (auto-detected by default)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.model_dir = os.path.abspath(args.model_dir)

    mpirun = args.mpirun or find_mpirun()
    cases = ["block_0", "block_cache_0"] if args.case == "all" else [args.case]
    tol = tuple(float(x) for x in args.tolerance.split(","))
    all_ok = True
    for case in cases:
        bmodel = os.path.join(args.model_dir, case, f"{case}.bmodel")
        if not os.path.isfile(bmodel):
            print(f"[{case}] skip: {bmodel} not found")
            continue
        out_dir = os.path.join(args.model_dir, case)
        num_device, layouts, _ = read_bmodel_layout(bmodel)
        print(f"===== {case}: {num_device} devices =====")
        cpu_inputs = gen_inputs(layouts, seed=args.seed)
        blob = pack_inputs(layouts, cpu_inputs)
        input_bin = os.path.join(out_dir, f"{case}_input.bin")
        with open(input_bin, "wb") as f:
            f.write(blob)
        outputs = run_mpirun(bmodel, num_device, input_bin, out_dir, args.bmrt_test, args.firmware,
                             mpirun)
        if args.skip_compare:
            continue
        mlir_dir = args.single_mlir_dir or args.model_dir
        single = os.path.join(mlir_dir, case, f"{case}.mlir")
        if not os.path.isfile(single):
            print(f"  no single-device mlir at {single}; set --single_mlir_dir or --skip_compare")
            all_ok = False
            continue
        golden_path = os.path.join(out_dir, f"{case}_golden.npz")
        if not os.path.exists(golden_path):
            # The single-device top mlir expects a full-weight npz next to it.
            merge_tp_weights(args.model_dir, os.path.join(mlir_dir, "block_0_top_weights.npz"))
            # mlir_inference resolves weight_file relative to CWD, so run it
            # from the single-device mlir's own directory.
            prev_cwd = os.getcwd()
            try:
                os.chdir(os.path.dirname(single))
                golden = mlir_inference(golden_inputs(cpu_inputs, num_device), single)
            finally:
                os.chdir(prev_cwd)
            np.savez(golden_path, **golden)
        ok = compare(outputs, golden_path, tol)
        all_ok = all_ok and ok
    print("ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

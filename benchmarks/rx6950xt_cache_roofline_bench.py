"""Real AMD Radeon RX 6950 XT (gfx1030) 128 MB Infinity Cache Cliff, Roofline & LDS Bank-Conflict Sweep.

Runs three custom OpenCL C hardware characterization microbenchmarks on Navi 21:
  1. Vectorized float4 STREAM Copy sweep across working sets 2 MB -> 512 MB
     (empirically mapping the L2 -> 128 MB Infinity Cache -> GDDR6 bandwidth cliff).
  2. Sustained FP32 & native FP64 FMA compute roofline kernels (8 independent accumulators).
  3. __local (LDS) stride-1 (conflict-free) vs stride-32 (32-way bank conflict) penalty audit.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from rx6950xt_kernels_bench import select_best_opencl_gpu

_CACHE_ROOFLINE_CL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void stream_copy_f4(
    __global const float4 *restrict src,
    __global float4 *restrict dst,
    const int n_vec,
    const int repeats
) {
    int gid = get_global_id(0);
    int gsize = get_global_size(0);
    for (int r = 0; r < repeats; ++r) {
        for (int i = gid; i < n_vec; i += gsize) {
            dst[i] = src[i];
        }
    }
}

__kernel void fma_peak_fp32(__global float4 *restrict out, const int iters) {
    int gid = get_global_id(0);
    float4 a0 = (float4)(1.0001f, 1.0002f, 1.0003f, 1.0004f) + (float4)(gid * 1e-7f);
    float4 a1 = a0 + 0.1f;
    float4 a2 = a0 + 0.2f;
    float4 a3 = a0 + 0.3f;
    float4 a4 = a0 + 0.4f;
    float4 a5 = a0 + 0.5f;
    float4 a6 = a0 + 0.6f;
    float4 a7 = a0 + 0.7f;
    const float4 mul = (float4)(0.999991f, 0.999992f, 0.999993f, 0.999994f);
    const float4 add = (float4)(1e-5f, 2e-5f, 3e-5f, 4e-5f);
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            a0 = fma(a0, mul, add);
            a1 = fma(a1, mul, add);
            a2 = fma(a2, mul, add);
            a3 = fma(a3, mul, add);
            a4 = fma(a4, mul, add);
            a5 = fma(a5, mul, add);
            a6 = fma(a6, mul, add);
            a7 = fma(a7, mul, add);
        }
    }
    out[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

__kernel void fma_peak_fp64(__global double2 *restrict out, const int iters) {
    int gid = get_global_id(0);
    double2 a0 = (double2)(1.0001, 1.0002) + (double2)(gid * 1e-9);
    double2 a1 = a0 + 0.1;
    double2 a2 = a0 + 0.2;
    double2 a3 = a0 + 0.3;
    double2 a4 = a0 + 0.4;
    double2 a5 = a0 + 0.5;
    double2 a6 = a0 + 0.6;
    double2 a7 = a0 + 0.7;
    const double2 mul = (double2)(0.99999991, 0.99999992);
    const double2 add = (double2)(1e-8, 2e-8);
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            a0 = fma(a0, mul, add);
            a1 = fma(a1, mul, add);
            a2 = fma(a2, mul, add);
            a3 = fma(a3, mul, add);
            a4 = fma(a4, mul, add);
            a5 = fma(a5, mul, add);
            a6 = fma(a6, mul, add);
            a7 = fma(a7, mul, add);
        }
    }
    out[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

__kernel void lds_bank_conflict(
    __global float *restrict out,
    const int stride,
    const int iters
) {
    __local float smem[8192];
    int lid = get_local_id(0);
    int idx = (lid * stride) & 8191;
    smem[idx] = (float)(lid + 1) * 0.25f;
    barrier(CLK_LOCAL_MEM_FENCE);
    float acc = 0.0f;
    for (int i = 0; i < iters; ++i) {
        int p0 = (idx + ((i & 31) * stride)) & 8191;
        int p1 = (p0 + stride) & 8191;
        float v = smem[p0] + 1.0f;
        smem[p1] = v;
        acc += v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        out[get_group_id(0)] = acc + smem[0];
    }
}
"""


def run_infinity_cache_sweep(
    working_set_mb_list: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 96, 128, 160, 192, 256, 384, 512),
) -> list[dict[str, Any]]:
    cl, _dev, ctx, queue = select_best_opencl_gpu()
    mf = cl.mem_flags
    prg = cl.Program(ctx, _CACHE_ROOFLINE_CL).build(options=[])
    k_copy = cl.Kernel(prg, "stream_copy_f4")

    results: list[dict[str, Any]] = []
    # Cap grid size to saturate all 80 CUs without excessive launch overhead.
    grid = 256 * 1024
    lsize = 256
    # Use incompressible pseudo-random bytes so hardware cache compression cannot inflate GB/s.
    rng = np.random.default_rng(20261227)
    max_arr_floats = ((max(working_set_mb_list) * 1024 * 1024) // 2) // 4
    base_rand = rng.random(max_arr_floats, dtype=np.float32)

    for ws_mb in working_set_mb_list:
        arr_bytes = (ws_mb * 1024 * 1024) // 2  # src + dst = ws_mb
        n_vec = arr_bytes // 16  # float4 = 16 bytes
        # Target ~8 GB of total traffic per sample for clean timing.
        repeats = max(4, min(256, round(8192 / max(ws_mb, 1))))

        host = base_rand[: n_vec * 4]
        buf_src = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=host)
        buf_dst = cl.Buffer(ctx, mf.WRITE_ONLY, size=arr_bytes)

        # Warmup
        k_copy(queue, (min(grid, n_vec),), (lsize,), buf_src, buf_dst, np.int32(n_vec), np.int32(2))
        queue.finish()

        times: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            k_copy(queue, (min(grid, n_vec),), (lsize,), buf_src, buf_dst, np.int32(n_vec), np.int32(repeats))
            queue.finish()
            times.append(time.perf_counter() - t0)

        best_s = min(times)
        total_bytes = float(ws_mb) * (1024.0 * 1024.0) * repeats
        gb_s = (total_bytes / 1e9) / best_s
        results.append(
            {
                "working_set_mb": ws_mb,
                "repeats": repeats,
                "best_sec": round(best_s, 5),
                "bandwidth_gb_s": round(gb_s, 2),
            }
        )
        buf_src.release()
        buf_dst.release()

    return results


def run_fma_roofline() -> dict[str, Any]:
    cl, _dev, ctx, queue = select_best_opencl_gpu()
    mf = cl.mem_flags
    prg = cl.Program(ctx, _CACHE_ROOFLINE_CL).build(options=[])
    k_fp32 = cl.Kernel(prg, "fma_peak_fp32")
    k_fp64 = cl.Kernel(prg, "fma_peak_fp64")

    n_threads = 256 * 1024  # 262,144 work-items
    iters_fp32 = 512
    iters_fp64 = 128

    out32 = cl.Buffer(ctx, mf.WRITE_ONLY, size=n_threads * 16)
    out64 = cl.Buffer(ctx, mf.WRITE_ONLY, size=n_threads * 16)

    # Warmup
    k_fp32(queue, (n_threads,), (256,), out32, np.int32(8))
    k_fp64(queue, (n_threads,), (256,), out64, np.int32(4))
    queue.finish()

    t32: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        k_fp32(queue, (n_threads,), (256,), out32, np.int32(iters_fp32))
        queue.finish()
        t32.append(time.perf_counter() - t0)

    t64: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        k_fp64(queue, (n_threads,), (256,), out64, np.int32(iters_fp64))
        queue.finish()
        t64.append(time.perf_counter() - t0)

    # Each inner loop: 16 unroll * 8 vecs * 4 lanes * 2 FLOPs (FMA) = 1024 FP32 FLOPs/iter/thread
    flops_fp32 = float(n_threads) * iters_fp32 * (16 * 8 * 4 * 2)
    # Each inner loop: 16 unroll * 8 vecs * 2 lanes * 2 FLOPs (FMA) = 512 FP64 FLOPs/iter/thread
    flops_fp64 = float(n_threads) * iters_fp64 * (16 * 8 * 2 * 2)

    fp32_tflops = (flops_fp32 / min(t32)) / 1e12
    fp64_tflops = (flops_fp64 / min(t64)) / 1e12

    out32.release()
    out64.release()

    return {
        "fp32_sustained_tflops": round(fp32_tflops, 3),
        "fp64_sustained_tflops": round(fp64_tflops, 3),
        "fp32_to_fp64_ratio": round(fp32_tflops / max(fp64_tflops, 1e-9), 2),
        "fp32_best_ms": round(min(t32) * 1e3, 3),
        "fp64_best_ms": round(min(t64) * 1e3, 3),
    }


def run_lds_bank_conflict_audit() -> dict[str, Any]:
    cl, _dev, ctx, queue = select_best_opencl_gpu()
    mf = cl.mem_flags
    prg = cl.Program(ctx, _CACHE_ROOFLINE_CL).build(options=[])
    k_lds = cl.Kernel(prg, "lds_bank_conflict")

    groups = 2048
    wg = 256
    iters = 4096
    out = cl.Buffer(ctx, mf.WRITE_ONLY, size=groups * 4)

    timings: dict[int, float] = {}
    for stride in (1, 32):
        # Warmup
        k_lds(queue, (groups * wg,), (wg,), out, np.int32(stride), np.int32(64))
        queue.finish()
        samples: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            k_lds(queue, (groups * wg,), (wg,), out, np.int32(stride), np.int32(iters))
            queue.finish()
            samples.append(time.perf_counter() - t0)
        timings[stride] = min(samples)

    out.release()
    s1_ms = timings[1] * 1e3
    s32_ms = timings[32] * 1e3
    return {
        "stride_1_conflict_free_ms": round(s1_ms, 3),
        "stride_32_bank_conflict_ms": round(s32_ms, 3),
        "bank_conflict_slowdown_x": round(s32_ms / max(s1_ms, 1e-9), 2),
    }


def run_all() -> dict[str, Any]:
    _, dev, _, _ = select_best_opencl_gpu()
    sweep = run_infinity_cache_sweep()
    roofline = run_fma_roofline()
    lds = run_lds_bank_conflict_audit()

    peak_ic = max(entry["bandwidth_gb_s"] for entry in sweep if entry["working_set_mb"] <= 96)
    dram_512 = next(entry["bandwidth_gb_s"] for entry in sweep if entry["working_set_mb"] == 512)

    return {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "gpu_device": dev.name.strip(),
            "gpu_global_mem_gb": round(dev.global_mem_size / 1e9, 2),
            "cl_khr_fp64": "cl_khr_fp64" in dev.extensions,
        },
        "infinity_cache_sweep": sweep,
        "summary": {
            "peak_on_chip_bandwidth_gb_s": peak_ic,
            "dram_512mb_bandwidth_gb_s": dram_512,
            "infinity_cache_cliff_ratio_x": round(peak_ic / max(dram_512, 1e-9), 2),
            "fp32_ridge_point_flops_per_byte_dram": round((roofline["fp32_sustained_tflops"] * 1000.0) / max(dram_512, 1e-9), 2),
            "fp32_ridge_point_flops_per_byte_ic": round((roofline["fp32_sustained_tflops"] * 1000.0) / max(peak_ic, 1e-9), 2),
        },
        "fma_roofline": roofline,
        "lds_bank_conflict": lds,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_json = root / "results" / "rx6950xt_cache_roofline.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = run_all()
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

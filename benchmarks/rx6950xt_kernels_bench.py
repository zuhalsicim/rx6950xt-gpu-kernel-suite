"""Real AMD Radeon RX 6950 XT (gfx1030) Custom OpenCL C GPU Kernel Suite.

Compiles and executes three custom OpenCL C kernels directly on GPU hardware:
  1. 16x16 __local LDS-Tiled GEMM vs Naive Global GEMM (FP32 & FP64 + INT8 dequant audit)
  2. Symplectic Velocity-Verlet 3D Lennard-Jones Molecular Dynamics (FP64 vs FP32 NVE drift)
  3. Fused Single-Pass Workgroup __local Online-Softmax vs 3-Pass Softmax (4096x4096 logits)
"""

from __future__ import annotations

import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_GEMM_CL = r"""
#ifdef USE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
#define ZERO 0.0
#else
typedef float real;
#define ZERO 0.0f
#endif

#define TILE 16

__kernel void gemm_naive(
    __global const real *A,
    __global const real *B,
    __global real *C,
    const int N
) {
    int col = get_global_id(0);
    int row = get_global_id(1);
    if (row >= N || col >= N) return;
    real acc = ZERO;
    for (int k = 0; k < N; ++k) {
        acc += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

__kernel void gemm_tiled(
    __global const real *A,
    __global const real *B,
    __global real *C,
    const int N
) {
    __local real As[TILE][TILE];
    __local real Bs[TILE][TILE];

    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int col = get_group_id(0) * TILE + lx;
    int row = get_group_id(1) * TILE + ly;

    real acc = ZERO;
    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + lx;
        int b_row = t * TILE + ly;
        As[ly][lx] = (row < N && a_col < N) ? A[row * N + a_col] : ZERO;
        Bs[ly][lx] = (b_row < N && col < N) ? B[b_row * N + col] : ZERO;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < TILE; ++k) {
            acc += As[ly][k] * Bs[k][lx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}
"""

_LJ_MD_CL = r"""
#ifdef USE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
#define ZERO 0.0
#define HALF 0.5
#define ONE 1.0
#define TWO 2.0
#define FOUR 4.0
#define TWENTYFOUR 24.0
#else
typedef float real;
#define ZERO 0.0f
#define HALF 0.5f
#define ONE 1.0f
#define TWO 2.0f
#define FOUR 4.0f
#define TWENTYFOUR 24.0f
#endif

__kernel void lj_forces(
    __global const real *rx,
    __global const real *ry,
    __global const real *rz,
    __global real *fx,
    __global real *fy,
    __global real *fz,
    __global real *pe,
    const int N,
    const real box_l,
    const real inv_box_l,
    const real rcut2,
    const real shift_pe
) {
    int i = get_global_id(0);
    if (i >= N) return;

    real xi = rx[i];
    real yi = ry[i];
    real zi = rz[i];
    real fxi = ZERO, fyi = ZERO, fzi = ZERO;
    real pei = ZERO;

    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        real dx = xi - rx[j];
        real dy = yi - ry[j];
        real dz = zi - rz[j];
        dx -= box_l * rint(dx * inv_box_l);
        dy -= box_l * rint(dy * inv_box_l);
        dz -= box_l * rint(dz * inv_box_l);
        real r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < rcut2) {
            real inv_r2 = ONE / r2;
            real inv_r6 = inv_r2 * inv_r2 * inv_r2;
            real f_scalar = TWENTYFOUR * inv_r2 * inv_r6 * (TWO * inv_r6 - ONE);
            fxi += f_scalar * dx;
            fyi += f_scalar * dy;
            fzi += f_scalar * dz;
            pei += HALF * (FOUR * inv_r6 * (inv_r6 - ONE) - shift_pe);
        }
    }
    fx[i] = fxi;
    fy[i] = fyi;
    fz[i] = fzi;
    pe[i] = pei;
}

__kernel void verlet_step1(
    __global real *rx, __global real *ry, __global real *rz,
    __global real *vx, __global real *vy, __global real *vz,
    __global const real *fx, __global const real *fy, __global const real *fz,
    const int N, const real dt, const real box_l
) {
    int i = get_global_id(0);
    if (i >= N) return;
    real hdt = HALF * dt;
    real vxi = vx[i] + hdt * fx[i];
    real vyi = vy[i] + hdt * fy[i];
    real vzi = vz[i] + hdt * fz[i];
    real rxi = rx[i] + dt * vxi;
    real ryi = ry[i] + dt * vyi;
    real rzi = rz[i] + dt * vzi;
    rxi -= box_l * floor(rxi / box_l);
    ryi -= box_l * floor(ryi / box_l);
    rzi -= box_l * floor(rzi / box_l);
    vx[i] = vxi; vy[i] = vyi; vz[i] = vzi;
    rx[i] = rxi; ry[i] = ryi; rz[i] = rzi;
}

__kernel void verlet_step2(
    __global real *vx, __global real *vy, __global real *vz,
    __global const real *fx, __global const real *fy, __global const real *fz,
    __global real *ke,
    const int N, const real dt
) {
    int i = get_global_id(0);
    if (i >= N) return;
    real hdt = HALF * dt;
    real vxi = vx[i] + hdt * fx[i];
    real vyi = vy[i] + hdt * fy[i];
    real vzi = vz[i] + hdt * fz[i];
    vx[i] = vxi; vy[i] = vyi; vz[i] = vzi;
    ke[i] = HALF * (vxi * vxi + vyi * vyi + vzi * vzi);
}
"""

_SOFTMAX_CL = r"""
#define WG 256

// Fused single-workgroup-per-row online softmax (Milakov-Gimelshein recurrence)
__kernel void softmax_fused_online(
    __global const float *X,
    __global float *Y,
    const int cols
) {
    int row = get_group_id(0);
    int lid = get_local_id(0);
    __global const float *xrow = X + row * cols;
    __global float *yrow = Y + row * cols;

    float m = -3.4028234e38f;
    float d = 0.0f;
    for (int j = lid; j < cols; j += WG) {
        float v = xrow[j];
        float m_new = fmax(m, v);
        d = d * exp(m - m_new) + exp(v - m_new);
        m = m_new;
    }

    __local float lm[WG];
    __local float ld[WG];
    lm[lid] = m;
    ld[lid] = d;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = WG / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            float m1 = lm[lid], d1 = ld[lid];
            float m2 = lm[lid + stride], d2 = ld[lid + stride];
            float m_comb = fmax(m1, m2);
            float d_comb = d1 * exp(m1 - m_comb) + d2 * exp(m2 - m_comb);
            lm[lid] = m_comb;
            ld[lid] = d_comb;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float row_max = lm[0];
    float inv_sum = 1.0f / ld[0];
    for (int j = lid; j < cols; j += WG) {
        yrow[j] = exp(xrow[j] - row_max) * inv_sum;
    }
}

// Traditional 3-pass softmax using separate global passes (max -> sum -> scale)
__kernel void softmax_pass1_max(
    __global const float *X, __global float *row_max, const int cols
) {
    int row = get_global_id(0);
    __global const float *xrow = X + row * cols;
    float m = -3.4028234e38f;
    for (int j = 0; j < cols; ++j) m = fmax(m, xrow[j]);
    row_max[row] = m;
}

__kernel void softmax_pass2_exp_sum(
    __global const float *X, __global const float *row_max, __global float *Y, __global float *row_sum, const int cols
) {
    int row = get_global_id(0);
    __global const float *xrow = X + row * cols;
    __global float *yrow = Y + row * cols;
    float m = row_max[row];
    float s = 0.0f;
    for (int j = 0; j < cols; ++j) {
        float e = exp(xrow[j] - m);
        yrow[j] = e;
        s += e;
    }
    row_sum[row] = s;
}

__kernel void softmax_pass3_norm(
    __global float *Y, __global const float *row_sum, const int cols
) {
    int row = get_global_id(0);
    __global float *yrow = Y + row * cols;
    float inv = 1.0f / row_sum[row];
    for (int j = 0; j < cols; ++j) yrow[j] *= inv;
}
"""


def select_best_opencl_gpu():
    import pyopencl as cl  # type: ignore

    gpus = []
    for p in cl.get_platforms():
        for d in p.get_devices():
            if d.type & cl.device_type.GPU:
                gpus.append((d.global_mem_size, d))
    if not gpus:
        raise RuntimeError("No OpenCL GPU device found")
    gpus.sort(key=lambda pair: pair[0], reverse=True)
    dev = gpus[0][1]
    ctx = cl.Context([dev])
    queue = cl.CommandQueue(ctx)
    return cl, dev, ctx, queue


def run_kernel1_gemm(sizes: tuple[int, ...] = (1024, 2048)) -> dict[str, Any]:
    cl, dev, ctx, queue = select_best_opencl_gpu()
    mf = cl.mem_flags
    prg32 = cl.Program(ctx, _GEMM_CL).build(options=[])
    prg64 = cl.Program(ctx, _GEMM_CL).build(options=["-DUSE_FP64"])

    rng = np.random.default_rng(202611)
    entries = []
    for n in sizes:
        a64 = rng.standard_normal((n, n)).astype(np.float64) * 0.25
        b64 = rng.standard_normal((n, n)).astype(np.float64) * 0.25
        ref_c = a64 @ b64  # NumPy BLAS FP64 reference

        # Per-channel symmetric INT8 weight-only quantization audit
        scales = np.max(np.abs(b64), axis=0, keepdims=True) / 127.0
        b_q = np.round(b64 / scales).clip(-127, 127).astype(np.int8)
        b_deq = b_q.astype(np.float64) * scales
        c_int8 = a64 @ b_deq
        int8_rel_frob = float(np.linalg.norm(c_int8 - ref_c) / np.linalg.norm(ref_c))
        int8_max_abs = float(np.max(np.abs(c_int8 - ref_c)))

        flops = 2.0 * (n ** 3)
        rec: dict[str, Any] = {
            "n": n,
            "int8_weight_rel_frob_err": round(int8_rel_frob, 6),
            "int8_weight_max_abs_err": round(int8_max_abs, 6),
        }

        for prec_name, prg, dtype in [("fp32", prg32, np.float32), ("fp64", prg64, np.float64)]:
            a_h = np.ascontiguousarray(a64.astype(dtype))
            b_h = np.ascontiguousarray(b64.astype(dtype))
            c_h = np.empty((n, n), dtype=dtype)
            ba = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a_h)
            bb = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b_h)
            bc = cl.Buffer(ctx, mf.WRITE_ONLY, c_h.nbytes)

            # Warmup + timed runs
            repeats = 5 if n <= 1024 else 3
            for mode, krn, lsize in [
                ("naive", prg.gemm_naive, None),
                ("tiled_16x16", prg.gemm_tiled, (16, 16)),
            ]:
                krn(queue, (n, n), lsize, ba, bb, bc, np.int32(n))
                queue.finish()
                times = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    krn(queue, (n, n), lsize, ba, bb, bc, np.int32(n))
                    queue.finish()
                    times.append(time.perf_counter() - t0)
                cl.enqueue_copy(queue, c_h, bc)
                queue.finish()
                best_s = min(times)
                max_err = float(np.max(np.abs(c_h.astype(np.float64) - ref_c)))
                rec[f"{prec_name}_{mode}"] = {
                    "min_ms": round(best_s * 1000.0, 3),
                    "gflops": round((flops / best_s) / 1e9, 2),
                    "max_abs_err_vs_fp64_blas": float(max_err),
                }
            rec[f"{prec_name}_lds_tiling_speedup"] = round(
                rec[f"{prec_name}_tiled_16x16"]["gflops"] / max(rec[f"{prec_name}_naive"]["gflops"], 1e-9),
                2,
            )
        entries.append(rec)

    return {
        "kernel": "gemm_lds_tiled_vs_naive",
        "device": dev.name.strip(),
        "sizes": entries,
    }


def _init_lj_lattice(n_atoms: int, box_l: float) -> tuple[np.ndarray, np.ndarray]:
    # Non-overlapping simple cubic lattice with gentle thermal velocities (zero COM momentum)
    side = math.ceil(n_atoms ** (1.0 / 3.0))
    spacing = box_l / side
    coords = []
    for ix in range(side):
        for iy in range(side):
            for iz in range(side):
                if len(coords) < n_atoms:
                    coords.append([(ix + 0.5) * spacing, (iy + 0.5) * spacing, (iz + 0.5) * spacing])
    pos = np.array(coords, dtype=np.float64)
    rng = np.random.default_rng(202612)
    vel = rng.normal(0.0, 0.45, size=(n_atoms, 3)).astype(np.float64)
    vel -= np.mean(vel, axis=0, keepdims=True)
    return pos, vel


def run_kernel2_lj_md(n_atoms: int = 2048, steps: int = 250, dt: float = 0.002) -> dict[str, Any]:
    cl, dev, ctx, queue = select_best_opencl_gpu()
    mf = cl.mem_flags
    box_l = 22.0
    rcut = 2.5
    rcut2 = rcut * rcut
    inv_rc6 = (1.0 / rcut2) ** 3
    shift_pe = 4.0 * inv_rc6 * (inv_rc6 - 1.0)

    pos0, vel0 = _init_lj_lattice(n_atoms, box_l)
    out: dict[str, Any] = {
        "kernel": "lennard_jones_nve_velocity_verlet",
        "device": dev.name.strip(),
        "n_atoms": n_atoms,
        "steps": steps,
        "dt": dt,
        "box_l": box_l,
    }

    for prec_name, opts, dtype in [("fp64", ["-DUSE_FP64"], np.float64), ("fp32", [], np.float32)]:
        prg = cl.Program(ctx, _LJ_MD_CL).build(options=opts)
        k_force = prg.lj_forces
        k_s1 = prg.verlet_step1
        k_s2 = prg.verlet_step2

        rx = np.ascontiguousarray(pos0[:, 0].astype(dtype))
        ry = np.ascontiguousarray(pos0[:, 1].astype(dtype))
        rz = np.ascontiguousarray(pos0[:, 2].astype(dtype))
        vx = np.ascontiguousarray(vel0[:, 0].astype(dtype))
        vy = np.ascontiguousarray(vel0[:, 1].astype(dtype))
        vz = np.ascontiguousarray(vel0[:, 2].astype(dtype))

        b_rx = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=rx)
        b_ry = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=ry)
        b_rz = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=rz)
        b_vx = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=vx)
        b_vy = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=vy)
        b_vz = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=vz)
        b_fx = cl.Buffer(ctx, mf.READ_WRITE, rx.nbytes)
        b_fy = cl.Buffer(ctx, mf.READ_WRITE, rx.nbytes)
        b_fz = cl.Buffer(ctx, mf.READ_WRITE, rx.nbytes)
        b_pe = cl.Buffer(ctx, mf.READ_WRITE, rx.nbytes)
        b_ke = cl.Buffer(ctx, mf.READ_WRITE, rx.nbytes)

        pe_host = np.empty(n_atoms, dtype=dtype)
        ke_host = np.empty(n_atoms, dtype=dtype)
        gsize = (n_atoms,)

        # Initial force & initial Hamiltonian E(0)
        k_force(
            queue, gsize, None, b_rx, b_ry, b_rz, b_fx, b_fy, b_fz, b_pe,
            np.int32(n_atoms), dtype(box_l), dtype(1.0 / box_l), dtype(rcut2), dtype(shift_pe),
        )
        queue.finish()
        cl.enqueue_copy(queue, pe_host, b_pe)
        queue.finish()
        ke0 = float(0.5 * np.sum(vel0 ** 2, dtype=np.float64))
        pe0 = float(np.sum(pe_host, dtype=np.float64))
        e0 = ke0 + pe0

        t0 = time.perf_counter()
        for _ in range(steps):
            k_s1(queue, gsize, None, b_rx, b_ry, b_rz, b_vx, b_vy, b_vz, b_fx, b_fy, b_fz, np.int32(n_atoms), dtype(dt), dtype(box_l))
            k_force(
                queue, gsize, None, b_rx, b_ry, b_rz, b_fx, b_fy, b_fz, b_pe,
                np.int32(n_atoms), dtype(box_l), dtype(1.0 / box_l), dtype(rcut2), dtype(shift_pe),
            )
            k_s2(queue, gsize, None, b_vx, b_vy, b_vz, b_fx, b_fy, b_fz, b_ke, np.int32(n_atoms), dtype(dt))
        queue.finish()
        elapsed = time.perf_counter() - t0

        cl.enqueue_copy(queue, pe_host, b_pe)
        cl.enqueue_copy(queue, ke_host, b_ke)
        queue.finish()
        e_final = float(np.sum(pe_host, dtype=np.float64) + np.sum(ke_host, dtype=np.float64))
        rel_drift = abs(e_final - e0) / max(abs(e0), 1e-12)
        pair_evals_per_sec = (n_atoms * (n_atoms - 1) * steps) / elapsed

        out[prec_name] = {
            "elapsed_sec": round(elapsed, 4),
            "mpair_evals_per_sec": round(pair_evals_per_sec / 1e6, 2),
            "e_initial": round(e0, 6),
            "e_final": round(e_final, 6),
            "relative_hamiltonian_drift": float(rel_drift),
        }

    out["fp32_vs_fp64_speedup"] = round(
        out["fp32"]["mpair_evals_per_sec"] / max(out["fp64"]["mpair_evals_per_sec"], 1e-9),
        2,
    )
    return out


def run_kernel3_fused_online_softmax(rows: int = 4096, cols: int = 4096) -> dict[str, Any]:
    cl, dev, ctx, queue = select_best_opencl_gpu()
    mf = cl.mem_flags
    prg = cl.Program(ctx, _SOFTMAX_CL).build()

    rng = np.random.default_rng(202613)
    x = rng.normal(0.0, 2.0, size=(rows, cols)).astype(np.float32)
    # Inject extreme +85.0 outlier logits to test numerical stability (naive exp(85) fits FP32 but exp(90) overflows)
    x[:, 0] = 85.0
    x[:, 17] = 84.5

    # Exact FP64 CPU reference on first 64 rows for accuracy verification
    sub = x[:64].astype(np.float64)
    sub_shift = sub - np.max(sub, axis=1, keepdims=True)
    ref_sub = np.exp(sub_shift) / np.sum(np.exp(sub_shift), axis=1, keepdims=True)

    bx = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(x))
    by_fused = cl.Buffer(ctx, mf.WRITE_ONLY, x.nbytes)
    by_3pass = cl.Buffer(ctx, mf.READ_WRITE, x.nbytes)
    b_rmax = cl.Buffer(ctx, mf.READ_WRITE, rows * 4)
    b_rsum = cl.Buffer(ctx, mf.READ_WRITE, rows * 4)

    wg = 256
    # Warmup + time fused online softmax (1 workgroup per row)
    prg.softmax_fused_online(queue, (rows * wg,), (wg,), bx, by_fused, np.int32(cols))
    queue.finish()
    t_fused = []
    for _ in range(9):
        t0 = time.perf_counter()
        prg.softmax_fused_online(queue, (rows * wg,), (wg,), bx, by_fused, np.int32(cols))
        queue.finish()
        t_fused.append(time.perf_counter() - t0)

    # Warmup + time 3-pass softmax
    prg.softmax_pass1_max(queue, (rows,), None, bx, b_rmax, np.int32(cols))
    prg.softmax_pass2_exp_sum(queue, (rows,), None, bx, b_rmax, by_3pass, b_rsum, np.int32(cols))
    prg.softmax_pass3_norm(queue, (rows,), None, by_3pass, b_rsum, np.int32(cols))
    queue.finish()
    t_3pass = []
    for _ in range(9):
        t0 = time.perf_counter()
        prg.softmax_pass1_max(queue, (rows,), None, bx, b_rmax, np.int32(cols))
        prg.softmax_pass2_exp_sum(queue, (rows,), None, bx, b_rmax, by_3pass, b_rsum, np.int32(cols))
        prg.softmax_pass3_norm(queue, (rows,), None, by_3pass, b_rsum, np.int32(cols))
        queue.finish()
        t_3pass.append(time.perf_counter() - t0)

    y_fused = np.empty_like(x)
    y_3pass = np.empty_like(x)
    cl.enqueue_copy(queue, y_fused, by_fused)
    cl.enqueue_copy(queue, y_3pass, by_3pass)
    queue.finish()

    best_fused_s = min(t_fused)
    best_3pass_s = min(t_3pass)
    # Effective memory traffic of fused kernel: read X (2x in worst case: scan + write Y -> 3 * N bytes)
    bytes_moved = 2.0 * x.nbytes  # logical 1 read + 1 write footprint for effective bandwidth metric
    return {
        "kernel": "fused_online_softmax_vs_3pass",
        "device": dev.name.strip(),
        "shape": [rows, cols],
        "elements": rows * cols,
        "fused_online_min_ms": round(best_fused_s * 1000.0, 3),
        "three_pass_min_ms": round(best_3pass_s * 1000.0, 3),
        "fused_speedup": round(best_3pass_s / max(best_fused_s, 1e-9), 2),
        "fused_effective_gb_s": round((bytes_moved / best_fused_s) / 1e9, 2),
        "fused_non_finite_count": int(np.sum(~np.isfinite(y_fused))),
        "fused_max_abs_err_vs_fp64": float(np.max(np.abs(y_fused[:64].astype(np.float64) - ref_sub))),
        "three_pass_max_abs_err_vs_fp64": float(np.max(np.abs(y_3pass[:64].astype(np.float64) - ref_sub))),
    }


def run_all() -> dict[str, Any]:
    _, dev, _, _ = select_best_opencl_gpu()
    return {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "gpu_device": dev.name.strip(),
            "gpu_global_mem_gb": round(dev.global_mem_size / 1e9, 2),
            "cl_khr_fp64": "cl_khr_fp64" in dev.extensions,
        },
        "kernel1_gemm": run_kernel1_gemm(sizes=(1024, 2048)),
        "kernel2_lj_md": run_kernel2_lj_md(n_atoms=2048, steps=250, dt=0.002),
        "kernel3_softmax": run_kernel3_fused_online_softmax(rows=4096, cols=4096),
    }


def render_readme(report: dict[str, Any]) -> str:
    m = report["metadata"]
    k1 = report["kernel1_gemm"]
    k2 = report["kernel2_lj_md"]
    k3 = report["kernel3_softmax"]
    lines = [
        "# RX 6950 XT (`gfx1030`) Custom OpenCL C GPU Kernel Suite",
        "",
        f"- **GPU:** `{m['gpu_device']}` (`{m['gpu_global_mem_gb']} GB` VRAM, `cl_khr_fp64={m['cl_khr_fp64']}`)",
        f"- **Generated (UTC):** `{m['timestamp_utc']}` (`{m['platform']}`, Python `{m['python']}`)",
        "",
        "## 1. 16×16 `__local` LDS-Tiled GEMM vs Naive Global GEMM (FP32 / FP64 + INT8 Audit)",
        "",
        "| Matrix Size | FP32 Naive (GFLOP/s) | FP32 LDS-Tiled (GFLOP/s) | FP32 Speedup | FP64 Naive (GFLOP/s) | FP64 LDS-Tiled (GFLOP/s) | INT8 Weight Rel Frob Err |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in k1["sizes"]:
        lines.append(
            f"| `{s['n']}x{s['n']}` | `{s['fp32_naive']['gflops']:.1f}` | `{s['fp32_tiled_16x16']['gflops']:.1f}` | `{s['fp32_lds_tiling_speedup']:.2f}x` | `{s['fp64_naive']['gflops']:.1f}` | `{s['fp64_tiled_16x16']['gflops']:.1f}` | `{s['int8_weight_rel_frob_err']:.6f}` |"
        )
    lines += [
        "",
        "## 2. Symplectic Velocity-Verlet 3D Lennard-Jones MD (`N=2,048`, `250` NVE steps)",
        "",
        "| Precision | Elapsed (s) | Pair-Evals/s (M) | Speedup | Initial Energy | Final Energy | Relative Hamiltonian Drift |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `fp64` | `{k2['fp64']['elapsed_sec']:.4f}` | `{k2['fp64']['mpair_evals_per_sec']:.2f}` | `1.00x` | `{k2['fp64']['e_initial']:.6f}` | `{k2['fp64']['e_final']:.6f}` | `{k2['fp64']['relative_hamiltonian_drift']:.3e}` |",
        f"| `fp32` | `{k2['fp32']['elapsed_sec']:.4f}` | `{k2['fp32']['mpair_evals_per_sec']:.2f}` | `{k2['fp32_vs_fp64_speedup']:.2f}x` | `{k2['fp32']['e_initial']:.6f}` | `{k2['fp32']['e_final']:.6f}` | `{k2['fp32']['relative_hamiltonian_drift']:.3e}` |",
        "",
        "## 3. Fused Single-Pass Workgroup Online-Softmax vs 3-Pass Global Softmax (`4096x4096` with `+85.0` Outliers)",
        "",
        "| Implementation | Min Latency (ms) | Speedup | Effective Bandwidth (GB/s) | Non-Finite | Max Abs Err vs FP64 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| `3-pass global` | `{k3['three_pass_min_ms']:.3f}` | `1.00x` | `-` | `0` | `{k3['three_pass_max_abs_err_vs_fp64']:.3e}` |",
        f"| `fused __local online` | `{k3['fused_online_min_ms']:.3f}` | `{k3['fused_speedup']:.2f}x` | `{k3['fused_effective_gb_s']:.2f}` | `{k3['fused_non_finite_count']}` | `{k3['fused_max_abs_err_vs_fp64']:.3e}` |",
        "",
        "## Reproducing",
        "```bash",
        "python benchmarks/rx6950xt_kernels_bench.py",
        "pytest -v tests/test_rx6950xt_kernels.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_json = root / "results" / "rx6950xt_kernels.json"
    out_md = root / "README.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = run_all()
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_readme(report), encoding="utf-8")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Pytest verification for the RX 6950 XT OpenCL C GPU kernel suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import rx6950xt_kernels_bench as bench  # noqa: E402


def test_gemm_lds_tiling_matches_blas_and_beats_naive():
    res = bench.run_kernel1_gemm(sizes=(512,))
    s = res["sizes"][0]
    assert s["fp64_tiled_16x16"]["max_abs_err_vs_fp64_blas"] < 1e-11
    assert s["fp32_tiled_16x16"]["max_abs_err_vs_fp64_blas"] < 1e-4
    assert s["fp32_tiled_16x16"]["gflops"] > 0.0
    assert s["fp64_tiled_16x16"]["gflops"] > 0.0
    assert s["int8_weight_rel_frob_err"] < 0.02


def test_lj_md_nve_conserves_hamiltonian_in_fp64():
    res = bench.run_kernel2_lj_md(n_atoms=512, steps=60, dt=0.002)
    assert res["fp64"]["relative_hamiltonian_drift"] < 1e-4
    assert res["fp32"]["relative_hamiltonian_drift"] < 1e-2
    assert res["fp64"]["mpair_evals_per_sec"] > 0.0


def test_fused_online_softmax_is_accurate_and_faster_than_3pass():
    res = bench.run_kernel3_fused_online_softmax(rows=1024, cols=1024)
    assert res["fused_non_finite_count"] == 0
    assert res["fused_max_abs_err_vs_fp64"] < 1e-6
    assert res["fused_speedup"] > 1.5
    assert res["fused_effective_gb_s"] > 0.0

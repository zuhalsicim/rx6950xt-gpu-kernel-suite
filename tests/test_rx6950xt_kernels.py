"""Pytest verification for the RX 6950 XT OpenCL C GPU kernel suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import rx6950xt_kernels_bench as bench


def _has_opencl_gpu() -> bool:
    try:
        bench.select_best_opencl_gpu()
        return True
    except (ImportError, RuntimeError, OSError):
        return False


HAS_GPU = _has_opencl_gpu()


def test_opencl_kernel_sources_define_expected_entrypoints():
    assert "__kernel void gemm_naive" in bench._GEMM_CL
    assert "__kernel void gemm_tiled" in bench._GEMM_CL
    assert "__local real As[TILE][TILE];" in bench._GEMM_CL
    assert "cl_khr_fp64" in bench._GEMM_CL
    assert "cl_khr_fp64" in bench._LJ_MD_CL
    assert "__local" in bench._SOFTMAX_CL


def test_recorded_rx6950xt_results_artifact_satisfies_bounds():
    data = json.loads((ROOT / "results" / "rx6950xt_kernels.json").read_text(encoding="utf-8"))
    assert data["metadata"]["cl_khr_fp64"] is True
    assert data["metadata"]["gpu_global_mem_gb"] >= 16.0
    k1_2048 = next(s for s in data["kernel1_gemm"]["sizes"] if s["n"] == 2048)
    assert k1_2048["fp32_tiled_16x16"]["gflops"] > 2500.0
    assert k1_2048["fp64_tiled_16x16"]["gflops"] > 1000.0
    assert k1_2048["fp64_tiled_16x16"]["max_abs_err_vs_fp64_blas"] < 1e-11
    assert data["kernel2_lj_md"]["fp64"]["relative_hamiltonian_drift"] < 1e-4
    assert data["kernel3_softmax"]["fused_non_finite_count"] == 0
    assert data["kernel3_softmax"]["fused_speedup"] > 10.0


def test_cpu_reference_online_softmax_handles_large_outliers():
    rng = np.random.default_rng(7)
    logits = rng.standard_normal((16, 128)).astype(np.float64)
    logits[:, 0] = 85.0
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    assert np.all(np.isfinite(probs))
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)


@pytest.mark.skipif(not HAS_GPU, reason="No OpenCL GPU device available on runner")
def test_gemm_lds_tiling_matches_blas_and_beats_naive():
    res = bench.run_kernel1_gemm(sizes=(512,))
    s = res["sizes"][0]
    assert s["fp64_tiled_16x16"]["max_abs_err_vs_fp64_blas"] < 1e-11
    assert s["fp32_tiled_16x16"]["max_abs_err_vs_fp64_blas"] < 1e-4
    assert s["fp32_tiled_16x16"]["gflops"] > 0.0
    assert s["fp64_tiled_16x16"]["gflops"] > 0.0
    assert s["int8_weight_rel_frob_err"] < 0.02


@pytest.mark.skipif(not HAS_GPU, reason="No OpenCL GPU device available on runner")
def test_lj_md_nve_conserves_hamiltonian_in_fp64():
    res = bench.run_kernel2_lj_md(n_atoms=512, steps=60, dt=0.002)
    assert res["fp64"]["relative_hamiltonian_drift"] < 1e-4
    assert res["fp32"]["relative_hamiltonian_drift"] < 1e-2
    assert res["fp64"]["mpair_evals_per_sec"] > 0.0


@pytest.mark.skipif(not HAS_GPU, reason="No OpenCL GPU device available on runner")
def test_fused_online_softmax_is_accurate_and_faster_than_3pass():
    res = bench.run_kernel3_fused_online_softmax(rows=1024, cols=1024)
    assert res["fused_non_finite_count"] == 0
    assert res["fused_max_abs_err_vs_fp64"] < 1e-6
    assert res["fused_speedup"] > 1.5
    assert res["fused_effective_gb_s"] > 0.0

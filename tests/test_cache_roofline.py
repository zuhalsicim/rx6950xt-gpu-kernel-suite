"""Pytest verification for the RX 6950 XT Infinity Cache cliff, FMA roofline & LDS audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import rx6950xt_cache_roofline_bench as cr_bench
import rx6950xt_kernels_bench as kernels_bench


def _has_opencl_gpu() -> bool:
    try:
        kernels_bench.select_best_opencl_gpu()
        return True
    except (ImportError, RuntimeError, OSError):
        return False


HAS_GPU = _has_opencl_gpu()


def test_cache_roofline_kernel_sources_define_expected_entrypoints():
    src = cr_bench._CACHE_ROOFLINE_CL
    assert "__kernel void stream_copy_f4" in src
    assert "__kernel void fma_peak_fp32" in src
    assert "__kernel void fma_peak_fp64" in src
    assert "__kernel void lds_bank_conflict" in src
    assert "__local float smem[8192];" in src
    assert "cl_khr_fp64" in src


def test_recorded_cache_roofline_artifact_satisfies_hardware_bounds():
    path = ROOT / "results" / "rx6950xt_cache_roofline.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["metadata"]["cl_khr_fp64"] is True
    assert data["metadata"]["gpu_global_mem_gb"] >= 16.0

    sweep = data["infinity_cache_sweep"]
    ws_sizes = [row["working_set_mb"] for row in sweep]
    assert ws_sizes == sorted(ws_sizes)
    assert 8 in ws_sizes and 128 in ws_sizes and 512 in ws_sizes

    summary = data["summary"]
    assert summary["peak_on_chip_bandwidth_gb_s"] > 2500.0
    assert summary["dram_512mb_bandwidth_gb_s"] > 300.0
    assert summary["infinity_cache_cliff_ratio_x"] > 5.0
    assert summary["fp32_ridge_point_flops_per_byte_dram"] > 40.0
    assert summary["fp32_ridge_point_flops_per_byte_ic"] < 15.0

    roof = data["fma_roofline"]
    assert roof["fp32_sustained_tflops"] > 20.0
    assert roof["fp64_sustained_tflops"] > 1.2
    assert 12.0 <= roof["fp32_to_fp64_ratio"] <= 18.0

    lds = data["lds_bank_conflict"]
    assert lds["stride_1_conflict_free_ms"] > 0.0
    assert lds["stride_32_bank_conflict_ms"] > lds["stride_1_conflict_free_ms"]
    assert lds["bank_conflict_slowdown_x"] > 5.0


@pytest.mark.skipif(not HAS_GPU, reason="No OpenCL GPU device available on runner")
def test_live_infinity_cache_sweep_shows_cliff():
    sweep = cr_bench.run_infinity_cache_sweep(working_set_mb_list=(8, 512))
    bw_8 = sweep[0]["bandwidth_gb_s"]
    bw_512 = sweep[1]["bandwidth_gb_s"]
    assert bw_8 > bw_512 * 3.0


@pytest.mark.skipif(not HAS_GPU, reason="No OpenCL GPU device available on runner")
def test_live_fma_roofline_and_lds_conflict():
    roof = cr_bench.run_fma_roofline()
    assert roof["fp32_sustained_tflops"] > 15.0
    assert roof["fp64_sustained_tflops"] > 1.0
    assert 10.0 <= roof["fp32_to_fp64_ratio"] <= 20.0

    lds = cr_bench.run_lds_bank_conflict_audit()
    assert lds["bank_conflict_slowdown_x"] > 3.0

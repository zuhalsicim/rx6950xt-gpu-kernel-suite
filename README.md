# RX 6950 XT (`gfx1030`) Custom OpenCL C GPU Kernel Suite

<p>
  <a href="https://github.com/zuhalsicim/rx6950xt-gpu-kernel-suite/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/rx6950xt-gpu-kernel-suite/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codespaces.new/zuhalsicim/rx6950xt-gpu-kernel-suite"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

- **GPU:** `gfx1030` (`17.16 GB` VRAM, `cl_khr_fp64=True`)
- **Generated (UTC):** `2026-12-27T13:52:39.087013+00:00` (`Windows-11-10.0.26300-SP0`, Python `3.12.10`)

## 1. 16×16 `__local` LDS-Tiled GEMM vs Naive Global GEMM (FP32 / FP64 + INT8 Audit)

| Matrix Size | FP32 Naive (GFLOP/s) | FP32 LDS-Tiled (GFLOP/s) | FP32 Speedup | FP64 Naive (GFLOP/s) | FP64 LDS-Tiled (GFLOP/s) | INT8 Weight Rel Frob Err |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024x1024` | `817.1` | `2397.0` | `2.93x` | `690.0` | `1010.7` | `0.007869` |
| `2048x2048` | `980.5` | `3074.2` | `3.14x` | `561.9` | `1230.0` | `0.008306` |

## 2. Symplectic Velocity-Verlet 3D Lennard-Jones MD (`N=2,048`, `250` NVE steps)

| Precision | Elapsed (s) | Pair-Evals/s (M) | Speedup | Initial Energy | Final Energy | Relative Hamiltonian Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fp64` | `0.1515` | `6919.71` | `1.00x` | `-307.612796` | `-307.624517` | `3.810e-05` |
| `fp32` | `0.0844` | `12424.31` | `1.80x` | `-307.612957` | `-307.624416` | `3.725e-05` |

## 3. Fused Single-Pass Workgroup Online-Softmax vs 3-Pass Global Softmax (`4096x4096` with `+85.0` Outliers)

| Implementation | Min Latency (ms) | Speedup | Effective Bandwidth (GB/s) | Non-Finite | Max Abs Err vs FP64 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `3-pass global` | `13.547` | `1.00x` | `-` | `0` | `3.879e-08` |
| `fused __local online` | `0.517` | `26.20x` | `259.61` | `0` | `3.879e-08` |

## 4. Navi 21 `128 MB` Infinity Cache Bandwidth Cliff, FMA Roofline & LDS Bank-Conflict Sweep

Measured on incompressible pseudo-random `float4` streams (`results/rx6950xt_cache_roofline.json`, UTC `2026-12-27T16:45:54Z`):

### 4a. Vectorized `float4` STREAM Copy Bandwidth (`2 MB` -> `512 MB` Working Set)

| Working Set (`src + dst`) | Best Time (s) | Effective Bandwidth (GB/s) | Memory Regime |
| :---: | :---: | :---: | :--- |
| `2 MB` | `0.00029` | `1844.92` | L2 / Launch-bound |
| `8 MB` | `0.00071` | **`3022.07`** | **L2 / On-Chip Peak** |
| `32 MB` | `0.00471` | `1824.23` | `128 MB` Infinity Cache |
| `64 MB` | `0.00477` | `1799.92` | `128 MB` Infinity Cache |
| `128 MB` | `0.00491` | `1747.95` | `128 MB` Infinity Cache |
| `256 MB` | `0.00503` | `1706.72` | Read-resident `src` (`128 MB`) + write-bypass |
| `512 MB` | `0.02041` | **`420.87`** | **GDDR6 DRAM Spill (`7.18x` cliff vs peak)** |

### 4b. Sustained FMA Compute Roofline & `__local` (LDS) 32-Way Bank-Conflict Audit

| Hardware Metric | Measured Result | Architectural Interpretation |
| :--- | :---: | :--- |
| Sustained FP32 FMA Roofline | **`24.164 TFLOP/s`** (`5.688 ms`) | 8-accumulator `float4` FMA saturating 80 RDNA 2 CUs |
| Sustained Native FP64 FMA Roofline | **`1.594 TFLOP/s`** (`10.778 ms`) | Empirical **`15.16x`** FP32:FP64 ratio (matches RDNA 2 `1/16` rate) |
| FP32 Roofline Ridge Point | **`57.41` FLOPs/byte (GDDR6)** vs **`8.00` FLOPs/byte (IC)** | Keeping tiles inside the `128 MB` IC cuts arithmetic intensity needed by `7.18x` |
| LDS Stride-1 (conflict-free) vs Stride-32 (32-way conflict) | `1.911 ms` vs `20.627 ms` | **`10.79x`** serialized LDS bank-conflict penalty |

## Reproducing
```bash
python benchmarks/rx6950xt_kernels_bench.py
python benchmarks/rx6950xt_cache_roofline_bench.py
pytest -v tests/
```

## Architecture

```mermaid
flowchart LR
    H["Python PyOpenCL Host Harness"] --> K1["16x16 LDS-Tiled GEMM (FP32 / FP64 / INT8 Audit)"]
    H --> K2["NVE Lennard-Jones MD (Energy Conservation Check)"]
    H --> K3["Fused Online-Softmax Kernel"]
    K1 --> G["AMD Radeon RX 6950 XT (gfx1030, 17.16 GB)"]
    K2 --> G
    K3 --> G
    G --> V["Reference NumPy Parity & Speedup Report"]
```

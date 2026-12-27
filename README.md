# RX 6950 XT (`gfx1030`) Custom OpenCL C GPU Kernel Suite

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

## Reproducing
```bash
python benchmarks/rx6950xt_kernels_bench.py
pytest -v tests/test_rx6950xt_kernels.py
```

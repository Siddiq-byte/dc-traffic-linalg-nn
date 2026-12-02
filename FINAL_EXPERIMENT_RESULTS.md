# Final Experiment Results

All experiments use reproducible seeds `(42, 101, 202, 303, 404)` and leak-free train-only scaling.  
Raw files: [UPDATED_BENCHMARK_RESULTS.json](file:///d:/V/dc-traffic-linalg-nn/UPDATED_BENCHMARK_RESULTS.json), [UPDATED_BENCHMARK_RESULTS.csv](file:///d:/V/dc-traffic-linalg-nn/UPDATED_BENCHMARK_RESULTS.csv).

---

## 1. Synthetic Clos Routing & 2×2 Ablation (`Pod-8H`, Mean ± 95% CI, 5 Seeds)

| Scenario | Strategy | Peak Util (%) | p95 Delay (ms) | Drop Rate (%) | FCT (ms) | Throughput (Gbps) | Fiedler $\lambda_2$ |
|---|---|---|---|---|---|---|---|
| **Link Failure** | Shortest-Path | 341.23 ± 1.47 | 2.86 ± 0.00 | 16.64 ± 0.09 | 10.84 ± 0.05 | 1307.2 ± 5.4 | 0.2072 ± 0.0005 |
| **Link Failure** | ECMP (5-Tuple Hash) | 323.56 ± 1.97 | 2.34 ± 0.04 | 6.99 ± 0.12 | 6.16 ± 0.08 | 1463.7 ± 6.6 | 0.1698 ± 0.0007 |
| **Link Failure** | Load-Aware (HULA) | 198.85 ± 5.71 | 1.89 ± 0.03 | 2.36 ± 0.14 | 3.72 ± 0.06 | 1541.4 ± 7.0 | 0.1738 ± 0.0005 |
| **Link Failure** | Spectral-Only (Ablation) | **186.13 ± 5.91** | 1.64 ± 0.05 | **1.99 ± 0.11** | **3.39 ± 0.08** | **1546.6 ± 6.9** | 0.1766 ± 0.0005 |
| **Link Failure** | Predictive (Ablation) | 211.03 ± 5.76 | 1.88 ± 0.12 | 2.67 ± 0.13 | 3.87 ± 0.15 | 1535.6 ± 6.7 | 0.1835 ± 0.0013 |
| **Link Failure** | **Predictive + Spectral (Proposed)** | 194.95 ± 5.70 | **1.59 ± 0.08** | 2.24 ± 0.09 | 3.47 ± 0.10 | 1541.9 ± 6.8 | **0.1835 ± 0.0014** |
| **Bursty** | Shortest-Path | 99.71 ± 7.45 | 1.10 ± 0.01 | 3.23 ± 0.80 | 3.26 ± 0.35 | 1250.3 ± 2.9 | 0.2331 ± 0.0040 |
| **Bursty** | Load-Aware (HULA) | **71.97 ± 7.26** | **0.78 ± 0.07** | **1.20 ± 0.65** | **1.97 ± 0.36** | **1289.6 ± 5.1** | 0.2313 ± 0.0036 |
| **Bursty** | **Predictive + Spectral (Proposed)** | 75.08 ± 8.02 | 0.82 ± 0.07 | 1.36 ± 0.73 | 2.09 ± 0.40 | 1286.4 ± 3.8 | 0.2314 ± 0.0036 |
| **Incast** | Shortest-Path | 92.48 ± 1.19 | 0.95 ± 0.03 | 2.35 ± 0.19 | 2.48 ± 0.11 | 1113.7 ± 3.9 | 0.2792 ± 0.0006 |
| **Incast** | Load-Aware (HULA) | 73.52 ± 1.45 | **0.45 ± 0.01** | **1.16 ± 0.12** | **1.50 ± 0.06** | **1132.3 ± 4.2** | 0.2721 ± 0.0007 |
| **Incast** | **Predictive + Spectral (Proposed)** | 74.16 ± 1.46 | 0.49 ± 0.01 | 1.24 ± 0.11 | 1.57 ± 0.06 | 1131.0 ± 4.1 | 0.2728 ± 0.0007 |
| **Hotspot** | Shortest-Path | 158.58 ± 2.30 | 1.67 ± 0.00 | 8.28 ± 0.27 | 5.80 ± 0.11 | 1287.6 ± 4.7 | 0.2398 ± 0.0019 |
| **Hotspot** | Load-Aware (HULA) | **106.56 ± 3.83** | **1.47 ± 0.05** | **4.21 ± 0.36** | **3.79 ± 0.20** | **1364.4 ± 7.2** | 0.2259 ± 0.0010 |
| **Hotspot** | **Predictive + Spectral (Proposed)** | 114.22 ± 3.33 | 1.55 ± 0.03 | 4.84 ± 0.40 | 4.13 ± 0.19 | 1352.2 ± 6.5 | 0.2286 ± 0.0011 |
| **Uniform** | Shortest-Path | 64.32 ± 0.44 | 0.26 ± 0.00 | 0.00 ± 0.00 | 0.82 ± 0.00 | 1021.8 ± 5.2 | 0.2973 ± 0.0009 |
| **Uniform** | **Predictive + Spectral (Proposed)** | 42.02 ± 0.33 | 0.16 ± 0.00 | 0.00 ± 0.00 | 0.72 ± 0.00 | 1021.8 ± 5.2 | 0.2972 ± 0.0009 |

---

## 2. Synthetic GRU vs MLP Forecasting (5-Seed Mean ± 95% CI)

| Scenario | Model | MAE (Gbps) | RMSE (Gbps) | MAPE (%) | High-Cong F1 | 3-Class Macro-F1 |
|---|---|---|---|---|---|---|
| Link Failure | GRU | **7.70 ± 0.25** | **10.76 ± 0.43** | 41.1 ± 2.6 | **0.891 ± 0.007** | **0.730 ± 0.014** |
| Link Failure | MLP | 9.36 ± 0.32 | 12.81 ± 0.58 | **39.2 ± 1.5** | 0.796 ± 0.024 | 0.659 ± 0.010 |
| Bursty | GRU | **12.62 ± 0.97** | **18.79 ± 1.31** | **67.5 ± 12.0** | 0.510 ± 0.100 | **0.610 ± 0.038** |
| Bursty | MLP | 14.36 ± 1.72 | 21.43 ± 2.48 | 76.4 ± 11.6 | **0.579 ± 0.062** | 0.593 ± 0.041 |
| Incast | GRU | **4.50 ± 0.31** | **7.30 ± 0.47** | **28.3 ± 3.1** | **0.895 ± 0.012** | **0.810 ± 0.024** |
| Incast | MLP | 5.69 ± 0.56 | 9.34 ± 0.99 | 40.9 ± 5.1 | 0.835 ± 0.023 | 0.752 ± 0.016 |
| Hotspot | GRU | **6.90 ± 0.48** | **12.18 ± 0.93** | **38.6 ± 2.9** | **0.873 ± 0.031** | **0.827 ± 0.016** |
| Hotspot | MLP | 8.70 ± 0.54 | 14.52 ± 0.83 | 56.8 ± 6.7 | 0.801 ± 0.044 | 0.802 ± 0.024 |
| Uniform | GRU | **2.46 ± 0.10** | **3.28 ± 0.11** | 14.9 ± 1.0 | 0.400 ± 0.480 | 0.712 ± 0.145 |
| Uniform | MLP | 2.51 ± 0.05 | 3.37 ± 0.07 | **12.8 ± 0.7** | **0.800 ± 0.392** | **0.834 ± 0.120** |

---

## 3. Real-World Alibaba GPU v2026 (`cluster_rx_tx`, 15 Clusters, 168 Hours)

- **GRU:** `MAE = 271.42 Gbps`, `RMSE = 446.15 Gbps`, `High-Spike F1 = 0.875`, `3-Class Macro-F1 = 0.840`
- **MLP:** `MAE = 310.29 Gbps`, `RMSE = 518.19 Gbps`, `High-Spike F1 = 0.844`, `3-Class Macro-F1 = 0.816`
- **SVD Denoising:** Rank-3 captures `92.25%` variance; Rank-4 SVD + GRU reduces Forecast MAE from `347.28 Gbps` to `244.79 Gbps` (`-29.5%`).

---

## 4. Hyperscale `Clos-64H` SVD Benchmark (4,096 OD Flows)

- **Full Matrix:** `MAE = 0.612 Gbps`, `Train = 5589.9 ms` (`1.00×`)
- **Rank-4 SVD + GRU:** `Energy = 76.5%`, `MAE = 0.231 Gbps`, `Train = 230.9 ms` (**`24.21×` speedup**)
- **Rank-8 SVD + GRU:** `Energy = 78.5%`, `MAE = 0.246 Gbps`, `Train = 204.3 ms` (**`27.36×` speedup**)

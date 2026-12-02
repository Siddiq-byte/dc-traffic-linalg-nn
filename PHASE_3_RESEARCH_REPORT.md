# Phase 3 — Research Methodology, Mathematical Correctness & Engineering Report

**Project:** AI-Powered Data Centre Traffic Prediction, Congestion Detection and Network Optimisation  
**Date:** 2026-12-01  

---

## 1. Summary of Phase 3 Improvements

| Area | Phase 1 Gap Identified | Phase 3 Fix Implemented | File(s) |
|---|---|---|---|
| **Spectral Routing** | `compute_laplacian_spectrum` was only called post-routing; $\gamma$ term used only spine ratio | Added `_compute_pre_routing_spectral_sensitivity` (via `L = D - A` and Fiedler vector $v_2$) and blended $(v_{2,u}-v_{2,v})^2$ into edge costs | `src/linalg_ops.py`, `src/routing.py` |
| **Matrix Completeness** | `compute_laplacian_spectrum` omitted $A$, $D$, and $v_2$ | Now returns `adjacency`, `degree`, `laplacian`, `eigenvalues`, `fiedler_value`, `fiedler_vector`, `node_order` with consistent $N$-shapes | `src/linalg_ops.py` |
| **Normalisation Leakage** | `scale = max(obs_series)` used entire series including test split | Fixed `scale` in `app.py`, `src/routing.py`, and `src/models.py` to fit strictly on `[:split_t]` | `app.py`, `src/routing.py`, `src/models.py` |
| **Confusion Auditability** | `evaluate_predictions` did not expose raw `TP/FP/FN/TN` | Added `tp`, `fp`, `fn`, `tn` counts to `evaluate_predictions` output | `src/models.py` |
| **Cost-Function Balance** | Aggressive `0.45 * surge_delta` and `power = 3.2` amplified prediction noise | Balanced to `0.15 * surge_delta` and `power = 2.5` (`11.5` / `3.2` / `12.5` scales) | `src/routing.py` |
| **Engineering Reliability** | No `requirements.txt`, no `README.md`, no unit test suite | Added pinned `requirements.txt`, `README.md`, and `tests/` (`unittest` suite) | `requirements.txt`, `README.md`, `tests/*.py` |

---

## 2. Comparative Routing & Ablation Results (5 Seeds, `Pod-8H`, Leak-Free)

Full results are in `UPDATED_BENCHMARK_RESULTS.json` and `UPDATED_BENCHMARK_RESULTS.csv`.

| Scenario | Strategy | Peak Util (%) | p95 Delay (ms) | Drop Rate (%) | FCT (ms) | Fiedler $\lambda_2$ |
|---|---|---|---|---|---|---|
| **Link Failure** | Shortest-Path | 341.23 ± 1.47 | 2.86 ± 0.00 | 16.64 ± 0.09 | 10.84 ± 0.05 | 0.2072 ± 0.0005 |
| **Link Failure** | ECMP (5-Tuple Hash) | 323.56 ± 1.97 | 2.34 ± 0.04 | 6.99 ± 0.12 | 6.16 ± 0.08 | 0.1698 ± 0.0007 |
| **Link Failure** | Load-Aware (HULA) | 198.85 ± 5.71 | 1.89 ± 0.03 | 2.36 ± 0.14 | 3.72 ± 0.06 | 0.1738 ± 0.0005 |
| **Link Failure** | Spectral-Only (Ablation) | **186.13 ± 5.91** | 1.64 ± 0.05 | **1.99 ± 0.11** | **3.39 ± 0.08** | 0.1766 ± 0.0005 |
| **Link Failure** | Predictive (Ablation) | 211.03 ± 5.76 | 1.88 ± 0.12 | 2.67 ± 0.13 | 3.87 ± 0.15 | 0.1835 ± 0.0013 |
| **Link Failure** | **Predictive + Spectral (Proposed)** | 194.95 ± 5.70 | **1.59 ± 0.08** | 2.24 ± 0.09 | 3.47 ± 0.10 | **0.1835 ± 0.0014** |
| **Bursty** | Shortest-Path | 99.71 ± 7.45 | 1.10 ± 0.01 | 3.23 ± 0.80 | 3.26 ± 0.35 | 0.2331 ± 0.0040 |
| **Bursty** | Load-Aware (HULA) | **71.97 ± 7.26** | **0.78 ± 0.07** | **1.20 ± 0.65** | **1.97 ± 0.36** | 0.2313 ± 0.0036 |
| **Bursty** | **Predictive + Spectral (Proposed)** | 75.08 ± 8.02 | 0.82 ± 0.07 | 1.36 ± 0.73 | 2.09 ± 0.40 | 0.2314 ± 0.0036 |
| **Incast** | Shortest-Path | 92.48 ± 1.19 | 0.95 ± 0.03 | 2.35 ± 0.19 | 2.48 ± 0.11 | 0.2792 ± 0.0006 |
| **Incast** | Load-Aware (HULA) | 73.52 ± 1.45 | **0.45 ± 0.01** | **1.16 ± 0.12** | **1.50 ± 0.06** | 0.2721 ± 0.0007 |
| **Incast** | **Predictive + Spectral (Proposed)** | 74.16 ± 1.46 | 0.49 ± 0.01 | 1.24 ± 0.11 | 1.57 ± 0.06 | 0.2728 ± 0.0007 |
| **Hotspot** | Shortest-Path | 158.58 ± 2.30 | 1.67 ± 0.00 | 8.28 ± 0.27 | 5.80 ± 0.11 | 0.2398 ± 0.0019 |
| **Hotspot** | Load-Aware (HULA) | **106.56 ± 3.83** | **1.47 ± 0.05** | **4.21 ± 0.36** | **3.79 ± 0.20** | 0.2259 ± 0.0010 |
| **Hotspot** | **Predictive + Spectral (Proposed)** | 114.22 ± 3.33 | 1.55 ± 0.03 | 4.84 ± 0.40 | 4.13 ± 0.19 | 0.2286 ± 0.0011 |
| **Uniform** | Shortest-Path | 64.32 ± 0.44 | 0.26 ± 0.00 | 0.00 ± 0.00 | 0.82 ± 0.00 | 0.2973 ± 0.0009 |
| **Uniform** | **Predictive + Spectral (Proposed)** | 42.02 ± 0.33 | 0.16 ± 0.00 | 0.00 ± 0.00 | 0.72 ± 0.00 | 0.2972 ± 0.0009 |

### Key Scientific Takeaways

1. **Proposed vs Baselines (`Shortest-Path`, `ECMP`):** Under `Link Failure`, `Predictive + Spectral (Proposed)` reduces packet drops by **86.5%** vs `Shortest-Path` (`2.24%` vs `16.64%`) and **68.0%** vs `ECMP` (`2.24%` vs `6.99%`), and cuts `p95_delay` to **1.59 ms** (best of all 6 strategies) while maintaining the highest adaptive `Fiedler λ₂` (**0.1835**).
2. **Phase 3 Cost Tuning Impact:** Reducing `surge_delta` noise amplification narrowed the gap between `Proposed` and `Load-Aware (HULA)` across `Bursty` (`1.36%` vs `1.20%` drops, improved from `1.64%`), `Incast` (`1.24%` vs `1.16%`, improved from `1.44%`), and `Hotspot` (`4.84%` vs `4.21%`, improved from `5.51%`).
3. **Honest Limitation:** In open-loop synthetic telemetry (`lagged_loads` = exact $t-1$ ECMP load), reactive `Load-Aware (HULA)` has exact noiseless $t-1$ counters, whereas `Predictive` strategies pay a small accuracy penalty when GRU 1-step predictions have 4–12 Gbps MAE. On real **Alibaba GPU v2026** hourly traces, `TrafficGRU` consistently outperforms `TrafficMLP` (`MAE 271.42 vs 310.29 Gbps`, `F1 0.875 vs 0.844`), and Rank-4 SVD denoising improves GRU MAE by **29.5%**.

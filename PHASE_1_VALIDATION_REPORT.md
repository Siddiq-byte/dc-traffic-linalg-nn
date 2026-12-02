# Phase 1 — Codebase Verification, Execution & Research Baseline Report

**Project:** AI-Powered Data Centre Traffic Prediction, Congestion Detection and Network Optimisation  
**Repository:** `d:\V\dc-traffic-linalg-nn`  
**Base Commit:** `9981342` (`Data centre traffic prediction and spectral routing simulation`)  
**Validation Date:** 2026-12-01  

> **Scope & Restrictions:** No existing application source files (`app.py`, `src/*.py`) were modified during Phase 1. All validation checks, benchmarks, and live server probes were executed against the unmodified codebase.

---

## 1. Repository & Environment Inspection

- **Git Status:** Clean working tree on branch `main` (up to date with `origin/main`), with only the untracked `data/` directory containing the downloaded Alibaba `cluster-trace-gpu-v2026` trace datasets.
- **Source Files:**
  - `app.py` (610 lines) — Streamlit UI, caching orchestrator (`build_live_sdn_bundle`, `cached_multiseed_study`, `cached_scale_svd_study`), 4 evaluation/export tabs, and HTML5 canvas embedding.
  - `src/topology.py` (340 lines) — Leaf-Spine Clos fabric presets (`Pod-8H`, `Cluster-32H`, `Clos-64H`), impairment injection, ECMP shortest-path caching, and synthetic OD traffic tensor generator.
  - `src/models.py` (412 lines) — `TrafficMLP`, `TrafficGRU`, `PeakWeightedMSELoss`, sliding-window dataset builder, threshold calibration, evaluation metrics, and SVD compression benchmark.
  - `src/linalg_ops.py` (143 lines) — Symmetrised Graph Laplacian $L = D - A$, Fiedler $\lambda_2$ computation, rank-$k$ SVD analysis, and 3-class link congestion classifier.
  - `src/routing.py` (513 lines) — 6 routing strategies, QoS metrics, OpenFlow 1.3 `OFPGT_SELECT` WCMP export, and 5-seed statistical benchmark + 2×2 ablation matrix.
  - `src/sim_frontend.py` (1,802 lines) — Self-contained 60 FPS HTML5 Canvas simulation, live oscilloscope, SVD/Laplacian telemetry, and chaos/fault controls.
- **Runtime & Installed Dependencies (Python 3.13.12):**
  - `streamlit == 1.55.0`
  - `torch == 2.15.0+cpu`
  - `numpy == 2.4.3`
  - `networkx == 3.7`
  - `plotly == 6.7.0`
  - `pandas == 2.3.3`
- **Missing Repository Artefacts:**
  - No `requirements.txt` or `pyproject.toml`.
  - No `README.md` or architectural documentation.
  - No formal `tests/` suite (`pytest`); only `__main__` self-test blocks in `src/topology.py`, `src/linalg_ops.py`, `src/models.py`, and `src/routing.py`.

---

## 2. Application Execution & Live Verification

- **Execution Command:**
  ```powershell
  Set-Location "d:\V\dc-traffic-linalg-nn"
  streamlit run app.py --server.headless true --server.port 8501
  ```
- **Local URL:** `http://localhost:8501`
- **HTTP Health Verification:**
  - `GET http://localhost:8501/_stcore/health` → `200 OK` (`ok`)
  - `GET http://localhost:8501/` → `200 OK`
- **Browser UI / Console Verification Status:**
  - **Unverified in live Chrome DOM:** Automated Chrome DevTools connection failed because Chrome was not running with remote debugging (`DevToolsActivePort` ENOENT). Therefore, client-side JavaScript console logs, canvas click/hover DOM state transitions, and interactive tab clicks in a live browser session remain **unverified** by automated browser tooling and should be spot-checked manually at `http://localhost:8501`.
- **Measured Execution & Compute Timings (CPU, Python 3.13):**
  - `python -m src.topology` + `python -m src.linalg_ops`: `< 2s`
  - `python -m src.models` (Pod-8H MLP/GRU + Clos-64H SVD): `23.13s`
  - `python -m src.routing` (5-seed `Link Failure` benchmark): `20.90s`
  - Full 5-scenario × 5-seed × 6-strategy + GRU/MLP baseline (`BASELINE_RESULTS`): `60.64s` total (`10.20s`–`16.18s` per scenario).

---

## 3. Mathematical Validation (`src/linalg_ops.py` & Callers)

All 5 mathematical validation tests passed on the unmodified code:

| Check | Result | Measured Evidence |
|---|---|---|
| Laplacian symmetry & $L\mathbf{1} = \mathbf{0}$ | ✅ Pass | `sym_err = 0.00e+00`, `row_sum_err = 0.00e+00`, $\lambda_1 = -6.08 \times 10^{-16}$, $\lambda_2 = 0.4384$ (Pod-8H unweighted) |
| Disconnected graph Fiedler $\lambda_2$ | ✅ Pass | Removing all edges of `H-0` yields `fiedler_value = 0.0` via `nx.is_connected(UG)` guard |
| Weighted Laplacian scaling | ✅ Pass | Uniform `residual_weight = 0.25` scales $\lambda_2$ from `0.4384` to `0.1096` (`ratio = 0.2500`) |
| SVD full-rank energy & reconstruction | ✅ Pass | Full-rank `top_k_energy_pct = 100.000000%`, `recon_rmse = 1.83e-14`; Rank-3 on `Bursty`: `94.53%` energy, `RMSE = 1.0517` |
| 3-class congestion boundaries | ✅ Pass | `[10, 55, 80, 120] / 100.0` → `['Low', 'Medium', 'High', 'High']` |

### Critical Mathematical Findings

1. **Spectral $\lambda_2$ Does NOT Influence Routing Decisions (Research Methodology Gap):**
   - In `src/routing.py` (`route_od_with_strategy`, lines 178–268), `compute_laplacian_spectrum()` is called **only after** routing has already been computed (lines 260–267), solely as a post-hoc evaluation metric.
   - Inside `_edge_cost()` (lines 123–144), the term multiplied by $\gamma$ (`gamma * (spine_util_ratio ** 2) * 15.0`) is a **heuristic spine-utilisation ratio** ($\bar{U}_{\text{spine}} / \max_s \bar{U}_s$), **not** the Graph Laplacian Fiedler value $\lambda_2$ or its edge sensitivity $\partial \lambda_2 / \partial w_e = (v_{2,u} - v_{2,v})^2$.
   - *Recommendation (for Phase 2+):* Either incorporate true Fiedler-vector sensitivity $(v_{2,u} - v_{2,v})^2$ / algebraic connectivity regularisation into edge cost computation, or explicitly document the current $\gamma$ term as a spine-load-balance proxy.
2. **Paradoxical $\lambda_2$ Under `Shortest-Path`:**
   - In `Link Failure` (`BASELINE_RESULTS.csv`), `Shortest-Path` records the **highest** $\lambda_2 = 0.2061 \pm 0.0004$ vs `Proposed` $\lambda_2 = 0.1869 \pm 0.0014$, even though `Shortest-Path` suffers `16.72%` packet drops vs `2.16%`.
   - *Reason:* `Shortest-Path` leaves `SPN-1` links completely idle (`residual_weight = 1.0`), keeping one half of the bipartite leaf-spine graph maximally weighted, while saturating `SPN-0` (`residual_weight = 0.04`).
3. **Disconnected Return Shape:**
   - When `UG` is disconnected, `compute_laplacian_spectrum` returns `eigenvalues: np.array([0.0])` (length 1) rather than an $N$-element array; `app.py` (line 162) handles this safely via bounds checking.

---

## 4. Machine Learning Validation (`src/models.py` & Callers)

All structural ML checks passed:
- `make_window_dataset` (`lookback=12, horizon=1`): exact shape `(38, 12, 4)` and target alignment `y[0] == series[12]`.
- `PeakWeightedMSELoss` (`high_thresh=0.58, peak_weight=3.5, under_pred_mult=1.65`): verified `l_under = 0.057750`, `l_over = 0.035000`, exact ratio `1.6500`.

### Critical ML & Data Leakage Findings

1. **Test-Set Normalisation Leakage (`scale`):**
   - In `app.py` (line 219), `src/routing.py` (`run_multiseed_benchmark`, line 378), and `src/models.py` (`__main__`, line 358), the normalisation constant `scale = max(float(np.max(obs_series)), 1.0)` is computed over the **entire** time series (including the held-out test split).
   - *Contrast:* `benchmark_svd_compression()` (`src/models.py`, lines 255 & 289–291) **correctly** computes `scale_full`, `mean_vec`, and SVD basis `Vt` strictly on `[:split_step]` (training split only).
   - *Recommendation:* Compute `scale` strictly on the training slice `obs_series[:lookback + split]` in `app.py` and `routing.py`.
2. **In-Sample Predictions Used in `app.py` Live Canvas:**
   - In `app.py` (lines 251–259), `route_model_res["model"]` runs inference on all `X` (80% of which are training windows), and `start_step = 45` starts inside the training region. By contrast, `run_multiseed_benchmark` (`src/routing.py`, line 396) properly evaluates routing strictly on `X[split:]` (`test_start_t = lookback + split`).
3. **Why `Load-Aware (HULA)` Outperforms `Predictive` on `Bursty` / `Incast` / `Hotspot`:**
   - Across `Bursty`, `Incast`, and `Hotspot`, the GRU forecaster's prediction error (`MAE` `4.54`–`12.75` Gbps) combined with the aggressive `0.45 * surge_delta` and `power = 3.2` in `_edge_cost` causes `Predictive + Spectral` to slightly over-steer compared to `Load-Aware (HULA)` (which uses exact `t-1` ECMP load with `power = 1.8`).
   - Additionally, `Uniform` traffic never reaches the `75.0` Gbps congestion threshold, resulting in `f1_mean = 0.0` for binary High-Congestion F1.

---

## 5. Routing Validation (`src/routing.py`)

- **Decision-Time Information:** `run_multiseed_benchmark` passes `lagged_loads = obs_series[t-1]` and `predicted_loads = test_preds[offset]` (predicted from `[t-lookback, ..., t-1]`). No future traffic `T[t]` is leaked into edge cost computation.
- **Open-Loop Telemetry Approximation:** `obs_series` is precomputed using `"ecmp_hash"` (`routing.py` line 372). Thus, `lagged_loads` reflects what ECMP *would* have produced at `t-1` rather than closed-loop feedback from the adaptive strategy's own `t-1` routing decision.
- **Failed-Link Handling (`Link Failure`):** `apply_scenario_impairments` reduces `capacity` of affected `TOR↔SPN-0` links to `28%` (`28.0` Gbps). `Shortest-Path` and `ECMP` ignore link capacity and suffer `16.72%` and `7.05%` drop rates, whereas adaptive strategies shift WCMP weights to `SPN-1` and cut drops to `1.73%–2.91%`.
- **Client-Side Canvas Physics (`src/sim_frontend.py`):** Interactive link cuts and chaos storms in the browser recalculate routing splits in JavaScript (`computeLiveState`) for 60 FPS visual responsiveness rather than calling the Python backend.

---

## 6. Statistical Baseline Summary (5 Seeds: `42, 101, 202, 303, 404`, `Pod-8H`, `timesteps=160`)

Full per-seed and aggregated results are saved in `BASELINE_RESULTS.json` and `BASELINE_RESULTS.csv`.

### Routing Performance (Mean ± 95% CI)

| Scenario | Strategy | Peak Util (%) | p95 Delay (ms) | Drop Rate (%) | FCT (ms) | Throughput (Gbps) | Fiedler $\lambda_2$ |
|---|---|---|---|---|---|---|---|
| **Link Failure** | Shortest-Path | 343.29 ± 1.25 | 2.86 ± 0.00 | 16.72 ± 0.10 | 10.90 ± 0.05 | 1314.6 ± 4.5 | 0.2061 ± 0.0004 |
| **Link Failure** | ECMP (5-Tuple Hash) | 324.91 ± 1.98 | 2.35 ± 0.04 | 7.05 ± 0.12 | 6.22 ± 0.08 | 1472.7 ± 5.8 | 0.1689 ± 0.0007 |
| **Link Failure** | Load-Aware (HULA) | 200.62 ± 5.82 | 1.91 ± 0.04 | 2.40 ± 0.13 | 3.77 ± 0.06 | 1551.3 ± 5.6 | 0.1724 ± 0.0002 |
| **Link Failure** | Spectral-Only (Ablation) | **171.13 ± 5.96** | 1.63 ± 0.05 | **1.73 ± 0.09** | **3.29 ± 0.07** | **1561.1 ± 5.6** | 0.1752 ± 0.0007 |
| **Link Failure** | Predictive (Ablation) | 219.86 ± 5.35 | 1.87 ± 0.14 | 2.91 ± 0.10 | 3.99 ± 0.15 | 1541.8 ± 5.5 | 0.1859 ± 0.0013 |
| **Link Failure** | Predictive + Spectral (Proposed) | 184.33 ± 5.67 | **1.53 ± 0.06** | 2.16 ± 0.07 | 3.42 ± 0.06 | 1552.5 ± 5.6 | **0.1869 ± 0.0014** |
| **Bursty** | Shortest-Path | 101.90 ± 7.83 | 1.15 ± 0.01 | 3.40 ± 0.84 | 3.39 ± 0.37 | 1267.3 ± 4.1 | 0.2291 ± 0.0041 |
| **Bursty** | Load-Aware (HULA) | **73.82 ± 7.61** | **0.81 ± 0.07** | **1.27 ± 0.68** | **2.04 ± 0.38** | **1308.6 ± 6.2** | 0.2272 ± 0.0037 |
| **Bursty** | Predictive + Spectral (Proposed) | 80.34 ± 9.42 | 0.89 ± 0.06 | 1.64 ± 0.89 | 2.29 ± 0.46 | 1301.1 ± 4.6 | 0.2274 ± 0.0037 |
| **Incast** | Shortest-Path | 94.29 ± 1.31 | 0.99 ± 0.03 | 2.47 ± 0.20 | 2.57 ± 0.11 | 1123.4 ± 3.7 | 0.2776 ± 0.0006 |
| **Incast** | Load-Aware (HULA) | 75.45 ± 1.56 | **0.47 ± 0.01** | **1.22 ± 0.12** | **1.55 ± 0.06** | **1143.1 ± 4.4** | 0.2701 ± 0.0008 |
| **Incast** | Predictive + Spectral (Proposed) | 77.03 ± 1.61 | 0.59 ± 0.05 | 1.44 ± 0.12 | 1.74 ± 0.06 | 1139.5 ± 4.2 | 0.2718 ± 0.0008 |
| **Hotspot** | Shortest-Path | 156.49 ± 2.33 | 1.61 ± 0.00 | 8.24 ± 0.27 | 5.72 ± 0.11 | 1280.8 ± 4.2 | 0.2417 ± 0.0020 |
| **Hotspot** | Load-Aware (HULA) | **104.94 ± 3.92** | **1.43 ± 0.06** | **4.19 ± 0.37** | **3.75 ± 0.21** | **1357.7 ± 6.6** | 0.2282 ± 0.0009 |
| **Hotspot** | Predictive + Spectral (Proposed) | 119.93 ± 3.69 | 1.55 ± 0.01 | 5.51 ± 0.45 | 4.41 ± 0.20 | 1332.4 ± 6.0 | 0.2334 ± 0.0011 |
| **Uniform** | Shortest-Path | 64.64 ± 0.38 | 0.27 ± 0.00 | 0.00 ± 0.00 | 0.82 ± 0.00 | 1026.7 ± 4.6 | 0.2966 ± 0.0008 |
| **Uniform** | Spectral-Only (Ablation) | **40.83 ± 0.17** | **0.16 ± 0.00** | 0.00 ± 0.00 | **0.72 ± 0.00** | 1026.7 ± 4.6 | 0.2966 ± 0.0008 |
| **Uniform** | Predictive + Spectral (Proposed) | 43.50 ± 0.38 | 0.17 ± 0.00 | 0.00 ± 0.00 | 0.72 ± 0.00 | 1026.7 ± 4.6 | 0.2966 ± 0.0008 |

### ML Forecasting & Early Congestion Detection (5-Seed Mean ± 95% CI)

| Scenario | Model | MAE (Gbps) | RMSE (Gbps) | MAPE (%) | High-Cong F1 | 3-Class Macro-F1 |
|---|---|---|---|---|---|---|
| Link Failure | GRU | **7.78 ± 0.13** | **10.88 ± 0.19** | 41.3 ± 2.7 | **0.892 ± 0.006** | **0.744 ± 0.014** |
| Link Failure | MLP | 9.43 ± 0.38 | 12.86 ± 0.51 | **39.8 ± 4.0** | 0.803 ± 0.021 | 0.661 ± 0.024 |
| Bursty | GRU | **12.75 ± 0.87** | **18.93 ± 1.16** | **66.5 ± 11.1** | 0.506 ± 0.089 | **0.602 ± 0.030** |
| Bursty | MLP | 14.68 ± 1.70 | 21.77 ± 2.53 | 76.7 ± 9.5 | **0.584 ± 0.055** | 0.595 ± 0.048 |
| Incast | GRU | **4.54 ± 0.23** | **7.42 ± 0.41** | **27.7 ± 3.2** | **0.897 ± 0.010** | **0.820 ± 0.019** |
| Incast | MLP | 5.99 ± 0.47 | 9.72 ± 0.80 | 48.8 ± 4.7 | 0.837 ± 0.030 | 0.749 ± 0.016 |
| Hotspot | GRU | **7.05 ± 0.49** | **12.51 ± 1.03** | **40.3 ± 2.7** | **0.853 ± 0.038** | **0.822 ± 0.016** |
| Hotspot | MLP | 8.85 ± 0.50 | 14.66 ± 0.64 | 58.9 ± 6.3 | 0.790 ± 0.038 | 0.801 ± 0.022 |
| Uniform | GRU | **2.45 ± 0.08** | **3.27 ± 0.10** | 14.4 ± 0.9 | 0.000 ± 0.000 | 0.594 ± 0.006 |
| Uniform | MLP | 2.51 ± 0.10 | 3.38 ± 0.12 | **13.5 ± 0.9** | 0.000 ± 0.000 | — |

---

## 7. Recommended Corrections for Phase 2

1. **Fix normalisation leakage:** Compute `scale` strictly on `obs_series[:lookback + split]` in `app.py` and `src/routing.py`.
2. **True spectral routing integration:** Incorporate Fiedler-vector sensitivity $(v_{2,u} - v_{2,v})^2$ or $\lambda_2$-aware path scoring into `_edge_cost` so spectral analysis genuinely drives routing decisions.
3. **Closed-loop telemetry:** Feed the active strategy's own `t-1` edge loads (rather than ECMP's `t-1` loads) into `lagged_loads` and the forecaster's rolling buffer during routing evaluation.
4. **Integrate Alibaba `cluster-trace-gpu-v2026` real traces:** Wire `data/asi_opensource_network_hourly/` and `data/asi_opensource_server_hourly/` into a dedicated trace loader to validate forecasting, SVD, and routing on real production data.
5. **Add `requirements.txt` and `tests/`:** Pin dependencies and convert the Phase 1 checks into a repeatable `pytest` suite.

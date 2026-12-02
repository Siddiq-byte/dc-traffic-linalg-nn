# Phase 1 — Test & Execution Results

**Date:** 2026-12-01  
**Environment:** Windows, Python `3.13.12`, PyTorch `2.15.0+cpu`, Streamlit `1.55.0`, NetworkX `3.7`, NumPy `2.4.3`, Plotly `6.7.0`, Pandas `2.3.3`  

---

## 1. Module Self-Tests

| Command | Status | Duration | Key Observed Output |
|---|---|---|---|
| `python -m src.topology` | ✅ Pass (exit 0) | `< 1s` | `Pod-8H` (14 nodes, 32 edges, peak 143.0 Gbps), `Cluster-32H` (44 nodes, 128 edges, peak 128.1 Gbps), `Clos-64H` (88 nodes, 384 edges, peak 145.7 Gbps) |
| `python -m src.linalg_ops` | ✅ Pass (exit 0) | `< 1s` | `Fiedler lambda_2: 0.3127 \| SVD top-3 energy %: 94.5 \| SVD RMSE: 1.01 \| States (Low/Med/High): 32 0 0` |
| `python -m src.models` | ✅ Pass (exit 0) | `23.13s` | MLP MAE `12.07 Gbps` (`F1=0.56`, `6531ms`); GRU MAE `9.73 Gbps` (`F1=0.56`, `Macro-F1=0.67`, `1353ms`); 64-host Rank-4 SVD+GRU `2.23×` speedup, Rank-8 `2.78×` speedup |
| `python -m src.routing` | ✅ Pass (exit 0) | `20.90s` | 5-seed `Link Failure` benchmark: Shortest-Path Drop `16.72 ± 0.10%`, ECMP `7.05 ± 0.12%`, HULA `2.40 ± 0.13%`, Spectral-Only `1.73 ± 0.09%`, Predictive `2.94 ± 0.10%`, Proposed `2.18 ± 0.07%` |

---

## 2. Mathematical & ML Verification Checks

Executed via `run_phase1_baseline.py` (`7/7` passed):

| Check | Status | Measured Result |
|---|---|---|
| Laplacian symmetry & $L\mathbf{1}=\mathbf{0}$ (`Pod-8H`) | ✅ Pass | `sym_err = 0.00e+00`, `row_sum_err = 0.00e+00`, $\lambda_1 = -6.08 \times 10^{-16}$, $\lambda_2 = 0.4384$ |
| Disconnected graph Fiedler $\lambda_2 == 0.0$ | ✅ Pass | `fiedler_value = 0.0` when `H-0` is isolated |
| Weighted Laplacian scaling ($w = 0.25$) | ✅ Pass | `unweighted_lam2 = 0.4384`, `weighted_lam2 = 0.1096`, `ratio = 0.2500` |
| SVD full-rank energy & reconstruction | ✅ Pass | `full_energy = 100.000000%`, `full_rmse = 1.83e-14`; Rank-3 (`Bursty`): `94.53%`, `RMSE = 1.0517` |
| Congestion state classification boundaries | ✅ Pass | `states = ['Low', 'Medium', 'High', 'High']` for `[10, 55, 80, 120] / 100.0` |
| `make_window_dataset` shapes & alignment | ✅ Pass | `X = (38, 12, 4)`, `y = (38, 4)` |
| `PeakWeightedMSELoss` under-prediction asymmetry | ✅ Pass | `l_under = 0.057750`, `l_over = 0.035000`, exact `ratio = 1.6500` |

---

## 3. Hyperscale Clos-64H SVD Benchmark (`Link Failure`, 4,096 OD Flows)

Executed standalone in `6.51s`:

| Mode | Rank $k$ | Energy (%) | SVD Recon RMSE | Forecast MAE (Gbps) | Forecast RMSE (Gbps) | Train (ms) | Infer (ms) | Speedup |
|---|---|---|---|---|---|---|---|---|
| Full Matrix (4096 flows) | 4096 | 100.0 | 0.000 | 0.612 | 0.833 | 5589.9 | 5.33 | 1.00× |
| Rank-2 SVD + GRU | 2 | 75.5 | 0.168 | 0.229 | 0.350 | 238.5 | 2.23 | 23.44× |
| Rank-4 SVD + GRU | 4 | 76.5 | 0.168 | 0.231 | 0.358 | 230.9 | 2.28 | 24.21× |
| Rank-8 SVD + GRU | 8 | 78.5 | 0.168 | 0.246 | 0.351 | 204.3 | 1.65 | 27.36× |

---

## 4. Full 5-Scenario × 5-Seed Baseline Execution

- **Total execution time:** `60.64s`
- **Per-scenario timings:** `Link Failure`: `16.18s`, `Bursty`: `10.20s`, `Incast`: `12.81s`, `Hotspot`: `10.96s`, `Uniform`: `10.46s`.
- **Artifacts generated:** `BASELINE_RESULTS.json` and `BASELINE_RESULTS.csv`.

---

## 5. Live Streamlit Application Verification

- **Server command:** `streamlit run app.py --server.headless true --server.port 8501`
- **Health check (`GET http://localhost:8501/_stcore/health`):** `200 OK` (`ok`)
- **Root page (`GET http://localhost:8501/`):** `200 OK`
- **Live Chrome DOM / JS console check:** **Unverified** — Chrome remote debugging (`DevToolsActivePort`) was unavailable in this environment.

# Phase 2 — Dataset Integration Test Results

**Date:** 2026-12-01  
**Test Suite:** `tests/test_alibaba_integration.py`  

---

## 1. Automated Unit & Integration Tests (`4/4` Passed)

Command: `python tests/test_alibaba_integration.py` (`32.935s`, exit code `0`):

| Test Case | Status | What Was Verified |
|---|---|---|
| `test_missing_directory_handled_gracefully` | ✅ Pass | `is_alibaba_trace_available()` returns `(False, "Missing directory: ...")` without raising |
| `test_preprocessing_no_leakage_and_unit_conversion` | ✅ Pass | Synthetic adversarial test where entity `cA` spikes only in test split: confirms `cB` is selected, `train_scale == 5.0 * 8.589934592`, and `validate_preprocessed_series` passes |
| `test_real_alibaba_asw_aggregation` | ✅ Pass | Full end-to-end load + preprocess + GRU/MLP + SVD on `asw_rx_tx` (`168` timesteps, `30` features, `passed=True`) |
| `test_synthetic_pipeline_preserved` | ✅ Pass | `build_dc_fabric("Pod-8H")` (14 nodes) and `generate_od_traffic_matrix` `(40, 8, 8)` remain intact |

---

## 2. Real-World Cluster-Level Benchmark (`cluster_rx_tx`, 15 Clusters × 2 = 30 Features)

Executed via `run_alibaba_forecast_and_svd(aggregation='cluster_rx_tx', top_k_entities=15, epochs=20, svd_rank=3)` (`47.21s` end-to-end):

| Model | MAE (Gbps) | RMSE (Gbps) | High-Spike F1 (≥3559 Gbps) | 3-Class Macro-F1 |
|---|---|---|---|---|
| **GRU (Primary)** | **271.42** | **446.15** | **0.875** (`P=0.835, R=0.919`) | **0.840** |
| **MLP (Baseline)** | 310.29 | 518.19 | 0.844 (`P=0.795, R=0.899`) | 0.816 |

### Real-Trace SVD Compression (`benchmark_svd_compression`, 30 Cluster Rx/Tx Features)

| Mode | Energy (%) | SVD Recon RMSE | Forecast MAE (Gbps) | Forecast RMSE (Gbps) |
|---|---|---|---|---|
| Full Matrix (30 features) | 100.0 | 0.00 | 347.284 | 519.404 |
| Rank-2 SVD + GRU | 89.7 | 295.27 | 257.171 | 408.868 |
| Rank-4 SVD + GRU | 94.5 | 262.27 | **244.791** | **391.676** |
| Rank-8 SVD + GRU | 99.0 | 163.31 | 255.367 | 408.193 |

---

## 3. Application Compilation & Live Server Check

- `python -m py_compile app.py src/data/*.py`: ✅ Exit code `0`
- `GET http://localhost:8501/_stcore/health`: ✅ `200 OK` (`ok`)
- `GET http://localhost:8501/`: ✅ `200 OK`

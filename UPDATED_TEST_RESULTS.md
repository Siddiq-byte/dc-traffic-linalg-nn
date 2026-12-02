# Phase 3 — Updated Test & Verification Results

**Date:** 2026-12-01  
**Command:** `python -m unittest discover -s tests -v`  
**Result:** **11/11 tests passed** in `27.965s` (exit code `0`)  

---

## 1. Automated Unit & Integration Test Suite (`tests/`)

| Test | File | Status |
|---|---|---|
| `test_missing_directory_handled_gracefully` | `tests/test_alibaba_integration.py` | ✅ Pass |
| `test_preprocessing_no_leakage_and_unit_conversion` | `tests/test_alibaba_integration.py` | ✅ Pass |
| `test_real_alibaba_asw_aggregation` | `tests/test_alibaba_integration.py` | ✅ Pass |
| `test_synthetic_pipeline_preserved` | `tests/test_alibaba_integration.py` | ✅ Pass |
| `test_congestion_classification_and_confusion_counts` | `tests/test_math_and_ml.py` | ✅ Pass |
| `test_disconnected_graph_spectral_outputs` | `tests/test_math_and_ml.py` | ✅ Pass |
| `test_laplacian_matrices_and_fiedler_vector` | `tests/test_math_and_ml.py` | ✅ Pass |
| `test_peak_weighted_loss_and_models` | `tests/test_math_and_ml.py` | ✅ Pass |
| `test_svd_reconstruction_and_energy` | `tests/test_math_and_ml.py` | ✅ Pass |
| `test_all_strategies_feasible_and_spectral_sensitivity_active` | `tests/test_routing_and_leakage.py` | ✅ Pass |
| `test_openflow_wcmp_export_structure` | `tests/test_routing_and_leakage.py` | ✅ Pass |

---

## 2. Phase 3 Statistical Benchmark (`UPDATED_BENCHMARK_RESULTS.json` / `.csv`)

- **Configuration:** `Pod-8H`, `timesteps=160`, `lookback=10`, `epochs=18`, `alpha=0.55`, `beta=0.30`, `gamma=0.20`, seeds `(42, 101, 202, 303, 404)`, train-only scaling, pre-routing Fiedler sensitivity active.
- **Total execution time:** `67.12s` (`Link Failure`: `23.13s`, `Bursty`: `10.70s`, `Incast`: `10.44s`, `Hotspot`: `11.68s`, `Uniform`: `11.16s`).

---

## 3. Live Application Health

- `GET http://localhost:8501/_stcore/health` → `200 OK` (`ok`)
- `GET http://localhost:8501/` → `200 OK`

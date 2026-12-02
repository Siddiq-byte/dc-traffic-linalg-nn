# Final Project Report
## AI-Powered Data Centre Traffic Prediction, Congestion Detection and Network Optimisation

**Repository:** `d:\V\dc-traffic-linalg-nn`  
**Base Commit:** `9981342` (extended through Phases 1–5)  
**Date:** 2026-12-01  

---

## 1. Executive Summary

This project delivers an end-to-end, reproducible research software platform integrating **neural-network traffic forecasting (GRU & MLP)**, **calibrated early congestion detection**, **Graph Laplacian spectral analysis ($L = D - A$, Fiedler $\lambda_2$, and eigenvector sensitivity $v_2$)**, **Singular Value Decomposition (SVD)**, and **congestion-aware WCMP adaptive routing**, evaluated across both **synthetic Leaf-Spine Clos workloads** and **real-world Alibaba Cluster Trace GPU v2026** measurements.

### Summary of Completed Work Across Phases 1–5

- **Phase 1 (Verification & Baseline):** Audited the existing Streamlit + Python codebase, verified mathematical/ML properties (`7/7` checks), identified spectral-routing decoupling and normalisation leakage, and recorded 5-scenario × 5-seed baseline metrics (`BASELINE_RESULTS.json` / `.csv`).
- **Phase 2 (Alibaba Dataset Integration):** Investigated `alibaba/clusterdata`, downloaded and extracted `cluster-trace-gpu-v2026` (`asi_opensource_network_hourly`, `asi_opensource_server_hourly`, `asi_opensource_job_execution_summary`), built `src/data/` (`alibaba_loader.py`, `preprocessing.py`, `validation.py`, `dataset_adapter.py`) without fabricating OD pairs, and integrated a dedicated **Alibaba Cluster Trace** mode into `app.py`.
- **Phase 3 (Methodology & Engineering Strengthening):** Integrated pre-routing Fiedler-vector sensitivity $(v_{2,u} - v_{2,v})^2$ directly into `Spectral-Only` and `Predictive + Spectral` routing costs, fixed train-only normalisation in `app.py`, `src/routing.py`, and `src/models.py`, exposed confusion-matrix counts (`TP/FP/FN/TN`), added `requirements.txt`, `README.md`, and `tests/`, and re-ran the full 5-scenario × 5-seed benchmark (`UPDATED_BENCHMARK_RESULTS.json` / `.csv`).
- **Phase 4 (Visual Upgrade):** Upgraded `src/sim_frontend.py` (inline legend, primary/alternative path highlighting, per-link `%` labels) and `app.py` (dedicated **Linear Algebra Lab** with $A, D, L$ and SVD reconstruction heatmaps, **Math-to-Routing Pipeline**, **AI Prediction & Congestion Lab**, CSV export, and OpenFlow WCMP summary table).
- **Phase 5 (Integration & Handover):** Verified full test suite (`11/11` passed), live server (`http://localhost:8501`), and produced all final reports.

---

## 2. Acceptance Criteria Status

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Existing functionality preserved | ✅ Completed | 60 FPS canvas, 6 strategies, 5 scenarios, OpenFlow 1.3 export intact |
| 2 | Application runs reliably | ✅ Completed | `http://localhost:8501/_stcore/health` → `200 OK` |
| 3 | Linear Algebra calculations validated | ✅ Completed | $L=D-A$, symmetry, $v_2$, disconnected $\lambda_2=0$, SVD verified |
| 4 | GRU and MLP comparisons fair | ✅ Completed | Identical chronological splits, train-only scaling, reproducible seeds |
| 5 | Congestion detection works correctly | ✅ Completed | Train-calibrated threshold, `Low/Med/High`, `TP/FP/FN/TN` |
| 6 | Routing respects network constraints | ✅ Completed | Capacity-aware costs, degraded-link bypass, decision-time only |
| 7 | Proposed optimisation evaluated vs baselines | ✅ Completed | 6 strategies × 5 scenarios × 5 seeds with 95% CI |
| 8 | Research contributions supported by experiments | ✅ Completed | 2×2 ablation + honest reporting of HULA vs Proposed trade-offs |
| 9 | Alibaba data integrated where suitable | ✅ Completed | Real Rx/Tx forecasting & SVD (`5.39M` rows); no fabricated OD pairs |
| 10 | Synthetic and real-world results distinguished | ✅ Completed | Explicit mode selector and provenance banners in `app.py` |
| 11 | Visually coherent & professionally presented | ⚠️ Partially Verified | Backend/HTML verified (`200 OK`); automated Chrome DOM screenshots unavailable (`DevToolsActivePort` ENOENT) |
| 12 | Results reproducible | ✅ Completed | Fixed seeds, pinned `requirements.txt`, `tests/` suite |

---

## 3. Known Limitations

1. **No Real OD Pairs in Alibaba Trace:** `asi_opensource_network_hourly` records per-server Rx/Tx only; OD routing experiments remain synthetic.
2. **Open-Loop Synthetic Telemetry:** Synthetic routing benchmarks project `obs_series` under ECMP hash, so `lagged_loads` reflects ECMP $t-1$ counters rather than closed-loop per-strategy $t-1$ counters.
3. **Hard-Coded Pod-8H Canvas Geometry:** The interactive HTML5 canvas renders 8 hosts, 4 ToRs, and 2 spines; `Cluster-32H` and `Clos-64H` run on the Python SVD benchmark tab.
4. **Automated Browser Screenshots:** Headless Chrome DevTools was not enabled in this environment, so live browser DOM/canvas rendering was not captured via automated screenshots.

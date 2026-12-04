# Master Redesign Plan — Single-Screen Data Centre Intelligence System

## Phase 0 — Existing Application Audit & Preservation
- [x] Inspect `app.py`, `src/topology.py`, `src/models.py`, `src/linalg_ops.py`, `src/routing.py`, `src/sim_frontend.py`, `src/data/`, `src/forecasters/`, `src/inference/`, `src/training/`, and `artifacts/models/`.
- [x] Produce Feature Inventory, Dependency Map, and Preservation Checklist in `Phase0_Audit_Report.md`.
- [x] Verify clean `git status` before modifying files.

## Phase 1 — Single-Screen Information Architecture (Light Engineering Theme)
- [ ] Redesign `app.py` with warm white (`#F8FAFC` / `#FFFFFF`), light neutral grey surfaces (`#F1F5F9`), deep navy headings (`#0F172A`), professional blue primary actions (`#1D4ED8`), restrained cyan accents (`#0284C7`), green (`#15803D`), amber (`#B45309`), and red (`#DC2626`).
- [ ] Compact top Experiment Configuration bar: Dataset (`Alibaba Cluster Trace GPU v2026` default + `Synthetic Clos Fabric`), Topology (`Pod-8H`, `Cluster-32H`), Scenario (`Normal`, `Link Failure`, `Bursty`, `Incast`, `Hotspot`, `Uniform`), Forecaster status, and `Run Experiment` / `Pause` / `Resume` / `Reset` controls.
- [ ] Clear dataset provenance banner distinguishing Alibaba 7-day hourly server RX/TX trace from simulated topology/link-capacity assumptions.

## Phase 2 & 3 — Interactive Network Topology & Automatic Adaptive Routing
- [ ] Build `src/sim_engine.py` (cleanly separated from `app.py` presentation) to manage real `st.session_state` experiment state, NetworkX graph mutations (physical link failure/restoration), traffic intensity/spike/incast/hotspot injection, baseline (`ECMP` / `Shortest-Path`) vs. `Predictive + Spectral (Proposed)` comparison, real calculated routing decision justifications (`Original route -> Alternative route -> Reason -> Outcome`), and chronological Activity & Event Log.
- [ ] Redesign `src/sim_frontend.py` as a clean light-theme hybrid engineering schematic (Hosts, ToR Leaves, Spines, Data Centre Core) with subtle depth, directional packet animation driven by real simulation state, clear legend, and clickable link/node inspection.
- [ ] Wire link failure / restoration & node selection directly into real Python NetworkX graph recalculation (not visual-only color changes).

## Phase 4 & 5 — AI Prediction, Congestion Detection, 6 Essential Graphs & Contextual Linear Algebra
- [ ] Display AI Prediction & Congestion Detection panel (actual vs. predicted RX/TX, MAE/RMSE/WAPE/MAPE/R², inference time, parameter count, GRU/MLP vs. `.keras` TCN-GRU-MHA, confusion matrix & per-class precision/recall/F1/Macro-F1/Weighted-F1).
- [ ] Implement the 6 Essential Performance Graphs in a clean 2-column × 3-row layout with proper empty states before `Run Experiment`:
  1. Actual vs. Predicted Traffic (RX & TX)
  2. Link Utilisation Over Time (with capacity threshold)
  3. Congestion Over Time
  4. Throughput Comparison (Baseline vs. Proposed)
  5. Packet Drops and Latency (including p95 latency)
  6. Traffic Distribution Across Paths (before/after rerouting)
- [ ] Display Before-and-After Experimental Results (delta % & actual values).
- [ ] Add expandable **"Why did the system make this decision?"** contextual Linear Algebra section ($A, D, L = D - A$, eigenvalues, Fiedler $\lambda_2$, SVD $T = U\Sigma V^T$ + sparse residual).
- [ ] Place 5-seed benchmark, 2×2 ablation, baseline routing comparison, and OpenFlow 1.3 export inside **"Research Evaluation & Technical Analysis"** (explicitly triggered, not auto-run on startup).

## Phase 6 & 7 — Visual Polish & End-to-End Verification (Tests A–H)
- [ ] Run `py_compile`, `unittest` suite (`tests/`), and verify Tests A–H on live Streamlit server (`http://localhost:8501`).

# Phase 4 — Visual Upgrade & Research Platform Report

**Date:** 2026-12-01  
**Application:** AI-Powered Data Centre Traffic Prediction, Congestion Detection & Network Optimisation (`app.py`, `src/sim_frontend.py`)  

---

## 1. Visual & Functional Upgrades Implemented

### 1.1 Network Operations Canvas (`src/sim_frontend.py`)
- **Inline Network Legend:** Added a persistent legend bar on the canvas explaining `Nominal (<58%)`, `Medium (58–85%)`, `Critical (>85%)`, `★ Primary Spine`, and `✕ Faulted (28G)`.
- **Selected Primary vs Alternative Path Highlighting:** The lowest-cost spine path (`SPN-0` or `SPN-1`) is highlighted with an emerald outer halo (`rgba(52, 211, 153, 0.24)`), while non-primary alternative Leaf↔Spine links render with dashed strokes (`[8, 4]`) under adaptive WCMP strategies.
- **Per-Link Utilisation Labels:** Added live midpoint utilisation badges (`%`) on every active Leaf↔Spine optical cable so link load is readable at a glance without requiring hover.
- **Preserved Interactions:** All 60 FPS packet animations, click-to-cut/restore fibers, Incast/Hotspot/Random Cut/Restore buttons, live $\alpha/\beta/\gamma$ sliders, oscilloscope, SVD bar chart, Laplacian eigenvalue strip, and SDN console remain intact.

### 1.2 Dedicated Linear Algebra Laboratory (`📐 Linear Algebra Lab`)
- **Adjacency Matrix $A$ Heatmap:** $14 \times 14$ residual-weighted matrix with interactive hover values.
- **Degree Matrix $D$ Heatmap + Node Inspector:** Interactive node selector displaying exact weighted degree $D_{ii}$ and per-neighbor residual weights.
- **Graph Laplacian $L = D - A$ Heatmap & Verification:** Displays matrix dimensions (`14 × 14`), symmetry error $\|L - L^T\|_\infty$, row-sum error $\|L \mathbf{1}\|_\infty$, Fiedler $\lambda_2$, and the full $\lambda_1 \dots \lambda_{14}$ eigenspectrum bar chart.
- **SVD Analysis & Reconstruction Heatmaps:** Displays Original Traffic Matrix $T$ ($80 \times 32$), Rank-$k$ Reconstructed Matrix $\hat{T}_k$, and Dominant Right Singular Vectors $V_k^T$ side by side.

### 1.3 Mathematics-to-Routing Pipeline (`🔬 Math-to-Routing Pipeline`)
- Interactive timestep slider (`t = 15..219`) tracing the full chain:
  `Topology → A, D, L → Fiedler λ₂ & v₂ → GRU/MLP Forecast ŷ → Edge Cost C(p) = α·Û + β·D + γ·S → WCMP Split (%) → QoS Outcome vs Shortest-Path`.

### 1.4 AI Prediction & Congestion Monitoring Lab (`🧠 AI Prediction & Congestion Lab`)
- Held-out test split **Actual vs GRU vs MLP Peak Link Load** time-series chart.
- GRU vs MLP metrics table including `MAE`, `RMSE`, `MAPE`, `Precision`, `Recall`, `High-Cong F1`, `3-Class Macro-F1`, `TP/FP/FN` confusion counts, and `Train (ms)`.
- **Per-Link Congestion State Snapshot** table using `classify_congestion_states()` (`Low`, `Medium`, `High`) sorted by utilisation %.

### 1.5 Research Benchmarking & OpenFlow Export
- Added **CSV export** (`Export Benchmark Summary (CSV)`) to the 5-Seed Benchmark & 2×2 Ablation tab.
- Added a **ToR WCMP Weight Summary Table** (`Leaf Switch`, `DPID`, `SPN-0 Weight %`, `SPN-1 Weight %`) above the OpenFlow 1.3 JSON export.
- Explicit **Dataset Source** provenance badges (`🧪 SYNTHETIC DATA MODE` vs `REAL-WORLD TRACE MODE — Alibaba Cluster Trace GPU v2026`).

---

## 2. Screenshot Capture Status

- **Live Server:** Running and healthy at `http://localhost:8501` (`200 OK`).
- **Automated Browser Screenshots:** **Not captured** because Chrome remote debugging (`DevToolsActivePort`) was unavailable in this environment. Visual inspection of the live rendered DOM and canvas in Chrome/Edge should be performed directly at `http://localhost:8501`.

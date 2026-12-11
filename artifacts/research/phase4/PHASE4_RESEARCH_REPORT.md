# Phase 4 — Research Validation Report

**Configuration:** Seeds `(42, 101, 202, 303, 404)`, Topology `Pod-8H`, Alibaba Trace `7-day hourly window (days 109–115)`.

## 1. Forecasting (TCN-GRU-MHA vs. Baselines, N=3,100)
- **H=1 RX MAE:** TCN-GRU-MHA `0.06292` vs Persistence `0.01873` vs MA-4h `0.02962` GiB/s.
- **H=6 TX R²:** `0.2467` (WAPE `73.3%`).

## 2. Congestion Classification (Simulated Thresholds, N=3,100)
- **Accuracy:** `0.8742` | **Balanced Acc:** `0.5854` | **Macro-F1:** `0.6535`
- **High Class (Support=167):** Recall `0.3772`, FNR `0.6228`, PR-AUC `0.9231`.

## 3. Linear Algebra Validation
- Connected `L = D - A` symmetry error: `0.00e+00`, row-sum error: `0.00e+00`, `λ₂ = 0.438447`.
- Disconnected `λ₂ = 0.0` (14 zero eigenvalues).

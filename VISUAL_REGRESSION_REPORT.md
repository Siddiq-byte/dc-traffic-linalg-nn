# Phase 4 — Visual & Functional Regression Report

**Date:** 2026-12-01  
**Scope:** Verification of all existing and upgraded features after Phase 4 changes.  

---

## 1. Automated Regression Suite

- **Compilation (`py_compile`):** `app.py`, `src/linalg_ops.py`, `src/sim_frontend.py`, `src/routing.py`, `src/models.py` → ✅ Exit code `0`.
- **Unit & Integration Tests (`python -m unittest discover -s tests -v`):** ✅ **11/11 tests passed** in `28.140s` (exit code `0`), confirming zero regressions across:
  - Alibaba trace loader, leak-free preprocessing, and `asw_rx_tx` integration (`4/4`)
  - Laplacian $A, D, L = D - A$, Fiedler $v_2$, disconnected graph handling, SVD reconstruction, confusion counts, `PeakWeightedMSELoss` (`5/5`)
  - Routing feasibility, spectral sensitivity differentiation, and OpenFlow 1.3 WCMP export (`2/2`)

## 2. Backend & Server Checks

- **Upgraded `build_live_sdn_bundle` + `build_simulation_html`:** Verified to execute cleanly with `L` shape `(14, 14)` and SVD `approx_matrix` returned.
- **Live Streamlit Server (`http://localhost:8501`):**
  - `GET /_stcore/health` → `200 OK` (`ok`)
  - `GET /` → `200 OK`
- **Browser DOM / Canvas Visual Check:** Marked **unverified in automated headless Chrome** due to `DevToolsActivePort` not being active in the local Chrome profile; manual visual spot-check at `http://localhost:8501` is recommended.

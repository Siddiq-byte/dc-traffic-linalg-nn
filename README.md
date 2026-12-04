# AI-Powered Data Centre Traffic Prediction, Congestion Detection and Network Optimisation

A hybrid research platform combining **Alibaba Cluster Trace GPU v2026** multi-horizon traffic forecasting (`TCN-GRU-MHA`), **Graph-Theoretic Linear Algebra** (Graph Laplacian $L = D - A$, algebraic connectivity $\lambda_2$, Fiedler sensitivity, SVD $T = U\Sigma V^T$, and low-rank + sparse decomposition $T = L_k + S$), **failure-aware & capacity-constrained routing**, **EWMA link telemetry with silent degradation detection**, **OD-matrix & persistent flow-level simulation**, and a **secondary Mininet / Open vSwitch / os-ken OpenFlow 1.3 SDN testbed**.

---

## System Architecture

1. **Primary Python Research Engine (`src/`, `app.py`)**
   - **Data & Forecasting (`src/data/`, `src/forecasters/`, `src/inference/`):** Alibaba Cluster Trace GPU v2026 (`7-day hourly window, days 109–115, 3,100 test windows`), `TCN-GRU-MHA` (`67,996` parameters, `H=1,3,6` RX/TX forecasting), and 3-class congestion classification (`Low` / `Medium` / `High`).
   - **Topology & Routing (`src/topology.py`, `src/routing.py`):** `Pod-8H` and `Cluster-32H` Clos fabrics with `networkx.restricted_view` active-graph exclusion, capacity feasibility, residual Dijkstra, ECMP, Load-Aware (HULA), and Predictive + Spectral WCMP routing (`OpenFlow 1.3 OFPGT_SELECT` JSON export).
   - **Telemetry & Silent Degradation (`src/link_telemetry.py`, `src/telemetry_experiments.py`):** Distinguishes physical link failure, explicit capacity reduction, suspected silent degradation, and normal congestion using observable EWMA/queue/loss signals without accessing hidden `true_cap_scale`.
   - **Simulators (`src/sim_engine.py`, `src/flow_sim.py`):** Baseline OD-matrix engine alongside persistent flow-level engine with carried-over lifetimes, `pred_class`-only priority scheduling, SLA compliance, and Jain's fairness.
   - **Linear Algebra (`src/linalg_ops.py`):** Exact $L = D - A$, Fiedler $\lambda_2$ & eigenvector $v_2$ cut-edge sensitivity $(v_{2,u}-v_{2,v})^2$, SVD, and $L_k + S$ anomaly scoring.
   - **Unified UI (`app.py`, `src/ui_integration.py`, `src/sim_frontend.py`):** Single-screen light-theme Streamlit dashboard.

2. **Secondary SDN Validation Environment (`sdn_emulation/`)**
   - Representative 2-spine (`s1`, `s2`), 2-leaf (`s3`, `s4`), 4-host (`h1`–`h4`) Clos topology (`20 Mbps` configurable links) using Mininet, Open vSwitch, `os-ken` (OpenFlow 1.3 `OFPGT_SELECT` groups), and `iperf3`.
   - Designed for Ubuntu 22.04/24.04 or WSL2 (see [sdn_emulation/README_WSL2.md](sdn_emulation/README_WSL2.md)). *Note: Does not emulate the full Alibaba production cluster.*

---

## Installation & Environment (Windows / Python 3.13)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verified package versions (`Python 3.13.12`): `streamlit==1.55.0`, `tensorflow==2.21.0`, `torch==2.15.0`, `numpy==2.4.3`, `pandas==2.3.3`, `scipy==1.17.1`, `scikit-learn==1.8.0`, `networkx==3.7`, `plotly==6.7.0`, `matplotlib==3.10.8`, `pyarrow==23.0.1`.

---

## Execution & Testing

- **Launch Streamlit Application:**
  ```powershell
  streamlit run app.py --server.port 8501
  ```
- **Run Phase 4 Research Validation Suite:**
  ```powershell
  python -m src.phase4_validation
  ```
- **Run Full Unit & Integration Test Suites:**
  ```powershell
  python -m unittest discover -s tests -v
  python -m unittest discover -s sdn_emulation/tests -v
  ```
- **Run Live SDN Emulation (Ubuntu 22.04/24.04 or WSL2 only):**
  See [sdn_emulation/README_WSL2.md](sdn_emulation/README_WSL2.md) and [DEMONSTRATION_GUIDE.md](DEMONSTRATION_GUIDE.md).

---

## Attribution

Persistent flow lifecycle, carried-over flow lifetimes, traffic classes, and per-flow Jain's fairness concepts in `src/flow_sim.py` are adapted from `AnushreeKasturi/FlowState` (MIT License, Copyright (c) 2026 Anushree Kasturi).

# AI-Powered Data Centre Traffic Prediction, Congestion Detection & Spectral Network Optimisation

An academic research system integrating **GRU/MLP neural traffic forecasting**, **early congestion detection**, **Graph Laplacian spectral analysis ($L = D - A$, Fiedler $\lambda_2$, and eigenvector sensitivity)**, **SVD traffic matrix compression**, and **proactive WCMP adaptive routing** across Leaf-Spine Clos data centre fabrics and real-world **Alibaba Cluster Trace GPU v2026** measurements.

---

## Features

1. **Dual Dataset Modes (`app.py`):**
   - **Synthetic Clos Fabric (`Pod-8H`, `Cluster-32H`, `Clos-64H`):** Interactive 60 FPS HTML5 Canvas simulation with live link cut/restore, Incast/Hotspot chaos injection, 6 routing strategies, 5-seed statistical benchmark (95% CI), 2×2 ablation study, and OpenFlow 1.3 `OFPGT_SELECT` WCMP JSON export.
   - **Alibaba Cluster Trace GPU v2026 (Real Rx/Tx):** Loads `asi_opensource_network_hourly` (5.39M server-hour records across 7 days) + `asi_opensource_server_hourly` topology (`cluster_id`, `asw_id`) without fabricating OD pairs, and runs leak-free GRU vs MLP forecasting, spike detection, and SVD compression benchmarks.
2. **Mathematical & Spectral Engine (`src/linalg_ops.py`):**
   - Computes symmetric Adjacency $A$, Degree $D$, Graph Laplacian $L = D - A$, eigenvalues, Fiedler value $\lambda_2$, and unit Fiedler eigenvector $v_2$.
   - Computes rank-$k$ SVD ($T \approx U_k \Sigma_k V_k^T$), cumulative energy, and reconstruction RMSE.
3. **Neural Forecasting & Congestion Detection (`src/models.py`):**
   - `TrafficGRU` and `TrafficMLP` with `PeakWeightedMSELoss` (asymmetric under-prediction penalty) and leak-free training-split threshold calibration (`Low`, `Medium`, `High`).
4. **Adaptive Routing Engine (`src/routing.py`):**
   - Compares `Shortest-Path`, `ECMP (5-Tuple Hash)`, `Load-Aware (HULA)`, `Spectral-Only (Ablation)`, `Predictive (Ablation)`, and `Predictive + Spectral (Proposed)`.
   - Uses decision-time pre-routing Fiedler sensitivity $(v_{2,u} - v_{2,v})^2$ and predicted utilisation to compute WCMP weights.

---

## Quick Start

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Run the Application

```powershell
streamlit run app.py --server.headless true --server.port 8501
```

Open **`http://localhost:8501`** in your browser.

> **Note:** On cold start, the app trains GRU/MLP models and runs the Pod-8H routing sweep (~30–60s on CPU) before caching results. If the `data/` directory is absent, Synthetic Clos Fabric mode runs without requiring any dataset download.

### 3. Run Automated Tests

```powershell
python -m unittest discover -s tests -v
```

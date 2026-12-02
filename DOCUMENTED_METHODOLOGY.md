# Documented Research Methodology

**Project:** AI-Powered Data Centre Traffic Prediction, Congestion Detection and Network Optimisation  
**Date:** 2026-12-01  

---

## 1. Network Topology & Graph Model (`src/topology.py`)

- **Architecture:** Directed 3-tier Leaf-Spine Clos data centre fabric $G = (V, E)$ with Compute Hosts (Layer 0), Top-of-Rack Leaf Switches (Layer 1), and Spine Switches (Layer 2).
- **Presets:** `Pod-8H` (8 hosts, 4 ToRs, 2 spines, 32 directed 100GbE edges), `Cluster-32H` (32 hosts, 8 ToRs, 4 spines, 128 edges), `Clos-64H` (64 hosts, 16 ToRs, 8 spines, 384 edges).
- **Scenarios:** `Uniform`, `Bursty` (Mice + Pareto Elephant bursts), `Incast` (many-to-one aggregator surge), `Hotspot` (rack-localised surges), and `Link Failure` (degrades selected `TOR↔SPN-0` links to `28%` capacity).

---

## 2. Linear Algebra & Spectral Graph Analysis (`src/linalg_ops.py`)

### 2.1 Graph Laplacian & Algebraic Connectivity

Given directed fabric $G$, an undirected symmetrised graph $U_G$ is constructed over active edges with residual-capacity weights:
$$w_e = \max\left(\frac{C_e - \hat{L}_e}{C_e}, 0.04\right)$$
where reverse directed edges $(u,v)$ and $(v,u)$ are averaged: $A_{uv} = A_{vu} = \frac{1}{2}(w_{uv} + w_{vu})$.  
- **Degree Matrix:** $D = \operatorname{diag}(A \mathbf{1})$.  
- **Graph Laplacian:** $L = D - A$ (symmetric positive semi-definite).  
- **Eigenspectrum:** Computed via `np.linalg.eigh(L)`: $0 = \lambda_1 \le \lambda_2 \le \dots \le \lambda_n$.  
- **Fiedler Value ($\lambda_2$):** Algebraic connectivity of the residual-capacity network; $\lambda_2 = 0$ if and only if $U_G$ is disconnected.  
- **Fiedler Eigenvector ($v_2$):** Unit eigenvector satisfying $L v_2 = \lambda_2 v_2$. By first-order perturbation theory, the sensitivity of $\lambda_2$ to edge weight $w_{uv}$ is:
  $$\frac{\partial \lambda_2}{\partial w_{uv}} = (v_{2,u} - v_{2,v})^2$$
  Edges with large $(v_{2,u} - v_{2,v})^2$ are spectral bottleneck bridges across the Fiedler cut.

### 2.2 Traffic Matrix SVD

For a $(T \times F)$ traffic matrix $X$, we mean-center $\tilde{X} = X - \bar{x}$ and compute $\tilde{X} = U \Sigma V^T$ (`np.linalg.svd(..., full_matrices=False)`).  
- **Rank-$k$ Approximation:** $\hat{X}_k = U_{:,:k} \operatorname{diag}(\sigma_{1..k}) V_{:k,:}^T + \bar{x}$.  
- **Cumulative Energy:** $E_k = \frac{\sum_{i=1}^k \sigma_i^2}{\sum_{j} \sigma_j^2} \times 100\%$.  
- **Reconstruction Error:** $\text{RMSE}_k = \sqrt{\frac{1}{TF}\|X - \hat{X}_k\|_F^2}$.  
- **SVD-Compressed Forecasting:** Fitting SVD strictly on the training split ($V_k \in \mathbb{R}^{k \times F}$) projects high-dimensional traffic into $k$-dimensional latent coordinates $Z = \tilde{X} V_k^T$ for fast GRU forecasting, then reconstructs $\hat{X} = \hat{Z} V_k + \bar{x}$.

---

## 3. Neural Traffic Forecasting & Congestion Detection (`src/models.py`)

- **Models:** `TrafficGRU` (1-layer GRU, `hidden_dim=64`, linear head) vs `TrafficMLP` (3-layer feed-forward `128 → 64 → F` with ReLU).
- **Windowing & Chronological Split:** Sliding window (`lookback = 10..12`, `horizon = 1`). All normalisation (`train_scale`), SVD bases, and congestion thresholds are fit **strictly on the training split** (`[:split_t]`) with zero test-set leakage.
- **Asymmetric Loss (`PeakWeightedMSELoss`):** Weights squared errors by `3.5×` when $y \ge \text{high\_thresh}$ and an additional `1.65×` (`5.775×` total) when $\hat{y} < y$ (under-predicting congestion spikes).
- **Congestion Classification:** Links/entities are classified into `Low`, `Medium` (`≥ 55 Gbps` synthetic / 65th percentile Alibaba), and `High` (`≥ 75 Gbps` synthetic / 85th percentile Alibaba). Alert threshold $\tau$ is calibrated on training-split predictions to maximise High-Congestion F1.

---

## 4. Congestion-Aware Spectral Routing (`src/routing.py`)

At decision step $t$, adaptive strategies use only decision-time information (`lagged_loads` from $t-1$ and `predicted_loads` for $t$):
1. **Pre-Routing Spectral Sensitivity:** Computes $L = D - A$ and $v_2$ from decision-time residual capacities to obtain normalised edge sensitivity $s_{\text{spec}}(e) \in [0, 1]$.
2. **Composite Edge Cost:**
   $$C(e) = 1 + \alpha \cdot U_{\text{eff}}(e)^2 \cdot 11.5 + \beta \cdot D(e) \cdot 3.2 + \gamma \cdot S(e)^2 \cdot 12.5$$
   where $U_{\text{eff}} = 0.45 U_{\text{curr}} + 0.55 U_{\text{pred}} + 0.15 \max(0, U_{\text{pred}} - U_{\text{curr}})$, $D(e) = \frac{d_0}{1 - \min(U_{\text{eff}}, 0.93)}$, and $S(e) = 0.65 \cdot \frac{\bar{U}_{\text{spn}}}{\max_s \bar{U}_s} + 0.35 \cdot s_{\text{spec}}(e)$.
3. **WCMP Path Splitting:** Across candidate shortest paths $p \in \mathcal{P}_{ij}$, traffic is split proportionally to $w_p \propto C(p)^{-\kappa}$ ($\kappa = 2.5$ for Proposed).

# Final Research Methodology

See also: [DOCUMENTED_METHODOLOGY.md](file:///d:/V/dc-traffic-linalg-nn/DOCUMENTED_METHODOLOGY.md).

---

## 1. Mathematical & Spectral Graph Methodology (`src/linalg_ops.py`)

- **Graph Representation:** Directed Leaf-Spine Clos fabric $G = (V, E)$ symmetrised to undirected $U_G$ over active links with residual-capacity weights $w_e = \max((C_e - \hat{L}_e)/C_e, 0.04)$.
- **Matrices:**
  - Adjacency $A_{uv} = A_{vu} = \frac{1}{2}(w_{uv} + w_{vu})$
  - Degree $D = \operatorname{diag}(A \mathbf{1})$
  - Graph Laplacian $L = D - A$ (symmetric positive semi-definite)
- **Spectral Analysis:** Eigenvalues $0 = \lambda_1 \le \lambda_2 \le \dots \le \lambda_n$ and unit Fiedler eigenvector $v_2$ computed via `np.linalg.eigh(L)`. Disconnected graphs return $\lambda_2 = 0.0$.
- **Pre-Routing Spectral Sensitivity:** For any edge $e=(u,v)$, $\partial \lambda_2 / \partial w_e = (v_{2,u} - v_{2,v})^2$ measures how strongly $e$ bridges the Fiedler cut. Normalised sensitivity $s_{\text{spec}}(e) \in [0, 1]$ is computed from decision-time residual weights *before* routing.
- **Traffic Matrix SVD:** Mean-centered $T - \bar{T} = U \Sigma V^T$ (`np.linalg.svd`), rank-$k$ reconstruction $\hat{T}_k$, cumulative energy $E_k$, and latent-space GRU compression fit strictly on training slices.

## 2. Machine Learning & Congestion Detection (`src/models.py`)

- **Models:** `TrafficGRU` (1-layer GRU, `hidden_dim=64`) vs `TrafficMLP` (3-layer `128 → 64 → F`).
- **Leak-Free Preprocessing:** Chronological split (`75/25` in 5-seed routing benchmark; `80/20` in live app & Alibaba pipeline). Normalisation `scale` is fit **strictly on training timesteps**.
- **Loss & Calibration:** `PeakWeightedMSELoss` (`3.5×` high-load weight, `1.65×` under-prediction multiplier) + training-split F1-maximising threshold calibration $\tau$ for `Low` / `Medium` / `High` classification, reporting `MAE`, `RMSE`, `MAPE`, `Precision`, `Recall`, `F1`, `Macro-F1`, and `TP/FP/FN/TN`.

## 3. Adaptive Routing (`src/routing.py`)

Composite edge cost:
$$C(e) = 1 + \alpha \cdot U_{\text{eff}}(e)^2 \cdot 11.5 + \beta \cdot D(e) \cdot 3.2 + \gamma \cdot S(e)^2 \cdot 12.5$$
where $S(e) = 0.65 \cdot \frac{\bar{U}_{\text{spn}}}{\max_s \bar{U}_s} + 0.35 \cdot s_{\text{spec}}(e)$ and WCMP path weights follow $w_p \propto C(p)^{-\kappa}$ ($\kappa = 2.5$ for Proposed).

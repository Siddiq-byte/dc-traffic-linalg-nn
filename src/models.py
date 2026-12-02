import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def make_window_dataset(
    series: np.ndarray, lookback: int = 12, horizon: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build sliding-window pairs from series of shape (T, F).
    Returns X: (N, lookback, F) and Y: (N, F).
    """
    xs, ys = [], []
    max_start = len(series) - lookback - horizon + 1
    for i in range(max(0, max_start)):
        xs.append(series[i : i + lookback])
        ys.append(series[i + lookback + horizon - 1])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


class PeakWeightedMSELoss(nn.Module):
    """
    Asymmetric congestion-aware MSE loss:
    Penalizes errors on high-load links (y >= high_thresh) more strongly,
    with extra penalty for under-predicting upcoming congestion spikes.
    """

    def __init__(
        self,
        high_thresh: float = 0.58,
        peak_weight: float = 3.5,
        under_pred_mult: float = 1.65,
    ):
        super().__init__()
        self.high_thresh = high_thresh
        self.peak_weight = peak_weight
        self.under_pred_mult = under_pred_mult

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        sq = diff ** 2
        weights = torch.ones_like(target)
        high_mask = target >= self.high_thresh
        weights = torch.where(high_mask, weights * self.peak_weight, weights)
        under_high = high_mask & (pred < target)
        weights = torch.where(under_high, weights * self.under_pred_mult, weights)
        return torch.mean(weights * sq)


class TrafficMLP(nn.Module):
    def __init__(self, lookback: int, num_features: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(lookback * num_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TrafficGRU(nn.Module):
    def __init__(
        self, num_features: int, hidden_dim: int = 64, num_layers: int = 1
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 2e-3,
    device: str | None = None,
    use_peak_loss: bool = True,
    high_norm_thresh: float = 0.58,
    seed: int = 42,
) -> dict:
    """Train a PyTorch forecaster and return model (CPU), loss curve, and train time (ms)."""
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = (
        PeakWeightedMSELoss(high_thresh=high_norm_thresh)
        if use_peak_loss
        else nn.MSELoss()
    )
    losses: list[float] = []

    model.train()
    for _ in range(epochs):
        ep_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(dev), by.to(dev)
            opt.zero_grad()
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(bx)
        losses.append(ep_loss / max(len(ds), 1))

    train_ms = (time.perf_counter() - t0) * 1000.0
    model = model.cpu().eval()
    return {
        "model": model,
        "losses": losses,
        "train_ms": train_ms,
        "device": str(dev),
    }


def calibrate_congestion_threshold(
    y_true_val: np.ndarray,
    y_pred_val: np.ndarray,
    true_threshold: float,
) -> float:
    """
    Calibrate early-warning alert threshold strictly on training/validation predictions
    to maximize binary congestion F1 without any test-set leakage.
    """
    yt = np.asarray(y_true_val, dtype=np.float64)
    yp = np.asarray(y_pred_val, dtype=np.float64)
    true_pos = yt >= true_threshold
    if not np.any(true_pos):
        return true_threshold

    best_tau = true_threshold
    best_f1 = -1.0
    for mult in np.linspace(0.68, 1.05, 38):
        tau = true_threshold * float(mult)
        pred_pos = yp >= tau
        tp = float(np.sum(true_pos & pred_pos))
        fp = float(np.sum((~true_pos) & pred_pos))
        fn = float(np.sum(true_pos & (~pred_pos)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = tau
    return best_tau


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    congestion_threshold: float | None = None,
    pred_threshold: float | None = None,
    med_threshold: float | None = None,
) -> dict:
    """
    Compute MAE, RMSE, MAPE, early High-Congestion Precision/Recall/F1,
    and 3-class (Low / Medium / High) Macro F1.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    denom = np.maximum(np.abs(yt), 1.0)
    mape = float(np.mean(np.abs(yt - yp) / denom) * 100.0)

    out = {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "precision": None,
        "recall": None,
        "f1": None,
        "macro_f1_3class": None,
        "tp": None,
        "fp": None,
        "fn": None,
        "tn": None,
    }

    if congestion_threshold is not None:
        p_thresh = pred_threshold if pred_threshold is not None else congestion_threshold
        true_pos = yt >= congestion_threshold
        pred_pos = yp >= p_thresh

        tp = float(np.sum(true_pos & pred_pos))
        fp = float(np.sum((~true_pos) & pred_pos))
        fn = float(np.sum(true_pos & (~pred_pos)))
        tn = float(np.sum((~true_pos) & (~pred_pos)))

        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if (tp + fn) == 0 else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        out["precision"] = float(prec)
        out["recall"] = float(rec)
        out["f1"] = float(f1)
        out["tp"] = int(tp)
        out["fp"] = int(fp)
        out["fn"] = int(fn)
        out["tn"] = int(tn)

        # 3-class Low (0) / Medium (1) / High (2) Macro-F1
        m_true = med_threshold if med_threshold is not None else 0.70 * congestion_threshold
        ratio = p_thresh / max(congestion_threshold, 1e-6)
        m_pred = m_true * ratio

        cls_true = np.where(yt >= congestion_threshold, 2, np.where(yt >= m_true, 1, 0))
        cls_pred = np.where(yp >= p_thresh, 2, np.where(yp >= m_pred, 1, 0))
        f1s = []
        for c in (0, 1, 2):
            c_tp = float(np.sum((cls_true == c) & (cls_pred == c)))
            c_fp = float(np.sum((cls_true != c) & (cls_pred == c)))
            c_fn = float(np.sum((cls_true == c) & (cls_pred != c)))
            if (c_tp + c_fn) == 0 and (c_tp + c_fp) == 0:
                continue
            cp = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
            cr = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
            f1s.append((2 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0)
        out["macro_f1_3class"] = float(np.mean(f1s)) if f1s else 1.0

    return out


def benchmark_svd_compression(
    T_od: np.ndarray,
    ranks: tuple[int, ...] = (2, 4, 8),
    lookback: int = 10,
    epochs: int = 10,
    seed: int = 42,
) -> list[dict]:
    """
    Benchmark Full-Dimensional GRU vs Rank-k SVD-Compressed GRU directly on an
    (timesteps, N_hosts, N_hosts) OD traffic tensor.
    Demonstrates dimensionality reduction speedup and accuracy retention at 32/64-host scale.
    """
    T_flat = T_od.reshape(T_od.shape[0], -1).astype(np.float32)
    num_steps, num_flows = T_flat.shape
    split_step = max(lookback + 4, int(0.8 * num_steps))

    # 1. Full-Dimensional GRU Baseline
    scale_full = max(float(np.max(T_flat[:split_step])), 1e-3)
    X_f, y_f = make_window_dataset(T_flat / scale_full, lookback=lookback)
    split_w = max(1, split_step - lookback)

    full_res = train_model(
        TrafficGRU(num_flows, hidden_dim=48),
        X_f[:split_w],
        y_f[:split_w],
        epochs=epochs,
        use_peak_loss=False,
        seed=seed,
    )
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        pred_full = full_res["model"](torch.from_numpy(X_f[split_w:])).numpy() * scale_full
    full_inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    y_test_true = y_f[split_w:] * scale_full
    ev_full = evaluate_predictions(y_test_true, pred_full)

    rows = [
        {
            "Mode": f"Full Matrix ({num_flows} flows)",
            "Rank k": num_flows,
            "Energy (%)": 100.0,
            "SVD Recon RMSE": 0.0,
            "Forecast MAE (Gbps)": round(ev_full["mae"], 3),
            "Forecast RMSE (Gbps)": round(ev_full["rmse"], 3),
            "Train (ms)": round(full_res["train_ms"], 1),
            "Infer (ms)": round(full_inf_ms, 2),
            "Speedup": "1.00×",
        }
    ]

    # 2. Rank-k SVD-Compressed GRU (fit SVD strictly on train split to prevent leakage)
    train_mat = T_flat[:split_step].astype(np.float64)
    mean_vec = np.mean(train_mat, axis=0, keepdims=True)
    _, s_vals, Vt = np.linalg.svd(train_mat - mean_vec, full_matrices=False)
    total_energy = float(np.sum(s_vals ** 2)) + 1e-9

    for k in ranks:
        k_eff = max(1, min(int(k), len(s_vals)))
        Vk = Vt[:k_eff, :]  # (k, F)
        energy_pct = float(np.sum(s_vals[:k_eff] ** 2) / total_energy * 100.0)

        # Project entire timeline into k-dim latent coordinates using train basis Vk
        Z_all = ((T_flat.astype(np.float64) - mean_vec) @ Vk.T).astype(np.float32)
        recon_test = (Z_all[split_step:] @ Vk) + mean_vec
        svd_recon_rmse = float(np.sqrt(np.mean((T_flat[split_step:] - recon_test) ** 2)))

        z_scale = max(float(np.max(np.abs(Z_all[:split_step]))), 1e-3)
        X_z, y_z = make_window_dataset(Z_all / z_scale, lookback=lookback)
        z_res = train_model(
            TrafficGRU(k_eff, hidden_dim=48),
            X_z[:split_w],
            y_z[:split_w],
            epochs=epochs,
            use_peak_loss=False,
            seed=seed,
        )
        t_zi0 = time.perf_counter()
        with torch.no_grad():
            pred_z = z_res["model"](torch.from_numpy(X_z[split_w:])).numpy() * z_scale
        pred_reconstructed = np.clip((pred_z @ Vk) + mean_vec, 0.0, None)
        z_inf_ms = (time.perf_counter() - t_zi0) * 1000.0

        ev_k = evaluate_predictions(y_test_true, pred_reconstructed)
        speedup = full_res["train_ms"] / max(z_res["train_ms"], 1e-3)
        rows.append(
            {
                "Mode": f"Rank-{k_eff} SVD + GRU",
                "Rank k": k_eff,
                "Energy (%)": round(energy_pct, 1),
                "SVD Recon RMSE": round(svd_recon_rmse, 3),
                "Forecast MAE (Gbps)": round(ev_k["mae"], 3),
                "Forecast RMSE (Gbps)": round(ev_k["rmse"], 3),
                "Train (ms)": round(z_res["train_ms"], 1),
                "Infer (ms)": round(z_inf_ms, 2),
                "Speedup": f"{speedup:.2f}×",
            }
        )

    return rows


if __name__ == "__main__":
    from src.topology import (
        build_dc_fabric,
        generate_od_traffic_matrix,
        od_matrix_to_edge_loads,
        precompute_shortest_paths,
    )

    G, hosts = build_dc_fabric(preset="Pod-8H")
    T = generate_od_traffic_matrix(hosts, scenario="Bursty", timesteps=240, seed=42)
    p_cache = precompute_shortest_paths(G, hosts)
    edge_series = np.stack(
        [
            od_matrix_to_edge_loads(G, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache)
            for t in range(len(T))
        ],
        axis=0,
    ).astype(np.float32)

    split = int(0.8 * len(edge_series))
    scale = max(float(np.max(edge_series[:split])), 1.0)
    X, y = make_window_dataset(edge_series / scale, lookback=12)
    split_w = max(1, split - 12)
    cong_thresh = 75.0  # 75% of 100 Gbps link

    mlp_res = train_model(
        TrafficMLP(12, edge_series.shape[1]),
        X[:split_w],
        y[:split_w],
        epochs=20,
        high_norm_thresh=cong_thresh / scale,
    )
    gru_res = train_model(
        TrafficGRU(edge_series.shape[1]),
        X[:split_w],
        y[:split_w],
        epochs=20,
        high_norm_thresh=cong_thresh / scale,
    )

    with torch.no_grad():
        mlp_tr = mlp_res["model"](torch.from_numpy(X[:split_w])).numpy() * scale
        gru_tr = gru_res["model"](torch.from_numpy(X[:split_w])).numpy() * scale
        mlp_te = mlp_res["model"](torch.from_numpy(X[split_w:])).numpy() * scale
        gru_te = gru_res["model"](torch.from_numpy(X[split_w:])).numpy() * scale

    y_tr_gbps = y[:split_w] * scale
    y_te_gbps = y[split_w:] * scale

    tau_mlp = calibrate_congestion_threshold(y_tr_gbps, mlp_tr, cong_thresh)
    tau_gru = calibrate_congestion_threshold(y_tr_gbps, gru_tr, cong_thresh)

    m_mlp = evaluate_predictions(y_te_gbps, mlp_te, congestion_threshold=cong_thresh, pred_threshold=tau_mlp, med_threshold=55.0)
    m_gru = evaluate_predictions(y_te_gbps, gru_te, congestion_threshold=cong_thresh, pred_threshold=tau_gru, med_threshold=55.0)

    print(
        f"MLP -> MAE: {m_mlp['mae']:.2f} Gbps | RMSE: {m_mlp['rmse']:.2f} | "
        f"Cong F1: {m_mlp['f1']:.2f} (P={m_mlp['precision']:.2f}, R={m_mlp['recall']:.2f}) | "
        f"3-Class Macro-F1: {m_mlp['macro_f1_3class']:.2f} ({mlp_res['train_ms']:.0f}ms)"
    )
    print(
        f"GRU -> MAE: {m_gru['mae']:.2f} Gbps | RMSE: {m_gru['rmse']:.2f} | "
        f"Cong F1: {m_gru['f1']:.2f} (P={m_gru['precision']:.2f}, R={m_gru['recall']:.2f}) | "
        f"3-Class Macro-F1: {m_gru['macro_f1_3class']:.2f} ({gru_res['train_ms']:.0f}ms)"
    )

    # Quick 64-host SVD compression check
    _, h64 = build_dc_fabric(preset="Clos-64H")
    T64 = generate_od_traffic_matrix(h64, scenario="Bursty", timesteps=90, seed=42)
    print("\n--- 64-Host Clos SVD Compression Benchmark (4,096 OD Flows) ---")
    for row in benchmark_svd_compression(T64, ranks=(4, 8), lookback=8, epochs=8):
        print(
            f"{row['Mode']:26s} | Energy: {row['Energy (%)']:5.1f}% | "
            f"MAE: {row['Forecast MAE (Gbps)']:.3f} | Train: {row['Train (ms)']:6.1f}ms | Speedup: {row['Speedup']}"
        )
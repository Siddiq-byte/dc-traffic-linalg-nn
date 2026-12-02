import numpy as np
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _metrics_1d(y_true: np.ndarray, y_pred: np.ndarray, mape_floor: float = 0.01) -> dict:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt

    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    wape = float(np.sum(np.abs(err)) / max(np.sum(np.abs(yt)), 1e-9) * 100.0)

    mask = yt >= mape_floor
    if np.any(mask):
        mape = float(np.mean(np.abs(err[mask]) / yt[mask]) * 100.0)
    else:
        mape = 0.0

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    return {
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "wape_pct": round(wape, 2),
        "mape_masked_pct": round(mape, 2),
        "r2": round(r2, 4),
    }


def evaluate_multihorizon_rx_tx(
    y_true_gibps: np.ndarray,
    y_pred_gibps: np.ndarray,
    horizons: tuple[int, ...] = (1, 3, 6),
) -> dict:
    """
    Evaluate predictions of shape (N, H, 2) in original GiB/s separately
    for RX (channel 0) and TX (channel 1) at each requested horizon h.
    """
    out = {}
    for h in horizons:
        idx = h - 1
        if idx >= y_true_gibps.shape[1]:
            continue
        out[f"h{h}_rx"] = _metrics_1d(y_true_gibps[:, idx, 0], y_pred_gibps[:, idx, 0])
        out[f"h{h}_tx"] = _metrics_1d(y_true_gibps[:, idx, 1], y_pred_gibps[:, idx, 1])
    return out

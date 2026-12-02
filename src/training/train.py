import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import PeakWeightedMSELoss


def fit_scaler(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit feature-wise mean/std strictly on training data (N, L, F)."""
    flat = X_train.reshape(-1, X_train.shape[-1]).astype(np.float64)
    mean = np.mean(flat, axis=0)
    std = np.std(flat, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def train_forecaster(
    model: nn.Module,
    X_train: np.ndarray,
    y_train_gibps: np.ndarray,
    X_val: np.ndarray,
    y_val_gibps: np.ndarray,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 2e-3,
    loss_type: str = "huber",
    use_log_target: bool = True,
    patience: int = 6,
    seed: int = 42,
) -> dict:
    """
    Train a multi-horizon RX/TX forecaster with chronological validation,
    AdamW, ReduceLROnPlateau, gradient clipping, and early stopping.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    mean, std = fit_scaler(X_train)
    X_tr_s = apply_scaler(X_train, mean, std)
    X_va_s = apply_scaler(X_val, mean, std)

    y_tr_t = np.log1p(np.clip(y_train_gibps, 0.0, None)) if use_log_target else y_train_gibps
    y_va_t = np.log1p(np.clip(y_val_gibps, 0.0, None)) if use_log_target else y_val_gibps

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr_t.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
    )
    va_X_tensor = torch.from_numpy(X_va_s)
    va_y_tensor = torch.from_numpy(y_va_t.astype(np.float32))

    if loss_type == "huber":
        criterion = nn.HuberLoss(delta=0.5)
    elif loss_type == "peak_mse":
        thresh = float(np.percentile(y_tr_t, 85))
        criterion = PeakWeightedMSELoss(high_thresh=thresh, peak_weight=3.0, under_pred_mult=1.5)
    else:
        criterion = nn.MSELoss()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    best_val = float("inf")
    best_state = None
    no_imp = 0
    train_losses, val_losses = [], []

    for _ in range(epochs):
        model.train()
        ep_loss = 0.0
        for bx, by in tr_loader:
            opt.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            ep_loss += float(loss.item()) * len(bx)
        tr_l = ep_loss / max(len(X_tr_s), 1)

        model.eval()
        with torch.no_grad():
            va_pred = model(va_X_tensor)
            va_l = float(criterion(va_pred, va_y_tensor).item())

        train_losses.append(round(tr_l, 6))
        val_losses.append(round(va_l, 6))
        sched.step(va_l)

        if va_l < best_val - 1e-6:
            best_val = va_l
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    train_sec = round(time.perf_counter() - t0, 2)

    return {
        "model": model,
        "scaler_mean": mean,
        "scaler_std": std,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": round(best_val, 6),
        "epochs_ran": len(train_losses),
        "train_sec": train_sec,
        "use_log_target": use_log_target,
    }


def predict_gibps(
    model: nn.Module,
    X: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    use_log_target: bool = True,
    return_attention: bool = False,
):
    X_s = apply_scaler(X, scaler_mean, scaler_std)
    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        tx = torch.from_numpy(X_s)
        if return_attention and hasattr(model, "attn_proj"):
            raw, attn = model(tx, return_attention=True)
            attn_np = attn.numpy()
        else:
            raw = model(tx)
            attn_np = None
    infer_ms = (time.perf_counter() - t0) * 1000.0
    arr = raw.numpy()
    if use_log_target:
        arr = np.expm1(np.clip(arr, -2.0, 10.0))
    arr = np.clip(arr, 0.0, None)
    if return_attention:
        return arr, attn_np, round(infer_ms, 2)
    return arr, round(infer_ms, 2)

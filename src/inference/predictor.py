from pathlib import Path
import numpy as np

from src.forecasters import TCNGRUAttention
from src.training.checkpoints import DEFAULT_ARTIFACT_DIR, load_forecaster_checkpoint
from src.training.train import predict_gibps


def is_advanced_checkpoint_available(artifact_dir: str | Path | None = None) -> bool:
    d = Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR
    return (d / "model.pt").exists() and (d / "config.json").exists() and (d / "sample_test_windows.npz").exists()


def load_and_predict_sample(artifact_dir: str | Path | None = None) -> dict:
    """Load saved TCN-GRU-Attention checkpoint and run reproducible inference on held-out test samples."""
    d = Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR
    ckpt = load_forecaster_checkpoint(d)
    cfg = ckpt["config"]

    model = TCNGRUAttention(
        num_features=cfg["num_features"],
        horizon=cfg["horizon"],
        tcn_channels=cfg["tcn_channels"],
        gru_hidden=cfg["gru_hidden"],
        num_layers=cfg["num_layers"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    samp = np.load(d / "sample_test_windows.npz", allow_pickle=False)
    X_s = samp["X_test"]
    y_s = samp["y_test"]
    preds, attn, infer_ms = predict_gibps(
        model, X_s, ckpt["scaler_mean"], ckpt["scaler_std"],
        use_log_target=cfg["use_log_target"], return_attention=True,
    )
    return {
        "config": cfg,
        "history": ckpt["history"],
        "metrics": ckpt["metrics"],
        "X_test": X_s,
        "y_test": y_s,
        "y_pred": preds,
        "attention_weights": attn,
        "infer_ms": infer_ms,
        "meta_servers": samp["meta_servers"].tolist(),
        "meta_t": samp["meta_t"].tolist(),
    }

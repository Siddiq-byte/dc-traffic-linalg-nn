import json
from pathlib import Path
import numpy as np
import torch

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "models" / "alibaba_traffic_forecaster"


def save_forecaster_checkpoint(
    model: torch.nn.Module,
    config: dict,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    history: dict,
    metrics: dict,
    artifact_dir: str | Path | None = None,
) -> Path:
    out_dir = Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), out_dir / "model.pt")
    np.savez(
        out_dir / "scaler.npz",
        mean=scaler_mean.astype(np.float32),
        std=scaler_std.astype(np.float32),
    )
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return out_dir


def load_forecaster_checkpoint(artifact_dir: str | Path | None = None) -> dict:
    in_dir = Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR
    config = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
    history = json.loads((in_dir / "history.json").read_text(encoding="utf-8"))
    metrics = json.loads((in_dir / "metrics.json").read_text(encoding="utf-8"))
    scaler = np.load(in_dir / "scaler.npz")
    state_dict = torch.load(in_dir / "model.pt", map_location="cpu", weights_only=True)
    return {
        "config": config,
        "history": history,
        "metrics": metrics,
        "scaler_mean": scaler["mean"],
        "scaler_std": scaler["std"],
        "state_dict": state_dict,
    }

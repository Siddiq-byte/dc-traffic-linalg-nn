import numpy as np
import pandas as pd


def validate_alibaba_dataframe(df: pd.DataFrame) -> dict:
    """Run data-quality checks on the loaded Alibaba network DataFrame."""
    required_cols = {"server_id", "rx_gibps_avg", "tx_gibps_avg", "day", "hour"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        return {"passed": False, "error": f"Missing required columns: {missing_cols}"}

    null_counts = {c: int(df[c].isna().sum()) for c in ["server_id", "rx_gibps_avg", "tx_gibps_avg", "day", "hour"]}
    dup_count = int(df.duplicated(subset=["day", "hour", "server_id"]).sum())
    neg_rx = int((df["rx_gibps_avg"] < 0).sum())
    neg_tx = int((df["tx_gibps_avg"] < 0).sum())
    inf_rx = int(np.isinf(df["rx_gibps_avg"]).sum())
    inf_tx = int(np.isinf(df["tx_gibps_avg"]).sum())

    passed = (
        sum(null_counts.values()) == 0
        and dup_count == 0
        and neg_rx == 0
        and neg_tx == 0
        and inf_rx == 0
        and inf_tx == 0
    )
    return {
        "passed": passed,
        "row_count": int(len(df)),
        "null_counts": null_counts,
        "duplicate_key_count": dup_count,
        "negative_values": {"rx": neg_rx, "tx": neg_tx},
        "infinite_values": {"rx": inf_rx, "tx": inf_tx},
    }


def validate_preprocessed_series(prep: dict) -> dict:
    """Validate chronological ordering, finiteness, and train-only scaling invariants."""
    series = prep["series"]
    t_idx = prep["t_indices"]
    split_step = prep["split_step"]
    train_scale = prep["train_scale"]

    is_finite = bool(np.all(np.isfinite(series)))
    is_non_neg = bool(np.all(series >= 0.0))
    is_chrono = bool(np.all(np.diff(t_idx) > 0)) if len(t_idx) > 1 else True
    expected_scale = max(float(np.max(series[:split_step])), 1.0)
    scale_matches_train_only = abs(train_scale - expected_scale) < 1e-5

    passed = is_finite and is_non_neg and is_chrono and scale_matches_train_only
    return {
        "passed": passed,
        "shape": list(series.shape),
        "split_step": int(split_step),
        "is_finite": is_finite,
        "is_non_negative": is_non_neg,
        "is_strictly_chronological": is_chrono,
        "scale_matches_train_only": scale_matches_train_only,
    }

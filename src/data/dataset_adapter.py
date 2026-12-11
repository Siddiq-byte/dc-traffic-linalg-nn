from pathlib import Path
import numpy as np
import torch

from src.data.alibaba_loader import ALIBABA_TRACE_META, load_alibaba_network_and_server
from src.data.preprocessing import preprocess_alibaba_traffic
from src.data.validation import validate_alibaba_dataframe, validate_preprocessed_series
from src.linalg_ops import analyze_traffic_svd
from src.models import (
    TrafficGRU,
    TrafficMLP,
    benchmark_svd_compression,
    calibrate_congestion_threshold,
    evaluate_predictions,
    make_window_dataset,
    train_model,
)


def run_alibaba_forecast_and_svd(
    data_dir: str | Path | None = None,
    aggregation: str = "cluster_rx_tx",
    top_k_entities: int = 15,
    lookback: int = 12,
    epochs: int = 20,
    svd_rank: int = 3,
    seed: int = 42,
) -> dict:
    """
    End-to-end real-world Alibaba trace pipeline:
      1. Load & validate hourly network + server topology tables.
      2. Preprocess into chronological (T, F) Gbps matrix without test leakage.
      3. Train & evaluate TrafficGRU vs TrafficMLP (forecasting + spike F1).
      4. Compute SVD spectrum & rank-k SVD+GRU compression benchmark.
    """
    raw_df, load_info = load_alibaba_network_and_server(data_dir=data_dir, join_server_topology=True)
    raw_val = validate_alibaba_dataframe(raw_df)

    prep = preprocess_alibaba_traffic(
        raw_df,
        aggregation=aggregation,
        top_k_entities=top_k_entities,
        train_ratio=0.80,
    )
    prep_val = validate_preprocessed_series(prep)

    series = prep["series"]
    scale = prep["train_scale"]
    cong_thresh = prep["congestion_thresh_gbps"]
    med_thresh = prep["med_thresh_gbps"]

    X, y = make_window_dataset(series / scale, lookback=lookback, horizon=1)
    # Align split index with prep["split_step"] so test windows only predict targets >= split_step
    split_w = max(1, prep["split_step"] - lookback)

    gru_res = train_model(
        TrafficGRU(series.shape[1], hidden_dim=64),
        X[:split_w],
        y[:split_w],
        epochs=epochs,
        use_peak_loss=True,
        high_norm_thresh=cong_thresh / scale,
        seed=seed,
    )
    mlp_res = train_model(
        TrafficMLP(lookback, series.shape[1], hidden_dim=128),
        X[:split_w],
        y[:split_w],
        epochs=epochs,
        use_peak_loss=True,
        high_norm_thresh=cong_thresh / scale,
        seed=seed,
    )

    with torch.no_grad():
        gru_tr = np.clip(gru_res["model"](torch.from_numpy(X[:split_w])).numpy() * scale, 0.0, None)
        gru_te = np.clip(gru_res["model"](torch.from_numpy(X[split_w:])).numpy() * scale, 0.0, None)
        mlp_tr = np.clip(mlp_res["model"](torch.from_numpy(X[:split_w])).numpy() * scale, 0.0, None)
        mlp_te = np.clip(mlp_res["model"](torch.from_numpy(X[split_w:])).numpy() * scale, 0.0, None)

    y_tr = y[:split_w] * scale
    y_te = y[split_w:] * scale

    tau_gru = calibrate_congestion_threshold(y_tr, gru_tr, cong_thresh)
    tau_mlp = calibrate_congestion_threshold(y_tr, mlp_tr, cong_thresh)

    gru_eval = evaluate_predictions(
        y_te, gru_te, congestion_threshold=cong_thresh, pred_threshold=tau_gru, med_threshold=med_thresh
    )
    mlp_eval = evaluate_predictions(
        y_te, mlp_te, congestion_threshold=cong_thresh, pred_threshold=tau_mlp, med_threshold=med_thresh
    )

    svd_train = analyze_traffic_svd(series[: prep["split_step"]], rank=svd_rank)
    svd_bench = benchmark_svd_compression(
        series,
        ranks=(2, 4, 8),
        lookback=min(lookback, 8),
        epochs=min(epochs, 12),
        seed=seed,
    )

    # Aggregate total cluster Rx+Tx timeline on test split for plotting
    test_actual_total = np.sum(y_te, axis=1).tolist()
    test_gru_total = np.sum(gru_te, axis=1).tolist()
    test_mlp_total = np.sum(mlp_te, axis=1).tolist()
    test_hours = prep["t_indices"][lookback + split_w : lookback + split_w + len(y_te)].tolist()

    return {
        "meta": ALIBABA_TRACE_META,
        "load_info": load_info,
        "raw_validation": raw_val,
        "prep_validation": prep_val,
        "prep_summary": {
            "aggregation": prep["aggregation"],
            "group_col": prep["group_col"],
            "num_entities": prep["num_entities"],
            "num_timesteps": int(series.shape[0]),
            "num_features": int(series.shape[1]),
            "train_steps": int(prep["split_step"]),
            "test_steps": int(series.shape[0] - prep["split_step"]),
            "train_scale_gbps": round(scale, 2),
            "med_thresh_gbps": round(med_thresh, 2),
            "high_thresh_gbps": round(cong_thresh, 2),
            "mean_gbps": round(float(np.mean(series)), 2),
            "p95_gbps": round(float(np.percentile(series, 95)), 2),
            "max_gbps": round(float(np.max(series)), 2),
        },
        "gru_eval": gru_eval,
        "mlp_eval": mlp_eval,
        "gru_train_ms": gru_res["train_ms"],
        "mlp_train_ms": mlp_res["train_ms"],
        "svd_train": svd_train,
        "svd_bench": svd_bench,
        "test_timeline": {
            "hours": test_hours,
            "actual_total_gbps": test_actual_total,
            "gru_total_gbps": test_gru_total,
            "mlp_total_gbps": test_mlp_total,
        },
    }

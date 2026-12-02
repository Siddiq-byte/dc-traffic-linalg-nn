"""
Offline One-Time Preprocessing, Training & Classification Report Generator.
Run once:
    python train_offline.py
Produces:
    artifacts/models/clos_forecaster.keras
    artifacts/models/clos_metadata.json
    artifacts/models/alibaba_forecaster.keras
    artifacts/models/alibaba_bundle.npz
    artifacts/models/alibaba_report.json
So that app.py loads the .keras models directly with ZERO retraining at runtime.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.alibaba_loader import ALIBABA_TRACE_META, is_alibaba_trace_available
from src.data.feature_engineering import build_alibaba_server_panel, extract_server_features_and_windows
from src.forecasters.keras_models import build_tcn_gru_mha_alibaba, build_tcn_gru_mha_clos
from src.forecasters.model_evaluation import evaluate_multihorizon_rx_tx
from src.linalg_ops import analyze_traffic_svd
from src.models import make_window_dataset
from src.topology import build_dc_fabric, generate_od_traffic_matrix, od_matrix_to_edge_loads, precompute_shortest_paths

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts" / "models"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def _congestion_classes(vals: np.ndarray, med_t: float, high_t: float) -> np.ndarray:
    return np.where(vals >= high_t, 2, np.where(vals >= med_t, 1, 0))


def train_and_save_clos_model():
    print("\n=== [1/2] Training Synthetic Clos TCN-GRU-MHA Forecaster (.keras) ===", flush=True)
    tf.keras.utils.set_random_seed(42)
    G, hosts = build_dc_fabric(preset="Pod-8H")
    p_cache = precompute_shortest_paths(G, hosts)

    scenarios = ["Link Failure", "Bursty", "Incast", "Hotspot", "Uniform"]
    X_all_tr, y_all_tr, X_all_te, y_all_te = [], [], [], []
    lookback = 12
    train_scales = []

    for idx_s, scen in enumerate(scenarios):
        T = generate_od_traffic_matrix(hosts, scenario=scen, timesteps=220, seed=42 + idx_s)
        obs = np.stack(
            [od_matrix_to_edge_loads(G, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache) for t in range(len(T))],
            axis=0,
        ).astype(np.float32)
        split_t = int(0.8 * len(obs))
        train_scales.append(float(np.max(obs[:split_t])))

    global_scale = max(max(train_scales), 1.0)
    for idx_s, scen in enumerate(scenarios):
        T = generate_od_traffic_matrix(hosts, scenario=scen, timesteps=220, seed=42 + idx_s)
        obs = np.stack(
            [od_matrix_to_edge_loads(G, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache) for t in range(len(T))],
            axis=0,
        ).astype(np.float32)
        X, y = make_window_dataset(obs / global_scale, lookback=lookback, horizon=1)
        split_w = int(0.8 * len(obs)) - lookback
        X_all_tr.append(X[:split_w]); y_all_tr.append(y[:split_w])
        X_all_te.append(X[split_w:]); y_all_te.append(y[split_w:])

    X_tr = np.concatenate(X_all_tr, axis=0)
    y_tr = np.concatenate(y_all_tr, axis=0)
    X_te = np.concatenate(X_all_te, axis=0)
    y_te = np.concatenate(y_all_te, axis=0)

    model = build_tcn_gru_mha_clos(lookback=lookback, num_edges=X_tr.shape[-1])
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=2e-3, weight_decay=1e-4), loss=keras.losses.Huber(delta=0.1))

    t0 = time.perf_counter()
    hist = model.fit(
        X_tr, y_tr,
        validation_data=(X_te, y_te),
        epochs=25,
        batch_size=32,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        ],
        verbose=0,
    )
    train_sec = round(time.perf_counter() - t0, 2)

    preds_gbps = np.clip(model.predict(X_te, verbose=0) * global_scale, 0.0, None)
    true_gbps = y_te * global_scale
    mae = float(np.mean(np.abs(preds_gbps - true_gbps)))
    rmse = float(np.sqrt(np.mean((preds_gbps - true_gbps) ** 2)))

    y_cls_true = _congestion_classes(true_gbps.ravel(), med_t=55.0, high_t=75.0)
    y_cls_pred = _congestion_classes(preds_gbps.ravel(), med_t=55.0, high_t=75.0)
    cls_rep_str = classification_report(y_cls_true, y_cls_pred, labels=[0, 1, 2], target_names=["Low", "Medium", "High"], zero_division=0)
    cls_rep_dict = classification_report(y_cls_true, y_cls_pred, labels=[0, 1, 2], target_names=["Low", "Medium", "High"], output_dict=True, zero_division=0)
    cm = confusion_matrix(y_cls_true, y_cls_pred, labels=[0, 1, 2]).tolist()

    model_path = ARTIFACT_DIR / "clos_forecaster.keras"
    model.save(model_path)

    meta = {
        "model_path": str(model_path),
        "architecture": "TCN_GRU_MHA_Clos (Causal Dilated Conv1D + GRU + MultiHeadAttention)",
        "global_scale_gbps": global_scale,
        "lookback": lookback,
        "train_sec": train_sec,
        "epochs_ran": len(hist.history["loss"]),
        "params": int(model.count_params()),
        "test_mae_gbps": round(mae, 3),
        "test_rmse_gbps": round(rmse, 3),
        "classification_report": cls_rep_dict,
        "confusion_matrix": cm,
    }
    (ARTIFACT_DIR / "clos_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved: {model_path} | Params: {meta['params']:,} | Train: {train_sec}s | MAE: {mae:.2f} Gbps | RMSE: {rmse:.2f} Gbps")
    print("\n--- Synthetic Clos 3-Class Congestion Classification Report ---")
    print(cls_rep_str)


def train_and_save_alibaba_model():
    ok, msg = is_alibaba_trace_available()
    if not ok:
        print(f"Skipping Alibaba offline training: {msg}")
        return

    print("\n=== [2/2] Preprocessing & Training Alibaba GPU v2026 TCN-GRU-MHA Forecaster (.keras) ===", flush=True)
    tf.keras.utils.set_random_seed(42)
    t_prep0 = time.perf_counter()
    panel = build_alibaba_server_panel(n_train_servers=100, n_unseen_servers=40, seed=42)
    data = extract_server_features_and_windows(panel, panel["train_servers"], lookback=12, horizon=6)
    unseen = extract_server_features_and_windows(panel, panel["unseen_servers"], lookback=12, horizon=6)
    prep_sec = round(time.perf_counter() - t_prep0, 2)

    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    # Fit scaler strictly on training split
    flat = X_tr.reshape(-1, X_tr.shape[-1]).astype(np.float64)
    mean = np.mean(flat, axis=0).astype(np.float32)
    std = np.where(np.std(flat, axis=0) < 1e-6, 1.0, np.std(flat, axis=0)).astype(np.float32)

    X_tr_s = ((X_tr - mean) / std).astype(np.float32)
    X_va_s = ((X_va - mean) / std).astype(np.float32)
    X_te_s = ((X_te - mean) / std).astype(np.float32)
    X_un_s = ((unseen["X_test"] - mean) / std).astype(np.float32)

    y_tr_log = np.log1p(np.clip(y_tr, 0.0, None))
    y_va_log = np.log1p(np.clip(y_va, 0.0, None))

    model = build_tcn_gru_mha_alibaba(lookback=12, num_features=X_tr.shape[-1], horizon=6)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=2e-3, weight_decay=1e-4), loss=keras.losses.Huber(delta=0.5))

    t0 = time.perf_counter()
    hist = model.fit(
        X_tr_s, y_tr_log,
        validation_data=(X_va_s, y_va_log),
        epochs=18,
        batch_size=512,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        ],
        verbose=0,
    )
    train_sec = round(time.perf_counter() - t0, 2)

    t_inf0 = time.perf_counter()
    pred_te = np.clip(np.expm1(np.clip(model.predict(X_te_s, verbose=0), -2.0, 10.0)), 0.0, None)
    infer_ms = round((time.perf_counter() - t_inf0) * 1000.0, 2)
    pred_un = np.clip(np.expm1(np.clip(model.predict(X_un_s, verbose=0), -2.0, 10.0)), 0.0, None)

    te_metrics = evaluate_multihorizon_rx_tx(y_te, pred_te, horizons=(1, 3, 6))
    un_metrics = evaluate_multihorizon_rx_tx(unseen["y_test"], pred_un, horizons=(1, 3, 6))

    # Classification report on simulated capacity thresholds (0.15 GiB/s Med, 0.50 GiB/s High) at H=1 RX
    med_t, high_t = 0.15, 0.50
    y_cls_true = _congestion_classes(y_te[:, 0, 0], med_t=med_t, high_t=high_t)
    y_cls_pred = _congestion_classes(pred_te[:, 0, 0], med_t=med_t, high_t=high_t)
    cls_rep_str = classification_report(y_cls_true, y_cls_pred, labels=[0, 1, 2], target_names=["Low", "Medium", "High"], zero_division=0)
    cls_rep_dict = classification_report(y_cls_true, y_cls_pred, labels=[0, 1, 2], target_names=["Low", "Medium", "High"], output_dict=True, zero_division=0)
    cm = confusion_matrix(y_cls_true, y_cls_pred, labels=[0, 1, 2]).tolist()

    # Precompute SVD on cluster matrix (train hours 0..107)
    svd_cluster = analyze_traffic_svd(panel["cluster_matrix_log1p"][:108], rank=4)

    model_path = ARTIFACT_DIR / "alibaba_forecaster.keras"
    model.save(model_path)

    # Save preprocessed test bundle so app.py never reads 5.39M Parquet rows at runtime
    np.savez(
        ARTIFACT_DIR / "alibaba_bundle.npz",
        scaler_mean=mean,
        scaler_std=std,
        X_test=X_te,
        y_test=y_te,
        pred_test=pred_te,
        meta_servers=np.asarray([m[0] for m in data["meta_test"]]),
        meta_t=np.asarray([m[1] for m in data["meta_test"]]),
        svd_singular_values=svd_cluster["singular_values"],
        svd_cumulative_energy=svd_cluster["cumulative_energy"],
        svd_approx=svd_cluster["approx_matrix"],
        svd_Vt_k=svd_cluster["Vt_k"],
        cluster_matrix_orig=panel["cluster_matrix_log1p"][:108],
    )

    rep_json = {
        "meta": ALIBABA_TRACE_META,
        "architecture": "TCN_GRU_MHA_Alibaba (Causal Dilated Conv1D + GRU + MultiHeadAttention + Dual RX/TX Heads)",
        "model_path": str(model_path),
        "params": int(model.count_params()),
        "prep_sec": prep_sec,
        "train_sec": train_sec,
        "infer_ms": infer_ms,
        "epochs_ran": len(hist.history["loss"]),
        "history": {k: [round(float(v), 6) for v in vals] for k, vals in hist.history.items()},
        "splits": {"train": int(len(X_tr)), "val": int(len(X_va)), "test": int(len(X_te)), "unseen_server_test": int(len(X_un_s))},
        "test_metrics_gibps": te_metrics,
        "unseen_server_metrics_gibps": un_metrics,
        "simulated_congestion_thresholds_gibps": {"medium": med_t, "high": high_t},
        "classification_report": cls_rep_dict,
        "confusion_matrix": cm,
        "feature_names": data["feature_names"],
        "svd_top4_energy_pct": round(float(svd_cluster["top_k_energy_pct"]), 2),
        "svd_recon_rmse": round(float(svd_cluster["recon_rmse"]), 4),
    }
    (ARTIFACT_DIR / "alibaba_report.json").write_text(json.dumps(rep_json, indent=2), encoding="utf-8")

    print(f"Saved: {model_path} | Params: {rep_json['params']:,} | Prep: {prep_sec}s | Train: {train_sec}s | Infer: {infer_ms}ms")
    print(f"H=1 RX -> {te_metrics['h1_rx']} | H=1 TX -> {te_metrics['h1_tx']}")
    print(f"H=6 RX -> {te_metrics['h6_rx']} | H=6 TX -> {te_metrics['h6_tx']}")
    print("\n--- Alibaba GPU v2026 H=1 RX Congestion Anticipation Classification Report (Sim Thresholds: Med>=0.15, High>=0.50 GiB/s) ---")
    print(cls_rep_str)


if __name__ == "__main__":
    train_and_save_clos_model()
    train_and_save_alibaba_model()

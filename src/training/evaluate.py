import json
from pathlib import Path
import numpy as np

from src.data.feature_engineering import build_alibaba_server_panel, extract_server_features_and_windows
from src.forecasters import (
    CausalTCN,
    MultiHorizonGRU,
    MultiHorizonMLP,
    TCNGRUAttention,
    count_parameters,
    evaluate_multihorizon_rx_tx,
)
from src.models import evaluate_predictions
from src.training.checkpoints import save_forecaster_checkpoint
from src.training.train import predict_gibps, train_forecaster


def _persistence_baseline(X: np.ndarray, horizon: int = 6) -> np.ndarray:
    """Last observed [rx, tx] repeated across horizon steps (undoing log1p on features 0,1)."""
    last_rx = np.expm1(X[:, -1, 0])
    last_tx = np.expm1(X[:, -1, 1])
    last_pair = np.stack([last_rx, last_tx], axis=-1)  # (N, 2)
    return np.repeat(last_pair[:, None, :], horizon, axis=1).astype(np.float32)


def run_full_alibaba_experiment(seed: int = 42, epochs: int = 24) -> dict:
    """
    Execute the complete Alibaba Cluster Trace GPU v2026 advanced modeling experiment:
      1. Build leak-free server panel & causal 25-feature sequences.
      2. Compare Persistence, MultiHorizonMLP, MultiHorizonGRU, CausalTCN, TCNGRUAttention.
      3. Evaluate horizons H=1, 3, 6 (RX & TX separately), unseen-server, unseen-cluster.
      4. Run feature-family ablation & loss comparison on validation split.
      5. Evaluate downstream simulated congestion anticipation.
      6. Save best checkpoint + metrics to artifacts/models/alibaba_traffic_forecaster/.
    """
    panel = build_alibaba_server_panel(n_train_servers=80, n_unseen_servers=30, seed=seed)
    print("[1/5] Built server panel", flush=True)
    data = extract_server_features_and_windows(panel, panel["train_servers"], lookback=12, horizon=6)
    unseen_srv_data = extract_server_features_and_windows(panel, panel["unseen_servers"], lookback=12, horizon=6)
    unseen_cl_data = extract_server_features_and_windows(panel, panel["unseen_cluster_servers"][:30], lookback=12, horizon=6)
    print(f"[2/5] Extracted windows: train={len(data['X_train'])}, val={len(data['X_val'])}, test={len(data['X_test'])}", flush=True)

    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    n_feat = X_tr.shape[-1]

    # 1. Persistence Baseline
    p_te = _persistence_baseline(X_te, horizon=6)
    model_results = {
        "Persistence": {
            "params": 0,
            "train_sec": 0.0,
            "infer_ms": 0.1,
            "test_metrics": evaluate_multihorizon_rx_tx(y_te, p_te),
            "unseen_server_metrics": evaluate_multihorizon_rx_tx(
                unseen_srv_data["y_test"], _persistence_baseline(unseen_srv_data["X_test"], 6)
            ),
            "unseen_cluster_metrics": evaluate_multihorizon_rx_tx(
                unseen_cl_data["y_test"], _persistence_baseline(unseen_cl_data["X_test"], 6)
            ),
        }
    }

    candidates = {
        "MLP": MultiHorizonMLP(12, n_feat, horizon=6, hidden_dim=128),
        "GRU": MultiHorizonGRU(n_feat, horizon=6, hidden_dim=64, num_layers=2),
        "CausalTCN": CausalTCN(n_feat, horizon=6, channels=48),
        "TCN-GRU-Attention": TCNGRUAttention(n_feat, horizon=6, tcn_channels=48, gru_hidden=64, num_layers=2),
    }

    trained_bundles = {}
    for name, mdl in candidates.items():
        print(f"[3/5] Training {name}...", flush=True)
        tr_res = train_forecaster(
            mdl, X_tr, y_tr, X_va, y_va,
            epochs=epochs, batch_size=512, lr=2e-3,
            loss_type="huber", use_log_target=True, patience=3, seed=seed,
        )
        pred_te, infer_ms = predict_gibps(tr_res["model"], X_te, tr_res["scaler_mean"], tr_res["scaler_std"], True)
        pred_us, _ = predict_gibps(tr_res["model"], unseen_srv_data["X_test"], tr_res["scaler_mean"], tr_res["scaler_std"], True)
        pred_uc, _ = predict_gibps(tr_res["model"], unseen_cl_data["X_test"], tr_res["scaler_mean"], tr_res["scaler_std"], True)

        model_results[name] = {
            "params": count_parameters(tr_res["model"]),
            "train_sec": tr_res["train_sec"],
            "infer_ms": infer_ms,
            "best_val_loss": tr_res["best_val_loss"],
            "epochs_ran": tr_res["epochs_ran"],
            "train_losses": tr_res["train_losses"],
            "val_losses": tr_res["val_losses"],
            "test_metrics": evaluate_multihorizon_rx_tx(y_te, pred_te),
            "unseen_server_metrics": evaluate_multihorizon_rx_tx(unseen_srv_data["y_test"], pred_us),
            "unseen_cluster_metrics": evaluate_multihorizon_rx_tx(unseen_cl_data["y_test"], pred_uc),
        }
        trained_bundles[name] = (tr_res, pred_te)

    # 2. Validation-Split Loss Comparison for TCN-GRU-Attention
    loss_ablation = {}
    for ltype, log_t in [("huber_log1p", True), ("mse_log1p", True), ("peak_mse_log1p", True), ("huber_raw", False)]:
        print(f"[4/5] Loss ablation {ltype}...", flush=True)
        m_l = TCNGRUAttention(n_feat, horizon=6, tcn_channels=48, gru_hidden=64, num_layers=2)
        r_l = train_forecaster(
            m_l, X_tr, y_tr, X_va, y_va,
            epochs=8, batch_size=512, lr=2e-3,
            loss_type=ltype.replace("_log1p", "").replace("_raw", ""),
            use_log_target=log_t, patience=3, seed=seed,
        )
        pv, _ = predict_gibps(r_l["model"], X_va, r_l["scaler_mean"], r_l["scaler_std"], log_t)
        loss_ablation[ltype] = evaluate_multihorizon_rx_tx(y_va, pv, horizons=(1, 6))

    # 3. Feature Family Ablation (on Validation Split, TCN-GRU-Attention)
    feature_groups = {
        "Temporal Only (17)": list(range(0, 17)),
        "Temporal + Server/ASW (21)": list(range(0, 21)),
        "Temporal + SVD (21)": list(range(0, 17)) + list(range(21, 25)),
        "Combined All (25)": list(range(0, 25)),
    }
    feature_ablation = {}
    for fg_name, idxs in feature_groups.items():
        print(f"[5/5] Feature ablation {fg_name}...", flush=True)
        m_f = TCNGRUAttention(len(idxs), horizon=6, tcn_channels=48, gru_hidden=64, num_layers=2)
        r_f = train_forecaster(
            m_f, X_tr[:, :, idxs], y_tr, X_va[:, :, idxs], y_va,
            epochs=8, batch_size=512, lr=2e-3, loss_type="huber", use_log_target=True, patience=3, seed=seed,
        )
        pv, _ = predict_gibps(r_f["model"], X_va[:, :, idxs], r_f["scaler_mean"], r_f["scaler_std"], True)
        feature_ablation[fg_name] = evaluate_multihorizon_rx_tx(y_va, pv, horizons=(1, 6))

    # 4. Simulated Downstream Congestion Anticipation (explicitly parameterised capacity)
    # Using simulated NIC threshold 0.50 GiB/s (~4.3 Gbps) at H=1 on RX
    sim_cap_thresh = 0.50
    best_tr, best_pred_te = trained_bundles["TCN-GRU-Attention"]
    cong_eval = evaluate_predictions(
        y_te[:, 0, 0],
        best_pred_te[:, 0, 0],
        congestion_threshold=sim_cap_thresh,
        pred_threshold=sim_cap_thresh,
        med_threshold=0.25,
    )

    # 5. Save primary TCN-GRU-Attention checkpoint & sample predictions
    cfg = {
        "model_class": "TCNGRUAttention",
        "num_features": n_feat,
        "lookback": 12,
        "horizon": 6,
        "tcn_channels": 48,
        "gru_hidden": 64,
        "num_layers": 2,
        "use_log_target": True,
        "loss_type": "huber",
        "seed": seed,
        "feature_names": data["feature_names"],
        "train_servers": panel["train_servers"],
        "unseen_servers": panel["unseen_servers"],
        "heldout_clusters": panel["heldout_clusters"],
    }
    history = {
        "train_losses": best_tr["train_losses"],
        "val_losses": best_tr["val_losses"],
    }
    full_summary = {
        "dataset_splits": {
            "train_samples": int(len(X_tr)),
            "val_samples": int(len(X_va)),
            "test_samples": int(len(X_te)),
            "unseen_server_test_samples": int(len(unseen_srv_data["X_test"])),
            "unseen_cluster_test_samples": int(len(unseen_cl_data["X_test"])),
        },
        "model_comparison": model_results,
        "loss_ablation_val": loss_ablation,
        "feature_ablation_val": feature_ablation,
        "simulated_congestion_rx_h1": {
            "simulated_capacity_gibps": sim_cap_thresh,
            "note": "Simulated NIC threshold on real Alibaba RX predictions; Alibaba trace has no physical link capacity labels.",
            "metrics": cong_eval,
        },
    }
    out_dir = save_forecaster_checkpoint(
        best_tr["model"],
        config=cfg,
        scaler_mean=best_tr["scaler_mean"],
        scaler_std=best_tr["scaler_std"],
        history=history,
        metrics=full_summary,
    )
    # Save a compact sample prediction slice for interactive dashboard inspection
    np.savez(
        Path(out_dir) / "sample_test_windows.npz",
        X_test=X_te[:300],
        y_test=y_te[:300],
        meta_servers=np.asarray([m[0] for m in data["meta_test"][:300]]),
        meta_t=np.asarray([m[1] for m in data["meta_test"][:300]]),
    )
    return full_summary

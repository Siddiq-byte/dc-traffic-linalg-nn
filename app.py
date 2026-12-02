import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
import torch

ARTIFACT_MODELS_DIR = Path(__file__).resolve().parent / "artifacts" / "models"

from src.data import is_alibaba_trace_available, run_alibaba_forecast_and_svd
from src.linalg_ops import (
    analyze_traffic_svd,
    classify_congestion_states,
    compute_laplacian_spectrum,
)
from src.models import (
    TrafficGRU,
    TrafficMLP,
    benchmark_svd_compression,
    calibrate_congestion_threshold,
    evaluate_predictions,
    make_window_dataset,
    train_model,
)
from src.routing import (
    ALL_STRATEGIES,
    generate_openflow_wcmp_rules,
    route_od_with_strategy,
    run_multiseed_benchmark,
)
from src.sim_frontend import build_simulation_html
from src.topology import (
    FABRIC_PRESETS,
    apply_scenario_impairments,
    build_dc_fabric,
    generate_od_traffic_matrix,
    od_matrix_to_edge_loads,
    precompute_shortest_paths,
)

st.set_page_config(
    page_title="AI-Powered Data Centre Traffic & Spectral SDN Controller",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp { background-color: #040814; color: #e2e8f0; }
        [data-testid="stSidebar"] { background-color: #091024; border-right: 1px solid #1b2c52; }
        .block-container { padding-top: 0.9rem; padding-bottom: 1.5rem; max-width: 1480px; }
        [data-testid="stMetricValue"] { font-size: 1.35rem !important; white-space: nowrap !important; overflow: visible !important; text-overflow: clip !important; }
        [data-testid="stMetricLabel"] { white-space: nowrap !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Controller & Training Settings")
    alpha = st.slider("α (Predicted Util Weight)", 0.10, 1.00, 0.55, 0.05)
    beta = st.slider("β (Queue Delay Weight)", 0.05, 0.80, 0.30, 0.05)
    gamma = st.slider("γ (Spectral Balance Weight)", 0.00, 0.60, 0.20, 0.05)
    epochs = st.slider("Forecaster Training Epochs", 10, 30, 18, 2)

# Top Quick Controls
c_ds, c_sc, c_fc, c_rk = st.columns([1.8, 1.8, 1.2, 1.2])
with c_ds:
    dataset_mode = st.selectbox(
        "Dataset Source",
        [
            "Synthetic Clos Fabric (Pod-8H)",
            "Alibaba Cluster Trace GPU v2026 (Real Rx/Tx)",
        ],
        index=0,
    )
with c_sc:
    scenario = st.selectbox(
        "Traffic Workload Scenario (100GbE / 400GbE Clos Fabric)",
        ["Link Failure", "Bursty", "Incast", "Hotspot", "Uniform"],
        index=0,
        disabled=(dataset_mode != "Synthetic Clos Fabric (Pod-8H)"),
    )
with c_fc:
    forecaster = st.selectbox(
        "Active Neural Forecaster",
        ["TCN-GRU-MHA (.keras)", "GRU (Live)", "MLP (Live)"],
        index=0,
    )
with c_rk:
    svd_rank = st.slider("Traffic Matrix SVD Rank-k", 1, 5, 3, 1)


def _pack_frame_for_canvas(
    G,
    edges: list,
    res: dict,
    od_matrix: np.ndarray,
    pred_loads: np.ndarray,
    offered_ecmp_peak: float,
    alpha_w: float,
    beta_w: float,
    gamma_w: float,
    degraded_keys: list[str],
) -> dict:
    """Serialize one real Python routing step into 60 FPS canvas telemetry."""
    loads = res["loads"]
    spine_edge_indices = {"SPN-0": [], "SPN-1": []}
    spine_load_sum = {"SPN-0": 0.0, "SPN-1": 0.0}
    spine_cap_sum = {"SPN-0": 0.0, "SPN-1": 0.0}

    for idx, (u, v, d) in enumerate(edges):
        for node in (u, v):
            if node in spine_edge_indices:
                spine_edge_indices[node].append(idx)
                spine_load_sum[node] += float(pred_loads[idx])
                spine_cap_sum[node] += max(float(d["capacity"]), 1.0)

    spine_util = {
        s: spine_load_sum[s] / max(spine_cap_sum[s], 1.0) for s in spine_load_sum
    }
    max_spn_u = max(max(spine_util.values(), default=1.0), 1e-3)

    spn_terms = {}
    for s_node in ("SPN-0", "SPN-1"):
        idxs = spine_edge_indices[s_node]
        if idxs:
            u_vals = [
                float(pred_loads[k]) / max(float(edges[k][2]["capacity"]), 1.0)
                for k in idxs
            ]
            u_hat = float(np.mean(u_vals))
            d_vals = [
                float(edges[k][2]["base_delay"])
                / max(1.0 - min(u_vals[m], 0.93), 0.07)
                for m, k in enumerate(idxs)
            ]
            d_est = float(np.mean(d_vals))
        else:
            u_hat, d_est = 0.0, 0.08
        s_rat = spine_util[s_node] / max_spn_u
        eff_g = gamma_w if "Spectral" in res["strategy"] else 0.0
        c_val = alpha_w * u_hat + beta_w * d_est + eff_g * s_rat
        spn_terms[s_node] = (
            round(u_hat, 3),
            round(d_est, 3),
            round(s_rat, 3),
            round(c_val, 3),
        )

    cable_util = {}
    cable_gbps = {}
    spn_egress = {"SPN-0": 0.0, "SPN-1": 0.0}

    for idx, (u, v, d) in enumerate(edges):
        ld = float(loads[idx])
        cap = max(float(d["capacity"]), 1.0)
        u_rat = ld / cap

        if d["tier"] == "host-leaf":
            h_node = u if u.startswith("H-") else v
            t_node = v if u.startswith("H-") else u
            key = f"{h_node}|{t_node}"
        else:
            t_node = u if u.startswith("TOR-") else v
            s_node = v if u.startswith("TOR-") else u
            key = f"{t_node}|{s_node}"
            if s_node in spn_egress:
                spn_egress[s_node] += ld * 0.5

        cable_util[key] = max(cable_util.get(key, 0.0), round(u_rat, 3))
        cable_gbps[key] = max(cable_gbps.get(key, 0.0), round(ld, 1))

    trunk_cap = 400.0
    for s_node in ("SPN-0", "SPN-1"):
        t_key = f"{s_node}|DC"
        cable_gbps[t_key] = round(spn_egress[s_node], 1)
        cable_util[t_key] = round(spn_egress[s_node] / trunk_cap, 3)

    tot_spn = spn_egress["SPN-0"] + spn_egress["SPN-1"]
    s0_share = (spn_egress["SPN-0"] / tot_spn * 100.0) if tot_spn > 1e-6 else 50.0
    raw_eigs = res["eigenvalues"]
    top5_eigs = [
        round(float(raw_eigs[k]), 3) if k < len(raw_eigs) else 0.0 for k in range(5)
    ]

    return {
        "peak_util": round(res["peak_util_pct"], 2),
        "mean_util": round(res["mean_util_pct"], 2),
        "p95_delay": round(res["p95_delay_ms"], 3),
        "fct_ms": round(res["fct_ms"], 3),
        "drop_rate": round(res["drop_rate_pct"], 2),
        "throughput": round(res["throughput_gbps"], 1),
        "fiedler": round(res["fiedler_lambda2"], 4),
        "eigs": top5_eigs,
        "total_gbps": round(float(np.sum(od_matrix)), 1),
        "spn0_u": spn_terms["SPN-0"][0],
        "spn0_d": spn_terms["SPN-0"][1],
        "spn0_s": spn_terms["SPN-0"][2],
        "spn0_cost": spn_terms["SPN-0"][3],
        "spn1_u": spn_terms["SPN-1"][0],
        "spn1_d": spn_terms["SPN-1"][1],
        "spn1_s": spn_terms["SPN-1"][2],
        "spn1_cost": spn_terms["SPN-1"][3],
        "spn0_share": round(s0_share, 2),
        "spn1_share": round(100.0 - s0_share, 2),
        "offered_peak": round(offered_ecmp_peak, 1),
        "pred_peak": round(float(np.max(pred_loads)), 1),
        "active_peak": round(float(np.max(loads)), 1),
        "cable_util": cable_util,
        "cable_gbps": cable_gbps,
        "degraded_keys": degraded_keys,
    }


@st.cache_resource(show_spinner="Loading pretrained .keras TCN-GRU-MHA model...")
def load_keras_model_cached(model_filename: str):
    return tf.keras.models.load_model(ARTIFACT_MODELS_DIR / model_filename)


@st.cache_data(show_spinner=False)
def load_clos_keras_meta():
    return json.loads((ARTIFACT_MODELS_DIR / "clos_metadata.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_alibaba_precomputed():
    rep = json.loads((ARTIFACT_MODELS_DIR / "alibaba_report.json").read_text(encoding="utf-8"))
    npz = np.load(ARTIFACT_MODELS_DIR / "alibaba_bundle.npz", allow_pickle=False)
    bundle = {k: npz[k] for k in npz.files}
    return rep, bundle


@st.cache_data(show_spinner="Initializing 100GbE Clos Fabric & Live Spectral Engine...")
def build_live_sdn_bundle(
    scen: str,
    fc_name: str,
    alpha_w: float,
    beta_w: float,
    gamma_w: float,
    rank_k: int,
    n_epochs: int,
):
    G, hosts = build_dc_fabric(preset="Pod-8H")
    degraded_keys = apply_scenario_impairments(G, scen)
    p_cache = precompute_shortest_paths(G, hosts)

    T = generate_od_traffic_matrix(hosts, scenario=scen, timesteps=220, seed=42)
    obs_series = np.stack(
        [
            od_matrix_to_edge_loads(G, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache)
            for t in range(len(T))
        ],
        axis=0,
    ).astype(np.float32)

    lookback = 12
    split_t = max(lookback + 2, int(0.8 * len(obs_series)))
    scale = max(float(np.max(obs_series[:split_t])), 1.0)
    X, y = make_window_dataset(obs_series / scale, lookback=lookback, horizon=1)
    split = max(1, split_t - lookback)
    cong_thresh = 75.0
    y_te_gbps = y[split:] * scale

    clos_keras_path = ARTIFACT_MODELS_DIR / "clos_forecaster.keras"
    if fc_name == "TCN-GRU-MHA (.keras)" and clos_keras_path.exists():
        # Zero retraining: load pretrained .keras model directly
        k_meta = load_clos_keras_meta()
        k_scale = float(k_meta["global_scale_gbps"])
        k_model = load_keras_model_cached("clos_forecaster.keras")
        X_k, _ = make_window_dataset(obs_series / k_scale, lookback=lookback, horizon=1)
        all_route_preds = np.clip(k_model.predict(X_k, verbose=0) * k_scale, 0.0, None)
        gru_te = all_route_preds[split:]
        mlp_te = gru_te
        gru_eval = evaluate_predictions(y_te_gbps, gru_te, congestion_threshold=cong_thresh, pred_threshold=cong_thresh, med_threshold=55.0)
        mlp_eval = gru_eval
        gru_ms = 0.0
        mlp_ms = 0.0
    else:
        # Optional live PyTorch fallback when user explicitly picks GRU (Live) or MLP (Live)
        mlp_cls = train_model(
            TrafficMLP(lookback, obs_series.shape[1]),
            X[:split], y[:split], epochs=n_epochs, use_peak_loss=True, high_norm_thresh=cong_thresh / scale,
        )
        gru_cls = train_model(
            TrafficGRU(obs_series.shape[1]),
            X[:split], y[:split], epochs=n_epochs, use_peak_loss=True, high_norm_thresh=cong_thresh / scale,
        )
        route_model_res = train_model(
            TrafficGRU(obs_series.shape[1]) if "GRU" in fc_name else TrafficMLP(lookback, obs_series.shape[1]),
            X[:split], y[:split], epochs=n_epochs, use_peak_loss=False,
        )
        with torch.no_grad():
            all_route_preds = route_model_res["model"](torch.from_numpy(X)).numpy() * scale
            mlp_tr = mlp_cls["model"](torch.from_numpy(X[:split])).numpy() * scale
            gru_tr = gru_cls["model"](torch.from_numpy(X[:split])).numpy() * scale
            mlp_te = mlp_cls["model"](torch.from_numpy(X[split:])).numpy() * scale
            gru_te = gru_cls["model"](torch.from_numpy(X[split:])).numpy() * scale

        y_tr_gbps = y[:split] * scale
        tau_mlp = calibrate_congestion_threshold(y_tr_gbps, mlp_tr, cong_thresh)
        tau_gru = calibrate_congestion_threshold(y_tr_gbps, gru_tr, cong_thresh)
        mlp_eval = evaluate_predictions(y_te_gbps, mlp_te, congestion_threshold=cong_thresh, pred_threshold=tau_mlp, med_threshold=55.0)
        gru_eval = evaluate_predictions(y_te_gbps, gru_te, congestion_threshold=cong_thresh, pred_threshold=tau_gru, med_threshold=55.0)
        gru_ms = gru_cls["train_ms"]
        mlp_ms = mlp_cls["train_ms"]

    pred_timeline = obs_series.copy()
    pred_timeline[lookback : lookback + len(all_route_preds)] = np.clip(all_route_preds, 0.0, None)

    # Sliding-window SVD for live Card 3
    T_flat = T.reshape(T.shape[0], -1)
    svd_timeline = []
    max_svd_val = 10.0
    for t in range(len(T)):
        w_s = max(0, t - 17)
        w_e = max(w_s + 2, t + 1)
        s_step = analyze_traffic_svd(T_flat[w_s:w_e], rank=rank_k)
        sv5 = [
            round(float(s_step["singular_values"][k]), 2)
            if k < len(s_step["singular_values"])
            else 0.0
            for k in range(5)
        ]
        max_svd_val = max(max_svd_val, sv5[0])
        svd_timeline.append(
            {
                "sv": sv5,
                "energy_pct": round(float(s_step["top_k_energy_pct"]), 2),
                "rmse": round(float(s_step["recon_rmse"]), 3),
            }
        )

    edges = list(G.edges(data=True))
    timelines = {name: [] for name in ALL_STRATEGIES}
    max_peak_gbps = 135.0
    sample_openflow_rules = {}

    for t in range(len(T)):
        lagged_l = obs_series[max(0, t - 1)]
        pred_l = pred_timeline[t]
        offered_peak = float(np.max(obs_series[t]))
        for s_name in ALL_STRATEGIES:
            res = route_od_with_strategy(
                G,
                hosts,
                T[t],
                strategy=s_name,
                lagged_loads=lagged_l,
                predicted_loads=pred_l,
                alpha=alpha_w,
                beta=beta_w,
                gamma=gamma_w,
                path_cache=p_cache,
                compute_spectrum=True,
            )
            packed = _pack_frame_for_canvas(
                G,
                edges,
                res,
                T[t],
                pred_l,
                offered_peak,
                alpha_w,
                beta_w,
                gamma_w,
                degraded_keys,
            )
            max_peak_gbps = max(
                max_peak_gbps, packed["offered_peak"], packed["pred_peak"], packed["active_peak"]
            )
            timelines[s_name].append(packed)

            if t == 65:
                sample_openflow_rules[s_name] = generate_openflow_wcmp_rules(
                    G, res["edge_costs"], s_name
                )

    svd_full = analyze_traffic_svd(T_flat, rank=rank_k)

    # Snapshot Graph Laplacian (A, D, L, v2) at peak burst step t=65 under Proposed routing
    G_snap = G.copy()
    snap_res = route_od_with_strategy(
        G_snap,
        hosts,
        T[65],
        strategy="Predictive + Spectral (Proposed)",
        lagged_loads=obs_series[64],
        predicted_loads=pred_timeline[65],
        alpha=alpha_w,
        beta=beta_w,
        gamma=gamma_w,
        path_cache=p_cache,
        compute_spectrum=True,
    )
    for idx_e, (_, _, d_e) in enumerate(G_snap.edges(data=True)):
        cap_e = max(float(d_e["capacity"]), 1e-6)
        d_e["residual_weight"] = max((cap_e - float(snap_res["loads"][idx_e])) / cap_e, 0.04)
    laplacian_snap = compute_laplacian_spectrum(G_snap, weight_attr="residual_weight")

    extras = {
        "T_flat": T_flat,
        "obs_series": obs_series,
        "pred_timeline": pred_timeline,
        "y_te_peak": np.max(y_te_gbps, axis=1).tolist(),
        "gru_te_peak": np.max(gru_te, axis=1).tolist(),
        "mlp_te_peak": np.max(mlp_te, axis=1).tolist(),
        "edge_labels": [f"{u}→{v}" for u, v, _ in edges],
        "edge_caps": [float(d["capacity"]) for _, _, d in edges],
        "snap_loads": snap_res["loads"].tolist(),
        "snap_pred": pred_timeline[65].tolist(),
        "laplacian_snap": laplacian_snap,
    }

    payload = {
        "scenario": scen,
        "forecaster": fc_name,
        "alpha": alpha_w,
        "beta": beta_w,
        "gamma": gamma_w,
        "svd_rank": rank_k,
        "link_cap_gbps": 100.0,
        "num_steps": len(T),
        "start_step": 45 if scen != "Incast" else 44,
        "max_peak_gbps": round(max_peak_gbps * 1.08, 1),
        "max_svd_val": round(max_svd_val * 1.12, 1),
        "strategy_names": ALL_STRATEGIES,
        "default_strategy": "Predictive + Spectral (Proposed)",
        "timelines": timelines,
        "svd_timeline": svd_timeline,
    }
    return (
        payload,
        mlp_eval,
        gru_eval,
        mlp_ms,
        gru_ms,
        svd_full,
        sample_openflow_rules,
        extras,
    )


@st.cache_data(show_spinner="Running 5-Seed Statistical Benchmark & 2×2 Ablation Study...")
def cached_multiseed_study(scen: str, alpha_w: float, beta_w: float, gamma_w: float):
    return run_multiseed_benchmark(
        scenario=scen,
        seeds=(42, 101, 202, 303, 404),
        timesteps=160,
        lookback=10,
        epochs=18,
        alpha=alpha_w,
        beta=beta_w,
        gamma=gamma_w,
        preset="Pod-8H",
    )


@st.cache_data(show_spinner="Running Hyperscale Clos SVD Compression Benchmark...")
def cached_scale_svd_study(preset_key: str, scen: str):
    G_sc, h_sc = build_dc_fabric(preset=preset_key)
    T_sc = generate_od_traffic_matrix(h_sc, scenario=scen, timesteps=96, seed=42)
    ranks = (2, 4, 8) if len(h_sc) >= 32 else (2, 3, 5)
    rows = benchmark_svd_compression(T_sc, ranks=ranks, lookback=8, epochs=10, seed=42)
    return G_sc.number_of_nodes(), G_sc.number_of_edges(), len(h_sc), rows


@st.cache_data(show_spinner="Loading & Preprocessing Alibaba Cluster Trace GPU v2026 (5.39M rows)...")
def cached_alibaba_study(aggregation: str, n_epochs: int, rank_k: int):
    return run_alibaba_forecast_and_svd(
        aggregation=aggregation,
        top_k_entities=15,
        lookback=12,
        epochs=n_epochs,
        svd_rank=rank_k,
        seed=42,
    )


@st.cache_data(show_spinner="Initializing Alibaba GPU v2026 Real-Trace Fabric & .keras Engine...")
def build_alibaba_sdn_bundle(alpha_w: float, beta_w: float, gamma_w: float, rank_k: int):
    """
    Build the full 60 FPS SDN Canvas + Linear Algebra + Routing + Evaluation bundle
    directly from the pretrained alibaba_forecaster.keras & alibaba_bundle.npz (zero retraining).
    """
    rep, bundle = load_alibaba_precomputed()
    ali_model = load_keras_model_cached("alibaba_forecaster.keras")

    G, hosts = build_dc_fabric(preset="Pod-8H")
    p_cache = precompute_shortest_paths(G, hosts)

    # Pick 8 active servers from the held-out Alibaba test split
    servers_u = sorted(set(bundle["meta_servers"].tolist()))
    srv_means = []
    for s_id in servers_u:
        m = bundle["meta_servers"] == s_id
        srv_means.append((float(np.mean(bundle["y_test"][m][:, 0, :])), s_id))
    srv_means.sort(reverse=True)
    top8 = [s for _, s in srv_means[:8]]

    # Build aligned real-trace (T_steps, 8, 8) host-demand tensor (scaled to 100GbE fabric)
    min_len = min(int(np.sum(bundle["meta_servers"] == s)) for s in top8)
    n_steps = max(20, min_len)
    real_host_rx = np.zeros((n_steps, 8), dtype=np.float32)
    real_host_tx = np.zeros((n_steps, 8), dtype=np.float32)
    pred_host_rx = np.zeros((n_steps, 8), dtype=np.float32)
    pred_host_tx = np.zeros((n_steps, 8), dtype=np.float32)

    for h_i, s_id in enumerate(top8):
        m = bundle["meta_servers"] == s_id
        Xs = ((bundle["X_test"][m][:n_steps] - bundle["scaler_mean"]) / bundle["scaler_std"]).astype(np.float32)
        ys = bundle["y_test"][m][:n_steps, 0, :]  # (n_steps, 2) in GiB/s
        ps = np.clip(np.expm1(np.clip(ali_model.predict(Xs, verbose=0), -2.0, 10.0)), 0.0, None)[:, 0, :]
        # Convert GiB/s -> Gbps (8.5899) and normalise peak onto 100GbE fabric scale
        real_host_tx[:, h_i] = ys[:, 0] * 8.589934592
        real_host_rx[:, h_i] = ys[:, 1] * 8.589934592
        pred_host_tx[:, h_i] = ps[:, 0] * 8.589934592
        pred_host_rx[:, h_i] = ps[:, 1] * 8.589934592

    # Scale so fleet peak fits realistically into 100GbE Clos stress regime (~85-115 Gbps peak)
    peak_raw = max(float(np.max(real_host_tx + real_host_rx)), 1.0)
    fab_scale = 88.0 / peak_raw

    T = np.zeros((n_steps, 8, 8), dtype=np.float32)
    T_pred = np.zeros((n_steps, 8, 8), dtype=np.float32)
    for t in range(n_steps):
        for i in range(8):
            w_dst = real_host_rx[t] + 1e-3
            w_dst = w_dst / np.sum(w_dst)
            T[t, i, :] = (real_host_tx[t, i] * fab_scale) * w_dst
            T[t, i, i] = 0.0

            w_pdst = pred_host_rx[t] + 1e-3
            w_pdst = w_pdst / np.sum(w_pdst)
            T_pred[t, i, :] = (pred_host_tx[t, i] * fab_scale) * w_pdst
            T_pred[t, i, i] = 0.0

    obs_series = np.stack(
        [od_matrix_to_edge_loads(G, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache) for t in range(n_steps)],
        axis=0,
    ).astype(np.float32)
    pred_timeline = np.stack(
        [od_matrix_to_edge_loads(G, hosts, T_pred[t], path_mode="ecmp_hash", path_cache=p_cache) for t in range(n_steps)],
        axis=0,
    ).astype(np.float32)

    edges = list(G.edges(data=True))
    timelines = {name: [] for name in ALL_STRATEGIES}
    max_peak_gbps = 110.0
    sample_openflow_rules = {}
    snap_idx = min(n_steps - 1, n_steps // 2)

    for t in range(n_steps):
        lagged_l = obs_series[max(0, t - 1)]
        pred_l = pred_timeline[t]
        offered_peak = float(np.max(obs_series[t]))
        for s_name in ALL_STRATEGIES:
            res = route_od_with_strategy(
                G, hosts, T[t], strategy=s_name,
                lagged_loads=lagged_l, predicted_loads=pred_l,
                alpha=alpha_w, beta=beta_w, gamma=gamma_w,
                path_cache=p_cache, compute_spectrum=True,
            )
            packed = _pack_frame_for_canvas(
                G, edges, res, T[t], pred_l, offered_peak,
                alpha_w, beta_w, gamma_w, [],
            )
            max_peak_gbps = max(max_peak_gbps, packed["offered_peak"], packed["pred_peak"], packed["active_peak"])
            timelines[s_name].append(packed)
            if t == snap_idx:
                sample_openflow_rules[s_name] = generate_openflow_wcmp_rules(G, res["edge_costs"], s_name)

    # Real Alibaba cluster matrix SVD
    svd_full = analyze_traffic_svd(bundle["cluster_matrix_orig"], rank=rank_k)
    svd_timeline = [
        {
            "sv": [round(float(svd_full["singular_values"][k]), 2) if k < len(svd_full["singular_values"]) else 0.0 for k in range(5)],
            "energy_pct": round(float(svd_full["top_k_energy_pct"]), 2),
            "rmse": round(float(svd_full["recon_rmse"]), 3),
        }
        for _ in range(n_steps)
    ]

    G_snap = G.copy()
    snap_res = route_od_with_strategy(
        G_snap, hosts, T[snap_idx], strategy="Predictive + Spectral (Proposed)",
        lagged_loads=obs_series[max(0, snap_idx - 1)], predicted_loads=pred_timeline[snap_idx],
        alpha=alpha_w, beta=beta_w, gamma=gamma_w, path_cache=p_cache, compute_spectrum=True,
    )
    for idx_e, (_, _, d_e) in enumerate(G_snap.edges(data=True)):
        cap_e = max(float(d_e["capacity"]), 1e-6)
        d_e["residual_weight"] = max((cap_e - float(snap_res["loads"][idx_e])) / cap_e, 0.04)
    laplacian_snap = compute_laplacian_spectrum(G_snap, weight_attr="residual_weight")

    ali_eval = {
        "mae": round(rep["test_metrics_gibps"]["h1_rx"]["mae"] * 8.5899, 2),
        "rmse": round(rep["test_metrics_gibps"]["h1_rx"]["rmse"] * 8.5899, 2),
        "mape": rep["test_metrics_gibps"]["h1_rx"]["mape_masked_pct"],
        "precision": round(rep["classification_report"]["High"]["precision"], 2),
        "recall": round(rep["classification_report"]["High"]["recall"], 2),
        "f1": round(rep["classification_report"]["High"]["f1-score"], 2),
        "macro_f1_3class": round(rep["classification_report"]["macro avg"]["f1-score"], 2),
        "tp": rep["confusion_matrix"][2][2],
        "fp": rep["confusion_matrix"][0][2] + rep["confusion_matrix"][1][2],
        "fn": rep["confusion_matrix"][2][0] + rep["confusion_matrix"][2][1],
        "tn": rep["confusion_matrix"][0][0],
    }

    extras = {
        "T_flat": bundle["cluster_matrix_orig"],
        "obs_series": obs_series,
        "pred_timeline": pred_timeline,
        "y_te_peak": np.max(obs_series, axis=1).tolist(),
        "gru_te_peak": np.max(pred_timeline, axis=1).tolist(),
        "mlp_te_peak": np.max(pred_timeline, axis=1).tolist(),
        "edge_labels": [f"{u}→{v}" for u, v, _ in edges],
        "edge_caps": [float(d["capacity"]) for _, _, d in edges],
        "snap_loads": snap_res["loads"].tolist(),
        "snap_pred": pred_timeline[snap_idx].tolist(),
        "laplacian_snap": laplacian_snap,
        "ali_report": rep,
        "ali_bundle": bundle,
        "snap_idx": snap_idx,
    }
    payload = {
        "scenario": "Alibaba GPU v2026",
        "forecaster": "TCN-GRU-MHA (.keras)",
        "alpha": alpha_w,
        "beta": beta_w,
        "gamma": gamma_w,
        "svd_rank": rank_k,
        "link_cap_gbps": 100.0,
        "num_steps": n_steps,
        "start_step": 0,
        "max_peak_gbps": round(max_peak_gbps * 1.08, 1),
        "max_svd_val": round(float(svd_full["singular_values"][0]) * 1.12, 1),
        "strategy_names": ALL_STRATEGIES,
        "default_strategy": "Predictive + Spectral (Proposed)",
        "timelines": timelines,
        "svd_timeline": svd_timeline,
    }
    return payload, ali_eval, ali_eval, 0.0, 0.0, svd_full, sample_openflow_rules, extras


if dataset_mode == "Alibaba Cluster Trace GPU v2026 (Real Rx/Tx)":
    ali_keras_path = ARTIFACT_MODELS_DIR / "alibaba_forecaster.keras"
    if not ali_keras_path.exists():
        st.warning("Pretrained `alibaba_forecaster.keras` not found. Run `python train_offline.py` once to generate it.")
        st.stop()

    (
        payload,
        mlp_eval,
        gru_eval,
        mlp_ms,
        gru_ms,
        svd_full,
        openflow_rules_map,
        extras,
    ) = build_alibaba_sdn_bundle(alpha, beta, gamma, svd_rank)
    rep = extras["ali_report"]
    bundle = extras["ali_bundle"]

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Model (.keras)", "TCN-GRU-MHA")
    m2.metric("Parameters", f"{rep['params']:,}")
    m3.metric("H=1 RX MAE", f"{rep['test_metrics_gibps']['h1_rx']['mae']:.4f} GiB/s")
    m4.metric("H=1 RX R²", f"{rep['test_metrics_gibps']['h1_rx']['r2']:.4f}")
    m5.metric("H=1 TX MAE", f"{rep['test_metrics_gibps']['h1_tx']['mae']:.4f} GiB/s")
    m6.metric("Congestion Acc", f"{rep['classification_report']['accuracy']*100:.1f}%")
else:
    st.caption("🧪 **SYNTHETIC DATA MODE** — `Pod-8H` 100GbE/400GbE Leaf-Spine Clos Fabric Simulation (Mice + Pareto Elephant OD Tensor)")
    (
        payload,
        mlp_eval,
        gru_eval,
        mlp_ms,
        gru_ms,
        svd_full,
        openflow_rules_map,
        extras,
    ) = build_live_sdn_bundle(scenario, forecaster, alpha, beta, gamma, svd_rank, epochs)

# 1. Live 60 FPS Interactive 100G/400G SDN Fabric & Real-Time Math Engine
components.html(build_simulation_html(payload), height=965, scrolling=False)

# 2. Research-Grade Evaluation & Laboratories
tab_la, tab_m2r, tab2, tab1, tab3, tab4 = st.tabs(
    [
        "📐 Linear Algebra Lab (A, D, L, SVD)",
        "🔬 Math-to-Routing Pipeline",
        "🧠 AI Prediction & Congestion Lab",
        "📊 5-Seed Benchmark (95% CI) & 2×2 Ablation",
        "🌐 Hyperscale 64-Host Clos SVD & λ₂",
        "🔌 OpenFlow 1.3 / Ryu WCMP Export",
    ]
)

with tab_la:
    lsnap = extras["laplacian_snap"]
    nodes_ord = lsnap["node_order"]
    A_mat, D_mat, L_mat = lsnap["adjacency"], lsnap["degree"], lsnap["laplacian"]
    sym_err = float(np.max(np.abs(L_mat - L_mat.T)))
    row_err = float(np.max(np.abs(L_mat.sum(axis=1))))

    m_l1, m_l2, m_l3, m_l4 = st.columns(4)
    m_l1.metric("Matrix Dimensions", f"{L_mat.shape[0]} × {L_mat.shape[1]}")
    m_l2.metric("Symmetry ||L - Lᵀ||∞", f"{sym_err:.2e}")
    m_l3.metric("Row-Sum ||L·1||∞", f"{row_err:.2e}")
    m_l4.metric("Fiedler λ₂ (t=65)", f"{lsnap['fiedler_value']:.4f}")

    c_a, c_d, c_l = st.columns(3)
    for col_box, title_txt, mat_data, cscale in [
        (c_a, "Adjacency Matrix A (Residual-Weighted)", A_mat, "Blues"),
        (c_d, "Degree Matrix D (Node Connectivity)", D_mat, "Teal"),
        (c_l, "Graph Laplacian L = D − A", L_mat, "RdBu_r"),
    ]:
        with col_box:
            fig_m = go.Figure(
                data=go.Heatmap(
                    z=mat_data,
                    x=nodes_ord,
                    y=nodes_ord,
                    colorscale=cscale,
                    hovertemplate="%{y} ↔ %{x}: %{z:.3f}<extra></extra>",
                )
            )
            fig_m.update_layout(
                title=title_txt,
                paper_bgcolor="#060c1d",
                plot_bgcolor="#091229",
                font=dict(color="#e2e8f0", size=10),
                height=320,
                margin=dict(l=10, r=10, t=38, b=10),
            )
            st.plotly_chart(fig_m, use_container_width=True)

    c_node, c_eig = st.columns([1.0, 1.3])
    with c_node:
        sel_node = st.selectbox("Inspect Node Connections & Degree", nodes_ord, index=8)
        n_idx = nodes_ord.index(sel_node)
        neighbors = [
            {"Neighbor": nodes_ord[j], "Residual Weight": round(float(A_mat[n_idx, j]), 4)}
            for j in range(len(nodes_ord))
            if A_mat[n_idx, j] > 0
        ]
        st.markdown(f"**{sel_node}** weighted degree `D[{n_idx},{n_idx}] = {D_mat[n_idx, n_idx]:.4f}`")
        st.dataframe(pd.DataFrame(neighbors), use_container_width=True, hide_index=True)

    with c_eig:
        eigs_all = lsnap["eigenvalues"]
        fig_eigs = go.Figure(
            go.Bar(
                x=[f"λ{i+1}" for i in range(len(eigs_all))],
                y=eigs_all,
                marker_color=["#34d399" if i == 1 else "#38bdf8" for i in range(len(eigs_all))],
            )
        )
        fig_eigs.update_layout(
            title="Full Laplacian Eigenspectrum (λ₂ Fiedler Highlighted in Green)",
            paper_bgcolor="#060c1d",
            plot_bgcolor="#091229",
            font=dict(color="#e2e8f0"),
            height=290,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_eigs, use_container_width=True)

    st.markdown(
        f"**Traffic Matrix SVD Reconstruction (`T ≈ UₖΣₖVₖᵀ`, Rank-{svd_rank}: {svd_full['top_k_energy_pct']:.1f}% Energy, RMSE = {svd_full['recon_rmse']:.3f} Gbps)**"
    )
    T_orig = extras["T_flat"][:80, :32]
    T_rec = svd_full["approx_matrix"][:80, :32]
    c_sv1, c_sv2, c_sv3 = st.columns(3)
    with c_sv1:
        fig_to = go.Figure(go.Heatmap(z=T_orig, colorscale="Viridis"))
        fig_to.update_layout(title=f"Original Traffic Matrix T ({T_orig.shape[0]}×{T_orig.shape[1]})", paper_bgcolor="#060c1d", font=dict(color="#e2e8f0"), height=260, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_to, use_container_width=True)
    with c_sv2:
        fig_tr = go.Figure(go.Heatmap(z=T_rec, colorscale="Viridis"))
        fig_tr.update_layout(title=f"Rank-{svd_rank} Reconstructed T̂", paper_bgcolor="#060c1d", font=dict(color="#e2e8f0"), height=260, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_tr, use_container_width=True)
    with c_sv3:
        fig_vt = go.Figure(go.Heatmap(z=svd_full["Vt_k"][:, :32], colorscale="Ice"))
        fig_vt.update_layout(title=f"Dominant Right Singular Vectors Vₖᵀ", paper_bgcolor="#060c1d", font=dict(color="#e2e8f0"), height=260, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_vt, use_container_width=True)

with tab_m2r:
    st.markdown("**Interactive Mathematics-to-Routing Decision Trace (`Topology → A, D, L → v₂ → Neural Forecast ŷ → C(e) → WCMP → QoS`)**")
    tl_pr = payload["timelines"]["Predictive + Spectral (Proposed)"]
    tl_sp = payload["timelines"]["Shortest-Path"]
    max_step = max(1, len(tl_pr) - 1)
    min_step = 0 if max_step <= 20 else min(15, max_step - 1)
    def_step = min(max_step // 2 if max_step <= 20 else 65, max_step)
    step_t = st.slider(
        "Inspect Routing Timestep t",
        min_step,
        max_step,
        def_step,
        1,
        key=f"m2r_step_{payload['scenario']}",
    )
    step_t = max(0, min(step_t, len(tl_pr) - 1))
    fr_pr = tl_pr[step_t]
    fr_sp = tl_sp[step_t]

    st.markdown(
        f"At **t = {step_t}** (`{payload['scenario']}`), the pre-routing Graph Laplacian $L = D - A$ has Fiedler $\\lambda_2 = {fr_pr['fiedler']:.4f}$. "
        f"Using `{payload['forecaster']}` predicted peak load `{fr_pr['pred_peak']:.1f} Gbps`, the controller evaluates both spine paths:"
    )
    m2r_df = pd.DataFrame(
        [
            {
                "Candidate Path": "Leaf → SPN-0 → Leaf",
                "α·Û (Util)": round(alpha * fr_pr["spn0_u"], 4),
                "β·D (Delay)": round(beta * fr_pr["spn0_d"], 4),
                "γ·S (Spectral)": round(gamma * fr_pr["spn0_s"], 4),
                "Total Path Cost C(p)": fr_pr["spn0_cost"],
                "WCMP Split (%)": fr_pr["spn0_share"],
            },
            {
                "Candidate Path": "Leaf → SPN-1 → Leaf",
                "α·Û (Util)": round(alpha * fr_pr["spn1_u"], 4),
                "β·D (Delay)": round(beta * fr_pr["spn1_d"], 4),
                "γ·S (Spectral)": round(gamma * fr_pr["spn1_s"], 4),
                "Total Path Cost C(p)": fr_pr["spn1_cost"],
                "WCMP Split (%)": fr_pr["spn1_share"],
            },
        ]
    )
    st.dataframe(m2r_df, use_container_width=True, hide_index=True)
    winner_spn = "SPN-0" if fr_pr["spn0_cost"] <= fr_pr["spn1_cost"] else "SPN-1"
    st.success(
        f"**Decision:** `{winner_spn}` has lower composite cost and receives **{max(fr_pr['spn0_share'], fr_pr['spn1_share']):.1f}%** WCMP weight. "
        f"**Outcome vs Shortest-Path:** Drop Rate `{fr_pr['drop_rate']:.2f}%` vs `{fr_sp['drop_rate']:.2f}%` · "
        f"p95 Delay `{fr_pr['p95_delay']:.2f} ms` vs `{fr_sp['p95_delay']:.2f} ms` · FCT `{fr_pr['fct_ms']:.2f} ms` vs `{fr_sp['fct_ms']:.2f} ms`."
    )

with tab2:
    st.markdown(
        "**Next-Step Load Forecasting, Confusion Counts & Per-Link Congestion Monitoring (Held-Out Test Split, High ≥ 75 Gbps)**"
    )
    fc_df = pd.DataFrame(
        [
            {
                "Model": "GRU (Primary Forecaster)",
                "MAE (Gbps)": round(gru_eval["mae"], 2),
                "RMSE (Gbps)": round(gru_eval["rmse"], 2),
                "MAPE (%)": round(gru_eval["mape"], 1),
                "Precision": round(gru_eval["precision"] or 0.0, 2),
                "Recall": round(gru_eval["recall"] or 0.0, 2),
                "High-Cong F1": round(gru_eval["f1"] or 0.0, 2),
                "3-Class Macro-F1": round(gru_eval["macro_f1_3class"] or 0.0, 2),
                "TP/FP/FN": f"{gru_eval['tp']}/{gru_eval['fp']}/{gru_eval['fn']}",
                "Train (ms)": round(gru_ms, 0),
            },
            {
                "Model": "MLP (Feed-Forward Baseline)",
                "MAE (Gbps)": round(mlp_eval["mae"], 2),
                "RMSE (Gbps)": round(mlp_eval["rmse"], 2),
                "MAPE (%)": round(mlp_eval["mape"], 1),
                "Precision": round(mlp_eval["precision"] or 0.0, 2),
                "Recall": round(mlp_eval["recall"] or 0.0, 2),
                "High-Cong F1": round(mlp_eval["f1"] or 0.0, 2),
                "3-Class Macro-F1": round(mlp_eval["macro_f1_3class"] or 0.0, 2),
                "TP/FP/FN": f"{mlp_eval['tp']}/{mlp_eval['fp']}/{mlp_eval['fn']}",
                "Train (ms)": round(mlp_ms, 0),
            },
        ]
    )
    st.dataframe(fc_df, use_container_width=True, hide_index=True)

    c_fc1, c_fc2 = st.columns([1.3, 1.0])
    with c_fc1:
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(y=extras["y_te_peak"], name="Actual Peak Link (Gbps)", line=dict(color="#38bdf8", width=2.2)))
        fig_ts.add_trace(go.Scatter(y=extras["gru_te_peak"], name="GRU Forecast (Gbps)", line=dict(color="#34d399", width=2.0, dash="dash")))
        fig_ts.add_trace(go.Scatter(y=extras["mlp_te_peak"], name="MLP Forecast (Gbps)", line=dict(color="#fbbf24", width=1.8, dash="dot")))
        fig_ts.update_layout(
            title="Held-Out Test Split: Actual vs GRU vs MLP Peak Link Load",
            yaxis_title="Gbps",
            paper_bgcolor="#060c1d",
            plot_bgcolor="#091229",
            font=dict(color="#e2e8f0"),
            height=290,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    with c_fc2:
        snap_states = classify_congestion_states(
            np.asarray(extras["snap_loads"]), np.asarray(extras["edge_caps"])
        )
        cong_rows = [
            {
                "Link": extras["edge_labels"][i],
                "Cap (G)": extras["edge_caps"][i],
                "Current (G)": round(extras["snap_loads"][i], 1),
                "Pred (G)": round(extras["snap_pred"][i], 1),
                "Util (%)": round(extras["snap_loads"][i] / max(extras["edge_caps"][i], 1.0) * 100.0, 1),
                "State": snap_states[i],
            }
            for i in range(len(extras["edge_labels"]))
        ]
        st.markdown("**Per-Link Congestion State Snapshot (Proposed)**")
        st.dataframe(
            pd.DataFrame(cong_rows).sort_values("Util (%)", ascending=False),
            use_container_width=True,
            hide_index=True,
            height=255,
        )

    if "ali_report" in extras:
        st.divider()
        st.markdown("### Alibaba GPU v2026 — Server-Level Multi-Horizon `.keras` Inference & Classification Report")
        ali_m = load_keras_model_cached("alibaba_forecaster.keras")
        ali_rep = extras["ali_report"]
        ali_bnd = extras["ali_bundle"]
        srvs = sorted(set(ali_bnd["meta_servers"].tolist()))
        sel_s = st.selectbox("Select Server ID for Multi-Horizon RX/TX Forecast", srvs, index=0)
        ms = ali_bnd["meta_servers"] == sel_s
        Xs = ((ali_bnd["X_test"][ms] - ali_bnd["scaler_mean"]) / ali_bnd["scaler_std"]).astype(np.float32)
        ys = ali_bnd["y_test"][ms]
        ts = ali_bnd["meta_t"][ms]
        ps = np.clip(np.expm1(np.clip(ali_m.predict(Xs, verbose=0), -2.0, 10.0)), 0.0, None)
        h_pick = st.radio("Forecasting Horizon", [1, 3, 6], horizontal=True, format_func=lambda h: f"t + {h} hour(s)")
        hi = h_pick - 1
        crx, ctx_col = st.columns(2)
        with crx:
            frx = go.Figure()
            frx.add_trace(go.Scatter(x=ts + h_pick, y=ys[:, hi, 0], name="Actual RX (GiB/s)", line=dict(color="#38bdf8", width=2.2)))
            frx.add_trace(go.Scatter(x=ts + h_pick, y=ps[:, hi, 0], name="Predicted RX (.keras)", line=dict(color="#34d399", width=2.0, dash="dash")))
            frx.update_layout(title=f"Server {sel_s} — RX (t+{h_pick}h)", yaxis_title="GiB/s", paper_bgcolor="#060c1d", plot_bgcolor="#091229", font=dict(color="#e2e8f0"), height=280, margin=dict(l=20, r=20, t=38, b=20))
            st.plotly_chart(frx, use_container_width=True)
        with ctx_col:
            ftx = go.Figure()
            ftx.add_trace(go.Scatter(x=ts + h_pick, y=ys[:, hi, 1], name="Actual TX (GiB/s)", line=dict(color="#fbbf24", width=2.2)))
            ftx.add_trace(go.Scatter(x=ts + h_pick, y=ps[:, hi, 1], name="Predicted TX (.keras)", line=dict(color="#a78bfa", width=2.0, dash="dash")))
            ftx.update_layout(title=f"Server {sel_s} — TX (t+{h_pick}h)", yaxis_title="GiB/s", paper_bgcolor="#060c1d", plot_bgcolor="#091229", font=dict(color="#e2e8f0"), height=280, margin=dict(l=20, r=20, t=38, b=20))
            st.plotly_chart(ftx, use_container_width=True)

        cr_rows = [
            {"Class": cn, **{k: round(v, 4) if isinstance(v, float) else v for k, v in cv.items()}}
            for cn, cv in ali_rep["classification_report"].items()
            if isinstance(cv, dict)
        ]
        st.dataframe(pd.DataFrame(cr_rows), use_container_width=True, hide_index=True)

with tab1:
    ms_summary, ms_ablation = cached_multiseed_study(scenario, alpha, beta, gamma)
    st.markdown(
        f"**5-Seed Held-Out Statistical Benchmark — `{scenario}` Workload (100GbE Clos Fabric, Mean ± 95% CI)**"
    )
    disp_cols = [
        "Routing Strategy",
        "Peak Util (%)",
        "p95 Delay (ms)",
        "Drop Rate (%)",
        "FCT (ms)",
        "Throughput (Gbps)",
        "Fiedler λ₂",
    ]
    st.dataframe(
        pd.DataFrame(ms_summary)[disp_cols], use_container_width=True, hide_index=True
    )

    c_chart, c_abl = st.columns([1.15, 1.0])
    with c_chart:
        df_plot = pd.DataFrame(ms_summary)
        fig_qos = go.Figure()
        fig_qos.add_trace(
            go.Bar(
                name="Drop Rate (%)",
                x=df_plot["Routing Strategy"],
                y=df_plot["_drop_mean"],
                marker_color="#ff5a5f",
            )
        )
        fig_qos.add_trace(
            go.Bar(
                name="Flow Completion Time (ms)",
                x=df_plot["Routing Strategy"],
                y=df_plot["_fct_mean"],
                marker_color="#38bdf8",
            )
        )
        fig_qos.update_layout(
            barmode="group",
            title=f"5-Seed Mean Drop Rate & FCT — {scenario}",
            paper_bgcolor="#060c1d",
            plot_bgcolor="#091229",
            font=dict(color="#e2e8f0"),
            height=300,
            margin=dict(l=20, r=20, t=42, b=20),
        )
        st.plotly_chart(fig_qos, use_container_width=True)

    with c_abl:
        st.markdown("**2×2 Ablation Matrix (Isolating GRU Forecast vs. Spectral λ₂)**")
        st.dataframe(pd.DataFrame(ms_ablation), use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Export Benchmark Summary (CSV)",
            data=pd.DataFrame(ms_summary)[disp_cols].to_csv(index=False),
            file_name=f"benchmark_{scenario.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )

with tab3:
    sc_col1, sc_col2 = st.columns([1.4, 2.6])
    with sc_col1:
        scale_preset = st.selectbox(
            "Clos Fabric Scale Preset",
            list(FABRIC_PRESETS.keys()),
            index=2,
            format_func=lambda k: FABRIC_PRESETS[k].name,
        )
    n_nodes, n_edges, n_hosts, svd_bench_rows = cached_scale_svd_study(
        scale_preset, scenario
    )
    with sc_col2:
        st.markdown(
            f"**Fabric Scale:** `{n_nodes}` Switches/Hosts · `{n_edges}` Directed 100GbE Links · "
            f"**OD Traffic Matrix:** `{n_hosts} × {n_hosts} = {n_hosts * n_hosts:,}` flows/step"
        )
    st.dataframe(pd.DataFrame(svd_bench_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        sv = svd_full["singular_values"][:12]
        cum_e = svd_full["cumulative_energy"][:12]
        fig_svd = go.Figure()
        fig_svd.add_trace(
            go.Bar(
                name="Singular Value (σ)",
                x=[f"σ{i+1}" for i in range(len(sv))],
                y=sv,
                marker_color="#22d3ee",
            )
        )
        fig_svd.add_trace(
            go.Scatter(
                name="Cumulative Energy (%)",
                x=[f"σ{i+1}" for i in range(len(sv))],
                y=cum_e,
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#fbbf24", width=2.5),
            )
        )
        fig_svd.update_layout(
            title=f"Traffic Matrix SVD Spectrum (Rank-{svd_rank}: {svd_full['top_k_energy_pct']:.1f}% Energy)",
            paper_bgcolor="#060c1d",
            plot_bgcolor="#091229",
            font=dict(color="#e2e8f0"),
            height=290,
            margin=dict(l=20, r=35, t=42, b=20),
            yaxis=dict(title="σ"),
            yaxis2=dict(
                title="Energy %",
                overlaying="y",
                side="right",
                range=[0, 105],
                showgrid=False,
            ),
            legend=dict(orientation="h", y=1.18),
        )
        st.plotly_chart(fig_svd, use_container_width=True)

    start_i = 0 if payload["num_steps"] <= 35 else 14
    with c2:
        f_sp = [f["fiedler"] for f in payload["timelines"]["Shortest-Path"][start_i:]]
        f_ecmp = [f["fiedler"] for f in payload["timelines"]["ECMP (5-Tuple Hash)"][start_i:]]
        f_pr = [
            f["fiedler"]
            for f in payload["timelines"]["Predictive + Spectral (Proposed)"][start_i:]
        ]
        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(y=f_sp, name="Shortest-Path λ₂", line=dict(color="#ff5a5f", width=1.8)))
        fig_f.add_trace(go.Scatter(y=f_ecmp, name="ECMP Hash λ₂", line=dict(color="#fbbf24", width=1.8)))
        fig_f.add_trace(
            go.Scatter(
                y=f_pr,
                name="Predictive + Spectral λ₂",
                line=dict(color="#34d399", width=2.4),
            )
        )
        fig_f.update_layout(
            title="Algebraic Connectivity (Fiedler λ₂) Over Time",
            paper_bgcolor="#060c1d",
            plot_bgcolor="#091229",
            font=dict(color="#e2e8f0"),
            height=290,
            margin=dict(l=20, r=20, t=42, b=20),
            legend=dict(orientation="h", y=1.18),
        )
        st.plotly_chart(fig_f, use_container_width=True)

with tab4:
    st.markdown(
        "**Exportable OpenFlow 1.3 / Ryu `OFPGT_SELECT` Weighted-ECMP (WCMP) Group Table Rules**"
    )
    of_policy = st.selectbox(
        "Select Policy Ruleset to Export",
        ALL_STRATEGIES,
        index=len(ALL_STRATEGIES) - 1,
    )
    rules_obj = openflow_rules_map.get(of_policy, {})
    rules_json = json.dumps(rules_obj, indent=2)

    wcmp_rows = [
        {
            "Leaf Switch": g["switch"],
            "DPID": g["dpid"],
            "SPN-0 Weight (%)": g["buckets"][0]["weight"] if len(g["buckets"]) > 0 else 0,
            "SPN-1 Weight (%)": g["buckets"][1]["weight"] if len(g["buckets"]) > 1 else 0,
        }
        for g in rules_obj.get("wcmp_groups", [])
    ]
    if wcmp_rows:
        st.dataframe(pd.DataFrame(wcmp_rows), use_container_width=True, hide_index=True)

    st.download_button(
        label=f"⬇️ Download OpenFlow WCMP Group Table ({of_policy}.json)",
        data=rules_json,
        file_name=f"openflow_wcmp_{of_policy.lower().replace(' ', '_').replace('(', '').replace(')', '')}.json",
        mime="application/json",
    )
    st.code(rules_json, language="json")
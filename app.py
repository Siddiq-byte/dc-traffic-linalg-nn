import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import torch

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
c_sc, c_fc, c_rk = st.columns([2.2, 1.4, 1.4])
with c_sc:
    scenario = st.selectbox(
        "Traffic Workload Scenario (100GbE / 400GbE Clos Fabric)",
        ["Link Failure", "Bursty", "Incast", "Hotspot", "Uniform"],
        index=0,
    )
with c_fc:
    forecaster = st.selectbox("Active Neural Forecaster", ["GRU", "MLP"], index=0)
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


@st.cache_data(show_spinner="Initializing 100GbE Clos Fabric, GRU/MLP Forecasters & Live Spectral Engine...")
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
    scale = max(float(np.max(obs_series)), 1.0)
    X, y = make_window_dataset(obs_series / scale, lookback=lookback, horizon=1)
    split = max(1, int(0.8 * len(X)))
    cong_thresh = 75.0

    # Peak-weighted models for early congestion classification metrics (Tab 2)
    mlp_cls = train_model(
        TrafficMLP(lookback, obs_series.shape[1]),
        X[:split],
        y[:split],
        epochs=n_epochs,
        use_peak_loss=True,
        high_norm_thresh=cong_thresh / scale,
    )
    gru_cls = train_model(
        TrafficGRU(obs_series.shape[1]),
        X[:split],
        y[:split],
        epochs=n_epochs,
        use_peak_loss=True,
        high_norm_thresh=cong_thresh / scale,
    )

    # Unbiased MSE forecaster for low-variance routing decisions
    route_model_res = train_model(
        TrafficGRU(obs_series.shape[1]) if fc_name == "GRU" else TrafficMLP(lookback, obs_series.shape[1]),
        X[:split],
        y[:split],
        epochs=n_epochs,
        use_peak_loss=False,
    )

    with torch.no_grad():
        all_route_preds = route_model_res["model"](torch.from_numpy(X)).numpy() * scale
        mlp_tr = mlp_cls["model"](torch.from_numpy(X[:split])).numpy() * scale
        gru_tr = gru_cls["model"](torch.from_numpy(X[:split])).numpy() * scale
        mlp_te = mlp_cls["model"](torch.from_numpy(X[split:])).numpy() * scale
        gru_te = gru_cls["model"](torch.from_numpy(X[split:])).numpy() * scale

    pred_timeline = obs_series.copy()
    pred_timeline[lookback : lookback + len(all_route_preds)] = np.clip(all_route_preds, 0.0, None)

    y_tr_gbps = y[:split] * scale
    y_te_gbps = y[split:] * scale
    tau_mlp = calibrate_congestion_threshold(y_tr_gbps, mlp_tr, cong_thresh)
    tau_gru = calibrate_congestion_threshold(y_tr_gbps, gru_tr, cong_thresh)

    mlp_eval = evaluate_predictions(
        y_te_gbps, mlp_te, congestion_threshold=cong_thresh, pred_threshold=tau_mlp, med_threshold=55.0
    )
    gru_eval = evaluate_predictions(
        y_te_gbps, gru_te, congestion_threshold=cong_thresh, pred_threshold=tau_gru, med_threshold=55.0
    )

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
        mlp_cls["train_ms"],
        gru_cls["train_ms"],
        svd_full,
        sample_openflow_rules,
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


(
    payload,
    mlp_eval,
    gru_eval,
    mlp_ms,
    gru_ms,
    svd_full,
    openflow_rules_map,
) = build_live_sdn_bundle(scenario, forecaster, alpha, beta, gamma, svd_rank, epochs)

# 1. Live 60 FPS Interactive 100G/400G SDN Fabric & Real-Time Math Engine
components.html(build_simulation_html(payload), height=965, scrolling=False)

# 2. Research-Grade Evaluation & SDN Deployment Tabs
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 5-Seed Benchmark (95% CI) & 2×2 Ablation",
        "🧠 GRU vs. MLP & Early Congestion F1",
        "🌐 Hyperscale 64-Host Clos SVD & Spectral Analysis",
        "🔌 OpenFlow 1.3 / Ryu WCMP Export",
    ]
)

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

with tab2:
    st.markdown(
        "**Next-Step Load Forecasting & Calibrated Early Congestion Detection (Held-Out Test Split, High ≥ 75 Gbps)**"
    )
    fc_df = pd.DataFrame(
        [
            {
                "Model": "GRU (Primary Forecaster)",
                "MAE (Gbps)": round(gru_eval["mae"], 2),
                "RMSE (Gbps)": round(gru_eval["rmse"], 2),
                "MAPE (%)": round(gru_eval["mape"], 1),
                "High-Cong Precision": round(gru_eval["precision"] or 0.0, 2),
                "High-Cong Recall": round(gru_eval["recall"] or 0.0, 2),
                "High-Cong F1": round(gru_eval["f1"] or 0.0, 2),
                "3-Class Macro-F1": round(gru_eval["macro_f1_3class"] or 0.0, 2),
                "Train (ms)": round(gru_ms, 0),
            },
            {
                "Model": "MLP (Feed-Forward Baseline)",
                "MAE (Gbps)": round(mlp_eval["mae"], 2),
                "RMSE (Gbps)": round(mlp_eval["rmse"], 2),
                "MAPE (%)": round(mlp_eval["mape"], 1),
                "High-Cong Precision": round(mlp_eval["precision"] or 0.0, 2),
                "High-Cong Recall": round(mlp_eval["recall"] or 0.0, 2),
                "High-Cong F1": round(mlp_eval["f1"] or 0.0, 2),
                "3-Class Macro-F1": round(mlp_eval["macro_f1_3class"] or 0.0, 2),
                "Train (ms)": round(mlp_ms, 0),
            },
        ]
    )
    st.dataframe(fc_df, use_container_width=True, hide_index=True)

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

    with c2:
        f_sp = [f["fiedler"] for f in payload["timelines"]["Shortest-Path"][14:]]
        f_ecmp = [f["fiedler"] for f in payload["timelines"]["ECMP (5-Tuple Hash)"][14:]]
        f_pr = [
            f["fiedler"]
            for f in payload["timelines"]["Predictive + Spectral (Proposed)"][14:]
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

    st.download_button(
        label=f"⬇️ Download OpenFlow WCMP Group Table ({of_policy}.json)",
        data=rules_json,
        file_name=f"openflow_wcmp_{of_policy.lower().replace(' ', '_').replace('(', '').replace(')', '')}.json",
        mime="application/json",
    )
    st.code(rules_json, language="json")
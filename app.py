import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.routing import ALL_STRATEGIES, run_multiseed_benchmark
from src.sim_engine import (
    compute_contextual_math,
    export_openflow_rules,
    init_experiment_state,
    inject_explicit_capacity_reduction,
    inject_link_failure,
    inject_silent_degradation,
    restore_link,
    restore_silent_degradation,
    step_experiment,
)
from src.sim_frontend import build_simulation_html
from src.realworld_dashboard import render_realworld_dashboard
from src.topology import FABRIC_PRESETS
from src.ui_integration import (
    extract_observable_link_telemetry,
    get_sdn_validation_status,
    load_phase4_research_results,
    run_flow_level_experiment,
)

st.set_page_config(
    page_title="Hyperscale AI Data Centre Fabric Optimizer",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at 12% 0%, #0F172A 0%, #060B16 55%, #040812 100%);
            color: #E2E8F0;
        }
        .block-container { padding-top: 0.9rem; padding-bottom: 2.2rem; max-width: 1540px; }
        h1, h2, h3, h4, h5 { color: #F8FAFC !important; font-family: 'Inter', 'Segoe UI', sans-serif; letter-spacing: -0.01em; }
        p, li, label, span, div { color: #CBD5E1; }
        code {
            background-color: #1E293B !important;
            color: #38BDF8 !important;
            padding: 2px 6px !important;
            border-radius: 4px !important;
            font-weight: 600 !important;
        }
        .hero-banner {
            background: linear-gradient(120deg, rgba(15, 23, 42, 0.96) 0%, rgba(12, 26, 52, 0.94) 60%, rgba(16, 42, 67, 0.9) 100%);
            border: 1px solid #1E3A5F;
            border-radius: 14px;
            padding: 14px 20px;
            margin-bottom: 12px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            box-shadow: 0 8px 28px rgba(2, 6, 23, 0.55);
        }
        .hero-title { font-size: 1.32rem; font-weight: 800; color: #F8FAFC !important; margin: 0; }
        .hero-sub { font-size: 0.84rem; color: #94A3B8 !important; margin-top: 3px; }
        .hero-badges { display: flex; gap: 8px; flex-wrap: wrap; }
        .h-badge {
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #7DD3FC !important;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .h-badge.green {
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(52, 211, 153, 0.4);
            color: #6EE7B7 !important;
        }
        .narrator-bar {
            background: linear-gradient(90deg, rgba(14, 165, 233, 0.14) 0%, rgba(15, 23, 42, 0.92) 100%);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-left: 4px solid #38BDF8;
            border-radius: 10px;
            padding: 10px 15px;
            margin-bottom: 12px;
            font-size: 0.9rem;
            color: #E2E8F0 !important;
            line-height: 1.45;
        }
        .narrator-bar strong { color: #7DD3FC !important; }
        .provenance-bar {
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid #1E293B;
            border-left: 3px solid #6366F1;
            border-radius: 8px;
            padding: 7px 12px;
            font-size: 0.82rem;
            color: #94A3B8 !important;
            margin-bottom: 10px;
        }
        .decision-box {
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid #1E293B;
            border-left: 4px solid #10B981;
            border-radius: 10px;
            padding: 14px 16px;
            font-size: 0.9rem;
            line-height: 1.6;
        }
        .impact-card {
            background: #0B1324;
            border: 1px solid #1E293B;
            border-top: 3px solid #38BDF8;
            border-radius: 10px;
            padding: 16px;
            height: 100%;
        }
        .impact-card.green { border-top-color: #10B981; }
        .impact-card.amber { border-top-color: #F59E0B; }
        .impact-card.purple { border-top-color: #818CF8; }
        .impact-card h4 { color: #F8FAFC !important; margin-bottom: 8px; font-size: 1.0rem; }
        [data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 10px 14px;
            box-shadow: 0 4px 14px rgba(2, 6, 23, 0.35);
        }
        [data-testid="stMetricLabel"] { color: #94A3B8 !important; font-weight: 600 !important; font-size: 0.78rem !important; }
        [data-testid="stMetricValue"] { color: #F8FAFC !important; font-size: 1.32rem !important; font-weight: 700 !important; }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0284C7 0%, #2563EB 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid #38BDF8 !important;
            font-weight: 700 !important;
            border-radius: 8px !important;
        }
        .stButton > button[kind="secondary"], .stButton > button:not([kind="primary"]) {
            background-color: #0F172A !important;
            color: #E2E8F0 !important;
            border: 1px solid #334155 !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
        }
        .stButton > button:hover { border-color: #38BDF8 !important; color: #FFFFFF !important; }
        .stButton > button:disabled { background-color: #0B1221 !important; color: #475569 !important; border-color: #1E293B !important; }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"] {
            background-color: #0F172A !important;
            color: #F8FAFC !important;
            border-color: #334155 !important;
        }
        [data-baseweb="select"] span, [data-baseweb="select"] input, input { color: #F8FAFC !important; }
        [data-testid="stExpander"] { background-color: rgba(15, 23, 42, 0.75); border: 1px solid #1E293B; border-radius: 10px; }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #0B1221;
            padding: 5px;
            border-radius: 10px;
            border: 1px solid #1E293B;
        }
        .stTabs [data-baseweb="tab"] { border-radius: 7px; color: #94A3B8 !important; font-weight: 600; padding: 6px 14px; }
        .stTabs [aria-selected="true"] { background-color: #1E293B !important; color: #38BDF8 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(11, 19, 36, 0.85)",
    plot_bgcolor="#080E1C",
    font=dict(color="#CBD5E1", family="Inter, Segoe UI, sans-serif", size=12),
    margin=dict(l=46, r=24, t=42, b=36),
    hovermode="x unified",
)


def _style_axes(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    return fig


def _empty_chart(title: str, y_label: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text="Click 'Run Simulation' or a Viva Demo Mission above to stream live telemetry",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(color="#64748B", size=12),
    )
    fig.update_layout(title=title, yaxis_title=y_label, xaxis_title="Simulation Timestep", height=270, **PLOT_LAYOUT)
    return _style_axes(fig)


def _build_narrator_message(state: dict, lf: dict | None) -> str:
    n_h = len(state["hosts"])
    n_s = len([n for n in state["topo_nodes"] if n["role"] == "spine"])
    if not lf:
        return (
            f"<strong>System Armed ({state['topology_preset']} · {n_h} Servers · {n_s} Spines):</strong> "
            "Click <strong>Run Simulation</strong> or choose one of the <strong>Viva Demo Missions</strong> below to watch "
            "neural traffic forecasting + Graph Laplacian spectral routing outperform static ECMP in real time."
        )

    res_p = lf["res_prop"]
    res_b = lf["res_base"]
    lam2 = res_p["fiedler_lambda2"]
    shares = lf["spn_meta"]["shares"]
    top_spn = max(shares, key=shares.get)
    low_spn = min(shares, key=shares.get)
    drop_saved = res_b["drop_rate_pct"] - res_p["drop_rate_pct"]
    util_saved = res_b["peak_util_pct"] - res_p["peak_util_pct"]
    suspected = state.get("suspected_degraded_links", set())
    failed = state.get("failed_links", set())

    if len(suspected) > 0:
        deg_str = ", ".join(k.replace("|", "↔") for k in sorted(suspected))
        return (
            f"<strong>Gray Failure Intercepted ({deg_str}):</strong> Observable EWMA telemetry caught hidden latency/loss anomalies even though ports still report UP. "
            f"Spectral WCMP dynamically rebalanced spine load ({top_spn}: {shares[top_spn]:.0f}% vs {low_spn}: {shares[low_spn]:.0f}%, λ₂={lam2:.4f}), "
            f"cutting packet drops by <strong>{drop_saved:+.2f} pp</strong> vs. static ECMP."
        )
    if len(failed) > 0:
        cut_str = ", ".join(k.replace("|", "↔") for k in sorted(failed))
        return (
            f"<strong>Live Failover Active ({cut_str} Cut):</strong> Graph Laplacian algebraic connectivity updated to <strong>λ₂={lam2:.4f}</strong>. "
            f"Controller shifted traffic onto healthier spines ({top_spn} carrying {shares[top_spn]:.0f}%), reducing peak link congestion by "
            f"<strong>{util_saved:+.1f}%</strong> and saving <strong>{drop_saved:+.2f} pp</strong> packet loss compared to static ECMP."
        )
    if state["traffic_modifiers"].get("incast_tor") or state["traffic_modifiers"].get("spike_remaining", 0) > 0:
        return (
            f"<strong>Microburst Surge Absorbed:</strong> Neural forecaster anticipated load spikes before switch buffers overflowed. "
            f"Spectral WCMP balanced flows across all {n_s} spines (λ₂={lam2:.4f}), achieving <strong>{res_p['peak_util_pct']:.1f}%</strong> peak util "
            f"vs. ECMP's <strong>{res_b['peak_util_pct']:.1f}%</strong> (p95 latency: {res_p['p95_delay_ms']:.2f} ms vs {res_b['p95_delay_ms']:.2f} ms)."
        )
    return (
        f"<strong>Healthy Predictive Operations (t={lf['step']}):</strong> Neural forecaster + Graph Laplacian (<strong>λ₂={lam2:.4f}</strong>) "
        f"continuously tune OpenFlow WCMP weights across {n_s} spines ({top_spn} {shares[top_spn]:.0f}% / {low_spn} {shares[low_spn]:.0f}%), "
        f"delivering <strong>{res_p['throughput_gbps']:.1f} Gbps</strong> at <strong>{res_p['drop_rate_pct']:.2f}%</strong> drop rate."
    )


@st.cache_data(show_spinner="Running 5-Seed Statistical Benchmark & 2×2 Ablation...")
def _cached_research_benchmark(scen: str, preset_key: str, a: float, b: float, g: float):
    return run_multiseed_benchmark(
        scenario="Uniform" if scen == "Normal" else scen,
        seeds=(42, 101, 202, 303, 404),
        timesteps=140,
        lookback=10,
        epochs=14,
        alpha=a,
        beta=b,
        gamma=g,
        preset=preset_key,
    )


def _fresh_state(dataset_source, topo_preset, scenario, alpha, beta, gamma, svd_rank, link_cap, sim_duration):
    s = init_experiment_state(
        dataset_source=dataset_source,
        topology_preset=topo_preset,
        scenario=scenario,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        svd_rank=svd_rank,
        link_cap_gbps=link_cap,
        sim_mode="od_matrix",
    )
    s["max_steps"] = min(int(sim_duration), s["max_steps"])
    return s


st.markdown(
    """
    <div class="hero-banner">
        <div>
            <div class="hero-title">AI-Powered Data Centre Traffic Prediction &amp; Spectral Network Optimisation</div>
            <div class="hero-sub">Hyperscale Clos Digital Twin · Causal TCN-GRU-MHA Forecasting · Graph Laplacian (λ₂) Spectral WCMP · SVD Traffic Compression</div>
        </div>
        <div class="hero-badges">
            <span class="h-badge green">LIVE 60 FPS NOC</span>
            <span class="h-badge">OPENFLOW 1.3 WCMP</span>
            <span class="h-badge">ZERO-LEAKAGE TELEMETRY</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

cfg_c1, cfg_c2, cfg_c3, cfg_c4, cfg_c5, cfg_c6 = st.columns([1.65, 1.05, 1.35, 1.0, 0.85, 0.85])
with cfg_c1:
    dataset_source = st.selectbox(
        "Dataset Source",
        [
            "Alibaba Cluster Trace GPU v2026 (Real Server RX/TX)",
            "Synthetic Clos Traffic (Controlled Experiments)",
        ],
        index=0,
    )
is_alibaba = dataset_source.startswith("Alibaba")
with cfg_c2:
    sim_mode = st.selectbox("Simulation Mode", ["OD-Matrix Simulation", "Flow-Level Simulation"], index=0)
with cfg_c3:
    topo_preset = st.selectbox(
        "Fabric Scale (Clos Topology)",
        ["Pod-16H", "Pod-8H", "Cluster-32H"],
        index=0,
        format_func=lambda k: FABRIC_PRESETS[k].name,
    )
with cfg_c4:
    scenario = st.selectbox(
        "Workload Profile",
        ["Normal", "Link Failure", "Bursty", "Incast", "Hotspot", "Uniform"],
        index=1,
        disabled=is_alibaba,
    )
with cfg_c5:
    link_cap = st.number_input("Link Cap (Gbps)", min_value=40.0, max_value=400.0, value=100.0, step=20.0)
with cfg_c6:
    svd_rank = st.slider("SVD Rank-k", 1, 5, 3, 1)

with st.expander("Controller Cost Hyperparameters (α, β, γ) & Run Config", expanded=False):
    wc1, wc2, wc3, wc4, wc5, wc6 = st.columns(6)
    alpha = wc1.slider("α (Predicted Util)", 0.10, 1.00, 0.55, 0.05)
    beta = wc2.slider("β (Queueing Delay)", 0.05, 0.80, 0.30, 0.05)
    gamma = wc3.slider("γ (Spectral λ₂)", 0.00, 0.60, 0.20, 0.05)
    forecast_horizon = wc4.selectbox("Forecast Horizon", [1, 3, 6], index=0, format_func=lambda h: f"H={h}")
    sim_duration = wc5.number_input("Duration (Steps)", min_value=10, max_value=60, value=30, step=5)
    exp_seed = wc6.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

cfg_sig = (dataset_source, topo_preset, scenario, float(link_cap), int(sim_duration), int(exp_seed))
if "exp_state" not in st.session_state or st.session_state.get("exp_cfg_sig") != cfg_sig:
    st.session_state["exp_state"] = _fresh_state(dataset_source, topo_preset, scenario, alpha, beta, gamma, svd_rank, link_cap, sim_duration)
    st.session_state["exp_cfg_sig"] = cfg_sig
    st.session_state.pop("flow_sim_cache", None)

state = st.session_state["exp_state"]
state["alpha"] = float(alpha)
state["beta"] = float(beta)
state["gamma"] = float(gamma)
state["svd_rank"] = int(svd_rank)
lf = state.get("latest_frame")
cable_keys = [c["key"] for c in state["topo_cables"]]
default_link_idx = next((i for i, k in enumerate(cable_keys) if k.startswith("TOR-0|SPN-0")), next((i for i, k in enumerate(cable_keys) if k.startswith("TOR-") and "SPN-" in k), 0))
primary_uplink = cable_keys[default_link_idx]

m1, m2, m3, m4, m5, m6, m7 = st.columns([1.25, 1.35, 1.35, 1.45, 0.95, 0.85, 0.85])
if m1.button("▶ Run Simulation", type="primary", use_container_width=True, key="btn_run_sim"):
    if state["current_step"] >= state["max_steps"]:
        state = _fresh_state(dataset_source, topo_preset, scenario, alpha, beta, gamma, svd_rank, link_cap, sim_duration)
        st.session_state["exp_state"] = state
    state["status"] = "running"
    state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "EXPERIMENT_STARTED", "severity": "info", "message": f"Started {state['scenario']} run on {state['topology_preset']}."})
    step_experiment(state, num_steps=10)
    st.rerun()

if m2.button("Mission 1: Gray Failure", use_container_width=True, key="btn_m_gray"):
    if state["current_step"] + 7 >= state["max_steps"]:
        state = _fresh_state(dataset_source, topo_preset, scenario, alpha, beta, gamma, svd_rank, link_cap, sim_duration)
        st.session_state["exp_state"] = state
    for fl in list(state["failed_links"]):
        restore_link(state, fl)
    state["traffic_modifiers"] = {"intensity": 1.35, "spike_remaining": 0, "incast_tor": None, "hotspot_host": None, "custom_flow": None}
    state["ai_active"] = True
    state["status"] = "running"
    if state["current_step"] < 2:
        step_experiment(state, num_steps=2)
    inject_silent_degradation(state, primary_uplink, true_cap_scale=0.12)
    step_experiment(state, num_steps=5)
    st.rerun()

if m3.button("Mission 2: Incast Storm", use_container_width=True, key="btn_m_incast"):
    if state["current_step"] + 5 >= state["max_steps"]:
        state = _fresh_state(dataset_source, topo_preset, scenario, alpha, beta, gamma, svd_rank, link_cap, sim_duration)
        st.session_state["exp_state"] = state
    state["traffic_modifiers"]["incast_tor"] = "TOR-1"
    state["traffic_modifiers"]["spike_remaining"] = 5
    state["traffic_modifiers"]["intensity"] = 1.35
    state["ai_active"] = True
    state["status"] = "running"
    state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "MISSION_INCAST", "severity": "warning", "message": "Launched Incast Microburst Storm toward TOR-1 (+55% spike)."})
    step_experiment(state, num_steps=4)
    st.rerun()

if m4.button("Mission 3: Cut + 60G Trace", use_container_width=True, key="btn_m_cut"):
    if state["current_step"] + 4 >= state["max_steps"]:
        state = _fresh_state(dataset_source, topo_preset, scenario, alpha, beta, gamma, svd_rank, link_cap, sim_duration)
        st.session_state["exp_state"] = state
    state["ai_active"] = True
    state["status"] = "running"
    state["traffic_modifiers"]["custom_flow"] = {"src": state["hosts"][0], "dst": state["hosts"][-1], "gbps": 60.0}
    if state["current_step"] < 2:
        step_experiment(state, num_steps=2)
    if primary_uplink not in state["failed_links"]:
        inject_link_failure(state, primary_uplink)
    else:
        step_experiment(state, num_steps=2)
    st.rerun()

if m5.button("Step (+5)", use_container_width=True, disabled=(state["current_step"] >= state["max_steps"]), key="btn_step5"):
    state["status"] = "running"
    step_experiment(state, num_steps=5)
    st.rerun()

if m6.button("Finish", use_container_width=True, disabled=(state["current_step"] >= state["max_steps"]), key="btn_finish"):
    state["status"] = "running"
    step_experiment(state, num_steps=state["max_steps"] - state["current_step"])
    st.rerun()

if m7.button("Reset", use_container_width=True, key="btn_reset"):
    st.session_state["exp_state"] = _fresh_state(dataset_source, topo_preset, scenario, alpha, beta, gamma, svd_rank, link_cap, sim_duration)
    st.session_state.pop("flow_sim_cache", None)
    st.rerun()

st.markdown(f'<div class="narrator-bar">{_build_narrator_message(state, lf)}</div>', unsafe_allow_html=True)

k1, k2, k3, k4, k5 = st.columns(5)
if lf:
    res_p, res_b = lf["res_prop"], lf["res_base"]
    k1.metric("Delivered Throughput", f"{res_p['throughput_gbps']:.1f} Gbps", delta=f"{res_p['throughput_gbps'] - res_b['throughput_gbps']:+.1f}G vs ECMP")
    k2.metric("Packet Drop Rate", f"{res_p['drop_rate_pct']:.2f}%", delta=f"{res_p['drop_rate_pct'] - res_b['drop_rate_pct']:+.2f} pp vs ECMP", delta_color="inverse")
    k3.metric("Peak Link Utilisation", f"{res_p['peak_util_pct']:.1f}%", delta=f"{res_p['peak_util_pct'] - res_b['peak_util_pct']:+.1f}% vs ECMP", delta_color="inverse")
    k4.metric("p95 Tail Latency", f"{res_p['p95_delay_ms']:.2f} ms", delta=f"{res_p['p95_delay_ms'] - res_b['p95_delay_ms']:+.2f} ms vs ECMP", delta_color="inverse")
    k5.metric("Spectral Fiedler λ₂", f"{res_p['fiedler_lambda2']:.4f}", delta=f"Step {state['current_step']}/{state['max_steps']} · {'AI ON' if state.get('ai_active', True) else 'STANDBY'}", delta_color="off")
else:
    n_h = len(state["hosts"])
    n_l = len([n for n in state["topo_nodes"] if n["role"] == "leaf"])
    n_s = len([n for n in state["topo_nodes"] if n["role"] == "spine"])
    k1.metric("Fabric Topology", f"{n_h}H · {n_l}L · {n_s}S", delta=state["topology_preset"], delta_color="off")
    k2.metric("Active Forecaster", state["model_info"]["name"], delta=f"H={forecast_horizon}", delta_color="off")
    k3.metric("Directed Links", f"{len(state['edges'])} Links", delta=f"{state['link_cap_gbps']:.0f} Gbps/link", delta_color="off")
    k4.metric("Controller Mode", "AI WCMP Ready", delta="Zero Retraining" if "Pretrained" in state["model_info"]["status"] else "Trained", delta_color="off")
    k5.metric("Simulation Step", f"0 / {state['max_steps']}", delta="Armed", delta_color="off")

topo_col, ctrl_col = st.columns([2.65, 1.0])
node_ids = [n["id"] for n in state["topo_nodes"]]
leaf_ids = sorted([n["id"] for n in state["topo_nodes"] if n["role"] == "leaf"])

with ctrl_col:
    if state.get("ai_active", True):
        if st.button("⚡ AI Spectral Routing: ACTIVE (Click for Standby)", use_container_width=True, key="btn_ai_toggle"):
            state["ai_active"] = False
            state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "AI_STANDBY", "severity": "warning", "message": "AI Predictive Routing paused (running reactive ECMP only)."})
            if state["current_step"] > 0:
                step_experiment(state, num_steps=1)
            st.rerun()
    else:
        if st.button("⚡ Activate AI Predictive Routing", type="primary", use_container_width=True, key="btn_ai_on"):
            state["ai_active"] = True
            state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "AI_ACTIVATED", "severity": "success", "message": "Activated AI + Spectral λ₂ WCMP routing."})
            if state["current_step"] > 0:
                step_experiment(state, num_steps=1)
            st.rerun()

    ct1, ct2, ct3 = st.tabs(["Faults & Load", "Inspector", "Flow Trace"])

    with ct1:
        sel_link = st.selectbox("Target Fiber Link", cable_keys, index=default_link_idx, key="sel_link_ctrl")
        is_failed = sel_link in state["failed_links"]
        is_silent_deg = sel_link in state.get("silent_degraded_links", {})
        tel_obs = extract_observable_link_telemetry(state, sel_link)

        st.caption(
            f"**{tel_obs['link']}** · Cap `{tel_obs['configured_cap_gbps']:.0f}G` (Obs `{tel_obs['observable_effective_cap_gbps']:.0f}G`) · "
            f"Load `{tel_obs['throughput_gbps']:.1f}G` (`{tel_obs['utilisation_pct']:.1f}%`) · "
            f"Health: **{tel_obs['health_classification']}**"
        )
        lc1, lc2 = st.columns(2)
        if lc1.button("Cut Link", use_container_width=True, disabled=is_failed, key="btn_cut_sel"):
            if state["status"] == "ready":
                state["status"] = "running"
                step_experiment(state, num_steps=2)
            inject_link_failure(state, sel_link)
            st.rerun()
        if lc2.button("Restore Link", use_container_width=True, disabled=(not is_failed), key="btn_res_sel"):
            restore_link(state, sel_link)
            st.rerun()

        lc3, lc4 = st.columns(2)
        if is_silent_deg:
            if lc3.button("Clear Gray Fail", use_container_width=True, key="btn_clr_gray"):
                restore_silent_degradation(state, sel_link)
                step_experiment(state, num_steps=2)
                st.rerun()
        else:
            if lc3.button("Silent Degrade (0.25×)", use_container_width=True, disabled=is_failed, key="btn_deg_sel"):
                if state["status"] == "ready":
                    state["status"] = "running"
                    step_experiment(state, num_steps=2)
                inject_silent_degradation(state, sel_link, true_cap_scale=0.15)
                step_experiment(state, num_steps=3)
                st.rerun()
        if lc4.button("Cap -60%", use_container_width=True, disabled=is_failed, key="btn_cap_sel"):
            inject_explicit_capacity_reduction(state, sel_link, scale=0.40)
            if state["current_step"] > 0:
                step_experiment(state, num_steps=1)
            st.rerun()

        st.markdown("---")
        new_int = st.slider("Traffic Intensity Multiplier", 0.5, 2.0, float(state["traffic_modifiers"]["intensity"]), 0.1)
        state["traffic_modifiers"]["intensity"] = float(new_int)
        inc_target = st.selectbox("Incast Target ToR", leaf_ids, index=min(1, len(leaf_ids) - 1), key="inc_tor_sel")
        tc1, tc2 = st.columns(2)
        if tc1.button("Spike (+55%)", use_container_width=True, key="btn_spike_ctrl"):
            state["traffic_modifiers"]["spike_remaining"] = 5
            state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "TRAFFIC_SPIKE", "severity": "warning", "message": "Injected 5-step +55% traffic spike."})
            state["status"] = "running"
            step_experiment(state, num_steps=2)
            st.rerun()
        if tc2.button(f"Incast ({inc_target})", use_container_width=True, key="btn_incast_ctrl"):
            state["traffic_modifiers"]["incast_tor"] = inc_target
            state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "INCAST_INJECTED", "severity": "warning", "message": f"Injected many-to-one Incast toward {inc_target}."})
            state["status"] = "running"
            step_experiment(state, num_steps=2)
            st.rerun()

        if st.button("Restore All Links & Clear Disturbances", use_container_width=True, key="btn_clear_all"):
            for fl in list(state["failed_links"]):
                restore_link(state, fl)
            for dl in list(state.get("silent_degraded_links", {}).keys()):
                restore_silent_degradation(state, dl)
            state["traffic_modifiers"] = {"intensity": 1.0, "spike_remaining": 0, "incast_tor": None, "hotspot_host": None, "custom_flow": None}
            if state["current_step"] > 0:
                step_experiment(state, num_steps=2)
            st.rerun()

    with ct2:
        sel_node = st.selectbox("Inspect Node (Server / ToR / Spine)", node_ids, index=min(len(state["hosts"]), len(node_ids) - 1), key="sel_node_ctrl")
        nbrs = sorted(list(state["G"].successors(sel_node)))
        node_role = state["G"].nodes[sel_node]["role"].upper()
        st.markdown(f"**Node:** `{sel_node}` (`{node_role}`)")
        st.caption(f"Connected neighbors ({len(nbrs)}): `{', '.join(nbrs)}`")
        if lf and sel_node in lf["spn_meta"]["shares"]:
            t_s = lf["spn_meta"]["terms"][sel_node]
            st.markdown(
                f"- **WCMP Share:** `{lf['spn_meta']['shares'][sel_node]:.1f}%`\n"
                f"- **Predicted Util Û:** `{t_s['u_hat']*100:.1f}%`\n"
                f"- **Est. Delay D:** `{t_s['d_est']:.3f} ms`\n"
                f"- **Composite Cost C(e):** `{t_s['cost']:.3f}`"
            )
        st.markdown("---")
        st.markdown("**Selected Link Observable Telemetry**")
        st.json(tel_obs)

    with ct3:
        st.caption("Inject a heavy elephant flow and visually trace how Static ECMP vs. Proposed WCMP routes it.")
        f_src = st.selectbox("Source Host", state["hosts"], index=0, key="cf_src")
        f_dst = st.selectbox("Destination Host", state["hosts"], index=len(state["hosts"]) - 1, key="cf_dst")
        f_gbps = st.slider("Flow Demand (Gbps)", 10.0, 95.0, 60.0, 5.0, key="cf_gbps")
        fc1, fc2 = st.columns(2)
        if fc1.button("Inject & Trace", type="primary", use_container_width=True, disabled=(f_src == f_dst), key="btn_trace_go"):
            state["traffic_modifiers"]["custom_flow"] = {"src": f_src, "dst": f_dst, "gbps": float(f_gbps)}
            state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "CUSTOM_FLOW_INJECTED", "severity": "info", "message": f"Injected {f_gbps:.0f} Gbps flow {f_src} → {f_dst}."})
            state["status"] = "running"
            step_experiment(state, num_steps=2)
            st.rerun()
        if fc2.button("Clear Trace", use_container_width=True, disabled=(state["traffic_modifiers"].get("custom_flow") is None), key="btn_trace_clr"):
            state["traffic_modifiers"]["custom_flow"] = None
            if state["current_step"] > 0:
                step_experiment(state, num_steps=1)
            st.rerun()
        if lf and lf.get("flow_trace"):
            ft = lf["flow_trace"]
            st.markdown(f"**ECMP Path:** `{' → '.join(ft['ecmp_path']) or 'UNREACHABLE'}`")
            st.markdown(f"**Proposed Path:** `{' → '.join(ft['prop_path']) or 'UNREACHABLE'}`")

with topo_col:
    view_c1, view_c2 = st.columns([2.2, 1.0])
    with view_c1:
        compare_view = st.radio(
            "Schematic View",
            ["Side-by-Side: Baseline ECMP vs. Proposed", "Single Proposed Fabric (Full-Width)"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with view_c2:
        st.caption(
            f"Dataset: **{'Alibaba GPU v2026' if is_alibaba else f'Synthetic ({scenario})'}** · "
            f"State: `{state['status'].upper()}`"
        )

    frontend_payload = {
        "compare_mode": compare_view.startswith("Side-by-Side"),
        "topology_preset": state["topology_preset"],
        "topo_nodes": state["topo_nodes"],
        "topo_cables": state["topo_cables"],
        "failed_links": sorted(list(state["failed_links"])),
        "suspected_degraded": sorted(list(state.get("suspected_degraded_links", set()))),
        "cable_util": lf["cable_util"] if lf else {},
        "cable_gbps": lf["cable_gbps"] if lf else {},
        "cable_util_base": lf["cable_util_base"] if lf else {},
        "cable_gbps_base": lf["cable_gbps_base"] if lf else {},
        "flow_trace": lf.get("flow_trace") if lf else None,
        "spine_shares": lf["spn_meta"]["shares"] if lf else {},
        "severity": lf["severity"] if lf else "Ready",
        "step": lf["step"] if lf else 0,
        "fiedler": lf["res_prop"]["fiedler_lambda2"] if lf else 0.0,
        "peak_util": lf["res_prop"]["peak_util_pct"] if lf else 0.0,
        "peak_util_base": lf["res_base"]["peak_util_pct"] if lf else 0.0,
        "throughput_gbps": lf["res_prop"]["throughput_gbps"] if lf else 0.0,
        "throughput_base": lf["res_base"]["throughput_gbps"] if lf else 0.0,
        "drop_rate_pct": lf["res_prop"]["drop_rate_pct"] if lf else 0.0,
        "drop_rate_base": lf["res_base"]["drop_rate_pct"] if lf else 0.0,
        "intensity": state["traffic_modifiers"]["intensity"],
        "spike_active": state["traffic_modifiers"]["spike_remaining"] > 0,
        "incast_tor": state["traffic_modifiers"]["incast_tor"],
        "selected_link": sel_link,
        "selected_node": sel_node,
    }
    components.html(build_simulation_html(frontend_payload), height=634, scrolling=False)

if is_alibaba:
    st.markdown(
        '<div class="provenance-bar"><strong>Dataset Provenance:</strong> '
        'Using <strong>Alibaba Cluster Trace GPU v2026</strong> (7-day hourly window, days 109–115, real server RX/TX in GiB/s). '
        f'Top {len(state["hosts"])} active server RX/TX forecasts are mapped onto the simulated <code>{state["topology_preset"]}</code> Clos topology '
        f'({state["link_cap_gbps"]:.0f} Gbps links) for congestion &amp; spectral routing evaluation.</div>',
        unsafe_allow_html=True,
    )

tab_perf, tab_math, tab_ai, tab_bench, tab_impact = st.tabs([
    "Live Telemetry & 6 Graphs",
    "Linear Algebra & Spectral Engine",
    "AI Forecaster & Flow-Level Sim",
    "Research Benchmarks, OpenFlow & Export",
    "Real-World Dashboard, ROI & AI Model",
])

hist = state["history"]
steps_x = hist["steps"]
dec = state.get("latest_decision")

with tab_perf:
    if dec and len(steps_x) > 0:
        d_col, bna_col = st.columns([1.25, 1.0])
        with d_col:
            st.markdown(
                f"""
                <div class="decision-box">
                    <strong>Automatic Routing Decision (Step t={dec['step']}):</strong> Predictive + Spectral (Proposed)<br/>
                    <strong>Baseline Route:</strong> {dec['original_route']}<br/>
                    <strong>Adaptive Route Selected:</strong> {dec['alternative_route']}<br/>
                    <strong>Mathematical Justification:</strong> {dec['reason']}<br/>
                    <strong>Measured Outcome:</strong> {dec['outcome']}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with bna_col:
            b_tp, p_tp = float(np.mean(hist["throughput_base"])), float(np.mean(hist["throughput_prop"]))
            b_dr, p_dr = float(np.mean(hist["drop_rate_base"])), float(np.mean(hist["drop_rate_prop"]))
            b_dl, p_dl = float(np.mean(hist["p95_delay_base"])), float(np.mean(hist["p95_delay_prop"]))
            b_fc, p_fc = float(np.mean(hist["fct_base"])), float(np.mean(hist["fct_prop"]))
            bna_df = pd.DataFrame(
                [
                    {"Metric": "Mean Throughput (Gbps)", "Baseline (ECMP)": round(b_tp, 2), "Proposed": round(p_tp, 2), "Delta": f"{((p_tp - b_tp)/max(b_tp, 1e-6)*100):+.2f}%"},
                    {"Metric": "Mean Drop Rate (%)", "Baseline (ECMP)": round(b_dr, 3), "Proposed": round(p_dr, 3), "Delta": f"{(p_dr - b_dr):+.3f} pp"},
                    {"Metric": "Mean p95 Delay (ms)", "Baseline (ECMP)": round(b_dl, 3), "Proposed": round(p_dl, 3), "Delta": f"{((p_dl - b_dl)/max(b_dl, 1e-6)*100):+.2f}%"},
                    {"Metric": "Mean FCT (ms)", "Baseline (ECMP)": round(b_fc, 3), "Proposed": round(p_fc, 3), "Delta": f"{((p_fc - b_fc)/max(b_fc, 1e-6)*100):+.2f}%"},
                ]
            )
            st.dataframe(bna_df, use_container_width=True, hide_index=True)

    g1, g2 = st.columns(2)
    with g1:
        if steps_x:
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(x=steps_x, y=hist["actual_rx"], name=f"Actual RX ({state['rx_unit']})", line=dict(color="#38BDF8", width=2.3)))
            fig1.add_trace(go.Scatter(x=steps_x, y=hist["pred_rx"], name=f"Predicted RX ({state['rx_unit']})", line=dict(color="#818CF8", width=1.9, dash="dash")))
            fig1.add_trace(go.Scatter(x=steps_x, y=hist["actual_tx"], name=f"Actual TX ({state['rx_unit']})", line=dict(color="#10B981", width=2.0)))
            fig1.add_trace(go.Scatter(x=steps_x, y=hist["pred_tx"], name=f"Predicted TX ({state['rx_unit']})", line=dict(color="#F59E0B", width=1.8, dash="dot")))
            fig1.update_layout(title="1. Actual vs. AI Predicted Traffic (RX & TX)", xaxis_title="Timestep", yaxis_title=state["rx_unit"], height=275, **PLOT_LAYOUT)
            st.plotly_chart(_style_axes(fig1), use_container_width=True)
        else:
            st.plotly_chart(_empty_chart("1. Actual vs. AI Predicted Traffic (RX & TX)", state["rx_unit"]), use_container_width=True)

    with g2:
        if steps_x:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=steps_x, y=hist["peak_util_base"], name="ECMP Peak Util (%)", line=dict(color="#F87171", width=2.1, dash="dash")))
            fig2.add_trace(go.Scatter(x=steps_x, y=hist["peak_util_prop"], name="Proposed Peak Util (%)", line=dict(color="#38BDF8", width=2.5)))
            fig2.add_hline(y=100.0, line_dash="dot", line_color="#EF4444", annotation_text="100% Saturation")
            fig2.update_layout(title="2. Peak Link Utilisation: ECMP vs. Proposed", xaxis_title="Timestep", yaxis_title="Utilisation (%)", height=275, **PLOT_LAYOUT)
            st.plotly_chart(_style_axes(fig2), use_container_width=True)
        else:
            st.plotly_chart(_empty_chart("2. Peak Link Utilisation: ECMP vs. Proposed", "Utilisation (%)"), use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        if steps_x:
            fig3 = go.Figure()
            fig3.add_trace(go.Bar(
                x=steps_x,
                y=hist["congestion_count_prop"],
                name="Congested Links (≥55%)",
                marker_color=["#EF4444" if s == "Critical" else ("#F59E0B" if s in ("Warning", "Congested") else "#10B981") for s in hist["congestion_severity_prop"]],
            ))
            fig3.update_layout(title="3. Congestion Event Count Over Time", xaxis_title="Timestep", yaxis_title="Affected Links", height=275, **PLOT_LAYOUT)
            st.plotly_chart(_style_axes(fig3), use_container_width=True)
        else:
            st.plotly_chart(_empty_chart("3. Congestion Event Count Over Time", "Affected Links"), use_container_width=True)

    with g4:
        if steps_x:
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=steps_x, y=hist["throughput_base"], name="Baseline ECMP (Gbps)", line=dict(color="#94A3B8", width=2.0, dash="dash")))
            fig4.add_trace(go.Scatter(x=steps_x, y=hist["throughput_prop"], name="Proposed Adaptive (Gbps)", line=dict(color="#10B981", width=2.5)))
            fig4.update_layout(title="4. Delivered Throughput Comparison", xaxis_title="Timestep", yaxis_title="Gbps", height=275, **PLOT_LAYOUT)
            st.plotly_chart(_style_axes(fig4), use_container_width=True)
        else:
            st.plotly_chart(_empty_chart("4. Delivered Throughput Comparison", "Gbps"), use_container_width=True)

    g5, g6 = st.columns(2)
    with g5:
        if steps_x:
            fig5 = go.Figure()
            fig5.add_trace(go.Scatter(x=steps_x, y=hist["drop_rate_base"], name="ECMP Drop Rate (%)", line=dict(color="#EF4444", width=2.1)))
            fig5.add_trace(go.Scatter(x=steps_x, y=hist["drop_rate_prop"], name="Proposed Drop Rate (%)", line=dict(color="#10B981", width=2.3)))
            fig5.add_trace(go.Scatter(x=steps_x, y=hist["p95_delay_prop"], name="Proposed p95 Delay (ms)", yaxis="y2", line=dict(color="#38BDF8", width=1.9, dash="dot")))
            fig5.update_layout(
                title="5. Packet Drops (%) & p95 Tail Latency (ms)",
                xaxis_title="Timestep",
                yaxis_title="Drop Rate (%)",
                yaxis2=dict(title="p95 Delay (ms)", overlaying="y", side="right", showgrid=False),
                height=275,
                **PLOT_LAYOUT,
            )
            st.plotly_chart(_style_axes(fig5), use_container_width=True)
        else:
            st.plotly_chart(_empty_chart("5. Packet Drops (%) & p95 Tail Latency (ms)", "Drop Rate (%)"), use_container_width=True)

    with g6:
        if steps_x and hist["path_shares"]:
            fig6 = go.Figure()
            spn_names = sorted(hist["path_shares"][0].keys())
            colors = ["#38BDF8", "#10B981", "#818CF8", "#F59E0B", "#EC4899", "#2DD4BF"]
            for i_s, spn in enumerate(spn_names):
                fig6.add_trace(go.Scatter(x=steps_x, y=[ps.get(spn, 0.0) for ps in hist["path_shares"]], name=f"{spn} WCMP (%)", line=dict(color=colors[i_s % len(colors)], width=2.3)))
            fig6.update_layout(title="6. Adaptive Traffic Distribution Across Spines", xaxis_title="Timestep", yaxis_title="Traffic Share (%)", yaxis_range=[0, 105], height=275, **PLOT_LAYOUT)
            st.plotly_chart(_style_axes(fig6), use_container_width=True)
        else:
            st.plotly_chart(_empty_chart("6. Adaptive Traffic Distribution Across Spines", "Share (%)"), use_container_width=True)

with tab_math:
    math_ctx = compute_contextual_math(state)
    lap = math_ctx["laplacian"]
    svd_r = math_ctx["svd"]
    decomp = math_ctx["decomp"]
    L_mat = lap["laplacian"]
    D_mat = lap["degree"]
    v2_vec = lap["fiedler_vector"]

    lm1, lm2, lm3, lm4 = st.columns(4)
    lm1.metric("Matrix Order (N×N)", f"{L_mat.shape[0]} × {L_mat.shape[1]}", delta=f"Sym Err {np.max(np.abs(L_mat - L_mat.T)):.1e}", delta_color="off")
    lm2.metric("Fiedler Value λ₂", f"{lap['fiedler_value']:.4f}", delta="Algebraic Connectivity", delta_color="off")
    lm3.metric(f"SVD Rank-{state['svd_rank']} Energy", f"{svd_r['top_k_energy_pct']:.1f}%", delta=f"RMSE {svd_r['recon_rmse']:.3f} Gbps", delta_color="off")
    lm4.metric("Peak Sparse Burst ||S||₂", f"{float(np.max(decomp['anomaly_scores'])):.2f}", delta="T = L_k + S Residual", delta_color="off")

    st.markdown(
        f"**How Linear Algebra Drives Every Routing Decision:** "
        f"At every timestep, the controller forms the residual-weighted **Graph Laplacian $L = D - A$**, computes its Fiedler eigenvalue $\\lambda_2 = {lap['fiedler_value']:.4f}$ "
        f"and Fiedler eigenvector $v_2$, and penalizes fragile cut-set links via $(v_{{2,u}} - v_{{2,v}})^2$ inside $C(e) = 1 + \\alpha \\hat{{U}}^2 + \\beta D + \\gamma S(\\lambda_2)$. "
        f"Simultaneously, **Rank-{state['svd_rank']} SVD** decomposes the traffic matrix $T = U\\Sigma V^T = L_k + S$, retaining **{svd_r['top_k_energy_pct']:.1f}%** of baseline energy while isolating microbursts in $S$."
    )

    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.plotly_chart(go.Figure(go.Heatmap(z=lap["adjacency"], x=lap["node_order"], y=lap["node_order"], colorscale="Blues")).update_layout(title="Weighted Adjacency Matrix A", height=300, **PLOT_LAYOUT), use_container_width=True)
    with mc2:
        st.plotly_chart(go.Figure(go.Heatmap(z=D_mat, x=lap["node_order"], y=lap["node_order"], colorscale="Teal")).update_layout(title="Degree Matrix D", height=300, **PLOT_LAYOUT), use_container_width=True)
    with mc3:
        st.plotly_chart(go.Figure(go.Heatmap(z=L_mat, x=lap["node_order"], y=lap["node_order"], colorscale="RdBu_r")).update_layout(title="Graph Laplacian L = D - A", height=300, **PLOT_LAYOUT), use_container_width=True)

    mc4, mc5, mc6 = st.columns(3)
    with mc4:
        fig_eig = go.Figure(go.Bar(
            x=[f"λ{i+1}" for i in range(len(lap["eigenvalues"]))],
            y=lap["eigenvalues"],
            marker_color=["#10B981" if i == 1 else "#38BDF8" for i in range(len(lap["eigenvalues"]))],
        )).update_layout(title="Laplacian Spectrum (λ₂ Highlighted)", height=270, **PLOT_LAYOUT)
        st.plotly_chart(_style_axes(fig_eig), use_container_width=True)
    with mc5:
        fig_v2 = go.Figure(go.Bar(
            x=lap["node_order"],
            y=v2_vec,
            marker_color=["#F59E0B" if val >= 0 else "#818CF8" for val in v2_vec],
        )).update_layout(title="Fiedler Eigenvector v₂ (Spectral Cut)", height=270, **PLOT_LAYOUT)
        st.plotly_chart(_style_axes(fig_v2), use_container_width=True)
    with mc6:
        s_vals = svd_r["singular_values"][:10]
        cum_e = svd_r["cumulative_energy"][:10]
        fig_svd = go.Figure()
        fig_svd.add_trace(go.Bar(x=[f"σ{i+1}" for i in range(len(s_vals))], y=s_vals, name="Singular Value σ", marker_color="#38BDF8"))
        fig_svd.add_trace(go.Scatter(x=[f"σ{i+1}" for i in range(len(cum_e))], y=cum_e, name="Cum. Energy (%)", yaxis="y2", line=dict(color="#10B981", width=2.4)))
        fig_svd.update_layout(
            title="SVD Spectrum & Energy Retention",
            yaxis_title="σᵢ",
            yaxis2=dict(title="Energy (%)", overlaying="y", side="right", range=[0, 105], showgrid=False),
            height=270,
            **PLOT_LAYOUT,
        )
        st.plotly_chart(_style_axes(fig_svd), use_container_width=True)

with tab_ai:
    ai_c1, ai_c2 = st.columns([1.05, 1.25])
    with ai_c1:
        mi = state["model_info"]
        fe = state["forecast_eval"]["gru"]
        eval_rows = [
            {"Metric": "Model Architecture", "Value": mi["name"]},
            {"Metric": "Parameters / Horizons", "Value": f"{mi['params']:,} params | Horizons: {mi['horizons']}"},
            {"Metric": "Inference Latency", "Value": f"{mi['infer_ms']:.1f} ms" if mi["infer_ms"] > 0 else "Real-time (<50 ms/batch)"},
            {"Metric": "MAE / RMSE (Gbps)", "Value": f"{fe['mae']} / {fe['rmse']}"},
            {"Metric": "High-Congestion P / R / F1", "Value": f"{fe['precision']} / {fe['recall']} / {fe['f1']}"},
            {"Metric": "3-Class Macro-F1 / Weighted-F1", "Value": f"{fe['macro_f1']} / {fe['weighted_f1']}"},
        ]
        st.markdown("**Forecaster Summary**")
        st.dataframe(pd.DataFrame(eval_rows), use_container_width=True, hide_index=True)

    with ai_c2:
        if lf and lf.get("prediction_rows"):
            st.markdown("**Live Per-Link AI Forecast Dispatch (Top 10 Fabric Uplinks)**")
            st.dataframe(pd.DataFrame(lf["prediction_rows"]), use_container_width=True, hide_index=True)
        elif mi.get("classification_report"):
            cr_rows = [
                {"Class": cn, **{k: round(v, 4) if isinstance(v, float) else v for k, v in cv.items()}}
                for cn, cv in mi["classification_report"].items()
                if isinstance(cv, dict)
            ]
            st.markdown("**Held-Out Congestion Classification Report (Low / Medium / High)**")
            st.dataframe(pd.DataFrame(cr_rows), use_container_width=True, hide_index=True)

    if sim_mode.startswith("Flow"):
        st.markdown("#### Persistent Flow-Level Simulator (Voice / Video / Web / Bulk)")
        fl_sig = (
            state["topology_preset"],
            state["scenario"],
            float(state["link_cap_gbps"]),
            int(sim_duration),
            int(exp_seed),
            float(state["traffic_modifiers"]["intensity"]),
            bool(state.get("ai_active", True)),
            tuple(sorted(state["failed_links"])),
            tuple(sorted(state.get("silent_degraded_links", {}).keys())),
        )
        if st.session_state.get("flow_sim_sig") != fl_sig:
            st.session_state["flow_sim_cache"] = run_flow_level_experiment(
                topology_preset=state["topology_preset"],
                scenario="Bursty" if state["scenario"] in ("Normal", "Link Failure") else state["scenario"],
                link_cap_gbps=float(state["link_cap_gbps"]),
                timesteps=min(20, int(sim_duration)),
                seed=int(exp_seed),
                intensity=float(state["traffic_modifiers"]["intensity"]),
                strategy="Predictive + Spectral (Proposed)" if state.get("ai_active", True) else "ECMP (5-Tuple Hash)",
                failed_links=set(state["failed_links"]),
                silent_degraded_links=set(state.get("silent_degraded_links", {}).keys()),
            )
            st.session_state["flow_sim_sig"] = fl_sig
        fl_res = st.session_state["flow_sim_cache"]
        fl_sum = fl_res["summary"]
        fm1, fm2, fm3, fm4, fm5, fm6 = st.columns(6)
        fm1.metric("Delivered (Flow)", f"{fl_sum['delivered_gbps_mean']:.1f} Gbps")
        fm2.metric("Flow Drop Rate", f"{fl_sum['drop_rate_pct_mean']:.2f}%")
        fm3.metric("Mean / p95 Lat", f"{fl_sum['mean_latency_ms']:.2f} / {fl_sum['p95_latency_ms']:.2f} ms")
        fm4.metric("SLA Compliance", f"{fl_sum['sla_compliance_pct']:.1f}%")
        fm5.metric("Jain Fairness", f"{fl_sum['flow_jain_fairness']:.4f}")
        fm6.metric("Rej. / Unreach.", f"{fl_sum.get('rejected_flows', 0)} / {fl_sum.get('unreachable_flows', 0)}")

        st.dataframe(pd.DataFrame(fl_res["operational_flows"]), use_container_width=True, hide_index=True)
        if st.checkbox("Show Evaluation-Only True vs. Predicted Traffic Class", value=False):
            st.caption("Evaluation-only view: `true_class_eval_only` is never exposed to the routing controller.")
            st.dataframe(pd.DataFrame(fl_res["evaluation_flows"]), use_container_width=True, hide_index=True)
    else:
        st.info("Switch **Simulation Mode** to `Flow-Level Simulation` at the top bar to inspect persistent Voice/Video/Web/Bulk flows, SLA compliance, and Jain's fairness.")

with tab_bench:
    exp_c1, exp_c2 = st.columns(2)
    with exp_c1:
        if steps_x:
            export_df = pd.DataFrame({
                "step": hist["steps"],
                "throughput_ecmp_gbps": hist["throughput_base"],
                "throughput_proposed_gbps": hist["throughput_prop"],
                "drop_rate_ecmp_pct": hist["drop_rate_base"],
                "drop_rate_proposed_pct": hist["drop_rate_prop"],
                "peak_util_ecmp_pct": hist["peak_util_base"],
                "peak_util_proposed_pct": hist["peak_util_prop"],
                "p95_delay_ecmp_ms": hist["p95_delay_base"],
                "p95_delay_proposed_ms": hist["p95_delay_prop"],
                "fiedler_lambda2": hist["fiedler_prop"],
            })
            st.download_button(
                "⬇ Export Live Incident Telemetry (CSV)",
                data=export_df.to_csv(index=False),
                file_name=f"noc_telemetry_{state['topology_preset']}.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with exp_c2:
        of_json = json.dumps(export_openflow_rules(state, "Predictive + Spectral (Proposed)"), indent=2)
        st.download_button(
            "⬇ Export OpenFlow 1.3 WCMP Group Table (JSON)",
            data=of_json,
            file_name=f"openflow_wcmp_{state['topology_preset']}.json",
            mime="application/json",
            use_container_width=True,
        )

    p4 = load_phase4_research_results()
    if p4["available"]:
        st.markdown("**Validated Phase 4 Research Benchmarks (5-Seed Mean ± 95% CI)**")
        p4_data = p4["data"]
        if "ablation" in p4_data:
            ab_rows = [
                {
                    "Strategy": r["strategy"],
                    "Delivered (Gbps)": f"{r['delivered_gbps']['mean']} ± {r['delivered_gbps']['ci95']}",
                    "Drop Rate (%)": f"{r['drop_rate']['mean']} ± {r['drop_rate']['ci95']}",
                    "p95 Lat (ms)": f"{r['p95_lat']['mean']} ± {r['p95_lat']['ci95']}",
                    "Flow Jain": r["flow_jain"]["mean"],
                    "SLA (%)": r["sla_pct"]["mean"],
                }
                for r in p4_data["ablation"].get("ablation_flow", [])
            ]
            st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)
        if "degradation" in p4_data:
            with st.expander("Phase 4 Silent Degradation Detection Matrix (9 Scenarios)", expanded=False):
                st.dataframe(pd.DataFrame(p4_data["degradation"]), use_container_width=True, hide_index=True)

    if st.button("Run On-Demand Live 5-Seed Benchmark & 2×2 Ablation"):
        ms_summary, ms_ablation = _cached_research_benchmark(scenario, state["topology_preset"], alpha, beta, gamma)
        cols_ms = ["Routing Strategy", "Peak Util (%)", "p95 Delay (ms)", "Drop Rate (%)", "FCT (ms)", "Throughput (Gbps)", "Fiedler λ₂", "p-val (vs Proposed)"]
        st.dataframe(pd.DataFrame(ms_summary)[cols_ms], use_container_width=True, hide_index=True)
        st.dataframe(pd.DataFrame(ms_ablation), use_container_width=True, hide_index=True)

    with st.expander("Secondary Validation: Mininet / Open vSwitch / os-ken OpenFlow 1.3 Testbed", expanded=False):
        sdn_st = get_sdn_validation_status()
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("SDN Environment", sdn_st["live_status"])
        s2.metric("Testbed Topology", sdn_st["topology"])
        s3.metric("OpenFlow Version", f"OF {sdn_st['openflow_version']}")
        s4.metric("Controller (os-ken)", "Installed" if sdn_st["osken_available"] else "Pending WSL2/Ubuntu")
        if sdn_st["recorded_results"]:
            st.json(sdn_st["recorded_results"])

    with st.expander("Chronological NOC Activity & Event Log", expanded=True):
        log_df = pd.DataFrame(list(reversed(state["event_log"][-25:])))
        st.dataframe(log_df, use_container_width=True, hide_index=True, height=200)

with tab_impact:
    render_realworld_dashboard(state, lf)

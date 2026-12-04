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
from src.topology import FABRIC_PRESETS
from src.ui_integration import (
    extract_observable_link_telemetry,
    get_sdn_validation_status,
    load_phase4_research_results,
    run_flow_level_experiment,
)

st.set_page_config(
    page_title="AI-Powered Data Centre Traffic Prediction & Network Optimisation",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Light Professional Engineering Visual System
st.markdown(
    """
    <style>
        .stApp { background-color: #F8FAFC; color: #0F172A; }
        .block-container { padding-top: 1.0rem; padding-bottom: 2.0rem; max-width: 1440px; }
        h1, h2, h3, h4 { color: #0F172A !important; font-family: 'Inter', 'Segoe UI', sans-serif; }
        p, li, label, span { color: #1E293B; }
        code {
            background-color: #E2E8F0 !important;
            color: #0F172A !important;
            padding: 1px 6px !important;
            border-radius: 4px !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 10px 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] { color: #475569 !important; font-weight: 600 !important; white-space: nowrap !important; }
        [data-testid="stMetricValue"] { color: #0F172A !important; font-size: 1.25rem !important; white-space: nowrap !important; overflow: visible !important; }
        .stButton > button[kind="primary"] {
            background-color: #1D4ED8 !important;
            color: #FFFFFF !important;
            border: 1px solid #1D4ED8 !important;
            font-weight: 600 !important;
        }
        .stButton > button[kind="secondary"], .stButton > button:not([kind="primary"]) {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            font-weight: 600 !important;
        }
        .stButton > button:disabled {
            background-color: #F1F5F9 !important;
            color: #94A3B8 !important;
            border-color: #E2E8F0 !important;
        }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        [data-baseweb="select"] span, [data-baseweb="select"] input {
            color: #0F172A !important;
        }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 12px;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        .provenance-bar {
            background: #EFF6FF;
            border-left: 4px solid #1D4ED8;
            border-radius: 6px;
            padding: 8px 12px;
            font-size: 0.88rem;
            color: #1E3A8A;
            margin-bottom: 10px;
        }
        .decision-box {
            background: #F1F5F9;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #15803D;
            border-radius: 8px;
            padding: 12px 14px;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(color="#0F172A", family="Inter, Segoe UI, sans-serif", size=12),
    margin=dict(l=45, r=20, t=42, b=36),
    hovermode="x unified",
)


def _empty_chart(title: str, y_label: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text="Click 'Run Experiment' to generate simulation & model telemetry",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(color="#64748B", size=12),
    )
    fig.update_layout(title=title, yaxis_title=y_label, xaxis_title="Simulation Timestep", height=270, **PLOT_LAYOUT)
    return fig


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


# ---------------------------------------------------------------------------
# 1. PROJECT IDENTITY & COMPACT EXPERIMENT CONFIGURATION
# ---------------------------------------------------------------------------
st.markdown("### AI-Powered Data Centre Traffic Prediction, Congestion Detection and Network Optimisation")

cfg_c1, cfg_c2, cfg_c3, cfg_c4, cfg_c5, cfg_c6 = st.columns([1.6, 1.15, 1.15, 1.0, 0.85, 0.85])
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
    sim_mode = st.selectbox(
        "Simulation Mode",
        ["OD-Matrix Simulation", "Flow-Level Simulation"],
        index=0,
    )
with cfg_c3:
    topo_preset = st.selectbox(
        "Network Topology",
        ["Pod-8H", "Cluster-32H"],
        index=0,
        disabled=is_alibaba,
        format_func=lambda k: FABRIC_PRESETS[k].name,
    )
with cfg_c4:
    scenario = st.selectbox(
        "Traffic Scenario",
        ["Normal", "Link Failure", "Bursty", "Incast", "Hotspot", "Uniform"],
        index=1,
        disabled=is_alibaba,
    )
with cfg_c5:
    link_cap = st.number_input("Link Cap (Gbps)", min_value=40.0, max_value=400.0, value=100.0, step=20.0)
with cfg_c6:
    svd_rank = st.slider("SVD Rank-k", 1, 5, 3, 1)

with st.expander("Advanced Experiment Settings & Controller Cost Weights (α, β, γ)", expanded=False):
    wc1, wc2, wc3, wc4, wc5, wc6 = st.columns(6)
    alpha = wc1.slider("α (Predicted Util)", 0.10, 1.00, 0.55, 0.05)
    beta = wc2.slider("β (Queueing Delay)", 0.05, 0.80, 0.30, 0.05)
    gamma = wc3.slider("γ (Spectral λ₂)", 0.00, 0.60, 0.20, 0.05)
    forecast_horizon = wc4.selectbox("Forecast Horizon", [1, 3, 6], index=0, format_func=lambda h: f"H={h}")
    sim_duration = wc5.number_input("Duration (Steps)", min_value=10, max_value=60, value=30, step=5)
    exp_seed = wc6.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

cfg_sig = (dataset_source, topo_preset, scenario, float(link_cap), int(sim_duration), int(exp_seed))
if "exp_state" not in st.session_state or st.session_state.get("exp_cfg_sig") != cfg_sig:
    st.session_state["exp_state"] = init_experiment_state(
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
    st.session_state["exp_state"]["max_steps"] = min(int(sim_duration), st.session_state["exp_state"]["max_steps"])
    st.session_state["exp_cfg_sig"] = cfg_sig
    st.session_state.pop("flow_sim_cache", None)

st.session_state["exp_id"] = f"EXP-{int(exp_seed)}-{topo_preset[:3].upper()}-{'FL' if sim_mode.startswith('Flow') else 'OD'}"

state = st.session_state["exp_state"]
state["alpha"] = float(alpha)
state["beta"] = float(beta)
state["gamma"] = float(gamma)
state["svd_rank"] = int(svd_rank)
eff_cfg = FABRIC_PRESETS[state["topology_preset"]]

# Topology & Model Status Summary Strip
info_c1, info_c2, info_c3, info_c4, info_c5, info_c6, info_c7 = st.columns(7)
info_c1.metric("Experiment ID", st.session_state.get("exp_id", "EXP-42"))
info_c2.metric("Mode", "Flow-Level" if sim_mode.startswith("Flow") else "OD-Matrix")
info_c3.metric("Topology", f"{state['topology_preset']} ({len(state['hosts'])}H)")
info_c4.metric("Link Capacity", f"{state['link_cap_gbps']:.0f} Gbps")
info_c5.metric("Forecaster", f"{state['model_info']['name']} (H={forecast_horizon})")
info_c6.metric("Model Status", "Trained (.keras)" if "Pretrained" in state["model_info"]["status"] else "Trained (Live)")
_lf_health = state.get("latest_frame", {}).get("severity", "Ready") if state.get("latest_frame") else "Ready"
info_c7.metric("Network Health", _lf_health)

# Dataset Provenance Disclosure
if is_alibaba:
    st.markdown(
        '<div class="provenance-bar"><strong>Dataset Integrity Notice:</strong> '
        'Using <strong>Alibaba Cluster Trace GPU v2026</strong> (limited 7-day hourly window, days 109–115, server-level RX/TX in GiB/s). '
        'Alibaba does not publish source-to-destination OD pairs or physical switch wiring; server RX/TX forecasts are mapped onto the simulated '
        f'<code>{state["topology_preset"]}</code> Clos topology (assumed {state["link_cap_gbps"]:.0f} Gbps links) for routing &amp; congestion evaluation.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="provenance-bar"><strong>Controlled Synthetic Experiment:</strong> '
        f'Simulating <code>{scenario}</code> workload on <code>{state["topology_preset"]}</code> ({state["link_cap_gbps"]:.0f} Gbps links) '
        f'with automatic <strong>Predictive + Spectral (Proposed)</strong> adaptive routing and ECMP baseline comparison.</div>',
        unsafe_allow_html=True,
    )

# Experiment Execution Controls
ctrl_1, ctrl_2, ctrl_3, ctrl_4, ctrl_5, ctrl_6 = st.columns([1.2, 1.0, 1.0, 1.0, 1.2, 1.6])
if ctrl_1.button("▶ Run Experiment", type="primary", use_container_width=True):
    state["status"] = "running"
    state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "EXPERIMENT_STARTED", "severity": "info", "message": f"Started {state['scenario']} experiment on {state['topology_preset']}."})
    step_experiment(state, num_steps=18)
    st.rerun()
if ctrl_2.button("⏸ Pause", use_container_width=True, disabled=(state["status"] != "running")):
    state["status"] = "paused"
    st.rerun()
if ctrl_3.button("⏯ Resume (+8)", use_container_width=True, disabled=(state["current_step"] >= state["max_steps"])):
    state["status"] = "running"
    step_experiment(state, num_steps=8)
    st.rerun()
if ctrl_4.button("⏭ Complete All", use_container_width=True, disabled=(state["current_step"] >= state["max_steps"])):
    state["status"] = "running"
    step_experiment(state, num_steps=state["max_steps"] - state["current_step"])
    st.rerun()
if ctrl_5.button("↺ Reset", use_container_width=True):
    st.session_state["exp_state"] = init_experiment_state(
        dataset_source=dataset_source, topology_preset=topo_preset, scenario=scenario,
        alpha=alpha, beta=beta, gamma=gamma, svd_rank=svd_rank, link_cap_gbps=link_cap,
        sim_mode="od_matrix",
    )
    st.session_state["exp_state"]["max_steps"] = min(int(sim_duration), st.session_state["exp_state"]["max_steps"])
    st.session_state.pop("flow_sim_cache", None)
    st.rerun()
ctrl_6.markdown(
    f"**State:** `{state['status'].upper()}` · **Step:** `{state['current_step']} / {state['max_steps']}` · "
    f"**Failed Links:** `{len(state['failed_links'])}`"
)

# ---------------------------------------------------------------------------
# 2. INTERACTIVE NETWORK TOPOLOGY & 1-CLICK FAULT / TRAFFIC CONTROLS
# ---------------------------------------------------------------------------
st.markdown("#### 1. Interactive Network Topology, 1-Click Disturbances & Live AI Model Response")

lf = state.get("latest_frame")
cable_keys = [c["key"] for c in state["topo_cables"]]
default_link_idx = next((i for i, k in enumerate(cable_keys) if k.startswith("TOR-") and "SPN-" in k), 0)
primary_uplink = cable_keys[default_link_idx]
has_custom_flow = state["traffic_modifiers"].get("custom_flow") is not None

qa1, qa2, qa3, qa4, qa5 = st.columns(5)
if primary_uplink in state["failed_links"]:
    if qa1.button(f"Restore {primary_uplink.replace('|', ' ↔ ')}", use_container_width=True):
        restore_link(state, primary_uplink)
        st.rerun()
else:
    if qa1.button(f"Cut Fabric Link ({primary_uplink.replace('|', '↔')})", use_container_width=True):
        if state["status"] == "ready":
            state["status"] = "running"
            step_experiment(state, num_steps=4)
        inject_link_failure(state, primary_uplink)
        st.rerun()

if qa2.button("Give Traffic Spike (+55%)", use_container_width=True):
    state["traffic_modifiers"]["spike_remaining"] = 5
    state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "TRAFFIC_SPIKE", "severity": "warning", "message": "1-Click Traffic Spike (+55% for 5 steps) injected."})
    if state["status"] == "ready":
        state["status"] = "running"
    step_experiment(state, num_steps=1)
    st.rerun()

if qa3.button("Trigger Incast (TOR-1)", use_container_width=True):
    state["traffic_modifiers"]["incast_tor"] = "TOR-1"
    state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "INCAST_INJECTED", "severity": "warning", "message": "1-Click Incast burst injected toward TOR-1."})
    if state["status"] == "ready":
        state["status"] = "running"
    step_experiment(state, num_steps=1)
    st.rerun()

if has_custom_flow:
    if qa4.button("Delete Added Flow", use_container_width=True):
        state["traffic_modifiers"]["custom_flow"] = None
        state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "FLOW_DELETED", "severity": "info", "message": "Removed injected custom OD flow."})
        step_experiment(state, num_steps=1)
        st.rerun()
else:
    if qa4.button("Add 60G Flow (H-0→H-7)", use_container_width=True):
        state["traffic_modifiers"]["custom_flow"] = {"src": state["hosts"][0], "dst": state["hosts"][-1], "gbps": 60.0}
        state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "FLOW_ADDED", "severity": "info", "message": f"Added 60 Gbps flow {state['hosts'][0]} → {state['hosts'][-1]}; tracing ECMP vs. Proposed reroute."})
        if state["status"] == "ready":
            state["status"] = "running"
        step_experiment(state, num_steps=1)
        st.rerun()

if qa5.button("Restore All & Clear", use_container_width=True):
    for fl in list(state["failed_links"]):
        restore_link(state, fl)
    state["traffic_modifiers"] = {"intensity": 1.0, "spike_remaining": 0, "incast_tor": None, "hotspot_host": None, "custom_flow": None}
    st.rerun()

if lf:
    pred_peak_g = float(np.max(lf["pred_loads"]))
    act_peak_g = float(np.max(lf["res_prop"]["loads"]))
    risk_lbl = "HIGH RISK" if pred_peak_g >= 0.75 * state["link_cap_gbps"] else ("MODERATE" if pred_peak_g >= 0.55 * state["link_cap_gbps"] else "NORMAL")
    spn_terms = lf["spn_meta"]["terms"]
    spn_sh = lf["spn_meta"]["shares"]
    best_spn = min(spn_terms, key=lambda s: spn_terms[s]["cost"])

    ai_bar1, ai_bar2 = st.columns([2.4, 1.0])
    with ai_bar1:
        st.markdown(
            f"**AI Model Prediction Dispatch (`{state['model_info']['name']}`):** "
            f"Predictions `ŷ(e)` are normalized to `Û(e) = ŷ(e)/Cap(e)` and sent into `C(e) = 1 + α·Û² + β·D + γ·S(λ₂)` to update WCMP weights."
        )
    with ai_bar2:
        if state.get("ai_active", True):
            if st.button("AI Optimisation: ON (Click for Standby)", use_container_width=True):
                state["ai_active"] = False
                state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "AI_STANDBY", "severity": "warning", "message": "AI Predictive Routing paused (running reactive ECMP only; predictions still logged)."})
                step_experiment(state, num_steps=1)
                st.rerun()
        else:
            if st.button("⚡ Activate AI Predictive Routing", type="primary", use_container_width=True):
                state["ai_active"] = True
                state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "AI_ACTIVATED", "severity": "success", "message": f"Activated {state['model_info']['name']} + Spectral λ₂ WCMP routing to mitigate predicted congestion."})
                step_experiment(state, num_steps=1)
                st.rerun()

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("1. AI Forecast (ŷ)", f"{pred_peak_g:.1f} Gbps", delta=risk_lbl, delta_color="inverse" if risk_lbl == "HIGH RISK" else "normal")
    p2.metric("2. Faults / Peak Util", f"{len(state['failed_links'])} Cut | {lf['res_prop']['peak_util_pct']:.1f}%", delta=f"ECMP {lf['res_base']['peak_util_pct']:.1f}%", delta_color="off")
    p3.metric("3. Spectral λ₂", f"{lf['res_prop']['fiedler_lambda2']:.4f}", delta=f"Best C={spn_terms[best_spn]['cost']:.2f} ({best_spn})", delta_color="off")
    p4.metric("4. Controller Mode", f"{'AI ACTIVE' if state.get('ai_active', True) else 'AI STANDBY'} ({spn_sh[best_spn]:.0f}%)", delta=f"Drops {lf['res_prop']['drop_rate_pct']:.2f}% vs ECMP {lf['res_base']['drop_rate_pct']:.2f}%", delta_color="normal")

    if lf.get("prediction_rows"):
        with st.expander("Live AI Prediction Texts (Per-Link Forecast ŷ & Controller Action)", expanded=False):
            st.dataframe(pd.DataFrame(lf["prediction_rows"]), use_container_width=True, hide_index=True)

topo_col, ctrl_panel_col = st.columns([2.25, 1.0])
node_ids = [n["id"] for n in state["topo_nodes"]]

with ctrl_panel_col:
    st.markdown("**Link Telemetry & Impairment Control**")
    sel_link = st.selectbox("Select Network Link", cable_keys, index=default_link_idx)
    a_n, b_n = sel_link.split("|", 1)
    is_failed = sel_link in state["failed_links"]
    tel_obs = extract_observable_link_telemetry(state, sel_link)

    st.caption(
        f"**{tel_obs['link']}** | Cap: `{tel_obs['configured_cap_gbps']:.0f}G` (Obs Eff: `{tel_obs['observable_effective_cap_gbps']:.0f}G`) | "
        f"Load: `{tel_obs['throughput_gbps']:.1f}G` (`{tel_obs['utilisation_pct']:.1f}%`, EWMA `{tel_obs['ewma_utilisation_pct']:.1f}%`) | "
        f"p95: `{tel_obs['queueing_delay_ms']:.2f} ms` | Loss: `{tel_obs['packet_loss_pct']:.2f}%` | "
        f"Health: **{tel_obs['health_classification']}** (`{tel_obs['detection_evidence']}`)"
    )
    lc1, lc2 = st.columns(2)
    if lc1.button("Inject Link Failure", use_container_width=True, disabled=is_failed):
        inject_link_failure(state, sel_link)
        st.rerun()
    if lc2.button("Restore Link", use_container_width=True, disabled=(not is_failed)):
        restore_link(state, sel_link)
        st.rerun()

    lc3, lc4 = st.columns(2)
    is_silent_deg = sel_link in state.get("silent_degraded_links", set())
    if is_silent_deg:
        if lc3.button("Restore Degradation", use_container_width=True):
            restore_silent_degradation(state, sel_link)
            st.rerun()
    else:
        if lc3.button("Silent Degrade (0.25×)", use_container_width=True, disabled=is_failed):
            inject_silent_degradation(state, sel_link, true_cap_scale=0.25)
            st.rerun()
    if lc4.button("Reduce Cap (40%)", use_container_width=True, disabled=is_failed):
        inject_explicit_capacity_reduction(state, sel_link, scale=0.40)
        st.rerun()

    st.markdown("**Node Telemetry Inspector**")
    sel_node = st.selectbox("Select Node (Host / Leaf / Spine)", node_ids, index=min(8, len(node_ids) - 1))
    nbrs = sorted(list(state["G"].successors(sel_node)))
    node_role = state["G"].nodes[sel_node]["role"].upper()
    spn_sh_txt = ""
    if lf and sel_node in lf["spn_meta"]["shares"]:
        spn_sh_txt = f" | WCMP Share: `{lf['spn_meta']['shares'][sel_node]:.1f}%`"
    st.caption(f"**{sel_node}** (`{node_role}`) | Connected to: `{', '.join(nbrs)}`{spn_sh_txt}")

    st.markdown("**Traffic Disturbance Controls**")
    new_int = st.slider("Traffic Intensity Multiplier", 0.5, 2.0, float(state["traffic_modifiers"]["intensity"]), 0.1)
    state["traffic_modifiers"]["intensity"] = float(new_int)
    tc1, tc2, tc3 = st.columns(3)
    if tc1.button("Spike (+55%)", use_container_width=True):
        state["traffic_modifiers"]["spike_remaining"] = 5
        state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "TRAFFIC_SPIKE", "severity": "warning", "message": "Injected 5-step +55% traffic spike."})
        if state["status"] == "ready":
            state["status"] = "running"
        step_experiment(state, num_steps=3)
        st.rerun()
    if tc2.button("Incast (TOR-1)", use_container_width=True):
        state["traffic_modifiers"]["incast_tor"] = "TOR-1"
        state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "INCAST_INJECTED", "severity": "warning", "message": "Injected many-to-one Incast disturbance toward TOR-1."})
        if state["status"] == "ready":
            state["status"] = "running"
        step_experiment(state, num_steps=3)
        st.rerun()
    if tc3.button("Clear Disturb.", use_container_width=True):
        state["traffic_modifiers"] = {"intensity": 1.0, "spike_remaining": 0, "incast_tor": None, "hotspot_host": None, "custom_flow": None}
        st.rerun()

    st.markdown("**Inject Custom Host-to-Host Flow (Path Trace)**")
    fc1, fc2, fc3 = st.columns([1.0, 1.0, 1.0])
    f_src = fc1.selectbox("Source", state["hosts"], index=0, key="cf_src")
    f_dst = fc2.selectbox("Dest", state["hosts"], index=len(state["hosts"]) - 1, key="cf_dst")
    f_gbps = fc3.number_input("Rate (G)", min_value=10.0, max_value=95.0, value=55.0, step=5.0, key="cf_gbps")
    if st.button("Inject & Trace OD Flow", use_container_width=True, disabled=(f_src == f_dst)):
        state["traffic_modifiers"]["custom_flow"] = {"src": f_src, "dst": f_dst, "gbps": float(f_gbps)}
        state["event_log"].append({"sim_t": state["current_step"], "wall_time": pd.Timestamp.now().strftime("%H:%M:%S"), "type": "CUSTOM_FLOW_INJECTED", "severity": "info", "message": f"Injected {f_gbps:.0f} Gbps flow {f_src} → {f_dst}; tracing ECMP vs. Proposed paths."})
        if state["status"] == "ready":
            state["status"] = "running"
        step_experiment(state, num_steps=2)
        st.rerun()

with topo_col:
    compare_view = st.radio(
        "Schematic View",
        ["Side-by-Side: Baseline ECMP vs. Proposed", "Single Proposed Fabric"],
        horizontal=True,
        label_visibility="collapsed",
    )
    frontend_payload = {
        "compare_mode": compare_view.startswith("Side-by-Side"),
        "topo_nodes": state["topo_nodes"],
        "topo_cables": state["topo_cables"],
        "failed_links": sorted(list(state["failed_links"])),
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
    components.html(build_simulation_html(frontend_payload), height=540, scrolling=False)

# ---------------------------------------------------------------------------
# 3. AUTOMATIC ADAPTIVE ROUTING DECISION & BEFORE-AND-AFTER OUTCOME
# ---------------------------------------------------------------------------
st.markdown("#### 2. Automatic Adaptive Routing Decision & Before-and-After Outcome")
dec = state.get("latest_decision")
hist = state["history"]

if dec and len(hist["steps"]) > 0:
    d_col, bna_col = st.columns([1.25, 1.0])
    with d_col:
        st.markdown(
            f"""
            <div class="decision-box">
                <strong>Automatic Strategy:</strong> Predictive + Spectral (Proposed) — Step t={dec['step']}<br/>
                <strong>Original Route:</strong> {dec['original_route']}<br/>
                <strong>Alternative Route Selected:</strong> {dec['alternative_route']}<br/>
                <strong>Calculated Justification:</strong> {dec['reason']}<br/>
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
                {"Metric": "Mean Throughput (Gbps)", "Baseline (ECMP)": round(b_tp, 2), "Proposed": round(p_tp, 2), "Change": f"{((p_tp - b_tp)/max(b_tp, 1e-6)*100):+.2f}%"},
                {"Metric": "Mean Drop Rate (%)", "Baseline (ECMP)": round(b_dr, 3), "Proposed": round(p_dr, 3), "Change": f"{(p_dr - b_dr):+.3f} pp"},
                {"Metric": "Mean p95 Delay (ms)", "Baseline (ECMP)": round(b_dl, 3), "Proposed": round(p_dl, 3), "Change": f"{((p_dl - b_dl)/max(b_dl, 1e-6)*100):+.2f}%"},
                {"Metric": "Mean FCT (ms)", "Baseline (ECMP)": round(b_fc, 3), "Proposed": round(p_fc, 3), "Change": f"{((p_fc - b_fc)/max(b_fc, 1e-6)*100):+.2f}%"},
            ]
        )
        st.dataframe(bna_df, use_container_width=True, hide_index=True)
else:
    st.info("Click **Run Experiment** above to execute baseline vs. proposed routing and inspect live routing justifications and Before-and-After metrics.")

if sim_mode.startswith("Flow"):
    st.markdown("#### 2b. Persistent Flow-Level Simulation & Flow Inspection")
    fl_sig = (
        state["topology_preset"],
        state["scenario"],
        float(state["link_cap_gbps"]),
        int(sim_duration),
        int(exp_seed),
        float(state["traffic_modifiers"]["intensity"]),
        bool(state.get("ai_active", True)),
        tuple(sorted(state["failed_links"])),
        tuple(sorted(state.get("silent_degraded_links", set()))),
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
            silent_degraded_links=set(state.get("silent_degraded_links", set())),
        )
        st.session_state["flow_sim_sig"] = fl_sig
    fl_res = st.session_state["flow_sim_cache"]
    fl_sum = fl_res["summary"]
    fm1, fm2, fm3, fm4, fm5, fm6 = st.columns(6)
    fm1.metric("Delivered (Flow)", f"{fl_sum['delivered_gbps_mean']:.1f} Gbps")
    fm2.metric("Flow Drop Rate", f"{fl_sum['drop_rate_pct_mean']:.2f}%")
    fm3.metric("Mean / p95 Latency", f"{fl_sum['mean_latency_ms']:.2f} / {fl_sum['p95_latency_ms']:.2f} ms")
    fm4.metric("SLA Compliance", f"{fl_sum['sla_compliance_pct']:.1f}%")
    fm5.metric("Jain Fairness", f"{fl_sum['flow_jain_fairness']:.4f}")
    fm6.metric("Rejected / Unreach.", f"{fl_sum.get('rejected_flows', 0)} / {fl_sum.get('unreachable_flows', 0)}")

    fl_steps = [r["t"] for r in fl_res["step_records"]]
    fl_fig = go.Figure()
    fl_fig.add_trace(go.Scatter(x=fl_steps, y=[r["offered_gbps"] for r in fl_res["step_records"]], name="Offered (Gbps)", line=dict(color="#64748B", dash="dash")))
    fl_fig.add_trace(go.Scatter(x=fl_steps, y=[r["delivered_gbps"] for r in fl_res["step_records"]], name="Delivered (Gbps)", line=dict(color="#15803D", width=2.4)))
    fl_fig.add_trace(go.Scatter(x=fl_steps, y=[r["drop_rate_pct"] for r in fl_res["step_records"]], name="Drop Rate (%)", yaxis="y2", line=dict(color="#DC2626", width=2.0)))
    fl_fig.update_layout(
        title=f"Flow-Level Throughput & Drops ({'AI Proposed' if state.get('ai_active', True) else 'ECMP Standby'})",
        xaxis_title="Interval t",
        yaxis_title="Gbps",
        yaxis2=dict(title="Drop Rate (%)", overlaying="y", side="right", showgrid=False),
        height=250,
        **PLOT_LAYOUT,
    )
    st.plotly_chart(fl_fig, use_container_width=True)

    with st.expander("Flow-Level Inspection (Operational View — Predicted Class Only)", expanded=True):
        st.dataframe(pd.DataFrame(fl_res["operational_flows"]), use_container_width=True, hide_index=True)
        if st.checkbox("Show Evaluation-Only True vs. Predicted Traffic Class", value=False):
            st.caption("Evaluation-only view: `true_class_eval_only` is never exposed to the routing controller.")
            st.dataframe(pd.DataFrame(fl_res["evaluation_flows"]), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 4. SIX ESSENTIAL PERFORMANCE GRAPHS (2-COLUMN x 3-ROW LAYOUT)
# ---------------------------------------------------------------------------
st.markdown("#### 3. Six Essential Performance Graphs")
steps_x = hist["steps"]
g1, g2 = st.columns(2)
with g1:
    if steps_x:
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=steps_x, y=hist["actual_rx"], name=f"Actual RX ({state['rx_unit']})", line=dict(color="#1D4ED8", width=2.2)))
        fig1.add_trace(go.Scatter(x=steps_x, y=hist["pred_rx"], name=f"Predicted RX ({state['rx_unit']})", line=dict(color="#0284C7", width=1.8, dash="dash")))
        fig1.add_trace(go.Scatter(x=steps_x, y=hist["actual_tx"], name=f"Actual TX ({state['rx_unit']})", line=dict(color="#15803D", width=2.0)))
        fig1.add_trace(go.Scatter(x=steps_x, y=hist["pred_tx"], name=f"Predicted TX ({state['rx_unit']})", line=dict(color="#D97706", width=1.8, dash="dot")))
        fig1.update_layout(title="Graph 1 — Actual vs. Predicted Traffic (RX & TX)", xaxis_title="Timestep", yaxis_title=state["rx_unit"], height=270, **PLOT_LAYOUT)
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.plotly_chart(_empty_chart("Graph 1 — Actual vs. Predicted Traffic (RX & TX)", state["rx_unit"]), use_container_width=True)

with g2:
    if steps_x:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=steps_x, y=hist["peak_util_base"], name="ECMP Peak Link Util (%)", line=dict(color="#DC2626", width=2.0, dash="dash")))
        fig2.add_trace(go.Scatter(x=steps_x, y=hist["peak_util_prop"], name="Proposed Peak Link Util (%)", line=dict(color="#1D4ED8", width=2.4)))
        fig2.add_hline(y=100.0, line_dash="dot", line_color="#DC2626", annotation_text="100% Capacity Threshold")
        fig2.update_layout(title="Graph 2 — Peak Link Utilisation Over Time", xaxis_title="Timestep", yaxis_title="Utilisation (%)", height=270, **PLOT_LAYOUT)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.plotly_chart(_empty_chart("Graph 2 — Peak Link Utilisation Over Time", "Utilisation (%)"), use_container_width=True)

g3, g4 = st.columns(2)
with g3:
    if steps_x:
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(x=steps_x, y=hist["congestion_count_prop"], name="Congested Links (≥55% Cap)", marker_color=["#DC2626" if s == "Critical" else ("#D97706" if s in ("Warning", "Congested") else "#15803D") for s in hist["congestion_severity_prop"]]))
        fig3.update_layout(title="Graph 3 — Congestion Development Over Time (Simulated Thresholds)", xaxis_title="Timestep", yaxis_title="Affected Links", height=270, **PLOT_LAYOUT)
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.plotly_chart(_empty_chart("Graph 3 — Congestion Development Over Time", "Affected Links"), use_container_width=True)

with g4:
    if steps_x:
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=steps_x, y=hist["throughput_base"], name="Baseline ECMP (Gbps)", line=dict(color="#64748B", width=2.0, dash="dash")))
        fig4.add_trace(go.Scatter(x=steps_x, y=hist["throughput_prop"], name="Proposed Adaptive (Gbps)", line=dict(color="#15803D", width=2.4)))
        fig4.update_layout(title="Graph 4 — Delivered Throughput Comparison", xaxis_title="Timestep", yaxis_title="Gbps", height=270, **PLOT_LAYOUT)
        st.plotly_chart(fig4, use_container_width=True)
    else:
        st.plotly_chart(_empty_chart("Graph 4 — Delivered Throughput Comparison", "Gbps"), use_container_width=True)

g5, g6 = st.columns(2)
with g5:
    if steps_x:
        fig5 = go.Figure()
        fig5.add_trace(go.Scatter(x=steps_x, y=hist["drop_rate_base"], name="ECMP Drop Rate (%)", line=dict(color="#DC2626", width=2.0)))
        fig5.add_trace(go.Scatter(x=steps_x, y=hist["drop_rate_prop"], name="Proposed Drop Rate (%)", line=dict(color="#15803D", width=2.2)))
        fig5.add_trace(go.Scatter(x=steps_x, y=hist["p95_delay_prop"], name="Proposed p95 Delay (ms)", yaxis="y2", line=dict(color="#0284C7", width=1.8, dash="dot")))
        fig5.update_layout(
            title="Graph 5 — Packet Drops (%) & p95 Latency (ms)", xaxis_title="Timestep", yaxis_title="Drop Rate (%)",
            yaxis2=dict(title="p95 Delay (ms)", overlaying="y", side="right", showgrid=False), height=270, **PLOT_LAYOUT,
        )
        st.plotly_chart(fig5, use_container_width=True)
    else:
        st.plotly_chart(_empty_chart("Graph 5 — Packet Drops (%) & p95 Latency (ms)", "Drop Rate (%)"), use_container_width=True)

with g6:
    if steps_x and hist["path_shares"]:
        fig6 = go.Figure()
        spn_names = sorted(hist["path_shares"][0].keys())
        colors = ["#1D4ED8", "#15803D", "#0284C7", "#D97706"]
        for i_s, spn in enumerate(spn_names):
            fig6.add_trace(go.Scatter(x=steps_x, y=[ps.get(spn, 0.0) for ps in hist["path_shares"]], name=f"{spn} WCMP (%)", line=dict(color=colors[i_s % len(colors)], width=2.2)))
        fig6.update_layout(title="Graph 6 — Adaptive Traffic Distribution Across Spine Paths", xaxis_title="Timestep", yaxis_title="Traffic Share (%)", yaxis_range=[0, 105], height=270, **PLOT_LAYOUT)
        st.plotly_chart(fig6, use_container_width=True)
    else:
        st.plotly_chart(_empty_chart("Graph 6 — Adaptive Traffic Distribution Across Spine Paths", "Share (%)"), use_container_width=True)

# ---------------------------------------------------------------------------
# 5. AI TRAFFIC PREDICTION & CONGESTION EVALUATION
# ---------------------------------------------------------------------------
st.markdown("#### 4. AI Forecasting & Congestion Classification Evaluation")
ai_c1, ai_c2 = st.columns([1.1, 1.2])
with ai_c1:
    mi = state["model_info"]
    fe = state["forecast_eval"]["gru"]
    eval_rows = [
        {"Metric": "Model Architecture", "Value": mi["name"]},
        {"Metric": "Parameters / Horizons", "Value": f"{mi['params']:,} params | Horizons: {mi['horizons']}"},
        {"Metric": "Inference Time", "Value": f"{mi['infer_ms']:.1f} ms" if mi["infer_ms"] > 0 else "Real-time (<50 ms/batch)"},
        {"Metric": "MAE / RMSE (Gbps)", "Value": f"{fe['mae']} / {fe['rmse']}"},
        {"Metric": "High-Congestion Precision / Recall / F1", "Value": f"{fe['precision']} / {fe['recall']} / {fe['f1']}"},
        {"Metric": "3-Class Macro-F1 / Weighted-F1", "Value": f"{fe['macro_f1']} / {fe['weighted_f1']}"},
    ]
    st.dataframe(pd.DataFrame(eval_rows), use_container_width=True, hide_index=True)
with ai_c2:
    if mi.get("classification_report"):
        cr_rows = [
            {"Class": cn, **{k: round(v, 4) if isinstance(v, float) else v for k, v in cv.items()}}
            for cn, cv in mi["classification_report"].items()
            if isinstance(cv, dict)
        ]
        st.markdown("**Held-Out Congestion Classification Report (Low / Medium / High)**")
        st.dataframe(pd.DataFrame(cr_rows), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 6. CONTEXTUAL LINEAR ALGEBRA & CHRONOLOGICAL ACTIVITY LOG
# ---------------------------------------------------------------------------
with st.expander("Why did the system make this decision? (Linear Algebra & Graph Theory)", expanded=False):
    if st.checkbox("Compute & Display Matrices (A, D, L, Eigenvalues, Fiedler v₂, SVD & L_k + S)", value=False):
        math_ctx = compute_contextual_math(state)
        lap = math_ctx["laplacian"]
        svd_r = math_ctx["svd"]
        L_mat = lap["laplacian"]
        D_mat = L_mat + lap["adjacency"]
        v2_vec = lap["fiedler_vector"]
        st.markdown(
            f"- **Used directly in routing:** Residual-weighted Adjacency $A$, Degree $D$, and Graph Laplacian $L = D - A$ ({L_mat.shape[0]}×{L_mat.shape[1]}, symmetry error `{np.max(np.abs(L_mat - L_mat.T)):.1e}`, row-sum `{np.max(np.abs(L_mat.sum(axis=1))):.1e}`), yielding **Fiedler $\\lambda_2 = {lap['fiedler_value']:.4f}$**.\n"
            f"- **Spectral routing sensitivity:** $(v_{{2,u}} - v_{{2,v}})^2$ scales the spectral term $\\gamma \\cdot S(e)$ to shift WCMP weights away from fragile cut edges.\n"
            f"- **Supplementary SVD & Low-Rank + Sparse ($T = U\\Sigma V^T = L_k + S$):** Rank-{state['svd_rank']} retains **{svd_r['top_k_energy_pct']:.1f}%** of traffic variance (RMSE `{svd_r['recon_rmse']:.3f}`)."
        )
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.plotly_chart(go.Figure(go.Heatmap(z=lap["adjacency"], x=lap["node_order"], y=lap["node_order"], colorscale="Blues")).update_layout(title="Adjacency Matrix A", height=250, **PLOT_LAYOUT), use_container_width=True)
        with mc2:
            st.plotly_chart(go.Figure(go.Heatmap(z=D_mat, x=lap["node_order"], y=lap["node_order"], colorscale="Greens")).update_layout(title="Degree Matrix D", height=250, **PLOT_LAYOUT), use_container_width=True)
        with mc3:
            st.plotly_chart(go.Figure(go.Heatmap(z=L_mat, x=lap["node_order"], y=lap["node_order"], colorscale="RdBu_r")).update_layout(title="Graph Laplacian L = D - A", height=250, **PLOT_LAYOUT), use_container_width=True)
        mc4, mc5 = st.columns(2)
        with mc4:
            st.plotly_chart(go.Figure(go.Bar(x=[f"λ{i+1}" for i in range(len(lap["eigenvalues"]))], y=lap["eigenvalues"], marker_color=["#15803D" if i == 1 else "#1D4ED8" for i in range(len(lap["eigenvalues"]))])).update_layout(title="Laplacian Eigenvalues (λ₂ Highlighted)", height=240, **PLOT_LAYOUT), use_container_width=True)
        with mc5:
            st.plotly_chart(go.Figure(go.Bar(x=lap["node_order"], y=v2_vec, marker_color="#0284C7")).update_layout(title="Fiedler Vector v₂ Components", height=240, **PLOT_LAYOUT), use_container_width=True)

with st.expander("Research Evaluation & Phase 4 Validated Benchmarks (Historical Multi-Seed Results)", expanded=False):
    p4 = load_phase4_research_results()
    if p4["available"]:
        st.caption(f"Loaded validated Phase 4 artifacts from `{p4['directory']}` (distinct from live session metrics above).")
        if p4["missing"]:
            st.warning(f"Missing Phase 4 files: {', '.join(p4['missing'])}")
        p4_data = p4["data"]
        if "forecasting" in p4_data and "classification" in p4_data:
            fc_p4 = p4_data["forecasting"]
            cl_p4 = p4_data["classification"]
            st.markdown(
                f"**Forecasting & Classification ({fc_p4.get('dataset', 'Alibaba GPU v2026')}):** "
                f"Model `{fc_p4.get('model')}` | H=1 RX MAE `{fc_p4['tcn_gru_mha']['h1_rx']['mae']}` | "
                f"High-Class Recall `{cl_p4['tcn_gru_mha']['High']['recall']:.4f}` | "
                f"High PR-AUC `{cl_p4['high_class_pr_auc']}` | Macro-F1 `{cl_p4['tcn_gru_mha']['macro avg']['f1-score']:.4f}`"
            )
        if "ablation" in p4_data:
            st.markdown("**Phase 4 Flow-Level 5-Seed Ablation (Mean ± 95% CI, Seeds: 42, 101, 202, 303, 404)**")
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
            st.markdown("**Phase 4 Silent Degradation Detection (8 Scenarios)**")
            st.dataframe(pd.DataFrame(p4_data["degradation"]), use_container_width=True, hide_index=True)
    else:
        st.info("No Phase 4 benchmark outputs found under `artifacts/research/phase4/`. Run `python -m src.phase4_validation` to generate them.")

    st.caption("On-demand live 5-seed benchmark:")
    if st.button("Run Live 5-Seed Statistical Benchmark & 2×2 Ablation"):
        ms_summary, ms_ablation = _cached_research_benchmark(scenario, state["topology_preset"], alpha, beta, gamma)
        cols_ms = ["Routing Strategy", "Peak Util (%)", "p95 Delay (ms)", "Drop Rate (%)", "FCT (ms)", "Throughput (Gbps)", "Fiedler λ₂", "p-val (vs Proposed)"]
        st.dataframe(pd.DataFrame(ms_summary)[cols_ms], use_container_width=True, hide_index=True)
        st.dataframe(pd.DataFrame(ms_ablation), use_container_width=True, hide_index=True)

    st.markdown("**OpenFlow 1.3 `OFPGT_SELECT` WCMP Group Table Export**")
    if st.checkbox("Generate OpenFlow 1.3 WCMP JSON", value=False):
        of_strat = st.selectbox("Strategy Ruleset", ALL_STRATEGIES, index=len(ALL_STRATEGIES) - 1)
        of_json = json.dumps(export_openflow_rules(state, of_strat), indent=2)
        st.download_button("⬇️ Download OpenFlow WCMP JSON", data=of_json, file_name="openflow_wcmp_rules.json", mime="application/json")
        st.code(of_json, language="json")

with st.expander("Secondary Validation: Mininet / Open vSwitch / os-ken OpenFlow 1.3 SDN Testbed", expanded=False):
    sdn_st = get_sdn_validation_status()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("SDN Environment", sdn_st["live_status"])
    s2.metric("Testbed Topology", sdn_st["topology"])
    s3.metric("OpenFlow Version", f"OF {sdn_st['openflow_version']}")
    s4.metric("Controller (os-ken)", "Installed" if sdn_st["osken_available"] else "Pending WSL2/Ubuntu")
    if sdn_st["active_policy"]:
        st.caption(f"Last exported SDN WCMP policy: `{sdn_st['active_policy'].get('active_policy')}`")
    if sdn_st["recorded_results"]:
        st.markdown("**Recorded Mininet/OVS Experiment Results**")
        st.json(sdn_st["recorded_results"])
    else:
        st.info("No live Mininet/OVS experiment results recorded yet. Provision Ubuntu 22.04/24.04 or WSL2 per `sdn_emulation/README_WSL2.md` and run `sudo python3 -m sdn_emulation.run_experiment`.")

with st.expander("System Activity & Chronological Event Log", expanded=True):
    log_df = pd.DataFrame(list(reversed(state["event_log"][-25:])))
    st.dataframe(log_df, use_container_width=True, hide_index=True, height=200)

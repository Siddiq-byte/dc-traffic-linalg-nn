"""
Phase 6 UI Integration Helpers:
- Flow-Level simulation runner & flow inspection adapter (preserving true_class separation)
- Observable Link Telemetry formatting (never exposing hidden ground-truth scale)
- Phase 4 research artifact loader (graceful handling when files are absent)
- Secondary Mininet / OVS / os-ken SDN status & recorded result loader
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from src.flow_sim import DEFAULT_SLA_TARGETS, FlowSimulator, od_matrix_to_flow_arrivals
from src.topology import (
    build_dc_fabric,
    generate_od_traffic_matrix,
    od_matrix_to_edge_loads,
    precompute_shortest_paths,
)

ROOT = Path(__file__).resolve().parent.parent
PHASE4_DIR = ROOT / "artifacts" / "research" / "phase4"
SDN_DIR = ROOT / "sdn_emulation"


def run_flow_level_experiment(
    topology_preset: str = "Pod-8H",
    scenario: str = "Bursty",
    link_cap_gbps: float = 100.0,
    timesteps: int = 20,
    seed: int = 42,
    intensity: float = 1.0,
    strategy: str = "Predictive + Spectral (Proposed)",
    failed_links: set[str] | None = None,
    silent_degraded_links: set[str] | None = None,
) -> dict:
    """
    Execute the Phase 3 persistent FlowSimulator on the configured Clos topology.
    Returns summary metrics, per-step history, and flow inspection records.
    Operational view excludes `true_class`; `evaluation_flows` retains it for eval-only display.
    """
    G, hosts = build_dc_fabric(preset=topology_preset)
    for _, _, d in G.edges(data=True):
        d["capacity"] = float(link_cap_gbps)
    if failed_links:
        for fk in failed_links:
            if "|" in fk:
                u, v = fk.split("|", 1)
                if G.has_edge(u, v):
                    G[u][v]["active"] = False
                if G.has_edge(v, u):
                    G[v][u]["active"] = False

    sp = precompute_shortest_paths(G, hosts)
    T = generate_od_traffic_matrix(hosts, scenario=scenario, timesteps=timesteps, seed=seed) * float(intensity)
    sim = FlowSimulator(G, hosts, overload_policy="drop", strategy=strategy)

    if silent_degraded_links:
        for dk in silent_degraded_links:
            if "|" in dk:
                u_d, v_d = dk.split("|", 1)
                for idx_e, (u_e, v_e, _) in enumerate(sim.edges):
                    if (u_e == u_d and v_e == v_d) or (u_e == v_d and v_e == u_d):
                        sim.true_cap_scale[idx_e] = 0.25

    step_records = []
    for t in range(timesteps):
        pred_t = od_matrix_to_edge_loads(G, hosts, T[t - 1], path_cache=sp) if t > 0 else od_matrix_to_edge_loads(G, hosts, T[0], path_cache=sp)
        arrivals = od_matrix_to_flow_arrivals(T[t], hosts, t, seed=seed, flows_per_pair=1, default_duration=2)
        rec = sim.step(arrivals, predicted_loads=pred_t)
        step_records.append(rec)

    summary = sim.summarize()
    all_flows = list(sim.active_flows) + list(sim.completed_flows[-60:])

    # Operational flow view (NO true_class)
    operational_flows = []
    evaluation_flows = []
    for f in all_flows[:40]:
        sla_tgt = DEFAULT_SLA_TARGETS.get(f.pred_class, DEFAULT_SLA_TARGETS["Unknown"])
        sla_ok = (f.flow_status not in ("rejected", "unreachable")) and (
            float(f.latency) <= sla_tgt["max_latency_ms"] and float(f.packet_loss) <= sla_tgt["max_loss"]
        )
        operational_flows.append(
            {
                "flow_id": f.flow_id,
                "src": f.src,
                "dst": f.dst,
                "predicted_class": f.pred_class,
                "demand_gbps": round(float(f.demand_gbps), 3),
                "delivered_gbps": round(float(f.delivered_throughput), 3),
                "path": " -> ".join(f.active_path) if f.active_path else "UNREACHABLE",
                "latency_ms": round(float(f.latency), 3),
                "loss_pct": round(float(f.packet_loss * 100.0), 2),
                "status": f.flow_status,
                "sla_met": bool(sla_ok),
            }
        )
        evaluation_flows.append(
            {
                "flow_id": f.flow_id,
                "src": f.src,
                "dst": f.dst,
                "predicted_class": f.pred_class,
                "true_class_eval_only": f.true_class,
                "demand_gbps": round(float(f.demand_gbps), 3),
                "delivered_gbps": round(float(f.delivered_throughput), 3),
                "sla_met": bool(sla_ok),
            }
        )

    return {
        "summary": summary,
        "step_records": step_records,
        "operational_flows": operational_flows,
        "evaluation_flows": evaluation_flows,
    }


def extract_observable_link_telemetry(state: dict, cable_key: str) -> dict:
    """
    Build observable link telemetry summary for the selected link.
    Never exposes hidden simulation ground truth (`true_cap_scale`).
    """
    lf = state.get("latest_frame")
    is_failed = cable_key in state.get("failed_links", set())
    nom_cap = float(state.get("link_cap_gbps", 100.0))
    u_n, v_n = cable_key.split("|", 1)
    edge_cap = float(state["G"][u_n][v_n].get("capacity", nom_cap)) if state["G"].has_edge(u_n, v_n) else nom_cap
    is_explicit_cap = (not is_failed) and (edge_cap < nom_cap - 1e-6)

    if is_failed:
        eff_cap = 0.0
    else:
        eff_cap = edge_cap

    util = float(lf["cable_util"].get(cable_key, 0.0)) if lf else 0.0
    gbps = float(lf["cable_gbps"].get(cable_key, 0.0)) if lf else 0.0
    drop_pct = float(lf["res_prop"].get("drop_rate_pct", 0.0)) if lf else 0.0
    p95_ms = float(lf["res_prop"].get("p95_delay_ms", 0.0)) if lf else 0.0

    # Check if controller telemetry flagged suspected silent degradation (observable only)
    tel_tracker = state.get("link_telemetry") or state.get("telemetry_tracker")
    ewma_util = util
    tel_flagged_silent = cable_key in state.get("suspected_degraded_links", set())

    if tel_tracker is not None:
        for idx_e, (eu, ev, _) in enumerate(state["G"].edges(data=True)):
            if (eu == u_n and ev == v_n) or (eu == v_n and ev == u_n):
                if hasattr(tel_tracker, "states") and tel_tracker.states[idx_e] == "suspected_silent_degradation":
                    tel_flagged_silent = True
                if hasattr(tel_tracker, "ewma_util"):
                    ewma_util = float(tel_tracker.ewma_util[idx_e])
                elif hasattr(tel_tracker, "measured_util") and np.isfinite(tel_tracker.measured_util[idx_e]):
                    ewma_util = float(tel_tracker.measured_util[idx_e])
                break

    health_class = "Physical Failure" if is_failed else ("Explicit Cap Reduction" if is_explicit_cap else "Healthy")
    confidence = "1.00 (Port Down)" if is_failed else ("1.00 (Configured)" if is_explicit_cap else "Normal")

    if not is_failed and not is_explicit_cap:
        if tel_flagged_silent:
            health_class = "Suspected Silent Degradation"
            confidence = "Observable EWMA / Queue-Loss Anomaly"
        elif util >= 0.75:
            health_class = "Normal Congestion"
            confidence = f"High Utilisation ({util * 100:.1f}%)"

    return {
        "link": cable_key.replace("|", " <-> "),
        "configured_cap_gbps": round(nom_cap, 2),
        "observable_effective_cap_gbps": round(eff_cap, 2),
        "throughput_gbps": 0.0 if is_failed else round(gbps, 2),
        "utilisation_pct": 0.0 if is_failed else round(util * 100.0, 1),
        "ewma_utilisation_pct": 0.0 if is_failed else round(ewma_util * 100.0, 1),
        "queueing_delay_ms": round(p95_ms, 3),
        "packet_loss_pct": round(drop_pct, 3),
        "health_classification": health_class,
        "detection_evidence": confidence,
    }


def load_phase4_research_results(base_dir: Path | None = None) -> dict:
    """
    Read actual Phase 4 validation JSON files. Gracefully reports missing files
    instead of hardcoding or crashing.
    """
    target = base_dir or PHASE4_DIR
    files = {
        "config": "experiment_config.json",
        "forecasting": "forecasting_validation.json",
        "classification": "congestion_classification.json",
        "routing": "routing_comparison.json",
        "ablation": "ablation_and_stats.json",
        "degradation": "degradation_detection.json",
        "linalg": "linalg_validation.json",
    }
    loaded: dict = {}
    missing: list[str] = []
    for key, fname in files.items():
        fpath = target / fname
        if fpath.exists():
            try:
                loaded[key] = json.loads(fpath.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                missing.append(fname)
        else:
            missing.append(fname)
    return {"available": len(loaded) > 0, "data": loaded, "missing": missing, "directory": str(target)}


def get_sdn_validation_status(base_dir: Path | None = None) -> dict:
    """
    Inspect secondary Mininet/OVS/os-ken SDN status and any recorded experiment results.
    Never fabricates live Mininet measurements when Linux/Mininet is unavailable.
    """
    target = base_dir or SDN_DIR
    try:
        from sdn_emulation.clos_mininet_topo import MININET_AVAILABLE
        from sdn_emulation.osken_wcmp_controller import OSKEN_AVAILABLE
    except ImportError:
        MININET_AVAILABLE = False
        OSKEN_AVAILABLE = False

    topo_cfg_path = target / "configs" / "topology_mapping.json"
    active_pol_path = target / "configs" / "active_policy.json"
    results_path = target / "results" / "sdn_experiment_results.json"

    topo_cfg = json.loads(topo_cfg_path.read_text(encoding="utf-8")) if topo_cfg_path.exists() else None
    active_pol = json.loads(active_pol_path.read_text(encoding="utf-8")) if active_pol_path.exists() else None
    recorded_results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else None

    return {
        "mininet_available": bool(MININET_AVAILABLE),
        "osken_available": bool(OSKEN_AVAILABLE),
        "live_status": "Connected / Ready" if (MININET_AVAILABLE and OSKEN_AVAILABLE) else "Unavailable (Pending Ubuntu/WSL2)",
        "topology": topo_cfg.get("testbed_name") if topo_cfg else "Representative-2x2x4-Clos",
        "openflow_version": topo_cfg.get("controller", {}).get("openflow_version", "1.3") if topo_cfg else "1.3",
        "active_policy": active_pol,
        "recorded_results": recorded_results,
    }

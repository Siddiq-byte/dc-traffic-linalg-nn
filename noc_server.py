from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlparse
import numpy as np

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
from src.topology import FABRIC_PRESETS
from src.ui_integration import (
    extract_observable_link_telemetry,
    load_phase4_research_results,
    run_flow_level_experiment,
)

ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
LOCK = threading.Lock()

CURRENT_CFG = {
    "dataset_source": "Alibaba Cluster Trace GPU v2026 (Real Server RX/TX)",
    "topology_preset": "Pod-16H",
    "scenario": "Link Failure",
    "alpha": 0.55,
    "beta": 0.30,
    "gamma": 0.20,
    "svd_rank": 3,
    "link_cap_gbps": 100.0,
    "max_steps": 45,
}
STATE: dict | None = None


def _clean(obj):
    """Recursively convert numpy types and NaN/Inf into strict JSON-safe primitives."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return 0.0 if (math.isnan(v) or math.isinf(v)) else round(v, 5)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _ensure_state() -> dict:
    global STATE
    if STATE is None:
        STATE = init_experiment_state(
            dataset_source=CURRENT_CFG["dataset_source"],
            topology_preset=CURRENT_CFG["topology_preset"],
            scenario=CURRENT_CFG["scenario"],
            alpha=CURRENT_CFG["alpha"],
            beta=CURRENT_CFG["beta"],
            gamma=CURRENT_CFG["gamma"],
            svd_rank=CURRENT_CFG["svd_rank"],
            link_cap_gbps=CURRENT_CFG["link_cap_gbps"],
            sim_mode="od_matrix",
        )
        STATE["max_steps"] = min(int(CURRENT_CFG["max_steps"]), STATE["max_steps"])
        step_experiment(STATE, num_steps=4)
    return STATE


def _build_snapshot(state: dict, include_math: bool = False) -> dict:
    lf = state.get("latest_frame")
    h = state["history"]
    mi = state["model_info"]
    fe = state["forecast_eval"]["gru"]

    link_details = {}
    for c in state["topo_cables"]:
        k = c["key"]
        link_details[k] = extract_observable_link_telemetry(state, k)

    snap = {
        "config": {
            "dataset_source": state["dataset_source"],
            "is_alibaba": state["is_alibaba"],
            "topology_preset": state["topology_preset"],
            "scenario": state["scenario"],
            "link_cap_gbps": state["link_cap_gbps"],
            "alpha": state["alpha"],
            "beta": state["beta"],
            "gamma": state["gamma"],
            "svd_rank": state["svd_rank"],
            "ai_active": state.get("ai_active", True),
            "presets": {k: v.name for k, v in FABRIC_PRESETS.items() if k in ("Pod-8H", "Pod-16H", "Cluster-32H")},
        },
        "status": state["status"],
        "step": state["current_step"],
        "max_steps": state["max_steps"],
        "hosts": state["hosts"],
        "topo_nodes": state["topo_nodes"],
        "topo_cables": state["topo_cables"],
        "failed_links": sorted(list(state["failed_links"])),
        "silent_degraded_links": list(state.get("silent_degraded_links", {}).keys()),
        "suspected_degraded": sorted(list(state.get("suspected_degraded_links", set()))),
        "traffic_modifiers": state["traffic_modifiers"],
        "rx_unit": state["rx_unit"],
        "link_details": link_details,
        "latest": {
            "step": lf["step"] if lf else 0,
            "severity": lf["severity"] if lf else "Ready",
            "cable_util": lf["cable_util"] if lf else {},
            "cable_gbps": lf["cable_gbps"] if lf else {},
            "cable_util_base": lf["cable_util_base"] if lf else {},
            "cable_gbps_base": lf["cable_gbps_base"] if lf else {},
            "flow_trace": lf.get("flow_trace") if lf else None,
            "spine_shares": lf["spn_meta"]["shares"] if lf else {},
            "spine_terms": lf["spn_meta"]["terms"] if lf else {},
            "prediction_rows": lf.get("prediction_rows", []) if lf else [],
            "metrics_prop": {
                "throughput_gbps": lf["res_prop"]["throughput_gbps"] if lf else 0.0,
                "drop_rate_pct": lf["res_prop"]["drop_rate_pct"] if lf else 0.0,
                "peak_util_pct": lf["res_prop"]["peak_util_pct"] if lf else 0.0,
                "p95_delay_ms": lf["res_prop"]["p95_delay_ms"] if lf else 0.0,
                "fct_ms": lf["res_prop"]["fct_ms"] if lf else 0.0,
                "fiedler_lambda2": lf["res_prop"]["fiedler_lambda2"] if lf else 0.0,
            },
            "metrics_base": {
                "throughput_gbps": lf["res_base"]["throughput_gbps"] if lf else 0.0,
                "drop_rate_pct": lf["res_base"]["drop_rate_pct"] if lf else 0.0,
                "peak_util_pct": lf["res_base"]["peak_util_pct"] if lf else 0.0,
                "p95_delay_ms": lf["res_base"]["p95_delay_ms"] if lf else 0.0,
                "fct_ms": lf["res_base"]["fct_ms"] if lf else 0.0,
            },
        },
        "decision": state.get("latest_decision"),
        "history": {
            "steps": h["steps"][-60:],
            "actual_rx": h["actual_rx"][-60:],
            "pred_rx": h["pred_rx"][-60:],
            "actual_tx": h["actual_tx"][-60:],
            "pred_tx": h["pred_tx"][-60:],
            "peak_util_base": h["peak_util_base"][-60:],
            "peak_util_prop": h["peak_util_prop"][-60:],
            "congestion_count_prop": h["congestion_count_prop"][-60:],
            "congestion_severity_prop": h["congestion_severity_prop"][-60:],
            "throughput_base": h["throughput_base"][-60:],
            "throughput_prop": h["throughput_prop"][-60:],
            "drop_rate_base": h["drop_rate_base"][-60:],
            "drop_rate_prop": h["drop_rate_prop"][-60:],
            "p95_delay_base": h["p95_delay_base"][-60:],
            "p95_delay_prop": h["p95_delay_prop"][-60:],
            "fct_base": h["fct_base"][-60:],
            "fct_prop": h["fct_prop"][-60:],
            "fiedler_prop": h["fiedler_prop"][-60:],
            "path_shares": h["path_shares"][-60:],
        },
        "model_info": {
            "name": mi.get("name"),
            "status": mi.get("status"),
            "params": mi.get("params", 0),
            "infer_ms": mi.get("infer_ms", 0.0),
            "horizons": mi.get("horizons", [1]),
            "confusion_matrix": mi.get("confusion_matrix"),
            "classification_report": mi.get("classification_report"),
            "eval": fe,
        },
        "event_log": list(reversed(state["event_log"][-35:])),
    }

    if include_math:
        mctx = compute_contextual_math(state)
        lap = mctx["laplacian"]
        svd = mctx["svd"]
        dec = mctx["decomp"]
        L_mat = lap["laplacian"]
        snap["math"] = {
            "node_order": lap["node_order"],
            "adjacency": lap["adjacency"],
            "degree": lap["degree"],
            "laplacian": L_mat,
            "eigenvalues": lap["eigenvalues"],
            "fiedler_value": lap["fiedler_value"],
            "fiedler_vector": lap["fiedler_vector"],
            "symmetry_err": float(np.max(np.abs(L_mat - L_mat.T))) if L_mat.size else 0.0,
            "row_sum_err": float(np.max(np.abs(L_mat.sum(axis=1)))) if L_mat.size else 0.0,
            "svd_singular_values": svd["singular_values"][:12],
            "svd_cumulative_energy": svd["cumulative_energy"][:12],
            "svd_top_k_energy_pct": svd["top_k_energy_pct"],
            "svd_recon_rmse": svd["recon_rmse"],
            "sparse_anomaly_scores": dec["anomaly_scores"][-30:],
        }
    return _clean(snap)


def _get_ai_forecast_sample(state: dict, server_idx: int = 0, window_idx: int = 2, channel: int = 0) -> dict:
    ali_b = state.get("ali_bundle")
    if ali_b is not None and "pred_test" in ali_b and "y_test" in ali_b and "X_test" in ali_b:
        unique_srvs = sorted(set(ali_b["meta_servers"].tolist()))[:25]
        s_idx = max(0, min(server_idx, len(unique_srvs) - 1))
        srv_id = unique_srvs[s_idx]
        mask_s = np.where(ali_b["meta_servers"] == srv_id)[0]
        w_idx = max(0, min(window_idx, len(mask_s) - 1))
        g_idx = int(mask_s[w_idx])
        ch = 0 if channel == 0 else 1
        past_12 = np.expm1(np.clip(ali_b["X_test"][g_idx, :, ch], 0.0, 10.0))
        true_6 = ali_b["y_test"][g_idx, :, ch]
        pred_6 = ali_b["pred_test"][g_idx, :, ch]
        return _clean({
            "mode": "alibaba",
            "servers": unique_srvs,
            "selected_server": srv_id,
            "max_window": max(0, len(mask_s) - 1),
            "window_idx": w_idx,
            "channel": "RX" if ch == 0 else "TX",
            "past": past_12,
            "true_future": true_6,
            "pred_future": pred_6,
            "window_mae": float(np.mean(np.abs(true_6 - pred_6))),
            "unit": "GiB/s",
            "threshold": 0.50,
        })

    # Synthetic link forecast fallback
    ls_edges = [(i, f"{u}->{v}") for i, (u, v, d) in enumerate(state["edges"]) if d["tier"] == "leaf-spine"]
    s_idx = max(0, min(server_idx, len(ls_edges) - 1))
    e_i, e_lbl = ls_edges[s_idx]
    n_pts = min(36, len(state["obs_series"]))
    obs = state["obs_series"][:n_pts, e_i]
    prd = state["pred_timeline"][:n_pts, e_i]
    return _clean({
        "mode": "synthetic",
        "servers": [lbl for _, lbl in ls_edges],
        "selected_server": e_lbl,
        "max_window": 0,
        "window_idx": 0,
        "channel": "LOAD",
        "past": obs[:24],
        "true_future": obs[24:],
        "pred_future": prd[24:],
        "window_mae": float(np.mean(np.abs(obs[24:] - prd[24:]))) if len(obs) > 24 else 0.0,
        "unit": "Gbps",
        "threshold": 0.75 * state["link_cap_gbps"],
    })


class NOCHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # Keep terminal clean

    def _send_json(self, obj: dict, code: int = 200):
        raw = json.dumps(_clean(obj), allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/state":
            with LOCK:
                st = _ensure_state()
                inc_m = qs.get("math", ["0"])[0] == "1"
                return self._send_json(_build_snapshot(st, include_math=inc_m))

        if path == "/api/math":
            with LOCK:
                st = _ensure_state()
                return self._send_json(_build_snapshot(st, include_math=True)["math"])

        if path == "/api/openflow":
            with LOCK:
                st = _ensure_state()
                strat = qs.get("strategy", ["Predictive + Spectral (Proposed)"])[0]
                return self._send_json(export_openflow_rules(st, strat))

        if path == "/api/phase4":
            return self._send_json(load_phase4_research_results())

        if path == "/api/ai_forecast":
            with LOCK:
                st = _ensure_state()
                si = int(qs.get("server_idx", ["0"])[0])
                wi = int(qs.get("window_idx", ["2"])[0])
                ch = int(qs.get("channel", ["0"])[0])
                return self._send_json(_get_ai_forecast_sample(st, si, wi, ch))

        if path == "/api/flow_sim":
            with LOCK:
                st = _ensure_state()
                res = run_flow_level_experiment(
                    topology_preset=st["topology_preset"],
                    scenario="Bursty" if st["scenario"] in ("Normal", "Link Failure") else st["scenario"],
                    link_cap_gbps=float(st["link_cap_gbps"]),
                    timesteps=14,
                    seed=42,
                    intensity=float(st["traffic_modifiers"]["intensity"]),
                    strategy="Predictive + Spectral (Proposed)" if st.get("ai_active", True) else "ECMP (5-Tuple Hash)",
                    failed_links=set(st["failed_links"]),
                    silent_degraded_links=set(st.get("silent_degraded_links", {}).keys()),
                )
                return self._send_json(res)

        # Static file serving from frontend/
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        fpath = (FRONTEND_DIR / rel).resolve()
        if not str(fpath).startswith(str(FRONTEND_DIR.resolve())) or not fpath.exists() or not fpath.is_file():
            self.send_error(404, f"Not found: {rel}")
            return
        mime, _ = mimetypes.guess_type(str(fpath))
        raw = fpath.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8" if (mime or "").startswith("text") or (mime or "").endswith("javascript") else (mime or "application/octet-stream"))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        global STATE
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._read_body()

        with LOCK:
            if path == "/api/init":
                for k in ("dataset_source", "topology_preset", "scenario", "alpha", "beta", "gamma", "svd_rank", "link_cap_gbps", "max_steps"):
                    if k in body:
                        CURRENT_CFG[k] = body[k]
                STATE = init_experiment_state(
                    dataset_source=str(CURRENT_CFG["dataset_source"]),
                    topology_preset=str(CURRENT_CFG["topology_preset"]),
                    scenario=str(CURRENT_CFG["scenario"]),
                    alpha=float(CURRENT_CFG["alpha"]),
                    beta=float(CURRENT_CFG["beta"]),
                    gamma=float(CURRENT_CFG["gamma"]),
                    svd_rank=int(CURRENT_CFG["svd_rank"]),
                    link_cap_gbps=float(CURRENT_CFG["link_cap_gbps"]),
                    sim_mode="od_matrix",
                )
                STATE["max_steps"] = min(int(CURRENT_CFG["max_steps"]), STATE["max_steps"])
                step_experiment(STATE, num_steps=int(body.get("warmup_steps", 4)))
                return self._send_json(_build_snapshot(STATE, include_math=True))

            st = _ensure_state()

            if path == "/api/step":
                n = max(1, min(20, int(body.get("steps", 1))))
                if st["current_step"] >= st["max_steps"]:
                    # Seamless loop reset for continuous live NOC playback
                    saved_failed = set(st["failed_links"])
                    saved_deg = dict(st.get("silent_degraded_links", {}))
                    saved_mods = dict(st["traffic_modifiers"])
                    saved_ai = bool(st.get("ai_active", True))
                    STATE = init_experiment_state(
                        dataset_source=st["dataset_source"],
                        topology_preset=st["topology_preset"],
                        scenario=st["scenario"],
                        alpha=st["alpha"],
                        beta=st["beta"],
                        gamma=st["gamma"],
                        svd_rank=st["svd_rank"],
                        link_cap_gbps=st["link_cap_gbps"],
                        sim_mode="od_matrix",
                    )
                    STATE["max_steps"] = min(int(CURRENT_CFG["max_steps"]), STATE["max_steps"])
                    STATE["ai_active"] = saved_ai
                    STATE["traffic_modifiers"] = saved_mods
                    for fk in saved_failed:
                        STATE["failed_links"].add(fk)
                    for dk, sc in saved_deg.items():
                        inject_silent_degradation(STATE, dk, true_cap_scale=sc)
                    st = STATE
                st["status"] = "running"
                step_experiment(st, num_steps=n)
                return self._send_json(_build_snapshot(st, include_math=bool(body.get("include_math", False))))

            if path == "/api/params":
                if "alpha" in body: st["alpha"] = float(body["alpha"])
                if "beta" in body: st["beta"] = float(body["beta"])
                if "gamma" in body: st["gamma"] = float(body["gamma"])
                if "svd_rank" in body: st["svd_rank"] = int(body["svd_rank"])
                if "ai_active" in body: st["ai_active"] = bool(body["ai_active"])
                if "intensity" in body: st["traffic_modifiers"]["intensity"] = float(body["intensity"])
                step_experiment(st, num_steps=1)
                return self._send_json(_build_snapshot(st, include_math=bool(body.get("include_math", False))))

            if path == "/api/link_action":
                action = body.get("action", "")
                link = body.get("link", "")
                if action == "cut":
                    inject_link_failure(st, link)
                elif action == "restore":
                    restore_link(st, link)
                elif action == "degrade":
                    inject_silent_degradation(st, link, true_cap_scale=float(body.get("scale", 0.14)))
                    step_experiment(st, num_steps=3)
                elif action == "clear_degrade":
                    restore_silent_degradation(st, link)
                    step_experiment(st, num_steps=2)
                elif action == "cap_reduce":
                    inject_explicit_capacity_reduction(st, link, scale=float(body.get("scale", 0.40)))
                    step_experiment(st, num_steps=1)
                elif action == "toggle_cut":
                    if link in st["failed_links"]:
                        restore_link(st, link)
                    else:
                        inject_link_failure(st, link)
                return self._send_json(_build_snapshot(st, include_math=True))

            if path == "/api/mission":
                m = body.get("mission", "healthy")
                primary = next((c["key"] for c in st["topo_cables"] if c["key"] == "TOR-0|SPN-0"), st["topo_cables"][0]["key"])
                if m == "healthy":
                    for fl in list(st["failed_links"]): restore_link(st, fl)
                    for dl in list(st.get("silent_degraded_links", {}).keys()): restore_silent_degradation(st, dl)
                    st["traffic_modifiers"] = {"intensity": 1.0, "spike_remaining": 0, "incast_tor": None, "hotspot_host": None, "custom_flow": None}
                    st["ai_active"] = True
                    step_experiment(st, num_steps=2)
                elif m == "gray_failure":
                    for fl in list(st["failed_links"]): restore_link(st, fl)
                    st["traffic_modifiers"] = {"intensity": 1.35, "spike_remaining": 0, "incast_tor": None, "hotspot_host": None, "custom_flow": None}
                    st["ai_active"] = True
                    inject_silent_degradation(st, primary, true_cap_scale=0.12)
                    step_experiment(st, num_steps=5)
                elif m == "incast":
                    st["traffic_modifiers"]["incast_tor"] = body.get("tor", "TOR-1")
                    st["traffic_modifiers"]["spike_remaining"] = 6
                    st["traffic_modifiers"]["intensity"] = 1.4
                    st["ai_active"] = True
                    step_experiment(st, num_steps=3)
                elif m == "cut_trace":
                    st["ai_active"] = True
                    st["traffic_modifiers"]["custom_flow"] = {"src": st["hosts"][0], "dst": st["hosts"][-1], "gbps": 65.0}
                    if primary not in st["failed_links"]:
                        inject_link_failure(st, primary)
                    else:
                        step_experiment(st, num_steps=2)
                elif m == "spike":
                    st["traffic_modifiers"]["spike_remaining"] = 5
                    step_experiment(st, num_steps=2)
                elif m == "custom_flow":
                    src = body.get("src", st["hosts"][0])
                    dst = body.get("dst", st["hosts"][-1])
                    gbps = float(body.get("gbps", 60.0))
                    st["traffic_modifiers"]["custom_flow"] = None if body.get("clear") else {"src": src, "dst": dst, "gbps": gbps}
                    step_experiment(st, num_steps=2)
                return self._send_json(_build_snapshot(st, include_math=True))

        self.send_error(404, f"Unknown endpoint: {path}")


def main(host: str = "127.0.0.1", port: int = 8080):
    print(f"Booting Hyperscale NOC Command Center backend on http://{host}:{port} ...", flush=True)
    _ensure_state()
    srv = ThreadingHTTPServer((host, port), NOCHandler)
    print(f"LIVE -> Open http://{host}:{port} in Chrome/Edge (Ctrl+C to stop)", flush=True)
    import webbrowser; webbrowser.open(f'http://{host}:{port}')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down NOC server.")
        srv.server_close()


if __name__ == "__main__":
    main()
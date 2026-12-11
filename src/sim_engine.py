from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch

from src.linalg_ops import (
    analyze_traffic_svd,
    classify_congestion_states,
    compute_laplacian_spectrum,
    decompose_traffic_lowrank_sparse,
)
from src.link_telemetry import LinkTelemetry, TelemetryConfig
from src.flow_sim import FlowSimulator, od_matrix_to_flow_arrivals
from src.models import (
    TrafficGRU,
    TrafficMLP,
    calibrate_congestion_threshold,
    evaluate_predictions,
    make_window_dataset,
    train_model,
)
from src.routing import (
    ALL_STRATEGIES,
    active_shortest_paths,
    build_active_graph_view,
    generate_openflow_wcmp_rules,
    route_od_with_strategy,
)
from src.topology import (
    FABRIC_PRESETS,
    apply_scenario_impairments,
    build_dc_fabric,
    generate_od_traffic_matrix,
    od_matrix_to_edge_loads,
    precompute_shortest_paths,
)

ARTIFACT_MODELS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "models"


def _ts_now() -> str:
    return datetime.now().strftime("%H:%M:%S")


@lru_cache(maxsize=4)
def _load_keras_cached(model_filename: str):
    import tensorflow as tf
    return tf.keras.models.load_model(ARTIFACT_MODELS_DIR / model_filename)


def extract_topo_descriptors(G) -> tuple[list[dict], list[dict]]:
    """Return node (with rack leaf mapping) and unique bidirectional cable descriptors."""
    topo_nodes = [{"id": n, "role": d["role"], "leaf": d.get("leaf")} for n, d in G.nodes(data=True)]
    seen = set()
    topo_cables = []
    for u, v, d in G.edges(data=True):
        if d["tier"] == "host-leaf":
            h_n = u if u.startswith("H-") else v
            t_n = v if u.startswith("H-") else u
            key, n1, n2 = f"{h_n}|{t_n}", h_n, t_n
        else:
            t_n = u if u.startswith("TOR-") else v
            s_n = v if u.startswith("TOR-") else u
            key, n1, n2 = f"{t_n}|{s_n}", t_n, s_n
        if key not in seen:
            seen.add(key)
            topo_cables.append(
                {
                    "from": n1,
                    "to": n2,
                    "tier": d["tier"],
                    "key": key,
                    "capacity": float(d.get("capacity", 100.0)),
                }
            )
    return topo_nodes, topo_cables


def _cable_key_to_pair(key: str) -> tuple[str, str]:
    a, b = key.split("|", 1)
    return a, b


def _apply_failed_links_to_graph(G, failed_links: set[str]) -> None:
    """Mutate actual NetworkX DiGraph edge availability based on failed_links."""
    for u, v, d in G.edges(data=True):
        d["active"] = True
    for key in failed_links:
        a, b = _cable_key_to_pair(key)
        if G.has_edge(a, b):
            G[a][b]["active"] = False
        if G.has_edge(b, a):
            G[b][a]["active"] = False


def _compute_spine_costs_and_shares(
    G,
    edges: list,
    res: dict,
    pred_loads: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
) -> dict:
    """Compute per-spine cost terms and WCMP split percentages from actual routing loads."""
    loads = res["loads"]
    spines = sorted([n for n, d in G.nodes(data=True) if d.get("role") == "spine"])
    spn_indices = {s: [] for s in spines}
    spn_load = {s: 0.0 for s in spines}
    spn_cap = {s: 0.0 for s in spines}
    spn_egress = {s: 0.0 for s in spines}

    for idx, (u, v, d) in enumerate(edges):
        if not d.get("active", True):
            continue
        for node in (u, v):
            if node in spn_indices:
                spn_indices[node].append(idx)
                spn_load[node] += float(pred_loads[idx])
                spn_cap[node] += max(float(d["capacity"]), 1.0)
        if d["tier"] == "leaf-spine":
            s_node = v if v in spn_egress else (u if u in spn_egress else None)
            if s_node:
                spn_egress[s_node] += float(loads[idx]) * 0.5

    spn_util = {s: spn_load[s] / max(spn_cap[s], 1.0) for s in spines}
    max_u = max(max(spn_util.values(), default=1.0), 1e-3)
    tot_egress = sum(spn_egress.values())

    terms = {}
    shares = {}
    for s in spines:
        idxs = spn_indices[s]
        if idxs:
            u_vals = [float(pred_loads[k]) / max(float(edges[k][2]["capacity"]), 1.0) for k in idxs]
            u_hat = float(np.mean(u_vals))
            d_vals = [
                float(edges[k][2]["base_delay"]) / max(1.0 - min(u_vals[m], 0.93), 0.07)
                for m, k in enumerate(idxs)
            ]
            d_est = float(np.mean(d_vals))
        else:
            u_hat, d_est = 1.0, 12.0
        s_rat = spn_util[s] / max_u
        eff_g = gamma if "Spectral" in res["strategy"] else 0.0
        c_val = 1.0 + alpha * (u_hat ** 2) * 11.5 + beta * d_est * 3.2 + eff_g * (s_rat ** 2) * 12.5
        terms[s] = {
            "u_hat": round(u_hat, 3),
            "d_est": round(d_est, 3),
            "s_rat": round(s_rat, 3),
            "cost": round(c_val, 3),
        }
        shares[s] = round((spn_egress[s] / tot_egress * 100.0) if tot_egress > 1e-6 else (100.0 / max(len(spines), 1)), 2)

    return {"terms": terms, "shares": shares}


@lru_cache(maxsize=6)
def _load_alibaba_cached_tensors(topology_preset: str, link_cap_gbps: float) -> dict:
    """Load Alibaba bundle and run a single batched .keras inference mapped onto the selected Clos scale."""
    G, hosts = build_dc_fabric(preset=topology_preset)
    for _, _, d in G.edges(data=True):
        d["capacity"] = float(link_cap_gbps)
    p_cache = precompute_shortest_paths(G, hosts)
    n_hosts = len(hosts)

    ali_rep = json.loads((ARTIFACT_MODELS_DIR / "alibaba_report.json").read_text(encoding="utf-8"))
    npz = np.load(ARTIFACT_MODELS_DIR / "alibaba_bundle.npz", allow_pickle=False)
    ali_bundle = {k: npz[k] for k in npz.files}
    ali_model = _load_keras_cached("alibaba_forecaster.keras")

    servers_u = sorted(set(ali_bundle["meta_servers"].tolist()))
    srv_means = []
    for s_id in servers_u:
        m = ali_bundle["meta_servers"] == s_id
        srv_means.append((float(np.mean(ali_bundle["y_test"][m][:, 0, :])), s_id))
    srv_means.sort(reverse=True)
    top_srvs = [s for _, s in srv_means[:n_hosts]]
    while len(top_srvs) < n_hosts:
        top_srvs.append(top_srvs[len(top_srvs) % max(len(srv_means), 1)])

    min_len = min(int(np.sum(ali_bundle["meta_servers"] == s)) for s in set(top_srvs))
    n_steps = max(20, min_len)
    real_rx = np.zeros((n_steps, n_hosts), dtype=np.float32)
    real_tx = np.zeros((n_steps, n_hosts), dtype=np.float32)
    pred_rx = np.zeros((n_steps, n_hosts), dtype=np.float32)
    pred_tx = np.zeros((n_steps, n_hosts), dtype=np.float32)

    X_list = []
    for h_i, s_id in enumerate(top_srvs):
        m = ali_bundle["meta_servers"] == s_id
        Xs = ((ali_bundle["X_test"][m][:n_steps] - ali_bundle["scaler_mean"]) / ali_bundle["scaler_std"]).astype(np.float32)
        ys = ali_bundle["y_test"][m][:n_steps, 0, :]
        X_list.append(Xs)
        real_tx[:, h_i] = ys[:, 0] * 8.589934592
        real_rx[:, h_i] = ys[:, 1] * 8.589934592

    X_batch = np.concatenate(X_list, axis=0)
    ps_all = np.clip(np.expm1(np.clip(ali_model.predict(X_batch, verbose=0), -2.0, 10.0)), 0.0, None)[:, 0, :]
    for h_i in range(n_hosts):
        ps_h = ps_all[h_i * n_steps : (h_i + 1) * n_steps]
        pred_tx[:, h_i] = ps_h[:, 0] * 8.589934592
        pred_rx[:, h_i] = ps_h[:, 1] * 8.589934592

    peak_raw = max(float(np.max(real_tx + real_rx)), 1.0)
    fab_scale = (0.88 * link_cap_gbps) / peak_raw

    T = np.zeros((n_steps, n_hosts, n_hosts), dtype=np.float32)
    T_pred = np.zeros((n_steps, n_hosts, n_hosts), dtype=np.float32)
    for t in range(n_steps):
        w_dst = (real_rx[t] + 1e-3) / np.sum(real_rx[t] + 1e-3)
        w_pdst = (pred_rx[t] + 1e-3) / np.sum(pred_rx[t] + 1e-3)
        for i in range(n_hosts):
            T[t, i, :] = (real_tx[t, i] * fab_scale) * w_dst
            T[t, i, i] = 0.0
            T_pred[t, i, :] = (pred_tx[t, i] * fab_scale) * w_pdst
            T_pred[t, i, i] = 0.0

    obs_series = np.stack(
        [od_matrix_to_edge_loads(G, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache) for t in range(n_steps)],
        axis=0,
    ).astype(np.float32)
    pred_timeline = np.stack(
        [od_matrix_to_edge_loads(G, hosts, T_pred[t], path_mode="ecmp_hash", path_cache=p_cache) for t in range(n_steps)],
        axis=0,
    ).astype(np.float32)

    return {
        "T": T,
        "obs_series": obs_series,
        "pred_timeline": pred_timeline,
        "real_rx": real_rx,
        "real_tx": real_tx,
        "pred_rx": pred_rx,
        "pred_tx": pred_tx,
        "ali_rep": ali_rep,
        "ali_bundle": ali_bundle,
    }


def init_experiment_state(
    dataset_source: str,
    topology_preset: str,
    scenario: str,
    alpha: float,
    beta: float,
    gamma: float,
    svd_rank: int,
    link_cap_gbps: float = 100.0,
    sim_mode: str = "od_matrix",
) -> dict:
    """Initialize a complete experiment state backed by real topology, data, and models."""
    is_alibaba = dataset_source.startswith("Alibaba")
    eff_preset = topology_preset if topology_preset in FABRIC_PRESETS else "Pod-8H"
    G, hosts = build_dc_fabric(preset=eff_preset)

    for _, _, d in G.edges(data=True):
        d["capacity"] = float(link_cap_gbps)

    degraded_keys = []
    if not is_alibaba and scenario == "Link Failure":
        degraded_keys = apply_scenario_impairments(G, "Link Failure")

    p_cache = precompute_shortest_paths(G, hosts)
    edges = list(G.edges(data=True))
    topo_nodes, topo_cables = extract_topo_descriptors(G)

    events = [
        {
            "sim_t": 0,
            "wall_time": _ts_now(),
            "type": "DATASET_LOADED",
            "severity": "info",
            "message": (
                f"Loaded Alibaba Cluster Trace GPU v2026 (7-day hourly window, top {len(hosts)} servers) mapped onto {eff_preset} fabric."
                if is_alibaba
                else f"Generated synthetic {scenario} OD traffic tensor on {eff_preset} ({G.number_of_nodes()} nodes, {G.number_of_edges()} directed links, {link_cap_gbps:.0f} Gbps)."
            ),
        }
    ]

    if is_alibaba:
        cached = _load_alibaba_cached_tensors(eff_preset, float(link_cap_gbps))
        T = cached["T"]
        obs_series = cached["obs_series"]
        pred_timeline = cached["pred_timeline"]
        ali_rep = cached["ali_rep"]
        ali_bundle = cached["ali_bundle"]
        real_rx, real_tx = cached["real_rx"], cached["real_tx"]
        pred_rx, pred_tx = cached["pred_rx"], cached["pred_tx"]

        model_info = {
            "name": "TCN-GRU-MHA (.keras)",
            "status": "Pretrained .keras Loaded (Zero Retraining)",
            "params": int(ali_rep["params"]),
            "infer_ms": float(ali_rep.get("infer_ms", 0.0)),
            "horizons": [1, 3, 6],
            "mae_gibps": float(ali_rep["test_metrics_gibps"]["h1_rx"]["mae"]),
            "rmse_gibps": float(ali_rep["test_metrics_gibps"]["h1_rx"]["rmse"]),
            "wape_pct": float(ali_rep["test_metrics_gibps"]["h1_rx"].get("wape_pct", 0.0)),
            "mape_pct": float(ali_rep["test_metrics_gibps"]["h1_rx"]["mape_masked_pct"]),
            "r2": float(ali_rep["test_metrics_gibps"]["h1_rx"]["r2"]),
            "tx_mae_gibps": float(ali_rep["test_metrics_gibps"]["h1_tx"]["mae"]),
            "tx_r2": float(ali_rep["test_metrics_gibps"]["h1_tx"]["r2"]),
            "classification_report": ali_rep["classification_report"],
            "confusion_matrix": ali_rep["confusion_matrix"],
        }
        forecast_eval = {
            "gru": {
                "mae": round(model_info["mae_gibps"] * 8.5899, 2),
                "rmse": round(model_info["rmse_gibps"] * 8.5899, 2),
                "mape": model_info["mape_pct"],
                "precision": round(ali_rep["classification_report"]["High"]["precision"], 3),
                "recall": round(ali_rep["classification_report"]["High"]["recall"], 3),
                "f1": round(ali_rep["classification_report"]["High"]["f1-score"], 3),
                "macro_f1": round(ali_rep["classification_report"]["macro avg"]["f1-score"], 3),
                "weighted_f1": round(ali_rep["classification_report"]["weighted avg"]["f1-score"], 3),
                "accuracy": round(ali_rep["classification_report"]["accuracy"], 3),
            },
            "mlp": None,
        }
        rx_series = np.sum(real_rx, axis=1)
        tx_series = np.sum(real_tx, axis=1)
        pred_rx_series = np.sum(pred_rx, axis=1)
        pred_tx_series = np.sum(pred_tx, axis=1)
        rx_unit = "GiB/s"
    else:
        scen_gen = "Uniform" if scenario == "Normal" else scenario
        T = generate_od_traffic_matrix(hosts, scenario=scen_gen, timesteps=90, seed=42)
        obs_series = np.stack(
            [od_matrix_to_edge_loads(G, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache) for t in range(len(T))],
            axis=0,
        ).astype(np.float32)
        lookback = 12
        split_t = max(lookback + 2, int(0.8 * len(obs_series)))
        scale = max(float(np.max(obs_series[:split_t])), 1.0)
        X, y = make_window_dataset(obs_series / scale, lookback=lookback, horizon=1)
        split = max(1, split_t - lookback)
        cong_thresh = 0.75 * link_cap_gbps
        y_te_gbps = y[split:] * scale

        clos_keras_path = ARTIFACT_MODELS_DIR / "clos_forecaster.keras"
        if eff_preset == "Pod-8H" and clos_keras_path.exists():
            k_meta = json.loads((ARTIFACT_MODELS_DIR / "clos_metadata.json").read_text(encoding="utf-8"))
            k_scale = float(k_meta["global_scale_gbps"])
            k_model = _load_keras_cached("clos_forecaster.keras")
            X_k, _ = make_window_dataset(obs_series / k_scale, lookback=lookback, horizon=1)
            all_preds = np.clip(k_model.predict(X_k, verbose=0) * k_scale, 0.0, None)
            gru_eval = evaluate_predictions(y_te_gbps, all_preds[split:], congestion_threshold=cong_thresh, pred_threshold=cong_thresh, med_threshold=0.55 * link_cap_gbps)
            mlp_eval = None
            model_info = {
                "name": "TCN-GRU-MHA Clos (.keras)",
                "status": "Pretrained .keras Loaded (Zero Retraining)",
                "params": int(k_meta["params"]),
                "infer_ms": 0.0,
                "horizons": [1],
                "classification_report": k_meta.get("classification_report"),
                "confusion_matrix": k_meta.get("confusion_matrix"),
            }
        else:
            mlp_res = train_model(TrafficMLP(lookback, obs_series.shape[1]), X[:split], y[:split], epochs=10, use_peak_loss=True, high_norm_thresh=cong_thresh / scale)
            gru_res = train_model(TrafficGRU(obs_series.shape[1]), X[:split], y[:split], epochs=10, use_peak_loss=True, high_norm_thresh=cong_thresh / scale)
            with torch.no_grad():
                all_preds = gru_res["model"](torch.from_numpy(X)).numpy() * scale
                gru_tr = gru_res["model"](torch.from_numpy(X[:split])).numpy() * scale
                mlp_tr = mlp_res["model"](torch.from_numpy(X[:split])).numpy() * scale
                gru_te = gru_res["model"](torch.from_numpy(X[split:])).numpy() * scale
                mlp_te = mlp_res["model"](torch.from_numpy(X[split:])).numpy() * scale
            y_tr_gbps = y[:split] * scale
            gru_eval = evaluate_predictions(y_te_gbps, gru_te, congestion_threshold=cong_thresh, pred_threshold=calibrate_congestion_threshold(y_tr_gbps, gru_tr, cong_thresh), med_threshold=0.55 * link_cap_gbps)
            mlp_eval = evaluate_predictions(y_te_gbps, mlp_te, congestion_threshold=cong_thresh, pred_threshold=calibrate_congestion_threshold(y_tr_gbps, mlp_tr, cong_thresh), med_threshold=0.55 * link_cap_gbps)
            model_info = {
                "name": f"PyTorch TrafficGRU ({eff_preset})",
                "status": f"Trained on {eff_preset} ({gru_res['train_ms']:.0f} ms)",
                "params": sum(p.numel() for p in gru_res["model"].parameters()),
                "infer_ms": 0.0,
                "horizons": [1],
                "classification_report": None,
                "confusion_matrix": None,
            }

        pred_timeline = obs_series.copy()
        pred_timeline[lookback : lookback + len(all_preds)] = np.clip(all_preds, 0.0, None)
        forecast_eval = {
            "gru": {
                "mae": round(gru_eval["mae"], 2),
                "rmse": round(gru_eval["rmse"], 2),
                "mape": round(gru_eval["mape"], 1),
                "precision": round(gru_eval["precision"] or 0.0, 3),
                "recall": round(gru_eval["recall"] or 0.0, 3),
                "f1": round(gru_eval["f1"] or 0.0, 3),
                "macro_f1": round(gru_eval["macro_f1_3class"] or 0.0, 3),
                "weighted_f1": round(gru_eval["macro_f1_3class"] or 0.0, 3),
                "accuracy": None,
            },
            "mlp": {
                "mae": round(mlp_eval["mae"], 2),
                "rmse": round(mlp_eval["rmse"], 2),
                "mape": round(mlp_eval["mape"], 1),
                "f1": round(mlp_eval["f1"] or 0.0, 3),
            }
            if mlp_eval
            else None,
        }
        ali_rep = None
        ali_bundle = None
        rx_series = np.sum(T, axis=2).sum(axis=1)
        tx_series = np.sum(T, axis=1).sum(axis=1)
        pred_rx_series = np.sum(pred_timeline, axis=1) * 0.35
        pred_tx_series = np.sum(pred_timeline, axis=1) * 0.35
        rx_unit = "Gbps"

    n_edges = len(edges)
    return {
        "dataset_source": dataset_source,
        "is_alibaba": is_alibaba,
        "topology_preset": eff_preset,
        "scenario": scenario,
        "link_cap_gbps": float(link_cap_gbps),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "svd_rank": int(svd_rank),
        "sim_mode": sim_mode if sim_mode in ("od_matrix", "flow_level") else "od_matrix",
        "flow_sim": FlowSimulator(G, hosts, alpha=alpha, beta=beta, gamma=gamma) if sim_mode == "flow_level" else None,
        "ai_active": True,
        "status": "ready",
        "current_step": 0,
        "max_steps": len(T),
        "G": G,
        "hosts": hosts,
        "edges": edges,
        "p_cache": p_cache,
        "topo_nodes": topo_nodes,
        "topo_cables": topo_cables,
        "T": T,
        "obs_series": obs_series,
        "pred_timeline": pred_timeline,
        "rx_series": rx_series,
        "tx_series": tx_series,
        "pred_rx_series": pred_rx_series,
        "pred_tx_series": pred_tx_series,
        "rx_unit": rx_unit,
        "model_info": model_info,
        "forecast_eval": forecast_eval,
        "ali_report": ali_rep,
        "ali_bundle": ali_bundle,
        "failed_links": set(degraded_keys),
        "silent_degraded_links": {},
        "suspected_degraded_links": set(),
        "true_cap_scale": np.ones(n_edges, dtype=np.float64),
        "link_telemetry": LinkTelemetry(
            n_edges,
            edge_labels=[f"{u}->{v}" for u, v, _ in edges],
            config=TelemetryConfig(),
        ),
        "traffic_modifiers": {
            "intensity": 1.0,
            "spike_remaining": 0,
            "incast_tor": None,
            "hotspot_host": None,
            "custom_flow": None,
        },
        "q_base": np.zeros(n_edges, dtype=np.float64),
        "q_prop": np.zeros(n_edges, dtype=np.float64),
        "prev_spn_shares": None,
        "history": {
            "steps": [],
            "actual_rx": [],
            "pred_rx": [],
            "actual_tx": [],
            "pred_tx": [],
            "peak_util_base": [],
            "peak_util_prop": [],
            "link_utils_prop": [],
            "congestion_count_prop": [],
            "congestion_severity_prop": [],
            "throughput_base": [],
            "throughput_prop": [],
            "drop_rate_base": [],
            "drop_rate_prop": [],
            "p95_delay_base": [],
            "p95_delay_prop": [],
            "fct_base": [],
            "fct_prop": [],
            "fiedler_prop": [],
            "path_shares": [],
        },
        "latest_frame": None,
        "latest_decision": None,
        "decision_history": [],
        "event_log": events,
    }


def _apply_disturbances_to_od(od_mat: np.ndarray, hosts: list[str], mods: dict, G=None) -> np.ndarray:
    """Apply user-injected intensity, spike, incast, or hotspot onto OD matrix."""
    T_step = od_mat.copy() * float(mods.get("intensity", 1.0))
    if mods.get("spike_remaining", 0) > 0:
        T_step *= 1.55
    if mods.get("incast_tor"):
        target_tor = str(mods["incast_tor"])
        if G is not None:
            dst_idxs = [idx for idx, h in enumerate(hosts) if G.nodes[h].get("leaf") == target_tor]
        else:
            tor_idx = int(target_tor.split("-")[1])
            h_per_tor = max(1, len(hosts) // 4)
            dst_idxs = list(range(tor_idx * h_per_tor, min(len(hosts), (tor_idx + 1) * h_per_tor)))
        inc_mag = 9.5 * (7.0 / max(len(hosts) - 1, 1))
        for j in dst_idxs:
            T_step[:, j] += inc_mag
            T_step[j, j] = 0.0
    if mods.get("hotspot_host") in hosts:
        hi = hosts.index(mods["hotspot_host"])
        T_step[hi, :] += 8.0 * (7.0 / max(len(hosts) - 1, 1))
        T_step[hi, hi] = 0.0
    cf = mods.get("custom_flow")
    if cf and cf.get("src") in hosts and cf.get("dst") in hosts and cf["src"] != cf["dst"]:
        si, di = hosts.index(cf["src"]), hosts.index(cf["dst"])
        T_step[si, di] += float(cf.get("gbps", 45.0))
    return T_step


def step_experiment(state: dict, num_steps: int = 1) -> None:
    """Advance the simulation by num_steps using real NetworkX routing & stateful queues."""
    G = state["G"]
    hosts = state["hosts"]
    edges = state["edges"]
    p_cache = state["p_cache"]
    state.setdefault("suspected_degraded_links", set())
    _apply_failed_links_to_graph(G, state["failed_links"])

    for _ in range(num_steps):
        t = state["current_step"]
        if t >= state["max_steps"]:
            state["status"] = "completed"
            state["event_log"].append(
                {
                    "sim_t": t,
                    "wall_time": _ts_now(),
                    "type": "EXPERIMENT_COMPLETED",
                    "severity": "success",
                    "message": f"Experiment completed ({state['max_steps']} timesteps).",
                }
            )
            break

        mods = state["traffic_modifiers"]
        od_t = _apply_disturbances_to_od(state["T"][t], hosts, mods, G=G)
        if mods.get("spike_remaining", 0) > 0:
            mods["spike_remaining"] -= 1

        lag_idx = max(0, t - 2)
        base_obs = state["obs_series"][lag_idx] * float(mods.get("intensity", 1.0))
        raw_pred = state["pred_timeline"][t] * float(mods.get("intensity", 1.0))
        if state.get("last_prop_loads") is not None:
            prev_l = state["last_prop_loads"]
            lagged_l = 0.45 * prev_l + 0.55 * base_obs
            pred_l = 0.45 * prev_l + 0.55 * raw_pred
        else:
            lagged_l = base_obs
            pred_l = raw_pred
        for idx_e, (_, _, d_e) in enumerate(edges):
            if not d_e.get("active", True):
                lagged_l[idx_e] = 0.0
                pred_l[idx_e] = 0.0

        if state.get("sim_mode") == "flow_level" and state.get("flow_sim") is not None:
            fsim: FlowSimulator = state["flow_sim"]
            fsim.true_cap_scale = state["true_cap_scale"]
            fsim.strategy = "Predictive + Spectral (Proposed)" if state.get("ai_active", True) else "ECMP (5-Tuple Hash)"
            arr = od_matrix_to_flow_arrivals(od_t, hosts, t, seed=42, flows_per_pair=1, default_duration=2)
            f_rec = fsim.step(arr, predicted_loads=pred_l)
            h = state["history"]
            h["steps"].append(t)
            h["actual_rx"].append(float(state["rx_series"][t]) * float(mods.get("intensity", 1.0)))
            h["pred_rx"].append(float(state["pred_rx_series"][t]) * float(mods.get("intensity", 1.0)))
            h["actual_tx"].append(float(state["tx_series"][t]) * float(mods.get("intensity", 1.0)))
            h["pred_tx"].append(float(state["pred_tx_series"][t]) * float(mods.get("intensity", 1.0)))
            h["throughput_prop"].append(round(f_rec["delivered_gbps"], 2))
            h["throughput_base"].append(round(f_rec["offered_gbps"], 2))
            h["drop_rate_prop"].append(round(f_rec["drop_rate_pct"], 3))
            h["drop_rate_base"].append(round(f_rec["drop_rate_pct"], 3))
            h["p95_delay_prop"].append(round(f_rec["p95_latency_ms"], 3))
            h["p95_delay_base"].append(round(f_rec["p95_latency_ms"], 3))
            state["latest_frame"] = {
                "step": t,
                "flow_record": f_rec,
                "severity": "Critical" if f_rec["drop_rate_pct"] > 1.0 else "Normal",
            }
            state["current_step"] = t + 1
            continue

        tel_obj: LinkTelemetry = state["link_telemetry"]
        tel_penalties = tel_obj.routing_penalties() if state.get("ai_active", True) else None

        res_base = route_od_with_strategy(
            G,
            hosts,
            od_t,
            strategy="ECMP (5-Tuple Hash)",
            lagged_loads=lagged_l,
            predicted_loads=pred_l,
            alpha=state["alpha"],
            beta=state["beta"],
            gamma=state["gamma"],
            path_cache=p_cache,
            compute_spectrum=False,
            prev_queues=state["q_base"],
            physical_cap_scale=state["true_cap_scale"],
        )
        state["q_base"] = res_base["next_queues"]

        prop_strat = "Predictive + Spectral (Proposed)" if state.get("ai_active", True) else "ECMP (5-Tuple Hash)"
        res_prop = route_od_with_strategy(
            G,
            hosts,
            od_t,
            strategy=prop_strat,
            lagged_loads=lagged_l,
            predicted_loads=pred_l,
            alpha=state["alpha"],
            beta=state["beta"],
            gamma=state["gamma"],
            path_cache=p_cache,
            compute_spectrum=True,
            prev_queues=state["q_prop"],
            telemetry_penalties=tel_penalties,
            physical_cap_scale=state["true_cap_scale"],
        )
        if state.get("ai_active", True) and (
            len(state["failed_links"]) > 0
            or mods.get("spike_remaining", 0) > 0
            or mods.get("incast_tor")
            or len(state["suspected_degraded_links"]) > 0
        ):
            loads_1 = res_prop["loads"].copy()
            for idx_e, (_, _, d_e) in enumerate(edges):
                if not d_e.get("active", True):
                    loads_1[idx_e] = 0.0
            res_prop = route_od_with_strategy(
                G,
                hosts,
                od_t,
                strategy=prop_strat,
                lagged_loads=0.55 * loads_1 + 0.45 * lagged_l,
                predicted_loads=0.55 * loads_1 + 0.45 * pred_l,
                alpha=state["alpha"],
                beta=state["beta"],
                gamma=state["gamma"],
                path_cache=p_cache,
                compute_spectrum=True,
                prev_queues=state["q_prop"],
                telemetry_penalties=tel_penalties,
                physical_cap_scale=state["true_cap_scale"],
            )
        state["q_prop"] = res_prop["next_queues"]
        state["last_prop_loads"] = res_prop["loads"].copy()

        active_arr = np.array([bool(d.get("active", True)) for _, _, d in edges], dtype=bool)
        base_d_arr = np.array([float(d.get("base_delay", 0.08)) for _, _, d in edges], dtype=np.float64)
        prev_tel_states = list(tel_obj.states)
        new_tel_states = tel_obj.update(
            active_mask=active_arr,
            measured_util_ratio=res_prop["util_pct"] / 100.0,
            measured_throughput_gbps=res_prop["link_delivered_gbps"],
            link_latency_ms=res_prop["link_delays_ms"],
            base_delays_ms=base_d_arr,
            queueing_delay_ms=res_prop["link_queue_delays_ms"],
            packet_loss_rate=res_prop["link_loss_rates"],
        )

        suspected_keys = set()
        for idx_e, st_new in enumerate(new_tel_states):
            u_e, v_e, d_e = edges[idx_e]
            if st_new == "suspected_silent_degradation":
                if d_e["tier"] == "host-leaf":
                    k_e = f"{u_e if u_e.startswith('H-') else v_e}|{v_e if u_e.startswith('H-') else u_e}"
                else:
                    k_e = f"{u_e if u_e.startswith('TOR-') else v_e}|{v_e if u_e.startswith('TOR-') else u_e}"
                suspected_keys.add(k_e)
                if prev_tel_states[idx_e] != "suspected_silent_degradation":
                    state["event_log"].append(
                        {
                            "sim_t": t,
                            "wall_time": _ts_now(),
                            "type": "SILENT_DEGRADATION_DETECTED",
                            "severity": "warning",
                            "message": f"Observable telemetry flagged suspected silent degradation on {u_e}→{v_e} (EWMA excess delay {tel_obj.ewma_excess_delay_ms[idx_e]:.2f} ms, nominal util {tel_obj.measured_util[idx_e]*100:.1f}%).",
                        }
                    )
        state["suspected_degraded_links"] = suspected_keys

        pred_rows = []
        for idx_e, (u_e, v_e, d_e) in enumerate(edges):
            if d_e["tier"] != "leaf-spine":
                continue
            cap_e = max(float(d_e["capacity"]), 1.0)
            y_hat = float(pred_l[idx_e])
            u_hat_pct = y_hat / cap_e * 100.0
            if not d_e.get("active", True):
                risk_t, act_t = "FAILED", "Bypassed (C=∞)"
            elif new_tel_states[idx_e] == "suspected_silent_degradation":
                risk_t = "GRAY FAILURE"
                act_t = "EWMA Penalty Applied — Rerouting" if state.get("ai_active", True) else "AI Standby"
            elif u_hat_pct >= 85.0:
                risk_t = "HIGH"
                act_t = "Shift traffic away via WCMP" if state.get("ai_active", True) else "AI Standby (Not Applied)"
            elif u_hat_pct >= 55.0:
                risk_t = "MEDIUM"
                act_t = "Balanced via C(e)" if state.get("ai_active", True) else "AI Standby (Not Applied)"
            else:
                risk_t = "LOW"
                act_t = "Preferred backup capacity" if state.get("ai_active", True) else "AI Standby"
            pred_rows.append(
                {
                    "Link": f"{u_e} → {v_e}",
                    "Measured (Gbps)": round(float(lagged_l[idx_e]), 1),
                    "AI Forecast ŷ (Gbps)": round(y_hat, 1),
                    "Pred Util (%)": round(u_hat_pct, 1),
                    "Risk": risk_t,
                    "SDN Controller Action": act_t,
                }
            )
        pred_rows.sort(key=lambda r: r["AI Forecast ŷ (Gbps)"], reverse=True)

        caps = np.array([float(d["capacity"]) for _, _, d in edges])
        cong_states = classify_congestion_states(res_prop["loads"], caps)
        n_cong = sum(1 for s in cong_states if s in ("Medium", "High"))
        n_high = sum(1 for s in cong_states if s == "High")
        sev_label = "Critical" if n_high > 0 or res_prop["drop_rate_pct"] > 1.0 else ("Congested" if n_cong >= 3 or len(suspected_keys) > 0 else ("Warning" if n_cong > 0 else "Normal"))

        spn_meta = _compute_spine_costs_and_shares(
            G, edges, res_prop, pred_l, state["alpha"], state["beta"], state["gamma"]
        )

        active_idxs = [idx_e for idx_e, (_, _, d_e) in enumerate(edges) if d_e.get("active", True)]
        active_peak_base = float(np.max(res_base["util_pct"][active_idxs])) if active_idxs else float(res_base["peak_util_pct"])
        active_peak_prop = float(np.max(res_prop["util_pct"][active_idxs])) if active_idxs else float(res_prop["peak_util_pct"])

        h = state["history"]
        h["steps"].append(t)
        h["actual_rx"].append(float(state["rx_series"][t]) * float(mods.get("intensity", 1.0)))
        h["pred_rx"].append(float(state["pred_rx_series"][t]) * float(mods.get("intensity", 1.0)))
        h["actual_tx"].append(float(state["tx_series"][t]) * float(mods.get("intensity", 1.0)))
        h["pred_tx"].append(float(state["pred_tx_series"][t]) * float(mods.get("intensity", 1.0)))
        h["peak_util_base"].append(round(active_peak_base, 2))
        h["peak_util_prop"].append(round(active_peak_prop, 2))
        h["link_utils_prop"].append(np.round(res_prop["util_pct"], 2).tolist())
        h["congestion_count_prop"].append(int(n_cong))
        h["congestion_severity_prop"].append(sev_label)
        h["throughput_base"].append(round(float(res_base["throughput_gbps"]), 2))
        h["throughput_prop"].append(round(float(res_prop["throughput_gbps"]), 2))
        h["drop_rate_base"].append(round(float(res_base["drop_rate_pct"]), 3))
        h["drop_rate_prop"].append(round(float(res_prop["drop_rate_pct"]), 3))
        h["p95_delay_base"].append(round(float(res_base["p95_delay_ms"]), 3))
        h["p95_delay_prop"].append(round(float(res_prop["p95_delay_ms"]), 3))
        h["fct_base"].append(round(float(res_base["fct_ms"]), 3))
        h["fct_prop"].append(round(float(res_prop["fct_ms"]), 3))
        h["fiedler_prop"].append(round(float(res_prop["fiedler_lambda2"]), 4))
        h["path_shares"].append(spn_meta["shares"])

        cable_util, cable_gbps = {}, {}
        cable_util_base, cable_gbps_base = {}, {}
        edge_to_idx = {(u, v): idx for idx, (u, v, _) in enumerate(edges)}
        for idx, (u, v, d) in enumerate(edges):
            if d["tier"] == "host-leaf":
                key = f"{u if u.startswith('H-') else v}|{v if u.startswith('H-') else u}"
            else:
                key = f"{u if u.startswith('TOR-') else v}|{v if u.startswith('TOR-') else u}"
            cable_util[key] = max(cable_util.get(key, 0.0), round(float(res_prop["util_pct"][idx]) / 100.0, 3))
            cable_gbps[key] = max(cable_gbps.get(key, 0.0), round(float(res_prop["loads"][idx]), 2))
            cable_util_base[key] = max(cable_util_base.get(key, 0.0), round(float(res_base["util_pct"][idx]) / 100.0, 3))
            cable_gbps_base[key] = max(cable_gbps_base.get(key, 0.0), round(float(res_base["loads"][idx]), 2))

        flow_trace = None
        cf = mods.get("custom_flow")
        if cf and cf.get("src") in hosts and cf.get("dst") in hosts and cf["src"] != cf["dst"]:
            si, di = hosts.index(cf["src"]), hosts.index(cf["dst"])
            G_active, _ = build_active_graph_view(G)
            cands = active_shortest_paths(G_active, cf["src"], cf["dst"])
            if cands:
                import zlib
                pick = zlib.crc32(f"flow:{si}->{di}:tcp".encode("utf-8")) % len(cands)
                ecmp_p = cands[pick]
                best_p = min(
                    cands,
                    key=lambda p: sum(float(res_prop["edge_costs"][edge_to_idx[(p[k], p[k + 1])]]) for k in range(len(p) - 1)),
                )
            else:
                ecmp_p, best_p = [], []
            flow_trace = {
                "src": cf["src"],
                "dst": cf["dst"],
                "gbps": float(cf["gbps"]),
                "ecmp_path": ecmp_p,
                "prop_path": best_p,
            }

        if res_prop.get("unreachable_pairs"):
            state["event_log"].append(
                {
                    "sim_t": t,
                    "wall_time": _ts_now(),
                    "type": "DESTINATION_UNREACHABLE",
                    "severity": "error",
                    "message": f"{len(res_prop['unreachable_pairs'])} OD pair(s) unreachable ({res_prop['unreachable_demand_gbps']:.1f} Gbps) due to failed access/fabric links.",
                }
            )

        state["latest_frame"] = {
            "step": t,
            "res_base": res_base,
            "res_prop": res_prop,
            "cong_states": cong_states,
            "severity": sev_label,
            "spn_meta": spn_meta,
            "cable_util": cable_util,
            "cable_gbps": cable_gbps,
            "cable_util_base": cable_util_base,
            "cable_gbps_base": cable_gbps_base,
            "flow_trace": flow_trace,
            "pred_loads": pred_l,
            "prediction_rows": pred_rows[:10],
            "suspected_degraded_links": sorted(list(suspected_keys)),
        }

        prev_sh = state["prev_spn_shares"]
        cur_sh = spn_meta["shares"]
        shift = max((abs(cur_sh[s] - prev_sh.get(s, cur_sh[s])) for s in cur_sh), default=0.0) if prev_sh else 99.0
        if shift >= 4.0 or sev_label in ("Congested", "Critical") or len(suspected_keys) > 0 or (len(state["failed_links"]) > 0 and state["latest_decision"] is None):
            best_spn = min(spn_meta["terms"], key=lambda s: spn_meta["terms"][s]["cost"])
            alt_spn = max(spn_meta["terms"], key=lambda s: spn_meta["terms"][s]["cost"])
            drop_delta = res_base["drop_rate_pct"] - res_prop["drop_rate_pct"]
            util_delta = res_base["peak_util_pct"] - res_prop["peak_util_pct"]
            decision = {
                "step": t,
                "original_route": f"Static ECMP / {alt_spn} (Cost C={spn_meta['terms'][alt_spn]['cost']:.3f})",
                "alternative_route": f"WCMP Adaptive → {best_spn} ({cur_sh[best_spn]:.1f}% share, Cost C={spn_meta['terms'][best_spn]['cost']:.3f})",
                "reason": (
                    f"Fiedler λ₂={res_prop['fiedler_lambda2']:.4f}; predicted peak load {float(np.max(pred_l)):.1f} Gbps; "
                    f"{len(state['failed_links'])} failed link(s); {len(suspected_keys)} gray failure(s); severity={sev_label}."
                ),
                "outcome": (
                    f"Peak Util {res_prop['peak_util_pct']:.1f}% vs {res_base['peak_util_pct']:.1f}% (Δ {util_delta:+.1f}%); "
                    f"Drops {res_prop['drop_rate_pct']:.2f}% vs {res_base['drop_rate_pct']:.2f}% (Δ {drop_delta:+.2f}%); "
                    f"p95 Delay {res_prop['p95_delay_ms']:.2f} ms vs {res_base['p95_delay_ms']:.2f} ms."
                ),
            }
            state["latest_decision"] = decision
            state["decision_history"].append(decision)

        state["prev_spn_shares"] = cur_sh

        if sev_label in ("Congested", "Critical"):
            state["event_log"].append(
                {
                    "sim_t": t,
                    "wall_time": _ts_now(),
                    "type": "CONGESTION_DETECTED",
                    "severity": "warning" if sev_label == "Congested" else "error",
                    "message": f"{sev_label}: {n_high} High / {n_cong} Medium+ links; Peak Util {res_prop['peak_util_pct']:.1f}%.",
                }
            )

        state["current_step"] = t + 1


def inject_link_failure(state: dict, cable_key: str) -> None:
    """Fail a physical link in the NetworkX graph and immediately re-evaluate routing."""
    if cable_key in state["failed_links"]:
        return
    state["failed_links"].add(cable_key)
    _apply_failed_links_to_graph(state["G"], state["failed_links"])
    a, b = _cable_key_to_pair(cable_key)
    affected = sum(
        1 for cands in state["p_cache"].values()
        for p in cands
        if any((p[k] == a and p[k + 1] == b) or (p[k] == b and p[k + 1] == a) for k in range(len(p) - 1))
    )
    state["event_log"].append(
        {
            "sim_t": state["current_step"],
            "wall_time": _ts_now(),
            "type": "LINK_FAILURE_INJECTED",
            "severity": "error",
            "message": f"Physical link {a} ↔ {b} failed; {affected} candidate OD paths affected. Triggering adaptive re-routing.",
        }
    )
    step_experiment(state, num_steps=1)


def restore_link(state: dict, cable_key: str) -> None:
    """Restore a failed link in the NetworkX graph and recalculate network state."""
    if cable_key not in state["failed_links"]:
        return
    state["failed_links"].discard(cable_key)
    _apply_failed_links_to_graph(state["G"], state["failed_links"])
    a, b = _cable_key_to_pair(cable_key)
    state["event_log"].append(
        {
            "sim_t": state["current_step"],
            "wall_time": _ts_now(),
            "type": "LINK_RESTORED",
            "severity": "success",
            "message": f"Physical link {a} ↔ {b} restored; recalculating Graph Laplacian λ₂ and WCMP weights.",
        }
    )
    step_experiment(state, num_steps=1)


def inject_explicit_capacity_reduction(state: dict, cable_key: str, scale: float = 0.40) -> None:
    """Reduce controller-visible configured capacity on a link (remains operational)."""
    a, b = _cable_key_to_pair(cable_key)
    scale = max(0.05, min(1.0, float(scale)))
    for u, v in ((a, b), (b, a)):
        if state["G"].has_edge(u, v):
            state["G"][u][v]["capacity"] = round(float(state["link_cap_gbps"]) * scale, 2)
    state["edges"] = list(state["G"].edges(data=True))
    state["event_log"].append(
        {
            "sim_t": state["current_step"],
            "wall_time": _ts_now(),
            "type": "EXPLICIT_CAPACITY_REDUCTION",
            "severity": "warning",
            "message": f"Configured capacity on {a} ↔ {b} explicitly reduced to {scale*100:.0f}% ({state['link_cap_gbps']*scale:.1f} Gbps).",
        }
    )


def inject_silent_degradation(state: dict, cable_key: str, true_cap_scale: float = 0.25) -> None:
    """Inject hidden physical capacity degradation while keeping nominal capacity unchanged."""
    a, b = _cable_key_to_pair(cable_key)
    true_cap_scale = max(0.05, min(1.0, float(true_cap_scale)))
    for idx, (u, v, _) in enumerate(state["edges"]):
        if (u == a and v == b) or (u == b and v == a):
            state["true_cap_scale"][idx] = true_cap_scale
    state["silent_degraded_links"][cable_key] = true_cap_scale


def restore_silent_degradation(state: dict, cable_key: str) -> None:
    """Restore hidden physical capacity scaling on a link back to 1.0."""
    a, b = _cable_key_to_pair(cable_key)
    for idx, (u, v, _) in enumerate(state["edges"]):
        if (u == a and v == b) or (u == b and v == a):
            state["true_cap_scale"][idx] = 1.0
    state["silent_degraded_links"].pop(cable_key, None)
    state.get("suspected_degraded_links", set()).discard(cable_key)


def compute_contextual_math(state: dict) -> dict:
    """Compute real A, D, L = D - A, eigenvalues, Fiedler λ2, and SVD from current state."""
    G_snap = state["G"].copy()
    _apply_failed_links_to_graph(G_snap, state["failed_links"])
    lf = state.get("latest_frame")
    loads = lf["res_prop"]["loads"] if lf else state["obs_series"][0]

    for idx, (_, _, d) in enumerate(G_snap.edges(data=True)):
        if not d.get("active", True):
            d["residual_weight"] = 0.001
        else:
            cap = max(float(d["capacity"]), 1e-6)
            d["residual_weight"] = max((cap - float(loads[idx])) / cap, 0.04)

    lap = compute_laplacian_spectrum(G_snap, weight_attr="residual_weight")
    t_end = max(3, min(state["max_steps"], max(state["current_step"], 12)))
    T_flat = state["T"][:t_end].reshape(t_end, -1)
    svd_res = analyze_traffic_svd(T_flat, rank=state["svd_rank"])
    decomp = decompose_traffic_lowrank_sparse(T_flat, rank=state["svd_rank"])
    return {
        "laplacian": lap,
        "svd": svd_res,
        "decomp": decomp,
        "T_flat": T_flat,
    }


def export_openflow_rules(state: dict, strategy_name: str = "Predictive + Spectral (Proposed)") -> dict:
    lf = state.get("latest_frame")
    if lf and strategy_name == "Predictive + Spectral (Proposed)":
        costs = lf["res_prop"]["edge_costs"]
    else:
        t_idx = max(0, state["current_step"] - 1)
        res = route_od_with_strategy(
            state["G"],
            state["hosts"],
            state["T"][t_idx],
            strategy=strategy_name,
            lagged_loads=state["obs_series"][max(0, t_idx - 2)],
            predicted_loads=state["pred_timeline"][t_idx],
            alpha=state["alpha"],
            beta=state["beta"],
            gamma=state["gamma"],
            path_cache=state["p_cache"],
            compute_spectrum=False,
        )
        costs = res["edge_costs"]
    return generate_openflow_wcmp_rules(state["G"], costs, strategy_name)
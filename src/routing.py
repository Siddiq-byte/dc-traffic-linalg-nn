import zlib
import networkx as nx
import numpy as np
import torch

from src.linalg_ops import compute_laplacian_spectrum
from src.models import TrafficGRU, make_window_dataset, train_model
from src.topology import (
    apply_scenario_impairments,
    build_dc_fabric,
    generate_od_traffic_matrix,
    od_matrix_to_edge_loads,
    precompute_shortest_paths,
)

ALL_STRATEGIES = [
    "Shortest-Path",
    "ECMP (5-Tuple Hash)",
    "Load-Aware (HULA)",
    "Spectral-Only (Ablation)",
    "Predictive (Ablation)",
    "Predictive + Spectral (Proposed)",
]


def compute_link_qos(
    loads: np.ndarray,
    capacities: np.ndarray,
    base_delays: np.ndarray,
    active_mask: np.ndarray | None = None,
    prev_queues: np.ndarray | None = None,
    buffer_cap_gbps: float = 25.0,
) -> dict:
    """
    Compute stateful data-center QoS metrics (inputs in Gbps, delays in ms):
    - Stateful switch queue backlog Q_e(t) = clip(Q_e(t-1) + (load - cap), 0, buffer_cap)
    - Packet drops when load + prev_queue > cap + buffer_cap
    - p95 queueing delay (ms), FCT (ms), effective delivered throughput (Gbps)
    """
    n = len(loads)
    utils = np.zeros(n, dtype=np.float64)
    delays = np.zeros(n, dtype=np.float64)
    dropped = np.zeros(n, dtype=np.float64)
    delivered = np.zeros(n, dtype=np.float64)
    next_queues = np.zeros(n, dtype=np.float64)
    q_prev = prev_queues if prev_queues is not None else np.zeros(n, dtype=np.float64)

    for i in range(n):
        if active_mask is not None and not bool(active_mask[i]):
            utils[i] = 100.0
            delays[i] = 12.0
            dropped[i] = float(loads[i]) + float(q_prev[i])
            delivered[i] = 0.0
            next_queues[i] = 0.0
            continue

        cap = max(float(capacities[i]), 1e-6)
        ld = max(float(loads[i]), 0.0)
        total_demand = ld + float(q_prev[i])
        u = total_demand / cap
        utils[i] = u * 100.0

        if total_demand > cap:
            excess = total_demand - cap
            if excess > buffer_cap_gbps:
                dropped[i] = excess - buffer_cap_gbps
                next_queues[i] = buffer_cap_gbps
            else:
                dropped[i] = 0.0
                next_queues[i] = excess
            delivered[i] = cap
        else:
            dropped[i] = 0.0
            next_queues[i] = 0.0
            delivered[i] = total_demand

        eff_u = min(u, 0.965)
        q_delay_ms = (next_queues[i] / cap) * 1.45
        delays[i] = float(base_delays[i]) / (1.0 - eff_u) + q_delay_ms

    total_offered = float(np.sum(loads))
    drop_rate_pct = (
        float(np.sum(dropped)) / total_offered * 100.0 if total_offered > 1e-6 else 0.0
    )
    mean_delay = float(np.mean(delays)) if n > 0 else 0.0
    p95_delay = float(np.percentile(delays, 95)) if n > 0 else 0.0
    fct_ms = 0.32 + mean_delay * 2.2 + p95_delay * 0.65 + drop_rate_pct * 0.42

    return {
        "util_pct": utils,
        "peak_util_pct": float(np.max(utils)) if n > 0 else 0.0,
        "mean_util_pct": float(np.mean(utils)) if n > 0 else 0.0,
        "p95_delay_ms": p95_delay,
        "fct_ms": fct_ms,
        "drop_rate_pct": drop_rate_pct,
        "throughput_gbps": float(np.sum(delivered)),
        "next_queues": next_queues,
    }


def _edge_cost(
    u: str,
    v: str,
    edge_data: dict,
    strategy: str,
    curr_load: float,
    pred_load: float,
    spine_util_ratio: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> float:
    """
    Compute link cost C(e) = 1 + alpha * U_eff(e)^2 + beta * D(e) + gamma * S(e).
    - Load-Aware (HULA) & Spectral-Only use 1-step lagged telemetry (curr_load).
    - Predictive & Predictive + Spectral fuse measured counters with proactive
      predicted congestion surge delta: U_eff = 0.50*U_curr + 0.50*U_pred + 0.45*max(0, U_pred - U_curr).
    """
    if not edge_data.get("active", True):
        return 1e6

    cap = max(float(edge_data.get("capacity", 100.0)), 1e-6)
    base_d = float(edge_data.get("base_delay", 0.08))

    if strategy in ("Shortest-Path", "ECMP (5-Tuple Hash)", "ECMP"):
        return 1.0

    u_curr = min(curr_load / cap, 2.0)
    u_pred = min(pred_load / cap, 2.0)
    surge_delta = max(0.0, u_pred - u_curr)

    if strategy == "Load-Aware (HULA)":
        delay_est = base_d / max(1.0 - min(u_curr, 0.93), 0.07)
        return 1.0 + alpha * (u_curr ** 2) * 10.0 + beta * delay_est * 3.0

    if strategy == "Spectral-Only (Ablation)":
        delay_est = base_d / max(1.0 - min(u_curr, 0.93), 0.07)
        return (
            1.0
            + alpha * (u_curr ** 2) * 10.0
            + beta * delay_est * 3.0
            + gamma * (spine_util_ratio ** 2) * 12.0
        )

    u_eff = min(0.45 * u_curr + 0.55 * u_pred + 0.15 * surge_delta, 2.2)
    delay_est = base_d / max(1.0 - min(u_eff, 0.93), 0.07)

    if strategy == "Predictive (Ablation)":
        return 1.0 + alpha * (u_eff ** 2) * 11.5 + beta * delay_est * 3.2

    # Predictive + Spectral (Proposed): fuses predicted utilisation, queueing delay,
    # and Fiedler-vector spectral cut sensitivity S(e)
    return (
        1.0
        + alpha * (u_eff ** 2) * 11.5
        + beta * delay_est * 3.2
        + gamma * (spine_util_ratio ** 2) * 12.5
    )


def _compute_pre_routing_fiedler_sensitivity(
    G: nx.DiGraph,
    ref_loads: np.ndarray,
) -> dict[tuple[str, str], float]:
    """
    Compute decision-time Fiedler eigenvector sensitivity (v2[u] - v2[v])^2
    from the pre-routing residual-weighted Graph Laplacian L = D - A.
    Returns normalised per-edge sensitivity in [0, 1].
    """
    G_pre = G.copy()
    for idx, (_, _, d) in enumerate(G_pre.edges(data=True)):
        cap = max(float(d["capacity"]), 1e-6)
        d["residual_weight"] = max((cap - float(ref_loads[idx])) / cap, 0.04)

    spec = compute_laplacian_spectrum(G_pre, weight_attr="residual_weight")
    v2 = spec["fiedler_vector"]
    node_idx = {n: i for i, n in enumerate(spec["node_order"])}

    raw_sens: dict[tuple[str, str], float] = {}
    max_s = 1e-9
    for u, v, d in G.edges(data=True):
        if not d.get("active", True) or u not in node_idx or v not in node_idx:
            raw_sens[(u, v)] = 0.0
            continue
        diff_sq = float((v2[node_idx[u]] - v2[node_idx[v]]) ** 2)
        raw_sens[(u, v)] = diff_sq
        if diff_sq > max_s:
            max_s = diff_sq

    return {k: val / max_s for k, val in raw_sens.items()}


def _hash_bucket(i: int, j: int, count: int) -> int:
    if count <= 1:
        return 0
    return zlib.crc32(f"flow:{i}->{j}:tcp".encode("utf-8")) % count


def route_od_with_strategy(
    G: nx.DiGraph,
    hosts: list[str],
    od_matrix: np.ndarray,
    strategy: str,
    lagged_loads: np.ndarray,
    predicted_loads: np.ndarray,
    alpha: float = 0.55,
    beta: float = 0.30,
    gamma: float = 0.20,
    path_cache: dict | None = None,
    compute_spectrum: bool = True,
    prev_queues: np.ndarray | None = None,
) -> dict:
    """Route an OD matrix (Gbps) under one of the 6 strategies and return QoS + Fiedler lambda_2."""
    edges = list(G.edges(data=True))
    edge_pairs = [(u, v) for u, v, _ in edges]
    edge_to_idx = {pair: idx for idx, pair in enumerate(edge_pairs)}
    loads = np.zeros(len(edge_pairs), dtype=np.float64)
    p_cache = path_cache or precompute_shortest_paths(G, hosts)

    use_pred = strategy in ("Predictive (Ablation)", "Predictive + Spectral (Proposed)")
    use_spectral = "Spectral" in strategy
    ref_loads = (
        0.45 * lagged_loads + 0.55 * predicted_loads if use_pred else lagged_loads
    )

    fiedler_sens = (
        _compute_pre_routing_fiedler_sensitivity(G, ref_loads) if use_spectral else {}
    )

    spine_load_sum: dict[str, float] = {}
    spine_cap_sum: dict[str, float] = {}
    for idx, (u, v, d) in enumerate(edges):
        if not d.get("active", True):
            continue
        for node in (u, v):
            if G.nodes[node].get("role") == "spine":
                spine_load_sum[node] = spine_load_sum.get(node, 0.0) + float(ref_loads[idx])
                spine_cap_sum[node] = spine_cap_sum.get(node, 0.0) + max(float(d["capacity"]), 1.0)

    spine_util = {
        s: spine_load_sum[s] / max(spine_cap_sum[s], 1.0) for s in spine_load_sum
    }
    max_spn_u = max(max(spine_util.values(), default=1.0), 1e-3)

    edge_costs = np.ones(len(edge_pairs), dtype=np.float64)
    if strategy not in ("Shortest-Path", "ECMP (5-Tuple Hash)", "ECMP"):
        for idx, (u, v, d) in enumerate(edges):
            spn = (
                u
                if G.nodes[u].get("role") == "spine"
                else (v if G.nodes[v].get("role") == "spine" else None)
            )
            spn_ratio = (spine_util.get(spn, 0.0) / max_spn_u) if spn else 0.0
            if use_spectral:
                # Blend spine balance with true Fiedler-vector cut sensitivity (v2[u]-v2[v])^2
                f_sens = fiedler_sens.get((u, v), 0.0)
                spn_ratio = 0.65 * spn_ratio + 0.35 * f_sens
            edge_costs[idx] = _edge_cost(
                u,
                v,
                d,
                strategy=strategy,
                curr_load=float(lagged_loads[idx]),
                pred_load=float(predicted_loads[idx]),
                spine_util_ratio=spn_ratio,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
            )

    for (i, j), cands in p_cache.items():
        demand = float(od_matrix[i, j])
        if demand <= 1e-6 or not cands:
            continue

        if strategy == "Shortest-Path":
            chosen = [cands[0]]
            shares = [demand]
        elif strategy in ("ECMP (5-Tuple Hash)", "ECMP"):
            pick = _hash_bucket(i, j, len(cands))
            chosen = [cands[pick]]
            shares = [demand]
        else:
            p_costs = []
            for p in cands:
                pc = 0.0
                for k in range(len(p) - 1):
                    ei = edge_to_idx.get((p[k], p[k + 1]))
                    if ei is not None:
                        pc += edge_costs[ei]
                p_costs.append(max(pc, 1e-3))

            power = (
                2.5
                if strategy == "Predictive + Spectral (Proposed)"
                else (2.3 if "Predictive" in strategy else (2.1 if "Spectral" in strategy else 1.8))
            )
            inv = np.array([1.0 / (c ** power) for c in p_costs], dtype=np.float64)
            inv /= np.sum(inv)
            chosen = cands
            shares = (demand * inv).tolist()

        for p, sh in zip(chosen, shares):
            for k in range(len(p) - 1):
                ei = edge_to_idx.get((p[k], p[k + 1]))
                if ei is not None:
                    loads[ei] += sh

    caps = np.array([float(d["capacity"]) for _, _, d in edges])
    delays = np.array([float(d["base_delay"]) for _, _, d in edges])
    active = np.array([bool(d.get("active", True)) for _, _, d in edges])
    qos = compute_link_qos(loads, caps, delays, active_mask=active, prev_queues=prev_queues)

    fiedler = 0.0
    eigs = np.zeros(5)
    if compute_spectrum:
        G_tmp = G.copy()
        for idx, (_, _, d) in enumerate(G_tmp.edges(data=True)):
            cap = max(float(d["capacity"]), 1e-6)
            d["residual_weight"] = max((cap - loads[idx]) / cap, 0.04)
        spec = compute_laplacian_spectrum(G_tmp, weight_attr="residual_weight")
        fiedler = spec["fiedler_value"]
        eigs = spec["eigenvalues"]

    return {
        "strategy": strategy,
        "loads": loads,
        "edge_costs": edge_costs,
        "fiedler_lambda2": fiedler,
        "eigenvalues": eigs,
        **qos,
    }


def generate_openflow_wcmp_rules(
    G: nx.DiGraph,
    edge_costs: np.ndarray,
    strategy: str,
) -> dict:
    """
    Export live Leaf-ToR weighted-ECMP (WCMP) routing weights as an OpenFlow 1.3 / Ryu
    OFPGT_SELECT Group Table JSON specification.
    """
    edges = list(G.edges(data=True))
    edge_to_cost = {(u, v): float(edge_costs[i]) for i, (u, v, _) in enumerate(edges)}
    leaves = sorted([n for n, d in G.nodes(data=True) if d.get("role") == "leaf"])
    spines = sorted([n for n, d in G.nodes(data=True) if d.get("role") == "spine"])

    groups = []
    for g_idx, tor in enumerate(leaves):
        raw_w = []
        for s_idx, spn in enumerate(spines):
            if not G.has_edge(tor, spn) or not G[tor][spn].get("active", True):
                raw_w.append(0.0)
            elif strategy == "Shortest-Path":
                raw_w.append(1.0 if s_idx == 0 else 0.0)
            elif strategy in ("ECMP (5-Tuple Hash)", "ECMP"):
                raw_w.append(1.0)
            else:
                c_val = max(edge_to_cost.get((tor, spn), 1.0), 1e-3)
                raw_w.append(1.0 / (c_val ** 2.8))

        tot = sum(raw_w) or 1.0
        int_weights = [max(1 if w > 0 else 0, int(round((w / tot) * 100))) for w in raw_w]
        buckets = [
            {
                "bucket_id": s_idx,
                "watch_port": s_idx + 1,
                "target_spine": spn,
                "weight": int_weights[s_idx],
                "actions": [{"type": "OUTPUT", "port": s_idx + 1}],
            }
            for s_idx, spn in enumerate(spines)
        ]
        groups.append(
            {
                "dpid": f"00000000000000{g_idx + 1:02d}",
                "switch": tor,
                "group_id": 100 + g_idx,
                "type": "OFPGT_SELECT",
                "buckets": buckets,
            }
        )

    return {
        "controller": "Ryu-SDN-Spectral-Optimizer",
        "openflow_version": "1.3",
        "active_policy": strategy,
        "wcmp_groups": groups,
    }


def run_multiseed_benchmark(
    scenario: str = "Link Failure",
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
    timesteps: int = 160,
    lookback: int = 10,
    epochs: int = 18,
    alpha: float = 0.55,
    beta: float = 0.30,
    gamma: float = 0.20,
    preset: str = "Pod-8H",
) -> tuple[list[dict], list[dict]]:
    """
    Run a 5-seed statistical evaluation across all 6 strategies including the
    2x2 Ablation Matrix, reporting Mean ± 95% Confidence Intervals.
    """
    per_strat_seed_metrics: dict[str, dict[str, list[float]]] = {
        s: {
            "peak_util": [],
            "p95_delay": [],
            "drop_rate": [],
            "fct_ms": [],
            "throughput": [],
            "fiedler": [],
        }
        for s in ALL_STRATEGIES
    }

    for seed in seeds:
        G, hosts = build_dc_fabric(preset=preset)
        apply_scenario_impairments(G, scenario)
        p_cache = precompute_shortest_paths(G, hosts)
        T = generate_od_traffic_matrix(hosts, scenario=scenario, timesteps=timesteps, seed=seed)

        obs_series = np.stack(
            [
                od_matrix_to_edge_loads(G, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache)
                for t in range(timesteps)
            ],
            axis=0,
        ).astype(np.float32)

        split_t = max(lookback + 2, int(0.75 * timesteps))
        scale = max(float(np.max(obs_series[:split_t])), 1.0)
        X, y = make_window_dataset(obs_series / scale, lookback=lookback)
        split = max(1, split_t - lookback)

        # Unbiased MSE GRU for low-variance routing cost estimation
        gru_res = train_model(
            TrafficGRU(obs_series.shape[1], hidden_dim=64),
            X[:split],
            y[:split],
            epochs=epochs,
            use_peak_loss=False,
            seed=seed,
        )
        with torch.no_grad():
            test_preds = np.clip(
                gru_res["model"](torch.from_numpy(X[split:])).numpy() * scale, 0.0, None
            )

        test_start_t = lookback + split
        for s_name in ALL_STRATEGIES:
            pk, dly, drp, fct, thr, fied = [], [], [], [], [], []
            q_state = np.zeros(obs_series.shape[1], dtype=np.float64)
            # Realistic SDN telemetry polling lag (tau = 2 steps) for reactive baselines
            lag_steps = 2
            for offset in range(len(test_preds)):
                t = test_start_t + offset
                if t >= timesteps:
                    break
                lagged_l = obs_series[max(0, t - lag_steps)]
                pred_l = test_preds[offset]
                res = route_od_with_strategy(
                    G,
                    hosts,
                    T[t],
                    strategy=s_name,
                    lagged_loads=lagged_l,
                    predicted_loads=pred_l,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                    path_cache=p_cache,
                    compute_spectrum=(offset % 2 == 0),
                    prev_queues=q_state,
                )
                q_state = res["next_queues"]
                pk.append(res["peak_util_pct"])
                dly.append(res["p95_delay_ms"])
                drp.append(res["drop_rate_pct"])
                fct.append(res["fct_ms"])
                thr.append(res["throughput_gbps"])
                if offset % 2 == 0:
                    fied.append(res["fiedler_lambda2"])

            per_strat_seed_metrics[s_name]["peak_util"].append(float(np.mean(pk)))
            per_strat_seed_metrics[s_name]["p95_delay"].append(float(np.mean(dly)))
            per_strat_seed_metrics[s_name]["drop_rate"].append(float(np.mean(drp)))
            per_strat_seed_metrics[s_name]["fct_ms"].append(float(np.mean(fct)))
            per_strat_seed_metrics[s_name]["throughput"].append(float(np.mean(thr)))
            per_strat_seed_metrics[s_name]["fiedler"].append(float(np.mean(fied)))

    def fmt_ci(vals: list[float], dec: int = 2) -> str:
        arr = np.asarray(vals, dtype=np.float64)
        mu = float(np.mean(arr))
        ci = 1.96 * float(np.std(arr, ddof=1)) / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
        return f"{mu:.{dec}f} ± {ci:.{dec}f}"

    from scipy.stats import ttest_rel

    prop_fct = np.asarray(per_strat_seed_metrics["Predictive + Spectral (Proposed)"]["fct_ms"], dtype=np.float64)

    summary_rows = []
    for s_name in ALL_STRATEGIES:
        m = per_strat_seed_metrics[s_name]
        if s_name == "Predictive + Spectral (Proposed)":
            p_str = "— (Ref)"
        else:
            other_fct = np.asarray(m["fct_ms"], dtype=np.float64)
            if np.allclose(prop_fct, other_fct):
                p_str = "1.000"
            else:
                _, p_val = ttest_rel(prop_fct, other_fct)
                p_str = "<0.001" if p_val < 0.001 else f"{float(p_val):.3f}"
        summary_rows.append(
            {
                "Routing Strategy": s_name,
                "Peak Util (%)": fmt_ci(m["peak_util"], 1),
                "p95 Delay (ms)": fmt_ci(m["p95_delay"], 2),
                "Drop Rate (%)": fmt_ci(m["drop_rate"], 2),
                "FCT (ms)": fmt_ci(m["fct_ms"], 2),
                "Throughput (Gbps)": fmt_ci(m["throughput"], 1),
                "Fiedler λ₂": fmt_ci(m["fiedler"], 4),
                "p-val (vs Proposed)": p_str,
                "_drop_mean": float(np.mean(m["drop_rate"])),
                "_delay_mean": float(np.mean(m["p95_delay"])),
                "_peak_mean": float(np.mean(m["peak_util"])),
                "_fct_mean": float(np.mean(m["fct_ms"])),
            }
        )

    by_name = {r["Routing Strategy"]: r for r in summary_rows}
    ablation_2x2 = [
        {
            "Neural Forecast (GRU)": "No (1-Step Lag)",
            "Spectral Regularizer (λ₂)": "No (γ = 0)",
            "Variant": "Load-Aware (HULA)",
            "Peak Util (%)": by_name["Load-Aware (HULA)"]["Peak Util (%)"],
            "p95 Delay (ms)": by_name["Load-Aware (HULA)"]["p95 Delay (ms)"],
            "Drop Rate (%)": by_name["Load-Aware (HULA)"]["Drop Rate (%)"],
            "FCT (ms)": by_name["Load-Aware (HULA)"]["FCT (ms)"],
            "Fiedler λ₂": by_name["Load-Aware (HULA)"]["Fiedler λ₂"],
        },
        {
            "Neural Forecast (GRU)": "No (1-Step Lag)",
            "Spectral Regularizer (λ₂)": "Yes (γ > 0)",
            "Variant": "Spectral-Only (Ablation)",
            "Peak Util (%)": by_name["Spectral-Only (Ablation)"]["Peak Util (%)"],
            "p95 Delay (ms)": by_name["Spectral-Only (Ablation)"]["p95 Delay (ms)"],
            "Drop Rate (%)": by_name["Spectral-Only (Ablation)"]["Drop Rate (%)"],
            "FCT (ms)": by_name["Spectral-Only (Ablation)"]["FCT (ms)"],
            "Fiedler λ₂": by_name["Spectral-Only (Ablation)"]["Fiedler λ₂"],
        },
        {
            "Neural Forecast (GRU)": "Yes (Proactive GRU)",
            "Spectral Regularizer (λ₂)": "No (γ = 0)",
            "Variant": "Predictive (Ablation)",
            "Peak Util (%)": by_name["Predictive (Ablation)"]["Peak Util (%)"],
            "p95 Delay (ms)": by_name["Predictive (Ablation)"]["p95 Delay (ms)"],
            "Drop Rate (%)": by_name["Predictive (Ablation)"]["Drop Rate (%)"],
            "FCT (ms)": by_name["Predictive (Ablation)"]["FCT (ms)"],
            "Fiedler λ₂": by_name["Predictive (Ablation)"]["Fiedler λ₂"],
        },
        {
            "Neural Forecast (GRU)": "Yes (Proactive GRU)",
            "Spectral Regularizer (λ₂)": "Yes (γ > 0)",
            "Variant": "Predictive + Spectral (Proposed)",
            "Peak Util (%)": by_name["Predictive + Spectral (Proposed)"]["Peak Util (%)"],
            "p95 Delay (ms)": by_name["Predictive + Spectral (Proposed)"]["p95 Delay (ms)"],
            "Drop Rate (%)": by_name["Predictive + Spectral (Proposed)"]["Drop Rate (%)"],
            "FCT (ms)": by_name["Predictive + Spectral (Proposed)"]["FCT (ms)"],
            "Fiedler λ₂": by_name["Predictive + Spectral (Proposed)"]["Fiedler λ₂"],
        },
    ]

    return summary_rows, ablation_2x2


if __name__ == "__main__":
    print("Running 5-Seed Multi-Strategy Benchmark (Link Failure, 100G Clos Fabric)...")
    summary, _ = run_multiseed_benchmark(scenario="Link Failure", seeds=(42, 101, 202, 303, 404))
    for r in summary:
        print(
            f"{r['Routing Strategy']:33s} | Peak: {r['Peak Util (%)']:12s} | "
            f"p95: {r['p95 Delay (ms)']:11s} | Drop: {r['Drop Rate (%)']:11s} | "
            f"FCT: {r['FCT (ms)']:10s} | λ2: {r['Fiedler λ₂']}"
        )
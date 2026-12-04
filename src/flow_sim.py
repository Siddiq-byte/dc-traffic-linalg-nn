"""
Persistent Flow-Aware Data Centre Network Simulator.

Notice of Attribution:
  Long-lived flow lifecycle, carried-over lifetimes, traffic classes, and
  per-flow Jain's fairness concepts are adapted from AnushreeKasturi/FlowState
  (MIT License, Copyright (c) 2026 Anushree Kasturi).

Design Notes:
  - Discrete-time flow-level simulator (not packet-level).
  - Queueing delay uses a bounded M/M/1 approximation capped at `util_cap = 0.965`
    so latency remains finite and numerically stable when demand >= capacity.
  - Strict Information Separation: routing and priority scheduling ONLY read
    `pred_class`; `true_class` is retained strictly for post-hoc evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import zlib
import networkx as nx
import numpy as np

from src.link_telemetry import LinkTelemetry, TelemetryConfig
from src.routing import (
    active_shortest_paths,
    build_active_graph_view,
    compute_projected_utilisation,
    residual_dijkstra_path,
)

TRAFFIC_CLASSES = ("Voice", "Video", "Web", "Bulk")

DEFAULT_CLASS_PRIORITY: dict[str, int] = {
    "Voice": 1,
    "Video": 2,
    "Web": 3,
    "Bulk": 4,
    "Unknown": 4,
}

# Project-defined configurable experimental SLA targets (not universal standards)
DEFAULT_SLA_TARGETS: dict[str, dict[str, float]] = {
    "Voice": {"max_latency_ms": 2.5, "max_loss": 0.01},
    "Video": {"max_latency_ms": 5.0, "max_loss": 0.02},
    "Web": {"max_latency_ms": 12.0, "max_loss": 0.03},
    "Bulk": {"max_latency_ms": float("inf"), "max_loss": 0.05},
    "Unknown": {"max_latency_ms": 12.0, "max_loss": 0.05},
}


def priority_from_pred_class(pred_class: str, policy: dict[str, int] | None = None) -> int:
    """Derive scheduling priority strictly from predicted class."""
    pol = policy or DEFAULT_CLASS_PRIORITY
    return int(pol.get(pred_class, pol.get("Unknown", 4)))


@dataclass
class FlowItem:
    flow_id: str
    src: str
    dst: str
    demand_gbps: float
    start_time: int
    end_time: int
    remaining_duration: int
    true_class: str
    pred_class: str
    priority: int
    active_path: list[str] = field(default_factory=list)
    active_edge_ids: list[int] = field(default_factory=list)
    delivered_throughput: float = 0.0
    packet_loss: float = 0.0
    latency: float = 0.0
    flow_status: str = "admitted"  # admitted | rerouted | congested | rejected | unreachable | expired

    def __post_init__(self) -> None:
        if not self.flow_id:
            raise ValueError("flow_id must be non-empty")
        if self.src == self.dst:
            raise ValueError(f"src and dst must differ ({self.src})")
        if self.demand_gbps < 0.0 or not np.isfinite(self.demand_gbps):
            raise ValueError(f"Invalid demand_gbps: {self.demand_gbps}")
        if self.end_time < self.start_time:
            raise ValueError("end_time cannot be earlier than start_time")
        if self.true_class not in TRAFFIC_CLASSES:
            raise ValueError(f"Unsupported true_class: {self.true_class}")
        if self.pred_class not in TRAFFIC_CLASSES and self.pred_class != "Unknown":
            self.pred_class = "Unknown"


def jain_fairness_index(values: np.ndarray | list[float], empty_value: float = 0.0) -> float:
    """
    Compute Jain's fairness index J = (sum(x_i)^2) / (N * sum(x_i^2)).
    Zero-throughput entities remain in the population N; if all are zero, returns `empty_value`.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return float(empty_value)
    s = float(np.sum(arr))
    s2 = float(np.sum(arr ** 2))
    if s <= 1e-12 or s2 <= 1e-18:
        return float(empty_value)
    return float(max(0.0, min(1.0, (s * s) / (n * s2))))


def od_matrix_to_flow_arrivals(
    od_matrix: np.ndarray,
    hosts: list[str],
    t: int,
    seed: int = 42,
    flows_per_pair: int = 1,
    default_duration: int = 1,
    class_durations: dict[str, int] | None = None,
    classifier_accuracy: float = 0.90,
    prediction_available: bool = True,
) -> list[FlowItem]:
    """
    Deterministically convert an (N_hosts, N_hosts) OD demand matrix at interval t
    into FlowItem arrivals while strictly conserving total offered demand per (src, dst).
    """
    rng = np.random.default_rng(seed + t * 997)
    n = len(hosts)
    k_flows = max(1, int(flows_per_pair))
    dur_map = class_durations or {"Voice": default_duration, "Video": default_duration, "Web": default_duration, "Bulk": default_duration}
    arrivals: list[FlowItem] = []
    seq = 0

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            total_d = float(od_matrix[i, j])
            if total_d <= 1e-6:
                continue

            if k_flows == 1:
                weights = np.array([1.0], dtype=np.float64)
            else:
                raw_w = rng.dirichlet(np.ones(k_flows))
                weights = raw_w / np.sum(raw_w)

            # Exact conservation: adjust last flow so sum == total_d
            demands = (total_d * weights).tolist()
            demands[-1] = max(0.0, total_d - sum(demands[:-1]))

            for f_idx, d_gbps in enumerate(demands):
                if d_gbps <= 1e-9:
                    continue
                true_cls = TRAFFIC_CLASSES[int(rng.integers(0, len(TRAFFIC_CLASSES)))]
                if not prediction_available:
                    pred_cls = "Unknown"
                elif rng.random() < classifier_accuracy:
                    pred_cls = true_cls
                else:
                    others = [c for c in TRAFFIC_CLASSES if c != true_cls]
                    pred_cls = others[int(rng.integers(0, len(others)))]

                dur = max(1, int(dur_map.get(true_cls, default_duration)))
                fid = f"f_{t}_{i}_{j}_{seq}"
                seq += 1
                arrivals.append(
                    FlowItem(
                        flow_id=fid,
                        src=hosts[i],
                        dst=hosts[j],
                        demand_gbps=float(d_gbps),
                        start_time=t,
                        end_time=t + dur,
                        remaining_duration=dur,
                        true_class=true_cls,
                        pred_class=pred_cls,
                        priority=priority_from_pred_class(pred_cls),
                    )
                )
    return arrivals


class FlowSimulator:
    """
    Persistent multi-interval flow-level network simulator using Phase 1
    active-graph routing and Phase 2 observable LinkTelemetry.
    """

    def __init__(
        self,
        G: nx.DiGraph,
        hosts: list[str],
        overload_policy: str = "drop",  # drop | reject | rate_limit
        strategy: str = "Predictive + Spectral (Proposed)",
        alpha: float = 0.55,
        beta: float = 0.30,
        gamma: float = 0.20,
        sla_targets: dict[str, dict[str, float]] | None = None,
        util_cap: float = 0.965,
    ):
        self.G = G
        self.hosts = hosts
        self.overload_policy = overload_policy
        self.strategy = strategy
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.sla_targets = sla_targets or DEFAULT_SLA_TARGETS
        self.util_cap = float(util_cap)

        self.edges = list(G.edges(data=True))
        self.edge_to_idx = {(u, v): i for i, (u, v, _) in enumerate(self.edges)}
        self.n_edges = len(self.edges)
        self.telemetry = LinkTelemetry(
            self.n_edges,
            edge_labels=[f"{u}->{v}" for u, v, _ in self.edges],
            config=TelemetryConfig(),
        )
        self.true_cap_scale = np.ones(self.n_edges, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.active_flows: list[FlowItem] = []
        self.completed_flows: list[FlowItem] = []
        self.telemetry.reset()
        self.interval_records: list[dict] = []
        self.flow_records: list[dict] = []

    def _edge_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        caps = np.array([float(d["capacity"]) for _, _, d in self.edges], dtype=np.float64)
        delays = np.array([float(d["base_delay"]) for _, _, d in self.edges], dtype=np.float64)
        active = np.array([bool(d.get("active", True)) for _, _, d in self.edges], dtype=bool)
        return caps, delays, active

    def _select_path_for_flow(
        self,
        flow: FlowItem,
        G_active: nx.DiGraph,
        loads: np.ndarray,
        caps: np.ndarray,
        predicted_loads: np.ndarray,
        tel_penalties: np.ndarray,
    ) -> tuple[list[str] | None, str]:
        cands = active_shortest_paths(G_active, flow.src, flow.dst, max_paths=4)
        if not cands:
            return None, "unreachable"

        if self.strategy == "Shortest-Path":
            p = cands[0]
            if self.overload_policy == "reject":
                proj = compute_projected_utilisation(p, flow.demand_gbps, loads, caps, self.edge_to_idx)
                if not proj or max(proj.values()) > 1.0 + 1e-9:
                    res_p = residual_dijkstra_path(G_active, flow.src, flow.dst, flow.demand_gbps, loads, caps, self.edge_to_idx, max_util=1.0)
                    return (res_p, "admitted") if res_p is not None else (None, "rejected")
            return p, "admitted"

        if self.strategy in ("ECMP (5-Tuple Hash)", "ECMP"):
            pick = zlib.crc32(flow.flow_id.encode("utf-8")) % len(cands)
            p = cands[pick]
            if self.overload_policy == "reject":
                proj = compute_projected_utilisation(p, flow.demand_gbps, loads, caps, self.edge_to_idx)
                if not proj or max(proj.values()) > 1.0 + 1e-9:
                    return None, "rejected"
            return p, "admitted"

        # Adaptive strategies: score candidates by observable load, forecast (if predictive), telemetry, and priority
        pf = {1: 1.4, 2: 1.2, 3: 1.0, 4: 0.85}.get(flow.priority, 1.0)
        use_pred = "Predictive" in self.strategy
        feasible_cands = []
        for p in cands:
            proj = compute_projected_utilisation(p, flow.demand_gbps, loads, caps, self.edge_to_idx)
            if proj and max(proj.values()) <= 1.0 + 1e-9:
                feasible_cands.append(p)

        if not feasible_cands:
            res_p = residual_dijkstra_path(G_active, flow.src, flow.dst, flow.demand_gbps, loads, caps, self.edge_to_idx, max_util=1.0)
            if res_p is not None:
                feasible_cands = [res_p]
            elif self.overload_policy == "reject":
                return None, "rejected"
            else:
                feasible_cands = cands

        def _score_path(p: list[str]) -> tuple[float, tuple[str, ...]]:
            cost = 0.0
            for k in range(len(p) - 1):
                ei = self.edge_to_idx[(p[k], p[k + 1])]
                u_cur = (loads[ei] + flow.demand_gbps) / max(caps[ei], 1e-6)
                u_pred = predicted_loads[ei] / max(caps[ei], 1e-6) if use_pred else u_cur
                u_eff = 0.55 * u_cur + 0.45 * u_pred
                cost += (1.0 + self.alpha * (u_eff ** 2) * 10.0 * pf + float(tel_penalties[ei]))
            return (cost, tuple(p))

        best_p = min(feasible_cands, key=_score_path)
        return best_p, "admitted"

    def step(
        self,
        new_arrivals: list[FlowItem],
        predicted_loads: np.ndarray | None = None,
    ) -> dict:
        """Execute the 14-step persistent flow lifecycle for one interval."""
        t = self.t
        caps, base_delays, active_mask = self._edge_arrays()
        pred_l = predicted_loads if predicted_loads is not None else np.zeros(self.n_edges, dtype=np.float64)
        tel_pen = self.telemetry.routing_penalties()
        G_active, _ = build_active_graph_view(self.G)

        # 1-4. Expire completed flows, update lifetimes, preserve active flows
        still_active: list[FlowItem] = []
        for f in self.active_flows:
            if f.end_time <= t:
                f.remaining_duration = 0
                f.flow_status = "expired"
                self.completed_flows.append(f)
            else:
                f.remaining_duration = f.end_time - t
                still_active.append(f)
        self.active_flows = still_active

        # 5. Recalculate carried load from surviving active flows
        loads = np.zeros(self.n_edges, dtype=np.float64)
        for f in self.active_flows:
            for ei in f.active_edge_ids:
                loads[ei] += f.demand_gbps

        # 6-9. Identify flows crossing failed links, release old load BEFORE rerouting
        rerouted_count = 0
        unreachable_count = 0
        rejected_count = 0
        broken = [
            f for f in self.active_flows
            if not f.active_edge_ids or any(not bool(active_mask[ei]) for ei in f.active_edge_ids)
        ]
        for f in broken:
            for ei in f.active_edge_ids:
                loads[ei] = max(0.0, loads[ei] - f.demand_gbps)
            f.active_path = []
            f.active_edge_ids = []

        # Deterministic priority order for rerouting
        broken.sort(key=lambda x: (x.priority, -x.demand_gbps, x.flow_id))
        for f in broken:
            new_p, status = self._select_path_for_flow(f, G_active, loads, caps, pred_l, tel_pen)
            if new_p is None:
                f.flow_status = status
                f.delivered_throughput = 0.0
                f.packet_loss = 1.0
                if status == "unreachable":
                    unreachable_count += 1
                else:
                    rejected_count += 1
            else:
                eids = [self.edge_to_idx[(new_p[k], new_p[k + 1])] for k in range(len(new_p) - 1)]
                f.active_path = new_p
                f.active_edge_ids = eids
                f.flow_status = "rerouted"
                for ei in eids:
                    loads[ei] += f.demand_gbps
                rerouted_count += 1

        # 10-11. Sort new arrivals deterministically by predicted-class priority
        admitted_new: list[FlowItem] = []
        sorted_arrivals = sorted(new_arrivals, key=lambda x: (x.priority, -x.demand_gbps, x.flow_id))
        for f in sorted_arrivals:
            p, status = self._select_path_for_flow(f, G_active, loads, caps, pred_l, tel_pen)
            if p is None:
                f.flow_status = status
                f.delivered_throughput = 0.0
                f.packet_loss = 1.0
                self.completed_flows.append(f)
                if status == "unreachable":
                    unreachable_count += 1
                else:
                    rejected_count += 1
            else:
                eids = [self.edge_to_idx[(p[k], p[k + 1])] for k in range(len(p) - 1)]
                f.active_path = p
                f.active_edge_ids = eids
                f.flow_status = "admitted"
                for ei in eids:
                    loads[ei] += f.demand_gbps
                admitted_new.append(f)

        self.active_flows.extend(admitted_new)

        # 12. Link-level physical queueing, bounded delay, and proportional loss
        phys_caps = np.maximum(caps * self.true_cap_scale, 1e-6)
        u_nom = np.where(active_mask, loads / np.maximum(caps, 1e-6), 0.0)
        u_phys = np.where(active_mask, loads / phys_caps, 1.0)
        u_c = np.minimum(u_phys, self.util_cap)
        link_q_delay = np.where(active_mask, base_delays * (u_c / (1.0 - u_c)), 0.0)
        link_delay = np.where(active_mask, base_delays + link_q_delay, 12.0)
        link_loss = np.where(
            active_mask,
            np.where(u_phys > 1.0, 1.0 - 1.0 / np.maximum(u_phys, 1e-9), 0.0),
            1.0,
        )
        link_delivered = np.where(active_mask, np.minimum(loads, phys_caps), 0.0)

        # 13. Per-flow measurements consistent with link outcomes
        eval_flows = list(self.active_flows) + [
            f for f in sorted_arrivals if f.flow_status in ("rejected", "unreachable")
        ]
        delivered_vals = []
        lat_vals = []
        sla_violations = 0
        congested_flows = 0

        for f in eval_flows:
            if not f.active_edge_ids:
                delivered_vals.append(0.0)
                if f.flow_status in ("rejected", "unreachable"):
                    sla_violations += 1
                continue
            eids = f.active_edge_ids
            f_lat = float(np.sum(link_delay[eids]))
            f_loss = float(1.0 - np.prod(1.0 - link_loss[eids]))
            f_deliv = float(f.demand_gbps * (1.0 - f_loss))
            f.latency = f_lat
            f.packet_loss = f_loss
            f.delivered_throughput = f_deliv
            if np.max(u_phys[eids]) > 0.75:
                congested_flows += 1
                if f.flow_status == "admitted":
                    f.flow_status = "congested"

            # Evaluation uses true_class SLA target
            sla = self.sla_targets.get(f.true_class, self.sla_targets["Unknown"])
            violated = (f_lat > sla["max_latency_ms"]) or (f_loss > sla["max_loss"])
            if violated:
                sla_violations += 1

            delivered_vals.append(f_deliv)
            lat_vals.append(f_lat)
            self.flow_records.append(
                {
                    "t": t,
                    "flow_id": f.flow_id,
                    "true_class": f.true_class,
                    "pred_class": f.pred_class,
                    "demand_gbps": f.demand_gbps,
                    "delivered_gbps": f_deliv,
                    "latency_ms": f_lat,
                    "loss": f_loss,
                    "sla_violation": violated,
                    "status": f.flow_status,
                }
            )

        # 14. Update observable LinkTelemetry
        self.telemetry.update(
            active_mask=active_mask,
            measured_util_ratio=u_nom,
            measured_throughput_gbps=link_delivered,
            link_latency_ms=link_delay,
            base_delays_ms=base_delays,
            queueing_delay_ms=link_q_delay,
            packet_loss_rate=link_loss,
        )

        total_offered = float(sum(f.demand_gbps for f in eval_flows))
        total_delivered = float(sum(delivered_vals))
        agg_loss_pct = ((total_offered - total_delivered) / total_offered * 100.0) if total_offered > 1e-9 else 0.0

        # Separate Leaf-Spine load-balancing Jain's index
        core_idxs = [i for i, (_, _, d) in enumerate(self.edges) if d["tier"] == "leaf-spine" and bool(active_mask[i])]
        core_u = u_nom[core_idxs] if core_idxs else np.array([], dtype=np.float64)
        leaf_spine_jain = jain_fairness_index(core_u, empty_value=1.0)
        flow_jain = jain_fairness_index(delivered_vals, empty_value=0.0)

        rec = {
            "t": t,
            "offered_gbps": total_offered,
            "delivered_gbps": total_delivered,
            "drop_rate_pct": agg_loss_pct,
            "mean_latency_ms": float(np.mean(lat_vals)) if lat_vals else 0.0,
            "p95_latency_ms": float(np.percentile(lat_vals, 95)) if lat_vals else 0.0,
            "flow_jain_fairness": flow_jain,
            "leaf_spine_jain": leaf_spine_jain,
            "sla_compliance_pct": (1.0 - sla_violations / max(len(eval_flows), 1)) * 100.0,
            "active_flows": len(self.active_flows),
            "accepted_flows": len(admitted_new),
            "rejected_flows": rejected_count,
            "unreachable_flows": unreachable_count,
            "rerouted_flows": rerouted_count,
            "congested_flows": congested_flows,
            "loads": loads,
        }
        self.interval_records.append(rec)
        self.t += 1
        return rec

    def summarize(self) -> dict:
        """Return mathematically consistent aggregate + per-class summary."""
        if not self.interval_records:
            return {}
        per_class: dict[str, dict] = {}
        for cls in TRAFFIC_CLASSES:
            rows = [r for r in self.flow_records if r["true_class"] == cls]
            if not rows:
                continue
            per_class[cls] = {
                "count": len(rows),
                "delivered_gbps": round(float(sum(r["delivered_gbps"] for r in rows)), 3),
                "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in rows])), 3),
                "mean_loss": round(float(np.mean([r["loss"] for r in rows])), 4),
                "sla_compliance_pct": round((1.0 - sum(1 for r in rows if r["sla_violation"]) / len(rows)) * 100.0, 2),
            }
        return {
            "intervals": len(self.interval_records),
            "offered_gbps_mean": round(float(np.mean([r["offered_gbps"] for r in self.interval_records])), 2),
            "delivered_gbps_mean": round(float(np.mean([r["delivered_gbps"] for r in self.interval_records])), 2),
            "drop_rate_pct_mean": round(float(np.mean([r["drop_rate_pct"] for r in self.interval_records])), 3),
            "mean_latency_ms": round(float(np.mean([r["mean_latency_ms"] for r in self.interval_records])), 3),
            "p95_latency_ms": round(float(np.mean([r["p95_latency_ms"] for r in self.interval_records])), 3),
            "flow_jain_fairness": round(float(np.mean([r["flow_jain_fairness"] for r in self.interval_records])), 4),
            "leaf_spine_jain": round(float(np.mean([r["leaf_spine_jain"] for r in self.interval_records])), 4),
            "sla_compliance_pct": round(float(np.mean([r["sla_compliance_pct"] for r in self.interval_records])), 2),
            "per_class": per_class,
        }


def compare_od_vs_flow_level(
    scenario: str = "Uniform",
    timesteps: int = 16,
    seed: int = 42,
    fault_step: int | None = 6,
    fault_cable: str = "TOR-0|SPN-0",
    default_duration: int = 2,
) -> dict:
    """
    Controlled side-by-side comparison of OD-matrix vs. Flow-level simulation
    under identical topology, offered OD tensor, seed, capacities, and fault schedule.
    """
    from src.routing import route_od_with_strategy
    from src.topology import build_dc_fabric, generate_od_traffic_matrix, od_matrix_to_edge_loads, precompute_shortest_paths

    G_od, hosts = build_dc_fabric(preset="Pod-8H")
    G_fl, _ = build_dc_fabric(preset="Pod-8H")
    p_cache = precompute_shortest_paths(G_od, hosts)
    T = generate_od_traffic_matrix(hosts, scenario=scenario, timesteps=timesteps, seed=seed)
    obs = np.stack([od_matrix_to_edge_loads(G_od, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache) for t in range(timesteps)], axis=0)

    # 1. OD-Matrix run
    t0 = time.perf_counter()
    q_od = np.zeros(G_od.number_of_edges(), dtype=np.float64)
    od_tp, od_drp, od_lat = [], [], []
    a_n, b_n = fault_cable.split("|", 1)
    for t in range(timesteps):
        if fault_step is not None and t == fault_step:
            G_od[a_n][b_n]["active"] = False
            G_od[b_n][a_n]["active"] = False
        res = route_od_with_strategy(
            G_od, hosts, T[t], "Predictive + Spectral (Proposed)",
            lagged_loads=obs[max(0, t - 1)], predicted_loads=obs[t],
            path_cache=p_cache, compute_spectrum=False, prev_queues=q_od,
        )
        q_od = res["next_queues"]
        od_tp.append(res["throughput_gbps"])
        od_drp.append(res["drop_rate_pct"])
        od_lat.append(res["p95_delay_ms"])
    od_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Flow-Level run
    t1 = time.perf_counter()
    sim = FlowSimulator(G_fl, hosts, overload_policy="drop", strategy="Predictive + Spectral (Proposed)")
    for t in range(timesteps):
        if fault_step is not None and t == fault_step:
            G_fl[a_n][b_n]["active"] = False
            G_fl[b_n][a_n]["active"] = False
        arr = od_matrix_to_flow_arrivals(T[t], hosts, t, seed=seed, flows_per_pair=1, default_duration=default_duration)
        sim.step(arr, predicted_loads=obs[t])
    fl_ms = round((time.perf_counter() - t1) * 1000.0, 2)
    fl_sum = sim.summarize()

    return {
        "od_matrix": {
            "throughput_gbps_mean": round(float(np.mean(od_tp)), 2),
            "drop_rate_pct_mean": round(float(np.mean(od_drp)), 3),
            "p95_latency_ms": round(float(np.mean(od_lat)), 3),
            "runtime_ms": od_ms,
        },
        "flow_level": {
            **fl_sum,
            "runtime_ms": fl_ms,
        },
    }


if __name__ == "__main__":
    cmp_res = compare_od_vs_flow_level(scenario="Uniform", timesteps=16, seed=42, fault_step=6)
    print("OD-Matrix :", cmp_res["od_matrix"])
    print("Flow-Level:", cmp_res["flow_level"])

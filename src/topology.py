from dataclasses import dataclass
import zlib
import networkx as nx
import numpy as np


@dataclass
class FabricConfig:
    name: str = "Pod-8H"
    num_spines: int = 2
    num_leaves: int = 4
    hosts_per_leaf: int = 2
    host_leaf_gbps: float = 100.0
    leaf_spine_gbps: float = 100.0
    core_trunk_gbps: float = 400.0
    base_delay_ms: float = 0.08


FABRIC_PRESETS: dict[str, FabricConfig] = {
    "Pod-8H": FabricConfig(
        name="Pod-8H (Live 60 FPS Fabric)",
        num_spines=2,
        num_leaves=4,
        hosts_per_leaf=2,
        host_leaf_gbps=100.0,
        leaf_spine_gbps=100.0,
        core_trunk_gbps=400.0,
        base_delay_ms=0.08,
    ),
    "Pod-16H": FabricConfig(
        name="Pod-16H (16H · 8L · 4S Hyperscale NOC)",
        num_spines=4,
        num_leaves=8,
        hosts_per_leaf=2,
        host_leaf_gbps=100.0,
        leaf_spine_gbps=100.0,
        core_trunk_gbps=400.0,
        base_delay_ms=0.08,
    ),
    "Cluster-32H": FabricConfig(
        name="Cluster-32H (Mid-Scale Clos)",
        num_spines=4,
        num_leaves=8,
        hosts_per_leaf=4,
        host_leaf_gbps=100.0,
        leaf_spine_gbps=100.0,
        core_trunk_gbps=400.0,
        base_delay_ms=0.08,
    ),
    "Clos-64H": FabricConfig(
        name="Clos-64H (Hyperscale Pod — 4,096 OD Flows)",
        num_spines=8,
        num_leaves=16,
        hosts_per_leaf=4,
        host_leaf_gbps=100.0,
        leaf_spine_gbps=100.0,
        core_trunk_gbps=400.0,
        base_delay_ms=0.08,
    ),
}


def build_dc_fabric(
    cfg: FabricConfig | None = None, preset: str | None = None
) -> tuple[nx.DiGraph, list[str]]:
    """
    Build a directed Leaf-Spine Clos data center graph in Gbps:
    - Spine switches (layer 2)
    - Leaf ToR switches (layer 1)
    - Compute Hosts (layer 0)
    """
    if preset is not None and preset in FABRIC_PRESETS:
        cfg = FABRIC_PRESETS[preset]
    cfg = cfg or FABRIC_PRESETS["Pod-8H"]

    G = nx.DiGraph()
    spines = [f"SPN-{i}" for i in range(cfg.num_spines)]
    leaves = [f"TOR-{j}" for j in range(cfg.num_leaves)]
    hosts: list[str] = []

    spine_spacing = max((cfg.num_leaves - 1) * 2.2, 2.2) / max(cfg.num_spines, 1)
    for idx, s in enumerate(spines):
        x = (idx + 0.5) * spine_spacing
        G.add_node(s, role="spine", layer=2, pos=(x, 4.2))

    host_counter = 0
    for j, l in enumerate(leaves):
        lx = j * 2.2
        G.add_node(l, role="leaf", layer=1, pos=(lx, 2.1))
        for h_idx in range(cfg.hosts_per_leaf):
            h_name = f"H-{host_counter}"
            host_counter += 1
            hosts.append(h_name)
            hx = lx + (h_idx - (cfg.hosts_per_leaf - 1) / 2.0) * 0.75
            G.add_node(h_name, role="host", leaf=l, layer=0, pos=(hx, 0.0))

            for u, v in ((h_name, l), (l, h_name)):
                G.add_edge(
                    u,
                    v,
                    tier="host-leaf",
                    capacity=cfg.host_leaf_gbps,
                    load=12.0,
                    base_delay=cfg.base_delay_ms,
                    active=True,
                )

    for l in leaves:
        for s in spines:
            for u, v in ((l, s), (s, l)):
                G.add_edge(
                    u,
                    v,
                    tier="leaf-spine",
                    capacity=cfg.leaf_spine_gbps,
                    load=24.0,
                    base_delay=cfg.base_delay_ms * 1.25,
                    active=True,
                )

    return G, hosts


def apply_scenario_impairments(G: nx.DiGraph, scenario: str) -> list[str]:
    """
    Apply realistic asymmetric link degradation for fault scenarios (e.g., Link Failure).
    Returns list of degraded visual cable keys ('TOR-x|SPN-y').
    """
    degraded_keys: list[str] = []
    if scenario == "Link Failure":
        leaves = [n for n, d in G.nodes(data=True) if d.get("role") == "leaf"]
        target_leaves = leaves[1 : max(2, len(leaves) // 2 + 1)]
        for tor in target_leaves:
            for u, v in ((tor, "SPN-0"), ("SPN-0", tor)):
                if G.has_edge(u, v):
                    G[u][v]["capacity"] = round(G[u][v]["capacity"] * 0.28, 2)
            degraded_keys.append(f"{tor}|SPN-0")
    return degraded_keys


def precompute_shortest_paths(
    G: nx.DiGraph, hosts: list[str], max_paths: int = 4
) -> dict[tuple[int, int], list[list[str]]]:
    """Precompute active shortest paths between all host pairs once per topology."""
    active_sub = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if d.get("active", True):
            active_sub.add_edge(u, v)

    cache: dict[tuple[int, int], list[list[str]]] = {}
    for i, src in enumerate(hosts):
        for j, dst in enumerate(hosts):
            if i == j:
                continue
            paths: list[list[str]] = []
            try:
                for p in nx.all_shortest_paths(active_sub, src, dst):
                    paths.append(p)
                    if len(paths) >= max_paths:
                        break
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass
            cache[(i, j)] = paths
    return cache


def generate_od_traffic_matrix(
    hosts: list[str],
    scenario: str = "Bursty",
    timesteps: int = 240,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate realistic Origin-Destination traffic tensor T of shape (timesteps, N_hosts, N_hosts)
    in Gbps combining diurnal Mice flows and Pareto heavy-tailed Elephant flows.
    Scales demand cleanly across 8-host, 32-host, and 64-host Clos fabrics.
    """
    rng = np.random.default_rng(seed)
    timesteps = max(1, int(timesteps))
    n = max(2, len(hosts))
    T = np.zeros((timesteps, n, n), dtype=np.float32)

    # Normalize per-pair traffic so per-host egress stays ~30-45 Gbps baseline at any scale
    pair_scale = 7.0 / max(n - 1, 1)
    t_axis = np.arange(timesteps, dtype=np.float32)
    diurnal = 2.8 + 1.4 * np.sin(2.0 * np.pi * t_axis / 72.0)

    for step in range(timesteps):
        mice = rng.uniform(1.8, 4.6, size=(n, n)).astype(np.float32)
        # Occasional heavy-tailed Pareto elephant background ripples
        elephant = np.clip(rng.pareto(a=2.8, size=(n, n)), 0.0, 4.5).astype(np.float32) * 1.1
        mat = (mice + elephant + diurnal[step] * 0.45) * pair_scale
        np.fill_diagonal(mat, 0.0)
        T[step] = mat

    if scenario == "Hotspot":
        dst_hot = [n - 2, n - 1]
        for s in range(26, timesteps, 38):
            e = min(timesteps, s + 20)
            span = e - s
            if span <= 0:
                continue
            ramp = np.sin(np.linspace(0.25, np.pi - 0.25, span)).astype(np.float32)
            for src in range(n):
                for dst in dst_hot:
                    if src != dst:
                        mag = rng.uniform(11.0, 18.5) * pair_scale
                        T[s:e, src, dst] += mag * (0.65 + 0.55 * ramp)

    elif scenario == "Bursty":
        burst_starts = list(range(30, max(31, timesteps - 10), 34))
        for s in burst_starts:
            e = min(timesteps, s + 13)
            span = e - s
            if span <= 0:
                continue
            # Smooth leading ramp (predictable by GRU) into sharp elephant burst
            envelope = np.sin(np.linspace(0.2, np.pi - 0.2, span)).astype(np.float32)
            srcs = rng.choice(n, size=max(2, n // 2), replace=False)
            dsts = rng.choice(n, size=max(2, n // 2), replace=False)
            for u in srcs:
                for v in dsts:
                    if u != v:
                        mag = rng.uniform(13.5, 22.0) * pair_scale
                        T[s:e, u, v] += mag * (0.55 + 0.65 * envelope)

    elif scenario == "Incast":
        agg_host = n - 1
        for s in range(42, max(43, timesteps - 8), 52):
            e = min(timesteps, s + 12)
            span = e - s
            if span <= 0:
                continue
            envelope = np.sin(np.linspace(0.25, np.pi - 0.25, span)).astype(np.float32)
            for src in range(n - 1):
                mag = rng.uniform(14.0, 21.0) * pair_scale
                T[s:e, src, agg_host] += mag * (0.6 + 0.55 * envelope)

    elif scenario == "Link Failure":
        start_fail = min(40, max(0, timesteps // 5))
        end_fail = min(timesteps, timesteps - 12)
        if end_fail > start_fail:
            T[start_fail:end_fail] *= 1.48
        # Add periodic east-west elephant waves while spine link is degraded
        for s in range(start_fail + 15, end_fail, 40):
            e = min(end_fail, s + 14)
            span = e - s
            if span <= 0:
                continue
            srcs = [k for k in range(n) if k % 2 == 0][: max(2, n // 2)]
            dsts = [k for k in range(n) if k % 2 == 1][: max(2, n // 2)]
            for u in srcs:
                for v in dsts:
                    if u != v:
                        T[s:e, u, v] += rng.uniform(9.0, 15.0, size=(span,)) * pair_scale

    for step in range(timesteps):
        np.fill_diagonal(T[step], 0.0)

    return T


def _flow_hash_index(src_idx: int, dst_idx: int, num_paths: int) -> int:
    """Deterministic CRC32 5-tuple-style flow hash reproducing real ECMP hash collisions."""
    if num_paths <= 1:
        return 0
    raw = f"flow:{src_idx}->{dst_idx}:tcp".encode("utf-8")
    return zlib.crc32(raw) % num_paths


def od_matrix_to_edge_loads(
    G: nx.DiGraph,
    hosts: list[str],
    od_matrix: np.ndarray,
    path_mode: str = "ecmp_hash",
    link_weights: dict[tuple[str, str], float] | None = None,
    path_cache: dict[tuple[int, int], list[list[str]]] | None = None,
) -> np.ndarray:
    """
    Project an (N_hosts, N_hosts) OD demand matrix (Gbps) onto directed edges of G.
    Supported path_mode values:
      - 'ecmp_hash': Realistic 5-tuple hash ECMP (per-flow single path with hash collisions)
      - 'ecmp': Ideal fluid equal-split across shortest paths
      - 'shortest': Single fixed shortest path
      - 'weighted': Single minimum-weight path using link_weights
    """
    edges = list(G.edges())
    edge_to_idx = {e: i for i, e in enumerate(edges)}
    loads = np.zeros(len(edges), dtype=np.float64)

    if path_mode in ("ecmp", "ecmp_hash", "shortest"):
        p_cache = path_cache or precompute_shortest_paths(G, hosts)
        for (i, j), paths in p_cache.items():
            demand = float(od_matrix[i, j])
            if demand <= 1e-6 or not paths:
                continue
            if path_mode == "shortest":
                chosen = [paths[0]]
                shares = [demand]
            elif path_mode == "ecmp_hash":
                pick = _flow_hash_index(i, j, len(paths))
                chosen = [paths[pick]]
                shares = [demand]
            else:
                chosen = paths
                shares = [demand / len(paths)] * len(paths)

            for p, sh in zip(chosen, shares):
                for k in range(len(p) - 1):
                    idx = edge_to_idx.get((p[k], p[k + 1]))
                    if idx is not None:
                        loads[idx] += sh
        return loads

    # Weighted shortest path fallback
    active_graph = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if d.get("active", True):
            w = link_weights.get((u, v), 1.0) if link_weights else 1.0
            active_graph.add_edge(u, v, weight=max(w, 1e-4))

    n = len(hosts)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            demand = float(od_matrix[i, j])
            if demand <= 1e-6:
                continue
            try:
                p = nx.shortest_path(active_graph, hosts[i], hosts[j], weight="weight")
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            for k in range(len(p) - 1):
                idx = edge_to_idx.get((p[k], p[k + 1]))
                if idx is not None:
                    loads[idx] += demand
    return loads


if __name__ == "__main__":
    for preset_name in ("Pod-8H", "Cluster-32H", "Clos-64H"):
        G, hosts = build_dc_fabric(preset=preset_name)
        T = generate_od_traffic_matrix(hosts, scenario="Bursty", timesteps=120, seed=42)
        p_cache = precompute_shortest_paths(G, hosts)
        loads = od_matrix_to_edge_loads(G, hosts, T[35], path_mode="ecmp_hash", path_cache=p_cache)
        print(
            f"{preset_name:12s} | Nodes: {G.number_of_nodes():2d} | Edges: {G.number_of_edges():3d} | "
            f"OD Tensor: {str(T.shape):14s} | Peak Load: {loads.max():5.1f} / 100.0 Gbps"
        )
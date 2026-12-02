import time
import networkx as nx
import numpy as np


def compute_laplacian_spectrum(
    G: nx.DiGraph, weight_attr: str = "residual_weight"
) -> dict:
    """
    Compute undirected/symmetrized Adjacency A, Degree D, Graph Laplacian L = D - A,
    eigenvalues, Fiedler value lambda_2(L), and unit Fiedler eigenvector v_2.
    """
    UG = nx.Graph()
    for n, d in G.nodes(data=True):
        UG.add_node(n, **d)

    for u, v, d in G.edges(data=True):
        if not d.get("active", True):
            continue
        w = float(d.get(weight_attr, 1.0))
        w = max(w, 1e-4)
        if UG.has_edge(u, v):
            UG[u][v]["weight"] = 0.5 * (UG[u][v]["weight"] + w)
        else:
            UG.add_edge(u, v, weight=w)

    nodes = list(UG.nodes())
    n_nodes = len(nodes)
    if n_nodes < 2 or not nx.is_connected(UG):
        A = nx.to_numpy_array(UG, nodelist=nodes, weight="weight", dtype=np.float64) if n_nodes > 0 else np.zeros((0, 0))
        D = np.diag(np.sum(A, axis=1)) if n_nodes > 0 else np.zeros((0, 0))
        return {
            "fiedler_value": 0.0,
            "fiedler_vector": np.zeros(n_nodes, dtype=np.float64),
            "node_order": nodes,
            "eigenvalues": np.zeros(n_nodes, dtype=np.float64),
            "laplacian": D - A,
            "adjacency": A,
            "degree": D,
        }

    A = nx.to_numpy_array(UG, nodelist=nodes, weight="weight", dtype=np.float64)
    D = np.diag(np.sum(A, axis=1))
    L = D - A
    eigvals, eigvecs = np.linalg.eigh(L)
    fiedler = float(max(0.0, eigvals[1])) if len(eigvals) > 1 else 0.0
    fiedler_vec = eigvecs[:, 1] if eigvecs.shape[1] > 1 else np.zeros(n_nodes, dtype=np.float64)
    return {
        "fiedler_value": fiedler,
        "fiedler_vector": fiedler_vec,
        "node_order": nodes,
        "eigenvalues": eigvals,
        "laplacian": L,
        "adjacency": A,
        "degree": D,
    }


def analyze_traffic_svd(
    traffic_matrix_2d: np.ndarray, rank: int = 3
) -> dict:
    """
    Compute rank-k Singular Value Decomposition: T_approx = U_k @ diag(S_k) @ Vt_k
    over a (time_window, features) matrix. Returns singular values, cumulative energy,
    reconstruction RMSE, and execution time in milliseconds.
    """
    t0 = time.perf_counter()
    mat = np.asarray(traffic_matrix_2d, dtype=np.float64)
    if mat.ndim != 2 or min(mat.shape) < 2:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "singular_values": np.array([1.0]),
            "cumulative_energy": np.array([100.0]),
            "top_k_energy_pct": 100.0,
            "recon_rmse": 0.0,
            "elapsed_ms": elapsed_ms,
            "rank": 1,
        }

    mean_vec = np.mean(mat, axis=0, keepdims=True)
    centered = mat - mean_vec
    U, s, Vt = np.linalg.svd(centered, full_matrices=False)

    k = max(1, min(rank, len(s)))
    energy = s ** 2
    total_energy = float(np.sum(energy)) + 1e-9
    cum_energy = (np.cumsum(energy) / total_energy) * 100.0
    top_k_pct = float(np.sum(energy[:k]) / total_energy * 100.0)

    approx_centered = (U[:, :k] * s[:k]) @ Vt[:k, :]
    approx_mat = approx_centered + mean_vec
    recon_rmse = float(np.sqrt(np.mean((mat - approx_mat) ** 2)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "singular_values": s,
        "cumulative_energy": cum_energy,
        "top_k_energy_pct": top_k_pct,
        "recon_rmse": recon_rmse,
        "elapsed_ms": elapsed_ms,
        "rank": k,
        "approx_matrix": approx_mat,
        "Vt_k": Vt[:k, :],
    }


def decompose_traffic_lowrank_sparse(
    traffic_matrix_2d: np.ndarray, rank: int = 3
) -> dict:
    """
    Decompose traffic matrix T = L_k + R_k into:
      - L_k: low-rank predictable diurnal/spatial structure (rank-k SVD)
      - R_k: sparse residual capturing sudden Incast / Elephant microbursts
      - anomaly_scores: per-timestep L2 norm ||R_k[t]||_2
    """
    svd = analyze_traffic_svd(traffic_matrix_2d, rank=rank)
    mat = np.asarray(traffic_matrix_2d, dtype=np.float64)
    low_rank = np.asarray(svd.get("approx_matrix", mat), dtype=np.float64)
    residual = mat - low_rank
    anomaly_scores = np.linalg.norm(residual, axis=1)
    return {
        "low_rank": low_rank,
        "sparse_residual": residual,
        "anomaly_scores": anomaly_scores,
        "top_k_energy_pct": svd["top_k_energy_pct"],
        "recon_rmse": svd["recon_rmse"],
    }


def classify_congestion_states(
    loads: np.ndarray,
    capacities: np.ndarray,
    active_mask: np.ndarray | None = None,
    med_threshold: float = 0.55,
    high_threshold: float = 0.80,
) -> list[str]:
    """
    Classify each link into 'Low', 'Medium', or 'High' congestion state
    before packet drops occur.
    """
    states: list[str] = []
    for i in range(len(loads)):
        if active_mask is not None and not bool(active_mask[i]):
            states.append("High")
            continue
        util = float(loads[i]) / max(float(capacities[i]), 1e-6)
        if util >= high_threshold:
            states.append("High")
        elif util >= med_threshold:
            states.append("Medium")
        else:
            states.append("Low")
    return states


if __name__ == "__main__":
    from src.topology import build_dc_fabric, generate_od_traffic_matrix, od_matrix_to_edge_loads

    G, hosts = build_dc_fabric()
    T = generate_od_traffic_matrix(hosts, scenario="Bursty")
    # Flatten (time, src*dst) for traffic matrix SVD
    T_flat = T.reshape(T.shape[0], -1)
    svd_out = analyze_traffic_svd(T_flat[:80], rank=3)

    loads = od_matrix_to_edge_loads(G, hosts, T[45], path_mode="ecmp")
    caps = np.array([d["capacity"] for _, _, d in G.edges(data=True)])
    for idx, (_, _, d) in enumerate(G.edges(data=True)):
        d["residual_weight"] = max((d["capacity"] - loads[idx]) / d["capacity"], 0.05)

    spec = compute_laplacian_spectrum(G)
    states = classify_congestion_states(loads, caps)
    print(
        "Fiedler lambda_2:",
        round(spec["fiedler_value"], 4),
        "| SVD top-3 energy %:",
        round(svd_out["top_k_energy_pct"], 1),
        "| SVD RMSE:",
        round(svd_out["recon_rmse"], 2),
        "| States (Low/Med/High):",
        states.count("Low"),
        states.count("Medium"),
        states.count("High"),
    )
import glob
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

FEATURE_NAMES = [
    "log_rx",
    "log_tx",
    "log_total",
    "rx_tx_ratio",
    "delta_log_rx",
    "delta_log_tx",
    "roll3_mean_log_rx",
    "roll3_std_log_rx",
    "roll6_mean_log_rx",
    "roll6_std_log_rx",
    "roll3_mean_log_tx",
    "roll3_std_log_tx",
    "roll6_mean_log_tx",
    "roll6_std_log_tx",
    "hour_sin",
    "hour_cos",
    "day_norm",
    "log_gpu_count",
    "log_cpu_cores",
    "log_asw_rx_mean",
    "log_asw_tx_mean",
    "svd_ctx_0",
    "svd_ctx_1",
    "svd_ctx_2",
    "svd_ctx_3",
]


def build_alibaba_server_panel(
    data_dir: str | Path | None = None,
    n_train_servers: int = 240,
    n_unseen_servers: int = 60,
    seed: int = 42,
) -> dict:
    """
    Load Alibaba day=109..115 hourly network & server tables, identify servers with
    complete 168-hour observations and valid cluster/ASW metadata, and build a
    stratified panel (train/val/test servers + unseen-server + unseen-cluster splits).
    """
    base = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    net_files = sorted(glob.glob(str(base / "asi_opensource_network_hourly" / "**" / "*.parquet"), recursive=True))
    srv_dir = base / "asi_opensource_server_hourly"

    frames = []
    for fp in net_files:
        m = re.search(r"day=(\d+)[\\/]hour=(\d+)", fp)
        day, hour = int(m.group(1)), int(m.group(2))
        dn = pd.read_parquet(fp, columns=["server_id", "rx_gibps_avg", "tx_gibps_avg"])
        dn["day"] = day
        dn["hour"] = hour

        srv_fp = glob.glob(str(srv_dir / f"day={day}" / f"hour={hour:02d}" / "*.parquet"))
        if srv_fp:
            ds = pd.read_parquet(
                srv_fp[0],
                columns=["server_id", "cluster_id", "asw_id", "gpu_count", "cpu_capacity_cores"],
            ).drop_duplicates(subset=["server_id"])
            dn = dn.merge(ds, on="server_id", how="left")
        frames.append(dn)

    df = pd.concat(frames, ignore_index=True)
    df["t_idx"] = (df["day"] - 109) * 24 + df["hour"]

    # Keep only servers with complete 168h observations & valid cluster/ASW metadata
    valid_meta = df.dropna(subset=["cluster_id", "asw_id", "gpu_count", "cpu_capacity_cores"])
    counts = valid_meta.groupby("server_id").size()
    full_servers = sorted(counts[counts == 168].index.tolist())

    sub = valid_meta[valid_meta["server_id"].isin(full_servers)].copy()
    sub = sub.sort_values(["server_id", "t_idx"]).reset_index(drop=True)

    # Cluster assignment per server (mode/first)
    srv_cluster = sub.groupby("server_id")["cluster_id"].first()
    cluster_counts = srv_cluster.value_counts()
    # Hold out 2 mid-sized clusters for cluster-generalisation testing
    heldout_clusters = list(cluster_counts.index[-3:-1]) if len(cluster_counts) >= 4 else []
    in_clusters = [c for c in cluster_counts.index if c not in heldout_clusters]

    rng = np.random.default_rng(seed)
    in_servers = srv_cluster[srv_cluster.isin(in_clusters)].index.tolist()
    held_cluster_servers = srv_cluster[srv_cluster.isin(heldout_clusters)].index.tolist()

    rng.shuffle(in_servers)
    train_servers = sorted(in_servers[:n_train_servers])
    unseen_servers = sorted(in_servers[n_train_servers : n_train_servers + n_unseen_servers])
    unseen_cluster_servers = sorted(held_cluster_servers[:60])

    # Compute causal ASW hourly means (at each hour t_idx) across the fleet
    asw_hourly = (
        sub.groupby(["t_idx", "asw_id"])[["rx_gibps_avg", "tx_gibps_avg"]]
        .mean()
        .rename(columns={"rx_gibps_avg": "asw_rx_mean", "tx_gibps_avg": "asw_tx_mean"})
        .reset_index()
    )
    sub = sub.merge(asw_hourly, on=["t_idx", "asw_id"], how="left")

    # Compute cluster-level hourly total RX+TX matrix (168, N_clusters) for SVD context
    all_clusters = sorted(sub["cluster_id"].unique().tolist())
    cl_piv = (
        sub.assign(tot=sub["rx_gibps_avg"] + sub["tx_gibps_avg"])
        .groupby(["t_idx", "cluster_id"])["tot"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(index=np.arange(168), columns=all_clusters, fill_value=0.0)
    )
    cl_mat = np.log1p(cl_piv.to_numpy(dtype=np.float64))

    # Fit SVD strictly on training hours [0, 108) to prevent temporal leakage
    train_hours = 108
    cl_mean = np.mean(cl_mat[:train_hours], axis=0, keepdims=True)
    _, s_vals, Vt = np.linalg.svd(cl_mat[:train_hours] - cl_mean, full_matrices=False)
    k_svd = min(4, Vt.shape[0])
    svd_coords = (cl_mat - cl_mean) @ Vt[:k_svd].T  # (168, 4)

    return {
        "df": sub,
        "train_servers": train_servers,
        "unseen_servers": unseen_servers,
        "unseen_cluster_servers": unseen_cluster_servers,
        "heldout_clusters": heldout_clusters,
        "svd_coords": svd_coords.astype(np.float32),
        "svd_singular_values": s_vals.astype(np.float32),
        "cluster_matrix_log1p": cl_mat.astype(np.float32),
    }


def extract_server_features_and_windows(
    panel: dict,
    server_list: list[str],
    lookback: int = 12,
    horizon: int = 6,
) -> dict:
    """
    Build strictly causal 25-feature sequences and non-overlapping chronological
    train / val / test windows for the specified servers.
    Split boundaries (target indices):
      - Train targets: [12, 108)  (last input t_end in [11, 101])
      - Val targets:   [108, 132) (last input t_end in [107, 125])
      - Test targets:  [132, 168) (last input t_end in [131, 161])
    """
    df = panel["df"]
    svd_coords = panel["svd_coords"]
    sub = df[df["server_id"].isin(server_list)].sort_values(["server_id", "t_idx"]).copy()

    X_tr, y_tr, m_tr = [], [], []
    X_va, y_va, m_va = [], [], []
    X_te, y_te, m_te = [], [], []

    for srv_id, grp in sub.groupby("server_id", sort=True):
        if len(grp) != 168:
            continue
        grp = grp.sort_values("t_idx")
        rx = np.clip(grp["rx_gibps_avg"].to_numpy(dtype=np.float64), 0.0, None)
        tx = np.clip(grp["tx_gibps_avg"].to_numpy(dtype=np.float64), 0.0, None)
        hr = grp["hour"].to_numpy(dtype=np.float64)
        dy = grp["day"].to_numpy(dtype=np.float64)
        gpu_c = np.log1p(np.clip(grp["gpu_count"].to_numpy(dtype=np.float64), 0.0, None))
        cpu_c = np.log1p(np.clip(grp["cpu_capacity_cores"].to_numpy(dtype=np.float64), 0.0, None))
        asw_rx = np.log1p(np.clip(grp["asw_rx_mean"].to_numpy(dtype=np.float64), 0.0, None))
        asw_tx = np.log1p(np.clip(grp["asw_tx_mean"].to_numpy(dtype=np.float64), 0.0, None))

        lrx = np.log1p(rx)
        ltx = np.log1p(tx)
        ltot = np.log1p(rx + tx)
        ratio = rx / (rx + tx + 1e-6)

        dlrx = np.diff(lrx, prepend=lrx[0])
        dltx = np.diff(ltx, prepend=ltx[0])

        s_lrx = pd.Series(lrx)
        s_ltx = pd.Series(ltx)
        r3_mr = s_lrx.rolling(3, min_periods=1).mean().to_numpy()
        r3_sr = s_lrx.rolling(3, min_periods=1).std().fillna(0.0).to_numpy()
        r6_mr = s_lrx.rolling(6, min_periods=1).mean().to_numpy()
        r6_sr = s_lrx.rolling(6, min_periods=1).std().fillna(0.0).to_numpy()
        r3_mt = s_ltx.rolling(3, min_periods=1).mean().to_numpy()
        r3_st = s_ltx.rolling(3, min_periods=1).std().fillna(0.0).to_numpy()
        r6_mt = s_ltx.rolling(6, min_periods=1).mean().to_numpy()
        r6_st = s_ltx.rolling(6, min_periods=1).std().fillna(0.0).to_numpy()

        h_sin = np.sin(2.0 * np.pi * hr / 24.0)
        h_cos = np.cos(2.0 * np.pi * hr / 24.0)
        d_norm = (dy - 109.0) / 6.0

        feat_mat = np.column_stack(
            [
                lrx, ltx, ltot, ratio,
                dlrx, dltx,
                r3_mr, r3_sr, r6_mr, r6_sr,
                r3_mt, r3_st, r6_mt, r6_st,
                h_sin, h_cos, d_norm,
                gpu_c, cpu_c,
                asw_rx, asw_tx,
                svd_coords[:, 0], svd_coords[:, 1], svd_coords[:, 2], svd_coords[:, 3],
            ]
        ).astype(np.float32)

        y_raw = np.column_stack([rx, tx]).astype(np.float32)

        for t_end in range(lookback - 1, 168 - horizon):
            t_start = t_end - lookback + 1
            t_fut_start = t_end + 1
            t_fut_end = t_end + horizon

            xw = feat_mat[t_start : t_end + 1]
            yw = y_raw[t_fut_start : t_fut_end + 1]
            meta = (srv_id, int(t_end))

            if t_fut_end < 108:
                X_tr.append(xw); y_tr.append(yw); m_tr.append(meta)
            elif t_fut_start >= 108 and t_fut_end < 132:
                X_va.append(xw); y_va.append(yw); m_va.append(meta)
            elif t_fut_start >= 132:
                X_te.append(xw); y_te.append(yw); m_te.append(meta)

    return {
        "X_train": np.asarray(X_tr, dtype=np.float32),
        "y_train": np.asarray(y_tr, dtype=np.float32),
        "meta_train": m_tr,
        "X_val": np.asarray(X_va, dtype=np.float32),
        "y_val": np.asarray(y_va, dtype=np.float32),
        "meta_val": m_va,
        "X_test": np.asarray(X_te, dtype=np.float32),
        "y_test": np.asarray(y_te, dtype=np.float32),
        "meta_test": m_te,
        "feature_names": FEATURE_NAMES,
    }

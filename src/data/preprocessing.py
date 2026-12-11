import numpy as np
import pandas as pd

# Exact binary-to-decimal conversion: 1 GiB/s = 8 * (1024^3) / 1e9 Gbps
GIBPS_TO_GBPS = 8.589934592


def preprocess_alibaba_traffic(
    df: pd.DataFrame,
    aggregation: str = "cluster_rx_tx",
    top_k_entities: int = 15,
    train_ratio: float = 0.80,
) -> dict:
    """
    Transform raw Alibaba hourly server network records into a leak-free
    chronological multivariate time series (T, F) in Gbps.

    Supported aggregations (none fabricate OD pairs):
      - 'cluster_rx_tx': Aggregate Rx and Tx Gbps per cluster_id (2 * N_clusters features).
      - 'asw_rx_tx': Aggregate Rx and Tx Gbps for the top-K access switches (asw_id)
                     selected strictly on the training time window.
      - 'server_rx_tx': Rx and Tx Gbps for the top-K servers selected strictly on
                        the training time window.
    """
    work = df.copy()
    work = work.dropna(subset=["server_id", "rx_gibps_avg", "tx_gibps_avg", "day", "hour"])
    work = work.drop_duplicates(subset=["day", "hour", "server_id"], keep="first")

    # Clip any negative sensor noise if present
    work["rx_gbps"] = np.clip(work["rx_gibps_avg"].astype(np.float64), 0.0, None) * GIBPS_TO_GBPS
    work["tx_gbps"] = np.clip(work["tx_gibps_avg"].astype(np.float64), 0.0, None) * GIBPS_TO_GBPS

    day_min = int(work["day"].min())
    work["t_idx"] = (work["day"].astype(int) - day_min) * 24 + work["hour"].astype(int)
    t_all = np.sort(work["t_idx"].unique())
    num_steps = len(t_all)
    split_step = max(1, int(train_ratio * num_steps))
    train_t_cutoff = int(t_all[split_step - 1])

    if aggregation == "cluster_rx_tx" and work["cluster_id"].notna().any():
        group_col = "cluster_id"
        sub = work.dropna(subset=[group_col])
    elif aggregation == "asw_rx_tx" and work["asw_id"].notna().any():
        group_col = "asw_id"
        sub = work.dropna(subset=[group_col])
    else:
        group_col = "server_id"
        sub = work

    # Select top-K entities strictly using the training window to avoid selection leakage
    train_sub = sub[sub["t_idx"] <= train_t_cutoff]
    entity_totals = (
        (train_sub.groupby(group_col)["rx_gbps"].sum() + train_sub.groupby(group_col)["tx_gbps"].sum())
        .sort_values(ascending=False)
    )
    selected_entities = list(entity_totals.head(top_k_entities).index)

    sub_sel = sub[sub[group_col].isin(selected_entities)]
    rx_piv = (
        sub_sel.groupby(["t_idx", group_col])["rx_gbps"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(index=t_all, columns=selected_entities, fill_value=0.0)
    )
    tx_piv = (
        sub_sel.groupby(["t_idx", group_col])["tx_gbps"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(index=t_all, columns=selected_entities, fill_value=0.0)
    )

    series = np.concatenate([rx_piv.to_numpy(dtype=np.float32), tx_piv.to_numpy(dtype=np.float32)], axis=1)
    feature_names = [f"{e[:8]}_rx" for e in selected_entities] + [f"{e[:8]}_tx" for e in selected_entities]

    # Chronological train-only scaling (no test-set leakage)
    train_scale = max(float(np.max(series[:split_step])), 1.0)
    congestion_thresh_gbps = float(np.percentile(series[:split_step], 85))
    med_thresh_gbps = float(np.percentile(series[:split_step], 65))

    return {
        "series": series,
        "feature_names": feature_names,
        "t_indices": t_all,
        "split_step": split_step,
        "train_scale": train_scale,
        "congestion_thresh_gbps": congestion_thresh_gbps,
        "med_thresh_gbps": med_thresh_gbps,
        "aggregation": aggregation,
        "group_col": group_col,
        "num_entities": len(selected_entities),
        "day_min": day_min,
        "day_max": int(work["day"].max()),
        "conversion_factor": GIBPS_TO_GBPS,
    }

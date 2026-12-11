import glob
import os
import re
from pathlib import Path
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

ALIBABA_TRACE_META = {
    "dataset_name": "Alibaba Cluster Trace GPU v2026 (ASI Opensource)",
    "release": "cluster-trace-gpu-v2026 (OSDI '26)",
    "source_url": "https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2026",
    "tables_used": ["asi_opensource_network_hourly", "asi_opensource_server_hourly"],
    "time_resolution": "1 hour (hourly averages)",
    "relative_window": "day=109..115, hour=00..23 (168 consecutive hours / 7 days)",
    "od_pairs_available": False,
    "measurement_type": "Directly measured node-level Rx/Tx bandwidth (rx_gibps_avg, tx_gibps_avg)",
}


def is_alibaba_trace_available(data_dir: str | Path | None = None) -> tuple[bool, str]:
    """Check whether the extracted Alibaba network_hourly parquet partitions exist."""
    base = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    net_dir = base / "asi_opensource_network_hourly"
    if not net_dir.exists():
        return False, f"Missing directory: {net_dir}"
    files = glob.glob(str(net_dir / "**" / "*.parquet"), recursive=True)
    if not files:
        return False, f"No parquet files found under {net_dir}"
    return True, f"Found {len(files)} hourly network parquet files in {net_dir}"


def _extract_day_hour(path_str: str) -> tuple[int, int]:
    m = re.search(r"day=(\d+)[\\/]hour=(\d+)", path_str)
    if not m:
        raise ValueError(f"Cannot parse day/hour partition from path: {path_str}")
    return int(m.group(1)), int(m.group(2))


def load_alibaba_network_and_server(
    data_dir: str | Path | None = None,
    join_server_topology: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Load all hourly network parquet partitions (day=109..115) and optionally
    join anonymized cluster_id / asw_id from asi_opensource_server_hourly
    for the matching (day, hour, server_id) keys.
    """
    base = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    ok, msg = is_alibaba_trace_available(base)
    if not ok:
        raise FileNotFoundError(msg)

    net_files = sorted(
        glob.glob(str(base / "asi_opensource_network_hourly" / "**" / "*.parquet"), recursive=True)
    )
    srv_dir = base / "asi_opensource_server_hourly"
    has_server_table = srv_dir.exists() and join_server_topology

    frames: list[pd.DataFrame] = []
    srv_matched_hours = 0
    for fpath in net_files:
        day, hour = _extract_day_hour(fpath)
        df_net = pd.read_parquet(fpath, columns=["server_id", "rx_gibps_avg", "tx_gibps_avg"])
        df_net["day"] = day
        df_net["hour"] = hour

        if has_server_table:
            srv_pattern = os.path.join(str(srv_dir), f"day={day}", f"hour={hour:02d}", "*.parquet")
            srv_files = glob.glob(srv_pattern)
            if srv_files:
                df_srv = pd.read_parquet(srv_files[0], columns=["server_id", "cluster_id", "asw_id"])
                df_srv = df_srv.drop_duplicates(subset=["server_id"])
                df_net = df_net.merge(df_srv, on="server_id", how="left")
                srv_matched_hours += 1
            else:
                df_net["cluster_id"] = None
                df_net["asw_id"] = None
        else:
            df_net["cluster_id"] = None
            df_net["asw_id"] = None

        frames.append(df_net)

    full_df = pd.concat(frames, ignore_index=True)
    load_info = {
        "network_files": len(net_files),
        "server_joined_hours": srv_matched_hours,
        "total_records": int(len(full_df)),
        "unique_servers": int(full_df["server_id"].nunique()),
        "unique_clusters": int(full_df["cluster_id"].dropna().nunique()),
        "unique_asw": int(full_df["asw_id"].dropna().nunique()),
        "day_min": int(full_df["day"].min()),
        "day_max": int(full_df["day"].max()),
    }
    return full_df, load_info

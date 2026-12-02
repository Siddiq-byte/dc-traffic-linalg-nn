# Final Dataset Report

See also: [PHASE_2_DATASET_REPORT.md](file:///d:/V/dc-traffic-linalg-nn/PHASE_2_DATASET_REPORT.md), [DATASET_SCHEMA.md](file:///d:/V/dc-traffic-linalg-nn/DATASET_SCHEMA.md), [DATA_PREPROCESSING_REPORT.md](file:///d:/V/dc-traffic-linalg-nn/DATA_PREPROCESSING_REPORT.md).

---

## 1. Official Real-World Dataset

- **Repository:** `https://github.com/alibaba/clusterdata`
- **Release:** `cluster-trace-gpu-v2026` (Alibaba Serverless Infrastructure / ASI, OSDI '26)
- **Download Host:** `https://tre-clusterdata.oss-cn-hangzhou.aliyuncs.com/cluster-trace-gpu-v2026/data/`
- **Downloaded & Extracted Tables:**
  - `asi_opensource_network_hourly`: `168` Parquet files (`day=109..115`, `hour=00..23`), `5,390,218` rows, `32,279` unique servers, `0` nulls, `0` duplicates.
  - `asi_opensource_server_hourly`: `4,440` Parquet files (`day=0..184`), provides `cluster_id` (15 clusters) and `asw_id` (access switch/rack IDs).
  - `asi_opensource_job_execution_summary`: `1` Parquet file (`40,522,321` rows).
- **Skipped Table:** `asi_opensource_pod_hourly.zip` (`351.8 GB` compressed) exceeded `D:\` free space (`160.84 GB`).

## 2. Provenance & Limitations

- **Directly Measured Network Traffic:** `rx_gibps_avg` and `tx_gibps_avg` converted via `1 GiB/s = 8.589934592 Gbps`.
- **Derived Matrices:** Cluster-level (`cluster_rx_tx`) and Access-Switch-level (`asw_rx_tx`) `(168, 30)` tensors selected strictly on the training split (`hours 0..133`).
- **Limitation:** No `src -> dst` Origin-Destination pairs exist in `cluster-trace-gpu-v2026`. OD matrices are **never fabricated**; OD routing simulation remains in the **Synthetic Clos Fabric (`Pod-8H`)** mode, clearly separated in the UI.

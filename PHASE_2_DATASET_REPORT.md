# Phase 2 — Alibaba Cluster Trace Dataset Investigation & Integration Report

**Primary Dataset Source:** Alibaba Cluster Trace Repository (`https://github.com/alibaba/clusterdata`)  
**Selected Release:** `cluster-trace-gpu-v2026` (Alibaba Serverless Infrastructure / ASI, OSDI '26)  
**Date:** 2026-12-01  

---

## 1. Official Repository & Release Investigation

| Property | Verified Details |
|---|---|
| Repository | `https://github.com/alibaba/clusterdata` |
| Selected Release | `cluster-trace-gpu-v2026` (accompanies *Heterogeneity at Hyperscale: Characterization and Scheduling of Large Production AI Clusters at Alibaba*, OSDI '26) |
| Data Collection Period | 6 months total (`day=0..184`, relative timestamps); network table `asi_opensource_network_hourly` covers **7 consecutive days** (`day=109..115`, `hour=00..23` = **168 hours**) |
| Scale | Up to 155,410 GPUs across 37,707 GPU servers; `network_hourly` covers **32,279 unique servers** (**31,352** present in all 168 hours) |
| Format | Apache Parquet (Hive-partitioned by `day=` and `hour=`, except `job_execution_summary`) |
| Local Archives Downloaded | `asi_opensource_network_hourly.zip` (194.46 MB), `asi_opensource_server_hourly.zip` (2,937.43 MB), `asi_opensource_job_execution_summary.zip` (1,133.25 MB) |
| Skipped Archive | `asi_opensource_pod_hourly.zip` (351.8 GB compressed — exceeds `D:\` free space of 160.84 GB) |
| Access & Citation | Publicly downloadable from Aliyun OSS (`https://tre-clusterdata.oss-cn-hangzhou.aliyuncs.com/cluster-trace-gpu-v2026/data/`); academic citation of the OSDI '26 paper requested |
| Anonymisation | All identifiers (`server_id`, `cluster_id`, `asw_id`, `pod_id`, `workload_id`) are stable salted hashes; no calendar dates or raw names |

### Available Releases Reviewed in `alibaba/clusterdata`

- `cluster-trace-v2017` (1,300 machines, 12h — CPU/mem colocation, no network traffic)
- `cluster-trace-v2018` (4,000 machines, 8 days — batch DAGs, no network traffic)
- `cluster-trace-gpu-v2020` (1,800 machines, 2 months — GPU scheduling, no network traffic)
- `cluster-trace-microservices-v2021` (20k+ microservices, 12h — RPC call graphs, not link bandwidth)
- `cluster-trace-microarchitecture-v2022` (AMTrace — CPU/memory microarchitectural metrics)
- `cluster-trace-gpu-v2023` (1,200 machines — GPU fragmentation)
- `cluster-trace-gpu-v2025` (DLRM disaggregated serving)
- **`cluster-trace-gpu-v2026` (Selected)** — **Only release with directly measured per-server network Rx/Tx bandwidth (`asi_opensource_network_hourly`) + ASW/cluster topology (`asi_opensource_server_hourly`).**

---

## 2. Classification of Information & Suitability Assessment

| Category | Present in `cluster-trace-gpu-v2026`? | Exact Fields / Evidence |
|---|---|---|
| **1. Directly measured network traffic** | ✅ Yes | `rx_gibps_avg`, `tx_gibps_avg` (GiB/s) in `asi_opensource_network_hourly` (`5,390,218` rows across 168 hours) |
| **2. Workload or resource utilisation** | ✅ Yes | `gpu_count`, `cpu_capacity_cores`, `gpu_request`, `duration_hours`, `schedule_delay_sec` in `server_hourly` & `job_execution_summary` (not conflated with network traffic) |
| **3. Derived / reconstructed traffic** | ✅ Yes | Spatial aggregation of directly measured `rx_gbps` / `tx_gbps` by `cluster_id` (15 clusters × 2 = 30 features) or `asw_id` (Top-15 access switches × 2 = 30 features) |
| **4. Origin-Destination (OD) pairs** | ❌ **No** | No `src_server_id -> dst_server_id` or flow-level matrix exists. **OD matrices are NOT fabricated.** |

### Research Capability Matrix

- **Time-series traffic forecasting (`TrafficGRU` vs `TrafficMLP`):** ✅ **Supported.** On `cluster_rx_tx` (168h, 30 features), GRU achieves **MAE 271.42 Gbps / RMSE 446.15 Gbps** vs MLP **MAE 310.29 Gbps / RMSE 518.19 Gbps**.
- **Congestion / traffic-spike detection:** ✅ **Supported** (using chronological train-split 85th-percentile threshold `3,559.0 Gbps`). GRU achieves **High-Spike F1 = 0.875** (`P=0.835, R=0.919`) and **3-Class Macro-F1 = 0.840** vs MLP **0.844 / 0.816**.
- **SVD analysis & denoising:** ✅ **Supported.** Rank-3 SVD captures **92.25%** of train-split variance (`RMSE = 193.75 Gbps`). Rank-4 SVD + GRU reduces Forecast MAE from **347.28 Gbps** (full 30-dim) to **244.79 Gbps** (`-29.5%`).
- **OD traffic matrix & path routing simulation:** ❌ **Not supported on this trace** due to absence of `src -> dst` pairs. Retained cleanly in **Synthetic Clos Fabric (`Pod-8H`)** mode.

---

## 3. Architecture & Integration Summary

Implemented a dedicated, non-destructive `src/data/` package while preserving `src/topology.py` and the synthetic pipeline:
- `src/data/alibaba_loader.py` — Loads 168 hourly `network_hourly` Parquet partitions and joins `cluster_id` / `asw_id` from `server_hourly`.
- `src/data/preprocessing.py` — Unit conversion (`GiB/s -> Gbps`), duplicate/null cleaning, train-only top-$K$ entity selection, and leak-free chronological `80/20` train-only scaling.
- `src/data/validation.py` — Automated schema, finiteness, non-negativity, duplicate, and chronological invariants.
- `src/data/dataset_adapter.py` — Connects preprocessed real-world tensors to `TrafficGRU`, `TrafficMLP`, `PeakWeightedMSELoss`, `evaluate_predictions`, `analyze_traffic_svd`, and `benchmark_svd_compression`.
- `app.py` — Adds a `Dataset Source` selector (`Synthetic Clos Fabric (Pod-8H)` vs `Alibaba Cluster Trace GPU v2026 (Real Rx/Tx)`), metadata/quality panel, and clearly separated real-world vs synthetic views. If `data/` is absent, the app degrades gracefully and remains runnable in Synthetic mode.

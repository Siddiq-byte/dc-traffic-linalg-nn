# Alibaba Cluster Trace GPU v2026 — Verified Dataset Schema

**Source:** `https://github.com/alibaba/clusterdata/blob/master/cluster-trace-gpu-v2026/docs/schema.md`  
**Local Inspection Date:** 2026-12-01  

---

## 1. `asi_opensource_network_hourly` (Primary Network Traffic Table)

- **Partitions:** `day=109` through `day=115`, `hour=00` through `hour=23` (**168 Parquet files**)
- **Total Rows:** `5,390,218` (`31,917` rows in `day=109/hour=00`)
- **Unique Servers:** `32,279` (`31,352` present in all 168 hours)

| Column | Parquet Type | Description | Observed Nulls |
|---|---|---|---|
| `server_id` | `string` | Stable anonymised server identifier | `0` |
| `rx_gibps_avg` | `double` | Average receive bandwidth during the hour (GiB/s) | `0` |
| `tx_gibps_avg` | `double` | Average transmit bandwidth during the hour (GiB/s) | `0` |
| `day` | partition `int` | Relative day (`109`–`115`) | `0` |
| `hour` | partition `int` | Hour of day (`00`–`23`) | `0` |

**Observed Summary Statistics (GiB/s across 5,390,218 rows):**
- `rx_gibps_avg`: mean `0.1291`, std `0.6043`, median `0.0383`, p95 `0.5592`, p99 `1.8288`, max `922.6863`
- `tx_gibps_avg`: mean `0.0721`, std `0.4556`, median `0.0259`, p95 `0.2266`, p99 `0.9068`, max `674.1184`

---

## 2. `asi_opensource_server_hourly` (Server Inventory & Topology Table)

- **Partitions:** `day=0` through `day=184` (**4,440 Parquet files**, 185 day directories)
- **Sample File (`day=109/hour=00`):** `32,296` rows, `15` unique `cluster_id`s, `31,982` non-null `asw_id`s

| Column | Parquet Type | Description |
|---|---|---|
| `server_id` | `string` | Stable anonymised server identifier |
| `cluster_id` | `string` | Stable anonymised cluster identifier |
| `asw_id` | `string` (nullable) | Stable anonymised access-switch / rack-domain identifier |
| `gpu_spec_public` | `string` | Public GPU model bucket (`L20`, `A10`, `XPU-E`, etc.) |
| `gpu_count` | `int64` | Number of GPUs on the server |
| `cpu_capacity_cores` | `int64` | Server CPU capacity in cores |

---

## 3. `asi_opensource_job_execution_summary` (Workload Execution Span Table)

- **Structure:** Single non-partitioned Parquet file (`part-000.parquet`, `40,522,321` rows)
- **Columns (14):** `pod_id`, `workload_id`, `server_id`, `gpu_spec_public`, `priority_class` (`HP`/`LP`/`Other`), `job_type_public` (`training`/`online_inference`/`offline_inference`/`dev`/`other`/`unknown`), `model_type_public` (`genai`/`rec`/`cv`/`embedding`/`dev`/`unknown`), `is_genai_request`, `gpu_request`, `duration_hours`, `schedule_delay_sec`, `ready_delay_sec`, `ready_status`, `schedule_status`.

# Alibaba Cluster Trace GPU v2026 — Dataset Profiling Report

**Repository:** `https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2026`  
**Inspection Date:** 2026-12-01  
**Hardware:** Intel64 (8 logical cores), 17.08 GB RAM (8.06 GB available), CPU-only (`CUDA available: False`)  

---

## 1. Local Availability & File Inventory

| Table | Local Path | Files | Format | Status |
|---|---|---|---|---|
| `asi_opensource_network_hourly` | `data/asi_opensource_network_hourly/` | `168` (`day=109..115`, `hour=00..23`) | Parquet | ✅ Present (`194.46 MB` zip) |
| `asi_opensource_server_hourly` | `data/asi_opensource_server_hourly/` | `4,440` (`day=0..184`, `hour=00..23`) | Parquet | ✅ Present (`2,937.43 MB` zip) |
| `asi_opensource_job_execution_summary` | `data/asi_opensource_job_execution_summary/` | `1` (`part-000.parquet`) | Parquet | ✅ Present (`1,133.25 MB` zip) |
| `asi_opensource_pod_hourly` | — | — | Parquet | ⏭️ Skipped (`351.8 GB` zip > `160.84 GB` free) |

---

## 2. Record Counts, Coverage & Join Cardinality

- **Network records (`day=109..115`, 168 hours):** `5,390,218` rows
- **Unique servers:** `32,279`
  - **Continuous 168-hour observations:** `31,352` servers (`97.1%`)
  - **Incomplete observations (< 168 hours):** `927` servers (`2.9%`)
- **Topology coverage (via `(server_id, day, hour)` left join with `asi_opensource_server_hourly`):**
  - **Server-side duplicate keys:** `0` (`1:1` join cardinality verified)
  - **Cluster match rate:** `5,388,278 / 5,390,218` (**`99.96%`**, `15` unique `cluster_id`s)
  - **ASW (Access Switch) non-null rate:** `5,384,415 / 5,390,218` (**`99.89%`**, `1,630` unique `asw_id`s)
- **Null counts:** `0` nulls in `server_id`, `rx_gibps_avg`, `tx_gibps_avg`; `1,940` unmatched server metadata rows; `5,803` missing `asw_id` rows.
- **Duplicate `(server_id, day, hour)` in network table:** `0`.

---

## 3. Traffic Distribution, Spikes & RX/TX Correlation

| Metric | `rx_gibps_avg` (GiB/s) | `tx_gibps_avg` (GiB/s) |
|---|---|---|
| Mean | `0.1291` | `0.0721` |
| Std Dev | `0.6043` | `0.4556` |
| Min | `0.000003` | `0.000007` |
| Median (p50) | `0.0383` | `0.0259` |
| p95 | `0.5592` | `0.2266` |
| p99 (Spike threshold) | `1.8288` | `0.9068` |
| Max (Outlier) | `922.6863` | `674.1184` |

- **RX vs TX Correlation:** Pearson `r = 0.4791`, Spearman `ρ = 0.6959`.
- **Key Modeling Implication:** Traffic spans 8 orders of magnitude (`3e-6` to `922.7 GiB/s`). Predicting `log1p(y)` with `expm1` inverse transform prevents extreme outliers from dominating MSE gradients while preserving original `GiB/s` evaluation.

### Generated Profiling Figures

- `reports/figures/alibaba_traffic_distribution.png`
- `reports/figures/alibaba_temporal_coverage.png`
- `reports/figures/alibaba_rx_tx_correlation.png`

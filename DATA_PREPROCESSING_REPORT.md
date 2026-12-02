# Data Preprocessing Report — Alibaba Cluster Trace GPU v2026

**Modules:** `src/data/alibaba_loader.py`, `src/data/preprocessing.py`, `src/data/validation.py`  
**Date:** 2026-12-01  

---

## 1. Preprocessing Pipeline & Transformations

1. **Partition Loading & Topology Join (`load_alibaba_network_and_server`):**
   - Reads all `168` hourly Parquet files from `data/asi_opensource_network_hourly/day=*/hour=*/*.parquet`.
   - Left-joins `cluster_id` and `asw_id` from `data/asi_opensource_server_hourly/day={d}/hour={h:02d}/*.parquet` on `server_id` (deduplicated per hour).
2. **Cleaning & Deduplication (`preprocess_alibaba_traffic`):**
   - Drops rows with missing `server_id`, `rx_gibps_avg`, `tx_gibps_avg`, `day`, or `hour`.
   - Deduplicates on `(day, hour, server_id)`.
   - Clips any negative values to `0.0` (verified `0` negatives in raw data).
3. **Unit Conversion:**
   - Converts `rx_gibps_avg` and `tx_gibps_avg` from **GiB/s** to **Gbps** using the exact factor `8 * (1024^3) / 1e9 = 8.589934592`.
4. **Timestamp Normalisation:**
   - Maps `(day, hour)` to a strictly monotonic integer hour index `t_idx = (day - day_min) * 24 + hour` (`0..167`).
5. **Spatial Aggregation (No Fabricated OD Pairs):**
   - Supports `cluster_rx_tx` (15 clusters → 30 features: 15 Rx + 15 Tx), `asw_rx_tx` (Top-15 access switches → 30 features), and `server_rx_tx` (Top-15 servers → 30 features).
   - **Leak-free entity selection:** Top-$K$ entities are ranked strictly using `t_idx <= train_t_cutoff` (first 80% = hours `0..133`).
6. **Chronological Train/Test Separation & Scaling:**
   - Train split: `134` hours (`80%`); Test split: `34` hours (`20%`).
   - `train_scale = max(np.max(series[:split_step]), 1.0)` is computed **strictly on the training slice**.
   - Congestion spike thresholds (`med_thresh_gbps` = 65th percentile, `high_thresh_gbps` = 85th percentile) are computed **strictly on the training slice** (`2,295.48` Gbps and `3,559.00` Gbps for `cluster_rx_tx`).

---

## 2. Automated Data Quality Verification (`validation.py`)

| Check | Result on `cluster_rx_tx` |
|---|---|
| Raw row count | `5,390,218` |
| Null counts (`server_id`, `rx`, `tx`, `day`, `hour`) | `0` |
| Duplicate `(day, hour, server_id)` | `0` |
| Negative / Infinite values | `0` |
| Preprocessed tensor shape | `(168, 30)` |
| Strictly finite & non-negative | `True` |
| Strictly chronological `t_indices` | `True` |
| `train_scale` matches train-only max | `True` (`17,443.89` Gbps) |

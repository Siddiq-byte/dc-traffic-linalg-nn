# Final Execution & Handover Guide

## 1. Environment & Dependencies

Install pinned dependencies from `requirements.txt`:

```powershell
Set-Location "d:\V\dc-traffic-linalg-nn"
pip install -r requirements.txt
```

## 2. Dataset Setup (Optional for Synthetic Mode, Required for Alibaba Real-Trace Mode)

The application runs in **Synthetic Clos Fabric** mode with zero external downloads.  
To enable **Alibaba Cluster Trace GPU v2026 (Real Rx/Tx)** mode, place extracted Parquet partitions under `data/`:
- `data/asi_opensource_network_hourly/day=109..115/hour=00..23/*.parquet`
- `data/asi_opensource_server_hourly/day=0..184/hour=00..23/*.parquet`

*(Note: `asi_opensource_pod_hourly.zip` is `351.8 GB` and is not required by `src/data/`.)*

## 3. Launch the Application

```powershell
Set-Location "d:\V\dc-traffic-linalg-nn"
streamlit run app.py --server.headless true --server.port 8501
```

Open **`http://localhost:8501`** in your browser. Allow `30–60s` on first cold start for CPU model training and caching.

## 4. Run Automated Tests

```powershell
Set-Location "d:\V\dc-traffic-linalg-nn"
python -m unittest discover -s tests -v
```

## 5. Run Standalone Benchmarks

```powershell
python -m src.topology
python -m src.linalg_ops
python -m src.models
python -m src.routing
```

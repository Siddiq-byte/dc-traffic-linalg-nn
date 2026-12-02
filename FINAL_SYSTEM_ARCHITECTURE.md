# Final System Architecture

```
                         ┌─────────────────────────────────────┐
                         │        Streamlit UI (app.py)        │
                         │  Dataset Switcher (Synthetic / Real)│
                         └──────────┬──────────────┬───────────┘
                                    │              │
          ┌─────────────────────────▼──┐        ┌──▼──────────────────────────┐
          │   Synthetic Clos Pipeline  │        │  Alibaba Real-Trace Module  │
          │  • src/topology.py         │        │  • src/data/alibaba_loader  │
          │  • Pod-8H / 32H / 64H      │        │  • src/data/preprocessing   │
          │  • Mice + Pareto OD Tensor │        │  • src/data/validation      │
          └─────────────┬──────────────┘        │  • src/data/dataset_adapter │
                        │                       └──────────────┬──────────────┘
                        ▼                                      ▼
          ┌───────────────────────────────────────────────────────────────────┐
          │              Core Mathematical & ML Engine                        │
          │  • src/linalg_ops.py: A, D, L = D−A, eig(L), λ₂, v₂, Rank-k SVD   │
          │  • src/models.py: TrafficGRU, TrafficMLP, PeakWeightedMSELoss     │
          └─────────────────────────────┬─────────────────────────────────────┘
                                        │
                                        ▼
          ┌───────────────────────────────────────────────────────────────────┐
          │        Adaptive Routing & Visualisation Layer                     │
          │  • src/routing.py: 6 Strategies, Pre-Routing Fiedler Sensitivity, │
          │    WCMP Splitting, QoS Metrics, OpenFlow 1.3 JSON Export          │
          │  • src/sim_frontend.py: 60 FPS HTML5 Canvas Topology & Math Deck  │
          └───────────────────────────────────────────────────────────────────┘
```

## Technology Stack

- **Runtime:** Python `3.13.12`
- **UI & Visualisation:** Streamlit `1.55.0`, Plotly `6.7.0`, HTML5 Canvas + JS
- **ML & Linear Algebra:** PyTorch `2.15.0+cpu`, NumPy `2.4.3`, NetworkX `3.7`
- **Data & Storage:** Pandas `2.3.3`, PyArrow `23.0.1` (Apache Parquet)

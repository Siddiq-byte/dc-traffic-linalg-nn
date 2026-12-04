# Practical Demonstration & Experiment Guide

## 1. Live Streamlit Demonstration Sequence (9 Steps)

1. **Healthy Network Baseline:** Launch `streamlit run app.py --server.port 8501`. Confirm `EXP-42-POD-OD`, `Model Status: Trained (.keras)`, and `Network Health: Ready`. Click **▶ Run Experiment** to execute 18 steps on `Alibaba Cluster Trace GPU v2026 (days 109–115)`.
2. **Actual vs. Predicted Traffic:** Inspect **Graph 1 — Actual vs. Predicted Traffic (RX & TX)** and the **Live AI Prediction Texts** expander (`ŷ(e)` normalized to `Û(e) = ŷ(e)/Cap(e)`).
3. **Increase Offered Load:** Click **Give Traffic Spike (+55%)** or **Trigger Incast (TOR-1)** and observe Peak Link Utilisation (Graph 2) and Congestion Development (Graph 3).
4. **Demonstrate Congestion & AI Response:** Toggle **AI Active / Standby** to compare ECMP vs. `Predictive + Spectral (Proposed)` drop rate and spine WCMP split (Graph 6).
5. **Trigger Physical Link Failure:** Click **Cut Fabric Link (TOR-0 ↔ SPN-0)** and verify that `TOR-0|SPN-0` turns red/dashed and is excluded from active routing.
6. **Observe Automatic Rerouting & Flow-Level Mode:** Switch **Simulation Mode** to `Flow-Level Simulation`, click **▶ Run Experiment**, and inspect **Section 2b** (Delivered Gbps, SLA Compliance, Jain's Fairness, and Operational vs. Evaluation-Only flow tables).
7. **Mathematical Explanation:** Expand **Why did the system make this decision? (Linear Algebra & Graph Theory)** and enable matrix computation to inspect `A`, `D`, `L = D - A`, Fiedler `λ₂`, eigenvector `v₂`, and SVD / `L_k + S`.
8. **Link Telemetry & Silent Degradation:** In **Link Telemetry & Impairment Control**, select `TOR-1|SPN-1`, click **Silent Degrade (0.25×)** vs. **Reduce Cap (40%)**, and observe observable EWMA/queue/loss evidence without exposing hidden ground truth.
9. **Research Benchmarks & Secondary SDN Status:** Expand **Research Evaluation & Phase 4 Validated Benchmarks** (`artifacts/research/phase4/`) and **Secondary Validation: Mininet / Open vSwitch / os-ken OpenFlow 1.3 SDN Testbed**.

---

## 2. Secondary Mininet / OVS / os-ken Demonstration (Ubuntu 22.04/24.04 or WSL2)

```bash
# Terminal 1: Start OpenFlow 1.3 WCMP controller
source ~/sdn-venv/bin/activate
osken-manager sdn_emulation/osken_wcmp_controller.py --ofp-tcp-listen-port 6653

# Terminal 2: Run repeatable scenarios (connectivity, TCP/UDP, congestion, failure, restoration, partition)
sudo python3 -m sdn_emulation.run_experiment --scenario all --bw-mbps 20 --duration 8
```

Results are saved to `sdn_emulation/results/sdn_experiment_results.json` and remain strictly separated from Python-simulated and Alibaba-observed metrics.

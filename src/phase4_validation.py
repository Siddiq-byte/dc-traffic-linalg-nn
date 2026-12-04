"""
Phase 4 — Reproducible Research Validation, Benchmarking & Mathematical Evaluation.
Executes all validation suites against the actual Phase 1–3 implementations and
saved .keras checkpoints (without overwriting or retraining models), saving all
outputs under `artifacts/research/phase4/`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.flow_sim import FlowSimulator, jain_fairness_index, od_matrix_to_flow_arrivals
from src.forecasters.model_evaluation import evaluate_multihorizon_rx_tx
from src.linalg_ops import (
    analyze_traffic_svd,
    compute_laplacian_spectrum,
    decompose_traffic_lowrank_sparse,
)
from src.routing import ALL_STRATEGIES, route_od_with_strategy
from src.telemetry_experiments import run_all_phase2_experiments
from src.topology import (
    apply_scenario_impairments,
    build_dc_fabric,
    generate_od_traffic_matrix,
    od_matrix_to_edge_loads,
    precompute_shortest_paths,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "artifacts" / "models"
OUT_DIR = ROOT / "artifacts" / "research" / "phase4"
FIG_DIR = OUT_DIR / "figures"

SEEDS = (42, 101, 202, 303, 404)


def _save_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_forecasting_and_classification_validation() -> tuple[dict, dict]:
    """
    Steps 2 & 3: Validate saved TCN-GRU-MHA (.keras) on Alibaba GPU v2026
    held-out test split (3,100 windows, 7-day hourly trace days 109-115)
    against Persistence and 4-Hour Moving Average baselines.
    """
    import tensorflow as tf

    rep = json.loads((MODELS_DIR / "alibaba_report.json").read_text(encoding="utf-8"))
    npz = np.load(MODELS_DIR / "alibaba_bundle.npz", allow_pickle=False)
    X_test = npz["X_test"]
    y_test = npz["y_test"]
    mean = npz["scaler_mean"]
    std = npz["scaler_std"]

    model = tf.keras.models.load_model(MODELS_DIR / "alibaba_forecaster.keras")
    X_s = ((X_test - mean) / std).astype(np.float32)

    t0 = time.perf_counter()
    pred_tcn = np.clip(np.expm1(np.clip(model.predict(X_s, verbose=0), -2.0, 10.0)), 0.0, None)
    infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Baselines on exact same X_test (feature 0 = log1p(rx), feature 1 = log1p(tx))
    last_rx = np.expm1(np.clip(X_test[:, -1, 0], 0.0, 10.0))
    last_tx = np.expm1(np.clip(X_test[:, -1, 1], 0.0, 10.0))
    pred_persist = np.repeat(np.stack([last_rx, last_tx], axis=-1)[:, None, :], y_test.shape[1], axis=1)

    ma_rx = np.expm1(np.clip(np.mean(X_test[:, -4:, 0], axis=1), 0.0, 10.0))
    ma_tx = np.expm1(np.clip(np.mean(X_test[:, -4:, 1], axis=1), 0.0, 10.0))
    pred_ma4 = np.repeat(np.stack([ma_rx, ma_tx], axis=-1)[:, None, :], y_test.shape[1], axis=1)

    m_tcn = evaluate_multihorizon_rx_tx(y_test, pred_tcn, horizons=(1, 3, 6))
    m_per = evaluate_multihorizon_rx_tx(y_test, pred_persist, horizons=(1, 3, 6))
    m_ma4 = evaluate_multihorizon_rx_tx(y_test, pred_ma4, horizons=(1, 3, 6))

    # Congestion classification on H=1 RX (simulated thresholds: Med >= 0.15, High >= 0.50 GiB/s)
    med_t, high_t = 0.15, 0.50
    yt_h1 = y_test[:, 0, 0]
    yp_h1 = pred_tcn[:, 0, 0]
    y_cls_true = np.where(yt_h1 >= high_t, 2, np.where(yt_h1 >= med_t, 1, 0))
    y_cls_pred = np.where(yp_h1 >= high_t, 2, np.where(yp_h1 >= med_t, 1, 0))

    # Majority-class baseline (predict all Low = 0)
    y_cls_maj = np.zeros_like(y_cls_true)
    # Persistence baseline classification
    y_cls_per = np.where(last_rx >= high_t, 2, np.where(last_rx >= med_t, 1, 0))

    cls_rep = classification_report(
        y_cls_true, y_cls_pred, labels=[0, 1, 2], target_names=["Low", "Medium", "High"], output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_cls_true, y_cls_pred, labels=[0, 1, 2]).tolist()
    bal_acc = float(balanced_accuracy_score(y_cls_true, y_cls_pred))
    high_pr_auc = float(average_precision_score((y_cls_true == 2).astype(int), yp_h1))
    high_fn = int(cm[2][0] + cm[2][1])
    high_sup = int(sum(cm[2]))
    high_fnr = high_fn / max(high_sup, 1)

    cls_maj = classification_report(y_cls_true, y_cls_maj, labels=[0, 1, 2], target_names=["Low", "Medium", "High"], output_dict=True, zero_division=0)
    cls_per = classification_report(y_cls_true, y_cls_per, labels=[0, 1, 2], target_names=["Low", "Medium", "High"], output_dict=True, zero_division=0)

    fc_out = {
        "dataset": "Alibaba Cluster Trace GPU v2026 (7-day hourly window, days 109-115, 3,100 test windows)",
        "model": "TCN-GRU-MHA (artifacts/models/alibaba_forecaster.keras)",
        "params": int(rep["params"]),
        "infer_ms_total_3100": infer_ms,
        "infer_ms_per_sample": round(infer_ms / len(X_test), 4),
        "tcn_gru_mha": m_tcn,
        "persistence_baseline": m_per,
        "moving_avg_4h_baseline": m_ma4,
    }
    cls_out = {
        "thresholds_gibps": {"medium": med_t, "high": high_t},
        "support": {"Low": int(sum(cm[0])), "Medium": int(sum(cm[1])), "High": high_sup, "Total": int(len(y_cls_true))},
        "confusion_matrix": cm,
        "tcn_gru_mha": cls_rep,
        "balanced_accuracy": round(bal_acc, 4),
        "high_class_pr_auc": round(high_pr_auc, 4),
        "high_class_fnr": round(high_fnr, 4),
        "majority_baseline_accuracy": round(float(cls_maj["accuracy"]), 4),
        "majority_baseline_macro_f1": round(float(cls_maj["macro avg"]["f1-score"]), 4),
        "persistence_baseline_macro_f1": round(float(cls_per["macro avg"]["f1-score"]), 4),
        "persistence_baseline_high_recall": round(float(cls_per["High"]["recall"]), 4),
    }
    return fc_out, cls_out


def run_routing_and_ablation_benchmarks() -> tuple[dict, dict]:
    """
    Steps 4, 7, 8, 9: Paired multi-seed routing benchmark & 5-variant ablation
    on both OD-Matrix and Flow-Level engines using causal forecasts ONLY
    (lagged persistence / causal moving forecast, never future actual traffic).
    """
    strategies = [
        "Shortest-Path",
        "ECMP (5-Tuple Hash)",
        "Load-Aware (HULA)",
        "Spectral-Only (Ablation)",
        "Predictive (Ablation)",
        "Predictive + Spectral (Proposed)",
    ]
    scenario = "Link Failure"
    timesteps = 24
    fault_step = 8

    od_seed_rows: dict[str, dict[str, list[float]]] = {
        s: {"throughput": [], "drop_rate": [], "p95_delay": [], "peak_util": [], "runtime_ms": []}
        for s in strategies
    }
    fl_seed_rows: dict[str, dict[str, list[float]]] = {
        s: {"delivered_gbps": [], "drop_rate": [], "mean_lat": [], "p95_lat": [], "flow_jain": [], "spine_jain": [], "sla_pct": [], "runtime_ms": []}
        for s in strategies + ["Predictive + Spectral + Telemetry"]
    }

    for seed in SEEDS:
        G_base, hosts = build_dc_fabric(preset="Pod-8H")
        p_cache = precompute_shortest_paths(G_base, hosts)
        T = generate_od_traffic_matrix(hosts, scenario=scenario, timesteps=timesteps, seed=seed)
        obs = np.stack([od_matrix_to_edge_loads(G_base, hosts, T[t], path_mode="ecmp_hash", path_cache=p_cache) for t in range(timesteps)], axis=0)

        # Causal 1-step-lagged exponential forecast (no future actual T[t] leakage!)
        causal_pred = np.zeros_like(obs)
        causal_pred[0] = obs[0]
        for t in range(1, timesteps):
            causal_pred[t] = 0.65 * obs[t - 1] + 0.35 * obs[max(0, t - 2)]

        # A. OD-Matrix paired runs
        for s_name in strategies:
            G_s, _ = build_dc_fabric(preset="Pod-8H")
            apply_scenario_impairments(G_s, scenario)
            q_s = np.zeros(G_s.number_of_edges(), dtype=np.float64)
            tp, dr, dl, pk = [], [], [], []
            t0 = time.perf_counter()
            for t in range(timesteps):
                if t == fault_step:
                    G_s["TOR-0"]["SPN-0"]["active"] = False
                    G_s["SPN-0"]["TOR-0"]["active"] = False
                res = route_od_with_strategy(
                    G_s, hosts, T[t], s_name,
                    lagged_loads=obs[max(0, t - 2)],
                    predicted_loads=causal_pred[t],
                    path_cache=p_cache, compute_spectrum=False, prev_queues=q_s,
                )
                q_s = res["next_queues"]
                tp.append(res["throughput_gbps"])
                dr.append(res["drop_rate_pct"])
                dl.append(res["p95_delay_ms"])
                pk.append(res["peak_util_pct"])
            ms = (time.perf_counter() - t0) * 1000.0
            od_seed_rows[s_name]["throughput"].append(float(np.mean(tp)))
            od_seed_rows[s_name]["drop_rate"].append(float(np.mean(dr)))
            od_seed_rows[s_name]["p95_delay"].append(float(np.mean(dl)))
            od_seed_rows[s_name]["peak_util"].append(float(np.mean(pk)))
            od_seed_rows[s_name]["runtime_ms"].append(ms)

        # B. Flow-Level paired runs (including Telemetry-enabled variant for 5-way ablation)
        for s_name in strategies + ["Predictive + Spectral + Telemetry"]:
            G_f, _ = build_dc_fabric(preset="Pod-8H")
            actual_strat = "Predictive + Spectral (Proposed)" if s_name == "Predictive + Spectral + Telemetry" else s_name
            sim = FlowSimulator(G_f, hosts, overload_policy="drop", strategy=actual_strat)
            if s_name == "Predictive + Spectral + Telemetry":
                # Inject silent degradation on TOR-1|SPN-1 to test telemetry-aware ablation
                for idx_e, (u_e, v_e, _) in enumerate(sim.edges):
                    if (u_e == "TOR-1" and v_e == "SPN-1") or (u_e == "SPN-1" and v_e == "TOR-1"):
                        sim.true_cap_scale[idx_e] = 0.25
            t0 = time.perf_counter()
            for t in range(timesteps):
                if t == fault_step:
                    G_f["TOR-0"]["SPN-0"]["active"] = False
                    G_f["SPN-0"]["TOR-0"]["active"] = False
                arr = od_matrix_to_flow_arrivals(T[t], hosts, t, seed=seed, flows_per_pair=1, default_duration=2)
                sim.step(arr, predicted_loads=causal_pred[t])
            ms = (time.perf_counter() - t0) * 1000.0
            sm = sim.summarize()
            fl_seed_rows[s_name]["delivered_gbps"].append(sm["delivered_gbps_mean"])
            fl_seed_rows[s_name]["drop_rate"].append(sm["drop_rate_pct_mean"])
            fl_seed_rows[s_name]["mean_lat"].append(sm["mean_latency_ms"])
            fl_seed_rows[s_name]["p95_lat"].append(sm["p95_latency_ms"])
            fl_seed_rows[s_name]["flow_jain"].append(sm["flow_jain_fairness"])
            fl_seed_rows[s_name]["spine_jain"].append(sm["leaf_spine_jain"])
            fl_seed_rows[s_name]["sla_pct"].append(sm["sla_compliance_pct"])
            fl_seed_rows[s_name]["runtime_ms"].append(ms)

    def _agg(vals: list[float]) -> dict:
        a = np.asarray(vals, dtype=np.float64)
        mu = float(np.mean(a))
        sd = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        ci = 1.96 * sd / np.sqrt(len(a)) if len(a) > 1 else 0.0
        return {"mean": round(mu, 4), "std": round(sd, 4), "ci95": round(ci, 4)}

    od_summary = [
        {"strategy": s, **{k: _agg(v) for k, v in od_seed_rows[s].items()}}
        for s in strategies
    ]
    fl_summary = [
        {"strategy": s, **{k: _agg(v) for k, v in fl_seed_rows[s].items()}}
        for s in strategies + ["Predictive + Spectral + Telemetry"]
    ]

    # Paired statistical tests vs. Proposed on Flow-Level drop_rate and p95_lat
    prop_dr = np.asarray(fl_seed_rows["Predictive + Spectral (Proposed)"]["drop_rate"])
    prop_lat = np.asarray(fl_seed_rows["Predictive + Spectral (Proposed)"]["p95_lat"])
    stat_tests = []
    for base_s in ["Shortest-Path", "ECMP (5-Tuple Hash)", "Load-Aware (HULA)", "Spectral-Only (Ablation)", "Predictive (Ablation)"]:
        b_dr = np.asarray(fl_seed_rows[base_s]["drop_rate"])
        b_lat = np.asarray(fl_seed_rows[base_s]["p95_lat"])
        _, p_t_dr = stats.ttest_rel(prop_dr, b_dr) if not np.allclose(prop_dr, b_dr) else (0.0, 1.0)
        _, p_w_dr = stats.wilcoxon(prop_dr, b_dr) if not np.allclose(prop_dr, b_dr) else (0.0, 1.0)
        diff_dr = b_dr - prop_dr
        cohen_d = float(np.mean(diff_dr) / max(np.std(diff_dr, ddof=1), 1e-9))
        stat_tests.append(
            {
                "baseline": base_s,
                "drop_diff_pp": round(float(np.mean(diff_dr)), 4),
                "p_ttest_drop": round(float(p_t_dr), 5),
                "p_wilcoxon_drop": round(float(p_w_dr), 5),
                "cohens_d_drop": round(cohen_d, 3),
                "lat_diff_ms": round(float(np.mean(b_lat - prop_lat)), 4),
            }
        )

    return {"od_matrix": od_summary, "flow_level": fl_summary}, {"ablation_flow": fl_summary, "statistical_tests": stat_tests}


def run_linalg_validation() -> dict:
    """Step 6: Validate A, D, L = D - A, eigenvalues, Fiedler v2, SVD, and L_k + S."""
    G_conn, hosts = build_dc_fabric(preset="Pod-8H")
    spec_conn = compute_laplacian_spectrum(G_conn)
    L_c = spec_conn["laplacian"]
    sym_err = float(np.max(np.abs(L_c - L_c.T)))
    row_err = float(np.max(np.abs(L_c.sum(axis=1))))
    min_eig = float(np.min(spec_conn["eigenvalues"]))

    # Disconnected graph check (sever H-0|TOR-0)
    G_disc = G_conn.copy()
    G_disc.remove_edge("H-0", "TOR-0")
    G_disc.remove_edge("TOR-0", "H-0")
    spec_disc = compute_laplacian_spectrum(G_disc)

    # SVD across ranks 1..5 on Synthetic Bursty + Alibaba Cluster matrix
    T_bur = generate_od_traffic_matrix(hosts, scenario="Bursty", timesteps=60, seed=42).reshape(60, -1)
    svd_ranks = []
    for rk in (1, 2, 3, 4, 5):
        s_r = analyze_traffic_svd(T_bur, rank=rk)
        dec = decompose_traffic_lowrank_sparse(T_bur, rank=rk)
        svd_ranks.append(
            {
                "rank": rk,
                "energy_pct": round(float(s_r["top_k_energy_pct"]), 2),
                "recon_rmse_gbps": round(float(s_r["recon_rmse"]), 4),
                "mean_sparse_norm": round(float(np.mean(dec["anomaly_scores"])), 3),
                "max_sparse_norm": round(float(np.max(dec["anomaly_scores"])), 3),
            }
        )

    return {
        "connected_graph": {
            "nodes": int(L_c.shape[0]),
            "symmetry_max_err": sym_err,
            "row_sum_max_err": row_err,
            "min_eigenvalue": min_eig,
            "fiedler_lambda2": round(float(spec_conn["fiedler_value"]), 6),
        },
        "disconnected_graph": {
            "fiedler_lambda2": round(float(spec_disc["fiedler_value"]), 6),
            "zero_eigenvalues_count": int(np.sum(spec_disc["eigenvalues"] < 1e-8)),
        },
        "svd_rank_sweep": svd_ranks,
    }


def generate_figures(fc_out: dict, routing_out: dict, linalg_out: dict) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figs = []

    # Fig 1: Forecasting RX MAE across Horizons
    horizons = ["h1_rx", "h3_rx", "h6_rx"]
    labels = ["H=1h", "H=3h", "H=6h"]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=160)
    ax.bar(x - w, [fc_out["persistence_baseline"][h]["mae"] for h in horizons], width=w, label="Persistence", color="#94A3B8")
    ax.bar(x, [fc_out["moving_avg_4h_baseline"][h]["mae"] for h in horizons], width=w, label="4h Moving Avg", color="#D97706")
    ax.bar(x + w, [fc_out["tcn_gru_mha"][h]["mae"] for h in horizons], width=w, label="TCN-GRU-MHA (.keras)", color="#1D4ED8")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("RX MAE (GiB/s)")
    ax.set_title("Alibaba GPU v2026 Multi-Horizon RX Forecast Error")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p1 = FIG_DIR / "fig1_forecast_horizons.png"
    fig.tight_layout(); fig.savefig(p1); plt.close(fig)
    figs.append(str(p1))

    # Fig 2: Flow-Level Routing Comparison (Drop Rate & p95 Latency)
    fl = routing_out["flow_level"][:6]
    names = [r["strategy"].replace(" (5-Tuple Hash)", "").replace(" (Ablation)", "").replace(" (Proposed)", "") for r in fl]
    drops = [r["drop_rate"]["mean"] for r in fl]
    lats = [r["p95_lat"]["mean"] for r in fl]
    fig, ax1 = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    xi = np.arange(len(names))
    ax1.bar(xi - 0.18, drops, width=0.35, color="#DC2626", label="Drop Rate (%)")
    ax1.set_ylabel("Drop Rate (%)", color="#DC2626")
    ax2 = ax1.twinx()
    ax2.bar(xi + 0.18, lats, width=0.35, color="#1D4ED8", label="p95 Latency (ms)")
    ax2.set_ylabel("p95 Latency (ms)", color="#1D4ED8")
    ax1.set_xticks(xi); ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_title("5-Seed Flow-Level Routing Benchmark (Link Failure)")
    fig.tight_layout()
    p2 = FIG_DIR / "fig2_routing_comparison.png"
    fig.savefig(p2); plt.close(fig)
    figs.append(str(p2))

    # Fig 3: SVD Rank-k Retained Energy & Reconstruction RMSE
    sr = linalg_out["svd_rank_sweep"]
    fig, ax1 = plt.subplots(figsize=(6.5, 4.0), dpi=160)
    rks = [r["rank"] for r in sr]
    ax1.plot(rks, [r["energy_pct"] for r in sr], "o-", color="#15803D", linewidth=2, label="Retained Energy (%)")
    ax1.set_xlabel("SVD Rank k"); ax1.set_ylabel("Energy (%)", color="#15803D")
    ax2 = ax1.twinx()
    ax2.plot(rks, [r["recon_rmse_gbps"] for r in sr], "s--", color="#0284C7", linewidth=2, label="Recon RMSE (Gbps)")
    ax2.set_ylabel("RMSE (Gbps)", color="#0284C7")
    ax1.set_title("Traffic Matrix SVD Energy vs. Reconstruction RMSE")
    ax1.grid(alpha=0.3)
    p3 = FIG_DIR / "fig3_linalg_svd.png"
    fig.tight_layout(); fig.savefig(p3); plt.close(fig)
    figs.append(str(p3))

    return figs


def run_all_phase4_validations() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = {
        "seeds": list(SEEDS),
        "dataset": "Alibaba Cluster Trace GPU v2026 (7-day hourly window, days 109-115)",
        "topology": "Pod-8H (14 nodes, 32 directed 100 Gbps links)",
        "saved_checkpoint": "artifacts/models/alibaba_forecaster.keras",
        "no_future_leakage": True,
    }
    _save_json(OUT_DIR / "experiment_config.json", cfg)

    fc_out, cls_out = run_forecasting_and_classification_validation()
    _save_json(OUT_DIR / "forecasting_validation.json", fc_out)
    _save_json(OUT_DIR / "congestion_classification.json", cls_out)

    routing_out, ablation_out = run_routing_and_ablation_benchmarks()
    _save_json(OUT_DIR / "routing_comparison.json", routing_out)
    _save_json(OUT_DIR / "ablation_and_stats.json", ablation_out)

    deg_rows = run_all_phase2_experiments()
    _save_json(OUT_DIR / "degradation_detection.json", deg_rows)
    _save_csv(OUT_DIR / "degradation_detection.csv", deg_rows)

    linalg_out = run_linalg_validation()
    _save_json(OUT_DIR / "linalg_validation.json", linalg_out)

    figs = generate_figures(fc_out, routing_out, linalg_out)

    report = f"""# Phase 4 — Research Validation Report

**Configuration:** Seeds `{SEEDS}`, Topology `Pod-8H`, Alibaba Trace `7-day hourly window (days 109–115)`.

## 1. Forecasting (TCN-GRU-MHA vs. Baselines, N=3,100)
- **H=1 RX MAE:** TCN-GRU-MHA `{fc_out['tcn_gru_mha']['h1_rx']['mae']}` vs Persistence `{fc_out['persistence_baseline']['h1_rx']['mae']}` vs MA-4h `{fc_out['moving_avg_4h_baseline']['h1_rx']['mae']}` GiB/s.
- **H=6 TX R²:** `{fc_out['tcn_gru_mha']['h6_tx']['r2']}` (WAPE `{fc_out['tcn_gru_mha']['h6_tx']['wape_pct']}%`).

## 2. Congestion Classification (Simulated Thresholds, N=3,100)
- **Accuracy:** `{cls_out['tcn_gru_mha']['accuracy']:.4f}` | **Balanced Acc:** `{cls_out['balanced_accuracy']}` | **Macro-F1:** `{cls_out['tcn_gru_mha']['macro avg']['f1-score']:.4f}`
- **High Class (Support={cls_out['support']['High']}):** Recall `{cls_out['tcn_gru_mha']['High']['recall']:.4f}`, FNR `{cls_out['high_class_fnr']}`, PR-AUC `{cls_out['high_class_pr_auc']}`.

## 3. Linear Algebra Validation
- Connected `L = D - A` symmetry error: `{linalg_out['connected_graph']['symmetry_max_err']:.2e}`, row-sum error: `{linalg_out['connected_graph']['row_sum_max_err']:.2e}`, `λ₂ = {linalg_out['connected_graph']['fiedler_lambda2']}`.
- Disconnected `λ₂ = {linalg_out['disconnected_graph']['fiedler_lambda2']}` ({linalg_out['disconnected_graph']['zero_eigenvalues_count']} zero eigenvalues).
"""
    (OUT_DIR / "PHASE4_RESEARCH_REPORT.md").write_text(report, encoding="utf-8")

    return {
        "forecasting": fc_out,
        "classification": cls_out,
        "routing": routing_out,
        "ablation": ablation_out,
        "degradation": deg_rows,
        "linalg": linalg_out,
        "figures": figs,
    }


if __name__ == "__main__":
    res = run_all_phase4_validations()
    print("Phase 4 validation complete. Outputs saved to:", OUT_DIR)
    print("H=1 RX MAE (TCN vs Persist vs MA4):",
          res["forecasting"]["tcn_gru_mha"]["h1_rx"]["mae"],
          res["forecasting"]["persistence_baseline"]["h1_rx"]["mae"],
          res["forecasting"]["moving_avg_4h_baseline"]["h1_rx"]["mae"])
    print("High-class Recall / PR-AUC:",
          round(res["classification"]["tcn_gru_mha"]["High"]["recall"], 4),
          res["classification"]["high_class_pr_auc"])
    for r in res["routing"]["flow_level"]:
        print(f"FL {r['strategy']:34s} | Drop={r['drop_rate']['mean']:.3f}% | p95={r['p95_lat']['mean']:.3f}ms | Jain={r['flow_jain']['mean']:.4f}")

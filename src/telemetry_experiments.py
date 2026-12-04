"""
Repeatable Phase 2 Experiments for Link Telemetry & Silent Degradation Detection.
Ground-truth impairment labels (`true_cap_scale < 1.0`) are used STRICTLY in the
post-hoc evaluation layer and NEVER exposed to LinkTelemetry or routing.
"""

from __future__ import annotations

import numpy as np

from src.sim_engine import (
    init_experiment_state,
    inject_explicit_capacity_reduction,
    inject_link_failure,
    inject_silent_degradation,
    restore_silent_degradation,
    step_experiment,
)


def run_single_telemetry_experiment(
    name: str,
    scenario: str = "Uniform",
    steps: int = 24,
    intensity: float = 1.0,
    fault_step: int | None = 6,
    recover_step: int | None = None,
    fault_kind: str = "none",  # none | burst | explicit_cap | silent | physical
    target_cable: str = "TOR-0|SPN-0",
    severity_scale: float = 0.25,
) -> dict:
    """Run one deterministic telemetry experiment and compute observable + evaluation metrics."""
    state = init_experiment_state(
        dataset_source="Synthetic Clos Traffic (Controlled Experiments)",
        topology_preset="Pod-8H",
        scenario=scenario,
        alpha=0.55,
        beta=0.30,
        gamma=0.20,
        svd_rank=3,
        link_cap_gbps=100.0,
    )
    state["traffic_modifiers"]["intensity"] = float(intensity)
    tel = state["link_telemetry"]

    tp, fp, fn, tn = 0, 0, 0, 0
    first_fault_t = None
    first_detect_t = None
    routing_changes = 0
    prev_share_0 = None
    mean_latencies = []

    for t in range(steps):
        if fault_step is not None and t == fault_step:
            if fault_kind == "burst":
                state["traffic_modifiers"]["spike_remaining"] = 5
            elif fault_kind == "explicit_cap":
                inject_explicit_capacity_reduction(state, target_cable, scale=severity_scale)
            elif fault_kind == "silent":
                inject_silent_degradation(state, target_cable, true_cap_scale=severity_scale)
                first_fault_t = t
            elif fault_kind == "physical":
                inject_link_failure(state, target_cable)

        if recover_step is not None and t == recover_step and fault_kind == "silent":
            restore_silent_degradation(state, target_cable)

        if state["current_step"] < state["max_steps"]:
            step_experiment(state, num_steps=1)

        lf = state["latest_frame"]
        if lf:
            mean_latencies.append(float(lf["res_prop"].get("mean_delay_ms", 0.0)))
            sh0 = lf["spn_meta"]["shares"].get("SPN-0", 50.0)
            if prev_share_0 is not None and abs(sh0 - prev_share_0) >= 2.0:
                routing_changes += 1
            prev_share_0 = sh0

        # Post-hoc evaluation only: compare detector state vs hidden true_cap_scale
        if t >= tel.cfg.min_samples:
            for idx, (u, v, _) in enumerate(state["edges"]):
                if state["edges"][idx][2]["tier"] != "leaf-spine":
                    continue
                gt_silent = float(state["true_cap_scale"][idx]) < 0.99
                pred_silent = tel.states[idx] == "suspected_silent_degradation"
                if pred_silent and gt_silent:
                    tp += 1
                    if first_detect_t is None:
                        first_detect_t = t
                elif pred_silent and not gt_silent:
                    fp += 1
                elif not pred_silent and gt_silent:
                    fn += 1
                else:
                    tn += 1

    h = state["history"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    det_delay = (first_detect_t - first_fault_t) if (first_fault_t is not None and first_detect_t is not None) else None

    return {
        "experiment": name,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "fpr": round(fpr, 4),
        "detection_delay_steps": det_delay,
        "drop_rate_pct": round(float(np.mean(h["drop_rate_prop"])), 3) if h["drop_rate_prop"] else 0.0,
        "mean_latency_ms": round(float(np.mean(mean_latencies)), 3) if mean_latencies else 0.0,
        "p95_latency_ms": round(float(np.mean(h["p95_delay_prop"])), 3) if h["p95_delay_prop"] else 0.0,
        "throughput_gbps": round(float(np.mean(h["throughput_prop"])), 1) if h["throughput_prop"] else 0.0,
        "peak_util_pct": round(float(np.mean(h["peak_util_prop"])), 1) if h["peak_util_prop"] else 0.0,
        "routing_changes": routing_changes,
    }


def run_all_phase2_experiments() -> list[dict]:
    """Execute all 8 repeatable Phase 2 telemetry experiments."""
    return [
        run_single_telemetry_experiment("1. Healthy Normal", scenario="Uniform", intensity=1.0, fault_kind="none"),
        run_single_telemetry_experiment("2. Healthy Burst", scenario="Uniform", intensity=1.0, fault_kind="burst", fault_step=6),
        run_single_telemetry_experiment("3. Explicit Cap Reduction (40%)", scenario="Uniform", intensity=1.2, fault_kind="explicit_cap", severity_scale=0.40),
        run_single_telemetry_experiment("4a. Silent Degradation (0.25x)", scenario="Uniform", intensity=1.2, fault_kind="silent", severity_scale=0.25),
        run_single_telemetry_experiment("4b. Silent Degradation (0.15x)", scenario="Uniform", intensity=1.2, fault_kind="silent", severity_scale=0.15),
        run_single_telemetry_experiment("5. Physical Link Failure", scenario="Uniform", intensity=1.0, fault_kind="physical"),
        run_single_telemetry_experiment("6. Silent Degradation + Recovery", scenario="Uniform", intensity=1.2, fault_kind="silent", fault_step=5, recover_step=14, severity_scale=0.20),
        run_single_telemetry_experiment("7. Congestion Without Degradation", scenario="Incast", intensity=1.8, fault_kind="none"),
        run_single_telemetry_experiment("8. Silent Degradation Low Nom Util", scenario="Uniform", intensity=0.9, fault_kind="silent", severity_scale=0.12),
    ]


if __name__ == "__main__":
    for row in run_all_phase2_experiments():
        print(
            f"{row['experiment']:36s} | P={row['precision']:.2f} R={row['recall']:.2f} FPR={row['fpr']:.3f} "
            f"| Delay={str(row['detection_delay_steps']):>4s} | Drop={row['drop_rate_pct']:5.2f}% "
            f"| p95={row['p95_latency_ms']:5.2f}ms | Routes={row['routing_changes']}"
        )

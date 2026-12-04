"""
Observable Link Telemetry, EWMA Smoothing & Silent Degradation Detection.

Notice of Attribution:
  The EWMA LinkTelemetry excess-cost concept is adapted from AnushreeKasturi/FlowState
  (MIT License, Copyright (c) 2026 Anushree Kasturi).

Information-Separation Guarantee:
  This module ONLY consumes controller-observable link measurements (port-counter
  utilisation, delivered throughput, measured link latency, queueing delay, and
  packet loss rate). It NEVER accesses hidden simulation ground truth such as
  `true_cap_scale`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


TELEMETRY_STATES = (
    "insufficient_telemetry",
    "healthy",
    "congested",
    "suspected_silent_degradation",
    "physically_failed",
)


@dataclass
class TelemetryConfig:
    """Configurable smoothing, detection, persistence, and hysteresis parameters."""

    beta_delay: float = 0.50
    beta_loss: float = 0.40
    min_samples: int = 2
    congested_util_thresh: float = 0.75
    nominal_util_max_for_silent: float = 0.78
    excess_delay_thresh_ms: float = 0.90
    excess_over_expected_ms: float = 0.70
    loss_thresh: float = 0.005
    consec_trigger: int = 2
    consec_recover: int = 2
    penalty_delay_scale: float = 3.5
    penalty_loss_scale: float = 40.0


def expected_healthy_queue_delay_ms(base_delay_ms: float, measured_util_ratio: float) -> float:
    """Expected queueing + propagation excess delay above base_delay under healthy M/M/1 behaviour."""
    u = max(0.0, min(float(measured_util_ratio), 0.93))
    return float(base_delay_ms) * (1.0 / (1.0 - u) - 1.0)


class LinkTelemetry:
    """
    Maintains per-link observable telemetry, EWMA-smoothed excess delay & loss,
    hysteresis state machine, and observable routing penalties.
    """

    def __init__(self, num_edges: int, edge_labels: list[str] | None = None, config: TelemetryConfig | None = None):
        self.num_edges = int(num_edges)
        self.edge_labels = edge_labels or [f"E-{i}" for i in range(self.num_edges)]
        self.cfg = config or TelemetryConfig()
        self.reset()

    def reset(self) -> None:
        n = self.num_edges
        self.sample_count = np.zeros(n, dtype=np.int32)
        self.last_sample_valid = np.zeros(n, dtype=bool)
        self.measured_util = np.full(n, np.nan, dtype=np.float64)
        self.measured_throughput_gbps = np.full(n, np.nan, dtype=np.float64)
        self.queueing_delay_ms = np.full(n, np.nan, dtype=np.float64)
        self.link_latency_ms = np.full(n, np.nan, dtype=np.float64)
        self.packet_loss_rate = np.full(n, np.nan, dtype=np.float64)

        self.ewma_excess_delay_ms = np.full(n, np.nan, dtype=np.float64)
        self.ewma_loss_rate = np.full(n, np.nan, dtype=np.float64)

        self.abnormal_streak = np.zeros(n, dtype=np.int32)
        self.healthy_streak = np.zeros(n, dtype=np.int32)
        self.degraded_active = np.zeros(n, dtype=bool)
        self.states: list[str] = ["insufficient_telemetry"] * n

    @staticmethod
    def _is_valid(val: float) -> bool:
        return val is not None and not (math.isnan(float(val)) or math.isinf(float(val)))

    def update(
        self,
        active_mask: np.ndarray,
        measured_util_ratio: np.ndarray,
        measured_throughput_gbps: np.ndarray,
        link_latency_ms: np.ndarray,
        base_delays_ms: np.ndarray,
        queueing_delay_ms: np.ndarray,
        packet_loss_rate: np.ndarray,
    ) -> list[str]:
        """
        Ingest one interval of strictly observable link measurements.
        Missing or NaN/Inf samples are skipped without fabricating zero values.
        """
        cfg = self.cfg
        for i in range(self.num_edges):
            if not bool(active_mask[i]):
                self.states[i] = "physically_failed"
                self.abnormal_streak[i] = 0
                self.healthy_streak[i] = 0
                self.degraded_active[i] = False
                self.last_sample_valid[i] = True
                self.measured_util[i] = 0.0
                self.measured_throughput_gbps[i] = 0.0
                continue

            u_m = float(measured_util_ratio[i])
            tp_m = float(measured_throughput_gbps[i])
            lat_m = float(link_latency_ms[i])
            base_d = float(base_delays_ms[i])
            qd_m = float(queueing_delay_ms[i])
            loss_m = float(packet_loss_rate[i])

            if not (
                self._is_valid(u_m)
                and self._is_valid(tp_m)
                and self._is_valid(lat_m)
                and self._is_valid(base_d)
                and self._is_valid(qd_m)
                and self._is_valid(loss_m)
            ):
                # Missing/invalid telemetry: preserve prior EWMA and do not fabricate zeros
                self.last_sample_valid[i] = False
                if self.sample_count[i] < cfg.min_samples:
                    self.states[i] = "insufficient_telemetry"
                continue

            self.last_sample_valid[i] = True
            self.measured_util[i] = max(0.0, u_m)
            self.measured_throughput_gbps[i] = max(0.0, tp_m)
            self.queueing_delay_ms[i] = max(0.0, qd_m)
            self.link_latency_ms[i] = max(0.0, lat_m)
            self.packet_loss_rate[i] = max(0.0, min(1.0, loss_m))

            excess_d = max(0.0, self.link_latency_ms[i] - base_d)
            if self.sample_count[i] == 0 or not self._is_valid(self.ewma_excess_delay_ms[i]):
                self.ewma_excess_delay_ms[i] = excess_d
                self.ewma_loss_rate[i] = self.packet_loss_rate[i]
            else:
                self.ewma_excess_delay_ms[i] = (
                    cfg.beta_delay * excess_d + (1.0 - cfg.beta_delay) * self.ewma_excess_delay_ms[i]
                )
                self.ewma_loss_rate[i] = (
                    cfg.beta_loss * self.packet_loss_rate[i] + (1.0 - cfg.beta_loss) * self.ewma_loss_rate[i]
                )

            self.sample_count[i] += 1
            if self.sample_count[i] < cfg.min_samples:
                self.states[i] = "insufficient_telemetry"
                continue

            # Distinguish normal congestion vs. unexplained silent degradation
            expected_q = expected_healthy_queue_delay_ms(base_d, self.measured_util[i])
            unexplained_delay = (
                self.ewma_excess_delay_ms[i] > cfg.excess_delay_thresh_ms
                and self.ewma_excess_delay_ms[i] > expected_q + cfg.excess_over_expected_ms
            )
            unexplained_loss = self.ewma_loss_rate[i] >= cfg.loss_thresh
            nominal_looks_ok = self.measured_util[i] < cfg.nominal_util_max_for_silent

            if nominal_looks_ok and (unexplained_delay or unexplained_loss):
                self.abnormal_streak[i] += 1
                self.healthy_streak[i] = 0
                if self.abnormal_streak[i] >= cfg.consec_trigger:
                    self.degraded_active[i] = True
            else:
                self.abnormal_streak[i] = 0
                if not unexplained_delay and not unexplained_loss:
                    self.healthy_streak[i] += 1
                    if self.healthy_streak[i] >= cfg.consec_recover:
                        self.degraded_active[i] = False
                else:
                    self.healthy_streak[i] = 0

            if self.degraded_active[i]:
                self.states[i] = "suspected_silent_degradation"
            elif self.measured_util[i] >= cfg.congested_util_thresh:
                self.states[i] = "congested"
            else:
                self.states[i] = "healthy"

        return list(self.states)

    def routing_penalties(self) -> np.ndarray:
        """
        Compute observable routing cost penalties per edge.
        Healthy or insufficient-telemetry links receive 0.0 penalty.
        """
        cfg = self.cfg
        pen = np.zeros(self.num_edges, dtype=np.float64)
        for i in range(self.num_edges):
            st = self.states[i]
            if st == "suspected_silent_degradation":
                ed = 0.0 if not self._is_valid(self.ewma_excess_delay_ms[i]) else self.ewma_excess_delay_ms[i]
                el = 0.0 if not self._is_valid(self.ewma_loss_rate[i]) else self.ewma_loss_rate[i]
                pen[i] = cfg.penalty_delay_scale * ed + cfg.penalty_loss_scale * el
            elif st == "congested":
                ed = 0.0 if not self._is_valid(self.ewma_excess_delay_ms[i]) else self.ewma_excess_delay_ms[i]
                pen[i] = 0.75 * ed
        return pen

    def summary_rows(self) -> list[dict]:
        rows = []
        for i in range(self.num_edges):
            rows.append(
                {
                    "edge": self.edge_labels[i],
                    "state": self.states[i],
                    "samples": int(self.sample_count[i]),
                    "measured_util": None if not self._is_valid(self.measured_util[i]) else round(float(self.measured_util[i]), 3),
                    "ewma_excess_delay_ms": None if not self._is_valid(self.ewma_excess_delay_ms[i]) else round(float(self.ewma_excess_delay_ms[i]), 3),
                    "ewma_loss_rate": None if not self._is_valid(self.ewma_loss_rate[i]) else round(float(self.ewma_loss_rate[i]), 4),
                }
            )
        return rows

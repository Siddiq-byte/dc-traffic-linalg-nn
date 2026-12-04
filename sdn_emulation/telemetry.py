"""
Live OpenFlow 1.3 Port-Statistics Telemetry & Congestion Detection.

Strictly separated from Python-simulated telemetry (`src/link_telemetry.py`).
Computes rates from cumulative OpenFlow port counters:
    rate_bps = 8 * delta_bytes / delta_time
Handles counter resets, switch reconnections, unavailable measurements,
stale samples, and congestion hysteresis.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PortSample:
    timestamp: float
    rx_bytes: int
    tx_bytes: int
    rx_packets: int
    tx_packets: int
    rx_dropped: int = 0
    tx_dropped: int = 0
    rx_errors: int = 0
    tx_errors: int = 0


@dataclass
class PortTelemetryState:
    dpid: int
    port_no: int
    link_id: str
    capacity_bps: float
    port_up: bool = True
    last_sample: PortSample | None = None
    rx_bps: float | None = None
    tx_bps: float | None = None
    utilisation: float | None = None
    delta_drops: int = 0
    delta_errors: int = 0
    consecutive_congested: int = 0
    consecutive_clear: int = 0
    congested: bool = False
    stale: bool = False
    reconnected_reset: bool = False


class PortTelemetryTracker:
    """Tracks OpenFlow 1.3 port statistics and sustained congestion with hysteresis."""

    def __init__(
        self,
        capacity_mbps: float = 20.0,
        congestion_threshold: float = 0.80,
        clear_threshold: float = 0.60,
        min_congested_intervals: int = 2,
        min_clear_intervals: int = 2,
        stale_timeout_s: float = 6.0,
    ) -> None:
        self.capacity_bps = float(capacity_mbps) * 1e6
        self.congestion_threshold = float(congestion_threshold)
        self.clear_threshold = float(clear_threshold)
        self.min_congested_intervals = int(min_congested_intervals)
        self.min_clear_intervals = int(min_clear_intervals)
        self.stale_timeout_s = float(stale_timeout_s)
        self.ports: dict[tuple[int, int], PortTelemetryState] = {}
        self.history: list[dict] = []

    def register_port(self, dpid: int, port_no: int, link_id: str, port_up: bool = True) -> None:
        key = (dpid, port_no)
        if key not in self.ports:
            self.ports[key] = PortTelemetryState(
                dpid=dpid,
                port_no=port_no,
                link_id=link_id,
                capacity_bps=self.capacity_bps,
                port_up=port_up,
            )
        else:
            self.ports[key].link_id = link_id
            self.ports[key].port_up = port_up

    def handle_switch_reconnect(self, dpid: int) -> None:
        """Invalidate previous counters on switch reconnect so no stale delta is computed."""
        for (d, _), state in self.ports.items():
            if d == dpid:
                state.last_sample = None
                state.rx_bps = None
                state.tx_bps = None
                state.utilisation = None
                state.reconnected_reset = True

    def set_port_status(self, dpid: int, port_no: int, port_up: bool) -> None:
        state = self.ports.get((dpid, port_no))
        if state is None:
            return
        state.port_up = port_up
        if not port_up:
            # Physically down port is NOT congestion
            state.congested = False
            state.consecutive_congested = 0
            state.utilisation = 0.0

    def update(self, dpid: int, port_no: int, sample: PortSample | None, link_id: str = "") -> PortTelemetryState:
        key = (dpid, port_no)
        if key not in self.ports:
            self.register_port(dpid, port_no, link_id or f"dpid{dpid}-p{port_no}")
        state = self.ports[key]

        if sample is None:
            state.rx_bps = None
            state.tx_bps = None
            state.utilisation = None
            state.stale = True
            return state

        state.stale = False
        prev = state.last_sample
        state.last_sample = sample

        if prev is None:
            # First sample establishes baseline only
            state.reconnected_reset = False
            return state

        dt = sample.timestamp - prev.timestamp
        if dt <= 0:
            state.stale = True
            return state

        d_rx = sample.rx_bytes - prev.rx_bytes
        d_tx = sample.tx_bytes - prev.tx_bytes
        d_drop = (sample.rx_dropped - prev.rx_dropped) + (sample.tx_dropped - prev.tx_dropped)
        d_err = (sample.rx_errors - prev.rx_errors) + (sample.tx_errors - prev.tx_errors)

        # Counter reset detection (e.g. OVS restart or wrap)
        if d_rx < 0 or d_tx < 0 or d_drop < 0 or d_err < 0:
            state.rx_bps = None
            state.tx_bps = None
            state.utilisation = None
            state.delta_drops = 0
            state.delta_errors = 0
            state.reconnected_reset = True
            return state

        state.reconnected_reset = False
        state.rx_bps = (8.0 * d_rx) / dt
        state.tx_bps = (8.0 * d_tx) / dt
        state.delta_drops = int(d_drop)
        state.delta_errors = int(d_err)

        if not state.port_up:
            state.utilisation = 0.0
            state.congested = False
            state.consecutive_congested = 0
            return state

        peak_bps = max(state.rx_bps, state.tx_bps)
        util = peak_bps / max(state.capacity_bps, 1.0)
        state.utilisation = util

        # Hysteresis congestion detector
        if util >= self.congestion_threshold:
            state.consecutive_congested += 1
            state.consecutive_clear = 0
            if state.consecutive_congested >= self.min_congested_intervals:
                state.congested = True
        elif util <= self.clear_threshold:
            state.consecutive_clear += 1
            state.consecutive_congested = 0
            if state.consecutive_clear >= self.min_clear_intervals:
                state.congested = False
        else:
            state.consecutive_congested = 0
            state.consecutive_clear = 0

        self.history.append(
            {
                "timestamp": round(sample.timestamp, 3),
                "dpid": dpid,
                "port_no": port_no,
                "link_id": state.link_id,
                "rx_mbps": round(state.rx_bps / 1e6, 4),
                "tx_mbps": round(state.tx_bps / 1e6, 4),
                "utilisation": round(util, 4),
                "delta_drops": state.delta_drops,
                "delta_errors": state.delta_errors,
                "port_up": state.port_up,
                "congested": state.congested,
            }
        )
        return state

    def mark_stale_ports(self, now: float) -> None:
        for state in self.ports.values():
            if state.last_sample is not None and (now - state.last_sample.timestamp) > self.stale_timeout_s:
                state.stale = True
                state.rx_bps = None
                state.tx_bps = None
                state.utilisation = None

"""
Reproducible iperf3 Traffic Generator for the Representative Mininet Clos Testbed.

Generates TCP, UDP, concurrent, and bursty traffic profiles (normal -> elevated
-> congestion -> recovery) and parses `iperf3 -J` JSON metrics plus ping RTT.

Note: Scaled iperf3 traffic profiles represent data-centre workloads for
controller validation and are NOT actual Alibaba cluster packet captures.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass


@dataclass
class TrafficPhase:
    name: str
    protocol: str  # "tcp" | "udp"
    offered_mbps: float
    duration_s: int
    parallel_streams: int = 1


DEFAULT_DC_PROFILE: list[TrafficPhase] = [
    TrafficPhase(name="normal", protocol="tcp", offered_mbps=8.0, duration_s=6, parallel_streams=1),
    TrafficPhase(name="elevated", protocol="udp", offered_mbps=14.0, duration_s=6, parallel_streams=2),
    TrafficPhase(name="congestion", protocol="udp", offered_mbps=24.0, duration_s=8, parallel_streams=4),
    TrafficPhase(name="recovery", protocol="udp", offered_mbps=8.0, duration_s=6, parallel_streams=1),
]


def build_iperf3_server_cmd(port: int = 5201) -> str:
    return f"iperf3 -s -p {port} -D"


def build_iperf3_client_cmd(
    server_ip: str,
    phase: TrafficPhase,
    port: int = 5201,
) -> str:
    proto_flag = "-u " if phase.protocol.lower() == "udp" else ""
    bw_flag = f"-b {phase.offered_mbps}M" if phase.offered_mbps > 0 else ""
    return (
        f"iperf3 -c {server_ip} -p {port} {proto_flag}{bw_flag} "
        f"-t {phase.duration_s} -P {phase.parallel_streams} -J"
    ).strip()


def parse_iperf3_json(raw_json: str, protocol: str = "tcp") -> dict:
    """Parse `iperf3 -J` JSON output into structured throughput, loss, and jitter."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return {"error": f"invalid_iperf3_json: {exc}", "delivered_mbps": 0.0, "loss_pct": None, "jitter_ms": None}

    end = data.get("end", {})
    if protocol.lower() == "udp":
        sum_info = end.get("sum", {})
        bps = float(sum_info.get("bits_per_second", 0.0))
        return {
            "delivered_mbps": round(bps / 1e6, 4),
            "loss_pct": round(float(sum_info.get("lost_percent", 0.0)), 4),
            "jitter_ms": round(float(sum_info.get("jitter_ms", 0.0)), 4),
            "packets": int(sum_info.get("packets", 0)),
            "lost_packets": int(sum_info.get("lost_packets", 0)),
        }

    sum_rec = end.get("sum_received", end.get("sum_sent", {}))
    bps = float(sum_rec.get("bits_per_second", 0.0))
    return {
        "delivered_mbps": round(bps / 1e6, 4),
        "loss_pct": None,
        "jitter_ms": None,
        "retransmits": int(end.get("sum_sent", {}).get("retransmits", 0)),
    }


def parse_ping_rtt(ping_output: str) -> dict:
    """Parse standard Linux `ping -c N` output for packet loss (%) and avg RTT (ms)."""
    loss_m = re.search(r"(\d+(?:\.\d+)?)%\s+packet loss", ping_output)
    rtt_m = re.search(r"rtt min/avg/max/mdev = ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)", ping_output)
    return {
        "packet_loss_pct": float(loss_m.group(1)) if loss_m else 100.0,
        "rtt_avg_ms": float(rtt_m.group(2)) if rtt_m else None,
        "rtt_max_ms": float(rtt_m.group(3)) if rtt_m else None,
    }


def run_traffic_profile_on_mininet(net, src_name: str = "h1", dst_name: str = "h3", phases: list[TrafficPhase] | None = None) -> list[dict]:
    """Execute iperf3 traffic phases + ping RTT probes inside a live Mininet instance."""
    phases = phases or DEFAULT_DC_PROFILE
    src = net.get(src_name)
    dst = net.get(dst_name)
    dst_ip = dst.IP()

    dst.cmd("pkill -f 'iperf3 -s' || true")
    dst.cmd(build_iperf3_server_cmd(5201))
    time.sleep(0.5)

    results = []
    for ph in phases:
        t_start = time.time()
        raw = src.cmd(build_iperf3_client_cmd(dst_ip, ph, port=5201))
        ping_out = src.cmd(f"ping -c 3 -W 1 {dst_ip}")
        parsed = parse_iperf3_json(raw, protocol=ph.protocol)
        rtt = parse_ping_rtt(ping_out)
        results.append(
            {
                "timestamp": round(t_start, 3),
                "phase": ph.name,
                "protocol": ph.protocol,
                "offered_mbps": ph.offered_mbps,
                "duration_s": ph.duration_s,
                **parsed,
                **rtt,
            }
        )
    dst.cmd("pkill -f 'iperf3 -s' || true")
    return results

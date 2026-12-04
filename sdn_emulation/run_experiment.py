"""
Standalone SDN Experiment Runner for Mininet + Open vSwitch + os-ken OpenFlow 1.3.

Supports all 8 repeatable scenarios:
  1. basic_connectivity
  2. normal_traffic
  3. congestion
  4. congestion_reroute
  5. spine_link_failure
  6. link_restoration
  7. host_isolation
  8. repeated (multi-run with recorded configuration)

Usage (inside Ubuntu 22.04 / 24.04 or WSL2):
  sudo python3 -m sdn_emulation.run_experiment --scenario all --bw-mbps 20 --duration 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from src.routing import generate_openflow_wcmp_rules
from src.topology import build_dc_fabric
from sdn_emulation.clos_mininet_topo import MININET_AVAILABLE, create_clos_network
from sdn_emulation.policy_adapter import translate_wcmp_policy
from sdn_emulation.traffic_generator import (
    TrafficPhase,
    parse_ping_rtt,
    run_traffic_profile_on_mininet,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
ACTIVE_POLICY_PATH = Path(__file__).resolve().parent / "configs" / "active_policy.json"

SCENARIOS = (
    "basic_connectivity",
    "normal_traffic",
    "congestion",
    "congestion_reroute",
    "spine_link_failure",
    "link_restoration",
    "host_isolation",
)


def export_python_policy_to_sdn(strategy: str = "Predictive + Spectral (Proposed)") -> dict:
    """Generate WCMP JSON from `src.routing.generate_openflow_wcmp_rules` and validate via adapter."""
    G, _ = build_dc_fabric(preset="Pod-8H")
    edge_costs = np.ones(G.number_of_edges(), dtype=float)
    raw_policy = generate_openflow_wcmp_rules(G, edge_costs, strategy)
    ACTIVE_POLICY_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_POLICY_PATH.write_text(json.dumps(raw_policy, indent=2), encoding="utf-8")
    translated = translate_wcmp_policy(raw_policy)
    return {"raw_policy": raw_policy, "translated_switches": list(translated["switches"].keys())}


def _dump_ovs_state(switch_name: str = "s3") -> dict:
    groups = subprocess.getoutput(f"ovs-ofctl -O OpenFlow13 dump-groups {switch_name}")
    flows = subprocess.getoutput(f"ovs-ofctl -O OpenFlow13 dump-flows {switch_name}")
    ports = subprocess.getoutput(f"ovs-ofctl -O OpenFlow13 dump-ports {switch_name}")
    return {"groups": groups, "flows": flows, "ports": ports}


def run_single_scenario(scenario: str, bw_mbps: float = 20.0, duration_s: int = 8, strategy: str = "Predictive + Spectral (Proposed)") -> dict:
    if not MININET_AVAILABLE:
        raise RuntimeError(
            "Mininet is not available in this Python environment. "
            "Run inside Ubuntu 22.04/24.04 or WSL2 (see sdn_emulation/README_WSL2.md)."
        )

    policy_info = export_python_policy_to_sdn(strategy)
    net = create_clos_network(bw_mbps=bw_mbps)
    report: dict = {
        "measurement_domain": "Mininet-OVS-OpenFlow13",
        "scenario": scenario,
        "bw_mbps": bw_mbps,
        "policy": strategy,
        "policy_switches": policy_info["translated_switches"],
        "timestamp": round(time.time(), 3),
    }

    try:
        net.start()
        time.sleep(2.0)

        if scenario == "basic_connectivity":
            loss = net.pingAll()
            report["pingall_loss_pct"] = loss
        elif scenario == "normal_traffic":
            report["traffic"] = run_traffic_profile_on_mininet(
                net, "h1", "h3", [TrafficPhase("normal", "tcp", 8.0, duration_s, 1)]
            )
        elif scenario in ("congestion", "congestion_reroute"):
            report["traffic"] = run_traffic_profile_on_mininet(
                net,
                "h1",
                "h3",
                [
                    TrafficPhase("elevated", "udp", bw_mbps * 0.7, duration_s, 2),
                    TrafficPhase("congestion", "udp", bw_mbps * 1.25, duration_s, 4),
                    TrafficPhase("recovery", "udp", bw_mbps * 0.4, duration_s, 1),
                ],
            )
        elif scenario == "spine_link_failure":
            t0 = time.perf_counter()
            net.configLinkStatus("s3", "s1", "down")
            time.sleep(1.5)
            ping_out = net.get("h1").cmd(f"ping -c 4 -W 1 {net.get('h3').IP()}")
            report["recovery_check"] = parse_ping_rtt(ping_out)
            report["elapsed_s"] = round(time.perf_counter() - t0, 3)
        elif scenario == "link_restoration":
            net.configLinkStatus("s3", "s1", "down")
            time.sleep(1.0)
            t0 = time.perf_counter()
            net.configLinkStatus("s3", "s1", "up")
            time.sleep(1.5)
            ping_out = net.get("h1").cmd(f"ping -c 4 -W 1 {net.get('h3').IP()}")
            report["restoration_check"] = parse_ping_rtt(ping_out)
            report["elapsed_s"] = round(time.perf_counter() - t0, 3)
        elif scenario == "host_isolation":
            net.configLinkStatus("s3", "s1", "down")
            net.configLinkStatus("s3", "s2", "down")
            time.sleep(1.0)
            ping_out = net.get("h1").cmd(f"ping -c 3 -W 1 {net.get('h3').IP()}")
            report["isolation_check"] = parse_ping_rtt(ping_out)

        report["ovs_s3"] = _dump_ovs_state("s3")
    finally:
        net.stop()

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Mininet/OVS/os-ken SDN validation scenarios.")
    parser.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    parser.add_argument("--bw-mbps", type=float, default=20.0)
    parser.add_argument("--duration", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--strategy", default="Predictive + Spectral (Proposed)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    to_run = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    all_results = []
    for rep in range(args.repeats):
        for sc in to_run:
            res = run_single_scenario(sc, bw_mbps=args.bw_mbps, duration_s=args.duration, strategy=args.strategy)
            res["repeat_idx"] = rep
            all_results.append(res)

    out_path = RESULTS_DIR / "sdn_experiment_results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"Saved SDN results to {out_path}")


if __name__ == "__main__":
    main()

"""Unit tests for environment-independent SDN emulation modules."""

import json
import unittest
import numpy as np

from src.routing import generate_openflow_wcmp_rules
from src.topology import build_dc_fabric
from sdn_emulation.clos_mininet_topo import MININET_AVAILABLE, load_topology_spec
from sdn_emulation.osken_wcmp_controller import OSKEN_AVAILABLE, ClosControllerLogic
from sdn_emulation.policy_adapter import PolicyValidationError, translate_wcmp_policy
from sdn_emulation.run_experiment import export_python_policy_to_sdn
from sdn_emulation.telemetry import PortSample, PortTelemetryTracker
from sdn_emulation.traffic_generator import (
    TrafficPhase,
    build_iperf3_client_cmd,
    parse_iperf3_json,
    parse_ping_rtt,
)


class TestSDNEmulationModules(unittest.TestCase):
    def test_topology_mapping_spec(self):
        spec = load_topology_spec()
        self.assertEqual(len(spec["switches"]), 4)
        self.assertEqual(len(spec["hosts"]), 4)
        self.assertEqual(len(spec["links"]), 8)

    def test_wcmp_policy_adapter_real_export_and_validation(self):
        G, _ = build_dc_fabric(preset="Pod-8H")
        costs = np.ones(G.number_of_edges(), dtype=float)
        for strat in ("Shortest-Path", "ECMP (5-Tuple Hash)", "Predictive + Spectral (Proposed)"):
            exported = generate_openflow_wcmp_rules(G, costs, strat)
            translated = translate_wcmp_policy(exported)
            self.assertEqual(translated["openflow_version"], "1.3")
            self.assertIn("s3", translated["switches"])
            self.assertIn("s4", translated["switches"])
            self.assertEqual(translated["switches"]["s3"].group_id, 100)
            self.assertEqual(translated["switches"]["s4"].group_id, 101)

        # Invalid version must raise PolicyValidationError
        bad = {"openflow_version": "1.0", "wcmp_groups": []}
        with self.assertRaises(PolicyValidationError):
            translate_wcmp_policy(bad)

        # Invalid weight must raise PolicyValidationError
        exported_bad = generate_openflow_wcmp_rules(G, costs, "ECMP (5-Tuple Hash)")
        exported_bad["wcmp_groups"][0]["buckets"][0]["weight"] = -5
        with self.assertRaises(PolicyValidationError):
            translate_wcmp_policy(exported_bad)

    def test_telemetry_rate_resets_reconnect_and_hysteresis(self):
        tracker = PortTelemetryTracker(capacity_mbps=20.0, congestion_threshold=0.80, min_congested_intervals=2)
        tracker.register_port(3, 1, "s3-s1", port_up=True)

        # Baseline sample
        tracker.update(3, 1, PortSample(timestamp=0.0, rx_bytes=0, tx_bytes=0, rx_packets=0, tx_packets=0))
        # 2 seconds at 18 Mbps => 18e6 * 2 / 8 = 4_500_000 bytes (90% of 20 Mbps)
        st1 = tracker.update(3, 1, PortSample(timestamp=2.0, rx_bytes=0, tx_bytes=4_500_000, rx_packets=0, tx_packets=3000))
        self.assertAlmostEqual(st1.tx_bps, 18_000_000.0, places=2)
        self.assertAlmostEqual(st1.utilisation, 0.90, places=4)
        self.assertFalse(st1.congested)  # hysteresis requires 2 intervals

        st2 = tracker.update(3, 1, PortSample(timestamp=4.0, rx_bytes=0, tx_bytes=9_000_000, rx_packets=0, tx_packets=6000))
        self.assertTrue(st2.congested)

        # Counter reset -> invalidated rate, no negative throughput
        st_reset = tracker.update(3, 1, PortSample(timestamp=6.0, rx_bytes=0, tx_bytes=100, rx_packets=0, tx_packets=1))
        self.assertIsNone(st_reset.tx_bps)
        self.assertTrue(st_reset.reconnected_reset)

        # Unavailable sample -> stale
        st_none = tracker.update(3, 1, None)
        self.assertTrue(st_none.stale)

        # Down port -> not congestion
        tracker.set_port_status(3, 1, False)
        self.assertFalse(tracker.ports[(3, 1)].congested)

    def test_controller_failure_recovery_partition_and_congestion_reroute(self):
        ctrl = ClosControllerLogic(bw_mbps=20.0, congestion_threshold=0.80)
        ctrl.telemetry.register_port(3, 1, "s3-s1", port_up=True)
        ctrl.telemetry.register_port(3, 2, "s3-s2", port_up=True)

        # Cut s3->s1 (dpid 3, port 1); traffic recovers via s2
        res_down = ctrl.handle_port_change(3, 1, port_up=False)
        self.assertTrue(res_down["reachable"])
        self.assertEqual(res_down["reason"], "via_s2")

        # Cut s3->s2 (dpid 3, port 2) as well -> host partition detected
        res_part = ctrl.handle_port_change(3, 2, port_up=False)
        self.assertFalse(res_part["reachable"])
        self.assertEqual(res_part["reason"], "partitioned_no_spine_path")

        # Restore both links
        ctrl.handle_port_change(3, 1, port_up=True)
        res_up = ctrl.handle_port_change(3, 2, port_up=True)
        self.assertTrue(res_up["reachable"])

        # Simulate sustained congestion on s3 port 1 while port 2 is healthy
        ctrl.telemetry.ports[(3, 1)].congested = True
        ctrl.telemetry.ports[(3, 1)].utilisation = 0.92
        ctrl.telemetry.ports[(3, 2)].congested = False
        reroute = ctrl.evaluate_congestion_reroute("s3")
        self.assertIsNotNone(reroute)
        self.assertEqual(reroute["new_weights"], {1: 15, 2: 85})

    def test_traffic_generator_parsers_and_policy_export(self):
        cmd = build_iperf3_client_cmd("10.0.2.1", TrafficPhase("congestion", "udp", 24.0, 8, 4))
        self.assertIn("-u -b 24.0M", cmd)

        udp_sample = json.dumps({"end": {"sum": {"bits_per_second": 19_200_000.0, "lost_percent": 4.5, "jitter_ms": 0.42, "packets": 1000, "lost_packets": 45}}})
        parsed = parse_iperf3_json(udp_sample, protocol="udp")
        self.assertAlmostEqual(parsed["delivered_mbps"], 19.2, places=3)
        self.assertAlmostEqual(parsed["loss_pct"], 4.5, places=3)

        rtt = parse_ping_rtt("3 packets transmitted, 3 received, 0% packet loss\nrtt min/avg/max/mdev = 1.8/2.1/2.5/0.3 ms")
        self.assertEqual(rtt["packet_loss_pct"], 0.0)
        self.assertAlmostEqual(rtt["rtt_avg_ms"], 2.1, places=3)

        exported = export_python_policy_to_sdn("Predictive + Spectral (Proposed)")
        self.assertEqual(exported["translated_switches"], ["s3", "s4"])

    @unittest.skipUnless(MININET_AVAILABLE and OSKEN_AVAILABLE, "Requires Ubuntu/WSL2 with Mininet, OVS, and os-ken")
    def test_live_mininet_environment_available(self):  # pragma: no cover
        self.assertTrue(MININET_AVAILABLE)
        self.assertTrue(OSKEN_AVAILABLE)


if __name__ == "__main__":
    unittest.main()

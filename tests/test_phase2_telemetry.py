import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.link_telemetry import LinkTelemetry, TelemetryConfig
from src.routing import compute_link_qos, route_od_with_strategy
from src.sim_engine import (
    init_experiment_state,
    inject_explicit_capacity_reduction,
    inject_link_failure,
    inject_silent_degradation,
    step_experiment,
)
from src.telemetry_experiments import run_single_telemetry_experiment
from src.topology import build_dc_fabric, generate_od_traffic_matrix, precompute_shortest_paths


class TestPhase2TelemetryAndDegradation(unittest.TestCase):
    def test_01_ewma_initialisation(self):
        tel = LinkTelemetry(2)
        self.assertEqual(tel.states, ["insufficient_telemetry", "insufficient_telemetry"])
        tel.update(
            active_mask=np.array([True, True]),
            measured_util_ratio=np.array([0.4, 0.4]),
            measured_throughput_gbps=np.array([40.0, 40.0]),
            link_latency_ms=np.array([1.1, 0.12]),
            base_delays_ms=np.array([0.1, 0.1]),
            queueing_delay_ms=np.array([0.5, 0.0]),
            packet_loss_rate=np.array([0.02, 0.0]),
        )
        # First valid observation initializes EWMA directly to measurement (no zero-dilution)
        self.assertAlmostEqual(tel.ewma_excess_delay_ms[0], 1.0)
        self.assertAlmostEqual(tel.ewma_loss_rate[0], 0.02)
        self.assertEqual(tel.states[0], "insufficient_telemetry")

    def test_02_ewma_numerical_correctness(self):
        cfg = TelemetryConfig(beta_delay=0.5, beta_loss=0.4)
        tel = LinkTelemetry(1, config=cfg)
        for lat, loss in [(1.1, 0.1), (3.1, 0.2)]:
            tel.update(
                np.array([True]), np.array([0.3]), np.array([30.0]),
                np.array([lat]), np.array([0.1]), np.array([0.0]), np.array([loss]),
            )
        # Step 1: excess=1.0, loss=0.1. Step 2: 0.5*3.0 + 0.5*1.0 = 2.0; 0.4*0.2 + 0.6*0.1 = 0.14
        self.assertAlmostEqual(tel.ewma_excess_delay_ms[0], 2.0)
        self.assertAlmostEqual(tel.ewma_loss_rate[0], 0.14)

    def test_03_missing_telemetry_handling(self):
        tel = LinkTelemetry(1)
        tel.update(np.array([True]), np.array([0.3]), np.array([30.0]), np.array([1.1]), np.array([0.1]), np.array([0.0]), np.array([0.05]))
        tel.update(np.array([True]), np.array([np.nan]), np.array([30.0]), np.array([np.inf]), np.array([0.1]), np.array([0.0]), np.array([0.0]))
        self.assertFalse(tel.last_sample_valid[0])
        self.assertEqual(tel.sample_count[0], 1)
        self.assertAlmostEqual(tel.ewma_excess_delay_ms[0], 1.0)

    def test_04_telemetry_reset(self):
        tel = LinkTelemetry(2)
        tel.update(np.array([True, True]), np.array([0.4, 0.4]), np.array([40.0, 40.0]), np.array([2.0, 0.12]), np.array([0.1, 0.1]), np.array([0.5, 0.0]), np.array([0.05, 0.0]))
        tel.reset()
        self.assertEqual(int(tel.sample_count.sum()), 0)
        self.assertTrue(np.isnan(tel.ewma_excess_delay_ms[0]))
        self.assertEqual(tel.states, ["insufficient_telemetry", "insufficient_telemetry"])

    def test_05_physical_link_failure_detection(self):
        tel = LinkTelemetry(1)
        states = tel.update(np.array([False]), np.array([0.0]), np.array([0.0]), np.array([12.0]), np.array([0.1]), np.array([0.0]), np.array([1.0]))
        self.assertEqual(states[0], "physically_failed")

    def test_06_explicit_capacity_reduction(self):
        state = init_experiment_state("Synthetic Clos Traffic (Controlled Experiments)", "Pod-8H", "Uniform", 0.55, 0.30, 0.20, 3, 100.0)
        inject_explicit_capacity_reduction(state, "TOR-0|SPN-0", scale=0.30)
        self.assertAlmostEqual(state["G"]["TOR-0"]["SPN-0"]["capacity"], 30.0)
        # Hidden true_cap_scale remains 1.0 (this is explicit, not silent)
        self.assertTrue(np.allclose(state["true_cap_scale"], 1.0))

    def test_07_silent_degradation_detection(self):
        res = run_single_telemetry_experiment("Silent", scenario="Uniform", steps=18, intensity=1.2, fault_step=4, fault_kind="silent", severity_scale=0.15)
        self.assertGreater(res["recall"], 0.5)
        self.assertIsNotNone(res["detection_delay_steps"])

    def test_08_normal_burst_not_misclassified_as_silent_degradation(self):
        res = run_single_telemetry_experiment("Burst", scenario="Uniform", steps=18, intensity=1.0, fault_step=5, fault_kind="burst")
        self.assertEqual(res["fpr"], 0.0)

    def test_09_detection_persistence_requirements(self):
        cfg = TelemetryConfig(min_samples=2, consec_trigger=2)
        tel = LinkTelemetry(1, config=cfg)
        # Step 1: healthy baseline
        tel.update(np.array([True]), np.array([0.3]), np.array([30.0]), np.array([0.15]), np.array([0.1]), np.array([0.0]), np.array([0.0]))
        # Step 2: 1st abnormal sample -> streak=1 < consec_trigger(2) -> NOT yet silent degradation
        st2 = tel.update(np.array([True]), np.array([0.3]), np.array([30.0]), np.array([3.5]), np.array([0.1]), np.array([1.2]), np.array([0.05]))
        self.assertNotEqual(st2[0], "suspected_silent_degradation")
        # Step 3: 2nd consecutive abnormal sample -> triggers!
        st3 = tel.update(np.array([True]), np.array([0.3]), np.array([30.0]), np.array([3.5]), np.array([0.1]), np.array([1.2]), np.array([0.05]))
        self.assertEqual(st3[0], "suspected_silent_degradation")

    def test_10_hysteresis_and_recovery(self):
        cfg = TelemetryConfig(min_samples=2, consec_trigger=2, consec_recover=2, beta_delay=1.0, beta_loss=1.0)
        tel = LinkTelemetry(1, config=cfg)
        for _ in range(3):
            tel.update(np.array([True]), np.array([0.3]), np.array([30.0]), np.array([3.5]), np.array([0.1]), np.array([1.2]), np.array([0.05]))
        self.assertEqual(tel.states[0], "suspected_silent_degradation")
        # 1 healthy sample -> hysteresis keeps alert active
        st_rec1 = tel.update(np.array([True]), np.array([0.3]), np.array([30.0]), np.array([0.14]), np.array([0.1]), np.array([0.0]), np.array([0.0]))
        self.assertEqual(st_rec1[0], "suspected_silent_degradation")
        # 2nd consecutive healthy sample -> recovers to healthy
        st_rec2 = tel.update(np.array([True]), np.array([0.3]), np.array([30.0]), np.array([0.14]), np.array([0.1]), np.array([0.0]), np.array([0.0]))
        self.assertEqual(st_rec2[0], "healthy")

    def test_11_no_ground_truth_leakage_into_detection(self):
        import inspect
        import src.link_telemetry as lt
        src_txt = inspect.getsource(lt.LinkTelemetry)
        self.assertNotIn("true_cap_scale", src_txt)

    def test_12_no_ground_truth_leakage_into_routing_costs(self):
        G, hosts = build_dc_fabric(preset="Pod-8H")
        p_cache = precompute_shortest_paths(G, hosts)
        T = generate_od_traffic_matrix(hosts, scenario="Uniform", timesteps=5, seed=42)
        n_e = G.number_of_edges()
        zeros = np.zeros(n_e, dtype=np.float32)
        scale_bad = np.ones(n_e, dtype=np.float64) * 0.2
        r1 = route_od_with_strategy(G, hosts, T[2], "Predictive + Spectral (Proposed)", zeros, zeros, path_cache=p_cache)
        r2 = route_od_with_strategy(G, hosts, T[2], "Predictive + Spectral (Proposed)", zeros, zeros, path_cache=p_cache, physical_cap_scale=scale_bad)
        # Without observable telemetry penalties, edge_costs & loads MUST be identical regardless of hidden scale
        self.assertTrue(np.allclose(r1["edge_costs"], r2["edge_costs"]))
        self.assertTrue(np.allclose(r1["loads"], r2["loads"]))

    def test_13_congestion_penalty_integration(self):
        G, hosts = build_dc_fabric(preset="Pod-8H")
        edges = list(G.edges(data=True))
        e2i = {(u, v): i for i, (u, v, _) in enumerate(edges)}
        p_cache = precompute_shortest_paths(G, hosts)
        od = np.zeros((len(hosts), len(hosts)), dtype=np.float32)
        od[0, 7] = 40.0
        zeros = np.zeros(len(edges), dtype=np.float32)
        pen = np.zeros(len(edges), dtype=np.float64)
        pen[e2i[("TOR-0", "SPN-0")]] = 20.0
        res = route_od_with_strategy(G, hosts, od, "Predictive + Spectral (Proposed)", zeros, zeros, path_cache=p_cache, telemetry_penalties=pen)
        self.assertGreater(res["loads"][e2i[("TOR-0", "SPN-1")]], res["loads"][e2i[("TOR-0", "SPN-0")]])

    def test_14_failed_link_exclusion_remains_correct(self):
        state = init_experiment_state("Synthetic Clos Traffic (Controlled Experiments)", "Pod-8H", "Uniform", 0.55, 0.30, 0.20, 3, 100.0)
        inject_link_failure(state, "TOR-0|SPN-0")
        e2i = {(u, v): i for i, (u, v, _) in enumerate(state["edges"])}
        self.assertEqual(state["link_telemetry"].states[e2i[("TOR-0", "SPN-0")]], "physically_failed")
        self.assertEqual(state["latest_frame"]["res_prop"]["loads"][e2i[("TOR-0", "SPN-0")]], 0.0)

    def test_15_deterministic_repeated_experiments(self):
        r1 = run_single_telemetry_experiment("Det", scenario="Uniform", steps=14, fault_step=4, fault_kind="silent", severity_scale=0.2)
        r2 = run_single_telemetry_experiment("Det", scenario="Uniform", steps=14, fault_step=4, fault_kind="silent", severity_scale=0.2)
        self.assertEqual(r1, r2)

    def test_16_observable_util_uses_nominal_capacity_only(self):
        qos = compute_link_qos(
            loads=np.array([60.0]), capacities=np.array([100.0]), base_delays=np.array([0.1]),
            physical_cap_scale=np.array([0.25]),
        )
        # Observable port-counter util is 60/100 = 60%, while physical delay/drops reflect 60/25 = 240%
        self.assertAlmostEqual(qos["util_pct"][0], 60.0)
        self.assertGreater(qos["link_delays_ms"][0], 1.0)
        self.assertGreater(qos["drop_rate_pct"], 0.0)

    def test_17_existing_od_matrix_simulation_regression(self):
        state = init_experiment_state("Synthetic Clos Traffic (Controlled Experiments)", "Pod-8H", "Bursty", 0.55, 0.30, 0.20, 3, 100.0)
        step_experiment(state, num_steps=6)
        self.assertEqual(len(state["history"]["steps"]), 6)
        self.assertEqual(int(state["link_telemetry"].sample_count[0]), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

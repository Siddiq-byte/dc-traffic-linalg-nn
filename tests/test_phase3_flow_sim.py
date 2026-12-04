import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.flow_sim import (
    DEFAULT_SLA_TARGETS,
    FlowItem,
    FlowSimulator,
    compare_od_vs_flow_level,
    jain_fairness_index,
    od_matrix_to_flow_arrivals,
    priority_from_pred_class,
)
from src.sim_engine import init_experiment_state, step_experiment
from src.topology import build_dc_fabric, generate_od_traffic_matrix


class TestPhase3FlowSimulation(unittest.TestCase):
    def setUp(self):
        self.G, self.hosts = build_dc_fabric(preset="Pod-8H")

    def test_01_flow_creation_and_validation(self):
        f = FlowItem("f1", "H-0", "H-7", 10.0, 0, 2, 2, "Voice", "Voice", 1)
        self.assertEqual(f.flow_id, "f1")
        with self.assertRaises(ValueError):
            FlowItem("f2", "H-0", "H-0", 10.0, 0, 2, 2, "Voice", "Voice", 1)
        with self.assertRaises(ValueError):
            FlowItem("f3", "H-0", "H-7", -5.0, 0, 2, 2, "Voice", "Voice", 1)

    def test_02_flow_id_uniqueness(self):
        T = generate_od_traffic_matrix(self.hosts, scenario="Uniform", timesteps=4, seed=42)
        all_ids = []
        for t in range(4):
            arr = od_matrix_to_flow_arrivals(T[t], self.hosts, t, seed=42, flows_per_pair=2)
            all_ids.extend(f.flow_id for f in arr)
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_03_flow_arrival_and_expiry(self):
        sim = FlowSimulator(self.G, self.hosts)
        f = FlowItem("f1", "H-0", "H-7", 20.0, 0, 1, 1, "Web", "Web", 3)
        rec0 = sim.step([f])
        self.assertEqual(rec0["active_flows"], 1)
        rec1 = sim.step([])
        self.assertEqual(rec1["active_flows"], 0)
        self.assertEqual(f.flow_status, "expired")

    def test_04_persistent_lifetimes_across_intervals(self):
        sim = FlowSimulator(self.G, self.hosts)
        f = FlowItem("f_long", "H-0", "H-7", 25.0, 0, 3, 3, "Video", "Video", 2)
        sim.step([f])
        r1 = sim.step([])
        self.assertEqual(r1["active_flows"], 1)
        self.assertEqual(f.remaining_duration, 2)
        r2 = sim.step([])
        self.assertEqual(r2["active_flows"], 1)
        self.assertEqual(f.remaining_duration, 1)
        r3 = sim.step([])
        self.assertEqual(r3["active_flows"], 0)

    def test_05_resource_release_on_expiry(self):
        sim = FlowSimulator(self.G, self.hosts)
        f = FlowItem("f_rel", "H-0", "H-7", 30.0, 0, 1, 1, "Bulk", "Bulk", 4)
        r0 = sim.step([f])
        self.assertGreater(float(np.sum(r0["loads"])), 0.0)
        r1 = sim.step([])
        self.assertEqual(float(np.sum(r1["loads"])), 0.0)

    def test_06_od_to_flow_traffic_conservation(self):
        T = generate_od_traffic_matrix(self.hosts, scenario="Bursty", timesteps=3, seed=7)
        arr = od_matrix_to_flow_arrivals(T[1], self.hosts, 1, seed=7, flows_per_pair=3)
        by_pair = {}
        for f in arr:
            by_pair[(f.src, f.dst)] = by_pair.get((f.src, f.dst), 0.0) + f.demand_gbps
        for i, src in enumerate(self.hosts):
            for j, dst in enumerate(self.hosts):
                if i == j:
                    continue
                self.assertAlmostEqual(by_pair.get((src, dst), 0.0), float(T[1, i, j]), places=5)

    def test_07_deterministic_generation(self):
        T = generate_od_traffic_matrix(self.hosts, scenario="Uniform", timesteps=2, seed=11)
        a1 = od_matrix_to_flow_arrivals(T[0], self.hosts, 0, seed=11, flows_per_pair=2)
        a2 = od_matrix_to_flow_arrivals(T[0], self.hosts, 0, seed=11, flows_per_pair=2)
        self.assertEqual([(f.flow_id, f.demand_gbps, f.true_class, f.pred_class) for f in a1],
                         [(f.flow_id, f.demand_gbps, f.true_class, f.pred_class) for f in a2])

    def test_08_true_class_pred_class_separation(self):
        T = generate_od_traffic_matrix(self.hosts, scenario="Uniform", timesteps=2, seed=9)
        arr_unk = od_matrix_to_flow_arrivals(T[0], self.hosts, 0, seed=9, prediction_available=False)
        self.assertTrue(all(f.pred_class == "Unknown" for f in arr_unk))
        self.assertTrue(any(f.true_class != "Unknown" for f in arr_unk))

    def test_09_priority_based_only_on_predicted_class(self):
        f_mis = FlowItem("fm", "H-0", "H-7", 10.0, 0, 1, 1, "Voice", "Bulk", priority_from_pred_class("Bulk"))
        self.assertEqual(f_mis.priority, 4)

    def test_10_capacity_constrained_flow_admission(self):
        sim = FlowSimulator(self.G, self.hosts, overload_policy="reject")
        # f1 (H-0->H-7) uses SPN-0, f2 (H-1->H-6) uses SPN-1; f3 (H-0->H-5) exceeds H-0->TOR-0 100G cap -> rejected
        f1 = FlowItem("f1", "H-0", "H-7", 70.0, 0, 2, 2, "Voice", "Voice", 1)
        f2 = FlowItem("f2", "H-1", "H-6", 70.0, 0, 2, 2, "Video", "Video", 2)
        f3 = FlowItem("f3", "H-0", "H-5", 70.0, 0, 2, 2, "Bulk", "Bulk", 4)
        rec = sim.step([f1, f2, f3])
        self.assertEqual(rec["accepted_flows"], 2)
        self.assertEqual(rec["rejected_flows"], 1)
        self.assertEqual(f3.flow_status, "rejected")

    def test_11_unreachable_flow_handling(self):
        self.G["H-0"]["TOR-0"]["active"] = False
        self.G["TOR-0"]["H-0"]["active"] = False
        sim = FlowSimulator(self.G, self.hosts)
        f = FlowItem("fu", "H-0", "H-7", 15.0, 0, 2, 2, "Web", "Web", 3)
        rec = sim.step([f])
        self.assertEqual(rec["unreachable_flows"], 1)
        self.assertEqual(f.flow_status, "unreachable")
        self.assertEqual(rec["delivered_gbps"], 0.0)

    def test_12_failed_link_rerouting(self):
        sim = FlowSimulator(self.G, self.hosts)
        f = FlowItem("fr", "H-0", "H-7", 30.0, 0, 3, 3, "Voice", "Voice", 1)
        sim.step([f])
        used_spn = "SPN-0" if "SPN-0" in f.active_path else "SPN-1"
        other_spn = "SPN-1" if used_spn == "SPN-0" else "SPN-0"
        self.G["TOR-0"][used_spn]["active"] = False
        self.G[used_spn]["TOR-0"]["active"] = False
        rec = sim.step([])
        self.assertEqual(rec["rerouted_flows"], 1)
        self.assertEqual(f.flow_status, "rerouted")
        self.assertIn(other_spn, f.active_path)

    def test_13_and_14_correct_load_removal_and_no_double_counting(self):
        sim = FlowSimulator(self.G, self.hosts)
        f = FlowItem("fnodup", "H-0", "H-7", 25.0, 0, 3, 3, "Web", "Web", 3)
        sim.step([f])
        used_spn = "SPN-0" if "SPN-0" in f.active_path else "SPN-1"
        self.G["TOR-0"][used_spn]["active"] = False
        self.G[used_spn]["TOR-0"]["active"] = False
        rec = sim.step([])
        self.assertEqual(rec["loads"][sim.edge_to_idx[("TOR-0", used_spn)]], 0.0)
        # Total load across 4 hops of a 25 Gbps flow must equal 4 * 25 = 100 Gbps
        self.assertAlmostEqual(float(np.sum(rec["loads"])), 100.0)

    def test_15_queueing_and_loss_numerical_validity(self):
        sim = FlowSimulator(self.G, self.hosts, overload_policy="drop")
        f = FlowItem("fov", "H-0", "H-7", 150.0, 0, 1, 1, "Bulk", "Bulk", 4)
        rec = sim.step([f])
        self.assertTrue(np.isfinite(rec["mean_latency_ms"]))
        self.assertGreater(rec["drop_rate_pct"], 0.0)

    def test_16_sla_classification(self):
        sim = FlowSimulator(self.G, self.hosts, sla_targets=DEFAULT_SLA_TARGETS)
        f = FlowItem("fsla", "H-0", "H-7", 150.0, 0, 1, 1, "Voice", "Voice", 1)
        rec = sim.step([f])
        self.assertLess(rec["sla_compliance_pct"], 100.0)

    def test_17_jains_fairness_bounds_and_all_zero(self):
        self.assertEqual(jain_fairness_index([0.0, 0.0, 0.0]), 0.0)
        self.assertAlmostEqual(jain_fairness_index([10.0, 10.0, 10.0]), 1.0)
        j = jain_fairness_index([10.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(j, 0.25)

    def test_18_aggregate_per_flow_metric_consistency(self):
        sim = FlowSimulator(self.G, self.hosts)
        f1 = FlowItem("fc1", "H-0", "H-7", 20.0, 0, 1, 1, "Voice", "Voice", 1)
        f2 = FlowItem("fc2", "H-1", "H-6", 30.0, 0, 1, 1, "Bulk", "Bulk", 4)
        rec = sim.step([f1, f2])
        self.assertAlmostEqual(rec["delivered_gbps"], f1.delivered_throughput + f2.delivered_throughput, places=5)

    def test_19_od_matrix_regression_and_comparison(self):
        cmp_res = compare_od_vs_flow_level(scenario="Uniform", timesteps=8, seed=42, fault_step=None, default_duration=1)
        self.assertGreater(cmp_res["od_matrix"]["throughput_gbps_mean"], 0.0)
        self.assertGreater(cmp_res["flow_level"]["delivered_gbps_mean"], 0.0)

    def test_20_flow_level_repeatability(self):
        c1 = compare_od_vs_flow_level(scenario="Uniform", timesteps=6, seed=99, fault_step=3)
        c2 = compare_od_vs_flow_level(scenario="Uniform", timesteps=6, seed=99, fault_step=3)
        self.assertEqual(c1["flow_level"]["delivered_gbps_mean"], c2["flow_level"]["delivered_gbps_mean"])
        self.assertEqual(c1["flow_level"]["flow_jain_fairness"], c2["flow_level"]["flow_jain_fairness"])

    def test_21_integration_with_sim_engine_and_telemetry(self):
        state = init_experiment_state(
            "Synthetic Clos Traffic (Controlled Experiments)", "Pod-8H", "Uniform",
            0.55, 0.30, 0.20, 3, 100.0, sim_mode="flow_level",
        )
        step_experiment(state, num_steps=4)
        self.assertEqual(state["sim_mode"], "flow_level")
        self.assertEqual(len(state["history"]["steps"]), 4)
        self.assertGreater(int(state["flow_sim"].telemetry.sample_count[0]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

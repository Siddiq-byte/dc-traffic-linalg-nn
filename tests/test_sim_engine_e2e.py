import unittest
import numpy as np

from src.sim_engine import (
    compute_contextual_math,
    export_openflow_rules,
    init_experiment_state,
    inject_link_failure,
    restore_link,
    step_experiment,
)


class TestSimEngineE2E(unittest.TestCase):
    def test_a_b_c_d_f_synthetic_lifecycle(self):
        # Test A: Normal operation
        state = init_experiment_state(
            dataset_source="Synthetic Clos Traffic (Controlled Experiments)",
            topology_preset="Pod-8H",
            scenario="Normal",
            alpha=0.55,
            beta=0.30,
            gamma=0.20,
            svd_rank=3,
            link_cap_gbps=100.0,
        )
        self.assertEqual(state["status"], "ready")
        self.assertEqual(len(state["history"]["steps"]), 0)

        step_experiment(state, num_steps=5)
        self.assertEqual(len(state["history"]["steps"]), 5)
        self.assertIsNotNone(state["latest_frame"])

        # Test B: Physical link failure mutates actual NetworkX graph
        target_link = "TOR-0|SPN-0"
        inject_link_failure(state, target_link)
        self.assertIn(target_link, state["failed_links"])
        self.assertFalse(state["G"]["TOR-0"]["SPN-0"]["active"])
        self.assertTrue(any(e["type"] == "LINK_FAILURE_INJECTED" for e in state["event_log"]))

        # Test C: Link restoration reinstates availability
        restore_link(state, target_link)
        self.assertNotIn(target_link, state["failed_links"])
        self.assertTrue(state["G"]["TOR-0"]["SPN-0"]["active"])
        self.assertTrue(any(e["type"] == "LINK_RESTORED" for e in state["event_log"]))

        # Test D: Congestion disturbance
        state["traffic_modifiers"]["intensity"] = 1.6
        state["traffic_modifiers"]["incast_tor"] = "TOR-1"
        step_experiment(state, num_steps=3)
        self.assertEqual(len(state["history"]["steps"]), 10)

        # Test F: Mathematical analysis (symmetry, row-sum, SVD)
        m_ctx = compute_contextual_math(state)
        L = m_ctx["laplacian"]["laplacian"]
        self.assertLess(float(np.max(np.abs(L - L.T))), 1e-10)
        self.assertLess(float(np.max(np.abs(L.sum(axis=1)))), 1e-10)
        self.assertGreater(m_ctx["svd"]["top_k_energy_pct"], 0.0)

        # OpenFlow export preserved
        rules = export_openflow_rules(state)
        self.assertIn("wcmp_groups", rules)

    def test_e_alibaba_pretrained_inference(self):
        state = init_experiment_state(
            dataset_source="Alibaba Cluster Trace GPU v2026 (Real Server RX/TX)",
            topology_preset="Pod-8H",
            scenario="Link Failure",
            alpha=0.55,
            beta=0.30,
            gamma=0.20,
            svd_rank=3,
            link_cap_gbps=100.0,
        )
        self.assertTrue(state["is_alibaba"])
        self.assertIn("Pretrained", state["model_info"]["status"])
        step_experiment(state, num_steps=4)
        self.assertEqual(len(state["history"]["steps"]), 4)


if __name__ == "__main__":
    unittest.main()

"""Phase 6 acceptance & integration tests for UI helpers, telemetry, Phase 4 & SDN loading."""

import json
import tempfile
import unittest
from pathlib import Path

from src.sim_engine import (
    compute_contextual_math,
    export_openflow_rules,
    init_experiment_state,
    inject_explicit_capacity_reduction,
    inject_link_failure,
    inject_silent_degradation,
    restore_link,
    restore_silent_degradation,
    step_experiment,
)
from src.ui_integration import (
    extract_observable_link_telemetry,
    get_sdn_validation_status,
    load_phase4_research_results,
    run_flow_level_experiment,
)


class TestPhase6UIIntegration(unittest.TestCase):
    def test_od_matrix_lifecycle_faults_and_math(self):
        state = init_experiment_state(
            dataset_source="Synthetic Clos Traffic (Controlled Experiments)",
            topology_preset="Pod-8H",
            scenario="Bursty",
            alpha=0.55,
            beta=0.30,
            gamma=0.20,
            svd_rank=3,
        )
        step_experiment(state, num_steps=5)
        self.assertEqual(state["current_step"], 5)
        self.assertIsNotNone(state["latest_frame"])
        self.assertIsNotNone(state["latest_decision"])

        cable = "TOR-0|SPN-0"
        inject_link_failure(state, cable)
        self.assertIn(cable, state["failed_links"])
        tel_fail = extract_observable_link_telemetry(state, cable)
        self.assertEqual(tel_fail["health_classification"], "Physical Failure")

        restore_link(state, cable)
        self.assertNotIn(cable, state["failed_links"])

        inject_silent_degradation(state, cable, true_cap_scale=0.25)
        tel_deg = extract_observable_link_telemetry(state, cable)
        self.assertNotIn("true_cap_scale", tel_deg)
        self.assertEqual(tel_deg["observable_effective_cap_gbps"], 100.0)
        restore_silent_degradation(state, cable)

        inject_explicit_capacity_reduction(state, cable, scale=0.40)
        tel_cap = extract_observable_link_telemetry(state, cable)
        self.assertEqual(tel_cap["health_classification"], "Explicit Cap Reduction")
        self.assertEqual(tel_cap["observable_effective_cap_gbps"], 40.0)

        math_ctx = compute_contextual_math(state)
        self.assertIn("laplacian", math_ctx)
        self.assertIn("svd", math_ctx)
        of_rules = export_openflow_rules(state)
        self.assertEqual(of_rules["openflow_version"], "1.3")

    def test_flow_level_mode_and_class_separation(self):
        res = run_flow_level_experiment(topology_preset="Pod-8H", scenario="Bursty", timesteps=8, seed=42)
        self.assertIn("delivered_gbps_mean", res["summary"])
        self.assertIn("flow_jain_fairness", res["summary"])
        self.assertGreater(len(res["operational_flows"]), 0)
        for row in res["operational_flows"]:
            self.assertNotIn("true_class", row)
            self.assertNotIn("true_class_eval_only", row)
            self.assertIn("predicted_class", row)
        for row in res["evaluation_flows"]:
            self.assertIn("true_class_eval_only", row)

    def test_phase4_research_loading_and_missing_handling(self):
        p4 = load_phase4_research_results()
        self.assertTrue(p4["available"])
        self.assertIn("forecasting", p4["data"])
        self.assertIn("ablation", p4["data"])

        with tempfile.TemporaryDirectory() as tmp:
            p4_missing = load_phase4_research_results(Path(tmp))
            self.assertFalse(p4_missing["available"])
            self.assertEqual(len(p4_missing["missing"]), 7)

    def test_mininet_unavailable_and_recorded_result_loading(self):
        st = get_sdn_validation_status()
        self.assertEqual(st["openflow_version"], "1.3")
        self.assertIn("live_status", st)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            (tpath / "results").mkdir()
            (tpath / "results" / "sdn_experiment_results.json").write_text(
                json.dumps([{"scenario": "basic_connectivity", "pingall_loss_pct": 0.0}]),
                encoding="utf-8",
            )
            st2 = get_sdn_validation_status(tpath)
            self.assertIsNotNone(st2["recorded_results"])
            self.assertEqual(st2["recorded_results"][0]["scenario"], "basic_connectivity")


if __name__ == "__main__":
    unittest.main()

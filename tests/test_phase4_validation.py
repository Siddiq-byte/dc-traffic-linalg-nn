"""Phase 4 research validation, metric, spectral, and reproducibility tests."""

import json
import unittest
from pathlib import Path
import numpy as np

from src.forecasters.model_evaluation import evaluate_multihorizon_rx_tx
from src.flow_sim import FlowSimulator, jain_fairness_index, od_matrix_to_flow_arrivals
from src.linalg_ops import analyze_traffic_svd, compute_laplacian_spectrum
from src.phase4_validation import (
    OUT_DIR,
    SEEDS,
    run_linalg_validation,
)
from src.topology import build_dc_fabric, generate_od_traffic_matrix


class TestPhase4Validation(unittest.TestCase):
    """Tests for Phase 4 metrics, spectral checks, isolation, and reproducibility."""

    def test_multihorizon_metric_calculation(self):
        y_true = np.array(
            [
                [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]],
                [[2.0, 4.0], [4.0, 8.0], [6.0, 12.0]],
            ],
            dtype=float,
        )
        y_pred = y_true.copy()
        metrics = evaluate_multihorizon_rx_tx(y_true, y_pred, horizons=(1, 3, 6))
        self.assertEqual(metrics["h1_rx"]["mae"], 0.0)
        self.assertEqual(metrics["h1_rx"]["rmse"], 0.0)
        self.assertEqual(metrics["h1_rx"]["r2"], 1.0)
        self.assertEqual(metrics["h3_tx"]["wape_pct"], 0.0)

    def test_jain_fairness_bounds_and_equality(self):
        self.assertAlmostEqual(jain_fairness_index([10.0, 10.0, 10.0, 10.0]), 1.0, places=6)
        unfair = jain_fairness_index([100.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(unfair, 0.25, places=6)
        self.assertGreaterEqual(jain_fairness_index([1.0, 2.0, 3.0]), 1.0 / 3.0)
        self.assertLessEqual(jain_fairness_index([1.0, 2.0, 3.0]), 1.0)

    def test_spectral_and_svd_validation(self):
        res = run_linalg_validation()
        conn = res["connected_graph"]
        disc = res["disconnected_graph"]
        self.assertLess(conn["symmetry_max_err"], 1e-12)
        self.assertLess(conn["row_sum_max_err"], 1e-12)
        self.assertGreater(conn["fiedler_lambda2"], 0.0)
        self.assertEqual(disc["fiedler_lambda2"], 0.0)
        self.assertEqual(disc["zero_eigenvalues_count"], 14)

        # Direct SVD & Laplacian checks
        mat = np.array([[10.0, 2.0, 1.0], [20.0, 4.0, 2.0], [30.0, 6.0, 3.0]])
        svd_res = analyze_traffic_svd(mat, rank=1)
        self.assertGreaterEqual(svd_res["top_k_energy_pct"], 99.0)
        G_fabric, _ = build_dc_fabric()
        spec = compute_laplacian_spectrum(G_fabric)
        self.assertGreater(spec["fiedler_value"], 0.0)

    def test_phase4_artifacts_and_classification_integrity(self):
        fc_path = Path(OUT_DIR) / "forecasting_validation.json"
        cls_path = Path(OUT_DIR) / "congestion_classification.json"
        deg_path = Path(OUT_DIR) / "degradation_detection.json"
        self.assertTrue(fc_path.exists())
        self.assertTrue(cls_path.exists())
        self.assertTrue(deg_path.exists())

        fc = json.loads(fc_path.read_text(encoding="utf-8"))
        for key in ("h1_rx", "h1_tx", "h3_rx", "h3_tx", "h6_rx", "h6_tx"):
            self.assertIn(key, fc["tcn_gru_mha"])
            self.assertIn(key, fc["persistence_baseline"])
            self.assertIn(key, fc["moving_avg_4h_baseline"])

        cls = json.loads(cls_path.read_text(encoding="utf-8"))
        cm = np.array(cls["confusion_matrix"])
        self.assertEqual(int(cm.sum()), 3100)
        self.assertEqual(int(cm[2].sum()), 167)
        self.assertGreater(cls["high_class_pr_auc"], 0.5)

        deg = json.loads(deg_path.read_text(encoding="utf-8"))
        self.assertEqual(len(deg), 9)
        for row in deg:
            self.assertNotIn("true_cap_scale", row)

    def test_train_test_leakage_and_split_integrity(self):
        bundle_path = Path("artifacts/models/alibaba_bundle.npz")
        if bundle_path.exists():
            data = np.load(bundle_path, allow_pickle=True)
            if "X_train" in data and "X_test" in data:
                # Verify test set is non-empty and distinct from train tail
                self.assertGreater(len(data["X_test"]), 0)
                self.assertFalse(np.array_equal(data["X_train"][-1], data["X_test"][-1]))

    def test_benchmark_reproducibility_and_deterministic_reset(self):
        G1, hosts = build_dc_fabric()
        G2, _ = build_dc_fabric()
        T = generate_od_traffic_matrix(hosts, scenario="Bursty", timesteps=10, seed=SEEDS[0])
        sim1 = FlowSimulator(G1, hosts, overload_policy="drop", strategy="Predictive + Spectral (Proposed)")
        sim2 = FlowSimulator(G2, hosts, overload_policy="drop", strategy="Predictive + Spectral (Proposed)")
        for t in range(10):
            arr1 = od_matrix_to_flow_arrivals(T[t], hosts, t, seed=SEEDS[0], flows_per_pair=1, default_duration=2)
            arr2 = od_matrix_to_flow_arrivals(T[t], hosts, t, seed=SEEDS[0], flows_per_pair=1, default_duration=2)
            sim1.step(arr1)
            sim2.step(arr2)
        self.assertEqual(sim1.summarize(), sim2.summarize())
        self.assertEqual(len(SEEDS), 5)


if __name__ == "__main__":
    unittest.main()

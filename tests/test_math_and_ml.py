import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.linalg_ops import analyze_traffic_svd, classify_congestion_states, compute_laplacian_spectrum
from src.models import PeakWeightedMSELoss, TrafficGRU, TrafficMLP, evaluate_predictions, make_window_dataset
from src.topology import build_dc_fabric, generate_od_traffic_matrix


class TestMathAndML(unittest.TestCase):
    def test_laplacian_matrices_and_fiedler_vector(self):
        G, _ = build_dc_fabric(preset="Pod-8H")
        spec = compute_laplacian_spectrum(G, weight_attr="residual_weight")
        A, D, L = spec["adjacency"], spec["degree"], spec["laplacian"]
        v2 = spec["fiedler_vector"]
        lam2 = spec["fiedler_value"]

        self.assertEqual(A.shape, (14, 14))
        self.assertEqual(D.shape, (14, 14))
        self.assertEqual(L.shape, (14, 14))
        self.assertTrue(np.allclose(L, D - A, atol=1e-12))
        self.assertTrue(np.allclose(L, L.T, atol=1e-12))
        self.assertTrue(np.allclose(L @ v2, lam2 * v2, atol=1e-10))
        self.assertAlmostEqual(float(np.linalg.norm(v2)), 1.0, places=6)

    def test_disconnected_graph_spectral_outputs(self):
        G, _ = build_dc_fabric(preset="Pod-8H")
        for u, v in list(G.edges()):
            if "H-0" in (u, v):
                G[u][v]["active"] = False
        spec = compute_laplacian_spectrum(G)
        self.assertEqual(spec["fiedler_value"], 0.0)
        self.assertEqual(len(spec["eigenvalues"]), 14)
        self.assertEqual(len(spec["fiedler_vector"]), 14)

    def test_svd_reconstruction_and_energy(self):
        _, hosts = build_dc_fabric(preset="Pod-8H")
        T = generate_od_traffic_matrix(hosts, scenario="Bursty", timesteps=80, seed=42)
        T_flat = T.reshape(T.shape[0], -1)
        full = analyze_traffic_svd(T_flat, rank=min(T_flat.shape))
        self.assertAlmostEqual(full["top_k_energy_pct"], 100.0, places=4)
        self.assertLess(full["recon_rmse"], 1e-6)

    def test_congestion_classification_and_confusion_counts(self):
        states = classify_congestion_states(
            np.array([20.0, 60.0, 85.0]), np.array([100.0, 100.0, 100.0])
        )
        self.assertEqual(states, ["Low", "Medium", "High"])

        yt = np.array([[10.0, 80.0], [90.0, 40.0]])
        yp = np.array([[10.0, 80.0], [70.0, 85.0]])
        ev = evaluate_predictions(yt, yp, congestion_threshold=75.0, pred_threshold=75.0, med_threshold=55.0)
        self.assertEqual(ev["tp"], 1)
        self.assertEqual(ev["fp"], 1)
        self.assertEqual(ev["fn"], 1)
        self.assertEqual(ev["tn"], 1)
        self.assertAlmostEqual(ev["f1"], 0.5, places=6)

    def test_peak_weighted_loss_and_models(self):
        loss_fn = PeakWeightedMSELoss(high_thresh=0.58, peak_weight=3.5, under_pred_mult=1.65)
        target = torch.tensor([[0.80]])
        l_under = float(loss_fn(torch.tensor([[0.70]]), target).item())
        l_over = float(loss_fn(torch.tensor([[0.90]]), target).item())
        self.assertAlmostEqual(l_under / l_over, 1.65, places=4)

        X = np.random.rand(16, 10, 8).astype(np.float32)
        gru = TrafficGRU(8)
        mlp = TrafficMLP(10, 8)
        self.assertEqual(gru(torch.from_numpy(X)).shape, (16, 8))
        self.assertEqual(mlp(torch.from_numpy(X)).shape, (16, 8))


if __name__ == "__main__":
    unittest.main(verbosity=2)

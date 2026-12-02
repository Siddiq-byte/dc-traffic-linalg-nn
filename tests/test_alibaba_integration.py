import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.alibaba_loader import is_alibaba_trace_available
from src.data.dataset_adapter import run_alibaba_forecast_and_svd
from src.data.preprocessing import GIBPS_TO_GBPS, preprocess_alibaba_traffic
from src.data.validation import validate_alibaba_dataframe, validate_preprocessed_series
from src.topology import build_dc_fabric, generate_od_traffic_matrix


class TestAlibabaIntegration(unittest.TestCase):
    def test_missing_directory_handled_gracefully(self):
        ok, msg = is_alibaba_trace_available(r"d:\V\dc-traffic-linalg-nn\nonexistent_dir")
        self.assertFalse(ok)
        self.assertIn("Missing directory", msg)

    def test_preprocessing_no_leakage_and_unit_conversion(self):
        rows = []
        for day in (109, 110):
            for hour in range(24):
                t = (day - 109) * 24 + hour
                # Make cluster A have small traffic in train (t < 38) and huge spike in test (t >= 38)
                val_a = 1.0 if t < 38 else 500.0
                val_b = 5.0
                rows.append({"server_id": "s1", "cluster_id": "cA", "asw_id": "a1", "rx_gibps_avg": val_a, "tx_gibps_avg": val_a, "day": day, "hour": hour})
                rows.append({"server_id": "s2", "cluster_id": "cB", "asw_id": "a2", "rx_gibps_avg": val_b, "tx_gibps_avg": val_b, "day": day, "hour": hour})
        df = pd.DataFrame(rows)
        val_raw = validate_alibaba_dataframe(df)
        self.assertTrue(val_raw["passed"])

        prep = preprocess_alibaba_traffic(df, aggregation="cluster_rx_tx", top_k_entities=1, train_ratio=0.80)
        val_prep = validate_preprocessed_series(prep)
        self.assertTrue(val_prep["passed"])
        # Top-1 entity must be cB (selected strictly on train window), NOT cA (which spiked in test)
        self.assertEqual(prep["feature_names"], ["cB_rx", "cB_tx"])
        # Train scale must equal 5.0 * GIBPS_TO_GBPS, unaffected by test spike
        self.assertAlmostEqual(prep["train_scale"], 5.0 * GIBPS_TO_GBPS, places=4)

    def test_synthetic_pipeline_preserved(self):
        G, hosts = build_dc_fabric(preset="Pod-8H")
        T = generate_od_traffic_matrix(hosts, scenario="Bursty", timesteps=40, seed=42)
        self.assertEqual(T.shape, (40, 8, 8))
        self.assertEqual(G.number_of_nodes(), 14)

    def test_real_alibaba_asw_aggregation(self):
        ok, _ = is_alibaba_trace_available()
        if not ok:
            self.skipTest("Local Alibaba trace not present")
        res = run_alibaba_forecast_and_svd(
            aggregation="asw_rx_tx",
            top_k_entities=15,
            lookback=12,
            epochs=10,
            svd_rank=3,
            seed=42,
        )
        self.assertTrue(res["raw_validation"]["passed"])
        self.assertTrue(res["prep_validation"]["passed"])
        self.assertEqual(res["prep_summary"]["num_timesteps"], 168)
        self.assertEqual(res["prep_summary"]["num_features"], 30)
        self.assertGreater(res["svd_train"]["top_k_energy_pct"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

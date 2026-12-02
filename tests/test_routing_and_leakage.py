import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.routing import ALL_STRATEGIES, generate_openflow_wcmp_rules, route_od_with_strategy
from src.topology import apply_scenario_impairments, build_dc_fabric, generate_od_traffic_matrix, od_matrix_to_edge_loads, precompute_shortest_paths


class TestRoutingAndSpectral(unittest.TestCase):
    def test_all_strategies_feasible_and_spectral_sensitivity_active(self):
        G, hosts = build_dc_fabric(preset="Pod-8H")
        apply_scenario_impairments(G, "Link Failure")
        p_cache = precompute_shortest_paths(G, hosts)
        T = generate_od_traffic_matrix(hosts, scenario="Link Failure", timesteps=20, seed=42)
        lagged = od_matrix_to_edge_loads(G, hosts, T[10], path_mode="ecmp_hash", path_cache=p_cache)
        pred = od_matrix_to_edge_loads(G, hosts, T[11], path_mode="ecmp_hash", path_cache=p_cache)

        results = {}
        for s in ALL_STRATEGIES:
            res = route_od_with_strategy(
                G, hosts, T[12], strategy=s, lagged_loads=lagged, predicted_loads=pred, path_cache=p_cache
            )
            results[s] = res
            self.assertTrue(np.all(np.isfinite(res["loads"])))
            self.assertGreaterEqual(res["fiedler_lambda2"], 0.0)

        # Proposed must reduce drop rate sharply vs Shortest-Path under Link Failure
        self.assertLess(
            results["Predictive + Spectral (Proposed)"]["drop_rate_pct"],
            results["Shortest-Path"]["drop_rate_pct"],
        )
        # Spectral-Only must differ from Load-Aware (HULA) due to Fiedler + spine spectral term
        self.assertFalse(
            np.allclose(
                results["Spectral-Only (Ablation)"]["edge_costs"],
                results["Load-Aware (HULA)"]["edge_costs"],
            )
        )

    def test_openflow_wcmp_export_structure(self):
        G, _ = build_dc_fabric(preset="Pod-8H")
        edge_costs = np.ones(G.number_of_edges(), dtype=np.float64)
        rules = generate_openflow_wcmp_rules(G, edge_costs, "Predictive + Spectral (Proposed)")
        self.assertEqual(rules["openflow_version"], "1.3")
        self.assertEqual(len(rules["wcmp_groups"]), 4)
        for grp in rules["wcmp_groups"]:
            self.assertEqual(grp["type"], "OFPGT_SELECT")
            self.assertEqual(len(grp["buckets"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

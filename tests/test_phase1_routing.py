import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.routing import (
    ALL_STRATEGIES,
    active_shortest_paths,
    build_active_graph_view,
    compute_projected_utilisation,
    residual_dijkstra_path,
    route_od_with_strategy,
    select_capacity_feasible_path,
)
from src.topology import build_dc_fabric, generate_od_traffic_matrix, precompute_shortest_paths


class TestPhase1FailureAndCapacityRouting(unittest.TestCase):
    def setUp(self):
        self.G, self.hosts = build_dc_fabric(preset="Pod-8H")
        self.edges = list(self.G.edges(data=True))
        self.edge_to_idx = {(u, v): i for i, (u, v, _) in enumerate(self.edges)}
        self.caps = np.array([float(d["capacity"]) for _, _, d in self.edges], dtype=np.float64)
        self.p_cache = precompute_shortest_paths(self.G, self.hosts)

    def test_01_normal_shortest_path_routing(self):
        G_act, down = build_active_graph_view(self.G)
        self.assertEqual(down, ())
        paths = active_shortest_paths(G_act, "H-0", "H-7")
        self.assertGreaterEqual(len(paths), 2)
        self.assertEqual(paths[0][0], "H-0")
        self.assertEqual(paths[0][-1], "H-7")

    def test_02_failed_link_exclusion(self):
        self.G["TOR-0"]["SPN-0"]["active"] = False
        self.G["SPN-0"]["TOR-0"]["active"] = False
        G_act, down = build_active_graph_view(self.G)
        self.assertIn(("TOR-0", "SPN-0"), down)
        self.assertFalse(G_act.has_edge("TOR-0", "SPN-0"))
        for p in active_shortest_paths(G_act, "H-0", "H-7"):
            pairs = list(zip(p[:-1], p[1:]))
            self.assertNotIn(("TOR-0", "SPN-0"), pairs)

    def test_03_alternative_path_selection_after_failure(self):
        self.G["TOR-0"]["SPN-0"]["active"] = False
        self.G["SPN-0"]["TOR-0"]["active"] = False
        od = np.zeros((len(self.hosts), len(self.hosts)), dtype=np.float32)
        od[0, 7] = 40.0
        zeros = np.zeros(len(self.edges), dtype=np.float32)
        res = route_od_with_strategy(
            self.G, self.hosts, od, "Shortest-Path", zeros, zeros, path_cache=self.p_cache
        )
        self.assertEqual(res["loads"][self.edge_to_idx[("TOR-0", "SPN-0")]], 0.0)
        self.assertAlmostEqual(res["loads"][self.edge_to_idx[("TOR-0", "SPN-1")]], 40.0)

    def test_04_multiple_simultaneous_link_failures(self):
        for tor in ("TOR-0", "TOR-1", "TOR-2"):
            self.G[tor]["SPN-0"]["active"] = False
            self.G["SPN-0"][tor]["active"] = False
        G_act, down = build_active_graph_view(self.G)
        self.assertEqual(len(down), 6)
        paths = active_shortest_paths(G_act, "H-0", "H-7")
        self.assertEqual(len(paths), 1)
        self.assertIn("SPN-1", paths[0])

    def test_05_link_restoration(self):
        self.G["TOR-0"]["SPN-0"]["active"] = False
        self.G["SPN-0"]["TOR-0"]["active"] = False
        G_act_down, _ = build_active_graph_view(self.G)
        self.assertEqual(len(active_shortest_paths(G_act_down, "H-0", "H-7")), 1)

        self.G["TOR-0"]["SPN-0"]["active"] = True
        self.G["SPN-0"]["TOR-0"]["active"] = True
        G_act_up, down = build_active_graph_view(self.G)
        self.assertEqual(down, ())
        self.assertEqual(len(active_shortest_paths(G_act_up, "H-0", "H-7")), 2)

    def test_06_unreachable_destination(self):
        self.G["H-0"]["TOR-0"]["active"] = False
        self.G["TOR-0"]["H-0"]["active"] = False
        od = np.zeros((len(self.hosts), len(self.hosts)), dtype=np.float32)
        od[0, 7] = 35.0
        zeros = np.zeros(len(self.edges), dtype=np.float32)
        res = route_od_with_strategy(
            self.G, self.hosts, od, "Predictive + Spectral (Proposed)", zeros, zeros, path_cache=self.p_cache
        )
        self.assertIn(("H-0", "H-7"), res["unreachable_pairs"])
        self.assertAlmostEqual(res["unreachable_demand_gbps"], 35.0)
        self.assertEqual(float(np.sum(res["loads"])), 0.0)

    def test_07_capacity_feasible_route_selection(self):
        loads = np.zeros(len(self.edges), dtype=np.float64)
        # Saturate SPN-0 uplink from TOR-0 so only SPN-1 is capacity-feasible
        loads[self.edge_to_idx[("TOR-0", "SPN-0")]] = 90.0
        G_act, _ = build_active_graph_view(self.G)
        sel = select_capacity_feasible_path(
            G_act, "H-0", "H-7", demand=25.0, current_loads=loads, capacities=self.caps, edge_to_idx=self.edge_to_idx
        )
        self.assertTrue(sel["feasible"])
        self.assertIn("SPN-1", sel["path"])
        self.assertLessEqual(sel["max_projected_util"], 1.0)

    def test_08_no_feasible_route(self):
        loads = np.zeros(len(self.edges), dtype=np.float64)
        loads[self.edge_to_idx[("TOR-0", "SPN-0")]] = 95.0
        loads[self.edge_to_idx[("TOR-0", "SPN-1")]] = 95.0
        G_act, _ = build_active_graph_view(self.G)
        sel = select_capacity_feasible_path(
            G_act, "H-0", "H-7", demand=20.0, current_loads=loads, capacities=self.caps, edge_to_idx=self.edge_to_idx
        )
        self.assertFalse(sel["feasible"])
        self.assertEqual(sel["status"], "no_feasible_path")
        self.assertIsNone(sel["path"])

        self.G["TOR-0"]["SPN-0"]["capacity"] = 10.0
        self.G["TOR-0"]["SPN-1"]["capacity"] = 10.0
        od = np.zeros((len(self.hosts), len(self.hosts)), dtype=np.float32)
        od[0, 7] = 20.0
        zeros = np.zeros(len(self.edges), dtype=np.float32)
        res = route_od_with_strategy(
            self.G, self.hosts, od, "Shortest-Path", zeros, zeros,
            path_cache=self.p_cache, enforce_capacity_strict=True,
        )
        self.assertAlmostEqual(res["blocked_demand_gbps"], 20.0)

    def test_09_deterministic_route_selection(self):
        T = generate_od_traffic_matrix(self.hosts, scenario="Bursty", timesteps=10, seed=42)
        zeros = np.zeros(len(self.edges), dtype=np.float32)
        r1 = route_od_with_strategy(self.G, self.hosts, T[5], "Predictive + Spectral (Proposed)", zeros, zeros, path_cache=self.p_cache)
        r2 = route_od_with_strategy(self.G, self.hosts, T[5], "Predictive + Spectral (Proposed)", zeros, zeros, path_cache=self.p_cache)
        self.assertTrue(np.allclose(r1["loads"], r2["loads"]))

    def test_10_edge_id_mapping_correctness(self):
        p = ["H-0", "TOR-0", "SPN-0", "TOR-3", "H-7"]
        proj = compute_projected_utilisation(p, 50.0, np.zeros(len(self.edges)), self.caps, self.edge_to_idx)
        self.assertEqual(len(proj), 4)
        for k in range(len(p) - 1):
            ei = self.edge_to_idx[(p[k], p[k + 1])]
            self.assertAlmostEqual(proj[ei], 50.0 / self.caps[ei])

    def test_11_ecmp_never_returns_failed_links(self):
        # Deliberately pass stale full-graph p_cache while cutting TOR-0|SPN-0 and TOR-0|SPN-1 partially
        self.G["TOR-0"]["SPN-0"]["active"] = False
        self.G["SPN-0"]["TOR-0"]["active"] = False
        od = np.ones((len(self.hosts), len(self.hosts)), dtype=np.float32) * 5.0
        np.fill_diagonal(od, 0.0)
        zeros = np.zeros(len(self.edges), dtype=np.float32)
        res = route_od_with_strategy(
            self.G, self.hosts, od, "ECMP (5-Tuple Hash)", zeros, zeros, path_cache=self.p_cache
        )
        self.assertEqual(res["loads"][self.edge_to_idx[("TOR-0", "SPN-0")]], 0.0)

    def test_12_existing_od_matrix_routing_regression(self):
        T = generate_od_traffic_matrix(self.hosts, scenario="Uniform", timesteps=5, seed=7)
        zeros = np.zeros(len(self.edges), dtype=np.float32)
        for strat in ALL_STRATEGIES:
            res = route_od_with_strategy(self.G, self.hosts, T[2], strat, zeros, zeros, path_cache=self.p_cache)
            self.assertGreater(res["throughput_gbps"], 0.0)
            self.assertEqual(res["unreachable_pairs"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

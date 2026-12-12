"""Проверки сборки городского входа и полного расчета."""

import contextlib
import copy
import csv
import io
import json
import math
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import networkx as nx

from src.build_model_input import (
    ROOT, bind_points, expand_periods, load_roads, resolve_point_edges,
    road_parameters, source_sha256, split_gateways, validate,
)
from src.model import Network, run
from src.transport_demand.build_periods import build_periods


class ModelInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "data/input/model_config.json").read_text(encoding="utf-8"))
        cls.data = json.loads((ROOT / "data/processed/model_input.json").read_text(encoding="utf-8"))

    def test_directional_tags_follow_osm_way_direction(self):
        tags = {"highway": "secondary", "reversed": "True", "oneway": "False",
                "maxspeed": "60", "maxspeed:forward": "50", "maxspeed:backward": "40",
                "lanes": "3", "lanes:forward": "2", "lanes:backward": "1"}
        backward = road_parameters(tags, self.config)
        self.assertEqual((backward["speed_kph"], backward["lanes_direction"]), (40, 1))
        tags["reversed"] = "False"
        forward = road_parameters(tags, self.config)
        self.assertEqual((forward["speed_kph"], forward["lanes_direction"]), (50, 2))

    def test_merged_tags_and_missing_data(self):
        params = road_parameters({"highway": "['residential', 'living_street']",
                                  "maxspeed": "['40', '20', 'RU:urban']",
                                  "lanes": "['4', '2']", "oneway": "False",
                                  "reversed": "[False, True]"}, self.config)
        self.assertEqual((params["speed_kph"], params["lanes_direction"]), (20, 1))
        default = road_parameters({"highway": "residential"}, self.config)
        self.assertEqual((default["speed_kph"], default["capacity_vph"]), (30, 1500))
        one_way = road_parameters({"highway": "secondary", "lanes": "2",
                                   "oneway": "True"}, self.config)
        self.assertEqual(one_way["lanes_direction"], 2)

    def test_periods_are_current_and_balanced(self):
        zone_periods = build_periods()
        periods = expand_periods(zone_periods, self.data["access_weights"])
        self.assertEqual(len(self.data["access_weights"]), 57)
        self.assertEqual(len({item["zone_id"] for item in self.data["access_weights"].values()}), 24)
        self.assertEqual(periods, self.data["periods"])
        self.assertEqual(periods, json.loads((ROOT / "data/processed/periods.json").read_text(encoding="utf-8")))
        self.assertEqual(zone_periods, json.loads(
            (ROOT / "data/processed/periods_zone_level.json").read_text(encoding="utf-8")))
        for demand in periods.values():
            self.assertTrue(math.isclose(sum(demand["departures"].values()),
                                         sum(demand["arrivals"].values()), rel_tol=1e-12))
        for period in periods:
            for parent in {item["zone_id"] for item in self.data["access_weights"].values()}:
                children = [key for key, item in self.data["access_weights"].items()
                            if item["zone_id"] == parent]
                self.assertAlmostEqual(sum(periods[period]["departures"][key] for key in children),
                                       zone_periods[period]["departures"][parent])
                self.assertAlmostEqual(sum(periods[period]["arrivals"][key] for key in children),
                                       zone_periods[period]["arrivals"][parent])

    def test_source_hashes_are_current(self):
        for relative, expected in self.data["metadata"]["source_sha256"].items():
            self.assertEqual(source_sha256(ROOT / relative), expected,
                             f"Пересоберите model_input.json после изменения {relative}")

    def test_source_hash_is_stable_across_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.csv"
            path.write_bytes(b"period,flow\n07:00,42\n")
            expected = source_sha256(path)
            path.write_bytes(b"period,flow\r\n07:00,42\r\n")
            self.assertEqual(source_sha256(path), expected)
            path.write_bytes(b"period,flow\r\n07:00,43\r\n")
            self.assertNotEqual(source_sha256(path), expected)

    def test_all_bindings_have_correct_geometry_and_direction(self):
        _, _, edges, geometries = load_roads(ROOT / "data/osm/roads_review.graphml", self.config)
        config = resolve_point_edges(ROOT / "data/input/points.csv", self.config, edges, geometries)
        points, report = bind_points(ROOT / "data/input/points.csv",
                                     ROOT / "data/osm/boundary.geojson",
                                     config, edges, geometries)
        self.assertEqual(len(points), 30)
        self.assertEqual(len(report), 30)
        self.assertTrue(all(row["direction_cosine"] > 0.9 for row in report))
        # Обратная привязка P03 должна быть отклонена.
        invalid = copy.deepcopy(config)
        invalid["point_edges"]["P03A"] = invalid["point_edges"]["P03B"]
        with self.assertRaises(ValueError):
            bind_points(ROOT / "data/input/points.csv", ROOT / "data/osm/boundary.geojson",
                        invalid, edges, geometries)

    def test_gate_splits_preserve_physical_routes(self):
        _, _, edges, geometries = load_roads(ROOT / "data/osm/roads_review.graphml", self.config)
        config = resolve_point_edges(ROOT / "data/input/points.csv", self.config, edges, geometries)
        points, _ = bind_points(ROOT / "data/input/points.csv",
                                 ROOT / "data/osm/boundary.geojson", config, edges, geometries)
        before = nx.MultiDiGraph()
        before.add_weighted_edges_from((e["u"], e["v"], e["time_s"]) for e in edges)
        originals = {e["id"]: e.copy() for e in edges}
        split_gateways(edges, geometries, points, config)
        self.assertEqual(len(edges), len(originals) + 6)
        after = nx.MultiDiGraph()
        after.add_weighted_edges_from((e["u"], e["v"], e["time_s"]) for e in edges)
        for source in before:
            expected = nx.single_source_dijkstra_path_length(before, source)
            actual = nx.single_source_dijkstra_path_length(after, source)
            for target, time in expected.items():
                self.assertAlmostEqual(actual[target], time, places=8)
        by_id = {e["id"]: e for e in edges}
        for edge in edges:
            if "gateway" in edge:
                original = originals[edge["id"]]
                outside = by_id[edge["id"] + ":outside"]
                self.assertAlmostEqual(edge["length_m"] + outside["length_m"], original["length_m"])

    def test_model_rejects_unbalanced_demand(self):
        invalid = copy.deepcopy(self.data)
        internal = next(key for key, zone in invalid["zones"].items() if not zone["external"])
        invalid["periods"]["07:00"]["departures"][internal] += 0.01
        with self.assertRaises(ValueError):
            validate(invalid)

    def test_equilibrium_preserves_demand_and_forbidden_pairs(self):
        validate(self.data)
        network = Network(self.data["edges"], self.data["zones"])
        zones = self.data["zones"]
        for period, demand in self.data["periods"].items():
            matrix = network.od_matrix(network.free_times(), demand)
            intrazonal = 0.0
            for i, origin in enumerate(zones.values()):
                for j, destination in enumerate(zones.values()):
                    if (i == j and "intrazonal_time_s" not in origin) or (origin["external"] and destination["external"]):
                        self.assertEqual(matrix[i][j], 0)
                    elif origin.get("parent_zone") == destination.get("parent_zone"):
                        intrazonal += matrix[i][j]
            self.assertGreater(intrazonal, 0)
            flows, gap, _ = network.equilibrium(matrix)
            self.assertLessEqual(gap, 1e-4)
            actual, expected = defaultdict(float), defaultdict(float)
            for edge, flow in zip(self.data["edges"], flows):
                actual[edge["u"]] += flow
                actual[edge["v"]] -= flow
            for zone_id, zone in zones.items():
                expected[zone["departure"]] += demand["departures"][zone_id]
                expected[zone["arrival"]] -= demand["arrivals"][zone_id]
            for node in actual.keys() | expected.keys():
                self.assertAlmostEqual(actual[node], expected[node], delta=0.001)

    def test_od_exports_match_point_routes_and_zonal_margins(self):
        network, matrices = validate(self.data)
        graph = nx.DiGraph()
        graph.add_edges_from((edge["u"], edge["v"]) for edge in network.edges)
        with (ROOT / "data/processed/periods_zone_level.json").open() as stream:
            zone_periods = json.load(stream)
        with (ROOT / "data/processed/od_summary.csv").open(newline="") as stream:
            summary = {row["period"]: row for row in csv.DictReader(stream)}
        zone_ids = list(network.zones)
        parents = [network.zones[key].get("parent_zone", key) for key in zone_ids]
        expected_zones = set(parents)
        reachable = {start["departure"]: nx.descendants(graph, start["departure"]) | {start["departure"]}
                     for start in network.zones.values()}
        for period, matrix in matrices.items():
            aggregate = defaultdict(float)
            for i, origin in enumerate(zone_ids):
                for j, destination in enumerate(zone_ids):
                    trips = matrix[i][j]
                    self.assertGreaterEqual(trips, 0)
                    if trips:
                        self.assertIn(network.zones[destination]["arrival"],
                                      reachable[network.zones[origin]["departure"]])
                    aggregate[parents[i], parents[j]] += trips

            with (ROOT / f'data/processed/od/access/od_{period.replace(":", "")}.csv').open(newline="") as stream:
                report = csv.reader(stream)
                self.assertEqual(next(report)[1:-1], zone_ids)
                rows = list(report)
                self.assertEqual([row[0] for row in rows], zone_ids + ["arrivals"])
                for row, expected in zip(rows, matrix):
                    self.assertEqual([float(value) for value in row[1:-1]],
                                     [round(value, 6) for value in expected])

            with (ROOT / f'data/processed/od/od_{period.replace(":", "")}.csv').open(newline="") as stream:
                report = csv.DictReader(stream)
                self.assertEqual(set(report.fieldnames[1:-1]), expected_zones)
                rows = {row["origin/destination"]: row for row in report}
            self.assertEqual(set(rows) - {"arrivals"}, expected_zones)
            for origin in expected_zones:
                for destination in expected_zones:
                    self.assertAlmostEqual(float(rows[origin][destination]),
                                           aggregate[origin, destination], delta=5.1e-7)
                self.assertAlmostEqual(float(rows[origin]["departures"]),
                                       zone_periods[period]["departures"][origin], delta=2e-6)
                self.assertAlmostEqual(float(rows["arrivals"][origin]),
                                       zone_periods[period]["arrivals"][origin], delta=2e-6)

            trips = {key: float(value) for key, value in summary[period].items() if key != "period"}
            self.assertAlmostEqual(sum(aggregate.values()), trips["total"], places=5)
            self.assertAlmostEqual(trips["internal_total"], trips["interzonal"] + trips["intrazonal"],
                                   places=5)
            self.assertAlmostEqual(trips["total"], trips["internal_total"] + trips["inbound"]
                                   + trips["outbound"] + trips["external_transit"], places=5)
            self.assertEqual(trips["external_transit"], 0)
            self.assertGreater(trips["intrazonal"], 0)
        self.assertAlmostEqual(sum(float(summary[period]["internal_total"]) for period in matrices),
                               self.data["metadata"]["internal_trips_0700_0900"], places=5)

    def test_gateway_demand_preserves_measured_hours_and_directions(self):
        with (ROOT / "data/input/calibration.csv").open(newline="") as stream:
            measured = {row["id"]: row for row in csv.DictReader(stream)}
        with (ROOT / "data/processed/external_demand.csv").open(newline="") as stream:
            external = {(r["period"], r["gateway"], r["direction"]): r for r in csv.DictReader(stream)}

        edges = {edge["id"]: edge for edge in self.data["edges"]}
        periods = self.data["periods"]
        totals = [sum(demand["departures"].values()) for demand in periods.values()]
        self.assertEqual(len(set(totals)), 4)
        for period, demand in periods.items():
            for gate, bindings in self.config["gateways"].items():
                for direction, key in (("in", "departures"), ("out", "arrivals")):
                    row = external[period, gate, direction]
                    point = bindings[direction]
                    self.assertEqual(point, gate[4:] + ("B" if direction == "in" else "A"))
                    self.assertEqual(row["point_id"], point)
                    edge = edges[self.data["point_edges"][point][0]]
                    capacity = float(row["direction_capacity_vph"])
                    self.assertEqual(capacity, edge["capacity_vph"])
                    ref_point = self.config["gateways"]["EXT_P02"][direction]
                    ref_edge = edges[self.data["point_edges"][ref_point][0]]
                    ratio = capacity / ref_edge["capacity_vph"]
                    self.assertAlmostEqual(float(row["capacity_ratio"]), ratio)
                    self.assertAlmostEqual(float(row["factor"]), min(ratio, float(row["catchment_ratio"])))
                    self.assertEqual(float(row["vehicles_per_half_hour"]), demand[key][gate])
            self.assertNotEqual(demand["departures"]["EXT_P03"], demand["departures"]["EXT_P06"])
            self.assertNotEqual(demand["arrivals"]["EXT_P03"], demand["arrivals"]["EXT_P06"])
        for hour, first, second in (("07:00-08:00", "07:00", "07:30"),
                                    ("08:00-09:00", "08:00", "08:30")):
            for point, key in (("P02B", "departures"), ("P02A", "arrivals")):
                left, right = (periods[period][key]["EXT_P02"] for period in (first, second))
                self.assertNotEqual(left, right)
                self.assertEqual(left + right, float(measured[point][hour]))

    def test_access_split_rejects_offsetting_zonal_errors(self):
        weights = {"A1": {"zone_id": "A", "departure_weight": .8, "arrival_weight": 1},
                   "B1": {"zone_id": "B", "departure_weight": 1.2, "arrival_weight": 1}}
        demand = {"departures": {"A": 10, "B": 10}, "arrivals": {"A": 10, "B": 10}}
        with self.assertRaisesRegex(ValueError, "для A"):
            expand_periods({"07:00": demand}, weights)

    def test_od_rejects_positive_demand_for_unreachable_pair(self):
        network = Network([], {"A": {"departure": "a", "arrival": "a"},
                               "B": {"departure": "b", "arrival": "b"}})
        demand = {"departures": {"A": 1, "B": 0}, "arrivals": {"A": 0, "B": 1}}
        with self.assertRaisesRegex(ValueError, "Нет допустимых назначений"):
            network.od_matrix(network.free_times(), demand)

    def test_external_trips_cross_their_measurement_edges(self):
        network = Network(self.data["edges"], self.data["zones"])
        zones = self.data["zones"]
        zone_ids = list(zones)
        edge_index = {edge["id"]: i for i, edge in enumerate(network.edges)}
        for gate, points in self.config["gateways"].items():
            for internal in [name for name, zone in zones.items() if not zone["external"]]:
                for direction, (origin, destination) in {
                    "in": (gate, internal), "out": (internal, gate),
                }.items():
                    matrix = [[0.0] * len(zones) for _ in zones]
                    matrix[zone_ids.index(origin)][zone_ids.index(destination)] = 1.0
                    flows, _ = network.assign(matrix, network.costs([0] * len(network.edges)))
                    edge = self.data["point_edges"][points[direction]][0]
                    self.assertEqual(flows[edge_index[edge]], 1)

    def test_only_turn_preserves_legal_ramp_and_other_approaches(self):
        segments = [("main", "fork", "junction"), ("ramp", "fork", "east"),
                    ("straight", "junction", "north"), ("right", "junction", "east"),
                    ("cross", "west", "junction")]
        edges = [{"id": name, "u": u, "v": v, "time_s": 10 if name == "ramp" else 1,
                  "capacity_vph": 1000} for name, u, v in segments]
        zones = {node: {"departure": node, "arrival": node}
                 for node in ("fork", "west", "east", "north")}
        network = Network(edges, zones, only_turns={"main": "straight"})
        matrix = [[0, 0, 5, 7], [0, 0, 11, 13], [0, 0, 0, 0], [0, 0, 0, 0]]
        flows, _ = network.assign(matrix, [edge["time_s"] for edge in edges])
        self.assertEqual(flows, [7, 5, 20, 11, 24])

    def test_export_is_reproducible_and_uses_hourly_units(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flows.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                run(self.data, path)
            with path.open(newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                columns, rows = reader.fieldnames, list(reader)
            self.assertEqual(columns, ["id", "07:00", "07:30", "08:00", "08:30"])
            self.assertEqual(len(rows), 30)
            values = [float(row[period]) for row in rows for period in columns[1:]]
            self.assertEqual(len(values), 120)
            self.assertTrue(all(math.isfinite(value) and value >= 0 for value in values))
            self.assertEqual(path.read_bytes(), (ROOT / "outputs/flows.csv").read_bytes())
            self.assertEqual(path.with_name("edge_flows.csv").read_bytes(),
                             (ROOT / "outputs/edge_flows.csv").read_bytes())
            by_id = {row["id"]: row for row in rows}
            self.assertAlmostEqual(float(by_id["P02A"]["07:00"]),
                                   2 * self.data["periods"]["07:00"]["arrivals"]["EXT_P02"], places=3)


if __name__ == "__main__":
    unittest.main()

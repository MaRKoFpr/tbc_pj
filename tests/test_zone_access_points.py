import math
import unittest
from pathlib import Path

import geopandas as gpd
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
POINTS = ROOT / "data/processed/zone_access_points.geojson"
ZONES = ROOT / "data/processed/zones_primary.geojson"
ROADS = ROOT / "data/osm/roads.gpkg"
STATS = ROOT / "data/processed/zone_stats.csv"


class ZoneAccessPointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = gpd.read_file(POINTS).to_crs(32637)
        cls.zones = gpd.read_file(ZONES).to_crs(32637).set_index("zone_id")
        cls.roads = gpd.read_file(ROADS, layer="edges").to_crs(32637)
        cls.stats = pd.read_csv(STATS).set_index("zone")

    def test_every_zone_has_one_to_four_unique_draft_points(self):
        self.assertEqual(set(self.points.zone_id), set(self.zones.index))
        self.assertFalse(self.points.access_id.duplicated().any())
        self.assertTrue(self.points.groupby("zone_id").size().between(1, 4).all())
        self.assertEqual(set(self.points.status), {"draft"})

    def test_role_weights_match_current_zone_statistics(self):
        for zone_id, group in self.points.groupby("zone_id"):
            departure = 1.0 if self.stats.loc[zone_id, "res_floor_m2"] > 0 else 0.0
            arrival = 1.0 if self.stats.loc[zone_id, "work_equivalent_m2"] > 0 else 0.0
            self.assertTrue(math.isclose(group.departure_weight.sum(), departure, abs_tol=1e-6))
            self.assertTrue(math.isclose(group.arrival_weight.sum(), arrival, abs_tol=1e-6))

    def test_points_are_on_named_graph_edges_and_near_their_zones(self):
        edge_ids = {
            f"{row.u}:{row.v}:{row.key}"
            for row in self.roads.itertuples()
        }
        self.assertTrue(set(self.points.edge_id) <= edge_ids)
        for point in self.points.itertuples():
            self.assertLessEqual(point.geometry.distance(self.zones.loc[point.zone_id].geometry), 60.0)
            matching = self.roads[
                (self.roads.u.astype(str) == str(point.edge_u))
                & (self.roads.v.astype(str) == str(point.edge_v))
                & (self.roads.key.astype(str) == str(point.edge_key))
            ]
            self.assertFalse(matching.empty)
            self.assertLess(point.geometry.distance(matching.geometry.iloc[0]), 0.1)


if __name__ == "__main__":
    unittest.main()

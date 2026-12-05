import unittest

import geopandas as gpd
from shapely.geometry import Polygon

from src.transport_demand.building_classification import (
    METRIC_CRS,
    apply_manual_overrides,
    classify_buildings,
)


def square(x, y, size):
    return Polygon([(x, y), (x + size, y), (x + size, y + size), (x, y + size)])


class BuildingClassificationTests(unittest.TestCase):
    def setUp(self):
        self.landuse = gpd.GeoDataFrame(
            {
                "landuse": ["residential", "industrial"],
                "name": ["Жилой квартал", "Промзона"],
            },
            geometry=[square(0, 0, 100), square(200, 0, 100)],
            crs=METRIC_CRS,
        )

    def features(self, building, geometry, levels=None):
        return gpd.GeoDataFrame(
            {
                "id": [1], "building": [building], "amenity": [None],
                "office": [None], "shop": [None], "building:levels": [levels],
            },
            geometry=[geometry],
            crs=METRIC_CRS,
        )

    def test_generic_building_in_residential_landuse_is_low_rise_residential(self):
        result = classify_buildings(self.features("yes", square(10, 10, 10)), self.landuse).iloc[0]
        self.assertEqual(result["kind"], "res")
        self.assertEqual(result["classification_source"], "landuse_residential")
        self.assertEqual(result["levels_est"], 2)
        self.assertEqual(result["floor_m2"], 200)

    def test_generic_building_in_industrial_landuse_is_single_storey_work(self):
        result = classify_buildings(self.features("yes", square(210, 10, 10)), self.landuse).iloc[0]
        self.assertEqual(result["kind"], "work")
        self.assertEqual(result["classification_source"], "landuse_work")
        self.assertEqual(result["levels_est"], 1)

    def test_explicit_garage_remains_ignored_inside_residential_landuse(self):
        result = classify_buildings(self.features("garage", square(10, 10, 10)), self.landuse).iloc[0]
        self.assertEqual(result["kind"], "ignored")

    def test_osm_levels_override_defaults(self):
        result = classify_buildings(
            self.features("apartments", square(10, 10, 10), levels="12"), self.landuse
        ).iloc[0]
        self.assertEqual(result["levels_est"], 12)
        self.assertEqual(result["levels_low"], 12)
        self.assertEqual(result["levels_high"], 12)

    def test_manual_ignore_alias_and_residential_override_are_persistent(self):
        automatic = classify_buildings(
            gpd.GeoDataFrame(
                {
                    "id": [1, 2], "building": ["yes", "yes"],
                    "amenity": [None, None], "office": [None, None],
                    "shop": [None, None], "building:levels": [None, None],
                },
                geometry=[square(400, 0, 10), square(420, 0, 10)],
                crs=METRIC_CRS,
            ),
            self.landuse,
        )
        review = gpd.GeoDataFrame(
            {
                "id": [1, 2], "manual_kind": ["ignore", "res"],
                "manual_note": ["technical", "house"],
            },
            geometry=[square(400, 0, 10), square(420, 0, 10)],
            crs=METRIC_CRS,
        )
        result = apply_manual_overrides(automatic, review).set_index("id")
        self.assertEqual(result.loc[1, "kind"], "ignored")
        self.assertEqual(result.loc[2, "kind"], "res")
        self.assertEqual(result.loc[2, "levels_est"], 2)
        self.assertEqual(result.loc[2, "classification_source"], "manual_review")


if __name__ == "__main__":
    unittest.main()

"""Extract land-use polygons from the local OSM snapshot.

The building export intentionally contains only model features. This step keeps
land-use context in a separate reproducible layer used to classify otherwise
generic ``building=yes`` footprints.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import osmnx as ox


ROOT = Path(__file__).resolve().parents[2]
OSM_DIR = ROOT / "data/osm"
SOURCE_PATH = OSM_DIR / "dolgoprudny_wide.osm"
BOUNDARY_PATH = OSM_DIR / "boundary.geojson"
OUTPUT_PATH = OSM_DIR / "landuse.geojson"


def extract_landuse(
    source_path: Path = SOURCE_PATH,
    boundary_path: Path = BOUNDARY_PATH,
) -> gpd.GeoDataFrame:
    boundary = gpd.read_file(boundary_path).to_crs(4326)
    polygon = boundary.geometry.union_all()
    features = ox.features.features_from_xml(
        source_path,
        polygon=polygon,
        tags={"landuse": True},
    ).reset_index()
    features = features[features.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    for column in ("element", "id", "landuse", "name", "industrial", "operator"):
        if column not in features:
            features[column] = None
    return features[
        ["element", "id", "landuse", "name", "industrial", "operator", "geometry"]
    ].set_crs(4326, allow_override=True)


def main() -> None:
    landuse = extract_landuse()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    landuse.to_file(OUTPUT_PATH, driver="GeoJSON")
    print(f"Created {OUTPUT_PATH} with {len(landuse)} land-use polygons")


if __name__ == "__main__":
    main()

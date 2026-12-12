"""Shared building and POI classification for internal transport demand."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OSM_DIR = ROOT / "data/osm"
PROCESSED_DIR = ROOT / "data/processed"
FEATURES_PATH = OSM_DIR / "features.geojson"
LANDUSE_PATH = OSM_DIR / "landuse.geojson"
MANUAL_CLASSIFICATION_PATH = PROCESSED_DIR / "building_classification_reviewed.geojson"
METRIC_CRS = "EPSG:32637"
POINT_WORK_FALLBACK_M2 = 250.0
RETAIL_POINT_FALLBACK_M2 = 77_891.1 / 607
RETAIL_FLOOR_AREA_SOURCE = (
    "https://xn----ftbcbzjqccclm3bf0j.xn--p1ai/wp-content/uploads/2025/05/OM-PKR-g.o.-Dolgoprudnyj-2024.pdf#page=9"
)
MIN_BUILDING_COMPARABLES = 5

RESIDENTIAL_BUILDINGS = {
    "apartments", "residential", "house", "detached", "semidetached_house",
    "terrace", "dormitory", "bungalow",
}
LOW_RISE_RESIDENTIAL = {
    "house", "detached", "semidetached_house", "terrace", "bungalow",
}
WORK_BUILDINGS = {
    "office", "commercial", "retail", "industrial", "warehouse", "supermarket",
    "school", "university", "college", "kindergarten", "hospital", "civic",
    "public", "government", "manufacture", "hotel",
}
INDUSTRIAL_BUILDINGS = {"industrial", "warehouse", "manufacture"}
JOB_AMENITIES = {
    "school", "university", "college", "kindergarten", "hospital", "clinic",
    "dentist", "doctors", "pharmacy", "cafe", "restaurant", "fast_food",
    "bank", "post_office", "townhall", "library", "cinema", "fuel",
}
IGNORED_BUILDINGS = {
    "garages", "garage", "roof", "shed", "service", "kiosk", "hut", "cabin",
    "carport", "construction", "transformer_tower",
}
RESIDENTIAL_LANDUSE = {"residential"}
WORK_LANDUSE = {"industrial", "commercial", "retail"}


def tag_values(value) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, str) and value.startswith("["):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            pass
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return [str(item) for item in values if item not in (None, "", "nan")]


def has_tag(value, accepted: set[str]) -> bool:
    return bool(set(tag_values(value)) & accepted)


def load_features(path: Path = FEATURES_PATH) -> gpd.GeoDataFrame:
    features = gpd.read_file(path).to_crs(METRIC_CRS).reset_index(drop=True)
    for column in ("id", "building", "amenity", "office", "shop", "building:levels"):
        if column not in features:
            features[column] = None
    return features


def load_landuse(path: Path = LANDUSE_PATH) -> gpd.GeoDataFrame:
    landuse = gpd.read_file(path).to_crs(METRIC_CRS).reset_index(drop=True)
    for column in ("landuse", "name"):
        if column not in landuse:
            landuse[column] = None
    landuse["landuse_area_m2"] = landuse.geometry.area
    return landuse


def _landuse_context(
    buildings: gpd.GeoDataFrame,
    landuse: gpd.GeoDataFrame,
) -> pd.DataFrame:
    landuse = landuse.copy()
    if "landuse_area_m2" not in landuse:
        landuse["landuse_area_m2"] = landuse.geometry.area
    if "name" not in landuse:
        landuse["name"] = None
    points = buildings[["geometry"]].copy()
    points.geometry = points.geometry.representative_point()
    joined = gpd.sjoin(
        points,
        landuse[["landuse", "name", "landuse_area_m2", "geometry"]],
        predicate="within",
        how="left",
    )
    joined = joined.sort_values("landuse_area_m2", na_position="last")
    return joined[~joined.index.duplicated(keep="first")][
        ["landuse", "name", "landuse_area_m2"]
    ].reindex(buildings.index)


def classify_buildings(
    features: gpd.GeoDataFrame,
    landuse: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Classify building footprints and estimate floor area with a range."""
    buildings = features[
        features.geom_type.isin(["Polygon", "MultiPolygon"])
        & features["building"].notna()
    ].copy()
    context = _landuse_context(buildings, landuse)
    buildings["context_landuse"] = context["landuse"]
    buildings["context_name"] = context["name"]

    explicit_res = buildings["building"].map(
        lambda value: has_tag(value, RESIDENTIAL_BUILDINGS)
    )
    explicit_work = (
        buildings["building"].map(lambda value: has_tag(value, WORK_BUILDINGS))
        | buildings["amenity"].map(lambda value: has_tag(value, JOB_AMENITIES))
        | buildings["office"].notna()
        | buildings["shop"].notna()
    ) & ~explicit_res
    ignored = buildings["building"].map(
        lambda value: has_tag(value, IGNORED_BUILDINGS)
    ) & ~explicit_res & ~explicit_work
    generic = ~explicit_res & ~explicit_work & ~ignored
    context_res = buildings["context_landuse"].map(
        lambda value: has_tag(value, RESIDENTIAL_LANDUSE)
    )
    context_work = buildings["context_landuse"].map(
        lambda value: has_tag(value, WORK_LANDUSE)
    )

    buildings["kind"] = "unclassified"
    buildings["classification_source"] = "unclassified"
    buildings.loc[ignored, ["kind", "classification_source"]] = ["ignored", "explicit_ignore"]
    buildings.loc[generic & context_work, ["kind", "classification_source"]] = [
        "work", "landuse_work",
    ]
    buildings.loc[generic & context_res, ["kind", "classification_source"]] = [
        "res", "landuse_residential",
    ]
    buildings.loc[explicit_work, ["kind", "classification_source"]] = [
        "work", "explicit_work",
    ]
    buildings.loc[explicit_res, ["kind", "classification_source"]] = [
        "res", "explicit_residential",
    ]

    known_levels = pd.to_numeric(buildings["building:levels"], errors="coerce")
    levels_est = pd.Series(np.nan, index=buildings.index, dtype=float)
    levels_low = pd.Series(np.nan, index=buildings.index, dtype=float)
    levels_high = pd.Series(np.nan, index=buildings.index, dtype=float)
    low_res = buildings["building"].map(
        lambda value: has_tag(value, LOW_RISE_RESIDENTIAL)
    ) | buildings["classification_source"].eq("landuse_residential")
    dense_res = buildings["kind"].eq("res") & ~low_res
    industrial = (
        buildings["building"].map(lambda value: has_tag(value, INDUSTRIAL_BUILDINGS))
        | buildings["context_landuse"].map(lambda value: has_tag(value, {"industrial"}))
    ) & buildings["kind"].eq("work")
    other_work = buildings["kind"].eq("work") & ~industrial
    for mask, estimate, low, high in (
        (low_res, 2.0, 1.0, 3.0),
        (dense_res, 5.0, 3.0, 9.0),
        (industrial, 1.0, 1.0, 2.0),
        (other_work, 3.0, 1.0, 5.0),
    ):
        levels_est.loc[mask] = estimate
        levels_low.loc[mask] = low
        levels_high.loc[mask] = high
    known = known_levels.notna() & known_levels.gt(0)
    levels_est.loc[known] = known_levels.loc[known]
    levels_low.loc[known] = known_levels.loc[known]
    levels_high.loc[known] = known_levels.loc[known]

    buildings["levels_est"] = levels_est
    buildings["levels_low"] = levels_low
    buildings["levels_high"] = levels_high
    buildings["levels_source"] = np.where(known, "osm", "default_by_type")
    buildings["footprint_m2"] = buildings.geometry.area
    buildings["floor_m2"] = buildings["footprint_m2"] * buildings["levels_est"]
    buildings["floor_m2_low"] = buildings["footprint_m2"] * buildings["levels_low"]
    buildings["floor_m2_high"] = buildings["footprint_m2"] * buildings["levels_high"]
    return buildings


def apply_manual_overrides(
    buildings: gpd.GeoDataFrame,
    review: Path | gpd.GeoDataFrame = MANUAL_CLASSIFICATION_PATH,
) -> gpd.GeoDataFrame:
    """Apply persistent QGIS review decisions over automatic classification."""
    if isinstance(review, Path):
        if not review.exists():
            buildings = buildings.copy()
            buildings["manual_kind"] = None
            buildings["manual_note"] = None
            return buildings
        reviewed = gpd.read_file(review)
    else:
        reviewed = review.copy()
    required = {"id", "manual_kind"}
    if not required.issubset(reviewed.columns):
        raise ValueError(f"Manual classification needs fields: {sorted(required)}")
    if "manual_note" not in reviewed:
        reviewed["manual_note"] = None

    reviewed["manual_kind"] = (
        reviewed["manual_kind"].astype("string").str.strip().str.lower()
        .replace({"ignore": "ignored", "": pd.NA})
    )
    reviewed = reviewed[reviewed["manual_kind"].notna()].copy()
    invalid = sorted(set(reviewed["manual_kind"]) - {"res", "work", "ignored"})
    if invalid:
        raise ValueError(f"Unknown manual_kind values: {invalid}")
    reviewed["_id_key"] = reviewed["id"].astype(str)
    if reviewed["_id_key"].duplicated().any():
        raise ValueError("Manual classification contains duplicate building ids")

    result = buildings.copy()
    result["_id_key"] = result["id"].astype(str)
    missing = sorted(set(reviewed["_id_key"]) - set(result["_id_key"]))
    if missing:
        raise ValueError(f"Manual classification has {len(missing)} ids absent from OSM features")
    kinds = reviewed.set_index("_id_key")["manual_kind"]
    notes = reviewed.set_index("_id_key")["manual_note"]
    result["manual_kind"] = result["_id_key"].map(kinds)
    result["manual_note"] = result["_id_key"].map(notes)
    manual = result["manual_kind"].notna()
    result.loc[manual, "kind"] = result.loc[manual, "manual_kind"]
    result.loc[manual, "classification_source"] = "manual_review"

    known_levels = pd.to_numeric(result["building:levels"], errors="coerce")
    manual_unknown = manual & ~(known_levels.notna() & known_levels.gt(0))
    manual_res = manual_unknown & result["kind"].eq("res")
    manual_work = manual_unknown & result["kind"].eq("work")
    manual_industrial = manual_work & result["context_landuse"].map(
        lambda value: has_tag(value, {"industrial"})
    )
    manual_other_work = manual_work & ~manual_industrial
    for mask, estimate, low, high in (
        (manual_res, 2.0, 1.0, 3.0),
        (manual_industrial, 1.0, 1.0, 2.0),
        (manual_other_work, 3.0, 1.0, 5.0),
    ):
        result.loc[mask, "levels_est"] = estimate
        result.loc[mask, "levels_low"] = low
        result.loc[mask, "levels_high"] = high
        result.loc[mask, "levels_source"] = "manual_kind_default"

    ignored = manual & result["kind"].eq("ignored")
    result.loc[ignored, ["levels_est", "levels_low", "levels_high"]] = np.nan
    result.loc[ignored, "levels_source"] = "not_applicable"
    result["floor_m2"] = result["footprint_m2"] * result["levels_est"]
    result["floor_m2_low"] = result["footprint_m2"] * result["levels_low"]
    result["floor_m2_high"] = result["footprint_m2"] * result["levels_high"]
    return result.drop(columns="_id_key")


def build_classification(
    features: gpd.GeoDataFrame,
    landuse: gpd.GeoDataFrame,
    manual_path: Path = MANUAL_CLASSIFICATION_PATH,
) -> gpd.GeoDataFrame:
    return apply_manual_overrides(classify_buildings(features, landuse), manual_path)


def job_poi_category(features: gpd.GeoDataFrame) -> pd.Series:
    categories = pd.Series(None, index=features.index, dtype=object)
    for column in ("amenity", "shop", "office"):
        tags = features[column].map(lambda value: next(iter(tag_values(value)), None))
        if column == "amenity":
            tags = tags.where(tags.isin(JOB_AMENITIES))
        categories = categories.fillna(column + ":" + tags)
    return categories


def standalone_job_pois(
    features: gpd.GeoDataFrame,
    classified_buildings: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Return job POIs not already represented by a classified work building."""
    is_job = (
        features["shop"].notna()
        | features["office"].notna()
        | features["amenity"].map(lambda value: has_tag(value, JOB_AMENITIES))
    )
    pois = features[is_job].copy()
    if pois.empty:
        pois["work_equivalent_m2"] = pd.Series(dtype=float)
        return pois
    pois.geometry = pois.geometry.representative_point()
    pois = pois.drop_duplicates(subset="id")
    work = classified_buildings[classified_buildings["kind"].eq("work")]
    if len(work):
        covered = gpd.sjoin(pois[["geometry"]], work[["geometry"]], predicate="within", how="left")
        uncovered = covered[covered["index_right"].isna()].index.unique()
        pois = pois.loc[uncovered].copy()
    comparable = work.loc[work["floor_m2"].gt(0)].copy()
    comparable["category"] = job_poi_category(comparable)
    summary = comparable.groupby("category")["floor_m2"].agg(["count", "median"])
    medians = summary.loc[summary["count"].ge(MIN_BUILDING_COMPARABLES), "median"]
    categories = job_poi_category(pois)
    retail = categories.str.startswith("shop:", na=False) | categories.eq("amenity:pharmacy")
    retail &= ~categories.isin({"shop:supermarket", "shop:mall", "shop:department_store"})
    fallback = pd.Series(POINT_WORK_FALLBACK_M2, index=pois.index)
    fallback.loc[retail] = RETAIL_POINT_FALLBACK_M2
    pois["work_equivalent_m2"] = categories.map(medians).fillna(fallback)
    return pois

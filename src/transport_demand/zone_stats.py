"""Build reproducible zone-level population and attraction proxies."""

from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import pandas as pd

from .build_periods import PARAMETERS_PATH as AUTO_PARAMETERS_PATH

from .building_classification import (
    LANDUSE_PATH,
    METRIC_CRS,
    POINT_WORK_FALLBACK_M2,
    RETAIL_FLOOR_AREA_SOURCE,
    RETAIL_POINT_FALLBACK_M2,
    build_classification,
    load_features,
    load_landuse,
    standalone_job_pois,
)


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data/processed"
ZONES_PATH = PROCESSED / "zones_primary.geojson"
STATS_PATH = PROCESSED / "zone_stats.csv"
CLASSIFICATION_PATH = PROCESSED / "building_classification.geojson"
PARAMETERS_PATH = PROCESSED / "internal_demand_parameters.csv"
SUMMARY_PATH = PROCESSED / "internal_demand_summary.csv"

HOUSING_M2_PER_PERSON_LOW = 34.0
HOUSING_M2_PER_PERSON_HIGH = 50.0
WORK_M2_PER_JOB = 35.0
WORK_M2_PER_JOB_LOW = 20.0
WORK_M2_PER_JOB_HIGH = 60.0
OFFICIAL_POPULATION_2025 = 118_760
OFFICIAL_POPULATION_SOURCE = (
    "https://77.rosstat.gov.ru/storage/mediabank/"
    "Московская%20область%20в%20цифрах%202024.pdf#page=16"
)


def _assign_zone(objects: gpd.GeoDataFrame, zones: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    objects = objects.copy()
    objects.geometry = objects.geometry.representative_point()
    return gpd.sjoin(
        objects, zones[["zone", "geometry"]], predicate="within", how="inner"
    ).drop(columns="index_right")


def build_zone_statistics() -> tuple[pd.DataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    zones = gpd.read_file(ZONES_PATH).to_crs(METRIC_CRS)
    zones = zones[["zone_id", "geometry"]].rename(columns={"zone_id": "zone"})
    zones["zone"] = zones["zone"].astype(str)
    features = load_features()
    landuse = load_landuse()
    buildings = build_classification(features, landuse)
    zoned = _assign_zone(buildings, zones)
    counted = zoned[zoned["kind"].isin(["res", "work"])].copy()
    pois = _assign_zone(standalone_job_pois(features, buildings), zones)

    table = pd.DataFrame(index=zones["zone"].sort_values())
    table.index.name = "zone"
    for kind in ("res", "work"):
        group = counted[counted["kind"].eq(kind)]
        by_zone = group.groupby("zone")
        table[f"{kind}_buildings"] = by_zone.size().reindex(table.index).fillna(0).astype(int)
        for suffix in ("", "_low", "_high"):
            source = "floor_m2" + suffix
            table[f"{kind}_floor_m2{suffix}"] = (
                by_zone[source].sum().reindex(table.index).fillna(0.0)
            )

    table["work_points"] = pois.groupby("zone").size().reindex(table.index).fillna(0).astype(int)
    table["work_points_m2"] = pois.groupby("zone")["work_equivalent_m2"].sum().reindex(table.index).fillna(0.0)
    table["work_equivalent_m2"] = table["work_floor_m2"] + table["work_points_m2"]
    table["unclassified_buildings"] = (
        zoned[zoned["kind"].eq("unclassified")].groupby("zone").size()
        .reindex(table.index).fillna(0).astype(int)
    )
    table["landuse_classified_buildings"] = (
        zoned[zoned["classification_source"].str.startswith("landuse_")]
        .groupby("zone").size().reindex(table.index).fillna(0).astype(int)
    )

    residential_area = table["res_floor_m2"].sum()
    if not math.isfinite(residential_area) or residential_area <= 0:
        raise ValueError("Суммарная площадь жилых зданий должна быть конечной и положительной")
    housing_m2_per_person = residential_area / OFFICIAL_POPULATION_2025
    table["population_est"] = table["res_floor_m2"] / housing_m2_per_person
    table["population_low"] = table["res_floor_m2_low"] / HOUSING_M2_PER_PERSON_HIGH
    table["population_high"] = table["res_floor_m2_high"] / HOUSING_M2_PER_PERSON_LOW
    table["jobs_est"] = table["work_equivalent_m2"] / WORK_M2_PER_JOB
    table["jobs_low"] = (
        table["work_floor_m2_low"] + table["work_points_m2"]
    ) / WORK_M2_PER_JOB_HIGH
    table["jobs_high"] = (
        table["work_floor_m2_high"] + table["work_points_m2"]
    ) / WORK_M2_PER_JOB_LOW

    table["res_share"] = table["res_floor_m2"] / residential_area
    table["work_share"] = table["work_equivalent_m2"] / table["work_equivalent_m2"].sum()
    order = [
        "res_buildings", "res_floor_m2", "res_floor_m2_low", "res_floor_m2_high",
        "population_est", "population_low", "population_high", "res_share",
        "work_buildings", "work_floor_m2", "work_floor_m2_low", "work_floor_m2_high",
        "work_points", "work_points_m2", "work_equivalent_m2", "jobs_est", "jobs_low", "jobs_high",
        "work_share", "landuse_classified_buildings", "unclassified_buildings",
    ]
    table = table[order]
    integer_columns = [
        "res_buildings", "work_buildings", "work_points",
        "landuse_classified_buildings", "unclassified_buildings",
    ]
    table[integer_columns] = table[integer_columns].astype(int)
    numeric = [column for column in table if column not in integer_columns]
    table[numeric] = table[numeric].round(4)

    classified_output = buildings.copy()
    zone_lookup = zoned[["id", "zone"]].drop_duplicates("id").set_index("id")["zone"]
    classified_output["zone_id"] = classified_output["id"].map(zone_lookup)
    return table, classified_output.to_crs(4326), parameter_registry(table)


def parameter_registry(table: pd.DataFrame) -> pd.DataFrame:
    housing_m2_per_person = table["res_floor_m2"].sum() / OFFICIAL_POPULATION_2025
    spatial = pd.DataFrame([
        {
            "parameter": "housing_m2_per_person", "value": round(housing_m2_per_person, 6),
            "unit": "m2/person", "low": HOUSING_M2_PER_PERSON_LOW,
            "high": HOUSING_M2_PER_PERSON_HIGH, "status": "normalized_to_municipal_population",
            "reference_year": 2025,
            "method": "OSM residential floor area in model zones divided by official municipal population; bounds are sensitivity scenarios",
            "source": OFFICIAL_POPULATION_SOURCE,
        },
        {
            "parameter": "official_population", "value": OFFICIAL_POPULATION_2025,
            "unit": "persons", "low": OFFICIAL_POPULATION_2025,
            "high": OFFICIAL_POPULATION_2025, "status": "normalization_target",
            "reference_year": 2025,
            "method": "Dolgoprudny municipal population on 1 January 2025",
            "source": OFFICIAL_POPULATION_SOURCE,
        },
        {
            "parameter": "work_m2_per_job", "value": WORK_M2_PER_JOB,
            "unit": "m2/job", "low": WORK_M2_PER_JOB_LOW,
            "high": WORK_M2_PER_JOB_HIGH, "status": "provisional_assumption",
            "reference_year": "",
            "method": "Floor-area proxy; replace or calibrate by establishment type",
            "source": "project assumption",
        },
        {
            "parameter": "standalone_poi_other_fallback", "value": POINT_WORK_FALLBACK_M2,
            "unit": "m2/POI", "low": "", "high": "",
            "status": "provisional_assumption",
            "reference_year": "",
            "method": "Fallback for POIs without enough OSM comparables, excluding small retail and pharmacies",
            "source": "project assumption",
        },
        {
            "parameter": "standalone_poi_retail_fallback", "value": round(RETAIL_POINT_FALLBACK_M2, 6),
            "unit": "m2/POI", "low": "", "high": "", "status": "municipal_retail_proxy",
            "reference_year": 2024,
            "method": "77 891.1 m2 / 607 outlets; small retail and pharmacies without enough OSM comparables",
            "source": RETAIL_FLOOR_AREA_SOURCE,
        },
    ])
    auto = pd.read_csv(AUTO_PARAMETERS_PATH, keep_default_na=False)
    return pd.concat([spatial, auto], ignore_index=True)


def demand_summary(table: pd.DataFrame) -> pd.DataFrame:
    population = table["population_est"].sum()
    return pd.DataFrame([
        {
            "metric": "population", "estimate": round(population, 1),
            "low": round(table["population_low"].sum(), 1),
            "high": round(table["population_high"].sum(), 1), "unit": "persons",
            "benchmark": OFFICIAL_POPULATION_2025,
            "difference_pct": round(100 * (population / OFFICIAL_POPULATION_2025 - 1), 2),
            "status": "normalized_to_municipal_population",
        },
        {
            "metric": "jobs", "estimate": round(table["jobs_est"].sum(), 1),
            "low": round(table["jobs_low"].sum(), 1),
            "high": round(table["jobs_high"].sum(), 1), "unit": "jobs",
            "benchmark": "", "difference_pct": "",
            "status": "provisional_floor_area_proxy_needs_employment_validation",
        },
    ])


def write_outputs() -> pd.DataFrame:
    if not LANDUSE_PATH.exists():
        raise FileNotFoundError(
            f"Missing {LANDUSE_PATH}. Run python -m src.transport_demand.extract_landuse"
        )
    table, buildings, parameters = build_zone_statistics()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_csv(STATS_PATH, lineterminator="\n")
    buildings.to_file(CLASSIFICATION_PATH, driver="GeoJSON")
    parameters.to_csv(PARAMETERS_PATH, index=False, lineterminator="\n")
    demand_summary(table).to_csv(SUMMARY_PATH, index=False, lineterminator="\n")
    return table


def main() -> None:
    table = write_outputs()
    print(table)
    print("Total population proxy:", round(table["population_est"].sum()))
    print("Total jobs proxy:", round(table["jobs_est"].sum()))
    print("Remaining unclassified buildings:", int(table["unclassified_buildings"].sum()))


if __name__ == "__main__":
    main()

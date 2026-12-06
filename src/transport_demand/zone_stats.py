"""Build reproducible zone-level population and attraction proxies."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

from .building_classification import (
    LANDUSE_PATH,
    METRIC_CRS,
    POINT_WORK_EQUIVALENT_M2,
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

HOUSING_M2_PER_PERSON = 43.4
HOUSING_M2_PER_PERSON_LOW = 34.0
HOUSING_M2_PER_PERSON_HIGH = 50.0
WORK_M2_PER_JOB = 35.0
WORK_M2_PER_JOB_LOW = 20.0
WORK_M2_PER_JOB_HIGH = 60.0
OFFICIAL_POPULATION_2025 = 118_760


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
    table["work_equivalent_m2"] = (
        table["work_floor_m2"] + table["work_points"] * POINT_WORK_EQUIVALENT_M2
    )
    table["unclassified_buildings"] = (
        zoned[zoned["kind"].eq("unclassified")].groupby("zone").size()
        .reindex(table.index).fillna(0).astype(int)
    )
    table["landuse_classified_buildings"] = (
        zoned[zoned["classification_source"].str.startswith("landuse_")]
        .groupby("zone").size().reindex(table.index).fillna(0).astype(int)
    )

    table["population_est"] = table["res_floor_m2"] / HOUSING_M2_PER_PERSON
    table["population_low"] = table["res_floor_m2_low"] / HOUSING_M2_PER_PERSON_HIGH
    table["population_high"] = table["res_floor_m2_high"] / HOUSING_M2_PER_PERSON_LOW
    table["jobs_est"] = table["work_equivalent_m2"] / WORK_M2_PER_JOB
    table["jobs_low"] = (
        table["work_floor_m2_low"] + table["work_points"] * POINT_WORK_EQUIVALENT_M2
    ) / WORK_M2_PER_JOB_HIGH
    table["jobs_high"] = (
        table["work_floor_m2_high"] + table["work_points"] * POINT_WORK_EQUIVALENT_M2
    ) / WORK_M2_PER_JOB_LOW

    table["res_share"] = table["res_floor_m2"] / table["res_floor_m2"].sum()
    table["work_share"] = table["work_equivalent_m2"] / table["work_equivalent_m2"].sum()
    order = [
        "res_buildings", "res_floor_m2", "res_floor_m2_low", "res_floor_m2_high",
        "population_est", "population_low", "population_high", "res_share",
        "work_buildings", "work_floor_m2", "work_floor_m2_low", "work_floor_m2_high",
        "work_points", "work_equivalent_m2", "jobs_est", "jobs_low", "jobs_high",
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
    return table, classified_output.to_crs(4326), parameter_registry()


def parameter_registry() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "parameter": "housing_m2_per_person", "value": HOUSING_M2_PER_PERSON,
            "unit": "m2/person", "low": HOUSING_M2_PER_PERSON_LOW,
            "high": HOUSING_M2_PER_PERSON_HIGH, "status": "official_proxy",
            "reference_year": 2023,
            "method": "Moscow Oblast housing stock per resident; sensitivity range",
            "source": "https://32.rosstat.gov.ru/storage/mediabank/JKH2023_1.pdf#page=6",
        },
        {
            "parameter": "official_population", "value": OFFICIAL_POPULATION_2025,
            "unit": "persons", "low": OFFICIAL_POPULATION_2025,
            "high": OFFICIAL_POPULATION_2025, "status": "validation_benchmark",
            "reference_year": 2025,
            "method": "Dolgoprudny municipal population on 1 January 2025",
            "source": "https://77.rosstat.gov.ru/storage/mediabank/%D0%9C%D0%BE%D1%81%D0%BA%D0%BE%D0%B2%D1%81%D0%BA%D0%B0%D1%8F%20%D0%BE%D0%B1%D0%BB%D0%B0%D1%81%D1%82%D1%8C%20%D0%B2%20%D1%86%D0%B8%D1%84%D1%80%D0%B0%D1%85%202024%281%29_1097909.pdf#page=16",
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
            "parameter": "standalone_poi_work_equivalent", "value": POINT_WORK_EQUIVALENT_M2,
            "unit": "m2/POI", "low": 0.0, "high": 500.0,
            "status": "provisional_assumption",
            "reference_year": "",
            "method": "Only POIs not covered by a classified work building",
            "source": "project assumption",
        },
        {
            "parameter": "passenger_cars_per_1000", "value": 321.6,
            "unit": "cars/1000 persons", "low": 300.0, "high": 345.0,
            "status": "official_regional_proxy",
            "reference_year": 2023,
            "method": "Moscow Oblast, 2023; needed later for total auto demand",
            "source": "https://rosstat.gov.ru/storage/mediabank/Region_Pokaz_2024.pdf#page=265",
        },
    ])


def demand_summary(table: pd.DataFrame) -> pd.DataFrame:
    population = table["population_est"].sum()
    return pd.DataFrame([
        {
            "metric": "population", "estimate": round(population, 1),
            "low": round(table["population_low"].sum(), 1),
            "high": round(table["population_high"].sum(), 1), "unit": "persons",
            "benchmark": OFFICIAL_POPULATION_2025,
            "difference_pct": round(100 * (population / OFFICIAL_POPULATION_2025 - 1), 2),
            "status": "spatial_proxy_validated_against_municipal_total",
        },
        {
            "metric": "jobs", "estimate": round(table["jobs_est"].sum(), 1),
            "low": round(table["jobs_low"].sum(), 1),
            "high": round(table["jobs_high"].sum(), 1), "unit": "jobs",
            "benchmark": "", "difference_pct": "",
            "status": "provisional_floor_area_proxy_needs_employment_validation",
        },
        {
            "metric": "internal_auto_demand_0700_0900", "estimate": 8000,
            "low": "", "high": "", "unit": "vehicles/2h",
            "benchmark": "", "difference_pct": "",
            "status": "existing_model_placeholder_not_validated",
        },
        {
            "metric": "intrazonal_trip_share", "estimate": "", "low": "",
            "high": "", "unit": "share", "benchmark": "",
            "difference_pct": "", "status": "pending_travel_survey_or_scenario",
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

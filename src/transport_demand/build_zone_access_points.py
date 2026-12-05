"""Build draft, road-snapped access points for manually edited transport zones.

Run with::

    python -m src.transport_demand.build_zone_access_points
    python -m src.transport_demand.build_zone_access_points \
        --roads-stem roads_review --output-stem zone_access_points_reviewed

Without ``--fixed-points`` the result is intentionally a draft for manual
review in QGIS.  The reviewed output is consumed by ``src.build_model_input``.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import Point

from .building_classification import (
    METRIC_CRS,
    build_classification,
    load_features,
    load_landuse,
    standalone_job_pois,
)


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data/processed"
OSM = ROOT / "data/osm"
OUTPUTS = ROOT / "outputs"

ZONES_PATH = PROCESSED / "zones_primary.geojson"
FEATURES_PATH = OSM / "features.geojson"
ROADS_PATH = OSM / "roads.gpkg"
GRAPH_PATH = OSM / "roads.graphml"
STATS_PATH = PROCESSED / "zone_stats.csv"
GEOJSON_PATH = PROCESSED / "zone_access_points.geojson"
CSV_PATH = PROCESSED / "zone_access_points.csv"
PREVIEW_PATH = OUTPUTS / "zone_access_points_preview.png"

ROAD_ZONE_BUFFER_M = 60.0
TARGET_COVERAGE_RADIUS_M = 300.0
MAX_ACCESS_POINTS = 4

def tag_values(value) -> list[str]:
    """Return scalar or serialized-list OSM values as plain strings."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, str) and value.startswith("["):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            pass
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return [str(item) for item in values if item not in (None, "")]


def first_tag(value, fallback="") -> str:
    values = tag_values(value)
    return values[0] if values else fallback


def physical_roads(roads_path=ROADS_PATH, graph_path=GRAPH_PATH) -> gpd.GeoDataFrame:
    """Load one geometry per drivable physical segment in the main SCC."""
    graph = nx.read_graphml(graph_path, force_multigraph=True)
    core = max(nx.strongly_connected_components(nx.DiGraph(graph)), key=len)
    core = {str(node) for node in core}
    roads = gpd.read_file(roads_path, layer="edges").to_crs(METRIC_CRS)
    roads["u"] = roads["u"].astype(str)
    roads["v"] = roads["v"].astype(str)
    roads["key"] = roads["key"].astype(str)
    roads = roads[roads["u"].isin(core) & roads["v"].isin(core)].copy()
    roads["physical_id"] = roads.apply(
        lambda row: ":".join([*sorted((row["u"], row["v"])), row["key"]]), axis=1
    )
    roads = roads.sort_values(["physical_id", "u", "v"]).drop_duplicates("physical_id")
    roads["edge_id"] = roads["u"] + ":" + roads["v"] + ":" + roads["key"]
    return roads[["edge_id", "u", "v", "key", "name", "highway", "geometry"]].reset_index(drop=True)


def building_units(zones: gpd.GeoDataFrame, stats: pd.DataFrame) -> gpd.GeoDataFrame:
    """Create weighted residential/work units from OSM polygons and job POIs."""
    features = load_features()
    all_buildings = build_classification(features, load_landuse())
    buildings = all_buildings[all_buildings["kind"].isin(["res", "work"])].copy()
    buildings["res_m2"] = np.where(
        buildings["kind"].eq("res"), buildings["floor_m2"], 0.0
    )
    buildings["work_m2"] = np.where(
        buildings["kind"].eq("work"), buildings["floor_m2"], 0.0
    )
    buildings["source_kind"] = np.where(
        buildings["kind"].eq("res"), "res_building", "work_building"
    )
    buildings["source_id"] = buildings["id"].astype(str)
    buildings.geometry = buildings.geometry.representative_point()
    units = buildings[["source_id", "source_kind", "res_m2", "work_m2", "geometry"]]

    points = standalone_job_pois(features, all_buildings).copy()
    points["source_id"] = points["id"].astype(str)
    points["source_kind"] = "work_poi"
    points["res_m2"] = 0.0
    points["work_m2"] = points["work_equivalent_m2"]
    points = points[["source_id", "source_kind", "res_m2", "work_m2", "geometry"]]
    units = pd.concat([units, points], ignore_index=True)
    units = gpd.GeoDataFrame(units, geometry="geometry", crs=METRIC_CRS)

    units = gpd.sjoin(units, zones[["zone_id", "geometry"]], predicate="within", how="inner")
    units = units.drop(columns=["index_right"])
    return units[(units["res_m2"] > 0) | (units["work_m2"] > 0)].copy()


def snap_units(units: gpd.GeoDataFrame, zone_geometry, roads: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Snap every source unit to its nearest eligible road segment near the zone."""
    local_roads = roads[roads.geometry.intersects(zone_geometry.buffer(ROAD_ZONE_BUFFER_M))]
    if local_roads.empty:
        local_roads = roads
    records = []
    for unit in units.itertuples():
        distances = local_roads.geometry.distance(unit.geometry)
        road_index = distances.idxmin()
        road = local_roads.loc[road_index]
        line = road.geometry
        snapped = line.interpolate(line.project(unit.geometry))
        records.append({
            **unit._asdict(),
            "geometry": snapped,
            "source_geometry": unit.geometry,
            "snap_distance_m": float(unit.geometry.distance(snapped)),
            "edge_id": road["edge_id"],
            "edge_u": road["u"],
            "edge_v": road["v"],
            "edge_key": road["key"],
            "road_name": first_tag(road["name"]),
            "highway": first_tag(road["highway"], "road"),
        })
    frame = gpd.GeoDataFrame(records, geometry="geometry", crs=METRIC_CRS)
    return frame.drop(columns=[column for column in ("Index", "index_right") if column in frame])


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    cutoff = quantile * cumulative[-1]
    return float(values[min(np.searchsorted(cumulative, cutoff), len(values) - 1)])


def cluster_access(points: np.ndarray, weights: np.ndarray, k: int):
    """Deterministic weighted k-means, returning assignments and road-point medoids."""
    chosen = [int(np.argmax(weights))]
    while len(chosen) < k:
        distance2 = np.min(
            [np.sum((points - points[index]) ** 2, axis=1) for index in chosen], axis=0
        )
        score = distance2 * np.sqrt(weights)
        score[chosen] = -1
        chosen.append(int(np.argmax(score)))
    centers = points[chosen].copy()

    for _ in range(50):
        distance2 = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(distance2, axis=1)
        new_centers = centers.copy()
        for cluster in range(k):
            members = labels == cluster
            if members.any():
                new_centers[cluster] = np.average(points[members], axis=0, weights=weights[members])
        if np.allclose(new_centers, centers, atol=0.01):
            centers = new_centers
            break
        centers = new_centers

    distance2 = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(distance2, axis=1)
    medoids = []
    for cluster in range(k):
        members = np.flatnonzero(labels == cluster)
        if not len(members):
            raise ValueError("Empty access-point cluster")
        local = points[members]
        local_weights = weights[members]
        costs = np.sum(
            np.sqrt(np.sum((local[:, None, :] - local[None, :, :]) ** 2, axis=2))
            * local_weights[None, :],
            axis=1,
        )
        medoids.append(int(members[np.argmin(costs)]))
    return labels, medoids


def choose_clusters(frame: gpd.GeoDataFrame, zone_area_m2: float):
    points = np.array([[point.x, point.y] for point in frame.geometry])
    res_total, work_total = frame["res_m2"].sum(), frame["work_m2"].sum()
    weights = (
        (frame["res_m2"] / res_total if res_total else 0)
        + (frame["work_m2"] / work_total if work_total else 0)
    ).to_numpy(dtype=float)
    unique_count = len(np.unique(points.round(3), axis=0))
    max_k = min(MAX_ACCESS_POINTS, unique_count)
    min_k = 1 if zone_area_m2 < 120_000 or max_k == 1 else 2
    selected = None
    for k in range(min_k, max_k + 1):
        labels, medoids = cluster_access(points, weights, k)
        distances = np.array([
            np.linalg.norm(points[index] - points[medoids[labels[index]]])
            for index in range(len(points))
        ])
        selected = labels, medoids, distances
        if weighted_quantile(distances, weights, 0.9) <= TARGET_COVERAGE_RADIUS_M:
            break
    return (*selected, weights)


def normalized(values: list[float]) -> list[float]:
    total = math.fsum(values)
    if total <= 0:
        return [0.0] * len(values)
    result = [round(value / total, 6) for value in values]
    index = max(range(len(values)), key=lambda item: values[item])
    result[index] = round(result[index] + 1.0 - math.fsum(result), 6)
    return result


def build_access_points(roads_path=ROADS_PATH, graph_path=GRAPH_PATH) -> gpd.GeoDataFrame:
    zones = gpd.read_file(ZONES_PATH).to_crs(METRIC_CRS).sort_values("zone_id")
    stats = pd.read_csv(STATS_PATH)
    roads = physical_roads(roads_path, graph_path)
    units = building_units(zones, stats)
    results = []

    for zone in zones.itertuples():
        zone_units = units[units["zone_id"].eq(zone.zone_id)].copy()
        if zone_units.empty:
            raise ValueError(f"No classified demand units in {zone.zone_id}")
        snapped = snap_units(zone_units, zone.geometry, roads).reset_index(drop=True)
        labels, medoids, distances, combined_weights = choose_clusters(snapped, zone.geometry.area)
        clusters = []
        for cluster, medoid in enumerate(medoids):
            members = labels == cluster
            road = snapped.iloc[medoid]
            member_frame = snapped[members]
            clusters.append({
                "cluster": cluster,
                "geometry": road.geometry,
                "edge_id": road.edge_id,
                "edge_u": road.edge_u,
                "edge_v": road.edge_v,
                "edge_key": road.edge_key,
                "road_name": road.road_name,
                "highway": road.highway,
                "res_m2": float(member_frame["res_m2"].sum()),
                "work_m2": float(member_frame["work_m2"].sum()),
                "source_count": int(members.sum()),
                "res_sources": int(member_frame["source_kind"].eq("res_building").sum()),
                "work_sources": int(member_frame["source_kind"].isin(["work_building", "work_poi"]).sum()),
                "work_buildings": int(member_frame["source_kind"].eq("work_building").sum()),
                "work_pois": int(member_frame["source_kind"].eq("work_poi").sum()),
                "mean_snap_m": float(np.average(member_frame["snap_distance_m"], weights=combined_weights[members])),
                "max_snap_m": float(member_frame["snap_distance_m"].max()),
                "coverage_radius_m": float(distances[members].max()),
                "coverage_p90_m": weighted_quantile(
                    distances[members], combined_weights[members], 0.9
                ),
                "importance": float(combined_weights[members].sum()),
            })
        clusters.sort(key=lambda item: (-item["importance"], item["road_name"], item["edge_id"]))
        departure_weights = normalized([cluster["res_m2"] for cluster in clusters])
        arrival_weights = normalized([cluster["work_m2"] for cluster in clusters])

        for number, (cluster, departure, arrival) in enumerate(
            zip(clusters, departure_weights, arrival_weights), start=1
        ):
            if departure and arrival:
                role, label = "mixed", "смешанный доступ"
            elif departure:
                role, label = "residential", "жилой выезд"
            else:
                role, label = "work", "рабочий въезд"
            road_label = cluster["road_name"] or cluster["highway"]
            results.append({
                "access_id": f"{zone.zone_id}_A{number:02d}",
                "zone_id": zone.zone_id,
                "zone_name": zone.name,
                "name": f"{label}: {road_label}",
                "role": role,
                "departure_weight": departure,
                "arrival_weight": arrival,
                "res_weight_m2": round(cluster["res_m2"], 1),
                "work_weight_m2": round(cluster["work_m2"], 1),
                "source_count": cluster["source_count"],
                "res_sources": cluster["res_sources"],
                "work_sources": cluster["work_sources"],
                "work_buildings": cluster["work_buildings"],
                "work_pois": cluster["work_pois"],
                "edge_id": cluster["edge_id"],
                "edge_u": cluster["edge_u"],
                "edge_v": cluster["edge_v"],
                "edge_key": cluster["edge_key"],
                "road_name": cluster["road_name"],
                "highway": cluster["highway"],
                "mean_snap_m": round(cluster["mean_snap_m"], 1),
                "max_snap_m": round(cluster["max_snap_m"], 1),
                "coverage_radius_m": round(cluster["coverage_radius_m"], 1),
                "coverage_p90_m": round(cluster["coverage_p90_m"], 1),
                "status": "draft",
                "basis": "Автоматически по площади зданий; POI=250 м² только для распределения внутри зоны; требуется ручная проверка",
                "geometry": cluster["geometry"],
            })

    result = gpd.GeoDataFrame(results, geometry="geometry", crs=METRIC_CRS)
    return result.to_crs(4326)


def recalculate_fixed_points(
    points_path: Path, roads_path=ROADS_PATH, graph_path=GRAPH_PATH
) -> gpd.GeoDataFrame:
    """Recalculate weights while preserving manually reviewed point locations."""
    zones = gpd.read_file(ZONES_PATH).to_crs(METRIC_CRS).sort_values("zone_id")
    stats = pd.read_csv(STATS_PATH)
    roads = physical_roads(roads_path, graph_path)
    units = building_units(zones, stats)
    fixed = gpd.read_file(points_path).to_crs(METRIC_CRS)
    required = {"access_id", "zone_id"}
    if not required.issubset(fixed.columns):
        raise ValueError(f"Manual points need fields: {sorted(required)}")
    if fixed["access_id"].isna().any() or fixed["access_id"].duplicated().any():
        raise ValueError("Manual access_id values must be present and unique")
    if set(fixed["zone_id"]) != set(zones["zone_id"]):
        raise ValueError("Manual points must cover every zone")

    results = []
    for zone in zones.itertuples():
        zone_points = fixed[fixed["zone_id"].eq(zone.zone_id)].copy()
        zone_units = units[units["zone_id"].eq(zone.zone_id)].copy()
        if zone_points.empty or zone_units.empty:
            raise ValueError(f"Missing points or demand units in {zone.zone_id}")

        # Snap the reviewed locations exactly to the detailed road geometry.
        local_roads = roads[roads.geometry.intersects(zone.geometry.buffer(ROAD_ZONE_BUFFER_M))]
        if local_roads.empty:
            local_roads = roads
        access_records = []
        for point in zone_points.itertuples():
            distances = local_roads.geometry.distance(point.geometry)
            road = local_roads.loc[distances.idxmin()]
            snapped = road.geometry.interpolate(road.geometry.project(point.geometry))
            status = getattr(point, "status", None)
            access_records.append({
                "access_id": point.access_id,
                "status": status if status not in (None, "", "nan") else "manual",
                "geometry": snapped,
                "point_snap_m": float(point.geometry.distance(snapped)),
                "edge_id": road["edge_id"],
                "edge_u": road["u"],
                "edge_v": road["v"],
                "edge_key": road["key"],
                "road_name": first_tag(road["name"]),
                "highway": first_tag(road["highway"], "road"),
            })
        access = gpd.GeoDataFrame(access_records, geometry="geometry", crs=METRIC_CRS)

        # Buildings are first snapped to roads, then assigned to the nearest
        # reviewed access location. This keeps the manual geometry fixed while
        # reproducing the original building-based weighting method.
        sources = snap_units(zone_units, zone.geometry, roads).reset_index(drop=True)
        source_xy = np.array([[item.x, item.y] for item in sources.geometry])
        access_xy = np.array([[item.x, item.y] for item in access.geometry])
        distance_matrix = np.sqrt(
            np.sum((source_xy[:, None, :] - access_xy[None, :, :]) ** 2, axis=2)
        )
        assignments = np.argmin(distance_matrix, axis=1)
        res_total, work_total = sources["res_m2"].sum(), sources["work_m2"].sum()
        combined_weights = (
            (sources["res_m2"] / res_total if res_total else 0)
            + (sources["work_m2"] / work_total if work_total else 0)
        ).to_numpy(dtype=float)

        clusters = []
        for index, access_point in access.iterrows():
            members = assignments == index
            member_frame = sources[members]
            member_weights = combined_weights[members]
            member_distances = distance_matrix[members, index]
            has_members = bool(members.any())
            clusters.append({
                **access_point.to_dict(),
                "res_m2": float(member_frame["res_m2"].sum()),
                "work_m2": float(member_frame["work_m2"].sum()),
                "source_count": int(members.sum()),
                "res_sources": int(member_frame["source_kind"].eq("res_building").sum()),
                "work_sources": int(member_frame["source_kind"].isin(["work_building", "work_poi"]).sum()),
                "work_buildings": int(member_frame["source_kind"].eq("work_building").sum()),
                "work_pois": int(member_frame["source_kind"].eq("work_poi").sum()),
                "mean_snap_m": float(np.average(
                    member_frame["snap_distance_m"], weights=member_weights
                )) if has_members else 0.0,
                "max_snap_m": float(member_frame["snap_distance_m"].max()) if has_members else 0.0,
                "coverage_radius_m": float(member_distances.max()) if has_members else 0.0,
                "coverage_p90_m": weighted_quantile(
                    member_distances, member_weights, 0.9
                ) if has_members else 0.0,
            })

        departure_weights = normalized([item["res_m2"] for item in clusters])
        arrival_weights = normalized([item["work_m2"] for item in clusters])
        for cluster, departure, arrival in zip(
            clusters, departure_weights, arrival_weights
        ):
            if departure and arrival:
                role, label = "mixed", "смешанный доступ"
            elif departure:
                role, label = "residential", "жилой выезд"
            elif arrival:
                role, label = "work", "рабочий въезд"
            else:
                role, label = "unused", "точка без назначенных объектов"
            road_label = cluster["road_name"] or cluster["highway"]
            results.append({
                "access_id": cluster["access_id"],
                "zone_id": zone.zone_id,
                "zone_name": zone.name,
                "name": f"{label}: {road_label}",
                "role": role,
                "departure_weight": departure,
                "arrival_weight": arrival,
                "res_weight_m2": round(cluster["res_m2"], 1),
                "work_weight_m2": round(cluster["work_m2"], 1),
                "source_count": cluster["source_count"],
                "res_sources": cluster["res_sources"],
                "work_sources": cluster["work_sources"],
                "work_buildings": cluster["work_buildings"],
                "work_pois": cluster["work_pois"],
                "edge_id": cluster["edge_id"],
                "edge_u": cluster["edge_u"],
                "edge_v": cluster["edge_v"],
                "edge_key": cluster["edge_key"],
                "road_name": cluster["road_name"],
                "highway": cluster["highway"],
                "point_snap_m": round(cluster["point_snap_m"], 2),
                "mean_snap_m": round(cluster["mean_snap_m"], 1),
                "max_snap_m": round(cluster["max_snap_m"], 1),
                "coverage_radius_m": round(cluster["coverage_radius_m"], 1),
                "coverage_p90_m": round(cluster["coverage_p90_m"], 1),
                "status": cluster["status"],
                "basis": "Положение проверено вручную; веса пересчитаны по зданиям, POI и контексту landuse",
                "geometry": cluster["geometry"],
            })

    result = gpd.GeoDataFrame(results, geometry="geometry", crs=METRIC_CRS)
    return result.sort_values(["zone_id", "access_id"]).to_crs(4326)


def validate(points: gpd.GeoDataFrame) -> None:
    stats = pd.read_csv(STATS_PATH).set_index("zone")
    if points["access_id"].duplicated().any():
        raise ValueError("Duplicate access_id")
    if set(points["zone_id"]) != set(stats.index):
        raise ValueError("Access points do not cover every zone")
    for zone_id, group in points.groupby("zone_id"):
        if not 1 <= len(group) <= MAX_ACCESS_POINTS:
            raise ValueError(f"Unexpected number of access points for {zone_id}")
        expected_departure = 1.0 if stats.loc[zone_id, "res_floor_m2"] > 0 else 0.0
        work_column = "work_equivalent_m2" if "work_equivalent_m2" in stats else "work_floor_m2"
        expected_arrival = 1.0 if stats.loc[zone_id, work_column] > 0 else 0.0
        if not math.isclose(group["departure_weight"].sum(), expected_departure, abs_tol=1e-6):
            raise ValueError(f"Departure weights do not sum correctly for {zone_id}")
        if not math.isclose(group["arrival_weight"].sum(), expected_arrival, abs_tol=1e-6):
            raise ValueError(f"Arrival weights do not sum correctly for {zone_id}")
    numeric = points[["departure_weight", "arrival_weight", "mean_snap_m", "max_snap_m"]]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Access-point attributes must be finite")


def write_outputs(
    points: gpd.GeoDataFrame,
    *,
    roads_path=ROADS_PATH,
    graph_path=GRAPH_PATH,
    geojson_path=GEOJSON_PATH,
    csv_path=CSV_PATH,
    preview_path=PREVIEW_PATH,
) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    document = json.loads(points.to_json(drop_id=True))
    geojson_path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    table = points.drop(columns="geometry").copy()
    table["longitude"] = points.geometry.x
    table["latitude"] = points.geometry.y
    table.to_csv(csv_path, index=False, lineterminator="\n")

    zones = gpd.read_file(ZONES_PATH).to_crs(METRIC_CRS)
    roads = physical_roads(roads_path, graph_path)
    metric_points = points.to_crs(METRIC_CRS)
    fig, axis = plt.subplots(figsize=(11, 12))
    zones.plot(ax=axis, facecolor="#f4efe6", edgecolor="#5f5f5f", linewidth=0.8)
    roads.plot(ax=axis, color="#b4b4b4", linewidth=0.45)
    colors = {
        "residential": "#2d7dd2", "work": "#d1495b", "mixed": "#7b2cbf",
        "unused": "#777777",
    }
    for role, group in metric_points.groupby("role"):
        group.plot(ax=axis, color=colors.get(role, "#777777"), markersize=34,
                   label=role, zorder=4)
    for row in metric_points.itertuples():
        axis.annotate(row.access_id, (row.geometry.x, row.geometry.y), xytext=(3, 3),
                      textcoords="offset points", fontsize=6, zorder=5)
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(preview_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roads-stem", default="roads",
        help="Имя roads graphml/gpkg без расширения",
    )
    parser.add_argument(
        "--output-stem", default="zone_access_points",
        help="Имя выходных GeoJSON/CSV без расширения",
    )
    parser.add_argument(
        "--fixed-points", type=Path,
        help="Существующий GeoJSON: сохранить положения и пересчитать атрибуты",
    )
    args = parser.parse_args()
    for value, option in (
        (args.roads_stem, "--roads-stem"),
        (args.output_stem, "--output-stem"),
    ):
        if not value or Path(value).name != value:
            parser.error(f"{option} должен быть простым именем файла")

    roads_path = OSM / f"{args.roads_stem}.gpkg"
    graph_path = OSM / f"{args.roads_stem}.graphml"
    geojson_path = PROCESSED / f"{args.output_stem}.geojson"
    csv_path = PROCESSED / f"{args.output_stem}.csv"
    preview_path = OUTPUTS / f"{args.output_stem}_preview.png"
    for path in (roads_path, graph_path):
        if not path.exists():
            parser.error(f"Не найден дорожный файл: {path}")

    if args.fixed_points:
        fixed_points = args.fixed_points
        if not fixed_points.is_absolute():
            fixed_points = ROOT / fixed_points
        if not fixed_points.exists():
            parser.error(f"Не найден файл ручных точек: {fixed_points}")
        points = recalculate_fixed_points(fixed_points, roads_path, graph_path)
    else:
        points = build_access_points(roads_path, graph_path)
    validate(points)
    write_outputs(
        points,
        roads_path=roads_path,
        graph_path=graph_path,
        geojson_path=geojson_path,
        csv_path=csv_path,
        preview_path=preview_path,
    )
    print(f"Created {len(points)} draft access points for {points['zone_id'].nunique()} zones")
    for zone_id, group in points.groupby("zone_id"):
        print(
            zone_id,
            f"points={len(group)}",
            f"departure={group['departure_weight'].sum():.3f}",
            f"arrival={group['arrival_weight'].sum():.3f}",
            f"max_snap={group['max_snap_m'].max():.1f}m",
        )


if __name__ == "__main__":
    main()

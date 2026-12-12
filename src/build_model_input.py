"""Сборка городского входа: python -m src.build_model_input."""

import ast
import copy
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely import wkt
from shapely.geometry import LineString, Point
from shapely.ops import substring

from src.model import Network
from src.transport_demand.build_periods import (
    CATCHMENTS_PATH, PARAMETERS_PATH, build_zone_periods, load_demand_inputs,
)
from src.transport_demand.od_report import save_od_reports
from src.transport_demand.zone_stats import demand_summary, parameter_registry

ROOT = Path(__file__).resolve().parents[1]
METRIC_CRS = "EPSG:32637"
GRAPH = ROOT / "data/osm/roads_review.graphml"
REFERENCE_GRAPH = ROOT / "data/osm/roads.graphml"
REVIEWED_ACCESS = ROOT / "data/processed/zone_access_points_reviewed.geojson"



def tag_values(value):
    if isinstance(value, str) and value.startswith("["):
        value = ast.literal_eval(value)
    return value if isinstance(value, (list, tuple)) else [value]


def positive_numbers(value, codes=None):
    numbers = []
    for item in tag_values(value):
        try:
            token = str(item).strip()
            if codes and token in codes:
                number = float(codes[token])
            elif token.endswith(" mph"):
                number = float(token[:-4]) * 1.609344
            else:
                number = float(token)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number > 0:
            numbers.append(number)
    return numbers


def directional_tag(tags, name):
    reversed_values = {str(v).lower() for v in tag_values(tags.get("reversed", "False"))}
    if len(reversed_values) == 1:
        suffix = "backward" if reversed_values == {"true"} else "forward"
        key = f"{name}:{suffix}"
        if tags.get(key) is not None:
            return tags[key], key
    return tags.get(name), name


def lane_factor(lanes, config):
    """Скидка на перестроение: доля суммарной пропускной способности направления.

    Берётся из config["lane_change_discount"]["by_lanes"]; для дробного числа
    полос линейная интерполяция; вне диапазона берётся ближайшее значение.
    Если скидка в конфиге не задана, возвращается 1.0 (без скидки).
    """
    table = config.get("lane_change_discount", {}).get("by_lanes")
    if not table:
        return 1.0
    points = sorted((float(key), float(value)) for key, value in table.items())
    if lanes <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if lanes <= x1:
            return y0 + (y1 - y0) * (lanes - x0) / (x1 - x0)
    return points[-1][1]


def edge_capacity(lanes, config):
    """Пропускная способность направления, авто/ч, с учётом скидки на перестроение."""
    return lanes * config["capacity_per_lane_vph"] * lane_factor(lanes, config)


def apply_override(params, override, config):
    """Ручная правка ребра по результатам аудита (model_config.json -> edge_overrides)."""
    params = dict(params)
    if "lanes" in override:
        lanes = float(override["lanes"])
        if not math.isfinite(lanes) or lanes <= 0:
            raise ValueError(f"Неверное число полос в edge_overrides: {override}")
        params["lanes_direction"] = lanes
        params["lanes_source"] = "manual_review"
    if "speed_kph" in override:
        speed = float(override["speed_kph"])
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError(f"Неверная скорость в edge_overrides: {override}")
        params["speed_kph"] = speed
        params["speed_source"] = "manual_review"
    params["capacity_vph"] = edge_capacity(params["lanes_direction"], config)
    return params


def check_overrides(config, edges):
    """Все рёбра из edge_overrides должны существовать в графе."""
    unknown = set(config.get("edge_overrides", {})) - {edge["id"] for edge in edges}
    if unknown:
        raise ValueError(f"В edge_overrides есть рёбра, которых нет в графе: {sorted(unknown)}")


def road_parameters(tags, config):
    classes = tag_values(tags["highway"])
    default_speed = min(config["default_speed_kph"][kind] for kind in classes)
    raw_speed, speed_source = directional_tag(tags, "maxspeed")
    speeds = positive_numbers(raw_speed, config["speed_codes_kph"])
    if not speeds and speed_source != "maxspeed":
        speeds = positive_numbers(tags.get("maxspeed"), config["speed_codes_kph"])
        speed_source = "maxspeed"
    speed = min(speeds) if speeds else default_speed
    speed_source = speed_source if speeds else "highway_default"

    raw_lanes, lanes_source = directional_tag(tags, "lanes")
    lane_numbers = positive_numbers(raw_lanes)
    if not lane_numbers and lanes_source != "lanes":
        lane_numbers = positive_numbers(tags.get("lanes"))
        lanes_source = "lanes"
    lanes = min(lane_numbers) if lane_numbers else 1.0
    if lane_numbers and lanes_source == "lanes":
        if str(tags.get("oneway")).lower() != "true":
            center = max(positive_numbers(tags.get("lanes:both_ways")), default=0)
            lanes = max(1.0, (lanes - center) / 2)
            lanes_source = "lanes_split"
    if not lane_numbers:
        lanes_source = "default_one_lane"
    return {
        "speed_kph": speed,
        "lanes_direction": lanes,
        "capacity_vph": edge_capacity(lanes, config),
        "speed_source": speed_source,
        "lanes_source": lanes_source,
    }


def load_roads(path, config):
    graph = nx.read_graphml(path, force_multigraph=True)
    geographic_nodes = {
        str(node): Point(float(data["x"]), float(data["y"]))
        for node, data in graph.nodes(data=True)
    }
    nodes = dict(zip(geographic_nodes, gpd.GeoSeries(
        list(geographic_nodes.values()), crs=4326).to_crs(METRIC_CRS)))
    raw = sorted(graph.edges(keys=True, data=True), key=lambda item: tuple(map(str, item[:3])))
    geographic_lines = [
        wkt.loads(tags["geometry"]) if "geometry" in tags else
        LineString([geographic_nodes[str(u)], geographic_nodes[str(v)]])
        for u, v, _, tags in raw
    ]
    lines = gpd.GeoSeries(geographic_lines, crs=4326).to_crs(METRIC_CRS)
    edges, geometries = [], {}
    for (u, v, key, tags), line in zip(raw, lines):
        u, v = str(u), str(v)
        if Point(line.coords[-1]).distance(nodes[u]) < Point(line.coords[0]).distance(nodes[u]):
            line = LineString(list(line.coords)[::-1])
        edge_id = f"{u}:{v}:{key}"
        params = road_parameters(tags, config)
        override = config.get("edge_overrides", {}).get(edge_id)
        if override:
            params = apply_override(params, override, config)
        length = float(tags["length"])
        edges.append({"id": edge_id, "u": u, "v": v, "length_m": length,
                      "name": tags.get("name", ""), "highway": tags["highway"],
                      "osmid": tags.get("osmid", ""),
                      "time_s": length / (params["speed_kph"] / 3.6), **params})
        geometries[edge_id] = line
    return graph, nodes, edges, geometries


def direction_vector(text):
    vectors = {
        "на север": (0, 1), "на юг": (0, -1),
        "на восток": (1, 0), "на запад": (-1, 0),
        "на северо-восток": (2 ** -0.5, 2 ** -0.5),
        "на юго-запад": (-2 ** -0.5, -2 ** -0.5),
    }
    return vectors[text.split(",")[0].strip()]


def resolve_point_edges(points_path, config, edges, geometries, reference_graph=REFERENCE_GRAPH):
    """Map legacy measurement bindings to the detailed graph by OSM way and direction."""
    available = {edge["id"] for edge in edges}
    if all(edge_id in available for chosen in config["point_edges"].values() for edge_id in chosen):
        return config
    _, _, reference_edges, reference_geometries = load_roads(reference_graph, config)
    reference_by_id = {edge["id"]: edge for edge in reference_edges}
    detailed_by_id = {edge["id"]: edge for edge in edges}
    with points_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    points = gpd.GeoSeries([
        Point(float(row["долгота"]), float(row["широта"])) for row in rows
    ], crs=4326).to_crs(METRIC_CRS)
    resolved = copy.deepcopy(config)
    for row, point in zip(rows, points):
        point_id = row["id"]
        dx, dy = direction_vector(row["направление"])
        mapped = []
        for legacy_id in config["point_edges"][point_id]:
            if legacy_id in available:
                mapped.append(legacy_id)
                continue
            if legacy_id not in reference_by_id:
                raise ValueError(f"Нет исходного ребра для перепривязки {point_id}: {legacy_id}")
            osmids = set(tag_values(reference_by_id[legacy_id]["osmid"]))
            candidates = []
            for edge_id, edge in detailed_by_id.items():
                if not osmids.intersection(tag_values(edge["osmid"])):
                    continue
                line = geometries[edge_id]
                at = line.project(point)
                start = line.interpolate(max(0, at - 10))
                end = line.interpolate(min(line.length, at + 10))
                vx, vy = end.x - start.x, end.y - start.y
                if not vx and not vy:
                    continue
                cosine = (dx * vx + dy * vy) / math.hypot(vx, vy)
                distance = point.distance(line)
                if distance <= config["max_point_distance_m"] and cosine >= config["min_direction_cosine"]:
                    old_line = reference_geometries[legacy_id]
                    candidates.append((distance, old_line.distance(line), -cosine, edge_id))
            # После новой OSM-выгрузки соседний отрезок той же улицы иногда
            # получает новый way id. Тогда используем геометрию, класс дороги
            # и направление старой проверенной привязки.
            if not candidates:
                old_line = reference_geometries[legacy_id]
                old_classes = set(tag_values(reference_by_id[legacy_id]["highway"]))
                for edge_id, edge in detailed_by_id.items():
                    line = geometries[edge_id]
                    distance = point.distance(line)
                    if distance > config["max_point_distance_m"]:
                        continue
                    at = line.project(point)
                    start = line.interpolate(max(0, at - 10))
                    end = line.interpolate(min(line.length, at + 10))
                    vx, vy = end.x - start.x, end.y - start.y
                    if not vx and not vy:
                        continue
                    cosine = (dx * vx + dy * vy) / math.hypot(vx, vy)
                    if cosine < config["min_direction_cosine"]:
                        continue
                    class_penalty = 0 if old_classes.intersection(tag_values(edge["highway"])) else 1
                    candidates.append((class_penalty, old_line.distance(line), distance, -cosine, edge_id))
            if not candidates:
                raise ValueError(f"Не удалось перепривязать {point_id} к подробной сети")
            mapped.append(min(candidates)[-1])
        if len(mapped) != len(set(mapped)):
            raise ValueError(f"Повторная перепривязка для {point_id}")
        resolved["point_edges"][point_id] = mapped
    return resolved


def bind_points(points_path, boundary_path, config, edges, geometries):
    with points_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(config["point_edges"]):
        raise ValueError("Привязки должны покрывать все направления из points.csv")
    points = gpd.GeoSeries([Point(float(row["долгота"]), float(row["широта"]))
                            for row in rows], crs=4326).to_crs(METRIC_CRS)
    boundary = gpd.read_file(boundary_path).to_crs(METRIC_CRS).geometry.iloc[0]
    edge_by_id = {edge["id"]: edge for edge in edges}
    point_geometries, report = {}, []
    for row, point in zip(rows, points):
        point_id = row["id"]
        chosen = config["point_edges"][point_id]
        if not chosen or len(chosen) != len(set(chosen)):
            raise ValueError(f"Пустая или повторная привязка {point_id}")
        point_geometries[point_id] = point
        dx, dy = direction_vector(row["направление"])
        for edge_id in chosen:
            line = geometries[edge_id]
            at = line.project(point)
            start, end = line.interpolate(max(0, at - 10)), line.interpolate(min(line.length, at + 10))
            vx, vy = end.x - start.x, end.y - start.y
            cosine = (dx * vx + dy * vy) / math.hypot(vx, vy)
            distance = point.distance(line)
            if distance > config["max_point_distance_m"] or cosine < config["min_direction_cosine"]:
                raise ValueError(f"Проверьте положение или направление {point_id}: {edge_id}")
            report.append({"point_id": point_id, "edge_id": edge_id,
                           "road_name": edge_by_id[edge_id]["name"],
                           "direction": row["направление"],
                           "distance_m": round(distance, 3), "direction_cosine": round(cosine, 6),
                           "boundary_distance_m": round(boundary.boundary.distance(point), 3),
                           "note": config.get("point_notes", {}).get(point_id, "")})
    return point_geometries, report


def split_gateways(edges, geometries, points, config):
    """Вставляем узлы ворот в створы, сохраняя физические маршруты."""
    by_id = {edge["id"]: edge for edge in edges}
    zones, nodes = {}, {}
    for zone_id, bindings in config["gateways"].items():
        zone = {"external": True}
        for direction, point_id in bindings.items():
            edge_ids = config["point_edges"][point_id]
            if len(edge_ids) != 1:
                raise ValueError("Для ворот пока нужен один участок на направление")
            edge_id = edge_ids[0]
            edge = by_id[edge_id]
            line = geometries[edge_id]
            # У перекрестка оставляем хотя бы метр модельного участка.
            margin = min(1.0, line.length / 4)
            at = max(margin, min(line.length - margin, line.project(points[point_id])))
            terminal = f"{zone_id}_{direction.upper()}"
            edge["original_u"], edge["original_v"] = edge["u"], edge["v"]
            other = dict(edge)
            other["id"] = f"{edge_id}:outside"
            if direction == "in":
                edge["u"] = terminal
                clipped = substring(line, at, line.length)
                other["v"] = terminal
                outside = substring(line, 0, at)
                zone["departure"] = terminal
            else:
                edge["v"] = terminal
                clipped = substring(line, 0, at)
                other["u"] = terminal
                outside = substring(line, at, line.length)
                zone["arrival"] = terminal
            ratio = clipped.length / line.length
            edge["length_m"] *= ratio
            edge["time_s"] *= ratio
            edge["gateway"] = zone_id
            other["length_m"] *= outside.length / line.length
            other["time_s"] *= outside.length / line.length
            edges.append(other)
            nodes[terminal] = line.interpolate(at)
            geometries[edge_id] = clipped
            geometries[other["id"]] = outside
        zones[zone_id] = zone
    return zones, nodes


def connect_zones(zones_path, edges, nodes, config):
    """Legacy single-centroid connector retained for old experiments."""
    network = nx.DiGraph()
    network.add_edges_from((edge["u"], edge["v"]) for edge in edges)
    core = max(nx.strongly_connected_components(network), key=len)
    zone_frame = gpd.read_file(zones_path).to_crs(METRIC_CRS).sort_values("zone_id")
    zones, report = {}, []
    for row in zone_frame.itertuples():
        candidates = [node for node in sorted(core)
                      if not node.startswith("EXT_") and row.geometry.covers(nodes[node])]
        if not candidates:
            raise ValueError(f"В зоне {row.zone_id} нет узла основной компоненты")
        center = row.geometry.representative_point()
        node = min(candidates, key=lambda key: (center.distance(nodes[key]), key))
        distance = center.distance(nodes[node])
        seconds = distance / (config["connector_speed_kph"] / 3.6)
        zones[row.zone_id] = {"departure": node, "arrival": node,
                              "departure_s": seconds, "arrival_s": seconds, "external": False}
        report.append({"zone_id": row.zone_id, "name": row.name, "node": node,
                       "connector_distance_m": round(distance, 3),
                       "connector_time_s": round(seconds, 3)})
    return zones, report


def connect_reviewed_access(access_path, zones_path, edges, nodes, config):
    """Connect every reviewed access point to its reviewed road segment endpoint."""
    network = nx.DiGraph()
    network.add_edges_from((edge["u"], edge["v"]) for edge in edges)
    core = max(nx.strongly_connected_components(network), key=len)
    zone_frame = gpd.read_file(zones_path).to_crs(METRIC_CRS)
    zone_areas = dict(zip(zone_frame["zone_id"], zone_frame.area))
    zone_names = dict(zip(zone_frame["zone_id"], zone_frame["name"]))
    access = gpd.read_file(access_path).to_crs(METRIC_CRS).sort_values("access_id")
    required = {"access_id", "zone_id", "departure_weight", "arrival_weight", "edge_u", "edge_v"}
    if not required <= set(access.columns):
        raise ValueError(f"В проверенных точках нет полей: {sorted(required - set(access.columns))}")
    if access["access_id"].isna().any() or access["access_id"].duplicated().any():
        raise ValueError("access_id проверенных точек должны быть заполнены и уникальны")
    if set(access["zone_id"]) != set(zone_names):
        raise ValueError("Проверенные точки должны покрывать все транспортные зоны")

    speed_mps = config["connector_speed_kph"] / 3.6
    zones, weights, report = {}, {}, []
    access_counts = Counter(access["zone_id"])
    for row in access.itertuples():
        candidates = [str(node) for node in (row.edge_u, row.edge_v) if str(node) in core]
        if not candidates:
            raise ValueError(f"Точка {row.access_id} не связана с основной компонентой дорог")
        node = min(candidates, key=lambda key: (row.geometry.distance(nodes[key]), key))
        distance = row.geometry.distance(nodes[node])
        seconds = distance / speed_mps
        zones[row.access_id] = {
            "departure": node,
            "arrival": node,
            "departure_s": seconds,
            "arrival_s": seconds,
            "external": False,
            "parent_zone": row.zone_id,
            "access_role": getattr(row, "role", ""),
        }
        if access_counts[row.zone_id] == 1:
            # При единственном подключении местная поездка остается внутри зоны.
            zones[row.access_id]["intrazonal_time_s"] = math.sqrt(zone_areas[row.zone_id] / math.pi) / speed_mps
        weights[row.access_id] = {
            "zone_id": row.zone_id,
            "departure_weight": float(row.departure_weight),
            "arrival_weight": float(row.arrival_weight),
        }
        report.append({
            "access_id": row.access_id,
            "zone_id": row.zone_id,
            "zone_name": zone_names[row.zone_id],
            "node": node,
            "reviewed_edge_id": getattr(row, "edge_id", ""),
            "road_name": getattr(row, "road_name", ""),
            "role": getattr(row, "role", ""),
            "departure_weight": float(row.departure_weight),
            "arrival_weight": float(row.arrival_weight),
            "connector_distance_m": round(distance, 3),
            "connector_time_s": round(seconds, 3),
        })
    return zones, weights, report


def expand_demand(demand, access_weights):
    """Split zone-level demand over reviewed access points without changing zonal totals."""
    parent_zones = {item["zone_id"] for item in access_weights.values()}
    result = {}
    for key, weight_key in (("departures", "departure_weight"), ("arrivals", "arrival_weight")):
        values = {zone: value for zone, value in demand[key].items() if zone not in parent_zones}
        by_parent = defaultdict(list)
        for access_id, item in access_weights.items():
            parent, weight = item["zone_id"], item[weight_key]
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"Некорректный вес {weight_key} для {access_id}")
            values[access_id] = demand[key][parent] * weight
            by_parent[parent].append(values[access_id])
        for parent, split in by_parent.items():
            if not math.isclose(math.fsum(split), demand[key][parent], rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Веса точек изменили {key} для {parent}")
        result[key] = values
    return result


def expand_periods(periods, access_weights):
    return {period: expand_demand(demand, access_weights) for period, demand in periods.items()}


def validate(data, expected_point_ids=None, expected_periods=None):
    edges, zones = data["edges"], data["zones"]
    edge_ids = [edge["id"] for edge in edges]
    if len(edge_ids) != len(set(edge_ids)):
        raise ValueError("ID ребер повторяются")
    if expected_point_ids is not None and set(data["point_edges"]) != set(expected_point_ids):
        raise ValueError("Привязки не совпадают с шаблоном выгрузки")
    if expected_periods is not None and set(data["periods"]) != set(expected_periods):
        raise ValueError("Периоды не совпадают с шаблоном выгрузки")
    for point, chosen in data["point_edges"].items():
        if not chosen or len(chosen) != len(set(chosen)) or not set(chosen) <= set(edge_ids):
            raise ValueError(f"Неверные ребра для {point}")
    network = Network(edges, zones)
    times = network.free_times()
    matrices = {}
    for period, demand in data["periods"].items():
        if set(demand["departures"]) != set(zones) or set(demand["arrivals"]) != set(zones):
            raise ValueError(f"Набор зон спроса не совпадает за {period}")
        matrices[period] = network.od_matrix(times, demand)
    return network, matrices


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def city_network(*, stats_path=None, calibration_path=None, estimate_internal=True):
    """Собрать дорожный граф и исходные данные спроса."""
    input_dir = ROOT / "data/input"
    config = json.loads((input_dir / "model_config.json").read_text(encoding="utf-8"))
    _, nodes, edges, geometries = load_roads(GRAPH, config)
    check_overrides(config, edges)
    config = resolve_point_edges(input_dir / "points.csv", config, edges, geometries)
    point_geometries, point_report = bind_points(
        input_dir / "points.csv", ROOT / "data/osm/boundary.geojson",
        config, edges, geometries,
    )
    external, terminal_nodes = split_gateways(edges, geometries, point_geometries, config)
    nodes.update(terminal_nodes)
    zones, access_weights, zone_report = connect_reviewed_access(
        REVIEWED_ACCESS, ROOT / "data/processed/zones_primary.geojson", edges, nodes, config)
    zones.update(external)
    by_id = {edge["id"]: edge for edge in edges}
    capacities = {
        gate: {direction: by_id[config["point_edges"][point][0]]["capacity_vph"]
               for direction, point in points.items()}
        for gate, points in config["gateways"].items()
    }
    context = load_demand_inputs(config["gateways"], capacities, stats_path, calibration_path,
                                 estimate_internal=estimate_internal)
    data = {"edges": edges, "zones": zones, "access_weights": access_weights,
            "point_edges": config["point_edges"]}
    return data, context, (config, geometries), (point_report, zone_report)


def write_input(data):
    """Сохранить выбранный вход отдельно от базового."""
    path = ROOT / "data/processed/model_input_calibrated.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + chr(10), encoding="utf-8")


def source_sha256(path):
    """Хеш текстового исходника с одинаковыми окончаниями строк на всех ОС."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    input_dir, processed = ROOT / "data" / "input", ROOT / "data" / "processed"
    data, context, (config, geometries), (point_report, zone_report) = city_network()
    zone_periods = build_zone_periods(context)
    periods = expand_periods(zone_periods, data["access_weights"])
    sources = [GRAPH, input_dir / "model_config.json", processed / "zones_primary.geojson",
               processed / "zone_stats.csv", REVIEWED_ACCESS,
               processed / "building_classification_reviewed.geojson",
               input_dir / "points.csv", PARAMETERS_PATH, CATCHMENTS_PATH,
               input_dir / "calibration.csv", input_dir / "flows_template.csv",
               ROOT / "data/osm/boundary.geojson", REFERENCE_GRAPH, Path(__file__),
               ROOT / "src/model.py", ROOT / "src/transport_demand/build_periods.py",
               ROOT / "src/transport_demand/od_report.py", ROOT / "src/transport_demand/zone_stats.py"]
    data.update(periods=periods, metadata={
        "status": "uncalibrated_baseline", "demand_units": "vehicles_per_half_hour",
        "capacity_units": "vehicles_per_hour", "time_units": "seconds",
        "output_units": "vehicles_per_hour", "metric_crs": METRIC_CRS,
        "capacity_per_lane_vph": config["capacity_per_lane_vph"],
        "lane_change_discount": config.get("lane_change_discount", {}).get("by_lanes"),
        "edge_overrides": len(config.get("edge_overrides", {})),
        "connector_speed_kph": config["connector_speed_kph"],
        "internal_trips_0700_0900": context["internal"]["internal"],
        "gateway_demand": config["gateways"],
        "gateway_method": "split_at_measurement",
        "internal_connector_method": "reviewed_access_points_to_reviewed_edge_endpoint",
        "internal_access_points": len(data["access_weights"]),
        "parent_transport_zones": len(context["weights"]),
        "intrazonal_trips": True,
        "intrazonal_method": "distinct_access_points_or_local_single_access",
        "external_transit": False,
        "temporal_profile": "linear_between_p02_hour_midpoints",
        "source_sha256": {path.relative_to(ROOT).as_posix(): source_sha256(path) for path in sources},
    })
    with (input_dir / "flows_template.csv").open(encoding="utf-8-sig", newline="") as stream:
        template = csv.DictReader(stream)
        columns = template.fieldnames
        point_ids = [row["id"] for row in template]
    network, matrices = validate(data, point_ids, columns[1:])
    processed.mkdir(exist_ok=True, parents=True)
    for filename, result in [("model_input.json", data), ("periods.json", periods),
                             ("periods_zone_level.json", zone_periods)]:
        (processed / filename).write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(processed / "point_bindings.csv", point_report)
    write_csv(processed / "zone_connections.csv", zone_report)
    summary, intrazonal = save_od_reports(processed, network, matrices, zone_periods, config["gateways"])
    write_csv(processed / "od_summary.csv", summary)
    write_csv(processed / "intrazonal_demand.csv", intrazonal)
    write_csv(processed / "external_demand.csv", context["gateway_report"])
    zone_stats = pd.read_csv(processed / "zone_stats.csv")
    parameter_registry(zone_stats).to_csv(
        processed / "internal_demand_parameters.csv", index=False, lineterminator="\n")
    internal = context["internal"]
    table = demand_summary(zone_stats).to_dict("records")
    table.extend([
        {"metric": "internal_auto_demand_0700_0900", "estimate": round(internal["internal"], 1),
         "low": round(max(0, internal["sensitivity_low"]), 1), "high": round(internal["sensitivity_high"], 1),
         "unit": "vehicles/2h", "benchmark": round(internal["internal_from_people"], 1),
         "difference_pct": round(100 * (internal["internal_from_people"] / internal["internal"] - 1), 2)
                           if internal["internal"] else "",
         "status": "fleet_residual_scenario"},
        {"metric": "intrazonal_trip_share", "estimate": round(
            summary[-1]["intrazonal"] / summary[-1]["internal_total"], 6)
            if summary[-1]["internal_total"] else 0,
         "unit": "share of internal trips", "status": "estimated_by_gravity"},
    ])
    write_csv(processed / "internal_demand_summary.csv", table)
    # Геометрии пригодятся для просмотра привязок в QGIS.
    layer = gpd.GeoDataFrame([
        {"point_id": row["point_id"], "edge_id": row["edge_id"],
         "geometry": geometries[row["edge_id"]]} for row in point_report
    ], crs=METRIC_CRS).to_crs(4326)
    (processed / "point_bindings.geojson").write_text(layer.to_json() + "\n", encoding="utf-8")
    print(f'Готово: {len(data["edges"])} ребер, {len(data["access_weights"])} точек доступа, '
          f'{len(config["gateways"])} внешних ворот, {len(point_ids)} направлений, {len(periods)} периода')


if __name__ == "__main__":
    main()

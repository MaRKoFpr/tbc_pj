"""Собрать стартовый городской вход из сохранённого дорожного графа."""

import ast
import json
import math

import networkx as nx

from .model import Network
from .transport_demand.build_periods import (
    GATEWAYS, INTERNAL_TRIPS, PROCESSED_DIR, PROJECT_ROOT, build_periods, load_demand_inputs,
)


GRAPH = PROJECT_ROOT / "data" / "osm" / "roads.graphml"
MODEL_INPUT = PROCESSED_DIR / "model_input.json"
DEFAULT_SPEED = {
    "secondary": 50, "secondary_link": 35, "tertiary": 35, "tertiary_link": 30,
    "residential": 25, "unclassified": 25, "living_street": 20,
}
CAPACITY_PER_LANE = 900  # Стартовое допущение, авто/ч на полосу.

# По одному общему узлу выезда и въезда на район. Время примыкания пока нулевое.
DISTRICT_NODES = {
    "Z01": "256594165",  # Якорная и Речная
    "Z02": "286659865",  # Новый бульвар и Академика Лаврентьева
    "Z04": "1306013068",  # Промышленный проезд
    "Z05": "1301903958",  # Молодёжная и Гранитный тупик
    "Z06": "1255552381",  # Парковая и Сельхозшкола
    "Z07": "253377827",  # Октябрьская и Северная
    "Z08": "253369947",  # Первомайская и Научный переулок
}

# Узлы на внешней стороне соответствующего направления проезда.
GATE_NODES = {
    "EXT_P02": ("5309971818", "5771500163"),
    "EXT_P03": ("3206181601", "3206416176"),
    "EXT_P06": ("3214656095", "3214656072"),
}

# Ключи (u:v:key) выбраны по геометрии, улице и направлению. На развязках
# привязки стартовые: особенно P02, P03, P06, P08, P13 и P14.
POINT_PAIRS = {
    "P01": ("60452055:253377824:0", "253377824:60452055:0"),
    "P02": ("3904042517:5771500163:0", "5309971818:1748352914:0"),
    "P03": ("3206181581:3206416176:0", "3206181594:3206415783:0"),
    "P04": ("522056980:286659865:0", "286659865:522056980:0"),
    "P05": ("72427745:60450990:0", "60450990:72427745:0"),
    "P06": ("3214655868:3214656072:0", "3214656095:4719968106:0"),
    "P07": ("1301923634:254402186:0", "254402186:1301923634:0"),
    "P08": ("4398670561:3226356159:0", "3226356198:3226356572:0"),
    "P09": ("4194436956:2065626746:0", "2065626746:4194436956:0"),
    "P10": ("60450990:253369947:0", "253369947:60450990:0"),
    "P11": ("77561368:178117117:0", "178117117:77561368:0"),
    "P12": ("243320101:27782989:0", "27782989:243320101:0"),
    "P13": ("1327575055:3214653504:0", "3214653551:4397856138:0"),
    "P14": ("3894566202:3904042517:0", "5309971811:1306013066:0"),
    "P15": ("254400355:522056980:0", "522056980:254400355:0"),
}


def tag_values(value):
    return ast.literal_eval(value) if value.startswith("[") else [value]


def number_tag(tags, name):
    values = tag_values(tags.get(name, ""))
    return min((int(value) for value in values if str(value).isdigit() and int(value) > 0), default=None)


def road_parameters(tags):
    direction = {"True": "backward", "False": "forward"}.get(tags.get("reversed"))
    default_speed = min(DEFAULT_SPEED.get(road, 25) for road in tag_values(tags["highway"]))
    speed = (number_tag(tags, f"maxspeed:{direction}") or number_tag(tags, "maxspeed") or default_speed)
    lanes = number_tag(tags, f"lanes:{direction}")
    if lanes is None:
        total = number_tag(tags, "lanes")
        lanes = (total or 1) if tags["oneway"] == "True" else max(1, (total or 2) // 2)
    return 3.6 * float(tags["length"]) / speed, lanes * CAPACITY_PER_LANE


def city_input(internal_trips, calibration, weights):
    graph = nx.read_graphml(GRAPH, force_multigraph=True)
    if set(weights) != set(DISTRICT_NODES) or GATEWAYS.keys() != GATE_NODES.keys():
        raise ValueError("Привязки районов и ворот должны совпадать со спросом")
    edges = []
    for source, target, key, tags in graph.edges(keys=True, data=True):
        time, capacity = road_parameters(tags)
        edges.append({"id": f"{source}:{target}:{key}", "u": source, "v": target,
                      "time_s": time, "capacity_vph": capacity})
    zones = {name: {"departure": node, "arrival": node} for name, node in DISTRICT_NODES.items()}
    zones.update({name: {"departure": departure, "arrival": arrival, "external": True}
                  for name, (departure, arrival) in GATE_NODES.items()})
    point_edges = {site + direction: [edge] for site, pair in POINT_PAIRS.items()
                   for direction, edge in zip("AB", pair)}
    missing_edges = {edge for ids in point_edges.values() for edge in ids} - {edge["id"] for edge in edges}
    if missing_edges:
        raise ValueError(f"Рёбра точек отсутствуют в графе: {sorted(missing_edges)}")
    for origin, row in zip(zones, Network(edges, zones).free_times()):
        for destination, duration in zip(zones, row):
            if origin != destination and not (origin in GATE_NODES and destination in GATE_NODES):
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"Нет маршрута между {origin} и {destination}")
    return {"edges": edges, "zones": zones, "periods": build_periods(internal_trips, calibration, weights),
            "point_edges": point_edges}


def write_input(data, path=MODEL_INPUT):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_input(city_input(INTERNAL_TRIPS, *load_demand_inputs()))
    print(MODEL_INPUT)

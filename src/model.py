"""Автомобильный MVP. Запуск: python -m src.model data/processed/model_input.json."""

import csv
import json
import math
import sys
from collections import defaultdict
from heapq import heappop, heappush
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def shortest_paths(start, adjacency, costs):
    distance = {start: 0.0}
    previous = {}
    queue = [(0.0, start)]
    while queue:
        value, node = heappop(queue)
        if value != distance[node]:
            continue
        for end, edge in adjacency[node]:
            candidate = value + costs[edge]
            if candidate < distance.get(end, math.inf):
                distance[end] = candidate
                previous[end] = (node, edge)
                heappush(queue, (candidate, end))
    return distance, previous


def gravity(zones, times, departures, arrivals, gamma=2):
    """Обратная степень времени и попеременная балансировка."""
    zone_ids = list(zones)
    rows = [float(departures.get(zone, 0)) for zone in zones]
    cols = [float(arrivals.get(zone, 0)) for zone in zones]
    if any(not math.isfinite(x) or x < 0 for x in rows + cols):
        raise ValueError("Суммы спроса должны быть конечными и неотрицательными")
    if not math.isclose(sum(rows), sum(cols), rel_tol=1e-9):
        raise ValueError("Общие отправления и прибытия должны совпадать")
    size = len(zones)
    matrix = [
        [times[i][j] ** -gamma if rows[i] and cols[j] and
         0 < times[i][j] < math.inf else 0.0 for j in range(size)]
        for i in range(size)
    ]
    for _ in range(2000):
        for i, target in enumerate(rows):
            total = sum(matrix[i])
            if target and not total:
                raise ValueError(f"Нет допустимых назначений из {zone_ids[i]}")
            if total:
                matrix[i] = [x * (target / total) for x in matrix[i]]
        for j, target in enumerate(cols):
            total = sum(row[j] for row in matrix)
            if target and not total:
                raise ValueError(f"Нет допустимых отправлений в {zone_ids[j]}")
            if total:
                for row in matrix:
                    row[j] *= target / total
        if all(abs(sum(row) - target) <= 1e-10 * max(1, target)
               for row, target in zip(matrix, rows)):
            return matrix
    raise ValueError("Балансировка OD не сошлась. Проверьте суммы и допустимые пары.")


class Network:
    def __init__(self, edges, zones, *, gamma=2, only_turns=None, period_delays=None):
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("Показатель гравитационной модели должен быть положительным")
        self.edges = edges
        self.zones = zones
        self.gamma = gamma
        self.adjacency = defaultdict(list)
        only_turns = only_turns or {}
        by_id = {edge["id"]: i for i, edge in enumerate(edges)}
        self.period_delays = {}
        for period, delays in (period_delays or {}).items():
            if any(not math.isfinite(delay) or delay < 0 for delay in delays.values()):
                raise ValueError("Поправки времени должны быть конечными и неотрицательными")
            vector = [0.0] * len(edges)
            for edge_id, delay in delays.items():
                vector[by_id[edge_id]] = delay
            self.period_delays[period] = vector
        restricted_nodes = {edge_id: f"@after:{edge_id}" for edge_id in only_turns}
        for index, edge in enumerate(edges):
            if any(not math.isfinite(edge[key]) or edge[key] <= 0
                   for key in ("time_s", "capacity_vph")):
                raise ValueError("Время и пропускная способность должны быть положительными")
            self.adjacency[edge["u"]].append((restricted_nodes.get(edge["id"], edge["v"]), index))
        for incoming, outgoing in only_turns.items():
            index = by_id[outgoing]
            edge = edges[index]
            if edges[by_id[incoming]]["v"] != edge["u"]:
                raise ValueError(f"Рёбра поворота {incoming} → {outgoing} не соединены")
            self.adjacency[restricted_nodes[incoming]].append(
                (restricted_nodes.get(outgoing, edge["v"]), index))

    def free_times(self):
        costs = [edge["time_s"] for edge in self.edges]
        result = []
        for origin, start in self.zones.items():
            distances, _ = shortest_paths(start["departure"], self.adjacency, costs)
            result.append([
                start.get("intrazonal_time_s", math.inf) if origin == destination else
                math.inf if start.get("external") and end.get("external") else
                distances.get(end["arrival"], math.inf)
                + start.get("departure_s", 0) + end.get("arrival_s", 0)
                for destination, end in self.zones.items()
            ])
        return result

    def od_matrix(self, times, demand):
        matrix = gravity(self.zones, times, demand["departures"], demand["arrivals"], self.gamma)
        zone_ids = list(self.zones)
        for i, origin in enumerate(zone_ids):
            for j, destination in enumerate(zone_ids):
                trips = matrix[i][j]
                if not math.isfinite(trips) or trips < 0:
                    raise ValueError(f"Некорректный спрос OD {origin} -> {destination}")
                if trips and not 0 < times[i][j] < math.inf:
                    raise ValueError(f"Недоступная пара OD {origin} -> {destination}")
        for key, totals in (("departures", map(math.fsum, matrix)),
                            ("arrivals", map(math.fsum, zip(*matrix)))):
            for zone, total in zip(zone_ids, totals):
                if not math.isclose(total, demand[key].get(zone, 0), rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(f"Не сохранился спрос {key} для {zone}")
        return matrix

    def costs(self, flows, *, period=None):
        # Потоки внутри расчёта измеряются в машинах за получас.
        times = [edge["time_s"] * (1 + 0.15 * (2 * flow / edge["capacity_vph"]) ** 4)
                 for edge, flow in zip(self.edges, flows)]
        delays = self.period_delays.get(period)
        return times if delays is None else [time + delay for time, delay in zip(times, delays)]

    def assign(self, matrix, costs):
        flows = [0.0] * len(self.edges)
        shortest_total = 0.0
        for start, row in zip(self.zones.values(), matrix):
            if not any(row):
                continue
            source = start["departure"]
            distance, previous = shortest_paths(source, self.adjacency, costs)
            for end, trips in zip(self.zones.values(), row):
                if not trips:
                    continue
                node = end["arrival"]
                shortest_total += trips * distance[node]
                while node != source:
                    node, edge = previous[node]
                    flows[edge] += trips
        return flows, shortest_total

    def equilibrium(self, matrix, tolerance=1e-4, max_iterations=3000, *, period=None):
        flows, _ = self.assign(matrix, self.costs([0] * len(self.edges), period=period))
        for iteration in range(max_iterations + 1):
            costs = self.costs(flows, period=period)
            target, shortest = self.assign(matrix, costs)
            total = sum(flow * cost for flow, cost in zip(flows, costs))
            gap = max(0, 1 - shortest / total) if total else 0
            if gap <= tolerance:
                return flows, gap, iteration
            if iteration == max_iterations:
                break

            direction = [y - x for x, y in zip(flows, target)]
            low, high = 0.0, 1.0
            for _ in range(36):
                step = (low + high) / 2
                trial = [x + step * d for x, d in zip(flows, direction)]
                derivative = sum(d * c for d, c in zip(direction, self.costs(trial, period=period)))
                if derivative < 0:
                    low = step
                else:
                    high = step
            flows = [x + ((low + high) / 2) * d for x, d in zip(flows, direction)]
        raise RuntimeError(f"Равновесие не достигнуто, relative gap = {gap:.6g}")


def run(data, output, *, progress=False):
    network = Network(data["edges"], data["zones"], gamma=data.get("od_gamma", 2),
                      only_turns=data.get("only_turns"), period_delays=data.get("period_delays"))
    times = network.free_times()
    edge_index = {edge["id"]: index for index, edge in enumerate(network.edges)}
    if len(edge_index) != len(network.edges):
        raise ValueError("ID рёбер должны быть уникальны")
    with (INPUT_DIR / "flows_template.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    periods = columns[1:]
    edge_rows = []
    if progress:
        from tqdm import tqdm

        periods = tqdm(periods, desc="Городской расчёт", unit="получас")
    for period in periods:
        demand = data["periods"][period]
        matrix = network.od_matrix(times, demand)
        flows, gap, iterations = network.equilibrium(matrix, period=period)
        message = f"{period}: {iterations} iterations, relative gap={gap:.6g}"
        if progress:
            tqdm.write(message)
        else:
            print(message)
        edge_rows.extend(
            {"edge_id": edge["id"], "period": period,
             "flow_vehicles_per_half_hour": round(flow, 6)}
            for edge, flow in zip(network.edges, flows))
        for row in rows:
            edges = data["point_edges"][row["id"]]
            if not edges or len(edges) != len(set(edges)):
                raise ValueError(f"Некорректная привязка {row['id']}")
            row[period] = round(2 * sum(flows[edge_index[edge]] for edge in edges), 3)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with output.with_name("edge_flows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["edge_id", "period", "flow_vehicles_per_half_hour"],
            lineterminator="\n")
        writer.writeheader()
        writer.writerows(edge_rows)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    OUTPUT_DIR.mkdir(exist_ok=True)
    run(json.loads(path.read_text(encoding="utf-8-sig")), OUTPUT_DIR / "flows.csv", progress=True)

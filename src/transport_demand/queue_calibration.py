"""Fit a local queue's effective discharge to two observed lengths."""

import csv
import json
import math
from pathlib import Path

from .build_periods import INPUT_DIR


def load_queue_observation():
    return json.loads((INPUT_DIR / "queue_observation.json").read_text(encoding="utf-8"))


def minute_of_day(value):
    hour, minute = map(int, value.split(":"))
    return 60 * hour + minute


def calibrate_queue(edge_flows_path):
    observation = load_queue_observation()
    start, end = (minute_of_day(observation[key]) for key in ("start", "end"))
    duration = (end - start) / 60
    spacing = observation["vehicle_spacing_m"]
    if duration <= 0 or spacing <= 0:
        raise ValueError("Для калибровки очереди нужны положительные интервал и длина на машину")

    inflow = coverage = 0.0
    with Path(edge_flows_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["edge_id"] != observation["edge_id"]:
                continue
            period_start = minute_of_day(row["period"])
            overlap = max(0, min(end, period_start + 30) - max(start, period_start))
            coverage += overlap / 60
            inflow += float(row["flow_vehicles_per_half_hour"]) * overlap / 30
    if not math.isclose(coverage, duration):
        raise ValueError("Интервал наблюдения очереди должен быть покрыт потоками по подходу")

    accumulation = (observation["end_length_m"] - observation["start_length_m"]) / spacing / duration
    inflow_vph = inflow / duration
    discharge = inflow_vph - accumulation
    if discharge < 0:
        raise ValueError("Расчётный приток меньше наблюдаемого накопления в очереди")
    return {**observation, "duration_hours": duration, "inflow_vph": inflow_vph,
            "accumulation_vph": accumulation, "effective_discharge_vph": discharge}


# The observed westbound approach, ordered from the stop line upstream.
APPROACH = (
    "5309971814:1748352914:0", "3226141968:5309971814:0",
    "3226141969:3226141968:0", "1814603866:3226141969:0",
    "13882839929:1814603866:0", "1814603867:13882839929:0",
    "5334451050:1814603867:0", "1306013062:5334451050:0",
    "1306013060:1306013062:0", "5334451045:1306013060:0",
    "13985119984:5334451045:0", "9735757464:13985119984:0",
)
NOMINAL_SPEED_KPH = 15


def map_slowdown(edges, observation):
    by_id = {edge["id"]: edge for edge in edges}
    approach = [by_id[key] for key in APPROACH]
    if any(upstream["v"] != downstream["u"] for downstream, upstream in zip(approach, approach[1:])):
        raise ValueError("Цепочка рёбер наблюдаемого подхода разорвана")

    footprints = {}
    for key in ("start", "end"):
        snapshot = minute_of_day(observation[key])
        slot = snapshot // 30 * 30
        period = f"{slot // 60:02d}:{slot % 60:02d}"
        remaining = observation[f"{key}_length_m"]
        coverage = []
        for edge in approach:
            if remaining <= 0:
                break
            covered = min(edge["length_m"], remaining)
            coverage.append({"edge_id": edge["id"], "covered_m": covered,
                             "free_s": covered * edge["time_s"] / edge["length_m"]})
            remaining -= covered
        if remaining > 1e-6:
            raise ValueError("Наблюдение длиннее сопоставленного подхода")
        footprints[period] = coverage
    return footprints


def make_delays(footprints, speed):
    return {period: {edge["edge_id"]: max(0, 3.6 * edge["covered_m"] / speed - edge["free_s"])
                     for edge in coverage}
            for period, coverage in footprints.items()}

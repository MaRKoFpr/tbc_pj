"""Рассчитать спрос по получасам для заданных объёмов внутренних поездок."""

import csv
import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

HOURS = ("07:00-08:00", "08:00-09:00")
HALF_HOURS = (("07:00", "07:30"), ("08:00", "08:30"))
INTERNAL_TRIPS = dict.fromkeys(HOURS, 4000)
GATEWAYS = {
    "EXT_P02": {"OUT": "P02A", "IN": "P02B"},
    "EXT_P03": {"OUT": (956, 1042), "IN": (400, 563)},
    "EXT_P06": {"OUT": (956, 1042), "IN": (400, 563)},
}


def load_demand_inputs():
    with (INPUT_DIR / "calibration.csv").open(encoding="utf-8-sig", newline="") as stream:
        calibration = {
            row["id"]: [float(row[hour]) for hour in HOURS]
            for row in csv.DictReader(stream)
        }
    with (PROCESSED_DIR / "zone_stats.csv").open(encoding="utf-8-sig", newline="") as stream:
        weights = {
            row["zone"]: (float(row["res_share"]), float(row["work_share"]))
            for row in csv.DictReader(stream)
        }
    return calibration, weights


def period_demand(hour_index, internal_vph, calibration, weights, *, external_in_scale=1.0, external_out_scale=1.0):
    """Рассчитать машины за полчаса без округления долей по районам."""
    departures = {}
    arrivals = {}
    for gate, flows in GATEWAYS.items():
        out_flow, in_flow = flows["OUT"], flows["IN"]
        if isinstance(out_flow, str):
            out_flow, in_flow = calibration[out_flow], calibration[in_flow]
            departures[gate] = in_flow[hour_index] / 2
            arrivals[gate] = out_flow[hour_index] / 2
        else:
            departures[gate] = in_flow[hour_index] * external_in_scale / 2
            arrivals[gate] = out_flow[hour_index] * external_out_scale / 2

    internal_departures = internal_vph / 2 + sum(arrivals.values())
    internal_arrivals = internal_vph / 2 + sum(departures.values())
    res_total = sum(res for res, _ in weights.values())
    work_total = sum(work for _, work in weights.values())
    for district, (res, work) in weights.items():
        departures[district] = internal_departures * res / res_total
        arrivals[district] = internal_arrivals * work / work_total
    if not math.isclose(sum(departures.values()), sum(arrivals.values()), rel_tol=1e-9):
        raise ValueError(f"Спрос за {HOURS[hour_index]} не сбалансирован")
    return {"departures": departures, "arrivals": arrivals}


def build_periods(internal_trips, calibration, weights, *, external_in_scale=1.0, external_out_scale=1.0):
    periods = {}
    for index, hour in enumerate(HOURS):
        demand = period_demand(
            index, internal_trips[hour], calibration, weights,
            external_in_scale=external_in_scale, external_out_scale=external_out_scale,
        )
        periods.update(dict.fromkeys(HALF_HOURS[index], demand))
    return periods


def main():
    periods = build_periods(INTERNAL_TRIPS, *load_demand_inputs())
    path = PROCESSED_DIR / "periods.json"
    path.write_text(json.dumps(periods, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, demand in periods.items():
        print(name, "отправления:", round(sum(demand["departures"].values()), 2),
              "прибытия:", round(sum(demand["arrivals"].values()), 2))


if __name__ == "__main__":
    main()

"""Спрос по зонам и воротам в машинах за получас."""

import csv
import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PARAMETERS_PATH = INPUT_DIR / "demand_parameters.csv"
CATCHMENTS_PATH = INPUT_DIR / "gateway_catchments.csv"
MEASURED_GATE = "EXT_P02"
HOURS = ("07:00-08:00", "08:00-09:00")
HALF_HOURS = ("07:00", "07:30", "08:00", "08:30")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_parameters(path=PARAMETERS_PATH):
    parameters = {}
    for row in read_rows(path):
        name = row["parameter"]
        low, value, high = (float(row[key]) for key in ("low", "value", "high"))
        if name in parameters or not (0 <= low <= value <= high < math.inf):
            raise ValueError(f"Некорректный диапазон параметра {name}")
        if row["unit"].startswith("share") and high > 1:
            raise ValueError(f"Доля {name} должна быть в диапазоне от 0 до 1")
        if row["unit"] == "persons/car" and low < 1:
            raise ValueError("В наполняемость автомобиля входит водитель")
        parameters[name] = {**row, "low": low, "value": value, "high": high}
    return parameters


def hourly_to_half_hours(hourly):
    """Линейный профиль через середины часов с сохранением обоих часовых итогов."""
    first, second = hourly
    if any(not math.isfinite(value) or value < 0 for value in hourly):
        raise ValueError("Часовой спрос должен быть конечным и неотрицательным")
    delta = (second - first) / 8
    # Ограничиваем наклон для резких перепадов, чтобы оба получаса были >= 0.
    delta = math.copysign(min(abs(delta), first / 2, second / 2), delta)
    return dict(zip(HALF_HOURS, (first / 2 - delta, first / 2 + delta,
                                 second / 2 - delta, second / 2 + delta)))


def gateway_demand(calibration, gateways, capacities):
    rows = read_rows(CATCHMENTS_PATH)
    catchments = {row["gateway"]: float(row["catchment_weight"]) for row in rows}
    if len(rows) != len(catchments) or set(catchments) != set(gateways) or any(
        not math.isfinite(weight) or weight <= 0 for weight in catchments.values()
    ):
        raise ValueError("Нужен положительный вес внешнего охвата для каждых ворот")
    report = []
    for gate, points in gateways.items():
        weight_ratio = catchments[gate] / catchments[MEASURED_GATE]
        for direction, point in points.items():
            reference = gateways[MEASURED_GATE][direction]
            capacity_ratio = capacities[gate][direction] / capacities[MEASURED_GATE][direction]
            measured = gate == MEASURED_GATE
            factor = 1.0 if measured else min(weight_ratio, capacity_ratio)
            hourly = calibration[reference]
            for index, (period, vehicles) in enumerate(hourly_to_half_hours(hourly).items()):
                report.append({
                    "period": period, "gateway": gate, "direction": direction,
                    "point_id": point, "vehicles_per_half_hour": vehicles * factor,
                    "source": "calibration.csv" if measured else "catchment_and_direction_capacity",
                    "half_hour_method": "linear_profile_from_hourly_counts",
                    "reference_point": reference, "reference_hour": HOURS[index // 2],
                    "reference_hour_vehicles": hourly[index // 2],
                    "catchment_ratio": weight_ratio, "capacity_ratio": capacity_ratio,
                    "factor": factor, "direction_capacity_vph": capacities[gate][direction],
                })
    return report


def internal_estimates(zones, parameters, departures_through_gates):
    population = math.fsum(float(zone["population_est"]) for zone in zones)
    if not math.isfinite(population) or population <= 0:
        raise ValueError("Нужна положительная оценка населения")
    values = {name: row["value"] for name, row in parameters.items()}
    fleet = population * values["passenger_cars_per_1000"] / 1000
    morning = values["morning_share"]
    from_fleet = fleet * values["vehicle_trips_per_car"] * morning
    from_people = (population * values["person_trips_per_resident"] * values["car_mode_share"]
                   / values["car_occupancy"] * morning)
    residents_exiting = departures_through_gates * values["resident_share_of_exit"]
    internal = from_fleet - residents_exiting
    if internal < 0:
        raise ValueError("Оценка поездок жителей меньше выезда. Проверьте параметры спроса")
    # Границы чувствительности по автопарку при фиксированном населении и потоках ворот.
    bounds = []
    for edge, exit_edge in (("low", "high"), ("high", "low")):
        generated = (population * parameters["passenger_cars_per_1000"][edge] / 1000
                     * parameters["vehicle_trips_per_car"][edge] * parameters["morning_share"][edge])
        bounds.append(generated - departures_through_gates * parameters["resident_share_of_exit"][exit_edge])
    return {"population": population, "fleet": fleet, "from_fleet": from_fleet,
            "from_people": from_people, "residents_exiting": residents_exiting,
            "internal": internal, "internal_from_people": from_people - residents_exiting,
            "sensitivity_low": bounds[0], "sensitivity_high": bounds[1]}


def build_zone_periods(context, *, internal_scale=1.0, external_in_scale=1.0,
                       external_out_scale=1.0, internal_trips=None):
    if internal_trips is None:
        internal_trips = context["internal"]["internal"] * internal_scale
    if not math.isfinite(internal_trips) or internal_trips < 0:
        raise ValueError("Внутренний спрос должен быть конечным и неотрицательным")
    direction_key = {"in": "departures", "out": "arrivals"}
    scales = {"in": external_in_scale, "out": external_out_scale}
    periods = {period: {"departures": {}, "arrivals": {}} for period in HALF_HOURS}
    profile = dict.fromkeys(HALF_HOURS, 0.0)
    for row in context["gateway_report"]:
        direction, gate, period = row["direction"], row["gateway"], row["period"]
        vehicles = row["vehicles_per_half_hour"]
        if gate == MEASURED_GATE:
            profile[period] += vehicles
        else:
            vehicles *= scales[direction]
        periods[period][direction_key[direction]][gate] = vehicles
    profile_total = math.fsum(profile.values())
    if not profile_total:
        raise ValueError("Для временного профиля нужен ненулевой поток P02")

    weights = context["weights"]
    res_total = math.fsum(res for res, _ in weights.values())
    work_total = math.fsum(work for _, work in weights.values())
    workplace_departure_floor = context.get("workplace_departure_floor", 0.0)
    workplace_only = {zone for zone, (res, work) in weights.items() if res == 0 and work > 0}
    for period, demand in periods.items():
        internal = internal_trips * profile[period] / profile_total
        departures, arrivals = demand["departures"], demand["arrivals"]
        total_departures = internal + math.fsum(arrivals.values())
        total_arrivals = internal + math.fsum(departures.values())
        secondary_departures = min(workplace_departure_floor,
                                   total_departures / len(workplace_only)) if workplace_only else 0.0
        residential_departures = total_departures - secondary_departures * len(workplace_only)
        for zone, (res, work) in weights.items():
            departures[zone] = (secondary_departures if zone in workplace_only
                                else residential_departures * res / res_total)
            arrivals[zone] = total_arrivals * work / work_total
        if any(not math.isfinite(x) or x < 0 for x in (*departures.values(), *arrivals.values())):
            raise ValueError(f"Некорректный спрос за {period}")
        if not math.isclose(math.fsum(departures.values()), math.fsum(arrivals.values()), rel_tol=1e-9):
            raise ValueError(f"Спрос за {period} не сбалансирован")
    return periods


def load_demand_inputs(gateways, capacities, stats_path=None, calibration_path=None, *, estimate_internal=True):
    calibration = {row["id"]: [float(row[hour]) for hour in HOURS]
                   for row in read_rows(calibration_path or INPUT_DIR / "calibration.csv")}
    zones = read_rows(stats_path or PROCESSED_DIR / "zone_stats.csv")
    weights = {row["zone"]: (float(row["res_share"]), float(row["work_share"])) for row in zones}
    if not zones or len(weights) != len(zones) or "" in weights:
        raise ValueError("Нужны непустые уникальные зоны")
    if any(not math.isfinite(x) or x < 0 for pair in weights.values() for x in pair):
        raise ValueError("Доли зон должны быть конечными и неотрицательными")
    if not all(map(sum, zip(*weights.values()))):
        raise ValueError("Нужны положительные суммы жилых и рабочих весов")
    report = gateway_demand(calibration, gateways, capacities)
    context = {"calibration": calibration, "weights": weights, "gateway_report": report}
    if estimate_internal:
        exit_total = math.fsum(row["vehicles_per_half_hour"] for row in report if row["direction"] == "out")
        context["internal"] = internal_estimates(zones, load_parameters(), exit_total)
    return context


def build_periods(stats_path=None, calibration_path=None):
    from src.build_model_input import city_network

    _, context, _, _ = city_network(stats_path=stats_path, calibration_path=calibration_path)
    return build_zone_periods(context)


def main():
    periods = build_periods()
    # periods.json хранит спрос по точкам доступа и собирается вместе с OD.
    (PROCESSED_DIR / "periods_zone_level.json").write_text(
        json.dumps(periods, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for name, demand in periods.items():
        print(name, round(math.fsum(demand["departures"].values()), 3))


if __name__ == "__main__":
    main()

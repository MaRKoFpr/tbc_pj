"""Calibrate internal morning trips and unmeasured gateway volumes from local counts."""

import json
import math
from collections import defaultdict
from itertools import product

from .build_model_input import city_network, expand_periods, write_csv, write_input
from .calibrate import DIAGNOSTIC_POINTS, FIT_POINTS, Parameters, evaluate, geh
from .model import OUTPUT_DIR, Network, run
from .transport_demand.build_periods import HOURS, build_zone_periods
from .transport_demand.od_report import save_od_reports
from .transport_demand.queue_calibration import (
    NOMINAL_SPEED_KPH,
    calibrate_queue,
    load_queue_observation,
    make_delays,
    map_slowdown,
)
from .visualization.network_loads import export_loads


OD_GAMMA = 4.0
INTERNAL_TRIP_CANDIDATES = tuple(range(0, 6001, 500))
UNMEASURED_GATE_SCALES = (0.0, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.60, 0.75)
WORKPLACE_DEPARTURE_FLOOR = 1.0


def enable_workplace_departures(model, context):
    workplace_only = {zone for zone, (res, work) in context["weights"].items() if res == 0 and work > 0}
    for weights in model["access_weights"].values():
        if weights["zone_id"] in workplace_only:
            weights["departure_weight"] = weights["arrival_weight"]
    return {**context, "workplace_departure_floor": WORKPLACE_DEPARTURE_FLOOR}


def allocate_unmeasured_gates(context):
    """Preserve the combined demand in each interval and direction, weighting by capacity."""
    rows = context["gateway_report"]
    groups = defaultdict(list)
    for row in rows:
        if row["source"] != "calibration.csv":
            groups[row["period"], row["direction"]].append(row)
    volumes = {}
    for group in groups.values():
        total = math.fsum(row["vehicles_per_half_hour"] for row in group)
        capacity = math.fsum(row["direction_capacity_vph"] for row in group)
        for row in group:
            volumes[row["period"], row["direction"], row["gateway"]] = (
                total * row["direction_capacity_vph"] / capacity)
    return {**context, "gateway_report": [
        {**row, "vehicles_per_half_hour": volumes[key], "source": "allocated_by_direction_capacity"}
        if (key := (row["period"], row["direction"], row["gateway"])) in volumes else row
        for row in rows
    ]}


def p02_approach(model):
    """Count both branches of the incoming approach at the ramp fork."""
    main = model["point_edges"]["P02B"][0]
    outside = f"{main}:outside"
    ramp = "5309971818:5309971814:0"
    straight = "1748352914:5309971811:0"
    edges = {edge["id"]: edge for edge in model["edges"]}
    fork = edges[outside]["u"]
    if edges[ramp]["u"] != fork or edges[main]["v"] != edges[straight]["u"]:
        raise ValueError("Проверьте геометрию створов и съезда у P02B")
    model["zones"]["EXT_P02"]["departure"] = fork
    model["point_edges"]["P02B"] = [outside, ramp]
    model["only_turns"] = {main: straight}


def measurements(result, observed):
    return {hour: {point: {"observed_vph": observed[point][i], "predicted_vph": forecast,
                           "geh": geh(forecast, observed[point][i])}
                   for point, forecast in result["hours"][hour]["forecast_vph"].items()}
            for i, hour in enumerate(HOURS)}


def mean_geh(trial, hours):
    scores = [trial["measurements"][hour][point]["geh"] for hour in hours for point in FIT_POINTS]
    return math.fsum(scores) / len(scores)


def refine_candidates(best):
    trips = best["internal_trips"]
    # Use integer thousandths to keep the refined and coarse scales comparable.
    scale = round(best["unmeasured_gate_scale"] * 1000)
    max_scale = round(max(UNMEASURED_GATE_SCALES) * 1000)
    trip_values = range(max(0, trips - 500),
                        min(max(INTERNAL_TRIP_CANDIDATES), trips + 500) + 1, 100)
    scale_values = range(max(0, scale - 100), min(max_scale, scale + 100) + 1, 25)
    return product(trip_values, (value / 1000 for value in scale_values))


def main():
    model, context, (config, geometries), _ = city_network(estimate_internal=False)
    context = allocate_unmeasured_gates(context)
    context = enable_workplace_departures(model, context)
    p02_approach(model)
    edge_index = {edge["id"]: i for i, edge in enumerate(model["edges"])}
    points = {point: [edge_index[edge] for edge in model["point_edges"][point]]
              for point in FIT_POINTS + DIAGNOSTIC_POINTS}
    network = Network(model["edges"], model["zones"], gamma=OD_GAMMA, only_turns=model["only_turns"])
    times = network.free_times()

    def run_trial(internal_trips, scale):
        result = evaluate(network, times, points, Parameters(1, scale, scale), context,
                          model["access_weights"], internal_trips=internal_trips)
        trial = {"unmeasured_gate_scale": scale, "internal_trips": internal_trips}
        label = f"внутренние поездки {internal_trips}, множитель ворот {scale:g}"
        if "error" in result:
            print(f"{label}: {result['error']}", flush=True)
            return {**trial, "error": result["error"]}
        trial["measurements"] = measurements(result, context["calibration"])
        trial["mean_geh"] = mean_geh(trial, HOURS)
        print(f"{label}: средний GEH {trial['mean_geh']:.2f}", flush=True)
        return trial

    coarse_pairs = set(product(INTERNAL_TRIP_CANDIDATES, UNMEASURED_GATE_SCALES))
    coarse_trials = [run_trial(*pair) for pair in sorted(coarse_pairs)]
    coarse_successful = [trial for trial in coarse_trials if "mean_geh" in trial]
    if not coarse_successful:
        raise RuntimeError("Ни один сценарий не сошёлся")
    coarse_best = min(coarse_successful, key=lambda trial: trial["mean_geh"])
    refined_trials = [run_trial(*pair) for pair in refine_candidates(coarse_best) if pair not in coarse_pairs]
    trials = coarse_trials + refined_trials
    selected = min((trial for trial in trials if "mean_geh" in trial), key=lambda trial: trial["mean_geh"])
    time_checks = []
    for fit_hour, check_hour in (HOURS, HOURS[::-1]):
        best = min(coarse_successful, key=lambda trial: mean_geh(trial, (fit_hour,)))
        time_checks.append({"fit_hour": fit_hour, "check_hour": check_hour,
                            "internal_trips": best["internal_trips"],
                            "unmeasured_gate_scale": best["unmeasured_gate_scale"],
                            "check_mean_geh": mean_geh(best, (check_hour,))})

    scale = selected["unmeasured_gate_scale"]
    zone_periods = build_zone_periods(
        context, external_in_scale=scale, external_out_scale=scale, internal_trips=selected["internal_trips"],
    )
    footprints = map_slowdown(model["edges"], load_queue_observation())
    delays = make_delays(footprints, NOMINAL_SPEED_KPH)
    final_network = Network(model["edges"], model["zones"], gamma=OD_GAMMA,
                            only_turns=model["only_turns"], period_delays=delays)
    final_result = evaluate(final_network, times, points, Parameters(1, scale, scale), context,
                            model["access_weights"], internal_trips=selected["internal_trips"])
    if "error" in final_result:
        raise RuntimeError(f"Назначение с наблюдаемым замедлением: {final_result['error']}")
    final = {**selected, "measurements": measurements(final_result, context["calibration"])}
    final["mean_geh"] = mean_geh(final, HOURS)
    calibrated = {**model, "od_gamma": OD_GAMMA, "period_delays": delays,
                  "periods": expand_periods(zone_periods, model["access_weights"])}
    output = OUTPUT_DIR / "calibrated"
    output.mkdir(parents=True, exist_ok=True)
    run(calibrated, output / "flows.csv")
    queue = calibrate_queue(output / "edge_flows.csv")
    write_input(calibrated)
    matrices = {period: network.od_matrix(times, demand) for period, demand in calibrated["periods"].items()}
    summary, intrazonal = save_od_reports(output, network, matrices, zone_periods, config["gateways"])
    write_csv(output / "od_summary.csv", summary)
    write_csv(output / "intrazonal_demand.csv", intrazonal)
    write_csv(output / "external_demand.csv", [
        {"period": period, "gateway": gate, "inbound_trips": demand["departures"][gate],
         "outbound_trips": demand["arrivals"][gate]}
        for period, demand in zone_periods.items() for gate in config["gateways"]
    ])
    export_loads(output, final_network, geometries)
    (output / "calibration.json").write_text(json.dumps({
        "fit_points": FIT_POINTS, "diagnostic_points": DIAGNOSTIC_POINTS, "od_gamma": OD_GAMMA,
        "unmeasured_gate_allocation": "proportional_to_direction_capacity",
        "unmeasured_gate_total_reference": "combined_catchment_and_direction_capacity",
        "workplace_departure_floor_per_half_hour": WORKPLACE_DEPARTURE_FLOOR,
        "coarse_trial_count": len(coarse_trials),
        "refined_trial_count": len(refined_trials),
        "queue_calibration": queue,
        "observed_slowdown": {"scenario_speed_kph": NOMINAL_SPEED_KPH, "footprints": footprints,
                              "edge_delays_s": delays},
        "selected": final, "time_checks": time_checks, "trials": trials,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Check whether local counts constrain the two-hour total of internal trips."""

import argparse
import json
import math

from .build_model_input import city_network
from .calibrate import BASELINE, FIT_POINTS, evaluate, geh
from .model import Network
from .transport_demand.build_periods import HOURS


def estimate(candidates):
    baseline, context, _, _ = city_network()
    network = Network(baseline["edges"], baseline["zones"])
    times = network.free_times()
    edge_index = {edge["id"]: i for i, edge in enumerate(network.edges)}
    point_indices = {point: [edge_index[edge] for edge in baseline["point_edges"][point]]
                     for point in FIT_POINTS}
    base_trips = context["internal"]["internal"]
    trials = []
    for trips in sorted({base_trips, *candidates}):
        result = evaluate(network, times, point_indices, BASELINE, context,
                          baseline["access_weights"], internal_trips=trips)
        trial = {"internal_trips": trips}
        if "error" in result:
            trials.append({**trial, "error": result["error"], "failed_period": result["failed_period"]})
            continue
        forecasts = {point: [result["hours"][hour]["forecast_vph"][point] for hour in HOURS]
                     for point in FIT_POINTS}
        point_scores = {point: math.fsum(geh(forecast, observed) for forecast, observed in
                                         zip(values, context["calibration"][point])) / len(HOURS)
                        for point, values in forecasts.items()}
        trials.append({**trial, "forecast_vph": forecasts, "mean_geh_by_point": point_scores,
                       "mean_geh": math.fsum(point_scores.values()) / len(point_scores)})

    successful = [trial for trial in trials if "mean_geh" in trial]
    reference = next(trial for trial in trials if trial["internal_trips"] == base_trips)
    if "error" in reference:
        raise RuntimeError(f"Базовый сценарий не сошёлся: {reference['error']}")
    joint = min(successful, key=lambda trial: (trial["mean_geh"],
                                               abs(trial["internal_trips"] - base_trips)))
    held_out_checks = []
    for fit_point in FIT_POINTS:
        selected = min(successful, key=lambda trial: (trial["mean_geh_by_point"][fit_point],
                                                       abs(trial["internal_trips"] - base_trips)))
        for point in FIT_POINTS:
            if point != fit_point:
                held_out_checks.append({"fit_point": fit_point, "held_out_point": point,
                                        "internal_trips": selected["internal_trips"],
                                        "held_out_geh": selected["mean_geh_by_point"][point],
                                        "baseline_geh": reference["mean_geh_by_point"][point]})
    return {"hours": HOURS, "observed_vph": {p: context["calibration"][p] for p in FIT_POINTS},
            "baseline": reference, "best_combined": joint,
            "held_out_checks": held_out_checks, "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("internal_trips", nargs="+", type=float,
                        help="candidate numbers of internal trips from 07:00 to 09:00")
    args = parser.parse_args()
    if any(not math.isfinite(trips) or trips < 0 for trips in args.internal_trips):
        parser.error("candidate numbers must be finite and non-negative")
    print(json.dumps(estimate(args.internal_trips), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

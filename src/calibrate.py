"""Совместная калибровка внутреннего спроса, внешнего въезда и выезда."""

import json
import math
from dataclasses import asdict, dataclass
from itertools import product

from tqdm import tqdm

from .build_model_input import city_input, expand_demand, expand_periods, write_input
from .model import OUTPUT_DIR, Network, gravity, run
from .transport_demand.build_periods import (
    GATEWAYS, HOURS, INTERNAL_TRIPS, build_calibration_periods, load_demand_inputs, period_demand,
)


# P02 задаёт объёмы измеренных ворот. Сравнение с ним идёт в отчёт отдельно.
FIT_POINTS = ("P08A", "P14B")
DIAGNOSTIC_POINTS = ("P02A", "P02B")
COARSE_AXES = ((0.025, 0.5, 1.0, 1.5), (0.0, 1.0, 2.0), (0.0, 1.0, 2.0))
REFINE_STEPS = (0.125, 0.25, 0.25)


@dataclass(frozen=True)
class Parameters:
    internal_scale: float
    external_in_scale: float
    external_out_scale: float

    def internal_trips(self):
        return {hour: base * self.internal_scale for hour, base in INTERNAL_TRIPS.items()}

    def external_scales(self):
        return {"external_in_scale": self.external_in_scale, "external_out_scale": self.external_out_scale}

    def label(self):
        return f"внутр ×{self.internal_scale:g}, въезд ×{self.external_in_scale:g}, выезд ×{self.external_out_scale:g}"


BASELINE = Parameters(1.0, 1.0, 1.0)


def evaluate(network, times, point_indices, params, calibration, weights, access_weights):
    result = {"parameters": asdict(params), "hours": {}}
    internal = params.internal_trips()
    for index, hour in enumerate(HOURS):
        demand = expand_demand(
            period_demand(index, internal[hour], calibration, weights, **params.external_scales()),
            access_weights,
        )
        try:
            matrix = gravity(network.zones, times, **demand)
            flows, gap, iterations = network.equilibrium(matrix)
        except (ValueError, RuntimeError) as error:
            return {**result, "failed_hour": hour, "error": str(error)}

        # Оба получаса имеют одинаковые входы, поэтому интенсивность одного равна средней за час.
        forecast = {point: 2 * sum(flows[edge] for edge in indices)
                    for point, indices in point_indices.items()}
        mae = sum(abs(forecast[point] - calibration[point][index]) for point in FIT_POINTS) / len(FIT_POINTS)
        result["hours"][hour] = {
            "internal_vph": internal[hour],
            "external_in_vph": 2 * sum(demand["departures"][gate] for gate in GATEWAYS),
            "external_out_vph": 2 * sum(demand["arrivals"][gate] for gate in GATEWAYS),
            "mae_vph": mae, "forecast_vph": forecast, "relative_gap": gap, "iterations": iterations,
        }
    result["mae_vph"] = sum(hour["mae_vph"] for hour in result["hours"].values()) / len(HOURS)
    return result


def search(evaluate_candidate):
    trials = {}
    leader = None

    def rank(params):
        distance = sum((scale - 1) ** 2 for scale in asdict(params).values())
        return trials[params]["mae_vph"], distance

    def scan(candidates, label):
        nonlocal leader
        with tqdm(candidates, desc=label, unit="кандидат") as progress:
            for params in progress:
                trial = trials[params] = evaluate_candidate(params)
                score = trial.get("mae_vph")
                if score is not None and (leader is None or rank(params) < rank(leader)):
                    leader = params
                status = params.label() + (f" · MAE {score:.1f}" if score is not None else " · не сошлось")
                if leader is not None:
                    status += f" · лучший {leader.label()} · MAE {trials[leader]['mae_vph']:.1f}"
                progress.set_postfix_str(status, refresh=False)

    coarse = [Parameters(*values) for values in product(*COARSE_AXES)]
    coarse.remove(BASELINE)
    scan([BASELINE, *coarse], "Грубая 3D-сетка")
    if leader is None:
        raise RuntimeError("Ни один кандидат грубой сетки не сошёлся")

    fine_axes = []
    for center, step, axis in zip(asdict(leader).values(), REFINE_STEPS, COARSE_AXES):
        fine_axes.append(sorted({round(min(max(center + offset, min(axis)), max(axis)), 3)
                                 for offset in (-step, 0, step)}))
    fine = [Parameters(*values) for values in product(*fine_axes)]
    scan([candidate for candidate in fine if candidate not in trials], "Уточняющая 3D-сетка")
    return leader, trials


def geh(modelled, observed):
    total = modelled + observed
    return math.sqrt(2 * (modelled - observed) ** 2 / total) if total else 0.0


def main():
    calibration, weights = load_demand_inputs()
    baseline = city_input(INTERNAL_TRIPS, calibration, weights)
    network = Network(baseline["edges"], baseline["zones"])
    times = network.free_times()
    edge_indices = {edge["id"]: index for index, edge in enumerate(network.edges)}
    point_indices = {point: [edge_indices[edge] for edge in baseline["point_edges"][point]]
                     for point in FIT_POINTS + DIAGNOSTIC_POINTS}
    selected, trials = search(lambda params: evaluate(
        network, times, point_indices, params, calibration, weights, baseline["access_weights"]
    ))
    original, best = trials[BASELINE], trials[selected]
    if "mae_vph" not in original:
        raise RuntimeError(f"Базовый сценарий не сошёлся: {original['error']}")
    calibrated = {**baseline, "periods": expand_periods(build_calibration_periods(
        selected.internal_trips(), calibration, weights, **selected.external_scales(),
    ), baseline["access_weights"])}

    print(f"Выбрано: {selected.label()} · MAE {original['mae_vph']:.1f} → {best['mae_vph']:.1f} авто/ч", flush=True)
    report = {
        "metric": "MAE, vehicles/hour, jointly over both hours",
        "fit_points": FIT_POINTS,
        "baseline_parameters": original["parameters"],
        "selected_parameters": best["parameters"],
        "baseline_mae_vph": original["mae_vph"],
        "selected_mae_vph": best["mae_vph"],
        "coarse_axes": dict(zip(asdict(BASELINE), COARSE_AXES)),
        "refinement_steps": dict(zip(asdict(BASELINE), REFINE_STEPS)),
        "trials": list(trials.values()),
        "hours": {},
    }
    for index, hour in enumerate(HOURS):
        before, after = original["hours"][hour], best["hours"][hour]
        measurements = {}
        for point in FIT_POINTS + DIAGNOSTIC_POINTS:
            observed = calibration[point][index]
            baseline_vph, calibrated_vph = before["forecast_vph"][point], after["forecast_vph"][point]
            measurements[point] = {
                "observed_vph": observed, "baseline_vph": round(baseline_vph, 3),
                "calibrated_vph": round(calibrated_vph, 3),
                "geh_before": round(geh(baseline_vph, observed), 3),
                "geh_after": round(geh(calibrated_vph, observed), 3),
                "used_for_fit": point in FIT_POINTS,
            }
        report["hours"][hour] = {"baseline": before, "selected": after, "measurements": measurements}

    OUTPUT_DIR.mkdir(exist_ok=True)
    print("Базовый сценарий", flush=True)
    run(baseline, OUTPUT_DIR / "flows_baseline.csv", progress=True)
    print("Откалиброванный сценарий", flush=True)
    run(calibrated, OUTPUT_DIR / "flows.csv", progress=True)
    write_input(calibrated)
    (OUTPUT_DIR / "calibration.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()

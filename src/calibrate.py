"""Совместная калибровка внутреннего спроса, внешнего въезда и выезда."""

import json
import math
from dataclasses import asdict, dataclass
from itertools import product

from tqdm import tqdm

from .build_model_input import city_network, expand_periods, write_input
from .model import OUTPUT_DIR, Network, run
from .transport_demand.build_periods import HALF_HOURS, HOURS, build_zone_periods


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

    def label(self):
        return f"внутр ×{self.internal_scale:g}, въезд ×{self.external_in_scale:g}, выезд ×{self.external_out_scale:g}"


BASELINE = Parameters(1.0, 1.0, 1.0)


def evaluate(network, times, point_indices, params, context, access_weights, *, internal_trips=None):
    result = {"parameters": asdict(params), "hours": {}}
    calibration = context["calibration"]
    periods = expand_periods(
        build_zone_periods(context, **asdict(params), internal_trips=internal_trips), access_weights,
    )
    gates = [gate for gate, zone in network.zones.items() if zone["external"]]
    for index, hour in enumerate(HOURS):
        forecast = dict.fromkeys(point_indices, 0.0)
        internal = external_in = external_out = gap = iterations = 0
        for period in HALF_HOURS[2 * index:2 * index + 2]:
            demand = periods[period]
            try:
                matrix = network.od_matrix(times, demand)
                flows, period_gap, steps = network.equilibrium(matrix, period=period)
            except (ValueError, RuntimeError) as error:
                return {**result, "failed_hour": hour, "failed_period": period, "error": str(error)}

            # Сумма поездок за два получаса дает интенсивность за час.
            for point, indices in point_indices.items():
                forecast[point] += math.fsum(flows[edge] for edge in indices)
            inbound = math.fsum(demand["departures"][gate] for gate in gates)
            outbound = math.fsum(demand["arrivals"][gate] for gate in gates)
            internal += math.fsum(demand["departures"].values()) - inbound - outbound
            external_in += inbound
            external_out += outbound
            gap = max(gap, period_gap)
            iterations += steps
        mae = sum(abs(forecast[point] - calibration[point][index]) for point in FIT_POINTS) / len(FIT_POINTS)
        result["hours"][hour] = {
            "internal_vph": internal, "external_in_vph": external_in, "external_out_vph": external_out,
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
    baseline, context, _, _ = city_network()
    calibration = context["calibration"]
    baseline["periods"] = expand_periods(build_zone_periods(context), baseline["access_weights"])
    network = Network(baseline["edges"], baseline["zones"])
    times = network.free_times()
    edge_indices = {edge["id"]: index for index, edge in enumerate(network.edges)}
    point_indices = {point: [edge_indices[edge] for edge in baseline["point_edges"][point]]
                     for point in FIT_POINTS + DIAGNOSTIC_POINTS}
    selected, trials = search(lambda params: evaluate(
        network, times, point_indices, params, context, baseline["access_weights"]
    ))
    original, best = trials[BASELINE], trials[selected]
    if "mae_vph" not in original:
        raise RuntimeError(f"Базовый сценарий не сошёлся: {original['error']}")
    calibrated = {**baseline, "periods": expand_periods(build_zone_periods(
        context, **asdict(selected),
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

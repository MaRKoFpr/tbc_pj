"""Матрицы и сводки на уровне транспортных зон."""

import csv
import math


def aggregate_od(network, matrix):
    parents = {key: zone.get("parent_zone", key) for key, zone in network.zones.items()}
    keys = sorted(set(parents.values()), key=lambda key: (key in network.zones and
                                                          network.zones[key]["external"], key))
    grouped = {origin: dict.fromkeys(keys, 0.0) for origin in keys}
    for origin, row in zip(parents.values(), matrix):
        for destination, trips in zip(parents.values(), row):
            grouped[origin][destination] += trips
    return grouped


def write_matrix(path, ids, matrix):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["origin/destination", *ids, "departures"])
        for origin, row in zip(ids, matrix):
            writer.writerow([origin, *(round(x, 6) for x in row), round(math.fsum(row), 6)])
        writer.writerow(["arrivals", *(round(math.fsum(col), 6) for col in zip(*matrix)),
                         round(math.fsum(map(math.fsum, matrix)), 6)])


def save_od_reports(processed, network, matrices, zone_periods, gateways):
    output = processed / "od"
    output.mkdir(exist_ok=True)
    access_output = output / "access"
    access_output.mkdir(exist_ok=True)
    summary = []
    intrazonal = []
    for period, matrix in matrices.items():
        od = aggregate_od(network, matrix)
        demand = zone_periods[period]
        for zone, row in od.items():
            departure = math.fsum(row.values())
            arrival = math.fsum(other[zone] for other in od.values())
            if not (math.isclose(departure, demand["departures"][zone], rel_tol=1e-9, abs_tol=1e-9)
                    and math.isclose(arrival, demand["arrivals"][zone], rel_tol=1e-9, abs_tol=1e-9)):
                raise ValueError(f"OD изменила зональные суммы для {zone} за {period}")

        internal = [zone for zone in od if zone not in gateways]
        all_internal = math.fsum(od[o][d] for o in internal for d in internal)
        within = math.fsum(od[z][z] for z in internal)
        inbound = math.fsum(od[o][d] for o in gateways for d in internal)
        outbound = math.fsum(od[o][d] for o in internal for d in gateways)
        transit = math.fsum(od[o][d] for o in gateways for d in gateways)
        total = math.fsum(trips for row in od.values() for trips in row.values())
        summary.append({"period": period, "total": total, "internal_total": all_internal,
                        "interzonal": all_internal - within, "intrazonal": within,
                        "inbound": inbound, "outbound": outbound, "external_transit": transit})
        for zone in internal:
            trips = od[zone][zone]
            intrazonal.append({"period": period, "zone_id": zone,
                               "intrazonal_vehicles_per_half_hour": round(trips, 6),
                               "share_of_all_trips": round(trips / total if total else 0.0, 8)})

        name = f"od_{period.replace(':', '')}.csv"
        write_matrix(output / name, od, [list(row.values()) for row in od.values()])
        write_matrix(access_output / name, network.zones, matrix)

    totals = {"period": "07:00-09:00"}
    for key in summary[0].keys() - {"period"}:
        totals[key] = math.fsum(row[key] for row in summary)
    summary.append(totals)
    return [{key: value if key == "period" else round(value, 6) for key, value in row.items()}
            for row in summary], intrazonal

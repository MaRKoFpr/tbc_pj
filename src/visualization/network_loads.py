"""Export physical indicators for the calibrated assignment."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap


LOAD_LEVELS = (0.5, 0.8, 1.0)
LOAD_LABELS = ("Свободно", "Загрузка", "Близко к пределу", "Перегрузка")


def export_loads(output, network, geometries):
    with (output / "edge_flows.csv").open(encoding="utf-8", newline="") as stream:
        periods = {}
        for row in csv.DictReader(stream):
            periods.setdefault(row["period"], {})[row["edge_id"]] = float(row["flow_vehicles_per_half_hour"])

    rows = []
    for period, flows in periods.items():
        loaded_times = network.costs([flows[edge["id"]] for edge in network.edges], period=period)
        for edge, loaded in zip(network.edges, loaded_times):
            flow = 2 * flows[edge["id"]]
            ratio = flow / edge["capacity_vph"]
            rows.append({"period": period, "edge_id": edge["id"], "name": edge["name"],
                         "length_m": round(edge["length_m"], 3), "lanes_direction": edge["lanes_direction"],
                         "capacity_vph": edge["capacity_vph"], "flow_vph": round(flow, 3),
                         "time_free_s": round(edge["time_s"], 3), "time_loaded_s": round(loaded, 3),
                         "speed_loaded_kph": round(3.6 * edge["length_m"] / loaded, 3),
                         "v_c": round(ratio, 6), "load_level": LOAD_LABELS[sum(ratio >= x for x in LOAD_LEVELS)],
                         "over_capacity": ratio > 1})

    overloaded = sorted((row for row in rows if row["over_capacity"]),
                        key=lambda row: (row["period"], -row["v_c"]))
    for filename, records in (("edge_loads.csv", rows), ("overloaded_edges.csv", overloaded)):
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)

    draw_loads(output, rows, periods, geometries)


def draw_loads(output, rows, periods, geometries):
    colors = ListedColormap(["#d6ebe5", "#78b8a0", "#dc9a43", "#be3939"])
    metrics = (("flow_vph", "Поток, авто/ч", "viridis", None),
               ("speed_loaded_kph", "Расчётная скорость, км/ч", "cividis", None),
               ("v_c", "Отношение v/c", colors, BoundaryNorm((0, *LOAD_LEVELS, 2), colors.N)))
    figure, axes = plt.subplots(len(periods), len(metrics), figsize=(11, 11), layout="constrained")
    for i, period in enumerate(periods):
        part = [row for row in rows if row["period"] == period]
        axes[i, 0].set_ylabel(period, fontsize=10)
        for j, (key, title, palette, norm) in enumerate(metrics):
            ax = axes[i, j]
            ordered = sorted(part, key=lambda row: row[key])
            lines = [geometries[row["edge_id"]].coords for row in ordered]
            collection = LineCollection(lines, cmap=palette, norm=norm, linewidths=0.55)
            collection.set_array([row[key] for row in ordered])
            if norm is None:
                collection.set_clim(0, max(row[key] for row in rows) or 1)
            ax.add_collection(collection, autolim=True)
            ax.autoscale_view()
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=11)
            if i == len(periods) - 1:
                figure.colorbar(collection, ax=ax, orientation="horizontal", shrink=0.85)
    figure.savefig(output / "edge_loads_map.png", dpi=190)
    plt.close(figure)

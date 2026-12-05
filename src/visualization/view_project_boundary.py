"""Export or serve the project map with districts, assignment points and forecasts."""

import argparse
import csv
import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import networkx as nx

GRAPH = Path(__file__).resolve().parents[2] / "data/osm/roads_review.graphml"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DIRECTION_BEARINGS = {
    "север": 0, "северо-восток": 45, "восток": 90, "юго-восток": 135,
    "юг": 180, "юго-запад": 225, "запад": 270, "северо-запад": 315,
}

HTML = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Долгопрудный · районы и точки задания</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css">
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
body { margin: 0; height: 100dvh; display: flex; flex-direction: column; font: 15px system-ui; }
#map { flex: 1; background: #edf1f3; }
#status { padding: 4px 8px; font-variant-numeric: tabular-nums; }
.flow-period-control { padding: 7px 9px; background: white; border-radius: 4px; box-shadow: 0 1px 5px #0004; }
.flow-period-control label { display: block; }
.flow-symbol svg { display: block; }
.flow-symbol.leaflet-interactive { pointer-events: none; }
.flow-symbol path { pointer-events: stroke; }
</style>
</head>
<body>
<header>
<label><input id="boundary" type="checkbox" checked> Граница проекта</label>
<label><input id="districts" type="checkbox" checked> Районы</label>
<label><input id="district-nodes" type="checkbox" checked> Точки доступа</label>
<label><input id="points" type="checkbox" checked> Точки</label>
<label><input id="flows" type="checkbox" checked> Потоки</label>
</header>
<div id="map" aria-label="Интерактивная карта Долгопрудного"></div>
<output id="status" hidden></output>
<script>
const status = document.getElementById("status");
function showStatus(message) {
    status.textContent = message;
    status.hidden = false;
}
if (typeof L === "undefined") {
    showStatus("Не загрузилась библиотека карты. Проверь подключение к интернету и обнови страницу.");
} else {
    const map = L.map("map");
    const tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
    });
    tiles.on("tileerror", () => {
        showStatus("Часть подложки OSM не загрузилась. Попробуй обновить страницу.");
    });
    tiles.addTo(map);
    const boundary = L.polygon(__BOUNDARY__, {
        color: "#7139ae", weight: 3, dashArray: "8 5", fillOpacity: 0.035, interactive: false
    });
    const districtColors = {
        Z01: "#245d9e", Z02: "#087d73", Z04: "#9a3768", Z05: "#647719",
        Z06: "#6b508f", Z07: "#ae7622", Z08: "#375eb9"
    };
    const districts = L.geoJSON(__DISTRICTS__, {
        style: (feature) => ({
            color: districtColors[feature.properties.zone_id] || "#6b508f", weight: 3, fillOpacity: 0.13
        }),
        onEachFeature: (feature, layer) => {
            const title = document.createElement("span");
            title.textContent = feature.properties.zone_id + " · " + feature.properties.name;
            layer.bindTooltip(title, {sticky: true});
        }
    });
    map.createPane("districtNodes").style.zIndex = 440;
    const districtNodes = L.layerGroup(__DISTRICT_NODES__.map(({access, parent, node, coordinates}) => {
        const description = document.createElement("span");
        description.textContent = access + " · зона " + parent + " · дорожный узел " + node;
        return L.circleMarker(coordinates, {
            pane: "districtNodes", radius: 7, color: "#fff", weight: 2,
            fillColor: "#245d9e", fillOpacity: 1
        }).bindTooltip(access + " · " + parent).bindPopup(description);
    }));
    map.createPane("assignmentPoints").style.zIndex = 450;
    const assignmentPoints = __POINTS__;
    const points = L.layerGroup(assignmentPoints.map((point) => {
        const popup = document.createElement("div");
        const title = document.createElement("strong");
        title.textContent = point.id + " · " + point.name;
        popup.append(title);
        for (const [id, direction] of point.directions) {
            const line = document.createElement("div");
            line.textContent = id + " · " + direction;
            popup.append(line);
        }
        return L.circleMarker(point.coordinates, {
            pane: "assignmentPoints", radius: 6, color: "#fff", weight: 2,
            fillColor: "#b84324", fillOpacity: 1
        }).bindTooltip(point.id).bindPopup(popup);
    }));
    const flowResults = __FLOWS__;
    const flowToggle = document.getElementById("flows");
    const flows = L.layerGroup();
    if (flowResults.periods.length) {
        const number = new Intl.NumberFormat("ru-RU", {maximumFractionDigits: 3});
        const maxFlow = Math.max(1, ...Object.values(flowResults.values).flatMap(Object.values));
        const flowControl = L.control({position: "topright"});
        const period = document.createElement("select");
        for (const start of flowResults.periods) {
            const option = document.createElement("option");
            option.value = start;
            option.textContent = start;
            period.append(option);
        }
        flowControl.onAdd = () => {
            const panel = L.DomUtil.create("div", "flow-period-control");
            const label = document.createElement("label");
            label.textContent = "Начало получаса ";
            label.append(period);
            const legend = document.createElement("div");
            legend.textContent = "Синий — A, оранжевый — B. Толщина — авто/ч.";
            panel.append(label, legend);
            L.DomEvent.disableClickPropagation(panel);
            return panel;
        };
        flowControl.addTo(map);
        const syncControl = () => { period.disabled = !flowToggle.checked; };
        flowToggle.addEventListener("change", syncControl);
        syncControl();

        const renderFlows = () => {
            flows.clearLayers();
            for (const point of assignmentPoints) {
                const popup = document.createElement("div");
                const title = document.createElement("strong");
                title.textContent = point.id + " · " + point.name;
                popup.append(title);
                const heading = document.createElement("div");
                heading.textContent = "Получас с " + period.value + " · прогноз модели";
                popup.append(heading);
                const tooltip = [];
                const arrows = point.directions.map(([id, direction, bearing]) => {
                    const value = flowResults.values[id][period.value];
                    const label = id + " · " + number.format(value) + " авто/ч";
                    tooltip.push(label);
                    const line = document.createElement("div");
                    line.textContent = label + " · " + direction;
                    popup.append(line);
                    const color = id.endsWith("A") ? "#075d98" : "#a33a17";
                    const width = 1.5 + 5 * value / maxFlow;
                    const arrow = "M0,-11 V-27 M-4,-23 L0,-27 L4,-23";
                    const dash = value === 0 ? ' stroke-dasharray="2 2"' : "";
                    return '<g transform="rotate(' + bearing + ')">' +
                        '<path d="' + arrow + '" stroke="#fff" stroke-width="' + (width + 2) + '"/>' +
                        '<path d="' + arrow + '" stroke="' + color + '" stroke-width="' + width + '"' + dash + '/></g>';
                });
                const icon = L.divIcon({
                    className: "flow-symbol", iconSize: [64, 64],
                    html: '<svg aria-hidden="true" width="64" height="64" viewBox="-32 -32 64 64" ' +
                        'fill="none" stroke-linecap="round" stroke-linejoin="round">' + arrows.join("") + '</svg>'
                });
                const summary = document.createElement("span");
                summary.textContent = tooltip.join(" / ");
                L.marker(point.coordinates, {icon, title: summary.textContent})
                    .bindTooltip(summary).bindPopup(popup).addTo(flows);
            }
        };
        renderFlows();
        period.addEventListener("change", renderFlows);
    } else {
        flowToggle.checked = false;
        flowToggle.disabled = true;
        flowToggle.title = "Для слоя нужен файл outputs/flows.csv";
    }
    const layers = {boundary, districts, "district-nodes": districtNodes, points, flows};
    for (const [id, layer] of Object.entries(layers)) {
        const checkbox = document.getElementById(id);
        const toggle = () => {
            if (checkbox.checked) layer.addTo(map);
            else map.removeLayer(layer);
        };
        toggle();
        checkbox.addEventListener("change", toggle);
    }
    map.fitBounds(boundary.getBounds(), {padding: [30, 30]});
    map.on("click", ({latlng}) => {
        showStatus(latlng.lat.toFixed(6) + ", " + latlng.lng.toFixed(6));
    });
}
</script>
</body>
</html>
"""


def assignment_points():
    points = {}
    with (INPUT_DIR / "points.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            direction_id = row["id"]
            point_id = direction_id[:-1]
            if point_id not in points:
                points[point_id] = {
                    "id": point_id,
                    "name": row["место"],
                    "coordinates": [float(row["широта"]), float(row["долгота"])],
                    "directions": [],
                }
            direction = row["направление"]
            cardinal = direction.split(",", 1)[0].removeprefix("на ").strip()
            points[point_id]["directions"].append([direction_id, direction, DIRECTION_BEARINGS[cardinal]])
    return list(points.values())


def district_nodes():
    graph = nx.read_graphml(GRAPH, force_multigraph=True)
    zones = json.loads((PROCESSED_DIR / "model_input.json").read_text(encoding="utf-8"))["zones"]
    return [
        {"access": access, "parent": zone.get("parent_zone"), "node": zone["departure"],
         "coordinates": [float(graph.nodes[zone["departure"]][axis]) for axis in ("y", "x")]}
        for access, zone in zones.items() if not zone.get("external")
    ]


def forecast_flows(points):
    path = OUTPUT_DIR / "flows.csv"
    if not path.exists():
        return {"periods": [], "values": {}}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        periods = [column for column in reader.fieldnames or [] if column != "id"]
        if not periods:
            raise ValueError("В flows.csv нет получасовых периодов")
        values = {row["id"]: {period: float(row[period]) for period in periods} for row in reader}
    expected = {direction[0] for point in points for direction in point["directions"]}
    if values.keys() != expected:
        raise ValueError("Направления в flows.csv и points.csv должны совпадать")
    if any(not math.isfinite(value) or value < 0 for row in values.values() for value in row.values()):
        raise ValueError("Потоки в flows.csv должны быть конечными и неотрицательными")
    return {"periods": periods, "values": values}


def inline_json(value):
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    with (INPUT_DIR / "area.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["номер"]))
    boundary = [[float(row["широта"]), float(row["долгота"])] for row in rows]
    districts = json.loads((PROCESSED_DIR / "zones_primary.geojson").read_text(encoding="utf-8-sig"))
    points = assignment_points()
    page = (HTML.replace("__BOUNDARY__", inline_json(boundary))
            .replace("__DISTRICTS__", inline_json(districts))
            .replace("__DISTRICT_NODES__", inline_json(district_nodes()))
            .replace("__POINTS__", inline_json(points))
            .replace("__FLOWS__", inline_json(forecast_flows(points))).encode("utf-8"))

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "project_boundary_map.html").write_bytes(page)
    if args.export_only:
        return

    class MapHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    with HTTPServer(("127.0.0.1", 8765), MapHandler) as server:
        print("http://127.0.0.1:8765/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

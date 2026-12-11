"""Build a distance-weighted OSRM graph and cache its directed road matrix."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import urlopen

from cities import download

PBF_URL = "https://download.geofabrik.de/europe/slovakia-latest.osm.pbf"
OSRM_IMAGE = "ghcr.io/project-osrm/osrm-backend:v6.0.0"
PROFILE = Path(__file__).with_name("distance.lua")
UNITS_PER_METRE = 10
UNITS_PER_KM = 1000 * UNITS_PER_METRE
MAX_SNAP_METRES = 1500
MATRIX_SCHEMA = 1


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def docker_command(road_dir, *options):
    return [
        "docker", "run", "--rm",
        "--mount", f"type=bind,source={road_dir.resolve()},target=/data",
        *options, OSRM_IMAGE,
    ]


def prepare_graph(road_dir, pbf=None):
    """Build a contraction hierarchy with the distance profile."""
    if shutil.which("docker") is None:
        raise RuntimeError("Docker is required to build the OSRM graph.")
    road_dir.mkdir(parents=True, exist_ok=True)
    local_pbf = road_dir / "slovakia.osm.pbf"
    if pbf is not None and pbf.resolve() != local_pbf.resolve():
        shutil.copyfile(pbf, local_pbf)
    if not local_pbf.exists():
        print(f"Downloading {PBF_URL}", flush=True)
        download(PBF_URL, local_pbf)

    manifest_path = road_dir / "dataset.json"
    manifest_path.unlink(missing_ok=True)
    local_profile = road_dir / PROFILE.name
    shutil.copyfile(PROFILE, local_profile)
    subprocess.run(
        docker_command(road_dir) + [
            "osrm-extract", "-p", "/data/distance.lua", "/data/slovakia.osm.pbf"
        ],
        check=True,
    )
    subprocess.run(
        docker_command(road_dir) + ["osrm-contract", "/data/slovakia.osrm"],
        check=True,
    )
    write_json(manifest_path, {
        "osrm_image": OSRM_IMAGE,
        "osm_pbf_sha256": digest(local_pbf),
        "profile_sha256": digest(local_profile),
    })


def serve_graph(road_dir, port):
    read_json(road_dir / "dataset.json")
    print(f"Serving the distance graph at http://127.0.0.1:{port}", flush=True)
    subprocess.run(
        docker_command(road_dir, "-p", f"127.0.0.1:{port}:5000") + [
            "osrm-routed", "--algorithm", "ch", "--max-table-size", "150",
            "/data/slovakia.osrm",
        ],
        check=True,
    )


@dataclass(frozen=True)
class RoadMatrix:
    costs: list[list[int]]
    waypoints: list[dict]
    provenance: dict


def request_osrm(base_url, service, coordinates, **params):
    coordinate_path = ";".join(coordinates)
    query = urlencode(params, safe=";,")
    url = f"{base_url.rstrip('/')}/{service}/v1/driving/{coordinate_path}?{query}"
    with urlopen(url, timeout=120) as response:
        payload = json.load(response)
    if payload.get("code") != "Ok":
        raise RuntimeError(f"OSRM {service} failed: {payload.get('message', payload)}")
    return payload


def route_leg(base_url, first, second, hints=None, geometry=False):
    params = {
        "alternatives": "false",
        "overview": "full" if geometry else "false",
        "geometries": "geojson",
    }
    if hints is not None:
        params["hints"] = ";".join(hints)
    result = request_osrm(base_url, "route", [first.coordinate, second.coordinate], **params)
    leg = result["routes"][0]
    if leg.get("weight_name") != "distance":
        raise ValueError("OSRM server must run the distance profile, not a time profile.")
    return leg, result.get("data_version")


def check_matrix(costs, count):
    if len(costs) != count or any(len(row) != count for row in costs):
        raise ValueError(f"Expected a {count}×{count} matrix.")
    for i, row in enumerate(costs):
        for j, value in enumerate(row):
            if type(value) is not int or (value != 0 if i == j else value <= 0):
                raise ValueError(f"Invalid distance at matrix indices {i}, {j}.")


def acquire_matrix(cities, cache, dataset, base_url, refresh=False):
    """Use a cache tied to the input waypoints, router URL and extraction manifest."""
    provenance = {
        "schema": MATRIX_SCHEMA,
        "units_per_metre": UNITS_PER_METRE,
        "dataset": dataset,
        "osrm_url": base_url.rstrip("/"),
        "cities": [[city.name, city.coordinate] for city in cities],
    }
    if cache.exists() and not refresh:
        saved = read_json(cache)
        if saved["provenance"] == provenance:
            check_matrix(saved["costs"], len(cities))
            if len(saved["waypoints"]) != len(cities):
                raise ValueError("Cached road waypoint count disagrees with the city list.")
            return RoadMatrix(saved["costs"], saved["waypoints"], provenance)

    # Guard against pointing at an existing time-weighted OSRM installation.
    route_leg(base_url, cities[0], cities[1])
    print(f"Requesting {len(cities)}×{len(cities)} directed road distances.", flush=True)
    response = request_osrm(
        base_url, "table", [city.coordinate for city in cities], annotations="distance",
        radiuses=";".join([str(MAX_SNAP_METRES)] * len(cities)),
    )
    if response.get("fallback_speed_cells"):
        raise ValueError("OSRM returned estimated cells in the road distance matrix.")
    waypoints = response["sources"]
    if len(waypoints) != len(cities) or len(response["destinations"]) != len(cities):
        raise ValueError("OSRM waypoint count disagrees with the city list.")
    for city, source, target in zip(cities, waypoints, response["destinations"]):
        if source["location"] != target["location"] or source["hint"] != target["hint"]:
            raise ValueError(f"{city.name}: source and destination snap disagree.")
        if source["distance"] > MAX_SNAP_METRES:
            raise ValueError(f"{city.name}: distance from waypoint to road exceeds the limit.")
    costs = []
    for i, row in enumerate(response["distances"]):
        converted = []
        for j, metres in enumerate(row):
            if metres is None or not math.isfinite(metres) or metres < 0:
                raise ValueError(f"No valid road path from {cities[i].name} to {cities[j].name}.")
            converted.append(round(metres * UNITS_PER_METRE))
        costs.append(converted)
    check_matrix(costs, len(cities))
    write_json(cache, {"provenance": provenance, "costs": costs, "waypoints": waypoints})
    return RoadMatrix(costs, waypoints, provenance)

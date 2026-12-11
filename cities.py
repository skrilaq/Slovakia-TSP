"""Load the verified list of 141 Slovak towns and resolve their road waypoints."""

from collections import defaultdict
import csv
from dataclasses import dataclass
import io
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata
from urllib.request import Request, urlopen
from zipfile import ZipFile

COORDINATES_URL = (
    "https://raw.githubusercontent.com/geoweb-sk/slovak-cities-coordinates/"
    "master/slovakia-cities.csv"
)
GEONAMES_URL = "https://download.geonames.org/export/dump/SK.zip"
POPULATION_SOURCE = Path(__file__).with_name("population.csv")
BANK_THRESHOLD = 50_000


@dataclass(frozen=True)
class City:
    name: str
    population: int
    lat: float
    lon: float

    @property
    def bank(self):
        return self.population > BANK_THRESHOLD

    @property
    def coordinate(self):
        # The OSRM HTTP API uses longitude first.
        return f"{self.lon:.7f},{self.lat:.7f}"


def key(name):
    """Match Slovak names across source punctuation, case, and accents."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", ascii_name.casefold())


def download(url, path):
    """Finish downloading to a temporary file before publishing the local copy."""
    from shutil import copyfileobj

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        request = Request(url, headers={"User-Agent": "Slovakia-TSP/1.0"})
        with urlopen(request, timeout=90) as response:
            with NamedTemporaryFile(dir=path.parent, delete=False) as target:
                temporary = Path(target.name)
                copyfileobj(response, target)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def checked_coordinates(lat, lon):
    lat, lon = float(lat), float(lon)
    if not (47.7 <= lat <= 49.7 and 16.7 <= lon <= 22.7):
        raise ValueError(f"Coordinates outside the Slovakia bounding box: {lat}, {lon}")
    return lat, lon


def load_population():
    with POPULATION_SOURCE.open(encoding="utf-8-sig", newline="") as file:
        rows = [(r["name"], int(r["population"])) for r in csv.DictReader(file)]
    if len(rows) != 141 or len({key(name) for name, _ in rows}) != 141:
        raise ValueError("population.csv must contain 141 distinct city names")
    if any(not key(name) or pop <= 0 for name, pop in rows):
        raise ValueError("population.csv contains a blank name or invalid population")
    return rows


def geoweb_coordinates(path):
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("cp1250")
    result = defaultdict(set)
    for row in csv.DictReader(io.StringIO(content), delimiter=";"):
        coords = float(row["latitude"]), float(row["longitude"])
        result[key(row["city"])].add(coords)
    return result


def geonames_coordinates(path, required):
    """Look up unresolved settlements with exact normalized name matches."""
    candidates = defaultdict(list)
    with ZipFile(path) as archive, archive.open("SK.txt") as file:
        for record in io.TextIOWrapper(file, encoding="utf-8"):
            fields = record.rstrip("\r\n").split("\t")
            feature = fields[7]
            # Use inhabited place types and give full settlements priority over sections.
            if fields[6] != "P" or feature not in {
                "PPL", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPLC", "PPLX"
            }:
                continue
            aliases = {key(fields[1]), key(fields[2])}
            for name in aliases & required:
                rank = (feature != "PPLX", int(fields[14] or 0))
                candidates[name].append((rank, fields[0], fields[4], fields[5]))
    result = {}
    for name, matches in candidates.items():
        matches.sort(reverse=True)
        if len(matches) > 1 and matches[0][0] == matches[1][0]:
            continue  # An explicit override is required for an ambiguous settlement.
        _, _, lat, lon = matches[0]
        result[name] = checked_coordinates(lat, lon)
    return result


def load_cities(cache, overrides=None):
    """Resolve waypoints by name. A CSV with name,lat,lon can override any city."""
    population = load_population()
    known_names = {key(name) for name, _ in population}
    points = {}
    if overrides is not None:
        with overrides.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                name = key(row["name"])
                if name not in known_names or name in points:
                    raise ValueError(f"Unknown or repeated coordinate override: {row['name']}")
                points[name] = checked_coordinates(row["lat"], row["lon"])

    # Use points in the historic centres of the two combined municipalities.
    # Starý Smokovec represents the dispersed municipality of Vysoké Tatry.
    points.setdefault(key("Bratislava"), (48.1405887, 17.1123274))
    points.setdefault(key("Košice"), (48.72731, 21.25345))
    points.setdefault(key("Vysoké Tatry"), (49.1414, 20.22097))

    if known_names - points.keys():
        source = cache / "slovakia-cities.csv"
        if not source.exists():
            download(COORDINATES_URL, source)
        geoweb = geoweb_coordinates(source)
        for name in known_names - points.keys():
            matches = geoweb.get(name, set())
            if len(matches) == 1:
                points[name] = checked_coordinates(*next(iter(matches)))

    missing = known_names - points.keys()
    if missing:
        source = cache / "SK.zip"
        if not source.exists():
            download(GEONAMES_URL, source)
        points.update(geonames_coordinates(source, missing))

    unresolved = [name for name, _ in population if key(name) not in points]
    if unresolved:
        raise ValueError(
            "Provide a name,lat,lon coordinate override for: " + ", ".join(unresolved)
        )

    cities = [City(name, pop, *points[key(name)]) for name, pop in population]
    if len({city.coordinate for city in cities}) != len(cities):
        raise ValueError("Two towns share a coordinate. Check the source or overrides.")
    return cities

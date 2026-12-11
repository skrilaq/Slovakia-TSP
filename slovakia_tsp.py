"""Command-line application for the 141-town Slovak road TSP."""

import argparse
import csv
from html import escape
import math
from pathlib import Path
import subprocess
import sys
from urllib.error import URLError

from cities import key, load_cities, load_population, BANK_THRESHOLD
from roads import (
    acquire_matrix, prepare_graph, read_json, route_leg, serve_graph, write_json,
    UNITS_PER_KM, UNITS_PER_METRE,
)
from solver import bank_intervals, rotate, solve, spacing_bounds, tour_cost

DEFAULT_OSRM = "http://127.0.0.1:5000"


def city_index(cities, name):
    wanted = key(name)
    for i, city in enumerate(cities):
        if key(city.name) == wanted:
            return i
    raise ValueError(f"Unknown starting city: {name}")


def itinerary(cities, costs, closed_tour):
    """Report stop 1 through stop 142, with incoming distance at each row."""
    rows = []
    cumulative = 0
    for pos, index in enumerate(closed_tour):
        city = cities[index]
        leg = costs[closed_tour[pos - 1]][index] if pos else 0
        cumulative += leg
        rows.append({
            "stop": pos + 1,
            "city": city.name,
            "population": city.population,
            "bank": city.bank,
            "leg_decimetres": leg,
            "leg_km": leg / UNITS_PER_KM,
            "cumulative_km": cumulative / UNITS_PER_KM,
        })
    return rows


def interval_rows(cities, costs, tour, banks):
    """Bank intervals use one-based stops and retain the closing interval."""
    rows = []
    n = len(tour)
    for first, last, gap in bank_intervals(tour, banks):
        distance = sum(
            costs[tour[(first + k) % n]][tour[(first + k + 1) % n]]
            for k in range(gap)
        )
        rows.append({
            "from_stop": first + 1,
            "from_bank": cities[tour[first]].name,
            "to_stop": last + 1,
            "to_bank": cities[tour[last]].name,
            "gap_legs": gap,
            "intervening_stops": gap - 1,
            "interval_km": distance / UNITS_PER_KM,
        })
    return rows


def validate_report(report, cities, matrix, start, banks, bounds):
    """Reconstruct the itinerary from names and check every reported leg."""
    costs = matrix.costs
    n = len(cities)
    if report["matrix"] != matrix.provenance or report["spacing_legs"] != list(bounds):
        raise ValueError("Report uses a different road matrix or spacing rule.")
    names = {city.name: i for i, city in enumerate(cities)}
    try:
        closed = [names[row["city"]] for row in report["itinerary"]]
    except KeyError as error:
        raise ValueError(f"Unknown city or missing field: {error}") from error
    if len(closed) != n + 1 or closed[0] != start or closed[-1] != start:
        raise ValueError(f"Expected {n} visits plus a return to {cities[start].name}.")
    tour = closed[:-1]
    if set(tour) != set(range(n)):
        raise ValueError("The route must visit every city exactly once before returning.")
    gaps = bank_intervals(tour, banks)
    low, high = bounds
    if len(gaps) != len(banks) or any(not low <= gap <= high for _, _, gap in gaps):
        raise ValueError(f"A cyclic bank interval is outside [{low}, {high}].")
    if report["itinerary"] != itinerary(cities, costs, closed):
        raise ValueError("Some reported stops, leg distances or cumulative totals are incorrect.")
    if report["bank_intervals"] != interval_rows(cities, costs, tour, banks):
        raise ValueError("Some reported bank intervals are incorrect.")
    distance = tour_cost(tour, costs)
    if report["total_decimetres"] != distance or report["total_km"] != distance / UNITS_PER_KM:
        raise ValueError("Reported total differs from the sum of matrix entries.")
    return closed


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_report(report):
    print(f"\n{report['total_km']:,.4f} km | {report['status']}")
    print(f"Lower bound: {report['lower_bound_km']:,.4f} km")
    print(f"Bound gap (upper minus lower, divided by upper): {report['gap_percent']:.2f}%")
    print(f"CP-SAT: {report['cp_sat_status'] or 'not run'}")
    print("\nStop  City                         Leg (km)    Total (km)")
    for row in report["itinerary"]:
        bank_mark = "*" if row["bank"] else " "
        print(
            f"{row['stop']:>4} {bank_mark}{row['city']:<27} "
            f"{row['leg_km']:>9.4f}  {row['cumulative_km']:>11.4f}"
        )
    # print("\nBank intervals (*), using one-based stops on the cycle")
    # for row in report["bank_intervals"]:
    #     print(
    #         f"{row['from_stop']:>3} {row['from_bank']} -> "
    #         f"{row['to_stop']:>3} {row['to_bank']}: {row['gap_legs']} legs, "
    #         f"{row['intervening_stops']} intervening stops, {row['interval_km']:,.4f} km"
    #     )


def check_live_legs(base_url, cities, matrix, closed, make_geometry=False):
    """Re-query each route using the same snapped OSM points as the table."""
    paths = []
    for i, j in zip(closed, closed[1:]):
        waypoints = matrix.waypoints
        hints = [waypoints[i]["hint"], waypoints[j]["hint"]]
        leg, _ = route_leg(base_url, cities[i], cities[j], hints, make_geometry)
        expected = matrix.costs[i][j] / UNITS_PER_METRE
        if not math.isclose(leg["distance"], expected, rel_tol=0, abs_tol=2.0):
            raise ValueError(
                f"Live route differs from cached matrix: {cities[i].name} -> {cities[j].name}. "
                f"Table {expected:.1f} m, live route {leg['distance']:.1f} m."
            )
        if make_geometry:
            paths.append([(lat, lon) for lon, lat in leg["geometry"]["coordinates"]])
    return paths


def write_map(path, cities, matrix, closed, paths):
    import folium

    snapped = [(lat, lon) for lon, lat in (w["location"] for w in matrix.waypoints)]
    result = folium.Map(location=snapped[closed[0]], zoom_start=7)
    for number, (i, j, points) in enumerate(zip(closed, closed[1:], paths), 1):
        label = f"{number}. {cities[i].name} → {cities[j].name}"
        folium.PolyLine(points, weight=3, opacity=0.75, tooltip=escape(label)).add_to(result)
    for number, index in enumerate(closed[:-1], 1):
        city = cities[index]
        label = f"{number}. {city.name} · {city.population:,}"
        if city.bank:
            label += " · Bank"
        folium.CircleMarker(
            snapped[index], radius=7 if city.bank else 4,
            color="#b42318" if city.bank else "#1c487b",
            fill=True, fill_opacity=0.9, tooltip=escape(label),
        ).add_to(result)
    result.fit_bounds(snapped)
    result.save(str(path))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Download and preprocess the OSM graph")
    prepare.add_argument("--pbf", type=Path, help="Use a saved Geofabrik OSM PBF")
    serve = commands.add_parser("serve", help="Serve the prepared road graph on localhost")
    serve.add_argument("--port", type=int, default=5000)
    commands.add_parser("cities", help="Print all populations and bank stops")
    optimize = commands.add_parser("solve", help="Compute a validated route")
    verify = commands.add_parser("verify", help="Recheck a saved tour against its matrix")
    for command in (optimize, verify):
        command.add_argument("--start", default="Bratislava")
        command.add_argument("--tolerance", type=int, default=0, metavar="LEGS")
        command.add_argument("--coordinates", type=Path, metavar="CSV")
        command.add_argument("--osrm-url", default=DEFAULT_OSRM)
        command.add_argument("--check-roads", action="store_true")
    optimize.add_argument("--output", type=Path, default=Path("results"))
    optimize.add_argument("--seconds", type=float, default=120, help="CP-SAT time limit, or 0")
    optimize.add_argument("--steps", type=int, default=250_000, help="Annealing moves")
    optimize.add_argument("--seed", type=int, default=7)
    optimize.add_argument("--workers", type=int, default=4)
    optimize.add_argument("--refresh-matrix", action="store_true")
    optimize.add_argument("--map", action="store_true", help="Write an interactive road map")
    verify.add_argument("report", type=Path)
    return parser.parse_args()


def run(args):
    road_dir = args.cache / "road"
    if args.command == "prepare":
        prepare_graph(road_dir, args.pbf)
        return
    if args.command == "serve":
        serve_graph(road_dir, args.port)
        return
    if args.command == "cities":
        population = load_population()
        for i, (name, value) in enumerate(population, 1):
            print(f"{i:>3}  {name:<27}  {value:>7,}" + ("  BANK" if value > BANK_THRESHOLD else ""))
        print(f"\n{len(population)} cities; {sum(p > BANK_THRESHOLD for _, p in population)} banks")
        return

    dataset = read_json(road_dir / "dataset.json")
    cities = load_cities(args.cache, args.coordinates)
    start = city_index(cities, args.start)
    banks = frozenset(i for i, city in enumerate(cities) if city.bank)
    bounds = spacing_bounds(len(cities), len(banks), args.tolerance)
    matrix = acquire_matrix(
        cities, args.cache / "matrix.json", dataset, args.osrm_url,
        refresh=getattr(args, "refresh_matrix", False),
    )
    if args.command == "verify":
        validate = read_json(args.report)
        closed = validate_report(validate, cities, matrix, start, banks, bounds)
        if args.check_roads:
            check_live_legs(args.osrm_url, cities, matrix, closed)
        print(f"Verified {len(cities)} stops, {len(banks)} cyclic bank intervals and all leg distances.")
        return

    if (
        not math.isfinite(args.seconds) or args.seconds < 0 or args.steps < 0
        or args.workers < 1 or not 0 <= args.seed < 2**31
    ):
        raise ValueError("Use finite, nonnegative seconds and steps, positive workers, and a 31-bit seed.")
    outcome = solve(matrix.costs, banks, bounds, args.seed, args.steps, args.seconds, args.workers)
    tour = rotate(outcome.tour, start)
    closed = tour + [tour[0]]
    report = {
        "matrix": matrix.provenance,
        "seed": args.seed,
        "annealing_steps_requested": args.steps,
        "cp_sat_seconds": args.seconds,
        "workers": args.workers,
        "status": outcome.status,
        "cp_sat_status": outcome.cp_sat_status,
        "spacing_legs": list(bounds),
        "total_decimetres": outcome.cost,
        "total_km": outcome.cost / UNITS_PER_KM,
        "lower_bound_decimetres": outcome.lower_bound,
        "lower_bound_km": outcome.lower_bound / UNITS_PER_KM,
        "gap_percent": 100 * (outcome.cost - outcome.lower_bound) / outcome.cost,
        "itinerary": itinerary(cities, matrix.costs, closed),
        "bank_intervals": interval_rows(cities, matrix.costs, tour, banks),
    }
    validate_report(report, cities, matrix, start, banks, bounds)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "itinerary.csv", report["itinerary"])
    write_csv(args.output / "bank_intervals.csv", report["bank_intervals"])
    write_json(args.output / "report.json", report)
    print_report(report)
    if args.map or args.check_roads:
        paths = check_live_legs(args.osrm_url, cities, matrix, closed, args.map)
        if args.map:
            write_map(args.output / "route.html", cities, matrix, closed, paths)


def main():
    try:
        run(parse_args())
    except (ValueError, KeyError, OSError, URLError, RuntimeError,
            ModuleNotFoundError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Regression tests for the solver, road cache and independent verifier."""

from copy import deepcopy
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cities import City, load_population
from roads import RoadMatrix, UNITS_PER_KM, acquire_matrix, check_matrix
from slovakia_tsp import interval_rows, itinerary, validate_report
from solver import bank_intervals, lower_bound, rotate, solve, spacing_bounds, tour_cost


def make_report(cities, matrix, tour, banks, bounds):
    cost = tour_cost(tour, matrix.costs)
    return {
        "matrix": matrix.provenance,
        "spacing_legs": list(bounds),
        "itinerary": itinerary(cities, matrix.costs, tour + [tour[0]]),
        "bank_intervals": interval_rows(cities, matrix.costs, tour, banks),
        "total_decimetres": cost,
        "total_km": cost / UNITS_PER_KM,
    }


class TspTests(unittest.TestCase):
    def toy(self):
        n = 7
        return [
            [0 if i == j else 1 if j == (i + 1) % n else 100 + 2 * i + j
             for j in range(n)]
            for i in range(n)
        ], {0, 1, 2}

    def brute_force(self, costs, banks, bounds):
        low, high = bounds
        tours = ([0, *path] for path in permutations(range(1, len(costs))))
        return min(
            tour_cost(tour, costs)
            for tour in tours
            if all(low <= gap <= high for _, _, gap in bank_intervals(tour, banks))
        )

    def test_population_snapshot(self):
        data = load_population()
        self.assertEqual(len(data), 141)
        self.assertEqual(sum(p for _, p in data), 2_812_462)
        self.assertEqual(sum(p > 50_000 for _, p in data), 9)
        self.assertEqual(spacing_bounds(141, 9), (15, 16))
        self.assertEqual(spacing_bounds(141, 9, 1), (14, 17))
        self.assertFalse(City("Threshold", 50_000, 48, 19).bank)

    def test_closing_bank_gap_and_non_bank_start(self):
        original = [0, 3, 4, 1, 5, 2, 6]
        tour = rotate(original, 3)
        self.assertEqual(bank_intervals(tour, {0, 1, 2}), [(2, 4, 2), (4, 6, 2), (6, 2, 3)])
        self.assertEqual(bank_intervals([0, 1, 2], {1}), [(1, 1, 3)])

    def test_lower_bound_and_heuristic(self):
        costs, banks = self.toy()
        bounds = spacing_bounds(len(costs), len(banks))
        exact = self.brute_force(costs, banks, bounds)
        solution = solve(costs, banks, bounds, steps=1500, seconds=0)
        self.assertLessEqual(lower_bound(costs, solution.cost), exact)
        self.assertLessEqual(exact, solution.cost)
        self.assertEqual(set(solution.tour), set(range(len(costs))))
        self.assertEqual(solution.cost, tour_cost(solution.tour, costs))
        self.assertTrue(all(2 <= gap <= 3 for _, _, gap in bank_intervals(solution.tour, banks)))

    def test_cp_sat_matches_brute_force(self):
        try:
            from ortools.sat.python import cp_model  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("OR-Tools is unavailable")
        costs, banks = self.toy()
        bounds = spacing_bounds(len(costs), len(banks))
        optimum = self.brute_force(costs, banks, bounds)
        result = solve(costs, banks, bounds, steps=100, seconds=15, workers=1)
        self.assertEqual(result.status, "OPTIMAL")
        self.assertEqual(result.cost, optimum)
        self.assertEqual(result.lower_bound, optimum)

    def test_full_size_report_rejects_mutations(self):
        cities = [City(name, pop, 48, 19) for name, pop in load_population()]
        n = len(cities)
        banks = {i for i, city in enumerate(cities) if city.bank}
        costs = [[0 if i == j else 10 + (i * 13 + j * 7) % 500 for j in range(n)] for i in range(n)]
        matrix = RoadMatrix(costs, [], {"fixture": "synthetic directed costs"})
        bounds = spacing_bounds(n, len(banks))
        start = n - 1
        solution = solve(costs, banks, bounds, steps=120, seconds=0)
        tour = rotate(solution.tour, start)
        report = make_report(cities, matrix, tour, banks, bounds)
        self.assertEqual(validate_report(report, cities, matrix, start, banks, bounds), tour + [start])
        self.assertEqual(sorted(r["gap_legs"] for r in report["bank_intervals"]), [15] * 3 + [16] * 6)

        mutations = [
            ("itinerary", 2, "city", report["itinerary"][1]["city"]),
            ("itinerary", -1, "city", cities[0].name),
            ("itinerary", -1, "leg_decimetres", -1),
            ("bank_intervals", -1, "gap_legs", 99),
        ]
        for group, row, field, wrong in mutations:
            with self.subTest(group=group, row=row, field=field):
                bad = deepcopy(report)
                bad[group][row][field] = wrong
                with self.assertRaises(ValueError):
                    validate_report(bad, cities, matrix, start, banks, bounds)

    def test_asymmetric_road_cache(self):
        cities = [City("A", 60_000, 48, 18), City("B", 4000, 49, 19)]
        waypoints = [
            {"location": [city.lon, city.lat], "hint": city.name, "distance": 1}
            for city in cities
        ]
        table = {
            "distances": [[0, 123.4], [135.6, 0]],
            "sources": waypoints,
            "destinations": waypoints,
        }
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "matrix.json"
            with patch("roads.route_leg"), patch("roads.request_osrm", return_value=table):
                first = acquire_matrix(cities, cache, {"test": 1}, "http://localhost:5000")
            with patch("roads.request_osrm", side_effect=AssertionError("unexpected network call")):
                second = acquire_matrix(cities, cache, {"test": 1}, "http://localhost:5000")
            self.assertEqual(first.costs, [[0, 1234], [1356, 0]])
            self.assertEqual(first, second)
            with self.assertRaises(ValueError):
                check_matrix([[0, 1200], [0, 0]], 2)


if __name__ == "__main__":
    unittest.main()

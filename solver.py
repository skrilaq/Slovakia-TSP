"""Constrained directed TSP, feasible warm starts and independent lower bounds."""

from dataclasses import dataclass
import math
from random import Random
from statistics import median


def spacing_bounds(count, bank_count, tolerance=0):
    """Integer interval for cyclic bank gaps, measured in tour legs."""
    if not 1 <= bank_count <= count or tolerance < 0:
        raise ValueError("Require at least one bank stop and a nonnegative tolerance.")
    quotient, remainder = divmod(count, bank_count)
    return max(1, quotient - tolerance), min(count, quotient + bool(remainder) + tolerance)


def bank_intervals(tour, banks):
    """Return pairs of zero-based positions and forward gaps, including wraparound."""
    positions = [pos for pos, city in enumerate(tour) if city in banks]
    if not positions:
        return []
    next_positions = positions[1:] + [positions[0] + len(tour)]
    return [
        (first, second % len(tour), second - first)
        for first, second in zip(positions, next_positions)
    ]


def rotate(tour, start):
    position = tour.index(start)
    return tour[position:] + tour[:position]


def tour_cost(tour, costs):
    return sum(costs[tour[pos - 1]][city] for pos, city in enumerate(tour))


def balanced_seed(costs, banks, rng, root, attempt):
    """Build a feasible seed by inserting banks at balanced cyclic positions."""
    n = len(costs)
    q, remainder = divmod(n, len(banks))
    gaps = [q + 1] * remainder + [q] * (len(banks) - remainder)
    rng.shuffle(gaps)
    ordered = [root]
    remaining = set(range(n)) - {root}
    while remaining:
        row = costs[ordered[-1]]
        choices = sorted(remaining, key=lambda city: (row[city], city))
        # Mostly greedy with occasional alternatives to diversify restarts.
        width = min(len(choices), 3) if attempt and rng.random() < 0.18 else 1
        chosen = choices[rng.randrange(width)]
        ordered.append(chosen)
        remaining.remove(chosen)

    bank_order = iter(city for city in ordered if city in banks)
    other_order = iter(city for city in ordered if city not in banks)
    tour = []
    for gap in gaps:
        tour.append(next(bank_order))
        tour.extend(next(other_order) for _ in range(gap - 1))
    return tour


def anneal(costs, banks, bounds, seed, steps):
    """Explore swaps, short block moves and reversals that preserve spacing."""
    rng = Random(seed)
    n = len(costs)
    root = min(banks)
    distances = [
        min(value for j, value in enumerate(row) if i != j)
        for i, row in enumerate(costs)
    ]
    warm_temperature = max(1, 2 * median(distances))
    best_tour = balanced_seed(costs, banks, rng, root, 0)
    best_cost = tour_cost(best_tour, costs)
    restarts = min(5, max(1, steps // 1000))
    iterations = steps // restarts

    if n < 3:
        return best_tour

    for attempt in range(restarts):
        current = balanced_seed(costs, banks, rng, root, attempt)
        if attempt in (2, 4):
            current = best_tour.copy()
        value = tour_cost(current, costs)
        if value < best_cost:
            best_tour, best_cost = current, value

        temperature = warm_temperature
        cooling = 0.002 ** (1 / max(1, iterations))
        for _ in range(iterations):
            temperature *= cooling
            a, b = rng.sample(range(1, n), 2)
            move = rng.randrange(3)
            candidate = current.copy()
            if move == 0:
                candidate[a], candidate[b] = candidate[b], candidate[a]
            elif move == 1:
                length = min(rng.randrange(1, 4), n - a)
                block = candidate[a:a + length]
                del candidate[a:a + length]
                b = min(b, len(candidate))
                candidate[b:b] = block
            else:
                lo, hi = sorted((a, b))
                candidate[lo:hi + 1] = reversed(candidate[lo:hi + 1])

            low, high = bounds
            if any(not low <= gap <= high for _, _, gap in bank_intervals(candidate, banks)):
                continue
            new_cost = tour_cost(candidate, costs)
            if new_cost <= value or rng.random() < math.exp((value - new_cost) / temperature):
                current, value = candidate, new_cost
                if value < best_cost:
                    best_tour, best_cost = current, value

    return best_tour


def lower_bound(costs, upper_bound, iterations=75):
    """Combine directed degree bounds with an integer Held–Karp 1-tree bound."""
    n = len(costs)
    outgoing = sum(min(costs[i][j] for j in range(n) if i != j) for i in range(n))
    incoming = sum(min(costs[i][j] for i in range(n) if i != j) for j in range(n))
    best = max(outgoing, incoming)
    if n < 3:
        return best

    symmetric = [[min(costs[i][j], costs[j][i]) for j in range(n)] for i in range(n)]
    penalties = [0] * n
    for _ in range(iterations):
        # A minimum spanning tree without vertex 0, plus its two cheapest edges.
        def adjusted(i, j):
            return symmetric[i][j] + penalties[i] + penalties[j]

        unseen = set(range(2, n))
        parent = [1] * n
        min_edge = [adjusted(1, j) for j in range(n)]
        degrees = [0] * n
        weight = 0
        while unseen:
            node = min(unseen, key=min_edge.__getitem__)
            unseen.remove(node)
            weight += min_edge[node]
            degrees[node] += 1
            degrees[parent[node]] += 1
            for other in unseen:
                edge = adjusted(node, other)
                if edge < min_edge[other]:
                    min_edge[other] = edge
                    parent[other] = node

        root_neighbours = sorted(range(1, n), key=lambda j: adjusted(0, j))[:2]
        for neighbour in root_neighbours:
            weight += adjusted(0, neighbour)
            degrees[neighbour] += 1
        degrees[0] = 2
        bound = weight - 2 * sum(penalties)
        best = max(best, bound)
        slack = [d - 2 for d in degrees]
        norm = sum(d * d for d in slack)
        if norm == 0 or best == upper_bound:
            break
        # The step affects search quality only. Each evaluated tree gives a valid bound.
        step = max(1, (upper_bound - bound) // (2 * norm))
        penalties = [p + step * d for p, d in zip(penalties, slack)]
    return best


@dataclass(frozen=True)
class Solution:
    tour: list[int]
    cost: int
    lower_bound: int
    status: str
    cp_sat_status: str | None


def solve(costs, banks, bounds, seed=7, steps=250_000, seconds=120, workers=4):
    """Improve a feasible tour with CP-SAT and retain it if the solver times out."""
    n = len(costs)
    tour = anneal(costs, banks, bounds, seed, steps)
    incumbent = tour_cost(tour, costs)
    bound = lower_bound(costs, incumbent)
    cp_sat_status = None
    if bound > incumbent:
        raise RuntimeError("Independent lower bound exceeds the incumbent.")

    if seconds > 0 and bound < incumbent:
        from ortools.sat.python import cp_model

        model = cp_model.CpModel()
        low, high = bounds
        clocks = [
            model.new_int_var(0, 0, f"bank_{i}") if i in banks
            else model.new_int_var(1, high - 1, f"since_bank_{i}")
            for i in range(n)
        ]
        hint_next = dict(zip(tour, tour[1:] + tour[:1]))
        elapsed = 0
        for i in tour:  # The warm start is anchored at a bank.
            elapsed = 0 if i in banks else elapsed + 1
            model.add_hint(clocks[i], elapsed)
        arcs = []
        objective_terms = []
        for i in range(n):
            for j in range(n):
                if i == j or (low > 1 and i in banks and j in banks):
                    continue
                chosen = model.new_bool_var(f"arc_{i}_{j}")
                arcs.append((i, j, chosen))
                model.add_hint(chosen, int(hint_next[i] == j))
                if j in banks:
                    model.add(clocks[i] >= low - 1).only_enforce_if(chosen)
                else:
                    model.add(clocks[j] == clocks[i] + 1).only_enforce_if(chosen)
                objective_terms.append(costs[i][j] * chosen)

        model.add_circuit(arcs)
        objective = model.new_int_var(bound, incumbent, "distance")
        model.add(objective == sum(objective_terms))
        model.add_hint(objective, incumbent)
        model.minimize(objective)

        engine = cp_model.CpSolver()
        engine.parameters.max_time_in_seconds = seconds
        engine.parameters.num_search_workers = workers
        engine.parameters.random_seed = seed
        outcome = engine.solve(model)
        cp_sat_status = engine.status_name(outcome)
        if outcome in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
            raise RuntimeError(f"Exact model returned {cp_sat_status} for a feasible instance.")
        if outcome in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            next_city = {i: j for i, j, chosen in arcs if engine.boolean_value(chosen)}
            tour = [min(banks)]
            for _ in range(n - 1):
                tour.append(next_city[tour[-1]])
            if next_city[tour[-1]] != tour[0]:
                raise RuntimeError("CP-SAT tour did not close.")
            incumbent = engine.value(objective)
        bound = max(bound, math.floor(engine.best_objective_bound))
        if outcome == cp_model.OPTIMAL:
            bound = incumbent

    if bound > incumbent:
        raise RuntimeError("Solver lower bound exceeds the incumbent.")
    return Solution(
        tour, incumbent, bound, "OPTIMAL" if bound == incumbent else "FEASIBLE",
        cp_sat_status,
    )

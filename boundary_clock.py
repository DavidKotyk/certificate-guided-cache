"""Compose terminal reductions while preserving return locations and timing moments."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
from itertools import combinations
from pathlib import Path
from random import Random
from time import perf_counter_ns, process_time_ns

import networkx as nx
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu


CONTRACTS = ("terminal-current", "return-location", "first-time-moment", "second-factorial-time-moment")
PACKAGES = ("response", "response-degrees", "response-mass", "response-curvature")
QUERIES = 8
TOLERANCE = 1e-8


@dataclass(frozen=True)
class Jet:
    response: np.ndarray
    mass: np.ndarray
    curvature: np.ndarray
    degree: np.ndarray


def idx(rows, cols):
    return np.ix_(rows, cols)


def graph_jet(adj):
    degree = adj.sum(axis=1)
    return Jet(np.diag(degree) - adj, np.diag(degree), np.zeros_like(adj), degree)


def reduce(source, frozen):
    """Use the constant, linear and quadratic coefficients after block elimination."""
    eliminated = tuple(i for i in range(len(source.degree)) if i not in frozen)
    if not eliminated:
        return source
    n, b = len(source.degree), len(frozen)
    harmonic = np.zeros((n, b))
    harmonic[list(frozen)] = np.eye(b)
    factor = lu_factor(source.response[idx(eliminated, eliminated)])
    harmonic[list(eliminated)] = -lu_solve(factor, source.response[idx(eliminated, frozen)])
    response = source.response[list(frozen)] @ harmonic
    scattered = source.mass @ harmonic
    coupling = scattered[list(eliminated)]
    mass = harmonic.T @ scattered
    curvature = harmonic.T @ source.curvature @ harmonic - coupling.T @ lu_solve(factor, coupling)
    return Jet(response, mass, curvature, source.degree[list(frozen)])


def issued(interface, package):
    response = interface.response
    d = np.diag(response) if package == 0 else interface.degree
    d = d[:, None]
    return_location = np.eye(len(d)) - response / d
    first_time = return_location if package < 2 else (interface.mass - response) / d
    second_factorial = np.zeros_like(response) if package < 3 else -2 * interface.curvature / d
    return response, return_location, first_time, second_factorial


def reference(adj, boundary, sparse=False):
    """Independent first-step equations on the original walk and current sums on original edges."""
    interior = tuple(i for i in range(len(adj)) if i not in boundary)
    degree = adj.sum(axis=1)
    p = adj / degree[:, None]
    step = p[idx(interior, interior)]
    exiting = p[idx(interior, boundary)]
    entering = p[idx(boundary, interior)]
    system = np.eye(len(interior)) - step
    if sparse:
        solve = splu(csc_matrix(system)).solve
    else:
        factor = lu_factor(system)
        def solve(rhs):
            return lu_solve(factor, rhs)
    hitting = solve(exiting)
    internal_first = solve(hitting)
    # For integer duration T ≥ 1, T(T−1) gains 2 times the remaining duration after one step.
    internal_second = solve(2 * step @ internal_first)
    jump = p[idx(boundary, boundary)] + entering @ hitting
    first = jump + entering @ internal_first
    second = entering @ (2 * internal_first + internal_second)
    boundary_values = np.eye(len(boundary))
    currents = (degree[list(boundary), None] * boundary_values
                - adj[idx(boundary, boundary)] @ boundary_values - adj[idx(boundary, interior)] @ hitting)
    return currents, jump, first, second


def exact_pair(name, edges):
    n = max(max(u, v) for u, v, _ in edges) + 1
    adj = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for a, b, c in edges:
        adj[a][b] += c
        adj[b][a] += c
    d = [sum(q) for q in adj]
    p = [[value / degree for value in row] for degree, row in zip(d, adj, strict=True)]
    m = n - 2

    def solve(b):
        cols = len(b[0]) if b else 2
        augmented = [[Fraction(i == j) - p[i + 2][j + 2] for j in range(m)] + list(rhs)
                     for i, rhs in enumerate(b)]
        for i in range(m):
            selected = next(j for j in range(i, m) if augmented[j][i])
            augmented[i], augmented[selected] = augmented[selected], augmented[i]
            denominator = augmented[i][i]
            augmented[i] = [x / denominator for x in augmented[i]]
            for j in range(m):
                if j != i:
                    f = augmented[j][i]
                    augmented[j] = [x - f * y for x, y in zip(augmented[j], augmented[i], strict=True)]
        return [r[m:m + cols] for r in augmented]

    hitting = solve([row[:2] for row in p[2:]])
    first = solve(hitting)
    next_moment = solve(first)

    def projection(table, i, j):
        return sum(p[i][k + 2] * table[k][j] for k in range(m))

    jump = [[p[i][j] + projection(hitting, i, j) for j in range(2)] for i in range(2)]
    currents = [[d[i] * (Fraction(i == j) - jump[i][j]) for j in range(2)] for i in range(2)]
    time = [[jump[i][j] + projection(first, i, j) for j in range(2)] for i in range(2)]
    second = [[2 * projection(next_moment, i, j) for j in range(2)] for i in range(2)]
    return name, (currents, jump, time, second), (d[:2], time)


def counterexamples():
    base = ((0, 2, 1), (2, 1, 1))
    cases = [
        (exact_pair("direct", ((0, 1, 1),)), exact_pair("subdivision", ((0, 2, 2), (2, 1, 2))), 1),
        (exact_pair("path", base), exact_pair("path-with-dead-end", (*base, (2, 3, 1))), 2),
        (exact_pair("dead-end-chain", (*base, (2, 3, 1), (3, 4, 1))),
         exact_pair("two-dead-end-leaves", (*base, (2, 3, 1), (2, 4, 1))), 3),
    ]
    outcomes = []
    for (aname, a, ap), (bname, b, bp), first_difference in cases:
        if a[:first_difference] != b[:first_difference] or a[first_difference] == b[first_difference]:
            raise RuntimeError("Rational counterexample did not isolate the missing observable")
        if first_difference > 1 and ap[0] != bp[0]:
            raise RuntimeError("Expected identical original terminal degrees")
        if first_difference == 3 and ap != bp:
            raise RuntimeError("Expected identical return-mass interfaces")
        outcomes.append({"pair": [aname, bname], "first_difference": CONTRACTS[first_difference],
                         "common": a[:first_difference], "left": a[first_difference], "right": b[first_difference]})
    return outcomes


def public_graphs():
    constructors = (nx.karate_club_graph, nx.davis_southern_women_graph, nx.florentine_families_graph, nx.tutte_graph)
    for make in constructors:
        graph = make()
        yield make.__name__, nx.to_numpy_array(graph, weight=None)
    for j in range(12):
        rng = Random(865511 + j * 7901)
        n = 12 + j * 5
        adj = np.zeros((n, n))
        for k in range(1, n):
            adj[k - 1, k] = adj[k, k - 1] = rng.randrange(1, 5)
        for a, b in combinations(range(n), 2):
            if not adj[a, b] and rng.random() < (0.06 + 0.05 * (j % 3)):
                adj[a, b] = adj[b, a] = rng.randrange(1, 6)
        yield f"weighted-{j}", adj


def close(a, b):
    return bool(np.allclose(a, b, atol=TOLERANCE, rtol=TOLERANCE))


def run_graph(name, adj, commitment, archive):
    n = len(adj)
    rng = Random(179429 + n * 201)
    retained = tuple(sorted(rng.sample(range(n), max(6, int(n * 0.4)))))
    nested = []
    while len(nested) < QUERIES:
        choice = tuple(sorted(rng.sample(range(len(retained)), rng.choice([3, 4]))))
        if choice not in nested:
            nested.append(choice)
    commitment.write(json.dumps({"graph": name, "retained": retained, "nested": nested,
                                 "typed": dict(zip(CONTRACTS, PACKAGES, strict=True)),
                                 "size_first": PACKAGES[:2]}) + "\n")
    commitment.flush()
    timings = {"prepare": [], "staged": [], "fresh_dense": [], "fresh_sparse": []}
    measurements = []
    for repeat in range(3):
        start = process_time_ns()
        checkpoint = reduce(graph_jet(adj), retained)
        timings["prepare"].append(process_time_ns() - start)
        snapshots = []
        start = process_time_ns()
        reduced = [reduce(checkpoint, steps) for steps in nested]
        timings["staged"].append(process_time_ns() - start)
        all_final = [tuple(retained[i] for i in sub) for sub in nested]
        start = process_time_ns()
        dense = [reference(adj, final) for final in all_final]
        timings["fresh_dense"].append(process_time_ns() - start)
        start = process_time_ns()
        sparse = [reference(adj, final, sparse=True) for final in all_final]
        timings["fresh_sparse"].append(process_time_ns() - start)
        if repeat == 0:
            for final, candidate, truth, independent_sparse in zip(all_final, reduced, dense, sparse, strict=True):
                if not all(close(x, y) for x, y in zip(truth, independent_sparse, strict=True)):
                    raise RuntimeError("Direct solvers disagree")
                comparisons = [[close(result, target) for result, target in zip(issued(candidate, package), truth, strict=True)]
                               for package in range(len(PACKAGES))]
                if not all(comparisons[-1]):
                    raise RuntimeError("Staged highest-order interface disagrees with native first-step equations")
                snapshots.append({"terminals": final, "matches_by_package": comparisons,
                                  "maximum_residual": max(float(np.max(abs(x-y))) for x, y in zip(
                                      issued(candidate, 3), truth, strict=True))})
            measurements = snapshots
            archive.write(json.dumps({"graph": name, "retained": retained, "degree": checkpoint.degree.tolist(),
                                      "response": checkpoint.response.tolist(), "mass": checkpoint.mass.tolist(),
                                      "curvature": checkpoint.curvature.tolist()}, separators=(",", ":")) + "\n")
    return {"graph": name, "vertices": n, "retained": len(retained), "boundaries": measurements,
            "cpu_ns": {k: sorted(v)[1] for k, v in timings.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    p = parser.parse_args().output
    p.mkdir()
    began = perf_counter_ns()
    with (p / "commitment.jsonl").open("x") as commit, (p / "interfaces.jsonl").open("x") as archive:
        reports = [run_graph(name, adj, commit, archive) for name, adj in public_graphs()]
    with (p / "result.json").open("x") as out:
        json.dump({"graphs": reports, "rational_counterexamples": counterexamples(),
                   "wall_ns": perf_counter_ns() - began}, out, default=str)
        out.write("\n")


if __name__ == "__main__":
    main()

"""Price staged and full-graph discounted-return solvers on repeated mesh queries."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
import math
import platform
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix, diags, eye
from scipy.sparse.linalg import splu

from boundary_clock import Jet, reduce
from boundary_discount import checkpoint_maximum, native_discounted


SIZES = (12, 18, 24)
PREFIXES = (4, 12, 32, 64, 128, 256, 512)
ARMS = ("staged", "spectral", "direct-sparse", "direct-modal")
TOLERANCES = (1e-4, 1e-3, 1e-2)
REPEATS = 7


@dataclass(frozen=True)
class Slice:
    transient: csc_matrix
    within: np.ndarray
    coupling: np.ndarray


@dataclass(frozen=True)
class Certificate:
    response: np.ndarray
    mass: np.ndarray
    curvature: np.ndarray
    amplitude: float
    lifetime: float

    def accepts(self, discount, tolerance):
        ratio = (1 - discount) / discount
        horizon = ratio * self.lifetime
        return float(discount * ratio**2 * self.amplitude * horizon / (1 + horizon)) + 1e-12 <= tolerance

    def execute(self, discount):
        ratio = (1 - discount) / discount
        return np.eye(len(self.response)) - discount * (
            self.response + ratio * self.mass + ratio**2 * self.curvature)


def mesh(side):
    rng = Random(17171473 + side * 47599)
    rows, cols, data = [], [], []
    for row in range(side):
        for col in range(side):
            point = side * row + col
            for r, c in ((row + 1, col), (row, col + 1)):
                if r < side and c < side:
                    other = side * r + c
                    weight = rng.randint(1, 5)
                    rows.extend((point, other))
                    cols.extend((other, point))
                    data.extend((weight, weight))
    return csc_matrix((data, (rows, cols)), shape=(side**2, side**2), dtype=float)


def workload(side):
    rng = Random(27000401 + side * 37831)
    perimeter = tuple(i for i in range(side**2)
                      if i // side in (0, side - 1) or i % side in (0, side - 1))
    scopes = tuple(tuple(sorted(rng.sample(perimeter, 5))) for _ in range(4))
    if len(set(scopes)) != len(scopes):
        raise ValueError("Workload intended to have four distinct scopes")
    requests = [(i % 4, 1 - 10 ** rng.uniform(-6, -1.52), TOLERANCES[(i // 4 + i % 4) % 3])
                for i in range(PREFIXES[-1])]
    if len({(i, z) for i, z, _ in requests}) != len(requests):
        raise ValueError("Repeated numerical answers could admit memoization")
    return perimeter, scopes, requests


def complement(n, kept):
    indices = set(kept)
    return [i for i in range(n) if i not in indices]


def make_checkpoint(adj, degrees, boundary):
    inner = complement(len(degrees), boundary)
    selected = list(boundary)
    between = adj[inner, :][:, selected].toarray()
    factor = splu((diags(degrees[inner], format="csc") - adj[inner, :][:, inner]).tocsc())
    harmonic = factor.solve(between)
    response = np.diag(degrees[selected]) - adj[selected, :][:, selected].toarray() - between.T @ harmonic
    mapped = degrees[inner, None] * harmonic
    mass = np.diag(degrees[selected]) + harmonic.T @ mapped
    curvature = -mapped.T @ factor.solve(mapped)
    maximum = float(factor.solve(degrees[inner]).max())
    return Jet(response, mass, curvature, degrees[selected]), maximum


def normalize(terminal, lifetime):
    scale = np.sqrt(terminal.degree)
    den = np.outer(scale, scale)
    q = terminal.curvature / den
    amplitude = max(0.0, float(np.linalg.eigvalsh(-(q+q.T)/2)[-1]))
    return Certificate(terminal.response / den, terminal.mass / den, q, amplitude, lifetime)


def slices(adj, degrees, scope):
    inner = complement(len(degrees), scope)
    kept = list(scope)
    normalized = diags(1 / np.sqrt(degrees), format="csc") @ adj @ diags(1 / np.sqrt(degrees), format="csc")
    return Slice(normalized[inner, :][:, inner].tocsc(), normalized[kept, :][:, kept].toarray(),
                 normalized[inner, :][:, kept].toarray())


def solve_direct(slice_, discount):
    a = eye(slice_.transient.shape[0], format="csc") - discount * slice_.transient
    bridge = splu(a).solve(slice_.coupling)
    return discount * slice_.within + discount**2 * (slice_.coupling.T @ bridge)


def modal(slice_):
    eig, basis = eigh(slice_.transient.toarray(), check_finite=False)
    return eig, basis.T @ slice_.coupling


def solve_modal(slice_, prepared, discount):
    eig, projected = prepared
    return discount * slice_.within + discount**2 * (projected.T @ (projected / (1 - discount * eig[:, None])))


def serve(arm, adj, perimeter, scopes, requests):
    began = process_time_ns()
    degree = np.asarray(adj.sum(axis=1)).ravel()
    blocks = tuple(slices(adj, degree, boundary) for boundary in scopes)
    certificates = ()
    modal_blocks = tuple(modal(block) for block in blocks) if arm in ("spectral", "direct-modal") else ()
    if arm == "staged":
        checkpoint, lifetime = make_checkpoint(adj, degree, perimeter)
        local = [tuple(perimeter.index(i) for i in scope) for scope in scopes]
        certificates = tuple(normalize(reduce(checkpoint, b), lifetime + checkpoint_maximum(checkpoint, b))
                             for b in local)
    if arm == "spectral":
        certificates = tuple(normalize(make_checkpoint(adj, degree, boundary)[0], 1 / (1 - ready[0][-1]))
                             for boundary, ready in zip(scopes, modal_blocks, strict=True))
    clock = {"setup": process_time_ns() - began, "certificate": 0, "fallback": 0, "execution": 0}
    prefix, answers, releases = [], [], []
    for count, (i, z, tolerance) in enumerate(requests, 1):
        if certificates:
            began = process_time_ns()
            yes = certificates[i].accepts(z, tolerance)
            clock["certificate"] += process_time_ns() - began
        else:
            yes = False
        began = process_time_ns()
        if yes:
            answer = certificates[i].execute(z)
        elif modal_blocks:
            answer = solve_modal(blocks[i], modal_blocks[i], z)
        else:
            answer = solve_direct(blocks[i], z)
        clock["fallback" if certificates and not yes else "execution"] += process_time_ns() - began
        answers.append(answer)
        releases.append(yes)
        if count in PREFIXES:
            prefix.append(dict(clock, requests=count, total=sum(clock.values())))
    return prefix, answers, releases


def independent(adj, scopes, requests, arms):
    dense = adj.toarray()
    table = {arm: {"released": sum(t[1]), "max_error": 0.0, "violations": 0} for arm, t in arms.items()}
    started = process_time_ns()
    per_arm = dict.fromkeys(arms, 0)
    example = None
    for j, (i, z, tolerance) in enumerate(requests):
        # Separate original vertex-space solve in row-stochastic coordinates.
        exact = native_discounted(dense, scopes[i], z)
        for arm, (answers, releases) in arms.items():
            began = process_time_ns()
            error = float(np.linalg.norm(answers[j] - exact, ord=2))
            ceiling = tolerance if releases[j] else 2e-9
            per_arm[arm] += process_time_ns() - began
            table[arm]["max_error"] = max(table[arm]["max_error"], error)
            table[arm]["violations"] += int(error > ceiling)
            if arm == "staged" and releases[j] and example is None and error > 1e-7:
                example = {"request": j, "scope": scopes[i], "discount": z, "tolerance": tolerance, "error": error}
    for arm, record in table.items():
        if record["violations"]:
            raise RuntimeError(f"Numerical certificate or exact fallback failed for {arm}")
    return table, process_time_ns() - started, per_arm, example


def work_status(timings):
    main = []
    for j, n in enumerate(PREFIXES):
        costs = {arm: med[j]["total"] for arm, med in timings.items()}
        main.append({"requests": n, "fastest_alternative": min((a for a in ARMS if a != "staged"), key=costs.get),
                     "staged_vs_fastest_ns": costs["staged"] - min(v for a, v in costs.items() if a != "staged")})
    sustained = next((row["requests"] for j, row in enumerate(main)
                      if all(q["staged_vs_fastest_ns"] <= 0 for q in main[j:])), None)
    return main, sustained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    p = args.output
    p.mkdir()
    wall = perf_counter_ns()
    result = {}
    with (p / "workload.jsonl").open("x") as commitment:
        for side in SIZES:
            adj = mesh(side)
            perimeter, scopes, requests = workload(side)
            commitment.write(json.dumps({"side": side, "perimeter": perimeter, "scopes": scopes,
                                         "requests": requests}, separators=(",", ":")) + "\n")
            commitment.flush()
            attempts = {arm: [] for arm in ARMS}
            answers = {}
            for trial in range(REPEATS):
                order = ARMS[trial % len(ARMS):] + ARMS[:trial % len(ARMS)]
                for arm in order:
                    elapsed, responses, flags = serve(arm, adj, perimeter, scopes, requests)
                    attempts[arm].append(elapsed)
                    if trial == 0:
                        answers[arm] = (responses, flags)
                    elif flags != answers[arm][1]:
                        raise RuntimeError("Repeated execution changed a release decision")
            verdicts, audit, audit_per_arm, example = independent(adj, scopes, requests, answers)
            timings = {arm: [{k: int(median(t[j][k] for t in trials)) for k in trials[0][j]}
                             for j in range(len(PREFIXES))] for arm, trials in attempts.items()}
            differences, break_even = work_status(timings)
            result[str(side)] = {"median_cpu_ns": timings, "raw_trials": attempts, "proof": verdicts,
                                 "shared_independent_audit_cpu_ns": audit,
                                 "independent_comparison_cpu_ns_by_arm": audit_per_arm,
                                 "prefix_comparison": differences, "sustained_break_even_requests": break_even,
                                 "example": example}
    with (p / "result.json").open("x") as output:
        json.dump({"graphs": result, "wall_ns": perf_counter_ns()-wall,
                   "platform": platform.platform(), "versions": {n: version(n) for n in ("numpy", "scipy", "networkx")}},
                  output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()

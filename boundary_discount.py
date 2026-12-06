"""Predict the error of a staged terminal approximation before solving the full walk."""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random
from time import process_time_ns

import numpy as np
from scipy.linalg import solve, eigvalsh

from boundary_clock import Jet, graph_jet, idx, public_graphs, reduce
ROOT = Path(__file__).resolve().parent


DISCOUNTS = (0.998, 0.99, 0.965, 0.90, 0.75)
TOLERANCES = (1e-4, 1e-3, 1e-2)


def original_maximum(adj, boundary):
    interior = tuple(i for i in range(len(adj)) if i not in boundary)
    if not interior:
        return 0.0
    model = graph_jet(adj)
    values = solve(model.response[idx(interior, interior)], model.degree[list(interior)], assume_a="pos")
    return float(max(values))


def checkpoint_maximum(checkpoint, boundary):
    interior = tuple(i for i in range(len(checkpoint.degree)) if i not in boundary)
    if not interior:
        return 0.0
    right = checkpoint.mass.sum(axis=1)[list(interior)]
    values = solve(checkpoint.response[idx(interior, interior)], right, assume_a="pos")
    return float(max(values))


def whole_spectral_maximum(adj, boundary):
    interior = tuple(i for i in range(len(adj)) if i not in boundary)
    model = graph_jet(adj)
    smallest = eigvalsh(model.response[idx(interior, interior)], np.diag(model.degree[list(interior)]),
                       subset_by_index=(0, 0))[0]
    return float(1 / smallest)


def approximate(jet, z):
    ratio = (1 - z) / z
    normalizer = np.sqrt(jet.degree)
    scaled = (jet.response + ratio * jet.mass + ratio * ratio * jet.curvature) / np.outer(normalizer, normalizer)
    return np.eye(len(normalizer)) - z * scaled


def guarantee(jet, z, lifetime):
    scale = np.sqrt(jet.degree)
    curvature = eigvalsh(-jet.curvature / np.outer(scale, scale))[-1]
    ratio = (1 - z) / z
    upper = z * ratio**2 * max(0.0, curvature) * (ratio * lifetime / (1 + ratio * lifetime))
    return float(upper + 1e-12)


def native_discounted(adj, boundary, z):
    inner = tuple(i for i in range(len(adj)) if i not in boundary)
    d = adj.sum(axis=1)
    native = adj / d[:, None]
    trans = native[idx(inner, inner)]
    exit = native[idx(inner, boundary)]
    arrive = solve(np.eye(len(inner)) - z * trans, z * exit)
    result = z * (native[idx(boundary, boundary)] + native[idx(boundary, inner)] @ arrive)
    scale = np.sqrt(d[list(boundary)])
    return result * scale[:, None] / scale[None, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    out.mkdir()
    evidence = ROOT / "results/boundary-clock-v1"
    by_id = {d["graph"]: d for d in map(json.loads, (evidence / "interfaces.jsonl").read_text().splitlines())}
    prior = {d["graph"]: {tuple(x) for x in d["nested"]} for d in map(
        json.loads, (evidence / "commitment.jsonl").read_text().splitlines())}
    results = {}
    with (out / "commitment.jsonl").open("x") as stream:
        for graph, adj in public_graphs():
            stored = by_id[graph]
            reduced = Jet(*(np.array(stored[k]) for k in ("response", "mass", "curvature", "degree")))
            terminals = stored["retained"]
            started = process_time_ns()
            lifetime0 = original_maximum(adj, terminals)
            extra_preparation_ns = process_time_ns() - started
            rng = Random(729410311 + len(adj))
            scopes = []
            while len(scopes) < 6:
                r = tuple(sorted(rng.sample(range(len(terminals)), rng.choice([3, 4]))))
                if r not in prior[graph] and r not in scopes:
                    scopes.append(r)
            reports = []
            for r in scopes:
                boundary = tuple(terminals[i] for i in r)
                nested = reduce(reduced, r)
                bound = lifetime0 + checkpoint_maximum(reduced, r)
                spectral = whole_spectral_maximum(adj, boundary)
                if bound + 1e-8 < spectral:
                    raise ValueError("Staged bound understates maximum interior lifetime eigenvalue")
                forecasts = [(z, guarantee(nested, z, bound), guarantee(nested, z, spectral)) for z in DISCOUNTS]
                plans = [{"discount": z, "tolerance": limit, "composed_bound": upper, "original_bound": oracle,
                          "release": {"composed": upper <= limit, "original-spectral": oracle <= limit,
                                      "fixed-near-one": z >= 0.965}}
                         for (z, upper, oracle), limit in product(forecasts, TOLERANCES)]
                stream.write(json.dumps({"graph": graph, "scope": boundary, "plans": plans}) + "\n")
                stream.flush()
                errors = {}
                for z in DISCOUNTS:
                    delta = approximate(nested, z) - native_discounted(adj, boundary, z)
                    errors[z] = float(np.linalg.norm(delta, ord=2))
                for plan in plans:
                    err = errors[plan["discount"]]
                    if err > plan["composed_bound"] + 1e-10 or err > plan["original_bound"] + 1e-10:
                        raise ValueError("Observed norm violated a committed theoretical error bound")
                    reports.append(dict(plan, error=err, valid=err <= plan["tolerance"]))
            results[graph] = {"initial_lifetime_bound": lifetime0, "setup_ns": extra_preparation_ns, "plans": reports}
    with (out / "result.json").open("x") as stream:
        json.dump(results, stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()

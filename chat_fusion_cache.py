"""Use staged certificate decisions to charge only avoidable exact work to cache admission."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import median
from time import process_time_ns

import numpy as np

from boundary_clock import reduce
from boundary_cost import make_checkpoint, mesh, modal, normalize, slices, solve_direct, solve_modal
from boundary_discount import checkpoint_maximum, native_discounted


ROOT = Path(__file__).resolve().parent
ARMS = ("sparse", "modal", "spectral", "staged", "exact-rent", "certificate-rent")
SIZES = (12, 18, 24)
TRIALS = len(ARMS)
WINDOWS = ("mixed", "exact-heavy")


def frozen_work(side, scenario):
    rng = Random(51037389 + side * 12389 + 7511 * WINDOWS.index(scenario))
    perimeter = tuple(i for i in range(side**2)
                      if i // side in (0, side-1) or i % side in (0, side-1))
    scopes = tuple(tuple(sorted(rng.sample(perimeter, 5))) for _ in range(4))
    positions = [i for i, count in enumerate((224, 224, 36, 28)) for _ in range(count)]
    rng.shuffle(positions)
    requests = []
    for i in positions:
        mild = scenario == "mixed" and i in (0, 2)
        distance = 10 ** rng.uniform(-6.8, -4.9) if mild else 10 ** rng.uniform(-2.0, -1.35)
        requests.append((i, 1-distance, 1e-4))
    if len(set(scopes)) != len(scopes) or len(set(requests)) != len(requests):
        raise ValueError("A repeated numerical answer could admit memoization")
    return perimeter, scopes, requests


def archived_price(side):
    source = ROOT / "results/boundary-cost-v1/result.json"
    timings = json.loads(source.read_text())["graphs"][str(side)]["median_cpu_ns"]
    sparse, modal_run = (timings[k][-1] for k in ("direct-sparse", "direct-modal"))
    purchase = (modal_run["setup"] - sparse["setup"]) / 4
    avoidable = (sparse["execution"] - modal_run["execution"]) / 512
    if purchase <= 0 or avoidable <= 0:
        raise ValueError("Archive does not support a positive break-even estimate")
    # Charge the marginal solve that would have been required on the promotion request.
    return int(np.ceil(purchase / avoidable))


def deliver(arm, graph, perimeter, scopes, requests, threshold):
    began = process_time_ns()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    blocks = tuple(slices(graph, degree, scope) for scope in scopes)
    certificates = ()
    bought = {i: modal(block) for i, block in enumerate(blocks)} if arm in ("modal", "spectral") else {}
    rents = [0] * len(scopes)
    if arm in ("staged", "certificate-rent"):
        checkpoint, duration = make_checkpoint(graph, degree, perimeter)
        local = tuple(tuple(perimeter.index(i) for i in scope) for scope in scopes)
        certificates = tuple(normalize(reduce(checkpoint, b), duration + checkpoint_maximum(checkpoint, b))
                             for b in local)
    if arm == "spectral":
        certificates = tuple(normalize(make_checkpoint(graph, degree, scope)[0], 1 / (1 - bought[i][0][-1]))
                             for i, scope in enumerate(scopes))
    cost = {"setup": process_time_ns() - began, "checks": 0, "purchase": 0, "sparse": 0, "delivery": 0}
    outputs, release, purchases = [], [], []
    for j, (i, z, tolerance) in enumerate(requests):
        start = process_time_ns()
        check = bool(certificates) and (arm == "spectral" or i not in bought)
        yes = check and certificates[i].accepts(z, tolerance)
        if check:
            cost["checks"] += process_time_ns() - start
        if yes:
            begin = process_time_ns()
            answer = certificates[i].execute(z)
            cost["delivery"] += process_time_ns() - begin
        else:
            if i not in bought and arm in ("exact-rent", "certificate-rent"):
                rents[i] += 1
                if rents[i] >= threshold:
                    start = process_time_ns()
                    bought[i] = modal(blocks[i])
                    cost["purchase"] += process_time_ns() - start
                    purchases.append([j + 1, i, rents[i]])
            start = process_time_ns()
            if i in bought:
                answer = solve_modal(blocks[i], bought[i], z)
                cost["delivery"] += process_time_ns() - start
            else:
                answer = solve_direct(blocks[i], z)
                cost["sparse"] += process_time_ns() - start
        outputs.append(answer)
        release.append(yes)
    cost["total"] = process_time_ns() - began
    return cost, outputs, release, purchases


def examine(graph, scopes, requests, primary):
    start = process_time_ns()
    tallies = {arm: {"certified": sum(primary[arm][1]), "bought": primary[arm][2], "violations": 0} for arm in ARMS}
    for j, (i, z, tolerance) in enumerate(requests):
        exact = native_discounted(graph, scopes[i], z)
        for arm, (answers, flags, _) in primary.items():
            error = float(np.linalg.norm(answers[j]-exact, ord=2))
            if error > (tolerance if flags[j] else 2e-9):
                tallies[arm]["violations"] += 1
    if any(item["violations"] for item in tallies.values()):
        raise RuntimeError("A cache policy exceeded the common return contract")
    return tallies, process_time_ns() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir()
    result = {}
    with (out / "workload.jsonl").open("x") as commit:
        for side in SIZES:
            graph = mesh(side)
            threshold = archived_price(side)
            result[str(side)] = {}
            for scenario in WINDOWS:
                p, scopes, req = frozen_work(side, scenario)
                commit.write(json.dumps([side, scenario, threshold, p, scopes, req]) + "\n")
                commit.flush()
                trials = {a: [] for a in ARMS}
                first = {}
                for run in range(TRIALS):
                    order = ARMS[run:] + ARMS[:run]
                    for arm in order:
                        elapsed, answers, flags, promotions = deliver(arm, graph, p, scopes, req, threshold)
                        trials[arm].append(elapsed)
                        if run == 0:
                            first[arm] = (answers, flags, promotions)
                        elif (flags, promotions) != first[arm][1:]:
                            raise RuntimeError("Repeated run changed a cache decision")
                tally, proof_ns = examine(graph.toarray(), scopes, req, first)
                costs = {a: int(median(t["total"] for t in samples)) for a, samples in trials.items()}
                result[str(side)][scenario] = {"threshold": threshold, "trials_ns": trials, "median_cpu_ns": costs,
                                                "verdict": tally, "shared_offline_verifier_ns": proof_ns}
    with (out / "result.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

"""Transfer fallback-based cache admission to exact SQLite range counts."""

import argparse
from bisect import bisect_left
from contextlib import closing
import json
from math import ceil, log2
from pathlib import Path
from random import Random
import sqlite3
from statistics import median
from time import process_time_ns


ARMS = ("scan", "covering-index", "eager-sorted", "certificates", "exact-rent", "certificate-rent")
COUNTS = (16000, 64000)
SCENARIOS = ("mixed", "no-certificate")


def setup(n, scenario):
    rng = Random(63044933 + n * 17)
    values = [[rng.randrange(0, 1000000) for _ in range(n)] for _ in range(4)]
    serial = Random(76180481 + n + 10 * SCENARIOS.index(scenario))
    bursts = [i for i, count in enumerate((126, 126, 40, 28)) for _ in range(count)]
    serial.shuffle(bursts)
    requests = [(i, serial.randrange(1100000, 2000000) if scenario == "mixed" and i in (0, 2)
                 else serial.randrange(100000, 900000)) for i in bursts]
    return values, requests


def serve(db, arm, requests, n):
    started = process_time_ns()
    summaries = {}
    if arm in ("certificates", "certificate-rent"):
        summaries = {bucket: (lo, hi, count) for bucket, lo, hi, count in db.execute(
            "SELECT bucket, MIN(value), MAX(value), COUNT(*) FROM samples GROUP BY bucket")}
    bought = {}

    def acquire(bucket):
        return [r[0] for r in db.execute("SELECT value FROM samples WHERE bucket=? ORDER BY value", (bucket,))]

    if arm == "covering-index":
        db.execute("CREATE INDEX by_value ON samples(bucket, value)")
    if arm == "eager-sorted":
        bought = {bucket: acquire(bucket) for bucket in range(4)}
    charges = {"setup": process_time_ns() - started, "materialize": 0, "exact_sql": 0}
    fee = ceil(log2(n))
    accrued = dict.fromkeys(range(4), 0)
    releases, purchases, values = 0, [], []
    for j, (bucket, cutoff) in enumerate(requests):
        if bucket in bought:
            answer = bisect_left(bought[bucket], cutoff)
        elif bucket in summaries and (cutoff <= summaries[bucket][0] or cutoff > summaries[bucket][1]):
            lo, hi, count = summaries[bucket]
            answer = 0 if cutoff <= lo else count
            releases += 1
        else:
            if arm in ("exact-rent", "certificate-rent"):
                accrued[bucket] += 1
                if accrued[bucket] == fee:
                    began = process_time_ns()
                    bought[bucket] = acquire(bucket)
                    charges["materialize"] += process_time_ns() - began
                    purchases.append((j + 1, bucket, fee))
            if bucket in bought:
                answer = bisect_left(bought[bucket], cutoff)
            else:
                began = process_time_ns()
                answer = db.execute("SELECT COUNT(*) FROM samples WHERE bucket=? AND value<?",
                                    (bucket, cutoff)).fetchone()[0]
                charges["exact_sql"] += process_time_ns() - began
        values.append(answer)
    charges["total"] = process_time_ns() - started
    return charges, values, releases, purchases


def trial(n, scenario, commitment):
    values, requests = setup(n, scenario)
    commitment.write(json.dumps([n, scenario, requests]) + "\n")
    buckets = list(map(sorted, values))
    oracle = [bisect_left(buckets[bucket], cutoff) for bucket, cutoff in requests]
    elapsed, decisions = {arm: [] for arm in ARMS}, {}
    with closing(sqlite3.connect(":memory:")) as source:
        source.execute("""CREATE TABLE samples (bucket INT, item INT, value INT,
                                              PRIMARY KEY(bucket,item)) WITHOUT ROWID""")
        source.executemany("INSERT INTO samples VALUES (?, ?, ?)",
                           ((b, j, x) for b, rows in enumerate(values) for j, x in enumerate(rows)))
        source.commit()
        for run in range(len(ARMS)):
            for arm in ARMS[run:] + ARMS[:run]:
                with closing(sqlite3.connect(":memory:")) as conn:
                    source.backup(conn)
                    cost, answers, released, purchases = serve(conn, arm, requests, n)
                if answers != oracle:
                    raise RuntimeError(f"Native SQL or certified answer disagrees: {arm}")
                result = {"certified": released, "promotions": purchases}
                if decisions.setdefault(arm, result) != result:
                    raise RuntimeError("Repeat changed policy path")
                elapsed[arm].append(cost)
    return {"raw_ns": elapsed, "median_ns": {arm: int(median(x["total"] for x in values))
                                            for arm, values in elapsed.items()},
            "decisions": decisions, "requests_per_arm": len(requests)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir()
    with (out / "workload.jsonl").open("x") as stream:
        scores = {str(n): {scenario: trial(n, scenario, stream) for scenario in SCENARIOS} for n in COUNTS}
    with (out / "result.json").open("x") as stream:
        json.dump(scores, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

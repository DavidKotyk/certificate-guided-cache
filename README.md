# Build the cache only after the shortcut fails often enough

Two boundaries each received 224 requests. The certificate answered every request at one boundary cheaply enough. The other repeatedly needed an exact solve. This experiment lets expensive fallbacks, rather than total traffic, decide when to pay for a cache.

On a synthetic 24 × 24 mixed mesh, the policy took **173.02 ms** median process CPU, versus **250.90 ms** for eager modal preparation. The measured reduction was **31.0%**, with **37.2%** on replay. The 18 × 18 mixed mesh won more narrowly. Eager preparation won on the smallest mixed mesh.

| Workload | Best non-composite baseline | Certificate-guided cache |
| --- | ---: | ---: |
| 18 × 18 mixed mesh | 69.68 ms | 66.56 ms |
| 24 × 24 mixed mesh | 250.90 ms | 173.02 ms |
| 24 × 24 exact-heavy mesh | 238.21 ms | 273.09 ms |
| SQLite mixed, 64,000 rows per bucket | 105.31 ms | 146.41 ms |

The exact-heavy graph cases favor eager preparation. In the SQLite follow-up, a min/max proof told the system when it could answer a range count without scanning the bucket. The policy avoided building two sorted buckets, but early scans made it slower overall than eagerly sorting every bucket. The admission decision transferred between the graph and SQLite mechanisms. The end-to-end speed gain was specific to the two larger mixed meshes.

The primary costs include online admission, setup, exact fallback, and returning the result. A separate original-system solver verified every graph answer. SQLite used an independent Python counts oracle. The workloads and cost estimates are synthetic. Timings can vary with the host and workload.

## Replay

With Python 3.11:

```sh
python -m pip install -r requirements.txt
run_dir="$(mktemp -d)"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  python chat_fusion_cache.py "$run_dir/graph"
python chat_fusion_sql.py "$run_dir/sql"
```

[Graph measurements](results/chat-fusion-cache-v2/result.json) · [Graph replay](results/chat-fusion-cache-v2-replay/result.json) · [SQLite measurements](results/chat-fusion-sql-v1/result.json)

Compare admission decisions, certified counts, correctness and cost against the receipts. There are no private inputs or model calls. Representative-human understanding not tested.

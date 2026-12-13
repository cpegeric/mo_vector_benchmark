#!/usr/bin/env python3
"""rerank_bench.py — HNSW build/search sweep with an SQL re-rank.

For each index config (M, ef_construction, ef_search, quantization) it builds the
index (timed), then runs the queries two ways:
  plain     : SELECT id ... ORDER BY l2_distance(v, q) LIMIT k
  rerank L  : SELECT id FROM (SELECT id, v ... ORDER BY l2_distance(v, q) LIMIT L) c
              ORDER BY l2_distance(c.v, q) LIMIT k
The inner query is served by the index (L candidates); the outer one re-ranks them by
the exact distance on the base column.

  python rerank_bench.py --database wiki1m_bf16 --configs 100:400:200 32:200:128 16:128:64 \\
      --quantization int8 --rerank 40 80
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, json, os, struct, threading, time

import numpy as np
import pymysql


def read_fbin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        return np.frombuffer(f.read(n * d * 4), dtype=np.float32).reshape(n, d)


def read_ibin(path):
    with open(path, "rb") as f:
        n, k = struct.unpack("<II", f.read(8))
        return np.frombuffer(f.read(n * k * 4), dtype=np.int32).reshape(n, k)


def connect(a):
    c = pymysql.connect(host=a.host, port=a.port, user=a.user, password=a.password,
                        database=a.database, read_timeout=7200, autocommit=True)
    with c.cursor() as cur:
        cur.execute("SET experimental_hnsw_index = 1")
    return c


def build(a, m, efc, efs):
    c = connect(a)
    with c.cursor() as cur:
        cur.execute(f"DROP INDEX IF EXISTS idx_l2 ON `{a.table}`")
        sql = (f'CREATE INDEX idx_l2 USING hnsw ON `{a.table}`(`{a.column}`) m={m} '
               f'ef_construction={efc} ef_search={efs} op_type "vector_l2_ops"')
        if a.quantization:
            sql += f' quantization "{a.quantization}"'
        t0 = time.perf_counter()
        cur.execute(sql)
        dt = time.perf_counter() - t0
    c.close()
    return dt


def run_queries(a, sql, args_of, lits, gt_ids):
    tls = threading.local()

    def work(i):
        conn = getattr(tls, "conn", None)
        if conn is None:
            conn = tls.conn = connect(a)
        with conn.cursor() as cur:
            t0 = time.perf_counter()
            cur.execute(sql, args_of(lits[i]))
            got = {r[0] for r in cur.fetchall()}
            dt = (time.perf_counter() - t0) * 1000.0
        return dt, len(got & gt_ids[i]) / a.k

    lats, recs = [], []
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        for dt, r in ex.map(work, range(len(lits))):
            lats.append(dt)
            recs.append(r)
    wall = time.perf_counter() - t0
    lats.sort()
    return {"recall": round(float(np.mean(recs)), 4), "qps": round(len(lits) / wall, 1),
            "p50": round(lats[len(lats) // 2], 2)}


def measure(a, sql, args_of, lits, gt_ids):
    passes = [run_queries(a, sql, args_of, lits, gt_ids) for _ in range(a.passes)]
    warm = sorted(passes[1:] or passes, key=lambda p: p["qps"])
    mid = warm[len(warm) // 2]
    return {"recall": mid["recall"], "qps_warm": mid["qps"], "p50_warm": mid["p50"],
            "qps_cold": passes[0]["qps"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--database", required=True)
    ap.add_argument("--table", default="hfb")
    ap.add_argument("--column", default="embedding")
    ap.add_argument("--configs", nargs="+", required=True, help="M:ef_construction:ef_search")
    ap.add_argument("--quantization", default="")
    ap.add_argument("--rerank", type=int, nargs="*", default=[], help="inner LIMITs to re-rank")
    ap.add_argument("--query-fbin", default=os.path.join(os.environ.get("WIKI_DATA_ROOT", "."), "wiki_all_1M/queries.fbin"))
    ap.add_argument("--groundtruth-ibin", default=os.path.join(os.environ.get("WIKI_DATA_ROOT", "."), "wiki_all_1M/groundtruth.1M.neighbors.ibin"))
    ap.add_argument("-n", "--num-queries", type=int, default=200)
    ap.add_argument("-k", "--k", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--id-offset", type=int, default=1)
    ap.add_argument("--output", default="bench_rerank.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6001)
    ap.add_argument("--user", default="dump")
    ap.add_argument("--password", default="111")
    a = ap.parse_args()

    q = read_fbin(a.query_fbin)[: a.num_queries]
    gt = read_ibin(a.groundtruth_ibin)[: a.num_queries]
    gt_ids = [set((gt[i][: a.k] + a.id_offset).tolist()) for i in range(len(q))]
    lits = ["[" + ",".join(f"{x:.6g}" for x in q[i]) + "]" for i in range(len(q))]
    t, col = f"`{a.database}`.`{a.table}`", f"`{a.column}`"
    plain = f"SELECT `id` FROM {t} ORDER BY l2_distance({col}, %s) LIMIT %s"
    rerank = (f"SELECT `id` FROM (SELECT `id`, {col} FROM {t} ORDER BY l2_distance({col}, %s) LIMIT %s) c "
              f"ORDER BY l2_distance(c.{col}, %s) LIMIT %s")

    rows = []
    for cfg in a.configs:
        m, efc, efs = (int(x) for x in cfg.split(":"))
        build_s = build(a, m, efc, efs)
        print(f"== M={m} ef_construction={efc} ef_search={efs} quantization={a.quantization or 'none'} "
              f"build={build_s:.1f}s", flush=True)
        r = measure(a, plain, lambda lit: (lit, a.k), lits, gt_ids)
        rows.append({"m": m, "efc": efc, "efs": efs, "quant": a.quantization, "build_s": round(build_s, 1),
                     "mode": "plain", **r})
        print(f"   plain      {r}", flush=True)
        for inner in a.rerank:
            r = measure(a, rerank, lambda lit, n=inner: (lit, n, lit, a.k), lits, gt_ids)
            rows.append({"m": m, "efc": efc, "efs": efs, "quant": a.quantization, "build_s": round(build_s, 1),
                         "mode": f"rerank{inner}", **r})
            print(f"   rerank{inner:<4} {r}", flush=True)
        json.dump(rows, open(a.output, "w"), indent=2)


if __name__ == "__main__":
    main()

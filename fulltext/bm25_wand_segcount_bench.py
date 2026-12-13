#!/usr/bin/env python3
"""
bm25 search latency: 1675 tiny tag=1 WAND segments  vs  1 consolidated tag=0 base.

Same 50k corpus, same query workload; the ONLY variable is how the index is laid out:

  State A "many-tiny": index created WITHOUT auto_update, corpus streamed in via CDC ->
                       ~1675 small WAND segments in the tag=1 tail, tag=0 base empty.
                       Every query must assemble+reconcile the whole tail.
  State B "one-base":  ALTER ... REINDEX BM25 MERGE FORCE_SYNC folds the tail into a single
                       tag=0 base sub (cap=1M > 50k, so one segment). Minimal tail.

Reports p50/p95/p99/mean/QPS for each and the speedup, plus the tag=1 chunk count and
tag=0 base_nrow so the layout is explicit.

DDL gated behind experimental_bm25_index; server env MO_IDXCRON_* irrelevant here (no
auto_update -> idxcron never touches this index; the MERGE is triggered manually).
"""
import argparse
import json
import statistics
import time

import pymysql

BATCH = 2000
DB = "bench_wand"
IDX = "wandbench"


def connect(db=None):
    return pymysql.connect(host=CFG["host"], port=CFG["port"], user=CFG["user"],
                           password=CFG["password"], database=db, autocommit=True,
                           local_infile=True, init_command="SET experimental_bm25_index=1")


def q1(cur, s):
    cur.execute(s); r = cur.fetchone(); return r[0] if r else None


def hidden(cur):
    cur.execute(f"select algo_table_type,index_table_name from mo_catalog.mo_indexes "
                f"where name='{IDX}' and algo='bm25'")
    m = {t: n for t, n in cur.fetchall()}
    return m["bm25_index"], m["bm25_meta"]


def layout(cur, storage, meta):
    tail = q1(cur, f"select count(*) from `{DB}`.`{storage}` where tag=1")
    base = q1(cur, f"select coalesce(sum(nrow),0) from `{DB}`.`{meta}`")
    return tail, base


def setup(csv, rows, cap):
    c = connect()
    with c.cursor() as cur:
        cur.execute(f"drop database if exists `{DB}`")
        cur.execute(f"create database `{DB}`")
        cur.execute(f"use `{DB}`")
        cur.execute("create table s (id bigint primary key, body text)")
        cur.execute(f"load data local infile '{csv}' into table s "
                    f"fields terminated by ',' enclosed by '\"' lines terminated by '\\n' (id, body)")
        cur.execute("create table t (id bigint primary key, body text)")
        # NO auto_update -> idxcron never folds this; tail stays as many-tiny until we MERGE
        cur.execute(f"create index {IDX} using bm25 on t(body) "
                    f"with parser gojieba max_index_capacity={cap}")
        storage, meta = hidden(cur)
        lo = 0
        while lo < rows:
            cur.execute(f"insert into t select * from s where id > {lo} and id <= {lo+BATCH}")
            lo += BATCH
    c.close()
    return storage, meta


def wait_settle(storage, meta, timeout=180):
    c = connect(DB)
    last, stable = -1, 0
    dl = time.time() + timeout
    with c.cursor() as cur:
        while time.time() < dl:
            tail, base = layout(cur, storage, meta)
            print(f"  settling: tag1_chunks={tail} base_nrow={base}", flush=True)
            stable = stable + 1 if tail == last and tail > 0 else 0
            if stable >= 3:
                break
            last = tail
            time.sleep(5)
    c.close()


def bench(label, queries, storage, meta, k, passes, warmup):
    c = connect(DB)
    lat = []
    with c.cursor() as cur:
        tail, base = layout(cur, storage, meta)
        sqls = [f"select id from t where bm25(body) against('{q}') limit {k}" for q in queries]
        for s in sqls[:warmup]:
            cur.execute(s); cur.fetchall()
        for _ in range(passes):
            for s in sqls:
                t0 = time.perf_counter()
                cur.execute(s); cur.fetchall()
                lat.append((time.perf_counter() - t0) * 1000)
    c.close()
    lat.sort()
    n = len(lat)
    def pct(p): return lat[min(n - 1, int(p * n))]
    total_s = sum(lat) / 1000
    st = dict(label=label, tail=tail, base=base, n=n,
              mean=statistics.mean(lat), p50=pct(.5), p95=pct(.95), p99=pct(.99),
              qps=n / total_s if total_s else 0)
    print(f"\n[{label}] tag1_chunks={tail} base_nrow={base}  n={n}  "
          f"mean={st['mean']:.2f}ms p50={st['p50']:.2f} p95={st['p95']:.2f} "
          f"p99={st['p99']:.2f}  qps={st['qps']:.1f}", flush=True)
    return st


def main():
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="data/ft50k")
    ap.add_argument("--rows", type=int, default=50000)
    ap.add_argument("--cap", type=int, default=1000000)
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()
    CFG = json.load(open(args.config))
    queries = [q["terms"] for q in json.load(open(args.data + ".queries.json"))]

    print(f"setup: streaming {args.rows} rows via CDC into an empty (no-auto_update) bm25 index ...", flush=True)
    storage, meta = setup(args.data + ".csv", args.rows, args.cap)
    wait_settle(storage, meta)

    print(f"\nbenchmarking {len(queries)} queries x{args.passes} passes, k={args.k}, single-conn ...")
    a = bench("A: many-tiny (tag=1 tail)", queries, storage, meta, args.k, args.passes, args.warmup)

    print("\n--- forcing consolidation: ALTER ... REINDEX BM25 MERGE FORCE_SYNC ---", flush=True)
    c = connect(DB)
    t0 = time.time()
    with c.cursor() as cur:
        cur.execute(f"alter table t alter reindex {IDX} bm25 merge")
    print(f"MERGE took {time.time()-t0:.1f}s", flush=True)
    c.close()

    b = bench("B: one consolidated base (tag=0)", queries, storage, meta, args.k, args.passes, args.warmup)

    print("\n==================== SEARCH LATENCY: many-tiny vs one-base ====================")
    print(f"{'metric':<10}{'A many-tiny':>16}{'B one-base':>16}{'A/B':>10}")
    for m in ("mean", "p50", "p95", "p99"):
        print(f"{m:<10}{a[m]:>14.2f}ms{b[m]:>14.2f}ms{a[m]/b[m] if b[m] else 0:>9.1f}x")
    print(f"{'qps':<10}{a['qps']:>15.1f}{b['qps']:>16.1f}{b['qps']/a['qps'] if a['qps'] else 0:>9.1f}x")
    print(f"\nlayout A: tag1_chunks={a['tail']} base_nrow={a['base']}   "
          f"layout B: tag1_chunks={b['tail']} base_nrow={b['base']}")
    print("===============================================================================")


if __name__ == "__main__":
    main()

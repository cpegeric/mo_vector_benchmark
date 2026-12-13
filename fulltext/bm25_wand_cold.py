#!/usr/bin/env python3
"""
COLD-load search cost: assembling 1673 tiny tag=1 WAND segments vs 1 tag=0 base.

Warm queries hit VectorIndexCache (identical latency either way). The segment count
only bites on the COLD load — the first search after the index version changes (which
is exactly what happens on every CDC-driven cache invalidation). This measures the
first-query latency (cold assemble) vs the following warm queries, for each layout.
"""
import argparse
import json
import time
import pymysql

BATCH = 2000
DB = "cold_wand"
IDX = "coldbench"


def connect(db=None):
    return pymysql.connect(host=CFG["host"], port=CFG["port"], user=CFG["user"],
                           password=CFG["password"], database=db, autocommit=True,
                           local_infile=True, init_command="SET experimental_bm25_index=1")


def q1(cur, s):
    cur.execute(s); r = cur.fetchone(); return r[0] if r else None


def hidden(cur):
    cur.execute(f"select algo_table_type,index_table_name from mo_catalog.mo_indexes where name='{IDX}' and algo='bm25'")
    m = {t: n for t, n in cur.fetchall()}
    return m["bm25_index"], m["bm25_meta"]


def layout(cur, storage, meta):
    return (q1(cur, f"select count(*) from `{DB}`.`{storage}` where tag=1"),
            q1(cur, f"select coalesce(sum(nrow),0) from `{DB}`.`{meta}`"))


def timed_queries(qs, k, n):
    """Fresh connection so no session-level warmth; time first n queries individually."""
    c = connect(DB)
    lat = []
    with c.cursor() as cur:
        for s in qs[:n]:
            sql = f"select id from t where bm25(body) against('{s}') limit {k}"
            t0 = time.perf_counter()
            cur.execute(sql); cur.fetchall()
            lat.append((time.perf_counter() - t0) * 1000)
    c.close()
    return lat


def report(label, storage, meta, qs, k):
    c = connect(DB)
    with c.cursor() as cur:
        tail, base = layout(cur, storage, meta)
    c.close()
    lat = timed_queries(qs, k, 25)
    cold = lat[0]
    warm = sorted(lat[1:])
    wmed = warm[len(warm) // 2]
    print(f"[{label}] tag1_chunks={tail} base_nrow={base}  "
          f"COLD(1st query)={cold:.2f}ms  warm_median={wmed:.2f}ms  "
          f"next5={[round(x,2) for x in lat[1:6]]}", flush=True)
    return dict(label=label, tail=tail, base=base, cold=cold, warm=wmed)


def main():
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="data/ft50k")
    ap.add_argument("--rows", type=int, default=50000)
    ap.add_argument("--cap", type=int, default=1000000)
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()
    CFG = json.load(open(args.config))
    qs = [q["terms"] for q in json.load(open(args.data + ".queries.json"))]
    csv = args.data + ".csv"

    c = connect()
    with c.cursor() as cur:
        cur.execute(f"drop database if exists `{DB}`")
        cur.execute(f"create database `{DB}`")
        cur.execute(f"use `{DB}`")
        cur.execute("create table s (id bigint primary key, body text)")
        cur.execute(f"load data local infile '{csv}' into table s fields terminated by ',' enclosed by '\"' lines terminated by '\\n' (id, body)")
        cur.execute("create table t (id bigint primary key, body text)")
        cur.execute(f"create index {IDX} using bm25 on t(body) with parser gojieba max_index_capacity={args.cap}")
        storage, meta = hidden(cur)
        lo = 0
        while lo < args.rows:
            cur.execute(f"insert into t select * from s where id > {lo} and id <= {lo+BATCH}")
            lo += BATCH
    c.close()
    print("streamed via CDC; waiting for tail to settle ...", flush=True)
    last = stable = 0
    for _ in range(40):
        c = connect(DB)
        with c.cursor() as cur:
            tail, _ = layout(cur, storage, meta)
        c.close()
        stable = stable + 1 if tail == last and tail > 0 else 0
        if stable >= 3:
            break
        last = tail
        time.sleep(5)

    print(f"\ncold-load comparison (fresh conn per state; 1st query = cold assemble):\n", flush=True)
    a = report("A: 1673 tiny tag=1", storage, meta, qs, args.k)
    c = connect(DB)
    t0 = time.time()
    with c.cursor() as cur:
        cur.execute(f"alter table t alter reindex {IDX} bm25 merge")  # -> version change invalidates cache
    print(f"(MERGE {time.time()-t0:.1f}s)", flush=True)
    c.close()
    b = report("B: 1 consolidated base", storage, meta, qs, args.k)

    print(f"\n===== COLD-LOAD: many-tiny vs one-base =====")
    print(f"  A  tail={a['tail']:>5} base={a['base']:>6}  cold={a['cold']:7.2f}ms  warm={a['warm']:.2f}ms")
    print(f"  B  tail={b['tail']:>5} base={b['base']:>6}  cold={b['cold']:7.2f}ms  warm={b['warm']:.2f}ms")
    print(f"  cold penalty of many-tiny:  {a['cold']/b['cold'] if b['cold'] else 0:.1f}x")
    print("============================================")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Disk-frugal sequential fulltext benchmark: build ONE index at a time on a single
table (build -> bench -> drop -> build -> bench), so peak disk is one corpus +
one index instead of two of each. Assumes `{table}` is already loaded.

  python seqbench_ft.py --config cfg/fulltext_1M.json --data data/ft1m -k 10
"""
import argparse
import json
import os
import time

from run_fulltext_test import load_config, connect, q_old, q_new, run_query, bench_side

MO = "/Users/eric/github/matrixone"


def free_gb():
    s = os.statvfs(MO)
    return s.f_bavail * s.f_frsize / 1e9


def build(cfg, db, sql, label):
    conn = connect(cfg, db)
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(sql)
    dt = time.perf_counter() - t0
    conn.close()
    print(f"  {label}: {dt:.1f}s   (free {free_gb():.1f}GB)", flush=True)
    return dt


def bench_phase(cfg, db, tbl, qbuild, groups, allq, args):
    res = {}
    for g, qs in groups.items():
        res[g] = bench_side(cfg, db, tbl, qbuild, qs, args.k, args.concurrency, args.warmup)
    res[("ALL", "")] = bench_side(cfg, db, tbl, qbuild, allq, args.k, args.concurrency, args.warmup)
    return res


def oracle_ids(cfg, db, tbl, qbuild, sample, k):
    found, ids = 0, {}
    for i, e in enumerate(sample):
        _, r = run_query(cfg, db, qbuild(tbl, e["q"], k))
        ids[i] = r
        found += bool(set(e["ids"]) & set(r))
    return found, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="data/ft")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--keep", action="store_true", help="don't drop indexes at the end")
    ap.add_argument("--load", action="store_true", help="(re)create db + single table and LOAD DATA first")
    args = ap.parse_args()
    cfg = load_config(args.config)
    db, tbl = cfg["database"], cfg["table"]
    cap = cfg.get("index", {}).get("max_index_capacity", 1000000)

    if args.load:
        # gzip: MO reads & decompresses server-side (LOAD DATA INFILE {...}); needs an
        # absolute path. plain: client-streamed LOCAL INFILE.
        gz = os.path.exists(args.data + ".csv.gz")
        path = os.path.abspath(args.data + (".csv.gz" if gz else ".csv"))
        if gz:
            load_sql = (f"LOAD DATA INFILE {{'filepath'='{path}', 'compression'='gzip'}} "
                        f"INTO TABLE `{tbl}` FIELDS TERMINATED BY ',' ENCLOSED BY '\"' "
                        f"LINES TERMINATED BY '\\n' (id, body)")
        else:
            load_sql = (f"LOAD DATA LOCAL INFILE '{path}' INTO TABLE `{tbl}` "
                        f"FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body)")
        print(f"loading {path} into {db}.{tbl} (single table, {'gzip' if gz else 'plain'}) ...", flush=True)
        conn = connect(cfg)
        with conn.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS `{db}`")
            cur.execute(f"CREATE DATABASE `{db}`")
            cur.execute(f"USE `{db}`")
            cur.execute(f"CREATE TABLE `{tbl}` (id BIGINT PRIMARY KEY, body TEXT)")
            t0 = time.perf_counter()
            cur.execute(load_sql)
            dt = time.perf_counter() - t0
            cur.execute(f"SELECT COUNT(*) FROM `{tbl}`")
            n = cur.fetchone()[0]
        conn.close()
        print(f"  loaded {n} rows in {dt:.1f}s ({n/dt:.0f} rows/s, free {free_gb():.1f}GB)\n", flush=True)

    with open(args.data + ".queries.json", encoding="utf-8") as f:
        queries = json.load(f)
    with open(args.data + ".oracle.json", encoding="utf-8") as f:
        oracle = json.load(f)
    sample = oracle[: args.sample]
    groups = {}
    for q in queries:
        groups.setdefault((q["nterms"], q["kind"]), []).append(q)
    allq = queries

    print(f"seqbench: {tbl}  1 index at a time  k={args.k}  conc={args.concurrency}  free={free_gb():.1f}GB\n")

    # ---- OLD (gojieba, brute force) ----
    print("=== OLD: gojieba (score-all + SORT) ===", flush=True)
    d_old = build(cfg, db, f"CREATE FULLTEXT INDEX ft_old ON `{tbl}`(body) WITH PARSER gojieba", "build old")
    old = bench_phase(cfg, db, tbl, q_old, groups, allq, args)
    ok_old, old_ids = oracle_ids(cfg, db, tbl, q_old, sample, args.k)
    build(cfg, db, f"DROP INDEX ft_old ON `{tbl}`", "drop old")

    # ---- NEW (bm25 ranked-retrieval index) ----
    print("=== NEW: bm25 / Block-Max WAND (top-k pushdown) ===", flush=True)
    d_new = build(cfg, db, f"CREATE INDEX ft_bm25 USING bm25 ON `{tbl}`(body) WITH PARSER gojieba "
                           f"max_index_capacity={cap}", "build new")
    new = bench_phase(cfg, db, tbl, q_new, groups, allq, args)
    ok_new, new_ids = oracle_ids(cfg, db, tbl, q_new, sample, args.k)
    if not args.keep:
        build(cfg, db, f"DROP INDEX ft_bm25 ON `{tbl}`", "drop new")

    # ---- report ----
    print("\n" + "=" * 78)
    print(f"BUILD TIME   OLD(gojieba)={d_old:.1f}s   NEW(bm25)={d_new:.1f}s")
    print("=" * 78)
    hdr = f"{'group':<18}{'idx':<5}{'qps':>9}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}   speedup"
    print(hdr)
    print("-" * len(hdr))
    for g in sorted(groups, key=lambda x: x) + [("ALL", "")]:
        gname = "ALL" if g[0] == "ALL" else f"nterms={g[0]} {g[1]}"
        o, n = old[g], new[g]
        sp = o["mean"] / n["mean"] if n["mean"] else 0.0
        print(f"{gname:<18}{'OLD':<5}{o['qps']:>9.1f}{o['mean']:>9.2f}{o['p50']:>9.2f}{o['p95']:>9.2f}{o['p99']:>9.2f}")
        print(f"{'':<18}{'NEW':<5}{n['qps']:>9.1f}{n['mean']:>9.2f}{n['p50']:>9.2f}{n['p95']:>9.2f}{n['p99']:>9.2f}   {sp:.1f}x")
    print("-" * len(hdr))
    print(f"\nground truth (红楼梦 planted): OLD {ok_old}/{len(sample)}   NEW {ok_new}/{len(sample)}")
    ov = 0.0
    for i in old_ids:
        top = min(len(old_ids[i]), len(new_ids[i]), args.k)
        if top:
            ov += len(set(old_ids[i][:top]) & set(new_ids[i][:top])) / top
    print(f"mean top-{args.k} overlap OLD vs NEW: {ov/(len(sample) or 1)*100:.1f}%")
    print("(latency ms; OLD boolean-OR vs NEW BM25 differ in scoring, so overlap < 100% is expected)")


if __name__ == "__main__":
    main()

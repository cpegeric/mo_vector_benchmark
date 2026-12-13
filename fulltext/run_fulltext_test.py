#!/usr/bin/env python3
"""
Fulltext search benchmark: the bm25 ranked-retrieval index vs. the old fulltext path.

Loads a generated corpus (gen_fulltext_data.py) into TWO tables with identical
jieba tokenization but different retrieval algorithms, and compares them:

  NEW  {table}_bm25 : CREATE INDEX ... USING bm25 WITH PARSER gojieba
                      query: BM25(body) AGAINST('...') LIMIT k
                      -> Block-Max WAND top-k pushdown, no SORT node
  OLD  {table}      : CREATE FULLTEXT INDEX ... WITH PARSER gojieba
                      query: MATCH(body) AGAINST('...' IN BOOLEAN MODE) LIMIT k
                      -> brute-force: score every matching doc + SORT

Both use jieba tokenization, so the vocabulary is identical and the ONLY variable
is the retrieval algorithm (bm25 binary/WAND top-k vs. classic postings + sort).

Commands:
  load     create both tables + LOAD DATA + copy into the bm25 table
  index    create both indexes (times each build)
  bench    run the matched query workload against both, report p50/p95/p99 + QPS
  verify   ground-truth: planted 红楼梦 sentence returns its known id; top-k overlap
  all      load -> index -> verify -> bench

  python run_fulltext_test.py --config cfg/fulltext_1M.json all --data data/ft1m
"""
import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pymysql


# ---------- config / connection ----------

def load_config(path):
    with open(path) as f:
        return json.load(f)


def connect(cfg, db=None):
    return pymysql.connect(
        host=cfg["host"], port=cfg["port"], user=cfg["user"],
        password=cfg["password"], database=db, autocommit=True, local_infile=True,
        # Make the classic fulltext (OLD) side rank by BM25 too, so OLD vs NEW is an
        # apples-to-apples BM25-ranked comparison. Runs on connect, outside the timed
        # region; the bm25 index (NEW) ignores this var.
        init_command="SET experimental_bm25_index=1, ft_relevancy_algorithm='bm25'",
    )


def exec_timed(cur, sql):
    t0 = time.perf_counter()
    cur.execute(sql)
    return time.perf_counter() - t0


# ---------- schema / load ----------

def cmd_load(cfg, args):
    db, tbl = cfg["database"], cfg["table"]
    bm25 = tbl + "_bm25"
    conn = connect(cfg)
    with conn.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS `{db}`")
        cur.execute(f"CREATE DATABASE `{db}`")
        cur.execute(f"USE `{db}`")
        for t in (tbl, bm25):
            cur.execute(f"CREATE TABLE `{t}` (id BIGINT PRIMARY KEY, body TEXT)")
        print(f"loading {args.data}.csv into {db}.{tbl} ...")
        dt = exec_timed(cur, (
            f"LOAD DATA LOCAL INFILE '{args.data}.csv' INTO TABLE `{tbl}` "
            f"FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body)"
        ))
        cur.execute(f"SELECT COUNT(*) FROM `{tbl}`")
        n = cur.fetchone()[0]
        print(f"  loaded {n} rows in {dt:.1f}s ({n/dt:.0f} rows/s)")
        print(f"copying into {bm25} ...")
        dt2 = exec_timed(cur, f"INSERT INTO `{bm25}` SELECT * FROM `{tbl}`")
        print(f"  copied in {dt2:.1f}s")
    conn.close()


def cmd_index(cfg, args):
    db, tbl = cfg["database"], cfg["table"]
    bm25 = tbl + "_bm25"
    cap = cfg.get("index", {}).get("max_index_capacity", 1000000)
    conn = connect(cfg, db)
    with conn.cursor() as cur:
        print(f"building OLD index (gojieba) on {tbl} ...")
        d_old = exec_timed(cur, f"CREATE FULLTEXT INDEX ft_old ON `{tbl}`(body) WITH PARSER gojieba")
        print(f"  old index built in {d_old:.1f}s")
        print(f"building NEW index (bm25, max_index_capacity={cap}) on {bm25} ...")
        d_new = exec_timed(cur, f"CREATE INDEX ft_bm25 USING bm25 ON `{bm25}`(body) "
                                f"WITH PARSER gojieba max_index_capacity={cap}")
        print(f"  bm25 index built in {d_new:.1f}s")
    conn.close()
    print(f"\nbuild time  OLD={d_old:.1f}s  NEW={d_new:.1f}s")


# ---------- query builders ----------

# Identical query shape (WHERE MATCH ... LIMIT k, no explicit ORDER BY) — the index
# auto-ranks by score DESC and the LIMIT is pushed to the index/bm25 search
# (apply_indices_fulltext.go / apply_indices_bm25.go). The ONLY difference is the
# index the MATCH resolves to:
#   NEW: a bm25 index    -> Block-Max WAND top-k walk (skips non-competitive docs)
#   OLD: a fulltext index, IN BOOLEAN MODE -> 'a b c' = a OR b OR c bag-of-words over
#        classic postings, score every match + SORT. (NATURAL LANGUAGE simple form
#        hits a Window-operator bug; boolean is the robust OLD path.)
def q_new(tbl, terms, k):
    t = terms.replace("'", "")
    return f"SELECT id FROM `{tbl}` WHERE BM25(body) AGAINST('{t}') LIMIT {k}"


def q_old(tbl, terms, k):
    t = terms.replace("'", "")
    # Classic fulltext, boolean mode (OR bag-of-words, matching the bm25 index's
    # disjunction). WHERE MATCH ... LIMIT k already returns BM25-ranked top-k — the
    # planner injects the score sort — so no explicit ORDER BY is needed
    # (ft_relevancy_algorithm=bm25 is set on connect).
    return f"SELECT id FROM `{tbl}` WHERE MATCH(body) AGAINST('{t}' IN BOOLEAN MODE) LIMIT {k}"


def run_query(cfg, db, sql):
    conn = connect(cfg, db)
    try:
        with conn.cursor() as cur:
            t0 = time.perf_counter()
            cur.execute(sql)
            rows = cur.fetchall()
            dt = time.perf_counter() - t0
        return dt, [r[0] for r in rows]
    finally:
        conn.close()


def pctl(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    i = min(len(xs) - 1, int(q * len(xs)))
    return xs[i]


# ---------- bench ----------

def bench_side(cfg, db, tbl, qbuild, queries, k, conc, warmup):
    sqls = [qbuild(tbl, q["terms"], k) for q in queries]
    for s in sqls[:warmup]:
        run_query(cfg, db, s)
    lat = []
    t0 = time.perf_counter()
    if conc <= 1:
        for s in sqls:
            dt, _ = run_query(cfg, db, s)
            lat.append(dt)
    else:
        with ThreadPoolExecutor(max_workers=conc) as ex:
            for dt, _ in ex.map(lambda s: run_query(cfg, db, s), sqls):
                lat.append(dt)
    wall = time.perf_counter() - t0
    ms = [x * 1000 for x in lat]
    return {
        "n": len(ms), "qps": len(ms) / wall if wall else 0.0,
        "mean": statistics.mean(ms), "p50": pctl(ms, 0.50),
        "p95": pctl(ms, 0.95), "p99": pctl(ms, 0.99),
    }


def cmd_bench(cfg, args):
    db, tbl = cfg["database"], cfg["table"]
    bm25 = tbl + "_bm25"
    with open(args.data + ".queries.json", encoding="utf-8") as f:
        queries = json.load(f)
    if args.kind != "all":
        queries = [q for q in queries if q["kind"] == args.kind]
    print(f"benchmarking {len(queries)} queries  k={args.k}  concurrency={args.concurrency}\n")

    header = f"{'group':<18}{'index':<8}{'qps':>10}{'mean':>10}{'p50':>10}{'p95':>10}{'p99':>10}"
    print(header)
    print("-" * len(header))

    groups = {}
    for q in queries:
        groups.setdefault((q["nterms"], q["kind"]), []).append(q)
    groups["ALL", ""] = queries

    for key in sorted(groups, key=lambda x: (x[0] == "ALL", x)):
        qs = groups[key]
        gname = "ALL" if key[0] == "ALL" else f"nterms={key[0]} {key[1]}"
        o = bench_side(cfg, db, tbl, q_old, qs, args.k, args.concurrency, args.warmup)
        n = bench_side(cfg, db, bm25, q_new, qs, args.k, args.concurrency, args.warmup)
        for label, r in (("OLD", o), ("NEW", n)):
            print(f"{gname:<18}{label:<8}{r['qps']:>10.1f}{r['mean']:>10.2f}"
                  f"{r['p50']:>10.2f}{r['p95']:>10.2f}{r['p99']:>10.2f}")
        speed = o["mean"] / n["mean"] if n["mean"] else 0.0
        print(f"{'':<18}{'speedup':<8}{'':>10}{speed:>9.1f}x  (OLD mean / NEW mean)")
    print("\n(mean/p50/p95/p99 in ms; higher qps + lower latency = better)")


# ---------- verify (ground truth) ----------

def cmd_verify(cfg, args):
    db, tbl = cfg["database"], cfg["table"]
    bm25 = tbl + "_bm25"
    with open(args.data + ".oracle.json", encoding="utf-8") as f:
        oracle = json.load(f)
    sample = oracle[: args.sample]
    print(f"verifying {len(sample)} planted 红楼梦 ground-truth queries  k={args.k}\n")
    ok_old = ok_new = overlap_sum = 0
    for e in sample:
        want = set(e["ids"])
        _, r_old = run_query(cfg, db, q_old(tbl, e["q"], args.k))
        _, r_new = run_query(cfg, db, q_new(bm25, e["q"], args.k))
        ok_old += bool(want & set(r_old))
        ok_new += bool(want & set(r_new))
        top = min(len(r_old), len(r_new), args.k)
        if top:
            overlap_sum += len(set(r_old[:top]) & set(r_new[:top])) / top
    nn = len(sample) or 1
    print(f"OLD found planted id: {ok_old}/{len(sample)}")
    print(f"NEW found planted id: {ok_new}/{len(sample)}")
    print(f"mean top-{args.k} overlap OLD vs NEW: {overlap_sum/nn*100:.1f}%")
    if ok_new < len(sample):
        print("WARNING: bm25 missed a planted ground-truth doc — investigate", file=sys.stderr)


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("command", choices=["load", "index", "bench", "verify", "all"])
    ap.add_argument("--data", default="data/ft", help="corpus prefix (<data>.csv/.oracle.json/.queries.json)")
    ap.add_argument("-k", type=int, default=10, help="top-k")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--kind", choices=["all", "common", "rare"], default="all")
    ap.add_argument("--sample", type=int, default=50, help="ground-truth queries to verify")
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.command in ("load", "all"):
        cmd_load(cfg, args)
    if args.command in ("index", "all"):
        cmd_index(cfg, args)
    if args.command in ("verify", "all"):
        cmd_verify(cfg, args)
    if args.command in ("bench", "all"):
        cmd_bench(cfg, args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Top-k RETRIEVAL benchmark exercising fulltext2's Block-Max WAND path.

The vs-benchmark's single-term NL COUNT(*) queries route to SearchPhrase and have
no LIMIT, so WAND/block-max never runs. This one uses the shape block-max targets:
multi-term BOOLEAN-MODE disjunctions (space = OR) with ORDER-BY-score + LIMIT k,
which the planner pushes into fulltext2_search as the top-k bound → the Block-Max
WAND walk prunes to k. Runs the 150 multi-term queries at a few k values and
reports fulltext2 vs classic fulltext latency.
"""
import argparse
import json
import statistics
import sys
import time

import pymysql


def connect(cfg):
    return pymysql.connect(host=cfg["host"], port=cfg["port"], user=cfg["user"],
                           password=cfg["password"], autocommit=True, local_infile=True)


def q1(cur, sql):
    cur.execute(sql)
    r = cur.fetchone()
    return r[0] if r else 0


def esc(s):
    return s.replace("\\", "\\\\").replace("'", "''")


def run_engine(cfg, csv, queries, engine, ks):
    db = f"topk_{engine}"
    conn = connect(cfg)
    cur = conn.cursor()
    cur.execute("SET experimental_fulltext2_index=1")
    cur.execute(f"DROP DATABASE IF EXISTS `{db}`")
    cur.execute(f"CREATE DATABASE `{db}`")
    cur.execute(f"USE `{db}`")
    cur.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body TEXT)")
    print(f"[{engine}] loading {csv} ...", flush=True)
    cur.execute(f"LOAD DATA LOCAL INFILE '{csv}' INTO TABLE t "
                f"FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body)")
    kw = "FULLTEXT2" if engine == "fulltext2" else "FULLTEXT"
    ddl = f"CREATE {kw} INDEX ft ON t(body) WITH PARSER gojieba"
    print(f"[{engine}] {ddl} ...", flush=True)
    t0 = time.time()
    cur.execute(ddl)
    probe = esc(queries[0]["terms"].split()[0])
    while time.time() - t0 < 180:
        if q1(cur, f"SELECT COUNT(*) FROM t WHERE MATCH(body) AGAINST('{probe}' IN BOOLEAN MODE)") > 0:
            break
        time.sleep(0.5)
    print(f"[{engine}] searchable in {time.time()-t0:.1f}s", flush=True)

    out = {}
    for k in ks:
        lats = []
        for qd in queries:
            terms = esc(qd["terms"])
            # BOOLEAN mode = OR over the terms; planner adds ORDER BY score + pushes
            # LIMIT k into the search TVF → Block-Max WAND top-k.
            sql = (f"SELECT id FROM t WHERE MATCH(body) AGAINST('{terms}' IN BOOLEAN MODE) "
                   f"LIMIT {k}")
            t1 = time.time()
            cur.execute(sql)
            cur.fetchall()
            lats.append((time.time() - t1) * 1000.0)
        out[k] = lats
        print(f"[{engine}] k={k}: {len(queries)} queries done", flush=True)

    cur.execute(f"DROP DATABASE `{db}`")
    conn.close()
    return out


def pctl(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(len(a) * p / 100.0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="data/ft50k")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    csv = args.data + ".csv"
    allq = json.load(open(args.data + ".queries.json"))
    queries = [x for x in allq if x.get("nterms", 1) > 1]  # multi-term → OR disjunction
    ks = [10, 100, 1000]

    print(f"top-k retrieval: {len(queries)} multi-term boolean-OR queries, k={ks}\n", flush=True)
    res = {}
    for engine in ("fulltext", "fulltext2"):
        res[engine] = run_engine(cfg, csv, queries, engine, ks)

    print("\n============= TOP-K RETRIEVAL (50K, gojieba, BOOLEAN-OR + LIMIT k) =============")
    for k in ks:
        print(f"  --- k={k} ---")
        for engine in ("fulltext", "fulltext2"):
            lat = res[engine][k]
            print(f"    {engine:10s} avg={statistics.mean(lat):7.2f}ms  p50={pctl(lat,50):7.2f}  "
                  f"p95={pctl(lat,95):7.2f}  p99={pctl(lat,99):7.2f}  total={sum(lat)/1000:5.2f}s")
        a, b = res["fulltext"][k], res["fulltext2"][k]
        print(f"    ratio p50 fulltext2/fulltext = {pctl(b,50)/max(pctl(a,50),1e-9):.2f}x")
    print("================================================================================")
    sys.exit(0)


if __name__ == "__main__":
    main()

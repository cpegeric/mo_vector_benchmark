#!/usr/bin/env python3
"""
Performance comparison: classic `fulltext` vs `fulltext2` on the same 50K corpus.

For each engine: LOAD 50K -> CREATE INDEX (WITH PARSER gojieba) -> run the 200
queries as NL MATCH(body) AGAINST(...), measuring build time (time-until-searchable,
fair to sync vs async) and per-query latency. Reports build + latency distribution.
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


def run_engine(cfg, csv, queries, engine):
    db = f"bench_{engine}"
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
    rows = q1(cur, "SELECT COUNT(*) FROM t")

    kw = "FULLTEXT2" if engine == "fulltext2" else "FULLTEXT"
    ddl = f"CREATE {kw} INDEX ft ON t(body) WITH PARSER gojieba"
    print(f"[{engine}] {rows} rows; {ddl} ...", flush=True)

    probe = esc(queries[0]["terms"])
    t0 = time.time()
    cur.execute(ddl)
    # time-until-searchable: poll a probe query until it returns hits (fair for
    # both the sync-build and the async-CDC path).
    while time.time() - t0 < 180:
        if q1(cur, f"SELECT COUNT(*) FROM t WHERE MATCH(body) AGAINST('{probe}')") > 0:
            break
        time.sleep(0.5)
    build_s = time.time() - t0
    print(f"[{engine}] searchable in {build_s:.1f}s; running {len(queries)} queries ...", flush=True)

    lats, hits = [], []
    for qd in queries:
        terms = esc(qd["terms"])
        t1 = time.time()
        h = q1(cur, f"SELECT COUNT(*) FROM t WHERE MATCH(body) AGAINST('{terms}')")
        lats.append((time.time() - t1) * 1000.0)
        hits.append(h)

    cur.execute(f"DROP DATABASE `{db}`")
    conn.close()
    return dict(rows=rows, build_s=build_s, lat=lats, hits=hits)


def pctl(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(len(a) * p / 100.0))]


def report(engine, r):
    lat = r["lat"]
    print(f"  {engine:10s} rows={r['rows']:>6}  build={r['build_s']:6.1f}s  "
          f"q_avg={statistics.mean(lat):6.1f}ms  p50={pctl(lat,50):6.1f}  p95={pctl(lat,95):6.1f}  "
          f"p99={pctl(lat,99):6.1f}  q_total={sum(lat)/1000:5.1f}s  avg_hits={statistics.mean(r['hits']):8.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="data/ft50k")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    csv = args.data + ".csv"
    queries = json.load(open(args.data + ".queries.json"))

    results = {}
    for engine in ("fulltext", "fulltext2"):
        results[engine] = run_engine(cfg, csv, queries, engine)

    print("\n==================== COMPARISON (50K, parser=gojieba, NL MATCH) ====================")
    for engine in ("fulltext", "fulltext2"):
        report(engine, results[engine])
    a, b = results["fulltext"], results["fulltext2"]
    print("  ----")
    print(f"  build:   fulltext2 / fulltext = {b['build_s']/max(a['build_s'],1e-9):.2f}x")
    print(f"  q_p50:   fulltext2 / fulltext = {pctl(b['lat'],50)/max(pctl(a['lat'],50),1e-9):.2f}x")
    print(f"  q_total: fulltext2 / fulltext = {sum(b['lat'])/max(sum(a['lat']),1e-9):.2f}x")
    print("====================================================================================")
    sys.exit(0)


if __name__ == "__main__":
    main()

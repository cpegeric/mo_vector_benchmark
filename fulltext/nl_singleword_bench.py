#!/usr/bin/env python3
"""
NL single-word ORDER-BY-score + LIMIT benchmark — the path that routes to
SearchPhrase -> topKResults (the FastMaxHeap two-pass). One term, natural-language
mode (no BOOLEAN MODE), scored + top-k. Compares fulltext2 vs classic fulltext.
"""
import json, statistics, sys, time
import pymysql

CFG = dict(host="127.0.0.1", port=6001, user="dump", password="111",
           autocommit=True, local_infile=True)
CSV = "data/ft50k.csv"
QJSON = "data/ft50k.queries.json"


def connect():
    return pymysql.connect(**CFG)


def esc(s):
    return s.replace("\\", "\\\\").replace("'", "''")


def load_engine(engine):
    db = f"nl_{engine}"
    c = connect(); cur = c.cursor()
    cur.execute("SET experimental_fulltext2_index=1")
    cur.execute(f"DROP DATABASE IF EXISTS `{db}`")
    cur.execute(f"CREATE DATABASE `{db}`"); cur.execute(f"USE `{db}`")
    cur.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body TEXT)")
    print(f"[{engine}] loading {CSV} ...", flush=True)
    cur.execute(f"LOAD DATA LOCAL INFILE '{CSV}' INTO TABLE t "
                f"FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body)")
    kw = "FULLTEXT2" if engine == "fulltext2" else "FULLTEXT"
    ddl = f"CREATE {kw} INDEX ft ON t(body) WITH PARSER gojieba"
    print(f"[{engine}] {ddl} ...", flush=True)
    t0 = time.time(); cur.execute(ddl)
    while time.time() - t0 < 300:
        cur.execute("SELECT COUNT(*) FROM t WHERE MATCH(body) AGAINST('负责')")
        if cur.fetchone()[0] > 0:
            break
        time.sleep(0.5)
    print(f"[{engine}] searchable in {time.time()-t0:.1f}s", flush=True)
    return c, cur, db


def bench(cur, terms, k, reps):
    lat = []
    for term in terms:
        sql = (f"SELECT id, MATCH(body) AGAINST('{esc(term)}') AS s "
               f"FROM t ORDER BY s DESC LIMIT {k}")
        for _ in range(reps):
            t0 = time.time(); cur.execute(sql); cur.fetchall()
            lat.append((time.time() - t0) * 1000.0)
    return lat


def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(len(xs) * p))]


def main():
    q = json.load(open(QJSON))
    terms = [x["terms"] for x in q if x.get("nterms") == 1][:60]
    print(f"{len(terms)} single-term NL queries; k=10, 5 reps each")
    res = {}
    for engine in ("fulltext2", "fulltext"):
        c, cur, db = load_engine(engine)
        bench(cur, terms[:5], 10, 1)  # warmup
        lat = bench(cur, terms, 10, 5)
        res[engine] = lat
        print(f"[{engine}] n={len(lat)} avg={statistics.mean(lat):.2f}ms "
              f"p50={pct(lat,0.5):.2f} p95={pct(lat,0.95):.2f} p99={pct(lat,0.99):.2f}", flush=True)
        c.close()
    a, b = res["fulltext2"], res["fulltext"]
    print(f"\nRATIO ft2/classic  avg={statistics.mean(a)/statistics.mean(b):.3f}  "
          f"p50={pct(a,0.5)/pct(b,0.5):.3f}  p95={pct(a,0.95)/pct(b,0.95):.3f}")


if __name__ == "__main__":
    main()

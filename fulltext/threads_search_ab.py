#!/usr/bin/env python3
"""
A/B benchmark for fulltext2_threads_search (#30402): parallel multi-segment BM25 top-k.

Builds a gojieba FULLTEXT2 index ONCE on a persistent DB, then for each thread count
restarts mo-service (clears the in-memory search cache; the durable index reloads via
mmap with NO rebuild, so threadsSearch re-bakes from the session var on the first query),
warms, and times the multi-term BM25 top-k workload. Verifies every thread count returns
the SAME ranked ids (parallelism is a perf-only hint).

Run from the mo_vector_benchmark repo root:
  python fulltext/threads_search_ab.py --config ftcfg/ft2.json --data /Volumes/CORSAIR/work/mo/data/fulltext/wiki/en/wiki_en_20k \
      --mo /Users/eric/github/matrixone --threads 1,2,4,8,0 --k 1000
"""
import argparse, json, os, signal, subprocess, time
import pymysql

DB = "ft2_threads_ab"


def connect(cfg):
    return pymysql.connect(host=cfg["host"], port=cfg["port"], user=cfg["user"],
                           password=cfg["password"], autocommit=True, local_infile=True)


def esc(s):
    return s.replace("\\", "\\\\").replace("'", "''")


def wait_ready(cfg, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            c = connect(cfg); c.cursor().execute("select 1"); c.close(); return True
        except Exception:
            time.sleep(1)
    return False


def restart_mo(mo):
    subprocess.run(["pkill", "-x", "mo-service"], cwd=mo)
    time.sleep(5)  # let the port free + process fully exit
    # truncate the log so ready_for_iscp waits for THIS launch's fresh marker,
    # not a stale one from a prior restart.
    open(os.path.join(mo, "mo-ab.log"), "w").close()
    # keep the same mo-data (durable index persists) — do NOT rm -rf.
    subprocess.Popen("nohup ./mo-service -launch etc/launch/launch.toml > mo-ab.log 2>&1 &",
                     cwd=mo, shell=True)


def ready_for_iscp(mo, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if "ISCP-Task Start" in open(os.path.join(mo, "mo-ab.log")).read():
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def setup(cfg, csv):
    conn = connect(cfg); cur = conn.cursor()
    cur.execute("SET experimental_fulltext2_index=1")
    cur.execute(f"DROP DATABASE IF EXISTS `{DB}`")
    cur.execute(f"CREATE DATABASE `{DB}`")
    cur.execute(f"USE `{DB}`")
    cur.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body TEXT)")
    print(f"[setup] LOAD {csv} ...", flush=True)
    t0 = time.time()
    cur.execute(f"LOAD DATA LOCAL INFILE '{csv}' INTO TABLE t "
                f"FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body)")
    n = cur.execute("SELECT 1 FROM t LIMIT 1")
    print(f"[setup] loaded in {time.time()-t0:.1f}s; CREATE FULLTEXT2 INDEX (gojieba) ...", flush=True)
    t0 = time.time()
    cur.execute("CREATE FULLTEXT2 INDEX ft ON t(body) WITH PARSER gojieba")
    print(f"[setup] index built in {time.time()-t0:.1f}s", flush=True)
    conn.close()


def run_queries(cfg, queries, k, threads):
    conn = connect(cfg); cur = conn.cursor()
    cur.execute("SET experimental_fulltext2_index=1")
    cur.execute(f"SET fulltext2_threads_search={threads}")
    cur.execute(f"USE `{DB}`")
    # warm-up: the FIRST query cold-loads the index and bakes threads=<this session's var>.
    warm = esc(queries[0]["terms"])
    cur.execute(f"SELECT id FROM t WHERE MATCH(body) AGAINST('{warm}' IN BM25 MODE) LIMIT {k}")
    cur.fetchall()
    lats, idsets = [], {}
    for i, qd in enumerate(queries):
        terms = esc(qd["terms"])
        sql = f"SELECT id FROM t WHERE MATCH(body) AGAINST('{terms}' IN BM25 MODE) LIMIT {k}"
        t1 = time.time()
        cur.execute(sql)
        rows = cur.fetchall()
        lats.append((time.time() - t1) * 1000.0)
        idsets[i] = frozenset(r[0] for r in rows)
    conn.close()
    return lats, idsets


def pctl(a, p):
    a = sorted(a); return a[min(len(a) - 1, int(len(a) * p / 100.0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mo", required=True, help="matrixone repo dir (for restart)")
    ap.add_argument("--threads", default="1,2,4,8,0")
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--skip-setup", action="store_true")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    allq = json.load(open(args.data + ".queries.json"))
    queries = [x for x in allq if x.get("nterms", 1) > 1]
    print(f"workload: {len(queries)} multi-term BM25 queries, k={args.k}, gojieba\n", flush=True)

    if not args.skip_setup:
        setup(cfg, args.data + ".csv")

    thread_list = [int(x) for x in args.threads.split(",")]
    results, baseline = {}, None
    for th in thread_list:
        restart_mo(args.mo)
        assert ready_for_iscp(args.mo) and wait_ready(cfg), "server not ready"
        lats, idsets = run_queries(cfg, queries, args.k, th)
        results[th] = lats
        if baseline is None:
            baseline = idsets; base_th = th
        else:
            mism = sum(1 for i in idsets if idsets[i] != baseline[i])
            print(f"[threads={th}] result-set mismatches vs threads={base_th}: {mism}/{len(idsets)}", flush=True)
        print(f"[threads={th}] p50={pctl(lats,50):.1f}ms p95={pctl(lats,95):.1f}ms "
              f"avg={sum(lats)/len(lats):.1f}ms", flush=True)

    print("\n===== SUMMARY (warm BM25 top-k latency vs fulltext2_threads_search) =====", flush=True)
    base = sum(results[thread_list[0]]) / len(results[thread_list[0]])
    for th in thread_list:
        avg = sum(results[th]) / len(results[th])
        print(f"threads={th:<3} avg={avg:7.1f}ms  p95={pctl(results[th],95):7.1f}ms  "
              f"speedup_vs_{thread_list[0]}={base/avg:4.2f}x", flush=True)


if __name__ == "__main__":
    main()

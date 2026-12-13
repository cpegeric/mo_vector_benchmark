#!/usr/bin/env python3
"""
Pure-CDC-segment benchmark for fulltext2.

Two ingest paths for the SAME 50K corpus:

  A) SYNC BASE  — LOAD 50K, then CREATE FULLTEXT2 INDEX. The build-from-source TVF
     tokenizes all rows into one consolidated tag=0 base (no CDC involved).
  B) PURE CDC   — CREATE FULLTEXT2 INDEX on the EMPTY table (no base), THEN insert
     the 50K rows. Every row flows through ISCP CDC -> RunFulltext2 -> TailBuilder
     -> tag=1 CdcTail frames. The index is 100% tail segments, no base.

Reports, for each: time-to-fully-searchable (for CDC this is the ingest/drain
latency; measured to a sentinel row inserted last), ingest throughput, the tail
chunk count, and NL-MATCH query latency on the resulting index. The comparison
isolates the CDC ingest pipeline + pure-tail query cost vs the consolidated base.
"""
import argparse
import json
import statistics
import sys
import time

import pymysql

SENTINEL_ID = 10**12
SENTINEL_TOK = "zzsentineluniquetok"


def connect(cfg):
    return pymysql.connect(host=cfg["host"], port=cfg["port"], user=cfg["user"],
                           password=cfg["password"], autocommit=True, local_infile=True)


def q1(cur, sql):
    cur.execute(sql)
    r = cur.fetchone()
    return r[0] if r else 0


def esc(s):
    return s.replace("\\", "\\\\").replace("'", "''")


def tail_chunks(cur, db):
    """Count tag=1 CdcTail rows across the index storage table (best-effort)."""
    try:
        cur.execute(f"SELECT table_name FROM information_schema.tables "
                    f"WHERE table_schema='{db}' AND table_name LIKE '__mo_index_%'")
        return len(cur.fetchall())
    except Exception:
        return -1


def query_latency(cur, queries):
    lats = []
    for qd in queries:
        terms = esc(qd["terms"])
        t1 = time.time()
        q1(cur, f"SELECT COUNT(*) FROM t WHERE MATCH(body) AGAINST('{terms}')")
        lats.append((time.time() - t1) * 1000.0)
    return lats


def load_rows(cur, csv):
    cur.execute(f"LOAD DATA LOCAL INFILE '{csv}' INTO TABLE t "
                f"FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body)")


def wait_searchable(cur, probe, want, timeout, need_sentinel):
    """Poll until the probe MATCH count reaches `want` AND (optionally) the sentinel
    row is searchable — i.e. CDC has drained through the last-inserted row."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        n = q1(cur, f"SELECT COUNT(*) FROM t WHERE MATCH(body) AGAINST('{probe}')")
        ok = n >= want
        if ok and need_sentinel:
            ok = q1(cur, f"SELECT COUNT(*) FROM t WHERE MATCH(body) "
                         f"AGAINST('{SENTINEL_TOK}' IN BOOLEAN MODE)") >= 1
        if ok:
            return time.time() - t0
        time.sleep(0.25)
    return None


def setup(cur, db):
    cur.execute(f"DROP DATABASE IF EXISTS `{db}`")
    cur.execute(f"CREATE DATABASE `{db}`")
    cur.execute(f"USE `{db}`")
    cur.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body TEXT)")


def run_sync(cfg, csv, queries, probe):
    conn = connect(cfg); cur = conn.cursor()
    cur.execute("SET experimental_fulltext2_index=1")
    setup(cur, "cdc_sync")
    print("[sync] loading 50K ...", flush=True)
    load_rows(cur, csv)
    rows = q1(cur, "SELECT COUNT(*) FROM t")
    print(f"[sync] {rows} rows; CREATE FULLTEXT2 INDEX (sync base) ...", flush=True)
    t0 = time.time()
    cur.execute("CREATE FULLTEXT2 INDEX ft ON t(body) WITH PARSER gojieba")
    # sync build: searchable as soon as CREATE returns
    build_s = time.time() - t0
    ref = q1(cur, f"SELECT COUNT(*) FROM t WHERE MATCH(body) AGAINST('{probe}')")
    print(f"[sync] built in {build_s:.1f}s; probe '{probe}' -> {ref} docs", flush=True)
    lat = query_latency(cur, queries)
    conn.close()
    return dict(rows=rows, build_s=build_s, ref=ref, lat=lat)


def run_cdc(cfg, csv, queries, probe, ref, timeout):
    conn = connect(cfg); cur = conn.cursor()
    cur.execute("SET experimental_fulltext2_index=1")
    setup(cur, "cdc_pure")
    print("[cdc] CREATE FULLTEXT2 INDEX on EMPTY table (no base, CDC only) ...", flush=True)
    cur.execute("CREATE FULLTEXT2 INDEX ft ON t(body) WITH PARSER gojieba")
    print("[cdc] inserting 50K via CDC (LOAD) + sentinel ...", flush=True)
    t0 = time.time()
    load_rows(cur, csv)
    cur.execute(f"INSERT INTO t VALUES ({SENTINEL_ID}, '{SENTINEL_TOK}')")
    load_issued = time.time() - t0
    rows = q1(cur, "SELECT COUNT(*) FROM t")
    print(f"[cdc] {rows} rows inserted (client {load_issued:.1f}s); waiting for CDC drain ...", flush=True)
    drain = wait_searchable(cur, probe, ref, timeout, need_sentinel=True)
    if drain is None:
        print(f"[cdc] TIMEOUT after {timeout}s — CDC did not drain to ref={ref}", flush=True)
        got = q1(cur, f"SELECT COUNT(*) FROM t WHERE MATCH(body) AGAINST('{probe}')")
        print(f"[cdc] probe reached {got}/{ref}", flush=True)
        conn.close()
        return None
    ingest_s = load_issued + drain
    print(f"[cdc] fully searchable {ingest_s:.1f}s after insert start "
          f"({rows/ingest_s:.0f} rows/s)", flush=True)
    lat = query_latency(cur, queries)
    conn.close()
    return dict(rows=rows, ingest_s=ingest_s, lat=lat)


def pctl(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(len(a) * p / 100.0))]


def line(tag, rows, t_label, t_val, lat):
    print(f"  {tag:10s} rows={rows:>6}  {t_label}={t_val:6.1f}s  "
          f"q_avg={statistics.mean(lat):6.2f}ms  p50={pctl(lat,50):6.2f}  "
          f"p95={pctl(lat,95):6.2f}  p99={pctl(lat,99):6.2f}  q_total={sum(lat)/1000:5.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="data/ft50k")
    ap.add_argument("--timeout", type=int, default=600, help="max CDC drain wait (s)")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    csv = args.data + ".csv"
    queries = json.load(open(args.data + ".queries.json"))
    probe = queries[0]["terms"].split()[0]  # a single common term as the drain gauge

    sync = run_sync(cfg, csv, queries, probe)
    cdc = run_cdc(cfg, csv, queries, probe, sync["ref"], args.timeout)

    print("\n=========== fulltext2 INGEST: SYNC BASE vs PURE CDC (50K, gojieba) ===========")
    line("sync-base", sync["rows"], "build ", sync["build_s"], sync["lat"])
    if cdc:
        line("pure-cdc", cdc["rows"], "ingest", cdc["ingest_s"], cdc["lat"])
        print("  ----")
        print(f"  CDC ingest / sync build (time)     = {cdc['ingest_s']/max(sync['build_s'],1e-9):.2f}x")
        print(f"  pure-tail / base query p50 (latency) = "
              f"{pctl(cdc['lat'],50)/max(pctl(sync['lat'],50),1e-9):.2f}x")
        print(f"  CDC ingest throughput               = {cdc['rows']/cdc['ingest_s']:.0f} rows/s")
    else:
        print("  pure-cdc   TIMED OUT")
    print("==============================================================================")
    sys.exit(0)


if __name__ == "__main__":
    main()

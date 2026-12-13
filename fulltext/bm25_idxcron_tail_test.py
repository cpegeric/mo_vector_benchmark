#!/usr/bin/env python3
"""
bm25 idxcron test — CDC-only (empty-base) variant.

Unlike bm25_idxcron_test.py (which loads first, then CREATE INDEX builds a full tag=0
base synchronously), here the index is created on an EMPTY table, then the corpus is
streamed in via batched INSERT -> CDC -> the tag=1 CdcTail as MANY small WAND segments.
tag=0 stays empty (baseDocs=0). Then delete 20% / 50%.

Hypothesis: because ReindexOption short-circuits on baseDocs==0 -> "MERGE" (idxcron.go:128),
the scheduled reindex FOLDS the whole tail into a fresh tag=0 base regardless of the
delete %. So BOTH 20% and 50% -> MERGE (not REBUILD); the dead%->REBUILD branch only
becomes reachable on a LATER cycle, once a tag=0 base exists to measure dead docs against.

Reports the tag=1 tail chunk count (the "many small WAND" number) before/after delete,
the idxcron decision, and the post-fold base doc count + query correctness.

Server env required (same as the other test): MO_IDXCRON_TICK_SEC=60,
MO_IDXCRON_BM25_TAIL_THRESHOLD=1. DDL gated behind experimental_bm25_index.
"""
import argparse
import json
import re
import sys
import time

import pymysql

CADENCE_SECONDS = 300
BATCH = 2000  # rows per INSERT ... SELECT (each batch = a CDC event -> tail segment(s))

TESTS = [
    ("tail_del20", "id % 5 = 0", 20),
    ("tail_del50", "id % 2 = 0", 50),
]


def connect(cfg, db=None):
    return pymysql.connect(
        host=cfg["host"], port=cfg["port"], user=cfg["user"], password=cfg["password"],
        database=db, autocommit=True, local_infile=True,
        init_command="SET experimental_bm25_index=1",
    )


def q1(cur, sql):
    cur.execute(sql)
    r = cur.fetchone()
    return r[0] if r else None


def hidden_tables(cur, index_name):
    """(storage_table, metadata_table) for the bm25 index, from mo_catalog.mo_indexes."""
    cur.execute(
        "SELECT algo_table_type, index_table_name FROM mo_catalog.mo_indexes "
        f"WHERE name = '{index_name}' AND algo = 'bm25'")
    m = {t: n for t, n in cur.fetchall()}
    return m.get("bm25_index"), m.get("bm25_meta")


def tail_chunks(cur, db, storage):
    return q1(cur, f"SELECT COUNT(*) FROM `{db}`.`{storage}` WHERE tag = 1")


def base_nrow(cur, db, meta):
    try:
        return q1(cur, f"SELECT COALESCE(SUM(nrow),0) FROM `{db}`.`{meta}`")
    except Exception:
        return None


def setup(cfg, csv, db, index_name, delete_pred, delete_pct, cap, total_rows):
    conn = connect(cfg)
    with conn.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS `{db}`")
        cur.execute(f"CREATE DATABASE `{db}`")
        cur.execute(f"USE `{db}`")
        # staging (no index) to feed batched inserts into the indexed table
        cur.execute("CREATE TABLE s (id BIGINT PRIMARY KEY, body TEXT)")
        cur.execute(
            f"LOAD DATA LOCAL INFILE '{csv}' INTO TABLE s "
            f"FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body)")
        n = q1(cur, "SELECT COUNT(*) FROM s")
        # empty target + empty bm25 index (base stays empty; CDC fills the tail)
        cur.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body TEXT)")
        t0 = time.time()
        cur.execute(
            f"CREATE INDEX {index_name} USING bm25 ON t(body) "
            f"WITH PARSER gojieba max_index_capacity={cap} auto_update=true second 300")
        created = time.time()
        storage, meta = hidden_tables(cur, index_name)
        print(f"[{db}] empty bm25 index built in {created-t0:.1f}s; "
              f"base_nrow={base_nrow(cur, db, meta)} (expect 0). streaming {n} rows via CDC ...", flush=True)
        # batched INSERT ... SELECT -> CDC -> many small tail WAND segments
        lo = 0
        while lo < total_rows:
            cur.execute(f"INSERT INTO t SELECT * FROM s WHERE id > {lo} AND id <= {lo+BATCH}")
            lo += BATCH
        print(f"[{db}] {n} rows inserted; waiting for CDC to flush into the tag=1 tail ...", flush=True)
    conn.close()
    return dict(db=db, index=index_name, storage=storage, meta=meta,
                total=n, created=created, delete_pred=delete_pred, delete_pct=delete_pct)


def wait_tail_settle(cfg, s, target_rows, timeout=120):
    """Poll the tag=1 tail chunk count until the CDC-flushed inserts are searchable
    (a bm25 query sees ~all rows), then return the tail chunk count."""
    conn = connect(cfg, s["db"])
    last = -1
    stable = 0
    deadline = time.time() + timeout
    with conn.cursor() as cur:
        while time.time() < deadline:
            tc = tail_chunks(cur, s["db"], s["storage"])
            # a bm25 MATCH reads tag=0(empty)+tag=1(tail); informational reach of the tail
            hit = q1(cur, "SELECT COUNT(*) FROM t WHERE bm25(body) against('the a is of')")
            print(f"[{s['db']}] tail_chunks={tc} searchable~{hit}/{target_rows}", flush=True)
            # CDC has settled once the tail chunk count stops growing (3 stable polls)
            stable = stable + 1 if tc == last and tc > 0 else 0
            if stable >= 3:
                break
            last = tc
            time.sleep(6)
        tc = tail_chunks(cur, s["db"], s["storage"])
    conn.close()
    return tc


def do_delete(cfg, s):
    conn = connect(cfg, s["db"])
    with conn.cursor() as cur:
        cur.execute(f"DELETE FROM t WHERE {s['delete_pred']}")
        live = q1(cur, "SELECT COUNT(*) FROM t")
        tc = tail_chunks(cur, s["db"], s["storage"])
    conn.close()
    return live, tc


REOPT_RE = re.compile(r"\[idxcron\]\[wand\] ReindexOption index=(\S+):.*dead=(\d+)%.*-> (\w+)")
UPD_RE = re.compile(r"\[idxcron\]\[wand\] Updatable index=(\S+): tag=1 tail chunks=(\d+)")


def scan_log(path, names):
    dec, tails = {}, {}
    try:
        with open(path, errors="ignore") as f:
            for line in f:
                m = REOPT_RE.search(line)
                if m and m.group(1) in names:
                    dec[m.group(1)] = (int(m.group(2)), m.group(3))
                u = UPD_RE.search(line)
                if u and u.group(1) in names:
                    tails[u.group(1)] = int(u.group(2))
    except FileNotFoundError:
        pass
    return dec, tails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="data/ft50k")
    ap.add_argument("--log", required=True)
    ap.add_argument("--cap", type=int, default=1000000)
    ap.add_argument("--rows", type=int, default=50000)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    csv = args.data + ".csv"

    setups = {}
    earliest = None
    for db, pred, pct in TESTS:
        idx = db.replace("tail_", "")  # index name: del20 / del50
        s = setup(cfg, csv, db, idx, pred, pct, args.cap, args.rows)
        tc_ins = wait_tail_settle(cfg, s, args.rows)
        live, tc_del = do_delete(cfg, s)
        dead = 100 - live * 100 // s["total"]
        s.update(live=live, tail_after_insert=tc_ins, tail_after_delete=tc_del, dead=dead)
        print(f"[{db}] MANY-SMALL-WAND tag=1 tail chunks: after_insert={tc_ins}, after_delete={tc_del}; "
              f"live={live} dead={dead}% ; base still empty -> expect MERGE (fold)\n", flush=True)
        setups[idx] = s
        earliest = s["created"] if earliest is None else min(earliest, s["created"])

    index_names = set(setups)
    fire_after = earliest + CADENCE_SECONDS
    print(f"reindex eligible ~{time.strftime('%H:%M:%S', time.localtime(fire_after))}; polling log ...\n", flush=True)

    deadline = time.time() + args.timeout
    seen = {}
    while time.time() < deadline:
        dec, tails = scan_log(args.log, index_names)
        for idx, (dead, d) in dec.items():
            if idx not in seen:
                seen[idx] = (dead, d)
                print(f"[{time.strftime('%H:%M:%S')}] {idx}: idxcron decided {d} "
                      f"(dead={dead}%, tail chunks at fire={tails.get(idx,'?')})", flush=True)
        if len(seen) == len(index_names):
            break
        left = int(fire_after - time.time())
        print(f"[{time.strftime('%H:%M:%S')}] waiting... eligible in ~{max(0,left)}s "
              f"timeout {int(deadline-time.time())}s {tails}", flush=True)
        time.sleep(20)

    # post-fold verification
    print("\n==================== RESULT (CDC-only / empty-base) ====================")
    ok = True
    for idx, s in setups.items():
        conn = connect(cfg, s["db"])
        with conn.cursor() as cur:
            bn = base_nrow(cur, s["db"], s["meta"])
            tc = tail_chunks(cur, s["db"], s["storage"])
            cur.execute("SELECT id FROM t WHERE bm25(body) against('apple') LIMIT 5")
            ids = [r[0] for r in cur.fetchall()]
            mod = 5 if s["delete_pct"] == 20 else 2  # deleted ids: id % mod == 0
            bad = [i for i in ids if i % mod == 0]
        conn.close()
        dead, dec = seen.get(idx, (None, "NONE"))
        exp = "MERGE"  # empty base -> always fold
        good = dec == exp and not bad
        ok &= good
        print(f"  {idx}: decision={dec} (expected {exp}); dead={s['dead']}%  "
              f"tail: ins={s['tail_after_insert']} del={s['tail_after_delete']} now={tc}  "
              f"base_nrow={bn} (was 0)  live={s['live']}  deleted_in_result={bad}  "
              f"{'PASS' if good else 'FAIL'}")
    print("========================================================================")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

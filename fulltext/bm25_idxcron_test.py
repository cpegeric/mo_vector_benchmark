#!/usr/bin/env python3
"""
bm25 idxcron auto-compaction test.

Validates the scheduled (idxcron) reindex path for the bm25 ranked-retrieval index:

  Test 1 (MERGE):   load N docs -> CREATE INDEX (auto_update, second=300) -> delete 20%
                    -> dead 20% <= RebuildDeadPct(30) -> idxcron fires an incremental MERGE
  Test 2 (REBUILD): same, delete 50% -> dead 50% > 30 -> idxcron fires a full REBUILD

Requires the server started with:
    MO_IDXCRON_TICK_SEC=60             (cron evaluates every 60s)
    MO_IDXCRON_BM25_TAIL_THRESHOLD=1   (fire once the tail has >=1 chunk; default 1024
                                        would never be reached by a modest delete)

The index DDL carries `auto_update=true second 300` -> 5-min cadence, hour-gate bypassed.
The reindex fires ~5 min after CREATE INDEX (createdAt + interval gate), so this script
sets both tests up first, then polls the server log for the per-index decision line:

    [idxcron][wand] ReindexOption index=<name>: liveRows=.. baseDocs=.. dead=..% -> MERGE|REBUILD

CREATE INDEX is gated behind experimental_bm25_index -> set on connect.
"""
import argparse
import json
import re
import sys
import time

import pymysql

CADENCE_SECONDS = 300  # `second 300` in DDL == 5 min interval

TESTS = [
    # (db, index_name, delete_pred, delete_pct, expected_decision)
    ("idxcron_merge",   "mergeidx",   "id % 5 = 0", 20, "MERGE"),
    ("idxcron_rebuild", "rebuildidx", "id % 2 = 0", 50, "REBUILD"),
]


def connect(cfg, db=None):
    return pymysql.connect(
        host=cfg["host"], port=cfg["port"], user=cfg["user"],
        password=cfg["password"], database=db, autocommit=True, local_infile=True,
        # CREATE INDEX ... USING bm25 is gated behind this experimental flag.
        init_command="SET experimental_bm25_index=1",
    )


def q1(cur, sql):
    cur.execute(sql)
    r = cur.fetchone()
    return r[0] if r else None


def setup_test(cfg, csv_path, db, index_name, delete_pred, delete_pct, cap):
    """Load the corpus, build the bm25 index with a 5-min auto_update cadence, delete a
    fraction of rows. Returns (base_rows, live_rows, created_epoch)."""
    conn = connect(cfg)
    with conn.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS `{db}`")
        cur.execute(f"CREATE DATABASE `{db}`")
        cur.execute(f"USE `{db}`")
        cur.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body TEXT)")
        print(f"[{db}] loading {csv_path} ...", flush=True)
        cur.execute(
            f"LOAD DATA LOCAL INFILE '{csv_path}' INTO TABLE t "
            f"FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body)"
        )
        base_rows = q1(cur, "SELECT COUNT(*) FROM t")
        print(f"[{db}] loaded {base_rows} rows; building bm25 index (auto_update, second=300) ...", flush=True)
        # Synchronous base build from source (all base_rows land in tag=0), then async CDC.
        t0 = time.time()
        cur.execute(
            f"CREATE INDEX {index_name} USING bm25 ON t(body) "
            f"WITH PARSER gojieba max_index_capacity={cap} auto_update=true second 300"
        )
        created_epoch = time.time()
        print(f"[{db}] index built in {created_epoch - t0:.1f}s; deleting {delete_pct}% ({delete_pred}) ...", flush=True)
        cur.execute(f"DELETE FROM t WHERE {delete_pred}")
        live_rows = q1(cur, "SELECT COUNT(*) FROM t")
        dead_pct = 100 - live_rows * 100 // base_rows
        print(f"[{db}] live={live_rows} base={base_rows} dead={dead_pct}% "
              f"-> expect {'REBUILD' if dead_pct > 30 else 'MERGE'}", flush=True)
    conn.close()
    return base_rows, live_rows, created_epoch


REOPT_RE = re.compile(
    r"\[idxcron\]\[wand\] ReindexOption index=(\S+):.*dead=(\d+)%.*-> (\w+)")
UPD_RE = re.compile(r"\[idxcron\]\[wand\] Updatable index=(\S+): tag=1 tail chunks=(\d+)")


def scan_log(log_path, index_names):
    """Return {index_name: (dead_pct, decision)} for any ReindexOption lines seen so far,
    plus the latest Updatable tail-chunk count per index."""
    decisions, tails = {}, {}
    try:
        with open(log_path, "r", errors="ignore") as f:
            for line in f:
                m = REOPT_RE.search(line)
                if m and m.group(1) in index_names:
                    decisions[m.group(1)] = (int(m.group(2)), m.group(3))
                u = UPD_RE.search(line)
                if u and u.group(1) in index_names:
                    tails[u.group(1)] = int(u.group(2))
    except FileNotFoundError:
        pass
    return decisions, tails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="data/ft50k", help="corpus prefix (<data>.csv)")
    ap.add_argument("--log", required=True, help="server stdout log path to scan for idxcron decisions")
    ap.add_argument("--cap", type=int, default=1000000, help="max_index_capacity")
    ap.add_argument("--timeout", type=int, default=540, help="max seconds to wait for both reindexes")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    csv = args.data + ".csv"

    index_names = {t[1] for t in TESTS}
    expected = {t[1]: t[4] for t in TESTS}

    # 1) Set up both tests back-to-back so their 5-min cadence overlaps.
    setups = {}
    earliest_created = None
    for db, idx, pred, pct, _ in TESTS:
        base, live, created = setup_test(cfg, csv, db, idx, pred, pct, args.cap)
        setups[idx] = dict(db=db, base=base, live=live, created=created)
        earliest_created = created if earliest_created is None else min(earliest_created, created)

    fire_after = earliest_created + CADENCE_SECONDS
    print(f"\nboth indexes built; reindex eligible ~{CADENCE_SECONDS}s after createdAt "
          f"(~{time.strftime('%H:%M:%S', time.localtime(fire_after))}). polling log ...\n", flush=True)

    # 2) Poll the server log until both decisions appear or timeout.
    deadline = time.time() + args.timeout
    seen = {}
    while time.time() < deadline:
        decisions, tails = scan_log(args.log, index_names)
        for idx, (dead, dec) in decisions.items():
            if idx not in seen:
                seen[idx] = (dead, dec)
                ok = "OK" if dec == expected[idx] else "MISMATCH"
                print(f"[{time.strftime('%H:%M:%S')}] {idx}: idxcron decided {dec} "
                      f"(dead={dead}%, expected {expected[idx]}) [{ok}]", flush=True)
        if len(seen) == len(index_names):
            break
        remaining = int(deadline - time.time())
        tailstr = " ".join(f"{k}:tail={v}" for k, v in tails.items())
        left = int(fire_after - time.time())
        print(f"[{time.strftime('%H:%M:%S')}] waiting... eligible in ~{max(0,left)}s, "
              f"timeout in {remaining}s  {tailstr}", flush=True)
        time.sleep(20)

    # 3) Report.
    print("\n==================== RESULT ====================")
    all_ok = True
    for idx in index_names:
        exp = expected[idx]
        if idx in seen:
            dead, dec = seen[idx]
            ok = dec == exp
            all_ok &= ok
            print(f"  {idx:11s} live={setups[idx]['live']:>6} base={setups[idx]['base']:>6}  "
                  f"idxcron={dec:8s} expected={exp:8s}  {'PASS' if ok else 'FAIL'}")
        else:
            all_ok = False
            print(f"  {idx:11s} NO DECISION SEEN within {args.timeout}s  FAIL")
    print("================================================")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

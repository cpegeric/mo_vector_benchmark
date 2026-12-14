#!/usr/bin/env python3
"""
Query cases: run the specific queries a MatrixOne change fixes, on the base and the head
build, and judge them like the acceptance suite. Fulltext, vector and hybrid queries all
work: the runner only sends SQL.

A case is a JSON file (see cases/34386_anli.json):
  name, issue, description
  data       {"schema": <SQL file, {db} replaced>, "csv": <.csv or .csv.gz>, "table": ...,
              "rows": <expected row count>, "load": <LOAD DATA options>}
             or {"db": <existing database>} to use data already loaded
  setup      SQL run once after loading (indexes); "settings": SQL run on every connection
  params     JSON file: a list of objects; {key} in a query is replaced by each object's key
  k          rows per query, for recall
  queries    [{"name", "sql"}]: each runs once per params object
  exact_sql  the same query without approximation; its first column is the truth for recall
             (vector). Without it, compare checks that head returns the base's rows (fulltext)
  eligible_sql  optional: returns the ids among {ids} that satisfy the query's filter;
             a returned row outside it is a wrong result
  concurrency  client counts to time, e.g. [1, 8]; warmup: untimed passes first

  python cases/case_bench.py new 12345_my_query        # starter file: cases/12345_my_query.json
  python cases/case_bench.py run cases/34386_anli.json --config ftcfg/ft2.json --note "PR 123 base"
  # switch the MatrixOne build and restart, then run again, then
  python cases/case_bench.py compare <base folder> <head folder>

Results go to results/<UTC time>-<MatrixOne commit>-<case>/ (meta.json, <case>.json.gz,
<case>.log), like fulltext/acceptance.py. compare exits 1 when quality fails: more errors
or empty results, a wrong row, recall below the base by more than recall_tol, or (without
exact_sql) different rows than the base.
"""
import argparse
import datetime
import gzip
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pymysql

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def path_in_repo(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


class Session:
    def __init__(self, config, db=None, settings=()):
        self.cfg = json.load(open(config))
        self.db = db
        self.settings = list(settings)

    def connect(self, db=True):
        c = pymysql.connect(host=self.cfg["host"], port=self.cfg["port"], user=self.cfg["user"],
                            password=self.cfg["password"], database=self.db if db else None,
                            autocommit=True, local_infile=True)
        cur = c.cursor()
        for s in self.settings:
            cur.execute(s)
        return c


def fill(sql, values):
    for key, value in values.items():
        sql = sql.replace("{" + key + "}", str(value))
    return sql


def log(f, msg):
    print(msg, flush=True)
    f.write(msg + "\n")
    f.flush()


# ---------- run ----------

def load(case, sess, logf):
    data = case["data"]
    if "db" in data:
        return data["db"]
    db = case.get("db", "case_" + case["name"])
    cur = sess.connect(db=False).cursor()
    schema = open(path_in_repo(data["schema"])).read().replace("{db}", db)
    for stmt in [s.strip() for s in schema.split(";")]:
        if stmt and not all(line.strip().startswith("--") for line in stmt.splitlines()):
            cur.execute(stmt)
    src = path_in_repo(data["csv"])
    tmp = tempfile.mkdtemp(prefix="case_bench_")
    try:
        csv_path = os.path.join(tmp, "data.csv")
        opener = gzip.open if src.endswith(".gz") else open
        with opener(src, "rb") as a, open(csv_path, "wb") as b:
            shutil.copyfileobj(a, b)
        t0 = time.time()
        cur.execute(f"LOAD DATA INFILE '{csv_path}' INTO TABLE {db}.{data['table']} {data.get('load', '')}")
        cur.execute(f"SELECT COUNT(*) FROM {db}.{data['table']}")
        n = cur.fetchone()[0]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(logf, f"load: {n} rows into {db}.{data['table']} in {time.time() - t0:.1f}s")
    if data.get("rows") and n != data["rows"]:
        raise SystemExit(f"loaded {n} rows, expected {data['rows']}")
    return db


def run_pass(sess, sqls, concurrency):
    """Run every SQL once over `concurrency` connections: (wall_s, [(ms, ids, err)])."""
    local = threading.local()
    conns, lock = [], threading.Lock()

    def one(sql):
        if not hasattr(local, "cur"):
            c = sess.connect()
            with lock:
                conns.append(c)
            local.cur = c.cursor()
        t = time.perf_counter()
        try:
            local.cur.execute(sql)
            rows = local.cur.fetchall()
            return (time.perf_counter() - t) * 1000, [r[0] for r in rows], None
        except pymysql.MySQLError as e:
            return (time.perf_counter() - t) * 1000, [], str(e)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        res = list(ex.map(one, sqls))
    wall = time.perf_counter() - t0
    for c in conns:
        c.close()
    return wall, res


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, max(0, int(round(p / 100 * len(xs) + 0.5)) - 1))], 2) if xs else None


def recall(got, truth):
    return len(set(got) & set(truth)) / len(truth) if truth else None


def ids_sql(ids):
    return ",".join("'" + str(i).replace("'", "''") + "'" for i in ids) or "NULL"


def cmd_run(args):
    case = json.load(open(args.case))
    sess = Session(args.config)
    cur = sess.connect(db=False).cursor()
    cur.execute("SELECT git_version(), version()")
    commit, version = cur.fetchone()
    started = datetime.datetime.now(datetime.timezone.utc)
    out_dir = args.out or os.path.join(RESULTS, f"{started:%Y%m%d-%H%M%S}-{commit}-{case['name']}")
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, case["name"] + ".log"), "w")
    log(logf, f"results: {out_dir}")

    db = load(case, sess, logf)
    sess.db = db
    sess.settings = case.get("settings", [])
    cur = sess.connect().cursor()
    for stmt in case.get("setup", []):
        t0 = time.time()
        cur.execute(stmt)
        log(logf, f"setup: {stmt[:100]} ({time.time() - t0:.1f}s)")
    cur.execute("SELECT mo_ctl('dn', 'checkpoint', '')")
    time.sleep(args.settle)

    params = json.load(open(path_in_repo(case["params"]))) if case.get("params") else [{}]
    truth = None
    if case.get("exact_sql"):
        t0 = time.time()
        _, res = run_pass(sess, [fill(case["exact_sql"], p) for p in params], 1)
        bad = [e for _, _, e in res if e]
        if bad:
            raise SystemExit(f"exact_sql failed: {bad[0]}")
        truth = [ids for _, ids, _ in res]
        log(logf, f"exact: {len(params)} queries in {time.time() - t0:.1f}s, "
                  f"rows per query {min(map(len, truth))}-{max(map(len, truth))}")

    out = {"meta": {"case": case["name"], "issue": case.get("issue"), "matrixone_commit": commit,
                    "matrixone_version": version, "rows_db": db, "k": case.get("k"),
                    "params": len(params)},
           "truth": truth, "queries": {}}
    for q in case["queries"]:
        sqls = [fill(q["sql"], p) for p in params]
        out["queries"][q["name"]] = {}
        for c in case.get("concurrency", [1]):
            for _ in range(case.get("warmup", 1)):
                run_pass(sess, sqls, c)
            wall, res = run_pass(sess, sqls, c)
            lat = [ms for ms, _, e in res if not e]
            r = {"errors": sum(1 for *_, e in res if e), "empty": sum(1 for _, ids, e in res if not e and not ids),
                 "qps": round(len(lat) / wall, 1) if lat else 0,
                 "p50_ms": pct(lat, 50), "p90_ms": pct(lat, 90), "p99_ms": pct(lat, 99),
                 "per_query": [{"ids": ids, "ms": round(ms, 2), "error": e} for ms, ids, e in res]}
            if r["errors"]:
                r["first_error"] = next(e for *_, e in res if e)
            if truth is not None:
                rs = [recall(ids, t) for (_, ids, e), t in zip(res, truth) if not e]
                rs = [x for x in rs if x is not None]
                r["recall"] = round(statistics.mean(rs), 4) if rs else None
                r["recall_zero"] = sum(1 for x in rs if x == 0)
            if case.get("eligible_sql"):
                wrong = 0
                for p, (_, ids, e) in zip(params, res):
                    if e or not ids:
                        continue
                    cur.execute(fill(case["eligible_sql"], {**p, "ids": ids_sql(ids)}))
                    wrong += len(set(ids) - {row[0] for row in cur.fetchall()})
                r["wrong_rows"] = wrong
            out["queries"][q["name"]][str(c)] = r
            extra = "".join(f" {k}={r[k]}" for k in ("recall", "recall_zero", "wrong_rows") if k in r)
            log(logf, f"[{q['name']}] c={c} n={len(sqls)} err={r['errors']} empty={r['empty']} qps={r['qps']} "
                      f"p50={r['p50_ms']}ms p90={r['p90_ms']}ms p99={r['p99_ms']}ms{extra}")
            if r["errors"]:
                log(logf, f"[{q['name']}] first error: {r['first_error'][:200]}")

    with gzip.open(os.path.join(out_dir, case["name"] + ".json.gz"), "wt") as f:
        json.dump(out, f)
    meta = {**out["meta"], "case_file": os.path.relpath(os.path.abspath(args.case), ROOT),
            "tool_commit": tool_commit(), "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "host": platform.node(), "platform": platform.platform(), "cpus": os.cpu_count(), "note": args.note}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    if not args.keep and "db" not in case["data"]:
        cur.execute(f"DROP DATABASE IF EXISTS `{db}`")
    log(logf, f"run {out_dir}: done")
    return 0


def tool_commit():
    try:
        out = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short=10", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------- compare ----------

def load_result(name):
    d = name if os.path.isdir(name) else os.path.join(RESULTS, name)
    files = [f for f in os.listdir(d) if f.endswith(".json.gz")]
    if len(files) != 1:
        raise SystemExit(f"{d}: expected one <case>.json.gz")
    with gzip.open(os.path.join(d, files[0]), "rt") as f:
        return json.load(f)


def fmt(x):
    return "-" if x is None else f"{x:.1f}"


def cmd_compare(args):
    a, b = load_result(args.base), load_result(args.head)
    print(f"case {a['meta']['case']}: base {a['meta']['matrixone_commit']} -> head {b['meta']['matrixone_commit']}")
    failures, warnings = [], []
    print(f"\n{'query':28s} {'c':>2s} {'qps':>15s} {'p50 ms':>13s} {'p90 ms':>13s} {'recall':>15s}  checks")
    for name, by_c in a["queries"].items():
        for c, ka in by_c.items():
            kb = b["queries"].get(name, {}).get(c)
            if kb is None:
                failures.append(f"{name} c={c}: missing in head")
                continue
            checks = []
            if kb["errors"] > ka["errors"]:
                failures.append(f"{name} c={c}: errors {ka['errors']} -> {kb['errors']}")
            if kb["empty"] > ka["empty"]:
                failures.append(f"{name} c={c}: empty results {ka['empty']} -> {kb['empty']}")
            if kb.get("wrong_rows"):
                failures.append(f"{name} c={c}: {kb['wrong_rows']} returned rows fail the filter")
            ra, rb = ka.get("recall"), kb.get("recall")
            if ra is not None and rb is not None and rb < ra - args.recall_tol:
                failures.append(f"{name} c={c}: recall {ra} -> {rb}")
            if a.get("truth") is None:
                same = sum(1 for x, y in zip(ka["per_query"], kb["per_query"])
                           if not x["error"] and not y["error"] and x["ids"] == y["ids"])
                n = sum(1 for x, y in zip(ka["per_query"], kb["per_query"]) if not x["error"] and not y["error"])
                checks.append(f"same rows {same}/{n}")
                if same < n:
                    failures.append(f"{name} c={c}: rows changed in {n - same} of {n} queries")
            if ka["qps"] and kb["qps"] < ka["qps"] * (1 - args.qps_slower):
                warnings.append(f"{name} c={c}: QPS {ka['qps']} -> {kb['qps']}")
            x, y = ka.get("p50_ms"), kb.get("p50_ms")
            if x and y and y > x * (1 + args.slower) and y - x >= 1.0:
                warnings.append(f"{name} c={c}: p50 {x} -> {y} ms")
            checks.append(f"err {ka['errors']}->{kb['errors']}")
            if "wrong_rows" in kb:
                checks.append(f"wrong rows {kb['wrong_rows']}")
            rec = f"{ra if ra is not None else '-'} -> {rb if rb is not None else '-'}"
            print(f"{name:28s} {c:>2s} {fmt(ka['qps']):>6s} -> {fmt(kb['qps']):>6s} "
                  f"{fmt(ka['p50_ms']):>5s} -> {fmt(kb['p50_ms']):>5s} {fmt(ka['p90_ms']):>5s} -> {fmt(kb['p90_ms']):>5s} "
                  f"{rec:>15s}  {', '.join(checks)}")
    print(f"\nquality: {'FAIL' if failures else 'PASS'}" + "".join(f"\n  - {f}" for f in failures))
    print(f"speed: {'SLOWER' if warnings else 'OK'} (QPS -{args.qps_slower:.0%}, or p50 +{args.slower:.0%} and +1 ms)"
          + "".join(f"\n  - {w}" for w in warnings))
    return 1 if failures else 0


STARTER = {
    "name": "NAME",
    "issue": "https://github.com/matrixorigin/matrixone/issues/NUMBER",
    "description": "What the query does, what was wrong, and what this case checks.",
    "data": {"schema": "anli/schema.sql", "csv": "anli/sample/anli_1000.csv.gz",
             "table": "ca_comprehensive_dataset", "rows": 1000,
             "load": "FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n'"},
    "settings": ["SET experimental_ivf_index = 1"],
    "setup": ["CREATE INDEX idx_vec USING ivfflat ON ca_comprehensive_dataset(question_vector) LISTS = 16 "
              "OP_TYPE 'vector_l2_ops'"],
    "params": "anli/sample/anli_1000.queries.json",
    "k": 30,
    "queries": [{"name": "fixed_query",
                 "sql": "SELECT md5_id FROM ca_comprehensive_dataset "
                        "ORDER BY l2_distance(question_vector, '{vec}') LIMIT 30"}],
    "exact_sql": "SELECT md5_id FROM ca_comprehensive_dataset "
                 "ORDER BY l2_distance(question_vector, '{vec}') LIMIT 30 BY RANK WITH OPTION 'mode=force'",
    "concurrency": [1, 8],
    "warmup": 1,
}


def cmd_new(args):
    path = os.path.join(ROOT, "cases", args.name + ".json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    with open(path, "w") as f:
        json.dump({**STARTER, "name": args.name}, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {path}: edit data, setup, params and queries; for fulltext drop exact_sql "
          f"(compare then requires the base's rows); see cases/README.md")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a case on the current build")
    run.add_argument("case", help="case JSON file")
    run.add_argument("--config", required=True, help="{host,port,user,password} JSON")
    run.add_argument("--note", default="", help="free text stored in meta.json")
    run.add_argument("--out", default=None, help="result folder (default: results/<UTC time>-<commit>-<case>)")
    run.add_argument("--settle", type=int, default=10, help="seconds after the checkpoint before timing")
    run.add_argument("--keep", action="store_true", help="keep the case database")
    new = sub.add_parser("new", help="write a starter case file cases/<name>.json")
    new.add_argument("name", help="case name, e.g. 12345_short_description")
    cmp_ = sub.add_parser("compare", help="compare two runs of a case")
    cmp_.add_argument("base")
    cmp_.add_argument("head")
    cmp_.add_argument("--recall-tol", type=float, default=0.02)
    cmp_.add_argument("--slower", type=float, default=0.10)
    cmp_.add_argument("--qps-slower", type=float, default=0.15)
    args = ap.parse_args()
    return {"run": cmd_run, "new": cmd_new, "compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Query cases: run the specific queries a MatrixOne change fixes, on the base and the head
build, and judge them like the acceptance suite. Fulltext, vector and hybrid queries all
work: the runner only sends SQL. A case uses the keys of cfg/*.json where they mean the
same thing (database, table, index, env, dataset).

  python cases/case_bench.py new 12345_my_query        # starter file: cases/local/12345_my_query.json
  python cases/case_bench.py run cases/34386_anli.json --config ftcfg/ft2.json --note "PR 123 base"
  # switch the MatrixOne build and restart (scripts/cluster.sh), run again, then
  python cases/case_bench.py compare <base folder> <head folder>
  python cases/case_bench.py report <folder>           # one run: variants side by side

Case file keys:
  name, issue, description
  config      optional cfg/*.json to inherit database, table, index, env, dataset from (a
              table run_wiki.py already loaded: the case then only adds queries)
  database, table
  data        {"schema": <SQL file, {db} replaced>, "csv": <.csv or .csv.gz>, "rows": <count>,
              "load": <LOAD DATA options>}: the case loads its own table. Without it the
              database must already exist and indexes are not built
  index       one cfg-style index object or a list (built with run_vector_test's
              build_create_index_sql; "column" names the vector column)
  setup       extra SQL after loading (for example a fulltext index)
  env         session variables, {"name": value}, set on every connection
  variants    {"name": {env overrides}}: the same queries under each, for an A/B in one run
  params      a JSON file (a list of objects; {key} in a query takes each object's value;
              an object's "truth" list is its exact answer), or {"query_fbin", "groundtruth_ibin",
              "id_offset", "count"} (or "dataset" to use the dataset's) for wiki-style vectors:
              {vec} is the query vector, truth the ground-truth ids
  k           rows per query, for recall
  queries     [{"name", "sql", "optional", "params", "where"}]: optional queries may fail on a
              build that lacks the syntax (an older base); that is recorded, not failed.
              "params" overrides the case's for this query, "where" keeps the parameter
              objects whose keys equal the given values. Values are escaped for SQL strings
  ready_sql   after setup, rerun until it returns the same result 3 times (an index that
              becomes searchable asynchronously)
  exact_sql   the query without approximation; its first column is the truth for recall.
              Without exact_sql or truth, compare checks that head returns the base's rows
  eligible_sql  returns the ids among {ids} that satisfy the query's filter
  concurrency client counts to time, e.g. [1, 8]; warmup: untimed passes before each timing
  rounds      timing rounds; variant and query order rotate each round (default 1)
  load        {"seconds", "warmup_seconds"}: time each concurrency for a duration with random
              parameters instead of one pass over them

Every variant and query first gets one correctness pass (1 client): recall, wrong rows,
errors, empty results, and the rows for compare. Then the timing rounds.

Results go to <results dir>/<UTC time>-<MatrixOne commit>-<case>/ (meta.json,
<case>.json.gz, <case>.log): --results-dir, else $MO_BENCH_RESULTS, else results/ in the
checkout (ignored by git). Results are not committed to this repository. compare exits 1 when quality fails: more errors or empty results, a wrong row,
recall below the base by more than recall_tol, a query the base ran that head cannot, or
(without exact answers) different rows than the base.
"""
import argparse
import datetime
import gzip
import json
import os
import platform
import random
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
RESULTS = os.environ.get("MO_BENCH_RESULTS") or os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)


def path_in_repo(p, data_root=None):
    if os.path.isabs(p):
        return p
    for base in ([data_root] if data_root else []) + [ROOT]:
        if os.path.exists(os.path.join(base, p)):
            return os.path.join(base, p)
    return os.path.join(data_root or ROOT, p)


def load_case(path):
    case = json.load(open(path))
    if case.get("config"):
        base = json.load(open(path_in_repo(case["config"])))
        for key in ("database", "table", "index", "env", "dataset", "dimension"):
            if key in base and key not in case:
                case[key] = base[key]
    return case


def env_sql(name, value):
    return f"SET {name} = '{value}'" if isinstance(value, str) else f"SET {name} = {value}"


class Session:
    def __init__(self, config):
        self.cfg = json.load(open(config))
        self.db = None
        self.env = {}

    def connect(self, db=True):
        c = pymysql.connect(host=self.cfg["host"], port=self.cfg["port"], user=self.cfg["user"],
                            password=self.cfg["password"], database=self.db if db else None,
                            autocommit=True)
        cur = c.cursor()
        for name, value in self.env.items():
            cur.execute(env_sql(name, value))
        return c


def esc(value):
    if isinstance(value, str):
        return value.replace("\\", "\\\\").replace("'", "''")
    return str(value)


def fill(sql, values, raw=None):
    """Replace {key} with each value, escaped for an SQL string literal; raw values as is."""
    for key, value in values.items():
        if key != "truth" and not isinstance(value, (list, dict)):
            sql = sql.replace("{" + key + "}", esc(value))
    for key, value in (raw or {}).items():
        sql = sql.replace("{" + key + "}", value)
    return sql


class Log:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, msg):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


# ---------- data ----------

def load_data(case, sess, log, data_root):
    data = case.get("data")
    db = case.get("database") or "case_" + case["name"]
    if not data:
        return db, False
    cur = sess.connect(db=False).cursor()
    schema = open(path_in_repo(data["schema"], data_root)).read().replace("{db}", db)
    for stmt in [s.strip() for s in schema.split(";")]:
        if stmt and not all(line.strip().startswith("--") for line in stmt.splitlines()):
            cur.execute(stmt)
    src = path_in_repo(data["csv"], data_root)
    tmp = tempfile.mkdtemp(prefix="case_bench_")
    try:
        csv_path = src
        if src.endswith(".gz"):  # the server reads a plain file; only a compressed one is copied
            csv_path = os.path.join(tmp, "data.csv")
            with gzip.open(src, "rb") as a, open(csv_path, "wb") as b:
                shutil.copyfileobj(a, b)
        t0 = time.time()
        cur.execute(f"LOAD DATA INFILE '{csv_path}' INTO TABLE {db}.{case['table']} {data.get('load', '')}")
        cur.execute(f"SELECT COUNT(*) FROM {db}.{case['table']}")
        n = cur.fetchone()[0]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"load: {n} rows into {db}.{case['table']} in {time.time() - t0:.1f}s")
    if data.get("rows") and n != data["rows"]:
        raise SystemExit(f"loaded {n} rows, expected {data['rows']}")
    return db, True


def build_indexes(case, sess, log):
    from run_vector_test import build_create_index_sql
    cur = sess.connect().cursor()
    index = case.get("index")
    for idx in ([index] if isinstance(index, dict) else index or []):
        stmt = build_create_index_sql(case["table"], idx)
        t0 = time.time()
        cur.execute(stmt)
        log(f"index: {stmt} ({time.time() - t0:.1f}s)")
    for stmt in case.get("setup", []):
        t0 = time.time()
        cur.execute(stmt)
        log(f"setup: {stmt[:120]} ({time.time() - t0:.1f}s)")
    if case.get("ready_sql"):
        t0, last, same = time.time(), None, 0
        while same < 3:
            cur.execute(case["ready_sql"])
            value = cur.fetchall()
            same = same + 1 if value and value == last else 0
            last = value
            if same < 3:
                time.sleep(2)
        log(f"ready: {case['ready_sql'][:80]} = {last[0][0]} after {time.time() - t0:.1f}s")


def read_fbin(path, count=None):
    import numpy as np
    with open(path, "rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
        n = min(int(n), count or int(n))
        return np.fromfile(f, dtype=np.float32, count=n * int(d)).reshape(n, int(d))


def read_ibin(path, count=None):
    import numpy as np
    with open(path, "rb") as f:
        n, k = np.fromfile(f, dtype=np.int32, count=2)
        n = min(int(n), count or int(n))
        return np.fromfile(f, dtype=np.int32, count=n * int(k)).reshape(n, int(k))


def load_params(case, data_root, spec=None, where=None):
    params = _load_params(case, data_root, spec if spec is not None else case.get("params"))
    if where:
        params = [p for p in params if all(p.get(k) == v for k, v in where.items())]
    k = case.get("k", 10)
    return [{"k": k, "table": case.get("table", ""), **p} for p in params]


def _load_params(case, data_root, spec):
    if not spec:
        return [{}]
    if isinstance(spec, str) and spec != "dataset":
        return json.load(open(path_in_repo(spec, data_root)))
    src = case.get("dataset", {}) if spec == "dataset" else spec
    count = (spec.get("count") if isinstance(spec, dict) else None) or case.get("query_count")
    vecs = read_fbin(path_in_repo(src["query_fbin"], data_root), count)
    params = [{"vec": "[" + ",".join(f"{x:.7g}" for x in v) + "]"} for v in vecs]
    if src.get("groundtruth_ibin"):
        k = case.get("k") or 10
        gt = read_ibin(path_in_repo(src["groundtruth_ibin"], data_root), len(params))
        offset = src.get("id_offset", 0)
        for p, row in zip(params, gt):
            p["truth"] = [int(i) + offset for i in row[:k]]
    return params


# ---------- running ----------

def run_pass(sess, sqls, clients):
    """Run every SQL once over `clients` connections: (wall_s, [(ms, ids, err)])."""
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
    with ThreadPoolExecutor(max_workers=clients) as ex:
        res = list(ex.map(one, sqls))
    wall = time.perf_counter() - t0
    for c in conns:
        c.close()
    return wall, res


def run_duration(sess, sqls, clients, seconds, seed):
    """`clients` connections send random SQLs from sqls for `seconds`: (wall_s, [(ms, ids, err)])."""
    deadline = time.perf_counter() + seconds
    out, lock = [], threading.Lock()

    def worker(w):
        rng = random.Random(seed * 1000 + w)
        c = sess.connect()
        cur = c.cursor()
        mine = []
        while time.perf_counter() < deadline:
            sql = rng.choice(sqls)
            t = time.perf_counter()
            try:
                cur.execute(sql)
                rows = cur.fetchall()
                mine.append(((time.perf_counter() - t) * 1000, [r[0] for r in rows], None))
            except pymysql.MySQLError as e:
                mine.append(((time.perf_counter() - t) * 1000, [], str(e)))
        c.close()
        with lock:
            out.extend(mine)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(w,)) for w in range(clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - t0, out


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, max(0, int(round(p / 100 * len(xs) + 0.5)) - 1))], 2) if xs else None


def timing(wall, res):
    lat = [ms for ms, _, e in res if not e]
    r = {"calls": len(res), "errors": sum(1 for *_, e in res if e),
         "empty": sum(1 for _, ids, e in res if not e and not ids),
         "qps": round(len(lat) / wall, 1) if lat else 0,
         "p50_ms": pct(lat, 50), "p90_ms": pct(lat, 90), "p99_ms": pct(lat, 99)}
    if r["errors"]:
        r["first_error"] = next(e for *_, e in res if e)[:300]
    return r


def ids_sql(ids):
    return ",".join("'" + str(i).replace("'", "''") + "'" for i in ids) or "NULL"


def correctness(case, sess, params, truth, res):
    r = timing(1.0, res)
    r.pop("qps")
    r["per_query"] = [{"ids": ids, "ms": round(ms, 2), "error": e} for ms, ids, e in res]
    if truth is not None:
        rs = [len({str(i) for i in ids} & {str(i) for i in t}) / len(t)
              for (_, ids, e), t in zip(res, truth) if not e and t]
        r["recall"] = round(statistics.mean(rs), 4) if rs else None
        r["recall_zero"] = sum(1 for x in rs if x == 0)
    if case.get("eligible_sql"):
        cur = sess.connect().cursor()
        wrong = 0
        for p, (_, ids, e) in zip(params, res):
            if e or not ids:
                continue
            cur.execute(fill(case["eligible_sql"], p, {"ids": ids_sql(ids)}))
            wrong += len(set(ids) - {row[0] for row in cur.fetchall()})
        r["wrong_rows"] = wrong
    return r


def rotate(xs, n):
    n %= max(1, len(xs))
    return xs[n:] + xs[:n]


def cmd_run(args):
    case = load_case(args.case)
    sess = Session(args.config)
    cur = sess.connect(db=False).cursor()
    cur.execute("SELECT git_version(), version()")
    commit, version = cur.fetchone()
    started = datetime.datetime.now(datetime.timezone.utc)
    out_dir = args.out or os.path.join(RESULTS, f"{started:%Y%m%d-%H%M%S}-{commit}-{case['name']}")
    os.makedirs(out_dir, exist_ok=True)
    log = Log(os.path.join(out_dir, case["name"] + ".log"))
    log(f"results: {out_dir}")

    data_root = args.data_root or os.environ.get("WIKI_DATA_ROOT")
    sess.env = dict(case.get("env", {}))
    db, loaded = load_data(case, sess, log, data_root)
    sess.db = db
    if loaded:
        build_indexes(case, sess, log)
        sess.connect().cursor().execute("SELECT mo_ctl('dn', 'checkpoint', '')")
        time.sleep(args.settle)

    params = load_params(case, data_root)
    k = case.get("k", 10)
    qparams = {q["name"]: load_params(case, data_root, q["params"], q.get("where")) if "params" in q
               else load_params(case, data_root, None, q.get("where")) if q.get("where") else params
               for q in case["queries"]}
    truth = [p["truth"] for p in params] if all("truth" in p for p in params) else None
    if case.get("exact_sql"):
        t0 = time.time()
        _, res = run_pass(sess, [fill(case["exact_sql"], p) for p in params], 1)
        bad = [e for _, _, e in res if e]
        if bad:
            raise SystemExit(f"exact_sql failed: {bad[0]}")
        truth = [ids for _, ids, _ in res]
        log(f"exact: {len(params)} queries in {time.time() - t0:.1f}s, "
            f"rows per query {min(map(len, truth))}-{max(map(len, truth))}")

    variants = case.get("variants") or {"default": {}}
    queries = case["queries"]
    out = {"meta": {"case": case["name"], "issue": case.get("issue"), "matrixone_commit": commit,
                    "matrixone_version": version, "database": db, "k": k, "params": len(params),
                    "variants": variants},
           "truth": truth, "correctness": {}, "timing": []}
    unsupported = set()

    for vname, venv in variants.items():
        sess.env = {**case.get("env", {}), **venv}
        for q in queries:
            ps = qparams[q["name"]]
            sqls = [fill(q["sql"], p) for p in ps]
            for _ in range(case.get("warmup", 1)):
                run_pass(sess, sqls, 1)
            _, res = run_pass(sess, sqls, 1)
            r = correctness(case, sess, ps, truth if ps is params else None, res)
            if q.get("optional") and r["errors"] == len(res):
                r["unsupported"] = True
                unsupported.add((vname, q["name"]))
            out["correctness"].setdefault(vname, {})[q["name"]] = r
            extra = "".join(f" {x}={r[x]}" for x in ("recall", "recall_zero", "wrong_rows") if x in r)
            log(f"[{vname}/{q['name']}] correctness n={len(res)} err={r['errors']} empty={r['empty']}"
                f"{extra}{' UNSUPPORTED' if r.get('unsupported') else ''}")
            if r["errors"] and not r.get("unsupported"):
                log(f"[{vname}/{q['name']}] first error: {r['first_error']}")

    load = case.get("load")
    for rnd in range(case.get("rounds", 1)):
        for vname in rotate(list(variants), rnd):
            sess.env = {**case.get("env", {}), **variants[vname]}
            for q in rotate(queries, rnd):
                if (vname, q["name"]) in unsupported:
                    continue
                sqls = [fill(q["sql"], p) for p in qparams[q["name"]]]
                for clients in case.get("concurrency", [1]):
                    if load:
                        run_duration(sess, sqls, clients, load.get("warmup_seconds", 0), rnd)
                        wall, res = run_duration(sess, sqls, clients, load["seconds"], rnd + 1)
                    else:
                        for _ in range(case.get("warmup", 1)):
                            run_pass(sess, sqls, clients)
                        wall, res = run_pass(sess, sqls, clients)
                    r = {"variant": vname, "query": q["name"], "clients": clients, "round": rnd,
                         **timing(wall, res)}
                    out["timing"].append(r)
                    log(f"[{vname}/{q['name']}] r{rnd} c={clients} calls={r['calls']} err={r['errors']} "
                        f"qps={r['qps']} p50={r['p50_ms']}ms p90={r['p90_ms']}ms p99={r['p99_ms']}ms")

    with gzip.open(os.path.join(out_dir, case["name"] + ".json.gz"), "wt") as f:
        json.dump(out, f)
    meta = {**out["meta"], "case_file": os.path.relpath(os.path.abspath(args.case), ROOT),
            "tool_commit": tool_commit(), "started_utc": started.isoformat(timespec="seconds"),
            "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "host": platform.node(), "platform": platform.platform(), "cpus": os.cpu_count(), "note": args.note}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")
    if loaded and not args.keep:
        sess.connect().cursor().execute(f"DROP DATABASE IF EXISTS `{db}`")
    log(f"run {out_dir}: done")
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


# ---------- compare and report ----------

def load_result(name):
    d = name if os.path.isdir(name) else os.path.join(RESULTS, name)
    files = [f for f in os.listdir(d) if f.endswith(".json.gz")]
    if len(files) != 1:
        raise SystemExit(f"{d}: expected one <case>.json.gz")
    with gzip.open(os.path.join(d, files[0]), "rt") as f:
        return json.load(f)


def summary(result):
    """Median timing over rounds per (variant, query, clients)."""
    groups = {}
    for r in result["timing"]:
        groups.setdefault((r["variant"], r["query"], r["clients"]), []).append(r)
    out = {}
    for key, rs in groups.items():
        med = lambda f: statistics.median(x[f] for x in rs) if all(x[f] is not None for x in rs) else None
        out[key] = {"qps": med("qps"), "p50_ms": med("p50_ms"), "p90_ms": med("p90_ms"), "p99_ms": med("p99_ms"),
                    "errors": sum(x["errors"] for x in rs), "rounds": len(rs),
                    "qps_all": [x["qps"] for x in rs]}
    return out


def fmt(x):
    return "-" if x is None else f"{x:.1f}"


def cmd_compare(args):
    a, b = load_result(args.base), load_result(args.head)
    print(f"case {a['meta']['case']}: base {a['meta']['matrixone_commit']} -> head {b['meta']['matrixone_commit']}")
    failures, warnings, notes = [], [], []
    exact = a.get("truth") is not None
    print(f"\n{'variant/query':36s} {'recall':>15s} {'wrong':>6s} {'err':>7s}  rows")
    for vname, by_q in a["correctness"].items():
        for qname, ka in by_q.items():
            kb = b["correctness"].get(vname, {}).get(qname)
            label = f"{vname}/{qname}"
            if kb is None:
                failures.append(f"{label}: missing in head")
                continue
            if ka.get("unsupported"):
                notes.append(f"{label}: unsupported on base" + ("" if kb.get("unsupported") else ", runs on head"))
                continue
            if kb.get("unsupported"):
                failures.append(f"{label}: ran on base, fails on head: {kb.get('first_error', '')[:120]}")
                continue
            if kb["errors"] > ka["errors"]:
                failures.append(f"{label}: errors {ka['errors']} -> {kb['errors']}")
            if kb["empty"] > ka["empty"]:
                failures.append(f"{label}: empty results {ka['empty']} -> {kb['empty']}")
            if kb.get("wrong_rows"):
                failures.append(f"{label}: {kb['wrong_rows']} returned rows fail the filter")
            ra, rb = ka.get("recall"), kb.get("recall")
            if ra is not None and rb is not None and rb < ra - args.recall_tol:
                failures.append(f"{label}: recall {ra} -> {rb}")
            rows = "-"
            if not exact:
                pairs = [(x, y) for x, y in zip(ka["per_query"], kb["per_query"]) if not x["error"] and not y["error"]]
                same = sum(1 for x, y in pairs if x["ids"] == y["ids"])
                rows = f"{same}/{len(pairs)}"
                if same < len(pairs):
                    failures.append(f"{label}: rows changed in {len(pairs) - same} of {len(pairs)} queries")
            rec = f"{ra if ra is not None else '-'} -> {rb if rb is not None else '-'}"
            print(f"{label:36s} {rec:>15s} {kb.get('wrong_rows', '-'):>6} {ka['errors']:>3}->{kb['errors']:<3} {rows}")
    sa, sb = summary(a), summary(b)
    print(f"\n{'variant/query':36s} {'c':>3s} {'qps (median)':>17s} {'p50 ms':>13s} {'p90 ms':>13s}")
    for key, ka in sa.items():
        kb = sb.get(key)
        if kb is None:
            continue
        label = f"{key[0]}/{key[1]}"
        if ka["qps"] and kb["qps"] < ka["qps"] * (1 - args.qps_slower):
            warnings.append(f"{label} c={key[2]}: QPS {ka['qps']} -> {kb['qps']}")
        x, y = ka["p50_ms"], kb["p50_ms"]
        if x and y and y > x * (1 + args.slower) and y - x >= 1.0:
            warnings.append(f"{label} c={key[2]}: p50 {x} -> {y} ms")
        print(f"{label:36s} {key[2]:>3} {fmt(ka['qps']):>7s} -> {fmt(kb['qps']):>7s} "
              f"{fmt(x):>5s} -> {fmt(y):>5s} {fmt(ka['p90_ms']):>5s} -> {fmt(kb['p90_ms']):>5s}")
    for n in notes:
        print(f"note: {n}")
    print(f"\nquality: {'FAIL' if failures else 'PASS'}" + "".join(f"\n  - {f}" for f in failures))
    print(f"speed: {'SLOWER' if warnings else 'OK'} (median over rounds; QPS -{args.qps_slower:.0%}, "
          f"or p50 +{args.slower:.0%} and +1 ms)" + "".join(f"\n  - {w}" for w in warnings))
    return 1 if failures else 0


def cmd_report(args):
    """One run: each variant against the first, per query and client count."""
    r = load_result(args.run)
    s = summary(r)
    variants = list(r["meta"]["variants"])
    print(f"case {r['meta']['case']} on {r['meta']['matrixone_commit']}; variants vs '{variants[0]}', "
          f"median over rounds (each round's QPS in brackets)")
    first = r["correctness"].get(variants[0], {})
    differ = 0
    for vname, by_q in r["correctness"].items():
        for qname, c in by_q.items():
            extra = "".join(f" {x}={c[x]}" for x in ("recall", "wrong_rows") if x in c)
            ref = first.get(qname)
            if vname != variants[0] and ref and not c.get("unsupported") and not ref.get("unsupported"):
                pairs = [(x, y) for x, y in zip(ref["per_query"], c["per_query"]) if not x["error"] and not y["error"]]
                same = sum(1 for x, y in pairs if sorted(map(str, x["ids"])) == sorted(map(str, y["ids"])))
                extra += f" same rows as {variants[0]} {same}/{len(pairs)}"
                differ += len(pairs) - same
            print(f"  {vname}/{qname}: err={c['errors']} empty={c['empty']}{extra}"
                  f"{' UNSUPPORTED' if c.get('unsupported') else ''}")
    for (vname, qname, clients), x in sorted(s.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        base = s.get((variants[0], qname, clients))
        ratio = f" ({x['qps'] / base['qps']:.2f}x)" if base and base["qps"] and vname != variants[0] else ""
        print(f"{qname:24s} c={clients:<3} {vname:12s} qps {fmt(x['qps'])}{ratio} {x['qps_all']} "
              f"p50 {fmt(x['p50_ms'])} p90 {fmt(x['p90_ms'])} p99 {fmt(x['p99_ms'])} ms")
    if differ:
        print(f"\nvariants differ in {differ} queries' rows")
    return 1 if differ else 0


STARTER = {
    "name": "NAME",
    "issue": "https://github.com/matrixorigin/matrixone/issues/NUMBER",
    "description": "What the query does, what was wrong, and what this case checks.",
    "database": "case_NAME",
    "table": "ca_comprehensive_dataset",
    "data": {"schema": "anli/schema.sql", "csv": "anli/sample/anli_1000.csv.gz", "rows": 1000,
             "load": "FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n'"},
    "index": {"name": "idx_vec", "type": "ivfflat", "column": "question_vector", "lists": 16,
              "op_type": "vector_l2_ops"},
    "env": {"experimental_ivf_index": 1, "experimental_fulltext2_index": 1},
    "variants": {"default": {}},
    "params": "anli/sample/anli_1000.queries.json",
    "k": 30,
    "queries": [{"name": "fixed_query",
                 "sql": "SELECT md5_id FROM ca_comprehensive_dataset "
                        "ORDER BY l2_distance(question_vector, '{vec}') LIMIT {k}"}],
    "exact_sql": "SELECT md5_id FROM ca_comprehensive_dataset "
                 "ORDER BY l2_distance(question_vector, '{vec}') LIMIT {k} BY RANK WITH OPTION 'mode=force'",
    "concurrency": [1, 8],
    "warmup": 1,
    "rounds": 3,
}


def cmd_new(args):
    os.makedirs(args.dir, exist_ok=True)
    path = os.path.join(args.dir, args.name + ".json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    starter = json.loads(json.dumps(STARTER).replace("NAME", args.name))
    with open(path, "w") as f:
        json.dump(starter, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {path}: edit data, index, params and queries; for fulltext drop exact_sql "
          f"(compare then requires the base's rows); see cases/README.md")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a case on the current build")
    run.add_argument("case", help="case JSON file")
    run.add_argument("--config", required=True, help="connection: any cfg/*.json or ftcfg/*.json")
    run.add_argument("--data-root", default=None, help="dataset folder for relative dataset paths "
                                                       "(default WIKI_DATA_ROOT, then the repo)")
    run.add_argument("--note", default="", help="free text stored in meta.json")
    run.add_argument("--out", default=None, help="result folder (default: <results dir>/<UTC time>-<commit>-<case>)")
    run.add_argument("--settle", type=int, default=10, help="seconds after the checkpoint before timing")
    run.add_argument("--keep", action="store_true", help="keep the case database")
    new = sub.add_parser("new", help="write a starter case file cases/<name>.json")
    new.add_argument("name", help="case name, e.g. 12345_short_description")
    new.add_argument("--dir", default=os.path.join(ROOT, "cases", "local"),
                     help="folder for the case file (default: cases/local/, ignored by git; "
                          "the cases in cases/ are examples)")
    cmp_ = sub.add_parser("compare", help="compare two runs of a case")
    cmp_.add_argument("base")
    cmp_.add_argument("head")
    cmp_.add_argument("--recall-tol", type=float, default=0.02)
    cmp_.add_argument("--slower", type=float, default=0.10)
    cmp_.add_argument("--qps-slower", type=float, default=0.15)
    rep = sub.add_parser("report", help="one run: variants side by side; exits 1 when their rows differ")
    rep.add_argument("run")
    for p in (run, cmp_, rep):
        p.add_argument("--results-dir", default=None,
                       help="results folder (default: $MO_BENCH_RESULTS, else results/ in the checkout)")
    args = ap.parse_args()
    if getattr(args, "results_dir", None):
        global RESULTS
        RESULTS = args.results_dir
    return {"run": cmd_run, "new": cmd_new, "compare": cmd_compare, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Fulltext acceptance suite: the same fixed cases, settings and query sets on every run,
so two MatrixOne builds can be compared case by case.

The cases are in ftcfg/acceptance.json:
  - pmc 25% (English, default parser) and Chinese Wikipedia (gojieba) on a fulltext2
    index: ft_bench.py all, every query kind (classic fulltext is legacy, not in the suite);
  - Chinese RAG chunks as a hybrid search, a fulltext2 index (gojieba) plus an ivfflat or
    hnsw index: hybrid/hybrid_bench.py all, vector search alone and filtered by MATCH.
--large adds pmc 100%, for changes whose behavior shows only at that size. --gpu adds the
hybrid cases on ivfpq and cagra; run it on a GPU build when a change reaches a GPU path.

  python fulltext/acceptance.py run --config ftcfg/ft2.json
  # switch the MatrixOne build and restart, then run again, then
  python fulltext/acceptance.py compare 20261214-022305-63946d209f 20261215-091530-a1b2c3d4e5

Cluster caches: every case has a "cache" block in ftcfg/acceptance.json with the per-CN
[fileservice.cache] settings (memory-capacity, disk-capacity, index-file-disk-capacity) and the
host memory they need, for a 1-CN and a 2-CN cluster; "cache_rule" says how they are derived.
disk-capacity is for S3/MinIO clusters only: a DISK/DISK-V2 (local fs) cluster reads its data dir
and has no disk cache, so the check skips disk-capacity there.
run prints them for the selected cases. With --cn-metrics (status /metrics URLs: one per CN
process; a launch process serves all its CNs on one) it compares every CN the cluster lists
(show backend servers) with the 1cn or 2cn setting, by the number of CNs, and stops when a
cache is smaller or a CN is on no page, unless --allow-small-cache. List them without running:

  python fulltext/acceptance.py cache [--large] [--gpu]

Each run goes to <results dir>/<UTC time>-<MatrixOne commit>[-<label>]/: meta.json (builds,
host, settings, cases), and per case <case>.json.gz with every query's result plus
<case>.log. The results dir is --results-dir, else $MO_BENCH_RESULTS, else results/ in the
checkout (ignored by git). Results are not committed to this repository: keep them on your
own storage and put the numbers in the PR. compare takes folder names under the results dir
or paths, prints each case's table and verdict and exits 1 when any
case fails on quality.

Corpora (under data_root, default data/):
  pmc25       python fulltext/pmc_corpus.py --download --percent 25 -o data/pmc25
  pmc100      python fulltext/pmc_corpus.py --download --percent 100 -o data/pmc100
  zh_rag      python fulltext/rag_corpus.py --download --src data/zh_rag_src -o data/zh_rag
  wiki_zh_2f  python fulltext/wiki_corpus.py --lang zh -n 200000 -o data/wiki_zh_2f \\
                  --dump zhwiki-...-multistream1.xml-p1p187712.bz2 zhwiki-...-multistream2.xml-p187713p630160.bz2
"""
import argparse
import datetime
import gzip
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

import ft_bench

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("MO_BENCH_RESULTS") or os.path.join(os.path.dirname(HERE), "results")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hybrid"))
import hybrid_bench  # noqa: E402


def load_suite(path):
    with open(path) as f:
        return json.load(f)


def all_cases(suite):
    return suite["cases"] + suite.get("large_cases", []) + suite.get("gpu_cases", [])


def select_cases(suite, large, gpu, names):
    cases = suite["cases"] + (suite.get("large_cases", []) if large else []) + (suite.get("gpu_cases", []) if gpu else [])
    if names:
        want = set(names.split(","))
        cases = [c for c in all_cases(suite) if c["name"] in want]
        missing = want - {c["name"] for c in cases}
        if missing:
            raise SystemExit(f"unknown cases: {sorted(missing)}")
    return cases


def connect(config):
    import pymysql
    cfg = json.load(open(config))
    return pymysql.connect(host=cfg["host"], port=cfg["port"], user=cfg["user"], password=cfg["password"],
                           autocommit=True)


def server_version(config):
    c = connect(config)
    try:
        cur = c.cursor()
        cur.execute("SELECT git_version(), version()")
        commit, version = cur.fetchone()
    finally:
        c.close()
    return commit, version


def tool_commit():
    try:
        out = subprocess.run(["git", "-C", os.path.dirname(HERE), "rev-parse", "--short=10", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", os.path.dirname(HERE), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_meta(out_dir, meta):
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")


def gzip_result(path):
    if os.path.exists(path):
        with open(path, "rb") as src, gzip.open(path + ".gz", "wb", compresslevel=9) as dst:
            shutil.copyfileobj(src, dst)
        os.remove(path)


def load_result(run_dir, case):
    path = os.path.join(run_dir, case + ".json")
    if os.path.exists(path + ".gz"):
        with gzip.open(path + ".gz", "rt") as f:
            return json.load(f)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


_UNITS = {"KB": 1 << 10, "MB": 1 << 20, "GB": 1 << 30, "TB": 1 << 40, "B": 1}


def parse_size(text):
    """MatrixOne's TOML size: binary units, so "4GB" is 4 GiB."""
    t = text.strip().upper().replace("IB", "B")
    for unit in ("KB", "MB", "GB", "TB", "B"):
        if t.endswith(unit):
            return int(float(t[: -len(unit)]) * _UNITS[unit])
    return int(t)


CACHE_KEYS = ("memory-capacity", "disk-capacity", "index-file-disk-capacity")
_COMPONENT = {"memory-capacity": "SHARED-mem", "disk-capacity": "SHARED-disk",
              "index-file-disk-capacity": "SHARED-index-file-disk"}


def print_cache(cases, suite):
    print("cluster caches per CN ([fileservice.cache] of the SHARED file service; rules: cache_rule in the suite):")
    print("  disk: S3/MinIO clusters only; a DISK/DISK-V2 (local fs) cluster has no disk cache")
    print(f"  {'case':28s} {'CNs':4s} {'memory':>8s} {'disk':>8s} {'index-file':>11s} {'host RAM':>9s}")
    for c in cases:
        for mode in ("1cn", "2cn"):
            b = c.get("cache", {}).get(mode)
            if not b:
                print(f"  {c['name']:28s} {mode:4s} (no cache block)")
                continue
            print(f"  {c['name']:28s} {mode:4s} {b['memory-capacity']:>8s} {b['disk-capacity']:>8s} "
                  f"{b['index-file-disk-capacity']:>11s} {b['host_ram']:>9s}")


def read_cn_caches(url):
    """The SHARED caches' capacities on a status /metrics page, per CN: {"<uuid>": {key: bytes}}.
    A launch process serves all its CNs on one page."""
    import urllib.request
    text = urllib.request.urlopen(url.rstrip("/") + ("" if url.rstrip("/").endswith("/metrics") else "/metrics"),
                                  timeout=10).read().decode()
    cns = {}
    for line in text.splitlines():
        if not line.startswith("mo_fs_cache_bytes{") or 'type="cap"' not in line:
            continue
        m = re.search(r'service="CN/([^"]*)"', line)
        if not m:
            continue
        for key, comp in _COMPONENT.items():
            if f'component="{comp}"' in line:
                cns.setdefault(m.group(1), {})[key] = int(float(line.rsplit(" ", 1)[1]))
    return cns


def cluster_cns(config):
    """The UUIDs of the cluster's CNs (show backend servers)."""
    c = connect(config)
    try:
        cur = c.cursor()
        cur.execute("show backend servers")
        return [row[0] for row in cur.fetchall()]
    finally:
        c.close()


def check_cache(cases, urls, cns):
    """Compares every CN of the cluster (cns, by UUID) with the suite's 1cn or 2cn setting, by the
    number of CNs, from the metrics pages at urls. A CN on no page is reported."""
    actual, short = {}, []
    for u in urls:
        try:
            found = read_cn_caches(u)
        except OSError as e:
            short.append(f"{u}: cannot read metrics ({e})")
            continue
        if not found:
            short.append(f"{u}: no CN cache metrics on this page")
        actual.update(found)
    for cn in cns:
        if cn not in actual:
            short.append(f"CN {cn}: on no --cn-metrics page; give its status /metrics URL")
    mode = "2cn" if len(cns) >= 2 else "1cn"
    for cn, caps in actual.items():
        if "disk-capacity" not in caps:
            print(f"cache check: CN {cn} has no disk cache: a local fs (DISK/DISK-V2) cluster; "
                  "disk-capacity is for S3/MinIO clusters only, not checked")
    for c in cases:
        b = c.get("cache", {}).get(mode)
        if not b:
            continue
        for cn, caps in actual.items():
            ok, failed = [], False
            for key in CACHE_KEYS:
                if key == "disk-capacity" and key not in caps:
                    continue
                need, have = parse_size(b[key]), caps.get(key)
                if have is None or have < need:
                    failed = True
                    got = "not reported" if have is None else f"{have / (1 << 30):.1f}GB"
                    short.append(f"{c['name']} {mode}: CN {cn} {key} {got} < {b[key]}"
                                 + (" (S3/MinIO disk cache)" if key == "disk-capacity" else ""))
                else:
                    ok.append(f"{key} {have / (1 << 30):.1f}GB >= {b[key]}")
            if not failed:
                print(f"cache check: {c['name']} {mode}: CN {cn} {', '.join(ok)}: OK")
    return mode, actual, short


def run_dir(name):
    return name if os.path.isdir(name) else os.path.join(RESULTS, name)


def cmd_run(args, suite):
    commit, version = server_version(args.config)
    started = datetime.datetime.now(datetime.timezone.utc)
    name = f"{started:%Y%m%d-%H%M%S}-{commit}" + (f"-{args.label}" if args.label else "")
    out_dir = args.out or os.path.join(RESULTS, name)
    os.makedirs(out_dir, exist_ok=True)
    data_root = args.data_root or suite["data_root"]
    cases = select_cases(suite, args.large, args.gpu, args.cases)
    print_cache(cases, suite)
    cache_mode, cache_actual, short = None, {}, []
    if args.cn_metrics:
        cache_mode, cache_actual, short = check_cache(cases, args.cn_metrics, cluster_cns(args.config))
        for s in short:
            print(f"cache check: {s}")
        if short and not args.allow_small_cache:
            print("stop: the cluster's caches are smaller than the suite's setting for these cases "
                  "(set them, or pass --allow-small-cache for a deliberate cold/eviction run)")
            return 2
    meta = {
        "matrixone_commit": commit, "matrixone_version": version, "tool_commit": tool_commit(),
        "started_utc": started.isoformat(timespec="seconds"), "host": platform.node(),
        "platform": platform.platform(), "cpus": os.cpu_count(), "suite": args.suite,
        "k": suite["k"], "concurrency": suite["concurrency"], "warmup": suite["warmup"],
        "session_settings": args.set, "note": args.note, "cases": {},
        "cache_mode": cache_mode, "cache_actual": cache_actual, "cache_short": short,
        "cache_required": {c["name"]: c.get("cache") for c in cases},
    }
    write_meta(out_dir, meta)
    print(f"results: {out_dir}", flush=True)
    failed = []
    for c in cases:
        data = os.path.join(data_root, c["data"])
        hybrid = c.get("type") == "hybrid"
        if not os.path.exists(data + (".hybrid.csv" if hybrid else ".csv")):
            print(f"[{c['name']}] SKIP: {data}.csv not found (build it first, see --help)", flush=True)
            failed.append(c["name"])
            continue
        common = ["--config", args.config, "--data", data, "--db", f"ftaccept_{c['name']}",
                  "--out", os.path.join(out_dir, c["name"] + ".json"),
                  "-k", str(suite["k"]), "--concurrency", str(suite["concurrency"]), "--warmup", str(suite["warmup"])]
        if hybrid:
            cmd = [sys.executable, os.path.join(os.path.dirname(HERE), "hybrid", "hybrid_bench.py"), "all",
                   *common, "--vindex", c["vindex"]]
            if c.get("lists"):
                cmd += ["--lists", str(c["lists"])]
            for option in c.get("rank_options", []):
                cmd += ["--rank-option", option]
        else:
            cmd = [sys.executable, os.path.join(HERE, "ft_bench.py"), "all", *common,
                   "--index", c["index"], "--exact-check", str(suite["exact_check"])]
        if "parser" in c:
            cmd += ["--parser", c["parser"]]
        if c.get("index_options"):
            cmd += ["--index-options", c["index_options"]]
        for s in args.set:
            cmd += ["--set", s]
        log = os.path.join(out_dir, c["name"] + ".log")
        print(f"[{c['name']}] running, log {log}", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        print(f"[{c['name']}] rc={rc} in {time.time() - t0:.0f}s", flush=True)
        gzip_result(os.path.join(out_dir, c["name"] + ".json"))
        meta["cases"][c["name"]] = {"rc": rc, "seconds": round(time.time() - t0)}
        write_meta(out_dir, meta)
        if rc:
            failed.append(c["name"])
        if not args.keep:
            drop_db(args.config, f"ftaccept_{c['name']}")
    meta["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    write_meta(out_dir, meta)
    print(f"\nrun {out_dir}: {'all cases done' if not failed else 'FAILED: ' + ', '.join(failed)}")
    return 1 if failed else 0


def drop_db(config, db):
    c = connect(config)
    try:
        c.cursor().execute(f"DROP DATABASE IF EXISTS `{db}`")
    finally:
        c.close()


def cmd_compare(args, suite):
    base_dir, head_dir = run_dir(args.base), run_dir(args.head)
    verdicts = []
    for c in select_cases(suite, True, True, args.cases):
        base, head = load_result(base_dir, c["name"]), load_result(head_dir, c["name"])
        if base is None or head is None:
            continue
        print(f"\n===== {c['name']} =====")
        if c.get("type") == "hybrid":
            failures, warnings = hybrid_bench.print_compare(base, head, suite.get("recall_tol", 0.02),
                                                            suite.get("slower", 0.10))
        else:
            failures, warnings = ft_bench.print_compare(base, head, suite.get("slower", 0.10))
        verdicts.append((c["name"], failures, warnings))
    if not verdicts:
        raise SystemExit(f"no case has results in both {base_dir} and {head_dir}")
    print("\n===== summary =====")
    for name, failures, warnings in verdicts:
        print(f"{name:24s} quality {'FAIL' if failures else 'PASS'}   speed {'SLOWER' if warnings else 'OK'}")
    return 1 if any(f for _, f, _ in verdicts) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the suite on the current build")
    run.add_argument("--config", required=True, help="{host,port,user,password} JSON")
    run.add_argument("--label", default=None, help="suffix for the result folder name, e.g. pr34578")
    run.add_argument("--note", default="", help="free text stored in meta.json, e.g. the PR or cache sizes")
    run.add_argument("--out", default=None, help="result folder (default: <results dir>/<UTC time>-<commit>[-<label>])")
    run.add_argument("--large", action="store_true", help="also run the large cases (pmc 100%%)")
    run.add_argument("--gpu", action="store_true",
                     help="also run the GPU cases (ivfpq, cagra); needs a GPU build of MatrixOne")
    run.add_argument("--data-root", default=None, help="corpus folder (default: data_root in the suite)")
    run.add_argument("--set", action="append", default=[], help="session variable name=value")
    run.add_argument("--keep", action="store_true", help="keep each case's database after the run")
    run.add_argument("--cn-metrics", action="append", default=[],
                     help="a status metrics URL, e.g. http://127.0.0.1:7001; one per CN process (a launch "
                          "process serves all its CNs on one). Every CN of the cluster must be on a page; "
                          "the 1cn or 2cn setting follows the number of CNs")
    run.add_argument("--allow-small-cache", action="store_true",
                     help="run although a cache is smaller than the suite's setting (cold/eviction runs)")
    cache = sub.add_parser("cache", help="print the cluster cache settings of the selected cases")
    cache.add_argument("--large", action="store_true", help="include the large cases")
    cache.add_argument("--gpu", action="store_true", help="include the GPU cases")
    cmp_ = sub.add_parser("compare", help="compare two runs")
    cmp_.add_argument("base", help="result folder name under the results dir, or a path")
    cmp_.add_argument("head", help="result folder name under the results dir, or a path")
    for p in (run, cmp_, cache):
        p.add_argument("--suite", default="ftcfg/acceptance.json")
        p.add_argument("--cases", default=None, help="comma-list of case names (default: all)")
        p.add_argument("--results-dir", default=None,
                       help="results folder (default: $MO_BENCH_RESULTS, else results/ in the checkout)")
    args = ap.parse_args()
    if args.results_dir:
        global RESULTS
        RESULTS = args.results_dir
    suite = load_suite(args.suite)
    if args.command == "cache":
        pool = all_cases(suite) + suite.get("reference_cases", [])
        if args.cases:
            want = set(args.cases.split(","))
            shown = [c for c in pool if c["name"] in want]
            if want - {c["name"] for c in shown}:
                raise SystemExit(f"unknown cases: {sorted(want - {c['name'] for c in shown})}")
        else:
            shown = select_cases(suite, args.large, args.gpu, None) + suite.get("reference_cases", [])
        print_cache(shown, suite)
        return 0
    return cmd_run(args, suite) if args.command == "run" else cmd_compare(args, suite)


if __name__ == "__main__":
    sys.exit(main())

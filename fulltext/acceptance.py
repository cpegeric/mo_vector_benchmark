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

  python fulltext/acceptance.py run --config ftcfg/ft2.json --label base
  # switch the MatrixOne build and restart, then
  python fulltext/acceptance.py run --config ftcfg/ft2.json --label head
  python fulltext/acceptance.py compare base head

Results go to runs/fulltext/<label>/<case>.json with a log per case. compare prints
each case's table and verdict and exits 1 when any case fails on quality.

Corpora (under data_root, default data/):
  pmc25       python fulltext/pmc_corpus.py --download --percent 25 -o data/pmc25
  pmc100      python fulltext/pmc_corpus.py --download --percent 100 -o data/pmc100
  zh_rag      python fulltext/rag_corpus.py --download --src data/zh_rag_src -o data/zh_rag
  wiki_zh_2f  python fulltext/wiki_corpus.py --lang zh -n 200000 -o data/wiki_zh_2f \\
                  --dump zhwiki-...-multistream1.xml-p1p187712.bz2 zhwiki-...-multistream2.xml-p187713p630160.bz2
"""
import argparse
import json
import os
import subprocess
import sys
import time

import ft_bench

HERE = os.path.dirname(os.path.abspath(__file__))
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


def cmd_run(args, suite):
    out_dir = os.path.join(args.runs, args.label)
    os.makedirs(out_dir, exist_ok=True)
    data_root = args.data_root or suite["data_root"]
    failed = []
    for c in select_cases(suite, args.large, args.gpu, args.cases):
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
        if rc:
            failed.append(c["name"])
        if not args.keep:
            drop_db(args.config, f"ftaccept_{c['name']}")
    print(f"\nrun {args.label}: {'all cases done' if not failed else 'FAILED: ' + ', '.join(failed)}")
    return 1 if failed else 0


def drop_db(config, db):
    import pymysql
    cfg = json.load(open(config))
    c = pymysql.connect(host=cfg["host"], port=cfg["port"], user=cfg["user"], password=cfg["password"],
                        autocommit=True)
    c.cursor().execute(f"DROP DATABASE IF EXISTS `{db}`")
    c.close()


def cmd_compare(args, suite):
    base_dir, head_dir = os.path.join(args.runs, args.base), os.path.join(args.runs, args.head)
    verdicts = []
    for c in select_cases(suite, True, True, args.cases):
        a, b = os.path.join(base_dir, c["name"] + ".json"), os.path.join(head_dir, c["name"] + ".json")
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        print(f"\n===== {c['name']} =====")
        base, head = json.load(open(a)), json.load(open(b))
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
    run.add_argument("--label", required=True, help="result folder name, e.g. base or head")
    run.add_argument("--large", action="store_true", help="also run the large cases (pmc 100%%)")
    run.add_argument("--gpu", action="store_true",
                     help="also run the GPU cases (ivfpq, cagra); needs a GPU build of MatrixOne")
    run.add_argument("--data-root", default=None, help="corpus folder (default: data_root in the suite)")
    run.add_argument("--set", action="append", default=[], help="session variable name=value")
    run.add_argument("--keep", action="store_true", help="keep each case's database after the run")
    cmp_ = sub.add_parser("compare", help="compare two runs")
    cmp_.add_argument("base")
    cmp_.add_argument("head")
    for p in (run, cmp_):
        p.add_argument("--suite", default="ftcfg/acceptance.json")
        p.add_argument("--runs", default="runs/fulltext", help="results folder")
        p.add_argument("--cases", default=None, help="comma-list of case names (default: all)")
    args = ap.parse_args()
    suite = load_suite(args.suite)
    return cmd_run(args, suite) if args.command == "run" else cmd_compare(args, suite)


if __name__ == "__main__":
    sys.exit(main())

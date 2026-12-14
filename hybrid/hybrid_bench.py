#!/usr/bin/env python3
"""
Hybrid benchmark: vector search filtered by a fulltext MATCH, on one table with a
fulltext2 index on the text (--parser, gojieba by default) and a vector index on the embedding (ivfflat, hnsw, or on a
GPU build ivfpq and cagra).

Data: the Chinese RAG corpus from fulltext/rag_corpus.py (<data>.hybrid.csv, base and
query vectors, held-out queries with their terms).

Commands:
  load      create t(id, body, emb vecf32(D)) and LOAD DATA <data>.hybrid.csv
  index     CREATE FULLTEXT2 INDEX (gojieba) and the vector index (--vindex)
  bench     run the query kinds and write --out
  all       load, index, checkpoint and settle, bench
  compare   compare two bench files (base, head)

Query kinds (--kinds):
  vec        ORDER BY l2_distance(emb, q) LIMIT k
  ft_wide    the same, WHERE MATCH(body) AGAINST('<term>' IN BOOLEAN MODE), with a term
             from the query's own chunk matching --wide-band of the corpus (default 5-20%)
  ft_narrow  the same with a term matching --narrow-band (default 0.2-1%)
  fusion     hybrid retrieval: the BM25 top --fusion-depth (MATCH ... IN BM25 MODE on up
             to 3 terms of the query chunk) and the vector top --fusion-depth, fused by
             reciprocal rank (1 / (60 + rank)), top k, in one SQL statement. The exact
             answer fuses MO's BM25 list with the exact numpy vector list.
  each ft_* kind runs once per --modes value (BY RANK WITH OPTION 'mode=...'): auto, the
  default users get, then pre, iterative and post. iterative_filter is left out (MATCH is
  not an INCLUDE column) and so is force (the exact answer is computed with numpy).

Relevance: when the queries carry their relevant documents (fulltext/rag12k_corpus.py), the
vec and fusion kinds also report recall@k and MRR of the relevant passage.

Exact answers: the vectors are L2-normalized, so l2_distance order is computed with numpy.
For a filtered query the filter's rows come from MATCH itself (fulltext matching is exact),
and the exact top-k is the nearest k of those rows. Reported per kind:
  recall@k      against the exact (filtered) top-k
  ineligible    returned rows outside the MATCH set; a wrong result, must be 0
  short         queries returning fewer than min(k, matching rows)
  QPS, p50, p90

  python hybrid/hybrid_bench.py --config ftcfg/ft2.json --data data/zh_rag --vindex ivfflat \\
      --out runs/hybrid_base.json all
"""
import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pymysql


def esc(s):
    return s.replace("\\", "\\\\").replace("'", "''")


def connect(cfg, db=None, settings=()):
    c = pymysql.connect(host=cfg["host"], port=cfg["port"], user=cfg["user"], password=cfg["password"],
                        autocommit=True, local_infile=True, read_timeout=3600)
    cur = c.cursor()
    for s in ("experimental_fulltext2_index=1", "experimental_ivf_index=1", "experimental_hnsw_index=1",
              "experimental_cagra_index=1", "experimental_ivfpq_index=1", *settings):
        name, _, value = s.partition("=")
        cur.execute(f"SET {name}={value}")
    if db:
        cur.execute(f"USE `{db}`")
    return c


def q1(cur, sql):
    cur.execute(sql)
    r = cur.fetchone()
    return r[0] if r else None


def vindex_ddl(args):
    if args.vindex == "cagra":
        return (f"CREATE INDEX vi USING cagra ON t(emb) INTERMEDIATE_GRAPH_DEGREE={args.cagra_igd} "
                f"GRAPH_DEGREE={args.cagra_gd} ITOPK_SIZE={args.cagra_itopk} OP_TYPE 'vector_l2_ops'")
    if args.vindex == "ivfpq":
        return (f"CREATE INDEX vi USING ivfpq ON t(emb) LISTS {args.lists} BITS_PER_CODE 8 "
                f"M {args.ivfpq_m} OP_TYPE 'vector_l2_ops'")
    if args.vindex == "hnsw":
        return (f"CREATE INDEX vi USING hnsw ON t(emb) M {args.hnsw_m} EF_CONSTRUCTION {args.hnsw_efc} "
                f"EF_SEARCH {args.hnsw_efs} OP_TYPE 'vector_l2_ops'")
    return f"CREATE INDEX vi USING ivfflat ON t(emb) LISTS = {args.lists} OP_TYPE 'vector_l2_ops'"


def cmd_load(args, cfg):
    dim = np.load(args.data + ".query.npy", mmap_mode="r").shape[1]
    cur = connect(cfg).cursor()
    cur.execute(f"DROP DATABASE IF EXISTS `{args.db}`")
    cur.execute(f"CREATE DATABASE `{args.db}`")
    cur.execute(f"USE `{args.db}`")
    cur.execute(f"CREATE TABLE t (id BIGINT PRIMARY KEY, body TEXT, emb VECF32({dim}))")
    csv = args.data + ".hybrid.csv"
    t0 = time.time()
    cur.execute(f"LOAD DATA LOCAL INFILE '{csv}' INTO TABLE t "
                "FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body, emb)")
    n = q1(cur, "SELECT COUNT(*) FROM t")
    with open(csv, "rb") as f:
        lines = sum(1 for _ in f)
    print(f"load: {n} rows ({lines} lines) in {time.time() - t0:.1f}s", flush=True)
    if n != lines:
        raise SystemExit(f"load: {lines - n} CSV lines were not loaded")
    return {"rows": n, "load_s": round(time.time() - t0, 1)}


def cmd_index(args, cfg):
    cur = connect(cfg, args.db).cursor()
    out = {}
    ft_ddl = "CREATE FULLTEXT2 INDEX ft ON t(body)" + (f" WITH PARSER {args.parser}" if args.parser else "")
    for name, ddl in (("fulltext", ft_ddl),
                      ("vector", vindex_ddl(args))):
        t0 = time.time()
        cur.execute(ddl)
        out[f"{name}_create_s"] = round(time.time() - t0, 1)
        out[f"{name}_ddl"] = ddl
        print(f"index: {ddl} in {out[f'{name}_create_s']}s", flush=True)
    return out


def pick_term(terms, lo, hi):
    for t in terms:
        if lo <= t["df"] <= hi:
            return t["term"]
    return None


def fusion_terms(terms, lo, hi, n=3):
    """Up to n terms of the query chunk inside [lo, hi] rows, rarest first."""
    inside = sorted((t for t in terms if lo <= t["df"] <= hi), key=lambda t: t["df"])
    return " ".join(t["term"] for t in inside[:n]) or None


def build_workload(args, cur, kind, hq, ids, rows):
    """[(term or query text, query_index, match_set or None)] for one kind."""
    if kind == "vec":
        return [(None, i, None) for i in range(len(hq))]
    if kind == "fusion":
        lo, hi = args.fusion_band
        out = []
        for i, q in enumerate(hq):
            text = fusion_terms(q["terms"], lo * rows, hi * rows)
            if text:
                out.append((text, i, None))
            if len(out) >= args.queries:
                break
        return out
    lo, hi = args.wide_band if kind == "ft_wide" else args.narrow_band
    out = []
    for i, q in enumerate(hq):
        term = pick_term(q["terms"], lo * rows, hi * rows)
        if term is None:
            continue
        cur.execute(f"SELECT id FROM t WHERE MATCH(body) AGAINST('{esc(term)}' IN BOOLEAN MODE)")
        out.append((term, i, {r[0] for r in cur.fetchall()}))
        if len(out) >= args.queries:
            break
    return out


def fusion_sql(text, qv, k, depth, rrf_k):
    """BM25 top `depth` and vector top `depth`, fused by reciprocal rank (1 / (rrf_k + rank)),
    top k. Ties rank by id so the SQL and the exact answer agree."""
    m = f"MATCH(body) AGAINST('{esc(text)}' IN BM25 MODE)"
    v = vec_literal(qv)
    return (
        f"SELECT id, SUM(rrf) AS s FROM ("
        f"SELECT id, 1.0 / ({rrf_k} + ROW_NUMBER() OVER (ORDER BY score DESC, id)) AS rrf FROM ("
        f"SELECT id, {m} AS score FROM t WHERE {m} ORDER BY score DESC LIMIT {depth}) f "
        f"UNION ALL "
        f"SELECT id, 1.0 / ({rrf_k} + ROW_NUMBER() OVER (ORDER BY d, id)) AS rrf FROM ("
        f"SELECT id, l2_distance(emb, '{v}') AS d FROM t ORDER BY d LIMIT {depth}) g"
        f") x GROUP BY id ORDER BY s DESC, id LIMIT {k}")


def fusion_gt(cur, base, ids, text, qv, k, depth, rrf_k):
    """The exact fused top k: MO's BM25 list (fulltext2 scoring is deterministic) and the
    exact vector top `depth` from numpy, fused the same way as fusion_sql."""
    m = f"MATCH(body) AGAINST('{esc(text)}' IN BM25 MODE)"
    cur.execute(f"SELECT id, {m} AS score FROM t WHERE {m} ORDER BY score DESC LIMIT {depth}")
    bm = sorted(((float(sc), int(i)) for i, sc in cur.fetchall()), key=lambda x: (-x[0], x[1]))
    d = ((base - qv) ** 2).sum(axis=1)
    top = np.argpartition(d, depth)[:depth]
    vec = sorted(((float(d[j]), int(ids[j])) for j in top), key=lambda x: (x[0], x[1]))
    score = {}
    for rank, (_, i) in enumerate(bm, 1):
        score[i] = score.get(i, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (_, i) in enumerate(vec, 1):
        score[i] = score.get(i, 0.0) + 1.0 / (rrf_k + rank)
    return [i for i, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:k]]


def exact_topk(base, ids, qv, k, allowed=None):
    if allowed is not None:
        mask = np.isin(ids, np.fromiter(allowed, dtype=np.int64))
        b, bid = base[mask], ids[mask]
    else:
        b, bid = base, ids
    if len(bid) == 0:
        return []
    d = ((b - qv) ** 2).sum(axis=1)
    top = np.argpartition(d, min(k, len(d) - 1))[:k] if len(d) > k else np.arange(len(d))
    return [int(x) for x in bid[top[np.argsort(d[top])]]]


def vec_literal(v):
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def run_pass(cfg, db, settings, sqls, concurrency):
    local, conns, lock = threading.local(), [], threading.Lock()

    def one(sql):
        if not hasattr(local, "cur"):
            c = connect(cfg, db, settings)
            with lock:
                conns.append(c)
            local.cur = c.cursor()
        t = time.perf_counter()
        try:
            local.cur.execute(sql)
            return (time.perf_counter() - t) * 1000, [r[0] for r in local.cur.fetchall()], None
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
    return xs[min(len(xs) - 1, max(0, int(round(p / 100 * len(xs) + 0.5)) - 1))] if xs else None


def cmd_bench(args, cfg, meta):
    hq = json.load(open(args.data + ".hq.json", encoding="utf-8"))[:args.queries_max]
    qvecs = np.load(args.data + ".query.npy")[:len(hq)]
    base = np.load(args.data + ".base.npy")
    ids = np.load(args.data + ".base_ids.npy")
    cur = connect(cfg, args.db).cursor()
    rows = q1(cur, "SELECT COUNT(*) FROM t")
    meta.update(git_version=q1(cur, "SELECT git_version()"), rows=rows, vindex=vindex_ddl(args), k=args.k,
                concurrency=args.concurrency, settings=args.set, rank_options=args.rank_option, data=args.data)
    out = {"meta": meta, "kinds": {}}
    opts = ",".join(f"'{o}'" for o in args.rank_option)
    for kind in args.kinds.split(","):
        work = build_workload(args, cur, kind, hq, ids, rows)
        if kind == "fusion":
            gts = [fusion_gt(cur, base, ids, text, qvecs[i], args.k, args.fusion_depth, args.rrf_k)
                   for text, i, _ in work]
        else:
            gts = [exact_topk(base, ids, qvecs[i], args.k, allowed) for _, i, allowed in work]
        modes = [None] if kind in ("vec", "fusion") else args.modes.split(",")
        for mode in modes:
            name = kind if mode is None else f"{kind}_{mode}"
            option = ",".join(x for x in ([f"'mode={mode}'"] if mode else []) + ([opts] if opts else []))
            suffix = f" BY RANK WITH OPTION {option}" if option else ""
            sqls = []
            for term, i, _ in work:
                if kind == "fusion":
                    sqls.append(fusion_sql(term, qvecs[i], args.k, args.fusion_depth, args.rrf_k))
                    continue
                where = f" WHERE MATCH(body) AGAINST('{esc(term)}' IN BOOLEAN MODE)" if term else ""
                sqls.append(f"SELECT id FROM t{where} ORDER BY l2_distance(emb, '{vec_literal(qvecs[i])}') "
                            f"LIMIT {args.k}{suffix}")
            for _ in range(args.warmup):
                run_pass(cfg, args.db, args.set, sqls, args.concurrency)
            wall, res = run_pass(cfg, args.db, args.set, sqls, args.concurrency)
            recalls, inelig, short, per = [], 0, 0, []
            rel_hits, rel_rr = [], []
            for (term, i, allowed), gt, (ms, got, err) in zip(work, gts, res):
                bad = sum(1 for x in got if allowed is not None and x not in allowed)
                if not err:
                    inelig += bad
                    want = min(args.k, len(allowed) if allowed is not None else
                               len(gt) if kind == "fusion" else args.k)
                    short += int(len(got) < want)
                    if gt:
                        recalls.append(len(set(got) & set(gt)) / len(gt))
                    if kind in ("vec", "fusion") and "relevant" in hq[i]:
                        rel = set(hq[i]["relevant"])
                        ranks = [n for n, x in enumerate(got, 1) if x in rel]
                        rel_hits.append(1.0 if ranks else 0.0)
                        rel_rr.append(1.0 / ranks[0] if ranks else 0.0)
                per.append({"query": hq[i]["id"], "term": term, "matches": None if allowed is None else len(allowed),
                            "ids": got, "gt": gt, "ms": round(ms, 2), "ineligible": bad, "error": err})
            lat = [ms for ms, _, e in res if not e]
            errors = [e for _, _, e in res if e]
            r = {"queries": len(sqls), "errors": len(errors), "qps": round(len(lat) / wall, 1) if lat else 0,
                 "p50_ms": pct(lat, 50), "p90_ms": pct(lat, 90),
                 "recall": round(statistics.mean(recalls), 4) if recalls else None,
                 "ineligible": inelig, "short": short, "per_query": per}
            if kind not in ("vec", "fusion"):
                r["median_matches"] = statistics.median(len(a) for _, _, a in work) if work else None
            if errors:
                r["first_error"] = errors[0]
            if rel_hits:
                r["rel_recall"] = round(statistics.mean(rel_hits), 4)
                r["mrr"] = round(statistics.mean(rel_rr), 4)
            out["kinds"][name] = r
            print(f"[{name}] n={len(sqls)} err={len(errors)} qps={r['qps']} p50={fmt(r['p50_ms'])} "
                  f"p90={fmt(r['p90_ms'])} recall@{args.k}={r['recall']} ineligible={inelig} short={short}"
                  + (f" median_matches={r['median_matches']}" if "median_matches" in r else "")
                  + (f" recall@{args.k}(relevant)={r['rel_recall']} mrr={r['mrr']}" if "rel_recall" in r else ""),
                  flush=True)
            if errors:
                print(f"[{name}] first error: {errors[0]}", flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


def fmt(x):
    return f"{x:.1f}ms" if x is not None else "-"


def cmd_compare(a_path, b_path, recall_tol, slower):
    failures, _ = print_compare(json.load(open(a_path)), json.load(open(b_path)), recall_tol, slower)
    return 1 if failures else 0


def print_compare(a, b, recall_tol=0.02, slower=0.10):
    """Print the base-versus-head table and verdict. Returns (failures, warnings)."""
    print(f"base {a['meta'].get('git_version')}  {a['meta'].get('vindex')}")
    print(f"head {b['meta'].get('git_version')}  {b['meta'].get('vindex')}")
    for key in ("k", "concurrency", "settings", "rank_options", "data", "rows"):
        if a["meta"].get(key) != b["meta"].get(key):
            print(f"WARNING: {key} differs: {a['meta'].get(key)} vs {b['meta'].get(key)}")
    print(f"\n{'kind':18s} {'qps base':>9s} {'qps head':>9s} {'p50 base':>9s} {'p50 head':>9s} "
          f"{'recall base':>11s} {'recall head':>11s}  checks")
    failures, warnings = [], []
    for kind, ka in a["kinds"].items():
        kb = b["kinds"].get(kind)
        if kb is None:
            failures.append(f"{kind}: missing in head")
            continue
        checks = f"ineligible {ka['ineligible']} -> {kb['ineligible']}, short {ka['short']} -> {kb['short']}, errors {ka['errors']} -> {kb['errors']}"
        if "rel_recall" in ka:
            checks += f", recall(relevant) {ka['rel_recall']} -> {kb.get('rel_recall')}, mrr {ka['mrr']} -> {kb.get('mrr')}"
            if (kb.get("rel_recall") or 0) < ka["rel_recall"] - recall_tol:
                failures.append(f"{kind}: recall of the relevant passage {ka['rel_recall']} -> {kb.get('rel_recall')}")
        print(f"{kind:18s} {ka['qps']:9.1f} {kb['qps']:9.1f} {fmt(ka['p50_ms']):>9s} {fmt(kb['p50_ms']):>9s} "
              f"{str(ka['recall']):>11s} {str(kb['recall']):>11s}  {checks}")
        if kb["ineligible"]:
            failures.append(f"{kind}: {kb['ineligible']} returned rows fail the filter")
        if kb["errors"] > ka["errors"]:
            failures.append(f"{kind}: errors {ka['errors']} -> {kb['errors']}")
        if kb["short"] > ka["short"]:
            failures.append(f"{kind}: short pages {ka['short']} -> {kb['short']}")
        if ka["recall"] is not None and (kb["recall"] or 0) < ka["recall"] - recall_tol:
            failures.append(f"{kind}: recall {ka['recall']} -> {kb['recall']}")
        warnings += speed_warnings(kind, ka, kb, slower)
    print(f"\nquality: {'FAIL' if failures else 'PASS'} (recall tolerance {recall_tol})"
          + "".join(f"\n  - {f}" for f in failures))
    print(f"speed: {'SLOWER' if warnings else 'OK'} (QPS -15%, or p50 +{slower:.0%} and +1 ms)"
          + "".join(f"\n  - {w}" for w in warnings))
    return failures, warnings


def speed_warnings(kind, ka, kb, slower, qps_slower=0.15, min_ms=1.0):
    """Speed regressions beyond run-to-run noise: QPS lower by more than qps_slower, or
    p50 higher by more than `slower` AND by at least min_ms (p90 is too noisy to judge)."""
    out = []
    if ka["qps"] and kb["qps"] < ka["qps"] * (1 - qps_slower):
        out.append(f"{kind}: QPS {ka['qps']} -> {kb['qps']}")
    x, y = ka.get("p50_ms"), kb.get("p50_ms")
    if x and y and y > x * (1 + slower) and y - x >= min_ms:
        out.append(f"{kind}: p50 {fmt(x)} -> {fmt(y)}")
    return out


def band(s):
    lo, hi = (float(x) for x in s.split(","))
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["load", "index", "bench", "all", "compare"])
    ap.add_argument("files", nargs="*", help="compare: base.json head.json")
    ap.add_argument("--config", help="{host,port,user,password} JSON")
    ap.add_argument("--data", help="prefix written by fulltext/rag_corpus.py")
    ap.add_argument("--db", default=None, help="database (default hybrid_<vindex>)")
    ap.add_argument("--parser", default="gojieba",
                    help="fulltext2 WITH PARSER value; empty for the default parser (English)")
    ap.add_argument("--vindex", choices=["ivfflat", "hnsw", "ivfpq", "cagra"], default="ivfflat",
                    help="ivfpq and cagra need a GPU build of MatrixOne")
    ap.add_argument("--lists", type=int, default=256, help="ivfflat / ivfpq lists")
    ap.add_argument("--ivfpq-m", type=int, default=128, help="ivfpq sub-quantizers (must divide the dimension)")
    ap.add_argument("--cagra-igd", type=int, default=128, help="cagra intermediate graph degree")
    ap.add_argument("--cagra-gd", type=int, default=64, help="cagra graph degree")
    ap.add_argument("--cagra-itopk", type=int, default=64, help="cagra itopk size")
    ap.add_argument("--hnsw-m", type=int, default=16)
    ap.add_argument("--hnsw-efc", type=int, default=128)
    ap.add_argument("--hnsw-efs", type=int, default=64)
    ap.add_argument("--kinds", default="vec,ft_wide,ft_narrow,fusion")
    ap.add_argument("--modes", default="auto,pre,iterative,post",
                    help="BY RANK modes for the ft_* kinds, comma-separated")
    ap.add_argument("--rank-option", action="append", default=[], help="extra BY RANK option, e.g. nprobe=16")
    ap.add_argument("--wide-band", type=band, default=(0.05, 0.20), help="share of rows the wide term matches")
    ap.add_argument("--narrow-band", type=band, default=(0.002, 0.01), help="share of rows the narrow term matches")
    ap.add_argument("--fusion-band", type=band, default=(0.001, 0.10),
                    help="share of rows each fusion query term matches")
    ap.add_argument("--fusion-depth", type=int, default=50, help="fusion: BM25 and vector list length")
    ap.add_argument("--rrf-k", type=int, default=60, help="fusion: reciprocal rank constant")
    ap.add_argument("--queries", type=int, default=200, help="queries per filtered or fusion kind")
    ap.add_argument("--queries-max", type=int, default=1000, help="held-out queries read")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--set", action="append", default=[], help="session variable name=value")
    ap.add_argument("--settle", type=int, default=30, help="all: seconds after the checkpoint")
    ap.add_argument("--out", default="hybrid_bench.json")
    ap.add_argument("--recall-tol", type=float, default=0.02, help="compare: allowed recall drop")
    ap.add_argument("--slower", type=float, default=0.10, help="compare: flag QPS worse by this share")
    args = ap.parse_args()

    if args.command == "compare":
        if len(args.files) != 2:
            ap.error("compare needs base.json head.json")
        return cmd_compare(*args.files, args.recall_tol, args.slower)
    if not args.config or not args.data:
        ap.error("--config and --data are required")
    cfg = json.load(open(args.config))
    args.db = args.db or f"hybrid_{args.vindex}"
    meta = {}
    if args.command in ("load", "all"):
        meta.update(cmd_load(args, cfg))
    if args.command in ("index", "all"):
        meta.update(cmd_index(args, cfg))
    if args.command == "all" and args.settle > 0:
        cur = connect(cfg, args.db).cursor()
        cur.execute("SELECT mo_ctl('dn', 'checkpoint', '')")
        cur.fetchall()
        time.sleep(args.settle)
    if args.command in ("bench", "all"):
        cmd_bench(args, cfg, meta)


if __name__ == "__main__":
    sys.exit(main())

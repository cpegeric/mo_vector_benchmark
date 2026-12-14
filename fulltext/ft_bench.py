#!/usr/bin/env python3
"""
Fulltext acceptance benchmark: QPS, latency and result quality of a fulltext or
fulltext2 index on one corpus, saved to a JSON file so two builds can be compared.

Commands:
  load      drop and create the database, create the table, LOAD DATA the corpus CSV
  index     create the index and wait until it answers stable counts (build time)
  bench     run the query kinds, write --out (latency, QPS and the ids of every query)
  all       load, index, checkpoint and settle (--settle), bench
  compare   compare two bench files (base, head): QPS, p50/p90, top-k agreement, phrase checks

Query kinds (--kinds):
  boolean   MATCH(body) AGAINST('<terms>' IN BOOLEAN MODE), ORDER BY score DESC LIMIT k
  bm25      MATCH(body) AGAINST('<terms>' IN BM25 MODE),    ORDER BY score DESC LIMIT k
            (fulltext2 only)
  nl        MATCH(body) AGAINST('<term>'), single-term queries only (a multi-term
            natural-language query is a phrase), ORDER BY score DESC LIMIT k
  relevance MATCH(body) AGAINST('<question words>' IN BM25 MODE), ORDER BY score DESC LIMIT k,
            for each question of <data>.qrels.json (rag12k_corpus.py); reports recall@k
            and MRR of the question's relevant passage (default when the file exists)
  phrase    MATCH(body) AGAINST('"<sentence>"' IN BOOLEAN MODE) for each oracle
            sentence: every match is read (no top-k), so the article the sentence came
            from must be among them; for the first --exact-check sentences the match set
            is also compared with an exact scan (ILIKE, then a whole-word check)
  boolean_ops    IN BOOLEAN MODE with operators, from the multi-term queries in turn:
            '+a +b', '+a -b', '+a b c' (MUST, MUST NOT, MUST plus SHOULD), ORDER BY score
            DESC LIMIT k
  phrase_must    '+"w1 w2 w3" +w_last' IN BOOLEAN MODE from each oracle sentence (a
            required phrase plus a required term; Chinese: '+"<4 chars>" +<next 2>'),
            ORDER BY score DESC LIMIT k
  prefix_phrase  Chinese only: the first 7 characters of each oracle sentence plus '*'
            IN BOOLEAN MODE, a CJK operand whose last word is a prefix. A '*' inside
            quotes is not a prefix in fulltext2 (nor MySQL), so English has no such kind
  stream_nl, stream_sentence, stream_bm25, stream_boolean (fulltext2)
            the no-LIMIT (streaming) search: SELECT COUNT(*), SUM(score) over every
            match of the single-term NL queries, the oracle sentences in NL mode (a
            phrase), and the query terms IN BM25 MODE and IN BOOLEAN MODE; compare
            checks each query's match count and score sum

Terms come from <data>.queries.json, sentences from <data>.oracle.json, documents from
<data>.csv (see corpus_common.py; build them with pmc_corpus.py, wiki_corpus.py or
gen_fulltext_data.py).

  python fulltext/ft_bench.py --config ftcfg/ft2.json --data data/pmc25 --index fulltext2 \\
      --out runs/pmc25_base.json all
  # switch the MatrixOne build, then
  python fulltext/ft_bench.py --config ftcfg/ft2.json --data data/pmc25 --index fulltext2 \\
      --out runs/pmc25_head.json bench
  python fulltext/ft_bench.py compare runs/pmc25_base.json runs/pmc25_head.json
"""
import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pymysql

ALL_KINDS = ["boolean", "bm25", "nl", "phrase", "relevance", "boolean_ops", "phrase_must", "prefix_phrase",
             "stream_nl", "stream_sentence", "stream_bm25", "stream_boolean"]
STREAM_KINDS = ("stream_nl", "stream_sentence", "stream_bm25", "stream_boolean")


def esc(s):
    return s.replace("\\", "\\\\").replace("'", "''")


class Session:
    def __init__(self, args):
        cfg = json.load(open(args.config))
        self.cfg, self.db, self.settings = cfg, args.db, args.set

    def connect(self, use_db=True):
        c = pymysql.connect(host=self.cfg["host"], port=self.cfg["port"], user=self.cfg["user"],
                            password=self.cfg["password"], autocommit=True, local_infile=True,
                            read_timeout=3600)
        cur = c.cursor()
        cur.execute("SET experimental_fulltext2_index=1")
        for s in self.settings:
            name, _, value = s.partition("=")
            cur.execute(f"SET {name}={value}")
        if use_db:
            cur.execute(f"USE `{self.db}`")
        return c


def q1(cur, sql):
    cur.execute(sql)
    r = cur.fetchone()
    return r[0] if r else None


def index_ddl(args):
    kw = "FULLTEXT2" if args.index == "fulltext2" else "FULLTEXT"
    ddl = f"CREATE {kw} INDEX ft ON t(body)"
    if args.parser:
        ddl += f" WITH PARSER {args.parser}"
    if args.index_options:
        ddl += f" {args.index_options}"
    return ddl


# ---------- load / index ----------

def cmd_load(args, sess):
    csv = args.data + ".csv"
    cur = sess.connect(use_db=False).cursor()
    cur.execute(f"DROP DATABASE IF EXISTS `{args.db}`")
    cur.execute(f"CREATE DATABASE `{args.db}`")
    cur.execute(f"USE `{args.db}`")
    cur.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body LONGTEXT)")
    t0 = time.time()
    cur.execute(f"LOAD DATA LOCAL INFILE '{csv}' INTO TABLE t "
                "FIELDS TERMINATED BY ',' ENCLOSED BY '\"' LINES TERMINATED BY '\\n' (id, body)")
    n = q1(cur, "SELECT COUNT(*) FROM t")
    with open(csv, "rb") as f:
        lines = sum(1 for _ in f)
    print(f"load: {n} rows from {csv} ({lines} lines) in {time.time() - t0:.1f}s", flush=True)
    if n != lines:
        raise SystemExit(f"load: {lines - n} CSV lines were not loaded; check the CSV escaping")
    return {"rows": n, "load_s": round(time.time() - t0, 1)}


def cmd_index(args, sess):
    cur = sess.connect().cursor()
    try:
        cur.execute("DROP INDEX ft ON t")
    except pymysql.MySQLError:
        pass
    ddl = index_ddl(args)
    print(f"index: {ddl}", flush=True)
    t0 = time.time()
    cur.execute(ddl)
    create_s = time.time() - t0
    # Wait until the index answers the same nonzero count three times in a row.
    probe = esc(json.load(open(args.data + ".queries.json"))[0]["terms"].split()[0])
    sql = f"SELECT COUNT(*) FROM t WHERE MATCH(body) AGAINST('{probe}' IN BOOLEAN MODE)"
    last, same = None, 0
    while same < 3 and time.time() - t0 < args.index_timeout:
        n = q1(cur, sql)
        same = same + 1 if n and n == last else 0
        last = n
        if same < 3:
            time.sleep(2)
    searchable_s = time.time() - t0
    print(f"index: CREATE {create_s:.1f}s, searchable {searchable_s:.1f}s (probe '{probe}' = {last})", flush=True)
    return {"ddl": ddl, "create_s": round(create_s, 1), "searchable_s": round(searchable_s, 1)}


# ---------- bench ----------

def kind_sql(kind, q, k):
    if kind in STREAM_KINDS:
        mode = {"stream_nl": "", "stream_sentence": "", "stream_bm25": " IN BM25 MODE",
                "stream_boolean": " IN BOOLEAN MODE"}[kind]
        m = f"MATCH(body) AGAINST('{esc(q)}'{mode})"
        return f"SELECT COUNT(*), SUM(score) FROM (SELECT {m} AS score FROM t WHERE {m}) s"
    if kind == "relevance":
        kind = "bm25"
    if kind in ("boolean_ops", "phrase_must", "prefix_phrase"):
        kind = "boolean"
    if kind == "phrase":
        return f"SELECT id FROM t WHERE MATCH(body) AGAINST('\"{esc(q)}\"' IN BOOLEAN MODE)"
    mode = {"boolean": " IN BOOLEAN MODE", "bm25": " IN BM25 MODE", "nl": ""}[kind]
    m = f"MATCH(body) AGAINST('{esc(q)}'{mode})"
    return f"SELECT id, {m} AS score FROM t WHERE {m} ORDER BY score DESC LIMIT {k}"


def workload(kind, args):
    if kind == "relevance":
        return [q["terms"] for q in json.load(open(args.data + ".qrels.json"))]
    if kind in ("phrase", "stream_sentence"):
        return [o["q"] for o in json.load(open(args.data + ".oracle.json"))]
    if kind in ("phrase_must", "prefix_phrase"):
        return [q for q in map(lambda o: operator_query(kind, o["q"]), json.load(open(args.data + ".oracle.json"))) if q]
    qs = json.load(open(args.data + ".queries.json"))
    if kind == "boolean_ops":
        multi = [q["terms"].split() for q in qs if q["nterms"] >= 2]
        shapes = (lambda t: f"+{t[0]} +{t[1]}", lambda t: f"+{t[0]} -{t[1]}", lambda t: f"+{t[0]} " + " ".join(t[1:]))
        return [shapes[i % 3](t) for i, t in enumerate(multi)]
    if kind in ("nl", "stream_nl"):
        qs = [q for q in qs if q["nterms"] == 1]
    return [q["terms"] for q in qs]


def operator_query(kind, sentence):
    """A boolean-mode query with operators built from an oracle sentence's words, or None
    when the sentence is too short. Words keep letters and digits only, so no operator or
    quote leaks in from the text."""
    run = re.match(r"[\u4e00-\u9fff]+", sentence)
    if run:
        run = run.group(0)
        if kind == "phrase_must" and len(run) >= 6:
            return f'+"{run[:4]}" +{run[4:6]}'
        if kind == "prefix_phrase" and len(run) >= 8:
            return run[:7] + "*"
        return None
    words = [w for w in (re.sub(r"[^0-9A-Za-z\u00c0-\uffff]", "", w) for w in sentence.split()) if w]
    if kind == "phrase_must" and len(words) >= 4:
        return f'+"{words[0]} {words[1]} {words[2]}" +{words[-1]}'
    return None


def run_pass(sess, sqls, concurrency):
    """Run every SQL once over `concurrency` connections. Returns (wall_s, [(ms, ids, scores, err)])."""
    local = threading.local()
    conns = []
    lock = threading.Lock()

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
            ms = (time.perf_counter() - t) * 1000
            return ms, [r[0] for r in rows], [float(r[1]) for r in rows] if rows and len(rows[0]) > 1 else None, None
        except pymysql.MySQLError as e:
            return (time.perf_counter() - t) * 1000, [], None, str(e)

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


def cmd_bench(args, sess, meta):
    cur = sess.connect().cursor()
    meta.update(git_version=q1(cur, "SELECT git_version()"), rows=q1(cur, "SELECT COUNT(*) FROM t"),
                index=args.index, ddl=index_ddl(args), data=args.data, k=args.k,
                concurrency=args.concurrency, settings=args.set, warmup=args.warmup)
    out = {"meta": meta, "kinds": {}}
    for kind in args.kinds.split(","):
        qs = workload(kind, args)
        if not qs:
            print(f"[{kind}] no queries", flush=True)
            continue
        sqls = [kind_sql(kind, q, args.k) for q in qs]
        for _ in range(args.warmup):
            run_pass(sess, sqls, args.concurrency)
        wall, res = run_pass(sess, sqls, args.concurrency)
        errors = [e for *_, e in res if e]
        lat = [ms for ms, *_, e in res if not e]
        r = {"queries": len(qs), "errors": len(errors), "qps": round(len(lat) / wall, 1) if lat else 0,
             "p50_ms": pct(lat, 50), "p90_ms": pct(lat, 90),
             "per_query": [{"q": q, "ids": ids, "scores": sc, "ms": round(ms, 2), "error": e}
                           for q, (ms, ids, sc, e) in zip(qs, res)]}
        if errors:
            r["first_error"] = errors[0]
        if kind == "phrase":
            oracle = json.load(open(args.data + ".oracle.json"))
            for pq, o in zip(r["per_query"], oracle):
                pq["source"] = o["ids"]
            r["source_found"] = source_found(r["per_query"])
            r["exact_check"] = exact_check(cur, oracle[:args.exact_check], res)
        elif kind in STREAM_KINDS:
            r["empty"] = sum(1 for _, ids, _, e in res if not e and not ids[0])
            r["matches"] = sum(ids[0] for _, ids, _, e in res if not e)
        else:
            r["empty"] = sum(1 for _, ids, _, e in res if not e and not ids)
        if kind == "relevance":
            qrels = json.load(open(args.data + ".qrels.json"))
            for pq, q in zip(r["per_query"], qrels):
                pq["relevant"] = q["ids"]
            r["rel_recall"], r["mrr"] = relevance(r["per_query"])
        out["kinds"][kind] = r
        extra = (f" source_found={r['source_found']} exact_equal={r['exact_check']['equal']}/{r['exact_check']['checked']}"
                 if kind == "phrase" else f" empty={r['empty']}")
        if kind in STREAM_KINDS:
            extra += f" matches={r['matches']}"
        if kind == "relevance":
            extra += f" recall@{args.k}(relevant)={r['rel_recall']} mrr={r['mrr']}"
        print(f"[{kind}] n={len(qs)} err={len(errors)} qps={r['qps']} p50={fmt(r['p50_ms'])} "
              f"p90={fmt(r['p90_ms'])}{extra}", flush=True)
        if errors:
            print(f"[{kind}] first error: {errors[0]}", flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


def relevance(per_query):
    """Recall@k and MRR of each query's relevant documents (errors excluded)."""
    hits, rr = [], []
    for q in per_query:
        if q["error"]:
            continue
        rel = set(q["relevant"])
        ranks = [i for i, x in enumerate(q["ids"], 1) if x in rel]
        hits.append(1.0 if ranks else 0.0)
        rr.append(1.0 / ranks[0] if ranks else 0.0)
    if not hits:
        return None, None
    return round(statistics.mean(hits), 4), round(statistics.mean(rr), 4)


def source_found(per_query):
    """Share of phrase queries whose match set holds the article the sentence came from."""
    hits = [bool(set(q["source"]) & set(q["ids"])) for q in per_query if not q["error"] and "source" in q]
    return round(sum(hits) / len(hits), 4) if hits else None


def exact_ids(cur, sentence):
    """Documents holding sentence as whole words, case-insensitively, found without the
    index: an ILIKE scan, then a word-boundary check (ILIKE also matches inside words)."""
    cur.execute(f"SELECT id, body FROM t WHERE body ILIKE '%{esc(sentence)}%'")
    rx = re.compile(r"(?<![0-9A-Za-z])" + re.escape(sentence) + r"(?![0-9A-Za-z])", re.I)
    return {i for i, body in cur.fetchall() if rx.search(body)}


def exact_check(cur, oracle, res):
    """Compare each phrase match set with the exact scan (a full table scan per sentence)."""
    checked = equal = 0
    rows = []
    for o, (_, ids, _, e) in zip(oracle, res):
        if e:
            continue
        want = exact_ids(cur, o["q"])
        checked += 1
        equal += int(want == set(ids))
        rows.append({"q": o["q"], "exact": sorted(want), "missing": sorted(want - set(ids)),
                     "extra": sorted(set(ids) - want)})
    return {"checked": checked, "equal": equal, "rows": rows}


def fmt(x):
    return f"{x:.1f}ms" if x is not None else "-"


# ---------- compare ----------

def exact_equal(kind_result):
    """Phrase match sets equal to the exact scan, as 'equal/checked'."""
    got = {q["q"]: set(q["ids"]) for q in kind_result["per_query"] if not q["error"]}
    rows = [r for r in kind_result.get("exact_check", {}).get("rows", []) if r["q"] in got]
    return f"{sum(1 for r in rows if set(r['exact']) == got[r['q']])}/{len(rows)}"


def same_rank_scores(base, head):
    """Whether head ranks like base. At every rank head has the base's score, and within
    each group of equal scores it has the same ids: equal-score ties may reorder, but a
    document that moved past one with a different score does not match. The last group
    (the tie at the k-th result) may hold any document with that score, since documents
    tied beyond the cutoff are equally valid. Without scores the ids must match in order."""
    a, b = base.get("scores"), head.get("scores")
    if a is None or b is None:
        return base["ids"] == head["ids"]
    if len(a) != len(b):
        return False

    def same(x, y):
        return abs(x - y) <= 1e-6 * max(1.0, abs(x))

    if not all(same(x, y) for x, y in zip(a, b)):
        return False
    start = 0
    for end in range(1, len(a) + 1):
        if end < len(a) and same(a[end], a[start]):
            continue
        if end < len(a) and set(base["ids"][start:end]) != set(head["ids"][start:end]):
            return False
        start = end
    return True


def tie_overlap(base, head):
    """Share of the base top-k that head returns, counting a head id outside the base
    top-k as agreeing when its score ties the base's last score (ties have no order)."""
    base_ids = set(base["ids"])
    same = sum(1 for i in head["ids"] if i in base_ids)
    if base.get("scores") and head.get("scores"):
        last = base["scores"][-1]
        same += sum(1 for i, s in zip(head["ids"], head["scores"])
                    if i not in base_ids and abs(s - last) <= 1e-6 * max(1.0, abs(last)))
    return min(1.0, same / len(base["ids"]))


def speed_warnings(kind, ka, kb, slower, qps_slower=0.15, min_ms=1.0):
    """Speed regressions beyond run-to-run noise: QPS lower by more than qps_slower, or
    p50 higher by more than `slower` AND by at least min_ms. p90 is reported but not judged:
    same-build runs varied up to 13% in QPS, 0.4 ms in p50 and 1.6 ms in p90."""
    out = []
    if ka["qps"] and kb["qps"] < ka["qps"] * (1 - qps_slower):
        out.append(f"{kind}: QPS {ka['qps']} -> {kb['qps']}")
    x, y = ka.get("p50_ms"), kb.get("p50_ms")
    if x and y and y > x * (1 + slower) and y - x >= min_ms:
        out.append(f"{kind}: p50 {fmt(x)} -> {fmt(y)}")
    return out


def compare_results(a, b, slower=0.10):
    """Compare two bench results kind by kind. Returns (rows, failures, warnings): rows hold
    the numbers; failures are quality regressions; warnings are speed regressions beyond
    `slower` (a share). fulltext scoring is deterministic, so any change in results,
    ranking or phrase checks is a failure unless the change alters scoring on purpose."""
    rows, failures, warnings, worst = [], [], [], []
    for kind in a["kinds"]:
        if kind not in b["kinds"]:
            failures.append(f"{kind}: missing in head")
            continue
        ka, kb = a["kinds"][kind], b["kinds"][kind]
        r = {"kind": kind, "base": ka, "head": kb}
        if kb["errors"] > ka["errors"]:
            failures.append(f"{kind}: errors {ka['errors']} -> {kb['errors']}")
        if kind == "phrase":
            n = len(ka["per_query"])
            same = sum(1 for x, y in zip(ka["per_query"], kb["per_query"]) if set(x["ids"]) == set(y["ids"]))
            sa, sb = source_found(ka["per_query"]), source_found(kb["per_query"])
            ea, eb = exact_equal(ka), exact_equal(kb)
            r["quality"] = f"source found {sa} -> {sb}, same match set {same}/{n}, exact equal {ea} -> {eb}"
            if (sb or 0) < (sa or 0):
                failures.append(f"phrase: source found {sa} -> {sb}")
            if same < n:
                failures.append(f"phrase: {n - same} of {n} match sets changed")
            if int(eb.split("/")[0]) < int(ea.split("/")[0]):
                failures.append(f"phrase: exact equal {ea} -> {eb}")
        elif kind in STREAM_KINDS:
            n = changed = 0
            for x, y in zip(ka["per_query"], kb["per_query"]):
                if x["error"] or y["error"]:
                    continue
                n += 1
                sa, sb = (x["scores"] or [0])[0] or 0, (y["scores"] or [0])[0] or 0
                if x["ids"] != y["ids"] or abs(sa - sb) > 1e-5 * max(1.0, abs(sa)):
                    changed += 1
                    worst.append((0.0, kind, x["q"]))
            r["quality"] = f"same count and score sum {n - changed}/{n}, matches {ka['matches']} -> {kb['matches']}"
            if changed:
                failures.append(f"{kind}: count or score sum changed in {changed} of {n} queries")
        else:
            ov, ranked = [], 0
            for x, y in zip(ka["per_query"], kb["per_query"]):
                if x["error"] or y["error"] or not x["ids"]:
                    continue
                o = tie_overlap(x, y)
                ov.append(o)
                ranked += same_rank_scores(x, y)
                if o < 1:
                    worst.append((o, kind, x["q"]))
            mean = statistics.mean(ov) if ov else None
            r["quality"] = (f"top-k agreement {mean:.4f}, same ranking {ranked}/{len(ov)}"
                            if mean is not None else "no comparable queries")
            r["quality"] += f", empty {ka['empty']} -> {kb['empty']}"
            if kind == "relevance":
                r["quality"] += f", recall(relevant) {ka.get('rel_recall')} -> {kb.get('rel_recall')}, mrr {ka.get('mrr')} -> {kb.get('mrr')}"
            if mean is not None and mean < 0.999:
                failures.append(f"{kind}: top-k agreement {mean:.4f}")
            if ranked < len(ov):
                failures.append(f"{kind}: ranking changed in {len(ov) - ranked} of {len(ov)} queries")
            if kb["empty"] > ka["empty"]:
                failures.append(f"{kind}: empty results {ka['empty']} -> {kb['empty']}")
        r["quality"] += f", errors {ka['errors']} -> {kb['errors']}"
        warnings += speed_warnings(kind, ka, kb, slower)
        rows.append(r)
    return rows, failures, warnings, sorted(worst)[:10]


def print_compare(a, b, slower=0.10):
    print(f"base {a['meta'].get('git_version')}  rows={a['meta'].get('rows')}  {a['meta'].get('ddl')}")
    print(f"head {b['meta'].get('git_version')}  rows={b['meta'].get('rows')}  {b['meta'].get('ddl')}")
    for key in ("k", "concurrency", "settings", "data", "rows"):
        if a["meta"].get(key) != b["meta"].get(key):
            print(f"WARNING: {key} differs: {a['meta'].get(key)} vs {b['meta'].get(key)}")
    rows, failures, warnings, worst = compare_results(a, b, slower)
    print(f"\n{'kind':15s} {'qps base':>9s} {'qps head':>9s} {'p50 base':>9s} {'p50 head':>9s} "
          f"{'p90 base':>9s} {'p90 head':>9s}  quality")
    for r in rows:
        ka, kb = r["base"], r["head"]
        print(f"{r['kind']:15s} {ka['qps']:9.1f} {kb['qps']:9.1f} {fmt(ka['p50_ms']):>9s} {fmt(kb['p50_ms']):>9s} "
              f"{fmt(ka['p90_ms']):>9s} {fmt(kb['p90_ms']):>9s}  {r['quality']}")
    if worst:
        print("\nlowest top-k agreement:")
        for o, kind, q in worst:
            print(f"  {o:.2f}  [{kind}] {q}")
    print(f"\nquality: {'FAIL' if failures else 'PASS'}" + "".join(f"\n  - {f}" for f in failures))
    print(f"speed: {'SLOWER' if warnings else 'OK'} (QPS -15%, or p50 +{slower:.0%} and +1 ms)"
          + "".join(f"\n  - {w}" for w in warnings))
    return failures, warnings


def cmd_compare(a_path, b_path, slower=0.10):
    failures, _ = print_compare(json.load(open(a_path)), json.load(open(b_path)), slower)
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["load", "index", "bench", "all", "compare"])
    ap.add_argument("files", nargs="*", help="compare: base.json head.json")
    ap.add_argument("--config", help="{host,port,user,password} JSON")
    ap.add_argument("--data", help="corpus prefix (<data>.csv/.queries.json/.oracle.json)")
    ap.add_argument("--db", default=None, help="database (default ftbench_<index>)")
    ap.add_argument("--index", choices=["fulltext", "fulltext2"], default="fulltext2")
    ap.add_argument("--parser", default=None, help="WITH PARSER value (ngram, gojieba, json); default none")
    ap.add_argument("--index-options", default="", help="extra CREATE INDEX text, e.g. 'position_free = true'")
    ap.add_argument("--index-timeout", type=int, default=7200, help="seconds to wait for the index to be searchable")
    ap.add_argument("--kinds", default=None,
                    help=f"comma-list of {ALL_KINDS}; default all for fulltext2, all but bm25 for fulltext")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=1, help="untimed passes before the timed one")
    ap.add_argument("--exact-check", type=int, default=10,
                    help="phrase sentences also checked with an exact scan (one full scan each)")
    ap.add_argument("--set", action="append", default=[], help="session variable name=value (repeatable)")
    ap.add_argument("--out", default="ft_bench.json", help="bench result file")
    ap.add_argument("--settle", type=int, default=30,
                    help="all: seconds to wait after the checkpoint that follows the build (0 skips both)")
    ap.add_argument("--slower", type=float, default=0.10,
                    help="compare: flag QPS or p50 worse by more than this share")
    args = ap.parse_args()

    if args.command == "compare":
        if len(args.files) != 2:
            ap.error("compare needs base.json head.json")
        return cmd_compare(*args.files, slower=args.slower)
    if not args.config or not args.data:
        ap.error("--config and --data are required")
    if args.kinds is None:
        has_qrels = bool(args.data) and os.path.exists(args.data + ".qrels.json")
        args.kinds = ",".join(k for k in ALL_KINDS
                              if (args.index == "fulltext2" or k not in ("bm25", "relevance", *STREAM_KINDS))
                              and (k != "relevance" or has_qrels))
    bad = set(args.kinds.split(",")) - set(ALL_KINDS)
    if bad:
        ap.error(f"unknown kinds {sorted(bad)}")
    args.db = args.db or f"ftbench_{args.index}"
    sess = Session(args)
    meta = {}
    if args.command in ("load", "all"):
        meta.update(cmd_load(args, sess))
    if args.command in ("index", "all"):
        meta.update(cmd_index(args, sess))
    if args.command == "all" and args.settle > 0:
        # Don't time right after a load and a build: checkpoint, then let background work settle.
        cur = sess.connect().cursor()
        cur.execute("SELECT mo_ctl('dn', 'checkpoint', '')")
        cur.fetchall()
        print(f"checkpoint done; settling {args.settle}s", flush=True)
        time.sleep(args.settle)
    if args.command in ("bench", "all"):
        cmd_bench(args, sess, meta)


if __name__ == "__main__":
    sys.exit(main())

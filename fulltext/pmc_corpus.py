#!/usr/bin/env python3
"""
Rally pmc corpus builder for the fulltext benchmarks.

Converts the Rally `pmc` track documents (PubMed Central articles, one JSON object per
line) into the three-file data contract ft_bench.py reads:

  <out>.csv          id,"body"                     one article per line
  <out>.queries.json [{"terms","nterms","kind"}]   df-sampled common/rare term workload
  <out>.oracle.json  [{"q","ids"}]                 real sentences -> the article they came from

Scales (the full track has 574,199 articles):

  --percent 25    the first 143,550 articles   (local default: ~5 GB CSV)
  --percent 100   all 574,199 articles         (~22 GB CSV, ~13 GB fulltext2 index)

The id of an article is its 1-based line number in the source, or its "id" field when
the line has one, so 25% and 100% give the same ids to the same articles.

Source: a local documents.json / documents.json.bz2, or --download to stream the
track file (only the lines kept are downloaded and decompressed):

  python fulltext/pmc_corpus.py --download --percent 25 -o data/pmc25
  python fulltext/pmc_corpus.py --src /path/documents.json.bz2 --percent 100 -o data/pmc100
  python fulltext/ft_bench.py --config ftcfg/ft2.json --data data/pmc25 all
"""
import argparse
import bz2
import json
import os
import random
import sys
import time
import urllib.request

from corpus_common import build_queries, csv_body, csv_line, sentences_of, terms_of, write_contract

PMC_URL = "https://rally-tracks.elastic.co/pmc/documents.json.bz2"
PMC_TOTAL = 574199


def open_source(src, download):
    if download:
        print(f"streaming {PMC_URL} ...", file=sys.stderr)
        return bz2.open(urllib.request.urlopen(PMC_URL), "rt", encoding="utf-8")
    if src.endswith(".bz2"):
        return bz2.open(src, "rt", encoding="utf-8")
    return open(src, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--src", help="local documents.json or documents.json.bz2")
    g.add_argument("--download", action="store_true", help=f"stream {PMC_URL}")
    size = ap.add_mutually_exclusive_group(required=True)
    size.add_argument("--percent", type=float, help="share of the 574,199 articles to keep (25 or 100)")
    size.add_argument("-n", type=int, help="number of articles to keep")
    ap.add_argument("-o", "--out", required=True, help="output prefix")
    ap.add_argument("--needles", type=int, default=200, help="oracle sentences (phrase queries)")
    ap.add_argument("--query-nterms", default="1,2,4,8", help="comma-list of term counts")
    ap.add_argument("--query-per", type=int, default=25, help="queries per (nterms, kind)")
    ap.add_argument("--seed", type=int, default=20260717)
    args = ap.parse_args()

    n = args.n if args.n else int(PMC_TOTAL * args.percent / 100 + 0.5)
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    dfs, pool = {}, []
    kept, empty, seen_docs, cap = 0, 0, 0, args.needles * 5
    t0 = time.time()
    with open_source(args.src, args.download) as src, \
            open(args.out + ".csv", "w", encoding="utf-8", newline="\n") as out:
        for line_no, line in enumerate(src, 1):
            if line_no > n:
                break
            doc = json.loads(line)
            doc_id = int(doc.get("id", line_no))
            body = csv_body(doc.get("body") or "")
            if not body:
                empty += 1
                continue
            out.write(csv_line(doc_id, body))
            kept += 1
            for t in set(terms_of(body, "en")):
                dfs[t] = dfs.get(t, 0) + 1
            sents = sentences_of(body, "en")
            if sents:   # reservoir sample: one candidate per article, over the whole corpus
                seen_docs += 1
                cand = (rng.choice(sents), doc_id)
                if len(pool) < cap:
                    pool.append(cand)
                elif (j := rng.randrange(seen_docs)) < cap:
                    pool[j] = cand
            if kept % 10000 == 0:
                print(f"  {kept}/{n} articles ({kept / max(time.time() - t0, 1e-9):.0f}/s)", file=sys.stderr)

    nterms = [int(x) for x in args.query_nterms.split(",") if x.strip()]
    queries = build_queries(dfs, kept, nterms, args.query_per, rng)
    rng.shuffle(pool)
    seen, oracle = set(), []
    for s, i in pool:
        if s.lower() not in seen:
            seen.add(s.lower())
            oracle.append({"q": s, "ids": [i]})
        if len(oracle) >= args.needles:
            break
    write_contract(args.out, queries, oracle)

    mb = os.path.getsize(args.out + ".csv") / 1e6
    print(f"wrote {kept} articles ({empty} with an empty body skipped) -> {args.out}.csv ({mb:.0f} MB)", file=sys.stderr)
    print(f"wrote {len(queries)} queries, {len(oracle)} oracle sentences", file=sys.stderr)


if __name__ == "__main__":
    main()

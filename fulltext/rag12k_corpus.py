#!/usr/bin/env python3
"""
English RAG corpus with relevance ground truth: neural-bridge/rag-dataset-12000.

12,000 (context, question, answer) rows: the contexts are web passages (Falcon
RefinedWeb), the questions and answers were written by GPT-4 from each context, so
every question has a known relevant passage. Duplicate contexts are merged into one
document; a question's relevant documents are the ids of its context.

Writes, under the prefix -o:

  fulltext (the data contract of corpus_common.py)
    <out>.csv            id,"body"            one passage per document
    <out>.queries.json   df-sampled common/rare terms
    <out>.oracle.json    passage sentences -> the passage they came from
    <out>.qrels.json     [{"qid", "question", "terms", "ids"}]: each question, its
                         query terms (words of 3+ letters), its relevant document ids

  with --embed (sentence-transformers; default BAAI/bge-m3, L2-normalized), for
  hybrid/hybrid_bench.py:
    <out>.hybrid.csv     id,"body","[v1,...]"
    <out>.base.npy       passage vectors, in the order of <out>.base_ids.npy
    <out>.base_ids.npy   document ids, int64
    <out>.hq.json        [{"id", "terms", "relevant"}] per question (terms with corpus df)
    <out>.query.npy      the questions' vectors, in the order of <out>.hq.json

  python fulltext/rag12k_corpus.py --download --src data/rag12k_src -o data/rag12k --embed
"""
import argparse
import json
import os
import random
import sys
import urllib.request

from corpus_common import build_queries, csv_body, csv_line, sentences_of, terms_of, write_contract

HF = "https://huggingface.co/datasets/neural-bridge/rag-dataset-12000/resolve/main/data/"
FILES = ("train-00000-of-00001-9df3a936e1f63191.parquet", "test-00000-of-00001-af2a9f454ad1b8a3.parquet")


def download(src):
    os.makedirs(src, exist_ok=True)
    for name in FILES:
        path = os.path.join(src, name)
        if not os.path.exists(path):
            print(f"downloading {HF}{name} ...", file=sys.stderr)
            urllib.request.urlretrieve(HF + name, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with the two parquet files")
    ap.add_argument("--download", action="store_true", help="fetch the parquet files into --src first")
    ap.add_argument("-o", "--out", required=True, help="output prefix")
    ap.add_argument("--embed", action="store_true", help="also write the vector files (needs sentence-transformers)")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--needles", type=int, default=200)
    ap.add_argument("--query-nterms", default="1,2,4,8")
    ap.add_argument("--query-per", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20260717)
    args = ap.parse_args()

    import pandas as pd
    if args.download:
        download(args.src)
    rows = pd.concat([pd.read_parquet(os.path.join(args.src, f)) for f in FILES], ignore_index=True)
    rng = random.Random(args.seed)

    doc_of, bodies = {}, []          # context text -> doc id; bodies[id - 1]
    qrels = []
    for qi, r in enumerate(rows.itertuples(index=False), 1):
        body = csv_body(r.context if isinstance(r.context, str) else "")
        question = r.question.strip() if isinstance(r.question, str) else ""
        if not body or not question:
            continue
        if body not in doc_of:
            bodies.append(body)
            doc_of[body] = len(bodies)
        qrels.append({"qid": qi, "question": question, "terms": " ".join(terms_of(question, "en")),
                      "ids": [doc_of[body]]})
    qrels = [q for q in qrels if q["terms"]]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    dfs, pool = {}, []
    with open(args.out + ".csv", "w", encoding="utf-8", newline="\n") as f:
        for doc_id, body in enumerate(bodies, 1):
            f.write(csv_line(doc_id, body))
            for t in set(terms_of(body, "en")):
                dfs[t] = dfs.get(t, 0) + 1
            sents = sentences_of(body, "en")
            if sents:
                cand = (rng.choice(sents), doc_id)
                if len(pool) < args.needles * 5:
                    pool.append(cand)
                elif (j := rng.randrange(doc_id)) < args.needles * 5:
                    pool[j] = cand
    with open(args.out + ".qrels.json", "w", encoding="utf-8") as f:
        json.dump(qrels, f, ensure_ascii=False)

    nterms = [int(x) for x in args.query_nterms.split(",") if x.strip()]
    queries = build_queries(dfs, len(bodies), nterms, args.query_per, rng)
    rng.shuffle(pool)
    seen, oracle = set(), []
    for s, i in pool:
        if s.lower() not in seen:
            seen.add(s.lower())
            oracle.append({"q": s, "ids": [i]})
        if len(oracle) >= args.needles:
            break
    write_contract(args.out, queries, oracle)
    print(f"wrote {len(bodies)} passages ({len(rows)} rows), {len(qrels)} questions with relevance, "
          f"{len(queries)} term queries, {len(oracle)} oracle sentences -> {args.out}.*", file=sys.stderr)

    if not args.embed:
        return
    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model)
    print(f"embedding {len(bodies)} passages and {len(qrels)} questions with {args.model} "
          f"on {model.device} ...", file=sys.stderr)
    base = model.encode(bodies, batch_size=args.batch, normalize_embeddings=True,
                        show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    qv = model.encode([q["question"] for q in qrels], batch_size=args.batch, normalize_embeddings=True,
                      show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    np.save(args.out + ".base.npy", base)
    np.save(args.out + ".base_ids.npy", np.arange(1, len(bodies) + 1, dtype=np.int64))
    np.save(args.out + ".query.npy", qv)
    with open(args.out + ".hybrid.csv", "w", encoding="utf-8", newline="\n") as f:
        for doc_id, (body, v) in enumerate(zip(bodies, base), 1):
            f.write(csv_line(doc_id, body)[:-1] + ',"[' + ",".join(f"{x:.7g}" for x in v) + ']"\n')
    hq = []
    for q in qrels:
        terms = sorted({t for t in q["terms"].split() if dfs.get(t)}, key=lambda t: -dfs[t])
        hq.append({"id": q["qid"], "terms": [{"term": t, "df": dfs[t]} for t in terms], "relevant": q["ids"]})
    with open(args.out + ".hq.json", "w", encoding="utf-8") as f:
        json.dump(hq, f, ensure_ascii=False)
    print(f"wrote {base.shape} passage vectors and {qv.shape} question vectors", file=sys.stderr)


if __name__ == "__main__":
    main()

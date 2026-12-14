#!/usr/bin/env python3
"""
Chinese RAG corpus builder: text chunks with their bge-m3 vectors.

Source: the Hugging Face dataset cys123456/Chinese-RAG-Vector-DB, 127,515 Chinese chunks
(about 384 characters, 64 overlapping) in 20 domains, with 1024-D L2-normalized BAAI/bge-m3
embeddings in the same order. --download fetches chunks.jsonl and embeddings.npy.

Some chunks are held out as queries (--queries, default 1000): they are not in the corpus,
like the questions of a RAG workload. An id is the chunk's 1-based line number in
chunks.jsonl.

Writes, under the prefix -o:

  fulltext (the data contract of corpus_common.py, for ft_bench.py and acceptance.py)
    <out>.csv            id,"body"
    <out>.queries.json   df-sampled common/rare jieba terms
    <out>.oracle.json    corpus sentences -> the chunk they came from

  vectors (for hybrid/hybrid_bench.py)
    <out>.hybrid.csv     id,"body","[v1,...,v1024]"
    <out>.base.npy       corpus vectors, float32, in the order of <out>.base_ids.npy
    <out>.base_ids.npy   corpus ids, int64
    <out>.hq.json        [{"id", "terms"}] for each held-out chunk: its id and filter
                         terms (jieba words of the chunk, with corpus df)
    <out>.query.npy      the held-out chunks' vectors, in the order of <out>.hq.json

  python fulltext/rag_corpus.py --download --src data/zh_rag_src -o data/zh_rag
"""
import argparse
import json
import os
import random
import sys
import urllib.request

import numpy as np

from corpus_common import build_queries, csv_body, csv_line, sentences_of, terms_of, write_contract

HF = "https://huggingface.co/datasets/cys123456/Chinese-RAG-Vector-DB/resolve/main/"


def download(src):
    os.makedirs(src, exist_ok=True)
    for name in ("chunks.jsonl", "embeddings.npy"):
        path = os.path.join(src, name)
        if not os.path.exists(path):
            print(f"downloading {HF}{name} ...", file=sys.stderr)
            urllib.request.urlretrieve(HF + name, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with chunks.jsonl and embeddings.npy")
    ap.add_argument("--download", action="store_true", help="fetch the two files into --src first")
    ap.add_argument("-o", "--out", required=True, help="output prefix")
    ap.add_argument("--queries", type=int, default=1000, help="chunks held out as queries")
    ap.add_argument("--needles", type=int, default=200, help="oracle sentences (phrase queries)")
    ap.add_argument("--query-nterms", default="1,2,4,8")
    ap.add_argument("--query-per", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20260717)
    args = ap.parse_args()

    if args.download:
        download(args.src)
    import jieba
    jieba.setLogLevel(60)
    rng = random.Random(args.seed)

    texts = [json.loads(line)["text"] for line in open(os.path.join(args.src, "chunks.jsonl"), encoding="utf-8")]
    vecs = np.load(os.path.join(args.src, "embeddings.npy"), mmap_mode="r")
    if len(texts) != len(vecs):
        raise SystemExit(f"{len(texts)} chunks but {len(vecs)} vectors")
    bodies = [csv_body(t) for t in texts]
    usable = [i for i, b in enumerate(bodies) if b]
    held = set(rng.sample(usable, min(args.queries, len(usable))))
    corpus = [i for i in usable if i not in held]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    dfs, pool = {}, []
    with open(args.out + ".csv", "w", encoding="utf-8", newline="\n") as ft, \
            open(args.out + ".hybrid.csv", "w", encoding="utf-8", newline="\n") as hy:
        for n, i in enumerate(corpus, 1):
            doc_id, body = i + 1, bodies[i]
            line = csv_line(doc_id, body)
            ft.write(line)
            hy.write(line[:-1] + ',"[' + ",".join(f"{x:.7g}" for x in vecs[i]) + ']"\n')
            ws = set(terms_of(body, "zh", jieba))
            for t in ws:
                dfs[t] = dfs.get(t, 0) + 1
            sents = sentences_of(body, "zh")
            if sents:
                cand = (rng.choice(sents), doc_id)
                if len(pool) < args.needles * 5:
                    pool.append(cand)
                elif (j := rng.randrange(n)) < args.needles * 5:
                    pool[j] = cand
            if n % 20000 == 0:
                print(f"  {n}/{len(corpus)} chunks", file=sys.stderr)

    ids = np.array([i + 1 for i in corpus], dtype=np.int64)
    np.save(args.out + ".base_ids.npy", ids)
    np.save(args.out + ".base.npy", np.ascontiguousarray(vecs[corpus], dtype=np.float32))
    held_list = sorted(held)
    np.save(args.out + ".query.npy", np.ascontiguousarray(vecs[held_list], dtype=np.float32))
    hq = []
    for i in held_list:
        terms = sorted({t for t in terms_of(bodies[i], "zh", jieba) if dfs.get(t)}, key=lambda t: -dfs[t])
        hq.append({"id": i + 1, "terms": [{"term": t, "df": dfs[t]} for t in terms]})
    with open(args.out + ".hq.json", "w", encoding="utf-8") as f:
        json.dump(hq, f, ensure_ascii=False)

    nterms = [int(x) for x in args.query_nterms.split(",") if x.strip()]
    queries = build_queries(dfs, len(corpus), nterms, args.query_per, rng)
    rng.shuffle(pool)
    seen, oracle = set(), []
    for s, i in pool:
        if s not in seen:
            seen.add(s)
            oracle.append({"q": s, "ids": [i]})
        if len(oracle) >= args.needles:
            break
    write_contract(args.out, queries, oracle)
    print(f"wrote {len(corpus)} corpus chunks, {len(held_list)} held-out queries, "
          f"{len(queries)} term queries, {len(oracle)} oracle sentences -> {args.out}.*", file=sys.stderr)


if __name__ == "__main__":
    main()

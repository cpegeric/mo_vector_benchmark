#!/usr/bin/env python3
"""
Fulltext benchmark corpus generator (WAND / retrieval index vs. old fulltext).

Builds N documents of ~T tokens each with a REAL Zipfian df skew — which is what
WAND (Block-Max WAND) pruning exploits — by sampling a vocabulary drawn from:

  * jieba.dict.utf8  — Chinese words weighted by their dict frequency
                       (real Chinese term distribution)
  * t8.shakespeare.txt — English tokens weighted by their occurrence count
                       (real English Zipf; also exercises the exact-word path)

Tokens are space-joined so the fulltext parser segments them back to exactly the
generated tokens and the per-row token count is controllable.

GROUND TRUTH: a handful of real 红楼梦 sentences are planted verbatim as known
documents at known ids. Querying with one of those sentences must return its
planted id — that is the "true answer" the benchmark verifies (and the point
where new-vs-old top-K must agree).

Outputs:
  <out>.csv    id,"body"     (LOAD DATA-friendly; no ASCII , or " inside body)
  <out>.oracle.json          [{"q": "<real sentence>", "ids": [planted_id, ...]}]
  <out>.queries.json         matched OR query workload for the bench command:
                             [{"terms": "t1 t2 ...", "nterms": k, "kind": "common|rare"}]

Example:
  python gen_fulltext_data.py -n 1000000 -t 1024 -o data/ft1m
  # smoke:
  python gen_fulltext_data.py -n 2000 -t 256 -o /tmp/ft_smoke
"""
import argparse
import gzip
import json
import os
import re
import sys

import numpy as np

MO = "/Users/eric/github/matrixone"
DEF_JIEBA = f"{MO}/pkg/monlp/tokenizer/dict/jieba.dict.utf8"
DEF_SHAKESPEARE = f"{MO}/pkg/monlp/data/t8.shakespeare.txt"
DEF_HLM = f"{MO}/pkg/monlp/data/红楼梦.txt"

CJK = re.compile(r"^[一-鿿]+$")
EN = re.compile(r"[a-z0-9]+")
# sentence terminators in the ground-truth text
SENT_SPLIT = re.compile(r"[。！？\n]")


def load_jieba(path, vocab_cap):
    """Return (words, weights) for pure-CJK jieba dict entries, weighted by freq."""
    words, weights = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            fields = line.split()
            if len(fields) < 2:
                continue
            w = fields[0]
            # keep 2-4 char pure-CJK words (skip AT&T, c++, single chars, ...)
            if not (2 <= len(w) <= 4) or not CJK.match(w):
                continue
            try:
                freq = int(fields[1])
            except ValueError:
                continue
            if freq <= 0:
                continue
            words.append(w)
            weights.append(freq)
    # keep the most frequent vocab_cap words (the realistic common core)
    if vocab_cap and len(words) > vocab_cap:
        order = np.argsort(weights)[::-1][:vocab_cap]
        words = [words[i] for i in order]
        weights = [weights[i] for i in order]
    return words, np.asarray(weights, dtype=np.float64)


def load_english(path, vocab_cap):
    """Return (words, weights) from a real English text, weighted by occurrence."""
    from collections import Counter

    c = Counter()
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            for tok in EN.findall(line.lower()):
                if len(tok) >= 2:
                    c[tok] += 1
    items = c.most_common(vocab_cap or None)
    words = [w for w, _ in items]
    weights = np.asarray([n for _, n in items], dtype=np.float64)
    return words, weights


def load_needles(path, count, rng):
    """Return a list of clean real sentences to plant as ground-truth docs."""
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    sents = []
    for s in SENT_SPLIT.split(raw):
        s = s.strip()
        # drop ASCII , and " so the sentence is CSV-safe when planted
        s = s.replace(",", "").replace('"', "")
        if 12 <= len(s) <= 80:
            sents.append(s)
    if not sents:
        return []
    idx = rng.choice(len(sents), size=min(count, len(sents)), replace=False)
    return [sents[i] for i in idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=1_000_000, help="number of documents")
    ap.add_argument("-t", "--tokens", type=int, default=1024, help="tokens per document")
    ap.add_argument("-o", "--out", default="data/ft", help="output prefix (writes <out>.csv, <out>.oracle.json)")
    ap.add_argument("--jieba", default=DEF_JIEBA)
    ap.add_argument("--shakespeare", default=DEF_SHAKESPEARE)
    ap.add_argument("--hlm", default=DEF_HLM, help="ground-truth text (红楼梦.txt)")
    ap.add_argument("--zh-ratio", type=float, default=0.7, help="fraction of tokens drawn from the Chinese pool")
    ap.add_argument("--vocab", type=int, default=50000, help="max words kept per language pool")
    ap.add_argument("--needles", type=int, default=200, help="real sentences planted as ground truth")
    ap.add_argument("--query-nterms", default="1,2,4,8", help="comma-list of term-counts for the bench workload")
    ap.add_argument("--query-per", type=int, default=25, help="queries per (term-count, kind) — common & rare")
    ap.add_argument("--seed", type=int, default=20260708)
    ap.add_argument("--batch", type=int, default=5000, help="rows generated per numpy batch")
    ap.add_argument("--gzip", action="store_true", help="write <out>.csv.gz directly (MO loads it server-side)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    print(f"loading jieba vocab from {args.jieba} ...", file=sys.stderr)
    zh_words, zh_w = load_jieba(args.jieba, args.vocab)
    print(f"loading english vocab from {args.shakespeare} ...", file=sys.stderr)
    en_words, en_w = load_english(args.shakespeare, args.vocab)
    if not zh_words and not en_words:
        sys.exit("no vocabulary loaded")

    # Combined weighted pool: each language normalised to a probability mass,
    # then blended by zh-ratio so both keep their own realistic Zipf shape.
    vocab = np.array(zh_words + en_words, dtype=object)
    p = np.empty(len(vocab), dtype=np.float64)
    zr = args.zh_ratio if (zh_words and en_words) else (1.0 if zh_words else 0.0)
    if zh_words:
        p[: len(zh_words)] = zr * (zh_w / zh_w.sum())
    if en_words:
        p[len(zh_words):] = (1.0 - zr) * (en_w / en_w.sum())
    p /= p.sum()
    print(f"vocab: zh={len(zh_words)} en={len(en_words)} total={len(vocab)} zh_ratio={zr}", file=sys.stderr)

    needles = load_needles(args.hlm, args.needles, rng) if args.needles else []
    # assign each needle a random doc id in [1, n]; plant real sentence there
    needle_ids = sorted(rng.choice(np.arange(1, args.n + 1), size=min(len(needles), args.n), replace=False).tolist())
    planted = {nid: needles[i] for i, nid in enumerate(needle_ids)}
    oracle = [{"q": needles[i], "ids": [nid]} for i, nid in enumerate(needle_ids)]
    print(f"planted {len(planted)} ground-truth needles from {args.hlm}", file=sys.stderr)

    # Matched OR-query workload, drawn from the SAME vocab so every term exists in
    # the corpus. "common" terms (freq-weighted) stress WAND scoring; "rare" terms
    # (uniform from the low-freq tail) stress the skip path. Same queries run
    # against both indexes so the new-vs-old comparison is apples-to-apples.
    tail = np.argsort(p)  # ascending prob -> rare tail first
    rare_pool = tail[: max(1, len(tail) // 2)]
    queries = []
    for k in [int(x) for x in args.query_nterms.split(",") if x.strip()]:
        for _ in range(args.query_per):
            ci = rng.choice(len(vocab), size=k, p=p, replace=False)
            queries.append({"terms": " ".join(vocab[ci]), "nterms": k, "kind": "common"})
            ri = rng.choice(rare_pool, size=min(k, len(rare_pool)), replace=False)
            queries.append({"terms": " ".join(vocab[ri]), "nterms": k, "kind": "rare"})
    print(f"built {len(queries)} bench queries (nterms={args.query_nterms}, per={args.query_per})", file=sys.stderr)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    csv_path = args.out + (".csv.gz" if args.gzip else ".csv")
    oracle_path = args.out + ".oracle.json"
    queries_path = args.out + ".queries.json"

    n, T, B = args.n, args.tokens, args.batch
    written = 0
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8", newline="\n")) if args.gzip \
        else (lambda p: open(p, "w", encoding="utf-8", newline="\n"))
    with opener(csv_path) as out:
        for start in range(1, n + 1, B):
            rows = min(B, n - start + 1)
            # one C-speed draw for the whole batch, then per-row join
            idx = rng.choice(len(vocab), size=rows * T, p=p).reshape(rows, T)
            toks = vocab[idx]  # object array rows x T
            for r in range(rows):
                doc_id = start + r
                body = " ".join(toks[r])
                if doc_id in planted:
                    # prepend the real sentence so the planted doc truly contains it
                    body = planted[doc_id] + " " + body
                out.write(f'{doc_id},"{body}"\n')
            written += rows
            if start // B % 20 == 0 or written == n:
                print(f"  {written}/{n} rows", file=sys.stderr)

    with open(oracle_path, "w", encoding="utf-8") as f:
        json.dump(oracle, f, ensure_ascii=False, indent=2)
    with open(queries_path, "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)

    sz = os.path.getsize(csv_path)
    print(f"wrote {written} docs (~{T} tokens each) -> {csv_path} ({sz/1e6:.1f} MB)")
    print(f"wrote {len(oracle)} ground-truth queries -> {oracle_path}")
    print(f"wrote {len(queries)} bench queries -> {queries_path}")


if __name__ == "__main__":
    main()

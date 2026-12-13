#!/usr/bin/env python3
"""
Generalized Wikipedia corpus builder for the fulltext benchmarks (en + zh baseline).

Extracts REAL Wikipedia article plain-text from a `pages-articles(-multistream)`
XML dump and emits the SAME three-file data contract the fulltext benchmarks
consume, so the output is a drop-in `--data` corpus:

  <out>.csv          id,"body"                       (LOAD DATA: FIELDS ',' ENCLOSED '"')
  <out>.queries.json [{"terms","nterms","kind"}]     df-sampled common/rare OR workload
  <out>.oracle.json  [{"q","ids"}]                   real sentences -> the doc id they came from

Only the QUERY workload is language-aware: English terms come from whitespace/word
tokens; Chinese terms come from jieba (matching MO's `gojieba` parser word units, so
sampled terms line up with what the index actually stores). The document BODY is raw
plain-text — MatrixOne tokenizes it itself at CREATE INDEX time, so the corpus never
needs a segmenter.

A single dump file is enough for a test. Point --dump at a local file (or a dir/glob
of multistream parts), or use --download to fetch one:

  # already-downloaded local dump (fast, no network):
  python wiki_corpus.py --dump /path/enwiki-...-multistream1.xml-p1p41242.bz2 \
        --lang en -n 50000 -o data/wiki_en_50k
  python wiki_corpus.py --dump /path/zhwiki-...-multistream1.xml-p1p187712.bz2 \
        --lang zh -n 50000 -o data/wiki_zh_50k

  # or fetch a single dump file (en/zh multistream1, or smaller zh_yue / simple):
  python wiki_corpus.py --download zh_yue --lang zh -n 20000 -o data/wiki_zhyue_20k

Then run the existing benchmarks unchanged:
  python fulltext_vs_fulltext2_bench.py --config cfg/ft2.json --data data/wiki_en_50k
  python fulltext2_topk_bench.py        --config cfg/ft2.json --data data/wiki_en_50k
"""
import argparse
import bz2
import glob
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import wikitextparser as wtp

# Wikimedia "latest" dump directories (hardcoded). en/zh are split into many
# multistream parts and the page-range suffix (e.g. -p1p41242) changes every dump, so
# --download scrapes this directory for the CURRENT part filenames instead of pinning one.
WIKI_BASE = {
    "en": "https://dumps.wikimedia.org/enwiki/latest/",
    "zh": "https://dumps.wikimedia.org/zhwiki/latest/",
}
# Small single-file editions, handy for a quick download test.
SMALL_DUMPS = {
    "zh_yue": "https://dumps.wikimedia.org/zh_yuewiki/latest/zh_yuewiki-latest-pages-articles.xml.bz2",  # Cantonese
    "simple": "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles-multistream.xml.bz2",
}

EN_TOK = re.compile(r"[a-z0-9]+")
ZH_WORD = re.compile(r"[一-鿿]{2,8}$")          # 2-8 char pure-CJK word (idioms/entities incl. 4-8 char)
HAS_CJK = re.compile(r"[一-鿿]")
WS = re.compile(r"\s+")
SENT_EN = re.compile(r"(?<=[.!?])\s+")
SENT_ZH = re.compile(r"[。！？\n]")
REDIRECT = re.compile(r"^\s*#\s*(redirect|重定向)", re.IGNORECASE)


# ----- dump download -----
# Wikimedia rejects the default urllib User-Agent (403); install a descriptive one so
# both the directory scrape (urlopen) and the file fetch (urlretrieve) are allowed.
_opener = urllib.request.build_opener()
_opener.addheaders = [("User-Agent", "mo_vector_benchmark/1.0 (fulltext corpus builder; +https://github.com/matrixorigin)")]
urllib.request.install_opener(_opener)


def list_multistream_parts(base):
    """Scrape a Wikimedia dump directory for pages-articles multistream CONTENT parts
    (…-multistream<N>.xml-p…​.bz2), newest-page-range last. Excludes the -index files."""
    html = urllib.request.urlopen(base, timeout=60).read().decode("utf-8", "replace")
    names = re.findall(r'href="([^"]*pages-articles-multistream\d+\.xml-[^"]*\.bz2)"', html)
    seen = []
    for n in names:
        n = os.path.basename(n)
        if n not in seen:
            seen.append(n)
    # sort by the leading page id (…-p<lo>p<hi>.bz2) so part order is deterministic
    def lo(n):
        m = re.search(r"-p(\d+)p\d+", n)
        return int(m.group(1)) if m else 0
    return sorted(seen, key=lo)


def _fetch_one(url, cache):
    os.makedirs(cache, exist_ok=True)
    dst = os.path.join(cache, os.path.basename(url))
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"[download] cached {dst} ({os.path.getsize(dst)/1e6:.0f} MB)", file=sys.stderr)
        return dst
    print(f"[download] {url}\n           -> {dst}", file=sys.stderr)
    t0 = time.time()

    def hook(blocks, bs, total):
        done = blocks * bs
        pct = (done / total * 100) if total > 0 else 0
        print(f"\r           {done/1e6:7.1f} MB {pct:5.1f}%  {done/1e6/max(time.time()-t0,1e-9):5.1f} MB/s",
              end="", file=sys.stderr)

    tmp = dst + ".part"
    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    os.replace(tmp, dst)
    print(f"\n[download] done in {time.time()-t0:.0f}s", file=sys.stderr)
    return dst


def download(spec, nfiles=1, cache="data/dumps"):
    """spec: a full URL, a small edition (zh_yue/simple), or a lang key (en/zh) whose
    hardcoded WIKI_BASE directory is scraped for the first `nfiles` multistream parts.
    Returns a list of local dump paths."""
    if spec.startswith("http"):
        return [_fetch_one(spec, cache)]
    if spec in SMALL_DUMPS:
        return [_fetch_one(SMALL_DUMPS[spec], cache)]
    if spec in WIKI_BASE:
        base = WIKI_BASE[spec]
        parts = list_multistream_parts(base)
        if not parts:
            sys.exit(f"[download] no multistream parts found at {base}")
        parts = parts[:nfiles]
        print(f"[download] {spec}: {len(parts)} multistream part(s) from {base}", file=sys.stderr)
        return [_fetch_one(urllib.parse.urljoin(base, p), cache) for p in parts]
    sys.exit(f"unknown --download '{spec}' (use a lang {list(WIKI_BASE)}, small {list(SMALL_DUMPS)}, or a URL)")


# ----- dump parsing -----
def resolve_dumps(dump_args):
    """One or more files / directories (→ all multistream parts) / globs → dump file list."""
    if isinstance(dump_args, str):
        dump_args = [dump_args]
    out = []
    for a in dump_args:
        if os.path.isdir(a):
            files = sorted(glob.glob(os.path.join(a, "*pages-articles*multistream*.xml*.bz2"))) or \
                    sorted(glob.glob(os.path.join(a, "*pages-articles*.xml*.bz2")))
            out.extend(files)
        else:
            hits = sorted(glob.glob(a))
            out.extend(hits or [a])
    return out


def iter_pages(paths):
    """Yield (title, wikitext) for main-namespace, non-redirect article pages."""
    for path in paths:
        opener = bz2.open if path.endswith(".bz2") else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            ctx = ET.iterparse(f, events=("start", "end"))
            _, root = next(ctx)
            title = text = ns = None
            redirect = False
            for ev, el in ctx:
                if ev != "end":
                    continue
                tag = el.tag.rsplit("}", 1)[-1]
                if tag == "title":
                    title = el.text
                elif tag == "ns":
                    ns = el.text
                elif tag == "redirect":
                    redirect = True
                elif tag == "text":
                    text = el.text
                elif tag == "page":
                    if ns == "0" and not redirect and text and not REDIRECT.match(text):
                        yield title, text
                    title = text = ns = None
                    redirect = False
                    root.clear()  # keep memory flat across pages


def to_text(wikitext):
    try:
        return wtp.parse(wikitext).plain_text()
    except Exception:
        return ""


def csv_body(text):
    # LOAD DATA is FIELDS ',' ENCLOSED '"' LINES '\n': drop embedded quotes, collapse
    # all whitespace (incl. newlines) to single spaces so one doc = one line. Commas
    # are safe inside the '"' enclosure.
    return WS.sub(" ", text.replace('"', " ")).strip()


def chunk_text(body, lang, size):
    """Split an article body into <=size-token DOCS (a token is a word for en, a
    character for zh — CJK has no word spaces). size<=0 keeps the whole article as one
    doc. Chunking gives uniformly-sized docs (matching the synthetic corpus's -t tokens)
    instead of one 30KB article next to a 300-char stub, and lifts the doc count."""
    if size <= 0:
        yield body
        return
    if lang == "zh":
        for i in range(0, len(body), size):          # CJK: 1 token ≈ 1 char
            yield body[i:i + size]
    else:
        words = body.split(" ")
        for i in range(0, len(words), size):
            yield " ".join(words[i:i + size])


def terms_of(text, lang, jieba_mod):
    if lang == "zh":
        return [w for w in jieba_mod.cut(text) if ZH_WORD.match(w)]
    return [t for t in EN_TOK.findall(text.lower()) if len(t) >= 3]


def sentences_of(body, lang):
    parts = SENT_ZH.split(body) if lang == "zh" else SENT_EN.split(body)
    lo, hi = (10, 40) if lang == "zh" else (24, 90)
    out = []
    for s in parts:
        s = s.strip()
        if lo <= len(s) <= hi and '"' not in s and "," not in s:
            out.append(s)
    return out


def build_queries(dfs, ndocs, nterms_list, per, rng):
    """df-sampled OR workload: 'common' (freq-weighted, non-stopword) + 'rare' (low-df tail)."""
    items = [(t, df) for t, df in dfs.items() if df >= 2]
    common = [(t, df) for t, df in items if 5 <= df <= 0.30 * ndocs]
    common.sort(key=lambda x: -x[1])
    common = common[:5000]
    rare = [t for t, df in items if 2 <= df <= max(3, ndocs // 2000)]
    if not common:
        common = [(t, df) for t, df in items]
    cwords = [t for t, _ in common]
    cweights = [df for _, df in common]
    queries = []
    for k in nterms_list:
        for _ in range(per):
            if cwords:
                pick = rng.choices(cwords, weights=cweights, k=min(k, len(cwords)))
                queries.append({"terms": " ".join(dict.fromkeys(pick)), "nterms": k, "kind": "common"})
            if rare:
                pick = rng.sample(rare, k=min(k, len(rare)))
                queries.append({"terms": " ".join(pick), "nterms": k, "kind": "rare"})
    return queries


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dump", nargs="+", help="one or more dump files / dirs / globs")
    src.add_argument("--download", help="fetch a dump: a lang (en/zh, scrapes WIKI_BASE), a small edition (zh_yue/simple), or a URL")
    ap.add_argument("--download-files", type=int, default=1, help="for --download en/zh: how many multistream parts to fetch")
    ap.add_argument("--lang", required=True, choices=["en", "zh"], help="query-term tokenization (body is raw)")
    ap.add_argument("-n", type=int, default=50000, help="number of documents to keep")
    ap.add_argument("-o", "--out", required=True, help="output prefix (writes <out>.csv/.queries.json/.oracle.json)")
    ap.add_argument("--min-chars", type=int, default=200, help="skip articles shorter than this (plain-text)")
    ap.add_argument("--chunk", type=int, default=1024, help="split each article into <=N-token docs (word/en, char/zh); 0 = whole article")
    ap.add_argument("--min-chunk", type=int, default=64, help="drop a trailing chunk smaller than this many tokens")
    ap.add_argument("--max-chars", type=int, default=0, help="optional pre-chunk cap on article length (0 = unlimited)")
    ap.add_argument("--needles", type=int, default=200, help="real sentences planted as ground-truth oracle")
    ap.add_argument("--query-nterms", default="1,2,4,8", help="comma-list of term counts for the workload")
    ap.add_argument("--query-per", type=int, default=25, help="queries per (nterms, kind)")
    ap.add_argument("--seed", type=int, default=20260717)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    jieba_mod = None
    if args.lang == "zh":
        import jieba  # only needed for zh query-term segmentation
        jieba_mod = jieba
        jieba_mod.initialize()

    paths = resolve_dumps(download(args.download, args.download_files) if args.download else args.dump)
    print(f"parsing {len(paths)} dump file(s), target {args.n} docs (lang={args.lang}) ...", file=sys.stderr)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    csv_path, q_path, o_path = args.out + ".csv", args.out + ".queries.json", args.out + ".oracle.json"

    dfs = {}                 # term -> document frequency (for the query workload)
    needle_pool = []         # (sentence, doc_id) candidates for the oracle
    kept = 0
    seen_pages = 0
    t0 = time.time()
    with open(csv_path, "w", encoding="utf-8", newline="\n") as out:
        chunk_unit = "char" if args.lang == "zh" else "word"
        done = False
        for title, wikitext in iter_pages(paths):
            seen_pages += 1
            body = csv_body(to_text(wikitext))
            if len(body) < args.min_chars:
                continue
            if args.max_chars > 0:
                body = body[:args.max_chars]
            for chunk in chunk_text(body, args.lang, args.chunk):
                # a chunk's "length" is in its token unit (words for en, chars for zh)
                clen = len(chunk) if args.lang == "zh" else chunk.count(" ") + 1
                if args.chunk > 0 and clen < args.min_chunk:
                    continue                                   # drop a tiny trailing fragment
                kept += 1
                doc_id = kept
                out.write(f'{doc_id},"{chunk}"\n')

                for t in set(terms_of(chunk, args.lang, jieba_mod)):   # df: unique per doc(=chunk)
                    dfs[t] = dfs.get(t, 0) + 1
                if len(needle_pool) < args.needles * 20:
                    for s in sentences_of(chunk, args.lang):
                        needle_pool.append((s, doc_id))

                if kept % 5000 == 0:
                    print(f"  kept {kept}/{args.n} docs (scanned {seen_pages} pages, "
                          f"{kept/max(time.time()-t0,1e-9):.0f} doc/s)", file=sys.stderr)
                if kept >= args.n:
                    done = True
                    break
            if done:
                break
        print(f"  chunk={args.chunk} {chunk_unit}s/doc", file=sys.stderr)

    nterms = [int(x) for x in args.query_nterms.split(",") if x.strip()]
    queries = build_queries(dfs, kept, nterms, args.query_per, rng)

    rng.shuffle(needle_pool)
    oracle = [{"q": s, "ids": [i]} for s, i in needle_pool[:args.needles]]

    with open(q_path, "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    with open(o_path, "w", encoding="utf-8") as f:
        json.dump(oracle, f, ensure_ascii=False, indent=2)

    sz = os.path.getsize(csv_path)
    print(f"\nwrote {kept} docs -> {csv_path} ({sz/1e6:.1f} MB) from {seen_pages} scanned pages", file=sys.stderr)
    print(f"wrote {len(queries)} bench queries -> {q_path} (vocab df terms={len(dfs)})", file=sys.stderr)
    print(f"wrote {len(oracle)} oracle sentences -> {o_path}", file=sys.stderr)


if __name__ == "__main__":
    main()

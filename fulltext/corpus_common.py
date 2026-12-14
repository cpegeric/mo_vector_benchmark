"""Shared helpers for the fulltext corpus builders (wiki_corpus.py, pmc_corpus.py).

Every builder writes the same three files, the data contract ft_bench.py reads:

  <out>.csv          id,"body"                     LOAD DATA: FIELDS ',' ENCLOSED '"'
  <out>.queries.json [{"terms","nterms","kind"}]   df-sampled common/rare term workload
  <out>.oracle.json  [{"q","ids"}]                 real sentences -> the doc they came from
"""
import json
import re

EN_TOK = re.compile(r"[a-z0-9]+")
ZH_WORD = re.compile(r"[一-鿿]{2,8}$")   # 2-8 char pure-CJK word
WS = re.compile(r"\s+")
SENT_EN = re.compile(r"(?<=[.!?])\s+")
SENT_ZH = re.compile(r"[。！？\n]")
# Sentences used as phrase queries: letters, digits and spaces only, so the phrase
# survives every tokenizer unchanged and the exact scan matches the same text.
PLAIN_EN = re.compile(r"^[A-Za-z0-9 ]+$")


def csv_body(text):
    """One document per CSV line: drop '"' and collapse whitespace (newlines included)."""
    return WS.sub(" ", text.replace('"', " ")).strip()


def csv_line(doc_id, body):
    """The CSV line of one document. Each backslash is doubled at write time, after any
    chunking: LOAD DATA reads a backslash as an escape, so a body ending in one would
    escape the closing quote and swallow the next line."""
    return f'{doc_id},"{body.replace(chr(92), chr(92) * 2)}"\n'


def terms_of(text, lang, jieba_mod=None):
    if lang == "zh":
        return [w for w in jieba_mod.cut(text) if ZH_WORD.match(w)]
    return [t for t in EN_TOK.findall(text.lower()) if len(t) >= 3]


def sentences_of(body, lang):
    """Candidate oracle sentences: short, no '"' or ',' (CSV-safe), plain for en."""
    parts = SENT_ZH.split(body) if lang == "zh" else SENT_EN.split(body)
    lo, hi = (10, 40) if lang == "zh" else (24, 90)
    out = []
    for s in parts:
        s = s.strip().rstrip(".!?")
        if not (lo <= len(s) <= hi) or '"' in s or "," in s:
            continue
        if lang == "en" and (not PLAIN_EN.match(s) or len(s.split()) < 4):
            continue
        out.append(s)
    return out


def build_queries(dfs, ndocs, nterms_list, per, rng):
    """df-sampled OR workload: 'common' (df-weighted, below 30% of docs) + 'rare' (low-df tail)."""
    items = [(t, df) for t, df in dfs.items() if df >= 2]
    common = [(t, df) for t, df in items if 5 <= df <= 0.30 * ndocs]
    common.sort(key=lambda x: -x[1])
    common = common[:5000]
    rare = [t for t, df in items if 2 <= df <= max(3, ndocs // 2000)]
    if not common:
        common = list(items)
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


def write_contract(out, queries, oracle):
    """Write <out>.queries.json and <out>.oracle.json (the CSV is streamed by the caller)."""
    with open(out + ".queries.json", "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    with open(out + ".oracle.json", "w", encoding="utf-8") as f:
        json.dump(oracle, f, ensure_ascii=False, indent=2)

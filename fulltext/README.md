# Fulltext benchmarks

Tools to build a corpus and measure MatrixOne's `fulltext` and `fulltext2` indexes:
speed (QPS, p50/p90) together with result quality. Run them from the repo root.

| Tool | Purpose |
|---|---|
| `pmc_corpus.py` | Rally `pmc` corpus (PubMed Central articles), 25% or 100% |
| `wiki_corpus.py` | Wikipedia corpus (en or zh) from a dump |
| `rag_corpus.py` | Chinese RAG chunks with their bge-m3 vectors (also for the hybrid benchmark) |
| `rag12k_corpus.py` | English RAG passages with real questions and their relevant passage (neural-bridge/rag-dataset-12000); `--embed` adds bge-m3 vectors |
| `gen_fulltext_data.py` | synthetic Zipfian corpus with planted ground-truth sentences |
| `acceptance.py` | the fixed acceptance suite: run it on two builds and compare |
| `ft_bench.py` | load, index, benchmark, and compare one case |
| `fulltext2_idxcron_test.py` | fulltext2 scheduled MERGE / REBUILD (idxcron) |
| `fulltext2_cdc_ingest_bench.py` | fulltext2 CDC ingest into an empty index vs a base build |

`corpus_common.py` holds the helpers the corpus builders share.

## Data contract

Every corpus is three files with one prefix, for example `data/pmc25`:

| File | Format | Used for |
|---|---|---|
| `<name>.csv` | `id,"body"`, one document per line | `LOAD DATA` |
| `<name>.queries.json` | `[{"terms","nterms","kind"}]` | term queries: `common` terms are sampled by document frequency, `rare` from the low-frequency tail; 1, 2, 4 and 8 terms |
| `<name>.oracle.json` | `[{"q","ids"}]` | phrase queries: real sentences and the document each came from |

Any builder that writes these three files works with `ft_bench.py`.

## 1. Build a corpus

### Rally pmc (acceptance dataset)

| Scale | Articles | CSV | fulltext2 index |
|---|---|---|---|
| 25% | the first 143,550 | about 5 GB | about 3 GB |
| 100% | all 574,199 | about 22 GB | about 13 GB |

25% is the local default. Use 100% when the behavior under test shows only at
that size.

```bash
# stream the track file (only the kept lines are downloaded)
python fulltext/pmc_corpus.py --download --percent 25 -o data/pmc25
# or from a local copy (documents.json or documents.json.bz2)
python fulltext/pmc_corpus.py --src /path/documents.json.bz2 --percent 100 -o data/pmc100
```

An article's id is its 1-based line number in the track file, so the same article has
the same id at 25% and 100%.

### Wikipedia

```bash
python fulltext/wiki_corpus.py --dump /path/enwiki-...-multistream1.xml-p1p41242.bz2 \
    --lang en -n 50000 -o data/wiki_en_50k
python fulltext/wiki_corpus.py --download zh_yue --lang zh -n 20000 -o data/wiki_zhyue_20k
```

It needs `pip install wikitextparser`, plus `jieba` for `--lang zh`. Chinese
corpora need `--parser gojieba` in `ft_bench.py`.

### Synthetic

```bash
python fulltext/gen_fulltext_data.py -n 1000000 -t 1024 -o data/ft1m
```

This builds documents of a set token count, with a Zipfian vocabulary and planted
红楼梦 sentences as ground truth. It reads its dictionaries from a MatrixOne checkout.

## 2. Benchmark with ft_bench.py

`ftcfg/ft2.json` holds `{host, port, user, password}`.

```bash
python fulltext/ft_bench.py --config ftcfg/ft2.json --data data/pmc25 --index fulltext2 \
    --out runs/pmc25_base.json all
```

| Command | What it does |
|---|---|
| `load` | drops and creates the database (`ftbench_<index>` unless `--db`), creates `t(id BIGINT PRIMARY KEY, body LONGTEXT)`, loads `<data>.csv` |
| `index` | creates the index and waits until a probe query returns the same count three times; reports the CREATE and time-to-searchable |
| `bench` | runs the query kinds and writes `--out` |
| `all` | `load`, `index`, a checkpoint and `--settle` seconds (30), then `bench` |
| `compare base.json head.json` | compares two bench files |

Query kinds (`--kinds`; the default is all kinds the index supports):

| Kind | SQL | Workload |
|---|---|---|
| `boolean` | `MATCH(body) AGAINST('<terms>' IN BOOLEAN MODE)`, `ORDER BY score DESC LIMIT k` | every term query |
| `bm25` | `MATCH(body) AGAINST('<terms>' IN BM25 MODE)`, `ORDER BY score DESC LIMIT k`; fulltext2 only | every term query |
| `nl` | `MATCH(body) AGAINST('<term>')`, `ORDER BY score DESC LIMIT k` | single-term queries (a multi-term natural-language query is a phrase) |
| `phrase` | `MATCH(body) AGAINST('"<sentence>"' IN BOOLEAN MODE)`, every match | every oracle sentence |
| `relevance` | `MATCH(body) AGAINST('<question words>' IN BM25 MODE)`, `ORDER BY score DESC LIMIT k` | every question of `<data>.qrels.json` (rag12k); reports recall@k and MRR of the relevant passage |

For each kind, `bench` runs `--warmup` untimed passes and then one timed pass over
`--concurrency` connections. It reports:

- QPS, p50 and p90 latency;
- errors, and how many queries returned nothing;
- for `phrase`:
  - **source found**: the share of sentences whose match set holds the document the
    sentence came from;
  - **exact equal**: for the first `--exact-check` sentences, whether the phrase match
    set equals an exact scan without the index: `body ILIKE '%sentence%'`, then a
    whole-word check (ILIKE also matches inside a longer word, such as "manuscripts"
    for "manuscript"). Each is a full scan.

The result file keeps the ids and scores of every query, so `compare` can measure
quality:

```bash
python fulltext/ft_bench.py compare runs/pmc25_base.json runs/pmc25_head.json
```

- **top-k agreement**: the share of the base top-k that head returns. A head result
  outside the base top-k still agrees when its score ties the base's k-th score, since
  tied results have no order.
- **same ranking**: the queries where head has the base's score at every rank and, within
  each group of equal scores, the same ids. Equal-score ties may reorder; a document that
  moved past one with a different score, or a changed score, does not match. The last
  group (a tie at the k-th result) may hold any document with that score, since documents
  tied beyond the cutoff are equally valid. fulltext scoring is deterministic, so this is
  expected to hold for every query unless the change alters scoring on purpose.
- **phrase**: source found, identical match sets, and exact equality, for base and head.
- QPS and p50/p90 side by side; a warning when `k`, concurrency, settings, data or row
  count differ.

It ends with a verdict and exits 1 when quality fails:

- **quality FAIL**: more errors or empty results; top-k agreement below 0.999; a
  changed ranking; a changed phrase match set; fewer source-found or exact-equal
  sentences. fulltext scoring is deterministic, so a change in any of these is a
  regression unless the change alters scoring on purpose.
- **speed SLOWER**: QPS lower by more than 15%, or p50 higher by more than `--slower`
  (10%) and by at least 1 ms. p90 is reported but not judged. Two runs of the same build
  varied up to 13% in QPS, 0.4 ms in p50 and 1.6 ms in p90.

Other options:

| Option | Meaning |
|---|---|
| `--parser` | `WITH PARSER` value (`ngram`, `gojieba`, `json`); default none |
| `--index-options` | extra CREATE INDEX text, for example `position_free = true` (fulltext2 with gojieba; answers the `bm25` kind only) |
| `--set name=value` | session variable for every connection, repeatable (for example `--set fulltext2_threads_search=8`) |
| `-k` | top-k (default 10) |

## 3. Acceptance suite

The suite covers fulltext2 only; classic `fulltext` is legacy and not part of
acceptance (`ft_bench.py --index fulltext` still measures it on demand).

`acceptance.py` runs a fixed set of cases from `ftcfg/acceptance.json` with fixed `k`
(10), concurrency (8), warm-up and exact-check count, so every run measures the same
thing:

| Case | Corpus | Index | Parser |
|---|---|---|---|
| `pmc25_fulltext2` | pmc 25% | fulltext2 | default |
| `wiki_zh_fulltext2` | Chinese Wikipedia, 200,000 docs | fulltext2 | gojieba |
| `rag12k_fulltext2` | English RAG passages, 11,997, with 11,997 questions | fulltext2 | default |
| `zh_rag_hybrid_ivfflat` | Chinese RAG chunks, 126,515, with 1024-D bge-m3 vectors | fulltext2 + ivfflat | gojieba |
| `zh_rag_hybrid_hnsw` | Chinese RAG chunks, 126,515, with 1024-D bge-m3 vectors | fulltext2 + hnsw | gojieba |
| `rag12k_hybrid_ivfflat`, `rag12k_hybrid_hnsw` | the same passages with bge-m3 vectors | fulltext2 + ivfflat (100 lists, `nprobe=20`) / hnsw | default |
| `pmc100_fulltext2` (`--large`) | pmc 100% | fulltext2 | default |
| `zh_rag_hybrid_ivfpq`, `zh_rag_hybrid_cagra`, `rag12k_hybrid_ivfpq`, `rag12k_hybrid_cagra` (`--gpu`) | Chinese RAG chunks / English RAG passages with vectors | fulltext2 + ivfpq / cagra | gojieba / default |

Build the corpora once:

```bash
python fulltext/pmc_corpus.py --download --percent 25 -o data/pmc25
python fulltext/wiki_corpus.py --lang zh -n 200000 -o data/wiki_zh_2f --dump \
    zhwiki-latest-pages-articles-multistream1.xml-p1p187712.bz2 \
    zhwiki-latest-pages-articles-multistream2.xml-p187713p630160.bz2
python fulltext/rag_corpus.py --download --src data/zh_rag_src -o data/zh_rag
python fulltext/rag12k_corpus.py --download --src data/rag12k_src -o data/rag12k --embed
```

`--embed` needs `pip install torch sentence-transformers` and downloads BAAI/bge-m3 (2.2 GB).

Then run the suite on each build and compare:

```bash
python fulltext/acceptance.py run --config ftcfg/ft2.json --note "PR 12345 base"
# switch the MatrixOne binary and restart
python fulltext/acceptance.py run --config ftcfg/ft2.json --note "PR 12345 head"
python fulltext/acceptance.py compare 20261214-022305-63946d209f 20261215-091530-a1b2c3d4e5
```

Every hybrid dataset runs with fulltext2 plus each available vector index (ivfflat and
hnsw; ivfpq and cagra with `--gpu`); `hybrid_bench.py --vindex` picks one. The hybrid cases run [`hybrid/hybrid_bench.py`](../hybrid/hybrid_bench.py):
vector search alone, and vector search filtered by `MATCH(body) AGAINST(<term>)` in modes
`auto` (what users get), `pre`, `iterative` and `post`, with a term from the query's own chunk that matches 5–20% or
0.2–1% of the rows. Recall is against the exact top-k, computed with numpy over the rows
the `MATCH` returns. On rag12k, whose queries are real questions, the vector and fusion
kinds also report recall@10 and MRR of each question's relevant passage. A `fusion` kind runs hybrid retrieval in one SQL statement: the BM25
top 50 (`MATCH ... IN BM25 MODE` on up to 3 terms of the query chunk) and the vector top
50, fused by reciprocal rank (1 / (60 + rank)), top 10. Its exact answer fuses MO's BM25
list with the exact numpy vector list the same way. A returned row outside the `MATCH` set is a wrong result and fails
the case; so do more short pages, more errors, or recall lower than the base by more than
`recall_tol` (0.02).

Each case loads its corpus into its own database, builds the index, runs every query
kind the index supports, and drops the database (`--keep` keeps it).

Each run is stored in [`results/`](../results/) as `<UTC time>-<MatrixOne commit>[-<label>]/`:
`meta.json` (MatrixOne and tool commits, host, suite settings, session variables, the note,
each case's exit code and time), and per case `<case>.json.gz` (every query's result) and
`<case>.log`. A full suite run is about 1 MB. Commit the folder and link it from the PR, so
the evidence stays with the numbers. `--cases` runs a subset; `--large` adds pmc 100%, for
changes whose behavior shows only at that size; `--gpu` adds the ivfpq and cagra hybrid
cases, which need a GPU build of MatrixOne and are required when a change reaches a GPU
path. `compare` prints every case's table and
verdict and exits 1 when any case fails on quality.

Run both builds on the same machine with the same `.toml` cache sizes. Size the CN
caches to the claim: `memory-capacity`, `disk-capacity` and `index-file-disk-capacity`
(see the [vector README](../README.md)). The pmc 25% index fits the 8 GB default
index-file cache; 100% needs about 14 GB. Check free disk first: each case holds its
table and index until it finishes.

## 4. fulltext2 maintenance tests

```bash
# scheduled MERGE / REBUILD; needs a fresh cluster started with MO_IDXCRON_TICK_SEC=30
python fulltext/fulltext2_idxcron_test.py --config ftcfg/ft2.json --data data/ft50k --log /path/mo-service.log
# CDC ingest into an empty index vs a base build
python fulltext/fulltext2_cdc_ingest_bench.py --config ftcfg/ft2.json --data data/ft50k
```

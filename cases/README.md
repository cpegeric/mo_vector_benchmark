# Query cases

The case files here (`34386_anli.json`, `33857_ft2_stream.json`) are **examples**. This
repository does not take new cases: keep your own in `cases/local/` (ignored by git, where
`case_bench.py new` writes them), anywhere else with `--dir`, or in your own fork.

A query case runs the specific queries a MatrixOne change fixes, on the base and the head
build, and judges them like the acceptance suite. It works for fulltext, vector and hybrid
queries: the runner only sends SQL.

```bash
python cases/case_bench.py run cases/34386_anli.json --config ftcfg/ft2.json --note "PR 12345 base"
# switch the MatrixOne build and restart
python cases/case_bench.py run cases/34386_anli.json --config ftcfg/ft2.json --note "PR 12345 head"
python cases/case_bench.py compare <base folder> <head folder>
```

A case file uses the keys of `cfg/*.json` where they mean the same thing: `database`,
`table`, `index` (built by the same `build_create_index_sql`; `column` names the vector
column), `env` (session variables, set on every connection) and `dataset`. With
`"config": "cfg/ivfflat_1M.json"` a case inherits those from a table `run_wiki.py` already
loaded and only adds queries. Otherwise `data` loads its own table (a schema and a CSV).

| Key | Use |
|---|---|
| `params` | a JSON list of objects whose values fill `{key}` (escaped for SQL strings), or `"dataset"` / `{"query_fbin", "groundtruth_ibin"}` for wiki-style query vectors (`{vec}`) with their ground truth |
| `queries` | `[{"name", "sql"}]`; per query `params` / `where` pick its inputs, `optional` marks syntax an older base may lack (recorded, not failed) |
| `variants` | `{"serial": {"fulltext2_threads_search": 1}, "parallel": {}}`: the same queries under each setting, an A/B in one run |
| `rounds` | timing rounds; variant and query order rotate each round, and compare uses the median |
| `load` | `{"seconds", "warmup_seconds"}`: time each concurrency for a duration with random parameters (the nightly's load shape) |
| `ready_sql` | rerun after setup until its result is stable (an index that becomes searchable asynchronously) |

Every variant and query first gets one correctness pass, then the timing rounds. How
results are judged:

| Case has | Check |
|---|---|
| `exact_sql`, or `truth` in the parameters (vector, hybrid) | recall against the exact rows; recall may not drop by more than 0.02 |
| neither (fulltext) | head returns the base's rows for every query |
| `eligible_sql` | every returned row satisfies the query's filter |
| always | no new errors or empty results; median QPS and p50 against the base at each concurrency |

`report <folder>` prints one run's variants side by side. `scripts/cluster.sh` starts,
stops and restarts a build on its own cluster folder (`etc/launch/*.toml` with the cache
sizes, its own `mo-data`), so switching between the base and the head build is one command.

## Write a case

1. `python cases/case_bench.py new <issue>_<short_name>` writes `cases/local/<issue>_<short_name>.json`
   (ignored by git; `--dir` picks another folder).
2. **Data**: reuse a dataset here when it reproduces the issue (`anli/`, the fulltext corpora,
   `wiki_all`). Otherwise add a small generator or sample next to it. Never commit real
   customer or internal data: generate rows with the same schema and value shares instead.
   An existing database works too: `"data": {"db": "<name>"}`.
3. **Index**, **setup** and **env**: the indexes (cfg-style `index` objects, or SQL in
   `setup`) and the session variables the issue needs. Use `variants` to compare settings.
4. **Queries**: the exact SQL from the issue, with `{key}` placeholders filled from `params`
   (a JSON list of objects). Add the variants the fix touches (modes, LIMIT and no LIMIT).
5. **Checks**: for a vector or hybrid query, `exact_sql` (the same query, exact: `mode=force`
   or a table without the index). For fulltext, leave it out: head must return the base's rows.
   Add `eligible_sql` when the query filters, so a wrong row fails the case.
6. Run it on the base build and the head build, `compare`, and put the numbers (and the
   case's SQL, if reviewers need it) in the PR. The case file and the result folders stay
   on your side; nothing is committed here.

Results go to `<results dir>/<UTC time>-<MatrixOne commit>-<case>/`: `--results-dir`, else
`$MO_BENCH_RESULTS`, else `results/` in the checkout, which git ignores. This repository is
shared, so results are never committed: keep them on your own storage and put the numbers
(base vs head, the compare verdict) in the PR.

Examples:

| Case | Issue | Data |
|---|---|---|
| [`34386_anli.json`](34386_anli.json) | [#34386](https://github.com/matrixorigin/matrixone/issues/34386) filtered ivfflat under a distance range, every filter mode | [synthetic ANLI](../anli/) |
| [`33857_ft2_stream.json`](33857_ft2_stream.json) | [#33857](https://github.com/matrixorigin/matrixone/issues/33857) no-LIMIT fulltext2 streams, serial vs parallel variants | pmc 25% (`fulltext/pmc_corpus.py`) |

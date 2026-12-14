# Query cases

A query case runs the specific queries a MatrixOne change fixes, on the base and the head
build, and judges them like the acceptance suite. It works for fulltext, vector and hybrid
queries: the runner only sends SQL.

```bash
python cases/case_bench.py run cases/34386_anli.json --config ftcfg/ft2.json --note "PR 12345 base"
# switch the MatrixOne build and restart
python cases/case_bench.py run cases/34386_anli.json --config ftcfg/ft2.json --note "PR 12345 head"
python cases/case_bench.py compare <base folder> <head folder>
```

A case file names its data (a schema and CSV to load, or an existing database), the setup
SQL (indexes), session settings, a parameter file whose values fill `{key}` placeholders,
and the queries. How results are judged:

| Case has | Check |
|---|---|
| `exact_sql` (vector, hybrid) | recall of each query against the exact rows; recall may not drop by more than 0.02 |
| no `exact_sql` (fulltext) | head returns the base's rows for every query |
| `eligible_sql` | every returned row satisfies the query's filter |
| always | no new errors or empty results; QPS and p50 against the base at each concurrency |

Results go to `results/<UTC time>-<MatrixOne commit>-<case>/`. Commit the case and the two
result folders, and link them from the PR. See `case_bench.py --help` for the file format.

| Case | Issue | Data |
|---|---|---|
| [`34386_anli.json`](34386_anli.json) | [#34386](https://github.com/matrixorigin/matrixone/issues/34386) filtered ivfflat under a distance range | [synthetic ANLI](../anli/) |

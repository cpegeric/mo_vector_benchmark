# Synthetic ANLI

The ANLI nightly's knowledge-base table (`ca_comprehensive_dataset`, [#34386](https://github.com/matrixorigin/matrixone/issues/34386))
with generated content: [`anli_synth.py`](anli_synth.py) keeps the schema, the shares the
nightly filter depends on (about 70% of rows pass) and unit-length 1024-D vectors grouped by
topic, so some query vectors have fewer than 30 rows within the 0.96 range. The real data
is not public and is not used here.

- `sample/anli_1000.csv.gz`: 1,000 rows (seed 34386), with `sample/anli_1000.queries.json`,
  32 query vectors taken from stored rows as the nightly does.
- `schema.sql`: the table, with `{db}` for the database.
- `python anli/anli_synth.py --rows 715679 -o data/anli_full`: a full-size set for speed work
  (point a copy of the case's `data.csv`, `rows` and `params` at it).

The query case is [`cases/34386_anli.json`](../cases/34386_anli.json).

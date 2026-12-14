# Acceptance results

One folder per run of `fulltext/acceptance.py run`, named `<UTC time>-<MatrixOne commit>[-<label>]`:

- `meta.json`: MatrixOne commit and version, tool commit, host, suite settings, session variables, the note, and each case's exit code and time.
- `<case>.json.gz`: the case's full result, every query included.
- `<case>.log`: the case's log.

Compare two runs:

```bash
python fulltext/acceptance.py compare <base folder> <head folder>
```

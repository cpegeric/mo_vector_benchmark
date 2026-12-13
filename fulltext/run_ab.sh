#!/bin/sh
MO=/Users/eric/github/matrixone
BENCH=/Users/eric/github/mo_vector_benchmark
DATA=${1:-/Volumes/CORSAIR/work/mo/data/fulltext/wiki/en/wiki_en_20k}
echo "=== fulltext2_threads_search A/B on $DATA (gojieba, BM25 top-k=1000) ==="
for TH in 1 2 4 8 0; do
  pkill -x mo-service 2>/dev/null
  sleep 5
  ( cd "$MO" && nohup ./mo-service -launch etc/launch/launch.toml > mo-ab.log 2>&1 & )
  until grep -q "ISCP-Task Start" "$MO/mo-ab.log" 2>/dev/null && mysql -h 127.0.0.1 -P 6001 -u root -p111 -e "select 1" >/dev/null 2>&1; do sleep 2; done
  cd "$BENCH" && python3 fulltext/measure_one.py --config ftcfg/ft2.json --data "$DATA" --threads $TH --k 1000
done
echo "=== done ==="

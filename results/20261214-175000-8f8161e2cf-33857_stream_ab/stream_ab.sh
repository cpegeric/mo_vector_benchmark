#!/bin/bash
# Serial vs parallel stream on one loaded index; the CN restarts before each mode so the
# cached index loads with that mode's fulltext2_threads_search.
dir=/Users/eric/github/ft2bench_main; bin=/Users/eric/github/wt_ft2_stream/mo-service
restart() {
  pid=$(lsof -nP -iTCP:6001 -sTCP:LISTEN -t | head -1); if [ -n "$pid" ]; then kill $pid; while kill -0 $pid 2>/dev/null; do sleep 2; done; fi
  (cd $dir && TZ=UTC nohup $bin -launch ./etc/launch/launch.toml > $dir/mo.log 2>&1 < /dev/null &)
  for i in $(seq 200); do mysql -h127.0.0.1 -P6001 -udump -p111 -N -e "select 1" >/dev/null 2>&1 && break; sleep 3; done
  sleep 20
}
cd /Users/eric/github/mo_vector_benchmark
B="python3 fulltext/ft_bench.py --config ftcfg/ft2.json --data /Volumes/CORSAIR/claude/bench/ftbench/pmc25 --index fulltext2 --db ftsab -k 10"
K=stream_nl,stream_sentence,stream_bm25,stream_boolean,nl
$B --kinds stream_nl --out /dev/null all | grep -E "^index|^load"
for r in 1 2 3; do
  for mode in serial parallel; do
    restart
    set=""; [ $mode = serial ] && set="--set fulltext2_threads_search=1"
    for c in 1 8; do
      $B --kinds $K --concurrency $c --warmup 2 $set --out /dev/null bench | grep "^\[" | sed "s/^/r$r c=$c $mode /"
    done
  done
done

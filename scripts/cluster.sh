#!/bin/bash
# Start, stop or restart a local MatrixOne cluster for a benchmark run.
#
#   scripts/cluster.sh start   <cluster dir> <mo-service binary>   # <dir>/etc/launch/launch.toml
#   scripts/cluster.sh stop
#   scripts/cluster.sh restart <cluster dir> <mo-service binary>
#   scripts/cluster.sh status
#
# The cluster dir holds etc/launch/*.toml (cache sizes, storage) and its own mo-data, so
# each build or configuration gets its own data. stop and status act on the process that
# listens on MO_PORT (default 6001) only. The server log goes to <cluster dir>/mo.log.
# The server's stdin is /dev/null and its stdout/stderr go to mo.log, so it holds no pipe of
# the calling shell (a caller may read this script's output through a pipe). No step waits
# without a limit: each query gives up after 10 s, start retries for at most 200 rounds,
# stop waits 120 s, then sends SIGKILL and waits 10 s more.
set -u
PORT=${MO_PORT:-6001}
USER_=${MO_USER:-dump}
PASS=${MO_PASSWORD:-111}

listener() { lsof -nP -iTCP:$PORT -sTCP:LISTEN -t 2>/dev/null | head -1; }

# sql <statement>: one query to the server; gives up after 10 s so no call waits forever
sql() { perl -e 'alarm shift; exec @ARGV' 10 mysql --connect-timeout=5 -h127.0.0.1 -P$PORT -u$USER_ -p$PASS -N -e "$1" 2>/dev/null; }

# wait_exit <pid> <seconds>: true once pid has exited, false after the given seconds
wait_exit() {
  local i
  for i in $(seq "$2"); do kill -0 "$1" 2>/dev/null || return 0; sleep 1; done
  ! kill -0 "$1" 2>/dev/null
}

stop() {
  local pid; pid=$(listener)
  [ -z "$pid" ] && { echo "nothing listens on $PORT"; return 0; }
  echo "stopping $(ps -o command= -p $pid | cut -c1-100)"
  kill $pid
  wait_exit $pid 120 && return 0
  echo "still running after 120 s; sending SIGKILL" >&2
  kill -9 $pid 2>/dev/null
  wait_exit $pid 10 && return 0
  echo "process $pid did not exit" >&2
  return 1
}

start() {
  local dir=$1 bin=$2
  [ -n "$(listener)" ] && { echo "port $PORT is in use; stop it first" >&2; return 1; }
  [ -f "$dir/etc/launch/launch.toml" ] || { echo "$dir/etc/launch/launch.toml not found" >&2; return 1; }
  # exec: no shell stays behind as the server's parent holding this script's stdout
  (cd "$dir" && TZ=UTC exec nohup "$bin" -launch ./etc/launch/launch.toml) > "$dir/mo.log" 2>&1 < /dev/null &
  for _ in $(seq 200); do
    v=$(sql "select git_version()") && [ -n "$v" ] && { echo "ready: $v"; return 0; }
    sleep 3
  done
  echo "not ready after 600 s; see $dir/mo.log" >&2
  return 1
}

case "${1:-}" in
  start) start "$2" "$3" ;;
  stop) stop ;;
  restart) stop && start "$2" "$3" ;;
  status) pid=$(listener); [ -n "$pid" ] && echo "$(ps -o command= -p $pid | cut -c1-100): $(sql 'select git_version()')" || echo "nothing listens on $PORT" ;;
  *) sed -n 2,12p "$0"; exit 2 ;;
esac

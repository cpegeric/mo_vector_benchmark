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
# the calling shell (a caller may read this script's output through a pipe).
set -u
PORT=${MO_PORT:-6001}
USER_=${MO_USER:-dump}
PASS=${MO_PASSWORD:-111}

listener() { lsof -nP -iTCP:$PORT -sTCP:LISTEN -t 2>/dev/null | head -1; }

stop() {
  local pid; pid=$(listener)
  [ -z "$pid" ] && { echo "nothing listens on $PORT"; return 0; }
  echo "stopping $(ps -o command= -p $pid | cut -c1-100)"
  kill $pid
  while kill -0 $pid 2>/dev/null; do sleep 2; done
}

start() {
  local dir=$1 bin=$2
  [ -n "$(listener)" ] && { echo "port $PORT is in use; stop it first" >&2; return 1; }
  [ -f "$dir/etc/launch/launch.toml" ] || { echo "$dir/etc/launch/launch.toml not found" >&2; return 1; }
  # exec: no shell stays behind as the server's parent holding this script's stdout
  (cd "$dir" && TZ=UTC exec nohup "$bin" -launch ./etc/launch/launch.toml) > "$dir/mo.log" 2>&1 < /dev/null &
  for _ in $(seq 200); do
    # each check gives up after 10 s: a server still bootstrapping can accept a connection and not answer
    v=$(perl -e 'alarm shift; exec @ARGV' 10 mysql --connect-timeout=5 -h127.0.0.1 -P$PORT -u$USER_ -p$PASS -N -e "select git_version()" 2>/dev/null) && { echo "ready: $v"; return 0; }
    sleep 3
  done
  echo "not ready after 600 s; see $dir/mo.log" >&2
  return 1
}

case "${1:-}" in
  start) start "$2" "$3" ;;
  stop) stop ;;
  restart) stop && start "$2" "$3" ;;
  status) pid=$(listener); [ -n "$pid" ] && echo "$(ps -o command= -p $pid | cut -c1-100): $(mysql -h127.0.0.1 -P$PORT -u$USER_ -p$PASS -N -e 'select git_version()' 2>/dev/null)" || echo "nothing listens on $PORT" ;;
  *) sed -n 2,12p "$0"; exit 2 ;;
esac

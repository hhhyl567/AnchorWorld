#!/usr/bin/env bash
# Block until the pod memory cgroup has at least MIN_FREE_GB free, then run CMD.
# The GPU is usually free while a sibling container in the same pod holds CPU RAM;
# this lets the run start automatically the moment that memory is released.
set -u
MIN_FREE_GB="${1:?usage: run_when_ram_free.sh <min_free_gb> <logfile> -- <cmd...>}"
LOG="${2:?need logfile}"; shift 2
[ "$1" = "--" ] && shift
MAX_BYTES=$(cat /sys/fs/cgroup/memory.max)
min_free_bytes=$(awk -v g="$MIN_FREE_GB" 'BEGIN{printf "%.0f", g*1073741824}')
echo "[watchdog] waiting for >= ${MIN_FREE_GB}GB free (cgroup max $((MAX_BYTES/1073741824))GB); cmd: $*"
while :; do
  cur=$(cat /sys/fs/cgroup/memory.current)
  free=$((MAX_BYTES - cur))
  if [ "$free" -ge "$min_free_bytes" ]; then
    echo "[watchdog] free $(awk -v b=$free 'BEGIN{printf "%.1f", b/1073741824}')GB — starting: $*"
    break
  fi
  sleep 60
done
exec "$@" >>"$LOG" 2>&1

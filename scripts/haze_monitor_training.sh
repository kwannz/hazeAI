#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="${1:-haze_models/hazeai}"
INTERVAL="${2:-7200}"
TRAIN_LOG="${LOG_DIR}/train.log"
MONITOR_LOG="${LOG_DIR}/monitor.log"

mkdir -p "${LOG_DIR}"

while true; do
  ts="$(date -u "+%Y-%m-%dT%H:%M:%SZ")"
  if pgrep -f "haze.py train --model hazeai" >/dev/null 2>&1; then
    status="running"
  else
    status="stopped"
  fi

  if [[ -f "${TRAIN_LOG}" ]]; then
    last_line="$(tail -n 1 "${TRAIN_LOG}" | tr -d '\r' | sed 's/\"/\\\"/g')"
  else
    last_line=""
  fi
  printf '%s status=%s last_log="%s"\n' "${ts}" "${status}" "${last_line}" >> "${MONITOR_LOG}"
  sleep "${INTERVAL}"
done

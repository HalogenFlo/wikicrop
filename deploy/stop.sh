#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="${WIKICROP_SYSTEMD_SERVICE:-wikicrop-web.service}"
APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
PID_FILE="$APP_ROOT/logs/wikicrop-web.pid"

if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files "$SERVICE_NAME" >/dev/null 2>&1; then
  exec systemctl stop "$SERVICE_NAME"
fi

if [ ! -f "$PID_FILE" ]; then
  echo "Không tìm thấy PID file ($PID_FILE); dịch vụ chưa chạy."
  exit 0
fi

PID="$(cat "$PID_FILE")"
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
  kill "$PID"
  echo "Đã dừng WikiCrop Web (PID=$PID)."
else
  echo "Tiến trình PID=$PID không còn tồn tại."
fi
rm -f "$PID_FILE"

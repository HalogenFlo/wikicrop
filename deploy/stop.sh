#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
PID_FILE="$APP_ROOT/logs/wikicrop-web.pid"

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

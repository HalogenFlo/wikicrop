#!/usr/bin/env bash
set -euo pipefail

# Dừng WikiCrop Web: ưu tiên systemd nếu đang chạy qua unit, đồng thời hỗ trợ PID file rootless.
SERVICE_NAME="${WIKICROP_SYSTEMD_SERVICE:-wikicrop-web.service}"
APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
PID_FILE="$APP_ROOT/logs/wikicrop-web.pid"

STOPPED=0

if command -v systemctl >/dev/null 2>&1 \
  && [ -d /run/systemd/system ] \
  && [ "$(id -u)" -eq 0 ] \
  && { [ -f "/etc/systemd/system/$SERVICE_NAME" ] || systemctl list-unit-files "$SERVICE_NAME" 2>/dev/null | grep -Fq "$SERVICE_NAME"; }; then
  if systemctl is-active --quiet "$SERVICE_NAME" 2>/dev/null; then
    systemctl stop "$SERVICE_NAME"
    echo "Đã dừng systemd service $SERVICE_NAME."
    STOPPED=1
  fi
fi

if [ -f "$PID_FILE" ]; then
  PID="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$PID" ] && [[ "$PID" =~ ^[0-9]+$ ]] && kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null || true
    WAITED=0
    while kill -0 "$PID" 2>/dev/null && [ "$WAITED" -lt 15 ]; do
      sleep 1
      WAITED=$((WAITED + 1))
    done
    if kill -0 "$PID" 2>/dev/null; then
      kill -9 "$PID" 2>/dev/null || true
    fi
    echo "Đã dừng WikiCrop Web (PID=$PID)."
    STOPPED=1
  else
    echo "Tiến trình PID=${PID:-unknown} không còn tồn tại; dọn PID file."
  fi
  rm -f "$PID_FILE"
elif [ "$STOPPED" -eq 0 ]; then
  echo "Không tìm thấy PID file ($PID_FILE) và systemd service không hoạt động; dịch vụ chưa chạy."
fi

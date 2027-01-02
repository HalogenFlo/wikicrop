#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
SERVICE_NAME="${WIKICROP_SYSTEMD_SERVICE:-wikicrop-web.service}"

case "$APP_ROOT" in
  ""|"/"|"/home"|"/home/sv"|"/root"|"/tmp"|"/var"|"/etc"|"/usr"|"/opt")
    echo "Từ chối gỡ cài đặt đường dẫn không an toàn: '$APP_ROOT'" >&2
    exit 1
    ;;
esac

if [ -n "${HOME:-}" ] && [ "$APP_ROOT" = "$HOME" ]; then
  echo "Từ chối gỡ cài đặt trực tiếp thư mục HOME: '$APP_ROOT'" >&2
  exit 1
fi

if [ ! -d "$APP_ROOT" ]; then
  echo "Thư mục $APP_ROOT không tồn tại."
  exit 0
fi

if [ "${1:-}" != "--yes" ] && [ "${WIKICROP_CONFIRM_UNINSTALL:-0}" != "1" ]; then
  echo "Thao tác này sẽ xóa toàn bộ $APP_ROOT (không thể hoàn tác)." >&2
  echo "Chạy lại với --yes hoặc WIKICROP_CONFIRM_UNINSTALL=1 để xác nhận." >&2
  exit 2
fi

if [ -x "$APP_ROOT/stop.sh" ]; then
  "$APP_ROOT/stop.sh" || true
elif command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ] && [ "$(id -u)" -eq 0 ]; then
  systemctl stop "$SERVICE_NAME" || true
fi

PID_FILE="$APP_ROOT/logs/wikicrop-web.pid"
if [ -f "$PID_FILE" ]; then
  PID="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$PID" ] && [[ "$PID" =~ ^[0-9]+$ ]] && kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null || true
    sleep 1
    kill -9 "$PID" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
fi

if [ -f "/etc/systemd/system/$SERVICE_NAME" ] && [ -w "/etc/systemd/system" ]; then
  if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ] && [ "$(id -u)" -eq 0 ]; then
    systemctl disable "$SERVICE_NAME" || true
    rm -f "/etc/systemd/system/$SERVICE_NAME"
    systemctl daemon-reload || true
  else
    rm -f "/etc/systemd/system/$SERVICE_NAME"
  fi
fi

echo "Xóa $APP_ROOT..."
rm -rf "$APP_ROOT"
echo "Đã gỡ cài đặt $APP_ROOT."

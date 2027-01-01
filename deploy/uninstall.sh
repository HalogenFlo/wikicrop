#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
SERVICE_NAME="${WIKICROP_SYSTEMD_SERVICE:-wikicrop-web.service}"

if [ -z "$APP_ROOT" ] || [ "$APP_ROOT" = "/" ] || [ "$APP_ROOT" = "/home" ] || [ "$APP_ROOT" = "/home/sv" ]; then
  echo "Từ chối gỡ cài đặt đường dẫn không an toàn: '$APP_ROOT'" >&2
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
elif command -v systemctl >/dev/null 2>&1; then
  systemctl stop "$SERVICE_NAME" || true
fi

if [ -f "/etc/systemd/system/$SERVICE_NAME" ] && [ -w "/etc/systemd/system" ]; then
  systemctl disable "$SERVICE_NAME" || true
  rm -f "/etc/systemd/system/$SERVICE_NAME"
  systemctl daemon-reload || true
fi

echo "Xóa $APP_ROOT..."
rm -rf "$APP_ROOT"
echo "Đã gỡ cài đặt $APP_ROOT."

#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
if [ -x "$APP_ROOT/stop.sh" ]; then
  "$APP_ROOT/stop.sh" || true
fi
echo "Xóa $APP_ROOT (chú ý thao tác không thể hoàn tác)..."
rm -rf "$APP_ROOT"
echo "Đã gỡ cài đặt $APP_ROOT."

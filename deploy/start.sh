#!/usr/bin/env bash
set -euo pipefail

# Khởi động WikiCrop Web: ưu tiên systemd nếu khả dụng (root + unit đã cài),
# ngược lại tự động chạy nền rootless bằng nohup + PID file.
APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
SRC_DIR="$APP_ROOT/src"
PY_BIN="$APP_ROOT/py312-env/bin/python"
CLI_BIN="$APP_ROOT/py312-env/bin/wikicrop-kg"
BIN_DIR="$APP_ROOT/bin"
LOG_DIR="$APP_ROOT/logs"
PID_FILE="$LOG_DIR/wikicrop-web.pid"
LOG_FILE="$LOG_DIR/wikicrop-web.log"
SERVICE_NAME="${WIKICROP_SYSTEMD_SERVICE:-wikicrop-web.service}"

if command -v systemctl >/dev/null 2>&1 \
  && [ -d /run/systemd/system ] \
  && [ "$(id -u)" -eq 0 ] \
  && { [ -f "/etc/systemd/system/$SERVICE_NAME" ] || systemctl list-unit-files "$SERVICE_NAME" 2>/dev/null | grep -Fq "$SERVICE_NAME"; }; then
  exec systemctl start "$SERVICE_NAME"
fi

mkdir -p "$LOG_DIR"

if [ -f "$PID_FILE" ]; then
  OLD_PID="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$OLD_PID" ] && [[ "$OLD_PID" =~ ^[0-9]+$ ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "WikiCrop Web đang chạy (PID=$OLD_PID)."
    exit 0
  fi
  rm -f "$PID_FILE"
fi

if [ -f "$APP_ROOT/.env" ] && [ -r "$APP_ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1090,SC1091
  . "$APP_ROOT/.env"
  set +a
fi

HOST="${WIKICROP_WEB_HOST:-0.0.0.0}"
PORT="${WIKICROP_WEB_PORT:-8000}"
export PYTHONUNBUFFERED=1
export PATH="$APP_ROOT/py312-env/bin:$BIN_DIR:$PATH"

if [ -x "$CLI_BIN" ]; then
  CMD=("$CLI_BIN" serve --host "$HOST" --port "$PORT" --proxy-headers)
elif [ -x "$PY_BIN" ]; then
  CMD=("$PY_BIN" -m wikicrop_kg serve --host "$HOST" --port "$PORT" --proxy-headers)
else
  echo "Không tìm thấy $CLI_BIN hoặc $PY_BIN. Hãy chạy install_linux.sh trước." >&2
  exit 1
fi

if [ -d "$SRC_DIR" ]; then
  cd "$SRC_DIR"
else
  cd "$APP_ROOT"
fi

nohup "${CMD[@]}" >>"$LOG_FILE" 2>&1 </dev/null &
NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"

sleep 1
if ! kill -0 "$NEW_PID" 2>/dev/null; then
  rm -f "$PID_FILE"
  echo "Khởi động WikiCrop Web thất bại. Kiểm tra log tại: $LOG_FILE" >&2
  exit 1
fi

echo "Đã khởi động WikiCrop Web (rootless PID=$NEW_PID, http://$HOST:$PORT, log=$LOG_FILE)."

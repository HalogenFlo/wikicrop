#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
SRC_DIR="$APP_ROOT/src"
ENV_DIR="$APP_ROOT/py312-env"
MAMBA_BIN="$APP_ROOT/bin/micromamba"
LOG_DIR="$APP_ROOT/logs"
PID_FILE="$LOG_DIR/wikicrop-web.pid"
LOG_FILE="$LOG_DIR/wikicrop-web.log"

mkdir -p "$LOG_DIR"

if [ ! -f "$APP_ROOT/.env" ]; then
  echo "Thiếu tệp $APP_ROOT/.env. Vui lòng tạo từ .env.example trước khi khởi động." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source "$APP_ROOT/.env"
set +a

HOST="${WIKICROP_WEB_HOST:-0.0.0.0}"
PORT="${WIKICROP_WEB_PORT:-8000}"

if [ -f "$PID_FILE" ]; then
  OLD_PID="$(cat "$PID_FILE")"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "WikiCrop Web đã chạy sẵn (PID=$OLD_PID) tại $HOST:$PORT."
    exit 0
  fi
  rm -f "$PID_FILE"
fi

cd "$SRC_DIR"
nohup "$MAMBA_BIN" run -p "$ENV_DIR" wikicrop-kg serve --host "$HOST" --port "$PORT" >"$LOG_FILE" 2>&1 &
NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"
echo "Đã khởi chạy WikiCrop Web (PID=$NEW_PID) tại http://$HOST:$PORT (log: $LOG_FILE)"

#!/usr/bin/env bash
set -euo pipefail

# Cài đặt tự chứa WikiCrop-KG Web App tại /home/sv/wikicrop (không cần root/sudo/Docker)
APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
REPO_URL="${WIKICROP_REPO_URL:-https://github.com/HalogenFlo/wikicrop.git}"
SRC_DIR="$APP_ROOT/src"
ENV_DIR="$APP_ROOT/py312-env"
BIN_DIR="$APP_ROOT/bin"
LOG_DIR="$APP_ROOT/logs"
MAMBA_BIN="$BIN_DIR/micromamba"

mkdir -p "$APP_ROOT" "$BIN_DIR" "$LOG_DIR"

if [ ! -x "$MAMBA_BIN" ]; then
  if [ -x "/home/sv/plantdb/bin/micromamba" ]; then
    cp "/home/sv/plantdb/bin/micromamba" "$MAMBA_BIN"
    chmod +x "$MAMBA_BIN"
  else
    echo "Không tìm thấy micromamba. Vui lòng cài micromamba vào $MAMBA_BIN." >&2
    exit 1
  fi
fi

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone "$REPO_URL" "$SRC_DIR"
else
  git -C "$SRC_DIR" pull --ff-only
fi

if [ ! -d "$ENV_DIR" ]; then
  "$MAMBA_BIN" create -y -p "$ENV_DIR" -c conda-forge python=3.12 pip
fi

"$MAMBA_BIN" run -p "$ENV_DIR" pip install --no-cache-dir --upgrade pip
"$MAMBA_BIN" run -p "$ENV_DIR" pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
"$MAMBA_BIN" run -p "$ENV_DIR" pip install --no-cache-dir "transformers>=4.40" numpy
"$MAMBA_BIN" run -p "$ENV_DIR" pip install --no-cache-dir -e "$SRC_DIR[web]"

cp "$SRC_DIR/deploy/start.sh" "$APP_ROOT/start.sh"
cp "$SRC_DIR/deploy/stop.sh" "$APP_ROOT/stop.sh"
cp "$SRC_DIR/deploy/uninstall.sh" "$APP_ROOT/uninstall.sh"
chmod +x "$APP_ROOT/start.sh" "$APP_ROOT/stop.sh" "$APP_ROOT/uninstall.sh"

if [ ! -f "$APP_ROOT/.env" ]; then
  cp "$SRC_DIR/.env.example" "$APP_ROOT/.env"
  chmod 600 "$APP_ROOT/.env"
  echo "Đã tạo $APP_ROOT/.env (quyền 600). Hãy điền thông tin Neo4j rồi chạy $APP_ROOT/start.sh"
else
  chmod 600 "$APP_ROOT/.env"
  echo "Cài đặt hoàn tất. Chạy $APP_ROOT/start.sh để khởi động trên cổng 8000."
fi

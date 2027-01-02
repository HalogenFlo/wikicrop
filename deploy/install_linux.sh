#!/usr/bin/env bash
set -euo pipefail

# Cài đặt tự chứa WikiCrop-KG Web App (hỗ trợ cả rootless nohup+PID file lẫn systemd khi có quyền root)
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
  elif command -v micromamba >/dev/null 2>&1; then
    cp "$(command -v micromamba)" "$MAMBA_BIN"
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

# Cài đặt tùy chọn AI Local (ưu tiên llama-server dynamic CPU SIMD; không làm gãy cài đặt nếu thiếu)
mkdir -p "$APP_ROOT/models" "$BIN_DIR"
if [ ! -x "$BIN_DIR/llama-server" ] && [ -n "${WIKICROP_LLAMA_CPP_URL:-}" ] && [ -n "${WIKICROP_LLAMA_CPP_SHA256:-}" ]; then
  if [[ "$WIKICROP_LLAMA_CPP_URL" != https://github.com/ggml-org/llama.cpp/releases/* ]]; then
    echo "[CẢNH BÁO] Từ chối URL llama.cpp không thuộc release chính thức ggml-org/llama.cpp." >&2
  else
    TMP_ARCHIVE="$(mktemp)"
    TMP_EXTRACT="$(mktemp -d)"
    trap 'rm -rf "$TMP_ARCHIVE" "$TMP_EXTRACT"' EXIT
    if curl -fsSL --proto '=https' --tlsv1.2 "$WIKICROP_LLAMA_CPP_URL" -o "$TMP_ARCHIVE"; then
      echo "${WIKICROP_LLAMA_CPP_SHA256}  ${TMP_ARCHIVE}" | sha256sum -c - || {
        echo "[CẢNH BÁO] SHA-256 llama.cpp không khớp; bỏ qua cài đặt llama-server." >&2
        rm -f "$TMP_ARCHIVE"
      }
      if [ -f "$TMP_ARCHIVE" ]; then
        if tar -tzf "$TMP_ARCHIVE" | grep -qE '(^|/)\.\.(/|$|^/)'; then
          echo "[CẢNH BÁO] Phát hiện đường dẫn không an toàn trong archive llama.cpp; hủy giải nén." >&2
        else
          tar -xzf "$TMP_ARCHIVE" -C "$TMP_EXTRACT" --no-same-owner || true
          FOUND_BIN="$(find "$TMP_EXTRACT" -maxdepth 3 -type f -name 'llama-server' | head -n 1 || true)"
          if [ -n "$FOUND_BIN" ]; then
            FOUND_DIR="$(dirname "$FOUND_BIN")"
            cp -f "$FOUND_DIR"/llama-server "$BIN_DIR/"
            find "$FOUND_DIR" -maxdepth 1 -type f -name '*.so*' -exec cp -f {} "$BIN_DIR/" \;
            chmod +x "$BIN_DIR/llama-server"
            echo "Đã cài đặt llama-server xác thực tại $BIN_DIR/llama-server."
          fi
        fi
      fi
    else
      echo "[CẢNH BÁO] Không tải được llama.cpp release; tiếp tục thử wheel hoặc fallback tất định." >&2
    fi
    rm -rf "$TMP_ARCHIVE" "$TMP_EXTRACT"
    trap - EXIT
  fi
elif [ ! -x "$BIN_DIR/llama-server" ]; then
  echo "[GHI CHÚ] Chưa đặt WIKICROP_LLAMA_CPP_URL + WIKICROP_LLAMA_CPP_SHA256 (release ggml-org/llama.cpp@b13494); hệ thống sẽ thử prebuilt wheel hoặc fallback tất định." >&2
fi

if ! "$MAMBA_BIN" run -p "$ENV_DIR" pip install --no-cache-dir --only-binary=:all: \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
  "llama-cpp-python>=0.3.0"; then
  echo "[CẢNH BÁO] Không cài được prebuilt wheel llama-cpp-python; nếu có $BIN_DIR/llama-server hệ thống vẫn dùng AI local, ngược lại tự fallback tất định." >&2
fi

cp "$SRC_DIR/deploy/start.sh" "$APP_ROOT/start.sh"
cp "$SRC_DIR/deploy/stop.sh" "$APP_ROOT/stop.sh"
cp "$SRC_DIR/deploy/uninstall.sh" "$APP_ROOT/uninstall.sh"
cp "$SRC_DIR/deploy/sync_server.sh" "$APP_ROOT/sync_server.sh"
chmod +x "$APP_ROOT/start.sh" "$APP_ROOT/stop.sh" "$APP_ROOT/uninstall.sh" "$APP_ROOT/sync_server.sh"

SERVICE_NAME="${WIKICROP_SYSTEMD_SERVICE:-wikicrop-web.service}"
if [ -f "$SRC_DIR/deploy/wikicrop-web.service" ]; then
  if [ "$APP_ROOT" = "/home/sv/wikicrop" ]; then
    cp "$SRC_DIR/deploy/wikicrop-web.service" "$APP_ROOT/$SERVICE_NAME"
  else
    sed "s|/home/sv/wikicrop|$APP_ROOT|g" "$SRC_DIR/deploy/wikicrop-web.service" > "$APP_ROOT/$SERVICE_NAME"
  fi
  if [ -d /etc/systemd/system ] \
    && [ -w /etc/systemd/system ] \
    && command -v systemctl >/dev/null 2>&1 \
    && [ -d /run/systemd/system ] \
    && [ "$(id -u)" -eq 0 ]; then
    cp "$APP_ROOT/$SERVICE_NAME" "/etc/systemd/system/$SERVICE_NAME"
    systemctl daemon-reload
    systemctl enable "$SERVICE_NAME" || true
  else
    echo "[GHI CHÚ] Chế độ rootless sẽ dùng $APP_ROOT/start.sh (nohup + PID file). Nếu muốn dùng systemd, sao chép $APP_ROOT/$SERVICE_NAME vào /etc/systemd/system/$SERVICE_NAME rồi chạy: systemctl daemon-reload && systemctl enable --now $SERVICE_NAME"
  fi
fi

if [ ! -f "$APP_ROOT/.env" ]; then
  if [ -f "$SRC_DIR/.env.example" ]; then
    cp "$SRC_DIR/.env.example" "$APP_ROOT/.env"
    chmod 600 "$APP_ROOT/.env"
    echo "Đã tạo $APP_ROOT/.env (quyền 600). Hãy điền thông tin Neo4j rồi chạy $APP_ROOT/start.sh"
  else
    echo "[CẢNH BÁO] Không tìm thấy $SRC_DIR/.env.example; hãy tạo $APP_ROOT/.env thủ công trước khi chạy $APP_ROOT/start.sh" >&2
  fi
else
  chmod 600 "$APP_ROOT/.env"
  echo "Cài đặt hoàn tất. Chạy $APP_ROOT/start.sh để khởi động trên cổng 8000."
fi

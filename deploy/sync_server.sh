#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
SRC_DIR="$APP_ROOT/src"
MODELS_DIR="$APP_ROOT/models"
PY_BIN="$APP_ROOT/py312-env/bin/python"
SERVICE_NAME="${WIKICROP_SYSTEMD_SERVICE:-wikicrop-web.service}"
WEB_PORT="${WIKICROP_WEB_PORT:-8000}"
REL_BASE="${WIKICROP_SLM_RELEASE_BASE:-https://github.com/HalogenFlo/wikicrop/releases/download/v7.11.0-slm}"

GGUF_NAME="${WIKICROP_SLM_GGUF_NAME:-qwen3-1.7b-nothink-v711-wikicrop-q4_k_m.gguf}"
GGUF_SHA="${WIKICROP_SLM_GGUF_SHA256:-5c9d704dbf51951b6ba60e5b5975f1d7b528c1e82c092f65cd75ed7f771dc3a3}"
PTR_NAME="${WIKICROP_SLM_PTR_NAME:-active_slm.json}"
PTR_SHA="${WIKICROP_SLM_PTR_SHA256:-1bbcfbe3f2bb051a0d1072fc554303934b757def5c348479fb9a1d3f9097adb8}"

mkdir -p "$MODELS_DIR"

BACKUP_DIR="$(mktemp -d)"
PREV_HEAD=""
if [ -d "$SRC_DIR/.git" ]; then
  PREV_HEAD="$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || true)"
fi

cleanup_tmp() {
  rm -f "$MODELS_DIR/$GGUF_NAME.tmp" "$MODELS_DIR/$PTR_NAME.tmp"
  rm -rf "$BACKUP_DIR"
}
trap cleanup_tmp EXIT

use_systemd() {
  command -v systemctl >/dev/null 2>&1 \
    && [ -d /run/systemd/system ] \
    && [ "$(id -u)" -eq 0 ] \
    && { [ -f "/etc/systemd/system/$SERVICE_NAME" ] || systemctl list-unit-files "$SERVICE_NAME" 2>/dev/null | grep -Fq "$SERVICE_NAME"; }
}

restart_service() {
  if use_systemd; then
    systemctl restart "$SERVICE_NAME"
  elif [ -x "$APP_ROOT/stop.sh" ] && [ -x "$APP_ROOT/start.sh" ]; then
    "$APP_ROOT/stop.sh"
    sleep 1
    "$APP_ROOT/start.sh"
  else
    echo "ERROR: Neither systemd unit $SERVICE_NAME nor $APP_ROOT/start.sh found." >&2
    return 1
  fi
}

rollback_sync() {
  echo "[ROLLBACK] Restoring previous state after failed sync/healthcheck..." >&2
  if [ -f "$BACKUP_DIR/$PTR_NAME" ]; then
    cp -f "$BACKUP_DIR/$PTR_NAME" "$MODELS_DIR/$PTR_NAME"
  fi
  for script in start.sh stop.sh uninstall.sh; do
    if [ -f "$BACKUP_DIR/$script" ]; then
      cp -f "$BACKUP_DIR/$script" "$APP_ROOT/$script"
      chmod +x "$APP_ROOT/$script"
    fi
  done
  if [ -f "$BACKUP_DIR/$SERVICE_NAME" ] && [ -w /etc/systemd/system ]; then
    cp -f "$BACKUP_DIR/$SERVICE_NAME" "/etc/systemd/system/$SERVICE_NAME"
    if use_systemd; then
      systemctl daemon-reload || true
    fi
  fi
  if [ "${WIKICROP_SYNC_PULL:-0}" = "1" ] && [ -n "$PREV_HEAD" ] && [ -d "$SRC_DIR/.git" ]; then
    CUR_HEAD="$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || true)"
    if [ -n "$CUR_HEAD" ] && [ "$CUR_HEAD" != "$PREV_HEAD" ]; then
      git -C "$SRC_DIR" reset --hard "$PREV_HEAD" || true
    fi
  fi
  restart_service || true
}

if [ -f "$MODELS_DIR/$PTR_NAME" ]; then
  cp -f "$MODELS_DIR/$PTR_NAME" "$BACKUP_DIR/$PTR_NAME"
fi
for script in start.sh stop.sh uninstall.sh; do
  if [ -f "$APP_ROOT/$script" ]; then
    cp -f "$APP_ROOT/$script" "$BACKUP_DIR/$script"
  fi
done
if [ -f "/etc/systemd/system/$SERVICE_NAME" ]; then
  cp -f "/etc/systemd/system/$SERVICE_NAME" "$BACKUP_DIR/$SERVICE_NAME"
fi

if [ "${WIKICROP_SYNC_PULL:-0}" = "1" ] && [ -d "$SRC_DIR/.git" ]; then
  echo "[0/5] Pulling latest git changes..."
  git -C "$SRC_DIR" pull --ff-only
fi

echo "[1/5] Checking $GGUF_NAME..."
if [ -f "$MODELS_DIR/$GGUF_NAME" ] && echo "$GGUF_SHA  $MODELS_DIR/$GGUF_NAME" | sha256sum -c - >/dev/null 2>&1; then
  echo "  Already present with verified SHA-256."
else
  echo "  Downloading $GGUF_NAME..."
  curl -fL --proto '=https' --tlsv1.2 --retry 3 "$REL_BASE/$GGUF_NAME" -o "$MODELS_DIR/$GGUF_NAME.tmp"
  echo "$GGUF_SHA  $MODELS_DIR/$GGUF_NAME.tmp" | sha256sum -c -
  mv -f "$MODELS_DIR/$GGUF_NAME.tmp" "$MODELS_DIR/$GGUF_NAME"
fi

echo "[2/5] Downloading and verifying $PTR_NAME..."
curl -fL --proto '=https' --tlsv1.2 --retry 3 "$REL_BASE/$PTR_NAME" -o "$MODELS_DIR/$PTR_NAME.tmp"
echo "$PTR_SHA  $MODELS_DIR/$PTR_NAME.tmp" | sha256sum -c -
mv -f "$MODELS_DIR/$PTR_NAME.tmp" "$MODELS_DIR/$PTR_NAME"

echo "[3/5] Syncing service scripts..."
for script in start.sh stop.sh uninstall.sh; do
  if [ -f "$SRC_DIR/deploy/$script" ]; then
    cp -f "$SRC_DIR/deploy/$script" "$APP_ROOT/$script.tmp"
    chmod +x "$APP_ROOT/$script.tmp"
    mv -f "$APP_ROOT/$script.tmp" "$APP_ROOT/$script"
  fi
done
if [ -f "$SRC_DIR/deploy/sync_server.sh" ]; then
  cp -f "$SRC_DIR/deploy/sync_server.sh" "$APP_ROOT/sync_server.sh.tmp"
  chmod +x "$APP_ROOT/sync_server.sh.tmp"
  mv -f "$APP_ROOT/sync_server.sh.tmp" "$APP_ROOT/sync_server.sh"
fi
if [ -f "$SRC_DIR/deploy/wikicrop-web.service" ] \
  && [ -d /etc/systemd/system ] \
  && [ -w /etc/systemd/system ] \
  && command -v systemctl >/dev/null 2>&1 \
  && [ -d /run/systemd/system ] \
  && [ "$(id -u)" -eq 0 ]; then
  if [ "$APP_ROOT" = "/home/sv/wikicrop" ]; then
    cp -f "$SRC_DIR/deploy/wikicrop-web.service" "/etc/systemd/system/$SERVICE_NAME"
  else
    sed "s|/home/sv/wikicrop|$APP_ROOT|g" "$SRC_DIR/deploy/wikicrop-web.service" > "/etc/systemd/system/$SERVICE_NAME"
  fi
  systemctl daemon-reload
fi

echo "[4/5] Restarting WikiCrop Web service..."
if ! restart_service; then
  rollback_sync
  exit 1
fi

echo "[5/5] Verifying /api/health, static assets, and Q1/Q2/Q3..."
GIT_HEAD="unknown"
if [ -d "$SRC_DIR/.git" ]; then
  GIT_HEAD="$(git -C "$SRC_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi
export WIKICROP_SYNC_GIT_HEAD="$GIT_HEAD"
export WIKICROP_CHECK_PORT="$WEB_PORT"

if [ ! -x "$PY_BIN" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
  else
    echo "ERROR: Python binary not found at $PY_BIN" >&2
    rollback_sync
    exit 1
  fi
fi

if ! "$PY_BIN" - <<'PYEOF'
import json
import os
import re
import sys
import time
import urllib.request

port = os.environ.get("WIKICROP_CHECK_PORT", "8000")
base_url = f"http://127.0.0.1:{port}"

health = None
for _ in range(30):
    try:
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=5) as r:
            if r.status == 200:
                health = json.loads(r.read().decode("utf-8"))
                break
    except Exception:
        time.sleep(2)

if health is None:
    print("ERROR: /api/health did not become ready within 60s", file=sys.stderr)
    sys.exit(1)

local_ai = health.get("local_ai") or {}
print(f"GIT_HEAD={os.environ.get('WIKICROP_SYNC_GIT_HEAD')}")
print("HEALTH_STATUS=", health.get("status"), "NEO4J=", health.get("neo4j_connected"), "DB=", health.get("database"))
print("LOCAL_AI=", json.dumps(local_ai, ensure_ascii=False))

with urllib.request.urlopen(f"{base_url}/", timeout=10) as r:
    html = r.read().decode("utf-8", errors="ignore")
assets = re.findall(r"(?:app\.js|styles\.css)\?v=\d+", html)
print("ASSETS=", assets)

if local_ai.get("is_v711_model") is not True:
    print("ERROR: local_ai.is_v711_model is not True", file=sys.stderr)
    sys.exit(2)

def ask(q: str, ai: bool):
    t0 = time.time()
    req = urllib.request.Request(
        f"{base_url}/api/ask",
        data=json.dumps({"query": q, "use_local_ai": ai}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=150) as r:
        return r.status, round(time.time() - t0, 1), json.loads(r.read().decode("utf-8"))

failed = False
for label, q, ai in (
    ("Q1", "Cây ăn quả nhiệt đới", False),
    ("Q2_AI_ON", "Giống lúa Đài Thơm 8 có năng suất bao nhiêu tấn/ha?", True),
    ("Q3_CMP", "So sánh năng suất và thời gian sinh trưởng của lúa ST25 và OM5451", False),
):
    st, dt, d = ask(q, ai)
    paras = d.get("summary_paragraphs") or []
    txt = " ".join(str(p) for p in paras if p) if paras else str(d.get("answer") or "")
    print(f"{label} st={st} dt={dt}s status={d.get('status')} wlinks={len(d.get('wiki_links') or [])}")
    print("  TEXT:", txt[:220])
    if st != 200:
        failed = True

if failed:
    sys.exit(3)
PYEOF
then
  rollback_sync
  exit 1
fi

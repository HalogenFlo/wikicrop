#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${WIKICROP_HOME:-/home/sv/wikicrop}"
SRC_DIR="$APP_ROOT/src"
MODELS_DIR="$APP_ROOT/models"
PY_BIN="$APP_ROOT/py312-env/bin/python"
SERVICE_NAME="${WIKICROP_SYSTEMD_SERVICE:-wikicrop-web.service}"
REL_BASE="${WIKICROP_SLM_RELEASE_BASE:-https://github.com/HalogenFlo/wikicrop/releases/download/v7.11.0-slm}"

GGUF_NAME="${WIKICROP_SLM_GGUF_NAME:-qwen3-1.7b-nothink-v711-wikicrop-q4_k_m.gguf}"
GGUF_SHA="${WIKICROP_SLM_GGUF_SHA256:-5c9d704dbf51951b6ba60e5b5975f1d7b528c1e82c092f65cd75ed7f771dc3a3}"
PTR_NAME="${WIKICROP_SLM_PTR_NAME:-active_slm.json}"
PTR_SHA="${WIKICROP_SLM_PTR_SHA256:-1bbcfbe3f2bb051a0d1072fc554303934b757def5c348479fb9a1d3f9097adb8}"

mkdir -p "$MODELS_DIR"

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
if [ -f "$SRC_DIR/deploy/wikicrop-web.service" ] && [ -d /etc/systemd/system ] && [ -w /etc/systemd/system ]; then
  cp "$SRC_DIR/deploy/wikicrop-web.service" "/etc/systemd/system/$SERVICE_NAME"
  systemctl daemon-reload
fi

echo "[4/5] Restarting WikiCrop Web service..."
if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files "$SERVICE_NAME" 2>/dev/null | grep -Fq "$SERVICE_NAME"; then
  systemctl restart "$SERVICE_NAME"
elif [ -x "$APP_ROOT/stop.sh" ] && [ -x "$APP_ROOT/start.sh" ]; then
  "$APP_ROOT/stop.sh"
  sleep 1
  "$APP_ROOT/start.sh"
else
  echo "ERROR: Neither systemd unit $SERVICE_NAME nor $APP_ROOT/start.sh found." >&2
  exit 1
fi

echo "[5/5] Verifying /api/health, static assets, and Q1/Q2/Q3..."
GIT_HEAD="$(git -C "$SRC_DIR" rev-parse --short HEAD)"
export WIKICROP_SYNC_GIT_HEAD="$GIT_HEAD"

"$PY_BIN" - <<'PYEOF'
import json
import os
import re
import sys
import time
import urllib.request

health = None
for _ in range(30):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=5) as r:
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

with urllib.request.urlopen("http://127.0.0.1:8000/", timeout=10) as r:
    html = r.read().decode("utf-8", errors="ignore")
assets = re.findall(r"(?:app\.js|styles\.css)\?v=\d+", html)
print("ASSETS=", assets)

if local_ai.get("is_v711_model") is not True:
    print("ERROR: local_ai.is_v711_model is not True", file=sys.stderr)
    sys.exit(2)

def ask(q: str, ai: bool):
    t0 = time.time()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/api/ask",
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

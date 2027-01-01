#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="${WIKICROP_SYSTEMD_SERVICE:-wikicrop-web.service}"

if ! command -v systemctl >/dev/null 2>&1; then
  echo "systemctl is required to manage WikiCrop Web." >&2
  exit 1
fi

exec systemctl start "$SERVICE_NAME"

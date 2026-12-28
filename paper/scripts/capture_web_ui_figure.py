"""Capture a high-DPI screenshot of the live WikiCrop-KG v7.0 web UI answering a multi-hop query."""

from __future__ import annotations

import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn
from PIL import Image
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "paper" / "figures"
OUT_PATH = FIG_DIR / "fig_ui_wikicrop_v7.png"

DEFAULT_QUERY = "Lúa ST25 và lúa OM5451 có năng suất, thời gian sinh trưởng và khả năng kháng bệnh như thế nào?"
VIEWPORT_W = 1360
VIEWPORT_H = 900
DPR = 2


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(url: str, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.6)
    raise RuntimeError(f"Server did not become healthy at {url}: {last_err}")


def main() -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from wikicrop_kg.web.app import create_app

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        _wait_for_health(f"{base_url}/api/health", timeout_s=90.0)
        print(f"[web] server healthy at {base_url}")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
                device_scale_factor=DPR,
                color_scheme="light",
            )
            page = context.new_page()
            page.goto(base_url, wait_until="domcontentloaded", timeout=30000)

            page.wait_for_function(
                """() => {
                    const pill = document.getElementById('health-pill');
                    return pill && !pill.classList.contains('is-loading');
                }""",
                timeout=45000,
            )
            health_text = page.locator("#health-text").inner_text().strip()
            print(f"[web] health_text={health_text}")

            toggle = page.locator("#use-ai-toggle")
            if not toggle.is_checked():
                toggle.check()
            print(f"[web] ai_toggle_checked={toggle.is_checked()}")

            page.locator("#query-input").fill(DEFAULT_QUERY)
            page.locator("#ask-submit").click()

            page.wait_for_function(
                """() => {
                    const res = document.getElementById('qa-results');
                    const body = document.getElementById('answer-body');
                    const svg = document.querySelector('#subtab-graph svg');
                    const btn = document.getElementById('ask-submit');
                    return res && !res.classList.contains('hidden')
                        && body && body.innerText.trim().length > 40
                        && svg && svg.querySelectorAll('circle, ellipse, rect, path').length > 3
                        && btn && !btn.disabled;
                }""",
                timeout=120000,
            )
            page.wait_for_timeout(1800)

            answer_preview = page.locator("#answer-body").inner_text().strip().replace("\n", " ")[:220]
            badge_text = page.locator("#answer-mode-badge").inner_text().strip()
            svg_nodes = page.evaluate(
                "document.querySelectorAll('#subtab-graph svg g.node, #subtab-graph svg circle, #subtab-graph svg rect').length"
            )
            print(f"[web] badge={badge_text} | svg_shapes={svg_nodes}")
            print(f"[web] answer_preview={answer_preview}")

            page.evaluate("window.scrollTo(0, 0)")
            page.mouse.move(5, 5)
            page.wait_for_timeout(300)

            tmp_path = OUT_PATH.with_suffix(".tmp.png")
            page.screenshot(path=str(tmp_path), full_page=False)
            browser.close()

        with Image.open(tmp_path) as im:
            im.convert("RGB").save(OUT_PATH, dpi=(300, 300))
        tmp_path.unlink(missing_ok=True)
        with Image.open(OUT_PATH) as im:
            print(f"[web] saved {OUT_PATH} ({im.width}x{im.height} @ 300 dpi)")
    finally:
        server.should_exit = True
        thread.join(timeout=10)


if __name__ == "__main__":
    main()

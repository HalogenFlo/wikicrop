"""Kiểm thử E2E trình duyệt Playwright cho giao diện Web WikiCrop-KG v6.5 (2 cột, SVG radial, zoom/pan, modal, refusal)."""

from __future__ import annotations

import socket
import threading
import time
from typing import Any, Self

import pytest
import uvicorn
from playwright.sync_api import sync_playwright

from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def data(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class _FakeSession:
    def __init__(self, runner) -> None:
        self._runner = runner

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def run(self, cypher: str, **params: Any) -> _FakeResult:
        return _FakeResult(self._runner(cypher, params))


class _FakeDriver:
    def __init__(self, runner) -> None:
        self._runner = runner

    def session(self, database: str | None = None) -> _FakeSession:
        return _FakeSession(self._runner)


def _mock_neo4j_runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    if "RETURN 1 AS ok" in cypher:
        return [{"ok": 1}]
    if "AS pages" in cypher or ("TaiLieuNguon" in cypher and "count" in cypher):
        return [{"pages": 422, "text_units": 4932, "crops": 164, "varieties": 737, "facts": 13816, "communities": 147, "relationships": 101373}]
    if "u.unit_id IN $unit_ids" in cypher:
        return [{
            "unit_id": uid,
            "page_id": 10,
            "page_title": "Lúa ST25",
            "page_type": "taxon_or_crop",
            "section_path": "Đặc điểm",
            "unit_index": 1,
            "is_ref": False,
            "is_quarantined": False,
            "is_excluded": False,
            "clean_text": "Giống lúa ST25 đạt năng suất trung bình 6,5 - 7,5 tấn/ha với thời gian sinh trưởng từ 95 - 105 ngày và kháng bệnh đạo ôn ổn định.",
        } for uid in (params.get("unit_ids") or [])]
    if "{unit_id: $unit_id}" in cypher:
        return [{
            "unit_id": params.get("unit_id", "u:10:0001"),
            "page_title": "Lúa ST25",
            "section_path": "Đặc điểm",
            "clean_text": "Giống lúa ST25 đạt năng suất trung bình 6,5 - 7,5 tấn/ha với thời gian sinh trưởng từ 95 - 105 ngày.",
            "source_quarantined": False,
            "prev_unit": {"unit_id": "u:10:0000", "clean_text": "ST25 là giống lúa thơm đặc sản Sóc Trăng."},
            "next_unit": {"unit_id": "u:10:0002", "clean_text": "Khả năng kháng bệnh đạo ôn ổn định."},
        }]
    if "entity_key" in cypher and "$entity_key" in cypher:
        return [{
            "entity_key": params.get("entity_key", "variety:lua:st25"),
            "nhan": ["ThucTheCayTrong", "GiongCay"],
            "label": "GiongCay",
            "ten": "Lúa ST25",
            "cach_goi": ["ST25"],
            "mo_ta": "Giống lúa thơm đặc sản do nhóm Hồ Quang Cua chọn tạo.",
        }]
    if "FULLTEXT" in cypher or "SEARCH n IN" in cypher:
        return []
    return []


class _MockEngine:
    def answer(self, query: str, mode: str = "hybrid", top_k: int = 8, include_context: bool = False, **_: Any) -> dict[str, Any]:
        return {
            "mode_used": "hybrid",
            "answer": "Lúa ST25 là giống lúa thơm đặc sản do nhóm Hồ Quang Cua chọn tạo tại Sóc Trăng.",
            "citations": [
                {
                    "source_id": "u:10:0001",
                    "page_title": "Lúa ST25",
                    "quote": "năng suất trung bình 6,5 - 7,5 tấn/ha với thời gian sinh trưởng từ 95 - 105 ngày",
                }
            ],
            "refused": False,
            "entities_used": ["Lúa ST25"],
            "communities_used": [],
            "context": {
                "entities": [
                    {"entity_key": "variety:lua:st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
                    {"entity_key": "author:ho_quang_cua", "label": "TacGiaDonVi", "ten": "Hồ Quang Cua", "cach_goi": []},
                    {"entity_key": "place:soc_trang", "label": "DiaDanh", "ten": "Sóc Trăng", "cach_goi": []},
                    {"entity_key": "pest:dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn", "cach_goi": []},
                    {"entity_key": "taxon:lua_thom", "label": "PhanNhomGiong", "ten": "Lúa thơm", "cach_goi": []},
                ],
                "facts": [
                    {
                        "fact_id": "f:st25:ns",
                        "fact_type": "QuanSatTinhTrang",
                        "subject_key": "variety:lua:st25",
                        "subject_name": "Lúa ST25",
                        "trait_name": "Năng suất",
                        "raw_value": "6,5 - 7,5",
                        "unit_raw": "tấn/ha",
                        "evidence": [{"unit_id": "u:10:0001", "page_title": "Lúa ST25", "quote": "năng suất trung bình 6,5 - 7,5 tấn/ha"}],
                    },
                    {
                        "fact_id": "f:st25:tgst",
                        "fact_type": "QuanSatTinhTrang",
                        "subject_key": "variety:lua:st25",
                        "subject_name": "Lúa ST25",
                        "trait_name": "Thời gian sinh trưởng",
                        "raw_value": "95 - 105",
                        "unit_raw": "ngày",
                        "evidence": [{"unit_id": "u:10:0001", "page_title": "Lúa ST25", "quote": "thời gian sinh trưởng từ 95 - 105 ngày"}],
                    },
                ],
                "relationships": [
                    {"src_key": "variety:lua:st25", "src_name": "Lúa ST25", "src_labels": ["GiongCay"], "rel_type": "DUOC_CHON_TAO_BOI", "dst_key": "author:ho_quang_cua", "dst_name": "Hồ Quang Cua", "dst_labels": ["TacGiaDonVi"]},
                    {"src_key": "variety:lua:st25", "src_name": "Lúa ST25", "src_labels": ["GiongCay"], "rel_type": "CO_XUAT_XU_TU", "dst_key": "place:soc_trang", "dst_name": "Sóc Trăng", "dst_labels": ["DiaDanh"]},
                    {"src_key": "variety:lua:st25", "src_name": "Lúa ST25", "src_labels": ["GiongCay"], "rel_type": "KHANG", "dst_key": "pest:dao_on", "dst_name": "Bệnh đạo ôn", "dst_labels": ["SauBenh"]},
                    {"src_key": "variety:lua:st25", "src_name": "Lúa ST25", "src_labels": ["GiongCay"], "rel_type": "THUOC_PHAN_LOAI", "dst_key": "taxon:lua_thom", "dst_name": "Lúa thơm", "dst_labels": ["PhanNhomGiong"]},
                ],
                "text_units": [
                    {
                        "chunk_id": "u:10:0001",
                        "trang_nguon": "Lúa ST25",
                        "noi_dung": "Giống lúa ST25 đạt năng suất trung bình 6,5 - 7,5 tấn/ha với thời gian sinh trưởng từ 95 - 105 ngày và kháng bệnh đạo ôn ổn định.",
                        "score": 0.94,
                    }
                ],
                "communities": [],
            },
        }


class _MockSLMBackend:
    model_name = "mock-v65"

    def is_available(self) -> bool:
        return True

    def status(self) -> dict[str, Any]:
        return {"enabled": True, "available": True, "model_name": "mock-v65"}

    def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
        if "[VERIFY_PREMISE]" in system_prompt:
            if "cạo mủ" in user_prompt.lower() and "đậu hà lan" in user_prompt.lower():
                return '{"verdict":"FALSE_PREMISE","reason":"Đậu Hà Lan không phải cây lấy mủ."}', "ok", 8.0
            return '{"verdict":"VALID"}', "ok", 6.0
        return None, "skipped", 0.0


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def live_test_url():
    port = _pick_free_port()
    app = create_app(
        engine=_MockEngine(),
        explorer=Neo4jExplorer(_FakeDriver(_mock_neo4j_runner), "99ccf254"),
        local_ai_backend=_MockSLMBackend(),
    )
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(cfg)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    th.join(timeout=5)


def test_playwright_web_ui_two_column_graph_modal_and_refusal(live_test_url: str) -> None:
    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(live_test_url, wait_until="networkidle")
        assert page.locator(".brand-title").inner_text().strip() == "WikiCrop"
        assert page.locator("#health-pill").is_visible()
        health_txt = page.locator("#health-text").inner_text()
        assert "422 bài viết" in health_txt
        assert "164 cây trồng" in health_txt
        assert "737 giống" in health_txt
        assert "Neo4j" not in health_txt
        assert "Online" not in health_txt
        assert page.locator("#health-pill .dot").count() == 0
        graph_heading = page.locator(".graph-panel h2").inner_text()
        assert graph_heading.strip() == "Sơ đồ quan hệ"
        assert "Neo4j" not in graph_heading

        # Submit valid query
        page.fill("#query-input", "Giống lúa ST25 có năng suất, thời gian sinh trưởng và đặc tính kháng bệnh như thế nào?")
        page.click("#ask-submit")
        page.wait_for_selector("#qa-results:not(.hidden)", timeout=10000)
        page.wait_for_selector(".specs-table", timeout=10000)

        # 2-column grid layout & key widgets
        assert page.locator(".qa-grid").is_visible()
        assert page.locator(".qa-col-left").is_visible()
        assert page.locator(".qa-col-right").is_visible()
        assert page.locator(".subtab").count() == 2
        assert page.locator('.subtab[data-subtab="entities"]').count() == 0
        assert page.locator(".specs-table").is_visible()
        assert page.locator(".cite-sup").count() >= 1
        assert page.locator(".excerpt-card mark").count() >= 1
        badge_txt = page.locator("#answer-mode-badge").inner_text()
        assert "Kết hợp" not in badge_txt
        assert "AI Local" not in badge_txt
        assert "u:" not in page.locator("#excerpts-list").inner_text()

        # SVG radial graph + legend + zoom control changes transform
        assert page.locator("#qa-graph-canvas svg .svg-node").count() >= 4
        assert page.locator("#qa-graph-canvas svg path").count() >= 3
        assert page.locator("#qa-graph-legend .legend-item").count() >= 3
        vp = page.locator("#qa-graph-canvas [id^='kg-viewport']")
        tf_before = vp.get_attribute("transform") or ""
        page.click('.graph-ctrl-btn[data-zoom="in"]')
        tf_after = vp.get_attribute("transform") or ""
        assert tf_after != tf_before
        page.click('.graph-ctrl-btn[data-zoom="reset"]')

        # Open & close passage context modal
        page.click(".btn-view-passage")
        page.wait_for_selector("#passage-modal:not(.hidden)", timeout=5000)
        assert "Đoạn liền trước" in page.locator("#modal-body").inner_text()
        page.click("#modal-close")
        assert page.locator("#passage-modal").evaluate("el => el.classList.contains('hidden')")

        # Edge labels are rendered on the graph
        assert page.locator("#qa-graph-canvas svg .svg-edge-label").count() >= 3

        # Single-click SVG node selects it and highlights direct 1-hop relations inside the graph
        first_node = page.locator("#qa-graph-canvas .svg-node").first
        first_rect = first_node.locator("rect")
        x_before = float(first_rect.get_attribute("x"))
        y_before = float(first_rect.get_attribute("y"))
        first_node.click()
        page.wait_for_selector("#qa-graph-canvas .svg-node.is-selected", timeout=5000)
        assert page.locator("#qa-graph-canvas .graph-selection-bar:not(.hidden)").is_visible()
        assert page.locator("#qa-graph-canvas .svg-edge.is-matched").count() >= 1

        # Drag SVG node -> updates its position live
        box = first_node.bounding_box()
        assert box is not None
        cx_n = box["x"] + box["width"] / 2
        cy_n = box["y"] + box["height"] / 2
        page.mouse.move(cx_n, cy_n)
        page.mouse.down()
        page.mouse.move(cx_n + 45, cy_n + 30, steps=5)
        page.mouse.up()
        x_after = float(first_rect.get_attribute("x"))
        y_after = float(first_rect.get_attribute("y"))
        assert abs(x_after - x_before) > 10 or abs(y_after - y_before) > 10

        # Click "Xem hồ sơ" inside selection bar -> switches to Explore Neo4j view
        page.click("#qa-graph-canvas [data-open-entity-key]")
        page.wait_for_selector("#view-explore.is-active", timeout=5000)
        assert page.locator("#explore-detail").is_visible()

        # Switch back and test FALSE_PREMISE refusal UI
        page.click('.nav-tab[data-view="qa"]')
        page.fill("#query-input", "Kỹ thuật rạch vỏ cạo mủ trên cây Đậu Hà Lan thực hiện vào tháng mấy?")
        page.click("#ask-submit")
        page.wait_for_selector(".refusal-box", timeout=10000)
        assert "Đậu Hà Lan" in page.locator(".refusal-box").inner_text()

        browser.close()

    assert page_errors == [], f"Unexpected page errors: {page_errors}"
    assert console_errors == [], f"Unexpected console errors: {console_errors}"


class _MockChuoi31Engine:
    """Engine trả về đúng đồ thị 31 nút / 30 cạnh (Chuối + 30 giống) giống tình huống thực tế."""

    def answer(self, query: str, mode: str = "hybrid", top_k: int = 8, include_context: bool = False, **_: Any) -> dict[str, Any]:
        children = [
            ("variety:chuoi:dai", "Chuối dại"),
            ("variety:chuoi:tieu", "Chuối tiêu"),
            ("variety:chuoi:cau", "Chuối cau"),
            ("variety:chuoi:xiem", "Chuối xiêm"),
            ("variety:chuoi:bom", "Chuối bom"),
            ("variety:chuoi:com", "Chuối cơm"),
            ("variety:chuoi:man", "Chuối mắn"),
            ("variety:chuoi:su", "Chuối sứ"),
            ("variety:chuoi:gia", "Chuối già"),
            ("variety:chuoi:ta_qua", "Chuối tá quạ"),
            ("variety:chuoi:ngu_mit", "Chuối ngự mít"),
            ("variety:chuoi:ngu_trau", "Chuối ngự trâu"),
            ("variety:chuoi:ngu_trang", "Chuối ngự trắng"),
            ("variety:chuoi:la", "Chuối lá"),
        ]
        for idx in range(len(children), 30):
            children.append((f"variety:chuoi:g{idx + 1}", f"Chuối giống {idx + 1}"))
        entities = [{"entity_key": "crop:chuoi", "label": "CayTrong", "ten": "Chuối", "cach_goi": []}]
        relationships = []
        for ek, nm in children:
            entities.append({"entity_key": ek, "label": "GiongCay", "ten": nm, "cach_goi": []})
            relationships.append({
                "src_key": "crop:chuoi",
                "src_name": "Chuối",
                "src_labels": ["CayTrong"],
                "rel_type": "BAO_GOM",
                "dst_key": ek,
                "dst_name": nm,
                "dst_labels": ["GiongCay"],
            })
        return {
            "mode_used": "local",
            "answer": "Cây Chuối có 30 giống ghi nhận trong WikiCrop.",
            "citations": [],
            "refused": False,
            "entities_used": ["Chuối"],
            "communities_used": [],
            "context": {
                "entities": entities,
                "facts": [],
                "relationships": relationships,
                "text_units": [],
                "communities": [],
            },
        }


def test_playwright_31node_chuoi_graph_labels_search_and_drag() -> None:
    port = _pick_free_port()
    app = create_app(
        engine=_MockChuoi31Engine(),
        explorer=Neo4jExplorer(_FakeDriver(_mock_neo4j_runner), "99ccf254"),
        local_ai_backend=_MockSLMBackend(),
    )
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(cfg)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.05)

    console_errors: list[str] = []
    page_errors: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
            label_btn = page.locator('.graph-ctrl-btn[data-zoom="labels"]')
            assert label_btn.count() == 1
            assert label_btn.inner_text().strip() == "Aa"

            page.fill("#query-input", "Các giống chuối trong WikiCrop")
            page.click("#ask-submit")
            page.wait_for_selector("#qa-graph-canvas svg .svg-node", timeout=10000)

            assert label_btn.is_visible()
            assert "is-active" in (label_btn.get_attribute("class") or "")
            assert page.locator("#qa-graph-canvas .svg-node").count() == 31
            assert page.locator("#qa-graph-canvas .svg-edge").count() == 30

            # All 30 inline edge labels visible with "bao gồm"
            label_stats = page.evaluate("""() => {
                const labels = Array.from(document.querySelectorAll('#qa-graph-canvas .svg-edge-label'));
                return {
                    count: labels.length,
                    allOpaque: labels.every(el => getComputedStyle(el).opacity === '1'),
                    allBaoGom: labels.every(el => (el.textContent || '').trim() === 'bao gồm'),
                };
            }""")
            assert label_stats == {"count": 30, "allOpaque": True, "allBaoGom": True}

            # Search accented "chuối dại" and unaccented "chuoi dai"
            search_input = page.locator("#qa-graph-canvas .graph-search-input")
            for q in ("chuối dại", "chuoi dai"):
                search_input.fill(q)
                dai = page.locator('#qa-graph-canvas .svg-node[data-entity-key="variety:chuoi:dai"]')
                chuoi = page.locator('#qa-graph-canvas .svg-node[data-entity-key="crop:chuoi"]')
                tieu = page.locator('#qa-graph-canvas .svg-node[data-entity-key="variety:chuoi:tieu"]')
                dai_edge = page.locator('#qa-graph-canvas .svg-edge[data-dst-key="variety:chuoi:dai"]')

                assert "is-matched" in (dai.get_attribute("class") or "")
                assert "is-dimmed" not in (dai.get_attribute("class") or "")
                assert "is-neighbor" in (chuoi.get_attribute("class") or "")
                assert "is-dimmed" not in (chuoi.get_attribute("class") or "")
                assert chuoi.evaluate("el => getComputedStyle(el).opacity") == "1"
                assert "is-matched" in (dai_edge.get_attribute("class") or "")
                assert "bao gồm" in (dai_edge.text_content() or "")
                assert "is-dimmed" in (tieu.get_attribute("class") or "")
                assert page.locator("#qa-graph-canvas .graph-selection-bar:not(.hidden)").is_visible()

            # Drag "Chuối dại" -> moves node rect, connected edge path, and edge label text
            dai = page.locator('#qa-graph-canvas .svg-node[data-entity-key="variety:chuoi:dai"]')
            dai_rect = dai.locator("rect")
            dai_edge_path = page.locator('#qa-graph-canvas .svg-edge[data-dst-key="variety:chuoi:dai"] .svg-edge-path')
            dai_edge_txt = page.locator('#qa-graph-canvas .svg-edge[data-dst-key="variety:chuoi:dai"] .svg-edge-label text')
            x0, y0 = float(dai_rect.get_attribute("x")), float(dai_rect.get_attribute("y"))
            d0 = dai_edge_path.get_attribute("d")
            lx0, ly0 = float(dai_edge_txt.get_attribute("x")), float(dai_edge_txt.get_attribute("y"))
            box = dai.bounding_box()
            assert box is not None
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            page.mouse.down()
            page.mouse.move(box["x"] + box["width"] / 2 + 55, box["y"] + box["height"] / 2 - 40, steps=6)
            page.mouse.up()
            x1, y1 = float(dai_rect.get_attribute("x")), float(dai_rect.get_attribute("y"))
            d1 = dai_edge_path.get_attribute("d")
            lx1, ly1 = float(dai_edge_txt.get_attribute("x")), float(dai_edge_txt.get_attribute("y"))
            assert abs(x1 - x0) > 10 or abs(y1 - y0) > 10
            assert d1 != d0
            assert abs(lx1 - lx0) > 2 or abs(ly1 - ly0) > 2

            # Clear selection via "Bỏ chọn" clears search input and removes dimming
            page.click("#qa-graph-canvas [data-clear-selection]")
            assert search_input.input_value() == ""
            assert page.locator("#qa-graph-canvas .svg-node.is-dimmed").count() == 0

            # Reset button restores initial node position
            page.click('.graph-ctrl-btn[data-zoom="reset"]')
            xr, yr = float(dai_rect.get_attribute("x")), float(dai_rect.get_attribute("y"))
            assert abs(xr - x0) < 1.5 and abs(yr - y0) < 1.5

            browser.close()
    finally:
        server.should_exit = True
        th.join(timeout=5)

    assert page_errors == [], f"Unexpected page errors: {page_errors}"
    assert console_errors == [], f"Unexpected console errors: {console_errors}"

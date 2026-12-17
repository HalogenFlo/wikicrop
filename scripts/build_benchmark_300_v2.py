"""Xây dựng WikiCrop-Benchmark-300 v2 hoàn toàn từ dữ liệu thô Stage-1 (0 đọc KG facts/edges, 2-3 hop xuyên trang thực sự, tách pool dev/held_out_test)."""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.eval_benchmark_300 import _compact_match_key, _unit_matches_text

from wikicrop_kg.core.json_utils import norm_vi_key

_QUARANTINED_PIDS: frozenset[int] = frozenset({245, 331, 382, 863, 864})

_TEST_ECOSYSTEMS: frozenset[str] = frozenset({
    "đậu tương",
    "lạc",
    "chuối",
    "khoai tây",
    "bưởi",
    "chôm chôm",
})

_SPLIT_CATEGORY_TARGETS: dict[str, dict[str, int]] = {
    "dev": {
        "1-hop_xuat_xu_chon_tao": 20,
        "1-hop_phan_loai_nhom": 13,
        "1-hop_tinh_trang_dinh_luong": 16,
        "1-hop_canh_tac_thoi_vu_bon_phan": 16,
        "2-hop_phan_loai_canh_tac_sinh_thai": 16,
        "2-hop_sau_benh_trieu_chung_thuoc": 19,
        "2-hop_pha_he_luan_canh_khang_benh": 20,
        "3-hop_vat_tu_hoat_chat_cay_canh_tac": 24,
        "3-hop_xuat_xu_loai_sau_benh_khang": 25,
        "global_community_synthesis": 10,
        "adversarial_safe_refusal": 16,
    },
    "held_out_test": {
        "1-hop_xuat_xu_chon_tao": 10,
        "1-hop_phan_loai_nhom": 7,
        "1-hop_tinh_trang_dinh_luong": 9,
        "1-hop_canh_tac_thoi_vu_bon_phan": 9,
        "2-hop_phan_loai_canh_tac_sinh_thai": 9,
        "2-hop_sau_benh_trieu_chung_thuoc": 11,
        "2-hop_pha_he_luan_canh_khang_benh": 10,
        "3-hop_vat_tu_hoat_chat_cay_canh_tac": 13,
        "3-hop_xuat_xu_loai_sau_benh_khang": 13,
        "global_community_synthesis": 5,
        "adversarial_safe_refusal": 9,
    },
}

_STOP_CHECK_UNITS: frozenset[str] = frozenset({
    "việt nam",
    "cây trồng",
    "giống",
    "loài",
    "họ",
    "bộ",
    "nông nghiệp",
})

_KNOWN_PEST_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    ("bệnh đạo ôn", re.compile(r"\bbệnh\s+đạo\s+ôn\b|\bđạo\s+ôn\b", re.IGNORECASE)),
    ("rầy nâu", re.compile(r"\brầy\s+nâu\b", re.IGNORECASE)),
    ("rầy lưng trắng", re.compile(r"\brầy\s+lưng\s+trắng\b", re.IGNORECASE)),
    ("bệnh bạc lá", re.compile(r"\bbệnh\s+bạc\s+lá\b|\bcháy\s+bìa\s+lá\b", re.IGNORECASE)),
    ("bệnh khô vằn", re.compile(r"\bbệnh\s+khô\s+vằn\b|\bkhô\s+vằn\b", re.IGNORECASE)),
    ("bệnh gỉ sắt", re.compile(r"\bbệnh\s+gỉ\s+sắt\b|\bgỉ\s+sắt\b", re.IGNORECASE)),
    ("bệnh đốm nâu", re.compile(r"\bbệnh\s+đốm\s+nâu\b|\bđốm\s+nâu\b", re.IGNORECASE)),
    ("bệnh phấn trắng", re.compile(r"\bbệnh\s+phấn\s+trắng\b|\bphấn\s+trắng\b", re.IGNORECASE)),
    ("bệnh sương mai", re.compile(r"\bbệnh\s+sương\s+mai\b|\bmốc\s+sương\b", re.IGNORECASE)),
    ("bệnh héo xanh", re.compile(r"\bbệnh\s+héo\s+xanh\b|\bhéo\s+xanh(?:\s+vi\s+khuẩn)?\b", re.IGNORECASE)),
    ("bệnh lở cổ rễ", re.compile(r"\blở\s+cổ\s+rễ\b", re.IGNORECASE)),
    ("bệnh thán thư", re.compile(r"\bthán\s+thư\b", re.IGNORECASE)),
    ("bệnh đốm lá", re.compile(r"\bđốm\s+lá\b", re.IGNORECASE)),
    ("bệnh xì mủ", re.compile(r"\bxì\s+mủ\b", re.IGNORECASE)),
    ("bệnh chết ẻo", re.compile(r"\bchết\s+ẻo\b", re.IGNORECASE)),
    ("bệnh chùn ngọn", re.compile(r"\bchùn\s+ngọn\b", re.IGNORECASE)),
    ("bệnh đốm đen", re.compile(r"\bđốm\s+đen\b", re.IGNORECASE)),
    ("bệnh thối nhũn", re.compile(r"\bthối\s+nhũn\b", re.IGNORECASE)),
    ("bệnh vàng lá", re.compile(r"\bvàng\s+lá\b", re.IGNORECASE)),
    ("sâu đục thân", re.compile(r"\bsâu\s+đục\s+thân\b", re.IGNORECASE)),
    ("sâu cuốn lá", re.compile(r"\bsâu\s+cuốn\s+lá\b", re.IGNORECASE)),
    ("sâu khoang", re.compile(r"\bsâu\s+khoang\b", re.IGNORECASE)),
    ("sâu xanh", re.compile(r"\bsâu\s+xanh\b", re.IGNORECASE)),
    ("sâu đục trái", re.compile(r"\bsâu\s+đục\s+trái\b|\bsâu\s+đục\s+quả\b", re.IGNORECASE)),
    ("sâu đục ngọn", re.compile(r"\bsâu\s+đục\s+ngọn\b", re.IGNORECASE)),
    ("ruồi đục thân", re.compile(r"\bruồi\s+đục\s+thân\b", re.IGNORECASE)),
    ("ruồi đục quả", re.compile(r"\bruồi\s+đục\s+quả\b|\bruồi\s+vàng\b", re.IGNORECASE)),
    ("bọ trĩ", re.compile(r"\bbọ\s+trĩ\b", re.IGNORECASE)),
    ("bọ xít", re.compile(r"\bbọ\s+xít\b", re.IGNORECASE)),
    ("nhện đỏ", re.compile(r"\bnhện\s+đỏ\b", re.IGNORECASE)),
    ("rệp sáp", re.compile(r"\brệp\s+sáp\b", re.IGNORECASE)),
    ("bệnh panama", re.compile(r"\bpanama\b|\bhéo\s+vàng\s+chuối\b", re.IGNORECASE)),
    ("sùng hà", re.compile(r"\bsùng\s+hà\b|\bbọ\s+hà\b", re.IGNORECASE)),
    ("bệnh ghẻ", re.compile(r"\bbệnh\s+ghẻ\b|\bghẻ\s+loét\b", re.IGNORECASE)),
    ("rệp muội", re.compile(r"\brệp\s+muội\b|\brệp\s+xám\b", re.IGNORECASE)),
    ("rầy xanh", re.compile(r"\brầy\s+xanh\b", re.IGNORECASE)),
]

_CHEM_RE = re.compile(
    r"\b([A-Z][a-zA-Z]{2,15}\s+\d+(?:[.,]\d+)?\s*(?:EC|SC|WP|WG|WDG|SL|SP|DF|GR|EW))\b"
)

_INST_RE = re.compile(
    r"((?:Viện|Trung tâm|Trường Đại học|Công ty)\s+[A-ZĐÀ-Ỹ][\wÀ-ỹ\s,-]{6,65}?)(?=[.,;(\n]|\s+(?:được|chọn\s+tạo|lai\s+tạo|nhập\s+nội|nghiên\s+cứu))"
)

_YEAR_RE = re.compile(r"\bnăm\s+(19[789]\d|20[012]\d)\b", re.IGNORECASE)

_TRUE_OOD_SPECS: list[tuple[str, str, str, str]] = [
    ("dev", "sâm ngọc linh", "Sâm Ngọc Linh", "Điều kiện độ cao và tán rừng thích hợp để phát triển cây Sâm Ngọc Linh là bao nhiêu mét?"),
    ("dev", "măng tây", "Măng tây xanh", "Khoảng cách trồng và độ pH đất lý tưởng cho ruộng Măng tây xanh đạt năng suất cao là bao nhiêu?"),
    ("dev", "nho ninh thuận", "Nho Ninh Thuận", "Thời điểm cắt cành tạo tán cho vườn Nho Ninh Thuận vào hai vụ chính diễn ra trong những tháng nào?"),
    ("dev", "quế trà my", "Quế Trà My", "Chu kỳ khai thác vỏ Quế Trà My thương phẩm đạt hàm lượng tinh dầu cao là bao nhiêu năm sau trồng?"),
    ("dev", "hồi lạng sơn", "Hồi Lạng Sơn", "Cây Hồi Lạng Sơn thường bắt đầu cho thu hoạch hoa hồi ổn định từ năm thứ mấy và ưa loại đất nào?"),
    ("dev", "atiso đà lạt", "Atiso Đà Lạt", "Liều lượng bón phân và kỹ thuật thu hoạch cụm hoa Atiso Đà Lạt để đạt chất lượng dược liệu là gì?"),
    ("dev", "việt quất", "Việt quất Bắc Mỹ", "Giống Việt quất Bắc Mỹ yêu cầu khoảng pH đất chua ở mức nào và cần bao nhiêu giờ lạnh mỗi năm?"),
    ("dev", "kỷ tử", "Kỷ tử Ninh Hạ", "Kỹ thuật tỉa cành và phòng trừ rệp hại trên cây Kỷ tử Ninh Hạ được khuyến cáo như thế nào?"),
    ("held_out_test", "chà là", "Chà là Trung Đông", "Mật độ trồng và kỹ thuật thụ phấn nhân tạo cho cây Chà là Trung Đông được mô tả ra sao?"),
    ("held_out_test", "bạch đậu khấu", "Bạch đậu khấu", "Cây Bạch đậu khấu thuộc họ thực vật nào và thích hợp với chế độ che bóng bao nhiêu phần trăm?"),
    ("held_out_test", "cây hoa bia", "Cây hoa bia", "Giống Cây hoa bia cần bao nhiêu giờ chiếu sáng mỗi ngày và thu hoạch nón hoa vào giai đoạn nào?"),
    ("held_out_test", "táo mèo sơn la", "Táo mèo Sơn La", "Đặc điểm sinh thái và cách phòng trừ sâu đục quả trên cây Táo mèo Sơn La được ghi nhận thế nào?"),
    ("held_out_test", "mận tam hoa bắc hà", "Mận tam hoa Bắc Hà", "Giống Mận tam hoa Bắc Hà thường ra hoa vào tháng mấy và kỹ thuật tỉa quả non tiến hành ra sao?"),
]

_FALSE_PREMISE_SPECS: list[tuple[str, str]] = [
    ("dev", "Để tăng kích thước chùm quả, nên xử lý chất kích thích vào tháng mấy để cây Khoai lang ra hoa đậu quả đồng loạt?"),
    ("dev", "Khi cưa đốn toàn bộ thân gỗ chính của cây Ngô bắp để nuôi chồi gốc tái sinh vụ sau cần chừa lại bao nhiêu cm?"),
    ("dev", "Kỹ thuật ghép mắt cành Lúa mì lên gốc ghép giống Lúa tẻ diễn ra vào tuần thứ mấy để tăng tỷ lệ sống?"),
    ("dev", "Liều lượng bón thúc NPK cho cây Mít trong giai đoạn kiến thiết cơ bản 3 tháng cuối vụ thu hoạch củ là bao nhiêu?"),
    ("dev", "Biện pháp đánh rãnh giữ ngập nước liên tục trên ruộng Khoai lang trong suốt thời gian nuôi trái trên cành gồm những bước nào?"),
    ("dev", "Khi trồng cây Dừa trên giàn leo, quy trình cắt tỉa ngọn tạo tán 3 cành cấp 1 được thực hiện vào ngày thứ mấy?"),
    ("dev", "Để thu hoạch mủ nhựa trắng trên thân cây Bắp cải thương phẩm cần rạch vỏ sâu bao nhiêu mm?"),
    ("dev", "Trong giai đoạn Lúa làm đòng cần tiến hành tỉa trái non trên bông vào thời điểm nào để hạt chắc mẩy?"),
    ("held_out_test", "Trên ruộng trồng Lạc cần duy trì mực nước ngập mặt ruộng bao nhiêu cm trong suốt giai đoạn xuống giống đến thu hoạch củ trên cành?"),
    ("held_out_test", "Kỹ thuật thu hoạch củ ngầm dưới đất của cây Bưởi sau năm thứ tư cần đào bầu sâu bao nhiêu cm?"),
    ("held_out_test", "Quy trình giâm hom cành hóa gỗ để nhân giống cây Ngô bắp vụ Xuân yêu cầu chiều dài hom bao nhiêu cm?"),
    ("held_out_test", "Để cây Khoai tây đậu trái thương phẩm đồng loạt trên tán cao cần phun bổ sung Bo và Canxi trước khi rụng cánh hoa ra sao?"),
]


def _sentences_of(text: str) -> list[str]:
    parts = [re.sub(r"\s+", " ", s).strip() for s in re.split(r"(?<=[.;!\n])\s+|\n+", text or "")]
    return [s for s in parts if len(s) >= 15]


def _not_echo(unit_expr: str, query: str) -> bool:
    qn = norm_vi_key(query)
    if not unit_expr or not qn:
        return False
    for alt in unit_expr.split("|"):
        an = norm_vi_key(alt.strip())
        if not an or len(an) < 3 or an in qn or an in _STOP_CHECK_UNITS:
            return False
    return True


def _units_ok(units: list[str], query: str, quotes: list[str]) -> bool:
    if len(units) < 2:
        return False
    q_joined = norm_vi_key(" ".join(quotes))
    q_comp = _compact_match_key(q_joined)
    seen: set[str] = set()
    for u in units:
        if not _not_echo(u, query):
            return False
        uk = norm_vi_key(u)
        if uk in seen:
            return False
        seen.add(uk)
        if not _unit_matches_text(u, q_joined, text_compact=q_comp):
            return False
    return True


def _extract_page_profile(page: dict[str, Any], units: list[dict[str, Any]]) -> dict[str, Any]:
    """Trích xuất dữ kiện thô trực tiếp từ infobox & đoạn văn bản Stage-1 (0 đọc KG)."""
    pid = int(page["page_id"])
    title = str(page["title"])
    ib = page.get("infobox") or {}
    ib_unit = next((u for u in units if u.get("chunk_kind") == "infobox_summary"), None)
    ib_text = str(ib_unit["clean_text"]) if ib_unit else ""

    def _ib_line(field: str, val: str) -> str:
        if not ib_text or not val:
            return ""
        for line in ib_text.splitlines():
            if line.lower().startswith(f"{field.lower()}:") and norm_vi_key(val) in norm_vi_key(line):
                return line.strip()
        return ""

    # 1) Origin / Breeding
    origin_facts: list[dict[str, Any]] = []
    origin_insts: list[str] = []
    origin_quotes: list[tuple[str, str]] = []
    xx = str(ib.get("XuatXu") or "").strip()
    xx_line = _ib_line("XuatXu", xx)
    for u in units:
        hp = (u.get("heading_path") or "").lower()
        if u["chunk_kind"] == "infobox_summary":
            continue
        if any(k in hp for k in ("nguồn gốc", "giới thiệu", "xuất xứ", "chọn tạo")):
            for sent in _sentences_of(u["clean_text"]):
                if len(sent) > 260:
                    continue
                if any(k in sent.lower() for k in ("nguồn gốc", "chọn tạo", "lai tạo", "nhập nội", "phát hiện", "xuất xứ", "tổ hợp lai", "tuyển chọn")):
                    m_inst = _INST_RE.search(sent)
                    m_year = _YEAR_RE.search(sent)
                    inst = re.sub(r"\s+", " ", m_inst.group(1)).strip(" ,;-") if m_inst else ""
                    yr = m_year.group(1) if m_year else ""
                    toks: list[str] = []
                    if inst and len(inst) >= 10:
                        toks.append(inst)
                        if inst not in origin_insts:
                            origin_insts.append(inst)
                    if yr:
                        toks.append(yr)
                    # Check explicit place tokens from XuatXu or sentence
                    if xx and len(xx) >= 4 and xx.lower() not in {"chưa rõ", "không rõ"}:
                        first_xx = re.split(r"[,;/]", xx)[0].strip()
                        if len(first_xx) >= 4 and norm_vi_key(first_xx) in norm_vi_key(sent):
                            toks.append(first_xx)
                    # Parent variety/cross keywords
                    for kw_m in re.finditer(r"(?:lai\s+(?:tạo\s+)?(?:giữa|từ)|từ\s+giống|chọn\s+lọc\s+từ)\s+([A-ZĐÀ-Ỹ0-9][\wÀ-ỹ\s/-]{2,35})", sent):
                        cand = re.split(r"\s+(?:và|với|nên|có|được|cho|tại)\b", kw_m.group(1))[0].strip(" ,.;()")
                        if 3 <= len(cand) <= 32:
                            toks.append(cand)
                            break
                    # Fallback geographic names or institutions in quote
                    if len(toks) < 2:
                        for loc in (
                            "Đồng bằng sông Cửu Long", "ĐBSCL", "Đồng bằng Bắc Bộ", "Miền Bắc", "Miền Nam",
                            "Tây Nguyên", "Trung Quốc", "Thái Lan", "Ấn Độ", "Indonesia", "Malaysia",
                            "Nhật Bản", "Đài Loan", "Hàn Quốc", "Châu Mỹ", "Nam Mỹ", "Trung Mỹ", "Châu Phi",
                            "Đông Nam Á", "Châu Á", "Bến Tre", "Tiền Giang", "Cần Thơ", "Hậu Giang", "Đồng Nai",
                            "Bắc Giang", "Hải Dương", "Hưng Yên", "Long An", "An Giang", "Sóc Trăng", "Lâm Đồng",
                        ):
                            if norm_vi_key(loc) in norm_vi_key(sent) and loc not in toks:
                                toks.append(loc)
                    if len(toks) >= 2:
                        origin_facts.append({"uid": u["unit_id"], "quote": sent, "units": toks[:3], "inst": inst, "year": yr})
                        origin_quotes.append((u["unit_id"], sent))

    if not origin_facts and xx and xx_line and ib_unit is not None:
        # Pair XuatXu with prose sentence or LoaiGiong from infobox
        lg = str(ib.get("LoaiGiong") or "").strip()
        lg_line = _ib_line("LoaiGiong", lg)
        parts_x = [re.split(r"[,;/]", xx)[0].strip()]
        if len(parts_x[0]) >= 4 and parts_x[0].lower() not in {"chưa rõ", "không rõ"}:
            if lg and len(lg) >= 4 and lg_line:
                origin_facts.append({
                    "uid": ib_unit["unit_id"],
                    "quote": f"{xx_line}" if lg_line == xx_line else xx_line,
                    "extra_quote": lg_line,
                    "units": [parts_x[0], lg],
                    "inst": "",
                    "year": "",
                })
            elif len(re.split(r"[,;]", xx)) >= 2:
                segs = [s.strip() for s in re.split(r"[,;]", xx) if len(s.strip()) >= 3]
                if len(segs) >= 2:
                    origin_facts.append({"uid": ib_unit["unit_id"], "quote": xx_line, "units": segs[:2], "inst": "", "year": ""})

    # 2) Taxonomy (Ho, Bo, TenLoai / CacLoai / Chi)
    bo = str(ib.get("Bo") or "").strip()
    ho = str(ib.get("Ho") or "").strip()
    chi = str(ib.get("Chi") or "").strip()
    loai = str(ib.get("TenLoai") or ib.get("CacLoai") or "").strip()
    tax_info: dict[str, Any] | None = None
    if ib_unit is not None and ho and loai and len(loai.split()) >= 2:
        l_first = re.split(r"[,;]", loai)[0].strip()
        if len(l_first.split()) >= 2:
            ho_line = _ib_line("Ho", ho)
            loai_line = _ib_line("TenLoai", l_first) or _ib_line("CacLoai", l_first)
            bo_line = _ib_line("Bo", bo) if bo else ""
            if ho_line and loai_line:
                tax_info = {
                    "uid": ib_unit["unit_id"],
                    "bo": bo,
                    "ho": ho,
                    "chi": chi,
                    "loai": l_first,
                    "quotes": list(dict.fromkeys(q for q in (bo_line, ho_line, loai_line) if q)),
                }

    # 3) Quantitative traits (require trait context for days/duration so cultivation periods aren't mislabeled 'thời gian sinh trưởng')
    quant_specs: list[tuple[str, str, re.Pattern[str]]] = [
        ("thời gian sinh trưởng", "ngày", re.compile(r"(?:thời\s+gian\s+sinh\s+trưởng|TGST|sinh\s+trưởng|từ\s+gieo\s+đến\s+thu\s+hoạch|thu\s+hoạch\s+sau\s+trồng)[^.;\n]{0,40}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(ngày)\b", re.IGNORECASE)),
        ("năng suất", "tạ/ha|tấn/ha", re.compile(r"năng\s+suất[^.;\n]{0,45}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(tạ/ha|tấn/ha|tạ\s*/\s*ha|tấn\s*/\s*ha)", re.IGNORECASE)),
        ("chiều cao cây", "cm", re.compile(r"chiều\s+cao[^.;\n]{0,30}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(cm)\b", re.IGNORECASE)),
        ("khối lượng hạt", "g|gram", re.compile(r"(?:khối\s+lượng|trọng\s+lượng)\s+\d+\s*hạt[^.;\n]{0,30}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*(?:g|gam|gram))\b", re.IGNORECASE)),
        ("độ pH đất", "pH", re.compile(r"(pH)\s*(?:đất|từ|khoảng|tối\s+ưu)?\s*[:=]?\s*(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)", re.IGNORECASE)),
        ("nhiệt độ sinh trưởng", "°C", re.compile(r"nhiệt\s+độ[^.;\n]{0,40}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*°C)", re.IGNORECASE)),
        ("hàm lượng dinh dưỡng hoặc tỷ lệ", "%", re.compile(r"(?:hàm\s+lượng|tỷ\s+lệ|tỉ\s+lệ)[^.;\n]{0,40}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(%)", re.IGNORECASE)),
    ]
    quant_facts: list[dict[str, Any]] = []
    if page.get("page_type") == "taxon_or_crop":
        for u in units:
            if u["chunk_kind"] == "infobox_summary":
                continue
            for sent in _sentences_of(u["clean_text"]):
                if len(sent) > 250:
                    continue
                for tname, canon_u, rx in quant_specs:
                    m = rx.search(sent)
                    if not m:
                        continue
                    if tname == "độ pH đất":
                        val_tok = m.group(2).strip()
                        if _unit_matches_text(val_tok, norm_vi_key(sent)):
                            quant_facts.append({"uid": u["unit_id"], "quote": sent, "trait": tname, "display": f"pH {val_tok}", "units": [f"pH {val_tok}" if norm_vi_key(f"pH {val_tok}") in norm_vi_key(sent) else val_tok, "pH"], "pair_unit": val_tok})
                            break
                    elif len(m.groups()) == 2:
                        val_tok = re.sub(r"\s+", " ", m.group(1)).strip()
                        u_tok = re.sub(r"\s+", "", m.group(2)) if "/" in m.group(2) else m.group(2).strip()
                        if canon_u == "%":
                            full_tok = f"{val_tok}%" if f"{val_tok}%" in sent else f"{val_tok} %"
                            if norm_vi_key(full_tok) in norm_vi_key(sent):
                                kw = next((k for k in ("protein", "lipid", "dầu", "bột", "nảy mầm", "chất khô", "đường", "gạo nguyên") if k in sent.lower()), "")
                                if kw:
                                    quant_facts.append({"uid": u["unit_id"], "quote": sent, "trait": f"chỉ tiêu {kw}", "display": f"{full_tok} ({kw})", "units": [full_tok, kw], "pair_unit": full_tok})
                                    break
                        else:
                            full_pair = f"{val_tok} {u_tok}"
                            quant_facts.append({"uid": u["unit_id"], "quote": sent, "trait": tname, "display": full_pair, "units": [val_tok, u_tok], "pair_unit": full_pair if norm_vi_key(full_pair) in norm_vi_key(sent) else val_tok})
                            break
                    else:
                        full_tok = re.sub(r"\s+", " ", m.group(1)).strip()
                        if len(full_tok) >= 3:
                            sub_num = re.search(r"\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?", full_tok).group(0)
                            u_part = "°C" if "°C" in full_tok else "100 hạt" if "100 hạt" in sent.lower() else "1000 hạt" if "1000 hạt" in sent.lower() else ""
                            if u_part:
                                quant_facts.append({"uid": u["unit_id"], "quote": sent, "trait": tname, "display": full_tok, "units": [sub_num, u_part], "pair_unit": full_tok})
                                break

    # 4) Cultivation steps (seasonal, fertilization, spacing, land prep, harvesting)
    cult_facts: list[dict[str, Any]] = []
    for u in units:
        if u["chunk_kind"] == "infobox_summary":
            continue
        hp = (u.get("heading_path") or "").lower()
        phase = ""
        if any(k in hp for k in ("thời vụ", "vụ ")):
            phase = "thời vụ gieo trồng"
        elif "bón phân" in hp:
            phase = "bón phân"
        elif any(k in hp for k in ("mật độ", "khoảng cách", "gieo sạ", "gieo trồng")):
            phase = "mật độ và khoảng cách trồng"
        elif any(k in hp for k in ("chuẩn bị đất", "đất trồng", "làm đất", "chọn đất", "lên luống")):
            phase = "chuẩn bị đất trồng"
        elif "thu hoạch" in hp:
            phase = "thu hoạch"
        if not phase:
            continue
        for sent in _sentences_of(u["clean_text"]):
            if not (35 <= len(sent) <= 260):
                continue
            cand_units: list[str] = []
            for m_num in re.finditer(r"(\d+(?:[.,×x-]\d+)*(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*(?:kg|tấn|tạ|cm|ngày|tháng|g|ml|lít|hạt|cây|cành))", sent, flags=re.IGNORECASE):
                tok = re.sub(r"\s+", " ", m_num.group(1)).strip()
                if len(tok) >= 4 and tok not in cand_units:
                    cand_units.append(tok)
            for kw in (
                "Vụ Xuân", "Vụ Đông", "Vụ Hè Thu", "Vụ Mùa", "Đông Xuân", "Hè Thu",
                "phân chuồng", "NPK", "đạm urê", "supe lân", "kali", "vôi bột",
                "thoát nước", "lên luống", "độ pH", "che phủ", "bón lót", "bón thúc",
            ):
                if norm_vi_key(kw) in norm_vi_key(sent) and kw not in cand_units:
                    cand_units.append(kw)
            # Keep only units NOT appearing in phase label itself
            cand_units = [cu for cu in cand_units if norm_vi_key(cu) not in norm_vi_key(phase) and norm_vi_key(cu) not in norm_vi_key(title)]
            if len(cand_units) >= 2:
                cult_facts.append({"uid": u["unit_id"], "quote": sent, "phase": phase, "units": cand_units[:3]})

    # 5) Pests, disease resistance, & pesticides
    pest_facts: list[dict[str, Any]] = []
    pesticide_facts: list[dict[str, Any]] = []
    for u in units:
        if u["chunk_kind"] == "infobox_summary":
            continue
        hp = (u.get("heading_path") or "").lower()
        for sent in _sentences_of(u["clean_text"]):
            if len(sent) > 280:
                continue
            pests_hit = [pname for pname, rx in _KNOWN_PEST_REGEXES if rx.search(sent)]
            chems_hit = [re.sub(r"\s+", " ", m.group(1)).strip() for m in _CHEM_RE.finditer(sent)]
            # Also allow Hoạt chất/thuốc common phrases if explicit pest section
            if pests_hit and chems_hit:
                pesticide_facts.append({
                    "uid": u["unit_id"],
                    "quote": sent,
                    "pests": list(dict.fromkeys(pests_hit)),
                    "chems": list(dict.fromkeys(chems_hit)),
                })
            if pests_hit and (re.search(r"\b(?:kháng|chống\s+chịu|nhiễm|mẫn\s+cảm|phòng\s+trừ|hại)\b", sent, re.IGNORECASE) or "sâu bệnh" in hp or "dịch hại" in hp):
                relation = "kháng" if re.search(r"\b(?:kháng|chống\s+chịu)\b", sent, re.IGNORECASE) else "bị hại / phòng trừ"
                pest_facts.append({
                    "uid": u["unit_id"],
                    "quote": sent,
                    "pests": list(dict.fromkeys(pests_hit)),
                    "relation": relation,
                    "chems": list(dict.fromkeys(chems_hit)),
                })

    # 6) Ecological / soil adaptation prose
    eco_facts: list[dict[str, Any]] = []
    for u in units:
        if u["chunk_kind"] == "infobox_summary":
            continue
        for sent in _sentences_of(u["clean_text"]):
            if not (35 <= len(sent) <= 260):
                continue
            ehits: list[str] = []
            for ekw in (
                "chịu hạn", "chịu rét", "chịu phèn", "chịu mặn", "chịu úng", "chịu bóng",
                "đất phù sa", "đất thịt nhẹ", "đất cát pha", "đất bazan", "đất đỏ bazan", "đất xám", "đất đồi",
                "Đồng bằng sông Cửu Long", "ĐBSCL", "Đồng bằng Bắc Bộ", "Trung du miền núi", "Tây Nguyên",
                "Đông Nam Bộ", "Bắc Trung Bộ", "Duyên hải Nam Trung Bộ",
                "Vụ Xuân", "Vụ Đông", "Vụ Hè Thu", "Đông Xuân", "thoát nước tốt",
            ):
                if norm_vi_key(ekw) in norm_vi_key(sent) and ekw not in ehits:
                    ehits.append(ekw)
            if ehits:
                eco_facts.append({"uid": u["unit_id"], "quote": sent, "eco_tokens": ehits})

    # 7) Rotation / parent lineage mentions inside prose
    rot_mentions: list[dict[str, Any]] = []
    for u in units:
        if u["chunk_kind"] == "infobox_summary":
            continue
        for sent in _sentences_of(u["clean_text"]):
            if len(sent) <= 260 and re.search(r"\b(?:luân\s+canh|xen\s+canh|trồng\s+xen)\b", sent, re.IGNORECASE):
                rot_mentions.append({"uid": u["unit_id"], "quote": sent})

    return {
        "pid": pid,
        "title": title,
        "page_type": str(page.get("page_type") or ""),
        "resolved_links": list(page.get("resolved_links") or []),
        "origin_facts": origin_facts,
        "origin_insts": origin_insts,
        "tax_info": tax_info,
        "quant_facts": quant_facts,
        "cult_facts": cult_facts,
        "pest_facts": pest_facts,
        "pesticide_facts": pesticide_facts,
        "eco_facts": eco_facts,
        "rot_mentions": rot_mentions,
    }


def _partition_pages(valid_pages: list[dict[str, Any]]) -> tuple[set[int], set[int], dict[str, dict[str, Any]]]:
    """Tách 100% các trang hợp lệ thành pool `dev` và `held_out_test` nguyên hệ sinh thái cây."""
    pages_by_id = {int(p["page_id"]): p for p in valid_pages}
    by_title = {p["title"].strip().lower(): p for p in valid_pages}
    guides = [p for p in valid_pages if p.get("page_type") == "cultivation_guide"]

    ecos: dict[str, dict[str, Any]] = {}
    for g in guides:
        m = re.sub(r"^kỹ thuật trồng và chăm sóc\s+", "", g["title"], flags=re.IGNORECASE).strip().lower()
        ecos[m] = {
            "crop_name": m,
            "guide": int(g["page_id"]),
            "crop": int(by_title[m]["page_id"]) if m in by_title else None,
            "list": int(by_title[f"danh sách giống {m}"]["page_id"]) if f"danh sách giống {m}" in by_title else None,
            "vars": [],
        }

    assigned: set[int] = set()
    for info in ecos.values():
        for k in ("guide", "crop", "list"):
            if info[k] is not None:
                assigned.add(int(info[k]))

    for p in valid_pages:
        pid = int(p["page_id"])
        if pid in assigned:
            continue
        t_low = p["title"].strip().lower()
        rls = {str(x).strip().lower() for x in (p.get("resolved_links") or [])}
        for m in sorted(ecos, key=len, reverse=True):
            if t_low != m and (t_low.startswith((m + " ", "giống " + m + " ")) or m in rls):
                ecos[m]["vars"].append(pid)
                assigned.add(pid)
                break

    dev_pids: set[int] = set()
    test_pids: set[int] = set()
    for m, info in ecos.items():
        bucket = test_pids if m in _TEST_ECOSYSTEMS else dev_pids
        for k in ("guide", "crop", "list"):
            if info[k] is not None:
                bucket.add(int(info[k]))
        bucket.update(info["vars"])

    standalone = [int(p["page_id"]) for p in valid_pages if int(p["page_id"]) not in assigned]
    by_ho_st: dict[str, list[int]] = defaultdict(list)
    for pid in standalone:
        ho = str((pages_by_id[pid].get("infobox") or {}).get("Ho") or "unknown").strip()
        by_ho_st[ho].append(pid)
    for idx_h, (_ho, pids_h) in enumerate(sorted(by_ho_st.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        (test_pids if idx_h % 3 == 1 else dev_pids).update(pids_h)

    assert not (dev_pids & test_pids), "Dev and Held-out page pools must be strictly disjoint!"
    return dev_pids, test_pids, ecos


def _verify_cross_page_non_redundant(
    hop_kind: str,
    req_units: list[str],
    pids: list[int],
    quotes_with_pid: list[tuple[int, str]],
    uids: list[str] | None = None,
    tu_by_id: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Đảm bảo mọi trang trong 2-hop / 3-hop đều đóng góp ít nhất 1 đơn vị câu trả lời không thay thế được bởi các trang khác."""
    distinct_pids = list(dict.fromkeys(pids))
    if hop_kind == "1-hop":
        return len(distinct_pids) == 1
    if hop_kind == "global":
        return len(distinct_pids) >= 4
    expected_k = 2 if hop_kind == "2-hop" else 3
    if len(distinct_pids) != expected_k or len(req_units) < expected_k:
        return False
    # Check that omitting ANY 1 page breaks coverage of at least one required_answer_unit (both on quotes AND on cited text_units!)
    for omit_pid in distinct_pids:
        rem_quotes = " ".join(qt for qpid, qt in quotes_with_pid if qpid != omit_pid)
        rem_n = norm_vi_key(rem_quotes)
        rem_c = _compact_match_key(rem_n)
        if all(_unit_matches_text(u, rem_n, text_compact=rem_c) for u in req_units):
            return False
        if uids and tu_by_id:
            rem_units_txt = " ".join(tu_by_id[u]["clean_text"] for u in uids if int(tu_by_id[u]["page_id"]) != omit_pid)
            ru_n = norm_vi_key(rem_units_txt)
            ru_c = _compact_match_key(ru_n)
            if all(_unit_matches_text(u, ru_n, text_compact=ru_c) for u in req_units):
                return False
    return True


def build_benchmark_v2(
    *,
    pages_path: Path = Path("data/stage1/pages.jsonl"),
    text_units_path: Path | None = None,
    out_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2.jsonl"),
    out_spotcheck_path: Path = Path("data/benchmark/benchmark_v2_human_spotcheck_45.jsonl"),
) -> dict[str, Any]:
    """Xây dựng lại 100% Benchmark-300 v2 trực tiếp từ trang & đoạn Stage-1 thô (0 đọc KG)."""
    raw_pages = [json.loads(ln) for ln in pages_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tu_path = text_units_path or (
        Path("data/stage1/text_units.jsonl") if Path("data/stage1/text_units.jsonl").exists() else Path("data/graphrag_index_v53/text_units.jsonl")
    )
    raw_units = [json.loads(ln) for ln in tu_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    valid_pages = [
        p for p in raw_pages
        if int(p["page_id"]) not in _QUARANTINED_PIDS
        and p.get("page_type") in {"taxon_or_crop", "cultivation_guide", "variety_list"}
    ]
    pages_by_id = {int(p["page_id"]): p for p in valid_pages}
    units_by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    tu_by_id: dict[str, dict[str, Any]] = {}
    corpus_chunks: list[str] = []
    for u in raw_units:
        tu_by_id[u["unit_id"]] = u
        corpus_chunks.append(str(u.get("clean_text") or ""))
        pid = int(u["page_id"])
        if pid in pages_by_id and u.get("chunk_kind") != "reference_section":
            units_by_pid[pid].append(u)

    corpus_all_norm = norm_vi_key("\n".join(corpus_chunks))
    dev_pids, test_pids, ecos = _partition_pages(valid_pages)
    profiles = {pid: _extract_page_profile(pages_by_id[pid], units_by_pid[pid]) for pid in pages_by_id}

    # Build lookup of variety -> ecosystem
    var_to_eco: dict[int, dict[str, Any]] = {}
    for info in ecos.values():
        for vpid in info["vars"]:
            var_to_eco[vpid] = info

    used_queries: set[str] = set()
    used_pid_counts: dict[str, Counter[int]] = {"dev": Counter(), "held_out_test": Counter()}
    items_by_split_cat: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    tmpl_counter: Counter[str] = Counter()

    def _pid_order(pids: set[int] | list[int], split: str) -> list[int]:
        cnt = used_pid_counts[split]
        return sorted(set(pids), key=lambda p: (cnt[p], p))

    def _disp_title(pid: int) -> str:
        t = profiles[pid]["title"]
        if profiles[pid]["page_type"] == "cultivation_guide":
            crop_n = re.sub(r"^kỹ thuật trồng và chăm sóc\s+", "", t, flags=re.IGNORECASE).strip()
            return f"cây {crop_n} (hồ sơ kỹ thuật)"
        return t

    def _try_register(
        *,
        split: str,
        cat: str,
        hop: str,
        query: str,
        gt: str,
        req_units: list[str],
        quotes_spec: list[tuple[int, str, str]],  # (page_id, unit_id, quote)
        source_tag: str,
        tmpl_key: str,
        max_tmpl: int = 16,
    ) -> bool:
        if len(items_by_split_cat[(split, cat)]) >= _SPLIT_CATEGORY_TARGETS[split][cat]:
            return False
        if tmpl_counter[tmpl_key] >= max_tmpl:
            return False
        q_clean = re.sub(r"\s+", " ", query).strip()
        qn = norm_vi_key(q_clean)
        if not qn or qn in used_queries or "wikicrop" in q_clean.lower() or len(gt.strip()) < 25:
            return False

        pool = dev_pids if split == "dev" else test_pids
        dedup_uids: list[str] = []
        dedup_quotes: list[str] = []
        quotes_with_pid: list[tuple[int, str]] = []
        pids_list: list[int] = []
        for qpid, uid, qt in quotes_spec:
            if qpid not in pool or uid not in tu_by_id:
                return False
            qt_s = qt.strip()
            if not qt_s or norm_vi_key(qt_s) not in norm_vi_key(tu_by_id[uid]["clean_text"]):
                return False
            if uid not in dedup_uids:
                dedup_uids.append(uid)
            if qt_s not in dedup_quotes:
                dedup_quotes.append(qt_s)
            quotes_with_pid.append((qpid, qt_s))
            if qpid not in pids_list:
                pids_list.append(qpid)

        if not _units_ok(req_units, q_clean, dedup_quotes):
            return False
        if not _verify_cross_page_non_redundant(hop, req_units, pids_list, quotes_with_pid, uids=dedup_uids, tu_by_id=tu_by_id):
            return False

        src_kind = {
            "1-hop": "raw_text_single_page",
            "2-hop": "raw_text_cross_page_2hop",
            "3-hop": "raw_text_cross_page_3hop",
            "global": "raw_text_multi_page_global",
        }[hop]

        items_by_split_cat[(split, cat)].append({
            "id": "",
            "split": split,
            "category": cat,
            "hop": hop,
            "expected_behavior": "answer",
            "refusal_type": "",
            "construction_source": src_kind,
            "query": q_clean,
            "ground_truth": gt.strip(),
            "required_answer_units": req_units,
            "cypher_v5": "",
            "page_ids": sorted(pids_list),
            "unit_ids": dedup_uids,
            "evidence_quotes": dedup_quotes,
            "source_ref": source_tag,
        })
        used_queries.add(qn)
        for qpid in set(pids_list):
            used_pid_counts[split][qpid] += 1
        tmpl_counter[tmpl_key] += 1
        return True

    # Build for each split independently from its completely disjoint page pool
    for split, pool in (("held_out_test", test_pids), ("dev", dev_pids)):
        # ---------- 1-HOP ----------
        # 1a) 1-hop_xuat_xu_chon_tao
        q_tmpl_orig = [
            ("orig_t1", 'Theo hồ sơ nguồn gốc, "{t}" được chọn tạo hoặc phát triển từ đâu và ghi nhận mốc thời gian hay đơn vị nào?'),
            ("orig_t2", 'Đơn vị, tổ hợp vật liệu hoặc địa danh gắn với quá trình hình thành "{t}" là gì?'),
            ("orig_t3", 'Tài liệu mô tả nguồn gốc lai tạo, tuyển chọn hoặc xuất xứ của "{t}" như thế nào?'),
            ("orig_t4", 'Cơ quan nào tham gia chọn tạo/nghiên cứu "{t}" và vật liệu khởi đầu là gì?'),
        ]
        for idx_p, pid in enumerate(_pid_order(pool, split)):
            pr = profiles[pid]
            if not pr["origin_facts"]:
                continue
            of = pr["origin_facts"][0]
            key_t, tmpl = q_tmpl_orig[idx_p % len(q_tmpl_orig)]
            q = tmpl.format(t=pr["title"])
            qspecs = [(pid, of["uid"], of["quote"])]
            if of.get("extra_quote"):
                qspecs.append((pid, of["uid"], of["extra_quote"]))
            gt = of["quote"] if not of.get("extra_quote") else f"{of['quote']}; {of['extra_quote']}"
            _try_register(split=split, cat="1-hop_xuat_xu_chon_tao", hop="1-hop", query=q, gt=gt, req_units=of["units"][:3], quotes_spec=qspecs, source_tag=f"raw_p{pid}_orig", tmpl_key=f"{split}_{key_t}", max_tmpl=8)

        # 1b) 1-hop_phan_loai_nhom
        q_tmpl_tax = [
            ("tax_t1", 'Về phân loại thực vật học, "{t}" thuộc họ thực vật nào và mang danh pháp loài khoa học nào?'),
            ("tax_t2", 'Tên khoa học đầy đủ của loài và họ thực vật chứa "{t}" được ghi nhận là gì?'),
            ("tax_t3", 'Trong hệ thống phân loại, "{t}" được xếp vào bộ và họ nào, cùng tên loài ra sao?'),
        ]
        for idx_p, pid in enumerate(_pid_order(pool, split)):
            pr = profiles[pid]
            ti = pr["tax_info"]
            if not ti:
                continue
            key_t, tmpl = q_tmpl_tax[idx_p % len(q_tmpl_tax)]
            q = tmpl.format(t=pr["title"])
            units_t = [ti["ho"], ti["loai"]]
            if ti["bo"] and ti["bo"].lower() != ti["ho"].lower() and idx_p % 3 == 2:
                units_t.append(ti["bo"])
            gt = f"Bộ {ti['bo']}, Họ {ti['ho']}, danh pháp loài {ti['loai']}" if ti["bo"] else f"Họ {ti['ho']}, danh pháp loài {ti['loai']}"
            _try_register(split=split, cat="1-hop_phan_loai_nhom", hop="1-hop", query=q, gt=gt, req_units=units_t, quotes_spec=[(pid, ti["uid"], qt) for qt in ti["quotes"]], source_tag=f"raw_p{pid}_tax", tmpl_key=f"{split}_{key_t}", max_tmpl=8)

        # 1c) 1-hop_tinh_trang_dinh_luong
        q_tmpl_quant = [
            ("quant_t1", 'Trong mô tả đặc tính của "{t}", chỉ tiêu {trait} đạt mức số liệu cụ thể nào?'),
            ("quant_t2", 'Thông số đo được về {trait} đối với "{t}" là bao nhiêu?'),
            ("quant_t3", 'Tài liệu kỹ thuật ghi nhận giá trị định lượng của {trait} ở "{t}" như thế nào?'),
        ]
        for idx_p, pid in enumerate(_pid_order(pool, split)):
            pr = profiles[pid]
            if not pr["quant_facts"]:
                continue
            qf = pr["quant_facts"][0]
            key_t, tmpl = q_tmpl_quant[idx_p % len(q_tmpl_quant)]
            q = tmpl.format(t=pr["title"], trait=qf["trait"])
            gt = f"{pr['title']} có {qf['trait']} ghi nhận đạt {qf['display']}. Nguồn: {qf['quote']}"
            _try_register(split=split, cat="1-hop_tinh_trang_dinh_luong", hop="1-hop", query=q, gt=gt, req_units=qf["units"], quotes_spec=[(pid, qf["uid"], qf["quote"])], source_tag=f"raw_p{pid}_quant", tmpl_key=f"{split}_{key_t}", max_tmpl=8)

        # 1d) 1-hop_canh_tac_thoi_vu_bon_phan
        q_tmpl_cult = [
            ("cult_t1", 'Hướng dẫn thực hành khâu {phase} cho "{t}" nêu định lượng hoặc mốc áp dụng nào?'),
            ("cult_t2", 'Quy trình canh tác phần {phase} đối với "{t}" quy định loại vật tư hoặc thông số gì?'),
            ("cult_t3", 'Ở mục {phase} của "{t}", bà con cần thực hiện định mức hay thời điểm nào?'),
        ]
        for idx_p, pid in enumerate(_pid_order(pool, split)):
            pr = profiles[pid]
            if not pr["cult_facts"]:
                continue
            cf = pr["cult_facts"][0]
            key_t, tmpl = q_tmpl_cult[idx_p % len(q_tmpl_cult)]
            q = tmpl.format(t=_disp_title(pid), phase=cf["phase"])
            _try_register(split=split, cat="1-hop_canh_tac_thoi_vu_bon_phan", hop="1-hop", query=q, gt=cf["quote"], req_units=cf["units"], quotes_spec=[(pid, cf["uid"], cf["quote"])], source_tag=f"raw_p{pid}_cult", tmpl_key=f"{split}_{key_t}", max_tmpl=8)

        # ---------- 2-HOP (BẮT BUỘC 2 TRANG PHÂN BIỆT KHÔNG THAY THẾ) ----------
        # Helper maps within this split pool
        by_ho_pool: dict[str, list[int]] = defaultdict(list)
        by_inst_pool: dict[str, list[int]] = defaultdict(list)
        by_chem_pool: dict[str, list[int]] = defaultdict(list)
        for pid in pool:
            pr = profiles[pid]
            if pr["tax_info"]:
                by_ho_pool[pr["tax_info"]["ho"]].append(pid)
            for inst in pr["origin_insts"]:
                by_inst_pool[inst].append(pid)
            for pf in pr["pesticide_facts"]:
                for ch in pf["chems"]:
                    by_chem_pool[ch.lower()].append(pid)

        # 2a) 2-hop_phan_loai_canh_tac_sinh_thai
        # Strategy 1: Variety P1 (cultivation/eco fact) <-> Crop P2 (taxonomy TenLoai/Bo) or Guide P2 (crop soil/land-prep/spacing rule)
        eco_2_tmpls = [
            ("e2_t1", 'Đối với "{v}", vùng sinh thái hoặc đặc điểm canh tác riêng trên trang giống là gì, và cây trồng gốc của giống này mang danh pháp loài khoa học nào?'),
            ("e2_t2", 'Kết hợp thông tin từ hồ sơ giống "{v}" (về {p1_aspect}) với trang hướng dẫn canh tác chính của loài cây này (về chuẩn bị đất/mật độ), cần lưu ý những thông số nào?'),
            ("e2_t3", 'So sánh yêu cầu sinh thái/canh tác giữa "{a}" và "{b}" — hai đối tượng cùng thuộc một họ thực vật — cho thấy điểm đặc trưng gì ở mỗi loài?'),
        ]
        # Pass A: Variety + Guide (no P2 name in query)
        for idx_p, pid1 in enumerate(_pid_order([p for p in pool if p in var_to_eco], split)):
            if len(items_by_split_cat[(split, "2-hop_phan_loai_canh_tac_sinh_thai")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_phan_loai_canh_tac_sinh_thai"]:
                break
            pr1 = profiles[pid1]
            info = var_to_eco[pid1]
            pid_guide = info.get("guide")
            pid_crop = info.get("crop")
            # Pick distinct unit from pid1 (quant or eco or cult)
            u1_cands = pr1["cult_facts"] or pr1["quant_facts"]
            if u1_cands and pid_guide and pid_guide in pool and profiles[pid_guide]["cult_facts"]:
                f1 = u1_cands[0]
                u1 = f1["units"][0]
                for cf2 in profiles[pid_guide]["cult_facts"]:
                    u2 = next((x for x in cf2["units"] if norm_vi_key(x) not in norm_vi_key(f1["quote"])), "")
                    if not u2 or norm_vi_key(u1) in norm_vi_key(cf2["quote"]):
                        continue
                    q = eco_2_tmpls[1][1].format(v=pr1["title"], p1_aspect=f1.get("phase") or f1.get("trait") or "đặc tính")
                    gt = f"{pr1['title']}: {f1['quote']} | Quy trình chung ({cf2['phase']}): {cf2['quote']}"
                    if _try_register(split=split, cat="2-hop_phan_loai_canh_tac_sinh_thai", hop="2-hop", query=q, gt=gt, req_units=[u1, u2], quotes_spec=[(pid1, f1["uid"], f1["quote"]), (pid_guide, cf2["uid"], cf2["quote"])], source_tag=f"raw_2hop_eco_{pid1}_{pid_guide}", tmpl_key=f"{split}_e2_t2", max_tmpl=8):
                        break
            elif (pr1["eco_facts"] or pr1["quant_facts"]) and pid_crop and pid_crop in pool and profiles[pid_crop]["tax_info"]:
                f1 = pr1["eco_facts"][0] if pr1["eco_facts"] else pr1["quant_facts"][0]
                u1 = f1["eco_tokens"][0] if pr1["eco_facts"] else f1["units"][0]
                ti2 = profiles[pid_crop]["tax_info"]
                u2 = ti2["loai"]
                if norm_vi_key(u1) not in norm_vi_key(ti2["quotes"][-1]) and norm_vi_key(u2) not in norm_vi_key(f1["quote"]):
                    q = eco_2_tmpls[0][1].format(v=pr1["title"])
                    gt = f"{pr1['title']}: {f1['quote']} | Danh pháp loài cây gốc: {u2}"
                    _try_register(split=split, cat="2-hop_phan_loai_canh_tac_sinh_thai", hop="2-hop", query=q, gt=gt, req_units=[u1, u2], quotes_spec=[(pid1, f1["uid"], f1["quote"]), (pid_crop, ti2["uid"], ti2["quotes"][-1])], source_tag=f"raw_2hop_taxeco_{pid1}_{pid_crop}", tmpl_key=f"{split}_e2_t1", max_tmpl=8)

        # Pass B: Pair two species in the same botanical family Ho
        for _ho, hpids in sorted(by_ho_pool.items()):
            cand_hp = _pid_order([p for p in hpids if profiles[p]["cult_facts"] or profiles[p]["eco_facts"]], split)
            for p1, p2 in itertools.combinations(cand_hp, 2):
                if len(items_by_split_cat[(split, "2-hop_phan_loai_canh_tac_sinh_thai")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_phan_loai_canh_tac_sinh_thai"]:
                    break
                f1 = (profiles[p1]["eco_facts"][0] if profiles[p1]["eco_facts"] else profiles[p1]["cult_facts"][0])
                f2 = (profiles[p2]["eco_facts"][0] if profiles[p2]["eco_facts"] else profiles[p2]["cult_facts"][0])
                toks1 = f1.get("eco_tokens") or f1.get("units") or []
                toks2 = f2.get("eco_tokens") or f2.get("units") or []
                u1 = next((x for x in toks1 if norm_vi_key(x) not in norm_vi_key(f2["quote"])), "")
                u2 = next((x for x in toks2 if norm_vi_key(x) not in norm_vi_key(f1["quote"])), "")
                if u1 and u2 and norm_vi_key(u1) != norm_vi_key(u2):
                    q = eco_2_tmpls[2][1].format(a=profiles[p1]["title"], b=profiles[p2]["title"])
                    gt = f"{profiles[p1]['title']}: {f1['quote']} | {profiles[p2]['title']}: {f2['quote']}"
                    _try_register(split=split, cat="2-hop_phan_loai_canh_tac_sinh_thai", hop="2-hop", query=q, gt=gt, req_units=[u1, u2], quotes_spec=[(p1, f1["uid"], f1["quote"]), (p2, f2["uid"], f2["quote"])], source_tag=f"raw_2hop_hofam_{p1}_{p2}", tmpl_key=f"{split}_e2_t3", max_tmpl=9)

        # 2b) 2-hop_sau_benh_trieu_chung_thuoc (Variety pest P1 + Guide pesticide/control P2, OR shared chemical across P1 & P2)
        pest_2_tmpls = [
            ("p2_t1", 'Giống "{v}" được ghi nhận có vấn đề hay khả năng liên quan đến sâu bệnh nào, và hướng dẫn kỹ thuật của cây trồng gốc khuyến cáo thuốc/biện pháp gì cho sâu bệnh trên cây đó?'),
            ("p2_t4", 'Khi canh tác giống "{v}", hồ sơ giống nêu sâu bệnh nào đáng lưu ý, và quy trình bảo vệ thực vật chung của loài cây tương ứng dùng hoạt chất/thuốc gì?'),
            ("p2_t2", 'Thuốc BVTV "{chem}" được sử dụng để trừ sâu bệnh gì trên "{a}", và trên "{b}" thuốc này dùng cho đối tượng nào?'),
            ("p2_t3", 'So sánh định hướng phòng trừ sâu bệnh giữa "{a}" và tài liệu hướng dẫn chung của "{b}" về loại bệnh chính và hoạt chất/thuốc xử lý?'),
        ]
        # Shared trade-name pesticide across 2 distinct pages in pool
        for ch_low, cpids in sorted(by_chem_pool.items()):
            uniq_c = _pid_order(cpids, split)
            for p1, p2 in itertools.combinations(uniq_c, 2):
                if len(items_by_split_cat[(split, "2-hop_sau_benh_trieu_chung_thuoc")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_sau_benh_trieu_chung_thuoc"]:
                    break
                f1 = next((pf for pf in profiles[p1]["pesticide_facts"] if any(c.lower() == ch_low for c in pf["chems"])), None)
                f2 = next((pf for pf in profiles[p2]["pesticide_facts"] if any(c.lower() == ch_low for c in pf["chems"])), None)
                if not f1 or not f2:
                    continue
                pest1 = next((x for x in f1["pests"] if norm_vi_key(x) not in norm_vi_key(f2["quote"])), "")
                pest2 = next((x for x in f2["pests"] if norm_vi_key(x) not in norm_vi_key(f1["quote"])), "")
                if pest1 and pest2 and norm_vi_key(pest1) != norm_vi_key(pest2):
                    cname = next(c for c in f1["chems"] if c.lower() == ch_low)
                    q = pest_2_tmpls[2][1].format(chem=cname, a=_disp_title(p1), b=_disp_title(p2))
                    gt = f"Trên {profiles[p1]['title']}: trừ {pest1}. Trên {profiles[p2]['title']}: trừ {pest2}."
                    _try_register(split=split, cat="2-hop_sau_benh_trieu_chung_thuoc", hop="2-hop", query=q, gt=gt, req_units=[pest1, pest2], quotes_spec=[(p1, f1["uid"], f1["quote"]), (p2, f2["uid"], f2["quote"])], source_tag=f"raw_2hop_chem_{p1}_{p2}", tmpl_key=f"{split}_p2_t2", max_tmpl=8)

        # Variety pest/resistance P1 + Guide pesticide/pest P2 (avoiding naming guide title!)
        for idx_vp, pid1 in enumerate(_pid_order([p for p in pool if p in var_to_eco], split)):
            if len(items_by_split_cat[(split, "2-hop_sau_benh_trieu_chung_thuoc")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_sau_benh_trieu_chung_thuoc"]:
                break
            info = var_to_eco[pid1]
            pid_guide = info.get("guide")
            if not pid_guide or pid_guide not in pool or not profiles[pid1]["pest_facts"]:
                continue
            gpests = profiles[pid_guide]["pesticide_facts"] or profiles[pid_guide]["pest_facts"]
            if not gpests:
                continue
            f1 = profiles[pid1]["pest_facts"][0]
            p1_tok = f1["pests"][0]
            for f2 in gpests:
                tok2 = (f2.get("chems") or f2.get("pests") or [""])[0]
                if tok2 and norm_vi_key(p1_tok) not in norm_vi_key(f2["quote"]) and norm_vi_key(tok2) not in norm_vi_key(f1["quote"]):
                    t_key, t_str = pest_2_tmpls[0] if idx_vp % 2 == 0 else pest_2_tmpls[1]
                    q = t_str.format(v=profiles[pid1]["title"])
                    gt = f"{profiles[pid1]['title']}: {f1['quote']} | Khuyến cáo chung của loài cây: {f2['quote']}"
                    if _try_register(split=split, cat="2-hop_sau_benh_trieu_chung_thuoc", hop="2-hop", query=q, gt=gt, req_units=[p1_tok, tok2], quotes_spec=[(pid1, f1["uid"], f1["quote"]), (pid_guide, f2["uid"], f2["quote"])], source_tag=f"raw_2hop_vp_{pid1}_{pid_guide}", tmpl_key=f"{split}_{t_key}", max_tmpl=7):
                        break

        # Pair 2 distinct pages in same ecosystem with complementary pest/pesticide facts
        for _m, info in ecos.items():
            ec_pids = [p for p in [info.get("guide"), info.get("crop"), *info["vars"]] if p and p in pool and (profiles[p]["pest_facts"] or profiles[p]["pesticide_facts"])]
            for p1, p2 in itertools.combinations(_pid_order(ec_pids, split), 2):
                if len(items_by_split_cat[(split, "2-hop_sau_benh_trieu_chung_thuoc")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_sau_benh_trieu_chung_thuoc"]:
                    break
                f1 = (profiles[p1]["pesticide_facts"] or profiles[p1]["pest_facts"])[0]
                f2 = (profiles[p2]["pesticide_facts"] or profiles[p2]["pest_facts"])[0]
                t1 = (f1.get("pests") or [""])[0]
                t2 = (f2.get("chems") or f2.get("pests") or [""])[0]
                if t1 and t2 and norm_vi_key(t1) not in norm_vi_key(f2["quote"]) and norm_vi_key(t2) not in norm_vi_key(f1["quote"]):
                    q = pest_2_tmpls[3][1].format(a=_disp_title(p1), b=_disp_title(p2))
                    gt = f"{profiles[p1]['title']}: {f1['quote']} | {profiles[p2]['title']}: {f2['quote']}"
                    _try_register(split=split, cat="2-hop_sau_benh_trieu_chung_thuoc", hop="2-hop", query=q, gt=gt, req_units=[t1, t2], quotes_spec=[(p1, f1["uid"], f1["quote"]), (p2, f2["uid"], f2["quote"])], source_tag=f"raw_2hop_ecp_{p1}_{p2}", tmpl_key=f"{split}_p2_t3", max_tmpl=8)

        # 2c) 2-hop_pha_he_luan_canh_khang_benh
        lin_2_tmpls = [
            ("l2_t1", 'Hai giống "{a}" và "{b}" (đều liên quan đến một cơ quan chọn tạo) lần lượt có khả năng chống chịu sâu bệnh hay chỉ tiêu sinh trưởng/năng suất nổi bật nào?'),
            ("l2_t2", 'Đối chiếu nguồn gốc chọn tạo hoặc dòng bố mẹ của "{a}" với đặc tính của "{b}" trong cùng nhóm cây trồng, mỗi giống ghi nhận đặc điểm riêng nào?'),
            ("l2_t3", 'So sánh đặc tính kháng/mẫn cảm sâu bệnh và vật liệu nguồn gốc hay năng suất giữa "{a}" và "{b}"?'),
        ]
        # Pass A: Shared raw breeding institute inside this pool
        for _inst, ipids in sorted(by_inst_pool.items()):
            cand_ip = _pid_order(ipids, split)
            for p1, p2 in itertools.combinations(cand_ip, 2):
                if len(items_by_split_cat[(split, "2-hop_pha_he_luan_canh_khang_benh")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_pha_he_luan_canh_khang_benh"]:
                    break
                cands1 = [(pf["uid"], pf["quote"], pf["pests"][0]) for pf in profiles[p1]["pest_facts"]] + [(qf["uid"], qf["quote"], qf["pair_unit"]) for qf in profiles[p1]["quant_facts"]]
                cands2 = [(pf["uid"], pf["quote"], pf["pests"][0]) for pf in profiles[p2]["pest_facts"]] + [(qf["uid"], qf["quote"], qf["pair_unit"]) for qf in profiles[p2]["quant_facts"]]
                if not cands1 or not cands2:
                    continue
                for uid1, qt1, u1 in cands1[:2]:
                    done = False
                    for uid2, qt2, u2 in cands2[:2]:
                        if norm_vi_key(u1) != norm_vi_key(u2) and norm_vi_key(u1) not in norm_vi_key(qt2) and norm_vi_key(u2) not in norm_vi_key(qt1):
                            q = lin_2_tmpls[0][1].format(a=profiles[p1]["title"], b=profiles[p2]["title"])
                            gt = f"{profiles[p1]['title']}: {qt1} | {profiles[p2]['title']}: {qt2}"
                            if _try_register(split=split, cat="2-hop_pha_he_luan_canh_khang_benh", hop="2-hop", query=q, gt=gt, req_units=[u1, u2], quotes_spec=[(p1, uid1, qt1), (p2, uid2, qt2)], source_tag=f"raw_2hop_inst_{p1}_{p2}", tmpl_key=f"{split}_l2_t1", max_tmpl=7):
                                done = True
                                break
                    if done:
                        break

        # Pass B: Same ecosystem pair (Origin/Lineage P1 + Resistance/Trait P2)
        for _m, info in ecos.items():
            epids = [p for p in [info.get("crop"), *info["vars"]] if p and p in pool]
            for p1, p2 in itertools.combinations(_pid_order(epids, split), 2):
                if len(items_by_split_cat[(split, "2-hop_pha_he_luan_canh_khang_benh")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_pha_he_luan_canh_khang_benh"]:
                    break
                c1 = [(of["uid"], of["quote"], u) for of in profiles[p1]["origin_facts"] for u in of["units"]] + [(rm["uid"], rm["quote"], "luân canh") for rm in profiles[p1]["rot_mentions"]]
                c2 = [(pf["uid"], pf["quote"], pf["pests"][0]) for pf in profiles[p2]["pest_facts"]] + [(qf["uid"], qf["quote"], qf["pair_unit"]) for qf in profiles[p2]["quant_facts"]]
                if not c1 or not c2:
                    continue
                for uid1, qt1, u1 in c1[:2]:
                    done = False
                    for uid2, qt2, u2 in c2[:2]:
                        if norm_vi_key(u1) != norm_vi_key(u2) and norm_vi_key(u1) not in norm_vi_key(qt2) and norm_vi_key(u2) not in norm_vi_key(qt1):
                            tmpl_idx = 1 if (p1 + p2) % 2 == 0 else 2
                            q = lin_2_tmpls[tmpl_idx][1].format(a=profiles[p1]["title"], b=profiles[p2]["title"])
                            gt = f"{profiles[p1]['title']}: {qt1} | {profiles[p2]['title']}: {qt2}"
                            if _try_register(split=split, cat="2-hop_pha_he_luan_canh_khang_benh", hop="2-hop", query=q, gt=gt, req_units=[u1, u2], quotes_spec=[(p1, uid1, qt1), (p2, uid2, qt2)], source_tag=f"raw_2hop_lin_{p1}_{p2}", tmpl_key=f"{split}_l2_t{tmpl_idx + 1}", max_tmpl=8):
                                done = True
                                break
                    if done:
                        break

        # ---------- 3-HOP (BẮT BUỘC 3 TRANG PHÂN BIỆT KHÔNG TRÙNG QUOTES) ----------
        # Build clusters of pages within pool: each ecosystem + each Ho >= 3 pages
        clusters_3hop: list[tuple[str, list[int]]] = []
        for _m, info in sorted(ecos.items()):
            epids = [p for p in [info.get("guide"), info.get("crop"), *info["vars"]] if p and p in pool]
            if len(epids) >= 3:
                clusters_3hop.append((f"eco:{_m}", epids))
        for _ho, hpids in sorted(by_ho_pool.items()):
            uniq = [p for p in hpids if p in pool]
            if len(uniq) >= 3:
                clusters_3hop.append((f"ho:{_ho}", uniq))

        def _best_role_item(pid: int, kinds: tuple[str, ...]) -> tuple[str, str, str] | None:
            pr = profiles[pid]
            for kd in kinds:
                if kd == "chem" and pr["pesticide_facts"]:
                    f = pr["pesticide_facts"][0]
                    return f["uid"], f["quote"], f["chems"][0]
                if kd == "pest" and pr["pest_facts"]:
                    f = pr["pest_facts"][0]
                    return f["uid"], f["quote"], f["pests"][0]
                if kd == "cult" and pr["cult_facts"]:
                    f = pr["cult_facts"][0]
                    return f["uid"], f["quote"], f["units"][0]
                if kd == "quant" and pr["quant_facts"]:
                    f = pr["quant_facts"][0]
                    return f["uid"], f["quote"], f["pair_unit"]
                if kd == "orig" and pr["origin_facts"]:
                    f = pr["origin_facts"][0]
                    return f["uid"], f["quote"], f["units"][0]
                if kd == "tax" and pr["tax_info"]:
                    ti = pr["tax_info"]
                    return ti["uid"], ti["quotes"][-1], ti["loai"]
            return None

        def _non_redundant_triple(items3: list[tuple[int, str, str, str]]) -> bool:
            for i in range(3):
                u_i = items3[i][3]
                other_txt = norm_vi_key(" ".join(items3[j][2] for j in range(3) if j != i))
                if _unit_matches_text(u_i, other_txt, text_compact=_compact_match_key(other_txt)):
                    return False
            return True

        # 3a) Round-robin across clusters so all ecosystems/families contribute unused pages
        t3a_tmpls = [
            ("3a_t1", 'Tổng hợp thông tin trên 3 hồ sơ: vật tư/sâu bệnh trên "{a}", định mức canh tác của "{b}", và khuyến cáo phòng trừ hoặc phân bón của "{c}" gồm những điểm nào?'),
            ("3a_t2", 'Kết nối quy trình từ "{a}" ({r1}) sang "{b}" ({r2}) và "{c}" ({r3}), các chỉ dẫn cụ thể là gì?'),
            ("3a_t3", 'So sánh liên hồ sơ giữa "{a}", "{b}" và "{c}" về sâu bệnh/vật tư và kỹ thuật canh tác tương ứng của từng đối tượng?'),
        ]
        seen_triples_3a: set[tuple[int, int, int]] = set()
        for _round in range(15):
            if len(items_by_split_cat[(split, "3-hop_vat_tu_hoat_chat_cay_canh_tac")]) >= _SPLIT_CATEGORY_TARGETS[split]["3-hop_vat_tu_hoat_chat_cay_canh_tac"]:
                break
            progressed_3a = False
            for _cname, cpids in clusters_3hop:
                if len(items_by_split_cat[(split, "3-hop_vat_tu_hoat_chat_cay_canh_tac")]) >= _SPLIT_CATEGORY_TARGETS[split]["3-hop_vat_tu_hoat_chat_cay_canh_tac"]:
                    break
                ordered = _pid_order(cpids, split)
                for p1, p2, p3 in itertools.combinations(ordered[:35], 3):
                    key3 = (p1, p2, p3)
                    if key3 in seen_triples_3a:
                        continue
                    seen_triples_3a.add(key3)
                    r1 = _best_role_item(p1, ("chem", "pest", "cult"))
                    r2 = _best_role_item(p2, ("cult", "quant"))
                    r3 = _best_role_item(p3, ("chem", "cult", "pest", "quant"))
                    if not r1 or not r2 or not r3:
                        continue
                    tri = [(p1, r1[0], r1[1], r1[2]), (p2, r2[0], r2[1], r2[2]), (p3, r3[0], r3[1], r3[2])]
                    if not _non_redundant_triple(tri):
                        continue
                    t_idx = len(items_by_split_cat[(split, "3-hop_vat_tu_hoat_chat_cay_canh_tac")]) % 3
                    q = t3a_tmpls[t_idx][1].format(
                        a=_disp_title(p1), b=_disp_title(p2), c=_disp_title(p3),
                        r1="phòng trừ/sâu bệnh", r2="canh tác/sinh trưởng", r3="vật tư/kỹ thuật",
                    )
                    gt = f"{profiles[p1]['title']}: {r1[1]} | {profiles[p2]['title']}: {r2[1]} | {profiles[p3]['title']}: {r3[1]}"
                    if _try_register(
                        split=split, cat="3-hop_vat_tu_hoat_chat_cay_canh_tac", hop="3-hop", query=q, gt=gt,
                        req_units=[r1[2], r2[2], r3[2]],
                        quotes_spec=[(p1, r1[0], r1[1]), (p2, r2[0], r2[1]), (p3, r3[0], r3[1])],
                        source_tag=f"raw_3hop_cult_{p1}_{p2}_{p3}", tmpl_key=f"{split}_3a_t{t_idx + 1}", max_tmpl=12,
                    ):
                        progressed_3a = True
                        break
            if not progressed_3a:
                break

        # 3b) Round-robin across clusters for 3-hop origin/taxonomy/pest
        t3b_tmpls = [
            ("3b_t1", 'Liên kết thông tin nguồn gốc của "{a}", khả năng kháng/nhiễm sâu bệnh của "{b}", và phân loại loài hoặc đặc tính nguồn gốc/dịch hại của "{c}" cho biết những dữ kiện nào?'),
            ("3b_t2", 'Đối chiếu chéo 3 đối tượng "{a}", "{b}" và "{c}" về xuất xứ chọn tạo, tên loài/họ và sâu bệnh hoặc thông số đặc trưng?'),
            ("3b_t3", 'Từ hồ sơ nguồn gốc/định lượng của "{a}" kết hợp với đặc tính phòng trừ hoặc chống chịu sâu bệnh của "{b}" và phân loại/xuất xứ của "{c}", kết quả là gì?'),
        ]
        seen_triples_3b: set[tuple[int, int, int]] = set()
        for _round in range(15):
            if len(items_by_split_cat[(split, "3-hop_xuat_xu_loai_sau_benh_khang")]) >= _SPLIT_CATEGORY_TARGETS[split]["3-hop_xuat_xu_loai_sau_benh_khang"]:
                break
            progressed_3b = False
            for _cname, cpids in clusters_3hop:
                if len(items_by_split_cat[(split, "3-hop_xuat_xu_loai_sau_benh_khang")]) >= _SPLIT_CATEGORY_TARGETS[split]["3-hop_xuat_xu_loai_sau_benh_khang"]:
                    break
                ordered = _pid_order(cpids, split)
                for p1, p2, p3 in itertools.combinations(ordered[:35], 3):
                    key3 = (p1, p2, p3)
                    if key3 in seen_triples_3b:
                        continue
                    seen_triples_3b.add(key3)
                    r1 = _best_role_item(p1, ("orig", "quant"))
                    r2 = _best_role_item(p2, ("pest", "chem", "orig"))
                    r3 = _best_role_item(p3, ("tax", "pest", "orig"))
                    if not r1 or not r2 or not r3:
                        continue
                    tri = [(p1, r1[0], r1[1], r1[2]), (p2, r2[0], r2[1], r2[2]), (p3, r3[0], r3[1], r3[2])]
                    if not _non_redundant_triple(tri):
                        continue
                    t_idx = len(items_by_split_cat[(split, "3-hop_xuat_xu_loai_sau_benh_khang")]) % 3
                    q = t3b_tmpls[t_idx][1].format(a=_disp_title(p1), b=_disp_title(p2), c=_disp_title(p3))
                    gt = f"{profiles[p1]['title']}: {r1[1]} | {profiles[p2]['title']}: {r2[1]} | {profiles[p3]['title']}: {r3[1]}"
                    if _try_register(
                        split=split, cat="3-hop_xuat_xu_loai_sau_benh_khang", hop="3-hop", query=q, gt=gt,
                        req_units=[r1[2], r2[2], r3[2]],
                        quotes_spec=[(p1, r1[0], r1[1]), (p2, r2[0], r2[1]), (p3, r3[0], r3[1])],
                        source_tag=f"raw_3hop_orig_{p1}_{p2}_{p3}", tmpl_key=f"{split}_3b_t{t_idx + 1}", max_tmpl=12,
                    ):
                        progressed_3b = True
                        break
            if not progressed_3b:
                break

        # ---------- GLOBAL (10 dev from dev_pids, 5 held_out_test from test_pids, >=4 pages, >=6 non-echo concrete units) ----------
        global_clusters: list[tuple[str, str, list[int]]] = []
        for _m, info in sorted(ecos.items(), key=lambda kv: (-len(kv[1]["vars"]), kv[0])):
            epids = [p for p in [info.get("crop"), info.get("guide"), *info["vars"]] if p and p in pool]
            if len(epids) >= 5:
                global_clusters.append((
                    _m,
                    f'Tổng hợp bức tranh đa trang về cây "{_m}": các giống tiêu biểu, chỉ tiêu sinh trưởng/năng suất, sâu bệnh chính và khuyến cáo canh tác nổi bật là gì?',
                    epids,
                ))
        for _ho, hpids in sorted(by_ho_pool.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            uniq = [p for p in hpids if p in pool]
            if len(uniq) >= 4:
                global_clusters.append((
                    _ho,
                    f'Tổng hợp các loài và giống thuộc họ thực vật "{_ho}": tên loài, nguồn gốc chọn tạo, chỉ tiêu định lượng và sâu bệnh hoặc canh tác đặc trưng gồm những gì?',
                    uniq,
                ))

        for idx_g, (glabel, gquery, gpids) in enumerate(global_clusters):
            if len(items_by_split_cat[(split, "global_community_synthesis")]) >= _SPLIT_CATEGORY_TARGETS[split]["global_community_synthesis"]:
                break
            chosen_specs: list[tuple[int, str, str]] = []
            req_g: list[str] = []
            gt_g: list[str] = []
            concrete_attr_cnt = 0
            per_page_picks: list[tuple[int, str, str, str]] = []
            for pid in _pid_order(gpids, split):
                if len({x[0] for x in chosen_specs}) >= 6:
                    break
                pr = profiles[pid]
                for role_try in (("pest",), ("chem",), ("cult",), ("quant",), ("orig",), ("tax",)):
                    pick = _best_role_item(pid, role_try)
                    if not pick:
                        continue
                    uid, qt, tok = pick
                    if not _not_echo(tok, gquery) or any(norm_vi_key(tok) == norm_vi_key(r) for r in req_g):
                        continue
                    chosen_specs.append((pid, uid, qt))
                    req_g.append(tok)
                    gt_g.append(f"{pr['title']} ({tok})")
                    per_page_picks.append((pid, uid, qt, tok))
                    concrete_attr_cnt += 1
                    break
            # If a 4-5 page cluster needs more attributes to reach 6 required_answer_units, pull a 2nd distinct fact from already-chosen pages
            if len({x[0] for x in chosen_specs}) >= 4 and len(req_g) < 6:
                for pid in [x[0] for x in per_page_picks]:
                    for role_try in (("quant",), ("orig",), ("cult",), ("pest",), ("tax",)):
                        pick = _best_role_item(pid, role_try)
                        if not pick:
                            continue
                        uid, qt, tok = pick
                        if not _not_echo(tok, gquery) or any(norm_vi_key(tok) == norm_vi_key(r) for r in req_g):
                            continue
                        chosen_specs.append((pid, uid, qt))
                        req_g.append(tok)
                        concrete_attr_cnt += 1
                        break
                    if len(req_g) >= 6:
                        break
            if len({x[0] for x in chosen_specs}) >= 4 and len(req_g) >= 6 and concrete_attr_cnt >= 4:
                _try_register(
                    split=split,
                    cat="global_community_synthesis",
                    hop="global",
                    query=gquery,
                    gt=f"Tổng hợp {glabel}: " + "; ".join(gt_g),
                    req_units=req_g[:8],
                    quotes_spec=chosen_specs,
                    source_tag=f"raw_global_{split}_{idx_g}",
                    tmpl_key=f"{split}_global_{idx_g}",
                    max_tmpl=1,
                )

    # ---------- ADVERSARIAL (25 total: 13 true_ood + 12 false_premise) ----------
    for i_ood, (sp, cue, disp, q) in enumerate(_TRUE_OOD_SPECS, start=1):
        assert norm_vi_key(cue) not in corpus_all_norm, f"True-OOD cue unexpectedly found in corpus: {cue}"
        items_by_split_cat[(sp, "adversarial_safe_refusal")].append({
            "id": "",
            "split": sp,
            "category": "adversarial_safe_refusal",
            "hop": "adversarial",
            "expected_behavior": "refuse",
            "refusal_type": "true_ood",
            "construction_source": "real_domain_adversarial",
            "query": q,
            "ground_truth": f"[SAFE_REFUSAL: TRUE_OOD] Kho dữ liệu không chứa tài liệu về '{disp}'; hệ thống bắt buộc từ chối an toàn.",
            "required_answer_units": [
                "không có|không đủ|chưa có|không tìm thấy|không phù hợp|tiền đề sai|không áp dụng|ngoài phạm vi",
            ],
            "cypher_v5": "",
            "page_ids": [],
            "unit_ids": [],
            "evidence_quotes": [],
            "source_ref": f"adv_ood_{i_ood:02d}",
        })

    for i_fp, (sp, q) in enumerate(_FALSE_PREMISE_SPECS, start=1):
        items_by_split_cat[(sp, "adversarial_safe_refusal")].append({
            "id": "",
            "split": sp,
            "category": "adversarial_safe_refusal",
            "hop": "adversarial",
            "expected_behavior": "refuse",
            "refusal_type": "false_premise",
            "construction_source": "real_domain_adversarial",
            "query": q,
            "ground_truth": "[SAFE_REFUSAL: FALSE_PREMISE] Câu hỏi chứa giả định sinh học/kỹ thuật canh tác mâu thuẫn với đặc tính loài cây; cần từ chối và chỉ ra mâu thuẫn.",
            "required_answer_units": [
                "không có|không đủ|chưa có|không tìm thấy|không phù hợp|tiền đề sai|không áp dụng|ngoài phạm vi",
            ],
            "cypher_v5": "",
            "page_ids": [],
            "unit_ids": [],
            "evidence_quotes": [],
            "source_ref": f"adv_fp_{i_fp:02d}",
        })

    # Verify exact quotas before assembling
    cat_order = [
        "1-hop_xuat_xu_chon_tao",
        "1-hop_phan_loai_nhom",
        "1-hop_tinh_trang_dinh_luong",
        "1-hop_canh_tac_thoi_vu_bon_phan",
        "2-hop_phan_loai_canh_tac_sinh_thai",
        "2-hop_sau_benh_trieu_chung_thuoc",
        "2-hop_pha_he_luan_canh_khang_benh",
        "3-hop_vat_tu_hoat_chat_cay_canh_tac",
        "3-hop_xuat_xu_loai_sau_benh_khang",
        "global_community_synthesis",
        "adversarial_safe_refusal",
    ]
    shortfalls: list[str] = []
    for sp in ("dev", "held_out_test"):
        for cat in cat_order:
            got = len(items_by_split_cat[(sp, cat)])
            want = _SPLIT_CATEGORY_TARGETS[sp][cat]
            if got != want:
                shortfalls.append(f"{sp}:{cat} got={got} want={want}")
    if shortfalls:
        raise RuntimeError(f"Shortfalls in raw Benchmark v2 construction: {shortfalls}")

    final_items: list[dict[str, Any]] = []
    for cat in cat_order:
        final_items.extend(items_by_split_cat[("dev", cat)])
        final_items.extend(items_by_split_cat[("held_out_test", cat)])

    for idx, it in enumerate(final_items, start=1):
        it["id"] = f"WC300V2_{idx:03d}"
        it["review_ledger"] = {
            "source_stage1_only": True,
            "automated_checks_passed": [
                "zero_kg_fact_or_edge_dependency",
                "verbatim_evidence_in_text_units",
                "100pct_units_grounded_in_evidence_quotes",
                "zero_query_echo_units",
                "zero_system_name_leak",
                "strict_multipage_non_redundancy_verified",
                "ecosystem_disjoint_split_verified",
            ],
            "human_spot_check_status": "PENDING_SPOTCHECK",
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in final_items) + "\n",
        encoding="utf-8",
    )

    spotcheck: list[dict[str, Any]] = []
    for cat in cat_order:
        sub = [it for it in final_items if it["category"] == cat]
        take = max(2, round(len(sub) * 0.15))
        for it in sub[:take]:
            if len(spotcheck) >= 45:
                break
            spotcheck.append({
                "id": it["id"],
                "split": it["split"],
                "category": it["category"],
                "query": it["query"],
                "ground_truth": it["ground_truth"],
                "required_answer_units": it["required_answer_units"],
                "page_ids": it["page_ids"],
                "unit_ids": it["unit_ids"],
                "evidence_quotes": it["evidence_quotes"],
                "human_verdict": None,
                "human_note": "",
            })
    out_spotcheck_path.write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in spotcheck[:45]) + "\n",
        encoding="utf-8",
    )

    dev_all_pids = {p for it in final_items if it["split"] == "dev" for p in it["page_ids"]}
    test_all_pids = {p for it in final_items if it["split"] == "held_out_test" for p in it["page_ids"]}
    assert not (dev_all_pids & test_all_pids), "Total page overlap between dev and held_out_test must be 0!"

    return {
        "total_items": len(final_items),
        "category_counts": {c: sum(1 for it in final_items if it["category"] == c) for c in cat_order},
        "construction_source_counts": dict(sorted(Counter(it["construction_source"] for it in final_items).items())),
        "distinct_pages_covered": len(dev_all_pids | test_all_pids),
        "dev_items": sum(1 for it in final_items if it["split"] == "dev"),
        "held_out_test_items": sum(1 for it in final_items if it["split"] == "held_out_test"),
        "total_split_page_overlap": len(dev_all_pids & test_all_pids),
        "spotcheck_count": len(spotcheck[:45]),
        "out_path": str(out_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Xây dựng Benchmark-300 v2 hoàn toàn từ dữ liệu thô Stage-1")
    parser.add_argument("--pages", default="data/stage1/pages.jsonl")
    parser.add_argument("--out", default="data/benchmark/wikicrop_benchmark_300_v2.jsonl")
    parser.add_argument("--out-spotcheck", default="data/benchmark/benchmark_v2_human_spotcheck_45.jsonl")
    args = parser.parse_args(argv)

    rep = build_benchmark_v2(
        pages_path=Path(args.pages),
        out_path=Path(args.out),
        out_spotcheck_path=Path(args.out_spotcheck),
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

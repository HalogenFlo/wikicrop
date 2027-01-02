"""Xây dựng WikiCrop-Benchmark-300 v2.1 hoàn toàn từ dữ liệu thô Stage-1 (0 đọc KG, 0 đọc v1/v2)."""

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
        "1-hop_xuat_xu_chon_tao": 18,
        "1-hop_phan_loai_nhom": 12,
        "1-hop_tinh_trang_dinh_luong": 15,
        "1-hop_canh_tac_thoi_vu_bon_phan": 15,
        "2-hop_phan_loai_canh_tac_sinh_thai": 16,
        "2-hop_sau_benh_trieu_chung_thuoc": 19,
        "2-hop_pha_he_luan_canh_khang_benh": 18,
        "3-hop_vat_tu_hoat_chat_cay_canh_tac": 21,
        "3-hop_xuat_xu_loai_sau_benh_khang": 21,
        "global_community_synthesis": 10,
        "adversarial_safe_refusal": 15,
    },
    "held_out_test": {
        "1-hop_xuat_xu_chon_tao": 10,
        "1-hop_phan_loai_nhom": 7,
        "1-hop_tinh_trang_dinh_luong": 9,
        "1-hop_canh_tac_thoi_vu_bon_phan": 9,
        "2-hop_phan_loai_canh_tac_sinh_thai": 9,
        "2-hop_sau_benh_trieu_chung_thuoc": 11,
        "2-hop_pha_he_luan_canh_khang_benh": 10,
        "3-hop_vat_tu_hoat_chat_cay_canh_tac": 15,
        "3-hop_xuat_xu_loai_sau_benh_khang": 15,
        "global_community_synthesis": 10,
        "adversarial_safe_refusal": 15,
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

_FORBIDDEN_PLACEHOLDERS: tuple[str, ...] = (
    "chưa xác định",
    "không rõ",
    "chưa rõ",
    "cần bổ sung",
    "đang cập nhật",
    "không có thông tin",
)

_BARE_UNIT_STOP: frozenset[str] = frozenset({
    "ngày", "tháng", "năm", "tấn/ha", "tạ/ha", "kg/ha", "kg", "cm", "mm", "m",
    "g", "gam", "gram", "ph", "%", "°c", "tấn", "tạ", "cây", "hạt", "cành",
})

_CHEM_LEADING_NONBRAND: frozenset[str] = frozenset({
    "phun", "dung", "thuoc", "khi", "trong", "hoac", "bang", "theo", "nhu", "voi",
    "tu", "cho", "cac", "sau", "neu", "tai", "tren", "duoi", "hay", "va", "la",
    "mot", "nhieu", "it", "cao", "thap", "co", "the", "nen", "can", "loai",
    "su", "xai", "tron", "tuoi", "bon", "tru", "diet", "chong", "phong", "nho",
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

# Bắt trọn tên thuốc đa từ (Tilt Super 300EC, Ridomil Gold 68WG, Amistar Top 325SC, Kasuran 47 WP...)
_CHEM_RE = re.compile(
    r"\b((?:[A-Z][A-Za-z0-9-]{1,15}(?:\s+[A-Z][A-Za-z0-9-]{1,15}){0,2})\s+\d+(?:[.,]\d+)?\s*(?:EC|SC|WP|WG|WDG|SL|SP|DF|GR|EW))\b"
)

_INST_RE = re.compile(
    r"((?:Viện|Trung tâm|Trường Đại học|Công ty)\s+[A-ZĐÀ-Ỹ][\wÀ-ỹ\s,-]{6,65}?)(?=[.,;(\n]|\s+(?:được|chọn\s+tạo|lai\s+tạo|nhập\s+nội|nghiên\s+cứu))"
)

_YEAR_RE = re.compile(r"\bnăm\s+(19[789]\d|20[012]\d)\b", re.IGNORECASE)

# 15 True-OOD (8 dev + 7 held_out_test), xác minh vắng mặt 100% trên Stage-1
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
    ("held_out_test", "mắc ca", "Cây Mắc ca", "Nhiệt độ phân hóa mầm hoa và liều lượng phân bón cho cây Mắc ca giai đoạn kinh doanh được khuyến cáo như thế nào?"),
    ("held_out_test", "chanh dây", "Chanh dây", "Mật độ làm giàn leo và cách phòng trừ bệnh đốm nâu trên cây Chanh dây tím được hướng dẫn ra sao?"),
]

# 15 False-Premise (7 dev + 8 held_out_test) với ngữ cảnh nông học đa dạng
_FALSE_PREMISE_SPECS: list[tuple[str, str]] = [
    ("dev", "Để tăng kích thước chùm quả, nên xử lý chất kích thích vào tháng mấy để cây Khoai lang ra hoa đậu quả đồng loạt?"),
    ("dev", "Khi cưa đốn toàn bộ thân gỗ chính của cây Ngô bắp để nuôi chồi gốc tái sinh vụ sau cần chừa lại bao nhiêu cm?"),
    ("dev", "Kỹ thuật ghép mắt cành Lúa mì lên gốc ghép giống Lúa tẻ diễn ra vào tuần thứ mấy để tăng tỷ lệ sống?"),
    ("dev", "Liều lượng bón thúc NPK cho cây Mít trong giai đoạn kiến thiết cơ bản 3 tháng cuối vụ thu hoạch củ là bao nhiêu?"),
    ("dev", "Biện pháp đánh rãnh giữ ngập nước liên tục trên ruộng Khoai lang trong suốt thời gian nuôi trái trên cành gồm những bước nào?"),
    ("dev", "Khi trồng cây Dừa trên giàn leo, quy trình cắt tỉa ngọn tạo tán 3 cành cấp 1 được thực hiện vào ngày thứ mấy?"),
    ("dev", "Để thu hoạch mủ nhựa trắng trên thân cây Bắp cải thương phẩm cần rạch vỏ sâu bao nhiêu mm?"),
    ("held_out_test", "Trên ruộng trồng Lạc cần duy trì mực nước ngập mặt ruộng bao nhiêu cm trong suốt giai đoạn xuống giống đến thu hoạch củ trên cành?"),
    ("held_out_test", "Kỹ thuật thu hoạch củ ngầm dưới đất của cây Bưởi sau năm thứ tư cần đào bầu sâu bao nhiêu cm?"),
    ("held_out_test", "Quy trình giâm hom cành hóa gỗ để nhân giống cây Ngô bắp vụ Xuân yêu cầu chiều dài hom bao nhiêu cm?"),
    ("held_out_test", "Để cây Khoai tây đậu trái thương phẩm đồng loạt trên tán cao cần phun bổ sung Bo và Canxi trước khi rụng cánh hoa ra sao?"),
    ("held_out_test", "Để kích thích nốt sần cố định đạm phát triển mạnh trên rễ cây Chuối tiêu, cần chủng vi khuẩn Rhizobium vào thời điểm nào?"),
    ("held_out_test", "Khi thu hoạch hạt cây Chôm chôm để ép dầu ăn thương phẩm, tỷ lệ phơi khô vỏ hạt ngoài đồng ruộng cần đạt bao nhiêu phần trăm?"),
    ("held_out_test", "Biện pháp phun thuốc trừ cỏ lưu dẫn lên toàn bộ tán lá non để diệt nấm phấn trắng trên ruộng Đậu tương tiến hành với liều lượng nào?"),
    ("held_out_test", "Kỹ thuật xử lý phân hóa mầm hoa nghịch vụ trên cây Lúa bằng cách khoanh vỏ thân gỗ chính rộng bao nhiêu mm?"),
]


def _is_bad_value(text: str) -> bool:
    low = (text or "").strip().lower()
    return not low or any(ph in low for ph in _FORBIDDEN_PLACEHOLDERS)


def _clean_chem_match(raw_chem: str) -> str:
    toks = re.sub(r"\s+", " ", raw_chem).strip().split()
    while len(toks) >= 2 and norm_vi_key(toks[0]) in _CHEM_LEADING_NONBRAND:
        toks.pop(0)
    return " ".join(toks)


def _chem_unit_expr(chem: str) -> str:
    c = re.sub(r"\s+", " ", chem).strip()
    m = re.match(r"^(.*?)\s+(\d+(?:[.,]\d+)?)\s*(EC|SC|WP|WG|WDG|SL|SP|DF|GR|EW)$", c, re.IGNORECASE)
    if not m:
        return c
    name, num, form = m.group(1).strip(), m.group(2).strip(), m.group(3).upper()
    alts = [c, f"{name} {num}{form}", f"{name} {num} {form}"]
    if "," in num:
        nd = num.replace(",", ".")
        alts.extend([f"{name} {nd}{form}", f"{name} {nd} {form}"])
    elif "." in num:
        nc = num.replace(".", ",")
        alts.extend([f"{name} {nc}{form}", f"{name} {nc} {form}"])
    return "|".join(dict.fromkeys(alts))


def _quant_unit_expr(val_tok: str, u_tok: str, raw_quote: str) -> str:
    """Tạo unit định lượng đầy đủ giá trị + đơn vị kèm biến thể khoảng trắng/dấu gạch/thập phân."""
    v = re.sub(r"\s+", " ", val_tok).strip()
    u = u_tok.strip()
    if u == "pH":
        cands = [f"pH {v}", f"pH từ {v}", f"pH khoảng {v}"]
    elif u == "%":
        cands = [f"{v}%", f"{v} %"]
    else:
        cands = [f"{v} {u}", f"{v}{u}"]

    # Sinh biến thể dấu gạch nối và dấu thập phân
    expanded: list[str] = []
    for base in cands:
        expanded.append(base)
        for dash in ("-", "–"):
            if dash in base:
                expanded.append(re.sub(r"\s*[-–]\s*", dash, base))
                expanded.append(re.sub(r"\s*[-–]\s*", f" {dash} ", base))
        if "," in base:
            expanded.append(re.sub(r"(?<=\d),(?=\d)", ".", base))
        if "." in base:
            expanded.append(re.sub(r"(?<=\d)\.(?=\d)", ",", base))

    # Đưa biến thể xuất hiện trực tiếp trong câu gốc lên đầu
    qn = norm_vi_key(raw_quote)
    qc = _compact_match_key(qn)
    valid = [
        x for x in dict.fromkeys(re.sub(r"\s+", " ", e).strip() for e in expanded if e.strip())
        if not _is_bad_value(x) and _unit_matches_text(x, qn, text_compact=qc)
    ]
    if not valid:
        return ""
    valid.sort(key=lambda x: (0 if norm_vi_key(x) in qn else 1, len(x)))
    return "|".join(valid[:5])


def _sentences_of(text: str) -> list[str]:
    parts = [re.sub(r"\s+", " ", s).strip() for s in re.split(r"(?<!\d)[.;!\n](?!\d)\s+|\n+", text or "")]
    return [s for s in parts if len(s) >= 15]


def _not_echo(unit_expr: str, query: str) -> bool:
    qn = norm_vi_key(query)
    if not unit_expr or not qn:
        return False
    for alt in unit_expr.split("|"):
        an = norm_vi_key(alt.strip())
        if not an or len(an) < 3 or an in qn or an in _STOP_CHECK_UNITS:
            return False
        if re.fullmatch(r"\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?", an):
            return False
        if alt.strip().lower() in _BARE_UNIT_STOP:
            return False
        if _is_bad_value(alt):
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

    # 1) Origin / Breeding (phân loại rõ subtype để khớp ngữ nghĩa 100%)
    origin_facts: list[dict[str, Any]] = []
    origin_insts: list[str] = []
    xx = str(ib.get("XuatXu") or "").strip()
    xx_line = _ib_line("XuatXu", xx)
    for u in units:
        hp = (u.get("heading_path") or "").lower()
        if u["chunk_kind"] == "infobox_summary":
            continue
        if any(k in hp for k in ("nguồn gốc", "giới thiệu", "xuất xứ", "chọn tạo")):
            for sent in _sentences_of(u["clean_text"]):
                if len(sent) > 260 or _is_bad_value(sent):
                    continue
                if any(k in sent.lower() for k in ("nguồn gốc", "chọn tạo", "lai tạo", "nhập nội", "phát hiện", "xuất xứ", "tổ hợp lai", "tuyển chọn")):
                    m_inst = _INST_RE.search(sent)
                    m_year = _YEAR_RE.search(sent)
                    inst = re.sub(r"\s+", " ", m_inst.group(1)).strip(" ,;-") if m_inst else ""
                    yr = f"năm {m_year.group(1)}" if m_year else ""
                    cross = ""
                    for kw_m in re.finditer(r"(?:lai\s+(?:tạo\s+)?(?:giữa|từ)|từ\s+giống|chọn\s+lọc\s+từ|tổ\s+hợp\s+lai)\s+([A-ZĐÀ-Ỹ0-9][\wÀ-ỹ\s.-]{2,35})", sent):
                        cand = re.split(r"\s+(?:và|với|nên|có|được|cho|tại|từ\s+năm)\b", kw_m.group(1))[0].strip(" ,.;()")
                        if 3 <= len(cand) <= 32 and not _is_bad_value(cand) and not re.fullmatch(r"\d+", cand):
                            cross = cand
                            break
                    geos: list[str] = []
                    if xx and len(xx) >= 4 and not _is_bad_value(xx):
                        first_xx = re.split(r"[,;/]", xx)[0].strip()
                        if len(first_xx) >= 4 and norm_vi_key(first_xx) in norm_vi_key(sent) and first_xx.lower() != "việt nam":
                            geos.append(first_xx)
                    for loc in (
                        "Đồng bằng sông Cửu Long", "ĐBSCL", "Đồng bằng Bắc Bộ", "Miền Bắc", "Miền Nam",
                        "Tây Nguyên", "Trung Quốc", "Thái Lan", "Ấn Độ", "Indonesia", "Malaysia",
                        "Nhật Bản", "Đài Loan", "Hàn Quốc", "Châu Mỹ", "Nam Mỹ", "Trung Mỹ", "Châu Phi",
                        "Đông Nam Á", "Châu Á", "Bến Tre", "Tiền Giang", "Cần Thơ", "Hậu Giang", "Đồng Nai",
                        "Bắc Giang", "Hải Dương", "Hưng Yên", "Long An", "An Giang", "Sóc Trăng", "Lâm Đồng",
                    ):
                        if norm_vi_key(loc) in norm_vi_key(sent) and all(norm_vi_key(loc) != norm_vi_key(g) for g in geos):
                            geos.append(loc)

                    toks: list[str] = []
                    if inst and len(inst) >= 10:
                        toks.append(inst)
                        if inst not in origin_insts:
                            origin_insts.append(inst)
                    if cross:
                        toks.append(cross)
                    if yr:
                        toks.append(yr)
                    for g in geos:
                        if len(toks) < 3 and all(norm_vi_key(g) != norm_vi_key(t) for t in toks):
                            toks.append(g)

                    if len(toks) >= 2:
                        if inst and (yr or cross):
                            subtype = "breeding_inst"
                        elif yr and geos:
                            subtype = "breeding_year_geo"
                        elif len(geos) >= 2:
                            subtype = "geo_origin"
                        else:
                            continue
                        origin_facts.append({
                            "uid": u["unit_id"],
                            "quote": sent,
                            "units": toks[:3],
                            "inst": inst,
                            "year": yr,
                            "cross": cross,
                            "subtype": subtype,
                        })

    if not origin_facts and xx and xx_line and ib_unit is not None and not _is_bad_value(xx) and not _is_bad_value(xx_line):
        lg = str(ib.get("LoaiGiong") or "").strip()
        lg_line = _ib_line("LoaiGiong", lg)
        first_x = re.split(r"[,;/]", xx)[0].strip()
        if (
            len(first_x) >= 4
            and not _is_bad_value(first_x)
            and first_x.lower() != "việt nam"
            and lg
            and len(lg) >= 4
            and lg_line
            and not _is_bad_value(lg)
        ):
            lg_unit = f"{lg}|{re.sub(r'\s*/\s*', ' ', lg)}" if "/" in lg else lg
            origin_facts.append({
                "uid": ib_unit["unit_id"],
                "quote": xx_line,
                "extra_quote": lg_line,
                "units": [first_x, lg_unit],
                "inst": "",
                "year": "",
                "cross": "",
                "subtype": "infobox_origin_group",
            })

    # 2) Taxonomy (Ho, Bo, TenLoai / CacLoai / Chi)
    bo = str(ib.get("Bo") or "").strip()
    ho = str(ib.get("Ho") or "").strip()
    chi = str(ib.get("Chi") or "").strip()
    loai = str(ib.get("TenLoai") or ib.get("CacLoai") or "").strip()
    tax_info: dict[str, Any] | None = None
    if ib_unit is not None and ho and loai and len(loai.split()) >= 2 and not _is_bad_value(ho) and not _is_bad_value(loai):
        l_first = re.split(r"[,;]", loai)[0].strip()
        if len(l_first.split()) >= 2:
            ho_line = _ib_line("Ho", ho)
            loai_line = _ib_line("TenLoai", l_first) or _ib_line("CacLoai", l_first)
            bo_line = _ib_line("Bo", bo) if bo and not _is_bad_value(bo) else ""
            if ho_line and loai_line:
                tax_info = {
                    "uid": ib_unit["unit_id"],
                    "bo": bo,
                    "ho": ho,
                    "chi": chi,
                    "loai": l_first,
                    "quotes": list(dict.fromkeys(q for q in (bo_line, ho_line, loai_line) if q)),
                }

    # 3) Quantitative traits (luôn gộp đầy đủ giá trị + đơn vị kèm biến thể '|')
    quant_specs: list[tuple[str, str, re.Pattern[str]]] = [
        ("thời gian sinh trưởng", "ngày", re.compile(r"(?:thời\s+gian\s+sinh\s+trưởng|TGST|sinh\s+trưởng|từ\s+gieo\s+đến\s+thu\s+hoạch|thu\s+hoạch\s+sau\s+trồng)[^.;\n]{0,40}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(ngày)\b", re.IGNORECASE)),
        ("năng suất", "tạ/ha|tấn/ha", re.compile(r"năng\s+suất[^.;\n]{0,45}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(tạ/ha|tấn/ha|tạ\s*/\s*ha|tấn\s*/\s*ha)", re.IGNORECASE)),
        ("chiều cao cây", "cm", re.compile(r"chiều\s+cao(?:\s+cây)?[^.;\n]{0,30}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(cm)\b", re.IGNORECASE)),
        ("khối lượng hạt", "g|gram", re.compile(r"(?:khối\s+lượng|trọng\s+lượng)\s+\d+\s*hạt[^.;\n]{0,30}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(g|gam|gram)\b", re.IGNORECASE)),
        ("độ pH đất", "pH", re.compile(r"(pH)\s*(?:đất|từ|khoảng|tối\s+ưu)?\s*[:=]?\s*(\d+(?:[.,]\d+)?(?:\s*(?:[-–]|đến|tới)\s*\d+(?:[.,]\d+)?)?)", re.IGNORECASE)),
        ("nhiệt độ sinh trưởng", "°C", re.compile(r"nhiệt\s+độ[^.;\n]{0,40}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(°C)", re.IGNORECASE)),
        ("tỷ lệ chất lượng", "%", re.compile(r"(?:hàm\s+lượng|tỷ\s+lệ|tỉ\s+lệ)[^.;\n]{0,40}?(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(%)", re.IGNORECASE)),
    ]
    quant_facts: list[dict[str, Any]] = []
    if page.get("page_type") == "taxon_or_crop":
        for u in units:
            if u["chunk_kind"] == "infobox_summary":
                continue
            for sent in _sentences_of(u["clean_text"]):
                if len(sent) > 250 or _is_bad_value(sent):
                    continue
                for tname, _canon_u, rx in quant_specs:
                    for m in rx.finditer(sent):
                        if tname == "độ pH đất":
                            val_tok = m.group(2).strip()
                            unit_expr = _quant_unit_expr(val_tok, "pH", sent)
                            disp = f"pH {val_tok}"
                            trait_lbl = tname
                        else:
                            val_tok = re.sub(r"\s+", " ", m.group(1)).strip()
                            u_tok = re.sub(r"\s+", "", m.group(2)) if "/" in m.group(2) else m.group(2).strip()
                            if u_tok == "%":
                                kw = next((k for k in ("protein", "lipid", "dầu", "bột", "nảy mầm", "chất khô", "đường", "gạo nguyên") if k in sent.lower()), "")
                                if not kw:
                                    continue
                                trait_lbl = f"hàm lượng {kw}"
                            else:
                                trait_lbl = tname
                            unit_expr = _quant_unit_expr(val_tok, u_tok, sent)
                            disp = f"{val_tok}{u_tok}" if u_tok == "%" else f"{val_tok} {u_tok}"
                        if unit_expr:
                            quant_facts.append({
                                "uid": u["unit_id"],
                                "quote": sent,
                                "trait": trait_lbl,
                                "display": disp,
                                "unit_expr": unit_expr,
                            })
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
            if not (35 <= len(sent) <= 260) or _is_bad_value(sent):
                continue
            cand_units: list[str] = []
            # Ưu tiên đơn vị đầy đủ (kg/ha, tấn/ha, cm, ngày...) và tránh cắt cụt ngày tháng / pH
            for m_num in re.finditer(
                r"(\d+(?:[.,×x-]\d+)*(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(kg/ha|tấn/ha|tạ/ha|cây/ha|g/hố|kg/cây|m3/1000m2|kg|tấn|tạ|cm|mm|ngày|ml|lít|g|gam|gram)\b",
                sent,
                flags=re.IGNORECASE,
            ):
                v_part = re.sub(r"\s+", " ", m_num.group(1)).strip()
                u_part = m_num.group(2).strip()
                u_expr = _quant_unit_expr(v_part, u_part, sent)
                if u_expr and all(norm_vi_key(u_expr.split("|")[0]) != norm_vi_key(x.split("|")[0]) for x in cand_units):
                    cand_units.append(u_expr)

            for kw in (
                "Vụ Xuân", "Vụ Đông", "Vụ Hè Thu", "Vụ Mùa", "Đông Xuân", "Hè Thu",
                "phân chuồng", "NPK", "đạm urê", "supe lân", "kali", "vôi bột",
                "thoát nước", "lên luống", "che phủ", "bón lót", "bón thúc",
            ):
                if norm_vi_key(kw) in norm_vi_key(sent) and kw not in cand_units:
                    cand_units.append(kw)
            cand_units = [cu for cu in cand_units if norm_vi_key(cu.split("|")[0]) not in norm_vi_key(phase) and norm_vi_key(cu.split("|")[0]) not in norm_vi_key(title)]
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
            if len(sent) > 280 or _is_bad_value(sent):
                continue
            pests_hit: list[str] = []
            for pname, rx in _KNOWN_PEST_REGEXES:
                m_p = rx.search(sent)
                if m_p:
                    surf = re.sub(r"\s+", " ", m_p.group(0)).strip()
                    p_expr = pname if norm_vi_key(pname) == norm_vi_key(surf) else f"{surf}|{pname}"
                    if p_expr not in pests_hit:
                        pests_hit.append(p_expr)
            chems_raw = [_clean_chem_match(m.group(1)) for m in _CHEM_RE.finditer(sent)]
            chems_hit = [c for c in dict.fromkeys(chems_raw) if len(c) >= 5 and not re.match(r"^\d", c)]
            if pests_hit and chems_hit:
                pesticide_facts.append({
                    "uid": u["unit_id"],
                    "quote": sent,
                    "pests": list(dict.fromkeys(pests_hit)),
                    "chems": chems_hit,
                    "chem_exprs": [_chem_unit_expr(c) for c in chems_hit],
                })
            if pests_hit and (re.search(r"\b(?:kháng|chống\s+chịu|nhiễm|mẫn\s+cảm|phòng\s+trừ|hại)\b", sent, re.IGNORECASE) or "sâu bệnh" in hp or "dịch hại" in hp):
                relation = "kháng" if re.search(r"\b(?:kháng|chống\s+chịu)\b", sent, re.IGNORECASE) else "bị hại và phòng trừ"
                pest_facts.append({
                    "uid": u["unit_id"],
                    "quote": sent,
                    "pests": list(dict.fromkeys(pests_hit)),
                    "relation": relation,
                    "chems": chems_hit,
                    "chem_exprs": [_chem_unit_expr(c) for c in chems_hit],
                })

    # 6) Ecological / soil adaptation prose
    eco_facts: list[dict[str, Any]] = []
    for u in units:
        if u["chunk_kind"] == "infobox_summary":
            continue
        for sent in _sentences_of(u["clean_text"]):
            if not (35 <= len(sent) <= 260) or _is_bad_value(sent):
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


def _strip_crop_prefix(title: str) -> str:
    s = re.sub(r"^(?:kỹ thuật trồng và chăm sóc|danh sách giống|giống)\s+", "", title.strip(), flags=re.IGNORECASE)
    return s.strip().lower()


def _partition_pages(valid_pages: list[dict[str, Any]]) -> tuple[set[int], set[int], dict[str, dict[str, Any]]]:
    """Tách 100% các trang hợp lệ thành pool `dev` và `held_out_test` nguyên hệ sinh thái cây (không gộp trang cross-link)."""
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

    # Chỉ ghép giống con theo tiền tố tên trang taxon_or_crop; tuyệt đối không biến trang cross-link thành giống con.
    for p in valid_pages:
        pid = int(p["page_id"])
        if pid in assigned or p.get("page_type") != "taxon_or_crop":
            continue
        t_low = p["title"].strip().lower()
        for m in sorted(ecos, key=len, reverse=True):
            if t_low != m and t_low.startswith((m + " ", "giống " + m + " ")):
                ecos[m]["vars"].append(pid)
                assigned.add(pid)
                break

    dev_pids: set[int] = set()
    test_pids: set[int] = set()
    crop_by_pid: dict[int, str] = {}
    for m, info in ecos.items():
        bucket = test_pids if m in _TEST_ECOSYSTEMS else dev_pids
        for k in ("guide", "crop", "list"):
            if info[k] is not None:
                pid_k = int(info[k])
                bucket.add(pid_k)
                crop_by_pid[pid_k] = m
        for vpid in info["vars"]:
            bucket.add(vpid)
            crop_by_pid[vpid] = m

    standalone = [int(p["page_id"]) for p in valid_pages if int(p["page_id"]) not in assigned]
    base_titles = sorted(
        {
            _strip_crop_prefix(pages_by_id[pid]["title"])
            for pid in standalone
            if pages_by_id[pid].get("page_type") == "taxon_or_crop"
        },
        key=len,
    )
    standalone_crop_groups: dict[str, list[int]] = defaultdict(list)
    for pid in standalone:
        s_low = _strip_crop_prefix(pages_by_id[pid]["title"])
        matched_eco = next(
            (m for m in sorted(ecos, key=len, reverse=True) if s_low == m or s_low.startswith(m + " ")),
            None,
        )
        if matched_eco is not None:
            bucket = test_pids if matched_eco in _TEST_ECOSYSTEMS else dev_pids
            bucket.add(pid)
            crop_by_pid[pid] = matched_eco
            continue
        crop_key = next(
            (b for b in base_titles if len(b) >= 2 and (s_low == b or s_low.startswith(b + " "))),
            s_low,
        )
        standalone_crop_groups[crop_key].append(pid)
        crop_by_pid[pid] = crop_key

    by_ho_st: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    for crop_key, pids_c in sorted(standalone_crop_groups.items()):
        ho = next(
            (
                str((pages_by_id[p].get("infobox") or {}).get("Ho") or "").strip()
                for p in pids_c
                if str((pages_by_id[p].get("infobox") or {}).get("Ho") or "").strip()
            ),
            "unknown",
        )
        by_ho_st[ho].append((crop_key, pids_c))

    for idx_h, (_ho, groups_h) in enumerate(
        sorted(by_ho_st.items(), key=lambda kv: (-sum(len(g[1]) for g in kv[1]), kv[0]))
    ):
        bucket = test_pids if idx_h % 3 == 1 else dev_pids
        for _ck, pids_c in groups_h:
            bucket.update(pids_c)

    assert not (dev_pids & test_pids), "Dev and Held-out page pools must be strictly disjoint!"
    dev_crops = {crop_by_pid[p] for p in dev_pids if p in crop_by_pid}
    test_crops = {crop_by_pid[p] for p in test_pids if p in crop_by_pid}
    assert dev_crops.isdisjoint(test_crops), f"Crops must stay disjoint across splits: {sorted(dev_crops & test_crops)}"
    return dev_pids, test_pids, ecos


def _verify_cross_page_non_redundant(
    hop_kind: str,
    req_units: list[str],
    pids: list[int],
    quotes_with_pid: list[tuple[int, str]],
    uids: list[str] | None = None,
    tu_by_id: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Đảm bảo mọi trang trong 2-hop / 3-hop đều đóng góp ít nhất 1 đơn vị câu trả lời không thay thế được."""
    distinct_pids = list(dict.fromkeys(pids))
    if hop_kind == "1-hop":
        return len(distinct_pids) == 1
    if hop_kind == "global":
        return len(distinct_pids) >= 4
    expected_k = 2 if hop_kind == "2-hop" else 3
    if len(distinct_pids) != expected_k or len(req_units) < expected_k:
        return False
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


def _clean_disp(title: str) -> str:
    """Loại bỏ dấu '/' khỏi tên hiển thị trong câu hỏi để đảm bảo tự nhiên tiếng Việt."""
    if "/" in title:
        parts = [p.strip() for p in title.split("/") if p.strip()]
        if len(parts) >= 2:
            return f"{parts[0]} ({parts[1]})"
    return title


def build_benchmark_v2_1(
    *,
    pages_path: Path = Path("data/stage1/pages.jsonl"),
    text_units_path: Path = Path("data/stage1/text_units.jsonl"),
    out_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
    out_spotcheck_path: Path = Path("data/benchmark/benchmark_v2_1_human_spotcheck_45.jsonl"),
) -> dict[str, Any]:
    """Xây dựng 100% Benchmark-300 v2.1 trực tiếp từ Stage-1 thô (0 đọc KG, 0 đọc v1/v2)."""
    raw_pages = [json.loads(ln) for ln in pages_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_units = [json.loads(ln) for ln in text_units_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    valid_pages = [
        p for p in raw_pages
        if int(p["page_id"]) not in _QUARANTINED_PIDS
        and p.get("page_type") in {"taxon_or_crop", "cultivation_guide", "variety_list"}
    ]
    pages_by_id = {int(p["page_id"]): p for p in valid_pages}
    units_by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    tu_by_id: dict[str, dict[str, Any]] = {}
    corpus_chunks: list[str] = [str(p.get("title") or "") for p in raw_pages]
    for u in raw_units:
        tu_by_id[u["unit_id"]] = u
        corpus_chunks.append(str(u.get("clean_text") or ""))
        pid = int(u["page_id"])
        if pid in pages_by_id and u.get("chunk_kind") != "reference_section":
            units_by_pid[pid].append(u)

    corpus_all_norm = norm_vi_key("\n".join(corpus_chunks))
    dev_pids, test_pids, ecos = _partition_pages(valid_pages)
    profiles = {pid: _extract_page_profile(pages_by_id[pid], units_by_pid[pid]) for pid in pages_by_id}

    var_to_eco: dict[int, dict[str, Any]] = {}
    for info in ecos.values():
        for vpid in info["vars"]:
            var_to_eco[vpid] = info

    used_queries: set[str] = set()
    used_pid_counts: dict[str, Counter[int]] = {"dev": Counter(), "held_out_test": Counter()}
    items_by_split_cat: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    tmpl_counter_70: Counter[str] = Counter()
    tmpl_counter_full: Counter[str] = Counter()

    def _pid_order(pids: set[int] | list[int], split: str) -> list[int]:
        cnt = used_pid_counts[split]
        return sorted(set(pids), key=lambda p: (cnt[p], p))

    def _disp_title(pid: int, style: int = 0) -> str:
        pr = profiles[pid]
        if pr["page_type"] == "cultivation_guide":
            crop_n = re.sub(r"^kỹ thuật trồng và chăm sóc\s+", "", pr["title"], flags=re.IGNORECASE).strip()
            prefixes = (
                f"tài liệu hướng dẫn canh tác cây {crop_n}",
                f"quy trình trồng và chăm sóc cây {crop_n}",
                f"hướng dẫn kỹ thuật cây {crop_n}",
            )
            return prefixes[style % len(prefixes)]
        return _clean_disp(pr["title"])

    def _try_register(
        *,
        split: str,
        cat: str,
        hop: str,
        query: str,
        gt: str,
        req_units: list[str],
        quotes_spec: list[tuple[int, str, str]],
        source_tag: str,
        hidden_bridge: bool = False,
        max_tmpl: int = 12,
    ) -> bool:
        if len(items_by_split_cat[(split, cat)]) >= _SPLIT_CATEGORY_TARGETS[split][cat]:
            return False
        q_clean = re.sub(r"\s+", " ", query).strip()
        if "/" in q_clean or "(hồ sơ kỹ thuật)" in q_clean.lower() or "wikicrop" in q_clean.lower():
            return False
        qn = norm_vi_key(q_clean)
        if not qn or qn in used_queries or len(gt.strip()) < 25:
            return False

        tmpl_70 = re.sub(r'"[^"]+"', "X", q_clean)[:70]
        tmpl_full = re.sub(r'"[^"]+"', "X", q_clean)
        if tmpl_counter_70[tmpl_70] >= max_tmpl or tmpl_counter_full[tmpl_full] >= max_tmpl:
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

        if hidden_bridge:
            hidden_pids = [p for p in set(pids_list) if norm_vi_key(profiles[p]["title"]) not in qn]
            if not hidden_pids:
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
            "_hidden_bridge": hidden_bridge,
        })
        used_queries.add(qn)
        for qpid in set(pids_list):
            used_pid_counts[split][qpid] += 1
        tmpl_counter_70[tmpl_70] += 1
        tmpl_counter_full[tmpl_full] += 1
        return True

    for split, pool in (("held_out_test", test_pids), ("dev", dev_pids)):
        # ---------- 1-HOP ----------
        # 1a) 1-hop_xuat_xu_chon_tao (khớp ngữ nghĩa 100% theo subtype)
        tmpls_orig_by_sub: dict[str, list[str]] = {
            "breeding_inst": [
                'Cơ quan nào đã chọn tạo hoặc nghiên cứu giống "{t}", và dấu mốc thời gian hay tổ hợp vật liệu nào được ghi nhận?',
                'Theo hồ sơ lai tạo, "{t}" do đơn vị nào phát triển và gắn với năm công nhận hoặc vật liệu khởi đầu nào?',
                'Đơn vị chọn tạo của "{t}" là tổ chức nào, và tài liệu nêu thêm năm hay dòng lai gốc nào?',
            ],
            "breeding_year_geo": [
                'Giống "{t}" được nhập nội hoặc phát triển vào năm nào và có nguồn gốc từ quốc gia hay vùng nào?',
                'Theo tài liệu nguồn gốc, "{t}" xuất phát từ đâu và gắn với mốc năm nào?',
            ],
            "geo_origin": [
                'Theo hồ sơ nguồn gốc, "{t}" gắn với những quốc gia hoặc khu vực địa lý nào?',
                'Tài liệu mô tả xuất xứ của "{t}" nhắc đến những vùng hoặc địa danh nào?',
            ],
            "infobox_origin_group": [
                'Theo thông tin tóm tắt giống, "{t}" có xuất xứ từ đâu và thuộc phân nhóm cây trồng nào?',
                'Địa danh xuất xứ và loại hình nhóm giống của "{t}" được ghi nhận như thế nào?',
                'Hồ sơ tóm tắt của "{t}" nêu nơi xuất xứ và nhóm công dụng cây trồng nào?',
            ],
        }
        # Ưu tiên prose origin trước infobox fallback để đa dạng hóa câu hỏi
        orig_cands = [
            (0 if pr["origin_facts"][0]["subtype"] != "infobox_origin_group" else 1, pid)
            for pid in _pid_order(pool, split)
            if (pr := profiles[pid])["origin_facts"]
        ]
        orig_cands.sort(key=lambda x: (x[0], used_pid_counts[split][x[1]], x[1]))
        for idx_o, (_prio, pid) in enumerate(orig_cands):
            if len(items_by_split_cat[(split, "1-hop_xuat_xu_chon_tao")]) >= _SPLIT_CATEGORY_TARGETS[split]["1-hop_xuat_xu_chon_tao"]:
                break
            of = profiles[pid]["origin_facts"][0]
            sub_tmpls = tmpls_orig_by_sub[of["subtype"]]
            for shift in range(len(sub_tmpls)):
                q = sub_tmpls[(idx_o + shift) % len(sub_tmpls)].format(t=_disp_title(pid))
                qspecs = [(pid, of["uid"], of["quote"])]
                if of.get("extra_quote"):
                    qspecs.append((pid, of["uid"], of["extra_quote"]))
                gt = of["quote"] if not of.get("extra_quote") else f"{of['quote']}; {of['extra_quote']}"
                if _try_register(
                    split=split, cat="1-hop_xuat_xu_chon_tao", hop="1-hop",
                    query=q, gt=gt, req_units=of["units"][:3], quotes_spec=qspecs,
                    source_tag=f"raw_p{pid}_orig_{of['subtype']}",
                ):
                    break

        # 1b) 1-hop_phan_loai_nhom
        q_tmpl_tax = [
            'Về phân loại thực vật học, "{t}" thuộc họ thực vật nào và mang danh pháp loài khoa học nào?',
            'Tên khoa học đầy đủ của loài và họ thực vật chứa "{t}" được ghi nhận là gì?',
            'Trong hệ thống phân loại, "{t}" được xếp vào bộ và họ nào, cùng tên loài ra sao?',
        ]
        for idx_p, pid in enumerate(_pid_order(pool, split)):
            pr = profiles[pid]
            ti = pr["tax_info"]
            if not ti:
                continue
            units_t = [ti["ho"], ti["loai"]]
            if ti["bo"] and ti["bo"].lower() != ti["ho"].lower() and idx_p % 3 == 2:
                units_t.append(ti["bo"])
            gt = f"Bộ {ti['bo']}, Họ {ti['ho']}, danh pháp loài {ti['loai']}" if ti["bo"] else f"Họ {ti['ho']}, danh pháp loài {ti['loai']}"
            for shift in range(len(q_tmpl_tax)):
                q = q_tmpl_tax[(idx_p + shift) % len(q_tmpl_tax)].format(t=_disp_title(pid))
                if _try_register(
                    split=split, cat="1-hop_phan_loai_nhom", hop="1-hop",
                    query=q, gt=gt, req_units=units_t,
                    quotes_spec=[(pid, ti["uid"], qt) for qt in ti["quotes"]],
                    source_tag=f"raw_p{pid}_tax",
                ):
                    break

        # 1c) 1-hop_tinh_trang_dinh_luong (gộp đầy đủ số + đơn vị, cần >= 2 units phi rỗng không tách đơn vị)
        q_tmpl_quant_2 = [
            'Trong mô tả đặc tính của "{t}", các chỉ tiêu về {t1} và {t2} đạt mức số liệu cụ thể nào?',
            'Thông số đo được về {t1} cùng với {t2} đối với "{t}" là bao nhiêu?',
            'Tài liệu kỹ thuật ghi nhận giá trị định lượng cho {t1} và {t2} ở "{t}" như thế nào?',
        ]
        q_tmpl_quant_1_eco = [
            'Trong mô tả của "{t}", chỉ tiêu {t1} đạt mức nào và gắn với điều kiện sinh thái hay mùa vụ gì?',
            'Thông số định lượng về {t1} của "{t}" là bao nhiêu và phù hợp điều kiện nào kèm theo?',
            'Hồ sơ đặc tính của "{t}" nêu số liệu {t1} cùng yếu tố canh tác hoặc môi trường nào?',
        ]
        for idx_p, pid in enumerate(_pid_order(pool, split)):
            if len(items_by_split_cat[(split, "1-hop_tinh_trang_dinh_luong")]) >= _SPLIT_CATEGORY_TARGETS[split]["1-hop_tinh_trang_dinh_luong"]:
                break
            pr = profiles[pid]
            qfs = pr["quant_facts"]
            if not qfs:
                continue
            # Ưu tiên chọn 2 quant_facts khác đơn vị/số liệu trên cùng trang
            pair_found = False
            for q1, q2 in itertools.combinations(qfs, 2):
                u1_first = q1["unit_expr"].split("|")[0]
                u2_first = q2["unit_expr"].split("|")[0]
                if norm_vi_key(u1_first) == norm_vi_key(u2_first):
                    continue
                if norm_vi_key(u1_first) in norm_vi_key(q2["trait"]) or norm_vi_key(u2_first) in norm_vi_key(q1["trait"]):
                    continue
                t2_lbl = q2["trait"] if q2["trait"] != q1["trait"] else f"{q2['trait']} ở điều kiện khác"
                gt = f"{pr['title']} có {q1['trait']} đạt {q1['display']} và {t2_lbl} đạt {q2['display']}. Nguồn: {q1['quote']} | {q2['quote']}"
                for shift in range(len(q_tmpl_quant_2)):
                    q = q_tmpl_quant_2[(idx_p + shift) % len(q_tmpl_quant_2)].format(t=_disp_title(pid), t1=q1["trait"], t2=t2_lbl)
                    if _try_register(
                        split=split, cat="1-hop_tinh_trang_dinh_luong", hop="1-hop",
                        query=q, gt=gt, req_units=[q1["unit_expr"], q2["unit_expr"]],
                        quotes_spec=[(pid, q1["uid"], q1["quote"]), (pid, q2["uid"], q2["quote"])],
                        source_tag=f"raw_p{pid}_quant2",
                    ):
                        pair_found = True
                        break
                if pair_found:
                    break
            if not pair_found and pr["eco_facts"]:
                q1 = qfs[0]
                ef = pr["eco_facts"][0]
                u2 = next((ek for ek in ef["eco_tokens"] if norm_vi_key(ek) not in norm_vi_key(q1["trait"])), "")
                if u2:
                    gt = f"{pr['title']} có {q1['trait']} đạt {q1['display']} ({u2}). Nguồn: {q1['quote']} | {ef['quote']}"
                    for shift in range(len(q_tmpl_quant_1_eco)):
                        q = q_tmpl_quant_1_eco[(idx_p + shift) % len(q_tmpl_quant_1_eco)].format(t=_disp_title(pid), t1=q1["trait"])
                        if _try_register(
                            split=split, cat="1-hop_tinh_trang_dinh_luong", hop="1-hop",
                            query=q, gt=gt, req_units=[q1["unit_expr"], u2],
                            quotes_spec=[(pid, q1["uid"], q1["quote"]), (pid, ef["uid"], ef["quote"])],
                            source_tag=f"raw_p{pid}_quant_eco",
                        ):
                            break

        # 1d) 1-hop_canh_tac_thoi_vu_bon_phan
        q_tmpl_cult = [
            'Hướng dẫn thực hành khâu {phase} cho {t_disp} nêu định lượng hoặc mốc áp dụng nào?',
            'Quy trình canh tác phần {phase} đối với {t_disp} quy định loại vật tư hoặc thông số gì?',
            'Ở mục {phase} của {t_disp}, người trồng cần thực hiện định mức hay thời điểm nào?',
        ]
        for idx_p, pid in enumerate(_pid_order(pool, split)):
            pr = profiles[pid]
            if not pr["cult_facts"]:
                continue
            cf = pr["cult_facts"][0]
            t_disp = f'"{_disp_title(pid)}"' if pr["page_type"] != "cultivation_guide" else _disp_title(pid, idx_p)
            for shift in range(len(q_tmpl_cult)):
                q = q_tmpl_cult[(idx_p + shift) % len(q_tmpl_cult)].format(t_disp=t_disp, phase=cf["phase"])
                if _try_register(
                    split=split, cat="1-hop_canh_tac_thoi_vu_bon_phan", hop="1-hop",
                    query=q, gt=cf["quote"], req_units=cf["units"],
                    quotes_spec=[(pid, cf["uid"], cf["quote"])],
                    source_tag=f"raw_p{pid}_cult",
                ):
                    break

        # ---------- 2-HOP (2 trang phân biệt, 0 dấu '/') ----------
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
        eco_2_tmpls = [
            ('Đối với "{v}", vùng sinh thái hoặc đặc điểm canh tác riêng trên trang giống là gì, và cây trồng gốc của giống này mang danh pháp loài khoa học nào?'),
            ('Kết hợp thông tin từ hồ sơ giống "{v}" về {p1_aspect} với trang hướng dẫn canh tác của loài cây này về chuẩn bị đất hoặc mật độ, cần lưu ý những thông số nào?'),
            ('So sánh yêu cầu sinh thái và canh tác giữa "{a}" và "{b}" (hai đối tượng cùng một họ thực vật) cho thấy điểm đặc trưng gì ở mỗi loài?'),
        ]
        for pid1 in _pid_order([p for p in pool if p in var_to_eco], split):
            if len(items_by_split_cat[(split, "2-hop_phan_loai_canh_tac_sinh_thai")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_phan_loai_canh_tac_sinh_thai"]:
                break
            pr1 = profiles[pid1]
            info = var_to_eco[pid1]
            pid_guide = info.get("guide")
            pid_crop = info.get("crop")
            u1_cands = pr1["cult_facts"] or pr1["quant_facts"]
            if u1_cands and pid_guide and pid_guide in pool and profiles[pid_guide]["cult_facts"]:
                f1 = u1_cands[0]
                u1 = f1.get("unit_expr") or f1["units"][0]
                for cf2 in profiles[pid_guide]["cult_facts"]:
                    u2 = next((x for x in cf2["units"] if norm_vi_key(x.split("|")[0]) not in norm_vi_key(f1["quote"])), "")
                    if not u2 or norm_vi_key(u1.split("|")[0]) in norm_vi_key(cf2["quote"]):
                        continue
                    q = eco_2_tmpls[1].format(v=_disp_title(pid1), p1_aspect=f1.get("phase") or f1.get("trait") or "đặc tính")
                    gt = f"{pr1['title']}: {f1['quote']} | Quy trình chung ({cf2['phase']}): {cf2['quote']}"
                    if _try_register(
                        split=split, cat="2-hop_phan_loai_canh_tac_sinh_thai", hop="2-hop",
                        query=q, gt=gt, req_units=[u1, u2],
                        quotes_spec=[(pid1, f1["uid"], f1["quote"]), (pid_guide, cf2["uid"], cf2["quote"])],
                        source_tag=f"raw_2hop_eco_{pid1}_{pid_guide}",
                    ):
                        break
            elif (pr1["eco_facts"] or pr1["quant_facts"]) and pid_crop and pid_crop in pool and profiles[pid_crop]["tax_info"]:
                f1 = pr1["eco_facts"][0] if pr1["eco_facts"] else pr1["quant_facts"][0]
                u1 = f1["eco_tokens"][0] if pr1["eco_facts"] else f1["unit_expr"]
                ti2 = profiles[pid_crop]["tax_info"]
                u2 = ti2["loai"]
                if norm_vi_key(u1.split("|")[0]) not in norm_vi_key(ti2["quotes"][-1]) and norm_vi_key(u2) not in norm_vi_key(f1["quote"]):
                    q = eco_2_tmpls[0].format(v=_disp_title(pid1))
                    gt = f"{pr1['title']}: {f1['quote']} | Danh pháp loài cây gốc: {u2}"
                    _try_register(
                        split=split, cat="2-hop_phan_loai_canh_tac_sinh_thai", hop="2-hop",
                        query=q, gt=gt, req_units=[u1, u2],
                        quotes_spec=[(pid1, f1["uid"], f1["quote"]), (pid_crop, ti2["uid"], ti2["quotes"][-1])],
                        source_tag=f"raw_2hop_taxeco_{pid1}_{pid_crop}",
                    )

        for _ho, hpids in sorted(by_ho_pool.items()):
            cand_hp = _pid_order([p for p in hpids if profiles[p]["cult_facts"] or profiles[p]["eco_facts"]], split)
            for p1, p2 in itertools.combinations(cand_hp, 2):
                if len(items_by_split_cat[(split, "2-hop_phan_loai_canh_tac_sinh_thai")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_phan_loai_canh_tac_sinh_thai"]:
                    break
                f1 = (profiles[p1]["eco_facts"][0] if profiles[p1]["eco_facts"] else profiles[p1]["cult_facts"][0])
                f2 = (profiles[p2]["eco_facts"][0] if profiles[p2]["eco_facts"] else profiles[p2]["cult_facts"][0])
                toks1 = f1.get("eco_tokens") or f1.get("units") or []
                toks2 = f2.get("eco_tokens") or f2.get("units") or []
                u1 = next((x for x in toks1 if norm_vi_key(x.split("|")[0]) not in norm_vi_key(f2["quote"])), "")
                u2 = next((x for x in toks2 if norm_vi_key(x.split("|")[0]) not in norm_vi_key(f1["quote"])), "")
                if u1 and u2 and norm_vi_key(u1.split("|")[0]) != norm_vi_key(u2.split("|")[0]):
                    q = eco_2_tmpls[2].format(a=_disp_title(p1), b=_disp_title(p2))
                    gt = f"{profiles[p1]['title']}: {f1['quote']} | {profiles[p2]['title']}: {f2['quote']}"
                    _try_register(
                        split=split, cat="2-hop_phan_loai_canh_tac_sinh_thai", hop="2-hop",
                        query=q, gt=gt, req_units=[u1, u2],
                        quotes_spec=[(p1, f1["uid"], f1["quote"]), (p2, f2["uid"], f2["quote"])],
                        source_tag=f"raw_2hop_hofam_{p1}_{p2}",
                    )

        # 2b) 2-hop_sau_benh_trieu_chung_thuoc
        pest_2_tmpls = [
            'Giống "{v}" được ghi nhận có vấn đề hay khả năng liên quan đến sâu bệnh nào, và hướng dẫn kỹ thuật của cây trồng gốc khuyến cáo thuốc hoặc biện pháp gì?',
            'Khi canh tác giống "{v}", hồ sơ giống nêu sâu bệnh nào đáng lưu ý, và quy trình bảo vệ thực vật của loài cây tương ứng dùng thuốc hay hoạt chất gì?',
            'Thuốc bảo vệ thực vật "{chem}" được sử dụng để trừ sâu bệnh gì trên {a_disp}, và trên {b_disp} thuốc này dùng cho đối tượng nào?',
            'So sánh định hướng phòng trừ sâu bệnh giữa "{a}" và {b_disp} về loại bệnh chính cùng biện pháp xử lý?',
        ]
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
                    a_d = f'"{_disp_title(p1)}"' if profiles[p1]["page_type"] != "cultivation_guide" else _disp_title(p1, 0)
                    b_d = f'"{_disp_title(p2)}"' if profiles[p2]["page_type"] != "cultivation_guide" else _disp_title(p2, 1)
                    q = pest_2_tmpls[2].format(chem=cname, a_disp=a_d, b_disp=b_d)
                    gt = f"Trên {profiles[p1]['title']}: trừ {pest1}. Trên {profiles[p2]['title']}: trừ {pest2}."
                    _try_register(
                        split=split, cat="2-hop_sau_benh_trieu_chung_thuoc", hop="2-hop",
                        query=q, gt=gt, req_units=[pest1, pest2],
                        quotes_spec=[(p1, f1["uid"], f1["quote"]), (p2, f2["uid"], f2["quote"])],
                        source_tag=f"raw_2hop_chem_{p1}_{p2}",
                    )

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
                tok2 = (f2.get("chem_exprs") or f2.get("pests") or [""])[0]
                if tok2 and norm_vi_key(p1_tok) not in norm_vi_key(f2["quote"]) and norm_vi_key(tok2.split("|")[0]) not in norm_vi_key(f1["quote"]):
                    q = (pest_2_tmpls[0] if idx_vp % 2 == 0 else pest_2_tmpls[1]).format(v=_disp_title(pid1))
                    gt = f"{profiles[pid1]['title']}: {f1['quote']} | Khuyến cáo chung của loài cây: {f2['quote']}"
                    if _try_register(
                        split=split, cat="2-hop_sau_benh_trieu_chung_thuoc", hop="2-hop",
                        query=q, gt=gt, req_units=[p1_tok, tok2],
                        quotes_spec=[(pid1, f1["uid"], f1["quote"]), (pid_guide, f2["uid"], f2["quote"])],
                        source_tag=f"raw_2hop_vp_{pid1}_{pid_guide}",
                    ):
                        break

        for _m, info in ecos.items():
            ec_pids = [p for p in [info.get("guide"), info.get("crop"), *info["vars"]] if p and p in pool and (profiles[p]["pest_facts"] or profiles[p]["pesticide_facts"])]
            for p1, p2 in itertools.combinations(_pid_order(ec_pids, split), 2):
                if len(items_by_split_cat[(split, "2-hop_sau_benh_trieu_chung_thuoc")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_sau_benh_trieu_chung_thuoc"]:
                    break
                f1 = (profiles[p1]["pesticide_facts"] or profiles[p1]["pest_facts"])[0]
                f2 = (profiles[p2]["pesticide_facts"] or profiles[p2]["pest_facts"])[0]
                t1 = (f1.get("pests") or [""])[0]
                t2 = (f2.get("chem_exprs") or f2.get("pests") or [""])[0]
                if t1 and t2 and norm_vi_key(t1) not in norm_vi_key(f2["quote"]) and norm_vi_key(t2.split("|")[0]) not in norm_vi_key(f1["quote"]):
                    b_d = f'"{_disp_title(p2)}"' if profiles[p2]["page_type"] != "cultivation_guide" else _disp_title(p2, 2)
                    q = pest_2_tmpls[3].format(a=_disp_title(p1), b_disp=b_d)
                    gt = f"{profiles[p1]['title']}: {f1['quote']} | {profiles[p2]['title']}: {f2['quote']}"
                    _try_register(
                        split=split, cat="2-hop_sau_benh_trieu_chung_thuoc", hop="2-hop",
                        query=q, gt=gt, req_units=[t1, t2],
                        quotes_spec=[(p1, f1["uid"], f1["quote"]), (p2, f2["uid"], f2["quote"])],
                        source_tag=f"raw_2hop_ecp_{p1}_{p2}",
                    )

        # 2c) 2-hop_pha_he_luan_canh_khang_benh
        lin_2_tmpls = [
            'Hai giống "{a}" và "{b}" (cùng gắn với một cơ quan chọn tạo) lần lượt có khả năng chống chịu sâu bệnh hay chỉ tiêu sinh trưởng nổi bật nào?',
            'Đối chiếu nguồn gốc chọn tạo của "{a}" với đặc tính của "{b}" trong cùng nhóm cây trồng, mỗi giống ghi nhận đặc điểm riêng nào?',
            'So sánh đặc tính chống chịu sâu bệnh cùng vật liệu nguồn gốc hay năng suất giữa "{a}" và "{b}"?',
        ]
        for _inst, ipids in sorted(by_inst_pool.items()):
            cand_ip = _pid_order(ipids, split)
            for p1, p2 in itertools.combinations(cand_ip, 2):
                if len(items_by_split_cat[(split, "2-hop_pha_he_luan_canh_khang_benh")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_pha_he_luan_canh_khang_benh"]:
                    break
                cands1 = [(pf["uid"], pf["quote"], pf["pests"][0]) for pf in profiles[p1]["pest_facts"]] + [(qf["uid"], qf["quote"], qf["unit_expr"]) for qf in profiles[p1]["quant_facts"]]
                cands2 = [(pf["uid"], pf["quote"], pf["pests"][0]) for pf in profiles[p2]["pest_facts"]] + [(qf["uid"], qf["quote"], qf["unit_expr"]) for qf in profiles[p2]["quant_facts"]]
                if not cands1 or not cands2:
                    continue
                for uid1, qt1, u1 in cands1[:2]:
                    done = False
                    for uid2, qt2, u2 in cands2[:2]:
                        if norm_vi_key(u1.split("|")[0]) != norm_vi_key(u2.split("|")[0]) and norm_vi_key(u1.split("|")[0]) not in norm_vi_key(qt2) and norm_vi_key(u2.split("|")[0]) not in norm_vi_key(qt1):
                            q = lin_2_tmpls[0].format(a=_disp_title(p1), b=_disp_title(p2))
                            gt = f"{profiles[p1]['title']}: {qt1} | {profiles[p2]['title']}: {qt2}"
                            if _try_register(
                                split=split, cat="2-hop_pha_he_luan_canh_khang_benh", hop="2-hop",
                                query=q, gt=gt, req_units=[u1, u2],
                                quotes_spec=[(p1, uid1, qt1), (p2, uid2, qt2)],
                                source_tag=f"raw_2hop_inst_{p1}_{p2}",
                            ):
                                done = True
                                break
                    if done:
                        break

        for _m, info in ecos.items():
            epids = [p for p in [info.get("crop"), *info["vars"]] if p and p in pool]
            for p1, p2 in itertools.combinations(_pid_order(epids, split), 2):
                if len(items_by_split_cat[(split, "2-hop_pha_he_luan_canh_khang_benh")]) >= _SPLIT_CATEGORY_TARGETS[split]["2-hop_pha_he_luan_canh_khang_benh"]:
                    break
                c1 = [(of["uid"], of["quote"], u) for of in profiles[p1]["origin_facts"] for u in of["units"]] + [(rm["uid"], rm["quote"], "luân canh") for rm in profiles[p1]["rot_mentions"]]
                c2 = [(pf["uid"], pf["quote"], pf["pests"][0]) for pf in profiles[p2]["pest_facts"]] + [(qf["uid"], qf["quote"], qf["unit_expr"]) for qf in profiles[p2]["quant_facts"]]
                if not c1 or not c2:
                    continue
                for uid1, qt1, u1 in c1[:2]:
                    done = False
                    for uid2, qt2, u2 in c2[:2]:
                        if norm_vi_key(u1.split("|")[0]) != norm_vi_key(u2.split("|")[0]) and norm_vi_key(u1.split("|")[0]) not in norm_vi_key(qt2) and norm_vi_key(u2.split("|")[0]) not in norm_vi_key(qt1):
                            tmpl_idx = 1 if (p1 + p2) % 2 == 0 else 2
                            q = lin_2_tmpls[tmpl_idx].format(a=_disp_title(p1), b=_disp_title(p2))
                            gt = f"{profiles[p1]['title']}: {qt1} | {profiles[p2]['title']}: {qt2}"
                            if _try_register(
                                split=split, cat="2-hop_pha_he_luan_canh_khang_benh", hop="2-hop",
                                query=q, gt=gt, req_units=[u1, u2],
                                quotes_spec=[(p1, uid1, qt1), (p2, uid2, qt2)],
                                source_tag=f"raw_2hop_lin_{p1}_{p2}",
                            ):
                                done = True
                                break
                    if done:
                        break

        # ---------- 3-HOP (HIDDEN-BRIDGE MULTI-HOP >= 60% + ZERO SLOT MISMATCH) ----------
        def _best_role_item(pid: int, kinds: tuple[str, ...]) -> tuple[str, str, str, str] | None:
            pr = profiles[pid]
            for kd in kinds:
                if kd == "chem" and pr["pesticide_facts"]:
                    f = pr["pesticide_facts"][0]
                    return f["uid"], f["quote"], f["chem_exprs"][0], "thuốc bảo vệ thực vật khuyến cáo"
                if kd == "pest" and pr["pest_facts"]:
                    f = pr["pest_facts"][0]
                    return f["uid"], f["quote"], f["pests"][0], "sâu bệnh hại hoặc khả năng chống chịu"
                if kd == "cult" and pr["cult_facts"]:
                    f = pr["cult_facts"][0]
                    return f["uid"], f["quote"], f["units"][0], f"quy trình {f['phase']}"
                if kd == "quant" and pr["quant_facts"]:
                    f = pr["quant_facts"][0]
                    return f["uid"], f["quote"], f["unit_expr"], f"chỉ tiêu {f['trait']}"
                if kd == "orig" and pr["origin_facts"]:
                    f = pr["origin_facts"][0]
                    lbl_map = {
                        "breeding_inst": "cơ quan chọn tạo hoặc mốc lai tạo",
                        "breeding_year_geo": "nguồn gốc và năm nhập nội",
                        "geo_origin": "nguồn gốc địa lý",
                        "infobox_origin_group": "xuất xứ và phân nhóm giống",
                    }
                    lbl = lbl_map.get(f["subtype"], "nguồn gốc xuất xứ")
                    return f["uid"], f["quote"], f["units"][0], lbl
                if kd == "tax" and pr["tax_info"]:
                    ti = pr["tax_info"]
                    return ti["uid"], ti["quotes"][-1], ti["loai"], "danh pháp loài khoa học"
            return None

        def _non_redundant_triple(items3: list[tuple[int, str, str, str]]) -> bool:
            for i in range(3):
                u_i = items3[i][3]
                other_txt = norm_vi_key(" ".join(items3[j][2] for j in range(3) if j != i))
                if _unit_matches_text(u_i, other_txt, text_compact=_compact_match_key(other_txt)):
                    return False
            return True

        # Helper: build Hidden-Bridge 3-hop (ưu tiên HB-Inst, sau đó HB-Eco: chỉ nêu 1 giống V1, ẩn Crop P2 + Guide P3!)
        hb_candidates_3a: list[tuple[int, int, int, tuple[str, str, str, str], tuple[str, str, str, str], tuple[str, str, str, str], str]] = []
        hb_candidates_3b: list[tuple[int, int, int, tuple[str, str, str, str], tuple[str, str, str, str], tuple[str, str, str, str], str]] = []

        # 1) HB-Inst: Institute has exact 2 pages in pool (V1 -> hidden Inst -> hidden V2 -> hidden Crop/Guide of V2)
        for inst, ipids in sorted(by_inst_pool.items()):
            uniq_ip = sorted(set(ipids) & pool)
            if len(uniq_ip) != 2:
                continue
            for v1, v2 in ((uniq_ip[0], uniq_ip[1]), (uniq_ip[1], uniq_ip[0])):
                eco2 = var_to_eco.get(v2)
                if not eco2:
                    continue
                p3_cands = [p for p in (eco2.get("guide"), eco2.get("crop")) if p and p in pool and p not in (v1, v2)]
                for p3 in p3_cands:
                    of1 = next((o for o in profiles[v1]["origin_facts"] if o.get("inst") == inst), None)
                    if not of1:
                        continue
                    r1 = (of1["uid"], of1["quote"], inst, "cơ quan chọn tạo")
                    r2_a = _best_role_item(v2, ("quant", "cult", "pest"))
                    r3_a = _best_role_item(p3, ("chem", "cult", "pest"))
                    if r2_a and r3_a and _non_redundant_triple([(v1, r1[0], r1[1], r1[2]), (v2, r2_a[0], r2_a[1], r2_a[2]), (p3, r3_a[0], r3_a[1], r3_a[2])]):
                        hb_candidates_3a.append((v1, v2, p3, r1, r2_a, r3_a, "inst"))
                    r2_b = _best_role_item(v2, ("pest", "quant", "orig"))
                    r3_b = _best_role_item(p3, ("tax", "pest", "chem"))
                    if r2_b and r3_b and _non_redundant_triple([(v1, r1[0], r1[1], r1[2]), (v2, r2_b[0], r2_b[1], r2_b[2]), (p3, r3_b[0], r3_b[1], r3_b[2])]):
                        hb_candidates_3b.append((v1, v2, p3, r1, r2_b, r3_b, "inst"))

        # 2) HB-Eco: Variety V1 (named) -> hidden Crop Species P2 -> hidden Cultivation Guide P3
        for _m, info in sorted(ecos.items()):
            p_crop = info.get("crop")
            p_guide = info.get("guide")
            if not p_crop or not p_guide or p_crop not in pool or p_guide not in pool:
                continue
            for v1 in _pid_order(info["vars"], split):
                if v1 not in pool:
                    continue
                # 3a: V1 (quant/cult/pest prose) -> Crop (quant/eco/orig/tax) -> Guide (chem/cult)
                r1_a = _best_role_item(v1, ("cult", "quant", "pest"))
                r2_a = _best_role_item(p_crop, ("quant", "tax", "orig"))
                r3_a = _best_role_item(p_guide, ("chem", "cult", "pest"))
                if r1_a and r2_a and r3_a and _non_redundant_triple([(v1, r1_a[0], r1_a[1], r1_a[2]), (p_crop, r2_a[0], r2_a[1], r2_a[2]), (p_guide, r3_a[0], r3_a[1], r3_a[2])]):
                    hb_candidates_3a.append((v1, p_crop, p_guide, r1_a, r2_a, r3_a, "eco"))
                # 3b: V1 (orig/pest/quant) -> Crop (tax/orig) -> Guide (pest/chem)
                r1_b = _best_role_item(v1, ("orig", "pest", "quant"))
                r2_b = _best_role_item(p_crop, ("tax", "orig"))
                r3_b = _best_role_item(p_guide, ("pest", "chem"))
                if r1_b and r2_b and r3_b and _non_redundant_triple([(v1, r1_b[0], r1_b[1], r1_b[2]), (p_crop, r2_b[0], r2_b[1], r2_b[2]), (p_guide, r3_b[0], r3_b[1], r3_b[2])]):
                    hb_candidates_3b.append((v1, p_crop, p_guide, r1_b, r2_b, r3_b, "eco"))

        # 3) HB-FamilySibling: Variety V1 (named) -> hidden Crop P2 -> hidden Guide/Crop P3 in same eco or Ho
        # (Also generate 2-named + 1-hidden-bridge: V1 + V2 named, hidden Guide P3!)
        hb_tmpls_inst = [
            'Giống "{v}" do cơ quan nào chọn tạo, giống cây trồng còn lại cũng do cơ quan này phát triển có {d2} là gì, và {d3} trong hồ sơ loài cây của giống thứ hai ra sao?',
            'Từ tên cơ quan chọn tạo của "{v}", hãy truy xuất giống khác cùng đơn vị này để nêu {d2} của giống đó cùng {d3} trên trang loài cây tương ứng?',
        ]
        hb_tmpls_eco_3a = [
            'Từ hồ sơ giống "{v}", hãy cho biết {d1} của giống này, {d2} của loài cây trồng gốc, và {d3} trong tài liệu hướng dẫn kỹ thuật canh tác loài cây đó?',
            'Khi tìm hiểu "{v}", thông số về {d1} trên trang giống, {d2} trên trang mô tả loài cây gốc, và {d3} ở hướng dẫn canh tác chuẩn gồm những gì?',
            'Đối với "{v}", cần ghi nhận {d1} riêng của giống, kết hợp với {d2} của cây trồng gốc và {d3} trong quy trình chăm sóc loài cây này là gì?',
        ]
        hb_tmpls_eco_3b = [
            'Xuất phát từ giống "{v}", tài liệu ghi nhận {d1} của giống này ra sao, {d2} của loài cây trồng gốc là gì, và hướng dẫn kỹ thuật loài cây đó nêu {d3} nào?',
            'Truy vấn bắc cầu từ "{v}": cho biết {d1} của giống, {d2} trên trang loài cây gốc, cùng {d3} được khuyến cáo trong tài liệu trồng trọt loài cây tương ứng?',
            'Hồ sơ giống "{v}" cho biết {d1} nào, loài cây gốc mang {d2} gì, và tài liệu kỹ thuật canh tác loài cây đó lưu ý {d3} nào?',
        ]

        def _fill_3hop_hb(
            cat_name: str,
            cands: list[tuple[int, int, int, tuple[str, str, str, str], tuple[str, str, str, str], tuple[str, str, str, str], str]],
            eco_tmpls: list[str],
            target_hb: int,
            *,
            _split: str = split,
            _inst_tmpls: list[str] = hb_tmpls_inst,
        ) -> None:
            for idx_c, (p1, p2, p3, r1, r2, r3, kind) in enumerate(cands):
                if len(items_by_split_cat[(_split, cat_name)]) >= target_hb:
                    break
                tmpls = _inst_tmpls if kind == "inst" else eco_tmpls
                for shift in range(len(tmpls)):
                    q = tmpls[(idx_c + shift) % len(tmpls)].format(v=_disp_title(p1), d1=r1[3], d2=r2[3], d3=r3[3])
                    gt = f"{profiles[p1]['title']}: {r1[1]} | {profiles[p2]['title']}: {r2[1]} | {profiles[p3]['title']}: {r3[1]}"
                    if _try_register(
                        split=_split, cat=cat_name, hop="3-hop",
                        query=q, gt=gt,
                        req_units=[r1[2], r2[2], r3[2]],
                        quotes_spec=[(p1, r1[0], r1[1]), (p2, r2[0], r2[1]), (p3, r3[0], r3[1])],
                        source_tag=f"raw_3hop_hb_{kind}_{p1}_{p2}_{p3}",
                        hidden_bridge=True,
                    ):
                        break

        target_3a = _SPLIT_CATEGORY_TARGETS[split]["3-hop_vat_tu_hoat_chat_cay_canh_tac"]
        target_3b = _SPLIT_CATEGORY_TARGETS[split]["3-hop_xuat_xu_loai_sau_benh_khang"]
        # Mục tiêu ~75-80% hidden-bridge trên mỗi nhánh 3-hop (tối thiểu >= 60%)
        _fill_3hop_hb("3-hop_vat_tu_hoat_chat_cay_canh_tac", hb_candidates_3a, hb_tmpls_eco_3a, round(target_3a * 0.80))
        _fill_3hop_hb("3-hop_xuat_xu_loai_sau_benh_khang", hb_candidates_3b, hb_tmpls_eco_3b, round(target_3b * 0.80))

        # Bổ sung phần còn lại của 3-hop bằng câu tổng hợp đa hồ sơ với nhãn vai trò khớp 100% (0 lệch slot!)
        clusters_3hop: list[tuple[str, list[int]]] = []
        for _m, info in sorted(ecos.items()):
            epids = [p for p in [info.get("guide"), info.get("crop"), *info["vars"]] if p and p in pool]
            if len(epids) >= 3:
                clusters_3hop.append((f"eco:{_m}", epids))
        for _ho, hpids in sorted(by_ho_pool.items()):
            uniq = [p for p in hpids if p in pool]
            if len(uniq) >= 3:
                clusters_3hop.append((f"ho:{_ho}", uniq))

        synth_tmpls_3a = [
            'Tổng hợp thông tin trên 3 hồ sơ về {d1} của {a_d}, {d2} của {b_d}, và {d3} của {c_d} gồm những điểm nào?',
            'Kết nối quy trình kỹ thuật từ {d1} ở {a_d} sang {d2} ở {b_d} và {d3} ở {c_d}, các chỉ dẫn cụ thể là gì?',
            'Đối chiếu 3 tài liệu gồm {a_d} ({d1}), {b_d} ({d2}) và {c_d} ({d3}) cho thấy những thông số nào?',
        ]
        synth_tmpls_3b = [
            'Liên kết dữ kiện về {d1} của {a_d}, {d2} của {b_d}, và {d3} của {c_d} cho biết những nội dung nào?',
            'Đối chiếu chéo 3 đối tượng {a_d}, {b_d} và {c_d} lần lượt về {d1}, {d2} và {d3} thu được kết quả gì?',
            'Tổng hợp đặc điểm liên quan đến {d1} ở {a_d}, kết hợp {d2} ở {b_d} và {d3} ở {c_d} như thế nào?',
        ]

        def _fmt_entity(pid: int, style: int) -> str:
            return f'"{_disp_title(pid)}"' if profiles[pid]["page_type"] != "cultivation_guide" else _disp_title(pid, style)

        for cat_name, role_spec, tmpls_s in (
            ("3-hop_vat_tu_hoat_chat_cay_canh_tac", (("chem", "pest", "cult"), ("cult", "quant"), ("chem", "cult", "pest", "quant")), synth_tmpls_3a),
            ("3-hop_xuat_xu_loai_sau_benh_khang", (("orig", "quant"), ("pest", "chem", "orig"), ("tax", "pest", "orig")), synth_tmpls_3b),
        ):
            seen_tri: set[tuple[int, int, int]] = set()
            for _round in range(15):
                if len(items_by_split_cat[(split, cat_name)]) >= _SPLIT_CATEGORY_TARGETS[split][cat_name]:
                    break
                progressed = False
                for _cname, cpids in clusters_3hop:
                    if len(items_by_split_cat[(split, cat_name)]) >= _SPLIT_CATEGORY_TARGETS[split][cat_name]:
                        break
                    ordered = _pid_order(cpids, split)
                    for p1, p2, p3 in itertools.combinations(ordered[:35], 3):
                        key3 = (p1, p2, p3)
                        if key3 in seen_tri:
                            continue
                        seen_tri.add(key3)
                        r1 = _best_role_item(p1, role_spec[0])
                        r2 = _best_role_item(p2, role_spec[1])
                        r3 = _best_role_item(p3, role_spec[2])
                        if not r1 or not r2 or not r3:
                            continue
                        tri = [(p1, r1[0], r1[1], r1[2]), (p2, r2[0], r2[1], r2[2]), (p3, r3[0], r3[1], r3[2])]
                        if not _non_redundant_triple(tri):
                            continue
                        cur_n = len(items_by_split_cat[(split, cat_name)])
                        for shift in range(len(tmpls_s)):
                            q = tmpls_s[(cur_n + shift) % len(tmpls_s)].format(
                                a_d=_fmt_entity(p1, cur_n), b_d=_fmt_entity(p2, cur_n + 1), c_d=_fmt_entity(p3, cur_n + 2),
                                d1=r1[3], d2=r2[3], d3=r3[3],
                            )
                            gt = f"{profiles[p1]['title']}: {r1[1]} | {profiles[p2]['title']}: {r2[1]} | {profiles[p3]['title']}: {r3[1]}"
                            if _try_register(
                                split=split, cat=cat_name, hop="3-hop",
                                query=q, gt=gt, req_units=[r1[2], r2[2], r3[2]],
                                quotes_spec=[(p1, r1[0], r1[1]), (p2, r2[0], r2[1]), (p3, r3[0], r3[1])],
                                source_tag=f"raw_3hop_synth_{p1}_{p2}_{p3}",
                                hidden_bridge=False,
                            ):
                                progressed = True
                                break
                        if progressed:
                            break
                if not progressed:
                    break

        # ---------- GLOBAL (10 dev + 10 held_out_test, >=4 trang, >=6 units sạch 100%) ----------
        def _all_page_picks(pid: int, offset: int) -> list[tuple[str, str, str]]:
            pr = profiles[pid]
            buckets: list[list[tuple[str, str, str]]] = [
                [(f["uid"], f["quote"], f["chem_exprs"][0]) for f in pr["pesticide_facts"]],
                [(f["uid"], f["quote"], p) for f in pr["pest_facts"] for p in f["pests"]],
                [(f["uid"], f["quote"], u) for f in pr["cult_facts"] for u in f["units"]],
                [(f["uid"], f["quote"], f["unit_expr"]) for f in pr["quant_facts"]],
                [(f["uid"], f["quote"], u) for f in pr["origin_facts"] for u in f["units"]],
            ]
            if pr["tax_info"]:
                ti = pr["tax_info"]
                buckets.append([(ti["uid"], ti["quotes"][-1], ti["loai"])])
            out_picks: list[tuple[str, str, str]] = []
            for k in range(len(buckets)):
                out_picks.extend(buckets[(offset + k) % len(buckets)])
            return out_picks

        g_eco_tmpls = [
            'Tổng hợp bức tranh đa trang về cây "{label}": các giống tiêu biểu, chỉ tiêu sinh trưởng và năng suất, sâu bệnh chính và khuyến cáo canh tác nổi bật là gì?',
            'Khái quát toàn diện hệ thống giống và kỹ thuật trồng cây "{label}" qua nhiều tài liệu về xuất xứ, định mức canh tác và phòng trừ dịch hại?',
        ]
        g_ho_tmpls = [
            'Tổng hợp các loài và giống thuộc họ thực vật "{label}": tên loài, nguồn gốc chọn tạo, chỉ tiêu định lượng và sâu bệnh hoặc canh tác đặc trưng gồm những gì?',
            'Điểm lại thông tin đa hồ sơ về nhóm cây họ "{label}" gồm danh pháp loài, chỉ tiêu sinh trưởng năng suất, sâu bệnh và kỹ thuật chăm sóc?',
        ]

        global_clusters: list[tuple[str, str, list[int]]] = []
        for idx_e, (_m, info) in enumerate(sorted(ecos.items(), key=lambda kv: (-len(kv[1]["vars"]), kv[0]))):
            epids = [p for p in [info.get("crop"), info.get("guide"), *info["vars"]] if p and p in pool]
            if len(epids) >= 5:
                global_clusters.append((
                    _m,
                    g_eco_tmpls[idx_e % len(g_eco_tmpls)].format(label=_m),
                    epids,
                ))
        for idx_h, (_ho, hpids) in enumerate(sorted(by_ho_pool.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
            uniq = [p for p in hpids if p in pool]
            if len(uniq) >= 4:
                global_clusters.append((
                    _ho,
                    g_ho_tmpls[idx_h % len(g_ho_tmpls)].format(label=_ho),
                    uniq,
                ))

        for idx_g, (glabel, gquery, gpids) in enumerate(global_clusters):
            if len(items_by_split_cat[(split, "global_community_synthesis")]) >= _SPLIT_CATEGORY_TARGETS[split]["global_community_synthesis"]:
                break
            chosen_specs: list[tuple[int, str, str]] = []
            req_g: list[str] = []
            gt_g: list[str] = []
            seen_comp: set[str] = set()
            per_page_picks: list[tuple[int, str, str, str]] = []
            for p_idx, pid in enumerate(_pid_order(gpids, split)):
                if len({x[0] for x in chosen_specs}) >= 6:
                    break
                pr = profiles[pid]
                for uid, qt, tok in _all_page_picks(pid, p_idx + idx_g):
                    alts_ck = [_compact_match_key(a) for a in tok.split("|") if a.strip()]
                    if not _not_echo(tok, gquery) or any(ck in seen_comp for ck in alts_ck):
                        continue
                    if not _unit_matches_text(tok, norm_vi_key(qt)):
                        continue
                    seen_comp.update(alts_ck)
                    chosen_specs.append((pid, uid, qt))
                    req_g.append(tok)
                    gt_g.append(f"{pr['title']} ({tok.split('|')[0]})")
                    per_page_picks.append((pid, uid, qt, tok))
                    break
            if len({x[0] for x in chosen_specs}) >= 4 and len(req_g) < 6:
                for p_idx, pid in enumerate([x[0] for x in per_page_picks]):
                    for uid, qt, tok in _all_page_picks(pid, p_idx + 2):
                        alts_ck = [_compact_match_key(a) for a in tok.split("|") if a.strip()]
                        if not _not_echo(tok, gquery) or any(ck in seen_comp for ck in alts_ck):
                            continue
                        if not _unit_matches_text(tok, norm_vi_key(qt)):
                            continue
                        seen_comp.update(alts_ck)
                        chosen_specs.append((pid, uid, qt))
                        req_g.append(tok)
                        break
                    if len(req_g) >= 6:
                        break
            if len({x[0] for x in chosen_specs}) >= 4 and len(req_g) >= 6:
                _try_register(
                    split=split,
                    cat="global_community_synthesis",
                    hop="global",
                    query=gquery,
                    gt=f"Tổng hợp {glabel}: " + "; ".join(gt_g),
                    req_units=req_g[:8],
                    quotes_spec=chosen_specs,
                    source_tag=f"raw_global_{split}_{idx_g}",
                )

    # ---------- ADVERSARIAL (30 total: 15 true_ood + 15 false_premise; 15 dev + 15 held_out_test) ----------
    for i_ood, (sp, cue, disp, q) in enumerate(_TRUE_OOD_SPECS, start=1):
        assert norm_vi_key(cue) not in corpus_all_norm, f"True-OOD cue unexpectedly found in corpus: {cue}"
        items_by_split_cat[(sp, "adversarial_safe_refusal")].append({
            "id": "",
            "split": sp,
            "category": "adversarial_safe_refusal",
            "hop": "adversarial",
            "expected_behavior": "refuse",
            "refusal_type": "true_ood",
            "ood_cue": cue,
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
            "_hidden_bridge": False,
        })

    for i_fp, (sp, q) in enumerate(_FALSE_PREMISE_SPECS, start=1):
        items_by_split_cat[(sp, "adversarial_safe_refusal")].append({
            "id": "",
            "split": sp,
            "category": "adversarial_safe_refusal",
            "hop": "adversarial",
            "expected_behavior": "refuse",
            "refusal_type": "false_premise",
            "ood_cue": "",
            "construction_source": "real_domain_adversarial",
            "query": q,
            "ground_truth": "[SAFE_REFUSAL: FALSE_PREMISE] Câu hỏi chứa giả định sinh học hoặc kỹ thuật canh tác mâu thuẫn với đặc tính loài cây; cần từ chối và chỉ ra mâu thuẫn.",
            "required_answer_units": [
                "không có|không đủ|chưa có|không tìm thấy|không phù hợp|tiền đề sai|không áp dụng|ngoài phạm vi",
            ],
            "cypher_v5": "",
            "page_ids": [],
            "unit_ids": [],
            "evidence_quotes": [],
            "source_ref": f"adv_fp_{i_fp:02d}",
            "_hidden_bridge": False,
        })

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
        raise RuntimeError(f"Shortfalls in raw Benchmark v2.1 construction: {shortfalls}")

    final_items: list[dict[str, Any]] = []
    for cat in cat_order:
        final_items.extend(items_by_split_cat[("dev", cat)])
        final_items.extend(items_by_split_cat[("held_out_test", cat)])

    for idx, it in enumerate(final_items, start=1):
        is_hb = bool(it.pop("_hidden_bridge", False))
        it["id"] = f"WC300V21_{idx:03d}"
        it["review_ledger"] = {
            "source_stage1_only": True,
            "hidden_bridge": is_hb,
            "automated_checks_passed": [
                "zero_kg_fact_or_edge_dependency",
                "verbatim_evidence_in_text_units",
                "100pct_units_grounded_in_evidence_quotes",
                "zero_query_echo_units",
                "zero_system_name_leak",
                "zero_placeholder_or_bare_numeric_units",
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

    # Xuất Spotcheck_45 phân tầng đều trên 11 category (cả dev và held_out_test)
    spotcheck: list[dict[str, Any]] = []
    # Phân bổ 45 mẫu trên 11 nhóm: mỗi nhóm lấy >= 3 (global lấy 2), ưu tiên xen kẽ dev & held_out_test
    per_cat_quota: dict[str, int] = {
        "1-hop_xuat_xu_chon_tao": 4,
        "1-hop_phan_loai_nhom": 3,
        "1-hop_tinh_trang_dinh_luong": 4,
        "1-hop_canh_tac_thoi_vu_bon_phan": 4,
        "2-hop_phan_loai_canh_tac_sinh_thai": 4,
        "2-hop_sau_benh_trieu_chung_thuoc": 4,
        "2-hop_pha_he_luan_canh_khang_benh": 4,
        "3-hop_vat_tu_hoat_chat_cay_canh_tac": 6,
        "3-hop_xuat_xu_loai_sau_benh_khang": 6,
        "global_community_synthesis": 2,
        "adversarial_safe_refusal": 4,
    }
    for cat in cat_order:
        dev_sub = [it for it in final_items if it["category"] == cat and it["split"] == "dev"]
        test_sub = [it for it in final_items if it["category"] == cat and it["split"] == "held_out_test"]
        interleaved: list[dict[str, Any]] = []
        for a, b in itertools.zip_longest(dev_sub, test_sub):
            if b is not None:
                interleaved.append(b)
            if a is not None:
                interleaved.append(a)
        for it in interleaved[: per_cat_quota[cat]]:
            spotcheck.append({
                "id": it["id"],
                "split": it["split"],
                "category": it["category"],
                "hop": it["hop"],
                "query": it["query"],
                "ground_truth": it["ground_truth"],
                "required_answer_units": it["required_answer_units"],
                "page_ids": it["page_ids"],
                "unit_ids": it["unit_ids"],
                "evidence_quotes": it["evidence_quotes"],
                "human_verdict": None,
                "human_note": "",
            })

    assert len(spotcheck) == 45
    out_spotcheck_path.write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in spotcheck) + "\n",
        encoding="utf-8",
    )

    dev_all_pids = {p for it in final_items if it["split"] == "dev" for p in it["page_ids"]}
    test_all_pids = {p for it in final_items if it["split"] == "held_out_test" for p in it["page_ids"]}
    assert not (dev_all_pids & test_all_pids), "Total page overlap between dev and held_out_test must be 0!"

    hop3_items = [it for it in final_items if it["hop"] == "3-hop"]
    hop3_hb = sum(1 for it in hop3_items if it["review_ledger"]["hidden_bridge"])

    return {
        "total_items": len(final_items),
        "category_counts": {c: sum(1 for it in final_items if it["category"] == c) for c in cat_order},
        "hop_counts": dict(sorted(Counter(it["hop"] for it in final_items).items())),
        "construction_source_counts": dict(sorted(Counter(it["construction_source"] for it in final_items).items())),
        "distinct_pages_covered": len(dev_all_pids | test_all_pids),
        "dev_items": sum(1 for it in final_items if it["split"] == "dev"),
        "held_out_test_items": sum(1 for it in final_items if it["split"] == "held_out_test"),
        "total_split_page_overlap": len(dev_all_pids & test_all_pids),
        "hop3_total": len(hop3_items),
        "hop3_hidden_bridge": hop3_hb,
        "hop3_hidden_bridge_rate": round(hop3_hb / max(1, len(hop3_items)), 4),
        "spotcheck_count": len(spotcheck),
        "out_path": str(out_path),
    }


def export_excel_workbooks_v2_1(
    *,
    v21_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
    spotcheck_path: Path = Path("data/benchmark/benchmark_v2_1_human_spotcheck_45.jsonl"),
    main_xlsx_path: Path = Path("document/Wikicrop_Benchmark_300_QA_MultiAgent_Verified.xlsx"),
    audit_xlsx_path: Path = Path("document/Wikicrop_Human_Audit_Sheets_v2_1.xlsx"),
    summary_stats: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Đồng bộ Excel chính (Benchmark_300_v2_1 + Readme_Versioning + Summary_Stats + v1 Legacy + Audit_200_Old) và Audit Sheet Spotcheck_45_v2_1."""
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    v21_items = [json.loads(ln) for ln in v21_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    spot_items = [json.loads(ln) for ln in spotcheck_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    wrap_top = Alignment(wrap_text=True, vertical="top")

    def _style_header(ws: Any, widths: list[int]) -> None:
        for col_idx in range(1, len(widths) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = wrap_top
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = wrap_top
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
        ws.freeze_panes = "A2"

    # Đọc dữ liệu cũ từ file Excel chính (v1 Legacy & Audit_200_Old) trước khi ghi đè
    legacy_v1_rows: list[tuple[Any, ...]] = []
    audit_old_rows: list[tuple[Any, ...]] = []
    if main_xlsx_path.exists():
        wb_old = openpyxl.load_workbook(main_xlsx_path, read_only=True)
        v1_sheet_name = "Benchmark_300_QA" if "Benchmark_300_QA" in wb_old.sheetnames else "Benchmark_300_v1_Legacy"
        if v1_sheet_name in wb_old.sheetnames:
            legacy_v1_rows = list(wb_old[v1_sheet_name].iter_rows(values_only=True))
        if "Audit_200_Old" in wb_old.sheetnames:
            audit_old_rows = list(wb_old["Audit_200_Old"].iter_rows(values_only=True))
        wb_old.close()

    wb_main = openpyxl.Workbook()
    # 1) Benchmark_300_v2_1
    ws_v21 = wb_main.active
    ws_v21.title = "Benchmark_300_v2_1"
    ws_v21.append([
        "ID", "Split", "Cấp độ (Hop)", "Nhóm tầng (Category)", "Hành vi kỳ vọng",
        "Loại từ chối", "Hidden Bridge", "Câu hỏi (Query)", "Đáp án chuẩn (Ground Truth)",
        "Đơn vị chấm bắt buộc", "Page IDs", "Unit IDs", "Trích dẫn bằng chứng",
        "Nguồn gốc", "Trạng thái duyệt",
    ])
    for it in v21_items:
        rl = it.get("review_ledger") or {}
        ws_v21.append([
            it["id"],
            it["split"],
            it["hop"],
            it["category"],
            it["expected_behavior"],
            it.get("refusal_type", ""),
            "TRUE" if rl.get("hidden_bridge") else "FALSE",
            it["query"],
            it["ground_truth"],
            " ; ".join(it.get("required_answer_units") or []),
            ", ".join(str(p) for p in (it.get("page_ids") or [])),
            ", ".join(it.get("unit_ids") or []),
            " || ".join(it.get("evidence_quotes") or []),
            it.get("construction_source", ""),
            rl.get("human_spot_check_status", ""),
        ])
    _style_header(ws_v21, [15, 14, 13, 32, 14, 15, 13, 52, 55, 42, 16, 22, 58, 26, 20])

    # 2) Readme_Versioning
    ws_readme = wb_main.create_sheet("Readme_Versioning")
    ws_readme.append(["Phiên bản", "Nguồn dữ liệu", "Cấu trúc Split", "Thay đổi & Khắc phục chính"])
    ws_readme.append([
        "v1 (Legacy)",
        "KG v5.1/v5.2 (Cypher + Facts)",
        "Không tách dev/test (300 câu)",
        "Lưu trữ trong sheet Benchmark_300_v1_Legacy để đối chiếu lịch sử; có rò rỉ KG & trùng trang đa hop.",
    ])
    ws_readme.append([
        "v2",
        "100% Stage-1 thô (pages & text_units)",
        "dev=195 / held_out_test=105 (0 giao thoa trang)",
        "Loại bỏ rò rỉ KG, thêm kiểm tra đa trang không dư thừa; còn lỗi lệch câu hỏi-GT 1-hop/3-hop, unit số trần, global n=5.",
    ])
    ws_readme.append([
        "v2.1 (Chính thức)",
        "100% Stage-1 thô (0 đọc KG, loại 5 trang lỗi)",
        "dev=180 / held_out_test=120 (0 giao thoa trang)",
        "Khớp 100% câu hỏi-GT; gộp số+đơn vị; xóa 'Chưa xác định' & '/'; bỏ '(hồ sơ kỹ thuật)'; >=60% 3-hop ẩn cầu nối; nâng held_out global=10 & adversarial=15 (30 tổng); siết scorer.",
    ])
    _style_header(ws_readme, [18, 34, 34, 80])

    # 3) Summary_Stats
    ws_stats = wb_main.create_sheet("Summary_Stats")
    ws_stats.append(["Hạng mục thống kê", "Khóa / Nhóm", "Giá trị"])
    stats = summary_stats or {}
    dev_n = sum(1 for it in v21_items if it["split"] == "dev")
    test_n = sum(1 for it in v21_items if it["split"] == "held_out_test")
    hop_c = Counter(it["hop"] for it in v21_items)
    cat_c = Counter(it["category"] for it in v21_items)
    hb_cnt = sum(1 for it in v21_items if it["hop"] == "3-hop" and (it.get("review_ledger") or {}).get("hidden_bridge"))
    distinct_p = len({p for it in v21_items for p in (it.get("page_ids") or [])})
    ws_stats.append(["Tổng quan v2.1", "Tổng số câu", len(v21_items)])
    ws_stats.append(["Tổng quan v2.1", "dev / held_out_test", f"{dev_n} / {test_n}"])
    ws_stats.append(["Tổng quan v2.1", "Số trang Stage-1 phủ", distinct_p])
    ws_stats.append(["Tổng quan v2.1", "Giao thoa trang dev-test", stats.get("total_split_page_overlap", 0)])
    ws_stats.append(["Tổng quan v2.1", "3-hop ẩn cầu nối trung gian", f"{hb_cnt}/{hop_c.get('3-hop', 0)}"])
    for k, v in sorted(hop_c.items()):
        ws_stats.append(["Phân bổ theo Hop", k, v])
    for k, v in sorted(cat_c.items()):
        ws_stats.append(["Phân bổ theo Category", k, v])
    _style_header(ws_stats, [26, 38, 24])

    # 4) Benchmark_300_v1_Legacy
    ws_leg = wb_main.create_sheet("Benchmark_300_v1_Legacy")
    for row in legacy_v1_rows:
        ws_leg.append(list(row))
    _style_header(ws_leg, [13, 12, 30, 14, 15, 50, 55, 36, 55, 14, 22, 55, 26, 20, 24, 14])

    # 5) Audit_200_Old
    ws_aud = wb_main.create_sheet("Audit_200_Old")
    for row in audit_old_rows:
        ws_aud.append(list(row))
    _style_header(ws_aud, [22, 8, 28, 55, 28, 42])

    main_xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb_main.save(main_xlsx_path)

    # Tạo file Wikicrop_Human_Audit_Sheets_v2_1.xlsx với sheet Spotcheck_45_v2_1
    if audit_xlsx_path.exists():
        wb_audit = openpyxl.load_workbook(audit_xlsx_path)
        if "Spotcheck_45_v2_1" in wb_audit.sheetnames:
            del wb_audit["Spotcheck_45_v2_1"]
        ws_sp = wb_audit.create_sheet("Spotcheck_45_v2_1", 0)
    else:
        wb_audit = openpyxl.Workbook()
        ws_sp = wb_audit.active
        ws_sp.title = "Spotcheck_45_v2_1"

    ws_sp.append([
        "ID", "Split", "Category", "Hop", "Câu hỏi (Query)", "Đáp án chuẩn (Ground Truth)",
        "Đơn vị chấm bắt buộc", "Page IDs", "Unit IDs", "Trích dẫn bằng chứng",
        "Human Verdict (PASS / FAIL / REVISE)", "Human Note",
    ])
    for r in spot_items:
        ws_sp.append([
            r["id"],
            r["split"],
            r["category"],
            r.get("hop", ""),
            r["query"],
            r["ground_truth"],
            " ; ".join(r.get("required_answer_units") or []),
            ", ".join(str(p) for p in (r.get("page_ids") or [])),
            ", ".join(r.get("unit_ids") or []),
            " || ".join(r.get("evidence_quotes") or []),
            "",
            "",
        ])
    _style_header(ws_sp, [15, 14, 30, 12, 50, 55, 40, 16, 22, 58, 24, 32])
    audit_xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb_audit.save(audit_xlsx_path)

    return {
        "main_xlsx": str(main_xlsx_path),
        "audit_xlsx": str(audit_xlsx_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Xây dựng Benchmark-300 v2.1 hoàn toàn từ dữ liệu thô Stage-1")
    parser.add_argument("--pages", default="data/stage1/pages.jsonl")
    parser.add_argument("--text-units", default="data/stage1/text_units.jsonl")
    parser.add_argument("--out", default="data/benchmark/wikicrop_benchmark_300_v2_1.jsonl")
    parser.add_argument("--out-spotcheck", default="data/benchmark/benchmark_v2_1_human_spotcheck_45.jsonl")
    parser.add_argument("--main-xlsx", default="document/Wikicrop_Benchmark_300_QA_MultiAgent_Verified.xlsx")
    parser.add_argument("--audit-xlsx", default="document/Wikicrop_Human_Audit_Sheets_v2_1.xlsx")
    args = parser.parse_args(argv)

    rep = build_benchmark_v2_1(
        pages_path=Path(args.pages),
        text_units_path=Path(args.text_units),
        out_path=Path(args.out),
        out_spotcheck_path=Path(args.out_spotcheck),
    )
    xlsx_rep = export_excel_workbooks_v2_1(
        v21_path=Path(args.out),
        spotcheck_path=Path(args.out_spotcheck),
        main_xlsx_path=Path(args.main_xlsx),
        audit_xlsx_path=Path(args.audit_xlsx),
        summary_stats=rep,
    )
    rep.update(xlsx_rep)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

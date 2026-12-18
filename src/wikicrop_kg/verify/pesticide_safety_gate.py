"""Stage 4 (Gate 3): An toàn thuốc BVTV — chặn khuyến cáo đặc trị thiếu sâu bệnh hoặc thiếu thuốc/hoạt chất."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key

_GENERIC_MATERIALS = frozenset({
    "thuoc",
    "thuoc tru sau",
    "thuoc tru benh",
    "thuoc tru sau benh",
    "thuoc tru sau, benh",
    "thuoc tru co",
    "thuoc bao ve thuc vat",
    "thuoc bao ve thuc vat sinh hoc",
    "thuoc bvtv",
    "thuoc bvtv sinh hoc",
    "thuoc dac tri",
    "thuoc hoa hoc",
    "thuoc sat trung",
    "thuoc khu kien moi",
    "thuoc hat",
    "ba thuoc",
    "che pham sinh hoc",
    "hoa chat",
    "chat bam dinh",
    "chat lan trai be mat",
    "nuoc rua chen",
    "phan bon",
    "phan chuong",
    "phan huu co",
    "phan huu co vi sinh",
    "son",
    "dau nhot thai",
    "dat bot",
})
_GENERIC_PESTS = frozenset({
    "sau",
    "benh",
    "sau benh",
    "sau benh hai",
    "con trung",
    "con trung co hai",
    "con trung gay hai",
    "sau hai",
    "dich hai",
    "benh hai",
    "benh la",
    "nam",
    "nam benh",
    "vi khuan",
    "sau ray",
    "sau an la",
    "benh hai la",
    "co dai",
})
_VAGUE_AGRO_MATERIALS = frozenset({
    "thuoc",
    "thuoc tru sau",
    "thuoc tru benh",
    "thuoc tru sau benh",
    "thuoc tru sau, benh",
    "thuoc tru co",
    "thuoc bao ve thuc vat",
    "thuoc bvtv",
    "thuoc dac tri",
    "thuoc hoa hoc",
    "thuoc sat trung",
    "thuoc khu kien moi",
    "hoa chat",
    "phan bon",
    "che pham sinh hoc",
    "ba thuoc",
    "chat bam dinh",
    "chat lan trai be mat",
    "nuoc rua chen",
    "son",
    "dau nhot thai",
    "dat bot",
})


def _norm_term(value: str) -> str:
    value = value.replace("\u0111", "d").replace("\u0110", "D")
    return " ".join(
        "".join(c for c in unicodedata.normalize("NFKD", value.lower()) if not unicodedata.combining(c)).split()
    )


def is_vague_agro_material(term: str) -> bool:
    """Nhận diện các danh từ vật tư/thuốc BVTV vô định; không chặn phân chuồng, phân hữu cơ, phân hữu cơ vi sinh."""
    norm = _norm_term(term or "")
    return bool(norm) and norm in _VAGUE_AGRO_MATERIALS


_NON_MAT_BARE_GENERIC = frozenset({
    "phân", "nước", "đất", "cỏ", "lá", "cây", "hạt", "quả", "củ",
    "dây gốc", "dây già", "chồi ngọn", "tầng sét", "bao phân",
})
_NON_MAT_NUM_RE = re.compile(r"^(?:trên|dưới|khoảng|từ|hơn)\s+\d", re.IGNORECASE)
_NON_MAT_FUNC_START_RE = re.compile(
    r"^(?:cho|với|dưới|trên|trong|ngoài|được|bị|nhiều|ít|quá|thúc|các\s+loại)\b",
    re.IGNORECASE,
)
_NON_MAT_VERB_START_RE = re.compile(
    r"^(?:cuốc|xới|trồng|cắt|tỉa|đào|làm\s+(?:úng|cỏ|đất)|gieo|cấy|sạ|tra|thu\s+hoạch|"
    r"phơi|ngâm|ủ|rút|tháo|đập|vứt|nhổ|bồi|tưới|bón|phun|xịt)\b",
    re.IGNORECASE,
)
_NON_MAT_LOC_CLAUSE_RE = re.compile(
    r"\b(?:ngoài\s+ruộng|xuống\s+nguồn|cho\s+ruộng|trên\s+đất|vào\s+giữa|mật\s+độ\s+quá)\b",
    re.IGNORECASE,
)


def is_non_material_phrase(term: str) -> bool:
    """Bộ lọc cú pháp giữ dấu tiếng Việt cho :SanPhamVatTu / avoid_materials (chặn cụm động từ/hư từ/rác, giữ 'Cát', 'cây phân xanh')."""
    s = re.sub(r"\s+", " ", (term or "").strip())
    if not s:
        return True
    if s.count("(") != s.count(")"):
        return True
    nk = norm_vi_key(s)
    if not nk or nk in _NON_MAT_BARE_GENERIC:
        return True
    if _NON_MAT_NUM_RE.match(nk) or _NON_MAT_FUNC_START_RE.match(nk) or _NON_MAT_VERB_START_RE.match(nk):
        return True
    if _NON_MAT_LOC_CLAUSE_RE.search(nk):
        return True
    return is_vague_agro_material(s)


def filter_pesticide_terms(
    pests: list[str],
    products: list[str],
    actives: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Lọc bỏ danh từ sâu bệnh và vật tư chung chung trước khi kiểm tra Gate 3 hoặc đúc nút đồ thị."""
    clean_pests = [p.strip() for p in pests if p and p.strip() and _norm_term(p) not in _GENERIC_PESTS]
    clean_products = [p.strip() for p in products if p and p.strip() and _norm_term(p) not in _GENERIC_MATERIALS]
    clean_actives = [a.strip() for a in actives if a and a.strip() and _norm_term(a) not in _GENERIC_MATERIALS]
    return clean_pests, clean_products, clean_actives


def check_pesticide_safety(guidance: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """
    Trả về (allow_specific_production_query, findings).
    Mọi :HuongDanDacTri phải có >= 1 :SauBenh (DAC_TRI_CHO) và >= 1 vật tư/hoạt chất (SU_DUNG_VAT_TU).
    """
    raw_pests = list(guidance.get("target_pest_names", []) or [])
    raw_products = list(guidance.get("product_names", []) or [])
    raw_actives = list(guidance.get("active_ingredient_names", []) or [])
    pests, products, actives = filter_pesticide_terms(raw_pests, raw_products, raw_actives)
    generic_untargeted = (
        bool(guidance.get("generic_untargeted", False))
        or (bool(raw_pests) and not pests)
        or (bool(raw_products or raw_actives) and not (products or actives))
    )

    findings: list[dict[str, Any]] = []
    if generic_untargeted or not pests or not (products or actives):
        findings.append({
            "tier": "tier3_blocking",
            "code": "UNTARGETED_OR_INCOMPLETE_PESTICIDE_GUIDANCE",
            "local_id": guidance.get("local_id"),
            "missing_pest": not bool(pests),
            "missing_material": not bool(products or actives),
            "generic_untargeted": True,
            "message": "Khuyến cáo BVTV thiếu đối tượng sâu bệnh hoặc thiếu tên thuốc/hoạt chất cụ thể -> cách ly khỏi truy vấn đặc trị.",
        })
        return False, findings

    return True, findings

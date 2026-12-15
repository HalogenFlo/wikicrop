"""Stage 4 (Gate 3): An toàn thuốc BVTV — chặn khuyến cáo đặc trị thiếu sâu bệnh hoặc thiếu thuốc/hoạt chất."""

from __future__ import annotations

import unicodedata
from typing import Any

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

"""Stage 3: Chuẩn hóa thực thể Open-Tail (EDC) phi-whitelist — hợp nhất theo kết quả AI hoặc chuỗi chuẩn hóa."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from wikicrop_kg.core.json_utils import content_hash, norm_vi_key, slugify_vi
from wikicrop_kg.verify.unit_registry import (
    get_ortho_replacements,
    get_regional_unconverted_units,
    get_si_unit_canonical,
    get_unit_conversions,
)

_SUBSCRIPT_TRANSLATION = str.maketrans("₀₁₂₃₄₅₆₇₈₉²³", "012345678923")
_ORTHO_REPLACEMENTS: tuple[tuple[str, str], ...] = get_ortho_replacements()


def fuzzy_concept_surface_key(sub_label: str, text: str) -> str:
    """Khóa gần-trùng bảo toàn dấu tiếng Việt & khoảng số (1-2 != 12), khử dấu câu/khoảng trắng/gạch nối."""
    base = _concept_lookup_key(sub_label, text) if sub_label else text
    s = unicodedata.normalize("NFC", norm_vi_key(base)).translate(_SUBSCRIPT_TRANSLATION)
    for src_o, dst_o in _ORTHO_REPLACEMENTS:
        s = s.replace(src_o, dst_o)
    s = re.sub(r"\b(\d{1,2})[.,:-](\d{1,2})[.,:-](\d{1,2})\b", r"\1_\2_\3", s)
    s = re.sub(r"(\d)\.000\b", r"\1000", s)
    if sub_label == "SanPhamVatTu":
        s = re.sub(r"(\d)[.,](\d)(?=[a-z]{1,4}\b)", r"\1\2", s)
    s = re.sub(r"(\d)\s*[-–]\s*(\d)", r"\1RANGE\2", s)
    s = re.sub(r"[\s.,;:_/\-–()]+", "", s)
    return s

# Quy đổi đơn vị vật lý/đo lường chuẩn SI & nông học (nạp từ data/ontology/unit_registry.json)
_UNIT_CONVERSIONS: dict[tuple[str, str], float] = get_unit_conversions()

# Ánh xạ đơn vị đo lường SI / nông học chuẩn từ đơn vị thô (nạp từ data/ontology/unit_registry.json)
_SI_UNIT_CANONICAL: dict[str, str] = get_si_unit_canonical()

# Các đơn vị địa phương biến thiên 2.7x–3.6x giữa các vùng -> giữ unconverted để tránh sai số
REGIONAL_UNCONVERTED_UNITS: frozenset[str] = get_regional_unconverted_units()
_REGIONAL_UNIT_RE = re.compile(r"(?<!\w)(?:sào|công)(?!\w)", re.IGNORECASE)


def is_regional_unconverted_unit(unit_raw: str | None) -> bool:
    """Nhận diện đơn vị địa phương sào/công kể cả dạng ghép ('cây/sào Bắc bộ', 'kg/sào', 'cây/1000m2 (công)')."""
    u_clean = re.sub(r"\s+", " ", re.sub(r"\s*/\s*", "/", (unit_raw or "").strip().lower()))
    if not u_clean:
        return False
    return u_clean in REGIONAL_UNCONVERTED_UNITS or bool(_REGIONAL_UNIT_RE.search(u_clean))


def _strip_parens_norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", "", text or "")).strip()


def normalize_chemical_ocr_text(text: str) -> str:
    """Chuẩn hóa lỗi OCR công thức hóa học phổ biến (P205 -> P2O5, K20 -> K2O)."""
    cleaned = text or ""
    cleaned = re.sub(r"\bP205\b", "P2O5", cleaned)
    cleaned = re.sub(r"\bK20\b", "K2O", cleaned)
    return cleaned


def normalize_concept_surface(sub_label: str, raw_name: str) -> str:
    """Chuẩn hóa hình thức bề mặt thuần cú pháp (0 whitelist): sửa lỗi khoảng trắng & OCR hóa học cơ bản."""
    cleaned = re.sub(r"\s+", " ", (raw_name or "").strip()).rstrip(".,;:")
    if sub_label in {"HoatChatDuongChat", "SanPhamVatTu", "TinhTrang"}:
        cleaned = normalize_chemical_ocr_text(cleaned)
        cleaned = re.sub(r"\(\s*([A-Za-z0-9]+)\s+\)", r"(\1)", cleaned)
        cleaned = re.sub(r"\s+\)", ")", cleaned)
    return cleaned


def _concept_lookup_key(sub_label: str, cleaned: str) -> str:
    """Rút gọn tiền tố ngữ pháp hoặc mã dạng thuốc thuần cú pháp để gom cụm các biến thể rõ ràng."""
    s = cleaned
    if sub_label == "SanPhamVatTu":
        s = re.sub(
            r"(?<=\d)\s+(?=(?:EC|WP|WG|SC|SL|WSG|EW|GR|SP|OD|FS|WDG)\b)",
            "",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(r"\bNPK\s*\(\s*(\d{1,2}[-:]\d{1,2}[-:]\d{1,2}(?:[-+][A-Za-z0-9]+)?)\s*\)", r"NPK \1", s, flags=re.IGNORECASE)
        s = re.sub(r"\bN\s*-\s*P\s*-\s*K\b", "NPK", s, flags=re.IGNORECASE)
    if sub_label in {"HoatChatDuongChat", "SanPhamVatTu"}:
        s = re.sub(r"\s*\(\s*(N|P2O5|K2O)\s*\)", r" \1", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*-\s*", "-", s)
        s = re.sub(r"(?<=[A-Za-z\u00C0-\u1EF9])-(?=[A-Za-z\u00C0-\u1EF9])", " ", s)
        s = re.sub(r"\s+", " ", s)
    elif sub_label == "DiaDanh":
        s = re.sub(r"^(?:tỉnh|vùng)\s+", "", s, flags=re.IGNORECASE)
    elif sub_label == "GiaiDoanSinhTruong":
        stripped_stage = re.sub(
            r"^(?:giai đoạn|giai đọan|thời kỳ|thời điểm|lúc|khi)\s+",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        if norm_vi_key(stripped_stage) not in {
            "một", "hai", "ba", "bốn", "tư", "năm", "sáu", "bảy", "tám", "chín", "mười",
            "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "i", "ii", "iii", "iv", "v", "vi",
        } and not re.fullmatch(r"\d+", stripped_stage):
            s = stripped_stage
        s = re.sub(r"^sau khi\s+", "sau ", s, flags=re.IGNORECASE)
    return s.strip() or cleaned


_CLAUSE_START_RE = re.compile(
    r"^(?:nếu|muốn|để|hạn chế|lau|tránh|khoảng|khi không|không áp dụng|giá|với điều kiện|trường hợp|"
    r"(?:sau|trước)\s+khi\s+(?:bón|phun|cắt|tỉa)|bộ rễ cần|lá trên\s+)\s*",
    re.IGNORECASE,
)
_NUMERIC_SCHEDULE_RE = re.compile(
    r"^(?:\d+(?:[.,-]\d+)?\s*(?:tuần|tháng|ngày|năm)\b|(?:từ|sau|trước|khoảng)\s+(?:năm|tháng|tuần|ngày)\s+thứ\s+\d+\b)",
    re.IGNORECASE,
)
_NON_CONCEPT_PHRASES_BY_LABEL: dict[str, frozenset[str]] = {
    "GiaiDoanSinhTruong": frozenset({"con cái", "con đực"}),
    "DieuKienMoiTruong": frozenset({"xuất khẩu"}),
}


def is_valid_concept_phrase(sub_label: str, text: str) -> bool:
    """Chặn mệnh đề điều kiện dài, lịch định lượng và danh sách dấu phẩy/chấm phẩy khỏi DieuKienMoiTruong hoặc GiaiDoanSinhTruong."""
    if sub_label not in {"DieuKienMoiTruong", "GiaiDoanSinhTruong"}:
        return True
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s or len(s) > 64:
        return False
    if "," in s or ";" in s:
        return False
    core = _concept_lookup_key(sub_label, s)
    if len(core.split()) > 7:
        return False
    if norm_vi_key(s) in _NON_CONCEPT_PHRASES_BY_LABEL.get(sub_label, frozenset()):
        return False
    return not (_CLAUSE_START_RE.match(s) or _NUMERIC_SCHEDULE_RE.match(s))


@dataclass
class CanonicalConcept:
    """Khái niệm miền Tầng 2 sau Open-Tail Canonicalization."""

    concept_key: str
    sub_label: str
    ten: str
    aliases: set[str] = field(default_factory=set)
    properties: dict[str, Any] = field(default_factory=dict)


class EdcCanonicalizer:
    """Hợp nhất Open-Tail hoàn toàn không dùng từ điển tên tính trạng cứng; dùng bản đồ AI khi được cung cấp."""

    def __init__(
        self,
        ai_concept_map: dict[tuple[str, str], dict[str, Any]] | None = None,
        known_crop_names: set[str] | None = None,
    ) -> None:
        self.concepts: dict[str, CanonicalConcept] = {}
        # {(sub_label, normalized_surface_slug): {"ten_chuan": str, "cach_goi": [...], "canonical_unit": str, "scale_type": str}}
        self.ai_concept_map: dict[tuple[str, str], dict[str, Any]] = dict(ai_concept_map or {})
        self.known_crop_names: set[str] = set(known_crop_names or set())
        self._fuzzy_index: dict[tuple[str, str], str] = {}

    def _resolve_concept_key(self, prefix: str, canon_ten: str, *, sub_label: str = "") -> str:
        """Tạo concept_key ASCII ổn định, gom gần-trùng cùng nhãn và thêm hash nếu va chạm mất dấu thật sự."""
        fkey = fuzzy_concept_surface_key(sub_label, canon_ten)
        if sub_label and fkey and (sub_label, fkey) in self._fuzzy_index:
            return self._fuzzy_index[(sub_label, fkey)]

        base = f"{prefix}:{slugify_vi(canon_ten)}"
        norm_new = norm_vi_key(_concept_lookup_key(sub_label, canon_ten) if sub_label else canon_ten)
        if base not in self.concepts:
            if sub_label and fkey:
                self._fuzzy_index[(sub_label, fkey)] = base
            return base
        existing = self.concepts[base]
        existing_norms = {
            norm_vi_key(_concept_lookup_key(existing.sub_label, existing.ten)),
            norm_vi_key(existing.ten),
        }
        existing_fkeys = {
            fuzzy_concept_surface_key(existing.sub_label, existing.ten),
            *(fuzzy_concept_surface_key(existing.sub_label, al) for al in existing.aliases),
        }
        for al in existing.aliases:
            existing_norms.add(norm_vi_key(al))
            if existing.sub_label:
                existing_norms.add(norm_vi_key(_concept_lookup_key(existing.sub_label, al)))
        if norm_new in existing_norms or (sub_label == existing.sub_label and fkey and fkey in existing_fkeys):
            if sub_label and fkey:
                self._fuzzy_index[(sub_label, fkey)] = base
            return base
        candidate = f"{base}__{content_hash(norm_new)[:6]}"
        if sub_label and fkey:
            self._fuzzy_index[(sub_label, fkey)] = candidate
        return candidate

    def canonicalize_trait(
        self,
        raw_trait_name: str,
        category: str = "agronomic_morphology",
        unit_hint: str = "",
    ) -> tuple[str, dict[str, Any]]:
        cleaned = _strip_parens_norm(raw_trait_name) or raw_trait_name.strip()
        ai_entry = self.ai_concept_map.get(("TinhTrang", norm_vi_key(cleaned))) or self.ai_concept_map.get(
            ("TinhTrang", slugify_vi(cleaned))
        )

        if ai_entry:
            canon_ten = ai_entry.get("ten_chuan") or cleaned
            canon_unit = ai_entry.get("canonical_unit") or ""
            scale_type = ai_entry.get("scale_type") or ("ratio" if canon_unit else "nominal")
            extra_aliases = set(ai_entry.get("cach_goi") or [])
        else:
            canon_ten = cleaned
            canon_unit = unit_hint.strip()
            scale_type = "ratio" if canon_unit else "nominal"
            extra_aliases = set()

        key = self._resolve_concept_key("trait", canon_ten, sub_label="TinhTrang")
        if key not in self.concepts:
            self.concepts[key] = CanonicalConcept(
                concept_key=key,
                sub_label="TinhTrang",
                ten=canon_ten,
                aliases={raw_trait_name.strip(), *extra_aliases},
                properties={
                    "category": category,
                    "canonical_unit": canon_unit,
                    "scale_type": scale_type,
                },
            )
        else:
            self.concepts[key].aliases.add(raw_trait_name.strip())
            self.concepts[key].aliases.update(extra_aliases)
        return key, self.concepts[key].properties

    def canonicalize_domain_concept(
        self,
        sub_label: str,
        raw_name: str,
        extra_props: dict[str, Any] | None = None,
        extra_aliases: list[str] | None = None,
    ) -> str:
        cleaned = normalize_concept_surface(sub_label, raw_name)
        lookup_base = _concept_lookup_key(sub_label, cleaned)
        ai_entry = (
            self.ai_concept_map.get((sub_label, norm_vi_key(cleaned)))
            or self.ai_concept_map.get((sub_label, norm_vi_key(lookup_base)))
            or self.ai_concept_map.get((sub_label, slugify_vi(cleaned)))
            or self.ai_concept_map.get((sub_label, slugify_vi(lookup_base)))
        )
        if ai_entry:
            canon_ten = ai_entry.get("ten_chuan") or lookup_base
            # Khi đã qua AI + rào chắn ngữ nghĩa, không đổ ngược extra_aliases thô từ Stage 2 vào
            merged_aliases = {raw_name.strip(), cleaned, *(ai_entry.get("cach_goi") or [])}
        else:
            from wikicrop_kg.canonicalize.ai_canonicalizer import filter_concept_aliases

            canon_ten = lookup_base
            safe_extra = filter_concept_aliases(
                sub_label,
                canon_ten,
                extra_aliases or [],
                known_crop_names=self.known_crop_names,
            )
            merged_aliases = {raw_name.strip(), cleaned, *safe_extra}

        key_prefix = "trait" if sub_label == "TinhTrang" else slugify_vi(sub_label)
        key = self._resolve_concept_key(key_prefix, canon_ten, sub_label=sub_label)
        if key not in self.concepts:
            props = dict(extra_props or {})
            if sub_label == "TinhTrang":
                props.setdefault("category", "agronomic_morphology")
                props.setdefault("canonical_unit", ai_entry.get("canonical_unit", "") if ai_entry else "")
                props.setdefault("scale_type", ai_entry.get("scale_type", "nominal") if ai_entry else "nominal")
            self.concepts[key] = CanonicalConcept(
                concept_key=key,
                sub_label=sub_label,
                ten=canon_ten,
                aliases={a for a in merged_aliases if a},
                properties=props,
            )
        else:
            self.concepts[key].aliases.update(a for a in merged_aliases if a)
            if extra_props:
                for k, v in extra_props.items():
                    self.concepts[key].properties.setdefault(k, v)
        return key

    @staticmethod
    def _clean_unit_token(unit_str: str | None) -> str:
        """Tiền xử lý cú pháp đơn vị đo (giữ nguyên sào/công để tầng sau bảo toàn unconverted)."""
        u = (unit_str or "").strip().lower()
        if not u:
            return ""
        u = u.replace("m^2", "m2").replace("m²", "m2")
        u = re.sub(r"\b(?:gram|gam)\b", "g", u)
        u = re.sub(r"\s*mỗi\s+năm\b", "/năm", u)
        u = re.sub(r"\s+", " ", re.sub(r"\s*/\s*", "/", u)).strip()
        if u == "kg/năm/cây":
            return "kg/cây/năm"
        m_sub = re.match(r"^(mg|g)/100\s*g(?:\s+[^\d/;]+)?$", u)
        if m_sub:
            return f"{m_sub.group(1)}/100g"
        return u

    @staticmethod
    def infer_canonical_unit_from_raw(unit_raw: str | None) -> str:
        """Suy luận đơn vị chuẩn SI/nông học từ unit_raw (trừ đơn vị địa phương sào/công giữ nguyên)."""
        u_clean = EdcCanonicalizer._clean_unit_token(unit_raw)
        if not u_clean or is_regional_unconverted_unit(u_clean):
            return ""
        return _SI_UNIT_CANONICAL.get(u_clean, "")

    @staticmethod
    def convert_to_canonical_unit(
        val_min: float | None,
        val_max: float | None,
        unit_raw: str | None,
        canonical_unit: str,
    ) -> tuple[float | None, float | None, str]:
        """Quy đổi về canonical_unit; giữ nguyên và gắn cờ 'unconverted' cho đơn vị địa phương (sào/công)."""
        u_raw_clean = EdcCanonicalizer._clean_unit_token(unit_raw)
        if is_regional_unconverted_unit(u_raw_clean):
            return val_min, val_max, "unconverted"
        if val_min is None and val_max is None:
            return None, None, "non_numeric"
        if not canonical_unit:
            return val_min, val_max, "raw_only"
        canon_low = EdcCanonicalizer._clean_unit_token(canonical_unit)
        if (
            u_raw_clean in {"năm", "nam"}
            and canon_low in {"ngày", "ngay"}
            and any(
                v is not None and float(v).is_integer() and 1800 <= int(v) <= 2100
                for v in (val_min, val_max)
            )
        ):
            return val_min, val_max, "raw_only"
        if u_raw_clean == canon_low:
            return val_min, val_max, "canonical"
        factor = _UNIT_CONVERSIONS.get((u_raw_clean, canon_low))
        if factor is None:
            return val_min, val_max, "unconverted" if u_raw_clean else "assumed_canonical"
        out_min = round(val_min * factor, 6) if val_min is not None else None
        out_max = round(val_max * factor, 6) if val_max is not None else None
        return out_min, out_max, "canonical"

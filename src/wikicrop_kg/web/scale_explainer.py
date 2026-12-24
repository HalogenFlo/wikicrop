"""Diễn giải thang điểm/cấp nông học từ dữ liệu Ontology (Crop Ontology / QUDT OrdinalScale)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key

_ONTOLOGY_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "agronomic_scales.json"

_GRADE_RE = re.compile(
    r"\b(?:cấp\s+độ|cấp\s+bệnh|cấp|điểm|mức)\s*(\d+(?:[.,]\d+)?)(?:\s*(?:đến|tới|[-–—/])\s*(\d+(?:[.,]\d+)?))?"
    r"|(\d+(?:[.,]\d+)?)(?:\s*(?:đến|tới|[-–—])\s*(\d+(?:[.,]\d+)?))?\s+cấp\b",
    re.IGNORECASE,
)

# Token ngữ pháp thuần túy tiếng Việt để so khớp ví dụ tính trạng trong ontology JSON.
_GENERIC_TRAIT_STOP: frozenset[str] = frozenset({
    "độ", "tính", "khả", "năng", "mức", "phản", "ứng", "với", "bệnh", "và", "của", "cho",
})


@lru_cache(maxsize=1)
def load_agronomic_scales() -> tuple[dict[str, Any], ...]:
    """Nạp toàn bộ định nghĩa thang đo từ tệp ontology JSON (không hardcode trong Python)."""
    if not _ONTOLOGY_PATH.is_file():
        return ()
    try:
        payload = json.loads(_ONTOLOGY_PATH.read_text(encoding="utf-8"))
        raw_scales = payload.get("scales") if isinstance(payload, dict) else []
        if not isinstance(raw_scales, list):
            return ()
        return tuple(s for s in raw_scales if isinstance(s, dict) and s.get("scale_id"))
    except (OSError, json.JSONDecodeError, ValueError):
        return ()


def _tokenize_norm(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[^\W\d_]+|\d+", norm_vi_key(text or ""), flags=re.UNICODE)
        if len(tok) >= 2 and tok not in _GENERIC_TRAIT_STOP
    }


def match_scale_for_trait(trait_name: str, value_text: str = "") -> dict[str, Any] | None:
    """Tìm định nghĩa thang đo phù hợp nhất từ ontology JSON cho tên tính trạng bất kỳ."""
    scales = load_agronomic_scales()
    if not scales:
        return None
    t_norm = norm_vi_key(trait_name or "")
    v_norm = norm_vi_key(value_text or "")
    combined_norm = f"{t_norm} {v_norm}".strip()
    t_toks = _tokenize_norm(t_norm)
    c_toks = _tokenize_norm(combined_norm)
    if not t_norm and not c_toks:
        return None

    best_scale: dict[str, Any] | None = None
    best_score = 0.0
    for sc in scales:
        examples = [norm_vi_key(str(x)) for x in (sc.get("trait_examples") or []) if str(x or "").strip()]
        for ex in examples:
            if not ex:
                continue
            score = 0.0
            if ex == t_norm:
                score = 10.0
            elif len(ex) >= 4 and ex in t_norm:
                score = 6.0 + min(2.0, len(ex) / 20.0)
            elif len(ex) >= 5 and ex in combined_norm:
                score = 4.2 + min(1.5, len(ex) / 25.0)
            else:
                ex_toks = _tokenize_norm(ex)
                if ex_toks:
                    ov_t = len(t_toks & ex_toks) / len(ex_toks)
                    ov_c = len(c_toks & ex_toks) / len(ex_toks)
                    ov = max(ov_t, ov_c * 0.85)
                    if ov >= 0.6:
                        score = ov * 3.8
            if score > best_score:
                best_score = score
                best_scale = sc
    return best_scale if best_score >= 2.2 else None


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "."))


def _lookup_level_desc(
    scale_meta: dict[str, Any],
    v: float,
    trait_norm: str,
    val_norm: str,
) -> str | None:
    for ov in scale_meta.get("context_overrides") or []:
        if not isinstance(ov, dict):
            continue
        t_any = [norm_vi_key(str(x)) for x in (ov.get("trait_any") or []) if x]
        u_any = [norm_vi_key(str(x)) for x in (ov.get("unit_any") or []) if x]
        if (not t_any or any(k in trait_norm for k in t_any)) and (
            not u_any or any(k in val_norm for k in u_any)
        ):
            for lv in ov.get("levels") or []:
                if float(lv.get("min", -1e9)) <= v <= float(lv.get("max", 1e9)):
                    return str(lv.get("plain_vi") or lv.get("label_vi") or "").strip() or None
    for lv in scale_meta.get("levels") or []:
        if not isinstance(lv, dict):
            continue
        if float(lv.get("min", -1e9)) <= v <= float(lv.get("max", 1e9)):
            return str(lv.get("plain_vi") or lv.get("label_vi") or "").strip() or None
    return None


def _extract_leading_qualitative(raw: str, grade_start: int, grade_end: int) -> str:
    """Kiểm tra xem giá trị gốc đã chứa mô tả định tính tiếng Việt trước/sau cụm cấp/điểm hay chưa."""
    outside = f"{raw[:grade_start]} {raw[grade_end:]}".strip()
    outside_clean = re.sub(r"\d+(?:[.,]\d+)?\s*%?", " ", outside)
    outside_clean = re.sub(r"[\(\)\[\],;:.\-–—/]+", " ", outside_clean)
    outside_clean = re.sub(r"\s+", " ", outside_clean).strip()
    words = [
        w for w in outside_clean.split()
        if norm_vi_key(w) not in {"từ", "đến", "tới", "ở", "đạt", "tiêu", "chuẩn", "với", "hoặc", "tùy", "vùng", "thổ", "nhưỡng"}
    ]
    return " ".join(words)


def _has_qualitative_trait_only(outside_text: str, trait_name: str, scale_meta: dict[str, Any]) -> bool:
    """Phân biệt cụm tên sâu bệnh/chỉ tiêu (vd 'Phản ứng đạo ôn') với mô tả định tính thật (vd 'hơi kháng', 'mềm, ngon')."""
    out_toks = _tokenize_norm(outside_text)
    if not out_toks:
        return False
    ref_toks = _tokenize_norm(trait_name)
    for ex in scale_meta.get("trait_examples") or []:
        ref_toks |= _tokenize_norm(str(ex))
    # Nếu mọi từ ngoài cụm cấp/điểm đều chỉ lặp lại tên tính trạng/sâu bệnh -> chưa có diễn giải mức độ
    novel_toks = out_toks - ref_toks
    return len(novel_toks) >= 1


def annotate_agronomic_scale(
    trait_name: str,
    value_text: str,
    *,
    scale_meta: dict[str, Any] | None = None,
) -> str:
    """Diễn giải rõ nghĩa tiếng Việt + tên thang đo (ưu tiên metadata từ nút `:TinhTrang` trong Neo4j)."""
    raw = str(value_text or "").strip()
    if not raw:
        return raw

    match = _GRADE_RE.search(raw)
    if not match:
        return raw

    resolved = scale_meta if isinstance(scale_meta, dict) and scale_meta.get("levels") else match_scale_for_trait(trait_name, raw)
    if not resolved:
        return raw

    range_label = str(resolved.get("range_label") or resolved.get("standard") or "").strip()
    val_norm = norm_vi_key(raw)
    # Bảo vệ idempotent: nếu chuỗi đã gắn tên thang đo từ ontology thì trả nguyên.
    if range_label and norm_vi_key(range_label) in val_norm:
        return raw

    trait_norm = norm_vi_key(trait_name or "")
    try:
        raw_lo = match.group(1) or match.group(3)
        raw_hi = match.group(2) if match.group(1) else match.group(4)
        lo = _to_float(raw_lo)
        hi = _to_float(raw_hi) if raw_hi else None
        # Nếu dạng "cấp bệnh 5/9" (mẫu số là đỉnh thang đo 9 hoặc 5), coi hi là mẫu số thang chứ không phải khoảng
        if match.group(1) and hi in {5.0, 9.0, 10.0} and "/" in match.group(0):
            hi = None
    except ValueError:
        return raw

    desc_lo = _lookup_level_desc(resolved, lo, trait_norm, val_norm)
    if hi is not None and hi != lo:
        desc_hi = _lookup_level_desc(resolved, hi, trait_norm, val_norm)
        if desc_lo and desc_hi and desc_hi != desc_lo:
            explanation = f"{desc_lo} đến {desc_hi}"
        else:
            explanation = desc_lo or desc_hi or ""
    else:
        explanation = desc_lo or ""

    outside_qual = _extract_leading_qualitative(raw, match.start(), match.end())
    already_qual = _has_qualitative_trait_only(outside_qual, trait_name, resolved)
    # Tránh nhầm từ đơn kỹ thuật như "tiêu chuẩn" hoặc phần trăm "2,6%" là đã giải nghĩa chất lượng
    if already_qual and re.search(r"\b(?:chất lượng|độ)\b", norm_vi_key(outside_qual)):
        already_qual = False

    raw_span = match.group(0).strip()
    if match.group(3) and not match.group(1):
        # Giữ nguyên ngữ nghĩa tự nhiên cho "5–7 cấp"
        grade_phrase = raw_span
    else:
        grade_phrase = raw_span
    # Hỗ trợ câu gộp đa mệnh đề kiểu "Kháng đạo ôn cấp 3-5, kháng rầy nâu cấp 3-5"
    if "," in raw and len(list(_GRADE_RE.finditer(raw))) >= 2 and range_label:
        return f"{raw} ({range_label})"
    flat_expl = re.sub(r"\s*\(([^()]+)\)", r", \1", explanation).strip()

    # Trường hợp 1: giá trị gốc dạng "2,6% (cấp 1)" -> chèn nghĩa rõ + tên thang đo, không lặp ngoặc hoặc lặp chữ "kháng — kháng"
    if raw.endswith(")") and match.end() == len(raw) - 1 and not already_qual:
        prefix = raw[: match.start()].rstrip(" (")
        tail_meta = f"{grade_phrase}; {range_label}" if range_label else grade_phrase
        if flat_expl and prefix:
            if norm_vi_key(prefix) == norm_vi_key(flat_expl):
                return f"{prefix} ({tail_meta})"
            return f"{prefix} — {flat_expl} ({tail_meta})"
        if flat_expl:
            return f"{flat_expl} ({tail_meta})"
        return f"{prefix} ({tail_meta})" if prefix else raw

    # Trường hợp 2: giá trị đã có mô tả định tính (vd "hơi kháng (cấp 5)", "mềm, ngon (điểm 3,1 – 3,9)", "cấp 1 (rất mềm)")
    if already_qual:
        if raw.endswith(")") and "(" in raw and range_label:
            return f"{raw[:-1]}; {range_label})"
        if range_label:
            return f"{raw} ({range_label})"
        return raw

    # Trường hợp 3: giá trị trần/mơ hồ ("cấp 1", "cấp 5", "Phản ứng đạo ôn cấp 5") -> đặt nghĩa tiếng Việt dễ hiểu LÊN TRƯỚC
    if flat_expl:
        meta = f"{raw}; {range_label}" if range_label else raw
        return f"{flat_expl} ({meta})"
    if range_label:
        return f"{raw} ({range_label})"
    return raw

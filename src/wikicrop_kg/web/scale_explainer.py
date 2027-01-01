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
    r"\b(?<!cung\s)(?<!thủy\s)(?<!nâng\s)(?<!sơ\s)(?<!thứ\s)(?<!khẩn\s)(?<!phân\s)cấp\s+(?:độ|bệnh)\s*(\d+(?:[.,]\d+)?)(?:\s*(?:đến|tới|[-–—/])\s*(\d+(?:[.,]\d+)?))?(?!\s*(?:%|‰|tấn|tạ|kg|g\b|gam|mg|lít|ml|l\b|ha\b|sào|công|m2|m²|cm|mm|m\b|ngày|tháng|năm|giờ|phút|lần|đợt|°c|độ\s*c|brix|ppm|khóm|cây|hạt|trái|quả))"
    r"|\b(?<!đặc\s)(?<!thời\s)(?<!ưu\s)(?<!nhược\s)(?<!địa\s)(?<!quan\s)(?<!khởi\s)(?<!trọng\s)điểm\s*(\d+(?:[.,]\d+)?)(?:\s*(?:đến|tới|[-–—/])\s*(\d+(?:[.,]\d+)?))?(?!\s*(?:%|‰|tấn|tạ|kg|g\b|gam|mg|lít|ml|l\b|ha\b|sào|công|m2|m²|cm|mm|m\b|ngày|tháng|năm|giờ|phút|lần|đợt|°c|độ\s*c|brix|ppm|khóm|cây|hạt|trái|quả))"
    r"|\b(?<!cung\s)(?<!thủy\s)(?<!nâng\s)(?<!sơ\s)(?<!thứ\s)(?<!khẩn\s)(?<!phân\s)(?:cấp|(?<!hạn\s)(?<!định\s)mức(?:\s+độ)?)\s*(\d+(?:[.,]\d+)?)(?:\s*(?:đến|tới|[-–—/])\s*(\d+(?:[.,]\d+)?))?(?!\s*(?:%|‰|tấn|tạ|kg|g\b|gam|mg|lít|ml|l\b|ha\b|sào|công|m2|m²|cm|mm|m\b|ngày|tháng|năm|giờ|phút|lần|đợt|°c|độ\s*c|brix|ppm|khóm|cây|hạt|trái|quả))"
    r"|(\d+(?:[.,]\d+)?)(?:\s*(?:đến|tới|[-–—])\s*(\d+(?:[.,]\d+)?))?\s+cấp\b",
    re.IGNORECASE,
)

# Token ngữ pháp thuần túy tiếng Việt để so khớp ví dụ tính trạng trong ontology JSON.
_GENERIC_TRAIT_STOP: frozenset[str] = frozenset({
    "độ", "tính", "khả", "năng", "mức", "phản", "ứng", "với", "bệnh", "và", "của", "cho",
})

# Token mùa vụ, bộ phận cây, tên sâu bệnh/hiện tượng không phải mô tả định tính mức độ.
_NON_QUAL_CONTEXT_TOKENS: frozenset[str] = frozenset({
    "đông", "xuân", "hè", "thu", "mùa", "chiêm", "sớm", "muộn", "vụ", "năm",
    "lá", "cổ", "bông", "thân", "rễ", "củ", "quả", "hạt", "tán", "hoa", "gốc", "đọt", "bìa", "bẹ", "đốt",
    "rầy", "nâu", "lưng", "trắng", "xanh", "đen", "đỏ", "vàng", "xám",
    "đạo", "ôn", "bạc", "cháy", "sâu", "thối", "héo", "phấn", "đốm", "khô", "vằn",
    "bọ", "rệp", "nhện", "ruồi", "hành", "sọc", "lùn", "xoăn", "gỉ", "sắt",
    "tuyến", "trùng", "đục", "cuốn", "tơ", "keo", "dẹt", "khảm", "nấm", "khuẩn", "vi", "rút", "virus",
    "đồng", "ruộng", "miền", "bắc", "trung", "nam", "trên", "dưới", "ngoài", "trong", "sau", "trước", "khi",
})

_MULTI_SEP_RE = re.compile(r"(\s*;\s*|,(?!\d)\s*|\s+và\s+)", re.IGNORECASE)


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
    """Phân biệt cụm tên sâu bệnh/chỉ tiêu/mùa vụ (vd 'Phản ứng đạo ôn', 'vụ đông xuân', 'rầy nâu') với mô tả định tính thật."""
    out_toks = _tokenize_norm(outside_text)
    if not out_toks:
        return False
    ref_toks = _tokenize_norm(trait_name) | _NON_QUAL_CONTEXT_TOKENS
    for ex in scale_meta.get("trait_examples") or []:
        ref_toks |= _tokenize_norm(str(ex))
    # Nếu mọi từ ngoài cụm cấp/điểm đều chỉ lặp lại tên tính trạng/sâu bệnh/bộ phận/mùa vụ -> chưa có diễn giải mức độ
    novel_toks = out_toks - ref_toks
    return len(novel_toks) >= 1


def _format_level_explanation(
    scale_meta: dict[str, Any],
    match: re.Match[str],
    trait_norm: str,
    val_norm: str,
) -> str:
    try:
        groups = match.groups()
        # Support either 2-group or 4-pair _GRADE_RE layouts
        raw_lo = ""
        raw_hi = None
        for g_i in range(0, len(groups), 2):
            if groups[g_i] is not None:
                raw_lo = groups[g_i]
                raw_hi = groups[g_i + 1] if (g_i + 1) < len(groups) else None
                break
        if not raw_lo:
            return ""
        lo = _to_float(raw_lo)
        hi = _to_float(raw_hi) if raw_hi else None
        if groups[-2] is None and hi in {5.0, 9.0, 10.0} and "/" in match.group(0):
            hi = None
    except ValueError:
        return ""
    desc_lo = _lookup_level_desc(scale_meta, lo, trait_norm, val_norm)
    if hi is not None and hi != lo:
        desc_hi = _lookup_level_desc(scale_meta, hi, trait_norm, val_norm)
        if desc_lo and desc_hi and desc_hi != desc_lo:
            explanation = f"{desc_lo} đến {desc_hi}"
        else:
            explanation = desc_lo or desc_hi or ""
    else:
        explanation = desc_lo or ""
    # Strip nested balanced parentheses cleanly inside explanation
    while "(" in explanation and ")" in explanation:
        new_exp = re.sub(r"\s*\(([^()]+)\)", r", \1", explanation)
        if new_exp == explanation:
            break
        explanation = new_exp
    return explanation.strip()


def _annotate_multi_grade(
    raw: str,
    trait_name: str,
    default_scale: dict[str, Any],
) -> str:
    """Diễn giải từng mức điểm/cấp riêng biệt trong chuỗi gộp (`,`, `;`, `và`)."""
    parts = _MULTI_SEP_RE.split(raw)
    grade_part_idxs = [i for i in range(0, len(parts), 2) if _GRADE_RE.search(parts[i])]
    if len(grade_part_idxs) < 2:
        return raw

    scale_last_idx: dict[str, int] = {}
    resolved_per_idx: dict[int, dict[str, Any]] = {}
    for i in grade_part_idxs:
        seg = parts[i].strip()
        sc = match_scale_for_trait(f"{trait_name} {seg}", seg) or default_scale
        sid = str(sc.get("scale_id") or "")
        resolved_per_idx[i] = sc
        scale_last_idx[sid] = i

    trait_norm_base = norm_vi_key(trait_name or "")
    for i in grade_part_idxs:
        seg = parts[i]
        sc = resolved_per_idx[i]
        sid = str(sc.get("scale_id") or "")
        range_label = str(sc.get("range_label") or sc.get("standard") or "").strip()
        seg_norm = norm_vi_key(seg)
        seg_trait_norm = f"{trait_norm_base} {seg_norm}".strip()
        matches = list(_GRADE_RE.finditer(seg))
        # Annotate from right to left so offsets stay valid
        new_seg = seg
        for m_idx in range(len(matches) - 1, -1, -1):
            m = matches[m_idx]
            flat_expl = _format_level_explanation(sc, m, seg_trait_norm, seg_norm)
            is_last_for_scale = (i == scale_last_idx.get(sid)) and (m_idx == len(matches) - 1)
            meta_bits: list[str] = []
            if flat_expl and norm_vi_key(flat_expl) not in seg_norm:
                meta_bits.append(flat_expl)
            if is_last_for_scale and range_label and norm_vi_key(range_label) not in seg_norm:
                meta_bits.append(range_label)
            if meta_bits:
                ann = f" ({'; '.join(meta_bits)})"
                new_seg = new_seg[: m.end()] + ann + new_seg[m.end() :]
        parts[i] = new_seg
    return "".join(parts)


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

    all_matches = list(_GRADE_RE.finditer(raw))
    if not all_matches:
        return raw
    match = all_matches[0]

    resolved = scale_meta if isinstance(scale_meta, dict) and scale_meta.get("levels") else match_scale_for_trait(trait_name, raw)
    if not resolved:
        return raw

    range_label = str(resolved.get("range_label") or resolved.get("standard") or "").strip()
    val_norm = norm_vi_key(raw)
    # Bảo vệ idempotent: nếu chuỗi đã gắn tên thang đo từ ontology thì trả nguyên.
    if range_label and norm_vi_key(range_label) in val_norm:
        return raw

    # Hỗ trợ câu gộp đa mệnh đề kiểu "Kháng đạo ôn cấp 1, rầy nâu cấp 3" / ";" / "và"
    if len(all_matches) >= 2:
        multi_out = _annotate_multi_grade(raw, trait_name, resolved)
        if multi_out != raw:
            return multi_out
        if range_label:
            return f"{raw} ({range_label})"
        return raw

    trait_norm = norm_vi_key(trait_name or "")
    flat_expl = _format_level_explanation(resolved, match, trait_norm, val_norm)

    outside_qual = _extract_leading_qualitative(raw, match.start(), match.end())
    already_qual = _has_qualitative_trait_only(outside_qual, trait_name, resolved)
    # Tránh nhầm từ đơn kỹ thuật như "tiêu chuẩn" hoặc phần trăm "2,6%" là đã giải nghĩa chất lượng
    if already_qual and re.search(r"\b(?:chất lượng|độ)\b", norm_vi_key(outside_qual)):
        already_qual = False

    raw_span = match.group(0).strip()
    grade_phrase = raw_span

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
        if ". " in raw or (
            (match.start() > 0 or match.end() < len(raw))
            and len(raw) > len(match.group(0)) + 20
        ):
            replacement_bits = [flat_expl]
            if range_label:
                replacement_bits.append(range_label)
            annotated_span = f"{match.group(0)} ({'; '.join(replacement_bits)})"
            return raw[:match.start()] + annotated_span + raw[match.end():]
        meta = f"{raw}; {range_label}" if range_label else raw
        return f"{flat_expl} ({meta})"
    if range_label:
        return f"{raw} ({range_label})"
    return raw

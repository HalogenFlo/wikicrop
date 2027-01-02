"""Single-pass BVTV regulatory compliance, foreign-jurisdiction guard, and output annotation."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon
from wikicrop_kg.verify.pesticide_safety_gate import (
    assess_pesticide_regulatory_status,
    detect_banned_bvtv_materials,
    detect_non_banned_bvtv_actives,
    detect_permitted_bvtv_variants,
    format_banned_bvtv_warning,
    get_banned_bvtv_metadata,
)

_LEXICON_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "vi_normalization_lexicon.json"

_LEGAL_WARN_ANY_RE = re.compile(
    r"\s*(?:[•·\-–—]\s*)?(\[Cảnh báo pháp lý:[^\]]*(?:\]\.?|$))",
    re.IGNORECASE,
)
_LEGAL_PARA_HEAD_RE = re.compile(r"^\s*\[?cảnh\s+báo\s+pháp\s+lý", re.IGNORECASE)

_DEFAULT_FOREIGN_CUES: dict[str, Any] = {
    "jurisdiction_labels": {
        "Mỹ / Hoa Kỳ": ["mỹ", "nước mỹ", "nuoc my", "ở mỹ", "o my", "tại mỹ", "tai my", "hoa kỳ", "hoa ky", "epa", "u.s. epa", "us epa", "usa"],
        "EU / Châu Âu": ["eu", "châu âu", "chau au", "liên minh châu âu", "lien minh chau au"],
        "Nhật Bản": ["nhật bản", "nhat ban", "nước nhật", "nuoc nhat"],
        "Trung Quốc": ["trung quốc", "trung quoc"],
        "Hàn Quốc": ["hàn quốc", "han quoc"],
        "Úc / Australia": ["úc", "nước úc", "nuoc uc", "ở úc", "o uc", "tại úc", "tai uc", "australia"],
        "Vương quốc Anh": ["nước anh", "nuoc anh", "vương quốc anh", "vuong quoc anh"],
        "Canada": ["canada"],
        "quốc tế / trên thế giới": ["quốc tế", "quoc te", "trên thế giới", "tren the gioi", "thế giới", "the gioi"],
    },
    "accented_only_cues": ["mỹ", "úc"],
    "vn_cues": ["việt nam", "viet nam", "ở vn", "o vn", "tại vn", "tai vn", "của vn", "cua vn", "75/2025/tt-bnnmt", "75/2025"],
    "pesticide_cues": [
        "thuốc bvtv", "thuoc bvtv", "thuốc bảo vệ thực vật", "thuoc bao ve thuc vat",
        "thuốc trừ sâu", "thuoc tru sau", "thuốc trừ bệnh", "thuoc tru benh",
        "thuốc trừ cỏ", "thuoc tru co", "thuốc diệt cỏ", "thuoc diet co",
        "thuốc diệt nấm", "thuoc diet nam", "hoạt chất", "hoat chat",
        "thuốc nông nghiệp", "thuoc nong nghiep", "pesticide", "pesticides",
    ],
    "legality_cues": [
        "bị cấm", "bi cam", "cấm", "cam su dung", "cấm sử dụng",
        "hợp pháp", "hop phap", "được phép", "duoc phep", "cho phép", "cho phep",
        "lưu hành", "luu hanh", "rút khỏi", "rut khoi", "rút đăng ký", "rut dang ky",
        "loại bỏ", "loai bo", "danh mục", "danh muc", "quy định", "quy dinh",
        "từ năm nào", "tu nam nao", "năm nào", "nam nao", "khi nào", "khi nao",
        "còn dùng", "con dung", "còn sử dụng", "con su dung", "epa",
    ],
}

_ORIGIN_PREFIX_BODY = (
    r"(?:xuất\s+xứ|xuat\s+xu|nguồn\s+gốc|nguon\s+goc|"
    r"nhập\s+(?:khẩu|nội)|nhap\s+(?:khau|noi)|lai\s+tạo|lai\s+tao|chọn\s+tạo|chon\s+tao)"
    r"(?:\s+(?:từ|tu|ở|o|tại|tai|của|cua))?"
)


@lru_cache(maxsize=1)
def _load_foreign_jurisdiction_cues() -> dict[str, Any]:
    """Load foreign_jurisdiction_cues from vi_normalization_lexicon.json with safe fallback."""
    lex: dict[str, Any] = {}
    if _LEXICON_PATH.is_file():
        try:
            loaded = json.loads(_LEXICON_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                lex = loaded
        except (OSError, json.JSONDecodeError, ValueError):
            lex = {}
    if not lex:
        try:
            loaded = load_vi_normalization_lexicon()
            if isinstance(loaded, dict):
                lex = loaded
        except (OSError, ValueError, TypeError):
            lex = {}
    cues = lex.get("foreign_jurisdiction_cues")
    if isinstance(cues, dict) and cues.get("jurisdiction_labels"):
        return cues
    return _DEFAULT_FOREIGN_CUES


def _has_word_cue(text: str, cue: str) -> bool:
    pat = re.escape(cue).replace(r"\ ", r"\s+")
    return bool(re.search(rf"(?<!\w){pat}(?!\w)", text, re.IGNORECASE))


def _mask_origin_jurisdictions(text: str, cues: Iterable[str]) -> str:
    masked = text
    for cue in sorted({str(c or "").strip().lower() for c in cues if str(c or "").strip()}, key=len, reverse=True):
        cue_pat = re.escape(cue).replace(r"\ ", r"\s+")
        masked = re.sub(
            rf"(?<!\w){_ORIGIN_PREFIX_BODY}\s+{cue_pat}(?!\w)",
            " ",
            masked,
            flags=re.IGNORECASE,
        )
    return re.sub(r"\s+", " ", masked).strip()


def detect_foreign_jurisdiction_legality(query: str) -> str | None:
    """Refuse queries asking about pesticide bans/legality in non-VN jurisdictions (e.g. US/EPA/EU/Japan)."""
    raw = unicodedata.normalize("NFC", str(query or "")).strip()
    if not raw:
        return None
    raw_low = re.sub(r"\s+", " ", raw.lower())
    qn = norm_vi_key(raw)

    cfg = _load_foreign_jurisdiction_cues()
    vn_cues = [str(c).strip().lower() for c in (cfg.get("vn_cues") or ()) if str(c).strip()]
    if any(_has_word_cue(qn, vc) for vc in vn_cues):
        return None

    j_labels = cfg.get("jurisdiction_labels") or {}
    accented_only = {str(c).strip().lower() for c in (cfg.get("accented_only_cues") or ()) if str(c).strip()}
    all_j_cues = [
        str(c).strip().lower()
        for cue_list in j_labels.values()
        for c in (cue_list or ())
        if str(c).strip()
    ]
    masked_raw = _mask_origin_jurisdictions(raw_low, all_j_cues)
    masked_qn = _mask_origin_jurisdictions(qn, all_j_cues)

    matched_label = ""
    for disp_label, cue_list in j_labels.items():
        for cue in cue_list or ():
            c_low = str(cue or "").strip().lower()
            if not c_low:
                continue
            target_text = masked_raw if c_low in accented_only else masked_qn
            if _has_word_cue(target_text, c_low):
                matched_label = str(disp_label).strip()
                break
        if matched_label:
            break
    if not matched_label:
        return None

    pesticide_cues = [str(c).strip().lower() for c in (cfg.get("pesticide_cues") or ()) if str(c).strip()]
    legality_cues = [str(c).strip().lower() for c in (cfg.get("legality_cues") or ()) if str(c).strip()]

    has_pesticide_signal = (
        any(_has_word_cue(qn, pc) for pc in pesticide_cues)
        or bool(detect_banned_bvtv_materials(summary=raw))
        or bool(detect_non_banned_bvtv_actives(raw))
        or bool(detect_permitted_bvtv_variants(raw))
    )
    if not has_pesticide_signal:
        return None

    has_legality_signal = any(
        _has_word_cue(raw_low if lc in accented_only else qn, lc)
        for lc in legality_cues
    )
    if not has_legality_signal:
        return None

    return (
        "Kho tri thức nông học WikiCrop chỉ lưu trữ quy định pháp lý về thuốc bảo vệ thực vật "
        "tại Việt Nam (theo Thông tư 75/2025/TT-BNNMT và các văn bản quy phạm của Việt Nam), "
        f"không chứa danh mục cấm hoặc quy định quản lý thuốc BVTV tại {matched_label}. "
        "Nếu bạn cần tra cứu tình trạng pháp lý của hoạt chất tại Việt Nam, vui lòng hỏi cụ thể theo quy định áp dụng tại Việt Nam."
    )


def _strip_banned_materials_from_text(text: str, banned_list: list[str]) -> str:
    """Remove banned active/brand tokens from active recommendation prose without leaving dangling commas."""
    out = text or ""
    for bm in banned_list or ():
        base = re.sub(r"\s*\(.*?\)\s*", "", str(bm)).strip()
        extras = [p.strip() for p in re.findall(r"\(([^)]+)\)", str(bm)) if p.strip()]
        for tok in [base, *extras]:
            if len(tok) < 3:
                continue
            out = re.sub(
                rf"(?<!\w){re.escape(tok)}(?:\s+\d+(?:[.,]\d+)?\s*(?:wp|wg|wsg|sc|sl|ec|ew|gr|sp|nd|df))?(?!\w)\s*,?\s*",
                "",
                out,
                flags=re.IGNORECASE,
            )
    out = re.sub(r",\s*,+", ", ", out)
    out = re.sub(r":\s*,\s*", ": ", out)
    out = re.sub(r",\s*(?=[—;.)]|$)", "", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _strip_banned_clauses_from_step(text: str) -> str:
    """Drop semicolon/comma subclauses referencing banned/withdrawn BVTV actives while keeping safe cultivation steps."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    safe_segs: list[str] = []
    for seg in re.split(r"\s*;\s*", raw):
        s = seg.strip()
        if not s:
            continue
        if not detect_banned_bvtv_materials(summary=s):
            safe_segs.append(s)
            continue
        safe_subs = [
            sub.strip()
            for sub in re.split(r"\s*,\s*", s)
            if sub.strip() and not detect_banned_bvtv_materials(summary=sub)
        ]
        if safe_subs:
            safe_segs.append(", ".join(safe_subs))
    cleaned = "; ".join(safe_segs).strip()
    cleaned = re.sub(r"\s*[,;]\s*(?=[.;)]|$)", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    return cleaned


def _canonical_active_key(label: str) -> str:
    """Return lowercase canonical active-ingredient key for deduplicating BVTV warnings."""
    nm = str(label or "").strip()
    if not nm:
        return ""
    meta = get_banned_bvtv_metadata(nm) or {}
    meta_active = str(meta.get("active_ingredient") or "").strip().lower()
    if meta_active:
        return meta_active
    base = re.sub(r"\s*\(.*?\)\s*", "", nm).strip().lower()
    return base or nm.lower()


def _consolidate_banned_labels(labels: Iterable[str]) -> list[str]:
    """Consolidate and deduplicate banned/transitional BVTV labels by canonical active key."""
    out: list[str] = []
    idx_by_key: dict[str, int] = {}
    for raw in labels:
        nm = str(raw or "").strip()
        if not nm:
            continue
        ck = _canonical_active_key(nm)
        if not ck:
            continue
        if ck in idx_by_key:
            prev_i = idx_by_key[ck]
            if "(" in nm and "(" not in out[prev_i]:
                out[prev_i] = nm
            continue
        idx_by_key[ck] = len(out)
        out.append(nm)
    return out


def sanitize_facts_for_query(
    facts: list[dict[str, Any]],
    *,
    pre_query_banned: list[str] | None = None,
    is_legality_query: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Sanitize banned BVTV recommendations for general queries or filter unrelated banned facts on legality queries."""
    if not facts:
        return [], []

    pre_banned = [str(b).strip() for b in (pre_query_banned or ()) if str(b).strip()]
    if pre_banned and is_legality_query:
        pre_ban_bases = {
            re.sub(r"\s*\(.*?\)\s*", "", b).strip().lower()
            for b in pre_banned
            if b
        }
        kept: list[dict[str, Any]] = []
        suppressed: list[str] = []
        for f in facts:
            f_bms = [str(m).strip() for m in (f.get("banned_materials") or ()) if str(m).strip()]
            if f.get("regulatory_status") == "banned_or_withdrawn_vn" and f_bms:
                if any(bb in bm.lower() for bb in pre_ban_bases for bm in f_bms):
                    kept.append(f)
                else:
                    for bm in f_bms:
                        if bm not in suppressed:
                            suppressed.append(bm)
            else:
                kept.append(f)
        return kept, suppressed

    if pre_banned or is_legality_query:
        return list(facts), []

    clean_out: list[dict[str, Any]] = []
    removed_banned: list[str] = []
    for f in facts:
        ftype = str(f.get("fact_type") or "")
        if ftype not in {"HuongDanDacTri", "BuocCanhTac"}:
            clean_out.append(f)
            continue
        raw_mats = [str(m) for m in (f.get("materials") or []) if m]
        raw_prods = [str(m) for m in (f.get("product_names") or []) if m]
        raw_ais = [str(m) for m in (f.get("active_ingredient_names") or []) if m]
        all_raw_mats = list(dict.fromkeys([*raw_mats, *raw_prods, *raw_ais]))
        raw_sum = str(f.get("summary") or "")
        detected_bms = detect_banned_bvtv_materials(materials=all_raw_mats, summary=raw_sum)
        bms = list(
            dict.fromkeys(
                [*(str(x).strip() for x in (f.get("banned_materials") or []) if str(x).strip()), *detected_bms]
            )
        )
        is_banned_f = str(f.get("regulatory_status") or "") == "banned_or_withdrawn_vn" or bool(bms)
        if not is_banned_f:
            clean_out.append(f)
            continue
        for bm in bms:
            if bm not in removed_banned:
                removed_banned.append(bm)
        kept_mats = [m for m in raw_mats if not detect_banned_bvtv_materials(materials=[m])]
        kept_prods = [m for m in raw_prods if not detect_banned_bvtv_materials(materials=[m])]
        kept_ais = [m for m in raw_ais if not detect_banned_bvtv_materials(materials=[m])]
        if ftype == "BuocCanhTac":
            cleaned_sum = _strip_banned_clauses_from_step(raw_sum)
            if len(cleaned_sum) >= 12 and not detect_banned_bvtv_materials(summary=cleaned_sum):
                f_copy = dict(f)
                f_copy["materials"] = kept_mats
                f_copy["product_names"] = kept_prods
                f_copy["active_ingredient_names"] = kept_ais
                f_copy["banned_materials"] = []
                f_copy["regulatory_status"] = "standard"
                f_copy["summary"] = cleaned_sum
                f_copy["evidence"] = []
                clean_out.append(f_copy)
            continue
        if (kept_mats or kept_prods or kept_ais) and (
            len(kept_mats) < len(raw_mats) or len(kept_prods) < len(raw_prods) or len(kept_ais) < len(raw_ais)
        ):
            f_copy = dict(f)
            f_copy["materials"] = kept_mats
            f_copy["product_names"] = kept_prods
            f_copy["active_ingredient_names"] = kept_ais
            f_copy["banned_materials"] = []
            f_copy["regulatory_status"] = "standard"
            f_copy["summary"] = _strip_banned_materials_from_text(raw_sum, bms)
            f_copy["dosage_text"] = ""
            f_copy["evidence"] = []
            clean_out.append(f_copy)
            continue
    return clean_out, removed_banned


def _extract_fact_banned_entries(facts: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Index banned facts and their material/text tokens for precise key_specs matching."""
    entries: list[dict[str, Any]] = []
    for f in facts or ():
        if not isinstance(f, dict):
            continue
        reg = assess_pesticide_regulatory_status(f)
        bms = _consolidate_banned_labels(
            [*(str(x).strip() for x in (f.get("banned_materials") or ()) if str(x).strip()), *reg.get("banned_materials", ())]
        )
        if not bms and str(f.get("regulatory_status") or "") != "banned_or_withdrawn_vn":
            continue
        mat_tokens: list[str] = []
        for k in ("materials", "product_names", "active_ingredient_names", "linked_products", "active_ingredients"):
            vals = f.get(k) or ()
            if isinstance(vals, (list, tuple)):
                for item in vals:
                    s = norm_vi_key(str(item or ""))
                    if len(s) >= 3 and s not in mat_tokens:
                        mat_tokens.append(s)
        if f.get("material_name"):
            mn = norm_vi_key(str(f["material_name"]))
            if len(mn) >= 3 and mn not in mat_tokens:
                mat_tokens.append(mn)
        entries.append({
            "banned": bms,
            "mat_tokens": mat_tokens,
            "subject_n": norm_vi_key(str(f.get("subject_name") or "")),
            "fact_type": str(f.get("fact_type") or ""),
            "summary_n": norm_vi_key(str(f.get("summary") or "")),
            "dosage_n": norm_vi_key(str(f.get("dosage_text") or "")),
        })
    return entries


def _match_banned_from_facts(
    subj: str,
    lbl: str,
    val_core: str,
    fact_entries: list[dict[str, Any]],
) -> list[str]:
    if not fact_entries:
        return []
    row_blob_n = norm_vi_key(f"{subj} {lbl} {val_core}")
    subj_n = norm_vi_key(subj)
    val_n = norm_vi_key(val_core)
    matched: list[str] = []
    for ent in fact_entries:
        if any(_has_word_cue(row_blob_n, mt) for mt in ent["mat_tokens"]):
            matched.extend(ent["banned"])
            continue
        if (
            ent["fact_type"] in {"HuongDanDacTri", "BuocCanhTac"}
            and ent["subject_n"]
            and subj_n
            and (ent["subject_n"] in subj_n or subj_n in ent["subject_n"])
        ):
            sum_n = ent["summary_n"]
            dos_n = ent["dosage_n"]
            if (len(sum_n) >= 20 and sum_n in val_n) or (len(dos_n) >= 12 and dos_n in val_n):
                matched.extend(ent["banned"])
    return matched


def annotate_key_specs_with_bvtv_warnings(
    key_specs: list[dict[str, Any]],
    *,
    facts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Ensure every banned/transitional key_spec row carries one inline '[Cảnh báo pháp lý: ...]' and deduplicate rows."""
    if not key_specs:
        return []
    fact_entries = _extract_fact_banned_entries(facts)
    out: list[dict[str, Any]] = []
    seen_rows: set[tuple[str, str, str]] = set()

    for sp in key_specs:
        if not isinstance(sp, dict):
            continue
        subj = str(sp.get("subject") or "").strip()
        lbl = str(sp.get("label") or "").strip()
        val = str(sp.get("value") or "").strip()

        raw_warns = _LEGAL_WARN_ANY_RE.findall(val)
        val_core = _LEGAL_WARN_ANY_RE.sub("", val).strip(" .;—-–") if raw_warns else val

        row_direct_banned = detect_banned_bvtv_materials(summary=f"{subj} {lbl} {val_core}")
        row_fact_banned = _match_banned_from_facts(subj, lbl, val_core, fact_entries)
        row_banned = _consolidate_banned_labels([*row_direct_banned, *row_fact_banned])

        dedup_existing_warns: list[str] = []
        seen_w_norm: set[str] = set()
        for w in raw_warns:
            w_clean = w.strip().rstrip(".")
            if not w_clean.endswith("]"):
                w_clean = f"{w_clean}]"
            w_key = norm_vi_key(w_clean)
            if w_key not in seen_w_norm:
                seen_w_norm.add(w_key)
                dedup_existing_warns.append(w_clean)

        if row_banned:
            canon_warn = format_banned_bvtv_warning({
                "regulatory_status": "banned_or_withdrawn_vn",
                "banned_materials": row_banned,
            })
            if len(dedup_existing_warns) == 1:
                existing_low = dedup_existing_warns[0].lower()
                missing_active = any(
                    _canonical_active_key(bm) and _canonical_active_key(bm) not in existing_low
                    for bm in row_banned
                )
                chosen_warn = canon_warn if (missing_active and canon_warn) else dedup_existing_warns[0]
            else:
                chosen_warn = canon_warn or (dedup_existing_warns[0] if dedup_existing_warns else "")
            new_val = f"{val_core} — {chosen_warn}".strip(" —") if (val_core and chosen_warn) else (chosen_warn or val_core)
        elif dedup_existing_warns:
            warn_str = " ".join(dedup_existing_warns)
            new_val = f"{val_core} — {warn_str}".strip(" —") if val_core else warn_str
        else:
            new_val = val

        sig = (subj, lbl, new_val)
        if sig in seen_rows:
            continue
        seen_rows.add(sig)
        row_copy = dict(sp)
        row_copy["subject"] = subj
        row_copy["label"] = lbl
        row_copy["value"] = new_val
        out.append(row_copy)
    return out


def _strip_legal_banners(items: list[str]) -> list[str]:
    cleaned: list[str] = []
    for raw in items or ():
        s = str(raw or "").strip()
        if not s or _LEGAL_PARA_HEAD_RE.match(s):
            continue
        s_clean = _LEGAL_WARN_ANY_RE.sub(" ", s)
        s_clean = re.sub(r"\s{2,}", " ", s_clean).strip()
        if s_clean:
            cleaned.append(s_clean)
    return cleaned


def apply_bvtv_output_compliance(
    query: str,
    summary_paragraphs: list[str],
    answer_points: list[str],
    key_specs: list[dict[str, Any]],
    *,
    facts: list[dict[str, Any]] | None = None,
    query_banned: list[str] | None = None,
    multihop_banned: list[str] | None = None,
    suppressed_banned: list[str] | None = None,
) -> dict[str, Any]:
    """Consolidate BVTV compliance across prose, points, and key_specs with canonical-active deduplication."""
    annotated_specs = annotate_key_specs_with_bvtv_warnings(key_specs, facts=facts)
    non_warning_paras = _strip_legal_banners(summary_paragraphs)
    non_warning_points = _strip_legal_banners(answer_points)

    q_banned = (
        [str(x).strip() for x in query_banned if str(x).strip()]
        if query_banned is not None
        else detect_banned_bvtv_materials(summary=query or "")
    )
    mh_banned = [str(x).strip() for x in (multihop_banned or ()) if str(x).strip()]

    prose_blob = " ".join(non_warning_paras)
    specs_blob = " ".join(
        f"{sp.get('subject', '')} {sp.get('label', '')} {sp.get('value', '')}"
        for sp in annotated_specs
    )
    rendered_prose_banned = detect_banned_bvtv_materials(summary=prose_blob)
    rendered_specs_banned = detect_banned_bvtv_materials(summary=specs_blob)

    # Check fact-level banned labels ONLY if their materials or banned names actually appear in rendered output.
    rendered_fact_banned: list[str] = []
    rendered_blob_n = norm_vi_key(f"{prose_blob} {specs_blob}")
    for ent in _extract_fact_banned_entries(facts):
        if any(_has_word_cue(rendered_blob_n, mt) for mt in ent["mat_tokens"]):
            rendered_fact_banned.extend(ent["banned"])

    active_suppressed: list[str] = []
    if suppressed_banned:
        for sb in suppressed_banned:
            s_clean = str(sb or "").strip()
            if not s_clean:
                continue
            base_s = norm_vi_key(re.sub(r"\s*\(.*?\)\s*", "", s_clean))
            if (not non_warning_paras and not annotated_specs) or (
                len(base_s) >= 3 and _has_word_cue(rendered_blob_n, base_s)
            ):
                active_suppressed.append(s_clean)

    consolidated_banned = _consolidate_banned_labels([
        *q_banned,
        *mh_banned,
        *rendered_prose_banned,
        *rendered_specs_banned,
        *rendered_fact_banned,
        *active_suppressed,
    ])

    if not consolidated_banned:
        return {
            "summary_paragraphs": non_warning_paras,
            "answer_points": non_warning_points,
            "key_specs": annotated_specs,
            "banned_warnings": [],
        }

    cons_warn = format_banned_bvtv_warning({
        "regulatory_status": "banned_or_withdrawn_vn",
        "banned_materials": consolidated_banned,
    })
    if not cons_warn:
        return {
            "summary_paragraphs": non_warning_paras,
            "answer_points": non_warning_points,
            "key_specs": annotated_specs,
            "banned_warnings": [],
        }

    if q_banned:
        out_summary = [cons_warn, *non_warning_paras]
        out_points = [cons_warn, *non_warning_points]
    else:
        out_summary = [*non_warning_paras, cons_warn]
        out_points = [*non_warning_points, cons_warn]

    return {
        "summary_paragraphs": out_summary,
        "answer_points": out_points,
        "key_specs": annotated_specs,
        "banned_warnings": [cons_warn],
    }

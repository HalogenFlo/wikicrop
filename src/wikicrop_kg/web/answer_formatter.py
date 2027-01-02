"""Định dạng câu trả lời Web thân thiện: đoạn văn tự nhiên, khử lặp, lọc nhiễu cây cha và bảng thông số chính."""

from __future__ import annotations

import logging
import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi
from wikicrop_kg.graph.entity_linker_v712 import (
    _FUZZY_STOPWORDS,
    damerau_levenshtein,
    fold_text,
    fuzzy_match_single_word_entity,
    match_unaccented_window,
)
from wikicrop_kg.graph.graphrag_index import (
    _content_tokens,
    _detect_phase_intents,
    mask_vi_compound_homonyms,
)
from wikicrop_kg.graph.neo4j_loader_v60 import infer_taxon_rank
from wikicrop_kg.graph.semantic_router import load_router_config
from wikicrop_kg.graph.synthesizer import (
    _extract_query_pest_phrases,
    _split_complete_sentences,
    _trim_at_word_boundary,
)
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
)
from wikicrop_kg.web.bvtv_compliance import apply_bvtv_output_compliance
from wikicrop_kg.web.scale_explainer import annotate_agronomic_scale

logger = logging.getLogger(__name__)

_DANGLING_ANAPHORA_RE = re.compile(
    r"^(?:kỹ thuật này|phương pháp này|cách này|cách làm này|biện pháp này|quy trình này|điều này)\b",
    re.IGNORECASE,
)
# F-10: standalone demonstrative/negation table comments (e.g. "Không phải một giống riêng.") without an explicit entity subject
_DANGLING_NEG_FRAGMENT_RE = re.compile(
    r"^(?:không\s+phải|chưa\s+phải|đây\s+không\s+phải|chỉ\s+là)\b",
    re.IGNORECASE,
)

_VI_LEXICON = load_vi_normalization_lexicon()
_ROUTER_HINTS = load_router_config().get("query_hint_groups") or {}
_REC_HINTS = _ROUTER_HINTS.get("rec_trait_hints") or {}

_REL_LABELS_VI: dict[str, str] = {
    str(k): str(v) for k, v in (_VI_LEXICON.get("relation_labels_vi") or {}).items()
}
_REL_TOKEN_RE = re.compile(r"\b(" + "|".join(_REL_LABELS_VI) + r")\b") if _REL_LABELS_VI else re.compile(r"(?!)")
_HUMANIZED_REL_RE = (
    re.compile(r"\b(?:" + "|".join(re.escape(v) for v in dict.fromkeys(_REL_LABELS_VI.values())) + r")\b")
    if _REL_LABELS_VI
    else re.compile(r"(?!)")
)
_TRAILING_COLON_RE = re.compile(r"^[^:]+:\s*$")
_PLACEHOLDER_VAL_RE = re.compile(
    r"^(?:[^:]+:\s*)?(?:Chưa rõ|Chưa xác định(?:,\s*cần bổ sung nguồn\.?)?)\s*\.?$",
    re.IGNORECASE,
)
_TABLE_FIELD_RE = re.compile(
    r"^(?:STT|Tên giống(?:\s+lúa)?|Thời gian sinh trưởng|Chiều cao cây|Năng suất|Kháng sâu bệnh|Chống chịu[^\:]*|Đặc tính[^\:]*|Lịch thời vụ[^\:]*|Nguồn gốc|Xuất xứ|Tác giả|Đơn vị|Phẩm chất|Ghi chú)\s*:",
    re.IGNORECASE,
)
_VARIETY_ROW_START_RE = re.compile(
    r"^(?:[^:]{2,45}:\s*)?(Tên giống(?:\s+lúa)?\s*:.+)$",
    re.IGNORECASE,
)
_ORIGIN_TAX_QUERY_HINTS: tuple[str, ...] = tuple(str(x) for x in (_ROUTER_HINTS.get("origin_tax") or ()))
_TAXONOMY_ONLY_HINTS: tuple[str, ...] = tuple(str(x) for x in (_ROUTER_HINTS.get("taxonomy_only") or ()))
_ORIGIN_AUTHOR_HINTS: tuple[str, ...] = tuple(str(x) for x in (_ROUTER_HINTS.get("origin_author") or ()))
_CROSS_CROP_REL_HINTS: tuple[str, ...] = tuple(str(x) for x in (_ROUTER_HINTS.get("cross_crop_rel") or ()))
_CULTIVATION_OR_TRAIT_HINTS: tuple[str, ...] = tuple(str(x) for x in (_ROUTER_HINTS.get("cultivation_or_trait") or ()))
_NON_TAXONOMY_ASPECT_HINTS: tuple[str, ...] = tuple(str(x) for x in (_ROUTER_HINTS.get("non_taxonomy_aspect") or ()))
_NON_PEST_TRAIT_HINTS: tuple[str, ...] = tuple(str(x) for x in (_ROUTER_HINTS.get("non_pest_trait") or ()))
_RAW_INFOBOX_META_RE = re.compile(
    r"^(?:TenGiong|TenCayTrong|TenLoai|CacLoai|XuatXu|NguonGoc|TacGia|Ho|Bo|Chi|STT|MaGiong)\s*:",
    re.IGNORECASE,
)
_RENDERED_INFOBOX_SENT_RE = re.compile(
    r"^Cây\s+trồng\s+[^;]{1,80};\s*(?:Giới|Bộ|Họ|Chi|Loài|Giống)\s+",
    re.IGNORECASE,
)
_RAW_INFOBOX_TAIL_RE = re.compile(
    r"\s*(?:TenGiong|TenCayTrong|TenLoai|CacLoai|XuatXu|NguonGoc|TacGia)\s*:\s*[^.;|]{1,60}\.?\s*$",
    re.IGNORECASE,
)
_ORPHAN_DISEASE_SENT_RE = re.compile(
    r"^(?:Bệnh|Sâu|Rầy|Rệp)\s+(?:do\s+(?:vi\s+khuẩn|nấm|vi\s*rút|virus)|gây\s+hại\s+(?:trên|mạnh|nặng)|này|đó)\b",
    re.IGNORECASE,
)
_ORPHAN_PEST_BIO_RE = re.compile(
    r"^(?:một\s+con\s+(?:cái|đực|trưởng\s+thành)|con\s+(?:cái|đực|trưởng\s+thành|non)|ấu\s+trùng|sâu\s+non|nhộng|bướm\s+(?:cái|đực)|rầy\s+(?:non|cám|trưởng\s+thành)|trứng\s+(?:của\s+chúng|nở))\b",
    re.IGNORECASE,
)
_OCR_HEADING_PREFIX_RE = re.compile(
    r"^\s*\d{1,3}\s+(?=(?:Kỹ\s+thuật\s+trồng|Quy\s+trình|Đặc\s+điểm|Chăm\s+sóc|Phòng\s+trừ|Hướng\s+dẫn|Chương\s+|Mục\s+))",
    re.IGNORECASE,
)
_LEGAL_WARN_ANY_RE = re.compile(r"\s*(?:—\s*)?(\[Cảnh báo pháp lý:[^\]]*(?:\]|$))")


@lru_cache(maxsize=1)
def _get_distinct_kg_crop_names() -> frozenset[str]:
    """Load distinct normalized `CayTrong` names from the KG index to prevent compound-crop prefix collisions."""
    import json
    from pathlib import Path

    ent_path = Path(__file__).resolve().parents[3] / "data" / "graphrag_index_v60" / "entities.jsonl"
    names: set[str] = set()
    if ent_path.is_file():
        for line in ent_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except (ValueError, TypeError) as exc:
                logger.warning("Skipping malformed entity JSONL row in %s: %s", ent_path, exc)
                continue
            lbl = str(rec.get("sub_label") or rec.get("label") or "")
            if lbl != "CayTrong":
                continue
            for cand in [rec.get("ten"), *(rec.get("cach_goi") or []), *(rec.get("aliases") or [])]:
                nv = norm_vi_key(str(cand or ""))
                if nv:
                    names.add(nv)
    return frozenset(names)


def _is_crop_key(key: str) -> bool:
    return str(key or "").startswith(("crop:", "caytrong:"))


def _is_variety_key(key: str) -> bool:
    return str(key or "").startswith(("variety:", "giongcay:"))


def _is_plantae_key(key: str) -> bool:
    return str(key or "").strip().lower() in {"taxon:plantae", "phanloaisinhhoc:plantae"}
_LEXICON_ALL = load_vi_normalization_lexicon()
_UMBRELLA_TERMS = _LEXICON_ALL.get("generic_umbrella_terms") or {}
_ANSWER_QUALITY_CUES = _LEXICON_ALL.get("answer_quality_cues") or {}
_REC_QUALITY_HINTS: tuple[str, ...] = tuple(str(x) for x in (_REC_HINTS.get("pham_chat_cam_quan") or ()))
_REC_YIELD_HINTS: tuple[str, ...] = tuple(str(x) for x in (_REC_HINTS.get("nang_suat") or ()))
_REC_DURATION_HINTS: tuple[str, ...] = tuple(str(x) for x in (_REC_HINTS.get("thoi_gian_sinh_truong") or ()))
_REC_ABIOTIC_HINTS: tuple[str, ...] = tuple(str(x) for x in (_REC_HINTS.get("chong_chiu_moi_truong") or ()))
_REC_RESIST_HINTS: tuple[str, ...] = tuple(str(x) for x in (_REC_HINTS.get("khang_sau_benh") or ()))
_NON_EATING_SENSORY_TRAITS: tuple[str, ...] = tuple(
    str(x)
    for x in (
        _ANSWER_QUALITY_CUES.get("non_eating_sensory_traits")
        or _ROUTER_HINTS.get("non_eating_sensory_traits")
        or ()
    )
)
_NEGATIVE_RESIST_TERMS: tuple[str, ...] = tuple(
    norm_vi_key(str(x)) for x in (_ANSWER_QUALITY_CUES.get("negative_resistance_terms") or ()) if str(x).strip()
)
_PURE_ABIOTIC_TERMS: tuple[str, ...] = tuple(
    norm_vi_key(str(x)) for x in (_ANSWER_QUALITY_CUES.get("pure_abiotic_terms") or ()) if str(x).strip()
)


def _is_negative_resistance_val(text: str) -> bool:
    vn = norm_vi_key(text or "")
    for term in _NEGATIVE_RESIST_TERMS:
        if term == "yếu":
            if re.search(r"(?<!chủ\s)(?<!\w)yếu(?!\w)", vn):
                return True
        elif term in vn:
            return True
    return False


def _is_pure_abiotic_val(text: str) -> bool:
    vn = norm_vi_key(text or "")
    return any(term in vn for term in _PURE_ABIOTIC_TERMS)


_BOILERPLATE_SENT_RE = re.compile(
    r"^(?:Trên đây là tổng hợp|Tham khảo cách\s+.*\s+sau đây\s*:?\.?$)",
    re.IGNORECASE,
)


def detect_variety_recommendation_traits(
    query: str,
    entities: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Nhận diện câu hỏi gợi ý/liệt kê giống theo cây trồng và nhóm tính trạng mong muốn qua Semantic Router."""
    from wikicrop_kg.graph.semantic_router import (
        classify_query_intents_semantic,
        detect_recommendation_traits_semantic,
    )

    qn = norm_vi_key(query or "")
    if not qn:
        return []
    intents = classify_query_intents_semantic(query, entities=entities)
    if "pesticide_treatment" in intents and any(
        w in qn for w in ("phòng trừ", "đặc trị", "thuốc", "hoạt chất", "phun", "bvtv")
    ):
        return []
    if not ({"variety_list", "comparison"} & intents):
        return []
    families = list(detect_recommendation_traits_semantic(query, entities=entities))
    pest_terms = _extract_pest_focus(query, entities or [])
    if pest_terms and "khang_sau_benh" not in families:
        families.append("khang_sau_benh")
    return families
_URL_OR_HEADING_RE = re.compile(
    r"(?:https?://|www\.|^\s*#{1,6}\s|^\s*=+.*=+\s*$)",
    re.IGNORECASE,
)
_VARIETY_CODE_TOKEN_RE = re.compile(r"\b(?:[a-z]{1,5}\d{1,4}[a-z0-9-]*|\d{1,4}[a-z]{1,4})\b")
_GENERIC_CODE_IGNORE = frozenset(str(x) for x in (_UMBRELLA_TERMS.get("generic_code_ignore") or ()))
_STRUCTURED_FACT_RE = re.compile(r"^([^:]{2,70}):\s+(.+)$")
_SYNTH_PEST_LINE_RE = re.compile(r"^.+?\bphòng\s+trừ\b.+\bbằng\b", re.IGNORECASE)
_PHASE_LABELS_VI: dict[str, str] = {
    str(k): str(v) for k, v in (_LEXICON_ALL.get("phase_labels_vi") or {}).items()
}


_GENERIC_PEST_FOCUS_TERMS = frozenset(str(x) for x in (_UMBRELLA_TERMS.get("generic_pest_focus_terms") or ()))


from functools import lru_cache


@lru_cache(maxsize=1)
def _load_kg_pest_surfaces() -> tuple[str, ...]:
    """Load canonical & alias pest names dynamically from the local KG index (zero hardcoded disease whitelist)."""
    import json
    from pathlib import Path

    from wikicrop_kg.config import settings

    surfaces: set[str] = set()
    for dname in ("graphrag_index_v60", "graphrag_index_v57", "graphrag_index_v56"):
        ep = Path(settings.data_dir) / dname / "entities.jsonl"
        if not ep.is_file():
            continue
        try:
            with ep.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    lbl = str(obj.get("sub_label") or obj.get("label") or "")
                    if lbl != "SauBenh" and not str(obj.get("entity_key") or "").startswith("saubenh:"):
                        continue
                    for nm in [str(obj.get("ten") or ""), *(obj.get("aliases") or []), *(obj.get("cach_goi") or [])]:
                        nmn = norm_vi_key(str(nm or ""))
                        if len(nmn) >= 4 and nmn not in _GENERIC_PEST_FOCUS_TERMS:
                            surfaces.add(nmn)
                            bare = re.sub(r"^(?:bệnh|nấm)\s+", "", nmn).strip()
                            if len(bare) >= 4 and bare not in _GENERIC_PEST_FOCUS_TERMS:
                                surfaces.add(bare)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Could not load pest entity surfaces from %s: %s", ep, exc)
        if surfaces:
            break
    return tuple(sorted(surfaces, key=lambda s: (-len(s), s)))


def _extract_pest_focus(query: str, entities: list[dict[str, Any]]) -> set[str]:
    """Trích xuất tên sâu bệnh trọng tâm trực tiếp từ cụm ngữ pháp câu hỏi, thực thể :SauBenh đã khớp và từ điển KG động."""
    qn = norm_vi_key(query or "")
    _trail_stop_re = re.compile(
        r"\s+(?:như|là|có|gì|nào|không|thế|sao|trên|ở|tại|cho|của|và|hay|hoặc|bằng|để|khi)\b.*$"
    )
    focus: set[str] = set()
    for raw_p in _extract_query_pest_phrases(query):
        p = _trail_stop_re.sub("", norm_vi_key(raw_p)).strip()
        if len(p) >= 2 and p not in _GENERIC_PEST_FOCUS_TERMS:
            focus.add(p)
    if any(k in qn for k in ("bệnh", "sâu", "rầy", "phòng trừ", "thuốc", "phun")):
        for term in _load_kg_pest_surfaces():
            if len(term.split()) >= 2 and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", qn):
                focus.add(term)
    replaced_raw_typos: set[str] = set()
    for e in entities:
        lbl = str(e.get("label") or "")
        if lbl != "SauBenh" and not str(e.get("entity_key") or "").startswith("saubenh:"):
            continue
        exact_hit = False
        for nm in [str(e.get("ten") or e.get("ten_chinh") or ""), *(e.get("cach_goi") or [])]:
            nmn = norm_vi_key(str(nm or ""))
            if len(nmn) >= 3 and nmn not in _GENERIC_PEST_FOCUS_TERMS and re.search(rf"(?<!\w){re.escape(nmn)}(?!\w)", qn):
                focus.add(nmn)
                exact_hit = True
                stripped = re.sub(r"^(?:bệnh|nấm)\s+", "", nmn).strip()
                if len(stripped) >= 3 and stripped not in _GENERIC_PEST_FOCUS_TERMS:
                    focus.add(stripped)
        if not exact_hit:
            matched_raw_win = ""
            canon_hit = ""
            for nm in [str(e.get("ten") or e.get("ten_chinh") or ""), *(e.get("cach_goi") or [])]:
                nmn = norm_vi_key(str(nm or ""))
                if len(nmn) < 3 or nmn in _GENERIC_PEST_FOCUS_TERMS:
                    continue
                mu = match_unaccented_window(nmn, qn)
                if mu is not None:
                    matched_raw_win = qn[mu[0]:mu[1]]
                    canon_hit = nmn
                    break
            if not canon_hit:
                fz = fuzzy_match_entity_in_query(query, e) or fuzzy_match_single_word_entity(query, e)
                if fz is not None:
                    matched_raw_win = norm_vi_key(fz[0])
                    canon_hit = norm_vi_key(fz[2])
            if canon_hit and canon_hit not in _GENERIC_PEST_FOCUS_TERMS:
                focus.add(canon_hit)
                stripped_c = re.sub(r"^(?:bệnh|nấm)\s+", "", canon_hit).strip()
                if len(stripped_c) >= 3 and stripped_c not in _GENERIC_PEST_FOCUS_TERMS:
                    focus.add(stripped_c)
                if matched_raw_win and matched_raw_win != canon_hit:
                    replaced_raw_typos.add(matched_raw_win)
                    raw_stripped = re.sub(r"^(?:bệnh|nấm)\s+", "", matched_raw_win).strip()
                    if len(raw_stripped) >= 2:
                        replaced_raw_typos.add(raw_stripped)
    if replaced_raw_typos:
        focus = {
            p for p in focus
            if p not in replaced_raw_typos
            and re.sub(r"^(?:bệnh|nấm)\s+", "", p).strip() not in replaced_raw_typos
        }
    # Remove bare non-arthropod tail substrings subsumed by an arthropod pest phrase (e.g. "phấn trắng" under "bọ phấn trắng")
    _arthro_head_re = re.compile(r"^(?:bọ|rầy|rệp|sâu|nhện|ruồi|đuông|mọt|sùng|dế|bướm|ngài)\b")
    arthro_phrases = [p for p in focus if _arthro_head_re.match(p)]
    if arthro_phrases:
        focus = {
            p for p in focus
            if _arthro_head_re.match(p)
            or not any(ap != p and ap.endswith(f" {p}") for ap in arthro_phrases)
        }
    return focus


_ASKED_PEST_STOP_RE = re.compile(
    r"(?<!\w)(?:trên|ở|tại|của|cho|với|và|hay|hoặc|là|có|bị|do|từ|khi|nên|cần|dùng|phun|xịt|trị|trừ|phòng|như|không|gây|hại|cây|giống|gì|nào|thuốc|cách)(?!\w)",
    re.IGNORECASE,
)

_ASKED_PEST_ASPECT_TAIL_RE = re.compile(
    r"\b(?:triệu\s+chứng|dấu\s+hiệu|biểu\s+hiện|nguyên\s+nhân|cơ\s+chế|tác\s+nhân|tác\s+hại|"
    r"biện\s+pháp|vòng\s+đời|đặc\s+điểm|thế\s+nào|ra\s+sao|bao\s+nhiêu|khi\s+nào|ở\s+đâu|tại\s+sao|vì\s+sao)\b",
    re.IGNORECASE,
)


def _extract_asked_pest_phrase(
    q_norm: str,
    matched_pest: str,
    crop_surfaces: set[str] | None = None,
) -> tuple[str, list[str]]:
    """Trích cụm tên sâu/bệnh liên tục kiểu 'bệnh/sâu ...' quanh `matched_pest` trong câu hỏi cùng các từ phân biệt."""
    qn = norm_vi_key(q_norm or "")
    mp = norm_vi_key(matched_pest or "")
    mp_core = re.sub(r"^(?:bệnh|sâu)\s+", "", mp).strip()
    if not qn or len(mp_core) < 2:
        return "", []
    m_mp = re.search(rf"(?<!\w){re.escape(mp_core)}(?!\w)", qn)
    if not m_mp:
        return "", []
    prefix_slice = qn[: m_mp.start()]
    markers = list(re.finditer(r"(?<!\w)(?:bệnh|sâu)\s+", prefix_slice))
    if not markers:
        return "", []
    head_start = markers[-1].start()
    between = prefix_slice[markers[-1].end() :]
    if between and (
        re.search(r"[,.;:!?()\[\]/—–\-]", between)
        or _ASKED_PEST_STOP_RE.search(between)
        or len(between.split()) > 2
    ):
        return "", []

    tail_raw = qn[m_mp.end() :]
    tail_raw = re.split(r"[,.;:!?()\[\]/—–\-]", tail_raw, maxsplit=1)[0]
    tail_raw = _ASKED_PEST_ASPECT_TAIL_RE.split(tail_raw, maxsplit=1)[0]
    tail_words: list[str] = []
    crop_set = {norm_vi_key(c) for c in (crop_surfaces or ()) if norm_vi_key(c)}
    for tok in tail_raw.split()[:4]:
        if _ASKED_PEST_STOP_RE.fullmatch(tok):
            break
        if tok in crop_set:
            break
        tail_words.append(tok)
    tail_str = " ".join(tail_words)
    if crop_set and tail_str:
        for cs in sorted(crop_set, key=len, reverse=True):
            m_cs = re.search(rf"(?<!\w){re.escape(cs)}(?!\w)", tail_str)
            if m_cs:
                tail_str = tail_str[: m_cs.start()].strip()
                break
    full_phrase = re.sub(r"\s+", " ", f"{qn[head_start:m_mp.end()]} {tail_str}").strip()
    mp_toks = set(mp_core.split()) | {"bệnh", "sâu"}
    extra_mods = [t for t in full_phrase.split() if len(t) >= 2 and t not in mp_toks]
    if not extra_mods:
        return "", []
    return full_phrase, list(dict.fromkeys(extra_mods))


def _matches_pest_focus(text: str, pest_focus: set[str]) -> bool:
    if not pest_focus:
        return True
    tn = norm_vi_key(text or "")
    return any(re.search(rf"(?<!\w){re.escape(pf)}(?!\w)", tn) for pf in pest_focus)


def humanize_relation_text(text: str) -> str:
    """Chuyển tên cạnh Neo4j dạng IN_HOA thành cụm tiếng Việt tự nhiên."""
    raw = text or ""
    if re.match(r"^(?:Bệnh|Sâu|Rầy|Rệp|Bọ|Nấm)\s+.+?\bCO_NGUON_GOC_TU\b", raw, re.IGNORECASE):
        raw = re.sub(r"\bCO_NGUON_GOC_TU\b", "do tác nhân gây bệnh", raw, count=1)
    return _REL_TOKEN_RE.sub(lambda m: _REL_LABELS_VI[m.group(1)], raw).strip()


def humanize_relationship_line(rel: dict[str, Any]) -> str:
    """Định dạng 1 cạnh quan hệ Neo4j/Index thành câu tiếng Việt đúng ngữ cảnh."""
    rt = str(rel.get("rel_type") or "").strip()
    sn = str(rel.get("src_name") or "").strip()
    dn = str(rel.get("dst_name") or "").strip()
    sl = str(rel.get("src_label") or "").strip()
    sk = str(rel.get("src_key") or "").strip()
    if rt == "CO_NGUON_GOC_TU" and (sl == "SauBenh" or sk.startswith("saubenh:")):
        verb = "do tác nhân gây bệnh"
    else:
        verb = _REL_LABELS_VI.get(rt, rt.lower().replace("_", " "))
    return f"{sn} {verb} {dn}".strip()


def split_answer_points(answer: str) -> list[str]:
    """Tách câu trả lời dạng nối `|`, gom dòng bảng Wikipedia và làm sạch nhãn quan hệ."""
    raw_parts = [p.strip() for p in (answer or "").split(" | ") if p.strip()]
    points: list[str] = []
    table_buf: list[str] = []

    def _flush_table() -> None:
        if not table_buf:
            return
        cleaned = [
            item
            for item in table_buf
            if not re.match(r"^STT\s*:\s*\d+$", item, re.IGNORECASE)
            and not _PLACEHOLDER_VAL_RE.match(item)
        ]
        if cleaned:
            points.append(" — ".join(cleaned))
        table_buf.clear()

    for part in raw_parts:
        if _TRAILING_COLON_RE.match(part) or _RAW_INFOBOX_META_RE.match(part):
            continue
        if re.match(r"^STT\s*:\s*\d+$", part, re.IGNORECASE):
            _flush_table()
            table_buf.append(part)
            continue
        m_var_row = _VARIETY_ROW_START_RE.match(part) if not table_buf else None
        if m_var_row:
            _flush_table()
            table_buf.append(m_var_row.group(1).strip())
            continue
        if table_buf and _TABLE_FIELD_RE.match(part):
            table_buf.append(part)
            continue
        _flush_table()
        if not _PLACEHOLDER_VAL_RE.match(part):
            points.append(humanize_relation_text(part))

    _flush_table()
    if points:
        return points
    fallback = humanize_relation_text((answer or "").strip())
    return [fallback] if (fallback and not _TRAILING_COLON_RE.match(fallback)) else []


def _token_overlap_ratio(a: str, b: str) -> float:
    ta = set(_content_tokens(a))
    tb = set(_content_tokens(b))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    return inter / min(len(ta), len(tb))


def _ensure_period(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if not s:
        return ""
    if s[-1] not in ".!?]":
        return f"{s}."
    return s


def _clean_prose_sentence(text: str) -> str:
    """Làm sạch câu văn trả lời: bỏ URL, tiêu đề markdown, metadata infobox thô, câu hỏi vọng lại và mảnh cụt."""
    s = humanize_relation_text(re.sub(r"\s+", " ", (text or "")).strip())
    if not s:
        return ""
    s = re.sub(r"([–—\-])\s+từ\s+(?=\d)", r"\1 ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?i)(?<!\w)tấn\s+trên\s+(?:hecta|héc-?ta|ha)\s*,?\s*tấn/ha(?!\w)", "tấn/ha", s)
    if _URL_OR_HEADING_RE.search(s):
        return ""
    s = re.sub(r"^[\*\+\-•]+\s+", "", s).strip()
    if _RAW_INFOBOX_META_RE.match(s) or _RENDERED_INFOBOX_SENT_RE.match(s):
        return ""
    s = _RAW_INFOBOX_TAIL_RE.sub("", s).strip()
    if _ORPHAN_DISEASE_SENT_RE.match(s):
        return ""
    if _ORPHAN_PEST_BIO_RE.match(s):
        return ""
    s = _OCR_HEADING_PREFIX_RE.sub("", s).strip()
    if not s or _is_broken_fragment(s):
        return ""
    if s.endswith("?") or len(s.split()) < 5:
        return ""
    if re.match(r"^\d+\s+[^\W\d_]+\s*\+", s):
        return ""
    if re.match(r"^(?:đối\s+với|về\s+mặt|theo\s+đó|ngoài\s+ra|bên\s+cạnh\s+đó)\s+[^,.;:]{1,40}\.?$", s, re.IGNORECASE):
        return ""
    if _BOILERPLATE_SENT_RE.match(s):
        return ""
    if " | " in s and "Tên giống" in s:
        return ""
    return s


def _fuzzy_fold(text: str) -> str:
    value = unicodedata.normalize("NFC", str(text or "")).replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", value)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()


_FUZZY_GENERIC_PREFIX_TOKS = frozenset({"cây", "giống", "bệnh", "sâu", "thuốc"})


def fuzzy_match_entity_in_query(
    query: str,
    entity: dict[str, Any],
) -> tuple[str, int, str] | None:
    """Khớp mờ an toàn cho tên thực thể nhiều từ khi người dùng gõ sai 1 ký tự/dấu (vd 'bước da xanh' -> 'Bưởi da xanh').

    Bảo vệ tuyệt đối mã số (vd ST9999 KHÔNG BAO GIỜ khớp ST25) và không áp dụng cho từ đơn.
    Trả về `(chuỗi_khớp_trong_câu, vị_trí_bắt_đầu, bề_mặt_chuẩn)` hoặc `None`.
    """
    q_norm = norm_vi_key(query or "")
    if not q_norm:
        return None
    q_masked = mask_vi_compound_homonyms(q_norm)
    q_toks = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[^\W_]+", q_masked)]
    if len(q_toks) < 2:
        return None

    raw_surfs = [
        str(entity.get("ten") or entity.get("ten_chinh") or "").strip(),
        *(str(a or "").strip() for a in (entity.get("cach_goi") or [])),
    ]
    best: tuple[float, int, str, int, str] | None = None
    for raw_sf in raw_surfs:
        sf_norm = norm_vi_key(raw_sf)
        sf_toks = re.findall(r"[^\W_]+", sf_norm)
        n = len(sf_toks)
        if n < 2 or n > len(q_toks):
            continue
        sf_digits = re.findall(r"\d+", sf_norm)
        sf_ascii_toks = [slugify_vi(t).replace("_", "") for t in sf_toks]
        sf_ascii = " ".join(sf_ascii_toks)
        for i in range(len(q_toks) - n + 1):
            win = q_toks[i:i + n]
            win_text = q_masked[win[0][1]:win[-1][2]]
            win_digits = re.findall(r"\d+", win_text)
            if (sf_digits or win_digits) and sf_digits != win_digits:
                continue
            win_ascii_toks = [slugify_vi(w[0]).replace("_", "") for w in win]
            win_ascii = " ".join(win_ascii_toks)
            ratio_ascii = SequenceMatcher(None, win_ascii, sf_ascii).ratio()
            if ratio_ascii < 0.80:
                continue
            ratio_raw = SequenceMatcher(None, win_text, sf_norm).ratio()
            win_is_ascii = win_text == fold_text(win_text)
            if win_is_ascii:
                if ratio_ascii < 0.82:
                    continue
            else:
                if ratio_raw < 0.74:
                    continue
            exact_ascii_cnt = sum(1 for wt, st in zip(win_ascii_toks, sf_ascii_toks, strict=True) if wt == st)
            if n >= 3:
                if exact_ascii_cnt < n - 1:
                    continue
                # Every differing token must be genuinely typo-close and never a Vietnamese stopword
                diff_ok = True
                for wt, st, (wr, _ws, _we), sr in zip(win_ascii_toks, sf_ascii_toks, win, sf_toks, strict=True):
                    if wt != st:
                        if wt in _FUZZY_STOPWORDS or len(wt) < 2 or len(st) < 2:
                            diff_ok = False
                            break
                        max_d = 2 if max(len(wt), len(st)) >= 7 else 1
                        dl = damerau_levenshtein(wt, st, max_dist=max_d)
                        if dl > max_d and SequenceMatcher(None, wt, st).ratio() < 0.60:
                            diff_ok = False
                            break
                        if not win_is_ascii and SequenceMatcher(None, wr, sr).ratio() < 0.55 and dl > 1:
                            diff_ok = False
                            break
                if not diff_ok:
                    continue
            else:
                if exact_ascii_cnt < 1:
                    continue
                if sf_toks[0] in _FUZZY_GENERIC_PREFIX_TOKS:
                    tok1_sim = SequenceMatcher(None, win_ascii_toks[1], sf_ascii_toks[1]).ratio()
                    tok1_raw_sim = SequenceMatcher(None, win[1][0], sf_toks[1]).ratio()
                    if win_ascii_toks[1] in _FUZZY_STOPWORDS:
                        continue
                    if win_is_ascii:
                        if damerau_levenshtein(win_ascii_toks[1], sf_ascii_toks[1], max_dist=1) > 1 and tok1_sim < 0.75:
                            continue
                    elif tok1_sim < 0.75 or tok1_raw_sim < 0.78:
                        continue
                else:
                    diff_ok_2 = True
                    for wt, st, (wr, _ws, _we), sr in zip(win_ascii_toks, sf_ascii_toks, win, sf_toks, strict=True):
                        if wt != st:
                            if wt in _FUZZY_STOPWORDS or len(wt) < 3 or len(st) < 3:
                                diff_ok_2 = False
                                break
                            dl2 = damerau_levenshtein(wt, st, max_dist=1)
                            if win_is_ascii:
                                if dl2 > 1 and SequenceMatcher(None, wt, st).ratio() < 0.65:
                                    diff_ok_2 = False
                                    break
                            elif SequenceMatcher(None, wt, st).ratio() < 0.65 or (
                                SequenceMatcher(None, wr, sr).ratio() < 0.76 and dl2 > 1
                            ):
                                diff_ok_2 = False
                                break
                    if not diff_ok_2:
                        continue
            cand = (ratio_ascii, len(sf_norm), win_text, win[0][1], sf_norm)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
    if best is None:
        return None
    return best[2], best[3], best[4]


def _build_plant_scope(
    query: str,
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> dict[str, Any]:
    """Xác định phạm vi cây/giống đích, cây cha và cờ truy vấn xuyên cây."""
    from wikicrop_kg.graph.semantic_router import (
        classify_query_intents_semantic,
        detect_query_aspects_semantic,
    )

    qn = norm_vi_key(query or "")
    q_masked = mask_vi_compound_homonyms(qn)
    _scope_intents = classify_query_intents_semantic(query, entities=entities)
    _scope_aspects = {a for a, _s in detect_query_aspects_semantic(query, entities=entities)}
    wants_origin_or_tax = bool(
        ({"taxonomy_query", "pedigree_origin"} & _scope_intents)
        or ({"taxonomy", "origin_author"} & _scope_aspects)
    )
    wants_cultivation_or_trait = bool(
        {
            "quality_trait",
            "season_cultivation",
            "ecology_adaptation",
            "composition_metrics",
            "pest_resistance",
            "pest_treatment",
        }
        & _scope_aspects
    ) or any(
        w in qn for w in ("canh tác", "kỹ thuật", "trồng", "chăm sóc", "bón phân", "tưới", "mật độ", "thời vụ", "năng suất", "sinh trưởng", "sâu bệnh", "điều kiện đất")
    )
    _scope_toks = [t for t in qn.split() if len(t) >= 2]
    is_cross_crop = len(_scope_toks) >= 3 and (
        ("cross_crop_rel" in _scope_intents) or ("cropping_system" in _scope_aspects)
    )
    generic_stops = {"cây", "giống", "cây trồng", "nhóm cây"}

    variety_surfaces: set[str] = set()
    crop_surfaces: set[str] = set()
    matched_keys: set[str] = set()
    variety_keys: set[str] = set()
    crop_keys: set[str] = set()

    for e in entities:
        lbl = str(e.get("label") or "")
        ek = str(e.get("entity_key") or "")
        names = [str(e.get("ten") or e.get("ten_chinh") or "")]
        names.extend(str(a) for a in (e.get("cach_goi") or []))
        matched_names = []
        for nm in names:
            nmn = norm_vi_key(nm)
            if not nmn or len(nmn) < 2 or nmn in generic_stops:
                continue
            hay = q_masked if len(nmn.split()) == 1 else qn
            if re.search(rf"(?<!\w){re.escape(nmn)}(?!\w)", hay):
                matched_names.append(nmn)
        if not matched_names and (lbl in {"GiongCay", "PhanNhomGiong", "CayTrong"} or _is_variety_key(ek) or _is_crop_key(ek)):
            fz = fuzzy_match_entity_in_query(query, e)
            if fz is not None:
                matched_names.append(fz[2])
        if not matched_names:
            continue
        if lbl in {"GiongCay", "PhanNhomGiong"} or _is_variety_key(ek):
            if ek:
                matched_keys.add(ek)
                variety_keys.add(ek)
            for nm in names:
                nmn = norm_vi_key(nm)
                if len(nmn) >= 2 and nmn not in generic_stops:
                    variety_surfaces.add(nmn)
        elif lbl == "CayTrong" or _is_crop_key(ek):
            if ek:
                matched_keys.add(ek)
                crop_keys.add(ek)
            for nm in names:
                nmn = norm_vi_key(nm)
                if len(nmn) >= 2 and nmn not in generic_stops:
                    crop_surfaces.add(nmn)

    # Suy ra cây trồng cha đa bước (tối đa 3 hop qua BAO_GOM, bỏ qua PhanNhomGiong khi lấy tên cây cha)
    seen_child_keys = set(variety_keys)
    seen_child_surfs = set(variety_surfaces)
    inferred_parent_crop_surfs: set[str] = set()
    for _ in range(3):
        progressed = False
        for r in relationships:
            if str(r.get("rel_type") or "") != "BAO_GOM":
                continue
            sk = str(r.get("src_key") or "")
            sn = norm_vi_key(str(r.get("src_name") or ""))
            dk = str(r.get("dst_key") or "")
            dn = norm_vi_key(str(r.get("dst_name") or ""))
            slbls = r.get("src_labels") or []
            if (dn in seen_child_surfs or (dk and dk in seen_child_keys)) and sk and sk not in seen_child_keys:
                if "PhanNhomGiong" in slbls or sk.startswith("phannhomgiong:"):
                    seen_child_keys.add(sk)
                    if sn:
                        seen_child_surfs.add(sn)
                    progressed = True
                elif ("CayTrong" in slbls or _is_crop_key(sk)) and sn and sn not in generic_stops:
                    crop_surfaces.add(sn)
                    inferred_parent_crop_surfs.add(sn)
                    crop_keys.add(sk)
                    seen_child_keys.add(sk)
                    progressed = True
        if not progressed:
            break

    allowed_crop_slugs = {
        ek.split(":")[1]
        for ek in (*matched_keys, *crop_keys)
        if ":" in ek and (_is_crop_key(ek) or _is_variety_key(ek))
    }

    parent_crop_noise: set[str] = set()
    if variety_surfaces and (not wants_origin_or_tax or wants_cultivation_or_trait):
        for cs in crop_surfaces:
            if cs in variety_surfaces:
                continue
            # Only treat a CayTrong as parent_crop_noise when it is actually a parent of a focused variety
            # (via BAO_GOM relation or prefix match like "xoài" in "xoài tượng"), never an unrelated co-queried crop (e.g. "Bưởi"!).
            if cs in inferred_parent_crop_surfs or any(
                re.search(rf"(?<!\w){re.escape(cs)}(?!\w)", vs) for vs in variety_surfaces
            ):
                parent_crop_noise.add(cs)

    variety_codes: set[str] = set()
    for vs in variety_surfaces:
        for m in _VARIETY_CODE_TOKEN_RE.finditer(vs):
            tok = m.group(0)
            if tok not in _GENERIC_CODE_IGNORE:
                variety_codes.add(tok)

    return {
        "variety_surfaces": variety_surfaces,
        "crop_surfaces": crop_surfaces,
        "variety_keys": variety_keys,
        "crop_keys": crop_keys,
        "allowed_crop_slugs": allowed_crop_slugs,
        "parent_crop_noise": parent_crop_noise,
        "wants_origin_or_tax": wants_origin_or_tax,
        "is_cross_crop": is_cross_crop,
        "variety_codes": variety_codes,
    }


def _identify_focus_scope(
    query: str,
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> tuple[set[str], set[str], bool]:
    """Xác định giống/thực thể trọng tâm được hỏi và các cây trồng cha để tránh lẫn thông tin chung."""
    sc = _build_plant_scope(query, entities, relationships)
    return sc["variety_surfaces"], sc["parent_crop_noise"], sc["wants_origin_or_tax"]


def _is_subject_in_scope(
    subj_name: str,
    scope: dict[str, Any],
    *,
    subj_key: str = "",
    relationships: list[dict[str, Any]] | None = None,
) -> bool:
    if scope["is_cross_crop"] or (not scope["variety_surfaces"] and not scope["crop_surfaces"]):
        return True
    sn = norm_vi_key(subj_name or "")
    if not sn:
        return False
    v_surfs = scope["variety_surfaces"]
    c_surfs = scope["crop_surfaces"]
    if v_surfs:
        sn_compact = _compact_alnum_vi(sn)
        if any(
            re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", sn)
            or (
                any(ch.isdigit() for ch in vs)
                and _compact_alnum_vi(vs)
                and _compact_alnum_vi(vs) in sn_compact
            )
            for vs in v_surfs
        ):
            return True
        return sn in c_surfs
    if sn in c_surfs:
        return True
    sn_bare = re.sub(
        r"^(?:cây|giống(?:\s+cây)?|dòng|nhóm(?:\s+giống)?)\s+",
        "",
        sn,
    ).strip()
    # Dynamic KG crop-name catalog check: distinguish cultivar names (e.g. "Dứa Queen") from
    # distinct compound crops (e.g. "Lúa mạch đen", "Dâu Hạ Châu") without hardcoded crop lists.
    if sn_bare in c_surfs:
        return True
    if any(sn_bare.startswith(f"{cs} ") for cs in c_surfs):
        rest = sn_bare.split(" ", 1)[1].strip() if " " in sn_bare else ""
        if rest and re.match(r"^[a-zđ]{1,6}[-.]?\d+[a-z0-9.-]*$", rest):
            return True
        if sn_bare not in _get_distinct_kg_crop_names() and not (subj_key and _is_crop_key(subj_key)):
            return True
    if subj_key and (subj_key in scope["crop_keys"] or subj_key in scope["variety_keys"]):
        return True
    if (
        subj_key
        and ":" in subj_key
        and _is_variety_key(subj_key)
        and any(
            subj_key.split(":")[1] == slug
            or (
                subj_key.split(":")[1].startswith(f"{slug}_")
                and sn_bare not in _get_distinct_kg_crop_names()
                and any(
                    sn_bare == cs
                    or (
                        sn_bare.startswith(f"{cs} ")
                        and slugify_vi(cs) == slug
                    )
                    for cs in c_surfs
                )
            )
            for slug in scope["allowed_crop_slugs"]
        )
    ):
        return True
    # BFS tối đa 3 hop từ c_surfs xuống sn qua BAO_GOM
    frontier_names = set(c_surfs)
    for _ in range(3):
        next_names: set[str] = set()
        for r in relationships or []:
            if str(r.get("rel_type") or "") == "BAO_GOM":
                rsn = norm_vi_key(str(r.get("src_name") or ""))
                rdn = norm_vi_key(str(r.get("dst_name") or ""))
                if rsn in frontier_names and rdn:
                    if rdn == sn:
                        return True
                    next_names.add(rdn)
        if not next_names - frontier_names:
            break
        frontier_names |= next_names
    return False


def _collect_foreign_plant_surfaces(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
    scope: dict[str, Any],
) -> set[str]:
    if scope["is_cross_crop"] or (not scope["variety_surfaces"] and not scope["crop_surfaces"]):
        return set()
    foreign: set[str] = set()
    pest_names_norm: set[str] = set()
    for e in entities:
        lbl_p = str(e.get("label") or "")
        ek_p = str(e.get("entity_key") or "")
        if lbl_p == "SauBenh" or ek_p.startswith("saubenh:"):
            for nm_p in (e.get("ten"), e.get("ten_chinh"), *(e.get("cach_goi") or [])):
                sn_p = norm_vi_key(str(nm_p or ""))
                if sn_p:
                    pest_names_norm.add(sn_p)

    def _maybe_add(name: str, key: str = "") -> None:
        sn = norm_vi_key(name or "")
        if len(sn) < 2 or sn in {"cây", "giống", "canh tác"}:
            return
        if (
            key.startswith("saubenh:")
            or sn in pest_names_norm
            or re.match(r"^(?:bệnh|sâu|rầy|rệp|bọ|nhện|nấm|tuyến trùng|vi khuẩn|virus)\b", sn)
        ):
            return
        if not _is_subject_in_scope(name, scope, subj_key=key, relationships=relationships):
            foreign.add(sn)

    for e in entities:
        lbl = str(e.get("label") or "")
        ek = str(e.get("entity_key") or "")
        if lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} or _is_crop_key(ek) or _is_variety_key(ek):
            _maybe_add(str(e.get("ten") or e.get("ten_chinh") or ""), ek)
    for f in facts:
        _maybe_add(str(f.get("subject_name") or ""), str(f.get("subject_key") or ""))
    for r in relationships:
        slbls = r.get("src_labels") or []
        dlbls = r.get("dst_labels") or []
        sk = str(r.get("src_key") or "")
        dk = str(r.get("dst_key") or "")
        if any(lbl in {"CayTrong", "GiongCay"} for lbl in slbls) or _is_crop_key(sk) or _is_variety_key(sk):
            _maybe_add(str(r.get("src_name") or ""), sk)
        if any(lbl in {"CayTrong", "GiongCay"} for lbl in dlbls) or _is_crop_key(dk) or _is_variety_key(dk):
            _maybe_add(str(r.get("dst_name") or ""), dk)
    for u in text_units:
        pt = str(u.get("page_title") or u.get("trang_nguon") or "").strip()
        ptn = norm_vi_key(pt)
        if not ptn:
            continue
        if ptn.startswith("danh sách"):
            continue
        ptn_clean = re.sub(
            r"^(?:kỹ\s+thuật\s+(?:trồng\s+và\s+chăm\s+sóc|trồng|canh\s+tác|chăm\s+sóc)\s+(?:cây\s+|giống\s+)?|"
            r"giống\s+|cây\s+|bài\s+viết\s+)",
            "",
            ptn,
        ).strip()
        if ptn_clean and not ptn_clean.startswith("kỹ thuật"):
            _ptn_slug = slugify_vi(ptn_clean)
            if _ptn_slug in scope["allowed_crop_slugs"] and not any(
                slugify_vi(cs) == _ptn_slug and cs != ptn_clean for cs in scope["crop_surfaces"]
            ):
                continue
            _maybe_add(ptn_clean)
        elif not ptn.startswith("kỹ thuật"):
            _maybe_add(pt)
    return foreign


def _sentence_has_foreign_plant(
    text: str,
    scope: dict[str, Any],
    foreign_surfaces: set[str],
) -> bool:
    if scope["is_cross_crop"] or (not scope["variety_surfaces"] and not scope["crop_surfaces"]):
        return False
    tn = norm_vi_key(text or "")
    v_surfs = scope["variety_surfaces"]
    c_surfs = scope["crop_surfaces"]
    mentions_target_var = bool(v_surfs) and any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", tn) for vs in v_surfs)
    mentions_target_crop = bool(c_surfs) and any(re.search(rf"(?<!\w){re.escape(cs)}(?!\w)", tn) for cs in c_surfs)
    if foreign_surfaces:
        for fs in foreign_surfaces:
            if tn.startswith((f"{fs} ", f"{fs}:", f"giống {fs}", f"cây {fs}")):
                return True
        if not mentions_target_var:
            target_positions = [
                m.start()
                for surf in (v_surfs or c_surfs)
                for m in re.finditer(rf"(?<!\w){re.escape(surf)}(?!\w)", tn)
            ]
            earliest_target = min(target_positions, default=len(tn) + 1)
            for fs in foreign_surfaces:
                m_f = re.search(rf"(?<!\w){re.escape(fs)}(?!\w)", tn)
                if m_f and m_f.start() < earliest_target and (m_f.start() < 60 or not mentions_target_crop):
                    return True
    # Chặn câu mô tả tổ tiên của một loài cây khác (kể cả khi đối tượng đầu câu là loài ngoại lai ngoài KG)
    m_anc = re.search(
        r"\b(?:tổ\s+tiên(?:\s+hoang\s+dại)?|họ\s+hàng\s+hoang\s+dại)\s+của\s+(?:cây\s+)?([^\s,.;:?!]{2,25}(?:\s+[^\s,.;:?!]{1,20})?)",
        tn,
    )
    if m_anc and not mentions_target_var:
        anc_subj = tn.split(" là tổ tiên")[0].split(" là họ hàng")[0].strip()
        anc_crop = norm_vi_key(m_anc.group(1))
        if anc_subj and not any(t in anc_subj for t in (v_surfs | c_surfs)):
            if anc_crop and anc_crop not in (v_surfs | c_surfs):
                return True
            if not mentions_target_crop or re.search(r"^[a-z]+$", anc_subj):
                return True
    if v_surfs and scope["variety_codes"] and not mentions_target_var:
        for m in _VARIETY_CODE_TOKEN_RE.finditer(tn):
            tok = m.group(0)
            if (
                tok not in _GENERIC_CODE_IGNORE
                and tok not in scope["variety_codes"]
                and re.match(r"^(?:st|om|ir|dt|dx|kt|vc|klc|ri|hd|hdr|vnd)\d+", tok)
            ):
                # Dấu hiệu nhắc mã giống khác (vd ST21, ST20 trong câu hỏi về ST25)
                return True
    if mentions_target_var or (not v_surfs and mentions_target_crop):
        return False
    return any(re.search(rf"(?<!\w){re.escape(fs)}(?!\w)", tn) for fs in foreign_surfaces)


def _norm_provenance_text(text: str) -> str:
    stripped = re.sub(r"^[\s*\-•]+", "", str(text or "")).strip()
    if not stripped:
        return ""
    return norm_vi_key(stripped).rstrip(".;,:")


def _collect_provenance_blobs(
    facts: list[dict[str, Any]],
    units: list[dict[str, Any]],
    rejected_units: list[dict[str, Any]],
    scope: dict[str, Any],
    relationships: list[dict[str, Any]],
    parent_crop_noise: set[str],
) -> tuple[list[str], list[str]]:
    """Tạo danh sách đoạn văn bản chuẩn hóa trong phạm vi và ngoài phạm vi để chặn câu văn vô chủ lọt chéo cây."""
    in_scope_blobs: list[str] = []
    foreign_blobs: list[str] = []

    _prov_scoped = bool(
        not scope.get("is_cross_crop")
        and (scope.get("variety_surfaces") or scope.get("crop_surfaces"))
    )
    _prov_surfs = set(scope.get("variety_surfaces") or ()) | set(scope.get("crop_surfaces") or ())
    _prov_slugs = set(scope.get("allowed_crop_slugs") or ())
    for u in units:
        if u.get("source_quarantined"):
            continue
        _u_is_foreign = False
        if _prov_scoped:
            _u_title = norm_vi_key(str(u.get("page_title") or u.get("trang_nguon") or ""))
            _u_bare = re.sub(r"^(?:cây|giống|kỹ thuật trồng và chăm sóc|danh sách giống|các giống)\s+", "", _u_title).strip()
            if _u_bare and not (
                any(re.search(rf"(?<!\w){re.escape(ps)}(?!\w)", _u_bare) for ps in _prov_surfs if ps)
                or slugify_vi(_u_bare) in _prov_slugs
                or _u_bare.startswith(("bệnh ", "sâu ", "rầy ", "rệp ", "nhện ", "bọ "))
            ):
                _u_is_foreign = True
        target_blobs = foreign_blobs if _u_is_foreign else in_scope_blobs
        for field in ("clean_text", "noi_dung", "full_text"):
            val = _norm_provenance_text(str(u.get(field) or ""))
            if val:
                target_blobs.append(val)

    for u in rejected_units:
        if u.get("source_quarantined"):
            continue
        for field in ("clean_text", "noi_dung", "full_text"):
            val = _norm_provenance_text(str(u.get(field) or ""))
            if val:
                foreign_blobs.append(val)

    for f in facts:
        if f.get("source_quarantined"):
            continue
        subj = str(f.get("subject_name") or "").strip()
        if not subj:
            continue
        subj_key = str(f.get("subject_key") or "")
        subj_n = norm_vi_key(subj)
        in_scope = _is_subject_in_scope(subj, scope, subj_key=subj_key, relationships=relationships)
        ftype_chk = str(f.get("fact_type") or "")
        trait_chk = norm_vi_key(str(f.get("trait_name") or ""))
        is_pest_obs = ftype_chk == "QuanSatTinhTrang" and any(
            kw in trait_chk for kw in ("kháng", "chống chịu", "sâu", "bệnh", "nhiễm", "dịch hại")
        )
        is_allowed_parent_fb = bool(
            parent_crop_noise
            and subj_n in parent_crop_noise
            and (ftype_chk in {"BuocCanhTac", "HuongDanDacTri"} or is_pest_obs)
        )
        target_blobs = in_scope_blobs if (in_scope or is_allowed_parent_fb) else foreign_blobs
        for field in ("quote", "summary"):
            val = _norm_provenance_text(str(f.get(field) or ""))
            if val:
                target_blobs.append(val)
        for ev in f.get("evidence") or []:
            if isinstance(ev, dict):
                q_val = _norm_provenance_text(str(ev.get("quote") or ""))
                if q_val:
                    target_blobs.append(q_val)
                for extra_q in ev.get("quotes") or []:
                    eq_val = _norm_provenance_text(str(extra_q or ""))
                    if eq_val:
                        target_blobs.append(eq_val)

    return in_scope_blobs, foreign_blobs


def _is_from_foreign_provenance(
    sentence: str,
    foreign_blobs: list[str],
    in_scope_blobs: list[str],
) -> bool:
    if not foreign_blobs:
        return False
    sn = _norm_provenance_text(sentence)
    if len(sn) < 16:
        return False
    return any(sn in fb for fb in foreign_blobs) and not any(sn in ib for ib in in_scope_blobs)


_OCR_TEMP_ZERO_RE = re.compile(r"\b([1-4]\d)\s*0\s*C\b")
_ACCESS_DATE_REF_RE = re.compile(r"Truy\s+cập\s+ngày\s+\d+\s+tháng\s+\d+\s+năm\s+\d{4}\.?", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)


def _clean_display_text(text: str) -> str:
    """Chuẩn hóa lỗi OCR nhiệt độ (vd 330C -> 33°C), khoảng số bị dính chữ 'từ' và bỏ URL/tham khảo."""
    s = str(text or "")
    if not s:
        return ""
    s = _ACCESS_DATE_REF_RE.sub("", s)
    s = _URL_RE.sub("", s)
    s = _OCR_TEMP_ZERO_RE.sub(r"\1°C", s)
    s = _OCR_HEADING_PREFIX_RE.sub("", s)
    s = re.sub(r"(\d)\s*[–—-]\s*từ\s+(\d)", r"\1 – \2", s, flags=re.IGNORECASE)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _count_query_aspects(query: str) -> int:
    """Đếm số khía cạnh nông học độc lập được hỏi để mở rộng động độ dài câu trả lời."""
    qn = norm_vi_key(query or "")
    if not qn:
        return 1
    aspect_patterns = (
        r"(?:họ\s+thực\s+vật|phân\s+loại|thuộc\s+họ|thuộc\s+chi|thuộc\s+bộ|nguồn\s+gốc|xuất\s+xứ)",
        r"(?:đất|ph\b|thoát\s+nước|khí\s+hậu|nhiệt\s+độ|lượng\s+mưa|môi\s+trường|chịu\s+(?:hạn|mặn|úng|phèn))",
        r"(?:kỹ\s+thuật|cách\s+trồng|làm\s+đất|mật\s+độ|khoảng\s+cách|tưới\s+nước|bón\s+phân|thu\s+hoạch|thời\s+vụ|mùa\s+vụ)",
        r"(?:sâu\s+bệnh|bệnh\s+hại|sâu\s+hại|phòng\s+trừ|hoạt\s+chất|thuốc|triệu\s+chứng)",
        r"(?:kháng\s+bệnh|kháng\s+sâu|chống\s+chịu)",
        r"(?:năng\s+suất|sản\s+lượng|thời\s+gian\s+sinh\s+trưởng|bao\s+nhiêu\s+ngày|bao\s+lâu|chiều\s+cao)",
        r"(?:chất\s+lượng|đặc\s+điểm|hình\s+thái|độ\s+dẻo|hương\s+thơm|hàm\s+lượng|đặc\s+tính)",
    )
    hits = sum(1 for pat in aspect_patterns if re.search(pat, qn))
    return max(1, hits)


def _format_crop_group_overview(
    query: str,
    group_members: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Tổng hợp cây trồng thuộc một :NhomCay chuẩn (vd Ngũ cốc, Cây lương thực, Cây ăn quả)."""
    if not group_members:
        return None
    gname = str(group_members[0].get("group_name") or "").strip()
    crops: list[dict[str, Any]] = []
    seen_ck: set[str] = set()
    for m in group_members:
        ck = str(m.get("crop_key") or "").strip()
        cn = str(m.get("crop_name") or "").strip()
        if not ck or not cn or ck in seen_ck:
            continue
        seen_ck.add(ck)
        crops.append(m)
    if not crops:
        return None
    total_vars = sum(int(m.get("variety_count") or 0) for m in crops)
    crop_names = [str(m.get("crop_name") or "").strip() for m in crops if str(m.get("crop_name") or "").strip()]
    shown = ", ".join(crop_names)
    summary_parts = [
        f"Trong WikiCrop, nhóm {gname} ghi nhận {len(crops)} cây trồng"
        + (f" với tổng cộng {total_vars} giống trực thuộc" if total_vars > 0 else "")
        + f", gồm: {shown}."
    ]
    top_with_vars = [m for m in crops if int(m.get("variety_count") or 0) > 0]
    if top_with_vars:
        var_bits = [f"{m['crop_name']} ({m['variety_count']} giống)" for m in top_with_vars]
        summary_parts.append(
            f"Các cây trồng có dữ liệu giống trực thuộc ({len(top_with_vars)}/{len(crops)} cây) gồm: {', '.join(var_bits)}."
        )
    specs: list[dict[str, str]] = []
    for m in crops:
        cn = str(m.get("crop_name") or "").strip()
        fam = str(m.get("family_name") or "").strip()
        fam_bit = f" · Họ {fam}" if fam else ""
        vc = int(m.get("variety_count") or 0)
        samples = [str(v).strip() for v in (m.get("sample_varieties") or []) if str(v or "").strip()]
        if vc > 0 and samples:
            val = f"Thuộc nhóm {gname}{fam_bit} · {vc} giống: {', '.join(samples)}"
        elif vc > 0:
            val = f"Thuộc nhóm {gname}{fam_bit} · {vc} giống"
        else:
            val = f"Thuộc nhóm {gname}{fam_bit} · Chưa ghi nhận giống riêng"
        specs.append({"subject": cn, "label": "Nhóm cây & Giống trực thuộc", "value": val})
    return summary_parts, specs


_STT_ROW_RE = re.compile(r"^\s*STT\s*:\s*\d+\s*\|", re.IGNORECASE)


def filter_facts_by_plant_scope(
    query: str,
    facts: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Lọc bỏ dữ kiện của giống/cây khác không thuộc phạm vi hỏi; fail-closed (trả []) khi không có dữ kiện khớp."""
    if not facts:
        return []
    scope = _build_plant_scope(query, entities, relationships)
    if scope["is_cross_crop"] or (not scope["variety_surfaces"] and not scope["crop_surfaces"]):
        return facts
    kept: list[dict[str, Any]] = []
    for f in facts:
        subj = str(f.get("subject_name") or "").strip()
        if subj and _is_subject_in_scope(
            subj,
            scope,
            subj_key=str(f.get("subject_key") or ""),
            relationships=relationships,
        ):
            kept.append(f)
    return kept


def _narrow_stt_table_excerpt(ex: dict[str, Any], v_surfs: set[str]) -> dict[str, Any]:
    """Thu hẹp bảng nhiều dòng `STT: N | ...` chỉ giữ các dòng thuộc giống được hỏi và lọc lại quotes."""
    if not v_surfs:
        return ex
    text_key = "full_text" if "full_text" in ex and ex.get("full_text") else ("clean_text" if ex.get("clean_text") else "")
    if not text_key:
        return ex
    raw_text = str(ex.get(text_key) or "")
    lines = raw_text.splitlines()
    stt_indices = [i for i, line in enumerate(lines) if _STT_ROW_RE.match(line)]
    if len(stt_indices) < 2:
        return ex
    matched_stt = [
        i for i in stt_indices
        if any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(lines[i])) for vs in v_surfs)
    ]
    if not matched_stt or len(matched_stt) >= len(stt_indices):
        return ex
    matched_set = set(matched_stt)
    stt_set = set(stt_indices)
    kept_lines = [line for i, line in enumerate(lines) if (i not in stt_set) or (i in matched_set)]
    narrowed_text = "\n".join(kept_lines).strip()
    if not narrowed_text:
        return ex
    low_narrowed = narrowed_text.lower()
    out = dict(ex)
    out[text_key] = narrowed_text
    if isinstance(ex.get("quotes"), list):
        out["quotes"] = [
            q for q in ex["quotes"]
            if str(q or "").strip() and str(q).strip().lower() in low_narrowed
        ]
    return out


def _excerpt_body_text(ex: dict[str, Any]) -> str:
    parts = [
        str(ex.get("entity_name") or "") if ex.get("carried_over_entity") else "",
        str(ex.get("full_text") or ""),
        str(ex.get("clean_text") or ""),
        str(ex.get("noi_dung") or ""),
        " ".join(str(q or "") for q in (ex.get("quotes") or []) if q),
    ]
    return " ".join(p for p in parts if p).strip()


def _text_mentions_scope_exact(text_norm: str, surfs: set[str]) -> bool:
    if not text_norm or not surfs:
        return False
    masked = mask_vi_compound_homonyms(text_norm)
    return any(
        re.search(rf"(?<!\w){re.escape(s)}(?!\w)", masked if " " not in s else text_norm)
        for s in surfs
        if len(s) >= 2
    )


def filter_excerpts_by_plant_scope(
    query: str,
    excerpts: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Lọc trích đoạn tài liệu theo đúng phạm vi cây/giống (cả tiêu đề và nội dung); fail-closed trả []."""
    if not excerpts:
        return []
    scope = _build_plant_scope(query, entities, relationships)
    if scope["is_cross_crop"] or (not scope["variety_surfaces"] and not scope["crop_surfaces"]):
        return excerpts

    v_surfs = scope["variety_surfaces"]
    c_surfs = scope["crop_surfaces"]
    allowed_slugs = scope["allowed_crop_slugs"]
    target_surfs = v_surfs or c_surfs
    kept: list[dict[str, Any]] = []
    for ex in excerpts:
        pt = str(ex.get("page_title") or ex.get("trang_nguon") or "").strip()
        ptn = norm_vi_key(pt)
        body_n = norm_vi_key(_excerpt_body_text(ex))
        if not ptn:
            if _text_mentions_scope_exact(body_n, target_surfs):
                kept.append(_narrow_stt_table_excerpt(ex, v_surfs))
            continue
        pt_bare = re.sub(
            r"^(?:cây|giống(?:\s+cây)?|kỹ thuật trồng(?:\s+và\s+chăm\s+sóc)?|kỹ thuật canh tác|danh sách giống|các giống)\s+",
            "",
            ptn,
        ).strip()
        is_exact_crop_page = pt_bare in c_surfs or (
            bool(pt_bare)
            and slugify_vi(pt_bare) in allowed_slugs
            and not any(slugify_vi(cs) == slugify_vi(pt_bare) and cs != pt_bare for cs in c_surfs)
        )
        is_generic_hub_page = ptn in {"main page", "trang chính", "trang chủ"} or ptn.startswith(("danh sách", "các giống"))
        if v_surfs:
            if _text_mentions_scope_exact(ptn, v_surfs) or (
                (is_exact_crop_page or is_generic_hub_page) and _text_mentions_scope_exact(body_n, v_surfs)
            ):
                kept.append(_narrow_stt_table_excerpt(ex, v_surfs))
            continue
        if is_exact_crop_page and not is_generic_hub_page:
            kept.append(_narrow_stt_table_excerpt(ex, v_surfs))
            continue
        # Crop-only scope: require exact crop page / verified cultivar page (no compound-crop collision)
        # OR non-MainPage list page whose body mentions the crop directly.
        if (
            (is_exact_crop_page and _text_mentions_scope_exact(body_n or ptn, c_surfs))
            or (
                not is_generic_hub_page
                and _is_subject_in_scope(pt_bare, scope, relationships=relationships)
                and pt_bare not in _get_distinct_kg_crop_names() - c_surfs
            )
            or (ptn.startswith(("danh sách", "các giống")) and _text_mentions_scope_exact(body_n, c_surfs))
        ):
            kept.append(_narrow_stt_table_excerpt(ex, v_surfs))
    return kept


def _is_parent_noise_line(
    text: str,
    variety_surfaces: set[str],
    parent_crop_noise: set[str],
) -> bool:
    if not parent_crop_noise:
        return False
    tn = norm_vi_key(text)
    if any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", tn) for vs in variety_surfaces):
        return False
    for pc in parent_crop_noise:
        if tn.startswith(f"{pc} "):
            return True
    return False


_SOIL_ENV_DENSITY_SPEC_RE = re.compile(
    r"\b(?:đất|ph|hữu cơ|thủy cấp|mặn|phèn|nhiệt độ|độ ẩm|lượng mưa|mật độ|khoảng cách|"
    r"làm đất|bón phân|tưới|chăm sóc|tạo tán|thu hoạch|thời vụ|chọn & xử lý giống)\b",
    re.IGNORECASE,
)
_MORPHOLOGY_SPEC_RE = re.compile(
    r"\b(?:đường kính|chiều dài|chiều rộng|bề rộng|độ dày|cỡ quả|cỡ củ|màu |hình dạng|"
    r"hình thái|số múi|cấu trúc|vị |cánh hoa|đài hoa|phiến lá|bìa lá)\b",
    re.IGNORECASE,
)


def _compact_alnum_vi(text: str) -> str:
    return re.sub(r"[\W_]+", "", norm_vi_key(text or ""), flags=re.UNICODE)


def _extract_ordered_target_subjects(
    query: str,
    entities: list[dict[str, Any]],
    scope: dict[str, Any],
) -> list[dict[str, Any]]:
    """Trích danh sách các đối tượng cây/giống đích trong câu hỏi theo đúng thứ tự xuất hiện."""
    qn = norm_vi_key(query or "")
    if not qn:
        return []
    q_masked = mask_vi_compound_homonyms(qn)
    matches: list[tuple[int, int, str, dict[str, Any]]] = []
    for e in entities:
        ek = str(e.get("entity_key") or "").strip()
        lbl = str(e.get("label") or "")
        ten = str(e.get("ten") or e.get("ten_chinh") or "").strip()
        if not ek or not ten:
            continue
        is_var = lbl in {"GiongCay", "PhanNhomGiong"} or ek.startswith(("variety:", "giongcay:"))
        is_crop = lbl == "CayTrong" or ek.startswith(("crop:", "caytrong:"))
        if not (is_var or is_crop):
            continue
        raw_surfs = [ten, str(e.get("ten_chinh") or "").strip(), *(str(a).strip() for a in (e.get("cach_goi") or []))]
        best_pos = -1
        best_len = 0
        best_surf = ""
        for sf in raw_surfs:
            sn = norm_vi_key(sf)
            if len(sn) < 2:
                continue
            hay = q_masked if len(sn.split()) == 1 else qn
            if "/" in sn or "-" in sn:
                sn_parts = [re.escape(p) for p in re.split(r"[\s/\-]+", sn) if p]
                sn_pat = r"[\s/\-]+".join(sn_parts)
            else:
                sn_pat = re.escape(sn)
            m = re.search(rf"(?<!\w){sn_pat}(?!\w)", hay)
            if m:
                if best_pos < 0 or len(sn) > best_len or (len(sn) == best_len and m.start() < best_pos):
                    best_pos = m.start()
                    best_len = len(sn)
                    best_surf = sn
            elif any(ch.isdigit() for ch in sn):
                # Cho phép khớp biến thể khoảng trắng trong mã giống (vd "OM 5451" vs "OM5451")
                parts = re.findall(r"[a-z]+|\d+", slugify_vi(sn).replace("_", " "))
                if len(parts) >= 2:
                    flex = r"\s*".join(re.escape(p) for p in parts)
                    q_slug = slugify_vi(qn).replace("_", " ")
                    ms = re.search(rf"(?<!\w){flex}(?!\w)", q_slug)
                    if ms and (best_pos < 0 or len(sn) > best_len):
                        best_pos = ms.start()
                        best_len = len(sn)
                        best_surf = sn
        is_fuzzy_match = False
        if best_pos < 0:
            fz = fuzzy_match_entity_in_query(query, e)
            if fz is not None:
                best_surf = fz[2]
                best_pos = fz[1]
                best_len = len(fz[0])
                is_fuzzy_match = True
        if best_pos >= 0:
            matches.append((
                best_pos,
                -best_len,
                ek,
                {
                    "entity_key": ek,
                    "label": "GiongCay" if is_var else "CayTrong",
                    "raw_label": lbl,
                    "is_var": is_var,
                    "is_fuzzy": is_fuzzy_match,
                    "ten": ten,
                    "aliases": [str(a).strip() for a in (e.get("cach_goi") or []) if str(a).strip()],
                    "compact": _compact_alnum_vi(ten),
                    "match_surf": best_surf,
                    "pos": best_pos,
                    "end": best_pos + best_len,
                },
            ))
    if not matches:
        return []

    # Exact-first + Longest-Span: NEVER let a fuzzy match suppress an overlapping exact match
    # (prevents fuzzy "xoài trong" -> "xoài tượng" or "bưởi cung" -> "bưởi chưng" from beating exact crop).
    matches.sort(key=lambda item: (1 if item[3].get("is_fuzzy") else 0, item[1], item[0], item[2]))
    taken_spans: list[tuple[int, int]] = []
    dedup_keys: set[str] = set()
    dedup_compacts: set[str] = set()
    kept_vars: list[dict[str, Any]] = []
    kept_crops: list[dict[str, Any]] = []
    for _pos, _neg_len, ek, info in matches:
        sp = (int(info["pos"]), int(info["end"]))
        if any(ts <= sp[0] and sp[1] <= te for ts, te in taken_spans):
            continue
        if ek in dedup_keys or (info["compact"] and info["compact"] in dedup_compacts):
            continue
        dedup_keys.add(ek)
        if info["compact"]:
            dedup_compacts.add(info["compact"])
        taken_spans.append(sp)
        if info["is_var"]:
            kept_vars.append(info)
        else:
            kept_crops.append(info)

    # Nếu đã có >= 1 giống cụ thể (GiongCay thực thụ) thì loại bỏ PhanNhomGiong là tiền tố/bao hàm trong tên giống
    true_vars = [
        v for v in kept_vars
        if v.get("raw_label") == "GiongCay" or str(v.get("entity_key") or "").startswith(("variety:", "giongcay:"))
    ]
    if true_vars:
        tv_norms = [norm_vi_key(v["ten"]) for v in true_vars]
        kept_vars = [
            v for v in kept_vars
            if (
                v.get("raw_label") == "GiongCay"
                or str(v.get("entity_key") or "").startswith(("variety:", "giongcay:"))
                or not any(
                    (pn := norm_vi_key(v["ten"]))
                    and (tvn.startswith(pn + " ") or pn in tvn)
                    for tvn in tv_norms
                )
            )
        ]

    # Nếu đã có >= 1 giống cụ thể thì loại bỏ cây cha bị bao hàm (vd bỏ "Lúa" khi đã có "Lúa ST25", "Lúa OM5451")
    if kept_vars:
        parent_noise = scope.get("parent_crop_noise") or set()
        kept_crops = [
            c for c in kept_crops
            if norm_vi_key(c["ten"]) not in parent_noise
            and not any(
                norm_vi_key(v["ten"]).startswith(norm_vi_key(c["ten"]) + " ")
                or (":" in v["entity_key"] and _is_crop_key(c["entity_key"]) and v["entity_key"].split(":")[1] == c["entity_key"].split(":")[1])
                for v in kept_vars
            )
        ]

    final = [*kept_vars, *kept_crops]
    final.sort(key=lambda item: (int(item["pos"]), item["entity_key"]))
    return final


def _subject_matches_target(text: str, subj_key: str, target: dict[str, Any]) -> bool:
    tk = str(target.get("entity_key") or "")
    if subj_key and tk and subj_key == tk:
        return True
    cleaned_text = re.sub(r"\s*\(hướng\s+dẫn\s+chung[^)]*\)\s*$", "", str(text or ""), flags=re.IGNORECASE).strip()
    tc = str(target.get("compact") or "")
    sc = _compact_alnum_vi(cleaned_text)
    if tc and sc and tc == sc:
        return True
    for al in target.get("aliases") or []:
        ac = _compact_alnum_vi(al)
        if len(ac) >= 3 and sc and ac == sc:
            return True
    return False


_ASKED_TRAIT_GROUPS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("năng suất", ("năng suất", "sản lượng"), ("năng suất", "sản lượng")),
    (
        "thời gian sinh trưởng",
        (
            "sinh trưởng", "tgst", "ngắn ngày", "dài ngày", "mới thu hoạch",
            "mấy năm", "mấy tháng", "mấy ngày", "bao nhiêu ngày", "bao lâu",
            "thời gian cho thu hoạch", "cho thu hoạch", "thời điểm thu hoạch",
            "ngày thu hoạch", "thời gian thu hoạch", "có trái", "ra trái", "cho trái", "ra quả",
        ),
        (
            "sinh trưởng", "vòng đời", "ra trái", "có trái", "cho trái",
            "đến chín", "đến thu hoạch", "từ trồng đến", "thời gian thu hoạch", "ngày thu hoạch",
        ),
    ),
    (
        "nhiệt độ & khí hậu",
        ("nhiệt độ", "chịu nhiệt", "ngưỡng nhiệt", "nắng nóng", "khí hậu", "nhiệt"),
        ("nhiệt độ", "tích ôn", "ngưỡng nhiệt", "khí hậu", "chịu nhiệt", "°c"),
    ),
    ("chiều cao", ("chiều cao", "cao cây", "độ cao", "cao bao nhiêu", "cao mấy", "cao khoảng"), ("chiều cao",)),
    (
        "khối lượng & kích thước",
        ("khối lượng", "trọng lượng", "chiều dài hạt", "kích thước", "cỡ quả", "cỡ củ"),
        ("khối lượng", "trọng lượng", "chiều dài", "chiều rộng", "đường kính", "kích thước", "cỡ"),
    ),
    (
        "chất lượng & phẩm chất",
        (
            "chất lượng", "phẩm chất", "cơm", "gạo", "thơm", "dẻo", "ngon",
            "hương vị", "mùi vị", "ngọt", "brix", "amylose", "độ bền gel",
            "hóa hồ", "tỷ lệ gạo", "dinh dưỡng", "protein", "hàm lượng",
        ),
        (
            "chất lượng", "phẩm chất", "cơm", "gạo", "thơm", "dẻo",
            "hương", "mùi", "vị", "brix", "đường", "amylose",
            "gel", "hóa hồ", "tỷ lệ gạo", "dinh dưỡng", "protein", "hàm lượng",
        ),
    ),
    (
        "kháng sâu bệnh",
        ("kháng", "sâu", "bệnh", "rầy", "đạo ôn", "bạc lá", "dịch hại"),
        ("kháng", "chống chịu", "sâu", "bệnh", "rầy", "đạo ôn", "bạc lá", "phòng trừ", "nhiễm"),
    ),
    (
        "chống chịu môi trường",
        ("chống chịu", "chịu mặn", "chịu phèn", "chịu hạn", "khô hạn", "hạn hán", "chịu lạnh", "chịu ngập", "chịu úng", "đổ ngã", "chống đổ", "cứng cây", "nhiễm mặn", "độ mặn", "nhiễm phèn"),
        ("chống chịu", "chịu", "mặn", "phèn", "khô hạn", "chịu hạn", "hạn hán", "lạnh", "ngập", "úng", "đổ ngã", "chống đổ", "cứng cây", "nhạy cảm"),
    ),
    (
        "nguồn gốc & tác giả",
        ("xuất xứ", "nguồn gốc", "tác giả", "chọn tạo", "lai tạo"),
        ("xuất xứ", "nguồn gốc", "tác giả", "chọn tạo", "lai tạo"),
    ),
    (
        "đặc điểm quả & trái",
        ("đặc điểm quả", "đặc điểm trái", "hình dáng quả", "hình dạng trái", "màu vỏ", "kích cỡ quả", "kích thước quả", "cỡ quả", "múi", "tép"),
        ("quả", "trái", "vỏ", "múi", "tép", "hình dáng", "trọng lượng", "khối lượng", "brix", "hương vị", "màu"),
    ),
    (
        "đất & kỹ thuật canh tác",
        ("đất", "ph", "kỹ thuật trồng", "kỹ thuật canh tác", "canh tác", "cách trồng", "trồng như thế nào", "môi trường", "thời vụ", "mùa vụ", "vụ nào", "xay xát"),
        ("đất", "ph", "môi trường", "kỹ thuật canh tác", "làm đất", "thời vụ", "vùng thích nghi", "xay xát", "gieo trồng", "chăm sóc", "tưới", "bón phân"),
    ),
    (
        "mật độ & gieo trồng",
        ("mật độ", "khoảng cách", "lượng giống", "gieo sạ", "gieo trồng"),
        ("mật độ", "khoảng cách", "lượng giống", "gieo"),
    ),
    (
        "bón phân",
        ("bón phân", "phân bón", "lượng phân", "bón lót", "bón thúc"),
        ("bón phân", "phân bón", "phân đạm", "phân lân", "phân kali", "phân hữu cơ", "phân npk", "phân urê", "phân chuồng", "bón lót", "bón thúc"),
    ),
)

_GROUP_REL_TYPES: dict[str, frozenset[str]] = {
    "kháng sâu bệnh": frozenset({"KHANG", "CHONG_CHIU", "BI_HAI_BOI"}),
    "chống chịu môi trường": frozenset({"CHONG_CHIU", "THICH_HOP_VOI", "THICH_NGHI_TAI"}),
    "nguồn gốc & tác giả": frozenset({"CO_XUAT_XU_TU", "DUOC_CHON_TAO_BOI", "CO_NGUON_GOC_TU"}),
    "đất & kỹ thuật canh tác": frozenset({"THICH_HOP_VOI", "THICH_NGHI_TAI", "DUOC_CHON_TAO_BOI"}),
    "năng suất": frozenset({"CO_DAC_DIEM"}),
    "thời gian sinh trưởng": frozenset({"CO_DAC_DIEM"}),
}


def _has_word_cue(text_norm: str, cues: tuple[str, ...] | list[str]) -> bool:
    if not text_norm:
        return False
    for cue in cues:
        cn = norm_vi_key(cue)
        if not cn:
            continue
        if re.search(rf"(?<!\w){re.escape(cn)}(?!\w)", text_norm):
            return True
    return False


def _lower_label_keep_acronym(label: str) -> str:
    s = (label or "").strip()
    if not s:
        return ""
    if s.startswith("pH") and (len(s) == 2 or not s[2].isalpha()):
        return s
    first_tok = s.split(None, 1)[0].rstrip(":,;.")
    if len(first_tok) >= 2 and first_tok.isupper():
        return s
    return s[0].lower() + s[1:] if len(s) > 1 else s.lower()


_STRIP_ENTITY_LABELS_FOR_TRAIT: frozenset[str] = frozenset({
    "GiongCay", "PhanNhomGiong", "CayTrong", "SanPhamVatTu",
    "HoatChatDuongChat", "DiaDanh", "TacGiaDonVi", "NhomCay", "PhanLoaiSinhHoc",
})


def _strip_target_names_for_trait_detect(
    query: str,
    target_subjects: list[dict[str, Any]] | None = None,
    entities: list[dict[str, Any]] | None = None,
) -> str:
    qn = norm_vi_key(query or "")
    if not target_subjects and not entities:
        return qn
    surfaces: list[str] = []
    for ts in (target_subjects or ()):
        ts_is_crop = (not ts.get("is_var")) or str(ts.get("label") or "") == "CayTrong"
        ts_canon_n = norm_vi_key(str(ts.get("ten") or ts.get("ten_chinh") or ""))
        for nm in (ts.get("match_surf"), ts.get("ten"), *(ts.get("aliases") or ())):
            sn = norm_vi_key(str(nm or ""))
            if len(sn) < 2:
                continue
            # Never consume the verb "trồng" via a CayTrong alias like "lúa trồng" when canonical "lúa" exists
            if ts_is_crop and ts_canon_n and sn == f"{ts_canon_n} trồng":
                continue
            surfaces.append(sn)
    for ent in (entities or ()):
        if not isinstance(ent, dict):
            continue
        lbl = str(ent.get("label") or "")
        if lbl and lbl not in _STRIP_ENTITY_LABELS_FOR_TRAIT:
            continue
        ent_canon_n = norm_vi_key(str(ent.get("ten") or ent.get("ten_chinh") or ""))
        for nm in (ent.get("ten"), ent.get("match_surf"), *(ent.get("cach_goi") or ()), *(ent.get("aliases") or ())):
            sn = norm_vi_key(str(nm or ""))
            if len(sn) < 2:
                continue
            if lbl == "CayTrong" and ent_canon_n and sn == f"{ent_canon_n} trồng":
                continue
            surfaces.append(sn)
    for sn in sorted(set(surfaces), key=len, reverse=True):
        qn = re.sub(rf"(?<!\w){re.escape(sn)}(?!\w)", " ", qn)
    return re.sub(r"\s+", " ", qn).strip()


_ENV_CONDITION_CUES: tuple[str, ...] = (
    "nhiệt độ", "độ ẩm", "lượng mưa", "khí hậu", "đất", "ph", "ánh sáng", "chịu nhiệt", "chịu lạnh",
)
_EXPLICIT_DURATION_CUES: tuple[str, ...] = (
    "thời gian", "tgst", "ngày", "tháng", "năm", "ngắn ngày", "dài ngày", "bao lâu", "mấy ngày", "mấy tháng", "mấy năm",
    "mới thu hoạch", "cho thu hoạch", "thời điểm thu hoạch", "ngày thu hoạch", "ra trái", "có trái", "cho trái", "ra quả",
)


def _active_asked_trait_groups(
    query: str,
    target_subjects: list[dict[str, Any]] | None = None,
    entities: list[dict[str, Any]] | None = None,
) -> list[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    qn = _strip_target_names_for_trait_detect(query, target_subjects, entities=entities)
    active = [grp for grp in _ASKED_TRAIT_GROUPS if _has_word_cue(qn, grp[1])]
    # Bare "sinh trưởng" in environmental questions (e.g. "Nhiệt độ thích hợp cho cây X sinh trưởng là bao nhiêu?")
    # must NOT activate growth duration unless an explicit duration cue is present.
    if _has_word_cue(qn, _ENV_CONDITION_CUES) and not _has_word_cue(qn, _EXPLICIT_DURATION_CUES):
        active = [grp for grp in active if grp[0] != "thời gian sinh trưởng"]
    return active


def _query_trait_priority(
    query: str,
    label: str,
    kind: str,
    target_subjects: list[dict[str, Any]] | None = None,
    entities: list[dict[str, Any]] | None = None,
) -> int:
    qn = _strip_target_names_for_trait_detect(query, target_subjects, entities=entities)
    ln = norm_vi_key(label or "")
    for _name, q_hints, l_hints in _ASKED_TRAIT_GROUPS:
        if _has_word_cue(qn, q_hints) and _has_word_cue(ln, l_hints):
            return 0
    if kind != "BuocCanhTac":
        return 1
    return 2


def _build_multi_subject_summary_paragraphs(
    query: str,
    target_subjects: list[dict[str, Any]],
    *,
    key_specs: list[dict[str, str]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
    prose_candidates: list[str],
    scope: dict[str, Any],
    foreign_surfaces: set[str],
    entities: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Tạo đoạn tóm tắt cân bằng, ghi rõ tên cho TỪNG đối tượng được hỏi (1, 2, 3, 4+ đối tượng)."""
    paragraphs: list[str] = []
    qn_multi = norm_vi_key(query or "")
    active_groups = _active_asked_trait_groups(query, target_subjects, entities=entities)
    has_broad_compare_cue = bool(
        re.search(
            r"\b(?:toàn\s+diện|tổng\s+quan|khác\s+nhau\s+(?:gì|như\s+thế\s+nào|thế\s+nào|ra\s+sao))\b",
            qn_multi,
        )
    )
    focused_aspect = len(target_subjects) >= 1 and bool(active_groups) and not has_broad_compare_cue
    allowed_focused_rels: set[str] = set()
    if focused_aspect:
        for g_name, _qh, _lh in active_groups:
            allowed_focused_rels.update(_GROUP_REL_TYPES.get(g_name, ()))
    other_codes_by_idx: dict[int, set[str]] = {}
    for i, ts in enumerate(target_subjects):
        codes: set[str] = set()
        for j, oth in enumerate(target_subjects):
            if i == j:
                continue
            for nm in [oth["ten"], *(oth.get("aliases") or [])]:
                for c in _VARIETY_CODE_TOKEN_RE.findall(norm_vi_key(nm)):
                    if c not in _GENERIC_CODE_IGNORE:
                        codes.add(c)
        other_codes_by_idx[i] = codes

    for idx_t, ts in enumerate(target_subjects):
        ent_name = str(ts["ten"])
        ent_key = str(ts["entity_key"])
        clauses: list[str] = []
        seen_clause_norms: set[str] = set()

        def _push_clause(txt: str, _clauses: list[str] = clauses, _seen: set[str] = seen_clause_norms) -> None:
            t_clean = re.sub(r"\s+", " ", (txt or "").strip(" .;"))
            if not t_clean:
                return
            tn = norm_vi_key(t_clean)
            if tn in _seen:
                return
            if any(_token_overlap_ratio(t_clean, prev) >= 0.72 for prev in _clauses):
                return
            _seen.add(tn)
            _clauses.append(t_clean)

        # 1) Thông số đã chuẩn hóa cho đối tượng này từ key_specs
        subj_specs = [sp for sp in key_specs if _subject_matches_target(sp.get("subject", ""), "", ts)]
        if focused_aspect:
            subj_specs = [
                sp for sp in subj_specs
                if _query_trait_priority(query, sp.get("label", ""), "", target_subjects, entities=entities) == 0
            ]
        else:
            subj_specs.sort(
                key=lambda sp: _query_trait_priority(query, sp.get("label", ""), "", target_subjects, entities=entities)
            )
        numeric_traits: set[str] = set()
        for sp in subj_specs[:10]:
            lbl = str(sp.get("label") or "").strip()
            val = str(sp.get("value") or "").strip(" .;")
            if not lbl or not val:
                continue
            val = annotate_agronomic_scale(lbl, val)
            val_low = norm_vi_key(val)
            lbl_low = norm_vi_key(lbl)
            if re.search(r"\d", val):
                numeric_traits.add(lbl_low)
            # Tách cảnh báo pháp lý và hậu tố thang đo trước khi cắt 180 ký tự để không chém đứt "(...; thang ...)"
            inline_warns = _LEGAL_WARN_ANY_RE.findall(val)
            if inline_warns:
                val = _LEGAL_WARN_ANY_RE.sub("", val).strip(" .;")
            trailing_scale = ""
            m_scale_tail = re.search(r"(\([^()]*\bthang\b[^()]*\))\s*$", val, re.IGNORECASE)
            if m_scale_tail:
                trailing_scale = m_scale_tail.group(1).strip()
                val_core = val[: m_scale_tail.start()].strip(" .;")
            else:
                val_core = val
            val = f"{val_core} {trailing_scale}".strip() if trailing_scale else val_core
            if inline_warns:
                closed_w = [w if w.endswith("]") else f"{w}]" for w in inline_warns if w and w.strip()]
                if closed_w:
                    val = f"{val} {' '.join(closed_w)}".strip()
            if ("kháng" in lbl_low or "chống chịu" in lbl_low) and val_low.startswith(("kháng ", "chống chịu ")):
                _push_clause(val)
            else:
                _push_clause(f"{_lower_label_keep_acronym(lbl)} {val}")

        # 2) Bổ sung QuanSatTinhTrang trực tiếp nếu key_specs của đối tượng còn mỏng (< 3 mục)
        if len(clauses) < 3:
            for f_num in facts:
                if f_num.get("source_quarantined") or str(f_num.get("fact_type") or "") != "QuanSatTinhTrang":
                    continue
                if not _subject_matches_target(str(f_num.get("subject_name") or ""), str(f_num.get("subject_key") or ""), ts):
                    continue
                t_num = norm_vi_key(str(f_num.get("trait_name") or ""))
                v_num = _format_obs_val(f_num)
                if t_num and re.search(r"\d", v_num):
                    numeric_traits.add(t_num)
            extra_obs: list[tuple[int, str]] = []
            for f in facts:
                if f.get("source_quarantined") or str(f.get("fact_type") or "") != "QuanSatTinhTrang":
                    continue
                if not _subject_matches_target(str(f.get("subject_name") or ""), str(f.get("subject_key") or ""), ts):
                    continue
                trait = str(f.get("trait_name") or "").strip()
                val = _format_obs_val(f)
                if not trait or not val:
                    continue
                trait_n = norm_vi_key(trait)
                val_plain_n = norm_vi_key(val).strip(" .;")
                if (
                    not re.search(r"\d", val)
                    and val_plain_n in _BARE_QUALITATIVE_SPEC_VALUES
                    and any(nt == trait_n or nt in trait_n or trait_n in nt for nt in numeric_traits)
                ):
                    continue
                prio = _query_trait_priority(query, trait, "QuanSatTinhTrang", target_subjects, entities=entities)
                if focused_aspect and prio != 0:
                    continue
                if norm_vi_key(val).startswith(("kháng ", "chống chịu ")) and "kháng" in trait_n:
                    extra_obs.append((prio, val))
                else:
                    lbl_d = _lower_label_keep_acronym(trait)
                    extra_obs.append((prio, f"{lbl_d} {val}"))
            extra_obs.sort(key=lambda it: it[0])
            for _pr, txt in extra_obs:
                if len(clauses) >= 4:
                    break
                _push_clause(txt)

        # 3) Quan hệ đồ thị trực tiếp (kháng bệnh, bị hại bởi, xuất xứ, tác giả, phân loại, thích hợp đất)
        rel_groups: dict[str, list[str]] = {}
        rel_order = (
            "KHANG", "CHONG_CHIU", "BI_HAI_BOI", "CO_XUAT_XU_TU",
            "DUOC_CHON_TAO_BOI", "THUOC_PHAN_LOAI", "THICH_HOP_VOI", "THICH_NGHI_TAI",
        )
        rel_lbl_short = {
            "KHANG": "kháng",
            "CHONG_CHIU": "chống chịu",
            "BI_HAI_BOI": "lưu ý sâu bệnh",
            "CO_XUAT_XU_TU": "xuất xứ từ",
            "CO_NGUON_GOC_TU": "nguồn gốc từ",
            "DUOC_CHON_TAO_BOI": "chọn tạo bởi",
            "THUOC_PHAN_LOAI": "thuộc phân loại",
            "THICH_HOP_VOI": "thích hợp",
            "THICH_NGHI_TAI": "thích nghi tại",
        }
        for r in relationships:
            rt = str(r.get("rel_type") or "")
            if rt not in rel_lbl_short:
                continue
            if focused_aspect and rt not in allowed_focused_rels:
                continue
            sk = str(r.get("src_key") or "")
            sn = str(r.get("src_name") or "")
            dn = str(r.get("dst_name") or "").strip()
            if not dn:
                continue
            if sk == ent_key or _subject_matches_target(sn, sk, ts):
                bucket = rel_groups.setdefault(rt, [])
                if dn not in bucket and len(bucket) < 3:
                    bucket.append(dn)
        clauses_blob = norm_vi_key(" ; ".join(clauses))
        for rt in rel_order:
            vals_r = rel_groups.get(rt) or []
            if not vals_r or len(clauses) >= 5:
                continue
            fresh_vals = [v for v in vals_r if norm_vi_key(v) not in clauses_blob]
            if fresh_vals:
                _push_clause(f"{rel_lbl_short[rt]} {', '.join(fresh_vals)}")

        # 4) Nếu thông tin có cấu trúc vẫn ít (< 2 ý) hoặc thiếu nhóm đang hỏi, bổ sung câu sạch từ văn bản gốc nêu đúng đối tượng này
        missing_groups: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
        if focused_aspect:
            cur_blob = norm_vi_key(" ; ".join(clauses))
            for grp in active_groups:
                if not _has_word_cue(cur_blob, grp[2]):
                    missing_groups.append(grp)
        need_prose_fallback = (len(clauses) < 2 and not focused_aspect) or (focused_aspect and bool(missing_groups))
        if need_prose_fallback:
            oth_codes = other_codes_by_idx.get(idx_t, set())
            sent_pool: list[str] = list(prose_candidates)
            for u in text_units[:10]:
                if u.get("source_quarantined"):
                    continue
                txt_u = str(u.get("resolved_clean_text") or u.get("clean_text") or u.get("noi_dung") or "")
                for s_u in _split_complete_sentences(txt_u):
                    cs = _clean_prose_sentence(s_u)
                    if cs and not _sentence_has_foreign_plant(cs, scope, foreign_surfaces):
                        sent_pool.append(cs)
            remaining_groups = list(missing_groups)
            for cand in sent_pool:
                cn = norm_vi_key(cand)
                if not (
                    any(
                        len(norm_vi_key(nm)) >= 2
                        and (
                            re.search(rf"(?<!\w){re.escape(norm_vi_key(nm))}(?!\w)", cn)
                            or (_compact_alnum_vi(nm) and _compact_alnum_vi(nm) in _compact_alnum_vi(cand))
                        )
                        for nm in [ent_name, *(ts.get("aliases") or [])]
                    )
                ):
                    continue
                cand_codes = {c for c in _VARIETY_CODE_TOKEN_RE.findall(cn) if c not in _GENERIC_CODE_IGNORE}
                if oth_codes and (cand_codes & oth_codes):
                    continue
                if focused_aspect:
                    matched_grps = [g for g in remaining_groups if _has_word_cue(cn, g[2])]
                    if not matched_grps:
                        continue
                    remaining_groups = [g for g in remaining_groups if g not in matched_grps]
                cleaned_cand = re.sub(rf"^{re.escape(ent_name)}\s*(?::|có|là)\s*", "", cand, flags=re.IGNORECASE)
                _push_clause(cleaned_cand)
                if focused_aspect and len(target_subjects) >= 2:
                    for g_name, _qh, _lh in matched_grps:
                        if not any(
                            _subject_matches_target(sp.get("subject", ""), "", ts)
                            and norm_vi_key(sp.get("label", "")) == norm_vi_key(g_name)
                            for sp in key_specs
                        ):
                            spec_val = re.sub(
                                rf"^{re.escape(g_name)}\s*(?::|đạt|khoảng|là)?\s*",
                                "",
                                cleaned_cand.strip(" .;"),
                                flags=re.IGNORECASE,
                            ).strip(" .;") or cleaned_cand.strip(" .;")
                            if spec_val:
                                key_specs.append({
                                    "subject": ent_name,
                                    "label": g_name[:1].upper() + g_name[1:],
                                    "value": spec_val,
                                })
                if focused_aspect:
                    if not remaining_groups:
                        break
                elif len(clauses) >= 2:
                    break

        if clauses:
            if focused_aspect and len(active_groups) >= 2:
                clause_blob_n = norm_vi_key(" ".join(clauses))
                missing_asked = [
                    g_name
                    for g_name, _qh, lh in active_groups
                    if not _has_word_cue(clause_blob_n, lh)
                ]
                for mg in missing_asked:
                    clauses.append(f"{mg}: chưa ghi nhận trong WikiCrop")
            paragraphs.append(_ensure_period(f"{ent_name}: {'; '.join(clauses[:6])}"))
        elif focused_aspect:
            asked_names = ", ".join(g_name for g_name, _qh, _lh in active_groups)
            paragraphs.append(
                f"{ent_name}: chưa ghi nhận thông tin về {asked_names} trong WikiCrop."
            )
        else:
            paragraphs.append(
                f"{ent_name}: chưa ghi nhận thông số phù hợp với câu hỏi trong các đoạn trích xuất hiện có."
            )
    return paragraphs


_BARE_QUALITATIVE_SPEC_VALUES: frozenset[str] = frozenset({
    "cao", "thấp", "tốt", "khá", "trung bình", "ổn định", "khá cao", "rất cao", "rất tốt",
})


def _canonical_spec_value_sig(val: str) -> str:
    """Chuẩn hóa chữ ký giá trị thông số để khử trùng lặp '6,5 đến 7,5 tấn/ha' vs '6.5-7.5 tấn/ha'."""
    s = norm_vi_key(val or "")
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    s = re.sub(r"(\d)\s*(?:đến|tới|~|[–—−-])\s*(\d)", r"\1-\2", s)
    s = re.sub(r"[–—−]", "-", s)
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"^(?:khoảng\s+từ|từ|khoảng|đạt)\s+(?=\d+(?:\.\d+)?-\d)", "", s)
    s = re.sub(r"\s+", " ", s).strip(" .;")
    return s


def _add_canonical_spec_value(bucket: list[str], value: str) -> None:
    v_sig = _canonical_spec_value_sig(value)
    if not v_sig:
        return
    if any(_canonical_spec_value_sig(existing) == v_sig for existing in bucket):
        return
    new_has_num = bool(re.search(r"\d", value))
    v_norm_plain = norm_vi_key(value).strip(" .;")
    if (
        not new_has_num
        and v_norm_plain in _BARE_QUALITATIVE_SPEC_VALUES
        and any(re.search(r"\d", ex) for ex in bucket)
    ):
        return
    if new_has_num:
        bucket[:] = [
            ex for ex in bucket
            if not (not re.search(r"\d", ex) and norm_vi_key(ex).strip(" .;") in _BARE_QUALITATIVE_SPEC_VALUES)
        ]
    bucket.append(value)


def _clean_spec_value(value: str) -> str:
    txt = (value or "").strip(" .")
    if not txt:
        return ""
    txt = re.sub(r"\*{1,2}", " ", txt)
    txt = re.sub(r"([–—\-])\s+từ\s+(?=\d)", r"\1 ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"(?i)(?<!\w)tấn\s+trên\s+(?:hecta|héc-?ta|ha)\s*,?\s*tấn/ha(?!\w)", "tấn/ha", txt)
    txt = re.sub(r"(?i)(?<!\w)(tấn/ha)(?:\s+\1)+(?!\w)", r"\1", txt)
    txt = re.sub(r"(?i)(?<!\w)(tấn)\s+(tấn/ha)(?!\w)", r"\2", txt)
    txt = re.sub(r"(?i)(?<!\w)(kg)\s+(kg/ha)(?!\w)", r"\2", txt)
    txt = re.sub(r"(?i)(?<!\w)(tạ)\s+(tạ/ha)(?!\w)", r"\2", txt)
    txt = re.sub(r"(?i)(?<!\w)(cm|mm|ngày|tháng)(?:\s+\1)+(?!\w)", r"\1", txt)
    txt = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", r"\2", txt)
    txt = re.sub(r"\[\[([^\]]+)\]\]", r"\1", txt)
    txt = re.sub(r"'{2,3}", "", txt)
    txt = re.sub(r"={2,}\s*([^=]+?)\s*={2,}", r"\1", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" .;")
    return txt


_CULT_PHASE_CANON_MAP: dict[str, str] = {
    "tuoi_tieu": "nuoc",
    "tuoi_nuoc": "nuoc",
    "nuoc": "nuoc",
    "chon_giong": "nhan_giong",
    "xu_ly_giong": "nhan_giong",
    "nhan_giong": "nhan_giong",
}


def _canon_cult_phase(phase: str) -> str:
    """Chuẩn hóa bí danh giai đoạn canh tác (VD: tuoi_tieu/tuoi_nuoc -> nuoc, chon_giong -> nhan_giong)."""
    p = str(phase or "").strip().lower()
    return _CULT_PHASE_CANON_MAP.get(p, p)


def _collect_key_specs(
    facts: list[dict[str, Any]],
    table_points: list[str],
    *,
    variety_surfaces: set[str],
    parent_crop_noise: set[str],
    pest_focus: set[str] | None = None,
    crop_subjects: set[str] | None = None,
    wanted_phases: set[str] | None = None,
    scope: dict[str, Any] | None = None,
    relationships: list[dict[str, Any]] | None = None,
    exclude_pesticide_specs: bool = False,
    prioritize_soil_cultivation: bool = False,
    pest_profile_only: bool = False,
    target_subjects: list[dict[str, Any]] | None = None,
    query: str = "",
    max_specs: int | None = None,
) -> list[dict[str, str]]:
    """Tổng hợp và gộp trùng bảng thông số chính (gộp mùa vụ cùng chỉ tiêu)."""
    merged_order: list[tuple[str, str]] = []
    merged_vals: dict[tuple[str, str], list[str]] = {}
    spec_kind: dict[tuple[str, str], str] = {}
    p_focus = pest_focus or set()
    c_subjects = crop_subjects or set()
    w_phases = {_canon_cult_phase(p) for p in (wanted_phases or ()) if str(p or "").strip()}

    canon_name_by_compact: dict[str, str] = {}
    for ts in target_subjects or []:
        t_ten = str(ts.get("ten") or "").strip()
        if not t_ten:
            continue
        tc = str(ts.get("compact") or _compact_alnum_vi(t_ten))
        if tc:
            canon_name_by_compact[tc] = t_ten
        for al in ts.get("aliases") or []:
            ac = _compact_alnum_vi(al)
            if len(ac) >= 3 and ac not in canon_name_by_compact:
                canon_name_by_compact[ac] = t_ten

    def _add_spec(subject: str, label: str, value: str, *, kind: str = "") -> None:
        s_clean = (subject or "").strip()
        if s_clean and canon_name_by_compact:
            sc_comp = _compact_alnum_vi(s_clean)
            if sc_comp in canon_name_by_compact:
                s_clean = canon_name_by_compact[sc_comp]
        l_clean = (label or "").strip()
        # Normalize synonym yield labels so "Năng suất trung bình" merges with "Năng suất" (T1_01)
        _l_norm = norm_vi_key(l_clean)
        if _l_norm in {"năng suất trung bình", "năng suất bình quân"}:
            l_clean = "Năng suất"
        v_clean = _clean_spec_value(value)
        if not l_clean or not v_clean or _PLACEHOLDER_VAL_RE.match(v_clean):
            return
        if parent_crop_noise and not s_clean.endswith("(hướng dẫn chung loài gốc)") and norm_vi_key(s_clean) in parent_crop_noise:
            return
        key = (s_clean, l_clean)
        if key not in merged_vals:
            merged_vals[key] = []
            merged_order.append(key)
            if kind:
                spec_kind[key] = kind
        _add_canonical_spec_value(merged_vals[key], v_clean)

    has_focused_variety_facts = bool(variety_surfaces) and any(
        any(
            re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(str(f.get("subject_name") or "")))
            or _compact_alnum_vi(vs) == _compact_alnum_vi(str(f.get("subject_name") or ""))
            for vs in variety_surfaces
        )
        for f in facts
        if not f.get("source_quarantined")
    )
    has_matching_pest_facts = (not exclude_pesticide_specs) and bool(p_focus) and any(
        str(f.get("fact_type") or "") == "HuongDanDacTri"
        and _matches_pest_focus(" ".join(str(x) for x in (f.get("target_pests") or [])), p_focus)
        and (scope is None or _is_subject_in_scope(str(f.get("subject_name") or ""), scope, subj_key=str(f.get("subject_key") or ""), relationships=relationships))
        for f in facts
        if not f.get("source_quarantined")
    )
    has_matching_phase_steps = bool(w_phases) and any(
        str(f.get("fact_type") or "") == "BuocCanhTac"
        and bool(
            (
                ({_canon_cult_phase(str(f.get("phase") or ""))} if str(f.get("phase") or "").strip() else set())
                | {_canon_cult_phase(p) for p in _detect_phase_intents(str(f.get("summary") or ""))}
            )
            & w_phases
        )
        and (scope is None or _is_subject_in_scope(str(f.get("subject_name") or ""), scope, subj_key=str(f.get("subject_key") or ""), relationships=relationships))
        for f in facts
        if not f.get("source_quarantined")
    )

    var_bct_facts = (
        [
            f for f in facts
            if not f.get("source_quarantined")
            and str(f.get("fact_type") or "") == "BuocCanhTac"
            and any(
                re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(str(f.get("subject_name") or "")))
                or _compact_alnum_vi(vs) == _compact_alnum_vi(str(f.get("subject_name") or ""))
                for vs in variety_surfaces
            )
        ]
        if variety_surfaces
        else []
    )
    var_bct_count = len(var_bct_facts)
    has_var_bct = var_bct_count > 0
    var_bct_phases = {
        _canon_cult_phase(str(f.get("phase") or ""))
        for f in var_bct_facts
        if str(f.get("phase") or "").strip()
    }
    allow_partial_parent_bct = bool(
        variety_surfaces
        and 0 < var_bct_count < 3
        and prioritize_soil_cultivation
        and not w_phases
    )
    parent_fallback_bct_phases_added: set[str] = set()
    parent_fallback_spec_keys: set[tuple[str, str]] = set()
    _PARTIAL_PARENT_ALLOWED_PHASES = {
        "thoi_vu", "lam_dat", "nhan_giong", "nuoc", "thu_hoach", "cham_soc",
    }
    has_var_dt = bool(variety_surfaces) and any(
        str(f.get("fact_type") or "") == "HuongDanDacTri"
        and any(
            re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(str(f.get("subject_name") or "")))
            or _compact_alnum_vi(vs) == _compact_alnum_vi(str(f.get("subject_name") or ""))
            for vs in variety_surfaces
        )
        for f in facts
        if not f.get("source_quarantined")
    )
    allow_parent_fallback = bool(variety_surfaces and not has_focused_variety_facts)
    for f in facts:
        if f.get("source_quarantined"):
            continue
        subj = str(f.get("subject_name") or "").strip()
        subj_key = str(f.get("subject_key") or "")
        is_parent_fallback_fact = False
        forced_phase = ""
        is_parent_crop_row = bool(parent_crop_noise and norm_vi_key(subj) in parent_crop_noise)
        if is_parent_crop_row:
            ftype_chk = str(f.get("fact_type") or "")
            trait_chk = norm_vi_key(str(f.get("trait_name") or ""))
            is_pest_obs = ftype_chk == "QuanSatTinhTrang" and any(
                kw in trait_chk for kw in ("kháng", "chống chịu", "sâu", "bệnh", "nhiễm", "dịch hại")
            )
            missing_this_facet = (
                (ftype_chk == "BuocCanhTac" and not has_var_bct)
                or (ftype_chk == "HuongDanDacTri" and not has_var_dt)
                or (is_pest_obs and not has_focused_variety_facts)
            )
            partial_phase_allowed = False
            if ftype_chk == "BuocCanhTac" and allow_partial_parent_bct and len(parent_fallback_bct_phases_added) < 4:
                fb_summ = str(f.get("summary") or "").strip()
                fb_phase_raw = _canon_cult_phase(str(f.get("phase") or ""))
                fb_inferred = ({fb_phase_raw} if fb_phase_raw else set()) | {
                    _canon_cult_phase(p) for p in _detect_phase_intents(fb_summ)
                }
                fb_cand_phase = fb_phase_raw if fb_phase_raw in _PARTIAL_PARENT_ALLOWED_PHASES else ""
                if not fb_cand_phase:
                    for cp in ("thoi_vu", "lam_dat", "nhan_giong", "nuoc", "thu_hoach", "cham_soc"):
                        if cp in fb_inferred:
                            fb_cand_phase = cp
                            break
                if (
                    fb_summ
                    and not _PLACEHOLDER_VAL_RE.match(fb_summ)
                    and len(fb_summ) >= 20
                    and fb_cand_phase
                    and not (fb_inferred & var_bct_phases)
                    and fb_cand_phase not in parent_fallback_bct_phases_added
                ):
                    parent_fallback_bct_phases_added.add(fb_cand_phase)
                    partial_phase_allowed = True
                    forced_phase = fb_cand_phase
            if (
                ((allow_parent_fallback or missing_this_facet) and (ftype_chk in {"BuocCanhTac", "HuongDanDacTri"} or is_pest_obs))
                or partial_phase_allowed
            ):
                is_parent_fallback_fact = True
                subj = f"{subj} (hướng dẫn chung loài gốc)"
            elif _is_parent_noise_line(subj, variety_surfaces, parent_crop_noise):
                continue
        if not is_parent_fallback_fact:
            if scope is not None and not _is_subject_in_scope(subj, scope, subj_key=subj_key, relationships=relationships):
                continue
            if has_focused_variety_facts and not any(
                re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(subj))
                or _compact_alnum_vi(vs) == _compact_alnum_vi(subj)
                for vs in variety_surfaces
            ):
                continue
        ftype = str(f.get("fact_type") or "")
        if ftype == "QuanSatTinhTrang":
            trait = str(f.get("trait_name") or "").strip()
            rv = str(f.get("raw_value") or "").strip()
            ur = str(f.get("unit_raw") or "").strip()
            val = _format_value_with_unit(rv, ur)
            season = str(f.get("season") or "").strip()
            if has_matching_pest_facts and not _matches_pest_focus(f"{trait} {val}", p_focus):
                continue
            if pest_profile_only and not any(
                kw in norm_vi_key(trait)
                for kw in ("kháng", "chống chịu", "sâu", "bệnh", "nhiễm", "rầy", "đạo ôn", "bạc lá", "dịch hại")
            ):
                continue
            if val and trait:
                val = re.sub(r"(\d)\s*[–—-]\s*từ\s+(\d)", r"\1 – \2", val, flags=re.IGNORECASE)
                val = annotate_agronomic_scale(trait, val)
                if season and season.lower() not in val.lower():
                    val = f"{val} ({season})"
                _add_spec(subj, trait, val)
        elif ftype == "HuongDanDacTri":
            if exclude_pesticide_specs:
                continue
            pests_list = [str(x) for x in (f.get("target_pests") or []) if x]
            if has_matching_pest_facts and not _matches_pest_focus(" ".join(pests_list), p_focus):
                continue
            pests = ", ".join(pests_list)
            mats = ", ".join(str(x) for x in (f.get("materials") or []) if x)
            dosage = str(f.get("dosage_text") or "").strip()
            timing = str(f.get("timing_text") or "").strip()
            val = " — ".join(p for p in [f"Thuốc/hoạt chất: {mats}" if mats else "", dosage, timing, format_banned_bvtv_warning(f)] if p)
            if val:
                _add_spec(subj, f"Phòng trừ {pests}" if pests else "Hướng dẫn đặc trị", val)
        elif ftype == "BuocCanhTac":
            if has_matching_pest_facts and not w_phases:
                continue
            summary = str(f.get("summary") or "").strip()
            if not summary or _PLACEHOLDER_VAL_RE.match(summary):
                continue
            step_phase = _canon_cult_phase(str(f.get("phase") or ""))
            inferred_phases = ({step_phase} if step_phase else set()) | {
                _canon_cult_phase(p) for p in _detect_phase_intents(summary)
            }
            if has_matching_phase_steps and not (inferred_phases & w_phases):
                continue
            val = summary.rstrip(" .")
            summ_norm = norm_vi_key(summary)
            extra_mats = [
                str(m).strip()
                for m in (f.get("materials") or [])
                if str(m or "").strip() and norm_vi_key(str(m)) not in summ_norm
            ]
            if extra_mats:
                val = f"{val} — Vật tư: {', '.join(extra_mats)}"
            avoid_mats = [str(m).strip() for m in (f.get("avoid_materials") or []) if str(m or "").strip()]
            if avoid_mats and f"tránh: {norm_vi_key(', '.join(avoid_mats))}" not in summ_norm:
                val = f"{val} — Tránh: {', '.join(avoid_mats)}"
            warn_bct = format_banned_bvtv_warning(f)
            if warn_bct:
                val = f"{val} — {warn_bct}"
            chosen_phase = ""
            if forced_phase:
                chosen_phase = forced_phase
            elif step_phase and (not w_phases or step_phase in w_phases):
                chosen_phase = step_phase
            elif w_phases and (inferred_phases & w_phases):
                chosen_phase = min(inferred_phases & w_phases)
            elif step_phase:
                chosen_phase = step_phase
            elif inferred_phases:
                chosen_phase = min(inferred_phases)
            label = _PHASE_LABELS_VI.get(chosen_phase, "Kỹ thuật canh tác")
            subj_out = subj or "Canh tác"
            if is_parent_fallback_fact:
                parent_fallback_spec_keys.add((subj_out, label))
            _add_spec(subj_out, label, val, kind="BuocCanhTac")

    for tp in table_points:
        cells = [c.strip() for c in tp.split(" — ") if ":" in c]
        if not cells:
            continue
        # F-12: Split flattened multi-row table lines strictly on STT / Tên giống boundaries
        # so attributes from one variety (e.g. OM5451) never spill into the last row's subject (e.g. ST25).
        logical_rows: list[tuple[str, str, list[tuple[str, str]]]] = []
        row_subj = ""
        row_crop_hint = ""
        pairs: list[tuple[str, str]] = []
        for c in cells:
            k, v = c.split(":", 1)
            k, v = k.strip(), v.strip()
            if re.match(r"^(?:STT|TT)$", k, re.IGNORECASE):
                if row_subj or pairs:
                    logical_rows.append((row_subj, row_crop_hint, pairs))
                row_subj = ""
                row_crop_hint = ""
                pairs = []
            elif re.match(r"^Tên giống(?:\s+lúa)?$", k, re.IGNORECASE):
                if row_subj and pairs:
                    logical_rows.append((row_subj, row_crop_hint, pairs))
                    pairs = []
                row_subj = v
                row_crop_hint = norm_vi_key(k)
            elif not _PLACEHOLDER_VAL_RE.match(v):
                pairs.append((k, v))
        if row_subj or pairs:
            logical_rows.append((row_subj, row_crop_hint, pairs))

        c_surfs_k = scope["crop_surfaces"] if scope else set()
        for r_subj, r_crop_hint, r_pairs in logical_rows:
            col_matches_crop = bool(
                scope
                and not scope["variety_surfaces"]
                and any(re.search(rf"(?<!\w){re.escape(cs)}(?!\w)", r_crop_hint) for cs in c_surfs_k)
            )
            if scope is not None and r_subj and not (
                _is_subject_in_scope(r_subj, scope, relationships=relationships) or col_matches_crop
            ):
                continue
            if r_subj or r_pairs:
                for k, v in r_pairs:
                    _add_spec(r_subj or "Giống cây", k, v)

    ordered_keys = merged_order
    if target_subjects and len(target_subjects) >= 2 and len(merged_order) > 1:
        def _multi_prio(pair: tuple[str, str], idx_o: int) -> tuple[int, int]:
            return (_query_trait_priority(query, pair[1], spec_kind.get(pair, ""), target_subjects), idx_o)

        prio_keys = [
            p for _, p in sorted(
                enumerate(merged_order),
                key=lambda item: _multi_prio(item[1], item[0]),
            )
        ]
        t_buckets: dict[int, list[tuple[str, str]]] = {i: [] for i in range(len(target_subjects))}
        other_keys: list[tuple[str, str]] = []
        for pair in prio_keys:
            matched_idx = next(
                (i for i, ts in enumerate(target_subjects) if _subject_matches_target(pair[0], "", ts)),
                None,
            )
            if matched_idx is not None:
                t_buckets[matched_idx].append(pair)
            else:
                other_keys.append(pair)
        grouped_keys: list[tuple[str, str]] = []
        for i in range(len(target_subjects)):
            grouped_keys.extend(t_buckets[i])
        grouped_keys.extend(other_keys)
        ordered_keys = grouped_keys
    elif target_subjects and len(target_subjects) == 1 and query and len(merged_order) > 1:
        def _single_prio(pair: tuple[str, str], idx_o: int) -> tuple[int, int, int]:
            if pair in parent_fallback_spec_keys or pair[0].endswith("(hướng dẫn chung loài gốc)"):
                return (3, 0, idx_o)
            tp = _query_trait_priority(query, pair[1], spec_kind.get(pair, ""), target_subjects)
            if tp == 0:
                return (0, 0, idx_o)
            if prioritize_soil_cultivation:
                lbl_n = norm_vi_key(pair[1])
                if spec_kind.get(pair) == "BuocCanhTac" or _SOIL_ENV_DENSITY_SPEC_RE.search(lbl_n):
                    return (1, 0, idx_o)
                if _MORPHOLOGY_SPEC_RE.search(lbl_n):
                    return (2, 1, idx_o)
            return (1, tp, idx_o)

        ordered_keys = [
            p for _, p in sorted(
                enumerate(merged_order),
                key=lambda item: _single_prio(item[1], item[0]),
            )
        ]
    elif prioritize_soil_cultivation and len(merged_order) > 1:
        def _spec_prio(pair: tuple[str, str], idx_o: int) -> tuple[int, int]:
            if pair in parent_fallback_spec_keys or pair[0].endswith("(hướng dẫn chung loài gốc)"):
                return (2, idx_o)
            lbl_n = norm_vi_key(pair[1])
            if spec_kind.get(pair) == "BuocCanhTac" or _SOIL_ENV_DENSITY_SPEC_RE.search(lbl_n):
                return (0, idx_o)
            if _MORPHOLOGY_SPEC_RE.search(lbl_n):
                return (3, idx_o)
            return (1, idx_o)

        ordered_keys = [
            p for _, p in sorted(
                enumerate(merged_order),
                key=lambda item: _spec_prio(item[1], item[0]),
            )
        ]

    out: list[dict[str, str]] = []
    slice_keys = ordered_keys if max_specs is None else ordered_keys[:max_specs]
    for subj, lbl in slice_keys:
        vals = merged_vals[(subj, lbl)]
        out.append({
            "subject": subj,
            "label": lbl,
            "value": "; ".join(vals),
        })
    has_crop_subj = any(norm_vi_key(r["subject"]) in c_subjects for r in out)
    has_non_crop_subj = any(norm_vi_key(r["subject"]) not in c_subjects for r in out)
    if has_crop_subj and has_non_crop_subj:
        for r in out:
            if norm_vi_key(r["subject"]) in c_subjects:
                r["subject"] = f"{r['subject']} (hướng dẫn chung)"
    return out


def _group_paragraphs(sentences: list[str], *, max_per_para: int = 3) -> list[str]:
    cleaned = [_ensure_period(s) for s in sentences if s and s.strip()]
    if not cleaned:
        return []
    paras: list[str] = []
    buf: list[str] = []
    for s in cleaned:
        is_standalone = bool(
            re.match(r"^(?:Lưu ý(?:\s+dữ\s+liệu|\s+phạm\s+vi|\s+đánh\s+đổi|\s+suy\s+luận)?\s*:|\[Cảnh báo pháp lý)", s, re.IGNORECASE)
        )
        if is_standalone:
            if buf:
                paras.append(" ".join(buf))
                buf = []
            paras.append(s)
            continue
        buf.append(s)
        if len(buf) >= max_per_para:
            paras.append(" ".join(buf))
            buf = []
    if buf:
        paras.append(" ".join(buf))
    return paras


def _is_broken_fragment(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    if re.match(r"^\(\d{4}[a-z]?\)", s):
        return True
    first = s[0]
    return first.islower()


def _format_global_overview(
    query: str,
    communities: list[dict[str, Any]],
    crop_groups: list[dict[str, Any]],
    variety_surfaces: set[str],
    entities: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Tổng hợp câu trả lời toàn kho từ :NhomCay và :CongDong (100% động từ Neo4j, không danh sách cứng)."""
    qn = norm_vi_key(query or "")
    generic_stops = {
        "cây", "giống", "cây trồng", "nhóm cây", "sâu bệnh", "bệnh hại", "sâu hại",
    }
    topic_surfaces: set[str] = {vs for vs in variety_surfaces if len(vs) >= 2 and vs not in generic_stops}

    for e in entities:
        lbl = str(e.get("label") or "")
        ek = str(e.get("entity_key") or "")
        if not (
            lbl in {"CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh"}
            or _is_crop_key(ek)
            or _is_variety_key(ek)
            or ek.startswith("saubenh:")
        ):
            continue
        names = [
            str(e.get("ten") or ""),
            str(e.get("ten_chinh") or ""),
            *(str(a) for a in (e.get("cach_goi") or [])),
        ]
        for nm in names:
            sn = norm_vi_key(nm)
            if len(sn) >= 2 and sn not in generic_stops and re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", qn):
                topic_surfaces.add(sn)

    for c in communities:
        for field in ("target_entities", "sau_benh_chinh"):
            for item in c.get(field) or []:
                sn = norm_vi_key(str(item or ""))
                if len(sn) >= 2 and sn not in generic_stops and re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", qn):
                    topic_surfaces.add(sn)

    matched_groups: list[dict[str, Any]] = []
    if not topic_surfaces and crop_groups:
        for g in crop_groups:
            gn = norm_vi_key(str(g.get("ten") or ""))
            if len(gn) < 3 or gn in generic_stops:
                continue
            gn_no_prefix = re.sub(r"^nhóm\s+", "", gn).strip()
            candidates_g = [gn] + ([gn_no_prefix] if len(gn_no_prefix) >= 3 and gn_no_prefix not in generic_stops else [])
            if any(re.search(rf"(?<!\w){re.escape(cg)}(?!\w)", qn) for cg in candidates_g):
                matched_groups.append(g)

    has_specific_topic = bool(topic_surfaces)

    if not has_specific_topic and crop_groups:
        display_groups = matched_groups or crop_groups
        group_names = [g["ten"] for g in display_groups if g.get("ten")]
        top_names_str = ", ".join(group_names)
        total_crops = sum(int(g.get("crop_count") or 0) for g in display_groups)
        total_vars = sum(int(g.get("variety_count") or 0) for g in display_groups)
        if matched_groups:
            p1 = (
                f"Trong kho tri thức WikiCrop, nhóm {top_names_str} gồm {total_crops} lượt cây trồng"
                f" và {total_vars} lượt giống cây liên kết."
            )
        else:
            p1 = (
                f"Kho tri thức WikiCrop phân loại hệ thống cây trồng thành {len(group_names)} nhóm canh tác chính"
                f" ({total_crops} lượt cây trồng và {total_vars} lượt giống cây liên kết): {top_names_str}."
            )
        highlights: list[str] = []
        for g in display_groups:
            samples = ", ".join(g.get("sample_crops") or [])
            if samples:
                highlights.append(f"nhóm {g['ten']} ({samples})")
        paras = [p1]
        if highlights:
            if len(highlights) <= 5:
                paras.append(f"Các cây trồng trực thuộc theo từng nhóm gồm: {'; '.join(highlights)}.")
            else:
                for start_i in range(0, len(highlights), 5):
                    chunk = highlights[start_i:start_i + 5]
                    end_i = start_i + len(chunk)
                    paras.append(
                        f"Chi tiết cây trồng theo từng nhóm ({start_i + 1}–{end_i}/{len(highlights)}): {'; '.join(chunk)}."
                    )

        comm_titles = [
            str(c.get("tieu_de") or "").strip()
            for c in communities[:4]
            if str(c.get("tieu_de") or "").strip()
        ]
        if comm_titles and not matched_groups:
            paras.append(f"Các cụm chủ đề nổi bật trong đồ thị bao gồm: {', '.join(comm_titles)}.")

        specs: list[dict[str, str]] = []
        for g in display_groups:
            samples = ", ".join(g.get("sample_crops") or [])
            val = f"{g.get('crop_count', 0)} cây trồng · {g.get('variety_count', 0)} giống"
            if samples:
                val = f"{val} — Gồm: {samples}"
            specs.append({
                "subject": str(g["ten"]),
                "label": "Quy mô & Cây trực thuộc",
                "value": val,
            })
        return paras, specs

    if communities:
        q_toks = set(_content_tokens(query))
        scored_comms: list[tuple[int, float, dict[str, Any]]] = []
        for c in communities:
            blob = " ".join([
                str(c.get("tieu_de") or ""),
                str(c.get("tom_tat") or ""),
                " ".join(str(x) for x in (c.get("target_entities") or [])),
                " ".join(str(x) for x in (c.get("sau_benh_chinh") or [])),
            ])
            blob_norm = norm_vi_key(blob)
            topic_hits = sum(
                1 for ts in topic_surfaces
                if re.search(rf"(?<!\w){re.escape(ts)}(?!\w)", blob_norm)
            )
            ov = float(len(q_toks & set(_content_tokens(blob))))
            scored_comms.append((topic_hits, ov, c))
        scored_comms.sort(key=lambda item: (-item[0], -item[1]))
        topic_matched = [item for item in scored_comms if item[0] > 0]
        picked_comms = [item[2] for item in topic_matched[:4]]

        paras_topic: list[str] = []
        specs_topic: list[dict[str, str]] = []
        for c in picked_comms:
            title = str(c.get("tieu_de") or "").strip()
            ents_c = ", ".join(str(x) for x in (c.get("target_entities") or [])[:6] if x)
            pests_c = ", ".join(str(x) for x in (c.get("sau_benh_chinh") or [])[:4] if x)
            tech_c = ", ".join(str(x) for x in (c.get("ky_thuat_chinh") or [])[:4] if x)
            raw_summ = str(c.get("tom_tat") or "").strip()
            if re.match(r"^Bao\s+gồm\s+\d+\s+nút\s+liên\s+kết\s+quanh\s*:", raw_summ, re.IGNORECASE):
                summary_bits: list[str] = []
                if ents_c:
                    summary_bits.append(f"Cụm chủ đề liên quan gồm các đối tượng chính như {ents_c}")
                if pests_c:
                    summary_bits.append(f"các sâu bệnh thường gặp gồm {pests_c}")
                if tech_c:
                    summary_bits.append(f"và kỹ thuật canh tác trọng tâm gồm {tech_c}")
                if summary_bits and len(paras_topic) < 3:
                    paras_topic.append(_ensure_period("; ".join(summary_bits)))
            else:
                sents = [
                    s for s in _split_complete_sentences(raw_summ, max_sent_chars=300)
                    if not _is_broken_fragment(s)
                ]
                if sents and len(paras_topic) < 3:
                    paras_topic.append(_ensure_period(sents[0]))
            parts = []
            if ents_c:
                parts.append(f"Đối tượng: {ents_c}")
            if pests_c:
                parts.append(f"Sâu bệnh chính: {pests_c}")
            if tech_c:
                parts.append(f"Kỹ thuật: {tech_c}")
            if parts and title:
                specs_topic.append({
                    "subject": title,
                    "label": "Tổng hợp cộng đồng",
                    "value": " — ".join(parts),
                })
        if paras_topic or specs_topic:
            return (paras_topic or [f"Tổng hợp theo {len(specs_topic)} cụm chủ đề liên quan trong đồ thị."]), specs_topic[:8]
    return None


_TEMP_UNIT_RE = re.compile(r"^(?:°\s*c|[o0]\s*c|độ\s*c)$", re.IGNORECASE)
_HAS_TEMP_UNIT_RE = re.compile(r"(?:°\s*c|[o0]\s*c|độ\s*c)(?!\w)", re.IGNORECASE)


def _format_value_with_unit(rv: str, ur: str) -> str:
    rv_c = re.sub(r"\s+", " ", str(rv or "")).strip()
    ur_c = re.sub(r"\s+", " ", str(ur or "")).strip()
    if not rv_c:
        return ""
    if not ur_c:
        return rv_c
    if _TEMP_UNIT_RE.fullmatch(ur_c):
        if _HAS_TEMP_UNIT_RE.search(rv_c):
            return rv_c
        return f"{rv_c} °C"
    rv_low = rv_c.lower()
    ur_low = ur_c.lower()
    ur_base = ur_low.split("/")[0].strip() if "/" in ur_low else ur_low
    unit_dup = bool(
        ur_low in rv_low
        or (ur_base and re.search(rf"\d\s*{re.escape(ur_base)}\b", rv_low) and ("mỗi" in rv_low or "/" in rv_low))
    )
    return rv_c if unit_dup else f"{rv_c} {ur_c}".strip()


def _format_obs_val(fact: dict[str, Any]) -> str:
    val = _format_value_with_unit(str(fact.get("raw_value") or ""), str(fact.get("unit_raw") or ""))
    if not val:
        return ""
    return annotate_agronomic_scale(str(fact.get("trait_name") or ""), val)


def _numeric_yield_score(fact: dict[str, Any]) -> float:
    cu_norm = norm_vi_key(str(fact.get("canonical_unit") or ""))
    cval = fact.get("canonical_value_max")
    if cval is None:
        cval = fact.get("canonical_value_min")
    if cu_norm in {"tấn/ha", "tan/ha"} and cval is not None:
        try:
            cnum = float(cval)
            if cnum > 0:
                return cnum if cnum <= 120.0 else -0.5
        except (TypeError, ValueError):
            pass
    val = fact.get("gia_tri_max")
    if val is None:
        val = fact.get("gia_tri_min")
    ur_norm = norm_vi_key(str(fact.get("unit_raw") or ""))
    rv_norm = norm_vi_key(str(fact.get("raw_value") or ""))
    u_all = f"{cu_norm} {ur_norm} {rv_norm}"
    try:
        num = float(val) if val is not None else -1.0
    except (TypeError, ValueError):
        num = -1.0
    if num < 0:
        nums = re.findall(r"\d+(?:[.,]\d+)?", str(fact.get("raw_value") or ""))
        if nums:
            try:
                num = max(float(n.replace(",", ".")) for n in nums)
            except ValueError:
                num = -1.0
    if num <= 0:
        return -1.0
    if any(u in u_all for u in ("kg/sào", "kg/sao", "kg/công", "kg/cong", "g/", "kg/cây", "kg/cay")):
        return -0.5
    if "kg/rai" in u_all:
        return num / 160.0
    if "kg/ha" in u_all:
        return num / 1000.0
    if "tạ/ha" in u_all or "ta/ha" in u_all:
        return num / 10.0
    if "tấn/ha" in u_all or "tan/ha" in u_all:
        return num if num <= 120.0 else -0.5
    return num if num <= 25.0 else -0.5


def _build_variety_recommendation_answer(
    variety_trait_facts: list[dict[str, Any]],
    wanted_traits: list[str],
    scope: dict[str, Any],
    relationships: list[dict[str, Any]],
    *,
    query: str = "",
    pest_focus: set[str] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    """Xếp hạng và tổng hợp các giống tiêu biểu đáp ứng đồng thời các nhóm tính trạng được hỏi."""
    if not variety_trait_facts or not wanted_traits:
        return [], []
    by_var: dict[str, dict[str, Any]] = {}
    crop_disp = ""
    qn_rec = norm_vi_key(query or "")
    from wikicrop_kg.graph.graphrag_index import (
        evaluate_fact_constraints_strict,
        parse_numeric_constraints,
    )

    num_constraints = parse_numeric_constraints(query or "")
    has_num_constraint = bool(num_constraints)
    constrained_metrics = {str(c.get("metric_hint") or "") for c in num_constraints if c.get("metric_hint")}
    if has_num_constraint and not constrained_metrics:
        for c in num_constraints:
            u_c = str(c.get("unit") or "")
            if u_c in {"tấn/ha", "tạ/ha", "kg/ha"}:
                constrained_metrics.add("nang_suat")
            elif u_c in {"ngày", "tháng"}:
                constrained_metrics.add("thoi_gian_sinh_truong")
            elif u_c == "ph":
                constrained_metrics.add("ph")
            elif u_c == "brix":
                constrained_metrics.add("brix")
    fallback_numeric_best: tuple[float, str, str, str] | None = None
    num_any_passed = False
    raw_pest_focus = pest_focus if pest_focus is not None else _extract_pest_focus(query, [])
    norm_pest_cands: list[str] = []
    for pf in raw_pest_focus:
        pfn = norm_vi_key(pf)
        if not pfn or pfn in _GENERIC_PEST_FOCUS_TERMS or pfn not in qn_rec:
            continue
        # Strip only generic disease/pathogen prefixes ("bệnh ", "nấm "); keep insect headwords ("rầy nâu", "sâu đục thân", "bọ trĩ")
        p_base = re.sub(r"^(?:bệnh|nấm)\s+", "", pfn).strip()
        # Strip trailing generic adjectives accidentally captured by phrase regex (e.g. "rầy nâu tốt" -> "rầy nâu")
        p_base = re.sub(r"\s+(?:tốt|nhất|cao|khá|nhẹ|nặng|mạnh|kém)$", "", p_base).strip()
        if not p_base or p_base in _GENERIC_PEST_FOCUS_TERMS:
            continue
        norm_pest_cands.append(p_base)
    asked_pests: list[str] = []
    seen_p_base: set[str] = set()
    for p_base in sorted(set(norm_pest_cands), key=lambda x: -len(x)):
        if any(p_base in existing for existing in seen_p_base):
            continue
        seen_p_base.add(p_base)
        asked_pests.append(p_base)
    asked_abiotic_kws = [
        kw for kw in ("phèn", "mặn", "hạn", "lạnh", "úng", "ngập", "chua", "đổ ngã", "rét", "nóng")
        if (
            bool(re.search(r"(?<!\w)hạn(?!\s+chế)(?!\w)", qn_rec))
            if kw == "hạn"
            else bool(re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", qn_rec))
        )
    ]
    wants_short_duration = "ngắn ngày" in qn_rec
    for f in variety_trait_facts:
        if f.get("source_quarantined"):
            continue
        subj = str(f.get("subject_name") or "").strip()
        if not subj:
            continue
        f_crop_n = norm_vi_key(str(f.get("crop_name") or ""))
        crop_match_ok = bool(f_crop_n and f_crop_n in scope["crop_surfaces"])
        if not crop_match_ok and not _is_subject_in_scope(subj, scope, subj_key=str(f.get("subject_key") or ""), relationships=relationships):
            continue
        if not crop_disp and f.get("crop_name"):
            crop_disp = str(f.get("crop_name")).strip()
        tf = str(f.get("trait_family") or "").strip()
        trait = str(f.get("trait_name") or "").strip()
        val = _format_obs_val(f)
        if not val or _PLACEHOLDER_VAL_RE.match(val):
            continue
        entry = by_var.setdefault(
            subj,
            {
                "name": subj,
                "crop_name": str(f.get("crop_name") or "").strip(),
                "yield_score": -1.0,
                "yield_vals": [],
                "yield_pairs": [],
                "eating_vals": [],
                "other_sensory_vals": [],
                "duration_vals": [],
                "resist_vals": [],
                "resist_pests_hit": set(),
                "abiotic_vals": [],
                "abiotic_kws_hit": set(),
                "matched_families": set(),
                "ev_count": 0,
            },
        )
        entry["ev_count"] += len(f.get("evidence") or [])
        tn = norm_vi_key(trait)
        vn_val = norm_vi_key(val)
        combo_tn_val = f"{tn} {vn_val}"
        if tf == "nang_suat":
            ysc = _numeric_yield_score(f)
            if has_num_constraint and "nang_suat" in constrained_metrics:
                ns_verdict = evaluate_fact_constraints_strict(f, [c for c in num_constraints if str(c.get("metric_hint") or "") in {"", "nang_suat"}])
                if ns_verdict in {"mismatch", "uncomparable"}:
                    if ysc > 0 and (fallback_numeric_best is None or ysc > fallback_numeric_best[0]):
                        fallback_numeric_best = (ysc, subj, trait or "Năng suất", val)
                    continue
                if ns_verdict in {"contained", "overlap"}:
                    num_any_passed = True
                    entry["num_strict_rank"] = max(int(entry.get("num_strict_rank", 0)), 2 if ns_verdict == "contained" else 1)
            entry["matched_families"].add("nang_suat")
            entry["yield_score"] = max(entry["yield_score"], ysc)
            if not any(norm_vi_key(val) == norm_vi_key(x) for x in entry["yield_vals"]):
                entry["yield_vals"].append(val)
                entry["yield_pairs"].append((ysc, val))
        elif tf == "pham_chat_cam_quan":
            if any(w in tn for w in _NON_EATING_SENSORY_TRAITS):
                entry["other_sensory_vals"].append((trait, val))
            else:
                entry["matched_families"].add("pham_chat_cam_quan")
                prio = 0 if any(w in tn for w in ("chất lượng cơm", "chất lượng xôi", "chất lượng quả", "chất lượng gạo", "chất lượng")) else 1
                entry["eating_vals"].append((prio, trait, val))
        elif tf == "thoi_gian_sinh_truong":
            if has_num_constraint and "thoi_gian_sinh_truong" in constrained_metrics:
                dur_verdict = evaluate_fact_constraints_strict(f, [c for c in num_constraints if str(c.get("metric_hint") or "") in {"", "thoi_gian_sinh_truong"}])
                if dur_verdict in {"mismatch", "uncomparable"}:
                    d_nums = [float(x) for x in re.findall(r"\b(\d{2,3})\b", vn_val) if 40 <= int(x) <= 250]
                    if d_nums:
                        d_min = min(d_nums)
                        if fallback_numeric_best is None or d_min < fallback_numeric_best[0]:
                            fallback_numeric_best = (d_min, subj, trait or "Thời gian sinh trưởng", val)
                    continue
                if dur_verdict in {"contained", "overlap"}:
                    num_any_passed = True
                    entry["num_strict_rank"] = max(int(entry.get("num_strict_rank", 0)), 2 if dur_verdict == "contained" else 1)
            elif wants_short_duration:
                nums_d = [int(x) for x in re.findall(r"\b(\d{2,3})\b", vn_val) if 40 <= int(x) <= 250]
                is_long = "dài ngày" in vn_val or (bool(nums_d) and min(nums_d) > 130)
                is_short = "ngắn" in vn_val or (bool(nums_d) and min(nums_d) <= 115)
                if is_long or not is_short:
                    continue
            entry["matched_families"].add("thoi_gian_sinh_truong")
            entry["duration_vals"].append((trait, val))
        elif tf == "chong_chiu_moi_truong":
            if _is_negative_resistance_val(vn_val):
                continue
            ab_hits = {kw for kw in asked_abiotic_kws if kw in combo_tn_val}
            if asked_abiotic_kws and not ab_hits:
                continue
            entry["matched_families"].add("chong_chiu_moi_truong")
            entry["abiotic_kws_hit"] |= ab_hits
            entry["abiotic_vals"].append((len(ab_hits), trait, val))
        elif tf == "khang_sau_benh":
            if _is_negative_resistance_val(vn_val):
                continue
            if asked_pests and _is_pure_abiotic_val(combo_tn_val) and not any(p in combo_tn_val for p in asked_pests):
                continue
            p_hits = {p for p in asked_pests if p in combo_tn_val}
            entry["matched_families"].add("khang_sau_benh")
            entry["resist_pests_hit"] |= p_hits
            entry["resist_vals"].append((len(p_hits), trait, val))

    if has_num_constraint and constrained_metrics & {"nang_suat", "thoi_gian_sinh_truong"} and not num_any_passed:
        crop_ref = crop_disp or next(iter(scope["crop_surfaces"]), "cây trồng")
        if fallback_numeric_best is not None:
            _sc_b, _vn_b, _lbl_b, _val_b = fallback_numeric_best
            msg = (
                f"Trong WikiCrop hiện không có giống {crop_ref} nào đạt ngưỡng định lượng bạn nêu. "
                f"Giống có giá trị tiệm cận nhất ghi nhận trong kho là {_vn_b} ({_lbl_b}: {_val_b})."
            )
            return [msg], [{"subject": _vn_b, "label": f"{_lbl_b} (tham khảo)", "value": _val_b}]
        return [
            f"Trong WikiCrop hiện chưa ghi nhận giống {crop_ref} nào thỏa mãn ngưỡng định lượng trong câu hỏi."
        ], []

    if not by_var:
        return [], []

    for info in by_var.values():
        if info["yield_pairs"]:
            info["yield_pairs"].sort(key=lambda x: (-x[0], len(x[1])))
            info["yield_vals"] = [v for _sc, v in info["yield_pairs"]]
        if info["eating_vals"]:
            info["eating_vals"].sort(key=lambda x: (x[0], -len(x[2]) if len(x[2]) <= 120 else len(x[2])))
        if info["resist_vals"]:
            info["resist_vals"].sort(key=lambda x: (-x[0], len(x[2])))
        if info["abiotic_vals"]:
            info["abiotic_vals"].sort(key=lambda x: (-x[0], len(x[2])))

    wanted_set = set(wanted_traits)
    crop_label = crop_disp or next(iter(scope["crop_surfaces"]), "cây trồng")

    # Chế độ tách đôi khi người dùng hỏi đồng thời cảm quan (ngon/thơm/dẻo/ngọt/phẩm chất) & năng suất/sản lượng
    qn_dual = norm_vi_key(query)
    _has_sensory_dual_cue = bool(
        re.search(r"\b(?:ngon|thơm|dẻo|ngọt|mùi\s+vị|hương\s+vị|phẩm\s+chất|chất\s+lượng)\b", qn_dual)
    )
    _has_yield_dual_cue = bool(re.search(r"\b(?:năng\s+suất|sản\s+lượng)\b", qn_dual))
    is_dual_superlative = bool(
        _has_sensory_dual_cue
        and _has_yield_dual_cue
        and re.search(r"\b(?:nhất|hàng\s+đầu|dẫn\s+đầu|đâu\s+là)\b", qn_dual)
    )
    if is_dual_superlative and "pham_chat_cam_quan" in wanted_set and "nang_suat" in wanted_set:
        top_quality = sorted(
            [(vname, info) for vname, info in by_var.items() if info["eating_vals"]],
            key=lambda item: (
                int(item[1]["eating_vals"][0][0]),
                -int(item[1]["ev_count"]),
                -len(item[1]["eating_vals"]),
                -float(item[1]["yield_score"]),
                item[0],
            ),
        )[:5]
        top_yield = sorted(
            [(vname, info) for vname, info in by_var.items() if info["yield_vals"] and float(info["yield_score"]) > 0],
            key=lambda item: (-float(item[1]["yield_score"]), -len(item[1]["eating_vals"]), item[0]),
        )[:5]
        if top_quality or top_yield:
            sentences_out: list[str] = []
            specs_out: list[dict[str, str]] = []
            seen_spec: set[tuple[str, str]] = set()

            def _add_spec_once(subj_s: str, lbl_s: str, val_s: str) -> None:
                sk = (norm_vi_key(subj_s), norm_vi_key(lbl_s))
                if val_s and sk not in seen_spec:
                    seen_spec.add(sk)
                    specs_out.append({"subject": subj_s, "label": lbl_s, "value": val_s})

            if top_quality:
                q_items: list[str] = []
                for vname, info in top_quality:
                    _pr, e_trait, e_val = info["eating_vals"][0]
                    parts_q = [e_val]
                    _add_spec_once(vname, e_trait or "Phẩm chất cảm quan", e_val)
                    if info["yield_vals"]:
                        yv = info["yield_vals"][0]
                        parts_q.append(f"năng suất {yv}")
                        _add_spec_once(vname, "Năng suất", yv)
                    q_items.append(f"{vname} ({'; '.join(parts_q)})")
                sentences_out.append(
                    f"Về phẩm chất cảm quan nổi bật trên cây {crop_label}, dữ liệu WikiCrop ghi nhận: {'; '.join(q_items)}."
                )
            if top_yield:
                top_q_names = {vn for vn, _ in top_quality}
                y_items: list[str] = []
                for vname, info in top_yield:
                    yv = info["yield_vals"][0]
                    parts_y = [f"năng suất {yv}"]
                    _add_spec_once(vname, "Năng suất", yv)
                    if info["eating_vals"]:
                        _pr, e_trait, e_val = info["eating_vals"][0]
                        if vname not in top_q_names:
                            parts_y.append(e_val)
                        _add_spec_once(vname, e_trait or "Phẩm chất cảm quan", e_val)
                    y_items.append(f"{vname} ({'; '.join(parts_y)})")
                sentences_out.append(
                    f"Về năng suất cao nhất ghi nhận trong kho tri thức, các giống {crop_label} dẫn đầu gồm: {'; '.join(y_items)}."
                )
            return sentences_out, specs_out

    ranked: list[tuple[int, int, int, float, str, dict[str, Any]]] = []
    for vname, info in by_var.items():
        if asked_pests and "khang_sau_benh" in wanted_set and "khang_sau_benh" in info["matched_families"]:
            # Nếu đã hỏi sâu bệnh cụ thể (đạo ôn, rầy nâu...), hạ ưu tiên giống không nhắc tới sâu bệnh đó
            pass
        hits = len(info["matched_families"] & wanted_set)
        if hits == 0:
            continue
        spec_hits = len(info["resist_pests_hit"]) + len(info["abiotic_kws_hit"])
        has_eating = 1 if ("pham_chat_cam_quan" not in wanted_set or info["eating_vals"]) else 0
        if (
            has_num_constraint
            and (constrained_metrics & {"nang_suat", "thoi_gian_sinh_truong"})
            and not (set(constrained_metrics & {"nang_suat", "thoi_gian_sinh_truong"}) & info["matched_families"])
        ):
            continue
        num_rk = int(info.get("num_strict_rank", 0))
        ranked.append((hits, num_rk * 10 + spec_hits, has_eating, float(info["yield_score"]), vname, info))

    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], -item[3], item[4]))
    if not ranked:
        return [], []

    # Nếu hỏi sâu bệnh cụ thể mà có các giống khớp trực tiếp sâu bệnh đó -> ưu tiên đúng các giống đó
    if asked_pests and "khang_sau_benh" in wanted_set:
        pest_direct = [item for item in ranked if len(item[5]["resist_pests_hit"]) > 0]
        if pest_direct:
            ranked = pest_direct

    full_matches = [item for item in ranked if item[0] == len(wanted_set)]
    picked = full_matches if len(full_matches) >= 2 else ranked

    distinct_crops: list[str] = []
    for _hits, _sh, _eat, _ysc, _vname, info in picked:
        cn_p = str(info.get("crop_name") or "").strip()
        if cn_p and norm_vi_key(cn_p) not in {norm_vi_key(x) for x in distinct_crops}:
            distinct_crops.append(cn_p)
    if len(distinct_crops) >= 2:
        crop_label = f"cây ({', '.join(distinct_crops)})"
    elif distinct_crops:
        crop_label = distinct_crops[0]

    trait_desc_bits: list[str] = []
    if "nang_suat" in wanted_set:
        trait_desc_bits.append("năng suất cao")
    if "pham_chat_cam_quan" in wanted_set:
        trait_desc_bits.append("chất lượng thơm ngon")
    if "thoi_gian_sinh_truong" in wanted_set:
        trait_desc_bits.append("thời gian sinh trưởng ngắn ngày" if wants_short_duration else "thời gian sinh trưởng phù hợp")
    if "chong_chiu_moi_truong" in wanted_set:
        trait_desc_bits.append("chống chịu môi trường")
    if "khang_sau_benh" in wanted_set:
        trait_desc_bits.append(f"kháng {', '.join(asked_pests)}" if asked_pests else "khả năng kháng sâu bệnh")
    trait_phrase = ", ".join(trait_desc_bits) or "các chỉ tiêu đã hỏi"

    summary_items: list[str] = []
    specs_out = []
    for _hits, _sh, _eat, _ysc, vname, info in picked:
        highlights: list[str] = []
        if info["yield_vals"]:
            yv = info["yield_vals"][0]
            highlights.append(f"năng suất {yv}")
            specs_out.append({"subject": vname, "label": "Năng suất", "value": yv})
        if info["eating_vals"]:
            _pr, e_trait, e_val = info["eating_vals"][0]
            highlights.append(e_val)
            specs_out.append({"subject": vname, "label": e_trait or "Chất lượng", "value": e_val})
        if "thoi_gian_sinh_truong" in wanted_set and info["duration_vals"]:
            d_trait, d_val = info["duration_vals"][0]
            highlights.append(f"thời gian sinh trưởng {d_val}")
            specs_out.append({"subject": vname, "label": d_trait or "Thời gian sinh trưởng", "value": d_val})
        if "chong_chiu_moi_truong" in wanted_set and info["abiotic_vals"]:
            seen_ab_lbl: set[str] = set()
            for _sc_a, a_trait, a_val in info["abiotic_vals"][:2]:
                lbl_a = a_trait or "Chống chịu môi trường"
                if norm_vi_key(lbl_a) in seen_ab_lbl:
                    continue
                seen_ab_lbl.add(norm_vi_key(lbl_a))
                highlights.append(f"{lbl_a}: {a_val}")
                specs_out.append({"subject": vname, "label": lbl_a, "value": a_val})
        if "khang_sau_benh" in wanted_set and info["resist_vals"]:
            seen_r_lbl: set[str] = set()
            for _sc_r, r_trait, r_val in info["resist_vals"][:2]:
                lbl_r = r_trait or "Kháng sâu bệnh"
                if norm_vi_key(lbl_r) in seen_r_lbl:
                    continue
                seen_r_lbl.add(norm_vi_key(lbl_r))
                highlights.append(f"{lbl_r}: {r_val}")
                specs_out.append({"subject": vname, "label": lbl_r, "value": r_val})
        summary_items.append(f"{vname} ({'; '.join(highlights)})" if highlights else vname)

    sentences_out = []
    if (
        len(summary_items) <= 15
    ):
        sentences_out.append(
            f"Theo dữ liệu WikiCrop, các giống {crop_label} đáp ứng {trait_phrase} ({len(summary_items)} giống) gồm: {'; '.join(summary_items)}."
        )
    else:
        total_si = len(summary_items)
        for start_i in range(0, total_si, 15):
            chunk = summary_items[start_i:start_i + 15]
            end_i = start_i + len(chunk)
            sentences_out.append(
                f"Các giống {crop_label} đáp ứng {trait_phrase} ({start_i + 1}–{end_i}/{total_si}): {'; '.join(chunk)}."
            )
    if (
        "pham_chat_cam_quan" in wanted_set
        and "khang_sau_benh" in wanted_set
        and any(kw in qn_rec for kw in ("đánh đổi", "danh doi", "ưu nhược", "uu nhuoc", "trade-off"))
    ):
        sentences_out.append(
            "Lưu ý đánh đổi: không có giống nào kháng tuyệt đối mọi sâu bệnh; các giống ưu tiên hương thơm và độ dẻo cao thường chỉ đạt mức kháng trung bình đến khá với một số bệnh hại chính, cần kết hợp quản lý đồng ruộng (mật độ, phân bón cân đối, IPM) để giữ cả chất lượng và an toàn mùa vụ."
        )
    return sentences_out, specs_out


def _build_direct_graph_answers(
    query: str,
    *,
    scope: dict[str, Any],
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
    table_points: list[str],
    taxonomy: list[dict[str, Any]],
    material_usage: list[dict[str, Any]],
    pest_focus: set[str],
    foreign_surfaces: set[str],
    variety_trait_facts: list[dict[str, Any]] | None = None,
    wanted_rec_traits: list[str] | None = None,
    target_subjects: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[dict[str, str]], dict[str, Any]]:
    """Tổng hợp câu trả lời trực tiếp cho phân loại, nguồn gốc/tác giả, luân canh, giống kháng bệnh và hoạt chất."""
    from wikicrop_kg.graph.semantic_router import (
        classify_query_intents_semantic,
        detect_query_aspects_semantic,
        select_relevant_rel_types_semantic,
    )

    qn = norm_vi_key(query or "")
    sem_intents = classify_query_intents_semantic(query, entities=entities)
    sem_aspects = {a for a, _s in detect_query_aspects_semantic(query, entities=entities)}
    wants_taxonomy = ("taxonomy_query" in sem_intents) or ("taxonomy" in sem_aspects)
    wants_cultivation_steps = (
        bool({"season_cultivation", "ecology_adaptation"} & sem_aspects)
        or _has_word_cue(
            qn,
            (
                "canh tác", "kỹ thuật trồng", "kỹ thuật canh tác", "cách trồng",
                "chăm sóc", "bón phân", "tưới", "mật độ", "khoảng cách",
                "thời vụ", "mùa vụ", "gieo sạ", "gieo trồng", "làm đất",
                "thu hoạch", "bảo quản", "đào hố", "lên líp", "cắt tỉa", "nhân giống",
            ),
        )
    )
    qn_no_crop_noun = re.sub(r"\bcây\s+trồng\b", " ", qn)
    wants_cultivation_or_trait = bool(
        {
            "quality_trait",
            "season_cultivation",
            "ecology_adaptation",
            "composition_metrics",
            "pest_resistance",
            "pest_treatment",
        }
        & sem_aspects
    ) or any(
        w in qn_no_crop_noun for w in ("canh tác", "kỹ thuật", "trồng", "chăm sóc", "bón phân", "tưới", "mật độ", "thời vụ", "năng suất", "sinh trưởng")
    )
    wants_soil_env = _has_word_cue(
        qn,
        ("đất", "ph", "môi trường", "khí hậu", "nhiệt độ", "độ ẩm", "mặn", "phèn", "thủy cấp", "điều kiện"),
    )
    wants_origin = ("pedigree_origin" in sem_intents) or ("origin_author" in sem_aspects)
    wants_uses = any(h in qn for h in ("công dụng", "tác dụng", "sử dụng để", "dùng để", "dung de", "làm gì")) or bool(
        re.search(r"\bdùng\s+làm\b(?!\s+(?:gốc\s+ghép|cây\s+chắn\s+gió|cây\s+che\s+bóng|phân\s+xanh))", qn)
    )
    has_non_taxonomy_clause = any(
        (bool(re.search(r"(?<!\w)vị(?!\w)", qn_no_crop_noun)) if w == "vị " else (bool(re.search(rf"(?<!\w){re.escape(w.strip())}(?!\w)", qn_no_crop_noun)) if len(w.strip()) <= 4 else w in qn_no_crop_noun))
        for w in (
            "vì sao", "tại sao", "nguyên nhân", "cơ chế", "hợp chất", "thành phần", "vị ", "đặc điểm",
            "kỹ thuật", "trồng", "chăm sóc", "bón phân", "tưới", "thu hoạch", "canh tác", "phòng trừ",
            "năng suất", "sinh trưởng", "sâu", "bệnh",
        )
    )
    taxonomy_only = (
        wants_taxonomy
        and not wants_cultivation_or_trait
        and not wants_soil_env
        and not wants_uses
        and not has_non_taxonomy_clause
        and not ({"pest_damage", "pesticide_treatment", "bvtv_legality", "variety_list"} & sem_intents)
    )
    wants_cross_rel = (
        ("cropping_system" in sem_aspects)
        or ("cross_crop_rel" in sem_intents)
        or any(
            k in qn
            for k in (
                "chắn gió", "chan gio", "đối chứng", "doi chung",
                "kế nhiệm", "ke nhiem", "thay thế", "luân canh", "xen canh", "trồng xen", "xen với", "cây trồng xen", "gốc ghép",
                "mối liên hệ", "moi lien he", "quan hệ canh tác", "quan he canh tac",
            )
        )
    )
    cross_rel_only = wants_cross_rel and not any(
        (bool(re.search(r"\bph\b", qn)) if h == "ph" else h in qn)
        for h in (
            "sâu", "bệnh", "năng suất", "bón phân", "đất", "ph", "thời vụ", "thuốc",
            "vì sao", "tại sao", "ưu điểm", "nhược điểm", "lợi ích", "mục đích", "kỹ thuật", "chăm sóc",
        )
    )
    wants_pest_treatment = (
        any(w in qn for w in ("phòng trừ", "đặc trị", "thuốc", "hoạt chất", "phun", "liều lượng", "trị bệnh", "diệt", "bảo vệ thực vật", "bvtv"))
        or bool(re.search(r"\btrị\b", qn))
    )
    _qn_no_tillage = re.sub(
        r"\b(?:cày|đào|hố|xới|rạch|mực\s+nước|ngập|rễ(?:\s+ăn)?)\s+sâu\b",
        " ",
        qn,
        flags=re.IGNORECASE,
    )
    wants_any_pest = bool(pest_focus) or wants_pest_treatment or any(
        w in _qn_no_tillage for w in ("sâu", "bệnh", "thuốc", "phòng trừ", "dịch hại", "rầy", "nhện", "nấm", "vi khuẩn", "virus")
    )
    wants_resistant_varieties = (
        bool(pest_focus)
        and not wants_pest_treatment
        and any(w in qn for w in ("giống", "kháng", "chống chịu", "ít nhiễm", "liệt kê", "năng suất"))
    )
    has_plant_focus = bool(scope["variety_surfaces"] or scope["crop_surfaces"])
    has_explicit_active = any(str(e.get("label") or "") == "HoatChatDuongChat" for e in entities)
    has_material_focus = bool(material_usage) and (not has_plant_focus or has_explicit_active or any(str(r.get("rel_type") or "") in {"CUNG_CAP_DUONG_CHAT", "CHUA_HOAT_CHAT"} for r in relationships))

    lead_sentences: list[str] = []
    lead_specs: list[dict[str, str]] = []
    linked_materials: set[str] = set()
    variety_recommendation_only = False

    # 0) Gợi ý giống theo cây trồng & tổ hợp tính trạng (năng suất, phẩm chất, ...)
    has_concrete_var_ent = any(
        str(e.get("label") or "") == "GiongCay" or str(e.get("entity_key") or "").startswith(("variety:", "giongcay:"))
        for e in entities
        if _is_subject_in_scope(str(e.get("ten") or ""), scope, subj_key=str(e.get("entity_key") or ""), relationships=relationships)
    )
    if (
        variety_trait_facts
        and wanted_rec_traits
        and (not scope["variety_surfaces"] or not has_concrete_var_ent)
        and not wants_pest_treatment
        and not wants_taxonomy
        and (not wants_cross_rel or "quality_trait" in sem_aspects or "comparison" in sem_intents)
    ):
        rec_sents, rec_specs = _build_variety_recommendation_answer(
            variety_trait_facts,
            wanted_rec_traits,
            scope,
            relationships,
            query=query,
            pest_focus=pest_focus,
        )
        if rec_sents and rec_specs:
            lead_sentences.extend(rec_sents)
            lead_specs.extend(rec_specs)
            variety_recommendation_only = True

    # 1) Hoạt chất / vật tư BVTV trọng tâm (không nêu tên cây trồng cụ thể)
    if has_material_focus:
        by_mat: dict[str, dict[str, Any]] = {}
        for row in material_usage:
            mn = str(row.get("material_name") or "").strip()
            if not mn:
                continue
            linked_materials.add(norm_vi_key(mn))
            bucket = by_mat.setdefault(mn, {"active_ingredients": [], "products": [], "pests": [], "crops": [], "guides": []})
            for ai in row.get("active_ingredients") or []:
                ais = str(ai).strip()
                if ais and ais not in bucket["active_ingredients"]:
                    bucket["active_ingredients"].append(ais)
                    linked_materials.add(norm_vi_key(ais))
            for p in row.get("linked_products") or []:
                ps = str(p).strip()
                if ps and ps not in bucket["products"]:
                    bucket["products"].append(ps)
                    linked_materials.add(norm_vi_key(ps))
            for sb in row.get("target_pests") or []:
                sbs = str(sb).strip()
                if sbs and sbs not in bucket["pests"]:
                    bucket["pests"].append(sbs)
            subj = str(row.get("subject_name") or "").strip()
            if subj and subj not in bucket["crops"]:
                bucket["crops"].append(subj)
            if row.get("target_pests") or subj:
                bucket["guides"].append(row)

        seen_lead_spec_keys: set[tuple[str, str, str]] = {
            (str(r.get("subject") or ""), str(r.get("label") or ""), str(r.get("value") or ""))
            for r in lead_specs
        }

        def _push_lead_spec(subj_s: str, lbl_s: str, val_s: str) -> None:
            sig_s = (subj_s, lbl_s, val_s)
            if sig_s not in seen_lead_spec_keys:
                seen_lead_spec_keys.add(sig_s)
                lead_specs.append({"subject": subj_s, "label": lbl_s, "value": val_s})

        for mname, info in by_mat.items():
            mn_norm = norm_vi_key(mname)
            dedup_ais = [a for a in info["active_ingredients"] if norm_vi_key(a) != mn_norm]
            ai_txt = ", ".join(dedup_ais)
            dedup_prods = [p for p in info["products"] if norm_vi_key(p) != mn_norm]
            prods_txt = ", ".join(dedup_prods)
            pests_txt = ", ".join(info["pests"])
            crops_txt = ", ".join(info["crops"])
            # Kiểm tra nếu câu hỏi nêu rõ cây/bệnh cụ thể mà hoạt chất chưa có hướng dẫn khớp
            crop_surfs_chk = scope.get("crop_surfaces") or set()
            pest_surfs_chk = {norm_vi_key(x) for x in (pest_focus or set()) if x}
            if (crop_surfs_chk or pest_surfs_chk) and info["guides"]:
                has_match_crop = (not crop_surfs_chk) or any(
                    norm_vi_key(str(g.get("subject_name") or "")) in crop_surfs_chk
                    or any(cs in norm_vi_key(str(g.get("subject_name") or "")) for cs in crop_surfs_chk)
                    for g in info["guides"]
                )
                has_match_pest = (not pest_surfs_chk) or any(
                    any(ps in norm_vi_key(str(sb or "")) for ps in pest_surfs_chk)
                    for g in info["guides"]
                    for sb in (g.get("target_pests") or [])
                )
                if (len(by_mat) < 2 and not (has_match_crop and has_match_pest)) or (len(by_mat) >= 2 and not has_match_crop):
                    canon_crop_names: list[str] = []
                    for ent_c in entities:
                        if str(ent_c.get("label") or "") == "CayTrong":
                            ct_ten = str(ent_c.get("ten") or "").strip()
                            if ct_ten and norm_vi_key(ct_ten) in crop_surfs_chk and ct_ten not in canon_crop_names:
                                canon_crop_names.append(ct_ten)
                    if not canon_crop_names:
                        canon_crop_names = sorted(crop_surfs_chk)
                    canon_pest_names: list[str] = []
                    for ent_p in entities:
                        if str(ent_p.get("label") or "") == "SauBenh":
                            pt_ten = str(ent_p.get("ten") or "").strip()
                            if pt_ten and norm_vi_key(pt_ten) in pest_surfs_chk and pt_ten not in canon_pest_names:
                                canon_pest_names.append(pt_ten)
                    if not canon_pest_names and pest_focus:
                        # Chỉ giữ tên dài nhất không bị bao hàm để tránh lặp "đốm lá vi, đốm lá vi khuẩn"
                        sorted_p = sorted({p.strip() for p in pest_focus if p.strip()}, key=lambda x: (-len(x), x))
                        for sp in sorted_p:
                            sp_n = norm_vi_key(sp)
                            if not any(sp_n in norm_vi_key(kept) for kept in canon_pest_names):
                                canon_pest_names.append(sp)
                    target_desc = " ".join(
                        p for p in [
                            f"phòng trừ {', '.join(canon_pest_names)}" if (canon_pest_names and len(by_mat) < 2) else "",
                            f"trên {', '.join(canon_crop_names)}" if canon_crop_names else "",
                        ]
                        if p
                    )
                    lead_sentences.append(
                        f"Trong WikiCrop chưa ghi nhận hướng dẫn trực tiếp dùng {mname} {target_desc}."
                    )
            parts_sent = [f"Hoạt chất / vật tư {mname}"]
            if ai_txt:
                parts_sent.append(f"chứa hoạt chất {ai_txt}")
            if prods_txt:
                parts_sent.append(f"có trong các sản phẩm {prods_txt}")
            if pests_txt:
                crop_note = f" (ghi nhận trên {crops_txt})" if crops_txt else ""
                parts_sent.append(f"được dùng để phòng trừ: {pests_txt}{crop_note}")
            lead_sentences.append(", ".join(parts_sent).rstrip(".") + ".")
            if ai_txt:
                _push_lead_spec(mname, "Hoạt chất", ai_txt)
            if prods_txt:
                _push_lead_spec(mname, "Sản phẩm chứa hoạt chất", prods_txt)
            var_surfs_chk = scope.get("variety_surfaces") or set()
            scoped_guides = [
                g for g in info["guides"]
                if (
                    (var_surfs_chk and any(vs in norm_vi_key(str(g.get("subject_name") or "")) for vs in var_surfs_chk))
                    or (crop_surfs_chk and any(
                        norm_vi_key(str(g.get("subject_name") or "")) in crop_surfs_chk
                        or any(cs in norm_vi_key(str(g.get("subject_name") or "")) for cs in crop_surfs_chk)
                        for _ in (0,)
                    ))
                )
            ] if (var_surfs_chk or crop_surfs_chk) else []
            guides_for_specs = scoped_guides if (var_surfs_chk or crop_surfs_chk) else info["guides"]
            for g in guides_for_specs:
                subj_g = str(g.get("subject_name") or mname).strip()
                pests_g = ", ".join(str(x) for x in (g.get("target_pests") or []) if x)
                prods_g = ", ".join(str(x) for x in (g.get("linked_products") or []) if x)
                g_warn_payload = {
                    "fact_type": "HuongDanDacTri",
                    "materials": [
                        str(x).strip()
                        for x in (
                            g.get("material_name") or mname,
                            *(g.get("active_ingredients") or ()),
                            *(g.get("linked_products") or ()),
                        )
                        if str(x or "").strip()
                    ],
                    "target_pests": list(g.get("target_pests") or ()),
                    "regulatory_status": g.get("regulatory_status") or "",
                    "banned_materials": list(g.get("banned_materials") or ()),
                }
                warn_g = format_banned_bvtv_warning(g) or format_banned_bvtv_warning(g_warn_payload)
                detail_g = " — ".join(
                    p for p in [
                        f"Thuốc/hoạt chất: {prods_g or mname}",
                        str(g.get("dosage_text") or "").strip(),
                        str(g.get("timing_text") or "").strip(),
                        warn_g,
                    ]
                    if p
                )
                _push_lead_spec(
                    subj_g,
                    f"Phòng trừ {pests_g}" if pests_g else f"Sử dụng {mname}",
                    detail_g,
                )

    # 2) Phân loại sinh học (Họ / Chi / Loài / Bộ / Nhóm cây) — hỗ trợ cả 1 và nhiều đối tượng
    if wants_taxonomy and has_plant_focus:
        multi_ts = target_subjects if (target_subjects and len(target_subjects) >= 2) else None
        asks_same_family = any(k in qn for k in ("cùng họ", "cùng chi", "cùng bộ", "cùng loài"))
        if multi_ts:
            family_by_subj: list[tuple[str, str]] = []
            for ts_item in multi_ts:
                rank_map_i: dict[str, str] = {}
                groups_i: list[str] = []
                parent_disp_i = ""
                for t_row in taxonomy:
                    if _subject_matches_target(str(t_row.get("subject_name") or ""), str(t_row.get("entity_key") or ""), ts_item):
                        if not parent_disp_i and t_row.get("crop_name"):
                            parent_disp_i = str(t_row["crop_name"])
                        for gname in t_row.get("crop_groups") or []:
                            gs = str(gname).strip()
                            if gs and gs not in groups_i:
                                groups_i.append(gs)
                        for tk in t_row.get("taxa") or []:
                            rk = norm_vi_key(str(tk.get("rank") or ""))
                            val = str(tk.get("ten") or "").strip()
                            if rk and val and rk not in rank_map_i:
                                rank_map_i[rk] = val
                if not rank_map_i:
                    for r in relationships:
                        if str(r.get("rel_type") or "") != "THUOC_PHAN_LOAI":
                            continue
                        dk = str(r.get("dst_key") or "")
                        dn = str(r.get("dst_name") or "").strip()
                        if _is_plantae_key(dk) or not dn:
                            continue
                        if not _subject_matches_target(str(r.get("src_name") or ""), str(r.get("src_key") or ""), ts_item):
                            continue
                        parts_dk = dk.split(":", 2)
                        rk = norm_vi_key(parts_dk[1]) if len(parts_dk) >= 3 else infer_taxon_rank(dn)
                        if rk and rk not in rank_map_i:
                            rank_map_i[rk] = dn
                spec_subj_i = str(ts_item["ten"])
                subj_phrase_i = (
                    f"{spec_subj_i} (thuộc cây {parent_disp_i})"
                    if parent_disp_i and norm_vi_key(parent_disp_i) != norm_vi_key(spec_subj_i)
                    else spec_subj_i
                )
                tax_bits_i: list[str] = []
                for rk_s, lbl_l in (("ho", "họ"), ("chi", "chi"), ("loai", "loài"), ("bo", "bộ")):
                    if rk_s in rank_map_i:
                        tax_bits_i.append(f"{lbl_l} {rank_map_i[rk_s]}")
                if groups_i:
                    tax_bits_i.append(f"nhóm {', '.join(groups_i)}")
                if taxonomy_only:
                    for rk_s, lbl_c in (("ho", "Họ thực vật"), ("chi", "Chi"), ("loai", "Tên khoa học (Loài)"), ("bo", "Bộ")):
                        if rk_s in rank_map_i:
                            lead_specs.append({"subject": spec_subj_i, "label": lbl_c, "value": rank_map_i[rk_s]})
                    if groups_i:
                        lead_specs.append({"subject": spec_subj_i, "label": "Nhóm cây trồng", "value": ", ".join(groups_i)})
                else:
                    sub_ranks_i = [
                        f"{lbl_s} {rank_map_i[rk_s]}"
                        for rk_s, lbl_s in (("chi", "Chi"), ("loai", "Loài"), ("bo", "Bộ"))
                        if rk_s in rank_map_i
                    ]
                    if "ho" in rank_map_i:
                        ho_val_i = f"{rank_map_i['ho']} ({' · '.join(sub_ranks_i)})" if sub_ranks_i else rank_map_i["ho"]
                        lead_specs.append({"subject": spec_subj_i, "label": "Họ thực vật", "value": ho_val_i})
                    elif sub_ranks_i:
                        lead_specs.append({"subject": spec_subj_i, "label": "Phân loại thực vật", "value": " · ".join(sub_ranks_i)})
                    if groups_i:
                        lead_specs.append({"subject": spec_subj_i, "label": "Nhóm cây trồng", "value": ", ".join(groups_i)})
                if "ho" in rank_map_i:
                    family_by_subj.append((spec_subj_i, rank_map_i["ho"]))
                if tax_bits_i:
                    lead_sentences.append(f"{spec_subj_i}: thuộc {', '.join(tax_bits_i)}." if subj_phrase_i == spec_subj_i else f"{subj_phrase_i}: thuộc {', '.join(tax_bits_i)}.")
            if asks_same_family and len(family_by_subj) >= 2:
                uniq_fams = list(dict.fromkeys(f for _, f in family_by_subj if f))
                if len(uniq_fams) == 1:
                    lead_sentences.append(f"Kết luận: Các đối tượng trên cùng thuộc họ {uniq_fams[0]}.")
                else:
                    fam_pairs = ", ".join(f"{sn} ({fm})" for sn, fm in family_by_subj)
                    lead_sentences.append(f"Kết luận: Các đối tượng trên không cùng họ thực vật ({fam_pairs}).")
        else:
            rank_map: dict[str, str] = {}
            crop_groups_found: list[str] = []
            subj_display = ""
            parent_crop_display = ""

            v_surfs_t = scope["variety_surfaces"]
            c_surfs_t = scope["crop_surfaces"]
            v_keys_t = scope["variety_keys"]
            c_keys_t = scope["crop_keys"]
            primary_rows = [
                tr for tr in taxonomy
                if str(tr.get("entity_key") or "") in v_keys_t
                or norm_vi_key(str(tr.get("subject_name") or "")) in v_surfs_t
            ]
            if not primary_rows:
                primary_rows = [
                    tr for tr in taxonomy
                    if str(tr.get("entity_key") or "") in c_keys_t
                    or norm_vi_key(str(tr.get("subject_name") or "")) in c_surfs_t
                ]
            if not primary_rows and taxonomy and not v_surfs_t and not c_surfs_t:
                primary_rows = [taxonomy[0]]
            if len(primary_rows) > 1:
                first_subj_n = norm_vi_key(str(primary_rows[0].get("subject_name") or ""))
                first_ek = str(primary_rows[0].get("entity_key") or "")
                primary_rows = [
                    tr for tr in primary_rows
                    if str(tr.get("entity_key") or "") == first_ek
                    or (first_subj_n and norm_vi_key(str(tr.get("subject_name") or "")) == first_subj_n)
                ]

            for t_row in primary_rows:
                if not subj_display and t_row.get("subject_name"):
                    subj_display = str(t_row["subject_name"])
                if not parent_crop_display and t_row.get("crop_name"):
                    parent_crop_display = str(t_row["crop_name"])
                for gname in t_row.get("crop_groups") or []:
                    gs = str(gname).strip()
                    if gs and gs not in crop_groups_found:
                        crop_groups_found.append(gs)
                for tk in t_row.get("taxa") or []:
                    rk = norm_vi_key(str(tk.get("rank") or ""))
                    val = str(tk.get("ten") or "").strip()
                    if rk and val and rk not in rank_map:
                        rank_map[rk] = val
            # Fallback từ edges THUOC_PHAN_LOAI trong relationships (khóa chặt 1 đối tượng, không trộn họ cây B vào loài cây A)
            if not rank_map:
                locked_tax_src_key = ""
                locked_tax_src_norm = ""
                for r in relationships:
                    if str(r.get("rel_type") or "") != "THUOC_PHAN_LOAI":
                        continue
                    dk = str(r.get("dst_key") or "")
                    dn = str(r.get("dst_name") or "").strip()
                    sn = str(r.get("src_name") or "").strip()
                    sk = str(r.get("src_key") or "").strip()
                    if _is_plantae_key(dk) or not dn or not sn:
                        continue
                    if not _is_subject_in_scope(sn, scope, subj_key=sk, relationships=relationships):
                        continue
                    sn_n = norm_vi_key(sn)
                    if not locked_tax_src_key and not locked_tax_src_norm:
                        locked_tax_src_key = sk
                        locked_tax_src_norm = sn_n
                    elif (locked_tax_src_key and sk and sk != locked_tax_src_key) or (locked_tax_src_norm and sn_n != locked_tax_src_norm):
                        continue
                    parts_dk = dk.split(":", 2)
                    rk = norm_vi_key(parts_dk[1]) if len(parts_dk) >= 3 else infer_taxon_rank(dn)
                    if rk and rk not in rank_map:
                        rank_map[rk] = dn
                    if not subj_display:
                        subj_display = sn

            if rank_map or crop_groups_found:
                spec_subj = subj_display or "Cây trồng"
                if parent_crop_display and norm_vi_key(parent_crop_display) != norm_vi_key(spec_subj):
                    subj_phrase = f"{spec_subj} (thuộc cây {parent_crop_display})"
                else:
                    subj_phrase = spec_subj
                tax_bits: list[str] = []
                if "ho" in rank_map:
                    tax_bits.append(f"họ {rank_map['ho']}")
                if "chi" in rank_map:
                    tax_bits.append(f"chi {rank_map['chi']}")
                if "loai" in rank_map:
                    tax_bits.append(f"loài {rank_map['loai']}")
                if "bo" in rank_map:
                    tax_bits.append(f"bộ {rank_map['bo']}")
                if crop_groups_found:
                    tax_bits.append(f"nhóm {', '.join(crop_groups_found)}")

                if taxonomy_only:
                    if "ho" in rank_map:
                        lead_specs.append({"subject": spec_subj, "label": "Họ thực vật", "value": rank_map["ho"]})
                    if "chi" in rank_map:
                        lead_specs.append({"subject": spec_subj, "label": "Chi", "value": rank_map["chi"]})
                    if "loai" in rank_map:
                        lead_specs.append({"subject": spec_subj, "label": "Tên khoa học (Loài)", "value": rank_map["loai"]})
                    if "bo" in rank_map:
                        lead_specs.append({"subject": spec_subj, "label": "Bộ", "value": rank_map["bo"]})
                    if crop_groups_found:
                        lead_specs.append({"subject": spec_subj, "label": "Nhóm cây trồng", "value": ", ".join(crop_groups_found)})
                else:
                    sub_ranks = [
                        f"{lbl_s} {rank_map[rk_s]}"
                        for rk_s, lbl_s in (("chi", "Chi"), ("loai", "Loài"), ("bo", "Bộ"))
                        if rk_s in rank_map
                    ]
                    if "ho" in rank_map:
                        ho_val = f"{rank_map['ho']} ({' · '.join(sub_ranks)})" if sub_ranks else rank_map["ho"]
                        lead_specs.append({"subject": spec_subj, "label": "Họ thực vật", "value": ho_val})
                    elif sub_ranks:
                        lead_specs.append({"subject": spec_subj, "label": "Phân loại thực vật", "value": " · ".join(sub_ranks)})
                    if crop_groups_found:
                        lead_specs.append({"subject": spec_subj, "label": "Nhóm cây trồng", "value": ", ".join(crop_groups_found)})
                if tax_bits:
                    lead_sentences.append(f"Về phân loại thực vật, {subj_phrase} thuộc {', '.join(tax_bits)}.")
                if asks_same_family:
                    lead_sentences.append(
                        "Các tên gọi còn lại trong câu hỏi không được ghi nhận là loài cây trồng cụ thể trong WikiCrop nên chưa thể so sánh cùng họ đầy đủ."
                    )

    # 2b) Điều kiện đất & môi trường sinh thái từ cạnh đồ thị (THICH_HOP_VOI / CHIU_DUOC / NHAY_CAM_VOI)
    if wants_soil_env and has_plant_focus:
        multi_ts_env = target_subjects if (target_subjects and len(target_subjects) >= 2) else None
        if multi_ts_env:
            for ts_e in multi_ts_env:
                env_by_rel_i: dict[str, list[str]] = {"THICH_HOP_VOI": [], "CHIU_DUOC": [], "NHAY_CAM_VOI": []}
                for r in relationships:
                    rt = str(r.get("rel_type") or "")
                    if rt not in env_by_rel_i:
                        continue
                    dn = str(r.get("dst_name") or "").strip()
                    if not dn:
                        continue
                    if _subject_matches_target(str(r.get("src_name") or ""), str(r.get("src_key") or ""), ts_e) and dn not in env_by_rel_i[rt]:
                        env_by_rel_i[rt].append(dn)
                env_spec_parts_i: list[str] = []
                if env_by_rel_i["THICH_HOP_VOI"]:
                    env_spec_parts_i.append(f"Thích hợp: {', '.join(env_by_rel_i['THICH_HOP_VOI'][:8])}")
                if env_by_rel_i["CHIU_DUOC"]:
                    env_spec_parts_i.append(f"Chịu được: {', '.join(env_by_rel_i['CHIU_DUOC'][:5])}")
                if env_by_rel_i["NHAY_CAM_VOI"]:
                    env_spec_parts_i.append(f"Nhạy cảm: {', '.join(env_by_rel_i['NHAY_CAM_VOI'][:5])}")
                if env_spec_parts_i:
                    lead_specs.append({
                        "subject": str(ts_e["ten"]),
                        "label": "Điều kiện đất & môi trường",
                        "value": " — ".join(env_spec_parts_i),
                    })
        else:
            env_by_rel: dict[str, list[str]] = {"THICH_HOP_VOI": [], "CHIU_DUOC": [], "NHAY_CAM_VOI": []}
            env_subj = ""
            v_surfs_e = scope["variety_surfaces"]
            c_surfs_e = scope["crop_surfaces"]
            cand_env_rels = [
                r for r in relationships
                if str(r.get("rel_type") or "") in env_by_rel
                and str(r.get("src_name") or "").strip()
                and str(r.get("dst_name") or "").strip()
                and _is_subject_in_scope(str(r.get("src_name") or ""), scope, subj_key=str(r.get("src_key") or ""), relationships=relationships)
            ]
            var_env_rels = [
                r for r in cand_env_rels
                if v_surfs_e and any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(str(r.get("src_name") or ""))) for vs in v_surfs_e)
            ]
            picked_env_rels = var_env_rels or [
                r for r in cand_env_rels
                if not c_surfs_e or norm_vi_key(str(r.get("src_name") or "")) in c_surfs_e or not v_surfs_e
            ]
            locked_env_norm = ""
            for r in picked_env_rels:
                rt = str(r.get("rel_type") or "")
                dn = str(r.get("dst_name") or "").strip()
                sn = str(r.get("src_name") or "").strip()
                sn_n = norm_vi_key(sn)
                if not locked_env_norm and sn_n:
                    locked_env_norm = sn_n
                elif locked_env_norm and sn_n != locked_env_norm:
                    continue
                if not env_subj:
                    env_subj = sn
                if dn and dn not in env_by_rel[rt]:
                    env_by_rel[rt].append(dn)
            env_subj = env_subj or (next(iter(scope["variety_surfaces"]), "") or next(iter(scope["crop_surfaces"]), "") or "Cây trồng")
            env_sent_parts: list[str] = []
            env_spec_parts: list[str] = []
            if env_by_rel["THICH_HOP_VOI"]:
                th_txt = ", ".join(env_by_rel["THICH_HOP_VOI"][:8])
                env_sent_parts.append(f"thích hợp với {th_txt}")
                env_spec_parts.append(f"Thích hợp: {th_txt}")
            if env_by_rel["CHIU_DUOC"]:
                cd_txt = ", ".join(env_by_rel["CHIU_DUOC"][:5])
                env_sent_parts.append(f"chịu được {cd_txt}")
                env_spec_parts.append(f"Chịu được: {cd_txt}")
            if env_by_rel["NHAY_CAM_VOI"]:
                nc_txt = ", ".join(env_by_rel["NHAY_CAM_VOI"][:5])
                env_sent_parts.append(f"nhạy cảm với {nc_txt}")
                env_spec_parts.append(f"Nhạy cảm: {nc_txt}")
            if env_sent_parts:
                lead_sentences.append(f"Về điều kiện đất và môi trường, {env_subj} {'; '.join(env_sent_parts)}.")
                lead_specs.append({"subject": env_subj, "label": "Điều kiện đất & môi trường", "value": " — ".join(env_spec_parts)})

    # 3) Tác giả chọn tạo / Xuất xứ / Nguồn gốc — tách riêng theo từng đối tượng & từng thế hệ phả hệ
    if wants_origin and has_plant_focus:
        _ORIGIN_REL_TYPES = {
            "DUOC_CHON_TAO_BOI", "CO_XUAT_XU_TU", "CO_NGUON_GOC_TU",
            "LAI_TAO_TU", "CHON_LOC_TU", "THICH_NGHI_TAI",
        }
        _LINEAGE_REL_TYPES = {"CO_NGUON_GOC_TU", "LAI_TAO_TU", "CHON_LOC_TU"}
        pedigree_seed_nodes: list[tuple[str, str]] = []
        visited_pedigree_norms: set[str] = set()

        multi_ts_orig = target_subjects if (target_subjects and len(target_subjects) >= 2) else None
        if multi_ts_orig:
            for ts_o in multi_ts_orig:
                visited_pedigree_norms.add(norm_vi_key(str(ts_o.get("ten") or "")))
                authors_i: list[str] = []
                origins_i: list[str] = []
                lineage_i: list[str] = []
                regions_i: list[str] = []
                for r in relationships:
                    rt = str(r.get("rel_type") or "")
                    if rt not in _ORIGIN_REL_TYPES:
                        continue
                    dn = str(r.get("dst_name") or "").strip()
                    dk = str(r.get("dst_key") or "").strip()
                    if not dn:
                        continue
                    if not _subject_matches_target(str(r.get("src_name") or ""), str(r.get("src_key") or ""), ts_o):
                        continue
                    if rt == "DUOC_CHON_TAO_BOI" and dn not in authors_i:
                        authors_i.append(dn)
                    elif rt == "CO_XUAT_XU_TU" and dn not in origins_i:
                        origins_i.append(dn)
                    elif rt == "THICH_NGHI_TAI" and dn not in regions_i:
                        regions_i.append(dn)
                    elif rt in _LINEAGE_REL_TYPES:
                        if dn not in lineage_i:
                            lineage_i.append(dn)
                        pedigree_seed_nodes.append((dk, dn))
                spec_subj_i = str(ts_o["ten"])
                if authors_i:
                    lead_specs.append({"subject": spec_subj_i, "label": "Tác giả / Đơn vị chọn tạo", "value": ", ".join(authors_i)})
                if origins_i:
                    lead_specs.append({"subject": spec_subj_i, "label": "Xuất xứ", "value": ", ".join(origins_i)})
                if regions_i:
                    lead_specs.append({"subject": spec_subj_i, "label": "Vùng thích nghi", "value": ", ".join(regions_i)})
                if lineage_i:
                    lead_specs.append({"subject": spec_subj_i, "label": "Nguồn gốc lai tạo", "value": ", ".join(lineage_i)})
                subj_bits_i: list[str] = []
                if authors_i:
                    subj_bits_i.append(f"được chọn tạo bởi {', '.join(authors_i)}")
                if origins_i:
                    subj_bits_i.append(f"có xuất xứ tại {', '.join(origins_i)}")
                if lineage_i:
                    subj_bits_i.append(f"có nguồn gốc lai tạo từ {', '.join(lineage_i)}")
                if regions_i:
                    subj_bits_i.append(f"thích nghi tại {', '.join(regions_i)}")
                if subj_bits_i:
                    lead_sentences.append(f"{spec_subj_i} {'; '.join(subj_bits_i)}.")
        else:
            authors: list[str] = []
            origins: list[str] = []
            lineage: list[str] = []
            regions: list[str] = []
            origin_subj = ""
            v_surfs = scope["variety_surfaces"]
            for r in relationships:
                rt = str(r.get("rel_type") or "")
                if rt not in _ORIGIN_REL_TYPES:
                    continue
                sn = str(r.get("src_name") or "").strip()
                sk = str(r.get("src_key") or "")
                dn = str(r.get("dst_name") or "").strip()
                dk = str(r.get("dst_key") or "").strip()
                if not sn or not dn:
                    continue
                if not _is_subject_in_scope(sn, scope, subj_key=sk, relationships=relationships):
                    continue
                if v_surfs and not any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(sn)) for vs in v_surfs):
                    continue
                if not origin_subj:
                    origin_subj = sn
                visited_pedigree_norms.add(norm_vi_key(sn))
                if rt == "DUOC_CHON_TAO_BOI" and dn not in authors:
                    authors.append(dn)
                elif rt == "CO_XUAT_XU_TU" and dn not in origins:
                    origins.append(dn)
                elif rt == "THICH_NGHI_TAI" and dn not in regions:
                    regions.append(dn)
                elif rt in _LINEAGE_REL_TYPES:
                    if dn not in lineage:
                        lineage.append(dn)
                    pedigree_seed_nodes.append((dk, dn))

            # Bổ sung thông tin chọn tạo / xuất xứ ngay trong đoạn văn gốc của đúng đối tượng
            origin_kw = ("chọn tạo", "lai tạo", "tác giả", "kỹ sư", "nhóm nghiên cứu", "xuất xứ", "nguồn gốc")
            origin_text_sents: list[str] = []
            for u in text_units[:8]:
                if u.get("source_quarantined"):
                    continue
                u_title_n = norm_vi_key(str(u.get("page_title") or u.get("trang_nguon") or ""))
                if u_title_n and (v_surfs or scope["crop_surfaces"]):
                    pt_bare = re.sub(r"^(?:cây|giống|kỹ thuật trồng và chăm sóc|danh sách giống|các giống)\s+", "", u_title_n).strip()
                    is_own_page = (
                        (bool(v_surfs) and any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", u_title_n) for vs in v_surfs))
                        or pt_bare in scope["crop_surfaces"]
                        or (
                            slugify_vi(pt_bare) in scope["allowed_crop_slugs"]
                            and not any(slugify_vi(cs) == slugify_vi(pt_bare) and cs != pt_bare for cs in scope["crop_surfaces"])
                        )
                    )
                    if not is_own_page:
                        continue
                txt = str(u.get("resolved_clean_text") or u.get("clean_text") or u.get("noi_dung") or "")
                for s in _split_complete_sentences(txt):
                    cleaned = _clean_prose_sentence(s)
                    if not cleaned or _sentence_has_foreign_plant(cleaned, scope, foreign_surfaces):
                        continue
                    sn_txt = norm_vi_key(cleaned)
                    if re.match(r"^(?:giới\s+plantae|cacloai|bộ\s+[a-z]+;\s*họ\s+)", sn_txt):
                        continue
                    if v_surfs and not any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", sn_txt) for vs in v_surfs):
                        continue
                    if any(kw in sn_txt for kw in origin_kw) and not any(
                        _token_overlap_ratio(cleaned, prev) >= 0.65 for prev in origin_text_sents
                    ):
                        origin_text_sents.append(cleaned)
                        if len(origin_text_sents) >= 2:
                            break
                if len(origin_text_sents) >= 2:
                    break

            lead_sentences.extend(origin_text_sents)
            spec_subj = origin_subj or "Giống / Cây trồng"
            if authors:
                lead_specs.append({"subject": spec_subj, "label": "Tác giả / Đơn vị chọn tạo", "value": ", ".join(authors)})
                if not origin_text_sents:
                    lead_sentences.append(f"{spec_subj} được chọn tạo bởi {', '.join(authors)}.")
            if origins:
                lead_specs.append({"subject": spec_subj, "label": "Xuất xứ", "value": ", ".join(origins)})
                lead_sentences.append(f"{spec_subj} có xuất xứ tại {', '.join(origins)}.")
            if regions:
                lead_specs.append({"subject": spec_subj, "label": "Vùng thích nghi", "value": ", ".join(regions)})
            if lineage:
                lead_specs.append({"subject": spec_subj, "label": "Nguồn gốc lai tạo", "value": ", ".join(lineage)})
                origin_text_join = " ".join(origin_text_sents).lower()
                if not all(li.lower() in origin_text_join for li in lineage):
                    lead_sentences.append(f"{spec_subj} có nguồn gốc lai tạo từ {', '.join(lineage)}.")

        # Duyệt thế hệ tổ tiên (2-hop+) theo chuỗi phả hệ, giữ tách bạch tác giả/nguồn gốc của từng thế hệ
        anc_queue: list[tuple[str, str, int]] = [(dk, dn, 1) for dk, dn in pedigree_seed_nodes if dn]
        while anc_queue:
            anc_key, anc_name, anc_depth = anc_queue.pop(0)
            anc_norm = norm_vi_key(anc_name)
            if not anc_norm or anc_norm in visited_pedigree_norms or anc_depth > 4:
                continue
            visited_pedigree_norms.add(anc_norm)
            anc_authors: list[str] = []
            anc_origins: list[str] = []
            anc_lineage: list[str] = []
            anc_regions: list[str] = []
            for r in relationships:
                rt = str(r.get("rel_type") or "")
                if rt not in _ORIGIN_REL_TYPES:
                    continue
                sn_a = str(r.get("src_name") or "").strip()
                sk_a = str(r.get("src_key") or "").strip()
                dn_a = str(r.get("dst_name") or "").strip()
                dk_a = str(r.get("dst_key") or "").strip()
                if not dn_a:
                    continue
                matches_anc = (
                    (anc_key and sk_a and sk_a == anc_key)
                    or (sn_a and norm_vi_key(sn_a) == anc_norm)
                )
                if not matches_anc:
                    continue
                if rt == "DUOC_CHON_TAO_BOI" and dn_a not in anc_authors:
                    anc_authors.append(dn_a)
                elif rt == "CO_XUAT_XU_TU" and dn_a not in anc_origins:
                    anc_origins.append(dn_a)
                elif rt == "THICH_NGHI_TAI" and dn_a not in anc_regions:
                    anc_regions.append(dn_a)
                elif rt in _LINEAGE_REL_TYPES:
                    if dn_a not in anc_lineage:
                        anc_lineage.append(dn_a)
                    anc_queue.append((dk_a, dn_a, anc_depth + 1))
            if anc_authors:
                lead_specs.append({"subject": anc_name, "label": "Tác giả / Đơn vị chọn tạo", "value": ", ".join(anc_authors)})
            if anc_origins:
                lead_specs.append({"subject": anc_name, "label": "Xuất xứ", "value": ", ".join(anc_origins)})
            if anc_regions:
                lead_specs.append({"subject": anc_name, "label": "Vùng thích nghi", "value": ", ".join(anc_regions)})
            if anc_lineage:
                lead_specs.append({"subject": anc_name, "label": "Nguồn gốc lai tạo", "value": ", ".join(anc_lineage)})
            anc_bits: list[str] = []
            if anc_authors:
                anc_bits.append(f"được chọn tạo bởi {', '.join(anc_authors)}")
            if anc_origins:
                anc_bits.append(f"có xuất xứ tại {', '.join(anc_origins)}")
            if anc_lineage:
                anc_bits.append(f"có nguồn gốc lai tạo từ {', '.join(anc_lineage)}")
            if anc_regions:
                anc_bits.append(f"thích nghi tại {', '.join(anc_regions)}")
            if anc_bits:
                lead_sentences.append(f"Ở thế hệ tổ tiên, {anc_name} {'; '.join(anc_bits)}.")

    # 3b) Công dụng / mục đích sử dụng (DUNG_DE)
    if wants_uses and has_plant_focus:
        use_items: list[str] = []
        use_subj = ""
        v_surfs_u = scope["variety_surfaces"]
        for r in relationships:
            if str(r.get("rel_type") or "") != "DUNG_DE":
                continue
            sn = str(r.get("src_name") or "").strip()
            sk = str(r.get("src_key") or "")
            dn = str(r.get("dst_name") or "").strip()
            if not sn or not dn:
                continue
            if not _is_subject_in_scope(sn, scope, subj_key=sk, relationships=relationships):
                continue
            if v_surfs_u and not any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(sn)) for vs in v_surfs_u):
                continue
            if not use_subj:
                use_subj = sn
            if dn not in use_items:
                use_items.append(dn)
        if use_items:
            u_subj_disp = use_subj or "Cây trồng"
            u_txt = ", ".join(use_items)
            lead_sentences.append(f"{u_subj_disp} được dùng để: {u_txt}.")
            lead_specs.append({"subject": u_subj_disp, "label": "Công dụng", "value": u_txt})

    # 3b+) Các quan hệ thuộc tính hướng xuôi cụ thể trên cây/giống (Nhạy cảm, Dưỡng chất, Tài nguyên gen, Bộ phận, Giai đoạn sinh trưởng)
    if has_plant_focus:
        from wikicrop_kg.graph.semantic_router import score_named_prototype_groups
        from wikicrop_kg.web.concept_qa import load_agronomic_concepts

        _af_protos = {
            str(k): tuple(str(p) for p in (v.get("prototypes_vi") or ()) if str(p).strip())
            for k, v in (load_agronomic_concepts().get("aux_intent_prototypes") or {}).items()
            if isinstance(v, dict)
        }
        _af_sc, _af_dense = score_named_prototype_groups(
            query or "",
            _af_protos,
            cache_namespace="af_aux_v75",
            top_k=1,
            use_r2=True,
        )
        _af_thr = 0.24 if _af_dense else 0.16
        _ask_sens = _af_sc.get("crop_sensitivity", 0.0) >= _af_thr
        _ask_nutr = _af_sc.get("crop_nutrition", 0.0) >= _af_thr
        _ask_gen = _af_sc.get("genetic_resource", 0.0) >= _af_thr
        _ask_part = _af_sc.get("plant_part", 0.0) >= _af_thr
        _ask_stage = _af_sc.get("growth_stage", 0.0) >= _af_thr
        _fwd_specs = [
            (_ask_sens, "NHAY_CAM_VOI", "nhạy cảm với các điều kiện", "Nhạy cảm môi trường"),
            (_ask_nutr, "CUNG_CAP_DUONG_CHAT", "cung cấp các dưỡng chất", "Dưỡng chất"),
            (_ask_nutr, "CHUA_HOAT_CHAT", "chứa các dưỡng chất / hoạt chất tự nhiên", "Dưỡng chất / Hoạt chất"),
            (_ask_gen, "CO_TAI_NGUYEN_GEN", "ghi nhận tài nguyên gen", "Tài nguyên gen"),
            (_ask_part, "CO_BO_PHAN", "có các bộ phận", "Bộ phận cây"),
            (_ask_stage, "CO_GIAI_DOAN", "gồm các giai đoạn sinh trưởng", "Giai đoạn sinh trưởng"),
        ]
        _v_surfs_fwd = scope["variety_surfaces"]
        for _want_f, _rt_f, _verb_f, _col_f in _fwd_specs:
            if not _want_f:
                continue
            _by_subj_f: dict[str, list[str]] = {}
            for r_f in relationships:
                if str(r_f.get("rel_type") or "") != _rt_f:
                    continue
                if _rt_f == "CHUA_HOAT_CHAT":
                    _slbls_f = set(r_f.get("src_labels") or ())
                    _sk_chk_f = str(r_f.get("src_key") or "")
                    if not (
                        (_slbls_f & {"CayTrong", "GiongCay", "BoPhanCay"})
                        or _sk_chk_f.startswith(("caytrong:", "giongcay:", "bophancay:"))
                    ):
                        continue
                sn_f = str(r_f.get("src_name") or "").strip()
                sk_f = str(r_f.get("src_key") or "").strip()
                dn_f = str(r_f.get("dst_name") or "").strip()
                if not sn_f or not dn_f:
                    continue
                if not _is_subject_in_scope(sn_f, scope, subj_key=sk_f, relationships=relationships):
                    continue
                if _v_surfs_fwd and not any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(sn_f)) for vs in _v_surfs_fwd):
                    continue
                lst_f = _by_subj_f.setdefault(sn_f, [])
                if dn_f not in lst_f:
                    lst_f.append(dn_f)
            for s_disp_f, vals_f in _by_subj_f.items():
                v_txt_f = ", ".join(vals_f[:16])
                lead_sentences.append(f"Theo đồ thị tri thức, {s_disp_f} {_verb_f}: {v_txt_f}.")
                lead_specs.append({"subject": s_disp_f, "label": _col_f, "value": v_txt_f})

    # 3c) Chủ đề sâu bệnh: tóm tắt cây ký chủ bị hại (BI_HAI_BOI), vật tư đặc trị (DAC_TRI_CHO),
    # triệu chứng (CO_TRIEU_CHUNG), vùng phát sinh (PHAT_SINH_TAI), ký chủ phụ (CO_KY_CHU_PHU)
    if not has_plant_focus or any(
        k in qn
        for k in (
            "triệu chứng", "trieu chung", "dấu hiệu", "dau hieu", "biểu hiện", "bieu hien",
            "phát sinh", "phat sinh", "ký chủ phụ", "ky chu phu",
        )
    ):
        pest_entities_lead: list[tuple[str, str]] = []
        seen_pest_keys_lead: set[str] = set()
        for e in entities:
            if str(e.get("label") or "") == "SauBenh":
                pk_l = str(e.get("entity_key") or "").strip()
                pn_l = str(e.get("ten") or pk_l).strip()
                if pk_l and pn_l and pk_l not in seen_pest_keys_lead:
                    seen_pest_keys_lead.add(pk_l)
                    pest_entities_lead.append((pk_l, pn_l))
                    if len(pest_entities_lead) >= 4:
                        break
        ask_sym_p = any(k in qn for k in ("triệu chứng", "trieu chung", "dấu hiệu", "dau hieu", "biểu hiện"))
        ask_loc_p = any(k in qn for k in ("phát sinh", "phat sinh", "vùng nào", "ở đâu", "địa phương"))
        ask_sec_p = any(k in qn for k in ("ký chủ phụ", "ky chu phu", "ký chủ trung gian", "ky chu trung gian"))
        for pk_l, pn_l in pest_entities_lead:
            hosts_p: list[str] = []
            treats_p: list[str] = []
            syms_p: list[str] = []
            locs_p: list[str] = []
            sec_hosts_p: list[str] = []
            for r in relationships:
                rt_p = str(r.get("rel_type") or "")
                sk_p = str(r.get("src_key") or "")
                dk_p = str(r.get("dst_key") or "")
                sn_p = str(r.get("src_name") or "").strip()
                dn_p = str(r.get("dst_name") or "").strip()
                if dk_p == pk_l and sn_p:
                    if rt_p == "BI_HAI_BOI" and sn_p not in hosts_p:
                        hosts_p.append(sn_p)
                    elif rt_p == "DAC_TRI_CHO" and sn_p not in treats_p:
                        treats_p.append(sn_p)
                if sk_p == pk_l and dn_p:
                    if rt_p == "CO_TRIEU_CHUNG" and dn_p not in syms_p:
                        syms_p.append(dn_p)
                    elif rt_p == "PHAT_SINH_TAI" and dn_p not in locs_p:
                        locs_p.append(dn_p)
                    elif rt_p == "CO_KY_CHU_PHU" and dn_p not in sec_hosts_p:
                        sec_hosts_p.append(dn_p)
            if ask_sec_p and sec_hosts_p:
                sh_txt = ", ".join(sec_hosts_p[:10])
                lead_sentences.append(f"Theo đồ thị tri thức, {pn_l} có ký chủ phụ / trung gian: {sh_txt}.")
                lead_specs.append({"subject": pn_l, "label": "Ký chủ phụ", "value": sh_txt})
            if ask_sym_p and syms_p:
                sy_txt = "; ".join(syms_p[:8])
                lead_sentences.append(f"Triệu chứng của {pn_l}: {sy_txt}.")
                lead_specs.append({"subject": pn_l, "label": "Triệu chứng", "value": sy_txt})
            if ask_loc_p and locs_p:
                lc_txt = ", ".join(locs_p[:10])
                lead_sentences.append(f"Theo đồ thị tri thức, {pn_l} ghi nhận phát sinh tại: {lc_txt}.")
                lead_specs.append({"subject": pn_l, "label": "Vùng phát sinh", "value": lc_txt})
            if hosts_p and not (ask_sec_p and sec_hosts_p) and not has_plant_focus:
                lead_p = f"{pn_l} gây hại trên: {', '.join(hosts_p[:8])}"
                if treats_p and not (ask_sym_p and syms_p) and not (ask_loc_p and locs_p):
                    lead_p += f"; hoạt chất/vật tư đặc trị ghi nhận: {', '.join(treats_p[:6])}"
                lead_p += "."
                lead_sentences.append(lead_p)
                lead_specs.append({"subject": pn_l, "label": "Cây trồng bị hại", "value": ", ".join(hosts_p[:10])})
            if not ask_sym_p and syms_p and not has_plant_focus and len(lead_sentences) < 4:
                lead_specs.append({"subject": pn_l, "label": "Triệu chứng", "value": "; ".join(syms_p[:6])})
            if not ask_loc_p and locs_p and not has_plant_focus:
                lead_sentences.append(f"{pn_l} ghi nhận phát sinh tại: {', '.join(locs_p[:8])}.")
                lead_specs.append({"subject": pn_l, "label": "Vùng phát sinh", "value": ", ".join(locs_p[:8])})
            if not ask_sec_p and sec_hosts_p and not has_plant_focus:
                lead_sentences.append(f"{pn_l} có ký chủ phụ: {', '.join(sec_hosts_p[:8])}.")
                lead_specs.append({"subject": pn_l, "label": "Ký chủ phụ", "value": ", ".join(sec_hosts_p[:8])})

    # 4) Luân canh / Xen canh / Gốc ghép / Chắn gió / Đối chứng / Kế nhiệm
    if wants_cross_rel:
        rel_labels_group = {
            "LUAN_CANH_VOI": ("luân canh với", "Cây trồng luân canh"),
            "XEN_CANH_VOI": ("xen canh với", "Cây trồng xen canh"),
            "LAM_GOC_GHEP_CHO": ("làm gốc ghép cho", "Quan hệ gốc ghép"),
            "HO_TRO_CHAN_GIO": ("hỗ trợ chắn gió cho", "Cây chắn gió"),
            "DOI_CHUNG_VOI": ("đối chứng với", "Giống đối chứng"),
            "KE_NHIEM": ("kế nhiệm", "Giống kế nhiệm"),
            "THAY_THE_CHO": ("thay thế cho", "Thay thế"),
        }
        mentioned_cross_rels: set[str] = set()
        if "gốc ghép" in qn:
            mentioned_cross_rels.add("LAM_GOC_GHEP_CHO")
        if "chắn gió" in qn or "chan gio" in qn:
            mentioned_cross_rels.add("HO_TRO_CHAN_GIO")
        if "đối chứng" in qn or "doi chung" in qn:
            mentioned_cross_rels.add("DOI_CHUNG_VOI")
        if "luân canh" in qn:
            mentioned_cross_rels.add("LUAN_CANH_VOI")
        if any(k in qn for k in ("xen canh", "trồng xen", "xen với")):
            mentioned_cross_rels.add("XEN_CANH_VOI")
        if "kế nhiệm" in qn or "ke nhiem" in qn:
            mentioned_cross_rels.add("KE_NHIEM")
        if "thay thế" in qn:
            mentioned_cross_rels.add("THAY_THE_CHO")
        if not mentioned_cross_rels and "cropping_system" in sem_aspects:
            sem_cross = select_relevant_rel_types_semantic(query, entities=entities) or set()
            mentioned_cross_rels = sem_cross & set(rel_labels_group.keys())
        allowed_cross_rels = mentioned_cross_rels or set(rel_labels_group.keys())

        explicit_vars = [s for s in scope["variety_surfaces"] if re.search(rf"(?<!\w){re.escape(s)}(?!\w)", qn)]
        explicit_crops = [s for s in scope["crop_surfaces"] if re.search(rf"(?<!\w){re.escape(s)}(?!\w)", qn)]
        # Include canonical names + aliases & entity_keys so alias queries ("đậu phộng" -> caytrong:lac / "Lạc") match cross-crop edges (T3_18)!
        _cross_ent_keys: set[str] = set()
        _cross_ent_surfs: set[str] = set()
        for _ce in entities:
            _ce_lbl = str(_ce.get("label") or "")
            if _ce_lbl not in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                continue
            _ce_k = str(_ce.get("entity_key") or "").strip()
            _ce_names = [str(_ce.get("ten") or _ce.get("ten_chinh") or ""), *(str(a) for a in (_ce.get("cach_goi") or _ce.get("aliases") or ()))]
            if any(
                (ns := norm_vi_key(nm)) and re.search(rf"(?<!\w){re.escape(ns)}(?!\w)", qn)
                for nm in _ce_names
            ):
                if _ce_k:
                    _cross_ent_keys.add(_ce_k)
                for nm in _ce_names:
                    ns = norm_vi_key(nm)
                    if ns:
                        _cross_ent_surfs.add(ns)
        query_explicit_surfs = (
            set(explicit_vars)
            | {c for c in explicit_crops if not any(c in v for v in explicit_vars)}
            | _cross_ent_surfs
        ) or set(scope["variety_surfaces"] or scope["crop_surfaces"])
        _pairwise_cross_q = len(query_explicit_surfs) >= 2 and len(_cross_ent_keys) >= 2 and any(
            cue in qn for cue in ("mối liên hệ", "moi lien he", "quan hệ canh tác", "quan he canh tac")
        )
        has_group_cross_ent = any(str(e.get("label") or "") == "NhomCay" for e in entities)

        grouped_partners: dict[tuple[str, str], list[str]] = {}
        incoming_rootstocks: dict[str, list[str]] = {}
        outgoing_grafted: dict[str, list[str]] = {}
        incoming_windbreaks: dict[str, list[str]] = {}
        outgoing_windbreaks: dict[str, list[str]] = {}
        for r in relationships:
            rt = str(r.get("rel_type") or "")
            if rt not in allowed_cross_rels:
                continue
            sk_r = str(r.get("src_key") or "").strip()
            dk_r = str(r.get("dst_key") or "").strip()
            sn = str(r.get("src_name") or "").strip()
            dn = str(r.get("dst_name") or "").strip()
            if not sn or not dn:
                continue
            sn_norm = norm_vi_key(sn)
            dn_norm = norm_vi_key(dn)
            if sn_norm == dn_norm:
                continue
            src_exact = (sn_norm in query_explicit_surfs) or (bool(sk_r) and sk_r in _cross_ent_keys)
            dst_exact = (dn_norm in query_explicit_surfs) or (bool(dk_r) and dk_r in _cross_ent_keys)
            src_sub = {ts for ts in query_explicit_surfs if re.search(rf"(?<!\w){re.escape(ts)}(?!\w)", sn_norm)}
            dst_sub = {ts for ts in query_explicit_surfs if re.search(rf"(?<!\w){re.escape(ts)}(?!\w)", dn_norm)}
            if _pairwise_cross_q:
                src_hit = bool(src_exact or src_sub)
                dst_hit = bool(dst_exact or dst_sub) and not (src_sub == dst_sub and len(src_sub) <= 1)
            elif src_exact or dst_exact:
                src_hit, dst_hit = src_exact, dst_exact
            else:
                src_hit, dst_hit = bool(src_sub), bool(dst_sub)
            if not (src_hit or dst_hit):
                if rt == "LAM_GOC_GHEP_CHO" and has_group_cross_ent:
                    dst_hit = True
                else:
                    continue
            if _pairwise_cross_q and not (src_hit and dst_hit):
                continue
            if rt == "LAM_GOC_GHEP_CHO":
                # Chiều cạnh chuẩn trong KG luôn là (gốc ghép)-[:LAM_GOC_GHEP_CHO]->(cây/giống được ghép)
                if (dst_hit and not src_hit) or (_pairwise_cross_q and src_hit and dst_hit):
                    lst_in = incoming_rootstocks.setdefault(dn, [])
                    if sn not in lst_in:
                        lst_in.append(sn)
                elif src_hit and not dst_hit:
                    lst_out = outgoing_grafted.setdefault(sn, [])
                    if dn not in lst_out:
                        lst_out.append(dn)
                continue
            if rt == "HO_TRO_CHAN_GIO":
                # Chiều cạnh chuẩn trong KG luôn là (cây chắn gió)-[:HO_TRO_CHAN_GIO]->(cây được chắn gió)
                if (dst_hit and not src_hit) or (_pairwise_cross_q and src_hit and dst_hit):
                    lst_wb_in = incoming_windbreaks.setdefault(dn, [])
                    if sn not in lst_wb_in:
                        lst_wb_in.append(sn)
                elif src_hit and not dst_hit:
                    lst_wb_out = outgoing_windbreaks.setdefault(sn, [])
                    if dn not in lst_wb_out:
                        lst_wb_out.append(dn)
                continue
            subj_disp_r = sn if src_hit else dn
            partner = dn if src_hit else sn
            if partner and norm_vi_key(partner) != norm_vi_key(subj_disp_r):
                lst = grouped_partners.setdefault((rt, subj_disp_r), [])
                if partner not in lst:
                    lst.append(partner)

        for dst_disp, srcs in incoming_rootstocks.items():
            s_str = ", ".join(srcs)
            lead_sentences.append(f"Các giống/cây được dùng làm gốc ghép cho {dst_disp} gồm: {s_str}.")
            lead_specs.append({"subject": dst_disp, "label": "Giống / cây làm gốc ghép", "value": s_str})
        for src_disp, dsts in outgoing_grafted.items():
            d_str = ", ".join(dsts)
            lead_sentences.append(f"{src_disp} được dùng làm gốc ghép cho: {d_str}.")
            lead_specs.append({"subject": src_disp, "label": "Làm gốc ghép cho", "value": d_str})
        for dst_disp, srcs in incoming_windbreaks.items():
            s_str = ", ".join(srcs)
            lead_sentences.append(f"Các cây hỗ trợ chắn gió cho {dst_disp}: {s_str}.")
            lead_specs.append({"subject": dst_disp, "label": "Cây chắn gió", "value": s_str})
        for src_disp, dsts in outgoing_windbreaks.items():
            d_str = ", ".join(dsts)
            lead_sentences.append(f"{src_disp} hỗ trợ chắn gió cho: {d_str}.")
            lead_specs.append({"subject": src_disp, "label": "Hỗ trợ chắn gió cho", "value": d_str})
        for (rt, subj_disp), partners in grouped_partners.items():
            verb_vi, col_lbl = rel_labels_group[rt]
            p_str = ", ".join(partners)
            lead_sentences.append(f"Theo đồ thị tri thức, {subj_disp} có quan hệ {verb_vi}: {p_str}.")
            lead_specs.append({"subject": subj_disp, "label": col_lbl, "value": p_str})

        # Direct Yes/No verification when user asks "A có trồng xen canh/luân canh/gốc ghép/chắn gió với B được không?"
        is_yn_cross_q = bool(re.search(r"\bcó\b.+\b(?:không|chưa)\s*\??$", qn))
        yn_partner_surfs = set(query_explicit_surfs)
        if is_yn_cross_q:
            for e_yn in entities:
                if str(e_yn.get("label") or "") in {"NhomCay", "CayTrong", "GiongCay", "PhanNhomGiong"}:
                    en_yn = norm_vi_key(str(e_yn.get("ten") or ""))
                    if en_yn and len(en_yn) >= 2 and re.search(rf"(?<!\w){re.escape(en_yn)}(?!\w)", qn):
                        yn_partner_surfs.add(en_yn)
        if is_yn_cross_q and len(yn_partner_surfs) >= 2:
            exp_list = sorted(yn_partner_surfs, key=lambda s: qn.find(s) if qn.find(s) >= 0 else 9999)
            a_surf, b_surf = exp_list[0], exp_list[1]
            matched_yn_edge: tuple[str, str, str] | None = None
            for r_yn in relationships:
                rt_yn = str(r_yn.get("rel_type") or "")
                if rt_yn not in allowed_cross_rels:
                    continue
                sn_yn = str(r_yn.get("src_name") or "").strip()
                dn_yn = str(r_yn.get("dst_name") or "").strip()
                s_n = norm_vi_key(sn_yn)
                d_n = norm_vi_key(dn_yn)
                if (
                    (a_surf in s_n and b_surf in d_n)
                    or (b_surf in s_n and a_surf in d_n)
                ):
                    matched_yn_edge = (rt_yn, sn_yn, dn_yn)
                    break
            if matched_yn_edge is not None:
                rt_yn, sn_yn, dn_yn = matched_yn_edge
                verb_vi_yn, col_lbl_yn = rel_labels_group[rt_yn]
                lead_sentences.insert(
                    0,
                    f"Có — theo đồ thị tri thức WikiCrop, {sn_yn} được ghi nhận {verb_vi_yn} {dn_yn}.",
                )
                lead_specs.insert(0, {"subject": sn_yn, "label": col_lbl_yn, "value": dn_yn})
                cross_rel_only = True
            elif allowed_cross_rels:
                first_rt = next(iter(allowed_cross_rels))
                verb_vi_yn, _ = rel_labels_group[first_rt]
                verb_clean_yn = re.sub(r"\s+(?:với|cho)$", "", verb_vi_yn).strip()
                lead_sentences.insert(
                    0,
                    f"Trong WikiCrop hiện chưa ghi nhận trực tiếp quan hệ {verb_clean_yn} giữa hai đối tượng bạn hỏi.",
                )
                cross_rel_only = True

        has_any_cross_lead = bool(
            incoming_rootstocks or outgoing_grafted or incoming_windbreaks or outgoing_windbreaks or grouped_partners
        )
        if mentioned_cross_rels == {"LAM_GOC_GHEP_CHO"}:
            cross_fact_kws: tuple[str, ...] = ("gốc ghép", "mắt ghép", "cây ghép")
            cross_spec_lbl = "Lưu ý gốc ghép"
        elif mentioned_cross_rels == {"XEN_CANH_VOI"}:
            cross_fact_kws = ("xen canh", "trồng xen", "xen với", "cây trồng xen")
            cross_spec_lbl = "Lưu ý trồng xen / xen canh"
        elif mentioned_cross_rels == {"LUAN_CANH_VOI"}:
            cross_fact_kws = ("luân canh",)
            cross_spec_lbl = "Lưu ý luân canh"
        elif mentioned_cross_rels == {"HO_TRO_CHAN_GIO"}:
            cross_fact_kws = ("chắn gió", "che bóng")
            cross_spec_lbl = "Lưu ý cây chắn gió"
        else:
            cross_fact_kws = ("luân canh", "xen canh", "trồng xen", "xen với", "gốc ghép", "chắn gió")
            cross_spec_lbl = "Lưu ý trồng xen / luân canh"
        # Kiểm tra thêm từ BuocCanhTac / QuanSatTinhTrang của giống đích trước; nếu < 2 thì fallback sang cây cha (ghi rõ cấp loài)
        cross_fact_added = 0
        parent_cross_cands: list[tuple[str, str]] = []
        for f in facts:
            if f.get("source_quarantined"):
                continue
            fsubj = str(f.get("subject_name") or "").strip()
            fsubj_n = norm_vi_key(fsubj)
            is_target_subj = bool(query_explicit_surfs) and (
                fsubj_n in query_explicit_surfs
                or any(re.search(rf"(?<!\w){re.escape(ts)}(?!\w)", fsubj_n) for ts in query_explicit_surfs)
            )
            is_parent_crop_f = bool(fsubj_n) and fsubj_n in scope["crop_surfaces"] and not is_target_subj
            if not is_target_subj and not is_parent_crop_f and not _is_subject_in_scope(fsubj, scope, subj_key=str(f.get("subject_key") or ""), relationships=relationships):
                continue
            fsumm = str(f.get("summary") or f.get("raw_value") or "").strip()
            if not fsumm or not any(w in norm_vi_key(fsumm) for w in cross_fact_kws):
                continue
            if query_explicit_surfs and not is_target_subj:
                if is_parent_crop_f:
                    parent_cross_cands.append((fsubj, fsumm))
                continue
            if cross_rel_only and has_any_cross_lead and not is_target_subj:
                continue
            trimmed_cf = _trim_at_word_boundary(fsumm, 280)
            cand_cf = f"{fsubj}: {trimmed_cf}"
            cf_norm = norm_vi_key(fsumm)
            has_rationale = any(k in cf_norm for k in ("vì ", "do ", "giúp ", "nhờ ", "tránh ", "kháng ", "chống chịu", "ưu điểm", "hạn chế"))
            dup_thr = 0.9 if (has_rationale and not cross_rel_only) else 0.7
            if not any(_token_overlap_ratio(cand_cf, prev) >= dup_thr for prev in lead_sentences):
                lead_sentences.append(cand_cf)
                lead_specs.append({"subject": fsubj, "label": cross_spec_lbl, "value": trimmed_cf})
                cross_fact_added += 1
                if cross_fact_added >= 2:
                    break
        if cross_fact_added < 2 and parent_cross_cands and not (cross_rel_only and has_any_cross_lead):
            for p_subj, p_summ in parent_cross_cands:
                trimmed_pf = _trim_at_word_boundary(p_summ, 280)
                cand_pf = f"Theo hướng dẫn chung trên cây {p_subj}: {trimmed_pf}"
                if not any(_token_overlap_ratio(trimmed_pf, prev) >= 0.7 for prev in lead_sentences):
                    lead_sentences.append(cand_pf)
                    lead_specs.append({"subject": f"{p_subj} (hướng dẫn chung cấp loài)", "label": cross_spec_lbl, "value": trimmed_pf})
                    cross_fact_added += 1
                    if cross_fact_added >= 2:
                        break
        if cross_fact_added > 0 and not any(
            h in qn for h in ("sâu", "bệnh", "năng suất", "bón phân", "đất", "ph", "thời vụ", "thuốc")
        ):
            cross_rel_only = True

    # 5) Liệt kê giống kháng sâu bệnh (tách biệt với hướng dẫn phun thuốc)
    if wants_resistant_varieties:
        resistant_names: list[str] = []
        variety_profiles: dict[str, dict[str, str]] = {}

        for r in relationships:
            rt = str(r.get("rel_type") or "")
            if rt not in {"KHANG", "CHONG_CHIU"}:
                continue
            sn = str(r.get("src_name") or "").strip()
            sk = str(r.get("src_key") or "")
            dn = str(r.get("dst_name") or "").strip()
            if not sn or not _matches_pest_focus(dn, pest_focus):
                continue
            if not _is_subject_in_scope(sn, scope, subj_key=sk, relationships=relationships):
                continue
            if sn not in resistant_names:
                resistant_names.append(sn)
            prof = variety_profiles.setdefault(sn, {})
            prof.setdefault("Kháng sâu bệnh", f"{'Kháng' if rt == 'KHANG' else 'Chống chịu'} {dn}")

        for tp in table_points:
            cells = [c.strip() for c in tp.split(" — ") if ":" in c]
            row_subj = ""
            row_crop_hint = ""
            row_data: dict[str, str] = {}
            for c in cells:
                k, v = [x.strip() for x in c.split(":", 1)]
                if re.match(r"^Tên giống(?:\s+lúa)?$", k, re.IGNORECASE):
                    row_subj = v
                    row_crop_hint = norm_vi_key(k)
                elif not _PLACEHOLDER_VAL_RE.match(v):
                    row_data[k] = v
            col_matches_crop = bool(
                not scope["variety_surfaces"]
                and any(re.search(rf"(?<!\w){re.escape(cs)}(?!\w)", row_crop_hint) for cs in scope["crop_surfaces"])
            )
            in_scope_row = bool(row_subj) and (
                _is_subject_in_scope(row_subj, scope, relationships=relationships)
                or (col_matches_crop and not _sentence_has_foreign_plant(row_subj, scope, foreign_surfaces))
            )
            if not in_scope_row:
                continue
            resist_val = " ".join(v for k, v in row_data.items() if "kháng" in k.lower() or "chống chịu" in k.lower() or _matches_pest_focus(v, pest_focus))
            rn = norm_vi_key(resist_val)
            if _matches_pest_focus(resist_val, pest_focus) and any(w in rn for w in ("kháng", "chống chịu", "ít nhiễm")):
                if row_subj not in resistant_names:
                    resistant_names.append(row_subj)
                prof = variety_profiles.setdefault(row_subj, {})
                for k, v in row_data.items():
                    prof.setdefault(k, annotate_agronomic_scale(k, v))

        for f in facts:
            if f.get("source_quarantined") or f.get("fact_type") != "QuanSatTinhTrang":
                continue
            subj = str(f.get("subject_name") or "").strip()
            if not subj or not _is_subject_in_scope(subj, scope, subj_key=str(f.get("subject_key") or ""), relationships=relationships):
                continue
            trait = str(f.get("trait_name") or "").strip()
            rv = str(f.get("raw_value") or "").strip()
            ur = str(f.get("unit_raw") or "").strip()
            val = _format_value_with_unit(rv, ur)
            if not val:
                continue
            val = annotate_agronomic_scale(trait, val)
            if _matches_pest_focus(f"{trait} {val}", pest_focus) and (
                "kháng" in norm_vi_key(trait) or any(w in norm_vi_key(val) for w in ("kháng", "chống chịu", "cấp 1", "cấp 2", "cấp 3"))
            ):
                if subj not in resistant_names:
                    resistant_names.append(subj)
                variety_profiles.setdefault(subj, {})[trait or "Kháng sâu bệnh"] = val
            elif subj in variety_profiles and trait in {"Năng suất", "Thời gian sinh trưởng"}:
                variety_profiles[subj].setdefault(trait, val)

        if resistant_names:
            # Khử trùng lặp biến thể có/không tiền tố "bệnh "/"nấm " khi hiển thị tên sâu bệnh
            clean_pests_disp: list[str] = []
            for p_raw in sorted(pest_focus, key=lambda x: (-len(x), x)):
                p_cl = re.sub(r"\s+(?:không|chưa|được|hay)$", "", p_raw.strip(), flags=re.IGNORECASE).strip()
                if not p_cl:
                    continue
                p_bare = re.sub(r"^(?:bệnh|nấm)\s+", "", norm_vi_key(p_cl)).strip()
                if any(re.sub(r"^(?:bệnh|nấm)\s+", "", norm_vi_key(ex)).strip() == p_bare for ex in clean_pests_disp):
                    continue
                clean_pests_disp.append(p_cl)
            pest_disp = ", ".join(clean_pests_disp) or ", ".join(sorted(pest_focus))
            is_single_var_yn = (
                len(resistant_names) == 1
                and bool(scope["variety_surfaces"])
                and len(scope.get("variety_keys") or ()) <= 1
                and not any(k in qn for k in ("những giống", "các giống", "giống nào", "liệt kê"))
                and bool(re.search(r"\bcó\b.+\b(?:không|chưa)\s*\??$", qn))
            )
            if is_single_var_yn:
                vname_yn = resistant_names[0]
                prof_yn = variety_profiles.get(vname_yn, {})
                hl_yn = [f"{k}: {v}" for k, v in prof_yn.items() if k in {"Kháng sâu bệnh", "Năng suất", "Thời gian sinh trưởng"} or _matches_pest_focus(k, pest_focus)]
                detail_yn = f" ({'; '.join(hl_yn[:3])})" if hl_yn else ""
                lead_sentences.append(
                    f"Có — theo WikiCrop, {vname_yn} được ghi nhận có khả năng kháng / chống chịu {pest_disp}{detail_yn}."
                )
                for k, v in prof_yn.items():
                    lead_specs.append({"subject": vname_yn, "label": k, "value": v})
            else:
                desc_items: list[str] = []
                for vname in resistant_names:
                    prof = variety_profiles.get(vname, {})
                    highlights = [f"{k}: {v}" for k, v in prof.items() if k in {"Kháng sâu bệnh", "Năng suất", "Thời gian sinh trưởng"} or _matches_pest_focus(k, pest_focus)]
                    desc_items.append(f"{vname} ({'; '.join(highlights[:3])})" if highlights else vname)
                    for k, v in prof.items():
                        lead_specs.append({"subject": vname, "label": k, "value": v})
                if len(desc_items) <= 15:
                    lead_sentences.append(
                        f"Các giống ghi nhận khả năng kháng / chống chịu ({pest_disp}) gồm: {'; '.join(desc_items)}."
                    )
                else:
                    for start_i in range(0, len(desc_items), 15):
                        chunk = desc_items[start_i:start_i + 15]
                        end_i = start_i + len(chunk)
                        lead_sentences.append(
                            f"Các giống ghi nhận khả năng kháng / chống chịu ({pest_disp}, {start_i + 1}–{end_i}/{len(desc_items)}): {'; '.join(chunk)}."
                        )
        elif (
            bool(scope["variety_surfaces"])
            and len(scope.get("variety_keys") or ()) <= 1
            and not any(k in qn for k in ("những giống", "các giống", "giống nào", "liệt kê"))
            and bool(re.search(r"\bcó\b.+\b(?:không|chưa)\s*\??$", qn))
            and not wants_pest_treatment
        ):
            v_only = next(iter(scope["variety_surfaces"]))
            v_disp_yn = next(
                (
                    str(e.get("ten") or "")
                    for e in entities
                    if norm_vi_key(str(e.get("ten") or "")) == v_only
                ),
                v_only,
            )
            obs_p_hits = [
                f for f in facts
                if f.get("fact_type") == "QuanSatTinhTrang"
                and not f.get("source_quarantined")
                and _is_subject_in_scope(str(f.get("subject_name") or ""), scope, subj_key=str(f.get("subject_key") or ""), relationships=relationships)
                and _matches_pest_focus(f"{f.get('trait_name', '')} {f.get('raw_value', '')}", pest_focus)
            ]
            clean_p_yn = ", ".join(
                sorted({re.sub(r"\s+(?:không|chưa|được|hay)$", "", p.strip(), flags=re.IGNORECASE).strip() for p in pest_focus if p.strip()})
            )
            if obs_p_hits:
                oh = obs_p_hits[0]
                ov_txt = annotate_agronomic_scale(str(oh.get("trait_name") or ""), _format_obs_val(oh))
                lead_sentences.append(
                    f"Theo WikiCrop, đối với {clean_p_yn}, {v_disp_yn} ghi nhận: {oh.get('trait_name') or 'Phản ứng'}: {ov_txt}."
                )
                lead_specs.append({"subject": v_disp_yn, "label": str(oh.get("trait_name") or "Phản ứng sâu bệnh"), "value": ov_txt})
            elif clean_p_yn:
                lead_sentences.append(
                    f"Trong WikiCrop hiện chưa ghi nhận khẳng định rõ {v_disp_yn} có kháng {clean_p_yn} hay không."
                )

    # 6) Hồ sơ bệnh / sâu hại trọng tâm cho 1 giống hoặc cây cụ thể (vd "các loại bệnh của st25 cần lưu ý")
    # Vẫn trích xuất danh sách sâu bệnh hại cho câu kết hợp (vd "sâu bệnh hại nào và kỹ thuật chăm sóc"),
    # nhưng chỉ bật pest_profile_only (chặn nội dung khác) khi câu hỏi chỉ hỏi thuần về sâu bệnh.
    wants_non_pest_trait = bool(
        {"quality_trait", "season_cultivation", "ecology_adaptation", "composition_metrics"} & sem_aspects
    ) or any(
        w in qn for w in ("chăm sóc", "kỹ thuật", "trồng", "canh tác", "cắt tỉa", "bón phân", "tưới", "năng suất", "sinh trưởng", "thời vụ")
    )
    pest_profile_only = False
    if (
        wants_any_pest
        and has_plant_focus
        and not pest_focus
        and not wants_pest_treatment
        and not wants_resistant_varieties
    ):
        pest_profile_only = (not wants_non_pest_trait and not wants_taxonomy and not wants_cross_rel)
        v_surfs_p = scope["variety_surfaces"]
        c_surfs_p = scope["crop_surfaces"]
        primary_disp = ""
        parent_disp = ""
        resists: list[str] = []
        direct_pests: list[str] = []
        parent_pests: list[str] = []
        resist_notes: list[str] = []
        control_items: list[str] = []
        monitor_notes: list[str] = []

        for r in relationships:
            rt = str(r.get("rel_type") or "")
            if rt not in {"KHANG", "CHONG_CHIU", "BI_HAI_BOI", "NHIEM"}:
                continue
            sn = str(r.get("src_name") or "").strip()
            dn = str(r.get("dst_name") or "").strip()
            if not sn or not dn:
                continue
            sn_n = norm_vi_key(sn)
            is_var_match = bool(v_surfs_p) and any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", sn_n) for vs in v_surfs_p)
            is_crop_match = sn_n in c_surfs_p
            if is_var_match:
                if not primary_disp:
                    primary_disp = sn
                if rt in {"KHANG", "CHONG_CHIU"} and dn not in resists:
                    resists.append(dn)
                elif rt in {"BI_HAI_BOI", "NHIEM"} and dn not in direct_pests:
                    direct_pests.append(dn)
            elif is_crop_match and not v_surfs_p:
                if not primary_disp:
                    primary_disp = sn
                if rt in {"BI_HAI_BOI", "NHIEM"} and dn not in direct_pests:
                    direct_pests.append(dn)
                elif rt in {"KHANG", "CHONG_CHIU"} and dn not in resists:
                    resists.append(dn)
            elif is_crop_match and v_surfs_p:
                if not parent_disp:
                    parent_disp = sn
                if rt in {"BI_HAI_BOI", "NHIEM"} and dn not in parent_pests:
                    parent_pests.append(dn)

        for f in facts:
            if f.get("source_quarantined"):
                continue
            fsubj = str(f.get("subject_name") or "").strip()
            fsubj_n = norm_vi_key(fsubj)
            is_var_f = bool(v_surfs_p) and any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", fsubj_n) for vs in v_surfs_p)
            is_crop_f = fsubj_n in c_surfs_p
            if not (is_var_f or is_crop_f):
                continue
            if is_var_f and not primary_disp or is_crop_f and not v_surfs_p and not primary_disp:
                primary_disp = fsubj
            ftype = str(f.get("fact_type") or "")
            if ftype == "QuanSatTinhTrang":
                tn = norm_vi_key(str(f.get("trait_name") or ""))
                val = _format_obs_val(f)
                if val and any(k in tn for k in ("kháng", "chống chịu", "sâu bệnh", "nhiễm")):
                    note = f"{f.get('trait_name')}: {val}"
                    if note not in resist_notes:
                        resist_notes.append(note)
            elif ftype == "HuongDanDacTri" and not f.get("generic_untargeted"):
                mats = ", ".join(str(m) for m in (f.get("materials") or []) if m)
                t_pests = ", ".join(str(p) for p in (f.get("target_pests") or []) if p)
                dosage = str(f.get("dosage_text") or "").strip()
                timing = str(f.get("timing_text") or "").strip()
                warn = format_banned_bvtv_warning(f)
                desc = " ".join(x for x in [
                    f"phòng trừ {t_pests}" if t_pests else "hướng dẫn đặc trị",
                    f"bằng {mats}" if mats else "",
                    dosage,
                    f"({timing})" if timing else "",
                    warn,
                ] if x).strip()
                if desc and desc not in control_items and (is_var_f or not v_surfs_p):
                    control_items.append(desc)
            elif ftype == "BuocCanhTac":
                summ = str(f.get("summary") or "").strip()
                ph = str(f.get("phase") or "").strip().lower()
                if (
                    summ
                    and (ph in {"phong_tru", "cham_soc"} or any(k in norm_vi_key(summ) for k in ("sâu bệnh", "bệnh hại", "phòng trừ", "phát hiện sâu")))
                    and len(monitor_notes) < 2
                    and summ not in monitor_notes
                    and (is_var_f or not v_surfs_p)
                ):
                    monitor_notes.append(_trim_at_word_boundary(summ, 220))

        # Sắp xếp bệnh lên trước nếu câu hỏi chỉ nhắc "bệnh"
        if "bệnh" in qn and "sâu" not in qn:
            parent_pests_filtered = [p for p in parent_pests if any(k in norm_vi_key(p) for k in ("bệnh", "nấm", "vi rút", "virus", "vi khuẩn", "đạo ôn", "bạc lá", "khô vằn", "đốm", "thối", "héo", "vàng"))]
            if parent_pests_filtered:
                parent_pests = parent_pests_filtered

        subj_label = primary_disp or (next(iter(v_surfs_p), "") or next(iter(c_surfs_p), "") or "Giống/Cây trồng").title()
        if resists or direct_pests or resist_notes or control_items or parent_pests:
            if resists:
                lead_sentences.append(f"Về khả năng kháng bệnh, {subj_label} ghi nhận kháng / chống chịu: {', '.join(resists)}.")
                lead_specs.append({"subject": subj_label, "label": "Kháng / chống chịu sâu bệnh", "value": ", ".join(resists)})
            if direct_pests:
                lead_sentences.append(f"Các sâu bệnh gây hại trực tiếp ghi nhận trên {subj_label}: {', '.join(direct_pests)}.")
                lead_specs.append({"subject": subj_label, "label": "Sâu bệnh hại trực tiếp", "value": ", ".join(direct_pests)})
            if resist_notes:
                best_rn = resist_notes[0]
                if not resists:
                    lead_sentences.append(f"Ghi nhận trên {subj_label}: {best_rn}.")
                lead_specs.append({"subject": subj_label, "label": "Đặc tính chống chịu", "value": "; ".join(resist_notes[:3])})
            if control_items:
                lead_sentences.append(f"Khuyến cáo phòng trừ ghi nhận trên {subj_label}: {'; '.join(control_items[:2])}.")
                lead_specs.append({"subject": subj_label, "label": "Khuyến cáo thuốc / phòng trừ", "value": "; ".join(control_items[:3])})
            if parent_pests and parent_disp:
                p_str = ", ".join(parent_pests)
                lead_sentences.append(f"Trên cây {parent_disp} nói chung, các bệnh hại chính cần lưu ý theo dõi thêm gồm: {p_str} (đặc tính cấp loài, không phải điểm yếu riêng của {subj_label}).")
                lead_specs.append({"subject": f"{parent_disp} (lưu ý chung)", "label": "Bệnh hại cần theo dõi trên loài gốc", "value": p_str})
            if monitor_notes:
                lead_specs.append({"subject": subj_label, "label": "Lưu ý theo dõi đồng ruộng", "value": monitor_notes[0]})

    # 6b) Ưu tiên dữ kiện cấu trúc đa ngôi :BuocCanhTac (và :QuanSatTinhTrang mật độ/khoảng cách) cho câu hỏi kỹ thuật / pha canh tác cụ thể
    wanted_cult_phases = {_canon_cult_phase(p) for p in _detect_phase_intents(query)}
    cult_phase_only = False
    is_broad_cult_q = bool(
        re.search(
            r"\b(?:kỹ\s+thuật\s+trồng|(?<!khoảng\s)cách\s+trồng|quy\s+trình\s+trồng|kỹ\s+thuật\s+canh\s+tác|chăm\s+sóc)\b",
            qn,
        )
    )
    if (
        ("season_cultivation" in sem_aspects or bool(wanted_cult_phases))
        and has_plant_focus
        and not (target_subjects and len(target_subjects) >= 2)
        and not variety_recommendation_only
        and not taxonomy_only
        and not cross_rel_only
        and not has_material_focus
        and not pest_profile_only
    ):
        cult_by_phase: dict[str, list[str]] = {}
        parent_cult_by_phase: dict[str, tuple[str, list[str]]] = {}
        seen_cult_norm: set[str] = set()
        cult_subj = ""
        v_surfs_c = scope["variety_surfaces"]
        c_surfs_c = scope["crop_surfaces"]
        _phase_text_cues: dict[str, tuple[str, ...]] = {
            "mat_do": ("mật độ", "khoảng cách", "cây/ha", "cây/m2", "lượng giống", "hàng cách hàng", "cây cách cây"),
            "bon_phan": ("bón phân", "phân bón", "bón lót", "bón thúc", "npk", "đạm", "lân", "kali", "phân chuồng"),
            "lam_dat": ("làm đất", "cày", "bừa", "lên líp", "đào hố", "bón vôi", "tơi xốp"),
            "nuoc": ("tưới", "tiêu nước", "thoát nước", "giữ ẩm", "giữ nước", "tháo cạn", "ngập"),
            "nhan_giong": ("chọn giống", "xử lý giống", "nhân giống", "ngâm ủ", "giâm cành", "chiết", "ghép"),
            "thoi_vu": ("thời vụ", "mùa vụ", "xuống giống", "đông xuân", "hè thu", "vụ xuân", "vụ mùa"),
            "cham_soc": ("chăm sóc", "làm cỏ", "tỉa cành", "tạo tán", "bao trái", "xử lý ra hoa"),
            "thu_hoach": ("thu hoạch", "bảo quản", "độ chín"),
        }
        for f in facts:
            if f.get("source_quarantined"):
                continue
            ftype_c = str(f.get("fact_type") or "")
            if ftype_c not in {"BuocCanhTac", "QuanSatTinhTrang"}:
                continue
            fsubj = str(f.get("subject_name") or "").strip()
            fsk = str(f.get("subject_key") or "").strip()
            if not fsubj or not _is_subject_in_scope(fsubj, scope, subj_key=fsk, relationships=relationships):
                continue
            if ftype_c == "QuanSatTinhTrang":
                tf_c = str(f.get("trait_family") or "").strip()
                tn_c = norm_vi_key(str(f.get("trait_name") or ""))
                val_c = _format_obs_val(f)
                if not val_c or not wanted_cult_phases:
                    continue
                if not (
                    (
                        "mat_do" in wanted_cult_phases
                        and (
                            any(k in tn_c for k in ("mật độ", "khoảng cách", "lượng giống", "cây/ha", "cây/m2", "hàng cách hàng", "cây cách cây"))
                            or (
                                tf_c == "mat_do_khoang_cach"
                                and not any(bad in tn_c for bad in ("tỷ lệ", "hạt lép", "cơm", "vỏ", "màu", "hình dạng", "trái", "quả"))
                            )
                        )
                    )
                    or ("thoi_vu" in wanted_cult_phases and any(k in tn_c for k in ("thời vụ", "mùa vụ")))
                ):
                    continue
                summ = f"{f.get('trait_name') or 'Thông số'}: {val_c}"
                ph_key = "mat_do" if "mat_do" in wanted_cult_phases else "thoi_vu"
            else:
                summ = re.sub(r"\s+", " ", str(f.get("summary") or "")).strip()
                if len(summ) < 12:
                    continue
                ph_key = _canon_cult_phase(str(f.get("phase") or "cham_soc")) or "cham_soc"
                summ_n = norm_vi_key(summ)
                if wanted_cult_phases and ph_key not in wanted_cult_phases:
                    matched_wp = next(
                        (wp for wp in wanted_cult_phases if any(ck in summ_n for ck in _phase_text_cues.get(wp, ()))),
                        "",
                    )
                    if not matched_wp:
                        continue
                    ph_key = matched_wp
            if ph_key == "phong_tru" and not wants_any_pest:
                continue
            fsubj_n = norm_vi_key(fsubj)
            is_var_own = bool(v_surfs_c) and any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", fsubj_n) for vs in v_surfs_c)
            is_parent_only = bool(v_surfs_c) and not is_var_own and fsubj_n in c_surfs_c
            if not is_parent_only and _is_parent_noise_line(summ, v_surfs_c, scope["parent_crop_noise"]):
                continue
            if _sentence_has_foreign_plant(summ, scope, foreign_surfaces):
                continue
            snorm = norm_vi_key(summ)
            if snorm in seen_cult_norm:
                continue
            seen_cult_norm.add(snorm)
            mats_c = [str(m).strip() for m in (f.get("materials") or []) if str(m).strip()] if ftype_c == "BuocCanhTac" else []
            avoid_c = [str(a).strip() for a in (f.get("avoid_materials") or []) if str(a).strip()] if ftype_c == "BuocCanhTac" else []
            step_txt = _trim_at_word_boundary(summ, 240).rstrip(".")
            if mats_c:
                step_txt = f"{step_txt} (Vật tư: {', '.join(mats_c)})"
            if avoid_c:
                step_txt = f"{step_txt} (Tránh: {', '.join(avoid_c)})"
            if is_parent_only:
                p_subj_cur, p_lst = parent_cult_by_phase.setdefault(ph_key, (fsubj, []))
                p_hit_idx = next(
                    (i_p for i_p, prev_s in enumerate(p_lst) if _token_overlap_ratio(step_txt, prev_s) >= 0.72),
                    -1,
                )
                if p_hit_idx >= 0:
                    prev_p = p_lst[p_hit_idx]
                    step_nums_p = set(re.findall(r"\d+(?:[.,]\d+)?", step_txt))
                    prev_nums_p = set(re.findall(r"\d+(?:[.,]\d+)?", prev_p))
                    if len(step_txt) > len(prev_p) * 1.35 or bool(step_nums_p - prev_nums_p):
                        p_lst[p_hit_idx] = step_txt
                        parent_cult_by_phase[ph_key] = (p_subj_cur, p_lst)
                else:
                    p_lst.append(step_txt)
                    parent_cult_by_phase[ph_key] = (p_subj_cur, p_lst)
                continue
            c_hit_loc: tuple[str, int] | None = None
            for pk_chk, lst_chk in cult_by_phase.items():
                for i_c, prev_s in enumerate(lst_chk):
                    if _token_overlap_ratio(step_txt, prev_s) >= 0.72:
                        c_hit_loc = (pk_chk, i_c)
                        break
                if c_hit_loc is not None:
                    break
            if c_hit_loc is not None:
                pk_h, i_h = c_hit_loc
                prev_c = cult_by_phase[pk_h][i_h]
                step_nums_c = set(re.findall(r"\d+(?:[.,]\d+)?", step_txt))
                prev_nums_c = set(re.findall(r"\d+(?:[.,]\d+)?", prev_c))
                if len(step_txt) > len(prev_c) * 1.35 or bool(step_nums_c - prev_nums_c):
                    cult_by_phase[pk_h][i_h] = step_txt
                    if not cult_subj:
                        cult_subj = fsubj
                continue
            if not cult_subj:
                cult_subj = fsubj
            cult_by_phase.setdefault(ph_key, []).append(step_txt)
        used_parent_phase_fallback = False
        if not cult_by_phase and parent_cult_by_phase:
            used_parent_phase_fallback = True
            for pk_fb, (p_nm_fb, p_steps_fb) in parent_cult_by_phase.items():
                if not cult_subj:
                    cult_subj = f"{p_nm_fb} (hướng dẫn chung cấp loài)"
                cult_by_phase[pk_fb] = p_steps_fb
        if cult_by_phase:
            _phase_order = (
                "lam_dat",
                "thoi_vu",
                "nhan_giong",
                "xu_ly_giong",
                "gieo_trong",
                "mat_do",
                "bon_phan",
                "nuoc",
                "tuoi_nuoc",
                "ra_hoa",
                "cham_soc",
                "phong_tru",
                "thu_hoach",
                "bao_quan",
            )
            ordered_phases = [pk for pk in _phase_order if pk in cult_by_phase] + [
                pk for pk in sorted(cult_by_phase) if pk not in _phase_order
            ]
            c_subj_disp = cult_subj or (next(iter(v_surfs_c), "") or next(iter(c_surfs_c), "") or "Cây trồng").title()
            phase_snippets: list[str] = []
            for pk in ordered_phases:
                p_lbl = _PHASE_LABELS_VI.get(pk, pk.replace("_", " ").capitalize())
                p_lim = 4 if (wanted_cult_phases and len(ordered_phases) == 1) else 2
                p_items = cult_by_phase[pk][:p_lim]
                joined_items = "; ".join(p_items)
                lead_specs.append({"subject": c_subj_disp, "label": p_lbl, "value": joined_items})
                if len(phase_snippets) < 4:
                    snip_val = joined_items if (wanted_cult_phases and len(ordered_phases) == 1) else p_items[0]
                    phase_snippets.append(f"{p_lbl}: {snip_val}")
            if phase_snippets:
                if used_parent_phase_fallback and v_surfs_c:
                    var_disp_c = next(
                        (
                            str(e.get("ten") or "")
                            for e in entities
                            if norm_vi_key(str(e.get("ten") or "")) in v_surfs_c
                        ),
                        next(iter(v_surfs_c)).title(),
                    )
                    intro_cult = f"Trong WikiCrop hiện chưa ghi nhận thông số riêng cho {var_disp_c}; theo hướng dẫn chung trên {c_subj_disp}: "
                elif used_parent_phase_fallback:
                    intro_cult = f"Theo hướng dẫn chung trên {c_subj_disp}, "
                else:
                    intro_cult = f"Về kỹ thuật canh tác {c_subj_disp}, các bước chính ghi nhận trong WikiCrop gồm: "
                lead_sentences.insert(
                    0,
                    intro_cult + "; ".join(phase_snippets) + ".",
                )
                if wanted_cult_phases and not is_broad_cult_q and not wants_taxonomy and not wants_any_pest:
                    cult_phase_only = True

    return lead_sentences, lead_specs, {
        "wants_taxonomy": wants_taxonomy,
        "taxonomy_only": taxonomy_only,
        "wants_cultivation_or_trait": wants_cultivation_or_trait,
        "wants_cultivation_steps": wants_cultivation_steps,
        "wants_soil_env": wants_soil_env,
        "wants_origin": wants_origin,
        "wants_cross_rel": wants_cross_rel,
        "cross_rel_only": cross_rel_only,
        "wants_pest_treatment": wants_pest_treatment,
        "wants_any_pest": wants_any_pest,
        "wants_resistant_varieties": wants_resistant_varieties,
        "has_material_focus": has_material_focus,
        "linked_materials": linked_materials,
        "variety_recommendation_only": variety_recommendation_only,
        "pest_profile_only": pest_profile_only,
        "cult_phase_only": cult_phase_only,
        "wanted_cult_phases": wanted_cult_phases,
    }


def _format_taxon_overview(
    query: str,
    taxon_members: list[dict[str, Any]],
    taxon_pests: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Tổng hợp cây trồng, giống trực tiếp, phân loại con và sâu hại thuộc một hoặc nhiều :PhanLoaiSinhHoc."""
    if not taxon_members:
        return None
    grouped: dict[str, list[dict[str, Any]]] = {}
    for m in taxon_members:
        tk = str(m.get("taxon_key") or m.get("taxon_name") or "").strip()
        if not tk:
            continue
        grouped.setdefault(tk, []).append(m)
    if not grouped:
        return None

    _RANK_VI = {
        "gioi": "giới",
        "nganh": "ngành",
        "lop": "lớp",
        "bo": "bộ",
        "ho": "họ",
        "phan_ho": "phân họ",
        "tong": "tông",
        "phan_tong": "phân tông",
        "chi": "chi",
        "phan_chi": "phân chi",
        "loai": "loài",
        "duoi_loai": "dưới loài",
    }

    summary_parts: list[str] = []
    specs: list[dict[str, str]] = []
    is_multi = len(grouped) >= 2
    all_rank_labels: list[str] = []
    all_display_taxa: list[str] = []

    for rows in grouped.values():
        taxon_name = str(rows[0].get("taxon_name") or "").strip()
        taxon_rank = str(rows[0].get("taxon_rank") or "").strip()
        taxon_aliases = [str(a).strip() for a in (rows[0].get("taxon_aliases") or []) if str(a or "").strip()]
        rank_label = _RANK_VI.get(taxon_rank, "nhóm phân loại")
        preferred_prefix = f"{rank_label} "
        vi_alias = next(
            (a for a in taxon_aliases if norm_vi_key(a).startswith(preferred_prefix)),
            "",
        ) or next(
            (
                a for a in taxon_aliases
                if any(ord(ch) > 127 for ch in a)
                and not (taxon_rank == "ho" and ("(Bộ)" in a or a.lower().startswith("bộ ")))
            ),
            "",
        )
        display_taxon = f"{taxon_name} ({vi_alias})" if vi_alias and norm_vi_key(vi_alias) != norm_vi_key(taxon_name) else taxon_name
        crops: list[dict[str, Any]] = []
        seen_ck: set[str] = set()
        for m in rows:
            ck = str(m.get("crop_key") or "").strip()
            cn = str(m.get("crop_name") or "").strip()
            if not ck or not cn or ck in seen_ck:
                continue
            seen_ck.add(ck)
            crops.append(m)
        subtaxa = [s for s in (rows[0].get("subtaxa") or []) if isinstance(s, dict) and s.get("ten")]
        direct_vars = [v for v in (rows[0].get("direct_varieties") or []) if isinstance(v, dict) and v.get("variety_name")]
        pest_members = [p for p in (rows[0].get("pest_members") or []) if isinstance(p, dict) and p.get("pest_name")]
        if not crops and not subtaxa and not direct_vars and not pest_members:
            continue
        all_rank_labels.append(rank_label)
        all_display_taxa.append(display_taxon)

        if crops:
            total_vars = sum(int(m.get("variety_count") or 0) for m in crops)
            crop_names = [str(m.get("crop_name") or "").strip() for m in crops if str(m.get("crop_name") or "").strip()]
            summary_parts.append(
                f"Trong WikiCrop, {rank_label} {display_taxon} ghi nhận {len(crops)} cây trồng"
                + (f" với tổng cộng {total_vars} giống trực thuộc" if total_vars > 0 else "")
                + f", gồm: {', '.join(crop_names)}."
            )
            top_with_vars = [m for m in crops if int(m.get("variety_count") or 0) > 0]
            if top_with_vars:
                var_bits = [f"{m['crop_name']} ({m['variety_count']} giống)" for m in top_with_vars]
                summary_parts.append(
                    f"Các cây có dữ liệu giống trực thuộc thuộc {rank_label} {display_taxon} ({len(top_with_vars)}/{len(crops)} cây): {', '.join(var_bits)}."
                )
            for m in crops:
                cn = str(m.get("crop_name") or "").strip()
                vc = int(m.get("variety_count") or 0)
                samples = [str(v).strip() for v in (m.get("sample_varieties") or []) if str(v or "").strip()]
                if vc > 0 and samples:
                    val = f"Thuộc {display_taxon} · {vc} giống: {', '.join(samples)}"
                elif vc > 0:
                    val = f"Thuộc {display_taxon} · {vc} giống"
                else:
                    val = f"Thuộc {display_taxon}"
                specs.append({
                    "subject": cn,
                    "label": "Phân loại & Giống trực thuộc",
                    "value": val,
                })

        if subtaxa:
            st_bits = []
            for st in subtaxa:
                r_lbl = _RANK_VI.get(str(st.get("rank") or ""), "")
                st_nm = str(st.get("ten") or "").strip()
                st_bits.append(f"{r_lbl} {st_nm}".strip() if r_lbl else st_nm)
            summary_parts.append(
                f"Các bậc phân loại con trực tiếp thuộc {rank_label} {display_taxon} ({len(subtaxa)}): {', '.join(st_bits)}."
            )
            if not crops:
                specs.append({
                    "subject": display_taxon,
                    "label": "Phân loại con trực tiếp",
                    "value": ", ".join(st_bits),
                })

        if direct_vars and (not crops or taxon_rank in {"loai", "duoi_loai", "chi"}):
            dv_names = [str(v.get("variety_name") or "").strip() for v in direct_vars if v.get("variety_name")]
            if dv_names:
                summary_parts.append(
                    f"Các giống gắn trực tiếp với {rank_label} {display_taxon} ({len(dv_names)} giống): {', '.join(dv_names)}."
                )
                if not crops:
                    for dv in dv_names[:60]:
                        specs.append({
                            "subject": dv,
                            "label": f"Giống thuộc {rank_label}",
                            "value": f"Thuộc {display_taxon}",
                        })

        if pest_members:
            pm_names = [str(p.get("pest_name") or "").strip() for p in pest_members if p.get("pest_name")]
            if pm_names:
                summary_parts.append(
                    f"Các loài sâu hại / sinh vật gây hại thuộc {rank_label} {display_taxon} ({len(pm_names)}): {', '.join(pm_names)}."
                )
                for pm in pm_names:
                    specs.append({
                        "subject": pm,
                        "label": "Sâu hại thuộc phân loại",
                        "value": f"Thuộc {rank_label} {display_taxon}",
                    })

    if not summary_parts:
        return None
    if taxon_pests:
        pest_bits = [
            f"{p['pest_name']} ({p['crop_count']} loài)"
            for p in taxon_pests
            if p.get("pest_name")
        ]
        if pest_bits:
            scope_lbl = (
                ", ".join(all_display_taxa)
                if is_multi
                else f"{all_rank_labels[0]} {all_display_taxa[0]}"
            )
            summary_parts.append(
                f"Các sâu bệnh thường gặp trên {scope_lbl} trong kho gồm: {', '.join(pest_bits)}."
            )
    return summary_parts, specs


def _prefer_cased_location_name(
    loc_name: str,
    query: str,
    aliases: list[str] | tuple[str, ...] = (),
) -> str:
    """Prefer a properly capitalized substring from query or aliases when loc_name has lowercase proper-noun tokens."""
    base = str(loc_name or "").strip()
    if not base:
        return ""
    base_n = norm_vi_key(base)
    if not base_n:
        return base

    def _upper_count(s: str) -> int:
        return sum(1 for ch in s if ch.isupper())

    def _is_shouting(s: str) -> bool:
        alphas = [ch for ch in s if ch.isalpha()]
        return len(alphas) >= 4 and all(ch.isupper() for ch in alphas)

    best = base
    best_u = _upper_count(base)
    base_is_acronym = _is_shouting(base)
    pat = re.compile(rf"(?<!\w){re.escape(base)}(?!\w)", re.IGNORECASE)
    for src in (query, *(str(a or "") for a in (aliases or ()))):
        if not src:
            continue
        for m in pat.finditer(src):
            cand = m.group(0).strip()
            if norm_vi_key(cand) != base_n:
                continue
            if _is_shouting(cand) and not base_is_acronym:
                continue
            cu = _upper_count(cand)
            if cu > best_u:
                best = cand
                best_u = cu
    return best


def _format_location_overview(
    query: str,
    location_members: dict[str, Any],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Định dạng tổng hợp nghịch đảo cho :DiaDanh, tách bạch tuyệt đối Nguồn gốc (CO_XUAT_XU_TU) vs Thích nghi (THICH_NGHI_TAI)."""
    locs = list(location_members.get("locations") or [])
    if not locs:
        return None
    cased_loc_map: dict[str, str] = {}
    loc_names: list[str] = []
    for x in locs:
        raw_ln = str(x.get("location_name") or "").strip()
        if not raw_ln:
            continue
        cased_ln = _prefer_cased_location_name(raw_ln, query, list(x.get("aliases") or []))
        cased_loc_map[norm_vi_key(raw_ln)] = cased_ln
        loc_names.append(cased_ln)
    loc_disp = ", ".join(loc_names)
    crop_filters = [str(x).strip() for x in (location_members.get("crop_filter_names") or []) if str(x).strip()]
    scope_prefix = f"đối với cây {', '.join(crop_filters)} " if crop_filters else ""
    origin_plants = list(location_members.get("origin_plants") or [])
    adapted_plants = list(location_members.get("adapted_plants") or [])
    pest_occ = list(location_members.get("pest_occurrences") or [])
    if not origin_plants and not adapted_plants and not pest_occ:
        return None

    from wikicrop_kg.graph.semantic_router import classify_query_intents_semantic

    qn = norm_vi_key(query or "")
    q_intents = classify_query_intents_semantic(query or "")
    origin_focus = ("pedigree_origin" in q_intents) or any(
        k in qn
        for k in ("nguồn gốc", "xuất xứ", "bắt nguồn", "khởi nguồn", "sinh ra", "nguon goc", "xuat xu", "bat nguon")
    )
    adapt_focus = (not origin_focus) and any(
        k in qn
        for k in ("thích nghi", "trồng ở", "trồng nhiều", "phổ biến", "thich nghi", "trong o", "trong nhieu")
    )
    summary_parts: list[str] = []
    specs: list[dict[str, str]] = []

    def _fmt_item(item: dict[str, Any]) -> tuple[str, str]:
        pn = str(item.get("plant_name") or "").strip()
        sub = str(item.get("sub_location_name") or "").strip()
        loc_nm = str(item.get("loc_name") or "").strip()
        if loc_nm:
            loc_nm = cased_loc_map.get(norm_vi_key(loc_nm)) or _prefer_cased_location_name(loc_nm, query)
        if sub and norm_vi_key(sub) != norm_vi_key(loc_nm):
            sub_cased = _prefer_cased_location_name(sub, query)
            return f"{pn} ({sub_cased})", sub_cased
        return pn, loc_nm or loc_disp

    origin_texts = [_fmt_item(it)[0] for it in origin_plants]
    adapted_texts = [_fmt_item(it)[0] for it in adapted_plants]
    sub_locs_all: list[str] = []
    for lx in locs:
        for s in lx.get("sub_locations") or []:
            if s and s not in sub_locs_all:
                sub_locs_all.append(s)

    def _emit_origin() -> None:
        if origin_plants:
            summary_parts.append(
                f"Trong WikiCrop, {scope_prefix}các giống / cây trồng có nguồn gốc / xuất xứ từ {loc_disp}"
                + (f" (gồm cả {len(sub_locs_all)} địa phương trực thuộc)" if sub_locs_all else "")
                + f" ({len(origin_plants)} kết quả) gồm: {', '.join(origin_texts)}."
            )
            for it in origin_plants:
                pn = str(it.get("plant_name") or "").strip()
                _, attr_loc = _fmt_item(it)
                parent_c = str(it.get("parent_crop_name") or "").strip()
                extra_c = f" · Cây {parent_c}" if parent_c else ""
                specs.append({
                    "subject": pn,
                    "label": "Nguồn gốc / Xuất xứ",
                    "value": f"Xuất xứ từ {attr_loc}{extra_c}",
                })
        elif origin_focus:
            summary_parts.append(
                f"Trong WikiCrop hiện chưa ghi nhận giống / cây trồng {scope_prefix}có xuất xứ trực tiếp từ {loc_disp}."
            )

    def _emit_adapted() -> None:
        if adapted_plants:
            lead = (
                f"Ngoài ra, {scope_prefix}các giống / cây trồng ghi nhận thích nghi hoặc trồng phổ biến tại {loc_disp}"
                if origin_plants
                else f"Trong WikiCrop, {scope_prefix}các giống / cây trồng ghi nhận thích nghi hoặc trồng phổ biến tại {loc_disp}"
            )
            summary_parts.append(f"{lead} ({len(adapted_plants)} kết quả) gồm: {', '.join(adapted_texts)}.")
            for it in adapted_plants:
                pn = str(it.get("plant_name") or "").strip()
                _, attr_loc = _fmt_item(it)
                parent_c = str(it.get("parent_crop_name") or "").strip()
                extra_c = f" · Cây {parent_c}" if parent_c else ""
                specs.append({
                    "subject": pn,
                    "label": "Thích nghi / Trồng phổ biến",
                    "value": f"Thích nghi tại {attr_loc}{extra_c}",
                })

    if origin_focus:
        _emit_origin()
        _emit_adapted()
    elif adapt_focus and adapted_plants:
        _emit_adapted()
        _emit_origin()
    else:
        _emit_origin()
        _emit_adapted()

    if pest_occ:
        p_bits = [f"{p['pest_name']} ({p['sub_location_name']})" if p.get("sub_location_name") else p["pest_name"] for p in pest_occ]
        summary_parts.append(f"Các sâu bệnh ghi nhận phát sinh tại {loc_disp}: {', '.join(p_bits)}.")
    return summary_parts, specs


def _format_author_overview(
    query: str,
    author_members: dict[str, Any],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Định dạng tổng hợp nghịch đảo cho :TacGiaDonVi qua cạnh DUOC_CHON_TAO_BOI (kèm giao với sâu bệnh/kháng bệnh nếu có)."""
    del query
    authors = list(author_members.get("authors") or [])
    bred = list(author_members.get("bred_plants") or [])
    if not authors or not bred:
        return None
    auth_names = [str(a.get("author_name") or "").strip() for a in authors if a.get("author_name")]
    auth_disp = ", ".join(auth_names)
    crop_filters = [str(x).strip() for x in (author_members.get("crop_filter_names") or []) if str(x).strip()]
    pest_filters = [str(x).strip() for x in (author_members.get("pest_filter_names") or []) if str(x).strip()]
    resistant = list(author_members.get("resistant_plants") or [])
    susceptible = list(author_members.get("susceptible_plants") or [])
    scope_prefix = f"đối với cây {', '.join(crop_filters)} " if crop_filters else ""

    summary_parts: list[str] = []
    specs: list[dict[str, str]] = []
    if pest_filters:
        pest_disp = ", ".join(pest_filters)
        if resistant:
            r_names = [str(it.get("plant_name") or "").strip() for it in resistant]
            summary_parts.append(
                f"Trong WikiCrop, {scope_prefix}các giống do {auth_disp} chọn tạo ghi nhận kháng {pest_disp} ({len(resistant)} kết quả) gồm: {', '.join(r_names)}."
            )
            for it in resistant:
                specs.append({
                    "subject": str(it.get("plant_name") or ""),
                    "label": f"Kháng {pest_disp}",
                    "value": f"Do {it.get('sub_author_name') or it.get('author_name') or auth_disp} chọn tạo",
                })
        else:
            summary_parts.append(
                f"Trong WikiCrop hiện chưa ghi nhận cạnh KHANG {pest_disp} trực tiếp trên các giống {scope_prefix}của {auth_disp}."
            )
        if susceptible:
            s_names = [str(it.get("plant_name") or "").strip() for it in susceptible]
            summary_parts.append(
                f"Ghi nhận bị hại bởi {pest_disp}: {', '.join(s_names)}."
            )
        all_names = [str(it.get("plant_name") or "").strip() for it in bred[:20]]
        summary_parts.append(
            f"Tổng số giống {scope_prefix}do {auth_disp} chọn tạo trong WikiCrop: {len(bred)} giống (gồm: {', '.join(all_names)}{'...' if len(bred) > 20 else ''})."
        )
        return summary_parts, specs

    items_txt: list[str] = []
    for it in bred:
        pn = str(it.get("plant_name") or "").strip()
        an = str(it.get("author_name") or "").strip()
        sub = str(it.get("sub_author_name") or "").strip()
        parent_c = str(it.get("parent_crop_name") or "").strip()
        if sub and norm_vi_key(sub) != norm_vi_key(an):
            items_txt.append(f"{pn} ({sub})")
            attr = sub
        else:
            items_txt.append(pn)
            attr = an or auth_disp
        extra_c = f" · Cây {parent_c}" if parent_c else ""
        specs.append({
            "subject": pn,
            "label": "Tác giả / Đơn vị chọn tạo",
            "value": f"Do {attr} chọn tạo{extra_c}",
        })

    summary_parts = [
        f"Trong WikiCrop, {scope_prefix}các giống / cây trồng do {auth_disp} chọn tạo ({len(bred)} kết quả) gồm: {', '.join(items_txt)}."
    ]
    return summary_parts, specs


def _format_concept_overview(
    query: str,
    concept_members: dict[str, Any],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Định dạng tổng hợp nghịch đảo cho :TaiNguyenGen, :BoPhanCay, :GiaiDoanSinhTruong."""
    del query
    concepts = list(concept_members.get("concepts") or [])
    linked = list(concept_members.get("linked_entities") or [])
    stage_facts = list(concept_members.get("stage_facts") or [])
    if not concepts or (not linked and not stage_facts):
        return None
    label_vi = {
        "TaiNguyenGen": "tài nguyên gen",
        "BoPhanCay": "bộ phận cây",
        "GiaiDoanSinhTruong": "giai đoạn sinh trưởng",
    }
    c_disp = ", ".join(str(c.get("concept_name") or "").strip() for c in concepts if c.get("concept_name"))
    c_lbl = str(concepts[0].get("concept_label") or "")
    lbl_text = label_vi.get(c_lbl, "khái niệm")
    summary_parts: list[str] = []
    specs: list[dict[str, str]] = []
    if linked:
        l_names = list(dict.fromkeys(str(it.get("linked_name") or "").strip() for it in linked if it.get("linked_name")))
        summary_parts.append(
            f"Trong WikiCrop, {lbl_text} {c_disp} liên kết với ({len(l_names)} thực thể): {', '.join(l_names[:20])}."
        )
        for it in linked[:20]:
            specs.append({
                "subject": str(it.get("linked_name") or ""),
                "label": lbl_text.capitalize(),
                "value": str(it.get("concept_name") or c_disp),
            })
    if stage_facts:
        notes = []
        for sf in stage_facts[:4]:
            subj = str(sf.get("subject_name") or "").strip()
            summ = _trim_at_word_boundary(str(sf.get("summary") or "").strip(), 220)
            if summ:
                notes.append(f"{subj}: {summ}" if subj else summ)
        if notes:
            summary_parts.append(f"Lưu ý canh tác ở giai đoạn {c_disp}: {' | '.join(notes)}.")
    if not summary_parts:
        return None
    return summary_parts, specs


def _format_environment_overview(
    query: str,
    env_members: dict[str, Any],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Định dạng tổng hợp nghịch đảo cho :DieuKienMoiTruong, tách bạch Thích hợp/Chịu được vs Nhạy cảm."""
    conds = list(env_members.get("conditions") or [])
    suitable = list(env_members.get("suitable_plants") or [])
    sensitive = list(env_members.get("sensitive_plants") or [])
    if not conds or (not suitable and not sensitive):
        return None
    cond_disp = ", ".join(str(c.get("env_name") or "").strip() for c in conds if c.get("env_name"))
    qn = norm_vi_key(query or "")
    sens_focus = any(
        k in qn
        for k in (
            "nhạy cảm", "dễ chết", "chịu kém", "bị ảnh hưởng", "sợ ngập", "sợ mặn",
            "nhay cam", "de chet", "chiu kem", "bi anh huong", "so ngap", "so man",
        )
    )
    summary_parts: list[str] = []
    specs: list[dict[str, str]] = []

    def _emit_suit() -> None:
        if not suitable:
            return
        names = [str(it.get("plant_name") or "").strip() for it in suitable]
        summary_parts.append(
            f"Trong WikiCrop, các cây trồng / giống thích hợp hoặc chịu được {cond_disp} ({len(suitable)} kết quả) gồm: {', '.join(names)}."
        )
        for it in suitable:
            pn = str(it.get("plant_name") or "").strip()
            rt_lbl = "Chịu được" if it.get("rel_type") == "CHIU_DUOC" else "Thích hợp với"
            specs.append({"subject": pn, "label": "Điều kiện môi trường", "value": f"{rt_lbl} {it.get('env_name') or cond_disp}"})

    def _emit_sens() -> None:
        if not sensitive:
            return
        names = [str(it.get("plant_name") or "").strip() for it in sensitive]
        summary_parts.append(
            f"Các cây trồng / giống nhạy cảm với {cond_disp} ({len(sensitive)} kết quả) gồm: {', '.join(names)}."
        )
        for it in sensitive:
            pn = str(it.get("plant_name") or "").strip()
            specs.append({"subject": pn, "label": "Nhạy cảm môi trường", "value": f"Nhạy cảm với {it.get('env_name') or cond_disp}"})

    if sens_focus:
        _emit_sens()
        _emit_suit()
    else:
        _emit_suit()
        _emit_sens()
    return summary_parts, specs


def _format_nutrient_overview(
    query: str,
    nutrient_members: dict[str, Any],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Định dạng tổng hợp nghịch đảo cho dưỡng chất (`CUNG_CAP_DUONG_CHAT` & `ham_luong_dinh_duong`)."""
    del query
    nutrients = list(nutrient_members.get("nutrients") or [])
    plants = list(nutrient_members.get("plants") or [])
    if not plants:
        return None
    nut_disp = ", ".join(str(n.get("nutrient_name") or "").strip() for n in nutrients if n.get("nutrient_name")) or "dưỡng chất này"
    names = [str(p.get("plant_name") or "").strip() for p in plants]
    summary_parts = [
        f"Trong WikiCrop, các cây trồng / giống ghi nhận chứa hoặc cung cấp {nut_disp} ({len(plants)} kết quả) gồm: {', '.join(names)}."
    ]
    specs = [
        {
            "subject": str(p.get("plant_name") or ""),
            "label": str(p.get("nutrient_name") or nut_disp),
            "value": str(p.get("value_text") or f"Cung cấp {p.get('nutrient_name') or nut_disp}"),
        }
        for p in plants
    ]
    return summary_parts, specs


def _format_use_overview(
    query: str,
    use_members: dict[str, Any],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Định dạng tổng hợp nghịch đảo cho :CongDungSanPham qua cạnh DUNG_DE."""
    del query
    uses = list(use_members.get("uses") or [])
    plants = list(use_members.get("plants") or [])
    if not uses or not plants:
        return None
    use_disp = ", ".join(str(u.get("use_name") or "").strip() for u in uses if u.get("use_name"))
    names = [str(p.get("plant_name") or "").strip() for p in plants]
    summary_parts = [
        f"Trong WikiCrop, các cây trồng / giống có công dụng {use_disp} ({len(plants)} kết quả) gồm: {', '.join(names)}."
    ]
    specs = [
        {"subject": str(p.get("plant_name") or ""), "label": "Công dụng", "value": f"Dùng để {p.get('use_name') or use_disp}"}
        for p in plants
    ]
    return summary_parts, specs


def _format_symptom_overview(
    query: str,
    symptom_members: dict[str, Any],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Định dạng tổng hợp nghịch đảo cho :TrieuChung qua cạnh CO_TRIEU_CHUNG."""
    del query
    syms = list(symptom_members.get("symptoms") or [])
    pests = list(symptom_members.get("linked_pests") or [])
    plants = list(symptom_members.get("linked_plants") or [])
    if not syms or (not pests and not plants):
        return None
    sym_disp = ", ".join(str(s.get("symptom_name") or "").strip() for s in syms if s.get("symptom_name"))
    summary_parts: list[str] = []
    specs: list[dict[str, str]] = []
    if pests:
        p_bits = []
        for p in pests:
            pn = str(p.get("entity_name") or "").strip()
            hosts = list(p.get("host_crops") or [])
            p_bits.append(f"{pn} (trên {', '.join(hosts[:4])})" if hosts else pn)
            specs.append({
                "subject": pn,
                "label": "Triệu chứng liên quan",
                "value": f"Có triệu chứng: {p.get('symptom_name') or sym_disp}" + (f" · Cây chủ: {', '.join(hosts[:5])}" if hosts else ""),
            })
        summary_parts.append(
            f"Trong WikiCrop, triệu chứng «{sym_disp}» liên quan đến {len(pests)} sâu bệnh / tác nhân gây hại: {', '.join(p_bits)}."
        )
    if plants:
        pl_names = [str(p.get("entity_name") or "").strip() for p in plants]
        summary_parts.append(
            f"Các cây trồng / giống ghi nhận triệu chứng «{sym_disp}»: {', '.join(pl_names)}."
        )
        for p in plants:
            specs.append({
                "subject": str(p.get("entity_name") or ""),
                "label": "Triệu chứng ghi nhận",
                "value": str(p.get("symptom_name") or sym_disp),
            })
    return summary_parts, specs


def _format_crop_varieties_overview(
    query: str,
    overview: dict[str, Any],
) -> tuple[list[str], list[dict[str, str]]] | None:
    """Định dạng tổng hợp & so sánh đa giống cho câu hỏi 'so sánh/liệt kê các loại/các giống <cây>'."""
    crop_name = str(overview.get("crop_name") or "").strip()
    total = int(overview.get("total_varieties") or 0)
    with_data = int(overview.get("varieties_with_data") or 0)
    subgroups = list(overview.get("subgroups") or [])
    varieties = list(overview.get("varieties") or [])
    all_samples = [str(x).strip() for x in (overview.get("all_sample_names") or []) if str(x or "").strip()]
    direct_unassigned = [str(x).strip() for x in (overview.get("direct_unassigned_varieties") or []) if str(x or "").strip()]
    has_grouped_members = any(bool(sg.get("varieties")) for sg in subgroups) or ("direct_unassigned_varieties" in overview)
    if subgroups and has_grouped_members:
        grouped = {norm_vi_key(str(v)) for sg in subgroups for v in (sg.get("varieties") or []) if str(v or "").strip()}
        unassigned = {norm_vi_key(v) for v in direct_unassigned}
        varieties = [v for v in varieties if norm_vi_key(str(v.get("variety_name") or "")) in unassigned and norm_vi_key(str(v.get("variety_name") or "")) not in grouped]
        all_samples = direct_unassigned
    if not crop_name or total <= 0:
        return None

    para1_parts = [f"Trong WikiCrop hiện ghi nhận {total} giống thuộc cây {crop_name}"]
    if with_data > 0:
        if total > with_data:
            para1_parts.append(
                f" (trong đó {with_data} giống có thông số nông học chi tiết, {total - with_data} giống mới ghi nhận tên trong danh mục)"
            )
        else:
            para1_parts.append(f" (trong đó {with_data} giống có thông số nông học chi tiết)")
    para1_parts.append(".")
    if subgroups and not has_grouped_members:
        sg_bits = [f"{sg['name']} ({sg['count']} giống)" for sg in subgroups if sg.get("name")]
        if sg_bits:
            para1_parts.append(f" Các phân nhóm chính gồm: {', '.join(sg_bits)}.")
    summary_parts = ["".join(para1_parts)]

    specs: list[dict[str, str]] = []
    prose_items: list[str] = []
    detailed_names_seen: set[str] = set()
    no_spec_names: list[str] = []
    no_spec_seen: set[str] = set()
    if subgroups and has_grouped_members:
        grouped_lines = []
        for sg in subgroups:
            name = str(sg.get("name") or "").strip()
            if not name:
                continue
            members = [str(v).strip() for v in (sg.get("varieties") or []) if str(v or "").strip()]
            count = int(sg.get("count") or len(members))
            if members:
                grouped_lines.append(f"{name} ({count} gi\u1ed1ng: {', '.join(members)})")
                value = ", ".join(members)
            else:
                grouped_lines.append(f"{name} (ch\u01b0a ghi nh\u1eadn gi\u1ed1ng con ri\u00eang)")
                value = "Ch\u01b0a ghi nh\u1eadn gi\u1ed1ng con ri\u00eang"
            specs.append({"subject": name, "label": "C\u00e1c gi\u1ed1ng thu\u1ed9c ph\u00e2n nh\u00f3m", "value": value})
        if grouped_lines:
            summary_parts.append(f"C\u00e1c ph\u00e2n nh\u00f3m: {'; '.join(grouped_lines)}.")
        if direct_unassigned:
            summary_parts.append(f"C\u00e1c gi\u1ed1ng {crop_name} ghi nh\u1eadn tr\u1ef1c ti\u1ebfp (ch\u01b0a x\u1ebfp v\u00e0o ph\u00e2n nh\u00f3m con): {', '.join(direct_unassigned)}.")
            specs.append({"subject": crop_name, "label": "C\u00e1c gi\u1ed1ng ghi nh\u1eadn tr\u1ef1c ti\u1ebfp", "value": ", ".join(direct_unassigned)})

    def _safe_trim_overview_val(text: str, limit: int = 180) -> str:
        raw_t = str(text or "").strip()
        if len(raw_t) <= limit:
            return raw_t
        trimmed = _trim_at_word_boundary(raw_t, limit).rstrip(" ;,")
        if trimmed.count("(") > trimmed.count(")"):
            close_idx = raw_t.find(")", len(trimmed))
            if close_idx != -1 and close_idx <= limit + 60:
                return raw_t[: close_idx + 1].strip()
            open_idx = trimmed.rfind("(")
            if open_idx > 0:
                return trimmed[:open_idx].rstrip(" ;,")
        return trimmed

    def _detect_overview_requested_fields(q_raw: str) -> tuple[str, set[str]]:
        from wikicrop_kg.graph.semantic_router import detect_recommendation_traits_semantic

        qn_ov = norm_vi_key(q_raw or "")
        asks_general_compare = bool(
            re.search(
                r"\b(?:so\s+sánh|khác\s+nhau|thông\s+số|đặc\s+điểm|chi\s+tiết|tổng\s+quan|mô\s+tả)\b",
                qn_ov,
            )
        )
        sem_traits = set(detect_recommendation_traits_semantic(q_raw))
        fields: set[str] = set()
        if "thoi_gian_sinh_truong" in sem_traits or re.search(
            r"\b(?:thời\s+gian\s+sinh\s+trưởng|tgst|ngắn\s+ngày|dài\s+ngày|mấy\s+ngày|bao\s+nhiêu\s+ngày)\b",
            qn_ov,
        ):
            fields.add("duration")
        if "nang_suat" in sem_traits or re.search(
            r"\b(?:năng\s+suất|sản\s+lượng|tấn/ha|tạ/ha)\b",
            qn_ov,
        ):
            fields.add("yield_val")
        if re.search(r"\b(?:chiều\s+cao|cao\s+cây|độ\s+cao)\b", qn_ov):
            fields.add("height")
        if "khang_sau_benh" in sem_traits or re.search(
            r"\b(?:kháng|chống\s+chịu|chịu\s+mặn|chịu\s+phèn|chịu\s+hạn|sâu\s+bệnh)\b",
            qn_ov,
        ):
            fields.add("resistance")
        if "pham_chat_cam_quan" in sem_traits or "chat_luong" in sem_traits or re.search(
            r"\b(?:chất\s+lượng|phẩm\s+chất|thơm|dẻo|ngon|hương\s+vị|dài\s+hạt|gạo)\b",
            qn_ov,
        ):
            fields.add("quality")
        if fields and not asks_general_compare:
            return "selected_fields", fields
        asks_name_only = bool(
            re.search(
                r"\b(?:liệt\s+kê|danh\s+sách|tên\s+(?:các\s+)?giống|gồm\s+những\s+giống|có\s+những\s+giống\s+nào|các\s+giống\s+.*\s+là\s+gì)\b",
                qn_ov,
            )
        )
        if asks_name_only and not asks_general_compare and not fields:
            return "name_only", set()
        return "full", {"duration", "yield_val", "height", "resistance", "quality"}

    overview_mode, requested_fields = _detect_overview_requested_fields(query)

    for v in varieties:
        vn = str(v.get("variety_name") or "").strip()
        if not vn:
            continue
        vn_key = norm_vi_key(vn)
        bits: list[str] = []
        if "duration" in requested_fields and v.get("duration"):
            bits.append(f"TGST: {_safe_trim_overview_val(str(v['duration']), 60)}")
        if "yield_val" in requested_fields and v.get("yield_val"):
            bits.append(f"Năng suất: {_safe_trim_overview_val(str(v['yield_val']), 60)}")
        if "height" in requested_fields and v.get("height"):
            bits.append(f"Cao: {_safe_trim_overview_val(str(v['height']), 40)}")
        if "resistance" in requested_fields and v.get("resistance"):
            res_ann = annotate_agronomic_scale("khả năng kháng sâu bệnh", str(v["resistance"]))
            bits.append(f"Kháng/chịu: {_safe_trim_overview_val(res_ann, 240)}")
        if "quality" in requested_fields and v.get("quality"):
            qual_ann = annotate_agronomic_scale("chất lượng", str(v["quality"]))
            bits.append(f"Đặc tính: {_safe_trim_overview_val(qual_ann, 240)}")
        if overview_mode == "full" and not bits and v.get("other_traits"):
            bits.extend(_safe_trim_overview_val(annotate_agronomic_scale("", str(x)), 160) for x in list(v["other_traits"])[:2])
        if overview_mode == "name_only":
            detailed_names_seen.add(vn_key)
            prose_items.append(vn)
            specs.append({"subject": vn, "label": "Giống cây", "value": "Có dữ liệu chi tiết" if (v.get("duration") or v.get("yield_val") or v.get("height") or v.get("resistance") or v.get("quality")) else "Ghi nhận trong danh mục"})
        elif bits:
            val_str = " · ".join(bits)
            spec_label = "Thông số so sánh" if overview_mode == "full" else "Thông số theo yêu cầu"
            specs.append({"subject": vn, "label": spec_label, "value": val_str})
            prose_items.append(f"{vn} ({val_str})")
            detailed_names_seen.add(vn_key)
        elif vn_key not in no_spec_seen:
            no_spec_seen.add(vn_key)
            no_spec_names.append(vn)

    for nm in all_samples:
        nm_key = norm_vi_key(nm)
        if nm_key and nm_key not in detailed_names_seen and nm_key not in no_spec_seen:
            no_spec_seen.add(nm_key)
            no_spec_names.append(nm)

    if overview_mode == "name_only":
        all_names = list(dict.fromkeys([*prose_items, *no_spec_names]))
        if all_names and not (subgroups and has_grouped_members and direct_unassigned):
            summary_parts.append(
                f"Danh sách {len(all_names)} giống {crop_name} trong WikiCrop: "
                + ", ".join(all_names)
                + "."
            )
    elif prose_items:
        total_detailed = len(prose_items)
        heading_prefix = (
            f"So sánh chi tiết toàn bộ {total_detailed} giống {crop_name} có thông số nông học: "
            if overview_mode == "full"
            else f"Thông số được hỏi của {total_detailed} giống {crop_name}: "
        )
        if total_detailed <= 15:
            summary_parts.append(heading_prefix + "; ".join(prose_items) + ".")
        else:
            chunk_size = 15
            for start_idx in range(0, total_detailed, chunk_size):
                chunk = prose_items[start_idx:start_idx + chunk_size]
                end_idx = start_idx + len(chunk)
                chunk_hdr = (
                    f"So sánh chi tiết giống {crop_name} ({start_idx + 1}–{end_idx}/{total_detailed}): "
                    if overview_mode == "full"
                    else f"Thông số được hỏi của giống {crop_name} ({start_idx + 1}–{end_idx}/{total_detailed}): "
                )
                summary_parts.append(chunk_hdr + "; ".join(chunk) + ".")

    if overview_mode != "name_only":
        if no_spec_names:
            summary_parts.append(
                f"Các giống {crop_name} khác đã ghi nhận trong WikiCrop ({len(no_spec_names)} giống, chưa có bảng thông số định lượng chi tiết trong tài liệu gốc): {', '.join(no_spec_names)}."
            )
            specs.append({
                "subject": f"Các giống {crop_name} khác ({len(no_spec_names)} giống)",
                "label": "Chưa có thông số định lượng",
                "value": ", ".join(no_spec_names),
            })
        elif not prose_items and all_samples:
            summary_parts.append(
                f"Các giống {crop_name} ghi nhận trong kho gồm: {', '.join(all_samples)}."
            )
    return summary_parts, specs


def format_web_answer(
    query: str,
    raw_answer: str,
    *,
    mode_used: str = "local",
    refused: bool = False,
    entities: list[dict[str, Any]] | None = None,
    facts: list[dict[str, Any]] | None = None,
    relationships: list[dict[str, Any]] | None = None,
    text_units: list[dict[str, Any]] | None = None,
    rejected_units: list[dict[str, Any]] | None = None,
    communities: list[dict[str, Any]] | None = None,
    crop_groups: list[dict[str, Any]] | None = None,
    taxonomy: list[dict[str, Any]] | None = None,
    material_usage: list[dict[str, Any]] | None = None,
    variety_trait_facts: list[dict[str, Any]] | None = None,
    wanted_rec_traits: list[str] | None = None,
    global_analytics: dict[str, Any] | None = None,
    taxon_members: list[dict[str, Any]] | None = None,
    taxon_pests: list[dict[str, Any]] | None = None,
    group_members: list[dict[str, Any]] | None = None,
    location_members: dict[str, Any] | None = None,
    author_members: dict[str, Any] | None = None,
    env_members: dict[str, Any] | None = None,
    use_members: dict[str, Any] | None = None,
    nutrient_members: dict[str, Any] | None = None,
    symptom_members: dict[str, Any] | None = None,
    concept_members: dict[str, Any] | None = None,
    crop_varieties_overview: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tạo câu trả lời tự nhiên (summary_paragraphs) và bảng thông số gọn (key_specs) cho Web UI."""
    raw_clean = _clean_display_text((raw_answer or "").strip())
    if refused:
        pts = [raw_clean] if raw_clean else []
        return {
            "summary_paragraphs": pts,
            "key_specs": [],
            "answer_points": pts,
        }

    ents = entities or []
    f_list = facts or []
    rels = relationships or []
    units = text_units or []
    comms = communities or []
    groups = crop_groups or []
    tax_rows = taxonomy or []
    mat_rows = material_usage or []

    scope = _build_plant_scope(query, ents, rels)
    variety_surfaces = scope["variety_surfaces"]
    parent_crop_noise = scope["parent_crop_noise"]
    target_subjects = _extract_ordered_target_subjects(query, ents, scope)
    is_multi_subject = len(target_subjects) >= 2

    crop_surfs_non_taxon = {
        cs for cs in scope["crop_surfaces"]
        if any(
            not re.search(r"(?<!\w)(?:họ|bộ|chi)\s+$", norm_vi_key(query or "")[: m.start()])
            for m in re.finditer(rf"(?<!\w){re.escape(cs)}(?!\w)", norm_vi_key(query or ""))
        )
    }

    if group_members and not variety_surfaces and not crop_surfs_non_taxon:
        grp_overview = _format_crop_group_overview(query, group_members)
        if grp_overview is not None:
            g_paras, g_specs = grp_overview
            return {
                "summary_paragraphs": g_paras,
                "key_specs": g_specs,
                "answer_points": g_paras,
            }

    if taxon_members and not variety_surfaces and not crop_surfs_non_taxon:
        tax_overview = _format_taxon_overview(query, taxon_members, taxon_pests=taxon_pests)
        if tax_overview is not None:
            t_paras, t_specs = tax_overview
            return {
                "summary_paragraphs": t_paras,
                "key_specs": t_specs,
                "answer_points": t_paras,
            }

    if author_members:
        au_overview = _format_author_overview(query, author_members)
        if au_overview is not None:
            a_paras, a_specs = au_overview
            return {
                "summary_paragraphs": a_paras,
                "key_specs": a_specs,
                "answer_points": a_paras,
            }

    if location_members:
        loc_overview = _format_location_overview(query, location_members)
        if loc_overview is not None:
            l_paras, l_specs = loc_overview
            return {
                "summary_paragraphs": l_paras,
                "key_specs": l_specs,
                "answer_points": l_paras,
            }

    if symptom_members:
        sy_overview = _format_symptom_overview(query, symptom_members)
        if sy_overview is not None:
            s_paras, s_specs = sy_overview
            return {
                "summary_paragraphs": s_paras,
                "key_specs": s_specs,
                "answer_points": s_paras,
            }

    if env_members:
        en_overview = _format_environment_overview(query, env_members)
        if en_overview is not None:
            e_paras, e_specs = en_overview
            return {
                "summary_paragraphs": e_paras,
                "key_specs": e_specs,
                "answer_points": e_paras,
            }

    if use_members:
        us_overview = _format_use_overview(query, use_members)
        if us_overview is not None:
            u_paras, u_specs = us_overview
            return {
                "summary_paragraphs": u_paras,
                "key_specs": u_specs,
                "answer_points": u_paras,
            }

    if nutrient_members:
        nu_overview = _format_nutrient_overview(query, nutrient_members)
        if nu_overview is not None:
            n_paras, n_specs = nu_overview
            return {
                "summary_paragraphs": n_paras,
                "key_specs": n_specs,
                "answer_points": n_paras,
            }

    if concept_members:
        cm_overview = _format_concept_overview(query, concept_members)
        if cm_overview is not None:
            c_paras, c_specs = cm_overview
            return {
                "summary_paragraphs": c_paras,
                "key_specs": c_specs,
                "answer_points": c_paras,
            }

    if crop_varieties_overview:
        cv_overview = _format_crop_varieties_overview(query, crop_varieties_overview)
        if cv_overview is not None:
            cv_paras, cv_specs = cv_overview
            return {
                "summary_paragraphs": cv_paras,
                "key_specs": cv_specs,
                "answer_points": cv_paras,
            }

    if mode_used == "global":
        if isinstance(global_analytics, dict) and global_analytics.get("summary_paragraphs"):
            g_paras = [str(p).strip() for p in global_analytics["summary_paragraphs"] if str(p).strip()]
            g_specs = list(global_analytics.get("key_specs") or [])
            return {
                "summary_paragraphs": g_paras,
                "key_specs": g_specs,
                "answer_points": g_paras,
            }
        global_res = _format_global_overview(query, comms, groups, variety_surfaces, ents)
        if global_res is not None:
            g_paras, g_specs = global_res
            return {
                "summary_paragraphs": g_paras,
                "key_specs": g_specs,
                "answer_points": g_paras,
            }

    pest_focus = _extract_pest_focus(query, ents)
    crop_subjects = {
        norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))
        for e in ents
        if (str(e.get("label") or "") == "CayTrong" or _is_crop_key(str(e.get("entity_key") or "")))
        and str(e.get("ten") or e.get("ten_chinh") or "").strip()
    }
    foreign_surfaces = _collect_foreign_plant_surfaces(ents, f_list, rels, units, scope)
    prov_filter_on = bool(
        not scope["is_cross_crop"] and (scope["variety_surfaces"] or scope["crop_surfaces"])
    )
    in_scope_blobs, foreign_blobs = (
        _collect_provenance_blobs(f_list, units, rejected_units or [], scope, rels, parent_crop_noise)
        if prov_filter_on
        else ([], [])
    )
    points = split_answer_points(raw_clean)
    from wikicrop_kg.graph.semantic_router import classify_query_intents_semantic

    _sem_intents_fmt = classify_query_intents_semantic(query or "", entities=ents)
    intent_flags_pre_check = "cross_crop_rel" in _sem_intents_fmt

    prose_candidates: list[str] = []
    anaphora_prose: list[str] = []
    table_points: list[str] = []
    structured_fallbacks: list[str] = []

    for pt in points:
        if "Tên giống" in pt and " — " in pt:
            table_points.append(pt)
            row_subj = ""
            highlights: list[str] = []
            for cell in pt.split(" — "):
                if ":" not in cell:
                    continue
                k, v = [x.strip() for x in cell.split(":", 1)]
                if re.match(r"^Tên giống(?:\s+lúa)?$", k, re.IGNORECASE):
                    row_subj = v
                elif not _PLACEHOLDER_VAL_RE.match(v):
                    v_ann = annotate_agronomic_scale(k, v)
                    highlights.append(f"{k.lower()} {v_ann}")
            if row_subj and highlights and _is_subject_in_scope(row_subj, scope, relationships=rels):
                prose_candidates.append(f"{row_subj} có {', '.join(highlights[:4])}.")
            continue

        # Chặn triệt để dòng `Tên cây/giống khác: ...` (vd "Lúa HATRI 200: ... hạt gạo") lọt vào câu hỏi 1 giống cụ thể
        colon_m = re.match(r"^([^:]{2,45}):\s+(.+)$", pt)
        if (
            colon_m
            and (variety_surfaces or scope["crop_surfaces"])
            and not is_multi_subject
            and not intent_flags_pre_check
        ):
            lead_subj = colon_m.group(1).strip()
            lead_subj_n = norm_vi_key(lead_subj)
            is_known_foreign_prefix = (
                lead_subj_n in foreign_surfaces
                or (
                    re.search(r"\b(?:lúa|ngô|mía|khoai|sầu riêng|xoài|bưởi|ổi|chuối|mận|đậu|lạc|mè|dưa|bông|cà|ớt)\b", lead_subj_n)
                    and not _is_subject_in_scope(lead_subj, scope, relationships=rels)
                )
            )
            if is_known_foreign_prefix:
                continue

        if _is_parent_noise_line(pt, variety_surfaces, parent_crop_noise):
            continue
        if _sentence_has_foreign_plant(pt, scope, foreign_surfaces):
            continue
        if _is_from_foreign_provenance(pt, foreign_blobs, in_scope_blobs):
            continue

        had_raw_rel = bool(_REL_TOKEN_RE.search(pt) or _HUMANIZED_REL_RE.search(pt))
        if had_raw_rel or _STRUCTURED_FACT_RE.match(pt) or _SYNTH_PEST_LINE_RE.match(pt):
            structured_fallbacks.append(pt)
        else:
            cleaned_pt = _clean_prose_sentence(pt)
            if cleaned_pt:
                _pt_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned_pt) if s.strip()]
                _kept_sents = [
                    s for s in _pt_sents
                    if not (
                        _DANGLING_NEG_FRAGMENT_RE.match(s)
                        and not any(
                            re.search(rf"(?<!\w){re.escape(sf)}(?!\w)", norm_vi_key(s))
                            for sf in (variety_surfaces or scope["crop_surfaces"])
                            if len(sf) >= 2
                        )
                    )
                ]
                cleaned_pt = " ".join(_kept_sents).strip()
                if not cleaned_pt:
                    continue
                cleaned_pt = annotate_agronomic_scale(cleaned_pt, cleaned_pt) if re.search(r"\b(?:cấp|điểm|mức\s+độ)\b", cleaned_pt, re.IGNORECASE) else cleaned_pt
                if _DANGLING_ANAPHORA_RE.match(cleaned_pt):
                    anaphora_prose.append(cleaned_pt)
                else:
                    prose_candidates.append(cleaned_pt)

    lead_sentences, lead_specs, intent_flags = _build_direct_graph_answers(
        query,
        scope=scope,
        entities=ents,
        facts=f_list,
        relationships=rels,
        text_units=units,
        table_points=table_points,
        taxonomy=tax_rows,
        material_usage=mat_rows,
        pest_focus=pest_focus,
        foreign_surfaces=foreign_surfaces,
        variety_trait_facts=variety_trait_facts,
        wanted_rec_traits=wanted_rec_traits,
        target_subjects=target_subjects or None,
    )

    if intent_flags.get("variety_recommendation_only") and lead_sentences and lead_specs:
        return {
            "summary_paragraphs": list(lead_sentences),
            "key_specs": list(lead_specs),
            "answer_points": list(lead_sentences),
        }

    if (
        intent_flags["has_material_focus"]
        and intent_flags["linked_materials"]
        and not pest_focus
    ):
        # Câu hỏi trực tiếp về hoạt chất mà không nêu bệnh cụ thể -> giữ đúng kết quả từ material_usage, không kéo sâu bệnh lạc của cây khác
        if lead_sentences:
            prose_candidates = []
    elif intent_flags["has_material_focus"] and intent_flags["linked_materials"]:
        mat_terms = intent_flags["linked_materials"]
        prose_candidates = [
            p for p in prose_candidates
            if any(re.search(rf"(?<!\w){re.escape(mt)}(?!\w)", norm_vi_key(p)) for mt in mat_terms)
        ]

    if pest_focus and not intent_flags["wants_resistant_varieties"]:
        split_pest_prose: list[str] = []
        for p in prose_candidates:
            sents_p = _split_complete_sentences(p)
            if len(sents_p) > 1:
                for sp_i in sents_p:
                    cs_i = _clean_prose_sentence(sp_i)
                    if cs_i:
                        split_pest_prose.append(cs_i)
            else:
                split_pest_prose.append(p)
        prose_candidates = split_pest_prose
        pest_prose = [p for p in prose_candidates if _matches_pest_focus(p, pest_focus)]
        if pest_prose or any(_matches_pest_focus(" ".join(str(x) for x in (f.get("target_pests") or [])), pest_focus) for f in f_list):
            prose_candidates = pest_prose
        else:
            # Even when no structured guidance matched, never keep spray sentences or sentences
            # targeting a different pest/disease or dangling anaphora ("Do đó trừ các loài cỏ này...").
            _qn_pf_else = norm_vi_key(query or "")
            _wrong_pest_mention_re = re.compile(
                r"\b(?:bệnh|sâu|rầy|rệp|bọ\s+trĩ|nhện|ốc)\s+[a-zà-ỹđ]+",
                re.IGNORECASE,
            )
            prose_candidates = [
                p for p in prose_candidates
                if _matches_pest_focus(p, pest_focus)
                or (
                    not _DANGLING_ANAPHORA_RE.match(p)
                    and not _wrong_pest_mention_re.search(p)
                    and not (
                        any(k in _qn_pf_else for k in ("phòng trừ", "đặc trị", "trị ", "thuốc", "phun", "xịt"))
                        and re.search(
                            r"\b(?:phun\s+thuốc|sử\s+dụng\s+các\s+l[oọ]ại\s+thuốc|trừ\s+(?:đạo\s+ôn|khô\s+vằn|rầy|sâu\s+cuốn\s+lá|sâu\s+đục\s+thân)|phòng\s+trừ\s+bệnh\s+virus)\b",
                            p,
                            re.IGNORECASE,
                        )
                    )
                )
            ]

    active_groups_fmt = _active_asked_trait_groups(query, target_subjects, entities=ents)
    has_broad_fmt = bool(
        re.search(
            r"\b(?:toàn\s+diện|tổng\s+quan|khác\s+nhau\s+(?:gì|như\s+thế\s+nào|thế\s+nào|ra\s+sao))\b",
            norm_vi_key(query or ""),
        )
    )
    _single_is_broad_cult = (
        len(active_groups_fmt) == 1
        and active_groups_fmt[0][0] == "đất & kỹ thuật canh tác"
        and bool(
            re.search(
                r"\b(?:cách\s+trồng|kỹ\s+thuật\s+trồng|trồng\s+như\s+thế\s+nào|quy\s+trình\s+trồng|cách\s+canh\s+tác|kỹ\s+thuật\s+canh\s+tác|quy\s+trình\s+canh\s+tác|canh\s+tác\s+như\s+thế\s+nào|hướng\s+dẫn\s+(?:trồng|canh\s+tác))\b",
                norm_vi_key(query or ""),
            )
        )
    )
    is_focused_trait_query = (
        bool(target_subjects)
        and bool(active_groups_fmt)
        and not has_broad_fmt
        and not _single_is_broad_cult
        and not intent_flags["taxonomy_only"]
        and not intent_flags["cross_rel_only"]
        and not intent_flags["variety_recommendation_only"]
        and not intent_flags["has_material_focus"]
        and not pest_focus
    )
    is_focused_single_trait = is_focused_trait_query and len(target_subjects) == 1 and not is_multi_subject
    _asked_group_names = {gn for gn, _qh, _lhs in active_groups_fmt}
    _unasked_cult_noise_re = re.compile(
        r"\b(?:ngâm\s+ủ|ủ\s+ngâm|ngâm\s+giống|bón\s+lót|phân\s+phân|quản\s+lý\s+nước)\b",
        re.IGNORECASE,
    )
    focused_l_hints: list[str] = [lh for _gn, _qh, lhs in active_groups_fmt for lh in lhs]
    if is_focused_trait_query and focused_l_hints:
        prose_candidates = [
            p for p in prose_candidates
            if _has_word_cue(norm_vi_key(p), focused_l_hints)
            and not (
                "đất & kỹ thuật canh tác" not in _asked_group_names
                and _unasked_cult_noise_re.search(p)
                and not re.search(r"\d+(?:[.,]\d+)?\s*(?:tấn/ha|ngày|tháng)\b", p, re.IGNORECASE)
            )
        ]

    _BROAD_CULT_HIST_NOISE_RE = re.compile(
        r"\b(?:thuần\s+hóa|tiến\s+h[oó]a|tổ\s+tiên|lúa\s+dại|lúa\s+hoang|lúa\s+gié\s+hoang|lúa\s+ma|lúa\s+trời|xuất\s+hiện\s+sớm\s+và\s+tồn\s+tại\s+lâu\s+đời|\bgdp\b|hoa\s+kỳ\s+hay\s+australia|gây\s+nhiều\s+tranh\s+luận|bản\s+đồ\s+genome|di\s+thực|phát\s+tán|et\s+al\.|cho\s+rằng|cách\s+đây\s+\d+|lúa\s+châu\s+phi|oryza\s+(?:glaberrima|rufipogon|nivara)|phân\s+bố\s+địa\s+lý|serological\s+reaction|loại\s+phụ)\b|\(\d{4}[a-z]?\)",
        re.IGNORECASE,
    )
    _BROAD_CULT_ACTION_CUES = (
        "làm đất", "gieo", "cấy", "bón phân", "tưới", "nước", "mật độ",
        "khoảng cách", "chăm sóc", "làm cỏ", "sục bùn", "thu hoạch", "thời vụ", "ngâm ủ",
    )
    _filter_hist_noise = _single_is_broad_cult or bool({"đất & kỹ thuật canh tác", "bón phân"} & _asked_group_names)
    if _filter_hist_noise and prose_candidates:
        _non_hist_prose = [
            p for p in prose_candidates
            if not _BROAD_CULT_HIST_NOISE_RE.search(p)
            and not re.match(r"^\s*đóng\s+vai\s+trò\b", p, re.IGNORECASE)
        ]
        if _non_hist_prose or lead_sentences or units:
            prose_candidates = _non_hist_prose

    aspect_count = _count_query_aspects(query)
    max_prose = 5 if aspect_count <= 1 else (9 if aspect_count == 2 else min(14, 4 + aspect_count * 2))
    if is_multi_subject and is_focused_trait_query and len(lead_sentences) >= len(target_subjects):
        max_prose = min(max_prose, len(lead_sentences) + 2)
    max_extra = max(4, aspect_count * 3)

    # Nếu chưa có đủ câu văn tự nhiên (hoặc câu hỏi nhiều khía cạnh, hoặc nêu rõ vật tư/hoạt chất chưa có trong bản nháp),
    # bổ sung câu sạch đúng phạm vi từ đoạn văn gốc
    _qn_nm = norm_vi_key(query or "")
    _named_mat_surfs: list[str] = []
    for _me_nm in entities:
        if str(_me_nm.get("label") or "") not in {"SanPhamVatTu", "HoatChatDuongChat"}:
            continue
        _mn_nm = norm_vi_key(str(_me_nm.get("ten") or _me_nm.get("ten_chinh") or ""))
        if (
            len(_mn_nm) >= 5
            and _mn_nm not in {"phân bón", "thuốc bvtv", "thuốc trừ sâu", "vật tư"}
            and re.search(rf"(?<!\w){re.escape(_mn_nm)}(?!\w)", _qn_nm)
            and _mn_nm not in _named_mat_surfs
        ):
            _named_mat_surfs.append(_mn_nm)
    _draft_blob_nm = norm_vi_key(" ".join([*lead_sentences, *prose_candidates]))
    _missing_named_mats = [
        _mn_nm for _mn_nm in _named_mat_surfs
        if not re.search(rf"(?<!\w){re.escape(_mn_nm)}(?!\w)", _draft_blob_nm)
    ]
    q_toks = set(_content_tokens(query))
    need_extra = (
        (
            bool(_missing_named_mats)
            or len(lead_sentences) + len(prose_candidates) < (1 if is_focused_trait_query else max(2, max_prose if aspect_count >= 2 else 2))
        )
        and not intent_flags["taxonomy_only"]
        and not (intent_flags["cross_rel_only"] and bool(lead_sentences))
        and not (intent_flags["has_material_focus"] and bool(lead_sentences) and not _missing_named_mats)
    )
    if need_extra:
        extra_pool: list[tuple[float, str]] = []
        extra_fallback_pool: list[tuple[float, str]] = []
        if mode_used == "global":
            for c in comms[:4]:
                for s in _split_complete_sentences(str(c.get("tom_tat") or "")):
                    cleaned_c = _clean_prose_sentence(s)
                    if cleaned_c and not _sentence_has_foreign_plant(cleaned_c, scope, foreign_surfaces):
                        ov = len(q_toks & set(_content_tokens(cleaned_c)))
                        extra_pool.append((float(ov), cleaned_c))
        for u in units[:max(8, aspect_count * 4)]:
            if u.get("source_quarantined"):
                continue
            _u_heading_matches_pest = bool(pest_focus) and _matches_pest_focus(
                f"{u.get('heading_path') or u.get('section_path') or ''} {u.get('page_title') or u.get('trang_nguon') or ''}",
                pest_focus,
            )
            # Với câu hỏi 1 cây/giống cụ thể, áp dụng allowlist nghiêm ngặt theo trang nguồn + provenance
            is_general_list_page = False
            if (
                (variety_surfaces or scope["crop_surfaces"])
                and not is_multi_subject
                and not intent_flags["wants_cross_rel"]
            ):
                u_title_n = norm_vi_key(str(u.get("page_title") or u.get("trang_nguon") or ""))
                pt_bare = re.sub(r"^(?:cây|giống|kỹ thuật trồng và chăm sóc|danh sách giống|các giống)\s+", "", u_title_n).strip()
                is_exact_crop_page = bool(pt_bare) and (
                    pt_bare in scope["crop_surfaces"]
                    or (
                        slugify_vi(pt_bare) in scope["allowed_crop_slugs"]
                        and not any(slugify_vi(cs) == slugify_vi(pt_bare) and cs != pt_bare for cs in scope["crop_surfaces"])
                    )
                )
                is_dedicated_pest_page = bool(_u_heading_matches_pest) and bool(
                    re.match(r"^(?:bệnh|sâu|rầy|rệp|nhện|bọ|tuyến\s+trùng)\b", u_title_n)
                )
                is_list_page = bool(re.match(r"^(?:danh sách|các giống)\b", u_title_n))
                if is_dedicated_pest_page:
                    is_general_list_page = False
                elif variety_surfaces:
                    is_target_var_page = any(
                        re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", u_title_n) for vs in variety_surfaces
                    )
                    if not (is_target_var_page or is_exact_crop_page):
                        continue
                    is_general_list_page = is_exact_crop_page and not is_target_var_page and is_list_page
                else:
                    if not (is_exact_crop_page or (is_list_page and _text_mentions_scope_exact(norm_vi_key(str(u.get("clean_text") or u.get("noi_dung") or "")), scope["crop_surfaces"]))):
                        continue
                    is_general_list_page = is_list_page and not is_exact_crop_page
            txt = str(u.get("resolved_clean_text") or u.get("clean_text") or u.get("noi_dung") or "")
            for s in _split_complete_sentences(txt):
                cleaned_s = _clean_prose_sentence(s)
                if not cleaned_s:
                    continue
                if re.search(
                    r"(?:bản\s+thảo\s+cương\s+mục|hồ\s+nam\s+dược\s+vật\s+chí|trung\s+dược|đông\s+y|y\s+học\s+cổ\s+truyền|dược\s+tính\s+cổ\s+truyền)",
                    cleaned_s,
                    re.IGNORECASE,
                ):
                    continue
                if is_general_list_page and not any(
                    re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", norm_vi_key(cleaned_s))
                    for vs in (variety_surfaces or scope["crop_surfaces"])
                ):
                    continue
                if _is_parent_noise_line(cleaned_s, variety_surfaces, parent_crop_noise):
                    continue
                if _sentence_has_foreign_plant(cleaned_s, scope, foreign_surfaces):
                    continue
                if _is_from_foreign_provenance(cleaned_s, foreign_blobs, in_scope_blobs):
                    continue
                if pest_focus:
                    _other_pf_re = re.compile(
                        r"\b(?:đạo\s+ôn|vàng\s+lùn|lùn\s+xoắn\s+lá|khô\s+vằn|lùn\s+sọc\s+đen|bạc\s+lá|rầy\s+nâu|sâu\s+cuốn\s+lá|sâu\s+đục\s+thân)\b",
                        re.IGNORECASE,
                    )
                    _cs_matches_pf = _matches_pest_focus(cleaned_s, pest_focus)
                    if not _cs_matches_pf:
                        if not _u_heading_matches_pest:
                            continue
                        if _other_pf_re.search(cleaned_s):
                            continue
                if re.search(r"\b(?:cấp|điểm|mức\s+độ)\b", cleaned_s, re.IGNORECASE):
                    cleaned_s = annotate_agronomic_scale(cleaned_s, cleaned_s)
                sn = norm_vi_key(cleaned_s)
                if "stt:" in sn or _PLACEHOLDER_VAL_RE.match(cleaned_s):
                    continue
                if is_focused_trait_query and focused_l_hints and not _has_word_cue(sn, focused_l_hints):
                    continue
                if (
                    is_focused_trait_query
                    and "đất & kỹ thuật canh tác" not in _asked_group_names
                    and _unasked_cult_noise_re.search(cleaned_s)
                    and not re.search(r"\d+(?:[.,]\d+)?\s*(?:tấn/ha|ngày|tháng)\b", cleaned_s, re.IGNORECASE)
                ):
                    continue
                s_toks = set(_content_tokens(cleaned_s))
                ov = len(q_toks & s_toks)
                var_bonus = 2.5 if (ov > 0 and any(re.search(rf"(?<!\w){re.escape(vs)}(?!\w)", sn) for vs in variety_surfaces)) else 0.0
                # Boost sentences that directly mention a matched material/active entity (prevents generic crop/fertilizer prose from crowding it out)
                _mat_bonus = 0.0
                for _mn_b in _named_mat_surfs:
                    if re.search(rf"(?<!\w){re.escape(_mn_b)}(?!\w)", sn):
                        _mat_bonus = max(_mat_bonus, 6.0 if " " in _mn_b else 4.0)
                score_s = ov + var_bonus + _mat_bonus
                if _u_heading_matches_pest and any(kw in sn for kw in ("triệu chứng", "bệnh hại trên", "vết bệnh", "hình thoi", "thời tiết")):
                    score_s += 3.0
                if score_s <= 0:
                    continue
                if _DANGLING_NEG_FRAGMENT_RE.match(cleaned_s) and not any(
                    re.search(rf"(?<!\w){re.escape(sf)}(?!\w)", norm_vi_key(cleaned_s))
                    for sf in (variety_surfaces or scope["crop_surfaces"])
                    if len(sf) >= 2
                ):
                    continue
                if _DANGLING_ANAPHORA_RE.match(cleaned_s):
                    extra_fallback_pool.append((score_s, cleaned_s))
                elif _filter_hist_noise and (
                    _BROAD_CULT_HIST_NOISE_RE.search(cleaned_s)
                    or re.match(r"^\s*đóng\s+vai\s+trò\b", cleaned_s, re.IGNORECASE)
                    or (_single_is_broad_cult and lead_sentences and not any(cw in sn for cw in _BROAD_CULT_ACTION_CUES))
                ):
                    continue
                else:
                    if _single_is_broad_cult and any(cw in sn for cw in _BROAD_CULT_ACTION_CUES):
                        score_s += 3.0
                    extra_pool.append((score_s, cleaned_s))
        if not extra_pool and extra_fallback_pool:
            extra_pool = extra_fallback_pool
        extra_pool.sort(key=lambda item: (-item[0], len(item[1])))
        if _missing_named_mats:
            _mm_hits: list[str] = []
            for _sc, cand in extra_pool:
                cn_mm = norm_vi_key(cand)
                if any(re.search(rf"(?<!\w){re.escape(m)}(?!\w)", cn_mm) for m in _missing_named_mats) and not any(
                    _token_overlap_ratio(cand, prev) >= 0.65 for prev in [*lead_sentences, *_mm_hits]
                ):
                    _mm_hits.append(cand)
                if len(_mm_hits) >= 2:
                    break
            if _mm_hits:
                prose_candidates = [*_mm_hits, *prose_candidates]
        for _sc, cand in extra_pool:
            if not any(_token_overlap_ratio(cand, prev) >= 0.65 for prev in [*lead_sentences, *prose_candidates]):
                prose_candidates.append(cand)
            if len(prose_candidates) >= max_extra:
                break

    # Cổng Trung thực Khía cạnh (Aspect-Level Epistemic Honesty):
    # Với thực thể có trong kho nhưng thiếu hoàn toàn dữ kiện cho khía cạnh hẹp được hỏi
    # (xen canh / luân canh / gốc ghép / chắn gió / thời gian cách ly / mật độ & khoảng cách trồng),
    # không đổ văn bản giới thiệu/thu hoạch lạc đề (giữ refused=False ở tầng app để FRR=0.00%).
    _honest_aspect_msg = ""
    if (
        len(target_subjects) == 1
        and not is_multi_subject
        and not intent_flags["taxonomy_only"]
        and not intent_flags["variety_recommendation_only"]
        and not intent_flags["has_material_focus"]
    ):
        _qn_ah = norm_vi_key(query or "")
        _subj_ah = str(target_subjects[0].get("ten") or "đối tượng này").strip()
        _all_cand_blob = norm_vi_key(" ".join([*lead_sentences, *prose_candidates]))
        if re.search(r"\b(?:thời\s+gian\s+cách\s+ly|cách\s+ly\s+(?:bao\s+lâu|mấy\s+ngày|là\s+bao))\b", _qn_ah):
            _has_iso_hit = ("cách ly" in _all_cand_blob) or any(
                "cách ly" in norm_vi_key(f"{f.get('timing_text', '')} {f.get('dosage_text', '')} {f.get('summary', '')}")
                for f in f_list
                if not f.get("source_quarantined")
            )
            if not _has_iso_hit:
                _honest_aspect_msg = (
                    f"Trong WikiCrop hiện chưa ghi nhận thông tin cụ thể về thời gian cách ly khi phun thuốc đối với {_subj_ah}."
                )
        elif intent_flags["cross_rel_only"] and not lead_sentences:
            if "gốc ghép" in _qn_ah:
                _cr_lbl, _cr_kws = "gốc ghép", ("gốc ghép", "mắt ghép", "cây ghép")
            elif "luân canh" in _qn_ah:
                _cr_lbl, _cr_kws = "luân canh", ("luân canh",)
            elif any(k in _qn_ah for k in ("xen canh", "trồng xen", "xen với")):
                _cr_lbl, _cr_kws = "trồng xen / xen canh", ("xen canh", "trồng xen", "xen với")
            elif "chắn gió" in _qn_ah:
                _cr_lbl, _cr_kws = "cây chắn gió", ("chắn gió", "che bóng")
            else:
                _cr_lbl, _cr_kws = "quan hệ canh tác liên cây", ("xen canh", "trồng xen", "luân canh", "gốc ghép", "chắn gió")
            if not any(kw in _all_cand_blob for kw in _cr_kws):
                _honest_aspect_msg = (
                    f"Trong WikiCrop hiện chưa ghi nhận thông tin cụ thể về {_cr_lbl} đối với {_subj_ah}."
                )
        elif (
            intent_flags.get("wanted_cult_phases") == {"mat_do"}
            and not lead_sentences
            and not any(k in _qn_ah for k in ("kỹ thuật trồng", "cách trồng", "quy trình", "chăm sóc", "bón phân", "tưới", "sâu", "bệnh"))
            and not any(
                (
                    any(kw in (pn := norm_vi_key(pc)) for kw in ("mật độ", "khoảng cách", "cây/ha", "cây/m2", "hàng cách hàng", "cây cách cây"))
                    and (
                        norm_vi_key(_subj_ah) in pn
                        or any(cs in pn for cs in scope["crop_surfaces"])
                    )
                )
                for pc in prose_candidates
            )
        ):
            _honest_aspect_msg = (
                f"Trong WikiCrop hiện chưa ghi nhận thông tin cụ thể về mật độ / khoảng cách trồng đối với {_subj_ah}."
            )
    if _honest_aspect_msg:
        return {
            "summary_paragraphs": [_honest_aspect_msg],
            "key_specs": [],
            "answer_points": [_honest_aspect_msg],
            "aspect_not_recorded": True,
        }

    if (
        intent_flags["taxonomy_only"]
        or intent_flags["cross_rel_only"]
        or intent_flags["variety_recommendation_only"]
        or intent_flags.get("pest_profile_only")
        or intent_flags.get("cult_phase_only")
    ) and lead_sentences:
        prose_candidates = []
    if not lead_sentences and not prose_candidates and anaphora_prose:
        prose_candidates = list(anaphora_prose)

    selected_prose: list[str] = []
    _qn_quality_filter = fold_text(query or "")
    _asks_grain_quality = any(k in _qn_quality_filter for k in ("chat luong gao", "dac tinh gao", "com mem", "khang dao on", "dao on cap"))
    _exclude_grain_quality = "pesticide_treatment" in _sem_intents_fmt and not _asks_grain_quality
    _grain_quality_terms = ("đặc tính gạo", "cơm mềm", "chất lượng gạo", "kháng đạo ôn", "đạo ôn cấp")
    lead_set = {_clean_display_text(ls) for ls in lead_sentences if ls and ls.strip()}
    for cand in [*lead_sentences, *prose_candidates]:
        c_clean = _clean_display_text(cand)
        if not c_clean:
            continue
        if _exclude_grain_quality and any(norm_vi_key(term) in norm_vi_key(c_clean) for term in _grain_quality_terms):
            continue
        is_direct_lead = c_clean in lead_set
        if not is_direct_lead and any(_token_overlap_ratio(c_clean, prev) >= 0.65 for prev in selected_prose):
            continue
        if is_direct_lead and c_clean in selected_prose:
            continue
        selected_prose.append(c_clean)
        if len(selected_prose) >= max_prose:
            break

    # Honest pest scope note when user asks symptoms/treatment for a focused pest
    # but KG has no symptom or HuongDanDacTri guidance for that specific pest.
    _unrecorded_focused_pest = False
    if pest_focus and not intent_flags["wants_resistant_varieties"]:
        _qn_pn = norm_vi_key(query or "")
        _asks_sym_or_ctrl = any(
            k in _qn_pn
            for k in (
                "triệu chứng", "dấu hiệu", "biểu hiện",
                "phòng trừ", "phòng trị", "đặc trị", "thuốc", "cách trị",
            )
        )
        _has_pf_guidance = any(
            str(f.get("fact_type") or "") == "HuongDanDacTri"
            and not f.get("source_quarantined")
            and _matches_pest_focus(
                " ".join(str(x) for x in (f.get("target_pests") or ())) + " " + str(f.get("summary") or ""),
                pest_focus,
            )
            for f in f_list
        )
        _asks_sym_only_pn = any(
            k in _qn_pn for k in ("triệu chứng", "dấu hiệu", "biểu hiện")
        ) and not any(
            k in _qn_pn for k in ("phòng trừ", "phòng trị", "đặc trị", "thuốc", "cách trị")
        )
        _pf_disp = next(
            (
                str(e.get("ten") or "").strip()
                for e in ents
                if str(e.get("label") or "") == "SauBenh"
                and _matches_pest_focus(str(e.get("ten") or ""), pest_focus)
            ),
            next((pf for pf in sorted(pest_focus, key=len, reverse=True) if pf), "đối tượng sâu bệnh này"),
        )
        _full_pf, _extra_pf_mods = _extract_asked_pest_phrase(
            _qn_pn,
            _pf_disp,
            crop_subjects | variety_surfaces,
        )
        if _full_pf:
            _pf_disp = _full_pf
        _has_pf_symptom_lead = any(
            _matches_pest_focus(ls, pest_focus)
            and any(k in norm_vi_key(ls) for k in ("triệu chứng", "dấu hiệu", "biểu hiện", "phòng trừ", "đặc trị", "phun"))
            for ls in lead_sentences
        ) or any(
            _matches_pest_focus(p, pest_focus)
            and (
                (
                    _asks_sym_only_pn
                    and not re.match(r"^\s*(?:phun|xịt|sử\s+dụng)\s+thuốc\b", p, re.IGNORECASE)
                )
                or (
                    not _asks_sym_only_pn
                    and any(k in norm_vi_key(p) for k in ("phun thuốc", "phòng trừ", "đặc trị", "hoạt chất"))
                )
            )
            and (
                not _extra_pf_mods
                or all(re.search(rf"(?<!\w){re.escape(m)}(?!\w)", norm_vi_key(p)) for m in _extra_pf_mods)
            )
            for p in selected_prose
        )
        if _asks_sym_or_ctrl and not _has_pf_guidance and not _has_pf_symptom_lead:
            _unrecorded_focused_pest = True
            _pf_note = (
                f"Trong WikiCrop hiện chưa ghi nhận chi tiết triệu chứng hoặc hướng dẫn phòng trừ chuyên biệt cho {_pf_disp}."
            )
            _other_disease_re = re.compile(
                r"\b(?:đạo\s+ôn|vàng\s+lùn|lùn\s+xoắn\s+lá|khô\s+vằn|lùn\s+sọc\s+đen|rầy\s+nâu|sâu\s+cuốn\s+lá|sâu\s+đục\s+thân)\b",
                re.IGNORECASE,
            )
            _kept_prose = []
            for p in selected_prose:
                if norm_vi_key(p) == norm_vi_key(_pf_note):
                    continue
                if _other_disease_re.search(p) and not _matches_pest_focus(p, pest_focus):
                    continue
                if _extra_pf_mods:
                    _p_norm = norm_vi_key(p)
                    if not all(re.search(rf"(?<!\w){re.escape(m)}(?!\w)", _p_norm) for m in _extra_pf_mods):
                        continue
                _kept_prose.append(p)
            selected_prose = [_pf_note, *_kept_prose]

    if (
        intent_flags["has_material_focus"]
        or intent_flags["taxonomy_only"]
        or intent_flags["cross_rel_only"]
        or intent_flags["variety_recommendation_only"]
        or intent_flags.get("pest_profile_only")
        or intent_flags.get("cult_phase_only")
    ) and lead_specs:
        key_specs = list(lead_specs)
    else:
        excl_pest = intent_flags["wants_resistant_varieties"] or (
            not intent_flags["wants_any_pest"] and not intent_flags["has_material_focus"]
        )
        prio_soil_cult = (
            (intent_flags["wants_soil_env"] or intent_flags["wants_cultivation_steps"])
            and not intent_flags["wants_any_pest"]
        )
        collected_specs = _collect_key_specs(
            f_list,
            table_points,
            variety_surfaces=variety_surfaces,
            parent_crop_noise=parent_crop_noise,
            pest_focus=None if intent_flags["wants_resistant_varieties"] else pest_focus,
            crop_subjects=crop_subjects,
            wanted_phases=_detect_phase_intents(query),
            scope=scope,
            relationships=rels,
            exclude_pesticide_specs=excl_pest,
            prioritize_soil_cultivation=prio_soil_cult,
            pest_profile_only=bool(intent_flags.get("pest_profile_only")),
            target_subjects=target_subjects or None,
            query=query,
            max_specs=None,
        )
        merged_specs: list[dict[str, str]] = []
        seen_spec_keys: set[tuple[str, str]] = set()
        for sp in [*lead_specs, *collected_specs]:
            sk = (norm_vi_key(sp["subject"]), norm_vi_key(sp["label"]))
            if sk not in seen_spec_keys:
                seen_spec_keys.add(sk)
                merged_specs.append(sp)
        if is_multi_subject and len(merged_specs) > 1:
            regrouped: list[dict[str, str]] = []
            assigned: set[int] = set()
            for ts_g in target_subjects:
                for idx_sp, sp in enumerate(merged_specs):
                    if idx_sp not in assigned and _subject_matches_target(sp.get("subject", ""), "", ts_g):
                        regrouped.append(sp)
                        assigned.add(idx_sp)
            for idx_sp, sp in enumerate(merged_specs):
                if idx_sp not in assigned:
                    regrouped.append(sp)
            merged_specs = regrouped
        if _unrecorded_focused_pest and pest_focus:
            merged_specs = [
                sp for sp in merged_specs
                if _matches_pest_focus(f"{sp.get('label', '')} {sp.get('value', '')}", pest_focus)
            ]
        if is_focused_trait_query and merged_specs:
            focused_specs = [
                sp for sp in merged_specs
                if _query_trait_priority(query, sp.get("label", ""), "", target_subjects, entities=ents) == 0
            ]
            if focused_specs:
                merged_specs = focused_specs
        key_specs = merged_specs

    if _exclude_grain_quality:
        key_specs = [
            sp for sp in key_specs
            if not any(norm_vi_key(term) in norm_vi_key(f"{sp.get('label', '')} {sp.get('value', '')}") for term in _grain_quality_terms)
        ]

    _qn_sym_fmt = norm_vi_key(query or "")
    _ask_sym_only_fmt = (
        any(k in _qn_sym_fmt for k in ("triệu chứng", "trieu chung", "dấu hiệu", "dau hieu", "biểu hiện", "bieu hien"))
        and not any(k in _qn_sym_fmt for k in ("thuốc", "phun", "xịt", "phòng trừ", "trị ", "xử lý", "biện pháp", "đặc trị"))
    )
    if _ask_sym_only_fmt and pest_focus and selected_prose:
        _non_spray_prose = [
            sp_s for sp_s in selected_prose
            if not re.match(r"^\s*(?:phun|xịt|sử\s+dụng)\s+thuốc\b", sp_s, re.IGNORECASE)
        ]
        if _non_spray_prose:
            selected_prose = _non_spray_prose
        else:
            selected_prose = [
                f"Trong WikiCrop hiện chưa ghi nhận mô tả triệu chứng cụ thể cho {', '.join(sorted(pest_focus))}."
            ]
    if (
        pest_focus
        and not _ask_sym_only_fmt
        and not intent_flags["wants_resistant_varieties"]
        and not intent_flags["has_material_focus"]
        and any("Phòng trừ" in sp["label"] or "Hướng dẫn đặc trị" in sp["label"] for sp in key_specs)
    ):
        pest_sentences: list[str] = []
        general_rows = [
            sp for sp in key_specs
            if ("Phòng trừ" in sp["label"] or "Hướng dẫn đặc trị" in sp["label"])
            and _matches_pest_focus(f"{sp['label']} {sp['value']}", pest_focus)
            and ("(hướng dẫn chung)" in sp["subject"] or norm_vi_key(sp["subject"]) in crop_subjects)
        ]
        variety_rows = [
            sp for sp in key_specs
            if ("Phòng trừ" in sp["label"] or "Hướng dẫn đặc trị" in sp["label"])
            and _matches_pest_focus(f"{sp['label']} {sp['value']}", pest_focus)
            and sp not in general_rows
        ]
        for g_row in general_rows:
            base_crop = g_row["subject"].replace(" (hướng dẫn chung)", "").strip()
            pest_sentences.append(
                f"Theo hướng dẫn chung trên cây {base_crop}, {g_row['label'].lower()} sử dụng {g_row['value']}."
            )
        if variety_rows:
            v_parts = [f"{vr['subject']} — {vr['label']}: {vr['value']}" for vr in variety_rows[:5]]
            pest_sentences.append(
                f"Ở mức giống cụ thể có ghi nhận hướng dẫn riêng cho: {'; '.join(v_parts)}."
            )
        _asks_sym_too = any(k in _qn_sym_fmt for k in ("triệu chứng", "trieu chung", "dấu hiệu", "dau hieu", "biểu hiện", "bieu hien"))
        _sym_prefix_sents: list[str] = []
        if _asks_sym_too:
            for sp_sent in selected_prose:
                if (
                    not re.match(r"^\s*(?:phun|xịt|sử\s+dụng)\s+thuốc\b", sp_sent, re.IGNORECASE)
                    and any(kw in norm_vi_key(sp_sent) for kw in ("triệu chứng", "bệnh hại trên", "vết bệnh", "hình thoi", "dấu hiệu", "biểu hiện", "thời tiết"))
                ):
                    _sym_prefix_sents.append(sp_sent)
                    if len(_sym_prefix_sents) >= 2:
                        break
        pest_sentences = [*_sym_prefix_sents, *pest_sentences]
        union_ps_toks = set(
            re.findall(r"[a-z0-9à-ỹđ]+(?:[.,]\d+)?", norm_vi_key(" ".join(pest_sentences)))
        ) - {"theo", "hướng", "dẫn", "chung", "trên", "cây", "sử", "dụng", "thuốc", "hoạt", "chất", "và", "của", "cho", "bằng"}
        for sp_sent in selected_prose[:4]:
            if any(_token_overlap_ratio(sp_sent, ps) >= 0.65 for ps in pest_sentences):
                continue
            sp_toks = set(
                re.findall(r"[a-z0-9à-ỹđ]+(?:[.,]\d+)?", norm_vi_key(sp_sent))
            ) - {"phun", "xịt", "sử", "dụng", "thuốc", "hoạt", "chất", "trừ", "và", "của", "cho", "bằng", "trên", "cây"}
            if sp_toks and union_ps_toks and (len(sp_toks & union_ps_toks) / len(sp_toks)) >= 0.75:
                continue
            pest_sentences.append(sp_sent)
        selected_prose = pest_sentences[:8]
    if not selected_prose:
        for sf in structured_fallbacks:
            if _is_parent_noise_line(sf, variety_surfaces, parent_crop_noise):
                continue
            if _sentence_has_foreign_plant(sf, scope, foreign_surfaces):
                continue
            if _is_from_foreign_provenance(sf, foreign_blobs, in_scope_blobs):
                continue
            if not any(_token_overlap_ratio(sf, prev) >= 0.7 for prev in selected_prose):
                selected_prose.append(sf)
            if len(selected_prose) >= 4:
                break
    if not selected_prose and key_specs:
        for sp in key_specs[:4]:
            selected_prose.append(f"{sp['subject']} có {sp['label'].lower()}: {sp['value']}.")

    if (
        len(target_subjects) == 1
        and not is_multi_subject
        and not intent_flags["taxonomy_only"]
        and not intent_flags["cross_rel_only"]
        and not intent_flags["variety_recommendation_only"]
        and not intent_flags.get("cult_phase_only")
        and not intent_flags["has_material_focus"]
        and not pest_focus
        and key_specs
    ):
        # Khi hỏi 1 giống cụ thể, ưu tiên tổng hợp có chủ ngữ từ chính key_specs/facts của giống đó để tránh dính câu vô chủ lạc cây
        single_name_n = norm_vi_key(str(target_subjects[0].get("ten") or ""))
        prose_joined_n = norm_vi_key(" ".join(selected_prose))
        # Check groundedness against raw/extra prose candidates so a synthesized lead sentence
        # doesn't mask unrelated raw sentences leaking from foreign subjects.
        raw_prose_pool = prose_candidates if prose_candidates else selected_prose
        has_grounded_prose = any(
            single_name_n and single_name_n in norm_vi_key(p)
            for p in raw_prose_pool
        )
        qn_low = norm_vi_key(query or "")
        missing_requested_spec = False
        absent_metric_notes: list[str] = []
        _metric_cue_map = (
            ("năng suất", ("năng suất", "sản lượng"), ("năng suất", "sản lượng"), r"(?:tấn/ha|tạ/ha|kg/ha|kg/sào)"),
            (
                "thời gian sinh trưởng",
                ("thời gian sinh trưởng", "từ trồng đến ra trái", "bắt đầu cho trái", "ra trái", "từ đậu trái đến chín", "từ xổ nhụy đến thu hoạch"),
                (
                    "thời gian sinh trưởng", "tgst", "bao nhiêu ngày", "mấy ngày",
                    "mấy tháng", "mấy năm", "năm mới thu hoạch", "ngày thu hoạch",
                    "bao lâu thu hoạch", "bao lâu có trái", "mấy năm có trái",
                    "có trái", "ra trái", "mới thu hoạch",
                ),
                r"\b\d+\s*(?:[-–]|đến)\s*\d+\s*(?:ngày|tháng)|\b\d+\s*(?:ngày|tháng)\b",
            ),
            ("chiều cao", ("chiều cao",), ("chiều cao",), r"\b\d+\s*(?:cm|m)\b"),
            (
                "kỹ thuật canh tác",
                (
                    "kỹ thuật canh tác", "bón phân", "mật độ", "khoảng cách",
                    "làm đất", "thời vụ", "gieo trồng", "chăm sóc", "tưới",
                    "thu hoạch", "cắt tỉa", "tạo tán", "nhân giống",
                    "xử lý giống", "lên líp", "đào hố", "bảo quản",
                ),
                ("kỹ thuật canh tác", "canh tác", "cách trồng", "kỹ thuật trồng"),
                r"(?:bón phân|mật độ|đào hố|lên líp|đắp mô|tưới|làm đất)",
            ),
            ("khối lượng quả", ("khối lượng quả",), ("khối lượng quả",), ""),
            ("trọng lượng quả", ("trọng lượng quả",), ("trọng lượng quả",), ""),
            ("khối lượng hạt", ("khối lượng hạt",), ("khối lượng hạt",), ""),
            ("khoảng cách trồng", ("khoảng cách trồng",), ("khoảng cách trồng",), ""),
            ("mật độ trồng", ("mật độ trồng",), ("mật độ trồng",), ""),
            ("độ ph", ("độ ph",), ("độ ph",), ""),
            ("lượng giống", ("lượng giống",), ("lượng giống",), ""),
            ("brix", ("brix",), ("brix",), ""),
            ("tỷ lệ gạo nguyên", ("tỷ lệ gạo nguyên",), ("tỷ lệ gạo nguyên",), ""),
            ("chống đổ", ("chống đổ", "đổ ngã", "cứng cây"), ("chống đổ", "đổ ngã", "cứng cây"), ""),
            ("xay xát", ("xay xát", "tỷ lệ gạo", "tỷ lệ tấm"), ("xay xát", "tỷ lệ gạo"), ""),
        )
        for metric_kw, spec_label_kws, query_cues, prose_num_pat in _metric_cue_map:
            if any(cue in qn_low for cue in query_cues):
                has_metric_spec = any(
                    any(lk in norm_vi_key(str(sp.get("label") or "")) for lk in spec_label_kws)
                    and _subject_matches_target(sp.get("subject", ""), "", target_subjects[0])
                    for sp in key_specs
                )
                has_in_prose = (
                    bool(re.search(prose_num_pat, prose_joined_n))
                    if prose_num_pat
                    else any(lk in prose_joined_n for lk in spec_label_kws)
                )
                if has_metric_spec and not has_in_prose:
                    missing_requested_spec = True
                    break
                if not has_metric_spec and not any(lk in prose_joined_n for lk in spec_label_kws) and metric_kw not in ("độ ph",):
                    subj_lbl_m = str(target_subjects[0].get("ten") or "đối tượng này").strip()
                    absent_metric_notes.append(f"Trong WikiCrop hiện chưa ghi nhận số liệu về {metric_kw} cho {subj_lbl_m}.")
        if absent_metric_notes and len(selected_prose) <= 2 and not lead_sentences:
            selected_prose = [*absent_metric_notes[:1], *selected_prose]
        if is_focused_single_trait or not has_grounded_prose or missing_requested_spec:
            single_paras = _build_multi_subject_summary_paragraphs(
                query,
                [target_subjects[0]],
                key_specs=key_specs,
                facts=f_list,
                relationships=rels,
                text_units=units,
                prose_candidates=prose_candidates,
                scope=scope,
                foreign_surfaces=foreign_surfaces,
                entities=ents,
            )
            if single_paras:
                if is_focused_single_trait:
                    merged_single = list(single_paras)
                    for sp in selected_prose:
                        is_anc_lead = sp in lead_set and sp.startswith("Ở thế hệ tổ tiên,")
                        if (
                            (
                                is_anc_lead
                                or (
                                    focused_l_hints
                                    and _has_word_cue(norm_vi_key(sp), focused_l_hints)
                                    and (not single_name_n or single_name_n in norm_vi_key(sp))
                                )
                            )
                            and not any(_token_overlap_ratio(sp, m) >= 0.65 for m in merged_single)
                        ):
                            merged_single.append(sp)
                    selected_prose = merged_single[:max_prose]
                elif missing_requested_spec:
                    merged_single = list(single_paras)
                    for sp in selected_prose:
                        if not any(_token_overlap_ratio(sp, m) >= 0.65 for m in merged_single):
                            merged_single.append(sp)
                    selected_prose = merged_single[:max_prose]
                elif lead_sentences:
                    merged_single = list(lead_sentences if not has_grounded_prose else selected_prose)
                    for sp_gen in single_paras:
                        if not any(_token_overlap_ratio(sp_gen, m) >= 0.65 for m in merged_single):
                            merged_single.append(sp_gen)
                    selected_prose = merged_single[:max_prose]
                elif has_grounded_prose:
                    merged_single = list(single_paras)
                    for sp in selected_prose:
                        if single_name_n in norm_vi_key(sp) and not any(_token_overlap_ratio(sp, m) >= 0.65 for m in merged_single):
                            merged_single.append(sp)
                    selected_prose = merged_single[:max_prose]
                else:
                    selected_prose = single_paras

    if (
        is_multi_subject
        and not intent_flags["taxonomy_only"]
        and not intent_flags["cross_rel_only"]
        and not intent_flags["variety_recommendation_only"]
        and not intent_flags["has_material_focus"]
    ):
        multi_paras = _build_multi_subject_summary_paragraphs(
            query,
            target_subjects,
            key_specs=key_specs,
            facts=f_list,
            relationships=rels,
            text_units=units,
            prose_candidates=prose_candidates,
            scope=scope,
            foreign_surfaces=foreign_surfaces,
            entities=ents,
        )
        if multi_paras:
            anc_leads = [
                ls for ls in lead_sentences
                if ls.startswith("Ở thế hệ tổ tiên,")
                and not any(_token_overlap_ratio(ls, mp) >= 0.65 for mp in multi_paras)
            ]
            selected_prose = [*multi_paras, *anc_leads]

    if (
        len(target_subjects) == 1
        and not is_multi_subject
        and (intent_flags["wants_cultivation_steps"] or intent_flags["wants_any_pest"])
        and not intent_flags["taxonomy_only"]
    ):
        fb_specs = [
            sp for sp in key_specs
            if str(sp.get("subject") or "").endswith("(hướng dẫn chung loài gốc)")
        ]
        if fb_specs:
            base_crop_lbl = str(fb_specs[0]["subject"]).replace(" (hướng dẫn chung loài gốc)", "").strip()
            var_lbl = str(target_subjects[0].get("ten") or "giống này")
            snippets_fb: list[str] = []
            for sp_fb in fb_specs[:4]:
                lbl_fb = str(sp_fb.get("label") or "").strip()
                val_fb = _trim_at_word_boundary(str(sp_fb.get("value") or ""), 140).rstrip(".")
                if lbl_fb and val_fb:
                    snippets_fb.append(f"{lbl_fb.lower()} {val_fb}")
            if snippets_fb:
                has_own_var_bct = any(
                    str(f.get("fact_type") or "") == "BuocCanhTac"
                    and not f.get("source_quarantined")
                    and _subject_matches_target(str(f.get("subject_name") or ""), "", target_subjects[0])
                    for f in f_list
                )
                if has_own_var_bct:
                    selected_prose.append(
                        f"Đối với các khâu khác chưa có ghi nhận riêng cho {var_lbl}, tham khảo hướng dẫn chung trên loài gốc {base_crop_lbl}: {'; '.join(snippets_fb)}."
                    )
                else:
                    selected_prose.append(
                        f"Về kỹ thuật canh tác và sâu bệnh, WikiCrop chưa ghi nhận quy trình riêng cho {var_lbl}; theo hướng dẫn chung trên loài gốc {base_crop_lbl}: {'; '.join(snippets_fb)}."
                    )

    _fmt_compliance = apply_bvtv_output_compliance(
        query or "",
        selected_prose,
        points,
        key_specs,
        facts=f_list,
        query_banned=detect_banned_bvtv_materials(summary=query or ""),
    )
    selected_prose = _fmt_compliance["summary_paragraphs"]
    points = _fmt_compliance["answer_points"]
    key_specs = _fmt_compliance["key_specs"]

    # Giữ answer_points sạch sẽ cho client/test (fail-closed: tuyệt đối không hồi sinh raw_clean chưa lọc)
    filtered_points = [
        pt for pt in points
        if not _is_parent_noise_line(pt, variety_surfaces, parent_crop_noise)
        and not _sentence_has_foreign_plant(pt, scope, foreign_surfaces)
        and not _is_from_foreign_provenance(pt, foreign_blobs, in_scope_blobs)
    ]
    if not filtered_points:
        filtered_points = list(selected_prose)

    care_query = (
        intent_flags["wants_cultivation_steps"]
        or any(cue in _qn_sym_fmt for cue in ("chăm sóc", "kỹ thuật", "canh tác", "cắt tỉa"))
    ) and not intent_flags["cross_rel_only"] and not intent_flags["taxonomy_only"]
    if care_query:
        care_steps = []
        for care_fact in f_list:
            if (
                str(care_fact.get("fact_type") or "") != "BuocCanhTac"
                or care_fact.get("source_quarantined")
                or _canon_cult_phase(str(care_fact.get("phase") or "")) != "cham_soc"
                or (
                    target_subjects
                    and not _subject_matches_target(
                        str(care_fact.get("subject_name") or ""),
                        str(care_fact.get("subject_key") or ""),
                        target_subjects[0],
                    )
                    and norm_vi_key(str(care_fact.get("subject_name") or "")) not in _qn_sym_fmt
                )
            ):
                continue
            care_summary = str(care_fact.get("summary") or "").strip()
            if care_summary and not any(_token_overlap_ratio(care_summary, prev) >= 0.65 for prev in selected_prose):
                care_steps.append(care_summary)
        selected_prose.extend(care_steps[:2])

    summary_paragraphs = (
        selected_prose
        if (is_multi_subject and selected_prose)
        else _group_paragraphs(selected_prose, max_per_para=3)
    )
    summary_paragraphs = [
        (annotate_agronomic_scale(cs, cs) if re.search(r"\b(?:cấp|điểm|mức\s+độ)\b", cs, re.IGNORECASE) else cs)
        for p in summary_paragraphs
        if (cs := _clean_display_text(p)) and re.search(r"[A-Za-zÀ-ỹĐđ0-9]", cs)
    ]
    # Epistemic contradiction guard: drop a "chưa ghi nhận..." paragraph when other paragraphs
    # in the same single-subject response already present concrete verified data.
    if not is_multi_subject and len(summary_paragraphs) >= 2:
        _neg_ep_re = re.compile(r"\b(?:chưa\s+ghi\s+nhận|không\s+ghi\s+nhận|chưa\s+có\s+thông\s+tin)\b", re.IGNORECASE)
        _has_pos_para = any(
            not _neg_ep_re.search(p) and not p.lstrip().startswith(("Lưu ý", "[Cảnh báo"))
            for p in summary_paragraphs
        )
        if _has_pos_para:
            summary_paragraphs = [
                p for p in summary_paragraphs
                if not (
                    _neg_ep_re.search(p)
                    and not p.lstrip().startswith(("Lưu ý", "[Cảnh báo"))
                )
            ]

    return {
        "summary_paragraphs": summary_paragraphs,
        "key_specs": key_specs,
        "answer_points": filtered_points,
        "taxonomy_only": bool(intent_flags.get("taxonomy_only")),
        "cross_rel_only": bool(intent_flags.get("cross_rel_only")),
    }

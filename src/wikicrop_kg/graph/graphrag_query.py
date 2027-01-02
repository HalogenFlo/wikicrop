"""GraphRAG Query Engine cho WikiCrop: Local Search, Global Map-Reduce Search, Hybrid & Safe Refusal."""

from __future__ import annotations

import inspect
import json
import logging
import re
import sys
from collections.abc import Callable
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from wikicrop_kg.config import settings
from wikicrop_kg.core.contracts_v7 import (
    ResponseStatus,
    is_complementary_intent_pair,
)
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.extract.agy_transport import AgyTransport, ExtractorPort
from wikicrop_kg.graph.embeddings import build_query_embedder
from wikicrop_kg.graph.entity_linker_v712 import fold_text, post_filter_linked_entities
from wikicrop_kg.graph.global_analytics import (
    classify_global_analytical_intent,
    execute_global_analytics_local,
    execute_global_analytics_neo4j,
)
from wikicrop_kg.graph.graphrag_index import (
    _AUTHOR_KEY_PREFIXES,
    _CASE_SENSITIVE_ABBREV_RE,
    _GROUP_KEY_PREFIXES,
    _MEGA_PLANTAE_KEYS,
    _PHASE_KEYWORDS,
    _SUBGROUP_KEY_PREFIXES,
    _TAXON_KEY_PREFIXES,
    GENERIC_SINGLE_WORD_ALIAS_NOISE,
    LocalGraphRAGIndex,
    _content_tokens,
    _detect_phase_intents,
    _distinct_matched_crop_subjects,
    _norm_surface_compact,
    _plain_vi_tokens,
    fold_code_tokens_d_stroke,
    has_taxonomy_query_intent,
    is_span_inside_pest_phrase,
    mask_vi_compound_homonyms,
    parse_numeric_constraints,
    resolve_manifest_embedding_config,
    score_and_filter_facts,
    score_and_sort_relationships,
)
from wikicrop_kg.graph.neo4j_loader_v60 import infer_taxon_rank
from wikicrop_kg.graph.safety_filters import (
    doc_safe_cypher,
    fact_safe_cypher,
    is_safe_fact,
    is_safe_rel,
    is_safe_text_unit,
    rel_safe_cypher,
    unit_safe_cypher,
)
from wikicrop_kg.graph.soil_amendment import (
    SOIL_CONDITION_CUES,
    is_soil_amendment_query,
    matches_strict_chemical_entity,
)

_LUCENE_ESC_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_VI_DIACRITIC_RE_Q = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
_CODE_SEP_COLLAPSE_RE = re.compile(
    r"(?<=[A-Za-zÀ-ỹĐđ])[\s\-]+(?=\d)|(?<=\d)-(?=[A-Za-zÀ-ỹĐđ])"
)


def _collapse_code_sep(text: str) -> str:
    """Collapse spaces/hyphens only at letter-digit cultivar code boundaries ('om 18' -> 'om18', 'st-25' -> 'st25')."""
    return _CODE_SEP_COLLAPSE_RE.sub("", text or "")


_VARIETY_CODE_RE = re.compile(
    r"\b(?:[A-Za-zĐđ]{1,6}[-.]?\d{1,5}[A-Za-z0-9-]*|\d{2,4}[A-Za-z]{1,4})\b"
)
_CULTIVAR_CODE_CAND_RE = re.compile(
    r"(?<![\w.])([A-Za-z\u0110\u0111]{1,6})(?:-\s*|\s+-\s*|\s+)?(\d{1,5}[A-Za-z0-9]*)(?![\w.])"
)
_NON_CULTIVAR_CODE_PREFIXES = frozenset({
    "npk", "ph", "ec", "no", "co", "so", "po", "ho", "fe", "ca", "mg", "mn", "zn", "cu", "al", "si", "cl", "na", "nh",
    "p", "k", "n", "h", "o", "c", "s", "b", "f", "v", "r", "q",
})
_NON_CULTIVAR_CODE_SUFFIXES = (
    "ec", "wp", "wg", "sc", "sl", "wdg", "ew", "me", "od", "fs", "ds", "sp", "sg", "gr", "br",
    "kg", "mg", "ml", "cm", "mm", "dm", "km", "m2", "ha", "ppm", "oc", "kcal", "px", "hz", "kb", "mb", "gb",
)
_COMMON_VI_SPACE_CODE_WORDS = frozenset({
    "cho", "hon", "tren", "duoi", "tu", "den", "toi", "sau", "khi", "nam",
    "ngay", "tuan", "thang", "phun", "bon", "tuoi", "gieo", "cay", "trong",
    "dat", "cao", "dai", "gom", "chia", "lam", "cap", "dot", "lan", "vu",
    "khoang", "gan",
})


_CHEMICAL_ELEMENT_SYMBOLS = frozenset({
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Mo", "Ag", "Cd", "Sn", "I", "Ba", "Hg", "Pb",
})
_IUPAC_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_STAGE_OR_VIT_RE = re.compile(r"^(?:[vVrR]\d{1,2}|[bB](?:1|2|3|5|6|7|9|12)|[kK][12]|[dD][23]|[qQ]cvn\d*|[tT]cvn\d*|[iI]so\d*)$")


def _is_iupac_chemical_formula(token: str) -> bool:
    """Return True for valid chemical/fertilizer formulas like CuSO4, MgSO4, K2SO4, KH2PO4, CaCl2, H2O2."""
    raw = str(token or "").strip()
    if len(raw) < 2 or not any(ch.isdigit() for ch in raw):
        return False
    pos = 0
    matched_elems = 0
    while pos < len(raw):
        m = _IUPAC_TOKEN_RE.match(raw, pos)
        if not m or not m.group(1):
            return False
        sym = m.group(1)
        if sym not in _CHEMICAL_ELEMENT_SYMBOLS:
            return False
        matched_elems += 1
        pos = m.end()
    return matched_elems >= 2


def _extract_query_code_variants(query: str) -> list[str]:
    """Extract compact and spaced cultivar code variants (e.g. 'OM 18' -> ['om18', 'om 18'], 'ST-25' -> ['st25', 'st 25'])."""
    from wikicrop_kg.graph.entity_linker_v712 import fold_text

    raw_q = str(query or "")
    if not raw_q or not any(ch.isdigit() for ch in raw_q):
        return []
    raw_q = re.sub(r"\b\d+(?:,\d+)+-[A-Za-z]+\b", " ", raw_q)
    noun_space_prefixes = frozenset({
        "chat", "loai", "giong", "nhom", "muc", "buoc", "lan", "vu", "phan", "so", "cap", "do",
    })
    out: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        v = str(val or "").strip().lower()
        if v and v not in seen:
            seen.add(v)
            out.append(v)

    for m in _CULTIVAR_CODE_CAND_RE.finditer(raw_q):
        raw_full = m.group(0)
        prefix_raw, tail_raw = m.group(1), m.group(2)
        p_fold = fold_text(prefix_raw)
        t_low = tail_raw.lower()
        if not t_low or not any(ch.isdigit() for ch in t_low):
            continue
        if _is_iupac_chemical_formula(raw_full) or _STAGE_OR_VIT_RE.fullmatch(raw_full.replace("-", "")):
            continue
        if p_fold in {"npk", "ph", "qcvn", "tcvn", "iso"}:
            continue
        if p_fold == "ec" and t_low.isdigit():
            continue
        if p_fold == "p" and t_low.isdigit() and len(t_low) >= 4:
            continue
        if len(p_fold) == 1 and len(t_low) <= 1:
            continue
        if p_fold in _NON_CULTIVAR_CODE_PREFIXES and (
            (len(p_fold) == 1 and len(t_low) == 1)
            or (
                re.fullmatch(r"\d+[a-z]+\d*", t_low)
                and p_fold in {"p", "k", "n", "h", "o", "c", "s", "no", "co", "so", "po", "ho", "nh", "fe", "ca", "mg"}
            )
        ):
            continue
        if re.fullmatch(r"[0-9]+(?:" + "|".join(_NON_CULTIVAR_CODE_SUFFIXES) + r")", t_low):
            continue
        if any(ch.isspace() for ch in raw_full) and "-" not in raw_full:
            if re.fullmatch(r"\d+(?:g|l|m|h|s)", t_low):
                continue
            if not prefix_raw.isupper() and (p_fold in _COMMON_VI_SPACE_CODE_WORDS or p_fold in noun_space_prefixes):
                continue
        if not (len(p_fold) >= 2 or len(re.findall(r"\d", t_low)) >= 2):
            continue
        _add(f"{p_fold}{t_low}")
        _add(f"{p_fold} {t_low}")
    return out


def _has_unmatched_cultivar_code(query: str, entities: list[dict[str, Any]]) -> bool:
    """Return True if the query names an alphanumeric cultivar code (e.g. KM94, ST99) not matched by any retrieved entity."""
    from wikicrop_kg.graph.entity_linker_v712 import fold_text

    raw_q = str(query or "")
    if not raw_q or not any(ch.isdigit() for ch in raw_q):
        return False
    # Mask chemical positional-isomer prefixes (e.g. 2,4-D, 2,4,5-T) so "chất 2" in "chất 2,4-D" is never parsed as a cultivar code.
    raw_q = re.sub(r"\b\d+(?:,\d+)+-[A-Za-z]+\b", " ", raw_q)
    _noun_space_prefixes = frozenset({
        "chat", "loai", "giong", "nhom", "muc", "buoc", "lan", "vu", "phan", "so", "cap", "do",
    })
    cands: list[tuple[str, str]] = []
    seen_c: set[str] = set()
    for m in _CULTIVAR_CODE_CAND_RE.finditer(raw_q):
        raw_full = m.group(0)
        prefix_raw, tail_raw = m.group(1), m.group(2)
        p_fold = fold_text(prefix_raw)
        t_low = tail_raw.lower()
        if not t_low or not any(ch.isdigit() for ch in t_low):
            continue
        # Exclude chemical/fertilizer formulas (CuSO4, MgSO4, K2SO4, KH2PO4, CaCl2, H2O2), vitamins (B12), stages (V10, R2), standards
        if _is_iupac_chemical_formula(raw_full) or _STAGE_OR_VIT_RE.fullmatch(raw_full.replace("-", "")):
            continue
        if p_fold in {"npk", "ph", "qcvn", "tcvn", "iso"}:
            continue
        # EC is a measurement abbreviation, and large P-number tokens are commonly grain-weight metrics.
        if p_fold == "ec" and t_low.isdigit():
            continue
        if p_fold == "p" and t_low.isdigit() and len(t_low) >= 4:
            continue
        if len(p_fold) == 1 and len(t_low) <= 1:
            continue
        if p_fold in _NON_CULTIVAR_CODE_PREFIXES and (
            (len(p_fold) == 1 and len(t_low) == 1)
            or re.fullmatch(r"\d+[a-z]+\d*", t_low) and p_fold in {"p", "k", "n", "h", "o", "c", "s", "no", "co", "so", "po", "ho", "nh", "fe", "ca", "mg"}
        ):
            continue
        if re.fullmatch(r"[0-9]+(?:" + "|".join(_NON_CULTIVAR_CODE_SUFFIXES) + r")", t_low):
            continue
        if p_fold in {"n", "p", "k", "h", "o", "c", "s", "ca", "mg", "fe", "mn", "zn", "cu", "na", "cl", "co", "no", "so", "po", "nh"} and t_low.isdigit() and len(t_low) == 1:
            continue
        if any(ch.isspace() for ch in raw_full) and "-" not in raw_full:
            if re.fullmatch(r"\d+(?:g|l|m|h|s)", t_low):
                continue
            if not prefix_raw.isupper() and (p_fold in _COMMON_VI_SPACE_CODE_WORDS or p_fold in _noun_space_prefixes):
                continue
        # Require either >=2 letters + digits (KM94, ST99, ĐT2008, OM5451) or 1 letter + >=2 digits (L14, D10)
        if not (len(p_fold) >= 2 or len(re.findall(r"\d", t_low)) >= 2):
            continue
        code_norm = f"{p_fold}{t_low}"
        if code_norm not in seen_c:
            seen_c.add(code_norm)
            cands.append((code_norm, raw_full))
    if not cands:
        return False

    matched_blobs: list[str] = []
    for e in entities or []:
        # Match against ALL entity labels (so active ingredients, materials, growth stages, gene accessions are never flagged as unknown cultivars)
        for raw_nm in [str(e.get("ten") or e.get("ten_chinh") or ""), *(str(a or "") for a in (e.get("cach_goi") or e.get("aliases") or []))]:
            if not raw_nm:
                continue
            folded = fold_text(raw_nm)
            matched_blobs.append(folded)
            matched_blobs.append(re.sub(r"[\s\-]+", "", folded))

    fz_windows: list[str] | None = None
    for code_norm, raw_full in cands:
        found = any(
            re.search(rf"(?<![a-z0-9]){re.escape(code_norm)}(?![a-z0-9])", blob)
            for blob in matched_blobs
        )
        if not found and any(ch.isalpha() for ch in code_norm) and any(ch.isdigit() for ch in code_norm):
            # Also match space-separated multi-word cultivar names (e.g. "Dai Thom 8" -> "lua dai thom 8")
            m_sp = re.fullmatch(r"([a-z]+)(\d+[a-z0-9.-]*)", code_norm)
            if m_sp:
                sp_pat = rf"(?<![a-z0-9]){re.escape(m_sp.group(1))}\s+{re.escape(m_sp.group(2))}(?![a-z0-9])"
                found = any(re.search(sp_pat, blob) for blob in matched_blobs)
        if not found:
            # Allow a fuzzy-matched retrieved entity window with identical digits (e.g. "lúa đài thm 8" -> "Lúa Đài Thơm 8")
            if fz_windows is None:
                from wikicrop_kg.graph.entity_linker_v712 import digits_match
                from wikicrop_kg.web.answer_formatter import fuzzy_match_entity_in_query

                fz_windows = []
                for e in entities or []:
                    fz = fuzzy_match_entity_in_query(raw_q, e)
                    if fz is not None:
                        fz_windows.append(fz[0])
            raw_fold = fold_text(raw_full)
            found = any(
                raw_fold in fold_text(fw) and digits_match(raw_full, fw)
                for fw in fz_windows
            )
        if not found:
            return True
    return False
from wikicrop_kg.graph.queries import (
    QUERY_FIND_CROP_BY_ANY_NAME,
    QUERY_GLOBAL_GRAPHRAG_COMMUNITIES,
    QUERY_HYBRID_VECTOR_GRAPHRAG,
)
from wikicrop_kg.graph.semantic_router import (
    classify_mode_semantic,
    classify_query_intents_semantic,
)


def _load_query_stopwords() -> dict[str, Any]:
    """Load query stopwords directly from JSON to avoid circular import with `local_ai`."""
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parents[3] / "data" / "ontology" / "vi_normalization_lexicon.json"
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data.get("query_stopwords") or {} if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.getLogger(__name__).warning("Could not load query stopwords from %s: %s", p, exc)
        return {}


_LOGGER = logging.getLogger(__name__)
_UNIT_SAFE_FILTER = "coalesce(q.unit_anomaly, false) = false"

_Q_STOPWORDS = _load_query_stopwords()
_GLOBAL_META_TOKENS = frozenset(str(x) for x in (_Q_STOPWORDS.get("global_meta_tokens") or ()))
_BRIDGE_REL_TYPES = frozenset({
    "BAO_GOM",
    "THUOC_PHAN_LOAI",
    "BI_HAI_BOI",
    "KHANG",
    "NHIEM",
    "CHONG_CHIU",
    "SU_DUNG_VAT_TU",
    "CHUA_HOAT_CHAT",
    "LUAN_CANH_VOI",
    "CO_XUAT_XU_TU",
    "DUOC_CHON_TAO_BOI",
})
_BRIDGE_EXPANDED_REL_TYPES = _BRIDGE_REL_TYPES | frozenset({
    "THICH_NGHI_TAI",
    "PHAT_SINH_TAI",
    "CHIU_DUOC",
    "CO_NGUON_GOC_TU",
    "CUNG_CAP_DUONG_CHAT",
    "CO_GIAI_DOAN",
    "CO_TRIEU_CHUNG",
    "XEN_CANH_VOI",
    "LAM_GOC_GHEP_CHO",
    "HO_TRO_CHAN_GIO",
    "TRUYEN_BOI",
    "DAC_TRI_CHO",
    "LAI_TAO_TU",
})
_GENERIC_ANCHOR_LABELS = frozenset({
    "TinhTrang",
    "CongDungSanPham",
    "BoPhanCay",
    "DieuKienMoiTruong",
    "GiaiDoanSinhTruong",
})
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[,;:]|\s+(?:và|va|với|voi|so\s+với|so\s+voi|cùng\s+với|cung\s+voi|cùng|hay|hoặc|hoac|khác\s+gì|khac\s+gi|đối\s+chiếu|giữa|giua)\s+)",
    re.IGNORECASE | re.UNICODE,
)
_SCAFFOLD_CLAUSE_TOKS = frozenset(str(x) for x in (_Q_STOPWORDS.get("scaffold_clause_toks") or ()))
_EXTRA_COMPOUND_MASK_RE = re.compile(
    r"\b(?:"
    r"danh\s+pháp"
    r"|(?:lưu|chú|như)\s+ý|\bý\s+(?:nghĩa|kiến|tưởng|định)"
    r"|(?:đầy|dư|vừa)\s+đủ"
    r"|hồ\s+sơ|chỉ\s+(?:tiêu|dẫn)"
    r"|địa\s+(?:danh|lý|phương)"
    r"|quốc\s+gia"
    r")\b",
    re.IGNORECASE | re.UNICODE,
)
_NOISY_GENERIC_ENTITY_NAMES = frozenset(str(x) for x in (_Q_STOPWORDS.get("noisy_generic_entity_names") or ()))
_SPECIFIC_PLANT_ANCHOR_LABELS = frozenset({
    "CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc",
})
_GENERIC_DOMAIN_NOISE_NAMES = frozenset(str(x) for x in (_Q_STOPWORDS.get("generic_domain_noise_names") or ()))

_SYSTEM_GLOBAL_MAP = """Bạn là Chuyên gia Tổng hợp Map cho WikiCrop Global GraphRAG.
Từ danh sách các báo cáo cộng đồng (:CongDong) được cung cấp, hãy lọc và rút trích các ý chính liên quan trực tiếp đến câu hỏi của người dùng.
QUY TẮC: Chỉ dùng thông tin có thật trong dữ liệu cộng đồng được cung cấp, nêu rõ `community_keys[]` liên quan. Nếu không có ý liên quan đặt `relevant=false`. Chỉ trả về JSON hợp lệ theo schema."""

_SYSTEM_GRAPHRAG_ANSWER = """Bạn là Trợ lý Nông học WikiCrop GraphRAG (100% tiếng Việt).
Nhiệm vụ: Tổng hợp câu trả lời chính xác, dễ hiểu từ `evidence_context` (dữ kiện đồ thị, trích dẫn :DoanVanBan và báo cáo :CongDong).
QUY TẮC BẮT BUỘC:
1. CHỈ sử dụng thông tin có trong `evidence_context`. Tuyệt đối KHÔNG bịa đặt liều lượng thuốc BVTV, tên hoạt chất hoặc số liệu ngoài ngữ cảnh.
2. Mọi nhận định quan trọng phải gắn trích dẫn trong `citations[]` (`source_id`, `page_title`, `quote`).
3. Giữ nguyên đơn vị vùng miền (sào/công) nếu `unit_conversion_status` là `unconverted`, và cảnh báo rõ nếu có số liệu mâu thuẫn (`conflict_flag=true`).
4. Nếu `evidence_context` không chứa đúng thông tin/chỉ tiêu cụ thể được hỏi (ví dụ: không có số liệu %/giá cả/thuộc tính được hỏi, đoạn văn nguồn bị lệch sang tên giống khác không phải giống được hỏi, hoặc tiền đề loài/khả năng kháng cụ thể của giống trong câu hỏi mâu thuẫn hay không được khẳng định trong ngữ cảnh), BẮT BUỘC đặt `refused=true` và giải thích ngắn gọn lý do thiếu/mâu thuẫn dựa trên ngữ cảnh. Ngược lại, nếu đồ thị hiện tại có đầy đủ thực thể và bằng chứng đáp ứng tiêu chí câu hỏi nhưng quy mô kho tri thức rộng hơn cụm từ giới hạn bối cảnh trong câu hỏi (ví dụ câu hỏi nhắc mốc tập dữ liệu nhỏ hơn trong khi kho hiện có thêm thực thể), vẫn trả lời trung thực (`refused=false`) dựa trên đầy đủ bằng chứng trong ngữ cảnh và ghi chú rõ phạm vi thực tế.
Chỉ trả về JSON hợp lệ theo schema."""


class CitationItem(BaseModel):
    """Dẫn chứng nguồn cho câu trả lời GraphRAG."""

    source_id: str
    page_title: str = ""
    quote: str = ""


class MapCommunityPartial(BaseModel):
    """Kết quả pha Map trên một lô báo cáo cộng đồng."""

    relevant: bool = False
    key_points: list[str] = Field(default_factory=list)
    community_keys: list[str] = Field(default_factory=list)


class GraphRAGAnswer(BaseModel):
    """Câu trả lời GraphRAG có cấu trúc kèm trích dẫn nguồn và cơ chế từ chối an toàn."""

    mode_used: Literal["local", "global", "hybrid"]
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    communities_used: list[str] = Field(default_factory=list)
    entities_used: list[str] = Field(default_factory=list)
    refused: bool = False
    response_status: str = ""


def _has_specific_entity_cue(query: str) -> bool:
    if re.search(r"\b(?!(?:KG|V\d+)\b)(?:[A-Za-z]+\d+|\d+[A-Za-z]+)\b", query):
        return True
    if parse_numeric_constraints(query):
        return True
    words = re.findall(r"[^\s,;?!.()]+", query)
    for i, w in enumerate(words):
        if i == 0:
            continue
        clean_w = w.strip(".,;:?!\"'()-")
        if not clean_w or clean_w in {"WikiCrop", "KG", "GraphRAG", "Neo4j"}:
            continue
        if clean_w[0].isupper() and any(ch.isalpha() for ch in clean_w):
            return True
    return False


def classify_query_mode(
    query: str,
    *,
    embed_fn: Callable[[str], list[float]] | None = None,
) -> Literal["local", "global", "hybrid"]:
    """Phân loại tự động ý định câu hỏi sang Local, Global hay Hybrid GraphRAG bằng Semantic Router + neo thực thể."""
    sem_mode, _sem_scores = classify_mode_semantic(query, embed_fn=embed_fn)
    intents = classify_query_intents_semantic(query, embed_fn=embed_fn)
    qn_mode = norm_vi_key(query or "")
    explicit_global = (
        sem_mode == "global"
        or "broad_overview" in intents
        or qn_mode.startswith(("tổng quan ", "tong quan ", "tổng hợp ", "tong hop "))
    )
    is_global = explicit_global or "global_multi_page" in intents
    is_specific_local = "specific_local" in intents or _has_specific_entity_cue(query)
    is_local = sem_mode == "local" or "local_detail" in intents or is_specific_local
    if is_global and not is_specific_local and (explicit_global or not is_local):
        return "global"
    if not is_specific_local:
        from wikicrop_kg.graph.global_analytics import classify_global_analytical_intent

        ga_intent = classify_global_analytical_intent(query)
        if ga_intent.kind != "thematic_community" and not ga_intent.target_entity_hint:
            return "global"
    if is_global and (is_specific_local or is_local):
        return "hybrid"
    if is_local and not is_global:
        return "local"
    return "hybrid"


def _filter_quarantined_facts(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Loại bỏ tuyệt đối mọi fact bị cách ly hoặc không đạt chuẩn an toàn."""
    return [f for f in facts if not f.get("source_quarantined") and is_safe_fact(f)]


def _get_quarantined_unit_ids(index: Any) -> set[str]:
    """Suy ra các unit_id thuộc đoạn văn chỉ có fact bị cách ly (source_quarantined == True)."""
    cached = getattr(index, "_quarantined_unit_ids", None)
    if isinstance(cached, set):
        return cached
    q_uids: set[str] = set()
    safe_uids: set[str] = set()
    for f in getattr(index, "facts", []) or []:
        is_q = bool(f.get("source_quarantined"))
        for ev in f.get("evidence") or []:
            if isinstance(ev, dict) and ev.get("unit_id"):
                uid = str(ev["unit_id"])
                if is_q:
                    q_uids.add(uid)
                else:
                    safe_uids.add(uid)
    result = q_uids - safe_uids
    try:
        index._quarantined_unit_ids = result
    except AttributeError:
        pass
    return result


def _entity_labels(ent: dict[str, Any]) -> list[str]:
    lbl = ent.get("label")
    if lbl:
        return [str(lbl)]
    nhan = ent.get("nhan") or []
    return [str(x) for x in nhan if x not in {"ThucTheCayTrong", "KhaiNiemMien"}]


def _filter_compound_noise_entities(query: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Loại bỏ thực thể nhiễu khớp từ đơn/đồng âm bên trong từ ghép (vd 'Pháp' trong 'danh pháp', 'Ý' trong 'lưu ý')."""
    if not entities:
        return []
    q_norm = norm_vi_key(query)
    q_masked = mask_vi_compound_homonyms(_EXTRA_COMPOUND_MASK_RE.sub(" ", q_norm))
    quoted_norms = {
        norm_vi_key(a or b)
        for a, b in re.findall(r'"([^"]{2,})"|“([^”]{2,})”', query or "")
        if (a or b).strip()
    }
    kept: list[dict[str, Any]] = []
    for ent in entities:
        ten_n = norm_vi_key(str(ent.get("ten") or ent.get("ten_chinh") or ""))
        labels = _entity_labels(ent)
        if ten_n in quoted_norms:
            kept.append(ent)
            continue
        is_single = len(ten_n.split()) == 1
        is_risky_lbl = any(lbl in {"DiaDanh", "TacGiaDonVi", "DieuKienMoiTruong", "CongDungSanPham", "TinhTrang"} for lbl in labels)
        if (is_single or is_risky_lbl) and ten_n and ten_n in q_norm and not re.search(rf"(?<!\w){re.escape(ten_n)}(?!\w)", q_masked):
            continue
        kept.append(ent)
    return kept


def _decompose_query_clauses(query: str) -> list[str]:
    """Chỉ tách truy vấn khi có >= 2 mệnh đề thực thể/trích dẫn phân biệt (tránh tách mệnh đề thuộc tính gây nhiễu)."""
    raw = (query or "").strip()
    if not raw:
        return []
    quoted = re.findall(r'"([^"]{2,})"|“([^”]{2,})”', raw)
    quoted_spans = [re.sub(r"\s+", " ", (a or b)).strip() for a, b in quoted if (a or b).strip()]
    dedup_quoted: list[str] = []
    seen_q: set[str] = set()
    for qs in quoted_spans:
        qk = norm_vi_key(qs)
        if qk and qk not in seen_q:
            seen_q.add(qk)
            dedup_quoted.append(qs)
    if len(dedup_quoted) >= 2:
        return dedup_quoted[:4]

    candidates: list[str] = []
    seen_norm: set[str] = set()
    for seg in _CLAUSE_SPLIT_RE.split(raw):
        cleaned = re.sub(r'^[\s"\'“”()?!.]+|[\s"\'“”()?!.]+$', "", seg).strip()
        if len(cleaned) < 2:
            continue
        toks = [t for t in _content_tokens(cleaned) if t not in _SCAFFOLD_CLAUSE_TOKS]
        if not toks:
            continue
        # Chỉ xem là mệnh đề thực thể độc lập nếu có dấu hiệu tên riêng/mã giống (gồm mã gạch/cách) hoặc dấu ngoặc kép
        has_entity_cue = bool(
            '"' in seg or "“" in seg
            or re.search(r"\b(?!(?:KG|V\d+|F\d+)\b)(?:[A-Za-zđĐ]{1,5}[\s\-]*\d+|\d+[A-Za-z]+)\b", cleaned)
            or any(
                w.strip(".,;:?!\"'()-")[0:1].isupper() and any(ch.isalpha() for ch in w)
                for idx_w, w in enumerate(cleaned.split())
                if idx_w > 0 or cleaned != raw
            )
        )
        if not has_entity_cue:
            continue
        nk = norm_vi_key(cleaned)
        if nk and nk not in seen_norm:
            seen_norm.add(nk)
            candidates.append(cleaned)

    return candidates[:4] if len(candidates) >= 2 else []


def _get_unit_idx_by_id(index: Any) -> dict[str, int]:
    """Lập chỉ mục O(1) unit_id -> chỉ số trong index.text_units (cache trên index)."""
    cached = getattr(index, "_unit_idx_by_id", None)
    if isinstance(cached, dict):
        return cached
    mapping = {
        str(u.get("unit_id") or ""): i
        for i, u in enumerate(getattr(index, "text_units", []) or [])
        if u.get("unit_id")
    }
    try:
        index._unit_idx_by_id = mapping
    except AttributeError:
        pass
    return mapping


def _get_parent_crops_for_variety(index: Any, var_key: str) -> list[str]:
    """Khám phá CayTrong cha của một GiongCay từ _parent_crops_by_variety và fallback quét cạnh BAO_GOM."""
    parents: list[str] = []
    seen: set[str] = set()
    pmap = getattr(index, "_parent_crops_by_variety", None) or {}
    for pck in pmap.get(var_key, []):
        if pck and pck not in seen:
            seen.add(pck)
            parents.append(pck)
    for r in (getattr(index, "rels_by_key", None) or {}).get(var_key, []):
        if r.get("rel_type") == "BAO_GOM" and str(r.get("dst_key") or "") == var_key:
            sk = str(r.get("src_key") or "")
            if sk.startswith(("crop:", "caytrong:")) and sk not in seen:
                seen.add(sk)
                parents.append(sk)
    return parents


def _has_specific_plant_anchor(entities: list[dict[str, Any]], generic_subgroup_keys: set[str] | None = None) -> bool:
    """Kiểm tra có ít nhất 1 anchor cụ thể thuộc CayTrong/GiongCay/PhanNhomGiong/PhanLoaiSinhHoc không."""
    gen_sg = generic_subgroup_keys or set()
    for ent in entities:
        ek = str(ent.get("entity_key") or "")
        if not ek or ek in _MEGA_PLANTAE_KEYS or ek in gen_sg:
            continue
        ten_n = norm_vi_key(str(ent.get("ten") or ent.get("ten_chinh") or ""))
        if ten_n in _NOISY_GENERIC_ENTITY_NAMES or ten_n in _GENERIC_DOMAIN_NOISE_NAMES:
            continue
        is_exact = bool(ent.get("exact_match"))
        msc = float(ent.get("match_score", ent.get("score", 0.0)) or 0.0)
        if not (is_exact or msc >= 0.75):
            continue
        labels = _entity_labels(ent)
        if any(lbl in _SPECIFIC_PLANT_ANCHOR_LABELS for lbl in labels):
            return True
    return False


def _has_specific_material_anchor(entities: list[dict[str, Any]]) -> bool:
    """Kiểm tra có sản phẩm thương mại / hoạt chất cụ thể trong câu hỏi để tránh hijack sang material_ranking."""
    for ent in entities:
        ek = str(ent.get("entity_key") or "")
        if not ek:
            continue
        ten_n = norm_vi_key(str(ent.get("ten") or ent.get("ten_chinh") or ""))
        if not ten_n or ten_n in _NOISY_GENERIC_ENTITY_NAMES or ten_n in _GENERIC_DOMAIN_NOISE_NAMES:
            continue
        is_exact = bool(ent.get("exact_match"))
        msc = float(ent.get("match_score", ent.get("score", 0.0)) or 0.0)
        if not (is_exact or msc >= 0.75):
            continue
        labels = _entity_labels(ent)
        if any(lbl in {"SanPhamVatTu", "HoatChatDuongChat"} for lbl in labels):
            return True
    return False


def _has_specific_author_or_variety_anchor(entities: list[dict[str, Any]]) -> bool:
    """Kiểm tra câu hỏi có neo trực tiếp 1 giống cụ thể hay 1 viện/tác giả cụ thể (chặn promote author_origin_ranking)."""
    for ent in entities:
        ek = str(ent.get("entity_key") or "")
        if not ek:
            continue
        ten_n = norm_vi_key(str(ent.get("ten") or ent.get("ten_chinh") or ""))
        if not ten_n or ten_n in _NOISY_GENERIC_ENTITY_NAMES or ten_n in _GENERIC_DOMAIN_NOISE_NAMES:
            continue
        is_exact = bool(ent.get("exact_match"))
        msc = float(ent.get("match_score", ent.get("score", 0.0)) or 0.0)
        if not (is_exact or msc >= 0.75):
            continue
        labels = _entity_labels(ent)
        if any(lbl in {"GiongCay", "TacGiaDonVi"} for lbl in labels):
            return True
    return False


def _select_distinct_query_anchors(query: str, entities: list[dict[str, Any]], generic_subgroup_keys: set[str] | None = None) -> list[dict[str, Any]]:
    """Chọn các thực thể neo phân biệt thực sự khớp độc lập trong câu hỏi."""
    q_norm = norm_vi_key(query)
    gen_sg = generic_subgroup_keys or set()
    has_specific_plant = _has_specific_plant_anchor(entities, gen_sg)
    primary: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []
    for ent in entities:
        ek = str(ent.get("entity_key") or "")
        if not ek or ek in _MEGA_PLANTAE_KEYS or ek in gen_sg:
            continue
        ten_n = norm_vi_key(str(ent.get("ten") or ent.get("ten_chinh") or ""))
        if ten_n in _NOISY_GENERIC_ENTITY_NAMES:
            continue
        if has_specific_plant and ten_n in _GENERIC_DOMAIN_NOISE_NAMES:
            continue
        labels = _entity_labels(ent)
        is_exact = bool(ent.get("exact_match"))
        msc = float(ent.get("match_score", ent.get("score", 0.0)) or 0.0)
        if not (is_exact or msc >= 0.75):
            continue
        if any(lbl in _GENERIC_ANCHOR_LABELS for lbl in labels) and not any(
            lbl not in _GENERIC_ANCHOR_LABELS for lbl in labels
        ):
            if is_exact:
                fallback.append(ent)
            continue
        primary.append(ent)

    pool = primary or fallback
    if len(pool) < 2:
        return pool

    def _ent_name(e: dict[str, Any]) -> str:
        return norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))

    ordered = sorted(
        pool,
        key=lambda e: (
            0 if e.get("exact_match") else 1,
            -len(_ent_name(e)),
            -float(e.get("match_score", e.get("score", 0.0)) or 0.0),
            str(e.get("entity_key") or ""),
        ),
    )
    residual_q = q_norm
    kept: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for ent in ordered:
        ek = str(ent.get("entity_key") or "")
        if ek in seen_keys:
            continue
        nm = _ent_name(ent)
        if not nm:
            continue
        if re.search(rf"(?<!\w){re.escape(nm)}(?!\w)", residual_q):
            seen_keys.add(ek)
            kept.append(ent)
            residual_q = re.sub(rf"(?<!\w){re.escape(nm)}(?!\w)", " ", residual_q)
        elif not any(nm != _ent_name(k) and nm in _ent_name(k) for k in kept):
            seen_keys.add(ek)
            kept.append(ent)
    return kept


def _fact_matches_bucket(fact: dict[str, Any], bucket_key: str, bucket_name_norm: str) -> bool:
    sk = str(fact.get("subject_key") or "")
    if sk == bucket_key:
        return True
    if bucket_key in (fact.get("concept_keys") or []):
        return True
    s_norm = norm_vi_key(str(fact.get("subject_name") or ""))
    return bool(bucket_name_norm and s_norm == bucket_name_norm)


def _merge_entities_preserve_best(
    entity_lists: list[list[dict[str, Any]]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    best_by_key: dict[str, dict[str, Any]] = {}
    for elist in entity_lists:
        for e in elist:
            ek = str(e.get("entity_key") or norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")))
            if not ek:
                continue
            cur = best_by_key.get(ek)
            sc_new = (1 if e.get("exact_match") else 0, float(e.get("match_score", e.get("score", 0.0)) or 0.0))
            if cur is None:
                best_by_key[ek] = dict(e)
            else:
                sc_old = (1 if cur.get("exact_match") else 0, float(cur.get("match_score", cur.get("score", 0.0)) or 0.0))
                if sc_new > sc_old:
                    best_by_key[ek] = dict(e)
    merged = sorted(
        best_by_key.values(),
        key=lambda e: (
            -(1 if e.get("exact_match") else 0),
            -float(e.get("match_score", e.get("score", 0.0)) or 0.0),
            str(e.get("entity_key") or ""),
        ),
    )
    return merged[:limit]


def _expand_local_bridge_context(
    index: LocalGraphRAGIndex,
    query: str,
    q_vec: list[float],
    anchors: list[dict[str, Any]],
    existing_rels: list[dict[str, Any]],
    existing_facts: list[dict[str, Any]],
    existing_units: list[dict[str, Any]],
    *,
    top_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[str], list[str]]:
    """Mở rộng bắc cầu 1-2 hop có kiểm soát qua các cạnh trọng yếu để kéo facts, quan hệ taxonomy & text_units trang cầu nối/hướng dẫn."""
    if not hasattr(index, "rels_by_key") or not anchors:
        return existing_rels, existing_facts, existing_units, set(), []

    q_norm = norm_vi_key(query)
    q_toks = set(_content_tokens(query))
    tax_intent_info = has_taxonomy_query_intent(query)
    ask_tax_or_sci = tax_intent_info["is_tax"] or any(
        k in q_norm for k in ("danh pháp", "tên khoa học", "loài cây", "cây gốc")
    )
    ask_parent_crop_or_guide = any(
        k in q_norm
        for k in (
            "cây gốc", "loài cây", "cây trồng gốc", "danh pháp", "tên khoa học",
            "họ thực vật", "họ nào", "bộ nào", "chi nào", "phân loại",
            "tài liệu", "quy trình", "hướng dẫn", "kỹ thuật", "canh tác",
            "chăm sóc", "trồng trọt", "phòng trừ", "sâu bệnh", "chống chịu",
            "bón phân", "làm đất", "lên luống", "kích thước luống", "độ sâu cày",
            "mật độ", "khoảng cách", "thời vụ", "thuốc",
        )
    )
    has_non_crop_anchor = any(
        any(lbl in {"SauBenh", "SanPhamVatTu", "HoatChatDuongChat", "TacGiaDonVi", "DiaDanh", "PhanLoaiSinhHoc", "NhomCay"} for lbl in _entity_labels(a))
        for a in anchors
    )
    has_bridge_cue = (
        "bridge_intent" in classify_query_intents_semantic(q_norm)
        or len(anchors) >= 2
        or tax_intent_info["is_tax"]
        or tax_intent_info["ask_nhom"]
        or ask_tax_or_sci
        or ask_parent_crop_or_guide
    )
    if not (has_non_crop_anchor or has_bridge_cue):
        return existing_rels, existing_facts, existing_units, set(), []

    anchor_keys = [str(a.get("entity_key") or "") for a in anchors if a.get("entity_key")]
    anchor_key_set = set(anchor_keys)
    anchor_toks: set[str] = set()
    for a in anchors:
        anchor_toks.update(_content_tokens(str(a.get("ten") or a.get("ten_chinh") or "")))
    intent_q_toks = q_toks - anchor_toks

    ask_mat_or_pest = bool(
        q_toks & {"thuốc", "bệnh", "sâu", "trị", "bvtv", "phun"}
    ) or any(p in q_norm for p in ("hoạt chất", "vật tư", "thay thế", "tương đương", "phòng trừ"))
    ask_list_varieties = any(
        k in q_norm for k in ("những giống", "các giống", "giống nào", "liệt kê")
    )
    from wikicrop_kg.graph.semantic_router import detect_query_aspects_semantic

    sem_aspects = {a for a, _s in detect_query_aspects_semantic(query)}
    explicit_cross_crop_cue = bool(
        sem_aspects & {"cropping_system", "taxonomy", "origin_author"}
    ) or any(
        k in q_norm
        for k in (
            "luân canh", "xen canh", "cùng họ", "cùng chi", "cùng nhóm",
            "cùng xuất xứ", "cùng nguồn gốc", "cùng tác giả", "cùng đơn vị",
            "giống nào khác", "cây nào khác", "cây trồng nào", "thay thế", "tương đương",
        )
    )
    is_single_plant_anchor = len(anchor_keys) == 1 and anchor_keys[0].startswith(("crop:", "variety:", "caytrong:", "giongcay:"))
    _is_soil_amendment_q = is_soil_amendment_query(query, anchor_keys=anchor_keys)
    _soil_env_cues_b = SOIL_CONDITION_CUES

    # Theo dõi tập hợp anchor vươn tới từng nút cầu nối trong 1-2 hop
    reach_anchors: dict[str, set[str]] = {}
    min_depth: dict[str, int] = {}
    candidate_rels: list[dict[str, Any]] = []
    bridge_unit_ids: set[str] = set()
    forced_parent_crops: set[str] = set()
    parent_crops_of_anchors: set[str] = set()
    direct_luan_canh_nodes: set[str] = set()

    for ak in anchor_keys:
        if ak in _MEGA_PLANTAE_KEYS:
            continue
        hop1_nodes: list[str] = []
        seen_hop1: set[str] = {ak}

        def _register_node(dst: str, depth: int, _ak: str = ak) -> None:
            if not dst or dst in _MEGA_PLANTAE_KEYS or dst in anchor_key_set:
                return
            reach_anchors.setdefault(dst, set()).add(_ak)
            prev_d = min_depth.get(dst)
            if prev_d is None or depth < prev_d:
                min_depth[dst] = depth

        # Khám phá cây cha (CayTrong) của variety:* từ cả _parent_crops_by_variety lẫn cạnh BAO_GOM
        if ak.startswith(("variety:", "giongcay:")):
            for pck in _get_parent_crops_for_variety(index, ak):
                if pck and pck not in anchor_key_set:
                    parent_crops_of_anchors.add(pck)
                    if ask_parent_crop_or_guide or ask_tax_or_sci:
                        forced_parent_crops.add(pck)
                        _register_node(pck, 1)
                        if pck not in seen_hop1:
                            seen_hop1.add(pck)
                            hop1_nodes.append(pck)

        for r in index.rels_by_key.get(ak, []):
            if not is_safe_rel(r):
                continue
            rt = str(r.get("rel_type") or "")
            if rt not in _BRIDGE_EXPANDED_REL_TYPES:
                continue
            sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
            nb = dk if sk == ak else sk
            if not nb or nb in _MEGA_PLANTAE_KEYS or nb == ak:
                continue
            if ak.startswith(("crop:", "caytrong:")) and nb.startswith(("variety:", "giongcay:")) and not ask_list_varieties and not has_non_crop_anchor:
                continue
            if rt in {"LUAN_CANH_VOI", "XEN_CANH_VOI"}:
                direct_luan_canh_nodes.add(nb)
            candidate_rels.append(r)
            _register_node(nb, 1)
            if nb not in seen_hop1 and len(hop1_nodes) < 25:
                seen_hop1.add(nb)
                hop1_nodes.append(nb)

        for f in _filter_quarantined_facts(index.facts_by_concept.get(ak, [])):
            if f.get("ocr_temp_suspect") or (f.get("fact_type") == "HuongDanDacTri" and f.get("generic_untargeted")):
                continue
            _f_blob_b = " ".join([
                str(f.get("quote") or ""),
                str(f.get("summary") or ""),
                str(f.get("raw_value") or ""),
                " ".join(str(m) for m in (f.get("materials") or ())),
            ])
            if not matches_strict_chemical_entity(ak, _f_blob_b):
                continue
            if _is_soil_amendment_q and not any(sc in norm_vi_key(_f_blob_b) for sc in _soil_env_cues_b):
                continue
            skey = str(f.get("subject_key") or "")
            if skey and skey != ak:
                _register_node(skey, 1)
                if skey not in seen_hop1 and len(hop1_nodes) < 25:
                    seen_hop1.add(skey)
                    hop1_nodes.append(skey)
                for ev in f.get("evidence") or []:
                    if isinstance(ev, dict) and ev.get("unit_id"):
                        bridge_unit_ids.add(str(ev["unit_id"]))

        if ak.startswith(("crop:", "variety:", "caytrong:", "giongcay:")) and ask_mat_or_pest:
            for f in _filter_quarantined_facts(index.facts_by_subject.get(ak, [])):
                if f.get("ocr_temp_suspect") or (f.get("fact_type") == "HuongDanDacTri" and f.get("generic_untargeted")):
                    continue
                for ck in f.get("concept_keys") or []:
                    if ck.startswith(("sanphamvattu:", "hoatchatduongchat:", "saubenh:")):
                        _register_node(ck, 1)
                        if ck not in seen_hop1 and len(hop1_nodes) < 25:
                            seen_hop1.add(ck)
                            hop1_nodes.append(ck)

        # Hop 2 có kiểm soát từ hop1_nodes: chặn nhảy 2-hop xuyên qua hub quá chung (SauBenh, DiaDanh, SanPhamVatTu bậc cao)
        for mid in hop1_nodes:
            mid_rels = index.rels_by_key.get(mid, [])
            mid_ent = index._entity_by_key.get(mid) if hasattr(index, "_entity_by_key") else None
            mid_label = str((mid_ent or {}).get("label") or "")
            is_generic_hub = mid.startswith(("saubenh:", "diadanh:", "loc:", "sanphamvattu:")) or mid_label in {
                "SauBenh", "DiaDanh", "SanPhamVatTu",
            }
            is_high_degree_generic_hub = is_generic_hub and (len(mid_rels) > 20 or (len(anchors) < 2 and not explicit_cross_crop_cue and not has_non_crop_anchor))
            is_super_hub = len(mid_rels) > 35 and not mid.startswith(_TAXON_KEY_PREFIXES)
            if is_high_degree_generic_hub:
                continue
            for r2 in mid_rels:
                if not is_safe_rel(r2):
                    continue
                rt2 = str(r2.get("rel_type") or "")
                if rt2 not in _BRIDGE_EXPANDED_REL_TYPES:
                    continue
                if is_super_hub and rt2 not in {"THUOC_PHAN_LOAI", "BAO_GOM"}:
                    continue
                sk2, dk2 = str(r2.get("src_key") or ""), str(r2.get("dst_key") or "")
                nb2 = dk2 if sk2 == mid else sk2
                if not nb2 or nb2 in _MEGA_PLANTAE_KEYS or nb2 == mid or nb2 == ak:
                    continue
                # Không bung ngược từ cây gốc sang hàng loạt giống anh em nếu không hỏi danh sách giống
                if mid.startswith(("crop:", "caytrong:")) and rt2 == "BAO_GOM" and nb2.startswith(("variety:", "giongcay:")) and not ask_list_varieties:
                    continue
                if is_super_hub and len(anchors) < 2:
                    continue
                candidate_rels.append(r2)
                _register_node(nb2, 2)
            if mid.startswith(("hoatchatduongchat:", *_TAXON_KEY_PREFIXES, *_AUTHOR_KEY_PREFIXES)) or (
                mid.startswith(("sanphamvattu:", "saubenh:")) and len(mid_rels) <= 20 and (has_non_crop_anchor or len(anchors) >= 2)
            ):
                for f2 in _filter_quarantined_facts(index.facts_by_concept.get(mid, []))[:12]:
                    if f2.get("ocr_temp_suspect") or (f2.get("fact_type") == "HuongDanDacTri" and f2.get("generic_untargeted")):
                        continue
                    if _is_soil_amendment_q or mid in {"hoatchatduongchat:cao", "hoatchatduongchat:canxi_oxit_cao"}:
                        _f2_blob = " ".join([
                            str(f2.get("quote") or ""),
                            str(f2.get("summary") or ""),
                            str(f2.get("raw_value") or ""),
                            " ".join(str(m) for m in (f2.get("materials") or ())),
                        ])
                        if not matches_strict_chemical_entity(mid, _f2_blob):
                            continue
                        if _is_soil_amendment_q and not any(sc in norm_vi_key(_f2_blob) for sc in _soil_env_cues_b):
                            continue
                    skey2 = str(f2.get("subject_key") or "")
                    if skey2 and skey2 != ak:
                        _register_node(skey2, 2)

    scored_bridges: list[tuple[float, str]] = []
    # Chấm điểm toàn bộ nút cầu nối trước khi cắt top (bỏ lát cắt theo bảng chữ cái trước khi chấm điểm)
    for bk, rak in reach_anchors.items():
        bent = index._entity_by_key.get(bk)
        if not bent:
            continue
        blabel = str(bent.get("label") or "")
        if blabel in _GENERIC_ANCHOR_LABELS:
            continue
        if (is_single_plant_anchor or ask_parent_crop_or_guide or ask_tax_or_sci) and bk.startswith(("crop:", "variety:", "caytrong:", "giongcay:")):
            is_parent_of_anchor = bk in parent_crops_of_anchors or bk in forced_parent_crops
            is_luan_canh_bridge = bk in direct_luan_canh_nodes and ("luân canh" in q_norm or "xen canh" in q_norm)
            is_child_variety_listed = (
                ask_list_varieties
                and bk.startswith(("variety:", "giongcay:"))
                and any(ak in _get_parent_crops_for_variety(index, bk) for ak in anchor_keys)
            )
            is_multi_anchor_bridge = len(anchors) >= 2 and len(rak) >= 2 and not ask_parent_crop_or_guide
            if not (is_parent_of_anchor or is_luan_canh_bridge or is_child_variety_listed or is_multi_anchor_bridge):
                continue
        b_facts = [
            f for f in _filter_quarantined_facts(index.facts_by_subject.get(bk, []))
            if not f.get("ocr_temp_suspect") and not (f.get("fact_type") == "HuongDanDacTri" and f.get("generic_untargeted"))
        ]
        b_text = " ".join([
            str(bent.get("ten") or ""),
            *(
                f"{f.get('trait_name', '')} {f.get('summary', '')} {f.get('phase', '')} {' '.join(f.get('target_pests') or [])} {' '.join(f.get('materials') or [])}"
                for f in b_facts[:4]
            ),
        ])
        b_toks = set(_content_tokens(b_text))
        lex_ov = len(intent_q_toks & b_toks) / max(1, len(intent_q_toks)) if intent_q_toks else 0.0
        sc = len(rak) * 3.0 + (0.8 if min_depth.get(bk, 2) == 1 else 0.0) + min(2.0, lex_ov * 2.5)
        if blabel in {"CayTrong", "GiongCay", "SanPhamVatTu", "HoatChatDuongChat"}:
            sc += 0.4
        if blabel == "TacGiaDonVi" and any(k in q_norm for k in ("tác giả", "chọn tạo", "đơn vị", "lai tạo")):
            sc += 0.6
        if blabel == "DiaDanh" and any(k in q_norm for k in ("xuất xứ", "nguồn gốc", "từ đâu", "ở đâu", "địa danh", "địa phương")):
            sc += 0.4
        if blabel == "SauBenh" and ask_mat_or_pest:
            sc += 0.4
        if not bk.startswith(_TAXON_KEY_PREFIXES) and len(index.rels_by_key.get(bk, [])) > 120 and len(rak) < 2:
            sc -= 0.8
        if bk in forced_parent_crops:
            sc += 3.0
        if sc >= 3.2:
            scored_bridges.append((round(sc, 4), bk))

    scored_bridges.sort(key=lambda item: (-item[0], item[1]))
    max_bridges = min(4, max(2, top_k // 2))
    top_bridge_keys = [bk for _sc, bk in scored_bridges[:max_bridges]]
    top_bridge_set = set(top_bridge_keys)
    bridge_score_map = {bk: sc for sc, bk in scored_bridges[:max_bridges]}

    # Hợp nhất quan hệ cầu nối (tag _hop_boost)
    merged_rels_by_sig: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in existing_rels:
        sig = (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
        merged_rels_by_sig[sig] = dict(r)
    for r in candidate_rels:
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        if not ((sk in anchor_key_set or sk in top_bridge_set) and (dk in anchor_key_set or dk in top_bridge_set)):
            continue
        boost = max(bridge_score_map.get(sk, 0.0), bridge_score_map.get(dk, 0.0))
        if sk in anchor_key_set and dk in top_bridge_set or dk in anchor_key_set and sk in top_bridge_set:
            boost += 0.6
        boost = min(4.8, boost)
        sig = (sk, str(r.get("rel_type") or ""), dk)
        prev = merged_rels_by_sig.get(sig)
        if prev is None or boost > float(prev.get("_hop_boost", 0.0) or 0.0):
            merged_rels_by_sig[sig] = {**r, "_hop_boost": boost}

    # Bổ sung dây chuyền phân loại THUOC_PHAN_LOAI + BAO_GOM đủ 4 bước Loai -> Chi -> Ho -> Bo (loại taxon:plantae)
    if ask_tax_or_sci:
        tax_crop_roots = list(dict.fromkeys([*anchor_keys, *forced_parent_crops, *parent_crops_of_anchors, *top_bridge_keys]))
        for crop_root in tax_crop_roots:
            if not crop_root.startswith(("crop:", "variety:", "caytrong:", "giongcay:")):
                continue
            if crop_root.startswith(("variety:", "giongcay:")):
                for r_par in index.rels_by_key.get(crop_root, []):
                    if not is_safe_rel(r_par):
                        continue
                    if r_par.get("rel_type") == "BAO_GOM" and str(r_par.get("dst_key") or "") == crop_root:
                        pk_c = str(r_par.get("src_key") or "")
                        if pk_c.startswith(("crop:", "caytrong:")):
                            merged_rels_by_sig[(pk_c, "BAO_GOM", crop_root)] = {**r_par, "_hop_boost": 4.9}
            taxa_queue: list[str] = []
            for r in index.rels_by_key.get(crop_root, []):
                if not is_safe_rel(r):
                    continue
                if r.get("rel_type") == "THUOC_PHAN_LOAI" and r.get("src_key") == crop_root:
                    dk = str(r.get("dst_key") or "")
                    if dk.startswith(_TAXON_KEY_PREFIXES) and dk not in _MEGA_PLANTAE_KEYS:
                        sig = (crop_root, "THUOC_PHAN_LOAI", dk)
                        merged_rels_by_sig[sig] = {**r, "_hop_boost": 4.9}
                        taxa_queue.append(dk)
            seen_tx = set(taxa_queue)
            for _step in range(4):
                if not taxa_queue:
                    break
                next_q: list[str] = []
                for tx in taxa_queue:
                    for r2 in index.rels_by_key.get(tx, []):
                        if not is_safe_rel(r2):
                            continue
                        if r2.get("rel_type") == "BAO_GOM" and r2.get("dst_key") == tx:
                            pk = str(r2.get("src_key") or "")
                            if pk.startswith(_TAXON_KEY_PREFIXES) and pk not in _MEGA_PLANTAE_KEYS:
                                sig2 = (pk, "BAO_GOM", tx)
                                merged_rels_by_sig[sig2] = {**r2, "_hop_boost": 4.9}
                                if pk not in seen_tx:
                                    seen_tx.add(pk)
                                    next_q.append(pk)
                taxa_queue = next_q

    # Hợp nhất facts cầu nối (lọc source_quarantined)
    seen_fids = {str(f.get("fact_id") or "") for f in existing_facts if f.get("fact_id")}
    merged_facts = _filter_quarantined_facts(list(existing_facts))
    for bk in top_bridge_keys:
        if _is_soil_amendment_q and bk.startswith(("crop:", "variety:", "caytrong:", "giongcay:")):
            continue
        for f in _filter_quarantined_facts([*index.facts_by_subject.get(bk, []), *index.facts_by_concept.get(bk, [])]):
            fid = str(f.get("fact_id") or "")
            if not fid or fid in seen_fids:
                continue
            if f.get("ocr_temp_suspect") or (f.get("fact_type") == "HuongDanDacTri" and f.get("generic_untargeted")):
                continue
            if _is_soil_amendment_q:
                _fb_s = " ".join([
                    str(f.get("quote") or ""),
                    str(f.get("summary") or ""),
                    str(f.get("raw_value") or ""),
                    " ".join(str(m) for m in (f.get("materials") or ())),
                ])
                if not any(sc in norm_vi_key(_fb_s) for sc in _soil_env_cues_b):
                    continue
            seen_fids.add(fid)
            merged_facts.append(f)
            for ev in f.get("evidence") or []:
                if isinstance(ev, dict) and ev.get("unit_id"):
                    bridge_unit_ids.add(str(ev["unit_id"]))

    # Kéo thêm text_units của trang cầu nối & trang hướng dẫn canh tác ("Kỹ thuật trồng và chăm sóc <tên cây>") + CayTrong cha
    q_vec_arr = np.asarray(q_vec, dtype=np.float32)
    q_norm_val = float(np.linalg.norm(q_vec_arr))
    if q_norm_val > 0:
        q_vec_arr = q_vec_arr / q_norm_val

    candidate_uidxs: set[int] = set()
    bridge_title_norms: set[str] = set()
    guide_title_norms: list[str] = []
    seen_guide_titles: set[str] = set()
    parent_crop_only_titles: set[str] = set()

    def _add_guide_title(tn: str) -> None:
        if tn and tn not in seen_guide_titles:
            seen_guide_titles.add(tn)
            guide_title_norms.append(tn)
            bridge_title_norms.add(tn)

    crop_guide_terms: set[str] = set()
    guide_seed_keys = list(dict.fromkeys([
        *top_bridge_keys,
        *forced_parent_crops,
        *parent_crops_of_anchors,
        *(k for k in anchor_keys if k.startswith(("crop:", "caytrong:"))),
    ]))
    for bk in guide_seed_keys:
        bent = index._entity_by_key.get(bk)
        if not bent:
            continue
        is_crop_node = str(bent.get("label") or "") == "CayTrong" or bk.startswith(("crop:", "caytrong:"))
        is_parent_crop = bk in parent_crops_of_anchors or bk in forced_parent_crops
        for nm in [bent.get("ten", ""), *(bent.get("cach_goi") or [])]:
            nn = norm_vi_key(str(nm or ""))
            if nn:
                if bk in top_bridge_set or is_parent_crop:
                    bridge_title_norms.add(nn)
                    candidate_uidxs.update(index._unit_idxs_by_title_norm.get(nn, []))
                if is_parent_crop and nm == bent.get("ten", ""):
                    parent_crop_only_titles.add(nn)
                    _add_guide_title(nn)
                if is_crop_node and len(nn) >= 2:
                    crop_guide_terms.add(nn)

    if crop_guide_terms and hasattr(index, "_unit_idxs_by_title_norm"):
        for title_n, uidxs in index._unit_idxs_by_title_norm.items():
            if any(
                re.search(rf"\b(?:kỹ thuật trồng|trồng và chăm sóc|chăm sóc|quy trình trồng|hướng dẫn trồng)\b[^\n]*\b{re.escape(cn)}\b", title_n)
                for cn in crop_guide_terms
            ):
                _add_guide_title(title_n)
                candidate_uidxs.update(uidxs)
                for ui in uidxs:
                    uid_g = str(index.text_units[ui].get("unit_id") or "")
                    for gf in _filter_quarantined_facts(index.facts_by_unit.get(uid_g, [])):
                        gfid = str(gf.get("fact_id") or "")
                        if gfid and gfid not in seen_fids and not gf.get("ocr_temp_suspect") and not (
                            gf.get("fact_type") == "HuongDanDacTri" and gf.get("generic_untargeted")
                        ):
                            seen_fids.add(gfid)
                            merged_facts.append(gf)

    uid_map = _get_unit_idx_by_id(index)
    if bridge_unit_ids:
        for buid in bridge_unit_ids:
            ui = uid_map.get(buid)
            if ui is not None:
                candidate_uidxs.add(ui)

    # Phát hiện ý định phụ trên trang hướng dẫn (phòng trừ sâu bệnh/thuốc BVTV, làm đất/luống/độ sâu cày, mật độ/khoảng cách, bón phân, thời vụ)
    wanted_phases = _detect_phase_intents(query)
    sub_intent_kws: set[str] = set()
    for ph in wanted_phases:
        sub_intent_kws.update(_PHASE_KEYWORDS.get(ph, set()))
    if any(k in q_norm for k in ("luống", "kích thước luống", "độ sâu cày", "cày bừa", "chuẩn bị đất", "làm đất", "lên liếp")):
        sub_intent_kws.update({"dat", "luong", "cay", "bua", "sau", "liep", "ho"})
    if any(k in q_norm for k in ("mật độ", "khoảng cách", "cây/ha")):
        sub_intent_kws.update({"mat", "do", "khoang", "cach", "hang"})
    if ask_mat_or_pest:
        sub_intent_kws.update({"phong", "tru", "thuoc", "bvtv", "hoat", "chat", "phun", "benh", "sau", "nam"})

    q_unit_ids = _get_quarantined_unit_ids(index)
    units_by_id: dict[str, dict[str, Any]] = {}
    for u in existing_units:
        uid = str(u.get("unit_id") or "")
        if not uid or u.get("source_quarantined") or uid in q_unit_ids:
            continue
        u_copy = dict(u)
        utn = norm_vi_key(str(u_copy.get("page_title") or u_copy.get("trang_nguon") or ""))
        sub_boost_ex = 0.0
        if sub_intent_kws and utn in seen_guide_titles:
            u_head_plain = _plain_vi_tokens(u_copy.get("heading_path", ""))
            u_txt_plain = _plain_vi_tokens(u_copy.get("clean_text", ""))
            h_hits = len(sub_intent_kws & u_head_plain)
            t_hits = len(sub_intent_kws & u_txt_plain)
            sub_boost_ex = 0.45 if h_hits >= 1 else (0.30 if t_hits >= 3 else (0.15 if t_hits >= 1 else 0.0))
        if ask_tax_or_sci and utn in parent_crop_only_titles:
            u_kind_ex = str(u_copy.get("chunk_kind") or "").lower()
            u_head_low_ex = str(u_copy.get("heading_path") or "").lower()
            if u_kind_ex == "infobox" or "infoplant" in u_head_low_ex or "hộp thông tin" in u_head_low_ex:
                sub_boost_ex = max(sub_boost_ex, 0.48)
        if sub_boost_ex > 0:
            u_copy["score"] = round(float(u_copy.get("score", 0.0) or 0.0) + sub_boost_ex, 4)
        units_by_id[uid] = u_copy

    for ui in candidate_uidxs:
        u = index.text_units[ui]
        if u.get("source_quarantined") or not is_safe_text_unit(u):
            continue
        uid = str(u.get("unit_id") or "")
        if not uid or uid in units_by_id or uid in q_unit_ids:
            continue
        cos_sc = (
            float(index.unit_embeddings[ui] @ q_vec_arr)
            if index.unit_embeddings.shape[0] > ui
            else 0.0
        )
        u_toks = index._unit_tokens[ui] if ui < len(index._unit_tokens) else set(_content_tokens(u.get("clean_text", "")))
        lex = len(q_toks & u_toks) / max(1, len(q_toks)) if q_toks else 0.0
        utitle_n = index._unit_title_norms[ui] if ui < len(index._unit_title_norms) else ""
        is_btitle = utitle_n in bridge_title_norms
        b_boost = 0.25 if (is_btitle and lex > 0) else (0.14 if is_btitle or uid in bridge_unit_ids else 0.0)
        sub_boost = 0.0
        if sub_intent_kws and (is_btitle or utitle_n in seen_guide_titles):
            u_head_plain = _plain_vi_tokens(u.get("heading_path", ""))
            u_txt_plain = _plain_vi_tokens(u.get("clean_text", ""))
            h_hits = len(sub_intent_kws & u_head_plain)
            t_hits = len(sub_intent_kws & u_txt_plain)
            sub_boost = 0.45 if h_hits >= 1 else (0.30 if t_hits >= 3 else (0.15 if t_hits >= 1 else 0.0))
        if ask_tax_or_sci and utitle_n in parent_crop_only_titles:
            u_kind = str(u.get("chunk_kind") or "").lower()
            u_head_low = str(u.get("heading_path") or "").lower()
            if u_kind == "infobox" or "infoplant" in u_head_low or "hộp thông tin" in u_head_low:
                sub_boost = max(sub_boost, 0.48)
        tot_sc = round(cos_sc + 0.35 * lex + b_boost + sub_boost, 4)
        units_by_id[uid] = {**u, "score": tot_sc, "cos_score": round(cos_sc, 4), "lex_score": round(lex, 4), "_is_bridge_unit": True}

    return list(merged_rels_by_sig.values()), merged_facts, list(units_by_id.values()), top_bridge_set, guide_title_norms


def _balance_facts_across_buckets(
    ranked_facts: list[dict[str, Any]],
    buckets: list[tuple[str, str]],
    *,
    top_k_facts: int,
) -> list[dict[str, Any]]:
    """Phân bổ đều ngân sách facts cho từng thực thể/khái niệm chính khi truy vấn nhiều thực thể."""
    if len(buckets) < 2 or len(ranked_facts) <= 1:
        return ranked_facts[:top_k_facts]

    grouped: dict[str, list[dict[str, Any]]] = {bk: [] for bk, _bn in buckets}
    other: list[dict[str, Any]] = []
    for f in ranked_facts:
        assigned = False
        for bk, bn in buckets:
            if _fact_matches_bucket(f, bk, bn):
                grouped[bk].append(f)
                assigned = True
                break
        if not assigned:
            other.append(f)

    non_empty_buckets = [bk for bk, _bn in buckets if grouped[bk]]
    if len(non_empty_buckets) < 2:
        return ranked_facts[:top_k_facts]

    balanced: list[dict[str, Any]] = []
    seen_fids: set[str] = set()
    idx_pos = 0
    while len(balanced) < top_k_facts:
        added_any = False
        for bk in non_empty_buckets:
            if idx_pos < len(grouped[bk]):
                f = grouped[bk][idx_pos]
                fid = str(f.get("fact_id") or "")
                if fid not in seen_fids:
                    seen_fids.add(fid)
                    balanced.append(f)
                    added_any = True
                    if len(balanced) >= top_k_facts:
                        break
        if not added_any:
            break
        idx_pos += 1

    for f in other:
        if len(balanced) >= top_k_facts:
            break
        fid = str(f.get("fact_id") or "")
        if fid not in seen_fids:
            seen_fids.add(fid)
            balanced.append(f)
    return balanced[:top_k_facts]


def _balance_units_across_pages(
    units: list[dict[str, Any]],
    direct_title_norms: list[str],
    bridge_title_norms: list[str],
    *,
    top_k_units: int,
) -> list[dict[str, Any]]:
    """Phân bổ đều text_units giữa các trang thực thể trực tiếp và trang cầu nối (không làm loãng 1-hop)."""
    sorted_units = sorted(
        (u for u in units if not u.get("source_quarantined")),
        key=lambda u: (-float(u.get("score", 0.0) or 0.0), str(u.get("unit_id") or "")),
    )
    if len(sorted_units) <= 1:
        return [{k: v for k, v in u.items() if k != "_is_bridge_unit"} for u in sorted_units[:top_k_units]]

    ordered_titles: list[str] = []
    for tn in [*direct_title_norms, *bridge_title_norms]:
        if tn and tn not in ordered_titles:
            ordered_titles.append(tn)

    if len(ordered_titles) < 2:
        return [{k: v for k, v in u.items() if k != "_is_bridge_unit"} for u in sorted_units[:top_k_units]]

    by_title: dict[str, list[dict[str, Any]]] = {tn: [] for tn in ordered_titles}
    other_units: list[dict[str, Any]] = []
    for u in sorted_units:
        utn = norm_vi_key(str(u.get("page_title") or u.get("trang_nguon") or ""))
        if utn in by_title:
            by_title[utn].append(u)
        else:
            other_units.append(u)

    active_direct = [tn for tn in direct_title_norms if by_title.get(tn)]
    active_bridge = [tn for tn in bridge_title_norms if tn not in direct_title_norms and by_title.get(tn)]
    active_all = [*active_direct, *active_bridge]
    if len(active_all) < 2 and not (active_direct and other_units):
        return [{k: v for k, v in u.items() if k != "_is_bridge_unit"} for u in sorted_units[:top_k_units]]

    bridge_cap = max(2, top_k_units // 3) if active_direct else top_k_units
    bridge_picked = 0
    picked: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    pos = 0
    while len(picked) < top_k_units:
        added_any = False
        for tn in active_all:
            is_br = tn in active_bridge
            if is_br and bridge_picked >= bridge_cap:
                continue
            if pos < len(by_title[tn]):
                u = by_title[tn][pos]
                uid = str(u.get("unit_id") or "")
                if uid and uid not in seen_uids:
                    seen_uids.add(uid)
                    picked.append(u)
                    if is_br:
                        bridge_picked += 1
                    added_any = True
                    if len(picked) >= top_k_units:
                        break
        if not added_any:
            break
        pos += 1

    for u in sorted_units:
        if len(picked) >= top_k_units:
            break
        uid = str(u.get("unit_id") or "")
        if uid and uid not in seen_uids:
            seen_uids.add(uid)
            picked.append(u)

    return [{k: v for k, v in u.items() if k != "_is_bridge_unit"} for u in picked[:top_k_units]]


def _has_global_synthesis_intent(query: str) -> bool:
    low = norm_vi_key(query)
    # RC-6b: "hệ thống phân loại" (botanical taxonomy lookup of a specific entity) is NOT a global synthesis query
    low_clean = re.sub(r"\bhệ\s+thống\s+phân\s+loại\b", "phân loại", low)
    if "hệ thống phân loại" in low and not any(
        k in low_clean for k in ("tổng quan", "tổng hợp", "khái quát", "nhiều nhóm", "đa dạng", "từng nhóm", "các nhóm cây", "bức tranh", "toàn diện")
    ):
        return False
    intents = classify_query_intents_semantic(query)
    return (
        "broad_overview" in intents
        or "global_multi_page" in intents
        or any(k in low_clean for k in ("nhiều nhóm", "đa dạng", "từng nhóm", "các nhóm cây", "bức tranh"))
    )


def _rerank_global_communities(
    index: LocalGraphRAGIndex,
    query: str,
    q_vec: list[float],
    base_comms: list[dict[str, Any]],
    *,
    top_k_comms: int,
) -> list[dict[str, Any]]:
    """Tối ưu xếp hạng & đa dạng hóa cộng đồng theo ý định truy vấn Global/Hybrid."""
    if not getattr(index, "communities", None):
        return base_comms[:top_k_comms]
    try:
        lvl0_comms = index.search_global(query, q_vec, top_k_communities=top_k_comms, level=0)
    except (AttributeError, TypeError, ValueError):
        lvl0_comms = []

    by_ck: dict[str, dict[str, Any]] = {}
    for c in [*base_comms, *lvl0_comms]:
        ck = str(c.get("community_key") or "")
        if ck and ck not in by_ck:
            by_ck[ck] = c
    if not by_ck:
        return []

    q_toks = set(_content_tokens(query)) - _GLOBAL_META_TOKENS
    is_tax_q = has_taxonomy_query_intent(query)["is_tax"]
    quoted_targets = {
        norm_vi_key(a or b)
        for a, b in re.findall(r'"([^"]{2,})"|“([^”]{2,})”', query or "")
        if (a or b).strip()
    }
    scored: list[tuple[int, float, float, dict[str, Any]]] = []
    for c in by_ck.values():
        hay = " ".join([
            str(c.get("tieu_de", "")),
            str(c.get("tom_tat", "")),
            " ".join(str(x) for x in (c.get("diem_noi_bat") or [])),
            " ".join(str(x) for x in (c.get("ky_thuat_chinh") or [])),
            " ".join(str(x) for x in (c.get("sau_benh_chinh") or [])),
            " ".join(str(x) for x in (c.get("target_entities") or [])),
        ])
        c_toks = set(_content_tokens(hay))
        lex_intent = (len(q_toks & c_toks) / max(1, len(q_toks))) if q_toks else 0.0
        target_boost = 0.0
        if quoted_targets:
            t_blob = norm_vi_key(f"{c.get('tieu_de', '')} {' '.join(str(x) for x in (c.get('target_entities') or []))} {c.get('tom_tat', '')}")
            if any(re.search(rf"(?<!\w){re.escape(qt)}(?!\w)", t_blob) for qt in quoted_targets):
                target_boost = 1.2
        base_sc = float(c.get("score", c.get("cos_score", 0.0)) or 0.0)
        tax_pen = 1 if (bool(c.get("taxonomy_only", False)) and not is_tax_q) else 0
        comb = round(base_sc + 0.45 * lex_intent + target_boost + min(0.15, float(c.get("do_quan_trong", 0.0) or 0.0) * 0.01), 4)
        scored.append((tax_pen, -comb, -float(c.get("do_quan_trong", 0.0) or 0.0), c))

    scored.sort(key=lambda item: (item[0], item[1], item[2], str(item[3].get("community_key") or "")))

    # Đa dạng hóa nhẹ theo target_entities chính để tránh trùng lặp chủ đề trong top global
    picked: list[dict[str, Any]] = []
    seen_cks: set[str] = set()
    target_hits: dict[str, int] = {}
    for _tp, _sc, _imp, c in scored:
        ck = str(c.get("community_key") or "")
        t_ents = [norm_vi_key(str(x)) for x in (c.get("target_entities") or []) if str(x).strip()]
        primary_t = t_ents[0] if t_ents else ck
        if target_hits.get(primary_t, 0) >= 2:
            continue
        target_hits[primary_t] = target_hits.get(primary_t, 0) + 1
        seen_cks.add(ck)
        picked.append(c)
        if len(picked) >= top_k_comms:
            break
    for _tp, _sc, _imp, c in scored:
        if len(picked) >= top_k_comms:
            break
        ck = str(c.get("community_key") or "")
        if ck not in seen_cks:
            seen_cks.add(ck)
            picked.append(c)
    return picked[:top_k_comms]


def _get_subject_to_crop_groups(index: LocalGraphRAGIndex) -> dict[str, str]:
    """Ánh xạ mỗi CayTrong/GiongCay về NhomCay đại diện từ quan hệ BAO_GOM."""
    cached = getattr(index, "_subject_to_crop_group", None)
    if isinstance(cached, dict):
        return cached
    crop_to_group: dict[str, str] = {}
    var_to_crop: dict[str, str] = {}
    for r in getattr(index, "relationships", []):
        if r.get("rel_type") != "BAO_GOM":
            continue
        sk = str(r.get("src_key") or "")
        dk = str(r.get("dst_key") or "")
        sl = str(r.get("src_label") or "")
        if sl == "NhomCay" or sk.startswith(_GROUP_KEY_PREFIXES):
            crop_to_group.setdefault(dk, str(r.get("src_name") or sk))
        elif sk.startswith(("crop:", "caytrong:")) and dk.startswith(("variety:", "giongcay:")):
            var_to_crop.setdefault(dk, sk)
    subj_to_group: dict[str, str] = dict(crop_to_group)
    for vk, ck in var_to_crop.items():
        if ck in crop_to_group:
            subj_to_group.setdefault(vk, crop_to_group[ck])
    index._subject_to_crop_group = subj_to_group  # type: ignore[attr-defined]
    return subj_to_group


def _gather_global_representative_facts(
    index: LocalGraphRAGIndex,
    query: str,
    communities: list[dict[str, Any]],
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Rút trích facts + trích dẫn infobox/text_unit đa dạng cho truy vấn Global/Hybrid (theo nhóm cây hoặc cấu trúc KG cây/họ)."""
    all_facts = _filter_quarantined_facts(getattr(index, "facts", []))
    if not communities:
        return []
    q_norm = norm_vi_key(query)
    q_toks = set(_content_tokens(query)) - _GLOBAL_META_TOKENS
    is_broad_global = _has_global_synthesis_intent(query)

    # 1) Kiểm tra xem câu hỏi Global có nêu đích danh CayTrong hoặc PhanLoaiSinhHoc không
    matched_taxa_keys: set[str] = set()
    matched_crop_keys: set[str] = set()
    quoted_targets_raw = [
        norm_vi_key(a or b)
        for a, b in re.findall(r'"([^"]{2,})"|“([^”]{2,})”', query or "")
        if (a or b).strip()
    ]
    surf_candidates: list[tuple[int, str, str, str]] = []
    for e in getattr(index, "entities", []) or []:
        ek = str(e.get("entity_key") or "")
        lbl = str(e.get("label") or "")
        if not ek or ek in _MEGA_PLANTAE_KEYS or lbl not in {"PhanLoaiSinhHoc", "CayTrong"}:
            continue
        # Nếu câu hỏi có trích dẫn đích danh cây/taxon trong ngoặc kép, ưu tiên tên chính trước tránh khớp nhầm alias ghép
        surfaces_src = (e.get("ten", ""), *(e.get("cach_goi") or []))
        for s in surfaces_src:
            sn = norm_vi_key(str(s or ""))
            if len(sn) >= 2 and sn not in _GENERIC_DOMAIN_NOISE_NAMES:
                surf_candidates.append((len(sn), sn, ek, lbl))
    surf_candidates.sort(key=lambda x: (-x[0], 0 if x[2].startswith(("crop:", "caytrong:", *_TAXON_KEY_PREFIXES)) else 1, x[2]))
    if quoted_targets_raw:
        # Khớp chính xác theo tên trong ngoặc kép (vd "lúa" -> chỉ crop:lua:oryza_sativa, KHÔNG kéo lúa miến/lúa mì)
        for qt in quoted_targets_raw:
            hit_exact = False
            for _slen, sn, ek, lbl in surf_candidates:
                if sn == qt:
                    if lbl == "PhanLoaiSinhHoc":
                        matched_taxa_keys.add(ek)
                    else:
                        matched_crop_keys.add(ek)
                    hit_exact = True
                    break
            if not hit_exact:
                for _slen, sn, ek, lbl in surf_candidates:
                    if re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", qt):
                        if lbl == "PhanLoaiSinhHoc":
                            matched_taxa_keys.add(ek)
                        else:
                            matched_crop_keys.add(ek)
                        break
    else:
        residual_qn = q_norm
        for _slen, sn, ek, lbl in surf_candidates:
            if re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", residual_qn):
                if lbl == "PhanLoaiSinhHoc":
                    matched_taxa_keys.add(ek)
                else:
                    matched_crop_keys.add(ek)
                residual_qn = re.sub(rf"(?<!\w){re.escape(sn)}(?!\w)", " ", residual_qn)

    if matched_taxa_keys or matched_crop_keys:
        kg_adj = getattr(index, "_global_kg_adj_cache", None)
        if not isinstance(kg_adj, dict):
            tax_children: dict[str, list[str]] = {}
            taxon_to_subjects: dict[str, set[str]] = {}
            crop_to_varieties: dict[str, set[str]] = {}
            for r in getattr(index, "relationships", []) or []:
                rt = r.get("rel_type")
                sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
                sl, dl = str(r.get("src_label") or ""), str(r.get("dst_label") or "")
                if rt == "BAO_GOM" and (sl == "PhanLoaiSinhHoc" or sk.startswith(_TAXON_KEY_PREFIXES)) and (dl == "PhanLoaiSinhHoc" or dk.startswith(_TAXON_KEY_PREFIXES)):
                    tax_children.setdefault(sk, []).append(dk)
                elif rt == "THUOC_PHAN_LOAI" and (dl == "PhanLoaiSinhHoc" or dk.startswith(_TAXON_KEY_PREFIXES)):
                    if sk.startswith(("crop:", "variety:", "caytrong:", "giongcay:")) or sl in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                        taxon_to_subjects.setdefault(dk, set()).add(sk)
                elif rt == "BAO_GOM" and (sk.startswith(("crop:", "caytrong:")) or sl == "CayTrong") and (dk.startswith(("variety:", "giongcay:")) or dl == "GiongCay"):
                    crop_to_varieties.setdefault(sk, set()).add(dk)
            kg_adj = {
                "tax_children": tax_children,
                "taxon_to_subjects": taxon_to_subjects,
                "crop_to_varieties": crop_to_varieties,
            }
            try:
                index._global_kg_adj_cache = kg_adj  # type: ignore[attr-defined]
            except AttributeError:
                pass

        subtree_taxa: set[str] = set()
        stack = list(matched_taxa_keys)
        while stack:
            tk = stack.pop()
            if tk in subtree_taxa or tk in _MEGA_PLANTAE_KEYS:
                continue
            subtree_taxa.add(tk)
            for ch in kg_adj["tax_children"].get(tk, []):
                if ch not in subtree_taxa:
                    stack.append(ch)

        reached_subjects: set[str] = set(matched_crop_keys)
        for tk in subtree_taxa:
            reached_subjects.update(kg_adj["taxon_to_subjects"].get(tk, set()))
        for ck in list(reached_subjects):
            if ck.startswith(("crop:", "caytrong:")) or (
                hasattr(index, "_entity_by_key")
                and str((index._entity_by_key.get(ck) or {}).get("label") or "") == "CayTrong"
            ):
                reached_subjects.update(kg_adj["crop_to_varieties"].get(ck, set()))

        if reached_subjects:
            q_unit_ids = _get_quarantined_unit_ids(index)
            ent_by_key = getattr(index, "_entity_by_key", {}) or {}
            unit_idxs_by_title = getattr(index, "_unit_idxs_by_title_norm", {}) or {}

            def _classify_kind(txt: str, ftype: str = "") -> str:
                tn = norm_vi_key(txt)
                if ftype == "HuongDanDacTri" or any(
                    k in tn for k in ("phòng trừ", "thuốc", "kháng", "chống chịu", "bón phân", "mật độ", "khoảng cách", "thời vụ", "làm đất", "sâu bệnh")
                ):
                    return "pest_tech"
                if any(k in tn for k in ("xuatxu:", "nguongoc:", "tacgia:", "tacgiadonvi:", "xuất xứ", "nguồn gốc", "chọn tạo", "lai tạo", "nhập nội")):
                    return "origin"
                if any(k in tn for k in ("tenloai:", "loai:", "ho:", "chi:", "bo:", "danh pháp")) or re.search(
                    r"(?<![A-Za-zÀ-ỹĐđ])[A-Z][a-z]{2,}\s+[a-z]{3,}(?![A-Za-zÀ-ỹĐđ])", txt
                ):
                    return "tax_sci"
                if ftype == "QuanSatTinhTrang" or re.search(r"\b(?:năng suất|tấn/ha|tạ/ha|kg/ha|ngày|cm|mm|brix|%)\b", tn):
                    return "quant"
                return "other"

            def _score_cand_fact(f: dict[str, Any], kind: str) -> float:
                hay = " ".join([
                    str(f.get("subject_name") or ""),
                    str(f.get("trait_name") or ""),
                    str(f.get("summary") or ""),
                    str(f.get("raw_value") or ""),
                    " ".join(f.get("target_pests") or []),
                    " ".join(f.get("materials") or []),
                    " ".join(str(ev.get("quote") or "") for ev in (f.get("evidence") or []) if isinstance(ev, dict)),
                ])
                ftoks = set(_content_tokens(hay))
                ov = len(q_toks & ftoks) / max(1, len(q_toks)) if q_toks else 0.0
                kind_w = {"quant": 0.6, "pest_tech": 0.55, "origin": 0.5, "tax_sci": 0.45, "other": 0.2}.get(kind, 0.2)
                return round(ov * 3.0 + kind_w + (0.2 if f.get("evidence") else 0.0), 4)

            cands_by_subj: dict[str, list[tuple[float, str, str, dict[str, Any]]]] = {}
            for sk in sorted(reached_subjects):
                ent = ent_by_key.get(sk)
                sname = str((ent or {}).get("ten") or sk)
                subj_items: list[tuple[float, str, str, dict[str, Any]]] = []
                seen_txt_norms: set[str] = set()
                for f in _filter_quarantined_facts(getattr(index, "facts_by_subject", {}).get(sk, [])):
                    if f.get("ocr_temp_suspect") or (f.get("fact_type") == "HuongDanDacTri" and f.get("generic_untargeted")):
                        continue
                    ftxt = f"{f.get('trait_name', '')} {f.get('raw_value', '')} {f.get('summary', '')} {' '.join(f.get('target_pests') or [])} {' '.join(f.get('materials') or [])}"
                    fn = norm_vi_key(ftxt)
                    if fn:
                        seen_txt_norms.add(fn)
                    kd = _classify_kind(ftxt, str(f.get("fact_type") or ""))
                    subj_items.append((_score_cand_fact(f, kd), kd, str(f.get("fact_id") or ""), f))

                # Bổ sung trích dẫn infobox / text_unit quan trọng của chính trang giống/cây đó
                title_candidates = [norm_vi_key(sname)]
                if ent:
                    title_candidates.extend(norm_vi_key(str(al or "")) for al in (ent.get("cach_goi") or []))
                seen_uis: set[int] = set()
                for tn in title_candidates:
                    if not tn:
                        continue
                    for ui in unit_idxs_by_title.get(tn, []):
                        if ui in seen_uis:
                            continue
                        seen_uis.add(ui)
                        u = index.text_units[ui]
                        uid = str(u.get("unit_id") or "")
                        if not uid or u.get("source_quarantined") or uid in q_unit_ids:
                            continue
                        clean_u = str(u.get("clean_text") or "").strip()
                        if not clean_u:
                            continue
                        # Rút trích tối đa 2 đoạn ngắn giàu thông tin (infobox hoặc câu chứa chỉ tiêu/xuất xứ/sâu bệnh)
                        lines = [re.sub(r"\s+", " ", ln).strip() for ln in re.split(r"\n+|(?<=[.!?])\s+", clean_u) if len(ln.strip()) >= 12]
                        for ln_idx, ln in enumerate(lines):
                            kd = _classify_kind(ln)
                            if kd == "other" and u.get("chunk_kind") != "infobox":
                                continue
                            ln_norm = norm_vi_key(ln)
                            if ln_norm in seen_txt_norms:
                                continue
                            seen_txt_norms.add(ln_norm)
                            snippet = ln[:260]
                            syn_fact = {
                                "fact_id": f"unit_rep:{sk}:{uid}:{ln_idx}",
                                "fact_type": "BuocCanhTac",
                                "subject_key": sk,
                                "subject_name": sname,
                                "phase": kd,
                                "summary": snippet,
                                "evidence": [{"unit_id": uid, "page_title": str(u.get("page_title") or sname), "quote": snippet[:180]}],
                            }
                            subj_items.append((_score_cand_fact(syn_fact, kd) - 0.05, kd, syn_fact["fact_id"], syn_fact))
                            if len(subj_items) >= 8:
                                break

                if subj_items:
                    subj_items.sort(key=lambda x: (-x[0], x[2]))
                    cands_by_subj[sk] = subj_items

            if cands_by_subj:
                # Ưu tiên giống/cây có đa dạng bằng chứng và tránh dồn 100% vào cây cha nếu có nhiều giống con
                subj_order = sorted(
                    cands_by_subj.keys(),
                    key=lambda sk: (
                        0 if sk.startswith(("variety:", "giongcay:")) else 1,
                        -cands_by_subj[sk][0][0],
                        -len({it[1] for it in cands_by_subj[sk]}),
                        sk,
                    ),
                )
                # Pass 0: bảo vệ tối thiểu 1 item cho từng khía cạnh bắt buộc (tax_sci, pest_tech, origin, quant)
                required_facets = ("tax_sci", "pest_tech", "origin", "quant")
                picked_scoped: list[dict[str, Any]] = []
                picked_fids: set[str] = set()
                picked_kinds_by_subj: dict[str, set[str]] = {sk: set() for sk in subj_order}
                for req_kd in required_facets:
                    if len(picked_scoped) >= max(limit, 12):
                        break
                    # Ưu tiên lấy tax_sci/pest_tech từ chính nút CayTrong nếu có, sau đó mới tới giống
                    order_for_facet = (
                        sorted(subj_order, key=lambda s: (0 if s.startswith(("crop:", "caytrong:")) else 1, subj_order.index(s)))
                        if req_kd in {"tax_sci", "pest_tech"}
                        else subj_order
                    )
                    found_f = False
                    for sk in order_for_facet:
                        for _sc, kd, fid, fobj in cands_by_subj[sk]:
                            if kd == req_kd and fid not in picked_fids:
                                picked_fids.add(fid)
                                picked_kinds_by_subj[sk].add(kd)
                                picked_scoped.append(fobj)
                                found_f = True
                                break
                        if found_f:
                            break
                eff_limit = max(limit, 12)
                # Pass 1: 1 item đại diện cho mỗi trang/giống phân biệt (phủ >= 6 giống/trang)
                for sk in subj_order:
                    if len(picked_scoped) >= eff_limit:
                        break
                    _sc, kd, fid, fobj = cands_by_subj[sk][0]
                    if fid not in picked_fids:
                        picked_fids.add(fid)
                        picked_kinds_by_subj[sk].add(kd)
                        picked_scoped.append(fobj)
                # Pass 2+: bổ sung loại thông tin khác nhau (danh pháp, xuất xứ, định lượng, kỹ thuật/sâu bệnh)
                while len(picked_scoped) < eff_limit:
                    progressed = False
                    for sk in subj_order:
                        if len(picked_scoped) >= eff_limit:
                            break
                        for _sc, kd, fid, fobj in cands_by_subj[sk]:
                            if fid in picked_fids:
                                continue
                            if kd in picked_kinds_by_subj[sk] and len(picked_kinds_by_subj[sk]) < len({it[1] for it in cands_by_subj[sk]}):
                                continue
                            picked_fids.add(fid)
                            picked_kinds_by_subj[sk].add(kd)
                            picked_scoped.append(fobj)
                            progressed = True
                            break
                    if not progressed:
                        break
                return picked_scoped[:eff_limit]

    if not all_facts:
        return []
    comm_blob_toks: set[str] = set()
    for c in communities:
        comm_blob_toks.update(_content_tokens(f"{c.get('tieu_de', '')} {c.get('tom_tat', '')} {' '.join(c.get('target_entities') or [])}"))
    if q_toks and not is_broad_global and not (q_toks & comm_blob_toks):
        return []

    subj_to_grp = _get_subject_to_crop_groups(index)
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for f in all_facts:
        if f.get("ocr_temp_suspect") or (f.get("fact_type") == "HuongDanDacTri" and f.get("generic_untargeted")):
            continue
        hay = " ".join([
            str(f.get("subject_name") or ""),
            str(f.get("trait_name") or ""),
            str(f.get("summary") or ""),
            str(f.get("phase") or ""),
            " ".join(f.get("target_pests") or []),
            " ".join(f.get("materials") or []),
        ])
        ftoks = set(_content_tokens(hay))
        ov = len(q_toks & ftoks) / max(1, len(q_toks)) if q_toks else 0.0
        has_quant = 1 if (f.get("fact_type") == "QuanSatTinhTrang" and f.get("raw_value")) else 0
        sc = round(ov * 3.0 + has_quant * 0.4 + (0.2 if f.get("evidence") else 0.0), 4)
        if not is_broad_global and q_toks and ov <= 0.0:
            continue
        scored.append((sc, str(f.get("fact_id") or ""), f))

    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))

    by_group: dict[str, list[dict[str, Any]]] = {}
    group_order: list[str] = []
    for _sc, _fid, f in scored[:400]:
        sk = str(f.get("subject_key") or "")
        grp = subj_to_grp.get(sk) or norm_vi_key(str(f.get("subject_name") or sk)) or "chung"
        if grp not in by_group:
            by_group[grp] = []
            group_order.append(grp)
        by_group[grp].append(f)

    picked: list[dict[str, Any]] = []
    seen_subjs: dict[str, int] = {}
    group_pos: dict[str, int] = {grp: 0 for grp in group_order}
    while len(picked) < limit:
        added_any = False
        for grp in group_order:
            items = by_group[grp]
            pos = group_pos[grp]
            while pos < len(items):
                cand = items[pos]
                pos += 1
                sk = str(cand.get("subject_key") or cand.get("fact_id") or "")
                if seen_subjs.get(sk, 0) < 2:
                    seen_subjs[sk] = seen_subjs.get(sk, 0) + 1
                    picked.append(cand)
                    added_any = True
                    break
            group_pos[grp] = pos
            if len(picked) >= limit:
                break
        if not added_any:
            break
    return picked[:limit]


def _build_kg_agronomic_catalog(index: LocalGraphRAGIndex) -> dict[str, Any]:
    """Xây dựng danh mục hình thái cây trồng & từ vựng giống/cây trực tiếp từ đồ thị tri thức."""
    cached = getattr(index, "_agronomic_catalog", None)
    if isinstance(cached, dict):
        return cached

    taxa_children: dict[str, list[str]] = {}
    taxon_ancestors: dict[str, set[str]] = {}
    crop_taxa: dict[str, set[str]] = {}
    crop_groups: dict[str, set[str]] = {}
    crop_varieties: dict[str, set[str]] = {}

    for r in index.relationships:
        rt = r.get("rel_type")
        sl, dl = r.get("src_label"), r.get("dst_label")
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        if rt == "BAO_GOM" and sl == "PhanLoaiSinhHoc" and dl == "PhanLoaiSinhHoc":
            taxa_children.setdefault(sk, []).append(dk)
        elif rt == "THUOC_PHAN_LOAI" and sl in {"CayTrong", "GiongCay", "PhanNhomGiong"} and dl == "PhanLoaiSinhHoc":
            crop_taxa.setdefault(sk, set()).add(dk)
        elif rt == "BAO_GOM" and sl == "NhomCay" and dl in {"CayTrong", "GiongCay"}:
            crop_groups.setdefault(dk, set()).add(norm_vi_key(str(r.get("src_name") or "")))
        elif rt == "BAO_GOM" and sl == "CayTrong" and dl == "GiongCay":
            crop_varieties.setdefault(sk, set()).add(dk)

    # Mở rộng tổ tiên taxon bằng duyệt BFS từ cha -> con
    parent_map: dict[str, list[str]] = {}
    for p, chs in taxa_children.items():
        for ch in chs:
            parent_map.setdefault(ch, []).append(p)
    for tk in {*(parent_map), *(k for s in crop_taxa.values() for k in s)}:
        seen_t: set[str] = set()
        stack = [tk]
        while stack:
            cur = stack.pop()
            if cur in seen_t:
                continue
            seen_t.add(cur)
            for par in parent_map.get(cur, []):
                if par not in seen_t:
                    stack.append(par)
        taxon_ancestors[tk] = seen_t

    _grain_genera = {
        "taxon:chi:oryza", "taxon:chi:zea", "taxon:chi:triticum", "taxon:chi:hordeum",
        "taxon:chi:sorghum", "taxon:chi:setaria", "taxon:chi:eleusine", "taxon:chi:panicum",
        "taxon:chi:echinochloa", "taxon:chi:secale", "taxon:chi:coix",
        "phanloaisinhhoc:oryza", "phanloaisinhhoc:zea", "phanloaisinhhoc:triticum", "phanloaisinhhoc:hordeum",
        "phanloaisinhhoc:sorghum", "phanloaisinhhoc:setaria", "phanloaisinhhoc:eleusine", "phanloaisinhhoc:panicum",
        "phanloaisinhhoc:echinochloa", "phanloaisinhhoc:secale", "phanloaisinhhoc:coix",
    }
    _woody_families = {
        "taxon:ho:rutaceae", "taxon:ho:sapindaceae", "taxon:ho:anacardiaceae", "taxon:ho:moraceae",
        "taxon:ho:myrtaceae", "taxon:ho:clusiaceae", "taxon:ho:lauraceae", "taxon:ho:rosaceae",
        "taxon:ho:rubiaceae", "taxon:ho:theaceae", "taxon:ho:arecaceae", "taxon:ho:oxalicaceae",
        "phanloaisinhhoc:rutaceae", "phanloaisinhhoc:sapindaceae", "phanloaisinhhoc:anacardiaceae", "phanloaisinhhoc:moraceae",
        "phanloaisinhhoc:myrtaceae", "phanloaisinhhoc:clusiaceae", "phanloaisinhhoc:lauraceae", "phanloaisinhhoc:rosaceae",
        "phanloaisinhhoc:rubiaceae", "phanloaisinhhoc:theaceae", "phanloaisinhhoc:arecaceae", "phanloaisinhhoc:oxalicaceae",
    }
    _tuber_species = {
        "taxon:loai:solanum_tuberosum", "taxon:loai:ipomoea_batatas",
        "taxon:loai:manihot_esculenta", "taxon:chi:dioscorea", "taxon:chi:manihot",
        "phanloaisinhhoc:solanum_tuberosum", "phanloaisinhhoc:ipomoea_batatas",
        "phanloaisinhhoc:manihot_esculenta", "phanloaisinhhoc:dioscorea", "phanloaisinhhoc:manihot",
    }
    _monocot_fruit_taxa = {
        "taxon:ho:musaceae", "taxon:chi:musa",
        "taxon:ho:bromeliaceae", "taxon:chi:ananas",
        "phanloaisinhhoc:musaceae", "phanloaisinhhoc:musa",
        "phanloaisinhhoc:bromeliaceae", "phanloaisinhhoc:ananas",
    }

    entity_growth_forms: dict[str, set[str]] = {}
    known_crop_surfaces: set[str] = set()
    known_variety_surfaces: set[str] = set()
    known_taxon_surfaces: set[str] = set()
    ent_by_key = {str(e.get("entity_key") or ""): e for e in index.entities}

    def _infer_forms(ekey: str, ten: str) -> set[str]:
        forms: set[str] = set()
        tn = norm_vi_key(ten)
        tset: set[str] = set()
        for tk in crop_taxa.get(ekey, set()):
            tset |= taxon_ancestors.get(tk, {tk})
        grps = crop_groups.get(ekey, set())
        if (tset & _grain_genera) or "taxon:loai:fagopyrum_esculentum" in tset or "phanloaisinhhoc:fagopyrum_esculentum" in tset:
            forms.add("annual_graminoid")
        if ("taxon:ho:fabaceae" in tset or "phanloaisinhhoc:fabaceae" in tset) and "bình linh" not in tn:
            forms.add("herb_legume")
        if (tset & _tuber_species) or re.search(r"\b(?:khoai tây|khoai lang|khoai mỡ|sắn)\b", tn):
            forms.add("root_tuber")
        if (tset & _monocot_fruit_taxa) or re.search(r"\b(?:chuối|dứa|khóm)\b", tn):
            forms.add("herbaceous_monocot_fruit")
        if (
            (
                (tset & _woody_families)
                or "cay an qua" in grps
                or "cay cong nghiep lau nam" in grps
                or "cay go" in grps
                or "taxon:chi:durio" in tset
                or "taxon:chi:theobroma" in tset
                or "taxon:chi:hevea" in tset
                or "phanloaisinhhoc:durio" in tset
                or "phanloaisinhhoc:theobroma" in tset
                or "phanloaisinhhoc:hevea" in tset
            )
            and "chuối" not in tn
            and "dứa" not in tn
            and "khóm" not in tn
        ):
            forms.add("perennial_woody")
        return forms

    for e in index.entities:
        ek = str(e.get("entity_key") or "")
        lbl = str(e.get("label") or "")
        ten = str(e.get("ten") or "")
        if lbl in {"CayTrong", "NhomCay", "PhanNhomGiong"}:
            for s in (ten, *(e.get("cach_goi") or [])):
                sn = norm_vi_key(str(s or ""))
                if len(sn) >= 2:
                    known_crop_surfaces.add(sn)
        elif lbl == "GiongCay":
            for s in (ten, *(e.get("cach_goi") or [])):
                sn = norm_vi_key(str(s or ""))
                if len(sn) >= 2:
                    known_variety_surfaces.add(sn)
        elif lbl == "PhanLoaiSinhHoc" and ek not in _MEGA_PLANTAE_KEYS:
            for s in (ten, *(e.get("cach_goi") or [])):
                sn = norm_vi_key(str(s or ""))
                if len(sn) >= 2:
                    known_taxon_surfaces.add(sn)
        if lbl == "CayTrong":
            gf = _infer_forms(ek, ten)
            if gf:
                for s in (ten, *(e.get("cach_goi") or [])):
                    sn = norm_vi_key(str(s or ""))
                    if len(sn) >= 2:
                        entity_growth_forms.setdefault(sn, set()).update(gf)
                for vk in crop_varieties.get(ek, set()):
                    ve = ent_by_key.get(vk)
                    if ve:
                        for vs in (ve.get("ten", ""), *(ve.get("cach_goi") or [])):
                            vsn = norm_vi_key(str(vs or ""))
                            if len(vsn) >= 2:
                                entity_growth_forms.setdefault(vsn, set()).update(gf)

    sorted_surfaces = sorted(entity_growth_forms.keys(), key=len, reverse=True)
    catalog = {
        "entity_growth_forms": entity_growth_forms,
        "sorted_surfaces": sorted_surfaces,
        "known_crop_surfaces": known_crop_surfaces,
        "known_variety_surfaces": known_variety_surfaces,
        "known_taxon_surfaces": known_taxon_surfaces,
    }
    index._agronomic_catalog = catalog  # type: ignore[attr-defined]
    return catalog


class WikiCropGraphRAG:
    """Bộ truy vấn hợp nhất cho Local Index (`data/graphrag_index`) và Neo4j 5."""

    def __init__(
        self,
        *,
        local_index: LocalGraphRAGIndex | None = None,
        neo4j_driver: Any = None,
        neo4j_database: str | None = None,
        embed_query_fn: Callable[[str], list[float]] | None = None,
        transport: ExtractorPort | None = None,
        model_name: str | None = None,
        premise_verifier: Any = None,
        min_cosine: float | None = None,
    ) -> None:
        if local_index is None and neo4j_driver is None:
            raise ValueError("Cần cung cấp `local_index` hoặc `neo4j_driver`.")
        self.local_index = local_index
        self.neo4j_driver = neo4j_driver
        self.neo4j_database = neo4j_database or settings.neo4j_database
        self.transport: ExtractorPort = transport or AgyTransport()
        self.model_name = model_name or settings.agy_model_pass1
        self.premise_verifier = premise_verifier
        self.min_cosine = min_cosine
        self._neo4j_kg_catalog: dict[str, Any] | None = None
        self._neo4j_crop_group_cache: list[dict[str, Any]] | None = None
        self.unified_engine: Any = None

        if embed_query_fn is not None:
            self.embed_query_fn = embed_query_fn
            m_backend, _, _ = resolve_manifest_embedding_config(
                local_index.manifest if local_index is not None else None
            )
            self._backend_name = m_backend or settings.embedding_backend
        elif local_index is not None:
            eb, em, ed = resolve_manifest_embedding_config(
                local_index.manifest,
                default_backend="hash",
                default_model=settings.embedding_model,
                default_dim=settings.embedding_dim,
            )
            fn, used = build_query_embedder(eb, em, ed)
            self.embed_query_fn = fn
            self._backend_name = used
        else:
            eb, em, ed = settings.embedding_backend, settings.embedding_model, settings.embedding_dim
            try:
                with self.neo4j_driver.session(database=self.neo4j_database) as sess:
                    row = sess.run(
                        """
                        MATCH (r:PhienChay)
                        RETURN r.embedding_backend AS b, r.embedding_model AS m, r.embedding_dim AS d
                        ORDER BY coalesce(r.loaded_at, 0) DESC
                        LIMIT 1
                        """
                    ).single()
                    if row:
                        eb = row.get("b") or eb
                        em = row.get("m") or em
                        ed = int(row.get("d") or ed)
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                print(f"[CẢNH BÁO] Không đọc được metadata :PhienChay từ Neo4j ({exc}); dùng cấu hình mặc định.", file=sys.stderr)
            fn, used = build_query_embedder(eb, em, ed)
            self.embed_query_fn = fn
            self._backend_name = used

        if local_index is not None and (
            getattr(local_index, "text_units", None)
            or getattr(local_index, "facts", None)
            or getattr(local_index, "entities", None)
        ):
            try:
                from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

                if hasattr(UnifiedRetrievalEngine, "from_local_index"):
                    self.unified_engine = UnifiedRetrievalEngine.from_local_index(
                        local_index,
                        embed_query_fn=self.embed_query_fn,
                    )
            except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as exc:
                _LOGGER.debug("UnifiedRetrievalEngine.from_local_index skipped: %s", exc)
                self.unified_engine = None

    def _get_neo4j_crop_group_anchors(self, sess: Any) -> list[dict[str, Any]]:
        """Nạp & cache toàn bộ nút :CayTrong và :NhomCay để không bao giờ bị Lucene limit đẩy rớt khi phân loại global intent."""
        if self._neo4j_crop_group_cache is not None:
            return self._neo4j_crop_group_cache
        try:
            rows = sess.run(
                """
                MATCH (n)
                WHERE (n:CayTrong OR n:NhomCay)
                  AND coalesce(n.source_quarantined, false) = false
                RETURN labels(n) AS nhan,
                       coalesce(n.crop_key, n.key) AS entity_key,
                       n.ten AS ten_chinh,
                       coalesce(n.cach_goi, []) AS cach_goi
                """
            ).data()
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
            return []
        self._neo4j_crop_group_cache = list(rows or [])
        return self._neo4j_crop_group_cache

    def _get_neo4j_kg_catalog(self, sess: Any) -> dict[str, Any]:
        """Nạp & cache danh mục bề mặt cây/giống/taxon từ Neo4j để bật catalog OOD guards."""
        if isinstance(self._neo4j_kg_catalog, dict):
            return self._neo4j_kg_catalog
        crop_surfaces: set[str] = set()
        variety_surfaces: set[str] = set()
        taxon_surfaces: set[str] = set()
        try:
            rows = sess.run(
                """
                MATCH (n)
                WHERE n:CayTrong OR n:GiongCay OR n:PhanNhomGiong OR n:PhanLoaiSinhHoc
                RETURN labels(n) AS labels,
                       coalesce(n.ten, '') AS ten,
                       coalesce(n.cach_goi, []) + coalesce(n.aliases, []) AS aliases
                """
            ).data()
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
            return {}
        if not rows:
            return {}
        for r in rows:
            lbls = set(r.get("labels") or [])
            names = [str(r.get("ten") or ""), *(str(a or "") for a in (r.get("aliases") or []))]
            for nm in names:
                nn = norm_vi_key(nm)
                if not nn:
                    continue
                if "CayTrong" in lbls:
                    crop_surfaces.add(nn)
                elif lbls & {"GiongCay", "PhanNhomGiong"}:
                    variety_surfaces.add(nn)
                elif "PhanLoaiSinhHoc" in lbls:
                    taxon_surfaces.add(nn)
        catalog = {
            "known_crop_surfaces": crop_surfaces,
            "known_variety_surfaces": variety_surfaces,
            "known_taxon_surfaces": taxon_surfaces,
        }
        self._neo4j_kg_catalog = catalog
        return catalog

    @staticmethod
    def _resolve_multi_intents(
        query: str,
        *,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> list[str]:
        """Trả về danh sách intent kích hoạt (đã sắp xếp tất định, bao gồm cặp intent bổ sung nếu có)."""
        raw_intents = sorted(classify_query_intents_semantic(query, embed_fn=embed_fn))
        if len(raw_intents) >= 2:
            active: list[str] = [raw_intents[0]]
            for cand in raw_intents[1:]:
                if cand not in active and is_complementary_intent_pair(raw_intents[0], cand):
                    active.append(cand)
            return active
        return raw_intents

    def _get_unified_engine(self) -> Any:
        """Lazily build UnifiedRetrievalEngine from local_index when available and non-empty."""
        if self.unified_engine is not None:
            if getattr(self.unified_engine, "embed_query_fn", None) is None and self.embed_query_fn is not None:
                self.unified_engine.embed_query_fn = self.embed_query_fn
            return self.unified_engine
        if self.local_index is not None and (
            getattr(self.local_index, "text_units", None)
            or getattr(self.local_index, "facts", None)
            or getattr(self.local_index, "entities", None)
        ):
            try:
                from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

                if hasattr(UnifiedRetrievalEngine, "from_local_index"):
                    self.unified_engine = UnifiedRetrievalEngine.from_local_index(
                        self.local_index,
                        embed_query_fn=self.embed_query_fn,
                    )
            except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as exc:
                _LOGGER.debug("Lazy UnifiedRetrievalEngine init skipped: %s", exc)
                self.unified_engine = None
        return self.unified_engine

    def _apply_unified_rerank(
        self,
        query: str,
        units: list[dict[str, Any]],
        facts: list[dict[str, Any]],
        *,
        entities: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Rerank retrieved text units and facts via UnifiedRetrievalEngine safely."""
        if not units and not facts:
            return units, facts
        engine = self._get_unified_engine()
        res: Any = None
        if engine is not None and hasattr(engine, "score_and_rerank_candidates"):
            try:
                res = engine.score_and_rerank_candidates(
                    query,
                    list(units),
                    list(facts),
                    top_k_units=len(units),
                    top_k_facts=len(facts),
                )
            except (ImportError, TypeError, ValueError, AttributeError, KeyError, RuntimeError) as exc:
                _LOGGER.debug("engine.score_and_rerank_candidates skipped: %s", exc)
                return units, facts
        else:
            try:
                from wikicrop_kg.retrieval.engine import score_and_rerank_candidates
            except ImportError:
                return units, facts
            try:
                sig = inspect.signature(score_and_rerank_candidates)
                kwargs: dict[str, Any] = {}
                if "entities" in sig.parameters and entities is not None:
                    kwargs["entities"] = entities
                if "top_k_units" in sig.parameters:
                    kwargs["top_k_units"] = len(units)
                if "top_k_facts" in sig.parameters:
                    kwargs["top_k_facts"] = len(facts)
                res = score_and_rerank_candidates(query, list(units), list(facts), **kwargs)
            except (ImportError, TypeError, ValueError, AttributeError, KeyError, RuntimeError) as exc:
                _LOGGER.debug("score_and_rerank_candidates skipped: %s", exc)
                return units, facts

        if isinstance(res, tuple) and len(res) >= 2:
            r_units, r_facts = res[0], res[1]
            return (
                list(r_units) if isinstance(r_units, list) else units,
                list(r_facts) if isinstance(r_facts, list) else facts,
            )
        if isinstance(res, dict):
            r_units = res.get("text_units") if "text_units" in res else res.get("units", units)
            r_facts = res.get("facts", facts)
            return (
                list(r_units) if isinstance(r_units, list) else units,
                list(r_facts) if isinstance(r_facts, list) else facts,
            )
        return units, facts

    def _semantic_embed_fn(self) -> Callable[[str], list[float]] | None:
        """Return live dense E5 embedder for semantic_router; return None for hash/mock backends."""
        if str(getattr(self, "_backend_name", "") or "").lower().startswith("transformers"):
            return self.embed_query_fn
        return None

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        prelinked_entities: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Truy xuất ngữ cảnh Local/Global từ LocalGraphRAGIndex hoặc Neo4j 5."""
        sem_embed_fn = self._semantic_embed_fn()
        resolved_mode: Literal["local", "global", "hybrid"] = (
            classify_query_mode(query, embed_fn=sem_embed_fn) if mode == "auto" else mode  # type: ignore[assignment]
        )
        active_intents = self._resolve_multi_intents(query, embed_fn=sem_embed_fn)
        q_vec = self.embed_query_fn(query)

        if self.local_index is not None:
            if resolved_mode in {"local", "hybrid"}:
                base_k_ents = max(top_k, 8)
                base_k_units = max(top_k, 8)
                local_res = self.local_index.search_local(
                    query, q_vec, top_k_units=base_k_units, top_k_entities=base_k_ents
                )
                clauses = _decompose_query_clauses(query)
                ent_lists: list[list[dict[str, Any]]] = [list(local_res.get("entities") or [])]
                raw_facts_pool: dict[str, dict[str, Any]] = {
                    str(f.get("fact_id") or ""): f
                    for f in _filter_quarantined_facts(local_res.get("facts") or [])
                    if f.get("fact_id")
                }
                raw_rels_pool: dict[tuple[str, str, str], dict[str, Any]] = {
                    (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or "")): r
                    for r in (local_res.get("relationships") or [])
                    if is_safe_rel(r)
                }
                q_unit_ids = _get_quarantined_unit_ids(self.local_index)
                raw_units_pool: dict[str, dict[str, Any]] = {
                    str(u.get("unit_id") or ""): u
                    for u in (local_res.get("text_units") or [])
                    if u.get("unit_id") and not u.get("source_quarantined") and is_safe_text_unit(u) and str(u.get("unit_id")) not in q_unit_ids
                }

                # Phân rã truy vấn đa thực thể: chỉ chạy thêm search_local cho vế có thực thể chưa khớp ở lượt đầu
                if len(clauses) >= 2:
                    base_exact_toks: set[str] = set()
                    for be in local_res.get("entities") or []:
                        if be.get("exact_match"):
                            base_exact_toks.update(_content_tokens(str(be.get("ten") or "")))
                    sub_k_ents = max(4, top_k)
                    sub_k_units = max(4, top_k)
                    sub_calls = 0
                    for sub_q in clauses:
                        sub_toks = set(_content_tokens(sub_q)) - _SCAFFOLD_CLAUSE_TOKS
                        if not sub_toks or (sub_toks <= base_exact_toks):
                            continue
                        if hasattr(self.local_index, "_token_to_entity_idxs") and not any(
                            self.local_index._token_to_entity_idxs.get(t) for t in sub_toks
                        ):
                            continue
                        sub_calls += 1
                        if sub_calls > 3:
                            break
                        sub_res = self.local_index.search_local(
                            sub_q, q_vec, top_k_units=sub_k_units, top_k_entities=sub_k_ents
                        )
                        sub_ents = [
                            se for se in (sub_res.get("entities") or [])
                            if bool(se.get("exact_match")) or float(se.get("match_score", se.get("score", 0.0)) or 0.0) >= 1.5
                        ]
                        ent_lists.append(sub_ents)
                        for f in _filter_quarantined_facts(sub_res.get("facts") or []):
                            fid = str(f.get("fact_id") or "")
                            if fid and fid not in raw_facts_pool:
                                raw_facts_pool[fid] = f
                        for r in (sub_res.get("relationships") or []):
                            if not is_safe_rel(r):
                                continue
                            sig = (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                            if sig not in raw_rels_pool:
                                raw_rels_pool[sig] = r
                        for u in (sub_res.get("text_units") or []):
                            uid = str(u.get("unit_id") or "")
                            if uid and not u.get("source_quarantined") and is_safe_text_unit(u) and uid not in q_unit_ids:
                                prev_u = raw_units_pool.get(uid)
                                if prev_u is None or float(u.get("score", 0.0) or 0.0) > float(prev_u.get("score", 0.0) or 0.0):
                                    raw_units_pool[uid] = u

                merged_entities = _merge_entities_preserve_best(
                    ent_lists, limit=max(top_k, 8)
                )
                if prelinked_entities:
                    _ent_by_key_pre = {
                        str(e.get("entity_key") or ""): e
                        for e in merged_entities
                        if e.get("entity_key")
                    }
                    _idx_ent_map = getattr(self.local_index, "_entity_by_key", {}) or {}
                    _idx_fbs = getattr(self.local_index, "facts_by_subject", {}) or {}
                    _idx_fbc = getattr(self.local_index, "facts_by_concept", {}) or {}
                    _idx_rbk = getattr(self.local_index, "rels_by_key", {}) or {}
                    _uid_map_pre = _get_unit_idx_by_id(self.local_index)
                    for _pe in prelinked_entities:
                        _pek = str(_pe.get("entity_key") or "").strip()
                        if not _pek:
                            continue
                        if _pek in _ent_by_key_pre:
                            _existing_pre = _ent_by_key_pre[_pek]
                            _existing_pre["exact_match"] = True
                            _existing_pre["_prelinked"] = True
                            _existing_pre["match_score"] = max(
                                float(_existing_pre.get("match_score", 0.0) or 0.0),
                                float(_pe.get("score", 0.0) or 0.0),
                                float(_pe.get("match_score", 8.0) or 8.0),
                            )
                            continue
                        _base_pe = _idx_ent_map.get(_pek) or _pe
                        _new_pre = {
                            **_base_pe,
                            "entity_key": _pek,
                            "exact_match": True,
                            "match_score": max(float(_pe.get("score", 0.0) or 0.0), float(_pe.get("match_score", 8.0) or 8.0)),
                            "_prelinked": True,
                        }
                        _ent_by_key_pre[_pek] = _new_pre
                        merged_entities.append(_new_pre)
                        for _pf in _filter_quarantined_facts([*_idx_fbs.get(_pek, ()), *_idx_fbc.get(_pek, ())]):
                            _pfid = str(_pf.get("fact_id") or "")
                            if _pfid and _pfid not in raw_facts_pool:
                                raw_facts_pool[_pfid] = _pf
                            for _puid in (_pf.get("source_unit_ids") or ([_pf["source_id"]] if _pf.get("source_id") else [])):
                                _pui = _uid_map_pre.get(str(_puid))
                                if _pui is not None and str(_puid) not in raw_units_pool and str(_puid) not in q_unit_ids:
                                    _pu_row = self.local_index.text_units[_pui]
                                    if not _pu_row.get("source_quarantined"):
                                        raw_units_pool[str(_puid)] = {**_pu_row, "score": max(float(_pu_row.get("score", 0.0) or 0.0), 0.75)}
                        for _pr in _idx_rbk.get(_pek, ()):
                            _psig = (str(_pr.get("src_key") or ""), str(_pr.get("rel_type") or ""), str(_pr.get("dst_key") or ""))
                            if _psig not in raw_rels_pool:
                                raw_rels_pool[_psig] = _pr
                _gen_sg_keys = getattr(self.local_index, "_generic_metadata_subgroup_keys", set())
                merged_entities = _filter_compound_noise_entities(query, merged_entities)
                merged_entities = post_filter_linked_entities(merged_entities, query)
                distinct_anchors = _select_distinct_query_anchors(query, merged_entities, _gen_sg_keys)
                # Đảm bảo mọi anchor phân biệt đều nằm trong top_entities và loại thực thể chung chung khi đã có neo thực vật cụ thể
                if _has_specific_plant_anchor(distinct_anchors, _gen_sg_keys):
                    merged_entities = [
                        e for e in merged_entities
                        if norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")) not in _GENERIC_DOMAIN_NOISE_NAMES
                    ]
                if len(distinct_anchors) >= 2:
                    anchor_kset = {str(a.get("entity_key") or "") for a in distinct_anchors}
                    rest_ents = [e for e in merged_entities if str(e.get("entity_key") or "") not in anchor_kset]
                    merged_entities = [*distinct_anchors, *rest_ents][:max(top_k, len(distinct_anchors))]
                else:
                    merged_entities = merged_entities[:top_k]

                # Mở rộng bắc cầu 1-2 hop có kiểm soát qua các cạnh trọng yếu
                expanded_rels, expanded_facts, expanded_units, bridge_keys, guide_title_norms = _expand_local_bridge_context(
                    self.local_index,
                    query,
                    q_vec,
                    distinct_anchors,
                    list(raw_rels_pool.values()),
                    list(raw_facts_pool.values()),
                    list(raw_units_pool.values()),
                    top_k=top_k,
                )

                # Xếp hạng & lọc facts (tuyệt đối không để source_quarantined lọt qua)
                safe_facts = _filter_quarantined_facts(expanded_facts)
                focus_crop_keys = {
                    str(a.get("entity_key") or "")
                    for a in distinct_anchors
                    if a.get("entity_key") and str(a.get("entity_key")).startswith(("crop:", "variety:", "caytrong:", "giongcay:", "sanphamvattu:", "hoatchatduongchat:"))
                } | {bk for bk in bridge_keys if bk.startswith(("crop:", "variety:", "caytrong:", "giongcay:"))}
                for a_p in distinct_anchors:
                    ak_p = str(a_p.get("entity_key") or "")
                    if ak_p.startswith(("variety:", "giongcay:")):
                        focus_crop_keys.update(_get_parent_crops_for_variety(self.local_index, ak_p))
                _local_plant_focus = {
                    str(a.get("entity_key") or "")
                    for a in distinct_anchors
                    if a.get("entity_key") and str(a.get("entity_key")).startswith(("crop:", "variety:", "caytrong:", "giongcay:"))
                }
                _q_norm_sc_loc = norm_vi_key(query)
                _is_list_or_cross_loc = any(
                    k in _q_norm_sc_loc
                    for k in (
                        "luân canh", "xen canh", "cùng họ", "cùng chi",
                        "cùng nguồn gốc", "cùng xuất xứ", "kế nhiệm",
                        "thay thế", "đối chứng", "giống nào", "những giống", "các giống", "liệt kê",
                    )
                )
                _local_scope_to_focus = (
                    bool(_local_plant_focus)
                    and not _is_list_or_cross_loc
                    and not any(str(k).startswith(("sanphamvattu:", "hoatchatduongchat:")) for k in focus_crop_keys)
                )
                ranked_facts = score_and_filter_facts(
                    query,
                    safe_facts,
                    merged_entities,
                    expanded_units,
                    top_k_facts=max(24, top_k * 3),
                    focus_subj_keys=focus_crop_keys if focus_crop_keys else None,
                    scope_to_focus=_local_scope_to_focus,
                )
                ranked_facts = _filter_quarantined_facts(ranked_facts)

                # Xác định buckets thực thể/trang chính để phân bổ slot cân bằng
                primary_subject_buckets: list[tuple[str, str]] = []
                seen_bkeys: set[str] = set()
                anchor_parent_crops: set[str] = set()
                for a in distinct_anchors:
                    ak = str(a.get("entity_key") or "")
                    if ak.startswith(("variety:", "giongcay:")):
                        anchor_parent_crops.update(_get_parent_crops_for_variety(self.local_index, ak))
                    alabels = _entity_labels(a)
                    if ak and ak not in seen_bkeys and any(
                        lbl in {"CayTrong", "GiongCay", "PhanNhomGiong", "SanPhamVatTu", "HoatChatDuongChat", "SauBenh", "DiaDanh", "TacGiaDonVi"}
                        for lbl in alabels
                    ):
                        # Nếu câu hỏi chỉ có 1 cây + sâu bệnh/vật tư, tránh để SauBenh kéo lệch fact cây chính
                        if len(distinct_anchors) == 2 and any(lbl in {"CayTrong", "GiongCay"} for lbl in _entity_labels(distinct_anchors[0])) and any(
                            lbl in {"SauBenh", "SanPhamVatTu"} for lbl in alabels
                        ):
                            continue
                        seen_bkeys.add(ak)
                        primary_subject_buckets.append((ak, norm_vi_key(str(a.get("ten") or a.get("ten_chinh") or ""))))
                has_bridge_hub_anchor = any(
                    str(a.get("entity_key") or "").startswith((*_GROUP_KEY_PREFIXES, *_SUBGROUP_KEY_PREFIXES, *_AUTHOR_KEY_PREFIXES, "sanphamvattu:", "hoatchatduongchat:", *_TAXON_KEY_PREFIXES))
                    for a in distinct_anchors
                )
                luan_canh_bridge_keys = {
                    k
                    for r in expanded_rels
                    if r.get("rel_type") in {"LUAN_CANH_VOI", "XEN_CANH_VOI"}
                    for k in (str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
                    if k
                }
                for bk in sorted(bridge_keys):
                    is_valid_bridge = (
                        bk in anchor_parent_crops
                        or len(distinct_anchors) >= 2
                        or has_bridge_hub_anchor
                        or bk in luan_canh_bridge_keys
                    )
                    if not is_valid_bridge:
                        continue
                    bent = self.local_index._entity_by_key.get(bk) if hasattr(self.local_index, "_entity_by_key") else None
                    if bent and bk not in seen_bkeys and str(bent.get("label") or "") in {"CayTrong", "GiongCay", "SanPhamVatTu", "HoatChatDuongChat"}:
                        seen_bkeys.add(bk)
                        primary_subject_buckets.append((bk, norm_vi_key(str(bent.get("ten") or ""))))

                if len(primary_subject_buckets) >= 2:
                    final_facts = _balance_facts_across_buckets(
                        ranked_facts, primary_subject_buckets, top_k_facts=20
                    )
                    # Preserve top HuongDanDacTri recommendations returned by score_and_filter_facts
                    # when round-robin balancing trims 24 -> 20 slots on multi-hop variety+crop queries.
                    q_norm_bal = norm_vi_key(query)
                    if any(
                        k in q_norm_bal
                        for k in ("thuốc", "bvtv", "hoạt chất", "phòng trừ", "đặc trị", "phun")
                    ):
                        present_fids_bal = {str(f.get("fact_id") or "") for f in final_facts if f.get("fact_id")}
                        existing_pest_bal = sum(1 for f in final_facts if f.get("fact_type") == "HuongDanDacTri")
                        need_pest_bal = max(0, 2 - existing_pest_bal)
                        if need_pest_bal > 0:
                            pest_cands_bal = [
                                f for f in ranked_facts
                                if f.get("fact_type") == "HuongDanDacTri"
                                and str(f.get("fact_id") or "") not in present_fids_bal
                            ]
                            pest_cands_bal.sort(
                                key=lambda f_o: (
                                    0
                                    if (
                                        f_o.get("product_keys")
                                        or any(any(ch.isdigit() for ch in str(m)) for m in (f_o.get("materials") or []))
                                    )
                                    else 1,
                                )
                            )
                            for p_f in pest_cands_bal[:need_pest_bal]:
                                if len(final_facts) < 20:
                                    final_facts.append(p_f)
                                    continue
                                for idx_rep in range(len(final_facts) - 1, -1, -1):
                                    if final_facts[idx_rep].get("fact_type") != "HuongDanDacTri":
                                        final_facts[idx_rep] = p_f
                                        break
                else:
                    final_facts = ranked_facts[:20]

                # Cân bằng text_units giữa các trang thực thể trực tiếp và trang cầu nối/hướng dẫn canh tác
                direct_title_norms = [
                    norm_vi_key(str(a.get("ten") or a.get("ten_chinh") or ""))
                    for a in distinct_anchors
                    if any(lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lbl in _entity_labels(a))
                ]
                bridge_title_norms: list[str] = []
                if hasattr(self.local_index, "_entity_by_key"):
                    for bk in sorted(bridge_keys):
                        bent = self.local_index._entity_by_key.get(bk)
                        if bent and str(bent.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                            bn = norm_vi_key(str(bent.get("ten") or ""))
                            if bn and bn not in direct_title_norms and bn not in bridge_title_norms:
                                bridge_title_norms.append(bn)
                for gtn in guide_title_norms:
                    if gtn and gtn not in direct_title_norms and gtn not in bridge_title_norms:
                        bridge_title_norms.append(gtn)
                eff_top_k_units = max(top_k, 12) if (bridge_keys or guide_title_norms) else top_k
                final_units = _balance_units_across_pages(
                    expanded_units, direct_title_norms, bridge_title_norms, top_k_units=eff_top_k_units
                )

                # Xếp hạng quan hệ (giữ _parent_crops_by_variety nếu có)
                parent_map = getattr(self.local_index, "_parent_crops_by_variety", None)
                final_rels = score_and_sort_relationships(
                    query,
                    expanded_rels,
                    merged_entities,
                    top_k_rels=None,
                    parent_crops_by_variety=parent_map,
                )

                # v7 fail-closed: khi câu hỏi khớp CHÍNH XÁC một thực thể cây/giống dạng mention_only / stub_empty
                # (không có trang riêng, 0 fact) và KHÔNG có thực thể cây/giống exact_match nào ở trạng thái full,
                # loại bỏ toàn bộ láng giềng/fact/đoạn văn lạc do trùng một phần token (vd "vú sữa" -> "Mận Trắng Sữa").
                _stub_domain_lbls = {"CayTrong", "GiongCay", "PhanNhomGiong"}
                _exact_domain_ents = [
                    e
                    for e in merged_entities
                    if bool(e.get("exact_match")) and any(lbl in _stub_domain_lbls for lbl in _entity_labels(e))
                ]
                _has_exact_full_domain = any(
                    str(e.get("coverage_status") or "").strip() == "full"
                    or bool(e.get("has_dedicated_page", False))
                    or (isinstance(e.get("fact_count"), int) and int(e["fact_count"]) > 0)
                    for e in _exact_domain_ents
                )
                _exact_stub_ents = [
                    e
                    for e in _exact_domain_ents
                    if str(e.get("coverage_status") or "").strip() in {"mention_only", "stub_empty"}
                ]
                _catalog_preview = _build_kg_agronomic_catalog(self.local_index)
                _stub_is_ood_partial = bool(
                    _exact_stub_ents
                    and not _has_exact_full_domain
                    and self._stub_is_partial_match_of_ood_plant(query, _exact_stub_ents, {"_kg_catalog": _catalog_preview})
                )
                if _exact_stub_ents and not _has_exact_full_domain and not _stub_is_ood_partial:
                    _stub_keys = {str(e.get("entity_key") or "") for e in _exact_stub_ents if e.get("entity_key")}
                    _stub_norms = {
                        norm_vi_key(str(nm or ""))
                        for e in _exact_stub_ents
                        for nm in [e.get("ten"), e.get("ten_chinh"), *(e.get("cach_goi") or [])]
                        if norm_vi_key(str(nm or ""))
                    }
                    merged_entities = list(_exact_stub_ents)
                    final_facts = [
                        f for f in final_facts if str(f.get("subject_key") or "") in _stub_keys
                    ]
                    final_rels = [
                        r
                        for r in final_rels
                        if not r.get("inferred_page_context")
                        and not r.get("source_quarantined")
                        and (
                            str(r.get("src_key") or "") in _stub_keys
                            or str(r.get("dst_key") or "") in _stub_keys
                        )
                    ]
                    final_units = [
                        u
                        for u in final_units
                        if norm_vi_key(str(u.get("page_title") or u.get("trang_nguon") or ""))
                        not in {"main page", "trang chinh", "trang chu"}
                        and str(u.get("page_type") or "").lower() != "main_page"
                        and not u.get("source_quarantined")
                        and not u.get("exclude_from_retrieval")
                        and not u.get("is_reference_section")
                        and any(
                            sn
                            and re.search(
                                rf"(?<!\w){re.escape(sn)}(?!\w)",
                                norm_vi_key(
                                    f"{u.get('page_title') or u.get('trang_nguon') or ''} "
                                    f"{u.get('clean_text') or u.get('noi_dung') or ''}"
                                ),
                            )
                            for sn in _stub_norms
                        )
                    ]
                    # Do NOT fall through to global community search when the query matched an exact mention_only/stub_empty entity
                    resolved_mode = "local"

                final_units, final_facts = self._apply_unified_rerank(
                    query,
                    final_units,
                    final_facts,
                    entities=merged_entities,
                )
                final_facts = _filter_quarantined_facts(final_facts)

                local_res = {
                    "entities": merged_entities,
                    "text_units": final_units,
                    "facts": final_facts,
                    "relationships": final_rels,
                }
            else:
                local_res = {"entities": [], "text_units": [], "facts": [], "relationships": []}

            global_analytics_out: dict[str, Any] | None = None
            _ga_ents = local_res.get("entities") or []
            _ga_ents_for_intent = list(_ga_ents)
            if not _ga_ents_for_intent and self.local_index is not None:
                _qn_ga = norm_vi_key(query)
                _qm_ga = mask_vi_compound_homonyms(_qn_ga)
                _ga_anchor_lbls = {
                    "CayTrong", "GiongCay", "PhanNhomGiong", "NhomCay",
                    "SauBenh", "HoatChatDuongChat", "SanPhamVatTu",
                    "DiaDanh", "TacGiaDonVi", "PhanLoaiSinhHoc",
                }
                _seen_ga_ek: set[str] = set()
                for _le_ga in getattr(self.local_index, "entities", None) or ():
                    _ek_ga = str(_le_ga.get("entity_key") or "").strip()
                    _lbl_ga = str(_le_ga.get("sub_label") or _le_ga.get("label") or "").strip()
                    if not _ek_ga or _ek_ga in _seen_ga_ek or _lbl_ga not in _ga_anchor_lbls:
                        continue
                    for _sf_raw in [str(_le_ga.get("ten") or ""), *(str(a) for a in (_le_ga.get("cach_goi") or _le_ga.get("aliases") or []))]:
                        _sf_n = norm_vi_key(_sf_raw)
                        if len(_sf_n) < 2:
                            continue
                        _hay_ga = _qm_ga if " " not in _sf_n else _qn_ga
                        if re.search(rf"(?<!\w){re.escape(_sf_n)}(?!\w)", _hay_ga):
                            _seen_ga_ek.add(_ek_ga)
                            _ga_ents_for_intent.append({**_le_ga, "exact_match": True, "match_score": 1.0})
                            break
                _ga_ents_for_intent = post_filter_linked_entities(_ga_ents_for_intent, query)
            if _ga_ents_for_intent:
                _qn_ga_sup = norm_vi_key(query)
                _ga_ents_for_intent = [
                    _e_ga for _e_ga in _ga_ents_for_intent
                    if not (
                        ("PhanNhomGiong" in _entity_labels(_e_ga) or str(_e_ga.get("sub_label") or "") == "PhanNhomGiong")
                        and norm_vi_key(str(_e_ga.get("ten") or _e_ga.get("ten_chinh") or "")) in {"dài ngày", "ngắn ngày"}
                        and re.search(
                            rf"\b{re.escape(norm_vi_key(str(_e_ga.get('ten') or _e_ga.get('ten_chinh') or '')))}\s+nhất\b",
                            _qn_ga_sup,
                        )
                    )
                ]
            global_intent = classify_global_analytical_intent(query, entities=_ga_ents_for_intent)
            _ga_kinds = {"pest_disease_ranking", "material_ranking", "taxonomy_ranking", "crop_variety_ranking", "author_origin_ranking", "quantitative_extrema", "crop_groups_overview"}
            _ga_blocked_by_anchor = (
                (global_intent.kind == "material_ranking" and (_has_specific_material_anchor(_ga_ents_for_intent) or _has_specific_plant_anchor(_ga_ents_for_intent)))
                or (global_intent.kind == "author_origin_ranking" and (_has_specific_author_or_variety_anchor(_ga_ents_for_intent) or _has_specific_plant_anchor(_ga_ents_for_intent)))
                or (
                    global_intent.kind not in {"material_ranking", "author_origin_ranking", "quantitative_extrema", "pest_disease_ranking"}
                    and _has_specific_plant_anchor(_ga_ents_for_intent)
                )
                or (
                    global_intent.kind == "pest_disease_ranking"
                    and not global_intent.target_crop_key
                    and _has_specific_plant_anchor(_ga_ents_for_intent)
                )
            )
            if (
                global_intent.kind in _ga_kinds
                and not _ga_blocked_by_anchor
                and (
                    resolved_mode == "global"
                    or (resolved_mode == "hybrid" and not _ga_blocked_by_anchor)
                )
            ):
                    global_analytics_out = execute_global_analytics_local(
                        self.local_index, global_intent, query, limit=max(10, min(top_k, 15))
                    )
                    if global_analytics_out is not None:
                        resolved_mode = "global"
                        q_unit_ids_ga = _get_quarantined_unit_ids(self.local_index)
                        uid_map_ga = _get_unit_idx_by_id(self.local_index)
                        ga_units: list[dict[str, Any]] = []
                        for uid_g in global_analytics_out.get("source_unit_ids") or []:
                            if uid_g in q_unit_ids_ga:
                                continue
                            ui_g = uid_map_ga.get(uid_g)
                            if ui_g is not None:
                                u_row = self.local_index.text_units[ui_g]
                                if not u_row.get("source_quarantined"):
                                    ga_units.append({**u_row, "score": 1.0})
                        local_res = {
                            "entities": global_analytics_out.get("entities") or [],
                            "facts": global_analytics_out.get("facts") or [],
                            "relationships": global_analytics_out.get("relationships") or [],
                            "text_units": ga_units[:max(top_k, 12)],
                        }

            if resolved_mode in {"global", "hybrid"} and global_analytics_out is None:
                comm_limit = max(top_k, 6)
                raw_comms = self.local_index.search_global(query, q_vec, top_k_communities=comm_limit)
                global_res = _rerank_global_communities(
                    self.local_index, query, q_vec, raw_comms, top_k_comms=comm_limit
                )
                # Global / Hybrid tổng hợp: bổ sung facts đại diện đa nhóm cây hoặc cấu trúc KG cây/họ
                if resolved_mode == "global" and not local_res["facts"]:
                    local_res["facts"] = _gather_global_representative_facts(
                        self.local_index, query, global_res, limit=max(12, top_k * 2)
                    )
                    # Bảo đảm cạnh THUOC_PHAN_LOAI của đúng cây mục tiêu (vd Lúa -> Oryza sativa) có mặt trong ngữ cảnh Global
                    q_targets_gl = [
                        norm_vi_key(a or b)
                        for a, b in re.findall(r'"([^"]{2,})"|“([^”]{2,})”', query or "")
                        if (a or b).strip()
                    ]
                    if q_targets_gl:
                        for e_gl in getattr(self.local_index, "entities", []) or []:
                            if str(e_gl.get("label") or "") in {"CayTrong", "PhanLoaiSinhHoc"} and norm_vi_key(str(e_gl.get("ten") or "")) in q_targets_gl:
                                ck_gl = str(e_gl.get("entity_key") or "")
                                if not any(str(ex.get("entity_key") or "") == ck_gl for ex in local_res["entities"]):
                                    local_res["entities"].append({**e_gl, "match_score": 3.5, "exact_match": True})
                                for r_gl in (getattr(self.local_index, "rels_by_key", {}) or {}).get(ck_gl, []):
                                    if r_gl.get("rel_type") == "THUOC_PHAN_LOAI" and str(r_gl.get("src_key") or "") == ck_gl:
                                        local_res["relationships"].append(r_gl)
                                # Khởi tạo text_units liên quan từ các facts đại diện của đúng cây mục tiêu
                                existing_u_gl = {str(u.get("unit_id") or "") for u in local_res["text_units"]}
                                uid_map_gl = _get_unit_idx_by_id(self.local_index)
                                for f_gl in local_res["facts"]:
                                    for ev_gl in f_gl.get("evidence") or []:
                                        uid_e = str(ev_gl.get("unit_id") or "") if isinstance(ev_gl, dict) else ""
                                        if uid_e and uid_e not in existing_u_gl and uid_e in uid_map_gl:
                                            existing_u_gl.add(uid_e)
                                            local_res["text_units"].append({**self.local_index.text_units[uid_map_gl[uid_e]], "score": 0.9})
                                            if len(local_res["text_units"]) >= max(top_k, 8):
                                                break
                                    if len(local_res["text_units"]) >= max(top_k, 8):
                                        break
                        # Lọc cộng đồng Global nhắm đúng thực thể trong ngoặc kép (loại cộng đồng chỉ chứa "Lúa miến" / "Lúa mì")
                        matched_exact_comms = []
                        for c_gl in global_res:
                            t_ents_norm = [norm_vi_key(str(te)) for te in (c_gl.get("target_entities") or [])]
                            if any(te in q_targets_gl for te in t_ents_norm):
                                matched_exact_comms.append(c_gl)
                        if matched_exact_comms:
                            global_res = matched_exact_comms
                        else:
                            # Không để cộng đồng của cây ghép khác tên (vd Lúa miến) chiếm chỗ câu tổng hợp của đúng "lúa"
                            non_compound_comms = [
                                c_gl for c_gl in global_res
                                if not any(
                                    qt != te and qt in te and ("lúa miến" in te or "lúa mì" in te or "mạch" in te)
                                    for qt in q_targets_gl
                                    for te in [norm_vi_key(str(c_gl.get("tieu_de") or "")), *(norm_vi_key(str(x)) for x in (c_gl.get("target_entities") or []))]
                                )
                            ]
                            global_res = non_compound_comms
                elif resolved_mode == "hybrid" and _has_global_synthesis_intent(query):
                    specific_plant_anchors = [
                        e
                        for e in (local_res.get("entities") or [])
                        if bool(e.get("exact_match"))
                        and str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
                    ]
                    if len(specific_plant_anchors) < 2:
                        rep_facts = _gather_global_representative_facts(
                            self.local_index, query, global_res, limit=max(12, top_k * 2)
                        )
                        if len(specific_plant_anchors) == 1 and local_res["facts"]:
                            seen_hf = {str(f.get("fact_id") or "") for f in local_res["facts"]}
                            merged_hf = list(local_res["facts"])
                            for rf in rep_facts:
                                rfid = str(rf.get("fact_id") or "")
                                if rfid and rfid not in seen_hf:
                                    seen_hf.add(rfid)
                                    merged_hf.append(rf)
                            local_res["facts"] = merged_hf[:24]
                        else:
                            seen_hf = {str(f.get("fact_id") or "") for f in rep_facts}
                            merged_hf = list(rep_facts)
                            for lf in local_res["facts"]:
                                lfid = str(lf.get("fact_id") or "")
                                if lfid and lfid not in seen_hf:
                                    seen_hf.add(lfid)
                                    merged_hf.append(lf)
                            local_res["facts"] = merged_hf[:24]
            else:
                global_res = []

            out_local_ctx = {
                "mode_used": resolved_mode,
                "source": "local-index",
                **local_res,
                "communities": global_res,
                "intents_used": active_intents,
                "_kg_catalog": _build_kg_agronomic_catalog(self.local_index),
            }
            if global_analytics_out is not None:
                out_local_ctx["global_analytics"] = global_analytics_out
            return out_local_ctx

        # Neo4j 5 backend
        entities: list[dict[str, Any]] = []
        text_units: list[dict[str, Any]] = []
        facts: list[dict[str, Any]] = []
        relationships: list[dict[str, Any]] = []
        communities: list[dict[str, Any]] = []
        with self.neo4j_driver.session(database=self.neo4j_database) as sess:
            if resolved_mode in {"local", "hybrid"}:
                ft_terms = [
                    t for t in _content_tokens(query)
                    if t.upper() not in {"AND", "OR", "NOT"}
                ]
                for _ft_tok in list(ft_terms):
                    if any(ch.isdigit() for ch in _ft_tok):
                        _ft_fold = fold_code_tokens_d_stroke(_ft_tok)
                        if _ft_fold != _ft_tok and _ft_fold not in ft_terms:
                            ft_terms.append(_ft_fold)
                ft_q = " ".join(_LUCENE_ESC_RE.sub(r"\\\1", t) for t in ft_terms)
                if ft_q:
                    _ft_lim = max(top_k * 6, 36)
                    entities = sess.run(
                        QUERY_FIND_CROP_BY_ANY_NAME,
                        search_text=ft_q,
                        limit=_ft_lim,
                        fetch_lim=_ft_lim * 2,
                    ).data()
                    q_norm_neo = norm_vi_key(query)
                    q_masked_neo = mask_vi_compound_homonyms(_EXTRA_COMPOUND_MASK_RE.sub(" ", q_norm_neo))
                    q_compact_neo = _norm_surface_compact(query)
                    q_tok_set_neo = set(ft_terms)
                    q_code_variants = _extract_query_code_variants(query)
                    quoted_or_latin = [
                        tok.strip()
                        for tok in (
                            *re.findall(r'"([^"]+)"', query),
                            *re.findall(r"\b([A-Z][a-z]{3,})\b", query),
                            *_VARIETY_CODE_RE.findall(query),
                            *q_code_variants,
                        )
                        if len(tok.strip()) >= 2 and norm_vi_key(tok) not in {"việt", "nam", "thực", "vật", "thuộc"}
                    ]
                    seen_ekeys_raw = {str(e.get("entity_key") or "") for e in entities}
                    found_names_norm = {norm_vi_key(str(e.get("ten_chinh") or e.get("ten") or "")) for e in entities}
                    missing_focus = []
                    for _mf in dict.fromkeys(quoted_or_latin):
                        if norm_vi_key(_mf) not in found_names_norm:
                            missing_focus.append(_mf)
                            if any(ch.isdigit() for ch in _mf):
                                _mf_fold = fold_code_tokens_d_stroke(_mf)
                                if _mf_fold != _mf and _mf_fold not in missing_focus:
                                    missing_focus.append(_mf_fold)
                    if missing_focus:
                        _extra_lim = max(top_k, 12)
                        extra_rows = sess.run(
                            QUERY_FIND_CROP_BY_ANY_NAME,
                            search_text=" ".join(_LUCENE_ESC_RE.sub(r"\\\1", t) for t in missing_focus),
                            limit=_extra_lim,
                            fetch_lim=_extra_lim * 2,
                        ).data()
                        for er in extra_rows:
                            ek_er = str(er.get("entity_key") or "")
                            if ek_er and ek_er not in seen_ekeys_raw:
                                seen_ekeys_raw.add(ek_er)
                                entities.append(er)

                    # Tra cứu khớp bề mặt chính xác qua 1/2/3-gram đã che đồng âm + mã giống (tránh bị Lucene nhiễu lấn chỗ)
                    raw_words_neo = [
                        w for w in re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", q_masked_neo, re.UNICODE)
                        if len(w) >= 2 and w not in _GENERIC_DOMAIN_NOISE_NAMES
                    ]
                    exact_cand_terms: list[str] = []
                    for code_tok in (*_VARIETY_CODE_RE.findall(query), *q_code_variants):
                        cl = code_tok.strip().lower()
                        if cl and cl not in exact_cand_terms:
                            exact_cand_terms.append(cl)
                        cl_fold = fold_code_tokens_d_stroke(cl)
                        if cl_fold and cl_fold not in exact_cand_terms:
                            exact_cand_terms.append(cl_fold)
                        m_sp = re.fullmatch(r"([a-z]+)(\d+[a-z0-9]*)", cl_fold)
                        if m_sp:
                            cl_sp = f"{m_sp.group(1)} {m_sp.group(2)}"
                            if cl_sp not in exact_cand_terms:
                                exact_cand_terms.append(cl_sp)
                    for idx_w, w in enumerate(raw_words_neo):
                        if w not in exact_cand_terms and w not in GENERIC_SINGLE_WORD_ALIAS_NOISE:
                            exact_cand_terms.append(w)
                        if idx_w + 1 < len(raw_words_neo):
                            bi = f"{w} {raw_words_neo[idx_w + 1]}"
                            if bi not in exact_cand_terms:
                                exact_cand_terms.append(bi)
                        if idx_w + 2 < len(raw_words_neo):
                            tri = f"{w} {raw_words_neo[idx_w + 1]} {raw_words_neo[idx_w + 2]}"
                            if tri not in exact_cand_terms:
                                exact_cand_terms.append(tri)
                    if exact_cand_terms:
                        exact_surface_rows = sess.run(
                            """
                            MATCH (n:ThucTheCayTrong|KhaiNiemMien)
                            WHERE NOT coalesce(n.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                              AND (
                                toLower(coalesce(n.ten, '')) IN $terms
                                OR any(a IN coalesce(n.cach_goi, []) WHERE toLower(a) IN $terms)
                              )
                            RETURN labels(n) AS nhan,
                                   coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS entity_key,
                                   n.ten AS ten_chinh,
                                   coalesce(n.cach_goi, []) AS cach_goi,
                                   coalesce(n.mo_ta, '') AS mo_ta,
                                   n.coverage_status AS coverage_status,
                                   n.has_dedicated_page AS has_dedicated_page,
                                   n.fact_count AS fact_count,
                                   n.degree AS degree,
                                   10.0 AS match_score
                            ORDER BY CASE WHEN n:GiongCay THEN 0 ELSE 1 END,
                                     CASE WHEN n.has_dedicated_page = true THEN 0 ELSE 1 END,
                                     CASE WHEN n.fact_count IS NULL THEN -1 ELSE n.fact_count END DESC,
                                     size(coalesce(n.ten, '')) DESC
                            LIMIT 36
                            """,
                            terms=exact_cand_terms[:128],
                        ).data()
                        for er in exact_surface_rows:
                            ek_er = str(er.get("entity_key") or "")
                            if ek_er and ek_er not in seen_ekeys_raw:
                                seen_ekeys_raw.add(ek_er)
                                entities.append(er)

                    # F-02: Promote canonical GiongCay (has_dedicated_page / fact_count > 0) when a zero-fact stub shadows exact surface (e.g. 'NK66' -> 'NK66 Bt/GT')
                    _stub_var_terms: list[str] = []
                    _stub_var_keys: set[str] = set()
                    for _er_s in list(entities):
                        _lbls_s = _entity_labels(_er_s)
                        if "GiongCay" not in _lbls_s:
                            continue
                        _fc_s = int(_er_s.get("fact_count") or 0) if _er_s.get("fact_count") is not None else -1
                        _hdp_s = bool(_er_s.get("has_dedicated_page"))
                        if _fc_s == 0 and not _hdp_s:
                            _tn_s = str(_er_s.get("ten_chinh") or _er_s.get("ten") or "").strip()
                            _tn_l = _tn_s.lower()
                            if _tn_s and (len(_tn_l) >= 4 or (len(_tn_l) >= 3 and any(ch.isdigit() for ch in _tn_l))):
                                _stub_var_keys.add(str(_er_s.get("entity_key") or ""))
                                if _tn_l not in _stub_var_terms:
                                    _stub_var_terms.append(_tn_l)
                    if _stub_var_terms:
                        _sib_rows = sess.run(
                            """
                            MATCH (n:GiongCay)
                            WHERE coalesce(n.fact_count, 0) > 0
                              AND (
                                any(t IN $stub_terms WHERE toLower(coalesce(n.ten, '')) CONTAINS t)
                                OR any(t IN $stub_terms WHERE any(a IN coalesce(n.cach_goi, []) WHERE toLower(a) CONTAINS t))
                              )
                            RETURN labels(n) AS nhan,
                                   coalesce(n.variety_key, n.key) AS entity_key,
                                   n.ten AS ten_chinh,
                                   coalesce(n.cach_goi, []) AS cach_goi,
                                   coalesce(n.mo_ta, '') AS mo_ta,
                                   n.coverage_status AS coverage_status,
                                   n.has_dedicated_page AS has_dedicated_page,
                                   n.fact_count AS fact_count,
                                   n.degree AS degree,
                                   10.0 AS match_score
                            ORDER BY CASE WHEN n.has_dedicated_page = true THEN 0 ELSE 1 END,
                                     coalesce(n.fact_count, 0) DESC,
                                     size(coalesce(n.ten, '')) ASC
                            LIMIT 20
                            """,
                            stub_terms=_stub_var_terms[:8],
                        ).data()
                        _promoted_stubs: set[str] = set()
                        for _st_t in _stub_var_terms:
                            _st_re = re.compile(rf"(?<!\w){re.escape(_st_t)}(?!\w)", re.IGNORECASE)
                            for _sr in _sib_rows:
                                _sr_surfs = [str(_sr.get("ten_chinh") or ""), *(str(a) for a in (_sr.get("cach_goi") or []))]
                                if any(_st_re.search(sf) for sf in _sr_surfs):
                                    _sr_ek = str(_sr.get("entity_key") or "")
                                    if _sr_ek and _sr_ek not in seen_ekeys_raw:
                                        seen_ekeys_raw.add(_sr_ek)
                                        _sr_copy = dict(_sr)
                                        _sr_copy["exact_match"] = True
                                        _sr_copy["_stub_promoted"] = True
                                        _cg_sr = list(_sr_copy.get("cach_goi") or [])
                                        if _st_t not in {str(x).strip().lower() for x in _cg_sr}:
                                            _cg_sr.append(_st_t)
                                        _sr_copy["cach_goi"] = _cg_sr
                                        entities.append(_sr_copy)
                                    elif _sr_ek:
                                        for _ex_e in entities:
                                            if str(_ex_e.get("entity_key") or "") == _sr_ek:
                                                _ex_e["exact_match"] = True
                                                _ex_e["_stub_promoted"] = True
                                                _cg_ex = list(_ex_e.get("cach_goi") or [])
                                                if _st_t not in {str(x).strip().lower() for x in _cg_ex}:
                                                    _cg_ex.append(_st_t)
                                                _ex_e["cach_goi"] = _cg_ex
                                                break
                                    _promoted_stubs.add(_st_t)
                                    break
                        if _promoted_stubs:
                            entities = [
                                _e_keep for _e_keep in entities
                                if not (
                                    str(_e_keep.get("entity_key") or "") in _stub_var_keys
                                    and str(_e_keep.get("ten_chinh") or _e_keep.get("ten") or "").strip().lower() in _promoted_stubs
                                )
                            ]

                    from wikicrop_kg.graph.entity_linker_v712 import fold_text as _fold_text_neo

                    q_has_vi_accents_neo = bool(_VI_DIACRITIC_RE_Q.search(query or ""))
                    q_ascii_neo = _fold_text_neo(q_norm_neo)
                    q_ascii_masked_neo = _fold_text_neo(q_masked_neo)
                    q_compact_ascii_neo = _fold_text_neo(q_compact_neo)
                    q_code_tight_neo = _collapse_code_sep(q_norm_neo)
                    q_code_tight_ascii_neo = _collapse_code_sep(q_ascii_neo)
                    rescored_raw: list[tuple[int, float, float, dict[str, Any], str]] = []
                    for e in entities:
                        nhan = [lbl for lbl in (e.get("nhan") or []) if lbl not in {"ThucTheCayTrong", "KhaiNiemMien"}]
                        if nhan and not e.get("label"):
                            e["label"] = nhan[0]
                        if not e.get("ten") and e.get("ten_chinh"):
                            e["ten"] = e["ten_chinh"]
                        canon_str = str(e.get("ten") or "").strip()
                        canon_n = norm_vi_key(canon_str)
                        elbl_neo = str(e.get("label") or "")
                        surfaces = [canon_str, *(str(a or "").strip() for a in (e.get("cach_goi") or []))]
                        best_surf = ""
                        if "exact_match" not in e:
                            ex_hit = False
                            for nm in surfaces:
                                nm_raw_s = nm.strip()
                                nm_n = norm_vi_key(nm_raw_s)
                                if not nm_n or nm_n in {"cây", "giống"}:
                                    continue
                                if _CASE_SENSITIVE_ABBREV_RE.fullmatch(nm_raw_s) and not re.search(
                                    rf"(?<![A-Za-z0-9_]){re.escape(nm_raw_s)}(?![A-Za-z0-9_])",
                                    query or "",
                                ):
                                    continue
                                is_single_w = len(nm_n.split()) == 1
                                if (
                                    is_single_w
                                    and elbl_neo in {"GiongCay", "CayTrong", "PhanNhomGiong"}
                                    and nm_n != canon_n
                                    and nm_n in GENERIC_SINGLE_WORD_ALIAS_NOISE
                                ):
                                    continue
                                is_png_neo = elbl_neo == "PhanNhomGiong"
                                hay_neo = q_masked_neo if is_single_w else q_norm_neo
                                nm_c = _norm_surface_compact(nm_raw_s)
                                nm_n_code = fold_code_tokens_d_stroke(nm_n)
                                hay_code = fold_code_tokens_d_stroke(hay_neo)
                                nm_c_code = fold_code_tokens_d_stroke(nm_c)
                                q_compact_code = fold_code_tokens_d_stroke(q_compact_neo)
                                nm_has_digit = any(ch.isdigit() for ch in nm_n)
                                if is_png_neo:
                                    direct_hit = any(
                                        not is_span_inside_pest_phrase(q_norm_neo, cm.start(), cm.end())
                                        for cm in re.finditer(rf"(?<!\w){re.escape(nm_n)}(?!\w)", hay_neo)
                                    )
                                    folded_hit = (
                                        (nm_n_code != nm_n or hay_code != hay_neo)
                                        and any(
                                            not is_span_inside_pest_phrase(q_norm_neo, cm.start(), cm.end())
                                            for cm in re.finditer(rf"(?<!\w){re.escape(nm_n_code)}(?!\w)", hay_code)
                                        )
                                    )
                                else:
                                    direct_hit = bool(re.search(rf"(?<!\w){re.escape(nm_n)}(?!\w)", hay_neo))
                                    folded_hit = bool(
                                        (nm_n_code != nm_n or hay_code != hay_neo)
                                        and re.search(rf"(?<!\w){re.escape(nm_n_code)}(?!\w)", hay_code)
                                    )
                                unacc_hit = False
                                if not q_has_vi_accents_neo and not direct_hit and not folded_hit:
                                    nm_ascii = _fold_text_neo(nm_n)
                                    hay_ascii = q_ascii_masked_neo if is_single_w else q_ascii_neo
                                    if nm_ascii and not (is_single_w and nm_ascii in GENERIC_SINGLE_WORD_ALIAS_NOISE):
                                        if is_png_neo:
                                            unacc_hit = any(
                                                not is_span_inside_pest_phrase(q_ascii_neo, cm.start(), cm.end())
                                                for cm in re.finditer(rf"(?<!\w){re.escape(nm_ascii)}(?!\w)", hay_ascii)
                                            )
                                        else:
                                            unacc_hit = bool(re.search(rf"(?<!\w){re.escape(nm_ascii)}(?!\w)", hay_ascii))
                                    if not unacc_hit and not is_png_neo and (not is_single_w or nm_has_digit):
                                        nm_c_ascii = _fold_text_neo(nm_c)
                                        if len(nm_c_ascii) >= 3 and re.search(rf"(?<!\w){re.escape(nm_c_ascii)}(?!\w)", q_compact_ascii_neo):
                                            unacc_hit = True
                                        if not unacc_hit and nm_has_digit:
                                            nm_t_ascii = _collapse_code_sep(nm_ascii)
                                            if len(nm_t_ascii) >= 3 and re.search(rf"(?<!\w){re.escape(nm_t_ascii)}(?!\w)", q_code_tight_ascii_neo):
                                                unacc_hit = True
                                code_tight_hit = False
                                if nm_has_digit and not is_png_neo and not direct_hit and not folded_hit and not unacc_hit:
                                    nm_tight = _collapse_code_sep(nm_n)
                                    if len(nm_tight) >= 3 and re.search(rf"(?<!\w){re.escape(nm_tight)}(?!\w)", q_code_tight_neo):
                                        code_tight_hit = True
                                matched_here = bool(
                                    direct_hit
                                    or folded_hit
                                    or unacc_hit
                                    or code_tight_hit
                                    or (
                                        (not is_single_w or nm_has_digit)
                                        and not is_png_neo
                                        and len(nm_c) >= 3
                                        and (
                                            re.search(rf"(?<!\w){re.escape(nm_c)}(?!\w)", q_compact_neo)
                                            or (
                                                (nm_c_code != nm_c or q_compact_code != q_compact_neo)
                                                and re.search(rf"(?<!\w){re.escape(nm_c_code)}(?!\w)", q_compact_code)
                                            )
                                        )
                                    )
                                )
                                if matched_here:
                                    ex_hit = True
                                    if len(nm_n) > len(best_surf):
                                        best_surf = nm_n
                            e["exact_match"] = ex_hit
                        else:
                            is_png_cand = "PhanNhomGiong" in _entity_labels(e)
                            for nm in surfaces:
                                nm_n = norm_vi_key(nm)
                                if not nm_n or len(nm_n) <= len(best_surf):
                                    continue
                                hay_cand = q_masked_neo if len(nm_n.split()) == 1 else q_norm_neo
                                if is_png_cand:
                                    if any(
                                        not is_span_inside_pest_phrase(q_norm_neo, cm.start(), cm.end())
                                        for cm in re.finditer(rf"(?<!\w){re.escape(nm_n)}(?!\w)", hay_cand)
                                    ):
                                        best_surf = nm_n
                                elif re.search(rf"(?<!\w){re.escape(nm_n)}(?!\w)", hay_cand):
                                    best_surf = nm_n
                        best_f1 = 0.0
                        for nm in surfaces:
                            nm_toks = set(_content_tokens(nm))
                            ov = len(q_tok_set_neo & nm_toks)
                            if ov:
                                f1 = 2.0 * ov / (len(q_tok_set_neo) + len(nm_toks))
                                best_f1 = max(best_f1, f1)
                        orig_bm25 = float(e.get("match_score", 0.0) or 0.0)
                        if len(entities) > 1:
                            rank_sc = (2.0 if e.get("exact_match") else 0.0) + best_f1 * 3.0 + min(orig_bm25, 5.0) * 0.05
                        else:
                            rank_sc = orig_bm25
                        rescored_raw.append((1 if e.get("exact_match") else 0, round(rank_sc, 4), orig_bm25, e, best_surf))

                    # Chống nhiễu bề mặt ngắn nằm trọn trong bề mặt exact-match dài hơn (vd "lúa" trong "lúa st25" / "cây dừa" trong "cây dừa nước")
                    longer_exact_neo = sorted(
                        {
                            re.sub(r"^(?:cây|giống)\s+", "", surf).strip() or surf
                            for ex_i, _sc, _b, e_i, surf in rescored_raw
                            if ex_i == 1 and surf and (len(surf.split()) >= 2 or e_i.get("label") in {"CayTrong", "GiongCay", "SauBenh", "SanPhamVatTu", "HoatChatDuongChat"})
                        },
                        key=lambda s: (-len(s), s),
                    )
                    rescored: list[tuple[int, float, float, dict[str, Any]]] = []
                    for ex_i, rank_sc, orig_bm25, e_i, surf in rescored_raw:
                        core_surf = re.sub(r"^(?:cây|giống)\s+", "", surf).strip() or surf if surf else ""
                        if ex_i == 1 and core_surf and longer_exact_neo:
                            covering = [
                                ls for ls in longer_exact_neo
                                if len(ls) > len(core_surf) and re.search(rf"(?<!\w){re.escape(core_surf)}(?!\w)", ls)
                            ]
                            if covering:
                                is_png_res = "PhanNhomGiong" in _entity_labels(e_i)
                                residual = q_masked_neo if len(core_surf.split()) == 1 else q_norm_neo
                                for ls in covering:
                                    residual = re.sub(rf"(?<!\w){re.escape(ls)}(?!\w)", " ", residual)
                                still_present = (
                                    any(
                                        not is_span_inside_pest_phrase(residual, cm.start(), cm.end())
                                        for cm in re.finditer(rf"(?<!\w){re.escape(core_surf)}(?!\w)", residual)
                                    )
                                    if is_png_res
                                    else bool(re.search(rf"(?<!\w){re.escape(core_surf)}(?!\w)", residual))
                                )
                                if not still_present:
                                    e_i["exact_match"] = False
                                    ex_i = 0
                                    rank_sc = round(rank_sc * 0.35, 4)
                        rescored.append((ex_i, rank_sc, orig_bm25, e_i))
                    if len(rescored) > 1:
                        rescored.sort(key=lambda item: (-item[0], -item[1], -item[2], str(item[3].get("entity_key") or "")))
                        entities = [item[3] for item in rescored]
                    else:
                        entities = [item[3] for item in rescored]

                entities = post_filter_linked_entities(entities, query)
                if prelinked_entities:
                    _ent_by_key_neo = {
                        str(e.get("entity_key") or ""): e
                        for e in entities
                        if e.get("entity_key")
                    }
                    for _pe in prelinked_entities:
                        _pek = str(_pe.get("entity_key") or "").strip()
                        if not _pek:
                            continue
                        if _pek in _ent_by_key_neo:
                            existing_e = _ent_by_key_neo[_pek]
                            existing_e["exact_match"] = True
                            existing_e["_prelinked"] = True
                            existing_e["match_score"] = max(
                                float(existing_e.get("match_score", 0.0) or 0.0),
                                float(_pe.get("score", 0.0) or 0.0),
                                float(_pe.get("match_score", 8.0) or 8.0),
                            )
                            continue
                        _pe_copy = dict(_pe)
                        if not _pe_copy.get("ten_chinh") and _pe_copy.get("ten"):
                            _pe_copy["ten_chinh"] = _pe_copy["ten"]
                        if not _pe_copy.get("nhan") and _pe_copy.get("label"):
                            _pe_copy["nhan"] = [_pe_copy["label"]]
                        _pe_copy["exact_match"] = True
                        _pe_copy["match_score"] = max(float(_pe_copy.get("score", 0.0) or 0.0), float(_pe_copy.get("match_score", 8.0) or 8.0))
                        _pe_copy["_prelinked"] = True
                        _ent_by_key_neo[_pek] = _pe_copy
                        entities.append(_pe_copy)
                # Khóa phạm vi thực thể neo trên Neo4j TRƯỚC khi cắt top_k:
                # nếu câu hỏi có giống/cây/sâu bệnh/hoạt chất cụ thể khớp chính xác,
                # loại bỏ giống không được nhắc (Lúa HD16, OM5451), đồng âm từ ghép và thực thể khớp từ chung
                q_norm_scope = norm_vi_key(query)
                q_masked_scope = mask_vi_compound_homonyms(_EXTRA_COMPOUND_MASK_RE.sub(" ", q_norm_scope))
                exact_plant_ents = [
                    e for e in entities
                    if e.get("exact_match")
                    and any(lbl in {"GiongCay", "CayTrong", "PhanNhomGiong"} for lbl in _entity_labels(e))
                    and str(e.get("entity_key") or "")
                ]
                exact_domain_ents = [
                    e for e in entities
                    if e.get("exact_match")
                    and any(lbl in {"SauBenh", "HoatChatDuongChat", "SanPhamVatTu"} for lbl in _entity_labels(e))
                    and str(e.get("entity_key") or "")
                ]
                if exact_plant_ents or exact_domain_ents:
                    has_exact_var = any("GiongCay" in _entity_labels(e) for e in exact_plant_ents)
                    has_exact_crop = any("CayTrong" in _entity_labels(e) for e in exact_plant_ents)
                    _exact_var_or_sub = [
                        e for e in exact_plant_ents
                        if any(lbl in {"GiongCay", "PhanNhomGiong"} for lbl in _entity_labels(e))
                    ]
                    _distinct_exact_plant_keys = {
                        str(e.get("entity_key") or "")
                        for e in (_exact_var_or_sub if _exact_var_or_sub else exact_plant_ents)
                        if e.get("entity_key")
                    }
                    _has_open_cross_cue = any(
                        k in q_norm_scope
                        for k in (
                            "luân canh", "xen canh", "cùng họ", "cùng chi",
                            "kế nhiệm", "thay thế", "đối chứng",
                            "giống nào", "những giống", "các giống",
                        )
                    )
                    _has_compare_cue = any(k in q_norm_scope for k in ("so sánh", "đối chiếu"))
                    is_cross_rel_q = _has_open_cross_cue or (_has_compare_cue and len(_distinct_exact_plant_keys) < 2)
                    from wikicrop_kg.graph.entity_linker_v712 import fold_text as _fold_text_sc

                    _q_has_vi_acc_sc = bool(_VI_DIACRITIC_RE_Q.search(query or ""))
                    _q_compact_sc = _norm_surface_compact(query)
                    _q_compact_ascii_sc = _fold_text_sc(_q_compact_sc)
                    _q_ascii_sc = _fold_text_sc(q_norm_scope)
                    _q_ascii_masked_sc = _fold_text_sc(q_masked_scope)
                    _q_code_tight_sc = _collapse_code_sep(q_norm_scope)
                    _q_code_tight_ascii_sc = _collapse_code_sep(_q_ascii_sc)
                    scoped_ents: list[dict[str, Any]] = []
                    for e in entities:
                        is_prelinked_e = bool(e.get("_prelinked"))
                        if is_prelinked_e:
                            scoped_ents.append(e)
                            continue
                        lbls_s = _entity_labels(e)
                        canon_s = norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))
                        surfaces_s = [str(e.get("ten") or e.get("ten_chinh") or ""), *(str(a) for a in (e.get("cach_goi") or []))]
                        def _sf_mentioned_s(sf: str, _canon_s: str = canon_s, _is_png_s: bool = ("PhanNhomGiong" in lbls_s)) -> bool:
                            sf_n = norm_vi_key(sf)
                            if len(sf_n) < 2:
                                return False
                            is_sw_s = len(sf_n.split()) == 1
                            if is_sw_s and sf_n != _canon_s and sf_n in GENERIC_SINGLE_WORD_ALIAS_NOISE:
                                return False
                            if _CASE_SENSITIVE_ABBREV_RE.fullmatch(sf.strip()) and not re.search(
                                rf"(?<![A-Za-z0-9_]){re.escape(sf.strip())}(?![A-Za-z0-9_])",
                                query or "",
                            ):
                                return False
                            hay_s = q_masked_scope if is_sw_s else q_norm_scope
                            if _is_png_s:
                                if any(
                                    not is_span_inside_pest_phrase(q_norm_scope, cm.start(), cm.end())
                                    for cm in re.finditer(rf"(?<!\w){re.escape(sf_n)}(?!\w)", hay_s)
                                ):
                                    return True
                            elif re.search(rf"(?<!\w){re.escape(sf_n)}(?!\w)", hay_s):
                                return True
                            sf_has_dig = any(ch.isdigit() for ch in sf_n)
                            if sf_has_dig or any(ch.isdigit() for ch in hay_s):
                                sf_f = fold_code_tokens_d_stroke(sf_n)
                                hay_f = fold_code_tokens_d_stroke(hay_s)
                                if (sf_f != sf_n or hay_f != hay_s) and re.search(rf"(?<!\w){re.escape(sf_f)}(?!\w)", hay_f):
                                    return True
                            if not _is_png_s and (not is_sw_s or sf_has_dig):
                                sf_c = _norm_surface_compact(sf)
                                if len(sf_c) >= 3 and re.search(rf"(?<!\w){re.escape(sf_c)}(?!\w)", _q_compact_sc):
                                    return True
                                sf_c_f = fold_code_tokens_d_stroke(sf_c)
                                q_c_f = fold_code_tokens_d_stroke(_q_compact_sc)
                                if len(sf_c_f) >= 3 and (sf_c_f != sf_c or q_c_f != _q_compact_sc) and re.search(rf"(?<!\w){re.escape(sf_c_f)}(?!\w)", q_c_f):
                                    return True
                                if sf_has_dig:
                                    sf_t = _collapse_code_sep(sf_n)
                                    if len(sf_t) >= 3 and re.search(rf"(?<!\w){re.escape(sf_t)}(?!\w)", _q_code_tight_sc):
                                        return True
                            if not _q_has_vi_acc_sc:
                                sf_a = _fold_text_sc(sf_n)
                                hay_a = _q_ascii_masked_sc if is_sw_s else _q_ascii_sc
                                if sf_a and not (is_sw_s and sf_a in GENERIC_SINGLE_WORD_ALIAS_NOISE):
                                    if _is_png_s:
                                        if any(
                                            not is_span_inside_pest_phrase(_q_ascii_sc, cm.start(), cm.end())
                                            for cm in re.finditer(rf"(?<!\w){re.escape(sf_a)}(?!\w)", hay_a)
                                        ):
                                            return True
                                    elif re.search(rf"(?<!\w){re.escape(sf_a)}(?!\w)", hay_a):
                                        return True
                                if not _is_png_s and (not is_sw_s or sf_has_dig):
                                    sf_ca = _fold_text_sc(_norm_surface_compact(sf))
                                    if len(sf_ca) >= 3 and re.search(rf"(?<!\w){re.escape(sf_ca)}(?!\w)", _q_compact_ascii_sc):
                                        return True
                                    if sf_has_dig:
                                        sf_ta = _collapse_code_sep(sf_a)
                                        if len(sf_ta) >= 3 and re.search(rf"(?<!\w){re.escape(sf_ta)}(?!\w)", _q_code_tight_ascii_sc):
                                            return True
                            return False

                        is_mentioned_s = any(_sf_mentioned_s(sf) for sf in surfaces_s)
                        if any(lbl in {"GiongCay", "PhanNhomGiong"} for lbl in lbls_s):
                            if is_mentioned_s or bool(e.get("_stub_promoted")) or (is_cross_rel_q and (has_exact_var or has_exact_crop)):
                                scoped_ents.append(e)
                        elif "SauBenh" in lbls_s or "SanPhamVatTu" in lbls_s or "HoatChatDuongChat" in lbls_s:
                            if any(
                                len(norm_vi_key(sf)) >= 3
                                and norm_vi_key(sf) not in _GENERIC_DOMAIN_NOISE_NAMES
                                and re.search(rf"(?<!\w){re.escape(norm_vi_key(sf))}(?!\w)", q_norm_scope)
                                for sf in surfaces_s
                            ):
                                scoped_ents.append(e)
                        elif "CayTrong" in lbls_s:
                            if bool(e.get("exact_match")) or (not exact_plant_ents and is_mentioned_s):
                                scoped_ents.append(e)
                        elif "CongDungSanPham" in lbls_s or "TinhTrang" in lbls_s:
                            if is_mentioned_s and not exact_domain_ents:
                                scoped_ents.append(e)
                        else:
                            if is_mentioned_s:
                                scoped_ents.append(e)
                    if scoped_ents:
                        # Đưa thực thể miền chính xác (GiongCay > HoatChat/SanPham > SauBenh > CayTrong > TinhTrang) lên đầu
                        def _neo_ent_rank(ent_item: dict[str, Any]) -> tuple[int, float]:
                            ls = _entity_labels(ent_item)
                            ex = bool(ent_item.get("exact_match"))
                            if ex and "GiongCay" in ls:
                                prio = 0
                            elif ex and ("HoatChatDuongChat" in ls or "SanPhamVatTu" in ls):
                                prio = 1
                            elif ex and "SauBenh" in ls:
                                prio = 2
                            elif ex and "CayTrong" in ls:
                                prio = 3
                            elif "GiongCay" in ls or "CayTrong" in ls:
                                prio = 4
                            elif "TinhTrang" in ls or "CongDungSanPham" in ls:
                                prio = 6
                            else:
                                prio = 5
                            return (prio, -float(ent_item.get("match_score", 0.0) or 0.0))

                        scoped_ents.sort(key=_neo_ent_rank)
                        entities = scoped_ents
                limit_e = max(top_k, sum(1 for e in entities if e.get("_prelinked") and e.get("exact_match")))
                entities = entities[:limit_e]

                eff_min_cosine = (
                    float(self.min_cosine)
                    if self.min_cosine is not None
                    else (0.80 if str(self._backend_name or "").lower().startswith("transformers") else 0.0)
                )
                raw_text_units = sess.run(
                    QUERY_HYBRID_VECTOR_GRAPHRAG,
                    top_k=top_k,
                    fetch_k=max(int(top_k) * 3, 3),
                    query_vector=q_vec,
                    min_cosine=eff_min_cosine,
                ).data()
                text_units = [
                    tu
                    for tu in raw_text_units
                    if not tu.get("source_quarantined")
                    and is_safe_text_unit(tu)
                    and norm_vi_key(str(tu.get("trang_nguon") or tu.get("page_title") or "")) not in {"main page", "trang chinh"}
                    and (
                        tu.get("score") is None
                        or float(tu.get("score") or 0.0) >= eff_min_cosine
                    )
                ]
                exact_focus_for_units = [
                    e for e in entities
                    if e.get("exact_match")
                    and e.get("entity_key")
                    and any(lbl in {"GiongCay", "CayTrong", "PhanNhomGiong", "SauBenh"} for lbl in _entity_labels(e))
                ][:4]
                if exact_focus_for_units:
                    covered_titles_norm = {
                        norm_vi_key(str(tu.get("trang_nguon") or tu.get("page_title") or ""))
                        for tu in text_units
                    }
                    seen_chunk_ids = {
                        str(tu.get("chunk_id") or tu.get("unit_id") or "")
                        for tu in text_units
                        if (tu.get("chunk_id") or tu.get("unit_id"))
                    }
                    uncovered_ekeys: list[str] = []
                    for _ef in exact_focus_for_units:
                        _ef_surfs = [
                            norm_vi_key(str(s or ""))
                            for s in [_ef.get("ten_chinh"), _ef.get("ten"), *(_ef.get("cach_goi") or [])]
                            if len(norm_vi_key(str(s or ""))) >= 2
                        ]
                        _is_cov = any(
                            any(sf == ct or re.search(rf"(?<!\w){re.escape(sf)}(?!\w)", ct) for sf in _ef_surfs)
                            for ct in covered_titles_norm
                            if ct
                        )
                        if not _is_cov:
                            uncovered_ekeys.append(str(_ef["entity_key"]))
                    if uncovered_ekeys:
                        _kw_terms_u = [t.lower() for t in ft_terms[:10] if t]
                        _backfill_u_rows = sess.run(
                            f"""
                            MATCH (e:ThucTheCayTrong|KhaiNiemMien)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                            WHERE coalesce(e.crop_key, e.variety_key, e.concept_key, e.key, e.taxon_key) IN $ekeys
                              AND {doc_safe_cypher("doc")}
                              AND {unit_safe_cypher("u")}
                              AND size(coalesce(u.clean_text, '')) >= 20
                            WITH coalesce(e.crop_key, e.variety_key, e.concept_key, e.key, e.taxon_key) AS ekey,
                                 doc, u,
                                 size([kt IN $kw_terms WHERE toLower(coalesce(u.clean_text, '')) CONTAINS kt]) AS kw_score
                            ORDER BY ekey ASC, kw_score DESC, coalesce(u.order_index, 0) ASC
                            WITH ekey, collect({{
                                chunk_id: u.unit_id,
                                trang_nguon: doc.title,
                                noi_dung: u.clean_text,
                                source_quarantined: false
                            }})[0..2] AS units
                            UNWIND units AS item
                            RETURN item.chunk_id AS chunk_id,
                                   item.trang_nguon AS trang_nguon,
                                   item.noi_dung AS noi_dung,
                                   item.source_quarantined AS source_quarantined
                            """,
                            ekeys=uncovered_ekeys,
                            kw_terms=_kw_terms_u,
                        ).data()
                        for _bu in _backfill_u_rows or ():
                            _cid = str(_bu.get("chunk_id") or "").strip()
                            if not _cid or _cid in seen_chunk_ids:
                                continue
                            seen_chunk_ids.add(_cid)
                            text_units.append({
                                "chunk_id": _cid,
                                "score": eff_min_cosine,
                                "trang_nguon": str(_bu.get("trang_nguon") or ""),
                                "noi_dung": str(_bu.get("noi_dung") or ""),
                                "source_quarantined": False,
                                "du_kien_lien_ket": [],
                            })
                entity_keys = [e["entity_key"] for e in entities if e.get("entity_key")]
                entity_names = [e.get("ten_chinh") or e.get("ten") for e in entities if e.get("ten_chinh") or e.get("ten")]
                use_keys = bool(entity_keys)
                # Tìm CayTrong cha cho các GiongCay đích (phục vụ mở rộng an toàn sâu bệnh & phân loại cây cha)
                parent_crop_keys_neo: list[str] = []
                primary_var_keys_neo = [k for k in entity_keys if str(k).startswith(("variety:", "giongcay:"))]
                if primary_var_keys_neo:
                    p_rows = sess.run(
                        """
                        MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)
                        WHERE coalesce(v.variety_key, v.key) IN $vkeys
                          AND NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }
                        RETURN DISTINCT coalesce(c.crop_key, c.key) AS crop_key, c.ten AS ten
                        """,
                        vkeys=primary_var_keys_neo,
                    ).data()
                    for pr in p_rows:
                        pck = str(pr.get("crop_key") or "")
                        if pck:
                            parent_crop_keys_neo.append(pck)
                            if pck not in entity_keys:
                                entities.append({
                                    "entity_key": pck,
                                    "label": "CayTrong",
                                    "nhan": ["ThucTheCayTrong", "CayTrong"],
                                    "ten": str(pr.get("ten") or ""),
                                    "ten_chinh": str(pr.get("ten") or ""),
                                    "cach_goi": [],
                                    "match_score": 0.9,
                                    "exact_match": False,
                                })
                if entity_keys or entity_names:
                    plant_entity_keys = [
                        k for k in entity_keys
                        if str(k).startswith(("giongcay:", "variety:", "caytrong:", "crop:", "phannhomgiong:", "subgroup:"))
                    ]
                    has_plant_keys = bool(plant_entity_keys)
                    exact_entity_keys = [
                        str(e["entity_key"])
                        for e in entities
                        if e.get("entity_key") and e.get("exact_match")
                    ]
                    n_exact_buckets = max(1, len(exact_entity_keys))
                    per_subj_obs_cap = 250 if n_exact_buckets <= 1 else max(60, 300 // n_exact_buckets)
                    obs_total_limit = 250 if n_exact_buckets <= 1 else max(300, per_subj_obs_cap * n_exact_buckets)
                    per_subj_step_pest_cap = 120 if n_exact_buckets <= 1 else max(40, 160 // n_exact_buckets)
                    step_pest_total_limit = 120 if n_exact_buckets <= 1 else max(160, per_subj_step_pest_cap * n_exact_buckets)
                    obs_rows = sess.run(
                        """
                        CALL () {
                            MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                            WHERE (($use_keys AND coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key) IN $entity_keys)
                                   OR (NOT $use_keys AND subj.ten IN $names))
                              AND coalesce(subj.source_quarantined, false) = false
                              AND coalesce(q.ocr_temp_suspect, false) = false
                              AND __FACT_SAFE_Q__
                              AND __UNIT_SAFE_FILTER__
                            OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            WHERE __DOC_SAFE__
                              AND __UNIT_SAFE__
                              AND __REL_SAFE_EV__
                            RETURN q.fact_id AS fact_id, 'QuanSatTinhTrang' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   subj.ten AS subject_name,
                                   t.ten AS trait_name, [] AS target_pests, [] AS materials, [] AS avoid_materials,
                                   '' AS dosage_text, '' AS timing_text,
                                   '' AS phase, 0 AS step_order, '' AS summary,
                                   q.gia_tri_min AS gia_tri_min, q.gia_tri_max AS gia_tri_max,
                                   q.canonical_value_min AS canonical_value_min, q.canonical_value_max AS canonical_value_max,
                                   q.canonical_unit AS canonical_unit, q.raw_value AS raw_value,
                                   q.unit_raw AS unit_raw, q.unit_conversion_status AS unit_conversion_status,
                                   q.season AS season, q.conflict_flag AS conflict_flag, false AS generic_untargeted,
                                   coalesce(q.comparison_type, 'absolute') AS comparison_type,
                                   coalesce(q.trait_family, '') AS trait_family,
                                   coalesce(q.ocr_temp_suspect, false) AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, ''), quotes: coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes,
                                   0 AS _branch_prio,
                                   CASE WHEN subj:GiongCay THEN 0 WHEN subj:PhanNhomGiong THEN 1 ELSE 2 END AS _subj_prio
                            UNION ALL
                            MATCH (q:QuanSatTinhTrang)-[:DO_TINH_TRANG|AP_DUNG_TAI|TRONG_DIEU_KIEN|O_GIAI_DOAN]->(c:KhaiNiemMien)
                            WHERE (($use_keys AND c.concept_key IN $entity_keys)
                                   OR (NOT $use_keys AND c.ten IN $names))
                              AND (NOT $has_plant_keys OR NOT c:TinhTrang)
                              AND coalesce(c.source_quarantined, false) = false
                              AND coalesce(q.ocr_temp_suspect, false) = false
                              AND __FACT_SAFE_Q__
                              AND __UNIT_SAFE_FILTER__
                            OPTIONAL MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_QUAN_SAT]->(q)
                            OPTIONAL MATCH (q)-[:DO_TINH_TRANG]->(t:TinhTrang)
                            OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            WHERE __DOC_SAFE__
                              AND __UNIT_SAFE__
                              AND __REL_SAFE_EV__
                            RETURN q.fact_id AS fact_id, 'QuanSatTinhTrang' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   coalesce(subj.ten, '') AS subject_name,
                                   coalesce(t.ten, c.ten, '') AS trait_name, [] AS target_pests, [] AS materials, [] AS avoid_materials,
                                   '' AS dosage_text, '' AS timing_text,
                                   '' AS phase, 0 AS step_order, '' AS summary,
                                   q.gia_tri_min AS gia_tri_min, q.gia_tri_max AS gia_tri_max,
                                   q.canonical_value_min AS canonical_value_min, q.canonical_value_max AS canonical_value_max,
                                   q.canonical_unit AS canonical_unit, q.raw_value AS raw_value,
                                   q.unit_raw AS unit_raw, q.unit_conversion_status AS unit_conversion_status,
                                   q.season AS season, q.conflict_flag AS conflict_flag, false AS generic_untargeted,
                                   coalesce(q.comparison_type, 'absolute') AS comparison_type,
                                   coalesce(q.trait_family, '') AS trait_family,
                                   coalesce(q.ocr_temp_suspect, false) AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, ''), quotes: coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes,
                                   1 AS _branch_prio,
                                   CASE WHEN subj:GiongCay THEN 0 WHEN subj:PhanNhomGiong THEN 1 ELSE 2 END AS _subj_prio
                        }
                        WITH DISTINCT fact_id, fact_type, subject_key, subject_name, trait_name, target_pests,
                               materials, avoid_materials, dosage_text, timing_text, phase, step_order, summary,
                               gia_tri_min, gia_tri_max, canonical_value_min, canonical_value_max, canonical_unit, raw_value, unit_raw, unit_conversion_status,
                               season, conflict_flag, generic_untargeted, comparison_type, trait_family,
                               ocr_temp_suspect, evidence, evidence_quotes, _branch_prio, _subj_prio,
                               CASE WHEN subject_key IN $exact_entity_keys THEN 0 ELSE 1 END AS _exact_prio
                        ORDER BY _exact_prio ASC, _branch_prio ASC, _subj_prio ASC, fact_id ASC
                        WITH _exact_prio, _subj_prio, subject_key,
                             collect({
                                 fact_id: fact_id, fact_type: fact_type, subject_key: subject_key, subject_name: subject_name,
                                 trait_name: trait_name, target_pests: target_pests, materials: materials, avoid_materials: avoid_materials,
                                 dosage_text: dosage_text, timing_text: timing_text, phase: phase, step_order: step_order, summary: summary,
                                 gia_tri_min: gia_tri_min, gia_tri_max: gia_tri_max, canonical_value_min: canonical_value_min,
                                 canonical_value_max: canonical_value_max, canonical_unit: canonical_unit, raw_value: raw_value,
                                 unit_raw: unit_raw, unit_conversion_status: unit_conversion_status, season: season,
                                 conflict_flag: conflict_flag, generic_untargeted: generic_untargeted, comparison_type: comparison_type,
                                 trait_family: trait_family, ocr_temp_suspect: ocr_temp_suspect, evidence: evidence,
                                 evidence_quotes: evidence_quotes
                             })[0..$per_subj_cap] AS _subj_rows
                        ORDER BY _exact_prio ASC, _subj_prio ASC, subject_key ASC
                        UNWIND _subj_rows AS _r
                        RETURN _r.fact_id AS fact_id, _r.fact_type AS fact_type, _r.subject_key AS subject_key, _r.subject_name AS subject_name,
                               _r.trait_name AS trait_name, _r.target_pests AS target_pests, _r.materials AS materials, _r.avoid_materials AS avoid_materials,
                               _r.dosage_text AS dosage_text, _r.timing_text AS timing_text, _r.phase AS phase, _r.step_order AS step_order, _r.summary AS summary,
                               _r.gia_tri_min AS gia_tri_min, _r.gia_tri_max AS gia_tri_max, _r.canonical_value_min AS canonical_value_min,
                               _r.canonical_value_max AS canonical_value_max, _r.canonical_unit AS canonical_unit, _r.raw_value AS raw_value,
                               _r.unit_raw AS unit_raw, _r.unit_conversion_status AS unit_conversion_status, _r.season AS season,
                               _r.conflict_flag AS conflict_flag, _r.generic_untargeted AS generic_untargeted, _r.comparison_type AS comparison_type,
                               _r.trait_family AS trait_family, _r.ocr_temp_suspect AS ocr_temp_suspect, _r.evidence AS evidence,
                               _r.evidence_quotes AS evidence_quotes
                        LIMIT $total_limit
                        """
                        .replace("__UNIT_SAFE_FILTER__", _UNIT_SAFE_FILTER)
                        .replace("__FACT_SAFE_Q__", fact_safe_cypher("q"))
                        .replace("__DOC_SAFE__", doc_safe_cypher("doc"))
                        .replace("__UNIT_SAFE__", unit_safe_cypher("u"))
                        .replace("__REL_SAFE_EV__", rel_safe_cypher("ev")),
                        entity_keys=entity_keys,
                        exact_entity_keys=exact_entity_keys,
                        names=entity_names,
                        use_keys=use_keys,
                        has_plant_keys=has_plant_keys,
                        per_subj_cap=per_subj_obs_cap,
                        total_limit=obs_total_limit,
                    ).data()

                    step_pest_entity_keys = [
                        *entity_keys,
                        *(k for k in parent_crop_keys_neo if k not in entity_keys),
                    ]
                    pest_rows = sess.run(
                        """
                        CALL () {
                            MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_HUONG_DAN_DAC_TRI]->(p:HuongDanDacTri)
                            WHERE (($use_keys AND coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key) IN $entity_keys)
                                   OR (NOT $use_keys AND subj.ten IN $names))
                              AND coalesce(subj.source_quarantined, false) = false
                              AND coalesce(p.generic_untargeted, false) = false
                              AND __FACT_SAFE_P__
                            OPTIONAL MATCH (p)-[:DAC_TRI_CHO]->(sb:SauBenh)
                            OPTIONAL MATCH (p)-[:SU_DUNG_VAT_TU]->(m:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (p)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            WHERE __DOC_SAFE__
                              AND __UNIT_SAFE__
                              AND __REL_SAFE_EV__
                            RETURN p.fact_id AS fact_id, 'HuongDanDacTri' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   subj.ten AS subject_name,
                                   '' AS trait_name, collect(DISTINCT sb.ten) AS target_pests, collect(DISTINCT m.ten) AS materials,
                                   [] AS avoid_materials,
                                   p.dosage_text AS dosage_text, p.timing_text AS timing_text, '' AS phase, 0 AS step_order, '' AS summary,
                                   null AS gia_tri_min, null AS gia_tri_max, '' AS canonical_unit, '' AS raw_value,
                                   '' AS unit_raw, '' AS unit_conversion_status, '' AS season, false AS conflict_flag,
                                   coalesce(p.generic_untargeted, false) AS generic_untargeted,
                                   coalesce(p.regulatory_status, 'standard') AS regulatory_status,
                                   coalesce(p.banned_materials, []) AS banned_materials,
                                   'absolute' AS comparison_type, '' AS trait_family,
                                   false AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, ''), quotes: coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes,
                                   0 AS _branch_prio,
                                   CASE WHEN subj:GiongCay THEN 0 WHEN subj:PhanNhomGiong THEN 1 ELSE 2 END AS _subj_prio
                            UNION ALL
                            MATCH (p:HuongDanDacTri)-[:DAC_TRI_CHO|SU_DUNG_VAT_TU|TRONG_DIEU_KIEN|AP_DUNG_TAI]->(c:KhaiNiemMien)
                            WHERE (($use_keys AND c.concept_key IN $entity_keys)
                                   OR (NOT $use_keys AND c.ten IN $names))
                              AND coalesce(c.source_quarantined, false) = false
                              AND coalesce(p.generic_untargeted, false) = false
                              AND __FACT_SAFE_P__
                            OPTIONAL MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_HUONG_DAN_DAC_TRI]->(p)
                            OPTIONAL MATCH (p)-[:DAC_TRI_CHO]->(sb:SauBenh)
                            OPTIONAL MATCH (p)-[:SU_DUNG_VAT_TU]->(m:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (p)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            WHERE __DOC_SAFE__
                              AND __UNIT_SAFE__
                              AND __REL_SAFE_EV__
                            RETURN p.fact_id AS fact_id, 'HuongDanDacTri' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   coalesce(subj.ten, '') AS subject_name,
                                   '' AS trait_name, collect(DISTINCT sb.ten) AS target_pests, collect(DISTINCT m.ten) AS materials,
                                   [] AS avoid_materials,
                                   p.dosage_text AS dosage_text, p.timing_text AS timing_text, '' AS phase, 0 AS step_order, '' AS summary,
                                   null AS gia_tri_min, null AS gia_tri_max, '' AS canonical_unit, '' AS raw_value,
                                   '' AS unit_raw, '' AS unit_conversion_status, '' AS season, false AS conflict_flag,
                                   coalesce(p.generic_untargeted, false) AS generic_untargeted,
                                   coalesce(p.regulatory_status, 'standard') AS regulatory_status,
                                   coalesce(p.banned_materials, []) AS banned_materials,
                                   'absolute' AS comparison_type, '' AS trait_family,
                                   false AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, ''), quotes: coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes,
                                   1 AS _branch_prio,
                                   CASE WHEN subj:GiongCay THEN 0 WHEN subj:PhanNhomGiong THEN 1 ELSE 2 END AS _subj_prio
                        }
                        WITH DISTINCT fact_id, fact_type, subject_key, subject_name, trait_name, target_pests,
                               materials, avoid_materials, dosage_text, timing_text, phase, step_order, summary,
                               gia_tri_min, gia_tri_max, canonical_unit, raw_value, unit_raw, unit_conversion_status,
                               season, conflict_flag, generic_untargeted, regulatory_status, banned_materials,
                               comparison_type, trait_family,
                               ocr_temp_suspect, evidence, evidence_quotes, _branch_prio, _subj_prio,
                               CASE WHEN subject_key IN $exact_entity_keys THEN 0 ELSE 1 END AS _exact_prio
                        ORDER BY _exact_prio ASC, _branch_prio ASC, _subj_prio ASC, fact_id ASC
                        WITH _exact_prio, _subj_prio, subject_key,
                             collect({
                                 fact_id: fact_id, fact_type: fact_type, subject_key: subject_key, subject_name: subject_name,
                                 trait_name: trait_name, target_pests: target_pests, materials: materials, avoid_materials: avoid_materials,
                                 dosage_text: dosage_text, timing_text: timing_text, phase: phase, step_order: step_order, summary: summary,
                                 gia_tri_min: gia_tri_min, gia_tri_max: gia_tri_max, canonical_unit: canonical_unit, raw_value: raw_value,
                                 unit_raw: unit_raw, unit_conversion_status: unit_conversion_status, season: season,
                                 conflict_flag: conflict_flag, generic_untargeted: generic_untargeted,
                                 regulatory_status: regulatory_status, banned_materials: banned_materials,
                                 comparison_type: comparison_type, trait_family: trait_family, ocr_temp_suspect: ocr_temp_suspect,
                                 evidence: evidence, evidence_quotes: evidence_quotes
                             })[0..$per_subj_cap] AS _subj_rows
                        ORDER BY _exact_prio ASC, _subj_prio ASC, subject_key ASC
                        UNWIND _subj_rows AS _r
                        RETURN _r.fact_id AS fact_id, _r.fact_type AS fact_type, _r.subject_key AS subject_key, _r.subject_name AS subject_name,
                               _r.trait_name AS trait_name, _r.target_pests AS target_pests, _r.materials AS materials, _r.avoid_materials AS avoid_materials,
                               _r.dosage_text AS dosage_text, _r.timing_text AS timing_text, _r.phase AS phase, _r.step_order AS step_order, _r.summary AS summary,
                               _r.gia_tri_min AS gia_tri_min, _r.gia_tri_max AS gia_tri_max, _r.canonical_unit AS canonical_unit, _r.raw_value AS raw_value,
                               _r.unit_raw AS unit_raw, _r.unit_conversion_status AS unit_conversion_status, _r.season AS season,
                               _r.conflict_flag AS conflict_flag, _r.generic_untargeted AS generic_untargeted,
                               _r.regulatory_status AS regulatory_status, _r.banned_materials AS banned_materials,
                               _r.comparison_type AS comparison_type, _r.trait_family AS trait_family, _r.ocr_temp_suspect AS ocr_temp_suspect,
                               _r.evidence AS evidence, _r.evidence_quotes AS evidence_quotes
                        LIMIT $total_limit
                        """
                        .replace("__FACT_SAFE_P__", fact_safe_cypher("p"))
                        .replace("__DOC_SAFE__", doc_safe_cypher("doc"))
                        .replace("__UNIT_SAFE__", unit_safe_cypher("u"))
                        .replace("__REL_SAFE_EV__", rel_safe_cypher("ev")),
                        entity_keys=step_pest_entity_keys,
                        exact_entity_keys=exact_entity_keys,
                        names=entity_names,
                        use_keys=use_keys,
                        per_subj_cap=per_subj_step_pest_cap,
                        total_limit=step_pest_total_limit,
                    ).data()

                    step_rows = sess.run(
                        """
                        CALL () {
                            MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_BUOC_CANH_TAC]->(s:BuocCanhTac)
                            WHERE (($use_keys AND coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key) IN $entity_keys)
                                   OR (NOT $use_keys AND subj.ten IN $names))
                              AND coalesce(subj.source_quarantined, false) = false
                              AND coalesce(s.ocr_temp_suspect, false) = false
                              AND __FACT_SAFE_S__
                            OPTIONAL MATCH (s)-[:SU_DUNG_VAT_TU]->(m:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (s)-[:TRANH_VAT_TU]->(am:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (s)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            WHERE __DOC_SAFE__
                              AND __UNIT_SAFE__
                              AND __REL_SAFE_EV__
                            RETURN s.fact_id AS fact_id, 'BuocCanhTac' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   subj.ten AS subject_name,
                                   '' AS trait_name, [] AS target_pests, collect(DISTINCT m.ten) AS materials,
                                   collect(DISTINCT am.ten) AS avoid_materials,
                                   '' AS dosage_text, '' AS timing_text,
                                   s.phase AS phase, s.step_order AS step_order, s.summary AS summary,
                                   null AS gia_tri_min, null AS gia_tri_max, '' AS canonical_unit, '' AS raw_value,
                                   '' AS unit_raw, '' AS unit_conversion_status, '' AS season, false AS conflict_flag,
                                   false AS generic_untargeted,
                                   coalesce(s.regulatory_status, 'standard') AS regulatory_status,
                                   coalesce(s.banned_materials, []) AS banned_materials,
                                   'absolute' AS comparison_type, '' AS trait_family,
                                   coalesce(s.ocr_temp_suspect, false) AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, ''), quotes: coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes,
                                   0 AS _branch_prio,
                                   CASE WHEN subj:GiongCay THEN 0 WHEN subj:PhanNhomGiong THEN 1 ELSE 2 END AS _subj_prio
                            UNION ALL
                            MATCH (s:BuocCanhTac)-[:SU_DUNG_VAT_TU|TRANH_VAT_TU|AP_DUNG_TAI|TRONG_DIEU_KIEN|O_GIAI_DOAN]->(c:KhaiNiemMien)
                            WHERE (($use_keys AND c.concept_key IN $entity_keys)
                                   OR (NOT $use_keys AND c.ten IN $names))
                              AND coalesce(c.source_quarantined, false) = false
                              AND coalesce(s.ocr_temp_suspect, false) = false
                              AND __FACT_SAFE_S__
                            OPTIONAL MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_BUOC_CANH_TAC]->(s)
                            OPTIONAL MATCH (s)-[:SU_DUNG_VAT_TU]->(m:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (s)-[:TRANH_VAT_TU]->(am:SanPhamVatTu|HoatChatDuongChat)
                            OPTIONAL MATCH (s)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                            WHERE __DOC_SAFE__
                              AND __UNIT_SAFE__
                              AND __REL_SAFE_EV__
                            RETURN s.fact_id AS fact_id, 'BuocCanhTac' AS fact_type,
                                   coalesce(subj.crop_key, subj.variety_key, subj.concept_key, subj.key, subj.taxon_key, '') AS subject_key,
                                   coalesce(subj.ten, '') AS subject_name,
                                   '' AS trait_name, [] AS target_pests, collect(DISTINCT m.ten) AS materials,
                                   collect(DISTINCT am.ten) AS avoid_materials,
                                   '' AS dosage_text, '' AS timing_text,
                                   s.phase AS phase, s.step_order AS step_order, s.summary AS summary,
                                   null AS gia_tri_min, null AS gia_tri_max, '' AS canonical_unit, '' AS raw_value,
                                   '' AS unit_raw, '' AS unit_conversion_status, '' AS season, false AS conflict_flag,
                                   false AS generic_untargeted,
                                   coalesce(s.regulatory_status, 'standard') AS regulatory_status,
                                   coalesce(s.banned_materials, []) AS banned_materials,
                                   'absolute' AS comparison_type, '' AS trait_family,
                                   coalesce(s.ocr_temp_suspect, false) AS ocr_temp_suspect,
                                   collect(DISTINCT {unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, ''), quotes: coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)}) AS evidence,
                                   reduce(acc = [], qs IN collect(DISTINCT coalesce(ev.evidence_quotes, CASE WHEN ev.quote IS NULL THEN [] ELSE [ev.quote] END)) | acc + [q_item IN qs WHERE q_item IS NOT NULL AND NOT q_item IN acc]) AS evidence_quotes,
                                   1 AS _branch_prio,
                                   CASE WHEN subj:GiongCay THEN 0 WHEN subj:PhanNhomGiong THEN 1 ELSE 2 END AS _subj_prio
                        }
                        WITH DISTINCT fact_id, fact_type, subject_key, subject_name, trait_name, target_pests,
                               materials, avoid_materials, dosage_text, timing_text, phase, step_order, summary,
                               gia_tri_min, gia_tri_max, canonical_unit, raw_value, unit_raw, unit_conversion_status,
                               season, conflict_flag, generic_untargeted, regulatory_status, banned_materials,
                               comparison_type, trait_family,
                               ocr_temp_suspect, evidence, evidence_quotes, _branch_prio, _subj_prio,
                               CASE WHEN subject_key IN $exact_entity_keys THEN 0 ELSE 1 END AS _exact_prio
                        ORDER BY _exact_prio ASC, _branch_prio ASC, _subj_prio ASC, fact_id ASC
                        WITH _exact_prio, _subj_prio, subject_key,
                             collect({
                                 fact_id: fact_id, fact_type: fact_type, subject_key: subject_key, subject_name: subject_name,
                                 trait_name: trait_name, target_pests: target_pests, materials: materials, avoid_materials: avoid_materials,
                                 dosage_text: dosage_text, timing_text: timing_text, phase: phase, step_order: step_order, summary: summary,
                                 gia_tri_min: gia_tri_min, gia_tri_max: gia_tri_max, canonical_unit: canonical_unit, raw_value: raw_value,
                                 unit_raw: unit_raw, unit_conversion_status: unit_conversion_status, season: season,
                                 conflict_flag: conflict_flag, generic_untargeted: generic_untargeted,
                                 regulatory_status: regulatory_status, banned_materials: banned_materials,
                                 comparison_type: comparison_type, trait_family: trait_family, ocr_temp_suspect: ocr_temp_suspect,
                                 evidence: evidence, evidence_quotes: evidence_quotes
                             })[0..$per_subj_cap] AS _subj_rows
                        ORDER BY _exact_prio ASC, _subj_prio ASC, subject_key ASC
                        UNWIND _subj_rows AS _r
                        RETURN _r.fact_id AS fact_id, _r.fact_type AS fact_type, _r.subject_key AS subject_key, _r.subject_name AS subject_name,
                               _r.trait_name AS trait_name, _r.target_pests AS target_pests, _r.materials AS materials, _r.avoid_materials AS avoid_materials,
                               _r.dosage_text AS dosage_text, _r.timing_text AS timing_text, _r.phase AS phase, _r.step_order AS step_order, _r.summary AS summary,
                               _r.gia_tri_min AS gia_tri_min, _r.gia_tri_max AS gia_tri_max, _r.canonical_unit AS canonical_unit, _r.raw_value AS raw_value,
                               _r.unit_raw AS unit_raw, _r.unit_conversion_status AS unit_conversion_status, _r.season AS season,
                               _r.conflict_flag AS conflict_flag, _r.generic_untargeted AS generic_untargeted,
                               _r.regulatory_status AS regulatory_status, _r.banned_materials AS banned_materials,
                               _r.comparison_type AS comparison_type, _r.trait_family AS trait_family, _r.ocr_temp_suspect AS ocr_temp_suspect,
                               _r.evidence AS evidence, _r.evidence_quotes AS evidence_quotes
                        LIMIT $total_limit
                        """
                        .replace("__FACT_SAFE_S__", fact_safe_cypher("s"))
                        .replace("__DOC_SAFE__", doc_safe_cypher("doc"))
                        .replace("__UNIT_SAFE__", unit_safe_cypher("u"))
                        .replace("__REL_SAFE_EV__", rel_safe_cypher("ev")),
                        entity_keys=step_pest_entity_keys,
                        exact_entity_keys=exact_entity_keys,
                        names=entity_names,
                        use_keys=use_keys,
                        per_subj_cap=per_subj_step_pest_cap,
                        total_limit=step_pest_total_limit,
                    ).data()

                    facts_by_id: dict[str, dict[str, Any]] = {}
                    for row in [*obs_rows, *pest_rows, *step_rows]:
                        fid = row.get("fact_id")
                        if fid and fid not in facts_by_id:
                            facts_by_id[fid] = row
                    facts = list(facts_by_id.values())

                    q_norm_br_neo = norm_vi_key(query)
                    from wikicrop_kg.graph.semantic_router import detect_query_aspects_semantic

                    sem_aspects_neo = {
                        a for a, _s in detect_query_aspects_semantic(query, embed_fn=self._semantic_embed_fn())
                    }
                    _has_open_list_or_cross_neo = bool(
                        sem_aspects_neo & {"cropping_system", "taxonomy", "origin_author", "variety_catalog"}
                    ) or any(
                        k in q_norm_br_neo
                        for k in (
                            "luân canh", "xen canh", "cùng họ", "cùng chi",
                            "cùng nguồn gốc", "cùng xuất xứ", "kế nhiệm",
                            "thay thế", "đối chứng", "giống nào", "những giống", "các giống",
                        )
                    )
                    _has_compare_neo = any(k in q_norm_br_neo for k in ("so sánh", "đối chiếu"))
                    is_list_or_cross_neo = _has_open_list_or_cross_neo or (
                        _has_compare_neo and len(primary_var_keys_neo) < 2
                    )
                    wants_pedigree_neo = any(
                        k in q_norm_br_neo
                        for k in ("nguồn gốc", "xuất xứ", "lai tạo", "phả hệ", "cùng nguồn gốc", "cùng xuất xứ")
                    )
                    parent_crop_set_neo = set(parent_crop_keys_neo)
                    primary_anchor_keys_neo = [
                        str(e.get("entity_key") or "")
                        for e in entities
                        if e.get("entity_key")
                        and e.get("exact_match")
                        and any(lbl in {"GiongCay", "HoatChatDuongChat", "SanPhamVatTu", "SauBenh", "CayTrong", "PhanNhomGiong"} for lbl in _entity_labels(e))
                    ]
                    rel_entity_keys_neo = (
                        [k for k in entity_keys if k not in parent_crop_set_neo]
                        if (primary_var_keys_neo and not is_list_or_cross_neo)
                        else entity_keys
                    ) or entity_keys
                    relationships = sess.run(
                        f"""
                        MATCH (a:ThucTheCayTrong|KhaiNiemMien)-[r]->(b:ThucTheCayTrong|KhaiNiemMien)
                        WHERE (($use_keys AND coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) IN $entity_keys)
                               OR (NOT $use_keys AND a.ten IN $names))
                          AND b.ten IS NOT NULL
                          AND coalesce(a.source_quarantined, false) = false
                          AND coalesce(b.source_quarantined, false) = false
                          AND NOT coalesce(a.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                          AND NOT coalesce(b.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                          AND {rel_safe_cypher("r")}
                          AND NOT type(r) IN ['MO_TA_TRONG', 'TOM_TAT', 'CO_QUAN_SAT', 'CO_HUONG_DAN_DAC_TRI', 'CO_BUOC_CANH_TAC', 'CHUNG_MINH_BOI', 'CO_DOAN_VAN', 'TAO_BOI']
                        RETURN labels(a) AS src_labels,
                               coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) AS src_key,
                               a.ten AS src_name, type(r) AS rel_type, labels(b) AS dst_labels,
                               coalesce(b.crop_key, b.variety_key, b.concept_key, b.key, b.taxon_key) AS dst_key,
                               b.ten AS dst_name, properties(r) AS props
                        UNION
                        MATCH (b:ThucTheCayTrong|KhaiNiemMien)-[r]->(a:ThucTheCayTrong|KhaiNiemMien)
                        WHERE (($use_keys AND coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) IN $entity_keys)
                               OR (NOT $use_keys AND a.ten IN $names))
                          AND b.ten IS NOT NULL
                          AND coalesce(a.source_quarantined, false) = false
                          AND coalesce(b.source_quarantined, false) = false
                          AND NOT coalesce(a.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                          AND NOT coalesce(b.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                          AND {rel_safe_cypher("r")}
                          AND NOT type(r) IN ['MO_TA_TRONG', 'TOM_TAT', 'CO_QUAN_SAT', 'CO_HUONG_DAN_DAC_TRI', 'CO_BUOC_CANH_TAC', 'CHUNG_MINH_BOI', 'CO_DOAN_VAN', 'TAO_BOI']
                        RETURN labels(b) AS src_labels,
                               coalesce(b.crop_key, b.variety_key, b.concept_key, b.key, b.taxon_key) AS src_key,
                               b.ten AS src_name, type(r) AS rel_type, labels(a) AS dst_labels,
                               coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) AS dst_key,
                               a.ten AS dst_name, properties(r) AS props
                        LIMIT 500
                        """,
                        entity_keys=rel_entity_keys_neo,
                        names=entity_names,
                        use_keys=use_keys,
                    ).data()
                    primary_anchor_set_neo = set(primary_anchor_keys_neo)
                    for r_direct in relationships:
                        if str(r_direct.get("src_key") or "") in primary_anchor_set_neo or str(r_direct.get("dst_key") or "") in primary_anchor_set_neo:
                            r_direct["_hop_boost"] = 1.6

                    # Mở rộng 2-hop có chọn lọc khi hỏi thay thế vật tư hoặc theo họ/chi thực vật
                    q_toks_neo = set(_content_tokens(query))
                    has_mat = any("SanPhamVatTu" in (e.get("nhan") or []) or "HoatChatDuongChat" in (e.get("nhan") or []) for e in entities)
                    if has_mat or (q_toks_neo & {"thay", "thế", "tương", "đương", "hoạt", "chất", "dưỡng"}):
                        sub_rels = sess.run(
                            f"""
                            MATCH (p1:SanPhamVatTu)-[r1:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]->(hc:HoatChatDuongChat)<-[r2:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]-(p2:SanPhamVatTu)
                            WHERE (($use_keys AND (p1.concept_key IN $entity_keys OR hc.concept_key IN $entity_keys))
                                   OR (NOT $use_keys AND (p1.ten IN $names OR hc.ten IN $names)))
                              AND p1 <> p2
                              AND {rel_safe_cypher("r1")}
                              AND {rel_safe_cypher("r2")}
                            RETURN labels(p2) AS src_labels, p2.concept_key AS src_key, p2.ten AS src_name,
                                   type(r2) AS rel_type, labels(hc) AS dst_labels, hc.concept_key AS dst_key,
                                   hc.ten AS dst_name, properties(r2) AS props
                            LIMIT 300
                            """,
                            entity_keys=entity_keys,
                            names=entity_names,
                            use_keys=use_keys,
                        ).data()
                        relationships.extend(sub_rels)
                    has_tax = any("PhanLoaiSinhHoc" in (e.get("nhan") or []) and str(e.get("entity_key") or "") not in {"taxon:plantae", "phanloaisinhhoc:plantae"} for e in entities)
                    tax_flags_neo = has_taxonomy_query_intent(query)
                    if has_tax or tax_flags_neo["is_tax"]:
                        tax_rels = sess.run(
                            """
                            MATCH (c:CayTrong|GiongCay)<-[:BAO_GOM*0..3]-(root:CayTrong|GiongCay)-[:THUOC_PHAN_LOAI]->(leaf:PhanLoaiSinhHoc)<-[:BAO_GOM*0..8]-(t:PhanLoaiSinhHoc)
                            WHERE NOT coalesce(t.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                              AND (
                                ($use_keys AND (t.taxon_key IN $entity_keys OR leaf.taxon_key IN $entity_keys OR coalesce(root.crop_key, root.variety_key) IN $entity_keys OR coalesce(c.crop_key, c.variety_key) IN $entity_keys))
                                OR (NOT $use_keys AND (t.ten IN $names OR leaf.ten IN $names OR root.ten IN $names OR c.ten IN $names))
                              )
                            RETURN labels(root) AS src_labels,
                                   coalesce(root.crop_key, root.variety_key) AS src_key,
                                   root.ten AS src_name, 'THUOC_PHAN_LOAI' AS rel_type,
                                   labels(t) AS dst_labels, t.taxon_key AS dst_key,
                                   t.ten AS dst_name, coalesce(t.rank, '') AS dst_rank, {} AS props
                            LIMIT 300
                            """,
                            entity_keys=entity_keys,
                            names=entity_names,
                            use_keys=use_keys,
                        ).data()
                        wanted_ranks_neo: set[str] = set()
                        if tax_flags_neo["ask_ho"] or tax_flags_neo["ask_phan_loai"]:
                            wanted_ranks_neo.add("ho")
                        if tax_flags_neo["ask_chi"] or tax_flags_neo["ask_phan_loai"]:
                            wanted_ranks_neo.add("chi")
                        if tax_flags_neo["ask_bo"] or tax_flags_neo["ask_phan_loai"]:
                            wanted_ranks_neo.add("bo")
                        for tr in tax_rels:
                            dk = str(tr.get("dst_key") or "")
                            parts_tr = dk.split(":", 2)
                            t_rank = str(tr.get("dst_rank") or "").strip().lower()
                            if not t_rank:
                                t_rank = parts_tr[1] if len(parts_tr) >= 3 else infer_taxon_rank(str(tr.get("dst_name") or ""))
                            boost_val = 4.8 if (t_rank in wanted_ranks_neo) else (4.4 if has_tax or len(wanted_ranks_neo) > 0 else 2.0)
                            relationships.append({**tr, "_hop_boost": boost_val})
                    if tax_flags_neo["ask_nhom"]:
                        grp_rels = sess.run(
                            """
                            MATCH (g:NhomCay|PhanNhomGiong)-[r:BAO_GOM]->(c:CayTrong|GiongCay)
                            WHERE ($use_keys AND (coalesce(c.crop_key, c.variety_key) IN $entity_keys OR g.key IN $entity_keys))
                               OR (NOT $use_keys AND (c.ten IN $names OR g.ten IN $names))
                            RETURN labels(g) AS src_labels, g.key AS src_key, g.ten AS src_name,
                                   type(r) AS rel_type, labels(c) AS dst_labels,
                                   coalesce(c.crop_key, c.variety_key) AS dst_key,
                                   c.ten AS dst_name, properties(r) AS props
                            LIMIT 300
                            """,
                            entity_keys=entity_keys,
                            names=entity_names,
                            use_keys=use_keys,
                        ).data()
                        for gr in grp_rels:
                            relationships.append({**gr, "_hop_boost": 4.6})

                    # Mở rộng bắc cầu 1-2 hop có kiểm soát (chỉ bung 2-hop khi có >= 2 thực thể đích khác nhau không phải cây cha/tính trạng
                    # hoặc ý định xuyên cây/cùng họ/luân canh — tránh kéo giống anh em không liên quan như Lúa HD16/OM8)
                    non_parent_focus_neo = [
                        k for k in entity_keys
                        if k not in parent_crop_set_neo and not str(k).startswith(("trait:", "tinhtrang:"))
                    ]
                    _single_variety_focus_neo = False
                    if len(non_parent_focus_neo) == 1:
                        _single_k_neo = str(non_parent_focus_neo[0] or "")
                        _single_variety_focus_neo = _single_k_neo.lower().startswith(("variety:", "giongcay:")) or any(
                            str(e.get("entity_key") or "") == _single_k_neo and "GiongCay" in _entity_labels(e)
                            for e in entities
                        )
                    _bridge_cues_neo = (
                        "luan canh", "xen canh", "cung ho", "cung chi", "cung nguon goc",
                        "cung xuat xu", "ke nhiem", "thay the", "so sanh", "doi chieu",
                        "goc ghep", "chan gio", "moi gioi", "truyen",
                        "hoat chat", "nguon goc", "phan nhom",
                    )
                    if not _single_variety_focus_neo:
                        _bridge_cues_neo = (*_bridge_cues_neo, "trieu chung")
                    q_fold_br_neo = fold_text(q_norm_br_neo)
                    explicit_bridge_intent_neo = bool(
                        sem_aspects_neo & {"taxonomy", "origin_author"}
                    ) or any(
                        cue in q_fold_br_neo
                        for cue in _bridge_cues_neo
                    )
                    allow_2hop_neo = bool(len(non_parent_focus_neo) >= 2 or explicit_bridge_intent_neo)
                    if parent_crop_keys_neo:
                        # Chỉ kéo bệnh hại / hướng dẫn / phân loại từ cây cha (không bung giống anh em)
                        p_rel_rows = sess.run(
                            f"""
                            MATCH (c:CayTrong)-[r:BI_HAI_BOI|THUOC_PHAN_LOAI|KHANG|CHONG_CHIU|NHIEM|LUAN_CANH_VOI|XEN_CANH_VOI|THICH_HOP_VOI|NHAY_CAM_VOI|LAM_GOC_GHEP_CHO|HO_TRO_CHAN_GIO]-(b)
                            WHERE c.crop_key IN $pkeys
                              AND b.ten IS NOT NULL
                              AND coalesce(b.source_quarantined, false) = false
                              AND NOT coalesce(b.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                              AND {rel_safe_cypher("r")}
                            RETURN labels(startNode(r)) AS src_labels,
                                   coalesce(startNode(r).crop_key, startNode(r).variety_key, startNode(r).concept_key, startNode(r).key, startNode(r).taxon_key) AS src_key,
                                   startNode(r).ten AS src_name, type(r) AS rel_type,
                                   labels(endNode(r)) AS dst_labels,
                                   coalesce(endNode(r).crop_key, endNode(r).variety_key, endNode(r).concept_key, endNode(r).taxon_key, endNode(r).key) AS dst_key,
                                   endNode(r).ten AS dst_name, properties(r) AS props
                            LIMIT 200
                            """,
                            pkeys=parent_crop_keys_neo,
                        ).data()
                        for pr_row in p_rel_rows:
                            relationships.append({**pr_row, "_hop_boost": 1.0})
                    if (non_parent_focus_neo or entity_names) and allow_2hop_neo:
                        bridge_rows = sess.run(
                            """
                            MATCH (a:ThucTheCayTrong|KhaiNiemMien)-[r:DAC_TRI_CHO|SU_DUNG_VAT_TU|CO_KY_CHU_PHU|BAO_GOM|THUOC_PHAN_LOAI|BI_HAI_BOI|KHANG|CHUA_HOAT_CHAT|LUAN_CANH_VOI|CO_XUAT_XU_TU|DUOC_CHON_TAO_BOI|THICH_NGHI_TAI|PHAT_SINH_TAI|NHAY_CAM_VOI|CO_NGUON_GOC_TU|CUNG_CAP_DUONG_CHAT|CO_GIAI_DOAN|CO_BO_PHAN|O_GIAI_DOAN|CO_TRIEU_CHUNG|DOI_CHUNG_VOI|XEN_CANH_VOI|LAM_GOC_GHEP_CHO|HO_TRO_CHAN_GIO|KE_NHIEM|TRUYEN_BOI]-(b:ThucTheCayTrong|KhaiNiemMien)
                            WHERE (($use_keys AND coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) IN $entity_keys)
                                   OR (NOT $use_keys AND a.ten IN $names))
                              AND b.ten IS NOT NULL
                              AND coalesce(b.source_quarantined, false) = false
                              AND NOT coalesce(b.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                              AND __REL_SAFE_R__
                              AND COUNT { (b)-[]-() } <= 50
                            WITH b, r, a
                            MATCH (b)-[r2:DAC_TRI_CHO|SU_DUNG_VAT_TU|CO_KY_CHU_PHU|BAO_GOM|THUOC_PHAN_LOAI|BI_HAI_BOI|KHANG|CHUA_HOAT_CHAT|LUAN_CANH_VOI|CO_XUAT_XU_TU|DUOC_CHON_TAO_BOI|THICH_NGHI_TAI|PHAT_SINH_TAI|NHAY_CAM_VOI|CO_NGUON_GOC_TU|CUNG_CAP_DUONG_CHAT|CO_GIAI_DOAN|CO_BO_PHAN|O_GIAI_DOAN|CO_TRIEU_CHUNG|DOI_CHUNG_VOI|XEN_CANH_VOI|LAM_GOC_GHEP_CHO|HO_TRO_CHAN_GIO|KE_NHIEM|TRUYEN_BOI]-(c:ThucTheCayTrong|KhaiNiemMien)
                            WHERE c <> a AND c.ten IS NOT NULL
                              AND coalesce(c.source_quarantined, false) = false
                              AND NOT coalesce(c.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                              AND __REL_SAFE_R2__
                              AND ($wants_pedigree OR NOT (type(r) = 'BAO_GOM' AND 'GiongCay' IN labels(b) AND type(r2) = 'CO_NGUON_GOC_TU'))
                              AND (
                                NOT (type(r) = 'BAO_GOM' AND 'CayTrong' IN labels(b) AND 'GiongCay' IN labels(c))
                                OR ($use_keys AND coalesce(c.crop_key, c.variety_key, c.concept_key, c.key, c.taxon_key) IN $entity_keys)
                                OR (NOT $use_keys AND c.ten IN $names)
                              )
                            WITH a, b, c, r, r2,
                                 CASE
                                   WHEN $multi_focus AND (
                                     ($use_keys AND coalesce(c.crop_key, c.variety_key, c.concept_key, c.key, c.taxon_key) IN $entity_keys)
                                     OR (NOT $use_keys AND c.ten IN $names)
                                   ) THEN 0
                                   WHEN type(r) IN ['THUOC_PHAN_LOAI', 'LUAN_CANH_VOI', 'XEN_CANH_VOI', 'CHUA_HOAT_CHAT', 'CUNG_CAP_DUONG_CHAT', 'DUOC_CHON_TAO_BOI', 'CO_XUAT_XU_TU', 'LAM_GOC_GHEP_CHO', 'TRUYEN_BOI', 'DAC_TRI_CHO', 'DOI_CHUNG_VOI', 'KE_NHIEM', 'HO_TRO_CHAN_GIO']
                                        AND type(r2) IN ['THUOC_PHAN_LOAI', 'LUAN_CANH_VOI', 'XEN_CANH_VOI', 'CHUA_HOAT_CHAT', 'CUNG_CAP_DUONG_CHAT', 'DUOC_CHON_TAO_BOI', 'CO_XUAT_XU_TU', 'LAM_GOC_GHEP_CHO', 'TRUYEN_BOI', 'DAC_TRI_CHO', 'DOI_CHUNG_VOI', 'KE_NHIEM', 'HO_TRO_CHAN_GIO'] THEN 1
                                   ELSE 2
                                 END AS _bridge_prio
                            ORDER BY _bridge_prio ASC
                            RETURN labels(startNode(r)) AS hop1_src_labels,
                                   coalesce(startNode(r).crop_key, startNode(r).variety_key, startNode(r).concept_key, startNode(r).key, startNode(r).taxon_key) AS hop1_src_key,
                                   startNode(r).ten AS hop1_src_name,
                                   type(r) AS hop1_rel_type,
                                   labels(endNode(r)) AS hop1_dst_labels,
                                   coalesce(endNode(r).crop_key, endNode(r).variety_key, endNode(r).concept_key, endNode(r).key, endNode(r).taxon_key) AS hop1_dst_key,
                                   endNode(r).ten AS hop1_dst_name,
                                   properties(r) AS hop1_props,
                                   labels(startNode(r2)) AS src_labels,
                                   coalesce(startNode(r2).crop_key, startNode(r2).variety_key, startNode(r2).concept_key, startNode(r2).key, startNode(r2).taxon_key) AS src_key,
                                   startNode(r2).ten AS src_name,
                                   type(r2) AS rel_type,
                                   labels(endNode(r2)) AS dst_labels,
                                   coalesce(endNode(r2).crop_key, endNode(r2).variety_key, endNode(r2).concept_key, endNode(r2).key, endNode(r2).taxon_key) AS dst_key,
                                   endNode(r2).ten AS dst_name,
                                   properties(r2) AS props
                            LIMIT 100
                            """
                            .replace("__REL_SAFE_R__", rel_safe_cypher("r"))
                            .replace("__REL_SAFE_R2__", rel_safe_cypher("r2")),
                            entity_keys=non_parent_focus_neo or entity_keys,
                            names=entity_names,
                            use_keys=use_keys,
                            wants_pedigree=wants_pedigree_neo,
                            multi_focus=len(non_parent_focus_neo) >= 2,
                        ).data()
                        bridge_boost = 2.0 if explicit_bridge_intent_neo else 0.6
                        for br in bridge_rows:
                            if br.get("hop1_rel_type") and br.get("hop1_src_key") and br.get("hop1_dst_key"):
                                relationships.append({
                                    "src_labels": br.get("hop1_src_labels"),
                                    "src_key": br.get("hop1_src_key"),
                                    "src_name": br.get("hop1_src_name"),
                                    "rel_type": br.get("hop1_rel_type"),
                                    "dst_labels": br.get("hop1_dst_labels"),
                                    "dst_key": br.get("hop1_dst_key"),
                                    "dst_name": br.get("hop1_dst_name"),
                                    "props": br.get("hop1_props"),
                                    "_hop_boost": bridge_boost,
                                })
                            relationships.append({
                                "src_labels": br.get("src_labels"),
                                "src_key": br.get("src_key"),
                                "src_name": br.get("src_name"),
                                "rel_type": br.get("rel_type"),
                                "dst_labels": br.get("dst_labels"),
                                "dst_key": br.get("dst_key"),
                                "dst_name": br.get("dst_name"),
                                "props": br.get("props"),
                                "_hop_boost": bridge_boost,
                            })

            focused_ents_neo = [
                e
                for e in entities
                if e.get("exact_match")
                and any(
                    lbl in {"GiongCay", "CayTrong", "PhanNhomGiong"}
                    for lbl in _entity_labels(e)
                )
            ]
            focus_subj_keys_neo: set[str] = {
                str(e.get("entity_key") or "")
                for e in focused_ents_neo
                if e.get("entity_key")
            }
            focus_subj_norm_to_key_neo: dict[str, str] = {}
            focus_subj_norms_neo: set[str] = set()
            for e in focused_ents_neo:
                ek_fn = str(e.get("entity_key") or "")
                for nm in [e.get("ten"), e.get("ten_chinh"), *(e.get("cach_goi") or [])]:
                    nn = norm_vi_key(str(nm or ""))
                    if nn:
                        focus_subj_norms_neo.add(nn)
                        if ek_fn:
                            focus_subj_norm_to_key_neo.setdefault(nn, ek_fn)
            # Chỉ scope mạnh khi có thực thể cây/giống được neo rõ (tránh xóa sạch facts trên truy vấn chỉ hỏi sâu bệnh/hoạt chất/vật tư)
            scope_to_focus_neo = bool(focus_subj_keys_neo)

            if text_units:
                seen_neo_fids = {f.get("fact_id") for f in facts if f.get("fact_id")}
                for tu in text_units:
                    if tu.get("source_quarantined"):
                        continue
                    for linked in tu.get("du_kien_lien_ket") or []:
                        if not isinstance(linked, dict) or linked.get("source_quarantined"):
                            continue
                        lfid = linked.get("fact_id")
                        if not lfid or lfid in seen_neo_fids:
                            continue
                        f_labels = set(linked.get("fact_labels") or [])
                        if "HuongDanDacTri" in f_labels or str(lfid).startswith("pest:"):
                            continue
                        # V7 fail-closed: kiểm chứng linked["subject"] khớp focused entities TRƯỚC khi nạp vào facts
                        linked_subj_raw = str(linked.get("subject") or "").strip()
                        linked_subj_norm = norm_vi_key(linked_subj_raw)
                        linked_subj_key = str(linked.get("subject_key") or "").strip() or focus_subj_norm_to_key_neo.get(linked_subj_norm, "")
                        if scope_to_focus_neo:
                            matches_focus = bool(
                                (linked_subj_key and linked_subj_key in focus_subj_keys_neo)
                                or (linked_subj_norm and linked_subj_norm in focus_subj_norms_neo)
                            )
                            if not matches_focus:
                                continue
                        seen_neo_fids.add(lfid)
                        q_str = re.sub(r"\s+", " ", re.sub(r"\*{1,2}", " ", str(linked.get("quote") or ""))).strip()
                        facts.append({
                            "fact_id": lfid,
                            "fact_type": "BuocCanhTac" if ("BuocCanhTac" in f_labels or str(lfid).startswith("step:")) else "QuanSatTinhTrang",
                            "subject_key": linked_subj_key,
                            "subject_name": linked_subj_raw,
                            "summary": q_str,
                            "source_quarantined": bool(linked.get("source_quarantined", False)),
                            "regulatory_status": linked.get("regulatory_status", "standard"),
                            "banned_materials": list(linked.get("banned_materials") or []),
                            "evidence": [{"unit_id": tu.get("chunk_id") or "", "page_title": tu.get("trang_nguon") or "", "quote": q_str}],
                        })
            facts = _filter_quarantined_facts(facts)
            if facts:
                multi_subj_cnt = len(_distinct_matched_crop_subjects(query, entities))
                top_k_eff = max(30, multi_subj_cnt * 15) if multi_subj_cnt >= 2 else 30
                _q_wants_parent_bct_neo = bool(parent_crop_keys_neo) and (
                    bool(_detect_phase_intents(query))
                    or any(
                        k in q_norm_br_neo
                        for k in (
                            "trồng xen", "xen canh", "xen với", "luân canh",
                            "gốc ghép", "chắn gió", "sâu", "bệnh", "phòng trừ",
                        )
                    )
                )
                eff_focus_keys_neo = (
                    (focus_subj_keys_neo | set(parent_crop_keys_neo))
                    if _q_wants_parent_bct_neo
                    else focus_subj_keys_neo
                )
                facts = score_and_filter_facts(
                    query,
                    facts,
                    entities,
                    text_units,
                    top_k_facts=top_k_eff,
                    focus_subj_keys=eff_focus_keys_neo if scope_to_focus_neo else None,
                    scope_to_focus=scope_to_focus_neo,
                )
                facts = _filter_quarantined_facts(facts)
            if relationships:
                dedup_rels: list[dict[str, Any]] = []
                seen_ridx: dict[tuple[str, str, str], int] = {}
                for r in relationships:
                    sig = (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                    if sig not in seen_ridx:
                        seen_ridx[sig] = len(dedup_rels)
                        dedup_rels.append(r)
                    else:
                        idx_ex = seen_ridx[sig]
                        if float(r.get("_hop_boost", 0.0) or 0.0) > float(dedup_rels[idx_ex].get("_hop_boost", 0.0) or 0.0):
                            dedup_rels[idx_ex] = r
                relationships = score_and_sort_relationships(query, dedup_rels, entities, top_k_rels=None)

            neo_catalog = self._get_neo4j_kg_catalog(sess)
            # v7 fail-closed stub isolation parity on Neo4j branch
            _stub_domain_lbls_neo = {"CayTrong", "GiongCay", "PhanNhomGiong"}
            _exact_domain_ents_neo = [
                e
                for e in entities
                if bool(e.get("exact_match")) and any(lbl in _stub_domain_lbls_neo for lbl in _entity_labels(e))
            ]
            _has_exact_full_domain_neo = any(
                str(e.get("coverage_status") or "").strip() == "full"
                or bool(e.get("has_dedicated_page", False))
                or (isinstance(e.get("fact_count"), int) and int(e["fact_count"]) > 0)
                for e in _exact_domain_ents_neo
            )
            _exact_stub_ents_neo = [
                e
                for e in _exact_domain_ents_neo
                if str(e.get("coverage_status") or "").strip() in {"mention_only", "stub_empty"}
            ]
            _stub_is_ood_partial_neo = bool(
                _exact_stub_ents_neo
                and not _has_exact_full_domain_neo
                and self._stub_is_partial_match_of_ood_plant(query, _exact_stub_ents_neo, {"_kg_catalog": neo_catalog})
            )
            if _exact_stub_ents_neo and not _has_exact_full_domain_neo and not _stub_is_ood_partial_neo:
                _stub_keys_neo = {str(e.get("entity_key") or "") for e in _exact_stub_ents_neo if e.get("entity_key")}
                _stub_norms_neo = {
                    norm_vi_key(str(nm or ""))
                    for e in _exact_stub_ents_neo
                    for nm in [e.get("ten"), e.get("ten_chinh"), *(e.get("cach_goi") or [])]
                    if norm_vi_key(str(nm or ""))
                }
                entities = list(_exact_stub_ents_neo)
                facts = [f for f in facts if str(f.get("subject_key") or "") in _stub_keys_neo]
                relationships = [
                    r
                    for r in relationships
                    if not r.get("inferred_page_context")
                    and not r.get("source_quarantined")
                    and (
                        str(r.get("src_key") or "") in _stub_keys_neo
                        or str(r.get("dst_key") or "") in _stub_keys_neo
                    )
                ]
                text_units = [
                    u
                    for u in text_units
                    if norm_vi_key(str(u.get("page_title") or u.get("trang_nguon") or ""))
                    not in {"main page", "trang chinh", "trang chu"}
                    and str(u.get("page_type") or "").lower() != "main_page"
                    and not u.get("source_quarantined")
                    and not u.get("exclude_from_retrieval")
                    and not u.get("is_reference_section")
                    and any(
                        sn
                        and re.search(
                            rf"(?<!\w){re.escape(sn)}(?!\w)",
                            norm_vi_key(
                                f"{u.get('page_title') or u.get('trang_nguon') or ''} "
                                f"{u.get('clean_text') or u.get('noi_dung') or ''}"
                            ),
                        )
                        for sn in _stub_norms_neo
                    )
                ]
                resolved_mode = "local"

            if text_units or facts:
                text_units, facts = self._apply_unified_rerank(
                    query,
                    text_units,
                    facts,
                    entities=entities,
                )
                facts = _filter_quarantined_facts(facts)

            global_analytics_neo: dict[str, Any] | None = None
            _ga_ents_neo = list(entities)
            if not _ga_ents_neo:
                _q_norm_ga = norm_vi_key(query)
                _q_masked_ga = mask_vi_compound_homonyms(_EXTRA_COMPOUND_MASK_RE.sub(" ", _q_norm_ga))
                _ga_anchor_lbls = {
                    "CayTrong", "NhomCay", "GiongCay", "PhanNhomGiong",
                    "SauBenh", "HoatChatDuongChat", "SanPhamVatTu",
                    "DiaDanh", "TacGiaDonVi", "PhanLoaiSinhHoc",
                }
                _ga_cand_rows: list[dict[str, Any]] = list(self._get_neo4j_crop_group_anchors(sess))
                _ft_terms_ga = [
                    t for t in _content_tokens(query)
                    if t.upper() not in {"AND", "OR", "NOT"}
                ]
                _ft_q_ga = " ".join(_LUCENE_ESC_RE.sub(r"\\\1", t) for t in _ft_terms_ga)
                if _ft_q_ga:
                    _ga_cand_rows.extend(
                        sess.run(
                            QUERY_FIND_CROP_BY_ANY_NAME,
                            search_text=_ft_q_ga,
                            limit=24,
                            fetch_lim=48,
                        ).data()
                    )
                _seen_ga_neo: set[str] = set()
                for _er in _ga_cand_rows:
                    _ek_ga = str(_er.get("entity_key") or "").strip()
                    if not _ek_ga or _ek_ga in _seen_ga_neo:
                        continue
                    _nhan_ga = [
                        str(lbl) for lbl in (_er.get("nhan") or [])
                        if lbl not in {"ThucTheCayTrong", "KhaiNiemMien"}
                    ]
                    _lbl_ga = str(_er.get("sub_label") or _er.get("label") or (_nhan_ga[0] if _nhan_ga else "")).strip()
                    if _lbl_ga not in _ga_anchor_lbls:
                        continue
                    _surfs_ga = [
                        str(_er.get("ten_chinh") or _er.get("ten") or ""),
                        *(str(a) for a in (_er.get("cach_goi") or _er.get("aliases") or [])),
                    ]
                    for _sf_raw in _surfs_ga:
                        _sf_n = norm_vi_key(_sf_raw)
                        if len(_sf_n) < 2:
                            continue
                        _hay_ga = _q_masked_ga if " " not in _sf_n else _q_norm_ga
                        if re.search(rf"(?<!\w){re.escape(_sf_n)}(?!\w)", _hay_ga):
                            _seen_ga_neo.add(_ek_ga)
                            _norm_er = dict(_er)
                            if not _norm_er.get("label"):
                                _norm_er["label"] = _lbl_ga
                            if not _norm_er.get("ten") and _norm_er.get("ten_chinh"):
                                _norm_er["ten"] = _norm_er["ten_chinh"]
                            _norm_er["exact_match"] = True
                            _norm_er["match_score"] = 1.0
                            _ga_ents_neo.append(_norm_er)
                            break
            global_intent_neo = classify_global_analytical_intent(query, entities=_ga_ents_neo)
            _ga_kinds_neo = {"pest_disease_ranking", "material_ranking", "taxonomy_ranking", "crop_variety_ranking", "author_origin_ranking", "quantitative_extrema", "crop_groups_overview"}
            _ga_blocked_neo = (
                (global_intent_neo.kind == "material_ranking" and (_has_specific_material_anchor(_ga_ents_neo) or _has_specific_plant_anchor(_ga_ents_neo)))
                or (global_intent_neo.kind == "author_origin_ranking" and (_has_specific_author_or_variety_anchor(_ga_ents_neo) or _has_specific_plant_anchor(_ga_ents_neo)))
                or (
                    global_intent_neo.kind not in {"material_ranking", "author_origin_ranking", "quantitative_extrema", "pest_disease_ranking"}
                    and _has_specific_plant_anchor(_ga_ents_neo)
                )
                or (
                    global_intent_neo.kind == "pest_disease_ranking"
                    and not global_intent_neo.target_crop_key
                    and _has_specific_plant_anchor(_ga_ents_neo)
                )
            )
            if (
                global_intent_neo.kind in _ga_kinds_neo
                and not _ga_blocked_neo
                and (
                    resolved_mode == "global"
                    or (resolved_mode == "hybrid" and not _ga_blocked_neo)
                )
            ):
                    global_analytics_neo = execute_global_analytics_neo4j(
                        self.neo4j_driver,
                        self.neo4j_database,
                        global_intent_neo,
                        query,
                        limit=max(10, min(top_k, 15)),
                    )
                    if global_analytics_neo is not None:
                        resolved_mode = "global"
                        entities = global_analytics_neo.get("entities") or entities
                        facts = global_analytics_neo.get("facts") or facts
                        relationships = global_analytics_neo.get("relationships") or relationships
            if resolved_mode in {"global", "hybrid"} and global_analytics_neo is None:
                _comm_top_k = max(top_k, 6)
                communities = sess.run(
                    QUERY_GLOBAL_GRAPHRAG_COMMUNITIES,
                    top_k=_comm_top_k,
                    fetch_k=_comm_top_k * 2,
                    query_vector=q_vec,
                    level=None,
                ).data()
        out_neo_ctx: dict[str, Any] = {
            "mode_used": resolved_mode,
            "source": "neo4j",
            "entities": entities,
            "text_units": text_units,
            "facts": facts,
            "relationships": relationships,
            "communities": communities,
            "intents_used": active_intents,
            "_kg_catalog": neo_catalog,
        }
        if global_analytics_neo is not None:
            out_neo_ctx["global_analytics"] = global_analytics_neo
        return out_neo_ctx

    @staticmethod
    def _fold_vi_ascii(text: str) -> str:
        import unicodedata

        s = (text or "").replace("đ", "d").replace("Đ", "D")
        return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn").lower()

    @staticmethod
    def _has_unaccented_ood_plant(
        query: str, retrieved: dict[str, Any] | None = None
    ) -> bool:
        """Phát hiện tên cây/giống ngoại lai khi người dùng gõ không dấu (tránh lọt bẫy sau khi SLM biến âm)."""
        q = (query or "").strip()
        if not q:
            return False
        qa = re.sub(r"\s+", " ", WikiCropGraphRAG._fold_vi_ascii(q)).strip()
        catalog = (retrieved or {}).get("_kg_catalog") if isinstance(retrieved, dict) else None
        if not isinstance(catalog, dict):
            return False
        known_all_ascii: set[str] | None = catalog.get("_known_all_ascii")
        if known_all_ascii is None:
            raw_union = (
                set(catalog.get("known_crop_surfaces") or ())
                | set(catalog.get("known_variety_surfaces") or ())
                | set(catalog.get("known_taxon_surfaces") or ())
            )
            known_all_ascii = {
                re.sub(r"\s+", " ", WikiCropGraphRAG._fold_vi_ascii(s)).strip()
                for s in raw_union
                if s
            }
            catalog["_known_all_ascii"] = known_all_ascii

        known_crops_ascii: set[str] | None = catalog.get("_known_crops_ascii")
        if known_crops_ascii is None:
            known_crops_ascii = {
                re.sub(r"\s+", " ", WikiCropGraphRAG._fold_vi_ascii(s)).strip()
                for s in (catalog.get("known_crop_surfaces") or ())
                if s
            }
            catalog["_known_crops_ascii"] = known_crops_ascii

        if not known_all_ascii:
            return False

        # Bắt các cụm `cay/giong <ten 2-4 tu>` dừng trước hư từ/động từ ngữ pháp thông thường (100% dựa catalog KG động, không whitelist tên cây)
        _grammar_stops = {
            "ho", "bo", "chi", "loai", "nhom", "he", "thong", "phan", "nay", "do",
            "khac", "goc", "dai", "ngan", "an", "cong", "rau", "hoa", "tuong", "ung",
            "ghi", "nhan", "trong", "moi", "tot", "lon", "nho", "co", "duoc", "cua",
            "chu", "yeu", "nhieu", "it", "cao", "thap", "sinh", "phat", "truong",
            "cho", "mang", "lay", "tieu", "bao", "chong", "chiu", "khang", "nhiem",
            "benh", "sau", "nam", "trai", "qua", "la", "than", "re", "canh", "hat", "cu",
            "thuoc", "chon", "lai", "neu", "quy", "can", "nen", "phai", "de", "va", "hay",
            "ma", "dang", "da", "se", "vua", "bi", "tai", "o", "khi", "tu", "den",
            "mua", "vu", "gioi", "tren", "duoi", "voi", "nhu", "the", "nao", "gi",
            "dat", "thuong", "ra", "vao", "khuyen", "tien", "dien", "theo",
            "nhung", "cac", "khong", "truoc", "go", "chan",
        }
        ctx_plant_ascii = " ".join(
            WikiCropGraphRAG._fold_vi_ascii(str(e.get("ten") or ""))
            for e in (retrieved or {}).get("entities", [])
            if str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
        )
        pattern = re.compile(
            r"\b(?:cay|giong)\s+(?:cay\s+)?"
            r"([a-z0-9.-]+(?:\s+[a-z0-9.-]+){0,4}?)"
            r"(?=\s+(?:thuong|duoc|co|nao|o|tai|tren|trong|ra|the|vao|can|nen|dat|bi|khuyen|yeu|tien|dien|duoi|gi|nhu|khi|va|de|voi|cho|theo|nhung|cac|khong|sau|truoc|vu|mua|cua|hay|ma|ghi|tuong|neu|quy|du|den|tu|moi|da|dang|se|do|ve|ho|chi|bo|nhom|nguon|xuat|dac|diem|trieu|chung|ky|thuat|dung|su|phun|tri|phong|bon|tuoi|mua|ban|lam|an|nau|uong)\b|\s+la\s+(?:gi|nao|bao|nhung|cac|mot|loai|cay|giong|nhu|o|tai|do)\b|[?,;.!()\"”]|$)"
        )
        _strict_verb_trait_stops = {
            "khang", "chiu", "chong", "nhiem", "benh", "sau", "sinh", "truong",
            "nang", "suat", "thu", "hoach", "thich", "nghi", "pho", "bien",
            "bon", "phan", "phun", "thuoc", "tuoi", "nuoc", "gay", "hai",
            "phat", "trien", "cham", "soc", "co", "duoc", "bi", "can", "nen",
            "phai", "de", "va", "hay", "hoac", "o", "tai", "tren", "duoi",
            "trong", "ngoai", "tu", "den", "voi", "nhu", "the", "nao", "gi",
            "cua", "khong", "da", "dang", "se", "vu", "mua", "dat", "khi",
            "ve", "ho", "chi", "bo", "nhom", "nguon", "xuat", "dac", "diem",
            "trieu", "chung", "ky", "thuat",
            "dung", "su", "tri", "phong", "ban", "lam", "an", "nau", "uong",
        }
        _known_crop_trait_adjs = {
            "ngan", "dai", "cao", "thap", "tot", "kem", "thom", "deo", "ngon",
            "som", "muon", "man", "phen", "han", "ngap", "ung", "ret", "lanh", "nong",
        }
        for m in pattern.finditer(qa):
            phrase = m.group(1).strip()
            toks = phrase.split()
            while len(toks) >= 2 and toks[0] == toks[1]:
                toks = toks[1:]
            for idx_t in range(1, len(toks)):
                t_cur = toks[idx_t]
                next_has_digit = idx_t + 1 < len(toks) and any(ch.isdigit() for ch in toks[idx_t + 1])
                if t_cur in _strict_verb_trait_stops or (
                    toks[0] in known_all_ascii and t_cur in _known_crop_trait_adjs and not next_has_digit
                ):
                    toks = toks[:idx_t]
                    break
            phrase = " ".join(toks)
            if not toks:
                continue
            if len(toks) == 1:
                tok = toks[0]
                if (
                    len(tok) >= 4
                    and tok.isalpha()
                    and tok not in _grammar_stops
                    and tok not in {"cay", "giong"}
                    and not (m.start() > 0 and re.search(r"\b(?:nhom|loai|he\s+thong|phan)\s+$", qa[: m.start()]))
                ):
                    from wikicrop_kg.local_ai.vi_input_norm import parse_vi_syllable_5slot

                    if parse_vi_syllable_5slot(tok) is None:
                        in_known_single = (
                            tok in known_all_ascii
                            or any(re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", s) for s in known_all_ascii)
                            or bool(ctx_plant_ascii and re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", ctx_plant_ascii))
                        )
                        if not in_known_single:
                            return True
                continue
            if toks[0] in _grammar_stops or toks[0] in {"cay", "giong"}:
                continue
            if any(ch.isdigit() for ch in phrase):
                continue
            # Bỏ qua nếu đứng ngay sau `nhom`/`loai`/`he thong`/`phan` (đang nói chung về nhóm cây)
            if m.start() > 0 and re.search(r"\b(?:nhom|loai|he\s+thong|phan)\s+$", qa[: m.start()]):
                continue
            # Bỏ qua tên cây/giống đã có đủ trong catalog KG động hoặc trong thực thể truy xuất
            if phrase in known_all_ascii or (ctx_plant_ascii and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", ctx_plant_ascii)):
                continue
            # Bỏ qua cặp 2 cây trồng hợp danh đều đã có trong KG (vd 'cây cam quýt', 'cây bầu bí', 'cây lúa ngô')
            if len(toks) == 2 and toks[0] in known_crops_ascii and toks[1] in known_crops_ascii:
                continue
            h2 = " ".join(toks[:2])
            h3 = " ".join(toks[:3]) if len(toks) >= 3 else ""
            h4 = " ".join(toks[:4]) if len(toks) >= 4 else ""
            if h4 and h4 in known_all_ascii:
                continue
            # 1) Biến thể mở rộng nằm ngoài KG (vd `man tam hoa bac ha` khi KG chỉ có `man tam hoa`)
            if h3 and h3 in known_all_ascii and len(toks) >= 4:
                return True
            h2_in_ctx = bool(ctx_plant_ascii and re.search(rf"(?<!\w){re.escape(h2)}(?!\w)", ctx_plant_ascii))
            h2_is_known_prefix = h2 in known_all_ascii or any(s.startswith(f"{h2} ") for s in known_all_ascii)
            # 2) Cụm 2 từ đầu không thuộc catalog KG động lẫn thực thể truy xuất
            if not h2_is_known_prefix and not h2_in_ctx:
                return True
        return False

    @staticmethod
    def _has_agronomic_false_premise(
        query: str,
        retrieved: dict[str, Any] | None = None,
        *,
        verifier: Any = None,
    ) -> bool:
        """Ủy quyền hoàn toàn cho `LocalPremiseVerifier` (không dùng bảng regex cứng)."""
        qn = norm_vi_key(query or "")
        if not qn:
            return False
        active_verifier = verifier
        if active_verifier is None or not callable(getattr(active_verifier, "verify", None)):
            return False
        if hasattr(active_verifier, "is_available") and not active_verifier.is_available():
            return False
        from wikicrop_kg.local_ai.premise_verifier import build_plant_profile_text

        ents = (retrieved or {}).get("entities") if isinstance(retrieved, dict) else []
        rels = (retrieved or {}).get("relationships") if isinstance(retrieved, dict) else []
        facts = (retrieved or {}).get("facts") if isinstance(retrieved, dict) else []
        group_names: list[str] = []
        taxonomy_rows: list[dict[str, Any]] = []
        taxa_by_subj: dict[str, list[dict[str, str]]] = {}
        for r in rels or ():
            if not isinstance(r, dict):
                continue
            rt = str(r.get("rel_type") or "")
            src_n = str(r.get("src_name") or "").strip()
            dst_n = str(r.get("dst_name") or "").strip()
            if rt == "THUOC_NHOM" and dst_n:
                group_names.append(dst_n)
            elif rt == "BAO_GOM" and dst_n and src_n:
                group_names.append(src_n)
            elif rt == "THUOC_PHAN_LOAI" and src_n and dst_n:
                dk = str(r.get("dst_key") or "")
                parts_dk = dk.split(":", 2)
                rnk = str(r.get("dst_rank") or (parts_dk[1] if len(parts_dk) >= 3 else infer_taxon_rank(dst_n))).strip().lower()
                taxa_by_subj.setdefault(src_n, []).append({"ten": dst_n, "rank": rnk})
        for s_name, t_list in taxa_by_subj.items():
            taxonomy_rows.append({"subject_name": s_name, "taxa": t_list})
        trait_snippets: list[str] = []
        for f in (facts or ())[:8]:
            if not isinstance(f, dict):
                continue
            tr_n = str(f.get("trait_name") or "").strip()
            rv_n = str(f.get("raw_value") or f.get("summary") or "").strip()
            if tr_n and rv_n:
                trait_snippets.append(f"{str(f.get('subject_name') or '').strip()} {tr_n}: {rv_n[:120]}".strip())
        prof = build_plant_profile_text(
            ents or [],
            taxonomy_rows=taxonomy_rows or None,
            group_names=list(dict.fromkeys(group_names)) or None,
            trait_snippets=trait_snippets or None,
        )
        res = active_verifier.verify(query, plant_profile=prof)
        return bool(res.is_false_premise)

    @staticmethod
    def _stub_is_partial_match_of_ood_plant(
        query: str,
        stub_ents: list[dict[str, Any]],
        retrieved: dict[str, Any],
    ) -> bool:
        """Return True when every matched mention_only/stub_empty entity is a 1-word sub-token inside an unknown compound plant name (RC-5)."""
        if not stub_ents:
            return False
        catalog = retrieved.get("_kg_catalog") if isinstance(retrieved, dict) else None
        if not isinstance(catalog, dict):
            return False
        known_surfaces: set[str] = (
            set(catalog.get("known_crop_surfaces") or ())
            | set(catalog.get("known_variety_surfaces") or ())
            | set(catalog.get("known_taxon_surfaces") or ())
        )
        if not known_surfaces:
            return False
        # Require all stub entities to be short 1-word partial names (e.g. "Đậu", "Táo", "Chanh")
        stub_word_norms: list[str] = []
        for se in stub_ents:
            tn = norm_vi_key(str(se.get("ten") or se.get("ten_chinh") or ""))
            if not tn or len(tn.split()) != 1:
                return False
            stub_word_norms.append(tn)
        raw_q = str(query or "")
        # Extract explicit plant noun phrases after "cây"/"giống" (case-insensitive, stop at predicate/preposition boundaries)
        cand_phrases: list[str] = []
        for m in re.finditer(
            r"\b(?:cây|giống)\s+(?:cây\s+)?([^\s,;?!()\"“”]+(?:\s+[^\s,;?!()\"“”]+){1,4})",
            raw_q,
            flags=re.IGNORECASE,
        ):
            ph = re.sub(
                r"\s+(?:là|có|thuộc|được|ở|tại|trên|trong|cho|với|và|hoặc|hay|khi|nên|cần|để|như|thế|nào|gì|bao|nhiêu|bị|phòng|trừ|thích|chịu|năng|mật|cách|đặc|quy|hướng).*$",
                "",
                m.group(1).strip(),
                flags=re.IGNORECASE,
            ).strip()
            if ph and len(ph.split()) >= 2:
                cand_phrases.append(ph)
        if not cand_phrases:
            return False
        matched_any_ood_compound = False
        for sw in stub_word_norms:
            inside_unknown_compound = False
            for ph in cand_phrases:
                ph_n = norm_vi_key(ph)
                toks = ph_n.split()
                if len(toks) < 2 or sw not in toks:
                    continue
                if ph_n in known_surfaces:
                    return False
                head2 = " ".join(toks[:2])
                if head2 in known_surfaces:
                    return False
                inside_unknown_compound = True
            if not inside_unknown_compound:
                return False
            matched_any_ood_compound = True
        return matched_any_ood_compound

    @staticmethod
    def _is_stub_entity_without_evidence(retrieved: dict[str, Any]) -> tuple[bool, bool]:
        """Return (is_stub_only, has_verified_direct_rel) for matched exact entities with 0 scoped facts/mentions."""
        entities = retrieved.get("entities") or []
        exact_domain_ents = [
            e
            for e in entities
            if bool(e.get("exact_match"))
            and any(lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lbl in _entity_labels(e))
        ]
        if not exact_domain_ents:
            return False, False
        # Never treat a taxon/group overview query (e.g. Fabaceae, Poaceae) as a stub single-plant query
        # just because a mention_only crop token also appeared in the query text.
        if any(
            bool(e.get("exact_match"))
            and any(lbl in {"PhanLoaiSinhHoc", "NhomCay"} for lbl in _entity_labels(e))
            for e in entities
        ):
            return False, True
        facts = retrieved.get("facts") or []
        if facts:
            return False, True
        exact_keys = {str(e.get("entity_key") or "") for e in exact_domain_ents if e.get("entity_key")}
        exact_norms = {
            norm_vi_key(str(nm or ""))
            for e in exact_domain_ents
            for nm in [e.get("ten"), e.get("ten_chinh"), *(e.get("cach_goi") or [])]
            if norm_vi_key(str(nm or ""))
        }
        # Check explicit coverage metadata FIRST: if every exact domain entity is explicitly
        # tagged mention_only / stub_empty (no dedicated page, 0 facts), never let a passing
        # mention (e.g. "nhãn" inside "Chôm chôm nhãn") promote it to answered/partial.
        all_explicit_stub = all(
            str(e.get("coverage_status") or "").strip() in {"mention_only", "stub_empty"}
            and not bool(e.get("has_dedicated_page", False))
            and int(e.get("fact_count") or 0) == 0
            for e in exact_domain_ents
        )
        has_non_inferred_rel = any(
            not r.get("inferred_page_context")
            and not r.get("source_quarantined")
            and (
                str(r.get("src_key") or "") in exact_keys
                or str(r.get("dst_key") or "") in exact_keys
            )
            for r in (retrieved.get("relationships") or [])
        )
        if all_explicit_stub:
            return True, has_non_inferred_rel

        # Check if any non-MainPage text unit actually mentions one of the exact entities
        has_grounded_mention = False
        for u in retrieved.get("text_units") or []:
            ptitle_n = norm_vi_key(str(u.get("page_title") or u.get("trang_nguon") or ""))
            if ptitle_n in {"main page", "trang chinh"}:
                continue
            if str(u.get("page_type") or "").lower() == "main_page":
                continue
            if u.get("source_quarantined") or u.get("exclude_from_retrieval") or u.get("is_reference_section"):
                continue
            u_blob = norm_vi_key(f"{u.get('page_title') or u.get('trang_nguon') or ''} {u.get('clean_text') or u.get('noi_dung') or ''}")
            if any(en and re.search(rf"(?<!\w){re.escape(en)}(?!\w)", u_blob) for en in exact_norms):
                has_grounded_mention = True
                break
        if has_grounded_mention:
            return False, True

        # Check explicit coverage metadata (stub_empty / mention_only with no dedicated page and 0 facts)
        all_stub_like = True
        for e in exact_domain_ents:
            cov = str(e.get("coverage_status") or "").strip()
            has_ded = bool(e.get("has_dedicated_page", False))
            fc_val = e.get("fact_count")
            if cov == "full" or has_ded or (isinstance(fc_val, int) and fc_val > 0):
                all_stub_like = False
                break
        # If no facts AND no grounded non-MainPage mention AND (stub metadata OR zero dedicated page) -> stub_only
        if all_stub_like:
            return True, has_non_inferred_rel
        return False, has_non_inferred_rel

    @staticmethod
    def _classify_response_status(
        retrieved: dict[str, Any],
        query: str,
        *,
        is_grounded: bool,
        refused: bool,
        false_premise: bool = False,
    ) -> str:
        """Compute canonical v7 ResponseStatus string for every GraphRAG response."""
        if false_premise:
            return ResponseStatus.OUT_OF_DOMAIN.value
        if refused and _has_unmatched_cultivar_code(query, retrieved.get("entities") or []):
            return ResponseStatus.NOT_FOUND.value
        is_stub_only, has_direct_rel = WikiCropGraphRAG._is_stub_entity_without_evidence(retrieved)
        if is_stub_only:
            _stub_ents_cls = [
                e
                for e in (retrieved.get("entities") or [])
                if bool(e.get("exact_match"))
                and any(lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lbl in _entity_labels(e))
            ]
            if WikiCropGraphRAG._stub_is_partial_match_of_ood_plant(query, _stub_ents_cls, retrieved):
                is_stub_only = False
        if is_stub_only:
            return ResponseStatus.MENTION_ONLY.value if has_direct_rel else ResponseStatus.STUB_EMPTY.value
        if refused:
            entities = retrieved.get("entities") or []
            has_any_domain_ent = any(
                bool(e.get("exact_match"))
                and not all(lbl in _GENERIC_ANCHOR_LABELS for lbl in _entity_labels(e))
                for e in entities
            )
            if has_any_domain_ent:
                return ResponseStatus.MENTION_ONLY.value if has_direct_rel else ResponseStatus.STUB_EMPTY.value
            if WikiCropGraphRAG._has_unaccented_ood_plant(query, retrieved):
                return ResponseStatus.OUT_OF_DOMAIN.value
            return ResponseStatus.NOT_FOUND.value
        if retrieved.get("facts") or retrieved.get("global_analytics"):
            return ResponseStatus.ANSWERED.value
        if is_grounded and (retrieved.get("text_units") or retrieved.get("communities")):
            return ResponseStatus.PARTIAL.value
        return ResponseStatus.NOT_FOUND.value

    @staticmethod
    def _has_grounding_evidence(
        retrieved: dict[str, Any], query: str = "", embedding_backend: str = ""
    ) -> bool:
        scaffold_tokens = {
            "cách", "sửa", "lỗi", "biện", "pháp", "điều", "trị", "hôm", "nay",
            "tiền", "lượng", "giá", "nổi", "tiếng", "tính", "máy", "địa", "danh",
            "quốc", "gia", "xuất", "xứ", "nguồn", "gốc", "hiện", "cùng", "thuộc",
            "loài", "giống", "loại", "liệt", "kê", "nêu", "về", "thực", "vật",
            "sử", "dụng", "chọn", "mua", "bền", "nhất", "hiệu", "quả", "tốt",
            "lớn", "nhỏ", "dùng", "xem", "nhanh", "cao", "thấp", "mới", "cũ",
        }
        q_tokens_all = _content_tokens(query)
        q_tokens = [t for t in q_tokens_all if t not in scaffold_tokens] or q_tokens_all
        q_tok_set = set(q_tokens)
        q_tok_all_set = set(q_tokens_all)
        q_bigrams = set(pairwise(q_tokens)) if len(q_tokens) >= 2 else set()

        def _doc_grounds(text: str) -> bool:
            if not q_tok_set or not text:
                return False
            d_tokens = [t for t in _content_tokens(text) if t not in scaffold_tokens]
            if not d_tokens:
                return False
            d_tok_set = set(d_tokens)
            tok_ov = len(q_tok_set & d_tok_set)
            if tok_ov == 0:
                return False
            tok_cov = tok_ov / max(1, len(q_tok_set))
            bg_ov = len(q_bigrams & set(pairwise(d_tokens))) if q_bigrams and len(d_tokens) >= 2 else 0
            return (
                (bg_ov >= 1 and tok_cov >= 0.25)
                or (tok_ov >= 2 and tok_cov >= 0.5 and len(q_tok_set) >= 3)
                or (tok_ov >= 3 and tok_cov >= 0.35)
            )

        entities = retrieved.get("entities", [])
        real_entity = False
        for e in entities:
            elabels_all = _entity_labels(e)
            elabel = str(e.get("label") or e.get("nhan") or (elabels_all[0] if elabels_all else ""))
            if elabel in _GENERIC_ANCHOR_LABELS or (elabels_all and all(lbl in _GENERIC_ANCHOR_LABELS for lbl in elabels_all)):
                continue
            if bool(e.get("exact_match")):
                real_entity = True
                break
            cach_goi = e.get("cach_goi") or []
            if isinstance(cach_goi, str):
                cach_goi = [cach_goi]
            e_names = " ".join([
                str(e.get("ten") or ""),
                str(e.get("ten_chinh") or ""),
                *(str(x) for x in cach_goi),
            ])
            e_toks = set(_content_tokens(e_names))
            ov = len(q_tok_all_set & e_toks) if q_tok_all_set else 0
            msc = float(e.get("match_score", e.get("score", 0.0)) or 0.0)
            if (
                (ov >= 2 and msc >= 0.5 and len(e_toks) > 0 and ov / len(e_toks) >= 0.5)
                or (msc >= 0.75 and ov >= 1 and (len(e_toks) <= 1 or msc < 2.0 or e_toks <= q_tok_all_set))
                or (len(q_tok_all_set) <= 2 and ov >= 1 and e_toks and e_toks <= q_tok_all_set)
            ):
                real_entity = True
                break

        fact_overlap = False
        if q_tok_set:
            for f in retrieved.get("facts", []):
                ev_quotes = " ".join(str(ev.get("quote") or "") for ev in (f.get("evidence") or []) if isinstance(ev, dict))
                fact_text = " ".join([
                    str(f.get("subject_name") or ""),
                    str(f.get("trait_name") or ""),
                    str(f.get("summary") or ""),
                    str(f.get("dosage_text") or ""),
                    str(f.get("timing_text") or ""),
                    str(f.get("raw_value") or ""),
                    " ".join(str(x) for x in (f.get("target_pests") or []) if x),
                    " ".join(str(x) for x in (f.get("materials") or []) if x),
                    " ".join(str(x) for x in (f.get("avoid_materials") or []) if x),
                    ev_quotes,
                ])
                if _doc_grounds(fact_text):
                    fact_overlap = True
                    break

        lexical_unit = any(
            _doc_grounds(str(u.get("clean_text", u.get("noi_dung", ""))))
            for u in retrieved.get("text_units", [])
        ) if q_tok_set else False

        comm_overlap = False
        if q_tok_set:
            for c in retrieved.get("communities", []):
                target_ents = c.get("target_entities") or c.get("thuc_the_dai_dien") or []
                c_txt = " ".join([
                    str(c.get("tieu_de", "")),
                    str(c.get("tom_tat", "")),
                    " ".join(str(x) for x in target_ents),
                    " ".join(str(x) for x in (c.get("sau_benh_chinh") or [])),
                    " ".join(str(x) for x in (c.get("ky_thuat_chinh") or [])),
                ])
                if _doc_grounds(c_txt):
                    comm_overlap = True
                    break

        backend = (embedding_backend or "").lower()
        is_transformers = backend.startswith("transformers")
        e5_vec_calibrated = is_transformers and any(
            float(row.get("cos_score", row.get("score", 0.0)) or 0.0) >= 0.905
            and _doc_grounds(
                str(
                    row.get("clean_text")
                    or row.get("noi_dung")
                    or row.get("tom_tat")
                    or ""
                )
            )
            for row in [*retrieved.get("text_units", []), *retrieved.get("communities", [])]
        )

        # Bảo vệ chống bịa đặt khi người dùng nêu đích danh "Giống <Tên đầy đủ / mã giống>" không tồn tại trong ngữ cảnh truy xuất
        ent_blob = norm_vi_key(
            " ".join(
                f"{e.get('ten') or ''} {' '.join(str(x) for x in (e.get('cach_goi') or []) if x)}"
                for e in entities
            )
        )
        unit_blob = norm_vi_key(
            " ".join(
                f"{u.get('page_title') or u.get('trang_nguon') or ''} {u.get('clean_text') or u.get('noi_dung') or ''}"
                for u in retrieved.get("text_units", [])
            )
        )
        fact_blob_ood = norm_vi_key(
            " ".join(
                f"{f.get('subject_name') or ''} {' '.join(str(ev.get('quote') or '') for ev in (f.get('evidence') or []) if isinstance(ev, dict))}"
                for f in retrieved.get("facts", [])
            )
        )
        ctx_all_ood = f"{ent_blob} {unit_blob} {fact_blob_ood}"

        # 1) Bắt cụm "giống/cây <Tên cây + Tên giống riêng>" (bỏ qua ngữ cảnh sau họ/bộ/chi/loài/nhóm/hệ thống)
        catalog_ood = retrieved.get("_kg_catalog") if isinstance(retrieved, dict) else None
        known_crops_kg: set[str] = set(catalog_ood.get("known_crop_surfaces") or ()) if isinstance(catalog_ood, dict) else set()
        known_vars_kg: set[str] = set(catalog_ood.get("known_variety_surfaces") or ()) if isinstance(catalog_ood, dict) else set()
        known_taxa_kg: set[str] = set(catalog_ood.get("known_taxon_surfaces") or ()) if isinstance(catalog_ood, dict) else set()
        known_surfaces = known_crops_kg | known_vars_kg

        crop_var_blob = norm_vi_key(
            " ".join(
                f"{e.get('ten') or ''} {' '.join(str(x) for x in (e.get('cach_goi') or []) if x)}"
                for e in entities
                if bool(set(_entity_labels(e)) & {"CayTrong", "GiongCay", "PhanNhomGiong"})
            )
        )
        cult_match_ctx = f"{crop_var_blob} {unit_blob} {fact_blob_ood}"

        for cult_phrase_m in re.finditer(
            r'\b(?:[Gg]iống|[Cc]ây)\s+(?:cây\s+)?(?:"([^"\n,;?!()]{1,120})"|“([^”\n,;?!()]{1,120})”|([^\n,;?!()"”]+?)(?=\s+(?:có|nào|ở|tại|thuộc|nên|thường|đạt|khi|vào|và|để|nhập|chịu|kháng|sinh|năng|trồng|lịch|quy|mật\s+độ|bón|hàm|kích|cần|chuẩn\s+bị|bị|dùng|khuyến|làm|là|được|cho|thích|với|trên|trong|theo|do|về)\b|[,?;.!()"”]|$))',
            query or "",
        ):
            raw_phrase = cult_phrase_m.group(1) or cult_phrase_m.group(2) or cult_phrase_m.group(3) or ""
            raw_phrase = re.sub(r'["\'“”]+', " ", raw_phrase)
            raw_phrase = re.sub(r"\s+", " ", raw_phrase).strip()
            raw_phrase = re.sub(r"^(?:(?:trồng|thuộc)\s+)+", "", raw_phrase, flags=re.IGNORECASE).strip()
            raw_n = norm_vi_key(raw_phrase)
            prefix_before_m = (query or "")[:cult_phrase_m.start()]
            is_tax_or_group_ctx = bool(
                not raw_n
                or re.search(r"\b(?:họ(?:\s+thực\s+vật)?|bộ|chi|loài|nhóm|hệ\s+thống)\s+$", prefix_before_m, flags=re.IGNORECASE)
                or re.match(
                    r"^(?:họ|bộ|chi|loài|nhóm|hệ\s+thống|phân\s+loại"
                    r"|có|nào|ở|tại|nên|thường|đạt|khi|vào|và|để|nhập|chịu|kháng|sinh|năng"
                    r"|lịch|quy|mật\s+độ|bón|hàm|kích|cần|chuẩn\s+bị|bị|dùng|khuyến|làm|là|được|cho|thích|với|trên|trong|theo|do|về|này|đó|khác|gì)\b",
                    raw_phrase,
                    flags=re.IGNORECASE,
                )
                or raw_n in known_taxa_kg
            )
            if not is_tax_or_group_ctx:
                raw_phrase_clean = re.sub(
                    r"\b(?:họ(?:\s+thực\s+vật)?|bộ|chi|loài|nhóm|hệ\s+thống)\s+[\"'“”]?[A-ZĐ][A-Za-zÀ-ỹ0-9.-]*(?:\s+[A-ZĐa-zà-ỹ0-9.-]+)?[\"'“”]?",
                    " ",
                    raw_phrase,
                    flags=re.IGNORECASE,
                )
                raw_phrase_clean = re.sub(r'["\'“”]+', " ", raw_phrase_clean)
                raw_phrase_clean = re.sub(r"\s+", " ", raw_phrase_clean).strip()
                raw_clean_n = norm_vi_key(raw_phrase_clean)
                crop_prefix_re = (
                    r"^(?:cây\s+)?(?:"
                    r"lúa\s+nếp|lúa\s+mì|lúa\s+miến|lúa|ngô\s+nếp|ngô|bắp|đại\s+mạch|kê|"
                    r"lạc|đậu\s+tương|đậu\s+nành|đậu\s+xanh|đậu\s+đen|đậu\s+cô\s+ve|đậu\s+hà\s+lan|đậu|"
                    r"khoai\s+lang|khoai\s+tây|khoai\s+mỡ|sắn|khoai|"
                    r"cam\s+sành|cam|bưởi|chanh\s+leo|chanh\s+dây|chanh|quýt\s+hồng|quýt|"
                    r"xoài|mít|dừa|chuối|mía|nhãn|vải\s+thiều|vải|ổi|mận|chôm\s+chôm|sầu\s+riêng|măng\s+cụt|điều|vú\s+sữa|hồng(?:\s+không\s+hạt)?|lê|đào|"
                    r"cà\s+chua|cà\s+tím|cà\s+phê|chè|hồ\s+tiêu|dưa\s+hấu|dưa\s+lưới|bơ|dâu\s+tây|thanh\s+long(?:\s+ruột\s+\w+)?|mắc\s+ca|"
                    r"cải\s+bẹ|cải\s+thảo|cải\s+dầu|cải|bầu|bí\s+đỏ|bí|bông\s+vải|đay"
                    r")\s+"
                )
                rem_phrase = re.sub(crop_prefix_re, "", raw_phrase, count=1, flags=re.IGNORECASE).strip()
                # Bỏ qua ngữ cảnh phân loại/nhóm sau họ/bộ/chi/loài/nhóm/hệ thống trước khi trích proper_spans
                rem_phrase_clean = re.sub(
                    r"\b(?:họ(?:\s+thực\s+vật)?|bộ|chi|loài|nhóm|hệ\s+thống)\s+[\"'“”]?[A-ZĐ][A-Za-zÀ-ỹ0-9.-]*(?:\s+[A-ZĐa-zà-ỹ0-9.-]+)?[\"'“”]?",
                    " ",
                    rem_phrase,
                    flags=re.IGNORECASE,
                )
                if not any(kw == raw_n for kw in ("lúa", "ngô", "bắp", "lạc", "mía", "mít", "cam", "bưởi", "xoài", "dừa", "chuối")):
                    proper_spans = re.findall(
                        r"(?:[A-ZĐ][A-Za-zÀ-ỹ0-9.-]*(?:\s+(?:[A-ZĐ][A-Za-zÀ-ỹ0-9.-]*|\d+)){0,4})",
                        rem_phrase_clean,
                    )
                    _generic_heads = {
                        "lúa", "ngô", "bắp", "lạc", "đậu", "cam", "bưởi", "chanh", "xoài", "mít", "dừa",
                        "chuối", "mía", "khoai", "sắn", "nhãn", "vải", "ổi", "mận", "cây", "giống", "hoa", "quả", "trái",
                        "việt nam", "thái lan", "nhật bản", "trung quốc",
                    }
                    cult_match_ctx_code = fold_code_tokens_d_stroke(cult_match_ctx)
                    raw_n_code = fold_code_tokens_d_stroke(raw_n)
                    has_raw_in_ctx = bool(
                        raw_n
                        and (
                            re.search(rf"(?<!\w){re.escape(raw_n)}(?!\w)", cult_match_ctx)
                            or (
                                (raw_n_code != raw_n or cult_match_ctx_code != cult_match_ctx)
                                and re.search(rf"(?<!\w){re.escape(raw_n_code)}(?!\w)", cult_match_ctx_code)
                            )
                        )
                    )
                    matched_specific_var = False
                    for sp in proper_spans:
                        sp_n = norm_vi_key(sp)
                        sp_n_code = fold_code_tokens_d_stroke(sp_n)
                        if sp_n in known_taxa_kg:
                            continue
                        sp_toks = sp_n.split()
                        is_all_caps_short = bool(re.fullmatch(r"[A-ZĐ0-9]{2,6}", sp.strip()))
                        # Nếu từ đầu tiên là tên cây phổ biến (vd "Chanh" trong "cây Chanh dây tím") nhưng bản thân nó không có trong ngữ cảnh cây trồng -> OOD
                        head_missing_in_ctx = sp_n in _generic_heads and sp_n not in cult_match_ctx
                        sp_is_specific = bool(
                            (sp_n not in _generic_heads or head_missing_in_ctx)
                            and (
                                len(sp_toks) >= 2
                                or re.search(r"\d", sp_n)
                                or is_all_caps_short
                                or (len(sp_toks) == 1 and len(sp_toks[0]) >= 3)
                            )
                        )
                        if sp_is_specific and not has_raw_in_ctx:
                            has_sp_in_crop_ctx = bool(
                                re.search(rf"(?<!\w){re.escape(sp_n)}(?!\w)", cult_match_ctx)
                                or (
                                    (sp_n_code != sp_n or cult_match_ctx_code != cult_match_ctx)
                                    and re.search(rf"(?<!\w){re.escape(sp_n_code)}(?!\w)", cult_match_ctx_code)
                                )
                            )
                            has_in_known = (raw_n in known_surfaces) or (sp_n in known_surfaces)
                            has_exact_var = any(
                                (
                                    re.search(rf"(?<!\w){re.escape(sp_n)}(?!\w)", norm_vi_key(str(e.get("ten") or "")))
                                    or (
                                        (sp_n_code != sp_n)
                                        and re.search(
                                            rf"(?<!\w){re.escape(sp_n_code)}(?!\w)",
                                            fold_code_tokens_d_stroke(norm_vi_key(str(e.get("ten") or ""))),
                                        )
                                    )
                                )
                                for e in entities
                                if bool(set(_entity_labels(e)) & {"CayTrong", "GiongCay"})
                            )
                            if not (has_sp_in_crop_ctx or has_in_known or has_exact_var):
                                return False
                            if has_exact_var and (re.search(r"\d", sp_n) or sp_n in known_vars_kg):
                                matched_specific_var = True

                    toks_raw = raw_clean_n.split()
                    matched_full_cult_str = cult_phrase_m.group(0).strip()
                    is_cay_or_giong_cay_head = bool(re.match(r"^(?:cây|giống\s+cây)\s+", matched_full_cult_str, flags=re.IGNORECASE))
                    _generic_cat_heads = {
                        "trồng", "ăn", "công", "lương", "lấy", "họ", "bộ", "chi", "loài",
                        "rau", "hoa", "cảnh", "kiểng", "thuốc", "rừng", "gỗ", "bóng", "dược",
                        "chăn", "dầu", "ngắn", "dài", "lâu", "nhiệt", "ôn", "bán", "tinh", "mới",
                        "giống", "bản", "địa", "ngoại", "lai", "thuần", "chủ", "lực", "khác", "cũ",
                    }
                    _generic_cat_heads_ascii = {
                        WikiCropGraphRAG._fold_vi_ascii(x) for x in _generic_cat_heads
                    }
                    has_exact_plant_here = any(
                        bool(e.get("exact_match"))
                        and any(lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lbl in _entity_labels(e))
                        for e in entities
                    )
                    is_disjunctive_with_exact_plant = bool(
                        has_exact_plant_here and re.search(r"\b(?:hoặc|hay)\b", raw_clean_n)
                    )
                    if (
                        not matched_specific_var
                        and len(toks_raw) >= 2
                        and not toks_raw[0].isdigit()
                        and (is_cay_or_giong_cay_head or re.search(r"[A-ZĐ]", raw_phrase_clean))
                    ):
                        head2 = " ".join(toks_raw[:2])
                        head3 = " ".join(toks_raw[:3]) if len(toks_raw) >= 3 else ""
                        is_known_nhom_prefixed = (f"cây {head2}" in known_surfaces) or (f"cây {raw_clean_n}" in known_surfaces)
                        if not is_known_nhom_prefixed and not is_disjunctive_with_exact_plant:
                            has_h2_ctx = bool(re.search(rf"(?<!\w){re.escape(head2)}(?!\w)", cult_match_ctx))
                            has_h3_ctx = bool(head3 and re.search(rf"(?<!\w){re.escape(head3)}(?!\w)", cult_match_ctx))
                            cult_match_ctx_ascii = WikiCropGraphRAG._fold_vi_ascii(cult_match_ctx)
                            h2_ascii = WikiCropGraphRAG._fold_vi_ascii(head2)
                            h3_ascii = WikiCropGraphRAG._fold_vi_ascii(head3) if head3 else ""
                            has_h2_ascii = bool(re.search(rf"(?<!\w){re.escape(h2_ascii)}(?!\w)", cult_match_ctx_ascii))
                            has_h3_ascii = bool(h3_ascii and re.search(rf"(?<!\w){re.escape(h3_ascii)}(?!\w)", cult_match_ctx_ascii))
                            if (
                                not real_entity
                                and toks_raw[0] not in _generic_cat_heads
                                and WikiCropGraphRAG._fold_vi_ascii(toks_raw[0]) not in _generic_cat_heads_ascii
                                and not has_h2_ctx
                                and not has_h2_ascii
                                and (not head3 or (not has_h3_ctx and not has_h3_ascii))
                            ):
                                return False
                            if known_surfaces and toks_raw[0] not in known_crops_kg and head2 not in known_surfaces and not has_h2_ctx and (not head3 or (head3 not in known_surfaces and not has_h3_ctx)):
                                return False
                            if re.search(r"[A-ZĐ]", raw_phrase_clean) and raw_clean_n not in known_surfaces and not has_raw_in_ctx and head2 not in known_surfaces and not has_h2_ctx and (not head3 or (head3 not in known_surfaces and not has_h3_ctx)):
                                return False
                            if head2 in {"mắc ca", "dâu tây", "hồ tiêu", "thanh trà", "quýt hồng", "chanh leo", "cà phê", "thanh long", "vú sữa", "dưa lưới", "vải thiều"} and not has_h2_ctx and head2 not in known_surfaces:
                                return False

        # 1b) Kiểm tra cụm danh từ riêng viết hoa >= 2 âm tiết kiểu "Táo mèo Sơn La" không đứng sau chữ "Cây"/"Giống"
        _vi_scaffold_heads = {
            "tìm", "tổng", "cách", "kỹ", "quy", "nêu", "so", "liệt", "cho", "hỏi", "tại",
            "mật", "thời", "năng", "bón", "phòng", "họ", "bộ", "chi", "loài", "nhóm",
            "hệ", "đặc", "xuất", "nguồn", "biện", "liều", "hoạt", "tính", "giá", "hàm",
            "tỷ", "thành", "khả", "vai", "tác", "công", "triệu", "nguyên", "điều", "trình",
            "hướng", "vụ", "đồng", "miền", "vùng", "tỉnh", "huyện", "xã", "viện", "trường",
            "đối", "hãy", "xin", "nếu", "khi", "trong", "trên", "dưới", "giữa", "về", "từ",
            "theo", "với", "những", "các", "một", "hai", "ba", "loại", "cây", "giống",
            "trang", "phần", "bài", "bảng", "hình", "câu", "nên", "cần", "phải", "có",
            "làm", "trồng", "chăm", "phun", "tưới", "thu", "bảo", "chọn", "xử", "phân",
            "chỉ", "thông", "tài", "lợi", "hiệu", "ảnh", "nguy", "yêu", "tiêu", "khu",
            "bệnh", "sâu", "nấm", "thuốc", "chất", "mùa", "đất", "nước", "nhiệt", "độ",
            "hạt", "quả", "trái", "lá", "thân", "rễ", "hoa", "cành", "bắc", "trung", "nam", "việt",
        }
        known_all_kg = known_surfaces | known_taxa_kg
        if not real_entity:
            for cap_m in re.finditer(
                r"\b(?=([A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ][a-zà-ỹ0-9-]{1,}(?:\s+[a-zà-ỹ0-9-]{2,}){0,2}(?:\s+[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ][a-zà-ỹ0-9-]{1,}){1,3})\b)",
                query or "",
            ):
                if cap_m.start() == 0:
                    continue
                cap_n = norm_vi_key(cap_m.group(1))
                cap_toks = cap_n.split()
                if len(cap_toks) < 2 or cap_toks[0] in _vi_scaffold_heads or cap_toks[0] in known_crops_kg:
                    continue
                if any(t in known_all_kg for t in cap_toks[1:]):
                    continue
                head2_c = " ".join(cap_toks[:2])
                head3_c = " ".join(cap_toks[:3]) if len(cap_toks) >= 3 else ""
                if (
                    cap_n not in known_all_kg
                    and head2_c not in known_all_kg
                    and (not head3_c or head3_c not in known_surfaces)
                    and not re.search(rf"(?<!\w){re.escape(head2_c)}(?!\w)", ctx_all_ood)
                    and not re.search(rf"(?<!\w){re.escape(cap_n)}(?!\w)", ctx_all_ood)
                ):
                    return False

        # 1c) Khung danh ngữ chỉ đối tượng cây trồng tường minh ngoài kho (ruộng Măng tây xanh, vỏ Quế Trà My, cụm hoa Atiso Đà Lạt...)
        # Chỉ áp dụng khi không có bất kỳ thực thể CayTrong/GiongCay/PhanNhomGiong nào exact_match trong retrieved["entities"]
        has_exact_plant_ent = any(
            bool(e.get("exact_match")) and any(lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lbl in _entity_labels(e))
            for e in entities
        )
        if not has_exact_plant_ent and known_surfaces and retrieved.get("mode_used", "local") != "global":
            _ood_stop_heads = {
                "việt nam", "đồng bằng", "tây nguyên", "miền bắc", "miền trung", "miền nam",
                "đông nam", "vụ đông", "vụ xuân", "vụ mùa", "vụ hè", "chính vụ",
                "đất phèn", "đất mặn", "đất thịt", "đất cát", "đất đỏ", "đất phù sa",
                "nhà nông", "nông dân", "tài liệu", "hướng dẫn", "quy trình",
            }
            for fm in re.finditer(
                r"\b(?:ruộng|vườn|nương|rẫy|vỏ|cụm\s+hoa|thân\s+rễ|hoa|quả|trái|hạt|củ|lá)\s+"
                r"([A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ]"
                r"[a-zà-ỹ0-9-]{1,}(?:\s+[A-Za-zÀ-ỹĐđ0-9-]{1,}){1,3})",
                query or "",
            ):
                cand_raw = fm.group(1).strip()
                cand_raw = re.sub(
                    r"\s+(?:để|đạt|có|là|cần|nên|khi|vào|và|hoặc|ở|tại|trên|trong|cho|với|thương|chất|lượng|năng|suất|giá|bao|nhiêu|lâu|như|thế|nào|gì|sau|trước|hàm|bị|phòng|trừ).*$",
                    "",
                    cand_raw,
                    flags=re.IGNORECASE,
                ).strip()
                cand_n = norm_vi_key(cand_raw)
                cand_toks = cand_n.split()
                if len(cand_toks) < 2:
                    continue
                head2_f = " ".join(cand_toks[:2])
                if head2_f in _ood_stop_heads or cand_n in _ood_stop_heads:
                    continue
                if cand_toks[0] in {"vụ", "đất", "vùng", "tỉnh", "miền", "khu", "thời", "nông", "đồng", "cây", "giống"}:
                    continue
                if (
                    cand_n not in known_all_kg
                    and head2_f not in known_all_kg
                    and cand_toks[0] not in known_crops_kg
                    and not re.search(rf"(?<!\w){re.escape(head2_f)}(?!\w)", crop_var_blob)
                    and not re.search(rf"(?<!\w){re.escape(cand_n)}(?!\w)", crop_var_blob)
                ):
                    return False

        # 2) Bắt mã giống / ký hiệu chữ-số bất kỳ trong câu hỏi (loại công thức hóa học IUPAC, bắt cả mã chữ thường như st99)
        _whitelist_codes = {"NPK", "DAP", "KCL", "BVTV", "KG", "HA", "CM", "MM", "ML", "PH", "EC", "WP", "WG", "SC", "SL", "GR", "DF", "OD", "FS", "BT", "SA", "F1", "P2O5", "K2O", "CO2", "H2O", "N2"}
        ctx_all_code = fold_code_tokens_d_stroke(ctx_all_ood)
        ctx_all_code_tight = _collapse_code_sep(re.sub(r"[-.]+", "", ctx_all_code))
        for cm in re.finditer(r"\b([A-Za-zĐđ]{1,5}[-.]?\d{1,5}[A-Za-z0-9.-]*)\b", query or ""):
            code_tok = cm.group(1)
            if (
                code_tok.upper() in _whitelist_codes
                or re.fullmatch(r"V\d+", code_tok.upper())
                or _is_iupac_chemical_formula(code_tok)
                or _STAGE_OR_VIT_RE.fullmatch(code_tok.replace("-", ""))
            ):
                continue
            cn = norm_vi_key(code_tok)
            cn_code = fold_code_tokens_d_stroke(cn)
            cn_compact = re.sub(r"[-.\s]+", "", cn_code)
            if not (
                re.search(rf"(?<![a-z0-9]){re.escape(cn)}(?![a-z0-9])", ctx_all_ood)
                or re.search(rf"(?<![a-z0-9]){re.escape(cn_code)}(?![a-z0-9])", ctx_all_code)
                or (
                    len(cn_compact) >= 3
                    and (
                        re.search(rf"(?<![a-z0-9]){re.escape(cn_compact)}(?![a-z0-9])", ctx_all_code)
                        or re.search(rf"(?<![a-z0-9]){re.escape(cn_compact)}(?![a-z0-9])", ctx_all_code_tight)
                    )
                )
            ):
                return False

        # Nếu không có thực thể miền nào khớp, từ chối an toàn khi câu hỏi local/hybrid chứa tên riêng/mã kỹ thuật lạ ngoài kho
        if not real_entity and retrieved.get("mode_used", "local") != "global":
            fact_blob = fact_blob_ood + " " + norm_vi_key(
                " ".join(
                    f"{f.get('trait_name', '')} {f.get('summary', '')} "
                    f"{' '.join(str(x) for x in (f.get('materials') or []) if x)} {' '.join(str(x) for x in (f.get('target_pests') or []) if x)}"
                    for f in retrieved.get("facts", [])
                )
            )
            ctx_blob = f"{ent_blob} {unit_blob} {fact_blob}"
            whitelist_cues = {"WikiCrop", "GraphRAG", "Neo4j", "NPK", "KCl", "DAP", "BVTV"}
            words_raw = re.findall(r"[^\s,;?!()\[\]\"']+", query or "")
            for idx_w, w in enumerate(words_raw):
                if w in whitelist_cues:
                    continue
                is_alnum_code = bool(re.fullmatch(r"(?!(?:V\d+|F\d+|KG|pH)\b)(?:[A-Za-z]+\d+|\d+[A-Za-z]+)", w))
                is_foreign_proper = idx_w > 0 and bool(re.fullmatch(r"[A-Z][A-Za-z0-9-]{2,}", w))
                if (is_alnum_code or is_foreign_proper) and norm_vi_key(w) not in ctx_blob and norm_vi_key(w) not in known_taxa_kg:
                    return False
            # Bắt mã sản phẩm/phần cứng tách khoảng trắng kiểu "rtx 4060", "iphone 15", "ddr5 6000" khi không có thực thể miền
            for sp_code_m in re.finditer(r"\b([A-Za-z]{2,8})\s+(\d{3,6}[A-Za-z]?)\b", query or ""):
                tok_alpha = norm_vi_key(sp_code_m.group(1))
                tok_num = norm_vi_key(sp_code_m.group(2))
                if tok_alpha in {"nam", "ngay", "thang", "tuan", "vu", "khoang", "tu", "den", "hon", "duoi", "tren", "dat", "muc", "cap", "loai", "ma", "so", "chieu", "cao", "dai", "rong", "nang"}:
                    continue
                if f"{tok_alpha} {tok_num}" not in ctx_blob and f"{tok_alpha}{tok_num}" not in ctx_blob:
                    return False

        # V7 fail-closed: stub entity (0 scoped facts + no non-MainPage mention) MUST NOT pass as answered!
        is_stub_only, _has_direct_rel = WikiCropGraphRAG._is_stub_entity_without_evidence(retrieved)
        if is_stub_only:
            return False

        has_facts = bool(retrieved.get("facts")) and (real_entity or fact_overlap)
        has_units = bool(retrieved.get("text_units")) and (real_entity or lexical_unit or e5_vec_calibrated)
        has_comms = bool(retrieved.get("communities")) and (real_entity or comm_overlap or lexical_unit or fact_overlap or e5_vec_calibrated)
        return real_entity or has_facts or has_units or has_comms

    def answer(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        retrieval_only: bool = False,
        include_context: bool = False,
        use_premise_verifier: bool = True,
        prelinked_entities: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Truy xuất + tổng hợp câu trả lời GraphRAG (hỗ trợ Map-Reduce cho Global Search & Safe Refusal)."""
        retrieved = self.retrieve(
            query,
            mode=mode,
            top_k=top_k,
            prelinked_entities=prelinked_entities,
        )
        if retrieved.get("facts"):
            retrieved["facts"] = _filter_quarantined_facts(retrieved["facts"])
        mode_used = retrieved["mode_used"]
        if retrieval_only:
            return {"query": query, **retrieved}

        refusal_msg = "Không tìm thấy dữ kiện có căn cứ trong WikiCrop để trả lời câu hỏi này."
        m_backend, _, _ = resolve_manifest_embedding_config(
            self.local_index.manifest if self.local_index is not None else None
        )
        backend = str(m_backend or getattr(self, "_backend_name", settings.embedding_backend))
        comms = retrieved.get("communities", [])
        is_grounded = self._has_grounding_evidence(retrieved, query, backend)
        _extra_scaffold_q = {"cây", "giống", "trồng", "nào", "gì", "các", "những", "cho", "hỏi", "có", "được"}
        domain_q_toks = set(_content_tokens(query)) - _GLOBAL_META_TOKENS - _extra_scaffold_q
        has_hard_ood = (
            _has_unmatched_cultivar_code(query, retrieved.get("entities") or [])
            or self._has_unaccented_ood_plant(query, retrieved)
        )

        def _refuse(*, false_premise: bool = False) -> dict[str, Any]:
            r_status = self._classify_response_status(
                retrieved,
                query,
                is_grounded=is_grounded,
                refused=True,
                false_premise=false_premise,
            )
            out_ref = GraphRAGAnswer(
                mode_used=mode_used,
                answer=refusal_msg,
                citations=[],
                communities_used=[],
                entities_used=[],
                refused=True,
                response_status=r_status,
            ).model_dump()
            if include_context:
                out_ref["context"] = retrieved
            return out_ref

        # Q-04: kiểm định tiền đề sai TRƯỚC cả global_analytics lẫn stub_only
        if use_premise_verifier and self._has_agronomic_false_premise(query, retrieved, verifier=self.premise_verifier):
            return _refuse(false_premise=True)

        ga = retrieved.get("global_analytics")
        if isinstance(ga, dict) and ga.get("summary_paragraphs"):
            ga_cits = [
                CitationItem(
                    source_id=str(c.get("source_id") or ""),
                    page_title=str(c.get("page_title") or ""),
                    quote=str(c.get("quote") or ""),
                )
                for c in (ga.get("citations") or [])
                if c.get("source_id")
            ]
            ga_ans = GraphRAGAnswer(
                mode_used="global",
                answer="\n\n".join(str(p) for p in ga["summary_paragraphs"] if str(p).strip()),
                citations=ga_cits,
                communities_used=[],
                entities_used=[str(e.get("ten") or "") for e in (ga.get("entities") or []) if e.get("ten")][:8],
                refused=False,
                response_status=ResponseStatus.ANSWERED.value,
            ).model_dump()
            if include_context:
                ga_ans["context"] = retrieved
            return ga_ans

        is_stub_only, has_direct_rel = self._is_stub_entity_without_evidence(retrieved)
        if is_stub_only:
            _stub_check_ents = [
                e
                for e in (retrieved.get("entities") or [])
                if bool(e.get("exact_match"))
                and any(lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lbl in _entity_labels(e))
            ]
            if self._stub_is_partial_match_of_ood_plant(query, _stub_check_ents, retrieved):
                is_stub_only = False
        if is_stub_only:
            exact_stub = [
                e
                for e in (retrieved.get("entities") or [])
                if bool(e.get("exact_match"))
                and any(lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lbl in _entity_labels(e))
            ]
            target_keys = {str(e.get("entity_key") or "") for e in exact_stub if e.get("entity_key")}
            target_names = [
                str(e.get("ten") or e.get("entity_key") or "").strip()
                for e in exact_stub
                if str(e.get("ten") or e.get("entity_key") or "").strip()
            ]
            if not target_names:
                target_names = ["thực thể này"]
            target_label = ", ".join(dict.fromkeys(target_names))
            if has_direct_rel:
                from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon

                rel_vi_map = load_vi_normalization_lexicon().get("relation_labels_vi") or {}
                rel_parts: list[str] = []
                seen_rp: set[str] = set()
                for r_mo in retrieved.get("relationships") or []:
                    if r_mo.get("inferred_page_context") or r_mo.get("source_quarantined"):
                        continue
                    rt_mo = str(r_mo.get("rel_type") or "")
                    rt_label_vi = str(rel_vi_map.get(rt_mo) or "").strip() or rt_mo.lower().replace("_", " ")
                    src_k_mo = str(r_mo.get("src_key") or "")
                    dst_k_mo = str(r_mo.get("dst_key") or "")
                    if src_k_mo in target_keys:
                        other_nm = str(r_mo.get("dst_name") or "").strip()
                        subj_nm = str(r_mo.get("src_name") or "").strip()
                        prefix_s = f"{subj_nm} " if len(target_keys) > 1 and subj_nm else ""
                        phrase = f"{prefix_s}thuộc nhóm {other_nm}" if rt_mo == "THUOC_NHOM" else f"{prefix_s}{rt_label_vi} {other_nm}"
                    elif dst_k_mo in target_keys:
                        other_nm = str(r_mo.get("src_name") or "").strip()
                        subj_nm = str(r_mo.get("dst_name") or "").strip()
                        prefix_s = f"{subj_nm} " if len(target_keys) > 1 and subj_nm else ""
                        phrase = f"{prefix_s}liên kết từ {other_nm} ({rt_label_vi})"
                    else:
                        continue
                    if other_nm and phrase not in seen_rp:
                        seen_rp.add(phrase)
                        rel_parts.append(phrase)
                rel_summary = ", ".join(rel_parts[:6 * max(1, len(target_keys))])
                mo_msg = (
                    f"Trong WikiCrop hiện chưa có trang hồ sơ chi tiết hoặc dữ kiện kỹ thuật trực tiếp cho {target_label}. "
                    + (f"Dữ liệu đã xác minh trên đồ thị chỉ ghi nhận quan hệ trực tiếp: {rel_summary}." if rel_summary else "Chỉ ghi nhận thực thể ở mức nhắc tên trên đồ thị.")
                )
                out_mo = GraphRAGAnswer(
                    mode_used=mode_used,
                    answer=mo_msg,
                    citations=[],
                    communities_used=[],
                    entities_used=list(dict.fromkeys(target_names)),
                    refused=False,
                    response_status=ResponseStatus.MENTION_ONLY.value,
                ).model_dump()
                if include_context:
                    out_mo["context"] = retrieved
                return out_mo
            stub_msg = f"Trong WikiCrop hiện chưa có dữ liệu chi tiết hoặc quan hệ trực tiếp đã xác minh cho {target_label}."
            out_stub = GraphRAGAnswer(
                mode_used=mode_used,
                answer=stub_msg,
                citations=[],
                communities_used=[],
                entities_used=[],
                refused=True,
                response_status=ResponseStatus.STUB_EMPTY.value,
            ).model_dump()
            if include_context:
                out_stub["context"] = retrieved
            return out_stub

        if has_hard_ood:
            return _refuse()
        if mode_used == "local" and not is_grounded:
            return _refuse()
        if mode_used == "global" and (not comms or (len(comms) <= 4 and not is_grounded)):
            return _refuse()
        if mode_used in {"global", "hybrid"} and not is_grounded and classify_query_mode(query, embed_fn=self._semantic_embed_fn()) != "global":
            return _refuse()
        if mode_used in {"global", "hybrid"} and domain_q_toks and not is_grounded:
            # Chặn Map-Reduce khi câu hỏi mang chủ đề OOD cụ thể nhưng không có cộng đồng/ngữ cảnh nào khớp
            has_comm_tok_or_sem = any(
                bool(domain_q_toks & set(_content_tokens(" ".join([
                    str(c.get("tieu_de", "")),
                    str(c.get("tom_tat", "")),
                    " ".join(str(x) for x in (c.get("target_entities") or c.get("thuc_the_dai_dien") or [])),
                ]))))
                for c in comms
            )
            if not has_comm_tok_or_sem:
                return _refuse()
        if mode_used == "hybrid" and not is_grounded and (not comms or len(comms) <= 4):
            return _refuse()

        # Global Map-Reduce khi có > 4 cộng đồng
        mapped_partials: list[dict[str, Any]] = []
        if mode_used in {"global", "hybrid"} and len(comms) > 4:
            map_schema = MapCommunityPartial.model_json_schema()
            for i in range(0, len(comms), 4):
                batch_comms = comms[i : i + 4]
                raw_map, _in, _out, _m = self.transport.extract_raw(
                    prompt=json.dumps({"query": query, "communities": batch_comms}, ensure_ascii=False),
                    system_prompt=_SYSTEM_GLOBAL_MAP,
                    schema=map_schema,
                    timeout_s=settings.agy_timeout_s,
                    max_output_tokens=2048,
                    model_override=self.model_name,
                )
                part = MapCommunityPartial.model_validate_json(raw_map)
                if part.relevant and part.key_points:
                    mapped_partials.append(part.model_dump())

        if mode_used in {"global", "hybrid"} and len(comms) > 4 and not mapped_partials and (mode_used == "global" or not is_grounded):
            return _refuse()

        evidence_ctx = {
            "query": query,
            "mode_used": mode_used,
            "entities": [
                {
                    "entity_key": e.get("entity_key"),
                    "label": str(
                        e.get("sub_label")
                        or e.get("label")
                        or (
                            next((lbl for lbl in e["nhan"] if lbl not in {"ThucTheCayTrong", "KhaiNiemMien"}), e["nhan"][0])
                            if isinstance(e.get("nhan"), list) and e.get("nhan")
                            else (e.get("nhan") or "")
                        )
                    ),
                    "ten": e.get("ten") or e.get("ten_chinh"),
                    "cach_goi": e.get("cach_goi") or [],
                }
                for e in retrieved.get("entities", [])
            ],
            "facts": retrieved.get("facts", []),
            "relationships": retrieved.get("relationships", [])[:80],
            "text_units": [
                {
                    "unit_id": u.get("unit_id") or u.get("chunk_id"),
                    "page_title": u.get("page_title") or u.get("trang_nguon", ""),
                    "clean_text": (u.get("clean_text") or u.get("noi_dung", ""))[:2400],
                }
                for u in retrieved.get("text_units", [])
            ],
            "communities": comms if not (mode_used in {"global", "hybrid"} and len(comms) > 4) else [],
            "global_map_points": mapped_partials,
        }
        raw_ans, _in, _out, _m = self.transport.extract_raw(
            prompt=json.dumps(evidence_ctx, ensure_ascii=False),
            system_prompt=_SYSTEM_GRAPHRAG_ANSWER,
            schema=GraphRAGAnswer.model_json_schema(),
            timeout_s=settings.agy_timeout_s,
            max_output_tokens=4096,
            model_override=self.model_name,
        )
        ans = GraphRAGAnswer.model_validate_json(raw_ans)
        if ans.refused:
            ans.citations = []
            ans.communities_used = []
            ans.entities_used = []
            if not ans.answer.strip():
                ans.answer = refusal_msg
            ans.response_status = self._classify_response_status(
                retrieved,
                query,
                is_grounded=is_grounded,
                refused=True,
            )
            out_ans_ref = ans.model_dump()
            if include_context:
                out_ans_ref["context"] = retrieved
            return out_ans_ref

        # Post-Synthesis Grounding Verifier: xác minh citation IDs thuộc evidence_ctx
        valid_source_ids: set[str] = set()
        for e in evidence_ctx["entities"]:
            if e.get("entity_key"):
                valid_source_ids.add(str(e["entity_key"]))
        for u in evidence_ctx["text_units"]:
            if u.get("unit_id"):
                valid_source_ids.add(str(u["unit_id"]))
        for f in evidence_ctx["facts"]:
            if f.get("fact_id"):
                valid_source_ids.add(str(f["fact_id"]))
            for ev in f.get("evidence") or []:
                if isinstance(ev, dict) and ev.get("unit_id"):
                    valid_source_ids.add(str(ev["unit_id"]))
        for c in comms:
            if c.get("community_key"):
                valid_source_ids.add(str(c["community_key"]))
        for mp in mapped_partials:
            for ck in mp.get("community_keys") or []:
                if ck:
                    valid_source_ids.add(str(ck))

        ans.citations = [cit for cit in ans.citations if cit.source_id in valid_source_ids]
        if not ans.citations:
            fallback_citations: list[CitationItem] = []
            for u in evidence_ctx["text_units"]:
                uid = u.get("unit_id")
                if uid:
                    fallback_citations.append(CitationItem(
                        source_id=str(uid),
                        page_title=str(u.get("page_title") or ""),
                        quote=str(u.get("clean_text") or "")[:200],
                    ))
                    if len(fallback_citations) >= 2:
                        break
            if not fallback_citations:
                for f in evidence_ctx["facts"]:
                    evs = [ev for ev in (f.get("evidence") or []) if isinstance(ev, dict) and ev.get("unit_id")]
                    if evs:
                        fallback_citations.append(CitationItem(
                            source_id=str(evs[0]["unit_id"]),
                            page_title=str(evs[0].get("page_title") or ""),
                            quote=str(evs[0].get("quote") or "")[:200],
                        ))
                    elif f.get("fact_id"):
                        fallback_citations.append(CitationItem(
                            source_id=str(f["fact_id"]),
                            page_title=str(f.get("subject_name") or ""),
                            quote=str(f.get("summary") or f.get("trait_name") or f.get("dosage_text") or "")[:200],
                        ))
                    if len(fallback_citations) >= 2:
                        break
            if not fallback_citations:
                for c in comms:
                    ck = c.get("community_key")
                    if ck:
                        fallback_citations.append(CitationItem(
                            source_id=str(ck),
                            page_title=str(c.get("tieu_de") or ""),
                            quote=str(c.get("tom_tat") or "")[:200],
                        ))
                        if len(fallback_citations) >= 2:
                            break
            if not fallback_citations:
                for e in evidence_ctx["entities"]:
                    ek = e.get("entity_key")
                    if ek:
                        fallback_citations.append(CitationItem(
                            source_id=str(ek),
                            page_title=str(e.get("ten") or ""),
                            quote=str(e.get("ten") or ""),
                        ))
                        break

            if fallback_citations and (is_grounded or mapped_partials or (mode_used == "global" and comms)):
                ans.citations = fallback_citations
            else:
                return _refuse()

        ans.response_status = self._classify_response_status(
            retrieved,
            query,
            is_grounded=is_grounded,
            refused=False,
        )
        out_ans = ans.model_dump()
        if include_context:
            out_ans["context"] = retrieved
        return out_ans

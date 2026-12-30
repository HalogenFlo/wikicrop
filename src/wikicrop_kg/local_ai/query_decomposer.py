"""Phân rã truy vấn đơn vs đa ý và trích xuất slot có cấu trúc (`QueryDecomposer`) với bảo vệ F-01..F-05."""

from __future__ import annotations

import inspect
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from wikicrop_kg.core.contracts_v711 import JSON_SCHEMAS_V711, SYSTEM_PROMPTS_V711
from wikicrop_kg.core.json_utils import norm_vi_key, strip_json_fences
from wikicrop_kg.local_ai.gguf_runner import LocalSLMBackend, strip_thinking_tags

QueryType = Literal["SINGLE", "SINGLE_CONJUNCTIVE", "COMPARATIVE", "MULTI_INTENT", "MULTIHOP_CHAIN"]
LogicOp = Literal["AND", "OR"]

_VALID_QUERY_TYPES: frozenset[str] = frozenset({
    "SINGLE",
    "SINGLE_CONJUNCTIVE",
    "COMPARATIVE",
    "MULTI_INTENT",
    "MULTIHOP_CHAIN",
})
_AND_ONLY_QUERY_TYPES: frozenset[str] = frozenset({
    "SINGLE",
    "SINGLE_CONJUNCTIVE",
    "COMPARATIVE",
    "MULTIHOP_CHAIN",
})

_CONJUNCTIVE_AND_RE = re.compile(
    r"\bvừa\b[^.?!;]+?\bvừa\b|\bđồng\s+thời\b|\bkết\s+hợp\b|\bmà\s+vẫn\b|\bnhưng\s+phải\b",
    re.IGNORECASE,
)
_CONJUNCTIVE_FOLDED_RE = re.compile(
    r"\bdong\s+thoi\b|\bket\s+hop\b|\bma\s+van\b|\bnhung\s+phai\b",
    re.IGNORECASE,
)
_REPEATED_HEAD_OR_RE = re.compile(
    r"\b(giống|cây|thuốc|bệnh)\b[^,;.?!]+?\bvà\b\s+\1\b",
    re.IGNORECASE,
)
_REPEATED_HEAD_OR_FOLDED_RE = re.compile(
    r"\b(giong|cay|thuoc|benh)\b[^,;.?!]+?\bva\b\s+\1\b",
    re.IGNORECASE,
)
_COMPARE_RE = re.compile(r"\bso\s+sánh\b|\bkhác\s+nhau\b|\bgiống\s+nhau\b|\bphân\s+biệt\b|\bvs\.?\b", re.IGNORECASE)
_COMPARE_FOLDED_RE = re.compile(
    r"\bso\s+sanh\b|\bkhac\s+nhau\b|\bgiong\s+nhau\b|\bphan\s+biet\b|\bvs\.?\b",
    re.IGNORECASE,
)
_MULTIHOP_RE = re.compile(
    r"\bliên\s+(?:hệ|kết|quan)\b|\bchuỗi\b|\bmối\s+liên\b|\btruyền\s+bởi\b|\btruyền\s+bệnh\b"
    r"|\bcôn\s+trùng\s+nào\s+truyền\b|\brầy\s+nào\s+truyền\b|\bmôi\s+giới\b"
    r"|\bgốc\s+ghép\b|\blai\s+tạo\s+từ\b|\bchọn\s+lọc\s+từ\b|\bnguồn\s+gốc\s+từ\b|\bkế\s+nhiễm\b",
    re.IGNORECASE,
)
_MULTIHOP_FOLDED_RE = re.compile(
    r"\blien\s+(?:he|ket|quan)\b|\bchuoi\b|\bmoi\s+lien\b|\btruyen\s+boi\b|\btruyen\s+benh\b"
    r"|\bcon\s+trung\s+nao\s+truyen\b|\bray\s+nao\s+truyen\b|\bmoi\s+gioi\b"
    r"|\bgoc\s+ghep\b|\blai\s+tao\s+tu\b|\bchon\s+loc\s+tu\b|\bnguon\s+goc\s+tu\b|\bke\s+nhiem\b",
    re.IGNORECASE,
)
_STRONG_CLAUSE_SPLIT_RE = re.compile(r"[;?!\n]+|\s+-\s+")
_CLAUSE_STARTER_RE = re.compile(
    r"^(?:và|cũng\s+như|đồng\s+thời|ngoài\s+ra|bên\s+cạnh\s+đó|cho\s+(?:tôi\s+)?biết|"
    r"va|cung\s+nhu|dong\s+thoi|ngoai\s+ra|ben\s+canh\s+do|cho\s+(?:toi\s+)?biet)\b",
    re.IGNORECASE,
)
_INTERROGATIVE_RE = re.compile(
    r"\b(?:bao\s+nhiêu|mấy|nào|gì|thế\s+nào|ra\s+sao|khi\s+nào|ở\s+đâu|không|"
    r"bao\s+nhieu|may|nao|gi|the\s+nao|ra\s+sao|khi\s+nao|o\s+dau|khong)\b",
    re.IGNORECASE,
)
_NEGATION_FOLDED_RE = re.compile(r"\b(khong|tranh|cam|chua)\b")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_CODE_RE = re.compile(r"\b[A-Za-zĐđ]{1,8}[-.]?\d+[A-Za-z0-9.-]*\b")
_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")

_ONTOLOGY_DIR = Path(__file__).resolve().parents[3] / "data" / "ontology"
_MINIMAL_ASPECT_SEEDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("legality", ("cấm", "được phép", "hợp pháp", "thông tư", "pháp lý", "danh mục")),
    ("symptoms", ("triệu chứng", "dấu hiệu", "biểu hiện", "nhận biết")),
    ("pesticide", ("thuốc", "phun", "xịt", "đặc trị", "hoạt chất", "phòng trừ", "cách ly", "phi", "liều")),
    ("resistance", ("kháng", "chống chịu", "nhiễm", "mẫn cảm")),
    ("yield", ("năng suất", "tấn/ha", "tạ/ha", "sản lượng")),
    ("growth_duration", ("thời gian sinh trưởng", "tgst", "ngắn ngày", "dài ngày")),
    ("quality", ("chất lượng", "hương vị", "thơm", "dẻo", "ngon", "brix", "hạt")),
    ("environment", ("phèn", "mặn", "hạn", "ngập", "đất", "ph", "nhiệt độ", "khí hậu", "vùng", "địa danh")),
    ("origin_author", ("nguồn gốc", "xuất xứ", "tác giả", "đơn vị", "chọn tạo", "lai tạo")),
    ("cultivation", ("bón phân", "chăm sóc", "trồng", "tưới", "thu hoạch", "bảo quản", "mật độ", "luân canh", "xen canh")),
    ("taxonomy", ("họ thực vật", "bộ nào", "chi nào", "phân loại", "tên khoa học", "danh pháp")),
)
_ONTOLOGY_CUE_SKIP_WORDS = frozenset({
    "nay", "nao", "gi", "cua", "va", "hay", "hoac", "la", "co", "duoc", "trong", "cho", "voi",
    "cay trong nay", "giong cay nay", "sau benh nay", "hoat chat nay", "vat tu nay",
    "dia phuong nay", "don vi tac gia nay", "ho thuc vat nay", "bao nhieu",
})

DECOMPOSER_JSON_SCHEMA: dict[str, Any] = JSON_SCHEMAS_V711["decompose_query"]

SYSTEM_QUERY_DECOMPOSER = (
    "[TASK: DECOMPOSE_QUERY]\n"
    "Phân loại câu hỏi nông học thành ĐÚNG 1 kiểu và tách ĐẦY ĐỦ toàn bộ các ý hỏi con (không cắt bớt dù có nhiều ý):\n"
    "- SINGLE: 1 đối tượng, 1 ý hỏi đơn giản.\n"
    "- SINGLE_CONJUNCTIVE: cùng 1 nhóm đối tượng nhưng PHẢI đồng thời thỏa nhiều điều kiện giao AND (vd: vừa thơm dẻo vừa kháng sâu bệnh, chịu phèn và mặn).\n"
    "- COMPARATIVE: so sánh hoặc phân biệt 2+ đối tượng trên cùng khía cạnh.\n"
    "- MULTI_INTENT: 2+ câu hỏi/mục tiêu độc lập khác nhau.\n"
    "- MULTIHOP_CHAIN: hỏi chuỗi liên kết nhiều tầng (vd: bệnh do côn trùng nào truyền rồi dùng thuốc/hoạt chất gì, hoặc gốc ghép/lai tạo/nguồn gốc nối sang đối tượng khác).\n"
    "Quy tắc bắt buộc:\n"
    "- KHÔNG tách tên bệnh/cây ghép (vd 'vàng lùn', 'lùn xoắn lá', 'chết rạp cây con').\n"
    "- Giữ nguyên thực thể dùng chung vào shared_entities và kế thừa vào subject từng ý con.\n"
    "- KHÔNG suy diễn 'không nhiễm' thành 'kháng'; đặt negative_constraint=true cho cụm phủ định.\n"
    "- SINGLE, SINGLE_CONJUNCTIVE, COMPARATIVE và MULTIHOP_CHAIN luôn dùng logic=AND.\n"
    'Chỉ trả về DUY NHẤT JSON: {"query_type":"...","logic":"AND|OR","shared_entities":[...],"asks":[{"ask_id":"A1","subject":"...","aspect":"...","requirement":"...","span":"...","negative_constraint":false}],"target_hops":[...]}.'
)


@dataclass(frozen=True)
class SubQueryAsk:
    """Một ý hỏi con có cấu trúc trong kế hoạch truy vấn."""

    subject: str
    aspect: str
    requirement: str
    span: str
    condition: str = ""
    negative_constraint: bool = False
    ask_id: str = ""


@dataclass(frozen=True)
class StructuredQueryPlan:
    """Kế hoạch cấu trúc cho câu hỏi đơn, giao AND, so sánh, đa ý hoặc chuỗi đa tầng."""

    query_type: QueryType
    logic: LogicOp
    shared: dict[str, list[str]]
    asks: list[SubQueryAsk]
    target_hops: list[str] = field(default_factory=list)
    used_slm: bool = False
    fallback_reason: str = ""
    latency_ms: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "query_type": self.query_type,
            "logic": self.logic,
            "asks_count": len(self.asks),
            "shared_entities": list(self.shared.get("entities") or []),
            "used_slm": self.used_slm,
            "fallback_reason": self.fallback_reason,
            "asks": [
                {
                    "subject": a.subject,
                    "aspect": a.aspect,
                    "requirement": a.requirement,
                    "negative_constraint": a.negative_constraint,
                }
                for a in self.asks
            ],
        }


def _fold_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text or "").replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", normalized)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _clean_ontology_cue(raw: str) -> str:
    nfc = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(raw or "")).strip()).lower()
    if not nfc:
        return ""
    folded = _fold_text(nfc)
    if folded in _ONTOLOGY_CUE_SKIP_WORDS or any(skip in folded for skip in ("nay", "nao", "bao nhieu", "trong nay")):
        return ""
    words = nfc.split()
    if len(words) > 3:
        return ""
    if len(words) == 1 and len(folded) < 4 and folded not in {"ph", "phi"}:
        return ""
    if not any(ch.isalpha() for ch in folded):
        return ""
    return nfc


@lru_cache(maxsize=1)
def _load_aspect_cues() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Nạp gợi ý khía cạnh từ JSON ontology (`trait_families.json`, `semantic_router_config.json`, `vi_normalization_lexicon.json`)."""
    buckets: dict[str, list[str]] = {name: list(seeds) for name, seeds in _MINIMAL_ASPECT_SEEDS}
    seen_folded: dict[str, set[str]] = {
        name: {_fold_text(c) for c in cues} for name, cues in buckets.items()
    }

    def _add_cue(aspect: str, raw_cue: str) -> None:
        cleaned = _clean_ontology_cue(raw_cue)
        if not cleaned:
            return
        fc = _fold_text(cleaned)
        if fc and fc not in seen_folded[aspect]:
            seen_folded[aspect].add(fc)
            buckets[aspect].append(cleaned)

    tf_data = _read_json_dict(_ONTOLOGY_DIR / "trait_families.json")
    tf_map = {
        "nang_suat": "yield",
        "thoi_gian_sinh_truong": "growth_duration",
        "pham_chat_cam_quan": "quality",
        "khang_sau_benh_stress": "resistance",
        "dat_ph_do_man": "environment",
        "do_am_luong_mua": "environment",
        "nhiet_do": "environment",
        "phan_bo_thich_nghi": "environment",
    }
    for fam in tf_data.get("families") or []:
        if not isinstance(fam, dict):
            continue
        asp = tf_map.get(str(fam.get("family_id") or ""))
        if not asp:
            continue
        for proto in fam.get("prototypes_vi") or []:
            if isinstance(proto, str) and proto.isascii() and " " in proto:
                continue
            _add_cue(asp, str(proto))
    for unit_key, fam_id in (tf_data.get("unit_fallbacks") or {}).items():
        asp = tf_map.get(str(fam_id or ""))
        if asp and isinstance(unit_key, str) and len(unit_key) >= 2 and "/" in unit_key:
            _add_cue(asp, unit_key)

    sr_data = _read_json_dict(_ONTOLOGY_DIR / "semantic_router_config.json")
    rel_map = {
        "quality_trait": "quality",
        "pest_resistance": "resistance",
        "pest_treatment": "pesticide",
        "material_composition": "pesticide",
        "taxonomy": "taxonomy",
        "origin_author": "origin_author",
        "cropping_system": "cultivation",
        "ecology_adaptation": "environment",
        "season_cultivation": "cultivation",
    }
    for grp_name, val in (sr_data.get("relation_groups") or {}).items():
        asp = rel_map.get(str(grp_name))
        if not asp or not isinstance(val, dict):
            continue
        for proto in val.get("prototypes_vi") or []:
            _add_cue(asp, str(proto))
    tg_map = {
        "pham_chat_cam_quan": "quality",
        "nang_suat": "yield",
        "thoi_gian_sinh_truong": "growth_duration",
        "chong_chiu_moi_truong": "environment",
        "khang_sau_benh": "resistance",
    }
    for grp_name, protos in (sr_data.get("trait_groups") or {}).items():
        asp = tg_map.get(str(grp_name))
        if not asp or not isinstance(protos, list):
            continue
        for proto in protos:
            _add_cue(asp, str(proto))
    intent_map = {
        "bvtv_legality": "legality",
        "bvtv_ask_permitted": "legality",
        "bvtv_ask_if_banned": "legality",
        "pesticide_treatment": "pesticide",
        "pedigree_origin": "origin_author",
        "taxonomy_query": "taxonomy",
    }
    for grp_name, protos in (sr_data.get("query_intents") or {}).items():
        asp = intent_map.get(str(grp_name))
        if not asp or not isinstance(protos, list):
            continue
        for proto in protos:
            _add_cue(asp, str(proto))

    return tuple((name, tuple(cues)) for name, cues in buckets.items())


def _cue_matches(cue: str, nfc_low: str, folded_low: str, *, allow_folded_single: bool) -> bool:
    """So khớp cue an toàn với NFC, NFD (đã chuẩn hóa) và văn bản không dấu."""
    nfc_cue = norm_vi_key(cue)
    folded_cue = _fold_text(cue)
    is_short_single = " " not in folded_cue and "/" not in folded_cue and len(folded_cue) <= 4
    if is_short_single:
        if re.search(rf"(?<!\w){re.escape(nfc_cue)}(?!\w)", nfc_low):
            return True
        if allow_folded_single or nfc_cue.isascii():
            return bool(re.search(rf"(?<!\w){re.escape(folded_cue)}(?!\w)", folded_low))
        return False
    if nfc_cue in nfc_low:
        return True
    if " " in folded_cue or allow_folded_single or nfc_cue.isascii():
        return folded_cue in folded_low
    return False


def _detect_aspects(text: str) -> list[str]:
    nfc_low = norm_vi_key(text)
    folded_low = _fold_text(nfc_low)
    has_vi_accents = any(ord(ch) > 127 for ch in nfc_low)
    hits: list[str] = []
    for asp, cues in _load_aspect_cues():
        if any(_cue_matches(c, nfc_low, folded_low, allow_folded_single=not has_vi_accents) for c in cues):
            hits.append(asp)
    return hits


def _protect_compound_aliases(query: str, linked_entities: list[str]) -> list[str]:
    """F-02: Giữ nguyên thực thể ghép dài nhất từ KG trước khi tách mệnh đề."""
    q_nfc = unicodedata.normalize("NFC", query or "")
    q_norm = norm_vi_key(q_nfc)
    q_fold = _fold_text(q_nfc)
    ordered = sorted(
        {unicodedata.normalize("NFC", str(e).strip()) for e in (linked_entities or []) if str(e).strip()},
        key=lambda s: (-len(s), s.lower()),
    )
    kept: list[str] = []
    used_spans: list[tuple[int, int]] = []
    for name in ordered:
        nn = norm_vi_key(name)
        if len(nn) < 2:
            continue
        pos = q_norm.find(nn)
        if pos < 0:
            nf = _fold_text(name)
            pos = q_fold.find(nf) if len(nf) >= 3 else -1
            end_pos = pos + len(nf)
        else:
            end_pos = pos + len(nn)
        if pos < 0:
            continue
        span = (pos, end_pos)
        if any(not (span[1] <= s or span[0] >= e) for s, e in used_spans):
            continue
        used_spans.append(span)
        kept.append(name)
    return kept


def _is_substantial_comma_part(part_restored: str, protected_keys: set[str]) -> bool:
    clean = part_restored.strip(" ,;?.!")
    if not clean:
        return False
    if norm_vi_key(clean) in protected_keys or _fold_text(clean) in protected_keys:
        return False
    # Leading locative/temporal context phrase without its own question word or aspect is NOT an independent ask
    if (
        re.match(
            r"^(?:ở|tại|trong|vào|với|đối\s+với|khi|nếu|về|o|tai|doi\s+voi|ve)\s+"
            r"(?:vùng|miền|tỉnh|huyện|đồng\s+bằng|đbscl|vụ|mùa|điều\s+kiện|giai\s+đoạn|"
            r"vung|mien|tinh|huyen|dong\s+bang|dbscl|vu|mua|dieu\s+kien|giai\s+doan)\b",
            clean,
            re.IGNORECASE,
        )
        and not _INTERROGATIVE_RE.search(clean)
        and all(a in {"environment", "region", "season"} for a in _detect_aspects(clean))
    ):
        return False
    if _CLAUSE_STARTER_RE.search(clean):
        return True
    if _detect_aspects(clean):
        return True
    if _INTERROGATIVE_RE.search(clean) and len(clean.split()) >= 2:
        return True
    return len(clean.split()) >= 4


def _mask_protected_entities(text: str, protected_entities: list[str]) -> tuple[str, dict[str, str]]:
    """Thay thế thực thể được bảo vệ (dài nhất trước, không phân biệt hoa thường) bằng `__ENT_i__`."""
    nfc_text = unicodedata.normalize("NFC", text or "")
    ordered = sorted(
        {unicodedata.normalize("NFC", e) for e in protected_entities if e},
        key=lambda s: (-len(s), s.lower()),
    )
    if not ordered or not nfc_text:
        return nfc_text, {}
    pattern = re.compile("|".join(re.escape(ent) for ent in ordered), re.IGNORECASE)
    tokens: dict[str, str] = {}
    ent_to_ph: dict[str, str] = {}

    def _replace(match: re.Match[str]) -> str:
        matched_text = match.group(0)
        key = matched_text.lower()
        ph = ent_to_ph.get(key)
        if ph is None:
            ph = f"__ENT_{len(tokens)}__"
            ent_to_ph[key] = ph
            canonical = next((e for e in ordered if e.lower() == key), matched_text)
            tokens[ph] = canonical
        return ph

    return pattern.sub(_replace, nfc_text), tokens


def _restore_protected_entities(text: str, tokens: dict[str, str]) -> str:
    """Khôi phục tên thực thể thật từ các placeholder `__ENT_i__`."""
    if not tokens:
        return text
    return re.sub(r"__ENT_\d+__", lambda m: tokens.get(m.group(0), m.group(0)), text)


def _split_clauses_protecting_entities(query: str, protected_entities: list[str]) -> list[str]:
    """Tách mệnh đề nhưng tuyệt đối không cắt ngang tên thực thể ghép đã liên kết (`F-02`)."""
    nfc_query = unicodedata.normalize("NFC", query or "")
    masked, tokens = _mask_protected_entities(nfc_query, protected_entities)

    def _restore(seg: str) -> str:
        return _restore_protected_entities(seg, tokens).strip(" ,;?.!")

    protected_keys = {norm_vi_key(e) for e in protected_entities} | {_fold_text(e) for e in protected_entities}
    strong_parts = [p.strip(" ,;?.!") for p in _STRONG_CLAUSE_SPLIT_RE.split(masked) if p.strip(" ,;?.!")]
    out: list[str] = []
    for seg in strong_parts:
        comma_parts = [cp.strip(" ,;?.!") for cp in re.split(r",\s+", seg) if cp.strip(" ,;?.!")]
        if len(comma_parts) <= 1:
            restored = _restore(seg)
            if restored:
                out.append(restored)
            continue
        merged_buf = comma_parts[0]
        for nxt in comma_parts[1:]:
            left_rest = _restore(merged_buf)
            right_rest = _restore(nxt)
            is_topic_then = bool(re.match(r"^(?:__ENT_\d+__\s+)?(?:thì|thi)\b", nxt, re.IGNORECASE))
            if (
                not is_topic_then
                and _is_substantial_comma_part(right_rest, protected_keys)
                and (_is_substantial_comma_part(left_rest, protected_keys) or len(comma_parts) >= 4)
            ):
                if left_rest:
                    out.append(left_rest)
                merged_buf = nxt
            else:
                merged_buf = f"{merged_buf}, {nxt}"
        tail_rest = _restore(merged_buf)
        if tail_rest:
            out.append(tail_rest)
    return out or ([nfc_query.strip()] if nfc_query.strip() else [])


def _has_negative_non_infection(text: str) -> bool:
    """F-04: Phát hiện cụm 'không nhiễm / chưa nhiễm' để gắn cờ negative_constraint thay vì suy sang KHANG."""
    low = _fold_text(text)
    return bool(re.search(r"\b(?:khong|chua|it)\s+nhiem\b", low))


def _check_plan_coverage(
    orig_query: str,
    protected_entities: list[str],
    shared_ents: list[str],
    asks: list[SubQueryAsk],
) -> tuple[bool, str]:
    """Kiểm độ phủ: thực thể, mã giống, số liệu, khía cạnh và phủ định (NFC + accent-folded) không được biến mất."""
    nfc_query = unicodedata.normalize("NFC", orig_query or "")
    raw_blob = unicodedata.normalize(
        "NFC",
        " ".join(shared_ents)
        + " "
        + " ".join(f"{a.subject} {a.aspect} {a.requirement} {a.span}" for a in asks),
    )
    blob = norm_vi_key(raw_blob)
    folded_query = _fold_text(nfc_query)
    folded_blob = _fold_text(raw_blob)
    norm_orig = norm_vi_key(nfc_query)

    blob_dot = re.sub(r"(?<=\d),(?=\d)", ".", blob)
    for num in _NUMBER_RE.findall(nfc_query):
        if num.replace(",", ".") not in blob_dot and num not in blob:
            return False, f"dropped_number:{num}"
    for code in _CODE_RE.findall(nfc_query):
        if len(code) >= 2 and norm_vi_key(code) not in blob and _fold_text(code) not in folded_blob:
            return False, f"dropped_code:{code}"
    for ent in protected_entities:
        en = norm_vi_key(ent)
        ef = _fold_text(ent)
        if len(en) >= 3:
            if en in norm_orig:
                if en not in blob and ef not in folded_blob:
                    return False, f"dropped_entity:{ent}"
            elif ef not in folded_blob:
                return False, f"dropped_entity:{ent}"

    aspect_map = dict(_load_aspect_cues())
    for aspect in _detect_aspects(nfc_query):
        cues = aspect_map.get(aspect, ())
        has_aspect_label = _fold_text(aspect) in folded_blob
        has_cue = any(_cue_matches(cue, blob, folded_blob, allow_folded_single=True) for cue in cues)
        if not has_aspect_label and not has_cue:
            return False, f"dropped_aspect:{aspect}"

    has_neg_flag = any(bool(a.negative_constraint) for a in asks)
    if _NEGATION_FOLDED_RE.search(folded_query) and not has_neg_flag and not _NEGATION_FOLDED_RE.search(folded_blob):
        return False, "dropped_negation"
    return True, ""


def _build_deterministic_plan(
    query: str,
    protected_entities: list[str],
) -> StructuredQueryPlan:
    q = unicodedata.normalize("NFC", (query or "").strip())
    q_masked, entity_tokens = _mask_protected_entities(q, protected_entities)
    qn = _fold_text(q)
    qn_masked = _fold_text(q_masked)
    aspects = _detect_aspects(q)
    is_multihop = bool(_MULTIHOP_RE.search(q) or _MULTIHOP_FOLDED_RE.search(qn))
    is_compare = bool(_COMPARE_RE.search(q) or _COMPARE_FOLDED_RE.search(qn))
    has_conj_and = bool(_CONJUNCTIVE_AND_RE.search(q_masked) or _CONJUNCTIVE_FOLDED_RE.search(qn_masked))
    has_repeated_head_or = bool(_REPEATED_HEAD_OR_RE.search(q_masked) or _REPEATED_HEAD_OR_FOLDED_RE.search(qn_masked))
    has_dual_stress = ("phen" in qn_masked and "man" in qn_masked and not has_repeated_head_or)
    clauses = _split_clauses_protecting_entities(q, protected_entities)

    shared_ents = list(protected_entities)
    target_hops: list[str] = []
    if is_multihop:
        for asp in ("pesticide", "symptoms", "origin_author", "cultivation", "legality"):
            if asp in aspects:
                target_hops.append(asp)
        asks = [
            SubQueryAsk(
                subject=shared_ents[0] if shared_ents else "",
                aspect=",".join(aspects) or "multihop",
                requirement=q,
                span=q,
                negative_constraint=_has_negative_non_infection(q),
                ask_id="A1",
            )
        ]
        return StructuredQueryPlan(
            query_type="MULTIHOP_CHAIN",
            logic="AND",
            shared={"entities": shared_ents},
            asks=asks,
            target_hops=target_hops,
            used_slm=False,
            fallback_reason="deterministic_multihop",
        )

    if has_repeated_head_or:
        sub_asks: list[SubQueryAsk] = []
        or_parts = re.split(
            r"\s+(?:và|va)\s+(?=(?:giống|cây|thuốc|bệnh|giong|cay|thuoc|benh)\b)",
            q_masked,
            flags=re.IGNORECASE,
        )
        restored_parts = [
            _restore_protected_entities(p, entity_tokens).strip(" ,;?.!")
            for p in or_parts
            if p.strip(" ,;?.!")
        ]
        for idx, part in enumerate([p for p in restored_parts if p], start=1):
            sub_asks.append(
                SubQueryAsk(
                    subject=shared_ents[0] if shared_ents else "",
                    aspect=",".join(_detect_aspects(part)) or "general",
                    requirement=part,
                    span=part,
                    negative_constraint=_has_negative_non_infection(part),
                    ask_id=f"A{idx}",
                )
            )
        repeated_type: QueryType = "MULTI_INTENT" if len(sub_asks) >= 2 else "SINGLE"
        return StructuredQueryPlan(
            query_type=repeated_type,
            logic="OR" if repeated_type == "MULTI_INTENT" else "AND",
            shared={"entities": shared_ents},
            asks=sub_asks or [SubQueryAsk(subject="", aspect="general", requirement=q, span=q, ask_id="A1")],
            used_slm=False,
            fallback_reason="deterministic_repeated_head_or",
        )

    if (has_conj_and or has_dual_stress) and not is_compare:
        asks = [
            SubQueryAsk(
                subject=shared_ents[0] if shared_ents else "",
                aspect=",".join(aspects) or "conjunctive",
                requirement=q,
                span=q,
                negative_constraint=_has_negative_non_infection(q),
                ask_id="A1",
            )
        ]
        return StructuredQueryPlan(
            query_type="SINGLE_CONJUNCTIVE",
            logic="AND",
            shared={"entities": shared_ents},
            asks=asks,
            used_slm=False,
            fallback_reason="deterministic_conjunctive_and",
        )

    if is_compare and len(protected_entities) >= 2:
        return StructuredQueryPlan(
            query_type="COMPARATIVE",
            logic="AND",
            shared={"entities": shared_ents},
            asks=[
                SubQueryAsk(
                    subject=" vs ".join(shared_ents),
                    aspect=",".join(aspects) or "comparison",
                    requirement=q,
                    span=q,
                    negative_constraint=_has_negative_non_infection(q),
                    ask_id="A1",
                )
            ],
            used_slm=False,
            fallback_reason="deterministic_comparative",
        )

    if len(clauses) >= 2 and (len(aspects) >= 2 or len(clauses) > 2):
        sub_asks_m: list[SubQueryAsk] = []
        for idx, cl in enumerate(clauses, start=1):
            cl_ents = _protect_compound_aliases(cl, protected_entities)
            subj = cl_ents[0] if cl_ents else (shared_ents[0] if len(shared_ents) == 1 else "")
            cl_asps = _detect_aspects(cl)
            sub_asks_m.append(
                SubQueryAsk(
                    subject=subj,
                    aspect=",".join(cl_asps) or "general",
                    requirement=cl,
                    span=cl,
                    negative_constraint=_has_negative_non_infection(cl),
                    ask_id=f"A{idx}",
                )
            )
        return StructuredQueryPlan(
            query_type="MULTI_INTENT",
            logic="AND",
            shared={"entities": shared_ents},
            asks=sub_asks_m,
            used_slm=False,
            fallback_reason="deterministic_multi_clause",
        )

    return StructuredQueryPlan(
        query_type="SINGLE",
        logic="AND",
        shared={"entities": shared_ents},
        asks=[
            SubQueryAsk(
                subject=shared_ents[0] if shared_ents else "",
                aspect=",".join(aspects) or "general",
                requirement=q,
                span=q,
                negative_constraint=_has_negative_non_infection(q),
                ask_id="A1",
            )
        ],
        used_slm=False,
        fallback_reason="deterministic_simple",
    )


def _is_v711_backend(backend: Any, backend_status: dict[str, Any]) -> bool:
    version_values = (
        backend_status.get("contract_version"),
        backend_status.get("schema_version"),
        backend_status.get("prompt_version"),
    )
    model_name = str(
        backend_status.get("model_name")
        or getattr(backend, "model_name", "")
        or ""
    ).lower()
    return (
        backend_status.get("is_v711_model") is True
        or any(
            str(value or "").strip().lower().startswith(("7.11", "v7.11", "v711"))
            for value in version_values
        )
        or "v711" in model_name
    )


class QueryDecomposer:
    """Phân tách câu hỏi phức tạp thành kế hoạch slot có cấu trúc bằng Qwen3-1.7B + kiểm chứng F-01..F-05."""

    CHUNK_SIZE = 4

    def __init__(self, backend: LocalSLMBackend | None = None, *, timeout_s: float = 4.5) -> None:
        self.backend = backend
        self.timeout_s = float(timeout_s)

    def _is_complex_query(self, query: str, protected_entities: list[str]) -> bool:
        q = unicodedata.normalize("NFC", (query or "").strip())
        q_masked, _ = _mask_protected_entities(q, protected_entities)
        qf_masked = _fold_text(q_masked)
        qf = _fold_text(q)
        aspects = _detect_aspects(q)
        clauses = _split_clauses_protecting_entities(q, protected_entities)
        has_coord_conj = bool(re.search(r"\b(?:và|cùng|hoặc|hay|với|nhưng|va|cung|hoac|voi|nhung)\b", q_masked, re.IGNORECASE))
        return (
            len(aspects) >= 2
            or len(clauses) >= 2
            or len(protected_entities) >= 2
            or has_coord_conj
            or len(q.split()) >= 8
            or bool(_CONJUNCTIVE_AND_RE.search(q_masked) or _CONJUNCTIVE_FOLDED_RE.search(qf_masked))
            or bool(_MULTIHOP_RE.search(q) or _MULTIHOP_FOLDED_RE.search(qf))
            or bool(_REPEATED_HEAD_OR_RE.search(q_masked) or _REPEATED_HEAD_OR_FOLDED_RE.search(qf_masked))
            or bool(_COMPARE_RE.search(q) or _COMPARE_FOLDED_RE.search(qf))
        )

    def decompose(
        self,
        query: str,
        *,
        linked_entities: list[str] | None = None,
        use_slm: bool = True,
    ) -> StructuredQueryPlan:
        q = unicodedata.normalize("NFC", (query or "").strip())
        protected_entities = _protect_compound_aliases(q, linked_entities or [])
        det_plan = _build_deterministic_plan(q, protected_entities)
        if not use_slm or self.backend is None:
            return det_plan

        backend_status: dict[str, Any] = {}
        try:
            if hasattr(self.backend, "status"):
                raw_status = self.backend.status()
                backend_status = raw_status if isinstance(raw_status, dict) else {}
            if not self.backend.is_available():
                return det_plan
        except Exception:  # noqa: BLE001 - backend implementations may raise arbitrary runtime errors
            return det_plan

        legacy = not _is_v711_backend(self.backend, backend_status)
        if not self._is_complex_query(q, protected_entities):
            return det_plan
        clauses = _split_clauses_protecting_entities(q, protected_entities)
        chunks = [clauses[i : i + self.CHUNK_SIZE] for i in range(0, len(clauses), self.CHUNK_SIZE)] or [[q]]
        ent_hint = ", ".join(protected_entities) if protected_entities else "(chưa có)"
        t0 = time.perf_counter()
        asks: list[SubQueryAsk] = []
        shared_ents: list[str] = []
        chunk_types: list[str] = []
        chunk_logics: list[str] = []
        target_hops: list[str] = []
        total_latency = 0.0
        try:
            try:
                supports_schema = "json_schema" in inspect.signature(self.backend.generate).parameters
            except (TypeError, ValueError):
                supports_schema = False
            for chunk in chunks:
                chunk_query = "; ".join(chunk)
                if legacy:
                    system_prompt = SYSTEM_QUERY_DECOMPOSER
                    user_prompt = (
                        f"Câu hỏi: {chunk_query}\n"
                        f"Thực thể đã nhận diện (không được tách đôi): {ent_hint}"
                    )
                else:
                    system_prompt = SYSTEM_PROMPTS_V711["decompose_query"]
                    user_prompt = json.dumps(
                        {"query": chunk_query, "linked_entities": protected_entities},
                        ensure_ascii=False,
                    )
                gen_kwargs: dict[str, Any] = {
                    "max_tokens": max(256, int(len(chunk_query) * 3.0) + 192),
                    "temperature": 0.0,
                    "json_mode": True,
                    "timeout_s": self.timeout_s,
                }
                if supports_schema and not legacy:
                    gen_kwargs["json_schema"] = JSON_SCHEMAS_V711["decompose_query"]

                raw, status, lat_ms = self.backend.generate(system_prompt, user_prompt, **gen_kwargs)
                total_latency += float(lat_ms or 0.0)
                if not raw or status != "ok":
                    return det_plan
                cleaned = strip_json_fences(strip_thinking_tags(raw))
                match = _JSON_OBJ_RE.search(cleaned)
                if not match:
                    return det_plan
                obj = json.loads(match.group(0))
                if not isinstance(obj, dict):
                    return det_plan

                this_type = obj.get("query_type")
                this_logic = obj.get("logic")
                this_shared = obj.get("shared_entities")
                this_asks = obj.get("asks")
                this_hops = obj.get("target_hops")
                if (
                    not isinstance(this_type, str)
                    or this_type not in _VALID_QUERY_TYPES
                    or not isinstance(this_logic, str)
                    or this_logic not in {"AND", "OR"}
                    or not isinstance(this_shared, list)
                    or not all(isinstance(x, str) for x in this_shared)
                    or not isinstance(this_hops, list)
                    or not all(isinstance(x, str) for x in this_hops)
                    or not isinstance(this_asks, list)
                    or not this_asks
                ):
                    return det_plan

                if this_type in _AND_ONLY_QUERY_TYPES:
                    this_logic = "AND"
                chunk_types.append(this_type)
                chunk_logics.append(this_logic)

                for entity in this_shared:
                    entity_nfc = unicodedata.normalize("NFC", entity.strip())
                    if entity_nfc and not any(
                        norm_vi_key(entity_nfc) == norm_vi_key(existing) for existing in shared_ents
                    ):
                        shared_ents.append(entity_nfc)
                for hop in this_hops:
                    hop_nfc = unicodedata.normalize("NFC", hop.strip())
                    if hop_nfc and hop_nfc not in target_hops:
                        target_hops.append(hop_nfc)

                for item in this_asks:
                    if not isinstance(item, dict):
                        return det_plan
                    subject = item.get("subject")
                    aspect = item.get("aspect")
                    requirement = item.get("requirement")
                    span = item.get("span")
                    negative = item.get("negative_constraint")
                    condition_raw = item.get("condition", "")
                    ask_id_raw = item.get("ask_id")
                    if (
                        not all(isinstance(value, str) for value in (subject, aspect, requirement, span))
                        or not isinstance(negative, bool)
                        or not isinstance(condition_raw, str)
                    ):
                        return det_plan
                    if ask_id_raw is not None and not isinstance(ask_id_raw, str):
                        return det_plan
                    if not legacy and (not isinstance(ask_id_raw, str) or not ask_id_raw.strip()):
                        return det_plan

                    subject = unicodedata.normalize("NFC", subject.strip())
                    aspect = unicodedata.normalize("NFC", aspect.strip())
                    requirement = unicodedata.normalize("NFC", requirement.strip())
                    span = unicodedata.normalize("NFC", span.strip())
                    condition = unicodedata.normalize("NFC", condition_raw.strip())
                    if not requirement and not span:
                        return det_plan
                    if not subject:
                        if len(this_shared) == 1:
                            subject = unicodedata.normalize("NFC", this_shared[0].strip())
                        elif this_shared:
                            subject = ", ".join(
                                unicodedata.normalize("NFC", s.strip()) for s in this_shared if s.strip()
                            )
                        elif len(protected_entities) == 1:
                            subject = protected_entities[0]

                    asks.append(
                        SubQueryAsk(
                            subject=subject,
                            aspect=aspect or "general",
                            requirement=requirement or span,
                            span=span or requirement,
                            condition=condition,
                            negative_constraint=negative,
                            ask_id=f"A{len(asks) + 1}",
                        )
                    )
        except Exception:  # noqa: BLE001 - backend implementations may raise arbitrary runtime errors
            return det_plan

        for entity in protected_entities:
            if not any(norm_vi_key(entity) == norm_vi_key(value) for value in shared_ents):
                shared_ents.append(entity)
        if not asks or not chunk_types:
            return det_plan

        if "MULTIHOP_CHAIN" in chunk_types:
            qtype: QueryType = "MULTIHOP_CHAIN"
            logic: LogicOp = "AND"
        elif len(chunks) > 1 and ("MULTI_INTENT" in chunk_types or (len(asks) >= 2 and chunk_types[0] == "SINGLE")):
            qtype = "MULTI_INTENT"
            logic = (
                "OR"
                if any(ct == "MULTI_INTENT" and cl == "OR" for ct, cl in zip(chunk_types, chunk_logics))
                else "AND"
            )
        else:
            qtype = chunk_types[0]  # type: ignore[assignment]
            logic = "OR" if chunk_logics[0] == "OR" else "AND"

        if qtype in _AND_ONLY_QUERY_TYPES:
            logic = "AND"
        q_masked, _ = _mask_protected_entities(q, protected_entities)
        qf_masked = _fold_text(q_masked)
        if (
            qtype == "MULTI_INTENT"
            and len(chunks) == 1
            and ";" not in q
            and (_CONJUNCTIVE_AND_RE.search(q_masked) or _CONJUNCTIVE_FOLDED_RE.search(qf_masked))
            and not (_REPEATED_HEAD_OR_RE.search(q_masked) or _REPEATED_HEAD_OR_FOLDED_RE.search(qf_masked))
        ):
            qtype, logic = "SINGLE_CONJUNCTIVE", "AND"
            merged_req = "; ".join(dict.fromkeys(ask.requirement for ask in asks))
            merged_asp = ",".join(dict.fromkeys(ask.aspect for ask in asks if ask.aspect))
            asks = [
                SubQueryAsk(
                    subject=shared_ents[0] if shared_ents else asks[0].subject,
                    aspect=merged_asp or "conjunctive",
                    requirement=merged_req or q,
                    span=q,
                    negative_constraint=any(ask.negative_constraint for ask in asks),
                    ask_id="A1",
                )
            ]
        if det_plan.query_type == "MULTIHOP_CHAIN" and qtype == "SINGLE":
            qtype, logic = "MULTIHOP_CHAIN", "AND"

        ok_cov, cov_reason = _check_plan_coverage(q, protected_entities, shared_ents, asks)
        if not ok_cov:
            return StructuredQueryPlan(
                det_plan.query_type,
                det_plan.logic,
                det_plan.shared,
                det_plan.asks,
                det_plan.target_hops,
                True,
                f"slm_coverage_rejected:{cov_reason}",
                total_latency,
            )
        return StructuredQueryPlan(
            qtype,
            logic,
            {"entities": shared_ents},
            asks,
            target_hops or det_plan.target_hops,
            True,
            "",
            total_latency or round((time.perf_counter() - t0) * 1000.0, 1),
        )

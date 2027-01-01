"""Đọc tuần tự theo từng phần nhỏ, lọc ID-only Map-Filter và ghép mạch lạc xuyên suốt (`SequentialChunkProcessor`)."""

from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from wikicrop_kg.core.contracts_v711 import (
    JSON_SCHEMAS_V711,
    SYSTEM_PROMPTS_V711,
    DraftOutline,
    validate_task_payload,
)
from wikicrop_kg.core.json_utils import norm_vi_key, strip_json_fences
from wikicrop_kg.local_ai.gguf_runner import LocalSLMBackend, strip_thinking_tags
from wikicrop_kg.local_ai.query_decomposer import StructuredQueryPlan

_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")
_SAFETY_TEXT_RE = re.compile(
    r"cảnh\s+báo\s+pháp\s+lý|cấm\s+sử\s+dụng|thời\s+gian\s+cách\s+ly|\bphi\b|thông\s+tư\s+75/2025",
    re.IGNORECASE,
)
_CAVEAT_TEXT_RE = re.compile(
    r"^\s*lưu\s+ý\s*:|lưu\s+ý\s+(?:đánh\s+đổi|phạm\s+vi|dữ\s+liệu|suy\s+luận)",
    re.IGNORECASE,
)
_DOSAGE_TEXT_RE = re.compile(
    r"\bliều\s+lượng\b|\bg/l\b|\bml/l\b|\bkg/ha\b|\bpha\s+\d",
    re.IGNORECASE,
)
_ANAPHORA_PRONOUN_RE = re.compile(
    r"\b(?:giống(?:\s+lúa|\s+cây)?\s+này|dòng(?:\s+lúa|\s+giống)?\s+này|cây(?:\s+trồng)?\s+này|cái\s+này|loại(?:\s+thuốc|\s+phân|\s+cây|\s+giống)?\s+này|loài(?:\s+cây|\s+sâu)?\s+này|căn\s+bệnh\s+này|bệnh\s+này|sâu(?:\s+bệnh|\s+hại)?\s+này|côn\s+trùng\s+này|thuốc\s+này|hoạt\s+chất\s+này|sản\s+phẩm\s+này|chế\s+phẩm\s+này|đối\s+tượng\s+này|nó)\b",
    re.IGNORECASE,
)

# Controlled Vietnamese discourse connectors (NEVER include causal "Vì vậy/Do đó" without explicit causal edge!)
DISCOURSE_CONNECTORS: dict[str, str] = {
    "none": "",
    "them": "Bên cạnh đó, ",
    "tiep": "Tiếp nối chuỗi liên kết, ",
    "ve": "Về nội dung tiếp theo, ",
    "luuy": "Đáng lưu ý, ",
}

@dataclass(frozen=True)
class MicroSection:
    """Một đơn vị thông tin có metadata thực thể, khía cạnh và khóa an toàn."""

    sid: str
    text: str
    entity_key: str = ""
    entity_name: str = ""
    entity_type: str = ""
    aspect: str = "general"
    pinned: bool = False
    is_safety: bool = False
    depends_on: str = ""
    score: float = 0.0
    source_id: str = ""
    hop_order: int = 0
    ask_idx: int = -1
    polarity: str = ""
    ask_id: str = ""
    page_id: int = -1
    order_index: int = -1
    heading_path: str = ""
    page_title: str = ""
    entity_mentions: tuple[str, ...] = ()
    carried_over_entity: bool = False
    overlap_context: str = ""


@dataclass
class RollingLedger:
    """Trạng thái bất biến do Python quản lý xuyên suốt các batch (chống drift F-15)."""

    seen_entities: list[str] = field(default_factory=list)
    last_entity: str = ""
    last_entity_type: str = ""
    locked_sids: list[str] = field(default_factory=list)
    safety_sids: set[str] = field(default_factory=set)
    covered_asks: set[int] = field(default_factory=set)
    missing_asks: list[str] = field(default_factory=list)
    dedup_keys: set[str] = field(default_factory=set)
    conflicts: list[tuple[str, str]] = field(default_factory=list)
    _polarity_by_key: dict[str, tuple[str, str]] = field(default_factory=dict)

    def compact_state(self, total_asks: int) -> dict[str, Any]:
        open_idxs = [i for i in range(total_asks) if i not in self.covered_asks]
        return {
            "seen": self.seen_entities[:],
            "last": self.last_entity,
            "locked": self.locked_sids[:],
            "covered": sorted(self.covered_asks),
            "open": open_idxs,
        }

    def commit(self, sec: MicroSection) -> bool:
        """Ghi nhận 1 section vào sổ cái bất biến; trả False nếu trùng lặp hoàn toàn (`F-14`)."""
        norm_body = re.sub(r"\s+", " ", norm_vi_key(sec.text)).rstrip(".;")
        dedup_k = f"{norm_vi_key(sec.entity_key or sec.entity_name)}|{norm_vi_key(sec.aspect)}|{norm_body}"
        if dedup_k in self.dedup_keys and not sec.is_safety and not sec.pinned:
            return False
        self.dedup_keys.add(dedup_k)

        if sec.entity_name and sec.entity_name not in self.seen_entities:
            self.seen_entities.append(sec.entity_name)
        if sec.entity_name:
            self.last_entity = sec.entity_name
            ek_low = (sec.entity_key or "").lower()
            explicit_t = norm_vi_key(sec.entity_type) if sec.entity_type else ""
            self.last_entity_type = explicit_t or (ek_low.split(":", 1)[0] if ":" in ek_low else "entity")
        if sec.sid not in self.locked_sids:
            self.locked_sids.append(sec.sid)
        if sec.is_safety:
            self.safety_sids.add(sec.sid)
        if sec.ask_idx >= 0:
            self.covered_asks.add(sec.ask_idx)

        # F-14: Detect KHANG vs NHIEM contradictions on same entity+aspect
        if sec.polarity in {"KHANG", "NHIEM"} and (sec.entity_key or sec.entity_name):
            pk = f"{norm_vi_key(sec.entity_key or sec.entity_name)}|{norm_vi_key(sec.aspect)}"
            prev = self._polarity_by_key.get(pk)
            if prev is not None and prev[0] != sec.polarity:
                self.conflicts.append((prev[1], sec.text))
            else:
                self._polarity_by_key[pk] = (sec.polarity, sec.text)
        return True


@dataclass
class ChunkProcessResult:
    """Kết quả lọc tuần tự và ghép nối mạch lạc."""

    kept_sections: list[MicroSection]
    paragraphs: list[str]
    missing_asks: list[str] = field(default_factory=list)
    dropped_count: int = 0
    conflicts_found: int = 0
    used_slm: bool = False
    batches_run: int = 0
    fallback_reason: str = ""
    latency_ms: float = 0.0
    outline: DraftOutline | None = None


def _is_safety_text(text: str) -> bool:
    return bool(_SAFETY_TEXT_RE.search(text or ""))


def _is_caveat_text(text: str) -> bool:
    return bool(_CAVEAT_TEXT_RE.search(text or ""))


def _is_dosage_text(text: str) -> bool:
    return bool(_DOSAGE_TEXT_RE.search(text or ""))


_ENTITY_TYPE_ALIASES: dict[str, str] = {
    "crop": "crop",
    "plant": "crop",
    "variety": "crop",
    "cultivar": "crop",
    "cay": "crop",
    "giong": "crop",
    "caytrong": "crop",
    "cay trong": "crop",
    "giongcay": "crop",
    "giong cay": "crop",
    "phannhomgiong": "crop",
    "phan nhom giong": "crop",
    "disease": "disease",
    "pathogen": "disease",
    "benh": "disease",
    "pest": "pest",
    "insect": "pest",
    "sau": "pest",
    "saubenh": "pest_or_disease",
    "sau benh": "pest_or_disease",
    "con trung": "pest",
    "product": "product",
    "pesticide": "product",
    "chemical": "product",
    "active_ingredient": "product",
    "thuoc": "product",
    "hoat chat": "product",
    "hoatchatduongchat": "product",
    "hoat chat duong chat": "product",
    "san pham": "product",
    "sanphamvattu": "product",
    "san pham vat tu": "product",
    "che pham": "product",
}

_PRONOUN_ENTITY_TYPE_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("disease", ("bệnh này",)),
    ("pest", ("sâu này", "côn trùng này")),
    ("product", ("thuốc này", "hoạt chất này", "sản phẩm này", "chế phẩm này")),
    ("crop", ("giống này", "cây này")),
)

_NOUN_ENTITY_TYPE_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("crop", ("giống", "cây")),
    ("disease", ("bệnh",)),
    ("pest", ("sâu", "côn trùng")),
    ("product", ("thuốc", "hoạt chất", "sản phẩm", "chế phẩm")),
)


def _canonical_entity_type(raw_type: str) -> str:
    normed = norm_vi_key(raw_type)
    if not normed:
        return ""
    return _ENTITY_TYPE_ALIASES.get(normed, normed)


def _earliest_entity_type_cue(text: str) -> str:
    best_pos: int | None = None
    best_type = ""
    for entity_type, terms in _NOUN_ENTITY_TYPE_CUES:
        for term in terms:
            match = re.search(rf"\b{re.escape(term)}\b", text)
            if match and (best_pos is None or match.start() < best_pos):
                best_pos = match.start()
                best_type = entity_type
    return best_type


def _section_entity_type(section: MicroSection, *, pronoun_target: bool = False) -> str:
    explicit = section.entity_type or (section.entity_key.split(":", 1)[0] if ":" in section.entity_key else "")
    if explicit:
        return _canonical_entity_type(explicit)
    text = unicodedata.normalize("NFC", section.text or "").casefold()
    for entity_type, terms in _PRONOUN_ENTITY_TYPE_CUES:
        if any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms):
            return entity_type
    if pronoun_target:
        # Neutral pronouns ("nó", "loại này", "cái này") must not infer a referent type from object nouns.
        return ""
    name_cf = unicodedata.normalize("NFC", section.entity_name or "").casefold()
    if name_cf:
        by_name = _earliest_entity_type_cue(name_cf)
        if by_name:
            return by_name
    return _earliest_entity_type_cue(text)


def _overlap_score(text: str, query: str) -> float:
    q_toks = {t for t in re.findall(r"[a-zà-ỹđ0-9]+", norm_vi_key(query)) if len(t) >= 2}
    t_toks = {t for t in re.findall(r"[a-zà-ỹđ0-9]+", norm_vi_key(text)) if len(t) >= 2}
    if not q_toks or not t_toks:
        return 0.0
    return len(q_toks & t_toks) / len(q_toks)


_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<!\bal\.)(?<!\b[A-ZĐ]\.)(?<!\d)(?<=[.!?])\s+|\n+"
)
_BROKEN_YEAR_OPENER_RE = re.compile(r"^\(\d{4}[a-z]?\)")


def _split_sentences_safe(text: str, *, max_chars: int = 0) -> list[str]:
    """Tách đoạn văn thành câu hoàn chỉnh (bảo toàn số thập phân, tên viết tắt và et al.); fallback `; ` / khoảng trắng nếu câu đơn quá dài."""
    raw = (text or "").strip()
    if not raw:
        return []
    parts = [
        p.strip()
        for p in _SENTENCE_BOUNDARY_RE.split(raw)
        if p and p.strip() and not _BROKEN_YEAR_OPENER_RE.match(p.strip())
    ]
    if not max_chars or max_chars <= 0:
        return parts
    out: list[str] = []
    for part in parts:
        if len(part) <= max_chars:
            out.append(part)
            continue
        sub_parts = [sp.strip() for sp in re.split(r"(?<=;)\s+", part) if sp and sp.strip()]
        for sp in sub_parts:
            if len(sp) <= max_chars:
                out.append(sp)
                continue
            words = sp.split()
            cur: list[str] = []
            cur_len = 0
            for w in words:
                add_len = len(w) + (1 if cur else 0)
                if cur and cur_len + add_len > max_chars:
                    out.append(" ".join(cur))
                    cur = [w]
                    cur_len = len(w)
                else:
                    cur.append(w)
                    cur_len += add_len
            if cur:
                out.append(" ".join(cur))
    return out


class SequentialChunkProcessor:
    """Xử lý ngữ cảnh/bằng chứng dài theo từng batch động theo ngân sách n_ctx và ghép mạch lạc."""

    def __init__(
        self,
        backend: LocalSLMBackend | None = None,
        *,
        char_threshold: int = 0,
        deadline_s: float = 20.0,
    ) -> None:
        self.backend = backend
        self.char_threshold = int(char_threshold)
        self.deadline_s = float(deadline_s)

    def _batch_char_budget(
        self,
        *,
        query: str = "",
        asks_text: list[str] | None = None,
    ) -> int:
        ctx = int(getattr(self.backend, "n_ctx", 4096) or 4096) if self.backend else 4096
        asks_chars = sum(len(a) + 28 for a in (asks_text or []))
        base_chars = len(SYSTEM_PROMPTS_V711["seq_id_filter"]) + len(query) + asks_chars + 512
        prompt_overhead_tokens = max(450, base_chars // 3)
        output_reserve_tokens = 256
        avail_tokens = max(64, ctx - prompt_overhead_tokens - output_reserve_tokens)
        return max(1, avail_tokens * 3)

    def _expand_oversized_sections(
        self,
        sections: list[MicroSection],
        *,
        max_section_chars: int,
    ) -> list[MicroSection]:
        """Tách MicroSection vượt ngân sách n_ctx theo câu và gối đầu 1 câu trước làm ngữ cảnh chỉ đọc (0% lặp đầu ra)."""
        if max_section_chars <= 0:
            return sections
        limit = max(120, int(max_section_chars))
        expanded: list[MicroSection] = []
        parent_to_first_child: dict[str, str] = {}
        for sec in sections:
            if len(sec.text) <= limit:
                expanded.append(sec)
                continue
            sents = _split_sentences_safe(sec.text, max_chars=limit)
            if len(sents) <= 1:
                expanded.append(sec)
                continue
            groups: list[list[str]] = []
            cur_g: list[str] = []
            cur_len = 0
            for sent in sents:
                add_len = len(sent) + (1 if cur_g else 0)
                if cur_g and cur_len + add_len > limit:
                    groups.append(cur_g)
                    cur_g = [sent]
                    cur_len = len(sent)
                else:
                    cur_g.append(sent)
                    cur_len += add_len
            if cur_g:
                groups.append(cur_g)
            if len(groups) <= 1:
                expanded.append(sec)
                continue
            parent_to_first_child[sec.sid] = f"{sec.sid}_p1"
            for idx_g, group_sents in enumerate(groups):
                if idx_g == 0:
                    overlap_ctx = sec.overlap_context
                else:
                    prev_last = groups[idx_g - 1][-1].strip()
                    overlap_ctx = prev_last[-280:].strip() if len(prev_last) > 280 else prev_last
                expanded.append(
                    MicroSection(
                        **{
                            **sec.__dict__,
                            "sid": f"{sec.sid}_p{idx_g + 1}",
                            "text": " ".join(group_sents),
                            "overlap_context": overlap_ctx,
                        }
                    )
                )
        if not parent_to_first_child:
            return expanded
        remapped: list[MicroSection] = []
        for sec in expanded:
            if sec.depends_on and sec.depends_on in parent_to_first_child:
                remapped.append(
                    MicroSection(**{**sec.__dict__, "depends_on": parent_to_first_child[sec.depends_on]})
                )
            else:
                remapped.append(sec)
        return remapped

    def _split_batches(
        self,
        sections: list[MicroSection],
        *,
        query: str = "",
        asks_text: list[str] | None = None,
    ) -> list[list[MicroSection]]:
        budget_chars = self._batch_char_budget(query=query, asks_text=asks_text)
        batches: list[list[MicroSection]] = []
        cur: list[MicroSection] = []
        cur_chars = 0
        for sec in sections:
            overlap_len = (len(sec.overlap_context) + 26) if sec.overlap_context else 0
            slen = len(sec.text) + overlap_len + len(sec.entity_name) + len(sec.aspect) + len(sec.sid) + 48
            if cur and cur_chars + slen > budget_chars:
                batches.append(cur)
                cur = []
                cur_chars = 0
            cur.append(sec)
            cur_chars += slen
        if cur:
            batches.append(cur)
        return batches

    def _enforce_safety_dependencies(
        self,
        all_sections: list[MicroSection],
        kept_ids: set[str],
    ) -> set[str]:
        """F-06 & F-16: Bảo toàn cảnh báo an toàn đã ghim và bắt buộc giữ đủ tiền điều kiện `depends_on`."""
        by_id = {s.sid: s for s in all_sections}
        retained = {sid for sid in kept_ids if sid in by_id}
        retained.update(s.sid for s in all_sections if s.is_safety and s.pinned)
        while True:
            rejected = {
                s.sid
                for s in all_sections
                if s.sid in retained
                and not (s.is_safety and s.pinned)
                and s.depends_on
                and s.depends_on not in retained
            }
            for s in all_sections:
                if s.sid in retained and not (s.is_safety and s.pinned) and _is_dosage_text(s.text):
                    dep_warns = [w for w in all_sections if w.is_safety and w.depends_on == s.sid]
                    if any(w.sid not in retained for w in dep_warns):
                        rejected.add(s.sid)
            if not rejected:
                break
            retained.difference_update(rejected)
        for s in all_sections:
            if s.is_safety and not s.depends_on and s.sid not in retained:
                retained.add(s.sid)
        return {sid for sid in retained if sid in by_id}

    def _resolve_anaphora_carry_over(self, sections: list[MicroSection], query: str) -> list[MicroSection]:
        """Resolve explicit section metadata in source order before entity filtering."""
        parsed: list[MicroSection] = []
        for section in sections:
            page_id, order_index = section.page_id, section.order_index
            match = re.fullmatch(r"u:(-?\d+):(-?\d+)", section.source_id)
            if match:
                page_id = int(match.group(1)) if page_id < 0 else page_id
                order_index = int(match.group(2)) if order_index < 0 else order_index
            parsed.append(MicroSection(**{**section.__dict__, "page_id": page_id, "order_index": order_index}))
        indexed = list(enumerate(parsed))
        # Tie-break duplicate order_index strictly by original input index, never alphabetically by sid.
        ordered = sorted(indexed, key=lambda item: (item[1].page_id, item[1].order_index, item[0]))
        active_by_page: dict[int, tuple[str, str, str, str]] = {}
        output: dict[int, MicroSection] = {}
        for source_index, sec in ordered:
            heading_key = sec.heading_path.strip() or "__lead__"
            eligible_group = sec.page_id >= 0 and sec.order_index >= 0
            if not eligible_group:
                output[source_index] = sec
                continue
            active = active_by_page.get(sec.page_id)
            if active and active[3] != heading_key:
                active = None
                active_by_page[sec.page_id] = ("", "", "", heading_key)
            mentions = list(dict.fromkeys(m for m in sec.entity_mentions if m and norm_vi_key(m) != norm_vi_key(sec.page_title)))
            if sec.entity_name and norm_vi_key(sec.entity_name) != norm_vi_key(sec.page_title):
                mentions = list(dict.fromkeys([sec.entity_name, *mentions]))
            if len(mentions) >= 2:
                active_by_page[sec.page_id] = ("", "", "", heading_key)
                output[source_index] = sec
                continue
            if len(mentions) == 1:
                name = mentions[0]
                key = sec.entity_key if name == sec.entity_name else ""
                entity_type = _section_entity_type(sec, pronoun_target=False)
                active_by_page[sec.page_id] = (key, name, entity_type, heading_key)
                output[source_index] = sec
                continue
            if active and active[1] and _ANAPHORA_PRONOUN_RE.search(sec.text):
                key, name, entity_type, _branch = active
                target_type = _section_entity_type(sec, pronoun_target=True)
                if (
                    target_type
                    and entity_type
                    and target_type != entity_type
                    and not (entity_type == "pest_or_disease" and target_type in {"pest", "disease"})
                ):
                    output[source_index] = sec
                    continue
                resolved_type = entity_type or target_type
                score = _overlap_score(f"[{name}] {sec.text}", query)
                sec = MicroSection(**{
                    **sec.__dict__,
                    "entity_key": key,
                    "entity_name": name,
                    "entity_type": resolved_type,
                    "carried_over_entity": True,
                    "score": score,
                })
                active_by_page[sec.page_id] = active
            output[source_index] = sec
        return [output[i] for i in range(len(parsed))]

    def _call_slm_filter_batch(
        self,
        query: str,
        asks_text: list[str],
        batch: list[MicroSection],
        ledger_state: dict[str, Any],
        timeout_s: float,
        *,
        ask_ids: list[str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[str] | None, list[int], list[int], bool, str, float]:
        if self.backend is None or not self.backend.is_available():
            return None, [], [], False, "no_backend", 0.0
        eff_ask_ids = (
            list(ask_ids)
            if ask_ids and len(ask_ids) == len(asks_text)
            else [f"A{i + 1}" for i in range(len(asks_text))]
        )
        aid_to_idx = {aid: i for i, aid in enumerate(eff_ask_ids)}
        asks = [{"ask_id": eff_ask_ids[i], "requirement": txt} for i, txt in enumerate(asks_text)]
        sec_items = [
            {
                "sid": s.sid,
                "entity": s.entity_name,
                "aspect": s.aspect,
                "text": (f"[Ngữ cảnh câu trước: {s.overlap_context}] {s.text}" if s.overlap_context else s.text),
            }
            for s in batch
        ]
        user_prompt = json.dumps({"query": query, "asks": asks, "ledger": {
            "seen": ledger_state.get("seen", []),
            "covered": [eff_ask_ids[i] for i in ledger_state.get("covered", []) if 0 <= i < len(eff_ask_ids)],
            "open": [eff_ask_ids[i] for i in ledger_state.get("open", []) if 0 <= i < len(eff_ask_ids)],
        }, "sections": sec_items}, ensure_ascii=False)
        try:
            import inspect
            gen_kwargs: dict[str, Any] = {
                "max_tokens": 256,
                "temperature": 0.0,
                "json_mode": True,
                "timeout_s": timeout_s,
            }
            gen_params = inspect.signature(self.backend.generate).parameters
            if "json_schema" in gen_params:
                gen_kwargs["json_schema"] = JSON_SCHEMAS_V711["seq_id_filter"]
            if "cancel_event" in gen_params and cancel_event is not None:
                gen_kwargs["cancel_event"] = cancel_event
            if "lock_wait_s" in gen_params:
                gen_kwargs["lock_wait_s"] = max(2.0, float(getattr(self.backend, "lock_wait_s", 2.0)))
            raw, status, lat_ms = self.backend.generate(SYSTEM_PROMPTS_V711["seq_id_filter"], user_prompt, **gen_kwargs)
        except (OSError, RuntimeError, ValueError, TypeError, TimeoutError):
            return None, [], [], False, "backend_error", 0.0
        if not raw or status != "ok":
            return None, [], [], False, status or "empty_output", lat_ms
        cleaned = strip_json_fences(strip_thinking_tags(raw))
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            m_obj = _JSON_OBJ_RE.search(cleaned)
            if not m_obj:
                return None, [], [], True, "invalid_json", lat_ms
            try:
                obj = json.loads(m_obj.group(0))
            except json.JSONDecodeError:
                return None, [], [], True, "invalid_json", lat_ms
        if not isinstance(obj, dict):
            return None, [], [], True, "invalid_json", lat_ms
        ok_payload, val_reason = validate_task_payload(
            "seq_id_filter", user_prompt, json.dumps(obj, ensure_ascii=False)
        )
        if not ok_payload:
            return None, [], [], True, f"invalid_payload:{val_reason}", lat_ms
        keep_ids = obj["keep_ids"]
        cov_idxs = [aid_to_idx[aid] for aid in obj["covered_ask_ids"] if aid in aid_to_idx]
        miss_idxs = [aid_to_idx[aid] for aid in obj["missing_ask_ids"] if aid in aid_to_idx]
        return keep_ids, cov_idxs, miss_idxs, True, "", lat_ms

    def _pick_connectors(
        self,
        chunks: list[MicroSection],
        *,
        remaining_s: float,
    ) -> list[str]:
        """Chọn từ nối mạch lạc giữa các chunk; mặc định luật tất định, tùy chọn Qwen3-1.7B nếu còn ngân sách."""
        n = len(chunks)
        if n == 0:
            return []
        defaults: list[str] = ["none"]
        for i in range(1, n):
            prev_c, cur_c = chunks[i - 1], chunks[i]
            if cur_c.is_safety or _is_caveat_text(cur_c.text):
                defaults.append("luuy")
            elif prev_c.hop_order < cur_c.hop_order and cur_c.hop_order > 0:
                defaults.append("tiep")
            elif prev_c.ask_idx != cur_c.ask_idx and cur_c.ask_idx >= 0:
                defaults.append("ve")
            elif norm_vi_key(prev_c.entity_name) == norm_vi_key(cur_c.entity_name):
                defaults.append("them")
            else:
                defaults.append("none")

        if (
            n < 2
            or self.backend is None
            or not self.backend.is_available()
            or remaining_s < 1.8
        ):
            return defaults

        picked_defaults = defaults[:]
        ctx = int(getattr(self.backend, "n_ctx", 4096) or 4096)
        sys_tokens = max(256, len(SYSTEM_PROMPTS_V711["pick_connectors"]) // 3 + 128)
        budget_chars = max(256, (ctx - sys_tokens - max(64, n * 6)) * 3)
        start = 0
        while start < n:
            end = start
            cur_chars = 0
            while end < n:
                c = chunks[end]
                est = len(c.text) + len(c.entity_name) + len(c.aspect) + 80
                if end > start and cur_chars + est > budget_chars:
                    break
                cur_chars += est
                end += 1
            window = chunks[start:end]
            if len(window) >= 2:
                blocks = [
                    {
                        "block_id": f"B{start + i + 1}",
                        "ask_id": c.ask_id or (f"A{c.ask_idx + 1}" if c.ask_idx >= 0 else ""),
                        "entity": c.entity_name,
                        "aspect": c.aspect,
                        "hop_order": int(c.hop_order),
                        "preview": c.text,
                    }
                    for i, c in enumerate(window)
                ]
                user_json = json.dumps({"blocks": blocks}, ensure_ascii=False)
                try:
                    import inspect
                    gen_kwargs: dict[str, Any] = {
                        "max_tokens": max(48, len(window) * 8),
                        "temperature": 0.0,
                        "json_mode": True,
                        "timeout_s": min(2.5, remaining_s),
                    }
                    if "json_schema" in inspect.signature(self.backend.generate).parameters:
                        gen_kwargs["json_schema"] = JSON_SCHEMAS_V711["pick_connectors"]
                    raw, status, _lat = self.backend.generate(
                        SYSTEM_PROMPTS_V711["pick_connectors"], user_json, **gen_kwargs
                    )
                    if raw and status == "ok":
                        cleaned = strip_json_fences(strip_thinking_tags(raw))
                        try:
                            obj = json.loads(cleaned)
                        except json.JSONDecodeError:
                            m_obj = _JSON_OBJ_RE.search(cleaned)
                            obj = json.loads(m_obj.group(0)) if m_obj else {}
                        if isinstance(obj, dict) and validate_task_payload(
                            "pick_connectors", user_json, json.dumps(obj, ensure_ascii=False)
                        )[0]:
                            picked = obj["connectors"]
                            if start == 0:
                                picked_defaults[0] = "none"
                            for j, value in enumerate(picked):
                                i = start + j
                                if j == 0 and start > 0:
                                    continue
                                if i and str(value) in DISCOURSE_CONNECTORS:
                                    picked_defaults[i] = str(value)
                except (OSError, RuntimeError, ValueError, TypeError, TimeoutError, json.JSONDecodeError):
                    pass
            if end >= n:
                break
            start = end - 1 if end - 1 > start else end
        return picked_defaults

    def process(
        self,
        query: str,
        sections: list[MicroSection],
        *,
        plan: StructuredQueryPlan | None = None,
        focus_entity_keys: set[str] | None = None,
        use_slm: bool = True,
        deadline_s: float | None = None,
        stitch_discourse: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> ChunkProcessResult:
        """Lọc tuần tự các section theo ID-only Map-Filter + ghép mạch lạc với RollingLedger bất biến."""
        if cancel_event is not None and cancel_event.is_set():
            return ChunkProcessResult(kept_sections=list(sections or ()), paragraphs=[s.text for s in (sections or ()) if s.text], fallback_reason="cancelled")
        if not sections:
            return ChunkProcessResult(kept_sections=[], paragraphs=[], fallback_reason="empty_sections")

        t_start = time.monotonic()
        eff_deadline = self.deadline_s if deadline_s is None else float(deadline_s)

        # Chuẩn hóa tự động cờ an toàn & caveat từ nội dung section (F-06, F-16)
        norm_secs: list[MicroSection] = []
        for s in sections:
            auto_safety = s.is_safety or _is_safety_text(s.text)
            auto_pin = s.pinned or (auto_safety and not s.depends_on) or (_is_caveat_text(s.text) and not s.depends_on)
            norm_secs.append(
                MicroSection(
                    sid=s.sid,
                    text=s.text.strip(),
                    entity_key=s.entity_key,
                    entity_name=s.entity_name,
                    entity_type=s.entity_type,
                    aspect=s.aspect,
                    pinned=auto_pin,
                    is_safety=auto_safety,
                    depends_on=s.depends_on,
                    score=s.score if s.score else _overlap_score(s.text, query),
                    source_id=s.source_id,
                    hop_order=s.hop_order,
                    ask_idx=s.ask_idx,
                    polarity=s.polarity,
                    ask_id=s.ask_id,
                    page_id=s.page_id,
                    order_index=s.order_index,
                    heading_path=s.heading_path,
                    page_title=s.page_title,
                    entity_mentions=tuple(s.entity_mentions),
                    carried_over_entity=s.carried_over_entity,
                )
            )

        plan_ask_pairs: list[tuple[str, str]] = (
            [
                ((a.ask_id or f"A{idx + 1}"), a.requirement)
                for idx, a in enumerate(plan.asks)
                if a.requirement
            ]
            if plan
            else []
        )
        plan_reqs = [req for _, req in plan_ask_pairs]
        ask_ids = [aid for aid, _ in plan_ask_pairs] if plan_ask_pairs else ["A1"]
        asks_text = plan_reqs or ([query] if query.strip() else ["(truy vấn)"])
        norm_secs = self._resolve_anaphora_carry_over(norm_secs, query)
        max_section_chars = max(320, int(self._batch_char_budget(query=query, asks_text=asks_text) * 0.65))
        norm_secs = self._expand_oversized_sections(norm_secs, max_section_chars=max_section_chars)

        pinned = [s for s in norm_secs if s.pinned]
        non_pinned = [s for s in norm_secs if not s.pinned]
        total_non_pinned_chars = sum(len(s.text) for s in non_pinned)

        # F-07: Entity-first hard filter trước khi xếp hạng score
        focus_keys = {k.strip().lower() for k in (focus_entity_keys or set()) if k and k.strip()}
        if focus_keys:
            ent_matched = [s for s in non_pinned if not s.entity_key or s.entity_key.lower() in focus_keys]
            # Giữ fallback nếu filter quá chặt làm rỗng toàn bộ
            filter_pool = ent_matched if ent_matched else non_pinned
        else:
            filter_pool = non_pinned

        ledger = RollingLedger()
        for p in pinned:
            ledger.commit(p)

        kept_ids: set[str] = {p.sid for p in pinned}
        used_slm = False
        batches_run = 0
        total_lat_ms = 0.0
        fb_reason = ""
        slm_missing_ask_idxs: set[int] = set()

        slm_ready = bool(use_slm and self.backend is not None and self.backend.is_available())
        should_prune = (
            (len(filter_pool) >= 2)
            if slm_ready
            else (self.char_threshold > 0 and (total_non_pinned_chars > self.char_threshold or len(filter_pool) > 8))
        )
        if should_prune:
            # Sắp xếp ưu tiên điểm khớp trước khi chia batch tuần tự
            ordered_pool = sorted(filter_pool, key=lambda s: (-s.score, s.hop_order, s.sid))
            batches = self._split_batches(ordered_pool, query=query, asks_text=asks_text)
            for batch in batches:
                if cancel_event is not None and cancel_event.is_set():
                    fb_reason = "cancelled"
                    break
                rem_s = eff_deadline - (time.monotonic() - t_start)
                if slm_ready and rem_s >= 1.2:
                    batches_run += 1
                    b_kept, cov_idxs, miss_idxs, b_used, b_err, b_lat = self._call_slm_filter_batch(
                        query,
                        asks_text,
                        batch,
                        ledger.compact_state(len(asks_text)),
                        timeout_s=min(8.0, rem_s),
                        ask_ids=ask_ids,
                        cancel_event=cancel_event,
                    )
                    used_slm = used_slm or b_used
                    total_lat_ms += b_lat
                    if b_kept is not None:
                        for sid in b_kept:
                            kept_ids.add(sid)
                        for idx_c in cov_idxs:
                            ledger.covered_asks.add(idx_c)
                            slm_missing_ask_idxs.discard(idx_c)
                        for idx_m in miss_idxs:
                            if idx_m not in ledger.covered_asks:
                                slm_missing_ask_idxs.add(idx_m)
                        for s in batch:
                            if s.sid in kept_ids:
                                ledger.commit(s)
                                if s.ask_idx >= 0:
                                    slm_missing_ask_idxs.discard(s.ask_idx)
                        continue
                    fb_reason = b_err or "slm_batch_fallback"
                # Deterministic fallback: chấm khớp theo từng ask_text thay vì chỉ query thô
                scored_batch = [
                    (s, max(s.score, *(_overlap_score(s.text, req_t) for req_t in asks_text)))
                    for s in batch
                ]
                has_strong_hit = any(sc >= 0.25 for _s, sc in scored_batch)
                has_any_hit = any(sc > 0.0 for _s, sc in scored_batch)
                for s, sc in scored_batch:
                    keep_det = (
                        (sc >= 0.20)
                        if has_strong_hit
                        else ((sc > 0.0) if has_any_hit else True)
                    )
                    if keep_det:
                        kept_ids.add(s.sid)
                        ledger.commit(s)
                        if s.ask_idx >= 0:
                            slm_missing_ask_idxs.discard(s.ask_idx)
        else:
            for s in filter_pool:
                kept_ids.add(s.sid)
                ledger.commit(s)

        # D-10: Non-Empty & Metric Rescue Guard khi SLM lọc sạch non-pinned dù vẫn có dữ kiện khớp mạnh
        if used_slm and filter_pool:
            pinned_sids = {p.sid for p in pinned}
            if not any(sid not in pinned_sids for sid in kept_ids):
                rescued: list[MicroSection] = []
                for s in filter_pool:
                    best_ov = max(
                        s.score,
                        _overlap_score(s.text, query),
                        *(_overlap_score(s.text, req_t) for req_t in asks_text),
                    )
                    if best_ov >= 0.20:
                        rescued.append(s)
                if rescued:
                    for s in rescued:
                        kept_ids.add(s.sid)
                        ledger.commit(s)
                        if s.ask_idx >= 0:
                            slm_missing_ask_idxs.discard(s.ask_idx)
                    if not fb_reason:
                        fb_reason = "slm_empty_rescue_guard"

        kept_ids = self._enforce_safety_dependencies(norm_secs, kept_ids)
        # Dedup & order theo (is_caveat/is_safety sau cùng -> ask_idx -> hop_order -> -score)
        kept_ordered_raw = [s for s in norm_secs if s.sid in kept_ids]
        kept_ordered_raw.sort(
            key=lambda s: (
                2 if (s.is_safety or _is_caveat_text(s.text)) else (0 if not s.pinned else 1),
                s.ask_idx if s.ask_idx >= 0 else 99,
                s.hop_order,
                -s.score,
                s.sid,
            )
        )

        # F-14: Khử trùng lặp theo nội dung chuẩn hóa khi ghép đầu ra
        dedup_ledger = RollingLedger()
        final_chunks: list[MicroSection] = []
        for s in kept_ordered_raw:
            if dedup_ledger.commit(s):
                final_chunks.append(s)

        # Kiểm tra các ý còn thiếu trong kế hoạch (closed-world honesty)
        missing_asks: list[str] = [
            asks_text[idx] for idx in sorted(slm_missing_ask_idxs) if 0 <= idx < len(asks_text)
        ]
        if len(plan_reqs) >= 2:
            for idx_a, req_text in enumerate(plan_reqs):
                ask_has_hit = any(
                    c.ask_idx == idx_a or _overlap_score(c.text, req_text) >= 0.30
                    for c in final_chunks
                    if not c.is_safety
                )
                if not ask_has_hit and req_text not in missing_asks:
                    missing_asks.append(req_text)
        ledger.missing_asks = list(missing_asks)

        # F-19/F-14: Make carried-over references self-contained in emitted prose.
        safe_texts: list[str] = []
        recent_entities: list[str] = []
        for c in final_chunks:
            txt = c.text.strip()
            if (
                _ANAPHORA_PRONOUN_RE.search(txt)
                and c.entity_name
                and (c.carried_over_entity or len(set(recent_entities[-2:])) >= 2)
            ):
                txt = _ANAPHORA_PRONOUN_RE.sub(c.entity_name, txt, count=1)
            if c.entity_name:
                recent_entities.append(c.entity_name)
            safe_texts.append(txt)

        # Ghép từ nối mạch lạc tại ranh giới chunk (bỏ qua khi caller chỉ cần kept_sections để tiết kiệm CPU)
        if stitch_discourse:
            rem_conn_s = eff_deadline - (time.monotonic() - t_start)
            conn_keys = self._pick_connectors(final_chunks, remaining_s=rem_conn_s) if use_slm else ["none"] * len(final_chunks)
            if not use_slm and len(final_chunks) >= 2:
                conn_keys = self._pick_connectors(final_chunks, remaining_s=0.0)
        else:
            conn_keys = ["none"] * len(final_chunks)

        paragraphs: list[str] = []
        for idx, (c, txt) in enumerate(zip(final_chunks, safe_texts, strict=True)):
            ck = conn_keys[idx] if idx < len(conn_keys) else "none"
            prefix = DISCOURSE_CONNECTORS.get(ck, "")
            # Không chèn tiền tố lên cảnh báo pháp lý hoặc câu đã có "Lưu ý ..."
            if c.is_safety or txt.startswith("[Cảnh báo") or _CAVEAT_TEXT_RE.match(txt):
                prefix = ""
            if prefix and txt and txt[0].isupper() and not txt.startswith(("ST", "OM", "IR", "DT", "NPK", "ĐS", "VT")):
                words_t = txt.split()
                first_w = words_t[0] if words_t else ""
                if first_w.casefold() in {"cây", "giống", "bệnh", "sâu", "thuốc", "hoạt", "vật", "theo", "tại", "khi", "với", "trên", "năng", "thời", "triệu", "điều", "các", "một", "có", "chưa", "hiện", "trong", "kết", "ngoài"}:
                    txt = txt[0].lower() + txt[1:]
            stitched = f"{prefix}{txt}".strip()
            if stitched:
                paragraphs.append(stitched)

        if dedup_ledger.conflicts:
            paragraphs.append(
                "Lưu ý dữ liệu: ghi nhận thông tin trái chiều về khả năng kháng/nhiễm trong các nguồn WikiCrop; cần đối chiếu điều kiện thí nghiệm và nguồn gốc trích dẫn cụ thể."
            )
        for ma in missing_asks:
            paragraphs.append(f"Trong WikiCrop hiện chưa ghi nhận đủ dữ liệu cho ý: {ma}.")

        outline = DraftOutline(
            blocks=[{"block_id": f"B{i + 1}", "ask_id": c.ask_id or (f"A{c.ask_idx + 1}" if c.ask_idx >= 0 else ""),
                     "entity": c.entity_name, "aspect": c.aspect, "text": safe_texts[i], "hop_order": c.hop_order}
                    for i, c in enumerate(final_chunks)],
            missing_asks=missing_asks,
            conflicts=[{"first": a, "second": b} for a, b in dedup_ledger.conflicts],
            safety_blocks=[c.sid for c in final_chunks if c.is_safety],
        )
        return ChunkProcessResult(
            kept_sections=final_chunks,
            paragraphs=paragraphs,
            missing_asks=missing_asks,
            dropped_count=max(0, len(norm_secs) - len(final_chunks)),
            conflicts_found=len(dedup_ledger.conflicts),
            used_slm=used_slm,
            batches_run=batches_run,
            fallback_reason=fb_reason,
            latency_ms=round(total_lat_ms, 1),
            outline=outline,
        )

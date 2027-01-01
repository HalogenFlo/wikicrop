"""Bộ biên tập lại câu trả lời khóa cứng sự thật (`[REWRITE_LOCKED_FACTS]`) với hậu kiểm tất định."""

from __future__ import annotations

import inspect
import json
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from wikicrop_kg.config import settings
from wikicrop_kg.core.contracts_v711 import JSON_SCHEMAS_V711, SYSTEM_PROMPTS_V711
from wikicrop_kg.core.json_utils import norm_vi_key, strip_json_fences
from wikicrop_kg.graph.semantic_router import (
    classify_query_intents_semantic,
    match_clauses_to_query_semantic,
)
from wikicrop_kg.local_ai.fidelity_verifier import is_materially_changed, verify_rewrite_fidelity
from wikicrop_kg.local_ai.gguf_runner import LocalSLMBackend, strip_thinking_tags
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon

SYSTEM_POLISH_SHORT_SUMMARY = (
    "[TASK: POLISH_SHORT_SUMMARY]\n"
    "Bạn là biên tập viên tiếng Việt ngắn gọn cho hệ thống hỏi đáp nông học. "
    "Từ CÂU HỎI và danh sách GẠCH ĐẦU DÒNG BẰNG CHỨNG đã được lọc sẵn dưới đây, "
    "hãy trau chuốt thành MỘT đoạn tóm tắt ngắn gọn, tự nhiên, dễ hiểu bằng tiếng Việt. "
    "TUYỆT ĐỐI KHÔNG được sửa đổi, thêm, bớt hay suy diễn bất kỳ nội dung nào:\n"
    "- Giữ nguyên 100% mọi con số, khoảng số, số thập phân (vd 6,5 - 7,0), mã giống/mã thuốc và đơn vị (tấn/ha, kg/ha, ‰, %, °C, sào, công...).\n"
    "- Giữ nguyên nghĩa phủ định và phân cực (không, chưa, tránh, nhiễm, kháng, nhạy cảm, chịu được).\n"
    "- Nối ý tự nhiên trực tiếp giữa các câu; TUYỆT ĐỐI KHÔNG dùng cụm mở đầu 'Ngoài ra,' (có thể dùng câu nối thẳng hoặc 'Đồng thời,', 'Bên cạnh đó,' khi thật sự cần).\n"
    "- KHÔNG thêm lời mở đầu, KHÔNG đếm số ý (không viết 'có 3 ý chính'), KHÔNG bịa cảnh báo hay nội dung ngoài bằng chứng."
)

SYSTEM_REWRITE_LOCKED_FACTS = (
    "[TASK: REWRITE_LOCKED_FACTS]\n"
    "Bạn là biên tập viên câu chữ tiếng Việt. Hãy viết lại CÁC DỮ KIỆN ĐÃ KHÓA dưới đây thành đoạn văn mạch lạc, "
    "dễ hiểu cho người đọc. TUYỆT ĐỐI KHÔNG được sửa đổi, thêm, bớt hay suy diễn bất kỳ nội dung nào:\n"
    "- Giữ nguyên 100% mọi con số, khoảng số, số thập phân (vd 6,5 - 7,0) và đơn vị (tấn/ha, kg/ha, ‰, %, °C, sào, công...).\n"
    "- Giữ nguyên 100% tên giống, tên cây, tên sâu bệnh, tên hoạt chất/thuốc BVTV.\n"
    "- Giữ nguyên nghĩa phủ định/phân cực (không, tránh, nhiễm, kháng, nhạy cảm, chịu được).\n"
    "- KHÔNG thêm lời mở đầu, KHÔNG đếm số ý (không viết 'có 3 ý chính'), chỉ trả về trực tiếp đoạn văn đã biên tập."
)

SYSTEM_FILTER_IRRELEVANT_FACTS = (
    "[TASK: FILTER_IRRELEVANT_FACTS]\n"
    "Bạn là bộ lọc dữ kiện nông học tiếng Việt có độ phủ cao (High-Recall). "
    "Cho CÂU HỎI và danh sách dữ kiện đánh số [F1], [F2], ...:\n"
    "- CHỈ loại bỏ các dữ kiện rõ ràng lạc đề (tiêu đề URL rác, hướng dẫn chung thừa như tưới tiêu/số vụ khi chỉ hỏi năng suất, hay khía cạnh/cây trồng không liên quan).\n"
    "- BẮT BUỘC GIỮ LẠI mọi dữ kiện trả lời trực tiếp câu hỏi, mọi mắt xích phân loại thực vật học (thuộc phân loại, bao gồm, bộ/họ/chi/loài), mọi cầu nối suy luận nhiều bước, và mọi thông số/mùa vụ/địa danh liên quan. Khi phân vân, HÃY GIỮ LẠI.\n"
    'Chỉ trả về DUY NHẤT JSON: {"keep_ids": ["F1", ...]}.'
)

SYSTEM_SELECT_AND_REWRITE = (
    "[TASK: SELECT_AND_REWRITE]\n"
    "Bạn là biên tập viên nông học tiếng Việt. Cho CÂU HỎI và danh sách DỮ KIỆN ĐÃ KHÓA đánh số [F1], [F2], ...:\n"
    "1) Chỉ chọn các mã dữ kiện (`selected_ids`) thực sự trả lời đúng trọng tâm CÂU HỎI; bỏ các dữ kiện lạc đề hoặc không liên quan.\n"
    "2) Viết lại CHỈ CÁC DỮ KIỆN ĐÃ CHỌN thành đoạn văn tiếng Việt mạch lạc, tự nhiên. TUYỆT ĐỐI KHÔNG sửa số liệu, khoảng số, đơn vị (tấn/ha, kg/ha, ‰, %, °C, sào, công...), tên giống/cây/thuốc, cực tính phủ định (không, tránh, nhiễm, kháng, nhạy cảm) hay thêm bất kỳ nội dung nào ngoài các dữ kiện đã chọn.\n"
    "3) KHÔNG thêm lời mở đầu, KHÔNG đếm số ý.\n"
    'Chỉ trả về DUY NHẤT JSON: {"selected_ids": ["F1", ...], "answer": "..."}.'
)

_BANNED_WARN_RE = re.compile(
    r"cấm hoặc rút khỏi danh mục|đã bị cấm sử dụng tại việt nam|bị cấm sử dụng|cấm lưu hành|loại bỏ khỏi danh mục|rút khỏi danh mục|chứa hoạt chất cấm|thu hồi đăng ký|đã rút đăng ký",
    re.IGNORECASE,
)
_QUERY_CODE_ANCHOR_RE = re.compile(r"\b(?:[A-Za-zĐđ]+\d+[A-Za-z0-9.-]*|\d+[A-Za-zĐđ]+)\b")
_URL_HEADER_LINE_RE = re.compile(r"^\s*#.*https?://|^\s*https?://\S+\s*$", re.IGNORECASE)

# Chuyển trước các nhãn cạnh IN HOA sang cụm tiếng Việt tự nhiên trước khi đưa qua SLM & hậu kiểm
_REL_LABELS_VI: dict[str, str] = {
    str(k): str(v) for k, v in (load_vi_normalization_lexicon().get("relation_labels_vi") or {}).items()
}
_TAXONOMY_REL_MARKERS: tuple[str, ...] = tuple(
    dict.fromkeys(
        x.lower()
        for x in (
            "THUOC_PHAN_LOAI",
            "BAO_GOM",
            "danh pháp",
            _REL_LABELS_VI.get("THUOC_PHAN_LOAI", ""),
            _REL_LABELS_VI.get("BAO_GOM", ""),
        )
        if x
    )
)
_UPPER_REL_RE = re.compile(r"\b(" + "|".join(_REL_LABELS_VI) + r")\b") if _REL_LABELS_VI else re.compile(r"(?!)")


def verbalize_kg_relations(text: str) -> str:
    """Chuyển mã cạnh KG IN HOA sang tiếng Việt tự nhiên để tăng độ mạch lạc & không làm gãy hậu kiểm."""
    if not text:
        return ""
    return _UPPER_REL_RE.sub(lambda m: _REL_LABELS_VI[m.group(1)], text)


def _join_clean_sentences(parts: list[str]) -> str:
    cleaned = [p.strip().rstrip(".") for p in parts if p and p.strip()]
    if not cleaned:
        return ""
    return ". ".join(cleaned) + "."


@dataclass(frozen=True)
class RewriteResult:
    """Kết quả biên tập lại câu chữ kèm thông tin hậu kiểm."""

    text: str
    used_slm: bool
    accepted: bool
    fallback_reason: str = ""
    verify_reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    selected_ids: list[str] = field(default_factory=list)
    dropped_count: int = 0
    accepted_changed: bool = False
    blocks_polished: int = 0
    blocks_total: int = 0
    reject_reasons: list[str] = field(default_factory=list)


def _split_candidate_facts(text: str, separator: str = " | ", *, max_facts: int = 10) -> list[str]:
    """Tách văn bản nháp thành danh sách mệnh đề `[F1]..[Fn]` (giữ nguyên số thập phân như 6.5)."""
    s = (text or "").strip()
    if not s:
        return []
    if " | " in s:
        parts = [p.strip() for p in s.split(" | ") if p.strip()]
    elif separator != " | " and separator in s:
        parts = [p.strip() for p in s.split(separator) if p.strip()]
    else:
        parts = [
            p.strip()
            for p in re.split(r"\n+|(?<!\d)(?<=[.!?])\s+(?=[A-ZĐÁÀẢÃẠĂÂÊÔƠƯ0-9\"“])", s)
            if p.strip()
        ]
    return parts[:max_facts]


def parse_keep_ids_json(raw_text: str, valid_ids: set[str]) -> list[str] | None:
    """Giải mã JSON `{"keep_ids": [...]}` (tương thích ngược `selected_ids`) và lọc theo `valid_ids`."""
    cleaned = strip_json_fences(strip_thinking_tags(raw_text))
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    raw_ids = obj.get("keep_ids")
    if raw_ids is None:
        raw_ids = obj.get("selected_ids")
    if not isinstance(raw_ids, list):
        return None
    seen: set[str] = set()
    kept: list[str] = []
    for item in raw_ids:
        fid = str(item or "").strip().upper()
        if fid in valid_ids and fid not in seen:
            seen.add(fid)
            kept.append(fid)
    return kept


def parse_select_rewrite_json(raw_text: str, valid_ids: set[str]) -> tuple[list[str], str] | None:
    """Giải mã JSON `{"selected_ids": [...], "answer": "..."}` và kiểm tra tính hợp lệ của mã dữ kiện."""
    cleaned = strip_json_fences(strip_thinking_tags(raw_text))
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    raw_ids = obj.get("selected_ids")
    answer = re.sub(r"\s+", " ", str(obj.get("answer") or "")).strip()
    if not isinstance(raw_ids, list) or not answer:
        return None
    seen: set[str] = set()
    kept_ids: list[str] = []
    for item in raw_ids:
        fid = str(item or "").strip().upper()
        if fid in valid_ids and fid not in seen:
            seen.add(fid)
            kept_ids.append(fid)
    if not kept_ids:
        return None
    return kept_ids, answer


def split_banned_warnings(text: str, separator: str = " | ") -> tuple[str, list[str]]:
    """Tách riêng câu cảnh báo pháp lý BVTV cấm trước khi gọi SLM để ghép nguyên văn sau hậu kiểm (F-47)."""
    if separator in (text or ""):
        parts = [p.strip() for p in text.split(separator) if p.strip()]
    else:
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-ZĐÁÀẢÃẠĂÂÊÔƠƯ\[⚠])|\n+", text or "") if p.strip()]
    body: list[str] = []
    warnings: list[str] = []
    for p in parts:
        if _BANNED_WARN_RE.search(p):
            if p not in warnings:
                warnings.append(p)
        else:
            body.append(p)
    return separator.join(body).strip(), warnings


def _is_v711_backend(backend: Any) -> bool:
    """Recognize explicit v7.11 metadata while leaving unversioned backends legacy."""
    if backend is None:
        return False
    status_fn = getattr(backend, "status", None)
    status = status_fn() if callable(status_fn) else {}
    metadata: dict[str, Any] = dict(status) if isinstance(status, dict) else {}
    for key in ("is_v711_model", "contract_version", "schema_version", "prompt_version", "model_name"):
        if key not in metadata and hasattr(backend, key):
            metadata[key] = getattr(backend, key)
    if metadata.get("is_v711_model") is True:
        return True
    for key in ("contract_version", "schema_version", "prompt_version"):
        if str(metadata.get(key) or "").strip().lower().startswith(("7.11", "v7.11", "v711")):
            return True
    model_name = str(metadata.get("model_name") or metadata.get("model_path") or "").lower()
    return "v711" in model_name


def _rejoin_with_warnings(body: str, warnings: list[str]) -> str:
    parts = [p.strip() for p in [body, *warnings] if p and p.strip()]
    return "\n".join(parts).strip()


class LockedFactRewriter:
    """Chỉ viết lại văn bản đã khóa cho mạch lạc (không nhận câu hỏi để tránh bẻ cong sự thật); trượt hậu kiểm là trả về bản gốc."""

    MAX_REWRITE_CHUNKS = 2
    MAX_REWRITE_CLAUSES = 4
    MAX_REWRITE_CHARS = 380
    MAX_SINGLE_CLAUSE_CHARS = 460

    def __init__(
        self,
        backend: LocalSLMBackend | None = None,
        max_chunks: int | None = None,
        embed_fn: Any = None,
    ) -> None:
        self.backend = backend
        self.max_chunks = (
            settings.local_ai_max_chunks if max_chunks is None else max(1, int(max_chunks))
        )
        self._embed_fn = embed_fn

    def _split_into_chunks(self, text: str, separator: str) -> tuple[list[list[str]], str, bool]:
        has_sep = separator in text
        if has_sep:
            clauses = [c.strip() for c in text.split(separator) if c.strip()]
            join_sep = separator
        else:
            clauses = [
                c.strip()
                for c in re.split(r"(?<=[.!?])\s+(?=[A-ZĐÁÀẢÃẠĂÂÊÔƠƯ0-9])", text)
                if c.strip()
            ]
            join_sep = " "
        chunks: list[list[str]] = []
        cur: list[str] = []
        for cl in clauses:
            if not cur:
                cur.append(cl)
                continue
            cand = join_sep.join([*cur, cl])
            if len(cur) >= self.MAX_REWRITE_CLAUSES or len(cand) > self.MAX_REWRITE_CHARS:
                chunks.append(cur)
                cur = [cl]
            else:
                cur.append(cl)
        if cur:
            chunks.append(cur)
        return chunks, join_sep, has_sep

    def filter_relevant(
        self,
        query: str,
        clauses: list[str],
        *,
        max_facts: int = 12,
    ) -> tuple[list[str], list[str], int, float, str]:
        """Lọc dữ kiện rõ ràng lạc đề theo độ phủ cao (High-Recall) kèm cắt URL rác và 4 chốt cứu vớt tất định."""
        all_ids = [f"F{idx}" for idx in range(1, len(clauses) + 1)]
        q = (query or "").strip()
        if (
            self.backend is None
            or not self.backend.is_available()
            or len(clauses) < 2
            or not q
        ):
            return list(clauses), all_ids, 0, 0.0, "skipped"

        head = list(clauses[:max_facts])
        tail = list(clauses[max_facts:])
        id_map = {f"F{idx}": cl for idx, cl in enumerate(head, start=1)}
        ordered_ids = list(id_map.keys())
        url_ids = {fid for fid, cl in id_map.items() if _URL_HEADER_LINE_RE.search(cl)}
        non_url_ids = [fid for fid in ordered_ids if fid not in url_ids]
        if not non_url_ids:
            return list(clauses), all_ids, 0, 0.0, "all_url_headers"

        # Giữ nguyên mệnh đề đầy đủ (không cắt 160 ký tự làm rơi số liệu/khía cạnh ở cuối câu)
        numbered = "\n".join(f"[{fid}] {id_map[fid]}" for fid in non_url_ids)
        prompt = f"Câu hỏi: {q}\nDữ kiện:\n{numbered}"

        raw_out, status, lat_ms = self.backend.generate(
            SYSTEM_FILTER_IRRELEVANT_FACTS,
            prompt,
            max_tokens=96,
            temperature=0.0,
            json_mode=True,
        )
        if not raw_out or status != "ok":
            return list(clauses), all_ids, 0, lat_ms, status or "empty_output"

        parsed_ids = parse_keep_ids_json(raw_out, set(non_url_ids))
        if parsed_ids is None:
            # JSON hỏng: vẫn bỏ các tiêu đề URL rác và giữ phần còn lại để tránh mất dữ kiện do lỗi định dạng
            kept_head = [id_map[fid] for fid in non_url_ids]
            tail_ids = [f"F{idx}" for idx in range(len(head) + 1, len(clauses) + 1)]
            return [*kept_head, *tail], [*non_url_ids, *tail_ids], len(url_ids), lat_ms, "invalid_keep_ids_json"

        # Cho phép keep_ids rỗng đi qua các chốt cứu vớt 1..4 (vẫn fail CLOSED nếu thật sự toàn rác)
        kept_set = {fid for fid in parsed_ids if fid not in url_ids}
        initial_empty = not kept_set

        # Chốt 1 (Broad-query guard): câu hỏi tổng hợp/so sánh mà cắt quá mạnh -> giữ toàn bộ non-URL
        # Không kích hoạt khi câu hỏi nhắm vào 1 mã giống/sản phẩm cụ thể (vd "Năng suất lúa ST25?")
        # hoặc chỉ hỏi phân loại 1 cây (vd "Bưởi Luận Văn thuộc họ thực vật nào?")
        from wikicrop_kg.graph.semantic_router import route_query_v7

        q_intents = classify_query_intents_semantic(q, embed_fn=self._embed_fn)
        q_route = route_query_v7(q, embed_fn=self._embed_fn)
        q_codes = {c.lower() for c in _QUERY_CODE_ANCHOR_RE.findall(q)}
        has_single_specific_code = len(q_codes) == 1
        primary_is_broad = q_route.primary_intent in {"broad_overview", "large_budget", "comparison"}
        explicit_broad = bool(
            primary_is_broad
            or (
                {"broad_overview", "large_budget", "comparison"} & q_intents
                and q_route.primary_intent != "taxonomy_query"
            )
        )
        is_broad_query = (
            not (has_single_specific_code and not primary_is_broad)
            and (
                explicit_broad
                or ("variety_list" in q_intents and "local_detail" not in q_intents and q_route.primary_intent != "taxonomy_query")
            )
        )
        if is_broad_query and len(kept_set) < max(2, len(non_url_ids) // 2):
            kept_head = [id_map[fid] for fid in non_url_ids]
            tail_ids = [f"F{idx}" for idx in range(len(head) + 1, len(clauses) + 1)]
            return [*kept_head, *tail], [*non_url_ids, *tail_ids], len(url_ids), lat_ms, "guard_broad_keep_all"

        # Chốt 2 (Code-anchor rescue): cứu mảnh chứa mã giống/sản phẩm trong câu hỏi nếu bị bỏ mất
        for code in q_codes:
            if any(code in id_map[fid].lower() for fid in kept_set):
                continue
            for fid in non_url_ids:
                if fid not in kept_set and code in id_map[fid].lower():
                    kept_set.add(fid)

        # Chốt 3 (Taxonomy-chain rescue): cứu mắt xích phân loại thực vật học khi câu hỏi hỏi phân loại
        if "taxonomy_query" in q_intents:
            for fid in non_url_ids:
                if fid not in kept_set and any(mk in id_map[fid].lower() for mk in _TAXONOMY_REL_MARKERS):
                    kept_set.add(fid)

        # Chốt 4 (Semantic facet rescue): cứu mảnh đồng trục ngữ nghĩa với câu hỏi thay thế hoàn toàn _FACET_RULES
        non_url_clauses = [id_map[fid] for fid in non_url_ids]
        sem_hit_idxs = match_clauses_to_query_semantic(q, non_url_clauses, embed_fn=self._embed_fn)
        for idx in sem_hit_idxs:
            fid = non_url_ids[idx]
            if fid not in kept_set:
                kept_set.add(fid)

        kept_head_ids = [fid for fid in non_url_ids if fid in kept_set]
        if not kept_head_ids:
            tail_ids = [f"F{idx}" for idx in range(len(head) + 1, len(clauses) + 1)]
            return tail, tail_ids, len(head), lat_ms, ("all_rejected_closed" if initial_empty else "empty_after_guard")

        kept_head = [id_map[fid] for fid in kept_head_ids]
        tail_ids = [f"F{idx}" for idx in range(len(head) + 1, len(clauses) + 1)]
        kept_clauses = [*kept_head, *tail]
        kept_ids = [*kept_head_ids, *tail_ids]
        dropped_count = len(head) - len(kept_head)
        return kept_clauses, kept_ids, dropped_count, lat_ms, "ok"

    def rewrite(
        self,
        locked_text: str,
        *,
        query: str = "",
        required_entities: list[str] | None = None,
        extra_warnings: list[str] | None = None,
        banned_materials: list[str] | None = None,
        separator: str = " | ",
        select_relevant: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> RewriteResult:
        raw = (locked_text or "").strip()
        if cancel_event is not None and cancel_event.is_set():
            return RewriteResult(text=raw, used_slm=False, accepted=False, fallback_reason="cancelled")
        if not raw:
            return RewriteResult(text="", used_slm=False, accepted=False, fallback_reason="empty_input")

        body_raw, detected_warns = split_banned_warnings(raw, separator=separator)
        all_warnings = list(dict.fromkeys([*detected_warns, *(w.strip() for w in (extra_warnings or []) if w and w.strip())]))
        if not body_raw:
            return RewriteResult(
                text=_rejoin_with_warnings(raw, []),
                used_slm=False,
                accepted=False,
                fallback_reason="warning_only",
            )

        verbalized_body = verbalize_kg_relations(body_raw)
        if separator == " | " and " | " in verbalized_body:
            non_url_parts = [
                p.strip()
                for p in verbalized_body.split(" | ")
                if p.strip() and not _URL_HEADER_LINE_RE.search(p)
            ]
            if non_url_parts:
                verbalized_body = " | ".join(non_url_parts)

        if self.backend is None or not self.backend.is_available():
            reason = (
                "no_backend"
                if self.backend is None
                else str((self.backend.status() or {}).get("fallback_reason") or "unavailable")
            )
            fallback_txt = (
                _join_clean_sentences([p for p in verbalized_body.split(" | ") if p.strip()])
                if separator == " | "
                else verbalized_body
            )
            return RewriteResult(
                text=_rejoin_with_warnings(fallback_txt, all_warnings),
                used_slm=False,
                accepted=False,
                fallback_reason=reason,
            )

        # Chế độ tách rời v6: [FILTER_IRRELEVANT_FACTS] (High-Recall) -> Chunked [REWRITE_LOCKED_FACTS] + Subset-Fidelity
        filter_used_slm = False
        filter_lat_ms = 0.0
        kept_ids: list[str] = []
        dropped_count = 0
        kept_clauses_for_fallback: list[str] = []
        if select_relevant and (query or "").strip():
            candidates = _split_candidate_facts(verbalized_body, separator=separator, max_facts=12)
            if len(candidates) >= 2:
                kept_clauses, kept_ids, dropped_count, filter_lat_ms, filter_status = self.filter_relevant(
                    query, candidates, max_facts=12
                )
                if filter_status in {"ok", "guard_broad_keep_all"}:
                    filter_used_slm = True
                if dropped_count > 0:
                    kept_clauses_for_fallback = kept_clauses
                    join_sel_sep = separator if separator in verbalized_body else " | "
                    verbalized_body = join_sel_sep.join(kept_clauses)
                    if separator not in verbalized_body:
                        separator = " | "

        del query

        chunks, join_sep, has_sep = self._split_into_chunks(verbalized_body, separator)
        if not chunks or not chunks[0]:
            return RewriteResult(text=raw, used_slm=filter_used_slm, accepted=False, fallback_reason="empty_input", latency_ms=filter_lat_ms, selected_ids=kept_ids, dropped_count=dropped_count)

        if len(chunks[0][0]) > self.MAX_SINGLE_CLAUSE_CHARS:
            if dropped_count > 0 and kept_clauses_for_fallback:
                return RewriteResult(
                    text=_rejoin_with_warnings(_join_clean_sentences(kept_clauses_for_fallback), all_warnings),
                    used_slm=True,
                    accepted=True,
                    fallback_reason="filter_only_clause_too_long",
                    latency_ms=filter_lat_ms,
                    selected_ids=kept_ids,
                    dropped_count=dropped_count,
                )
            return RewriteResult(
                text=raw,
                used_slm=filter_used_slm,
                accepted=False,
                fallback_reason="clause_too_long",
                latency_ms=filter_lat_ms,
                selected_ids=kept_ids,
                dropped_count=dropped_count,
            )

        assembled_segments: list[str] = []
        any_used_slm = False
        any_accepted = False
        total_latency_ms = filter_lat_ms
        last_reject_reasons: list[str] = []
        last_err = ""

        for ch_idx, chunk_clauses in enumerate(chunks):
            if cancel_event is not None and cancel_event.is_set():
                return RewriteResult(text=raw, used_slm=any_used_slm, accepted=False, fallback_reason="cancelled", latency_ms=total_latency_ms)
            chunk_raw = join_sep.join(chunk_clauses)
            clean_chunk_fallback = (
                _join_clean_sentences(chunk_clauses) if (has_sep or separator == " | ") else chunk_raw
            )
            if ch_idx >= self.max_chunks or len(chunk_raw) > self.MAX_SINGLE_CLAUSE_CHARS:
                assembled_segments.append(clean_chunk_fallback)
                continue

            # KHÔNG kèm `Câu hỏi:` để SLM tuyệt đối chỉ biên tập dữ kiện, không bẻ câu theo câu hỏi (fix WC300V21_020)
            user_prompt = f"Dữ kiện đã khóa:\n{chunk_raw}"
            est_tokens = max(140, min(320, int(len(chunk_raw) * 0.65) + 64))
            try:
                _gen_params = inspect.signature(self.backend.generate).parameters
            except (TypeError, ValueError):
                _gen_params = {}
            _gen_extra: dict[str, Any] = {}
            if "priority" in _gen_params:
                _gen_extra["priority"] = 30
            if "lock_wait_s" in _gen_params:
                _gen_extra["lock_wait_s"] = max(2.0, float(getattr(self.backend, "lock_wait_s", 2.0)))
            if cancel_event is not None and "cancel_event" in _gen_params:
                _gen_extra["cancel_event"] = cancel_event
            rewritten, status, lat_ms = self.backend.generate(
                SYSTEM_REWRITE_LOCKED_FACTS,
                user_prompt,
                max_tokens=est_tokens,
                temperature=0.0,
                json_mode=False,
                **_gen_extra,
            )
            total_latency_ms += lat_ms
            if not rewritten or status != "ok":
                last_err = status or "empty_output"
                assembled_segments.append(clean_chunk_fallback)
                continue

            any_used_slm = True
            cand_chunk = re.sub(r"\s+", " ", rewritten).strip()
            ch_check = verify_rewrite_fidelity(
                chunk_raw,
                cand_chunk,
                required_entities=required_entities,
                banned_materials=banned_materials,
                max_length_ratio=1.75,
            )
            if ch_check.ok:
                any_accepted = True
                assembled_segments.append(cand_chunk if cand_chunk.endswith((".", "!", "?")) else f"{cand_chunk}.")
            else:
                last_reject_reasons = ch_check.reasons
                assembled_segments.append(clean_chunk_fallback)

        if not any_used_slm:
            if dropped_count > 0 and kept_clauses_for_fallback:
                return RewriteResult(
                    text=_rejoin_with_warnings(_join_clean_sentences(kept_clauses_for_fallback), all_warnings),
                    used_slm=True,
                    accepted=True,
                    fallback_reason="filter_only_rewrite_unavailable",
                    latency_ms=total_latency_ms,
                    selected_ids=kept_ids,
                    dropped_count=dropped_count,
                )
            return RewriteResult(
                text=raw,
                used_slm=filter_used_slm,
                accepted=False,
                fallback_reason=last_err or "empty_output",
                latency_ms=total_latency_ms,
                selected_ids=kept_ids,
                dropped_count=dropped_count,
            )

        if not any_accepted:
            if dropped_count > 0 and kept_clauses_for_fallback:
                return RewriteResult(
                    text=_rejoin_with_warnings(_join_clean_sentences(kept_clauses_for_fallback), all_warnings),
                    used_slm=True,
                    accepted=True,
                    fallback_reason="filter_only_rewrite_rejected",
                    verify_reasons=last_reject_reasons,
                    latency_ms=total_latency_ms,
                    selected_ids=kept_ids,
                    dropped_count=dropped_count,
                )
            return RewriteResult(
                text=raw,
                used_slm=True,
                accepted=False,
                fallback_reason="fidelity_rejected",
                verify_reasons=last_reject_reasons,
                latency_ms=total_latency_ms,
                selected_ids=kept_ids,
                dropped_count=dropped_count,
            )

        combined_body = " ".join(seg.strip() for seg in assembled_segments if seg and seg.strip()).strip()
        full_check = verify_rewrite_fidelity(
            verbalized_body,
            combined_body,
            required_entities=None if dropped_count > 0 else required_entities,
            banned_materials=banned_materials,
            max_length_ratio=1.75,
        )
        if not full_check.ok:
            if dropped_count > 0 and kept_clauses_for_fallback:
                return RewriteResult(
                    text=_rejoin_with_warnings(_join_clean_sentences(kept_clauses_for_fallback), all_warnings),
                    used_slm=True,
                    accepted=True,
                    fallback_reason="filter_only_full_check_rejected",
                    verify_reasons=full_check.reasons,
                    latency_ms=total_latency_ms,
                    selected_ids=kept_ids,
                    dropped_count=dropped_count,
                )
            return RewriteResult(
                text=raw,
                used_slm=True,
                accepted=False,
                fallback_reason="fidelity_rejected",
                verify_reasons=full_check.reasons,
                latency_ms=total_latency_ms,
                selected_ids=kept_ids,
                dropped_count=dropped_count,
            )

        return RewriteResult(
            text=_rejoin_with_warnings(combined_body, all_warnings),
            used_slm=True,
            accepted=True,
            fallback_reason="",
            latency_ms=total_latency_ms,
            selected_ids=kept_ids,
            dropped_count=dropped_count,
        )


def _content_token_set(text: str) -> set[str]:
    """Tập token nội dung chuẩn hóa phục vụ kiểm tra chống bỏ sót ý (anti-over-dropping)."""
    stopwords = {
        "la", "va", "cua", "cho", "co", "o", "tai", "tren", "duoi", "voi", "nhu",
        "cac", "nhung", "mot", "duoc", "bi", "trong", "den", "tu", "hay", "hoac",
        "thi", "ma", "do", "nay", "kia", "rat", "kha", "dat", "theo", "bang",
    }
    norm = norm_vi_key(text or "")
    # Compare both accented tokens and ASCII-folded stopword keys so Vietnamese stopwords match cleanly
    toks = re.findall(r"[a-zà-ỹđ0-9]+", norm)
    folded_map = {
        "là": "la", "và": "va", "của": "cua", "có": "co", "ở": "o", "tại": "tai",
        "trên": "tren", "dưới": "duoi", "với": "voi", "như": "nhu", "các": "cac",
        "những": "nhung", "một": "mot", "được": "duoc", "bị": "bi", "đến": "den",
        "từ": "tu", "hoặc": "hoac", "thì": "thi", "mà": "ma", "đó": "do", "này": "nay",
        "rất": "rat", "khá": "kha", "đạt": "dat", "bằng": "bang",
    }
    return {t for t in toks if len(t) >= 2 and folded_map.get(t, t) not in stopwords}


_CONNECTOR_CAP_RE = re.compile(
    r"\b(Ngoài ra|Đồng thời|Bên cạnh đó|Hơn nữa),\s+([A-ZÀ-ỸĐ])([a-zà-ỹđ]+)"
)
_REPEATED_NGOAI_RA_RE = re.compile(r"(?:\bNgoài ra,\s+)")


def _polish_vn_punctuation_and_connectors(
    text: str,
    *,
    required_entities: list[str] | None = None,
    drop_first_ngoai_ra: bool = False,
) -> str:
    """Sửa lỗi viết hoa sau liên từ ('Ngoài ra, Liều lượng...') & giảm/loại lặp 'Ngoài ra,' mà giữ nguyên số/thực thể."""
    s = (text or "").strip()
    if not s:
        return ""
    protected_first_words: set[str] = set()
    for ent in required_entities or []:
        for tok in re.findall(r"[A-Za-zÀ-ỹĐđ0-9]+", str(ent or "")):
            if tok and tok[0].isupper():
                protected_first_words.add(tok)
    for m_pn in re.finditer(r"\b([A-ZÀ-ỸĐ][a-zà-ỹđ]+)\s+([A-ZÀ-ỸĐ][a-zà-ỹđ]+)", s):
        protected_first_words.add(m_pn.group(1))
        protected_first_words.add(m_pn.group(2))

    # Rotate formulaic "Ngoài ra, " deterministically to natural connectors
    seen_cnt = 0
    alt_conns = ("Đồng thời, ", "Bên cạnh đó, ")

    def _dedup_ngoai_ra(m: re.Match[str]) -> str:
        nonlocal seen_cnt
        seen_cnt += 1
        if seen_cnt == 1 and not drop_first_ngoai_ra:
            return m.group(0)
        idx_pick = (sum(ord(c) for c in s[:24]) + seen_cnt) % (len(alt_conns) + (1 if drop_first_ngoai_ra else 0))
        if drop_first_ngoai_ra and idx_pick == len(alt_conns):
            # Direct sentence start (next character will be re-capitalized below)
            return ""
        return alt_conns[idx_pick % len(alt_conns)]

    s = _REPEATED_NGOAI_RA_RE.sub(_dedup_ngoai_ra, s)

    _sci_chem_re = re.compile(r"(?:[fjwz]|(?:aceae|ales|us|is|um|ae|in|ol|at|id|yl|il|en|ent)$)", re.IGNORECASE)

    def _lower_after_connector(m: re.Match[str]) -> str:
        conn, first_ch, rest = m.group(1), m.group(2), m.group(3)
        full_word = f"{first_ch}{rest}"
        if (
            full_word in protected_first_words
            or full_word.isupper()
            or any(ch.isdigit() for ch in full_word)
            or (full_word.isascii() and len(full_word) >= 4 and _sci_chem_re.search(full_word))
        ):
            return m.group(0)
        return f"{conn}, {first_ch.lower()}{rest}"

    s = _CONNECTOR_CAP_RE.sub(_lower_after_connector, s)
    # Capitalize sentence start after a dropped "Ngoài ra, "
    if drop_first_ngoai_ra:
        s = re.sub(
            r"(^|[.!?]\s+)([a-zà-ỹđ])",
            lambda m: f"{m.group(1)}{m.group(2).upper()}",
            s,
        )
    return s


_REWRITE_SENT_SPLIT_RE = re.compile(
    r"(?<!\d)(?<!\bal\.)(?<!\bTS\.)(?<!\bThS\.)(?<!\bPGS\.)(?<!\bGS\.)(?<!\bTP\.)(?<!\bsp\.)(?<!\bvar\.)(?<!\bsubsp\.)(?<!\bcv\.)(?<!\b[A-ZĐ]\.)(?<=[.!?])\s+(?!\(\d{4}[a-z]?\))|\n+",
    re.UNICODE,
)
_REWRITE_LEAD_PRONOUN_RE = re.compile(
    r"^\s*(?:giống\s+này|cây\s+này|cái\s+này|loại\s+này|loài\s+này|bệnh\s+này|sâu\s+này|thuốc\s+này|hoạt\s+chất\s+này|sản\s+phẩm\s+này|nó)\b",
    re.IGNORECASE,
)


def _max_polish_block_chars(backend: Any, query: str = "") -> int:
    """Tính kích thước tối đa mỗi tiểu khối gửi polish_block để input + output nằm gọn trong n_ctx."""
    ctx = int(getattr(backend, "n_ctx", 4096) or 4096) if backend is not None else 4096
    sys_tokens = max(180, (len(SYSTEM_PROMPTS_V711["polish_block"]) + len(query or "") + 160) // 3)
    avail_input_tokens = max(96, int((ctx - sys_tokens - 160) / 2.2))
    return max(240, min(2400, avail_input_tokens * 3))


def _max_polish_output_tokens(backend: Any, query: str, chunk_text: str) -> int:
    """Khóa max_tokens an toàn theo phần dư thực của n_ctx để llama-server không báo tràn context."""
    ctx = int(getattr(backend, "n_ctx", 4096) or 4096) if backend is not None else 4096
    prompt_chars = len(SYSTEM_PROMPTS_V711["polish_block"]) + len(query or "") + len(chunk_text) + 160
    est_prompt_tokens = max(128, prompt_chars // 3 + 32)
    room = max(96, ctx - est_prompt_tokens - 32)
    desired = max(160, int(len(chunk_text) * 0.8) + 80)
    return min(desired, room)


def _split_text_for_polish(text: str, entity: str, max_chars: int) -> list[str]:
    """Tách khối đơn vượt ngân sách n_ctx theo câu hoàn chỉnh KHÔNG chồng thân; thế đại từ đầu tiểu khối sau."""
    raw = (text or "").strip()
    if not raw or len(raw) <= max_chars:
        return [raw] if raw else []
    sents = [s.strip() for s in _REWRITE_SENT_SPLIT_RE.split(raw) if s and s.strip()]
    units: list[str] = []
    for sent in sents:
        if len(sent) <= max_chars:
            units.append(sent)
            continue
        sub_parts = [sp.strip() for sp in re.split(r"(?<=;)\s+", sent) if sp and sp.strip()]
        for sp in sub_parts:
            if len(sp) <= max_chars:
                units.append(sp)
                continue
            comma_parts = [cp.strip() for cp in re.split(r"(?<=,)\s+(?![0-9])", sp) if cp and cp.strip()]
            for cp in comma_parts:
                if len(cp) <= max_chars:
                    units.append(cp)
                    continue
                words = cp.split()
                cur_w: list[str] = []
                cur_l = 0
                for w in words:
                    add_l = len(w) + (1 if cur_w else 0)
                    if cur_w and cur_l + add_l > max_chars:
                        units.append(" ".join(cur_w))
                        cur_w = [w]
                        cur_l = len(w)
                    else:
                        cur_w.append(w)
                        cur_l += add_l
                if cur_w:
                    units.append(" ".join(cur_w))
    chunks: list[str] = []
    cur_c: list[str] = []
    cur_len = 0
    for u in units:
        add_len = len(u) + (1 if cur_c else 0)
        if cur_c and cur_len + add_len > max_chars:
            chunks.append(" ".join(cur_c))
            cur_c = [u]
            cur_len = len(u)
        else:
            cur_c.append(u)
            cur_len += add_len
    if cur_c:
        chunks.append(" ".join(cur_c))
    ent = (entity or "").strip()
    if ent and len(chunks) > 1:
        resolved: list[str] = [chunks[0]]
        for ch in chunks[1:]:
            if _REWRITE_LEAD_PRONOUN_RE.match(ch):
                resolved.append(_REWRITE_LEAD_PRONOUN_RE.sub(ent, ch, count=1))
            else:
                resolved.append(ch)
        return resolved
    return chunks


class ShortSummaryPolisher:
    """Trau chuốt tóm tắt ngắn từ bằng chứng đã lọc (`[POLISH_SHORT_SUMMARY]`) với khóa hậu kiểm tất định."""

    MAX_BULLETS = 12
    MAX_SOURCE_CHARS = 1250
    CACHE_MAX_SIZE = 256

    def __init__(self, backend: LocalSLMBackend | None = None) -> None:
        self.backend = backend
        self._cache: OrderedDict[str, RewriteResult] = OrderedDict()
        self._cache_lock = threading.Lock()

    @staticmethod
    def _unpack_backend_output(result: Any) -> tuple[str | None, str, float]:
        if isinstance(result, tuple):
            if len(result) == 3:
                out, status, lat = result
                return (None if out is None else str(out)), str(status or "ok"), float(lat or 0.0)
            if len(result) == 2:
                out, lat = result
                return (None if out is None else str(out)), ("ok" if out else "empty_output"), float(lat or 0.0)
        return None, "invalid_backend_response", 0.0

    @staticmethod
    def _check_anti_over_dropping(bullets: list[str], candidate: str) -> tuple[bool, str]:
        cand_low = candidate.lower()
        cand_toks = _content_token_set(candidate)
        if not cand_toks:
            return False, "over_dropped:empty_tokens"
        for idx, bullet in enumerate(bullets, start=1):
            b_toks = _content_token_set(bullet)
            if len(b_toks) < 2:
                continue
            hit = len(b_toks & cand_toks)
            ratio = hit / len(b_toks)
            if ratio < 0.45 and bullet.lower() not in cand_low:
                return False, f"over_dropped:bullet_{idx}_cov_{ratio:.2f}"
        return True, ""

    def polish(
        self,
        query: str,
        bullets: list[str],
        *,
        banned_warnings: list[str] | None = None,
        banned_materials: list[str] | None = None,
        required_entities: list[str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> RewriteResult:
        if cancel_event is not None and cancel_event.is_set():
            return RewriteResult(text="", used_slm=False, accepted=False, fallback_reason="cancelled")
        clean_bullets = [re.sub(r"\s+", " ", str(b or "")).strip().lstrip("-•* ").strip() for b in (bullets or [])]
        clean_bullets = [b for b in clean_bullets if b]
        warnings = list(dict.fromkeys(str(w).strip() for w in (banned_warnings or []) if str(w or "").strip()))

        if not clean_bullets:
            return RewriteResult(
                text=_rejoin_with_warnings("", warnings),
                used_slm=False,
                accepted=False,
                fallback_reason="empty_bullets",
            )

        verbalized_bullets = [verbalize_kg_relations(b) for b in clean_bullets]
        deterministic_body = _join_clean_sentences(verbalized_bullets)
        fallback_text = _rejoin_with_warnings(deterministic_body, warnings)

        if self.backend is None or not self.backend.is_available():
            reason = "no_backend"
            if self.backend is not None:
                status_fn = getattr(self.backend, "status", None)
                if callable(status_fn):
                    reason = str((status_fn() or {}).get("fallback_reason") or "unavailable")
                else:
                    reason = "unavailable"
            return RewriteResult(
                text=fallback_text,
                used_slm=False,
                accepted=False,
                fallback_reason=reason,
            )

        is_v711 = _is_v711_backend(self.backend)
        if not is_v711 and len(clean_bullets) > self.MAX_BULLETS:
            return RewriteResult(
                text=fallback_text,
                used_slm=False,
                accepted=False,
                fallback_reason="too_many_bullets",
            )

        if not is_v711 and len(deterministic_body) > self.MAX_SOURCE_CHARS:
            return RewriteResult(
                text=fallback_text,
                used_slm=False,
                accepted=False,
                fallback_reason="source_too_long",
            )

        cache_key = f"{(query or '').strip().lower()}||{deterministic_body}||{'|'.join(warnings)}"
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return RewriteResult(
                    text=cached.text,
                    used_slm=cached.used_slm,
                    accepted=cached.accepted,
                    fallback_reason="",
                    latency_ms=0.0,
                    accepted_changed=cached.accepted_changed,
                )

        if is_v711:
            primary_entity = required_entities[0] if required_entities else ""
            max_chars = _max_polish_block_chars(self.backend, query)
            grouped_bullets: list[list[str]] = []
            cur_group: list[str] = []
            cur_g_len = 0
            for vb in verbalized_bullets:
                add_len = len(vb) + (2 if cur_group else 0)
                if cur_group and cur_g_len + add_len > max_chars:
                    grouped_bullets.append(cur_group)
                    cur_group = [vb]
                    cur_g_len = len(vb)
                else:
                    cur_group.append(vb)
                    cur_g_len += add_len
            if cur_group:
                grouped_bullets.append(cur_group)
            v711_blocks = [
                {
                    "block_id": f"B{idx_g}",
                    "entity": primary_entity,
                    "aspect": "",
                    "text": _join_clean_sentences(grp),
                    "locked_facts": grp,
                    "entity_count": 1,
                    "locked_verbatim": False,
                }
                for idx_g, grp in enumerate(grouped_bullets, start=1)
            ]
            res_v711 = self.polish_blocks(
                query,
                v711_blocks,
                banned_warnings=warnings,
                banned_materials=banned_materials,
                cancel_event=cancel_event,
            )
            if len(v711_blocks) > 1 and res_v711.text:
                body_only, _ = split_banned_warnings(res_v711.text, separator="\n")
                joined_single = re.sub(r"\s+", " ", body_only.replace("\n", " ")).strip()
                res_v711 = RewriteResult(
                    text=_rejoin_with_warnings(joined_single, warnings),
                    used_slm=res_v711.used_slm,
                    accepted=res_v711.accepted,
                    fallback_reason=res_v711.fallback_reason,
                    verify_reasons=res_v711.verify_reasons,
                    latency_ms=res_v711.latency_ms,
                    selected_ids=res_v711.selected_ids,
                    dropped_count=res_v711.dropped_count,
                    accepted_changed=res_v711.accepted_changed,
                    blocks_polished=res_v711.blocks_polished,
                    blocks_total=res_v711.blocks_total,
                    reject_reasons=res_v711.reject_reasons,
                )
            if res_v711.accepted:
                with self._cache_lock:
                    self._cache[cache_key] = res_v711
                    self._cache.move_to_end(cache_key)
                    while len(self._cache) > self.CACHE_MAX_SIZE:
                        self._cache.popitem(last=False)
            return res_v711

        bullet_block = "\n".join(f"- {b}" for b in verbalized_bullets)
        user_prompt = f"Câu hỏi: {(query or '').strip()}\nBằng chứng:\n{bullet_block}"
        est_tokens = max(72, min(380, int(len(deterministic_body) * 0.72) + 48))

        try:
            try:
                _pol_params = inspect.signature(self.backend.generate).parameters
            except (TypeError, ValueError):
                _pol_params = {}
            _pol_extra: dict[str, Any] = {}
            if "priority" in _pol_params:
                _pol_extra["priority"] = 30
            if "lock_wait_s" in _pol_params:
                _pol_extra["lock_wait_s"] = max(2.0, float(getattr(self.backend, "lock_wait_s", 2.0)))
            if cancel_event is not None and "cancel_event" in _pol_params:
                _pol_extra["cancel_event"] = cancel_event
            raw_ret = self.backend.generate(
                SYSTEM_POLISH_SHORT_SUMMARY,
                user_prompt,
                max_tokens=est_tokens,
                temperature=0.0,
                json_mode=False,
                **_pol_extra,
            )
        except (OSError, RuntimeError, ValueError, TypeError, TimeoutError) as exc:  # pragma: no cover - defensive runtime fallback
            return RewriteResult(
                text=fallback_text,
                used_slm=False,
                accepted=False,
                fallback_reason=f"backend_exception:{type(exc).__name__}",
            )

        raw_out, status, lat_ms = self._unpack_backend_output(raw_ret)
        if not raw_out or status != "ok":
            return RewriteResult(
                text=fallback_text,
                used_slm=False,
                accepted=False,
                fallback_reason=status or "empty_output",
                latency_ms=lat_ms,
            )

        cand = re.sub(r"\s+", " ", strip_thinking_tags(raw_out)).strip()
        if not cand:
            return RewriteResult(
                text=fallback_text,
                used_slm=True,
                accepted=False,
                fallback_reason="empty_candidate",
                latency_ms=lat_ms,
            )

        # Cắt bỏ tiền tố/hậu tố lặp lại prompt (`Câu hỏi: ...`, câu hỏi gốc kể cả mất dấu `?`, `Bằng chứng:`) nếu SLM lỡ echo
        cand = re.sub(r"^\s*câu\s+hỏi\s*:\s*", "", cand, flags=re.IGNORECASE).strip()
        q_norm_ws = re.sub(r"\s+", " ", (query or "").strip())
        q_stripped = q_norm_ws.rstrip(" ?.!").strip()
        is_full_echo_query = len(q_stripped) >= 12 and len(q_stripped.split()) >= 3
        if is_full_echo_query and cand.lower().startswith(q_stripped.lower()):
            after_q = cand[len(q_stripped) :]
            if not after_q or after_q[0] in " ?.:;!-–—\n":
                cand = re.sub(r"^[ ?.:;!-–—\s]+", "", after_q).strip()
        elif q_norm_ws.endswith("?") and cand.lower().startswith(q_norm_ws.lower()):
            after_q = cand[len(q_norm_ws) :]
            cand = re.sub(r"^[ .:;-–—\s]+", "", after_q).strip()
        cand = re.sub(r"^\s*(?:bằng\s+chứng|trả\s+lời|kết\s+quả)\s*:\s*", "", cand, flags=re.IGNORECASE).strip()
        if q_stripped and len(q_stripped) >= 12:
            q_toks_ec = _content_token_set(q_stripped)
            src_sents_ec = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", deterministic_body) if s.strip()]
            src_has_q_ec = len(q_toks_ec) >= 3 and any(
                len(q_toks_ec & _content_token_set(s)) / len(q_toks_ec) >= 0.85 for s in src_sents_ec
            )
            if len(q_toks_ec) >= 3 and not src_has_q_ec:
                cand_sents_ec = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cand) if s.strip()]
                while cand_sents_ec and len(q_toks_ec & _content_token_set(cand_sents_ec[-1])) / len(q_toks_ec) >= 0.85:
                    cand_sents_ec.pop()
                cand = " ".join(cand_sents_ec).strip()
        if not cand:
            return RewriteResult(
                text=fallback_text,
                used_slm=True,
                accepted=False,
                fallback_reason="empty_candidate_after_echo_strip",
                latency_ms=lat_ms,
            )

        cand = _polish_vn_punctuation_and_connectors(
            cand,
            required_entities=required_entities,
            drop_first_ngoai_ra=True,
        )

        chk = verify_rewrite_fidelity(
            deterministic_body,
            cand,
            required_entities=required_entities,
            banned_materials=banned_materials,
            query=query,
            max_length_ratio=1.75,
            min_length_ratio=0.45,
        )
        if not chk.ok:
            return RewriteResult(
                text=fallback_text,
                used_slm=True,
                accepted=False,
                fallback_reason="fidelity_rejected",
                verify_reasons=chk.reasons,
                latency_ms=lat_ms,
            )

        ok_drop, drop_reason = self._check_anti_over_dropping(verbalized_bullets, cand)
        if not ok_drop:
            return RewriteResult(
                text=fallback_text,
                used_slm=True,
                accepted=False,
                fallback_reason="over_dropping_rejected",
                verify_reasons=[drop_reason],
                latency_ms=lat_ms,
            )

        final_body = cand if cand.endswith((".", "!", "?")) else f"{cand}."
        res_out = RewriteResult(
            text=_rejoin_with_warnings(final_body, warnings),
            used_slm=True,
            accepted=True,
            fallback_reason="",
            latency_ms=lat_ms,
            accepted_changed=is_materially_changed(deterministic_body, final_body),
        )
        with self._cache_lock:
            self._cache[cache_key] = res_out
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self.CACHE_MAX_SIZE:
                self._cache.popitem(last=False)
        return res_out

    def polish_blocks(
        self,
        query: str,
        blocks: list[dict[str, Any]],
        *,
        banned_warnings: list[str] | None = None,
        banned_materials: list[str] | None = None,
        deadline_s: float = 12.0,
        max_sub_block_chars: int | None = None,
        on_block_start: Callable[[int, str], None] | None = None,
        on_block_done: Callable[[int, str, str, bool], None] | None = None,
        cancel_event: threading.Event | None = None,
        lock_wait_cap_s: float = 5.0,
    ) -> RewriteResult:
        """Polish eligible single-entity blocks independently, preserving every failed block verbatim."""

        def _notify_start(b_idx: int, b_id: str) -> None:
            if callable(on_block_start):
                with suppress(Exception):
                    on_block_start(b_idx, b_id)

        def _notify_done(b_idx: int, b_id: str, b_text: str, is_polished: bool) -> None:
            if callable(on_block_done):
                with suppress(Exception):
                    on_block_done(b_idx, b_id, b_text, bool(is_polished))

        warnings = list(dict.fromkeys(str(w).strip() for w in (banned_warnings or []) if str(w or "").strip()))
        total = len(blocks)
        if not blocks:
            return RewriteResult(text=_rejoin_with_warnings("", warnings), used_slm=False, accepted=False)
        if float(deadline_s) <= 0.0:
            originals = [str(b.get("text", b.get("prose", "")) or "") if isinstance(b, dict) else "" for b in blocks]
            rejects: list[str] = []
            for i_o, orig_o in enumerate(originals):
                b_raw = blocks[i_o] if isinstance(blocks[i_o], dict) else {}
                block_id = str(b_raw.get("block_id") or f"B{i_o + 1}")
                rejects.append(f"{block_id}:deadline")
                _notify_done(i_o, block_id, orig_o, False)
            return RewriteResult(
                text=_rejoin_with_warnings("\n".join(originals), warnings),
                used_slm=False,
                accepted=False,
                blocks_total=total,
                reject_reasons=rejects,
            )
        backend = self.backend
        if backend is None or not backend.is_available():
            originals = [str(b.get("text", b.get("prose", "")) or "") for b in blocks]
            for i_o, orig_o in enumerate(originals):
                b_raw = blocks[i_o] if isinstance(blocks[i_o], dict) else {}
                _notify_done(i_o, str(b_raw.get("block_id") or f"B{i_o + 1}"), orig_o, False)
            body = "\n".join(originals)
            return RewriteResult(
                text=_rejoin_with_warnings(body, warnings), used_slm=False, accepted=False,
                fallback_reason="no_backend", blocks_total=total,
            )

        max_block_chars = _max_polish_block_chars(backend, query)
        if max_sub_block_chars is not None and max_sub_block_chars > 0:
            max_block_chars = min(max_block_chars, int(max_sub_block_chars))
        is_v711 = _is_v711_backend(backend)
        try:
            _gen_params = inspect.signature(backend.generate).parameters
            _supports_lock_wait = "lock_wait_s" in _gen_params
            _supports_cancel = "cancel_event" in _gen_params
        except (TypeError, ValueError):
            _supports_lock_wait = False
            _supports_cancel = False
        output: list[str] = []
        polished = 0
        slm_invoked = False
        cancelled = False
        rejects: list[str] = []
        total_latency = 0.0
        overall_t0 = time.monotonic()
        for idx, block in enumerate(blocks):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                for rem_b in blocks[idx:]:
                    output.append(str(rem_b.get("text", rem_b.get("prose", "")) or "") if isinstance(rem_b, dict) else "")
                break
            original = ""
            block_id = f"B{idx + 1}"
            try:
                if not isinstance(block, dict):
                    raise TypeError("block_not_dict")
                original = str(block.get("text", block.get("prose", "")) or "")
                block_id = str(block.get("block_id") or f"B{idx + 1}")
                is_explicit_locked = bool(
                    block.get("is_epistemic")
                    or block.get("protected_verbatim")
                    or block.get("locked_verbatim")
                    or block.get("is_safety")
                )
                orig_nfc_low = unicodedata.normalize("NFC", original).casefold()
                folded = norm_vi_key(original).casefold()
                lock_markers = (
                    "[cảnh báo pháp lý",
                    "lưu ý đánh đổi",
                    "lưu ý phạm vi",
                    "lưu ý dữ liệu",
                    "lưu ý suy luận",
                    "liều lượng",
                    "liều dùng",
                    "liều phun",
                    "dosage",
                    "thời gian cách ly",
                    "thông tin cá nhân",
                    "bệnh nhân",
                    "người bệnh",
                )
                is_phi_locked = bool(
                    re.search(r"\bPHI\b", original)
                    or re.search(
                        r"(?:pre[- ]harvest(?:\s+interval)?|cách\s+ly(?:\s+thu\s+hoạch)?|cach\s+ly(?:\s+thu\s+hoach)?)\s*[:=\-(]*\s*\bphi\b"
                        r"|\bphi\b\s*(?:[:=]|\(\s*(?:ngày|ngay)\s*\)|\d+\s*(?:ngày|ngay)\b)",
                        orig_nfc_low,
                    )
                )
                is_dosage_locked = bool(re.search(r"(?<!\w)liều(?!\w)", orig_nfc_low))
                is_marker_locked = is_phi_locked or is_dosage_locked or any(
                    marker in orig_nfc_low or norm_vi_key(marker).casefold() in folded
                    for marker in lock_markers
                )
                if is_explicit_locked or is_marker_locked:
                    output.append(original)
                    _notify_done(idx, block_id, original, False)
                    continue

                entity_val = block.get("entity", "")
                raw_entities = block.get("entities")
                if raw_entities is not None and not isinstance(raw_entities, (list, tuple, set)):
                    raise TypeError("entities_not_collection")
                entities_list: list[str] = []
                if isinstance(entity_val, (list, tuple, set)):
                    entities_list.extend(str(v).strip() for v in entity_val if str(v).strip())
                elif str(entity_val or "").strip():
                    entities_list.append(str(entity_val).strip())
                if raw_entities is not None:
                    entities_list.extend(str(v).strip() for v in raw_entities if str(v).strip())
                entities_list = list(dict.fromkeys(entities_list))
                entities_list_len = len(entities_list)

                raw_ec = block.get("entity_count")
                if raw_ec is None or raw_ec == "":
                    caller_entity_count = 0
                    caller_ec_explicit = False
                elif isinstance(raw_ec, bool):
                    raise ValueError("entity_count_bool")
                else:
                    caller_entity_count = int(raw_ec)
                    if caller_entity_count < 0:
                        raise ValueError("entity_count_negative")
                    caller_ec_explicit = True

                detected_distinct_entities = len({e.casefold() for e in entities_list})
                entity_count = max(caller_entity_count, entities_list_len, detected_distinct_entities)
                has_count_mismatch = (
                    caller_ec_explicit
                    and detected_distinct_entities > 0
                    and caller_entity_count != detected_distinct_entities
                )
                numbers = re.findall(
                    r"(?<![A-Za-zÀ-ỹĐđ0-9])(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(?![A-Za-zÀ-ỹĐđ0-9])",
                    original,
                )
                if entity_count >= 2 and len(numbers) >= 2:
                    output.append(original)
                    _notify_done(idx, block_id, original, False)
                    continue
                if has_count_mismatch or entity_count > 1:
                    output.append(original)
                    rejects.append(f"{block_id}:{'entity_count_mismatch' if has_count_mismatch else 'not_single_entity'}")
                    _notify_done(idx, block_id, original, False)
                    continue

                entity = entities_list[0] if entities_list else ""
                aspect_str = str(block.get("aspect") or "")
                sub_texts = _split_text_for_polish(original, entity, max_block_chars)
                if not sub_texts:
                    output.append(original)
                    rejects.append(f"{block_id}:empty_rewrite_input")
                    _notify_done(idx, block_id, original, False)
                    continue
                _notify_start(idx, block_id)
                sub_outputs: list[str] = []
                block_any_polished = False
                for sub_idx, sub_text in enumerate(sub_texts, start=1):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        sub_outputs.append(sub_text)
                        sub_outputs.extend(sub_texts[sub_idx:])
                        break
                    sub_id = block_id if len(sub_texts) == 1 else f"{block_id}_p{sub_idx}"
                    # A queue delay does not consume this block's generation allowance.
                    user_obj = {
                        "block_id": sub_id,
                        "query": query,
                        "entity": entity,
                        "aspect": aspect_str,
                        "locked_facts": [sub_text],
                    }
                    # Subtract cumulative elapsed time across blocks/sub-blocks so overall deadline is respected.
                    if float(deadline_s) > 0.0:
                        remaining_s = max(0.0, float(deadline_s) - (time.monotonic() - overall_t0))
                        if remaining_s <= 0.0:
                            sub_outputs.append(sub_text)
                            sub_outputs.extend(sub_texts[sub_idx:])
                            rejects.append(f"{sub_id}:deadline_exceeded")
                            break
                        call_timeout = remaining_s
                    else:
                        call_timeout = 0.0
                    max_tok = _max_polish_output_tokens(backend, query, sub_text)
                    _gen_extra: dict[str, Any] = {}
                    if _supports_lock_wait:
                        _gen_extra["lock_wait_s"] = max(0.0, float(lock_wait_cap_s))
                    if _supports_cancel and cancel_event is not None:
                        _gen_extra["cancel_event"] = cancel_event
                    if is_v711:
                        raw_result = backend.generate(
                            SYSTEM_PROMPTS_V711["polish_block"],
                            json.dumps(user_obj, ensure_ascii=False),
                            max_tokens=max_tok,
                            temperature=0.0,
                            json_mode=True,
                            timeout_s=call_timeout,
                            json_schema=JSON_SCHEMAS_V711["polish_block"],
                            **_gen_extra,
                        )
                    else:
                        legacy_prompt = (
                            f"Câu hỏi: {query}\nThực thể: {entity}\nKhía cạnh: {aspect_str}\n"
                            f"Dữ kiện đã khóa: {sub_text}"
                        )
                        raw_result = backend.generate(
                            SYSTEM_POLISH_SHORT_SUMMARY,
                            legacy_prompt,
                            max_tokens=max_tok,
                            temperature=0.0,
                            json_mode=False,
                            timeout_s=call_timeout,
                            **_gen_extra,
                        )
                    slm_invoked = True
                    candidate_raw, status, latency = self._unpack_backend_output(raw_result)
                    total_latency += latency
                    if status == "cancelled":
                        cancelled = True
                        sub_outputs.append(sub_text)
                        sub_outputs.extend(sub_texts[sub_idx:])
                        rejects.append(f"{sub_id}:cancelled")
                        break
                    candidate = (candidate_raw or "").strip()
                    if is_v711 and candidate:
                        try:
                            parsed = json.loads(strip_json_fences(strip_thinking_tags(candidate)))
                            if (
                                not isinstance(parsed, dict)
                                or parsed.get("block_id") != sub_id
                                or not isinstance(parsed.get("prose"), str)
                            ):
                                raise ValueError("invalid_block_payload")
                            candidate = parsed["prose"].strip()
                        except (json.JSONDecodeError, TypeError, ValueError) as exc:
                            sub_outputs.append(sub_text)
                            rejects.append(f"{sub_id}:invalid_json:{type(exc).__name__}")
                            continue
                    if status != "ok" or not candidate:
                        sub_outputs.append(sub_text)
                        rejects.append(f"{sub_id}:{status or 'empty_output'}")
                        continue
                    candidate = re.sub(r"\s+", " ", candidate).strip()
                    candidate = _polish_vn_punctuation_and_connectors(
                        candidate,
                        required_entities=[entity] if entity else None,
                        drop_first_ngoai_ra=True,
                    )
                    verify_source = sub_text
                    if (
                        entity
                        and norm_vi_key(entity) in norm_vi_key(candidate)
                        and norm_vi_key(entity) not in norm_vi_key(sub_text)
                    ):
                        verify_source = f"{entity}: {sub_text}"
                    check = verify_rewrite_fidelity(
                        verify_source,
                        candidate,
                        required_entities=[entity] if entity else None,
                        banned_materials=banned_materials,
                        query=query,
                        require_material_change=True,
                    )
                    if not check.ok:
                        sub_outputs.append(sub_text)
                        rejects.extend(f"{sub_id}:{reason}" for reason in check.reasons)
                        continue
                    sub_outputs.append(candidate)
                    block_any_polished = True
                joined_block = " ".join(sub_outputs)
                output.append(joined_block)
                if block_any_polished:
                    polished += 1
                if cancelled:
                    for rem_b in blocks[idx + 1 :]:
                        output.append(str(rem_b.get("text", rem_b.get("prose", "")) or "") if isinstance(rem_b, dict) else "")
                    break
                _notify_done(idx, block_id, joined_block, block_any_polished)
            except (OSError, RuntimeError, ValueError, TypeError, OverflowError, TimeoutError) as exc:
                output.append(original)
                rejects.append(f"{block_id}:block_error:{type(exc).__name__}")
                _notify_done(idx, block_id, original, False)
                continue

        text = _rejoin_with_warnings("\n".join(output), warnings)
        return RewriteResult(
            text=text, used_slm=(slm_invoked or polished > 0), accepted=(polished > 0 and not cancelled),
            fallback_reason=("cancelled" if cancelled else ("" if polished else "no_blocks_accepted")),
            latency_ms=total_latency,
            accepted_changed=polished > 0, blocks_polished=polished, blocks_total=total,
            reject_reasons=rejects,
        )


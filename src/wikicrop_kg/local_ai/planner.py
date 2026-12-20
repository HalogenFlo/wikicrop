"""Bộ chuẩn hóa câu hỏi & tự chọn chế độ/phạm vi (`[NORMALIZE_AND_ROUTE]`) với Anchor-Union."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import norm_vi_key, strip_json_fences
from wikicrop_kg.graph.graphrag_query import classify_query_mode
from wikicrop_kg.local_ai.gguf_runner import LocalSLMBackend, strip_thinking_tags

_GUARD_LABELS = frozenset({
    "CayTrong",
    "GiongCay",
    "PhanNhomGiong",
    "SauBenh",
    "PhanLoaiSinhHoc",
    "SanPhamVatTu",
    "HoatChatDuongChat",
})
_DEFAULT_ENTITY_GUARD_CACHE: dict[str, str] | None = None


def _strip_vi_accents_plain(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


_SHORTHAND_RE = re.compile(
    r"(?<!\w)(?:tgst|ns|dx|đx|ht|bvtv|ko|dc|đc|bn|ntn|vs|trc|k)(?!\w)",
    re.IGNORECASE,
)
_VI_DIACRITIC_RE = re.compile(r"[à-ỹÀ-ỸđĐ]")


def needs_slm_normalization(query: str) -> bool:
    """Trả về True nếu câu hỏi thiếu dấu tiếng Việt hoặc chứa từ viết tắt cần SLM chuẩn hóa."""
    q = (query or "").strip()
    if not q:
        return False
    if not _VI_DIACRITIC_RE.search(q):
        return True
    return bool(_SHORTHAND_RE.search(q))


def build_entity_accent_map(index_dir: Path | None = None) -> dict[str, str]:
    """Tạo từ điển ánh xạ không-dấu -> tên chuẩn có dấu (chỉ giữ ánh xạ duy nhất không mơ hồ)."""
    candidates: list[Path] = []
    if index_dir is not None:
        candidates.append(index_dir / "entities.jsonl")
    else:
        candidates.extend([
            settings.data_dir / "graphrag_index_v57" / "entities.jsonl",
            settings.data_dir / "graphrag_index_v56" / "entities.jsonl",
        ])
    ent_path = next((p for p in candidates if p.is_file()), None)
    if ent_path is None:
        return {}

    buckets: dict[str, set[str]] = {}

    def _register(surface: str, canon: str) -> None:
        s = (surface or "").strip()
        if not s:
            return
        toks = s.split()
        has_code = bool(re.search(r"\d", s))
        if len(toks) < 2 and not has_code:
            return
        key = re.sub(r"\s+", " ", _strip_vi_accents_plain(s).lower()).strip()
        if len(key) < 4:
            return
        buckets.setdefault(key, set()).add(canon)

    for ln in ent_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if str(obj.get("label") or "") not in _GUARD_LABELS:
            continue
        ten = str(obj.get("ten") or "").strip()
        if not ten:
            continue
        _register(ten, ten)
        for alias in obj.get("cach_goi") or []:
            if isinstance(alias, str):
                _register(alias, ten)
    # Chỉ giữ ánh xạ 1-1 không mơ hồ để tránh ép sai tên giống trùng nhau
    return {k: next(iter(v)) for k, v in buckets.items() if len(v) == 1}


def _get_default_entity_guard() -> dict[str, str]:
    global _DEFAULT_ENTITY_GUARD_CACHE
    if _DEFAULT_ENTITY_GUARD_CACHE is None:
        _DEFAULT_ENTITY_GUARD_CACHE = build_entity_accent_map()
    return _DEFAULT_ENTITY_GUARD_CACHE


def _lookup_quoted_entity_canon(raw_inner: str, emap: dict[str, str]) -> str:
    """Tìm tên chuẩn KG cho cụm trong dấu ngoặc kép (có thể có tiền tố `giống`/`cây`)."""
    cleaned = re.sub(r"\s+", " ", _strip_vi_accents_plain(raw_inner).lower()).strip()
    if not cleaned:
        return ""
    if cleaned in emap:
        return emap[cleaned]
    stripped = re.sub(r"^(?:giong\s+|cay\s+)+", "", cleaned).strip()
    if stripped and stripped in emap:
        return emap[stripped]
    toks = stripped.split()
    for span_len in range(min(5, len(toks)), 0, -1):
        for start in range(len(toks) - span_len + 1):
            cand = " ".join(toks[start : start + span_len])
            if cand in emap:
                return emap[cand]
    return ""


def _replace_quoted_span_inplace(
    text: str,
    canon: str,
    preferred_idx: int | None = None,
    expected_quote_count: int = 0,
) -> tuple[str, bool]:
    """Thay thế tại chỗ cụm ngoặc kép bị SLM biến âm bằng tên chuẩn KG (tránh nối hậu tố rác)."""
    q_matches = list(re.finditer(r'"([^"]+)"|“([^”]+)”', text))
    if not q_matches:
        return text, False
    c_ascii = _strip_vi_accents_plain(canon).lower()
    c_digits = set(re.findall(r"\d+", canon))
    c_words = c_ascii.split()

    # Ưu tiên 1: khớp vị trí dấu ngoặc kép tương ứng giữa câu gốc & câu chuẩn hóa (chỉ khi số cặp ngoặc khớp)
    if (
        preferred_idx is not None
        and expected_quote_count > 0
        and len(q_matches) == expected_quote_count
        and 0 <= preferred_idx < len(q_matches)
    ):
        qm = q_matches[preferred_idx]
        return text[: qm.start()] + f'"{canon}"' + text[qm.end() :], True

    # Ưu tiên 2: khớp mã số (vd KTC4 -> KT4, DT22 -> ĐT22, ĐTDH.02)
    if c_digits:
        for qm in q_matches:
            inner = (qm.group(1) or qm.group(2) or "").strip()
            i_digits = set(re.findall(r"\d+", inner))
            if i_digits and i_digits == c_digits:
                return text[: qm.start()] + f'"{canon}"' + text[qm.end() :], True

    # Ưu tiên 3: cùng số từ và cùng chữ cái đầu (vd "Bụi long có hoa" -> "Bưởi Lông Cổ cò", "Dừa táng" -> "Đậu tương")
    for qm in q_matches:
        inner = (qm.group(1) or qm.group(2) or "").strip()
        i_ascii = _strip_vi_accents_plain(inner).lower()
        if (
            len(inner.split()) == len(c_words)
            and i_ascii != c_ascii
            and inner
            and _strip_vi_accents_plain(inner[0]).lower() == c_ascii[0]
        ):
            return text[: qm.start()] + f'"{canon}"' + text[qm.end() :], True
    return text, False


def restore_kg_entities_from_raw(
    original_query: str,
    normalized_query: str,
    entity_map: dict[str, str] | None = None,
) -> str:
    """Khôi phục tên thực thể KG chính xác có dấu tại chỗ khi câu gốc gõ không dấu (chặn SLM bịa tên như `Bụi Lúa Vạn`)."""
    orig = (original_query or "").strip()
    norm_q = (normalized_query or "").strip()
    emap = _get_default_entity_guard() if entity_map is None else entity_map
    if not orig or not norm_q or not emap:
        return norm_q

    out = norm_q
    restored_canons: set[str] = set()

    # Bước 1: thay thế tại chỗ cho các thực thể nằm trong dấu ngoặc kép ở câu gốc
    orig_quoted = list(re.finditer(r'"([^"]+)"|“([^”]+)”', orig))
    for q_idx, qm in enumerate(orig_quoted):
        inner = (qm.group(1) or qm.group(2) or "").strip()
        canon = _lookup_quoted_entity_canon(inner, emap)
        if not canon:
            continue
        if canon.lower() in out.lower():
            restored_canons.add(canon.lower())
            continue
        out_new, did = _replace_quoted_span_inplace(
            out, canon, preferred_idx=q_idx, expected_quote_count=len(orig_quoted)
        )
        if did:
            out = out_new
            restored_canons.add(canon.lower())

    # Bước 2: quét các thực thể KG trong toàn câu gốc
    orig_tokens = re.findall(r"[A-Za-zÀ-ỹĐđ0-9.-]+", orig)
    orig_ascii = [_strip_vi_accents_plain(t).lower() for t in orig_tokens]
    n = len(orig_ascii)
    matched: list[str] = []
    i = 0
    while i < n:
        hit_canon = ""
        hit_len = 0
        for span_len in range(min(5, n - i), 0, -1):
            cand_k = " ".join(orig_ascii[i : i + span_len])
            if cand_k in emap:
                hit_canon = emap[cand_k]
                hit_len = span_len
                break
        if hit_canon:
            matched.append(hit_canon)
            i += hit_len
        else:
            i += 1

    if not matched:
        return out

    out_ascii = _strip_vi_accents_plain(out).lower()
    # Nếu SLM làm méo tên thực thể (ví dụ `buoi luan van` -> `Bụi Lúa Vạn`), thay tại chỗ bằng tên chuẩn KG
    for canon in matched:
        if canon.lower() in restored_canons or canon.lower() in out.lower():
            continue
        c_ascii = _strip_vi_accents_plain(canon).lower()
        if c_ascii in out_ascii:
            c_words = c_ascii.split()
            spans = [
                (m.start(), m.end(), _strip_vi_accents_plain(m.group(0)).lower())
                for m in re.finditer(r"[A-Za-zÀ-ỹĐđ0-9.-]+", out)
            ]
            w_len = len(c_words)
            span_replaced = False
            for j in range(len(spans) - w_len + 1):
                if [sp[2] for sp in spans[j : j + w_len]] == c_words:
                    start_c = spans[j][0]
                    end_c = spans[j + w_len - 1][1]
                    out = out[:start_c] + canon + out[end_c:]
                    span_replaced = True
                    break
            if not span_replaced:
                c_pat = r"\s+".join(re.escape(t) for t in canon.split())
                out = re.sub(c_pat, canon, out, flags=re.IGNORECASE)
        else:
            out_new, did = _replace_quoted_span_inplace(out, canon, preferred_idx=None)
            if did:
                out = out_new
            else:
                out = f"{out} ({canon})".strip()
        out_ascii = _strip_vi_accents_plain(out).lower()
    return out

SYSTEM_NORMALIZE_AND_ROUTE = (
    "[TASK: NORMALIZE_AND_ROUTE]\n"
    "Bạn chuẩn hóa câu hỏi nông học tiếng Việt (khôi phục dấu tiếng Việt, sửa chính tả nhẹ, "
    "giải thích từ viết tắt như tgst->thời gian sinh trưởng, ns->năng suất, đx->Đông Xuân, ht->Hè Thu, "
    "bvtv->bảo vệ thực vật) và đánh giá tự động mode (local|global|hybrid) cùng scope_tier (narrow|balanced|broad). "
    "BẮT BUỘC giữ nguyên mọi mã giống, con số, tên thuốc, tên riêng và ý định câu hỏi gốc (không biến câu hỏi bẫy thành câu khác). "
    'Chỉ trả về DUY NHẤT JSON: {"normalized_query": "...", "mode": "local|global|hybrid", "scope_tier": "narrow|balanced|broad"}.'
)

SCOPE_TIER_BUDGET: dict[str, tuple[int, int]] = {
    "narrow": (6, 16),
    "balanced": (8, 30),
    "broad": (20, 50),
}

_BROAD_CUES = (
    "tổng quan", "tổng hợp", "toàn bộ", "toàn cục", "liệt kê", "tất cả",
    "các giống", "những giống", "những cây", "các loại", "các nhóm",
    "so sánh", "những bệnh", "các bệnh", "phổ biến", "xu hướng", "khái quát",
)
_QUOTED_RE = re.compile(r'"([^"]{2,})"|“([^”]{2,})”')
_CODE_ANCHOR_RE = re.compile(r"\b(?!(?:KG|V\d+)\b)(?:[A-Za-zĐđ]+\d+[A-Za-z0-9.-]*|\d+[A-Za-zĐđ]+)\b")
_NUM_ANCHOR_RE = re.compile(r"(?<![A-Za-zÀ-ỹĐđ0-9])\d+(?:[.,]\d+)?(?![A-Za-zÀ-ỹĐđ0-9])")


@dataclass(frozen=True)
class PlannedRoute:
    """Kết quả chuẩn hóa câu hỏi và định tuyến chế độ/phạm vi tự động."""

    original_query: str
    normalized_query: str
    mode: Literal["local", "global", "hybrid"]
    scope_tier: Literal["narrow", "balanced", "broad"]
    top_k: int
    max_excerpts: int
    used_slm: bool
    fallback_reason: str = ""
    latency_ms: float = 0.0


_COMMON_VI_TYPO_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bnăng\s+xuất\b", re.IGNORECASE), "năng suất"),
    (re.compile(r"\bvà\s+đau\s+là\b", re.IGNORECASE), "và đâu là"),
    (re.compile(r"(?<!\w)đau\s+là\b", re.IGNORECASE), "đâu là"),
    (re.compile(r"\bsinh\s+trưỡng\b", re.IGNORECASE), "sinh trưởng"),
    (re.compile(r"\bchống\s+chiệu\b", re.IGNORECASE), "chống chịu"),
    (re.compile(r"\bbao\s+nhiu\b", re.IGNORECASE), "bao nhiêu"),
)


def _match_case(src: str, repl: str) -> str:
    if src.isupper():
        return repl.upper()
    if src and src[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def fix_common_vi_agronomic_typos(query: str) -> str:
    """Sửa tất định các lỗi chính tả nông học phổ biến (giữ nguyên `sản xuất`)."""
    out = query or ""
    for pat, repl in _COMMON_VI_TYPO_RULES:
        out = pat.sub(lambda m, r=repl: _match_case(m.group(0), r), out)
    return out


def deterministic_plan_query(query: str) -> PlannedRoute:
    """Luồng định tuyến tất định mặc định (dùng khi không có AI local hoặc fallback)."""
    q = (query or "").strip()
    q_fixed = fix_common_vi_agronomic_typos(q)
    mode = classify_query_mode(q_fixed)
    qn = norm_vi_key(q_fixed)
    is_broad = mode == "global" or len(q_fixed.split()) >= 18 or any(c in qn for c in _BROAD_CUES)
    if is_broad:
        tier: Literal["narrow", "balanced", "broad"] = "broad"
    else:
        tier = "balanced"
    top_k, max_excerpts = SCOPE_TIER_BUDGET[tier]
    return PlannedRoute(
        original_query=q,
        normalized_query=q_fixed,
        mode=mode,
        scope_tier=tier,
        top_k=top_k,
        max_excerpts=max_excerpts,
        used_slm=False,
        fallback_reason="deterministic",
    )


def preserve_query_anchors(original_query: str, normalized_query: str) -> str:
    """Anchor-Union (F-49): giữ lại 100% mã giống, con số, tên riêng viết hoa và cụm ngoặc kép từ câu gốc nếu SLM làm rơi/hạ chữ."""
    orig = (original_query or "").strip()
    norm_q = (normalized_query or "").strip()
    if not norm_q:
        return orig

    # Khôi phục chữ hoa đầu cho tên riêng/tên giống bị SLM chuyển sang chữ thường (bảo vệ OOD proper_spans regex)
    orig_words = re.findall(r"[A-Za-zÀ-ỹĐđ0-9.-]+", orig)
    for w in orig_words[1:]:
        if len(w) >= 2 and w[0].isupper() and w.lower() != w:
            norm_q = re.sub(rf"(?<!\w){re.escape(w.lower())}(?!\w)", w, norm_q)

    norm_low = norm_vi_key(norm_q)
    norm_ascii = _strip_vi_accents_plain(norm_low).lower()
    missing: list[str] = []

    def _already_present(phrase_text: str) -> bool:
        pn = norm_vi_key(phrase_text)
        pa = _strip_vi_accents_plain(pn).lower()
        return (pn and pn in norm_low) or (pa and pa in norm_ascii)

    for a, b in _QUOTED_RE.findall(orig):
        phrase = (a or b).strip()
        if phrase and not _already_present(phrase):
            missing.append(f'"{phrase}"')

    for m_cult in re.finditer(
        r"\b(?:[Gg]iống|[Cc]ây)\s+(?:cây\s+)?([A-Za-zÀ-ỹĐđ]+(?:\s+(?:[A-ZĐ][A-Za-zÀ-ỹ0-9.-]*|\d+))+)",
        orig,
    ):
        span = m_cult.group(1).strip()
        if span and not _already_present(span) and span not in missing:
            missing.append(span)

    for tok in _CODE_ANCHOR_RE.findall(orig):
        if not _already_present(tok) and tok not in missing:
            missing.append(tok)

    orig_nums = _NUM_ANCHOR_RE.findall(orig)
    for num in orig_nums:
        if num not in norm_q and num.replace(",", ".") not in norm_q.replace(",", ".") and num not in missing:
            missing.append(num)

    if not missing:
        return norm_q
    return f"{norm_q} ({', '.join(missing)})".strip()


def _parse_planner_json(raw_text: str) -> tuple[str, str, str] | None:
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
    nq = str(obj.get("normalized_query") or "").strip()
    mode = str(obj.get("mode") or "").strip().lower()
    tier = str(obj.get("scope_tier") or "").strip().lower()
    if not nq or mode not in {"local", "global", "hybrid"} or tier not in SCOPE_TIER_BUDGET:
        return None
    return nq, mode, tier


class LocalQueryPlanner:
    """Điều phối chuẩn hóa câu hỏi & tự chọn chế độ/phạm vi qua SLM GGUF hoặc fallback tất định."""

    def __init__(
        self,
        backend: LocalSLMBackend | None = None,
        entity_accent_map: dict[str, str] | None = None,
        *,
        fast_clean_bypass: bool | None = None,
    ) -> None:
        self.backend = backend
        self._entity_accent_map = entity_accent_map
        self.fast_clean_bypass = (
            settings.local_ai_fast_clean_plan if fast_clean_bypass is None else bool(fast_clean_bypass)
        )

    def plan(self, query: str) -> PlannedRoute:
        orig = (query or "").strip()
        fallback = deterministic_plan_query(orig)
        if not orig or self.backend is None or not self.backend.is_available():
            reason = (
                "no_backend"
                if self.backend is None
                else str((self.backend.status() or {}).get("fallback_reason") or "unavailable")
            )
            return PlannedRoute(
                original_query=fallback.original_query,
                normalized_query=fallback.normalized_query,
                mode=fallback.mode,
                scope_tier=fallback.scope_tier,
                top_k=fallback.top_k,
                max_excerpts=fallback.max_excerpts,
                used_slm=False,
                fallback_reason=reason,
            )

        # Đường nhanh P1: bỏ qua gọi SLM (~4.8s CPU) nếu câu đã có dấu tiếng Việt sạch và không có viết tắt
        if self.fast_clean_bypass and not needs_slm_normalization(orig):
            return PlannedRoute(
                original_query=fallback.original_query,
                normalized_query=fallback.normalized_query,
                mode=fallback.mode,
                scope_tier=fallback.scope_tier,
                top_k=fallback.top_k,
                max_excerpts=fallback.max_excerpts,
                used_slm=False,
                fallback_reason="fast_clean_bypass",
            )

        raw, status, latency_ms = self.backend.generate(
            SYSTEM_NORMALIZE_AND_ROUTE,
            orig,
            max_tokens=192,
            temperature=0.0,
            json_mode=True,
        )
        if not raw or status != "ok":
            return PlannedRoute(
                original_query=fallback.original_query,
                normalized_query=fallback.normalized_query,
                mode=fallback.mode,
                scope_tier=fallback.scope_tier,
                top_k=fallback.top_k,
                max_excerpts=fallback.max_excerpts,
                used_slm=False,
                fallback_reason=status or "empty_output",
                latency_ms=latency_ms,
            )

        parsed = _parse_planner_json(raw)
        if parsed is None:
            return PlannedRoute(
                original_query=fallback.original_query,
                normalized_query=fallback.normalized_query,
                mode=fallback.mode,
                scope_tier=fallback.scope_tier,
                top_k=fallback.top_k,
                max_excerpts=fallback.max_excerpts,
                used_slm=False,
                fallback_reason="invalid_planner_json",
                latency_ms=latency_ms,
            )

        norm_q_raw, mode_str, tier_str = parsed
        # Bảo vệ độ dài câu hỏi chuẩn hóa (chặn SLM tự bịa thêm câu trả lời dài vào normalized_query)
        if len(norm_q_raw) > max(120, int(len(orig) * 2.5)):
            return PlannedRoute(
                original_query=fallback.original_query,
                normalized_query=fallback.normalized_query,
                mode=fallback.mode,
                scope_tier=fallback.scope_tier,
                top_k=fallback.top_k,
                max_excerpts=fallback.max_excerpts,
                used_slm=False,
                fallback_reason="planner_output_too_long",
                latency_ms=latency_ms,
            )

        # P0 Fix: khôi phục tên thực thể KG TẠI CHỖ TRƯỚC, rồi mới Anchor-Union cho phần còn thiếu
        restored_q = restore_kg_entities_from_raw(orig, norm_q_raw, self._entity_accent_map)
        safe_norm_q = fix_common_vi_agronomic_typos(preserve_query_anchors(orig, restored_q))
        # Sàn bảo vệ phạm vi & chặn gán nhầm mode=global cho câu hỏi thực thể cụ thể / 1 loài cây
        qn_both = f"{norm_vi_key(orig)} {norm_vi_key(safe_norm_q)}"
        eff_tier: Literal["narrow", "balanced", "broad"] = tier_str  # type: ignore[assignment]
        eff_mode: Literal["local", "global", "hybrid"] = mode_str  # type: ignore[assignment]
        det_on_norm = classify_query_mode(safe_norm_q)
        if eff_mode == "global" and not any(c in qn_both for c in _BROAD_CUES):
            eff_mode = det_on_norm
        elif eff_mode == "global" and det_on_norm != "global":
            eff_mode = "hybrid"
            eff_tier = "broad"
        if eff_tier == "narrow" and (eff_mode == "global" or any(c in qn_both for c in _BROAD_CUES)):
            eff_tier = "broad"
        top_k, max_excerpts = SCOPE_TIER_BUDGET[eff_tier]
        if eff_mode == "global" and top_k < 16:
            top_k, max_excerpts = SCOPE_TIER_BUDGET["broad"]

        return PlannedRoute(
            original_query=orig,
            normalized_query=safe_norm_q,
            mode=eff_mode,
            scope_tier=eff_tier,
            top_k=top_k,
            max_excerpts=max_excerpts,
            used_slm=True,
            fallback_reason="",
            latency_ms=latency_ms,
        )

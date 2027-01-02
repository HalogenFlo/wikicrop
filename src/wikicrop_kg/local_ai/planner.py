"""Bộ chuẩn hóa câu hỏi & tự chọn chế độ/phạm vi (`[NORMALIZE_AND_ROUTE]`) với Anchor-Union."""

from __future__ import annotations

import difflib
import inspect
import json
import re
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from wikicrop_kg.config import settings
from wikicrop_kg.core.contracts_v711 import JSON_SCHEMAS_V711, SYSTEM_PROMPTS_V711
from wikicrop_kg.core.json_utils import norm_vi_key, strip_json_fences
from wikicrop_kg.graph.graphrag_query import classify_query_mode
from wikicrop_kg.local_ai.gguf_runner import LocalSLMBackend, strip_thinking_tags
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon

_VI_LEXICON = load_vi_normalization_lexicon()

_GUARD_LABELS = frozenset({
    "CayTrong",
    "GiongCay",
    "PhanNhomGiong",
    "SauBenh",
    "PhanLoaiSinhHoc",
    "SanPhamVatTu",
    "HoatChatDuongChat",
    "NhomCay",
    "DiaDanh",
    "TacGiaDonVi",
    "DieuKienMoiTruong",
    "TinhTrang",
})
_SECONDARY_SELF_ACCENT_LABELS = frozenset({
    "TrieuChung",
    "GiaiDoanSinhTruong",
    "BoPhanCay",
    "CongDungSanPham",
    "TaiNguyenGen",
})
_DEFAULT_CACHE_LOCK = threading.Lock()
_DEFAULT_ENTITY_GUARD_CACHE: dict[str, str] | None = None
_DEFAULT_SINGLE_CROP_CACHE: dict[str, str] | None = None


def _strip_vi_accents_plain(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _get_accented_typo_fixes() -> dict[str, str]:
    raw = load_vi_normalization_lexicon().get("accented_typo_fixes")
    if not isinstance(raw, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip() and str(v).strip()}


def _apply_accented_typo_fixes(text: str) -> str:
    out = unicodedata.normalize("NFC", text or "")
    fixes = _get_accented_typo_fixes()
    if not out or not fixes:
        return out
    for src in sorted(fixes, key=len, reverse=True):
        dst = fixes[src]
        pat = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", re.IGNORECASE)
        out = pat.sub(
            lambda m, d=dst: (d[:1].upper() + d[1:]) if m.group(0)[:1].isupper() else d,
            out,
        )
    return out


def _strip_redundant_lua_prefix(out: str, match_start: int, canon: str) -> str:
    if canon.lower().startswith("lúa ") and re.search(r"(?<!\w)lúa\s+$", out[:match_start], re.IGNORECASE):
        return canon[4:]
    return canon


def _dedup_adjacent_lua(text: str) -> str:
    return re.sub(r"(?<!\w)(lúa)\s+lúa(?=\s+\S)", r"\1", text, flags=re.IGNORECASE)


_GENERIC_BREEDING_GUARD_SKIP: frozenset[str] = frozenset(
    str(x) for x in (_VI_LEXICON.get("generic_breeding_guard_skip") or ())
)


def build_entity_accent_map(index_dir: Path | None = None) -> dict[str, str]:
    """Tạo từ điển ánh xạ không-dấu -> tên chuẩn có dấu (chỉ giữ ánh xạ duy nhất không mơ hồ)."""
    candidates: list[Path] = []
    if index_dir is not None:
        candidates.append(index_dir / "entities.jsonl")
    else:
        candidates.extend([
            settings.data_dir / "graphrag_index_v60" / "entities.jsonl",
            settings.data_dir / "graphrag_index_v57" / "entities.jsonl",
            settings.data_dir / "graphrag_index_v56" / "entities.jsonl",
        ])
    ent_path = next((p for p in candidates if p.is_file()), None)
    if ent_path is None:
        return {}

    buckets: dict[str, dict[str, str]] = {}

    def _register(surface: str, canon: str) -> None:
        s = (surface or "").strip()
        if not s:
            return
        toks = s.split()
        has_code = bool(re.search(r"\d", s))
        if len(toks) < 2 and not has_code:
            return
        key = re.sub(r"\s+", " ", _strip_vi_accents_plain(s).lower()).strip()
        if len(key) < 4 or key in _GENERIC_BREEDING_GUARD_SKIP or key == "lua trong":
            return
        # Không ánh xạ tên họ/bộ/chi tiếng Việt ("ho cam") sang danh pháp Latin ("Rutaceae")
        # để tránh ghi đè cụm giải thích tiếng Việt như "họ Cam chanh" -> "(Rutaceae chanh)".
        if re.match(r"^(?:ho|bo|chi|loai)\s+", key) and re.fullmatch(r"[A-Za-z\s×.-]+", canon):
            return
        c_key = norm_vi_key(canon)

        def _put_key(k: str) -> None:
            if len(k) < 4 or k in _GENERIC_BREEDING_GUARD_SKIP or k == "lua trong":
                return
            sub_b = buckets.setdefault(k, {})
            prev = sub_b.get(c_key)
            # Prefer capitalized canonical form when collapsing case-only duplicates
            if prev is None or (prev[:1].islower() and canon[:1].isupper()):
                sub_b[c_key] = canon

        _put_key(key)
        if re.fullmatch(r"[a-z]{2,6}[- ]?\d{1,5}[a-z0-9]*", key):
            compact_k = re.sub(r"[- ]+", "", key)
            spaced_k = re.sub(r"^([a-z]{2,6})[- ]?(\d.*)$", r"\1 \2", key)
            _put_key(compact_k)
            _put_key(spaced_k)

    tier2_buckets: dict[str, set[str]] = {}

    def _register_tier2(surface: str) -> None:
        s = re.sub(r"\s+", " ", (surface or "").strip())
        if not s or not any(ord(c) > 127 for c in s):
            return
        toks = s.split()
        if not (2 <= len(toks) <= 4):
            return
        key = re.sub(r"\s+", " ", _strip_vi_accents_plain(s).lower()).strip()
        if len(key) < 4 or key in _GENERIC_BREEDING_GUARD_SKIP or key in buckets:
            return
        s_low = unicodedata.normalize("NFC", s).lower()
        tier2_buckets.setdefault(key, set()).add(s_low)

    for ln in ent_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        lbl = str(obj.get("sub_label") or obj.get("label") or "")
        ten = str(obj.get("ten") or "").strip()
        if not ten:
            continue
        if lbl in _GUARD_LABELS:
            _register(ten, ten)
            for alias in obj.get("aliases") or obj.get("cach_goi") or []:
                if isinstance(alias, str):
                    _register(alias, ten)
        elif lbl in _SECONDARY_SELF_ACCENT_LABELS:
            _register_tier2(ten)
            for alias in obj.get("aliases") or obj.get("cach_goi") or []:
                if isinstance(alias, str):
                    _register_tier2(alias)
    # Chỉ giữ ánh xạ 1-1 không mơ hồ để tránh ép sai tên giống trùng nhau; Tier 2 không bao giờ ghi đè Tier 1
    out = {k: next(iter(v.values())) for k, v in buckets.items() if len(v) == 1}
    for k, vals in tier2_buckets.items():
        if k not in buckets and len(vals) == 1:
            out[k] = next(iter(vals))
    return out


def build_single_word_crop_accent_map(index_dir: Path | None = None) -> dict[str, str]:
    """Tạo bản đồ không-dấu -> tên có dấu cho các :CayTrong 1 từ (chỉ dùng sau từ ngữ cảnh cây trồng)."""
    candidates: list[Path] = []
    if index_dir is not None:
        candidates.append(index_dir / "entities.jsonl")
    else:
        candidates.extend([
            settings.data_dir / "graphrag_index_v60" / "entities.jsonl",
            settings.data_dir / "graphrag_index_v57" / "entities.jsonl",
            settings.data_dir / "graphrag_index_v56" / "entities.jsonl",
        ])
    ent_path = next((p for p in candidates if p.is_file()), None)
    if ent_path is None:
        return {}
    buckets: dict[str, set[str]] = {}
    for ln in ent_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if str(obj.get("sub_label") or obj.get("label") or "") != "CayTrong":
            continue
        ten = str(obj.get("ten") or "").strip()
        if not ten or len(ten.split()) != 1 or len(ten) < 2:
            continue
        fold_k = _strip_vi_accents_plain(ten).lower()
        if fold_k and fold_k != ten.lower():
            buckets.setdefault(fold_k, set()).add(ten.lower())
    return {k: next(iter(v)) for k, v in buckets.items() if len(v) == 1}


def _get_default_single_crop_map() -> dict[str, str]:
    global _DEFAULT_SINGLE_CROP_CACHE
    if _DEFAULT_SINGLE_CROP_CACHE is None:
        with _DEFAULT_CACHE_LOCK:
            if _DEFAULT_SINGLE_CROP_CACHE is None:
                _DEFAULT_SINGLE_CROP_CACHE = build_single_word_crop_accent_map()
    return _DEFAULT_SINGLE_CROP_CACHE


def build_entity_accent_map_from_neo4j(explorer: object) -> dict[str, str]:
    """Xây dựng bản đồ khôi phục dấu thực thể KG trực tiếp từ Neo4j (dùng khi máy chủ không có entities.jsonl cục bộ)."""
    drv = getattr(explorer, "driver", None)
    db = getattr(explorer, "database", None)
    if drv is None:
        return {}
    buckets: dict[str, dict[str, str]] = {}

    def _reg(surface: str, canon: str) -> None:
        s = (surface or "").strip()
        if not s:
            return
        toks = s.split()
        has_code = bool(re.search(r"\d", s))
        if len(toks) < 2 and not has_code:
            return
        key = re.sub(r"\s+", " ", _strip_vi_accents_plain(s).lower()).strip()
        if len(key) < 4 or key in _GENERIC_BREEDING_GUARD_SKIP or key == "lua trong":
            return
        if re.match(r"^(?:ho|bo|chi|loai)\s+", key) and re.fullmatch(r"[A-Za-z\s×.-]+", canon):
            return
        c_key = norm_vi_key(canon)

        def _put_key(k: str) -> None:
            if len(k) < 4 or k in _GENERIC_BREEDING_GUARD_SKIP or k == "lua trong":
                return
            sub_b = buckets.setdefault(k, {})
            prev = sub_b.get(c_key)
            if prev is None or (prev[:1].islower() and canon[:1].isupper()):
                sub_b[c_key] = canon

        _put_key(key)
        if re.fullmatch(r"[a-z]{2,6}[- ]?\d{1,5}[a-z0-9]*", key):
            compact_k = re.sub(r"[- ]+", "", key)
            spaced_k = re.sub(r"^([a-z]{2,6})[- ]?(\d.*)$", r"\1 \2", key)
            _put_key(compact_k)
            _put_key(spaced_k)

    tier2_buckets: dict[str, set[str]] = {}

    def _reg_t2(surface: str) -> None:
        s = re.sub(r"\s+", " ", (surface or "").strip())
        if not s or not any(ord(c) > 127 for c in s):
            return
        toks = s.split()
        if not (2 <= len(toks) <= 4):
            return
        key = re.sub(r"\s+", " ", _strip_vi_accents_plain(s).lower()).strip()
        if len(key) < 4 or key in _GENERIC_BREEDING_GUARD_SKIP or key in buckets:
            return
        tier2_buckets.setdefault(key, set()).add(unicodedata.normalize("NFC", s).lower())

    crop_canon: dict[str, str] = {}
    with drv.session(database=db) as sess:
        rows = sess.run(
            """
            MATCH (n)
            WHERE n:CayTrong OR n:GiongCay OR n:PhanNhomGiong OR n:SauBenh OR n:PhanLoaiSinhHoc OR n:SanPhamVatTu OR n:HoatChatDuongChat OR n:NhomCay OR n:DiaDanh OR n:TacGiaDonVi OR n:DieuKienMoiTruong OR n:TinhTrang OR n:TrieuChung OR n:GiaiDoanSinhTruong OR n:BoPhanCay OR n:CongDungSanPham OR n:TaiNguyenGen
            RETURN labels(n) AS lbls, n.ten AS ten, coalesce(n.aliases, []) + coalesce(n.cach_goi, []) AS aliases
            """
        ).data()
    for r in rows:
        ten = str(r.get("ten") or "").strip()
        if not ten:
            continue
        lbls = set(r.get("lbls") or [])
        if lbls & _GUARD_LABELS:
            _reg(ten, ten)
            if "CayTrong" in lbls and len(ten.split()) >= 2:
                fk = re.sub(r"\s+", " ", _strip_vi_accents_plain(ten).lower()).strip()
                if len(fk) >= 4 and fk not in _GENERIC_BREEDING_GUARD_SKIP:
                    crop_canon.setdefault(fk, ten)
            for alias in r.get("aliases") or []:
                if isinstance(alias, str):
                    _reg(alias, ten)
        elif lbls & _SECONDARY_SELF_ACCENT_LABELS:
            _reg_t2(ten)
            for alias in r.get("aliases") or []:
                if isinstance(alias, str):
                    _reg_t2(alias)
    out = {k: next(iter(v.values())) for k, v in buckets.items() if len(v) == 1}
    for fk, c_ten in crop_canon.items():
        out.setdefault(fk, c_ten)
    for k, vals in tier2_buckets.items():
        if k not in buckets and k not in out and len(vals) == 1:
            out[k] = next(iter(vals))
    return out


def _get_default_entity_guard() -> dict[str, str]:
    global _DEFAULT_ENTITY_GUARD_CACHE
    if _DEFAULT_ENTITY_GUARD_CACHE is None:
        with _DEFAULT_CACHE_LOCK:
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
    # Không ghi đè cụm chứa mã số bằng tên không mã số hoặc mã số khác
    for qm in q_matches:
        inner = (qm.group(1) or qm.group(2) or "").strip()
        if c_digits or re.search(r"\d", inner):
            continue
        i_ascii = _strip_vi_accents_plain(inner).lower()
        if (
            len(inner.split()) == len(c_words)
            and i_ascii != c_ascii
            and inner
            and _strip_vi_accents_plain(inner[0]).lower() == c_ascii[0]
        ):
            return text[: qm.start()] + f'"{canon}"' + text[qm.end() :], True
    return text, False


def _vi_phonetic_fold(word: str) -> str:
    """Fold common Vietnamese phonetic confusions (tr/ch, gi/d, ng/n) for in-place entity restoration."""
    w = _strip_vi_accents_plain(word).lower()
    if w.startswith("tr") and len(w) >= 3:
        w = "ch" + w[2:]
    elif w.startswith("gi") and len(w) >= 3:
        w = "d" + w[2:]
    if w.endswith("ng") and len(w) >= 4:
        w = w[:-1]
    return w


def _levenshtein_le(a: str, b: str, limit: int = 2) -> bool:
    """Kiểm tra khoảng cách Levenshtein giữa hai token ngắn có <= limit không."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > limit:
        return False
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            row_min = min(row_min, val)
        if row_min > limit:
            return False
        prev = curr
    return prev[lb] <= limit


def restore_kg_entities_from_raw(
    original_query: str,
    normalized_query: str,
    entity_map: dict[str, str] | None = None,
) -> str:
    """Khôi phục tên thực thể KG chính xác có dấu tại chỗ khi câu gốc gõ không dấu hoặc khi SLM làm méo thực thể đã có dấu."""
    orig = (original_query or "").strip()
    norm_q = (normalized_query or "").strip()
    emap = _get_default_entity_guard() if entity_map is None else entity_map
    if not orig or not norm_q or not emap:
        return norm_q

    exact_canon_map: dict[str, str] = {}
    for canon_val in emap.values():
        c_clean = str(canon_val or "").strip()
        if len(c_clean.split()) >= 2:
            exact_canon_map.setdefault(c_clean.lower(), c_clean)

    out = norm_q
    restored_canons: set[str] = set()

    # Bước 1: thay thế tại chỗ cho các thực thể nằm trong dấu ngoặc kép ở câu gốc (chỉ khi cụm gốc không dấu hoặc có mã số)
    orig_quoted = list(re.finditer(r'"([^"]+)"|“([^”]+)”', orig))
    for q_idx, qm in enumerate(orig_quoted):
        inner = (qm.group(1) or qm.group(2) or "").strip()
        if re.search(r"[à-ỹÀ-ỸđĐ]", inner) and not re.search(r"\d", inner):
            continue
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

    # Bước 2: quét các thực thể KG trong toàn câu gốc:
    # - Bảo vệ thực thể KG nhiều từ ĐÃ CÓ DẤU khớp chính xác (vd "cam mật không hạt") để chặn SLM biến âm ("Cam mận không hạt").
    # - Khôi phục cụm KHÔNG DẤU hoặc chứa mã số (tuyệt đối không ghi đè cụm tiếng Việt có dấu ngoài từ điển KG như `lúa có` -> `Lúa cỏ`!).
    orig_tokens = re.findall(r"[A-Za-zÀ-ỹĐđ0-9.-]+", orig)
    orig_ascii = [_strip_vi_accents_plain(t).lower() for t in orig_tokens]
    n = len(orig_tokens)
    matched: list[str] = []
    i = 0
    while i < n:
        hit_canon = ""
        hit_len = 0
        for span_len in range(min(5, n - i), 0, -1):
            raw_span = " ".join(orig_tokens[i : i + span_len])
            if span_len >= 2 and raw_span.lower() in exact_canon_map:
                hit_canon = exact_canon_map[raw_span.lower()]
                hit_len = span_len
                break
            if re.search(r"[à-ỹÀ-ỸđĐ]", raw_span) and not re.search(r"\d", raw_span):
                continue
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
    # Nếu SLM làm méo tên thực thể (ví dụ `buoi luan van` -> `Bụi Lúa Vạn`, `cam mật không hạt` -> `Cam mận không hạt`), thay tại chỗ bằng tên chuẩn KG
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
                    rep_canon = _strip_redundant_lua_prefix(out, start_c, canon)
                    if (
                        rep_canon == canon
                        and j > 0
                        and canon.lower().startswith("lúa ")
                        and out[spans[j][0] : spans[j][1]].islower()
                    ):
                        rep_canon = "lúa " + canon[4:]
                    out = out[:start_c] + rep_canon + out[end_c:]
                    span_replaced = True
                    break
            if not span_replaced:
                c_pat = r"\s+".join(re.escape(t) for t in canon.split())
                out = re.sub(
                    c_pat,
                    lambda m, c=canon: _strip_redundant_lua_prefix(m.string, m.start(), c),
                    out,
                    flags=re.IGNORECASE,
                )
        elif canon.lower().startswith("lúa ") and len(c_ascii.split()) >= 3:
            c_tail = c_ascii.split()[1:]
            spans = [
                (m.start(), m.end(), _strip_vi_accents_plain(m.group(0)).lower())
                for m in re.finditer(r"[A-Za-zÀ-ỹĐđ0-9.-]+", out)
            ]
            t_len = len(c_tail)
            tail_replaced = False
            for j in range(len(spans) - t_len + 1):
                if [sp[2] for sp in spans[j : j + t_len]] == c_tail:
                    start_c = spans[j][0]
                    end_c = spans[j + t_len - 1][1]
                    rep_canon = _strip_redundant_lua_prefix(out, start_c, canon)
                    out = out[:start_c] + rep_canon + out[end_c:]
                    tail_replaced = True
                    break
            if not tail_replaced:
                out_new, did = _replace_quoted_span_inplace(out, canon, preferred_idx=None)
                if did:
                    out = out_new
                else:
                    out = f"{out} ({canon})".strip()
        else:
            out_new, did = _replace_quoted_span_inplace(out, canon, preferred_idx=None)
            if did:
                out = out_new
            else:
                canon_parts = canon.split()
                replaced_fuzzy = False
                if len(canon_parts) >= 2:
                    c_words = c_ascii.split()
                    w_len = len(c_words)
                    spans = [
                        (m.start(), m.end(), _strip_vi_accents_plain(m.group(0)).lower())
                        for m in re.finditer(r"[A-Za-zÀ-ỹĐđ0-9.-]+", out)
                    ]
                    best_span: tuple[int, int] | None = None
                    for j in range(len(spans) - w_len + 1):
                        win_words = [sp[2] for sp in spans[j : j + w_len]]
                        diffs = [k for k in range(w_len) if win_words[k] != c_words[k]]
                        exact_matches = w_len - len(diffs)
                        if len(diffs) == 1 and exact_matches >= w_len / 2:
                            d_idx = diffs[0]
                            w_diff = win_words[d_idx]
                            c_diff = c_words[d_idx]
                            # Không cho phép fuzzy ghi đè khi mã số giống khác nhau (vd ĐX14 != ĐX21, ST24 != ST25)
                            if (re.search(r"\d", w_diff) or re.search(r"\d", c_diff)) and re.findall(r"\d+", w_diff) != re.findall(r"\d+", c_diff):
                                continue
                            if _levenshtein_le(w_diff, c_diff, limit=2) or (
                                len(w_diff) >= 4
                                and len(c_diff) >= 4
                                and _levenshtein_le(_vi_phonetic_fold(w_diff), _vi_phonetic_fold(c_diff), limit=1)
                            ):
                                best_span = (spans[j][0], spans[j + w_len - 1][1])
                                break
                    if best_span is not None:
                        rep_canon = _strip_redundant_lua_prefix(out, best_span[0], canon)
                        out = out[: best_span[0]] + rep_canon + out[best_span[1] :]
                        replaced_fuzzy = True
                # Nếu mã giống có chữ số (vd "ST25" trong "Lúa ST25") đã nằm trong câu,
                # mở rộng tại chỗ thành tên chuẩn KG (tránh biến "lá xanh" -> "lá Bưởi da xanh").
                replaced_short = False
                if not replaced_fuzzy and len(canon_parts) >= 2:
                    tail_tok = canon_parts[-1]
                    if re.search(r"\d", tail_tok):
                        pat_short = re.compile(rf"(?<!\w){re.escape(tail_tok)}(?!\w)", re.IGNORECASE)
                        if pat_short.search(out):
                            prefix_tok = canon_parts[0]
                            pat_already_full = re.compile(
                                rf"(?<!\w){re.escape(prefix_tok)}\s+{re.escape(tail_tok)}(?!\w)",
                                re.IGNORECASE,
                            )
                            if not pat_already_full.search(out):
                                out = pat_short.sub(
                                    lambda m, c=canon: _strip_redundant_lua_prefix(m.string, m.start(), c),
                                    out,
                                    count=1,
                                )
                            replaced_short = True
                if not replaced_fuzzy and not replaced_short:
                    out = f"{out} ({canon})".strip()
        out_ascii = _strip_vi_accents_plain(out).lower()
    return out

SYSTEM_NORMALIZE_AND_ROUTE = (
    "[TASK: NORMALIZE_AND_ROUTE]\n"
    "Bạn chuẩn hóa câu hỏi nông học tiếng Việt theo đúng ngữ cảnh câu với nguyên tắc chỉnh sửa tối thiểu: "
    "Nếu câu hỏi đã đúng chính tả và rõ nghĩa, giữ nguyên 100% câu gốc (không tự ý đổi từ đồng nghĩa hay thêm từ mới). "
    "Chỉ sửa lỗi dấu tiếng Việt, lỗi chính tả có dấu, lỗi gõ Telex sót phím, lệch dấu cách và mở rộng viết tắt phổ thông theo đúng ngữ cảnh câu; "
    "tuyệt đối giữ nguyên cực tính phủ định (không, chưa, ít, khác), tên riêng, thương hiệu, thực thể lạ ngoài kho, đơn vị đo và mã kỹ thuật. "
    "Đồng thời tự đánh giá và chọn: "
    "mode (local|global|hybrid), "
    "scope_tier (narrow|balanced|broad) và "
    "top_k là số nguyên số tài liệu truy xuất phù hợp từ 4 đến 30 "
    "(gợi ý bucket: 5 cho local/narrow 1 thực thể/chỉ tiêu đơn; 8 cho local/balanced nhiều chỉ tiêu; 12 cho hybrid/balanced 2-hop/sâu bệnh & thuốc; 20 cho hybrid/broad so sánh nhiều giống/tìm nhất/3-hop; 26 cho global/broad tổng hợp toàn kho). "
    "BẮT BUỘC giữ nguyên ý định câu hỏi gốc (không biến câu hỏi bẫy thành câu khác). "
    'Chỉ trả về DUY NHẤT JSON: {"normalized_query": "...", "mode": "local|global|hybrid", "scope_tier": "narrow|balanced|broad", "top_k": 4..30}.'
)

SCOPE_TIER_BUDGET: dict[str, tuple[int, int]] = {
    "narrow": (6, 16),
    "balanced": (8, 30),
    "broad": (20, 50),
}

_BROAD_CUES: tuple[str, ...] = tuple(
    str(x) for x in (_VI_LEXICON.get("broad_cues") or ())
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


def deterministic_plan_query(query: str, *, embed_fn: Any = None) -> PlannedRoute:
    """Luồng định tuyến tất định dự phòng (chỉ dùng khi không có AI local hoặc AI lỗi/quá tải)."""
    q = (query or "").strip()
    q_norm = _apply_accented_typo_fixes(_dedup_adjacent_lua(q)) if q else ""
    mode = classify_query_mode(q_norm or q, embed_fn=embed_fn)
    qn = norm_vi_key(q_norm or q)
    is_broad = mode == "global" or len(q.split()) >= 18 or any(c in qn for c in _BROAD_CUES)
    if is_broad:
        tier: Literal["narrow", "balanced", "broad"] = "broad"
    else:
        tier = "balanced"
    top_k, max_excerpts = SCOPE_TIER_BUDGET[tier]
    return PlannedRoute(
        original_query=q,
        normalized_query=q_norm,
        mode=mode,
        scope_tier=tier,
        top_k=top_k,
        max_excerpts=max_excerpts,
        used_slm=False,
        fallback_reason="deterministic",
    )


def preserve_query_anchors(
    original_query: str, normalized_query: str, *, trusted_query: str | None = None
) -> str:
    """Anchor-Union (F-49): giữ lại 100% mã giống, con số, tên riêng viết hoa và cụm ngoặc kép từ câu gốc nếu SLM làm rơi/hạ chữ."""
    orig = (original_query or "").strip()
    norm_q = (normalized_query or "").strip()
    if not norm_q:
        return orig

    # Khôi phục chữ hoa đầu cho tên riêng/tên giống và giữ nguyên chữ hoa cho mã giống (PN1, KT7, ĐX14, VN35...)
    orig_words = re.findall(r"[A-Za-zÀ-ỹĐđ0-9.-]+", orig)
    allow_original_casing = not trusted_query or norm_vi_key(trusted_query) == norm_vi_key(orig)
    for w in orig_words[1:] if allow_original_casing else ():
        if len(w) >= 2 and w[0].isupper() and w.lower() != w:
            norm_q = re.sub(rf"(?<!\w){re.escape(w.lower())}(?!\w)", w, norm_q)
    for code_m in re.finditer(r"(?<![A-Za-zÀ-ỹĐđ0-9])([A-ZĐ]{1,5}[-.]?\d+[A-Za-z0-9.-]*)(?![A-Za-zÀ-ỹĐđ0-9])", orig):
        exact_code = code_m.group(1)
        norm_q = re.sub(
            rf"(?<![A-Za-zÀ-ỹĐđ0-9]){re.escape(exact_code)}(?![A-Za-zÀ-ỹĐđ0-9])",
            exact_code,
            norm_q,
            flags=re.IGNORECASE,
        )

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
        # Skip VNI-typed Vietnamese syllables (e.g. "Giong61", "lua1", "co1", "nang8")
        m_vni = re.match(r"^([A-Za-z]{2,7})([1-9]{1,2})$", tok)
        if m_vni:
            pref_v, _digs_v = m_vni.groups()
            _cult_prefs = {"ST", "OM", "DT", "IR", "VN", "TH", "BC", "HD", "TBR", "VNR", "NK", "DK", "LVN", "BM", "CS", "VD", "HT", "LD", "KL", "KT"}
            if pref_v.upper() not in _cult_prefs:
                from wikicrop_kg.local_ai.vi_input_norm import parse_vi_syllable_5slot

                if parse_vi_syllable_5slot(pref_v.lower()) is not None:
                    continue
        if not _already_present(tok) and tok not in missing:
            missing.append(tok)

    orig_nums = _NUM_ANCHOR_RE.findall(orig)
    for num in orig_nums:
        if num not in norm_q and num.replace(",", ".") not in norm_q.replace(",", ".") and num not in missing:
            missing.append(num)

    if not missing:
        return norm_q
    return f"{norm_q} ({', '.join(missing)})".strip()


def _parse_optional_top_k(raw_val: object) -> int | None:
    if isinstance(raw_val, bool) or raw_val is None:
        return None
    val: int | None = None
    if isinstance(raw_val, int):
        val = raw_val
    elif isinstance(raw_val, float):
        if raw_val.is_integer():
            val = int(raw_val)
    elif isinstance(raw_val, str):
        s = raw_val.strip()
        if s.isdigit():
            val = int(s)
    if val is None:
        return None
    return max(4, min(30, val))


def _parse_planner_json(raw_text: str) -> tuple[str, str, str, int | None] | None:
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
    return nq, mode, tier, _parse_optional_top_k(obj.get("top_k"))


_BOT_TAX_RULES_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "botanical_taxonomy_rules.json"


def _load_sci_chem_suffix_re() -> re.Pattern[str]:
    try:
        data = json.loads(_BOT_TAX_RULES_PATH.read_text(encoding="utf-8"))
        sufs = [re.escape(str(s)) for s in (data.get("scientific_chem_suffixes") or ()) if str(s).strip()]
        if sufs:
            return re.compile(r"(?:" + "|".join(sufs) + r")$", re.IGNORECASE)
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return re.compile(r"(?!)", re.IGNORECASE)


_VI_DIACRITIC_RE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)
_SCI_CHEM_SUFFIX_RE = _load_sci_chem_suffix_re()


def _protect_accented_vi_words(orig: str, candidate: str) -> str:
    """Prevent SLM from replacing a valid accented Vietnamese word with a different onset/stem word (e.g. 'nâu' -> 'nghiêng')."""
    if not orig or not candidate or not _VI_DIACRITIC_RE.search(orig):
        return candidate
    orig_toks = orig.split()
    cand_toks = candidate.split()
    if not orig_toks or not cand_toks:
        return candidate
    from wikicrop_kg.local_ai.vi_input_norm import parse_vi_syllable_5slot

    def _keep_or_take(o_raw: str, c_raw: str) -> str:
        m_o = re.match(r"^([^\wÀ-ỹĐđ]*)([\wÀ-ỹĐđ]+)([^\wÀ-ỹĐđ]*)$", o_raw)
        m_c = re.match(r"^([^\wÀ-ỹĐđ]*)([\wÀ-ỹĐđ]+)([^\wÀ-ỹĐđ]*)$", c_raw)
        if not m_o or not m_c:
            return c_raw
        _o_lead, o_core, _o_trail = m_o.groups()
        c_lead, c_core, c_trail = m_c.groups()
        if (
            o_core.lower() != c_core.lower()
            and _VI_DIACRITIC_RE.search(o_core)
            and o_core.isalpha()
            and c_core.isalpha()
        ):
            po = parse_vi_syllable_5slot(o_core)
            pc = parse_vi_syllable_5slot(c_core)
            if po is not None and pc is not None:
                o_onset, o_vbase, _o_mods, _o_tone, o_coda = po
                c_onset, c_vbase, _c_mods, _c_tone, c_coda = pc
                # Allow tone/diacritic tweaks on same syllable or minor 1-char typo fixes (e.g. "đau"->"đâu", "xuất"->"suất"),
                # but reject drastic onset+stem substitutions (e.g. "nâu" -> "nghiêng").
                o_plain = _strip_vi_accents_plain(o_core).lower()
                c_plain = _strip_vi_accents_plain(c_core).lower()
                onset_changed = o_onset != c_onset
                stem_changed = (o_vbase != c_vbase) or (o_coda != c_coda)
                len_diff = abs(len(o_plain) - len(c_plain))
                if onset_changed and stem_changed and (len_diff >= 2 or o_plain[0] == c_plain[0]):
                    kept = o_core
                    if c_core[:1].isupper() and o_core[:1].islower():
                        kept = kept[0].upper() + kept[1:]
                    return f"{c_lead}{kept}{c_trail}"
        return c_raw

    if len(orig_toks) == len(cand_toks):
        return " ".join(_keep_or_take(o_raw, c_raw) for o_raw, c_raw in zip(orig_toks, cand_toks))

    o_keys = [_strip_vi_accents_plain(t).lower() for t in orig_toks]
    c_keys = [_strip_vi_accents_plain(t).lower() for t in cand_toks]
    out_toks: list[str] = []
    matcher = difflib.SequenceMatcher(None, o_keys, c_keys, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            out_toks.extend(cand_toks[j1:j2])
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for o_raw, c_raw in zip(orig_toks[i1:i2], cand_toks[j1:j2]):
                out_toks.append(_keep_or_take(o_raw, c_raw))
        else:
            out_toks.extend(cand_toks[j1:j2])
    return " ".join(out_toks)


_TAXON_PHRASE_RE = re.compile(
    r"\b(họ|bộ|chi)\s+([A-Za-zÀ-ỹĐđ]+(?:\s+[A-Za-zÀ-ỹĐđ]+)?)",
    re.IGNORECASE,
)


_NON_TAXON_AFTER_HEAD: frozenset[str] = frozenset({
    "re", "la", "phan", "tan", "giong", "may", "ung", "nganh", "nhom", "doi", "cuc", "phi", "chi", "mon",
})


def _protect_taxon_phrases(orig: str, candidate: str) -> str:
    """Bảo vệ cụm phân loại 'họ Cà', 'họ Đậu', 'họ Lúa'... trong câu gốc không bị SLM đổi nhầm ('họ Cà' -> 'họ Cải')."""
    if not orig or not candidate:
        return candidate
    out = candidate
    for m in _TAXON_PHRASE_RE.finditer(orig):
        rank_tok = m.group(1)
        head_word = m.group(2).split()[0]
        if not _VI_DIACRITIC_RE.search(head_word) and not head_word[:1].isupper():
            continue
        head_plain = _strip_vi_accents_plain(head_word).lower()
        if rank_tok.lower() in {"bộ", "chi"} and head_plain in _NON_TAXON_AFTER_HEAD:
            continue
        exact_pair = f"{rank_tok} {head_word}"
        if re.search(rf"(?<!\w){re.escape(exact_pair)}(?!\w)", out, re.IGNORECASE):
            continue
        # Tìm cụm "<rank> <word>" tương ứng trong out mà <word> bị rớt dấu hoặc bị đổi sang họ khác (giữ nguyên sửa dấu hợp lệ như "bộ rể" -> "bộ rễ", "họ càm" -> "họ Cam")
        for om in list(re.finditer(rf"(?<!\w){re.escape(rank_tok)}\s+([A-Za-zÀ-ỹĐđ]+)(?!\w)", out, re.IGNORECASE)):
            ow = om.group(1)
            ow_plain = _strip_vi_accents_plain(ow).lower()
            if ow_plain == head_plain:
                if _VI_DIACRITIC_RE.search(ow) or (ow[:1].isupper() and not head_word[:1].isupper()):
                    continue
                out = out[: om.start()] + exact_pair + out[om.end() :]
                break
            if len(head_plain) >= 2 and len(ow_plain) >= 2 and ow_plain[:2] == head_plain[:2] and abs(len(ow_plain) - len(head_plain)) <= 2 and head_word[:1].isupper():
                out = out[: om.start()] + exact_pair + out[om.end() :]
                break
    return out


def _protect_scientific_and_accented_tokens(
    orig: str,
    candidate: str,
    *,
    extra_protected_tokens: set[str] | frozenset[str] | None = None,
) -> str:
    """Khôi phục các từ Latin/hóa chất/ngoại lai trong KG (vd Copper, greening) bị SLM biến dạng sang tiếng Việt hoặc tách 2 từ sai."""
    src_tokens = re.findall(r"[A-Za-zÀ-ỹĐđ]+", orig or "")
    out = (candidate or "").strip()
    if not src_tokens or not out:
        return out
    extra_low = {t.lower() for t in (extra_protected_tokens or ()) if t}
    protected: list[str] = []
    seen_p: set[str] = set()
    for tok in src_tokens:
        if len(tok) < 4 or _VI_DIACRITIC_RE.search(tok):
            continue
        is_sci = tok[0].isupper() or bool(_SCI_CHEM_SUFFIX_RE.search(tok)) or (tok.lower() in extra_low)
        if is_sci and tok.lower() not in seen_p:
            seen_p.add(tok.lower())
            protected.append(tok)
    if not protected:
        return out
    orig_plain_set = {_strip_vi_accents_plain(t).lower() for t in src_tokens}
    out_words = list(re.finditer(r"[A-Za-zÀ-ỹĐđ]+", out))
    out_low_set = {_strip_vi_accents_plain(m.group(0)).lower() for m in out_words}
    covered: list[tuple[int, int]] = []
    replacements: list[tuple[int, int, str]] = []

    def _overlaps(st: int, en: int) -> bool:
        return any(not (en <= cs or st >= ce) for cs, ce in covered)

    for ptok in protected:
        p_low = ptok.lower()
        if p_low in out_low_set:
            continue
        # 1) Ưu tiên sửa lỗi SLM tách 1 từ ngoại lai thành 2 từ (vd 'greening' -> 'green house')
        matched_span: tuple[int, int] | None = None
        for idx_w in range(len(out_words) - 1):
            m1, m2 = out_words[idx_w], out_words[idx_w + 1]
            if _overlaps(m1.start(), m2.end()):
                continue
            w1_plain = _strip_vi_accents_plain(m1.group(0)).lower()
            w2_plain = _strip_vi_accents_plain(m2.group(0)).lower()
            if (
                len(w1_plain) >= 4
                and p_low.startswith(w1_plain)
                and w2_plain not in orig_plain_set
                and (m2.start() - m1.end()) <= 2
            ):
                matched_span = (m1.start(), m2.end())
                break
        # 2) Fallback sửa 1 từ gần nhất cùng độ dài (±2) hoặc prefix >= 4 ký tự
        if matched_span is None:
            for m in out_words:
                if _overlaps(m.start(), m.end()):
                    continue
                w = m.group(0)
                w_plain = _strip_vi_accents_plain(w).lower()
                if abs(len(w_plain) - len(p_low)) > 2 and not (len(w_plain) >= 4 and p_low.startswith(w_plain)):
                    continue
                if (
                    len(w_plain) >= 3
                    and len(p_low) >= 3
                    and w_plain[:3] == p_low[:3]
                    and (w_plain[:4] == p_low[:4] or len(w_plain) <= 6)
                ):
                    matched_span = (m.start(), m.end())
                    break
        if matched_span is not None:
            covered.append(matched_span)
            replacements.append((matched_span[0], matched_span[1], ptok))
    if not replacements:
        return out
    for st, en, rep in sorted(replacements, key=lambda x: -x[0]):
        out = out[:st] + rep + out[en:]
    return out


def _restore_dropped_accents(source_text: str, slm_text: str, *, allow_func_word_correction: bool = False) -> str:
    """Restore Vietnamese diacritics from `source_text` ONLY when the SLM actually dropped an accented occurrence (count-conservation invariant: prevents corrupting 'trong' when 'trồng' already appears in the same sentence)."""
    src = (source_text or "").strip()
    out = (slm_text or "").strip()
    if not src or not out:
        return out
    _plain_func_words = {"do", "cho", "trong", "la", "co", "vao", "ra", "sao", "hay"}
    src_words = re.findall(r"[A-Za-zÀ-ỹĐđ]+", src)
    out_words = re.findall(r"[A-Za-zÀ-ỹĐđ]+", out)

    by_plain_forms: dict[str, set[str]] = {}
    src_accented_counts: dict[str, int] = {}
    for w in src_words:
        if len(w) < 2 or not _VI_DIACRITIC_RE.search(w):
            continue
        wl = w.lower()
        plain = _strip_vi_accents_plain(wl).lower()
        by_plain_forms.setdefault(plain, set()).add(wl)
        src_accented_counts[wl] = src_accented_counts.get(wl, 0) + 1

    out_accented_counts: dict[str, int] = {}
    for w in out_words:
        if len(w) < 2 or not _VI_DIACRITIC_RE.search(w):
            continue
        wl = w.lower()
        out_accented_counts[wl] = out_accented_counts.get(wl, 0) + 1

    # Only restore forms with a strict deficit (e.g. 'xì': src=1, out=0 -> deficit 1; 'trồng': src=1, out=1 -> deficit 0!)
    deficit: dict[str, tuple[str, int]] = {}
    for plain, forms in by_plain_forms.items():
        if len(forms) != 1:
            continue
        if allow_func_word_correction and plain in _plain_func_words:
            continue
        acc = next(iter(forms))
        missing = src_accented_counts.get(acc, 0) - out_accented_counts.get(acc, 0)
        if missing > 0:
            deficit[plain] = (acc, missing)

    if not deficit:
        return out

    def _fix_tok(m: re.Match[str]) -> str:
        tok = m.group(0)
        if len(tok) < 2 or _VI_DIACRITIC_RE.search(tok):
            return tok
        plain = _strip_vi_accents_plain(tok).lower()
        entry = deficit.get(plain)
        if entry is None:
            return tok
        accented, rem = entry
        if rem <= 0 or accented == tok.lower():
            return tok
        deficit[plain] = (accented, rem - 1)
        if tok[0].isupper():
            return accented[:1].upper() + accented[1:]
        return accented

    return re.sub(r"[A-Za-zÀ-ỹĐđ]+", _fix_tok, out)


_PROTECTED_DOMAIN_PHRASES: tuple[str, ...] = tuple(
    str(x) for x in (_VI_LEXICON.get("protected_domain_phrases") or ())
)
_MUST_PRESERVE_INTENT_TERMS: tuple[str, ...] = tuple(
    str(x) for x in (_VI_LEXICON.get("must_preserve_intent_terms") or ())
)


def _restore_corrupted_domain_phrases(orig_and_pre_low: str, candidate: str) -> str:
    """Sửa tại chỗ các cụm thuật ngữ nông học bị SLM biến âm (vd 'Lúa canh' -> 'Luân canh', 'lùn cành' -> 'luân canh')."""
    if not orig_and_pre_low or not candidate:
        return candidate
    out = candidate
    for phrase in _PROTECTED_DOMAIN_PHRASES:
        if phrase not in orig_and_pre_low or phrase in out.lower():
            continue
        p_words = [_strip_vi_accents_plain(w).lower() for w in phrase.split()]
        w_len = len(p_words)
        if w_len < 2:
            continue
        spans = [
            (m.start(), m.end(), m.group(0), _strip_vi_accents_plain(m.group(0)).lower())
            for m in re.finditer(r"[A-Za-zÀ-ỹĐđ]+", out)
        ]
        for j in range(len(spans) - w_len + 1):
            win = spans[j : j + w_len]
            win_plain = [x[3] for x in win]
            exact_hits = sum(1 for a, b in zip(win_plain, p_words) if a == b)
            if exact_hits < 1:
                continue
            if w_len == 2 and exact_hits == 1 and win_plain[1] != p_words[1] and not _levenshtein_le(win_plain[1], p_words[1], limit=2):
                continue
            all_close = True
            for a, b in zip(win_plain, p_words):
                if a == b:
                    continue
                if not (_levenshtein_le(a, b, limit=2) or (a and b and a[0] == b[0] and abs(len(a) - len(b)) <= 2)):
                    all_close = False
                    break
            if not all_close:
                continue
            rep = phrase[:1].upper() + phrase[1:] if win[0][2][:1].isupper() else phrase
            out = out[: win[0][0]] + rep + out[win[-1][1] :]
            break
    return out


class LocalQueryPlanner:
    """Điều phối chuẩn hóa câu hỏi & tự chọn chế độ/phạm vi qua SLM GGUF hoặc fallback tất định."""

    CACHE_MAX_SIZE = 256

    def __init__(
        self,
        backend: LocalSLMBackend | None = None,
        entity_accent_map: dict[str, str] | None = None,
        embed_fn: Any = None,
    ) -> None:
        self.backend = backend
        self._entity_accent_map = entity_accent_map
        self._kg_foreign_tokens: frozenset[str] = self._build_kg_foreign_tokens(entity_accent_map)
        self._embed_fn = embed_fn
        self._cache: OrderedDict[str, PlannedRoute] = OrderedDict()
        self._cache_lock = threading.Lock()

    @staticmethod
    def _build_kg_foreign_tokens(entity_accent_map: dict[str, str] | None) -> frozenset[str]:
        if not entity_accent_map:
            return frozenset()
        from wikicrop_kg.local_ai.vi_input_norm import parse_vi_syllable_5slot

        tokens: set[str] = set()
        for val in entity_accent_map.values():
            for tok in re.findall(r"[A-Za-zÀ-ỹĐđ]+", str(val or "")):
                if len(tok) < 4 or not tok.isascii() or not tok.isalpha():
                    continue
                low = tok.lower()
                if parse_vi_syllable_5slot(low) is None:
                    tokens.add(low)
        return frozenset(tokens)

    def plan(self, query: str, *, cancel_event: threading.Event | None = None) -> PlannedRoute:
        from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

        orig = (query or "").strip()
        if cancel_event is not None and cancel_event.is_set():
            fallback = deterministic_plan_query(orig, embed_fn=self._embed_fn)
            return PlannedRoute(original_query=orig, normalized_query=fallback.normalized_query, mode=fallback.mode, scope_tier=fallback.scope_tier, top_k=fallback.top_k, max_excerpts=fallback.max_excerpts, used_slm=False, fallback_reason="cancelled")
        pre_norm = normalize_vietnamese_input(orig, self._entity_accent_map) if orig else ""
        if pre_norm:
            pre_norm = _apply_accented_typo_fixes(_dedup_adjacent_lua(pre_norm))
        fallback = deterministic_plan_query(pre_norm or orig, embed_fn=self._embed_fn)
        backend_status: dict[str, Any] = {}
        backend_ready = False
        reason = "no_backend" if self.backend is None else "unavailable"
        if orig and self.backend is not None:
            try:
                if hasattr(self.backend, "status"):
                    raw_status = self.backend.status()
                    backend_status = raw_status if isinstance(raw_status, dict) else {}
                backend_ready = bool(self.backend.is_available())
                reason = str(backend_status.get("fallback_reason") or reason)
            except Exception as exc:  # noqa: BLE001 - backend implementations may raise arbitrary runtime errors
                reason = f"backend_status_error:{type(exc).__name__}"
        if not orig or self.backend is None or not backend_ready:
            return PlannedRoute(
                original_query=orig,
                normalized_query=pre_norm or fallback.normalized_query,
                mode=fallback.mode,
                scope_tier=fallback.scope_tier,
                top_k=fallback.top_k,
                max_excerpts=fallback.max_excerpts,
                used_slm=False,
                fallback_reason=reason,
            )

        cache_key = (pre_norm or orig).strip().lower()
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return PlannedRoute(
                    original_query=orig,
                    normalized_query=cached.normalized_query,
                    mode=cached.mode,
                    scope_tier=cached.scope_tier,
                    top_k=cached.top_k,
                    max_excerpts=cached.max_excerpts,
                    used_slm=cached.used_slm,
                    fallback_reason="",
                    latency_ms=0.0,
                )

        version_values = (
            backend_status.get("contract_version"),
            backend_status.get("schema_version"),
            backend_status.get("prompt_version"),
        )
        model_name = str(
            backend_status.get("model_name")
            or getattr(self.backend, "model_name", "")
            or ""
        ).lower()
        explicit_v711 = (
            backend_status.get("is_v711_model") is True
            or any(
                str(value or "").strip().lower().startswith(("7.11", "v7.11", "v711"))
                for value in version_values
            )
            or "v711" in model_name
        )
        legacy = not explicit_v711
        query_for_model = pre_norm or orig
        gen_kwargs: dict[str, Any] = {
            "max_tokens": max(128, int(len(query_for_model) * 1.2) + 128),
            "temperature": 0.0,
            "json_mode": True,
        }
        gen_fn = getattr(self.backend, "generate", None)
        if not callable(gen_fn):
            raw, status, latency_ms = None, "backend_missing_generate", 0.0
        else:
            try:
                sig_params = inspect.signature(gen_fn).parameters
            except (TypeError, ValueError):
                sig_params = {}
            if cancel_event is not None and "cancel_event" in sig_params:
                gen_kwargs["cancel_event"] = cancel_event
            if "lock_wait_s" in sig_params:
                gen_kwargs["lock_wait_s"] = max(2.0, float(getattr(self.backend, "lock_wait_s", 2.0)))
            if "priority" in sig_params:
                gen_kwargs["priority"] = 30
            if legacy:
                system_prompt = SYSTEM_NORMALIZE_AND_ROUTE
                user_prompt = query_for_model
            else:
                system_prompt = SYSTEM_PROMPTS_V711["normalize_and_route"]
                user_prompt = json.dumps({"query": query_for_model}, ensure_ascii=False)
                if "json_schema" in sig_params:
                    gen_kwargs["json_schema"] = JSON_SCHEMAS_V711["normalize_and_route"]
            try:
                raw, status, latency_ms = gen_fn(system_prompt, user_prompt, **gen_kwargs)
            except Exception as exc:  # noqa: BLE001 - backend implementations may raise arbitrary runtime errors
                return PlannedRoute(
                    original_query=orig,
                    normalized_query=pre_norm or fallback.normalized_query,
                    mode=fallback.mode,
                    scope_tier=fallback.scope_tier,
                    top_k=fallback.top_k,
                    max_excerpts=fallback.max_excerpts,
                    used_slm=False,
                    fallback_reason=f"backend_generate_error:{type(exc).__name__}",
                )
        if not raw or status != "ok":
            return PlannedRoute(
                original_query=orig,
                normalized_query=pre_norm or fallback.normalized_query,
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
                original_query=orig,
                normalized_query=pre_norm or fallback.normalized_query,
                mode=fallback.mode,
                scope_tier=fallback.scope_tier,
                top_k=fallback.top_k,
                max_excerpts=fallback.max_excerpts,
                used_slm=False,
                fallback_reason="invalid_planner_json",
                latency_ms=latency_ms,
            )

        norm_q_raw, mode_str, tier_str, ai_top_k = parsed
        # Bảo vệ độ dài câu hỏi chuẩn hóa (tính theo max(len(orig), len(pre_norm)) để không bác bỏ mở rộng viết tắt hợp lệ)
        base_ref_len = max(len(orig), len(pre_norm or ""))
        max_allowed_len = max(48, int(base_ref_len * 1.85) + 28)
        if len(norm_q_raw) > max_allowed_len:
            return PlannedRoute(
                original_query=orig,
                normalized_query=pre_norm or fallback.normalized_query,
                mode=fallback.mode,
                scope_tier=fallback.scope_tier,
                top_k=fallback.top_k,
                max_excerpts=fallback.max_excerpts,
                used_slm=False,
                fallback_reason="planner_output_too_long",
                latency_ms=latency_ms,
            )

        # Nếu pre_norm đã khôi phục dấu tiếng Việt mà SLM lại trả về câu không dấu (kể cả giữ nguyên chuỗi Telex) -> ưu tiên pre_norm
        if (
            pre_norm
            and pre_norm != orig
            and any(ord(ch) > 127 for ch in pre_norm)
            and not any(ord(ch) > 127 for ch in norm_q_raw)
        ):
            norm_q_raw = pre_norm

        # Giữ nguyên cơ chế AI Local sửa chính tả tiếng Việt có dấu ("đau"->"đâu", "năng xuất"->"năng suất"),
        # đồng thời bảo vệ tại chỗ tên khoa học/hóa chất ("Copper", "Solanaceae") và cụm phân loại ("họ Cà", "họ Lúa").
        _orig_already_accented = bool(_VI_DIACRITIC_RE.search(orig))
        _norm_has_accents = bool(_VI_DIACRITIC_RE.search(norm_q_raw))
        accent_kept_q = _restore_dropped_accents(
            pre_norm or orig,
            norm_q_raw,
            allow_func_word_correction=(_orig_already_accented and _norm_has_accents),
        )
        sci_kept_q = _protect_scientific_and_accented_tokens(
            orig,
            accent_kept_q,
            extra_protected_tokens=self._kg_foreign_tokens,
        )
        accent_word_kept_q = _protect_accented_vi_words(orig, sci_kept_q)
        taxon_kept_q = _protect_taxon_phrases(orig, accent_word_kept_q)
        restored_q = restore_kg_entities_from_raw(pre_norm or orig, taxon_kept_q, self._entity_accent_map)
        safe_norm_q = preserve_query_anchors(orig, restored_q, trusted_query=pre_norm)
        safe_norm_q = _apply_accented_typo_fixes(_dedup_adjacent_lua(safe_norm_q))
        # Bảo vệ thương hiệu WikiCrop không bị SLM đổi nhầm sang Wikipedia
        if re.search(r"\bwikip?crop\b", orig, re.IGNORECASE) and not re.search(r"\bwikipedia\b", orig, re.IGNORECASE):
            safe_norm_q = re.sub(r"\bwikipedia\b", "WikiCrop", safe_norm_q, flags=re.IGNORECASE)
        # Bảo vệ các cụm nông học dễ bị SLM 1.7B biến âm tại chỗ trước khi kiểm tra must_term
        orig_and_pre_low = f"{orig} || {pre_norm or ''}".lower()
        safe_norm_q = _restore_corrupted_domain_phrases(orig_and_pre_low, safe_norm_q)
        # Bảo toàn mã giống viết hoa toàn bộ (vd DONA, RI6) — bỏ qua nếu cả câu gõ ALL-CAPS hoặc là viết tắt chuẩn
        _orig_alphas = [c for c in orig if c.isalpha()]
        _is_all_caps_query = bool(_orig_alphas) and (sum(1 for c in _orig_alphas if c.isupper()) / len(_orig_alphas)) >= 0.60
        _excl_acronyms = {
            "NPK", "BVTV", "GPS", "DNA", "RNA", "ATP", "WHO", "FAO", "ĐBSCL", "DBSCL",
            "TNHH", "TGST", "IPM", "PHI", "GAP", "VIETGAP", "GLOBALGAP", "BNN", "BNNPTNT", "BNNMT", "UBND", "HTX",
        }
        _safe_norm_ascii_up = _strip_vi_accents_plain(safe_norm_q).upper()
        for cap_code in ([] if _is_all_caps_query else re.findall(r"(?<![A-Za-zÀ-ỹĐđ0-9])[A-Z]{3,10}(?![A-Za-zÀ-ỹĐđ0-9])", orig)):
            if cap_code in _excl_acronyms:
                continue
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(_strip_vi_accents_plain(cap_code).upper())}(?![A-Za-z0-9])", _safe_norm_ascii_up):
                continue
            if not re.search(rf"(?<![A-Za-zÀ-ỹĐđ0-9]){re.escape(cap_code)}(?![A-Za-zÀ-ỹĐđ0-9])", safe_norm_q, re.IGNORECASE):
                # Nếu SLM ghi đè cụm "<cây> DONA" thành "<cây> Monthrong Thái" -> khôi phục trực tiếp mã gốc
                m_pair = re.search(
                    rf"([A-Za-zÀ-ỹĐđ]+(?:\s+[A-Za-zÀ-ỹĐđ]+)?\s+){re.escape(cap_code)}\b",
                    orig,
                )
                if m_pair:
                    prefix_p = m_pair.group(1).strip()
                    m_corrupt = re.search(
                        rf"({re.escape(prefix_p)}\s+)([A-Za-zÀ-ỹĐđ]+(?:\s+[A-Za-zÀ-ỹĐđ]+)?)",
                        safe_norm_q,
                        re.IGNORECASE,
                    )
                    if m_corrupt and _strip_vi_accents_plain(m_corrupt.group(2)).lower() not in _strip_vi_accents_plain(orig).lower():
                        safe_norm_q = (
                            safe_norm_q[: m_corrupt.start(2)]
                            + cap_code
                            + safe_norm_q[m_corrupt.end(2) :]
                        )
                    else:
                        safe_norm_q = f"{safe_norm_q} ({cap_code})"
                else:
                    safe_norm_q = f"{safe_norm_q} ({cap_code})"
        # F-05b: Bảo toàn từ cực trị "nhất" (vd "ngắn ngày nhất?" không được rơi thành "ngắn ngày?")
        _orig_has_nhat = bool(re.search(r"(?<!\w)(?:nhất|nhat)(?!\w)", f"{orig} || {pre_norm or ''}", re.IGNORECASE))
        _norm_has_nhat = bool(re.search(r"(?<!\w)nhất(?!\w)", safe_norm_q, re.IGNORECASE))
        if _orig_has_nhat and not _norm_has_nhat:
            m_nhat_ctx = re.search(
                r"([^\s,.;:?!]+\s+(?:nhất|nhat))(?=\s|[?!.,;:]|$)",
                f"{orig}",
                re.IGNORECASE,
            )
            inserted_nhat = False
            if m_nhat_ctx:
                _prev_w = re.sub(r"\s+(?:nhất|nhat)$", "", m_nhat_ctx.group(1), flags=re.IGNORECASE).strip()
                if _prev_w and re.search(rf"(?<!\w){re.escape(_prev_w)}(?!\w)", safe_norm_q, re.IGNORECASE):
                    safe_norm_q = re.sub(
                        rf"(?<!\w)({re.escape(_prev_w)})(?!\w)",
                        r"\1 nhất",
                        safe_norm_q,
                        count=1,
                        flags=re.IGNORECASE,
                    )
                    inserted_nhat = True
            if not inserted_nhat:
                if pre_norm and re.search(r"(?<!\w)nhất(?!\w)", pre_norm, re.IGNORECASE) and safe_norm_q == orig:
                    safe_norm_q = pre_norm
                else:
                    safe_norm_q = re.sub(r"(\s*\?+\s*)$", "", safe_norm_q).rstrip() + " nhất" + ("?" if safe_norm_q.strip().endswith("?") else "")
        # Bảo toàn các cụm ý định tiếng Việt tổng quát nếu SLM làm rơi hoặc đổi nghĩa sai
        # (tên thực thể cây/giống/sâu bệnh/địa danh đã được restore_kg_entities_from_raw khôi phục động từ KG)
        for must_term in _MUST_PRESERVE_INTENT_TERMS:
            if must_term.lower() in orig_and_pre_low and must_term.lower() not in safe_norm_q.lower():
                safe_norm_q = f"{safe_norm_q.rstrip().rstrip('?').rstrip()} ({must_term})" + ("?" if safe_norm_q.strip().endswith("?") else "")
        # Khử lặp cụm liền kề do khôi phục tên giống dài (vd "Ngô lai đơn F1 biến đổi gen Ngô lai đơn F1 biến đổi gen NK66")
        safe_norm_q = re.sub(
            r"(\b[A-Za-zÀ-ỹĐđ0-9/]+(?:\s+[A-Za-zÀ-ỹĐđ0-9/]+){1,6})\s+\1\b",
            r"\1",
            safe_norm_q,
            flags=re.IGNORECASE,
        )
        # Khử lắp phụ âm đơn đầu câu của SLM 1.7B (vd "L liệt kê..." -> "Liệt kê...")
        _m_stutter = re.match(
            r"^\s*([BCDĐGHKLMNPQRSTVXbcdđghklmnpqrstvx])\s+(([A-Za-zÀ-ỹĐđ])[a-zà-ỹđ]{1,})\b(.*)$",
            safe_norm_q,
        )
        if (
            _m_stutter
            and _strip_vi_accents_plain(_m_stutter.group(1)).lower()
            == _strip_vi_accents_plain(_m_stutter.group(3)).lower()
            and not re.match(r"^\s*[A-Za-zĐđ]\s+[A-Za-zÀ-ỹĐđ]", orig)
        ):
            _w_head = _m_stutter.group(2)
            _w_cap = (_w_head[0].upper() + _w_head[1:]) if _m_stutter.group(1)[0].isupper() else _w_head
            safe_norm_q = f"{_w_cap}{_m_stutter.group(4)}".strip()
        # Bảo vệ động từ truy vấn mở đầu (vd "Liệt kê" bị SLM 1.7B đổi nhầm thành "Lịch sự")
        _lead_query_verbs = ("liệt kê", "kể tên", "so sánh", "tổng hợp", "phân biệt")
        _src_lead_src = (orig or pre_norm or "").strip()
        for _lv in _lead_query_verbs:
            if re.match(rf"^{re.escape(_lv)}\b", _src_lead_src, re.IGNORECASE):
                if not re.match(rf"^{re.escape(_lv)}\b", safe_norm_q.strip(), re.IGNORECASE):
                    _m_two = re.match(r"^\s*([A-Za-zÀ-ỹĐđ]+\s+[A-Za-zÀ-ỹĐđ]+)\b(.*)$", safe_norm_q)
                    if _m_two:
                        _bad_head = _m_two.group(1)
                        _bad_plain = _strip_vi_accents_plain(_bad_head).lower()
                        _src_plain = _strip_vi_accents_plain(_src_lead_src).lower()
                        if _bad_plain not in _src_plain:
                            _lv_cap = (_lv[:1].upper() + _lv[1:]) if _src_lead_src[:1].isupper() else _lv
                            safe_norm_q = f"{_lv_cap}{_m_two.group(2)}".strip()
                break
        # Tin tưởng quyết định ngữ nghĩa mode, scope_tier & top_k của AI local; chỉ giữ bất biến ngân sách cấu trúc cho global
        eff_tier: Literal["narrow", "balanced", "broad"] = tier_str  # type: ignore[assignment]
        eff_mode: Literal["local", "global", "hybrid"] = mode_str  # type: ignore[assignment]
        if eff_mode == "global":
            eff_tier = "broad"
        if ai_top_k is not None:
            top_k = max(4, min(30, ai_top_k))
            if eff_mode == "global" and top_k < 16:
                top_k = 20
            max_excerpts = min(60, max(12, top_k * 3))
            eff_tier = "broad" if (eff_mode == "global" or top_k >= 16) else ("narrow" if top_k <= 6 else "balanced")
        else:
            top_k, max_excerpts = SCOPE_TIER_BUDGET[eff_tier]
            if eff_mode == "global" and top_k < 16:
                top_k, max_excerpts = SCOPE_TIER_BUDGET["broad"]

        route_out = PlannedRoute(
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
        with self._cache_lock:
            self._cache[cache_key] = route_out
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self.CACHE_MAX_SIZE:
                self._cache.popitem(last=False)
        return route_out

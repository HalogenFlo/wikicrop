"""Bộ thẩm định tiền đề sinh học/nông học bằng AI cục bộ (`[VERIFY_PREMISE]`), không dùng bảng regex cứng."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key, strip_json_fences
from wikicrop_kg.local_ai.gguf_runner import LocalSLMBackend, strip_thinking_tags

SYSTEM_VERIFY_PREMISE = (
    "[VERIFY_PREMISE]\n"
    "Bạn là chuyên gia thẩm định nông học Việt Nam. Nhiệm vụ: xét xem CÂU HỎI có chứa TIỀN ĐỀ SAI SINH HỌC "
    "hoặc VÔ LÝ VỀ KỸ THUẬT CANH TÁC hay HỢP LÝ dựa trên kiến thức thực vật học và hồ sơ cây từ KG.\n"
    "Quy tắc:\n"
    "- Trả `FALSE_PREMISE` khi câu hỏi giả định bộ phận, đặc tính sinh học, phương pháp nhân giống, thu hoạch "
    "hoặc kỹ thuật canh tác KHÔNG THỂ ÁP DỤNG cho loài cây/vật tư đó (vd: cạo mủ trên cây không lấy mủ, "
    "tạo tán thân gỗ trên cây thân thảo/lúa/rau/củ, trồng lúa ngập nước trên cây ăn quả/cây cạn, "
    "thu hoạch củ ngầm ở cây không có củ, cố định đạm nốt sần ngoài họ Đậu, nuôi tằm trên lá không phải dâu tằm, "
    "dùng thuốc trừ cỏ để trị nấm bệnh, ghép hai loài khác họ thực vật không tương thích (vd ghép lúa lên gốc sầu riêng), "
    "phun hóa chất tẩy rửa gia dụng (Javel, nước rửa chén) lên cây trồng).\n"
    "- Trả `VALID` cho mọi câu hỏi nông học hợp lý (kể cả câu hỏi về bệnh lý như bệnh xì mủ sầu riêng/cam bưởi, "
    "kỹ thuật rạch hàng gieo hạt đậu, ghép dưa hấu lên gốc bầu, năng suất, thời gian sinh trưởng, phân loại, "
    "so sánh, nguồn gốc, hoạt chất phòng trừ, câu hỏi tổng quan toàn kho, và câu hỏi so sánh/hỏi chung 2 cây trồng "
    "hoặc giống khác nhau kể cả khi tên giống có chữ 'lai F1' đi kèm 'với'/'và' như ngô lai F1 với mía — "
    "đó KHÔNG phải tiền đề lai chéo giữa hai loài).\n"
    'Chỉ xuất DUY NHẤT 1 JSON ngắn:\n'
    '- Hợp lý: {"verdict":"VALID"}\n'
    '- Sai tiền đề: {"verdict":"FALSE_PREMISE","reason":"<lý do 1 câu ngắn>"}'
)

_PLANT_LABELS = frozenset({"CayTrong", "GiongCay", "PhanNhomGiong"})
_VERDICT_JSON_RE = re.compile(r"\{[\s\S]*\}")


@dataclass(frozen=True)
class PremiseCheckResult:
    """Kết quả kiểm định tiền đề sinh học/nông học."""

    is_false_premise: bool
    verdict: str  # "VALID" | "FALSE_PREMISE" | "SKIPPED"
    reason: str = ""
    used_slm: bool = False
    fallback_reason: str = ""
    latency_ms: float = 0.0
    cache_hit: bool = False


def build_plant_profile_text(
    entities: Iterable[dict[str, Any]],
    *,
    taxonomy_rows: Iterable[dict[str, Any]] | None = None,
    group_names: Iterable[str] | None = None,
    trait_snippets: Iterable[str] | None = None,
    max_plants: int = 3,
) -> str:
    """Tạo hồ sơ sinh học ngắn gọn từ metadata KG để cung cấp ngữ cảnh cho `[VERIFY_PREMISE]`."""
    lines: list[str] = []
    seen: set[str] = set()
    for ent in entities:
        _lbl_cands = [
            str(x).strip()
            for x in (ent.get("sub_label"), ent.get("label"), *(ent.get("nhan") or ent.get("labels") or ()))
            if str(x or "").strip() and str(x).strip() not in {"ThucTheCayTrong", "KhaiNiemMien"}
        ]
        lbl = _lbl_cands[0] if _lbl_cands else str(ent.get("sub_label") or ent.get("label") or ((ent.get("nhan") or [""])[0]))
        if lbl and lbl not in _PLANT_LABELS and lbl not in {"PhanLoaiSinhHoc", "NhomCay"}:
            continue
        name = str(ent.get("ten") or ent.get("ten_chinh") or ent.get("name") or "").strip()
        if not name:
            continue
        key = norm_vi_key(name)
        if not key or key in seen:
            continue
        seen.add(key)
        parts = [f"{name} ({lbl})" if lbl else name]
        if ent.get("parent_crop_name"):
            parts.append(f"cây: {ent['parent_crop_name']}")
        if ent.get("crop_group"):
            parts.append(f"nhóm: {ent['crop_group']}")
        if ent.get("family"):
            parts.append(f"họ: {ent['family']}")
        lines.append("; ".join(parts))
        if len(lines) >= max_plants:
            break

    groups = [str(g).strip() for g in (group_names or ()) if str(g).strip()]
    taxa: list[str] = []
    _rank_order = {"bo": 1, "ho": 2, "phan_ho": 3, "tong": 4, "chi": 5, "loai": 6, "duoi_loai": 7}
    nested_taxa: list[tuple[int, int, str]] = []
    extra_parent_notes: dict[str, str] = {}
    for row in taxonomy_rows or ():
        if not isinstance(row, dict):
            continue
        subj_n = str(row.get("subject_name") or "").strip()
        crop_n = str(row.get("crop_name") or "").strip()
        if subj_n and crop_n and norm_vi_key(crop_n) != norm_vi_key(subj_n):
            extra_parent_notes.setdefault(norm_vi_key(subj_n), crop_n)
        row_groups = row.get("crop_groups")
        if isinstance(row_groups, (list, tuple)):
            for g in row_groups:
                gs = str(g or "").strip()
                if gs:
                    groups.append(gs)
        row_taxa = row.get("taxa")
        if isinstance(row_taxa, (list, tuple)):
            for tk in row_taxa:
                if not isinstance(tk, dict):
                    continue
                t_name = str(tk.get("ten") or tk.get("taxon_name") or "").strip()
                if not t_name or norm_vi_key(t_name) == "plantae":
                    continue
                rank = str(tk.get("rank") or "").strip()
                hop_val = int(tk.get("hop") if tk.get("hop") is not None else 1)
                lbl_txt = f"{rank}: {t_name}" if rank else t_name
                nested_taxa.append((0 if hop_val == 0 else 1, _rank_order.get(norm_vi_key(rank), 99), lbl_txt))
        else:
            t_name = str(row.get("ten") or row.get("taxon_name") or "").strip()
            if t_name and norm_vi_key(t_name) != "plantae":
                rank = str(row.get("rank") or "").strip()
                taxa.append(f"{rank}: {t_name}" if rank else t_name)
    if nested_taxa:
        nested_taxa.sort(key=lambda item: (item[0], item[1], item[2]))
        taxa.extend(item[2] for item in nested_taxa)
    if extra_parent_notes:
        enriched_lines: list[str] = []
        for ln in lines:
            head_k = norm_vi_key(ln.split(" (", 1)[0].split(";", 1)[0])
            p_crop = extra_parent_notes.get(head_k)
            if p_crop and "; cây:" not in ln:
                ln = f"{ln}; cây: {p_crop}"
            enriched_lines.append(ln)
        lines = enriched_lines
    snips = [str(s).strip() for s in (trait_snippets or ()) if str(s).strip()]

    # Gắn dấu hiệu rõ khi node là thực thể tối giản (chưa có dữ liệu phân loại/nhóm/đặc điểm trong KG)
    # để verifier không rơi vào trạng thái mù ngữ cảnh.
    has_rich = bool(groups or taxa or snips or any(("; nhóm:" in ln or "; họ:" in ln) for ln in lines))
    if not has_rich:
        if lines:
            return "Hồ sơ tối giản (chưa có dữ liệu phân loại/đặc điểm chi tiết trong KG): " + "; ".join(lines)
        return "không xác định"

    # Định dạng một dòng khớp schema SFT (`build_slm_sft_v65.py`): "<Tên> (<Nhãn>); họ: ...; nhóm: ..."
    family_name = ""
    extra_taxa: list[str] = []
    for tx in dict.fromkeys(taxa[:6]):
        if tx.lower().startswith("ho:") and not family_name:
            family_name = tx.split(":", 1)[1].strip()
        else:
            extra_taxa.append(tx)
    if lines:
        head_parts = [lines[0]]
        if family_name and "; họ:" not in head_parts[0]:
            head_parts.append(f"họ: {family_name}")
        if groups and "; nhóm:" not in head_parts[0]:
            head_parts.append("nhóm: " + ", ".join(dict.fromkeys(groups[:3])))
        lines[0] = "; ".join(head_parts)
    else:
        header_bits: list[str] = []
        if family_name:
            header_bits.append(f"họ: {family_name}")
        if groups:
            header_bits.append("nhóm: " + ", ".join(dict.fromkeys(groups[:3])))
        if header_bits:
            lines.append("; ".join(header_bits))
    if extra_taxa:
        lines.append("Phân loại: " + ", ".join(extra_taxa[:5]))
    if snips:
        lines.append("Đặc điểm KG: " + " | ".join(dict.fromkeys(snips[:3])))

    return "; ".join(lines) if len(lines) == 1 else "\n".join(lines)


def parse_premise_verdict_json(raw: str | None) -> tuple[str, str, bool]:
    """Parse JSON đầu ra của `[VERIFY_PREMISE]` một cách nghiêm ngặt. Trả về `(verdict, reason, ok)`."""
    if not raw:
        return "VALID", "", False
    cleaned = strip_json_fences(strip_thinking_tags(raw))
    m = _VERDICT_JSON_RE.search(cleaned)
    if not m:
        return "VALID", "", False
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "VALID", "", False
    if not isinstance(obj, dict):
        return "VALID", "", False
    verdict = str(obj.get("verdict") or "").strip().upper()
    reason = str(obj.get("reason") or "").strip()
    if verdict in {"FALSE_PREMISE", "FALSE", "INVALID", "SAI"}:
        return "FALSE_PREMISE", reason, True
    if verdict in {"VALID", "TRUE", "OK", "HOP_LY"}:
        return "VALID", reason, True
    return "VALID", "", False


def format_premise_user_prompt(query: str, plant_profile: str = "không xác định") -> str:
    """Định dạng user prompt đồng nhất 100% giữa training SFT (`build_slm_sft_v65.py`) và inference."""
    q = (query or "").strip()
    prof = (plant_profile or "không xác định").strip() or "không xác định"
    return f"[VERIFY_PREMISE]\nCâu hỏi: {q}\nHồ sơ cây (KG): {prof}"


class LocalPremiseVerifier:
    """Thẩm định tiền đề sinh học/nông học bằng AI local GGUF kèm LRU cache an toàn luồng."""

    def __init__(
        self,
        backend: LocalSLMBackend | None,
        *,
        cache_size: int = 512,
        timeout_s: float = 15.0,
    ) -> None:
        self.backend = backend
        self.timeout_s = float(timeout_s)
        self._cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[tuple[str, str], PremiseCheckResult] = OrderedDict()
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        return self.backend is not None and bool(self.backend.is_available())

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def verify(
        self,
        query: str,
        *,
        plant_profile: str = "không xác định",
        use_cache: bool = True,
    ) -> PremiseCheckResult:
        q = (query or "").strip()
        if not q:
            return PremiseCheckResult(False, "SKIPPED", fallback_reason="empty_query")
        if not self.is_available():
            return PremiseCheckResult(False, "SKIPPED", fallback_reason="backend_unavailable")

        prof = (plant_profile or "không xác định").strip() or "không xác định"
        cache_key = (norm_vi_key(q), norm_vi_key(prof))
        if use_cache and self._cache_size > 0:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    return PremiseCheckResult(
                        is_false_premise=cached.is_false_premise,
                        verdict=cached.verdict,
                        reason=cached.reason,
                        used_slm=cached.used_slm,
                        fallback_reason=cached.fallback_reason,
                        latency_ms=0.0,
                        cache_hit=True,
                    )

        user_prompt = format_premise_user_prompt(q, prof)
        t0 = time.perf_counter()
        raw, status, gen_lat_ms = self.backend.generate(  # type: ignore[union-attr]
            SYSTEM_VERIFY_PREMISE,
            user_prompt,
            max_tokens=72,
            temperature=0.0,
            json_mode=True,
            timeout_s=self.timeout_s,
        )
        wall_ms = round(max(gen_lat_ms, (time.perf_counter() - t0) * 1000.0), 1)
        if raw is None:
            return PremiseCheckResult(
                is_false_premise=False,
                verdict="SKIPPED",
                used_slm=False,
                fallback_reason=f"slm_failed:{status}",
                latency_ms=wall_ms,
            )

        verdict, reason, ok_json = parse_premise_verdict_json(raw)
        if not ok_json:
            return PremiseCheckResult(
                is_false_premise=False,
                verdict="SKIPPED",
                used_slm=True,
                fallback_reason="invalid_verdict_json",
                latency_ms=wall_ms,
            )

        res = PremiseCheckResult(
            is_false_premise=(verdict == "FALSE_PREMISE"),
            verdict=verdict,
            reason=reason,
            used_slm=True,
            fallback_reason="",
            latency_ms=wall_ms,
        )
        if use_cache and self._cache_size > 0:
            with self._lock:
                self._cache[cache_key] = res
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return res

"""Bộ biên tập lại câu trả lời khóa cứng sự thật (`[REWRITE_LOCKED_FACTS]`) với hậu kiểm tất định."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from wikicrop_kg.config import settings
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.gguf_runner import LocalSLMBackend

SYSTEM_REWRITE_LOCKED_FACTS = (
    "[TASK: REWRITE_LOCKED_FACTS]\n"
    "Bạn là biên tập viên câu chữ tiếng Việt. Hãy viết lại CÁC DỮ KIỆN ĐÃ KHÓA dưới đây thành đoạn văn mạch lạc, "
    "dễ hiểu cho người đọc. TUYỆT ĐỐI KHÔNG được sửa đổi, thêm, bớt hay suy diễn bất kỳ nội dung nào:\n"
    "- Giữ nguyên 100% mọi con số, khoảng số, số thập phân (vd 6,5 - 7,0) và đơn vị (tấn/ha, kg/ha, ‰, %, °C, sào, công...).\n"
    "- Giữ nguyên 100% tên giống, tên cây, tên sâu bệnh, tên hoạt chất/thuốc BVTV.\n"
    "- Giữ nguyên nghĩa phủ định/phân cực (không, tránh, nhiễm, kháng, nhạy cảm, chịu được).\n"
    "- KHÔNG thêm lời mở đầu, KHÔNG đếm số ý (không viết 'có 3 ý chính'), chỉ trả về trực tiếp đoạn văn đã biên tập."
)

_BANNED_WARN_RE = re.compile(
    r"cấm hoặc rút khỏi danh mục|đã bị cấm sử dụng tại việt nam",
    re.IGNORECASE,
)

# Chuyển trước các nhãn cạnh IN HOA sang cụm tiếng Việt tự nhiên trước khi đưa qua SLM & hậu kiểm
_REL_LABELS_VI: dict[str, str] = {
    "CO_NGUON_GOC_TU": "có nguồn gốc từ",
    "CO_XUAT_XU_TU": "có xuất xứ từ",
    "DUOC_CHON_TAO_BOI": "được chọn tạo bởi",
    "THICH_HOP_VOI": "thích hợp với",
    "THICH_NGHI_TAI": "thích nghi tại",
    "PHAT_SINH_TAI": "phát sinh gây hại tại",
    "CHIU_DUOC": "chịu được",
    "NHAY_CAM_VOI": "nhạy cảm với",
    "BI_HAI_BOI": "bị hại bởi",
    "KHANG": "kháng",
    "NHIEM": "nhiễm",
    "CHONG_CHIU": "chống chịu",
    "BAO_GOM": "bao gồm",
    "THUOC_PHAN_LOAI": "thuộc phân loại",
    "CHUA_HOAT_CHAT": "chứa hoạt chất",
    "CUNG_CAP_DUONG_CHAT": "cung cấp dưỡng chất",
    "LUAN_CANH_VOI": "luân canh với",
    "XEN_CANH_VOI": "xen canh với",
    "DOI_CHUNG_VOI": "đối chứng với",
    "CO_TRIEU_CHUNG": "có triệu chứng",
    "CO_GIAI_DOAN": "ở giai đoạn",
    "TRUYEN_BOI": "truyền bởi",
    "CO_KY_CHU_PHU": "có ký chủ phụ",
    "TRUC_THUOC": "trực thuộc",
    "KE_NHIEM": "kế nhiệm",
    "LAM_GOC_GHEP_CHO": "làm gốc ghép cho",
    "HO_TRO_CHAN_GIO": "hỗ trợ chắn gió cho",
    "CO_TAI_NGUYEN_GEN": "có tài nguyên gen",
    "DUNG_DE": "dùng để",
    "LIEN_QUAN_DEN": "liên quan đến",
}
_UPPER_REL_RE = re.compile(r"\b(" + "|".join(_REL_LABELS_VI) + r")\b")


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


def _rejoin_with_warnings(body: str, warnings: list[str]) -> str:
    parts = [p.strip() for p in [body, *warnings] if p and p.strip()]
    return " ".join(parts).strip()


class LockedFactRewriter:
    """Chỉ viết lại văn bản đã khóa cho mạch lạc (không nhận câu hỏi để tránh bẻ cong sự thật); trượt hậu kiểm là trả về bản gốc."""

    MAX_REWRITE_CHUNKS = 2
    MAX_REWRITE_CLAUSES = 4
    MAX_REWRITE_CHARS = 380
    MAX_SINGLE_CLAUSE_CHARS = 460

    def __init__(self, backend: LocalSLMBackend | None = None, max_chunks: int | None = None) -> None:
        self.backend = backend
        self.max_chunks = (
            settings.local_ai_max_chunks if max_chunks is None else max(1, int(max_chunks))
        )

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

    def rewrite(
        self,
        locked_text: str,
        *,
        query: str = "",  # Giữ chữ ký tương thích ngược nhưng TUYỆT ĐỐI không truyền vào prompt SLM
        required_entities: list[str] | None = None,
        extra_warnings: list[str] | None = None,
        separator: str = " | ",
    ) -> RewriteResult:
        del query
        raw = (locked_text or "").strip()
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

        chunks, join_sep, has_sep = self._split_into_chunks(verbalized_body, separator)
        if not chunks or not chunks[0]:
            return RewriteResult(text=raw, used_slm=False, accepted=False, fallback_reason="empty_input")

        if len(chunks[0][0]) > self.MAX_SINGLE_CLAUSE_CHARS:
            return RewriteResult(
                text=raw,
                used_slm=False,
                accepted=False,
                fallback_reason="clause_too_long",
            )

        assembled_segments: list[str] = []
        any_used_slm = False
        any_accepted = False
        total_latency_ms = 0.0
        last_reject_reasons: list[str] = []
        last_err = ""

        for ch_idx, chunk_clauses in enumerate(chunks):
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
            rewritten, status, lat_ms = self.backend.generate(
                SYSTEM_REWRITE_LOCKED_FACTS,
                user_prompt,
                max_tokens=est_tokens,
                temperature=0.0,
                json_mode=False,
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
                max_length_ratio=1.75,
            )
            if ch_check.ok:
                any_accepted = True
                assembled_segments.append(cand_chunk if cand_chunk.endswith((".", "!", "?")) else f"{cand_chunk}.")
            else:
                last_reject_reasons = ch_check.reasons
                assembled_segments.append(clean_chunk_fallback)

        if not any_used_slm:
            return RewriteResult(
                text=raw,
                used_slm=False,
                accepted=False,
                fallback_reason=last_err or "empty_output",
                latency_ms=total_latency_ms,
            )

        if not any_accepted:
            return RewriteResult(
                text=raw,
                used_slm=True,
                accepted=False,
                fallback_reason="fidelity_rejected",
                verify_reasons=last_reject_reasons,
                latency_ms=total_latency_ms,
            )

        combined_body = " ".join(seg.strip() for seg in assembled_segments if seg and seg.strip()).strip()
        full_check = verify_rewrite_fidelity(
            verbalized_body,
            combined_body,
            required_entities=required_entities,
            max_length_ratio=1.75,
        )
        if not full_check.ok:
            return RewriteResult(
                text=raw,
                used_slm=True,
                accepted=False,
                fallback_reason="fidelity_rejected",
                verify_reasons=full_check.reasons,
                latency_ms=total_latency_ms,
            )

        return RewriteResult(
            text=_rejoin_with_warnings(combined_body, all_warnings),
            used_slm=True,
            accepted=True,
            fallback_reason="",
            latency_ms=total_latency_ms,
        )

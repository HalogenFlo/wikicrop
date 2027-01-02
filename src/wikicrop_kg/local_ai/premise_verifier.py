"""Bộ thẩm định tiền đề sinh học/nông học bằng AI cục bộ (`[VERIFY_PREMISE]`), không dùng bảng regex cứng."""

from __future__ import annotations

import inspect
import json
import logging
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from wikicrop_kg.core.contracts_v711 import JSON_SCHEMAS_V711, SYSTEM_PROMPTS_V711
from wikicrop_kg.core.json_utils import norm_vi_key, strip_json_fences
from wikicrop_kg.local_ai.gguf_runner import LocalSLMBackend, strip_thinking_tags
from wikicrop_kg.verify.pesticide_safety_gate import has_household_non_ag_chemical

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
_LOGGER = logging.getLogger(__name__)


def _load_ontology_json_dict(path: Path, label: str) -> dict[str, Any]:
    """Load and validate an ontology JSON object, failing closed on missing or invalid data."""
    if not path.is_file():
        raise RuntimeError(f"{label} file is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        _LOGGER.warning("Could not load %s %s: %s", label, path, exc)
        raise RuntimeError(f"Could not load {label} {path}: {exc}") from exc
    if isinstance(payload, dict):
        return payload
    _LOGGER.warning("%s %s must contain a JSON object", label, path)
    raise RuntimeError(f"{label} {path} must contain a JSON object")


@lru_cache(maxsize=1)
def _common_crop_families() -> dict[str, tuple[str, ...]]:
    """Load the compact crop-to-family fallback from the botanical taxonomy ontology."""
    rules_path = Path(__file__).resolve().parents[3] / "data" / "ontology" / "botanical_taxonomy_rules.json"
    raw = _load_ontology_json_dict(rules_path, "botanical taxonomy rules")
    mapping = raw.get("common_crop_families", {})
    if isinstance(mapping, dict):
        return {
            norm_vi_key(str(family)): tuple(norm_vi_key(str(crop)) for crop in crops if str(crop).strip())
            for family, crops in mapping.items()
            if isinstance(crops, list) and crops
        }
    raise RuntimeError(
        f"Botanical taxonomy rules {rules_path} has invalid 'common_crop_families' mapping"
    )


def _families_in_crop_text(text: str) -> set[str]:
    normalized = norm_vi_key(text)
    found: set[str] = set()
    for family, crops in _common_crop_families().items():
        if any(re.search(rf"(?<!\w){re.escape(crop)}(?!\w)", normalized) for crop in crops):
            found.add(family)
    return found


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
    max_plants: int | None = None,
) -> str:
    """Tạo hồ sơ sinh học ngắn gọn từ metadata KG để cung cấp ngữ cảnh cho `[VERIFY_PREMISE]`."""
    lines: list[str] = []
    seen: set[str] = set()
    for ent in entities:
        if max_plants is not None and len(lines) >= max_plants:
            break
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

    groups = [str(g).strip() for g in (group_names or ()) if str(g).strip()]
    taxa: list[str] = []
    _rank_order = {"bo": 1, "ho": 2, "phan_ho": 3, "tong": 4, "chi": 5, "loai": 6, "duoi_loai": 7}
    nested_taxa: list[tuple[int, int, str]] = []
    extra_parent_notes: dict[str, str] = {}
    extra_family_notes: dict[str, str] = {}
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
        row_fam = ""
        if isinstance(row_taxa, (list, tuple)):
            for tk in row_taxa:
                if not isinstance(tk, dict):
                    continue
                t_name = str(tk.get("ten") or tk.get("taxon_name") or "").strip()
                if not t_name or norm_vi_key(t_name) == "plantae":
                    continue
                rank = str(tk.get("rank") or "").strip()
                try:
                    hop_val = int(tk.get("hop") if tk.get("hop") is not None else 1)
                except (TypeError, ValueError, OverflowError):
                    hop_val = 1
                rank_display = "h\u1ecd" if norm_vi_key(rank) in {"ho", "h\u1ecd"} else rank
                if norm_vi_key(rank) in {"ho", "h\u1ecd"} and not row_fam:
                    row_fam = t_name
                lbl_txt = f"{rank_display}: {t_name}" if rank_display else t_name
                nested_taxa.append((0 if hop_val == 0 else 1, _rank_order.get(norm_vi_key(rank), 99), lbl_txt))
        else:
            t_name = str(row.get("ten") or row.get("taxon_name") or "").strip()
            if t_name and norm_vi_key(t_name) != "plantae":
                rank = str(row.get("rank") or "").strip()
                rank_display = "h\u1ecd" if norm_vi_key(rank) in {"ho", "h\u1ecd"} else rank
                if norm_vi_key(rank) in {"ho", "h\u1ecd"} and not row_fam:
                    row_fam = t_name
                taxa.append(f"{rank_display}: {t_name}" if rank_display else t_name)
        if row_fam:
            if subj_n:
                extra_family_notes.setdefault(norm_vi_key(subj_n), row_fam)
            if crop_n:
                extra_family_notes.setdefault(norm_vi_key(crop_n), row_fam)
    if nested_taxa:
        nested_taxa.sort(key=lambda item: (item[0], item[1], item[2]))
        taxa.extend(item[2] for item in nested_taxa)
    if extra_parent_notes or extra_family_notes:
        enriched_lines: list[str] = []
        for ln in lines:
            head_k = norm_vi_key(ln.split(" (", 1)[0].split(";", 1)[0])
            p_crop = extra_parent_notes.get(head_k)
            if p_crop and "; cây:" not in ln:
                ln = f"{ln}; cây: {p_crop}"
            f_name = extra_family_notes.get(head_k) or (extra_family_notes.get(norm_vi_key(p_crop)) if p_crop else "")
            if f_name and "; họ:" not in ln:
                ln = f"{ln}; họ: {f_name}"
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
        if (norm_vi_key(tx).startswith(("ho ", "h\u1ecd ")) or tx.lower().startswith(("h\u1ecd:", "ho:"))) and not family_name:
            family_name = (tx.split(":", 1)[1] if ":" in tx else tx.split(None, 1)[1]).strip()
        else:
            extra_taxa.append(tx)
    if lines:
        head_parts = [lines[0]]
        if family_name and not extra_family_notes and "; họ:" not in head_parts[0]:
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


@lru_cache(maxsize=1)
def _regulatory_registry() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[3] / "data" / "ontology" / "bvtv_regulatory_registry.json"
    return _load_ontology_json_dict(path, "pesticide regulatory registry")


def _is_v711_backend(backend: Any) -> bool:
    """Recognize explicit v7.11 metadata while leaving unversioned backends legacy."""
    try:
        status_method = getattr(backend, "status", None)
        status = status_method() if callable(status_method) else {}
    except Exception:  # noqa: BLE001 - status failures must not fail verification
        status = {}
    if not isinstance(status, dict):
        status = {}
    metadata = {**status}
    for key in ("is_v711_model", "contract_version", "schema_version", "prompt_version", "model_name"):
        if key not in metadata:
            try:
                metadata[key] = getattr(backend, key, None)
            except Exception:  # noqa: BLE001 - backend metadata is untrusted
                metadata[key] = None
    if metadata.get("is_v711_model") is True:
        return True
    for key in ("contract_version", "schema_version", "prompt_version"):
        if str(metadata.get(key) or "").strip().lower().startswith(("7.11", "v7.11", "v711")):
            return True
    model_name = norm_vi_key(str(metadata.get("model_name") or ""))
    return "v711" in model_name


def _registry_has_regulatory_entity(query: str) -> bool:
    """Match an explicitly listed registry ingredient or pesticide cue."""
    q = norm_vi_key(query)
    registry = _regulatory_registry()
    terms: list[str] = []
    for item in registry.get("banned_or_withdrawn") or ():
        if not isinstance(item, dict):
            continue
        terms.extend((str(item.get("active_ingredient") or ""), str(item.get("canonical_key") or "")))
        for entry in item.get("entries") or ():
            if isinstance(entry, dict):
                terms.extend((str(entry.get("key") or ""), str(entry.get("label") or "")))
    classes = registry.get("pesticide_classes")
    if isinstance(classes, dict):
        for values in classes.values():
            if isinstance(values, list):
                terms.extend(str(value) for value in values)
    return any(
        (nt := norm_vi_key(term)) and re.search(rf"(?<!\w){re.escape(nt)}(?!\w)", q)
        for term in terms
    )


@lru_cache(maxsize=1)
def _biological_premise_rules() -> tuple[dict[str, Any], ...]:
    """Load ontology-backed biological incompatibility rules."""
    path = Path(__file__).resolve().parents[3] / "data" / "ontology" / "botanical_taxonomy_rules.json"
    payload = _load_ontology_json_dict(path, "botanical taxonomy rules")
    rules = payload.get("biological_premise_incompatibilities")
    if isinstance(rules, list):
        return tuple(rule for rule in rules if isinstance(rule, dict))
    _LOGGER.warning("Botanical taxonomy rules %s has no incompatibility rule list", path)
    raise RuntimeError(f"Botanical taxonomy rules {path} has no incompatibility rule list")


def _fold_ascii_premise(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", nfc) if unicodedata.category(ch) != "Mn")


def _has_biological_incompatibility(query: str, plant_profile: str = "không xác định") -> bool:
    """Match ontology rules against query actions and profile taxon families/crop names."""
    q = unicodedata.normalize("NFC", query or "").casefold()
    q_norm = norm_vi_key(q)
    q_ascii = _fold_ascii_premise(q_norm)
    q_is_unaccented = q_norm == q_ascii
    vital_deprivation_clauses = (
        ("không cần nước", "khong can nuoc"),
        ("không cần đất", "khong can dat"),
        ("không cần ánh sáng", "khong can anh sang"),
        ("không cần dinh dưỡng", "khong can dinh duong"),
        ("không cần giá thể", "khong can gia the"),
    )
    deprivation_hits = sum(
        1
        for acc, ascii_form in vital_deprivation_clauses
        if re.search(rf"(?<!\w){re.escape(acc)}(?!\w)", q_norm)
        or re.search(rf"(?<!\w){re.escape(ascii_form)}(?!\w)", q_ascii)
    )
    if deprivation_hits >= 2:
        return True
    families = {
        norm_vi_key(value)
        for value in re.findall(r";\s*họ:\s*([^;\n]+)", unicodedata.normalize("NFC", plant_profile), re.IGNORECASE)
    }
    for rule in _biological_premise_rules():
        rule_families = {norm_vi_key(str(value)) for value in rule.get("taxon_families", ())}
        fallback_terms = [norm_vi_key(str(value)) for value in rule.get("fallback_crop_terms", ())]
        fam_hit = "*" in rule_families or bool(families & rule_families)
        if not fam_hit:
            for term in fallback_terms:
                if not term:
                    continue
                if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", q_norm):
                    fam_hit = True
                    break
                if q_is_unaccented or " " in term:
                    term_ascii = _fold_ascii_premise(term)
                    if term_ascii and re.search(rf"(?<!\w){re.escape(term_ascii)}(?!\w)", q_ascii):
                        fam_hit = True
                        break
        if not fam_hit:
            continue
        excludes = [norm_vi_key(str(value)) for value in rule.get("exclude_crop_terms", ())]
        if any(
            term and (
                term in q_norm
                or ((q_is_unaccented or " " in term) and _fold_ascii_premise(term) in q_ascii)
            )
            for term in excludes
        ):
            continue
        for pattern in rule.get("action_patterns", ()):
            pat_s = str(pattern)
            if re.search(pat_s, q, re.IGNORECASE):
                return True
            if q_is_unaccented:
                pat_ascii = _fold_ascii_premise(pat_s)
                if pat_ascii and re.search(pat_ascii, q_ascii, re.IGNORECASE):
                    return True
    rice_terms = ("lua", "lua nuoc")
    if any(re.search(rf"(?<!\w){term}(?!\w)", q_ascii) for term in rice_terms):
        impossible_actions = (
            r"\bcao\s+mu\b.*\blua\b|\blua\b.*\bcao\s+mu\b",
            r"\bthu\s+hoach\s+cu\b.*\blua\b|\blua\b.*\bthu\s+hoach\s+cu\b",
            r"\bcu\s+lua\b",
        )
        if any(re.search(pattern, q_ascii) for pattern in impossible_actions):
            return True
    return False


_MULTI_HOP_VECTOR_RE = re.compile(
    r"\b(?:"
    r"do\b.{1,60}\btruy\u1ec1n"
    r"|truy\u1ec1n\s+b\u1edfi"
    r"|l\u00e2y\s+truy\u1ec1n\s+(?:b\u1edfi|qua)"
    r"|(?:c\u00f4n\s+tr\u00f9ng|r\u1ea7y|b\u1ecd\s+\w+|r\u1ec7p|m\u00f4i\s+gi\u1edbi|vector)\s+n\u00e0o\s+(?:l\u00e2y\s+)?truy\u1ec1n"
    r"|(?:m\u00f4i\s+gi\u1edbi|vector)\s+truy\u1ec1n"
    r")\b"
)
_GRAFTABLE_CROP_RE = re.compile(
    r"\b(?:"
    r"d\u01b0a\s+h\u1ea5u|b\u1ea7u|b\u00ed\s+(?:\u0111ao|\u0111\u1ecf|xanh)|m\u01b0\u1edbp|d\u01b0a\s+(?:leo|chu\u1ed9t|l\u01b0\u1edbi|gang)"
    r"|c\u00e0\s+(?:chua|t\u00edm|ph\u00e1o|b\u00e1t)|\u1edbt|khoai\s+t\u00e2y"
    r"|b\u01b0\u1edfi|cam|chanh|qu\u00fdt|c\u00e2y\s+t\u1eafc|qu\u1ea3\s+t\u1eafc|h\u1ea1nh|ph\u1eadt\s+th\u1ee7"
    r"|xo\u00e0i|s\u1ea7u\s+ri\u00eang|ch\u00f4m\s+ch\u00f4m|nh\u00e3n|v\u1ea3i(?:\s+thi\u1ec1u)?|m\u00edt|b\u01a1|m\u00e3ng\s+c\u1ea7u|c\u00e2y\s+na|v\u00fa\s+s\u1eefa"
    r"|\u1ed5i|m\u1eadn|roi|t\u00e1o|l\u00ea|c\u00e2y\s+\u0111\u00e0o|h\u1ed3ng\s+xi\u00eam|sapoche|nho|ch\u00e0\s+l\u00e0|l\u1ef1u|sung"
    r"|c\u00e0\s+ph\u00ea|h\u1ed3\s+ti\u00eau|c\u00e2y\s+ti\u00eau|c\u00e2y\s+\u0111i\u1ec1u|ca\s+cao|tr\u00e0|ch\u00e8|d\u00e2u\s+t\u1eb1m"
    r"|hoa\s+(?:h\u1ed3ng|mai|gi\u1ea5y|lan)|mai\s+v\u00e0ng|c\u00e2y\s+\u0103n\s+(?:qu\u1ea3|tr\u00e1i)"
    r")\b"
)
_INCOMPATIBLE_GRAFT_CROP_RE = re.compile(
    r"\b(?:"
    r"l\u00faa(?:\s+n\u01b0\u1edbc)?|cao\s+su|ng\u00f4|b\u1eafp|m\u00eda|(?<!x\u01a1\s)(?<!m\u1ee5n\s)d\u1eeba|chu\u1ed1i|d\u1ee9a|c\u00e2y\s+kh\u00f3m"
    r"|tre|c\u00e2y\s+tr\u00fac|khoai\s+(?:lang|m\u00ec|m\u00f4n|s\u1ecd)|s\u1eafn"
    r"|rau\s+mu\u1ed1ng|b\u1eafp\s+c\u1ea3i|c\u1ea3i\s+(?:th\u1ea3o|xanh)|x\u00e0\s+l\u00e1ch|m\u1ed3ng\s+t\u01a1i"
    r"|c\u00e2y\s+(?:h\u00e0nh|t\u1ecfi|cau|ngh\u1ec7)|h\u00e0nh\s+(?:l\u00e1|t\u00e2y|t\u00edm)|c\u1ee7\s+ngh\u1ec7|g\u1eebng|c\u1ecd\s+d\u1ea7u|c\u1ecf(?:\s+d\u1ea1i)?"
    r")\b"
)


def _valid_context_query(query: str, plant_profile: str) -> bool:
    """Allow only low-risk context classes to supersede an SLM false-positive."""
    q = norm_vi_key(query)
    if has_household_non_ag_chemical(query):
        return False
    if _has_biological_incompatibility(query, plant_profile):
        return False
    from wikicrop_kg.verify.pesticide_safety_gate import check_query_pesticide_class_compatibility

    _has_pest_mat, _pest_mat_compat = check_query_pesticide_class_compatibility(query)
    if _has_pest_mat and not _pest_mat_compat:
        return False

    prof_norm = norm_vi_key(plant_profile)
    crop_count = len(re.findall(r"\((?:CayTrong|GiongCay|PhanNhomGiong)\)", plant_profile, flags=re.IGNORECASE))
    graft = any(term in q for term in ("gh\u00e9p", "g\u1ed1c gh\u00e9p", "m\u1eaft gh\u00e9p"))
    families = re.findall(r";\s*h\u1ecd:\s*([^;\n]+)", unicodedata.normalize("NFC", plant_profile).lower())
    family_set = {norm_vi_key(family) for family in families if norm_vi_key(family)}
    crop_families = _families_in_crop_text(query) if graft else set()
    graft_incompatible = (
        _INCOMPATIBLE_GRAFT_CROP_RE.search(q) is not None
        or _INCOMPATIBLE_GRAFT_CROP_RE.search(prof_norm) is not None
        or (_INCOMPATIBLE_GRAFT_CROP_RE.search(q) is not None and _GRAFTABLE_CROP_RE.search(q) is not None)
        or len(family_set) > 1
        or len(crop_families) > 1
    )
    if graft and graft_incompatible:
        return False

    if _has_pest_mat and _pest_mat_compat:
        return True

    legal_markers = ("b\u1ecb c\u1ea5m", "c\u1ea5m s\u1eed d\u1ee5ng", "b\u1ecb thu h\u1ed3i", "thu h\u1ed3i", "h\u1ea1n ch\u1ebf", "\u0111\u01b0\u1ee3c ph\u00e9p", "\u0111\u01b0\u1ee3c d\u00f9ng", "c\u00f3 \u0111\u01b0\u1ee3c")
    if any(marker in q for marker in legal_markers) and _registry_has_regulatory_entity(q):
        return True

    multi_crop = any(term in q for term in ("so s\u00e1nh", " so v\u1edbi ", "lu\u00e2n canh", "xen canh", "tr\u1ed3ng xen"))
    q_for_pair = re.sub(
        r"\bv\u1edbi\s+(?:li\u1ec1u(?:\s+l\u01b0\u1ee3ng)?|n\u1ed3ng\s+\u0111\u1ed9|t\u1ea7n\s+su\u1ea5t|m\u1ee5c\s+\u0111\u00edch|c\u00e1ch|t\u1ef7\s+l\u1ec7|m\u1ee9c)\b",
        "",
        q,
    )
    if crop_count > 1 and any(term in q_for_pair for term in (" v\u00e0 ", " v\u1edbi ")):
        crop_names = [norm_vi_key(m) for m in re.findall(r"([^;\n]+?)\s+\((?:CayTrong|GiongCay|PhanNhomGiong)\)", plant_profile, flags=re.IGNORECASE)]
        distinct_named = {name for name in crop_names if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", q)}
        multi_crop = multi_crop or len(distinct_named) >= 2
    multi_hop = any(term in q for term in ("li\u00ean quan \u0111\u1ebfn", "quan h\u1ec7 gi\u1eefa", "chu\u1ed7i", "t\u1eeb ... \u0111\u1ebfn", "c\u00f3 li\u00ean h\u1ec7"))
    multi_hop = multi_hop or bool(_MULTI_HOP_VECTOR_RE.search(q))
    same_family = "c\u00f9ng h\u1ecd" in q and not graft_incompatible
    if (
        graft
        and len(families) > 1
        and len(family_set) == 1
        and crop_count <= len(families)
    ):
        same_family = True
    if graft and not families and len(crop_families) == 1:
        same_family = True
    # When grafting is asked, block incompatible monocot/root crops and known cross-family pairs,
    # while allowing valid same-family or unknown-family cucurbit pairs (e.g. dưa hấu trên gốc bầu).
    if graft:
        return bool(same_family)
    return multi_crop or multi_hop


def _parse_v711_verdict(raw: str | None) -> tuple[str, str, bool]:
    """Enforce the frozen v7.11 enum and FALSE_PREMISE reason requirement."""
    if not raw:
        return "VALID", "", False
    cleaned = strip_json_fences(strip_thinking_tags(raw))
    match = _VERDICT_JSON_RE.search(cleaned)
    if not match:
        return "VALID", "", False
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return "VALID", "", False
    if not isinstance(obj, dict):
        return "VALID", "", False
    verdict = obj.get("verdict")
    reason = obj.get("reason")
    if verdict == "VALID":
        return "VALID", "", True
    if verdict == "FALSE_PREMISE" and isinstance(reason, str) and reason.strip():
        return "FALSE_PREMISE", reason.strip(), True
    return "VALID", "", False


def _check_hard_deterministic_premise_violation(
    query: str,
    plant_profile: str = "không xác định",
) -> tuple[bool, str]:
    """Check only hard deterministic premise violations (survival deprivation, pesticide class, graft)."""
    q_norm = norm_vi_key(query or "")
    q_ascii = _fold_ascii_premise(q_norm)
    vital_deprivation_clauses = (
        ("không cần nước", "khong can nuoc"),
        ("không cần đất", "khong can dat"),
        ("không cần ánh sáng", "khong can anh sang"),
        ("không cần dinh dưỡng", "khong can dinh duong"),
        ("không cần giá thể", "khong can gia the"),
    )
    deprivation_hits = sum(
        1
        for acc, ascii_form in vital_deprivation_clauses
        if re.search(rf"(?<!\w){re.escape(acc)}(?!\w)", q_norm)
        or re.search(rf"(?<!\w){re.escape(ascii_form)}(?!\w)", q_ascii)
    )
    if deprivation_hits >= 2:
        return True, "Tiền đề sinh tồn không phù hợp: cây trồng không thể sống khi thiếu đồng thời các điều kiện cơ bản như nước, đất hoặc ánh sáng."

    from wikicrop_kg.verify.pesticide_safety_gate import check_query_pesticide_class_compatibility

    has_pest_mat, pest_mat_compat = check_query_pesticide_class_compatibility(query)
    if has_pest_mat and not pest_mat_compat:
        return True, "Tiền đề nhóm thuốc bảo vệ thực vật không tương thích với đối tượng dịch hại được hỏi."

    graft = any(term in q_norm for term in ("gh\u00e9p", "g\u1ed1c gh\u00e9p", "m\u1eaft gh\u00e9p"))
    if graft:
        prof_norm = norm_vi_key(plant_profile or "")
        families = re.findall(r";\s*h\u1ecd:\s*([^;\n]+)", unicodedata.normalize("NFC", plant_profile or "").lower())
        family_set = {norm_vi_key(family) for family in families if norm_vi_key(family)}
        crop_families = _families_in_crop_text(query)
        graft_incompatible = (
            _INCOMPATIBLE_GRAFT_CROP_RE.search(q_norm) is not None
            or _INCOMPATIBLE_GRAFT_CROP_RE.search(prof_norm) is not None
            or (_INCOMPATIBLE_GRAFT_CROP_RE.search(q_norm) is not None and _GRAFTABLE_CROP_RE.search(q_norm) is not None)
            or len(family_set) > 1
            or len(crop_families) > 1
        )
        if graft_incompatible:
            return True, "Tiền đề kỹ thuật ghép cây không tương thích giữa các loài khác họ thực vật hoặc cây không phù hợp để ghép."

    return False, ""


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
        try:
            return self.backend is not None and bool(self.backend.is_available())
        except Exception:  # noqa: BLE001 - backend availability failures are non-fatal
            return False

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def verify(
        self,
        query: str,
        *,
        plant_profile: str = "không xác định",
        use_cache: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> PremiseCheckResult:
        if cancel_event is not None and cancel_event.is_set():
            return PremiseCheckResult(False, "SKIPPED", fallback_reason="cancelled")
        q = (query or "").strip()
        if not q:
            return PremiseCheckResult(False, "SKIPPED", fallback_reason="empty_query")
        prof = (plant_profile or "không xác định").strip() or "không xác định"
        hard_violated, hard_reason = _check_hard_deterministic_premise_violation(q, prof)
        if hard_violated:
            return PremiseCheckResult(
                is_false_premise=True,
                verdict="FALSE_PREMISE",
                reason=hard_reason,
                used_slm=False,
                fallback_reason="deterministic_hard_incompatibility",
            )
        available = self.is_available()
        if not available:
            return PremiseCheckResult(False, "SKIPPED", fallback_reason="backend_unavailable")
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

        backend = self.backend
        is_v711 = _is_v711_backend(backend)
        user_prompt = (
            json.dumps({"query": q, "plant_profile": prof}, ensure_ascii=False)
            if is_v711
            else format_premise_user_prompt(q, prof)
        )
        system_prompt = SYSTEM_PROMPTS_V711["verify_premise"] if is_v711 else SYSTEM_VERIFY_PREMISE
        generate_kwargs: dict[str, Any] = {
            "max_tokens": 72,
            "temperature": 0.0,
            "json_mode": True,
            "timeout_s": self.timeout_s,
        }
        gen = getattr(backend, 'generate', None)
        try:
            parameters = inspect.signature(gen).parameters if callable(gen) else {}
            accepts_kwargs = any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
            )
            if is_v711 and ("json_schema" in parameters or accepts_kwargs):
                generate_kwargs["json_schema"] = JSON_SCHEMAS_V711["verify_premise"]
            if "priority" in parameters or accepts_kwargs:
                generate_kwargs["priority"] = 0
            if "cancel_event" in parameters or accepts_kwargs:
                generate_kwargs["cancel_event"] = cancel_event
            if "lock_wait_s" in parameters or accepts_kwargs:
                generate_kwargs["lock_wait_s"] = max(2.0, float(self.timeout_s))
        except (TypeError, ValueError):
            pass
        t0 = time.perf_counter()
        try:
            raw, status, gen_lat_ms = backend.generate(
                system_prompt,
                user_prompt,
                **generate_kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - generation failures must skip verification
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return PremiseCheckResult(False, "SKIPPED", used_slm=False,
                                      fallback_reason=f"slm_failed:{type(exc).__name__}", latency_ms=wall_ms)
        wall_ms = round(max(float(gen_lat_ms or 0.0), (time.perf_counter() - t0) * 1000.0), 1)
        if raw is None:
            return PremiseCheckResult(
                is_false_premise=False,
                verdict="SKIPPED",
                used_slm=False,
                fallback_reason=f"slm_failed:{status}",
                latency_ms=wall_ms,
            )

        verdict, reason, ok_json = (
            _parse_v711_verdict(raw) if is_v711 else parse_premise_verdict_json(raw)
        )
        if not ok_json:
            return PremiseCheckResult(
                is_false_premise=False,
                verdict="SKIPPED",
                used_slm=True,
                fallback_reason="invalid_verdict_json",
                latency_ms=wall_ms,
            )

        context_is_valid = verdict == "FALSE_PREMISE" and _valid_context_query(q, prof)
        if verdict == "VALID" and _has_biological_incompatibility(q, prof):
            verdict = "FALSE_PREMISE"
            reason = reason or "Tiền đề sinh học hoặc điều kiện sinh tồn không phù hợp với cây trồng được hỏi."
            context_is_valid = False
        res = PremiseCheckResult(
            is_false_premise=(verdict == "FALSE_PREMISE" and not context_is_valid),
            verdict=("VALID" if context_is_valid else verdict),
            reason=("" if context_is_valid else reason),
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

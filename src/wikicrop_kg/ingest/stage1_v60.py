"""Làm sạch dữ liệu nguồn Stage 1 cho WikiCrop-KG v6.0 (`data/stage1_v60/`)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import content_hash

# 6 trang sạch có lỗi 1 dòng TenLoai sai trong infobox + trang 351 (Mận Tam Hoa).
FIXED_INFOBOX_TAXON_BY_PAGE_ID: dict[int, dict[str, str]] = {
    863: {"TenLoai": "Camelina sativa"},
    864: {"TenLoai": "Sinapis alba"},
    323: {"TenLoai": "Mentha × piperita"},
    324: {"TenLoai": "Mentha spicata"},
    374: {"TenLoai": "Artocarpus integer"},
    391: {"TenLoai": "Vigna unguiculata"},
    351: {
        "Bo": "Rosales",
        "Ho": "Rosaceae",
        "Chi": "Prunus",
        "TenLoai": "Prunus salicina",
    },
}

# 3 trang bị copy-paste trùng bài gốc -> neo về trang chuẩn thay vì làm bẩn chủ thể sai.
COPY_PASTE_PAGE_REANCHOR: dict[int, dict[str, Any]] = {
    245: {"canonical_page_id": 244, "canonical_title": "Mía ROC27"},
    331: {"canonical_page_id": 330, "canonical_title": "Chuối Cau"},
    382: {"canonical_page_id": 380, "canonical_title": "Ổi Đài Loan"},
}

_DROPPED_INFOBOX_KEYS = frozenset({
    "hinh",
    "motahinh",
    "image",
    "caption",
    "file",
})

_INFOBOX_KEY_LABELS: dict[str, str] = {
    "tencaytrong": "Cây trồng",
    "tengiong": "Giống",
    "magiong": "Mã giống",
    "gioi": "Giới",
    "nganh": "Ngành",
    "lop": "Lớp",
    "bo": "Bộ",
    "ho": "Họ",
    "chi": "Chi",
    "tenloai": "Loài",
    "loai": "Loài",
    "loaigiong": "Loại giống",
    "xuatxu": "Xuất xứ",
    "nhomcay": "Nhóm cây",
    "phannhom": "Phân nhóm",
    "tenkhoahoc": "Tên khoa học",
    "tenkhac": "Tên khác",
    "vungtrong": "Vùng trồng",
}

_FAMILY_TO_ORDER: dict[str, str] = {
    "poaceae": "Poales",
    "gramineae": "Poales",
    "fabaceae": "Fabales",
    "leguminosae": "Fabales",
    "rutaceae": "Sapindales",
    "musaceae": "Zingiberales",
    "cucurbitaceae": "Cucurbitales",
    "solanaceae": "Solanales",
    "brassicaceae": "Brassicales",
    "cruciferae": "Brassicales",
    "anacardiaceae": "Sapindales",
    "malvaceae": "Malvales",
    "arecaceae": "Arecales",
    "palmae": "Arecales",
    "myrtaceae": "Myrtales",
    "sapindaceae": "Sapindales",
    "convolvulaceae": "Solanales",
    "pedaliaceae": "Lamiales",
    "asteraceae": "Asterales",
    "compositae": "Asterales",
    "lamiaceae": "Lamiales",
    "labiatae": "Lamiales",
    "rosaceae": "Rosales",
    "moraceae": "Rosales",
    "euphorbiaceae": "Malpighiales",
    "polygonaceae": "Caryophyllales",
    "bromeliaceae": "Poales",
    "clusiaceae": "Malpighiales",
    "guttiferae": "Malpighiales",
    "dioscoreaceae": "Dioscoreales",
    "annonaceae": "Magnoliales",
    "apiaceae": "Apiales",
    "umbelliferae": "Apiales",
    "amaryllidaceae": "Asparagales",
    "commelinaceae": "Commelinales",
    "araceae": "Alismatales",
}


def fix_broken_order_from_family(infobox: dict[str, Any] | None) -> tuple[dict[str, Any], bool]:
    """Tự động sửa lỗi infobox `Bo` bị điền nhầm tên Họ thực vật (*aceae) sang Bộ chuẩn ICN."""
    if not isinstance(infobox, dict):
        return {}, False
    out = dict(infobox)
    bo_val = str(out.get("Bo") or "").strip()
    ho_val = str(out.get("Ho") or "").strip()
    bo_low = bo_val.lower()
    ho_low = ho_val.lower()
    if bo_low.endswith("aceae") or bo_low in _FAMILY_TO_ORDER:
        correct_order = _FAMILY_TO_ORDER.get(bo_low) or _FAMILY_TO_ORDER.get(ho_low)
        if correct_order:
            out["Bo"] = correct_order
            return out, True
    return out, False

_IMAGE_FILENAME_RE = re.compile(
    r"\S+\.(?:png|jpe?g|gif|webp|svg|bmp)\b",
    re.IGNORECASE,
)
_RAW_KEY_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\s*:\s*(.*)$")
_TRUE_OCR_ZERO_C_RE = re.compile(r"(?<![\dA-Za-z])0\s*(?:(?:°|º|[Oo])\s*[Cc]|C)\b")
_EXTENDED_OCR_O_C_RE = re.compile(r"\b\d{1,3}\s*(?:[-\u2013\u2014]\s*\d{1,3}\s*)?[oO]\s*[Cc]\b")
_EXTENDED_OCR_BIG_C_RE = re.compile(r"\b(?:260|330|350|400|540)\s*C\b")
_EXTENDED_OCR_BRIX_RE = re.compile(
    r"\b180\s*(?:đến|[-\u2013\u2014])\s*240\s*(?:độ\s*)?Brix\b",
    re.IGNORECASE,
)


def _is_dropped_infobox_key(key: str) -> bool:
    low = key.strip().lower()
    return low in _DROPPED_INFOBOX_KEYS or low.startswith("khongphanloai")


def _strip_image_filenames(text: str) -> str:
    cleaned = _IMAGE_FILENAME_RE.sub("", text or "")
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def clean_infobox_summary_v60(infobox: dict[str, Any] | None, raw_text: str) -> str:
    """Loại bỏ khóa kỹ thuật/giao diện thô và tên tệp ảnh, giữ lại thông tin phân loại và xuất xứ sạch."""
    items: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    extra_lines: list[str] = []

    def _add_kv(key: str, value: Any) -> None:
        raw_key = str(key or "").strip()
        if not raw_key or _is_dropped_infobox_key(raw_key):
            return
        low = raw_key.lower()
        val = _strip_image_filenames(str(value or ""))
        if not val or val in {"-", "—", "Chưa xác định"}:
            return
        if low in seen_keys:
            return
        seen_keys.add(low)
        label = _INFOBOX_KEY_LABELS.get(low, raw_key)
        items.append((label, val))

    if isinstance(infobox, dict):
        for k, v in infobox.items():
            _add_kv(k, v)

    for raw_line in (raw_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _RAW_KEY_LINE_RE.match(line)
        if match:
            _add_kv(match.group(1), match.group(2))
            continue
        cleaned_line = _strip_image_filenames(line)
        if cleaned_line:
            extra_lines.append(cleaned_line)

    parts = [f"{label} {val}" for label, val in items]
    parts.extend(line for line in extra_lines if line not in parts)
    if not parts:
        return ""
    return "; ".join(parts) + "."


def detect_true_ocr_zero_c(text: str) -> bool:
    """Phát hiện lỗi OCR thực sự dạng `0°C`, `0ºC`, `0oC`, `0 C` mà không báo giả trên `20°C`/`30°C`."""
    return bool(_TRUE_OCR_ZERO_C_RE.search(text or ""))


def detect_extended_ocr_temp(text: str) -> bool:
    """Phát hiện tập mở rộng các bất thường nhiệt độ/Brix nghi do lỗi OCR."""
    src = text or ""
    if detect_true_ocr_zero_c(src):
        return True
    if _EXTENDED_OCR_O_C_RE.search(src):
        return True
    if _EXTENDED_OCR_BIG_C_RE.search(src):
        return True
    return bool(_EXTENDED_OCR_BRIX_RE.search(src))


def fix_known_source_anomalies_v60(
    unit: dict[str, Any],
    infobox: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sửa lỗi nguồn đã biết ngay tại Stage 1 (6+1 infobox sai loài, 3 trang copy-paste, u:1:0004)."""
    out = dict(unit)
    page_id = int(out.get("page_id", -1))
    unit_id = str(out.get("unit_id", ""))
    chunk_kind = str(out.get("chunk_kind", ""))
    text = str(out.get("clean_text", ""))

    if page_id in FIXED_INFOBOX_TAXON_BY_PAGE_ID and chunk_kind == "infobox_summary":
        overrides = dict(FIXED_INFOBOX_TAXON_BY_PAGE_ID[page_id])
        lines = text.splitlines()
        replaced_keys: set[str] = set()
        new_lines: list[str] = []
        for line in lines:
            match = _RAW_KEY_LINE_RE.match(line.strip())
            if match and match.group(1) in overrides:
                k = match.group(1)
                new_lines.append(f"{k}: {overrides[k]}")
                replaced_keys.add(k)
            else:
                new_lines.append(line)
        for k, v in overrides.items():
            if k not in replaced_keys:
                new_lines.append(f"{k}: {v}")
        out["clean_text"] = "\n".join(new_lines)
        out["source_fixed_flag"] = True
        out["source_quarantined"] = False
        merged_override = dict(infobox or {})
        merged_override.update(overrides)
        out["infobox_override"] = merged_override

    if page_id in COPY_PASTE_PAGE_REANCHOR:
        reanchor = COPY_PASTE_PAGE_REANCHOR[page_id]
        out["reanchor_to_page_id"] = reanchor["canonical_page_id"]
        out["reanchor_to_title"] = reanchor["canonical_title"]

    if unit_id == "u:1:0004" and "Vigna mungo" in text:
        out["clean_text"] = text.replace("Vigna mungo", "Vigna unguiculata")
        out["source_fixed_flag"] = True
        out["source_quarantined"] = False
    if unit_id == "u:1:0004":
        out["exclude_from_retrieval"] = True

    return out


def build_stage1_v60_unit_text(
    unit: dict[str, Any],
    infobox: dict[str, Any] | None = None,
    page_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Chuẩn hóa 1 text unit cho Stage 1 v6.0/v7: bảo toàn `unit_id`, tính `content_hash`, cờ OCR & exclusion."""
    fixed = fix_known_source_anomalies_v60(unit, infobox=infobox)
    clean_text = str(fixed.get("clean_text", ""))

    if fixed.get("chunk_kind") == "infobox_summary":
        eff_infobox = fixed.get("infobox_override") if "infobox_override" in fixed else infobox
        eff_infobox_fixed, bo_fixed = fix_broken_order_from_family(eff_infobox)
        if bo_fixed:
            fixed["source_fixed_flag"] = True
            clean_text = re.sub(
                r"(?im)^(Bo\s*:\s*)([A-Za-z]+aceae)\s*$",
                lambda m: f"{m.group(1)}{eff_infobox_fixed.get('Bo', m.group(2))}",
                clean_text,
            )
            eff_infobox = eff_infobox_fixed
        cleaned_box = clean_infobox_summary_v60(eff_infobox, clean_text)
        if cleaned_box:
            clean_text = cleaned_box

    p_meta = page_meta or {}
    page_type = str(fixed.get("page_type") or p_meta.get("page_type") or "")
    entity_scope = str(fixed.get("entity_scope") or p_meta.get("entity_scope") or "")
    is_ref = bool(fixed.get("is_reference_section") or fixed.get("chunk_kind") == "reference_section")
    excl_retrieval = bool(
        fixed.get("exclude_from_retrieval")
        or is_ref
        or page_type in {"main_page", "redirect", "junk"}
        or str(unit.get("unit_id", "")) == "u:1:0004"
    )

    fixed["unit_id"] = unit["unit_id"]
    fixed["clean_text"] = clean_text
    fixed["content_hash"] = content_hash(clean_text)
    fixed["ocr_zero_c_flag"] = detect_true_ocr_zero_c(clean_text)
    fixed["ocr_temp_suspect_flag"] = detect_extended_ocr_temp(clean_text)
    fixed["page_type"] = page_type
    fixed["entity_scope"] = entity_scope
    fixed["is_reference_section"] = is_ref
    fixed["exclude_from_retrieval"] = excl_retrieval
    return fixed


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(content, encoding="utf-8")


def _render_block_prompt(chunks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for ch in chunks:
        cid = ch.get("chunk_id", "")
        heading = ch.get("heading_path", "")
        kind = ch.get("chunk_kind", "")
        attrs = f'id="{cid}"'
        if kind:
            attrs += f' kind="{kind}"'
        if heading:
            attrs += f' heading="{heading}"'
        parts.append(f"[CHUNK {attrs}]\n{ch.get('clean_text', '')}\n[/CHUNK]")
    return "\n\n".join(parts)


def export_stage1_v60(src_dir: Path, dst_dir: Path) -> dict[str, Any]:
    """Xuất bộ dữ liệu sạch `data/stage1_v60/` bảo toàn 100% `unit_id` từ `src_dir`."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    raw_pages = _read_jsonl(src / "pages.jsonl")
    out_pages: list[dict[str, Any]] = []
    infobox_by_page: dict[int, dict[str, Any]] = {}
    page_meta_by_id: dict[int, dict[str, Any]] = {}
    for page in raw_pages:
        p = dict(page)
        pid = int(p.get("page_id", -1))
        ibox = dict(p.get("infobox") or {})
        if pid in FIXED_INFOBOX_TAXON_BY_PAGE_ID:
            ibox.update(FIXED_INFOBOX_TAXON_BY_PAGE_ID[pid])
            p["infobox"] = ibox
            p["source_fixed_flag"] = True
            p["source_quarantined"] = False
        ibox, bo_fixed = fix_broken_order_from_family(ibox)
        if bo_fixed:
            p["infobox"] = ibox
            p["source_fixed_flag"] = True
            if isinstance(p.get("flags"), list):
                p["flags"] = [fl for fl in p["flags"] if not str(fl).endswith("_taxonomy_bug")]
        if pid in COPY_PASTE_PAGE_REANCHOR:
            reanchor = COPY_PASTE_PAGE_REANCHOR[pid]
            p["reanchor_to_page_id"] = reanchor["canonical_page_id"]
            p["reanchor_to_title"] = reanchor["canonical_title"]
            flags = list(p.get("flags") or [])
            if "source_copy_paste_mismatch" not in flags:
                flags.append("source_copy_paste_mismatch")
            p["flags"] = flags
        infobox_by_page[pid] = ibox
        page_meta_by_id[pid] = p
        out_pages.append(p)

    raw_units = _read_jsonl(src / "text_units.jsonl")
    out_units: list[dict[str, Any]] = []
    units_by_id: dict[str, dict[str, Any]] = {}
    unit_id_map: dict[str, dict[str, Any]] = {}
    ocr_zero_c_flagged = 0
    ocr_temp_suspect_flagged = 0
    source_fixed_count = 0
    reanchored_unit_count = 0

    for unit in raw_units:
        pid = int(unit.get("page_id", -1))
        out_u = build_stage1_v60_unit_text(
            unit,
            infobox=infobox_by_page.get(pid),
            page_meta=page_meta_by_id.get(pid),
        )
        out_units.append(out_u)
        uid = str(out_u["unit_id"])
        units_by_id[uid] = out_u
        if out_u.get("ocr_zero_c_flag"):
            ocr_zero_c_flagged += 1
        if out_u.get("ocr_temp_suspect_flag"):
            ocr_temp_suspect_flagged += 1
        if out_u.get("source_fixed_flag"):
            source_fixed_count += 1
        if out_u.get("reanchor_to_page_id") is not None:
            reanchored_unit_count += 1
        unit_id_map[uid] = {
            "page_id": pid,
            "content_hash": out_u["content_hash"],
            "ocr_zero_c_flag": bool(out_u["ocr_zero_c_flag"]),
            "ocr_temp_suspect_flag": bool(out_u["ocr_temp_suspect_flag"]),
            "source_fixed_flag": bool(out_u.get("source_fixed_flag", False)),
            "reanchor_to_page_id": out_u.get("reanchor_to_page_id"),
            "reanchor_to_title": out_u.get("reanchor_to_title"),
            "page_type": out_u["page_type"],
            "entity_scope": out_u["entity_scope"],
            "is_reference_section": bool(out_u["is_reference_section"]),
            "exclude_from_retrieval": bool(out_u["exclude_from_retrieval"]),
        }

    raw_blocks = _read_jsonl(src / "extraction_blocks.jsonl")
    out_blocks: list[dict[str, Any]] = []
    for blk in raw_blocks:
        b = dict(blk)
        pid = int(b.get("page_id", -1))
        new_chunks: list[dict[str, Any]] = []
        changed = False
        has_ocr_zero = False
        has_ocr_temp = False
        for ch in b.get("chunks", []):
            nc = dict(ch)
            cid = str(nc.get("chunk_id", ""))
            mapped = units_by_id.get(cid)
            if mapped is not None:
                if nc.get("clean_text") != mapped["clean_text"]:
                    nc["clean_text"] = mapped["clean_text"]
                    changed = True
                nc["content_hash"] = mapped["content_hash"]
                nc["ocr_zero_c_flag"] = bool(mapped["ocr_zero_c_flag"])
                nc["ocr_temp_suspect_flag"] = bool(mapped["ocr_temp_suspect_flag"])
                nc["page_type"] = mapped["page_type"]
                nc["entity_scope"] = mapped["entity_scope"]
                nc["is_reference_section"] = bool(mapped["is_reference_section"])
                nc["exclude_from_retrieval"] = bool(mapped["exclude_from_retrieval"])
                has_ocr_zero = has_ocr_zero or nc["ocr_zero_c_flag"]
                has_ocr_temp = has_ocr_temp or nc["ocr_temp_suspect_flag"]
            new_chunks.append(nc)
        b["chunks"] = new_chunks
        b["ocr_zero_c_flag"] = has_ocr_zero
        b["ocr_temp_suspect_flag"] = has_ocr_temp
        if new_chunks:
            b["exclude_from_retrieval"] = all(bool(c.get("exclude_from_retrieval")) for c in new_chunks)
        if changed:
            b["rendered_prompt_text"] = _render_block_prompt(new_chunks)
        b["total_chars"] = sum(len(str(c.get("clean_text", ""))) for c in new_chunks)
        if pid in COPY_PASTE_PAGE_REANCHOR:
            reanchor = COPY_PASTE_PAGE_REANCHOR[pid]
            b["reanchor_to_page_id"] = reanchor["canonical_page_id"]
            b["reanchor_to_title"] = reanchor["canonical_title"]
            ctx = dict(b.get("context_card") or {})
            ctx["reanchor_to_page_id"] = reanchor["canonical_page_id"]
            ctx["reanchor_to_title"] = reanchor["canonical_title"]
            b["context_card"] = ctx
        out_blocks.append(b)

    _write_jsonl(dst / "pages.jsonl", out_pages)
    _write_jsonl(dst / "text_units.jsonl", out_units)
    _write_jsonl(dst / "extraction_blocks.jsonl", out_blocks)
    (dst / "unit_id_map.json").write_text(
        json.dumps(unit_id_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "schema_version": "wikicrop-v6.0-stage1",
        "page_count": len(out_pages),
        "unit_count": len(out_units),
        "block_count": len(out_blocks),
        "ocr_zero_c_flagged": ocr_zero_c_flagged,
        "ocr_temp_suspect_flagged": ocr_temp_suspect_flagged,
        "source_fixed_count": source_fixed_count,
        "reanchored_unit_count": reanchored_unit_count,
        "fixed_infobox_page_ids": sorted(FIXED_INFOBOX_TAXON_BY_PAGE_ID),
        "reanchored_page_ids": sorted(COPY_PASTE_PAGE_REANCHOR),
    }
    (dst / "stage1_v60_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report

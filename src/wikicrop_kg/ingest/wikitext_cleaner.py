"""Chuẩn hóa Wikitext, trích xuất Infobox, redirect tiếng Việt và gắn cờ lỗi dữ liệu nguồn."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field

import wikitextparser as wtp

from wikicrop_kg.core.json_utils import slugify_vi
from wikicrop_kg.verify.unit_norm_v60 import scrub_ocr_angle_and_punct, scrub_ocr_temp_label

_REDIRECT_RE = re.compile(r"^\s*#(?:REDIRECT|đổi)\s*\[\[([^\]|#]+)", re.IGNORECASE)
_MORPHOLOGY_RE = re.compile(r"\{\{#morphology\s*:\s*([A-Za-z0-9_-]+)\s*\}\}", re.IGNORECASE)
_NCBI_TXID_RE = re.compile(
    r"(?:txid|Taxonomy/Browser/wwwtax\.cgi\?[^\]]*?\bid=)(\d{3,10})",
    re.IGNORECASE,
)
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_REF_FULL_RE = re.compile(r"<ref\b(?![^>]*/>)[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_REF_SELF_RE = re.compile(r"<ref\b[^>]*/>", re.IGNORECASE)
_REFERENCES_FULL_RE = re.compile(r"<references\b(?![^>]*/>)[^>]*>.*?</references>", re.DOTALL | re.IGNORECASE)
_REFERENCES_SELF_RE = re.compile(r"<references\b[^>]*/?>", re.IGNORECASE)
_SUP_RE = re.compile(r"<sup>(.*?)</sup>", re.IGNORECASE | re.DOTALL)
_SUB_RE = re.compile(r"<sub>(.*?)</sub>", re.IGNORECASE | re.DOTALL)
_CAT_OR_FILE_LINK_RE = re.compile(
    r"\[\[(?:File|Image|Tập tin|Hình|Category|Thể loại)\s*:[^\]]*\]\]",
    re.IGNORECASE,
)
_WIKILINK_PIPE_RE = re.compile(r"\[\[[^\]|]+\|([^\]]+)\]\]")
_WIKILINK_PLAIN_RE = re.compile(r"\[\[([^\]]+)\]\]")
_EXTERNAL_LINK_LABEL_RE = re.compile(r"\[https?://[^\s\]]+\s+([^\]]+)\]")
_EXTERNAL_LINK_BARE_RE = re.compile(r"\[(https?://[^\s\]]+)\]")
_HTML_BLOCK_TAG_RE = re.compile(
    r"</?(?:div|center|p|blockquote|ul|ol|li|hr|h[1-6])\b[^>]*>",
    re.IGNORECASE,
)
_HTML_INLINE_TAG_RE = re.compile(
    r"</?(?:span|small|big|u|b|i|strong|em|nowiki|font|references|ref)\b[^>]*>",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(
    r"</?(?:span|div|small|big|center|p|u|b|i|strong|em|nowiki|blockquote|font|ul|ol|li|hr|h[1-6]|references|ref)\b[^>]*>",
    re.IGNORECASE,
)
_TEMPLATE_INLINE_RE = re.compile(r"\{\{[^\{\}]*\}\}")
_LATEX_DEGREE_C_RE = re.compile(r"\\\(\s*([^\n\\]*?)\s*\^\{\s*\\circ\s*\}\s*C\s*\\\)")
_LATEX_DEGREE_RAW_RE = re.compile(r"\^\{\s*\\circ\s*\}\s*C\b")
_MULTIPLY_ACUTE_RE = re.compile(r"(?<=\d)\s*\u00b4\s*(?=\d)")
_LIST_ONLY_LINE_RE = re.compile(r"^[#*:\-\s•]+$")
_OCR_TEMP_RE = re.compile(r"(?<!\d)-?\d{1,3}(?:\s*[0Ooº]\s*|\s+[Oo]\s*)C\b")
_PROMPT_LEAK_RE = re.compile(
    r"(?:là một mô hình ngôn ngữ|as an ai|tôi không có thông tin|dưới đây là|bạn có muốn tôi)",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(r"(?:^|\s)(?:Chưa rõ|N/A|TBA|TODO|Đang cập nhật)(?:\s|$)", re.IGNORECASE)
_LEAF_ANGLE_CTX_RE = re.compile(
    r"(?:\b(?:góc\s+(?:của\s+)?(?:lá|nghiêng|mở|hợp|tạo|giữa|đòng|cành|nhánh)|"
    r"lệch\s+góc|tạo\s+góc|hợp\s+góc|nghiêng\s+góc|độ\s+nghiêng\s+lá|leaf\s+angle)\b|"
    r"\b(?:lá|thân)[^.!?\n]{0,30}\bgóc\b)",
    re.IGNORECASE,
)
_OCR_LEAF_ANGLE_UNIT_LOOKAHEAD = (
    r"(?!\s*(?:°|º|%|/|"
    r"(?:kg|mg|µg|mcg|g|tấn|tạ|yến|mm|cm|dm|km|µm|nm|m2|m3|m²|m³|cm2|cm²|m|"
    r"ha|sào|công|ml|lít|l|ppm|ppb|ngày|giờ|phút|giây|tuần|tháng|năm|vụ|lần|"
    r"cây|hạt|quả|trái|lá|bông|hoa|cành|nhánh|chồi|rễ|củ|tép|dảnh|hố|khóm|bụi|"
    r"vòng|độ|brix|ph|lux|kcal|cal|kwh|kw|w|mv|v|a|hz|bar|atm|mpa|kpa|pa|cfu|iu|[o0]?c)\b))"
)
_OCR_LEAF_ANGLE_RANGE_LEAD_RE = re.compile(
    r"(?<![\d.,/])(1\d)0(?=\s*[–—-]\s*[2-9]\d0\b)" + _OCR_LEAF_ANGLE_UNIT_LOOKAHEAD,
    re.IGNORECASE,
)
_OCR_LEAF_ANGLE_NUM_RE = re.compile(
    r"(?<![\d.,/])([2-9]\d)0(?![\d.,])" + _OCR_LEAF_ANGLE_UNIT_LOOKAHEAD,
    re.IGNORECASE,
)

_EMPTY_VALUES = {"", "-", "—", "chưa rõ", "không rõ", "n/a", "null", "none"}


@dataclass
class ParsedPageMeta:
    """Thông tin cấu trúc và siêu dữ liệu cấp trang sau phân tích Wikitext."""

    page_id: int
    title: str
    page_type: str  # taxon_or_crop | variety_list | cultivation_guide | non_crop_guide | main_page | redirect | junk
    redirect_target: str | None
    infobox_type: str | None
    infobox: dict[str, str]
    morphology_ids: list[str]
    ncbi_txids: list[str]
    has_gen_section: bool
    flags: list[str] = field(default_factory=list)
    entity_scope: str = "taxon_or_crop"


_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad]")
_VARIETY_SUBGROUP_RE = re.compile(r"\blà\s+(?:một\s+)?nhóm\b", re.IGNORECASE)
_SPECIES_LEAD_RE = re.compile(
    r"(?<!không phải )(?<!không phải là )\blà\s+(?:(?:một|tên\s+gọi(?:\s+tiếng\s+việt)?\s+của)\s+)?loài\b",
    re.IGNORECASE,
)
_BINOMIAL_PAREN_RE = re.compile(r"\([A-Z][a-z]+\s+[a-z][a-z-]+\)")
_FAMILY_PAREN_RE = re.compile(
    r"\bthuộc\s+họ\s+[^\n.]{1,50}\([A-Z][a-z]+aceae\)",
    re.IGNORECASE,
)
_IS_CULTIVAR_RE = re.compile(r"\blà\s+(?:một\s+)?giống\b", re.IGNORECASE)


def _extract_lead_paragraph(nfc_wikitext: str) -> str:
    """Trích đoạn mở đầu sạch (bỏ infobox, bảng và dòng tiêu đề mục) để phân loại entity_scope."""
    body = clean_wikitext_fragment(strip_non_body_templates_and_tables(nfc_wikitext))
    for ln in body.splitlines():
        stripped = ln.strip()
        if stripped and not stripped.startswith("="):
            return stripped
    return ""


def _is_infocrop_species_taxon(
    title: str,
    infobox: dict[str, str],
    lead_para: str,
    first_sentence: str,
) -> bool:
    """Nhận diện trang loài độc lập dùng nhầm template InfoCropPlant (không hardcode tên miền)."""
    tg_raw = infobox.get("TenGiong", "").strip()
    tg_base = re.sub(r"\s*\([^)]*\)\s*$", "", tg_raw).strip()
    mg = infobox.get("MaGiong", "").strip()
    tct = infobox.get("TenCayTrong", "").strip()
    title_low = title.strip().lower()
    no_distinct = not mg and (
        not tg_base
        or tg_base.lower() == title_low
        or (
            tct.lower() == title_low
            and tg_base.lower() in title_low
            and not any(ch.isdigit() for ch in tg_base)
        )
    )
    if not no_distinct or lead_para.lower().startswith("giống "):
        return False

    title_or_tg_binom = bool(_BINOMIAL_PAREN_RE.search(title) or _BINOMIAL_PAREN_RE.search(tg_raw))
    lead_binom_subject = bool(
        re.match(r"^[^.?!\n]{1,60}\([A-Z][a-z]+\s+[a-z][a-z-]+\)", first_sentence)
        and not _IS_CULTIVAR_RE.search(first_sentence)
    )
    lead_species = bool(
        _SPECIES_LEAD_RE.search(lead_para)
        and "cũng như là một giống" not in lead_para.lower()
    )
    lead_family = bool(
        _FAMILY_PAREN_RE.search(first_sentence)
        and not re.search(r"\bgiống\b", first_sentence, re.IGNORECASE)
    )
    return title_or_tg_binom or lead_binom_subject or lead_species or lead_family


def _scrub_ocr_leaf_angle_degrees(text: str) -> str:
    """Chuẩn hóa lỗi OCR ký hiệu độ thành số 0 trong ngữ cảnh góc lá (không đụng số đo có đơn vị)."""
    if not text or not _LEAF_ANGLE_CTX_RE.search(text):
        return text
    out_lines: list[str] = []
    for line in text.split("\n"):
        if not _LEAF_ANGLE_CTX_RE.search(line):
            out_lines.append(line)
            continue
        sentences = re.split(r"((?<=[.!?])\s+)", line)
        rebuilt: list[str] = []
        for seg in sentences:
            if _LEAF_ANGLE_CTX_RE.search(seg):
                seg = _OCR_LEAF_ANGLE_RANGE_LEAD_RE.sub(r"\1°", seg)
                seg = _OCR_LEAF_ANGLE_NUM_RE.sub(r"\1°", seg)
            rebuilt.append(seg)
        out_lines.append("".join(rebuilt))
    return "\n".join(out_lines)


def _expand_known_templates(text: str) -> str:
    """Khai triển các template chứa dữ liệu nông học/trích dẫn trước khi xóa template trình bày."""
    text = unicodedata.normalize("NFC", text or "")
    if "{{" not in text:
        return text
    parsed = wtp.parse(text)
    replacements: list[tuple[int, int, str]] = []
    for tmpl in parsed.templates:
        tname = tmpl.name.strip().lower()
        if tname == "danhsachloai":
            items = [
                re.sub(r"\s+", " ", a.value).strip()
                for a in tmpl.arguments
                if a.positional and a.value.strip()
            ]
            replacements.append((tmpl.span[0], tmpl.span[1], ", ".join(items)))
        elif tname == "chuthichweb":
            by_name = {a.name.strip().lower(): re.sub(r"\s+", " ", a.value).strip() for a in tmpl.arguments if not a.positional}
            parts = [
                by_name.get(k, "")
                for k in ("tieude", "title", "nhaxuatban", "publisher", "url")
                if by_name.get(k, "")
            ]
            replacements.append((tmpl.span[0], tmpl.span[1], " - ".join(parts)))
    if not replacements:
        return text
    # Giữ nguyên span không lồng ngoài
    replacements.sort(key=lambda x: (x[0], -x[1]))
    top_reps: list[tuple[int, int, str]] = []
    last_end = -1
    for s, e, rep in replacements:
        if s >= last_end:
            top_reps.append((s, e, rep))
            last_end = e
    out = text
    for s, e, rep in reversed(top_reps):
        out = out[:s] + rep + out[e:]
    return out


def clean_wikitext_fragment(raw: str) -> str:
    """Chuyển đoạn wikitext thành văn bản sạch thống nhất cho LLM và Gate 1 Span Verifier."""
    text = unicodedata.normalize("NFC", raw or "")
    text = _ZERO_WIDTH_RE.sub("", text).replace("\u00a0", " ")
    text = _COMMENT_RE.sub("", text)
    text = _REF_SELF_RE.sub("", text)
    text = _REF_FULL_RE.sub("", text)
    text = _REFERENCES_SELF_RE.sub("", text)
    text = _REFERENCES_FULL_RE.sub("", text)
    text = _BR_RE.sub("\n", text)
    text = _SUP_RE.sub(lambda m: "^" + m.group(1).strip(), text)
    text = _SUB_RE.sub(lambda m: "_" + m.group(1).strip(), text)
    text = _CAT_OR_FILE_LINK_RE.sub("", text)
    # Remove extension calls like {{#morphology:123}} from clean prose while keeping in meta
    text = _MORPHOLOGY_RE.sub("", text)
    text = _WIKILINK_PIPE_RE.sub(r"\1", text)
    text = _WIKILINK_PLAIN_RE.sub(r"\1", text)
    text = _EXTERNAL_LINK_LABEL_RE.sub(r"\1", text)
    text = _EXTERNAL_LINK_BARE_RE.sub(r"\1", text)
    text = _HTML_BLOCK_TAG_RE.sub("\n", text)
    text = _HTML_INLINE_TAG_RE.sub("", text)
    text = html.unescape(text)
    text = _LATEX_DEGREE_C_RE.sub(r"\1°C", text)
    text = _LATEX_DEGREE_RAW_RE.sub("°C", text)
    text = text.replace("\u00d0", "\u0110")
    text = _MULTIPLY_ACUTE_RE.sub(" × ", text)
    text = text.replace("'''", "").replace("''", "")
    text = _expand_known_templates(text)
    # Strip simple inline templates only after infobox/table/known template extraction has consumed them
    prev = None
    while prev != text:
        prev = text
        text = _TEMPLATE_INLINE_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    out_lines: list[str] = []
    blank_run = 0
    for ln in lines:
        if not ln or _LIST_ONLY_LINE_RE.fullmatch(ln):
            blank_run += 1
            if blank_run <= 1 and out_lines:
                out_lines.append("")
        else:
            blank_run = 0
            out_lines.append(ln)
    joined = "\n".join(out_lines).strip()
    cleaned = scrub_ocr_angle_and_punct(scrub_ocr_temp_label(joined))
    return _scrub_ocr_leaf_angle_degrees(cleaned)


def strip_non_body_templates_and_tables(wikitext: str, *, table_placeholders: bool = False) -> str:
    """Loại bỏ infobox top-level và wikitable đã trích riêng (hoặc đặt placeholder đúng vị trí cho từng bảng)."""
    nfc = unicodedata.normalize("NFC", wikitext or "")
    parsed = wtp.parse(nfc)
    # Build spans to remove/replace: Infobox templates + all top-level tables
    spans: list[tuple[int, int, str]] = []
    for tbl_idx, tbl in enumerate(parsed.tables):
        rep = f"\n@@WIKICROP_TABLE_{tbl_idx}@@\n" if table_placeholders else ""
        spans.append((tbl.span[0], tbl.span[1], rep))
    for tmpl in parsed.templates:
        tname = tmpl.name.strip().lower()
        if tname in {"infocropplant", "infoplant1"}:
            spans.append((tmpl.span[0], tmpl.span[1], ""))
    if not spans:
        return nfc
    # Merge overlapping spans (keep non-empty placeholder when spans don't overlap)
    spans.sort(key=lambda item: (item[0], -item[1]))
    merged: list[tuple[int, int, str]] = []
    for s, e, rep in spans:
        if not merged or s >= merged[-1][1]:
            merged.append((s, e, rep))
        else:
            prev_s, prev_e, prev_rep = merged[-1]
            merged[-1] = (prev_s, max(prev_e, e), prev_rep or rep)
    parts: list[str] = []
    cursor = 0
    for s, e, rep in merged:
        parts.append(nfc[cursor:s])
        parts.append(rep)
        cursor = e
    parts.append(nfc[cursor:])
    return "".join(parts)


def inspect_page_metadata(
    wikitext: str,
    page_id: int,
    title: str,
    is_redirect_flag: bool = False,
) -> ParsedPageMeta:
    """Phân tích loại trang, infobox, morphology ID, NCBI txid và các cờ chất lượng."""
    nfc = unicodedata.normalize("NFC", wikitext or "")
    m_redir = _REDIRECT_RE.match(nfc)
    if m_redir or is_redirect_flag:
        target = m_redir.group(1).strip() if m_redir else None
        return ParsedPageMeta(
            page_id=page_id,
            title=title,
            page_type="redirect",
            redirect_target=target,
            infobox_type=None,
            infobox={},
            morphology_ids=[],
            ncbi_txids=[],
            has_gen_section=False,
            entity_scope="redirect",
        )

    parsed = wtp.parse(nfc)
    infobox_type: str | None = None
    infobox: dict[str, str] = {}
    for tmpl in parsed.templates:
        tname = tmpl.name.strip()
        low = tname.lower()
        if low in {"infocropplant", "infoplant1"}:
            infobox_type = "InfoCropPlant" if low == "infocropplant" else "InfoPlant1"
            for arg in tmpl.arguments:
                key = arg.name.strip()
                val = clean_wikitext_fragment(arg.value)
                if val.strip().lower() not in _EMPTY_VALUES:
                    infobox[key] = val
            break

    morphology_ids = sorted(set(_MORPHOLOGY_RE.findall(nfc)))
    ncbi_txids = sorted(set(_NCBI_TXID_RE.findall(nfc)))
    has_gen_section = any(
        "dữ liệu gen" in (sec.title or "").lower()
        for sec in parsed.sections
    )

    low_title = title.lower().strip()
    if page_id == 1 or low_title in {"main page", "trang chính"}:
        page_type = "main_page"
    elif low_title in {"test", "sandbox", "nháp", "trang thử nghiệm"}:
        page_type = "junk"
    elif infobox_type is None and "hoa kiểng" in low_title:
        page_type = "non_crop_guide"
    elif "danh sách giống" in low_title:
        page_type = "variety_list"
    elif "kỹ thuật trồng" in low_title or (infobox_type is None and any(
        k in low_title for k in ("hướng dẫn", "biện pháp", "quy trình", "phân bón")
    )):
        page_type = "cultivation_guide"
    else:
        page_type = "taxon_or_crop"

    flags: list[str] = []
    if _OCR_TEMP_RE.search(nfc):
        flags.append("ocr_temp_suspect")
    if _PROMPT_LEAK_RE.search(nfc):
        flags.append("prompt_leak_suspect")
    if _PLACEHOLDER_RE.search(nfc):
        flags.append("placeholder_suspect")
    bo_raw = infobox.get("Bo", "").strip()
    if bo_raw.lower().endswith("aceae"):
        flags.append(f"bo_{slugify_vi(bo_raw)}_taxonomy_bug")

    if page_type in {"main_page", "non_crop_guide", "junk"}:
        entity_scope = "non_entity"
    elif page_type in {"redirect", "variety_list", "cultivation_guide"}:
        entity_scope = page_type
    else:
        lead_para = _extract_lead_paragraph(nfc)
        first_sentence = re.split(r"(?<=[.;])\s+", lead_para, maxsplit=1)[0] if lead_para else ""
        loai_giong_low = infobox.get("LoaiGiong", "").lower()
        if "nhóm giống" in loai_giong_low or _VARIETY_SUBGROUP_RE.search(first_sentence):
            entity_scope = "variety_subgroup"
        elif (
            infobox_type == "InfoPlant1"
            or has_gen_section
            or (
                "cây trồng nông nghiệp" in loai_giong_low
                and infobox.get("TenGiong", "") == infobox.get("TenCayTrong", "")
            )
        ):
            entity_scope = "species_taxon"
        elif infobox_type == "InfoCropPlant":
            entity_scope = (
                "species_taxon"
                if _is_infocrop_species_taxon(title, infobox, lead_para, first_sentence)
                else "cultivar_variety"
            )
        else:
            entity_scope = "taxon_or_crop"

    return ParsedPageMeta(
        page_id=page_id,
        title=title,
        page_type=page_type,
        redirect_target=None,
        infobox_type=infobox_type,
        infobox=infobox,
        morphology_ids=morphology_ids,
        ncbi_txids=ncbi_txids,
        has_gen_section=has_gen_section,
        flags=flags,
        entity_scope=entity_scope,
    )

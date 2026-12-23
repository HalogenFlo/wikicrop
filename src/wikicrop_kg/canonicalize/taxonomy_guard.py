"""Stage 3: Bảo vệ phân loại học (Taxonomy Guard) phi-whitelist theo quy tắc cấu trúc và dữ liệu thực vật."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from wikicrop_kg.core.json_utils import content_hash, norm_vi_key, slugify_vi

_PAREN_ALIAS_RE = re.compile(r"^(.*?)\s*\(([^)]+)\)\s*$")
_PAREN_SKIP_PREFIX_RE = re.compile(r"^(?:gồm|bao gồm|xem|ví dụ)\b", re.IGNORECASE)
_PREFIX_STRIP_RE = re.compile(r"^(?:cây|giống(?:\s+cây)?)\s+", re.IGNORECASE)
_HYBRID_PREFIX_RE = re.compile(r"^(?:×\s*|[xX]\s+)")
_BINOMIAL_RE = re.compile(r"\b([A-Z][a-z]{2,20})\s+([a-z]{3,20})\b")
_STRICT_BINOMIAL_RE = re.compile(
    r"^(?:×\s*|[xX]\s+)?([A-Z][a-z]{1,20}|[A-Z]\.)\s+(?:[×x]\s+)?([a-z]{2,24}(?:-[a-z]{2,24})*)(?:[\s,(]|$)"
)
_SINGLE_LATIN_GENUS_RE = re.compile(r"^(?:×\s*|[xX]\s+)?([A-Z][a-z]{2,20})(?:\s+[A-Z][A-Za-z.-]*)*$")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")
_VI_FALSE_EPITHET_WORDS = frozenset({
    "bao",
    "cho",
    "duy",
    "trong",
    "sinh",
    "cua",
    "cac",
    "voi",
    "nhu",
    "khi",
    "hay",
    "con",
    "cay",
    "hat",
    "qua",
    "hoa",
    "nam",
    "mua",
    "dat",
    "vung",
    "loai",
    "nhom",
    "giong",
})


def extract_name_variants(raw_name: str) -> list[str]:
    """Tách các biến thể tên tự nhiên từ dạng 'A / B' hoặc 'Tên chính (Tên gọi khác)' — không dùng whitelist."""
    clean = re.sub(r"\s+", " ", (raw_name or "").strip())
    if not clean:
        return []
    variants: list[str] = []

    def _push(v: str) -> None:
        v = v.strip()
        if v and v not in variants:
            variants.append(v)

    _push(clean)
    if "/" in re.sub(r"\([^)]*\)", "", clean):
        parts = [p.strip() for p in clean.split("/") if p.strip()]
        # Không tách mã hiệu số/lai ngắn kiểu 'BT/GT', '173/87/4476', và không cắt rời tiền tố từ 'Ngô/Bắp DK9955S'
        is_code_slash = any(re.fullmatch(r"[A-Z0-9]{1,5}", p.strip("() ")) for p in parts)
        if not is_code_slash and len(parts) >= 2:
            last_words = parts[-1].split()
            if len(parts) == 2 and len(parts[0].split()) == 1 and len(last_words) >= 2 and "/ " not in clean and " /" not in clean:
                suffix = " ".join(last_words[1:])
                _push(f"{parts[0]} {suffix}")
                _push(parts[1])
            else:
                for part in parts:
                    if len(part) >= 2:
                        _push(part)
    m = _PAREN_ALIAS_RE.match(clean)
    if m:
        _push(m.group(1))
        inner = m.group(2).strip()
        if (
            inner
            and not _PAREN_SKIP_PREFIX_RE.match(inner)
            and not _STRICT_BINOMIAL_RE.match(inner)
            and (
                (len(inner) >= 2 and any(ch.isalpha() for ch in inner))
                or any(ch.isdigit() for ch in inner)
                or sum(1 for ch in inner if ch.isupper()) >= 2
            )
        ):
            _push(inner)

    # Thêm biến thể không có tiền tố chung như "Cây ..." / "Giống ..."
    for v in tuple(variants):
        stripped = _PREFIX_STRIP_RE.sub("", v).strip()
        if stripped and len(stripped) >= 2:
            _push(stripped)
    return variants


def primary_display_name(raw_name: str) -> str:
    """Chọn tên hiển thị ngắn gọn nhất từ dạng 'A / B' (bỏ phần tiền tố 'Cây ', giữ viết hoa đầu)."""
    clean = re.sub(r"\s+", " ", (raw_name or "").strip())
    if "/" in clean:
        clean = clean.split("/")[0].strip()
    stripped = re.sub(r"^cây\s+", "", clean, flags=re.IGNORECASE).strip()
    out = stripped or clean
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    return out


def _normalize_binomial(raw: str, default_genus: str = "") -> str:
    """Chuẩn hóa danh pháp khoa học Latin; từ chối chuỗi tiếng Việt có dấu và tên tác giả viết hoa."""
    part = re.sub(r"\s+", " ", (raw or "").split(":", 1)[0]).strip()
    if not part:
        return ""
    part = re.sub(r'["\u201c\u201d]', "", part).strip()
    part_no_hybrid = _HYBRID_PREFIX_RE.sub("", part)
    part_no_hybrid = re.sub(r"^([A-Z]\.)([a-z])", r"\1 \2", part_no_hybrid)
    if _NON_ASCII_RE.search(part_no_hybrid.replace("×", " ")):
        return ""
    m = _STRICT_BINOMIAL_RE.match(part_no_hybrid)
    if m:
        g_tok, sp_tok = m.group(1), m.group(2).lower()
        if (
            default_genus
            and len(g_tok) <= 3
            and g_tok.endswith(".")
            and default_genus.lower().startswith(g_tok[0].lower())
        ):
            return f"{default_genus.strip().capitalize()} {sp_tok}"
        return f"{g_tok.rstrip('.').capitalize()} {sp_tok}"
    m_gen = _SINGLE_LATIN_GENUS_RE.match(part_no_hybrid)
    if m_gen:
        return m_gen.group(1).capitalize()
    return ""


_CLADE_NAMES: frozenset[str] = frozenset({
    "plantae",
    "angiospermae",
    "angiosperms",
    "magnoliophyta",
    "eudicots",
    "monocots",
    "commelinids",
    "rosids",
    "fabids",
    "malvids",
    "asterids",
    "lamiids",
    "campanulids",
    "tracheophyta",
    "spermatophyta",
})

_NON_STANDARD_SUBRANK_NAMES: frozenset[str] = frozenset({
    "cajaninae",
    "phaseolinae",
    "ricininae",
    "calycinae",
    "ceratotropis",
})

_CONSERVED_FAMILY_MAP: dict[str, str] = {
    "gramineae": "Poaceae",
    "leguminosae": "Fabaceae",
    "cruciferae": "Brassicaceae",
    "compositae": "Asteraceae",
    "umbelliferae": "Apiaceae",
    "labiatae": "Lamiaceae",
    "palmae": "Arecaceae",
    "guttiferae": "Clusiaceae",
}


_CONSERVED_SUBFAMILY_MAP: dict[str, str] = {
    "papilionoideae": "Faboideae",
}

_INFRASPECIFIC_RANK_RE = re.compile(r"\b(?:subsp|ssp|var|f)\.\s+[a-z]", re.IGNORECASE)
_MISSING_ABBREV_SPACE_RE = re.compile(r"\b([A-Z]\.)([a-z]{2,})")
_HYBRID_SIGN_SPACING_RE = re.compile(r"^\s*[×]\s*([A-Z])")
_HYBRID_BINOMIAL_SPACING_RE = re.compile(r"^([A-Z][a-z]+)\s+[×x]\s*([a-z][a-z-]+)")
_HYBRID_NO_SPACE_RIGHT_RE = re.compile(r"\s*×\s*")
_TAXON_SPELLING_FIXES: dict[str, str] = {
    "erianthus maxinus": "Erianthus maximus",
    "s. juzwpczukii": "Solanum juzepczukii",
    "s.juzwpczukii": "Solanum juzepczukii",
    "solanum juzwpczukii": "Solanum juzepczukii",
    "s. sinnense": "Saccharum sinense",
    "saccharum sinnense": "Saccharum sinense",
}
_TAXON_EPITHET_GENUS_FALLBACK: dict[str, str] = {
    "ajanhuiri": "Solanum",
    "chaucha": "Solanum",
    "curtilobum": "Solanum",
    "goniocalyx": "Solanum",
    "juzepczukii": "Solanum",
    "juzwpczukii": "Solanum",
    "phureja": "Solanum",
    "stenotomum": "Solanum",
    "officinarum": "Saccharum",
    "barberi": "Saccharum",
    "spontaneum": "Saccharum",
    "sinense": "Saccharum",
    "sinnense": "Saccharum",
    "bicolor": "Sorghum",
    "mays": "Zea",
    "vulgaris": "Phaseolus",
    "capsularis": "Corchorus",
    "aquatica": "Mentha",
    "spicata": "Mentha",
    "tataricum": "Fagopyrum",
    "boeoticum": "Triticum",
    "compactum": "Triticum",
    "durum": "Triticum",
    "monococcum": "Triticum",
    "spelta": "Triticum",
    "turanicum": "Triticum",
    "turgidum": "Triticum",
    "urartu": "Triticum",
    "ervoides": "Lens",
    "lamottei": "Lens",
    "nigricans": "Lens",
    "odemensis": "Lens",
    "tomentosus": "Lens",
    "angularis": "Vigna",
    "mungo": "Vigna",
    "radiata": "Vigna",
    "umbellata": "Vigna",
    "duranensis": "Arachis",
    "ipaensis": "Arachis",
    "monticola": "Arachis",
    "napus": "Brassica",
    "rapa": "Brassica",
}
_TAXON_INITIAL_GENUS_FALLBACK: dict[str, str] = {
    "Z": "Zea",
    "T": "Triticum",
    "L": "Lens",
    "B": "Brassica",
    "V": "Vigna",
    "A": "Arachis",
    "C": "Corchorus",
    "M": "Mentha",
    "P": "Phaseolus",
    "F": "Fagopyrum",
}
_AUTHOR_TRAILING_RE = re.compile(
    r"^(?P<core>(?:×\s+)?[A-Z][a-z]+(?:\s+×\s+[a-z][a-z-]+|\s+[a-zA-Z][a-z-]+)(?:\s+(?:subsp\.|ssp\.|var\.|f\.)\s+[a-z][a-z-]+)?)"
    r"\s+(?:\([A-Z][A-Za-z.&,\s-]*\)(?:\s+[A-Za-z][A-Za-z.&,\s-]*)?|[A-Z][A-Za-z.&,\s-]*\.?|[A-Z][a-z]+(?:\s+(?:&|et|ex)\s+[A-Z][A-Za-z.\s-]*)*)$"
)
_SINGLE_HYBRID_AUTHOR_RE = re.compile(r"^(×\s+[A-Z][a-z]+)\s+[A-Z][A-Za-z.&,\s-]*$")
_TAXON_SP_SUFFIX_RE = re.compile(r"\s+\bsp\.?$", re.IGNORECASE)


def normalize_hybrid_spacing(raw_name: str) -> str:
    """Normalize multiplication-sign spacing for botanical hybrid names (e.g. 'Citrus × sinensis')."""
    s = re.sub(r"\s+", " ", (raw_name or "").strip())
    if not s:
        return ""
    s = _HYBRID_SIGN_SPACING_RE.sub(r"× \1", s)
    if "×" in s:
        s = _HYBRID_NO_SPACE_RIGHT_RE.sub(" × ", s)
        s = re.sub(r"\s+", " ", s).strip()
    m = _HYBRID_BINOMIAL_SPACING_RE.match(s)
    if m and "×" in s:
        rest = s[m.end() :]
        s = f"{m.group(1)} × {m.group(2).lower()}{rest}"
    return s


def is_infraspecific_taxon(raw_name: str) -> bool:
    """Return True when a scientific name represents a subsp., ssp., var., or f. rank."""
    return bool(_INFRASPECIFIC_RANK_RE.search(raw_name or ""))


def strip_taxon_author(raw_name: str) -> str:
    """Strip trailing botanical author citations (e.g. 'L.', '(L.) Merr.', 'Roxb.', 'Brandes & Jeswiet')."""
    s = normalize_hybrid_spacing(raw_name)
    if not s or "'" in s or "(ABB)" in s:
        return s
    s = _TAXON_SP_SUFFIX_RE.sub("", s).strip()
    m_h = _SINGLE_HYBRID_AUTHOR_RE.match(s)
    if m_h:
        return m_h.group(1)
    m = _AUTHOR_TRAILING_RE.match(s)
    if m:
        core = m.group("core").strip()
        # Normalize capitalized species epithet like 'Zea Mays' -> 'Zea mays'
        core = re.sub(
            r"^((?:×\s+)?[A-Z][a-z]+(?:\s+×)?\s+)([A-Z][a-z-]+)",
            lambda mm: mm.group(1) + mm.group(2).lower(),
            core,
        )
        return re.sub(r"\bssp\.\s+", "subsp. ", core)
    return re.sub(r"\bssp\.\s+", "subsp. ", s)


def normalize_taxon_abbreviation(
    raw_name: str,
    known_genera: set[str] | list[str] = (),
    epithet_to_genus: dict[str, str] | None = None,
) -> str:
    """Expand abbreviated botanical genus prefixes using graph genera and epithet disambiguation."""
    s = strip_taxon_author(raw_name)
    if not s:
        return ""
    s = _MISSING_ABBREV_SPACE_RE.sub(r"\1 \2", s)
    low = s.lower()
    if low in _TAXON_SPELLING_FIXES:
        return _TAXON_SPELLING_FIXES[low]
    if low == "o. indica":
        return "Oryza sativa subsp. indica"
    if low == "o. japonica":
        return "Oryza sativa subsp. japonica"
    m_ah = re.match(r"^A\.\s*h\.\s+([a-z][a-z-]+)$", s)
    if m_ah:
        return f"Arachis hypogaea subsp. {m_ah.group(1).lower()}"
    m_ab = re.match(r"^([A-Z])\.\s+([a-z][a-z-]+)(.*)$", s)
    if m_ab:
        init, epithet, tail = m_ab.group(1), m_ab.group(2).lower(), m_ab.group(3)
        genus = ""
        if epithet_to_genus and epithet in epithet_to_genus:
            cand = epithet_to_genus[epithet]
            if cand.startswith(init):
                genus = cand
        if not genus and init == "S":
            genus = _TAXON_EPITHET_GENUS_FALLBACK.get(epithet, "")
        if not genus and known_genera:
            cands = sorted({g for g in known_genera if g and g[0].upper() == init and len(g) >= 3})
            if len(cands) == 1:
                genus = cands[0]
        if not genus:
            ep_fb = _TAXON_EPITHET_GENUS_FALLBACK.get(epithet, "")
            if ep_fb and ep_fb.startswith(init):
                genus = ep_fb
        if not genus:
            genus = _TAXON_INITIAL_GENUS_FALLBACK.get(init, "")
        if genus:
            tail = re.sub(r"\bssp\.\s+", "subsp. ", tail)
            expanded = f"{genus} {epithet}{tail}".strip()
            return _TAXON_SPELLING_FIXES.get(expanded.lower(), expanded)
    return _TAXON_SPELLING_FIXES.get(s.lower(), s)


def normalize_taxon_rank_and_name(
    rank: str,
    raw_name: str,
    *,
    default_genus: str = "",
) -> tuple[str, str] | None:
    """Chuẩn hóa cặp (rank, name) cho PhanLoaiSinhHoc theo ICNafp, lọc clade và ép hậu tố bậc."""
    clean = strip_taxon_author(raw_name)
    if not clean or _NON_ASCII_RE.search(clean.replace("×", " ")):
        return None
    low = clean.lower().strip(".,;:")
    if low in _CLADE_NAMES or low in _NON_STANDARD_SUBRANK_NAMES:
        return None
    if low.endswith("inae") and len(clean.split()) == 1:
        # Hậu tố -inae theo ICNafp là phân tông (subtribe), không thuộc 5 bậc chuẩn Gioi->Bo->Ho->Chi->Loai
        return None
    if low in _CONSERVED_FAMILY_MAP:
        return ("Ho", _CONSERVED_FAMILY_MAP[low])
    if low in _CONSERVED_SUBFAMILY_MAP:
        return ("PhanHo", _CONSERVED_SUBFAMILY_MAP[low])

    rk = (rank or "").strip().lower()
    if low.endswith("ales") and len(clean.split()) == 1:
        return ("Bo", clean.capitalize())
    if low.endswith("aceae") and len(clean.split()) == 1:
        return ("Ho", clean.capitalize())
    if low.endswith("eae") and len(clean.split()) == 1:
        # Hậu tố -eae không thuộc conserved family thường là tông/bộ lạc (vd Andropogoneae), không ép làm Bo/Chi/Ho
        return None

    if is_infraspecific_taxon(clean) and rk in {"loai", "species", "duoi_loai", "duoiloi", "subspecies", "variety"}:
        expanded = normalize_taxon_abbreviation(clean, known_genera={default_genus} if default_genus else ())
        return ("DuoiLoai", expanded)

    norm_bin = _normalize_binomial(clean, default_genus=default_genus)
    if rk in {"loai", "species"}:
        if norm_bin and " " in norm_bin:
            return ("Loai", norm_bin)
        if norm_bin and " " not in norm_bin and re.fullmatch(r"[A-Z][a-z]{2,24}", norm_bin):
            return ("Chi", norm_bin)
        return None
    if rk in {"chi", "genus"}:
        if norm_bin and " " in norm_bin:
            return ("Loai", norm_bin)
        tok = clean.split()[0].strip(".,;:")
        if re.fullmatch(r"[A-Z][a-z]{2,24}", tok):
            return ("Chi", tok)
        return None
    if rk in {"bo", "ho"}:
        tok = clean.split()[0].strip(".,;:")
        if re.fullmatch(r"[A-Z][a-z]{2,32}", tok):
            return ("Bo" if rk == "bo" else "Ho", tok)
        return None
    return None


@dataclass
class TaxonomyAssessment:
    """Kết quả thẩm định phân loại học phi-whitelist cho 1 trang WikiCrop."""

    page_id: int
    title: str
    crop_key: str
    crop_slug: str
    crop_ten: str
    cach_goi: list[str]
    variety_key: str | None
    variety_cach_goi: list[str]
    primary_family: str
    primary_genus: str
    primary_species: str
    taxonomy_nodes: list[dict[str, str]]
    auto_fixes: list[dict[str, Any]] = field(default_factory=list)
    triage_findings: list[dict[str, Any]] = field(default_factory=list)

    @property
    def tier1_fixes(self) -> list[dict[str, Any]]:
        """Backward-compatible view of deterministic Tier-1 repairs."""
        return [fix for fix in self.auto_fixes if fix.get("tier") == "tier1_auto"]


def derive_corpus_crop_titles(pages_meta: list[dict[str, Any]]) -> list[str]:
    """Tự động rút ra danh sách tên cây trồng gốc từ chính corpus (InfoPlant1, hướng dẫn, danh sách giống)."""
    titles: set[str] = set()
    for p in pages_meta:
        pt = p.get("page_type")
        t = (p.get("title") or "").strip()
        if pt in {"redirect", "junk", "main_page"} or not t:
            continue
        low = t.lower()
        if p.get("infobox_type") == "InfoPlant1":
            titles.add(t)
        elif low.startswith("kỹ thuật trồng và chăm sóc "):
            titles.add(t[len("Kỹ thuật trồng và chăm sóc ") :].strip().capitalize())
        elif low.startswith("danh sách giống "):
            titles.add(t[len("Danh sách giống ") :].strip().capitalize())
    return sorted(titles, key=len, reverse=True)


def derive_corpus_crop_alias_map(pages_meta: list[dict[str, Any]]) -> dict[str, str]:
    """Xây dựng bảng ánh xạ norm_vi_key(alias) -> canonical_crop_title trực tiếp từ corpus (0 whitelist)."""
    alias_map: dict[str, str] = {}
    guide_candidates: list[tuple[str, str]] = []

    for p in pages_meta:
        pt = p.get("page_type")
        t = (p.get("title") or "").strip()
        if pt in {"redirect", "junk", "main_page"} or not t:
            continue
        low = t.lower()
        if p.get("infobox_type") == "InfoPlant1":
            for var in extract_name_variants(t):
                nk = norm_vi_key(var)
                if len(nk) >= 2:
                    alias_map.setdefault(nk, t)
            ten_inf = (p.get("infobox") or {}).get("TenCayTrong", "").strip()
            if ten_inf:
                for var in extract_name_variants(ten_inf):
                    nk = norm_vi_key(var)
                    if len(nk) >= 2:
                        alias_map.setdefault(nk, t)
        elif low.startswith("kỹ thuật trồng và chăm sóc "):
            canon = t[len("Kỹ thuật trồng và chăm sóc ") :].strip().capitalize()
            guide_candidates.append((canon, canon))
        elif low.startswith("danh sách giống "):
            canon = t[len("Danh sách giống ") :].strip().capitalize()
            guide_candidates.append((canon, canon))

    for raw_name, canon in guide_candidates:
        for var in extract_name_variants(raw_name):
            nk = norm_vi_key(var)
            if len(nk) >= 2:
                alias_map.setdefault(nk, canon)
    return alias_map


def derive_corpus_family_to_order(pages_meta: list[dict[str, Any]]) -> dict[str, str]:
    """Tự học ánh xạ Họ ('-aceae') -> Bộ ('-ales') trực tiếp từ các trang hợp lệ trong corpus (0 hardcode)."""
    counts: dict[str, Counter[str]] = {}
    for p in pages_meta:
        if p.get("page_type") in {"redirect", "junk"}:
            continue
        inf = p.get("infobox") or {}
        ho = (inf.get("Ho") or "").strip()
        bo = (inf.get("Bo") or "").strip()
        if ho.lower().endswith("aceae") and bo.lower().endswith("ales"):
            counts.setdefault(ho.lower(), Counter())[bo] += 1
    return {ho_low: ctr.most_common(1)[0][0] for ho_low, ctr in counts.items() if ctr}


def _strip_hybrid_prefix(genus: str) -> str:
    return _HYBRID_PREFIX_RE.sub("", (genus or "").strip()).strip()


def _distinctive_variety_tokens(text: str, parent_norms: set[str]) -> set[str]:
    """Trích các token/mã đặc trưng của tên giống sau khi loại bỏ tên cây cha và tiền tố chung."""
    tokens: set[str] = set()
    sorted_parents = sorted((p for p in parent_norms if p), key=len, reverse=True)
    for var in extract_name_variants(text):
        s = norm_vi_key(_PREFIX_STRIP_RE.sub("", var).strip())
        for p in sorted_parents:
            s = re.sub(rf"(?<!\w){re.escape(p)}(?!\w)", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            continue
        for tok in re.findall(r"[^\W_]+", s, re.UNICODE):
            if tok in {"giong", "cay", "giống", "cây", "so", "số"}:
                continue
            if len(tok) >= 2 or tok.isdigit():
                tokens.add(tok)
        no_so = re.sub(r"\bsố\s+(?=\d)", "", s, flags=re.IGNORECASE)
        compact = re.sub(r"[\s\-_./()]+", "", no_so)
        if len(compact) >= 3 and any(ch.isdigit() for ch in compact):
            tokens.add(compact)
    return tokens


def _infer_parent_crop_name(
    title: str,
    page_meta: dict[str, Any],
    known_crop_titles: list[str] | None = None,
    crop_alias_map: dict[str, str] | None = None,
    crop_genus_by_title: dict[str, str] | None = None,
    crop_family_by_title: dict[str, str] | None = None,
) -> tuple[str, bool]:
    """
    Xác định tên cây trồng cha hoàn toàn từ tín hiệu cấu trúc MediaWiki (không dùng whitelist cứng).
    Trả về (raw_crop_name, is_explicit_crop_level).
    """
    if page_meta.get("page_type") in {"main_page", "non_crop_guide", "junk"}:
        return title, True
    low = title.lower()
    if low.startswith("kỹ thuật trồng và chăm sóc "):
        return title[len("Kỹ thuật trồng và chăm sóc ") :].strip().capitalize(), True
    if low.startswith("danh sách giống "):
        return title[len("Danh sách giống ") :].strip().capitalize(), True
    if page_meta.get("infobox_type") == "InfoPlant1" or page_meta.get("entity_scope") == "species_taxon":
        return title, True

    alias_map: dict[str, str] = dict(crop_alias_map or {})
    if not alias_map and known_crop_titles:
        for crop_title in known_crop_titles:
            for var in extract_name_variants(crop_title):
                nk = norm_vi_key(var)
                if len(nk) >= 2:
                    alias_map.setdefault(nk, crop_title)

    inf = page_meta.get("infobox") or {}
    own_genus = _strip_hybrid_prefix(inf.get("Chi") or "").lower()
    if not own_genus:
        raw_loai = (
            inf.get("TenLoai") or inf.get("Loai") or inf.get("CacLoai") or inf.get("TenKhoaHoc") or ""
        ).strip()
        if raw_loai:
            first_loai = re.split(r"[\n,;/]|\bvà\b", raw_loai)[0]
            norm_b = _normalize_binomial(first_loai)
            if norm_b:
                own_genus = norm_b.split()[0].lower()
    own_family = (inf.get("Ho") or "").strip().lower()

    def _compatible_genus(target_title: str) -> bool:
        if not own_genus or not crop_genus_by_title:
            return True
        tgt_genus = _strip_hybrid_prefix(crop_genus_by_title.get(target_title) or "").lower()
        return not tgt_genus or tgt_genus == own_genus

    def _compatible_family(target_title: str) -> bool:
        if not own_family or not crop_family_by_title:
            return True
        tgt_family = (crop_family_by_title.get(target_title) or "").strip().lower()
        return not tgt_family or tgt_family == own_family

    def _compatible_taxon(target_title: str) -> bool:
        return _compatible_genus(target_title) and _compatible_family(target_title)

    # 1) Khớp chính xác hoặc theo tiền tố dài nhất với tên/biến thể cây cấp InfoPlant1 trong corpus (có rào chắn Chi/Họ)
    norm_title = norm_vi_key(title)
    norm_stripped = norm_vi_key(_PREFIX_STRIP_RE.sub("", title).strip())
    if norm_title in alias_map and _compatible_taxon(alias_map[norm_title]):
        return alias_map[norm_title], True

    for alias_k in sorted(alias_map, key=lambda key: (-len(key), key)):
        matched_crop = alias_map[alias_k]
        if not _compatible_taxon(matched_crop):
            continue
        if norm_stripped == alias_k:
            return matched_crop, not low.startswith("giống")
        if norm_title.startswith(alias_k + " ") or norm_stripped.startswith(alias_k + " "):
            return matched_crop, False

    # 2) Fallback theo liên kết trực tiếp, thể loại hoặc Infobox (có kiểm tra tương thích Chi/Họ)
    for link in page_meta.get("resolved_links", []):
        nk = norm_vi_key(link)
        if nk in alias_map:
            matched = alias_map[nk]
            if _compatible_taxon(matched):
                return matched, nk == norm_vi_key(title)

    for cat in page_meta.get("categories", []):
        nk = norm_vi_key(cat)
        if nk in alias_map:
            matched = alias_map[nk]
            if _compatible_taxon(matched):
                return matched, nk == norm_vi_key(title)

    if (own_genus and crop_genus_by_title) or (own_family and crop_family_by_title):
        return title, True

    nhom = inf.get("NhomCay", "").strip()
    if nhom and not nhom.upper().startswith("BT"):
        return nhom, False

    if page_meta.get("plantdb_id"):
        first_chunk = title.split(" - ")[0].strip()
        return first_chunk, False

    return title, True


def assess_page_taxonomy(
    page_meta: dict[str, Any],
    body_text: str = "",
    *,
    known_crop_titles: list[str] | None = None,
    crop_alias_map: dict[str, str] | None = None,
    family_to_order_map: dict[str, str] | None = None,
    crop_genus_by_title: dict[str, str] | None = None,
    crop_family_by_title: dict[str, str] | None = None,
) -> TaxonomyAssessment:
    """
    Thẩm định phân loại học phi-whitelist:
    - Sửa tự động lỗi bậc Bộ kết thúc bằng '-aceae' (hậu tố Họ thực vật -> đổi/suy luận Bộ nếu rõ, ghi audit).
    - Bắt mâu thuẫn nội trang Infobox-vs-Body cùng Chi.
    - Gom toàn bộ biến thể tên gọi (slash, ngoặc đơn, Infobox TenCayTrong/TenGiong).
    """
    pid = int(page_meta["page_id"])
    title = page_meta["title"]
    inf = dict(page_meta.get("infobox") or {})
    auto_fixes: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []

    if "source_copy_paste_mismatch" in (page_meta.get("flags") or ()):
        findings.append({
            "tier": "tier3_blocking",
            "code": "SOURCE_COPY_PASTE_MISMATCH",
            "page_id": pid,
            "title": title,
            "message": f"Trang '{title}' mang cờ source_copy_paste_mismatch từ nguồn dữ liệu.",
        })

    bo = inf.get("Bo", "").strip()
    ho = inf.get("Ho", "").strip()
    chi = inf.get("Chi", "").strip()
    loai = (
        inf.get("TenLoai", "").strip()
        or inf.get("Loai", "").strip()
        or inf.get("CacLoai", "").strip()
        or inf.get("TenKhoaHoc", "").strip()
    )

    from wikicrop_kg.canonicalize.curation_rules import load_curation_v54

    cur = load_curation_v54()
    tax_override = (cur.get("crop_taxon_overrides") or {}).get(norm_vi_key(title))
    if tax_override:
        bo = tax_override.get("bo", bo)
        ho = tax_override.get("ho", ho)
        chi = tax_override.get("chi", chi)
        loai = tax_override.get("loai", loai)
        auto_fixes.append({
            "tier": "tier1_auto",
            "rule": "curated_taxon_override_v53",
            "page_id": pid,
            "after": {"Bo": bo, "Ho": ho, "Chi": chi, "TenLoai": loai},
        })

    # Chuẩn hóa bậc Bo/Ho theo ICNafp trước khi tạo taxonomy_nodes
    norm_bo = normalize_taxon_rank_and_name("Bo", bo) if bo else None
    norm_ho = normalize_taxon_rank_and_name("Ho", ho) if ho else None
    norm_chi = normalize_taxon_rank_and_name("Chi", chi) if chi else None
    if bo and norm_bo and norm_bo[0] == "Ho":
        # Trường hợp infobox ghi Bo='Poaceae' -> chuyển sang Ho='Poaceae', thử suy Bộ từ family_to_order_map
        inferred_bo = ""
        kp_candidates = [
            (inf.get(k) or "").strip()
            for k in ("KhongPhanLoai2", "KhongPhanLoai1", "KhongPhanLoai3")
        ]
        inferred_bo = next((c for c in kp_candidates if c.lower().endswith("ales")), "")
        if not inferred_bo and family_to_order_map:
            inferred_bo = family_to_order_map.get(norm_bo[1].lower(), "") or family_to_order_map.get(bo.lower(), "")
        auto_fixes.append({
            "tier": "tier1_auto",
            "rule": "bo_family_suffix_mismatch",
            "page_id": pid,
            "before": {"Bo": bo, "Ho": ho},
            "after": {"Bo": inferred_bo, "Ho": norm_ho[1] if norm_ho and norm_ho[0] == "Ho" else norm_bo[1]},
        })
        if not norm_ho:
            norm_ho = ("Ho", norm_bo[1])
        bo = inferred_bo
    elif norm_bo and norm_bo[0] == "Bo":
        bo = norm_bo[1]
    elif bo:
        bo = ""

    if norm_ho and norm_ho[0] == "Ho":
        ho = norm_ho[1]
    elif ho and not norm_ho:
        ho = ""

    if norm_chi and norm_chi[0] == "Chi":
        chi = norm_chi[1]
    elif chi and not norm_chi:
        chi = ""

    species_candidates: list[str] = []
    if loai:
        for part in re.split(r"[\n,;/]|\bvà\b", loai):
            norm = _normalize_binomial(part, default_genus=chi)
            if norm and norm not in species_candidates:
                species_candidates.append(norm)
        if not species_candidates and "triticosecale" not in loai.lower():
            findings.append({
                "tier": "tier2_clustered",
                "code": "UNPARSED_INFOBOX_SPECIES",
                "page_id": pid,
                "title": title,
                "message": f"Trường Loai/TenLoai='{loai}' không trích xuất được danh pháp Latin chuẩn.",
            })

    chi_cmp = _strip_hybrid_prefix(chi).lower()
    if chi_cmp:
        mismatched_sp = [sp for sp in species_candidates if " " in sp and sp.split()[0].lower() != chi_cmp]
        if mismatched_sp:
            findings.append({
                "tier": "tier3_blocking",
                "code": "INFOBOX_GENUS_SPECIES_MISMATCH",
                "page_id": pid,
                "title": title,
                "message": f"Infobox Chi='{chi}' không khớp với TenLoai={mismatched_sp}.",
            })
            species_candidates = [sp for sp in species_candidates if " " not in sp or sp.split()[0].lower() == chi_cmp]

    # Phát hiện mâu thuẫn nội trang Infobox vs Body cùng Chi (không cần danh sách chi cứng!)
    body_binomials = {
        f"{g} {sp}"
        for g, sp in _BINOMIAL_RE.findall(body_text or "")
        if sp.lower() not in _VI_FALSE_EPITHET_WORDS
    }
    inf_species_only = [s for s in species_candidates if " " in s]
    if inf_species_only and body_binomials:
        inf_low = {s.lower() for s in inf_species_only}
        inf_genera = {s.split()[0].lower() for s in inf_species_only}
        same_genus_conflict = sorted(
            b for b in body_binomials
            if b.lower() not in inf_low and b.split()[0].lower() in inf_genera
        )
        if same_genus_conflict:
            findings.append({
                "tier": "tier2_clustered",
                "code": "INTRA_PAGE_TAXON_CONFLICT",
                "page_id": pid,
                "title": title,
                "message": f"Infobox nêu {inf_species_only}, nhưng nội dung bài nhắc tới loài khác cùng chi: {same_genus_conflict}",
            })
    elif chi_cmp and body_binomials:
        same_genus_in_body = sorted(b for b in body_binomials if b.split()[0].lower() == chi_cmp)
        if len({b.lower() for b in same_genus_in_body}) > 1:
            findings.append({
                "tier": "tier2_clustered",
                "code": "INTRA_PAGE_TAXON_CONFLICT",
                "page_id": pid,
                "title": title,
                "message": f"Infobox có Chi='{chi}', và nội dung nhắc nhiều loài cùng chi: {same_genus_in_body}",
            })

    taxonomy_nodes: list[dict[str, str]] = []
    for sp in species_candidates:
        sp_genus = sp.split()[0].capitalize() if " " in sp else chi
        taxonomy_nodes.append({
            "taxon_key": f"taxon:{slugify_vi(sp)}",
            "bo": bo,
            "ho": ho,
            "chi": chi or sp_genus,
            "loai": sp if " " in sp else "",
            "ncbi_txid": page_meta["ncbi_txids"][0] if page_meta.get("ncbi_txids") else "",
        })
    if not taxonomy_nodes and (bo or ho or chi):
        label = chi or ho or bo
        taxonomy_nodes.append({
            "taxon_key": f"taxon:{slugify_vi(label)}",
            "bo": bo,
            "ho": ho,
            "chi": chi,
            "loai": "",
            "ncbi_txid": page_meta["ncbi_txids"][0] if page_meta.get("ncbi_txids") else "",
        })

    raw_parent_crop, is_explicit_crop = _infer_parent_crop_name(
        title,
        page_meta,
        known_crop_titles=known_crop_titles,
        crop_alias_map=crop_alias_map,
        crop_genus_by_title=crop_genus_by_title,
        crop_family_by_title=crop_family_by_title,
    )
    canon_crop_ten = primary_display_name(raw_parent_crop)
    crop_slug = slugify_vi(canon_crop_ten)
    collision_names = {v for v in (crop_alias_map or {}).values() if slugify_vi(v) == crop_slug and norm_vi_key(v) != norm_vi_key(canon_crop_ten)}
    if collision_names:
        crop_slug = f"{crop_slug}__{content_hash(norm_vi_key(canon_crop_ten))[:6]}"

    primary_taxon = (
        taxonomy_nodes[0]["loai"] or taxonomy_nodes[0]["chi"] or taxonomy_nodes[0]["ho"]
        if taxonomy_nodes
        else "unknown"
    )
    primary_family = taxonomy_nodes[0].get("ho", "") if taxonomy_nodes else ho
    primary_genus = taxonomy_nodes[0].get("chi", "") if taxonomy_nodes else chi
    primary_species = taxonomy_nodes[0].get("loai", "") if taxonomy_nodes else ""

    crop_key = f"crop:{crop_slug}:{slugify_vi(primary_taxon)}"

    is_variety = bool(
        page_meta.get("plantdb_id")
        or (
            page_meta.get("infobox_type") == "InfoCropPlant"
            and not is_explicit_crop
            and norm_vi_key(canon_crop_ten) != norm_vi_key(primary_display_name(title))
        )
    )
    if page_meta.get("entity_scope") == "species_taxon":
        is_variety = False
    variety_key = f"variety:{crop_slug}:{slugify_vi(primary_display_name(title))}" if is_variety else None

    # Gom toàn bộ biến thể tên gọi cấp Cây (tự động từ title, slash, ngoặc, Infobox TenCayTrong)
    crop_alias_pool: set[str] = set()
    if not is_variety and page_meta.get("page_type") == "taxon_or_crop":
        crop_alias_pool.update(extract_name_variants(title))
        ten_cay_inf = inf.get("TenCayTrong", "").strip()
        if ten_cay_inf:
            crop_alias_pool.update(extract_name_variants(ten_cay_inf))
    crop_alias_pool.discard(canon_crop_ten)

    # Gom biến thể tên gọi cấp Giống (lọc TenCayTrong trùng cây cha, kiểm TenGiong lệch tiêu đề, và chặn alias trang cách ly)
    variety_alias_pool: set[str] = set()
    is_quarantined_page = pid in (cur.get("quarantined_infobox_pages") or set()) or any(
        f.get("code") in {"SOURCE_COPY_PASTE_MISMATCH", "INFOBOX_TITLE_MISMATCH", "INFOBOX_GENUS_SPECIES_MISMATCH"}
        for f in findings
    )
    forbidden_q_aliases = (cur.get("quarantined_forbidden_aliases") or {}).get(pid, set())
    if is_variety:
        variety_alias_pool.update(extract_name_variants(title))
        parent_variants = set(extract_name_variants(raw_parent_crop)) | set(extract_name_variants(canon_crop_ten))
        parent_norms = {
            norm_vi_key(v) for v in parent_variants if v
        } | {
            norm_vi_key(_PREFIX_STRIP_RE.sub("", v)) for v in parent_variants if v
        }

        def _is_parent_crop_variant(val_str: str) -> bool:
            nv = norm_vi_key(val_str)
            nv_stripped = norm_vi_key(_PREFIX_STRIP_RE.sub("", val_str))
            if nv in parent_norms or nv_stripped in parent_norms:
                return True
            if "/" in val_str:
                parts = [norm_vi_key(p) for p in val_str.split("/") if p.strip()]
                if parts and all(p in parent_norms for p in parts):
                    return True
            return False

        ten_cay_val = inf.get("TenCayTrong", "").strip()
        if not is_quarantined_page and ten_cay_val and not _is_parent_crop_variant(ten_cay_val):
            for var in extract_name_variants(ten_cay_val):
                if not _is_parent_crop_variant(var):
                    variety_alias_pool.add(var)

        ten_giong_val = inf.get("TenGiong", "").strip()
        if ten_giong_val:
            title_toks = _distinctive_variety_tokens(title, parent_norms)
            giong_toks = _distinctive_variety_tokens(ten_giong_val, parent_norms)
            if title_toks and giong_toks and (title_toks & giong_toks):
                if not is_quarantined_page:
                    for var in extract_name_variants(ten_giong_val):
                        if not _is_parent_crop_variant(var):
                            variety_alias_pool.add(var)
            else:
                findings.append({
                    "tier": "tier3_blocking",
                    "code": "INFOBOX_TITLE_MISMATCH",
                    "page_id": pid,
                    "title": title,
                    "message": f"Infobox TenGiong='{ten_giong_val}' lệch hoàn toàn với tiêu đề trang giống '{title}'.",
                })
        variety_alias_pool.discard(title)
        if forbidden_q_aliases:
            variety_alias_pool = {a for a in variety_alias_pool if norm_vi_key(a) not in forbidden_q_aliases}

    return TaxonomyAssessment(
        page_id=pid,
        title=title,
        crop_key=crop_key,
        crop_slug=crop_slug,
        crop_ten=canon_crop_ten,
        cach_goi=sorted(crop_alias_pool),
        variety_key=variety_key,
        variety_cach_goi=sorted(variety_alias_pool),
        primary_family=primary_family,
        primary_genus=primary_genus,
        primary_species=primary_species,
        taxonomy_nodes=taxonomy_nodes,
        auto_fixes=auto_fixes,
        triage_findings=findings,
    )

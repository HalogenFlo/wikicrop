"""WikiCrop-KG v6.0 — EDC Canonicalization, composite trait buckets, and bio/chem guards (F-73, F-78)."""

from __future__ import annotations

import copy
import re
import unicodedata
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi

_ORTHO_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("oá", "óa"),
    ("oà", "òa"),
    ("oả", "ỏa"),
    ("oã", "õa"),
    ("oạ", "ọa"),
    ("uý", "úy"),
    ("uỳ", "ùy"),
    ("uỷ", "ủy"),
    ("uỹ", "ũy"),
    ("uỵ", "ụy"),
    ("prôtein", "protein"),
    ("axít", "axit"),
    ("urê", "ure"),
    ("uré", "ure"),
    ("nẩy", "nảy"),
)

_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉²³", "012345678923")

_GENERIC_PREFIX_RE = {
    "SauBenh": re.compile(r"^(?:bệnh|con|loài|sâu hại)\s+", re.IGNORECASE),
    "DiaDanh": re.compile(r"^(?:tỉnh|thành phố|vùng|huyện)\s+", re.IGNORECASE),
    "GiaiDoanSinhTruong": re.compile(r"^(?:giai đoạn|thời kỳ|thời điểm|lúc|khi)\s+", re.IGNORECASE),
}

# Trailing stage/part modifiers safe to strip when canonicalizing a TinhTrang concept name
# (observations still preserve full qualifier_part / stage_name / season in composite bucket keys).
_TINH_TRANG_TRAILING_MODS_RE = re.compile(
    r"\s+(?:cây\s+con|cây\s+trưởng\s+thành|trưởng\s+thành|lúc\s+chín|khi\s+chín|lúc\s+thu\s+hoạch|cây)$",
    re.IGNORECASE,
)

# Chemical classification for F-78: prevent element <-> oxide <-> fertilizer cross-merging.
_CHEM_ELEMENTS: frozenset[str] = frozenset({
    "kali", "k", "lan", "p", "dam", "nito", "n", "canxi", "ca",
    "magie", "mg", "luu huynh", "s", "sat", "fe", "kem", "zn",
    "dong", "cu", "bo", "b", "mangan", "mn", "silic", "si", "molipden", "mo",
})
_CHEM_OXIDES: frozenset[str] = frozenset({
    "k2o", "p2o5", "cao", "mgo", "so3", "sio2", "fe2o3", "zno", "cuo", "b2o3", "mno",
})
_CHEM_FERTILIZER_KEYWORDS: frozenset[str] = frozenset({
    "kali clorua", "kcl", "kali sunfat", "k2so4", "kali nitrat", "kno3",
    "super lan", "supe lan", "lan nung chay", "lan van dien", "dap", "map",
    "voi", "voi bot", "voi song", "voi nung", "voi nong nghiep", "dolomite",
    "phan ure", "ure", "phan dam ure", "dam ure", "urea",
    "npk", "sa", "dam sunfat", "phan lan", "phan kali", "phan dam", "phan chuong",
    "phan huu co", "phan vi sinh",
})

_UREA_SYNONYMS: frozenset[str] = frozenset({
    "phan ure", "phan dam ure", "dam ure", "ure", "urea",
})

_NON_PLANT_TAXON_TOKENS: frozenset[str] = frozenset({
    "fungi", "animalia", "insecta", "bacteria", "oomycota", "oomycetes",
    "ascomycota", "basidiomycota", "arthropoda", "nematoda", "viruses", "virus",
    "protozoa", "chromista", "mollusca", "gastropoda", "arachnida", "acari",
    "lepidoptera", "coleoptera", "hemiptera", "homoptera", "diptera", "thysanoptera",
    "nấm", "vi khuẩn", "côn trùng", "động vật", "tuyến trùng", "nhện",
})

# Distinct SauBenh heads that must never be conflated even via noisy aliases (F-78).
_DISTINCT_PEST_HEAD_PAIRS: frozenset[frozenset[str]] = frozenset({
    frozenset({"than thu", "dom la"}),
    frozenset({"suong mai", "dom nau"}),
    frozenset({"sau duc qua", "sau xam"}),
    frozenset({"sau ve bua", "ruoi duc la"}),
    frozenset({"heo xanh vi khuan", "heo ru"}),
    frozenset({"vang la", "kham vang"}),
})


def _strip_accents(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text or "").replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", nfc)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _norm_ascii(text: str) -> str:
    s = _strip_accents(text).lower().translate(_SUBSCRIPT_MAP)
    s = s.replace("p205", "p2o5").replace("k20", "k2o")
    return re.sub(r"\s+", " ", s).strip()


def _norm_ortho(text: str) -> str:
    s = norm_vi_key(text).translate(_SUBSCRIPT_MAP)
    for src, dst in _ORTHO_REPLACEMENTS:
        s = s.replace(src, dst)
    s = re.sub(r"\bP205\b", "P2O5", s, flags=re.IGNORECASE)
    s = re.sub(r"\bK20\b", "K2O", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def _canonical_trait_head(text: str) -> str:
    """Strip trailing stage/part modifiers from a TinhTrang label while preserving non-empty core."""
    cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()
    while True:
        candidate = _TINH_TRANG_TRAILING_MODS_RE.sub("", cleaned).strip()
        if candidate and candidate != cleaned and len(candidate) >= 3:
            cleaned = candidate
        else:
            break
    return cleaned


def _chemical_category(name: str, sub_label: str) -> str:
    low = _norm_ascii(name)
    if not low:
        return "unknown"
    if low in _CHEM_OXIDES:
        return "oxide"
    if sub_label == "SanPhamVatTu" or low in _CHEM_FERTILIZER_KEYWORDS:
        return "fertilizer"
    if low.startswith(("phan ", "super ", "supe ", "che pham ", "thuoc ", "voi ")):
        return "fertilizer"
    if low in _CHEM_ELEMENTS:
        return "element"
    return "other"


def _chemical_canonical_key(name: str, sub_label: str) -> str:
    low = _norm_ascii(name)
    low = re.sub(r"(?<=\d)\s+(?=(?:ec|wp|wg|sc|sl|wsg|ew|gr|sp|od|fs|wdg)\b)", "", low)
    low = re.sub(r"\bnpk\s*\(\s*(\d{1,2}[-:]\d{1,2}[-:]\d{1,2}(?:[-+][a-z0-9]+)?)\s*\)", r"npk \1", low)
    if low in _UREA_SYNONYMS:
        return "phan_ure"
    return slugify_vi(low)


def _pest_head_ascii(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", name or "")).strip()
    cleaned = _GENERIC_PREFIX_RE["SauBenh"].sub("", cleaned).strip()
    return _norm_ascii(cleaned)


def composite_trait_bucket_key(obs: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """Return composite key (norm_attr, norm_part, norm_stage, norm_season, canonical_unit) (F-73)."""
    attr = obs.get("attribute_canonical") or obs.get("trait_name") or ""
    part = obs.get("qualifier_part") or obs.get("bo_phan") or ""
    stage = obs.get("stage_name") or obs.get("giai_doan") or ""
    season = obs.get("season") or obs.get("thoi_vu") or ""
    unit = obs.get("canonical_unit") or obs.get("unit_raw") or ""
    return (
        _norm_ortho(str(attr)),
        _norm_ortho(str(part)),
        _norm_ortho(str(stage)),
        _norm_ortho(str(season)),
        norm_vi_key(str(unit)),
    )


def _numeric_range(obs: dict[str, Any]) -> tuple[float | None, float | None]:
    lo = obs.get("canonical_value_min")
    hi = obs.get("canonical_value_max")
    if lo is None and hi is None:
        lo = obs.get("gia_tri_min")
        hi = obs.get("gia_tri_max")
    lo_f = float(lo) if lo is not None else None
    hi_f = float(hi) if hi is not None else None
    if lo_f is not None and hi_f is not None and lo_f > hi_f:
        lo_f, hi_f = hi_f, lo_f
    return lo_f, hi_f


def _ranges_conflict(
    a_lo: float | None,
    a_hi: float | None,
    b_lo: float | None,
    b_hi: float | None,
    rel_tol: float = 0.05,
) -> bool:
    if a_lo is None and a_hi is None:
        return False
    if b_lo is None and b_hi is None:
        return False
    a_min = float("-inf") if a_lo is None else a_lo
    a_max = float("inf") if a_hi is None else a_hi
    b_min = float("-inf") if b_lo is None else b_lo
    b_max = float("inf") if b_hi is None else b_hi
    ref = max(
        abs(x) for x in (a_lo, a_hi, b_lo, b_hi) if x is not None
    ) if any(x is not None for x in (a_lo, a_hi, b_lo, b_hi)) else 1.0
    tol = max(rel_tol * ref, 1e-6)
    return (a_max + tol < b_min) or (b_max + tol < a_min)


def mark_conflicts_v60(observations: list[dict[str, Any]]) -> int:
    """Flag numeric conflicts strictly within identical (subject_key, composite_trait_bucket_key)."""
    buckets: dict[tuple[str, tuple[str, str, str, str, str]], list[tuple[int, float | None, float | None]]] = {}
    for idx, obs in enumerate(observations):
        obs["conflict_flag"] = False
        if obs.get("ocr_temp_suspect") or obs.get("unit_conversion_status") == "unconverted":
            continue
        lo, hi = _numeric_range(obs)
        if lo is None and hi is None:
            continue
        subj = norm_vi_key(str(obs.get("subject_key") or ""))
        key = (subj, composite_trait_bucket_key(obs))
        buckets.setdefault(key, []).append((idx, lo, hi))

    flagged: set[int] = set()
    for items in buckets.values():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            idx_a, a_lo, a_hi = items[i]
            for j in range(i + 1, len(items)):
                idx_b, b_lo, b_hi = items[j]
                if _ranges_conflict(a_lo, a_hi, b_lo, b_hi):
                    flagged.add(idx_a)
                    flagged.add(idx_b)

    for idx in flagged:
        observations[idx]["conflict_flag"] = True
    return len(flagged)


def scope_growth_stage_key(stage_code: str, crop_slug: str) -> str:
    """Return a crop-scoped growth stage key so R1/R6/V1 never collide across crops."""
    crop_s = slugify_vi(crop_slug or "unknown")
    stage_s = slugify_vi(stage_code or "unknown")
    return f"giaidoan:{crop_s}:{stage_s}"


def can_merge_entities_v60(ent_a: dict[str, Any], ent_b: dict[str, Any]) -> bool:
    """Biological & chemical compatibility guard deciding whether two entities may merge (F-78)."""
    label_a = str(ent_a.get("sub_label") or ent_a.get("label") or "").strip()
    label_b = str(ent_b.get("sub_label") or ent_b.get("label") or "").strip()
    if not label_a or label_a != label_b:
        return False

    name_a = str(ent_a.get("ten") or "").strip()
    name_b = str(ent_b.get("ten") or "").strip()
    if not name_a or not name_b:
        return False

    # SauBenh: never allow alias hijacking across distinct canonical disease/pest heads
    if label_a == "SauBenh":
        head_a = _pest_head_ascii(name_a)
        head_b = _pest_head_ascii(name_b)
        if not head_a or not head_b:
            return False
        if frozenset({head_a, head_b}) in _DISTINCT_PEST_HEAD_PAIRS:
            return False
        # Require matching canonical names (ignoring prefix/diacritics/orthography), never alias bridge
        return head_a == head_b

    # HoatChatDuongChat & SanPhamVatTu: block element <-> oxide <-> fertilizer cross-merging
    if label_a in {"HoatChatDuongChat", "SanPhamVatTu"}:
        cat_a = _chemical_category(name_a, label_a)
        cat_b = _chemical_category(name_b, label_b)
        if cat_a != cat_b:
            return False
        key_a = _chemical_canonical_key(name_a, label_a)
        key_b = _chemical_canonical_key(name_b, label_b)
        return key_a == key_b

    # TinhTrang: strip trailing stage/part modifiers so "Chiều cao cây" & "Chiều cao cây con" merge
    if label_a == "TinhTrang":
        core_a = _norm_ascii(_canonical_trait_head(name_a))
        core_b = _norm_ascii(_canonical_trait_head(name_b))
        return bool(core_a and core_a == core_b)

    # Other labels: allow exact case/whitespace/orthographic/diacritic variants (with optional prefix strip)
    prefix_re = _GENERIC_PREFIX_RE.get(label_a)
    clean_a = prefix_re.sub("", name_a).strip() if prefix_re else name_a
    clean_b = prefix_re.sub("", name_b).strip() if prefix_re else name_b
    norm_a = _norm_ascii(_norm_ortho(clean_a))
    norm_b = _norm_ascii(_norm_ortho(clean_b))
    return bool(norm_a and norm_a == norm_b)


def _is_non_plant_taxon(ent: dict[str, Any]) -> bool:
    label = str(ent.get("sub_label") or ent.get("label") or "")
    if label != "PhanLoaiSinhHoc":
        return False
    kingdom = _norm_ascii(str(ent.get("kingdom") or ent.get("gioi") or ""))
    if kingdom and kingdom != "plantae" and kingdom != "thuc vat":
        return True
    ten_ascii = _norm_ascii(str(ent.get("ten") or ""))
    parent_ascii = _norm_ascii(str(ent.get("parent_taxon") or ""))
    combined = f"{ten_ascii} {parent_ascii}"
    return any(tok in combined.split() for tok in _NON_PLANT_TAXON_TOKENS)


def _canonical_entity_name(label: str, members: list[dict[str, Any]]) -> str:
    names = [str(m.get("ten") or "").strip() for m in members if str(m.get("ten") or "").strip()]
    if not names:
        return ""
    if label == "TinhTrang":
        cores = [_canonical_trait_head(n) for n in names]
        # Prefer shortest core name with Vietnamese diacritics/capitalization
        cores.sort(key=lambda s: (len(s), not any(ord(c) > 127 for c in s), not s[0].isupper(), s))
        return cores[0]
    # Prefer capitalized diacritic form, then shortest clean surface
    names.sort(key=lambda s: (not s[0].isupper(), not any(ord(c) > 127 for c in s), len(s), s))
    return names[0]


def canonicalize_bundle_v60(
    entities: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> dict[str, Any]:
    """Canonicalize entities across all labels, remap observations/relationships, and mark conflicts."""
    ent_copies = [copy.deepcopy(e) for e in entities]
    obs_copies = [copy.deepcopy(o) for o in observations]
    rel_copies = [copy.deepcopy(r) for r in relationships]

    non_plant_taxa: list[str] = []
    clusters: list[list[dict[str, Any]]] = []
    for ent in ent_copies:
        sub_label = str(ent.get("sub_label") or ent.get("label") or "")
        if _is_non_plant_taxon(ent):
            ent["kingdom"] = ent.get("kingdom") or "non_plant"
            ent["is_plant"] = False
            if not ent.get("vai_tro"):
                ent["vai_tro"] = "phi_thuc_vat"
            ek = str(ent.get("entity_key") or "")
            if ek:
                non_plant_taxa.append(ek)
        elif sub_label == "PhanLoaiSinhHoc" and not ent.get("kingdom"):
            ent["kingdom"] = "Plantae"
            ent["is_plant"] = True

        placed = False
        for cluster in clusters:
            if can_merge_entities_v60(cluster[0], ent):
                cluster.append(ent)
                placed = True
                break
        if not placed:
            clusters.append([ent])

    merged_entities: list[dict[str, Any]] = []
    key_remap: dict[str, str] = {}
    for cluster in clusters:
        rep = copy.deepcopy(cluster[0])
        sub_label = str(rep.get("sub_label") or rep.get("label") or "")
        canonical_key = str(rep.get("entity_key") or "")
        canonical_ten = _canonical_entity_name(sub_label, cluster)
        rep["ten"] = canonical_ten
        alias_pool: list[str] = []
        seen_alias: set[str] = {norm_vi_key(canonical_ten)}
        for m in cluster:
            mk = str(m.get("entity_key") or "")
            if mk and canonical_key:
                key_remap[mk] = canonical_key
            for candidate in (
                [m.get("ten")]
                + list(m.get("aliases") or [])
                + list(m.get("cach_goi") or [])
            ):
                s = str(candidate or "").strip()
                nk = norm_vi_key(s)
                if s and nk and nk not in seen_alias:
                    seen_alias.add(nk)
                    alias_pool.append(s)
        rep["aliases"] = alias_pool
        rep["cach_goi"] = list(alias_pool)
        merged_entities.append(rep)

    def _rk(k: Any) -> Any:
        if isinstance(k, str) and k in key_remap:
            return key_remap[k]
        return k

    for obs in obs_copies:
        for field in ("subject_key", "baseline_subject_key", "trait_key"):
            if obs.get(field):
                obs[field] = _rk(obs[field])
        for list_field in ("target_pest_keys", "product_keys", "active_ingredient_keys", "concept_keys"):
            if isinstance(obs.get(list_field), list):
                obs[list_field] = list(dict.fromkeys(_rk(x) for x in obs[list_field] if x))

    dedup_rels: list[dict[str, Any]] = []
    seen_rels: set[tuple[str, str, str]] = set()
    for rel in rel_copies:
        src = _rk(rel.get("src_key"))
        dst = _rk(rel.get("dst_key"))
        rtype = str(rel.get("rel_type") or "")
        if src and dst and src == dst:
            continue
        sig = (rtype, str(src or ""), str(dst or ""))
        if sig in seen_rels:
            continue
        seen_rels.add(sig)
        rel["src_key"] = src
        rel["dst_key"] = dst
        dedup_rels.append(rel)

    conflict_count = mark_conflicts_v60(obs_copies)
    return {
        "entities": merged_entities,
        "observations": obs_copies,
        "relationships": dedup_rels,
        "key_remap": key_remap,
        "conflict_count": conflict_count,
        "non_plant_taxa": non_plant_taxa,
    }

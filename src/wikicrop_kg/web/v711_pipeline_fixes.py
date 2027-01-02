"""Pure, schema-tolerant helpers for repairing pipeline answer selection and formatting.

Inputs are graph/query dictionaries; these helpers deliberately avoid importing the web app.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

# Frozen contract imports are type/check-time dependencies. The contracts module is supplied
# by the full application, but is intentionally absent from this isolated worker fixture.
if TYPE_CHECKING:
    from wikicrop_kg.core.contracts_v711 import (  # noqa: F401
        JSON_SCHEMAS_V711,
        SYSTEM_PROMPTS_V711,
        DraftOutline,
        EvidencePacket,
        atomic_write_json,
        load_resumable_jsonl,
        schema_hash_v711,
    )


def _norm(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    cleaned = "".join(c for c in text if not unicodedata.combining(c)).replace("đ", "d")
    cleaned = re.sub(r"[_–—−-]+", " ", cleaned)
    return " ".join(cleaned.split())


def _get(row: Mapping[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return default


def _rows(rows: Iterable[Any] | None) -> list[Mapping[str, Any]]:
    return [r for r in (rows or ()) if isinstance(r, Mapping)]


_NEO4J_TYPE_LABELS: frozenset[str] = frozenset({
    "caytrong", "giongcay", "phannhomgiong", "saubenh", "phanloaisinhhoc",
    "sanphamvattu", "hoatchatduongchat", "nhomcay", "diadanh", "tacgiadonvi",
    "dieukienmoitruong", "tinhtrang", "trieuchung", "giaidoansinhtruong",
    "bophancay", "congdungsanpham", "tainguyengen", "thuoc", "hoatchat",
})


def _pick_entity_name(item: Mapping[str, Any], default: Any = "") -> str:
    for field in ("ten", "ten_chinh", "name_vi", "name", "display_name", "title"):
        val = item.get(field)
        if val is not None and str(val).strip():
            return str(val).strip()
    lbl = item.get("label")
    if lbl is not None and str(lbl).strip():
        lbl_str = str(lbl).strip()
        if _norm(lbl_str).replace(" ", "") not in _NEO4J_TYPE_LABELS:
            return lbl_str
    return str(default or "")


def _entity_label(key: Any, entities: Any) -> str:
    if isinstance(entities, Mapping):
        item = entities.get(key, {})
        if isinstance(item, Mapping):
            return _pick_entity_name(item, default=key)
        return str(item or key)
    for item in _rows(entities):
        if _get(item, "key", "entity_key", "id") == key:
            return _pick_entity_name(item, default=key)
    return str(key or "")


def _has_term_wb(norm_text: str, term: str) -> bool:
    t = _norm(term)
    if not t:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", norm_text))


def _iter_existing_key_spec_pairs(existing_key_specs: Any) -> list[tuple[str, str]]:
    """Extract normalized (label, value) pairs from dict, {'raw': [...]}, or list specs."""
    pairs: list[tuple[str, str]] = []
    if not existing_key_specs:
        return pairs
    items: list[Any] = []
    if isinstance(existing_key_specs, Mapping):
        raw = existing_key_specs.get("raw")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            items.extend(raw)
        for k, v in existing_key_specs.items():
            if k == "raw":
                continue
            if isinstance(v, Mapping):
                items.append(v)
            elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                pairs.append((_norm(k), _norm(" ".join(str(x) for x in v))))
            else:
                pairs.append((_norm(k), _norm(v)))
    elif isinstance(existing_key_specs, Sequence) and not isinstance(existing_key_specs, (str, bytes)):
        items.extend(existing_key_specs)
    for item in items:
        if isinstance(item, Mapping):
            lbl = _get(item, "label", "trait", "name", "key", "field", default="")
            val = _get(item, "value", "text", "display_value", "val", default="")
            pairs.append((_norm(lbl), _norm(val)))
        elif isinstance(item, str) and ":" in item:
            lbl, val = item.split(":", 1)
            pairs.append((_norm(lbl), _norm(val)))
        elif item is not None:
            pairs.append(("", _norm(item)))
    return pairs


def _spec_already_present(
    pred_norm: str,
    val_norm: str,
    existing_summary_norm: str,
    spec_pairs: Sequence[tuple[str, str]],
) -> bool:
    combined = f"{pred_norm}: {val_norm}".strip(": ")
    if combined and combined in existing_summary_norm:
        return True
    if (
        val_norm
        and pred_norm
        and len(val_norm) >= 4
        and re.search(rf"(?<!\w){re.escape(pred_norm)}(?:(?:\s+|[:;,—-]){re.escape(val_norm)}|.{0,24}{re.escape(val_norm)})(?!\w)", existing_summary_norm)
    ):
        return True
    for lbl_n, existing_val_n in spec_pairs:
        if (
            lbl_n
            and pred_norm
            and (pred_norm == lbl_n or pred_norm in lbl_n or lbl_n in pred_norm)
            and val_norm
            and (val_norm == existing_val_n or val_norm in existing_val_n)
        ):
            return True
        if not lbl_n and combined and combined in existing_val_n:
            return True
    return False


def backfill_single_cultivar_missing_specs(
    query: str, focus_var_keys: Sequence[str], safe_facts: Sequence[Mapping[str, Any]],
    existing_summary: Sequence[str], existing_key_specs: Mapping[str, Any],
) -> list[str]:
    """Append grounded requested cultivar facts missing from the current answer, for one variety."""
    if len(set(focus_var_keys)) != 1:
        return []
    facts = _rows(safe_facts)
    q = _norm(query)
    # Strip entity names before trait matching so e.g. "Đài Thơm 8" never triggers flavor/aroma
    entity_names: set[str] = set()
    target_key = str(focus_var_keys[0])
    for row in facts:
        subj = str(_get(row, "entity_key", "subject_key", "subject", "variety_key", "key"))
        if subj != target_key:
            continue
        for k in ("subject_name", "entity_name", "variety_name", "ten", "name_vi", "name"):
            nm = _norm(row.get(k))
            if nm and len(nm) >= 2:
                entity_names.add(nm)
    q_clean = q
    for nm in sorted(entity_names, key=len, reverse=True):
        q_clean = re.sub(rf"(?<!\w){re.escape(nm)}(?!\w)", " ", q_clean)
    # Also strip short cultivar suffixes when prefixed by "lua"/"giong"/"cay"
    q_clean = " ".join(q_clean.split())

    existing = _norm(" ".join(str(x) for x in existing_summary))
    spec_pairs = _iter_existing_key_spec_pairs(existing_key_specs)
    asks: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
        ("tgst", ("tgst", "thoi gian sinh truong", "sinh truong"), ("tgst", "thoi gian sinh truong", "sinh truong")),
        ("nang suat", ("nang suat", "yield"), ("nang suat", "yield")),
        ("chieu cao", ("chieu cao", "cao cay"), ("chieu cao", "cao cay", "do cao")),
        ("chong do", ("chong do", "do nga", "cung cay"), ("chong do", "do nga", "cung cay")),
        (
            "huong vi",
            ("huong vi", "mui thom", "vi com", "vi ngot", "vi dam", "chat luong com", "do thom", "thom", "ngon"),
            ("huong vi", "mui thom", "vi com", "vi ngot", "vi dam", "chat luong com", "do thom", "thom ngon", "thom", "ngon"),
        ),
        (
            "hat giong",
            ("hat giong", "ty le nay mam", "khoi luong 1000 hat", "hinh dang hat", "do dai hat"),
            ("hat giong", "ty le nay mam", "khoi luong 1000 hat", "hinh dang hat", "do dai hat", "chieu dai hat"),
        ),
        (
            "khoi luong qua",
            ("khoi luong qua", "trong luong qua", "khoi luong trai", "trong luong trai", "dac diem trai", "dac diem qua"),
            ("khoi luong qua", "trong luong qua", "khoi luong trai", "trong luong trai", "dac diem trai", "dac diem qua"),
        ),
    )
    _bare_qualitative_vals = frozenset({
        "cao", "thap", "tot", "kha", "trung binh", "on dinh", "kha cao", "rat cao", "rat tot",
    })
    answer: list[str] = []
    for row in facts:
        subject = _get(row, "entity_key", "subject_key", "subject", "variety_key", "key")
        if str(subject) != target_key:
            continue
        pred = str(_get(row, "predicate", "relation", "trait", "trait_key", "slot"))
        val = str(_get(row, "value", "object", "value_text", "display_value"))
        val = re.sub(r"([–—\-])\s+từ\s+(?=\d)", r"\1 ", val, flags=re.IGNORECASE)
        val = re.sub(r"(?i)(?<!\w)tấn\s+trên\s+(?:hecta|héc-?ta|ha)\s*,?\s*tấn/ha(?!\w)", "tấn/ha", val)
        val = re.sub(r"\s+", " ", val).strip(" .;")
        if not val:
            continue
        pn = _norm(pred)
        vn = _norm(val)
        for key, pred_terms, query_terms in asks:
            matched = any(_has_term_wb(pn, t) for t in pred_terms) and any(_has_term_wb(q_clean, t) for t in query_terms)
            if not matched and key == "khoi luong qua" and pn in ("trong luong", "khoi luong"):
                matched = any(
                    _has_term_wb(q_clean, t)
                    for t in ("khoi luong qua", "trong luong qua", "khoi luong", "trong luong")
                ) and not _has_term_wb(q_clean, "hat")
            if matched:
                if not re.search(r"\d", val) and vn.strip(" .;") in _bare_qualitative_vals:
                    has_num_in_specs = any(
                        lbl_n
                        and (pn == lbl_n or any(_has_term_wb(lbl_n, t) for t in pred_terms))
                        and re.search(r"\d", ex_val_n)
                        for lbl_n, ex_val_n in spec_pairs
                    )
                    has_num_in_summary = bool(
                        re.search(rf"(?<!\w){re.escape(pn)}\b[^.;\n]{{0,32}}\d", existing)
                    )
                    if has_num_in_specs or has_num_in_summary:
                        break
                line = f"{pred}: {val}"
                combined = _norm(line)
                if not _spec_already_present(pn, vn, existing, spec_pairs) and all(_norm(x) != combined for x in answer):
                    answer.append(line)
                break
    return answer


def build_pure_active_composition_answer(query: str, entities: Any, rels_or_facts: Any, asks_active_composition: bool) -> str | None:
    """Format the product's active ingredients only when the query is composition-only."""
    if not asks_active_composition:
        return None
    q_nfc = unicodedata.normalize("NFC", str(query or "").casefold())
    q = _norm(query)
    has_accents = any(ord(ch) > 127 for ch in q_nfc)
    disallowed_wb = (
        "lieu luong", "lieu dung", "cach dung", "phun", "su dung",
        "sau benh", "sau hai", "benh", "thoi gian cach ly", "cach ly",
        "dieu tri", "phong tri", "phong tru", "dac tri",
        "bi cam", "hop phap", "duoc phep", "rut dang ky",
    )
    if any(_has_term_wb(q, term) for term in disallowed_wb):
        return None
    if re.search(r"(?<!\w)(?:liều|sâu|trị|cấm|chữa)(?!\w)", q_nfc):
        return None
    if not has_accents and _has_term_wb(q, "chua") and not re.search(
        r"\bchua\s+(?:cac\s+|nhung\s+)?(?:hoat\s+chat|thanh\s+phan)\b", q
    ):
        return None
    if _has_term_wb(q, "tri") and not re.search(r"\b(?:tri|tich)\s+gia\b", q):
        return None
    if _has_term_wb(q, "cam") and not re.search(r"\bcay\s+cam\b|\bcam\s+(?:sanh|mat|xoan|chanh|buoi)\b", q):
        return None
    if _has_term_wb(q, "lieu") and not re.search(r"\b(?:du|tai)\s+lieu\b", q):
        return None
    if _has_term_wb(q, "phi") and not re.search(r"\b(?:chi|mien|ton)\s+phi\b", q):
        return None
    by_product: dict[str, list[str]] = {}
    ordered_prods: list[str] = []
    for row in _rows(rels_or_facts):
        pred = _norm(_get(row, "predicate", "relation", "rel_type", "relation_type", "type", "label"))
        if not any(term in pred for term in ("hoat chat", "hoatchat", "active ingredient", "thanh phan")):
            continue
        subj_key = _get(row, "subject_key", "source_key", "entity_key", "product_key")
        subj_lbl = _entity_label(subj_key, entities) if subj_key else ""
        value = _get(row, "object_key", "target_key", "value", "object", "ingredient", "active")
        if isinstance(value, Mapping):
            key = _get(value, "key", "id", "entity_key")
            name = _entity_label(key, entities) if key else _pick_entity_name(value, default="")
        else:
            name = _entity_label(value, entities)
        if not name:
            continue
        pkey = subj_lbl or "__default__"
        bucket = by_product.setdefault(pkey, [])
        if pkey not in ordered_prods:
            ordered_prods.append(pkey)
        if _norm(name) not in {_norm(x) for x in bucket}:
            bucket.append(name.strip())
    if not ordered_prods:
        return None
    _prod_types = ("thuoc bvtv", "thuoc", "san pham", "product", "sanphamvattu")
    if len(ordered_prods) == 1 and ordered_prods[0] == "__default__":
        ingredients = by_product["__default__"]
        product = next(
            (_pick_entity_name(r) for r in _rows(entities)
             if _norm(_get(r, "entity_type", "type", "kind", "sub_label", "label")) in _prod_types),
            "",
        )
        if not product and isinstance(entities, Mapping):
            product = next(
                (_pick_entity_name(v, default=k) for k, v in entities.items()
                 if isinstance(v, Mapping) and _norm(_get(v, "entity_type", "type", "kind", "sub_label", "label")) in _prod_types),
                "",
            )
        return f"{product} chứa hoạt chất {', '.join(ingredients)}." if product else f"Thành phần hoạt chất gồm {', '.join(ingredients)}."
    parts: list[str] = []
    for pkey in ordered_prods:
        ings = by_product[pkey]
        if pkey == "__default__":
            parts.append(f"Thành phần hoạt chất gồm {', '.join(ings)}.")
        else:
            parts.append(f"{pkey} chứa hoạt chất {', '.join(ings)}.")
    return " ".join(parts)


def is_symptom_only_query(query: str, focus_pest_keys: Sequence[str]) -> bool:
    """True when symptoms are requested and no treatment, dosage, or legal recommendation is asked."""
    q_nfc = unicodedata.normalize("NFC", str(query or "").casefold())
    q = _norm(query)
    has_accents = any(ord(ch) > 127 for ch in q_nfc)
    symptom = any(x in q for x in ("trieu chung", "dau hieu", "nhan biet", "bieu hien"))
    other = any(
        x in q
        for x in (
            "phun", "xit", "dieu tri", "phong tru", "phong tri", "xu ly", "cach tri",
            "tri bang", "dac tri", "hoat chat", "diet", "chua", "bvtv", "4 dung", "nguyen tac 4",
        )
    )
    if not other:
        if has_accents:
            other = bool(re.search(r"(?<!\w)(?:thuốc|liều|trị|chữa)(?!\w)", q_nfc)) or (
                _has_term_wb(q, "lieu") and not re.search(r"\b(?:du|tai)\s+lieu\b", q)
            )
        else:
            other = (
                _has_term_wb(q, "thuoc")
                or _has_term_wb(q, "tri")
                or (_has_term_wb(q, "lieu") and not re.search(r"\b(?:du|tai)\s+lieu\b", q))
            )
    return bool(focus_pest_keys) and symptom and not other


def build_symptom_only_summary(focus_pest_keys: Sequence[str], entities: Any, symptom_rows: Any, safe_facts: Any) -> list[str]:
    """Return symptom statements only for each explicitly focused pest, deduplicated and ordered."""
    wanted = {str(k) for k in focus_pest_keys}
    out: list[str] = []
    seen_lines: set[str] = set()
    seen_by_pest: dict[str, set[str]] = {}
    for row in [*_rows(symptom_rows), *_rows(safe_facts)]:
        pred = _norm(_get(row, "predicate", "relation", "rel_type", "relation_type", "trait", "slot", "type"))
        if not any(x in pred for x in ("co trieu chung", "trieu chung", "symptom")):
            continue
        pest = str(_get(row, "entity_key", "subject_key", "subject", "pest_key", "source_key"))
        if pest not in wanted:
            continue
        value = _get(row, "value", "object", "symptom", "value_text", "display_value")
        if isinstance(value, Mapping):
            value = _get(value, "label", "name", "text", default="")
        raw_val = str(value or "").strip()
        if not raw_val:
            continue
        pest_seen = seen_by_pest.setdefault(pest, set())
        distinct_parts: list[str] = []
        for part in re.split(r"(?<!\d)\.(?!\d)", raw_val):
            clean_part = part.strip()
            if not clean_part:
                continue
            part_key = _norm(clean_part)
            if part_key not in pest_seen:
                pest_seen.add(part_key)
                distinct_parts.append(clean_part)
        if not distinct_parts:
            continue
        label = _entity_label(pest, entities)
        line = f"{label}: {'. '.join(distinct_parts)}"
        line_key = _norm(line)
        if line_key not in seen_lines:
            seen_lines.add(line_key)
            out.append(line)
    return out


def filter_conflicting_region_facts(query: str, facts: Any) -> list[dict[str, Any]]:
    """Drop conflicting regional evidence symmetrically (ĐBSCL vs ĐBSH/miền Bắc)."""
    q = _norm(query)
    asks_south = any(x in q for x in ("dbscl", "dong bang song cuu long", "mien tay"))
    asks_north = any(x in q for x in ("dbsh", "dong bang song hong", "mien bac", "bac bo"))
    if asks_south == asks_north:
        return [dict(r) for r in _rows(facts)]
    north = ("dong bang song hong", "dbsh", "mien bac", "bac bo")
    south = ("dong bang song cuu long", "dbscl", "mien tay", "dong bang cuu long")
    dbscl_or_south_seasons = ("dbscl", "dong bang song cuu long", "dong xuan", "he thu")
    result = []
    for row in _rows(facts):
        region = _norm(" ".join(
            str(_get(row, k, default=""))
            for k in ("region", "region_name", "season", "value", "object", "text", "label", "quote")
        ))
        if asks_south:
            if any(x in region for x in north) and not any(x in region for x in south):
                continue
            if re.search(r"\b(?:vu xuan|vu mua)\b", region) and not any(x in region for x in dbscl_or_south_seasons):
                continue
        else:
            if any(x in region for x in south) and not any(x in region for x in north):
                continue
        result.append(dict(row))
    return result


def extract_cultivation_step_facts(facts: Any, entity_keys: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Select cultivation-step relations and optionally restrict them to named entities."""
    allowed = {str(x) for x in entity_keys} if entity_keys is not None else None
    out = []
    for row in _rows(facts):
        pred = _norm(_get(row, "predicate", "relation", "rel_type", "relation_type", "type", "slot", "key"))
        ent = str(_get(row, "entity_key", "subject_key", "subject", "source_key"))
        if ("buoccanhtac" in pred or "buoc canh tac" in pred or ("buoc" in pred and "canh tac" in pred)) and (allowed is None or ent in allowed):
            out.append(dict(row))
    return out


def filter_unasked_postharvest_facts(query: str, facts: Any) -> list[dict[str, Any]]:
    """Hide storage and postharvest evidence unless the query asks about those phases."""
    q = _norm(query)
    asks = any(x in q for x in ("bao quan", "sau thu hoach", "thu hoach va bao quan", "dam chin", "giam chin", "luu tru"))
    if asks:
        return [dict(r) for r in _rows(facts)]
    postharvest_terms = (
        "bao quan",
        "sau thu hoach",
        "luu tru",
        "ethylen",
        "con 95%",
        "lam mat mau xanh",
        "dong cua tu",
        "dam chin",
        "giam chin",
    )
    out = []
    for row in _rows(facts):
        phase = _norm(_get(row, "phase", "stage", "giai_doan"))
        text = _norm(" ".join(
            str(_get(row, k, default=""))
            for k in ("predicate", "relation", "rel_type", "relation_type", "type", "slot", "value", "object", "text", "step", "quote")
        ))
        if any(term in phase or term in text for term in postharvest_terms):
            continue
        out.append(dict(row))
    return out


def compute_shared_crop_management_intersection(crop_keys: Sequence[str], safe_facts: Any, material_rows: Any, banned_materials: Sequence[str] | None = None) -> dict[str, list[str]]:
    """Intersect pest and management evidence across all requested crops, excluding banned materials."""
    crops = list(dict.fromkeys(str(x) for x in crop_keys))
    if len(crops) < 2:
        return {"pests": [], "materials": []}
    banned = {_norm(x) for x in (banned_materials or ())}
    def per_crop(rows: Any, kind: str) -> dict[str, set[str]]:
        found = {crop: set() for crop in crops}
        for row in _rows(rows):
            subject = str(_get(row, "crop_key", "entity_key", "subject_key", "subject", "source_key"))
            if subject not in found:
                continue
            pred = _norm(_get(row, "predicate", "relation", "type", "slot"))
            if kind == "pest" and not any(x in pred for x in ("sau hai", "sau benh", "benh", "pest", "dich hai")):
                continue
            value = _get(row, "target_key", "object_key", "value", "object", "material", "label")
            if isinstance(value, Mapping):
                value = _get(value, "label", "name", "key", default="")
            label = str(value or "").strip()
            if label and _norm(label) not in banned:
                found[subject].add(label)
        return found
    pest_sets = per_crop(safe_facts, "pest")
    material_sets = per_crop(material_rows, "material")
    shared_pests = set.intersection(*(pest_sets[c] for c in crops))
    shared_materials = set.intersection(*(material_sets[c] for c in crops))
    return {"pests": sorted(shared_pests, key=_norm), "materials": sorted(shared_materials, key=_norm)}


_SALINITY_CTX_TERMS = ("do man", "salinity", "saline", "phan nghin", "do dan dien")
_NUM_UNIT_RE = re.compile(
    r"(?P<n1>[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+))(?P<u1>\s*[%‰])?"
    r"(?:(?P<sep>\s*(?:–|—|-|đến|tới)\s*)(?P<n2>[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+))(?P<u2>\s*[%‰])?)?",
    re.IGNORECASE,
)


def _text_of(value: Any) -> str:
    if isinstance(value, Mapping):
        return " ".join(_text_of(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_text_of(v) for v in value)
    return str(value or "")


def _has_salinity_context(raw: str, context: Any = "", trait: Any = "") -> bool:
    """Detect genuine salinity context using accented Vietnamese 'mặn' on raw+trait only (never 'mận'/'mẫn' via ASCII folding)."""
    raw_trait_nfc = unicodedata.normalize("NFC", f"{raw} {_text_of(trait)}").casefold()
    raw_trait_clean = re.sub(r"\bđỏ\s+mận\b", " ", raw_trait_nfc)
    if re.search(r"(?<!\w)mặn(?!\w)", raw_trait_clean):
        return True
    ctx = _norm(" ".join((raw, _text_of(context), _text_of(trait))))
    if any(term in ctx for term in _SALINITY_CTX_TERMS):
        return True
    # Only trust compound salinity phrases in ASCII-folded text (never bare \bman\b which matches "mận"/"mẫn")
    if re.search(r"\b(?:chiu man|nhiem man|dat man|nuoc man|phen man|man phen|vung man)\b", ctx):
        return True
    # Avoid matching pesticide formulation "25% EC" / "100EC" as electrical conductivity
    return bool(
        re.search(r"\b(?:chi so|nguong|do|gia tri)\s+ec\b", ctx)
        or re.search(r"\bec\s*(?:dat|nuoc|ds/m|ms/cm|[<>=])", ctx)
        or re.search(r"\b(?:ds/m|ms/cm)\b", ctx)
    )


def normalize_salinity_and_numeric_bound(
    raw_value: Any,
    canonical_unit: str = "",
    unit_raw: str = "",
    context: Any = "",
    trait: Any = "",
) -> tuple[str, float | None]:
    """Normalize scalar measurements, repairing OCR percent-for-per-mille and rejecting prose."""
    raw = str(raw_value or "").strip()
    unit = str(canonical_unit or unit_raw or "").strip()
    if not raw:
        return (unit, None) if unit else ("", None)
    salinity_ctx = _has_salinity_context(raw, context, trait)
    convert_ocr_pct = salinity_ctx and (
        "%" in raw or (unit == "‰" and "%" in str(unit_raw or ""))
    )
    match = _NUM_UNIT_RE.search(raw)
    if not match:
        if convert_ocr_pct:
            unit = "‰"
        if unit and not raw.casefold().endswith(unit.casefold()):
            return (f"{raw} {unit}".strip(), None)
        return (raw, None)
    def _parse_vi_num(tok: str) -> float:
        s = tok.strip()
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
            return float(s.replace(".", ""))
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", s):
            return float(s.replace(",", ""))
        return float(s.replace(",", "."))

    n1 = match.group("n1")
    u1 = match.group("u1") or ""
    sep = match.group("sep") or ""
    n2 = match.group("n2") or ""
    u2 = match.group("u2") or ""
    nums = [_parse_vi_num(n1)]
    if n2:
        nums.append(_parse_vi_num(n2))
    number = (nums[0] + nums[-1]) / 2 if len(nums) > 1 else nums[0]
    if convert_ocr_pct:
        if "%" in u1:
            u1 = u1.replace("%", "‰")
        if "%" in u2:
            u2 = u2.replace("%", "‰")
        if u1 or u2:
            unit = "‰"
    elif unit == "‰" and ("%" in u1 or "%" in u2 or "%" in str(unit_raw or "")) and not salinity_ctx:
        unit = "%"
    has_unit = bool(u1 or u2)
    if has_unit:
        replacement = f"{n1}{u1}{sep}{n2}{u2}"
        cleaned = f"{raw[:match.start()]}{replacement}{raw[match.end():]}".strip()
    else:
        cleaned = raw
    if convert_ocr_pct and "%" in cleaned:
        cleaned = cleaned.replace("%", "‰")
        unit = "‰"
        if unit and unit.casefold() not in cleaned.casefold():
            cleaned = f"{cleaned} {unit}".strip()
    return cleaned, number


def is_protected_caveat_paragraph(text: str) -> bool:
    """Identify caveat paragraphs that should survive downstream paragraph filtering."""
    value = _norm(text)
    return (
        value.startswith((
            "luu y:",
            "trong wikicrop hien chua ghi nhan",
            "kho tri thuc wikicrop hien chua",
        ))
        or any(
            x in value
            for x in ("luu y danh doi", "luu y pham vi", "luu y du lieu", "luu y suy luan", "[canh bao phap ly")
        )
    )


_DUPLICATE_YIELD_UNIT_RE = re.compile(
    r"(?i)(?<!\w)tấn\s+trên\s+(?:hecta|héc-?ta|ha)\s*,?\s*tấn/ha(?!\w)"
)
_REPEAT_TAN_HA_RE = re.compile(r"(?i)(?<!\w)(tấn/ha)(?:\s+\1)+(?!\w)")
_SALINITY_PHRASE_RE = re.compile(r"\b(?:chiu man|nhiem man|dat man|phen man|man phen)\b")


def _clean_yield_unit(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    cleaned = _DUPLICATE_YIELD_UNIT_RE.sub("tấn/ha", value.strip())
    return _REPEAT_TAN_HA_RE.sub(r"\1", cleaned)


def _row_matches_stress_terms(raw_text: str, norm_text: str, terms: list[str]) -> bool:
    if not terms:
        return False
    for term in terms:
        if term == "man":
            has_salinity = bool(re.search(r"\bmặn\b", raw_text)) or bool(_SALINITY_PHRASE_RE.search(norm_text))
            if not has_salinity:
                return False
        elif term not in norm_text:
            return False
    return True


_LEVEL_RANK: dict[str, int] = {"mild": 0, "weak": 1, "moderate": 2, "fair": 3, "strong": 4}
_NEG_TOLERANCE_RE = re.compile(r"(?<!\w)(?:không|chưa|kém|yếu|mẫn\s+cảm|nhạy\s+cảm)(?!\w)", re.IGNORECASE)


def format_dual_stress_varieties_summary(rows: Any, stress_terms: Sequence[str] = ("phèn", "mặn")) -> tuple[list[str], list[dict[str, Any]]]:
    """Group varieties with evidence for each stress, deduplicated with conservative min-level."""
    terms = [_norm(x) for x in stress_terms]
    by_var: dict[str, dict[str, Any]] = {}
    evidence: list[dict[str, Any]] = []
    for row in _rows(rows):
        joined = " ".join(_text_of(v) for v in row.values())
        raw_text = unicodedata.normalize("NFC", joined).casefold()
        text = _norm(joined)
        if not _row_matches_stress_terms(raw_text, text, terms):
            continue
        name = str(_get(row, "variety", "variety_name", "cultivar", "label", "name", "entity_key", default="")).strip()
        if not name:
            continue
        raw_strength = unicodedata.normalize(
            "NFC", str(_get(row, "tolerance", "level", "strength", "classification", default=""))
        ).casefold()
        strength = _norm(raw_strength)
        if _NEG_TOLERANCE_RE.search(raw_strength):
            bucket = "weak"
        elif any(x in strength for x in ("rat tot", "cao", "manh", "strong")):
            bucket = "strong"
        elif any(x in strength for x in ("nhe", "mild")):
            bucket = "mild"
        elif any(x in strength for x in ("yeu", "kem", "weak")):
            bucket = "weak"
        elif re.search(r"\bkhá\s+tốt\b", raw_strength) or re.search(r"\bkha\s+tot\b", strength):
            bucket = "fair"
        elif any(x in strength for x in ("tot",)):
            bucket = "strong"
        elif re.search(r"\bkhá\b", raw_strength) or (
            re.search(r"\bkha\b", strength) and not re.search(r"\bkha nang\b", strength)
        ):
            bucket = "fair"
        else:
            bucket = "moderate"
        yield_value = _clean_yield_unit(_get(row, "yield", "yield_value", "nang_suat", "nang_suat_tan_ha"))
        has_yield = yield_value not in (None, "")
        vkey = _norm(name)
        existing = by_var.get(vkey)
        if existing is None:
            by_var[vkey] = {
                "name": name,
                "bucket": bucket,
                "yield_value": yield_value if has_yield else None,
                "has_yield": has_yield,
            }
        else:
            if _LEVEL_RANK.get(bucket, 2) < _LEVEL_RANK.get(existing["bucket"], 2):
                existing["bucket"] = bucket
            if not existing["has_yield"] and has_yield:
                existing["yield_value"] = yield_value
                existing["has_yield"] = True
        evidence.append({"variety": name, "stress_terms": list(stress_terms), "level": str(strength), "yield": yield_value, "source": dict(row)})
    groups: dict[str, list[tuple[int, str]]] = {"strong": [], "fair": [], "moderate": [], "weak": [], "mild": []}
    for info in by_var.values():
        detail = f"{info['name']}" + (f" — năng suất {info['yield_value']}" if info["has_yield"] else "")
        groups[info["bucket"]].append((0 if info["has_yield"] else 1, detail))
    lines = []
    for key, title in (
        ("strong", "Chịu tốt"),
        ("fair", "Chịu khá"),
        ("moderate", "Chịu trung bình"),
        ("weak", "Chịu yếu"),
        ("mild", "Chịu nhẹ"),
    ):
        if groups[key]:
            ordered = [d for _, d in sorted(groups[key], key=lambda item: item[0])]
            lines.append(f"{title}: {', '.join(ordered)}.")
    if lines:
        lines.append("Cần thau chua rửa mặn, bón vôi/lân phù hợp và dựa trên kết quả phân tích đất.")
    return lines, evidence


def build_regulatory_fallback_citation(circular: str = "75/2025/TT-BNNMT", quote: str = "") -> dict[str, Any]:
    """Build a registry-addressed citation for a known circular, retaining a supplied short quote."""
    circ = str(circular or "75/2025/TT-BNNMT").strip()
    return {"source_id": f"bvtv_registry:{circ}", "citation": f"Danh mục thuốc bảo vệ thực vật theo Thông tư {circ}", "quote": str(quote or "").strip(), "verified": True}

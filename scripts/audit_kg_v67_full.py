"""WikiCrop-KG v6.7 — Standalone read-only full 6-slice graph audit CLI.

Audits `data/graphrag_index_v60/` and `data/stage1_v60/pages.jsonl` across all 6 slices
without mutating any repository file or importing unfinished remediation helpers.
Exits with code 1 if `P0_count > 0`, else 0.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi

CANONICAL_13_GROUPS: frozenset[str] = frozenset({
    "Ngũ cốc",
    "Các loại kê",
    "Cây họ đậu",
    "Cây dầu ăn",
    "Cây dầu không ăn được",
    "Cây lấy sợi",
    "Cây thức ăn chăn nuôi",
    "Cây lấy đường",
    "Cây củ",
    "Cây kích thích",
    "Cây dược liệu",
    "Cây hương liệu",
    "Cây lương thực",
    "Rau màu",
    "Cây ăn quả nhiệt đới",
})
_EXTRA_ACCEPTED_GROUPS: frozenset[str] = frozenset({"Rau màu"})

_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")
_INFRASPECIFIC_RE = re.compile(r"(?:(?<=\s)|^)(?:subsp|ssp|var|forma)\.(?=\s)|(?:(?<=\s)|^)f\.(?=\s[a-z])", re.IGNORECASE)
_MAIN_GROUP_HEADING_RE = re.compile(r"^\d+\.\s*(?:[^\w\s]+\s*)?([^(\n]+)")
_SNAKE_CASE_RE = re.compile(r"^[a-z]+_[a-z0-9_]+$")
_CODE_HYPHEN_RE = re.compile(r"(?<=[a-z])-(?=\d)|(?<=\d)-(?=[a-z0-9])")
_VAR_PREFIX_RE = re.compile(r"^(?:giống(?:\s+cây)?|dòng|cây)\s+", re.IGNORECASE)
_AUTHOR_TITLE_PREFIX_RE = re.compile(
    r"^(?:(?:gs\.?\s*ts\.?|pgs\.?\s*ts\.?|ts\.?|ths\.?|ks\.?|cn\.?|gs\.?|pgs\.?|ông|bà|dr\.?|prof\.?)\s+)+",
    re.IGNORECASE,
)
_APPROVING_AUTHORITY_RE = re.compile(
    r"\b(?:bộ\s+nông\s+nghiệp|bộ\s+nn\s*&?\s*ptnt|cục\s+trồng\s+trọt|hội\s+đồng\s+khoa\s+học|"
    r"hội\s+đồng\s+thẩm\s+định|ủy\s+ban\s+nhân\s+dân|sở\s+nông\s+nghiệp|bộ\s+nông\s+lâm)\b",
    re.IGNORECASE,
)
_ENV_OCR_TEMP_RE = re.compile(
    r"(?:\b(?:110|120|150|330|350)\s*[°ºoO]?\s*C\b|\b\d+\s*0\s*C\b)",
    re.IGNORECASE,
)
_ENV_DISEASE_RE = re.compile(
    r"\b(?:bệnh\s+vi\s*r[uú]t|bệnh\s+virus|bệnh\s+xoăn\s+lùn|bệnh\s+do\s+vi\s+khuẩn|"
    r"bệnh\s+khảm|bệnh\s+vàng\s+lùn|bệnh\s+lùn\s+xoắn\s+lá|virus|vi\s*rút\s+khảm)\b",
    re.IGNORECASE,
)
_SES_SUSCEPTIBLE_RE = re.compile(r"\bcấp\s*[789]\b", re.IGNORECASE)
_FUNGUS_CAUSE_RE = re.compile(
    r"\b(?:nấm|colletotrichum|phomopsis|fusarium|phytophthora|pythium|rhizoctonia|"
    r"sclerotium|alternaria|cercospora|botrytis|peronospora|puccinia|ustilago|"
    r"magnaporthe|pyricularia|curvularia|helminthosporium|diplodia|pestalotiopsis|"
    r"lasiodiplodia|ganoderma|corticium|exserohilum|bipolaris)\b",
    re.IGNORECASE,
)
_NEG_QUOTE_RE = re.compile(
    r"\b(?:không\s+thích\s+hợp|không\s+chịu\s+được|không\s+phù\s+hợp|"
    r"kém\s+chịu|rất\s+mẫn\s+cảm|tránh\s+trồng|không\s+nên\s+trồng|không\s+ưa|"
    r"nhạy\s+cảm\s+với|mẫn\s+cảm\s+với)\b",
    re.IGNORECASE,
)
_DIRECT_NEG_RE = re.compile(
    r"\b(?:không\s+thích\s+hợp|không\s+phù\s+hợp|không\s+ưa|tránh\s+trồng|không\s+nên\s+trồng)\b",
    re.IGNORECASE,
)
_CONTRAST_CONN_RE = re.compile(r"\b(?:nên\s+yêu\s+cầu|nhưng|tuy\s+nhiên|song|cần\s+đất)\b", re.IGNORECASE)

_FUNGICIDE_TERMS: tuple[str, ...] = (
    "aliette", "fosetyl", "carbendazim", "carbedazin", "carbenda", "bavistin",
    "carban", "derosal", "vicarben", "viben", "appencarb", "mancozeb", "zineb",
    "zinhep", "daconil", "chlorothalonil", "ridomil", "metalaxyl", "anvil",
    "hexaconazole", "folicur", "tebuconazole", "azoxystrobin", "amistar",
    "benomyl", "benlat", "topsin", "thiophanate", "validacin", "validamycin",
    "dong oxy", "boocdo", "booc do", "bordeaux", "score", "difenoconazole",
    "antracol", "propineb", "curzate", "acrobat", "bayleton", "triadimefon",
    "microthiol", "kasumin", "kasugamycin", "mandipropamid", "captan",
    "iprodione", "rovral", "prochloraz", "tricyclazole", "beam", "isoprothiolane",
    "fujione", "copper", "cymoxanil", "dimethomorph", "propiconazole", "tilt",
)
_INSECTICIDE_TERMS: tuple[str, ...] = (
    "confidor", "imidacloprid", "wellof", "actara", "thiamethoxam", "regent",
    "fipronil", "karate", "lambda cyhalothrin", "cypermethrin", "sherpa",
    "marshal", "carbosulfan", "furadan", "carbofuran", "vibam", "vifuran",
    "malation", "malathion", "owfatox", "ofatox", "trichlorfon", "dipterex",
    "basudin", "diazinon", "vibasu", "diaphos", "supracide", "methidathion",
    "padan", "pedan", "badan", "cartap", "lorsban", "dursban", "chlorpyrifos",
    "sevin", "carbaryl", "dipel", "abamectin", "emamectin", "spinosad",
    "bassa", "fenobucarb", "trebon", "etofenprox", "applaud", "buprofezin",
    "chess", "pymetrozine", "nuvacron", "monocrotophos", "acephate", "dimethoate",
    "deltamethrin", "decis", "permethrin", "chlorantraniliprole", "prevathon",
    "lufenuron", "match", "diazinon", "profeno", "sumithion", "fenitrothion",
)
_HERBICIDE_TERMS: tuple[str, ...] = (
    "gorop", "paraquat", "gramoxone", "gramaxone", "glyphosate", "roundup",
    "2,4-d", "2,4 d", "zico", "butachlor", "pretilachlor", "sofit", "atrazine",
    "diuron", "pendimethalin", "oxyfluorfen", "bentazon", "bispyribac",
    "glufosinate", "basta", "fenoxaprop", "nominee", "propanil", "metsulfuron",
    "ally", "triclopyr", "picloram", "alachlor", "lasso",
)

_DISEASE_RE = re.compile(
    r"\b(?:bệnh|nấm|thán\s+thư|đạo\s+ôn|mốc\s+sương|sương\s+mai|phấn\s+trắng|"
    r"gỉ\s+sắt|rỉ\s+sắt|bạc\s+lá|héo\s+xanh|héo\s+rũ|đốm\s+lá|đốm\s+nâu|đốm\s+vòng|"
    r"thối\s+(?:rễ|thân|trái|quả|bẹ|nhũn|gốc|đọt|cổ\s+rễ|hoa|củ|lá)|"
    r"xì\s+mủ|khảm|xoăn|lở\s+cổ\s+rễ|chết\s+cây\s+con|cháy\s+lá|khô\s+vằn|khô\s+hoa|"
    r"lem\s+lép\s+hạt|greening|tristeza|virus|vi\s*rút|vi\s+khuẩn|tuyến\s+trùng\s+nốt\s+sưng|"
    r"phytophthora|fusarium|pythium|rhizoctonia|colletotrichum|alternaria|cercospora)\b",
    re.IGNORECASE,
)
_WEED_RE = re.compile(r"\b(?:cỏ\s+dại|cỏ\s+lồng\s+vực|cỏ\s+chác|cỏ\s+lác|cỏ\s+gấu|cỏ\s+tranh|\bcỏ\b)\b", re.IGNORECASE)
_INSECT_RE = re.compile(
    r"\b(?:rầy|rệp|bọ\s+trĩ|bọ\s+phấn|bọ\s+xít|bọ\s+dưa|bọ\s+dừa|bọ\s+vẽ|bọ\s+ve|"
    r"bọ\s+nhảy|bọ\s+cánh\s+cứng|bọ\s+hung|bọ\s+hà|bọ\s+nẹt|bọ\s+xít\s+muỗi|"
    r"sâu|nhện|kiến|mối|mọt|ruồi|muỗi|ốc|dế|giòi|ngài|bướm|xén\s+tóc|sùng|"
    r"cào\s+cào|châu\s+chấu|cuốn\s+lá|đục\s+thân|đục\s+quả|đục\s+trái|vẽ\s+bùa|"
    r"rệp\s+sáp|rệp\s+muội|rệp\s+vảy|nhện\s+đỏ|nhện\s+vàng|tuyến\s+trùng)\b",
    re.IGNORECASE,
)

# Circular 10/2019/TT-BNNPTNT & withdrawn/banned VN BVTV checks requested for Slice 3
_BANNED_CHECK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Chlorothalonil", re.compile(r"\bchlorothalonil\b", re.IGNORECASE)),
    ("Daconil (Chlorothalonil)", re.compile(r"\bdaconil\b", re.IGNORECASE)),
    ("Malation/Malathion", re.compile(r"\bmalathi?on\b", re.IGNORECASE)),
    ("Topsin M", re.compile(r"\btopsin[\s\-]*m\b", re.IGNORECASE)),
    ("Marshal 200SC (Carbosulfan)", re.compile(r"\bmarshal\s*200\s*sc\b|\bcarbosulfan\b", re.IGNORECASE)),
    ("Gramaxone/Gramoxone (Paraquat)", re.compile(r"\bgram[ao]xone\b|\bparaquat\b", re.IGNORECASE)),
    ("Owfatox/Ofatox (Trichlorfon)", re.compile(r"\bo[w]?fatox\b|\btrichlorfon\b", re.IGNORECASE)),
    ("Benomyl", re.compile(r"\bbenomyl\b|\bbenlat(?:e)?\b", re.IGNORECASE)),
    ("Carbendazim", re.compile(r"\bcarbendazim\b|\bcarbedazin\b|\bbavistin\b", re.IGNORECASE)),
)

_WRONG_RANK_PREFIX_TO_SUFFIX: tuple[tuple[str, str, str], ...] = (
    ("bộ ", "aceae", "bo_with_ho_suffix"),
    ("họ ", "ales", "ho_with_bo_suffix"),
    ("chi ", "aceae", "chi_with_ho_suffix"),
    ("chi ", "ales", "chi_with_bo_suffix"),
    ("loài ", "aceae", "loai_with_ho_suffix"),
    ("loài ", "ales", "loai_with_bo_suffix"),
)

_FACT_SINGLE_KEY_FIELDS: tuple[str, ...] = (
    "subject_key",
    "baseline_subject_key",
    "trait_key",
    "stage_key",
    "part_key",
)
_FACT_LIST_KEY_FIELDS: tuple[str, ...] = (
    "target_pest_keys",
    "product_keys",
    "active_ingredient_keys",
    "avoid_material_keys",
    "condition_keys",
    "location_keys",
    "concept_keys",
)
_REQUIRED_INDEX_FILES: tuple[str, ...] = (
    "entities.jsonl",
    "facts.jsonl",
    "relationships.jsonl",
    "communities.jsonl",
    "text_units.jsonl",
)


def _entity_label(ent: dict[str, Any]) -> str:
    return str(ent.get("sub_label") or ent.get("label") or "").strip()


def _read_jsonl(path: Path, *, required: bool = False) -> list[dict[str, Any]]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Missing required index file: {path}")
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_canonical_groups(text_units: list[dict[str, Any]]) -> set[str]:
    groups: set[str] = set()
    for u in text_units:
        if int(u.get("page_id", -1)) != 1:
            continue
        hp = str(u.get("heading_path") or "")
        if "nhóm cây trồng" not in hp.lower() or ">" not in hp:
            continue
        leaf = hp.split(">")[-1].strip()
        m = _MAIN_GROUP_HEADING_RE.match(leaf)
        if m:
            name = re.sub(r"\s+", " ", m.group(1)).strip()
            if name:
                groups.add(name)
    return groups if len(groups) == 13 else set(CANONICAL_13_GROUPS)


def _classify_material(text: str) -> str:
    low = norm_vi_key(text).replace("-", " ")
    has_f = any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", low) for t in _FUNGICIDE_TERMS)
    has_i = any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", low) for t in _INSECTICIDE_TERMS)
    has_h = any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", low) for t in _HERBICIDE_TERMS)
    hits = sum([has_f, has_i, has_h])
    if hits != 1:
        return "unknown_or_mixed"
    if has_f:
        return "fungicide"
    if has_i:
        return "insecticide"
    return "herbicide"


def _classify_pest(text: str) -> str:
    low = norm_vi_key(text)
    if _WEED_RE.search(low):
        return "weed"
    is_dis = bool(_DISEASE_RE.search(low))
    is_ins = bool(_INSECT_RE.search(low))
    if is_dis and not is_ins:
        return "disease"
    if is_ins and not is_dis:
        return "insect"
    return "ambiguous"


def _make_check(
    check_id: str,
    severity: str,
    count: int,
    description: str,
    samples: list[Any] | None = None,
    *,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "check_id": check_id,
        "severity": severity,
        "passed": count == 0,
        "count": int(count),
        "description": description,
        "samples": (samples or [])[:15],
    }
    if meta:
        out["meta"] = meta
    return out


def _strip_author_titles(name: str) -> str:
    s = re.sub(r"\s+", " ", str(name or "").strip())
    return _AUTHOR_TITLE_PREFIX_RE.sub("", s).strip()


def _normalize_institute(name: str) -> str:
    s = slugify_vi(name)
    s = s.replace("dong_bang_song_cuu_long", "dbscl").replace("dbcl", "dbscl")
    return s


def _audit_slice_1(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
    ent_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    canonical_groups = _extract_canonical_groups(text_units)
    canonical_group_norms = {norm_vi_key(g) for g in (canonical_groups | _EXTRA_ACCEPTED_GROUPS)}

    nhom_ents = [e for e in entities if _entity_label(e) == "NhomCay"]
    crop_ents = [e for e in entities if _entity_label(e) == "CayTrong"]
    var_ents = [e for e in entities if _entity_label(e) == "GiongCay"]

    extra_groups = sorted(
        str(e.get("ten") or e.get("entity_key") or "")
        for e in nhom_ents
        if norm_vi_key(str(e.get("ten") or "")) not in canonical_group_norms
    )

    crop_has_group: set[str] = set()
    var_crop_parents: dict[str, set[str]] = defaultdict(set)
    var_any_parents: dict[str, set[str]] = defaultdict(set)
    subgroup_parents: dict[str, set[str]] = defaultdict(set)
    bogus_day_chuoi: list[dict[str, str]] = []

    for r in relationships:
        rt = str(r.get("rel_type") or "")
        sk = str(r.get("src_key") or "")
        dk = str(r.get("dst_key") or "")
        s_lbl = _entity_label(ent_by_key.get(sk, {})) or str(r.get("src_sub_label") or r.get("src_label") or "")
        d_lbl = _entity_label(ent_by_key.get(dk, {})) or str(r.get("dst_sub_label") or r.get("dst_label") or "")
        if sk == "caytrong:day" and dk == "giongcay:chuoi_su":
            bogus_day_chuoi.append({"rel_type": rt, "src_key": sk, "dst_key": dk, "quote": str(r.get("quote") or "")[:120]})
        if rt != "BAO_GOM":
            continue
        if s_lbl == "NhomCay" and d_lbl == "CayTrong":
            crop_has_group.add(dk)
        if s_lbl == "CayTrong" and d_lbl == "GiongCay":
            var_crop_parents[dk].add(sk)
            var_any_parents[dk].add(sk)
        elif s_lbl == "PhanNhomGiong" and d_lbl == "GiongCay":
            var_any_parents[dk].add(sk)
        elif s_lbl in {"CayTrong", "PhanNhomGiong", "NhomCay"} and d_lbl == "PhanNhomGiong":
            subgroup_parents[dk].add(sk)

    crops_missing_group = sorted(
        str(e.get("entity_key") or "")
        for e in crop_ents
        if str(e.get("entity_key") or "") not in crop_has_group
    )
    multi_parent_vars = [
        {"variety_key": vk, "crop_parents": sorted(ps)}
        for vk, ps in sorted(var_crop_parents.items())
        if len(ps) > 1
    ]

    def _reaches_crop(node_key: str) -> bool:
        seen: set[str] = set()
        stack = list(var_any_parents.get(node_key, set()))
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if _entity_label(ent_by_key.get(cur, {})) == "CayTrong":
                return True
            stack.extend(subgroup_parents.get(cur, set()))
        return False

    orphan_vars_no_parent = sorted(
        str(e.get("entity_key") or "")
        for e in var_ents
        if not var_any_parents.get(str(e.get("entity_key") or ""))
    )
    orphan_vars_no_crop_ancestor = sorted(
        str(e.get("entity_key") or "")
        for e in var_ents
        if not _reaches_crop(str(e.get("entity_key") or ""))
    )

    # giongcay:l18 cross-species check
    l18_issues: list[dict[str, Any]] = []
    if "giongcay:l18" in ent_by_key:
        l18_crops: set[str] = set(var_crop_parents.get("giongcay:l18", set()))
        l18_species: set[str] = set()
        for r in relationships:
            sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
            if sk == "giongcay:l18" or dk == "giongcay:l18":
                other = dk if sk == "giongcay:l18" else sk
                o_lbl = _entity_label(ent_by_key.get(other, {}))
                if o_lbl == "CayTrong":
                    l18_crops.add(other)
                elif o_lbl == "PhanLoaiSinhHoc":
                    l18_species.add(other)
                q_low = norm_vi_key(str(r.get("quote") or ""))
                if "bông vải" in q_low or "bông" in q_low:
                    l18_crops.add("quote_mentions:bong")
                if "lạc" in q_low or "đậu phộng" in q_low:
                    l18_crops.add("quote_mentions:lac")
        if len(l18_crops) > 1 or len(l18_species) > 1:
            l18_issues.append({"entity_key": "giongcay:l18", "crops": sorted(l18_crops), "species": sorted(l18_species)})

    # Duplicate GiongCay clusters (prefix-stripped + hyphen-normalized, accent-preserving)
    var_clusters: dict[str, list[str]] = defaultdict(list)
    for e in var_ents:
        ten = str(e.get("ten") or "").strip()
        stripped = _VAR_PREFIX_RE.sub("", ten).strip()
        key_n = _CODE_HYPHEN_RE.sub("", norm_vi_key(stripped))
        if key_n:
            var_clusters[key_n].append(f"{e.get('entity_key')} ({ten})")
    dup_var_clusters = [
        {"norm": k, "members": v}
        for k, v in sorted(var_clusters.items())
        if len(v) > 1
    ]

    checks = [
        _make_check(
            "S1_NHOMCAY_EXTRAS",
            "P1",
            len(extra_groups),
            f"NhomCay count={len(nhom_ents)} vs 13 canonical groups ({len(extra_groups)} extras)",
            extra_groups,
            meta={"nhom_cay_count": len(nhom_ents), "canonical_count": 13},
        ),
        _make_check(
            "S1_CAYTRONG_MISSING_NHOMCAY",
            "P1",
            len(crops_missing_group),
            f"CayTrong entities missing NhomCay parent via BAO_GOM: {len(crops_missing_group)}",
            crops_missing_group,
        ),
        _make_check(
            "S1_GIONGCAY_MULTI_CAYTRONG_PARENT",
            "P0",
            len(multi_parent_vars),
            f"GiongCay with >1 distinct CayTrong BAO_GOM parent (cross-species contamination): {len(multi_parent_vars)}",
            multi_parent_vars,
        ),
        _make_check(
            "S1_GIONGCAY_ORPHAN_NO_PARENT",
            "P1",
            len(orphan_vars_no_parent),
            f"Orphan GiongCay with no BAO_GOM parent: {len(orphan_vars_no_parent)}",
            orphan_vars_no_parent,
        ),
        _make_check(
            "S1_GIONGCAY_NO_CAYTRONG_ANCESTOR",
            "P2",
            len(orphan_vars_no_crop_ancestor),
            f"GiongCay with no CayTrong ancestor via BAO_GOM: {len(orphan_vars_no_crop_ancestor)}",
            orphan_vars_no_crop_ancestor,
        ),
        _make_check(
            "S1_GIONGCAY_L18_CROSS_SPECIES",
            "P0",
            len(l18_issues),
            f"giongcay:l18 cross-species contamination check: {len(l18_issues)}",
            l18_issues,
        ),
        _make_check(
            "S1_DAY_TO_CHUOI_SU",
            "P0",
            len(bogus_day_chuoi),
            f"Bogus caytrong:day -> giongcay:chuoi_su edge: {len(bogus_day_chuoi)}",
            bogus_day_chuoi,
        ),
        _make_check(
            "S1_DUPLICATE_GIONGCAY_CLUSTERS",
            "P1",
            len(dup_var_clusters),
            f"Duplicate GiongCay clusters (prefix/hyphen normalized): {len(dup_var_clusters)}",
            dup_var_clusters,
        ),
    ]
    return {"slice": "1_plant_hierarchy", "counts": {"NhomCay": len(nhom_ents), "CayTrong": len(crop_ents), "GiongCay": len(var_ents)}, "checks": checks}


def _audit_slice_2(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    ent_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    taxa = [e for e in entities if _entity_label(e) == "PhanLoaiSinhHoc"]
    crops = [e for e in entities if _entity_label(e) == "CayTrong"]

    wrong_rank_infrasp: list[dict[str, str]] = []
    non_plant_kingdom: list[str] = []
    vi_common_taxa: list[dict[str, str]] = []
    chuoi_taxon: list[dict[str, str]] = []
    wrong_rank_aliases: list[dict[str, str]] = []

    for e in taxa:
        ek = str(e.get("entity_key") or "")
        ten = str(e.get("ten") or "")
        rank = str(e.get("rank") or "").lower()
        kingdom = str(e.get("kingdom") or "").lower()
        if rank == "loai" and _INFRASPECIFIC_RE.search(ten):
            wrong_rank_infrasp.append({"entity_key": ek, "ten": ten, "rank": rank})
        if kingdom == "non_plant":
            non_plant_kingdom.append(f"{ek} ({ten})")
        if ek == "phanloaisinhhoc:chuoi":
            chuoi_taxon.append({"entity_key": ek, "ten": ten})
        elif _NON_ASCII_RE.search(ten.replace("×", " ")):
            vi_common_taxa.append({"entity_key": ek, "ten": ten})
        for al in list(e.get("aliases") or []) + list(e.get("cach_goi") or []):
            al_low = str(al or "").strip().lower()
            for pref, suf, reason in _WRONG_RANK_PREFIX_TO_SUFFIX:
                if al_low.startswith(pref) and al_low.endswith(suf):
                    wrong_rank_aliases.append({"entity_key": ek, "ten": ten, "alias": str(al), "reason": reason})
                    break

    plantae_jumps: list[dict[str, str]] = []
    rhamph_brassica: list[dict[str, str]] = []
    man_tam_hoa_syz: list[dict[str, str]] = []
    crops_with_taxon: set[str] = set()
    taxa_degree: Counter[str] = Counter()

    for r in relationships:
        rt = str(r.get("rel_type") or "")
        sk = str(r.get("src_key") or "")
        dk = str(r.get("dst_key") or "")
        s_ent = ent_by_key.get(sk, {})
        d_ent = ent_by_key.get(dk, {})
        s_lbl = _entity_label(s_ent) or str(r.get("src_sub_label") or r.get("src_label") or "")
        d_lbl = _entity_label(d_ent) or str(r.get("dst_sub_label") or r.get("dst_label") or "")
        if s_lbl == "PhanLoaiSinhHoc":
            taxa_degree[sk] += 1
        if d_lbl == "PhanLoaiSinhHoc":
            taxa_degree[dk] += 1
        if rt == "THUOC_PHAN_LOAI" and s_lbl == "CayTrong" and d_lbl == "PhanLoaiSinhHoc":
            crops_with_taxon.add(sk)
        if rt == "BAO_GOM" and sk == "phanloaisinhhoc:plantae" and d_lbl == "PhanLoaiSinhHoc":
            d_rank = str(d_ent.get("rank") or "").lower()
            if d_rank in {"ho", "chi", "loai", "duoi_loai"}:
                plantae_jumps.append({"dst_key": dk, "dst_ten": str(d_ent.get("ten") or ""), "dst_rank": d_rank})
        if "rhamphospermum" in sk and "brassica_juncea" in dk:
            rhamph_brassica.append({"rel_type": rt, "src_key": sk, "dst_key": dk})
        if "man_tam_hoa" in sk and "syzygium" in dk:
            man_tam_hoa_syz.append({"rel_type": rt, "src_key": sk, "dst_key": dk})

    crops_missing_taxon = sorted(
        str(e.get("entity_key") or "")
        for e in crops
        if str(e.get("entity_key") or "") not in crops_with_taxon
    )
    orphan_taxa = sorted(
        f"{e.get('entity_key')} ({e.get('ten')})"
        for e in taxa
        if taxa_degree.get(str(e.get("entity_key") or ""), 0) == 0
    )

    checks = [
        _make_check(
            "S2_WRONG_RANK_INFRASPECIFIC",
            "P1",
            len(wrong_rank_infrasp),
            f"PhanLoaiSinhHoc with subsp./ssp./var. labeled as rank='loai': {len(wrong_rank_infrasp)}",
            wrong_rank_infrasp,
        ),
        _make_check(
            "S2_KINGDOM_NON_PLANT",
            "P2",
            len(non_plant_kingdom),
            f"PhanLoaiSinhHoc with generic kingdom='non_plant': {len(non_plant_kingdom)}",
            non_plant_kingdom,
        ),
        _make_check(
            "S2_CHUOI_COMMON_NAME_TAXON",
            "P0",
            len(chuoi_taxon),
            f"Vietnamese common-name taxon phanloaisinhhoc:chuoi: {len(chuoi_taxon)}",
            chuoi_taxon,
        ),
        _make_check(
            "S2_VI_COMMON_NAME_TAXA",
            "P1",
            len(vi_common_taxa),
            f"Other non-ASCII Vietnamese names in PhanLoaiSinhHoc: {len(vi_common_taxa)}",
            vi_common_taxa,
        ),
        _make_check(
            "S2_WRONG_RANK_ALIASES",
            "P1",
            len(wrong_rank_aliases),
            f"Wrong-rank taxon aliases (e.g. 'Bộ Poaceae'): {len(wrong_rank_aliases)}",
            wrong_rank_aliases,
        ),
        _make_check(
            "S2_PLANTAE_DIRECT_JUMP",
            "P1",
            len(plantae_jumps),
            f"Direct Plantae -> Ho/Chi/Loai hierarchy jumps: {len(plantae_jumps)}",
            plantae_jumps,
        ),
        _make_check(
            "S2_RHAMPHOSPERMUM_TO_BRASSICA_JUNCEA",
            "P0",
            len(rhamph_brassica),
            f"Rhamphospermum -> Brassica juncea erroneous link: {len(rhamph_brassica)}",
            rhamph_brassica,
        ),
        _make_check(
            "S2_MAN_TAM_HOA_TO_SYZYGIUM",
            "P0",
            len(man_tam_hoa_syz),
            f"man_tam_hoa -> syzygium erroneous taxon link: {len(man_tam_hoa_syz)}",
            man_tam_hoa_syz,
        ),
        _make_check(
            "S2_CAYTRONG_MISSING_TAXON",
            "P1",
            len(crops_missing_taxon),
            f"CayTrong missing THUOC_PHAN_LOAI edge: {len(crops_missing_taxon)}",
            crops_missing_taxon,
        ),
        _make_check(
            "S2_ORPHAN_TAXA",
            "P2",
            len(orphan_taxa),
            f"Orphan PhanLoaiSinhHoc nodes (degree 0 in taxon edges): {len(orphan_taxa)}",
            orphan_taxa,
        ),
    ]
    return {"slice": "2_taxonomy", "counts": {"PhanLoaiSinhHoc": len(taxa)}, "checks": checks}


def _audit_slice_3(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    ent_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    thau_dau_ricin: list[dict[str, str]] = []
    cadimi_chua: list[dict[str, str]] = []
    viben_carbendazim: list[dict[str, str]] = []
    cartesian_mismatches: list[dict[str, str]] = []
    ses_khang: list[dict[str, str]] = []
    fungus_truyen_boi: list[dict[str, str]] = []

    for r in relationships:
        rt = str(r.get("rel_type") or "")
        sk = str(r.get("src_key") or "")
        dk = str(r.get("dst_key") or "")
        s_ent = ent_by_key.get(sk, {})
        d_ent = ent_by_key.get(dk, {})
        s_ten = str(s_ent.get("ten") or sk)
        d_ten = str(d_ent.get("ten") or dk)
        q = str(r.get("quote") or "")

        if rt == "CUNG_CAP_DUONG_CHAT" and "thau_dau" in sk and "ricin" in dk:
            thau_dau_ricin.append({"src_key": sk, "dst_key": dk, "quote": q[:100]})
        if rt == "CHUA_HOAT_CHAT" and "cadimi" in dk:
            cadimi_chua.append({"src_key": sk, "dst_key": dk, "quote": q[:100]})
        if rt == "CHUA_HOAT_CHAT" and "viben" in sk and "carbendazim" in dk:
            viben_carbendazim.append({"src_key": sk, "dst_key": dk, "quote": q[:100]})
        if rt == "DAC_TRI_CHO":
            m_cls = _classify_material(s_ten + " " + sk.split(":", 1)[-1].replace("_", " "))
            p_cls = _classify_pest(d_ten + " " + dk.split(":", 1)[-1].replace("_", " "))
            # Physical trunk/wound paint with Bordeaux paste explicitly deters borers/termites in VN orchards.
            q_low = q.lower()
            is_boocdo_paint = ("booc" in norm_vi_key(sk) or "boóc" in s_ten.lower()) and (
                "quét" in q_low and ("gốc" in q_low or "mặt cắt" in q_low)
            )
            if not is_boocdo_paint and (
                (m_cls == "fungicide" and p_cls in {"insect", "weed"})
                or (m_cls == "insecticide" and p_cls in {"disease", "weed"})
                or (m_cls == "herbicide" and p_cls in {"insect", "disease"})
            ):
                cartesian_mismatches.append({
                    "src_key": sk,
                    "src_cls": m_cls,
                    "dst_key": dk,
                    "dst_cls": p_cls,
                    "quote": q[:100],
                })
        if rt == "KHANG":
            qual = str(r.get("qualifier_text") or "")
            if _SES_SUSCEPTIBLE_RE.search(qual):
                ses_khang.append({"src_key": sk, "dst_key": dk, "qual": qual, "quote": q[:120]})
            elif not re.search(r"\bcấp\s*[0-6]\b", qual, re.IGNORECASE) and _SES_SUSCEPTIBLE_RE.search(q):
                # Multi-pest sentence: only flag if the rating right after this pest's name is 7/8/9
                pest_tok = re.escape(d_ten.lower().replace("bệnh ", "").strip())
                m_pest = re.search(rf"{pest_tok}[^,.;]{{0,18}}?cấp\s*([0-9])", q.lower())
                if (
                    (m_pest and m_pest.group(1) in {"7", "8", "9"})
                    or (not m_pest and "cấp" not in qual.lower() and not re.search(r"cấp\s*[0-6]", q.lower()))
                ):
                    ses_khang.append({"src_key": sk, "dst_key": dk, "qual": qual, "quote": q[:120]})
        if rt == "TRUYEN_BOI" and _FUNGUS_CAUSE_RE.search(f"{d_ten} {dk}"):
            fungus_truyen_boi.append({"src_key": sk, "dst_key": dk, "quote": q[:120]})

    # Unflagged Circular 10/2019 banned brands/facts
    unflagged_banned: list[dict[str, Any]] = []
    for f in facts:
        if f.get("regulatory_status") == "banned_or_withdrawn_vn":
            continue
        blob = " ".join([
            " ".join(str(x) for x in (f.get("materials") or [])),
            str(f.get("summary") or ""),
            str(f.get("quote") or ""),
        ])
        hits = [label for label, pat in _BANNED_CHECK_PATTERNS if pat.search(blob)]
        if hits:
            unflagged_banned.append({
                "fact_id": f.get("fact_id"),
                "fact_type": f.get("fact_type"),
                "matched": hits,
                "regulatory_status": f.get("regulatory_status"),
            })

    # benh_la insect alias
    benh_la_bad_aliases: list[str] = []
    if "saubenh:benh_la" in ent_by_key:
        be = ent_by_key["saubenh:benh_la"]
        for al in list(be.get("aliases") or []) + list(be.get("cach_goi") or []):
            if _INSECT_RE.search(str(al or "")):
                benh_la_bad_aliases.append(str(al))

    checks = [
        _make_check(
            "S3_THAU_DAU_RICIN_NUTRIENT",
            "P0",
            len(thau_dau_ricin),
            f"thau_dau -> ricin via CUNG_CAP_DUONG_CHAT (toxin mislabeled as nutrient): {len(thau_dau_ricin)}",
            thau_dau_ricin,
        ),
        _make_check(
            "S3_CADIMI_CONTAMINANT_AS_ACTIVE",
            "P0",
            len(cadimi_chua),
            f"cadimi contaminant linked via CHUA_HOAT_CHAT: {len(cadimi_chua)}",
            cadimi_chua,
        ),
        _make_check(
            "S3_CARTESIAN_DAC_TRI_CHO_MISMATCH",
            "P0",
            len(cartesian_mismatches),
            f"Cartesian fungicide/insecticide/herbicide mismatches in DAC_TRI_CHO: {len(cartesian_mismatches)}",
            cartesian_mismatches,
        ),
        _make_check(
            "S3_UNFLAGGED_CIRCULAR_10_2019_FACTS",
            "P0",
            len(unflagged_banned),
            f"Unflagged Circular 10/2019 banned BVTV facts: {len(unflagged_banned)}",
            unflagged_banned,
        ),
        _make_check(
            "S3_VIBEN_C_TO_CARBENDAZIM",
            "P0",
            len(viben_carbendazim),
            f"Viben C wrongly mapped to Carbendazim (should be Benomyl/Copper): {len(viben_carbendazim)}",
            viben_carbendazim,
        ),
        _make_check(
            "S3_BENH_LA_INSECT_ALIAS",
            "P1",
            len(benh_la_bad_aliases),
            f"saubenh:benh_la polluted with insect aliases: {len(benh_la_bad_aliases)}",
            benh_la_bad_aliases,
        ),
        _make_check(
            "S3_IRRI_SES_789_IN_KHANG",
            "P0",
            len(ses_khang),
            f"IRRI SES cấp 7/8/9 (susceptible) falsely placed in KHANG: {len(ses_khang)}",
            ses_khang,
        ),
        _make_check(
            "S3_FUNGUS_IN_TRUYEN_BOI",
            "P0",
            len(fungus_truyen_boi),
            f"Causative fungus linked via TRUYEN_BOI (not an insect vector): {len(fungus_truyen_boi)}",
            fungus_truyen_boi,
        ),
    ]
    return {"slice": "3_bvtv_safety_and_pests", "checks": checks}


def _audit_slice_4(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    ent_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cal_year_x365: list[dict[str, Any]] = []
    ocr_canon_leak: list[dict[str, Any]] = []
    target_label_mismatch: list[dict[str, Any]] = []
    dangling_fact_keys: list[dict[str, Any]] = []
    strict_dup_facts = 0
    conflict_facts = 0
    conflict_buckets: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    p393_snake: list[dict[str, Any]] = []

    seen_fact_sigs: Counter[tuple[Any, ...]] = Counter()

    for f in facts:
        fid = str(f.get("fact_id") or "")
        if f.get("canonical_unit") == "ngày":
            cmin = f.get("canonical_value_min")
            cmax = f.get("canonical_value_max")
            top = max(float(cmin) if cmin is not None else 0.0, float(cmax) if cmax is not None else 0.0)
            if top > 500000.0:
                cal_year_x365.append({
                    "fact_id": fid,
                    "trait_name": f.get("trait_name"),
                    "raw_value": f.get("raw_value"),
                    "canonical_value_min": cmin,
                    "canonical_value_max": cmax,
                })
        if f.get("ocr_temp_suspect") and (f.get("canonical_value_min") is not None or f.get("canonical_value_max") is not None):
            ocr_canon_leak.append({
                "fact_id": fid,
                "raw_value": f.get("raw_value"),
                "canonical_value_min": f.get("canonical_value_min"),
                "canonical_value_max": f.get("canonical_value_max"),
            })
        for k in f.get("active_ingredient_keys") or []:
            ks = str(k or "")
            if ks and ks in ent_by_key and _entity_label(ent_by_key[ks]) != "HoatChatDuongChat":
                target_label_mismatch.append({"fact_id": fid, "field": "active_ingredient_keys", "key": ks, "actual_label": _entity_label(ent_by_key[ks])})
        for k in f.get("location_keys") or []:
            ks = str(k or "")
            if ks and ks in ent_by_key and _entity_label(ent_by_key[ks]) != "DiaDanh":
                target_label_mismatch.append({"fact_id": fid, "field": "location_keys", "key": ks, "actual_label": _entity_label(ent_by_key[ks])})
        for sf in _FACT_SINGLE_KEY_FIELDS:
            ks = str(f.get(sf) or "")
            if ks and ks not in ent_by_key:
                dangling_fact_keys.append({"fact_id": fid, "field": sf, "key": ks})
        for lf in _FACT_LIST_KEY_FIELDS:
            for k in f.get(lf) or []:
                ks = str(k or "")
                if ks and ks not in ent_by_key:
                    dangling_fact_keys.append({"fact_id": fid, "field": lf, "key": ks})

        if f.get("conflict_flag"):
            conflict_facts += 1
            bkey = (
                str(f.get("subject_key") or ""),
                norm_vi_key(str(f.get("attribute_canonical") or f.get("trait_name") or "")),
                norm_vi_key(str(f.get("qualifier_part") or "")),
                norm_vi_key(str(f.get("stage_name") or "")),
                norm_vi_key(str(f.get("season") or "")),
                norm_vi_key(str(f.get("canonical_unit") or "")),
            )
            conflict_buckets[bkey].append(f)

        sig = (
            f.get("fact_type"),
            f.get("subject_key"),
            f.get("trait_key"),
            f.get("raw_value"),
            f.get("summary") if f.get("fact_type") != "QuanSatTinhTrang" else "",
            f.get("phase") if f.get("fact_type") == "BuocCanhTac" else "",
            tuple(sorted(str(x) for x in (f.get("target_pest_keys") or []))),
            tuple(sorted(str(x) for x in (f.get("product_keys") or []))),
            tuple(sorted(str(x) for x in (f.get("active_ingredient_keys") or []))),
            f.get("unit_id"),
            f.get("quote"),
        )
        seen_fact_sigs[sig] += 1

        if f.get("page_id") == 393 and _SNAKE_CASE_RE.match(str(f.get("raw_value") or "").strip()):
            p393_snake.append({"fact_id": fid, "trait_name": f.get("trait_name"), "raw_value": f.get("raw_value")})

    strict_dup_facts = sum(c - 1 for c in seen_fact_sigs.values() if c > 1)
    long_stages = [
        {"entity_key": e.get("entity_key"), "length": len(str(e.get("ten") or "")), "ten": str(e.get("ten") or "")[:90]}
        for e in entities
        if _entity_label(e) == "GiaiDoanSinhTruong" and len(str(e.get("ten") or "")) > 60
    ]

    false_conflict_clusters = 0
    for items in conflict_buckets.values():
        ctxs = {
            (
                tuple(sorted(str(x) for x in (it.get("location_keys") or []))),
                tuple(sorted(str(x) for x in (it.get("condition_keys") or []))),
                norm_vi_key(str(it.get("qualifier_context") or "")),
                str(it.get("comparison_type") or "absolute"),
            )
            for it in items
        }
        if len(ctxs) > 1:
            false_conflict_clusters += 1

    checks = [
        _make_check(
            "S4_CALENDAR_YEAR_X365",
            "P0",
            len(cal_year_x365),
            f"Calendar-year x365 explosion (canonical_unit='ngày', val>500000): {len(cal_year_x365)}",
            cal_year_x365,
        ),
        _make_check(
            "S4_OCR_TEMP_SUSPECT_CANONICAL_LEAK",
            "P0",
            len(ocr_canon_leak),
            f"ocr_temp_suspect=True with non-null canonical_value_min/max: {len(ocr_canon_leak)}",
            ocr_canon_leak,
        ),
        _make_check(
            "S4_FACT_TARGET_LABEL_MISMATCH",
            "P0",
            len(target_label_mismatch),
            f"active_ingredient_keys/location_keys pointing to wrong entity label: {len(target_label_mismatch)}",
            target_label_mismatch,
        ),
        _make_check(
            "S4_DANGLING_FACT_KEYS",
            "P0",
            len(dangling_fact_keys),
            f"Dangling entity key references in facts.jsonl: {len(dangling_fact_keys)}",
            dangling_fact_keys,
        ),
        _make_check(
            "S4_CONFLICT_FLAG_CLUSTERS",
            "P2",
            conflict_facts,
            f"conflict_flag facts={conflict_facts} across {len(conflict_buckets)} clusters ({false_conflict_clusters} multi-context clusters)",
            [],
            meta={
                "conflict_fact_count": conflict_facts,
                "conflict_cluster_count": len(conflict_buckets),
                "multi_context_conflict_clusters": false_conflict_clusters,
            },
        ),
        _make_check(
            "S4_GIAIDOAN_GT_60_CHARS",
            "P1",
            len(long_stages),
            f"GiaiDoanSinhTruong entity names > 60 chars: {len(long_stages)}",
            long_stages,
        ),
        _make_check(
            "S4_STRICT_DUPLICATE_FACTS",
            "P1",
            strict_dup_facts,
            f"Strict duplicate facts: {strict_dup_facts}",
            [],
        ),
        _make_check(
            "S4_PAGE_393_SNAKE_CASE",
            "P1",
            len(p393_snake),
            f"page_id=393 English snake_case raw_value facts: {len(p393_snake)}",
            p393_snake,
        ),
    ]
    return {"slice": "4_traits_stages_facts", "checks": checks}


def _audit_slice_5(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    ent_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    auth_ents = [e for e in entities if _entity_label(e) == "TacGiaDonVi"]
    env_ents = [e for e in entities if _entity_label(e) == "DieuKienMoiTruong"]

    title_clusters: dict[str, list[str]] = defaultdict(list)
    vien_lua_keys: list[str] = []
    for e in auth_ents:
        ten = str(e.get("ten") or "").strip()
        ek = str(e.get("entity_key") or "")
        base = slugify_vi(_strip_author_titles(ten))
        if base:
            title_clusters[base].append(f"{ek} ({ten})")
        norm_inst = _normalize_institute(ten)
        if ("vien_lua" in norm_inst or "vien lua" in norm_vi_key(ten)) and "dbscl" in norm_inst:
            vien_lua_keys.append(f"{ek} ({ten})")

    dup_title_clusters = [
        {"base": k, "members": v}
        for k, v in sorted(title_clusters.items())
        if len(v) > 1
    ]
    vien_lua_dup_count = max(0, len(vien_lua_keys) - 1) if len(vien_lua_keys) > 1 else 0

    env_ocr_temps = [
        f"{e.get('entity_key')} ({e.get('ten')})"
        for e in env_ents
        if _ENV_OCR_TEMP_RE.search(str(e.get("ten") or ""))
    ]
    env_diseases = [
        f"{e.get('entity_key')} ({e.get('ten')})"
        for e in env_ents
        if _ENV_DISEASE_RE.search(str(e.get("ten") or ""))
    ]

    approving_in_chon_tao: list[dict[str, str]] = []
    thich_hop_direct_neg: list[dict[str, str]] = []
    thich_hop_contrast_neg: list[dict[str, str]] = []
    for r in relationships:
        rt = str(r.get("rel_type") or "")
        sk = str(r.get("src_key") or "")
        dk = str(r.get("dst_key") or "")
        q = str(r.get("quote") or "")
        if rt == "DUOC_CHON_TAO_BOI":
            d_ten = str(ent_by_key.get(dk, {}).get("ten") or dk)
            if _APPROVING_AUTHORITY_RE.search(d_ten):
                approving_in_chon_tao.append({"src_key": sk, "dst_key": dk, "dst_ten": d_ten})
        if rt == "THICH_HOP_VOI" and _NEG_QUOTE_RE.search(q):
            if _DIRECT_NEG_RE.search(q) or not _CONTRAST_CONN_RE.search(q):
                thich_hop_direct_neg.append({"src_key": sk, "dst_key": dk, "quote": q[:120]})
            else:
                thich_hop_contrast_neg.append({"src_key": sk, "dst_key": dk, "quote": q[:120]})

    checks = [
        _make_check(
            "S5_TACGIADONVI_TITLE_PREFIX_DUPS",
            "P1",
            len(dup_title_clusters),
            f"TacGiaDonVi title-prefix duplicate clusters: {len(dup_title_clusters)}",
            dup_title_clusters,
        ),
        _make_check(
            "S5_VIEN_LUA_DBSCL_DUPS",
            "P1",
            vien_lua_dup_count,
            f"Viện Lúa ĐBSCL duplicate nodes (excess over 1): {vien_lua_dup_count}",
            vien_lua_keys if vien_lua_dup_count else [],
        ),
        _make_check(
            "S5_ENV_OCR_TEMPS",
            "P1",
            len(env_ocr_temps),
            f"DieuKienMoiTruong OCR temperatures (110C/120C/150C/330C/350C): {len(env_ocr_temps)}",
            env_ocr_temps,
        ),
        _make_check(
            "S5_ENV_DISEASES",
            "P1",
            len(env_diseases),
            f"Viral/bacterial diseases mislabeled as DieuKienMoiTruong: {len(env_diseases)}",
            env_diseases,
        ),
        _make_check(
            "S5_APPROVING_AUTHORITY_IN_CHON_TAO",
            "P1",
            len(approving_in_chon_tao),
            f"Approving authorities in DUOC_CHON_TAO_BOI: {len(approving_in_chon_tao)}",
            approving_in_chon_tao,
        ),
        _make_check(
            "S5_THICH_HOP_VOI_NEGATIVE_QUOTES",
            "P1",
            len(thich_hop_direct_neg),
            f"THICH_HOP_VOI with explicit negative quotes: {len(thich_hop_direct_neg)}",
            thich_hop_direct_neg,
        ),
        _make_check(
            "S5_THICH_HOP_VOI_CONTRAST_NEG_QUOTES",
            "P2",
            len(thich_hop_contrast_neg),
            f"THICH_HOP_VOI with contrastive negative cue in quote (review): {len(thich_hop_contrast_neg)}",
            thich_hop_contrast_neg,
        ),
    ]
    return {"slice": "5_ecology_geo_authors_genetics", "checks": checks}


def _audit_slice_6(
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    communities: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
    ent_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    dangling_edges: list[dict[str, str]] = []
    self_loops: list[dict[str, str]] = []
    edge_sigs: Counter[tuple[str, str, str]] = Counter()
    g = nx.Graph()
    used_uids: set[str] = set()

    for r in relationships:
        rt = str(r.get("rel_type") or "")
        sk = str(r.get("src_key") or "")
        dk = str(r.get("dst_key") or "")
        uid = str(r.get("unit_id") or "")
        if uid:
            used_uids.add(uid)
        if sk not in ent_by_key or dk not in ent_by_key:
            dangling_edges.append({"rel_type": rt, "src_key": sk, "dst_key": dk})
        if sk and sk == dk:
            self_loops.append({"rel_type": rt, "src_key": sk})
        edge_sigs[(rt, sk, dk)] += 1
        if sk and dk and sk != dk and sk in ent_by_key and dk in ent_by_key:
            g.add_edge(sk, dk)

    dup_edges = sum(c - 1 for c in edge_sigs.values() if c > 1)
    dup_edge_samples = [
        {"sig": list(sig), "count": c}
        for sig, c in edge_sigs.most_common(10)
        if c > 1
    ]

    for f in facts:
        uid = str(f.get("unit_id") or "")
        if uid:
            used_uids.add(uid)
        for ev in f.get("evidence") or []:
            if isinstance(ev, dict) and ev.get("unit_id"):
                used_uids.add(str(ev["unit_id"]))

    ref_uids = {
        str(u.get("unit_id") or "")
        for u in text_units
        if u.get("is_reference_section") or u.get("chunk_kind") == "reference_section"
    }
    ref_leaks = sum(1 for uid in used_uids if uid in ref_uids)

    # Community hierarchy & connectivity
    comm_by_key = {str(c.get("community_key") or ""): c for c in communities}
    l0_viol_comms: list[dict[str, Any]] = []
    misplaced_member_links = 0
    disconnected_comms: list[dict[str, Any]] = []

    for c in communities:
        ck = str(c.get("community_key") or "")
        members = {str(m) for m in (c.get("member_keys") or [])}
        if c.get("level") == 0:
            pk = str(c.get("parent_community_key") or "")
            parent = comm_by_key.get(pk)
            if not parent:
                l0_viol_comms.append({"community_key": ck, "parent_community_key": pk, "missing_count": len(members)})
                misplaced_member_links += len(members)
            else:
                pmembers = {str(m) for m in (parent.get("member_keys") or [])}
                diff = members - pmembers
                if diff:
                    l0_viol_comms.append({"community_key": ck, "parent_community_key": pk, "missing_count": len(diff)})
                    misplaced_member_links += len(diff)
        if len(members) >= 2:
            sub_nodes = [m for m in members if m in g]
            if len(sub_nodes) < len(members):
                disconnected_comms.append({"community_key": ck, "level": c.get("level"), "components": "isolated_nodes", "size": len(members)})
            else:
                sub = g.subgraph(sub_nodes)
                n_comp = nx.number_connected_components(sub)
                if n_comp > 1:
                    disconnected_comms.append({"community_key": ck, "level": c.get("level"), "components": n_comp, "size": len(members)})

    rich_uncovered = [
        str(u.get("unit_id") or "")
        for u in text_units
        if str(u.get("unit_id") or "") not in ref_uids
        and len(str(u.get("clean_text") or "")) > 200
        and str(u.get("unit_id") or "") not in used_uids
    ]

    checks = [
        _make_check(
            "S6_DANGLING_EDGE_ENDPOINTS",
            "P0",
            len(dangling_edges),
            f"Relationships with dangling src_key/dst_key: {len(dangling_edges)}",
            dangling_edges,
        ),
        _make_check(
            "S6_SELF_LOOPS",
            "P0",
            len(self_loops),
            f"Self-loop edges (src_key == dst_key): {len(self_loops)}",
            self_loops,
        ),
        _make_check(
            "S6_EXACT_DUPLICATE_EDGES",
            "P0",
            dup_edges,
            f"Exact duplicate edges (rel_type, src_key, dst_key): {dup_edges}",
            dup_edge_samples,
        ),
        _make_check(
            "S6_REFERENCE_SECTION_LEAKS",
            "P0",
            ref_leaks,
            f"Facts/edges citing reference_section units: {ref_leaks}",
            [],
        ),
        _make_check(
            "S6_L0_SUBSET_L1_VIOLATIONS",
            "P0",
            misplaced_member_links,
            f"L0 subset L1 violations: {len(l0_viol_comms)} L0 comms, {misplaced_member_links} misplaced member links",
            l0_viol_comms,
            meta={"violating_l0_communities": len(l0_viol_comms), "misplaced_member_links": misplaced_member_links},
        ),
        _make_check(
            "S6_DISCONNECTED_COMMUNITIES",
            "P1",
            len(disconnected_comms),
            f"Internally disconnected communities: {len(disconnected_comms)}",
            disconnected_comms,
        ),
        _make_check(
            "S6_RICH_UNCOVERED_NON_REF_UNITS",
            "P2",
            len(rich_uncovered),
            f"Non-ref rich units (>200 chars) with 0 facts & 0 rels: {len(rich_uncovered)}",
            rich_uncovered,
        ),
    ]
    return {"slice": "6_cross_graph_and_communities", "checks": checks}


def run_audit(
    index_dir: Path | str = "data/graphrag_index_v60",
    stage1_dir: Path | str = "data/stage1_v60",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    idx_path = Path(index_dir)
    s1_path = Path(stage1_dir)

    for fname in _REQUIRED_INDEX_FILES:
        req_p = idx_path / fname
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required index file: {req_p}")

    entities = _read_jsonl(idx_path / "entities.jsonl", required=True)
    facts = _read_jsonl(idx_path / "facts.jsonl", required=True)
    relationships = _read_jsonl(idx_path / "relationships.jsonl", required=True)
    communities = _read_jsonl(idx_path / "communities.jsonl", required=True)
    text_units = _read_jsonl(idx_path / "text_units.jsonl", required=True)
    pages = _read_jsonl(s1_path / "pages.jsonl")
    manifest_path = idx_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    ent_by_key = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}

    slices = [
        _audit_slice_1(entities, relationships, text_units, ent_by_key),
        _audit_slice_2(entities, relationships, ent_by_key),
        _audit_slice_3(entities, facts, relationships, ent_by_key),
        _audit_slice_4(entities, facts, ent_by_key),
        _audit_slice_5(entities, relationships, ent_by_key),
        _audit_slice_6(facts, relationships, communities, text_units, ent_by_key),
    ]

    p0_count = 0
    p1_count = 0
    p2_count = 0
    p0_checks_failed = 0
    p1_checks_failed = 0
    p2_checks_failed = 0
    for sl in slices:
        for chk in sl["checks"]:
            cnt = int(chk["count"])
            sev = chk["severity"]
            if sev == "P0":
                p0_count += cnt
                if cnt > 0:
                    p0_checks_failed += 1
            elif sev == "P1":
                p1_count += cnt
                if cnt > 0:
                    p1_checks_failed += 1
            else:
                p2_count += cnt
                if cnt > 0:
                    p2_checks_failed += 1

    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "index_dir": str(idx_path),
        "stage1_dir": str(s1_path),
        "run_id": manifest.get("run_id", ""),
        "elapsed_seconds": elapsed_s,
        "inventory": {
            "entities": len(entities),
            "facts": len(facts),
            "relationships": len(relationships),
            "communities": len(communities),
            "text_units": len(text_units),
            "pages": len(pages),
        },
        "summary": {
            "P0_count": p0_count,
            "P1_count": p1_count,
            "P2_count": p2_count,
            "P0_checks_failed": p0_checks_failed,
            "P1_checks_failed": p1_checks_failed,
            "P2_checks_failed": p2_checks_failed,
        },
        "slices": slices,
    }


def _print_scorecard(report: dict[str, Any]) -> None:
    inv = report["inventory"]
    sm = report["summary"]
    print(f"=== WikiCrop-KG v6.7 Full Audit Scorecard (run_id={report['run_id']}, {report['elapsed_seconds']}s) ===")
    print(
        f"Inventory: entities={inv['entities']} facts={inv['facts']} rels={inv['relationships']} "
        f"comms={inv['communities']} text_units={inv['text_units']} pages={inv['pages']}"
    )
    print(
        f"Totals: P0_count={sm['P0_count']} ({sm['P0_checks_failed']} checks) | "
        f"P1_count={sm['P1_count']} ({sm['P1_checks_failed']} checks) | "
        f"P2_count={sm['P2_count']} ({sm['P2_checks_failed']} checks)"
    )
    for sl in report["slices"]:
        print(f"\n--- Slice {sl['slice']} ---")
        for chk in sl["checks"]:
            status = "PASS" if chk["passed"] else "FAIL"
            print(f"  [{chk['severity']}] {status:4s} {chk['check_id']:38s} count={chk['count']:5d}  {chk['description']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WikiCrop-KG v6.7 read-only full 6-slice auditor.")
    parser.add_argument("--index-dir", default="data/graphrag_index_v60", help="Path to GraphRAG v60 index dir.")
    parser.add_argument("--stage1-dir", default="data/stage1_v60", help="Path to Stage 1 v60 dir.")
    parser.add_argument("--out", default="", help="Optional path to write structured JSON report.")
    args = parser.parse_args(argv)

    try:
        report = run_audit(index_dir=args.index_dir, stage1_dir=args.stage1_dir)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_scorecard(report)
    return 1 if report["summary"]["P0_count"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())

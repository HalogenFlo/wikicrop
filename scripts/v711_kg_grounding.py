"""Shared KG grounding, Vietnamese naturalness, cohort grouping, and 3-way page-bucket helpers for v7.11.0-v4."""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key

FOREIGN_CRAWL_BAN_RE = re.compile(
    r"(?:\bsubsp\.|\bvar\.|\b(?:Turnip|Turnip rape|Rice bean|Adzuki|Abyssinian|Chinese cabbage|"
    r"Teosinte|Einkorn|Khorasan|Fultz-Daruma|Si-Chompoo|Niu leka|Macapuno|Iwahime|Yoshihime|"
    r"Takihime|Otsunahime|Yuusuzumi|Thatcher|Bulu|Gundil|Loethers|Cheribon|Sarvathia|Karangine|"
    r"Volkameriana|Caméor|Arachis hypogaea|Eleusine coracana|Gossypium arboreum|Nephelium)\b)",
    re.IGNORECASE,
)

_LATIN_BINOMIAL_RE = re.compile(r"^[A-Z][a-z]+\s+[a-z]{4,}(?:\s+(?:subsp\.|var\.)\s+[a-z]+)?$")

_VI_PLANT_HEADS: frozenset[str] = frozenset({
    "lúa", "nếp", "ngô", "bắp", "kê", "đậu", "đỗ", "lạc", "vừng", "mè",
    "khoai", "sắn", "mì", "củ", "môn", "cải", "rau", "cà", "ớt", "dưa",
    "bí", "mướp", "bầu", "hành", "tỏi", "hẹ", "bưởi", "cam", "quýt", "chanh",
    "xoài", "mít", "sầu", "dừa", "chuối", "nhãn", "vải", "chôm", "măng", "vú",
    "ổi", "mận", "đào", "lê", "táo", "nho", "đu", "mãng", "na", "thanh",
    "dứa", "khóm", "thơm", "bơ", "hồng", "khế", "cóc", "me", "gấc", "dâu",
    "tiêu", "điều", "chè", "trà", "cao", "mía", "bông", "đay", "gai", "thuốc",
    "thầu", "sả", "gừng", "nghệ", "hương", "bạc", "tràm", "trám", "quế", "hồi",
    "sen", "súng", "sao", "roi", "tắc", "quất", "mơ", "sim",
})

_CULTIVAR_CODE_RE = re.compile(r"^[A-ZĐ]{1,5}\d[0-9A-Za-z.-]*$")

_NON_CROP_EXCLUSIONS: tuple[str, ...] = (
    "lục bình", "bèo", "cỏ lồng vực", "cỏ môi", "cỏ ", "bạch anh",
    "thiên tiên tử", "dâm bụt", "bạch đàn", "tre nứa", "keo đậu",
    "cực nhanh", "lục lạc",
)
_GENERIC_SINGLE_LABELS: frozenset[str] = frozenset({"rau", "hoa", "cỏ"})

_EXPLICIT_COHORT_PREFIX_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^cải củ\b"), "cây lấy củ"),
    (re.compile(r"^(?:bông vải|bông)\b"), "cây công nghiệp và hương liệu"),
    (re.compile(r"^sầu riêng\b"), "cây ăn trái"),
    (re.compile(r"^(?:lạc|dòng lạc|giống lạc|đậu tương|đậu xanh|đậu đen|đậu đỏ|đậu phộng|giống đậu)\b"), "cây họ đậu và hạt lấy dầu"),
    (re.compile(r"^(?:lúa mì|lúa miến|lúa|nếp|ngô|bắp|giống lúa|giống ngô|giống bắp|tiểu mạch|kê|cao lương|bắc thơm|nàng thơm|tài nguyên)\b"), "cây lương thực"),
)

_COHORT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "cây lấy củ",
        ("khoai", "sắn", "củ", "môn", "sọ", "cà rốt", "cây củ"),
    ),
    (
        "rau màu và gia vị",
        (
            "đậu bắp", "cải", "rau", "xà lách", "bắp cải", "cà chua", "cà tím",
            "ớt", "dưa leo", "dưa chuột", "bí", "mướp", "khổ qua", "bầu",
            "hành", "tỏi", "hẹ", "ngò", "mùi", "cần", "rau màu",
        ),
    ),
    (
        "cây ăn trái",
        (
            "bưởi", "cam", "quýt", "chanh", "tắc", "quất", "xoài", "mít",
            "sầu riêng", "dừa", "chuối", "nhãn", "vải", "chôm chôm", "măng cụt",
            "vú sữa", "ổi", "mận", "đào", "lê", "táo", "nho", "đu đủ",
            "mãng cầu", "na", "thanh long", "dưa hấu", "dứa", "khóm", "thơm",
            "bơ", "hồng", "khế", "cóc", "me", "gấc", "dâu tây", "cây ăn quả",
        ),
    ),
    (
        "cây công nghiệp và hương liệu",
        (
            "cà phê", "hồ tiêu", "tiêu", "điều", "chè", "trà", "cao su",
            "ca cao", "mía", "bông", "đay", "gai", "dâu tằm", "thuốc lá",
            "thầu dầu", "sả", "gừng", "nghệ", "hương nhu", "bạc hà", "tràm",
            "quế", "hồi", "cây công nghiệp", "cây lấy đường", "cây lấy sợi",
            "cây kích thích", "cây hương liệu", "cây dầu không ăn được",
        ),
    ),
    (
        "cây họ đậu và hạt lấy dầu",
        (
            "đậu", "đỗ", "lạc", "phộng", "vừng", "mè",
            "fabaceae", "vigna", "glycine", "arachis", "phaseolus",
            "cây họ đậu", "cây dầu ăn",
        ),
    ),
    (
        "cây lương thực",
        (
            "lúa mì", "lúa miến", "lúa", "nếp", "ngô", "bắp", "kê",
            "cao lương", "mạch", "poaceae", "oryza", "zea", "ngũ cốc",
            "các loại kê",
        ),
    ),
)

_CITRUS_WORDS: frozenset[str] = frozenset({"bưởi", "cam", "quýt", "chanh", "tắc", "quất"})
_NON_CITRUS_EXCLUSIONS: tuple[str, ...] = ("chanh dây", "chanh leo", "sả chanh", "cam thảo")
_LEADING_PLANT_PREFIX_RE = re.compile(r"^(?:cây|giống|dòng)\s+")
_UNAMBIGUOUS_WOODY_FRUIT_HEADS: tuple[str, ...] = (
    "xoài", "mít", "sầu riêng", "nhãn", "vải", "bơ", "ổi", "lê",
)
_AMBIGUOUS_PREFIX_SPECIES: dict[str, tuple[tuple[str, str], ...]] = {
    "mận": (
        ("mận hậu", "prunus_salicina"),
        ("mận tam hoa", "prunus_salicina"),
        ("mận cơm", "prunus_salicina"),
        ("mận tả van", "prunus_salicina"),
        ("mận máu", "prunus_salicina"),
        ("mận bắc", "prunus_salicina"),
        ("mận sơn la", "prunus_salicina"),
        ("mận hà nội", "prunus_salicina"),
        ("mận an phước", "syzygium_samarangense"),
        ("mận hồng đào", "syzygium_samarangense"),
        ("mận xanh đường", "syzygium_samarangense"),
        ("mận đường", "syzygium_samarangense"),
        ("mận đá", "syzygium_samarangense"),
        ("mận trắng", "syzygium_samarangense"),
        ("mận đỏ", "syzygium_samarangense"),
        ("mận sữa", "syzygium_samarangense"),
        ("mận thái", "syzygium_samarangense"),
        ("mận hoàng yến", "syzygium_samarangense"),
        ("mận mst", "syzygium_samarangense"),
    ),
    "táo": (
        ("táo ta", "ziziphus_mauritiana"),
        ("táo xanh", "ziziphus_mauritiana"),
        ("táo thái", "ziziphus_mauritiana"),
        ("táo chua", "ziziphus_mauritiana"),
        ("táo đại", "ziziphus_mauritiana"),
        ("táo đào vàng", "ziziphus_mauritiana"),
        ("táo gia lộc", "ziziphus_mauritiana"),
        ("táo thiện phiến", "ziziphus_mauritiana"),
        ("táo tây", "malus_domestica"),
        ("táo mỹ", "malus_domestica"),
        ("táo pháp", "malus_domestica"),
        ("táo fuji", "malus_domestica"),
        ("táo envy", "malus_domestica"),
        ("táo gala", "malus_domestica"),
        ("táo tàu", "ziziphus_jujuba"),
        ("táo đỏ tân cương", "ziziphus_jujuba"),
    ),
    "hồng": (
        ("hồng xiêm", "manilkara_zapota"),
        ("hồng giòn", "diospyros_kaki"),
        ("hồng ngâm", "diospyros_kaki"),
        ("hồng vuông", "diospyros_kaki"),
        ("hồng không hạt", "diospyros_kaki"),
        ("hồng chát", "diospyros_kaki"),
        ("hồng đà lạt", "diospyros_kaki"),
        ("hồng lạng sơn", "diospyros_kaki"),
        ("hồng nhân hậu", "diospyros_kaki"),
        ("hồng quân", "flacourtia"),
    ),
    "đào": (
        ("đào phai", "prunus_persica"),
        ("đào bích", "prunus_persica"),
        ("đào bắc", "prunus_persica"),
        ("đào rừng", "prunus_persica"),
        ("đào sapa", "prunus_persica"),
        ("đào mẫu sơn", "prunus_persica"),
        ("đào lộn hột", "anacardium_occidentale"),
    ),
    "mãng cầu": (
        ("mãng cầu xiêm", "annona_muricata"),
        ("mãng cầu gai", "annona_muricata"),
        ("mãng cầu ta", "annona_squamosa"),
        ("mãng cầu dai", "annona_squamosa"),
        ("mãng cầu bở", "annona_squamosa"),
    ),
}

VN_TAXA_NAMES: tuple[str, ...] = (
    "Họ Hòa thảo",
    "Họ Đậu",
    "Họ Cam quýt",
    "Họ Cà",
    "Họ Cải",
    "Họ Bầu bí",
    "Họ Cau",
    "Họ Hoa hồng",
    "Họ Xoài",
    "Họ Bồ hòn",
)

NON_MATERIAL_BIO_LABELS: frozenset[str] = frozenset({"CayTrong", "GiongCay", "BoPhanCay"})


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def fold_vi(value: str) -> str:
    s = (value or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip()


def parse_unit_pid(uid: str) -> int | None:
    parts = str(uid or "").split(":")
    if len(parts) >= 2 and parts[1].isdigit():
        return int(parts[1])
    return None


def _entity_label(entity: dict[str, Any] | None) -> str:
    if not entity:
        return ""
    return str(entity.get("sub_label") or entity.get("label") or "")


def _is_pure_ascii(text: str) -> bool:
    return all(ord(ch) < 128 for ch in text)


def is_vi_natural_plant(entity: dict[str, Any]) -> bool:
    lb = _entity_label(entity)
    if lb not in {"CayTrong", "GiongCay"}:
        return False
    nm = _nfc(str(entity.get("ten") or ""))
    if not (2 <= len(nm) <= 28):
        return False
    if FOREIGN_CRAWL_BAN_RE.search(nm):
        return False
    tkh = _nfc(str(entity.get("ten_khoa_hoc") or ""))
    if tkh and nm.casefold() == tkh.casefold():
        return False
    low = nm.casefold()
    toks = re.findall(r"[a-zà-ỹđ0-9]+", low)
    if any(t in _VI_PLANT_HEADS for t in toks):
        return True
    first_tok = nm.split()[0].strip("().,;:")
    if any(ch.isdigit() for ch in first_tok) and _CULTIVAR_CODE_RE.match(first_tok):
        return True
    return bool((not _is_pure_ascii(nm)) and ("-" not in nm))


def is_vi_natural_subject(entity: dict[str, Any] | None, raw_name: str = "") -> bool:
    nm = _nfc(raw_name or str((entity or {}).get("ten") or ""))
    if not nm or FOREIGN_CRAWL_BAN_RE.search(nm):
        return False
    lb = _entity_label(entity)
    if entity is not None:
        if lb in {"CayTrong", "GiongCay"}:
            return is_vi_natural_plant(entity)
        if lb == "PhanLoaiSinhHoc":
            tkh = _nfc(str(entity.get("ten_khoa_hoc") or ""))
            return not (_is_pure_ascii(nm) or "×" in nm or (tkh and nm.casefold() == tkh.casefold()))
    return not (
        _is_pure_ascii(nm)
        and lb not in {"HoatChatDuongChat", "SanPhamVatTu", "SauBenh"}
        and ("subsp." in nm.casefold() or "var." in nm.casefold() or _LATIN_BINOMIAL_RE.match(nm))
    )


def _match_cohort_prefix(name: str) -> str:
    low = name.casefold().strip()
    for pat, cname in _EXPLICIT_COHORT_PREFIX_RULES:
        if pat.search(low):
            return cname
    return "khac"


def _match_cohort_text(text: str, *, include_latin: bool) -> str:
    low = text.casefold().strip()
    for pat, cname in _EXPLICIT_COHORT_PREFIX_RULES:
        if pat.search(low):
            return cname
    # Check compound names before single head tokens
    if re.search(r"\bđậu bắp\b", low) or re.search(r"\bbắp cải\b", low):
        return "rau màu và gia vị"
    if re.search(r"\bdưa hấu\b", low):
        return "cây ăn trái"
    if re.search(r"\b(?:cà phê|ca cao|cà cao|hạt điều|điều)\b", low):
        return "cây công nghiệp và hương liệu"
    if re.search(r"\b(?:khoai|cà rốt|sắn)\b", low) or (re.search(r"\bmì\b", low) and "lúa mì" not in low):
        return "cây lấy củ"
    for cname, kws in _COHORT_RULES:
        for kw in kws:
            if not include_latin and kw in {"fabaceae", "vigna", "glycine", "arachis", "phaseolus", "poaceae", "oryza", "zea"}:
                continue
            if kw in {"cây củ", "rau màu", "cây ăn quả", "cây công nghiệp", "cây lấy đường", "cây lấy sợi", "cây kích thích", "cây hương liệu", "cây dầu không ăn được", "cây họ đậu", "cây dầu ăn", "ngũ cốc", "các loại kê"}:
                if include_latin and re.search(rf"\b{re.escape(kw)}\b", low):
                    return cname
                continue
            if re.search(rf"\b{re.escape(kw)}\b", low):
                return cname
    return "khac"


def _strip_plant_prefix(name: str) -> str:
    low = unicodedata.normalize("NFC", name or "").casefold().strip()
    return _LEADING_PLANT_PREFIX_RE.sub("", low).strip()


def _is_true_citrus(name_low: str) -> bool:
    if any(ex in name_low for ex in _NON_CITRUS_EXCLUSIONS):
        return False
    toks = re.findall(r"[a-zà-ỹđ]+", name_low)
    return bool(toks and toks[0] in _CITRUS_WORDS)


def _extract_unambiguous_woody_head(name_low: str) -> str:
    for head in _UNAMBIGUOUS_WOODY_FRUIT_HEADS:
        if re.match(rf"^{re.escape(head)}(?:\s|$)", name_low):
            return head
    return ""


def _resolve_ambiguous_species(name_low: str) -> tuple[str, str]:
    """Return (ambiguous_prefix, resolved_species_tag) if name starts with an ambiguous prefix."""
    folded = fold_vi(name_low)
    for prefix, aliases in _AMBIGUOUS_PREFIX_SPECIES.items():
        if re.match(rf"^{re.escape(prefix)}(?:\s|$)", name_low):
            for cultivar, species_tag in sorted(aliases, key=lambda x: len(x[0]), reverse=True):
                cf = fold_vi(cultivar)
                if folded == cf or folded.startswith(f"{cf} "):
                    return prefix, species_tag
            return prefix, ""
    return "", ""


def are_graft_compatible(
    name_a: str,
    name_b: str,
    real_graft_pairs: set[tuple[str, str]],
    *,
    species_by_name: dict[str, set[str]] | None = None,
) -> bool:
    fa, fb = fold_vi(name_a), fold_vi(name_b)
    if not fa or not fb or fa == fb:
        return False
    if (fa, fb) in real_graft_pairs or (fb, fa) in real_graft_pairs:
        return True
    if species_by_name:
        sa = species_by_name.get(fa)
        sb = species_by_name.get(fb)
        if sa and sb:
            if sa & sb:
                return True
            return all(sp.startswith("citrus ") for sp in sa) and all(sp.startswith("citrus ") for sp in sb)
    la, lb = _strip_plant_prefix(name_a), _strip_plant_prefix(name_b)
    if _is_true_citrus(la) and _is_true_citrus(lb):
        return True
    pa, spa = _resolve_ambiguous_species(la)
    pb, spb = _resolve_ambiguous_species(lb)
    if pa or pb:
        return bool(pa and pa == pb and spa and spa == spb)
    ha = _extract_unambiguous_woody_head(la)
    hb = _extract_unambiguous_woody_head(lb)
    return bool(ha and ha == hb)


@dataclass
class KGGroundingContext:
    entities: dict[str, dict[str, Any]]
    forbidden_pids: set[int]
    pid_to_bucket: dict[int, str]
    entity_primary_pid: dict[str, int]
    name_to_pids: dict[str, set[int]]
    name_to_cohort: dict[str, str]
    name_to_labels: dict[str, set[str]]
    cohorts_by_bucket: dict[str, dict[str, list[tuple[str, str, int]]]]
    plants_by_bucket: dict[str, list[dict[str, Any]]]
    graft_pairs_by_bucket: dict[str, list[tuple[str, str, list[int]]]]
    rotation_pairs_by_bucket: dict[str, list[tuple[str, str, list[int]]]]
    real_graft_pairs: set[tuple[str, str]]
    vi_taxa_names: list[str] = field(default_factory=list)

    def entity_pids(self, ek: str) -> list[int]:
        p = self.entity_primary_pid.get(ek)
        if p is not None and p not in self.forbidden_pids:
            return [p]
        e = self.entities.get(ek) or {}
        dp = e.get("dedicated_page_id")
        if str(dp or "").isdigit():
            ip = int(dp)
            if ip not in self.forbidden_pids:
                return [ip]
        return []

    def name_pids(self, name: str) -> list[int]:
        nk = norm_vi_key(name)
        ps = sorted(p for p in self.name_to_pids.get(nk, set()) if p not in self.forbidden_pids)
        return ps if self.pids_bucket(ps) in {"gold", "val", "train"} else []

    def rel_pids(self, rel: dict[str, Any]) -> list[int]:
        out: set[int] = set()
        up = parse_unit_pid(str(rel.get("unit_id") or ""))
        if up is not None and up not in self.forbidden_pids:
            out.add(up)
        for side in ("src_key", "dst_key"):
            ek = str(rel.get(side) or "")
            e = self.entities.get(ek)
            if not e:
                continue
            dp = e.get("dedicated_page_id")
            if str(dp or "").isdigit():
                ip = int(dp)
                if ip not in self.forbidden_pids:
                    out.add(ip)
            elif _entity_label(e) in {"CayTrong", "GiongCay", "SanPhamVatTu"}:
                pp = self.entity_primary_pid.get(ek)
                if pp is not None and pp not in self.forbidden_pids:
                    out.add(pp)
        return sorted(out)

    def pids_bucket(self, pids: list[int] | set[int] | tuple[int, ...]) -> str | None:
        clean = [int(p) for p in pids if str(p).isdigit()]
        if not clean:
            return ""
        if any(p in self.forbidden_pids for p in clean):
            return None
        buckets = {self.pid_to_bucket.get(p) for p in clean}
        if None in buckets or len(buckets) != 1:
            return None
        return next(iter(buckets))

    def pick_bucket(self, i: int) -> str:
        m = i % 14
        if m == 0:
            return "gold"
        if m in (1, 2):
            return "val"
        return "train"

    def is_san_pham_vat_tu_name(self, name: str) -> bool:
        return "SanPhamVatTu" in self.name_to_labels.get(norm_vi_key(name), set())

    def is_non_material_bio_name(self, name: str) -> bool:
        lbs = self.name_to_labels.get(norm_vi_key(name), set())
        return bool(lbs & NON_MATERIAL_BIO_LABELS) and ("SanPhamVatTu" not in lbs)


def build_kg_grounding_context(
    entities: dict[str, dict[str, Any]],
    facts: list[dict[str, Any]],
    rels: list[dict[str, Any]],
    forbidden_pids: set[int],
    *,
    seed: int = 7114,
) -> KGGroundingContext:
    """Build stratified 3-way page buckets (`gold`, `val`, `train`) and agronomic cohorts."""
    pid_weight: Counter[int] = Counter()
    for e in entities.values():
        dp = e.get("dedicated_page_id")
        if str(dp or "").isdigit():
            ip = int(dp)
            if ip not in forbidden_pids:
                pid_weight[ip] += 1
    for f in facts:
        fp = f.get("page_id")
        if str(fp or "").isdigit():
            ip = int(fp)
            if ip not in forbidden_pids:
                pid_weight[ip] += 1
    for r in rels:
        up = parse_unit_pid(str(r.get("unit_id") or ""))
        if up is not None and up not in forbidden_pids:
            pid_weight[up] += 1

    all_pids = sorted(pid_weight.keys(), key=lambda p: (-pid_weight[p], p))
    rng = random.Random(seed)
    pid_to_bucket: dict[int, str] = {}
    for start in range(0, len(all_pids), 18):
        blk = list(all_pids[start : start + 18])
        rng.shuffle(blk)
        if blk:
            pid_to_bucket[blk[0]] = "gold"
        for p in blk[1:3]:
            pid_to_bucket[p] = "val"
        for p in blk[3:]:
            pid_to_bucket[p] = "train"

    # Helper to inspect pure-bucket edges before freezing pid_to_bucket
    def _raw_rel_pids(r: dict[str, Any]) -> set[int]:
        out: set[int] = set()
        up = parse_unit_pid(str(r.get("unit_id") or ""))
        if up is not None and up not in forbidden_pids:
            out.add(up)
        for side in ("src_key", "dst_key"):
            e = entities.get(str(r.get(side) or ""))
            if e and str(e.get("dedicated_page_id") or "").isdigit():
                ip = int(e["dedicated_page_id"])
                if ip not in forbidden_pids:
                    out.add(ip)
        return out

    rels_by_rt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rels:
        rt = str(r.get("rel_type") or "")
        if rt:
            rels_by_rt[rt].append(r)

    # Guarantee every one of the 28 KG rel_types has >= 3 pure-train edges
    for rt, r_list in sorted(rels_by_rt.items()):
        pure_train = sum(
            1
            for r in r_list
            if (rps := _raw_rel_pids(r)) and all(pid_to_bucket.get(p) == "train" for p in rps)
        )
        if pure_train >= 3:
            continue
        candidates = [r for r in r_list if _raw_rel_pids(r)]
        candidates.sort(key=lambda r: len(_raw_rel_pids(r)))
        for r in candidates:
            if pure_train >= 3:
                break
            rps = _raw_rel_pids(r)
            if not any(pid_to_bucket.get(p) != "train" for p in rps):
                continue
            for p in rps:
                if p in pid_to_bucket:
                    pid_to_bucket[p] = "train"
            pure_train += 1

    # Assign primary pids for CayTrong / GiongCay / SanPhamVatTu
    subj_pid_counts: dict[str, Counter[int]] = defaultdict(Counter)
    for f in facts:
        fp = f.get("page_id")
        sk = str(f.get("subject_key") or "")
        if sk and str(fp or "").isdigit():
            ip = int(fp)
            if ip not in forbidden_pids:
                subj_pid_counts[sk][ip] += 2
    for r in rels:
        up = parse_unit_pid(str(r.get("unit_id") or ""))
        if up is not None and up not in forbidden_pids:
            subj_pid_counts[str(r.get("src_key") or "")][up] += 1
            subj_pid_counts[str(r.get("dst_key") or "")][up] += 1

    entity_primary_pid: dict[str, int] = {}
    name_to_pids: dict[str, set[int]] = defaultdict(set)
    name_to_labels: dict[str, set[str]] = defaultdict(set)
    for ek, e in entities.items():
        lb = _entity_label(e)
        nm = _nfc(str(e.get("ten") or ""))
        nk = norm_vi_key(nm)
        if nk and lb:
            name_to_labels[nk].add(lb)
        dp = e.get("dedicated_page_id")
        if str(dp or "").isdigit():
            ip = int(dp)
            if ip not in forbidden_pids:
                entity_primary_pid[ek] = ip
                if nk:
                    name_to_pids[nk].add(ip)
                continue
        if lb in {"CayTrong", "GiongCay", "SanPhamVatTu"} and subj_pid_counts.get(ek):
            chosen_pid = subj_pid_counts[ek].most_common(1)[0][0]
            entity_primary_pid[ek] = chosen_pid
            if nk:
                name_to_pids[nk].add(chosen_pid)

    # Agronomic cohorts using name first, then BAO_GOM + THUOC_PHAN_LOAI
    parent_of: dict[str, list[str]] = defaultdict(list)
    taxon_of: dict[str, list[str]] = defaultdict(list)
    real_graft_pairs: set[tuple[str, str]] = set()
    for r in rels:
        rt = str(r.get("rel_type") or "")
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        se, de = entities.get(sk), entities.get(dk)
        if not se or not de:
            continue
        if rt == "BAO_GOM" and _entity_label(se) in {"NhomCay", "CayTrong", "PhanNhomGiong"}:
            parent_of[dk].append(_nfc(str(se.get("ten") or "")))
        elif rt == "THUOC_PHAN_LOAI":
            taxon_of[sk].append(_nfc(str(de.get("ten") or "")))
        elif rt == "LAM_GOC_GHEP_CHO":
            fa, fb = fold_vi(str(se.get("ten") or "")), fold_vi(str(de.get("ten") or ""))
            if fa and fb:
                real_graft_pairs.add((fa, fb))
                real_graft_pairs.add((fb, fa))

    name_to_cohort: dict[str, str] = {}
    cohorts_by_bucket: dict[str, dict[str, list[tuple[str, str, int]]]] = {
        b: defaultdict(list) for b in ("gold", "val", "train")
    }
    plants_by_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in ("gold", "val", "train")}
    seen_cohort_name: dict[tuple[str, str], set[str]] = defaultdict(set)

    for ek, e in entities.items():
        lb = _entity_label(e)
        if lb not in {"CayTrong", "GiongCay"}:
            continue
        nm = _nfc(str(e.get("ten") or ""))
        nk = norm_vi_key(nm)
        low_nm = nm.casefold()
        if low_nm in _GENERIC_SINGLE_LABELS or any(ex in low_nm for ex in _NON_CROP_EXCLUSIONS):
            name_to_cohort[nk] = "khac"
            continue
        cohort = _match_cohort_prefix(nm)
        if cohort == "khac" and parent_of.get(ek):
            cohort = _match_cohort_text(" ".join(parent_of[ek]), include_latin=True)
        if cohort == "khac":
            cohort = _match_cohort_text(nm, include_latin=False)
        if cohort == "khac":
            blob = " ".join([str(e.get("ten_khoa_hoc") or ""), *taxon_of.get(ek, [])])
            cohort = _match_cohort_text(blob, include_latin=True)
        name_to_cohort[nk] = cohort
        pid = entity_primary_pid.get(ek)
        if pid is None or not is_vi_natural_plant(e):
            continue
        bucket = pid_to_bucket.get(pid)
        if bucket not in plants_by_bucket:
            continue
        plants_by_bucket[bucket].append(e)
        if cohort != "khac" and nk not in seen_cohort_name[(bucket, cohort)]:
            seen_cohort_name[(bucket, cohort)].add(nk)
            cohorts_by_bucket[bucket][cohort].append((ek, nm, pid))

    ctx = KGGroundingContext(
        entities=entities,
        forbidden_pids=set(forbidden_pids),
        pid_to_bucket=pid_to_bucket,
        entity_primary_pid=entity_primary_pid,
        name_to_pids={k: set(v) for k, v in name_to_pids.items()},
        name_to_cohort=name_to_cohort,
        name_to_labels={k: set(v) for k, v in name_to_labels.items()},
        cohorts_by_bucket={b: {c: list(v) for c, v in m.items()} for b, m in cohorts_by_bucket.items()},
        plants_by_bucket=plants_by_bucket,
        graft_pairs_by_bucket={b: [] for b in ("gold", "val", "train")},
        rotation_pairs_by_bucket={b: [] for b in ("gold", "val", "train")},
        real_graft_pairs=real_graft_pairs,
        vi_taxa_names=[],
    )

    # Populate graft & rotation pairs strictly inside single buckets
    seen_graft: set[tuple[str, str, str]] = set()
    seen_rot: set[tuple[str, str, str]] = set()
    for r in rels:
        rt = str(r.get("rel_type") or "")
        if rt not in {"LAM_GOC_GHEP_CHO", "LUAN_CANH_VOI"}:
            continue
        se, de = entities.get(str(r.get("src_key") or "")), entities.get(str(r.get("dst_key") or ""))
        if not se or not de or not is_vi_natural_subject(se) or not is_vi_natural_subject(de):
            continue
        rpids = ctx.rel_pids(r)
        b = ctx.pids_bucket(rpids)
        if b not in {"gold", "val", "train"}:
            continue
        na, nb = _nfc(str(se.get("ten") or "")), _nfc(str(de.get("ten") or ""))
        if not na or not nb or fold_vi(na) == fold_vi(nb):
            continue
        pair_key = (b, *sorted((fold_vi(na), fold_vi(nb))))
        if rt == "LAM_GOC_GHEP_CHO" and pair_key not in seen_graft:
            seen_graft.add(pair_key)
            ctx.graft_pairs_by_bucket[b].append((na, nb, rpids))
        elif rt == "LUAN_CANH_VOI" and pair_key not in seen_rot:
            seen_rot.add(pair_key)
            ctx.rotation_pairs_by_bucket[b].append((na, nb, rpids))

    # Supplement graft pairs with within-bucket citrus / same-species woody fruit pairs
    species_by_name: dict[str, set[str]] = defaultdict(set)
    for e in entities.values():
        nm = _nfc(str(e.get("ten") or ""))
        tkh = _nfc(str(e.get("ten_khoa_hoc") or ""))
        fnm = fold_vi(nm)
        if fnm and tkh:
            toks_sp = tkh.casefold().split()
            if len(toks_sp) >= 2:
                species_by_name[fnm].add(f"{toks_sp[0]} {toks_sp[1]}")
    for b in ("gold", "val", "train"):
        fruits = ctx.cohorts_by_bucket[b].get("cây ăn trái", [])
        for idx_a in range(len(fruits)):
            _, na, pa = fruits[idx_a]
            for idx_b in range(idx_a + 1, min(len(fruits), idx_a + 20)):
                _, nb, pb = fruits[idx_b]
                if are_graft_compatible(na, nb, real_graft_pairs, species_by_name=species_by_name):
                    pk = (b, *sorted((fold_vi(na), fold_vi(nb))))
                    if pk not in seen_graft:
                        seen_graft.add(pk)
                        ctx.graft_pairs_by_bucket[b].append((na, nb, sorted({pa, pb})))

    # Vietnamese taxon names
    vi_taxa = list(VN_TAXA_NAMES)
    for e in entities.values():
        if _entity_label(e) == "PhanLoaiSinhHoc" and is_vi_natural_subject(e):
            nm = _nfc(str(e.get("ten") or ""))
            if nm and nm not in vi_taxa:
                vi_taxa.append(nm)
    ctx.vi_taxa_names = vi_taxa
    return ctx

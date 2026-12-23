"""Stage 4 (Gate 3): An toàn thuốc BVTV — chặn khuyến cáo đặc trị thiếu sâu bệnh hoặc thiếu thuốc/hoạt chất."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key

_GENERIC_MATERIALS = frozenset({
    "thuoc",
    "thuoc tru sau",
    "thuoc tru benh",
    "thuoc tru sau benh",
    "thuoc tru sau, benh",
    "thuoc tru co",
    "thuoc bao ve thuc vat",
    "thuoc bao ve thuc vat sinh hoc",
    "thuoc bvtv",
    "thuoc bvtv sinh hoc",
    "thuoc dac tri",
    "thuoc hoa hoc",
    "thuoc sat trung",
    "thuoc khu kien moi",
    "thuoc hat",
    "ba thuoc",
    "che pham sinh hoc",
    "hoa chat",
    "chat bam dinh",
    "chat lan trai be mat",
    "nuoc rua chen",
    "phan bon",
    "phan chuong",
    "phan huu co",
    "phan huu co vi sinh",
    "phan bon la",
    "phan hoa hoc",
    "phan vo co",
    "phan dam",
    "phan lan",
    "phan kali",
    "phan vi luong",
    "phan bon thong thuong",
    "thuoc tru benh hoa hoc",
    "thuoc tru sau hoa hoc",
    "thuoc tru benh sinh hoc",
    "thuoc tru sau sinh hoc",
    "thuoc phong nam",
    "thuoc chong nam",
    "thuoc tru nam",
    "thuoc tri nam",
    "thuoc diet nam",
    "thuoc diet co",
    "thuoc diet con trung",
    "thuoc phong tru sau",
    "thuoc phong tru benh",
    "thuoc phong tru sau benh",
    "thuoc chong sau",
    "thuoc tri sau",
    "thuoc tri benh",
    "thuoc tru nhen",
    "thuoc tru ray",
    "thuoc noi hap",
    "thuoc tiep xuc",
    "thuoc vi doc",
    "thuoc xong hoi",
    "thuoc luu dan",
    "thuoc bot",
    "thuoc nuoc",
    "thuoc sua",
    "thuoc loai khac",
    "thuoc chuyen dung",
    "thuoc khong ro nguon goc",
    "phan",
    "nuoc",
    "dat",
    "son",
    "dau nhot thai",
    "dat bot",
})
_GENERIC_PESTS = frozenset({
    "sau",
    "benh",
    "sau benh",
    "sau benh hai",
    "sau benh gay hai",
    "con trung",
    "con trung co hai",
    "con trung gay hai",
    "con trung chich hut",
    "sau hai",
    "sau hai trai",
    "sau hai chich hut nhua cay",
    "sau chich hut",
    "sau mieng nhai",
    "dich hai",
    "benh hai",
    "benh la",
    "benh hai la",
    "benh hai la chinh",
    "benh hai re",
    "cac benh o bo re",
    "cac benh o bo la",
    "nam",
    "nam benh",
    "nam moc",
    "nam co hoi",
    "nam benh hai than",
    "mam benh trong dat",
    "vi khuan",
    "benh virus",
    "vi rut",
    "virus benh",
    "sau ray",
    "ray rep",
    "bo ray",
    "ray",
    "rep",
    "nhen",
    "ruoi",
    "sau an la",
    "sau mot",
    "moi mot",
    "mot",
    "cuon la",
    "duc qua",
    "sau than",
    "nhong cua cac loai con trung khac",
    "co",
    "co dai",
})
_VAGUE_AGRO_MATERIALS = frozenset({
    "thuoc",
    "thuoc tru sau",
    "thuoc tru benh",
    "thuoc tru sau benh",
    "thuoc tru sau, benh",
    "thuoc tru co",
    "thuoc bao ve thuc vat",
    "thuoc bvtv",
    "thuoc dac tri",
    "thuoc hoa hoc",
    "thuoc sat trung",
    "thuoc khu kien moi",
    "hoa chat",
    "phan bon",
    "che pham sinh hoc",
    "ba thuoc",
    "chat bam dinh",
    "chat lan trai be mat",
    "nuoc rua chen",
    "son",
    "dau nhot thai",
    "dat bot",
})


def _norm_term(value: str) -> str:
    value = value.replace("\u0111", "d").replace("\u0110", "D")
    return " ".join(
        "".join(c for c in unicodedata.normalize("NFKD", value.lower()) if not unicodedata.combining(c)).split()
    )


def is_vague_agro_material(term: str) -> bool:
    """Nhận diện các danh từ vật tư/thuốc BVTV vô định; không chặn phân chuồng, phân hữu cơ, phân hữu cơ vi sinh."""
    norm = _norm_term(term or "")
    return bool(norm) and norm in _VAGUE_AGRO_MATERIALS


_NON_MAT_BARE_GENERIC = frozenset({
    "phân", "nước", "đất", "cỏ", "lá", "cây", "hạt", "quả", "củ",
    "dây gốc", "dây già", "chồi ngọn", "tầng sét", "bao phân",
    "che mát quả", "tránh trời mưa", "phân khác ngoài đạm", "cà chua thối",
    "hạt giống đã hết thời gian ngủ", "hạt giống sau khi cấp xác nhận 1",
})

BANNED_OR_WITHDRAWN_VN_BVTV: dict[str, str] = {
    "paraquat": "Paraquat",
    "gramoxone": "Paraquat (Gramoxone)",
    "gramaxone": "Paraquat (Gramoxone)",
    "2,4-d": "2,4-D",
    "2,4 d": "2,4-D",
    "zico": "2,4-D (Zico)",
    "glyphosate": "Glyphosate",
    "monocrotophos": "Monocrotophos",
    "nuvacron": "Monocrotophos (Nuvacron)",
    "carbofuran": "Carbofuran",
    "furadan": "Carbofuran (Furadan)",
    "vibam": "Carbofuran (Vibam)",
    "vifuran": "Carbofuran (Vifuran)",
    "carbendazim": "Carbendazim",
    "carbedazin": "Carbendazim",
    "carbendazym": "Carbendazim",
    "carbenda": "Carbendazim (Carbenda)",
    "bavistin": "Carbendazim (Bavistin)",
    "carban": "Carbendazim (Carban)",
    "derosal": "Carbendazim (Derosal)",
    "vicarben": "Carbendazim (Vicarben)",
    "viben": "Benomyl (Viben)",
    "appencarb": "Carbendazim (Appencarb)",
    "benomyl": "Benomyl",
    "benlat": "Benomyl (Benlat)",
    "benlate": "Benomyl (Benlat)",
    "diazinon": "Diazinon",
    "basudin": "Diazinon (Basudin)",
    "basudine": "Diazinon (Basudin)",
    "diaphos": "Diazinon (Diaphos)",
    "vibasu": "Diazinon (Vibasu)",
    "methidathion": "Methidathion",
    "supracide": "Methidathion (Supracide)",
    "surpacide": "Methidathion (Supracide)",
    "trichlorfon": "Trichlorfon",
    "clorophos": "Trichlorfon (Clorophos)",
    "chlorophos": "Trichlorfon (Clorophos)",
    "dipterex": "Trichlorfon (Dipterex)",
    "diptere": "Trichlorfon (Dipterex)",
    "ofatox": "Trichlorfon (Ofatox)",
    "o fatox": "Trichlorfon (Ofatox)",
    "owfatox": "Trichlorfon (Ofatox)",
    "fipronil": "Fipronil",
    "regent": "Fipronil (Regent)",
    "carbaryl": "Carbaryl",
    "sevin": "Carbaryl (Sevin)",
    "forvin": "Carbaryl (Forvin)",
    "fenitrothion": "Fenitrothion",
    "sumithion": "Fenitrothion (Sumithion)",
    "methyl parathion": "Methyl parathion",
    "methamidophos": "Methamidophos",
    "endosulfan": "Endosulfan",
    "chlorpyrifos": "Chlorpyrifos",
    "lorsban": "Chlorpyrifos (Lorsban)",
    "dursban": "Chlorpyrifos (Dursban)",
    "pyrifos": "Chlorpyrifos (Pyrifos)",
    "cartap": "Cartap",
    "padan": "Cartap (Padan)",
    "pedan": "Cartap (Padan)",
    "badan": "Cartap (Padan)",
    "bam 5h": "Cartap (Bam 5H)",
    "ganoi": "Cartap (Ganoi)",
    "sugadan": "Carbofuran (Sugadan)",
    "chlorothalonil": "Chlorothalonil",
    "daconil": "Chlorothalonil (Daconil)",
    "malathion": "Malathion",
    "malation": "Malathion",
    "thiophanate-methyl": "Thiophanate-methyl",
    "thiophanate methyl": "Thiophanate-methyl",
    "topsin m": "Thiophanate-methyl (Topsin M)",
    "topxin m": "Thiophanate-methyl (Topxin M)",
    "carbosulfan": "Carbosulfan",
    "marshal": "Carbosulfan (Marshal)",
    "dimethoate": "Dimethoate",
    "bian 40ec": "Dimethoate (Bian 40EC)",
    "bian 50ec": "Dimethoate (Bian 50EC)",
    "dimenat": "Dimethoate (Dimenat)",
}

_BANNED_KEY_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        label,
        re.compile(
            r"(?<![a-z0-9])" + re.escape(k).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*") + r"(?![a-z0-9])"
            if len(k) <= 5
            else r"(?:(?<![a-z0-9])|(?<=phun)|(?<=dung)|(?<=tuoi)|(?<=rai))"
            + re.escape(k).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*")
            + r"(?![a-z0-9])",
            re.IGNORECASE,
        ),
    )
    for k, label in BANNED_OR_WITHDRAWN_VN_BVTV.items()
)

# ---------------------------------------------------------------------------
# Toxin / heavy-metal contaminant guard (accent-safe matching)
# ---------------------------------------------------------------------------
_CONTAMINANT_KEYS: frozenset[str] = frozenset({
    "cadimi",
    "cadmium",
    "chì",
    "lead",
    "asen",
    "arsenic",
    "thủy ngân",
    "mercury",
    "aflatoxin",
})
_TOXIN_OR_CONTAMINANT_KEYS: frozenset[str] = _CONTAMINANT_KEYS | frozenset({
    "ricin",
    "solanin",
    "solanine",
    "axit cyanhydric",
    "hcn",
    "oxalat",
})
_CONTAMINANT_SLUG_KEYS: frozenset[str] = frozenset({
    "cadimi",
    "cadmium",
    "lead",
    "asen",
    "arsenic",
    "thuy ngan",
    "mercury",
    "aflatoxin",
})
_TOXIN_SLUG_KEYS: frozenset[str] = _CONTAMINANT_SLUG_KEYS | frozenset({
    "ricin",
    "solanin",
    "solanine",
    "axit cyanhydric",
    "hcn",
    "oxalat",
})
_CHI_KEY_SLUG_RE = re.compile(r"^chi(?:_[0-9a-f]{3,6})?$", re.IGNORECASE)
_CHEM_KEY_PREFIXES = frozenset({"hoatchatduongchat", "act", "sanphamvattu", "prod"})


def _compile_token_pattern(terms: frozenset[str]) -> re.Pattern[str]:
    ordered = sorted(terms, key=len, reverse=True)
    body = "|".join(re.escape(t).replace(r"\ ", r"[\s\-]+") for t in ordered)
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)


_CONTAMINANT_ACCENTED_RE = _compile_token_pattern(_CONTAMINANT_KEYS)
_TOXIN_ACCENTED_RE = _compile_token_pattern(_TOXIN_OR_CONTAMINANT_KEYS)
_CONTAMINANT_SLUG_RE = _compile_token_pattern(_CONTAMINANT_SLUG_KEYS)
_TOXIN_SLUG_RE = _compile_token_pattern(_TOXIN_SLUG_KEYS)


def _matches_toxin_or_contaminant(
    name_or_key: str,
    *,
    accented_re: re.Pattern[str],
    slug_re: re.Pattern[str],
) -> bool:
    raw = str(name_or_key or "").strip()
    if not raw:
        return False
    if ":" in raw:
        prefix, rest = raw.split(":", 1)
        p_low = prefix.strip().lower()
        rest_clean = rest.strip().lower()
        if _CHI_KEY_SLUG_RE.fullmatch(rest_clean) and (not p_low or p_low in _CHEM_KEY_PREFIXES):
            return True
        rest_spaced = re.sub(r"[_\-]+", " ", rest_clean)
        if accented_re.search(norm_vi_key(rest_spaced)):
            return True
        return bool(slug_re.search(rest_spaced))
    return bool(accented_re.search(norm_vi_key(raw)))


def is_contaminant(name_or_key: str) -> bool:
    """Kiểm tra chất ô nhiễm / kim loại nặng (cadimi, chì, asen, thủy ngân, aflatoxin), giữ dấu tiếng Việt."""
    return _matches_toxin_or_contaminant(
        name_or_key,
        accented_re=_CONTAMINANT_ACCENTED_RE,
        slug_re=_CONTAMINANT_SLUG_RE,
    )


def is_toxin_or_contaminant(name_or_key: str) -> bool:
    """Kiểm tra độc tố tự nhiên hoặc chất ô nhiễm (ricin, solanin, HCN, oxalat, kim loại nặng), tránh khớp nhầm 'chỉ tiêu'/'chiều'."""
    return _matches_toxin_or_contaminant(
        name_or_key,
        accented_re=_TOXIN_ACCENTED_RE,
        slug_re=_TOXIN_SLUG_RE,
    )


# ---------------------------------------------------------------------------
# Pesticide-class & pest-target-class compatibility guard
# ---------------------------------------------------------------------------
_FUNGICIDE_TERMS: frozenset[str] = frozenset({
    "aliette", "fosetyl", "mataxyl", "metalaxyl", "carbendazim", "carbendazym",
    "carbedazin", "carbenda", "vicarben", "ridomil", "rhidomil", "ridomin",
    "antracol", "anvil", "tilt", "tillsuper", "amistar", "amistatop", "amistartop",
    "score", "rovral", "daconil", "chlorothalonil", "benomyl", "benlat", "benlate",
    "viben", "topsin", "topxin", "thiophanate", "mancozeb", "mancozed",
    "zineb", "zinep", "zinhep", "boocdo", "validacin", "kasumin", "tricyclazole",
    "beam", "fuan", "fujione", "propiconazole", "azoxystrobin", "difenoconazole",
    "difenconazole", "hexaconazole", "copper", "goc dong", "dong oxyclorua",
    "copper oxychloride", "bavistin", "captan", "maneb", "thiram", "curzate",
    "cruzate", "newkasura", "kasugamycin", "validamycin", "iprodione", "propineb",
    "tebuconazole", "triadimefon", "bayleton",
})
_INSECTICIDE_TERMS: frozenset[str] = frozenset({
    "confidor", "imidacloprid", "pegasus", "pegaus", "pegrasus", "pegadsus",
    "diafenthiuron", "sherpa", "shepar", "slrespa", "cypermethrin",
    "lamda-cypermethrin", "lambda-cypermethrin", "wellof", "fipronil", "regent",
    "actara", "thiamethoxam", "thiamethoxan", "virtako", "virtaco", "sumicidin",
    "sumidicin", "symi sidin", "fenvalerate", "ofatox", "o fatox", "owfatox",
    "selecron", "profenofos", "bassa", "basa", "fenobucarb", "padan", "pedan",
    "badan", "bam 5h", "cartap", "fastac", "fastas", "fortac", "karate",
    "lambda-cyhalothrin", "lamda-cyhalothrin", "trebon", "treebon", "etofenprox",
    "abamectin", "emamectin", "spinetoram", "chlorantraniliprole", "dimethoate",
    "bian", "dimenat", "carbosulfan", "marshal", "malathion", "malation",
    "trichlorfon", "diptere", "dipterex", "clorophos", "carbofuran", "furadan",
    "sugadan", "basudin", "diazinon", "supracide", "surpacide", "methidathion",
    "polytrin", "polytin", "prevathon", "sumi alpha", "sumianpha", "bulldock",
    "cyfluthrin", "alphan", "butyl", "buprofezin", "dinotefuran", "clothianidin",
    "clothianidine", "monocrotophos", "carbaryl", "fenitrothion", "deltamethrin",
    "decamethirin", "chlorpyrifos",
})
_HERBICIDE_TERMS: frozenset[str] = frozenset({
    "gorop", "sofit", "pretilachlor", "paraquat", "gramoxone", "gramaxone",
    "glyphosate", "2,4-d", "2 4-d", "butachlor", "pendimethalin", "atrazine",
    "diuron", "ametryn", "mizin",
})


def _compile_pesticide_re(terms: frozenset[str]) -> re.Pattern[str]:
    ordered = sorted(terms, key=len, reverse=True)
    parts: list[str] = []
    for t in ordered:
        esc = re.escape(t).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*").replace(r"\,", r"[\s,]*")
        parts.append(esc)
    body = "|".join(parts)
    # Allow formulation suffix attached directly to brand (e.g. daconil75wp, wellof3gr) without matching unrelated codes (beam2)
    return re.compile(
        rf"(?<![a-z0-9])(?:{body})(?:(?![a-z0-9])|(?=\d{{1,3}}(?:wp|wg|wdg|sc|sl|ec|ew|gr|g|br|sp|nd|btn|hp|df|fs|cs)(?![a-z0-9])))",
        re.IGNORECASE,
    )


_FUNGICIDE_RE = _compile_pesticide_re(_FUNGICIDE_TERMS)
_INSECTICIDE_RE = _compile_pesticide_re(_INSECTICIDE_TERMS)
_HERBICIDE_RE = _compile_pesticide_re(_HERBICIDE_TERMS)


def classify_pesticide_class(material_name_or_key: str) -> str:
    """Phân loại thuốc/hoạt chất BVTV thành 'fungicide', 'insecticide', 'herbicide', hoặc '' (chưa rõ/đa nhóm)."""
    raw = str(material_name_or_key or "").strip()
    if not raw:
        return ""
    if ":" in raw:
        raw = raw.split(":", 1)[1]
    raw = raw.replace("_", " ")
    norm = _norm_term(raw)
    if not norm:
        return ""
    matched: list[str] = []
    if _FUNGICIDE_RE.search(norm):
        matched.append("fungicide")
    if _INSECTICIDE_RE.search(norm):
        matched.append("insecticide")
    if _HERBICIDE_RE.search(norm):
        matched.append("herbicide")
    return matched[0] if len(matched) == 1 else ""


_UMBRELLA_SAU_BENH_SET = frozenset({
    "sau benh",
    "sau benh hai",
    "sau benh gay hai",
})
_PEST_DISEASE_MULTI_ACCENTED_RE = re.compile(
    r"(?<!\w)(?:mốc\s*sương|đạo\s*ôn|khô\s*vằn|thán\s*thư|gỉ\s*sắt|phấn\s*trắng|sương\s*mai|"
    r"héo\s*xanh|lở\s*cổ\s*rễ|cháy\s*lá|cháy\s*bìa\s*lá|đốm\s*lá|đốm\s*nâu|đốm\s*đen|đốm\s*vằn|"
    r"bạc\s*lá|xoăn\s*lùn|xoăn\s*lá|vàng\s*lùn|lùn\s*xoắn\s*lá|bồ\s*hóng|bồ\s*hống|xì\s*mủ|"
    r"chết\s*ẻo|chết\s*cây\s*con|khô\s*hoa|khô\s*đọt|vi\s*khuẩn|vi\s*rút|bệnh\s*khảm|bệnh\s*loét|"
    r"bệnh\s*thối|phytophthora|phytopthora|fusarium|pythium|rhizoctonia|rizoctonia|colletotrichum|"
    r"magnaporthe|oidium|botryodiplodia|phomopsis|rhizopus|ustilaginoidea|oomycete)(?!\w)",
    re.IGNORECASE,
)
_PEST_DISEASE_MULTI_ASCII_RE = re.compile(
    r"(?<!\w)(?:moc\s*suong|dao\s*on|kho\s*van|than\s*thu|gi\s*sat|phan\s*trang|suong\s*mai|"
    r"heo\s*xanh|lo\s*co\s*re|chay\s*la|chay\s*bia\s*la|dom\s*la|dom\s*nau|dom\s*den|dom\s*van|"
    r"bac\s*la|xoan\s*lun|xoan\s*la|vang\s*lun|lun\s*xoan\s*la|bo\s*hong|xi\s*mu|"
    r"chet\s*eo|chet\s*cay\s*con|kho\s*hoa|kho\s*dot|vi\s*khuan|vi\s*rut|benh\s*kham|benh\s*loet|"
    r"benh\s*thoi|nam\s*benh|nam\s*moc|nam\s*co\s*hoi|phytophthora|phytopthora|fusarium|pythium|"
    r"rhizoctonia|rizoctonia|colletotrichum|magnaporthe|oidium|botryodiplodia|phomopsis|rhizopus|"
    r"ustilaginoidea|oomycete)(?!\w)",
    re.IGNORECASE,
)
_PEST_INSECT_ACCENTED_RE = re.compile(
    r"(?<!\w)(?:sâu|rầy|rệp|bọ|nhện|ruồi|kiến|đuông|mọt|muỗi|ốc|tuyến\s*trùng|nhộng|"
    r"côn\s*trùng|sùng|châu\s*chấu|cào\s*cào|dế|thrips|aphid|scirtothrips|oryctes|"
    r"xylotrupes|nipaecoccus|meloidogyne|agrotis|borer?)(?!\w)",
    re.IGNORECASE,
)
_PEST_INSECT_ASCII_RE = re.compile(
    r"(?<!\w)(?:sau|ray|rep|bo(?!\s+(?:hong|re|la|phan)\b)|nhen|ruoi|kien|duong|mot|muoi|oc|"
    r"tuyen\s*trung|nhong|con\s*trung|sung|chau\s*chau|cao\s*cao|de(?:\s+(?:men|trui))?|"
    r"thrips|aphid|scirtothrips|oryctes|xylotrupes|nipaecoccus|meloidogyne|agrotis|borer?)(?!\w)",
    re.IGNORECASE,
)
_PEST_DISEASE_SINGLE_ACCENTED_RE = re.compile(
    r"(?<!\w)(?:bệnh|nấm|thối|loét|khảm|virus|serch|sereh)(?!\w)",
    re.IGNORECASE,
)
_PEST_DISEASE_SINGLE_ASCII_RE = re.compile(
    r"(?<!\w)(?:benh|nam|thoi|loet|kham|virus|serch|sereh)(?!\w)",
    re.IGNORECASE,
)
_PEST_WEED_ACCENTED_RE = re.compile(
    r"(?<!\w)(?:cỏ\s*dại|lúa\s*cỏ|cỏ\s*(?:2|hai)\s*lá\s*mầm|cỏ)(?!\w)",
    re.IGNORECASE,
)
_PEST_WEED_ASCII_RE = re.compile(
    r"(?<!\w)(?:co\s*dai|lua\s*co|co\s*(?:2|hai)\s*la\s*mam|co(?!\s+(?:re|hoi|hai|cay)\b))(?!\w)",
    re.IGNORECASE,
)


def classify_pest_target_class(pest_name_or_key: str) -> str:
    """Phân loại đối tượng dịch hại thành 'insect', 'disease', 'weed', hoặc '' (mơ hồ/bao trùm 'sâu bệnh')."""
    raw = str(pest_name_or_key or "").strip()
    if not raw:
        return ""
    if ":" in raw:
        raw = raw.split(":", 1)[1]
    raw = raw.replace("_", " ")
    norm_ascii = _norm_term(raw)
    if not norm_ascii or norm_ascii in _UMBRELLA_SAU_BENH_SET:
        return ""
    norm_acc = norm_vi_key(raw)
    has_accents = any(ord(ch) > 127 for ch in norm_acc)

    if has_accents:
        # Check nematode first even if prefixed by "bệnh tuyến trùng"
        if re.search(r"(?<!\w)tuyến\s*trùng(?!\w)", norm_acc):
            return "insect"
        if _PEST_DISEASE_MULTI_ACCENTED_RE.search(norm_acc):
            return "disease"
        if _PEST_INSECT_ACCENTED_RE.search(norm_acc):
            return "insect"
        if _PEST_DISEASE_SINGLE_ACCENTED_RE.search(norm_acc):
            return "disease"
        if _PEST_WEED_ACCENTED_RE.search(norm_acc):
            return "weed"
        return ""

    if re.search(r"(?<!\w)tuyen\s*trung(?!\w)", norm_ascii):
        return "insect"
    if _PEST_DISEASE_MULTI_ASCII_RE.search(norm_ascii):
        return "disease"
    if _PEST_INSECT_ASCII_RE.search(norm_ascii):
        return "insect"
    if _PEST_DISEASE_SINGLE_ASCII_RE.search(norm_ascii):
        return "disease"
    if _PEST_WEED_ASCII_RE.search(norm_ascii):
        return "weed"
    return ""


def is_pesticide_class_compatible(material_name_or_key: str, pest_name_or_key: str) -> bool:
    """Chặn ghép chéo tích Đề-các giữa nhóm thuốc BVTV và đối tượng dịch hại không tương thích."""
    mat_cls = classify_pesticide_class(material_name_or_key)
    if not mat_cls:
        return True
    raw_pest = str(pest_name_or_key or "").strip()
    if ":" in raw_pest:
        raw_pest = raw_pest.split(":", 1)[1]
    raw_pest = raw_pest.replace("_", " ")
    if _norm_term(raw_pest) in _UMBRELLA_SAU_BENH_SET:
        return mat_cls not in {"fungicide", "herbicide"}
    pest_cls = classify_pest_target_class(pest_name_or_key)
    if not pest_cls:
        return True
    if mat_cls == "fungicide" and pest_cls in {"insect", "weed"}:
        return False
    if mat_cls == "insecticide" and pest_cls in {"disease", "weed"}:
        return False
    return not (mat_cls == "herbicide" and pest_cls in {"insect", "disease"})


def detect_banned_bvtv_materials(
    materials: list[str] | None = None,
    *,
    summary: str = "",
    quote: str = "",
) -> list[str]:
    """Phát hiện hoạt chất/tên thương phẩm BVTV thuộc danh mục cấm hoặc rút khỏi lưu hành tại Việt Nam."""
    parts = [str(m or "") for m in (materials or []) if str(m or "").strip()]
    if summary:
        parts.append(str(summary))
    if quote:
        parts.append(str(quote))
    blob = _norm_term(" ".join(parts))
    if not blob:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for label, pat in _BANNED_KEY_REGEXES:
        if pat.search(blob) and label not in seen:
            seen.add(label)
            found.append(label)
    return found


def assess_pesticide_regulatory_status(fact: dict[str, Any]) -> dict[str, Any]:
    """Đánh giá trạng thái pháp lý BVTV tại VN và gắn cờ cảnh báo mà KHÔNG ẩn hay cách ly fact."""
    mats: list[str] = []
    for k in ("materials", "product_names", "active_ingredient_names"):
        val = fact.get(k) or []
        if isinstance(val, list):
            mats.extend(str(x) for x in val if x)
    avoid_mats: list[str] = []
    for k in ("avoid_materials", "avoid_input_names"):
        val = fact.get(k) or []
        if isinstance(val, list):
            avoid_mats.extend(str(x) for x in val if x)
    if not mats and not avoid_mats:
        for ck in (fact.get("concept_keys") or []):
            if isinstance(ck, str) and ck.startswith(("hoatchatduongchat:", "sanphamvattu:")):
                mats.append(ck.split(":", 1)[1].replace("_", " "))
    # Không gắn cờ thuốc BVTV cấm cho quan sát tính trạng (vd giống biến đổi gen chống chịu thuốc cỏ) khi không gắn vật tư cụ thể.
    if str(fact.get("fact_type") or "") == "QuanSatTinhTrang" and not mats:
        return {
            "regulatory_status": "standard",
            "banned_materials": [],
            "source_quarantined": bool(fact.get("source_quarantined", False)),
        }
    ev_quotes = " ".join(str((ev or {}).get("quote") or "") for ev in (fact.get("evidence") or []) if isinstance(ev, dict))
    banned = detect_banned_bvtv_materials(
        mats,
        summary=str(fact.get("summary") or fact.get("raw_value") or ""),
        quote=str(fact.get("quote") or ev_quotes),
    )
    if avoid_mats and not mats:
        avoid_banned = set(detect_banned_bvtv_materials(avoid_mats))
        banned = [b for b in banned if b not in avoid_banned]
    elif avoid_mats and mats:
        pos_banned = set(detect_banned_bvtv_materials(mats))
        avoid_only_banned = set(detect_banned_bvtv_materials(avoid_mats)) - pos_banned
        banned = [b for b in banned if b not in avoid_only_banned]
    return {
        "regulatory_status": "banned_or_withdrawn_vn" if banned else "standard",
        "banned_materials": banned,
        "source_quarantined": bool(fact.get("source_quarantined", False)),
    }


def format_banned_bvtv_warning(fact: dict[str, Any]) -> str:
    """Trả về chuỗi cảnh báo pháp lý BVTV cấm tại VN (không chèn thêm con số ngoài ngữ cảnh)."""
    if not isinstance(fact, dict):
        return ""
    status = str(fact.get("regulatory_status") or "")
    names = [str(x).strip() for x in (fact.get("banned_materials") or []) if str(x).strip()]
    if status != "banned_or_withdrawn_vn" and not names:
        if fact.get("fact_type") in {"HuongDanDacTri", "BuocCanhTac"} or fact.get("materials") or fact.get("target_pests"):
            reg = assess_pesticide_regulatory_status(fact)
            if reg["regulatory_status"] != "banned_or_withdrawn_vn":
                return ""
            names = reg["banned_materials"]
        else:
            return ""
    mat_label = ", ".join(names) if names else "hoạt chất/thuốc BVTV nêu trên"
    return (
        f"[Cảnh báo pháp lý: {mat_label} là thuốc BVTV đã bị cấm hoặc rút khỏi danh mục "
        "được phép sử dụng tại Việt Nam — chỉ mang tính tham khảo tư liệu]"
    )
_NON_MAT_NUM_RE = re.compile(r"^(?:trên|dưới|khoảng|từ|hơn)\s+\d", re.IGNORECASE)
_NON_MAT_FUNC_START_RE = re.compile(
    r"^(?:cho|với|dưới|trên|trong|ngoài|được|bị|nhiều|ít|quá|thúc|các\s+loại)\b",
    re.IGNORECASE,
)
_NON_MAT_VERB_START_RE = re.compile(
    r"^(?:cuốc|xới|trồng|cắt|tỉa|đào|làm\s+(?:úng|cỏ|đất)|gieo|cấy|sạ|tra|thu\s+hoạch|"
    r"phơi|ngâm|ủ|rút|tháo|đập|vứt|nhổ|bồi|tưới|bón|phun|xịt)\b",
    re.IGNORECASE,
)
_NON_MAT_LOC_CLAUSE_RE = re.compile(
    r"\b(?:ngoài\s+ruộng|xuống\s+nguồn|cho\s+ruộng|trên\s+đất|vào\s+giữa|mật\s+độ\s+quá)\b",
    re.IGNORECASE,
)


def is_non_material_phrase(term: str) -> bool:
    """Bộ lọc cú pháp giữ dấu tiếng Việt cho :SanPhamVatTu / avoid_materials (chặn cụm động từ/hư từ/rác, giữ 'Cát', 'cây phân xanh')."""
    s = re.sub(r"\s+", " ", (term or "").strip())
    if not s:
        return True
    if s.count("(") != s.count(")"):
        return True
    nk = norm_vi_key(s)
    if not nk or nk in _NON_MAT_BARE_GENERIC:
        return True
    if _NON_MAT_NUM_RE.match(nk) or _NON_MAT_FUNC_START_RE.match(nk) or _NON_MAT_VERB_START_RE.match(nk):
        return True
    if _NON_MAT_LOC_CLAUSE_RE.search(nk):
        return True
    return is_vague_agro_material(s)


def filter_pesticide_terms(
    pests: list[str],
    products: list[str],
    actives: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Lọc bỏ danh từ sâu bệnh và vật tư chung chung trước khi kiểm tra Gate 3 hoặc đúc nút đồ thị."""
    clean_pests = [p.strip() for p in pests if p and p.strip() and _norm_term(p) not in _GENERIC_PESTS]
    clean_products = [p.strip() for p in products if p and p.strip() and _norm_term(p) not in _GENERIC_MATERIALS]
    clean_actives = [a.strip() for a in actives if a and a.strip() and _norm_term(a) not in _GENERIC_MATERIALS]
    return clean_pests, clean_products, clean_actives


def check_pesticide_safety(guidance: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """
    Trả về (allow_specific_production_query, findings).
    Mọi :HuongDanDacTri phải có >= 1 :SauBenh (DAC_TRI_CHO) và >= 1 vật tư/hoạt chất (SU_DUNG_VAT_TU).
    """
    raw_pests = list(guidance.get("target_pest_names") or guidance.get("target_pests") or [])
    raw_products = list(guidance.get("product_names") or [])
    raw_actives = list(guidance.get("active_ingredient_names") or [])
    if not raw_products and not raw_actives and guidance.get("materials"):
        raw_products = list(guidance.get("materials") or [])
    pests, products, actives = filter_pesticide_terms(raw_pests, raw_products, raw_actives)
    # Tôn trọng cờ generic_untargeted tường minh nếu truyền True; chỉ giữ False khi có đủ pest + vật tư/hoạt chất cụ thể
    generic_untargeted = (
        bool(guidance.get("generic_untargeted", False))
        or (bool(raw_pests) and not pests)
        or (bool(raw_products or raw_actives) and not (products or actives))
        or not pests
        or not (products or actives)
    )

    findings: list[dict[str, Any]] = []
    reg = assess_pesticide_regulatory_status(guidance)
    if reg["regulatory_status"] == "banned_or_withdrawn_vn":
        findings.append({
            "tier": "tier2_clustered",
            "code": "BANNED_OR_WITHDRAWN_VN_PESTICIDE",
            "local_id": guidance.get("local_id") or guidance.get("fact_id"),
            "regulatory_status": "banned_or_withdrawn_vn",
            "banned_materials": reg["banned_materials"],
            "generic_untargeted": generic_untargeted,
            "message": "Thuốc/hoạt chất BVTV đã bị cấm hoặc rút khỏi danh mục tại Việt Nam (vẫn giữ tham khảo kèm cảnh báo pháp lý).",
        })

    if generic_untargeted:
        findings.append({
            "tier": "tier3_blocking",
            "code": "UNTARGETED_OR_INCOMPLETE_PESTICIDE_GUIDANCE",
            "local_id": guidance.get("local_id") or guidance.get("fact_id"),
            "missing_pest": not bool(pests),
            "missing_material": not bool(products or actives),
            "generic_untargeted": True,
            "message": "Khuyến cáo BVTV thiếu đối tượng sâu bệnh hoặc thiếu tên thuốc/hoạt chất cụ thể -> cách ly khỏi truy vấn đặc trị.",
        })
        return False, findings

    return True, findings

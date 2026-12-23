"""WikiCrop-KG v6.0 — EDC Canonicalization, composite trait buckets, and bio/chem guards (F-73, F-78)."""

from __future__ import annotations

import copy
import re
import unicodedata
from typing import Any

from wikicrop_kg.canonicalize.taxonomy_guard import (
    is_infraspecific_taxon,
    normalize_hybrid_spacing,
    normalize_taxon_abbreviation,
    strip_taxon_author,
)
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
    "CayTrong": re.compile(r"^(?:cây|loài)\s+", re.IGNORECASE),
    "GiongCay": re.compile(r"^(?:giống\s+(?:cây\s+)?|cây\s+)", re.IGNORECASE),
    "SauBenh": re.compile(r"^(?:bệnh|con|loài|sâu hại)\s+", re.IGNORECASE),
    "DiaDanh": re.compile(r"^(?:tỉnh|thành phố|vùng|huyện)\s+", re.IGNORECASE),
    "GiaiDoanSinhTruong": re.compile(r"^(?:giai đoạn|thời kỳ|thời điểm|lúc|khi)\s+", re.IGNORECASE),
    "PhanLoaiSinhHoc": re.compile(r"^(?:giới|ngành|lớp|bộ|họ|chi|loài)\s+", re.IGNORECASE),
}
_TAXON_SUFFIX_RE = re.compile(r"\s*\((?:giới|ngành|lớp|bộ|họ|chi|loài)\)\s*$", re.IGNORECASE)
_TAXON_SYNONYM_MAP: dict[str, str] = {
    "ho dau": "Fabaceae",
    "ho chuoi": "Musaceae",
    "ho bim bim": "Convolvulaceae",
    "chi chuoi": "Musa",
    "gramineae": "Poaceae",
    "papilionoideae": "Faboideae",
    "triticum sp": "Triticum",
    "triticosecale wittmack": "× Triticosecale",
}
_CONFIRMED_HYBRID_SPECIES: frozenset[str] = frozenset({
    "citrus sinensis",
    "mentha piperita",
    "musa paradisiaca",
})
_ANIMALIA_TAXA_KEYS: frozenset[str] = frozenset({
    "lepidoptera",
    "pyralidae",
    "gracillariidae",
    "coleoptera",
    "hemiptera",
    "homoptera",
    "diptera",
    "thysanoptera",
    "insecta",
    "animalia",
})
_TAXON_WRONG_RANK_ORDER_ALIAS_RE = re.compile(r"(?:^bộ\s+|\(bộ\)$)", re.IGNORECASE)
_VARIETY_CODE_RE = re.compile(r"\b([A-Za-z]{1,8}[-.]?\d{1,5}[A-Za-z0-9-]*)\b")
_CODE_HYPHEN_RE = re.compile(r"(?<=[a-z])-(?=\d)|(?<=\d)-(?=[a-z0-9])")
_CULTIVAR_PREFIX_SPACE_RE = re.compile(
    r"\b(om|ir|agpps|hl|dx|đx|gl|td|tđ|vn|roc|v|l|ds|dk|nk|cp|dt|d|mt|st|ml|lh|kps|ab|ck|jasmine)\s+(?=\d)",
    re.IGNORECASE,
)
_IGNORE_ORPHAN_CODES: frozenset[str] = frozenset({"f1", "f2", "f3", "p1", "p2", "v1", "v2", "r1", "r2"})

# Canonical 13 WikiCrop Main_Page crop groups
CANONICAL_13_NHOM_CAY: dict[str, str] = {
    "ngu_coc": "Ngũ cốc",
    "cay_ho_dau": "Cây họ Đậu",
    "cay_cu": "Cây củ",
    "cay_dau_an": "Cây dầu ăn",
    "cay_an_qua_nhiet_doi": "Cây ăn quả nhiệt đới",
    "cay_lay_soi": "Cây lấy sợi",
    "cay_cong_nghiep_duong": "Cây công nghiệp đường",
    "cay_huong_lieu": "Cây hương liệu",
    "cay_kich_thich": "Cây kích thích",
    "cay_gia_vi": "Cây gia vị",
    "cay_thuc_an_chan_nuoi": "Cây thức ăn chăn nuôi",
    "rau_mau": "Rau màu",
    "cay_duoc_lieu": "Cây dược liệu",
}

_DEMOTED_NHOM_CAY_KEYS: frozenset[str] = frozenset({
    "cai_dau",
    "dau_nanh_rau",
    "edamame",
    "lua_trong",
    "lua_hoang",
    "cay_chan_gio",
    "hoa_kieng",
    "cay_ho_hoa_thao",
    "cay_phan_xanh",
    "cay_vu_dong",
    "ho_bau_bi",
    "co_lam_thuc_an_cho_gia_suc",
    "cay_co_mui",
    "gia_ngu_coc",
    "ngu_coc_nho_hat",
    "hoa_mau",
    "cay_ngan_ngay",
    "cay_hoa_mau_ngan_ngay",
    "cay_cong_nghiep",
    "cay_cong_nghiep_dai_ngay",
    "cay_cong_nghiep_ngan_ngay",
    "cay_cong_nghiep_cay_hat",
    "cay_an_qua",
    "cay_an_qua_cay_cong_nghiep",
    "cay_luong_thuc",
    "cay_luong_thuc_cay_cu",
    "cay_lay_duong",
    "cac_loai_ke",
    "cay_dau_khong_an_duoc",
})

_GENERIC_PHAN_NHOM_GIONG_KEYS: frozenset[str] = frozenset({
    "giong_ngan_ngay",
    "ngan_ngay",
    "robusta",
    "lai_tao",
    "chin_muon",
    "chin_som",
    "trung_ngay",
    "dai_ngay",
    "nhom_giong_chin_muon",
    "giong_dai_ngay",
    "giong_trung_dai_ngay",
    "trung_dai_ngay",
})

# Deterministic entity reclassifications: entity_key -> (new_label, optional_new_ten, optional_rank)
_ENTITY_RECLASSIFY_MAP: dict[str, tuple[str, str | None, str | None]] = {
    "caytrong:sau_rieng_ruot_do": ("GiongCay", None, None),
    "giongcay:mit_to_nu": ("CayTrong", None, None),
    "giongcay:chuse_edamame": ("PhanNhomGiong", None, None),
    "caytrong:coix": ("PhanLoaiSinhHoc", "Coix", "chi"),
    "caytrong:elyonurus": ("PhanLoaiSinhHoc", "Elyonurus", "chi"),
    "caytrong:brassica_napus": ("PhanLoaiSinhHoc", "Brassica napus", "loai"),
    "caytrong:b_rapa": ("PhanLoaiSinhHoc", "Brassica rapa", "loai"),
    "caytrong:brassica_rapa": ("PhanLoaiSinhHoc", "Brassica rapa", "loai"),
    "caytrong:brassica_carinata": ("PhanLoaiSinhHoc", "Brassica carinata", "loai"),
    "phanloaisinhhoc:nuna": ("PhanNhomGiong", "Nuña", None),
    "sanphamvattu:benomyl": ("HoatChatDuongChat", None, None),
    "dieukienmoitruong:benh_xoan_lun": ("SauBenh", None, None),
    "dieukienmoitruong:benh_vi_rut_kham": ("SauBenh", None, None),
    "dieukienmoitruong:vi_rut_cuon_la": ("SauBenh", None, None),
    "dieukienmoitruong:benh_do_vi_khuan": ("SauBenh", None, None),
}

_NON_MATERIAL_AVOID_GARBAGE_EXACT: frozenset[str] = frozenset({
    "bao phân",
    "bón thừa đạm",
    "bùn phèn",
    "bùn tươi",
    "chồi ngọn",
    "đạm lai rai",
    "đất cứng đáy mương",
    "đất phèn ở tầng sâu",
    "dây bị sâu bệnh",
    "dây dập nát",
    "dây già",
    "dây gốc",
    "dây non",
    "giống lúa mẫn cảm với bệnh",
    "hạt giống bị lép",
    "hạt giống đã hết thời gian ngủ",
    "hạt giống kém chất lượng",
    "hạt giống ở những ruộng bị bệnh",
    "hạt giống ở ruộng bị bệnh",
    "hạt giống sau khi cấp xác nhận 1",
    "hạt thương phẩm",
    "móc",
    "nước không đạt quy chuẩn",
    "nước quá lạnh",
    "nước quá nóng",
    "phấn lạ",
    "quả lê",
    "sân gạch",
    "tầng phèn",
    "tầng sét",
    "thừa đạm",
    "tủ lạnh",
    "xi măng",
})
_NON_MATERIAL_AVOID_GARBAGE_RE = re.compile(
    r"^(?:chuối con ở vườn bị bệnh|củ thối|dây (?:bị sâu bệnh|dập nát|già|gốc|non)|"
    r"hạt giống (?:bị lép|kém chất lượng|ở (?:những )?ruộng bị bệnh|đã hết thời gian ngủ|sau khi cấp)|"
    r"nước quá (?:nóng|lạnh)|nước không đạt quy chuẩn|bón thừa đạm|thừa đạm|đạm lai rai|"
    r"đất cứng đáy mương|đất phèn ở tầng sâu|tầng (?:phèn|sét)|sân gạch|xi măng|tủ lạnh|"
    r"bao phân|phấn lạ|quả lê|móc|chồi ngọn|giống lúa mẫn cảm)",
    re.IGNORECASE,
)

# Academic title stripping for TacGiaDonVi
_ACADEMIC_TITLE_PREFIX_RE = re.compile(
    r"^(?:(?:GS|PGS|VS|TSKH|TS|ThS|KS|Ông|Bà)\.?\s*)+",
    re.IGNORECASE,
)
_INSTITUTE_SYNONYM_MAP: dict[str, str] = {
    "vien lua dbscl": "Viện Lúa Đồng Bằng Sông Cửu Long",
    "vien lua dbcl": "Viện Lúa Đồng Bằng Sông Cửu Long",
    "vien lua dong bang song cuu long": "Viện Lúa Đồng Bằng Sông Cửu Long",
    "irri": "Viện Nghiên cứu Lúa Quốc tế (IRRI)",
    "vien nghien cuu lua quoc te (irri)": "Viện Nghiên cứu Lúa Quốc tế (IRRI)",
    "vien cay luong thuc va ctp": "Viện Cây lương thực và Cây thực phẩm",
    "vien cay luong thuc & ctp": "Viện Cây lương thực và Cây thực phẩm",
    "vien cay luong thuc va cay thuc pham": "Viện Cây lương thực và Cây thực phẩm",
    "vien cay luong thuc & cay thuc pham": "Viện Cây lương thực và Cây thực phẩm",
    "vien khoa hoc ky thuat nong nghiep mien nam - ias": "Viện Khoa học Kỹ thuật Nông nghiệp Miền Nam",
    "vien khoa hoc ky thuat nong nghiep mien nam": "Viện Khoa học Kỹ thuật Nông nghiệp Miền Nam",
    "ias": "Viện Khoa học Kỹ thuật Nông nghiệp Miền Nam",
    "trung tam nghien cuu dau do": "Trung tâm Nghiên cứu và Phát triển Đậu đỗ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nghien cuu va thuc nghiem dau do": "Trung tâm Nghiên cứu và Phát triển Đậu đỗ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nghien cuu va phat trien dau do": "Trung tâm Nghiên cứu và Phát triển Đậu đỗ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nctn dau do vien cay luong thuc va cay thuc pham": "Trung tâm Nghiên cứu và Phát triển Đậu đỗ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nghien cuu phat trien dau do vien cay luong thuc ctp": "Trung tâm Nghiên cứu và Phát triển Đậu đỗ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nghien cuu phat trien dau do vien cay luong thuc cay thuc pham": "Trung tâm Nghiên cứu và Phát triển Đậu đỗ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nghien cuu phat trien dau do vien cay luong thuc va cay thuc pham": "Trung tâm Nghiên cứu và Phát triển Đậu đỗ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nghien cuu va phat trien dau do vien cay luong thuc va cay thuc pham": "Trung tâm Nghiên cứu và Phát triển Đậu đỗ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nghien cuu va phat trien cay co cu": "Trung tâm Nghiên cứu và Phát triển Cây có củ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nghien cuu va phat trien cay co cu vien cay luong thuc va cay thuc pham": "Trung tâm Nghiên cứu và Phát triển Cây có củ - Viện Cây lương thực và Cây thực phẩm",
    "trung tam nghien cuu va phat trien cay co cu thuoc vien cay luong thuc va cay thuc pham": "Trung tâm Nghiên cứu và Phát triển Cây có củ - Viện Cây lương thực và Cây thực phẩm",
    "bo nong nghiep": "Bộ Nông nghiệp và Phát triển nông thôn",
    "bo nn&ptnt": "Bộ Nông nghiệp và Phát triển nông thôn",
    "bo nn ptnt": "Bộ Nông nghiệp và Phát triển nông thôn",
    "bo nong nghiep & ptnt": "Bộ Nông nghiệp và Phát triển nông thôn",
    "bo nong nghiep va ptnt": "Bộ Nông nghiệp và Phát triển nông thôn",
    "bo nong nghiep va phat trien nong thon": "Bộ Nông nghiệp và Phát triển nông thôn",
    "bo nong nghiep va phat trien nong thon viet nam": "Bộ Nông nghiệp và Phát triển nông thôn",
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

# Accent-preserving synonym map for CayTrong (NEVER use stripped-ASCII keys here: Dừa != Dứa, Tràm != Trâm).
_CROP_SYNONYM_MAP_ORTHO: dict[str, str] = {
    "đậu phộng": "Lạc",
    "đậu phụng": "Lạc",
    "bắp": "Ngô",
    "bông vải": "Bông",
    "lúa nước": "Lúa",
    "lúa trồng": "Lúa",
    "lúa gạo": "Lúa",
    "đậu nành": "Đậu tương",
    "b. rapa": "Brassica rapa",
    "b. juncea": "Cải mù tạt Ấn Độ",
    "mù tạt ấn độ": "Cải mù tạt Ấn Độ",
    "mù tạt nâu": "Cải mù tạt Ấn Độ",
    "mè / vừng": "Mè",
    "vừng": "Mè",
    "mè": "Mè",
    "lục lạc sợi / sunhemp": "Lục lạc sợi",
    "khóm": "Dứa",
    "dứa": "Dứa",
    "đay quả tròn": "Đay",
    "cao lương": "Lúa miến",
    "đậu phộng bambara": "Đậu Bambara",
    "đậu bambara": "Đậu Bambara",
    "hướng dương thường": "Hướng dương",
}

_GIONG_CAY_SYNONYM_MAP_ORTHO: dict[str, str] = {
    "chuối tạ quạ": "Chuối tá quạ",
    "mit viên linh": "Mít Viên Linh",
    "dừa dừa": "Dừa dứa",
    "bắp tím": "Ngô tím",
    "mè đen": "Vừng đen",
    "vừng đen": "Vừng đen",
    "khao dawk mali": "Khao Dawk Mali",
    "khaodaw mali": "Khao Dawk Mali",
    "wase edamame (số 9)": "Wase edamame mẫu số 9",
    "wase edamame số 9": "Wase edamame mẫu số 9",
    "giống lúa gia lộc 25 (tđ25)": "Lúa GL25 (TĐ25)",
    "lúa gl25 (tđ25)": "Lúa GL25 (TĐ25)",
    "nếp ag": "Lúa CK92",
    "lúa ck92": "Lúa CK92",
    "mía f156 (f141 x cp34-79)": "Mía F156",
    "mía roc10 (roc5 x f152)": "Mía ROC10",
    "ngô lai đơn f1 biến đổi gen nk66 bt gt": "Ngô lai đơn F1 biến đổi gen NK66 Bt/GT",
    "ngô lai đơn f1 biến đổi gen nk66 bt/gt": "Ngô lai đơn F1 biến đổi gen NK66 Bt/GT",
}

_NHOM_CAY_SYNONYM_MAP: dict[str, str] = {
    "cay an trai": "Cây ăn quả nhiệt đới",
    "cay an qua": "Cây ăn quả nhiệt đới",
    "cay an qua nhiet doi": "Cây ăn quả nhiệt đới",
    "cay an qua/cay cong nghiep": "Cây ăn quả nhiệt đới",
    "cay co mui": "Cây ăn quả nhiệt đới",
    "cay cu": "Cây củ",
    "cay lay cu": "Cây củ",
    "cay luong thuc / cay cu": "Cây củ",
    "cay ngu coc": "Ngũ cốc",
    "ngu coc": "Ngũ cốc",
    "cac loai ke": "Ngũ cốc",
    "gia ngu coc": "Ngũ cốc",
    "ngu coc nho hat": "Ngũ cốc",
    "ho bau bi": "Rau màu",
    "hoa mau": "Rau màu",
    "rau mau": "Rau màu",
    "nhom cai dau": "Cây dầu ăn",
    "cai dau": "Cây dầu ăn",
    "cay dau an": "Cây dầu ăn",
    "dau do": "Cây họ Đậu",
    "cay ho dau": "Cây họ Đậu",
    "dau nanh rau": "Cây họ Đậu",
    "edamame": "Cây họ Đậu",
    "cay lay duong": "Cây công nghiệp đường",
    "cay cong nghiep duong": "Cây công nghiệp đường",
    "co lam thuc an cho gia suc": "Cây thức ăn chăn nuôi",
    "cay thuc an chan nuoi": "Cây thức ăn chăn nuôi",
    "cay lay soi": "Cây lấy sợi",
    "cay huong lieu": "Cây hương liệu",
    "cay kich thich": "Cây kích thích",
    "cay gia vi": "Cây gia vị",
    "cay duoc lieu": "Cây dược liệu",
}

_DIA_DANH_SYNONYM_MAP: dict[str, str] = {
    "mexico": "Mexico",
    "bac trung bo": "Bắc Trung Bộ",
    "thua thien hue": "Thừa Thiên Huế",
    "ba ria vung tau": "Bà Rịa - Vũng Tàu",
    "dien chau nghe an": "Diễn Châu, Nghệ An",
    "an mien": "Ấn-Miến",
    "trung du mien nui phia bac": "Trung du miền núi phía Bắc",
    "trung du va mien nui phia bac": "Trung du miền núi phía Bắc",
}

_OCR_TEMP_SCRUB_MAP_RE = re.compile(r"\b(11|12|15|33|35)0\s*°?\s*[Cc]\b")
_OCR_TEMP_CTX_RE = re.compile(
    r"((?:thấp hơn|dưới|<|trữ lạnh|nhiệt độ|nắng nóng kéo dài trên|đất\s+\d+\s*[-–])\s*\(?\s*)(1[0-9]|2[0-9]|3[0-9]|4[0-5])0\s*C\b",
    re.IGNORECASE,
)

_CHEM_TYPO_CANON_MAP: dict[str, str] = {
    "carbendazym": "Carbendazim",
    "carbendazim": "Carbendazim",
    "matalaxyl": "Metalaxyl",
    "metalaxyl": "Metalaxyl",
    "mancozed": "Mancozeb",
    "mancozep": "Mancozeb",
    "mancozeb": "Mancozeb",
    "thiamethoxan": "Thiamethoxam",
    "thiamethoxam": "Thiamethoxam",
    "difenconazole": "Difenoconazole",
    "difenoconazole": "Difenoconazole",
    "clothianidine": "Clothianidin",
    "clothianidin": "Clothianidin",
    "lamda-cypermethrin": "Lambda-Cypermethrin",
    "lamda cypermethrin": "Lambda-Cypermethrin",
    "lambda-cypermethrin": "Lambda-Cypermethrin",
    "lambda cypermethrin": "Lambda-Cypermethrin",
    "p2o": "P2O5",
    "p_2o_5": "P2O5",
    "p205": "P2O5",
    "p2o5": "P2O5",
    "k_2o": "K2O",
    "k20": "K2O",
    "k2o": "K2O",
    "magie": "Magiê",
    "boocdo": "Boóc-đô",
    "booc-do": "Boóc-đô",
    "booc do": "Boóc-đô",
    "pegaus": "Pegasus",
    "pegrasus": "Pegasus",
    "pegadsus": "Pegasus",
    "pegasus": "Pegasus",
    "ridomin": "Ridomil",
    "rhidomil": "Ridomil",
    "rhidomin": "Ridomil",
    "ridomil": "Ridomil",
    "amistatop": "Amistar Top",
    "amistar top": "Amistar Top",
    "tillsuper": "Tilt Super",
    "tilt super": "Tilt Super",
    "virtaco": "Virtako",
    "virtako": "Virtako",
    "shepar": "Sherpa",
    "slrespa": "Sherpa",
    "sherpa": "Sherpa",
    "treebon": "Trebon",
    "trebon": "Trebon",
    "benlat": "Benlate",
    "benlate": "Benlate",
    "cruzate": "Curzate",
    "curzate": "Curzate",
    "sumidicin": "Sumicidin",
    "symi sidin": "Sumicidin",
    "sumicidin": "Sumicidin",
    "o fatox": "Ofatox",
    "owfatox": "Ofatox",
    "ofatox": "Ofatox",
    "topxin-m": "Topsin M",
    "topxin m": "Topsin M",
    "topsin m": "Topsin M",
    "alitte": "Aliette",
    "alliette": "Aliette",
    "aliette": "Aliette",
    "fastas": "Fastac",
    "fortac": "Fastac",
    "fastac": "Fastac",
    "zinep": "Zineb",
    "zinhep": "Zineb",
    "zineb": "Zineb",
    "clorophos": "Trichlorfon",
    "trichlorfon": "Trichlorfon",
    "solanin": "Solanine",
    "solanine": "Solanine",
    "saponin": "Saponin",
    "saponins": "Saponin",
    "tanin": "Tannin",
    "tannin": "Tannin",
    "lycopen": "Lycopene",
    "lycopin": "Lycopene",
    "lycopene": "Lycopene",
    "caroten": "Carotene",
    "carotene": "Carotene",
}

_FORMULATION_SUFFIX_RE = re.compile(r"\d\s*(?:ec|sc|wp|wg|sl|sg|wdg|sp|od|ew|fs|gr)\b", re.IGNORECASE)

_NON_PLANT_TAXON_TOKENS: frozenset[str] = frozenset({
    "fungi", "animalia", "insecta", "bacteria", "oomycota", "oomycetes",
    "ascomycota", "basidiomycota", "arthropoda", "nematoda", "viruses", "virus",
    "protozoa", "chromista", "mollusca", "gastropoda", "arachnida", "acari",
    "lepidoptera", "coleoptera", "hemiptera", "homoptera", "diptera", "thysanoptera",
    "nấm", "vi khuẩn", "côn trùng", "động vật", "tuyến trùng", "nhện",
})

# Hard blocklist ported from v6.5.11 P0/P1/P2 audits (unordered pairs by lowercase stripped text or key suffix)
_RAW_DO_NOT_MERGE_PAIRS: tuple[tuple[str, str], ...] = (
    ("dona", "chom_chom_dona"),
    ("bong_vai_l18", "lac_l18"),
    ("dau_tuong_dt2008", "dau_tuong_dt2008db"),
    ("dua_xiem_luc", "dua_xiem_lun"),
    ("bac_ha_a", "bac_ha_au"),
    ("cam_ba_la", "cam"),
    ("cam_chum", "cam"),
    ("dua_nuoc", "dua"),
    ("barnyard_millet", "japanese_barnyard_millet"),
    ("day", "day_qua_dai"),
    ("lua_nep_phu_tan", "lua_ck92"),
    ("nep_phu_tan", "nep_ag"),
    ("nep_phu_tan", "lua_ck92"),
    ("hldn_29", "omdn_29"),
    ("om49006", "lua_om4900"),
    ("mit_thai", "mit_thai_sieu_som"),
    ("lua_mi_compact", "lua_mi_cung"),
    ("lua_mi_compact", "lua_mi_spelt"),
    ("lua_mi_compact", "lua_mi_thong_thuong"),
    ("lua_mi_cung", "lua_mi_spelt"),
    ("lua_mi_cung", "lua_mi_thong_thuong"),
    ("lua_mi_spelt", "lua_mi_thong_thuong"),
    ("einkorn", "emmer"),
    ("einkorn", "khorasan"),
    ("mtd178", "mtd_176"),
    ("lua_om8928", "om8927"),
    ("vn01_2", "vn02_2"),
    ("vn01_2", "vn01_4"),
    ("vn02_2", "vn01_4"),
    ("rht1", "rht2"),
    ("karate 2.5ec", "karate 25ec"),
    ("dipel 3.2wp", "dipel 32 wp"),
    ("bulldock 2,5ec", "bulldock 25 ec"),
    ("than ho", "thanh go"),
    ("thần hổ", "thanh gỗ"),
    ("axit linoleic", "axit linolenic"),
    ("linoleic", "linolenic"),
    ("pufa", "mufa"),
    ("vĩnh phúc", "vĩnh phú"),
    ("tiền giang", "tiền giang cũ"),
    ("đơn dương", "đông dương"),
    ("hậu giang", "hà giang"),
    ("trung á", "trung âu"),
    ("phú thọ", "phúc thọ"),
    ("bình thuận", "ninh thuận"),
    ("yên quang", "tuyên quang"),
    ("tiền giang", "kiên giang"),
    ("tây nguyên", "thái nguyên"),
    ("thái lan", "hà lan"),
    ("đông nam á", "đông nam bộ"),
    ("đồng bằng sông cửu long", "đồng bằng sông hồng"),
    ("an giang", "hà giang"),
    ("sâu đục trái", "sâu đục vỏ trái"),
    ("vi rút y", "vi rút"),
    ("vi rút x", "vi rút"),
    ("vi rút s", "vi rút"),
    ("vi rút m", "vi rút"),
    ("brassicaceae", "brassiceae"),
    ("crotalaria", "crotalarieae"),
    ("brassica", "brassiceae"),
    ("eleusine coracana subsp. africana", "eleusine coracana subsp. coracana"),
    ("dừa", "dứa"),
    ("tràm", "trâm"),
    ("bọ dưa", "bọ dừa"),
    ("bọ ve", "bọ vẽ"),
)


def _strip_key_prefix(key: str) -> str:
    k = str(key or "").strip().lower()
    return k.split(":", 1)[1] if ":" in k else k


DO_NOT_MERGE_BLOCKLIST: frozenset[frozenset[str]] = frozenset(
    frozenset((_strip_key_prefix(a), _strip_key_prefix(b))) for a, b in _RAW_DO_NOT_MERGE_PAIRS
)


def _is_blocked_pair(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ka = _strip_key_prefix(str(a.get("entity_key") or ""))
    kb = _strip_key_prefix(str(b.get("entity_key") or ""))
    ta = str(a.get("ten") or "").strip().lower()
    tb = str(b.get("ten") or "").strip().lower()
    for pa, pb in ((ka, kb), (ta, tb)):
        if pa and pb and frozenset((pa, pb)) in DO_NOT_MERGE_BLOCKLIST:
            return True
    return False


_SAFE_SPELLING_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("ròi đục", "giòi đục"),
    ("dòi đục", "giòi đục"),
    ("rỉ sắt", "gỉ sắt"),
    ("vi rút", "virus"),
    ("prôtein", "protein"),
)

_GENERIC_SINGLE_ALIASES: frozenset[str] = frozenset({
    "lúa", "lua", "cây", "cay", "bệnh", "benh", "sâu", "sau", "giống", "giong",
    "hạt", "hat", "quả", "qua", "lá", "la", "trắng", "trang", "đen", "den",
    "đỏ", "do", "xanh", "vàng", "vang", "thơm", "thom", "cao", "thấp", "thap",
    "lùn", "lun", "nếp", "nep", "tẻ", "te", "nấm", "nam", "rầy", "ray",
})

_CULTIVAR_WRONG_TYPE_ALIAS_RE = re.compile(
    r"^(?:gạo|trà|bột|nước|bánh|kẹo|mứt|dầu|rượu|tinh bột)\s+",
    re.IGNORECASE,
)

_KNOWN_CORRUPT_ALIAS_SUBSTRS: tuple[str, ...] = (
    "trà thơm sóc trăng",
    "bình st25",
)

_PHYSIO_SYMPTOMS_AS_PEST: frozenset[str] = frozenset({
    "nứt trái", "rụng trái non", "rụng quả non",
})


_POISONED_INSECT_ALIAS_RE = re.compile(
    r"(?:^|\b)(?:sâu hại|sâu ăn|sâu đục|sâu cuốn|bọ\s+|rầy\s+|rệp\s+|nhện\s+)",
    re.IGNORECASE,
)


def _clean_entity_aliases(
    label: str,
    canonical_ten: str,
    raw_aliases: list[str],
    entity_key: str = "",
) -> list[str]:
    """Lọc bỏ alias rác, trùng tên chuẩn, từ đơn chung, câu dài và cụm sai loại/dịch lỗi."""
    ten_n = norm_vi_key(canonical_ten)
    ek_suffix = _strip_key_prefix(entity_key)
    out: list[str] = []
    seen: set[str] = {ten_n}
    for raw in raw_aliases:
        s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(raw or ""))).strip()
        if not s:
            continue
        nk = norm_vi_key(s)
        if not nk or nk in seen:
            continue
        s_low = s.lower()
        if any(bad in s_low for bad in _KNOWN_CORRUPT_ALIAS_SUBSTRS):
            continue
        # Track B alias poisoning blockers
        if ek_suffix == "benh_la" and _POISONED_INSECT_ALIAS_RE.search(s_low):
            continue
        if ek_suffix == "sau_xam" and nk == "sâu đục quả và hạt":
            continue
        if ek_suffix == "lua_mi_marquis" and nk == "lúa marquis":
            continue
        if ek_suffix == "dona" and nk == "monthong":
            continue
        if label == "PhanLoaiSinhHoc" and ek_suffix == "poaceae" and _TAXON_WRONG_RANK_ORDER_ALIAS_RE.search(s_low):
            continue
        if label != "TacGiaDonVi" and (len(s) > 65 or len(s.split()) > 10):
            continue
        is_code = any(ch.isdigit() for ch in s) and len(s) >= 2
        if len(s) <= 2 and not is_code and label not in {"HoatChatDuongChat", "PhanNhomGiong"}:
            continue
        if label in {"CayTrong", "GiongCay", "SauBenh"} and " " not in nk and nk in _GENERIC_SINGLE_ALIASES:
            continue
        if label == "GiongCay" and _CULTIVAR_WRONG_TYPE_ALIAS_RE.match(s):
            continue
        seen.add(nk)
        out.append(s)
    return out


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
    for src, dst in _SAFE_SPELLING_REPLACEMENTS:
        s = s.replace(src, dst)
    s = re.sub(r"\bp205\b", "p2o5", s, flags=re.IGNORECASE)
    s = re.sub(r"\bk20\b", "k2o", s, flags=re.IGNORECASE)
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


_CHEM_PAREN_SYM_RE = re.compile(r"\s*\(\s*(?:n|p|k|ca|mg|s|fe|zn|cu|b|mn|si|mo|naa)\s*\)\s*$", re.IGNORECASE)
_CHEM_ALIAS_CANON: dict[str, str] = {
    "napthalen acetic acid (naa)": "naa",
    "naphthalene acetic acid (naa)": "naa",
}


def _normalize_trait_ortho(text: str) -> str:
    """Normalize TinhTrang lexical/diacritic synonyms while keeping other labels strictly tone-sensitive."""
    s = _norm_ortho(_canonical_trait_head(text))
    s = s.replace("tỉ lệ", "tỷ lệ")
    s = s.replace("ẩm độ", "độ ẩm")
    s = re.sub(r"\bhình dáng\b", "hình dạng", s)
    s = re.sub(r"\bdáng\b", "dạng", s)
    s = re.sub(r"\btrái\b", "quả", s)
    return re.sub(r"\s+", " ", s).strip()


def _normalize_growth_stage_ortho(text: str) -> str:
    s = _norm_ortho(text)
    s = re.sub(r"^cây\s+", "", s).strip()
    s = s.replace("trổ", "trỗ").replace("½", "1/2")
    s = re.sub(r"\s*[–—-]\s*", "-", s)
    return re.sub(r"\s+", " ", s).strip()


def _scrub_ocr_temp_text(text: str) -> str:
    """Fix obvious OCR dropped-degree temperatures (e.g. 110C -> 11°C, 350C -> 35°C) on env descriptions."""
    s = str(text or "")
    s = _OCR_TEMP_SCRUB_MAP_RE.sub(r"\1°C", s)
    s = _OCR_TEMP_CTX_RE.sub(r"\1\2°C", s)
    return s


def _strip_academic_title(text: str) -> str:
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text or ""))).strip()
    s = _ACADEMIC_TITLE_PREFIX_RE.sub("", s).strip()
    return s.lstrip(".,;:- ").strip()


def _normalize_author_org_key(name: str) -> str:
    stripped = _strip_academic_title(name)
    asc = _norm_ascii(stripped)
    asc_punct = re.sub(r"\s*[–—,\-]+\s*", " ", asc)
    asc_punct = re.sub(r"\s+", " ", asc_punct).strip()
    if asc in _INSTITUTE_SYNONYM_MAP:
        return _norm_ortho(_INSTITUTE_SYNONYM_MAP[asc])
    if asc_punct in _INSTITUTE_SYNONYM_MAP:
        return _norm_ortho(_INSTITUTE_SYNONYM_MAP[asc_punct])
    return _norm_ortho(stripped)


def _normalize_diadanh_key(name: str) -> str:
    s = _norm_ortho(name)
    s = re.sub(r",\s*việt\s+nam$", "", s).strip()
    asc = _norm_ascii(s)
    asc = re.sub(r"\s*[–—,\-&]+\s*", " ", asc)
    asc = re.sub(r"\s+", " ", asc).strip()
    if asc in _DIA_DANH_SYNONYM_MAP:
        return _norm_ortho(_DIA_DANH_SYNONYM_MAP[asc])
    s = re.sub(r"\s*[–—]\s*", "-", s)
    return re.sub(r"\s+", " ", s).strip()


def _normalize_giongcay_key(name: str) -> str:
    clean = _GENERIC_PREFIX_RE["GiongCay"].sub("", str(name or "")).strip()
    norm = _norm_ortho(clean)
    if norm in _GIONG_CAY_SYNONYM_MAP_ORTHO:
        norm = _norm_ortho(_GIONG_CAY_SYNONYM_MAP_ORTHO[norm])
    norm = _CULTIVAR_PREFIX_SPACE_RE.sub(r"\1", norm)
    norm = _CODE_HYPHEN_RE.sub("", norm)
    norm = re.sub(r"\bir64\s+saltol\b", "ir64saltol", norm)
    norm = re.sub(r"\b([a-z0-9]+)\s*/\s*([a-z0-9]+)\b", r"\1 \2", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _normalize_chem_display_and_key(name: str) -> str:
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(name or ""))).strip()
    s = s.translate(_SUBSCRIPT_MAP)
    # Normalize decimal comma in pesticide formulation strength: "2,5EC" -> "2.5EC"
    s = re.sub(
        r"(\d),(\d)\s*(?=(?:ec|sc|wp|wg|sl|sg|wdg|wsg|sp|od|ew|fs|gr|nd|btn)\b)",
        r"\1.\2",
        s,
        flags=re.IGNORECASE,
    )
    # Remove space between formulation strength and code: "800 WG" -> "800WG", "2.5 EC" -> "2.5EC"
    s = re.sub(
        r"(?<=\d)\s+(?=(?:ec|sc|wp|wg|sl|sg|wdg|wsg|sp|od|ew|fs|gr|nd|btn)\b)",
        "",
        s,
        flags=re.IGNORECASE,
    )
    # Normalize NPK (20-20-15) / NPK 20:20:15 -> NPK 20-20-15 (preserving optional + TE)
    s = re.sub(
        r"\bnpk\s*\(\s*(\d{1,2})\s*[-:]\s*(\d{1,2})\s*[-:]\s*(\d{1,2})\s*\)",
        r"NPK \1-\2-\3",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\bnpk\s+(\d{1,2}):(\d{1,2}):(\d{1,2})\b",
        r"NPK \1-\2-\3",
        s,
        flags=re.IGNORECASE,
    )
    return s


def _chemical_category(name: str, sub_label: str) -> str:
    disp = _normalize_chem_display_and_key(name)
    low = _norm_ascii(disp)
    if not low:
        return "unknown"
    if low in _CHEM_OXIDES or low in {"p2o", "p_2o_5", "k_2o"}:
        return "oxide"
    if sub_label == "SanPhamVatTu" or low in _CHEM_FERTILIZER_KEYWORDS:
        return "fertilizer"
    if low.startswith(("phan ", "super ", "supe ", "che pham ", "thuoc ", "voi ")):
        return "fertilizer"
    low_base = _CHEM_PAREN_SYM_RE.sub("", low).strip()
    if low in _CHEM_ELEMENTS or low_base in _CHEM_ELEMENTS or (sub_label == "HoatChatDuongChat" and low == "manga"):
        return "element"
    return "other"


def _chemical_canonical_key(name: str, sub_label: str) -> str:
    disp = _normalize_chem_display_and_key(name)
    low = _norm_ascii(disp)
    if low in _CHEM_ALIAS_CANON:
        return _CHEM_ALIAS_CANON[low]
    if low in _CHEM_TYPO_CANON_MAP:
        return slugify_vi(_CHEM_TYPO_CANON_MAP[low])
    # Replace prefix/suffix brand typo tokens (e.g. "Tillsuper 300EC" -> "Tilt Super 300EC", "Fastas 5EC" -> "Fastac 5EC")
    m_brand_form = re.match(
        r"^(.+?)\s+(\d+(?:\.\d+)?(?:ec|sc|wp|wg|sl|sg|wdg|wsg|sp|od|ew|fs|gr|nd|btn))$",
        low,
        re.IGNORECASE,
    )
    if m_brand_form:
        brand, form = m_brand_form.group(1).strip(), m_brand_form.group(2).lower()
        if brand in _CHEM_TYPO_CANON_MAP:
            low = f"{_norm_ascii(_CHEM_TYPO_CANON_MAP[brand])} {form}"
    low_base = _CHEM_PAREN_SYM_RE.sub("", low).strip()
    if sub_label == "HoatChatDuongChat" and low_base in _CHEM_ELEMENTS:
        low = low_base
    if low in _UREA_SYNONYMS:
        return "phan_ure"
    # Fix known source OCR typo under HoatChatDuongChat ("manga" -> "mangan") without touching GiongCay: Manga
    if sub_label == "HoatChatDuongChat" and low == "manga":
        return "mangan"
    return slugify_vi(low)


def _pest_head_ortho(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", name or "")).strip()
    cleaned = _GENERIC_PREFIX_RE["SauBenh"].sub("", cleaned).strip()
    return _norm_ortho(cleaned)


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


def composite_conflict_bucket_key(
    obs: dict[str, Any],
) -> tuple[str, str, str, str, str, str, str, tuple[str, ...], tuple[str, ...]]:
    """Context-aware conflict bucket extending composite_trait_bucket_key with comparison/qualifier/location/condition."""
    base = composite_trait_bucket_key(obs)
    cmp_type = norm_vi_key(str(obs.get("comparison_type") or ""))
    qual_ctx = _norm_ortho(str(obs.get("qualifier_context") or ""))
    locs = tuple(sorted({str(x) for x in (obs.get("location_keys") or []) if x}))
    conds = tuple(sorted({str(x) for x in (obs.get("condition_keys") or []) if x}))
    return (*base, cmp_type, qual_ctx, locs, conds)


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
    """Flag numeric conflicts strictly within identical (subject_key, composite_conflict_bucket_key)."""
    buckets: dict[tuple[str, tuple[Any, ...]], list[tuple[int, float | None, float | None]]] = {}
    for idx, obs in enumerate(observations):
        obs["conflict_flag"] = False
        if (
            obs.get("ocr_temp_suspect")
            or obs.get("unit_anomaly")
            or obs.get("unit_conversion_status") in {"unconverted", "suspect_ocr"}
        ):
            continue
        lo, hi = _numeric_range(obs)
        if lo is None and hi is None:
            continue
        subj = norm_vi_key(str(obs.get("subject_key") or ""))
        key = (subj, composite_conflict_bucket_key(obs))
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
    if _is_blocked_pair(ent_a, ent_b):
        return False

    # SauBenh: never allow alias hijacking or diacritic collisions (Bọ dưa != Bọ dừa, Bọ ve != Bọ vẽ)
    if label_a == "SauBenh":
        head_a_asc = _pest_head_ascii(name_a)
        head_b_asc = _pest_head_ascii(name_b)
        if not head_a_asc or not head_b_asc:
            return False
        if frozenset({head_a_asc, head_b_asc}) in _DISTINCT_PEST_HEAD_PAIRS:
            return False
        return _pest_head_ortho(name_a) == _pest_head_ortho(name_b)

    # HoatChatDuongChat & SanPhamVatTu: block element <-> oxide <-> fertilizer cross-merging
    if label_a in {"HoatChatDuongChat", "SanPhamVatTu"}:
        cat_a = _chemical_category(name_a, label_a)
        cat_b = _chemical_category(name_b, label_b)
        if cat_a != cat_b:
            return False
        key_a = _chemical_canonical_key(name_a, label_a)
        key_b = _chemical_canonical_key(name_b, label_b)
        if key_a == key_b:
            disp_a = _normalize_chem_display_and_key(name_a)
            disp_b = _normalize_chem_display_and_key(name_b)
            if _norm_ortho(re.sub(r"\s+", " ", disp_a.lower())) == _norm_ortho(re.sub(r"\s+", " ", disp_b.lower())):
                return True
            if _norm_ascii(disp_a) in _UREA_SYNONYMS and _norm_ascii(disp_b) in _UREA_SYNONYMS:
                return True
            if _norm_ascii(disp_a) in {"p2o", "p_2o_5", "p205", "p2o5", "k_2o", "k20", "k2o", "manga", "mangan"} and _norm_ascii(disp_b) in {"p2o", "p_2o_5", "p205", "p2o5", "k_2o", "k20", "k2o", "manga", "mangan"}:
                return True
            base_a = _norm_ortho(_CHEM_PAREN_SYM_RE.sub("", disp_a.lower()).strip())
            base_b = _norm_ortho(_CHEM_PAREN_SYM_RE.sub("", disp_b.lower()).strip())
            if base_a and base_a == base_b:
                return True
            if _norm_ascii(disp_a) in _CHEM_ALIAS_CANON or _norm_ascii(disp_b) in _CHEM_ALIAS_CANON:
                return True
            if _norm_ascii(disp_a) in _CHEM_TYPO_CANON_MAP or _norm_ascii(disp_b) in _CHEM_TYPO_CANON_MAP:
                return True
            # Match brand typo + identical formulation strength (e.g. "Tillsuper 300EC" == "Tilt Super 300EC")
            if key_a and key_b and key_a == key_b:
                return True
        return False

    # TinhTrang: normalize lexical/diacritic trait synonyms (tỉ lệ/tỷ lệ, hình dáng/hình dạng, ẩm độ/độ ẩm, trái/quả)
    if label_a == "TinhTrang":
        core_a = _normalize_trait_ortho(name_a)
        core_b = _normalize_trait_ortho(name_b)
        return bool(core_a and core_a == core_b)

    # Other labels: accent-preserving _norm_ortho (NEVER raw _norm_ascii) so Dứa != Dừa, Tràm != Trâm, Chín sữa != Chín sửa
    prefix_re = _GENERIC_PREFIX_RE.get(label_a)
    clean_a = prefix_re.sub("", name_a).strip() if prefix_re else name_a
    clean_b = prefix_re.sub("", name_b).strip() if prefix_re else name_b
    norm_a = _norm_ortho(clean_a)
    norm_b = _norm_ortho(clean_b)
    if label_a == "CayTrong":
        syn_a = _CROP_SYNONYM_MAP_ORTHO.get(norm_a)
        syn_b = _CROP_SYNONYM_MAP_ORTHO.get(norm_b)
        if syn_a:
            norm_a = _norm_ortho(syn_a)
        if syn_b:
            norm_b = _norm_ortho(syn_b)
    elif label_a == "NhomCay":
        syn_a = _NHOM_CAY_SYNONYM_MAP.get(_norm_ascii(norm_a))
        syn_b = _NHOM_CAY_SYNONYM_MAP.get(_norm_ascii(norm_b))
        if syn_a:
            norm_a = _norm_ortho(syn_a)
        if syn_b:
            norm_b = _norm_ortho(syn_b)
    elif label_a == "PhanNhomGiong":
        norm_a = re.sub(r"^nhóm\s+", "", norm_a).strip()
        norm_b = re.sub(r"^nhóm\s+", "", norm_b).strip()
    elif label_a == "GiaiDoanSinhTruong":
        norm_a = _normalize_growth_stage_ortho(clean_a)
        norm_b = _normalize_growth_stage_ortho(clean_b)
    elif label_a == "DieuKienMoiTruong":
        norm_a = re.sub(r"^vùng\s+", "", _norm_ortho(_scrub_ocr_temp_text(clean_a))).strip()
        norm_b = re.sub(r"^vùng\s+", "", _norm_ortho(_scrub_ocr_temp_text(clean_b))).strip()
    elif label_a == "DiaDanh":
        norm_a = _normalize_diadanh_key(clean_a)
        norm_b = _normalize_diadanh_key(clean_b)
    elif label_a == "TacGiaDonVi":
        norm_a = _normalize_author_org_key(name_a)
        norm_b = _normalize_author_org_key(name_b)
    elif label_a == "TaiNguyenGen":
        norm_a = re.sub(r"^(?:tổ hợp lai|genome warehouse)\s+", "", norm_a).strip()
        norm_b = re.sub(r"^(?:tổ hợp lai|genome warehouse)\s+", "", norm_b).strip()
    elif label_a == "GiongCay":
        norm_a = _normalize_giongcay_key(name_a)
        norm_b = _normalize_giongcay_key(name_b)
    elif label_a == "PhanLoaiSinhHoc":
        norm_a = _taxon_merge_key(name_a)
        norm_b = _taxon_merge_key(name_b)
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


def _taxon_merge_key(
    name: str,
    known_genera: set[str] | None = None,
    epithet_to_genus: dict[str, str] | None = None,
) -> str:
    prefix_re = _GENERIC_PREFIX_RE["PhanLoaiSinhHoc"]
    raw = _TAXON_SUFFIX_RE.sub("", str(name or "")).strip()
    syn = _TAXON_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(raw)))
    if syn:
        return _norm_ortho(syn)
    raw = prefix_re.sub("", raw).strip()
    raw = normalize_taxon_abbreviation(raw, known_genera=known_genera or (), epithet_to_genus=epithet_to_genus)
    syn2 = _TAXON_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(raw)))
    if syn2:
        return _norm_ortho(syn2)
    norm = _norm_ortho(raw)
    # Collapse confirmed hybrid species with/without '×' (e.g. 'Citrus × sinensis' == 'Citrus sinensis')
    no_x = re.sub(r"\s*×\s*", " ", norm).strip()
    no_x = re.sub(r"\s+", " ", no_x)
    if no_x in _CONFIRMED_HYBRID_SPECIES:
        return no_x
    return norm


def _canonical_entity_name(label: str, members: list[dict[str, Any]]) -> str:
    names = [str(m.get("ten") or "").strip() for m in members if str(m.get("ten") or "").strip()]
    if not names:
        return ""
    if label == "TinhTrang":
        cores = [_canonical_trait_head(n) for n in names]
        # Prefer standard Vietnamese form: 'tỷ lệ', 'hình dạng', 'độ ẩm', 'quả'
        def _trait_rank(s: str) -> tuple[int, int, int, int, str]:
            sl = s.lower()
            has_legacy = int(any(w in sl for w in ("tỉ lệ", "hình dáng", "ẩm độ", "trái")))
            return (has_legacy, len(s), not any(ord(c) > 127 for c in s), not s[0].isupper(), s)
        cores.sort(key=_trait_rank)
        best = cores[0]
        if any(w in best.lower() for w in ("tỉ lệ", "hình dáng", "ẩm độ")):
            best = best.replace("Tỉ lệ", "Tỷ lệ").replace("tỉ lệ", "tỷ lệ")
            best = re.sub(r"Hình dáng", "Hình dạng", best)
            best = re.sub(r"hình dáng", "hình dạng", best)
            best = re.sub(r"Ẩm độ", "Độ ẩm", best)
            best = re.sub(r"ẩm độ", "độ ẩm", best)
        return best
    if label == "CayTrong":
        prefix_re = _GENERIC_PREFIX_RE[label]
        for n in names:
            stripped = prefix_re.sub("", n).strip()
            syn = _CROP_SYNONYM_MAP_ORTHO.get(_norm_ortho(stripped))
            if syn:
                return syn
        cleaned_names = [
            (prefix_re.sub("", n).strip()[:1].upper() + prefix_re.sub("", n).strip()[1:])
            if prefix_re.match(n) and prefix_re.sub("", n).strip()
            else n
            for n in names
        ]
        cleaned_names.sort(
            key=lambda s: (
                not any(ord(c) > 127 for c in s),
                not s[0].isupper(),
                len(s),
                s,
            )
        )
        return cleaned_names[0]
    if label == "NhomCay":
        for n in names:
            syn = _NHOM_CAY_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(n)))
            if syn:
                return syn
    if label == "PhanLoaiSinhHoc":
        prefix_re = _GENERIC_PREFIX_RE[label]
        cleaned_taxa: list[str] = []
        for n in names:
            no_suf = _TAXON_SUFFIX_RE.sub("", n).strip()
            stripped = prefix_re.sub("", no_suf).strip()
            expanded = normalize_taxon_abbreviation(stripped)
            syn = _TAXON_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(expanded)))
            if syn:
                return syn
            if expanded:
                cleaned_taxa.append(normalize_hybrid_spacing(expanded))
        if cleaned_taxa:
            # Prefer hybrid '×' form for confirmed hybrid species, clean author-stripped binomial otherwise
            cleaned_taxa.sort(
                key=lambda s: (
                    "×" not in s and _norm_ortho(s) in _CONFIRMED_HYBRID_SPECIES,
                    not s[0].isupper(),
                    any(ord(c) > 127 for c in s.replace("×", "")),
                    len(s),
                    s,
                )
            )
            return cleaned_taxa[0]
    if label == "GiongCay":
        prefix_re = _GENERIC_PREFIX_RE[label]
        for n in names:
            clean = prefix_re.sub("", n).strip()
            syn = _GIONG_CAY_SYNONYM_MAP_ORTHO.get(_norm_ortho(clean))
            if syn:
                return syn
        # Prefer form without leading "Giống ", with diacritics, capitalized, then shortest
        names.sort(
            key=lambda s: (
                bool(prefix_re.match(s)),
                not any(ord(c) > 127 for c in s),
                not s[0].isupper(),
                len(s),
                s,
            )
        )
        return names[0]
    if label == "TacGiaDonVi":
        for n in names:
            key_asc = re.sub(r"\s+", " ", re.sub(r"\s*[–—,\-]+\s*", " ", _norm_ascii(_strip_academic_title(n)))).strip()
            if key_asc in _INSTITUTE_SYNONYM_MAP:
                return _INSTITUTE_SYNONYM_MAP[key_asc]
            asc_raw = _norm_ascii(_strip_academic_title(n))
            if asc_raw in _INSTITUTE_SYNONYM_MAP:
                return _INSTITUTE_SYNONYM_MAP[asc_raw]
        base_names = [_strip_academic_title(n) or n for n in names]
        base_names.sort(
            key=lambda s: (
                not any(ord(c) > 127 for c in s),
                not s[0].isupper(),
                len(s),
                s,
            )
        )
        return base_names[0]
    if label == "TaiNguyenGen":
        stripped_tr = [re.sub(r"^(?:tổ hợp lai|genome warehouse)\s+", "", n, flags=re.IGNORECASE).strip() or n for n in names]
        stripped_tr.sort(key=lambda s: (not s[0].isupper(), len(s), s))
        return stripped_tr[0]
    if label == "HoatChatDuongChat":
        if any(_norm_ascii(n) == "mangan" for n in names):
            return "mangan"
        if all(_norm_ascii(n) == "manga" for n in names):
            return "mangan"
        for n in names:
            asc = _norm_ascii(_normalize_chem_display_and_key(n))
            if asc in _CHEM_TYPO_CANON_MAP:
                return _CHEM_TYPO_CANON_MAP[asc]
        names = [_normalize_chem_display_and_key(n) for n in names]
    if label == "SanPhamVatTu":
        normed_sp: list[str] = []
        for n in names:
            disp = _normalize_chem_display_and_key(n)
            low_d = _norm_ascii(disp)
            if low_d in _CHEM_TYPO_CANON_MAP:
                return _CHEM_TYPO_CANON_MAP[low_d]
            m_bf = re.match(
                r"^(.+?)\s+(\d+(?:\.\d+)?(?:ec|sc|wp|wg|sl|sg|wdg|wsg|sp|od|ew|fs|gr|nd|btn))$",
                disp,
                re.IGNORECASE,
            )
            if m_bf and _norm_ascii(m_bf.group(1)) in _CHEM_TYPO_CANON_MAP:
                disp = f"{_CHEM_TYPO_CANON_MAP[_norm_ascii(m_bf.group(1))]} {m_bf.group(2).upper()}"
            normed_sp.append(disp)
        names = normed_sp
    if label == "DiaDanh":
        for n in names:
            asc = re.sub(r"\s+", " ", re.sub(r"\s*[–—,\-&]+\s*", " ", _norm_ascii(re.sub(r",\s*Việt\s+Nam$", "", n, flags=re.IGNORECASE)))).strip()
            if asc in _DIA_DANH_SYNONYM_MAP:
                return _DIA_DANH_SYNONYM_MAP[asc]
        names = [re.sub(r",\s*Việt\s+Nam$", "", n, flags=re.IGNORECASE).strip() or n for n in names]
    if label == "DieuKienMoiTruong":
        names = [_scrub_ocr_temp_text(n) for n in names]
    if label == "GiaiDoanSinhTruong":
        names = [
            re.sub(r"\s*[–—-]\s*", "-", n.replace("trổ", "trỗ").replace("Trổ", "Trỗ").replace("½", "1/2"))
            for n in names
        ]
    # Prefer non-OCR-typo, capitalized diacritic form, then shortest clean surface
    names.sort(key=lambda s: (bool(re.search(r"\b(?:P205|K20|P2O)\b", s, re.IGNORECASE)), not s[0].isupper(), not any(ord(c) > 127 for c in s), len(s), s))
    return names[0]


def _extract_single_variety_code(name: str) -> str:
    """Return normalized single alphanumeric cultivar code if present and unambiguous."""
    s = _strip_accents(str(name or ""))
    s = _CULTIVAR_PREFIX_SPACE_RE.sub(r"\1", s)
    matches = _VARIETY_CODE_RE.findall(s)
    if len(matches) != 1:
        return ""
    code = re.sub(r"[-_.\s]+", "", matches[0].lower())
    if len(code) < 2 or code in _IGNORE_ORPHAN_CODES:
        return ""
    if re.fullmatch(r"[a-z]\d", code) and code not in {"v6", "l1", "d8"}:
        return ""
    if re.fullmatch(r"\d+(?:g|kg|cm|mm|m|ha|ml|l|ec|sc|wp|wg|sl)", code):
        return ""
    return code


def _parent_scoped_orphan_code_merge(
    merged_entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    key_remap: dict[str, str],
) -> tuple[list[dict[str, Any]], int]:
    """Merge bare cultivar codes (e.g. 'ST25') into '<Crop> <Code>' ONLY when uniquely mapped to 1 parent crop (CTCR = 0%)."""
    ent_by_key: dict[str, dict[str, Any]] = {str(e.get("entity_key") or ""): e for e in merged_entities if e.get("entity_key")}
    crop_keys: dict[str, str] = {}
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") == "CayTrong":
            ck = str(e.get("entity_key") or "")
            for nm in [e.get("ten"), *list(e.get("aliases") or [])]:
                na = _norm_ascii(_GENERIC_PREFIX_RE["CayTrong"].sub("", str(nm or "")).strip())
                if na and len(na) >= 2:
                    crop_keys.setdefault(na, ck)
    sorted_crop_names = sorted(crop_keys.keys(), key=len, reverse=True)

    # Explicit BAO_GOM (CayTrong -> GiongCay) parents (already remapped by Phase 1)
    explicit_parents: dict[str, set[str]] = {}
    for rel in relationships:
        if str(rel.get("rel_type") or "") != "BAO_GOM":
            continue
        sk = key_remap.get(str(rel.get("src_key") or ""), str(rel.get("src_key") or ""))
        dk = key_remap.get(str(rel.get("dst_key") or ""), str(rel.get("dst_key") or ""))
        s_ent = ent_by_key.get(sk)
        d_ent = ent_by_key.get(dk)
        if s_ent and d_ent and s_ent.get("sub_label") == "CayTrong" and d_ent.get("sub_label") == "GiongCay":
            explicit_parents.setdefault(dk, set()).add(sk)

    def _infer_prefix_crop(name: str) -> str:
        clean = _GENERIC_PREFIX_RE["GiongCay"].sub("", name or "").strip()
        na = _norm_ascii(clean)
        for cname in sorted_crop_names:
            if na.startswith(f"{cname} "):
                return crop_keys[cname]
        return ""

    def _crop_name_variants(crop_key: str) -> list[str]:
        ce = ent_by_key.get(crop_key) or {}
        out: list[str] = []
        for nm in [ce.get("ten"), *list(ce.get("aliases") or [])]:
            na = _norm_ascii(_GENERIC_PREFIX_RE["CayTrong"].sub("", str(nm or "")).strip())
            if na and na not in out:
                out.append(na)
        return out

    # Index non-bare-code varieties by (code -> parent_crop_key -> list[(is_exact_crop_code, norm_clean, entity_key)])
    code_targets: dict[str, dict[str, list[tuple[bool, str, str]]]] = {}
    bare_code_items: list[tuple[str, str]] = []  # (code, entity_key)
    crop_omitted_items: list[tuple[str, str, str]] = []  # (code, norm_clean, entity_key)
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
            continue
        ek = str(e.get("entity_key") or "")
        ten = str(e.get("ten") or "").strip()
        code = _extract_single_variety_code(ten)
        if not code:
            continue
        clean_ascii = _CODE_HYPHEN_RE.sub(
            "",
            _CULTIVAR_PREFIX_SPACE_RE.sub(r"\1", _norm_ascii(_GENERIC_PREFIX_RE["GiongCay"].sub("", ten).strip())),
        )
        compact_clean = re.sub(r"[-_.\s]+", "", clean_ascii)
        if compact_clean == code:
            bare_code_items.append((code, ek))
            continue
        p_crop = _infer_prefix_crop(ten)
        has_crop_prefix = bool(p_crop)
        if not p_crop:
            ep = explicit_parents.get(ek, set())
            if len(ep) == 1:
                p_crop = next(iter(ep))
        if not has_crop_prefix:
            crop_omitted_items.append((code, clean_ascii, ek))
        if not p_crop:
            continue
        # Is this exactly "<crop_name_or_alias> <code>"?
        expected_compacts = {
            re.sub(r"[-_.\s]+", "", f"{p_nm}{code}")
            for p_nm in _crop_name_variants(p_crop)
        }
        is_exact = compact_clean in expected_compacts
        code_targets.setdefault(code, {}).setdefault(p_crop, []).append((is_exact, clean_ascii, ek))

    # Merge bare code into target ONLY when unambiguously scoped to 1 parent crop (either unique code OR unique explicit parent)
    orphan_remap: dict[str, str] = {}
    strip_giong_prefix_targets: set[str] = set()
    for code, orphan_key in bare_code_items:
        by_crop = code_targets.get(code, {})
        if not by_crop:
            continue
        ep_orphan = explicit_parents.get(orphan_key, set())
        if len(ep_orphan) > 1:
            continue
        if len(by_crop) == 1:
            target_crop, candidates = next(iter(by_crop.items()))
            if ep_orphan and target_crop not in ep_orphan:
                continue
        elif len(ep_orphan) == 1:
            target_crop = next(iter(ep_orphan))
            if target_crop not in by_crop:
                continue
            candidates = by_crop[target_crop]
        else:
            continue
        exact_cands = [ek for is_ex, _nc, ek in candidates if is_ex]
        if len(exact_cands) == 1:
            target_key = exact_cands[0]
        elif len(candidates) == 1:
            # Guard: do not fold a base code (e.g. IR64) into a distinct modified line (e.g. IR64 Saltol)
            p_ten_ascii = _norm_ascii(str(ent_by_key[target_crop].get("ten") or ""))
            cand_norm = _CULTIVAR_PREFIX_SPACE_RE.sub(r"\1", candidates[0][1])
            expected_exact = f"{p_ten_ascii} {code}"
            cand_compact = re.sub(r"[-_.\s]+", " ", cand_norm).strip()
            if cand_compact == expected_exact or re.sub(r"\s+", "", cand_compact) == re.sub(r"\s+", "", expected_exact):
                target_key = candidates[0][2]
            else:
                continue
        else:
            continue
        if target_key != orphan_key and not _is_blocked_pair(ent_by_key[orphan_key], ent_by_key[target_key]):
            orphan_remap[orphan_key] = target_key

    # Merge crop-prefix-omitted varieties (e.g. "Japonica DS1" -> "Lúa Japonica DS1", "NK67 BT/GT" -> "Ngô NK67 BT/GT")
    for code, orphan_norm, orphan_key in crop_omitted_items:
        if orphan_key in orphan_remap:
            continue
        by_crop = code_targets.get(code, {})
        if len(by_crop) != 1:
            continue
        target_crop, candidates = next(iter(by_crop.items()))
        ep_orphan = explicit_parents.get(orphan_key, set())
        if ep_orphan and ep_orphan != {target_crop}:
            continue
        p_ten_ascii = _norm_ascii(str(ent_by_key[target_crop].get("ten") or ""))
        expected_norm = f"{p_ten_ascii} {orphan_norm}"
        matched_targets = [
            ek for _is_ex, cand_norm, ek in candidates
            if ek != orphan_key and cand_norm == expected_norm
        ]
        if len(matched_targets) == 1:
            target_key = matched_targets[0]
            if not _is_blocked_pair(ent_by_key[orphan_key], ent_by_key[target_key]):
                orphan_remap[orphan_key] = target_key
                strip_giong_prefix_targets.add(target_key)

    # Also merge safe non-code orphan GiongCay names (e.g. "An Phước" -> "Mận An Phước",
    # "Monthong" -> "Sầu riêng Monthong", "Musang King" -> "Sầu riêng Musang King")
    # ONLY when matching uniquely 1 "<Crop> <OrphanName>" entity with zero trailing modifiers.
    prefixed_var_entries: list[tuple[str, str, str]] = []  # (suffix_ortho, parent_crop_key, var_key)
    orphan_noncode_items: list[tuple[str, str]] = []  # (name_ortho, var_key)
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
            continue
        ek = str(e.get("entity_key") or "")
        if ek in orphan_remap:
            continue
        ten = str(e.get("ten") or "").strip()
        if _extract_single_variety_code(ten):
            continue
        clean_ten = _GENERIC_PREFIX_RE["GiongCay"].sub("", ten).strip()
        clean_ortho = _norm_ortho(clean_ten)
        if not clean_ortho or len(clean_ortho) < 4:
            continue
        p_crop = _infer_prefix_crop(ten)
        if p_crop:
            p_ten_ortho = _norm_ortho(str(ent_by_key[p_crop].get("ten") or ""))
            if clean_ortho.startswith(f"{p_ten_ortho} "):
                suffix = clean_ortho[len(p_ten_ortho) + 1 :].strip()
                if suffix and len(suffix) >= 4:
                    prefixed_var_entries.append((suffix, p_crop, ek))
        else:
            orphan_noncode_items.append((clean_ortho, ek))

    suffix_to_targets: dict[str, list[tuple[str, str]]] = {}
    for suf, p_crop, vk in prefixed_var_entries:
        suffix_to_targets.setdefault(suf, []).append((p_crop, vk))

    for oname, orphan_key in orphan_noncode_items:
        if orphan_key in orphan_remap:
            continue
        cands = [(pc, vk) for pc, vk in suffix_to_targets.get(oname, []) if vk != orphan_key and vk not in orphan_remap]
        if len(cands) != 1:
            continue
        target_crop, target_key = cands[0]
        ep_orphan = explicit_parents.get(orphan_key, set())
        if ep_orphan and target_crop not in ep_orphan:
            continue
        if len(ep_orphan) > 1:
            continue
        if not _is_blocked_pair(ent_by_key[orphan_key], ent_by_key[target_key]):
            orphan_remap[orphan_key] = target_key

    # Safe exact bare-acronym merge (e.g. 'RVT' -> 'Lúa RVT') when uniquely 1 crop matches
    short_acronym_targets: dict[str, list[tuple[str, str]]] = {}
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
            continue
        ek = str(e.get("entity_key") or "")
        ten = str(e.get("ten") or "").strip()
        p_crop = _infer_prefix_crop(ten)
        if not p_crop:
            continue
        p_ten_ortho = _norm_ortho(str(ent_by_key[p_crop].get("ten") or ""))
        clean_ortho = _norm_ortho(_GENERIC_PREFIX_RE["GiongCay"].sub("", ten).strip())
        if clean_ortho.startswith(f"{p_ten_ortho} "):
            suf = clean_ortho[len(p_ten_ortho) + 1 :].strip()
            if suf and re.fullmatch(r"[a-z]{3}", suf):
                short_acronym_targets.setdefault(suf, []).append((p_crop, ek))
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
            continue
        ek = str(e.get("entity_key") or "")
        if ek in orphan_remap:
            continue
        ten = str(e.get("ten") or "").strip()
        if re.fullmatch(r"[A-Z]{3}", ten):
            cands = [(pc, vk) for pc, vk in short_acronym_targets.get(ten.lower(), []) if vk != ek and vk not in orphan_remap]
            if len(cands) == 1:
                target_crop, target_key = cands[0]
                ep_orphan = explicit_parents.get(ek, set())
                if (not ep_orphan or ep_orphan == {target_crop}) and not _is_blocked_pair(ent_by_key[ek], ent_by_key[target_key]):
                    orphan_remap[ek] = target_key

    if not orphan_remap:
        return merged_entities, 0

    for orphan_key, target_key in orphan_remap.items():
        orphan = ent_by_key.get(orphan_key)
        target = ent_by_key.get(target_key)
        if not orphan or not target:
            continue
        target_aliases = list(target.get("aliases") or [])
        seen = {norm_vi_key(str(target.get("ten") or ""))} | {norm_vi_key(a) for a in target_aliases}
        if target_key in strip_giong_prefix_targets:
            orig_ten = str(target.get("ten") or "").strip()
            stripped = _GENERIC_PREFIX_RE["GiongCay"].sub("", orig_ten).strip()
            if stripped and stripped != orig_ten:
                canonical_new = stripped[0].upper() + stripped[1:]
                if norm_vi_key(orig_ten) not in {norm_vi_key(a) for a in target_aliases}:
                    target_aliases.append(orig_ten)
                seen.add(norm_vi_key(canonical_new))
                target["ten"] = canonical_new
        for cand in [orphan.get("ten"), *list(orphan.get("aliases") or []), *list(orphan.get("cach_goi") or [])]:
            s = str(cand or "").strip()
            nk = norm_vi_key(s)
            if s and nk and nk not in seen:
                seen.add(nk)
                target_aliases.append(s)
        target["aliases"] = target_aliases
        target["cach_goi"] = list(target_aliases)

    # Fold orphan_remap into key_remap transitively
    for old_k, mapped_k in list(key_remap.items()):
        if mapped_k in orphan_remap:
            key_remap[old_k] = orphan_remap[mapped_k]
    for ok, tk in orphan_remap.items():
        key_remap[ok] = tk

    kept = [e for e in merged_entities if str(e.get("entity_key") or "") not in orphan_remap]
    return kept, len(orphan_remap)


def _resolve_cross_label_collisions(
    entities: list[dict[str, Any]],
    key_remap: dict[str, str],
    relationships: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Resolve EXACT same accented Vietnamese name colliding across conflicting labels.

    CRITICAL: Uses accent-preserving `_norm_ortho(ten)` (NEVER `_norm_ascii`) so Vietnamese
    homographs with different tones/diacritics stay strictly separate:
      - 'dầu dừa' != 'đậu đũa'
      - 'cam' != 'cám'
      - 'Lan' != 'Lân'
      - 'Cà' != 'Ca'
      - 'mận' != 'Mặn'
      - 'củ' != 'Cu'
    """
    ent_lbl_by_key: dict[str, str] = {
        str(e.get("entity_key") or ""): str(e.get("sub_label") or e.get("label") or "")
        for e in entities
        if e.get("entity_key")
    }
    subgroup_with_var_children: set[str] = set()
    for rel in relationships or []:
        if str(rel.get("rel_type") or "") != "BAO_GOM":
            continue
        sk = key_remap.get(str(rel.get("src_key") or ""), str(rel.get("src_key") or ""))
        dk = key_remap.get(str(rel.get("dst_key") or ""), str(rel.get("dst_key") or ""))
        if ent_lbl_by_key.get(sk) == "PhanNhomGiong" and ent_lbl_by_key.get(dk) == "GiongCay":
            subgroup_with_var_children.add(sk)

    by_norm: dict[str, list[dict[str, Any]]] = {}
    for e in entities:
        ten = str(e.get("ten") or "").strip()
        na = _norm_ortho(ten)
        if na:
            by_norm.setdefault(na, []).append(e)

    drop_keys: dict[str, str] = {}
    for group in by_norm.values():
        if len(group) < 2:
            continue
        lbls = {str(e.get("sub_label") or e.get("label") or "") for e in group}
        if len(lbls) < 2:
            continue
        by_lbl: dict[str, dict[str, Any]] = {}
        for e in group:
            lbl_e = str(e.get("sub_label") or e.get("label") or "")
            by_lbl.setdefault(lbl_e, e)

        def _merge_into(winner: dict[str, Any], loser: dict[str, Any]) -> None:
            wk = str(winner.get("entity_key") or "")
            lk = str(loser.get("entity_key") or "")
            if not wk or not lk or wk == lk or lk in drop_keys:
                return
            w_aliases = list(winner.get("aliases") or [])
            seen_a = {norm_vi_key(str(winner.get("ten") or ""))} | {norm_vi_key(a) for a in w_aliases}
            for cand in [loser.get("ten"), *list(loser.get("aliases") or []), *list(loser.get("cach_goi") or [])]:
                s = str(cand or "").strip()
                nk = norm_vi_key(s)
                if s and nk and nk not in seen_a:
                    seen_a.add(nk)
                    w_aliases.append(s)
            winner["aliases"] = w_aliases
            winner["cach_goi"] = list(w_aliases)
            drop_keys[lk] = wk

        # 1. CayTrong beats GiongCay / SanPhamVatTu / Vietnamese (diacritic) PhanLoaiSinhHoc
        if "CayTrong" in by_lbl:
            crop_w = by_lbl["CayTrong"]
            for other_lbl in ("GiongCay", "SanPhamVatTu"):
                if other_lbl in by_lbl:
                    _merge_into(crop_w, by_lbl[other_lbl])
            if "PhanLoaiSinhHoc" in by_lbl:
                tax_e = by_lbl["PhanLoaiSinhHoc"]
                if any(ord(ch) > 127 for ch in str(tax_e.get("ten") or "")):
                    _merge_into(crop_w, tax_e)

        # 2. GiongCay beats SanPhamVatTu (exact same cultivar name)
        if "GiongCay" in by_lbl and "SanPhamVatTu" in by_lbl and str(by_lbl["GiongCay"].get("entity_key") or "") not in drop_keys:
            _merge_into(by_lbl["GiongCay"], by_lbl["SanPhamVatTu"])

        # 2b. DieuKienMoiTruong beats SanPhamVatTu (e.g. "đất", "nước", "cát", "bùn")
        if "DieuKienMoiTruong" in by_lbl and "SanPhamVatTu" in by_lbl:
            env_e = by_lbl["DieuKienMoiTruong"]
            prod_e = by_lbl["SanPhamVatTu"]
            if str(env_e.get("entity_key") or "") not in drop_keys and str(prod_e.get("entity_key") or "") not in drop_keys:
                _merge_into(env_e, prod_e)

        # 2c. NhomCay beats SanPhamVatTu (e.g. "Cây họ đậu", "Cây phân xanh", "cây ngắn ngày")
        if "NhomCay" in by_lbl and "SanPhamVatTu" in by_lbl:
            grp_e = by_lbl["NhomCay"]
            prod_e = by_lbl["SanPhamVatTu"]
            if str(grp_e.get("entity_key") or "") not in drop_keys and str(prod_e.get("entity_key") or "") not in drop_keys:
                _merge_into(grp_e, prod_e)

        # 3. HoatChatDuongChat vs SanPhamVatTu (exact same name -> route by chemical category / formulation suffix)
        if "HoatChatDuongChat" in by_lbl and "SanPhamVatTu" in by_lbl:
            act_e = by_lbl["HoatChatDuongChat"]
            prod_e = by_lbl["SanPhamVatTu"]
            if str(act_e.get("entity_key") or "") not in drop_keys and str(prod_e.get("entity_key") or "") not in drop_keys:
                nm = str(act_e.get("ten") or "")
                cat = _chemical_category(nm, "HoatChatDuongChat")
                if cat == "fertilizer" or _FORMULATION_SUFFIX_RE.search(nm):
                    _merge_into(prod_e, act_e)
                else:
                    _merge_into(act_e, prod_e)

        # 4. DiaDanh vs DieuKienMoiTruong for climate/terrain zones (keep DieuKienMoiTruong)
        if "DieuKienMoiTruong" in by_lbl and "DiaDanh" in by_lbl:
            env_e = by_lbl["DieuKienMoiTruong"]
            loc_e = by_lbl["DiaDanh"]
            nm_low = _norm_ortho(str(env_e.get("ten") or ""))
            if (
                any(k in nm_low for k in ("nhiệt đới", "ôn đới", "cận nhiệt", "khí hậu", "miền núi", "trung du"))
                and str(env_e.get("entity_key") or "") not in drop_keys
                and str(loc_e.get("entity_key") or "") not in drop_keys
            ):
                _merge_into(env_e, loc_e)

        # 5. NhomCay beats generic CayTrong ("Rau", "Cây rau")
        if "NhomCay" in by_lbl and "CayTrong" in by_lbl:
            grp_e = by_lbl["NhomCay"]
            crop_e = by_lbl["CayTrong"]
            if (
                _norm_ortho(str(crop_e.get("ten") or "")) in {"rau", "cây rau"}
                and str(grp_e.get("entity_key") or "") not in drop_keys
                and str(crop_e.get("entity_key") or "") not in drop_keys
            ):
                _merge_into(grp_e, crop_e)

        # 6. GiongCay vs PhanNhomGiong exact-name collision: keep PhanNhomGiong if it groups child GiongCay, else keep GiongCay
        if "GiongCay" in by_lbl and "PhanNhomGiong" in by_lbl:
            var_e = by_lbl["GiongCay"]
            sub_e = by_lbl["PhanNhomGiong"]
            vk = str(var_e.get("entity_key") or "")
            sk = str(sub_e.get("entity_key") or "")
            if vk not in drop_keys and sk not in drop_keys and not _is_blocked_pair(var_e, sub_e):
                if sk in subgroup_with_var_children:
                    _merge_into(sub_e, var_e)
                else:
                    _merge_into(var_e, sub_e)

    if not drop_keys:
        return entities, 0

    for old_k, mapped_k in list(key_remap.items()):
        cur = mapped_k
        visited: set[str] = set()
        while cur in drop_keys and cur not in visited:
            visited.add(cur)
            cur = drop_keys[cur]
        key_remap[old_k] = cur
    for lk, wk in drop_keys.items():
        cur = wk
        visited = set()
        while cur in drop_keys and cur not in visited:
            visited.add(cur)
            cur = drop_keys[cur]
        key_remap[lk] = cur

    kept = [e for e in entities if str(e.get("entity_key") or "") not in drop_keys]
    return kept, len(drop_keys)


def _compute_reliability_metrics(
    entities: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute KG reliability metrics beyond SHACL: CTCR, PCR, and remaining duplicate clusters."""
    ent_by_key = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}
    var_parents: dict[str, set[str]] = {}
    for rel in relationships:
        if str(rel.get("rel_type") or "") != "BAO_GOM":
            continue
        sk = str(rel.get("src_key") or "")
        dk = str(rel.get("dst_key") or "")
        if ent_by_key.get(sk, {}).get("sub_label") == "CayTrong" and ent_by_key.get(dk, {}).get("sub_label") == "GiongCay":
            var_parents.setdefault(dk, set()).add(sk)
    var_nodes = [e for e in entities if e.get("sub_label") == "GiongCay"]
    contaminated = sum(1 for v in var_nodes if len(var_parents.get(str(v.get("entity_key") or ""), set())) > 1)
    ctcr = round(contaminated / len(var_nodes), 6) if var_nodes else 0.0

    pcr_facts = (
        round(
            sum(1 for o in observations if (o.get("unit_id") or o.get("evidence"))) / len(observations),
            6,
        )
        if observations
        else 1.0
    )
    pcr_rels = (
        round(
            sum(1 for r in relationships if r.get("quote") and r.get("unit_id")) / len(relationships),
            6,
        )
        if relationships
        else 1.0
    )

    crop_pref: dict[str, int] = {}
    var_pref: dict[str, int] = {}
    var_code: dict[str, int] = {}
    for e in entities:
        lbl = str(e.get("sub_label") or e.get("label") or "")
        ten = str(e.get("ten") or "").strip()
        if lbl == "CayTrong":
            k = _norm_ascii(_GENERIC_PREFIX_RE["CayTrong"].sub("", ten).strip())
            if k:
                crop_pref[k] = crop_pref.get(k, 0) + 1
        elif lbl == "GiongCay":
            k = _norm_ascii(_GENERIC_PREFIX_RE["GiongCay"].sub("", ten).strip())
            if k:
                var_pref[k] = var_pref.get(k, 0) + 1
            cd = _extract_single_variety_code(ten)
            if cd:
                var_code[cd] = var_code.get(cd, 0) + 1

    return {
        "ctcr": ctcr,
        "contaminated_variety_count": contaminated,
        "pcr_facts": pcr_facts,
        "pcr_rels": pcr_rels,
        "duplicate_crop_prefix_clusters": sum(1 for v in crop_pref.values() if v > 1),
        "duplicate_variety_prefix_clusters": sum(1 for v in var_pref.values() if v > 1),
        "remaining_code_sharing_clusters": sum(1 for v in var_code.values() if v > 1),
    }


def _entity_merge_bucket_key(
    ent: dict[str, Any],
    known_genera: set[str] | None = None,
    epithet_to_genus: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Fast exact hash bucket matching every branch of `can_merge_entities_v60` (eliminates O(N²) scans)."""
    label = str(ent.get("sub_label") or ent.get("label") or "").strip()
    name = str(ent.get("ten") or "").strip()
    if not label or not name:
        return (label, "")
    if label == "SauBenh":
        return (label, _pest_head_ortho(name))
    if label in {"HoatChatDuongChat", "SanPhamVatTu"}:
        return (label, f"{_chemical_category(name, label)}::{_chemical_canonical_key(name, label)}")
    if label == "TinhTrang":
        return (label, _normalize_trait_ortho(name))
    prefix_re = _GENERIC_PREFIX_RE.get(label)
    if label == "PhanLoaiSinhHoc":
        return (label, _taxon_merge_key(name, known_genera=known_genera, epithet_to_genus=epithet_to_genus))
    clean = prefix_re.sub("", name).strip() if prefix_re else name
    norm = _norm_ortho(clean)
    if label == "CayTrong":
        syn = _CROP_SYNONYM_MAP_ORTHO.get(norm)
        if syn:
            norm = _norm_ortho(syn)
    elif label == "NhomCay":
        syn = _NHOM_CAY_SYNONYM_MAP.get(_norm_ascii(norm))
        if syn:
            norm = _norm_ortho(syn)
    elif label == "PhanNhomGiong":
        norm = re.sub(r"^nhóm\s+", "", norm).strip()
    elif label == "GiaiDoanSinhTruong":
        norm = _normalize_growth_stage_ortho(clean)
    elif label == "DieuKienMoiTruong":
        norm = re.sub(r"^vùng\s+", "", _norm_ortho(_scrub_ocr_temp_text(clean))).strip()
    elif label == "DiaDanh":
        norm = _normalize_diadanh_key(clean)
    elif label == "TacGiaDonVi":
        norm = _normalize_author_org_key(name)
    elif label == "TaiNguyenGen":
        norm = re.sub(r"^(?:tổ hợp lai|genome warehouse)\s+", "", norm).strip()
    elif label == "GiongCay":
        norm = _normalize_giongcay_key(name)
    return (label, norm)


def _infer_crop_prefix_from_key_or_name(key: str, ent_by_key: dict[str, dict[str, Any]]) -> str:
    """Infer a crop family slug from a referencing entity's key/name (e.g. lac_l27 -> 'lac', me_v36 -> 'me')."""
    ek_suf = _strip_key_prefix(key)
    for prefix, canon in (
        ("lac_", "lac"),
        ("dau_phong_", "lac"),
        ("bong_vai_", "bong_vai"),
        ("bong_", "bong_vai"),
        ("me_", "me"),
        ("vung_", "me"),
        ("lua_", "lua"),
        ("ngo_", "ngo"),
        ("dau_tuong_", "dau_tuong"),
        ("dau_xanh_", "dau_xanh"),
        ("dau_den_", "dau_den"),
        ("khoai_lang_", "khoai_lang"),
        ("mia_", "mia"),
        ("dieu_", "dieu"),
        ("dua_", "dua"),
    ):
        if ek_suf.startswith(prefix):
            return canon
    if ek_suf in {"lac", "dau_phong", "bong_vai", "bong", "cay_me", "me", "vung", "me_vung", "lua", "ngo"}:
        return {"dau_phong": "lac", "bong": "bong_vai", "cay_me": "me", "vung": "me", "me_vung": "me"}.get(ek_suf, ek_suf)
    ent = ent_by_key.get(key)
    if ent:
        ten_l = _norm_ortho(str(ent.get("ten") or ""))
        if "bông lai" in ten_l or "bông vải" in ten_l:
            return "bong_vai"
        if ten_l.startswith("lạc "):
            return "lac"
        if ten_l.startswith(("mè ", "vừng ")):
            return "me"
    return ""


def _resolve_bare_code_cross_species_refs(
    entities: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> int:
    """Rewrite bare cultivar code references (e.g. lac_l27 -> giongcay:l18) to crop-scoped targets before merging."""
    ent_by_key = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}
    # Map bare code suffix -> crop_slug -> entity_key
    scoped_by_code: dict[str, dict[str, str]] = {}
    bare_candidates: set[str] = set()
    for e in entities:
        if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
            continue
        ek = str(e.get("entity_key") or "")
        ten = str(e.get("ten") or "").strip()
        code = _extract_single_variety_code(ten)
        if not code:
            continue
        clean_compact = re.sub(r"[-_.\s]+", "", _norm_ascii(_GENERIC_PREFIX_RE["GiongCay"].sub("", ten).strip()))
        if clean_compact == code:
            bare_candidates.add(ek)
            continue
        c_pref = _infer_crop_prefix_from_key_or_name(ek, ent_by_key)
        if c_pref:
            scoped_by_code.setdefault(code, {})[c_pref] = ek

    rewrites = 0
    for rel in relationships:
        for side, other_side in (("dst_key", "src_key"), ("src_key", "dst_key")):
            target = str(rel.get(side) or "")
            if target not in bare_candidates:
                continue
            code = _extract_single_variety_code(str(ent_by_key[target].get("ten") or ""))
            by_crop = scoped_by_code.get(code, {})
            if not by_crop:
                continue
            other = str(rel.get(other_side) or "")
            inferred_crop = _infer_crop_prefix_from_key_or_name(other, ent_by_key)
            if not inferred_crop:
                quote_l = _norm_ortho(str(rel.get("quote") or ""))
                if re.search(r"\b(?:mè|vừng)\b", quote_l):
                    inferred_crop = "me"
                elif re.search(r"\blạc\b", quote_l):
                    inferred_crop = "lac"
                elif re.search(r"\bbông\b", quote_l):
                    inferred_crop = "bong_vai"
            scoped_key = by_crop.get(inferred_crop)
            if scoped_key and scoped_key != target:
                rel[side] = scoped_key
                rewrites += 1

    # Also rewrite fact subject_key / baseline_subject_key when crop family context is unambiguous
    for obs in observations:
        sk = str(obs.get("subject_key") or "")
        bk = str(obs.get("baseline_subject_key") or "")
        if bk in bare_candidates and sk:
            code = _extract_single_variety_code(str(ent_by_key[bk].get("ten") or ""))
            by_crop = scoped_by_code.get(code, {})
            inferred_crop = _infer_crop_prefix_from_key_or_name(sk, ent_by_key)
            if inferred_crop and inferred_crop in by_crop:
                obs["baseline_subject_key"] = by_crop[inferred_crop]
                rewrites += 1
        if sk in bare_candidates:
            code = _extract_single_variety_code(str(ent_by_key[sk].get("ten") or ""))
            by_crop = scoped_by_code.get(code, {})
            quote_l = _norm_ortho(str(obs.get("quote") or ""))
            inferred_crop = ""
            if re.search(r"\b(?:mè|vừng)\b", quote_l):
                inferred_crop = "me"
            elif re.search(r"\blạc\b", quote_l):
                inferred_crop = "lac"
            elif re.search(r"\bbông\b", quote_l):
                inferred_crop = "bong_vai"
            if inferred_crop and inferred_crop in by_crop:
                obs["subject_key"] = by_crop[inferred_crop]
                rewrites += 1
    return rewrites


def _infer_canonical_nhom_cay_for_child(child_key: str) -> str | None:
    suf = _strip_key_prefix(child_key)
    if any(suf.startswith(p) for p in ("khoai_", "san_", "cu_dau", "khoai_tay", "khoai_mon")):
        return "cay_cu"
    if any(suf.startswith(p) for p in ("lac_", "dau_tuong", "dau_xanh", "dau_den", "dau_do", "dau_ha_lan", "dau_tam", "dau_ngu", "dau_tay", "dau_vang", "dau_bambara", "dau_phong")):
        return "cay_ho_dau"
    if suf in {"lac", "dau_tuong", "dau_xanh", "dau_den", "dau_do", "dau_ha_lan", "dau_tam", "dau_vang", "dau_dua", "dau_nanh"}:
        return "cay_ho_dau"
    if any(suf.startswith(p) for p in ("lua_", "ngo_", "ke_", "bap_", "cao_luong", "kieu_mach", "y_di", "barnyard", "dai_mach", "yen_mach", "lua_mi")):
        return "ngu_coc"
    if suf in {"lua", "ngo", "ke", "ke_nho", "ke_y", "ke_ngon", "y_di", "kieu_mach", "lua_mien", "lua_mach", "lua_mach_den", "lua_mi"}:
        return "ngu_coc"
    if any(suf.startswith(p) for p in ("buoi_", "cam_", "chom_chom", "chuoi_", "dieu_", "dua_", "man_", "mit_", "nhan_", "oi_", "sau_rieng", "thanh_long", "vai_", "xoai_", "vu_sua", "du_du", "mang_cut", "chanh_")):
        return "cay_an_qua_nhiet_doi"
    if suf in {"buoi", "cam", "chom_chom", "chuoi", "dieu", "dua", "dua_b760", "khom", "man", "mit", "mit_to_nu", "nhan", "oi", "sau_rieng", "thanh_long", "vai", "xoai"}:
        return "cay_an_qua_nhiet_doi"
    if any(suf.startswith(p) for p in ("mia_",)):
        return "cay_cong_nghiep_duong"
    if suf == "mia":
        return "cay_cong_nghiep_duong"
    if any(suf.startswith(p) for p in ("bong_", "day_", "luc_lac_soi")):
        return "cay_lay_soi"
    if suf in {"bong_vai", "bong", "day", "luc_lac_soi"}:
        return "cay_lay_soi"
    if any(suf.startswith(p) for p in ("brassica_", "b_rapa", "cai_dau", "cai_camelina", "mu_tat_", "huong_duong", "me_", "vung_")):
        return "cay_dau_an"
    if suf in {"cai_dau", "cai_camelina", "huong_duong", "lac", "me", "me_vung", "cay_me"}:
        return "cay_dau_an"
    if suf in {"bac_ha", "huong_nhu", "hung_que"}:
        return "cay_huong_lieu"
    if suf in {"cay_thuoc_la", "thuoc_la", "che", "ca_phe", "ca_cao"}:
        return "cay_kich_thich"
    if suf in {"co_voi"}:
        return "cay_thuc_an_chan_nuoi"
    return None


def _normalize_nhom_cay_phase(
    entities: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    key_remap: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Consolidate NhomCay onto the 13 canonical WikiCrop Main_Page groups with zero dangling keys."""
    ent_by_key = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}
    nhom_nodes = [e for e in entities if str(e.get("sub_label") or e.get("label") or "") == "NhomCay"]
    if not nhom_nodes:
        return entities, relationships, 0

    canonical_by_slug: dict[str, dict[str, Any]] = {}
    for slug, label_ten in CANONICAL_13_NHOM_CAY.items():
        ek = f"nhomcay:{slug}"
        if ek in ent_by_key and ent_by_key[ek].get("sub_label") == "NhomCay":
            ent_by_key[ek]["ten"] = label_ten
            canonical_by_slug[slug] = ent_by_key[ek]

    def _merge_nhom_aliases(target: dict[str, Any], src: dict[str, Any]) -> None:
        al = list(target.get("aliases") or [])
        seen_a = {norm_vi_key(str(target.get("ten") or ""))} | {norm_vi_key(a) for a in al}
        for cand in [src.get("ten"), *list(src.get("aliases") or []), *list(src.get("cach_goi") or [])]:
            s = str(cand or "").strip()
            nk = norm_vi_key(s)
            if s and nk and nk not in seen_a:
                seen_a.add(nk)
                al.append(s)
        target["aliases"] = al
        target["cach_goi"] = list(al)

    def _ensure_canonical_nhom(slug: str) -> str:
        ek = f"nhomcay:{slug}"
        if slug not in canonical_by_slug:
            node = {
                "entity_key": ek,
                "sub_label": "NhomCay",
                "label": "ThucTheCayTrong",
                "ten": CANONICAL_13_NHOM_CAY[slug],
                "aliases": [],
                "cach_goi": [],
            }
            canonical_by_slug[slug] = node
            ent_by_key[ek] = node
            entities.append(node)
        return ek

    direct_slug_map: dict[str, str] = {
        "cay_an_qua": "cay_an_qua_nhiet_doi",
        "cay_an_qua_cay_cong_nghiep": "cay_an_qua_nhiet_doi",
        "cay_co_mui": "cay_an_qua_nhiet_doi",
        "cay_luong_thuc_cay_cu": "cay_cu",
        "cay_lay_duong": "cay_cong_nghiep_duong",
        "cac_loai_ke": "ngu_coc",
        "gia_ngu_coc": "ngu_coc",
        "ngu_coc_nho_hat": "ngu_coc",
        "dau_nanh_rau": "cay_ho_dau",
        "edamame": "cay_ho_dau",
        "cay_ho_hoa_thao": "ngu_coc",
        "co_lam_thuc_an_cho_gia_suc": "cay_thuc_an_chan_nuoi",
        "hoa_mau": "rau_mau",
        "cai_dau": "cay_dau_an",
    }
    crop_direct_map: dict[str, str] = {
        "lua_trong": "caytrong:lua",
    }

    drop_nhom_keys: set[str] = set()
    nhom_key_remap: dict[str, str] = {}
    canon_ten_to_slug = {_norm_ortho(v): k for k, v in CANONICAL_13_NHOM_CAY.items()}
    for e in nhom_nodes:
        ek = str(e.get("entity_key") or "")
        suf = _strip_key_prefix(ek)
        if suf in CANONICAL_13_NHOM_CAY:
            continue
        drop_nhom_keys.add(ek)
        ten_canon_slug = canon_ten_to_slug.get(_norm_ortho(str(e.get("ten") or "")))
        if suf in crop_direct_map and crop_direct_map[suf] in ent_by_key:
            nhom_key_remap[ek] = crop_direct_map[suf]
        elif suf in direct_slug_map:
            target_ek = _ensure_canonical_nhom(direct_slug_map[suf])
            nhom_key_remap[ek] = target_ek
            _merge_nhom_aliases(canonical_by_slug[direct_slug_map[suf]], e)
        elif ten_canon_slug:
            target_ek = _ensure_canonical_nhom(ten_canon_slug)
            nhom_key_remap[ek] = target_ek
            _merge_nhom_aliases(canonical_by_slug[ten_canon_slug], e)

    new_rels: list[dict[str, Any]] = []
    for rel in relationships:
        sk = str(rel.get("src_key") or "")
        dk = str(rel.get("dst_key") or "")
        rt = str(rel.get("rel_type") or "")
        # Drop tautological windbreak/wild-rice edges
        if sk == "nhomcay:cay_chan_gio" or dk == "nhomcay:cay_chan_gio":
            continue
        if sk == "nhomcay:lua_hoang" or dk == "nhomcay:lua_hoang":
            continue
        if sk in drop_nhom_keys:
            if sk in nhom_key_remap:
                rel["src_key"] = nhom_key_remap[sk]
                if rel["src_key"] in ent_by_key:
                    rel["src_label"] = ent_by_key[rel["src_key"]].get("sub_label") or rel.get("src_label")
                new_rels.append(rel)
            elif rt == "BAO_GOM":
                inferred = _infer_canonical_nhom_cay_for_child(dk)
                if inferred:
                    rel["src_key"] = _ensure_canonical_nhom(inferred)
                    rel["src_label"] = "NhomCay"
                    new_rels.append(rel)
            # else drop unmappable broad ad-hoc NhomCay edge
            continue
        if dk in drop_nhom_keys:
            if dk in nhom_key_remap:
                rel["dst_key"] = nhom_key_remap[dk]
                if rel["dst_key"] in ent_by_key:
                    rel["dst_label"] = ent_by_key[rel["dst_key"]].get("sub_label") or rel.get("dst_label")
                new_rels.append(rel)
            # else drop unmappable edge pointing to demoted prose NhomCay
            continue
        new_rels.append(rel)

    # Update key_remap transitively for directly remapped NhomCay nodes so facts/rels stay consistent
    for old_k, mapped_k in list(key_remap.items()):
        if mapped_k in nhom_key_remap:
            key_remap[old_k] = nhom_key_remap[mapped_k]
    for dk, tk in nhom_key_remap.items():
        key_remap[dk] = tk
    for obs in observations:
        for list_field in ("concept_keys",):
            if isinstance(obs.get(list_field), list):
                obs[list_field] = [
                    nhom_key_remap.get(x, x)
                    for x in obs[list_field]
                    if x and (x not in drop_nhom_keys or x in nhom_key_remap)
                ]
        if obs.get("subject_key") in drop_nhom_keys:
            obs["subject_key"] = nhom_key_remap.get(obs["subject_key"], "")

    # Prune demoted NhomCay entities (and any canonical node that ended up unused if newly created? keep existing)
    kept = [e for e in entities if str(e.get("entity_key") or "") not in drop_nhom_keys]
    return kept, new_rels, len(drop_nhom_keys)


def _is_non_material_avoid_garbage(ten: str) -> bool:
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(ten or ""))).strip().lower()
    if not s:
        return False
    return s in _NON_MATERIAL_AVOID_GARBAGE_EXACT or bool(_NON_MATERIAL_AVOID_GARBAGE_RE.search(s))


def canonicalize_bundle_v60(
    entities: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> dict[str, Any]:
    """Canonicalize entities across all labels, remap observations/relationships, and mark conflicts."""
    ent_copies = [copy.deepcopy(e) for e in entities]
    obs_copies = [copy.deepcopy(o) for o in observations]
    rel_copies = [copy.deepcopy(r) for r in relationships]

    # Phase 0a: Rewrite bare cultivar code refs using source crop context (prevents L18/V6 cross-species collision)
    _resolve_bare_code_cross_species_refs(ent_copies, obs_copies, rel_copies)

    # Phase 0b: Deterministic entity reclassifications & Vietnamese-common-name taxon drop
    ent_keys_present = {str(e.get("entity_key") or "") for e in ent_copies if e.get("entity_key")}
    dropped_pre_remap: dict[str, str] = {}
    filtered_pre: list[dict[str, Any]] = []
    for ent in ent_copies:
        ek = str(ent.get("entity_key") or "")
        if ek == "phanloaisinhhoc:chuoi" and norm_vi_key(str(ent.get("ten") or "")) == "chuối":
            if "phanloaisinhhoc:musa" in ent_keys_present:
                dropped_pre_remap[ek] = "phanloaisinhhoc:musa"
            else:
                dropped_pre_remap[ek] = ""
            continue
        if ek in _ENTITY_RECLASSIFY_MAP:
            new_lbl, new_ten, new_rank = _ENTITY_RECLASSIFY_MAP[ek]
            ent["sub_label"] = new_lbl
            ent["label"] = "ThucTheCayTrong" if new_lbl in {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong"} else "KhaiNiemMien"
            if new_ten:
                old_ten = str(ent.get("ten") or "").strip()
                if old_ten and old_ten != new_ten:
                    al = list(ent.get("aliases") or [])
                    if old_ten not in al:
                        al.append(old_ten)
                    ent["aliases"] = al
                ent["ten"] = new_ten
            if new_rank:
                ent["rank"] = new_rank
                ent["kingdom"] = "Plantae"
                ent["is_plant"] = True
            # Rewrite entity_key prefix to match new_lbl and merge cleanly with existing target key if present
            suf = _strip_key_prefix(ek)
            if new_ten and new_lbl == "PhanLoaiSinhHoc":
                suf = slugify_vi(new_ten) or suf
            new_ek = f"{new_lbl.lower()}:{suf}"
            if new_ek != ek:
                if new_ek in ent_keys_present:
                    dropped_pre_remap[ek] = new_ek
                    continue
                dropped_pre_remap[ek] = new_ek
                ent["entity_key"] = new_ek
                ent_keys_present.add(new_ek)
                ek = new_ek
        sub_label_now = str(ent.get("sub_label") or ent.get("label") or "")
        if sub_label_now == "PhanLoaiSinhHoc":
            ek_suf = _strip_key_prefix(ek)
            # Fix non_plant -> Animalia on Lepidoptera and animal taxa
            if ek_suf in _ANIMALIA_TAXA_KEYS or str(ent.get("kingdom") or "").lower() == "non_plant":
                ent["kingdom"] = "Animalia"
                ent["is_plant"] = False
                ent["vai_tro"] = "phi_thuc_vat"
            # Fix subsp./ssp./var. wrongly labeled rank="loai" -> rank="duoi_loai"
            if is_infraspecific_taxon(str(ent.get("ten") or "")):
                ent["rank"] = "duoi_loai"
                if ent.get("bac"):
                    ent["bac"] = "duoi_loai"
                if ent.get("bac_phan_loai"):
                    ent["bac_phan_loai"] = "duoi_loai"
        filtered_pre.append(ent)
    ent_copies = filtered_pre
    if dropped_pre_remap:
        new_rels_pre: list[dict[str, Any]] = []
        for r in rel_copies:
            sk = str(r.get("src_key") or "")
            dk = str(r.get("dst_key") or "")
            if sk in dropped_pre_remap:
                mapped = dropped_pre_remap[sk]
                if not mapped:
                    continue
                r["src_key"] = mapped
            if dk in dropped_pre_remap:
                mapped = dropped_pre_remap[dk]
                if not mapped:
                    continue
                r["dst_key"] = mapped
            if r.get("src_key") == r.get("dst_key"):
                continue
            new_rels_pre.append(r)
        rel_copies = new_rels_pre
        for f in obs_copies:
            for sk_f in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
                sv = str(f.get(sk_f) or "")
                if sv in dropped_pre_remap:
                    f[sk_f] = dropped_pre_remap[sv]
            for lk_f in (
                "target_pest_keys",
                "product_keys",
                "active_ingredient_keys",
                "avoid_material_keys",
                "condition_keys",
                "location_keys",
            ):
                if isinstance(f.get(lk_f), list):
                    f[lk_f] = list(dict.fromkeys(
                        dropped_pre_remap.get(str(x), str(x))
                        for x in f[lk_f]
                        if dropped_pre_remap.get(str(x), str(x))
                    ))

    # Build graph-driven genus set & epithet->genus map for taxon abbreviation expansion
    known_genera: set[str] = set()
    epithet_to_genus: dict[str, str] = {}
    for ent in ent_copies:
        if str(ent.get("sub_label") or ent.get("label") or "") != "PhanLoaiSinhHoc":
            continue
        t_clean = strip_taxon_author(str(ent.get("ten") or ""))
        if not t_clean:
            continue
        toks = t_clean.replace("× ", "").split()
        if toks and re.fullmatch(r"[A-Z][a-z]{2,}", toks[0]):
            known_genera.add(toks[0])
            if len(toks) >= 2 and re.fullmatch(r"[a-z][a-z-]+", toks[1]):
                epithet_to_genus.setdefault(toks[1], toks[0])

    # Expand abbreviated taxon names & strip botanical authors while preserving originals in aliases
    for ent in ent_copies:
        if str(ent.get("sub_label") or ent.get("label") or "") != "PhanLoaiSinhHoc":
            continue
        orig_ten = str(ent.get("ten") or "").strip()
        if not orig_ten:
            continue
        exp_ten = normalize_taxon_abbreviation(orig_ten, known_genera=known_genera, epithet_to_genus=epithet_to_genus)
        exp_ten = normalize_hybrid_spacing(exp_ten)
        if exp_ten and exp_ten != orig_ten:
            al = list(ent.get("aliases") or [])
            if orig_ten not in al:
                al.append(orig_ten)
            ent["aliases"] = al
            ent["ten"] = exp_ten
        if is_infraspecific_taxon(str(ent.get("ten") or "")):
            ent["rank"] = "duoi_loai"

    # Scrub OCR temperatures on DieuKienMoiTruong entities
    for ent in ent_copies:
        if str(ent.get("sub_label") or ent.get("label") or "") == "DieuKienMoiTruong":
            orig_ten = str(ent.get("ten") or "").strip()
            fixed_ten = _scrub_ocr_temp_text(orig_ten)
            if fixed_ten != orig_ten:
                ent["ten"] = fixed_ten

    # Prune generic PhanNhomGiong anti-bridging BAO_GOM edges (e.g. ngo -> giong_ngan_ngay -> dau_tuong_dt12)
    ent_lbl_pre = {str(e.get("entity_key") or ""): str(e.get("sub_label") or e.get("label") or "") for e in ent_copies}
    ent_crop_parents_pre: dict[str, set[str]] = {}
    for r in rel_copies:
        if str(r.get("rel_type") or "") == "BAO_GOM":
            sk = str(r.get("src_key") or "")
            dk = str(r.get("dst_key") or "")
            if ent_lbl_pre.get(sk) == "CayTrong" and ent_lbl_pre.get(dk) == "GiongCay":
                ent_crop_parents_pre.setdefault(dk, set()).add(sk)
    generic_png_child_crops: dict[str, set[str]] = {}
    ent_by_key_pre = {str(e.get("entity_key") or ""): e for e in ent_copies}
    for r in rel_copies:
        if str(r.get("rel_type") or "") == "BAO_GOM":
            sk = str(r.get("src_key") or "")
            dk = str(r.get("dst_key") or "")
            if (
                ent_lbl_pre.get(sk) == "PhanNhomGiong"
                and _strip_key_prefix(sk) in _GENERIC_PHAN_NHOM_GIONG_KEYS
                and ent_lbl_pre.get(dk) == "GiongCay"
            ):
                generic_png_child_crops.setdefault(sk, set()).update(ent_crop_parents_pre.get(dk, set()))
                pref_c = _infer_crop_prefix_from_key_or_name(dk, ent_by_key_pre)
                if pref_c:
                    generic_png_child_crops.setdefault(sk, set()).add(f"crop_family:{pref_c}")
    cleaned_rels_png: list[dict[str, Any]] = []
    for r in rel_copies:
        if str(r.get("rel_type") or "") == "BAO_GOM":
            sk = str(r.get("src_key") or "")
            dk = str(r.get("dst_key") or "")
            # Drop CayTrong -> generic PhanNhomGiong (prevents maize -> giong_ngan_ngay, millet -> robusta)
            if ent_lbl_pre.get(sk) == "CayTrong" and ent_lbl_pre.get(dk) == "PhanNhomGiong" and _strip_key_prefix(dk) in _GENERIC_PHAN_NHOM_GIONG_KEYS:
                continue
            # Drop generic PhanNhomGiong -> GiongCay if the bucket spans multiple unrelated crop families
            if (
                ent_lbl_pre.get(sk) == "PhanNhomGiong"
                and _strip_key_prefix(sk) in _GENERIC_PHAN_NHOM_GIONG_KEYS
                and len(generic_png_child_crops.get(sk, set())) > 1
            ):
                continue
        cleaned_rels_png.append(r)
    rel_copies = cleaned_rels_png

    non_plant_taxa: list[str] = []
    clusters: list[list[dict[str, Any]]] = []
    clusters_by_bucket: dict[tuple[str, str], list[list[dict[str, Any]]]] = {}
    for ent in ent_copies:
        sub_label = str(ent.get("sub_label") or ent.get("label") or "")
        if _is_non_plant_taxon(ent):
            if str(ent.get("kingdom") or "").lower() in {"", "non_plant"}:
                ent["kingdom"] = "Animalia" if _strip_key_prefix(str(ent.get("entity_key") or "")) in _ANIMALIA_TAXA_KEYS else "non_plant"
            ent["is_plant"] = False
            if not ent.get("vai_tro"):
                ent["vai_tro"] = "phi_thuc_vat"
            ek = str(ent.get("entity_key") or "")
            if ek:
                non_plant_taxa.append(ek)
        elif sub_label == "PhanLoaiSinhHoc" and not ent.get("kingdom"):
            ent["kingdom"] = "Plantae"
            ent["is_plant"] = True

        bkey = _entity_merge_bucket_key(ent, known_genera=known_genera, epithet_to_genus=epithet_to_genus)
        bucket_clusters = clusters_by_bucket.setdefault(bkey, [])
        placed = False
        for cluster in bucket_clusters:
            if can_merge_entities_v60(cluster[0], ent):
                cluster.append(ent)
                placed = True
                break
        if not placed:
            new_cluster = [ent]
            clusters.append(new_cluster)
            bucket_clusters.append(new_cluster)

    merged_entities: list[dict[str, Any]] = []
    key_remap: dict[str, str] = {}
    for cluster in clusters:
        sub_label = str(cluster[0].get("sub_label") or cluster[0].get("label") or "")
        canonical_ten = _canonical_entity_name(sub_label, cluster)
        expected_prefix = f"{sub_label.lower()}:"
        canon_slug = slugify_vi(canonical_ten) if canonical_ten else ""

        def _rep_score(
            m: dict[str, Any],
            _exp: str = expected_prefix,
            _lbl: str = sub_label,
            _cs: str = canon_slug,
        ) -> tuple[int, int, int, int, int]:
            mk = str(m.get("entity_key") or "")
            msuf = _strip_key_prefix(mk)
            lbl_mismatch = 0 if mk.lower().startswith(_exp) else 1
            nhom_non_canon = 0 if (_lbl != "NhomCay" or msuf in CANONICAL_13_NHOM_CAY) else 1
            not_canon_slug = 0 if (_cs and msuf == _cs) else 1
            has_hash = 1 if re.search(r"_[0-9a-f]{4}$", mk) else 0
            return (lbl_mismatch, nhom_non_canon, not_canon_slug, has_hash, len(mk))

        best_rep = min(cluster, key=_rep_score) if len(cluster) > 1 else cluster[0]
        rep = copy.deepcopy(best_rep)
        canonical_key = str(rep.get("entity_key") or "")
        rep["ten"] = canonical_ten
        raw_alias_pool: list[str] = []
        for m in cluster:
            mk = str(m.get("entity_key") or "")
            if mk and canonical_key:
                key_remap[mk] = canonical_key
            for attr_k in ("vai_tro", "kingdom", "rank", "bac", "bac_phan_loai", "loai_giong", "nam_cong_nhan", "ten_khoa_hoc", "plantdb_id"):
                if not rep.get(attr_k) and m.get(attr_k):
                    rep[attr_k] = m[attr_k]
            if isinstance(m.get("is_plant"), bool) and not isinstance(rep.get("is_plant"), bool):
                rep["is_plant"] = m["is_plant"]
            raw_alias_pool.extend(
                [m.get("ten")]
                + list(m.get("aliases") or [])
                + list(m.get("cach_goi") or [])
            )
        alias_pool = _clean_entity_aliases(sub_label, canonical_ten, raw_alias_pool, entity_key=canonical_key)
        rep["aliases"] = alias_pool
        rep["cach_goi"] = list(alias_pool)
        merged_entities.append(rep)

    # Phase 2: Parent-scoped orphan cultivar code merge (CTCR = 0%)
    merged_entities, orphan_merged_count = _parent_scoped_orphan_code_merge(
        merged_entities,
        rel_copies,
        key_remap,
    )
    # Phase 3: Exact-name cross-label collision resolution (keeps F-78 bio/chem guard intact)
    merged_entities, cross_label_merged_count = _resolve_cross_label_collisions(
        merged_entities,
        key_remap,
        rel_copies,
    )
    # Phase 3a: Consolidate NhomCay onto the 13 canonical WikiCrop Main_Page groups
    merged_entities, rel_copies, _nhom_pruned_count = _normalize_nhom_cay_phase(
        merged_entities,
        obs_copies,
        rel_copies,
        key_remap,
    )
    # Apply any transitive key_remap updates to relationships before final dedup
    for r in rel_copies:
        if r.get("src_key") in key_remap:
            r["src_key"] = key_remap[r["src_key"]]
        if r.get("dst_key") in key_remap:
            r["dst_key"] = key_remap[r["dst_key"]]
    # Phase 3b: Final alias hygiene pass + strip hijacked aliases matching another entity's canonical ten
    canon_tens_by_lbl: dict[str, set[str]] = {}
    for e in merged_entities:
        elbl = str(e.get("sub_label") or e.get("label") or "")
        tn = norm_vi_key(str(e.get("ten") or ""))
        if tn:
            canon_tens_by_lbl.setdefault(elbl, set()).add(tn)
    for e in merged_entities:
        elbl = str(e.get("sub_label") or e.get("label") or "")
        eten = str(e.get("ten") or "")
        ek_e = str(e.get("entity_key") or "")
        cleaned_a = _clean_entity_aliases(
            elbl,
            eten,
            list(e.get("aliases") or []) + list(e.get("cach_goi") or []),
            entity_key=ek_e,
        )
        other_tens = canon_tens_by_lbl.get(elbl, set())
        cleaned_a = [a for a in cleaned_a if norm_vi_key(a) not in other_tens or norm_vi_key(a) == norm_vi_key(eten)]
        e["aliases"] = cleaned_a
        e["cach_goi"] = list(cleaned_a)

    # Phase 4: Reclassify pure physiological symptoms mistakenly tagged as SauBenh -> TrieuChung
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") == "SauBenh":
            tn_o = _norm_ortho(str(e.get("ten") or ""))
            if tn_o in _PHYSIO_SYMPTOMS_AS_PEST:
                e["sub_label"] = "TrieuChung"
                e["label"] = "TrieuChung"

    canonical_name_by_key = {
        str(e.get("entity_key") or ""): str(e.get("ten") or "")
        for e in merged_entities
        if e.get("entity_key")
    }
    canonical_label_by_key = {
        str(e.get("entity_key") or ""): str(e.get("sub_label") or e.get("label") or "")
        for e in merged_entities
        if e.get("entity_key")
    }

    def _rk(k: Any) -> Any:
        if isinstance(k, str) and k in key_remap:
            return key_remap[k]
        return k

    for obs in obs_copies:
        for field in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            if obs.get(field):
                obs[field] = _rk(obs[field])
        tk = str(obs.get("trait_key") or "")
        if tk and tk in canonical_name_by_key and canonical_name_by_key[tk]:
            old_attr = str(obs.get("attribute_canonical") or obs.get("trait_name") or "").strip()
            new_attr = canonical_name_by_key[tk]
            if old_attr and new_attr and old_attr.lower() != new_attr.lower() and old_attr.lower().startswith(new_attr.lower()):
                mod = old_attr[len(new_attr):].strip()
                if mod and not obs.get("stage_name") and not obs.get("qualifier_context"):
                    obs["qualifier_context"] = mod
            obs["attribute_canonical"] = new_attr
            obs["trait_name"] = new_attr
        sk = str(obs.get("subject_key") or "")
        if sk and sk in canonical_name_by_key and canonical_name_by_key[sk]:
            obs["subject_name"] = canonical_name_by_key[sk]
        if sk and sk in canonical_label_by_key and canonical_label_by_key[sk]:
            obs["subject_label"] = canonical_label_by_key[sk]
        bk = str(obs.get("baseline_subject_key") or "")
        if bk and bk in canonical_name_by_key and canonical_name_by_key[bk]:
            obs["baseline_subject_name"] = canonical_name_by_key[bk]
        for list_field in (
            "target_pest_keys",
            "product_keys",
            "active_ingredient_keys",
            "avoid_material_keys",
            "condition_keys",
            "location_keys",
            "concept_keys",
        ):
            if isinstance(obs.get(list_field), list):
                remapped = list(dict.fromkeys(_rk(x) for x in obs[list_field] if x))
                if list_field in ("product_keys", "active_ingredient_keys", "avoid_material_keys"):
                    remapped = [
                        x for x in remapped
                        if canonical_label_by_key.get(str(x), "") in {"SanPhamVatTu", "HoatChatDuongChat"}
                    ]
                obs[list_field] = remapped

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
        if src in canonical_label_by_key:
            rel["src_label"] = canonical_label_by_key[src]
        if dst in canonical_label_by_key:
            rel["dst_label"] = canonical_label_by_key[dst]
        # Drop invalid edges produced by reclassification (e.g. BAO_GOM CayTrong->CayTrong, DOI_CHUNG_VOI->PhanLoaiSinhHoc)
        if rtype == "BAO_GOM" and rel.get("src_label") == "CayTrong" and rel.get("dst_label") == "CayTrong":
            continue
        if rtype == "DOI_CHUNG_VOI" and rel.get("dst_label") == "PhanLoaiSinhHoc":
            continue
        dedup_rels.append(rel)

    # Phase 4b: Prune long/sentence GiaiDoanSinhTruong entities (>60 chars or ';' / '. ')
    pruned_stage_keys: set[str] = set()
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") == "GiaiDoanSinhTruong":
            tn = str(e.get("ten") or "").strip()
            if len(tn) > 60 or ";" in tn or ". " in tn:
                pruned_stage_keys.add(str(e.get("entity_key") or ""))
    if pruned_stage_keys:
        for obs in obs_copies:
            stk = str(obs.get("stage_key") or "")
            if stk in pruned_stage_keys:
                if not obs.get("timing_text") and obs.get("stage_name"):
                    obs["timing_text"] = obs["stage_name"]
                obs["stage_key"] = ""
        dedup_rels = [
            r for r in dedup_rels
            if str(r.get("src_key") or "") not in pruned_stage_keys and str(r.get("dst_key") or "") not in pruned_stage_keys
        ]
        merged_entities = [e for e in merged_entities if str(e.get("entity_key") or "") not in pruned_stage_keys]

    # Phase 4c: Prune non-material garbage SanPhamVatTu nodes ONLY referenced by avoid_material_keys
    avoid_only_refs: set[str] = set()
    non_avoid_refs: set[str] = set()
    for obs in obs_copies:
        for k in obs.get("avoid_material_keys") or []:
            if k:
                avoid_only_refs.add(str(k))
        for fld in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            v = obs.get(fld)
            if v:
                non_avoid_refs.add(str(v))
        for lf in ("target_pest_keys", "product_keys", "active_ingredient_keys", "condition_keys", "location_keys", "concept_keys"):
            for k in obs.get(lf) or []:
                if k:
                    non_avoid_refs.add(str(k))
    for r in dedup_rels:
        if r.get("src_key"):
            non_avoid_refs.add(str(r["src_key"]))
        if r.get("dst_key"):
            non_avoid_refs.add(str(r["dst_key"]))
    pruned_avoid_keys: set[str] = set()
    for e in merged_entities:
        ek = str(e.get("entity_key") or "")
        if (
            str(e.get("sub_label") or e.get("label") or "") == "SanPhamVatTu"
            and ek in avoid_only_refs
            and ek not in non_avoid_refs
            and _is_non_material_avoid_garbage(str(e.get("ten") or ""))
        ):
            pruned_avoid_keys.add(ek)
    if pruned_avoid_keys:
        for obs in obs_copies:
            if isinstance(obs.get("avoid_material_keys"), list):
                obs["avoid_material_keys"] = [k for k in obs["avoid_material_keys"] if str(k) not in pruned_avoid_keys]
        merged_entities = [e for e in merged_entities if str(e.get("entity_key") or "") not in pruned_avoid_keys]

    # Mark non-plant taxa linked from SauBenh (e.g., Pyralidae, Gracillariidae) so they stay out of plant taxonomy
    ent_by_final_key = {str(e.get("entity_key") or ""): e for e in merged_entities if e.get("entity_key")}
    for rel in dedup_rels:
        if str(rel.get("rel_type") or "") != "THUOC_PHAN_LOAI":
            continue
        s_ent = ent_by_final_key.get(str(rel.get("src_key") or ""))
        d_ent = ent_by_final_key.get(str(rel.get("dst_key") or ""))
        if s_ent and d_ent and s_ent.get("sub_label") == "SauBenh" and d_ent.get("sub_label") == "PhanLoaiSinhHoc":
            d_ent["kingdom"] = "Animalia"
            d_ent["is_plant"] = False
            d_ent["vai_tro"] = "phi_thuc_vat"
            dk = str(d_ent.get("entity_key") or "")
            if dk and dk not in non_plant_taxa:
                non_plant_taxa.append(dk)

    conflict_count = mark_conflicts_v60(obs_copies)
    rel_metrics = _compute_reliability_metrics(merged_entities, obs_copies, dedup_rels)
    return {
        "entities": merged_entities,
        "observations": obs_copies,
        "relationships": dedup_rels,
        "key_remap": key_remap,
        "conflict_count": conflict_count,
        "non_plant_taxa": non_plant_taxa,
        "orphan_merged_count": orphan_merged_count,
        "cross_label_merged_count": cross_label_merged_count,
        **rel_metrics,
    }

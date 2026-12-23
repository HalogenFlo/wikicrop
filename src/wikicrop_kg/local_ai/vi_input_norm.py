"""Tiền xử lý tất định tiếng Việt cho AI Local: giải mã Telex an toàn & khôi phục dấu theo từ điển KG."""

from __future__ import annotations

import re
import unicodedata

# Safe agronomic & safety phrase restoration table (multi-word & unambiguous domain bigrams/trigrams)
_CORE_DOMAIN_PHRASES: dict[str, str] = {
    "bi cam": "bị cấm",
    "co bi cam": "có bị cấm",
    "da bi cam": "đã bị cấm",
    "cam su dung": "cấm sử dụng",
    "thuoc cam": "thuốc cấm",
    "hoat chat": "hoạt chất",
    "phong tru": "phòng trừ",
    "phong benh": "phòng bệnh",
    "sau benh": "sâu bệnh",
    "benh dao on": "bệnh đạo ôn",
    "dao on": "đạo ôn",
    "benh bac la": "bệnh bạc lá",
    "bac la": "bạc lá",
    "benh phan trang": "bệnh phấn trắng",
    "benh nut than xi mu": "bệnh nứt thân xì mủ",
    "nut than xi mu": "nứt thân xì mủ",
    "benh heo xanh": "bệnh héo xanh",
    "benh than thu": "bệnh thán thư",
    "benh suong mai": "bệnh sương mai",
    "vang la thoi re": "vàng lá thối rễ",
    "benh vang la thoi re": "bệnh vàng lá thối rễ",
    "dom la vi khuan": "đốm lá vi khuẩn",
    "benh dom la vi khuan": "bệnh đốm lá vi khuẩn",
    "bi gi sat": "bị gỉ sắt",
    "bi benh gi sat": "bị bệnh gỉ sắt",
    "gi sat": "gỉ sắt",
    "xu li": "xử lý",
    "sau duc than": "sâu đục thân",
    "sau duc qua": "sâu đục quả",
    "ray nau": "rầy nâu",
    "nang suat": "năng suất",
    "thoi gian sinh truong": "thời gian sinh trưởng",
    "sinh truong": "sinh trưởng",
    "chieu cao cay con": "chiều cao cây con",
    "chieu cao cay": "chiều cao cây",
    "ky thuat trong": "kỹ thuật trồng",
    "ky thuat canh tac": "kỹ thuật canh tác",
    "ky thuat": "kỹ thuật",
    "bnhiu": "bao nhiêu",
    "bnh": "bao nhiêu",
    "co hop phap": "có hợp pháp",
    "hop phap": "hợp pháp",
    "cung ho": "cùng họ",
    "khoang cach trong": "khoảng cách trồng",
    "khoang cach": "khoảng cách",
    "bao lau": "bao lâu",
    "baa lau": "bao lâu",
    "co trai": "có trái",
    "ra trai": "ra trái",
    "canh tac": "canh tác",
    "bon phan": "bón phân",
    "thu hoach": "thu hoạch",
    "so sanh": "so sánh",
    "tong quan": "tổng quan",
    "tong hop": "tổng hợp",
    "phan loai": "phân loại",
    "ho thuc vat": "họ thực vật",
    "nhom cay trong": "nhóm cây trồng",
    "cay trong": "cây trồng",
    "giong lua": "giống lúa",
    "giong cay": "giống cây",
    "cac loai benh": "các loại bệnh",
    "can luu y": "cần lưu ý",
    "bao nhieu ngay": "bao nhiêu ngày",
    "bao nhieu": "bao nhiêu",
    "bao nhiu": "bao nhiêu",
    "dc ko": "được không",
    "dc k": "được không",
    "het k": "hết không",
    "co k": "có không",
    "xu ly sao": "xử lý sao",
    "xu li sao": "xử lý sao",
    "phun thuoc gi": "phun thuốc gì",
    "phong thuoc gi": "phòng thuốc gì",
    "tri bang thuoc gi": "trị bằng thuốc gì",
    "thuoc gi": "thuốc gì",
    "dung thuoc": "dùng thuốc",
    "tri benh": "trị bệnh",
    "dac tri": "đặc trị",
    "khang benh": "kháng bệnh",
    "chiu man": "chịu mặn",
    "chiu han": "chịu hạn",
    "viet nam": "Việt Nam",
    "ben tre": "Bến Tre",
    "soc trang": "Sóc Trăng",
    "buoi da xanh": "bưởi da xanh",
    "sau rieng": "sầu riêng",
    "mit thai": "Mít Thái",
    "du du": "đu đủ",
    "dau xanh": "đậu xanh",
    "man tam hoa": "Mận Tam Hoa",
    "khoai tay": "khoai tây",
    "khoai lang": "khoai lang",
    "dua hau": "dưa hấu",
    "dau tuong": "đậu tương",
    "nong nghiep": "nông nghiệp",
    "ngu coc": "ngũ cốc",
    "luong thuc": "lương thực",
    "cay an qua": "cây ăn quả",
    "cay lay cu": "cây lấy củ",
    "cay ho dau": "cây họ đậu",
    "cay co mui": "cây có múi",
    "cay cong nghiep ngan ngay": "cây công nghiệp ngắn ngày",
    "cay cong nghiep dai ngay": "cây công nghiệp dài ngày",
    "tb bao nhiu": "trung bình bao nhiêu",
    "tb bao nhieu": "trung bình bao nhiêu",
    "nang suat tb": "năng suất trung bình",
    "trong bn m": "trồng bao nhiêu m",
    "bn m": "bao nhiêu mét",
    "vu nao": "vụ nào",
    "de lam": "dễ làm",
    "can gi": "cần gì",
    "de ban": "dễ bán",
    "co cao": "có cao",
    "may ngay": "mấy ngày",
    "giong nao": "giống nào",
    "thuoc bvtv": "thuốc BVTV",
    "luan canh": "luân canh",
    "xen canh": "xen canh",
    "goc ghep": "gốc ghép",
    "nguon goc": "nguồn gốc",
    "xuat xu": "xuất xứ",
    "tren lua": "trên lúa",
    "cay lua": "cây lúa",
    "trong lua": "trồng lúa",
    "hieu qua nhat": "hiệu quả nhất",
    "may nam": "mấy năm",
    "benh xi mu": "bệnh xì mủ",
    "xi mu": "xì mủ",
    "sau rien": "sầu riêng",
    "va nang suat": "và năng suất",
}

# Unambiguous single-syllable Telex -> Vietnamese tone/vowel restoration (only fired when Telex cue exists)
_TELEX_COMMON_WORDS: dict[str, str] = {
    "beenhj": "bệnh",
    "beenh": "bênh",
    "benhj": "bệnh",
    "ddao": "đạo",
    "ddaaoj": "đạo",
    "daoj": "đạo",
    "ddaoj": "đạo",
    "oon": "ôn",
    "treen": "trên",
    "luua": "lúa",
    "luas": "lúa",
    "luass": "lúa",
    "gi": "gì",
    "phung": "phòng",
    "phongs": "phóng",
    "phongf": "phòng",
    "truowngf": "trường",
    "truowng": "trương",
    "thuocs": "thuốc",
    "thuoocs": "thuốc",
    "naang": "năng",
    "suats": "suất",
    "suast": "suất",
    "suatj": "suất",
    "xuat": "xuất",
    "bao nhiu": "bao nhiêu",
    "nhiu": "nhiêu",
    "rieg": "riêng",
    "rieeng": "riêng",
    "giongs": "giống",
    "gioongs": "giống",
    "caay": "cây",
    "trongf": "trồng",
    "troongf": "trồng",
    "dduowcj": "được",
    "khoong": "không",
    "nhieefu": "nhiều",
    "truowngs": "trướng",
    "ddatj": "đạt",
    "ngayf": "ngày",
    "daau": "đậu",
    "daauj": "đậu",
    "ddaauj": "đậu",
    "thif": "thì",
    "bij": "bị",
    "gir": "gỉ",
    "sats": "sắt",
    "xur": "xử",
    "lis": "lý",
    "lys": "lý",
}

_TELEX_CUE_RE = re.compile(
    r"(?:^dd|aa|ee|oo|aw|ow|uw|[aeiouy][sfrxj]$|[aeiouy][a-z]{0,2}[sfrxj]$)",
    re.IGNORECASE,
)
_VOWEL_BASE_MAP: dict[str, str] = {
    "aa": "â",
    "ee": "ê",
    "oo": "ô",
    "aw": "ă",
    "ow": "ơ",
    "uw": "ư",
    "uow": "ươ",
    "uu": "ú",
}
_TONE_TABLE: dict[str, dict[str, str]] = {
    "a": {"s": "á", "f": "à", "r": "ả", "x": "ã", "j": "ạ"},
    "ă": {"s": "ắ", "f": "ằ", "r": "ẳ", "x": "ẵ", "j": "ặ"},
    "â": {"s": "ấ", "f": "ầ", "r": "ẩ", "x": "ẫ", "j": "ậ"},
    "e": {"s": "é", "f": "è", "r": "ẻ", "x": "ẽ", "j": "ẹ"},
    "ê": {"s": "ế", "f": "ề", "r": "ể", "x": "ễ", "j": "ệ"},
    "i": {"s": "í", "f": "ì", "r": "ỉ", "x": "ĩ", "j": "ị"},
    "o": {"s": "ó", "f": "ò", "r": "ỏ", "x": "õ", "j": "ọ"},
    "ô": {"s": "ố", "f": "ồ", "r": "ổ", "x": "ỗ", "j": "ộ"},
    "ơ": {"s": "ớ", "f": "ờ", "r": "ở", "x": "ỡ", "j": "ợ"},
    "u": {"s": "ú", "f": "ù", "r": "ủ", "x": "ũ", "j": "ụ"},
    "ư": {"s": "ứ", "f": "ừ", "r": "ử", "x": "ữ", "j": "ự"},
    "y": {"s": "ý", "f": "ỳ", "r": "ỷ", "x": "ỹ", "j": "ỵ"},
}
_NON_TELEX_WORDS = frozenset({
    "paraquat", "fipronil", "azoxystrobin", "imidacloprid", "regent", "amistar",
    "chlorpyrifos", "glyphosate", "carbendazim", "mancozeb", "tricyclazole",
    "citrus", "maxima", "rutaceae", "oryza", "sativa", "zea", "mays", "solanum",
    "wikicrop", "neo4j", "graphrag", "baby", "superex", "kohlrabi", "robusta", "arabica",
    "brix", "kcal", "ph", "npk", "ec", "sc", "wp", "wg", "sl", "wdg",
    "trai", "phai", "cay", "may", "bay", "nay", "hay", "day", "tay", "lay", "gay",
    "cho", "nha", "sau", "rau", "dau", "mau", "lau", "cau", "bao", "cao", "dao", "sao",
    "hao", "nao", "vao", "lao", "tao", "mao", "trao", "giao", "thao", "chao",
    "hai", "vai", "mai", "lai", "tai", "sai", "dai", "gai", "cai", "bai", "loi",
    "coi", "doi", "noi", "toi", "voi", "moi", "boi", "goi", "hoi", "soi", "roi",
    "cua", "lua", "mua", "dua", "vua", "nua", "chua", "thua", "xua", "buoi", "cuoi",
    "muoi", "nuoi", "tuoi", "duoi", "ruoi", "suoi", "quả", "hoa", "toa", "loa", "xoa",
    "can", "ban", "man", "lan", "tan", "san", "han", "nam", "tam", "lam", "cam", "dam",
    "ham", "sam", "tram", "khong", "trong", "bong", "cong", "dong", "hong", "long",
    "mong", "nong", "phong", "song", "tong", "vong", "xong", "con", "bon", "don", "gon",
    "hon", "lon", "mon", "non", "son", "ton", "von", "loai", "khoai", "ngoai", "xoai",
    "thang", "mang", "nang", "sang", "tang", "vang", "bang", "cang", "dang", "gang",
    "hang", "lang", "rang", "quang", "hoang", "khoang", "thoi", "khoi", "troi", "choi",
    "tren", "nhanh", "xanh", "canh", "danh", "hanh", "lanh", "manh", "sanh", "thanh",
    "chinh", "dinh", "hinh", "kinh", "linh", "minh", "ninh", "sinh", "tinh", "vinh",
    "phun", "nhung", "chung", "cung", "dung", "hung", "khung", "lung", "mung", "nung",
    "sung", "trung", "tung", "vung", "xung", "quanh", "suat", "nhiet", "hieu",
    "tieu", "dieu", "kieu", "lieu", "mieu", "nieu", "sieu", "chieu", "nhieu", "thieu",
    "ben", "den", "gen", "hen", "ken", "len", "men", "nen", "ren", "sen", "ten", "ven",
    "xen", "kem", "nem", "sem", "tem", "xem", "dem", "gio", "nho", "tho",
    "kho", "tro", "nhu", "chu", "thu", "khu", "tru", "phu", "chi", "khi", "thi", "ghi",
    "nhi", "tri", "phi", "qua", "sua", "bia", "chia", "kia", "mia", "nia", "pia", "tia",
    "via", "xia", "gia", "cha", "kha", "pha", "tha", "tra", "xay", "ray", "bi", "di", "ki", "li", "mi", "ni", "pi", "ri", "si", "ti", "vi", "xi", "gi",
    "co", "do", "go", "ho", "lo", "mo", "no", "po", "ro", "so", "to", "vo", "xo", "bo",
    "bu", "cu", "du", "gu", "hu", "lu", "mu", "nu", "pu", "ru", "su", "tu", "vu", "xu",
    "ba", "ca", "da", "ga", "ha", "la", "ma", "na", "pa", "ra", "sa", "ta", "va", "xa",
    "be", "ce", "de", "ge", "he", "ke", "le", "me", "ne", "pe", "re", "se", "te", "ve",
    "xe", "an", "in", "on", "un", "at", "it", "ot", "ut", "et", "ai", "oi", "ui", "au",
    "eu", "iu", "ou", "ao", "eo", "io", "ua", "ue", "ya", "the", "and", "for", "with", "not", "yes", "api", "sql", "csv", "pdf", "kg",
    "ngay", "nuoc", "duoc", "truoc", "muon", "vuon",
    "ruong", "luong", "huong", "suong", "tuong", "duong", "phuong", "thuong", "chuong",
    "truong", "muc", "luc", "cuc", "duc", "guc", "huc", "nuc", "phuc", "ruc",
    "suc", "thuc", "truc", "tuc", "vuc", "xuc", "goc", "boc", "coc", "doc", "hoc",
    "loc", "moc", "noc", "poc", "roc", "soc", "toc", "voc", "xoc", "khoc", "nhoc",
    "thoc", "troc", "chot", "dot", "got", "hot", "lot", "mot", "rot", "sot",
    "tot", "vot", "xot", "ngot", "nhot", "thot", "trot", "bot", "cot", "hat", "bat",
    "cat", "dat", "gat", "lat", "mat", "nat", "pat", "rat", "sat", "tat", "vat", "xat",
    "chat", "khat", "nhat", "phat", "that", "trat", "xuat", "luat", "khau", "chay",
    "thay", "phay", "nhay", "vui", "mui", "bui", "cui", "dui", "gui", "hui",
    "lui", "nui", "rui", "sui", "tui", "xui", "ngo", "xao", "yeu", "ieu", "uoi", "uoc", "uon", "uot", "uop", "uom", "uan", "uat", "uay",
    "oai", "oay", "oat", "oan", "oang", "oach", "oac", "oam", "oap",
    "thich", "kich", "lich", "mich", "nich", "rich", "sich",
    "tich", "vich", "xich", "bich", "dich", "gich", "hich", "phang", "trang",
    "giua", "kham", "kiem", "tiem", "niem",
    "diem", "chiem", "nhiem", "thiem", "xiem", "viem", "lien", "mien", "nien", "pien",
    "rien", "sien", "tien", "vien", "xien", "bien", "dien", "gien", "hien", "kien",
    "chien", "khien", "nhien", "phien", "thien", "trien", "xuyen", "tuyen", "duyen",
    "huyen", "luyen", "nguyen", "quyen", "ruyen", "suyen", "truyen", "chuyen",
    "khuyen", "thuyen", "hoat", "toan", "doan", "goan", "hoan", "loan", "moan",
    "noan", "soan", "xoan", "chuan", "thuan", "tuan", "duan", "huan", "luan", "nuan",
    "quan", "ruan", "suan", "xuan", "ngu",
    "xam", "gam", "bam", "pam", "ram",
    "vam", "cham", "nham", "pham", "tham", "nhang",
    "chang", "khang", "giang", "phoi", "nhoi",
    "gioi", "luoi", "xuoi", "chuoi", "khuoi", "nguoi", "bieu", "cieu", "gieu",
    "vieu", "xieu", "khieu", "phieu", "trieu", "y", "a", "o", "u", "e", "i",
})


def _strip_accents_plain(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _apply_tone(syllable: str, tone: str) -> str:
    """Place Vietnamese tone mark onto the canonical vowel in `syllable`."""
    vowels = [(i, ch) for i, ch in enumerate(syllable) if ch in _TONE_TABLE]
    if not vowels:
        return syllable
    # Prefer modified vowel (ê, ơ, ô, â, ă, ư)
    for i, ch in vowels:
        if ch in {"ê", "ơ", "ô", "â", "ă", "ư"} and tone in _TONE_TABLE[ch]:
            return syllable[:i] + _TONE_TABLE[ch][tone] + syllable[i + 1 :]
    if len(vowels) == 1:
        i, ch = vowels[0]
        return syllable[:i] + _TONE_TABLE[ch][tone] + syllable[i + 1 :]
    # Skip leading 'u' in 'qu' or 'i' in 'gi'
    filtered = [
        (i, ch)
        for i, ch in vowels
        if not (i == 1 and ch == "u" and syllable[0] == "q")
        and not (i == 1 and ch == "i" and syllable[0] == "g" and len(vowels) > 1)
    ]
    target_i, target_ch = (filtered[0] if len(filtered) == 1 else (filtered[-2] if syllable[-1] in "aeiouy" and len(filtered) >= 2 else filtered[-1]))
    return syllable[:target_i] + _TONE_TABLE[target_ch][tone] + syllable[target_i + 1 :]


def _decode_telex_token(tok: str) -> str:
    """Safely decode a single Vietnamese Telex token without corrupting codes/scientific names/English."""
    if not tok or not tok.isalpha() or len(tok) < 2 or len(tok) > 9:
        return tok
    if any(ord(c) > 127 for c in tok):
        return tok
    low = tok.lower()
    if low in _TELEX_COMMON_WORDS:
        return _TELEX_COMMON_WORDS[low]
    if low in _NON_TELEX_WORDS:
        return tok
    if not _TELEX_CUE_RE.search(low):
        return tok
    # Avoid touching words with consonants/digraphs typical of Latin/English/pesticide names
    if any(ch in low for ch in ("z", "w")) and not re.search(r"[aou]w", low):
        return tok
    if "f" in low and not low.endswith("f"):
        return tok
    if "j" in low and not low.endswith("j"):
        return tok
    if "s" in low and not low.endswith("s") and not low.startswith("s"):
        return tok
    if re.search(
        r"(?:ae|oe|ps|cs|st|ct|pt|rt|nt|lt|sp|sc|pr|br|cr|dr|fr|gr|pl|bl|cl|fl|gl|kl|sl|sm|sn|sw|tw|wr|rh|sh|ck|tz|zz|ll|ss|tt|rr|nn|mm|pp|cc|dd$)",
        low,
    ):
        return tok

    work = low
    tone = ""
    if work.endswith(("s", "f", "r", "x", "j")) and len(work) >= 3:
        tone = work[-1]
        work = work[:-1]
    if work.startswith("dd"):
        work = "đ" + work[2:]
    for pat, rep in _VOWEL_BASE_MAP.items():
        if pat in work:
            work = work.replace(pat, rep, 1)
    if tone:
        work = _apply_tone(work, tone)
    # Only accept if decoding actually changed the string to valid Vietnamese
    return work if work != low else tok


def normalize_vietnamese_input(
    query: str,
    entity_accent_map: dict[str, str] | None = None,
) -> str:
    """Tiền xử lý tất định: (1) giải mã Telex từng âm tiết an toàn, (2) khôi phục dấu cụm từ từ điển KG + nông học."""
    raw = re.sub(r"\s+", " ", (query or "").strip())
    if not raw:
        return ""

    # Preserve codes/punctuation by splitting on whitespace while keeping trailing punctuation attached cleanly
    has_vi_accents = any(ord(c) > 127 for c in raw)
    tokens = raw.split(" ")
    decoded_tokens: list[str] = []
    prev_was_title_ascii = False
    for tok in tokens:
        m = re.match(r"^([^\wÀ-ỹĐđ]*)([\wÀ-ỹĐđ-]+)([^\wÀ-ỹĐđ]*)$", tok)
        if not m:
            decoded_tokens.append(tok)
            prev_was_title_ascii = False
            continue
        lead, core, trail = m.groups()
        core_low = core.lower()
        cur_is_title_ascii = bool(
            core.isascii() and core.isalpha() and core[0].isupper() and any(ch.islower() for ch in core[1:])
        )
        # Protect alphanumeric cultivar/dosage codes (ST25, OM5451, 50EC, VND95-20)
        if any(ch.isdigit() for ch in core) or "-" in core:
            decoded_tokens.append(tok)
            prev_was_title_ascii = False
            continue
        # Protect ALL-CAPS acronyms (NPK, BVTV, KG, DONA)
        if core.isupper():
            decoded_tokens.append(tok)
            prev_was_title_ascii = False
            continue
        # Protect TitleCase scientific/Latin/proper names inside already-accented Vietnamese sentences (e.g. Aegilops, Marabel)
        if has_vi_accents and cur_is_title_ascii:
            decoded_tokens.append(tok)
            prev_was_title_ascii = not any(ch in ",;.?!)" for ch in trail)
            continue
        # Protect lowercase Latin species epithets following a genus name (e.g. napus in Brassica napus)
        if prev_was_title_ascii and core.isascii() and core.isalpha():
            decoded_tokens.append(tok)
            prev_was_title_ascii = False
            continue
        # Protect common Latin/scientific suffixes even when standalone (e.g. napus, sativa, comosus, indicum)
        if (
            core.isascii()
            and core.isalpha()
            and len(core) >= 4
            and core_low not in _TELEX_COMMON_WORDS
            and re.search(r"(?:us|is|es|os|as|um|ae|ii)$", core_low)
        ):
            decoded_tokens.append(tok)
            prev_was_title_ascii = cur_is_title_ascii and not any(ch in ",;.?!)" for ch in trail)
            continue
        # Inside an already-accented Vietnamese sentence, never blindly decode a single trailing tone key (s/f/r/x/j)
        if (
            has_vi_accents
            and core_low not in _TELEX_COMMON_WORDS
            and not re.search(r"(?:^dd|aa|ee|oo|aw|ow|uw)", core_low)
        ):
            decoded_tokens.append(tok)
            prev_was_title_ascii = cur_is_title_ascii and not any(ch in ",;.?!)" for ch in trail)
            continue
        dec = _decode_telex_token(core)
        decoded_tokens.append(f"{lead}{dec}{trail}")
        prev_was_title_ascii = cur_is_title_ascii and not any(ch in ",;.?!)" for ch in trail)

    text = " ".join(decoded_tokens)
    # Build merged phrase map (dynamic KG entity map + core agronomic/safety phrases, longest match first)
    merged: dict[str, str] = dict(_CORE_DOMAIN_PHRASES)
    if entity_accent_map:
        for k_ascii, v_canon in entity_accent_map.items():
            kn = re.sub(r"\s+", " ", _strip_accents_plain(k_ascii).lower()).strip()
            if len(kn) >= 4 and " " in kn:
                merged.setdefault(kn, v_canon)

    # Greedy longest-phrase accent restoration on folded positions (preserving original words when already accented differently)
    words = text.split(" ")
    folded = [_strip_accents_plain(re.sub(r"^[^\w]+|[^\w]+$", "", w)).lower() for w in words]
    max_span = min(5, max((len(k.split()) for k in merged), default=1))
    i = 0
    out_words: list[str] = []
    while i < len(words):
        replaced = False
        for span in range(min(max_span, len(words) - i), 1, -1):
            # Only restore if at least one word in the span is currently unaccented ASCII
            span_words = words[i : i + span]
            if all(any(ord(c) > 127 for c in w) for w in span_words):
                continue
            cand_key = " ".join(folded[i : i + span])
            canon = merged.get(cand_key)
            if not canon:
                continue
            # Keep trailing punctuation from the last word in the span
            m_lead = re.match(r"^([^\wÀ-ỹĐđ]*)", span_words[0])
            m_trail = re.search(r"([^\wÀ-ỹĐđ]*)$", span_words[-1])
            lead_p = m_lead.group(1) if m_lead else ""
            trail_p = m_trail.group(1) if m_trail else ""
            out_words.append(f"{lead_p}{canon}{trail_p}")
            i += span
            replaced = True
            break
        if not replaced:
            out_words.append(words[i])
            i += 1

    result = re.sub(r"\s+", " ", " ".join(out_words)).strip()
    # Final safety pass: ensure `"bi cam"` -> `"bị cấm"` even if preceded by already-accented `"có"`
    result = re.sub(r"(?<!\w)bi cam(?!\w)", "bị cấm", result, flags=re.IGNORECASE)
    result = re.sub(r"(?<!\w)có bi cấm(?!\w)", "có bị cấm", result, flags=re.IGNORECASE)
    result = re.sub(
        r"(?<!\w)bi\s+(bệnh|gỉ\s+sắt|rỉ\s+sắt|đạo\s+ôn|khô\s+vằn|bạc\s+lá|thán\s+thư|phấn\s+trắng|xì\s+mủ|sâu|rầy)",
        r"bị \1",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(r"(?<!\w)(?:bao nhiu|bnhiu|bnh)(?!\w)", "bao nhiêu", result, flags=re.IGNORECASE)
    # Chuẩn hóa tổng quát viết tắt 'bn' kèm phục hồi dấu chuẩn cho đơn vị / danh từ đếm được
    _bn_unit_accents = {
        "ngay": "ngày",
        "thang": "tháng",
        "nam": "năm",
        "tan": "tấn",
        "ta": "tạ",
        "cay": "cây",
        "hat": "hạt",
        "qua": "quả",
        "trai": "trái",
        "lit": "lít",
        "lan": "lần",
        "vu": "vụ",
        "tuan": "tuần",
        "do": "độ",
        "tien": "tiền",
        "la": "lá",
        "doi": "đời",
        "dot": "đốt",
    }

    def _replace_bn_unit(match: re.Match[str]) -> str:
        raw_u = match.group(1)
        u_low = raw_u.lower()
        return f"bao nhiêu {_bn_unit_accents.get(u_low, raw_u)}"

    result = re.sub(
        r"\bbn\s+(ngày|ngay|tháng|thang|năm|nam|tấn|tan|tạ|ta|kg|g|m2|m|cm|mm|cây|cay|hạt|hat|quả|qua|trái|trai|lít|lit|lần|lan|vụ|vu|tuần|tuan|độ|do|ph|tiền|tien|ha|đời|doi|đốt|dot|lá|la)(?![A-Za-zÀ-ỹĐđ])",
        _replace_bn_unit,
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"\b(trồng|cao|dài|nặng|giá|cách|tốn|mất|đạt)\s+bn(?=\s*[?,.!]|$)",
        r"\1 bao nhiêu",
        result,
        flags=re.IGNORECASE,
    )
    # Chỉ đổi 'bn' cuối câu sang 'bao nhiêu' khi không phải đại từ 'bạn' đi sau tiếng lóng (vd 'z bn', 'vậy bn', 'nha bn')
    result = re.sub(
        r"(\S+)\s+bn(?=\s*[?,.!]|$)",
        lambda m: (
            m.group(0)
            if m.group(1).lower() in {"z", "zậy", "vậy", "ơi", "oi", "nha", "nhé", "nhe", "hen", "hả", "ha", "ơn", "on", "chào", "chao", "hỏi", "hoi", "giúp", "giup"}
            else f"{m.group(1)} bao nhiêu"
        ),
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(r"\b(?:xịt|xit)\s+thuốc\s+j\b", "xịt thuốc gì", result, flags=re.IGNORECASE)
    result = re.sub(r"\bthuoc\s+j\b", "thuốc gì", result, flags=re.IGNORECASE)
    result = re.sub(r"\bthuốc\s+j\b", "thuốc gì", result, flags=re.IGNORECASE)
    result = re.sub(r"\b(?:baa|bâ)\s+lau\b", "bao lâu", result, flags=re.IGNORECASE)
    result = re.sub(r"\b(?:tan|tấn)\s+ha\b", "tấn/ha", result, flags=re.IGNORECASE)
    result = re.sub(r"\b(?:ta|tạ)\s+ha\b", "tạ/ha", result, flags=re.IGNORECASE)
    result = re.sub(r"\bkg\s+ha\b", "kg/ha", result, flags=re.IGNORECASE)
    result = re.sub(
        r"\b(thuoc|thuốc|bị|bi|là|la|làm|lam|trị|tri|phun|xịt|xit)\s+ji\b",
        r"\1 gì",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(r"\bji(?=\s*[?!.,]|$)", "gì", result, flags=re.IGNORECASE)
    result = re.sub(r"\bnhu\s+nao\b", "như thế nào", result, flags=re.IGNORECASE)
    result = re.sub(r"\bnhư\s+nào\b", "như thế nào", result, flags=re.IGNORECASE)
    result = re.sub(r"(?<!\w)tgst(?!\w)", "thời gian sinh trưởng", result, flags=re.IGNORECASE)
    result = re.sub(r"(?<!\w)wikipcrop(?!\w)", "WikiCrop", result, flags=re.IGNORECASE)
    if (not has_vi_accents) or re.search(
        r"(?<!\w)(?:tgst|thời gian sinh trưởng|bn|bao nhiêu|tấn|tạ|ha|khac nhau|khác nhau)(?!\w)",
        raw,
        re.IGNORECASE,
    ):
        result = re.sub(r"(?<!\w)ns(?!\w)", "năng suất", result, flags=re.IGNORECASE)
    if not any(ord(c) > 127 for c in raw):
        result = re.sub(r"\bvs\b", "và", result, flags=re.IGNORECASE)
    return result

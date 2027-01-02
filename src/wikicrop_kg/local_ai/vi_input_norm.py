"""Tiền xử lý tất định tiếng Việt cho AI Local: giải mã Telex an toàn & khôi phục dấu theo từ điển KG."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

_VI_LEXICON_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "vi_normalization_lexicon.json"


@lru_cache(maxsize=1)
def load_vi_normalization_lexicon() -> dict[str, Any]:
    """Load versioned Vietnamese agronomic normalization lexicons from ontology JSON."""
    if not _VI_LEXICON_PATH.is_file():
        return {}
    try:
        payload = json.loads(_VI_LEXICON_PATH.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.getLogger(__name__).warning("Could not load Vietnamese normalization lexicon: %s", exc)
        return {}


_LEXICON = load_vi_normalization_lexicon()

# Loaded dynamically from data/ontology/vi_normalization_lexicon.json
_CORE_DOMAIN_PHRASES: dict[str, str] = {
    str(k): str(v) for k, v in (_LEXICON.get("core_domain_phrases") or {}).items()
}
_TELEX_COMMON_WORDS: dict[str, str] = {
    str(k): str(v) for k, v in (_LEXICON.get("telex_common_words") or {}).items()
}
_TONE_ORTHO_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (str(pair[0]), str(pair[1]))
    for pair in (_LEXICON.get("tone_orthography_map") or [])
    if isinstance(pair, list) and len(pair) == 2
)
_BN_UNIT_ACCENTS: dict[str, str] = {
    str(k): str(v) for k, v in (_LEXICON.get("bn_unit_accents") or {}).items()
}

_TELEX_CUE_RE = re.compile(
    r"(?:^dd|uuw|uow|aa|ee|oo|aw|ow|uw|[aeiouy][sfrxj]$|[aeiouy][a-z]{0,2}[sfrxj]$)",
    re.IGNORECASE,
)
_VOWEL_BASE_MAP: dict[str, str] = {
    "uuw": "ưu",
    "uow": "ươ",
    "aa": "â",
    "ee": "ê",
    "oo": "ô",
    "aw": "ă",
    "ow": "ơ",
    "uw": "ư",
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
_NON_TELEX_WORDS: frozenset[str] = frozenset(
    str(w).lower() for w in (_LEXICON.get("non_telex_words") or [])
)
_NORM_GUARDS: dict[str, Any] = _LEXICON.get("norm_context_guards") or {}
_VI_5SLOT_ONSETS: tuple[str, ...] = (
    "ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "qu", "th", "tr",
    "đ", "b", "c", "d", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x",
)
_VI_5SLOT_CODAS: frozenset[str] = frozenset({"ng", "nh", "ch", "c", "m", "n", "p", "t"})
_VI_5SLOT_VOWEL_MODS: frozenset[str] = frozenset({"\u0302", "\u0306", "\u031b"})
_VI_5SLOT_TONES: frozenset[str] = frozenset({"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"})
_VI_5SLOT_VALID_VBASE: frozenset[str] = frozenset({
    "a", "e", "i", "o", "u", "y",
    "ai", "ao", "au", "ay", "eo", "eu", "ia", "ie", "iu", "oa", "oe", "oi",
    "oo", "ua", "ue", "ui", "uo", "uu", "uy", "ya", "ye", "yu",
    "ieu", "oai", "oao", "oay", "oeo", "uoi", "uou", "uya", "uye", "uyu",
})
_ALL_KG_SURFACE_LABELS: frozenset[str] = frozenset({
    "CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh", "PhanLoaiSinhHoc",
    "SanPhamVatTu", "HoatChatDuongChat", "NhomCay", "DiaDanh", "TacGiaDonVi",
    "DieuKienMoiTruong", "TinhTrang", "TrieuChung", "GiaiDoanSinhTruong",
    "BoPhanCay", "CongDungSanPham", "TaiNguyenGen",
})
_ACCENTED_TOK_SEQ_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def parse_vi_syllable_5slot(word: str) -> tuple[str, str, tuple[str, ...], str, str] | None:
    """Phân rã âm tiết tiếng Việt chuẩn 5 khe `(onset, v_base, v_mods_tuple, tone, coda)`.

    Xử lý tường minh:
    - `đ` trước khi phân rã NFD (do NFD không tách `đ`).
    - `gi` (giữ `i` làm hạt nhân nếu không có nguyên âm theo sau như `gì`, `gìn`).
    - `qu` (cố định `O="qu"`).
    - `v_mods` dạng tuple gắn tọa độ ký tự nguyên âm (`tươn` != `tuơn`).
    - `tone` tách riêng toàn âm tiết (`hoà == hòa`, miễn nhiễm bẫy `ccc=220` trên `mặn` vs `mắn`).
    Trả `None` cho token Latin/ngoại lai (`Trichoderma`, `biochar`, `Brix`, `gel`).
    """
    w = unicodedata.normalize("NFC", (word or "").strip().lower())
    if not w or not all(ch.isalpha() for ch in w):
        return None
    letters: list[str] = []
    mods: list[str] = []
    tone = ""
    for ch in w:
        if ch == "đ":
            letters.append("đ")
            mods.append("")
            continue
        decomp = unicodedata.normalize("NFD", ch)
        base = decomp[0]
        if not ("a" <= base <= "z"):
            return None
        m_ch = ""
        for cm in decomp[1:]:
            if cm in _VI_5SLOT_VOWEL_MODS:
                m_ch = cm
            elif cm in _VI_5SLOT_TONES:
                if tone and tone != cm:
                    return None
                tone = cm
            else:
                return None
        letters.append(base)
        mods.append(m_ch)
    s_base = "".join(letters)
    onset = ""
    rest_idx = 0
    if s_base.startswith("gi"):
        if len(s_base) == 2 or s_base[2] not in "aeiouy":
            onset = "gi"
            rest_idx = 1
        else:
            onset = "gi"
            rest_idx = 2
    elif s_base.startswith("qu"):
        if len(s_base) >= 3 and s_base[2] in "aeiouy":
            onset = "qu"
            rest_idx = 2
        else:
            return None
    else:
        for ons in _VI_5SLOT_ONSETS:
            if ons not in ("gi", "qu") and s_base.startswith(ons):
                onset = ons
                rest_idx = len(ons)
                break
    if any(mods[k] for k in range(rest_idx)):
        return None
    rem_base = s_base[rest_idx:]
    rem_mods = mods[rest_idx:]
    if not rem_base or rem_base[0] not in "aeiouy":
        return None
    v_end = 0
    while v_end < len(rem_base) and rem_base[v_end] in "aeiouy":
        v_end += 1
    v_base = rem_base[:v_end]
    coda = rem_base[v_end:]
    if coda and coda not in _VI_5SLOT_CODAS:
        return None
    if any(rem_mods[v_end:]):
        return None
    if v_base not in _VI_5SLOT_VALID_VBASE:
        return None
    return (onset, v_base, tuple(rem_mods[:v_end]), tone, coda)


@lru_cache(maxsize=1)
def _load_known_accented_surface_tiers() -> tuple[frozenset[str], frozenset[str]]:
    """Trả về `(kg_and_lexicon_phrases, all_with_corpus_phrases)` để:
    - Step 0 (Exact Surface Lock) chỉ khóa cụm thực thể KG / lexicon (tránh 'giống đậu', 'cây đậu', 'sắt thì' nuốt đầu từ lỗi).
    - Step 1 (Adjacent Bigram Lock) kiểm tra cả KG, lexicon lẫn corpus `text_units.jsonl`.
    """
    kg_lex: set[str] = set()
    for val in _CORE_DOMAIN_PHRASES.values():
        v_low = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(val or "")).lower()).strip()
        if " " in v_low:
            kg_lex.add(v_low)

    idx_root = Path(__file__).resolve().parents[3] / "data"
    ent_path = next(
        (
            idx_root / name / "entities.jsonl"
            for name in ("graphrag_index_v60", "graphrag_index_v57", "graphrag_index_v56")
            if (idx_root / name / "entities.jsonl").is_file()
        ),
        None,
    )
    if ent_path is not None:
        try:
            for ln in ent_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                lbl = str(obj.get("sub_label") or obj.get("label") or "")
                if lbl not in _ALL_KG_SURFACE_LABELS:
                    continue
                for raw_s in [obj.get("ten") or obj.get("name") or "", *(obj.get("aliases") or obj.get("cach_goi") or [])]:
                    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(raw_s or "")).lower()).strip()
                    if s and " " in s and any(ord(c) > 127 for c in s):
                        kg_lex.add(s)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logging.getLogger(__name__).warning("Could not load KG entity surfaces: %s", exc)

    all_phrases = set(kg_lex)
    tu_path = next(
        (
            idx_root / name / "text_units.jsonl"
            for name in ("graphrag_index_v60", "graphrag_index_v57", "graphrag_index_v56")
            if (idx_root / name / "text_units.jsonl").is_file()
        ),
        None,
    )
    if tu_path is not None:
        cache_file: Path | None = None
        try:
            st_tu = tu_path.stat()
            cache_sig = hashlib.sha256(
                f"{tu_path.resolve()}|{st_tu.st_size}|{st_tu.st_mtime_ns}".encode()
            ).hexdigest()[:16]
            cache_file = Path(tempfile.gettempdir()) / f"wikicrop_vi_surfaces_{cache_sig}.txt"
            if cache_file.is_file():
                cached_lines = cache_file.read_text(encoding="utf-8").splitlines()
                all_phrases.update(ln for ln in cached_lines if ln)
                return frozenset(kg_lex), frozenset(all_phrases)
        except OSError:
            cache_file = None
        corpus_phrases: set[str] = set()
        try:
            for ln in tu_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if obj.get("exclude_from_retrieval") or obj.get("is_reference_section"):
                    continue
                txt = unicodedata.normalize("NFC", str(obj.get("clean_text") or "")).lower()
                if not txt:
                    continue
                for seg in re.split(r"[.!?;:\n|()\[\]]+", txt):
                    toks = _ACCENTED_TOK_SEQ_RE.findall(seg)
                    n = len(toks)
                    for i in range(n - 1):
                        t0, t1 = toks[i], toks[i + 1]
                        if any(ord(c) > 127 for c in t0) or any(ord(c) > 127 for c in t1):
                            corpus_phrases.add(f"{t0} {t1}")
                        if i + 2 < n:
                            t2 = toks[i + 2]
                            if any(ord(c) > 127 for c in t0) or any(ord(c) > 127 for c in t1) or any(ord(c) > 127 for c in t2):
                                corpus_phrases.add(f"{t0} {t1} {t2}")
            all_phrases.update(corpus_phrases)
            if cache_file is not None and corpus_phrases:
                tmp_cache = cache_file.with_suffix(f".{os.getpid()}.tmp")
                try:
                    tmp_cache.write_text("\n".join(sorted(corpus_phrases)), encoding="utf-8")
                    os.replace(tmp_cache, cache_file)
                except OSError:
                    try:
                        tmp_cache.unlink(missing_ok=True)
                    except OSError:
                        pass
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logging.getLogger(__name__).warning("Could not load corpus text surfaces: %s", exc)

    return frozenset(kg_lex), frozenset(all_phrases)


@lru_cache(maxsize=1)
def load_known_accented_surfaces() -> frozenset[str]:
    """Tập bề mặt cụm từ tiếng Việt có dấu (2..4 từ) từ cả 17 nhãn KG, lexicon và corpus `text_units.jsonl`."""
    return _load_known_accented_surface_tiers()[1]


def normalize_vi_tone_placement(text: str) -> str:
    """Normalize old vs. new Vietnamese tone placement on open syllables (hoá->hóa, thuỷ->thủy).

    Preserves cultivar codes (ST24/CK92-D11), closed/diphthong syllables (loại/ngoài/hoạt), and 'qu' digraphs (quý).
    """
    if not text or not _TONE_ORTHO_PAIRS:
        return text or ""
    tokens = unicodedata.normalize("NFC", text).split(" ")
    out: list[str] = []
    for tok in tokens:
        if not tok or any(ch.isdigit() for ch in tok) or "-" in tok:
            out.append(tok)
            continue
        m = re.match(r"^([^\wÀ-ỹĐđ]*)([\wÀ-ỹĐđ]+)([^\wÀ-ỹĐđ]*)$", tok)
        if not m:
            out.append(tok)
            continue
        lead, core, trail = m.groups()
        core_low = core.lower()
        updated = core
        for src, dst in _TONE_ORTHO_PAIRS:
            if not core_low.endswith(src):
                continue
            prefix_low = core_low[: -len(src)]
            # Never split 'qu' consonant digraph (e.g. 'quý' must stay 'quý', never 'qúy')
            if src.startswith("u") and prefix_low.endswith("q"):
                continue
            head = core[: -len(src)]
            tail_orig = core[-len(src) :]
            if tail_orig.isupper():
                tail_new = dst.upper()
            elif tail_orig[0].isupper():
                tail_new = dst[0].upper() + dst[1:]
            else:
                tail_new = dst
            updated = head + tail_new
            break
        out.append(f"{lead}{updated}{trail}")
    return " ".join(out)


def _strip_accents_plain(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _damerau_lev_le_1(a: str, b: str) -> bool:
    """Return True iff optimal string alignment (Damerau-Levenshtein) distance <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [idx for idx, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2:
            i0, i1 = diffs
            return i1 == i0 + 1 and a[i0] == b[i1] and a[i1] == b[i0]
        return False
    short, long_ = (a, b) if la < lb else (b, a)
    si = li = diffs = 0
    while si < len(short) and li < len(long_):
        if short[si] == long_[li]:
            si += 1
            li += 1
        else:
            diffs += 1
            li += 1
            if diffs > 1:
                return False
    return True


def _build_crop_2word_stopwords() -> frozenset[str]:
    ret_stops = _LEXICON.get("retrieval_stopwords") or {}
    raw_items: list[Any] = [
        *(_LEXICON.get("vi_stopwords") or ()),
        *(_NORM_GUARDS.get("generic_classifier_toks") or ()),
        *(_NORM_GUARDS.get("accented_typo_stops") or ()),
        *(_NORM_GUARDS.get("ascii_prep_guard") or ()),
        *(ret_stops.get("generic_single_word_noise") or ()),
        *(ret_stops.get("unaccented_trong_grammar_stops") or ()),
        *(ret_stops.get("accented_ood_stops") or ()),
    ]
    stops = {_strip_accents_plain(str(x)).lower().strip() for x in raw_items if str(x).strip()}
    stops.update({
        "an", "ban", "bat", "bay", "ben", "biet", "binh", "bon", "bot", "buoc",
        "can", "cat", "cham", "chay", "che", "chet", "chia", "chieu", "chin",
        "chinh", "chong", "chua", "chung", "chuyen", "con", "cong", "cu", "cung",
        "cuoi", "dao", "dat", "de", "dem", "di", "dien", "diet", "dinh", "do",
        "don", "dong", "du", "duc", "dung", "duoi", "gan", "gat", "gay", "ghep",
        "gia", "giam", "giao", "gieo", "giet", "giu", "goi", "gom", "hai", "han",
        "heo", "het", "hien", "hieu", "hinh", "hoac", "hoi", "hon", "hong", "hu",
        "huong", "it", "ke", "kem", "ket", "kha", "kham", "khang", "khac", "khi",
        "kho", "khong", "khu", "kia", "kiem", "kien", "lai", "lam", "lanh", "lay",
        "le", "len", "lien", "lon", "lot", "luc", "lui", "lun", "luon", "man",
        "mang", "mat", "mau", "may", "men", "mien", "moc", "moi", "mon", "mot",
        "mua", "muc", "muoi", "muon", "nang", "nao", "nay", "ne", "nen", "ngan",
        "ngay", "nghe", "nghi", "ngoai", "ngon", "nguoi", "nham", "nhan", "nhanh",
        "nhat", "nhay", "nhe", "nhiem", "nhieu", "nho", "nhu", "nhung", "no",
        "noi", "non", "nong", "nuoi", "nuoc", "oi", "on", "phat", "phen", "phi",
        "phoi", "phong", "phu", "phun", "qua", "quan", "quay", "quen", "rang",
        "rat", "ray", "rieng", "ro", "roi", "rong", "ru", "rung", "ruong", "sach",
        "sai", "san", "sang", "sao", "sat", "sau", "se", "sinh", "so", "song",
        "sot", "su", "sua", "suc", "sung", "suong", "suy", "ta", "tai", "tam",
        "tan", "tang", "tao", "tat", "tay", "te", "ten", "tha", "tham", "than",
        "thang", "thanh", "thao", "thap", "that", "thay", "the", "them", "thi",
        "thich", "thieu", "tho", "thoi", "thong", "thu", "thua", "thuan", "thuc",
        "thuong", "ti", "tia", "tich", "tien", "tieu", "tim", "tin", "tinh", "to",
        "toa", "toan", "toi", "ton", "tong", "tot", "tra", "trai", "tram", "trang",
        "tranh", "trao", "tren", "tri", "trien", "trieu", "tro", "troi", "trong",
        "tru", "truc", "trung", "truoc", "truong", "truyen", "tu", "tuan", "tuc",
        "tui", "tung", "tuoi", "tuong", "tuyen", "ua", "ung", "uom", "uon", "uot",
        "vai", "vang", "vao", "vat", "ve", "vi", "viec", "vien", "vo", "voi",
        "von", "vong", "vu", "vua", "vui", "vung", "vuon", "vuot", "xa", "xam",
        "xanh", "xao", "xau", "xay", "xe", "xem", "xen", "xi", "xich", "xin",
        "xit", "xoa", "xoan", "xoc", "xong", "xot", "xu", "xua", "xuan", "xuat",
        "xuc", "xung", "xuong", "yeu",
    })
    return frozenset(stops)


_CROP_2WORD_STOPWORDS: frozenset[str] = _build_crop_2word_stopwords()
_CROP_2WORD_FIRST_STOPS: frozenset[str] = frozenset({
    "la", "va", "cua", "cho", "co", "o", "tai", "tren", "duoi", "voi", "nhu",
    "the", "nao", "gi", "cac", "nhung", "mot", "duoc", "bi", "trong", "den",
    "tu", "hay", "hoac", "thi", "ma", "do", "nay", "kia", "bao", "nhieu",
    "khong", "chua", "nen", "can", "phai", "se", "da", "dang", "rat", "kha",
    "hon", "nhat", "de", "lam", "khi", "neu", "vi",
})


@lru_cache(maxsize=1)
def _load_crop_2word_filter_sets() -> tuple[frozenset[str], frozenset[str]]:
    """Return `(crop_2word_folded, non_crop_2word_folded)` from KG entities.jsonl when present."""
    idx_root = Path(__file__).resolve().parents[3] / "data"
    ent_path = next(
        (
            idx_root / name / "entities.jsonl"
            for name in ("graphrag_index_v60", "graphrag_index_v57", "graphrag_index_v56")
            if (idx_root / name / "entities.jsonl").is_file()
        ),
        None,
    )
    if ent_path is None:
        return frozenset(), frozenset()
    crop_2w: set[str] = set()
    non_crop_2w: set[str] = set()
    try:
        for ln in ent_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            lbl = str(obj.get("sub_label") or obj.get("label") or "")
            if lbl not in {"CayTrong", "GiongCay", "DiaDanh", "TacGiaDonVi"}:
                continue
            target = crop_2w if lbl in {"CayTrong", "GiongCay"} else non_crop_2w
            for raw_s in [obj.get("ten") or obj.get("name") or "", *(obj.get("aliases") or obj.get("cach_goi") or [])]:
                s_fold = re.sub(r"\s+", " ", _strip_accents_plain(str(raw_s or "")).lower()).strip()
                if s_fold and len(s_fold.split()) == 2 and not any(ch.isdigit() for ch in s_fold):
                    target.add(s_fold)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.getLogger(__name__).warning("Could not load 2-word crop filter sets: %s", exc)
        return frozenset(), frozenset()
    return frozenset(crop_2w), frozenset(non_crop_2w - crop_2w)


def _match_2word_crop_typo(
    span_words: list[str],
    w0_fold: str,
    w1_fold: str,
    kg_multi_keys: list[tuple[str, str]],
    merged: dict[str, str],
    known_accented_phrases: Any,
    generic_classifier_toks: frozenset[str],
    use_strict_crop_set: bool,
) -> str | None:
    """Safely recover a 2-word crop typo when word 1 matches exactly and word 2 is DL <= 1."""
    w0_raw = re.sub(r"^[^\wÀ-ỹĐđ]+|[^\wÀ-ỹĐđ]+$", "", span_words[0])
    w1_raw = re.sub(r"^[^\wÀ-ỹĐđ]+|[^\wÀ-ỹĐđ]+$", "", span_words[1])
    if not w0_raw or not w1_raw or len(w0_fold) < 2 or len(w1_fold) < 3:
        return None
    if any(ch.isdigit() for ch in w0_raw) or any(ch.isdigit() for ch in w1_raw):
        return None
    if "-" in span_words[0] or "-" in span_words[1] or "/" in span_words[0] or "/" in span_words[1]:
        return None
    if w0_raw.isupper() or w1_raw.isupper():
        return None
    if w0_fold in generic_classifier_toks or w0_fold in _CROP_2WORD_FIRST_STOPS:
        return None
    if w1_fold in _CROP_2WORD_STOPWORDS:
        return None
    if any(ord(c) > 127 for c in w1_raw) and parse_vi_syllable_5slot(w1_raw) is not None:
        return None
    raw_span_low = f"{w0_raw.lower()} {w1_raw.lower()}"
    if raw_span_low in known_accented_phrases:
        return None

    crop_2word, non_crop_2word = _load_crop_2word_filter_sets()
    w0_has_accent = any(ord(c) > 127 for c in w0_raw)
    w0_raw_low = unicodedata.normalize("NFC", w0_raw).lower()
    seen_keys: dict[str, tuple[tuple[int, int, int], str]] = {}
    for kg_k, kg_v in kg_multi_keys:
        kg_toks = kg_k.split()
        if len(kg_toks) != 2 or kg_toks[0] != w0_fold or kg_toks[1] == w1_fold:
            continue
        if len(kg_toks[1]) < 3:
            continue
        if use_strict_crop_set and crop_2word:
            if kg_k not in crop_2word:
                continue
        elif kg_k in non_crop_2word:
            continue
        kg_v_toks = unicodedata.normalize("NFC", kg_v).lower().split()
        if w0_has_accent and len(kg_v_toks) == 2 and w0_raw_low != kg_v_toks[0]:
            continue
        if not _damerau_lev_le_1(w1_fold, kg_toks[1]):
            continue
        rank = (
            1 if w1_fold[0] == kg_toks[1][0] else 0,
            1 if kg_toks[1].startswith(w1_fold) else 0,
            1 if len(w1_fold) == len(kg_toks[1]) else 0,
        )
        if kg_k not in seen_keys:
            seen_keys[kg_k] = (rank, merged.get(kg_k, kg_v))
    if not seen_keys:
        return None
    ranked = sorted(seen_keys.values(), key=lambda item: item[0], reverse=True)
    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        return None
    return ranked[0][1]


def _apply_tone(syllable: str, tone: str) -> str:
    """Place Vietnamese tone mark onto the canonical vowel in `syllable`."""
    vowels = [(i, ch) for i, ch in enumerate(syllable) if ch in _TONE_TABLE]
    if not vowels:
        return syllable
    # Prefer modified vowel; for diphthong "ươ", tone mark goes on "ơ" (e.g. "nước", "đường", "tưới").
    for i, ch in vowels:
        if ch in {"ê", "ơ", "ô", "â", "ă"} and tone in _TONE_TABLE[ch]:
            return syllable[:i] + _TONE_TABLE[ch][tone] + syllable[i + 1 :]
    for i, ch in vowels:
        if ch == "ư" and tone in _TONE_TABLE[ch]:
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
    _has_vi_vowel_mod = bool(re.search(r"(?:uow|aa|ee|oo|aw|ow|uw)", low))
    if re.search(
        r"(?:ae|oe|st|ct|pt|rt|nt|lt|sp|sc|pr|br|cr|dr|fr|gr|pl|bl|cl|fl|gl|kl|sl|sm|sn|sw|tw|wr|rh|sh|ck|tz|zz|ll|ss|tt|rr|nn|mm|pp|cc|dd$)",
        low,
    ):
        return tok
    if re.search(r"(?:ps|cs)", low) and not (_has_vi_vowel_mod and re.search(r"(?:ps|cs)$", low)):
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
    # Only accept if decoding actually changed the string to a valid 5-slot Vietnamese syllable
    if work != low and parse_vi_syllable_5slot(work) is not None:
        return work
    return tok


def normalize_vietnamese_input(
    query: str,
    entity_accent_map: dict[str, str] | None = None,
) -> str:
    """Tiền xử lý tất định: (1) giải mã Telex từng âm tiết an toàn, (2) khôi phục dấu cụm từ từ điển KG + nông học."""
    raw = normalize_vi_tone_placement(re.sub(r"\s+", " ", (query or "").strip()))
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
        # Inside an already-accented Vietnamese sentence, only decode clear Telex digraphs or trailing tone markers that yield valid Vietnamese syllables (e.g. "laf" -> "là", never "virus"/"brix")
        if (
            has_vi_accents
            and core_low not in _TELEX_COMMON_WORDS
            and not re.search(r"(?:^dd|uuw|uow|aa|ee|oo|aw|ow|uw)", core_low)
        ):
            _is_mixed_telex_tone = (
                core.isascii()
                and core.isalpha()
                and 2 <= len(core) <= 7
                and core_low.endswith(("f", "j", "x", "r"))
                and core_low not in _NON_TELEX_WORDS
            )
            if _is_mixed_telex_tone:
                _dec_m = _decode_telex_token(core)
                if _dec_m != core:
                    decoded_tokens.append(f"{lead}{_dec_m}{trail}")
                    prev_was_title_ascii = False
                    continue
            decoded_tokens.append(tok)
            prev_was_title_ascii = cur_is_title_ascii and not any(ch in ",;.?!)" for ch in trail)
            continue
        dec = _decode_telex_token(core)
        decoded_tokens.append(f"{lead}{dec}{trail}")
        prev_was_title_ascii = cur_is_title_ascii and not any(ch in ",;.?!)" for ch in trail)

    text = " ".join(decoded_tokens)
    # Build merged phrase map dynamically from KG entities (+ core Vietnamese grammar/agronomic phrases)
    from wikicrop_kg.local_ai.planner import (
        _get_default_entity_guard,
        _get_default_single_crop_map,
    )

    merged: dict[str, str] = dict(_CORE_DOMAIN_PHRASES)
    eff_entity_map = entity_accent_map if entity_accent_map else _get_default_entity_guard()
    kg_multi_keys: list[tuple[str, str]] = []
    if eff_entity_map:
        for k_ascii, v_canon in eff_entity_map.items():
            kn = re.sub(r"\s+", " ", _strip_accents_plain(k_ascii).lower()).strip()
            if len(kn) >= 4 and " " in kn:
                # Preserve leading Vietnamese classifier "cây " when KG alias maps "cây <X>" -> "<X>"
                if kn.startswith("cay ") and len(kn.split()) == 2 and not v_canon.lower().startswith("cây "):
                    merged.setdefault(kn, f"cây {v_canon.lower()}")
                else:
                    merged.setdefault(kn, v_canon)
                if not re.search(r"\d", kn) and len(kn) >= 6 and 2 <= len(kn.split()) <= 4:
                    kg_multi_keys.append((kn, v_canon))
                # Automatically derive bare disease form ("benh dao on" -> "dao on") and prefixed form
                if kn.startswith("benh ") and len(kn.split()) >= 3:
                    bare_k = kn[5:].strip()
                    bare_v = re.sub(r"^bệnh\s+", "", v_canon, flags=re.IGNORECASE).strip()
                    if bare_k and bare_v and len(bare_k) >= 4:
                        merged.setdefault(bare_k, bare_v)
    merged.setdefault("benhj", "bệnh")
    single_crop_map = _get_default_single_crop_map()

    def _lev_eq_1(a: str, b: str) -> bool:
        la, lb = len(a), len(b)
        if abs(la - lb) > 1 or a == b:
            return False
        if la == lb:
            return sum(1 for x, y in zip(a, b) if x != y) == 1
        short, long_ = (a, b) if la < lb else (b, a)
        si = li = diffs = 0
        while si < len(short) and li < len(long_):
            if short[si] == long_[li]:
                si += 1
                li += 1
            else:
                diffs += 1
                li += 1
                if diffs > 1:
                    return False
        return True

    # Greedy longest-phrase accent restoration on folded positions (exact first, then safe 1-edit KG fuzzy)
    words = text.split(" ")
    text_has_accents = any(ord(c) > 127 for c in text)
    accented_tok_ratio = sum(1 for w in words if any(ord(c) > 127 for c in w)) / max(len(words), 1)
    folded = [_strip_accents_plain(re.sub(r"^[^\w]+|[^\w]+$", "", w)).lower() for w in words]
    max_span = min(5, max((len(k.split()) for k in merged), default=1))
    _plant_ctx_words = frozenset(str(x) for x in (_NORM_GUARDS.get("plant_ctx_words") or ()))
    _ascii_prep_guard = frozenset(str(x) for x in (_NORM_GUARDS.get("ascii_prep_guard") or ()))
    _generic_classifier_toks = frozenset(str(x) for x in (_NORM_GUARDS.get("generic_classifier_toks") or ()))
    _acc_typo_stops = frozenset(str(x) for x in (_NORM_GUARDS.get("accented_typo_stops") or ()))
    kg_lex_phrases, known_accented_phrases = _load_known_accented_surface_tiers()
    if eff_entity_map:
        extra_phrases = frozenset(
            vc_low
            for v_c in eff_entity_map.values()
            if " " in (vc_low := re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(v_c or "")).lower()).strip())
            and any(ord(c) > 127 for c in vc_low)
        )

        class _PhraseLookup:
            def __init__(self, base: Any, extra: frozenset[str]) -> None:
                self.base = base
                self.extra = extra

            def __contains__(self, value: object) -> bool:
                return value in self.extra or self.base.__contains__(value)

        kg_lex_phrases = _PhraseLookup(kg_lex_phrases, extra_phrases)
        known_accented_phrases = _PhraseLookup(known_accented_phrases, extra_phrases)
    i = 0
    out_words: list[str] = []
    restored_disease_phrases: set[str] = set()
    while i < len(words):
        replaced = False
        # Step 0 (Exact Accented KG/Lexicon Surface Lock): preserve real accented KG/lexicon entities
        # ("đất phèn", "đất mặn", "cây thanh trà", "cà phê vối") without locking arbitrary grammar bigrams
        # ("giống đậu", "cây đậu", "giống khoai", "sắt thì") that would swallow the first token of a typo/Telex phrase.
        for lock_span in range(min(4, len(words) - i), 1, -1):
            lock_words = words[i : i + lock_span]
            if not all(any(ord(c) > 127 for c in w) for w in lock_words):
                continue
            lock_toks = [
                re.sub(r"^[^\wÀ-ỹĐđ]+|[^\wÀ-ỹĐđ]+$", "", w).lower()
                for w in lock_words
            ]
            if any(not lt for lt in lock_toks):
                continue
            lock_phrase = " ".join(lock_toks)
            if lock_phrase not in kg_lex_phrases:
                continue
            has_longer_coda_typo = False
            if lock_span in (2, 3) and i + lock_span < len(words):
                next_w = re.sub(r"^[^\wÀ-ỹĐđ]+|[^\wÀ-ỹĐđ]+$", "", words[i + lock_span]).lower()
                p_next = parse_vi_syllable_5slot(next_w) if len(next_w) >= 3 else None
                if p_next is not None:
                    ext_len = lock_span + 1
                    for _kg_k, kg_v in kg_multi_keys:
                        kv_toks = kg_v.lower().split()
                        if len(kv_toks) == ext_len and kv_toks[:lock_span] == lock_toks:
                            p_kv = parse_vi_syllable_5slot(kv_toks[-1])
                            if p_kv is not None and p_next[:4] == p_kv[:4] and p_next[4] != p_kv[4] and _lev_eq_1(p_next[4], p_kv[4]):
                                has_longer_coda_typo = True
                                break
            if has_longer_coda_typo:
                continue
            out_words.extend(lock_words)
            i += lock_span
            replaced = True
            break
        if replaced:
            continue
        for span in range(min(max_span, len(words) - i), 1, -1):
            span_words = words[i : i + span]
            span_all_accented = all(any(ord(c) > 127 for c in w) for w in span_words)
            cand_key = " ".join(folded[i : i + span])
            canon = None if span_all_accented else merged.get(cand_key)
            # Preserve user's properly capitalized exact-diacritic spelling (e.g. 'Đông Nam Bộ' vs KG 'Đông Nam bộ').
            if canon:
                orig_clean_sp = " ".join(
                    re.sub(r"^[^\wÀ-ỹĐđ]+|[^\wÀ-ỹĐđ]+$", "", w) for w in span_words
                )
                if (
                    unicodedata.normalize("NFC", orig_clean_sp).lower()
                    == unicodedata.normalize("NFC", canon).lower()
                ):
                    alphas_sp = [c for c in orig_clean_sp if c.isalpha()]
                    is_shouting_sp = len(alphas_sp) >= 4 and all(c.isupper() for c in alphas_sp)
                    if not is_shouting_sp and sum(1 for c in orig_clean_sp if c.isupper()) >= sum(
                        1 for c in canon if c.isupper()
                    ):
                        canon = None
            # Never expand a short ASCII code prefix when immediately followed by a digit (e.g. "lúa st 9999").
            if (
                canon
                and cand_key not in _CORE_DOMAIN_PHRASES
                and folded[i + span - 1].isascii()
                and folded[i + span - 1].isalpha()
                and len(folded[i + span - 1]) <= 5
                and i + span < len(words)
                and re.sub(r"^[^\w]+", "", words[i + span])[:1].isdigit()
            ):
                canon = None
            # Never let a 2-word classifier phrase "cay <word>" (e.g. "cay dua") break a longer
            # multi-word crop name starting immediately after "cay" (e.g. "dua hau", "dua nuoc").
            if canon and span == 2 and folded[i] == "cay":
                has_longer_after_cay = any(
                    " ".join(folded[i + 1 : i + 1 + k]) in merged
                    for k in range(min(max_span, len(words) - i - 1), 1, -1)
                )
                if has_longer_after_cay:
                    canon = None
            # Inside already-accented Vietnamese text, never let a trailing ASCII preposition
            # (e.g. "lúa trong" -> alias "Lúa trồng" -> "Lúa") swallow the preposition.
            if canon and text_has_accents:
                last_raw_low = re.sub(r"^[^\w]+|[^\w]+$", "", span_words[-1]).lower()
                if (
                    any(any(ord(c) > 127 for c in w) for w in span_words)
                    and len(canon.split()) < span
                ) or (
                    last_raw_low in _ascii_prep_guard
                    and last_raw_low.isascii()
                    and len(canon.split()) < span
                ):
                    canon = None
            if (
                canon
                and text_has_accents
                and accented_tok_ratio >= 0.5
                and not re.search(r"\d", cand_key)
            ):
                canon_toks = canon.split()
                if len(canon_toks) == span:
                    for raw_w, can_w in zip(span_words, canon_toks):
                        raw_clean = re.sub(r"^[^\w]+|[^\w]+$", "", raw_w)
                        if any(ord(c) > 127 for c in raw_clean) and raw_clean.lower() != can_w.lower():
                            canon = None
                            break
            if (
                not canon
                and not span_all_accented
                and span in (2, 3, 4)
                and len(cand_key) >= 7
                and not re.search(r"\d", cand_key)
                and not (accented_tok_ratio >= 0.5 and any(any(ord(c) > 127 for c in w) for w in span_words))
            ):
                # Chặn fuzzy ăn chồng lên một cụm khớp chính xác bắt đầu ngay bên trong span (vd "giong dau" đè lên "dau xanh")
                has_inner_exact = any(
                    " ".join(folded[inner_s : inner_s + inner_l]) in merged
                    for inner_s in range(i + 1, i + span)
                    for inner_l in range(2, min(max_span, len(words) - inner_s) + 1)
                )
                if not has_inner_exact:
                    cand_toks = cand_key.split()
                    if len(cand_toks) != span:
                        continue
                    for kg_k, kg_v in kg_multi_keys:
                        kg_toks = kg_k.split()
                        if len(kg_toks) != span or abs(len(kg_k) - len(cand_key)) > 1:
                            continue
                        # Yêu cầu ít nhất 1 token không phải từ phân loại khớp chính xác và token khác duy nhất dài >= 4 ký tự
                        # (riêng thiếu 1 phụ âm cuối âm tiết như "mang cu" -> "mang cut": cho phép >= 2 -> >= 3 khi token đồng hành dài >= 4)
                        diff_idxs = [k for k in range(span) if cand_toks[k] != kg_toks[k]]
                        if len(diff_idxs) != 1:
                            continue
                        non_cls_exact = sum(
                            1 for k in range(span)
                            if cand_toks[k] == kg_toks[k] and cand_toks[k] not in _generic_classifier_toks
                        )
                        if non_cls_exact < 1:
                            continue
                        d_i = diff_idxs[0]
                        d_tok = cand_toks[d_i]
                        k_tok = kg_toks[d_i]
                        if not d_tok or not k_tok or d_tok[0] != k_tok[0]:
                            continue
                        has_long_partner = any(
                            cand_toks[k] == kg_toks[k]
                            and cand_toks[k] not in _generic_classifier_toks
                            and len(cand_toks[k]) >= 4
                            for k in range(span)
                        )
                        is_missing_final_coda = (
                            len(d_tok) >= 2
                            and len(k_tok) == len(d_tok) + 1
                            and k_tok.startswith(d_tok)
                            and has_long_partner
                        )
                        if not is_missing_final_coda and (len(cand_key) < 8 or len(d_tok) < 4 or len(k_tok) < 4):
                            continue
                        if _lev_eq_1(cand_key, kg_k):
                            canon = kg_v
                            break
            # Strict accented 1-edit coda-only typo correction (F-02 / F-09):
            # - Step 0 already locked exact known accented phrases ("đất phèn", "đất mặn", "thanh trà").
            # - Step 1: Adjacent word-bounded bigram lock (if every bigram touching d_i exists in known corpus/KG, do NOT overwrite).
            # - Step 2: 5-slot phonological guard requires IDENTICAL (onset, v_base, v_mods_tuple, tone) and 1-char edit ONLY on coda.
            if (
                not canon
                and span in (2, 3, 4)
                and len(cand_key) >= 6
                and not re.search(r"\d", cand_key)
                and accented_tok_ratio >= 0.5
            ):
                has_inner_exact_acc = any(
                    " ".join(folded[inner_s : inner_s + inner_l]) in merged
                    for inner_s in range(i + 1, i + span)
                    for inner_l in range(2, min(max_span, len(words) - inner_s) + 1)
                )
                if not has_inner_exact_acc:
                    raw_span_toks = [
                        re.sub(r"^[^\wÀ-ỹĐđ]+|[^\wÀ-ỹĐđ]+$", "", w).lower()
                        for w in span_words
                    ]
                    raw_span_low = " ".join(raw_span_toks)
                    if len(raw_span_toks) == span and raw_span_low not in known_accented_phrases:
                        for _kg_k, kg_v in kg_multi_keys:
                            kg_v_low = kg_v.lower()
                            if abs(len(kg_v_low) - len(raw_span_low)) > 1:
                                continue
                            kg_v_toks = kg_v_low.split()
                            if len(kg_v_toks) != span:
                                continue
                            diff_idxs = [k for k in range(span) if raw_span_toks[k] != kg_v_toks[k]]
                            if len(diff_idxs) != 1:
                                continue
                            non_cls_exact = sum(
                                1 for k in range(span)
                                if raw_span_toks[k] == kg_v_toks[k]
                                and _strip_accents_plain(raw_span_toks[k]) not in _generic_classifier_toks
                            )
                            if non_cls_exact < 1:
                                continue
                            d_i = diff_idxs[0]
                            d_w = raw_span_toks[d_i]
                            k_w = kg_v_toks[d_i]
                            min_dw_len = 2 if any(ord(c) > 127 for c in d_w) else 3
                            if (
                                len(d_w) < min_dw_len
                                or len(k_w) < 3
                                or d_w[0] != k_w[0]
                                or d_w in _acc_typo_stops
                                or not _lev_eq_1(d_w, k_w)
                            ):
                                continue
                            adj_bgs: list[str] = []
                            if d_i > 0:
                                adj_bgs.append(f"{raw_span_toks[d_i - 1]} {d_w}")
                            if d_i + 1 < span:
                                adj_bgs.append(f"{d_w} {raw_span_toks[d_i + 1]}")
                            if adj_bgs and all(bg in known_accented_phrases for bg in adj_bgs):
                                continue
                            p_d = parse_vi_syllable_5slot(d_w)
                            p_k = parse_vi_syllable_5slot(k_w)
                            if p_d is not None and p_k is not None:
                                is_coda_edit = (
                                    p_d[:4] == p_k[:4]
                                    and p_d[4] != p_k[4]
                                    and _lev_eq_1(p_d[4], p_k[4])
                                )
                                is_missing_offglide = (
                                    p_d[0] == p_k[0]
                                    and p_d[3] == p_k[3]
                                    and p_d[4] == p_k[4]
                                    and len(p_k[1]) == len(p_d[1]) + 1
                                    and p_k[1].startswith(p_d[1])
                                    and p_k[1][-1] in "uioy"
                                    and p_k[2][:-1] == p_d[2]
                                    and p_k[2][-1] == ""
                                )
                                if is_coda_edit or is_missing_offglide:
                                    canon = kg_v
                                    break
            if not canon and span == 2:
                has_inner_exact_2w = any(
                    " ".join(folded[i + 1 : i + 1 + inner_l]) in merged
                    for inner_l in range(2, min(max_span, len(words) - i - 1) + 1)
                )
                if not has_inner_exact_2w:
                    canon = _match_2word_crop_typo(
                        span_words=span_words,
                        w0_fold=folded[i],
                        w1_fold=folded[i + 1],
                        kg_multi_keys=kg_multi_keys,
                        merged=merged,
                        known_accented_phrases=known_accented_phrases,
                        generic_classifier_toks=_generic_classifier_toks,
                        use_strict_crop_set=entity_accent_map is None,
                    )
            if not canon:
                continue
            m_lead = re.match(r"^([^\wÀ-ỹĐđ]*)", span_words[0])
            m_trail = re.search(r"([^\wÀ-ỹĐđ]*)$", span_words[-1])
            lead_p = m_lead.group(1) if m_lead else ""
            trail_p = m_trail.group(1) if m_trail else ""
            c_parts = canon.split()
            if len(c_parts) >= 2 and out_words:
                prev_plain = _strip_accents_plain(
                    re.sub(r"^[^\wÀ-ỹĐđ]+|[^\wÀ-ỹĐđ]+$", "", out_words[-1])
                ).lower()
                first_plain = _strip_accents_plain(c_parts[0]).lower()
                if prev_plain and prev_plain == first_plain:
                    canon = " ".join(c_parts[1:])
            out_words.append(f"{lead_p}{canon}{trail_p}")
            if canon.lower().startswith("bệnh "):
                restored_disease_phrases.add(canon.lower())
            i += span
            replaced = True
            break
        if not replaced:
            w_cur = words[i]
            f_cur = folded[i]
            # Khôi phục mã giống duy nhất 1 từ có chữ số (vd dx14 -> Đậu xanh ĐX14, dx21 -> Đậu xanh ĐX21)
            if (
                any(ch.isdigit() for ch in f_cur)
                and len(f_cur) >= 3
                and not any(ord(c) > 127 for c in w_cur)
                and eff_entity_map
                and f_cur in eff_entity_map
            ):
                m_lead = re.match(r"^([^\wÀ-ỹĐđ]*)", w_cur)
                m_trail = re.search(r"([^\wÀ-ỹĐđ]*)$", w_cur)
                lead_p = m_lead.group(1) if m_lead else ""
                trail_p = m_trail.group(1) if m_trail else ""
                c_val = eff_entity_map[f_cur]
                c_parts = c_val.split()
                prev_joined = _strip_accents_plain(" ".join(out_words[-len(c_parts) + 1 :])).lower() if len(c_parts) >= 2 else ""
                prefix_plain = _strip_accents_plain(" ".join(c_parts[:-1])).lower() if len(c_parts) >= 2 else ""
                if prefix_plain and prev_joined == prefix_plain:
                    out_words.append(f"{lead_p}{c_parts[-1]}{trail_p}")
                else:
                    out_words.append(f"{lead_p}{c_val}{trail_p}")
            # Dynamic 1-word crop restoration ONLY immediately after Vietnamese plant-context words
            elif (
                i > 0
                and folded[i - 1] in _plant_ctx_words
                and f_cur in single_crop_map
                and not any(ord(c) > 127 for c in w_cur)
                and not w_cur[:1].isupper()
            ):
                m_lead = re.match(r"^([^\wÀ-ỹĐđ]*)", w_cur)
                m_trail = re.search(r"([^\wÀ-ỹĐđ]*)$", w_cur)
                lead_p = m_lead.group(1) if m_lead else ""
                trail_p = m_trail.group(1) if m_trail else ""
                out_words.append(f"{lead_p}{single_crop_map[f_cur]}{trail_p}")
            elif f_cur == "ko" and w_cur.lower().strip(".,;?!()\"'") == "ko":
                m_lead = re.match(r"^([^\wÀ-ỹĐđ]*)", w_cur)
                m_trail = re.search(r"([^\wÀ-ỹĐđ]*)$", w_cur)
                lead_p = m_lead.group(1) if m_lead else ""
                trail_p = m_trail.group(1) if m_trail else ""
                out_words.append(f"{lead_p}không{trail_p}")
            else:
                out_words.append(w_cur)
            i += 1

    result = re.sub(r"\s+", " ", " ".join(out_words)).strip()
    sh = _LEXICON.get("typing_shorthand") or {}
    if sh:
        for src_p, dst_p in (sh.get("phrase_replacements") or {}).items():
            if src_p and dst_p:
                result = re.sub(rf"(?<!\w){re.escape(str(src_p))}(?!\w)", str(dst_p), result, flags=re.IGNORECASE)
        for head_src, head_dst in (sh.get("accented_prefix_pairs") or {}).items():
            if str(head_src).lower() == "cay":
                if has_vi_accents:
                    continue
                result = re.sub(
                    r"(?<!\w)(?<!ớt\s)(?<!ot\s)(?<!gừng\s)(?<!gung\s)(?<!tiêu\s)(?<!tieu\s)(?<!vị\s)(?<!vi\s)(?<!độ\s)(?<!do\s)(?<!mùi\s)(?<!mui\s)(?<!rất\s)(?<!rat\s)(?<!khá\s)(?<!kha\s)(?<!ít\s)(?<!it\s)(?<!không\s)(?<!khong\s)(?<!chua\s)cay\s+(?!(?:nhất|nhat|nồng|nong|nhẹ|nhe|vừa|vua|xè|xe)\b)(?=[a-zà-ỹđ]*[à-ỹđ])",
                    f"{head_dst} ",
                    result,
                    flags=re.IGNORECASE,
                )
            else:
                result = re.sub(
                    rf"(?<!\w){re.escape(str(head_src))}\s+(?=[a-zà-ỹđ]*[à-ỹđ])",
                    f"{head_dst} ",
                    result,
                    flags=re.IGNORECASE,
                )
        bi_heads = [re.escape(str(x)) for x in (sh.get("bi_problem_heads") or []) if x]
        if bi_heads:
            result = re.sub(
                rf"(?<!\w)bi\s+({'|'.join(bi_heads)})(?!\w)",
                r"bị \1",
                result,
                flags=re.IGNORECASE,
            )
        unit_keys = sorted(set(_BN_UNIT_ACCENTS.keys()) | set(_BN_UNIT_ACCENTS.values()), key=len, reverse=True)
        if unit_keys:
            def _replace_bn_unit(match: re.Match[str]) -> str:
                raw_u = match.group(1)
                return f"bao nhiêu {_BN_UNIT_ACCENTS.get(raw_u.lower(), raw_u)}"

            result = re.sub(
                rf"\bbn\s+({'|'.join(re.escape(u) for u in unit_keys)})(?![A-Za-zÀ-ỹĐđ])",
                _replace_bn_unit,
                result,
                flags=re.IGNORECASE,
            )
        bn_verbs = [re.escape(str(v)) for v in (sh.get("bn_trailing_verbs") or []) if v]
        if bn_verbs:
            result = re.sub(
                rf"\b({'|'.join(bn_verbs)})\s+bn(?=\s*[?,.!]|$)",
                r"\1 bao nhiêu",
                result,
                flags=re.IGNORECASE,
            )
        skip_prev = {str(x).lower() for x in (sh.get("bn_pronoun_prev_skip") or [])}
        result = re.sub(
            r"(\S+)\s+bn(?=\s*[?,.!]|$)",
            lambda m: m.group(0) if m.group(1).lower() in skip_prev else f"{m.group(1)} bao nhiêu",
            result,
            flags=re.IGNORECASE,
        )
        j_heads = [re.escape(str(x)) for x in (sh.get("question_j_heads") or []) if x]
        if j_heads:
            result = re.sub(
                rf"\b({'|'.join(j_heads)})\s+(?:ji|j)\b",
                lambda m: f"{ {'thuoc': 'thuốc', 'bi': 'bị', 'xit': 'xịt', 'tri': 'trị', 'la': 'là', 'lam': 'làm'}.get(m.group(1).lower(), m.group(1)) } gì",
                result,
                flags=re.IGNORECASE,
            )
        result = re.sub(r"\bji(?=\s*[?!.,]|$)", "gì", result, flags=re.IGNORECASE)
        ns_exp = str(sh.get("ns_expansion") or "")
        ns_cues = [re.escape(str(x)) for x in (sh.get("ns_cue_tokens") or []) if x]
        if ns_exp and (
            (not has_vi_accents)
            or (ns_cues and re.search(rf"(?<!\w)(?:{'|'.join(ns_cues)})(?!\w)", raw, re.IGNORECASE))
        ):
            result = re.sub(r"(?<!\w)ns(?!\w)", ns_exp, result, flags=re.IGNORECASE)
        vs_exp = str(sh.get("vs_unaccented_expansion") or "")
        if vs_exp and not any(ord(c) > 127 for c in raw):
            result = re.sub(r"\bvs\b", vs_exp, result, flags=re.IGNORECASE)
    return result

"""Phân nhóm họ tính trạng nông học (trait_family) không làm mất tính trạng chi tiết."""

from __future__ import annotations

import re

from wikicrop_kg.core.json_utils import norm_vi_key

_TRAIT_FAMILY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("thoi_vu_thang", re.compile(r"\b(?:tháng thu hoạch|tháng gieo|tháng trồng|mùa thu hoạch theo tháng)\b")),
    ("nang_suat", re.compile(r"\b(?:năng suất|sản lượng|thực thu|hệ số nhân)\b")),
    ("thoi_gian_sinh_truong", re.compile(r"\b(?:thời gian|tgst|chu kỳ|tuổi thọ|tuổi cây|tuổi trái|độ tuổi thu hoạch|ngày thu hoạch|thời điểm|lứa|vòng đời|độ bền(?!\s*gel)|số lần thu hoạch|số mùa trái|số thế hệ|số đợt)\b")),
    ("khoi_luong", re.compile(r"\b(?:khối lượng|trọng lượng|p1000|1000 hạt|100 hạt|100 quả|cỡ hạt)\b")),
    ("phan_bo_thich_nghi", re.compile(r"\b(?:độ cao\s*(?:địa\s*hình|so\s*với|trồng|phân\s*bố|mực\s*nước)|cao\s*độ)\b")),
    ("chieu_cao_cay", re.compile(r"\b(?:chiều cao|độ cao|tầm vóc|cao cây)\b")),
    ("kich_thuoc_hinh_thai", re.compile(r"\b(?:chiều dài|chiều rộng|đường kính|độ dày|kích thước|bề rộng|cỡ quả|cỡ củ|độ lớn|tán cây|độ dài|góc lá|diện tích lá|thể tích|độ mịn)\b")),
    ("mat_do_khoang_cach", re.compile(r"\b(?:mật độ|khoảng cách|lượng giống|lượng hạt giống|lượng gieo|mức giống|tỷ lệ giống|diện tích mặt luống)\b")),
    ("dien_tich_kinh_te", re.compile(r"\b(?:diện tích|giá bán|giá cây|giá trị kinh tế|doanh thu|chi phí|lợi nhuận|số quốc gia|lượng ăn khuyến nghị)\b")),
    ("di_truyen_te_bao", re.compile(r"\b(?:mức bội thể|bội thể|nhiễm sắc thể|bộ gen)\b")),
    ("ham_luong_dinh_duong", re.compile(r"\b(?:hàm lượng|nồng độ|liều lượng|lượng phân|phân bón|mức bón|protein|tinh bột|đường|brix|lipid|chất béo|dầu|vitamin|amylose|chất khô|độ ngọt|axit|acid|khoáng|chất xơ|năng lượng|calo|kcal|tro|tanin|flavonoid|saponin|alkaloid|lượng đạm|lượng lân|lượng kali)\b")),
    ("ty_le_thanh_phan", re.compile(r"\b(?:tỷ lệ|tỉ lệ|phần trăm|hiệu suất|độ ẩm hạt)\b")),
    ("nhiet_do", re.compile(r"\b(?:nhiệt độ|tổng tích ôn|tích ôn)\b")),
    ("do_am_luong_mua", re.compile(r"\b(?:lượng mưa|độ ẩm|lượng nước|ẩm độ|ẩm|nắng|ánh sáng|bức xạ|quang kỳ|ngày ngắn|ngày dài)\b")),
    ("dat_ph_do_man", re.compile(r"\b(?:ph|độ mặn|ngưỡng muối|độ chua|độ phì|chất đất|loại đất|độ cao địa hình|mực nước|ngập)\b")),
    ("khang_sau_benh_stress", re.compile(r"\b(?:phản ứng với|kháng|chống chịu|nhiễm|chịu hạn|chịu mặn|chịu lạnh|chịu úng|chịu phèn|chịu nóng|đổ ngã|ngã đổ|chống đổ|rụng hạt|rụng quả|nứt quả|sức sống|ngưỡng gây hại)\b")),
    ("kha_nang_sinh_san_ra_hoa", re.compile(r"\b(?:ra hoa|trổ|nảy mầm|đẻ nhánh|số bông|số quả|số hạt|số củ|số trái|số nhánh|số cành|số lá|số múi|số nải|số chồi|số dảnh|số buồng|số trứng|số mầm|tỷ lệ đậu|đậu quả|thụ phấn|năng lực tái sinh)\b")),
    ("mau_sac", re.compile(r"\b(?:màu sắc|màu|sắc tố)\b")),
    ("pham_chat_cam_quan", re.compile(r"\b(?:phẩm chất|chất lượng|độ bền gel|mùi thơm|hương|vị|độ dẻo|độ mềm|độ cứng|độ trở hồ|nhiệt độ hóa hồ|hóa hồ|độ bở|cơm|ăn ngon|ngon)\b")),
    ("hinh_dang_cau_truc", re.compile(r"\b(?:hình dạng|dạng|kiểu|đặc điểm|cấu trúc|vỏ|thịt|múi|rễ|thân|lá|hoa|quả|hạt|củ|bông|râu|gai|lông|bẹ|số gióng|gióng|số giai đoạn phát dục)\b")),
    ("phan_bo_thich_nghi", re.compile(r"\b(?:vùng trồng|thích nghi|phân bố|nguồn gốc|sinh thái|mùa vụ|vụ|vĩ độ)\b")),
)

_UNIT_FALLBACKS: dict[str, str] = {
    "tấn/ha": "nang_suat",
    "tấn/ha/năm": "nang_suat",
    "kg/cây": "nang_suat",
    "kg/cây/năm": "nang_suat",
    "kg/ha": "mat_do_khoang_cach",
    "quả/cây": "kha_nang_sinh_san_ra_hoa",
    "quả/cây/năm": "kha_nang_sinh_san_ra_hoa",
    "ngày": "thoi_gian_sinh_truong",
    "calendar_month": "thoi_vu_thang",
    "hours": "thoi_gian_gio",
    "cm": "kich_thuoc_hinh_thai",
    "cm2": "kich_thuoc_hinh_thai",
    "g": "khoi_luong",
    "kg": "khoi_luong",
    "g/100 hạt": "khoi_luong",
    "g/1000 hạt": "khoi_luong",
    "g/100 quả": "khoi_luong",
    "hạt/kg": "khoi_luong",
    "cây/ha": "mat_do_khoang_cach",
    "°c": "nhiet_do",
    "mm": "do_am_luong_mua",
    "mm/năm": "do_am_luong_mua",
    "ph": "dat_ph_do_man",
    "‰": "dat_ph_do_man",
    "°brix": "ham_luong_dinh_duong",
    "mg/100g": "ham_luong_dinh_duong",
    "mg/kg": "ham_luong_dinh_duong",
    "kcal": "ham_luong_dinh_duong",
    "%": "ty_le_thanh_phan",
}


def assign_trait_family(trait_name: str, canonical_unit: str = "") -> str:
    """Ánh xạ tên tính trạng chi tiết (và đơn vị chuẩn nếu có) sang 1 họ tính trạng thống nhất, tôn trọng tương thích đơn vị."""
    nk = norm_vi_key(trait_name)
    u_nk = norm_vi_key(canonical_unit)
    # Tách rõ trường hợp tính trạng năng suất/tăng trưởng đo bằng % (so sánh tương đối) khỏi năng suất tấn/ha
    if u_nk == "%" and re.search(r"\b(?:năng suất|sản lượng|tăng|giảm)\b", nk):
        return "ty_le_thanh_phan"
    if u_nk == "calendar_month":
        return "thoi_vu_thang"
    if u_nk in {"‰", "ppt"} and re.search(r"\b(?:mặn|muối|nước)\b", nk):
        return "dat_ph_do_man"
    if u_nk == "mm" and "lượng mưa" in nk:
        return "do_am_luong_mua"
    for fam, pat in _TRAIT_FAMILY_RULES:
        if pat.search(nk):
            return fam
    if u_nk in _UNIT_FALLBACKS:
        return _UNIT_FALLBACKS[u_nk]
    return "khac"

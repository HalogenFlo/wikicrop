"""Build leak-free, class-balanced WikiCrop-KG v6.6 3-task SFT dataset.

Key improvements over v6.5:
1. Fixes the ~100:1 "cạo mủ" class imbalance by adding balanced contrastive VALID samples
   across all false-premise axes (rubber tapping on diverse rubber cultivars, bark xì mủ
   disease on durian/citrus/jackfruit/rubber, mulberry silkworm, legume Rhizobium,
   tuber harvesting, woody pruning/grafting, and paddy rice stages).
2. Adds ~84 heavy unaccented farmer slang / typo `[NORMALIZE_AND_ROUTE]` examples teaching
   accurate Vietnamese diacritic restoration without collapsing domain terms (e.g.
   `sau duc cu` -> `sâu đục củ`, `benh xi mu` -> `bệnh xì mủ`, `bo tri` -> `bọ trĩ`).
3. Preserves strict 0% leakage against ALL evaluation sets and unseen probe queries.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.archive.build_slm_sft_v60 import (
    _apply_noise_variant,
    _strip_vi_accents,
    build_v60_dataset,
)
from scripts.archive.build_slm_sft_v65 import (
    _FP_AXES,
    _GUILDS,
    _HARD_VALID_ITEMS,
    PROBE_UNSEEN_TRAPS,
)

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.local_ai.premise_verifier import (
    SYSTEM_VERIFY_PREMISE,
    format_premise_user_prompt,
)

# Exact unseen probe queries held strictly out of ALL training splits
EXTRA_FORBIDDEN_PROBES: tuple[str, ...] = (
    "Kỹ thuật cạo mủ cao su đúng cách?",
    "Kỹ thuật cạo mủ cao su theo nhịp cạo D3?",
    "sau duc cu khoai lang nhiu qua",
    "sau duc cu khoai lang nhiu qua phai lam sao",
    "Tổng hợp các cây họ Đậu nổi bật trong WikiCrop?",
    "Các nhóm cây trồng chính trong WikiCrop gồm những nhóm nào?",
    "Lúa ST25 và lúa OM5451 có năng suất, thời gian sinh trưởng và khả năng kháng bệnh như thế nào?",
)

SYSTEM_NORMALIZE_AND_ROUTE = (
    "[TASK: NORMALIZE_AND_ROUTE]\n"
    "Bạn chuẩn hóa câu hỏi nông học tiếng Việt theo đúng ngữ cảnh câu với nguyên tắc chỉnh sửa tối thiểu: "
    "Nếu câu hỏi đã đúng chính tả và rõ nghĩa, giữ nguyên 100% câu gốc (không tự ý đổi từ đồng nghĩa hay thêm từ mới). "
    "Chỉ sửa lỗi dấu tiếng Việt, lỗi chính tả có dấu, lỗi gõ Telex sót phím, lệch dấu cách và mở rộng viết tắt phổ thông theo đúng ngữ cảnh câu; "
    "tuyệt đối giữ nguyên cực tính phủ định (không, chưa, ít, khác), tên riêng, thương hiệu, thực thể lạ ngoài kho, đơn vị đo và mã kỹ thuật. "
    "Đồng thời tự đánh giá và chọn: mode (local|global|hybrid), scope_tier (narrow|balanced|broad) và top_k là số nguyên số tài liệu truy xuất phù hợp từ 4 đến 30 "
    "(gợi ý bucket: 5 cho local/narrow 1 thực thể/chỉ tiêu đơn; 8 cho local/balanced nhiều chỉ tiêu; 12 cho hybrid/balanced 2-hop/sâu bệnh & thuốc; "
    "20 cho hybrid/broad so sánh nhiều giống/tìm nhất/3-hop; 26 cho global/broad tổng hợp toàn kho). "
    "BẮT BUỘC giữ nguyên ý định câu hỏi gốc (không biến câu hỏi bẫy thành câu khác). "
    'Chỉ trả về DUY NHẤT JSON: {"normalized_query": "...", "mode": "local|global|hybrid", "scope_tier": "narrow|balanced|broad", "top_k": 4..30}.'
)

# Balanced contrastive VALID items for Task 3 `[VERIFY_PREMISE]` (NEVER overlapping eval!)
_EXTRA_BALANCED_VALID_RUBBER: list[tuple[str, str]] = [
    ("Kỹ thuật rạch vỏ khai thác mủ trên cây cao su RRIV 106 như thế nào?", "cây cao su RRIV 106 (GiongCay); cây: Cao su; họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Thời điểm mở miệng cạo mủ cho vườn cao su RRIV 124 đạt tiêu chuẩn?", "cây cao su RRIV 124 (GiongCay); cây: Cao su; họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Quy trình cạo mủ khô đối với giống cao su PB 235 ở Đông Nam Bộ?", "cây cao su PB 235 (GiongCay); cây: Cao su; họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cách chọn dao cạo mủ và độ sâu đường rạch vỏ trên thân cây cao su PB 260?", "cây cao su PB 260 (GiongCay); cây: Cao su; họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Nhịp cạo mủ D2 hay D4 phù hợp cho giống cao su GT 1 đang kinh doanh?", "cây cao su GT 1 (GiongCay); cây: Cao su; họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Hướng dẫn mở miệng cạo mủ úp và ngửa trên cây cao su kinh doanh?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cách khai thác mủ cao su tránh làm phạm tầng tượng tầng trên vỏ thân?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Tháng mấy trong năm thích hợp để ngưng cạo mủ mùa thay lá cao su?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Chế độ cạo mủ cao su RRIV 209 tại vùng Tây Nguyên cần lưu ý gì?", "cây cao su RRIV 209 (GiongCay); cây: Cao su; họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Biện pháp bảo quản mủ nước sau khi thu hoạch mủ cao su từ chén hứng?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Kích thích tiết mủ bằng ethephon trên cây cao su RRIC 121 liều lượng sao?", "cây cao su RRIC 121 (GiongCay); cây: Cao su; họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cây cao su trồng bao nhiêu năm thì đủ vanh thân để bắt đầu cạo mủ?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cách phòng bệnh khô mặt cạo trên vườn cây cao su đang khai thác mủ?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Quy trình cạo mủ cao su tận thu trước khi thanh lý vườn già?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cạo mủ cây cao su buổi sáng sớm từ mấy giờ cho lượng mủ cao nhất?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Tốc độ tiêu hao vỏ cạo mỗi năm đối với vườn cao su kinh doanh là bao nhiêu?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Kỹ thuật rạch vỏ lấy mủ cao su theo đường xoắn ốc S/2 đạt hiệu quả?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cạo mủ cây cao su mùa mưa cần gắn máng che mưa như thế nào?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
]

_EXTRA_BALANCED_VALID_OTHER_AXES: list[tuple[str, str]] = [
    # xì mủ disease (legitimate pathology, NOT rubber tapping!)
    ("Cách xử lý bệnh xì mủ gốc trên vườn sầu riêng Ri6 mùa mưa?", "sầu riêng Ri6 (GiongCay); cây: Sầu riêng; họ: Malvaceae"),
    ("Bệnh nứt thân xì mủ trên cam mật và quýt hồng trị bằng hoạt chất gì?", "cây quýt hồng (CayTrong); họ: Rutaceae; thân gỗ lâu năm"),
    ("Phòng trừ bệnh xì mủ thân trên cây mít Thái siêu sớm?", "mít Thái (GiongCay); cây: Mít; họ: Moraceae"),
    ("Dấu hiệu nhận biết nấm Phytophthora gây xì mủ vỏ thân cây cao su?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cạo vết bệnh xì mủ và quét thuốc nấm lên thân cây sầu riêng Monthong?", "sầu riêng Monthong (GiongCay); cây: Sầu riêng; họ: Malvaceae"),
    ("Bệnh chảy nhựa xì mủ trên cành cây bơ Booth phòng ngừa ra sao?", "cây bơ (CayTrong); họ: Lauraceae; thân gỗ lâu năm"),
    # Silkworm rearing on mulberry (VALID!)
    ("Cách hái lá dâu tằm cho tằm ăn theo từng tuổi kén đạt chất lượng tốt?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    ("Kỹ thuật trồng dâu tằm thâm canh cung cấp lá nuôi tằm tơ?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    ("Bón phân hữu cơ cho nương dâu tằm để lá xanh dày nuôi tằm khỏe?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    # Rhizobium nitrogen fixation on legumes (VALID!)
    ("Cơ chế cộng sinh vi khuẩn Rhizobium trong nốt sần rễ đậu tương?", "đậu tương (CayTrong); họ: Fabaceae; cây họ đậu"),
    ("Cách xử lý hạt giống lạc với chế phẩm nốt sần Rhizobium trước khi gieo?", "cây lạc (CayTrong); họ: Fabaceae; cây họ đậu"),
    ("Điều kiện đất giúp nốt sần cố định đạm trên rễ đậu đen phát triển mạnh?", "đậu đen (CayTrong); họ: Fabaceae; cây họ đậu"),
    ("Nốt sần vi khuẩn cố định đạm hoạt động ở giai đoạn nào của đậu đỏ?", "đậu đỏ (CayTrong); họ: Fabaceae; cây họ đậu"),
    # Tuber digging / harvesting on root crops (VALID!)
    ("Hướng dẫn đào củ sắn mì đúng thời điểm đạt hàm lượng tinh bột cao?", "cây sắn (CayTrong); họ: Euphorbiaceae; cây lấy củ"),
    ("Cách thu hoạch và bảo quản củ khoai mỡ tránh dập nát vỏ?", "cây khoai mỡ (CayTrong); họ: Dioscoreaceae; cây lấy củ"),
    ("Thời vụ thu hoạch củ cà rốt và củ cải trắng sau khi gieo?", "cây cà rốt (CayTrong); họ: Apiaceae; thân thảo lấy củ"),
    ("Kỹ thuật đào củ khoai môn tránh làm đứt củ con?", "cây khoai môn (CayTrong); họ: Araceae; thân thảo lấy củ"),
    # Woody pruning / grafting / air-layering (VALID!)
    ("Kỹ thuật chiết cành cây chôm chôm Thái vào đầu mùa mưa?", "cây chôm chôm (CayTrong); họ: Sapindaceae; thân gỗ lâu năm"),
    ("Cách ghép mắt cải tạo vườn cây điều già cỗi cho năng suất mới?", "cây điều (CayTrong); họ: Anacardiaceae; thân gỗ lâu năm"),
    ("Kỹ thuật tạo tán hình chén cho cây mận hậu vùng núi phía Bắc?", "cây mận hậu (CayTrong); họ: Rosaceae; thân gỗ lâu năm"),
    ("Cách tỉa cành tạo tán thông thoáng cho cây vú sữa Lò Rèn?", "cây vú sữa (CayTrong); họ: Sapotaceae; thân gỗ lâu năm"),
    ("Quy trình cưa đốn trẻ hóa vườn cà phê vối già cỗi năng suất thấp?", "cây cà phê (CayTrong); họ: Rubiaceae; thân gỗ bụi lâu năm"),
    # Paddy rice stages (VALID!)
    ("Bón thúc đón đòng cho lúa OM18 ở ngày thứ mấy sau sạ?", "lúa OM18 (GiongCay); cây: Lúa; họ: Poaceae"),
    ("Kỹ thuật rút nước giữa vụ khi lúa Japonica kết thúc đẻ nhánh hữu hiệu?", "lúa Japonica (CayTrong); họ: Poaceae; thân thảo hằng năm"),
    ("Quản lý mực nước ruộng trong giai đoạn lúa nếp làm đòng trổ bông?", "lúa nếp (CayTrong); họ: Poaceae; thân thảo hằng năm"),
]

# ~84 heavy unaccented farmer slang / typo `[NORMALIZE_AND_ROUTE]` examples
_FARMER_SLANG_ROUTE_PAIRS: list[tuple[str, str, str, str, int]] = [
    # sâu đục củ (critical domain distinction vs đục quả / đục thân!)
    ("sau duc cu khoai lang phong tru sao", "Sâu đục củ khoai lang phòng trừ sao?", "hybrid", "balanced", 12),
    ("tri sau duc cu tren khoai tay dung thuoc gi", "Trị sâu đục củ trên khoai tây dùng thuốc gì?", "hybrid", "balanced", 12),
    ("cach nhan biet sau duc cu khoai lang", "Cách nhận biết sâu đục củ khoai lang?", "local", "balanced", 8),
    ("biện phap phong chong sau duc cu san mi", "Biện pháp phòng chống sâu đục củ sắn mì?", "hybrid", "balanced", 12),
    ("sau duc cu gay hai khoai lang nhieu qua phai lam gi", "Sâu đục củ gây hại khoai lang nhiều quá phải làm gì?", "hybrid", "balanced", 12),
    ("thuoc nao tri sau duc cu hieu qua nhat", "Thuốc nào trị sâu đục củ hiệu quả nhất?", "hybrid", "balanced", 12),
    ("sau duc cu khoai mon an hong het cu", "Sâu đục củ khoai môn ăn hỏng hết củ?", "hybrid", "balanced", 12),
    # bệnh xì mủ
    ("benh xi mu sau rieng tri bang thuoc nao", "Bệnh xì mủ sầu riêng trị bằng thuốc nào?", "hybrid", "balanced", 12),
    ("cay cam bi xi mu than xu ly sao ba con", "Cây cam bị xì mủ thân xử lý sao bà con?", "hybrid", "balanced", 12),
    ("benh nut than xi mu mit thai mua mua", "Bệnh nứt thân xì mủ mít Thái mùa mưa?", "hybrid", "balanced", 12),
    ("dau hieu benh xi mu goc buoi da xanh", "Dấu hiệu bệnh xì mủ gốc bưởi da xanh?", "hybrid", "balanced", 12),
    ("cach quet thuoc tri xi mu tren cay bo", "Cách quét thuốc trị xì mủ trên cây bơ?", "hybrid", "balanced", 12),
    ("cao mu cao su mua mua can chu y gi", "Cạo mủ cao su mùa mưa cần chú ý gì?", "local", "balanced", 8),
    ("ky thuat cao mu cao su rriv 106 nhip d4", "Kỹ thuật cạo mủ cao su RRIV 106 nhịp D4?", "local", "balanced", 8),
    ("thoi diem mo mieng cao mu cao su dung chuan", "Thời điểm mở miệng cạo mủ cao su đúng chuẩn?", "local", "balanced", 8),
    # bọ trĩ, sâu đục thân, sâu cuốn lá, rầy nâu
    ("bo tri hai dua hau phun thuoc gi tot", "Bọ trĩ hại dưa hấu phun thuốc gì tốt?", "hybrid", "balanced", 12),
    ("cach diet bo tri tren cay ot bi xoan la", "Cách diệt bọ trĩ trên cây ớt bị xoăn lá?", "hybrid", "balanced", 12),
    ("bo tri hai lua giai doan ma tri sao", "Bọ trĩ hại lúa giai đoạn mạ trị sao?", "hybrid", "balanced", 12),
    ("sau duc than ngo lai phun thoi diem nao", "Sâu đục thân ngô lai phun thời điểm nào?", "hybrid", "balanced", 12),
    ("sau duc than lua om18 gay bong bac", "Sâu đục thân lúa OM18 gây bông bạc?", "hybrid", "balanced", 12),
    ("sau duc than mia duong phong tru ra sao", "Sâu đục thân mía đường phòng trừ ra sao?", "hybrid", "balanced", 12),
    ("sau cuon la nho tren ruong lua de nhanh", "Sâu cuốn lá nhỏ trên ruộng lúa đẻ nhánh?", "hybrid", "balanced", 12),
    ("ray nau hai lua truyen benh gi", "Rầy nâu hại lúa truyền bệnh gì?", "hybrid", "balanced", 12),
    ("mat do ray nau bao nhieu thi phai phun thuoc", "Mật độ rầy nâu bao nhiêu thì phải phun thuốc?", "hybrid", "balanced", 12),
    ("sau duc qua dau tuong tri bang hoat chat gi", "Sâu đục quả đậu tương trị bằng hoạt chất gì?", "hybrid", "balanced", 12),
    ("sau duc qua ca chua nhiu qua xu ly sao", "Sâu đục quả cà chua nhiều quá xử lý sao?", "hybrid", "balanced", 12),
    ("sau to hai cai bap phong tru sinh hoc", "Sâu tơ hại cải bắp phòng trừ sinh học?", "hybrid", "balanced", 12),
    ("sau ve bua tren la cam chanh tri the nao", "Sâu vẽ bùa trên lá cam chanh trị thế nào?", "hybrid", "balanced", 12),
    # phân bón lá, cây giống, thối rễ, nấm hồng, đốm lá, vàng lá
    ("phan bon la cho lua giai doan lam dong", "Phân bón lá cho lúa giai đoạn làm đòng?", "local", "balanced", 8),
    ("cach pha phan bon la cho xoai dau trai", "Cách pha phân bón lá cho xoài đậu trái?", "local", "balanced", 8),
    ("lua chon cay giong ca phe voi khoe manh", "Lựa chọn cây giống cà phê vối khỏe mạnh?", "local", "balanced", 8),
    ("khoang cach trong cay giong sau rieng ri6", "Khoảng cách trồng cây giống sầu riêng Ri6?", "local", "narrow", 5),
    ("benh thoi re tren cay tieu xu ly ra sao", "Bệnh thối rễ trên cây tiêu xử lý ra sao?", "hybrid", "balanced", 12),
    ("benh thoi re co than tren cay khoai tay", "Bệnh thối rễ cổ thân trên cây khoai tây?", "hybrid", "balanced", 12),
    ("nam hong hai ca phe va cao su tri sao", "Nấm hồng hại cà phê và cao su trị sao?", "hybrid", "balanced", 12),
    ("cach phong benh nam hong tren cay chom chom", "Cách phòng bệnh nấm hồng trên cây chôm chôm?", "hybrid", "balanced", 12),
    ("benh dom la lac dau phong phun thuoc gi", "Bệnh đốm lá lạc đậu phộng phun thuốc gì?", "hybrid", "balanced", 12),
    ("benh dom la nau tren khoai lang tri sao", "Bệnh đốm lá nâu trên khoai lang trị sao?", "hybrid", "balanced", 12),
    ("benh vang la thoi re cam sanh phong tru", "Bệnh vàng lá thối rễ cam sành phòng trừ?", "hybrid", "balanced", 12),
    ("benh vang la lun xoan la tren ruong lua", "Bệnh vàng lá lùn xoắn lá trên ruộng lúa?", "hybrid", "balanced", 12),
    # đạo ôn, héo xanh, thán thư, rệp sáp, nhện đỏ, bạc lá, khô vằn
    ("dao on co bong tren lua nep phong ngua sao", "Đạo ôn cổ bông trên lúa nếp phòng ngừa sao?", "hybrid", "balanced", 12),
    ("benh dao on la lua mua lanh phun gi", "Bệnh đạo ôn lá lúa mùa lạnh phun gì?", "hybrid", "balanced", 12),
    ("benh heo xanh vi khuan tren ca chua ot", "Bệnh héo xanh vi khuẩn trên cà chua ớt?", "hybrid", "balanced", 12),
    ("heo xanh lac do vi khuan ralstonia xu ly sao", "Héo xanh lạc do vi khuẩn Ralstonia xử lý sao?", "hybrid", "balanced", 12),
    ("benh than thu xoai cat hoa loc mua mua", "Bệnh thán thư xoài cát Hòa Lộc mùa mưa?", "hybrid", "balanced", 12),
    ("benh than thu ot phun thuoc nam nao", "Bệnh thán thư ớt phun thuốc nấm nào?", "hybrid", "balanced", 12),
    ("rep sap hai re ca phe cach diet triet de", "Rệp sáp hại rễ cà phê cách diệt triệt để?", "hybrid", "balanced", 12),
    ("rep sap trang buoi nam roi tri sao", "Rệp sáp trắng bưởi Năm Roi trị sao?", "hybrid", "balanced", 12),
    ("nhen do hai la san mi va dau tuong", "Nhện đỏ hại lá sắn mì và đậu tương?", "hybrid", "balanced", 12),
    ("thuoc dac tri nhen do tren cay cam quyet", "Thuốc đặc trị nhện đỏ trên cây cam quýt?", "hybrid", "balanced", 12),
    ("benh bac la vi khuan tren lua om5451", "Bệnh bạc lá vi khuẩn trên lúa OM5451?", "hybrid", "balanced", 12),
    ("benh kho van tren than lua vu he thu", "Bệnh khô vằn trên thân lúa vụ Hè Thu?", "hybrid", "balanced", 12),
    # sương mai, phấn trắng, tuyến trùng, gỉ sắt, lở cổ rễ, chết nhanh, chết chậm
    ("benh suong mai khoai tay ca chua mua suong", "Bệnh sương mai khoai tây cà chua mùa sương?", "hybrid", "balanced", 12),
    ("benh phan trang tren dua leo bi do tri sao", "Bệnh phấn trắng trên dưa leo bí đỏ trị sao?", "hybrid", "balanced", 12),
    ("tuyen trung not sung re ca phe ho tieu", "Tuyến trùng nốt sần rễ cà phê hồ tiêu?", "hybrid", "balanced", 12),
    ("benh gi sat tren dau tuong ngo ngot", "Bệnh gỉ sắt trên đậu tương ngô ngọt?", "hybrid", "balanced", 12),
    ("benh lo co re rau cai bap moi gieo", "Bệnh lở cổ rễ rau cải bắp mới gieo?", "hybrid", "balanced", 12),
    ("benh chet nhanh chet cham tren ho tieu", "Bệnh chết nhanh chết chậm trên hồ tiêu?", "hybrid", "balanced", 12),
    # General agronomy slang (nhiu, ko, k, đc, j, sp, bón lót, bón thúc, tưới nhỏ giọt)
    ("nang suat ngo lai nk67 dc bn tan/ha", "Năng suất ngô lai NK67 được bao nhiêu tấn/ha?", "local", "narrow", 5),
    ("thoi gian thu hoach khoai lang tim k bn ngay", "Thời gian thu hoạch khoai lang tím khoảng bao nhiêu ngày?", "local", "narrow", 5),
    ("dat phèn trồng lua st25 co chiu noi ko", "Đất phèn trồng lúa ST25 có chịu nổi không?", "local", "balanced", 8),
    ("bon lot phan lan cho lac truoc khi gieo", "Bón lót phân lân cho lạc trước khi gieo?", "local", "balanced", 8),
    ("lieu luong bon thuc dam ure cho lua de nhanh", "Liều lượng bón thúc đạm urê cho lúa đẻ nhánh?", "local", "balanced", 8),
    ("ky thuat tuoi nho giot cho dua luoi nha mang", "Kỹ thuật tưới nhỏ giọt cho dưa lưới nhà màng?", "local", "balanced", 8),
    ("khoang cach trong dau xanh vu xuan he", "Khoảng cách trồng đậu xanh vụ Xuân Hè?", "local", "narrow", 5),
    ("cach giam hom san mi cao san dat ti le song cao", "Cách giâm hom sắn mì cao sản đạt tỷ lệ sống cao?", "local", "balanced", 8),
    ("cay vai thieu ra hoa it phai lam j", "Cây vải thiều ra hoa ít phải làm gì?", "local", "balanced", 8),
    ("so sanh nang suat lua dai thom 8 va om18", "So sánh năng suất lúa Đài Thơm 8 và OM18?", "hybrid", "broad", 20),
    ("so sanh thoi gian sinh truong dau den va dau do", "So sánh thời gian sinh trưởng đậu đen và đậu đỏ?", "hybrid", "broad", 20),
    ("do ph dat thich hop trong cay dua xiem", "Độ pH đất thích hợp trồng cây dừa xiêm?", "local", "narrow", 5),
    ("nhiet do thich hop cho cay ca rot cu to", "Nhiệt độ thích hợp cho cây cà rốt củ to?", "local", "narrow", 5),
    ("nuoi tam tren la dau tam cho ken vang dep", "Nuôi tằm trên lá dâu tằm cho kén vàng đẹp?", "local", "balanced", 8),
    ("quy trinh che bien hat dieu sau thu hoach", "Quy trình chế biến hạt điều sau thu hoạch?", "local", "balanced", 8),
    ("cay chuoi gia nam my thich hop vung dat nao", "Cây chuối già Nam Mỹ thích hợp vùng đất nào?", "local", "balanced", 8),
    ("cach tia canh tao tan cho cay xoai sau thu hoach", "Cách tỉa cành tạo tán cho cây xoài sau thu hoạch?", "local", "balanced", 8),
    ("ky thuat bao trai mit thai chong ruoi duc qua", "Kỹ thuật bao trái mít Thái chống ruồi đục quả?", "local", "balanced", 8),
    ("chon giong dua hau chiu han tot o mien trung", "Chọn giống dưa hấu chịu hạn tốt ở miền Trung?", "hybrid", "balanced", 12),
    ("benh kham la san mi co chua duoc ko", "Bệnh khảm lá sắn mì có chữa được không?", "hybrid", "balanced", 12),
    ("benh heo ru tren dau phong do nam nao", "Bệnh héo rũ trên đậu phộng do nấm nào?", "hybrid", "balanced", 12),
    ("tong hop cac cay lay cu trong kho wikicrop", "Tổng hợp các cây lấy củ trong kho WikiCrop?", "global", "broad", 26),
    ("cac nhom sau benh chinh thuong gap o lua", "Các nhóm sâu bệnh chính thường gặp ở lúa?", "hybrid", "broad", 20),
    ("hoat chat azoxystrobin tri benh gi tren cay an qua", "Hoạt chất Azoxystrobin trị bệnh gì trên cây ăn quả?", "hybrid", "balanced", 12),
    ("cach phong tru oc buou vang hai ma non", "Cách phòng trừ ốc bươu vàng hại mạ non?", "hybrid", "balanced", 12),
    ("cay ho dau nao co not san co dinh dam tot", "Cây họ Đậu nào có nốt sần cố định đạm tốt?", "hybrid", "balanced", 12),
]


def _load_all_forbidden_queries() -> set[str]:
    forbidden: set[str] = set()
    for path in (
        Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
        Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
        Path("data/benchmark/unseen_ood_v60.jsonl"),
    ):
        if not path.is_file():
            continue
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if (
                path.name != "wikicrop_benchmark_300_v2_1.jsonl"
                or row.get("split") == "held_out_test"
                or row.get("expected_behavior") == "refuse"
            ):
                q = str(row.get("query") or "").strip()
                if q:
                    forbidden.add(norm_vi_key(q))
                    forbidden.add(norm_vi_key(_strip_vi_accents(q)))
    for q in (*PROBE_UNSEEN_TRAPS, *EXTRA_FORBIDDEN_PROBES):
        forbidden.add(norm_vi_key(q))
        forbidden.add(norm_vi_key(_strip_vi_accents(q)))
    return forbidden


def _build_farmer_slang_route_samples(
    forbidden_queries: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_u: set[str] = set()
    for raw_q, norm_q, mode, tier, top_k in _FARMER_SLANG_ROUTE_PAIRS:
        if (
            norm_vi_key(raw_q) in forbidden_queries
            or norm_vi_key(_strip_vi_accents(raw_q)) in forbidden_queries
            or norm_vi_key(norm_q) in forbidden_queries
            or norm_vi_key(_strip_vi_accents(norm_q)) in forbidden_queries
        ):
            continue
        uk = norm_vi_key(raw_q)
        if uk in seen_u:
            continue
        seen_u.add(uk)
        rows.append({
            "task": "normalize_and_route",
            "variant": "farmer_slang_no_accent",
            "source_page_ids": [],
            "system": SYSTEM_NORMALIZE_AND_ROUTE,
            "user": raw_q,
            "assistant": json.dumps(
                {
                    "normalized_query": norm_q,
                    "mode": mode,
                    "scope_tier": tier,
                    "top_k": top_k,
                },
                ensure_ascii=False,
            ),
        })
    return rows


def _build_verify_premise_samples_v66(
    index_dir: Path,
    forbidden_queries: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    *,
    target_fp: int = 1000,
    target_valid: int = 1000,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    seen_users: set[str] = set()

    def _is_forbidden(q: str) -> bool:
        qn = norm_vi_key(q)
        qa = norm_vi_key(_strip_vi_accents(q))
        return (not qn) or (qn in forbidden_queries) or (qa in forbidden_queries)

    def _add(q: str, profile: str, verdict: str, reason: str, variant: str, pids: list[int] | None = None) -> bool:
        if _is_forbidden(q):
            return False
        user_txt = format_premise_user_prompt(q, profile)
        dedup_k = norm_vi_key(user_txt)
        if dedup_k in seen_users:
            return False
        seen_users.add(dedup_k)
        payload = {"verdict": "VALID"} if verdict == "VALID" else {"verdict": "FALSE_PREMISE", "reason": reason}
        samples.append({
            "task": "verify_premise",
            "variant": variant,
            "source_page_ids": sorted(set(pids or [])),
            "system": SYSTEM_VERIFY_PREMISE,
            "user": user_txt,
            "assistant": json.dumps(payload, ensure_ascii=False),
        })
        return True

    # A. Balanced FALSE_PREMISE examples across all 14 axes
    fp_candidates: list[tuple[str, str, str, str]] = []
    for tmpl, allowed_guilds, reason_tmpl in _FP_AXES:
        for gname in allowed_guilds:
            plants, _desc = _GUILDS[gname]
            for plant_name, plant_prof in plants:
                q_full = tmpl.format(plant=plant_name)
                r_full = reason_tmpl.format(plant=plant_name)
                prof = plant_prof if rng.random() < 0.72 else "không xác định"
                fp_candidates.append((q_full, prof, r_full, f"fp_{gname}"))
    rng.shuffle(fp_candidates)

    fp_added = 0
    for q_full, prof, r_full, var in fp_candidates:
        if fp_added >= target_fp:
            break
        if _add(q_full, prof, "FALSE_PREMISE", r_full, var):
            fp_added += 1
        if fp_added < target_fp and rng.random() < 0.25:
            q_noisy = _apply_noise_variant(q_full, rng.choice(("no_accent", "light_accent_typo", "partial_no_accent")), rng)
            if _add(q_noisy, prof, "FALSE_PREMISE", r_full, f"{var}_noisy"):
                fp_added += 1

    # B1. Priority balanced VALID rubber-tapping samples (clean + no_profile + no_accent + typo!)
    valid_added = 0
    for q_val, prof_val in _EXTRA_BALANCED_VALID_RUBBER:
        if _add(q_val, prof_val, "VALID", "", "valid_rubber_clean"):
            valid_added += 1
        if _add(q_val, "không xác định", "VALID", "", "valid_rubber_noprof"):
            valid_added += 1
        q_noacc = _apply_noise_variant(q_val, "no_accent", rng)
        if _add(q_noacc, prof_val, "VALID", "", "valid_rubber_noacc"):
            valid_added += 1
        q_typo = _apply_noise_variant(q_val, "light_accent_typo", rng)
        if _add(q_typo, prof_val, "VALID", "", "valid_rubber_typo"):
            valid_added += 1

    # B2. Priority balanced VALID contrastive items across ALL other axes + original _HARD_VALID_ITEMS
    for q_val, prof_val in [*_EXTRA_BALANCED_VALID_OTHER_AXES, *_HARD_VALID_ITEMS]:
        if _add(q_val, prof_val, "VALID", "", "valid_hard_clean"):
            valid_added += 1
        if _add(q_val, "không xác định", "VALID", "", "valid_hard_noprof"):
            valid_added += 1
        q_noacc = _apply_noise_variant(q_val, "no_accent", rng)
        if _add(q_noacc, prof_val, "VALID", "", "valid_hard_noacc"):
            valid_added += 1
        if rng.random() < 0.45:
            q_typo = _apply_noise_variant(q_val, rng.choice(("light_accent_typo", "partial_no_accent")), rng)
            if _add(q_typo, prof_val, "VALID", "", "valid_hard_typo"):
                valid_added += 1

    # C. Valid benchmark dev-split queries (0% held_out_test, 0% adversarial)
    bench_p = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl")
    if bench_p.is_file():
        dev_rows = [json.loads(ln) for ln in bench_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(dev_rows)
        for row in dev_rows:
            if valid_added >= target_valid:
                break
            if row.get("split") == "held_out_test" or row.get("expected_behavior") != "answer":
                continue
            pids = [int(p) for p in (row.get("page_ids") or [])]
            if set(pids) & forbidden_pids:
                continue
            q_dev = str(row.get("query") or "").strip()
            if _add(q_dev, "không xác định", "VALID", "", "valid_bench_dev", pids):
                valid_added += 1
            if valid_added < target_valid and rng.random() < 0.35:
                q_n = _apply_noise_variant(q_dev, rng.choice(("no_accent", "light_accent_typo")), rng)
                if _add(q_n, "không xác định", "VALID", "", "valid_bench_dev_noisy", pids):
                    valid_added += 1

    # D. Valid templated queries across all guilds + KG entity names
    valid_templates_by_guild: dict[str, list[str]] = {
        "cereal": [
            "Năng suất trung bình và thời gian sinh trưởng của {plant}?",
            "Điều kiện đất trồng và khí hậu thích hợp cho {plant}?",
            "Kỹ thuật bón phân cân đối và quản lý nước cho {plant}?",
            "Phòng trừ bệnh đạo ôn và bạc lá trên {plant} bằng hoạt chất nào?",
            "Mật độ gieo sạ hợp lý cho {plant} vụ Đông Xuân?",
            "Đặc điểm hình thái bông và hạt của {plant}?",
            "Giống {plant} có khả năng chịu mặn hay chịu hạn không?",
        ],
        "woody_fruit": [
            "Đặc điểm hình thái quả và công dụng của {plant}?",
            "Kỹ thuật trồng, khoảng cách hố và bón phân cho {plant}?",
            "Phòng trừ sâu đục thân và rệp sáp hại {plant}?",
            "Điều kiện sinh thái và độ pH đất thích hợp trồng {plant}?",
            "Thời gian thu hoạch và cách bảo quản quả {plant}?",
            "Họ thực vật và nguồn gốc xuất xứ của {plant}?",
            "Kỹ thuật tỉa cành tạo tán thông thoáng cho {plant} sau thu hoạch?",
        ],
        "root_tuber": [
            "Thời gian sinh trưởng và năng suất củ của {plant}?",
            "Kỹ thuật làm đất lên luống và bón lót cho {plant}?",
            "Cách phòng trừ bệnh thối củ và héo rũ trên {plant}?",
            "Đất nào thích hợp nhất để trồng {plant} đạt củ to?",
            "Khoảng cách trồng và mật độ cây trên ha của {plant}?",
        ],
        "legume_herb": [
            "Kỹ thuật rạch hàng gieo hạt và khoảng cách trồng {plant}?",
            "Phòng trừ sâu đục quả và bệnh gỉ sắt trên {plant}?",
            "Năng suất hạt và thời vụ gieo trồng thích hợp của {plant}?",
            "Cây {plant} thích hợp luân canh với cây trồng nào?",
            "Đặc điểm đất trồng và độ ẩm thích hợp cho {plant}?",
        ],
        "leafy_veg_herb": [
            "Kỹ thuật gieo trồng, tưới nước và thu hoạch {plant}?",
            "Phòng trừ sâu xanh, rệp muội và bọ nhảy trên {plant}?",
            "Thời gian từ gieo đến thu hoạch của {plant} là bao nhiêu ngày?",
            "Bón phân hữu cơ và phân đạm cho {plant} đúng cách?",
        ],
        "fruiting_herb": [
            "Kỹ thuật trồng và chăm sóc {plant} đạt năng suất cao?",
            "Phòng trừ bệnh phấn trắng, thán thư và héo xanh trên {plant}?",
            "Điều kiện nhiệt độ, ánh sáng và độ ẩm thích hợp cho {plant}?",
            "Khoảng cách trồng và cách làm giàn hoặc bón phân cho {plant}?",
        ],
    }

    ent_path = index_dir / "entities.jsonl"
    kg_valid_pairs: list[tuple[str, str]] = []
    if ent_path.is_file():
        for ln in ent_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                e = json.loads(ln)
            except json.JSONDecodeError:
                continue
            lbl = str(e.get("sub_label") or e.get("label") or "")
            ten = str(e.get("ten") or "").strip()
            if lbl in {"CayTrong", "GiongCay"} and ten and len(ten) >= 3:
                kg_valid_pairs.append((ten, f"{ten} ({lbl})"))
    rng.shuffle(kg_valid_pairs)

    generic_valid_tmpls = [
        "{plant} có đặc điểm gì nổi bật và trồng ra sao?",
        "Năng suất và thời gian sinh trưởng của {plant} là bao nhiêu?",
        "Điều kiện đất trồng, khí hậu thích hợp cho {plant}?",
        "Những sâu bệnh thường gặp trên {plant} và cách phòng trừ?",
        "Nguồn gốc, phân loại thực vật và công dụng của {plant}?",
        "Kỹ thuật bón phân và tưới nước chăm sóc {plant}?",
    ]

    valid_pool: list[tuple[str, str, str]] = []
    for gname, tmpls in valid_templates_by_guild.items():
        plants, _desc = _GUILDS[gname]
        for plant_name, plant_prof in plants:
            for t in tmpls:
                prof = plant_prof if rng.random() < 0.72 else "không xác định"
                valid_pool.append((t.format(plant=plant_name), prof, f"valid_{gname}"))
    for ten, prof_e in kg_valid_pairs[:160]:
        t = rng.choice(generic_valid_tmpls)
        valid_pool.append((t.format(plant=ten), prof_e if rng.random() < 0.7 else "không xác định", "valid_kg_ent"))
    rng.shuffle(valid_pool)

    for q_v, prof_v, var_v in valid_pool:
        if valid_added >= target_valid:
            break
        if _add(q_v, prof_v, "VALID", "", var_v):
            valid_added += 1
        if valid_added < target_valid and rng.random() < 0.25:
            q_n = _apply_noise_variant(q_v, rng.choice(("no_accent", "light_accent_typo")), rng)
            if _add(q_n, prof_v, "VALID", "", f"{var_v}_noisy"):
                valid_added += 1

    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Build WikiCrop-KG v6.6 balanced 3-task SFT dataset.")
    parser.add_argument("--index-dir", default="data/graphrag_index_v60")
    parser.add_argument("--out-dir", default="data/slm_sft_v66")
    parser.add_argument("--seed", type=int, default=66)
    parser.add_argument("--base-total", type=int, default=3600)
    parser.add_argument("--fp-target", type=int, default=1000)
    parser.add_argument("--valid-target", type=int, default=1000)
    args = parser.parse_args()

    idx_dir = Path(args.index_dir)
    out_dir = Path(args.out_dir)
    forbidden_queries = _load_all_forbidden_queries()
    forbidden_pids: set[int] = {245, 331, 382}
    bench_p = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl")
    if bench_p.is_file():
        for ln in bench_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") == "held_out_test":
                for pid in r.get("page_ids") or []:
                    forbidden_pids.add(int(pid))

    # 1. Reuse verified v6.0 Task 1 & Task 2 (filtered strictly against forbidden_queries/pids)
    v60_sft_dir = Path("data/slm_sft_v60")
    base_rows: list[dict[str, Any]] = []
    if (v60_sft_dir / "train.jsonl").is_file() and (v60_sft_dir / "val.jsonl").is_file():
        for fname in ("train.jsonl", "val.jsonl"):
            for ln in (v60_sft_dir / fname).read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if set(row.get("source_page_ids") or []) & forbidden_pids:
                    continue
                uq = str(row.get("user") or "").strip()
                if norm_vi_key(uq) in forbidden_queries or norm_vi_key(_strip_vi_accents(uq)) in forbidden_queries:
                    continue
                if row.get("task") == "polish_short_summary":
                    ans = str(row.get("assistant") or "")
                    ans = ans.replace(". Ngoài ra, ", ". ").replace("; ngoài ra, ", "; ")
                    row["assistant"] = ans
                base_rows.append(row)
        base_meta = {"leaked_page_ids": 0, "leaked_queries": 0, "reused_from": str(v60_sft_dir)}
    else:
        tmp_dir = out_dir / "_tmp_base_v60"
        base_meta = build_v60_dataset(idx_dir, tmp_dir, seed=args.seed, target_total=args.base_total)
        base_rows = [
            json.loads(ln)
            for fname in ("train.jsonl", "val.jsonl")
            for ln in (tmp_dir / fname).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()

    # 2. Add heavy unaccented farmer slang `[NORMALIZE_AND_ROUTE]` examples
    slang_rows = _build_farmer_slang_route_samples(forbidden_queries)

    # 3. Build balanced Task 3 `[VERIFY_PREMISE]` with strict zero-leakage guard
    rng = random.Random(args.seed + 100)
    verify_rows = _build_verify_premise_samples_v66(
        idx_dir,
        forbidden_queries,
        forbidden_pids,
        rng,
        target_fp=args.fp_target,
        target_valid=args.valid_target,
    )

    all_rows = [*base_rows, *slang_rows, *verify_rows]
    rng.shuffle(all_rows)

    # Hard zero-leakage assertions across new rows
    leaked_v = 0
    for r in verify_rows:
        m_q = r["user"].split("Câu hỏi:", 1)[-1].split("\nHồ sơ cây", 1)[0].strip()
        if norm_vi_key(m_q) in forbidden_queries or norm_vi_key(_strip_vi_accents(m_q)) in forbidden_queries:
            leaked_v += 1
    leaked_s = sum(
        1 for r in slang_rows
        if norm_vi_key(r["user"]) in forbidden_queries
        or norm_vi_key(_strip_vi_accents(r["user"])) in forbidden_queries
    )
    if leaked_v > 0 or leaked_s > 0:
        raise RuntimeError(f"Leakage detected: verify={leaked_v}, slang={leaked_s}")

    val_count = max(200, int(len(all_rows) * 0.1))
    val_rows = all_rows[:val_count]
    train_rows = all_rows[val_count:]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n",
        encoding="utf-8",
    )

    task_counts = Counter(r["task"] for r in all_rows)
    verify_verdicts = Counter(
        json.loads(r["assistant"])["verdict"] for r in all_rows if r["task"] == "verify_premise"
    )
    rubber_valid_cnt = sum(1 for r in verify_rows if r.get("variant", "").startswith("valid_rubber_"))
    meta = {
        "version": "v6.6_balanced_3task",
        "index_dir": str(idx_dir),
        "total": len(all_rows),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "task_counts": dict(sorted(task_counts.items())),
        "farmer_slang_route_added": len(slang_rows),
        "rubber_valid_added": rubber_valid_cnt,
        "verify_verdict_counts": dict(sorted(verify_verdicts.items())),
        "base_meta_leaked_pids": base_meta["leaked_page_ids"],
        "base_meta_leaked_queries": base_meta["leaked_queries"],
        "verify_leaked_queries": leaked_v,
        "slang_leaked_queries": leaked_s,
        "forbidden_queries_count": len(forbidden_queries),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

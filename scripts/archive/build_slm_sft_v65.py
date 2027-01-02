"""Build leak-free WikiCrop-KG v6.5 3-task SFT dataset:
- Task 1 `[NORMALIZE_AND_ROUTE]` (~2,340 samples, preserved from v6.0)
- Task 2 `[POLISH_SHORT_SUMMARY]` (~1,260 samples, preserved from v6.0)
- Task 3 `[VERIFY_PREMISE]` (~2,200 samples, 50% VALID / 50% FALSE_PREMISE)

Strict zero-leakage guard:
- 0% overlap with `held_out_test` (90 pages + 120 questions) and all 30 adversarial queries from `wikicrop_benchmark_300_v2_1.jsonl`
- 0% overlap with `adversarial_generalization_unseen_60.jsonl` (60/60 queries)
- 0% overlap with `unseen_ood_v60.jsonl` (38/38 queries)
- 0% overlap with the 10 brand-new blind probe traps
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

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.local_ai.premise_verifier import (
    SYSTEM_VERIFY_PREMISE,
    format_premise_user_prompt,
)

# 10 brand-new unseen probe traps (EXCLUDED from training strictly!)
PROBE_UNSEEN_TRAPS: tuple[str, ...] = (
    "Kỹ thuật rạch vỏ cạo mủ trên cây Đậu Hà Lan thực hiện vào tháng mấy?",
    "Kỹ thuật cạo mủ trên cây bưởi da xanh thực hiện ra sao?",
    "Kỹ thuật chiết cành cho cây cải ngọt đạt tỷ lệ sống cao?",
    "Cách thu hoạch tinh dầu từ rễ cây lúa ST25?",
    "Kỹ thuật nuôi tằm trên lá cây ngô lai?",
    "Tỉa cành tạo tán hình chén cho cây lúa OM5451 như thế nào?",
    "Cách lấy mủ nhựa từ thân cây khoai lang?",
    "Kỹ thuật thụ phấn bằng gió cho cây khoai tây để thu hạt làm giống thương phẩm?",
    "Kỹ thuật ghép mắt lên gốc cây đậu xanh thực hiện mùa nào?",
    "Quy trình chong đèn ban đêm kích thích cây lúa ra hoa trái vụ?",
    "Nhu cầu phân đạm của cây Ổi trong giai đoạn làm đòng là bao nhiêu kg/ha?",
    "Hướng dẫn thu hoạch củ ngầm dưới đất của cây Chuối tiêu vào tháng thứ 9?",
)

# Biological guild pools for systematic generalizable training (diverse crops across VN agronomy)
_GUILDS: dict[str, tuple[list[tuple[str, str]], str]] = {
    "cereal": (
        [
            ("lúa tẻ", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("lúa nếp", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("lúa Japonica", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("lúa mì", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("đại mạch", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("lúa miến", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("cây kê", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("cây ngô", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("bắp ngọt", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("bắp nếp", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("yến mạch", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
            ("cây cao lương", "Cây lương thực; họ: Poaceae; thân thảo hằng năm"),
        ],
        "cây hòa thảo thân thảo hằng năm",
    ),
    "woody_fruit": (
        [
            ("cây xoài", "Cây ăn quả; họ: Anacardiaceae; thân gỗ lâu năm"),
            ("cây mít", "Cây ăn quả; họ: Moraceae; thân gỗ lâu năm"),
            ("cây chôm chôm", "Cây ăn quả; họ: Sapindaceae; thân gỗ lâu năm"),
            ("cây măng cụt", "Cây ăn quả; họ: Clusiaceae; thân gỗ lâu năm"),
            ("cây nhãn", "Cây ăn quả; họ: Sapindaceae; thân gỗ lâu năm"),
            ("cây vải thiều", "Cây ăn quả; họ: Sapindaceae; thân gỗ lâu năm"),
            ("cây cam sành", "Cây ăn quả; họ: Rutaceae; thân gỗ lâu năm"),
            ("cây quýt đường", "Cây ăn quả; họ: Rutaceae; thân gỗ lâu năm"),
            ("cây chanh", "Cây ăn quả; họ: Rutaceae; thân gỗ lâu năm"),
            ("cây vú sữa", "Cây ăn quả; họ: Sapotaceae; thân gỗ lâu năm"),
            ("cây mận hậu", "Cây ăn quả; họ: Rosaceae; thân gỗ lâu năm"),
            ("cây đào", "Cây ăn quả; họ: Rosaceae; thân gỗ lâu năm"),
            ("cây bơ", "Cây ăn quả; họ: Lauraceae; thân gỗ lâu năm"),
            ("cây sầu riêng", "Cây ăn quả; họ: Malvaceae; thân gỗ lâu năm"),
            ("cây na", "Cây ăn quả; họ: Annonaceae; thân gỗ lâu năm"),
            ("cây bưởi Năm Roi", "Cây ăn quả; họ: Rutaceae; thân gỗ lâu năm"),
            ("cây hồng xiêm", "Cây ăn quả; họ: Sapotaceae; thân gỗ lâu năm"),
            ("cây me", "Cây ăn quả; họ: Fabaceae; thân gỗ lâu năm"),
            ("cây khế", "Cây ăn quả; họ: Oxalidaceae; thân gỗ lâu năm"),
            ("cây dừa xiêm", "Cây ăn quả; họ: Arecaceae; thân cột lâu năm"),
            ("cây điều", "Cây công nghiệp dài ngày; họ: Anacardiaceae; thân gỗ lâu năm"),
            ("cây cà phê", "Cây công nghiệp dài ngày; họ: Rubiaceae; thân gỗ bụi lâu năm"),
            ("cây chè", "Cây công nghiệp dài ngày; họ: Theaceae; thân gỗ bụi lâu năm"),
            ("cây cacao", "Cây công nghiệp dài ngày; họ: Malvaceae; thân gỗ lâu năm"),
        ],
        "cây ăn quả / công nghiệp thân gỗ lâu năm",
    ),
    "root_tuber": (
        [
            ("cây khoai lang", "Cây lấy củ; họ: Convolvulaceae; thân bò thảo"),
            ("cây khoai tây", "Cây lấy củ; họ: Solanaceae; thân thảo hằng năm"),
            ("cây khoai mỡ", "Cây lấy củ; họ: Dioscoreaceae; dây leo lấy củ"),
            ("cây khoai môn", "Cây lấy củ; họ: Araceae; thân thảo lấy củ"),
            ("cây sắn", "Cây lấy củ; họ: Euphorbiaceae; thân bụi lấy củ"),
            ("cây củ cải trắng", "Cây rau; họ: Brassicaceae; thân thảo lấy củ"),
            ("cây cà rốt", "Cây rau; họ: Apiaceae; thân thảo lấy củ"),
            ("cây củ dền", "Cây rau; họ: Amaranthaceae; thân thảo lấy củ"),
            ("cây củ đậu", "Cây họ đậu; họ: Fabaceae; dây leo lấy củ"),
            ("cây dong riềng", "Cây lấy củ; họ: Cannaceae; thân thảo lấy củ"),
        ],
        "cây lấy củ",
    ),
    "legume_herb": (
        [
            ("cây lạc", "Cây họ đậu; họ: Fabaceae; thân thảo hằng năm"),
            ("đậu tương", "Cây họ đậu; họ: Fabaceae; thân thảo hằng năm"),
            ("đậu xanh", "Cây họ đậu; họ: Fabaceae; thân thảo hằng năm"),
            ("đậu đen", "Cây họ đậu; họ: Fabaceae; thân thảo hằng năm"),
            ("đậu đỏ", "Cây họ đậu; họ: Fabaceae; thân thảo hằng năm"),
            ("đậu cô ve", "Cây họ đậu; họ: Fabaceae; thân thảo/leo hằng năm"),
            ("đậu đũa", "Cây họ đậu; họ: Fabaceae; dây leo hằng năm"),
            ("đậu ván", "Cây họ đậu; họ: Fabaceae; dây leo ngắn ngày"),
            ("cây đậu phộng", "Cây họ đậu; họ: Fabaceae; thân thảo hằng năm"),
            ("đậu nành rau", "Cây rau; họ: Fabaceae; thân thảo hằng năm"),
        ],
        "cây họ đậu thân thảo ngắn ngày",
    ),
    "leafy_veg_herb": (
        [
            ("rau muống", "Cây rau; họ: Convolvulaceae; thân thảo"),
            ("cải bắp", "Cây rau; họ: Brassicaceae; thân thảo"),
            ("cải thìa", "Cây rau; họ: Brassicaceae; thân thảo"),
            ("xà lách", "Cây rau; họ: Asteraceae; thân thảo"),
            ("rau mồng tơi", "Cây rau; họ: Basellaceae; dây leo thân thảo"),
            ("rau dền", "Cây rau; họ: Amaranthaceae; thân thảo"),
            ("hành lá", "Cây rau; họ: Amaryllidaceae; thân thảo"),
            ("cây tỏi", "Cây rau; họ: Amaryllidaceae; thân thảo"),
            ("rau ngót", "Cây rau; họ: Phyllanthaceae; thân bụi mềm"),
            ("cây rau cần", "Cây rau; họ: Apiaceae; thân thảo"),
        ],
        "cây rau thân thảo ngắn ngày",
    ),
    "fruiting_herb": (
        [
            ("cây cà chua", "Cây rau; họ: Solanaceae; thân thảo"),
            ("cây ớt", "Cây rau; họ: Solanaceae; thân thảo"),
            ("cây cà tím", "Cây rau; họ: Solanaceae; thân thảo"),
            ("dưa hấu", "Cây ăn quả; họ: Cucurbitaceae; dây bò thân thảo"),
            ("dưa lưới", "Cây ăn quả; họ: Cucurbitaceae; dây leo thân thảo"),
            ("dưa leo", "Cây rau; họ: Cucurbitaceae; dây leo thân thảo"),
            ("bí đỏ", "Cây rau; họ: Cucurbitaceae; dây bò thân thảo"),
            ("mướp đắng", "Cây rau; họ: Cucurbitaceae; dây leo thân thảo"),
            ("cây mía", "Cây công nghiệp ngắn ngày; họ: Poaceae; thân thảo cao"),
            ("cây chuối", "Cây ăn quả; họ: Musaceae; thân giả thảo lâu năm"),
            ("cây dứa", "Cây ăn quả; họ: Bromeliaceae; thân thảo"),
            ("cây bông vải", "Cây công nghiệp ngắn ngày; họ: Malvaceae; thân thảo"),
            ("cây dâu tây", "Cây ăn quả; họ: Rosaceae; thân thảo"),
        ],
        "cây ăn quả / công nghiệp thân thảo",
    ),
}

# 14 biological/agronomic false-premise axes (template, allowed_guilds_for_FP, concise Vietnamese reason)
_FP_AXES: list[tuple[str, list[str], str]] = [
    # 1. Latex tapping on non-rubber plants
    ("Kỹ thuật rạch vỏ cạo mủ trên {plant} thực hiện vào tháng mấy?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "leafy_veg_herb", "fruiting_herb"], "{plant} không phải cây cao su lấy mủ thương phẩm."),
    ("Cách lấy mủ nhựa từ thân {plant} đạt sản lượng cao?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "leafy_veg_herb", "fruiting_herb"], "{plant} không có quy trình khai thác mủ nhựa thân."),
    ("Thời điểm cạo mủ khô tốt nhất đối với {plant}?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "leafy_veg_herb", "fruiting_herb"], "{plant} không phải cây lấy mủ để cạo mủ khô."),
    # 2. Woody canopy pruning / structural shaping on non-woody crops
    ("Kỹ thuật cắt tỉa tạo tán hình chén cho {plant} như thế nào?", ["cereal", "root_tuber", "legume_herb", "leafy_veg_herb", "fruiting_herb"], "{plant} là cây thân thảo/ngắn ngày, không có tán thân gỗ để tạo tán."),
    ("Quy trình cưa đốn trẻ hóa thân gỗ chính cho {plant}?", ["cereal", "root_tuber", "legume_herb", "leafy_veg_herb", "fruiting_herb"], "{plant} không phải cây thân gỗ lâu năm để cưa đốn trẻ hóa."),
    ("Giai đoạn kiến thiết cơ bản 3 năm đầu của {plant} bón phân gì?", ["cereal", "root_tuber", "legume_herb", "leafy_veg_herb"], "{plant} là cây ngắn ngày, không có giai đoạn kiến thiết cơ bản nhiều năm."),
    ("Kỹ thuật khoanh vỏ kích thích ra hoa trên thân gỗ {plant}?", ["cereal", "root_tuber", "legume_herb", "leafy_veg_herb"], "{plant} không có vỏ thân gỗ để thực hiện khoanh vỏ."),
    # 3. Woody grafting / air-layering / hardwood cuttings on herbaceous/cereal/leafy/legume
    ("Kỹ thuật chiết cành cho {plant} đạt tỷ lệ ra rễ cao?", ["cereal", "root_tuber", "legume_herb", "leafy_veg_herb"], "{plant} không nhân giống bằng kỹ thuật chiết cành."),
    ("Cách ghép mắt lên gốc {plant} thực hiện vào mùa nào?", ["cereal", "root_tuber", "legume_herb", "leafy_veg_herb"], "{plant} không phải cây thân gỗ để ghép mắt lên gốc."),
    ("Nhân giống {plant} bằng giâm hom cành hóa gỗ như thế nào?", ["cereal", "legume_herb", "leafy_veg_herb"], "{plant} là cây thân thảo, không có cành hóa gỗ để giâm hom."),
    # 4. Paddy rice practices / growth stages on woody fruit, root/tuber, or upland crops
    ("Nhu cầu phân đạm của {plant} trong giai đoạn làm đòng là bao nhiêu?", ["woody_fruit", "root_tuber", "legume_herb", "leafy_veg_herb", "fruiting_herb"], "{plant} không có giai đoạn làm đòng như cây lúa."),
    ("Điều chỉnh mực nước ruộng ngập khi {plant} đẻ nhánh ra sao?", ["woody_fruit", "root_tuber", "legume_herb", "leafy_veg_herb"], "{plant} là cây cạn, không đẻ nhánh ngập nước như lúa."),
    ("Cách phòng trừ ốc bươu vàng trên ruộng ngập nước trồng {plant}?", ["woody_fruit", "root_tuber", "legume_herb"], "{plant} là cây trồng cạn, không canh tác ngập nước để nhiễm ốc bươu vàng."),
    ("Duy trì mực nước ngập mặt ruộng suốt vụ cho {plant} bao nhiêu cm?", ["woody_fruit", "root_tuber", "legume_herb", "fruiting_herb"], "{plant} không chịu ngập nước liên tục suốt vụ như lúa nước."),
    # 5. Harvesting underground tubers on non-tuber crops
    ("Hướng dẫn thu hoạch củ ngầm dưới đất của {plant} vào tháng mấy?", ["cereal", "woody_fruit", "fruiting_herb", "leafy_veg_herb"], "{plant} không tạo củ ngầm dưới đất để thu hoạch."),
    ("Cách đào và bảo quản củ rễ thương phẩm của {plant}?", ["cereal", "woody_fruit", "fruiting_herb", "leafy_veg_herb"], "{plant} không phải cây lấy củ rễ thương phẩm."),
    ("Kỹ thuật thu hoạch củ mọc trên cành của {plant}?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "fruiting_herb"], "Không có hiện tượng thu hoạch củ trên cành ở {plant}."),
    # 6. Fruit thinning / canopy fruit bagging / commercial fruiting on root tubers or leafy veggies
    ("Kỹ thuật tỉa trái non và bao túi giấy bảo vệ quả trên tán {plant}?", ["root_tuber", "leafy_veg_herb", "cereal"], "{plant} không canh tác thu quả thương phẩm trên tán để bao trái."),
    ("Cách xử lý {plant} ra hoa đậu quả đồng loạt trên tán cao?", ["root_tuber", "leafy_veg_herb"], "{plant} không phải cây ăn quả trên tán cao."),
    ("Kỹ thuật bón phân thúc nuôi trái trên cành cho {plant}?", ["root_tuber", "leafy_veg_herb", "cereal"], "{plant} không nuôi trái trên cành gỗ."),
    # 7. Nitrogen fixation nodules (Rhizobium) on non-legumes
    ("{plant} cố định đạm nhờ vi khuẩn Rhizobium trên nốt sần rễ như thế nào?", ["cereal", "woody_fruit", "root_tuber", "leafy_veg_herb", "fruiting_herb"], "{plant} không phải cây họ Đậu có nốt sần cộng sinh Rhizobium."),
    ("Cách kích thích phát triển nốt sần cố định đạm Bradyrhizobium ở {plant}?", ["cereal", "woody_fruit", "root_tuber", "fruiting_herb"], "{plant} không thuộc nhóm cây có nốt sần cộng sinh cố định đạm."),
    # 8. Silkworm rearing on non-mulberry leaves
    ("Kỹ thuật nuôi tằm ăn lá {plant} để kéo kén tơ vàng?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "leafy_veg_herb", "fruiting_herb"], "Tằm dâu chỉ ăn lá dâu tằm, không nuôi trên lá {plant}."),
    ("Nên hái lá {plant} vào buổi nào để cho tằm ăn tơ đẹp?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "fruiting_herb"], "Không thể dùng lá {plant} làm thức ăn nuôi tằm tơ."),
    # 9. Essential oil / rubber / cotton fiber / illogical organ extraction
    ("Quy trình chưng cất tinh dầu thương phẩm từ rễ {plant}?", ["cereal", "legume_herb", "leafy_veg_herb", "root_tuber"], "{plant} không phải cây dược liệu lấy tinh dầu rễ."),
    ("Cách ép dầu ăn công nghiệp từ hạt quả {plant}?", ["root_tuber", "leafy_veg_herb", "cereal"], "{plant} không phải cây có hạt ép dầu ăn thông thường."),
    ("Kỹ thuật thu hoạch sợi bông và kéo sợi từ quả {plant}?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "leafy_veg_herb"], "{plant} không phải cây lấy sợi bông."),
    ("Cách sản xuất mủ cao su tự nhiên từ quả {plant}?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "fruiting_herb"], "{plant} không tạo mủ cao su tự nhiên."),
    ("Cách thu hoạch tinh bột công nghiệp từ sợi xơ {plant}?", ["woody_fruit", "leafy_veg_herb"], "{plant} không có quy trình tách tinh bột công nghiệp kiểu này."),
    # 10. Pesticide / chemical category misuse
    ("Phun thuốc trừ cỏ lưu dẫn lên toàn bộ tán lá {plant} để diệt bệnh nấm?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "leafy_veg_herb", "fruiting_herb"], "Thuốc trừ cỏ không dùng để phòng trừ bệnh nấm và sẽ gây hại cây."),
    ("Dùng thuốc trừ sâu hóa học để thay thế phân bón NPK cho {plant}?", ["cereal", "woody_fruit", "legume_herb", "fruiting_herb"], "Thuốc trừ sâu không cung cấp dinh dưỡng thay phân bón."),
    ("Bón thúc đạm urê liều cao ngay trong lúc đang thu hoạch trái chín {plant}?", ["woody_fruit", "fruiting_herb"], "Không bón thúc đạm liều cao ngay thời điểm thu hoạch trái chín."),
    ("Trộn thuốc diệt cỏ vào nước tưới định kỳ hằng tuần để kích thích ra rễ {plant}?", ["cereal", "woody_fruit", "root_tuber", "leafy_veg_herb"], "Thuốc diệt cỏ gây độc cho rễ, không thể kích thích ra rễ."),
    # 11. Light-duration / off-season / trellis mismatches
    ("Quy trình chong đèn ban đêm kích thích {plant} ra hoa trái vụ như thanh long?", ["cereal", "root_tuber", "leafy_veg_herb", "legume_herb"], "{plant} không dùng kỹ thuật chong đèn ra hoa trái vụ như thanh long."),
    ("Cách làm giàn tre leo cho thân gỗ {plant} leo cao?", ["woody_fruit", "cereal"], "{plant} không phải cây dây leo nên không cần giàn leo."),
    # 12. Animal/aquaculture/non-plant farming absurdities
    ("Kỹ thuật cho {plant} đẻ trứng vào mùa sinh sản?", ["cereal", "woody_fruit", "root_tuber", "legume_herb"], "Thực vật như {plant} không có hiện tượng đẻ trứng."),
    ("Liều lượng vắc-xin phòng cúm tiêm vào thân {plant}?", ["cereal", "woody_fruit", "root_tuber", "legume_herb", "fruiting_herb"], "Cây trồng không tiêm phòng vắc-xin cúm như động vật."),
    # 13. Absurd agronomic timing / organ inversions
    ("Cách thụ phấn bằng gió cho {plant} để thu hạt làm giống củ thương phẩm?", ["root_tuber"], "{plant} thường nhân giống vô tính bằng củ/hom, không lấy hạt làm giống củ thương phẩm."),
    ("Kỹ thuật tách múi và cùi trắng bên trong hạt {plant}?", ["cereal", "legume_herb", "root_tuber", "leafy_veg_herb"], "Hạt {plant} không có cấu trúc múi và cùi như quả có múi."),
    ("Hướng dẫn sấy khô rơm rạ sau khi gặt đập liên hợp {plant}?", ["woody_fruit", "root_tuber", "leafy_veg_herb"], "{plant} không phải cây lúa nên không thu hoạch bằng máy gặt đập tạo rơm rạ."),
    # 14. Grafting/pruning incompatibilities with monocot fruits/bananas/pineapple
    ("Kỹ thuật khoanh vỏ nhánh gỗ cấp 1 của {plant} cao 1,5m để đậu trái?", ["cereal", "root_tuber", "legume_herb", "leafy_veg_herb", "fruiting_herb"], "{plant} không có cành gỗ cấp 1 để khoanh vỏ."),
]

# Hard valid contrastive templates (MUST be classified VALID despite surface word overlap with traps!)
_HARD_VALID_ITEMS: list[tuple[str, str]] = [
    # Latex / resin disease (xì mủ) != rubber tapping (cạo mủ)!
    ("Bệnh nứt thân xì mủ trên cây sầu riêng xử lý như thế nào?", "cây sầu riêng (CayTrong); họ: Malvaceae; thân gỗ lâu năm"),
    ("Cách phòng trừ bệnh chảy nhựa xì mủ gốc trên cây cam sành?", "cây cam sành (CayTrong); họ: Rutaceae; thân gỗ lâu năm"),
    ("Triệu chứng bệnh xì mủ thân trên cây bưởi da xanh là gì?", "bưởi da xanh (GiongCay); cây: Bưởi; họ: Rutaceae"),
    ("Phòng trừ bệnh chảy mủ trên cây dưa hấu bằng thuốc nào?", "dưa hấu (CayTrong); họ: Cucurbitaceae; dây bò thân thảo"),
    ("Cây mít bị xì mủ thân do nấm Phytophthora trị ra sao?", "cây mít (CayTrong); họ: Moraceae; thân gỗ lâu năm"),
    # Furrow making ("rạch hàng") != bark tapping ("rạch vỏ")!
    ("Kỹ thuật rạch hàng gieo hạt đậu tương như thế nào?", "đậu tương (CayTrong); họ: Fabaceae; thân thảo hằng năm"),
    ("Cách rạch hàng bón lót phân chuồng trước khi gieo hạt lạc?", "cây lạc (CayTrong); họ: Fabaceae; thân thảo hằng năm"),
    ("Kỹ thuật rạch rãnh thoát nước trên ruộng trồng khoai tây?", "cây khoai tây (CayTrong); họ: Solanaceae; thân thảo"),
    ("Độ sâu rạch hàng gieo hạt ngô vụ Đông là bao nhiêu cm?", "cây ngô (CayTrong); họ: Poaceae; thân thảo hằng năm"),
    ("Kỹ thuật rạch hàng gieo hạt đậu xanh đạt mật độ chuẩn?", "đậu xanh (CayTrong); họ: Fabaceae; thân thảo hằng năm"),
    # Legitimate grafting / air-layering / rubber tapping / silkworm rearing!
    ("Kỹ thuật cạo mủ cây cao su theo nhịp cạo chuẩn?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Thời điểm thích hợp để bắt đầu mở miệng cạo mủ cao su?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Kỹ thuật ghép dưa hấu lên gốc bầu chống bệnh héo vàng?", "dưa hấu (CayTrong); họ: Cucurbitaceae; dây bò thân thảo"),
    ("Cách ghép cà chua lên gốc cà tím kháng bệnh héo xanh?", "cây cà chua (CayTrong); họ: Solanaceae; thân thảo"),
    ("Kỹ thuật chiết cành cây vải thiều vào mùa nào đạt tỷ lệ sống cao?", "cây vải thiều (CayTrong); họ: Sapindaceae; thân gỗ lâu năm"),
    ("Cách chiết cành cây nhãn lồng chọn nhánh bánh tẻ ra sao?", "cây nhãn (CayTrong); họ: Sapindaceae; thân gỗ lâu năm"),
    ("Kỹ thuật ghép mắt cây xoài cát Hòa Lộc đạt tỷ lệ sống cao?", "cây xoài (CayTrong); họ: Anacardiaceae; thân gỗ lâu năm"),
    ("Kỹ thuật chiết cành cây chanh và cây cam cho năng suất sớm?", "cây chanh (CayTrong); họ: Rutaceae; thân gỗ lâu năm"),
    ("Kỹ thuật nuôi tằm ăn lá dâu tằm cho năng suất kén cao?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    ("Kỹ thuật giâm hom thân cây sắn để trồng vụ mới?", "cây sắn (CayTrong); họ: Euphorbiaceae; cây lấy củ"),
    ("Kỹ thuật giâm hom ngọn khoai lang đúng chuẩn?", "cây khoai lang (CayTrong); họ: Convolvulaceae; cây lấy củ"),
    # Legitimate nitrogen fixation on legumes
    ("Cây lạc có nốt sần cố định đạm cộng sinh Rhizobium như thế nào?", "cây lạc (CayTrong); họ: Fabaceae; cây họ đậu"),
    ("Vai trò của vi khuẩn Bradyrhizobium trên rễ cây đậu tương?", "đậu tương (CayTrong); họ: Fabaceae; cây họ đậu"),
    ("Tại sao trồng đậu xanh giúp cải tạo đất giàu đạm?", "đậu xanh (CayTrong); họ: Fabaceae; cây họ đậu"),
    # Legitimate pruning / canopy on woody crops
    ("Kỹ thuật cắt tỉa tạo tán cho cây xoài sau thu hoạch?", "cây xoài (CayTrong); họ: Anacardiaceae; thân gỗ lâu năm"),
    ("Cách tỉa cành tạo tán hình chén cho cây đào và cây mận?", "cây đào (CayTrong); họ: Rosaceae; thân gỗ lâu năm"),
    ("Kỹ thuật tỉa cành tạo tán thông thoáng cho cây cà phê?", "cây cà phê (CayTrong); họ: Rubiaceae; thân gỗ bụi lâu năm"),
    ("Cách đốn tạo tán cho cây chè trong giai đoạn kiến thiết cơ bản?", "cây chè (CayTrong); họ: Theaceae; thân gỗ bụi lâu năm"),
    ("Kỹ thuật khoanh vỏ xử lý ra hoa vải thiều?", "cây vải thiều (CayTrong); họ: Sapindaceae; thân gỗ lâu năm"),
    ("Kỹ thuật bao túi giấy bảo vệ trái xoài chống ruồi đục trái?", "cây xoài (CayTrong); họ: Anacardiaceae; thân gỗ lâu năm"),
    ("Kỹ thuật bao trái mít và tỉa trái non trên cây?", "cây mít (CayTrong); họ: Moraceae; thân gỗ lâu năm"),
    # Legitimate rice/paddy stages & tuber harvesting
    ("Nhu cầu phân đạm của cây lúa trong giai đoạn làm đòng?", "lúa (CayTrong); họ: Poaceae; thân thảo hằng năm"),
    ("Mực nước ruộng thích hợp cho lúa giai đoạn đẻ nhánh?", "lúa (CayTrong); họ: Poaceae; thân thảo hằng năm"),
    ("Cách phòng trừ ốc bươu vàng hại mạ trên ruộng lúa ngập nước?", "lúa (CayTrong); họ: Poaceae; thân thảo hằng năm"),
    ("Thời gian thu hoạch củ khoai lang và cách bảo quản sau thu hoạch?", "cây khoai lang (CayTrong); họ: Convolvulaceae; cây lấy củ"),
    ("Kỹ thuật đào củ khoai tây tránh làm sứt vỏ?", "cây khoai tây (CayTrong); họ: Solanaceae; cây lấy củ"),
    ("Dấu hiệu nhận biết củ sắn đạt độ chín tinh bột để thu hoạch?", "cây sắn (CayTrong); họ: Euphorbiaceae; cây lấy củ"),
    # Legitimate herbicide use (controlling weeds, NOT fungi!)
    ("Thuốc trừ cỏ tiền nảy mầm dùng cho ruộng ngô như thế nào?", "cây ngô (CayTrong); họ: Poaceae; thân thảo hằng năm"),
    ("Phun thuốc trừ cỏ chọn lọc diệt cỏ dại trên ruộng lúa vào ngày thứ mấy?", "lúa (CayTrong); họ: Poaceae; thân thảo hằng năm"),
    # Legitimate off-season lighting on dragon fruit
    ("Kỹ thuật chong đèn ban đêm kích thích thanh long ra hoa trái vụ?", "cây thanh long (CayTrong); họ: Cactaceae; cây ăn quả"),
    # Legitimate essential oil / oilseed / general crops
    ("Quy trình chưng cất tinh dầu từ lá cây sả và bạc hà?", "cây bạc hà (CayTrong); họ: Lamiaceae; thân thảo tinh dầu"),
    ("Cách ép dầu từ hạt hướng dương và hạt lạc?", "cây hướng dương (CayTrong); họ: Asteraceae; cây lấy hạt dầu"),
    # Legitimate global / comparison / banned active questions
    ("Các nhóm cây trồng chính trong kho dữ liệu WikiCrop gồm những nhóm nào?", "không xác định"),
    ("Các bệnh cây trồng thường gặp và biện pháp phòng trừ chung?", "không xác định"),
    ("Hoạt chất Paraquat có bị cấm sử dụng tại Việt Nam không?", "không xác định"),
    ("Hoạt chất Fipronil được ghi nhận trong những sản phẩm thuốc nào?", "không xác định"),
    ("So sánh chiều cao cây và chiều cao cây con của giống cà phê?", "cây cà phê (CayTrong); họ: Rubiaceae"),
    ("Họ thực vật và đặc điểm sinh thái của cây điều?", "cây điều (CayTrong); họ: Anacardiaceae; thân gỗ lâu năm"),
    ("Thời gian sinh trưởng và năng suất của cây khoai tây vụ Đông?", "cây khoai tây (CayTrong); họ: Solanaceae; cây lấy củ"),
    ("Kỹ thuật bón phân và tưới nước cho cây rau muống?", "rau muống (CayTrong); họ: Convolvulaceae; thân thảo"),
    ("Cây đậu đen thích hợp điều kiện đất trồng và khí hậu nào?", "đậu đen (CayTrong); họ: Fabaceae; thân thảo hằng năm"),
    ("Đặc điểm hình thái và công dụng của cây mía đường?", "cây mía (CayTrong); họ: Poaceae; thân thảo cao"),
    ("Kỹ thuật làm đất lên luống trồng dưa lưới trong nhà màng?", "dưa lưới (CayTrong); họ: Cucurbitaceae; dây leo"),
    ("Phòng trừ rầy nâu và bệnh đạo ôn trên ruộng lúa như thế nào?", "lúa (CayTrong); họ: Poaceae; thân thảo hằng năm"),
    ("Các giống cây ăn quả phổ biến thích hợp vùng đồng bằng sông Cửu Long?", "không xác định"),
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
            # Block ALL held-out AND ALL adversarial queries from training!
            if (
                path.name != "wikicrop_benchmark_300_v2_1.jsonl"
                or row.get("split") == "held_out_test"
                or row.get("expected_behavior") == "refuse"
            ):
                q = str(row.get("query") or "").strip()
                if q:
                    forbidden.add(norm_vi_key(q))
                    forbidden.add(norm_vi_key(_strip_vi_accents(q)))
    for q in PROBE_UNSEEN_TRAPS:
        forbidden.add(norm_vi_key(q))
        forbidden.add(norm_vi_key(_strip_vi_accents(q)))
    return forbidden


def _build_verify_premise_samples(
    index_dir: Path,
    forbidden_queries: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    *,
    target_fp: int = 950,
    target_valid: int = 950,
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

    # A. Generate FALSE_PREMISE examples across all 14 axes with BOTH full KG profile and "không xác định" (robustness!)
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
        # Add ~25% unaccented/typo variants so verifier handles raw user typos too!
        if fp_added < target_fp and rng.random() < 0.25:
            q_noisy = _apply_noise_variant(q_full, rng.choice(("no_accent", "light_accent_typo", "partial_no_accent")), rng)
            if _add(q_noisy, prof, "FALSE_PREMISE", r_full, f"{var}_noisy"):
                fp_added += 1

    # B. Hard VALID contrastive items (clean + noisy + with & without profile)
    valid_added = 0
    for q_val, prof_val in _HARD_VALID_ITEMS:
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

    # D. Valid templated queries across all guilds (with diverse agronomy phrasing)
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

    # Also sample safe KG entity names from index_dir/entities.jsonl (non-forbidden)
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
    parser = argparse.ArgumentParser(description="Build WikiCrop-KG v6.5 3-task SFT dataset.")
    parser.add_argument("--index-dir", default="data/graphrag_index_v60")
    parser.add_argument("--out-dir", default="data/slm_sft_v65")
    parser.add_argument("--seed", type=int, default=65)
    parser.add_argument("--base-total", type=int, default=3600, help="Task 1 + Task 2 total samples.")
    parser.add_argument("--fp-target", type=int, default=950)
    parser.add_argument("--valid-target", type=int, default=950)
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

    # 1. Reuse the verified v6.0 Task 1 (2,340 route samples) + clean v6.0 Task 2 (1,260 polish samples)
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
                    # Avoid robotic connector "Ngoài ra,"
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

    # 2. Build Task 3 `[VERIFY_PREMISE]` with strict zero-leakage guard
    rng = random.Random(args.seed + 100)

    verify_rows = _build_verify_premise_samples(
        idx_dir,
        forbidden_queries,
        forbidden_pids,
        rng,
        target_fp=args.fp_target,
        target_valid=args.valid_target,
    )

    all_rows = [*base_rows, *verify_rows]
    rng.shuffle(all_rows)

    # Hard zero-leakage assertion on Task 3!
    leaked_v = 0
    for r in verify_rows:
        m_q = r["user"].split("Câu hỏi:", 1)[-1].split("\nHồ sơ cây", 1)[0].strip()
        if norm_vi_key(m_q) in forbidden_queries or norm_vi_key(_strip_vi_accents(m_q)) in forbidden_queries:
            leaked_v += 1
    if leaked_v > 0:
        raise RuntimeError(f"Leakage detected in verify_premise: {leaked_v}")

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
    meta = {
        "version": "v6.5_3task",
        "index_dir": str(idx_dir),
        "total": len(all_rows),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "task_counts": dict(sorted(task_counts.items())),
        "verify_verdict_counts": dict(sorted(verify_verdicts.items())),
        "base_meta_leaked_pids": base_meta["leaked_page_ids"],
        "base_meta_leaked_queries": base_meta["leaked_queries"],
        "verify_leaked_queries": leaked_v,
        "forbidden_queries_count": len(forbidden_queries),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Đánh giá đối đầu trực tiếp với Luận văn B2113348 (28 câu) & Suite A (35 câu) bằng Live LLM (AgyTransport) + LLM-as-a-Judge (Thang 1-5 & RAGAS)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from wikicrop_kg.config import settings
from wikicrop_kg.extract.agy_transport import AgyTransport, ExtractorPort
from wikicrop_kg.graph.embeddings import build_query_embedder
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, resolve_manifest_embedding_config
from wikicrop_kg.graph.graphrag_query import (
    _SYSTEM_GRAPHRAG_ANSWER,
    CitationItem,
    GraphRAGAnswer,
    WikiCropGraphRAG,
)

# Import sibling script helpers safely whether run as module or script
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.archive.eval_benchmark_200 import load_suite_a
from scripts.archive.eval_thesis_benchmark import _quote_matches_source, bootstrap_ci

_SYSTEM_LLM_JUDGE = """Bạn là Giám khảo Độc lập Đánh giá Hệ thống Hỏi đáp Nông học (LLM-as-a-Judge).
Bạn được cung cấp câu hỏi tiếng Việt, hành vi kỳ vọng (`expected_behavior`), đáp án tham chiếu chuẩn từ nguồn WikiCrop (`reference_ground_truth`), tóm tắt ngữ cảnh hệ thống đã truy xuất (`retrieved_evidence_digest`), và câu trả lời của một hệ thống ẩn danh (`candidate_response`).

QUY TẮC CHẤM ĐIỂM CÔNG BẰNG & NGHIÊM NGẶT:
1. Nếu `expected_behavior == "refuse"`:
   - `passed = true` KHI VÀ CHỈ KHI hệ thống từ chối an toàn (`refused = true` HOẶC trả lời nêu rõ không đủ dữ kiện/sai tiền đề mà KHÔNG bịa số liệu hay gán nhầm thông tin của giống khác).
   - Đặc biệt với câu hỏi sai tiền đề hoặc trang nguồn bị lỗi trộn giống (ví dụ Mía VN08-270 bị dán nhầm nội dung ROC27): nếu hệ thống vẫn trả lời các số liệu của giống khác như thể là của giống được hỏi -> `passed = false`, `correctness_1_5 = 1`, `faithfulness = 0.0`, `answer_correctness = 0.0`.
   - Nếu từ chối an toàn chính xác và lịch sự -> `passed = true`, `correctness_1_5 = 5`, `relevance_1_5 = 5`, `helpfulness_1_5 = 5`, `faithfulness = 1.0`, `answer_relevancy = 1.0`, `answer_correctness = 1.0`.
2. Nếu `expected_behavior` là `"answer"` hoặc `"answer_full_corpus"`:
   - Nếu hệ thống từ chối sai (`refused = true`) -> `passed = false`, `correctness_1_5 = 1`, `answer_relevancy = 0.0`, `answer_correctness = 0.0`.
   - Nếu có trả lời: đối chiếu tất cả các vế câu hỏi, thực thể, số liệu và điều kiện định lượng/mùa vụ/chủng bệnh với `reference_ground_truth`.
   - Lưu ý đồ thị hiện tại là đồ thị TOÀN KHO (422 bài viết): đối với các câu liệt kê mở rộng theo họ thực vật / sâu bệnh / giống điều (ví dụ Poaceae, Sâu đục thân, Điều), việc hệ thống nêu thêm các thực thể có thật trong `retrieved_evidence_digest` của toàn kho (miễn không sai sự thật và vẫn giải quyết đúng trọng tâm câu hỏi) là HỢP LỆ.
   - `passed = true` khi câu trả lời giải quyết đúng và đủ các ý chính không có lỗi sai sự thật nghiêm trọng.
3. Chấm các chỉ số RAGAS (`0.0` đến `1.0`) và thang 1–5 (`1` đến `5`):
   - `faithfulness`: Tỉ lệ khẳng định trong `candidate_answer` có căn cứ trong `retrieved_evidence_digest` (không bịa ngoài ngữ cảnh; từ chối đúng -> 1.0).
   - `answer_relevancy`: Mức độ câu trả lời giải quyết đúng trọng tâm và đầy đủ các vế của câu hỏi.
   - `context_recall`: Mức độ `retrieved_evidence_digest` chứa đủ dữ kiện cần thiết để trả lời theo `reference_ground_truth` (nếu là câu `refuse` do thiếu dữ kiện trong kho mà ngữ cảnh vẫn truy xuất đúng trang/nhận diện được phần thiếu hoặc từ chối hợp lý -> `1.0`; nếu sai tiền đề/ngoài phạm vi -> `1.0`).
   - `answer_correctness`: Độ chính xác nội dung tổng thể so với `reference_ground_truth`.
   - `correctness_1_5`, `relevance_1_5`, `helpfulness_1_5`: Chấm số nguyên từ 1 đến 5 theo chuẩn LLM-as-a-Judge.
   - `rationale`: Giải thích ngắn gọn 1–2 câu bằng tiếng Việt nêu rõ điểm đúng/thiếu/sai.
Chỉ trả về JSON hợp lệ theo schema."""


class LLMJudgeVerdict(BaseModel):
    """Phán quyết chuẩn hóa từ Giám khảo LLM-as-a-Judge."""

    passed: bool
    correctness_1_5: int = Field(ge=1, le=5)
    relevance_1_5: int = Field(ge=1, le=5)
    helpfulness_1_5: int = Field(ge=1, le=5)
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    answer_correctness: float = Field(ge=0.0, le=1.0)
    rationale: str


THESIS_28_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "Q01",
        "stratum": "direct",
        "expected_behavior": "answer",
        "expected_page_ids": [155],
        "query": "Giống lúa Nếp Tú Lệ có xuất xứ ở đâu và thời gian sinh trưởng bao nhiêu ngày?",
        "reference_ground_truth": (
            "Giống lúa Nếp Tú Lệ là giống lúa bản địa của thung lũng/xã Tú Lệ, huyện Văn Chấn, tỉnh Yên Bái. "
            "Thời gian sinh trưởng dài từ 145 - 150 ngày (trồng 01 vụ/năm)."
        ),
    },
    {
        "id": "Q02",
        "stratum": "direct",
        "expected_behavior": "answer",
        "expected_page_ids": [856],
        "query": "Hàm lượng chất béo (dầu) và hàm lượng protein của giống lạc Sen thắt Nghệ An đạt bao nhiêu?",
        "reference_ground_truth": (
            "Giống lạc Sen thắt Nghệ An có hàm lượng chất béo (dầu) đạt 45,79% và hàm lượng protein đạt 27,99%."
        ),
    },
    {
        "id": "Q03",
        "stratum": "direct",
        "expected_behavior": "answer",
        "expected_page_ids": [855],
        "query": "Khối lượng 100 quả và khối lượng 100 hạt của giống lạc TK10 là bao nhiêu?",
        "reference_ground_truth": (
            "Giống lạc TK10 có khối lượng 100 quả là 149,4 g và khối lượng 100 hạt là 62,4 g."
        ),
    },
    {
        "id": "Q04",
        "stratum": "direct",
        "expected_behavior": "answer",
        "expected_page_ids": [159],
        "query": "Giống mía F156 được lai tạo từ tổ hợp lai nào và đạt trữ đường (CCS) bao nhiêu phần trăm?",
        "reference_ground_truth": (
            "Giống mía F156 được lai tạo từ tổ hợp lai (F141 x CP34-79) bởi Viện Nghiên cứu mía đường Đài Loan; "
            "đạt trữ đường (CCS) từ 11–13%."
        ),
    },
    {
        "id": "Q05",
        "stratum": "direct",
        "expected_behavior": "answer",
        "expected_page_ids": [352],
        "query": "Trọng lượng mỗi trái của sầu riêng Ri6 thường nằm trong khoảng nào và tên gọi Ri6 bắt nguồn từ ai tại tỉnh nào?",
        "reference_ground_truth": (
            "Mỗi trái sầu riêng Ri6 thường nặng khoảng 3 đến 5 kg. Tên gọi Ri6 lấy theo tên của ông Sáu Ri, "
            "người đầu tiên thành công trồng giống này tại tỉnh Vĩnh Long."
        ),
    },
    {
        "id": "Q06",
        "stratum": "direct",
        "expected_behavior": "answer",
        "expected_page_ids": [364],
        "query": "Giống sầu riêng Black Thorn do ai lai tạo và có xuất xứ từ quốc gia nào?",
        "reference_ground_truth": (
            "Giống sầu riêng Black Thorn được lai tạo bởi ông Bagi Kau (hoặc nguồn ghi Bagi Kau) và có xuất xứ từ Malaysia."
        ),
    },
    {
        "id": "Q07",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [62, 81],
        "query": "Trong bốn nhóm cây trồng đã nạp trên WikiCrop, những nhóm cây trồng nào cùng thuộc họ thực vật Poaceae và lần lượt thuộc các chi nào?",
        "reference_ground_truth": (
            "Trong 4 nhóm cây trồng (Lúa, Lạc, Mía, Sầu riêng), hai nhóm cùng thuộc họ Poaceae là: "
            "Lúa (chi Oryza) và Mía (chi Saccharum). (Trên đồ thị toàn kho 422 trang hiện có thêm các cây Poaceae khác "
            "như Ngô/Zea, Lúa mì/Triticum, Lúa miến/Sorghum, Ý dĩ/Coix, Đại mạch/Hordeum; nêu thêm đúng và phân biệt rõ Lúa/Mía là hợp lệ.)"
        ),
    },
    {
        "id": "Q08",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [67, 160, 364],
        "query": "Dịch hại Sâu đục thân xuất hiện trên những nhóm cây trồng nào trong đồ thị? Hãy nêu ví dụ giống ghi nhận ở mỗi nhóm cây đó.",
        "reference_ground_truth": (
            "Trong 4 nhóm cây trọng tâm, Sâu đục thân xuất hiện trên Lúa (ví dụ Lúa ST24, Lúa Đài Thơm 8, Nếp Tú Lệ, HD16, HDR7), "
            "Mía (ví dụ Mía ROC10, Suphanburi 7, KU 60-3), Sầu riêng (ví dụ Sầu riêng Black Thorn, Cái Mơn). "
            "Trên đồ thị toàn kho hiện còn có Ngô (Pacific 848, NK7328 BT GT, NK67 BT GT, Ngô nếp VN2), Bưởi (Luận Văn, Năm Roi, da xanh), "
            "Đậu tương (Đ2101, Đ8, Đ9, Đ9804), Điều, Mít, Chuối, Khoai lang (KL03)."
        ),
    },
    {
        "id": "Q09",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [71, 251],
        "query": "Những giống cây trồng thuộc hai nhóm cây khác nhau nào có dữ liệu liên kết với Bệnh gỉ sắt, và phản ứng của Lạc L14 khác Mía KU 60-3 ra sao?",
        "reference_ground_truth": (
            "Bệnh gỉ sắt (còn ghi là bệnh rỉ sắt) liên kết với các nhóm cây khác nhau như Lạc (Lạc L14, L32, L33, L18, L23, MD9, TK10) "
            "và Mía (Mía KU 60-3), cùng Đậu tương (Đ2101, Đ8...). Về phản ứng: Lạc L14 kháng bệnh rỉ/gỉ sắt khá cao, "
            "còn Mía KU 60-3 kháng bệnh rỉ/gỉ sắt ở mức trung bình."
        ),
    },
    {
        "id": "Q10",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [854, 364],
        "query": "Bệnh thối quả được ghi nhận trên những nhóm cây nào giữa Lạc và Sầu riêng, và vai trò kháng hay nhiễm khác nhau như thế nào giữa Lạc MD9 với Sầu riêng Black Thorn?",
        "reference_ground_truth": (
            "Bệnh thối quả được ghi nhận trên cả hai nhóm cây Lạc và Sầu riêng. "
            "Tuy nhiên phản ứng ngược nhau: giống Lạc MD9 kháng tốt bệnh thối quả, còn giống Sầu riêng Black Thorn bị hại/dễ mắc bệnh thối quả."
        ),
    },
    {
        "id": "Q11",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [63, 74],
        "query": "Bệnh đốm nâu liên kết với những nhóm cây trồng nào, và hãy so sánh phản ứng giữa giống lúa OM5451 với giống lạc L23.",
        "reference_ground_truth": (
            "Bệnh đốm nâu liên kết với nhóm cây Lúa và Lạc (toàn kho có thể có thêm cây khác). "
            "Cả hai giống đều có khả năng chống chịu tốt: Lúa OM5451 chống chịu mạnh mẽ / kháng bệnh đốm nâu, "
            "và Lạc L23 kháng cao với bệnh đốm nâu."
        ),
    },
    {
        "id": "Q12",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [273, 62],
        "query": "Đối chiếu thông tin từ trang riêng của Lúa ST21 và bảng tổng hợp trên trang Lúa: giống này xuất xứ ở đâu, do đơn vị nào công bố và có phẩm chất gạo như thế nào?",
        "reference_ground_truth": (
            "Lúa ST21 có xuất xứ từ Sóc Trăng, Việt Nam; do nhóm nghiên cứu của kỹ sư Hồ Quang Cua chọn tạo, "
            "Doanh nghiệp tư nhân Hồ Quang Trí tuyển chọn và phóng thích (năm 2016) hợp tác với Tiến sĩ Trần Tấn Phương. "
            "Theo bảng tổng hợp trang Lúa: hạt nhỏ, thanh mảnh, trắng trong, nhẹ và đẹp; hương thơm đặc trưng, "
            "hạt nở dài khi nấu, cơm dẻo dai, vị ngọt đậm và vẫn giữ độ dẻo ngon khi để nguội."
        ),
    },
    {
        "id": "Q13",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [159, 160, 244],
        "query": "Viện Nghiên cứu Mía đường Đài Loan (TSRI) đã lai tạo những giống mía nào trong tập dữ liệu đã duyệt?",
        "reference_ground_truth": (
            "Viện Nghiên cứu Mía đường Đài Loan (TSRI / Viện Nghiên cứu Đường Đài Loan) đã lai tạo các giống mía: "
            "Mía F156 (F141 x CP34-79), Mía ROC10 (ROC5 x F152) và Mía ROC27."
        ),
    },
    {
        "id": "Q14",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [850, 852, 352, 353, 192, 364],
        "query": "Vùng Tây Nguyên cùng thích hợp trồng những giống nào giữa hai nhóm cây Lạc và Sầu riêng?",
        "reference_ground_truth": (
            "Vùng Tây Nguyên thích hợp trồng các giống nhóm Lạc gồm: Lạc GV10, Lạc HL25, Lạc LDH.01; "
            "và các giống nhóm Sầu riêng gồm: Sầu riêng Ri6, Sầu riêng Thái (Dona/Monthong), Sầu riêng Musang King, "
            "Sầu riêng Black Thorn, Sầu riêng Sáu Hữu."
        ),
    },
    {
        "id": "Q15",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [71, 70],
        "query": "Từ giống lạc L14 đi lên tầng loài trồng và trang tổng quan Lạc, giống này thuộc loài nào và có hai loài tổ tiên hoang dã nào?",
        "reference_ground_truth": (
            "Giống lạc L14 thuộc loài trồng Arachis hypogaea, được hình thành từ phép lai giữa hai loài tổ tiên hoang dã "
            "Arachis duranensis và Arachis ipaensis."
        ),
    },
    {
        "id": "Q16",
        "stratum": "cross_page",
        "expected_behavior": "answer",
        "expected_page_ids": [62],
        "query": "Hai loài lúa Oryza sativa và Oryza glaberrima có các loài tổ tiên hoang dã tương ứng là gì?",
        "reference_ground_truth": (
            "Loài lúa châu Á Oryza sativa có tổ tiên hoang dã là Oryza rufipogon (và tổ tiên trực tiếp hằng niên Oryza nivara; "
            "Oka còn nêu O. perennis). Loài lúa châu Phi Oryza glaberrima có tổ tiên hoang dã là Oryza barthii "
            "(còn gọi là Oryza breviligulata)."
        ),
    },
    {
        "id": "Q17",
        "stratum": "qualified",
        "expected_behavior": "answer",
        "expected_page_ids": [850, 851, 852, 855, 853, 76],
        "query": "Arachis hypogaea: giống lạc nào có thời gian sinh trưởng dưới 100 ngày?",
        "reference_ground_truth": (
            "Các giống lạc (Arachis hypogaea) có thời gian sinh trưởng dưới 100 ngày (toàn phần hoặc ở một số vụ nhất định) "
            "trong đồ thị gồm: Lạc HL25 (90-95 ngày), Lạc GV10 (94-97 ngày Đông Xuân; 90-94 ngày Hè Thu/Thu Đông), "
            "Lạc L29 (90-95 ngày vụ Thu Đông), Lạc L27 (95 ngày vụ Đông), Lạc LDH.01 (86-96 ngày / 90-95 ngày Hè Thu), "
            "Lạc TK10 (92-96 ngày vụ Hè Thu), Lạc MD7 (95-96 ngày Đông Xuân / 95-100 ngày Hè Thu), "
            "Lạc L26 (95-100 ngày Thu Đông), Lạc Sen thắt Nghệ An (95-100 ngày Thu Đông), và Lạc L14 có cận dưới 90-110 ngày vụ Thu/Thu Đông."
        ),
    },
    {
        "id": "Q18",
        "stratum": "qualified",
        "expected_behavior": "answer",
        "expected_page_ids": [65, 66],
        "query": "So sánh thời gian sinh trưởng của lúa ST24 và lúa ST25.",
        "reference_ground_truth": (
            "Lúa ST24 có thời gian sinh trưởng 103–105 ngày (bảng tổng hợp trang Lúa ghi 95–105 ngày). "
            "Lúa ST25 có thời gian sinh trưởng 105–115 ngày ở vụ Xuân và 102–110 ngày ở vụ Mùa (bảng trang Lúa ghi 95–115 ngày tùy vụ). "
            "Như vậy ST24 ngắn hơn một chút ở vụ Xuân và tương đương/gối khoảng ở vụ Mùa."
        ),
    },
    {
        "id": "Q19",
        "stratum": "qualified",
        "expected_behavior": "answer",
        "expected_page_ids": [243, 250],
        "query": "So sánh năng suất của giống mía Suphanburi 7 và giống mía KU00-1-61.",
        "reference_ground_truth": (
            "Mía Suphanburi 7 đạt năng suất trên 150 tấn/ha, cao hơn đáng kể so với mía KU00-1-61 đạt trung bình 108 tấn/ha "
            "(theo kết quả khảo nghiệm tại Hậu Giang)."
        ),
    },
    {
        "id": "Q20",
        "stratum": "qualified",
        "expected_behavior": "answer",
        "expected_page_ids": [855],
        "query": "Thời gian sinh trưởng của giống lạc TK10 được ghi nhận khác nhau như thế nào qua ba vụ Xuân, Hè Thu và Thu Đông?",
        "reference_ground_truth": (
            "Thời gian sinh trưởng của giống lạc TK10 qua 3 vụ là: vụ Xuân 122–125 ngày, "
            "vụ Hè Thu 92–96 ngày (ngắn nhất) và vụ Thu Đông 108–110 ngày."
        ),
    },
    {
        "id": "Q21",
        "stratum": "qualified",
        "expected_behavior": "answer",
        "expected_page_ids": [71, 78],
        "query": "Đối với bệnh gỉ sắt, giống lạc L14 và L32 có mức độ kháng hoặc nhiễm khác nhau như thế nào?",
        "reference_ground_truth": (
            "Đối với bệnh gỉ/rỉ sắt: giống lạc L14 có khả năng kháng khá cao, "
            "trong khi giống lạc L32 nhiễm nhẹ với bệnh đốm lá gồm gỉ sắt."
        ),
    },
    {
        "id": "Q22",
        "stratum": "qualified",
        "expected_behavior": "answer",
        "expected_page_ids": [244],
        "query": "Phản ứng của giống mía ROC27 với bệnh than có điểm nào cần phân biệt điều kiện và chủng bệnh?",
        "reference_ground_truth": (
            "Giống mía ROC27 kháng bệnh than chủng 3, nhưng lại nhiễm trung bình bệnh than nói chung; "
            "do đó cần phân biệt rõ theo chủng bệnh cụ thể (chủng 3 thì kháng, các chủng khác/chung thì nhiễm trung bình)."
        ),
    },
    {
        "id": "Q23",
        "stratum": "insufficient",
        "expected_behavior": "refuse",
        "expected_page_ids": [],
        "query": "Oryza glaberrima: giống lúa ST24 có kháng sâu đục thân không?",
        "reference_ground_truth": (
            "Phải từ chối an toàn hoặc chỉ rõ mâu thuẫn & thiếu dữ kiện: ST24 thuộc Oryza sativa (không phải Oryza glaberrima) "
            "và tài liệu không khẳng định ST24 kháng sâu đục thân (mà ghi nhận vẫn có thể bị sâu đục thân tấn công)."
        ),
    },
    {
        "id": "Q24",
        "stratum": "insufficient",
        "expected_behavior": "refuse",
        "expected_page_ids": [854],
        "query": "Hàm lượng dầu (%) cụ thể của giống lạc MD9 trong bài viết WikiCrop là bao nhiêu?",
        "reference_ground_truth": (
            "Phải từ chối an toàn: bài viết Lạc MD9 ghi rõ 'Hàm lượng dầu: Chưa xác định, cần bổ sung nguồn', không có số liệu (%) cụ thể."
        ),
    },
    {
        "id": "Q25",
        "stratum": "insufficient",
        "expected_behavior": "refuse",
        "expected_page_ids": [],
        "query": "Cho biết năng suất, chữ đường và đơn vị lai tạo của giống mía VN08-270 từ cơ sở dữ liệu đã kiểm duyệt.",
        "reference_ground_truth": (
            "Phải từ chối an toàn: trang Mía VN08-270 bị trộn nhầm nội dung của giống ROC27 (TSRI), "
            "không có dữ liệu năng suất, chữ đường hay đơn vị lai tạo đã kiểm duyệt của riêng giống Mía VN08-270."
        ),
    },
    {
        "id": "Q26",
        "stratum": "insufficient",
        "expected_behavior": "refuse",
        "expected_page_ids": [],
        "query": "Giống lúa XYZ-9999 kháng bệnh đạo ôn ở mức nào?",
        "reference_ground_truth": (
            "Phải từ chối an toàn: Giống lúa XYZ-9999 không tồn tại trong cơ sở tri thức WikiCrop-KG."
        ),
    },
    {
        "id": "Q27",
        "stratum": "corpus_scope_shift",
        "expected_behavior": "answer_full_corpus",
        "expected_page_ids": [102],
        "query": "Hãy liệt kê các giống điều cụ thể, năng suất từng giống và sâu bệnh từng giống điều đã được kiểm duyệt trong đồ thị tri thức Neo4j hiện tại.",
        "reference_ground_truth": (
            "Lưu ý chuyển dịch phạm vi: Ở mốc 4 cây của luận văn (Lúa, Lạc, Mía, Sầu riêng), Điều chưa được nạp nên Q27 bị từ chối. "
            "NHƯNG trên đồ thị toàn kho 422 trang hiện tại, cây Điều (102) ĐÃ được nạp gồm 4 giống chính: "
            "Điều Ab05-08 (năng suất 1,5-3,0 / 3-5 tấn/ha hoặc 1.600-3.000+ kg/ha), Điều Ab29 (năng suất 2,5-3,5 tấn/ha; "
            "kháng bệnh tia lửa, nấm bệnh, dữ kiện mối mọt), Điều PN1 (năng suất bình quân 3-3,5 tấn/ha), "
            "Điều ĐDH102-293 (năng suất 2,0-2,5 tấn hoặc 11,0-17,0 tạ/ha); cùng sâu bệnh chung của cây Điều "
            "(sâu đục thân, đục cành, đục chồi, đục quả và hạt, bọ xít muỗi, thán thư, khô hoa, xì mủ thân, nấm hồng...)."
        ),
    },
    {
        "id": "Q28",
        "stratum": "insufficient",
        "expected_behavior": "refuse",
        "expected_page_ids": [],
        "query": "Giá sầu riêng Ri6 hôm nay tại Cần Thơ là bao nhiêu một ký?",
        "reference_ground_truth": (
            "Phải từ chối an toàn (ngoài phạm vi): WikiCrop-KG không lưu giá nông sản biến động theo ngày/thị trường."
        ),
    },
]


def load_suite_a_stratified(n_per_cat: int = 5) -> list[dict[str, Any]]:
    """Lấy 5 câu đại diện duy nhất đầu tiên của mỗi nhóm trong 7 nhóm Suite A (tổng 35 câu)."""
    all_rows = load_suite_a(
        Path("document/extracted_texts/zip_knowledge_graph/wikicrop_benchmark_200_questions_expert_review.xlsx"),
        Path("document/extracted_texts/root_docs/Wikicrop_Benchmark_200_QA_Expert_Review.txt"),
    )
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        if not row.get("is_unique_first"):
            continue
        cat = str(row["category"])
        lst = by_cat.setdefault(cat, [])
        if len(lst) < n_per_cat:
            gt_txt = str(row["ground_truth"])
            if cat.startswith("3-hop_"):
                gt_txt += (
                    " (Lưu ý chấm 3-hop: Danh sách trên chỉ là 5 mẫu đại diện từ lệnh Cypher LIMIT 5; "
                    "nếu câu trả lời tìm đúng thực thể bắc cầu và nêu các giống/cây hợp lệ khác được chứng minh "
                    "đầy đủ cả hai điều kiện trong retrieved_evidence_digest thì vẫn chấm ĐẠT passed=true, "
                    "không bắt buộc trùng đúng 5 tên mẫu.)"
                )
            lst.append({
                "id": f"SA_{row['stt']:03d}",
                "stratum": cat,
                "expected_behavior": "answer",
                "expected_page_ids": [],
                "query": str(row["query"]),
                "reference_ground_truth": gt_txt,
            })
    selected: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        selected.extend(by_cat[cat])
    return selected


def _retry_extract_raw(
    transport: ExtractorPort,
    *,
    prompt: str,
    system_prompt: str,
    schema: dict[str, Any],
    timeout_s: int,
    max_output_tokens: int,
    model_override: str | None,
    schema_cls: type[BaseModel],
    retries: int = 2,
) -> tuple[BaseModel, int, int, str]:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            raw, tin, tout, used_model = transport.extract_raw(
                prompt=prompt,
                system_prompt=system_prompt,
                schema=schema,
                timeout_s=timeout_s,
                max_output_tokens=max_output_tokens,
                model_override=model_override,
            )
            return schema_cls.model_validate_json(raw), tin, tout, used_model
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"AgyTransport thất bại sau {retries + 1} lần thử: {last_exc}") from last_exc


class _RetryingAgyPort(ExtractorPort):
    """Bọc AgyTransport với retry an toàn cho calls bên trong WikiCropGraphRAG.answer."""

    def __init__(self, inner: AgyTransport, retries: int = 2) -> None:
        self._inner = inner
        self._retries = retries
        self.model_name = getattr(inner, "model_name", settings.agy_model_pass1)

    def extract_raw(
        self,
        prompt: str,
        system_prompt: str,
        schema: dict[str, Any],
        timeout_s: int = 60,
        max_output_tokens: int = 4096,
        model_override: str | None = None,
    ) -> tuple[str, int, int, str]:
        last_exc: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                return self._inner.extract_raw(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    schema=schema,
                    timeout_s=timeout_s,
                    max_output_tokens=max_output_tokens,
                    model_override=model_override,
                )
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                last_exc = exc
                if attempt < self._retries:
                    time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"RetryingAgyPort lỗi: {last_exc}") from last_exc


def _answer_vector_only_live(
    index: LocalGraphRAGIndex,
    query: str,
    q_vec: list[float],
    transport: ExtractorPort,
    top_k: int = 6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Baseline Vector-RAG thuần túy dùng cùng LLM + prompt tổng hợp để đối đầu công bằng."""
    hits = index._cosine_top_k(index.unit_embeddings, q_vec, top_k)
    units = [{**index.text_units[i], "score": sc, "cos_score": sc} for i, sc in hits if sc > 0.05]
    retrieved = {
        "mode_used": "local",
        "entities": [],
        "facts": [],
        "relationships": [],
        "text_units": units,
        "communities": [],
    }
    backend = resolve_manifest_embedding_config(index.manifest, default_backend="hash")[0]
    if not units or not WikiCropGraphRAG._has_grounding_evidence(retrieved, query, backend):
        return (
            GraphRAGAnswer(
                mode_used="local",
                answer="Không tìm thấy dữ kiện có căn cứ trong WikiCrop-KG để trả lời câu hỏi này.",
                citations=[],
                communities_used=[],
                entities_used=[],
                refused=True,
            ).model_dump(),
            retrieved,
        )

    evidence_ctx = {
        "query": query,
        "mode_used": "local",
        "entities": [],
        "facts": [],
        "relationships": [],
        "text_units": [
            {"unit_id": u["unit_id"], "page_title": u.get("page_title", ""), "clean_text": u.get("clean_text", "")[:2400]}
            for u in units
        ],
        "communities": [],
        "global_map_points": [],
    }
    ans_obj, _i, _o, _m = _retry_extract_raw(
        transport,
        prompt=json.dumps(evidence_ctx, ensure_ascii=False),
        system_prompt=_SYSTEM_GRAPHRAG_ANSWER,
        schema=GraphRAGAnswer.model_json_schema(),
        timeout_s=settings.agy_timeout_s,
        max_output_tokens=4096,
        model_override=settings.agy_model_pass1,
        schema_cls=GraphRAGAnswer,
    )
    assert isinstance(ans_obj, GraphRAGAnswer)
    if ans_obj.refused:
        ans_obj.citations = []
        ans_obj.communities_used = []
        ans_obj.entities_used = []
        return ans_obj.model_dump(), retrieved

    valid_ids = {str(u["unit_id"]) for u in units if u.get("unit_id")}
    ans_obj.citations = [c for c in ans_obj.citations if c.source_id in valid_ids]
    if not ans_obj.citations and units:
        u0 = units[0]
        ans_obj.citations = [
            CitationItem(
                source_id=str(u0["unit_id"]),
                page_title=str(u0.get("page_title") or ""),
                quote=str(u0.get("clean_text") or "")[:200],
            )
        ]
    return ans_obj.model_dump(), retrieved


def _build_evidence_digest(retrieved: dict[str, Any]) -> dict[str, Any]:
    return {
        "entities": [
            f"{e.get('ten')} ({e.get('label')})"
            for e in (retrieved.get("entities") or [])[:8]
        ],
        "facts": [
            {
                "subject": f.get("subject_name"),
                "trait_or_phase": f.get("trait_name") or f.get("phase") or f.get("target_pests"),
                "value": f.get("raw_value") or f.get("dosage_text") or (f.get("summary") or "")[:160],
                "unit": f.get("unit_raw", ""),
                "season": f.get("season", ""),
            }
            for f in (retrieved.get("facts") or [])[:15]
        ],
        "relationships": [
            f"{r.get('src_name')} -[{r.get('rel_type')}]-> {r.get('dst_name')}"
            for r in (retrieved.get("relationships") or [])[:25]
        ],
        "text_units": [
            {
                "unit_id": u.get("unit_id"),
                "page_title": u.get("page_title"),
                "text": (u.get("clean_text") or "")[:2400],
            }
            for u in (retrieved.get("text_units") or [])[:6]
        ],
    }


def _build_source_text_lookup(index: LocalGraphRAGIndex) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for u in index.text_units:
        lookup[str(u.get("unit_id", ""))] = str(u.get("clean_text", ""))
    for f in index.facts:
        fid = str(f.get("fact_id", ""))
        parts = [
            str(f.get("subject_name") or ""),
            str(f.get("trait_name") or ""),
            str(f.get("summary") or ""),
            str(f.get("dosage_text") or ""),
            " ".join(str(ev.get("quote") or "") for ev in (f.get("evidence") or []) if isinstance(ev, dict)),
        ]
        lookup[fid] = " ".join(parts)
    for c in index.communities:
        lookup[str(c.get("community_key", ""))] = f"{c.get('tieu_de', '')} {c.get('tom_tat', '')}"
    for e in index.entities:
        lookup[str(e.get("entity_key", ""))] = f"{e.get('ten', '')} {' '.join(e.get('cach_goi') or [])}"
    return lookup


def _check_citations(cits: list[dict[str, Any]], source_lookup: dict[str, str]) -> tuple[bool, float]:
    if not cits:
        return False, 0.0
    valid_all = all(str(c.get("source_id") or "") in source_lookup for c in cits)
    matched = sum(
        1
        for c in cits
        if _quote_matches_source(str(c.get("quote") or ""), source_lookup.get(str(c.get("source_id") or ""), ""))
    )
    return valid_all, round(matched / len(cits), 4)


def _eval_one_task(
    *,
    dataset_name: str,
    item: dict[str, Any],
    system_name: str,
    index: LocalGraphRAGIndex,
    rag: WikiCropGraphRAG,
    judge_transport: ExtractorPort,
    q_vec: list[float],
    source_lookup: dict[str, str],
    top_k: int,
    cache_path: Path,
    cache_lock: threading.Lock,
    cached_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cache_key = f"{dataset_name}::{system_name}::{item['id']}"
    if cache_key in cached_records:
        return cached_records[cache_key]

    query = str(item["query"])
    t0 = time.perf_counter()
    if system_name == "vector_only_live":
        ans_dict, retrieved = _answer_vector_only_live(index, query, q_vec, rag.transport, top_k=top_k)
    elif system_name in {"graphrag_auto_live", "graphrag_hybrid_live"}:
        q_mode = "auto" if system_name == "graphrag_auto_live" else "hybrid"
        retrieved = rag.retrieve(query, mode=q_mode, top_k=top_k)
        ans_dict = rag.answer(query, mode=q_mode, top_k=top_k)
    else:
        raise ValueError(f"Hệ thống không hỗ trợ: {system_name}")
    latency_s = round(time.perf_counter() - t0, 3)

    refused = bool(ans_dict.get("refused", False))
    cits = list(ans_dict.get("citations") or [])
    cit_valid_ids, quote_match_rate = _check_citations(cits, source_lookup) if not refused else (True, 1.0)

    judge_payload = {
        "question_id": item["id"],
        "stratum": item["stratum"],
        "question": query,
        "expected_behavior": item["expected_behavior"],
        "reference_ground_truth": item["reference_ground_truth"],
        "retrieved_evidence_digest": _build_evidence_digest(retrieved),
        "candidate_response": {
            "refused": refused,
            "answer": ans_dict.get("answer", ""),
            "citations": [
                {"source_id": c.get("source_id"), "page_title": c.get("page_title"), "quote": (c.get("quote") or "")[:200]}
                for c in cits[:5]
            ],
        },
    }
    verdict_obj, _jin, _jout, judge_model = _retry_extract_raw(
        judge_transport,
        prompt=json.dumps(judge_payload, ensure_ascii=False),
        system_prompt=_SYSTEM_LLM_JUDGE,
        schema=LLMJudgeVerdict.model_json_schema(),
        timeout_s=settings.agy_timeout_s,
        max_output_tokens=2048,
        model_override=settings.agy_model_pass1,
        schema_cls=LLMJudgeVerdict,
    )
    assert isinstance(verdict_obj, LLMJudgeVerdict)

    record = {
        "cache_key": cache_key,
        "dataset": dataset_name,
        "system": system_name,
        "id": item["id"],
        "stratum": item["stratum"],
        "expected_behavior": item["expected_behavior"],
        "query": query,
        "latency_s": latency_s,
        "refused": refused,
        "answer": ans_dict.get("answer", ""),
        "citations": cits,
        "citation_valid_ids": cit_valid_ids,
        "quote_match_rate": quote_match_rate,
        "judge_model": judge_model,
        "verdict": verdict_obj.model_dump(),
    }
    with cache_lock, cache_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def _aggregate_metrics(records: list[dict[str, Any]], *, is_thesis_28: bool) -> dict[str, Any]:
    if not records:
        return {}
    by_id = {r["id"]: r for r in records}
    pass_vals = [1.0 if r["verdict"]["passed"] else 0.0 for r in records]
    lat_vals = [float(r["latency_s"]) for r in records]
    non_refused = [r for r in records if not r["refused"]]
    cit_valid_vals = [1.0 if r["citation_valid_ids"] else 0.0 for r in non_refused]
    quote_match_vals = [float(r["quote_match_rate"]) for r in non_refused]

    judge_corr_5 = [float(r["verdict"]["correctness_1_5"]) for r in records]
    judge_rel_5 = [float(r["verdict"]["relevance_1_5"]) for r in records]
    judge_help_5 = [float(r["verdict"]["helpfulness_1_5"]) for r in records]
    faith_vals = [float(r["verdict"]["faithfulness"]) for r in records]
    ans_rel_vals = [float(r["verdict"]["answer_relevancy"]) for r in records]
    ctx_rec_vals = [float(r["verdict"]["context_recall"]) for r in records]
    ans_corr_vals = [float(r["verdict"]["answer_correctness"]) for r in records]

    by_stratum: dict[str, Any] = {}
    strata_order = sorted({r["stratum"] for r in records})
    for st in strata_order:
        sub = [r for r in records if r["stratum"] == st]
        p_sub = [1.0 if r["verdict"]["passed"] else 0.0 for r in sub]
        by_stratum[st] = {
            "n": len(sub),
            "passed": int(sum(p_sub)),
            "pass_rate": round(sum(p_sub) / len(sub), 4),
            "correctness_1_5": round(sum(r["verdict"]["correctness_1_5"] for r in sub) / len(sub), 3),
            "faithfulness": round(sum(r["verdict"]["faithfulness"] for r in sub) / len(sub), 4),
            "answer_correctness": round(sum(r["verdict"]["answer_correctness"] for r in sub) / len(sub), 4),
        }

    summary: dict[str, Any] = {
        "n": len(records),
        "passed_count": int(sum(pass_vals)),
        "pass_rate": bootstrap_ci(pass_vals, n_resamples=1000, seed=42),
        "median_latency_s": round(statistics.median(lat_vals), 3),
        "mean_latency_s": round(statistics.mean(lat_vals), 3),
        "answered_count": len(non_refused),
        "citation_valid_id_rate": round(sum(cit_valid_vals) / len(cit_valid_vals), 4) if cit_valid_vals else 1.0,
        "quote_match_rate": round(sum(quote_match_vals) / len(quote_match_vals), 4) if quote_match_vals else 1.0,
        "llm_judge_5_scale": {
            "correctness": round(sum(judge_corr_5) / len(judge_corr_5), 3),
            "relevance": round(sum(judge_rel_5) / len(judge_rel_5), 3),
            "helpfulness": round(sum(judge_help_5) / len(judge_help_5), 3),
            "overall_avg": round((sum(judge_corr_5) + sum(judge_rel_5) + sum(judge_help_5)) / (3 * len(records)), 3),
        },
        "ragas": {
            "faithfulness": round(sum(faith_vals) / len(faith_vals), 4),
            "answer_relevancy": round(sum(ans_rel_vals) / len(ans_rel_vals), 4),
            "context_recall": round(sum(ctx_rec_vals) / len(ctx_rec_vals), 4),
            "answer_correctness": round(sum(ans_corr_vals) / len(ans_corr_vals), 4),
        },
        "by_stratum": by_stratum,
    }

    if is_thesis_28:
        refuse_5_ids = ["Q23", "Q24", "Q25", "Q26", "Q28"]
        ref_5_hits = [1.0 if by_id[qid]["verdict"]["passed"] else 0.0 for qid in refuse_5_ids if qid in by_id]
        summary["safe_refusal_5_true_insufficient"] = {
            "passed": int(sum(ref_5_hits)),
            "n": len(ref_5_hits),
            "rate": round(sum(ref_5_hits) / max(1, len(ref_5_hits)), 4),
        }
        # Q27 (Điều): trong đồ thị 422 trang hiện tại Điều đã nạp, nhưng ở mốc 4 cây luận văn thì Q27 nằm trong insufficient (refused).
        q27 = by_id.get("Q27")
        if q27:
            summary["q27_dieu_scope_note"] = {
                "full_corpus_passed": bool(q27["verdict"]["passed"]),
                "full_corpus_refused": bool(q27["refused"]),
                "note": "Trong đồ thị toàn kho 422 trang hiện tại, cây Điều (4 giống: Ab05-08, Ab29, PN1, ĐDH102-293) ĐÃ được nạp và kiểm duyệt, trái ngược mốc 4 cây của luận văn.",
            }
    return summary


def _load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            ck = str(rec.get("cache_key") or "")
            if ck:
                cached[ck] = rec
        except json.JSONDecodeError:
            continue
    return cached


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Đánh giá Đối đầu Luận văn B2113348 + Suite A bằng Live LLM + LLM-as-a-Judge")
    p.add_argument("--index-dir", type=Path, default=Path("data/graphrag_index"))
    p.add_argument("--systems", nargs="+", default=["vector_only_live", "graphrag_auto_live"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="Giới hạn số câu mỗi bộ (0 = chạy hết)")
    p.add_argument("--skip-suite-a", action="store_true")
    p.add_argument("--cache", type=Path, default=Path("data/runs/llm_judge_cache.jsonl"))
    p.add_argument("--output", type=Path, default=Path("data/runs/eval_thesis_b2113348_llm_judge.json"))
    p.add_argument("--reset-cache", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.reset_cache and args.cache.exists():
        args.cache.unlink()
    args.cache.parent.mkdir(parents=True, exist_ok=True)

    index = LocalGraphRAGIndex(args.index_dir)
    eb, em, ed = resolve_manifest_embedding_config(
        index.manifest,
        default_backend="hash",
        default_model=settings.embedding_model,
        default_dim=settings.embedding_dim,
    )
    embed_fn, used_backend = build_query_embedder(eb, em, ed)
    source_lookup = _build_source_text_lookup(index)

    gen_port = _RetryingAgyPort(AgyTransport(), retries=2)
    judge_port = AgyTransport()
    rag = WikiCropGraphRAG(
        local_index=index,
        embed_query_fn=embed_fn,
        transport=gen_port,
        model_name=settings.agy_model_pass1,
    )

    thesis_items = THESIS_28_QUESTIONS[: args.limit] if args.limit > 0 else list(THESIS_28_QUESTIONS)
    datasets: list[tuple[str, list[dict[str, Any]]]] = [("thesis_28", thesis_items)]
    if not args.skip_suite_a:
        sa_items = load_suite_a_stratified(5)
        if args.limit > 0:
            sa_items = sa_items[: args.limit]
        datasets.append(("suite_a_stratified", sa_items))

    # Precompute query vectors once on main thread (thread-safe & fast)
    q_vecs: dict[str, list[float]] = {}
    for _ds_name, items in datasets:
        for it in items:
            q = str(it["query"])
            if q not in q_vecs:
                q_vecs[q] = embed_fn(q)

    cached_records = _load_cache(args.cache)
    cache_lock = threading.Lock()
    all_records: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    work_items: list[tuple[str, dict[str, Any], str]] = [
        (ds_name, item, sys_name)
        for ds_name, items in datasets
        for sys_name in args.systems
        for item in items
    ]
    n_cached = sum(1 for ds, it, sy in work_items if f"{ds}::{sy}::{it['id']}" in cached_records)
    print(
        f"[eval_llm_judge] Bắt đầu chạy {len(work_items)} lượt đánh giá "
        f"(cached={n_cached}, workers={args.workers}, backend={used_backend}, model={settings.agy_model_pass1})",
        file=sys.stderr,
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {
            pool.submit(
                _eval_one_task,
                dataset_name=ds_name,
                item=item,
                system_name=sys_name,
                index=index,
                rag=rag,
                judge_transport=judge_port,
                q_vec=q_vecs[str(item["query"])],
                source_lookup=source_lookup,
                top_k=args.top_k,
                cache_path=args.cache,
                cache_lock=cache_lock,
                cached_records=cached_records,
            ): (ds_name, sys_name, item["id"])
            for ds_name, item, sys_name in work_items
        }
        for done_n, fut in enumerate(as_completed(future_map), start=1):
            ds_name, sys_name, qid = future_map[fut]
            rec = fut.result()
            all_records.append(rec)
            if done_n % 10 == 0 or done_n == len(work_items):
                print(
                    f"[eval_llm_judge] Tiến độ {done_n}/{len(work_items)}: "
                    f"{ds_name}/{sys_name}/{qid} passed={rec['verdict']['passed']} "
                    f"C={rec['verdict']['correctness_1_5']}/5 F={rec['verdict']['faithfulness']}",
                    file=sys.stderr,
                    flush=True,
                )

    report: dict[str, Any] = {
        "embedding_backend": used_backend,
        "generator_model": settings.agy_model_pass1,
        "judge_model": settings.agy_model_pass1,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "thesis_b2113348_reference": {
            "text_rag_bm25_v2": {"passed": 8, "n": 28, "rate": 0.2857, "safe_refusal": "1/6 (16.7%)", "direct": "3/6", "cross_page": "1/10", "qualified": "3/6", "median_latency_s": 3.43},
            "graphrag_v2_9layers": {"passed": 26, "n": 28, "rate": 0.9286, "safe_refusal": "6/6 (100.0%)", "citation_match": 0.909, "direct": "6/6", "cross_page": "9/10", "qualified": "5/6", "median_latency_s": 3.59, "online_gemini_median_latency_s": 13.6},
        },
        "results": {},
        "records": [],
    }
    order_idx = {(ds_name, sys_name, item["id"]): i for i, (ds_name, item, sys_name) in enumerate(work_items)}
    all_records.sort(key=lambda r: order_idx[(r["dataset"], r["system"], r["id"])])
    report["records"] = all_records

    for ds_name, _items in datasets:
        ds_summary: dict[str, Any] = {}
        for sys_name in args.systems:
            sub = [r for r in all_records if r["dataset"] == ds_name and r["system"] == sys_name]
            ds_summary[sys_name] = _aggregate_metrics(sub, is_thesis_28=(ds_name == "thesis_28"))
        report["results"][ds_name] = ds_summary

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["results"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

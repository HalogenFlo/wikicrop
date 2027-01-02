"""Stage 3 AI Canonicalizer & Taxonomy Auditor dùng headless AGY (0 API key ngoài, lưu cache SQLite)."""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import content_hash, norm_vi_key, slugify_vi
from wikicrop_kg.extract.agy_transport import AgyTransport, ExtractorPort

_logger = logging.getLogger(__name__)

AI_CANON_PROMPT_VERSION = "wikicrop-ai-canon-v3"

_SYSTEM_CROP_CANON = """Bạn là chuyên gia phân loại học & nông học Việt Nam.
Nhiệm vụ: Chuẩn hóa và GỘP các ứng viên cây trồng đồng nghĩa (cùng một loài/sản phẩm nhưng gọi khác nhau theo vùng miền, tiếng Việt hoặc tên tiếng Anh/khoa học), ĐỒNG THỜI giữ TÁCH BIỆT tuyệt đối các cây đồng âm khác họ thực vật.

QUY TẮC BẮT BUỘC:
1. Gộp vào cùng một cụm `canonical_clusters` nếu là các tên gọi khác nhau của CÙNG 1 cây trồng (ví dụ: Ngô & Bắp; Lạc & Đậu phộng; Dứa, Khóm & Thơm; Khoai mì & Sắn; hoặc bất kỳ cây trồng mới nào có tên gọi khác nhau).
2. TUYỆT ĐỐI KHÔNG gộp nếu hai ứng viên thuộc hai họ/chi thực vật khác nhau rõ rệt (ví dụ: Myrtaceae/Syzygium là Mận Roi miền Nam vs Rosaceae/Prunus là Mận Bắc; hoặc các loài khác hẳn nhau thuộc cùng họ như Cải bắp vs Súp lơ).
3. Với mỗi cụm gộp, giữ `canonical_ten` là tên tiếng Việt phổ biến, rõ nghĩa nhất, và đưa TẤT CẢ các tên gọi khác vào `cach_goi[]`.
4. CHỈ dành cho ứng viên trích xuất chưa có trang riêng và chưa có phân loại sinh học (`candidate_key` kết thúc bằng `:extracted`, cả `bo`/`ho`/`chi`/`loai` đều rỗng): nếu ứng viên rõ ràng KHÔNG phải một loài cây trồng độc lập (ví dụ mùa vụ/thời điểm như *"vụ đông"* -> `"DieuKienMoiTruong"`; nhóm cây chung như *"hoa màu"*, *"rau"*, *"đậu đỗ"* -> `"NhomCay"`; danh pháp khoa học thuần túy -> `"PhanLoaiSinhHoc"`; hoặc đại từ/cụm hồi chỉ chung như *"cây này"*, *"giống này"*, *"cây trồng"* -> `"drop"`), hãy báo trong `non_crop_candidates[]`. TUYỆT ĐỐI KHÔNG gắn `non_crop_candidates` cho cây có trang riêng hoặc có phân loại sinh học.
Chỉ trả về JSON hợp lệ theo schema."""

_SYSTEM_CONCEPT_CANON = """Bạn là chuyên gia chuẩn hóa từ vựng nông học Open-Tail cho Đồ thị Tri thức WikiCrop-KG v5.1.
Nhiệm vụ: CHỈ gộp các biến thể ĐỒNG NGHĨA 1-1 VỀ MẶT NGỮ NGHĨA (Semantic Equivalence) của cùng 1 khái niệm (`TinhTrang`, `SauBenh`, `SanPhamVatTu`, `HoatChatDuongChat`, `GiaiDoanSinhTruong`, `DieuKienMoiTruong`, `BoPhanCay`, `DiaDanh`).

QUY TẮC BẮT BUỘC — GỘP THEO NGHĨA, KHÔNG GỘP THEO CHỮ TRÙNG:
1. CHỈ GỘP khi 2 tên chỉ cùng 1 đối tượng/ý nghĩa 1-1:
   - Lỗi chính tả/OCR: `Aliette` & `Alliette`, `Clothianidin` & `Clothianidine`, `Phytopthora` & `Phytophthora sp`, `P205` & `P2O5`.
   - Từ viết tắt chuẩn hoặc tên khoa học <-> tên Việt của CÙNG 1 khái niệm: `ĐBSCL` & `Đồng bằng sông Cửu Long`, `Bệnh vàng lá Greening` & `Huanglongbing`.
   - Đồng nghĩa 1-1 hiển nhiên: `quả` & `trái`, `Bệnh đốm nâu` & `Đốm nâu`, `Thành trùng` & `Trưởng thành`, `Hình dạng quả` & `Dạng quả`, `Hàm lượng chất khô` & `Độ Brix`, `Vị quả` & `Hương vị quả`, `Chất lượng gạo` & `Phẩm chất gạo`, `hạn` & `khô hạn`, `sau thu hoạch` & `sau khi thu hoạch`.
   - Quy đổi ký hiệu dinh dưỡng chuẩn: `N` = `đạm` (`nitơ`), `P2O5` = `lân` = `phốt pho` (`phosphorus`), `K2O` = `kali` (`potassium`). Tuyệt đối KHÔNG hoán đổi hay gộp nhầm `P2O5`/`lân` với `K2O`/`kali` hoặc `N`/`đạm`.
2. TUYỆT ĐỐI CẤM GỘP (dù có chung từ khóa):
   - CẤM gộp khái niệm chung với khái niệm gắn riêng 1 loài cây (`Hoa` != `Hoa bưởi`, `Lá` != `Lá bưởi`, `Quả` != `Quả bưởi`, `Vỏ quả` != `Vỏ quả bưởi`, `Rễ` != `Rễ bưởi`) và CẤM gộp danh từ chung bậc trên với đối tượng cụ thể (`Rầy` != `Rầy mềm` / `Rầy nâu`, `Sâu` != `Sâu đục thân`, `Bệnh` != `Bệnh đốm lá`, `Sùng`/`Mọt` != `Sùng đục củ`).
   - CẤM gộp địa danh khác cấp hành chính (`xã`/`thôn`/`huyện` != `tỉnh`/`vùng`, vd `xã Phước Mỹ Trung, huyện Mỏ Cày Bắc, tỉnh Bến Tre` != `Bến Tre`; chỉ gộp `Bến Tre` & `tỉnh Bến Tre` & `Bến Tre, Việt Nam`).
   - CẤM gộp nguyên liệu thô với chế phẩm/sản phẩm chế biến hoặc thông số vật liệu với vật dụng (`ngô` != `bột ngô`, `Lưới nhựa 49 lỗ.cm-2` != `túi bao trái chuyên dùng`, các công thức NPK khác tỷ lệ).
   - CẤM gộp hai sâu bệnh, hai hoạt chất, hai tính trạng/giai đoạn khác nghĩa (vd `Màu sắc quả khi nhỏ` != `Màu sắc quả khi chín`).
- Với `TinhTrang`: đề xuất thêm `canonical_unit` (`tấn/ha`, `ngày`, `cm`, `g`, `%`, `pH`, hoặc `""`) và `scale_type` (`ratio`, `interval`, `ordinal`, `nominal`).
Chỉ trả về JSON hợp lệ theo schema."""

_SYSTEM_CONCEPT_MERGE_ONLY = """Bạn là chuyên gia hợp nhất khái niệm đồng nghĩa liên lô (Cross-Batch Semantic Equivalence Merger) cho WikiCrop-KG v5.1.
Đầu vào là TOÀN BỘ danh sách các đại diện khái niệm của cùng một nhãn (`sub_label`).
Nhiệm vụ: CHỈ xuất ra trong `clusters[]` những nhóm **THỰC SỰ ĐỒNG NGHĨA NGỮ NGHĨA 1-1** cần GỘP lại (>= 2 phần tử trong `member_names`). KHÔNG cần xuất lại các mục đứng một mình (hệ thống tự động giữ nguyên).

BẮT BUỘC QUÉT KỸ CÁC CẶP KHÁC CHỮ CÁI ĐẦU CÙNG NGHĨA 1-1:
- `GiaiDoanSinhTruong`: các cách diễn đạt cùng một mốc sinh trưởng (`Sau thu hoạch` = `Sau thu hoạch quả` = `Sau mỗi vụ thu hoạch` = `Sau mỗi đợt thu hoạch`; `Phân hoá mầm hoa` = `Tạo mầm hoa`; `Chưa ra hoa trái` = `Cây chưa có quả`; `Trồng` = `Trồng mới`; `Ra hoa` = `Xử lý ra hoa` nếu chỉ cùng pha ra hoa hay tách nếu là kỹ thuật — chỉ gộp khi cùng mốc sinh học).
- `TinhTrang`: các cách diễn đạt cùng một chỉ tiêu đo lường (`Vị quả` = `Hương vị quả`; `Chất lượng gạo` = `Phẩm chất gạo`; `Chất lượng cơm` = `Đặc tính cơm`; `Hàm lượng chất khô` = `Độ Brix`; `Trọng lượng quả` = `Trọng lượng trung bình của trái`; `Hàm lượng hữu cơ trong đất` = `Hàm lượng hữu cơ đất thích hợp`; `pH nước của đất` = `Độ pH nước thích hợp`).
- `SauBenh`: dạng đầy đủ và viết gọn của CÙNG 1 sâu/bệnh (`Bệnh loét` = `Bệnh loét lá`; `Sâu đục thân` = `Sâu đục thân cành`; `Bệnh đạo ôn` = `đạo ôn`; `Bệnh đốm nâu` = `đốm nâu`).

VẪN GIỮ TUYỆT ĐỐI 4 RÀO CHẮN CẤM GỘP NHẦM:
1. CẤM gộp khái niệm chung với tên gắn riêng loài cây (`Hoa` != `Hoa bưởi`, `Lá` != `Lá bưởi`, `Quả` != `Quả bưởi`, `Rễ` != `Rễ bưởi`) và danh từ chung bậc trên với đối tượng cụ thể (`Rầy` != `Rầy mềm`, `Sâu` != `Sâu đục thân`, `Bệnh` != `Bệnh đốm lá`, `Sùng`/`Mọt` != `Sùng đục củ`).
2. CẤM gộp địa danh khác cấp hành chính (`xã`/`thôn`/`huyện` != `tỉnh`/`vùng`).
3. CẤM gộp nguyên liệu thô với chế phẩm/thông số (`ngô` != `bột ngô`, `Lưới nhựa 49 lỗ.cm-2` != `túi bao trái`).
4. CẤM gộp hai tính trạng/sâu bệnh/hoạt chất/giai đoạn khác bản chất (`khi nhỏ` != `khi chín`, `Ca` != `CaO`, và tuyệt đối không hoán đổi hay gộp chéo `P2O5`/`lân` với `K2O`/`kali` hay `N`/`đạm`).
Chỉ trả về JSON hợp lệ theo schema.
Đồng nghĩa ví dụ: N = đạm (nitơ); P2O5 = lân = phốt pho (phosphorus); K2O = kali (potassium); thành trùng = trưởng thành."""


_SYSTEM_TAXONOMY_AUDIT = """Bạn là chuyên gia thẩm định phân loại học thực vật (Plant Taxonomy Auditor).
Hãy kiểm tra danh sách các trang WikiCrop (gồm `page_id`, `title`, `bo`, `ho`, `chi`, `loai`, `snippet`).
Nhiệm vụ: Phát hiện MỌI trang bị lỗi copy-paste hoặc gán sai Họ/Chi/Loài so với tên cây (ví dụ: tên là cây họ Chuối nhưng Infobox lại ghi `Corchorus capsularis`/Malvaceae; hoặc tên là Mận Tam Hoa của miền Bắc nhưng lại gán `Syzygium`/Myrtaceae; hoặc bất kỳ sự bất tương thích sinh học rõ ràng nào).
Chỉ báo cáo các bất thường có bằng chứng rõ trong đầu vào. Trả về JSON theo schema."""

_SYSTEM_RESOLVER_AUDIT = """Bạn là Kiểm toán viên Chuẩn hóa Thực thể Độc lập (Adversarial Resolver Auditor).
Nhiệm vụ: Phản biện danh sách cụm đồng nghĩa (`proposed_clusters`) so với nguyên tắc ĐỒNG NGHĨA NGỮ NGHĨA 1-1:
1. GỘP NHẦM (`false_merges`) — KIỂM TRA NGHIÊM NGẶT NHẤT:
   - Có gộp 2 cây khác Họ/Loài không?
   - Có gộp từ chung với từ gắn tên cây riêng (`Hoa` + `Hoa bưởi`, `Lá` + `Lá bưởi`, `Quả` + `Quả bưởi`) hoặc danh từ chung bậc trên với đối tượng cụ thể (`Rầy` + `Rầy mềm`, `Sâu` + `Sâu đục thân`, `Bệnh` + `Bệnh đốm lá`, `Sùng`/`Mọt` + `Sùng đục củ`) không? -> BẮT BUỘC báo `false_merges`!
   - Có gộp địa danh khác cấp hành chính (`xã`/`thôn`/`huyện` + `tỉnh`) không? -> BẮT BUỘC báo `false_merges`!
   - Có gộp nguyên liệu thô với chế phẩm (`ngô` + `bột ngô`) hoặc thông số kỹ thuật với tên vật dụng (`Lưới nhựa 49 lỗ.cm-2` + `túi bao trái`) không? -> BẮT BUỘC báo `false_merges`!
2. SÓT ĐỒNG NGHĨA (`missed_merges`): Có 2 tên gọi khác nhau của CÙNG 1 khái niệm 1-1 vẫn đang đứng tách rời không (`Bệnh đốm nâu`/`Đốm nâu`, `Thành trùng`/`Trưởng thành`, `Hàm lượng chất khô`/`Độ Brix`, `Hình dạng quả`/`Dạng quả`)?
3. CHUẨN HÓA TÊN/ĐƠN VỊ (`fixes`): Có `canonical_ten`/`ten_chuan` tối nghĩa hoặc `canonical_unit` chưa chuẩn không?
LƯU Ý ĐỒNG NGHĨA KÝ HIỆU HÓA HỌC & DINH DƯỠNG: các quy đổi chuẩn nông học (`N` = `đạm`, `P2O5` = `lân` = `phốt pho`, `K2O` = `kali`, `thành trùng` = `trưởng thành`) là ĐỒNG NGHĨA 1-1 HỢP LỆ — KHÔNG báo chúng vào `false_merges`! Ngược lại, mọi gộp chéo/hoán đổi giữa `P2O5`/`lân` với `K2O`/`kali` hoặc `N`/`đạm` BẮT BUỘC báo vào `false_merges`!
Nếu mọi cụm đã hợp lý và đầy đủ, trả `verdict: "PASS"`. Nếu cần sửa, trả `verdict: "NEEDS_REVISION"`. Chỉ trả về JSON hợp lệ theo schema."""

_SYSTEM_RESOLVER_REVISE = """Hãy hiệu chỉnh lại danh sách `proposed_clusters` theo đúng phản biện trong `audit_feedback`:
- Tách rời mọi cặp bị báo `false_merges`.
- Hợp nhất các cặp `missed_merges` (tuyệt đối tôn trọng rào chắn không gộp khác Họ thực vật).
- Áp dụng đầy đủ các chỉnh sửa `fixes`, không thêm ghi chú ngoặc kiểu `(chưa rõ đối tượng)` vào `ten_chuan`, và giữ nguyên các cụm đúng khác.
Chỉ trả về JSON hợp lệ theo schema."""


class CropCluster(BaseModel):
    canonical_ten: str = Field(min_length=1)
    member_keys: list[str] = Field(min_length=1)
    cach_goi: list[str] = Field(default_factory=list)
    rationale: str = ""


class NonCropReclassification(BaseModel):
    candidate_key: str = Field(min_length=1)
    suggested_label: Literal["NhomCay", "DieuKienMoiTruong", "PhanLoaiSinhHoc", "drop"] = "drop"
    reason: str = ""


class CropCanonicalizationResult(BaseModel):
    clusters: list[CropCluster] = Field(default_factory=list)
    non_crop_candidates: list[NonCropReclassification] = Field(default_factory=list)


class ConceptCluster(BaseModel):
    ten_chuan: str = Field(min_length=1)
    member_names: list[str] = Field(min_length=1)
    canonical_unit: str = ""
    scale_type: str = "nominal"


class ConceptCanonicalizationResult(BaseModel):
    clusters: list[ConceptCluster] = Field(default_factory=list)


class TaxonomyAnomaly(BaseModel):
    page_id: int
    title: str
    code: str
    severity: str = "tier3_blocking"
    message: str


class TaxonomyAuditResult(BaseModel):
    anomalies: list[TaxonomyAnomaly] = Field(default_factory=list)


class ResolverAuditResult(BaseModel):
    verdict: Literal["PASS", "NEEDS_REVISION"]
    false_merges: list[str] = Field(default_factory=list)
    missed_merges: list[str] = Field(default_factory=list)
    fixes: list[str] = Field(default_factory=list)
    summary: str = ""


def _families_conflict(members: list[dict[str, Any]]) -> bool:
    """Rào chắn đồng âm sinh học (Family Homonym Barrier): không bao giờ cho phép AI gộp 2 họ thực vật khác nhau."""
    fams = {
        (m.get("ho") or "").strip().lower()
        for m in members
        if (m.get("ho") or "").strip()
    }
    return len(fams) > 1


_PROCESSED_FORM_PREFIX_RE = re.compile(
    r"^(bột|nước ép|tinh dầu|dịch|cám|tro|dầu(?!\s+khoáng\b))\s+",
    re.IGNORECASE,
)
_NPK_RATIO_RE = re.compile(r"\b(?:npk\s*)?(\d{1,2}[-:]\d{1,2}[-:]\d{1,2}(?:[-+][a-z0-9]+)?)\b", re.IGNORECASE)
_PESTICIDE_FORM_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:wg|wp|sc|ec|sl|sp|gr|df|wdg|ew|me|od|fs|cs))\b", re.IGNORECASE)
_SPEC_UNIT_RE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:lỗ|cm|mm|m|w)\b|\d+\s*lỗ", re.IGNORECASE)
_ADMIN_LVL4_RE = re.compile(r"(?<!\w)(?:th\u00f4n|\u1ea5p|x\u00f3m|b\u1ea3n\s+\w+)(?!\w)", re.IGNORECASE)
_ADMIN_LVL3_RE = re.compile(r"(?<!\w)(?:x\u00e3|ph\u01b0\u1eddng|th\u1ecb tr\u1ea5n)(?!\w)", re.IGNORECASE)
_ADMIN_LVL2_RE = re.compile(r"(?<!\w)(?:huy\u1ec7n|qu\u1eadn|th\u1ecb x\u00e3|th\u00e0nh ph\u1ed1|tp)(?!\w)", re.IGNORECASE)
_BARRIER_STOP_TOKENS = frozenset({"bộ", "của", "và", "chuyên", "dùng", "loại", "các", "những", "trên", "tại"})
_NUTRIENT_N_RE = re.compile(r"\b(?:n|đạm|nitơ|nito|nitrogen|urê|ure|urea)\b", re.IGNORECASE)
_NUTRIENT_P_RE = re.compile(r"\b(?:p2o5|p205|p_2o_5|p|lân|phốt\s*pho|phot\s*pho|photpho|phospho(?:rus)?|phosphate|supe\s*lân|super\s*lân)\b", re.IGNORECASE)
_NUTRIENT_K_RE = re.compile(r"\b(?:k2o|k20|k_2o|k|kali|potassium|potash)\b", re.IGNORECASE)


def _detect_nutrient_family(name: str) -> str:
    """Phân loại nhóm dưỡng chất đa lượng đơn (N / P2O5 / K2O); trả về '' nếu là hỗn hợp NPK hoặc chất khác."""
    norm = norm_vi_key(name)
    if not norm or "npk" in norm or _NPK_RATIO_RE.search(norm):
        return ""
    has_n = bool(_NUTRIENT_N_RE.search(norm))
    has_p = bool(_NUTRIENT_P_RE.search(norm))
    has_k = bool(_NUTRIENT_K_RE.search(norm))
    hits = [tag for tag, flag in (("N", has_n), ("P2O5", has_p), ("K2O", has_k)) if flag]
    return hits[0] if len(hits) == 1 else ""


def _dia_danh_admin_level(name: str) -> int:
    norm = norm_vi_key(name)
    if "nhat_ban" in slugify_vi(name):
        return 1
    central = {"thanh_pho_can_tho", "thanh_pho_ha_noi", "tp_ho_chi_minh", "thanh_pho_ho_chi_minh", "thanh_pho_da_nang", "thanh_pho_hai_phong", "thanh_pho_hue", "tp_can_tho", "tp_ha_noi", "tp_da_nang", "tp_hai_phong", "tp_hue"}
    if slugify_vi(name) in central:
        return 1
    if _ADMIN_LVL4_RE.search(norm):
        return 4
    if _ADMIN_LVL3_RE.search(norm):
        return 3
    if _ADMIN_LVL2_RE.search(norm):
        return 2
    return 1


def _extract_crop_refs(name: str, sorted_crops: list[str]) -> tuple[str, ...]:
    norm = norm_vi_key(name)
    matched: list[str] = []
    for crop in sorted_crops:
        normalized_crop = norm_vi_key(crop)
        if re.search(rf"(?<!\w){re.escape(normalized_crop)}(?!\w)", norm):
            matched.append(normalized_crop)
    # Single-token crop names are too ambiguous in ordinary Vietnamese phrases.
    ambiguous_singletons = {"huong", "tieu", "dieu", "dau", "cam", "cai", "vang", "rau", "bo", "dua", "mit", "me", "le", "na", "oi", "sau"}
    return tuple(sorted(c for c in set(matched) if len(slugify_vi(c).split("_")) > 1 or slugify_vi(c) not in ambiguous_singletons))


def _lexical_stems(text: str) -> set[str]:
    toks = re.findall(r"[^\W\d_]+|\d+", norm_vi_key(text), re.UNICODE)
    return {t for t in toks if len(t) >= 2 and t not in _BARRIER_STOP_TOKENS}


def _pick_split_ten_chuan(original_ten: str, members: list[str]) -> str:
    orig_norm = norm_vi_key(original_ten)
    if any(norm_vi_key(m) == orig_norm for m in members):
        return original_ten
    return members[0]


def _sim_features(text: str) -> set[str]:
    norm = norm_vi_key(text)
    toks = _lexical_stems(text) | {t for t in norm.split() if t}
    compact = re.sub(r"\s+", " ", norm)
    cgrams = {compact[i : i + 3] for i in range(max(0, len(compact) - 2))}
    return toks | cgrams


def _pack_similarity_batches(
    items: list[dict[str, Any]],
    name_fn: Any,
    batch_size: int,
    *,
    anchor_short: bool = False,
) -> list[list[dict[str, Any]]]:
    """Gom các ứng viên có chung token/ký tự kề nhau vào cùng lô để giảm bỏ sót đồng nghĩa khác chữ cái đầu."""
    if len(items) <= batch_size:
        return [items]
    n = len(items)
    feats = [_sim_features(str(name_fn(it))) for it in items]
    inverted: dict[str, list[int]] = {}
    for idx, fset in enumerate(feats):
        for f in fset:
            inverted.setdefault(f, []).append(idx)

    ordered_indices: list[int] = []
    if anchor_short:
        # Ưu tiên gom nhóm các ký hiệu/tên ngắn (N, P2O5, K2O, Brix, pH...) để không bị phân tán
        seed_order = sorted(
            range(n),
            key=lambda idx: (0 if len(norm_vi_key(str(name_fn(items[idx])))) <= 12 else 1, norm_vi_key(str(name_fn(items[idx])))),
        )
    else:
        seed_order = sorted(range(n), key=lambda idx: norm_vi_key(str(name_fn(items[idx]))))

    visited: set[int] = set()
    max_df = max(250, int(0.6 * n))
    for seed in seed_order:
        if seed in visited:
            continue
        batch_idxs: list[int] = [seed]
        visited.add(seed)
        while len(batch_idxs) < batch_size:
            cand_scores: dict[int, float] = {}
            for cur in batch_idxs[-8:]:
                for feat in feats[cur]:
                    postings = inverted.get(feat, ())
                    df = len(postings)
                    if df > max_df:
                        continue
                    idf = math.log((n + 1) / (df + 1))
                    weight = idf * (1.5 if len(feat) > 3 else 1.0)
                    for nb in postings:
                        if nb not in visited:
                            cand_scores[nb] = cand_scores.get(nb, 0.0) + weight
            if not cand_scores:
                break
            best_nb = max(cand_scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            visited.add(best_nb)
            batch_idxs.append(best_nb)
        ordered_indices.extend(batch_idxs)

    return [
        [items[idx] for idx in ordered_indices[i : i + batch_size]]
        for i in range(0, len(ordered_indices), batch_size)
    ]


_LOCAL_EMBEDDER_CACHE: dict[str, Any] = {}


def _embed_concept_texts(texts: list[str]) -> list[list[float]]:
    """Tạo vector cục bộ để blocking ngữ nghĩa (ưu tiên cache local transformers, fallback hash embedding)."""
    if not texts:
        return []
    model_name = settings.embedding_model
    emb = _LOCAL_EMBEDDER_CACHE.get(model_name)
    if model_name not in _LOCAL_EMBEDDER_CACHE:
        try:
            from transformers import AutoModel, AutoTokenizer

            from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder

            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            mdl = AutoModel.from_pretrained(model_name, local_files_only=True)
            emb = LocalTransformersEmbedder(model_name, tokenizer=tok, model=mdl)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            _logger.debug("Local transformer cache unavailable for %s: %s", model_name, exc)
            emb = None
        _LOCAL_EMBEDDER_CACHE[model_name] = emb

    if emb is not None:
        try:
            return emb.embed_passages(texts)
        except (RuntimeError, ValueError, TypeError) as exc:
            _logger.debug("Local transformer embed failed, falling back to hash embedding: %s", exc)

    from wikicrop_kg.graph.embeddings import deterministic_local_embedding

    return [deterministic_local_embedding(t, 128, nonzero_fallback=True) for t in texts]


def _build_semantic_canopy_batches(
    items: list[dict[str, Any]],
    lex_batches: list[list[dict[str, Any]]],
    name_fn: Any,
    batch_size: int,
    *,
    min_sim: float = 0.25,
) -> list[list[dict[str, Any]]]:
    """Tạo các batch ứng viên chồng lấp (semantic canopies) dựa trên vector cục bộ để bắt đồng nghĩa khác từ vựng."""
    n = len(items)
    if n < 2 or len(lex_batches) <= 1 or batch_size < 2:
        return []

    item_to_idx = {id(it): idx for idx, it in enumerate(items)}
    lex_batch_of: dict[int, int] = {}
    for b_idx, b_items in enumerate(lex_batches):
        for it in b_items:
            idx = item_to_idx.get(id(it))
            if idx is not None:
                lex_batch_of[idx] = b_idx

    raw_vecs = _embed_concept_texts([str(name_fn(it)) for it in items])
    norm_vecs: list[list[float]] = []
    for vec in raw_vecs:
        norm = math.sqrt(sum(x * x for x in vec))
        norm_vecs.append([x / norm for x in vec] if norm > 0.0 else list(vec))

    # Tìm hàng xóm khác lô có độ tương đồng vector cao nhất cho từng phần tử
    cross_neighbors: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    best_cross: list[tuple[float, int]] = []
    for i in range(n):
        vi = norm_vecs[i]
        bi = lex_batch_of.get(i, -1)
        sims: list[tuple[float, int]] = []
        for j in range(n):
            if i == j or lex_batch_of.get(j, -2) == bi:
                continue
            vj = norm_vecs[j]
            sim = sum(a * b for a, b in zip(vi, vj, strict=True))
            if sim >= min_sim:
                sims.append((sim, j))
        sims.sort(key=lambda pair: (-pair[0], pair[1]))
        cross_neighbors[i] = sims[: max(4, batch_size - 1)]
        if cross_neighbors[i]:
            best_cross.append((cross_neighbors[i][0][0], i))

    if not best_cross:
        return []

    best_cross.sort(key=lambda pair: (-pair[0], pair[1]))
    max_canopies = max(2, (n + batch_size - 1) // batch_size)
    covered_pairs: set[tuple[int, int]] = set()
    canopies: list[list[dict[str, Any]]] = []

    pair_queue: list[tuple[float, int, int]] = []
    for i in range(n):
        for sim, j in cross_neighbors[i]:
            pair_queue.append((sim, i, j))
    pair_queue.sort(key=lambda t: (-t[0], t[1], t[2]))

    cur_canopy: list[int] = []
    seen_in_cur: set[int] = set()

    def _flush_canopy() -> None:
        nonlocal cur_canopy, seen_in_cur
        if len(cur_canopy) >= 2:
            for a_i in range(len(cur_canopy)):
                for b_i in range(a_i + 1, len(cur_canopy)):
                    u, v = cur_canopy[a_i], cur_canopy[b_i]
                    covered_pairs.add((min(u, v), max(u, v)))
            canopies.append([items[idx] for idx in cur_canopy])
        cur_canopy = []
        seen_in_cur = set()

    for _sim, u, v in pair_queue:
        if len(canopies) >= max_canopies:
            break
        pair_key = (min(u, v), max(u, v))
        if pair_key in covered_pairs:
            continue
        needed = (0 if u in seen_in_cur else 1) + (0 if v in seen_in_cur else 1)
        if cur_canopy and len(cur_canopy) + needed > batch_size:
            _flush_canopy()
            if len(canopies) >= max_canopies:
                break
        if u not in seen_in_cur and len(cur_canopy) < batch_size:
            seen_in_cur.add(u)
            cur_canopy.append(u)
        if v not in seen_in_cur and len(cur_canopy) < batch_size:
            seen_in_cur.add(v)
            cur_canopy.append(v)
        for nb_list in (cross_neighbors[u], cross_neighbors[v]):
            for _s2, nb2 in nb_list[:2]:
                if len(cur_canopy) >= batch_size:
                    break
                if nb2 not in seen_in_cur:
                    seen_in_cur.add(nb2)
                    cur_canopy.append(nb2)

    if len(canopies) < max_canopies and len(cur_canopy) >= 2:
        _flush_canopy()

    return canopies


def _enforce_concept_merge_barriers(
    sub_label: str,
    clusters: list[ConceptCluster],
    known_crop_names: set[str] | None = None,
) -> tuple[list[ConceptCluster], list[dict[str, Any]]]:
    """Rào chắn tất định sau AI Resolver/Auditor để chặn gộp quá tay sai ngữ nghĩa."""
    sorted_crops = sorted(
        {norm_vi_key(c) for c in (known_crop_names or set()) if len(norm_vi_key(c)) >= 2},
        key=lambda x: -len(x),
    )
    out: list[ConceptCluster] = []
    warnings: list[dict[str, Any]] = []

    for cl in clusters:
        uniq_members = list(dict.fromkeys(m.strip() for m in cl.member_names if m and m.strip()))
        if not uniq_members:
            uniq_members = [cl.ten_chuan.strip()]
        if len(uniq_members) <= 1:
            out.append(cl)
            continue

        # 1) Generic vs Crop-Specific Barrier (e.g., Hoa != Hoa bưởi, Lá != Lá bưởi)
        groups: list[tuple[str, list[str]]] = [("all", uniq_members)]
        if sorted_crops and sub_label in {"BoPhanCay", "TinhTrang", "SanPhamVatTu", "SauBenh"}:
            next_groups: list[tuple[str, list[str]]] = []
            for _tag, grp_members in groups:
                buckets: dict[tuple[str, ...], list[str]] = {}
                for m in grp_members:
                    refs = _extract_crop_refs(m, sorted_crops)
                    buckets.setdefault(refs, []).append(m)
                if len(buckets) > 1:
                    warnings.append({
                        "tier": "tier2_clustered",
                        "code": "AI_MERGE_BLOCKED_GENERIC_VS_CROP_SPECIFIC",
                        "sub_label": sub_label,
                        "ten_chuan": cl.ten_chuan,
                        "members": grp_members,
                        "message": f"Chặn AI gộp khái niệm chung với tên riêng theo cây trong '{cl.ten_chuan}': {grp_members}",
                    })
                    for k, sub_m in buckets.items():
                        next_groups.append((f"crop:{','.join(k)}", sub_m))
                else:
                    next_groups.append((_tag, grp_members))
            groups = next_groups

        # 2) Geographic Admin-Level Barrier (DiaDanh: xã/thôn/huyện != tỉnh/vùng)
        if sub_label == "DiaDanh":
            next_groups = []
            for _tag, grp_members in groups:
                buckets_lvl: dict[int, list[str]] = {}
                for m in grp_members:
                    buckets_lvl.setdefault(_dia_danh_admin_level(m), []).append(m)
                if len(buckets_lvl) > 1:
                    warnings.append({
                        "tier": "tier2_clustered",
                        "code": "AI_MERGE_BLOCKED_ADMIN_LEVEL_MISMATCH",
                        "sub_label": sub_label,
                        "ten_chuan": cl.ten_chuan,
                        "members": grp_members,
                        "message": f"Chặn AI gộp địa danh khác cấp hành chính trong '{cl.ten_chuan}': {grp_members}",
                    })
                    for lvl, sub_m in buckets_lvl.items():
                        next_groups.append((f"adm:{lvl}", sub_m))
                else:
                    next_groups.append((_tag, grp_members))
            groups = next_groups

        # 3) Processed-Form & Unrelated Technical Spec Barrier (SanPhamVatTu)
        if sub_label == "SanPhamVatTu":
            next_groups = []
            for _tag, grp_members in groups:
                proc_buckets: dict[str, list[str]] = {}
                for m in grp_members:
                    match = _PROCESSED_FORM_PREFIX_RE.match(norm_vi_key(m))
                    tag_p = match.group(1).lower() if match else ""
                    proc_buckets.setdefault(tag_p, []).append(m)
                if len(proc_buckets) > 1:
                    warnings.append({
                        "tier": "tier2_clustered",
                        "code": "AI_MERGE_BLOCKED_FORM_OR_SPEC_MISMATCH",
                        "sub_label": sub_label,
                        "ten_chuan": cl.ten_chuan,
                        "members": grp_members,
                        "message": f"Chặn AI gộp nguyên liệu thô và dạng chế biến trong '{cl.ten_chuan}': {grp_members}",
                    })
                    for pk, sub_m in proc_buckets.items():
                        next_groups.append((f"proc:{pk}", sub_m))
                else:
                    next_groups.append((_tag, grp_members))
            groups = next_groups

            # Chặn gộp thông số kỹ thuật đơn lẻ (49 lỗ.cm-2) với tên vật dụng chung không giao token
            # Distinct normalized NPK ratios and pesticide formulations are hard barriers.
            for signature_re, tag_prefix in ((_NPK_RATIO_RE, "npk"), (_PESTICIDE_FORM_RE, "form")):
                signature_groups: list[tuple[str, list[str]]] = []
                for _tag, grp_members in groups:
                    buckets: dict[str, list[str]] = {}
                    for member in grp_members:
                        match = signature_re.search(norm_vi_key(member))
                        signature = re.sub(r"\s+", "", match.group(1)).replace(":", "-").upper() if match else ""
                        buckets.setdefault(signature, []).append(member)
                    if len({key for key in buckets if key}) > 1:
                        warnings.append({"tier": "tier2_clustered", "code": "AI_MERGE_BLOCKED_FORM_OR_SPEC_MISMATCH", "sub_label": sub_label, "ten_chuan": cl.ten_chuan, "members": grp_members, "message": f"Blocked merge with differing {tag_prefix} signatures in '{cl.ten_chuan}': {grp_members}"})
                        signature_groups.extend((f"{tag_prefix}:{key or 'unspecified'}", members) for key, members in buckets.items())
                    else:
                        signature_groups.append((_tag, grp_members))
                groups = signature_groups

            spec_split_groups: list[tuple[str, list[str]]] = []
            for _tag, grp_members in groups:
                if len(grp_members) > 1 and any(_SPEC_UNIT_RE.search(m) for m in grp_members):
                    spec_only = [m for m in grp_members if _SPEC_UNIT_RE.search(m)]
                    non_spec = [m for m in grp_members if not _SPEC_UNIT_RE.search(m)]
                    if spec_only and non_spec:
                        non_spec_stems = set().union(*(_lexical_stems(m) for m in non_spec))
                        disjoint_specs = [m for m in spec_only if not (_lexical_stems(m) & non_spec_stems)]
                        if disjoint_specs:
                            kept = [m for m in grp_members if m not in disjoint_specs]
                            warnings.append({
                                "tier": "tier2_clustered",
                                "code": "AI_MERGE_BLOCKED_FORM_OR_SPEC_MISMATCH",
                                "sub_label": sub_label,
                                "ten_chuan": cl.ten_chuan,
                                "members": grp_members,
                                "message": f"Chặn AI gộp thông số vật liệu rời rạc vào '{cl.ten_chuan}': {disjoint_specs}",
                            })
                            if kept:
                                spec_split_groups.append(("kept", kept))
                            for ds in disjoint_specs:
                                spec_split_groups.append(("spec", [ds]))
                            continue
                spec_split_groups.append((_tag, grp_members))
            groups = spec_split_groups

        # 4) Nutrient Identity Barrier (HoatChatDuongChat / SanPhamVatTu): never swap/merge N vs P2O5/lân vs K2O/kali
        if sub_label in {"HoatChatDuongChat", "SanPhamVatTu"}:
            nutr_groups: list[tuple[str, list[str]]] = []
            for _tag, grp_members in groups:
                nutr_buckets: dict[str, list[str]] = {}
                for m in grp_members:
                    nutr_buckets.setdefault(_detect_nutrient_family(m), []).append(m)
                distinct_nutr = {k for k in nutr_buckets if k}
                if len(distinct_nutr) > 1:
                    warnings.append({
                        "tier": "tier2_clustered",
                        "code": "AI_MERGE_BLOCKED_NUTRIENT_CONFLICT",
                        "sub_label": sub_label,
                        "ten_chuan": cl.ten_chuan,
                        "members": grp_members,
                        "message": f"Chặn AI gộp nhầm nhóm dinh dưỡng khác nhau ({sorted(distinct_nutr)}) trong '{cl.ten_chuan}': {grp_members}",
                    })
                    for nk, sub_m in nutr_buckets.items():
                        nutr_groups.append((f"nutr:{nk or 'other'}", sub_m))
                else:
                    nutr_groups.append((_tag, grp_members))
            groups = nutr_groups

        if len(groups) == 1:
            out.append(cl)
        else:
            for _tag, sub_members in groups:
                out.append(
                    ConceptCluster(
                        ten_chuan=_pick_split_ten_chuan(cl.ten_chuan, sub_members),
                        member_names=sub_members,
                        canonical_unit=cl.canonical_unit,
                        scale_type=cl.scale_type,
                    )
                )
    return out, warnings


def filter_concept_aliases(
    sub_label: str,
    ten: str,
    aliases: list[str] | set[str],
    known_crop_names: set[str] | None = None,
) -> list[str]:
    """Loại bỏ alias thô vi phạm rào chắn ngữ nghĩa (dùng chung logic với Stage 3 barriers)."""
    clean_ten = (ten or "").strip()
    clean_aliases = [a.strip() for a in aliases if a and a.strip() and norm_vi_key(a) != norm_vi_key(clean_ten)]
    if not clean_ten or not clean_aliases:
        return []
    split_clusters, _warnings = _enforce_concept_merge_barriers(
        sub_label,
        [ConceptCluster(ten_chuan=clean_ten, member_names=[clean_ten, *clean_aliases])],
        known_crop_names=known_crop_names,
    )
    target_norm = norm_vi_key(clean_ten)
    for scl in split_clusters:
        if any(norm_vi_key(m) == target_norm for m in scl.member_names):
            return [m for m in scl.member_names if norm_vi_key(m) != target_norm]
    return []


_META_PARENS_RE = re.compile(
    r"\s*\((?:chưa rõ|không rõ|cần kiểm tra|không xác định|chú thích)[^)]*\)\s*$",
    re.IGNORECASE,
)


def _strip_llm_meta_parens(name: str, fallback_members: list[str] | None = None) -> str:
    cleaned = _META_PARENS_RE.sub("", (name or "").strip()).strip()
    if cleaned:
        return cleaned
    for m in fallback_members or []:
        c = _META_PARENS_RE.sub("", (m or "").strip()).strip()
        if c:
            return c
    return (name or "").strip()


def _pick_collapsed_ten_chuan(candidates: list[str]) -> str:
    clean = [c.strip() for c in candidates if c and c.strip()]
    if not clean:
        return ""
    return max(
        clean,
        key=lambda t: (
            1 if t[0].isupper() else 0,
            1 if len(norm_vi_key(t)) >= 4 else 0,
            1 if "(" in t else 0,
            -len(t) if len(t) > 60 else len(t),
        ),
    )


def _collapse_overlapping_concept_clusters(clusters: list[ConceptCluster]) -> list[ConceptCluster]:
    """Hợp nhất bằng Union-Find mọi cụm có chung ít nhất 1 thành viên để tránh trùng nút giữa các lô."""
    if len(clusters) <= 1:
        return list(clusters)
    parent = list(range(len(clusters)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    by_member_norm: dict[str, int] = {}
    for idx, cl in enumerate(clusters):
        for nm in (cl.ten_chuan, *cl.member_names):
            nk = norm_vi_key(nm)
            if not nk:
                continue
            prev = by_member_norm.get(nk)
            if prev is None:
                by_member_norm[nk] = idx
            else:
                _union(prev, idx)

    grouped: dict[int, list[ConceptCluster]] = {}
    for idx, cl in enumerate(clusters):
        grouped.setdefault(_find(idx), []).append(cl)

    out: list[ConceptCluster] = []
    for grp in grouped.values():
        if len(grp) == 1:
            out.append(grp[0])
            continue
        by_low: dict[str, str] = {}
        for cl in grp:
            for nm in (cl.ten_chuan, *cl.member_names):
                s = (nm or "").strip()
                if not s:
                    continue
                low = s.lower()
                if low not in by_low or (by_low[low].islower() and not s.islower()):
                    by_low[low] = s
        members = list(by_low.values())
        ten_cands = [cl.ten_chuan for cl in grp] + members
        ten_chuan = _pick_collapsed_ten_chuan(ten_cands)
        cunit = next((cl.canonical_unit.strip() for cl in grp if cl.canonical_unit.strip()), "")
        stype = next(
            (cl.scale_type.strip() for cl in grp if cl.scale_type.strip() and cl.scale_type.strip() != "nominal"),
            grp[0].scale_type.strip() or "nominal",
        )
        out.append(
            ConceptCluster(
                ten_chuan=ten_chuan,
                member_names=members or [ten_chuan],
                canonical_unit=cunit,
                scale_type=stype,
            )
        )
    return out


class AiCanonicalizer:
    """Dịch vụ chuẩn hóa đồng nghĩa & kiểm toán phân loại học 100% bằng AI (agy.exe) có cache SQLite."""

    def __init__(
        self,
        transport: ExtractorPort | None = None,
        cache_path: Path | None = None,
        *,
        model_name: str | None = None,
        max_critique_rounds: int = 0,
    ) -> None:
        self.transport: ExtractorPort = transport or AgyTransport()
        self.model_name = model_name or settings.agy_model_pass1
        self.max_critique_rounds = max(0, int(max_critique_rounds))
        self.last_barrier_warnings: list[dict[str, Any]] = []
        self.cache_path = cache_path or (settings.data_dir / "checkpoints.sqlite")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.cache_path), timeout=30.0)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_canonical_cache (
                cache_key TEXT PRIMARY KEY,
                task_kind TEXT NOT NULL,
                result_json TEXT NOT NULL,
                model_used TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _call_cached(
        self,
        task_kind: str,
        payload_obj: Any,
        system_prompt: str,
        schema_cls: type[BaseModel],
    ) -> tuple[BaseModel, bool]:
        schema = schema_cls.model_json_schema()
        cache_key = content_hash({
            "version": AI_CANON_PROMPT_VERSION,
            "task": task_kind,
            "prompt_hash": content_hash(system_prompt)[:12],
            "payload": payload_obj,
        })
        row = self._conn.execute(
            "SELECT result_json FROM ai_canonical_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is not None and row[0]:
            return schema_cls.model_validate_json(row[0]), True

        prompt_str = json.dumps(payload_obj, ensure_ascii=False)
        repair_context: str | None = None
        parsed: BaseModel | None = None
        actual_model = self.model_name
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                raw, _in, _out, actual_model = self.transport.extract_raw(
                    prompt=prompt_str, system_prompt=system_prompt, schema=schema,
                    repair_context=repair_context, timeout_s=settings.agy_timeout_s,
                    max_output_tokens=8192, model_override=self.model_name,
                )
            except Exception as exc:
                code = getattr(exc, "code", None) or getattr(getattr(exc, "error", None), "code", None) or str(exc)
                if attempt == 0 and "AGY_INVALID_RESPONSE" in str(code):
                    repair_context = json.dumps({"instruction": "\u0110\u1ea7u ra tr\u01b0\u1edbc kh\u00f4ng ph\u1ea3i JSON h\u1ee3p l\u1ec7, c\u00f3 th\u1ec3 b\u1ecb c\u1eaft c\u1ee5t. H\u00e3y r\u00fat g\u1ecdn v\u00e0 tr\u1ea3 v\u1ec1 JSON h\u1ee3p l\u1ec7."}, ensure_ascii=False)
                    last_exc = exc
                    continue
                raise
            try:
                parsed = schema_cls.model_validate_json(raw)
                break
            except (ValidationError, ValueError) as exc:
                last_exc = exc
                if attempt == 0:
                    repair_context = json.dumps(
                        {
                            "previous_output_excerpt": raw[:12000],
                            "validation_error": str(exc)[:1000],
                            "instruction": "JSON trước bị cắt cụt hoặc sai schema. Hãy rút gọn ghi chú và trả về ĐẦY ĐỦ 1 JSON hợp lệ.",
                        },
                        ensure_ascii=False,
                    )
        if parsed is None:
            assert last_exc is not None
            raise last_exc
        self._conn.execute(
            """
            INSERT INTO ai_canonical_cache (cache_key, task_kind, result_json, model_used, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                result_json=excluded.result_json,
                model_used=excluded.model_used,
                updated_at=excluded.updated_at
            """,
            (cache_key, task_kind, parsed.model_dump_json(), actual_model, time.time()),
        )
        self._conn.commit()
        return parsed, False

    @staticmethod
    def _aggregate_tax_field(members: list[dict[str, Any]], field_name: str) -> str:
        vals = sorted({str(m.get(field_name) or "").strip() for m in members if str(m.get(field_name) or "").strip()})
        return vals[0] if vals else ""

    def _run_crop_batches(
        self,
        items: list[dict[str, Any]],
        by_key: dict[str, dict[str, Any]],
        task_kind: str,
        batch_size: int,
    ) -> tuple[list[CropCluster], list[NonCropReclassification], list[dict[str, Any]], int]:
        accepted: list[CropCluster] = []
        non_crops: list[NonCropReclassification] = []
        seen_non_crop_keys: set[str] = set()
        rejected: list[dict[str, Any]] = []
        num_batches = 0
        for i in range(0, len(items), batch_size):
            num_batches += 1
            batch = items[i : i + batch_size]
            res, _cached = self._call_cached(
                task_kind,
                batch,
                _SYSTEM_CROP_CANON,
                CropCanonicalizationResult,
            )
            assert isinstance(res, CropCanonicalizationResult)
            for cl in res.clusters:
                members = [by_key[k] for k in cl.member_keys if k in by_key]
                if not members:
                    continue
                if _families_conflict(members):
                    rejected.append({
                        "tier": "tier3_blocking",
                        "code": "AI_MERGE_BLOCKED_BY_FAMILY_BARRIER",
                        "canonical_ten": cl.canonical_ten,
                        "member_keys": cl.member_keys,
                        "message": f"Chặn AI gộp cụm '{cl.canonical_ten}' vì các thành viên khác Họ thực vật.",
                    })
                    continue
                accepted.append(cl)
            for nc in res.non_crop_candidates:
                cand = by_key.get(nc.candidate_key)
                if cand is None or not nc.candidate_key.endswith(":extracted"):
                    continue
                if any(str(cand.get(f) or "").strip() for f in ("bo", "ho", "chi", "loai")):
                    continue
                if nc.candidate_key in seen_non_crop_keys:
                    continue
                seen_non_crop_keys.add(nc.candidate_key)
                non_crops.append(nc)
        return accepted, non_crops, rejected, num_batches

    def canonicalize_crops(
        self,
        crop_candidates: list[dict[str, Any]],
        *,
        batch_size: int = 25,
    ) -> tuple[CropCanonicalizationResult, list[dict[str, Any]]]:
        """Gộp đồng nghĩa cây trồng theo từng lô + vòng gộp đại diện cấp 2 kèm rào chắn Họ thực vật."""
        if not crop_candidates:
            return CropCanonicalizationResult(), []
        items = (
            sorted(
                crop_candidates,
                key=lambda c: (
                    (c.get("ho") or "").strip().lower(),
                    norm_vi_key(str(c.get("ten") or "")),
                    str(c.get("candidate_key") or ""),
                ),
            )
            if len(crop_candidates) > batch_size
            else crop_candidates
        )
        by_key = {c["candidate_key"]: c for c in crop_candidates}
        accepted_p1, non_crops_p1, rejected_warnings, num_batches = self._run_crop_batches(
            items,
            by_key,
            "crop_canonicalize",
            batch_size,
        )
        if num_batches <= 1 or len(items) <= 1:
            final_clusters, rejected_warnings = self._critique_crop_clusters(
                items,
                by_key,
                accepted_p1,
                rejected_warnings,
            )
            merged_keys = {
                k
                for cl in final_clusters
                if len([mk for mk in cl.member_keys if mk in by_key]) > 1
                for k in cl.member_keys
            }
            filtered_nc = [nc for nc in non_crops_p1 if nc.candidate_key not in merged_keys]
            return CropCanonicalizationResult(clusters=final_clusters, non_crop_candidates=filtered_nc), rejected_warnings

        # Vòng gộp cấp 2 cho các đại diện cụm từ nhiều batch (vẫn áp Family Homonym Barrier trên toàn bộ thành viên gốc)
        covered_keys: set[str] = set()
        rep_groups: list[dict[str, Any]] = []
        for cl in accepted_p1:
            valid_keys = [k for k in cl.member_keys if k in by_key and k not in covered_keys]
            if not valid_keys:
                continue
            covered_keys.update(valid_keys)
            members = [by_key[k] for k in valid_keys]
            aliases = sorted({
                *(str(a) for m in members for a in m.get("observed_aliases", [])),
                *(m["ten"] for m in members if m.get("ten")),
                *cl.cach_goi,
            })
            rep_groups.append({
                "rep_key": f"__rep_crop_{len(rep_groups)}",
                "canonical_ten": cl.canonical_ten,
                "member_keys": valid_keys,
                "cach_goi": list(cl.cach_goi),
                "rationale": cl.rationale,
                "from_cluster": True,
                "candidate": {
                    "candidate_key": f"__rep_crop_{len(rep_groups)}",
                    "ten": cl.canonical_ten,
                    "observed_aliases": aliases,
                    "bo": self._aggregate_tax_field(members, "bo"),
                    "ho": self._aggregate_tax_field(members, "ho"),
                    "chi": self._aggregate_tax_field(members, "chi"),
                    "loai": self._aggregate_tax_field(members, "loai"),
                },
            })
        for cand in items:
            ck = cand["candidate_key"]
            if ck in covered_keys:
                continue
            rep_key = f"__rep_crop_{len(rep_groups)}"
            rep_groups.append({
                "rep_key": rep_key,
                "canonical_ten": cand.get("ten", ""),
                "member_keys": [ck],
                "cach_goi": list(cand.get("observed_aliases", [])),
                "rationale": "",
                "from_cluster": False,
                "candidate": {**cand, "candidate_key": rep_key},
            })

        if len(rep_groups) <= 1:
            return CropCanonicalizationResult(clusters=accepted_p1), rejected_warnings

        rep_by_key = {g["rep_key"]: g["candidate"] for g in rep_groups}
        rep_group_map = {g["rep_key"]: g for g in rep_groups}
        rep_candidates = sorted(
            [g["candidate"] for g in rep_groups],
            key=lambda c: (
                (c.get("ho") or "").strip().lower(),
                norm_vi_key(str(c.get("ten") or "")),
                str(c.get("candidate_key") or ""),
            ),
        )
        merge_batch_size = min(35, max(batch_size, batch_size * 2))
        if len(rep_candidates) > merge_batch_size:
            # Tránh cô lập cây trồng trích xuất (ho == "") ở riêng lô 1 bằng gom lân cận theo họ + tên + alias
            batches = _pack_similarity_batches(
                rep_candidates,
                lambda c: f"{c.get('ho', '')} {c.get('ten', '')} {' '.join(c.get('observed_aliases', []))}",
                merge_batch_size,
            )
            p2_clusters = []
            p2_rejected = []
            for batch in batches:
                bc, _bnc, br, _ = self._run_crop_batches(batch, rep_by_key, "crop_canonicalize_merge", len(batch))
                p2_clusters.extend(bc)
                p2_rejected.extend(br)
        else:
            p2_clusters, _p2nc, p2_rejected, _ = self._run_crop_batches(
                rep_candidates,
                rep_by_key,
                "crop_canonicalize_merge",
                merge_batch_size,
            )
        rejected_warnings.extend(p2_rejected)

        final_clusters: list[CropCluster] = []
        used_reps: set[str] = set()
        for cl in p2_clusters:
            rep_ids = [rk for rk in cl.member_keys if rk in rep_group_map and rk not in used_reps]
            if not rep_ids:
                continue
            expanded_keys: list[str] = []
            for rk in rep_ids:
                for mk in rep_group_map[rk]["member_keys"]:
                    if mk not in expanded_keys:
                        expanded_keys.append(mk)
            orig_members = [by_key[k] for k in expanded_keys if k in by_key]
            if _families_conflict(orig_members):
                rejected_warnings.append({
                    "tier": "tier3_blocking",
                    "code": "AI_MERGE_BLOCKED_BY_FAMILY_BARRIER",
                    "canonical_ten": cl.canonical_ten,
                    "member_keys": expanded_keys,
                    "message": f"Chặn AI gộp vòng 2 cụm '{cl.canonical_ten}' vì thành viên gốc khác Họ thực vật.",
                })
                continue
            used_reps.update(rep_ids)
            merged_aliases = sorted({
                *cl.cach_goi,
                *(a for rk in rep_ids for a in rep_group_map[rk]["cach_goi"]),
                *(by_key[k]["ten"] for k in expanded_keys if k in by_key and by_key[k].get("ten")),
            })
            final_clusters.append(
                CropCluster(
                    canonical_ten=cl.canonical_ten,
                    member_keys=expanded_keys,
                    cach_goi=[a for a in merged_aliases if norm_vi_key(a) != norm_vi_key(cl.canonical_ten)],
                    rationale=cl.rationale,
                )
            )

        for g in rep_groups:
            if g["rep_key"] not in used_reps and g["from_cluster"]:
                final_clusters.append(
                    CropCluster(
                        canonical_ten=g["canonical_ten"],
                        member_keys=g["member_keys"],
                        cach_goi=g["cach_goi"],
                        rationale=g["rationale"],
                    )
                )
        final_clusters, rejected_warnings = self._critique_crop_clusters(
            items,
            by_key,
            final_clusters,
            rejected_warnings,
        )
        merged_keys = {
            k
            for cl in final_clusters
            if len([mk for mk in cl.member_keys if mk in by_key]) > 1
            for k in cl.member_keys
        }
        filtered_nc = [nc for nc in non_crops_p1 if nc.candidate_key not in merged_keys]
        return CropCanonicalizationResult(clusters=final_clusters, non_crop_candidates=filtered_nc), rejected_warnings

    def _critique_crop_clusters(
        self,
        candidates: list[dict[str, Any]],
        by_key: dict[str, dict[str, Any]],
        clusters: list[CropCluster],
        rejected_warnings: list[dict[str, Any]],
        *,
        batch_size: int = 25,
    ) -> tuple[list[CropCluster], list[dict[str, Any]]]:
        """Vòng lặp Resolver <-> Independent Auditor cho cụm cây trồng (tôn trọng Family Homonym Barrier)."""
        if self.max_critique_rounds <= 0 or (len(candidates) < 2 and len(clusters) < 2):
            return clusters, rejected_warnings

        current = list(clusters)
        warnings = list(rejected_warnings)
        compact_by_key = {
            c["candidate_key"]: {
                "candidate_key": c["candidate_key"],
                "ten": c.get("ten", ""),
                "ho": c.get("ho", ""),
                "chi": c.get("chi", ""),
                "loai": c.get("loai", ""),
                "observed_aliases": c.get("observed_aliases", [])[:6],
            }
            for c in candidates
        }

        for _round in range(1, self.max_critique_rounds + 1):
            if len(current) <= batch_size and len(compact_by_key) <= batch_size:
                batches_cls = [current]
            else:
                batches_cls = [current[i : i + batch_size] for i in range(0, len(current), batch_size)] or [[]]

            updated_clusters: list[CropCluster] = []
            any_revised = False
            for b_idx, batch_cls in enumerate(batches_cls):
                if len(batches_cls) == 1:
                    batch_cands = [compact_by_key[c["candidate_key"]] for c in candidates]
                else:
                    member_ks = [k for cl in batch_cls for k in cl.member_keys if k in compact_by_key]
                    batch_cands = [compact_by_key[k] for k in dict.fromkeys(member_ks)]
                if len(batch_cands) < 2 and len(batch_cls) < 2:
                    updated_clusters.extend(batch_cls)
                    continue
                audit_payload = {
                    "batch_index": b_idx,
                    "candidates": batch_cands,
                    "proposed_clusters": [cl.model_dump() for cl in batch_cls],
                }
                audit_res, _ = self._call_cached(
                    "crop_resolver_audit",
                    audit_payload,
                    _SYSTEM_RESOLVER_AUDIT,
                    ResolverAuditResult,
                )
                assert isinstance(audit_res, ResolverAuditResult)
                if audit_res.verdict == "PASS" or (
                    not audit_res.false_merges and not audit_res.missed_merges and not audit_res.fixes
                ):
                    updated_clusters.extend(batch_cls)
                    continue

                any_revised = True
                revise_payload = {
                    **audit_payload,
                    "audit_feedback": audit_res.model_dump(),
                }
                revised_res, _ = self._call_cached(
                    "crop_resolver_revise",
                    revise_payload,
                    _SYSTEM_CROP_CANON + "\n\n" + _SYSTEM_RESOLVER_REVISE,
                    CropCanonicalizationResult,
                )
                assert isinstance(revised_res, CropCanonicalizationResult)

                for cl in revised_res.clusters:
                    members = [by_key[k] for k in cl.member_keys if k in by_key]
                    if not members:
                        continue
                    if _families_conflict(members):
                        warnings.append({
                            "tier": "tier3_blocking",
                            "code": "AI_MERGE_BLOCKED_BY_FAMILY_BARRIER",
                            "canonical_ten": cl.canonical_ten,
                            "member_keys": cl.member_keys,
                            "message": f"Chặn vòng Auditor/Revise gộp cụm '{cl.canonical_ten}' vì khác Họ thực vật.",
                        })
                        # Preserve all members by splitting the revised family-mixed cluster cleanly without leaking aliases.
                        family_groups: dict[str, list[str]] = {}
                        for key in cl.member_keys:
                            member = by_key.get(key)
                            if member is not None:
                                family_groups.setdefault((member.get("ho") or "").strip().lower(), []).append(key)
                        for keys in family_groups.values():
                            members_grp = [by_key[k] for k in keys if k in by_key]
                            grp_ten = (members_grp[0].get("ten") if members_grp else "") or cl.canonical_ten
                            grp_aliases = sorted({
                                str(a)
                                for m in members_grp
                                for a in (m.get("ten"), *m.get("observed_aliases", []))
                                if str(a).strip() and norm_vi_key(str(a)) != norm_vi_key(grp_ten)
                            })
                            updated_clusters.append(
                                CropCluster(
                                    canonical_ten=grp_ten,
                                    member_keys=keys,
                                    cach_goi=grp_aliases,
                                    rationale=cl.rationale,
                                )
                            )
                        continue
                    updated_clusters.append(cl)
            covered = {k for cl in updated_clusters for k in cl.member_keys}
            for cl in current:
                missing = [k for k in cl.member_keys if k not in covered]
                if missing:
                    updated_clusters.append(cl.model_copy(update={"member_keys": missing}))
            current = updated_clusters
            if not any_revised:
                break
        return current, warnings

    def _critique_concept_clusters(
        self,
        sub_label: str,
        clusters: list[ConceptCluster],
        *,
        batch_size: int = 25,
    ) -> list[ConceptCluster]:
        """Vòng lặp Resolver <-> Independent Auditor cho khái niệm miền Tầng 2."""
        if self.max_critique_rounds <= 0 or len(clusters) < 2:
            return clusters

        current = list(clusters)
        for _round in range(1, self.max_critique_rounds + 1):
            updated_batches: list[ConceptCluster] = []
            any_revised = False
            for i in range(0, len(current), batch_size):
                batch_cls = current[i : i + batch_size]
                if len(batch_cls) < 2:
                    updated_batches.extend(batch_cls)
                    continue
                audit_payload = {
                    "sub_label": sub_label,
                    "proposed_clusters": [cl.model_dump() for cl in batch_cls],
                }
                audit_res, _ = self._call_cached(
                    f"concept_{sub_label}_audit",
                    audit_payload,
                    _SYSTEM_RESOLVER_AUDIT,
                    ResolverAuditResult,
                )
                assert isinstance(audit_res, ResolverAuditResult)
                if audit_res.verdict == "PASS" or (
                    not audit_res.false_merges and not audit_res.missed_merges and not audit_res.fixes
                ):
                    updated_batches.extend(batch_cls)
                    continue

                any_revised = True
                revise_payload = {
                    **audit_payload,
                    "audit_feedback": audit_res.model_dump(),
                }
                revised_res, _ = self._call_cached(
                    f"concept_{sub_label}_revise",
                    revise_payload,
                    _SYSTEM_CONCEPT_CANON + "\n\n" + _SYSTEM_RESOLVER_REVISE,
                    ConceptCanonicalizationResult,
                )
                assert isinstance(revised_res, ConceptCanonicalizationResult)
                revised = list(revised_res.clusters or batch_cls)
                before = {norm_vi_key(n) for c in batch_cls for n in (*c.member_names, c.ten_chuan)}
                after = {norm_vi_key(n) for c in revised for n in (*c.member_names, c.ten_chuan)}
                missing = before - after
                for old in batch_cls:
                    omitted = [n for n in old.member_names if norm_vi_key(n) in missing]
                    if omitted:
                        revised.append(
                            ConceptCluster(
                                ten_chuan=omitted[0],
                                member_names=omitted,
                                canonical_unit=old.canonical_unit,
                                scale_type=old.scale_type,
                            )
                        )
                updated_batches.extend(revised)
            current = updated_batches
            if not any_revised:
                break
        return current

    def _run_concept_batches(
        self,
        sub_label: str,
        items: list[dict[str, Any]],
        task_kind: str,
        batch_size: int,
        *,
        system_prompt: str = _SYSTEM_CONCEPT_CANON,
    ) -> tuple[list[ConceptCluster], int]:
        clusters: list[ConceptCluster] = []
        num_batches = 0
        for i in range(0, len(items), batch_size):
            num_batches += 1
            batch = items[i : i + batch_size]
            res, _cached = self._call_cached(
                task_kind,
                {"sub_label": sub_label, "items": batch},
                system_prompt,
                ConceptCanonicalizationResult,
            )
            assert isinstance(res, ConceptCanonicalizationResult)
            clusters.extend(res.clusters)
        return clusters, num_batches

    @staticmethod
    def _merge_concept_cluster_round(
        src_clusters: list[ConceptCluster],
        merged_clusters: list[ConceptCluster],
    ) -> list[ConceptCluster]:
        by_rep_norm: dict[str, list[int]] = {}
        for idx, cl in enumerate(src_clusters):
            by_rep_norm.setdefault(norm_vi_key(cl.ten_chuan), []).append(idx)

        consumed: set[int] = set()
        out: list[ConceptCluster] = []
        for mcl in merged_clusters:
            matched_idxs: list[int] = []
            for nm in (*mcl.member_names, mcl.ten_chuan):
                for idx in by_rep_norm.get(norm_vi_key(nm), []):
                    if idx not in consumed and idx not in matched_idxs:
                        matched_idxs.append(idx)
            if not matched_idxs:
                continue
            consumed.update(matched_idxs)
            children = [src_clusters[idx] for idx in matched_idxs]
            merged_members = sorted({
                *(n.strip() for ch in children for n in ch.member_names if n and n.strip()),
                *(ch.ten_chuan.strip() for ch in children if ch.ten_chuan.strip()),
                *(n.strip() for n in mcl.member_names if n and n.strip()),
            })
            cunit = mcl.canonical_unit.strip() or next((ch.canonical_unit.strip() for ch in children if ch.canonical_unit.strip()), "")
            stype = (
                mcl.scale_type.strip()
                if mcl.scale_type.strip() and mcl.scale_type.strip() != "nominal"
                else next((ch.scale_type.strip() for ch in children if ch.scale_type.strip() and ch.scale_type.strip() != "nominal"), mcl.scale_type.strip() or "nominal")
            )
            out.append(
                ConceptCluster(
                    ten_chuan=mcl.ten_chuan.strip(),
                    member_names=merged_members or [mcl.ten_chuan.strip()],
                    canonical_unit=cunit,
                    scale_type=stype,
                )
            )
        for idx, ch in enumerate(src_clusters):
            if idx not in consumed:
                out.append(ch)
        return out

    def canonicalize_concepts(
        self,
        sub_label: str,
        items: list[dict[str, Any]],
        *,
        batch_size: int = 25,
        known_crop_names: set[str] | None = None,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Chuẩn hóa đồng nghĩa Open-Tail theo từng lô + vòng gộp đại diện cấp 2 + rào chắn ngữ nghĩa."""
        self.last_barrier_warnings = []
        if not items:
            return {}
        ordered = (
            sorted(items, key=lambda it: norm_vi_key(str(it.get("name") or "")))
            if len(items) > batch_size
            else items
        )
        if len(items) > batch_size:
            print(f"[AI-Canon] {sub_label}: Pass 1 ({len(ordered)} items, {(len(ordered) + batch_size - 1) // batch_size} batches)", file=sys.stderr, flush=True)
        p1_clusters, num_batches = self._run_concept_batches(
            sub_label,
            ordered,
            f"concept_{sub_label}",
            batch_size,
        )

        clusters, pre_warnings = _enforce_concept_merge_barriers(
            sub_label,
            list(p1_clusters),
            known_crop_names=known_crop_names,
        )
        clusters = _collapse_overlapping_concept_clusters(clusters)
        clusters, post_collapse_warnings = _enforce_concept_merge_barriers(
            sub_label,
            clusters,
            known_crop_names=known_crop_names,
        )
        all_warnings = [*pre_warnings, *post_collapse_warnings]
        if num_batches > 1 and len(clusters) > 1:
            covered_norms = {
                norm_vi_key(nm)
                for cl in clusters
                for nm in (*cl.member_names, cl.ten_chuan)
                if nm and nm.strip()
            }
            for it in ordered:
                raw_nm = str(it.get("name") or "").strip()
                if raw_nm and norm_vi_key(raw_nm) not in covered_norms:
                    clusters.append(ConceptCluster(ten_chuan=raw_nm, member_names=[raw_nm]))
                    covered_norms.add(norm_vi_key(raw_nm))

            for r_idx in range(2):
                if len(clusters) <= 1:
                    break
                rep_items = sorted(
                    [
                        {
                            "name": cl.ten_chuan,
                            "aliases": sorted({
                                m.strip()
                                for m in cl.member_names
                                if m and m.strip() and norm_vi_key(m) != norm_vi_key(cl.ten_chuan)
                            }),
                        }
                        for cl in clusters
                    ],
                    key=lambda x: (tuple(sorted(_lexical_stems(str(x["name"])))), norm_vi_key(str(x["name"]))),
                )
                merge_batch_size = min(60, max(batch_size, batch_size * 2)) if len(clusters) > batch_size * 2 else min(80, max(batch_size, batch_size * 2))
                merge_sys = _SYSTEM_CONCEPT_MERGE_ONLY if batch_size >= 10 else _SYSTEM_CONCEPT_CANON
                if len(rep_items) > merge_batch_size:
                    sim_batches = _pack_similarity_batches(
                        rep_items,
                        lambda x: f"{x['name']} {' '.join(x.get('aliases', []))}",
                        merge_batch_size,
                        anchor_short=(r_idx == 0),
                    )
                    canopy_batches = (
                        _build_semantic_canopy_batches(
                            rep_items,
                            sim_batches,
                            lambda x: f"{x['name']} {' '.join(x.get('aliases', []))}",
                            merge_batch_size,
                        )
                        if r_idx == 0 and len(rep_items) >= 6
                        else []
                    )
                    all_p2_batches = [*sim_batches, *canopy_batches]
                    print(f"[AI-Canon] {sub_label}: Pass 2 round {r_idx + 1} ({len(rep_items)} reps, {len(sim_batches)} sim-batches + {len(canopy_batches)} canopies)", file=sys.stderr, flush=True)
                    merged_res = []
                    merge_batches = len(all_p2_batches)
                    for sb in all_p2_batches:
                        part_res, _ = self._run_concept_batches(
                            sub_label,
                            sb,
                            f"concept_{sub_label}_merge",
                            len(sb),
                            system_prompt=merge_sys,
                        )
                        merged_res.extend(part_res)
                    merged_res, canopy_w = _enforce_concept_merge_barriers(
                        sub_label,
                        merged_res,
                        known_crop_names=known_crop_names,
                    )
                    all_warnings.extend(canopy_w)
                    merged_res = _collapse_overlapping_concept_clusters(merged_res)
                else:
                    merged_res, merge_batches = self._run_concept_batches(
                        sub_label,
                        rep_items,
                        f"concept_{sub_label}_merge",
                        merge_batch_size,
                        system_prompt=merge_sys,
                    )
                next_clusters = self._merge_concept_cluster_round(clusters, merged_res)
                next_clusters, round_w = _enforce_concept_merge_barriers(
                    sub_label,
                    next_clusters,
                    known_crop_names=known_crop_names,
                )
                next_clusters = _collapse_overlapping_concept_clusters(next_clusters)
                all_warnings.extend(round_w)
                delta = len(clusters) - len(next_clusters)
                clusters = next_clusters
                if merge_batches <= 1 or delta < 2:
                    break

        clusters = self._critique_concept_clusters(sub_label, clusters)
        clusters, concept_warnings = _enforce_concept_merge_barriers(
            sub_label,
            clusters,
            known_crop_names=known_crop_names,
        )
        clusters = _collapse_overlapping_concept_clusters(clusters)
        clusters, final_warnings = _enforce_concept_merge_barriers(
            sub_label,
            clusters,
            known_crop_names=known_crop_names,
        )
        self.last_barrier_warnings = [*all_warnings, *concept_warnings, *final_warnings]

        out_map: dict[tuple[str, str], dict[str, Any]] = {}
        slug_norms: dict[str, set[str]] = {}
        slug_entry: dict[str, dict[str, Any]] = {}
        for cl in clusters:
            all_names = [n.strip() for n in cl.member_names if n and n.strip()]
            clean_ten = _strip_llm_meta_parens(cl.ten_chuan, all_names)
            cach_goi = sorted({n for n in all_names if n.lower() != clean_ten.lower()})
            entry = {
                "ten_chuan": clean_ten,
                "cach_goi": cach_goi,
                "canonical_unit": cl.canonical_unit.strip(),
                "scale_type": cl.scale_type.strip() or "nominal",
            }
            for name in (*all_names, cl.ten_chuan, clean_ten):
                nk = norm_vi_key(name)
                slg = slugify_vi(name)
                out_map[(sub_label, nk)] = entry
                if slg:
                    slug_norms.setdefault(slg, set()).add(nk)
                    slug_entry[slg] = entry
        for slg, norms in slug_norms.items():
            # Chỉ giữ alias không dấu khi duy nhất để tránh va chạm mặn/mận, đạm/đậm
            if len(norms) == 1:
                out_map.setdefault((sub_label, slg), slug_entry[slg])
        return out_map

    def audit_taxonomy_anomalies(
        self,
        page_summaries: list[dict[str, Any]],
        *,
        batch_size: int = 30,
    ) -> list[dict[str, Any]]:
        """Dùng AI kiểm toán bất thường phân loại học cho toàn bộ trang (thay thế hoàn toàn whitelist lỗi mẫu)."""
        findings: list[dict[str, Any]] = []
        for i in range(0, len(page_summaries), batch_size):
            batch = page_summaries[i : i + batch_size]
            res, _cached = self._call_cached(
                "taxonomy_audit",
                batch,
                _SYSTEM_TAXONOMY_AUDIT,
                TaxonomyAuditResult,
            )
            assert isinstance(res, TaxonomyAuditResult)
            for anom in res.anomalies:
                findings.append({
                    "tier": anom.severity,
                    "code": anom.code,
                    "page_id": anom.page_id,
                    "title": anom.title,
                    "message": anom.message,
                })
        return findings

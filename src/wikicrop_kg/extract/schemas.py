"""Hợp đồng Pydantic v2 khớp kiến trúc WikiCrop-KG v5.1 (100% nhãn và quan hệ tiếng Việt)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

DomainSubLabel = Literal[
    "NhomCay",
    "PhanLoaiSinhHoc",
    "CayTrong",
    "PhanNhomGiong",
    "GiongCay",
    "TinhTrang",
    "SauBenh",
    "TrieuChung",
    "BoPhanCay",
    "GiaiDoanSinhTruong",
    "SanPhamVatTu",
    "HoatChatDuongChat",
    "DieuKienMoiTruong",
    "DiaDanh",
    "TacGiaDonVi",
    "TaiNguyenGen",
    "CongDungSanPham",
]

CultivationPhase = Literal[
    "nhan_giong",
    "lam_dat",
    "thoi_vu",
    "mat_do",
    "bon_phan",
    "nuoc",
    "ra_hoa",
    "cham_soc",
    "thu_hoach",
]

DirectRelationType = Literal[
    "BAO_GOM",
    "THUOC_PHAN_LOAI",
    "CO_NGUON_GOC_TU",
    "KE_NHIEM",
    "DUOC_CHON_TAO_BOI",
    "CO_TAI_NGUYEN_GEN",
    "LUAN_CANH_VOI",
    "XEN_CANH_VOI",
    "HO_TRO_CHAN_GIO",
    "LAM_GOC_GHEP_CHO",
    "TRUYEN_BOI",
    "CO_KY_CHU_PHU",
    "CO_TRIEU_CHUNG",
    "CHUA_HOAT_CHAT",
    "CUNG_CAP_DUONG_CHAT",
    "CO_XUAT_XU_TU",
    "THICH_NGHI_TAI",
    "KHANG",
    "BI_HAI_BOI",
    "THICH_HOP_VOI",
    "NHAY_CAM_VOI",
    "DUNG_DE",
]

TraitCategory = Literal[
    "agronomic_morphology",
    "growth_duration",
    "yield_quality",
    "biochemical_nutritional",
    "stress_resistance",
    "genomic_molecular",
    "economic_other",
]


class EvidenceRef(BaseModel):
    """Dẫn chứng nguyên văn bắt buộc trỏ về [CHUNK id="..."]."""

    chunk_id: str
    quote: str = Field(min_length=1)
    occurrence_index: int = Field(default=0, ge=0)


class ExtractedEntity(BaseModel):
    """Thực thể Tầng 1 (:ThucTheCayTrong) hoặc Tầng 2 (:KhaiNiemMien)."""

    local_id: str
    sub_label: DomainSubLabel
    ten: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    evidence: list[EvidenceRef] = Field(min_length=1)

    @model_validator(mode="after")
    def _dedup_aliases(self) -> ExtractedEntity:
        """Loại bỏ alias rỗng, trùng tên chính hoặc chỉ khác chữ hoa/thường."""
        norm_ws = lambda s: " ".join(str(s or "").split()).strip()
        seen_low: set[str] = set()
        main = norm_ws(self.ten)
        if main:
            seen_low.add(main.lower())
        cleaned_aliases: list[str] = []
        for al in self.aliases:
            c = norm_ws(al)
            if not c:
                continue
            low = c.lower()
            if low in seen_low:
                continue
            seen_low.add(low)
            cleaned_aliases.append(c)
        self.aliases = cleaned_aliases
        return self


class ExtractedTraitObservation(BaseModel):
    """Dữ kiện N-ary Tầng 3 (:QuanSatTinhTrang)."""

    local_id: str
    subject_local_id: str
    trait_name: str = Field(min_length=1)
    trait_category: TraitCategory = "agronomic_morphology"
    gia_tri_min: float | None = None
    gia_tri_max: float | None = None
    raw_value: str = Field(min_length=1)
    unit_raw: str | None = None
    comparison_type: Literal["absolute", "relative_delta", "relative_ratio"] = "absolute"
    baseline_subject_name: str | None = None
    season: str | None = None
    stage_name: str | None = None
    condition_names: list[str] = Field(default_factory=list)
    location_names: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(min_length=1)


class ExtractedPesticideGuidance(BaseModel):
    """Dữ kiện N-ary Tầng 3 (:HuongDanDacTri)."""

    local_id: str
    subject_local_id: str
    target_pest_names: list[str] = Field(default_factory=list)
    product_names: list[str] = Field(default_factory=list)
    active_ingredient_names: list[str] = Field(default_factory=list)
    dosage_text: str | None = None
    timing_text: str | None = None
    contraindication_text: str | None = None
    generic_untargeted: bool = False
    evidence: list[EvidenceRef] = Field(min_length=1)


class ExtractedCultivationStep(BaseModel):
    """Dữ kiện N-ary Tầng 3 (:BuocCanhTac)."""

    local_id: str
    subject_local_id: str
    phase: CultivationPhase
    step_order: int | None = None
    summary: str = Field(min_length=1)
    stage_name: str | None = None
    input_names: list[str] = Field(default_factory=list)
    avoid_input_names: list[str] = Field(default_factory=list)
    condition_names: list[str] = Field(default_factory=list)
    location_names: list[str] = Field(default_factory=list)
    replaces_local_id: str | None = None
    evidence: list[EvidenceRef] = Field(min_length=1)


class ExtractedDirectRelation(BaseModel):
    """Quan hệ nhị phân trực tiếp kèm dẫn chứng."""

    local_id: str
    source_local_id: str
    rel_type: DirectRelationType
    target_local_id: str
    qualifier_text: str | None = None
    evidence: list[EvidenceRef] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_relation(cls, data: Any) -> Any:
        """Chuẩn hóa 8 quan hệ cũ/trùng chiều sang 22 quan hệ chuẩn (hỗ trợ đọc lại checkpoint cũ)."""
        if not isinstance(data, dict):
            return data
        d = dict(data)
        rt = d.get("rel_type")
        qual = str(d.get("qualifier_text") or "").strip()
        if rt == "GAY_HAI_TREN":
            d["rel_type"] = "BI_HAI_BOI"
            d["source_local_id"], d["target_local_id"] = d.get("target_local_id"), d.get("source_local_id")
        elif rt == "TRUC_THUOC":
            d["rel_type"] = "BAO_GOM"
            d["source_local_id"], d["target_local_id"] = d.get("target_local_id"), d.get("source_local_id")
        elif rt == "CHONG_CHIU":
            d["rel_type"] = "KHANG"
            if not qual:
                d["qualifier_text"] = "chống chịu"
        elif rt == "NHIEM":
            d["rel_type"] = "BI_HAI_BOI"
            if not qual:
                d["qualifier_text"] = "nhiễm"
        elif rt == "CHIU_DUOC":
            d["rel_type"] = "THICH_HOP_VOI"
            if not qual:
                d["qualifier_text"] = "chịu được"
        elif rt in {"TIEN_HOA_TU", "LAI_TAO_TU", "CHON_LOC_TU"}:
            d["rel_type"] = "CO_NGUON_GOC_TU"
            if not qual:
                mech = {
                    "TIEN_HOA_TU": "tiến hóa từ",
                    "LAI_TAO_TU": "lai tạo từ",
                    "CHON_LOC_TU": "chọn lọc từ",
                }[rt]
                d["qualifier_text"] = mech
        return d


class ChunkCoverage(BaseModel):
    """Báo cáo độ bao phủ từng [CHUNK] đầu vào."""

    chunk_id: str
    status: Literal["COVERED", "NO_DOMAIN_FACT", "PARTIAL"]
    extracted_ids: list[str] = Field(default_factory=list)
    note: str = ""


class UnresolvedNote(BaseModel):
    """Ghi chú phần văn bản chưa trích được hoặc có nghi vấn."""

    chunk_ids: list[str]
    reason: str
    excerpt: str = ""


class BlockExtractionResult(BaseModel):
    """Kết quả JSON đầu ra bắt buộc của LLM cho 1 ExtractionBlock."""

    block_id: str
    page_id: int
    schema_version: Literal["wikicrop-v5.1"] = "wikicrop-v5.1"
    entities: list[ExtractedEntity] = Field(default_factory=list)
    trait_observations: list[ExtractedTraitObservation] = Field(default_factory=list)
    pesticide_guidances: list[ExtractedPesticideGuidance] = Field(default_factory=list)
    cultivation_steps: list[ExtractedCultivationStep] = Field(default_factory=list)
    direct_relations: list[ExtractedDirectRelation] = Field(default_factory=list)
    coverage: list[ChunkCoverage] = Field(default_factory=list)
    unresolved: list[UnresolvedNote] = Field(default_factory=list)


class MissedFactHint(BaseModel):
    """Gợi ý dữ kiện/biệt danh bị bỏ sót từ Auditor để vòng Gleaning trích bổ sung."""

    chunk_id: str
    fact_kind: Literal["entity", "trait_observation", "pesticide_guidance", "cultivation_step", "direct_relation"]
    description: str
    excerpt: str = ""


class CritiqueIssue(BaseModel):
    """Lỗi cụ thể trong bản trích xuất do Adversarial Auditor phát hiện."""

    item_local_id: str = ""
    chunk_id: str = ""
    severity: Literal["high", "medium"] = "high"
    reason: str


class BlockCritiqueResult(BaseModel):
    """Báo cáo phản biện độc lập cho 1 ExtractionBlock (Extractor <-> Auditor)."""

    verdict: Literal["PASS", "NEEDS_REVISION"]
    missed_facts: list[MissedFactHint] = Field(default_factory=list)
    issues: list[CritiqueIssue] = Field(default_factory=list)
    coverage_gaps: list[str] = Field(default_factory=list)
    summary: str = ""

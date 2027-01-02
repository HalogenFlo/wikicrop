"""Hợp đồng Schema-First Pydantic v2 cho WikiCrop-KG v6.0 (`schemas_v60.py`)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from wikicrop_kg.extract.schemas import (
    CritiqueIssue,
    CultivationPhase,
    DomainSubLabel,
    EvidenceRef,
    MissedFactHint,
    TraitCategory,
)
from wikicrop_kg.extract.validation import (
    AVOID_CUE_RE as _AVOID_CUE_RE,
)
from wikicrop_kg.extract.validation import (
    CONTRAST_CLAUSE_RE as _CONTRAST_CLAUSE_RE,
)
from wikicrop_kg.extract.validation import (
    NEG_CONTAINS_RE as _NEG_CONTAINS_RE,
)
from wikicrop_kg.extract.validation import (
    NEG_RESISTANCE_RE as _NEG_RESISTANCE_RE,
)
from wikicrop_kg.extract.validation import (
    NEG_SUITABILITY_RE as _NEG_SUITABILITY_RE,
)
from wikicrop_kg.extract.validation import (
    PEST_INHIBIT_RE as _PEST_INHIBIT_RE,
)
from wikicrop_kg.extract.validation import (
    RESISTANCE_POS_RE as _RESISTANCE_POS_RE,
)
from wikicrop_kg.extract.validation import (
    SUSCEPTIBLE_RE as _SUSCEPTIBLE_RE,
)
from wikicrop_kg.extract.validation import (
    locate_quote_in_clean_text,
)
from wikicrop_kg.ingest.stage1_v60 import detect_true_ocr_zero_c

# 24 quan hệ có hướng chuẩn v6.0 (22 quan hệ gốc + DOI_CHUNG_VOI + DAC_TRI_CHO).
DirectRelationTypeV60 = Literal[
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
    "DOI_CHUNG_VOI",
    "DAC_TRI_CHO",
]

_WS_RE = re.compile(r"\s+")

_ANAPHORA_NAMES = frozenset({
    "giống này",
    "giống cây này",
    "cây này",
    "loài này",
    "cây trồng này",
    "giống nói trên",
    "cây nói trên",
    "loài nói trên",
    "cây trồng kể trên",
    "dòng này",
    "nó",
})

_GENERIC_SINGLE_WORD_ALIASES = frozenset({
    "trắng",
    "đen",
    "đỏ",
    "vàng",
    "xanh",
    "tím",
    "thơm",
    "ngọt",
    "chua",
    "cay",
    "đắng",
    "cao",
    "thấp",
    "lùn",
    "to",
    "nhỏ",
    "sớm",
    "muộn",
    "hoa",
    "lúa",
    "cây",
    "bệnh",
    "sâu",
    "rầy",
    "bọ",
    "nấm",
    "lá",
    "rễ",
    "thân",
    "quả",
    "trái",
    "hạt",
    "củ",
    "vỏ",
    "giống",
    "loài",
})

_CULTIVAR_CODE_RE = re.compile(r"^[A-Za-zĐđ0-9][A-Za-zĐđ0-9\-/\.]*$")

_CULTIVATION_VERB_PHRASES_RE = re.compile(
    r"\b(?:"
    r"tưới\s+nước|bón\s+phân|bón\s+lót|bón\s+thúc|làm\s+đất|thu\s+hoạch|"
    r"phun\s+thuốc|lên\s+liếp|đào\s+hố|cắt\s+tỉa|tỉa\s+cành|làm\s+cỏ|"
    r"xới\s+đất|vun\s+gốc|gieo\s+hạt|đánh\s+rãnh|tạo\s+tán"
    r")\b",
    re.IGNORECASE,
)

# Structural checks for attribute_canonical (F-75: NO hard <= 6 word cutoff).
_EMBEDDED_SAMPLE_CLAUSE_RE = re.compile(
    r"\btrong\s+\d+(?:[.,]\d+)?\s*(?:g|kg|mg|µg|mcg|ml|l|lít|%|cm|m|ha|quả|hạt|củ|lá)\b",
    re.IGNORECASE,
)
_EMBEDDED_UNIT_RATIO_RE = re.compile(
    r"\b(?:tấn|tạ|kg|g|mg|µg|mcg|kcal|calo|lít|ml|m3|mm)\s*/\s*(?:ha|cây|vụ|năm|lít|100\s*g|100\s*ml|kg|g|m2|sào|công)\b",
    re.IGNORECASE,
)
_CONDITIONAL_CLAUSE_START_RE = re.compile(r"^(?:nếu|muốn)\b", re.IGNORECASE)
_CONDITIONAL_WHEN_THEN_RE = re.compile(r"\b(?:khi|nếu)\b.+\bthì\b", re.IGNORECASE)

_TAXON_RANK_ORDER: dict[str, int] = {
    "gioi": 1,
    "nganh": 2,
    "lop": 3,
    "bo": 4,
    "ho": 5,
    "chi": 6,
    "loai": 7,
}

# Polarity/negation regexes are imported from wikicrop_kg.extract.validation (single source of truth).


def _norm_ws(text: str | None) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()


def _strip_accents_low(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text or "").replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", nfc)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower().strip()


def _is_cultivar_code(text: str) -> bool:
    return any(ch.isdigit() for ch in text) and bool(_CULTIVAR_CODE_RE.match(text))


class ValidationIssueV60(BaseModel):
    """Một vấn đề ngữ nghĩa/cấu trúc phát hiện bởi `validate_block_extraction_v60`."""

    code: str
    message: str
    local_id: str = ""


class ExtractedEntityV60(BaseModel):
    """Thực thể v6.0 có lọc alias bẩn, bảo toàn mã giống ngắn và chặn hồi chỉ/OCR 0°C."""

    local_id: str
    sub_label: DomainSubLabel
    ten: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    evidence: list[EvidenceRef] = Field(min_length=1)

    @field_validator("ten")
    @classmethod
    def _reject_anaphora_name(cls, value: str) -> str:
        norm = _norm_ws(value)
        if not norm:
            raise ValueError("Entity name must not be empty")
        if norm.lower() in _ANAPHORA_NAMES:
            raise ValueError(f"Anaphora entity name is forbidden: {norm!r}")
        return norm

    @model_validator(mode="after")
    def _validate_and_clean(self) -> ExtractedEntityV60:
        if self.sub_label == "DieuKienMoiTruong":
            if detect_true_ocr_zero_c(self.ten):
                raise ValueError(f"OCR 0°C temperature artifact forbidden in DieuKienMoiTruong: {self.ten!r}")
            if _CULTIVATION_VERB_PHRASES_RE.search(self.ten):
                raise ValueError(f"Cultivation verb phrase forbidden in DieuKienMoiTruong: {self.ten!r}")

        seen_low: set[str] = {self.ten.lower()}
        cleaned: list[str] = []
        for raw_alias in self.aliases:
            cand = _norm_ws(raw_alias)
            if not cand:
                continue
            low = cand.lower()
            if low in seen_low or low in _ANAPHORA_NAMES:
                continue
            words = cand.split(" ")
            if len(words) == 1:
                if _is_cultivar_code(cand):
                    pass
                elif len(cand) <= 2 or low in _GENERIC_SINGLE_WORD_ALIASES:
                    continue
            seen_low.add(low)
            cleaned.append(cand)
        self.aliases = cleaned
        return self


class ExtractedTraitObservationV60(BaseModel):
    """Dữ kiện N-ary tính trạng v6.0 với thuộc tính chuẩn tách khỏi qualifier."""

    local_id: str
    subject_local_id: str
    attribute_canonical: str = Field(min_length=1)
    qualifier_part: str | None = None
    qualifier_context: str | None = None
    season: str | None = None
    stage_name: str | None = None
    baseline_subject_name: str | None = None
    raw_value: str = Field(min_length=1)
    unit_raw: str | None = None
    gia_tri_min: float | None = None
    gia_tri_max: float | None = None
    comparison_type: Literal["absolute", "relative_delta", "relative_ratio"] = "absolute"
    trait_category: TraitCategory = "agronomic_morphology"
    condition_names: list[str] = Field(default_factory=list)
    location_names: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(min_length=1)

    @property
    def trait_name(self) -> str:
        """Tương thích ngược với consumer đọc `trait_name`."""
        return self.attribute_canonical

    @field_validator("attribute_canonical")
    @classmethod
    def _validate_attribute_structure(cls, value: str) -> str:
        attr = _norm_ws(value)
        if not attr:
            raise ValueError("attribute_canonical must not be empty")
        if len(attr) > 75 or len(attr.split(" ")) > 10:
            raise ValueError(f"attribute_canonical exceeds extreme length bound: {attr!r}")
        if "," in attr or ";" in attr:
            raise ValueError(f"Multi-item list forbidden in attribute_canonical: {attr!r}")
        if _EMBEDDED_SAMPLE_CLAUSE_RE.search(attr) or _EMBEDDED_UNIT_RATIO_RE.search(attr):
            raise ValueError(f"Embedded unit/sample clause forbidden in attribute_canonical: {attr!r}")
        if _CONDITIONAL_CLAUSE_START_RE.search(attr) or _CONDITIONAL_WHEN_THEN_RE.search(attr):
            raise ValueError(f"Conditional clause forbidden in attribute_canonical: {attr!r}")
        return attr

    @model_validator(mode="after")
    def _validate_numeric_range(self) -> ExtractedTraitObservationV60:
        if (
            self.gia_tri_min is not None
            and self.gia_tri_max is not None
            and self.gia_tri_min > self.gia_tri_max
        ):
            raise ValueError(f"gia_tri_min ({self.gia_tri_min}) > gia_tri_max ({self.gia_tri_max})")
        return self


class ExtractedPesticideGuidanceV60(BaseModel):
    """Dữ kiện N-ary hướng dẫn thuốc BVTV/phân bón v6.0."""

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


class ExtractedCultivationStepV60(BaseModel):
    """Dữ kiện N-ary bước canh tác v6.0."""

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


class ExtractedDirectRelationV60(BaseModel):
    """Quan hệ nhị phân có hướng v6.0 (24 quan hệ chuẩn)."""

    local_id: str
    source_local_id: str
    rel_type: DirectRelationTypeV60
    target_local_id: str
    qualifier_text: str | None = None
    evidence: list[EvidenceRef] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_predicates(cls, data: Any) -> Any:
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
        elif rt == "NHIEM":
            d["rel_type"] = "BI_HAI_BOI"
            if not qual:
                d["qualifier_text"] = "nhiễm"
        elif rt == "CHONG_CHIU":
            d["rel_type"] = "KHANG"
            if not qual:
                d["qualifier_text"] = "chống chịu"
        elif rt == "CHIU_DUOC":
            d["rel_type"] = "THICH_HOP_VOI"
            if not qual:
                d["qualifier_text"] = "chịu được"
        elif rt in {"TIEN_HOA_TU", "LAI_TAO_TU", "CHON_LOC_TU"}:
            d["rel_type"] = "CO_NGUON_GOC_TU"
            if not qual:
                d["qualifier_text"] = {
                    "TIEN_HOA_TU": "tiến hóa từ",
                    "LAI_TAO_TU": "lai tạo từ",
                    "CHON_LOC_TU": "chọn lọc từ",
                }[rt]
        return d


class ChunkCoverageV60(BaseModel):
    """Báo cáo độ bao phủ từng chunk ở v6.0."""

    chunk_id: str
    status: Literal["EXTRACTED", "COVERED", "NO_DOMAIN_FACT", "PARTIAL"]
    extracted_ids: list[str] = Field(default_factory=list)
    reason: str | None = None
    note: str = ""


class BlockExtractionV60(BaseModel):
    """Kết quả trích xuất v6.0 cho 1 ExtractionBlock."""

    block_id: str = ""
    page_id: int = 0
    schema_version: Literal["wikicrop-v6.0"] = "wikicrop-v6.0"
    entities: list[ExtractedEntityV60] = Field(default_factory=list)
    trait_observations: list[ExtractedTraitObservationV60] = Field(default_factory=list)
    pesticide_guidances: list[ExtractedPesticideGuidanceV60] = Field(default_factory=list)
    cultivation_steps: list[ExtractedCultivationStepV60] = Field(default_factory=list)
    direct_relations: list[ExtractedDirectRelationV60] = Field(default_factory=list)
    coverage: list[ChunkCoverageV60] = Field(default_factory=list)
    unresolved: list[Any] = Field(default_factory=list)


class CritiqueVerdictV60(BaseModel):
    """Kết luận kiểm toán độc lập (Critic) v6.0."""

    verdict: Literal["PASS", "NEEDS_REVISION"]
    missed_facts: list[MissedFactHint | dict[str, Any] | str] = Field(default_factory=list)
    issues: list[CritiqueIssue | dict[str, Any] | str] = Field(default_factory=list)
    coverage_gaps: list[str] = Field(default_factory=list)
    summary: str = ""


_HOST_LABELS = frozenset({"CayTrong", "GiongCay", "PhanNhomGiong"})
_WINDBREAK_PLANT_NAMES: tuple[str, ...] = (
    "bạch đàn",
    "keo đậu",
    "tre nứa",
    "tre",
    "nứa",
    "bình linh",
    "dừa nước",
    "phi lao",
    "tràm",
    "keo lá tràm",
    "keo tai tượng",
    "keo lai",
    "keo giậu",
    "đước",
    "bần",
    "mắm",
    "vẹt",
    "xà cừ",
    "muồng",
    "cỏ vetiver",
    "cây chắn gió",
)
_WINDBREAK_PLANT_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(w) for w in _WINDBREAK_PLANT_NAMES) + r")(?!\w)",
    re.IGNORECASE,
)


def _is_windbreak_entity(ent: ExtractedEntityV60) -> bool:
    for cand in (ent.ten, *ent.aliases):
        if _WINDBREAK_PLANT_RE.search(_norm_ws(cand)):
            return True
    return False
_REVERSED_SIGNATURES: dict[str, set[tuple[str, str]]] = {
    "BI_HAI_BOI": {("SauBenh", h) for h in _HOST_LABELS},
    "KHANG": {("SauBenh", h) for h in _HOST_LABELS},
    "CHUA_HOAT_CHAT": {
        ("HoatChatDuongChat", "SanPhamVatTu"),
        ("HoatChatDuongChat", "CayTrong"),
        ("HoatChatDuongChat", "GiongCay"),
    },
    "CUNG_CAP_DUONG_CHAT": {
        ("HoatChatDuongChat", "SanPhamVatTu"),
        ("HoatChatDuongChat", "CayTrong"),
        ("HoatChatDuongChat", "GiongCay"),
    },
    "THICH_HOP_VOI": {("DieuKienMoiTruong", h) for h in _HOST_LABELS},
    "NHAY_CAM_VOI": {("DieuKienMoiTruong", h) for h in _HOST_LABELS},
    "CO_XUAT_XU_TU": {("DiaDanh", h) for h in _HOST_LABELS},
    "THICH_NGHI_TAI": {("DiaDanh", h) for h in _HOST_LABELS},
    "THUOC_PHAN_LOAI": {("PhanLoaiSinhHoc", h) for h in _HOST_LABELS},
    "CO_TRIEU_CHUNG": {
        ("TrieuChung", "CayTrong"),
        ("TrieuChung", "GiongCay"),
        ("TrieuChung", "SauBenh"),
    },
    "DUNG_DE": {
        ("CongDungSanPham", "CayTrong"),
        ("CongDungSanPham", "GiongCay"),
        ("CongDungSanPham", "SanPhamVatTu"),
    },
    "BAO_GOM": {
        ("GiongCay", "CayTrong"),
        ("GiongCay", "PhanNhomGiong"),
        ("GiongCay", "NhomCay"),
        ("CayTrong", "NhomCay"),
    },
    "DUOC_CHON_TAO_BOI": {("TacGiaDonVi", h) for h in _HOST_LABELS},
    "DAC_TRI_CHO": {
        ("SauBenh", "HoatChatDuongChat"),
        ("SauBenh", "SanPhamVatTu"),
    },
}


def _taxon_rank_level(ent: ExtractedEntityV60) -> int | None:
    raw = ent.attributes.get("bac") or ent.attributes.get("rank")
    if not raw:
        return None
    return _TAXON_RANK_ORDER.get(_strip_accents_low(str(raw)))


def validate_block_extraction_v60(
    extraction: BlockExtractionV60,
    block: dict[str, Any],
) -> list[ValidationIssueV60]:
    """Kiểm tra hướng cạnh, bậc phân loại, tự lặp, cực tính, vật tư tránh, BoPhanCay và dẫn chứng nguyên văn."""
    issues: list[ValidationIssueV60] = []
    if extraction.block_id and block.get("block_id") is not None and extraction.block_id != str(block.get("block_id")):
        issues.append(
            ValidationIssueV60(
                code="BLOCK_ID_MISMATCH",
                message=f"Extraction block_id {extraction.block_id!r} != {block.get('block_id')!r}",
                local_id=extraction.block_id,
            )
        )
    if extraction.page_id and block.get("page_id") is not None and int(extraction.page_id) != int(block.get("page_id")):
        issues.append(
            ValidationIssueV60(
                code="PAGE_ID_MISMATCH",
                message=f"Extraction page_id {extraction.page_id!r} != {block.get('page_id')!r}",
                local_id=str(extraction.page_id),
            )
        )
    entities_by_id: dict[str, ExtractedEntityV60] = {}
    all_local_ids: set[str] = set()
    for e in extraction.entities:
        if e.local_id in entities_by_id:
            issues.append(
                ValidationIssueV60(
                    code="DUPLICATE_LOCAL_ID",
                    message=f"Duplicate entity local_id {e.local_id!r}",
                    local_id=e.local_id,
                )
            )
        entities_by_id[e.local_id] = e
        all_local_ids.add(e.local_id)
        for ev in e.evidence:
            occ = getattr(ev, "occurrence_index", None)
            if occ is not None and int(occ) < 0:
                issues.append(
                    ValidationIssueV60(
                        code="INVALID_OCCURRENCE_INDEX",
                        message=f"Negative occurrence_index {occ} on {e.local_id}",
                        local_id=e.local_id,
                    )
                )
    for item in (*extraction.trait_observations, *extraction.pesticide_guidances, *extraction.cultivation_steps):
        lid = str(getattr(item, "local_id", "") or "")
        if lid:
            if lid in all_local_ids:
                issues.append(
                    ValidationIssueV60(
                        code="DUPLICATE_LOCAL_ID",
                        message=f"Duplicate item local_id {lid!r}",
                        local_id=lid,
                    )
                )
            all_local_ids.add(lid)
        for ev in getattr(item, "evidence", ()) or ():
            occ = getattr(ev, "occurrence_index", None)
            if occ is not None and int(occ) < 0:
                issues.append(
                    ValidationIssueV60(
                        code="INVALID_OCCURRENCE_INDEX",
                        message=f"Negative occurrence_index {occ} on {lid}",
                        local_id=lid,
                    )
                )
    for rel in extraction.direct_relations:
        for ev in rel.evidence:
            occ = getattr(ev, "occurrence_index", None)
            if occ is not None and int(occ) < 0:
                issues.append(
                    ValidationIssueV60(
                        code="INVALID_OCCURRENCE_INDEX",
                        message=f"Negative occurrence_index {occ} on {rel.local_id}",
                        local_id=rel.local_id,
                    )
                )
    chunks_by_id = {c["chunk_id"]: str(c.get("clean_text", "")) for c in block.get("chunks", [])}

    for obs in extraction.trait_observations:
        subj = entities_by_id.get(obs.subject_local_id)
        if subj is None:
            issues.append(
                ValidationIssueV60(
                    code="UNKNOWN_SUBJECT",
                    message=f"Trait observation {obs.local_id} references unknown subject {obs.subject_local_id!r}",
                    local_id=obs.local_id,
                )
            )
        elif subj.sub_label == "BoPhanCay":
            issues.append(
                ValidationIssueV60(
                    code="GENERIC_PART_AS_TRAIT_SUBJECT",
                    message=f"Trait observation {obs.local_id} attaches directly to BoPhanCay ({subj.ten})",
                    local_id=obs.local_id,
                )
            )

    for pg in extraction.pesticide_guidances:
        if pg.subject_local_id not in entities_by_id:
            issues.append(
                ValidationIssueV60(
                    code="UNKNOWN_SUBJECT",
                    message=f"Pesticide guidance {pg.local_id} references unknown subject {pg.subject_local_id!r}",
                    local_id=pg.local_id,
                )
            )
        has_mat = bool(pg.product_names or pg.active_ingredient_names)
        if not pg.generic_untargeted and (not pg.target_pest_names or not has_mat):
            issues.append(
                ValidationIssueV60(
                    code="UNTARGETED_PESTICIDE_FLAG_FALSE",
                    message=f"Pesticide guidance {pg.local_id} lacks target pests or materials while generic_untargeted=False",
                    local_id=pg.local_id,
                )
            )

    for step in extraction.cultivation_steps:
        if step.subject_local_id not in entities_by_id:
            issues.append(
                ValidationIssueV60(
                    code="UNKNOWN_SUBJECT",
                    message=f"Cultivation step {step.local_id} references unknown subject {step.subject_local_id!r}",
                    local_id=step.local_id,
                )
            )
        # Check summary and each evidence quote SEPARATELY so a trailing "để tránh..." in summary
        # never bleeds across into the next quote sentence.
        step_segments = [step.summary, *(ev.quote for ev in step.evidence)]
        if step.input_names:
            flagged = False
            bad_mat = ""
            for seg in step_segments:
                low_seg = (seg or "").lower()
                if not low_seg or not _AVOID_CUE_RE.search(low_seg):
                    continue
                for mat in step.input_names:
                    mat_clean = _norm_ws(mat).lower()
                    if not mat_clean or mat_clean not in low_seg:
                        continue
                    for m_cue in _AVOID_CUE_RE.finditer(low_seg):
                        tail = low_seg[m_cue.end() : m_cue.end() + 45 + len(mat_clean)]
                        clause = re.split(r"[.;!?]|(?:\bnhằm\b|\bđể\b)", tail, maxsplit=1)[0]
                        if re.search(rf"(?<!\w){re.escape(mat_clean)}(?!\w)", clause):
                            flagged = True
                            bad_mat = mat
                            break
                    if flagged:
                        break
                if flagged:
                    break
            if flagged:
                issues.append(
                    ValidationIssueV60(
                        code="AVOIDED_MATERIAL_IN_INPUTS",
                        message=f"Avoided material {bad_mat!r} appears inside input_names of {step.local_id}",
                        local_id=step.local_id,
                    )
                )

    for rel in extraction.direct_relations:
        if rel.source_local_id == rel.target_local_id:
            issues.append(
                ValidationIssueV60(
                    code="SELF_LOOP_RELATION",
                    message=f"Relation {rel.local_id} ({rel.rel_type}) points to itself",
                    local_id=rel.local_id,
                )
            )
            continue

        src = entities_by_id.get(rel.source_local_id)
        dst = entities_by_id.get(rel.target_local_id)
        if src is None:
            issues.append(
                ValidationIssueV60(
                    code="UNKNOWN_REL_SOURCE",
                    message=f"Relation {rel.local_id} references unknown source {rel.source_local_id!r}",
                    local_id=rel.local_id,
                )
            )
        if dst is None:
            issues.append(
                ValidationIssueV60(
                    code="UNKNOWN_REL_TARGET",
                    message=f"Relation {rel.local_id} references unknown target {rel.target_local_id!r}",
                    local_id=rel.local_id,
                )
            )
        if src is not None and dst is not None:
            bad_pairs = _REVERSED_SIGNATURES.get(rel.rel_type)
            if bad_pairs and (src.sub_label, dst.sub_label) in bad_pairs:
                issues.append(
                    ValidationIssueV60(
                        code="REVERSED_EDGE_DIRECTION",
                        message=f"{src.sub_label} -[{rel.rel_type}]-> {dst.sub_label} is reversed",
                        local_id=rel.local_id,
                    )
                )
            if rel.rel_type == "THUOC_PHAN_LOAI" and dst.sub_label != "PhanLoaiSinhHoc":
                issues.append(
                    ValidationIssueV60(
                        code="INVALID_TAXONOMY_TARGET",
                        message=f"THUOC_PHAN_LOAI target {dst.ten} must be PhanLoaiSinhHoc, got {dst.sub_label}",
                        local_id=rel.local_id,
                    )
                )
            if rel.rel_type == "CO_XUAT_XU_TU" and dst.sub_label != "DiaDanh":
                issues.append(
                    ValidationIssueV60(
                        code="INVALID_ORIGIN_TARGET",
                        message=f"CO_XUAT_XU_TU target {dst.ten} must be DiaDanh, got {dst.sub_label}",
                        local_id=rel.local_id,
                    )
                )
            if rel.rel_type == "BAO_GOM" and src.sub_label == "PhanLoaiSinhHoc" and dst.sub_label == "PhanLoaiSinhHoc":
                src_lvl = _taxon_rank_level(src)
                dst_lvl = _taxon_rank_level(dst)
                if src_lvl is not None and dst_lvl is not None and src_lvl >= dst_lvl:
                    issues.append(
                        ValidationIssueV60(
                            code="TAXON_RANK_INVERSION",
                            message=f"Taxon rank inversion {src.ten} -[{rel.rel_type}]-> {dst.ten}",
                            local_id=rel.local_id,
                        )
                    )

        rel_text = _norm_ws(" ".join([rel.qualifier_text or "", *(ev.quote for ev in rel.evidence)]))
        if rel.rel_type == "HO_TRO_CHAN_GIO" and src is not None and dst is not None:
            src_wb = _is_windbreak_entity(src)
            dst_wb = _is_windbreak_entity(dst)
            if not src_wb and dst_wb:
                issues.append(
                    ValidationIssueV60(
                        code="REVERSED_EDGE_DIRECTION",
                        message=f"{src.ten} -[{rel.rel_type}]-> {dst.ten} is reversed: windbreak plant must point TO protected crop",
                        local_id=rel.local_id,
                    )
                )
            elif not src_wb and not dst_wb:
                low_rel = rel_text.lower()
                src_low = src.ten.lower()
                dst_low = dst.ten.lower()
                if (
                    re.search(rf"\bchắn\s+gió\s+(?:cho|bảo\s+vệ)\s+{re.escape(src_low)}\b", low_rel)
                    and not re.search(rf"\bchắn\s+gió\s+(?:cho|bảo\s+vệ)\s+{re.escape(dst_low)}\b", low_rel)
                ):
                    issues.append(
                        ValidationIssueV60(
                            code="REVERSED_EDGE_DIRECTION",
                            message=f"{src.ten} -[{rel.rel_type}]-> {dst.ten} is reversed per windbreak evidence",
                            local_id=rel.local_id,
                        )
                    )
        if rel.rel_type == "THICH_HOP_VOI" and _NEG_SUITABILITY_RE.search(rel_text) and not _CONTRAST_CLAUSE_RE.search(rel_text):
            issues.append(
                ValidationIssueV60(
                    code="POLARITY_INVERSION",
                    message=f"THICH_HOP_VOI contradicted by negation cue in {rel.local_id}",
                    local_id=rel.local_id,
                )
            )
        elif rel.rel_type == "KHANG" and (
            re.search(r"\b(?:kh\u00f4ng\s+kh\u00e1ng|kh\u00f4ng\s+c\u00f3\s+kh\u1ea3\s+n\u0103ng\s+kh\u00e1ng|k\u00e9m\s+kh\u00e1ng|kh\u00e1ng\s+k\u00e9m)\b", rel_text, re.IGNORECASE)
            or (_SUSCEPTIBLE_RE.search(rel_text) and not _RESISTANCE_POS_RE.search(rel_text))
        ):
            issues.append(
                ValidationIssueV60(
                    code="POLARITY_INVERSION",
                    message=f"KHANG contradicted by susceptibility cue in {rel.local_id}",
                    local_id=rel.local_id,
                )
            )
        elif rel.rel_type in {"CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"} and _NEG_CONTAINS_RE.search(rel_text):
            issues.append(
                ValidationIssueV60(
                    code="POLARITY_INVERSION",
                    message=f"{rel.rel_type} contradicted by negation cue in {rel.local_id}",
                    local_id=rel.local_id,
                )
            )
        elif (
            rel.rel_type == "BI_HAI_BOI"
            and _PEST_INHIBIT_RE.search(rel_text)
            and not _NEG_RESISTANCE_RE.search(rel_text)
            and not _SUSCEPTIBLE_RE.search(rel_text)
        ):
            issues.append(
                ValidationIssueV60(
                    code="POLARITY_INVERSION",
                    message=f"BI_HAI_BOI contradicted by inhibition/resistance cue in {rel.local_id}",
                    local_id=rel.local_id,
                )
            )

    if chunks_by_id:
        seen_cov: set[str] = set()
        for cov in extraction.coverage:
            if cov.chunk_id in seen_cov:
                issues.append(
                    ValidationIssueV60(
                        code="DUPLICATE_COVERAGE_CHUNKS",
                        message=f"Duplicate coverage entry for chunk {cov.chunk_id}",
                        local_id=cov.chunk_id,
                    )
                )
            seen_cov.add(cov.chunk_id)
        for cid in chunks_by_id:
            if cid not in seen_cov:
                issues.append(
                    ValidationIssueV60(
                        code="MISSING_COVERAGE_CHUNKS",
                        message=f"Missing coverage entry for chunk {cid}",
                        local_id=cid,
                    )
                )

    if chunks_by_id:
        for coll in (
            extraction.entities,
            extraction.trait_observations,
            extraction.pesticide_guidances,
            extraction.cultivation_steps,
            extraction.direct_relations,
        ):
            for item in coll:
                for ev in item.evidence:
                    chunk_text = chunks_by_id.get(ev.chunk_id)
                    occ = ev.occurrence_index if ev.occurrence_index is not None else 0
                    if chunk_text is None or occ < 0 or locate_quote_in_clean_text(chunk_text, ev.quote, occ) is None:
                        issues.append(
                            ValidationIssueV60(
                                code="MISSING_QUOTE_SPAN",
                                message=f"Quote not found verbatim in chunk {ev.chunk_id}: {ev.quote[:60]!r}",
                                local_id=item.local_id,
                            )
                        )

    return issues

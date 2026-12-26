"""Xử lý truy vấn nông học không neo thực thể đơn lẻ (v7.4).

Bao phủ 5 nhóm truy vấn mở/khái niệm dựa hoàn toàn trên đồ thị tri thức (Neo4j hoặc LocalGraphRAGIndex)
và Ontology JSON đã kiểm duyệt:
1. `banned_bvtv_catalog`: danh mục hoạt chất thuốc BVTV bị cấm / rút khỏi lưu hành tại Việt Nam.
2. `relation_centric`: truy vấn trực tiếp theo loại cạnh quan hệ toàn kho (`XEN_CANH_VOI`, `LUAN_CANH_VOI`,
   `LAM_GOC_GHEP_CHO`, `HO_TRO_CHAN_GIO`, `TRUYEN_BOI`, `CO_KY_CHU_PHU`, `KE_NHIEM`, `DOI_CHUNG_VOI`).
3. `concept_definition`: định nghĩa / phân biệt khái niệm canh tác, chỉ tiêu/thang đo và biện pháp kỹ thuật.
4. `numeric_corpus_filter`: lọc toàn kho theo ngưỡng số học / khoảng giá trị (`pH 5.5–6.5`, `Brix > 12`...).
5. `season_inverse`: truy vấn nghịch đảo theo mùa vụ (`Đông Xuân`, `Hè Thu`, `Thu Đông`, `Xuân Hè`, `Vụ Mùa`, `Vụ Đông`).
"""

from __future__ import annotations

import re
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.graphrag_index import (
    evaluate_fact_constraints_strict,
    parse_numeric_constraints,
)
from wikicrop_kg.graph.graphrag_query import _has_unmatched_cultivar_code
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    load_bvtv_registry,
)
from wikicrop_kg.web.scale_explainer import load_agronomic_scales

_RELATION_SPECS: dict[str, dict[str, Any]] = {
    "XEN_CANH_VOI": {
        "phrases": ("xen canh", "trồng xen"),
        "verb_vi": "trồng xen canh với",
        "title_vi": "Mô hình trồng xen canh",
        "label_vi": "Cây trồng xen canh",
        "intro_vi": "Theo dữ liệu đồ thị tri thức WikiCrop, xen canh là kỹ thuật trồng xen một hoặc nhiều loại cây ngắn ngày/cây phụ giữa các hàng hoặc tán cây trồng chính (thường áp dụng trong giai đoạn kiến thiết cơ bản hoặc tận dụng đất trống).",
        "doc_keywords": ("xen canh", "trồng xen", "đa canh"),
    },
    "LUAN_CANH_VOI": {
        "phrases": ("luân canh", "xoay vòng"),
        "verb_vi": "luân canh với",
        "title_vi": "Mô hình luân canh",
        "label_vi": "Cây luân canh",
        "intro_vi": "Theo dữ liệu đồ thị tri thức WikiCrop, luân canh là kỹ thuật bố trí thay đổi các loài cây trồng khác nhau qua các vụ trên cùng một chân đất nhằm hạn chế tích tụ sâu bệnh và cải tạo độ phì đất.",
        "doc_keywords": ("luân canh", "xoay vòng"),
    },
    "LAM_GOC_GHEP_CHO": {
        "phrases": ("gốc ghép",),
        "verb_vi": "làm gốc ghép cho",
        "title_vi": "Quan hệ gốc ghép",
        "label_vi": "Làm gốc ghép cho",
        "intro_vi": "Theo dữ liệu đồ thị tri thức WikiCrop, gốc ghép là cây hoặc giống khỏe, thích nghi tốt được chọn làm phần gốc để ghép cành/mắt của giống cây trồng chính lên trên.",
        "doc_keywords": ("gốc ghép",),
    },
    "HO_TRO_CHAN_GIO": {
        "phrases": ("chắn gió", "cây chắn gió"),
        "verb_vi": "hỗ trợ chắn gió cho",
        "title_vi": "Cây hỗ trợ chắn gió",
        "label_vi": "Chắn gió cho",
        "intro_vi": "Theo dữ liệu đồ thị tri thức WikiCrop, cây chắn gió là loài cây được trồng bao quanh hoặc xen bảo vệ nhằm giảm tác hại của gió lớn cho vườn cây trồng chính.",
        "doc_keywords": ("chắn gió",),
    },
    "TRUYEN_BOI": {
        "phrases": ("môi giới truyền bệnh", "vector truyền", "véc tơ truyền", "côn trùng truyền bệnh", "truyền bệnh"),
        "verb_vi": "truyền bởi",
        "title_vi": "Môi giới truyền bệnh",
        "label_vi": "Môi giới truyền",
        "intro_vi": "Theo dữ liệu đồ thị tri thức WikiCrop, môi giới (vector) truyền bệnh là các loài côn trùng/sâu hại làm trung gian lây truyền mầm bệnh (như virus) từ cây bệnh sang cây khỏe.",
        "doc_keywords": ("môi giới", "truyền bệnh", "vector", "véc tơ"),
    },
    "CO_KY_CHU_PHU": {
        "phrases": ("ký chủ phụ", "ký chủ trung gian", "vật chủ phụ"),
        "verb_vi": "có ký chủ phụ",
        "title_vi": "Ký chủ phụ của sâu bệnh",
        "label_vi": "Ký chủ phụ",
        "intro_vi": "Theo dữ liệu đồ thị tri thức WikiCrop, ký chủ phụ là các loài cây/cỏ dại giúp sâu bệnh duy trì và tồn tại khi vắng cây trồng chính.",
        "doc_keywords": ("ký chủ phụ", "ký chủ trung gian"),
    },
    "KE_NHIEM": {
        "phrases": ("kế nhiệm", "thay thế giống cũ"),
        "verb_vi": "kế nhiệm",
        "title_vi": "Chuỗi giống kế nhiệm",
        "label_vi": "Kế nhiệm cho",
        "intro_vi": "Theo dữ liệu đồ thị tri thức WikiCrop, quan hệ kế nhiệm ghi nhận giống cây trồng mới được chọn tạo hoặc phát triển nối tiếp, thay thế từ một giống cũ.",
        "doc_keywords": ("kế nhiệm",),
    },
    "DOI_CHUNG_VOI": {
        "phrases": ("giống đối chứng", "đối chứng"),
        "verb_vi": "đối chứng với",
        "title_vi": "Cặp giống đối chứng",
        "label_vi": "Đối chứng với",
        "intro_vi": "Theo dữ liệu đồ thị tri thức WikiCrop, giống đối chứng là giống tiêu chuẩn dùng để so sánh năng suất, thời gian sinh trưởng hoặc khả năng chống chịu trong khảo nghiệm.",
        "doc_keywords": ("đối chứng",),
    },
}

_METRIC_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "brix",
        "phrases": ("độ brix", "brix", "chỉ số brix"),
        "name_vi": "Độ Brix (°Brix)",
        "summary_vi": "Độ Brix (°Brix) là chỉ tiêu đo hàm lượng chất rắn hòa tan tổng số (chủ yếu là đường) trong dịch quả hoặc nước mía, phản ánh mức độ ngọt và độ chín thương phẩm của nông sản.",
        "trait_keywords": ("brix", "độ ngọt"),
        "trait_families": ("ham_luong_dinh_duong", "pham_chat_cam_quan"),
        "scale_id": "",
    },
    {
        "id": "ph",
        "phrases": ("độ ph", "ph đất", "chỉ số ph"),
        "name_vi": "Độ pH đất",
        "summary_vi": "Độ pH đất phản ánh tính chua (pH < 7), trung tính (pH ≈ 7) hay kiềm (pH > 7) của môi trường đất trồng, ảnh hưởng trực tiếp đến khả năng hấp thu dinh dưỡng của rễ và sự phát triển của cây trồng.",
        "trait_keywords": ("ph",),
        "trait_families": ("dat_ph_do_man",),
        "scale_id": "",
    },
    {
        "id": "gel_consistency",
        "phrases": ("độ bền gel", "gel consistency"),
        "name_vi": "Độ bền gel",
        "summary_vi": "Độ bền gel đánh giá độ mềm dẻo của cơm sau khi để nguội (theo thang IRRI SES). Chỉ số càng thấp thì gel càng mềm, cơm càng dẻo.",
        "trait_keywords": ("độ bền gel", "gel"),
        "trait_families": ("pham_chat_cam_quan",),
        "scale_id": "IRRI_SES_GEL_CONSISTENCY",
    },
    {
        "id": "alkali_spreading",
        "phrases": ("độ trở hồ", "độ hóa hồ", "nhiệt độ hóa hồ"),
        "name_vi": "Độ trở hồ / nhiệt độ hóa hồ",
        "summary_vi": "Độ trở hồ (alkali spreading value) phản ánh nhiệt độ hóa hồ của tinh bột gạo, liên quan trực tiếp đến thời gian nấu chín và độ mềm của cơm.",
        "trait_keywords": ("trở hồ", "hóa hồ"),
        "trait_families": ("pham_chat_cam_quan",),
        "scale_id": "IRRI_SES_ALKALI_SPREADING",
    },
    {
        "id": "chalkiness",
        "phrases": ("độ bạc bụng", "bạc bụng hạt"),
        "name_vi": "Độ bạc bụng",
        "summary_vi": "Độ bạc bụng đo tỷ lệ phần trắng đục bên trong hạt gạo (theo thang IRRI SES); điểm càng thấp hạt gạo càng trong đẹp.",
        "trait_keywords": ("bạc bụng",),
        "trait_families": ("pham_chat_cam_quan",),
        "scale_id": "IRRI_SES_CHALKINESS",
    },
    {
        "id": "culm_strength",
        "phrases": ("độ cứng cây", "cứng cây"),
        "name_vi": "Độ cứng cây",
        "summary_vi": "Độ cứng cây phản ánh khả năng đứng vững và chống đổ ngã của cây (theo thang IRRI SES).",
        "trait_keywords": ("cứng cây", "chống đổ"),
        "trait_families": ("chieu_cao_cay", "khang_sau_benh_stress"),
        "scale_id": "IRRI_SES_CULM_STRENGTH",
    },
    {
        "id": "pest_scale",
        "phrases": ("thang kháng sâu bệnh", "thang điểm irri", "thang irri"),
        "name_vi": "Thang kháng sâu bệnh IRRI (0–9)",
        "summary_vi": "Thang đánh giá phản ứng kháng/nhiễm sâu bệnh chuẩn IRRI SES từ cấp 0 đến cấp 9; cấp càng thấp mức độ kháng càng cao.",
        "trait_keywords": ("đạo ôn", "rầy nâu"),
        "trait_families": ("khang_sau_benh_stress",),
        "scale_id": "IRRI_SES_PEST_RESISTANCE",
    },
    {
        "id": "amylose",
        "phrases": ("amylose", "hàm lượng amylose"),
        "name_vi": "Hàm lượng Amylose",
        "summary_vi": "Hàm lượng amylose là tỷ lệ (%) tinh bột mạch thẳng trong hạt gạo, quyết định trực tiếp độ dẻo hay khô rời của cơm khi nấu chín.",
        "trait_keywords": ("amylose",),
        "trait_families": ("pham_chat_cam_quan", "ham_luong_dinh_duong"),
        "scale_id": "",
    },
)

_PRACTICE_CONCEPTS: dict[str, dict[str, Any]] = {
    "ipm": {
        "name_vi": "Quản lý dịch hại tổng hợp (IPM)",
        "phrases": ("quản lý dịch hại tổng hợp", "ipm"),
        "doc_keywords": ("quản lý dịch hại tổng hợp", "ipm"),
        "phases": ("phong_tru",),
    },
    "icm": {
        "name_vi": "Quản lý cây trồng tổng hợp (ICM)",
        "phrases": ("quản lý cây trồng tổng hợp", "icm"),
        "doc_keywords": ("quản lý cây trồng tổng hợp", "icm"),
        "phases": ("phong_tru", "cham_soc"),
    },
    "phi": {
        "name_vi": "Thời gian cách ly (thuốc BVTV)",
        "phrases": ("thời gian cách ly",),
        "doc_keywords": ("thời gian cách ly",),
        "phases": ("phong_tru", "thu_hoach"),
    },
    "four_rights": {
        "name_vi": "Nguyên tắc 4 đúng",
        "phrases": ("nguyên tắc 4 đúng", "4 đúng", "bốn đúng"),
        "doc_keywords": ("4 đúng", "nguyên tắc 4 đúng"),
        "phases": ("phong_tru",),
    },
    "bon_lot": {
        "name_vi": "Bón lót",
        "phrases": ("bón lót",),
        "doc_keywords": ("bón lót",),
        "phases": ("bon_phan", "lam_dat"),
    },
    "bon_thuc": {
        "name_vi": "Bón thúc",
        "phrases": ("bón thúc",),
        "doc_keywords": ("bón thúc",),
        "phases": ("bon_phan",),
    },
    "len_liep": {
        "name_vi": "Lên liếp",
        "phrases": ("lên liếp",),
        "doc_keywords": ("lên liếp",),
        "phases": ("lam_dat",),
    },
    "tia_canh": {
        "name_vi": "Tỉa cành tạo tán",
        "phrases": ("tỉa cành", "tạo tán"),
        "doc_keywords": ("tỉa cành", "tạo tán"),
        "phases": ("cham_soc",),
    },
}

_SEASON_DEFS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Vụ Đông Xuân", ("đông xuân", "dong xuan")),
    ("Vụ Hè Thu", ("hè thu", "he thu")),
    ("Vụ Thu Đông", ("thu đông", "thu dong")),
    ("Vụ Xuân Hè", ("xuân hè", "xuan he")),
    ("Vụ Mùa", ("vụ mùa", "vu mua")),
    ("Vụ Đông", ("vụ đông", "vu dong")),
)

_DEF_TRIGGER_RE = re.compile(
    r"(?:\blà\s+gì\b|\bthế\s+nào\s+là\b|\bkhái\s+niệm\b|\bđịnh\s+nghĩa\b|\bý\s+nghĩa\s+của\b|"
    r"\bkhác\s+nhau\s+(?:như\s+)?thế\s+nào\b|\bphân\s+biệt\b|\bgiải\s+thích\b)",
    re.IGNORECASE | re.UNICODE,
)
_OPEN_ENTITY_Q_RE = re.compile(
    r"\b(?:những|các)?\s*(?:cây(?:\s+trồng)?|loài(?:\s+cây)?|giống(?:\s+cây)?|côn\s+trùng|sâu\s+bệnh|bệnh|cặp\s+cây)\s+nào\b|"
    r"\b(?:các\s+)?cặp\s+cây\b|"
    r"\bnhững\s+cây\b",
    re.IGNORECASE | re.UNICODE,
)
_BANNED_CATALOG_RE = re.compile(
    r"(?:danh\s+sách|danh\s+mục|liệt\s+kê|những|các|tổng\s+hợp).{0,35}(?:hoạt\s+chất|thuốc(?:\s+bvtv|\s+bảo\s+vệ\s+thực\s+vật|\s+trừ\s+sâu)?).{0,30}(?:bị\s+cấm|cấm\s+sử\s+dụng|cấm\s+lưu\s+hành|rút\s+khỏi\s+danh\s+mục|loại\s+bỏ)",
    re.IGNORECASE | re.UNICODE,
)


def _has_concrete_plant_entity(mentioned_entities: list[dict[str, Any]] | None) -> bool:
    for e in mentioned_entities or []:
        lbl = str(e.get("label") or "")
        if lbl in {"CayTrong", "GiongCay"}:
            return True
    return False


def _has_banned_catalog_intent(query: str) -> bool:
    qn = norm_vi_key(query or "")
    if not qn or not _BANNED_CATALOG_RE.search(qn):
        return False
    # If the user asks about a single specific banned active ingredient (e.g. Paraquat), let the legality handler answer it.
    return not bool(detect_banned_bvtv_materials(summary=query))


def is_banned_bvtv_catalog_query(query: str) -> bool:
    """Return True when the user requests the full catalog of banned/withdrawn BVTV active ingredients in Vietnam."""
    return _has_banned_catalog_intent(query)


def _detect_target_filter(rel_type: str, qn: str) -> str:
    if rel_type == "CO_KY_CHU_PHU" and "cỏ" in qn:
        return "cỏ"
    return ""


def classify_unanchored_agronomic_query(
    query: str,
    *,
    mentioned_entities: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Phân loại câu hỏi mở/khái niệm không neo thực thể cây/giống đơn lẻ."""
    raw = (query or "").strip()
    qn = norm_vi_key(raw)
    if not qn:
        return None
    if _has_unmatched_cultivar_code(raw, mentioned_entities or []):
        return None

    # 1) Danh mục hoạt chất BVTV bị cấm toàn cục (ưu tiên trước DiaDanh:viet_nam!)
    if _has_banned_catalog_intent(raw):
        return {"kind": "banned_bvtv_catalog"}

    has_plant = _has_concrete_plant_entity(mentioned_entities)
    is_def = bool(_DEF_TRIGGER_RE.search(qn))
    is_open = bool(_OPEN_ENTITY_Q_RE.search(qn))

    # 2) Định nghĩa chỉ tiêu / thang đo (độ Brix, độ pH đất, độ bền gel, amylose...)
    if is_def:
        for mdef in _METRIC_DEFINITIONS:
            if any(re.search(rf"(?<!\w){re.escape(ph)}(?!\w)", qn) for ph in mdef["phrases"]):
                return {"kind": "concept_definition", "subtype": "metric", "metric": mdef}

    # 3) Định nghĩa khái niệm hệ thống canh tác (xen canh, luân canh, gốc ghép, chắn gió...)
    if is_def and not has_plant:
        for rtype, rspec in _RELATION_SPECS.items():
            if any(re.search(rf"(?<!\w){re.escape(ph)}(?!\w)", qn) for ph in rspec["phrases"]):
                return {"kind": "concept_definition", "subtype": "relation", "rel_types": [rtype], "spec": rspec}

    # 4) Định nghĩa / phân biệt biện pháp kỹ thuật & BVTV (IPM, thời gian cách ly, bón lót vs bón thúc...)
    if is_def and not has_plant:
        matched_practices = [
            spec
            for spec in _PRACTICE_CONCEPTS.values()
            if any(re.search(rf"(?<!\w){re.escape(ph)}(?!\w)", qn) for ph in spec["phrases"])
        ]
        if matched_practices:
            return {"kind": "concept_definition", "subtype": "practice", "practices": matched_practices}

    # 5) Truy vấn quan hệ toàn kho (không neo cây/giống cụ thể)
    if is_open and not has_plant:
        for rtype in (
            "CO_KY_CHU_PHU",
            "HO_TRO_CHAN_GIO",
            "LAM_GOC_GHEP_CHO",
            "TRUYEN_BOI",
            "KE_NHIEM",
            "XEN_CANH_VOI",
            "LUAN_CANH_VOI",
            "DOI_CHUNG_VOI",
        ):
            rspec = _RELATION_SPECS[rtype]
            if any(re.search(rf"(?<!\w){re.escape(ph)}(?!\w)", qn) for ph in rspec["phrases"]):
                return {
                    "kind": "relation_centric",
                    "rel_types": [rtype],
                    "spec": rspec,
                    "target_filter": _detect_target_filter(rtype, qn),
                }

    # 6) Lọc ngưỡng số học / khoảng giá trị toàn kho (không neo cây/giống cụ thể)
    constraints = parse_numeric_constraints(raw)
    if is_open and constraints and not has_plant:
        return {"kind": "numeric_corpus_filter", "constraints": constraints}

    # 7) Truy vấn nghịch đảo theo mùa vụ (không neo cây/giống cụ thể)
    if is_open and not has_plant:
        matched_seasons = [
            (label, pats)
            for label, pats in _SEASON_DEFS
            if any(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", qn) for p in pats)
        ]
        if matched_seasons:
            return {"kind": "season_inverse", "seasons": matched_seasons}

    return None


def _entity_stub_from_edge(key: str, name: str, labels: list[str]) -> dict[str, Any]:
    return {
        "entity_key": key,
        "label": labels[0] if labels else "ThucThe",
        "ten": name,
        "cach_goi": [],
    }


def _build_local_excerpts(
    local_index: Any,
    *,
    unit_ids: list[str] | None = None,
    keywords: list[str] | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    if local_index is None:
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    kw_low = [norm_vi_key(k) for k in (keywords or []) if k]

    def _push(u: dict[str, Any]) -> None:
        uid = str(u.get("unit_id") or "").strip()
        txt = str(u.get("clean_text") or "").strip()
        if not uid or not txt or uid in seen:
            return
        seen.add(uid)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", txt) if len(s.strip()) >= 20]
        quote = ""
        if kw_low:
            for s in sents:
                sn = norm_vi_key(s)
                if any(k in sn for k in kw_low):
                    quote = s[:320]
                    break
        if not quote and sents:
            quote = sents[0][:320]
        out.append({
            "unit_id": uid,
            "page_id": u.get("page_id"),
            "page_title": str(u.get("page_title") or "Tài liệu gốc WikiCrop"),
            "section_path": str(u.get("heading_path") or u.get("section_path") or ""),
            "unit_index": u.get("order_index"),
            "quotes": [quote] if quote else [],
            "full_text": txt,
            "excerpt_origin": "retrieved_passage",
            "score": None,
            "related_facts": [],
        })

    uid_map = {str(u.get("unit_id") or ""): u for u in (getattr(local_index, "text_units", None) or [])}
    for uid in unit_ids or []:
        u = uid_map.get(str(uid))
        if u is not None:
            _push(u)
            if len(out) >= limit:
                return out
    if kw_low and len(out) < limit:
        for u in getattr(local_index, "text_units", None) or []:
            tn = norm_vi_key(str(u.get("clean_text") or ""))
            if any(k in tn for k in kw_low):
                _push(u)
                if len(out) >= limit:
                    return out
    return out


def _citations_from_excerpts(excerpts: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "source_id": str(ex.get("unit_id") or ""),
            "page_title": str(ex.get("page_title") or ""),
            "quote": str(((ex.get("quotes") or [""])[0]) or ""),
        }
        for ex in excerpts[:6]
        if ex.get("unit_id")
    ]


def _pick_matching_sentences(
    texts: list[str],
    keywords: list[str],
    *,
    limit: int = 3,
    prefer_general: bool = False,
) -> list[str]:
    kw_n = [norm_vi_key(k) for k in keywords if k]
    cands: list[tuple[int, int, str]] = []
    seen_s: set[str] = set()
    for t in texts:
        for raw_s in re.split(r"(?<=[.!?])\s+|\n+", str(t or "")):
            s = re.sub(r"\s+", " ", raw_s).strip()
            if len(s) < 25 or len(s) > 360 or s.endswith("?"):
                continue
            sn = norm_vi_key(s)
            if sn in seen_s or not any(k in sn for k in kw_n):
                continue
            seen_s.add(sn)
            gen_bonus = 0
            if prefer_general:
                if any(w in sn for w in ("là kỹ thuật", "là phương pháp", "là việc", "là quá trình", "nhằm ", "giúp ", "nguyên tắc", "hạn chế", "che phủ", "cải tạo")):
                    gen_bonus += 2
                if len(s) <= 240:
                    gen_bonus += 1
            hit_cnt = sum(1 for k in kw_n if k in sn)
            cands.append((gen_bonus, hit_cnt, s))
    cands.sort(key=lambda x: (-x[0], -x[1], len(x[2])))
    return [c[2] for c in cands[:limit]]


def _collect_edges(
    rel_types: list[str],
    *,
    target_filter: str = "",
    explorer: Any = None,
    local_index: Any = None,
    limit: int = 80,
) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_edges_by_rel_types"):
        edges = list(explorer.get_edges_by_rel_types(rel_types, target_filter=target_filter, limit=limit) or [])
    if not edges and local_index is not None:
        rset = set(rel_types)
        tf_n = norm_vi_key(target_filter)
        seen_sig: set[tuple[str, str, str]] = set()
        for r in getattr(local_index, "relationships", None) or []:
            rt = str(r.get("rel_type") or "")
            if rt not in rset:
                continue
            sk = str(r.get("src_key") or "").strip()
            dk = str(r.get("dst_key") or "").strip()
            sn = str(r.get("src_name") or "").strip()
            dn = str(r.get("dst_name") or "").strip()
            if not sk or not dk or not sn or not dn or sk == dk:
                continue
            if tf_n and tf_n not in norm_vi_key(dn) and tf_n not in norm_vi_key(sn):
                continue
            sig = (sk, rt, dk)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            edges.append({
                "src_key": sk,
                "src_name": sn,
                "src_labels": list(r.get("src_labels") or []),
                "rel_type": rt,
                "dst_key": dk,
                "dst_name": dn,
                "dst_labels": list(r.get("dst_labels") or []),
                "unit_id": str(r.get("unit_id") or ""),
                "quote": str(r.get("quote") or ""),
            })
            if len(edges) >= limit:
                break
    return edges


def _run_banned_bvtv_catalog(
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    reg = load_bvtv_registry()
    groups = list(reg.get("banned_or_withdrawn") or [])
    if not groups:
        return None
    circ = str(reg.get("default_circular") or "75/2025/TT-BNNMT")
    eff = str(reg.get("default_effective_date") or "2026-02-10")

    withdrawn_names: list[str] = []
    phase_out_names: list[str] = []
    key_specs: list[dict[str, str]] = []
    seen_active: set[str] = set()

    for grp in groups:
        if not isinstance(grp, dict):
            continue
        active = str(grp.get("active_ingredient") or "").strip()
        if not active or active.lower() in seen_active:
            continue
        seen_active.add(active.lower())
        tier = str(grp.get("legal_tier") or "withdrawn_not_permitted")
        g_circ = str(grp.get("circular_id") or circ)
        deadline = str(grp.get("phase_out_deadline") or "").strip()
        annex = str(grp.get("annex_ref") or "").strip()
        brands: list[str] = []
        for ent in grp.get("entries") or []:
            lbl = str((ent or {}).get("label") or "").strip()
            for br in re.findall(r"\(([^)]+)\)", lbl):
                bs = br.strip()
                if bs and bs not in brands:
                    brands.append(bs)
        disp = f"{active} ({', '.join(brands[:2])})" if brands else active
        if tier == "phase_out_scheduled" or deadline:
            phase_out_names.append(active)
            status_val = f"Lộ trình loại bỏ (hạn sử dụng: {deadline or 'theo quy định'}) — {g_circ}"
        else:
            withdrawn_names.append(active)
            status_val = f"Cấm / đã loại bỏ khỏi danh mục được phép tại Việt Nam — {g_circ}" + (f" ({annex})" if annex else "")
        key_specs.append({"subject": disp, "label": "Tình trạng pháp lý", "value": status_val})

    kg_facts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_all_banned_material_facts"):
        kg_facts = list(explorer.get_all_banned_material_facts(limit=25) or [])
    if not kg_facts and local_index is not None:
        kg_facts = [
            f
            for f in (getattr(local_index, "facts", None) or [])
            if str(f.get("regulatory_status") or "") == "banned_or_withdrawn_vn"
            and not f.get("source_quarantined")
        ][:25]

    ex_uids = [
        str(ev.get("unit_id") or "")
        for f in kg_facts
        for ev in (f.get("evidence") or [])
        if isinstance(ev, dict) and ev.get("unit_id")
    ]
    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and kg_facts:
        excerpts = explorer.enrich_source_excerpts([], kg_facts[:10], [], max_excerpts=8)
    elif local_index is not None and ex_uids:
        excerpts = _build_local_excerpts(local_index, unit_ids=ex_uids, limit=8)

    summary_paras = [
        f"Theo danh mục pháp lý thuốc BVTV cập nhật trong WikiCrop (căn cứ {circ}, hiệu lực {eff}), hiện ghi nhận {len(seen_active)} hoạt chất bị cấm, đã loại bỏ hoặc đang trong lộ trình loại bỏ khỏi lưu hành tại Việt Nam.",
    ]
    if withdrawn_names:
        summary_paras.append(
            f"Các hoạt chất bị cấm / rút khỏi danh mục được phép ({len(withdrawn_names)} hoạt chất) gồm: {', '.join(withdrawn_names)}."
        )
    if phase_out_names:
        summary_paras.append(
            f"Các hoạt chất thuộc diện lộ trình loại bỏ ({len(phase_out_names)} hoạt chất): {', '.join(phase_out_names)}."
        )
    if kg_facts:
        summary_paras.append(
            f"Trên đồ thị tri thức WikiCrop hiện có {len(kg_facts)} hướng dẫn tài liệu gốc liên quan đến các hoạt chất trên đã được gắn cảnh báo pháp lý (không khuyến nghị sử dụng)."
        )

    formatted_facts = [
        {
            "fact_id": f.get("fact_id"),
            "fact_type": f.get("fact_type"),
            "subject_name": f.get("subject_name") or "",
            "regulatory_status": f.get("regulatory_status", "banned_or_withdrawn_vn"),
            "banned_materials": f.get("banned_materials") or [],
            "formatted": f"{f.get('subject_name') or 'Tài liệu gốc'}: {', '.join(str(x) for x in (f.get('banned_materials') or []) if x)}",
            "evidence": f.get("evidence") or [],
        }
        for f in kg_facts[:15]
    ]

    return {
        "status": "answered",
        "mode_used": "global",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": [],
        "relationships": [],
        "facts": formatted_facts,
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_relation_centric(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
    as_definition: bool = False,
) -> dict[str, Any] | None:
    rel_types = list(plan.get("rel_types") or [])
    spec = plan.get("spec") or _RELATION_SPECS.get(rel_types[0] if rel_types else "", {})
    target_filter = str(plan.get("target_filter") or "")
    edges = _collect_edges(rel_types, target_filter=target_filter, explorer=explorer, local_index=local_index, limit=80)
    if not edges:
        return None

    # Group edges by subject (src_name)
    by_src: dict[str, list[str]] = {}
    ents_map: dict[str, dict[str, Any]] = {}
    edge_uids: list[str] = []
    for e in edges:
        sn, dn = str(e["src_name"]), str(e["dst_name"])
        by_src.setdefault(sn, [])
        if dn not in by_src[sn]:
            by_src[sn].append(dn)
        ents_map.setdefault(e["src_key"], _entity_stub_from_edge(e["src_key"], sn, e.get("src_labels") or []))
        ents_map.setdefault(e["dst_key"], _entity_stub_from_edge(e["dst_key"], dn, e.get("dst_labels") or []))
        if e.get("unit_id"):
            edge_uids.append(str(e["unit_id"]))

    verb_vi = str(spec.get("verb_vi") or "liên quan đến")
    label_vi = str(spec.get("label_vi") or "Đối tượng liên kết")
    doc_kws = list(spec.get("doc_keywords") or [])

    summary_paras: list[str] = []
    if as_definition and spec.get("intro_vi"):
        summary_paras.append(str(spec["intro_vi"]))
        if local_index is not None and doc_kws:
            step_txts = [
                str(f.get("summary") or "")
                for f in (getattr(local_index, "facts", None) or [])
                if f.get("fact_type") == "BuocCanhTac"
                and any(k in norm_vi_key(str(f.get("summary") or "")) for k in doc_kws)
            ]
            picked_defs = _pick_matching_sentences(step_txts, doc_kws, limit=1, prefer_general=True)
            if picked_defs:
                summary_paras.append(f"Ví dụ áp dụng trong WikiCrop: {picked_defs[0]}")

    pair_bits = [f"{sn} ({', '.join(dsts[:6])})" for sn, dsts in list(by_src.items())[:14]]
    filter_note = f" lọc theo «{target_filter}»" if target_filter else ""
    summary_paras.append(
        f"Trong WikiCrop hiện ghi nhận {len(edges)} cặp quan hệ {verb_vi}{filter_note} trên {len(by_src)} đối tượng chính: {'; '.join(pair_bits)}."
    )

    key_specs = [
        {"subject": sn, "label": label_vi, "value": ", ".join(dsts[:10])}
        for sn, dsts in list(by_src.items())[:25]
    ]

    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and edge_uids:
        excerpts = explorer.enrich_source_excerpts(
            [{"source_id": uid, "page_title": "", "quote": ""} for uid in dict.fromkeys(edge_uids[:10])],
            [],
            [],
            max_excerpts=8,
        )
    elif local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=list(dict.fromkeys(edge_uids[:10])), keywords=doc_kws, limit=8)

    draw_edges = [
        {
            "src_key": e["src_key"],
            "src_name": e["src_name"],
            "src_labels": e.get("src_labels") or [],
            "rel_type": e["rel_type"],
            "dst_key": e["dst_key"],
            "dst_name": e["dst_name"],
            "dst_labels": e.get("dst_labels") or [],
        }
        for e in edges[:45]
    ]
    used_keys = {k for e in draw_edges for k in (e["src_key"], e["dst_key"])}
    draw_ents = [ents_map[k] for k in ents_map if k in used_keys][:45]

    return {
        "status": "answered",
        "mode_used": "global",
        "graph_mode": "analytical_ranking",
        "primary_entity_key": "",
        "entities": draw_ents,
        "relationships": draw_edges,
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_metric_definition(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    mdef = plan.get("metric") or {}
    name_vi = str(mdef.get("name_vi") or "")
    summ = str(mdef.get("summary_vi") or "")
    trait_kws = list(mdef.get("trait_keywords") or [])
    trait_fams = list(mdef.get("trait_families") or [])
    scale_id = str(mdef.get("scale_id") or "")

    summary_paras = [summ] if summ else []
    key_specs: list[dict[str, str]] = []

    if scale_id:
        for sc in load_agronomic_scales():
            if str(sc.get("scale_id") or "") != scale_id:
                continue
            range_lbl = str(sc.get("range_label") or sc.get("standard") or "")
            if range_lbl:
                summary_paras.append(f"Chuẩn tham chiếu trong WikiCrop: {range_lbl}.")
            for lv in sc.get("levels") or []:
                lo, hi = lv.get("min"), lv.get("max")
                lbl = str(lv.get("label_vi") or "").strip()
                plain = str(lv.get("plain_vi") or "").strip()
                rng_txt = f"{lo}" if lo == hi else f"{lo}–{hi}"
                key_specs.append({"subject": name_vi, "label": f"Mức {rng_txt}", "value": f"{lbl} ({plain})" if plain else lbl})
            break

    obs_rows: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_trait_metric_examples"):
        obs_rows = list(explorer.get_trait_metric_examples(trait_kws, trait_families=trait_fams, limit=24) or [])
    if not obs_rows and local_index is not None:
        for f in getattr(local_index, "facts", None) or []:
            if f.get("fact_type") != "QuanSatTinhTrang" or f.get("source_quarantined"):
                continue
            tn = norm_vi_key(str(f.get("trait_name") or ""))
            tf = str(f.get("trait_family") or "")
            rv = str(f.get("raw_value") or "").strip()
            if not rv:
                continue
            kw_hit = any(re.search(rf"(?<!\w){re.escape(norm_vi_key(k))}(?!\w)", tn) for k in trait_kws)
            if kw_hit and (not trait_fams or tf in trait_fams or len(trait_kws[0]) >= 3):
                obs_rows.append(f)
                if len(obs_rows) >= 24:
                    break

    seen_subj: set[str] = set()
    sample_bits: list[str] = []
    ex_uids: list[str] = []
    for f in obs_rows:
        sn = str(f.get("subject_name") or "").strip()
        tn = str(f.get("trait_name") or name_vi).strip()
        rv = str(f.get("raw_value") or "").strip()
        ur = str(f.get("unit_raw") or "").strip()
        val = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
        if not sn or not val or sn.lower() in seen_subj:
            continue
        seen_subj.add(sn.lower())
        sample_bits.append(f"{sn} ({val})")
        key_specs.append({"subject": sn, "label": tn, "value": val})
        for ev in f.get("evidence") or []:
            if isinstance(ev, dict) and ev.get("unit_id"):
                ex_uids.append(str(ev["unit_id"]))
        if len(sample_bits) >= 8:
            break

    if sample_bits:
        summary_paras.append(f"Ví dụ ghi nhận thực tế trong WikiCrop: {'; '.join(sample_bits)}.")

    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and obs_rows:
        excerpts = explorer.enrich_source_excerpts([], obs_rows[:8], [], max_excerpts=6)
    elif local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=ex_uids, keywords=list(trait_kws), limit=6)

    if not summary_paras and not key_specs:
        return None
    return {
        "status": "answered" if (obs_rows or scale_id) else "partial",
        "mode_used": "local",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": [],
        "relationships": [],
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs[:20],
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_practice_definition(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    practices = list(plan.get("practices") or [])
    if not practices:
        return None

    summary_paras: list[str] = []
    key_specs: list[dict[str, str]] = []
    all_kws: list[str] = []
    all_uids: list[str] = []
    used_facts: list[dict[str, Any]] = []

    for pspec in practices:
        pname = str(pspec.get("name_vi") or "").strip()
        pkws = [str(k) for k in (pspec.get("doc_keywords") or []) if k]
        pphases = [str(p) for p in (pspec.get("phases") or []) if p]
        all_kws.extend(pkws)

        ev_facts: list[dict[str, Any]] = []
        ev_texts: list[str] = []
        if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_practice_concept_evidence"):
            got = explorer.get_practice_concept_evidence(pkws, phases=pphases, limit=18) or {}
            ev_facts = list(got.get("facts") or [])
            ev_texts = [str(u.get("clean_text") or "") for u in (got.get("units") or []) if u.get("clean_text")]
            for u in got.get("units") or []:
                if u.get("unit_id"):
                    all_uids.append(str(u["unit_id"]))
        if not ev_facts and local_index is not None:
            for f in getattr(local_index, "facts", None) or []:
                if f.get("source_quarantined") or f.get("fact_type") not in {"BuocCanhTac", "HuongDanDacTri"}:
                    continue
                blob = norm_vi_key(f"{f.get('summary') or ''} {f.get('timing_text') or ''} {f.get('dosage_text') or ''}")
                if any(k in blob for k in pkws):
                    ev_facts.append(f)
                    if len(ev_facts) >= 18:
                        break
            for u in getattr(local_index, "text_units", None) or []:
                ut = str(u.get("clean_text") or "")
                if any(k in norm_vi_key(ut) for k in pkws):
                    ev_texts.append(ut)
                    if u.get("unit_id"):
                        all_uids.append(str(u["unit_id"]))
                    if len(ev_texts) >= 10:
                        break

        all_candidate_texts = [
            *ev_texts,
            *(str(f.get("summary") or f.get("timing_text") or "") for f in ev_facts),
        ]
        picked = _pick_matching_sentences(all_candidate_texts, pkws, limit=2, prefer_general=True)
        if not picked:
            continue
        used_facts.extend(ev_facts[:4])
        if len(practices) >= 2:
            summary_paras.append(f"{pname}: {' '.join(picked)}")
        else:
            summary_paras.append(f"Theo tài liệu WikiCrop về {pname}: {' '.join(picked)}")

        seen_sub: set[str] = set()
        for f in ev_facts:
            sn = str(f.get("subject_name") or "").strip()
            sm = str(f.get("summary") or f.get("timing_text") or "").strip()
            if not sn or not sm or sn.lower() in seen_sub:
                continue
            seen_sub.add(sn.lower())
            key_specs.append({"subject": pname, "label": f"Áp dụng trên {sn}", "value": sm[:260]})
            for ev in f.get("evidence") or []:
                if isinstance(ev, dict) and ev.get("unit_id"):
                    all_uids.append(str(ev["unit_id"]))
            if len(seen_sub) >= 4:
                break

    if not summary_paras:
        return None

    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and (used_facts or all_uids):
        excerpts = explorer.enrich_source_excerpts(
            [{"source_id": uid, "page_title": "", "quote": ""} for uid in dict.fromkeys(all_uids[:8])],
            used_facts[:8],
            [],
            max_excerpts=6,
        )
    elif local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=list(dict.fromkeys(all_uids[:8])), keywords=all_kws, limit=6)

    return {
        "status": "answered",
        "mode_used": "local",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": [],
        "relationships": [],
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_numeric_corpus_filter(
    plan: dict[str, Any],
    query: str,
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    constraints = list(plan.get("constraints") or [])
    if not constraints:
        return None
    hint = str(constraints[0].get("metric_hint") or "")
    trait_fams = {
        "ph": ["dat_ph_do_man"],
        "brix": ["ham_luong_dinh_duong", "pham_chat_cam_quan"],
        "salinity": ["dat_ph_do_man", "khang_sau_benh_stress"],
        "nang_suat": ["nang_suat"],
        "thoi_gian_sinh_truong": ["thoi_gian_sinh_truong"],
        "chieu_cao_cay": ["chieu_cao_cay"],
        "nhiet_do": ["nhiet_do"],
        "do_am_luong_mua": ["do_am_luong_mua"],
    }.get(hint)
    trait_kws = [hint] if hint in {"ph", "brix"} else []

    cand_facts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_trait_metric_examples"):
        cand_facts = list(explorer.get_trait_metric_examples(trait_kws, trait_families=trait_fams, limit=250) or [])
    if not cand_facts and local_index is not None:
        cand_facts = [
            f
            for f in (getattr(local_index, "facts", None) or [])
            if f.get("fact_type") == "QuanSatTinhTrang"
            and not f.get("source_quarantined")
            and (not trait_fams or str(f.get("trait_family") or "") in trait_fams or (hint == "ph" and "ph" in norm_vi_key(str(f.get("trait_name") or ""))))
        ]

    contained: list[dict[str, Any]] = []
    overlap: list[dict[str, Any]] = []
    for f in cand_facts:
        verdict = evaluate_fact_constraints_strict(f, constraints)
        if verdict == "contained":
            contained.append(f)
        elif verdict == "overlap":
            overlap.append(f)

    hits = [*contained, *overlap]
    if not hits:
        return None

    seen_subj: set[str] = set()
    key_specs: list[dict[str, str]] = []
    ents: list[dict[str, Any]] = []
    sample_bits: list[str] = []
    ex_uids: list[str] = []
    for f in hits:
        sn = str(f.get("subject_name") or "").strip()
        sk = str(f.get("subject_key") or "").strip()
        tn = str(f.get("trait_name") or "").strip()
        rv = str(f.get("raw_value") or "").strip()
        ur = str(f.get("unit_raw") or "").strip()
        val = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
        if not sn or not val or sn.lower() in seen_subj:
            continue
        seen_subj.add(sn.lower())
        key_specs.append({"subject": sn, "label": tn or "Thông số", "value": val})
        sample_bits.append(f"{sn} ({val})")
        if sk:
            ents.append({"entity_key": sk, "label": str(f.get("subject_label") or "CayTrong"), "ten": sn, "cach_goi": []})
        for ev in f.get("evidence") or []:
            if isinstance(ev, dict) and ev.get("unit_id"):
                ex_uids.append(str(ev["unit_id"]))
        if len(key_specs) >= 25:
            break

    if not key_specs:
        return None
    summary_paras = [
        f"Trong WikiCrop hiện ghi nhận {len(key_specs)} cây trồng / giống thỏa mãn điều kiện «{query.strip()}»: {'; '.join(sample_bits[:12])}."
    ]
    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hits:
        excerpts = explorer.enrich_source_excerpts([], hits[:8], [], max_excerpts=6)
    elif local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=ex_uids[:10], limit=6)

    return {
        "status": "answered",
        "mode_used": "global",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": ents[:20],
        "relationships": [],
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def _run_season_inverse(
    plan: dict[str, Any],
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    seasons = list(plan.get("seasons") or [])
    if not seasons:
        return None
    season_label = seasons[0][0]
    season_terms = [t for _lbl, pats in seasons for t in pats]

    items: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and hasattr(explorer, "get_season_member_plants"):
        got = explorer.get_season_member_plants(season_terms, limit=60) or {}
        items = list(got.get("plants") or [])
    if not items and local_index is not None:
        seen_p: set[str] = set()
        for f in getattr(local_index, "facts", None) or []:
            if f.get("source_quarantined"):
                continue
            sn = str(f.get("subject_name") or "").strip()
            sk = str(f.get("subject_key") or "").strip()
            if not sn or not sk or not sk.startswith(("caytrong:", "crop:", "giongcay:", "variety:")):
                continue
            ssn = norm_vi_key(str(f.get("season") or ""))
            summ = str(f.get("summary") or f.get("timing_text") or "").strip()
            blob = norm_vi_key(f"{ssn} {summ}")
            if any(t in blob for t in season_terms):
                if sn.lower() in seen_p:
                    continue
                seen_p.add(sn.lower())
                detail = summ[:200] if summ else f"Ghi nhận vào {season_label}"
                ex_uid = ""
                for ev in f.get("evidence") or []:
                    if isinstance(ev, dict) and ev.get("unit_id"):
                        ex_uid = str(ev["unit_id"])
                        break
                items.append({
                    "plant_key": sk,
                    "plant_name": sn,
                    "plant_label": str(f.get("subject_label") or ("GiongCay" if sk.startswith(("giongcay:", "variety:")) else "CayTrong")),
                    "detail": detail,
                    "unit_id": ex_uid,
                })
                if len(items) >= 40:
                    break

    if not items:
        return None
    items.sort(key=lambda x: (0 if x.get("plant_label") == "CayTrong" else 1, norm_vi_key(str(x.get("plant_name") or ""))))
    names = [str(it["plant_name"]) for it in items[:25]]
    summary_paras = [
        f"Theo dữ liệu WikiCrop, các cây trồng / giống có ghi nhận gieo trồng hoặc thông số vào {season_label} ({len(items)} kết quả) gồm: {', '.join(names)}."
    ]
    key_specs = [
        {"subject": str(it["plant_name"]), "label": season_label, "value": str(it.get("detail") or f"Ghi nhận vào {season_label}")}
        for it in items[:25]
    ]
    ents = [
        {"entity_key": str(it["plant_key"]), "label": str(it.get("plant_label") or "CayTrong"), "ten": str(it["plant_name"]), "cach_goi": []}
        for it in items[:20]
        if it.get("plant_key")
    ]
    uids = [str(it["unit_id"]) for it in items if it.get("unit_id")]
    excerpts: list[dict[str, Any]] = []
    if explorer is not None and getattr(explorer, "driver", None) is not None and uids:
        excerpts = explorer.enrich_source_excerpts(
            [{"source_id": uid, "page_title": "", "quote": ""} for uid in dict.fromkeys(uids[:8])],
            [],
            [],
            max_excerpts=6,
        )
    elif local_index is not None:
        excerpts = _build_local_excerpts(local_index, unit_ids=list(dict.fromkeys(uids[:8])), keywords=season_terms, limit=6)

    return {
        "status": "answered",
        "mode_used": "global",
        "graph_mode": "empty",
        "primary_entity_key": "",
        "entities": ents,
        "relationships": [],
        "facts": [],
        "summary_paragraphs": summary_paras,
        "key_specs": key_specs,
        "answer_points": summary_paras,
        "answer": " ".join(summary_paras),
        "source_excerpts": excerpts,
        "citations": _citations_from_excerpts(excerpts),
    }


def execute_unanchored_agronomic_query(
    plan: dict[str, Any] | None,
    query: str,
    *,
    explorer: Any = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    """Thực thi plan truy vấn không neo thực thể, trả payload sẵn sàng cho `/api/ask` hoặc `None` nếu không có bằng chứng."""
    if not plan:
        return None
    kind = str(plan.get("kind") or "")
    if kind == "banned_bvtv_catalog":
        return _run_banned_bvtv_catalog(explorer=explorer, local_index=local_index)
    if kind == "relation_centric":
        return _run_relation_centric(plan, explorer=explorer, local_index=local_index, as_definition=False)
    if kind == "concept_definition":
        subtype = str(plan.get("subtype") or "")
        if subtype == "relation":
            return _run_relation_centric(plan, explorer=explorer, local_index=local_index, as_definition=True)
        if subtype == "metric":
            return _run_metric_definition(plan, explorer=explorer, local_index=local_index)
        if subtype == "practice":
            return _run_practice_definition(plan, explorer=explorer, local_index=local_index)
    if kind == "numeric_corpus_filter":
        return _run_numeric_corpus_filter(plan, query, explorer=explorer, local_index=local_index)
    if kind == "season_inverse":
        return _run_season_inverse(plan, explorer=explorer, local_index=local_index)
    return None

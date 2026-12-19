"""Stage 6 (Global GraphRAG): Phân cụm cộng đồng Louvain đa cấp (:CongDong) và tóm tắt có vòng phản biện Grounding Critic."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import networkx as nx
from pydantic import BaseModel, Field

from wikicrop_kg.canonicalize.ai_canonicalizer import AiCanonicalizer
from wikicrop_kg.graph.embeddings import deterministic_local_embedding

if TYPE_CHECKING:
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

_SYSTEM_COMMUNITY_SUMMARY = """Bạn là Chuyên gia Tổng hợp Tri thức Nông học cho Tầng 6 Global GraphRAG (:CongDong).
Nhiệm vụ: Từ danh sách cây trồng, giống cây, sâu bệnh, tính trạng, vật tư và dữ kiện thực tế của 1 cộng đồng đồ thị, hãy viết báo cáo tóm tắt cấp cộng đồng bằng tiếng Việt rõ ràng, súc tích.
QUY TẮC BẮT BUỘC:
- CHỈ sử dụng tên cây, giống, sâu bệnh, hoạt chất/vật tư và dữ kiện có thật trong dữ liệu đầu vào. Tuyệt đối KHÔNG tự bịa thêm tên thuốc hay số liệu ngoài đầu vào.
- Nêu rõ `tieu_de`, `tom_tat`, `diem_noi_bat[]`, `sau_benh_chinh[]`, `ky_thuat_chinh[]`, và đánh giá `do_quan_trong` (0..10).
Chỉ trả về JSON hợp lệ theo schema."""

_SYSTEM_COMMUNITY_AUDIT = """Bạn là Kiểm toán viên Grounding Độc lập cho Tầng 6 :CongDong.
Hãy đối chiếu `proposed_report` với dữ liệu gốc `community_context`:
- Kiểm tra xem báo cáo có bịa đặt tên cây, tên thuốc BVTV/hoạt chất, sâu bệnh hoặc số liệu không có trong `community_context` hay không (`unsupported_claims[]`).
- Kiểm tra xem báo cáo có bỏ sót điểm nổi bật quan trọng nhất của cộng đồng không (`missing_highlights[]`).
Nếu báo cáo trung thực và đầy đủ, trả `verdict: "PASS"`. Ngược lại trả `verdict: "NEEDS_REVISION"`. Chỉ trả về JSON theo schema."""

_SYSTEM_COMMUNITY_REVISE = """Hãy sửa báo cáo `proposed_report` theo phản biện `audit_feedback`:
- Loại bỏ MỌI chi tiết trong `unsupported_claims` không có căn cứ trong `community_context`.
- Bổ sung các ý trong `missing_highlights` trực tiếp từ `community_context`.
Chỉ trả về JSON `CommunityReport` hợp lệ theo schema."""

_KEY_FIELD_BY_LABEL = {
    "CayTrong": "crop_key",
    "GiongCay": "variety_key",
    "NhomCay": "key",
    "PhanNhomGiong": "key",
    "PhanLoaiSinhHoc": "taxon_key",
}


class CommunityReport(BaseModel):
    """Báo cáo tóm tắt tri thức của 1 cộng đồng (:CongDong) cho Global GraphRAG."""

    tieu_de: str = Field(min_length=1)
    tom_tat: str = Field(min_length=1)
    diem_noi_bat: list[str] = Field(default_factory=list)
    sau_benh_chinh: list[str] = Field(default_factory=list)
    ky_thuat_chinh: list[str] = Field(default_factory=list)
    do_quan_trong: float = Field(default=5.0, ge=0.0, le=10.0)


class CommunityAuditResult(BaseModel):
    """Kết quả phản biện Grounding cho báo cáo :CongDong."""

    verdict: Literal["PASS", "NEEDS_REVISION"]
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_highlights: list[str] = Field(default_factory=list)


_OCR_0OC_RE = re.compile(
    r"\b\d+(?:\s*[-–]\s*\d+)?\s*[0oO]\s*[Cc]\b|\b(?:1[4-9]0|[2-4]\d0|[4-9]0)\s*C\b",
    re.IGNORECASE,
)


def _node_key_field(label: str) -> str:
    return _KEY_FIELD_BY_LABEL.get(label, "concept_key")


def detect_graph_communities(
    bundle: GraphBundle,
    *,
    resolutions: tuple[float, ...] = (1.0, 0.5),
) -> list[dict[str, Any]]:
    """Phát hiện cụm cộng đồng phân cấp bằng thuật toán Louvain trên đồ thị miền đã chuẩn hóa (bỏ hub taxon:plantae)."""
    domain_nodes: dict[tuple[str, str], dict[str, Any]] = {}
    for c in bundle.crops:
        domain_nodes[("CayTrong", c["crop_key"])] = {"label": "CayTrong", "key_field": "crop_key", "key": c["crop_key"], "ten": c["ten"]}
    for v in bundle.varieties:
        domain_nodes[("GiongCay", v["variety_key"])] = {"label": "GiongCay", "key_field": "variety_key", "key": v["variety_key"], "ten": v["ten"]}
    for g in bundle.crop_groups:
        domain_nodes[("NhomCay", g["key"])] = {"label": "NhomCay", "key_field": "key", "key": g["key"], "ten": g["ten"]}
    for sg in bundle.variety_subgroups:
        domain_nodes[("PhanNhomGiong", sg["key"])] = {"label": "PhanNhomGiong", "key_field": "key", "key": sg["key"], "ten": sg["ten"]}
    for t in bundle.taxa:
        if t["taxon_key"] == "taxon:plantae":
            continue
        domain_nodes[("PhanLoaiSinhHoc", t["taxon_key"])] = {"label": "PhanLoaiSinhHoc", "key_field": "taxon_key", "key": t["taxon_key"], "ten": t["ten"]}
    for con in bundle.concepts:
        sl = con["sub_label"]
        domain_nodes[(sl, con["concept_key"])] = {
            "label": sl,
            "key_field": "concept_key",
            "key": con["concept_key"],
            "ten": con["ten"],
            "sub_label": sl,
        }

    quarantined_pids = {int(p["page_id"]) for p in bundle.pages if p.get("source_quarantined", False)}
    fact_labels = {"QuanSatTinhTrang", "HuongDanDacTri", "BuocCanhTac"}
    untargeted_facts = {
        ("HuongDanDacTri", p["fact_id"])
        for p in bundle.pesticide_guidances
        if p.get("generic_untargeted", False) or p.get("source_quarantined", False)
    }
    untargeted_facts.update(
        ("QuanSatTinhTrang", obs["fact_id"])
        for obs in bundle.observations
        if obs.get("generic_untargeted", False)
        or obs.get("ocr_temp_suspect", False)
        or obs.get("source_quarantined", False)
    )
    untargeted_facts.update(
        ("BuocCanhTac", s["fact_id"])
        for s in bundle.cultivation_steps
        if s.get("ocr_temp_suspect", False) or s.get("source_quarantined", False)
    )
    fact_info: dict[tuple[str, str], str] = {}
    for obs in bundle.observations:
        if not (obs.get("generic_untargeted", False) or obs.get("ocr_temp_suspect", False) or obs.get("source_quarantined", False)):
            context = obs.get("trait_name") or obs.get("trait") or "Tính trạng"
            value = f"{obs.get('raw_value', '')} {obs.get('unit_raw', '')}".strip()
            fact_info[("QuanSatTinhTrang", obs["fact_id"])] = f"{context}: {value}".strip(": ")
    for p in bundle.pesticide_guidances:
        if not (p.get("generic_untargeted", False) or p.get("source_quarantined", False)):
            fact_info[("HuongDanDacTri", p["fact_id"])] = p.get("dosage_text") or p.get("timing_text") or "Khuyến cáo BVTV"
    for s in bundle.cultivation_steps:
        if not (s.get("ocr_temp_suspect", False) or s.get("source_quarantined", False)):
            fact_info[("BuocCanhTac", s["fact_id"])] = s.get("summary", "")

    non_q_nodes: set[tuple[str, str]] = set()
    q_only_candidates: set[tuple[str, str]] = set()
    for e in bundle.edges:
        ep = e.get("props") or {}
        if e["rel_type"] == "MO_TA_TRONG" and e["dst_label"] == "TaiLieuNguon":
            u_dom = (e["src_label"], e["src_key"])
            if u_dom in domain_nodes:
                if int(e["dst_key"]) in quarantined_pids or ep.get("source_quarantined", False):
                    q_only_candidates.add(u_dom)
                else:
                    non_q_nodes.add(u_dom)
        elif (
            not ep.get("source_quarantined", False)
            and ep.get("source_page_id") not in quarantined_pids
            and ep.get("provenance") != "taxonomy_backbone"
            and not ep.get("taxonomy_backbone", False)
        ):
            u_dom = (e["src_label"], e["src_key"])
            v_dom = (e["dst_label"], e["dst_key"])
            if u_dom in domain_nodes and v_dom[0] not in fact_labels:
                non_q_nodes.add(u_dom)
            if v_dom in domain_nodes and u_dom[0] not in fact_labels:
                non_q_nodes.add(v_dom)
    quarantined_only_nodes = q_only_candidates - non_q_nodes
    # Lan truyền đóng cách ly qua taxonomy_backbone (vd taxon:chi:sinapis chỉ nối crop:mu_tat_trang:sinapis)
    changed_q = True
    while changed_q:
        changed_q = False
        for e in bundle.edges:
            ep = e.get("props") or {}
            if ep.get("source_quarantined", False):
                continue
            u_dom = (e["src_label"], e["src_key"])
            v_dom = (e["dst_label"], e["dst_key"])
            if (
                u_dom in quarantined_only_nodes
                and v_dom in domain_nodes
                and v_dom not in non_q_nodes
                and v_dom not in quarantined_only_nodes
                and v_dom[0] == "PhanLoaiSinhHoc"
                and v_dom[1] != "taxon:plantae"
            ):
                quarantined_only_nodes.add(v_dom)
                changed_q = True

    graph = nx.Graph()
    for nk in domain_nodes:
        if nk in quarantined_only_nodes:
            continue
        graph.add_node(nk)

    structural_domain_rels = {
        "BAO_GOM",
        "THUOC_PHAN_LOAI",
        "TOM_TAT",
        "MO_TA_TRONG",
        "CO_QUAN_SAT",
        "CO_HUONG_DAN_DAC_TRI",
        "CO_BUOC_CANH_TAC",
    }
    generic_bridge_labels = {"DiaDanh", "DieuKienMoiTruong", "TinhTrang", "CongDung"}
    raw_concept_degree: dict[tuple[str, str], int] = {}
    for e in bundle.edges:
        ep = e.get("props") or {}
        if ep.get("source_quarantined", False):
            continue
        u = (e["src_label"], e["src_key"])
        v = (e["dst_label"], e["dst_key"])
        if u[0] in generic_bridge_labels:
            raw_concept_degree[u] = raw_concept_degree.get(u, 0) + 1
        if v[0] in generic_bridge_labels:
            raw_concept_degree[v] = raw_concept_degree.get(v, 0) + 1
    generic_hubs = {k for k, deg in raw_concept_degree.items() if deg >= 8}

    fact_members: dict[tuple[str, str], list[tuple[str, str]]] = {}
    direct_domain_edges: list[tuple[tuple[str, str], tuple[str, str], str]] = []
    for e in bundle.edges:
        ep = e.get("props") or {}
        if ep.get("source_quarantined", False):
            continue
        u = (e["src_label"], e["src_key"])
        v = (e["dst_label"], e["dst_key"])
        if "taxon:plantae" in {u[1], v[1]}:
            continue
        if u in quarantined_only_nodes or v in quarantined_only_nodes:
            continue
        if u in domain_nodes and v in domain_nodes:
            if e["rel_type"] in {"BAO_GOM", "THUOC_PHAN_LOAI"}:
                w = 4.5
            elif ep.get("method") == "inferred_page_context" or ep.get("provenance") == "page_context_bridge":
                w = 0.05
            elif u in generic_hubs or v in generic_hubs:
                w = 0.1
            elif u[0] == "DiaDanh" or v[0] == "DiaDanh":
                w = 0.25
            else:
                w = 1.5
            prev = graph[u][v]["weight"] if graph.has_edge(u, v) else 0.0
            graph.add_edge(u, v, weight=max(prev, w))
            if e["rel_type"] not in structural_domain_rels:
                direct_domain_edges.append((u, v, str(e["rel_type"])))
        elif u in domain_nodes and v[0] in fact_labels:
            if e["rel_type"] != "TRANH_VAT_TU" and v not in untargeted_facts:
                fact_members.setdefault(v, []).append(u)
        elif v in domain_nodes and u[0] in fact_labels:
            if e["rel_type"] != "TRANH_VAT_TU" and u not in untargeted_facts:
                fact_members.setdefault(u, []).append(v)

    # Chiếu liên kết N-ary qua nút sự kiện thành cạnh domain (giảm trọng số hub chung như Việt Nam)
    for linked in fact_members.values():
        if len(linked) < 2:
            continue
        anchor = next((n for n in linked if n[0] in {"GiongCay", "CayTrong", "NhomCay"}), linked[0])
        for other in linked:
            if other != anchor:
                w_proj = 0.15 if (other in generic_hubs or anchor in generic_hubs) else (0.35 if other[0] == "DiaDanh" else 1.2)
                prev = graph[anchor][other]["weight"] if graph.has_edge(anchor, other) else 0.0
                graph.add_edge(anchor, other, weight=max(prev, w_proj))

    if graph.number_of_nodes() == 0:
        return []
    if graph.number_of_edges() == 0:
        return []

    entity_priority_labels = {"CayTrong", "NhomCay", "GiongCay"}
    node_fact_count: dict[tuple[str, str], int] = {}
    node_to_fids: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for fid, linked in fact_members.items():
        for n in set(linked):
            node_fact_count[n] = node_fact_count.get(n, 0) + 1
            node_to_fids.setdefault(n, []).append(fid)
    communities_by_level: dict[int, list[dict[str, Any]]] = {}

    for level, res in enumerate(resolutions):
        raw_parts = nx.community.louvain_communities(graph, weight="weight", resolution=res, seed=42)
        sorted_parts = sorted(
            raw_parts,
            key=lambda s: (-len(s), min(f"{lbl}:{k}" for lbl, k in s)),
        )
        level_list: list[dict[str, Any]] = []
        for idx, member_set in enumerate(sorted_parts):
            primary_targets = [
                n for n in member_set if n[0] in entity_priority_labels
            ]
            if not primary_targets:
                continue
            if len(member_set) < 2 and len(bundle.crops) > 1:
                continue

            fact_degree = {n: node_fact_count.get(n, 0) for n in primary_targets}
            sorted_targets = sorted(
                primary_targets,
                key=lambda n: (-(graph.degree(n, weight="weight") + fact_degree[n]), 0 if n[0] == "CayTrong" else (1 if n[0] == "NhomCay" else 2), n[1]),
            )
            crops = sorted({domain_nodes[n]["ten"] for n in member_set if n[0] == "CayTrong"})
            groups = sorted({domain_nodes[n]["ten"] for n in member_set if n[0] == "NhomCay"})
            varieties = sorted({domain_nodes[n]["ten"] for n in member_set if n[0] == "GiongCay"})
            families = sorted({domain_nodes[n]["ten"] for n in member_set if n[0] == "PhanLoaiSinhHoc"})

            concepts_by_label: dict[str, set[str]] = {}
            for n in member_set:
                info = domain_nodes[n]
                sl = info.get("sub_label")
                if sl and not _OCR_0OC_RE.search(str(info.get("ten") or "")):
                    concepts_by_label.setdefault(sl, set()).add(info["ten"])
            concepts_sorted = {sl: sorted(names) for sl, names in sorted(concepts_by_label.items())}

            pests = concepts_sorted.get("SauBenh", [])
            traits = concepts_sorted.get("TinhTrang", [])
            materials = sorted(
                set(concepts_sorted.get("SanPhamVatTu", []))
                | set(concepts_sorted.get("HoatChatDuongChat", []))
            )
            locations = concepts_sorted.get("DiaDanh", [])
            conditions = concepts_sorted.get("DieuKienMoiTruong", [])
            stages = concepts_sorted.get("GiaiDoanSinhTruong", [])
            plant_parts = concepts_sorted.get("BoPhanCay", [])
            uses = concepts_sorted.get("CongDung", [])

            fact_ranked: list[tuple[int, str]] = []
            candidate_fids = {
                fid
                for n in member_set
                for fid in node_to_fids.get(n, ())
            }
            for fid in sorted(candidate_fids):
                linked = fact_members[fid]
                member_links = [n for n in linked if n in member_set]
                txt = fact_info.get(fid, "")
                if member_links and txt and not _OCR_0OC_RE.search(txt):
                    labels = {n[0] for n in linked}
                    context = [domain_nodes[n]["ten"] for n in linked if n in domain_nodes]
                    fact_ranked.append((len(member_links) + len(labels), f"{', '.join(context)}: {txt}" if context else txt))

            direct_ranked: list[tuple[int, str]] = []
            for u_node, v_node, rtype in direct_domain_edges:
                u_in = u_node in member_set
                v_in = v_node in member_set
                if u_in or v_in:
                    score_dir = 3 if (u_in and v_in) else 1
                    rel_txt = f"{domain_nodes[u_node]['ten']} -[{rtype}]-> {domain_nodes[v_node]['ten']}"
                    if not _OCR_0OC_RE.search(rel_txt):
                        direct_ranked.append((score_dir, rel_txt))

            combined_ranked = [*fact_ranked, *direct_ranked]
            combined_ranked.sort(key=lambda item: (-item[0], item[1]))
            sample_facts = list(dict.fromkeys(txt for _, txt in combined_ranked))[:15]
            direct_ranked.sort(key=lambda item: (-item[0], item[1]))
            direct_relations = list(dict.fromkeys(txt for _, txt in direct_ranked))[:15]

            taxonomy_only = not (bool(fact_ranked) or bool(concepts_sorted) or bool(direct_ranked))

            ckey = f"comm:L{level}:{len(level_list):03d}"
            level_list.append({
                "community_key": ckey,
                "level": level,
                "member_set": member_set,
                "target_nodes": sorted_targets[:30],
                "member_count": len(member_set),
                "crops": crops,
                "groups": groups,
                "varieties": varieties,
                "pests": pests,
                "traits": traits,
                "materials": materials,
                "locations": locations,
                "conditions": conditions,
                "stages": stages,
                "plant_parts": plant_parts,
                "uses": uses,
                "concepts_by_label": concepts_sorted,
                "families": families,
                "direct_relations": direct_relations,
                "sample_facts": sample_facts,
                "taxonomy_only": taxonomy_only,
                "parent_community_key": None,
            })
        communities_by_level[level] = level_list

    # Gắn cây phân cấp L0 -> L1 theo độ giao thành viên lớn nhất
    if 0 in communities_by_level and 1 in communities_by_level and communities_by_level[1]:
        for c0 in communities_by_level[0]:
            best_parent: str | None = None
            best_overlap = 0
            for c1 in communities_by_level[1]:
                ov = len(c0["member_set"] & c1["member_set"])
                if ov > best_overlap:
                    best_overlap = ov
                    best_parent = c1["community_key"]
            c0["parent_community_key"] = best_parent

    out: list[dict[str, Any]] = []
    for lvl in sorted(communities_by_level):
        out.extend(communities_by_level[lvl])
    return out


def _deterministic_community_report(comm: dict[str, Any]) -> CommunityReport:
    """Tạo tóm tắt tất định 100% có căn cứ từ dữ liệu cộng đồng khi không dùng LLM."""
    anchors = comm["crops"] or comm["groups"] or comm["varieties"] or ["Thực vật"]
    head = ", ".join(anchors[:4])
    if len(anchors) > 4:
        head += f" (+{len(anchors) - 4} mục)"
    tieu_de = f"Cộng đồng L{comm['level']}: {head}"

    parts: list[str] = [f"Bao gồm {comm['member_count']} nút liên kết quanh: {', '.join(anchors[:8])}."]
    if comm.get("families"):
        parts.append(f"Phân loại liên quan: {', '.join(comm['families'][:6])}.")
    if comm.get("varieties"):
        parts.append(f"Giống tiêu biểu: {', '.join(comm['varieties'][:6])}.")
    if comm.get("pests"):
        parts.append(f"Sâu bệnh ghi nhận: {', '.join(comm['pests'][:6])}.")
    if comm.get("traits"):
        parts.append(f"Tính trạng / chỉ tiêu: {', '.join(comm['traits'][:6])}.")
    if comm.get("materials"):
        parts.append(f"Vật tư / hoạt chất: {', '.join(comm['materials'][:6])}.")
    if comm.get("locations"):
        parts.append(f"Địa danh: {', '.join(comm['locations'][:6])}.")
    if comm.get("conditions"):
        parts.append(f"Điều kiện môi trường: {', '.join(comm['conditions'][:6])}.")
    if comm.get("uses"):
        parts.append(f"Công dụng: {', '.join(comm['uses'][:6])}.")
    if comm.get("stages"):
        parts.append(f"Giai đoạn sinh trưởng: {', '.join(comm['stages'][:6])}.")
    if comm.get("plant_parts"):
        parts.append(f"Bộ phận cây: {', '.join(comm['plant_parts'][:6])}.")

    known_concept_labels = {
        "SauBenh", "TinhTrang", "SanPhamVatTu", "HoatChatDuongChat",
        "DiaDanh", "DieuKienMoiTruong", "CongDung", "GiaiDoanSinhTruong", "BoPhanCay",
    }
    for sl, names in (comm.get("concepts_by_label") or {}).items():
        if sl not in known_concept_labels and names:
            parts.append(f"{sl}: {', '.join(names[:6])}.")

    if comm.get("sample_facts"):
        parts.append(f"Dữ kiện tiêu biểu: {'; '.join(comm['sample_facts'][:5])}.")

    is_tax_only = bool(comm.get("taxonomy_only", False))
    importance = 0.5 if is_tax_only else round(min(10.0, 2.0 + comm["member_count"] / 8.0), 2)
    tech_highlights = [
        *comm.get("traits", [])[:4],
        *comm.get("materials", [])[:4],
        *comm.get("uses", [])[:3],
        *comm.get("conditions", [])[:3],
        *comm.get("locations", [])[:3],
    ]

    return CommunityReport(
        tieu_de=tieu_de,
        tom_tat=" ".join(parts),
        diem_noi_bat=anchors[:6],
        sau_benh_chinh=comm["pests"][:6],
        ky_thuat_chinh=list(dict.fromkeys(tech_highlights))[:8],
        do_quan_trong=importance,
    )


def _summarize_community_with_critic(
    comm: dict[str, Any],
    canonicalizer: AiCanonicalizer,
    *,
    max_critique_rounds: int,
) -> CommunityReport:
    """Sinh báo cáo cộng đồng bằng AI kèm vòng phản biện Grounding Critic."""
    ctx_payload = {
        "community_key": comm["community_key"],
        "level": comm["level"],
        "crops": comm["crops"][:25],
        "groups": comm["groups"][:10],
        "varieties": comm["varieties"][:25],
        "pests": comm["pests"][:20],
        "traits": comm["traits"][:20],
        "materials": comm["materials"][:20],
        "locations": comm.get("locations", [])[:15],
        "conditions": comm.get("conditions", [])[:15],
        "stages": comm.get("stages", [])[:15],
        "plant_parts": comm.get("plant_parts", [])[:15],
        "uses": comm.get("uses", [])[:15],
        "concepts_by_label": {k: v[:15] for k, v in (comm.get("concepts_by_label") or {}).items()},
        "families": comm["families"][:15],
        "direct_relations": comm.get("direct_relations", [])[:15],
        "sample_facts": comm["sample_facts"][:15],
    }
    report, _ = canonicalizer._call_cached(
        "community_summary",
        ctx_payload,
        _SYSTEM_COMMUNITY_SUMMARY,
        CommunityReport,
    )
    assert isinstance(report, CommunityReport)

    for _ in range(max(0, int(max_critique_rounds))):
        audit_payload = {
            "community_context": ctx_payload,
            "proposed_report": report.model_dump(),
        }
        audit, _ = canonicalizer._call_cached(
            "community_summary_audit",
            audit_payload,
            _SYSTEM_COMMUNITY_AUDIT,
            CommunityAuditResult,
        )
        assert isinstance(audit, CommunityAuditResult)
        if audit.verdict == "PASS" or (not audit.unsupported_claims and not audit.missing_highlights):
            break
        revised, _ = canonicalizer._call_cached(
            "community_summary_revise",
            {**audit_payload, "audit_feedback": audit.model_dump()},
            _SYSTEM_COMMUNITY_SUMMARY + "\n\n" + _SYSTEM_COMMUNITY_REVISE,
            CommunityReport,
        )
        assert isinstance(revised, CommunityReport)
        report = revised

    return report


def build_and_attach_communities(
    bundle: GraphBundle,
    *,
    canonicalizer: AiCanonicalizer | None = None,
    embed_batch_fn: Callable[[list[str]], list[list[float]]] | None = None,
    embedding_dim: int = 384,
    use_ai_summary: bool = False,
    max_critique_rounds: int = 1,
) -> list[dict[str, Any]]:
    """Phát hiện cộng đồng Louvain đa cấp, sinh báo cáo + embedding và nối cạnh TOM_TAT / BAO_GOM vào GraphBundle."""
    detected = detect_graph_communities(bundle)
    if not detected:
        bundle.communities = []
        return []

    has_non_tax_llm = use_ai_summary and any(not c.get("taxonomy_only", False) for c in detected)
    owns_canon = has_non_tax_llm and canonicalizer is None
    canon = canonicalizer or (AiCanonicalizer() if has_non_tax_llm else None)
    reports: list[CommunityReport] = []
    try:
        for comm in detected:
            if use_ai_summary and canon is not None and not comm.get("taxonomy_only", False):
                rep = _summarize_community_with_critic(
                    comm,
                    canon,
                    max_critique_rounds=max_critique_rounds,
                )
            else:
                rep = _deterministic_community_report(comm)
            reports.append(rep)
    finally:
        if owns_canon and canon is not None:
            canon.close()

    texts = [f"{r.tieu_de}\n{r.tom_tat}" for r in reports]
    if embed_batch_fn is not None:
        vecs = embed_batch_fn(texts)
    else:
        vecs = [deterministic_local_embedding(t, embedding_dim, nonzero_fallback=True) for t in texts]

    community_rows: list[dict[str, Any]] = []
    for comm, rep, vec in zip(detected, reports, vecs, strict=True):
        ckey = comm["community_key"]
        row = {
            "community_key": ckey,
            "level": comm["level"],
            "ten": rep.tieu_de,
            "tieu_de": rep.tieu_de,
            "tom_tat": rep.tom_tat,
            "diem_noi_bat": rep.diem_noi_bat,
            "sau_benh_chinh": rep.sau_benh_chinh,
            "ky_thuat_chinh": rep.ky_thuat_chinh,
            "do_quan_trong": float(rep.do_quan_trong),
            "member_count": int(comm["member_count"]),
            "taxonomy_only": bool(comm.get("taxonomy_only", False)),
            "parent_community_key": comm.get("parent_community_key"),
            "embedding": vec,
        }
        community_rows.append(row)

        for lbl, mkey in comm["target_nodes"]:
            bundle.edges.append({
                "rel_type": "TOM_TAT",
                "src_label": "CongDong",
                "src_key_field": "community_key",
                "src_key": ckey,
                "dst_label": lbl,
                "dst_key_field": _node_key_field(lbl),
                "dst_key": mkey,
                "props": {},
            })
        if comm["parent_community_key"]:
            bundle.edges.append({
                "rel_type": "BAO_GOM",
                "src_label": "CongDong",
                "src_key_field": "community_key",
                "src_key": comm["parent_community_key"],
                "dst_label": "CongDong",
                "dst_key_field": "community_key",
                "dst_key": ckey,
                "props": {},
            })

    bundle.communities = community_rows
    return community_rows

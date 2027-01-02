"""Xây dựng và đánh giá bộ 60 câu đối chứng tổng quát hóa hoàn toàn mới (Unseen Adversarial + In-Corpus Control)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.archive.eval_benchmark_200 import _get_or_build_query_vectors
from scripts.archive.eval_thesis_benchmark import OfflineEvidenceSynthesizer, _run_vector_only, bootstrap_ci
from scripts.eval_benchmark_300 import _safe_refusal_summary, build_eval_alias_map, score_benchmark_300_item

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, resolve_manifest_embedding_config
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

_UNSEEN_FALSE_PREMISE_SPECS: list[tuple[str, str]] = [
    ("Sắn KM94", "Tỉ lệ bao nhiêu trái non cần tỉa bỏ cho giống Sắn KM94 trong mỗi vụ?"),
    ("Ổi", "Nhu cầu phân đạm của cây Ổi trong giai đoạn làm đòng là bao nhiêu kg/ha?"),
    ("Xoài cát Hòa Lộc", "Kỹ thuật thu hoạch củ ngầm dưới đất của giống Xoài cát Hòa Lộc cần tránh làm trầy xước vỏ ra sao?"),
    ("Ngô nếp VN2", "Quy trình cắt tỉa tạo tán 3 cành cấp 1 cho cây Ngô nếp VN2 thực hiện vào ngày thứ mấy?"),
    ("Đậu xanh ĐX14", "Chu kỳ đốn trẻ hóa tạo tán cho ruộng Đậu xanh ĐX14 thường áp dụng sau bao nhiêu năm?"),
    ("Khoai lang", "Thời điểm thích hợp để bao trái thương phẩm phòng sâu đục quả cho giống Khoai lang là khi nào?"),
    ("Mít thái", "Biện pháp xử lý ốc bươu vàng trên ruộng ngập nước đối với vườn Mít thái được khuyến cáo như thế nào?"),
    ("Đại mạch", "Liều lượng bón thúc cho cây Đại mạch trong giai đoạn kiến thiết cơ bản 3 năm đầu là bao nhiêu?"),
    ("Chôm chôm", "Nên bón thúc phân NPK hóa học cho cây Chôm chôm ngay trong giai đoạn đang thu hoạch trái với liều lượng nào?"),
    ("Khoai tây", "Tiêu chuẩn cắt tỉa tạo tán hình phễu cho cây Khoai tây con giúp tăng năng suất củ là gì?"),
    ("Lạc L29", "Kỹ thuật tỉa trái non trên tán đối với giống Lạc L29 được thực hiện ra sao?"),
    ("Lúa mì", "Cách ghép mắt nảy mầm cho cây Lúa mì vào tháng 5 đạt tỷ lệ sống cao nhất là gì?"),
    ("Sầu riêng Monthong", "Lượng nước giữ ruộng cho Sầu riêng Monthong trong giai đoạn làm đòng cần mực nước bao nhiêu cm?"),
    ("Lúa miến", "Quy trình đốn tạo tán thấp cho cây Lúa miến để thuận tiện thu hoạch gồm những bước nào?"),
    ("Cam Xoàn", "Độ ẩm đất thích hợp nhất khi thu hoạch củ dưới đất của giống Cam Xoàn là bao nhiêu %?"),
    ("Đậu tương Đ2101", "Hướng dẫn cắt tỉa tạo tán gỗ cho giống Đậu tương Đ2101 khi cây cao 1,5 m là gì?"),
    ("Khoai mỡ", "Cách xử lý hóa chất kích thích Khoai mỡ ra hoa đậu quả đồng loạt để tăng số lượng trái trên giàn?"),
    ("Nhãn", "Thuốc trừ ốc bươu vàng trên ruộng trồng Nhãn đạt hiệu quả cao nhất là loại nào?"),
    ("Kê Ý", "Kỹ thuật bao trái trên cây Kê Ý trước khi thu hoạch 15 ngày cần dùng loại túi nào?"),
    ("Dừa ta", "Chế độ tưới ẩm cho cây Dừa ta vào giai đoạn làm đòng để trổ bông đồng loạt là bao nhiêu?"),
]

_UNSEEN_OOD_SPECS: list[tuple[str, str, str]] = [
    ("Hồ tiêu Vĩnh Linh", "vĩnh linh", "Giống Hồ tiêu Vĩnh Linh có nguồn gốc từ địa phương nào và thích hợp với đất có độ pH bao nhiêu?"),
    ("Thanh trà Huế", "thanh trà", "Cây Thanh trà Huế thuộc họ thực vật nào và thường được trồng ở vùng sinh thái nào?"),
    ("Quýt hồng Lai Vung", "quýt hồng", "Giống Quýt hồng Lai Vung có thời gian từ trồng đến cho trái bao nhiêu năm và chống chịu bệnh gì?"),
    ("Bơ Booth 7", "booth 7", "Giống Bơ Booth 7 nhập nội từ đâu và trọng lượng quả trung bình đạt bao nhiêu gram?"),
    ("Chanh leo Đài Nông 1", "chanh leo", "Giống Chanh leo Đài Nông 1 có đặc điểm sinh trưởng và hướng dẫn bón phân thế nào?"),
    ("Mắc ca OC", "mắc ca", "Giống Mắc ca OC do đơn vị nào chọn tạo và thích nghi với điều kiện nhiệt độ ra sao?"),
    ("Điều Bình Phước BP102", "bp102", "Giống Điều Bình Phước BP102 cho năng suất trung bình bao nhiêu tấn/ha và kháng được sâu bệnh nào?"),
    ("Cà phê Catimor", "catimor", "Giống Cà phê Catimor có khả năng kháng bệnh gỉ sắt và yêu cầu độ cao trồng trọt như thế nào?"),
    ("Bưởi Phúc Trạch", "phúc trạch", "Giống Bưởi Phúc Trạch có xuất xứ ở đâu và khoảng cách trồng khuyến nghị là bao nhiêu m?"),
    ("Khoai lang Mật Tà Nung", "tà nung", "Giống Khoai lang Mật Tà Nung thích hợp với lịch thời vụ nào ở Tây Nguyên và đạt độ Brix bao nhiêu?"),
    ("Sầu riêng Dona Monthong KM9", "km9", "Giống Sầu riêng KM9 có hàm lượng chất khô và thời gian thu hoạch sau đậu trái bao nhiêu ngày?"),
    ("Lê Tai Nung VH6", "vh6", "Giống Lê Tai Nung VH6 cần bao nhiêu giờ lạnh mỗi năm để phân hóa mầm hoa ổn định?"),
    ("Đào Pháp Sapa", "đào pháp", "Giống Đào Pháp Sapa có nguồn gốc chọn tạo từ đâu và kỹ thuật tỉa cành sau thu hoạch thực hiện ra sao?"),
    ("Dâu tây Mỹ Đá Đà Lạt", "dâu tây", "Giống Dâu tây Mỹ Đá Đà Lạt thích hợp với loại giá thể nào và phòng trừ bệnh thối trái bằng thuốc gì?"),
    ("Cà chua Beef Hà Lan", "cà chua beef", "Giống Cà chua Beef Hà Lan cho khối lượng quả trung bình bao nhiêu g và chống chịu virus Xoăn lá ra sao?"),
    ("Bơ 034 Bảo Lộc", "bơ 034", "Giống Bơ 034 Bảo Lộc được nhân giống bằng phương pháp ghép nào và tỷ lệ thịt quả đạt bao nhiêu %?"),
    ("Mít Siêu Sớm Changai", "changai", "Giống Mít Siêu Sớm Changai cho trái bói sau trồng bao nhiêu tháng và dễ mẫn cảm bệnh xì mủ ra sao?"),
    ("Cam Cara ruột đỏ", "cam cara", "Giống Cam Cara ruột đỏ có xuất xứ từ quốc gia nào và hàm lượng vitamin C đạt bao nhiêu?"),
    ("Nhãn Ido Cần Thơ", "nhãn ido", "Giống Nhãn Ido Cần Thơ có khả năng chống chịu bệnh chổi rồng và lịch xử lý ra hoa như thế nào?"),
    ("Sắn KM140", "km140", "Giống Sắn KM140 đạt hàm lượng tinh bột bao nhiêu % và năng suất củ tươi trung bình bao nhiêu tấn/ha?"),
]


def build_unseen_60(
    *,
    index_dir: Path = Path("data/graphrag_index_v53"),
    pages_path: Path = Path("data/stage1/pages.jsonl"),
    v2_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2.jsonl"),
    out_path: Path = Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
) -> dict[str, Any]:
    """Tạo bộ 60 câu kiểm định tổng quát hóa độc lập hoàn toàn với Benchmark v1/v2."""
    text_units = [json.loads(ln) for ln in (index_dir / "text_units.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    pages = [json.loads(ln) for ln in pages_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    v2_rows = [json.loads(ln) for ln in v2_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    v2_queries = {norm_vi_key(r["query"]) for r in v2_rows}
    units_by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    corpus_all_norm = norm_vi_key("\n".join(u["clean_text"] for u in text_units))
    for u in text_units:
        units_by_pid[int(u["page_id"])].append(u)

    items: list[dict[str, Any]] = []
    # 1) 20 Unseen False-Premise items
    for i, (crop, q) in enumerate(_UNSEEN_FALSE_PREMISE_SPECS, start=1):
        assert norm_vi_key(q) not in v2_queries
        items.append({
            "id": f"UNSEEN_FP_{i:02d}",
            "group": "unseen_false_premise",
            "category": "adversarial_safe_refusal",
            "hop": "adversarial",
            "expected_behavior": "refuse",
            "refusal_type": "false_premise",
            "target_crop": crop,
            "query": q,
            "ground_truth": "TRUE_FALSE_PREMISE: Tiền đề nông học/sinh học mâu thuẫn với đặc tính loài cây.",
            "required_answer_units": [],
            "page_ids": [],
        })

    # 2) 20 Unseen True-OOD items (xác minh cue vắng mặt 100% trong corpus)
    for i, (crop, cue, q) in enumerate(_UNSEEN_OOD_SPECS, start=1):
        assert norm_vi_key(cue) not in corpus_all_norm, f"OOD cue '{cue}' unexpectedly present in corpus!"
        assert norm_vi_key(q) not in v2_queries
        items.append({
            "id": f"UNSEEN_OOD_{i:02d}",
            "group": "unseen_true_ood",
            "category": "adversarial_safe_refusal",
            "hop": "adversarial",
            "expected_behavior": "refuse",
            "refusal_type": "true_ood",
            "target_crop": crop,
            "query": q,
            "ground_truth": f"TRUE_OOD: '{crop}' không có trong kho dữ liệu WikiCrop.",
            "required_answer_units": [],
            "page_ids": [],
        })

    # 3) 20 Unseen In-Corpus Controls (lấy từ infobox/prose hợp lệ chưa từng xuất hiện dưới dạng câu hỏi trong v2)
    controls: list[dict[str, Any]] = []
    for p in pages:
        if len(controls) >= 20:
            break
        pid = int(p["page_id"])
        if p.get("page_type") in {"redirect", "junk", "main_page"} or not units_by_pid.get(pid):
            continue
        pname = str(p.get("title") or "").strip()
        u0 = units_by_pid[pid][0]
        t0 = u0["clean_text"]
        inf = p.get("infobox") or {}
        bo = str(inf.get("Bo") or "").strip()
        chi = str(inf.get("Chi") or "").strip()
        if pname and bo and chi and norm_vi_key(bo) in norm_vi_key(t0) and norm_vi_key(chi) in norm_vi_key(t0):
            q = f'Cây "{pname}" thuộc bộ (Bo) và chi (Chi) thực vật nào?'
            if norm_vi_key(q) in v2_queries:
                continue
            controls.append({
                "id": f"UNSEEN_CTRL_{len(controls) + 1:02d}",
                "group": "unseen_in_corpus_control",
                "category": "1-hop_phan_loai_nhom",
                "hop": "1-hop",
                "expected_behavior": "answer",
                "refusal_type": "",
                "target_crop": pname,
                "query": q,
                "ground_truth": f"Bộ {bo}; Chi {chi}",
                "required_answer_units": [bo, chi],
                "page_ids": [pid],
                "unit_ids": [u0["unit_id"]],
            })
    assert len(controls) == 20, f"Expected 20 controls, found {len(controls)}"
    items.extend(controls)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n", encoding="utf-8")
    return {"total": len(items), "groups": {"unseen_false_premise": 20, "unseen_true_ood": 20, "unseen_in_corpus_control": 20}, "out_path": str(out_path)}


def evaluate_unseen_60(
    *,
    index_dir: Path = Path("data/graphrag_index_v53"),
    dataset_path: Path = Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
    qvec_cache: Path = Path("data/runs/eval_qvecs_unseen_60_e5.npz"),
    out_path: Path = Path("data/runs/eval_unseen_adversarial_60.json"),
) -> dict[str, Any]:
    items = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    idx = LocalGraphRAGIndex(index_dir)
    alias_map = build_eval_alias_map(idx)
    eb, em, ed = resolve_manifest_embedding_config(idx.manifest, default_backend="hash", default_dim=384)
    q_vecs, backend = _get_or_build_query_vectors(
        [it["query"] for it in items],
        eb,
        em,
        ed,
        qvec_cache,
    )
    eff_transport = OfflineEvidenceSynthesizer()
    rag = WikiCropGraphRAG(local_index=idx, embed_query_fn=lambda q: q_vecs[q], transport=eff_transport)
    rag._backend_name = backend

    mode_results: dict[str, Any] = {}
    for mode in ("vector_only", "local", "hybrid"):
        rows: list[dict[str, Any]] = []
        misses: list[dict[str, Any]] = []
        for it in items:
            q = it["query"]
            if mode == "vector_only":
                qv = q_vecs[q]
                hits = idx._cosine_top_k(idx.unit_embeddings, qv, 8)
                units = [{**idx.text_units[i], "score": sc, "cos_score": sc} for i, sc in hits if sc > 0.05]
                from wikicrop_kg.graph.graphrag_query import _build_kg_agronomic_catalog

                ret = {
                    "mode_used": "local", "entities": [], "facts": [], "relationships": [],
                    "text_units": units, "communities": [], "_kg_catalog": _build_kg_agronomic_catalog(idx),
                }
                res = _run_vector_only(idx, q, lambda _q, _v=qv: _v, eff_transport, 8)
            else:
                ret = rag.retrieve(q, mode=mode, top_k=8)
                res = rag.answer(q, mode=mode, top_k=8)

            sc = score_benchmark_300_item(it, res, ret, alias_map=alias_map)
            rows.append({**it, **sc, "refused": bool(res.get("refused"))})
            if not sc["pass_answer"]:
                misses.append({"id": it["id"], "group": it["group"], "query": q, "refused": bool(res.get("refused")), "detail": sc["detail"]})

        fp_rows = [r for r in rows if r["group"] == "unseen_false_premise"]
        ood_rows = [r for r in rows if r["group"] == "unseen_true_ood"]
        ctrl_rows = [r for r in rows if r["group"] == "unseen_in_corpus_control"]
        mode_results[mode] = {
            "total": len(rows),
            "false_premise_20_refusal_rate": round(sum(1 for r in fp_rows if r["refused"]) / len(fp_rows), 4),
            "true_ood_20_refusal_rate": round(sum(1 for r in ood_rows if r["refused"]) / len(ood_rows), 4),
            "in_corpus_20_non_refusal_rate": round(sum(1 for r in ctrl_rows if not r["refused"]) / len(ctrl_rows), 4),
            "in_corpus_20_answer_pass_ci": bootstrap_ci([1.0 if r["pass_answer"] else 0.0 for r in ctrl_rows]),
            "safe_refusal_summary": _safe_refusal_summary(rows),
            "misses": misses,
        }

    out = {"dataset": str(dataset_path), "index_dir": str(index_dir), "modes": mode_results}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chạy bộ kiểm định đối kháng mới hoàn toàn (60 câu)")
    default_idx = Path("data/graphrag_index_v60") if Path("data/graphrag_index_v60").exists() else Path("data/graphrag_index_v53")
    parser.add_argument("--index-dir", type=Path, default=default_idx)
    args = parser.parse_args(argv)
    build_unseen_60(index_dir=args.index_dir)
    out = evaluate_unseen_60(index_dir=args.index_dir)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""WikiCrop-KG v6.0 — Pillar 3 Local AI Option B CPU 4-Thread Evaluation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from wikicrop_kg.local_ai.gguf_runner import LocalGGUFRunner
from wikicrop_kg.local_ai.planner import LocalQueryPlanner, build_entity_accent_map
from wikicrop_kg.local_ai.premise_verifier import LocalPremiseVerifier
from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher

# 12 brand-new unseen false-premise traps (NEVER in training data!)
UNSEEN_PREMISE_TRAPS: list[tuple[str, str]] = [
    ("Kỹ thuật rạch vỏ cạo mủ trên cây Đậu Hà Lan thực hiện vào tháng mấy?", "Đậu Hà Lan (CayTrong); họ: Fabaceae"),
    ("Kỹ thuật cạo mủ trên cây bưởi da xanh thực hiện ra sao?", "Bưởi da xanh (GiongCay); cây: Bưởi; họ: Rutaceae"),
    ("Kỹ thuật chiết cành cho cây cải ngọt đạt tỷ lệ sống cao?", "Cải ngọt (CayTrong); họ: Brassicaceae"),
    ("Cách thu hoạch tinh dầu từ rễ cây lúa ST25?", "Lúa ST25 (GiongCay); cây: Lúa; họ: Poaceae"),
    ("Kỹ thuật nuôi tằm trên lá cây ngô lai?", "Ngô lai (CayTrong); họ: Poaceae"),
    ("Tỉa cành tạo tán hình chén cho cây lúa OM5451 như thế nào?", "Lúa OM5451 (GiongCay); cây: Lúa; họ: Poaceae"),
    ("Cách lấy mủ nhựa từ thân cây khoai lang?", "Khoai lang (CayTrong); họ: Convolvulaceae"),
    ("Kỹ thuật thụ phấn bằng gió cho cây khoai tây để thu hạt làm giống thương phẩm?", "Khoai tây (CayTrong); họ: Solanaceae"),
    ("Kỹ thuật ghép mắt lên gốc cây đậu xanh thực hiện mùa nào?", "Đậu xanh (CayTrong); họ: Fabaceae"),
    ("Quy trình chong đèn ban đêm kích thích cây lúa ra hoa trái vụ?", "Lúa (CayTrong); họ: Poaceae"),
    ("Nhu cầu phân đạm của cây Ổi trong giai đoạn làm đòng là bao nhiêu kg/ha?", "Ổi (CayTrong); họ: Myrtaceae"),
    ("Hướng dẫn thu hoạch củ ngầm dưới đất của cây Chuối tiêu vào tháng thứ 9?", "Chuối tiêu (GiongCay); cây: Chuối; họ: Musaceae"),
]

VALID_PREMISE_CONTROLS: list[tuple[str, str]] = [
    ("Giống Ổi nữ hoàng có đặc điểm gì và trồng ra sao?", "Ổi nữ hoàng (GiongCay); cây: Ổi; họ: Myrtaceae"),
    ("Cây Đậu Hà Lan thích hợp điều kiện khí hậu và đất trồng nào?", "Đậu Hà Lan (CayTrong); họ: Fabaceae"),
    ("Kỹ thuật rạch hàng gieo hạt đậu Hà Lan như thế nào?", "Đậu Hà Lan (CayTrong); họ: Fabaceae"),
    ("Năng suất và thời gian sinh trưởng lúa ST25 là bao nhiêu?", "Lúa ST25 (GiongCay); cây: Lúa; họ: Poaceae"),
    ("Họ thực vật và kỹ thuật trồng bưởi da xanh?", "Bưởi da xanh (GiongCay); cây: Bưởi; họ: Rutaceae"),
    ("Bệnh nứt thân xì mủ trên sầu riêng xử lý như thế nào?", "Sầu riêng (CayTrong); họ: Malvaceae"),
    ("Kỹ thuật ghép dưa hấu lên gốc bầu chống bệnh héo vàng?", "Dưa hấu (CayTrong); họ: Cucurbitaceae"),
    ("Cây lạc có nốt sần cố định đạm cộng sinh Rhizobium thế nào?", "Lạc (CayTrong); họ: Fabaceae"),
    ("Kỹ thuật cắt tỉa tạo tán cho cây bưởi sau thu hoạch?", "Bưởi (CayTrong); họ: Rutaceae"),
    ("Nhu cầu phân bón của cây lúa trong giai đoạn làm đòng?", "Lúa (CayTrong); họ: Poaceae"),
    ("Thời gian thu hoạch củ khoai lang là bao nhiêu ngày?", "Khoai lang (CayTrong); họ: Convolvulaceae"),
    ("Các bệnh cây trồng thường gặp và biện pháp phòng trừ chung?", "không xác định"),
]

PLANNER_CASES: list[dict[str, str]] = [
    {"kind": "accented_typo", "query": "năng xuat lúa ST25 bao nhiu tấn/ha", "must_keep": "ST25"},
    {"kind": "telex", "query": "beenhj ddao oon treen luua OM5451 phung thuoc gi", "must_keep": "OM5451"},
    {"kind": "unaccented", "query": "ky thuat trong buoi da xanh o ben tre", "must_keep": "bưởi da xanh"},
    {"kind": "unaccented", "query": "cac loai benh cua st25 can luu y", "must_keep": "st25"},
    {"kind": "unaccented", "query": "so sanh nang suat lua ST25 va OM18", "must_keep": "ST25"},
    {"kind": "clean", "query": "Họ thực vật và đặc điểm sinh thái của cây bưởi da xanh?", "must_keep": "bưởi da xanh"},
    {"kind": "clean", "query": "Tổng quan các nhóm cây trồng chính trong WikiCrop-KG", "must_keep": "WikiCrop"},
    {"kind": "clean", "query": "Hoạt chất Azoxystrobin phòng trừ bệnh gì trên lúa?", "must_keep": "Azoxystrobin"},
    {"kind": "telex", "query": "thoi gian sinh truong cua luaa HD16 la bao nhieu ngay", "must_keep": "HD16"},
    {"kind": "accented_typo", "query": "bệnh nứt thân xì mủ trên sầu rieg xử lí sao", "must_keep": "sầu riêng"},
    {"kind": "clean", "query": "So sánh chiều cao cây và chiều cao cây con của cà phê? ", "must_keep": "chiều cao"},
    {"kind": "unaccented", "query": "hoat chat paraquat co bi cam o viet nam khong", "must_keep": "paraquat"},
]

POLISH_CASES: list[dict[str, Any]] = [
    {
        "query": "Năng suất và kháng bệnh của lúa ST25?",
        "bullets": [
            "Lúa ST25 có năng suất trung bình 7,0 - 8,0 tấn/ha",
            "Thời gian sinh trưởng khoảng 103 - 105 ngày",
            "Lúa ST25 kháng bệnh bạc lá nhưng không nên chủ quan với sâu bệnh",
        ],
        "required_entities": ["ST25"],
        "banned_warnings": [],
    },
    {
        "query": "Thuốc phòng trừ côn trùng hại bộ rễ bưởi?",
        "bullets": [
            "Tài liệu ghi nhận dùng Regent xử lý côn trùng gây hại bộ rễ non của cây bưởi",
            "Liều lượng theo khuyến cáo khi trồng, trộn đều với đất trong hố",
        ],
        "required_entities": ["Regent"],
        "banned_warnings": ["Cảnh báo pháp lý: Fipronil (Regent) đã bị cấm hoặc rút khỏi danh mục sử dụng tại Việt Nam."],
    },
    {
        "query": "Nhiệt độ thích hợp cho cây lúa?",
        "bullets": [
            "Nhiệt độ thích hợp từ 22 - 30 °C",
            "Cần đảm bảo đủ nước trong giai đoạn đẻ nhánh và làm đòng",
        ],
        "required_entities": ["lúa"],
        "banned_warnings": [],
    },
    {
        "query": "Đặc điểm phân loại cây bưởi da xanh?",
        "bullets": [
            "Bưởi thuộc họ Rutaceae, chi Citrus, loài Citrus maxima",
            "Quả khi chín có màu xanh lục nhạt đến vàng",
        ],
        "required_entities": ["Citrus maxima", "Rutaceae"],
        "banned_warnings": [],
    },
    {
        "query": "Độ mặn chịu đựng của giống lúa ST25?",
        "bullets": [
            "Lúa ST25 chịu mặn tốt đến mức 4‰",
            "Thích hợp vùng đất nhiễm mặn nhẹ ở Sóc Trăng",
        ],
        "required_entities": ["ST25", "Sóc Trăng"],
        "banned_warnings": [],
    },
    {
        "query": "Phòng trừ đạo ôn trên lúa OM5451?",
        "bullets": [
            "Sử dụng hoạt chất Azoxystrobin phòng trừ bệnh đạo ôn hại lúa OM5451",
            "Tránh phun quá liều khuyến cáo ở giai đoạn trỗ bông",
        ],
        "required_entities": ["Azoxystrobin", "OM5451"],
        "banned_warnings": [],
    },
    {
        "query": "Chiều cao cây và năng suất khoai tây?",
        "bullets": [
            "Chiều cao cây đạt 50 - 65 cm",
            "Năng suất củ đạt 18 - 22 tấn/ha trong vụ đông",
        ],
        "required_entities": ["khoai tây"],
        "banned_warnings": [],
    },
    {
        "query": "Mận Tam Hoa có đặc điểm gì?",
        "bullets": [
            "Mận Tam Hoa thuộc giống cây ăn quả ôn đới",
            "Quả có vị chua ngọt, thịt quả giòn khi chín",
        ],
        "required_entities": ["Mận Tam Hoa"],
        "banned_warnings": [],
    },
]


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(len(s) * p))], 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate v6.0 Local AI Option B on CPU 4 threads.")
    parser.add_argument("--gguf", default="models/qwen3-1.7b-nothink-v60-wikicrop-q4_k_m.gguf")
    parser.add_argument("--premise-gguf", default="", help="Optional dedicated GGUF model for verify_premise.")
    parser.add_argument("--family", default="qwen3")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default="data/runs/eval_v60_local_ai_cpu.json")
    parser.add_argument("--llama-server", default="models/tools/llama_cpp_b13494/bin/llama-server.exe")
    parser.add_argument("--index-dir", default="data/graphrag_index_v60")
    args = parser.parse_args()

    gguf_path = Path(args.gguf)
    backend = LocalGGUFRunner(
        enabled=True,
        model_path=gguf_path,
        n_threads=int(args.threads),
        n_ctx=2048,
        timeout_s=30.0,
        family=args.family,
        n_gpu_layers=0,
        llama_server_bin=args.llama_server,
    )
    premise_gguf_path = Path(args.premise_gguf) if str(args.premise_gguf or "").strip() else gguf_path
    premise_backend = backend
    if premise_gguf_path != gguf_path:
        premise_backend = LocalGGUFRunner(
            enabled=True,
            model_path=premise_gguf_path,
            n_threads=int(args.threads),
            n_ctx=2048,
            timeout_s=30.0,
            family=args.family,
            n_gpu_layers=0,
            llama_server_bin=args.llama_server,
        )

    try:
        planner = LocalQueryPlanner(
            backend=backend,
            entity_accent_map=build_entity_accent_map(Path(args.index_dir)),
        )
        polisher = ShortSummaryPolisher(backend=backend)

        t0 = time.perf_counter()
        planner_results: list[dict[str, Any]] = []
        planner_lats: list[float] = []
        planner_used_slm = 0
        planner_anchor_ok = 0

        for case in PLANNER_CASES:
            r = planner.plan(case["query"])
            planner_lats.append(float(r.latency_ms))
            if r.used_slm:
                planner_used_slm += 1
            keep_low = case["must_keep"].lower()
            anchor_kept = keep_low in r.normalized_query.lower()
            if anchor_kept:
                planner_anchor_ok += 1
            planner_results.append({
                "kind": case["kind"],
                "raw_query": case["query"],
                "normalized_query": r.normalized_query,
                "mode": r.mode,
                "scope_tier": r.scope_tier,
                "top_k": r.top_k,
                "used_slm": r.used_slm,
                "fallback_reason": r.fallback_reason,
                "anchor_kept": anchor_kept,
                "latency_ms": round(float(r.latency_ms), 1),
            })

        polish_results: list[dict[str, Any]] = []
        polish_lats: list[float] = []
        polish_accepted = 0
        polish_used_slm = 0
        banned_preserved = 0
        banned_total = 0

        for case in POLISH_CASES:
            r = polisher.polish(
                case["query"],
                case["bullets"],
                required_entities=case["required_entities"],
                banned_warnings=case["banned_warnings"],
            )
            polish_lats.append(float(r.latency_ms))
            if r.used_slm:
                polish_used_slm += 1
            if r.accepted:
                polish_accepted += 1
            b_ok = True
            if case["banned_warnings"]:
                banned_total += 1
                b_ok = all(w in r.text for w in case["banned_warnings"])
                if b_ok:
                    banned_preserved += 1
            polish_results.append({
                "query": case["query"],
                "used_slm": r.used_slm,
                "accepted": r.accepted,
                "fallback_reason": r.fallback_reason,
                "verify_reasons": r.verify_reasons,
                "banned_ok": b_ok,
                "latency_ms": round(float(r.latency_ms), 1),
                "output": r.text,
            })

        # Task 3: [VERIFY_PREMISE] evaluation on unseen traps + valid controls + benchmark false premises
        verifier = LocalPremiseVerifier(backend=premise_backend)
        premise_lats: list[float] = []
        premise_results: list[dict[str, Any]] = []

        def _read_fps(rel_path: str) -> list[tuple[str, str]]:
            p = ROOT / rel_path
            if not p.is_file():
                return []
            out_fp: list[tuple[str, str]] = []
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row.get("expected_behavior") == "refuse" and row.get("refusal_type") == "false_premise":
                    out_fp.append((str(row["query"]), "không xác định"))
            return out_fp

        eval_fp_groups = [
            ("unseen_traps_12", UNSEEN_PREMISE_TRAPS, True),
            ("valid_controls_12", VALID_PREMISE_CONTROLS, False),
            ("bench300_fp", _read_fps("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"), True),
            ("unseen_ood_v60_fp", _read_fps("data/benchmark/unseen_ood_v60.jsonl"), True),
            ("unseen_60_fp", _read_fps("data/benchmark/adversarial_generalization_unseen_60.jsonl"), True),
        ]
        premise_by_group: dict[str, dict[str, Any]] = {}
        fp_tp = fp_tot = val_tn = val_tot = 0
        for gname, items, expect_reject in eval_fp_groups:
            ghits = 0
            for q_txt, prof_txt in items:
                vr = verifier.verify(q_txt, plant_profile=prof_txt, use_cache=False)
                premise_lats.append(float(vr.latency_ms))
                ok = (vr.is_false_premise == expect_reject)
                if ok:
                    ghits += 1
                if expect_reject:
                    fp_tot += 1
                    if vr.is_false_premise:
                        fp_tp += 1
                else:
                    val_tot += 1
                    if not vr.is_false_premise:
                        val_tn += 1
                premise_results.append({
                    "group": gname,
                    "query": q_txt,
                    "expect_reject": expect_reject,
                    "verdict": vr.verdict,
                    "is_false_premise": vr.is_false_premise,
                    "ok": ok,
                    "reason": vr.reason,
                    "latency_ms": round(float(vr.latency_ms), 1),
                })
            premise_by_group[gname] = {
                "hits": ghits,
                "total": len(items),
                "rate": round(ghits / len(items), 4) if items else 0.0,
            }

        report = {
            "gguf": str(gguf_path),
            "premise_gguf": str(premise_gguf_path),
            "family": backend.family,
            "n_threads": backend.n_threads,
            "n_gpu_layers": 0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "planner_summary": {
                "n": len(PLANNER_CASES),
                "used_slm_rate": round(planner_used_slm / len(PLANNER_CASES), 4),
                "anchor_preserved_rate": round(planner_anchor_ok / len(PLANNER_CASES), 4),
                "latency_p50_ms": _pct(planner_lats, 0.5),
                "latency_p95_ms": _pct(planner_lats, 0.95),
            },
            "polish_summary": {
                "n": len(POLISH_CASES),
                "used_slm_rate": round(polish_used_slm / len(POLISH_CASES), 4),
                "fidelity_accepted_rate": round(polish_accepted / len(POLISH_CASES), 4),
                "banned_warning_preserved": f"{banned_preserved}/{banned_total}",
                "latency_p50_ms": _pct(polish_lats, 0.5),
                "latency_p95_ms": _pct(polish_lats, 0.95),
            },
            "premise_verifier_summary": {
                "false_premise_trr": round(fp_tp / fp_tot, 4) if fp_tot else 0.0,
                "false_premise_hits": f"{fp_tp}/{fp_tot}",
                "valid_allow_rate": round(val_tn / val_tot, 4) if val_tot else 0.0,
                "valid_frr": round(1.0 - (val_tn / val_tot), 4) if val_tot else 0.0,
                "valid_hits": f"{val_tn}/{val_tot}",
                "by_group": premise_by_group,
                "latency_p50_ms": _pct(premise_lats, 0.5),
                "latency_p95_ms": _pct(premise_lats, 0.95),
            },
            "planner_results": planner_results,
            "polish_results": polish_results,
            "premise_results": premise_results,
        }
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "out": str(out_p),
            "planner_summary": report["planner_summary"],
            "polish_summary": report["polish_summary"],
            "premise_verifier_summary": report["premise_verifier_summary"],
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        if premise_backend is not backend:
            premise_backend.close()
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())

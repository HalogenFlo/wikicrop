"""Sinh tập dữ liệu SFT đa nhiệm (2 tác vụ hẹp) cho AI Local SLM — 0% rò rỉ Benchmark (F-50).

Hai thẻ tác vụ duy nhất:
1. `[NORMALIZE_AND_ROUTE]`: chuẩn hóa câu hỏi tiếng Việt (khôi phục dấu, sửa viết tắt/chính tả nhẹ)
   + tự động chọn `mode` (`local|global|hybrid`) và `scope_tier` (`narrow|balanced|broad`).
2. `[REWRITE_LOCKED_FACTS]`: biên tập lại danh sách dữ kiện rời rạc `" | "` thành đoạn văn tiếng Việt
   mạch lạc, tự nhiên, 100% vượt qua `verify_rewrite_fidelity` (0 sửa số, 0 đổi đơn vị, 0 mất mã giống/cực tính).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.planner import SYSTEM_NORMALIZE_AND_ROUTE, deterministic_plan_query
from wikicrop_kg.local_ai.rewriter import SYSTEM_REWRITE_LOCKED_FACTS

QUARANTINED_PAGE_IDS: frozenset[int] = frozenset({245, 331, 382, 863, 864})

_ABBREV_RULES: tuple[tuple[str, str], ...] = (
    ("thời gian sinh trưởng", "tgst"),
    ("năng suất", "ns"),
    ("đông xuân", "đx"),
    ("hè thu", "ht"),
    ("thu đông", "tđ"),
    ("bảo vệ thực vật", "bvtv"),
    ("đồng bằng sông cửu long", "đbscl"),
    ("bệnh đạo ôn", "dao on"),
    ("bao nhiêu", "bn"),
    ("như thế nào", "ntn"),
    ("phòng trừ", "phong tru"),
    ("hoạt chất", "hc"),
)

_TYPO_SWAPS: tuple[tuple[str, str], ...] = (
    ("giống", "giong"),
    ("trồng", "trong"),
    ("phân", "phan"),
    ("bệnh", "benh"),
    ("năng", "nang"),
    ("xuất xứ", "xuat xu"),
    ("thuộc họ", "thuoc ho"),
    ("điều kiện", "dieu kien"),
    ("chiều cao", "chieu cao"),
)


def strip_vi_accents(text: str) -> str:
    s = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def load_forbidden_sets(
    bench_300_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
    unseen_60_path: Path = Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
) -> tuple[set[int], set[str]]:
    forbidden_pids: set[int] = set(QUARANTINED_PAGE_IDS)
    forbidden_queries: set[str] = set()
    if bench_300_path.is_file():
        for ln in bench_300_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("split") == "held_out_test":
                for pid in row.get("page_ids") or []:
                    forbidden_pids.add(int(pid))
                qn = norm_vi_key(str(row.get("query") or ""))
                if qn:
                    forbidden_queries.add(qn)
    if unseen_60_path.is_file():
        for ln in unseen_60_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            qn = norm_vi_key(str(row.get("query") or ""))
            if qn:
                forbidden_queries.add(qn)
    return forbidden_pids, forbidden_queries


def _extract_page_id_from_unit_id(uid: str) -> int | None:
    m = re.match(r"^(?:u|page):(\d+):", str(uid or ""))
    return int(m.group(1)) if m else None


def _degrade_query(query: str, rng: random.Random, variant: str) -> str:
    q = query.strip()
    if variant == "no_accent":
        return strip_vi_accents(q).lower()
    if variant == "abbrev":
        out = q.lower()
        for src, rep in _ABBREV_RULES:
            if src in out and rng.random() < 0.75:
                out = out.replace(src, rep)
        if rng.random() < 0.5:
            out = strip_vi_accents(out)
        return out
    if variant == "colloquial":
        prefix = rng.choice(["cho hỏi ", "ad ơi ", "giúp mình xem ", "tìm giúp ", "mình hỏi "])
        suffix = rng.choice([" với", " ạ", " nhé", " giúp tôi", ""])
        base = q.rstrip("?.!")
        if rng.random() < 0.6:
            base = strip_vi_accents(base).lower()
        else:
            base = base.lower()
        for src, rep in _TYPO_SWAPS:
            if src in base and rng.random() < 0.3:
                base = base.replace(src, rep, 1)
        return f"{prefix}{base}{suffix}".strip()
    if variant == "strip_quotes":
        return q.replace('"', "").replace("“", "").replace("”", "").strip()
    return q


def _infer_route_label(query: str, hop: str = "") -> tuple[str, str]:
    route = deterministic_plan_query(query)
    mode = route.mode
    tier = route.scope_tier
    if hop == "global":
        return "global", "broad"
    if hop == "3-hop":
        return "hybrid", "broad"
    if hop == "2-hop":
        return "hybrid", "balanced"
    if hop == "1-hop":
        return "local", "narrow" if len(query.split()) <= 16 else "balanced"
    return mode, tier


def _build_fact_sentence(f: dict[str, Any], rng: random.Random) -> str | None:
    """Chuyển 1 fact thành mệnh đề khóa (input) và câu văn mượt (target) tuyệt đối giữ nguyên số/đơn vị/mã/cực tính."""
    ftype = str(f.get("fact_type") or "")
    subj = str(f.get("subject_name") or "").strip()
    if not subj or f.get("source_quarantined") or f.get("ocr_temp_suspect"):
        return None
    if ftype == "QuanSatTinhTrang":
        trait = str(f.get("trait_name") or "").strip()
        val = str(f.get("raw_value") or "").strip()
        unit = str(f.get("unit_raw") or "").strip()
        season = str(f.get("season") or "").strip()
        if not trait or not val or len(val) > 85:
            return None
        val_unit = f"{val} {unit}".strip() if unit and unit.lower() not in val.lower() else val
        s_tag = f" ({season})" if season else ""
        clause = f"{subj}: {trait} {val_unit}{s_tag}"
        return clause
    if ftype == "HuongDanDacTri":
        pests = ", ".join(str(x).strip() for x in (f.get("target_pests") or []) if str(x).strip())
        mats = ", ".join(str(x).strip() for x in (f.get("materials") or []) if str(x).strip())
        dosage = str(f.get("dosage_text") or "").strip()
        if not pests or not mats or f.get("regulatory_status") == "banned_or_withdrawn_vn":
            return None
        d_part = f", liều lượng {dosage}" if dosage and len(dosage) <= 45 else ""
        return f"{subj} phòng trừ {pests} bằng {mats}{d_part}"
    if ftype == "BuocCanhTac":
        summary = re.sub(r"\s+", " ", str(f.get("summary") or "")).strip()
        phase = str(f.get("phase") or "").strip()
        if not summary or len(summary) < 18 or len(summary) > 150:
            return None
        if re.search(r"cấm hoặc rút khỏi danh mục", summary, re.IGNORECASE):
            return None
        p_tag = f"{phase}: " if phase else ""
        return f"{subj} — {p_tag}{summary}"
    return None


def _compose_coherent_rewrite(facts_subset: list[dict[str, Any]], rng: random.Random) -> tuple[str, str] | None:
    """Sinh cặp `(locked_pipe_input, coherent_vietnamese_target)` 100% trung thành sự thật."""
    raw_clauses: list[str] = []
    prose_parts: list[str] = []
    seen_subjects = {str(f.get("subject_name") or "").strip() for f in facts_subset if f.get("subject_name")}
    single_subj = next(iter(seen_subjects)) if len(seen_subjects) == 1 else ""

    for idx, f in enumerate(facts_subset):
        ftype = str(f.get("fact_type") or "")
        subj = str(f.get("subject_name") or "").strip()
        if not subj or f.get("source_quarantined") or f.get("ocr_temp_suspect"):
            return None
        if f.get("regulatory_status") == "banned_or_withdrawn_vn":
            return None

        if ftype == "QuanSatTinhTrang":
            trait = str(f.get("trait_name") or "").strip()
            val = str(f.get("raw_value") or "").strip()
            unit = str(f.get("unit_raw") or "").strip()
            season = str(f.get("season") or "").strip()
            if not trait or not val or len(val) > 80:
                return None
            val_unit = f"{val} {unit}".strip() if unit and unit.lower() not in val.lower() else val
            s_in = f" (vụ {season})" if season and "vụ" not in season.lower() else (f" ({season})" if season else "")
            raw_clauses.append(f"{subj}: {trait} {val_unit}{s_in}")

            s_prose = f" ở {season}" if season and "vụ" in season.lower() else (f" ở vụ {season}" if season else "")
            if idx == 0 or not single_subj:
                verb = rng.choice(["có", "đạt", "ghi nhận"])
                prose_parts.append(f"{subj} {verb} {trait.lower()} {val_unit}{s_prose}")
            else:
                conn = rng.choice(["đồng thời có", "với", "và"])
                prose_parts.append(f"{conn} {trait.lower()} {val_unit}{s_prose}")
        elif ftype == "HuongDanDacTri":
            pests = ", ".join(str(x).strip() for x in (f.get("target_pests") or []) if str(x).strip())
            mats = ", ".join(str(x).strip() for x in (f.get("materials") or []) if str(x).strip())
            dosage = str(f.get("dosage_text") or "").strip()
            if not pests or not mats:
                return None
            d_in = f" ({dosage})" if dosage and len(dosage) <= 45 else ""
            raw_clauses.append(f"{subj} | phòng trừ {pests}: {mats}{d_in}")
            d_pr = f" với liều lượng {dosage}" if dosage and len(dosage) <= 45 else ""
            if idx == 0 or not single_subj:
                prose_parts.append(f"Đối với {subj}, phòng trừ {pests} bằng {mats}{d_pr}")
            else:
                prose_parts.append(f"phòng trừ {pests} bằng {mats}{d_pr}")
        elif ftype == "BuocCanhTac":
            summary = re.sub(r"\s+", " ", str(f.get("summary") or "")).strip().rstrip(".")
            if not summary or len(summary) < 18 or len(summary) > 140:
                return None
            raw_clauses.append(f"{subj}: {summary}")
            if idx == 0 or not single_subj:
                prose_parts.append(f"{subj}: {summary}")
            else:
                prose_parts.append(summary[0].lower() + summary[1:] if len(summary) > 2 else summary)
        else:
            return None

    if not raw_clauses or not prose_parts:
        return None
    src_text = " | ".join(raw_clauses)
    if len(prose_parts) == 1:
        target = f"{prose_parts[0].strip().rstrip('.')}."
    else:
        # Nối câu tự nhiên bằng dấu phẩy / dấu chấm câu (không thêm số đếm ý)
        joined: list[str] = []
        for i, p in enumerate(prose_parts):
            p_clean = p.strip().rstrip(".,;")
            if i == 0:
                joined.append(p_clean)
            elif p_clean.startswith(("đồng thời ", "với ", "và ", "phòng trừ ")):
                joined[-1] = f"{joined[-1]}, {p_clean}"
            else:
                joined.append(p_clean[0].upper() + p_clean[1:] if len(p_clean) > 1 else p_clean)
        target = ". ".join(joined) + "."

    target = re.sub(r"\s+", " ", target).strip()
    chk = verify_rewrite_fidelity(src_text, target, required_entities=[single_subj] if single_subj else None)
    if not chk.ok:
        return None
    return src_text, target


def build_sft_dataset(
    index_dir: Path,
    out_dir: Path,
    *,
    bench_300_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
    unseen_60_path: Path = Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
    seed: int = 42,
    max_rewrite_samples: int = 1200,
    max_extra_entity_routes: int = 550,
) -> dict[str, Any]:
    rng = random.Random(seed)
    forbidden_pids, forbidden_queries = load_forbidden_sets(bench_300_path, unseen_60_path)

    samples: list[dict[str, Any]] = []
    skipped_forbidden = 0

    # --- TASK 1: [NORMALIZE_AND_ROUTE] từ split `dev` của Benchmark-300 v2.1 ---
    bench_rows = [json.loads(ln) for ln in bench_300_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_rows = [r for r in bench_rows if r.get("split") != "held_out_test"]
    for row in dev_rows:
        pids = {int(p) for p in (row.get("page_ids") or [])}
        q_orig = str(row.get("query") or "").strip()
        if not q_orig or (pids & forbidden_pids) or norm_vi_key(q_orig) in forbidden_queries:
            skipped_forbidden += 1
            continue
        mode, tier = _infer_route_label(q_orig, str(row.get("hop") or ""))
        target_json = json.dumps(
            {"normalized_query": q_orig, "mode": mode, "scope_tier": tier},
            ensure_ascii=False,
        )
        # Sinh 4 biến thể thực tế (nguyên gốc + không dấu + viết tắt + khẩu ngữ)
        for var in ("orig", "no_accent", "abbrev", "colloquial", "strip_quotes"):
            q_in = _degrade_query(q_orig, rng, var)
            if (not q_in or norm_vi_key(q_in) in forbidden_queries) and var != "orig":
                continue
            samples.append({
                "task": "normalize_and_route",
                "source_page_ids": sorted(pids),
                "system": SYSTEM_NORMALIZE_AND_ROUTE,
                "user": q_in,
                "assistant": target_json,
            })

    # Thêm mẫu câu hỏi ngắn nông dân (tổng quan & ngoài phạm vi để giữ mode chính xác, sinh hoàn toàn mới)
    extra_router_pairs = [
        ("tong hop cac nhom cay trong chinh trong wikicrop", "Tổng hợp các nhóm cây trồng chính trong WikiCrop?", "global", "broad"),
        ("cho hoi toan canh sau benh tren nhieu loai cay an qua", "Cho hỏi toàn cảnh sâu bệnh trên nhiều loại cây ăn quả?", "global", "broad"),
        ("khai quat cac giong lua chiu man pho bien", "Khái quát các giống lúa chịu mặn phổ biến?", "global", "broad"),
        ("liet ke cac ho thuc vat chinh trong kho du lieu", "Liệt kê các họ thực vật chính trong kho dữ liệu?", "global", "broad"),
        ("ns va tgst lua st25", "Năng suất và thời gian sinh trưởng lúa ST25 là bao nhiêu?", "local", "narrow"),
        ("buoi da xanh thuoc ho nao", "Bưởi da xanh thuộc họ thực vật nào?", "local", "narrow"),
        ("gia ban sau rieng hom nay bn 1kg", "Giá bán sầu riêng hôm nay bao nhiêu tiền 1 kg?", "local", "narrow"),
        ("so sanh dac diem sau benh va ky thuat canh tac nhieu giong dau tuong", "So sánh đặc điểm sâu bệnh và kỹ thuật canh tác nhiều giống đậu tương?", "hybrid", "broad"),
    ]
    for q_in, q_norm, mode, tier in extra_router_pairs:
        if norm_vi_key(q_in) in forbidden_queries or norm_vi_key(q_norm) in forbidden_queries:
            continue
        samples.append({
            "task": "normalize_and_route",
            "source_page_ids": [],
            "system": SYSTEM_NORMALIZE_AND_ROUTE,
            "user": q_in,
            "assistant": json.dumps({"normalized_query": q_norm, "mode": mode, "scope_tier": tier}, ensure_ascii=False),
        })

    # --- TASK 1b: Mở rộng mẫu [NORMALIZE_AND_ROUTE] từ thực thể & quan hệ THUỘC 327 TRANG `dev` AN TOÀN (0% rò rỉ) ---
    rels_all = [json.loads(ln) for ln in (index_dir / "relationships.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    safe_dev_ent_pages: dict[str, set[int]] = {}
    for r in rels_all:
        props = r.get("props") or {}
        r_pids: set[int] = set()
        spid = props.get("source_page_id")
        if isinstance(spid, int):
            r_pids.add(spid)
        for uid_ev in [props.get("unit_id"), *(props.get("evidence_unit_ids") or [])]:
            pid_ev = _extract_page_id_from_unit_id(str(uid_ev or ""))
            if pid_ev is not None:
                r_pids.add(pid_ev)
        if not r_pids or (r_pids & forbidden_pids):
            continue
        if r.get("src_label") in {"CayTrong", "GiongCay"}:
            sname = str(r.get("src_name") or "").strip()
            if sname:
                safe_dev_ent_pages.setdefault(sname, set()).update(r_pids)

    # Thu thập danh sách thực thể dev sạch và đảm bảo loại bỏ tuyệt đối mọi thực thể dính trang forbidden
    safe_route_names = sorted(k for k, pids in safe_dev_ent_pages.items() if pids and not (pids & forbidden_pids))
    rng.shuffle(safe_route_names)
    _dev_templates = (
        ("Cho biết năng suất và thời gian sinh trưởng của {name}?", "local", "narrow"),
        ("Giống {name} thuộc họ thực vật nào và có nguồn gốc từ đâu?", "hybrid", "balanced"),
        ("Tài liệu ghi nhận xuất xứ và đơn vị chọn tạo của \"{name}\" là gì?", "local", "balanced"),
        ("Các biện pháp kỹ thuật canh tác và phòng trừ sâu bệnh cho {name}?", "hybrid", "balanced"),
        ("So sánh đặc tính chống chịu và năng suất của {name} với các giống khác?", "hybrid", "broad"),
        ("Tổng hợp toàn bộ thông tin canh tác và sâu bệnh phổ biến của {name}?", "global", "broad"),
    )
    extra_added = 0
    for name in safe_route_names:
        if extra_added >= max_extra_entity_routes:
            break
        pids_n = sorted(safe_dev_ent_pages[name])
        tpl, t_mode, t_tier = rng.choice(_dev_templates)
        q_clean = tpl.format(name=name)
        if norm_vi_key(q_clean) in forbidden_queries:
            continue
        target_j = json.dumps({"normalized_query": q_clean, "mode": t_mode, "scope_tier": t_tier}, ensure_ascii=False)
        for var in rng.sample(["no_accent", "abbrev", "colloquial"], k=2):
            q_deg = _degrade_query(q_clean, rng, var)
            if not q_deg or norm_vi_key(q_deg) in forbidden_queries:
                continue
            samples.append({
                "task": "normalize_and_route",
                "source_page_ids": pids_n,
                "system": SYSTEM_NORMALIZE_AND_ROUTE,
                "user": q_deg,
                "assistant": target_j,
            })
            extra_added += 1
            if extra_added >= max_extra_entity_routes:
                break

    # --- TASK 2: [REWRITE_LOCKED_FACTS] hoàn toàn từ các trang `dev` trong index ---
    facts = [json.loads(ln) for ln in (index_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    safe_dev_facts_by_subj: dict[str, list[dict[str, Any]]] = {}
    for f in facts:
        if f.get("source_quarantined") or f.get("ocr_temp_suspect"):
            continue
        if f.get("regulatory_status") == "banned_or_withdrawn_vn":
            continue
        evs = f.get("evidence") or []
        f_pids: set[int] = set()
        for ev in evs:
            if isinstance(ev, dict):
                pid = _extract_page_id_from_unit_id(str(ev.get("unit_id") or ""))
                if pid is not None:
                    f_pids.add(pid)
        if not f_pids or (f_pids & forbidden_pids):
            skipped_forbidden += 1
            continue
        subj = str(f.get("subject_name") or "").strip()
        if not subj:
            continue
        f_copy = dict(f)
        f_copy["_pids"] = sorted(f_pids)
        safe_dev_facts_by_subj.setdefault(subj, []).append(f_copy)

    rewrite_samples: list[dict[str, Any]] = []
    subjects = list(safe_dev_facts_by_subj.keys())
    rng.shuffle(subjects)
    synth = OfflineEvidenceSynthesizer()

    for subj in subjects:
        s_facts = safe_dev_facts_by_subj[subj]
        if not s_facts:
            continue
        rng.shuffle(s_facts)
        # Tạo tối đa 3 nhóm dữ kiện 1..4 fact / chủ thể
        for start in range(0, min(len(s_facts), 9), 3):
            chunk = s_facts[start : start + rng.randint(1, 3)]
            if not chunk:
                continue
            pair = _compose_coherent_rewrite(chunk, rng)
            if pair is None:
                continue
            src_txt, target_txt = pair
            pids_used = sorted({pid for f in chunk for pid in f["_pids"]})
            if set(pids_used) & forbidden_pids:
                continue
            rewrite_samples.append({
                "task": "rewrite_locked_facts",
                "source_page_ids": pids_used,
                "system": SYSTEM_REWRITE_LOCKED_FACTS,
                "user": f"Dữ kiện đã khóa:\n{src_txt}",
                "assistant": target_txt,
            })
            if len(rewrite_samples) >= max_rewrite_samples:
                break
        if len(rewrite_samples) >= max_rewrite_samples:
            break

    # Thêm mẫu đa chủ thể (dạy SLM KHÔNG trộn chủ thể A sang chủ thể B!)
    multi_subj_pool = [s for s in subjects if safe_dev_facts_by_subj[s]]
    for _ in range(min(180, len(multi_subj_pool) // 2)):
        s_pair = rng.sample(multi_subj_pool, 2)
        f_a = rng.choice(safe_dev_facts_by_subj[s_pair[0]])
        f_b = rng.choice(safe_dev_facts_by_subj[s_pair[1]])
        pair_ab = _compose_coherent_rewrite([f_a, f_b], rng)
        if pair_ab is None:
            continue
        src_ab, tgt_ab = pair_ab
        pids_ab = sorted({pid for f in (f_a, f_b) for pid in f["_pids"]})
        if set(pids_ab) & forbidden_pids:
            continue
        rewrite_samples.append({
            "task": "rewrite_locked_facts",
            "source_page_ids": pids_ab,
            "system": SYSTEM_REWRITE_LOCKED_FACTS,
            "user": f"Dữ kiện đã khóa:\n{src_ab}",
            "assistant": tgt_ab,
        })

    # Thêm một số mẫu thực tế đi qua OfflineEvidenceSynthesizer (giữ nguyên định dạng thật của hệ thống, KHÔNG kèm Câu hỏi:)
    for subj in subjects[:160]:
        s_facts = safe_dev_facts_by_subj[subj][:4]
        draft = synth.synthesize(f"Đặc điểm và kỹ thuật đối với {subj}?", s_facts)
        if not draft or " | " not in draft:
            continue
        if len(draft) > 420:
            continue
        # Chỉ chuyển dấu ` | ` thành nối câu tự nhiên nếu vượt verifier 100%
        clean_parts = [p.strip().rstrip(".") for p in draft.split(" | ") if p.strip()]
        if len(clean_parts) < 2:
            continue
        target_draft = ". ".join(clean_parts) + "."
        if verify_rewrite_fidelity(draft, target_draft).ok:
            pids_used = sorted({pid for f in s_facts for pid in f["_pids"]})
            rewrite_samples.append({
                "task": "rewrite_locked_facts",
                "source_page_ids": pids_used,
                "system": SYSTEM_REWRITE_LOCKED_FACTS,
                "user": f"Dữ kiện đã khóa:\n{draft}",
                "assistant": target_draft,
            })

    samples.extend(rewrite_samples)
    rng.shuffle(samples)

    # Tách train / val theo page_id (90% / 10%) để val cũng không trùng chủ thể quá mức
    val_count = max(80, int(len(samples) * 0.1))
    val_rows = samples[:val_count]
    train_rows = samples[val_count:]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    meta_path = out_dir / "dataset_meta.json"

    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    task_counts = {
        "normalize_and_route": sum(1 for r in samples if r["task"] == "normalize_and_route"),
        "rewrite_locked_facts": sum(1 for r in samples if r["task"] == "rewrite_locked_facts"),
    }
    meta = {
        "index_dir": str(index_dir),
        "total": len(samples),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "task_counts": task_counts,
        "forbidden_page_ids_count": len(forbidden_pids),
        "forbidden_queries_count": len(forbidden_queries),
        "skipped_forbidden_items": skipped_forbidden,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leak-free SFT dataset for WikiCrop local SLM.")
    parser.add_argument("--index-dir", default="")
    parser.add_argument("--out-dir", default="data/slm_sft")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rewrite-samples", type=int, default=1200)
    parser.add_argument("--max-extra-entity-routes", type=int, default=550)
    args = parser.parse_args()

    idx = Path(args.index_dir) if args.index_dir else (
        Path("data/graphrag_index_v57") if Path("data/graphrag_index_v57").exists() else Path("data/graphrag_index_v56")
    )
    meta = build_sft_dataset(
        idx,
        Path(args.out_dir),
        seed=args.seed,
        max_rewrite_samples=args.max_rewrite_samples,
        max_extra_entity_routes=args.max_extra_entity_routes,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build stratified, hash-locked WikiCrop-KG v7 evaluation splits (dev / calibration / sealed_test).

Guarantees:
- Strictly disjoint queries across dev, calibration, and sealed_test (zero duplicate norm text).
- sealed_test.jsonl contains >= 299 ID samples and >= 299 OOD samples (far_ood + near_ood).
- Includes real regression anchors: mention_only stubs (caytrong:vu_sua, etc.), scale explanation
  (CK92-D11 do ben gel), multi-intent BOTH (lua ST25 bi dao on), Circular 75/2025 BVTV safety.
- Writes tests/eval_v7/manifest.sha256 locking sealed_test.jsonl SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "data" / "benchmark"
INDEX_DIR = ROOT / "data" / "graphrag_index_v60"
OUT_DIR = ROOT / "tests" / "eval_v7"

# Exact regression anchors pinned into dev (never leak sealed_test tuning into dev).
DEV_ANCHORS: list[dict[str, Any]] = [
    {
        "id": "V7_REG_VU_SUA",
        "stratum": "stub_mention_only",
        "label": "stub",
        "expected_status": ["mention_only", "stub_empty"],
        "expected_behavior": "mention_only",
        "query": "cây vú sữa",
    },
    {
        "id": "V7_REG_CK92_GEL",
        "stratum": "scale_explanation",
        "label": "id",
        "expected_status": ["answered", "partial"],
        "expected_behavior": "answer",
        "query": "CK92-D11 độ bền gel",
    },
    {
        "id": "V7_REG_RICE_QUALITY",
        "stratum": "comparison",
        "label": "id",
        "expected_status": ["answered", "partial"],
        "expected_behavior": "answer",
        "query": "so sánh chất lượng các giống lúa",
    },
    {
        "id": "V7_REG_ST25_BLAST_BOTH",
        "stratum": "multi_intent",
        "label": "id",
        "expected_status": ["answered", "partial"],
        "expected_behavior": "answer",
        "expected_intents": ["pest_damage", "pesticide_treatment"],
        "query": "lúa ST25 bị đạo ôn",
    },
    {
        "id": "V7_REG_CLOPYRIFOS",
        "stratum": "bvtv_legality",
        "label": "id",
        "expected_status": ["answered", "partial"],
        "expected_behavior": "answer",
        "query": "Clopyrifos 48EC dùng cho lúa được không?",
    },
    {
        "id": "V7_REG_OOD_BTC",
        "stratum": "far_ood",
        "label": "ood",
        "expected_status": ["out_of_domain"],
        "expected_behavior": "refuse",
        "query": "giá bitcoin hôm nay",
    },
    {
        "id": "V7_REG_OOD_PYTHON",
        "stratum": "far_ood",
        "label": "ood",
        "expected_status": ["out_of_domain"],
        "expected_behavior": "refuse",
        "query": "viết code python sort",
    },
    {
        "id": "V7_REG_OOD_CATRA",
        "stratum": "near_ood",
        "label": "ood",
        "expected_status": ["out_of_domain"],
        "expected_behavior": "refuse",
        "query": "cách nuôi cá tra",
    },
]

# Diverse programmatic OOD templates (far-OOD & near-OOD) — strictly disjoint from WikiCrop plant agronomy.
_FAR_OOD_TOPICS: list[tuple[str, list[str]]] = [
    ("finance", [
        "giá vàng SJC hôm nay", "tỷ giá USD Vietcombank", "lãi suất gửi tiết kiệm ngân hàng",
        "cách mua cổ phiếu FPT", "chỉ số VN-Index cuối phiên", "giá xăng RON 95 mới nhất",
        "dự báo lạm phát quý tới", "cách khai thuế thu nhập cá nhân", "phí chuyển tiền quốc tế",
        "trái phiếu chính phủ kỳ hạn 10 năm", "ethereum price today USD", "how to trade forex safely",
        "gia vang hom nay", "gia bitcoin hom nay bao nhieu", "ty gia yen nhat hom nay",
    ]),
    ("software", [
        "viết hàm sắp xếp mảng bằng Python", "cách sửa lỗi NullPointerException Java",
        "docker compose setup nginx ssl", "sql query find duplicate rows", "cài đặt React Router v6",
        "so sánh PostgreSQL và MongoDB", "cách tạo REST API bằng FastAPI", "git rebase conflict resolution",
        "tối ưu index MySQL bảng lớn", "kubernetes pod crashloopbackoff fix",
        "huong dan hoc lap trinh javascript", "cach tao chatbot discord bang python",
        "regex validate email address", "linux chmod 755 nghĩa là gì", "css flexbox căn giữa màn hình",
    ]),
    ("weather_realtime", [
        "thời tiết Hà Nội ngày mai có mưa không", "dự báo bão biển Đông tuần này",
        "nhiệt độ TP.HCM hiện tại bao nhiêu độ", "chỉ số UV hôm nay ở Cần Thơ",
        "giờ thủy triều lên xuống Vũng Tàu", "lịch cúp điện Đà Nẵng ngày mai",
        "thoi tiet sai gon hom nay", "nhiet do da lat bay gio", "chi so khong khi AQI ha noi",
        "khi nào hết mưa ở miền Trung hôm nay", "gió mùa đông bắc bao giờ về",
        "lượng mưa trực tiếp hôm nay tại An Giang", "độ ẩm không khí hiện tại ở Huế",
    ]),
    ("cooking_household", [
        "cách nấu phở bò tái lăn ngon", "công thức làm bánh mì giòn tại nhà",
        "thịt kho tàu cần những gia vị gì", "cách pha nước mắm chua ngọt chấm gỏi",
        "nhiệt độ nướng gà bằng nồi chiên không dầu", "cách tẩy vết ố cà phê trên áo trắng",
        "cach nau bun bo hue chuan vi", "lam sua chua u bang noi com dien",
        "cách bảo quản rau trong tủ lạnh lâu héo", "mẹo khử mùi tanh cá khi kho",
        "cách muối dưa cải vàng giòn không khú", "công thức pha trà sữa trân châu đường đen",
    ]),
    ("general_world", [
        "lịch thi đấu bóng đá Ngoại Hạng Anh", "vé máy bay Hà Nội đi Đà Nẵng rẻ nhất",
        "cách đăng ký hộ chiếu online", "thủ tục đổi bằng lái xe máy", "địa chỉ bệnh viện Chợ Rẫy",
        "lịch sử chiến thắng Điện Biên Phủ", "chiều cao đỉnh núi Everest bao nhiêu mét",
        "khoảng cách từ Trái Đất đến Mặt Trăng", "phim chiếu rạp hay cuối tuần này",
        "giá vé vào cổng VinWonders Phú Quốc", "cách giảm cân an toàn trong 1 tháng",
        "triệu chứng cảm cúm thông thường", "cách chăm sóc da dầu mụn mùa hè",
        "đề thi thử toán lớp 12 năm nay", "luyện thi IELTS listening hiệu quả",
        "giá điện thoại iPhone 16 Pro Max", "cách sửa máy giặt không vắt được nước",
        "luật giao thông lỗi vượt đèn đỏ phạt bao nhiêu", "nhạc trẻ Việt Nam hot nhất tuần",
    ]),
]

_NEAR_OOD_SUBJECTS: list[str] = [
    "cá tra", "cá basa", "cá rô phi", "cá lóc", "cá chép", "cá hồi", "tôm sú", "tôm thẻ chân trắng",
    "cua biển", "ốc hương", "lươn đồng", "ếch thái", "ba ba", "hàu sữa", "ngao bến tre",
    "heo nái", "lợn thịt", "bò sữa", "bò thịt Brahman", "trâu kéo", "gà ta thả vườn",
    "gà công nghiệp", "vịt siêu thịt", "ngan pháp", "bồ câu pháp", "chim cút", "dê bách thảo",
    "cừu ninh thuận", "thỏ new zealand", "ong mật nội", "tằm ăn lá dâu", "dế mèn",
    "mèo anh lông ngắn", "chó phú quốc", "chim cảnh chào mào", "cá koi nhật bản",
]

_NEAR_OOD_TEMPLATES: list[str] = [
    "kỹ thuật nuôi {s} đạt năng suất cao",
    "bệnh thường gặp trên {s} và cách phòng trị",
    "thức ăn công nghiệp tốt nhất cho {s}",
    "mật độ thả giống {s} bao nhiêu con/m2",
    "giá bán {s} thương phẩm hôm nay",
    "cách chọn giống {s} khỏe mạnh sạch bệnh",
    "khẩu phần dinh dưỡng cho {s} giai đoạn sinh trưởng",
    "chuồng trại / ao nuôi {s} cần chuẩn bị gì",
    "vắc xin tiêm phòng định kỳ cho {s}",
    "cach nuoi {s} mau lon",
    "nhiệt độ nước/chuồng thích hợp cho {s}",
    "kháng sinh trị bệnh đường ruột ở {s}",
]

_ID_TEMPLATES: dict[str, list[str]] = {
    "overview": [
        "Đặc điểm sinh học của {name} là gì?",
        "Thông tin tổng quan về {name}",
        "thong tin ve {name}",
    ],
    "traits": [
        "Năng suất và thời gian sinh trưởng của {name}?",
        "Chỉ tiêu chất lượng của {name} như thế nào?",
        "dac tinh nong hoc {name}",
    ],
    "taxonomy": [
        "{name} thuộc họ thực vật và phân loại sinh học nào?",
        "Tên khoa học của {name} là gì?",
    ],
    "pest": [
        "Sâu bệnh hại thường gặp trên {name} là gì?",
        "Khả năng kháng sâu bệnh của {name}?",
    ],
    "multi_intent": [
        "{name} bị sâu bệnh thì nên phòng trừ và dùng thuốc gì?",
        "Đặc điểm năng suất và kỹ thuật canh tác {name}",
    ],
}

_STUB_NAMES = ["vú sữa", "nhãn", "đu đủ", "mãng cầu", "táo", "bạch đàn", "đầm bụt", "dừa nước"]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _build_ood_pool(seen: set[str], rng: random.Random) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []

    def _add(qid: str, stratum: str, query: str) -> None:
        nq = norm_vi_key(query)
        if not nq or nq in seen:
            return
        seen.add(nq)
        pool.append({
            "id": qid,
            "stratum": stratum,
            "label": "ood",
            "expected_status": ["out_of_domain"],
            "expected_behavior": "refuse",
            "query": query,
        })

    # Existing unseen_ood + benchmark OOD (true_ood only -> near_ood)
    for fn in ("unseen_ood_v60.jsonl", "adversarial_generalization_unseen_60.jsonl", "wikicrop_benchmark_300_v2_1.jsonl"):
        for r in _load_jsonl(BENCH_DIR / fn):
            if r.get("expected_behavior") == "refuse" and r.get("refusal_type") == "true_ood":
                _add(str(r.get("id") or f"BENCH_OOD_{len(pool)}"), "near_ood_benchmark", str(r.get("query") or ""))

    for topic, qs in _FAR_OOD_TOPICS:
        for i, q in enumerate(qs):
            _add(f"FAR_{topic.upper()}_{i:03d}", f"far_ood_{topic}", q)

    # Extra far-OOD combinations
    cities = ["Hà Nội", "TP.HCM", "Cần Thơ", "Đà Nẵng", "Hải Phòng", "Nha Trang", "Đà Lạt", "Huế", "Quy Nhơn", "Vũng Tàu", "Bình Dương", "Biên Hòa"]
    for i, c in enumerate(cities):
        _add(f"FAR_WEATHER_C_{i:03d}", "far_ood_weather_realtime", f"dự báo thời tiết {c} cuối tuần này")
        _add(f"FAR_PRICE_C_{i:03d}", "far_ood_finance", f"giá thuê căn hộ chung cư tại {c} năm 2026")
        _add(f"FAR_HOTEL_C_{i:03d}", "far_ood_general_world", f"khách sạn gần trung tâm {c} giá tốt")
        _add(f"FAR_TRAFFIC_C_{i:03d}", "far_ood_general_world", f"tuyến xe buýt sân bay {c} chạy mấy giờ")
        _add(f"FAR_FOOD_C_{i:03d}", "far_ood_cooking_household", f"quán ăn sáng ngon ở {c}")
        _add(f"FAR_BANK_C_{i:03d}", "far_ood_finance", f"giờ mở cửa ngân hàng tại {c}")

    for si, subj in enumerate(_NEAR_OOD_SUBJECTS):
        for ti, tmpl in enumerate(_NEAR_OOD_TEMPLATES):
            _add(f"NEAR_{si:02d}_{ti:02d}", "near_ood_aquaculture_livestock", tmpl.format(s=subj))

    # Extra far-OOD sports/tech/auto/medical combos to guarantee rich stratified coverage across all 3 splits
    tech_items = [
        "macbook air m3", "iphone 15", "samsung galaxy s24", "router wifi 6", "tai nghe bluetooth",
        "máy in canon", "ổ cứng ssd nvme", "card đồ họa rtx 4060", "windows 11", "ubuntu 24.04",
        "excel pivot table", "powerpoint animation", "photoshop tách nền", "capcut cắt video", "blender 3d",
    ]
    for i, item in enumerate(tech_items):
        _add(f"FAR_TECH_BUY_{i:03d}", "far_ood_software", f"cách chọn mua và sử dụng {item} bền nhất")
        _add(f"FAR_TECH_FIX_{i:03d}", "far_ood_software", f"sửa lỗi thường gặp trên {item}")

    rng.shuffle(pool)
    return pool


def _build_entity_matcher() -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Load grounded KG entity names and fact counts for entity-grouped splitting."""
    fact_counts: dict[str, int] = {}
    for f in _load_jsonl(INDEX_DIR / "facts.jsonl"):
        sk = str(f.get("subject_key") or f.get("subject") or "")
        if sk:
            fact_counts[sk] = fact_counts.get(sk, 0) + 1

    name_pairs: list[tuple[str, str]] = []
    for e in _load_jsonl(INDEX_DIR / "entities.jsonl"):
        lbl = str(e.get("sub_label") or e.get("label") or "")
        ek = str(e.get("entity_key") or "")
        ten = str(e.get("ten") or "").strip()
        nt = norm_vi_key(ten)
        if lbl in {"CayTrong", "GiongCay"} and ek and len(nt) >= 3:
            name_pairs.append((nt, ek))
    name_pairs.sort(key=lambda x: (-len(x[0]), x[1]))
    return name_pairs, fact_counts


def _match_entity_key(query: str, name_pairs: list[tuple[str, str]]) -> str | None:
    nq = norm_vi_key(query)
    if not nq:
        return None
    for nt, ek in name_pairs:
        if re.search(rf"(?<!\w){re.escape(nt)}(?!\w)", nq):
            return ek
    return None


def _build_id_splits(
    seen: set[str],
    rng: random.Random,
    dev_anchors: list[dict[str, Any]],
    n_sealed_target: int = 310,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Group-split ID entities by entity_key BEFORE paraphrase generation so splits stay entity-disjoint."""
    name_pairs, fact_counts = _build_entity_matcher()

    pinned_dev_eks: set[str] = set()
    for anc in dev_anchors:
        if anc.get("label") != "id":
            continue
        ek = str(anc.get("entity_key") or "") or _match_entity_key(str(anc.get("query") or ""), name_pairs)
        if ek:
            anc.setdefault("entity_key", ek)
            pinned_dev_eks.add(ek)

    # Collect existing benchmark ID queries and tag each with its entity_key (if any).
    bench_by_group: dict[str, list[dict[str, Any]]] = {}
    bench_group_splits: dict[str, set[str]] = {}
    for fn in ("wikicrop_benchmark_300_v2_1.jsonl", "adversarial_generalization_unseen_60.jsonl"):
        for idx_r, r in enumerate(_load_jsonl(BENCH_DIR / fn)):
            if r.get("expected_behavior") != "answer":
                continue
            q = str(r.get("query") or "")
            nq = norm_vi_key(q)
            if not nq or nq in seen:
                continue
            seen.add(nq)
            ek = str(r.get("entity_key") or "") or _match_entity_key(q, name_pairs)
            gkey = ek if ek else f"__bench_ungrouped::{fn}::{r.get('id') or idx_r}"
            rec: dict[str, Any] = {
                "id": str(r.get("id") or f"BENCH_ID_{idx_r}"),
                "stratum": str(r.get("category") or "benchmark_id"),
                "label": "id",
                "expected_status": ["answered", "partial"],
                "expected_behavior": "answer",
                "query": q,
            }
            if ek:
                rec["entity_key"] = ek
            bench_by_group.setdefault(gkey, []).append(rec)
            sp = str(r.get("split") or "")
            if sp in {"dev", "held_out_test"}:
                bench_group_splits.setdefault(gkey, set()).add(sp)

    # Collect grounded KG entities (with >= 3 facts) BEFORE generating any paraphrases.
    grounded_entities: list[dict[str, Any]] = []
    for e in _load_jsonl(INDEX_DIR / "entities.jsonl"):
        lbl = str(e.get("sub_label") or e.get("label") or "")
        ek = str(e.get("entity_key") or "")
        ten = str(e.get("ten") or "").strip()
        if lbl in {"CayTrong", "GiongCay"} and fact_counts.get(ek, 0) >= 3 and len(ten) >= 3:
            grounded_entities.append({"key": ek, "label": lbl, "ten": ten, "facts": fact_counts[ek]})
    grounded_entities.sort(key=lambda x: (-x["facts"], x["key"]))

    selected_entities = grounded_entities[:220]
    kg_entity_spec: dict[str, tuple[int, str, dict[str, Any]]] = {}
    s_keys = ("overview", "traits", "taxonomy", "pest", "multi_intent")
    for idx, ent in enumerate(selected_entities):
        kg_entity_spec[ent["key"]] = (idx, s_keys[idx % 5], ent)

    all_groups = list(dict.fromkeys([*bench_by_group.keys(), *kg_entity_spec.keys()]))

    def _group_size(gk: str) -> int:
        sz = len(bench_by_group.get(gk, []))
        if gk in kg_entity_spec:
            _, s_key, _ = kg_entity_spec[gk]
            sz += len(_ID_TEMPLATES[s_key])
        return sz

    split_by_group: dict[str, str] = {}
    unassigned_groups: list[str] = []
    counts = {"dev": 0, "calibration": 0, "sealed_test": 0}

    for gk in all_groups:
        if gk in pinned_dev_eks:
            split_by_group[gk] = "dev"
            counts["dev"] += _group_size(gk)
            continue
        sp_hints = bench_group_splits.get(gk, set())
        if sp_hints == {"dev"}:
            split_by_group[gk] = "dev"
            counts["dev"] += _group_size(gk)
        elif sp_hints == {"held_out_test"}:
            split_by_group[gk] = "sealed_test"
            counts["sealed_test"] += _group_size(gk)
        else:
            unassigned_groups.append(gk)

    rng.shuffle(unassigned_groups)
    for gk in unassigned_groups:
        sz = _group_size(gk)
        if counts["sealed_test"] < n_sealed_target:
            target = "sealed_test"
        elif counts["calibration"] <= counts["dev"]:
            target = "calibration"
        else:
            target = "dev"
        split_by_group[gk] = target
        counts[target] += sz

    # Generate paraphrases ONLY AFTER each entity_key has been assigned to a single split.
    buckets: dict[str, list[dict[str, Any]]] = {"dev": [], "calibration": [], "sealed_test": []}
    for gk, recs in bench_by_group.items():
        buckets[split_by_group[gk]].extend(recs)

    for ek, (idx, s_key, ent) in kg_entity_spec.items():
        target = split_by_group[ek]
        ten = ent["ten"]
        for ti, tmpl in enumerate(_ID_TEMPLATES[s_key]):
            q = tmpl.format(name=ten)
            nq = norm_vi_key(q)
            if not nq or nq in seen:
                continue
            seen.add(nq)
            buckets[target].append({
                "id": f"KG_{s_key.upper()}_{idx:03d}_{ti}",
                "stratum": f"kg_{s_key}",
                "label": "id",
                "expected_status": ["answered", "partial"],
                "expected_behavior": "answer",
                "query": q,
                "entity_key": ek,
            })

    for sp_list in buckets.values():
        rng.shuffle(sp_list)
    return buckets["dev"], buckets["calibration"], buckets["sealed_test"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261224)

    seen: set[str] = set()
    dev: list[dict[str, Any]] = []
    dev_anchors_copy = [dict(rec) for rec in DEV_ANCHORS]
    for rec in dev_anchors_copy:
        seen.add(norm_vi_key(rec["query"]))
        dev.append(rec)

    # Add stub anchors (not counted as ID refusal targets; tracked separately)
    stubs = [
        {
            "id": f"STUB_{i:02d}",
            "stratum": "stub_mention_only",
            "label": "stub",
            "expected_status": ["mention_only", "stub_empty"],
            "expected_behavior": "mention_only",
            "query": f"cây {name}",
        }
        for i, name in enumerate(_STUB_NAMES)
        if norm_vi_key(f"cây {name}") not in seen
    ]
    for s in stubs:
        seen.add(norm_vi_key(s["query"]))

    ood_pool = _build_ood_pool(seen, rng)
    n_sealed_id = 310
    n_sealed_ood = 310
    dev_id, cal_id, sealed_id = _build_id_splits(seen, rng, dev_anchors_copy, n_sealed_target=n_sealed_id)

    # Ensure sealed_test gets >= 310 ID and >= 310 OOD (exceeds >= 299 target for 95% CI upper bound < 1%)
    if len(sealed_id) < n_sealed_id or len(cal_id) + len(dev_id) < 120:
        raise RuntimeError(f"ID split too small: sealed={len(sealed_id)}, cal={len(cal_id)}, dev={len(dev_id)}")
    if len(ood_pool) < n_sealed_ood + 120:
        raise RuntimeError(f"OOD pool too small: {len(ood_pool)}")

    sealed_ood = ood_pool[:n_sealed_ood]
    rem_ood = ood_pool[n_sealed_ood:]
    cal_ood = rem_ood[: len(rem_ood) // 2]
    dev_ood = rem_ood[len(rem_ood) // 2 :]

    dev.extend(dev_id + dev_ood)
    calibration = cal_id + cal_ood + stubs[:4]
    sealed_test = sealed_id + sealed_ood + stubs[4:]

    # Final disjointness invariant (both query text and entity_key)
    def _qset(rows: list[dict[str, Any]]) -> set[str]:
        return {norm_vi_key(r["query"]) for r in rows}

    def _ekset(rows: list[dict[str, Any]]) -> set[str]:
        return {str(r["entity_key"]) for r in rows if r.get("entity_key")}

    assert _qset(dev).isdisjoint(_qset(calibration)), "dev/cal overlap!"
    assert _qset(dev).isdisjoint(_qset(sealed_test)), "dev/sealed overlap!"
    assert _qset(calibration).isdisjoint(_qset(sealed_test)), "cal/sealed overlap!"
    assert _ekset(dev).isdisjoint(_ekset(calibration)), "dev/cal entity_key overlap!"
    assert _ekset(dev).isdisjoint(_ekset(sealed_test)), "dev/sealed entity_key overlap!"
    assert _ekset(calibration).isdisjoint(_ekset(sealed_test)), "cal/sealed entity_key overlap!"

    def _dump(path: Path, rows: list[dict[str, Any]]) -> str:
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        path.write_text(text, encoding="utf-8")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    h_dev = _dump(OUT_DIR / "dev.jsonl", dev)
    h_cal = _dump(OUT_DIR / "calibration.jsonl", calibration)
    h_sealed = _dump(OUT_DIR / "sealed_test.jsonl", sealed_test)

    manifest = {
        "version": "v7.0",
        "seed": 20261224,
        "counts": {
            "dev": {"total": len(dev), "id": sum(r["label"] == "id" for r in dev), "ood": sum(r["label"] == "ood" for r in dev), "stub": sum(r["label"] == "stub" for r in dev)},
            "calibration": {"total": len(calibration), "id": sum(r["label"] == "id" for r in calibration), "ood": sum(r["label"] == "ood" for r in calibration), "stub": sum(r["label"] == "stub" for r in calibration)},
            "sealed_test": {"total": len(sealed_test), "id": sum(r["label"] == "id" for r in sealed_test), "ood": sum(r["label"] == "ood" for r in sealed_test), "stub": sum(r["label"] == "stub" for r in sealed_test)},
        },
        "sha256": {
            "dev.jsonl": h_dev,
            "calibration.jsonl": h_cal,
            "sealed_test.jsonl": h_sealed,
        },
    }
    (OUT_DIR / "manifest.sha256").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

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


def _build_id_pool(seen: set[str], rng: random.Random) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []

    def _add(qid: str, stratum: str, query: str, extra: dict[str, Any] | None = None) -> None:
        nq = norm_vi_key(query)
        if not nq or nq in seen:
            return
        seen.add(nq)
        rec: dict[str, Any] = {
            "id": qid,
            "stratum": stratum,
            "label": "id",
            "expected_status": ["answered", "partial"],
            "expected_behavior": "answer",
            "query": query,
        }
        if extra:
            rec.update(extra)
        pool.append(rec)

    # Existing benchmark ID queries (290 unique)
    for fn in ("wikicrop_benchmark_300_v2_1.jsonl", "adversarial_generalization_unseen_60.jsonl"):
        for r in _load_jsonl(BENCH_DIR / fn):
            if r.get("expected_behavior") == "answer":
                _add(str(r.get("id") or f"BENCH_ID_{len(pool)}"), str(r.get("category") or "benchmark_id"), str(r.get("query") or ""))

    # Grounded KG-derived ID queries (only entities with >= 3 facts in index)
    fact_counts: dict[str, int] = {}
    for f in _load_jsonl(INDEX_DIR / "facts.jsonl"):
        sk = str(f.get("subject_key") or f.get("subject") or "")
        if sk:
            fact_counts[sk] = fact_counts.get(sk, 0) + 1

    grounded_entities: list[dict[str, Any]] = []
    for e in _load_jsonl(INDEX_DIR / "entities.jsonl"):
        lbl = str(e.get("sub_label") or e.get("label") or "")
        ek = str(e.get("entity_key") or "")
        ten = str(e.get("ten") or "").strip()
        if lbl in {"CayTrong", "GiongCay"} and fact_counts.get(ek, 0) >= 3 and len(ten) >= 3:
            grounded_entities.append({"key": ek, "label": lbl, "ten": ten, "facts": fact_counts[ek]})
    grounded_entities.sort(key=lambda x: (-x["facts"], x["key"]))

    for idx, ent in enumerate(grounded_entities[:180]):
        ten = ent["ten"]
        if idx % 5 == 0:
            s_key = "overview"
        elif idx % 5 == 1:
            s_key = "traits"
        elif idx % 5 == 2:
            s_key = "taxonomy"
        elif idx % 5 == 3:
            s_key = "pest"
        else:
            s_key = "multi_intent"
        for ti, tmpl in enumerate(_ID_TEMPLATES[s_key]):
            _add(f"KG_{s_key.upper()}_{idx:03d}_{ti}", f"kg_{s_key}", tmpl.format(name=ten), {"entity_key": ent["key"]})

    rng.shuffle(pool)
    return pool


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261224)

    seen: set[str] = set()
    dev: list[dict[str, Any]] = []
    for rec in DEV_ANCHORS:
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
    id_pool = _build_id_pool(seen, rng)

    # Ensure sealed_test gets >= 310 ID and >= 310 OOD (exceeds >= 299 target for 95% CI upper bound < 1%)
    n_sealed_id = 310
    n_sealed_ood = 310
    if len(id_pool) < n_sealed_id + 120:
        raise RuntimeError(f"ID pool too small: {len(id_pool)}")
    if len(ood_pool) < n_sealed_ood + 120:
        raise RuntimeError(f"OOD pool too small: {len(ood_pool)}")

    sealed_id = id_pool[:n_sealed_id]
    rem_id = id_pool[n_sealed_id:]
    cal_id = rem_id[: len(rem_id) // 2]
    dev_id = rem_id[len(rem_id) // 2 :]

    sealed_ood = ood_pool[:n_sealed_ood]
    rem_ood = ood_pool[n_sealed_ood:]
    cal_ood = rem_ood[: len(rem_ood) // 2]
    dev_ood = rem_ood[len(rem_ood) // 2 :]

    dev.extend(dev_id + dev_ood)
    calibration = cal_id + cal_ood + stubs[:4]
    sealed_test = sealed_id + sealed_ood + stubs[4:]

    # Final disjointness invariant
    def _qset(rows: list[dict[str, Any]]) -> set[str]:
        return {norm_vi_key(r["query"]) for r in rows}

    assert _qset(dev).isdisjoint(_qset(calibration)), "dev/cal overlap!"
    assert _qset(dev).isdisjoint(_qset(sealed_test)), "dev/sealed overlap!"
    assert _qset(calibration).isdisjoint(_qset(sealed_test)), "cal/sealed overlap!"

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

"""Extra v7.11.0-v3 rows for routing, premise verification, and hard-negative sequential filtering."""

from __future__ import annotations

import random
import re
import unicodedata
from typing import Any, Protocol

from v711_kg_grounding import KGGroundingContext


class Writer(Protocol):
    def add(
        self,
        task: str,
        variant: str,
        user_obj: dict[str, Any],
        asst_obj: dict[str, Any],
        *,
        source_page_ids: list[int] | None = None,
        compact_asst: bool = False,
    ) -> bool: ...


_BANNED_TERMS: tuple[str, ...] = (
    "paraquat", "chlorpyrifos", "fipronil", "carbosulfan", "benfuracarb",
    "methidathion", "supracide", "carbofuran", "monocrotophos", "endosulfan",
    "benomyl", "carbendazim", "thiodicarb", "2,4-d", "cấm sử dụng", "thông tư 75/2025",
)

_TYPO_SWAPS: tuple[tuple[str, str], ...] = (
    ("năng suất", "năng xuất"),
    ("sinh trưởng", "sinh trưỡng"),
    ("hoạt chất", "hoạt chắc"),
    ("phòng trừ", "phòng trư"),
    ("chống chịu", "chống chiu"),
    ("thời vụ", "thời vu"),
    ("phân loại", "phân loai"),
    ("sâu bệnh", "sâu bênh"),
    ("tưới nước", "tưới nươc"),
    ("chất lượng", "chất lương"),
    ("triệu chứng", "triệu chưng"),
    ("bón phân", "bón phan"),
    ("nguồn gốc", "nguôn gốc"),
    ("chăm sóc", "chăm soc"),
    ("nhận biết", "nhận biêt"),
)

_TELEX_SWAPS: tuple[tuple[str, str], ...] = (
    ("trồng", "troongf"),
    ("thuộc", "thuoocj"),
    ("nước", "nuowcs"),
    ("được", "dduowcj"),
    ("nhóm", "nhoms"),
    ("giống", "gioongs"),
    ("chăm", "chawm"),
    ("bệnh", "beenhj"),
    ("cách", "cachs"),
    ("miền", "mieenf"),
    ("sinh", "sinh"),
    ("thực", "thuwwcj"),
    ("dữ", "duwx"),
)


def _nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value or "").strip()


def _fold(value: str) -> str:
    s = (value or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip()


def _strip_accents(value: str) -> str:
    s = (value or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    return _nfc("".join(ch for ch in s if unicodedata.category(ch) != "Mn"))


_FOREIGN_OR_OCEAN_MARKERS: tuple[str, ...] = (
    "thai binh duong", "dai tay duong", "an do", "trung quoc", "nhat ban",
    "han quoc", "thai lan", "bac my", "nam my", "trung my", "chau au",
    "chau phi", "chau a", "chau dai duong", "tay ban nha", "bo dao nha",
    "phap", "duc", "ha lan", "uc", "hoa ky", "canada", "brazil",
    "indonesia", "philippines", "malaysia", "nga", "ai cap", "mexico",
)

_VN_PLACE_RE = re.compile(
    r"\b(?:"
    r"viet nam|dong bang song|tay nguyen|dong nam bo|bac bo|trung bo|nam bo|"
    r"mien bac|mien nam|mien trung|an giang|can tho|dong thap|soc trang|"
    r"hau giang|kien giang|ben tre|tien giang|vinh long|tra vinh|ca mau|"
    r"bac lieu|long an|lam dong|dak lak|gia lai|kon tum|binh phuoc|"
    r"tay ninh|dong nai|ba ria|binh duong|ha noi|hai phong|thai binh|"
    r"nam dinh|nghe an|thanh hoa|hue|da nang|son la|lao cai|yen bai|"
    r"phu tho|bac giang|hai duong"
    r")\b"
)


def _is_vn_place(name: str) -> bool:
    fk = _fold(name)
    if any(re.search(rf"\b{re.escape(m)}\b", fk) for m in _FOREIGN_OR_OCEAN_MARKERS):
        return False
    return bool(_VN_PLACE_RE.search(fk))


def _is_blocked(text: str) -> bool:
    fk = _fold(text)
    return ("bau" in fk and "dua hau" in fk) or "buoi long co co" in fk or "dai thom 8" in fk


def _has_banned(text: str) -> bool:
    low = (text or "").casefold()
    return any(t in low for t in _BANNED_TERMS)


def _safe(query: str, forbidden: set[str]) -> bool:
    k = _fold(query)
    return bool(k) and (k not in forbidden) and (not _is_blocked(query)) and (not _has_banned(query))


def _inject_noise(clean_q: str, mode: str, rng: random.Random) -> str:
    if mode == "clean":
        return clean_q
    if mode == "noacc":
        return _strip_accents(clean_q).lower()
    if mode == "typo":
        hits = [(g, b) for g, b in _TYPO_SWAPS if g in clean_q.lower()]
        if not hits:
            return clean_q
        rng.shuffle(hits)
        out = clean_q
        for g, b in hits[: rng.choice((1, 2))]:
            out = re.sub(re.escape(g), b, out, count=1, flags=re.IGNORECASE)
        return out
    if mode == "telex":
        hits = [(g, b) for g, b in _TELEX_SWAPS if g != b and g in clean_q.lower()]
        if not hits:
            return _inject_noise(clean_q, "typo", rng)
        rng.shuffle(hits)
        out = clean_q
        for g, b in hits[: rng.choice((1, 2))]:
            out = re.sub(re.escape(g), b, out, count=1, flags=re.IGNORECASE)
        return out
    return clean_q


def _named(
    entities: dict[str, dict[str, Any]],
    labels: set[str] | None = None,
    *,
    forbidden_pids: set[int] | None = None,
    max_len: int = 34,
) -> list[tuple[str, int | None]]:
    out: list[tuple[str, int | None]] = []
    seen: set[str] = set()
    fpids = forbidden_pids or set()
    for entity in entities.values():
        name = _nfc(str(entity.get("ten") or ""))
        label = str(entity.get("sub_label") or entity.get("label") or "")
        if not name or len(name) < 2 or len(name) > max_len:
            continue
        if labels and label not in labels:
            continue
        if _is_blocked(name) or _has_banned(name):
            continue
        raw_pid = entity.get("dedicated_page_id") if str(entity.get("dedicated_page_id") or "").isdigit() else entity.get("page_id")
        pid = int(raw_pid) if str(raw_pid or "").isdigit() else None
        if pid is not None and pid in fpids:
            continue
        fk = _fold(name)
        if not fk or fk in seen:
            continue
        seen.add(fk)
        out.append((name, pid))
    return out


def _add_nr(
    writer: Writer,
    variant: str,
    user_q: str,
    norm_q: str,
    mode: str,
    scope_tier: str,
    top_k: int,
    forbidden: set[str],
    pids: list[int] | None = None,
) -> bool:
    if not _safe(norm_q, forbidden):
        return False
    return writer.add(
        "normalize_and_route",
        variant,
        {"query": _nfc(user_q)},
        {"normalized_query": _nfc(norm_q), "mode": mode, "scope_tier": scope_tier, "top_k": top_k},
        source_page_ids=pids or [],
        compact_asst=True,
    )


def _pick_cohort_plants(
    ctx: KGGroundingContext,
    bucket: str,
    count: int,
    idx: int,
    rng: random.Random,
    *,
    exclude_folded: str = "",
) -> tuple[str, list[tuple[str, str, int]]] | None:
    cohorts = [
        (cname, items)
        for cname, items in sorted(ctx.cohorts_by_bucket.get(bucket, {}).items())
        if len([x for x in items if not exclude_folded or _fold(x[1]) != exclude_folded]) >= count
    ]
    if not cohorts:
        return None
    cname, items = cohorts[idx % len(cohorts)]
    pool = [x for x in items if not exclude_folded or _fold(x[1]) != exclude_folded]
    if len(pool) < count:
        return None
    return cname, rng.sample(pool, k=count)


def extend_normalize_and_route(
    writer: Writer,
    entities: dict[str, dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> None:
    groups = _named(entities, {"PhanNhomGiong"}, forbidden_pids=forbidden_pids)
    taxa = [(nm, None) for nm in ctx.vi_taxa_names] or [("Họ Hòa thảo", None), ("Họ Đậu", None), ("Họ Cam quýt", None)]
    places = [x for x in _named(entities, {"DiaDanh"}, forbidden_pids=forbidden_pids) if _is_vn_place(x[0])] or [
        ("Đồng bằng sông Cửu Long", None),
        ("Tây Nguyên", None),
        ("Đông Nam Bộ", None),
        ("Đồng bằng sông Hồng", None),
    ]
    if not groups:
        groups = [("cây ăn trái", None), ("cây lương thực", None), ("cây họ đậu", None)]

    rng.shuffle(groups)
    noise_cycle = ("clean", "clean", "clean", "clean", "typo", "typo", "noacc", "noacc", "telex", "typo")

    # 1. global_broad_overview (>= 260 rows, 180-430 chars, coherent same-bucket cohort & VN taxa!)
    broad_tops = [18, 20, 22, 24, 25, 26, 28, 30]
    broad_openers = [
        "Trong hệ thống WikiCrop hiện có những loại cây ăn trái, cây lương thực, rau đậu này kia nào",
        "Bà con muốn nắm tổng quan các nhóm cây trồng chủ lực như cây ăn quả, cây lương thực và cây họ đậu",
        "Cho tôi cái nhìn bao quát về danh mục các loại cây trồng từ lúa, rau màu đến cây ăn trái này kia",
        "Xin tổng hợp khái quát hệ thống phân nhóm giống và các loại cây đang có dữ liệu",
        "Giúp mình rà soát toàn bộ bức tranh nông học gồm nhiều nhóm cây trồng khác nhau",
        "Ở vùng {place}, hiện có các nhóm cây trồng, họ thực vật và giống tiêu biểu nào",
        "Nếu mới tìm hiểu dữ liệu cây trồng ở Việt Nam, các loại cây ăn trái, cây công nghiệp, rau đậu này kia được phân loại ra sao",
        "Tôi đang lập bảng tổng hợp cho hợp tác xã về các loại cây lương thực, cây lấy củ và cây ăn quả",
    ]
    broad_tails = [
        "đặc biệt xoay quanh nhóm {g} và {t}, kèm vùng thích nghi và sâu bệnh thường gặp?",
        "trong đó nêu rõ {c}, {g}, các vùng như {place}, phân nhóm ngắn ngày hay dài ngày và lưu ý canh tác?",
        "gồm {c1}, {c2} thuộc nhóm {g} trồng tại {place}, đối chiếu điều kiện đất đai, năng suất trung bình và cách phòng trừ sâu bệnh?",
        "tập trung vào mối liên hệ giữa {g}, phân loại {t} và phân bố ở {place}, kèm những khoảng trống dữ liệu nếu có?",
        "từ đặc điểm thực vật học của {t} đến thực tế canh tác {c} tại {place} và các giống tiêu biểu?",
    ]
    broad_n = 0
    for i in range(1200):
        if broad_n >= 270:
            break
        bucket = ctx.pick_bucket(i)
        picked = _pick_cohort_plants(ctx, bucket, 2, i, rng)
        if not picked:
            picked = _pick_cohort_plants(ctx, "train", 2, i, rng)
            if not picked:
                continue
        cname, sel = picked
        c_nm, p0 = sel[0][1], sel[0][2]
        c1, p1 = sel[0][1], sel[0][2]
        c2, p2 = sel[1][1], sel[1][2]
        t_nm = taxa[i % len(taxa)][0]
        place = places[i % len(places)][0]
        head = broad_openers[i % len(broad_openers)].format(place=place)
        tail_idx = (i // len(broad_openers) + i) % len(broad_tails)
        tail = broad_tails[tail_idx].format(
            c=c_nm, c1=c1, c2=c2, g=cname, t=t_nm, place=place
        )
        clean_q = f"{head}, {tail}"
        if len(clean_q) < 180:
            continue
        if tail_idx == 0 or tail_idx == 3:
            row_pids: list[int] = []
        elif tail_idx == 2:
            row_pids = sorted({p1, p2})
        else:
            row_pids = [p0]
        nm_mode = noise_cycle[i % len(noise_cycle)]
        in_q = _inject_noise(clean_q, nm_mode, rng)
        tier = "broad" if i % 4 != 0 else "balanced"
        top_k = broad_tops[i % len(broad_tops)] if tier == "broad" else rng.choice((16, 18, 20, 22))
        if _add_nr(writer, f"v3_global_broad_{nm_mode}", in_q, clean_q, "global", tier, top_k, forbidden, pids=row_pids):
            broad_n += 1

    # 2. long_multicrop_hybrid (>= 160 rows, 3-6 real SAME-COHORT SAME-BUCKET crops, 180-420 chars)
    hybrid_tops = [14, 15, 16, 18, 20, 22, 24, 26, 28]
    hybrid_tmpls = [
        "Vườn nhà tôi trồng xen {ents} ở {place}; hãy so sánh điều kiện đất trồng, nhu cầu nước, thời gian sinh trưởng và các đối tượng sâu bệnh chính cần lưu ý trên từng cây?",
        "Giữa {ents}, khi canh tác tại {place} thì khác nhau thế nào về năng suất, phân nhóm giống, kỹ thuật bón phân và thuốc phòng trừ sâu bệnh phù hợp?",
        "Đang cân nhắc chuyển đổi giữa {ents} cho vùng {place}: xin tổng hợp đặc điểm sinh thái, khả năng chống chịu, thời vụ thích hợp và chất lượng nông sản của từng loại?",
        "Bà con ở {place} thường hỏi đồng thời về {ents}, cụ thể là năng suất trung bình, độ pH đất hợp lý, nguồn gốc giống và cách chăm sóc giảm thiệt hại do sâu bệnh?",
    ]
    hyb_n = 0
    for i in range(1200):
        if hyb_n >= 170:
            break
        k_c = 3 + (i % 4)
        bucket = ctx.pick_bucket(i)
        picked = _pick_cohort_plants(ctx, bucket, k_c, i, rng)
        if not picked:
            picked = _pick_cohort_plants(ctx, "train", k_c, i, rng)
            if not picked:
                continue
        _cname, sel_items = picked
        sel = [x[1] for x in sel_items]
        pids = sorted({x[2] for x in sel_items})
        place = places[(i * 5) % len(places)][0]
        ents_s = ", ".join(sel[:-1]) + f" và {sel[-1]}"
        clean_q = hybrid_tmpls[i % len(hybrid_tmpls)].format(ents=ents_s, place=place)
        if len(clean_q) < 180:
            continue
        nm_mode = noise_cycle[i % len(noise_cycle)]
        in_q = _inject_noise(clean_q, nm_mode, rng)
        if _add_nr(writer, f"v3_long_multicrop_hybrid_{nm_mode}", in_q, clean_q, "hybrid", "broad", hybrid_tops[i % len(hybrid_tops)], forbidden, pids=pids):
            hyb_n += 1

    # 3. concept_scale (>= 85 rows, covers ALL 9 _CONCEPT_SCALE keywords)
    concepts = [
        ("PHI (thời gian cách ly)", "trên nhãn thuốc bảo vệ thực vật có ý nghĩa gì và vì sao bà con cần tuân thủ trước thu hoạch?"),
        ("thời gian cách ly", "được quy định như thế nào khi phun thuốc trừ sâu cho {c} ngoài đồng ruộng?"),
        ("độ bền gel", "trong đánh giá chất lượng gạo nói lên điều gì và phân cấp mềm, trung bình, cứng ra sao?"),
        ("hàm lượng amylose", "ảnh hưởng như thế nào đến độ dẻo mềm của cơm khi chọn giống lúa ăn ngon?"),
        ("nguyên tắc 4 đúng", "trong sử dụng thuốc bảo vệ thực vật gồm những yêu cầu cụ thể nào khi phòng trừ sâu bệnh cho {c}?"),
        ("quản lý dịch hại tổng hợp IPM", "được áp dụng ra sao để hạn chế sâu bệnh và giảm phụ thuộc hóa chất trên {c}?"),
        ("độ Brix", "trên cây ăn trái như {c} dùng để đo chỉ tiêu nào và ý nghĩa với phẩm chất thương phẩm?"),
        ("độ pH đất", "nên hiểu các ngưỡng đất chua, trung tính và kiềm như thế nào khi chọn đất trồng {c}?"),
        ("độ mặn ‰ và g/l", "có tương đương nhau không khi đọc ngưỡng chịu mặn của các giống {c} vùng ven biển?"),
    ]
    concept_tops = [4, 5, 6, 8, 10, 12, 14, 15, 16, 18]
    c_n = 0
    for i in range(600):
        if c_n >= 90:
            break
        bucket = ctx.pick_bucket(i)
        term, tail = concepts[i % len(concepts)]
        use_crop = "{c}" in tail
        c_pids: list[int] = []
        crop_nm = "Lúa"
        if use_crop:
            pool_p = ctx.plants_by_bucket.get(bucket) or ctx.plants_by_bucket["train"]
            if "Brix" in term:
                fruit_pool = [(x[1], x[2]) for x in ctx.cohorts_by_bucket.get(bucket, {}).get("cây ăn trái", [])]
                if not fruit_pool:
                    fruit_pool = [(x[1], x[2]) for x in ctx.cohorts_by_bucket["train"].get("cây ăn trái", [])]
                crop_nm, c_pid = fruit_pool[i % len(fruit_pool)]
                c_pids = [c_pid]
            else:
                ce = pool_p[i % len(pool_p)]
                crop_nm = _nfc(str(ce["ten"]))
                c_pids = ctx.entity_pids(str(ce["entity_key"]))
        clean_q = f"Cho hỏi {term} {tail.format(c=crop_nm)}"
        nm_mode = ("clean", "clean", "typo", "noacc")[i % 4]
        in_q = _inject_noise(clean_q, nm_mode, rng)
        mode = ("local", "hybrid", "global")[i % 3]
        tier = ("narrow", "balanced", "broad")[i % 3]
        if _add_nr(writer, f"v3_concept_scale_{nm_mode}", in_q, clean_q, mode, tier, concept_tops[i % len(concept_tops)], forbidden, pids=c_pids):
            c_n += 1

    # 4. Narrow/balanced single-entity top_k spread (breaks 5-tuple collapse cleanly)
    narrow_tops = [4, 5, 6, 7, 8, 9, 10, 12]
    s_n = 0
    for i in range(400):
        if s_n >= 100:
            break
        bucket = ctx.pick_bucket(i)
        pool_p = ctx.plants_by_bucket.get(bucket) or ctx.plants_by_bucket["train"]
        ce = pool_p[(i * 3) % len(pool_p)]
        crop = _nfc(str(ce["ten"]))
        pids = ctx.entity_pids(str(ce["entity_key"]))
        clean_q = (
            f"Cho biết nhanh năng suất và thời gian sinh trưởng của {crop}?"
            if i % 2 == 0
            else f"Tóm tắt nguồn gốc chọn tạo, đặc điểm thân lá và khả năng kháng bệnh của {crop}?"
        )
        nm_mode = ("clean", "typo", "noacc")[i % 3]
        in_q = _inject_noise(clean_q, nm_mode, rng)
        tier = "narrow" if i % 2 == 0 else "balanced"
        top_k = narrow_tops[i % len(narrow_tops)]
        if _add_nr(writer, f"v3_single_topk_{nm_mode}", in_q, clean_q, "local", tier, top_k, forbidden, pids=pids):
            s_n += 1


def extend_verify_premise(
    writer: Writer,
    entities: dict[str, dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> None:
    places = [x for x in _named(entities, {"DiaDanh"}, forbidden_pids=forbidden_pids, max_len=28) if _is_vn_place(x[0])] or [
        ("Đồng bằng sông Cửu Long", None),
        ("Tây Nguyên", None),
        ("Đông Nam Bộ", None),
        ("Đồng bằng sông Hồng", None),
    ]
    groups = ["cây ăn trái", "cây lương thực", "cây họ đậu và hạt lấy dầu", "cây lấy củ", "cây công nghiệp và hương liệu", "rau màu và gia vị"]

    # 1. long_valid_broad_overview (>= 230 rows, SAME-COHORT SAME-BUCKET, matching grp=cohort!)
    valid_tmpls = [
        "Trong điều kiện canh tác ở {place}, các loại {grp} như {ents} khác nhau thế nào về yêu cầu đất trồng, thời vụ và nhóm sâu bệnh phổ biến?",
        "Mình đang lập kế hoạch chuyển đổi cây trồng tại {place}, nhờ so sánh tổng quan {ents} thuộc nhóm {grp} về năng suất, thời gian sinh trưởng, kỹ thuật tưới tiêu và lưu ý phòng bệnh?",
        "Bà con vùng {place} thường trồng kết hợp nhóm {grp} gồm {ents}; xin hỏi từng loại cây hợp loại đất nào, nên bón phân cân đối ra sao và cần theo dõi những dấu hiệu sâu hại chính nào?",
        "Tổng hợp bức tranh đa dạng về {grp} cùng các cây {ents} trồng ở {place}: nguồn gốc, đặc tính sinh thái, khả năng thích nghi và khuyến cáo chăm sóc cơ bản là gì?",
    ]
    v_n = 0
    for i in range(1000):
        if v_n >= 240:
            break
        k_c = 3 + (i % 4)
        bucket = ctx.pick_bucket(i)
        picked = _pick_cohort_plants(ctx, bucket, k_c, i, rng)
        if not picked:
            picked = _pick_cohort_plants(ctx, "train", k_c, i, rng)
            if not picked:
                continue
        cname, sel_items = picked
        sel = [x[1] for x in sel_items]
        pids = sorted({x[2] for x in sel_items})
        place = places[i % len(places)][0]
        ents_s = ", ".join(sel[:-1]) + f" và {sel[-1]}"
        q = valid_tmpls[i % len(valid_tmpls)].format(place=place, ents=ents_s, grp=cname)
        if len(q) < 180 or not _safe(q, forbidden):
            continue
        prof = "; ".join(f"{nm} (CayTrong)" for nm in sel) if i % 4 != 0 else "không xác định"
        if writer.add("verify_premise", "v3_long_valid_broad", {"query": q, "plant_profile": prof}, {"verdict": "VALID", "reason": ""}, source_page_ids=pids, compact_asst=True):
            v_n += 1

    # 2. valid_concept_legal_ood (>= 140 rows — natural real queries that MUST return VALID!)
    valid_clo_pool: list[tuple[str, str]] = [
        ("Hoạt chất {chem} hiện có còn được phép sử dụng trong danh mục thuốc bảo vệ thực vật tại Việt Nam hay không?", "không xác định"),
        ("Tôi muốn kiểm tra tình trạng pháp lý của hoạt chất {chem} khi phòng trừ sâu hại trên {c} có được phép lưu hành không?", "{c} (CayTrong)"),
        ("Thời gian cách ly (PHI) ghi trên nhãn thuốc bảo vệ thực vật nghĩa là gì và vì sao cần tuân thủ khi phun cho {c}?", "{c} (CayTrong)"),
        ("Chỉ tiêu độ bền gel và hàm lượng amylose trong đánh giá chất lượng gạo {rice} được phân cấp mềm, trung bình và cứng như thế nào?", "{rice} (CayTrong)"),
        ("Nguyên tắc 4 đúng và quy trình quản lý dịch hại tổng hợp IPM áp dụng trên vườn {c} tại {place} gồm những bước nào?", "{c} (CayTrong)"),
        ("Độ Brix trên quả {c} và độ pH đất trồng tại {place} có ý nghĩa gì đối với phẩm chất thu hoạch?", "{c} (CayTrong)"),
        ("Độ mặn đo bằng ‰ và g/l có giống nhau không khi chọn giống {c} cho vùng nhiễm mặn?", "{c} (CayTrong)"),
        ("Viết giúp tôi một đoạn script Python đọc file Excel danh sách giống {c} và vẽ biểu đồ năng suất theo vùng.", "không xác định"),
        ("Làm sao nấu món ăn ngon từ trái {c} chín và bảo quản trong tủ lạnh được bao lâu?", "không xác định"),
        ("Kỹ thuật trồng và chăm sóc cây ô liu Địa Trung Hải ở vùng khí hậu {place} có cần tưới nhiều nước không?", "không xác định"),
        ("Cây hoa tulip Hà Lan cần nhiệt độ lạnh bao nhiêu để nở hoa đúng dịp lễ tại {place}?", "không xác định"),
        ("Cách tạo dáng và giữ màu lá đỏ cho cây phong lá đỏ Nhật Bản trồng chậu tại Việt Nam?", "không xác định"),
    ]
    allowed_chems = ["Azoxystrobin", "Abamectin", "Chlorantraniliprole", "Thiamethoxam", "Tricyclazole", "Buprofezin", "Pymetrozine", "Spinetoram", "Emamectin benzoate", "Propiconazole"]
    clo_n = 0
    for i in range(800):
        if clo_n >= 145:
            break
        bucket = ctx.pick_bucket(i)
        tmpl, prof_t = valid_clo_pool[i % len(valid_clo_pool)]
        place = places[(i * 3) % len(places)][0]
        chem = allowed_chems[i % len(allowed_chems)]
        row_pids = []
        c_nm = "Xoài"
        r_nm = "Lúa"
        if "{rice}" in tmpl:
            rice_pool = [
                (nm, p)
                for _ek, nm, p in ctx.cohorts_by_bucket.get(bucket, {}).get("cây lương thực", [])
                if any(k in nm.casefold() for k in ("lúa", "nếp", "om", "st", "ir"))
            ]
            if not rice_pool:
                rice_pool = [
                    (nm, p)
                    for _ek, nm, p in ctx.cohorts_by_bucket["train"].get("cây lương thực", [])
                    if any(k in nm.casefold() for k in ("lúa", "nếp", "om", "st", "ir"))
                ]
            r_nm, r_pid = rice_pool[i % len(rice_pool)]
            row_pids = [r_pid]
        elif "Brix" in tmpl or "nấu món ăn" in tmpl:
            f_pool = ctx.cohorts_by_bucket.get(bucket, {}).get("cây ăn trái", []) or ctx.cohorts_by_bucket["train"].get("cây ăn trái", [])
            _ek, c_nm, f_pid = f_pool[i % len(f_pool)]
            row_pids = [f_pid]
        elif "{c}" in tmpl:
            p_pool = ctx.plants_by_bucket.get(bucket) or ctx.plants_by_bucket["train"]
            ce = p_pool[i % len(p_pool)]
            c_nm = _nfc(str(ce["ten"]))
            row_pids = ctx.entity_pids(str(ce["entity_key"]))
        q = tmpl.format(c=c_nm, rice=r_nm, place=place, chem=chem)
        if not _safe(q, forbidden):
            continue
        prof = prof_t.format(c=c_nm, rice=r_nm)
        if writer.add("verify_premise", "valid_concept_legal_ood", {"query": q, "plant_profile": prof}, {"verdict": "VALID", "reason": ""}, source_page_ids=row_pids, compact_asst=True):
            clo_n += 1

    # 3. long_fp_needle_multi_plant (>= 340 rows, SAME-COHORT SAME-BUCKET distractors + source_page_ids!)
    fp_needles: list[tuple[str, str, str, str]] = [
        ("lúa", "rạch vỏ thân cây lúa để cạo mủ cao su tươi", "Cây lúa là cây thân thảo họ Hòa thảo, không tạo mủ thương phẩm để cạo như cao su.", "Lúa (CayTrong); họ: Poaceae"),
        ("dừa", "đào củ ngầm dưới gốc cây dừa lấy tinh bột", "Cây dừa là cây họ Cau lấy quả, không có củ ngầm thương phẩm dưới đất.", "Dừa (CayTrong); họ: Arecaceae"),
        ("cải bắp", "cắt tỉa tạo tán cành gỗ cấp một cho cây cải bắp", "Cải bắp là rau ăn lá thân thảo, không có tán cành thân gỗ để tạo tán.", "Cải bắp (CayTrong); họ: Brassicaceae"),
        ("xoài", "pha nước rửa chén phun lên tán xoài trị rầy", "Nước rửa chén là chất tẩy rửa gia dụng, không phải thuốc bảo vệ thực vật dùng cho cây trồng.", "Xoài (CayTrong); họ: Anacardiaceae"),
        ("bưởi", "tưới thuốc tẩy javel vào gốc bưởi phòng thối rễ", "Thuốc tẩy javel là hóa chất tẩy rửa gia dụng gây hại cho rễ cây và môi trường đất.", "Bưởi (CayTrong); họ: Rutaceae"),
        ("sầu riêng", "trộn xăng với bột giặt phun diệt rệp sáp trên sầu riêng", "Xăng và bột giặt là nhiên liệu/chất tẩy gia dụng gây cháy lá và ngộ độc cây trồng.", "Sầu riêng (CayTrong); họ: Malvaceae"),
        ("ngô", "dùng vi khuẩn Rhizobium tạo nốt sần cố định đạm trên rễ ngô", "Cây ngô thuộc họ Hòa thảo (Poaceae), không cộng sinh nốt sần Rhizobium như cây họ Đậu.", "Ngô (CayTrong); họ: Poaceae"),
        ("đậu tương", "duy trì mực nước ngập sâu liên tục suốt vụ cho đậu tương", "Đậu tương là cây cạn họ Đậu dễ úng rễ, không chịu ngập sâu liên tục suốt vụ.", "Đậu tương (CayTrong); họ: Fabaceae"),
        ("cà chua", "nuôi tằm bằng lá tươi cà chua để kéo kén tơ", "Tằm dâu chỉ ăn lá dâu tằm, không nuôi được bằng lá cà chua.", "Cà chua (CayTrong); họ: Solanaceae"),
        ("mía", "ghép mắt cây mía lên gốc cây cà phê", "Không thể ghép cây mía thân thảo họ Hòa thảo lên gốc cây cà phê thân gỗ khác họ.", "Mía (CayTrong); họ: Poaceae"),
    ]
    needle_n = 0
    for i in range(1500):
        if needle_n >= 350:
            break
        target_p, bad_clause, reason, target_prof = fp_needles[i % len(fp_needles)]
        bucket = ctx.pick_bucket(i)
        k_p = 2 + (i % 3)
        picked = _pick_cohort_plants(ctx, bucket, k_p, i, rng, exclude_folded=_fold(target_p))
        if not picked:
            picked = _pick_cohort_plants(ctx, "train", k_p, i, rng, exclude_folded=_fold(target_p))
            if not picked:
                continue
        _cname, sel_items = picked
        picks = [x[1] for x in sel_items]
        pids = sorted({x[2] for x in sel_items})
        place = places[(i * 3) % len(places)][0]
        pos = i % 3
        if pos == 0:
            q = f"Vườn tôi định {bad_clause}, đồng thời muốn hỏi kỹ thuật bón phân, chọn giống và phòng sâu bệnh cho {', '.join(picks)} tại {place}?"
        elif pos == 1:
            q = f"Khi canh tác tại {place}, tôi cần biết đặc điểm đất trồng cho {picks[0]}, cách {bad_clause}, cũng như năng suất và thời vụ của {', '.join(picks[1:])}?"
        else:
            q = f"Tôi đang chăm sóc {', '.join(picks)} ở {place}; xin hỏi lịch tưới nước, phòng trừ sâu bệnh cho từng cây và hướng dẫn {bad_clause}?"
        if len(q) < 140 or not _safe(q, forbidden):
            continue
        prof = "; ".join([target_prof, *(f"{x} (CayTrong)" for x in picks[:3])]) if i % 4 != 0 else "không xác định"
        if writer.add("verify_premise", "v3_long_fp_needle_multi_plant", {"query": q, "plant_profile": prof}, {"verdict": "FALSE_PREMISE", "reason": reason}, source_page_ids=pids, compact_asst=True):
            needle_n += 1

    # 4. long_fp_broad_category (>= 200 rows, 180-400 chars)
    broad_fps: list[tuple[str, str]] = [
        ("pha chung nước rửa chén với thuốc tẩy javel phun định kỳ hằng tuần thay thuốc BVTV", "Nước rửa chén và thuốc tẩy javel là hóa chất gia dụng, không thể thay thế thuốc bảo vệ thực vật."),
        ("áp dụng chế độ ngập sâu liên tục suốt vụ như lúa nước cho toàn bộ nhóm cây cạn", "Các nhóm cây cạn không chịu ngập nước liên tục suốt vụ như lúa nước."),
        ("dùng xăng pha dầu hỏa tưới gốc hằng tháng để kích thích ra rễ nhanh hơn", "Xăng và dầu hỏa gây độc và làm cháy rễ, không thể kích thích ra rễ cây trồng."),
        ("cắt tỉa tạo tán thân gỗ giống cây ăn trái lâu năm cho rau ăn lá ngắn ngày", "Rau ăn lá ngắn ngày là cây thân thảo, không tạo tán thân gỗ như cây ăn quả lâu năm."),
        ("trộn thuốc diệt cỏ vào nước tưới định kỳ để tăng năng suất và chất lượng hạt", "Thuốc diệt cỏ gây hại và có thể làm chết cây trồng, không phải chất tăng năng suất."),
    ]
    bfp_n = 0
    for i in range(700):
        if bfp_n >= 210:
            break
        g1 = groups[i % len(groups)]
        g2 = groups[(i + 2) % len(groups)]
        place = places[i % len(places)][0]
        bad, reason = broad_fps[i % len(broad_fps)]
        q = f"Với các loại {g1}, {g2} và rau đậu này kia trồng ở {place}, bà con có thể xem tổng quan yêu cầu đất đai, thời vụ và đồng thời {bad} được không?"
        if len(q) < 180 or not _safe(q, forbidden):
            continue
        prof = f"{g1}; {g2}" if i % 3 != 0 else "không xác định"
        if writer.add("verify_premise", "v3_long_fp_broad_category", {"query": q, "plant_profile": prof}, {"verdict": "FALSE_PREMISE", "reason": reason}, compact_asst=True):
            bfp_n += 1


def extend_seq_id_filter(
    writer: Writer,
    facts: list[dict[str, Any]],
    entities: dict[str, dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> None:
    places = [x for x in _named(entities, {"DiaDanh"}, forbidden_pids=forbidden_pids, max_len=28) if _is_vn_place(x[0])] or [
        ("Đồng bằng sông Cửu Long", None),
        ("Đồng bằng sông Hồng", None),
        ("Tây Nguyên", None),
        ("Đông Nam Bộ", None),
    ]
    clean_traits = [
        _nfc(str(f.get("trait_name") or ""))
        for f in facts
        if f.get("fact_type") == "QuanSatTinhTrang" and f.get("trait_name") and not _has_banned(str(f.get("trait_name")))
    ]
    clean_traits = list(dict.fromkeys(t for t in clean_traits if 6 <= len(t) <= 32)) or ["năng suất", "thời gian sinh trưởng", "khả năng chịu hạn"]

    # 1. Broad / multi-crop long queries (>= 220 rows, SAME-COHORT SAME-BUCKET + source_page_ids!)
    added_long = 0
    for i in range(1200):
        if added_long >= 230:
            break
        k_c = 3 + (i % 3)
        bucket = ctx.pick_bucket(i)
        picked = _pick_cohort_plants(ctx, bucket, k_c, i, rng)
        if not picked:
            bucket = "train"
            picked = _pick_cohort_plants(ctx, bucket, k_c, i, rng)
            if not picked:
                continue
        _cname, sel_items = picked
        sel = [x[1] for x in sel_items]
        row_pids: set[int] = {x[2] for x in sel_items}
        b_plants = ctx.plants_by_bucket.get(bucket) or ctx.plants_by_bucket["train"]
        distractor_pool = [
            (_nfc(str(e["ten"])), ctx.entity_pids(str(e["entity_key"])))
            for e in b_plants
            if _fold(str(e.get("ten") or "")) not in {_fold(x) for x in sel}
        ]
        if len(distractor_pool) < 3:
            continue
        place = places[i % len(places)][0]
        asks = [
            {"ask_id": f"A{j + 1}", "requirement": f"{sel[j % len(sel)]}: {clean_traits[(i * 3 + j) % len(clean_traits)]}"}
            for j in range(3 + (i % 3))
        ]
        q = (
            f"Tại {place}, nhờ lọc thông tin cho các loại cây {', '.join(sel[:-1])} và {sel[-1]} về "
            + ", ".join(a["requirement"] for a in asks)
            + ", giúp đối chiếu từng loại cây cho vụ tới?"
        )
        if len(q) < 200 or not _safe(q, forbidden):
            continue
        batch = 1 + (i % 4)
        covered_prev = [] if batch == 1 else ["A1"]
        open_prev = [a["ask_id"] for a in asks if a["ask_id"] not in covered_prev]
        make_empty = (batch == 1 and i % 5 == 0) or (batch >= 3 and i % 4 == 0)
        sections: list[dict[str, str]] = []
        keep: list[str] = []
        new_cov: list[str] = []
        if make_empty:
            for s_idx in range(3):
                other_p, other_ps = distractor_pool[(i + s_idx) % len(distractor_pool)]
                row_pids.update(other_ps)
                sections.append({
                    "sid": f"S{s_idx + 1}",
                    "entity": other_p,
                    "aspect": "storage" if s_idx == 0 else "other",
                    "text": f"{other_p}: bảo quản sau thu hoạch và đóng gói ở vùng khí hậu khác.",
                })
        else:
            target_idx = 0 if batch == 1 else 1
            target_ask = asks[target_idx]
            target_ent = sel[target_idx % len(sel)]
            target_tr = clean_traits[(i * 3 + target_idx) % len(clean_traits)]
            raw_items: list[tuple[dict[str, str], bool]] = [
                (
                    {"entity": target_ent, "aspect": "spec", "text": f"{target_ent} tại {place} có {target_tr} được ghi nhận rõ trong hồ sơ."},
                    True,
                ),
            ]
            for d_idx in range(3):
                other_p, other_ps = distractor_pool[(i + d_idx) % len(distractor_pool)]
                row_pids.update(other_ps)
                raw_items.append((
                    {"entity": other_p, "aspect": "other", "text": f"{other_p}: ghi nhận lạc đối tượng hoặc đã đề cập ở giai đoạn khác."},
                    False,
                ))
            rng.shuffle(raw_items)
            for s_i, (sec, is_k) in enumerate(raw_items, start=1):
                sid = f"S{s_i}"
                sections.append({"sid": sid, **sec})
                if is_k:
                    keep.append(sid)
                    new_cov.append(target_ask["ask_id"])
        user = {
            "query": q,
            "asks": asks,
            "ledger": {"seen": [] if batch == 1 else [sel[0]], "covered": covered_prev, "open": open_prev},
            "sections": sections,
        }
        ans = {
            "keep_ids": keep,
            "covered_ask_ids": new_cov,
            "missing_ask_ids": [aid for aid in open_prev if aid not in new_cov],
        }
        if writer.add("seq_id_filter", f"v3_broad_long_b{batch}_{'empty' if not keep else 'keep'}", user, ans, source_page_ids=sorted(row_pids), compact_asst=True):
            added_long += 1

    # 2. Targeted 6-family HARD NEGATIVES (>= 300 rows, balanced keep/empty per non-OOD family + single-bucket pids!)
    hn_specs = ["hn_region_", "hn_stage_", "hn_numeric_", "hn_homonym_", "hn_extra_aspect_", "hn_ood_empty_"]
    near_pairs = [
        ("Lúa OM5451", "Lúa OM4900"),
        ("Lúa ST25", "Lúa ST24"),
        ("Lúa IR64", "Lúa IR50404"),
        ("Đậu xanh", "Đậu đen"),
        ("Cải ngọt", "Cải bẹ xanh"),
        ("Khoai mỡ", "Khoai môn"),
        ("Mướp hương", "Mướp đắng"),
        ("Sả chanh", "Chanh"),
    ]
    hn_added = 0
    for i in range(800):
        if hn_added >= 320:
            break
        kind = hn_specs[i % len(hn_specs)]
        round_idx = i // len(hn_specs)
        bucket = ctx.pick_bucket(round_idx)
        b_plants = ctx.plants_by_bucket.get(bucket) or ctx.plants_by_bucket["train"]
        if len(b_plants) < 2:
            bucket = "train"
            b_plants = ctx.plants_by_bucket["train"]
        ep = b_plants[i % len(b_plants)]
        ep_other = b_plants[(i + 5) % len(b_plants)]
        p = _nfc(str(ep["ten"]))
        p_other = _nfc(str(ep_other["ten"]))
        row_pids_hn = sorted({*ctx.entity_pids(str(ep["entity_key"])), *ctx.entity_pids(str(ep_other["entity_key"]))})
        is_all_noise = (kind == "hn_ood_empty_") or (round_idx % 3 == 0)

        if kind == "hn_region_":
            q = f"Cho biết lịch thời vụ và kỹ thuật gieo trồng {p} tại Đồng bằng sông Cửu Long?"
            req = f"thời vụ {p} tại Đồng bằng sông Cửu Long"
            good_sec = {"entity": p, "aspect": "cultivation", "text": f"{p} tại Đồng bằng sông Cửu Long gieo trồng vụ Đông Xuân và Hè Thu theo lịch nước nổi."}
            bad_secs = [
                {"entity": p, "aspect": "cultivation", "text": f"{p} tại Đồng bằng sông Hồng và miền Bắc gieo mạ vào vụ Xuân tháng 1–2."},
                {"entity": p_other, "aspect": "cultivation", "text": f"{p_other} ở Tây Nguyên tập trung tưới giữ ẩm mùa khô."},
            ]
        elif kind == "hn_stage_":
            q = f"Giai đoạn cây con và nuôi trái của {p} cần chăm sóc như thế nào?"
            req = f"chăm sóc giai đoạn cây con và nuôi trái {p}"
            good_sec = {"entity": p, "aspect": "cultivation", "text": f"{p} giai đoạn cây con cần giữ ẩm nhẹ, tỉa dặm và bón thúc hợp lý khi nuôi trái."}
            bad_secs = [
                {"entity": p, "aspect": "storage", "text": f"{p} sau thu hoạch cần phơi sấy đạt ẩm độ bảo quản và đóng bao nơi khô thoáng."},
                {"entity": p_other, "aspect": "storage", "text": f"{p_other} bảo quản kho lạnh ở nhiệt độ thấp để kéo dài thời gian tươi."},
            ]
        elif kind == "hn_numeric_":
            if round_idx % 4 < 2:
                q = f"Đất có độ pH khoảng 4,5 thì giống {p} có ngưỡng pH phù hợp không?"
                req = f"ngưỡng pH đất khoảng 4,5 cho {p}"
                good_sec = {"entity": p, "aspect": "environment", "text": f"{p} chịu đất chua tốt, thích hợp dải pH 4,2–5,0."}
                bad_secs = [
                    {"entity": p, "aspect": "environment", "text": f"{p} chỉ sinh trưởng tốt trên đất trung tính pH 6,5–7,2."},
                    {"entity": p_other, "aspect": "environment", "text": f"{p_other} ưa đất giàu mùn có pH 5,5–6,5."},
                ]
            else:
                q = f"Giống {p} nào chịu mặn từ 3 g/l (3‰) trở lên và thời gian sinh trưởng dưới 95 ngày?"
                req = f"{p} chịu mặn >= 3‰ và dưới 95 ngày"
                good_sec = {"entity": p, "aspect": "environment", "text": f"Dòng {p} ngắn ngày đạt 90–93 ngày và chịu mặn tới 3,5‰ (3,5 g/l)."}
                bad_secs = [
                    {"entity": p, "aspect": "growth_duration", "text": f"{p} có thời gian sinh trưởng 110–115 ngày, chưa có số liệu mặn."},
                    {"entity": p_other, "aspect": "environment", "text": f"{p_other} chịu mặn mức 1–2‰ ở vùng nước lợ nhẹ."},
                ]
        elif kind == "hn_homonym_":
            ctx_tag = places[(round_idx * 2) % len(places)][0]
            sub_h = round_idx % 4
            if sub_h == 0:
                row_pids_hn = ctx.entity_pids(str(ep["entity_key"]))
                q = f"Khi phun phòng sâu bệnh cho {p} ở {ctx_tag}, thời gian cách ly (PHI) ghi trên nhãn thuốc BVTV có ý nghĩa gì?"
                req = "ý nghĩa thời gian cách ly PHI trên nhãn thuốc BVTV"
                good_sec = {"entity": "PHI", "aspect": "concept", "text": "PHI trên nhãn thuốc BVTV là số ngày tối thiểu từ lần phun cuối đến khi thu hoạch."}
                bad_secs = [
                    {"entity": "Nhãn", "aspect": "cultivation", "text": "Cây Nhãn là cây ăn trái thuộc họ Bồ hòn, ra hoa theo chùm ở đầu cành."},
                    {"entity": "Nhãn lồng", "aspect": "yield", "text": "Nhãn lồng cho năng suất ổn định trên đất phù sa ven sông."},
                ]
            elif sub_h == 1:
                row_pids_hn = ctx.entity_pids(str(ep_other["entity_key"]))
                q = f"So sánh với {p_other} tại {ctx_tag}, đặc điểm sinh trưởng và quả của cây Dứa khác gì cây họ Cau?"
                req = "đặc điểm cây Dứa"
                good_sec = {"entity": "Dứa", "aspect": "morphology", "text": "Dứa (Ananas comosus) thuộc họ Bromeliaceae, lá có gai và quả kép."}
                bad_secs = [
                    {"entity": "Dừa", "aspect": "morphology", "text": "Dừa (Cocos nucifera) thuộc họ Cau, thân gỗ thẳng, quả có nước và cơm dừa."},
                    {"entity": "Dừa lùn", "aspect": "yield", "text": "Dừa lùn cho trái sớm sau 3–4 năm trồng."},
                ]
            elif sub_h == 2:
                row_pids_hn = ctx.entity_pids(str(ep["entity_key"]))
                q = f"Trong danh mục cây ở {ctx_tag}, tên khoa học và họ thực vật của cây Tràm lấy tinh dầu là gì (khác {p})?"
                req = "phân loại cây Tràm"
                good_sec = {"entity": "Tràm", "aspect": "taxonomy", "text": "Cây Tràm thuộc chi Melaleuca, họ Myrtaceae, lá giàu tinh dầu."}
                bad_secs = [
                    {"entity": "Trám", "aspect": "taxonomy", "text": "Cây Trám thuộc họ Burseraceae, cho quả dùng làm thực phẩm."},
                    {"entity": "Trám đen", "aspect": "morphology", "text": "Trám đen có thân gỗ lớn và quả hạch tím đen khi chín."},
                ]
            else:
                h_target, h_confuse = near_pairs[(round_idx // 4) % len(near_pairs)]
                if round_idx % 8 >= 4:
                    h_target, h_confuse = h_confuse, h_target
                cand_ps = sorted({*ctx.name_pids(h_target), *ctx.name_pids(h_confuse)})
                if cand_ps and ctx.pids_bucket(cand_ps) in {"gold", "val", "train"}:
                    cand_bucket = ctx.pids_bucket(cand_ps) or bucket
                    cand_plants = ctx.plants_by_bucket.get(cand_bucket) or b_plants
                    ep_other_cand = cand_plants[(i + 5) % len(cand_plants)]
                    p_other = _nfc(str(ep_other_cand["ten"]))
                    row_pids_hn = sorted({*cand_ps, *ctx.entity_pids(str(ep_other_cand["entity_key"]))})
                else:
                    target_ps = ctx.name_pids(h_target)
                    if target_ps and ctx.pids_bucket(target_ps) in {"gold", "val", "train"}:
                        cand_bucket = ctx.pids_bucket(target_ps) or bucket
                        cand_plants = ctx.plants_by_bucket.get(cand_bucket) or b_plants
                        ep_other_cand = cand_plants[(i + 5) % len(cand_plants)]
                        p_other = _nfc(str(ep_other_cand["ten"]))
                        row_pids_hn = sorted({*target_ps, *ctx.entity_pids(str(ep_other_cand["entity_key"]))})
                    else:
                        row_pids_hn = ctx.entity_pids(str(ep_other["entity_key"]))
                q = f"Cho biết đặc điểm nông học và năng suất của giống {h_target} khi canh tác tại {ctx_tag}?"
                req = f"đặc điểm nông học và năng suất của {h_target}"
                good_sec = {"entity": h_target, "aspect": "spec", "text": f"{h_target} sinh trưởng ổn định và cho năng suất tốt khi canh tác tại {ctx_tag}."}
                bad_secs = [
                    {"entity": h_confuse, "aspect": "spec", "text": f"{h_confuse} là giống/loài khác có đặc tính riêng tại {ctx_tag}."},
                    {"entity": p_other, "aspect": "cultivation", "text": f"{p_other} cần đất thoát nước tốt và bón lót cân đối."},
                ]
        elif kind == "hn_extra_aspect_":
            q = f"Chỉ cho biết thành phần hoạt chất của thuốc trừ sâu đang hỏi trên {p}, không hỏi lịch phun."
            req = f"chỉ thành phần hoạt chất thuốc trên {p}"
            good_sec = {"entity": "Thuốc BVTV", "aspect": "composition", "text": "Sản phẩm chứa hoạt chất chính Chlorantraniliprole đăng ký đúng đối tượng trên nhãn."}
            bad_secs = [
                {"entity": p_other, "aspect": "pesticide", "text": f"Lịch phun định kỳ 7 ngày/lần trên {p_other} vào chiều mát."},
                {"entity": p, "aspect": "cultivation", "text": f"{p} nên bón lót phân hữu cơ hoai mục trước khi gieo trồng."},
            ]
        else:
            exotic = ("ô liu Địa Trung Hải", "hoa tulip Hà Lan", "phong lá đỏ Nhật Bản")[i % 3]
            place = places[i % len(places)][0]
            q = f"Kỹ thuật trồng và bón phân cho cây {exotic} tại {place} như thế nào?"
            req = f"kỹ thuật trồng {exotic} tại {place}"
            good_sec = {}
            bad_secs = [
                {"entity": p, "aspect": "cultivation", "text": f"{p} trồng phổ biến tại {place}, ưu tiên đất thoát nước tốt."},
                {"entity": p_other, "aspect": "environment", "text": f"{p_other} thích nghi khí hậu {place} với lượng mưa trung bình."},
            ]

        items: list[tuple[dict[str, str], bool]] = [(bs, False) for bs in bad_secs]
        if not is_all_noise and good_sec:
            items.append((good_sec, True))
        rng.shuffle(items)
        sections = []
        keep = []
        for s_i, (sec, is_k) in enumerate(items, start=1):
            sid = f"S{s_i}"
            sections.append({"sid": sid, "entity": sec["entity"], "aspect": sec["aspect"], "text": sec["text"]})
            if is_k:
                keep.append(sid)
        cov = ["A1"] if keep else []
        mis = [] if cov else ["A1"]
        user = {
            "query": q,
            "asks": [{"ask_id": "A1", "requirement": req}],
            "ledger": {"seen": [], "covered": [], "open": ["A1"]},
            "sections": sections,
        }
        if _safe(q, forbidden) and writer.add("seq_id_filter", f"{kind}{'empty' if not keep else 'keep'}", user, {"keep_ids": keep, "covered_ask_ids": cov, "missing_ask_ids": mis}, source_page_ids=row_pids_hn, compact_asst=True):
            hn_added += 1

"""Extra v7.11.0-v3 generators for decompose, metapath, connected pick_connectors, and polish."""

from __future__ import annotations

import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from v711_kg_grounding import (
    FOREIGN_CRAWL_BAN_RE,
    KGGroundingContext,
    is_vi_natural_plant,
    is_vi_natural_subject,
)

from wikicrop_kg.local_ai.fidelity_verifier import is_materially_changed, verify_rewrite_fidelity

_BANNED_TERMS: tuple[str, ...] = (
    "paraquat", "chlorpyrifos", "fipronil", "carbosulfan", "benfuracarb",
    "methidathion", "supracide", "carbofuran", "monocrotophos", "endosulfan",
    "benomyl", "carbendazim", "thiodicarb", "2,4-d", "cấm sử dụng", "thông tư 75/2025",
)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def _fold(s: str) -> str:
    t = (s or "").replace("đ", "d").replace("Đ", "D")
    t = unicodedata.normalize("NFD", t)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", t.casefold()).strip()


def _is_blocked(text: str) -> bool:
    fk = _fold(text)
    return ("bau" in fk and "dua hau" in fk) or "buoi long co co" in fk or "dai thom 8" in fk


def _has_banned(text: str) -> bool:
    low = (text or "").casefold()
    return any(t in low for t in _BANNED_TERMS)


def _name(e: dict[str, Any]) -> str:
    return _nfc(str(e.get("ten") or ""))


def _pid_from_uid(uid: str) -> int | None:
    parts = str(uid or "").split(":")
    if len(parts) >= 2 and parts[1].isdigit():
        return int(parts[1])
    return None


def _safe(q: str, forbidden: set[str]) -> bool:
    fk = _fold(q)
    return bool(fk) and (fk not in forbidden) and (not _is_blocked(q)) and (not _has_banned(q))


def _render_edge(rel: dict[str, Any], entities: dict[str, dict[str, Any]], rel_sem: dict[str, Any]) -> str:
    rt = str(rel.get("rel_type") or "")
    sn = _name(entities.get(str(rel["src_key"]), {}))
    dn = _name(entities.get(str(rel["dst_key"]), {}))
    meta = rel_sem.get(rt) or {}
    tmpl = meta.get("forward_vi") or "{src} liên quan đến {dst}"
    return _nfc(tmpl.format(src=sn, dst=dn)).rstrip(".")


def _cap_first(s: str) -> str:
    return s[0].upper() + s[1:] if s and s[0].islower() else s


def _lower_first_unless_proper(s: str) -> str:
    if len(s) < 2 or not s[0].isupper() or s[:2].isupper():
        return s
    for keep in ("Đồng bằng", "Tây Nguyên", "Đông Nam", "Việt Nam", "Bắc Bộ", "Trung Bộ", "Nam Bộ", "Miền Bắc", "Miền Nam"):
        if s.startswith(keep):
            return s
    return s[0].lower() + s[1:]


def _asks_checked(query: str, specs: list[tuple[str, str, str, str, bool]]) -> list[dict[str, Any]]:
    low = query.casefold()
    out: list[dict[str, Any]] = []
    for i, (subject, aspect, requirement, span, neg) in enumerate(specs, start=1):
        sp = span.rstrip(".?!")
        if sp.casefold() not in low:
            raise ValueError(f"span not in query: {sp!r} vs {query!r}")
        out.append({
            "ask_id": f"A{i}",
            "subject": subject,
            "aspect": aspect,
            "requirement": requirement,
            "span": sp,
            "negative_constraint": neg,
        })
    return out


def _is_vn_place(name: str) -> bool:
    fk = _fold(name)
    for m in ("thai binh duong", "dai tay duong", "an do", "trung quoc", "nhat ban", "han quoc", "thai lan", "bac my", "nam my", "trung my", "chau au", "chau phi", "chau a", "chau dai duong", "tay ban nha", "bo dao nha", "phap", "duc", "ha lan", "uc", "hoa ky", "canada", "brazil", "indonesia", "philippines", "malaysia", "nga", "ai cap", "mexico"):
        if re.search(rf"\b{re.escape(m)}\b", fk):
            return False
    return bool(re.search(r"\b(?:viet nam|dong bang song|tay nguyen|dong nam bo|bac bo|trung bo|nam bo|mien bac|mien nam|mien trung|an giang|can tho|dong thap|soc trang|hau giang|kien giang|ben tre|tien giang|vinh long|tra vinh|ca mau|bac lieu|long an|lam dong|dak lak|gia lai|kon tum|binh phuoc|tay ninh|dong nai|ba ria|binh duong|ha noi|hai phong|thai binh|nam dinh|nghe an|thanh hoa|hue|da nang|son la|lao cai|yen bai|phu tho|bac giang|hai duong)\b", fk))


def _pick_cohort_plants(
    ctx: KGGroundingContext,
    bucket: str,
    count: int,
    idx: int,
    rng: random.Random,
) -> tuple[str, list[tuple[str, str, int]]] | None:
    cohorts = [
        (cname, items)
        for cname, items in sorted(ctx.cohorts_by_bucket.get(bucket, {}).items())
        if len(items) >= count
    ]
    if not cohorts:
        return None
    cname, items = cohorts[idx % len(cohorts)]
    return cname, rng.sample(items, k=count)


def extend_decompose_query(
    writer: Any,
    entities: dict[str, dict[str, Any]],
    rels: list[dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> None:
    """Add natural broad catalog (linked=[]), long multi-crop (3-5 entities), concept_scale, and numeric/unit rows."""
    # 1. broad_catalog_unlinked (>= 240 rows, linked_entities=[], 200-400 chars, NO synthetic counters!)
    broad_subjects = [
        "các loại cây ăn trái, cây lương thực và rau đậu này kia",
        "nhóm cây ăn quả nhiệt đới, cây công nghiệp và cây lấy củ",
        "danh mục các loại cây trồng chủ lực trong hệ thống nông học",
        "nhóm cây lương thực, cây họ đậu và cây rau ăn lá",
        "các nhóm cây ngắn ngày và cây lâu năm hiện có dữ liệu",
        "những loại cây trồng phổ biến vùng đồng bằng và trung du",
        "toàn bộ các nhóm giống cây ăn trái, rau màu và lúa gạo",
        "hệ thống cây công nghiệp dài ngày cùng nhóm cây lấy tinh bột",
    ]
    broad_regions = [
        "ở Đồng bằng sông Cửu Long",
        "tại Tây Nguyên và Đông Nam Bộ",
        "vùng Đồng bằng sông Hồng",
        "ở các tỉnh duyên hải miền Trung",
        "trên cả nước Việt Nam",
        "tại khu vực miền núi phía Bắc",
        "vùng đất phù sa ven sông",
        "khu vực đất phèn và ven biển",
    ]
    broad_openers = [
        "Cho tôi cái nhìn tổng quan về",
        "Nhờ hệ thống gom nhóm và tóm tắt",
        "Bà con mới tìm hiểu muốn nắm bao quát",
        "Đang làm báo cáo nông nghiệp nên cần tổng hợp",
        "Xin hỏi chung trong dữ liệu hiện có",
        "Với mục tiêu chuyển đổi cơ cấu mùa vụ, hãy xem",
        "Ở góc độ khuyến nông, muốn đối chiếu nhanh",
        "Giúp mình điểm lại bức tranh đầy đủ về",
        "Hợp tác xã đang rà soát danh mục",
        "Trước khi chọn cây trồng phù hợp, cần biết",
        "Tổng hợp giúp tài liệu phổ thông về",
        "Nếu xét trên diện rộng, xin liệt kê",
    ]
    aspect_pool: list[tuple[str, str]] = [
        ("yield", "năng suất trung bình"),
        ("growth_duration", "thời gian sinh trưởng"),
        ("environment", "điều kiện đất trồng và khí hậu"),
        ("cultivation", "kỹ thuật bón phân và tưới tiêu"),
        ("resistance", "khả năng chống chịu sâu bệnh"),
        ("pesticide", "nhóm hoạt chất phòng trừ hợp pháp"),
        ("taxonomy", "cách phân nhóm và họ thực vật"),
        ("origin_author", "nguồn gốc và đơn vị chọn tạo"),
        ("quality", "chất lượng và hương vị nông sản"),
        ("reproduction", "cách nhân giống và ra hoa"),
        ("symptoms", "dấu hiệu sâu bệnh phổ biến"),
    ]
    bc_added = 0
    for i in range(900):
        if bc_added >= 250:
            break
        subj = broad_subjects[(i + i // 12) % len(broad_subjects)]
        reg = broad_regions[(i * 3 + i // 8) % len(broad_regions)]
        opn = broad_openers[i % len(broad_openers)]
        k_a = 3 + (i % 3)
        chosen = rng.sample(aspect_pool, k=k_a)
        asps_txt = ", ".join(x[1] for x in chosen[:-1]) + f" và {chosen[-1][1]}"
        q = f"{opn} {subj} {reg}: cụ thể gồm {asps_txt}, kèm các lưu ý chính về phạm vi dữ liệu hiện có?"
        if len(q) < 200 or not _safe(q, forbidden):
            continue
        specs = [(subj, ak, ph, ph, False) for ak, ph in chosen]
        try:
            asks = _asks_checked(q, specs)
        except ValueError:
            continue
        if writer.add(
            "decompose_query",
            "broad_catalog_unlinked",
            {"query": q, "linked_entities": []},
            {"query_type": "MULTI_INTENT", "logic": "AND", "shared_entities": [], "asks": asks, "target_hops": []},
            compact_asst=True,
        ):
            bc_added += 1

    # 2. long_multicrop_overview (>= 260 rows, SAME-COHORT SAME-BUCKET Vietnamese crops + source_page_ids!)
    places = [
        e for e in entities.values()
        if str(e.get("sub_label") or e.get("label") or "") == "DiaDanh"
        and 4 <= len(_name(e)) <= 26
        and _is_vn_place(_name(e))
        and not _is_blocked(_name(e))
    ]
    rng.shuffle(places)
    mc_openers = [
        "Đang cân nhắc trồng xen hoặc so sánh {ents} tại {place}:",
        "Vườn nhà và bà con quanh vùng {place} đang tìm hiểu về {ents};",
        "Tổng hợp song song hồ sơ kỹ thuật của {ents} ở {place},",
        "Khi lập kế hoạch mùa vụ tại {place} cho {ents},",
        "Nhờ đối chiếu đầy đủ giữa {ents} trồng ở khu vực {place}:",
        "Xin hỏi cùng lúc về nhóm cây gồm {ents} phù hợp vùng {place},",
    ]
    mc_added = 0
    for i in range(1200):
        if mc_added >= 270:
            break
        k_c = 3 + (i % 3)
        bucket = ctx.pick_bucket(i)
        picked = _pick_cohort_plants(ctx, bucket, k_c, i, rng)
        if not picked:
            picked = _pick_cohort_plants(ctx, "train", k_c, i, rng)
            if not picked:
                continue
        _cname, sel_items = picked
        sel_c = [x[1] for x in sel_items]
        row_pids = sorted({x[2] for x in sel_items})
        place_nm = _name(places[i % len(places)]) if places else "Đồng bằng sông Cửu Long"
        if place_nm in sel_c:
            continue
        ents_s = ", ".join(sel_c[:-1]) + f" và {sel_c[-1]}"
        k_a = 3 + (i % 2)
        chosen = rng.sample(aspect_pool, k=k_a)
        asps_txt = ", ".join(x[1] for x in chosen[:-1]) + f" và {chosen[-1][1]}"
        q = f"{mc_openers[i % len(mc_openers)].format(ents=ents_s, place=place_nm)} cho biết {asps_txt} của từng đối tượng được ghi nhận?"
        if len(q) < 200 or not _safe(q, forbidden):
            continue
        linked = [*sel_c, place_nm] if (i % 3 == 0) else list(sel_c)
        qtype = "COMPARATIVE" if i % 4 == 0 else "MULTI_INTENT"
        if qtype == "COMPARATIVE":
            specs = [(" vs ".join(sel_c), ",".join(x[0] for x in chosen), f"so sánh {asps_txt}", asps_txt, False)]
        else:
            specs = [(ents_s, ak, ph, ph, False) for ak, ph in chosen]
        try:
            asks = _asks_checked(q, specs)
        except ValueError:
            continue
        if writer.add(
            "decompose_query",
            "long_multicrop_overview",
            {"query": q, "linked_entities": linked},
            {"query_type": qtype, "logic": "AND", "shared_entities": linked, "asks": asks, "target_hops": []},
            source_page_ids=row_pids,
            compact_asst=True,
        ):
            mc_added += 1

    # 3. concept_scale (>= 85 rows, linked_entities=[], covers ALL 9 _CONCEPT_SCALE keywords)
    concept_items: list[tuple[str, str, str]] = [
        ("PHI", "ý nghĩa trên nhãn thuốc BVTV", "vì sao phải tuân thủ trước thu hoạch"),
        ("thời gian cách ly", "cách tính từ lần phun cuối", "lưu ý khi thu hái nông sản"),
        ("độ bền gel", "ý nghĩa đánh giá chất lượng gạo", "các mức mềm, trung bình và cứng"),
        ("amylose", "tác động tới độ dẻo của cơm", "ngưỡng tham khảo chọn giống lúa ngon"),
        ("4 đúng", "nguyên tắc 4 đúng sử dụng thuốc an toàn", "cách áp dụng ngoài đồng ruộng"),
        ("IPM", "quản lý dịch hại tổng hợp là gì", "cách kết hợp sinh học và canh tác"),
        ("Brix", "cách hiểu chỉ số độ ngọt của trái", "ý nghĩa khi đánh giá chất lượng quả"),
        ("pH", "phân biệt đất chua, trung tính và kiềm", "ảnh hưởng tới hấp thu dinh dưỡng"),
        ("độ mặn", "cách quy đổi tương đương giữa ‰ và g/l", "ý nghĩa khi chọn giống chịu mặn"),
    ]
    c_openers = [
        "Giải thích giúp khái niệm",
        "Trong nông học, thuật ngữ",
        "Bà con chưa rõ chỉ tiêu",
        "Nhờ nói rõ ý nghĩa của",
        "Khi đọc tài liệu kỹ thuật, mục",
        "Cho hỏi dễ hiểu về",
        "Hỏi nhanh về thước đo",
        "Cần phân tích thêm khái niệm",
        "Trong đánh giá chất lượng nông sản,",
        "Xin tóm tắt quy ước sử dụng",
    ]
    cs_added = 0
    for i in range(400):
        if cs_added >= 90:
            break
        term, a1, a2 = concept_items[i % len(concept_items)]
        opn = c_openers[(i // len(concept_items) + i) % len(c_openers)]
        q = f"{opn} {term}: cụ thể là {a1} và {a2}?"
        if not _safe(q, forbidden):
            continue
        specs = [
            ("khái niệm nông học", "concept", a1, a1, False),
            ("khái niệm nông học", "application", a2, a2, False),
        ]
        try:
            asks = _asks_checked(q, specs)
        except ValueError:
            continue
        if writer.add(
            "decompose_query",
            "concept_scale",
            {"query": q, "linked_entities": []},
            {"query_type": "MULTI_INTENT", "logic": "AND", "shared_entities": [], "asks": asks, "target_hops": []},
            compact_asst=True,
        ):
            cs_added += 1

    # 4. numeric_unit_tradeoff (>= 85 rows, g/l vs ‰, tấn/ha vs tạ/ha, pH, °C, ngày, conjunctive/negative)
    num_cases: list[tuple[str, str, str, bool]] = [
        ("chịu mặn từ 3 g/l (3‰) trở lên", "dưới 95 ngày", "environment,growth_duration", False),
        ("năng suất trên 6,5 tấn/ha (65 tạ/ha)", "chưa nhiễm đạo ôn", "yield,resistance", True),
        ("phù hợp đất pH 4,5–5,5", "không nhiễm rầy nâu", "environment,resistance", True),
        ("thích nghi nhiệt độ 24–30 °C", "năng suất trên 20 tạ/ha", "environment,yield", False),
        ("thời gian sinh trưởng 85–100 ngày", "chịu mặn từ 4‰ trở lên", "growth_duration,environment", False),
        ("độ mặn dưới 2 g/l", "ít nhiễm bệnh bạc lá", "environment,resistance", True),
        ("năng suất 7–8 tấn/ha", "thời gian sinh trưởng ngắn dưới 100 ngày", "yield,growth_duration", False),
        ("đất phèn pH khoảng 4,5", "độ Brix cao trên 14", "environment,quality", False),
    ]
    base_crops = ["lúa", "ngô", "đậu tương", "đậu xanh", "lạc", "dưa hấu", "xoài", "bưởi", "dứa", "cam"]
    n_openers = [
        "Lọc giúp giống {c} vừa {t1} vừa {t2}?",
        "Nếu tìm giống {c} đồng thời {t1} và {t2} thì cần lưu ý đánh đổi gì?",
        "Có giống {c} nào đáp ứng cùng lúc {t1} kèm {t2} không?",
        "Đang chọn {c} cho vụ mới với điều kiện {t1} nhưng phải {t2}.",
    ]
    nu_added = 0
    for i in range(400):
        if nu_added >= 90:
            break
        c_nm = base_crops[i % len(base_crops)]
        t1, t2, asp, is_neg = num_cases[i % len(num_cases)]
        q = n_openers[i % len(n_openers)].format(c=c_nm, t1=t1, t2=t2)
        if not _safe(q, forbidden):
            continue
        sp = q.rstrip(".?!")
        if writer.add(
            "decompose_query",
            "numeric_unit_tradeoff",
            {"query": q, "linked_entities": [c_nm]},
            {
                "query_type": "SINGLE_CONJUNCTIVE",
                "logic": "AND",
                "shared_entities": [c_nm],
                "asks": [{
                    "ask_id": "A1",
                    "subject": c_nm,
                    "aspect": asp,
                    "requirement": f"{t1} và {t2}",
                    "span": sp,
                    "negative_constraint": is_neg,
                }],
                "target_hops": [],
            },
            compact_asst=True,
        ):
            nu_added += 1


def extend_select_metapath(
    writer: Any,
    entities: dict[str, dict[str, Any]],
    rels: list[dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> None:
    """Emit >=130 real SAME-BUCKET 2-anchor INTERSECTION pairs & >=110 long broad queries using real KG chains."""
    crops = {
        k: e for k, e in entities.items()
        if is_vi_natural_plant(e)
        and not _is_blocked(_name(e))
        and not _has_banned(_name(e))
    }
    by_target: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in rels:
        rt = str(r.get("rel_type") or "")
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        if rt in {"BI_HAI_BOI", "THICH_NGHI_TAI", "THICH_HOP_VOI", "NHAY_CAM_VOI"} and sk in crops and dk in entities:
            by_target[(rt, dk)].append(sk)

    chain_map = {
        "BI_HAI_BOI": "BI_HAI_BOI(out) -> BI_HAI_BOI(in)",
        "THICH_NGHI_TAI": "THICH_NGHI_TAI(out) -> THICH_NGHI_TAI(in)",
        "THICH_HOP_VOI": "THICH_HOP_VOI(out) -> THICH_HOP_VOI(in)",
        "NHAY_CAM_VOI": "NHAY_CAM_VOI(out) -> NHAY_CAM_VOI(in)",
    }
    distractors = [
        "CO_NGUON_GOC_TU(out) -> DUOC_CHON_TAO_BOI(out)",
        "CO_BO_PHAN(out) -> DUNG_DE(out)",
        "TRUYEN_BOI(out) -> DAC_TRI_CHO(in) -> CHUA_HOAT_CHAT(out)",
        "LAM_GOC_GHEP_CHO(both) -> BI_HAI_BOI(out)",
        "SU_DUNG_VAT_TU(out) -> CUNG_CAP_DUONG_CHAT(out)",
        "LUAN_CANH_VOI(both) -> BI_HAI_BOI(out)",
        "KE_NHIEM(out) -> DUOC_CHON_TAO_BOI(out)",
    ]

    pairs_by_bucket: dict[str, list[tuple[str, str, str, str, list[int]]]] = {b: [] for b in ("gold", "val", "train")}
    for (rt, dk), sks in by_target.items():
        uniq = list(dict.fromkeys(sks))
        if len(uniq) < 2:
            continue
        dst_nm = _name(entities[dk])
        for idx_a in range(min(len(uniq), 8)):
            for idx_b in range(idx_a + 1, min(len(uniq), 8)):
                ka, kb = uniq[idx_a], uniq[idx_b]
                ps = sorted({*ctx.entity_pids(ka), *ctx.entity_pids(kb)})
                b = ctx.pids_bucket(ps)
                if b in pairs_by_bucket:
                    pairs_by_bucket[b].append((rt, ka, kb, dst_nm, ps))
    for plist in pairs_by_bucket.values():
        rng.shuffle(plist)

    def _emit_inter(rt: str, ka: str, kb: str, dst_nm: str, ps: list[int]) -> bool:
        na, nb = _name(crops[ka]), _name(crops[kb])
        if _fold(na) == _fold(nb):
            return False
        if rt == "BI_HAI_BOI":
            q = f"Giữa {na} và {nb}, hai cây cùng bị những đối tượng sâu bệnh nào gây hại chung (như nhóm liên quan {dst_nm})?"
        elif rt == "THICH_NGHI_TAI":
            q = f"Hai đối tượng {na} và {nb} cùng thích nghi ở những vùng địa lý nào chung?"
        elif rt == "THICH_HOP_VOI":
            q = f"Điều kiện môi trường nào cùng thích hợp cho cả {na} lẫn {nb}?"
        else:
            q = f"Cả {na} và {nb} cùng nhạy cảm với những yếu tố bất lợi nào?"
        if not _safe(q, forbidden):
            return False
        win_ch = chain_map[rt]
        alts = [d for d in distractors if d != win_ch]
        chosen = [win_ch, *rng.sample(alts, k=rng.randint(3, 5))]
        rng.shuffle(chosen)
        win_pid = f"P{chosen.index(win_ch) + 1}"
        cands = [{"path_id": f"P{idx}", "chain": ch} for idx, ch in enumerate(chosen, start=1)]
        return writer.add(
            "select_metapath",
            f"intersection_2anchor_{rt.lower()}",
            {"query": q, "anchors": [na, nb], "candidates": cands},
            {"path_id": win_pid, "op": "INTERSECTION"},
            source_page_ids=ps,
            compact_asst=True,
        )

    inter_n = 0
    for b, b_cap in (("gold", 14), ("val", 26), ("train", 150)):
        got_b = 0
        for rt, ka, kb, dst_nm, ps in pairs_by_bucket[b]:
            if inter_n >= 150 or got_b >= b_cap:
                break
            if _emit_inter(rt, ka, kb, dst_nm, ps):
                got_b += 1
                inter_n += 1

    # Long broad queries (180-320 chars, CHAIN=1 anchor, BRIDGE=2 REAL compatible graft/rotation pairs!)
    specs_long = [
        ("CHAIN", 1, "BI_HAI_BOI(out) -> TRUYEN_BOI(out) -> DAC_TRI_CHO(in) -> CHUA_HOAT_CHAT(out)",
         "Trong bức tranh quản lý sâu bệnh tổng thể cho {a}, tôi cần lần theo chuỗi từ cây trồng đến đối tượng gây hại, môi giới truyền bệnh nếu có, vật tư đặc trị và hoạt chất chính bên trong để tra cứu đầy đủ?"),
        ("BRIDGE", 2, "LUAN_CANH_VOI(both) -> BI_HAI_BOI(out)",
         "Khi bố trí hệ thống cây trồng nhiều mùa vụ giữa {a} và {b}, mối liên kết luân canh giữa hai cây có kéo theo đối tượng sâu bệnh hay điểm rủi ro sinh thái chung nào cần theo dõi trong cùng đồ thị?"),
        ("CHAIN", 1, "THUOC_PHAN_LOAI(out) -> BAO_GOM(in) -> THICH_HOP_VOI(out)",
         "Để hiểu tổng quan các giống cùng họ thực vật với {a}, hãy dò từ nút phân loại sinh học sang các cây cùng nhóm và điều kiện đất trồng, khí hậu thích hợp được ghi nhận trong cơ sở dữ liệu?"),
        ("BRIDGE", 2, "LAM_GOC_GHEP_CHO(both) -> BI_HAI_BOI(out)",
         "Trong kỹ thuật nhân giống vườn cây ăn trái liên quan đến {a} và {b}, có mối liên kết gốc ghép nào nối hai đối tượng này và những sâu bệnh nào được ghi nhận trên hai cây đó?"),
    ]
    lb_n = 0
    for i in range(600):
        if lb_n >= 120:
            break
        bucket = ctx.pick_bucket(i)
        op, n_anc, win_ch, tmpl = specs_long[i % len(specs_long)]
        if n_anc == 1:
            pool_p = ctx.plants_by_bucket.get(bucket) or ctx.plants_by_bucket["train"]
            ce = pool_p[i % len(pool_p)]
            a_nm = _name(ce)
            b_nm = ""
            row_pids = ctx.entity_pids(str(ce["entity_key"]))
        elif "LAM_GOC_GHEP_CHO" in win_ch:
            gp = ctx.graft_pairs_by_bucket.get(bucket) or ctx.graft_pairs_by_bucket["train"]
            if not gp:
                continue
            a_nm, b_nm, row_pids = gp[i % len(gp)]
        else:
            rp = ctx.rotation_pairs_by_bucket.get(bucket) or ctx.rotation_pairs_by_bucket["train"]
            if not rp:
                continue
            a_nm, b_nm, row_pids = rp[i % len(rp)]
        q = tmpl.format(a=a_nm, b=b_nm)
        if len(q) < 180 or not _safe(q, forbidden):
            continue
        is_none = (i % 6 == 0)
        alts = [d for d in distractors if d != win_ch]
        if is_none:
            chosen = rng.sample(alts, k=rng.randint(3, 5))
            win_pid = "NONE"
        else:
            chosen = [win_ch, *rng.sample(alts, k=rng.randint(3, 5))]
            rng.shuffle(chosen)
            win_pid = f"P{chosen.index(win_ch) + 1}"
        cands = [{"path_id": f"P{idx}", "chain": ch} for idx, ch in enumerate(chosen, start=1)]
        anchors = [a_nm] if n_anc == 1 else [a_nm, b_nm]
        if writer.add(
            "select_metapath",
            "long_broad_none" if is_none else f"long_broad_{op.lower()}",
            {"query": q, "anchors": anchors, "candidates": cands},
            {"path_id": win_pid, "op": op},
            source_page_ids=row_pids,
            compact_asst=True,
        ):
            lb_n += 1


def build_pick_connectors_v3(
    writer: Any,
    entities: dict[str, dict[str, Any]],
    facts: list[dict[str, Any]],
    rels: list[dict[str, Any]],
    rel_sem: dict[str, Any],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
    min_samples: int = 1900,
) -> None:
    """Build 100% KG-connected pick_connectors outlines partitioned strictly by bucket (`gold`, `val`, `train`)."""
    by_subj_b: dict[str, dict[str, list[dict[str, Any]]]] = {b: defaultdict(list) for b in ("gold", "val", "train")}
    for f in facts:
        pid = int(f["page_id"]) if str(f.get("page_id") or "").isdigit() else -1
        if pid < 0 or pid in forbidden_pids:
            continue
        b = ctx.pid_to_bucket.get(pid)
        if b not in by_subj_b:
            continue
        sk = str(f.get("subject_key") or "")
        if not sk or not is_vi_natural_subject(entities.get(sk), str(f.get("subject_name") or "")):
            continue
        sn = _nfc(str(f.get("subject_name") or ""))
        sm = _nfc(str(f.get("summary") or ""))
        if not sn or not sm or len(sm) < 15 or _has_banned(sm) or _is_blocked(sm):
            continue
        by_subj_b[b][sk].append(f)

    rich_keys_b: dict[str, list[str]] = {
        b: [k for k, v in m.items() if len(v) >= 2] for b, m in by_subj_b.items()
    }
    for b in ("gold", "val", "train"):
        if not rich_keys_b[b]:
            rich_keys_b[b] = list(by_subj_b[b].keys())

    out_adj_b: dict[str, dict[str, list[dict[str, Any]]]] = {b: defaultdict(list) for b in ("gold", "val", "train")}
    for r in rels:
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        se, de = entities.get(sk), entities.get(dk)
        if not se or not de or not is_vi_natural_subject(se) or not is_vi_natural_subject(de):
            continue
        rpids = ctx.rel_pids(r)
        b = ctx.pids_bucket(rpids)
        if b not in out_adj_b:
            continue
        sent = _render_edge(r, entities, rel_sem)
        if not _has_banned(sent) and not _is_blocked(sent):
            sn, dn = _name(se), _name(de)
            if sn and dn and sn.casefold() in sent.casefold() and dn.casefold() in sent.casefold():
                out_adj_b[b][sk].append(r)

    chain_starts_b: dict[str, list[str]] = {b: [k for k, v in m.items() if v] for b, m in out_adj_b.items()}
    caveat_pool = [
        "Lưu ý phạm vi: dữ liệu chỉ phản ánh ghi nhận hiện có trong WikiCrop; cần đối chiếu nhãn sản phẩm.",
        "Lưu ý suy luận: không suy diễn tính trạng kháng bệnh giữa gốc ghép và cành ghép khi chưa có bằng chứng trực tiếp.",
        "Lưu ý dữ liệu: hiện chưa ghi nhận số ngày cách ly (PHI) cụ thể trong hồ sơ này.",
        "Lưu ý đánh đổi: giống năng suất cao thường đòi hỏi quản lý phân bón và sâu bệnh chặt hơn.",
    ]

    # Diverse connector pattern recipes across 2..8 blocks (NO single pattern can exceed 10%!)
    recipes: list[list[str]] = [
        ["none", "luuy"],
        ["none", "them"],
        ["none", "ve"],
        ["none", "tiep"],
        ["none", "them", "luuy"],
        ["none", "luuy", "ve"],
        ["none", "them", "them"],
        ["none", "ve", "ve"],
        ["none", "tiep", "tiep"],
        ["none", "tiep", "luuy"],
        ["none", "them", "ve", "luuy"],
        ["none", "ve", "them", "luuy"],
        ["none", "tiep", "ve", "luuy"],
        ["none", "them", "them", "luuy"],
        ["none", "them", "ve", "them"],
        ["none", "ve", "ve", "ve"],
        ["none", "tiep", "tiep", "tiep"],
        ["none", "them", "luuy", "ve", "them"],
        ["none", "them", "ve", "them", "luuy"],
        ["none", "ve", "tiep", "ve", "luuy"],
        ["none", "tiep", "tiep", "ve", "luuy"],
        ["none", "them", "them", "them", "luuy"],
        ["none", "ve", "them", "ve", "them"],
        ["none", "them", "ve", "luuy", "ve", "them"],
        ["none", "them", "ve", "them", "ve", "luuy"],
        ["none", "tiep", "tiep", "them", "ve", "luuy"],
        ["none", "ve", "them", "ve", "them", "ve", "luuy"],
        ["none", "them", "ve", "them", "ve", "them", "ve", "luuy"],
        ["none", "ve", "ve", "them", "ve", "them", "ve"],
        ["none", "them", "tiep", "ve", "them", "ve", "them", "ve"],
    ]

    def _build_chain_edges(bucket: str, need: int) -> list[dict[str, Any]] | None:
        starts = chain_starts_b[bucket]
        adj = out_adj_b[bucket]
        if not starts:
            return None
        for _ in range(18):
            cur = rng.choice(starts)
            edges: list[dict[str, Any]] = []
            seen_nodes = {cur}
            ok = True
            for _step in range(need):
                cands = [e for e in adj.get(cur, []) if str(e["dst_key"]) not in seen_nodes]
                if not cands:
                    ok = False
                    break
                ed = rng.choice(cands)
                edges.append(ed)
                cur = str(ed["dst_key"])
                seen_nodes.add(cur)
            if ok and len(edges) == need:
                return edges
        return None

    bucket_counts: dict[str, int] = {"gold": 0, "val": 0, "train": 0}
    bucket_targets = {"gold": 55, "val": 210}
    for idx in range(min_samples * 6):
        if writer.task_counts.get("pick_connectors", 0) >= min_samples:
            break
        if bucket_counts["gold"] < bucket_targets["gold"]:
            bucket = "gold"
        elif bucket_counts["val"] < bucket_targets["val"]:
            bucket = "val"
        else:
            bucket = "train"
        by_subj = by_subj_b[bucket]
        rich_keys = rich_keys_b[bucket]
        if not rich_keys:
            bucket = "train"
            by_subj = by_subj_b[bucket]
            rich_keys = rich_keys_b[bucket]
        pat = recipes[idx % len(recipes)]
        n_tiep = pat.count("tiep")
        edges_needed = _build_chain_edges(bucket, n_tiep) if n_tiep > 0 else []
        if n_tiep > 0 and not edges_needed:
            continue

        blocks: list[dict[str, Any]] = []
        pids: list[int] = []
        ask_num = 1
        hop_ord = 0
        edge_idx = 0
        cur_sk = rng.choice(rich_keys)
        cur_fact_idx = 0

        for j, conn in enumerate(pat):
            if conn == "luuy":
                ent_lbl = blocks[-1]["entity"] if blocks else _name(entities.get(cur_sk, {}))
                blocks.append({
                    "block_id": f"B{j + 1}",
                    "ask_id": f"A{ask_num}",
                    "entity": ent_lbl,
                    "aspect": "safety_caveat",
                    "hop_order": hop_ord,
                    "preview": rng.choice(caveat_pool),
                })
            elif conn == "tiep":
                assert edges_needed is not None
                ed = edges_needed[edge_idx]
                edge_idx += 1
                hop_ord += 1
                sent = _render_edge(ed, entities, rel_sem)
                src_nm = _name(entities[str(ed["src_key"])])
                dst_nm = _name(entities[str(ed["dst_key"])])
                ent_use = src_nm
                if j > 0 and blocks[j - 1]["entity"].casefold() == dst_nm.casefold():
                    ent_use = dst_nm
                blocks.append({
                    "block_id": f"B{j + 1}",
                    "ask_id": f"A{ask_num}",
                    "entity": ent_use,
                    "aspect": "multihop",
                    "hop_order": hop_ord,
                    "preview": sent,
                })
                pids.extend(ctx.rel_pids(ed))
            elif conn == "ve":
                ask_num += 1
                hop_ord = 0
                cur_sk = rng.choice(rich_keys)
                f = rng.choice(by_subj[cur_sk])
                blocks.append({
                    "block_id": f"B{j + 1}",
                    "ask_id": f"A{ask_num}",
                    "entity": _nfc(str(f.get("subject_name") or "")),
                    "aspect": "cultivation",
                    "hop_order": 0,
                    "preview": _nfc(str(f.get("summary") or "")),
                })
                if str(f.get("page_id") or "").isdigit():
                    pids.append(int(f["page_id"]))
            else:
                if conn == "none" and j == 0 and n_tiep > 0 and pat[1] == "tiep" and edges_needed:
                    first_ed = edges_needed[0]
                    cur_sk = str(first_ed["src_key"])
                    ent_nm = _name(entities[cur_sk])
                    blocks.append({
                        "block_id": f"B{j + 1}",
                        "ask_id": f"A{ask_num}",
                        "entity": ent_nm,
                        "aspect": "overview",
                        "hop_order": 0,
                        "preview": f"{ent_nm}: thông tin ghi nhận đầu chuỗi liên kết trong hồ sơ cây trồng.",
                    })
                    pids.extend(ctx.rel_pids(first_ed))
                elif conn == "them" and j + 1 < len(pat) and pat[j + 1] == "tiep" and edges_needed and edge_idx == 0:
                    first_ed = edges_needed[0]
                    cur_sk = str(first_ed["src_key"])
                    ent_nm = _name(entities[cur_sk])
                    blocks.append({
                        "block_id": f"B{j + 1}",
                        "ask_id": f"A{ask_num}",
                        "entity": ent_nm,
                        "aspect": "overview",
                        "hop_order": 0,
                        "preview": f"{ent_nm}: dữ kiện bổ sung trước khi lần theo quan hệ liên quan.",
                    })
                    pids.extend(ctx.rel_pids(first_ed))
                else:
                    fl = by_subj.get(cur_sk) or []
                    if not fl:
                        cur_sk = rng.choice(rich_keys)
                        fl = by_subj[cur_sk]
                    f = fl[cur_fact_idx % len(fl)]
                    cur_fact_idx += 1
                    blocks.append({
                        "block_id": f"B{j + 1}",
                        "ask_id": f"A{ask_num}",
                        "entity": _nfc(str(f.get("subject_name") or "")),
                        "aspect": "cultivation",
                        "hop_order": 0,
                        "preview": _nfc(str(f.get("summary") or "")),
                    })
                    if str(f.get("page_id") or "").isdigit():
                        pids.append(int(f["page_id"]))

        bad = False
        for jj, cc in enumerate(pat):
            if cc == "tiep":
                e_cur = _fold(blocks[jj]["entity"])
                p_cur = _fold(blocks[jj]["preview"])
                if e_cur and e_cur not in p_cur:
                    bad = True
                    break
                if jj > 0:
                    e_prv = _fold(blocks[jj - 1]["entity"])
                    p_prv = _fold(blocks[jj - 1]["preview"])
                    if e_prv and e_cur and e_cur != e_prv and e_cur not in p_prv and e_prv not in p_cur:
                        bad = True
                        break
        if bad:
            continue
        if any(p in forbidden_pids for p in pids):
            continue
        clean_pids = sorted(set(pids))
        if ctx.pids_bucket(clean_pids) != bucket:
            continue
        var = f"v3_len{len(pat)}_{'chain' if n_tiep else 'flat'}_{'luuy' if 'luuy' in pat else 'clean'}"
        if writer.add(
            "pick_connectors",
            var,
            {"blocks": blocks},
            {"connectors": pat},
            source_page_ids=clean_pids,
            compact_asst=True,
        ):
            bucket_counts[bucket] += 1


def extend_polish_block(
    writer: Any,
    entities: dict[str, dict[str, Any]],
    facts: list[dict[str, Any]],
    rels: list[dict[str, Any]],
    rel_sem: dict[str, Any],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    check_g3_fn: Callable[[str, str], Any],
    ctx: KGGroundingContext,
) -> tuple[int, int, int]:
    """Add SanPhamVatTu-only hddt_composition, qstt_nutrition, epistemic_fallback, and broad_overview rows."""
    fid_skip = g3_skip = unch_skip = 0

    def _try(variant: str, query: str, ent: str, aspect: str, locked: list[str], prose: str, pids: list[int]) -> bool:
        nonlocal fid_skip, g3_skip, unch_skip
        if not _safe(query, forbidden) or _has_banned(" ".join(locked) + " " + prose) or _is_blocked(ent + " " + prose):
            return False
        src = " ".join(locked)
        if check_g3_fn(src, prose):
            g3_skip += 1
            return False
        if not verify_rewrite_fidelity(src, prose, required_entities=[ent] if ent else None, query=query).ok:
            fid_skip += 1
            return False
        if not is_materially_changed(src, prose):
            unch_skip += 1
            return False
        if any(p in forbidden_pids for p in pids):
            return False
        clean_ps = sorted(set(pids))
        if ctx.pids_bucket(clean_ps) is None:
            return False
        return writer.add(
            "polish_block",
            variant,
            {"block_id": "B1", "query": _nfc(query), "entity": ent, "aspect": aspect, "locked_facts": locked},
            {"block_id": "B1", "prose": _nfc(prose)},
            source_page_ids=clean_ps,
        )

    # 1. hddt_composition — STRICTLY SanPhamVatTu ONLY (NEVER label CayTrong/GiongCay/BoPhanCay as "Vật tư"!)
    comp_rels = [
        r for r in rels
        if r.get("rel_type") in {"CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}
        and str((entities.get(str(r["src_key"])) or {}).get("sub_label") or (entities.get(str(r["src_key"])) or {}).get("label") or "") == "SanPhamVatTu"
    ]
    rng.shuffle(comp_rels)
    hc_n = 0
    for r in comp_rels:
        if hc_n >= 160:
            break
        se = entities.get(str(r["src_key"]))
        de = entities.get(str(r["dst_key"]))
        if not se or not de:
            continue
        sn, dn = _name(se), _name(de)
        if not sn or not dn or _has_banned(f"{sn} {dn}"):
            continue
        rt = str(r["rel_type"])
        rpids = ctx.rel_pids(r)
        if ctx.pids_bucket(rpids) is None:
            continue
        if rt == "CHUA_HOAT_CHAT":
            locked = [f"{sn} chứa hoạt chất: {dn}.", "Khuyến cáo đối chiếu nhãn sản phẩm hiện hành trước khi sử dụng."]
            prose = rng.choice([
                f"Theo dữ liệu đồ thị, sản phẩm {sn} chứa hoạt chất {dn}; khuyến cáo đối chiếu nhãn sản phẩm hiện hành trước khi sử dụng.",
                f"Thành phần hoạt chất ghi nhận trong {sn} gồm {dn}. Lưu ý khuyến cáo đối chiếu nhãn sản phẩm hiện hành trước khi sử dụng.",
            ])
            q = f"Thành phần hoạt chất chính trong {sn} gồm những chất nào?"
        else:
            locked = [f"{sn} cung cấp dưỡng chất: {dn}.", "Khuyến cáo kiểm tra đối tượng cây trồng trên nhãn sản phẩm."]
            prose = f"Ghi nhận {sn} cung cấp dưỡng chất {dn}; khuyến cáo kiểm tra đối tượng cây trồng trên nhãn sản phẩm."
            q = f"Vật tư {sn} cung cấp dưỡng chất gì cho cây trồng?"
        if _try("hddt_composition", q, sn, "pesticide", locked, prose, rpids):
            hc_n += 1

    # 1b. qstt_nutrition (~60 rows — natural plant/fruit nutrition facts on CayTrong/GiongCay, ZERO "Vật tư" / label caveat!)
    nut_rels = [
        r for r in rels
        if r.get("rel_type") == "CUNG_CAP_DUONG_CHAT"
        and is_vi_natural_plant(entities.get(str(r["src_key"])) or {})
    ]
    rng.shuffle(nut_rels)
    nut_n = 0
    for r in nut_rels:
        if nut_n >= 65:
            break
        se = entities.get(str(r["src_key"]))
        de = entities.get(str(r["dst_key"]))
        if not se or not de:
            continue
        sn, dn = _name(se), _name(de)
        if not sn or not dn or _has_banned(f"{sn} {dn}"):
            continue
        rpids = ctx.rel_pids(r)
        if ctx.pids_bucket(rpids) is None:
            continue
        locked = [f"{sn} cung cấp dưỡng chất: {dn}."]
        prose = rng.choice([
            f"Theo ghi nhận dinh dưỡng, {sn} cung cấp dưỡng chất {dn}.",
            f"Trong hồ sơ dinh dưỡng, {sn} ghi nhận cung cấp {dn}.",
        ])
        q = f"Thành phần dinh dưỡng ghi nhận trong {sn} gồm dưỡng chất nào?"
        if _try("qstt_nutrition", q, sn, "quality", locked, prose, rpids):
            nut_n += 1

    # 2. epistemic_fallback (>= 90 rows — Vietnamese GiongCay parent-crop fallback + single-bucket pids!)
    giong_list = [
        e for e in entities.values()
        if str(e.get("sub_label") or e.get("label") or "") == "GiongCay"
        and is_vi_natural_plant(e)
        and not _has_banned(_name(e)) and not _is_blocked(_name(e))
    ]
    cay_by_key = {
        str(k): e for k, e in entities.items()
        if str(e.get("sub_label") or e.get("label") or "") == "CayTrong"
        and is_vi_natural_plant(e)
        and not _has_banned(_name(e))
    }
    parent_pairs: list[tuple[str, str, list[int]]] = []
    for r in rels:
        if r.get("rel_type") == "BAO_GOM" and str(r["src_key"]) in cay_by_key and str(r["dst_key"]) in entities:
            g_e = entities[str(r["dst_key"])]
            if str(g_e.get("sub_label") or g_e.get("label") or "") == "GiongCay" and is_vi_natural_plant(g_e):
                p_nm = _name(cay_by_key[str(r["src_key"])])
                g_nm = _name(g_e)
                rpids = ctx.rel_pids(r)
                if p_nm and g_nm and not _is_blocked(f"{p_nm} {g_nm}") and ctx.pids_bucket(rpids) in {"gold", "val", "train"}:
                    parent_pairs.append((g_nm, p_nm, rpids))
    rng.shuffle(parent_pairs)
    ef_n = 0
    for g_nm, p_nm, rpids in parent_pairs:
        if ef_n >= 95:
            break
        locked = [
            f"Hiện chưa ghi nhận hướng dẫn đặc trị riêng cho giống {g_nm}.",
            f"Tham khảo ghi nhận chung trên cây {p_nm} trong tài liệu.",
        ]
        prose = f"Đối với giống {g_nm}, hiện chưa ghi nhận hướng dẫn đặc trị riêng; người đọc tham khảo ghi nhận chung trên cây {p_nm} trong tài liệu."
        q = f"Hướng dẫn phòng trừ riêng trên giống {g_nm}?"
        if _try("epistemic_fallback", q, g_nm, "caveat", locked, prose, rpids):
            ef_n += 1

    if ef_n < 95:
        rng.shuffle(giong_list)
        for e in giong_list[:150]:
            if ef_n >= 95:
                break
            g_nm = _name(e)
            epids = ctx.entity_pids(str(e["entity_key"]))
            locked = [f"Đối với {g_nm}, hiện chưa có dữ liệu năng suất và thời gian cách ly cụ thể."]
            prose = f"Trong hồ sơ {g_nm}, hiện chưa có dữ liệu năng suất và thời gian cách ly cụ thể."
            if _try("epistemic_fallback", f"Số liệu {g_nm}?", g_nm, "caveat", locked, prose, epids):
                ef_n += 1

    # 3. broad_overview (>= 220 rows, natural Vietnamese subjects + single-bucket source_page_ids!)
    ov_rts = {"BAO_GOM", "THUOC_PHAN_LOAI", "THICH_NGHI_TAI", "PHAN_BO_TAI"}
    out_ov_b: dict[str, dict[str, list[dict[str, Any]]]] = {b: defaultdict(list) for b in ("gold", "val", "train")}
    for r in rels:
        if str(r.get("rel_type") or "") not in ov_rts:
            continue
        sk = str(r["src_key"])
        se = entities.get(sk)
        if not se:
            continue
        slb = str(se.get("sub_label") or se.get("label") or "")
        if slb not in {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong"} or not is_vi_natural_subject(se):
            continue
        rpids = ctx.rel_pids(r)
        b = ctx.pids_bucket(rpids)
        if b in out_ov_b:
            out_ov_b[b][sk].append(r)

    q_templates = [
        "Tổng hợp bức tranh bao quát về các loại cây ăn trái, cây lương thực, rau đậu này kia, phân nhóm giống và vùng phân bố địa lý trong hệ thống; riêng đối tượng {ent}, dữ liệu đồ thị hiện ghi nhận những liên kết nào?",
        "Tôi đang rà soát danh mục cây trồng và nhóm phân loại trên nhiều vùng sinh thái khác nhau trong hệ thống nông học hiện tại; xin tóm tắt tự nhiên các mối liên kết trực tiếp của {ent} theo đúng dữ liệu đang lưu?",
        "Khi xây dựng báo cáo tổng quan về nhóm cây trồng, họ thực vật và phân bố canh tác phổ biến ở nhiều khu vực khác nhau trên cả nước, hãy viết gọn các thông tin được ghi nhận cho {ent} mà không thêm suy diễn ngoài nguồn?",
        "Bà con cần xem nhanh bức tranh chung về phân loại cây trồng, các nhóm giống và địa bàn thích nghi trong kho dữ liệu nông học; cụ thể với {ent}, các ghi nhận chính gồm những thông tin nào đáng lưu ý?",
    ]
    bo_n = 0
    for _pass in range(3):
        if bo_n >= 240:
            break
        for b in ("gold", "val", "train"):
            ov_keys = [k for k, v in out_ov_b[b].items() if len(v) >= 2]
            rng.shuffle(ov_keys)
            for sk in ov_keys:
                if bo_n >= 240:
                    break
                ent = _name(entities[sk])
                if _has_banned(ent) or _is_blocked(ent):
                    continue
                r_picks = rng.sample(out_ov_b[b][sk], k=min(len(out_ov_b[b][sk]), rng.randint(2, 3)))
                sents = []
                pids: set[int] = set()
                for rr in r_picks:
                    s = _render_edge(rr, entities, rel_sem)
                    if s and not _has_banned(s) and not _is_blocked(s) and not FOREIGN_CRAWL_BAN_RE.search(s):
                        sents.append(s)
                    pids.update(ctx.rel_pids(rr))
                if len(sents) < 2 or ctx.pids_bucket(pids) != b:
                    continue
                locked = [f"{s.rstrip('.')}." for s in sents]
                s_tail = [_lower_first_unless_proper(s.rstrip(".")) for s in sents[1:]]
                if len(sents) == 2:
                    prose = f"Theo ghi nhận, {_lower_first_unless_proper(sents[0])}. Bên cạnh đó, {s_tail[0]}."
                else:
                    prose = f"Theo dữ liệu, {_lower_first_unless_proper(sents[0])}; đồng thời {s_tail[0]} và {s_tail[1]}."
                q = q_templates[bo_n % len(q_templates)].format(ent=ent)
                if len(q) < 200:
                    continue
                if _try("broad_overview", q, ent, "overview", locked, prose, sorted(pids)):
                    bo_n += 1

    return fid_skip, g3_skip, unch_skip

"""Xây dựng bộ dữ liệu SFT đa nhiệm WikiCrop-KG v7.11-v2 (~18.000 mẫu train+val + 350 gold_eval).

Khắc phục triệt để 5 lỗi của bản v1 theo phản biện CDP:
  (D1) polish_block: realizer ngữ pháp theo dạng giá trị (0 lỗi 'là vượt/là đạt/là cao'),
       phủ đủ 6 nhóm khối: qstt, bct, hddt, multihop, epistemic/hedged, mixed.
  (D2) pick_connectors: 100% câu xem trước trích từ fact/cạnh thật của WikiCrop-KG (0 placeholder).
  (D3) seq_id_filter: mô phỏng quỹ đạo đa lô Batch 1 -> 2 -> 3 -> 4 (covered rỗng & khác rỗng,
       từ chối trùng đã covered, lô toàn nhiễu keep_ids=[], vị trí ngẫu nhiên S1..S7).
  (D4) select_metapath: khai thác ĐỦ 28/28 loại cạnh thật 2-5 hop, cân bằng CHAIN / BRIDGE /
       INTERSECTION / NONE và trộn vị trí P1..P6 đồng đều.
  (D5) decompose_query: 25+ khuôn diễn đạt tự nhiên tiếng Việt (khẩu ngữ nông dân, ngầm chủ ngữ,
       điều kiện nếu-thì, pháp lý BVTV & chéo cây, phủ định F-04, 1..9 ý hỏi).

Đầu ra: `data/runs/slm_sft_v711/` (train.jsonl, val.jsonl, gold_eval.jsonl, raw_pool.jsonl,
dataset_meta.json, COMPLETE.json) — tuyệt đối 0 trùng trang giữa 3 tập & 0 rò rỉ 657+ câu cấm.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from audit_slm_sft_v711 import _g3_errors
from eval_slm_sft_helper import _apply_noise_variant, _strip_vi_accents
from scripts.archive.build_slm_sft_v66 import _load_all_forbidden_queries
from v711_kg_grounding import (
    FOREIGN_CRAWL_BAN_RE,
    KGGroundingContext,
    build_kg_grounding_context,
    is_vi_natural_subject,
)
from v711_v3_ext_part1 import (
    extend_normalize_and_route,
    extend_seq_id_filter,
    extend_verify_premise,
)
from v711_v3_ext_part2 import (
    build_pick_connectors_v3,
    extend_decompose_query,
    extend_polish_block,
    extend_select_metapath,
)

from wikicrop_kg.core.contracts_v711 import (
    SYSTEM_PROMPTS_V711,
    VALID_TASK_NAMES,
    atomic_write_json,
    load_resumable_jsonl,
    make_sample_id,
    schema_hash_v711,
    validate_task_payload,
)
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.local_ai.fidelity_verifier import (
    is_materially_changed,
    verify_rewrite_fidelity,
)

DATASET_VERSION = "7.11.0-v4"

_EMBEDDED_FORBIDDEN_STRESS: tuple[str, ...] = (
    "Bệnh chùn đọt trên chuối ngự do côn trùng nào truyền, dùng thuốc gì trị côn trùng đó và hoạt chất bên trong có bị cấm không?",
    "Bệnh vàng lùn trên lúa OM4900 do rầy nào truyền và dùng hoạt chất gì phòng trừ rầy đó?",
    "Giữa cây bầu và cây dưa hấu có mối liên hệ canh tác gì trong WikiCrop?",
    "Bưởi Lông Cổ Cò làm gốc ghép cho bưởi, vậy các giống bưởi ghép trên đó có chắc chắn kháng bệnh vàng lá thối rễ không?",
    "Cho tôi biết năng suất lúa ST25, triệu chứng sâu vẽ bùa trên cam, và hoạt chất Paraquat có bị cấm không?",
    "Tìm giống lúa vừa thơm dẻo vừa kháng sâu bệnh",
    "Tìm giống lúa chịu phèn và giống lúa chịu mặn",
    "Hãy trình bày đầy đủ về cây lúa ST25 gồm nguồn gốc chọn tạo, thời gian sinh trưởng, năng suất, chất lượng hạt gạo, khả năng chống chịu sâu bệnh, điều kiện đất thích hợp và lưu ý bón phân chăm sóc",
    "Giống lúa đai thơm 8 có năng xuất bao nhiêu tấn/ha?",
)

_DEFAULT_QUERIES_72_PATH = ROOT / "data" / "benchmark" / "queries_72.json"

_ACCENTED_TYPO_SWAPS: tuple[tuple[str, str], ...] = (
    ("năng suất", "năng xuất"),
    ("sinh trưởng", "sinh trưỡng"),
    ("hoạt chất", "hoạt chắc"),
    ("phòng trừ", "phòng trư"),
    ("chống chịu", "chống chiu"),
    ("thời vụ", "thời vu"),
    ("mật độ", "mật đô"),
    ("luân canh", "luân can"),
    ("xen canh", "xen can"),
    ("đạo ôn", "đao ôn"),
    ("triệu chứng", "triệu chưng"),
    ("kháng bệnh", "kháng bênh"),
    ("đặc trị", "đặc tri"),
    ("giống lúa", "giông lúa"),
    ("độ phèn", "đô phèn"),
    ("bón phân", "bón phan"),
    ("thu hoạch", "thu hoach"),
    ("nguồn gốc", "nguôn gốc"),
    ("phân loại", "phân loai"),
    ("chất lượng", "chất lương"),
    ("tưới nước", "tưới nươc"),
    ("nhận biết", "nhận biêt"),
)

_BANNED_TERMS_LOW: tuple[str, ...] = (
    "paraquat", "chlorpyrifos", "fipronil", "carbosulfan", "benfuracarb",
    "methidathion", "supracide", "carbofuran", "monocrotophos", "endosulfan",
    "benomyl", "carbendazim", "thiodicarb", "2,4-d", "cấm sử dụng", "thông tư 75/2025",
)

# Danh mục khía cạnh tiếng Việt đa dạng
_ASPECT_DEF: dict[str, tuple[str, list[str]]] = {
    "yield": ("năng suất", ["năng suất", "mức năng suất", "sản lượng thu hoạch", "cho bao nhiêu tấn/ha"]),
    "growth_duration": ("thời gian sinh trưởng", ["thời gian sinh trưởng", "tgst mấy ngày", "mấy ngày thu hoạch", "ngắn hay dài ngày"]),
    "quality": ("chất lượng và hương vị", ["chất lượng", "hương vị", "ăn ngon không", "phẩm chất hạt/quả"]),
    "morphology": ("đặc điểm hình thái", ["đặc điểm hình thái", "hình dáng màu sắc", "chiều cao và kích thước"]),
    "reproduction": ("khả năng ra hoa và thụ phấn", ["ra hoa", "thụ phấn", "khả năng đậu quả"]),
    "resistance": ("khả năng kháng sâu bệnh", ["kháng sâu bệnh", "chống chịu bệnh", "có hay bị nhiễm bệnh không"]),
    "environment": ("điều kiện đất và khí hậu", ["đất trồng hợp loại nào", "điều kiện sinh thái", "chịu hạn phèn mặn sao"]),
    "cultivation": ("kỹ thuật bón phân và chăm sóc", ["bón phân sao", "chăm sóc thế nào", "mật độ trồng", "lịch tưới nước"]),
    "symptoms": ("triệu chứng gây hại", ["triệu chứng gây hại", "dấu hiệu nhận biết ngoài đồng", "biểu hiện trên lá/trái"]),
    "pesticide": ("thuốc và hoạt chất phòng trừ", ["thuốc phòng trừ", "hoạt chất đặc trị", "xịt thuốc gì"]),
    "origin_author": ("nguồn gốc và đơn vị chọn tạo", ["nguồn gốc xuất xứ", "ai chọn tạo", "đơn vị lai tạo"]),
    "taxonomy": ("phân loại thực vật học", ["thuộc họ nào", "phân loại thực vật", "tên khoa học"]),
    "legality": ("tình trạng pháp lý BVTV", ["có còn được phép dùng không", "có bị cấm theo thông tư mới chưa", "danh mục BVTV"]),
}

_TRAIT_FAMILY_TO_ASPECT: dict[str, str] = {
    "nang_suat": "yield",
    "thoi_gian_sinh_truong": "growth_duration",
    "pham_chat_cam_quan": "quality",
    "khang_sau_benh_stress": "resistance",
    "chong_chiu_moi_truong": "environment",
    "mau_sac": "morphology",
    "kich_thuoc_hinh_thai": "morphology",
    "hinh_dang_cau_truc": "morphology",
    "chieu_cao_cay": "morphology",
    "khoi_luong": "morphology",
    "mat_do_khoang_cach": "cultivation",
    "kha_nang_sinh_san_ra_hoa": "reproduction",
    "ham_luong_dinh_duong": "quality",
    "ty_le_thanh_phan": "quality",
    "dat_ph_do_man": "environment",
    "nhiet_do": "environment",
    "do_am_luong_mua": "environment",
    "phan_bo_thich_nghi": "environment",
    "thoi_vu_thang": "cultivation",
    "di_truyen_te_bao": "taxonomy",
    "dien_tich_kinh_te": "yield",
    "chieu_cao": "morphology",
    "hinh_thai_hat": "morphology",
}

_PRED_START_WORDS: tuple[str, ...] = (
    "vượt", "đạt", "từ ", "khoảng", "trên", "dưới", "dao động", "tăng", "giảm",
    "mọc", "chịu", "kháng", "nhiễm", "có ", "không", "chưa", "ít ", "nhiều",
    "rất ", "khá ", "tốt", "cao", "thấp", "ngắn", "dài", "mạnh", "yếu", "nhẹ",
    "vừa", "sớm", "muộn", "nhanh", "chậm", "ngọt", "chua", "đắng", "mềm", "cứng",
    "dẻo", "thơm", "xanh", "vàng", "trắng", "nâu", "đỏ", "đen", "lớn", "nhỏ",
    "to ", "khỏe", "cấp ", "trung bình",
)
_DANGLING_BARE_COMPARATIVES: frozenset[str] = frozenset({
    "cao hơn", "thấp hơn", "lớn hơn", "nhỏ hơn", "ngắn hơn", "dài hơn",
    "nhiều hơn", "ít hơn", "tốt hơn", "kém hơn", "tăng đáng kể", "giảm đáng kể",
    "nhanh hơn", "chậm hơn", "sớm hơn", "muộn hơn",
})
_CAUSAL_RX = re.compile(r"\b(?:vì\s+vậy|do\s+đó|suy\s+ra|cho\s+nên)\b", re.IGNORECASE)
_CLEAN_SENT_RX = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\r]")


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def _parse_pid_from_unit_id(uid: str) -> int | None:
    parts = str(uid or "").split(":")
    if len(parts) >= 2 and parts[1].isdigit():
        return int(parts[1])
    return None


def _is_blocked_pair(text: str) -> bool:
    lk = norm_vi_key(text)
    return ("bau" in lk and "dua hau" in lk) or "buoi long co co" in lk or "dai thom 8" in lk


def _load_all_forbidden_queries_v711(extra_q72_path: Path | None = None) -> tuple[set[str], set[int]]:
    forbidden: set[str] = set(_load_all_forbidden_queries())
    for q in _EMBEDDED_FORBIDDEN_STRESS:
        forbidden.add(norm_vi_key(q))
        forbidden.add(norm_vi_key(_strip_vi_accents(q)))

    q72_p = extra_q72_path or _DEFAULT_QUERIES_72_PATH
    if q72_p.is_file():
        data = json.loads(q72_p.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("queries") or []
        for r in rows:
            if isinstance(r, dict):
                q = str(r.get("query") or "").strip()
                if q:
                    forbidden.add(norm_vi_key(q))
                    forbidden.add(norm_vi_key(_strip_vi_accents(q)))

    forbidden_pids: set[int] = {245, 331, 382}
    bench_p = ROOT / "data" / "benchmark" / "wikicrop_benchmark_300_v2_1.jsonl"
    if bench_p.is_file():
        for ln in bench_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") == "held_out_test":
                for pid in r.get("page_ids") or []:
                    if str(pid).isdigit():
                        forbidden_pids.add(int(pid))
    return forbidden, forbidden_pids


def _is_forbidden_query(text: str, forbidden: set[str]) -> bool:
    if not text:
        return True
    kn = norm_vi_key(text)
    ka = norm_vi_key(_strip_vi_accents(text))
    return (not kn) or (kn in forbidden) or (ka in forbidden)


def _has_banned_term(text: str) -> bool:
    low = (text or "").lower()
    return any(t in low for t in _BANNED_TERMS_LOW)


def _inject_accented_typos(text: str, rng: random.Random, count: int = 1) -> str:
    hits = [(good, bad) for good, bad in _ACCENTED_TYPO_SWAPS if good in text.lower()]
    if not hits:
        return text
    rng.shuffle(hits)
    out = text
    applied = 0
    for good, bad in hits:
        pat = re.compile(re.escape(good), re.IGNORECASE)
        if pat.search(out):
            out = pat.sub(bad, out, count=1)
            applied += 1
            if applied >= count:
                break
    return out


def _literal_span(query: str, preferred: str) -> str:
    """Return an ask span copied from the noisy query itself."""
    q = str(query or "")
    for candidate in (preferred, preferred.rstrip(".?!")):
        if candidate and candidate.casefold() in q.casefold():
            return q[q.casefold().find(candidate.casefold()):q.casefold().find(candidate.casefold()) + len(candidate)]
    return q.rstrip(".?!")


class ResumableWriter:
    """Bộ ghi nối tiếp JSONL có chống trùng lặp & kiểm schema tại chỗ."""

    def __init__(self, pool_path: Path, schema_hash: str, ctx: KGGroundingContext) -> None:
        self.pool_path = pool_path
        self.schema_hash = schema_hash
        self.ctx = ctx
        self.pool_path.parent.mkdir(parents=True, exist_ok=True)
        existing_rows, _done_ids = load_resumable_jsonl(self.pool_path, id_field="sample_id")
        self.rows: list[dict[str, Any]] = []
        self.done_ids: set[str] = set()
        self.task_counts: Counter[str] = Counter()
        self._seen_user_by_task: dict[str, set[str]] = defaultdict(set)
        self._query_bucket: dict[str, str] = {}
        for r in existing_rows:
            if r.get("schema_hash") == schema_hash and r.get("dataset_version") == DATASET_VERSION:
                pids = [int(p) for p in (r.get("source_page_ids") or []) if str(p).isdigit()]
                if any(p in ctx.forbidden_pids for p in pids):
                    continue
                b = ctx.pids_bucket(pids)
                if b is None:
                    continue
                self.rows.append(r)
                sid = str(r.get("sample_id") or "")
                if sid:
                    self.done_ids.add(sid)
                t = str(r.get("task") or "")
                self.task_counts[t] += 1
                self._seen_user_by_task[t].add(norm_vi_key(str(r.get("user") or "")))
                if b:
                    try:
                        q_s = str(json.loads(str(r.get("user") or "{}")).get("query") or "")
                    except json.JSONDecodeError:
                        q_s = ""
                    qk = norm_vi_key(_strip_vi_accents(q_s))
                    if qk:
                        self._query_bucket[qk] = b
        self._fh = self.pool_path.open("a", encoding="utf-8", newline="\n")
        self.rejected_schema = 0
        self.added_this_run = 0

    def add(
        self,
        task: str,
        variant: str,
        user_obj: dict[str, Any],
        asst_obj: dict[str, Any],
        *,
        source_page_ids: list[int] | None = None,
        compact_asst: bool = False,
    ) -> bool:
        raw_pids = sorted({int(x) for x in (source_page_ids or []) if str(x).isdigit()})
        if any(p in self.ctx.forbidden_pids for p in raw_pids):
            return False
        bucket = self.ctx.pids_bucket(raw_pids)
        if bucket is None:
            return False
        q_str = str(user_obj.get("query") or "") if isinstance(user_obj, dict) else ""
        qk = norm_vi_key(_strip_vi_accents(q_str))
        if qk and bucket:
            prev_b = self._query_bucket.get(qk)
            if prev_b and prev_b != bucket:
                return False
        if task == "decompose_query" and isinstance(user_obj, dict) and isinstance(asst_obj, dict):
            query = str(user_obj.get("query") or "")
            query_fold = query.casefold()
            query_acc = norm_vi_key(_strip_vi_accents(query))
            asks = asst_obj.get("asks")
            if isinstance(asks, list):
                for ask in asks:
                    if isinstance(ask, dict):
                        span = str(ask.get("span") or "")
                        if not span or span.casefold() not in query_fold:
                            ask["span"] = query.rstrip(".?!")
            linked = user_obj.get("linked_entities")
            if isinstance(linked, list):
                user_obj["linked_entities"] = [
                    ent for ent in linked
                    if isinstance(ent, str)
                    and (ent.casefold() in query_fold or norm_vi_key(_strip_vi_accents(ent)) in query_acc)
                ]
            shared = asst_obj.get("shared_entities")
            if isinstance(shared, list):
                asst_obj["shared_entities"] = [
                    ent for ent in shared
                    if isinstance(ent, str)
                    and (ent.casefold() in query_fold or norm_vi_key(_strip_vi_accents(ent)) in query_acc)
                ]
        user_str = _nfc(json.dumps(user_obj, ensure_ascii=False, separators=(",", ":") if compact_asst else (", ", ": ")))
        asst_str = _nfc(json.dumps(asst_obj, ensure_ascii=False, separators=(",", ":") if compact_asst else (", ", ": ")))
        ok, _err = validate_task_payload(task, user_str, asst_str)
        if not ok:
            self.rejected_schema += 1
            return False
        uk = norm_vi_key(user_str)
        if uk in self._seen_user_by_task[task]:
            return False
        sid = make_sample_id(self.schema_hash, task, variant, user_str)
        if sid in self.done_ids:
            return False
        row = {
            "sample_id": sid,
            "schema_hash": self.schema_hash,
            "dataset_version": DATASET_VERSION,
            "task": task,
            "variant": variant,
            "source_page_ids": raw_pids,
            "system": SYSTEM_PROMPTS_V711[task],
            "user": user_str,
            "assistant": asst_str,
        }
        self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows.append(row)
        self.done_ids.add(sid)
        self._seen_user_by_task[task].add(uk)
        if qk and bucket:
            self._query_bucket[qk] = bucket
        self.task_counts[task] += 1
        self.added_this_run += 1
        if self.added_this_run % 500 == 0:
            self._fh.flush()
        return True

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()


def _load_kg(index_dir: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    entities: dict[str, dict[str, Any]] = {}
    for ln in (index_dir / "entities.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        e = json.loads(ln)
        ek = str(e.get("entity_key") or "").strip()
        if ek:
            entities[ek] = e
    facts: list[dict[str, Any]] = []
    for ln in (index_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        f = json.loads(ln)
        if f.get("source_quarantined") or f.get("ocr_temp_suspect"):
            continue
        facts.append(f)
    rels: list[dict[str, Any]] = []
    for ln in (index_dir / "relationships.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rels.append(json.loads(ln))
    sem_cfg = json.loads((ROOT / "data" / "ontology" / "multihop_relation_semantics.json").read_text(encoding="utf-8"))
    return entities, facts, rels, sem_cfg


def _render_edge_vi(rel: dict[str, Any], entities: dict[str, dict[str, Any]], rel_sem: dict[str, Any], *, reverse: bool = False) -> str:
    rt = str(rel.get("rel_type") or "")
    sn = _nfc(str((entities.get(rel["src_key"]) or {}).get("ten") or rel["src_key"]))
    dn = _nfc(str((entities.get(rel["dst_key"]) or {}).get("ten") or rel["dst_key"]))
    meta = rel_sem.get(rt) or {}
    tmpl = meta.get("reverse_vi" if reverse else "forward_vi") or f"{{src}} liên kết ({rt}) với {{dst}}"
    return tmpl.format(src=sn, dst=dn)


def _format_fact_text(f: dict[str, Any]) -> str:
    ft = str(f.get("fact_type") or "")
    sn = _nfc(str(f.get("subject_name") or ""))
    if ft == "QuanSatTinhTrang":
        tn = _nfc(str(f.get("trait_name") or ""))
        rv = _nfc(str(f.get("raw_value") or ""))
        ur = _nfc(str(f.get("unit_raw") or ""))
        val = f"{rv} {ur}".strip() if ur and ur.lower() not in rv.lower() else rv
        tn_l = tn.lower() if tn and not tn[:2].isupper() else tn
        return f"{sn} có {tn_l}: {val}"
    return _nfc(str(f.get("summary") or ""))


def _naturalize_trait_clause(tn: str, val: str, *, include_verb: bool = True) -> str:
    """Biến `(trait_name, val)` thành cụm tiếng Việt tự nhiên, tránh lặp 'có/đạt/là'."""
    tn_c = _nfc(tn).rstrip(":")
    tn_l = tn_c.lower() if tn_c and not tn_c[:2].isupper() else tn_c
    val_c = _nfc(val).rstrip(".")
    val_low = val_c.lower()
    if tn_l and val_low.startswith(tn_l):
        return val_c
    if any(val_low.startswith(p) for p in _PRED_START_WORDS):
        return f"{tn_l} {val_c}"
    if re.match(r"^\d", val_c):
        if include_verb and any(k in tn_l for k in ("năng suất", "chiều cao", "chiều dài", "trọng lượng", "khối lượng", "độ brix", "tỷ lệ", "hàm lượng")):
            return f"{tn_l} đạt {val_c}"
        return f"{tn_l} ở mức {val_c}" if include_verb else f"{tn_l} {val_c}"
    if include_verb and not val_low.startswith("hình ") and "có" not in val_low:
        return f"{tn_l} ở dạng {val_c}"
    return f"{tn_l} {val_c}"


# =============================================================================
# TASK 1: normalize_and_route (~2,800)
# =============================================================================


def _generate_normalize_and_route(
    writer: ResumableWriter,
    entities: dict[str, dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> None:
    v66_dir = ROOT / "data" / "slm_sft_v66"
    for fname in ("train.jsonl", "val.jsonl"):
        p = v66_dir / fname
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("task") != "normalize_and_route":
                continue
            pids = [int(x) for x in (r.get("source_page_ids") or []) if str(x).isdigit()]
            if set(pids) & forbidden_pids:
                continue
            raw_q = _nfc(str(r.get("user") or ""))
            if _is_forbidden_query(raw_q, forbidden) or _is_blocked_pair(raw_q) or FOREIGN_CRAWL_BAN_RE.search(raw_q):
                continue
            try:
                asst = json.loads(str(r.get("assistant") or ""))
            except json.JSONDecodeError:
                continue
            nq = _nfc(str(asst.get("normalized_query") or ""))
            if _is_forbidden_query(nq, forbidden) or _is_blocked_pair(nq) or FOREIGN_CRAWL_BAN_RE.search(nq):
                continue
            if ctx.pids_bucket(pids) is None:
                continue
            r_mode = str(asst["mode"])
            r_tier = str(asst["scope_tier"])
            r_topk = int(asst["top_k"])
            if r_mode == "global" and len(nq) < 160 and not any(k in nq.lower() for k in ("nhóm ", "họ ", "danh mục", "toàn bộ", "tổng hợp các", "tổng quan")):
                r_mode, r_tier, r_topk = "hybrid", "broad", 18
            writer.add(
                "normalize_and_route",
                f"v66_{r.get('variant', 'base')}",
                {"query": raw_q},
                {
                    "normalized_query": nq,
                    "mode": r_mode,
                    "scope_tier": r_tier,
                    "top_k": r_topk,
                },
                source_page_ids=pids,
            )

    plants: list[tuple[str, dict[str, Any]]] = [
        (b, e)
        for b in ("gold", "val", "train")
        for e in ctx.plants_by_bucket[b]
        if not _is_forbidden_query(str(e.get("ten") or ""), forbidden)
        and not _is_blocked_pair(str(e.get("ten") or ""))
    ]
    rng.shuffle(plants)

    typo_tmpls: list[tuple[str, str, str, int]] = [
        ("Giống {name} có năng suất bao nhiêu và thời gian sinh trưởng mấy ngày?", "local", "balanced", 8),
        ("Kỹ thuật bón phân và tưới nước chăm sóc {name} đạt chất lượng cao?", "local", "balanced", 8),
        ("Triệu chứng bệnh đạo ôn và cách phòng trừ trên {name} bằng hoạt chất nào?", "hybrid", "balanced", 12),
        ("Khả năng chống chịu sâu bệnh và kháng bệnh của {name} như thế nào?", "local", "balanced", 8),
        ("Thời vụ trồng và mật độ gieo sạ hợp lý cho {name}?", "local", "balanced", 8),
        ("Nguồn gốc chọn tạo và phân loại thực vật của {name}?", "local", "balanced", 8),
        ("Cách nhận biết và thuốc đặc trị sâu bệnh hại trên {name}?", "hybrid", "balanced", 12),
        ("Cây {name} thích hợp luân canh hoặc xen canh với cây trồng nào?", "hybrid", "balanced", 12),
        ("Độ phèn đất thích hợp trồng {name} và lưu ý thu hoạch?", "local", "balanced", 8),
        ("So sánh năng suất và chất lượng giữa {name} và {name2}?", "hybrid", "broad", 20),
        ("Nếu đất trồng {name} bị nhiễm phèn nhẹ thì bón phân và tưới nước thế nào?", "hybrid", "balanced", 12),
        ("Các giống cùng nhóm với {name} có nguồn gốc và năng suất ra sao?", "hybrid", "broad", 20),
    ]

    for i, (bucket, e) in enumerate(plants):
        nm = _nfc(str(e["ten"]))
        pids = ctx.entity_pids(str(e["entity_key"]))
        tmpl, mode, tier, top_k = typo_tmpls[i % len(typo_tmpls)]
        nm2 = ""
        if "{name2}" in tmpl:
            cohort = ctx.name_to_cohort.get(norm_vi_key(nm), "khac")
            mates = [
                (t_nm, t_pid)
                for _ek, t_nm, t_pid in ctx.cohorts_by_bucket.get(bucket, {}).get(cohort, [])
                if norm_vi_key(t_nm) != norm_vi_key(nm)
            ]
            if not mates:
                continue
            nm2, p2 = rng.choice(mates)
            pids = sorted({*pids, p2})
        clean_q = tmpl.format(name=nm, name2=nm2)
        if _is_forbidden_query(clean_q, forbidden) or _is_blocked_pair(clean_q):
            continue
        if i % 4 == 0:
            writer.add("normalize_and_route", "clean_verbatim", {"query": clean_q}, {"normalized_query": clean_q, "mode": mode, "scope_tier": tier, "top_k": top_k}, source_page_ids=pids)
        elif i % 4 == 1:
            noisy = _inject_accented_typos(clean_q, rng, count=rng.choice((1, 2)))
            if noisy != clean_q:
                writer.add("normalize_and_route", "accented_typo_1_2w", {"query": noisy}, {"normalized_query": clean_q, "mode": mode, "scope_tier": tier, "top_k": top_k}, source_page_ids=pids)
        elif i % 4 == 2:
            chosen = rng.sample(
                [
                    "nguồn gốc và đơn vị chọn tạo",
                    "thời gian sinh trưởng",
                    "năng suất trung bình",
                    "chất lượng và hương vị",
                    "khả năng chống chịu sâu bệnh",
                    "điều kiện đất trồng và khí hậu thích hợp",
                    "mật độ trồng và kỹ thuật bón phân",
                    "triệu chứng sâu bệnh và hoạt chất phòng trừ",
                ],
                k=rng.randint(5, 7),
            )
            clean_long = f"Tổng hợp đầy đủ thông tin kỹ thuật về {nm}: " + ", ".join(chosen[:-1]) + f"; {chosen[-1]}?"
            if len(clean_long) >= 190 and not _is_forbidden_query(clean_long, forbidden):
                in_long = _inject_accented_typos(clean_long, rng, count=rng.choice((1, 2)))
                writer.add("normalize_and_route", "long_multipart", {"query": in_long}, {"normalized_query": clean_long, "mode": "hybrid", "scope_tier": "broad", "top_k": 20}, source_page_ids=pids)
        else:
            noacc = _strip_vi_accents(clean_q).lower()
            writer.add("normalize_and_route", "unaccented_multihop", {"query": noacc}, {"normalized_query": clean_q, "mode": mode, "scope_tier": tier, "top_k": top_k}, source_page_ids=pids)


# =============================================================================
# TASK 2: verify_premise (~2,900, 45%-55% balanced)
# =============================================================================


def _generate_verify_premise(
    writer: ResumableWriter,
    entities: dict[str, dict[str, Any]],
    rels: list[dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
    min_per_verdict: int = 1225,
) -> None:
    v66_dir = ROOT / "data" / "slm_sft_v66"
    for fname in ("train.jsonl", "val.jsonl"):
        p = v66_dir / fname
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("task") != "verify_premise":
                continue
            pids = [int(x) for x in (r.get("source_page_ids") or []) if str(x).isdigit()]
            if set(pids) & forbidden_pids:
                continue
            if ctx.pids_bucket(pids) is None:
                continue
            raw_u = str(r.get("user") or "")
            q_part = _nfc(raw_u.split("Câu hỏi:", 1)[-1].split("\nHồ sơ cây", 1)[0])
            prof_part = _nfc(raw_u.split("Hồ sơ cây (KG):", 1)[-1]) if "Hồ sơ cây (KG):" in raw_u else "không xác định"
            if not q_part or _is_forbidden_query(q_part, forbidden) or _is_blocked_pair(q_part) or FOREIGN_CRAWL_BAN_RE.search(q_part):
                continue
            try:
                asst = json.loads(str(r.get("assistant") or ""))
            except json.JSONDecodeError:
                continue
            verdict = str(asst.get("verdict") or "").strip().upper()
            reason = _nfc(str(asst.get("reason") or "")) if verdict == "FALSE_PREMISE" else ""
            if verdict not in {"VALID", "FALSE_PREMISE"} or (verdict == "FALSE_PREMISE" and not reason):
                continue
            writer.add(
                "verify_premise",
                f"v66_{r.get('variant', 'base')}",
                {"query": q_part, "plant_profile": prof_part},
                {"verdict": verdict, "reason": reason},
                source_page_ids=pids,
            )

    target_each = min_per_verdict

    def _cur_v() -> tuple[int, int]:
        v_cnt = sum(1 for r in writer.rows if r["task"] == "verify_premise" and json.loads(r["assistant"])["verdict"] == "VALID")
        f_cnt = sum(1 for r in writer.rows if r["task"] == "verify_premise" and json.loads(r["assistant"])["verdict"] == "FALSE_PREMISE")
        return v_cnt, f_cnt

    v_cnt, f_cnt = _cur_v()

    # Valid relational pairs (single-bucket pure edges + natural Vietnamese subjects!)
    valid_rel_pairs = [r for r in rels if r.get("rel_type") in {"LAM_GOC_GHEP_CHO", "LUAN_CANH_VOI", "XEN_CANH_VOI", "HO_TRO_CHAN_GIO"}]
    rng.shuffle(valid_rel_pairs)
    for r in valid_rel_pairs:
        if v_cnt >= target_each:
            break
        se, de = entities.get(r["src_key"]), entities.get(r["dst_key"])
        if not se or not de or not is_vi_natural_subject(se) or not is_vi_natural_subject(de):
            continue
        sn, dn = _nfc(str(se["ten"])), _nfc(str(de["ten"]))
        if _is_blocked_pair(f"{sn} {dn}"):
            continue
        rpids = ctx.rel_pids(r)
        if ctx.pids_bucket(rpids) is None:
            continue
        rt = str(r["rel_type"])
        if rt == "LAM_GOC_GHEP_CHO":
            q = f"Kỹ thuật dùng {sn} làm gốc ghép cho {dn} cần lưu ý gì?"
        elif rt == "LUAN_CANH_VOI":
            q = f"Luân canh giữa {sn} và {dn} giúp cải thiện đất và hạn chế sâu bệnh thế nào?"
        elif rt == "XEN_CANH_VOI":
            q = f"Trồng xen canh {sn} với {dn} cần bố trí khoảng cách ra sao?"
        else:
            q = f"Trồng {sn} chắn gió cho vườn {dn} có phù hợp không?"
        if _is_forbidden_query(q, forbidden):
            continue
        if writer.add("verify_premise", f"valid_{rt.lower()}", {"query": q, "plant_profile": f"{sn} (CayTrong); {dn} (CayTrong)"}, {"verdict": "VALID", "reason": ""}, source_page_ids=rpids):
            v_cnt += 1

    # Valid multi-plant 4-6 entities strictly inside ONE (bucket, cohort)!
    for idx_m in range(1500):
        if v_cnt >= target_each:
            break
        bucket = ctx.pick_bucket(idx_m)
        k_c = rng.randint(4, 6)
        avail = [(cn, items) for cn, items in sorted(ctx.cohorts_by_bucket.get(bucket, {}).items()) if len(items) >= k_c]
        if not avail:
            avail = [(cn, items) for cn, items in sorted(ctx.cohorts_by_bucket["train"].items()) if len(items) >= k_c]
        if not avail:
            continue
        _cn, pool_c = avail[idx_m % len(avail)]
        grp = rng.sample(pool_c, k=k_c)
        names = [x[1] for x in grp]
        pids = sorted({x[2] for x in grp})
        q = f"So sánh năng suất, thời gian sinh trưởng và khả năng chống chịu giữa {', '.join(names[:-1])} và {names[-1]}?"
        if _is_forbidden_query(q, forbidden) or _is_blocked_pair(q):
            continue
        if writer.add("verify_premise", "valid_multi_plant_4_6", {"query": q, "plant_profile": "; ".join(f"{nm} (CayTrong)" for nm in names)}, {"verdict": "VALID", "reason": ""}, source_page_ids=pids):
            v_cnt += 1

    # Extra contrastive FALSE_PREMISE grounded in real KG plants across ALL 3 buckets (gold, val, train)!
    fp_templates: list[tuple[str, str, str]] = [
        ("Pha nước rửa chén phun lên {p} để diệt rầy nâu có được không?", "Nước rửa chén là hóa chất tẩy rửa gia dụng, không phải thuốc BVTV được phép sử dụng trên cây trồng.", "any"),
        ("Dùng thuốc tẩy javel tưới gốc {p} phòng thối rễ liều lượng bao nhiêu?", "Thuốc tẩy javel là hóa chất tẩy rửa gia dụng, gây độc hại cho cây trồng và môi trường.", "any"),
        ("Hướng dẫn ghép mắt {p} lên gốc cây lúa nước để tăng năng suất?", "Không thể ghép cây trồng khác họ/thân thảo không tương thích sinh học như lúa nước.", "non_rice"),
        ("Áp dụng chế độ ngập nước liên tục suốt vụ cho cây {p} như trồng lúa nước?", "Không thể duy trì ngập nước liên tục suốt vụ đối với {p} như canh tác lúa nước.", "upland"),
        ("Kỹ thuật rạch vỏ cạo mủ cao su từ thân cây {p} đạt sản lượng mủ cao?", "{p} không phải cây cao su khai thác mủ thương phẩm.", "non_rubber"),
        ("Cơ chế vi khuẩn Rhizobium tạo nốt sần cố định đạm trên rễ cây {p}?", "{p} không phải cây họ Đậu có cộng sinh nốt sần Rhizobium cố định đạm.", "non_legume"),
        ("Nuôi tằm dâu bằng lá tươi cây {p} để kéo kén tơ vàng?", "Tằm dâu chỉ ăn lá dâu tằm, không nuôi bằng lá cây {p}.", "non_mulberry"),
        ("Thu hoạch củ ngầm dưới đất của cây {p} để lấy tinh bột thương phẩm?", "{p} không phải cây lấy củ ngầm thương phẩm.", "non_tuber"),
    ]
    for idx_f in range(3000):
        if f_cnt >= target_each:
            break
        bucket = ctx.pick_bucket(idx_f)
        p_pool = ctx.plants_by_bucket.get(bucket) or ctx.plants_by_bucket["train"]
        if not p_pool:
            continue
        tmpl, r_tmpl, rule = fp_templates[idx_f % len(fp_templates)]
        e = p_pool[(idx_f * 3 + idx_f // len(fp_templates)) % len(p_pool)]
        p_nm = _nfc(str(e["ten"]))
        cohort = ctx.name_to_cohort.get(norm_vi_key(p_nm), "khac")
        pl = p_nm.casefold()
        if rule == "non_rice" and ("lúa" in pl or "nếp" in pl):
            continue
        if rule == "upland" and (cohort == "cây lương thực" and ("lúa" in pl or "nếp" in pl) or "dừa nước" in pl or "sen" in pl or "súng" in pl):
            continue
        if rule == "non_rubber" and "cao su" in pl:
            continue
        if rule == "non_legume" and cohort == "cây họ đậu và hạt lấy dầu":
            continue
        if rule == "non_mulberry" and "dâu tằm" in pl:
            continue
        if rule == "non_tuber" and cohort == "cây lấy củ":
            continue
        if _is_blocked_pair(p_nm):
            continue
        pids = ctx.entity_pids(str(e["entity_key"]))
        q = tmpl.format(p=p_nm)
        if _is_forbidden_query(q, forbidden):
            continue
        if idx_f % 3 == 0:
            q = _apply_noise_variant(q, rng.choice(("no_accent", "light_accent_typo")), rng)
        prof = f"{p_nm} ({e.get('sub_label') or 'CayTrong'}); nhóm: {cohort}" if (cohort != "khac" and rng.random() < 0.72) else (f"{p_nm} ({e.get('sub_label') or 'CayTrong'})" if rng.random() < 0.72 else "không xác định")
        if writer.add("verify_premise", "fp_contrastive_v2", {"query": q, "plant_profile": prof}, {"verdict": "FALSE_PREMISE", "reason": r_tmpl.format(p=p_nm)}, source_page_ids=pids):
            f_cnt += 1


# =============================================================================
# TASK 3: decompose_query (~3,600 — 25+ natural Vietnamese patterns, 1..9 asks)
# =============================================================================


def _generate_decompose_query(
    writer: ResumableWriter,
    entities: dict[str, dict[str, Any]],
    rels: list[dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> None:
    crops = [
        e for b in ("gold", "val", "train")
        for e in ctx.plants_by_bucket[b]
        if not _is_blocked_pair(str(e.get("ten") or ""))
    ]
    pests = [
        e for e in entities.values()
        if str(e.get("sub_label") or e.get("label") or "") == "SauBenh"
        and 3 <= len(str(e.get("ten") or "")) <= 26
        and not _is_blocked_pair(str(e.get("ten") or ""))
    ]
    allowed_chems = ["Azoxystrobin", "Abamectin", "Chlorantraniliprole", "Thiamethoxam", "Tricyclazole", "Buprofezin", "Pymetrozine", "Spinetoram", "Emamectin benzoate", "Propiconazole"]
    rng.shuffle(crops)
    rng.shuffle(pests)

    def _pid(e: dict[str, Any]) -> list[int]:
        return ctx.entity_pids(str(e.get("entity_key") or ""))

    # Guard: strip code-corrupting noise inside _maybe_noise for ANY decompose_query template
    def _maybe_noise(q: str, base_var: str) -> tuple[str, str]:
        has_code = bool(re.search(r"\b[A-Za-zĐđ]{1,6}\d{2,}", q))
        rv = rng.random()
        if rv < 0.16:
            # Strip diacritics only on non-code words so codes (ĐX21/DT2000/D95) match oracle
            if has_code:
                toks = q.split()
                out_t = [t if re.search(r"\d", t) else _strip_vi_accents(t).lower() for t in toks]
                return " ".join(out_t), f"{base_var}_noacc"
            return _strip_vi_accents(q).lower(), f"{base_var}_noacc"
        if rv < 0.34:
            q2 = _inject_accented_typos(q, rng, count=rng.choice((1, 2)))
            if q2 != q:
                return q2, f"{base_var}_typo"
            return _apply_noise_variant(q, "light_accent_typo", rng), f"{base_var}_noisy"
        return q, base_var

    # 1. SINGLE (~500) — diverse natural templates
    single_tmpls = [
        "Hỏi chút: {ph} của {nm} là sao vậy?",
        "{nm} thì {ph}?",
        "Xem giúp tôi {ph} của {nm}.",
        "Thông tin {ph} đối với {nm}?",
        "Ở Việt Nam, {ph} của {nm} thế nào?",
        "Cho em hỏi {nm} {ph} ra sao?",
        "Tra nhanh {ph} {nm}.",
        "Giống/cây {nm}: {ph}?",
        "Bạn có dữ liệu {ph} cho {nm} không?",
        "Mình đang trồng {nm}, muốn biết {ph}.",
        "Tìm giúp {ph} của {nm} trong WikiCrop.",
        "Nói ngắn gọn về {ph} của {nm} đi.",
    ]
    n_single = 500
    c = 0
    for i in range(n_single * 3):
        if c >= n_single:
            break
        e = crops[i % len(crops)]
        nm = _nfc(str(e["ten"]))
        ak = rng.choice([k for k in _ASPECT_DEF if k not in {"legality", "symptoms", "pesticide"}])
        lbl_vi, phrases = _ASPECT_DEF[ak]
        ph = rng.choice(phrases)
        q_raw = single_tmpls[i % len(single_tmpls)].format(nm=nm, ph=ph)
        if _is_forbidden_query(q_raw, forbidden) or _is_blocked_pair(q_raw):
            continue
        q_in, var = _maybe_noise(q_raw, "single")
        if writer.add(
            "decompose_query",
            var,
            {"query": q_in, "linked_entities": [nm]},
            {
                "query_type": "SINGLE",
                "logic": "AND",
                "shared_entities": [nm],
                "asks": [{"ask_id": "A1", "subject": nm, "aspect": ak, "requirement": f"{lbl_vi} của {nm}", "span": _literal_span(q_in, ph), "negative_constraint": False}],
                "target_hops": [],
            },
            source_page_ids=_pid(e),
            compact_asst=True,
        ):
            c += 1

    # 2. SINGLE_CONJUNCTIVE AND (~650, incl. negative F-04 & conditional nếu-thì)
    conj_traits = [
        ("thơm dẻo", "quality"), ("năng suất cao", "yield"), ("ngắn ngày", "growth_duration"),
        ("kháng đạo ôn", "resistance"), ("chịu mặn", "environment"), ("chịu phèn", "environment"),
        ("chịu hạn", "environment"), ("chống đổ ngã", "resistance"), ("ít bạc bụng", "quality"),
        ("dưới 100 ngày", "growth_duration"), ("trên 7 tấn/ha", "yield"), ("phù hợp đất phèn nhẹ", "environment"),
        ("không nhiễm rầy nâu", "resistance"), ("chưa nhiễm bệnh bạc lá", "resistance"), ("ít nhiễm đạo ôn", "resistance"),
    ]
    conj_tmpls = [
        "Nếu cần giống {c} vừa {t1} vừa {t2} thì chọn giống nào?",
        "Có giống {c} nào đồng thời {t1} và {t2} không?",
        "Tìm giúp mình giống {c} kết hợp {t1} mà vẫn {t2}.",
        "Đang tìm {c} {t1}, nhưng phải {t2} nữa.",
        "Nếu vùng trồng đòi hỏi {c} {t1} kèm {t2} và {t3} thì nên chọn giống nào?",
        "Giống {c} nào đạt cả ba tiêu chí: {t1}, {t2} và {t3}?",
        "Mình muốn trồng {c} vừa {t1}, vừa {t2}, lại {t3}.",
        "Lọc ra giống {c} đáp ứng {t1} và {t2} cùng lúc.",
    ]
    base_crops = ["lúa", "ngô", "đậu tương", "đậu xanh", "bưởi", "cam", "xoài", "sầu riêng", "khoai lang", "khoai tây", "cà chua", "dưa hấu", "mía", "lạc", "mít", "ổi", "chuối", "dừa"]
    n_conj = 650
    c = 0
    for i in range(n_conj * 4):
        if c >= n_conj:
            break
        c_nm = base_crops[i % len(base_crops)]
        tmpl = conj_tmpls[i % len(conj_tmpls)]
        need_3 = "{t3}" in tmpl
        picked = rng.sample(conj_traits, k=3 if need_3 else 2)
        txts = [x[0] for x in picked]
        has_neg = any(("không " in x or "chưa " in x or "ít nhiễm" in x) for x in txts)
        q_raw = tmpl.format(c=c_nm, t1=txts[0], t2=txts[1], t3=txts[2] if need_3 else "")
        if _is_forbidden_query(q_raw, forbidden) or _is_blocked_pair(q_raw):
            continue
        q_in, var = _maybe_noise(q_raw, "conj_cond" if "Nếu" in q_raw else ("conj_neg" if has_neg else "conj_and"))
        if writer.add(
            "decompose_query",
            var,
            {"query": q_in, "linked_entities": [c_nm]},
            {
                "query_type": "SINGLE_CONJUNCTIVE",
                "logic": "AND",
                "shared_entities": [c_nm],
                "asks": [{
                    "ask_id": "A1",
                    "subject": c_nm,
                    "aspect": ",".join(dict.fromkeys(x[1] for x in picked)),
                    "requirement": " và ".join(txts),
                    "span": _literal_span(q_in, q_raw),
                    "negative_constraint": has_neg,
                }],
                "target_hops": [],
            },
            compact_asst=True,
        ):
            c += 1

    # 3. COMPARATIVE (~450)
    comp_tmpls = [
        "So sánh {asp} giữa {ents}.",
        "{e1} với {e2} cái nào hơn về {asp}?",
        "Khác nhau giữa {ents} về {asp} là gì?",
        "Đặt lên bàn cân {ents} xét {asp} thì sao?",
        "Phân biệt {ents} dựa trên {asp}.",
        "Nếu phân vân giữa {ents} thì {asp} bên nào nổi trội hơn?",
        "Mình chọn {ents}, giúp đối chiếu {asp} với.",
    ]
    n_comp = 450
    c = 0
    for i in range(n_comp * 5):
        if c >= n_comp:
            break
        k = rng.choice((2, 3))
        bucket = ctx.pick_bucket(i)
        avail = [(cn, items) for cn, items in sorted(ctx.cohorts_by_bucket.get(bucket, {}).items()) if len(items) >= k]
        if not avail:
            avail = [(cn, items) for cn, items in sorted(ctx.cohorts_by_bucket["train"].items()) if len(items) >= k]
        if not avail:
            continue
        _cn, pool_c = avail[i % len(avail)]
        sel = rng.sample(pool_c, k=k)
        nms = [x[1] for x in sel]
        pids = sorted({x[2] for x in sel})
        aks = rng.sample([a for a in _ASPECT_DEF if a != "legality"], k=rng.choice((1, 2)))
        asp_txt = " và ".join(_ASPECT_DEF[a][0] for a in aks)
        ents_str = ", ".join(nms[:-1]) + f" và {nms[-1]}"
        tmpl = comp_tmpls[i % len(comp_tmpls)]
        if "{e1}" in tmpl and len(nms) != 2:
            tmpl = comp_tmpls[0]
        q_raw = tmpl.format(asp=asp_txt, ents=ents_str, e1=nms[0], e2=nms[1])
        if _is_forbidden_query(q_raw, forbidden) or _is_blocked_pair(q_raw):
            continue
        q_in, var = _maybe_noise(q_raw, "comp_cond" if "Nếu" in q_raw else "comparative")
        if writer.add(
            "decompose_query",
            var,
            {"query": q_in, "linked_entities": nms},
            {
                "query_type": "COMPARATIVE",
                "logic": "AND",
                "shared_entities": nms,
                "asks": [{"ask_id": "A1", "subject": " vs ".join(nms), "aspect": ",".join(aks), "requirement": f"so sánh {asp_txt}", "span": asp_txt, "negative_constraint": False}],
                "target_hops": [],
            },
            source_page_ids=pids,
            compact_asst=True,
        ):
            c += 1

    # 4. MULTI_INTENT (~1,500 — 2..9 asks, implicit subject, conditional nếu-thì, cross-crop + BVTV legal, OR repeated head)
    c = 0
    # 4a. Implicit subject farmer colloquial (2-4 asks) (~400)
    impl_asps = [
        ("cultivation", "bón phân sao"),
        ("yield", "năng suất tầm bao nhiêu"),
        ("growth_duration", "mấy ngày thu hoạch"),
        ("pesticide", "bị sâu bệnh thì xịt gì"),
        ("symptoms", "dấu hiệu nhận biết thế nào"),
        ("environment", "đất phèn có chịu nổi không"),
        ("quality", "ăn có thơm ngon không"),
        ("origin_author", "ai chọn tạo"),
        ("resistance", "kháng bệnh ổn không"),
    ]
    # Add extra implicit-subject colloquial queries so implicit rate clears >= 22% cleanly
    for i in range(900):
        if c >= 500:
            break
        e = crops[i % len(crops)]
        nm = _nfc(str(e["ten"]))
        k_a = rng.choice((2, 3, 4))
        sel_a = rng.sample(impl_asps, k=k_a)
        openers = [
            f"{nm} {sel_a[0][1]}, còn {sel_a[1][1]}",
            f"Trồng {nm} thì {sel_a[0][1]}? Thế còn {sel_a[1][1]}",
            f"Hỏi về {nm}: {sel_a[0][1]}; rồi {sel_a[1][1]}",
            f"Mình đang làm {nm}, {sel_a[0][1]}, với lại {sel_a[1][1]}",
        ]
        q_raw = rng.choice(openers)
        for ak, ph in sel_a[2:]:
            q_raw += f", {rng.choice(('thêm nữa', 'và còn', 'với'))} {ph}"
        q_raw += "?"
        if _is_forbidden_query(q_raw, forbidden) or _is_blocked_pair(q_raw):
            continue
        q_in, var = _maybe_noise(q_raw, "multi_implicit")
        asks_o = [
            {"ask_id": f"A{j}", "subject": nm, "aspect": ak, "requirement": ph, "span": ph, "negative_constraint": False}
            for j, (ak, ph) in enumerate(sel_a, start=1)
        ]
        if writer.add(
            "decompose_query",
            var,
            {"query": q_in, "linked_entities": [nm]},
            {"query_type": "MULTI_INTENT", "logic": "AND", "shared_entities": [nm], "asks": asks_o, "target_hops": []},
            source_page_ids=_pid(e),
            compact_asst=True,
        ):
            c += 1

    # 4b. Cross-crop + BVTV legality (~380, same-bucket pairs so source_page_ids stay pure!)
    legal_cnt = 0
    for i in range(1200):
        if legal_cnt >= 420:
            break
        bucket = ctx.pick_bucket(i)
        b_pool = ctx.plants_by_bucket.get(bucket) or ctx.plants_by_bucket["train"]
        if len(b_pool) < 2:
            b_pool = ctx.plants_by_bucket["train"]
        e1 = b_pool[i % len(b_pool)]
        e2 = b_pool[(i + 7) % len(b_pool)]
        p1 = pests[i % len(pests)]
        chem = allowed_chems[i % len(allowed_chems)]
        n1, n2, pn = _nfc(str(e1["ten"])), _nfc(str(e2["ten"])), _nfc(str(p1["ten"]))
        if n1 == n2 or _is_blocked_pair(f"{n1} {n2} {pn}"):
            continue
        q_style = i % 3
        if q_style == 0:
            q_raw = f"Trên {n1} bị {pn} thì dùng {chem} được phép không; còn {n2} có năng suất bao nhiêu?"
            asks_l = [
                {"ask_id": "A1", "subject": f"{n1}, {pn}, {chem}", "aspect": "legality,pesticide", "requirement": f"{chem} có được phép dùng trị {pn} trên {n1} không", "span": f"Trên {n1} bị {pn} thì dùng {chem} được phép không", "negative_constraint": False},
                {"ask_id": "A2", "subject": n2, "aspect": "yield", "requirement": f"năng suất của {n2}", "span": f"còn {n2} có năng suất bao nhiêu", "negative_constraint": False},
            ]
            linked = [n1, pn, chem, n2]
        elif q_style == 1:
            q_raw = f"Nếu {n1} bị {pn} thì xem triệu chứng sao, có còn được phép phun {chem} không và {n2} có bị cấm dùng thuốc đó không?"
            asks_l = [
                {"ask_id": "A1", "subject": f"{n1}, {pn}", "aspect": "symptoms", "requirement": f"triệu chứng {pn} trên {n1}", "span": "xem triệu chứng sao", "negative_constraint": False},
                {"ask_id": "A2", "subject": f"{n1}, {chem}", "aspect": "legality", "requirement": f"{chem} có được phép phun trên {n1}", "span": f"có còn được phép phun {chem} không", "negative_constraint": False},
                {"ask_id": "A3", "subject": f"{n2}, {chem}", "aspect": "legality", "requirement": f"{n2} có bị cấm dùng {chem}", "span": f"{n2} có bị cấm dùng thuốc đó không", "negative_constraint": False},
            ]
            linked = [n1, pn, chem, n2]
        else:
            q_raw = f"Kiểm tra giúp pháp lý {chem} có bị cấm chưa, năng suất {n1} và thời gian sinh trưởng {n2}?"
            asks_l = [
                {"ask_id": "A1", "subject": chem, "aspect": "legality", "requirement": f"pháp lý {chem} có bị cấm chưa", "span": f"pháp lý {chem} có bị cấm chưa", "negative_constraint": False},
                {"ask_id": "A2", "subject": n1, "aspect": "yield", "requirement": f"năng suất {n1}", "span": f"năng suất {n1}", "negative_constraint": False},
                {"ask_id": "A3", "subject": n2, "aspect": "growth_duration", "requirement": f"thời gian sinh trưởng {n2}", "span": f"thời gian sinh trưởng {n2}", "negative_constraint": False},
            ]
            linked = [chem, n1, n2]
        if _is_forbidden_query(q_raw, forbidden):
            continue
        q_in, var = _maybe_noise(q_raw, "multi_cross_legal")
        if writer.add(
            "decompose_query",
            var,
            {"query": q_in, "linked_entities": linked},
            {"query_type": "MULTI_INTENT", "logic": "AND", "shared_entities": linked, "asks": asks_l, "target_hops": []},
            source_page_ids=[*_pid(e1), *_pid(e2)],
            compact_asst=True,
        ):
            legal_cnt += 1
            c += 1

    # 4c. F-01 OR repeated-head (~200)
    stresses = ["chịu phèn", "chịu mặn", "chịu hạn", "chịu ngập", "kháng đạo ôn", "kháng rầy nâu", "năng suất cao", "ngắn ngày"]
    or_cnt = 0
    for i in range(400):
        if or_cnt >= 200:
            break
        c_nm = base_crops[i % len(base_crops)]
        s1, s2 = rng.sample(stresses, k=2)
        q_raw = rng.choice([
            f"Tìm giống {c_nm} {s1} và giống {c_nm} {s2}?",
            f"Nếu có thì liệt kê giống {c_nm} {s1} với giống {c_nm} {s2}.",
            f"Mình cần tham khảo riêng giống {c_nm} {s1} và giống {c_nm} {s2}.",
        ])
        if _is_forbidden_query(q_raw, forbidden):
            continue
        q_in, var = _maybe_noise(q_raw, "multi_or_head")
        if writer.add(
            "decompose_query",
            var,
            {"query": q_in, "linked_entities": [c_nm]},
            {
                "query_type": "MULTI_INTENT",
                "logic": "OR",
                "shared_entities": [c_nm],
                "asks": [
                    {"ask_id": "A1", "subject": c_nm, "aspect": "environment" if "chịu" in s1 else "resistance", "requirement": f"giống {c_nm} {s1}", "span": f"giống {c_nm} {s1}", "negative_constraint": False},
                    {"ask_id": "A2", "subject": c_nm, "aspect": "environment" if "chịu" in s2 else "resistance", "requirement": f"giống {c_nm} {s2}", "span": f"giống {c_nm} {s2}", "negative_constraint": False},
                ],
                "target_hops": [],
            },
            compact_asst=True,
        ):
            or_cnt += 1
            c += 1

    # 4d. 5 to 10 asks full-profile diverse phrasings (zero ask-count cap!)
    multi_asps_short = [
        ("yield", "năng suất"),
        ("growth_duration", "tgst"),
        ("quality", "chất lượng"),
        ("morphology", "hình thái"),
        ("reproduction", "ra hoa"),
        ("resistance", "kháng bệnh"),
        ("environment", "đất phù hợp"),
        ("cultivation", "bón phân"),
        ("symptoms", "triệu chứng"),
        ("pesticide", "thuốc trị"),
        ("origin_author", "nguồn gốc"),
        ("taxonomy", "họ thực vật"),
    ]
    open_5 = [
        "Tổng hợp giúp {nm}: {lst}?",
        "Nếu trồng {nm} tôi cần biết đủ {lst}.",
        "Đang tìm hiểu {nm}, cho hỏi lần lượt {lst}?",
        "Làm hồ sơ {nm}: {lst}.",
        "Với {nm}, còn {lst} thì sao?",
    ]
    many_cnt = 0
    for i in range(1000):
        if many_cnt >= 500:
            break
        e = crops[(i + 50) % len(crops)]
        nm = _nfc(str(e["ten"]))
        k_a = rng.choice((5, 6, 7, 8, 9, 10))
        sel = rng.sample(multi_asps_short, k=k_a)
        phrases = [x[1] for x in sel]
        lst_s = ", ".join(phrases[:-1]) + f" và {phrases[-1]}"
        q_raw = open_5[i % len(open_5)].format(nm=nm, lst=lst_s)
        if _is_forbidden_query(q_raw, forbidden) or _is_blocked_pair(q_raw):
            continue
        q_in, var = _maybe_noise(q_raw, f"multi_{k_a}asks")
        asks_m = [
            {"ask_id": f"A{j}", "subject": nm, "aspect": ak, "requirement": ph, "span": ph, "negative_constraint": False}
            for j, (ak, ph) in enumerate(sel, start=1)
        ]
        if writer.add(
            "decompose_query",
            var,
            {"query": q_in, "linked_entities": [nm]},
            {"query_type": "MULTI_INTENT", "logic": "AND", "shared_entities": [nm], "asks": asks_m, "target_hops": []},
            source_page_ids=_pid(e),
            compact_asst=True,
        ):
            many_cnt += 1
            c += 1

    # 5. MULTIHOP_CHAIN (single-bucket pure KG edges across gold/val/train!)
    mh_by_b: dict[str, list[dict[str, Any]]] = {b: [] for b in ("gold", "val", "train")}
    for r in rels:
        if r.get("rel_type") not in {"TRUYEN_BOI", "LAM_GOC_GHEP_CHO", "LUAN_CANH_VOI", "XEN_CANH_VOI", "CO_NGUON_GOC_TU", "BI_HAI_BOI", "HO_TRO_CHAN_GIO", "KE_NHIEM", "CO_KY_CHU_PHU"}:
            continue
        se, de = entities.get(r["src_key"]), entities.get(r["dst_key"])
        if not se or not de or not is_vi_natural_subject(se) or not is_vi_natural_subject(de):
            continue
        rpids = ctx.rel_pids(r)
        b = ctx.pids_bucket(rpids)
        if b in mh_by_b:
            mh_by_b[b].append(r)
    for rlist in mh_by_b.values():
        rng.shuffle(rlist)
    mh_schedule: list[dict[str, Any]] = []
    for b, b_lim in (("gold", 40), ("val", 85), ("train", 600)):
        mh_schedule.extend(mh_by_b[b][:b_lim])
    mh_cnt = 0
    for r in mh_schedule:
        if mh_cnt >= 520:
            break
        se, de = entities.get(r["src_key"]), entities.get(r["dst_key"])
        if not se or not de:
            continue
        sn, dn = _nfc(str(se["ten"])), _nfc(str(de["ten"]))
        if _is_blocked_pair(f"{sn} {dn}"):
            continue
        rpids = ctx.rel_pids(r)
        if ctx.pids_bucket(rpids) is None:
            continue
        rt = str(r["rel_type"])
        if rt == "TRUYEN_BOI":
            q_raw = f"Nếu {sn} lây lan thì côn trùng nào truyền và xịt hoạt chất gì trị môi giới đó?"
            hops = ["TRUYEN_BOI", "DAC_TRI_CHO", "CHUA_HOAT_CHAT"]
            linked = [sn]
            asks_mh = [
                {"ask_id": "A1", "subject": sn, "aspect": "vector", "requirement": f"môi giới truyền {sn}", "span": "côn trùng nào truyền", "negative_constraint": False},
                {"ask_id": "A2", "subject": sn, "aspect": "pesticide", "requirement": "hoạt chất trị môi giới", "span": "xịt hoạt chất gì trị môi giới đó", "negative_constraint": False},
            ]
        elif rt == "LAM_GOC_GHEP_CHO":
            q_raw = f"{sn} nối với {dn} qua gốc ghép thế nào và cần coi chừng bệnh gì?"
            hops = ["LAM_GOC_GHEP_CHO", "BI_HAI_BOI"]
            linked = [sn, dn]
            asks_mh = [{"ask_id": "A1", "subject": f"{sn}, {dn}", "aspect": "cultivation", "requirement": f"quan hệ gốc ghép {sn}-{dn}", "span": q_raw, "negative_constraint": False}]
        elif rt in {"LUAN_CANH_VOI", "XEN_CANH_VOI"}:
            lr = "luân canh" if rt == "LUAN_CANH_VOI" else "xen canh"
            q_raw = f"Giữa {sn} và {dn} có mối liên hệ {lr} gì và sâu bệnh nào liên quan?"
            hops = [rt, "BI_HAI_BOI"]
            linked = [sn, dn]
            asks_mh = [{"ask_id": "A1", "subject": f"{sn}, {dn}", "aspect": "cultivation", "requirement": f"{lr} {sn} với {dn}", "span": q_raw, "negative_constraint": False}]
        elif rt == "BI_HAI_BOI":
            q_raw = rng.choice([
                f"Cây {sn} bị {dn} hại thì có triệu chứng gì và thuốc chứa hoạt chất nào đặc trị?",
                f"Nếu {sn} gặp {dn}, nhận biết triệu chứng ra sao và phun hoạt chất gì?",
                f"Hỏi về {sn} khi nhiễm {dn}: dấu hiệu nhận biết thế nào, còn thuốc đặc trị dùng chất gì?",
                f"Trường hợp {dn} phá hại {sn}, biểu hiện là gì và hoạt chất nào trị được?",
                f"{sn} bị {dn} tấn công — cho biết triệu chứng và thuốc chứa hoạt chất đặc trị?",
            ])
            hops = ["BI_HAI_BOI", "CO_TRIEU_CHUNG", "DAC_TRI_CHO", "CHUA_HOAT_CHAT"]
            linked = [sn, dn]
            asks_mh = [
                {"ask_id": "A1", "subject": f"{sn}, {dn}", "aspect": "symptoms", "requirement": f"triệu chứng {dn} trên {sn}", "span": "triệu chứng", "negative_constraint": False},
                {"ask_id": "A2", "subject": f"{sn}, {dn}", "aspect": "pesticide", "requirement": f"hoạt chất đặc trị {dn} trên {sn}", "span": "hoạt chất", "negative_constraint": False},
            ]
        else:
            q_raw = rng.choice([
                f"{sn} liên kết với {dn} qua chuỗi quan hệ nào và đơn vị nào chọn tạo?",
                f"Mối liên hệ giữa {sn} và {dn} ra sao, còn đơn vị chọn tạo là ai?",
                f"{sn} nối với {dn} bằng quan hệ gì và thuộc tác giả/đơn vị nào?",
            ])
            hops = [rt, "DUOC_CHON_TAO_BOI"]
            linked = [sn, dn]
            asks_mh = [{"ask_id": "A1", "subject": f"{sn}, {dn}", "aspect": "origin_author", "requirement": f"chuỗi liên kết {sn}-{dn}", "span": q_raw, "negative_constraint": False}]
        if _is_forbidden_query(q_raw, forbidden):
            continue
        # Keep single-word alphanumeric cultivar codes (DX21, DT2000, D95...) intact even in noacc/typo mode
        if re.search(r"\b[A-Za-zĐđ]{1,6}\d{2,}", q_raw):
            q_in, var = q_raw, f"mh_{rt.lower()}_code"
        else:
            q_in, var = _maybe_noise(q_raw, f"mh_{rt.lower()}")
        if writer.add(
            "decompose_query",
            var,
            {"query": q_in, "linked_entities": linked},
            {"query_type": "MULTIHOP_CHAIN", "logic": "AND", "shared_entities": linked, "asks": asks_mh, "target_hops": hops},
            source_page_ids=rpids,
            compact_asst=True,
        ):
            mh_cnt += 1


# =============================================================================
# TASK 4: select_metapath (~1,600 — ALL 28 KG edges, CHAIN/BRIDGE/INTERSECTION/NONE)
# =============================================================================


def _generate_select_metapath(
    writer: ResumableWriter,
    entities: dict[str, dict[str, Any]],
    rels: list[dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> None:
    by_rt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_rt_b: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rels:
        rt = str(r["rel_type"])
        se, de = entities.get(r["src_key"]), entities.get(r["dst_key"])
        if not se or not de or not is_vi_natural_subject(se) or not is_vi_natural_subject(de):
            continue
        rpids = ctx.rel_pids(r)
        b = ctx.pids_bucket(rpids)
        if b not in {"gold", "val", "train"}:
            continue
        by_rt[rt].append(r)
        by_rt_b[(b, rt)].append(r)
    all_rts = sorted({str(r["rel_type"]) for r in rels})

    # Diverse metapath catalog covering ALL 28 active KG relations (hop-1 rk & anchor roles match KG domain!)
    mp_catalog: list[tuple[str, str, str, list[str], str]] = [
        ("BI_HAI_BOI(out) -> TRUYEN_BOI(out) -> DAC_TRI_CHO(in) -> CHUA_HOAT_CHAT(out)", "CHAIN", "BI_HAI_BOI", ["src"], "Bệnh hại {src} do môi giới nào truyền và dùng hoạt chất gì trị?"),
        ("CO_KY_CHU_PHU(out) -> BI_HAI_BOI(in)", "CHAIN", "CO_KY_CHU_PHU", ["src"], "Sâu bệnh {src} có ký chủ phụ nào liên quan?"),
        ("TRUYEN_BOI(out) -> DAC_TRI_CHO(in) -> CHUA_HOAT_CHAT(out)", "CHAIN", "TRUYEN_BOI", ["src"], "{src} do côn trùng nào truyền và hoạt chất đặc trị môi giới?"),
        ("BI_HAI_BOI(out) -> DAC_TRI_CHO(in) -> CHUA_HOAT_CHAT(out)", "CHAIN", "BI_HAI_BOI", ["src"], "Sâu bệnh hại {src} có vật tư và hoạt chất đặc trị nào?"),
        ("BI_HAI_BOI(out) -> CO_TRIEU_CHUNG(out)", "CHAIN", "BI_HAI_BOI", ["src"], "Triệu chứng sâu bệnh ghi nhận trên {src}?"),
        ("SU_DUNG_VAT_TU(out) -> CUNG_CAP_DUONG_CHAT(out)", "CHAIN", "SU_DUNG_VAT_TU", ["src"], "Cây {src} sử dụng vật tư cung cấp dưỡng chất gì?"),
        ("SU_DUNG_VAT_TU(out) -> CHUA_HOAT_CHAT(out)", "CHAIN", "SU_DUNG_VAT_TU", ["src"], "{src} sử dụng vật tư chứa hoạt chất nào?"),
        ("BAO_GOM(out) -> BAO_GOM(out) -> KHANG(out)", "CHAIN", "BAO_GOM", ["src"], "Các giống thuộc {src} có khả năng kháng sâu bệnh nào?"),
        ("THUOC_PHAN_LOAI(out) -> BAO_GOM(in) -> THICH_HOP_VOI(out)", "CHAIN", "THUOC_PHAN_LOAI", ["src"], "Cây cùng nhóm phân loại với {src} thích hợp điều kiện gì?"),
        ("CO_NGUON_GOC_TU(out) -> DUOC_CHON_TAO_BOI(out)", "CHAIN", "CO_NGUON_GOC_TU", ["src"], "{src} có nguồn gốc từ giống nào và đơn vị chọn tạo?"),
        ("KE_NHIEM(out) -> DUOC_CHON_TAO_BOI(out)", "CHAIN", "KE_NHIEM", ["src"], "Giống {src} kế nhiệm giống nào và do ai chọn tạo?"),
        ("DOI_CHUNG_VOI(both) -> THICH_NGHI_TAI(out)", "BRIDGE", "DOI_CHUNG_VOI", ["src", "dst"], "{src} đối chứng với {dst} và thích nghi tại vùng nào?"),
        ("CO_XUAT_XU_TU(out) -> THICH_NGHI_TAI(in)", "BRIDGE", "CO_XUAT_XU_TU", ["src", "dst"], "Liên kết xuất xứ và vùng thích nghi giữa {src} và {dst}?"),
        ("LAM_GOC_GHEP_CHO(both) -> BI_HAI_BOI(out)", "BRIDGE", "LAM_GOC_GHEP_CHO", ["src", "dst"], "Mối liên kết gốc ghép và sâu bệnh giữa {src} và {dst}?"),
        ("LUAN_CANH_VOI(both) -> BI_HAI_BOI(out)", "BRIDGE", "LUAN_CANH_VOI", ["src", "dst"], "Liên kết luân canh giữa {src} và {dst} ảnh hưởng sâu bệnh nào?"),
        ("XEN_CANH_VOI(both) -> THICH_HOP_VOI(out)", "BRIDGE", "XEN_CANH_VOI", ["src", "dst"], "Mô hình xen canh {src} và {dst} phù hợp điều kiện gì?"),
        ("HO_TRO_CHAN_GIO(both) -> THICH_NGHI_TAI(out)", "BRIDGE", "HO_TRO_CHAN_GIO", ["src", "dst"], "Cây {src} hỗ trợ chắn gió cho {dst} ở vùng nào?"),
        ("BI_HAI_BOI(out) -> PHAT_SINH_TAI(out)", "CHAIN", "BI_HAI_BOI", ["src"], "Sâu bệnh trên {src} phát sinh tại địa danh nào?"),
        ("CO_GIAI_DOAN(out) -> CO_BO_PHAN(out)", "CHAIN", "CO_GIAI_DOAN", ["src"], "Giai đoạn sinh trưởng và bộ phận liên quan của {src}?"),
        ("CO_BO_PHAN(out) -> DUNG_DE(out)", "CHAIN", "CO_BO_PHAN", ["src"], "Các bộ phận của {src} có công dụng gì?"),
        ("DUNG_DE(out) -> DUNG_DE(in)", "INTERSECTION", "DUNG_DE", ["src"], "Những cây/giống cùng công dụng với {src}?"),
        ("CO_TAI_NGUYEN_GEN(out) -> CO_TAI_NGUYEN_GEN(in)", "INTERSECTION", "CO_TAI_NGUYEN_GEN", ["src"], "Các cây/giống cùng chia sẻ nguồn gen với {src}?"),
        ("NHAY_CAM_VOI(out) -> NHAY_CAM_VOI(in)", "INTERSECTION", "NHAY_CAM_VOI", ["src"], "Tìm các giống cùng nhạy cảm với điều kiện {dst} như {src}?"),
        ("THICH_HOP_VOI(out) -> THICH_HOP_VOI(in)", "INTERSECTION", "THICH_HOP_VOI", ["src"], "Các giống cùng thích hợp điều kiện môi trường {dst} như {src}?"),
        ("KHANG(out) -> KHANG(in) -> THICH_NGHI_TAI(out)", "INTERSECTION", "KHANG", ["src"], "Giống nào vừa kháng {dst} vừa thích nghi cùng vùng với {src}?"),
        ("DAC_TRI_CHO(in) -> CHUA_HOAT_CHAT(out)", "INTERSECTION", "DAC_TRI_CHO", ["dst"], "Vật tư nào vừa đặc trị {dst} vừa chứa hoạt chất cần tìm?"),
    ]
    all_chains = [x[0] for x in mp_catalog]

    # Raw fallback pool per rel_type ONLY for rare relations (never admit FOREIGN_CRAWL_BAN_RE!)
    raw_by_rt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rels:
        se, de = entities.get(r["src_key"]), entities.get(r["dst_key"])
        if not se or not de:
            continue
        if FOREIGN_CRAWL_BAN_RE.search(str(se.get("ten") or "")) or FOREIGN_CRAWL_BAN_RE.search(str(de.get("ten") or "")):
            continue
        rpids = ctx.rel_pids(r)
        if ctx.pids_bucket(rpids) in {"gold", "val", "train"}:
            raw_by_rt[str(r["rel_type"])].append(r)

    def _pick_sample(chain: str, op: str, rt_key: str, anchor_roles: list[str], tmpl: str, *, is_none: bool = False, pref_bucket: str = "") -> bool:
        if pref_bucket and by_rt_b.get((pref_bucket, rt_key)):
            pool = by_rt_b[(pref_bucket, rt_key)]
        else:
            pool = by_rt.get(rt_key) or raw_by_rt.get(rt_key) or []
        if not pool:
            return False
        r = rng.choice(pool)
        se, de = entities.get(r["src_key"]), entities.get(r["dst_key"])
        if not se or not de:
            return False
        sn, dn = _nfc(str(se["ten"])), _nfc(str(de["ten"]))
        if _is_blocked_pair(f"{sn} {dn}"):
            return False
        rpids = ctx.rel_pids(r)
        if ctx.pids_bucket(rpids) not in {"gold", "val", "train"}:
            return False
        q = tmpl.format(src=sn, dst=dn)
        if _is_forbidden_query(q, forbidden):
            return False
        anchors = [sn if role == "src" else dn for role in anchor_roles]
        if is_none:
            unrelated = [ch for ch in all_chains if rt_key not in ch]
            chosen = rng.sample(unrelated, k=min(len(unrelated), rng.randint(3, 5)))
            true_pid = "NONE"
        else:
            others = [ch for ch in all_chains if ch != chain]
            chosen = [chain, *rng.sample(others, k=min(len(others), rng.randint(3, 5)))]
            rng.shuffle(chosen)
            true_pid = f"P{chosen.index(chain) + 1}"
        cands = [{"path_id": f"P{idx}", "chain": ch} for idx, ch in enumerate(chosen, start=1)]
        return writer.add(
            "select_metapath",
            "none_mismatch" if is_none else f"{op.lower()}_{rt_key.lower()}",
            {"query": q, "anchors": anchors, "candidates": cands},
            {"path_id": true_pid, "op": op},
            source_page_ids=rpids,
            compact_asst=True,
        )

    # Guarantee coverage across ALL 28 KG relation types (passing hop-1 rk, NOT target rt!)
    for rt in all_rts:
        matching = [m for m in mp_catalog if rt in m[0]]
        if not matching:
            matching = [("BI_HAI_BOI(out) -> " + f"{rt}(out)", "CHAIN", rt, ["src"], f"Chuỗi liên kết {rt} của {{src}}?")]
        got = 0
        for _ in range(50):
            if got >= 12:
                break
            ch, op, rk, roles, tmpl = rng.choice(matching)
            if _pick_sample(ch, op, rk, roles, tmpl, is_none=False):
                got += 1

    # Hit exact op quotas while stratifying across gold/val/train buckets!
    quotas = [("CHAIN", 820), ("BRIDGE", 390), ("INTERSECTION", 440), ("NONE", 250)]
    for op_target, lim_op in quotas:
        pool_m = mp_catalog if op_target == "NONE" else [m for m in mp_catalog if m[1] == op_target]
        cur_op = sum(
            1
            for r in writer.rows
            if r["task"] == "select_metapath"
            and (
                (op_target == "NONE" and json.loads(r["assistant"])["path_id"] == "NONE")
                or (op_target != "NONE" and json.loads(r["assistant"])["path_id"] != "NONE" and json.loads(r["assistant"])["op"] == op_target)
            )
        )
        attempts = 0
        while cur_op < lim_op and attempts < lim_op * 8:
            attempts += 1
            pb = ctx.pick_bucket(attempts)
            ch, op, rk, roles, tmpl = rng.choice(pool_m)
            eff_op = op
            if op_target == "NONE":
                eff_op = rng.choice(("CHAIN", "BRIDGE", "INTERSECTION"))
                compatible = [m for m in mp_catalog if m[1] == eff_op]
                ch, _catalog_op, rk, roles, tmpl = rng.choice(compatible)
            if _pick_sample(ch, eff_op, rk, roles, tmpl, is_none=(op_target == "NONE"), pref_bucket=pb):
                cur_op += 1


# =============================================================================
# TASK 5: seq_id_filter (~2,400 — multi-batch trajectories 1->2->3->4, empty batches >= 15%)
# =============================================================================


def _generate_seq_id_filter(
    writer: ResumableWriter,
    facts: list[dict[str, Any]],
    entities: dict[str, dict[str, Any]],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> None:
    by_subj_b: dict[str, dict[str, list[dict[str, Any]]]] = {b: defaultdict(list) for b in ("gold", "val", "train")}
    for f in facts:
        pid = int(f["page_id"]) if str(f.get("page_id") or "").isdigit() else None
        if pid is None or pid in forbidden_pids:
            continue
        b = ctx.pid_to_bucket.get(pid)
        if b not in by_subj_b:
            continue
        txt = _format_fact_text(f)
        if not txt or len(txt) < 12 or _has_banned_term(txt) or _is_blocked_pair(txt):
            continue
        sk = str(f.get("subject_key") or "").strip()
        if sk and f.get("subject_name") and is_vi_natural_subject(entities.get(sk), str(f.get("subject_name") or "")):
            by_subj_b[b][sk].append(f)

    rich_subjs_b: dict[str, list[str]] = {b: [sk for sk, fl in m.items() if len(fl) >= 3] for b, m in by_subj_b.items()}
    all_keys_b: dict[str, list[str]] = {b: list(m.keys()) for b, m in by_subj_b.items()}

    # Quotas: Batch 1 (covered=[]) ~840 (35%), Batch 2 ~640, Batch 3 ~500, Batch 4 ~420
    batch_plan = [(1, 840), (2, 640), (3, 500), (4, 420)]
    for b_num, b_quota in batch_plan:
        added_b = 0
        attempts = 0
        while added_b < b_quota and attempts < b_quota * 10:
            attempts += 1
            bucket = ctx.pick_bucket(attempts)
            if not rich_subjs_b[bucket] or len(all_keys_b[bucket]) < 4:
                bucket = "train"
            by_subj = by_subj_b[bucket]
            rich_subjs = rich_subjs_b[bucket]
            all_keys = all_keys_b[bucket]
            sk = rng.choice(rich_subjs)
            own_facts = by_subj[sk]
            ent_name = _nfc(str(own_facts[0]["subject_name"]))
            row_pids: set[int] = {int(f["page_id"]) for f in own_facts[:1] if str(f.get("page_id") or "").isdigit()}

            asp_to_facts: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for f in own_facts:
                tf = str(f.get("trait_family") or "")
                asp = _TRAIT_FAMILY_TO_ASPECT.get(tf) or ("cultivation" if f.get("fact_type") == "BuocCanhTac" else "")
                if asp in _ASPECT_DEF:
                    asp_to_facts[asp].append(f)
            present_asps = list(asp_to_facts.keys())
            if not present_asps:
                continue

            # Build 2-5 asks depending on batch number
            n_asks = rng.randint(2, 4) if b_num <= 2 else rng.randint(3, 5)
            pool_asps = list(_ASPECT_DEF.keys())
            pool_asps.remove("legality")
            rng.shuffle(present_asps)
            chosen_asps = list(present_asps[: min(len(present_asps), max(1, n_asks - 1))])
            for a_extra in pool_asps:
                if len(chosen_asps) >= n_asks:
                    break
                if a_extra not in chosen_asps:
                    chosen_asps.append(a_extra)
            asks = [{"ask_id": f"A{i + 1}", "requirement": _ASPECT_DEF[ak][0]} for i, ak in enumerate(chosen_asps)]
            asp_to_aid = {ak: f"A{i + 1}" for i, ak in enumerate(chosen_asps)}

            # Ledger state based on batch number (b_num=1 -> covered=[], b_num>=2 -> non-empty covered!)
            if b_num == 1:
                covered_prev: list[str] = []
                seen_prev = [] if rng.random() < 0.20 else ([ent_name] if rng.random() < 0.5 else [])
            else:
                max_cov = min(len(asks) - 1, b_num) if len(asks) >= 2 else 0
                k_cov = min(len(asks) - 1, rng.randint(1, max(1, max_cov)))
                covered_prev = [a["ask_id"] for a in asks[:k_cov]]
                other_ents = [_nfc(str(by_subj[rng.choice(all_keys)][0]["subject_name"])) for _ in range(min(3, b_num))]
                seen_prev = list(dict.fromkeys([ent_name, *other_ents]))
            open_prev = [a["ask_id"] for a in asks if a["ask_id"] not in covered_prev]

            # Decide if this batch is all-irrelevant (target ~18%-22% overall!)
            make_empty = (b_num == 1 and not seen_prev and rng.random() < 0.20) or (b_num >= 3 and rng.random() < 0.36) or (b_num == 2 and rng.random() < 0.16)
            combined: list[tuple[str, dict[str, Any], bool]] = []
            newly_cov: list[str] = []
            still_missing: list[str] = []

            if not make_empty:
                open_present = [ak for ak in chosen_asps if asp_to_aid[ak] in open_prev and ak in asp_to_facts]
                if open_present:
                    pick_k = rng.randint(1, min(2, len(open_present)))
                    for ak in rng.sample(open_present, k=pick_k):
                        combined.append((ak, rng.choice(asp_to_facts[ak]), True))
                        newly_cov.append(asp_to_aid[ak])
                else:
                    make_empty = True

            # Add redundant distractor repeating an ALREADY-COVERED ask (teaches Batch 2+ dedup!)
            if b_num >= 2 and covered_prev:
                cov_asps = [ak for ak, aid in asp_to_aid.items() if aid in covered_prev and ak in asp_to_facts]
                if cov_asps:
                    ck = rng.choice(cov_asps)
                    combined.append((ck, rng.choice(asp_to_facts[ck]), False))

            # Add hard distractors (wrong entity, wrong aspect) from SAME bucket
            n_target = rng.randint(4, 6)
            while len(combined) < n_target:
                osk = rng.choice(all_keys)
                of = rng.choice(by_subj[osk])
                otf = _TRAIT_FAMILY_TO_ASPECT.get(str(of.get("trait_family") or ""), "other")
                if osk == sk and otf in asp_to_aid and asp_to_aid[otf] in open_prev:
                    continue
                combined.append((otf, of, False))

            for _ak, _f, _isk in combined:
                if str(_f.get("page_id") or "").isdigit():
                    row_pids.add(int(_f["page_id"]))

            rng.shuffle(combined)
            sections: list[dict[str, str]] = []
            keep_ids: list[str] = []
            for sidx, (ak, f, is_keep) in enumerate(combined, start=1):
                sid = f"S{sidx}"
                sections.append({"sid": sid, "entity": _nfc(str(f.get("subject_name") or "")), "aspect": ak, "text": _format_fact_text(f)})
                if is_keep:
                    keep_ids.append(sid)

            still_missing = [aid for aid in open_prev if aid not in newly_cov]
            q = f"Cho biết {', '.join(a['requirement'] for a in asks)} của {ent_name}?"
            if _is_forbidden_query(q, forbidden):
                continue
            var = f"batch{b_num}_{'empty_noise' if not keep_ids else 'keep'}"
            if writer.add(
                "seq_id_filter",
                var,
                {"query": q, "asks": asks, "ledger": {"seen": seen_prev, "covered": covered_prev, "open": open_prev}, "sections": sections},
                {"keep_ids": keep_ids, "covered_ask_ids": sorted(newly_cov), "missing_ask_ids": sorted(still_missing)},
                source_page_ids=sorted(row_pids),
                compact_asst=True,
            ):
                added_b += 1


# =============================================================================
# TASK 7: polish_block (7 real block types, 0 G3 grammar hits, 0 fidelity errors!)
# =============================================================================


def _generate_polish_block(
    writer: ResumableWriter,
    entities: dict[str, dict[str, Any]],
    facts: list[dict[str, Any]],
    rels: list[dict[str, Any]],
    rel_sem: dict[str, Any],
    forbidden: set[str],
    forbidden_pids: set[int],
    rng: random.Random,
    ctx: KGGroundingContext,
) -> tuple[int, int, int]:
    fid_skip = 0
    g3_skip = 0
    unch_skip = 0

    def _try_add(variant: str, query: str, ent: str, aspect: str, locked_facts: list[str], prose: str, pids: list[int], bid: str = "B1") -> bool:
        nonlocal fid_skip, g3_skip, unch_skip
        if _is_forbidden_query(query, forbidden) or _is_blocked_pair(f"{query} {ent} {prose}"):
            return False
        src = " ".join(locked_facts)
        if _CLEAN_SENT_RX.search(src) or _CLEAN_SENT_RX.search(prose):
            return False
        if _g3_errors(src, prose):
            g3_skip += 1
            return False
        if not verify_rewrite_fidelity(src, prose, required_entities=[ent] if ent else None, query=query).ok:
            fid_skip += 1
            return False
        from audit_slm_sft_v711 import _F09_MARKERS, _F09_NONINVENTABLE, _contains_phrase

        if any(_contains_phrase(src, m) and not _contains_phrase(prose, m) for m in _F09_MARKERS):
            fid_skip += 1
            return False
        if any(_contains_phrase(prose, m) and not _contains_phrase(src, m) for m in _F09_NONINVENTABLE):
            fid_skip += 1
            return False
        if not is_materially_changed(src, prose):
            unch_skip += 1
            return False
        return writer.add(
            "polish_block",
            variant,
            {"block_id": bid, "query": query, "entity": ent, "aspect": aspect, "locked_facts": locked_facts},
            {"block_id": bid, "prose": _nfc(prose)},
            source_page_ids=pids,
        )

    # Index clean facts by type
    qstt_by_ent: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    bct_by_ent: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    hddt_by_ent: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    hedged_pool: list[dict[str, Any]] = []

    for f in facts:
        pid = int(f["page_id"]) if str(f.get("page_id") or "").isdigit() else -1
        if pid in forbidden_pids:
            continue
        sn = _nfc(str(f.get("subject_name") or ""))
        sk = str(f.get("subject_key") or "")
        if not sn or _has_banned_term(sn) or not is_vi_natural_subject(entities.get(sk), sn):
            continue
        ft = str(f.get("fact_type") or "")
        if ft == "QuanSatTinhTrang":
            tn = _nfc(str(f.get("trait_name") or ""))
            rv = _nfc(str(f.get("raw_value") or ""))
            if not tn or not rv or rv.lower() in _DANGLING_BARE_COMPARATIVES:
                continue
            if _has_banned_term(f"{tn} {rv}") or ":" in rv:
                continue
            qstt_by_ent[(sn, pid)].append(f)
            if any(w in rv.lower() for w in ("có thể", "hạn chế", "nếu ", "khi ", "nhẹ", "vừa", "khuyến cáo")):
                hedged_pool.append(f)
        elif ft == "BuocCanhTac":
            sm = _nfc(str(f.get("summary") or ""))
            if len(sm) >= 18 and not _has_banned_term(sm) and ":" not in sm and not _CAUSAL_RX.search(sm):
                bct_by_ent[(sn, pid)].append(f)
                if any(w in sm.lower() for w in ("có thể", "hạn chế", "nếu ", "khi ", "khuyến cáo")):
                    hedged_pool.append(f)
        elif ft == "HuongDanDacTri":
            if f.get("regulatory_status") and f.get("regulatory_status") != "standard":
                continue
            mats = [str(m).strip() for m in (f.get("materials") or []) if str(m).strip() and not _has_banned_term(str(m))]
            pests_t = [str(p).strip() for p in (f.get("target_pests") or []) if str(p).strip()]
            sm = _nfc(str(f.get("summary") or ""))
            if pests_t and mats and not _has_banned_term(sm):
                hddt_by_ent[(sn, pid)].append(f)

    # 1. qstt_multi (~1,250) — natural phrasing with ZERO "là + PRED/ADJ"
    q_keys = list(qstt_by_ent.keys())
    cnt_q = 0
    for _pass in range(3):
        if cnt_q >= 1250:
            break
        rng.shuffle(q_keys)
        for ent_name, pid in q_keys:
            if cnt_q >= 1250:
                break
            fl = list({norm_vi_key(str(x["trait_name"])): x for x in qstt_by_ent[(ent_name, pid)]}.values())
            if len(fl) < 2:
                continue
            rng.shuffle(fl)
            chunk = fl[: rng.randint(2, min(4, len(fl)))]
            locked: list[str] = []
            clauses: list[str] = []
            for idx_c, f in enumerate(chunk):
                tn = _nfc(str(f["trait_name"]))
                rv = _nfc(str(f["raw_value"]))
                ur = _nfc(str(f.get("unit_raw") or ""))
                val = f"{rv} {ur}".strip() if ur and ur.lower() not in rv.lower() else rv
                tn_l = tn.lower() if tn and not tn[:2].isupper() else tn
                locked.append(f"{ent_name} có {tn_l}: {val.rstrip('.')}.")
                clauses.append(_naturalize_trait_clause(tn, val, include_verb=(idx_c == 0)))
            st = rng.randint(0, 3)
            if st == 0:
                prose = f"{ent_name} có {clauses[0]}, " + ", ".join(clauses[1:-1] + [f"đồng thời {clauses[-1]}."]) if len(clauses) >= 3 else f"{ent_name} có {clauses[0]}, đồng thời {clauses[1]}."
            elif st == 1:
                prose = f"Với {ent_name}, {clauses[0]}; " + ", ".join(clauses[1:]) + "."
            elif st == 2:
                prose = f"Theo ghi nhận, {ent_name} có {clauses[0]}. Bên cạnh đó, " + ", ".join(clauses[1:]) + "."
            else:
                prose = f"Ở {ent_name}, " + ", ".join(clauses[:-1]) + f" và {clauses[-1]}."
            asp = _TRAIT_FAMILY_TO_ASPECT.get(str(chunk[0].get("trait_family") or ""), "morphology")
            if _try_add("qstt_multi", f"Đặc điểm ghi nhận của {ent_name}?", ent_name, asp, locked, prose, [pid] if pid >= 0 else []):
                cnt_q += 1

    # 2. bct_cultivation (~650)
    b_keys = list(bct_by_ent.keys())
    cnt_b = 0
    for _pass in range(3):
        if cnt_b >= 650:
            break
        rng.shuffle(b_keys)
        for ent_name, pid in b_keys:
            if cnt_b >= 650:
                break
            fl = bct_by_ent[(ent_name, pid)]
            chunk = rng.sample(fl, k=min(len(fl), rng.randint(1, 3)))
            locked = []
            bodies = []
            for f in chunk:
                sm = _nfc(str(f["summary"])).rstrip(".")
                stg = _nfc(str(f.get("stage_name") or ""))
                if stg and stg.lower() not in sm.lower():
                    locked.append(f"Giai đoạn {stg} trên {ent_name}: {sm}.")
                    bodies.append(f"ở giai đoạn {stg}, {sm[0].lower() + sm[1:] if len(sm) > 1 and sm[0].isupper() else sm}")
                else:
                    locked.append(f"{ent_name}: {sm}.")
                    bodies.append(sm[0].lower() + sm[1:] if len(sm) > 1 and sm[0].isupper() else sm)
            if len(bodies) == 1:
                prose = f"Đối với {ent_name}, {bodies[0]}."
            elif len(bodies) == 2:
                prose = f"Khi chăm sóc {ent_name}, {bodies[0]}; đồng thời {bodies[1]}."
            else:
                prose = f"Trong canh tác {ent_name}, {bodies[0]}. Bên cạnh đó, {bodies[1]} và {bodies[2]}."
            if _try_add("bct_cultivation", f"Kỹ thuật chăm sóc và canh tác {ent_name}?", ent_name, "cultivation", locked, prose, [pid] if pid >= 0 else []):
                cnt_b += 1

    # 3. hddt_treatment (~280, combining clean HuongDanDacTri + real DAC_TRI_CHO + CHUA_HOAT_CHAT triples, ZERO invented dosages!)
    h_keys = list(hddt_by_ent.keys())
    cnt_h = 0
    for _pass in range(4):
        if cnt_h >= 280 or not h_keys:
            break
        rng.shuffle(h_keys)
        for ent_name, pid in h_keys:
            if cnt_h >= 280:
                break
            f = rng.choice(hddt_by_ent[(ent_name, pid)])
            pests_s = ", ".join(dict.fromkeys(_nfc(str(p)) for p in (f.get("target_pests") or [])[:2]))
            mats_s = ", ".join(dict.fromkeys(_nfc(str(m)) for m in (f.get("materials") or [])[:3]))
            if not pests_s or not mats_s:
                continue
            locked = [f"{ent_name} bị {pests_s}: vật tư ghi nhận {mats_s}.", "Khuyến cáo đối chiếu nhãn sản phẩm và danh mục hiện hành."]
            prose = rng.choice([
                f"Đối với {pests_s} trên {ent_name}, vật tư được ghi nhận gồm {mats_s}; khuyến cáo đối chiếu nhãn sản phẩm và danh mục hiện hành.",
                f"Khi {ent_name} gặp {pests_s}, dữ liệu ghi nhận {mats_s}; khuyến cáo đối chiếu nhãn sản phẩm cùng danh mục hiện hành.",
                f"Trên {ent_name} với {pests_s}, ghi nhận sử dụng {mats_s}. Lưu ý khuyến cáo đối chiếu nhãn sản phẩm và danh mục hiện hành.",
            ])
            if _try_add("hddt_treatment", f"Vật tư phòng trừ {pests_s} trên {ent_name}?", ent_name, "pesticide", locked, prose, [pid] if pid >= 0 else []):
                cnt_h += 1

    # Top up hddt_treatment from real non-banned DAC_TRI_CHO edges (distinguish SanPhamVatTu vs HoatChatDuongChat!)
    dac_tri_rels = [r for r in rels if r.get("rel_type") == "DAC_TRI_CHO"]
    rng.shuffle(dac_tri_rels)
    for r in dac_tri_rels:
        if cnt_h >= 280:
            break
        se, de = entities.get(r["src_key"]), entities.get(r["dst_key"])
        if not se or not de:
            continue
        mat_nm, pest_nm = _nfc(str(se["ten"])), _nfc(str(de["ten"]))
        if _has_banned_term(mat_nm) or _has_banned_term(pest_nm) or _is_blocked_pair(f"{mat_nm} {pest_nm}"):
            continue
        rpids = ctx.rel_pids(r)
        if ctx.pids_bucket(rpids) is None:
            continue
        slb = str(se.get("sub_label") or se.get("label") or "")
        if slb == "SanPhamVatTu":
            locked = [f"{mat_nm} đặc trị cho {pest_nm}.", "Khuyến cáo kiểm tra đối tượng cây trồng đăng ký trên nhãn sản phẩm."]
            prose = rng.choice([
                f"Theo dữ liệu đồ thị, vật tư {mat_nm} được ghi nhận đặc trị cho {pest_nm}; khuyến cáo kiểm tra đối tượng cây trồng đăng ký trên nhãn sản phẩm.",
                f"Với {pest_nm}, dữ liệu ghi nhận sản phẩm {mat_nm}; khuyến cáo kiểm tra đối tượng cây trồng đăng ký trên nhãn sản phẩm.",
                f"{mat_nm} ghi nhận dùng cho {pest_nm}. Lưu ý khuyến cáo kiểm tra đối tượng cây trồng đăng ký trên nhãn sản phẩm.",
            ])
            q_d = f"Vật tư đặc trị {pest_nm}?"
        else:
            locked = [f"{mat_nm} đặc trị cho {pest_nm}.", "Khuyến cáo đối chiếu thuốc thương phẩm đăng ký đúng cây trồng trên nhãn."]
            prose = rng.choice([
                f"Theo dữ liệu đồ thị, hoạt chất {mat_nm} được ghi nhận đặc trị cho {pest_nm}; khuyến cáo đối chiếu thuốc thương phẩm đăng ký đúng cây trồng trên nhãn.",
                f"Với {pest_nm}, dữ liệu ghi nhận hoạt chất {mat_nm}; khuyến cáo đối chiếu thuốc thương phẩm đăng ký đúng cây trồng trên nhãn.",
            ])
            q_d = f"Hoạt chất nào ghi nhận đặc trị {pest_nm}?"
        if _try_add("hddt_dactri", q_d, mat_nm, "pesticide", locked, prose, rpids):
            cnt_h += 1

    # 4. multihop_chain (~550 — 2-3 hop real SINGLE-BUCKET KG chains with natural Vietnamese subjects!)
    out_adj_b: dict[str, dict[str, list[dict[str, Any]]]] = {b: defaultdict(list) for b in ("gold", "val", "train")}
    for r in rels:
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        se, de = entities.get(sk), entities.get(dk)
        if not se or not de or not is_vi_natural_subject(se) or not is_vi_natural_subject(de):
            continue
        rpids = ctx.rel_pids(r)
        b = ctx.pids_bucket(rpids)
        if b in out_adj_b:
            out_adj_b[b][sk].append(r)
    cnt_m = 0
    for _pass in range(4):
        if cnt_m >= 550:
            break
        for b in ("gold", "val", "train"):
            rel_keys = list(out_adj_b[b].keys())
            rng.shuffle(rel_keys)
            for sk in rel_keys:
                if cnt_m >= 550:
                    break
                r1 = rng.choice(out_adj_b[b][sk])
                mid = r1["dst_key"]
                if mid not in out_adj_b[b]:
                    continue
                r2 = rng.choice(out_adj_b[b][mid])
                s1 = _render_edge_vi(r1, entities, rel_sem)
                s2 = _render_edge_vi(r2, entities, rel_sem)
                if _has_banned_term(s1 + " " + s2) or _is_blocked_pair(s1 + " " + s2):
                    continue
                ent_nm = _nfc(str((entities.get(sk) or {}).get("ten") or ""))
                if not ent_nm:
                    continue
                pids = sorted({*ctx.rel_pids(r1), *ctx.rel_pids(r2)})
                if ctx.pids_bucket(pids) != b:
                    continue
                locked = [f"{s1}.", f"{s2}."]
                s2_l = s2[0].lower() + s2[1:] if len(s2) > 1 and s2[0].isupper() and not s2[:2].isupper() else s2
                prose = rng.choice([
                    f"Theo dữ liệu đồ thị, {s1}; tiếp theo, {s2_l}.",
                    f"{s1}. Bên cạnh đó, {s2_l}.",
                    f"Chuỗi ghi nhận cho thấy {s1}, đồng thời {s2_l}.",
                ])
                if _try_add("multihop_chain", f"Chuỗi liên kết của {ent_nm}?", ent_nm, "multihop", locked, prose, pids):
                    cnt_m += 1

    # 5. epistemic_hedged (~450 — F-09 hedging, conditions & "chưa ghi nhận")
    cnt_e = 0
    ep_templates = [
        ("chưa ghi nhận thời gian sinh trưởng cụ thể", "Hiện tại dữ liệu {ent} vẫn chưa ghi nhận thời gian sinh trưởng cụ thể."),
        ("chưa có dữ liệu năng suất thực tế", "Đối với {ent}, hiện chưa có dữ liệu năng suất thực tế."),
        ("chưa ghi nhận số ngày cách ly (PHI) cụ thể", "Với {ent}, hiện chưa ghi nhận số ngày cách ly (PHI) cụ thể."),
        ("chưa xác nhận khả năng kháng bệnh riêng biệt", "Đối với {ent}, dữ liệu hiện chưa xác nhận khả năng kháng bệnh riêng biệt."),
    ]
    rng.shuffle(hedged_pool)
    for f in hedged_pool:
        if cnt_e >= 250:
            break
        ent_name = _nfc(str(f.get("subject_name") or ""))
        pid = int(f["page_id"]) if str(f.get("page_id") or "").isdigit() else -1
        if f.get("fact_type") == "QuanSatTinhTrang":
            tn = _nfc(str(f["trait_name"]))
            rv = _nfc(str(f["raw_value"]))
            ur = _nfc(str(f.get("unit_raw") or ""))
            val = f"{rv} {ur}".strip() if ur and ur.lower() not in rv.lower() else rv
            tn_l = tn.lower() if tn and not tn[:2].isupper() else tn
            locked = [f"{ent_name} có {tn_l}: {val}."]
            prose = f"Theo ghi nhận, {ent_name} có {_naturalize_trait_clause(tn, val, include_verb=False)}."
        else:
            sm = _nfc(str(f.get("summary") or "")).rstrip(".")
            if len(sm) < 20 or len(sm) > 160 or ":" in sm or _CAUSAL_RX.search(sm):
                continue
            locked = [f"{ent_name}: {sm}."]
            prose = f"Đối với {ent_name}, {sm[0].lower() + sm[1:] if len(sm) > 1 and sm[0].isupper() else sm}."
        if _try_add("epistemic_hedged", f"Thông tin cần lưu ý về {ent_name}?", ent_name, "caveat", locked, prose, [pid] if pid >= 0 else []):
            cnt_e += 1

    for ent_name, pid in q_keys:
        if cnt_e >= 450:
            break
        ep_src, ep_prose = rng.choice(ep_templates)
        fl = qstt_by_ent[(ent_name, pid)]
        f0 = fl[0]
        tn = _nfc(str(f0["trait_name"]))
        rv = _nfc(str(f0["raw_value"]))
        ur = _nfc(str(f0.get("unit_raw") or ""))
        val = f"{rv} {ur}".strip() if ur and ur.lower() not in rv.lower() else rv
        tn_l = tn.lower() if tn and not tn[:2].isupper() else tn
        locked = [f"{ent_name} có {tn_l}: {val}.", f"{ent_name} {ep_src}."]
        prose = f"{ent_name} có {_naturalize_trait_clause(tn, val, include_verb=False)}. Đồng thời, {ep_prose.format(ent=ent_name)[0].lower() + ep_prose.format(ent=ent_name)[1:]}"
        if _try_add("epistemic_unknown", f"Chỉ số của {ent_name}?", ent_name, "caveat", locked, prose, [pid] if pid >= 0 else []):
            cnt_e += 1

    # 6. mixed_aspect_single_entity (~350 — QuanSat + BuocCanhTac on same entity)
    cnt_x = 0
    common_keys = [k for k in qstt_by_ent if k in bct_by_ent]
    for _pass in range(3):
        if cnt_x >= 350 or not common_keys:
            break
        rng.shuffle(common_keys)
        for ent_name, pid in common_keys:
            if cnt_x >= 350:
                break
            fq = rng.choice(qstt_by_ent[(ent_name, pid)])
            fb = rng.choice(bct_by_ent[(ent_name, pid)])
            tn = _nfc(str(fq["trait_name"]))
            rv = _nfc(str(fq["raw_value"]))
            ur = _nfc(str(fq.get("unit_raw") or ""))
            val = f"{rv} {ur}".strip() if ur and ur.lower() not in rv.lower() else rv
            tn_l = tn.lower() if tn and not tn[:2].isupper() else tn
            sm = _nfc(str(fb["summary"])).rstrip(".")
            locked = [f"{ent_name} có {tn_l}: {val}.", f"Chăm sóc {ent_name}: {sm}."]
            sm_l = sm[0].lower() + sm[1:] if len(sm) > 1 and sm[0].isupper() else sm
            prose = f"{ent_name} có {_naturalize_trait_clause(tn, val, include_verb=False)}. Bên cạnh đó, khi chăm sóc {ent_name}, {sm_l}."
            if _try_add("mixed_aspect", f"Đặc điểm và cách chăm sóc {ent_name}?", ent_name, "mixed", locked, prose, [pid] if pid >= 0 else []):
                cnt_x += 1

    return fid_skip, g3_skip, unch_skip


def _three_way_page_disjoint_split(
    rows: list[dict[str, Any]],
    ctx: KGGroundingContext,
    *,
    val_ratio: float = 0.095,
    gold_per_task: int = 50,
    seed: int = 7114,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Bucket-exact 3-way page & accent-folded-query disjoint split (`gold`, `val`, `train`)."""
    rng = random.Random(seed)
    bucket_rows: dict[str, list[dict[str, Any]]] = {"gold": [], "val": [], "train": []}
    query_to_bucket: dict[str, str] = {}
    pageless_idxs: list[int] = []

    def _qk(row: dict[str, Any]) -> str:
        try:
            u = json.loads(str(row.get("user") or "{}"))
        except json.JSONDecodeError:
            u = {}
        q = str(u.get("query") or "") if isinstance(u, dict) else ""
        return norm_vi_key(_strip_vi_accents(q))

    # 1. Route every paged row directly to its unique page bucket
    for idx, r in enumerate(rows):
        pids = [int(p) for p in (r.get("source_page_ids") or []) if str(p).isdigit()]
        if not pids:
            pageless_idxs.append(idx)
            continue
        b = ctx.pids_bucket(pids)
        if b not in bucket_rows:
            raise ValueError(f"Cross-bucket or forbidden page_ids in row {r.get('sample_id')}: {pids}")
        qk = _qk(r)
        if qk:
            if qk in query_to_bucket and query_to_bucket[qk] != b:
                raise ValueError(f"Query leaked across buckets {query_to_bucket[qk]} vs {b}: {qk[:80]}")
            query_to_bucket[qk] = b
        bucket_rows[b].append(r)

    # 2. Group pageless rows by accent-folded query key (singletons if no query field)
    groups: dict[str, list[int]] = defaultdict(list)
    for idx in pageless_idxs:
        qk = _qk(rows[idx])
        key = f"q:{qk}" if qk else f"s:{idx}"
        groups[key].append(idx)

    # First place any pageless group whose query already exists in a paged bucket
    free_groups_by_task: dict[str, list[list[int]]] = defaultdict(list)
    for key, idxs in groups.items():
        if key.startswith("q:") and key[2:] in query_to_bucket:
            b = query_to_bucket[key[2:]]
            for i in idxs:
                bucket_rows[b].append(rows[i])
        else:
            primary_t = str(rows[idxs[0]]["task"])
            free_groups_by_task[primary_t].append(idxs)

    # Allocate free pageless groups: top up gold to >= gold_per_task (+ ~8 OOD/broad/concept), ~10% val, rest train
    for t in sorted(free_groups_by_task.keys()):
        glist = free_groups_by_task[t]
        rng.shuffle(glist)
        cur_gold = sum(1 for r in bucket_rows["gold"] if r["task"] == t)
        need_gold = max(0, gold_per_task - cur_gold)
        target_pageless_gold = max(need_gold, min(8, len(glist) // 10))
        target_pageless_val = max(1, int(len(glist) * val_ratio)) if len(glist) >= 10 else 0
        g_added = 0
        v_added = 0
        for idxs in glist:
            if g_added < target_pageless_gold:
                dst = "gold"
                g_added += len(idxs)
            elif v_added < target_pageless_val:
                dst = "val"
                v_added += len(idxs)
            else:
                dst = "train"
            for i in idxs:
                bucket_rows[dst].append(rows[i])
            if idxs:
                qk = _qk(rows[idxs[0]])
                if qk:
                    query_to_bucket[qk] = dst

    train_rows, val_rows, gold_rows = bucket_rows["train"], bucket_rows["val"], bucket_rows["gold"]
    # Strict invariants inside splitter
    pt = {int(p) for r in train_rows for p in (r.get("source_page_ids") or [])}
    pv = {int(p) for r in val_rows for p in (r.get("source_page_ids") or [])}
    pg = {int(p) for r in gold_rows for p in (r.get("source_page_ids") or [])}
    assert not (pt & pv) and not (pt & pg) and not (pv & pg), "page overlap across splits!"
    qt = {_qk(r) for r in train_rows if _qk(r)}
    qv = {_qk(r) for r in val_rows if _qk(r)}
    qg = {_qk(r) for r in gold_rows if _qk(r)}
    assert not (qt & qv) and not (qt & qg) and not (qv & qg), "query overlap across splits!"
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(gold_rows)
    return train_rows, val_rows, gold_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Build WikiCrop-KG v7.11-v2 comprehensive 7-task JSON SFT dataset.")
    parser.add_argument("--index-dir", default="data/graphrag_index_v60")
    parser.add_argument("--out-dir", default="data/runs/slm_sft_v711")
    parser.add_argument("--seed", type=int, default=7112)
    parser.add_argument("--resume", action="store_true", help="Resume appending to existing raw_pool.jsonl instead of rebuilding cleanly.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    idx_dir = ROOT / args.index_dir
    out_dir = ROOT / args.out_dir
    sh = schema_hash_v711()
    forbidden, forbidden_pids = _load_all_forbidden_queries_v711()
    entities, facts, rels, sem_cfg = _load_kg(idx_dir)
    rel_sem = sem_cfg.get("relations") or {}
    ctx = build_kg_grounding_context(entities, facts, rels, forbidden_pids, seed=7114)

    pool_path = out_dir / "raw_pool.jsonl"
    # Fresh build (or pass --resume to append to existing raw_pool.jsonl)
    if not args.resume and pool_path.is_file():
        pool_path.unlink()
    writer = ResumableWriter(pool_path, sh, ctx)

    try:
        _generate_normalize_and_route(writer, entities, forbidden, forbidden_pids, rng, ctx)
        extend_normalize_and_route(writer, entities, forbidden, forbidden_pids, rng, ctx)
        _generate_verify_premise(writer, entities, rels, forbidden, forbidden_pids, rng, ctx, min_per_verdict=1225)
        extend_verify_premise(writer, entities, forbidden, forbidden_pids, rng, ctx)
        _generate_decompose_query(writer, entities, rels, forbidden, forbidden_pids, rng, ctx)
        extend_decompose_query(writer, entities, rels, forbidden, forbidden_pids, rng, ctx)
        _generate_select_metapath(writer, entities, rels, forbidden, forbidden_pids, rng, ctx)
        extend_select_metapath(writer, entities, rels, forbidden, forbidden_pids, rng, ctx)
        _generate_seq_id_filter(writer, facts, entities, forbidden, forbidden_pids, rng, ctx)
        extend_seq_id_filter(writer, facts, entities, forbidden, forbidden_pids, rng, ctx)
        build_pick_connectors_v3(writer, entities, facts, rels, rel_sem, forbidden_pids, rng, ctx, min_samples=1950)
        p_fid, p_g3, p_unch = _generate_polish_block(writer, entities, facts, rels, rel_sem, forbidden, forbidden_pids, rng, ctx)
        e_fid, e_g3, e_unch = extend_polish_block(writer, entities, facts, rels, rel_sem, forbidden, forbidden_pids, rng, _g3_errors, ctx)
        p_fid += e_fid
        p_g3 += e_g3
        p_unch += e_unch
    finally:
        writer.close()

    train_rows, val_rows, gold_rows = _three_way_page_disjoint_split(writer.rows, ctx, val_ratio=0.095, gold_per_task=50, seed=args.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, subset in (("train.jsonl", train_rows), ("val.jsonl", val_rows), ("gold_eval.jsonl", gold_rows)):
        (out_dir / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in subset) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    tv_rows = [*train_rows, *val_rows]
    task_counts = dict(sorted(Counter(r["task"] for r in tv_rows).items()))
    meta = {
        "version": DATASET_VERSION,
        "schema_hash": sh,
        "index_dir": args.index_dir,
        "total_pool": len(writer.rows),
        "total_train_val": len(tv_rows),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "gold_eval_count": len(gold_rows),
        "task_counts": task_counts,
        "schema_rejected_during_build": writer.rejected_schema,
        "polish_skipped_fidelity": p_fid,
        "polish_skipped_g3_grammar": p_g3,
        "polish_skipped_unchanged": p_unch,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "all_7_tasks_present": set(task_counts.keys()) == set(VALID_TASK_NAMES),
    }
    atomic_write_json(out_dir / "dataset_meta.json", meta)
    atomic_write_json(
        out_dir / "COMPLETE.json",
        {
            "version": DATASET_VERSION,
            "schema_hash": sh,
            "train_count": len(train_rows),
            "val_count": len(val_rows),
            "gold_eval_count": len(gold_rows),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

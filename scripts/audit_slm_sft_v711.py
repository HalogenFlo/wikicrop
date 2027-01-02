"""Bộ kiểm định chất lượng tự động 10 cổng (`G1..G10`) cho SFT WikiCrop-KG v7.11.0-v3."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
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

from eval_slm_sft_helper import _strip_vi_accents
from scripts.archive.build_slm_sft_v66 import _load_all_forbidden_queries
from v711_kg_grounding import (
    FOREIGN_CRAWL_BAN_RE,
    are_graft_compatible,
    build_kg_grounding_context,
)

from wikicrop_kg.core.contracts_v711 import (
    VALID_TASK_NAMES,
    atomic_write_json,
    schema_hash_v711,
    validate_task_payload,
)
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.local_ai.fidelity_verifier import (
    is_materially_changed,
    verify_rewrite_fidelity,
)

DEFAULT_SFT_DIR = ROOT / "data" / "runs" / "slm_sft_v711"
DEFAULT_QUERIES_72_PATH = ROOT / "data" / "benchmark" / "queries_72.json"
DEFAULT_SPOTCHECK_PATH = DEFAULT_SFT_DIR / "v711_sft_v4_spotcheck_350.json"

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

# G3: Chặn các mẫu ngữ pháp tiếng Việt máy móc `{thuộc tính} là {động/tính từ}`
_G3_AWKWARD_LA_HEADS: tuple[str, ...] = (
    "vượt", "đạt", "cao", "thấp", "ngắn", "dài", "tốt", "khá", "mạnh", "yếu",
    "nhiều", "ít", "tăng", "giảm", "kháng", "nhiễm", "chịu", "ngọt", "chua",
    "đắng", "mềm", "cứng", "dẻo", "thơm", "xanh", "vàng", "trắng", "nâu", "đỏ",
    "đen", "lớn", "nhỏ", "to", "khỏe", "nhẹ", "vừa", "sớm", "muộn", "nhanh",
    "chậm", "dao động", "khoảng", "từ", "trên", "dưới", "không bị", "chưa bị",
)
_G3_AWKWARD_ATTRS: tuple[str, ...] = (
    "năng suất", "thời gian sinh trưởng", "chiều cao", "khối lượng 1.000 hạt",
    "khối lượng 100 hạt", "khối lượng hạt", "khối lượng", "kích thước",
    "màu sắc thịt quả", "màu sắc vỏ quả", "màu sắc quả", "màu sắc lá", "màu sắc hạt",
    "màu sắc", "vị quả", "hương vị", "độ cứng thịt quả", "đặc điểm hạt",
    "chất lượng", "tỷ lệ gạo nguyên", "tỷ lệ bạc bụng", "hàm lượng amylose",
    "hàm lượng protein", "khả năng chịu hạn", "khả năng chịu mặn", "khả năng chống đổ",
    "khả năng đẻ nhánh", "khả năng kháng bệnh", "kháng bệnh đạo ôn", "sức sinh trưởng",
    "chiều dài hạt", "số hạt trên quả", "thời gian thu hoạch", "độ brix", "độ ph",
)
_G3_LA_RX = re.compile(
    r"(?<!\w)(?:"
    + "|".join(sorted((re.escape(unicodedata.normalize("NFC", a).lower()) for a in _G3_AWKWARD_ATTRS), key=len, reverse=True))
    + r")\s+là\s+(?:"
    + "|".join(sorted((re.escape(unicodedata.normalize("NFC", h).lower()) for h in _G3_AWKWARD_LA_HEADS), key=len, reverse=True))
    + r")(?!\w)"
)
_G3_GENERIC_LA_RX = re.compile(
    r"(?<!\w)là\s+(?:vượt|đạt|cao hơn|thấp hơn|ngắn hơn|dài hơn|tăng đáng kể|giảm đáng kể|kháng|nhiễm|mềm|cứng|ngọt|đắng|tốt|khá|nhẹ|vừa)(?!\w)"
)
_G3_DUP_WORD_RX = re.compile(r"\b([A-Za-zÀ-ỹĐđ]{2,})\s+\1\b", re.IGNORECASE)
_G3_CAUSAL_RX = re.compile(r"\b(?:vì\s+vậy|do\s+đó|suy\s+ra|cho\s+nên)\b", re.IGNORECASE)

# G5: Chặn chuỗi giả / placeholder shortcut
_G5_PLACEHOLDERS: tuple[str, ...] = (
    "Mắt xích ",
    "Nội dung cho ý hỏi",
    "Thông tin bổ sung về",
    "Dữ kiện nông học của",
    "có đặc điểm ghi nhận.",
)

_NUM_RX = re.compile(r"\d+(?:[.,]\d+)?")
_CODE_RX = re.compile(r"\b[A-Za-zĐđ]{1,6}\d{2,}[A-Za-z0-9.-]*\b")
_F09_MARKERS = ("chưa ghi nhận", "chưa có dữ liệu", "chưa xác nhận", "có thể", "hạn chế", "đối chiếu nhãn", "kiểm tra đối tượng")
_F09_NONINVENTABLE = ("có thể", "chưa ghi nhận", "chưa có dữ liệu", "chưa xác nhận")
_CONCEPT_SCALE = ("phi", "thời gian cách ly", "độ bền gel", "amylose", "4 đúng", "ipm", "brix", "ph", "độ mặn")
_G3_PLACE_RX = re.compile(r"[,\.]+\s+(?:đồng bằng sông|tây nguyên|đông nam bộ|việt nam)\b")


def _norm_ascii(text: str) -> str:
    return norm_vi_key(_strip_vi_accents(unicodedata.normalize("NFC", text or ""))).casefold()


def _norm_phrase(text: str) -> str:
    return norm_vi_key(unicodedata.normalize("NFC", text or "")).casefold()


def _contains_phrase(text: str, phrase: str) -> bool:
    t = re.sub(r"[^\w\s]", " ", _norm_phrase(text))
    p = re.sub(r"[^\w\s]", " ", _norm_phrase(phrase))
    p_clean = re.sub(r"\s+", " ", p).strip()
    t_clean = re.sub(r"\s+", " ", t).strip()
    return f" {p_clean} " in f" {t_clean} "


def _query_entity_leaks(query: str, prose: str, allowed: list[str]) -> list[str]:
    # Only multi-word proper-name spans and uppercase identifier codes are entities.
    # Single capitalized Vietnamese words are common sentence starters and nouns.
    named_spans = re.findall(
        r"\b[A-ZÀ-ỸĐ][a-zà-ỹđ]+(?:\s+[A-ZÀ-ỸĐ][a-zà-ỹđ]+)+\b", query
    )
    codes = re.findall(r"\b[A-ZĐ]{1,8}\d{2,}[A-Za-z0-9.-]*\b", query)
    allowed_text = " ".join(str(value) for value in allowed if value)
    out = []
    for token in [*named_spans, *codes]:
        if not _contains_phrase(allowed_text, token) and _contains_phrase(prose, token):
            out.append(token)
    return sorted(set(out))

def _pb_group(row: dict[str, Any]) -> str:
    if row.get("task") != "polish_block":
        return ""
    variant = str(row.get("variant") or "").casefold()
    for group in ("qstt", "bct", "hddt", "multihop", "epistemic", "mixed", "broad"):
        if group in variant:
            return group
    return ""


def _g3_errors(src_text: str, prose: str) -> list[str]:
    errs = _check_g3_prose(src_text, prose)
    low = prose.casefold()
    for label, pat in (("co_co", r"\bcó\b[^.!?;]*\bcó\b"), ("khi_khi", r"\bkhi\b[^.!?;]*,?\s*khi\b"), ("dat_dat", r"\bđạt\b[^.!?;]*\bđạt\b")):
        if re.search(pat, low):
            errs.append(label)
    if re.search(r"\.\.(?!\.)", prose):
        errs.append("double_period")
    if _G3_PLACE_RX.search(prose):
        errs.append("lowercase_place_after_punctuation")
    for match in _G3_DUP_WORD_RX.finditer(prose):
        if match.group(1).casefold() not in {"vừa", "ngày", "cây", "năm"}:
            errs.append("adjacent_duplicate_word")
            break
    return errs


def _load_forbidden() -> tuple[set[str], set[int]]:
    forbidden: set[str] = set(_load_all_forbidden_queries())
    for q in _EMBEDDED_FORBIDDEN_STRESS:
        forbidden.add(norm_vi_key(q))
        forbidden.add(norm_vi_key(_strip_vi_accents(q)))
    if DEFAULT_QUERIES_72_PATH.is_file():
        data = json.loads(DEFAULT_QUERIES_72_PATH.read_text(encoding="utf-8"))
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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _shannon_3gram_entropy(texts: list[str]) -> float:
    cnt: Counter[tuple[str, str, str]] = Counter()
    for t in texts:
        toks = re.findall(r"[A-Za-zÀ-ỹĐđ0-9]+", norm_vi_key(t))
        for i in range(len(toks) - 2):
            cnt[(toks[i], toks[i + 1], toks[i + 2])] += 1
    total = sum(cnt.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in cnt.values())


def _mask_query_skeleton(query: str, entities: list[str]) -> str:
    s = query
    for e in sorted((x for x in entities if x), key=len, reverse=True):
        s = re.sub(re.escape(e), "<ENT>", s, flags=re.IGNORECASE)
    s = _NUM_RX.sub("<NUM>", s)
    return re.sub(r"\s+", " ", norm_vi_key(s)).strip()


def _load_tokenizer() -> tuple[Any | None, str]:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True, trust_remote_code=False)
        return tok, "EXACT_QWEN3_1_7B"
    except (ImportError, OSError, RuntimeError, ValueError):
        return None, "EST_CHARS_DIV_2_6"


def _tok_len(tok: Any | None, text: str) -> int:
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False))
    return max(1, int(len(text) / 2.6))


def _check_g3_prose(src_text: str, prose: str) -> list[str]:
    errs: list[str] = []
    if prose != unicodedata.normalize("NFC", prose):
        errs.append("non_nfc")
    low = unicodedata.normalize("NFC", prose).lower()
    m1 = _G3_LA_RX.search(low)
    if m1:
        errs.append(f"awkward_attr_la:{m1.group(0)}")
    m2 = _G3_GENERIC_LA_RX.search(low)
    if m2:
        errs.append(f"awkward_generic_la:{m2.group(0)}")
    for mw in _G3_DUP_WORD_RX.finditer(prose):
        w = mw.group(1).lower()
        if w not in {"vừa", "ngày", "cây", "năm"}:
            errs.append(f"dup_word:{w}")
            break
    if ":" in prose and ":" in src_text and len(prose) >= 60 and prose.count(":") >= 2:
        errs.append("robotic_multi_colons")
    if _G3_CAUSAL_RX.search(prose) and not _G3_CAUSAL_RX.search(src_text):
        errs.append("hallucinated_causal")
    return errs


def run_audit(sft_dir: Path, *, max_seq_len: int = 2048, spotcheck_out: Path | None = None) -> dict[str, Any]:
    train_rows = _read_jsonl(sft_dir / "train.jsonl")
    val_rows = _read_jsonl(sft_dir / "val.jsonl")
    gold_rows = _read_jsonl(sft_dir / "gold_eval.jsonl")
    meta = json.loads((sft_dir / "dataset_meta.json").read_text(encoding="utf-8")) if (sft_dir / "dataset_meta.json").is_file() else {}

    all_tv = [*train_rows, *val_rows]
    all_rows = [*all_tv, *gold_rows]
    sh = schema_hash_v711()
    forbidden_q, forbidden_pids = _load_forbidden()
    tok, tok_mode = _load_tokenizer()

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_tv:
        by_task[str(r.get("task") or "")].append(r)

    gates: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # G1: Schema, cross-field refs, exact Qwen3 prefix & token budget
    # ------------------------------------------------------------------
    g1_schema_errs: list[str] = []
    g1_over_len: list[tuple[str, int]] = []
    g1_sh_mismatch = 0
    tok_by_task: dict[str, list[int]] = defaultdict(list)
    comp_tok_by_task: dict[str, list[int]] = defaultdict(list)
    for r in all_rows:
        t = str(r.get("task") or "")
        ok, err = validate_task_payload(t, str(r.get("user") or ""), str(r.get("assistant") or ""))
        if not ok:
            g1_schema_errs.append(f"{t}:{err}")
        if r.get("schema_hash") != sh:
            g1_sh_mismatch += 1
        prompt = (
            f"<|im_start|>system\n{r['system']}<|im_end|>\n"
            f"<|im_start|>user\n{r['user']}\n/no_think<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        comp = f"{r['assistant']}<|im_end|>"
        pt_len = _tok_len(tok, prompt)
        ct_len = _tok_len(tok, comp)
        full_len = pt_len + ct_len
        tok_by_task[t].append(full_len)
        comp_tok_by_task[t].append(ct_len)
        if full_len > max_seq_len:
            g1_over_len.append((t, full_len))

    tok_stats: dict[str, dict[str, Any]] = {}
    total_comp_tokens = sum(sum(v) for v in comp_tok_by_task.values()) or 1
    for t in sorted(tok_by_task):
        ls = sorted(tok_by_task[t])
        n = len(ls)
        ct_sum = sum(comp_tok_by_task[t])
        tok_stats[t] = {
            "count": n,
            "p50": ls[int(n * 0.50)],
            "p95": ls[int(n * 0.95)],
            "p99": ls[int(n * 0.99)],
            "max": ls[-1],
            "avg_completion_tokens": round(ct_sum / max(1, n), 1),
            "completion_token_share_pct": round(100.0 * ct_sum / total_comp_tokens, 2),
        }

    gates["G1_schema_and_tokens"] = {
        "pass": (len(g1_schema_errs) == 0 and g1_sh_mismatch == 0 and len(g1_over_len) == 0 and len(all_tv) > 0),
        "level": "HARD",
        "tokenizer": tok_mode,
        "train_window_checked": max_seq_len,
        "observed_max_tokens": max((max(v) for v in tok_by_task.values()), default=0),
        "schema_errors": len(g1_schema_errs),
        "schema_error_samples": g1_schema_errs[:5],
        "schema_hash_mismatch": g1_sh_mismatch,
        "over_max_seq_len": len(g1_over_len),
        "over_samples": g1_over_len[:5],
    }

    # ------------------------------------------------------------------
    # G2: 100% factual fidelity & anti-copy on polish_block
    # ------------------------------------------------------------------
    g2_fid_errs: list[str] = []
    g2_unchanged = 0
    for r in [x for x in all_rows if x.get("task") == "polish_block"]:
        u = json.loads(r["user"])
        a = json.loads(r["assistant"])
        src = " ".join(u["locked_facts"])
        prose = a["prose"]
        req_ents = [u["entity"]] if u.get("entity") else None
        chk = verify_rewrite_fidelity(src, prose, required_entities=req_ents, query=u["query"])
        if not chk.ok:
            g2_fid_errs.append(f"{r.get('variant')}:{chk.reasons[:2]}")
        for marker in _F09_MARKERS:
            if _contains_phrase(src, marker) and not _contains_phrase(prose, marker):
                g2_fid_errs.append(f"{r.get('variant')}:dropped_f09:{marker}")
        for marker in _F09_NONINVENTABLE:
            if _contains_phrase(prose, marker) and not _contains_phrase(src, marker):
                g2_fid_errs.append(f"{r.get('variant')}:invented_f09:{marker}")
        leaks = _query_entity_leaks(u.get("query", ""), prose, [*u.get("locked_facts", []), u.get("entity", "")])
        if leaks:
            g2_fid_errs.append(f"{r.get('variant')}:query_entity_leak:{leaks[:3]}")
        if not is_materially_changed(src, prose):
            g2_unchanged += 1
    gates["G2_polish_fidelity"] = {
        "pass": (len(g2_fid_errs) == 0 and g2_unchanged == 0),
        "level": "HARD",
        "fidelity_failures": len(g2_fid_errs),
        "fidelity_samples": g2_fid_errs[:5],
        "unchanged_copies": g2_unchanged,
    }

    # ------------------------------------------------------------------
    # G3: Vietnamese grammar & fluency lint on polish_block
    # ------------------------------------------------------------------
    g3_errs: list[str] = []
    for r in [x for x in all_rows if x.get("task") == "polish_block"]:
        u = json.loads(r["user"])
        a = json.loads(r["assistant"])
        errs = _g3_errors(" ".join(u["locked_facts"]), a["prose"])
        if errs:
            g3_errs.append(f"{r.get('variant')}:{errs[0]} -> {a['prose'][:90]}")
    gates["G3_vi_grammar_lint"] = {
        "pass": len(g3_errs) == 0,
        "level": "HARD",
        "violations": len(g3_errs),
        "samples": g3_errs[:6],
    }

    # ------------------------------------------------------------------
    # G4: Independent oracle & cross-field invariants
    # ------------------------------------------------------------------
    g4_errs: list[str] = []
    for r in all_rows:
        t = r.get("task")
        u = json.loads(r["user"])
        a = json.loads(r["assistant"])
        if t == "decompose_query":
            if a["query_type"] == "SINGLE_CONJUNCTIVE" and a["logic"] != "AND":
                g4_errs.append("conjunctive_not_and")
            q_low = norm_vi_key(u["query"])
            q_literal = u["query"].casefold().rstrip(".?!")
            for ask in a["asks"]:
                span = str(ask.get("span") or "").casefold().rstrip(".?!")
                if span and span not in q_literal:
                    g4_errs.append(f"ask_span_not_literal:{span[:40]}")
            for ent in u.get("linked_entities") or []:
                ent_a = _norm_ascii(ent)
                q_a = _norm_ascii(u["query"])
                if _norm_phrase(ent) not in _norm_phrase(u["query"]) and ent_a not in q_a:
                    ent_toks = set(re.findall(r"[a-z0-9]+", ent_a))
                    q_toks = set(re.findall(r"[a-z0-9]+", q_a))
                    if not ent_toks or not ent_toks.issubset(q_toks):
                        g4_errs.append(f"linked_entity_absent:{ent[:40]}")
            if re.search(r"\b(?:khong|chua|it)\s+nhiem\b", q_low) and not any(x["negative_constraint"] for x in a["asks"]):
                g4_errs.append(f"missed_neg_constraint:{u['query'][:50]}")
            blob = norm_vi_key(" ".join(a["shared_entities"]) + " " + " ".join(f"{x['subject']} {x['requirement']} {x['span']}" for x in a["asks"]))
            for num in _NUM_RX.findall(u["query"]):
                if num.replace(",", ".") not in blob and num not in blob:
                    g4_errs.append(f"dropped_num:{num}")
            for code in _CODE_RX.findall(u["query"]):
                if norm_vi_key(code) not in blob:
                    g4_errs.append(f"dropped_code:{code}")
        elif t == "select_metapath":
            op = a.get("op")
            anchors = u.get("anchors") or []
            if (op == "BRIDGE" and len(anchors) < 2) or (op == "CHAIN" and len(anchors) != 1):
                g4_errs.append(f"metapath_anchor_op:{op}:{len(anchors)}")
        elif t == "pick_connectors":
            blocks = u.get("blocks") or []
            conns = a.get("connectors") or []
            prev_entity = ""
            prev_preview = ""
            for block, conn in zip(blocks, conns):
                if conn == "tiep":
                    ent = _norm_phrase(str(block.get("entity") or ""))
                    preview = _norm_phrase(str(block.get("preview") or ""))
                    if ent and ent not in preview:
                        g4_errs.append("tiep_entity_not_in_preview")
                    prev_e_norm = _norm_phrase(prev_entity)
                    if prev_e_norm and ent and ent != prev_e_norm and ent not in _norm_phrase(prev_preview) and prev_e_norm not in preview:
                        g4_errs.append("tiep_chain_disconnected")
                prev_entity = str(block.get("entity") or "")
                prev_preview = str(block.get("preview") or "")
        elif t == "seq_id_filter":
            cov = set(a["covered_ask_ids"])
            mis = set(a["missing_ask_ids"])
            if cov & mis:
                g4_errs.append("seq_covered_missing_overlap")
            led_cov = set(u["ledger"]["covered"])
            if led_cov & mis:
                g4_errs.append("seq_ledger_covered_marked_missing")
            expected_missing = set(u["ledger"].get("open", [])) - cov
            if mis != expected_missing:
                g4_errs.append("seq_missing_not_open_minus_covered")

    # v4 KG-grounding HARD invariants across ALL rows (train + val + gold_eval)
    idx_dir = ROOT / "data" / "graphrag_index_v60"
    kg_ents: dict[str, dict[str, Any]] = {}
    for ln in (idx_dir / "entities.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            eo = json.loads(ln)
            ek = str(eo.get("entity_key") or "").strip()
            if ek:
                kg_ents[ek] = eo
    kg_facts = [json.loads(ln) for ln in (idx_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    kg_rels = [json.loads(ln) for ln in (idx_dir / "relationships.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ctx = build_kg_grounding_context(kg_ents, kg_facts, kg_rels, forbidden_pids, seed=7114)

    vat_tu_non_material_errors = 0
    foreign_or_raw_latin_subject_errors = 0
    incoherent_multicrop_or_graft_errors = 0
    _vat_tu_rx = re.compile(r"\bvật tư\s+([A-ZÀ-ỸĐ][^\n,?.;:()]{1,35})")
    _co_vars = (
        "v3_long_multicrop_hybrid",
        "valid_multi_plant_4_6",
        "v3_long_valid_broad",
        "comparative",
        "comp_cond",
        "long_multicrop_overview",
        "v3_broad_long",
    )
    for r in all_rows:
        t = str(r.get("task") or "")
        var = str(r.get("variant") or "")
        u = json.loads(r["user"])
        if t == "polish_block" and var == "hddt_composition":
            ent_nm = str(u.get("entity") or "")
            if ctx.is_non_material_bio_name(ent_nm):
                vat_tu_non_material_errors += 1
        q_txt = str(u.get("query") or "")
        for m in _vat_tu_rx.finditer(q_txt):
            cand = m.group(1).strip()
            for stop in (" cung cấp", " chứa ", " đặc trị", " nào", " gì", " có "):
                if stop in cand.casefold():
                    cand = cand[: cand.casefold().index(stop)].strip()
            if ctx.is_non_material_bio_name(cand):
                vat_tu_non_material_errors += 1
                break
        # Foreign / raw Latin subject check on user fields
        chk_texts = [q_txt]
        if isinstance(u.get("entity"), str):
            chk_texts.append(u["entity"])
        for lst_k in ("linked_entities", "anchors"):
            for it in u.get(lst_k) or []:
                if isinstance(it, str):
                    chk_texts.append(it)
        for sec in u.get("sections") or []:
            if isinstance(sec, dict) and isinstance(sec.get("entity"), str):
                chk_texts.append(sec["entity"])
        for blk in u.get("blocks") or []:
            if isinstance(blk, dict) and isinstance(blk.get("entity"), str):
                chk_texts.append(blk["entity"])
        for lf in u.get("locked_facts") or []:
            if isinstance(lf, str):
                chk_texts.append(lf)
        if any(FOREIGN_CRAWL_BAN_RE.search(tx) for tx in chk_texts if tx):
            foreign_or_raw_latin_subject_errors += 1

        # Cohort coherence on multi-crop comparison/conversion/broad variants
        if any(var.startswith(pv) for pv in _co_vars):
            plant_nms: list[str] = []
            if t == "decompose_query":
                plant_nms = [str(x) for x in (u.get("linked_entities") or []) if x]
            elif t == "verify_premise":
                prof = str(u.get("plant_profile") or "")
                if prof and prof != "không xác định":
                    for part in prof.split(";"):
                        nm = part.split("(", 1)[0].strip()
                        if nm:
                            plant_nms.append(nm)
            elif t == "seq_id_filter":
                for ask in u.get("asks") or []:
                    req = str(ask.get("requirement") or "")
                    if ":" in req:
                        plant_nms.append(req.split(":", 1)[0].strip())
            elif t == "normalize_and_route" and var.startswith("v3_long_multicrop_hybrid"):
                a_obj = json.loads(r["assistant"])
                nq_txt = str(a_obj.get("normalized_query") or "")
                for pat_nr in (
                    r"trồng xen\s+(.+?)\s+ở\s+",
                    r"^Giữa\s+(.+?),\s*khi\s+",
                    r"chuyển đổi giữa\s+(.+?)\s+cho vùng\s+",
                    r"đồng thời về\s+(.+?),\s*cụ thể",
                ):
                    mm = re.search(pat_nr, nq_txt)
                    if mm:
                        seg = mm.group(1).strip()
                        for part in re.split(r",\s*|\s+và\s+", seg):
                            if part.strip():
                                plant_nms.append(part.strip())
                        break
            known_cohorts: set[str] = set()
            has_weed = False
            for pn in dict.fromkeys(plant_nms):
                nk = norm_vi_key(pn)
                co = ctx.name_to_cohort.get(nk)
                if co == "khac":
                    has_weed = True
                elif co:
                    known_cohorts.add(co)
            if has_weed or len(known_cohorts) > 1:
                incoherent_multicrop_or_graft_errors += 1

        # Graft compatibility on 2-anchor "gốc ghép" rows
        if t in {"select_metapath", "decompose_query"} and "gốc ghép" in q_txt.casefold():
            pair = u.get("anchors") if t == "select_metapath" else u.get("linked_entities")
            if isinstance(pair, list) and len(pair) == 2 and not are_graft_compatible(str(pair[0]), str(pair[1]), ctx.real_graft_pairs):
                incoherent_multicrop_or_graft_errors += 1

    gates["G4_oracle_invariants"] = {
        "pass": (
            len(g4_errs) == 0
            and vat_tu_non_material_errors == 0
            and foreign_or_raw_latin_subject_errors == 0
            and incoherent_multicrop_or_graft_errors == 0
        ),
        "level": "HARD",
        "violations": len(g4_errs),
        "vat_tu_non_material_errors": vat_tu_non_material_errors,
        "foreign_or_raw_latin_subject_errors": foreign_or_raw_latin_subject_errors,
        "incoherent_multicrop_or_graft_errors": incoherent_multicrop_or_graft_errors,
        "samples": g4_errs[:6],
    }

    # ------------------------------------------------------------------
    # G5: Anti-shortcut & positional uniformity
    # ------------------------------------------------------------------
    g5_placeholders: list[str] = []
    for r in all_rows:
        if r["task"] in {"pick_connectors", "seq_id_filter", "polish_block"}:
            blob = r["user"] + " " + r["assistant"]
            for ph in _G5_PLACEHOLDERS:
                if ph in blob:
                    g5_placeholders.append(f"{r['task']}:{ph}")
                    break

    mp_pos = Counter()
    mp_pos_total = 0
    for r in by_task["select_metapath"]:
        pid = json.loads(r["assistant"])["path_id"]
        if pid != "NONE":
            mp_pos[pid] += 1
            mp_pos_total += 1
    mp_max_share = max((c / max(1, mp_pos_total) for c in mp_pos.values()), default=0.0)

    seq_empty = 0
    seq_batch1_empty = 0
    for r in by_task["seq_id_filter"]:
        u_seq = json.loads(r["user"])
        a_seq = json.loads(r["assistant"])
        kids = a_seq["keep_ids"]
        if not u_seq["ledger"].get("seen") and not u_seq["ledger"].get("covered") and not kids:
            seq_batch1_empty += 1
        if not kids:
            seq_empty += 1
    seq_empty_rate = seq_empty / max(1, len(by_task["seq_id_filter"]))
    seq_batch1_n = sum(1 for r in by_task["seq_id_filter"] if not json.loads(r["user"])["ledger"].get("seen") and not json.loads(r["user"])["ledger"].get("covered"))
    seq_batch1_empty_rate = seq_batch1_empty / max(1, seq_batch1_n)
    connector_seqs = Counter(tuple(json.loads(r["assistant"]).get("connectors", [])) for r in by_task["pick_connectors"])
    connector_seq_total = sum(connector_seqs.values())
    connector_seq_max_share = max((v / max(1, connector_seq_total) for v in connector_seqs.values()), default=0.0)
    luuy_positions = {(len(json.loads(r["assistant"]).get("connectors", [])), i) for r in by_task["pick_connectors"] for i, c in enumerate(json.loads(r["assistant"]).get("connectors", [])) if c == "luuy"}
    route_tuples = {(json.loads(r["assistant"])["mode"], json.loads(r["assistant"])["scope_tier"], json.loads(r["assistant"])["top_k"]) for r in by_task["normalize_and_route"]}
    vp_all = [json.loads(r["assistant"]).get("verdict") for r in by_task["verify_premise"]]
    vp_long_rows = [r for r in by_task["verify_premise"] if len(str(json.loads(r["user"]).get("query") or "")) > 100]
    vp_long_valid = sum(json.loads(r["assistant"]).get("verdict") == "VALID" for r in vp_long_rows)
    vp_long_fp = sum(json.loads(r["assistant"]).get("verdict") == "FALSE_PREMISE" for r in vp_long_rows)
    vp_multi_fp = sum(json.loads(r["assistant"]).get("verdict") == "FALSE_PREMISE" and ";" in str(json.loads(r["user"]).get("plant_profile") or "") for r in by_task["verify_premise"])
    vp_long_valid_rate = vp_long_valid / max(1, len(vp_long_rows))
    vp_valid_rate = vp_all.count("VALID") / max(1, len(vp_all))

    gates["G5_anti_shortcut_bias"] = {
        "pass": (
            len(g5_placeholders) == 0
            and len(route_tuples) >= 15
            and 0.12 <= seq_batch1_empty_rate <= 0.35
            and connector_seq_max_share <= 0.14
            and len(luuy_positions) >= 5
            and 0.45 <= vp_valid_rate <= 0.55
            and 0.35 <= vp_long_valid_rate <= 0.65
            and vp_long_fp >= 300
            and vp_multi_fp >= 150
        ),
        "level": "HARD",
        "placeholder_hits": len(g5_placeholders),
        "placeholder_samples": g5_placeholders[:5],
        "metapath_slot_dist": dict(sorted(mp_pos.items())),
        "metapath_max_slot_share": round(mp_max_share, 3),
        "seq_empty_batch_rate": round(seq_empty_rate, 3),
        "seq_batch1_empty_rate": round(seq_batch1_empty_rate, 3),
        "normalize_route_unique_tuples": len(route_tuples),
        "connector_sequence_max_share": round(connector_seq_max_share, 4),
        "luuy_distinct_positions": len(luuy_positions),
        "verify_valid_rate": round(vp_valid_rate, 4),
        "verify_len_gt_100_valid_rate": round(vp_long_valid_rate, 4),
        "verify_len_gt_100_false_premise": vp_long_fp,
        "verify_multi_plant_false_premise": vp_multi_fp,
    }

    # ------------------------------------------------------------------
    # G6: Lexical & template diversity
    # ------------------------------------------------------------------
    dc_skels = Counter()
    dc_queries: list[str] = []
    for r in by_task["decompose_query"]:
        u = json.loads(r["user"])
        dc_queries.append(u["query"])
        dc_skels[_mask_query_skeleton(u["query"], u.get("linked_entities") or [])] += 1
    dc_top_share = (dc_skels.most_common(1)[0][1] / max(1, len(dc_queries))) if dc_queries else 1.0
    dc_ent = _shannon_3gram_entropy(dc_queries)

    pl_proses = [json.loads(r["assistant"])["prose"] for r in by_task["polish_block"]]
    pl_ent = _shannon_3gram_entropy(pl_proses)

    gates["G6_diversity_entropy"] = {
        "pass": (dc_top_share <= 0.045 and dc_ent >= 7.5 and pl_ent >= 8.0),
        "level": "HARD",
        "decompose_top_skeleton_share": round(dc_top_share, 4),
        "decompose_top_skeleton": dc_skels.most_common(1)[0][0] if dc_skels else "",
        "decompose_3gram_entropy_bits": round(dc_ent, 2),
        "polish_3gram_entropy_bits": round(pl_ent, 2),
    }

    # ------------------------------------------------------------------
    # G7: Multi-batch RollingLedger & sub-strata coverage
    # ------------------------------------------------------------------
    def _u(r: dict[str, Any]) -> dict[str, Any]:
        return json.loads(r["user"])
    def _a(r: dict[str, Any]) -> dict[str, Any]:
        return json.loads(r["assistant"])
    nr_rows = by_task["normalize_and_route"]
    dq_rows = by_task["decompose_query"]
    vp_rows = by_task["verify_premise"]
    sf_rows = by_task["seq_id_filter"]
    pb_rows = by_task["polish_block"]
    pb_groups = Counter(_pb_group(r) for r in pb_rows if _pb_group(r))
    pb_long = sum(len(str(_u(r).get("query") or "")) >= 200 for r in pb_rows if _pb_group(r))
    nr_global_long = sum(len(str(_u(r).get("query") or "")) >= 180 and _a(r).get("mode") == "global" for r in nr_rows)
    dq_long = sum(len(str(_u(r).get("query") or "")) >= 200 for r in dq_rows)
    dq_no_linked = sum(not _u(r).get("linked_entities") for r in dq_rows)
    dq_many_linked_long = sum(len(_u(r).get("linked_entities") or []) >= 3 and len(str(_u(r).get("query") or "")) >= 180 for r in dq_rows)
    vp_long = sum(len(str(_u(r).get("query") or "")) >= 180 for r in vp_rows)
    vp_ood = sum("valid_concept_legal_ood" in str(r.get("variant") or "") for r in vp_rows)
    sf_long = sum(len(str(_u(r).get("query") or "")) >= 200 for r in sf_rows)
    sf_hn = sum(str(r.get("variant") or "").casefold().startswith("hn_") for r in sf_rows)
    hn_families = ("hn_region_", "hn_stage_", "hn_numeric_", "hn_homonym_", "hn_extra_")
    hn_keep_by_family: dict[str, int] = {fam: 0 for fam in hn_families}
    hn_empty_by_family: dict[str, int] = {fam: 0 for fam in hn_families}
    hn_ood_keep = 0
    hn_ood_empty = 0
    for r in sf_rows:
        var = str(r.get("variant") or "").casefold()
        if not var.startswith("hn_"):
            continue
        has_keep = bool(_a(r).get("keep_ids"))
        if var.startswith("hn_ood_"):
            if has_keep:
                hn_ood_keep += 1
            else:
                hn_ood_empty += 1
        else:
            for fam in hn_families:
                if var.startswith(fam):
                    if has_keep:
                        hn_keep_by_family[fam] += 1
                    else:
                        hn_empty_by_family[fam] += 1
                    break
    hn_balanced_ok = (
        all(hn_keep_by_family[fam] >= 10 and hn_empty_by_family[fam] >= 5 for fam in hn_families)
        and hn_ood_empty >= 20
        and hn_ood_keep == 0
    )
    concept_coverage: dict[str, int] = {}
    for task, rows in (("NR", nr_rows), ("DQ", dq_rows), ("VP", vp_rows), ("SF", sf_rows)):
        blob = " ".join(str(_u(r).get("query") or "") for r in rows).casefold()
        concept_coverage[task] = sum(1 for kw in _CONCEPT_SCALE if _contains_phrase(blob, kw))
    concept_union_blob = " ".join(str(_u(r).get("query") or "") for rows in (nr_rows, dq_rows, vp_rows, sf_rows) for r in rows).casefold()
    concept_union_count = sum(1 for kw in _CONCEPT_SCALE if _contains_phrase(concept_union_blob, kw))
    trait_families = set()
    facts_path = ROOT / "data" / "graphrag_index_v60" / "facts.jsonl"
    if facts_path.is_file():
        for line in facts_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                tf = json.loads(line).get("trait_family")
                if tf is not None and str(tf) != "khac":
                    trait_families.add(str(tf))
    try:
        from build_slm_sft_v711 import _TRAIT_FAMILY_TO_ASPECT
        trait_missing = sorted(trait_families - set(_TRAIT_FAMILY_TO_ASPECT))
    except (ImportError, AttributeError):
        trait_missing = sorted(trait_families)
    pb_required = {"qstt": 320, "bct": 320, "hddt": 320, "multihop": 160, "epistemic": 160, "mixed": 160, "broad": 160}
    pb_group_ok = all(pb_groups.get(group, 0) >= required for group, required in pb_required.items())

    dq_types = Counter(str(_a(r).get("query_type") or "") for r in dq_rows)
    dq_or = sum(_a(r).get("query_type") == "MULTI_INTENT" and _a(r).get("logic") == "OR" for r in dq_rows)
    dq_types_ok = (
        dq_types.get("SINGLE", 0) >= 250
        and dq_types.get("SINGLE_CONJUNCTIVE", 0) >= 300
        and dq_types.get("COMPARATIVE", 0) >= 250
        and dq_types.get("MULTI_INTENT", 0) >= 500
        and dq_types.get("MULTIHOP_CHAIN", 0) >= 200
        and dq_or >= 150
    )
    gates["G7_strata_and_multibatch"] = {
        "pass": (
            nr_global_long >= 180 and dq_long >= 320 and dq_no_linked >= 160 and dq_many_linked_long >= 180
            and dq_types_ok
            and vp_long >= 260 and vp_ood >= 100 and sf_long >= 150 and sf_hn >= 200 and hn_balanced_ok
            and pb_group_ok and pb_long >= 160
            and concept_union_count == len(_CONCEPT_SCALE)
            and len(trait_families) >= 22 and not trait_missing
        ),
        "level": "HARD",
        "dq_query_types": dict(sorted(dq_types.items())),
        "dq_multi_intent_or": dq_or,
        "nr_global_len_ge_180": nr_global_long,
        "dq_len_ge_200": dq_long,
        "dq_linked_empty": dq_no_linked,
        "dq_linked_ge_3_len_ge_180": dq_many_linked_long,
        "vp_len_ge_180": vp_long,
        "vp_valid_concept_legal_ood": vp_ood,
        "sf_len_ge_200": sf_long,
        "sf_hard_negative_hn": sf_hn,
        "sf_hn_keep_by_family": hn_keep_by_family,
        "sf_hn_empty_by_family": hn_empty_by_family,
        "sf_hn_ood_empty": hn_ood_empty,
        "sf_hn_ood_keep": hn_ood_keep,
        "pb_groups": dict(sorted(pb_groups.items())),
        "pb_len_ge_200": pb_long,
        "concept_scale_coverage_by_task": concept_coverage,
        "concept_scale_union_covered": concept_union_count,
        "trait_families_found": len(trait_families),
        "trait_families_unmapped": trait_missing,
    }

    # ------------------------------------------------------------------
    # G8: Scale, op/verdict balance, 28-edge coverage & token share
    # ------------------------------------------------------------------
    mp_ops = Counter(json.loads(r["assistant"])["op"] for r in by_task["select_metapath"] if json.loads(r["assistant"])["path_id"] != "NONE")
    mp_none = sum(1 for r in by_task["select_metapath"] if json.loads(r["assistant"])["path_id"] == "NONE")
    vp_verdicts = Counter(json.loads(r["assistant"])["verdict"] for r in by_task["verify_premise"])
    vp_valid_rate = vp_verdicts.get("VALID", 0) / max(1, len(by_task["verify_premise"]))
    pc_conns = Counter(c for r in by_task["pick_connectors"] for c in json.loads(r["assistant"])["connectors"])

    # Count KG relation type mentions inside select_metapath candidate/selected chains
    kg_rel_counts: Counter[str] = Counter()
    for ln in (ROOT / "data" / "graphrag_index_v60" / "relationships.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            kg_rel_counts[str(json.loads(ln).get("rel_type") or "")] += 1
    mp_rel_cov: Counter[str] = Counter()
    winning_intersections = 0
    for r in by_task["select_metapath"]:
        u = json.loads(r["user"])
        a = json.loads(r["assistant"])
        if a.get("path_id") == "NONE":
            continue
        if a.get("op") == "INTERSECTION" and len(u.get("anchors") or []) >= 2:
            winning_intersections += 1
        selected = next((c for c in u["candidates"] if c.get("path_id") == a.get("path_id")), None)
        blob = str(selected.get("chain") or "") if selected else ""
        for rt in kg_rel_counts:
            if rt in blob:
                mp_rel_cov[rt] += 1
    missing_rels = sorted(rt for rt in kg_rel_counts if mp_rel_cov[rt] == 0)

    min_token_share = min((st["completion_token_share_pct"] for st in tok_stats.values()), default=0.0)
    max_token_share = max((st["completion_token_share_pct"] for st in tok_stats.values()), default=100.0)

    gates["G8_scale_balance_and_tokens"] = {
        "pass": (
            len(all_tv) >= 19000
            and len(gold_rows) >= 350
            and all(len(by_task[t]) >= 1800 for t in VALID_TASK_NAMES)
            and 0.45 <= vp_valid_rate <= 0.55
            and mp_ops.get("CHAIN", 0) >= 600
            and mp_ops.get("BRIDGE", 0) >= 280
            and mp_ops.get("INTERSECTION", 0) >= 280
            and mp_none >= 150
            and all(pc_conns.get(k, 0) >= 120 for k in ("none", "them", "tiep", "ve", "luuy"))
            and min_token_share >= 1.5
            and len(kg_rel_counts) == 28
            and len(missing_rels) == 0
            and winning_intersections >= 80
        ),
        "level": "HARD",
        "train_plus_val": len(all_tv),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "gold_eval_count": len(gold_rows),
        "verify_valid_rate": round(vp_valid_rate, 3),
        "metapath_ops": dict(sorted(mp_ops.items())),
        "metapath_none": mp_none,
        "winning_intersections_anchors_ge_2": winning_intersections,
        "kg_relations_total": len(kg_rel_counts),
        "kg_relations_covered": len(kg_rel_counts) - len(missing_rels),
        "kg_relations_missing": missing_rels,
        "connector_counts": dict(sorted(pc_conns.items())),
        "min_completion_token_share_pct": min_token_share,
        "max_completion_token_share_pct": max_token_share,
        "token_stats_by_task": tok_stats,
    }

    # ------------------------------------------------------------------
    # G9: Zero leakage & strict 3-way page disjointness
    # ------------------------------------------------------------------
    leaked_q = 0
    leaked_p = 0
    for r in all_rows:
        if {int(p) for p in (r.get("source_page_ids") or [])} & forbidden_pids:
            leaked_p += 1
        u = json.loads(r["user"])
        q_chk = str(u.get("query") or "")
        if q_chk and (norm_vi_key(q_chk) in forbidden_q or norm_vi_key(_strip_vi_accents(q_chk)) in forbidden_q):
            leaked_q += 1
    tr_p = {int(p) for r in train_rows for p in (r.get("source_page_ids") or [])}
    va_p = {int(p) for r in val_rows for p in (r.get("source_page_ids") or [])}
    go_p = {int(p) for r in gold_rows for p in (r.get("source_page_ids") or [])}
    ov_tv = len(tr_p & va_p)
    ov_tg = len(tr_p & go_p)
    ov_vg = len(va_p & go_p)
    def _query_keys(rows: list[dict[str, Any]]) -> set[str]:
        keys: set[str] = set()
        for row in rows:
            query = str(json.loads(row["user"]).get("query") or "")
            if query:
                keys.add(norm_vi_key(query))
                keys.add(norm_vi_key(_strip_vi_accents(query)))
        return keys
    tr_q = _query_keys(train_rows)
    va_q = _query_keys(val_rows)
    go_q = _query_keys(gold_rows)
    q_ov_tv, q_ov_tg, q_ov_vg = len(tr_q & va_q), len(tr_q & go_q), len(va_q & go_q)
    val_paged_rows = sum(1 for r in val_rows if r.get("source_page_ids"))
    gold_paged_rows = sum(1 for r in gold_rows if r.get("source_page_ids"))
    val_paged_by_task = {t: sum(1 for r in val_rows if r["task"] == t and r.get("source_page_ids")) for t in sorted(VALID_TASK_NAMES)}
    gold_paged_by_task = {t: sum(1 for r in gold_rows if r["task"] == t and r.get("source_page_ids")) for t in sorted(VALID_TASK_NAMES)}
    gold_total_by_task = {t: sum(1 for r in gold_rows if r["task"] == t) for t in sorted(VALID_TASK_NAMES)}
    paged_balance_ok = (
        val_paged_rows >= 1200
        and len(va_p) >= 25
        and all(val_paged_by_task[t] >= 25 for t in VALID_TASK_NAMES)
        and gold_paged_rows >= 220
        and len(go_p) >= 12
        and all(gold_total_by_task[t] >= 50 and gold_paged_by_task[t] >= 20 for t in VALID_TASK_NAMES)
    )

    gates["G9_zero_leakage_3way_disjoint"] = {
        "pass": (
            leaked_q == 0 and leaked_p == 0
            and ov_tv == 0 and ov_tg == 0 and ov_vg == 0
            and q_ov_tv == 0 and q_ov_tg == 0 and q_ov_vg == 0
            and paged_balance_ok
        ),
        "level": "HARD",
        "forbidden_queries_checked": len(forbidden_q),
        "forbidden_pids_checked": len(forbidden_pids),
        "leaked_queries": leaked_q,
        "leaked_page_ids": leaked_p,
        "overlap_train_val_pages": ov_tv,
        "overlap_train_gold_pages": ov_tg,
        "overlap_val_gold_pages": ov_vg,
        "overlap_train_val_queries": q_ov_tv,
        "overlap_train_gold_queries": q_ov_tg,
        "overlap_val_gold_queries": q_ov_vg,
        "val_paged_rows": val_paged_rows,
        "gold_paged_rows": gold_paged_rows,
        "distinct_val_pids": len(va_p),
        "distinct_gold_pids": len(go_p),
        "val_paged_by_task": val_paged_by_task,
        "gold_paged_by_task": gold_paged_by_task,
        "gold_total_by_task": gold_total_by_task,
    }

    # ------------------------------------------------------------------
    # G10: Stratified 350-sample deep spot-audit dump
    # ------------------------------------------------------------------
    rng = random.Random(2026)
    spot: dict[str, list[dict[str, Any]]] = {}
    spot_defects = 0
    picks_by_task: dict[str, list[dict[str, Any]]] = {}
    for t in sorted(VALID_TASK_NAMES):
        pool = list(by_task[t])
        rng.shuffle(pool)
        picks_by_task[t] = pool[:50]
    # Enforce >= 7 sampled examples for each of the 7 PB strata (7*7=49 <= 50!) while retaining 50/task.
    pb_min_each = 7
    pb_picks = picks_by_task.get("polish_block", [])
    pb_all = list(by_task.get("polish_block", []))
    pb_cur = Counter(_pb_group(x) for x in pb_picks if _pb_group(x))
    for group in pb_required:
        if pb_cur[group] < pb_min_each:
            used_ids = {x.get("sample_id") for x in pb_picks}
            candidates = [x for x in pb_all if _pb_group(x) == group and x.get("sample_id") not in used_ids]
            for candidate in candidates[: pb_min_each - pb_cur[group]]:
                replace_at = next((i for i, old in enumerate(pb_picks) if pb_cur[_pb_group(old)] > pb_min_each or not _pb_group(old)), None)
                if replace_at is None:
                    break
                old_g = _pb_group(pb_picks[replace_at])
                if old_g:
                    pb_cur[old_g] -= 1
                pb_picks[replace_at] = candidate
                pb_cur[group] += 1
    spot_group_counts = Counter(_pb_group(x) for x in pb_picks if _pb_group(x))
    for t, picks in picks_by_task.items():
        spot[t] = [{"variant": x.get("variant"), "user": x["user"], "assistant": x["assistant"]} for x in picks]
        for x in picks:
            if not validate_task_payload(t, x["user"], x["assistant"])[0]:
                spot_defects += 1
            u, a = json.loads(x["user"]), json.loads(x["assistant"])
            if t == "polish_block":
                src, prose = " ".join(u.get("locked_facts", [])), a.get("prose", "")
                if not verify_rewrite_fidelity(src, prose, required_entities=[u.get("entity", "")], query=u.get("query", "")).ok:
                    spot_defects += 1
                if not is_materially_changed(src, prose):
                    spot_defects += 1
                if any(_contains_phrase(src, m) and not _contains_phrase(prose, m) for m in _F09_MARKERS):
                    spot_defects += 1
                if any(_contains_phrase(prose, m) and not _contains_phrase(src, m) for m in _F09_NONINVENTABLE):
                    spot_defects += 1
                spot_defects += len(_query_entity_leaks(u.get("query", ""), prose, [*u.get("locked_facts", []), u.get("entity", "")]))
                spot_defects += len(_g3_errors(src, prose))
            elif t == "decompose_query":
                q = str(u.get("query") or "").casefold().rstrip(".?!")
                spot_defects += sum(bool(ask.get("span")) and str(ask["span"]).casefold().rstrip(".?!") not in q for ask in a.get("asks", []))
                spot_defects += sum(
                    _norm_phrase(e) not in _norm_phrase(u.get("query", ""))
                    and _norm_ascii(e) not in _norm_ascii(u.get("query", ""))
                    and not set(re.findall(r"[a-z0-9]+", _norm_ascii(e))).issubset(set(re.findall(r"[a-z0-9]+", _norm_ascii(u.get("query", "")))))
                    for e in u.get("linked_entities", [])
                )
                ask_blob = norm_vi_key(" ".join(a.get("shared_entities", [])) + " " + " ".join(f"{z.get('subject', '')} {z.get('requirement', '')} {z.get('span', '')}" for z in a.get("asks", [])))
                spot_defects += sum(num.replace(",", ".") not in ask_blob and num not in ask_blob for num in _NUM_RX.findall(u.get("query", "")))
                spot_defects += sum(norm_vi_key(code) not in ask_blob for code in _CODE_RX.findall(u.get("query", "")))
            elif t == "select_metapath":
                spot_defects += int((a.get("op") == "BRIDGE" and len(u.get("anchors", [])) < 2) or (a.get("op") == "CHAIN" and len(u.get("anchors", [])) != 1))
            elif t == "seq_id_filter":
                cov, mis = set(a.get("covered_ask_ids", [])), set(a.get("missing_ask_ids", []))
                spot_defects += int(bool(cov & mis) or bool(set(u["ledger"].get("covered", [])) & mis) or mis != set(u["ledger"].get("open", [])) - cov)
            elif t == "pick_connectors":
                prev_entity = ""
                prev_preview = ""
                for block, conn in zip(u.get("blocks", []), a.get("connectors", [])):
                    if conn == "tiep":
                        ent = _norm_phrase(str(block.get("entity") or ""))
                        preview = _norm_phrase(str(block.get("preview") or ""))
                        spot_defects += int(bool(ent) and ent not in preview)
                        prev_e_norm = _norm_phrase(prev_entity)
                        spot_defects += int(bool(prev_e_norm and ent and ent != prev_e_norm and ent not in _norm_phrase(prev_preview) and prev_e_norm not in preview))
                    prev_entity, prev_preview = str(block.get("entity") or ""), str(block.get("preview") or "")
    if spotcheck_out is not None:
        atomic_write_json(spotcheck_out, spot)
    gates["G10_spotcheck_350"] = {
        "pass": (spot_defects == 0 and sum(len(v) for v in spot.values()) == 350 and all(spot_group_counts.get(g, 0) >= 7 for g in pb_required)),
        "level": "HARD",
        "samples_audited": sum(len(v) for v in spot.values()),
        "defects": spot_defects,
        "pb_group_sample_counts": dict(sorted(spot_group_counts.items())),
        "dump_path": str(spotcheck_out) if spotcheck_out else "",
    }

    all_passed = all(g["pass"] for g in gates.values())
    report = {
        "version": meta.get("version", "7.11.0-v4"),
        "schema_hash": sh,
        "all_hard_gates_passed": all_passed,
        "passed_count": sum(1 for g in gates.values() if g["pass"]),
        "total_gates": len(gates),
        "gates": gates,
    }
    atomic_write_json(sft_dir / "quality_audit_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 10-gate SFT v7.11.0-v3 quality audit.")
    parser.add_argument("--sft-dir", default=str(DEFAULT_SFT_DIR))
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--spotcheck-out", default=None)
    args = parser.parse_args()

    spot_out = (
        Path(args.sft_dir) / "v711_sft_v4_spotcheck_350.json"
        if args.spotcheck_out is None
        else (Path(args.spotcheck_out) if args.spotcheck_out else None)
    )
    rep = run_audit(Path(args.sft_dir), max_seq_len=args.max_seq_len, spotcheck_out=spot_out)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep["all_hard_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

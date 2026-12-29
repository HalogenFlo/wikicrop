"""Hợp đồng JSON đóng băng cho toàn bộ 7 tác vụ AI nội bộ WikiCrop-KG v7.11 + tiện ích checkpoint nguyên tử."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "7.11.0"

# =============================================================================
# 1. System Prompts chuẩn hóa cho 7 tác vụ JSON-in / JSON-out (Qwen3-1.7B)
# =============================================================================

SYSTEM_PROMPTS_V711: dict[str, str] = {
    "normalize_and_route": (
        "[TASK: NORMALIZE_AND_ROUTE]\n"
        "Đầu vào là JSON {\"query\":\"...\"}.\n"
        "Chuẩn hóa câu hỏi nông học tiếng Việt với nguyên tắc chỉnh sửa tối thiểu: "
        "nếu câu đã đúng chính tả và rõ nghĩa thì giữ nguyên 100%; "
        "sửa lỗi dấu, lỗi gõ Telex, và lỗi chính tả 1–2 từ kể cả trên câu đã có dấu "
        "(vd 'đai thơm'→'Đài Thơm', 'năng xuất'→'năng suất', 'năm rôi'→'Năm Roi', 'đao ôn'→'đạo ôn'). "
        "Giữ nguyên hoàn toàn cực tính phủ định (không, chưa, ít, khác), tên riêng/tên khoa học, mã giống, đơn vị đo và toàn bộ độ dài câu hỏi (không cắt ngắn câu dài). "
        "Chọn mode (local|global|hybrid), scope_tier (narrow|balanced|broad) và top_k nguyên từ 4 đến 30.\n"
        "Chỉ xuất DUY NHẤT JSON: {\"normalized_query\":\"...\",\"mode\":\"local|global|hybrid\",\"scope_tier\":\"narrow|balanced|broad\",\"top_k\":8}."
    ),
    "verify_premise": (
        "[TASK: VERIFY_PREMISE]\n"
        "Đầu vào là JSON {\"query\":\"...\",\"plant_profile\":\"...\"}.\n"
        "Xét xem câu hỏi có chứa TIỀN ĐỀ SAI SINH HỌC/NÔNG HỌC (FALSE_PREMISE) hay HỢP LÝ (VALID) dựa trên kiến thức thực vật học và hồ sơ cây từ KG. "
        "Câu hỏi nhiều cây/đa ý, câu liên kết 2–5 hop, ghép cùng họ hợp lệ (vd bầu–dưa hấu, bưởi–bưởi), hoặc hỏi bệnh lý (vd xì mủ sầu riêng/cam), câu hỏi pháp lý BVTV (kể cả hỏi hoạt chất bị cấm/hạn chế có được dùng không), khái niệm nông học (PHI, độ bền gel, nguyên tắc 4 đúng, IPM), hay câu ngoài phạm vi / phần mềm / cây ngoại lai đều là VALID (không phải tiền đề sai sinh học; để cổng an toàn/OOD chuyên biệt xử lý). "
        "Trả FALSE_PREMISE chỉ khi giả định kỹ thuật/bộ phận/hóa chất vô lý hoặc không thể áp dụng cho loài cây đó (vd cạo mủ lúa, tạo tán thân gỗ cho rau, phun nước rửa chén/javel lên cây).\n"
        "Chỉ xuất DUY NHẤT JSON: {\"verdict\":\"VALID|FALSE_PREMISE\",\"reason\":\"...\"} (nếu VALID để reason=\"\")."
    ),
    "decompose_query": (
        "[TASK: DECOMPOSE_QUERY]\n"
        "Đầu vào là JSON {\"query\":\"...\",\"linked_entities\":[...]}.\n"
        "Phân loại câu hỏi thành 1 trong 5 kiểu: SINGLE, SINGLE_CONJUNCTIVE, COMPARATIVE, MULTI_INTENT, MULTIHOP_CHAIN. "
        "Tách ĐẦY ĐỦ toàn bộ các ý hỏi con trong câu (không cắt bớt dù có 5–8+ ý): "
        "- SINGLE_CONJUNCTIVE (logic=AND): cùng 1 nhóm đối tượng phải đồng thời thỏa nhiều tiêu chí giao (vừa...vừa, đồng thời, kết hợp, phèn và mặn). "
        "- MULTI_INTENT: các yêu cầu độc lập (lặp danh từ 'giống chịu X và giống chịu Y' là logic=OR). "
        "- COMPARATIVE: so sánh/phân biệt 2+ đối tượng. "
        "- MULTIHOP_CHAIN: chuỗi liên kết nhiều tầng (bệnh->môi giới->thuốc->hoạt chất, gốc ghép, lai tạo/nguồn gốc->tác giả). "
        "Không tách đôi tên bệnh/thực thể ghép (vd 'vàng lùn', 'lùn xoắn lá', 'chết rạp cây con'). "
        "Kế thừa thực thể dùng chung vào subject từng ý con. Cụm 'không nhiễm/chưa nhiễm' đặt negative_constraint=true (không đổi thành kháng). "
        "SINGLE, COMPARATIVE và MULTIHOP_CHAIN luôn dùng logic=AND. Câu hỏi tổng quát, danh mục hoặc khái niệm không nêu thực thể cụ thể có thể dùng linked_entities=[] và shared_entities=[].\n"
        "Chỉ xuất DUY NHẤT JSON đúng schema: {\"query_type\":\"...\",\"logic\":\"AND|OR\",\"shared_entities\":[...],\"asks\":[{\"ask_id\":\"A1\",\"subject\":\"...\",\"aspect\":\"...\",\"requirement\":\"...\",\"span\":\"...\",\"negative_constraint\":false}],\"target_hops\":[...]}."
    ),
    "select_metapath": (
        "[TASK: SELECT_METAPATH]\n"
        "Đầu vào là JSON {\"query\":\"...\",\"anchors\":[...],\"candidates\":[{\"path_id\":\"P1\",\"chain\":\"...\"}]}.\n"
        "Chọn đúng path_id phù hợp nhất với ý định truy vấn đa tầng từ danh sách ứng viên (hoặc \"NONE\" nếu không ứng viên nào khớp). "
        "Chọn op là CHAIN (1 đầu neo đi chuỗi), BRIDGE (2+ đầu neo tìm cầu nối), hoặc INTERSECTION (giao nhiều nhánh). "
        "Tuyệt đối không tự tạo path_id mới.\n"
        "Chỉ xuất DUY NHẤT JSON: {\"path_id\":\"P1|NONE\",\"op\":\"CHAIN|BRIDGE|INTERSECTION\"}."
    ),
    "seq_id_filter": (
        "[TASK: SEQ_ID_FILTER]\n"
        "Đầu vào là JSON {\"query\":\"...\",\"asks\":[{\"ask_id\":\"A1\",\"requirement\":\"...\"}],\"ledger\":{\"seen\":[...],\"covered\":[...],\"open\":[...]},\"sections\":[{\"sid\":\"S1\",\"entity\":\"...\",\"aspect\":\"...\",\"text\":\"...\"}]}.\n"
        "Đọc từng section và CHỈ giữ các mã sid thực sự trả lời đúng đối tượng & khía cạnh người dùng hỏi. "
        "Loại bỏ section sai đối tượng (kể cả mã giống gần giống), sai vùng miền, sai giai đoạn (vd 'bảo quản' khi không hỏi bảo quản) hoặc lạc đề. "
        "Cập nhật covered_ask_ids (CHỈ các ý mới được phủ trong lô hiện tại, không lặp lại ledger.covered) và missing_ask_ids (các ý còn thiếu dữ liệu trong lô hiện tại). Không viết lại nội dung.\n"
        "Chỉ xuất DUY NHẤT JSON: {\"keep_ids\":[...],\"covered_ask_ids\":[...],\"missing_ask_ids\":[...]}."
    ),
    "pick_connectors": (
        "[TASK: PICK_CONNECTORS]\n"
        "Đầu vào là JSON {\"blocks\":[{\"block_id\":\"B1\",\"ask_id\":\"A1\",\"entity\":\"...\",\"aspect\":\"...\",\"hop_order\":0,\"preview\":\"...\"}]}.\n"
        "Chọn đúng 1 từ nối cho MỖI block theo đúng thứ tự đầu vào để câu trả lời tiếng Việt liền mạch tự nhiên:\n"
        "- none: block đầu tiên hoặc đứng độc lập\n"
        "- them: ý bổ sung cùng đối tượng/chủ đề\n"
        "- tiep: nối sang mắt xích kế tiếp trong chuỗi hop (hop_order tăng)\n"
        "- ve: chuyển sang ý hỏi khác (ask_id khác)\n"
        "- luuy: khối cảnh báo pháp lý hoặc lưu ý quan trọng\n"
        "KHÔNG dùng quan hệ nhân quả.\n"
        "Chỉ xuất DUY NHẤT JSON: {\"connectors\":[\"none\",...]}."
    ),
    "polish_block": (
        "[TASK: POLISH_BLOCK]\n"
        "Đầu vào là JSON {\"block_id\":\"B1\",\"query\":\"...\",\"entity\":\"...\",\"aspect\":\"...\",\"locked_facts\":[...]}.\n"
        "Viết lại các dữ kiện rời rạc của ĐÚNG MỘT đối tượng thành đoạn văn tiếng Việt tự nhiên, mạch lạc, không lặp chủ ngữ máy móc (không giữ dấu ':' kiểu bảng kê nếu có thể diễn đạt mượt hơn). "
        "TUYỆT ĐỐI bảo toàn 100%: mọi con số, khoảng số, độ chính xác thập phân, đơn vị đo (tấn/ha, tạ/ha, kg/ha, ‰, %, °C, ngày...), mã giống/mã thuốc, tên riêng, cực tính phủ định (không, chưa, kháng, nhiễm, nhạy cảm, chịu được) và sắc thái bất định/điều kiện (có thể, hạn chế, chưa ghi nhận, nếu, khi). "
        "KHÔNG bịa thêm bất kỳ thông tin, mã thuốc, lời mở đầu hay chữ ngoại lai nào.\n"
        "Chỉ xuất DUY NHẤT JSON: {\"block_id\":\"B1\",\"prose\":\"...\"}."
    ),
}

# =============================================================================
# 2. JSON Schemas phẳng (tương thích llama-server, KHÔNG $ref / oneOf)
# =============================================================================

JSON_SCHEMAS_V711: dict[str, dict[str, Any]] = {
    "normalize_and_route": {
        "type": "object",
        "properties": {
            "normalized_query": {"type": "string"},
            "mode": {"type": "string", "enum": ["local", "global", "hybrid"]},
            "scope_tier": {"type": "string", "enum": ["narrow", "balanced", "broad"]},
            "top_k": {"type": "integer", "minimum": 4, "maximum": 30},
        },
        "required": ["normalized_query", "mode", "scope_tier", "top_k"],
    },
    "verify_premise": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["VALID", "FALSE_PREMISE"]},
            "reason": {"type": "string"},
        },
        "required": ["verdict", "reason"],
    },
    "decompose_query": {
        "type": "object",
        "properties": {
            "query_type": {
                "type": "string",
                "enum": ["SINGLE", "SINGLE_CONJUNCTIVE", "COMPARATIVE", "MULTI_INTENT", "MULTIHOP_CHAIN"],
            },
            "logic": {"type": "string", "enum": ["AND", "OR"]},
            "shared_entities": {"type": "array", "items": {"type": "string"}},
            "asks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "ask_id": {"type": "string"},
                        "subject": {"type": "string"},
                        "aspect": {"type": "string"},
                        "requirement": {"type": "string"},
                        "span": {"type": "string"},
                        "negative_constraint": {"type": "boolean"},
                    },
                    "required": ["ask_id", "subject", "aspect", "requirement", "span", "negative_constraint"],
                },
            },
            "target_hops": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["query_type", "logic", "shared_entities", "asks", "target_hops"],
    },
    "select_metapath": {
        "type": "object",
        "properties": {
            "path_id": {"type": "string"},
            "op": {"type": "string", "enum": ["CHAIN", "BRIDGE", "INTERSECTION"]},
        },
        "required": ["path_id", "op"],
    },
    "seq_id_filter": {
        "type": "object",
        "properties": {
            "keep_ids": {"type": "array", "items": {"type": "string"}},
            "covered_ask_ids": {"type": "array", "items": {"type": "string"}},
            "missing_ask_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["keep_ids", "covered_ask_ids", "missing_ask_ids"],
    },
    "pick_connectors": {
        "type": "object",
        "properties": {
            "connectors": {
                "type": "array",
                "items": {"type": "string", "enum": ["none", "them", "tiep", "ve", "luuy"]},
            }
        },
        "required": ["connectors"],
    },
    "polish_block": {
        "type": "object",
        "properties": {
            "block_id": {"type": "string"},
            "prose": {"type": "string"},
        },
        "required": ["block_id", "prose"],
    },
}

VALID_TASK_NAMES: tuple[str, ...] = tuple(JSON_SCHEMAS_V711.keys())
VALID_CONNECTORS: frozenset[str] = frozenset({"none", "them", "tiep", "ve", "luuy"})
VALID_QUERY_TYPES: frozenset[str] = frozenset(
    {"SINGLE", "SINGLE_CONJUNCTIVE", "COMPARATIVE", "MULTI_INTENT", "MULTIHOP_CHAIN"}
)
VALID_MODES: frozenset[str] = frozenset({"local", "global", "hybrid"})
VALID_TIERS: frozenset[str] = frozenset({"narrow", "balanced", "broad"})
VALID_OPS: frozenset[str] = frozenset({"CHAIN", "BRIDGE", "INTERSECTION"})
VALID_VERDICTS: frozenset[str] = frozenset({"VALID", "FALSE_PREMISE"})


def schema_hash_v711() -> str:
    """Băm SHA-256 cố định trên toàn bộ 7 schema JSON + system prompt v7.11."""
    canonical = json.dumps(
        {
            "version": SCHEMA_VERSION,
            "system_prompts": SYSTEM_PROMPTS_V711,
            "json_schemas": JSON_SCHEMAS_V711,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


# =============================================================================
# 3. Dataclasses luồng dữ liệu liên tầng (JSON-serializable)
# =============================================================================


@dataclass(frozen=True)
class EvidencePacket:
    """Đầu ra Tầng 2 (truy xuất Neo4j + đa tầng 2–5 hop)."""

    mode: str
    truncated: bool = False
    paths: list[dict[str, Any]] = field(default_factory=list)
    sections: list[dict[str, Any]] = field(default_factory=list)
    safety_flags: list[str] = field(default_factory=list)
    epistemic_notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DraftOutline:
    """Đầu ra Tầng 3 (sau lọc tuần tự ID-only & RollingLedger)."""

    blocks: list[dict[str, Any]] = field(default_factory=list)
    missing_asks: list[str] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    safety_blocks: list[str] = field(default_factory=list)


# =============================================================================
# 4. Validator nghiêm ngặt cho cả 7 tác vụ (khớp schema & ràng buộc chéo user<->assistant)
# =============================================================================


def _parse_json_obj(raw: str) -> tuple[dict[str, Any] | None, str]:
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        return None, f"invalid_json:{exc}"
    if not isinstance(obj, dict):
        return None, "json_not_object"
    return obj, ""


def _require_exact_keys(obj: dict[str, Any], required: tuple[str, ...]) -> str:
    keys = set(obj.keys())
    req = set(required)
    missing = sorted(req - keys)
    extra = sorted(keys - req)
    if missing:
        return f"missing_keys:{missing}"
    if extra:
        return f"extra_keys:{extra}"
    return ""


def _is_str_list(val: Any) -> bool:
    return isinstance(val, list) and all(isinstance(x, str) for x in val)


def validate_task_payload(task: str, user_json_str: str, assistant_json_str: str) -> tuple[bool, str]:
    """Kiểm chứng chặt chẽ cặp JSON (user, assistant) cho đúng 1 trong 7 tác vụ v7.11."""
    if task not in JSON_SCHEMAS_V711:
        return False, f"unknown_task:{task}"

    u_obj, err = _parse_json_obj(user_json_str)
    if u_obj is None:
        return False, f"user_{err}"
    a_obj, err = _parse_json_obj(assistant_json_str)
    if a_obj is None:
        return False, f"assistant_{err}"

    if task == "normalize_and_route":
        kerr = _require_exact_keys(u_obj, ("query",)) or _require_exact_keys(
            a_obj, ("normalized_query", "mode", "scope_tier", "top_k")
        )
        if kerr:
            return False, kerr
        if not isinstance(u_obj["query"], str) or not u_obj["query"].strip():
            return False, "user_query_empty"
        if not isinstance(a_obj["normalized_query"], str) or not a_obj["normalized_query"].strip():
            return False, "normalized_query_empty"
        if a_obj["mode"] not in VALID_MODES:
            return False, f"bad_mode:{a_obj['mode']}"
        if a_obj["scope_tier"] not in VALID_TIERS:
            return False, f"bad_tier:{a_obj['scope_tier']}"
        tk = a_obj["top_k"]
        if not isinstance(tk, int) or isinstance(tk, bool) or not (4 <= tk <= 30):
            return False, f"bad_top_k:{tk}"
        return True, ""

    if task == "verify_premise":
        kerr = _require_exact_keys(u_obj, ("query", "plant_profile")) or _require_exact_keys(
            a_obj, ("verdict", "reason")
        )
        if kerr:
            return False, kerr
        if not isinstance(u_obj["query"], str) or not u_obj["query"].strip():
            return False, "user_query_empty"
        if not isinstance(u_obj["plant_profile"], str):
            return False, "plant_profile_not_str"
        if a_obj["verdict"] not in VALID_VERDICTS:
            return False, f"bad_verdict:{a_obj['verdict']}"
        if not isinstance(a_obj["reason"], str):
            return False, "reason_not_str"
        if a_obj["verdict"] == "FALSE_PREMISE" and not a_obj["reason"].strip():
            return False, "false_premise_missing_reason"
        return True, ""

    if task == "decompose_query":
        kerr = _require_exact_keys(u_obj, ("query", "linked_entities")) or _require_exact_keys(
            a_obj, ("query_type", "logic", "shared_entities", "asks", "target_hops")
        )
        if kerr:
            return False, kerr
        if not isinstance(u_obj["query"], str) or not u_obj["query"].strip():
            return False, "user_query_empty"
        if not _is_str_list(u_obj["linked_entities"]):
            return False, "linked_entities_bad"
        if a_obj["query_type"] not in VALID_QUERY_TYPES:
            return False, f"bad_query_type:{a_obj['query_type']}"
        if a_obj["logic"] not in {"AND", "OR"}:
            return False, f"bad_logic:{a_obj['logic']}"
        if not _is_str_list(a_obj["shared_entities"]) or not _is_str_list(a_obj["target_hops"]):
            return False, "shared_or_hops_bad"
        asks = a_obj["asks"]
        if not isinstance(asks, list) or not asks:
            return False, "asks_empty"
        for idx, ask in enumerate(asks):
            if not isinstance(ask, dict):
                return False, f"ask_{idx}_not_dict"
            akerr = _require_exact_keys(
                ask, ("ask_id", "subject", "aspect", "requirement", "span", "negative_constraint")
            )
            if akerr:
                return False, f"ask_{idx}_{akerr}"
            if not all(isinstance(ask[k], str) for k in ("ask_id", "subject", "aspect", "requirement", "span")):
                return False, f"ask_{idx}_str_field_bad"
            if not isinstance(ask["negative_constraint"], bool):
                return False, f"ask_{idx}_neg_not_bool"
            if not ask["ask_id"].strip() or not ask["requirement"].strip():
                return False, f"ask_{idx}_empty_core"
        return True, ""

    if task == "select_metapath":
        kerr = _require_exact_keys(u_obj, ("query", "anchors", "candidates")) or _require_exact_keys(
            a_obj, ("path_id", "op")
        )
        if kerr:
            return False, kerr
        if not isinstance(u_obj["query"], str) or not u_obj["query"].strip():
            return False, "user_query_empty"
        if not _is_str_list(u_obj["anchors"]):
            return False, "anchors_bad"
        cands = u_obj["candidates"]
        if not isinstance(cands, list) or not cands:
            return False, "candidates_empty"
        valid_pids = {"NONE"}
        for c in cands:
            if not isinstance(c, dict) or _require_exact_keys(c, ("path_id", "chain")):
                return False, "candidate_bad"
            if not isinstance(c["path_id"], str) or not isinstance(c["chain"], str):
                return False, "candidate_field_bad"
            valid_pids.add(c["path_id"])
        if a_obj["path_id"] not in valid_pids:
            return False, f"path_id_not_in_candidates:{a_obj['path_id']}"
        if a_obj["op"] not in VALID_OPS:
            return False, f"bad_op:{a_obj['op']}"
        return True, ""

    if task == "seq_id_filter":
        kerr = _require_exact_keys(u_obj, ("query", "asks", "ledger", "sections")) or _require_exact_keys(
            a_obj, ("keep_ids", "covered_ask_ids", "missing_ask_ids")
        )
        if kerr:
            return False, kerr
        if not isinstance(u_obj["query"], str) or not u_obj["query"].strip():
            return False, "user_query_empty"
        asks = u_obj["asks"]
        if not isinstance(asks, list) or not asks:
            return False, "asks_empty"
        valid_aids: set[str] = set()
        for a in asks:
            if not isinstance(a, dict) or _require_exact_keys(a, ("ask_id", "requirement")):
                return False, "ask_bad"
            valid_aids.add(str(a["ask_id"]))
        ledger = u_obj["ledger"]
        if not isinstance(ledger, dict) or _require_exact_keys(ledger, ("seen", "covered", "open")):
            return False, "ledger_bad"
        if not all(_is_str_list(ledger[k]) for k in ("seen", "covered", "open")):
            return False, "ledger_field_bad"
        secs = u_obj["sections"]
        if not isinstance(secs, list) or not secs:
            return False, "sections_empty"
        valid_sids: set[str] = set()
        for s in secs:
            if not isinstance(s, dict) or _require_exact_keys(s, ("sid", "entity", "aspect", "text")):
                return False, "section_bad"
            valid_sids.add(str(s["sid"]))
        for k in ("keep_ids", "covered_ask_ids", "missing_ask_ids"):
            if not _is_str_list(a_obj[k]):
                return False, f"{k}_not_str_list"
        if any(sid not in valid_sids for sid in a_obj["keep_ids"]):
            return False, "keep_id_not_in_sections"
        if any(aid not in valid_aids for aid in a_obj["covered_ask_ids"]):
            return False, "covered_aid_invalid"
        if any(aid not in valid_aids for aid in a_obj["missing_ask_ids"]):
            return False, "missing_aid_invalid"
        return True, ""

    if task == "pick_connectors":
        kerr = _require_exact_keys(u_obj, ("blocks",)) or _require_exact_keys(a_obj, ("connectors",))
        if kerr:
            return False, kerr
        blocks = u_obj["blocks"]
        if not isinstance(blocks, list) or not blocks:
            return False, "blocks_empty"
        for b in blocks:
            if not isinstance(b, dict) or _require_exact_keys(
                b, ("block_id", "ask_id", "entity", "aspect", "hop_order", "preview")
            ):
                return False, "block_bad"
            if not isinstance(b["hop_order"], int) or isinstance(b["hop_order"], bool):
                return False, "hop_order_not_int"
        conns = a_obj["connectors"]
        if not isinstance(conns, list) or len(conns) != len(blocks):
            return False, "connectors_length_mismatch"
        if any(c not in VALID_CONNECTORS for c in conns):
            return False, "bad_connector_enum"
        if conns[0] != "none":
            return False, "first_connector_must_be_none"
        return True, ""

    if task == "polish_block":
        kerr = _require_exact_keys(u_obj, ("block_id", "query", "entity", "aspect", "locked_facts")) or _require_exact_keys(
            a_obj, ("block_id", "prose")
        )
        if kerr:
            return False, kerr
        if not _is_str_list(u_obj["locked_facts"]) or not u_obj["locked_facts"]:
            return False, "locked_facts_empty"
        if not isinstance(a_obj["block_id"], str) or a_obj["block_id"] != u_obj["block_id"]:
            return False, "block_id_mismatch"
        if not isinstance(a_obj["prose"], str) or not a_obj["prose"].strip():
            return False, "prose_empty"
        return True, ""

    return False, "unhandled_task"


# =============================================================================
# 5. Crash-safe persistence & resumable JSONL helpers (Windows-safe)
# =============================================================================


def make_sample_id(schema_hash: str, task: str, variant: str, user_str: str) -> str:
    """ID tất định chống trùng lặp khi sinh dữ liệu nối tiếp (resumable JSONL)."""
    raw = f"{schema_hash}|{task}|{variant}|{user_str}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any, *, retries: int = 8) -> None:
    """Ghi JSON nguyên tử (tmp + flush + fsync + os.replace có retry chống khóa tạm trên Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    last_exc: OSError | None = None
    for attempt in range(retries):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.05 * (attempt + 1))
    tmp_path.unlink(missing_ok=True)
    if last_exc is not None:
        raise last_exc


def load_resumable_jsonl(path: Path, id_field: str = "sample_id") -> tuple[list[dict[str, Any]], set[str]]:
    """Đọc JSONL nối tiếp; nếu dòng cuối bị cắt dở do ngắt đột ngột thì cắt sạch tại chỗ."""
    if not path.is_file():
        return [], set()
    rows: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    good_offset = 0
    truncated = False
    raw_bytes = path.read_bytes()
    pos = 0
    total = len(raw_bytes)
    while pos < total:
        nl = raw_bytes.find(b"\n", pos)
        end = total if nl < 0 else nl + 1
        line_bytes = raw_bytes[pos:end]
        pos = end
        stripped = line_bytes.strip()
        if not stripped:
            good_offset = end
            continue
        try:
            obj = json.loads(stripped.decode("utf-8"))
            if not isinstance(obj, dict):
                raise TypeError("not_dict")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            if pos >= total:
                # Dòng cuối bị cắt dở do crash giữa lúc ghi
                truncated = True
                break
            continue
        sid = str(obj.get(id_field) or "").strip()
        if sid:
            if sid in done_ids:
                good_offset = end
                continue
            done_ids.add(sid)
        rows.append(obj)
        good_offset = end
    if truncated and good_offset < total:
        with path.open("r+b") as fh:
            fh.truncate(good_offset)
    _ = re  # keep clean namespace if needed
    return rows, done_ids

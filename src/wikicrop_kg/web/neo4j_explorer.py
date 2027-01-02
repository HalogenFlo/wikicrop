"""Truy vấn Neo4j phục vụ làm giàu dẫn chứng tài liệu gốc, tra cứu thực thể và thống kê đồ thị."""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Any
from urllib.parse import quote

from wikicrop_kg.config import settings
from wikicrop_kg.core.contracts_v7 import classify_coverage_status
from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi
from wikicrop_kg.graph.entity_linker_v712 import (
    extract_joined_code_tokens,
    fold_text,
    fuzzy_match_single_word_entity,
    match_flexible_alnum_code,
    match_unaccented_window,
    normalize_entity_surface,
    post_filter_linked_entities,
)
from wikicrop_kg.graph.graphrag_index import (
    _CASE_SENSITIVE_ABBREV_RE,
    GENERIC_SINGLE_WORD_ALIAS_NOISE,
    fold_code_tokens_d_stroke,
    is_span_inside_pest_phrase,
    mask_vi_compound_homonyms,
)
from wikicrop_kg.graph.neo4j_loader_v60 import infer_taxon_rank
from wikicrop_kg.graph.safety_filters import (
    doc_safe_cypher,
    is_safe_doc,
    is_safe_entity,
    is_safe_fact,
    is_safe_rel,
    is_safe_text_unit,
    rel_safe_cypher,
    unit_safe_cypher,
)
from wikicrop_kg.verify.pesticide_safety_gate import format_banned_bvtv_warning
from wikicrop_kg.web.scale_explainer import annotate_agronomic_scale

_LUCENE_ESCAPE_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')

try:
    from neo4j.exceptions import DriverError as _Neo4jDriverError
    from neo4j.exceptions import Neo4jError as _Neo4jError

    _NEO4J_RUNTIME_ERRORS: tuple[type[BaseException], ...] = (OSError, RuntimeError, _Neo4jDriverError, _Neo4jError)
except ImportError:
    _NEO4J_RUNTIME_ERRORS = (OSError, RuntimeError)

_NEO4J_SAFE_ERRORS: tuple[type[BaseException], ...] = _NEO4J_RUNTIME_ERRORS
logger = logging.getLogger(__name__)

# Shared Cypher safety predicates imported from safety_filters (excluding list/variety_list/quarantined/reference)
_DOC_SAFE_FILTER = doc_safe_cypher("doc")
_UNIT_SAFE_FILTER = unit_safe_cypher("u")
_UNIT_SAFE_FILTER_PREV = unit_safe_cypher("prev")
_UNIT_SAFE_FILTER_NXT = unit_safe_cypher("nxt")

_MAIN_PAGE_TITLE_KEYS = frozenset({"main page", "main_page", "trang chinh", "trang chính"})
_EXCLUDED_LOCAL_PAGE_TYPES = frozenset({"main_page", "list", "variety_list"})
_GENERIC_GARBAGE_ENTITY_KEYS = frozenset({
    "taxon:plantae",
    "phanloaisinhhoc:plantae",
    "sanphamvattu:hoa_chat",
    "sanphamvattu:hoa_chat_bvtv",
    "sanphamvattu:vat_tu",
    "sanphamvattu:thuoc",
    "sanphamvattu:phan_bon",
    "saubenh:sau_benh",
    "saubenh:benh_hai",
    "saubenh:sau_hai",
})
_VI_DIACRITIC_RE_EXP = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)


def _extract_page_id_from_unit_id(unit_id: str) -> int | None:
    m = re.match(r"^u:(\d+):", str(unit_id or "").strip())
    if m:
        val = int(m.group(1))
        return val if val > 0 else None
    return None


def build_wikicrop_url(
    page_title: str = "",
    *,
    page_id: int | str | None = None,
    section_path: str = "",
    unit_id: str = "",
    base_url: str | None = None,
) -> str:
    """Tạo URL bài viết MediaWiki gốc trên wikicrop.lab.io.vn (hỗ trợ deep-link #section UTF-8)."""
    base = (base_url or settings.wiki_base_url or "https://wikicrop.lab.io.vn/wikicrop/index.php").strip().rstrip("/")
    title_clean = re.sub(r"\s+", " ", str(page_title or "").strip())
    pid: int | None = None
    if isinstance(page_id, int) and page_id > 0:
        pid = page_id
    elif isinstance(page_id, str) and page_id.strip().isdigit() and int(page_id.strip()) > 0:
        pid = int(page_id.strip())
    if pid is None and unit_id:
        pid = _extract_page_id_from_unit_id(unit_id)

    url = ""
    if title_clean and norm_vi_key(title_clean) in _MAIN_PAGE_TITLE_KEYS:
        return ""
    if title_clean:
        slug = title_clean.replace(" ", "_")
        url = f"{base}/{quote(slug, safe='/():,-.')}"
    elif pid is not None and pid > 0:
        url = f"{base}?curid={pid}"
    if not url:
        return ""

    sec_raw = str(section_path or "").strip()
    if sec_raw:
        leaf = sec_raw.split(">")[-1].strip()
        if leaf and norm_vi_key(leaf) not in {"giới thiệu", "gioi thieu", "tham khảo", "tham khao"}:
            anchor_slug = re.sub(r"\s+", "_", leaf)
            # MediaWiki emits dot-hex byte escapes for characters outside its
            # anchor alphabet; this differs from RFC-3986 percent encoding.
            anchor = "".join(
                chr(byte) if (byte == 0x5F or 0x30 <= byte <= 0x39 or 0x41 <= byte <= 0x5A
                              or 0x61 <= byte <= 0x7A or byte in b"-:()")
                else f".{byte:02X}"
                for byte in anchor_slug.encode("utf-8")
            )
            url = f"{url}#{anchor}"
    return url
_rel_safe_filter = rel_safe_cypher
_REL_SAFE_FILTER = rel_safe_cypher("r")


def _is_local_rel_and_unit_safe(row: dict[str, Any] | None) -> bool:
    """Return True when a local relationship, document, entity, or text-unit dict passes safety gates."""
    if not isinstance(row, dict):
        return False
    if not is_safe_rel(row) or not is_safe_text_unit(row):
        return False
    if str(row.get("page_type") or "").strip().lower() in _EXCLUDED_LOCAL_PAGE_TYPES:
        return False
    if str(row.get("chunk_kind") or "").strip().lower() in {"reference_section", "list", "variety_list"}:
        return False
    title = str(row.get("page_title") or row.get("title") or "").strip()
    if title and norm_vi_key(title) in _MAIN_PAGE_TITLE_KEYS:
        return False
    heading = str(row.get("heading_path") or row.get("section_path") or "").lower()
    if "tham khảo" in heading:
        return False
    clean_text = str(row.get("clean_text") or row.get("noi_dung") or "").lower()
    return "truy cập ngày" not in clean_text
_INTERNAL_REL_TYPES = frozenset({
    "MO_TA_TRONG",
    "TOM_TAT",
    "CO_QUAN_SAT",
    "CO_HUONG_DAN_DAC_TRI",
    "CO_BUOC_CANH_TAC",
    "CHUNG_MINH_BOI",
    "CO_DOAN_VAN",
    "TAO_BOI",
    "DOAN_TIEP_THEO",
})


def format_fact_summary(fact: dict[str, Any]) -> str:
    """Tạo chuỗi mô tả ngắn gọn, dễ đọc cho một dữ kiện đa ngôi."""
    ftype = str(fact.get("fact_type") or "")
    subj = str(fact.get("subject_name") or "").strip()
    if ftype == "QuanSatTinhTrang":
        trait = str(fact.get("trait_name") or "").strip()
        rv = str(fact.get("raw_value") or "").strip()
        ur = str(fact.get("unit_raw") or "").strip()
        val = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
        if val:
            s_meta = fact.get("scale_meta") if isinstance(fact.get("scale_meta"), dict) else None
            val = annotate_agronomic_scale(trait, val, scale_meta=s_meta)
        season = str(fact.get("season") or "").strip()
        suffix = f" ({season})" if season else ""
        if val:
            head = f"{subj} — {trait}".strip(" —")
            return f"{head}: {val}{suffix}".strip() if head else f"{val}{suffix}".strip()
        fallback = str(fact.get("summary") or "").strip()
        if not fallback:
            for ev in fact.get("evidence") or []:
                if isinstance(ev, dict) and str(ev.get("quote") or "").strip():
                    fallback = str(ev["quote"]).strip()
                    break
        if not fallback:
            return ""
        if subj and not fallback.lower().startswith(subj.lower()):
            return f"{subj} — {fallback}"
        return fallback
    if ftype == "HuongDanDacTri":
        pests = ", ".join(str(x) for x in (fact.get("target_pests") or []) if x)
        mats = ", ".join(str(x) for x in (fact.get("materials") or []) if x)
        dosage = str(fact.get("dosage_text") or "").strip()
        timing = str(fact.get("timing_text") or "").strip()
        parts = [subj]
        if pests:
            parts.append(f"phòng trừ {pests}")
        if mats:
            parts.append(f"bằng {mats}")
        if dosage:
            parts.append(dosage)
        if timing:
            parts.append(f"({timing})")
        warn = format_banned_bvtv_warning(fact)
        if warn:
            parts.append(warn)
        return " ".join(p for p in parts if p).strip()
    if ftype == "BuocCanhTac":
        summ = str(fact.get("summary") or "").strip()
        avoid = ", ".join(str(x) for x in (fact.get("avoid_materials") or []) if x)
        extra = f" (tránh: {avoid})" if avoid else ""
        warn = format_banned_bvtv_warning(fact)
        warn_txt = f" {warn}" if warn else ""
        return f"{subj} — {summ}{extra}{warn_txt}".strip(" —")
    return str(fact.get("summary") or fact.get("trait_name") or fact.get("fact_id") or "").strip()


def _escape_lucene(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return ""
    tokens = [
        _LUCENE_ESCAPE_RE.sub(r"\\\1", tok)
        for tok in cleaned.split(" ")
        if tok.upper() not in {"AND", "OR", "NOT"}
    ]
    return " ".join(t for t in tokens if t)


class Neo4jExplorer:
    """Lớp truy vấn trực tiếp Neo4j cho dẫn chứng tài liệu gốc và tra cứu thực thể."""

    def __init__(self, driver: Any, database: str = "neo4j", *, local_index: Any = None) -> None:
        self.driver = driver
        self.database = database
        self.local_index = local_index
        self._lock = threading.RLock()
        self._wiki_catalog_cache: dict[str, Any] | None = None
        self._wiki_mota_cache: dict[str, tuple[int | None, str]] = {}

    def bind_local_index(self, local_index: Any) -> None:
        with self._lock:
            self.local_index = local_index
            self._wiki_catalog_cache = None
            self._wiki_mota_cache.clear()

    @staticmethod
    def _local_entity_key(ent: dict[str, Any]) -> str:
        return str(
            ent.get("entity_key")
            or ent.get("variety_key")
            or ent.get("crop_key")
            or ent.get("concept_key")
            or ent.get("taxon_key")
            or ent.get("key")
            or ""
        ).strip()

    @staticmethod
    def _local_entity_labels(ent: dict[str, Any]) -> list[str]:
        raw_nhan = ent.get("nhan") or ent.get("labels") or []
        if isinstance(raw_nhan, str):
            raw_nhan = [raw_nhan]
        sub_lbl = str(ent.get("sub_label") or ent.get("label") or "").strip()
        labels = [str(lbl) for lbl in raw_nhan if str(lbl) and str(lbl) not in {"ThucTheCayTrong", "KhaiNiemMien"}]
        if sub_lbl and sub_lbl not in labels:
            labels.insert(0, sub_lbl)
        return labels

    def _local_rows(self, name: str) -> list[dict[str, Any]]:
        """Return safe dictionary rows from a local GraphRAG index collection."""
        source = self.local_index
        if source is None:
            return []
        value = source.get(name, []) if isinstance(source, dict) else getattr(source, name, [])
        rows = value.values() if isinstance(value, dict) else value or []
        return [dict(row) for row in rows if isinstance(row, dict) and not row.get("source_quarantined")]

    def _local_entities(self) -> list[dict[str, Any]]:
        rows = self._local_rows("entities")
        if not rows:
            rows = self._local_rows("_entities")
        return [row for row in rows if is_safe_entity(row)]

    def _local_rels(self) -> list[dict[str, Any]]:
        rows = self._local_rows("relationships")
        if not rows:
            rows = self._local_rows("rels")
        if not rows:
            by_key = (
                self.local_index.get("rels_by_key", {})
                if isinstance(self.local_index, dict)
                else getattr(self.local_index, "rels_by_key", {})
            )
            seen_sigs: set[tuple[str, str, str]] = set()
            deduped: list[dict[str, Any]] = []
            for rs in (by_key.values() if isinstance(by_key, dict) else []):
                for r in rs or ():
                    if not isinstance(r, dict) or not is_safe_rel(r):
                        continue
                    sig = (str(r.get("src_key") or ""), str(r.get("rel_type") or ""), str(r.get("dst_key") or ""))
                    if all(sig) and sig in seen_sigs:
                        continue
                    if all(sig):
                        seen_sigs.add(sig)
                    deduped.append(dict(r))
            return deduped
        return [r for r in rows if is_safe_rel(r)]

    def _local_facts_by_subject(self) -> dict[str, list[dict[str, Any]]]:
        source = self.local_index
        value = source.get("facts_by_subject", {}) if isinstance(source, dict) else getattr(source, "facts_by_subject", {})
        if isinstance(value, dict) and value:
            return value
        grouped: dict[str, list[dict[str, Any]]] = {}
        for f in self._local_rows("facts"):
            if not is_safe_fact(f):
                continue
            sk = str(f.get("subject_key") or "").strip()
            if sk:
                grouped.setdefault(sk, []).append(f)
        return grouped

    def _local_entity_map(self) -> dict[str, dict[str, Any]]:
        source = self.local_index
        value = source.get("_entity_by_key", {}) if isinstance(source, dict) else getattr(source, "_entity_by_key", {})
        if isinstance(value, dict) and value:
            return {
                str(k): dict(v)
                for k, v in value.items()
                if isinstance(v, dict) and not v.get("source_quarantined") and is_safe_entity(v)
            }
        out: dict[str, dict[str, Any]] = {}
        for e in self._local_entities():
            ek = self._local_entity_key(e)
            if ek:
                out[ek] = e
        return out

    def get_wiki_page_catalog(self) -> dict[str, Any]:
        """Lazy-load & cache ánh xạ toàn bộ :TaiLieuNguon và dedicated_page_id từ Neo4j."""
        with self._lock:
            if self._wiki_catalog_cache is not None:
                return self._wiki_catalog_cache
            empty_cat: dict[str, Any] = {
                "page_title_by_id": {},
                "page_by_norm_title": {},
                "dedicated_by_key": {},
            }
            if self.driver is None:
                if self.local_index is None:
                    return empty_cat
                page_title_by_id_loc: dict[int, str] = {}
                page_by_norm_title_loc: dict[str, tuple[int | None, str]] = {}
                dedicated_by_key_loc: dict[str, tuple[int, str]] = {}
                for coll_name in ("documents", "pages", "text_units"):
                    for row in self._local_rows(coll_name):
                        if coll_name in {"documents", "pages"} and not is_safe_doc(row):
                            continue
                        if coll_name == "text_units" and not is_safe_text_unit(row):
                            continue
                        if not _is_local_rel_and_unit_safe(row):
                            continue
                        title = str(row.get("title") or row.get("page_title") or row.get("trang_nguon") or "").strip()
                        if not title or norm_vi_key(title) in _MAIN_PAGE_TITLE_KEYS:
                            continue
                        pid_raw = row.get("page_id")
                        pid = (
                            int(pid_raw)
                            if isinstance(pid_raw, (int, float)) or (isinstance(pid_raw, str) and pid_raw.strip().isdigit())
                            else None
                        )
                        if pid is not None and pid > 0:
                            page_title_by_id_loc.setdefault(pid, title)
                        page_by_norm_title_loc.setdefault(norm_vi_key(title), (pid, title))

                raw_rels_val = (
                    self.local_index.get("relationships", [])
                    if isinstance(self.local_index, dict)
                    else getattr(self.local_index, "relationships", [])
                ) or []
                safe_rel_pages: set[tuple[str, int]] = set()
                unsafe_rel_pages: set[tuple[str, int]] = set()
                for r in raw_rels_val:
                    if not isinstance(r, dict):
                        continue
                    sk = str(r.get("src_key") or "").strip()
                    if not sk:
                        continue
                    pid_raw = r.get("page_id") or r.get("dedicated_page_id")
                    if pid_raw is None:
                        dk = str(r.get("dst_key") or "").strip()
                        m_pid = re.match(r"^(?:doc|page):(\d+)$", dk)
                        if m_pid:
                            pid_raw = m_pid.group(1)
                    try:
                        r_pid = int(pid_raw) if pid_raw is not None else 0
                    except (TypeError, ValueError):
                        r_pid = 0
                    if r_pid > 0:
                        if is_safe_rel(r) and _is_local_rel_and_unit_safe(r):
                            safe_rel_pages.add((sk, r_pid))
                        else:
                            unsafe_rel_pages.add((sk, r_pid))

                for ent in self._local_entities():
                    if not _is_local_rel_and_unit_safe(ent):
                        continue
                    ek = self._local_entity_key(ent)
                    pid_raw = ent.get("dedicated_page_id")
                    if not ek or pid_raw is None:
                        continue
                    try:
                        pid_val = int(pid_raw)
                    except (TypeError, ValueError):
                        continue
                    if pid_val <= 0:
                        continue
                    if (ek, pid_val) in unsafe_rel_pages and (ek, pid_val) not in safe_rel_pages:
                        continue
                    doc_title = str(page_title_by_id_loc.get(pid_val) or "").strip()
                    if not doc_title or norm_vi_key(doc_title) in _MAIN_PAGE_TITLE_KEYS:
                        continue
                    dedicated_by_key_loc[ek] = (pid_val, doc_title)

                local_cat = {
                    "page_title_by_id": page_title_by_id_loc,
                    "page_by_norm_title": page_by_norm_title_loc,
                    "dedicated_by_key": dedicated_by_key_loc,
                }
                self._wiki_catalog_cache = local_cat
                return local_cat
            page_title_by_id: dict[int, str] = {}
            page_by_norm_title: dict[str, tuple[int | None, str]] = {}
            dedicated_by_key: dict[str, tuple[int, str]] = {}
            try:
                with self.driver.session(database=self.database) as sess:
                    doc_rows = sess.run(
                        f"""
                        MATCH (doc:TaiLieuNguon)
                        WHERE {_DOC_SAFE_FILTER}
                        RETURN doc.page_id AS page_id, doc.title AS title
                        """
                    ).data()
                    for row in doc_rows:
                        title = str(row.get("title") or "").strip()
                        if not title or norm_vi_key(title) in _MAIN_PAGE_TITLE_KEYS:
                            continue
                        pid_raw = row.get("page_id")
                        pid = int(pid_raw) if isinstance(pid_raw, (int, float)) or (isinstance(pid_raw, str) and pid_raw.strip().isdigit()) else None
                        if pid is not None and pid > 0:
                            page_title_by_id[pid] = title
                        page_by_norm_title.setdefault(norm_vi_key(title), (pid, title))

                    ded_rows = sess.run(
                        f"""
                        MATCH (n)
                        WHERE (n:ThucTheCayTrong OR n:KhaiNiemMien)
                          AND coalesce(n.source_quarantined, false) = false
                          AND n.dedicated_page_id IS NOT NULL
                        OPTIONAL MATCH (n)-[r]-(doc:TaiLieuNguon {{page_id: n.dedicated_page_id}})
                        WHERE {_DOC_SAFE_FILTER}
                          AND {_REL_SAFE_FILTER}
                        WITH n, doc
                        WHERE doc IS NOT NULL
                        RETURN coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS entity_key,
                               n.ten AS ten,
                               n.dedicated_page_id AS page_id,
                               doc.title AS doc_title
                        """
                    ).data()
                    for row in ded_rows:
                        ek = str(row.get("entity_key") or "").strip()
                        pid_raw = row.get("page_id")
                        if not ek or pid_raw is None:
                            continue
                        try:
                            pid_val = int(pid_raw)
                        except (TypeError, ValueError):
                            continue
                        if pid_val <= 0:
                            continue
                        doc_title = str(row.get("doc_title") or page_title_by_id.get(pid_val) or "").strip()
                        if not doc_title:
                            continue
                        if norm_vi_key(doc_title) in _MAIN_PAGE_TITLE_KEYS:
                            continue
                        dedicated_by_key[ek] = (pid_val, doc_title)
            except _NEO4J_SAFE_ERRORS as exc:
                logger.warning("Neo4j query failed in get_wiki_page_catalog: %s", exc)
                return empty_cat
            catalog = {
                "page_title_by_id": page_title_by_id,
                "page_by_norm_title": page_by_norm_title,
                "dedicated_by_key": dedicated_by_key,
            }
            self._wiki_catalog_cache = catalog
            return catalog

    def resolve_entity_describing_pages(self, entity_keys: list[str]) -> dict[str, tuple[int | None, str]]:
        """Tra theo lô trang :TaiLieuNguon chứa thông tin (MO_TA_TRONG) cho thực thể chưa có trang riêng."""
        out: dict[str, tuple[int | None, str]] = {}
        if not entity_keys or (self.driver is None and self.local_index is None):
            return out
        missing: list[str] = []
        seen: set[str] = set()
        with self._lock:
            for raw_k in entity_keys:
                k = str(raw_k or "").strip()
                if not k or k in seen:
                    continue
                seen.add(k)
                cached = self._wiki_mota_cache.get(k)
                if cached is not None:
                    if cached[0] or cached[1]:
                        out[k] = cached
                else:
                    missing.append(k)
        if not missing:
            return out
        if self.driver is None and self.local_index is not None:
            emap_loc = self._local_entity_map()
            safe_units_by_id = {
                str(u.get("unit_id") or u.get("chunk_id") or ""): u
                for u in self._local_rows("text_units")
                if (u.get("unit_id") or u.get("chunk_id")) and _is_local_rel_and_unit_safe(u)
            }
            safe_docs_by_id: dict[int, dict[str, Any]] = {}
            safe_docs_by_key: dict[str, dict[str, Any]] = {}
            for coll_name in ("documents", "pages"):
                for d in self._local_rows(coll_name):
                    if not _is_local_rel_and_unit_safe(d):
                        continue
                    dk_d = str(d.get("doc_key") or d.get("page_key") or d.get("key") or "").strip()
                    if dk_d:
                        safe_docs_by_key[dk_d] = d
                    pid_d = d.get("page_id")
                    try:
                        pid_int = int(pid_d) if pid_d is not None else 0
                    except (TypeError, ValueError):
                        pid_int = 0
                    if pid_int > 0:
                        safe_docs_by_id.setdefault(pid_int, d)

            cands_by_ek: dict[str, list[tuple[int, int, int, int | None, str]]] = {k: [] for k in missing}
            missing_set = set(missing)

            def _add_page_cand(ek_target: str, prio: int, pid_raw: Any, title_raw: Any) -> None:
                title = str(title_raw or "").strip()
                if not title or norm_vi_key(title) in _MAIN_PAGE_TITLE_KEYS:
                    return
                try:
                    pid = int(pid_raw) if pid_raw is not None else None
                except (TypeError, ValueError):
                    pid = None
                if pid is not None and pid <= 0:
                    pid = None
                ent_ten = str((emap_loc.get(ek_target) or {}).get("ten") or "").strip()
                exact_rank = 0 if (ent_ten and norm_vi_key(title) == norm_vi_key(ent_ten)) else 1
                if ek_target.startswith("nhomcay:") and exact_rank != 0:
                    return
                cands_by_ek[ek_target].append((prio, exact_rank, pid if pid is not None else 999999, pid, title))

            for r in self._local_rels():
                if not _is_local_rel_and_unit_safe(r) or r.get("rel_type") != "MO_TA_TRONG":
                    continue
                sk = str(r.get("src_key") or "").strip()
                if sk not in missing_set:
                    continue
                uid_r = str(r.get("unit_id") or "").strip()
                if uid_r and uid_r not in safe_units_by_id:
                    continue
                dk_r = str(r.get("dst_key") or "").strip()
                doc_r = safe_docs_by_key.get(dk_r)
                if doc_r is not None:
                    _add_page_cand(sk, 0, doc_r.get("page_id"), doc_r.get("title") or doc_r.get("page_title"))
                    continue
                pid_r = r.get("page_id")
                if pid_r is not None:
                    try:
                        pid_r_int = int(pid_r)
                    except (TypeError, ValueError):
                        pid_r_int = 0
                    if pid_r_int in safe_docs_by_id:
                        doc_r2 = safe_docs_by_id[pid_r_int]
                        _add_page_cand(sk, 0, pid_r_int, doc_r2.get("title") or doc_r2.get("page_title"))
                        continue
                if uid_r and uid_r in safe_units_by_id:
                    u_r = safe_units_by_id[uid_r]
                    _add_page_cand(sk, 0, u_r.get("page_id"), u_r.get("page_title") or u_r.get("trang_nguon"))
                elif r.get("doc_title") or r.get("page_title") or r.get("dst_name"):
                    _add_page_cand(sk, 0, r.get("page_id"), r.get("doc_title") or r.get("page_title") or r.get("dst_name"))

            facts_by_subj = self._local_facts_by_subject()
            for ek in missing:
                if ek.startswith("nhomcay:"):
                    continue
                for f in facts_by_subj.get(ek, []) or ():
                    if not _is_local_rel_and_unit_safe(f):
                        continue
                    for ev in f.get("evidence") or []:
                        if not isinstance(ev, dict):
                            continue
                        uid_ev = str(ev.get("unit_id") or "").strip()
                        if uid_ev and uid_ev in safe_units_by_id:
                            u_ev = safe_units_by_id[uid_ev]
                            _add_page_cand(ek, 1, u_ev.get("page_id"), u_ev.get("page_title") or u_ev.get("trang_nguon"))

            for u in safe_units_by_id.values():
                for linked in u.get("du_kien_lien_ket") or []:
                    if not isinstance(linked, dict) or not _is_local_rel_and_unit_safe(linked):
                        continue
                    sk_l = str(linked.get("subject_key") or "").strip()
                    if sk_l in missing_set and not sk_l.startswith("nhomcay:"):
                        _add_page_cand(sk_l, 1, u.get("page_id"), u.get("page_title") or u.get("trang_nguon"))

            with self._lock:
                for ek in missing:
                    cands = cands_by_ek.get(ek) or []
                    if cands:
                        cands.sort(key=lambda item: (item[0], item[1], item[2], item[4]))
                        val = (cands[0][3], cands[0][4])
                        self._wiki_mota_cache[ek] = val
                        out[ek] = val
                    else:
                        self._wiki_mota_cache[ek] = (None, "")
            return out
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    UNWIND $keys AS ek
                    MATCH (n)-[r:MO_TA_TRONG]->(doc:TaiLieuNguon)
                    WHERE (n:ThucTheCayTrong OR n:KhaiNiemMien)
                      AND coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) = ek
                      AND coalesce(doc.source_quarantined, false) = false
                      AND (NOT n:NhomCay OR toLower(coalesce(doc.title, '')) = toLower(coalesce(n.ten, '')))
                      AND {_DOC_SAFE_FILTER}
                      AND {_rel_safe_filter("r")}
                    WITH ek, n, doc,
                         CASE WHEN toLower(coalesce(doc.title, '')) = toLower(coalesce(n.ten, '')) THEN 0 ELSE 1 END AS exact_rank
                    ORDER BY exact_rank ASC, coalesce(doc.page_id, 999999) ASC
                    WITH ek, collect({{page_id: doc.page_id, title: doc.title}})[0] AS best
                    RETURN ek AS entity_key, best.page_id AS page_id, best.title AS doc_title
                    """,
                    keys=missing,
                ).data()
            found: set[str] = set()
            with self._lock:
                for r in rows:
                    ek = str(r.get("entity_key") or "").strip()
                    title = str(r.get("doc_title") or "").strip()
                    pid_raw = r.get("page_id")
                    pid = int(pid_raw) if isinstance(pid_raw, (int, float)) or (isinstance(pid_raw, str) and pid_raw.strip().isdigit()) else None
                    if ek and (title or (pid is not None and pid > 0)):
                        found.add(ek)
                        val = (pid, title)
                        self._wiki_mota_cache[ek] = val
                        out[ek] = val
                for k in missing:
                    if k not in found:
                        self._wiki_mota_cache[k] = (None, "")
        except _NEO4J_SAFE_ERRORS:
            return out
        return out

    def health_and_stats(self) -> dict[str, Any]:
        """Kiểm tra kết nối Neo4j (hoặc chế độ Local Index ngoại tuyến) và lấy thông tin tổng quan đồ thị."""
        if self.driver is None:
            if self.local_index is not None:
                manifest = (
                    self.local_index.get("manifest")
                    if isinstance(self.local_index, dict)
                    else getattr(self.local_index, "manifest", None)
                ) or {}
                run_info = {
                    k: manifest.get(k)
                    for k in ("run_id", "schema_version", "embedding_backend", "embedding_model", "embedding_dim")
                    if manifest.get(k) is not None
                } if isinstance(manifest, dict) else {}
                safe_units = [u for u in self._local_rows("text_units") if is_safe_text_unit(u) and _is_local_rel_and_unit_safe(u)]
                safe_docs = [d for d in (self._local_rows("documents") or self._local_rows("pages")) if is_safe_doc(d)]
                if safe_docs:
                    pages_cnt = len(safe_docs)
                else:
                    pages_cnt = len({
                        str(u.get("page_id") or u.get("page_title") or u.get("trang_nguon") or "")
                        for u in safe_units
                        if (u.get("page_id") or u.get("page_title") or u.get("trang_nguon"))
                    })
                ents = self._local_entities()
                crops_cnt = sum(1 for e in ents if "CayTrong" in self._local_entity_labels(e))
                vars_cnt = sum(1 for e in ents if "GiongCay" in self._local_entity_labels(e))
                facts_cnt = sum(1 for f in self._local_rows("facts") if is_safe_fact(f))
                if facts_cnt == 0:
                    seen_fids_h: set[str] = set()
                    for flist in self._local_facts_by_subject().values():
                        for f in flist or ():
                            if isinstance(f, dict) and is_safe_fact(f):
                                fid_h = str(f.get("fact_id") or id(f))
                                if fid_h not in seen_fids_h:
                                    seen_fids_h.add(fid_h)
                                    facts_cnt += 1
                comms_cnt = len(self._local_rows("communities"))
                rels_cnt = len(self._local_rels())
                return {
                    "status": "ok",
                    "neo4j_connected": False,
                    "local_index_connected": True,
                    "mode": "local-index",
                    "database": self.database,
                    "run_info": run_info,
                    "stats": {
                        "pages": pages_cnt,
                        "text_units": len(safe_units),
                        "crops": crops_cnt,
                        "varieties": vars_cnt,
                        "facts": facts_cnt,
                        "communities": comms_cnt,
                        "relationships": rels_cnt,
                    },
                }
            return {
                "status": "degraded",
                "neo4j_connected": False,
                "database": self.database,
                "error": "Chưa khởi tạo kết nối Neo4j.",
            }
        try:
            with self.driver.session(database=self.database) as sess:
                sess.run("RETURN 1 AS ok").single()
                run_row = sess.run(
                    """
                    MATCH (r:PhienChay)
                    RETURN r.run_id AS run_id,
                           r.schema_version AS schema_version,
                           r.embedding_backend AS embedding_backend,
                           r.embedding_model AS embedding_model,
                           r.embedding_dim AS embedding_dim
                    ORDER BY coalesce(r.loaded_at, 0) DESC
                    LIMIT 1
                    """
                ).single()
                stats_row = sess.run(
                    """
                    RETURN count { (n:TaiLieuNguon) } AS pages,
                           count { (n:DoanVanBan) } AS text_units,
                           count { (n:CayTrong) } AS crops,
                           count { (n:GiongCay) } AS varieties,
                           count { (n:DuKienNongHoc) } AS facts,
                           count { (n:CongDong) } AS communities,
                           count { ()-[r]->() } AS relationships
                    """
                ).single()
            return {
                "status": "ok",
                "neo4j_connected": True,
                "database": self.database,
                "run_info": dict(run_row) if run_row else {},
                "stats": dict(stats_row) if stats_row else {},
            }
        except _NEO4J_RUNTIME_ERRORS as exc:
            return {
                "status": "degraded",
                "neo4j_connected": False,
                "database": self.database,
                "error": str(exc),
            }

    def enrich_source_excerpts(
        self,
        citations: list[dict[str, Any]],
        facts: list[dict[str, Any]],
        text_units: list[dict[str, Any]],
        *,
        max_excerpts: int = 12,
    ) -> list[dict[str, Any]]:
        """Tổng hợp & làm giàu danh sách trích xuất tài liệu gốc từ :DoanVanBan trên Neo4j."""
        ordered_ids: list[str] = []
        meta_by_uid: dict[str, dict[str, Any]] = {}

        def _ensure_entry(
            uid: str,
            origin: str,
            *,
            page_title: str = "",
            quote: str = "",
            fallback_text: str = "",
            score: float | None = None,
            fact_summary: str = "",
        ) -> None:
            if not uid:
                return
            entry = meta_by_uid.get(uid)
            if entry is None:
                entry = {
                    "unit_id": uid,
                    "page_id": None,
                    "page_title": page_title,
                    "section_path": "",
                    "unit_index": None,
                    "quotes": [],
                    "full_text": fallback_text,
                    "excerpt_origin": origin,
                    "score": score,
                    "related_facts": [],
                }
                meta_by_uid[uid] = entry
                ordered_ids.append(uid)
            else:
                if page_title and not entry["page_title"]:
                    entry["page_title"] = page_title
                if fallback_text and not entry["full_text"]:
                    entry["full_text"] = fallback_text
                if score is not None and entry["score"] is None:
                    entry["score"] = score
            clean_q = (quote or "").strip()
            if clean_q and clean_q not in entry["quotes"]:
                entry["quotes"].append(clean_q)
            clean_fs = (fact_summary or "").strip()
            if clean_fs and clean_fs not in entry["related_facts"]:
                entry["related_facts"].append(clean_fs)

        # 1) Ưu tiên trích dẫn trực tiếp trong câu trả lời
        for cit in citations or []:
            uid = str(cit.get("source_id") or "").strip()
            if not uid or uid.startswith(("comm:", "obs:", "step:", "pest:", "pg:", "bvtv_registry:")):
                continue
            _ensure_entry(
                uid,
                "citation",
                page_title=str(cit.get("page_title") or "").strip(),
                quote=str(cit.get("quote") or "").strip(),
            )

        # 2) Chứng cứ từ các dữ kiện đa ngôi không bị cách ly
        for f in facts or []:
            if f.get("source_quarantined"):
                continue
            f_sum = format_fact_summary(f)
            for ev in f.get("evidence") or []:
                if not isinstance(ev, dict):
                    continue
                uid = str(ev.get("unit_id") or "").strip()
                if not uid:
                    continue
                quotes_list = [str(ev.get("quote") or "").strip()]
                for extra_q in ev.get("quotes") or []:
                    qs = str(extra_q or "").strip()
                    if qs and qs not in quotes_list:
                        quotes_list.append(qs)
                for q_item in quotes_list:
                    _ensure_entry(
                        uid,
                        "fact_evidence",
                        page_title=str(ev.get("page_title") or "").strip(),
                        quote=q_item,
                        fact_summary=f_sum,
                    )

        # 3) Các đoạn văn bản truy xuất liên quan từ vector/hybrid search
        for u in text_units or []:
            if u.get("source_quarantined"):
                continue
            uid = str(u.get("unit_id") or u.get("chunk_id") or "").strip()
            if not uid:
                continue
            sc_raw = u.get("score")
            sc_val = round(float(sc_raw), 4) if isinstance(sc_raw, (int, float)) else None
            _ensure_entry(
                uid,
                "retrieved_passage",
                page_title=str(u.get("page_title") or u.get("trang_nguon") or "").strip(),
                fallback_text=str(u.get("clean_text") or u.get("noi_dung") or "").strip(),
                score=sc_val,
            )

        target_ids = list(ordered_ids)
        if not target_ids:
            return []

        if self.driver is None and self.local_index is not None:
            local_units = {
                str(u.get("unit_id") or u.get("chunk_id") or ""): u
                for u in self._local_rows("text_units")
                if (u.get("unit_id") or u.get("chunk_id"))
                and is_safe_text_unit(u)
                and _is_local_rel_and_unit_safe(u)
            }
            target_ids = [uid for uid in target_ids if uid in local_units or meta_by_uid[uid].get("excerpt_origin") == "citation"]
            for uid in target_ids:
                unit = local_units.get(uid)
                if not unit:
                    continue
                entry = meta_by_uid[uid]
                if not entry.get("full_text"):
                    entry["full_text"] = str(unit.get("clean_text") or unit.get("noi_dung") or "").strip()
                if not entry.get("page_title"):
                    entry["page_title"] = str(unit.get("page_title") or unit.get("trang_nguon") or "").strip()
                entry["page_id"] = unit.get("page_id")
                entry["page_type"] = str(unit.get("page_type") or "")
                entry["section_path"] = str(unit.get("heading_path") or unit.get("section_path") or "")
                entry["unit_index"] = unit.get("order_index")
        valid_neo_ids: set[str] | None = None
        if self.driver is not None:
            try:
                with self.driver.session(database=self.database) as sess:
                    rows = sess.run(
                        f"""
                        MATCH (doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                        WHERE u.unit_id IN $unit_ids
                          AND {_DOC_SAFE_FILTER}
                          AND {_UNIT_SAFE_FILTER}
                        RETURN u.unit_id AS unit_id,
                               doc.page_id AS page_id,
                               doc.title AS page_title,
                               coalesce(doc.page_type, '') AS page_type,
                               coalesce(u.heading_path, u.section_path, '') AS section_path,
                               coalesce(u.order_index, 0) AS unit_index,
                               coalesce(u.is_reference_section, false) AS is_ref,
                               coalesce(u.source_quarantined, false) AS is_quarantined,
                               coalesce(u.exclude_from_retrieval, false) AS is_excluded,
                               u.clean_text AS clean_text
                        """,
                        unit_ids=target_ids,
                    ).data()
                valid_neo_ids = set()
                for row in rows:
                    uid = str(row.get("unit_id") or "")
                    if uid in meta_by_uid:
                        valid_neo_ids.add(uid)
                        entry = meta_by_uid[uid]
                        entry["page_id"] = row.get("page_id")
                        entry["page_title"] = str(row.get("page_title") or entry["page_title"])
                        entry["page_type"] = str(row.get("page_type") or "")
                        entry["section_path"] = str(row.get("section_path") or "")
                        entry["unit_index"] = row.get("unit_index")
                        entry["is_reference_section"] = bool(row.get("is_ref", False))
                        entry["source_quarantined"] = bool(row.get("is_quarantined", False))
                        entry["exclude_from_retrieval"] = bool(row.get("is_excluded", False))
                        if row.get("clean_text"):
                            entry["full_text"] = str(row["clean_text"])
            except _NEO4J_SAFE_ERRORS:
                # Giữ nguyên fallback_text đã thu thập từ text_units nếu Neo4j lỗi tạm thời
                valid_neo_ids = None

        all_out = [
            meta_by_uid[uid]
            for uid in target_ids
            if (valid_neo_ids is None or uid in valid_neo_ids)
            and (meta_by_uid[uid]["full_text"] or meta_by_uid[uid]["quotes"])
        ]
        # Lọc main_page / quarantined / reference / excluded TRƯỚC khi cắt [:max_excerpts]
        non_ref = [
            ex for ex in all_out
            if not ex.get("is_reference_section")
            and not ex.get("source_quarantined")
            and not ex.get("exclude_from_retrieval")
            and str(ex.get("page_type") or "").lower() not in _EXCLUDED_LOCAL_PAGE_TYPES
            and norm_vi_key(str(ex.get("page_title") or "")) not in _MAIN_PAGE_TITLE_KEYS
            and "tham khảo" not in str(ex.get("section_path") or "").lower()
            and "truy cập ngày" not in str(ex.get("full_text") or "").lower()
        ]
        out_trimmed = non_ref[:max_excerpts]
        for ex in out_trimmed:
            pt = str(ex.get("page_title") or "")
            pid = ex.get("page_id")
            uid = str(ex.get("unit_id") or "")
            sp = str(ex.get("section_path") or "")
            ex["wiki_page_url"] = build_wikicrop_url(pt, page_id=pid, unit_id=uid)
            ex["wiki_url"] = build_wikicrop_url(pt, page_id=pid, section_path=sp, unit_id=uid)
        return out_trimmed

    def get_document_passage(self, unit_id: str) -> dict[str, Any] | None:
        """Lấy chi tiết một đoạn văn gốc trên Neo4j (hoặc Local Index) kèm đoạn liền trước và liền sau."""
        uid_clean = (unit_id or "").strip()
        if not uid_clean or (self.driver is None and self.local_index is None):
            return None
        doc: dict[str, Any] | None = None
        if self.driver is None and self.local_index is not None:
            docs_all = [d for d in (self._local_rows("documents") or self._local_rows("pages"))]
            docs_by_pid: dict[int, dict[str, Any]] = {}
            unsafe_pids: set[int] = set()
            for d in docs_all:
                pid_raw = d.get("page_id")
                try:
                    pid_i = int(pid_raw) if pid_raw is not None else 0
                except (TypeError, ValueError):
                    pid_i = 0
                if pid_i > 0:
                    if is_safe_doc(d) and str(d.get("page_type") or "").strip().lower() not in _EXCLUDED_LOCAL_PAGE_TYPES:
                        docs_by_pid[pid_i] = d
                    else:
                        unsafe_pids.add(pid_i)

            safe_units_by_id: dict[str, dict[str, Any]] = {}
            for u in self._local_rows("text_units"):
                uid_u = str(u.get("unit_id") or u.get("chunk_id") or "").strip()
                if not uid_u or not is_safe_text_unit(u) or not _is_local_rel_and_unit_safe(u):
                    continue
                pid_u_raw = u.get("page_id")
                try:
                    pid_u = int(pid_u_raw) if pid_u_raw is not None else 0
                except (TypeError, ValueError):
                    pid_u = 0
                if pid_u > 0 and pid_u in unsafe_pids:
                    continue
                safe_units_by_id[uid_u] = u

            target = safe_units_by_id.get(uid_clean)
            if target is None:
                return None

            prev_unit: dict[str, Any] | None = None
            next_unit: dict[str, Any] | None = None
            for r in self._local_rels():
                if r.get("rel_type") != "DOAN_TIEP_THEO":
                    continue
                sk = str(r.get("src_key") or "").strip()
                dk = str(r.get("dst_key") or "").strip()
                if dk == uid_clean and sk in safe_units_by_id and prev_unit is None:
                    pu = safe_units_by_id[sk]
                    prev_unit = {
                        "unit_id": sk,
                        "section_path": str(pu.get("heading_path") or pu.get("section_path") or ""),
                        "clean_text": str(pu.get("clean_text") or pu.get("noi_dung") or ""),
                    }
                elif sk == uid_clean and dk in safe_units_by_id and next_unit is None:
                    nu = safe_units_by_id[dk]
                    next_unit = {
                        "unit_id": dk,
                        "section_path": str(nu.get("heading_path") or nu.get("section_path") or ""),
                        "clean_text": str(nu.get("clean_text") or nu.get("noi_dung") or ""),
                    }

            if prev_unit is None or next_unit is None:
                t_pid = target.get("page_id")
                t_title = norm_vi_key(str(target.get("page_title") or target.get("trang_nguon") or ""))
                siblings = [
                    u for u in safe_units_by_id.values()
                    if (t_pid is not None and u.get("page_id") == t_pid)
                    or (t_pid is None and t_title and norm_vi_key(str(u.get("page_title") or u.get("trang_nguon") or "")) == t_title)
                ]
                siblings.sort(key=lambda u: (int(u.get("order_index") or 0), str(u.get("unit_id") or u.get("chunk_id") or "")))
                for idx_s, s_u in enumerate(siblings):
                    if str(s_u.get("unit_id") or s_u.get("chunk_id") or "") == uid_clean:
                        if prev_unit is None and idx_s > 0:
                            pu = siblings[idx_s - 1]
                            prev_unit = {
                                "unit_id": str(pu.get("unit_id") or pu.get("chunk_id") or ""),
                                "section_path": str(pu.get("heading_path") or pu.get("section_path") or ""),
                                "clean_text": str(pu.get("clean_text") or pu.get("noi_dung") or ""),
                            }
                        if next_unit is None and idx_s + 1 < len(siblings):
                            nu = siblings[idx_s + 1]
                            next_unit = {
                                "unit_id": str(nu.get("unit_id") or nu.get("chunk_id") or ""),
                                "section_path": str(nu.get("heading_path") or nu.get("section_path") or ""),
                                "clean_text": str(nu.get("clean_text") or nu.get("noi_dung") or ""),
                            }
                        break

            pid_val = target.get("page_id")
            doc_meta = docs_by_pid.get(int(pid_val)) if isinstance(pid_val, int) and pid_val in docs_by_pid else None
            page_title = str(
                (doc_meta or {}).get("title")
                or target.get("page_title")
                or target.get("trang_nguon")
                or ""
            ).strip()
            doc = {
                "unit_id": uid_clean,
                "page_id": pid_val,
                "page_title": page_title,
                "section_path": str(target.get("heading_path") or target.get("section_path") or ""),
                "unit_index": int(target.get("order_index") or 0),
                "clean_text": str(target.get("clean_text") or target.get("noi_dung") or ""),
                "prev_unit": prev_unit,
                "next_unit": next_unit,
            }
        else:
            try:
                with self.driver.session(database=self.database) as sess:
                    row = sess.run(
                        f"""
                        MATCH (u:DoanVanBan {{unit_id: $unit_id}})<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                        WHERE {_DOC_SAFE_FILTER}
                          AND {_UNIT_SAFE_FILTER}
                        OPTIONAL MATCH (prev:DoanVanBan)-[:DOAN_TIEP_THEO]->(u)
                        WHERE {_UNIT_SAFE_FILTER_PREV}
                        OPTIONAL MATCH (u)-[:DOAN_TIEP_THEO]->(nxt:DoanVanBan)
                        WHERE {_UNIT_SAFE_FILTER_NXT}
                        RETURN u.unit_id AS unit_id,
                               doc.page_id AS page_id,
                               doc.title AS page_title,
                               coalesce(u.heading_path, u.section_path, '') AS section_path,
                               coalesce(u.order_index, 0) AS unit_index,
                               u.clean_text AS clean_text,
                               CASE
                                 WHEN prev IS NOT NULL THEN {{
                                   unit_id: prev.unit_id,
                                   section_path: coalesce(prev.heading_path, prev.section_path, ''),
                                   clean_text: prev.clean_text
                                 }}
                                 ELSE null
                               END AS prev_unit,
                               CASE
                                 WHEN nxt IS NOT NULL THEN {{
                                   unit_id: nxt.unit_id,
                                   section_path: coalesce(nxt.heading_path, nxt.section_path, ''),
                                   clean_text: nxt.clean_text
                                 }}
                                 ELSE null
                               END AS next_unit
                        LIMIT 1
                        """,
                        unit_id=uid_clean,
                    ).single()
            except _NEO4J_SAFE_ERRORS as exc:
                logger.warning("Neo4j query failed in get_document_passage(%s): %s", uid_clean, exc)
                return None
            if not row:
                return None
            doc = dict(row)

        doc["wiki_page_url"] = build_wikicrop_url(
            str(doc.get("page_title") or ""),
            page_id=doc.get("page_id"),
            unit_id=str(doc.get("unit_id") or ""),
        )
        doc["wiki_url"] = build_wikicrop_url(
            str(doc.get("page_title") or ""),
            page_id=doc.get("page_id"),
            section_path=str(doc.get("section_path") or ""),
            unit_id=str(doc.get("unit_id") or ""),
        )
        return doc

    def search_entities(self, query: str, *, limit: int = 12) -> list[dict[str, Any]]:
        """Tìm kiếm thực thể trên Neo4j hoặc Local Index (hỗ trợ bỏ dấu, ghép mã và lọc thực thể nhiễu)."""
        q_clean = re.sub(r"\s+", " ", (query or "")).strip()
        if not q_clean or (self.driver is None and self.local_index is None):
            return []
        lim = max(1, min(int(limit), 30))
        q_norm = norm_vi_key(q_clean)
        q_fold = fold_text(q_norm)
        q_compact = re.sub(r"[\s\-]+", "", q_fold)
        q_toks = set(re.findall(r"[^\W_]+", q_norm, re.UNICODE))
        q_fold_toks = {fold_text(t) for t in q_toks if fold_text(t)}

        if self.driver is None and self.local_index is not None:
            scored_local: list[tuple[float, int, str, dict[str, Any]]] = []
            for ent in self._local_entities():
                if not _is_local_rel_and_unit_safe(ent):
                    continue
                ek = self._local_entity_key(ent)
                if not ek or ek in _GENERIC_GARBAGE_ENTITY_KEYS:
                    continue
                ten = str(ent.get("ten") or ent.get("ten_chinh") or ent.get("name") or ek).strip()
                ten_n = norm_vi_key(ten)
                if not ten or ten_n in GENERIC_SINGLE_WORD_ALIAS_NOISE:
                    continue
                lbls = self._local_entity_labels(ent)
                raw_nhan = ent.get("nhan") or ent.get("labels") or lbls
                if isinstance(raw_nhan, str):
                    raw_nhan = [raw_nhan]
                lbl = lbls[0] if lbls else "ThucThe"
                if lbl in {"SanPhamVatTu", "PhanLoaiSinhHoc", "TinhTrang"} and ten_n in {"hóa chất", "hoá chất", "vật tư", "thực vật", "nông sản"}:
                    continue
                aliases = list(dict.fromkeys(
                    str(a).strip()
                    for a in [*(ent.get("cach_goi") or []), *(ent.get("aliases") or [])]
                    if str(a or "").strip()
                ))
                best_bonus = 0.0
                best_f1 = 0.0
                for surf in [ten, *aliases]:
                    sn = norm_vi_key(surf)
                    if not sn:
                        continue
                    sf = fold_text(sn)
                    sc = re.sub(r"[\s\-]+", "", sf)
                    if sn == q_norm:
                        best_bonus = max(best_bonus, 120.0)
                    elif sf == q_fold:
                        best_bonus = max(best_bonus, 100.0)
                    elif sc == q_compact and len(q_compact) >= 2:
                        best_bonus = max(best_bonus, 95.0)
                    elif re.search(rf"(?<!\w){re.escape(q_norm)}(?!\w)", sn):
                        best_bonus = max(best_bonus, 60.0)
                    elif re.search(rf"(?<!\w){re.escape(q_fold)}(?!\w)", sf):
                        best_bonus = max(best_bonus, 50.0)
                    elif len(q_fold) >= 3 and (q_fold in sf or (len(sf) >= 3 and sf in q_fold)):
                        best_bonus = max(best_bonus, 25.0)
                    s_toks = set(re.findall(r"[^\W_]+", sn, re.UNICODE))
                    if q_toks and s_toks:
                        ov = len(q_toks & s_toks)
                        if ov:
                            best_f1 = max(best_f1, 2.0 * ov / (len(q_toks) + len(s_toks)))
                    s_fold_toks = {fold_text(t) for t in s_toks if fold_text(t)}
                    if q_fold_toks and s_fold_toks:
                        ov_f = len(q_fold_toks & s_fold_toks)
                        if ov_f:
                            best_f1 = max(best_f1, 0.95 * (2.0 * ov_f / (len(q_fold_toks) + len(s_fold_toks))))
                if best_bonus == 0.0 and best_f1 == 0.0 and len(q_fold) >= 4:
                    from rapidfuzz import fuzz as _rf_fuzz_search

                    for surf in [ten, *aliases]:
                        sf = fold_text(norm_vi_key(surf))
                        if len(sf) >= 3:
                            ratio = float(_rf_fuzz_search.ratio(q_fold, sf))
                            if ratio >= 85.0:
                                best_bonus = max(best_bonus, ratio * 0.4)
                if best_bonus == 0.0 and best_f1 == 0.0:
                    continue
                rich_boost = 0.5 if (ent.get("has_dedicated_page") or int(ent.get("fact_count") or 0) > 0) else 0.0
                combined = best_bonus + best_f1 * 20.0 + rich_boost
                item = {
                    "entity_key": ek,
                    "label": lbl,
                    "labels": list(raw_nhan) if raw_nhan else [lbl],
                    "ten": ten,
                    "cach_goi": aliases[:8],
                    "mo_ta": str(ent.get("mo_ta") or ""),
                    "score": round(combined, 4),
                }
                scored_local.append((combined, len(ten), ek, item))
            scored_local.sort(key=lambda tup: (-tup[0], tup[1], tup[2]))
            return [tup[3] for tup in scored_local[:lim]]

        ft_limit = max(lim * 4, 40)
        rows_by_key: dict[str, dict[str, Any]] = {}
        ft_q = _escape_lucene(q_clean)
        try:
            with self.driver.session(database=self.database) as sess:
                if ft_q:
                    try:
                        ft_rows = sess.run(
                            """
                            MATCH (n)
                            SEARCH n IN (FULLTEXT INDEX wikicrop_vietnamese_ft FOR $search_text LIMIT $limit)
                            SCORE AS score
                            WHERE (n:ThucTheCayTrong OR n:KhaiNiemMien)
                              AND NOT coalesce(n.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                              AND NOT coalesce(n.concept_key, n.key, '') IN ['sanphamvattu:hoa_chat', 'sanphamvattu:hoa_chat_bvtv']
                            RETURN labels(n) AS nhan,
                                   coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS entity_key,
                                   n.ten AS ten_chinh,
                                   coalesce(n.cach_goi, []) AS cach_goi,
                                   coalesce(n.mo_ta, '') AS mo_ta,
                                   score AS match_score
                            ORDER BY match_score DESC
                            LIMIT $limit
                            """,
                            search_text=ft_q,
                            limit=ft_limit,
                        ).data()
                        for r in ft_rows:
                            ek = str(r.get("entity_key") or "").strip()
                            if ek and ek not in _GENERIC_GARBAGE_ENTITY_KEYS and ek not in rows_by_key:
                                rows_by_key[ek] = r
                    except _NEO4J_SAFE_ERRORS as exc:
                        logger.warning("Neo4j fulltext query failed in search_entities(%s): %s", q_clean, exc)

                if len(q_clean) >= 2:
                    try:
                        contains_rows = sess.run(
                            """
                            MATCH (n)
                            WHERE (n:ThucTheCayTrong OR n:KhaiNiemMien)
                              AND NOT coalesce(n.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                              AND NOT coalesce(n.concept_key, n.key, '') IN ['sanphamvattu:hoa_chat', 'sanphamvattu:hoa_chat_bvtv']
                              AND (
                                toLower(coalesce(n.ten, '')) CONTAINS toLower($q)
                                OR any(a IN coalesce(n.cach_goi, []) WHERE toLower(a) CONTAINS toLower($q))
                              )
                            RETURN labels(n) AS nhan,
                                   coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS entity_key,
                                   n.ten AS ten_chinh,
                                   coalesce(n.cach_goi, []) AS cach_goi,
                                   coalesce(n.mo_ta, '') AS mo_ta,
                                   2.0 AS match_score
                            LIMIT 15
                            """,
                            q=q_clean,
                        ).data()
                        for r in contains_rows:
                            ek = str(r.get("entity_key") or "").strip()
                            if ek and ek not in _GENERIC_GARBAGE_ENTITY_KEYS and ek not in rows_by_key:
                                rows_by_key[ek] = r
                    except _NEO4J_SAFE_ERRORS as exc:
                        logger.warning("Neo4j contains query failed in search_entities(%s): %s", q_clean, exc)
        except _NEO4J_SAFE_ERRORS as exc:
            logger.warning("Neo4j session failed in search_entities(%s): %s", q_clean, exc)
            return []

        scored_out: list[tuple[float, int, str, dict[str, Any]]] = []
        for ek, r in rows_by_key.items():
            ten = str(r.get("ten_chinh") or ek)
            aliases = list(r.get("cach_goi") or [])[:8]
            bm25 = float(r.get("match_score") or 0.0)
            best_bonus = 0.0
            best_f1 = 0.0
            for surf in [ten, *aliases]:
                sn = norm_vi_key(str(surf or ""))
                if not sn:
                    continue
                if sn == q_norm:
                    best_bonus = max(best_bonus, 100.0)
                elif re.search(rf"(?<!\w){re.escape(q_norm)}(?!\w)", sn):
                    best_bonus = max(best_bonus, 50.0)
                s_toks = set(sn.split())
                if q_toks and s_toks:
                    ov = len(q_toks & s_toks)
                    if ov:
                        f1 = 2.0 * ov / (len(q_toks) + len(s_toks))
                        best_f1 = max(best_f1, f1)
            combined = best_bonus + best_f1 * 20.0 + min(bm25, 15.0) * 0.3
            labels = [lbl for lbl in (r.get("nhan") or []) if lbl not in {"ThucTheCayTrong", "KhaiNiemMien"}]
            item = {
                "entity_key": ek,
                "label": labels[0] if labels else ((r.get("nhan") or ["ThucThe"])[0]),
                "labels": r.get("nhan") or [],
                "ten": ten,
                "cach_goi": aliases,
                "mo_ta": str(r.get("mo_ta") or ""),
                "score": round(combined, 4),
            }
            scored_out.append((combined, len(ten), ek, item))

        scored_out.sort(key=lambda tup: (-tup[0], tup[1], tup[2]))
        return [tup[3] for tup in scored_out[:lim]]

    def get_entity_detail(self, entity_key: str) -> dict[str, Any] | None:
        """Lấy hồ sơ chi tiết thực thể, phân loại sinh học, quan hệ, dữ kiện và đoạn tài liệu gốc."""
        ek = (entity_key or "").strip()
        if not ek or (self.driver is None and self.local_index is None):
            return None

        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            ent = emap.get(ek)
            if ent is None:
                for cand in self._local_entities():
                    if ek in {
                        self._local_entity_key(cand),
                        str(cand.get("crop_key") or "").strip(),
                        str(cand.get("variety_key") or "").strip(),
                        str(cand.get("concept_key") or "").strip(),
                        str(cand.get("taxon_key") or "").strip(),
                        str(cand.get("key") or "").strip(),
                    }:
                        ent = cand
                        break
            if ent is None or not _is_local_rel_and_unit_safe(ent):
                return None
            resolved_ek = self._local_entity_key(ent) or ek
            lbls = self._local_entity_labels(ent)
            raw_nhan = ent.get("nhan") or ent.get("labels") or lbls
            if isinstance(raw_nhan, str):
                raw_nhan = [raw_nhan]
            node_row: dict[str, Any] = {
                "labels": list(raw_nhan) if raw_nhan else lbls,
                "entity_key": resolved_ek,
                "ten": str(ent.get("ten") or ent.get("ten_chinh") or resolved_ek),
                "cach_goi": list(dict.fromkeys(str(a).strip() for a in [*(ent.get("cach_goi") or []), *(ent.get("aliases") or [])] if str(a or "").strip())),
                "mo_ta": str(ent.get("mo_ta") or ""),
                "has_dedicated_page": bool(ent.get("has_dedicated_page", False)),
                "dedicated_page_id": ent.get("dedicated_page_id"),
            }
            tax_entries = self.get_taxonomy_for_entities([resolved_ek])
            tax_rows = [
                {"taxon_key": t.get("taxon_key"), "ten": t.get("ten"), "rank": t.get("rank", "")}
                for t in ((tax_entries[0].get("taxa") or []) if tax_entries else [])
                if t.get("taxon_key") and str(t.get("taxon_key")) not in {"taxon:plantae", "phanloaisinhhoc:plantae"}
            ][:10]

            rel_rows: list[dict[str, Any]] = []
            seen_rel_sigs: set[tuple[str, str, str]] = set()
            mota_pids: set[int] = set()
            mota_uids: set[str] = set()
            for r in self._local_rels():
                sk = str(r.get("src_key") or "").strip()
                dk = str(r.get("dst_key") or "").strip()
                rt = str(r.get("rel_type") or "").strip()
                if rt == "MO_TA_TRONG" and sk == resolved_ek:
                    if r.get("unit_id"):
                        mota_uids.add(str(r["unit_id"]).strip())
                    if r.get("page_id") is not None:
                        try:
                            mota_pids.add(int(r["page_id"]))
                        except (TypeError, ValueError):
                            pass
                    continue
                if rt in _INTERNAL_REL_TYPES or (sk != resolved_ek and dk != resolved_ek):
                    continue
                other_k = dk if sk == resolved_ek else sk
                if other_k in {"taxon:plantae", "phanloaisinhhoc:plantae"}:
                    continue
                src_ent = emap.get(sk, {})
                dst_ent = emap.get(dk, {})
                sig = (sk, rt, dk)
                if sig in seen_rel_sigs:
                    continue
                seen_rel_sigs.add(sig)
                rel_rows.append({
                    "src_key": sk,
                    "src_name": str(r.get("src_name") or src_ent.get("ten") or sk),
                    "src_labels": list(r.get("src_labels") or self._local_entity_labels(src_ent)),
                    "rel_type": rt,
                    "dst_key": dk,
                    "dst_name": str(r.get("dst_name") or dst_ent.get("ten") or dk),
                    "dst_labels": list(r.get("dst_labels") or self._local_entity_labels(dst_ent)),
                })
            rel_rows.sort(key=lambda r: (str(r.get("rel_type") or ""), str(r.get("dst_key") or ""), str(r.get("src_key") or "")))
            rel_rows = rel_rows[:500]

            raw_subj_facts = list(self._local_facts_by_subject().get(resolved_ek, []))
            if not raw_subj_facts:
                raw_subj_facts = [
                    f for f in self._local_rows("facts")
                    if str(f.get("subject_key") or "").strip() == resolved_ek
                ]
            facts_all = [
                f for f in raw_subj_facts
                if isinstance(f, dict)
                and is_safe_fact(f)
                and not f.get("ocr_temp_suspect")
                and not f.get("unit_anomaly")
                and not f.get("generic_untargeted")
            ]

            ded_pid = ent.get("dedicated_page_id")
            if ded_pid is not None:
                try:
                    mota_pids.add(int(ded_pid))
                except (TypeError, ValueError):
                    pass
            ent_title_n = norm_vi_key(node_row["ten"])
            doc_rows = []
            for u in self._local_rows("text_units"):
                if not is_safe_text_unit(u) or not _is_local_rel_and_unit_safe(u):
                    continue
                uid_u = str(u.get("unit_id") or u.get("chunk_id") or "").strip()
                pid_u = u.get("page_id")
                ptitle_u = str(u.get("page_title") or u.get("trang_nguon") or "").strip()
                matched_u = (
                    (uid_u and uid_u in mota_uids)
                    or (isinstance(pid_u, int) and pid_u in mota_pids)
                    or (ent_title_n and norm_vi_key(ptitle_u) == ent_title_n)
                )
                if matched_u:
                    doc_rows.append({
                        "unit_id": uid_u,
                        "page_id": pid_u,
                        "page_title": ptitle_u,
                        "section_path": str(u.get("heading_path") or u.get("section_path") or ""),
                        "order_index": int(u.get("order_index") or 0),
                        "clean_text": str(u.get("clean_text") or u.get("noi_dung") or ""),
                    })
            doc_rows.sort(key=lambda u: (int(u.get("order_index") or 0), str(u.get("unit_id") or "")))
            doc_rows = doc_rows[:6]
        else:
            try:
                with self.driver.session(database=self.database) as sess:
                    node_row = sess.run(
                        """
                        MATCH (n)
                        WHERE (n:ThucTheCayTrong OR n:KhaiNiemMien)
                          AND (n.crop_key = $entity_key OR n.variety_key = $entity_key
                               OR n.concept_key = $entity_key OR n.key = $entity_key OR n.taxon_key = $entity_key)
                        RETURN labels(n) AS labels,
                               coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS entity_key,
                               n.ten AS ten,
                               coalesce(n.cach_goi, []) AS cach_goi,
                               coalesce(n.mo_ta, '') AS mo_ta,
                               coalesce(n.has_dedicated_page, false) AS has_dedicated_page,
                               n.dedicated_page_id AS dedicated_page_id
                        LIMIT 1
                        """,
                        entity_key=ek,
                    ).single()
                    if not node_row:
                        return None

                    tax_rows = sess.run(
                        """
                        MATCH (n)
                        WHERE (n:ThucTheCayTrong OR n:KhaiNiemMien)
                          AND coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) = $entity_key
                        OPTIONAL MATCH (n)<-[:BAO_GOM*0..3]-(:ThucTheCayTrong)-[:THUOC_PHAN_LOAI]->(leaf:PhanLoaiSinhHoc)<-[:BAO_GOM*0..8]-(t:PhanLoaiSinhHoc)
                        WHERE NOT coalesce(t.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                        RETURN DISTINCT t.taxon_key AS taxon_key, t.ten AS ten, coalesce(t.rank, '') AS rank
                        LIMIT 10
                        """,
                        entity_key=ek,
                    ).data()

                    rel_rows = sess.run(
                        f"""
                        MATCH (n:ThucTheCayTrong|KhaiNiemMien)-[r]->(m:ThucTheCayTrong|KhaiNiemMien)
                        WHERE coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) = $entity_key
                          AND NOT type(r) IN $internal_rels
                          AND {_REL_SAFE_FILTER}
                          AND NOT coalesce(m.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                        WITH n, r, m
                        ORDER BY type(r) ASC, coalesce(m.crop_key, m.variety_key, m.concept_key, m.key, m.taxon_key) ASC
                        RETURN coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS src_key,
                               n.ten AS src_name,
                               labels(n) AS src_labels,
                               type(r) AS rel_type,
                               coalesce(m.crop_key, m.variety_key, m.concept_key, m.key, m.taxon_key) AS dst_key,
                               m.ten AS dst_name,
                               labels(m) AS dst_labels
                        LIMIT 500
                        UNION
                        MATCH (m:ThucTheCayTrong|KhaiNiemMien)-[r]->(n:ThucTheCayTrong|KhaiNiemMien)
                        WHERE coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) = $entity_key
                          AND NOT type(r) IN $internal_rels
                          AND {_REL_SAFE_FILTER}
                          AND NOT coalesce(m.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                        WITH m, r, n
                        ORDER BY type(r) ASC, coalesce(m.crop_key, m.variety_key, m.concept_key, m.key, m.taxon_key) ASC
                        RETURN coalesce(m.crop_key, m.variety_key, m.concept_key, m.key, m.taxon_key) AS src_key,
                               m.ten AS src_name,
                               labels(m) AS src_labels,
                               type(r) AS rel_type,
                               coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS dst_key,
                               n.ten AS dst_name,
                               labels(n) AS dst_labels
                        LIMIT 500
                        """,
                        entity_key=ek,
                        internal_rels=sorted(_INTERNAL_REL_TYPES),
                    ).data()

                    obs_rows = sess.run(
                        f"""
                        MATCH (n)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                        WHERE coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) = $entity_key
                          AND coalesce(q.ocr_temp_suspect, false) = false
                              AND coalesce(q.unit_anomaly, false) = false
                          AND coalesce(q.source_quarantined, false) = false
                        OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                        WHERE {_DOC_SAFE_FILTER}
                          AND {_UNIT_SAFE_FILTER}
                        RETURN q.fact_id AS fact_id, 'QuanSatTinhTrang' AS fact_type,
                               n.ten AS subject_name, t.ten AS trait_name,
                               q.raw_value AS raw_value, q.unit_raw AS unit_raw,
                               coalesce(q.season, '') AS season,
                               coalesce(q.comparison_type, 'absolute') AS comparison_type,
                               coalesce(q.trait_family, '') AS trait_family,
                               coalesce(t.scale_json, '') AS scale_json,
                               [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, '')}} END) WHERE ev_i IS NOT NULL] AS evidence
                        LIMIT 200
                        """,
                        entity_key=ek,
                    ).data()

                    pest_rows = sess.run(
                        f"""
                        MATCH (n)-[:CO_HUONG_DAN_DAC_TRI]->(p:HuongDanDacTri)
                        WHERE coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) = $entity_key
                          AND coalesce(p.generic_untargeted, false) = false
                          AND coalesce(p.source_quarantined, false) = false
                        OPTIONAL MATCH (p)-[:DAC_TRI_CHO]->(sb:SauBenh)
                        OPTIONAL MATCH (p)-[:SU_DUNG_VAT_TU]->(m:SanPhamVatTu|HoatChatDuongChat)
                        OPTIONAL MATCH (p)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                        WHERE {_DOC_SAFE_FILTER}
                          AND {_UNIT_SAFE_FILTER}
                        RETURN p.fact_id AS fact_id, 'HuongDanDacTri' AS fact_type,
                               n.ten AS subject_name,
                               collect(DISTINCT sb.ten) AS target_pests,
                               collect(DISTINCT m.ten) AS materials,
                               coalesce(p.dosage_text, '') AS dosage_text,
                               coalesce(p.timing_text, '') AS timing_text,
                               coalesce(p.regulatory_status, 'standard') AS regulatory_status,
                               coalesce(p.banned_materials, []) AS banned_materials,
                               [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, '')}} END) WHERE ev_i IS NOT NULL] AS evidence
                        LIMIT 100
                        """,
                        entity_key=ek,
                    ).data()

                    step_rows = sess.run(
                        f"""
                        MATCH (n)-[:CO_BUOC_CANH_TAC]->(s:BuocCanhTac)
                        WHERE coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) = $entity_key
                          AND coalesce(s.ocr_temp_suspect, false) = false
                          AND coalesce(s.source_quarantined, false) = false
                        OPTIONAL MATCH (s)-[:TRANH_VAT_TU]->(am:SanPhamVatTu|HoatChatDuongChat)
                        OPTIONAL MATCH (s)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                        WHERE {_DOC_SAFE_FILTER}
                          AND {_UNIT_SAFE_FILTER}
                        RETURN s.fact_id AS fact_id, 'BuocCanhTac' AS fact_type,
                               n.ten AS subject_name,
                               coalesce(s.summary, '') AS summary,
                               collect(DISTINCT am.ten) AS avoid_materials,
                               coalesce(s.regulatory_status, 'standard') AS regulatory_status,
                               coalesce(s.banned_materials, []) AS banned_materials,
                               [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, '')}} END) WHERE ev_i IS NOT NULL] AS evidence
                        LIMIT 100
                        """,
                        entity_key=ek,
                    ).data()

                    doc_rows = sess.run(
                        f"""
                        MATCH (n)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                        WHERE coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) = $entity_key
                          AND {_DOC_SAFE_FILTER}
                          AND {_UNIT_SAFE_FILTER}
                        RETURN u.unit_id AS unit_id,
                               doc.page_id AS page_id,
                               doc.title AS page_title,
                               coalesce(u.heading_path, u.section_path, '') AS section_path,
                               u.clean_text AS clean_text
                        ORDER BY coalesce(u.order_index, 0) ASC
                        LIMIT 6
                        """,
                        entity_key=ek,
                    ).data()
            except _NEO4J_SAFE_ERRORS as exc:
                logger.warning("Neo4j session failed in get_entity_detail(%s): %s", ek, exc)
                return None

            facts_all = [*obs_rows, *pest_rows, *step_rows]
        facts_formatted: list[dict[str, Any]] = []
        for f in facts_all:
            if not f.get("fact_id"):
                continue
            f_copy = dict(f)
            sm_raw = str(f_copy.get("scale_json") or "").strip()
            if sm_raw and not isinstance(f_copy.get("scale_meta"), dict):
                try:
                    parsed_sm = json.loads(sm_raw)
                    if isinstance(parsed_sm, dict):
                        f_copy["scale_meta"] = parsed_sm
                except (json.JSONDecodeError, ValueError):
                    pass
            facts_formatted.append({**f_copy, "formatted": format_fact_summary(f_copy)})
        excerpts = self.enrich_source_excerpts(
            citations=[],
            facts=facts_all,
            text_units=doc_rows,
            max_excerpts=8,
        )
        labels_list = [
            lbl for lbl in (node_row.get("labels") or [])
            if lbl not in {"ThucTheCayTrong", "KhaiNiemMien"}
        ]
        ent_ten = str(node_row.get("ten") or node_row["entity_key"])
        ent_wiki_url = ""
        cat = self.get_wiki_page_catalog()
        ded_hit = (cat.get("dedicated_by_key") or {}).get(str(node_row["entity_key"]))
        if ded_hit:
            d_pid, d_title = ded_hit
            ent_wiki_url = build_wikicrop_url(d_title, page_id=d_pid)
        elif node_row.get("has_dedicated_page") or node_row.get("dedicated_page_id"):
            raw_dpid = node_row.get("dedicated_page_id")
            d_title_fb = ""
            if isinstance(raw_dpid, int) or (isinstance(raw_dpid, str) and raw_dpid.strip().isdigit()):
                d_title_fb = str((cat.get("page_title_by_id") or {}).get(int(raw_dpid)) or "")
            ent_wiki_url = build_wikicrop_url(d_title_fb or (ent_ten if not raw_dpid else ""), page_id=raw_dpid)
        if not ent_wiki_url:
            ent_ten_n = norm_vi_key(ent_ten)
            title_hit = (cat.get("page_by_norm_title") or {}).get(ent_ten_n)
            if title_hit:
                ent_wiki_url = build_wikicrop_url(title_hit[1], page_id=title_hit[0])
        if not ent_wiki_url:
            ent_ten_n = norm_vi_key(ent_ten)
            for ex_e in excerpts:
                if norm_vi_key(str(ex_e.get("page_title") or "")) == ent_ten_n and ex_e.get("wiki_page_url"):
                    ent_wiki_url = str(ex_e["wiki_page_url"])
                    break
        return {
            "entity": {
                "entity_key": node_row["entity_key"],
                "label": labels_list[0] if labels_list else ((node_row.get("labels") or ["ThucThe"])[0]),
                "labels": node_row.get("labels") or [],
                "ten": ent_ten,
                "cach_goi": list(node_row.get("cach_goi") or []),
                "mo_ta": str(node_row.get("mo_ta") or ""),
                "has_dedicated_page": bool(node_row.get("has_dedicated_page", False)),
                "dedicated_page_id": node_row.get("dedicated_page_id"),
                "wiki_url": ent_wiki_url,
            },
            "taxonomy": [t for t in tax_rows if t.get("taxon_key")],
            "relationships": rel_rows,
            "facts": facts_formatted,
            "source_excerpts": excerpts,
        }

    def _local_crop_varieties_index(self) -> tuple[dict[str, set[str]], dict[str, str]]:
        """Return (crop_key -> variety_keys, plant_key -> parent_crop_key) over 1..3 BAO_GOM hops."""
        emap = self._local_entity_map()
        rels = self._local_rels()
        bao_children: dict[str, list[str]] = {}
        direct_crop_owners: dict[str, set[str]] = {}
        for r in rels:
            if r.get("rel_type") != "BAO_GOM":
                continue
            sk = str(r.get("src_key") or "").strip()
            dk = str(r.get("dst_key") or "").strip()
            if not sk or not dk:
                continue
            bao_children.setdefault(sk, []).append(dk)
            if "CayTrong" in self._local_entity_labels(emap.get(sk, {})):
                direct_crop_owners.setdefault(dk, set()).add(sk)

        crop_to_vars: dict[str, set[str]] = {}
        plant_to_crop: dict[str, str] = {}
        for ck, cent in emap.items():
            if "CayTrong" not in self._local_entity_labels(cent):
                continue
            vars_for_c: set[str] = set()
            frontier = [ck]
            visited = {ck}
            for _depth in range(3):
                next_frontier: list[str] = []
                for node_k in frontier:
                    for ch_k in bao_children.get(node_k, ()):
                        if ch_k in visited:
                            continue
                        visited.add(ch_k)
                        ch_lbls = self._local_entity_labels(emap.get(ch_k, {}))
                        if "GiongCay" in ch_lbls:
                            owners = direct_crop_owners.get(ch_k, set())
                            if not any(oc != ck for oc in owners):
                                vars_for_c.add(ch_k)
                                plant_to_crop.setdefault(ch_k, ck)
                        elif "PhanNhomGiong" in ch_lbls:
                            plant_to_crop.setdefault(ch_k, ck)
                        next_frontier.append(ch_k)
                frontier = next_frontier
                if not frontier:
                    break
            crop_to_vars[ck] = vars_for_c
        return crop_to_vars, plant_to_crop

    def get_crop_groups_overview(self, *, limit: int | None = None) -> list[dict[str, Any]]:
        """Tổng hợp toàn bộ các nhóm cây trồng chính (:NhomCay) kèm số cây trồng, giống và đầy đủ tên cây."""
        if self.driver is None and self.local_index is None:
            return []
        cap = 200 if (limit is None or int(limit) <= 0) else max(1, min(int(limit), 200))
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            rels = self._local_rels()
            crop_to_vars, _ = self._local_crop_varieties_index()
            rows = []
            for gk, gent in emap.items():
                if "NhomCay" not in self._local_entity_labels(gent):
                    continue
                crops_here: list[tuple[str, str]] = []
                vars_uniq: set[str] = set()
                for r in rels:
                    if r.get("rel_type") != "BAO_GOM" or str(r.get("src_key") or "").strip() != gk:
                        continue
                    dk = str(r.get("dst_key") or "").strip()
                    dent = emap.get(dk, {})
                    dlbls = self._local_entity_labels(dent)
                    if "CayTrong" in dlbls:
                        crops_here.append((dk, str(dent.get("ten") or dk).strip()))
                        vars_uniq.update(crop_to_vars.get(dk, set()))
                    elif "GiongCay" in dlbls:
                        vars_uniq.add(dk)
                rows.append({
                    "key": gk,
                    "ten": str(gent.get("ten") or gk).strip(),
                    "crop_count": len({ck for ck, _ in crops_here}),
                    "variety_count": len(vars_uniq),
                    "sample_crops": [cn for _, cn in crops_here],
                    "sample_crop_nodes": [{"key": ck, "ten": cn} for ck, cn in crops_here],
                })
        else:
            try:
                with self.driver.session(database=self.database) as sess:
                    rows = sess.run(
                        """
                        MATCH (g:NhomCay)
                        OPTIONAL MATCH (g)-[:BAO_GOM]->(c:CayTrong)
                        OPTIONAL MATCH (c)-[:BAO_GOM*1..3]->(v_sub:GiongCay)
                        WHERE NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v_sub) WHERE oc <> c }
                        OPTIONAL MATCH (g)-[:BAO_GOM]->(v_dir:GiongCay)
                        WITH g, collect(DISTINCT c) AS crops, collect(DISTINCT v_sub) + collect(DISTINCT v_dir) AS vars_all
                        UNWIND CASE WHEN size(vars_all) = 0 THEN [null] ELSE vars_all END AS v
                        WITH g, crops, collect(DISTINCT v) AS vars_uniq
                        RETURN g.key AS key,
                               g.ten AS ten,
                               size(crops) AS crop_count,
                               size([x IN vars_uniq WHERE x IS NOT NULL]) AS variety_count,
                               [c IN crops | c.ten] AS sample_crops,
                               [c IN crops | {key: coalesce(c.crop_key, c.key, ''), ten: c.ten}] AS sample_crop_nodes
                        ORDER BY variety_count DESC, crop_count DESC, g.ten ASC
                        LIMIT $raw_limit
                        """,
                        raw_limit=max(cap * 2, 100),
                    ).data()
            except _NEO4J_SAFE_ERRORS:
                return []

        deduped: dict[str, dict[str, Any]] = {}
        for r in rows:
            ten = str(r.get("ten") or "").strip()
            if not ten:
                continue
            nk = norm_vi_key(ten)
            crop_cnt = int(r.get("crop_count") or 0)
            var_cnt = int(r.get("variety_count") or 0)
            raw_samples = [str(s).strip() for s in (r.get("sample_crops") or []) if str(s or "").strip()]
            samples: list[str] = []
            seen_s: set[str] = set()
            for s in raw_samples:
                sn = norm_vi_key(s)
                if sn not in seen_s:
                    seen_s.add(sn)
                    samples.append(s)
            sample_nodes: list[dict[str, str]] = []
            seen_nodes: set[tuple[str, str]] = set()
            for nd in (r.get("sample_crop_nodes") or []):
                if not isinstance(nd, dict):
                    continue
                nd_key = str(nd.get("key") or "").strip()
                nd_ten = str(nd.get("ten") or "").strip()
                if not nd_ten:
                    continue
                nd_sig = (nd_key, nd_ten)
                if nd_sig in seen_nodes:
                    continue
                seen_nodes.add(nd_sig)
                sample_nodes.append({"key": nd_key, "ten": nd_ten})
            item = {
                "key": str(r.get("key") or ""),
                "ten": ten,
                "crop_count": crop_cnt,
                "variety_count": var_cnt,
                "sample_crops": samples,
                "sample_crop_nodes": sample_nodes,
            }
            prev = deduped.get(nk)
            if prev is None or (var_cnt * 100 + crop_cnt) > (prev["variety_count"] * 100 + prev["crop_count"]):
                deduped[nk] = item

        all_items = list(deduped.values())
        non_empty = [it for it in all_items if it["crop_count"] > 0 or it["variety_count"] > 0]
        selected = non_empty or all_items
        selected.sort(key=lambda it: (-it["variety_count"], -it["crop_count"], it["ten"]))
        return selected[:cap]

    def find_query_entities(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """Tìm động các thực thể cây/giống/sâu bệnh/hoạt chất được nêu trực tiếp trong câu hỏi."""
        if self.driver is None and self.local_index is None:
            return []
        qn = norm_vi_key(query or "")
        if not qn:
            return []
        q_masked = mask_vi_compound_homonyms(qn)
        q_surf_norm = normalize_entity_surface(query or "")
        q_fold_toks = set(re.findall(r"[^\W_]+", fold_text(query or ""), re.UNICODE)) | set(
            re.findall(r"[^\W_]+", q_surf_norm, re.UNICODE)
        )
        stop_surfaces = {
            "cây", "giống", "cây trồng", "nhóm cây", "sâu bệnh", "bệnh hại", "sâu hại",
            "bệnh", "sâu", "nấm", "vi rút", "virus", "bệnh cây", "bệnh cây trồng",
            "thường gặp", "phổ biến", "sâu bệnh thường gặp",
            "thuốc", "thuốc bvtv", "thuốc bảo vệ thực vật", "phân", "phân bón", "nước", "hoạt chất",
            "dưỡng chất", "vật tư", "nấm bệnh", "chất lượng", "năng suất", "thời gian",
            "biện pháp sinh học", "biện pháp hóa học", "biện pháp canh tác",
            "côn trùng", "hoá chất", "hóa chất",
        }
        uni_stops = {
            "hãy", "của", "và", "trong", "với", "những", "như", "thế", "nào", "có", "được",
            "không", "là", "cho", "tôi", "biết", "giữa", "cần", "nên", "trên", "tại", "theo",
            "về", "để", "khi", "các", "loại", "một", "số", "nhiều", "hơn", "nhất", "hiện",
            "nay", "thì", "mà", "hoặc", "hay", "bằng", "từ", "đến", "vào", "ra", "sao", "gì",
        }
        allowed_labels = {
            "CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh",
            "HoatChatDuongChat", "SanPhamVatTu", "PhanLoaiSinhHoc", "NhomCay",
            "DiaDanh", "TacGiaDonVi",
        }
        # Giữ cả token 1 ký tự (vd chữ số '9' trong 'Nàng Hoa 9') và tạo n-gram từ dài xuống ngắn (10 -> 1)
        # để bao phủ đầy đủ tên viện/trung tâm chọn tạo & địa danh nhiều tiếng (vd 'Viện Lúa Đồng bằng sông Cửu Long').
        raw_words = [w for w in re.findall(r"[^\W_]+(?:-[^\W_]+)*", q_masked, re.UNICODE) if len(w) >= 1]
        cand_terms: list[str] = []
        seen_cands: set[str] = set()
        for span_len in range(min(10, len(raw_words)), 0, -1):
            for idx in range(len(raw_words) - span_len + 1):
                chunk = raw_words[idx : idx + span_len]
                if span_len == 1:
                    w = chunk[0]
                    if len(w) < 2 or w in uni_stops or w in stop_surfaces:
                        continue
                term = " ".join(chunk)
                if term in stop_surfaces or term in seen_cands:
                    continue
                seen_cands.add(term)
                cand_terms.append(term)
                if any(ch.isdigit() for ch in term):
                    term_fold = fold_code_tokens_d_stroke(term)
                    if term_fold != term and term_fold not in seen_cands:
                        seen_cands.add(term_fold)
                        cand_terms.append(term_fold)
                    m_code_sp = re.fullmatch(r"([a-z]+)(\d+[a-z0-9]*)", term_fold)
                    if m_code_sp:
                        term_sp = f"{m_code_sp.group(1)} {m_code_sp.group(2)}"
                        if term_sp not in seen_cands:
                            seen_cands.add(term_sp)
                            cand_terms.append(term_sp)
                    m_code_joined = re.fullmatch(r"([a-z]+)\s+(\d+[a-z0-9]*)", term_fold)
                    if m_code_joined:
                        term_jn = f"{m_code_joined.group(1)}{m_code_joined.group(2)}"
                        if term_jn not in seen_cands:
                            seen_cands.add(term_jn)
                            cand_terms.append(term_jn)
                    m_code_hyph = re.fullmatch(r"([a-z]+)-(\d+[a-z0-9]*)", term_fold)
                    if m_code_hyph:
                        term_hy = f"{m_code_hyph.group(1)}{m_code_hyph.group(2)}"
                        if term_hy not in seen_cands:
                            seen_cands.add(term_hy)
                            cand_terms.append(term_hy)
        for _jc in extract_joined_code_tokens(qn):
            if _jc not in seen_cands:
                seen_cands.add(_jc)
                cand_terms.append(_jc)
        # F-05/F-06: Formulation-preserving product core candidates (e.g. "Prevathon 5SC" -> match "DuPontTM Prevathon® 5SC")
        _form_code_re = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:sc|wg|wp|wsg|sl|ec|ew|gr|sp|nd|df|cs|wdg|btn|br|fs)\b", re.IGNORECASE)
        prod_core_terms = [
            re.sub(r"[®™©]", "", t).strip()
            for t in cand_terms
            if _form_code_re.search(t) and len(t.split()) >= 2
        ]
        # Strip trailing brand suffix like "DuPontTM" -> "dupont"
        for t in list(prod_core_terms):
            t_clean = re.sub(r"(?<=[a-z])tm\b", "", t, flags=re.IGNORECASE).strip()
            if t_clean and t_clean not in prod_core_terms:
                prod_core_terms.append(t_clean)

        if self.driver is None and self.local_index is not None:
            candidates = []
            for ent in self._local_entities():
                if not _is_local_rel_and_unit_safe(ent):
                    continue
                ek = str(
                    ent.get("entity_key")
                    or ent.get("key")
                    or ent.get("crop_key")
                    or ent.get("variety_key")
                    or ent.get("concept_key")
                    or ent.get("taxon_key")
                    or ""
                ).strip()
                if not ek or ek in {"taxon:plantae", "phanloaisinhhoc:plantae"}:
                    continue
                raw_nhan = ent.get("nhan") or ent.get("labels") or []
                if isinstance(raw_nhan, str):
                    raw_nhan = [raw_nhan]
                sub_lbl = str(ent.get("sub_label") or ent.get("label") or "").strip()
                labels = [str(l) for l in raw_nhan if str(l) not in {"ThucTheCayTrong", "KhaiNiemMien"} and str(l)]
                if sub_lbl and sub_lbl not in labels:
                    labels.insert(0, sub_lbl)
                lbl = sub_lbl or (labels[0] if labels else "ThucThe")
                if lbl not in allowed_labels:
                    continue
                ten_val = str(ent.get("ten") or ent.get("ten_chinh") or ent.get("name") or ek)
                dedup_aliases: list[str] = []
                for raw_a in [*(ent.get("cach_goi") or []), *(ent.get("aliases") or [])]:
                    sa = str(raw_a or "").strip()
                    if sa and sa not in dedup_aliases:
                        dedup_aliases.append(sa)
                if not any(
                    set(re.findall(r"[^\W_]+", normalize_entity_surface(sf), re.UNICODE)) & q_fold_toks
                    for sf in (ten_val, *dedup_aliases)
                    if sf
                ):
                    continue
                raw_has_ded = ent.get("has_dedicated_page")
                raw_fact_cnt = ent.get("fact_count")
                raw_deg_cnt = ent.get("degree")
                cov_raw = str(ent.get("coverage_status") or "").strip()
                has_any_cov_meta = (
                    cov_raw in {"full", "mention_only", "stub_empty"}
                    or raw_has_ded is not None
                    or raw_fact_cnt is not None
                    or raw_deg_cnt is not None
                )
                if has_any_cov_meta:
                    has_ded: bool | None = bool(raw_has_ded) if raw_has_ded is not None else False
                    fact_cnt: int | None = int(raw_fact_cnt or 0)
                    deg_cnt: int | None = int(raw_deg_cnt or 0)
                    cov_status = (
                        cov_raw
                        if cov_raw in {"full", "mention_only", "stub_empty"}
                        else classify_coverage_status(
                            has_dedicated_page=bool(has_ded),
                            fact_count=fact_cnt,
                            degree=deg_cnt,
                        )
                    )
                else:
                    has_ded = None
                    fact_cnt = None
                    deg_cnt = None
                    cov_status = ""
                candidates.append({
                    "entity_key": ek,
                    "label": lbl,
                    "labels": list(raw_nhan) if raw_nhan else [lbl],
                    "ten": ten_val,
                    "cach_goi": dedup_aliases[:12],
                    "mo_ta": str(ent.get("mo_ta") or ""),
                    "has_dedicated_page": has_ded,
                    "dedicated_page_id": ent.get("dedicated_page_id"),
                    "dedicated_page_type": str(ent.get("dedicated_page_type") or ""),
                    "fact_count": fact_cnt,
                    "degree": deg_cnt,
                    "coverage_status": cov_status,
                    "score": float(ent.get("match_score") or 10.0),
                })
        else:
            rows_by_key: dict[str, dict[str, Any]] = {}
            ft_q = _escape_lucene(re.sub(r"\s+", " ", query).strip())
            try:
                with self.driver.session(database=self.database) as sess:
                    if ft_q:
                        try:
                            ft_rows = sess.run(
                                """
                                MATCH (n)
                                SEARCH n IN (FULLTEXT INDEX wikicrop_vietnamese_ft FOR $search_text LIMIT $limit)
                                SCORE AS score
                                WHERE (n:CayTrong OR n:GiongCay OR n:PhanNhomGiong OR n:SauBenh OR n:HoatChatDuongChat OR n:SanPhamVatTu OR n:PhanLoaiSinhHoc OR n:NhomCay OR n:DiaDanh OR n:TacGiaDonVi)
                                  AND NOT coalesce(n.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                                RETURN labels(n) AS nhan,
                                       coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS entity_key,
                                       n.ten AS ten_chinh,
                                       coalesce(n.cach_goi, []) + coalesce(n.aliases, []) AS cach_goi,
                                       coalesce(n.mo_ta, '') AS mo_ta,
                                       n.has_dedicated_page AS has_dedicated_page,
                                       n.dedicated_page_id AS dedicated_page_id,
                                       coalesce(n.dedicated_page_type, '') AS dedicated_page_type,
                                       n.fact_count AS fact_count,
                                       n.degree AS degree,
                                       n.coverage_status AS coverage_status,
                                       score AS match_score
                                ORDER BY match_score DESC
                                LIMIT $limit
                                """,
                                search_text=ft_q,
                                limit=36,
                            ).data()
                            for r in ft_rows:
                                ek = str(r.get("entity_key") or "").strip()
                                if ek and ek not in rows_by_key:
                                    rows_by_key[ek] = r
                        except _NEO4J_SAFE_ERRORS:
                            pass

                    if cand_terms:
                        try:
                            exact_rows = sess.run(
                                """
                                MATCH (n)
                                WHERE (n:CayTrong OR n:GiongCay OR n:PhanNhomGiong OR n:SauBenh OR n:HoatChatDuongChat OR n:SanPhamVatTu OR n:PhanLoaiSinhHoc OR n:NhomCay OR n:DiaDanh OR n:TacGiaDonVi)
                                  AND NOT coalesce(n.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                                  AND (
                                    toLower(coalesce(n.ten, '')) IN $terms
                                    OR any(a IN (coalesce(n.cach_goi, []) + coalesce(n.aliases, [])) WHERE toLower(a) IN $terms)
                                    OR replace(toLower(coalesce(n.ten, '')), ' ', '') IN $compact_terms
                                    OR any(a IN (coalesce(n.cach_goi, []) + coalesce(n.aliases, []))
                                           WHERE replace(toLower(a), ' ', '') IN $compact_terms)
                                  )
                                RETURN labels(n) AS nhan,
                                       coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS entity_key,
                                       n.ten AS ten_chinh,
                                       coalesce(n.cach_goi, []) + coalesce(n.aliases, []) AS cach_goi,
                                       coalesce(n.mo_ta, '') AS mo_ta,
                                       n.has_dedicated_page AS has_dedicated_page,
                                       n.dedicated_page_id AS dedicated_page_id,
                                       coalesce(n.dedicated_page_type, '') AS dedicated_page_type,
                                       n.fact_count AS fact_count,
                                       n.degree AS degree,
                                       n.coverage_status AS coverage_status,
                                       10.0 AS match_score
                                ORDER BY coalesce(n.has_dedicated_page, false) DESC,
                                         coalesce(n.fact_count, 0) DESC,
                                         size(coalesce(n.ten, '')) DESC,
                                         coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) ASC
                                LIMIT 36
                                """,
                                terms=cand_terms[:240],
                                compact_terms=[re.sub(r"\s+", "", t) for t in cand_terms[:240]],
                            ).data()
                            for r in exact_rows:
                                ek = str(r.get("entity_key") or "").strip()
                                if ek and ek not in rows_by_key:
                                    rows_by_key[ek] = r
                        except _NEO4J_SAFE_ERRORS:
                            pass
                    if prod_core_terms:
                        try:
                            # Strip trademark glyphs ®/™/© before matching formulation-bearing product names (F-05/F-06)
                            prod_rows = sess.run(
                                """
                                MATCH (n:SanPhamVatTu)
                                WITH n, replace(replace(replace(toLower(coalesce(n.ten, '')), '®', ''), '™', ''), '©', '') AS clean_ten
                                WHERE any(pt IN $pterms WHERE clean_ten CONTAINS pt)
                                RETURN labels(n) AS nhan,
                                       coalesce(n.concept_key, n.key) AS entity_key,
                                       n.ten AS ten_chinh,
                                       coalesce(n.cach_goi, []) + coalesce(n.aliases, []) AS cach_goi,
                                       coalesce(n.mo_ta, '') AS mo_ta,
                                       n.has_dedicated_page AS has_dedicated_page,
                                       n.dedicated_page_id AS dedicated_page_id,
                                       coalesce(n.dedicated_page_type, '') AS dedicated_page_type,
                                       n.fact_count AS fact_count,
                                       n.degree AS degree,
                                       n.coverage_status AS coverage_status,
                                       9.5 AS match_score
                                LIMIT 12
                                """,
                                pterms=prod_core_terms[:16],
                            ).data()
                            for r in prod_rows:
                                ek = str(r.get("entity_key") or "").strip()
                                if ek and ek not in rows_by_key:
                                    rows_by_key[ek] = r
                        except _NEO4J_SAFE_ERRORS:
                            pass
            except _NEO4J_SAFE_ERRORS:
                rows_by_key = {}

            if not rows_by_key:
                candidates = self.search_entities(query, limit=max(limit * 4, 24))
            else:
                candidates = []
                for ek, r in rows_by_key.items():
                    labels = [lbl for lbl in (r.get("nhan") or []) if lbl not in {"ThucTheCayTrong", "KhaiNiemMien"}]
                    dedup_aliases = []
                    for raw_a in r.get("cach_goi") or []:
                        sa = str(raw_a or "").strip()
                        if sa and sa not in dedup_aliases:
                            dedup_aliases.append(sa)
                    raw_has_ded = r.get("has_dedicated_page")
                    raw_fact_cnt = r.get("fact_count")
                    raw_deg_cnt = r.get("degree")
                    cov_raw = str(r.get("coverage_status") or "").strip()
                    has_any_cov_meta = (
                        cov_raw in {"full", "mention_only", "stub_empty"}
                        or raw_has_ded is not None
                        or raw_fact_cnt is not None
                        or raw_deg_cnt is not None
                    )
                    if has_any_cov_meta:
                        has_ded = bool(raw_has_ded) if raw_has_ded is not None else False
                        fact_cnt = int(raw_fact_cnt or 0)
                        deg_cnt = int(raw_deg_cnt or 0)
                        cov_status = (
                            cov_raw
                            if cov_raw in {"full", "mention_only", "stub_empty"}
                            else classify_coverage_status(
                                has_dedicated_page=bool(has_ded),
                                fact_count=fact_cnt,
                                degree=deg_cnt,
                            )
                        )
                    else:
                        has_ded = None
                        fact_cnt = None
                        deg_cnt = None
                        cov_status = ""
                    candidates.append({
                        "entity_key": ek,
                        "label": labels[0] if labels else ((r.get("nhan") or ["ThucThe"])[0]),
                        "labels": r.get("nhan") or [],
                        "ten": str(r.get("ten_chinh") or ek),
                        "cach_goi": dedup_aliases[:12],
                        "mo_ta": str(r.get("mo_ta") or ""),
                        "has_dedicated_page": has_ded,
                        "dedicated_page_id": r.get("dedicated_page_id"),
                        "dedicated_page_type": str(r.get("dedicated_page_type") or ""),
                        "fact_count": fact_cnt,
                        "degree": deg_cnt,
                        "coverage_status": cov_status,
                        "score": float(r.get("match_score") or 0.0),
                    })

        matched: list[tuple[int, int, float, int, int, dict[str, Any]]] = []
        seen_keys: set[str] = set()
        for item in candidates:
            ek = str(item.get("entity_key") or "").strip()
            lbl = str(item.get("label") or "")
            if not ek or ek in seen_keys or lbl not in allowed_labels:
                continue
            ten_raw = str(item.get("ten") or "")
            surfaces = [ten_raw, *(str(a) for a in (item.get("cach_goi") or []))]
            best_len = 0
            best_span: tuple[int, int] | None = None
            for idx_s, raw_s in enumerate(surfaces):
                # Ignore trademark markers in both names and query surfaces,
                # so user-facing product names can link to branded catalog names.
                raw_s_clean = re.sub(r"(?i)(?:®|™|©|\bTM\b)", "", raw_s)
                sn = norm_vi_key(raw_s_clean)
                if len(sn) < 2 or sn in stop_surfaces:
                    continue
                is_alias = idx_s > 0
                if is_alias and len(sn.split()) == 1 and sn in GENERIC_SINGLE_WORD_ALIAS_NOISE:
                    continue
                if _CASE_SENSITIVE_ABBREV_RE.fullmatch(raw_s.strip()) and not re.search(
                    rf"(?<![A-Za-z0-9_]){re.escape(raw_s.strip())}(?![A-Za-z0-9_])", query or ""
                ):
                    continue
                # Công thức/ký hiệu hóa chất ngắn (vd CaO, FeO, MgO, NaOH, KCl, P2O5, CO2) bắt buộc khớp phân biệt hoa-thường
                # để không bao giờ để chữ "cao" trong "năng suất cao nhất" khớp thành hoạt chất CaO!
                is_chem_symbol = bool(
                    lbl in {"HoatChatDuongChat", "SanPhamVatTu"}
                    and len(raw_s.strip()) <= 6
                    and " " not in raw_s.strip()
                    and re.fullmatch(r"[A-Za-z0-9]+", raw_s.strip())
                    and sum(1 for ch in raw_s.strip() if ch.isupper()) >= 2
                )
                if is_chem_symbol and not re.search(rf"(?<![A-Za-z0-9_]){re.escape(raw_s.strip())}(?![A-Za-z0-9_])", query or ""):
                    continue
                hay = q_masked if len(sn.split()) == 1 else qn
                m_obj = None
                if lbl == "PhanNhomGiong":
                    for cand_m in re.finditer(rf"(?<!\w){re.escape(sn)}(?!\w)", hay):
                        if not is_span_inside_pest_phrase(qn, cand_m.start(), cand_m.end()):
                            m_obj = cand_m
                            break
                else:
                    m_obj = re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", hay)
                m_span_override: tuple[int, int] | None = None
                if not m_obj and (any(ch.isdigit() for ch in sn) or any(ch.isdigit() for ch in hay)):
                    sn_fold = fold_code_tokens_d_stroke(sn)
                    hay_fold = fold_code_tokens_d_stroke(hay)
                    if sn_fold != sn or hay_fold != hay:
                        if lbl == "PhanNhomGiong":
                            for cand_m in re.finditer(rf"(?<!\w){re.escape(sn_fold)}(?!\w)", hay_fold):
                                if not is_span_inside_pest_phrase(qn, cand_m.start(), cand_m.end()):
                                    m_obj = cand_m
                                    break
                        else:
                            m_obj = re.search(rf"(?<!\w){re.escape(sn_fold)}(?!\w)", hay_fold)
                    if not m_obj and any(ch.isdigit() for ch in sn):
                        mf_span = match_flexible_alnum_code(sn, hay)
                        if mf_span is not None:
                            if lbl == "PhanNhomGiong" and is_span_inside_pest_phrase(qn, mf_span[0], mf_span[1]):
                                mf_span = None
                            else:
                                m_obj = re.match(r".*", "")
                                m_span_override = mf_span
                        else:
                            m_span_override = None
                if not m_obj and m_span_override is None and (len(sn.split()) >= 2 or any(ch.isdigit() for ch in sn)):
                    mu_span = match_unaccented_window(sn, qn)
                    if mu_span is not None:
                        if lbl == "PhanNhomGiong" and is_span_inside_pest_phrase(qn, mu_span[0], mu_span[1]):
                            mu_span = None
                        else:
                            m_span_override = mu_span
                # Fuzzy/code-fold paths may never change numeric identity.
                eff_span: tuple[int, int] | None = m_span_override if m_span_override is not None else (
                    (m_obj.start(), m_obj.end()) if m_obj is not None else None
                )
                if eff_span is not None and any(ch.isdigit() for ch in sn):
                    q_digits = "".join(re.findall(r"\d", hay[eff_span[0]:eff_span[1]]))
                    s_digits = "".join(re.findall(r"\d", sn))
                    if q_digits != s_digits:
                        eff_span = None
                if eff_span is not None and len(sn) > best_len:
                    best_len = len(sn)
                    best_span = eff_span
            if best_len > 0 and best_span is not None:
                seen_keys.add(ek)
                # Ưu tiên GiongCay/CayTrong trước DiaDanh/TacGiaDonVi/PhanLoaiSinhHoc/SauBenh/SanPham và cuối cùng NhomCay
                lbl_prio = (
                    2
                    if lbl in {"GiongCay", "PhanNhomGiong"}
                    else (1 if lbl == "CayTrong" else (-1 if lbl == "NhomCay" else 0))
                )
                # Strip leading Vietnamese classifier ("cây "/"giống "/"tỉnh "/"vùng ") when comparing overlap & length
                # so alias "cây dừa" (core "dừa") never outranks or dodges suppression by "dừa nước".
                s_st, s_en = best_span
                hay_slice = q_masked[s_st:s_en] if len(qn[s_st:s_en].split()) == 1 else qn[s_st:s_en]
                core_st, core_en = s_st, s_en
                m_cls = re.match(r"^(?:cây|giống|tỉnh|vùng|miền|thành phố)\s+", hay_slice)
                if m_cls and (s_en - (s_st + m_cls.end())) >= 2:
                    core_st = s_st + m_cls.end()
                core_len = core_en - core_st
                cov_rank = 1 if (bool(item.get("has_dedicated_page")) or int(item.get("fact_count") or 0) > 0) else 0
                rich_score = float(item.get("fact_count") or 0) * 10.0 + float(item.get("degree") or 0) * 0.1
                enriched = {
                    **item,
                    "_match_span": (s_st, s_en),
                    "_core_span": (core_st, core_en),
                    "_core_len": core_len,
                    "_cov_rank": cov_rank,
                    "_rich_score": rich_score,
                }
                matched.append((core_len, best_len, lbl_prio, float(item.get("score") or 0.0), s_st, enriched))
        matched.sort(
            key=lambda tup: (
                -tup[0],
                -tup[1],
                -tup[2],
                -int(tup[5].get("_cov_rank") or 0),
                -float(tup[5].get("_rich_score") or 0.0),
                -tup[3],
                str(tup[5].get("entity_key") or ""),
            )
        )
        # Longest-Span Non-Overlapping Decoding: drop any shorter candidate whose full OR classifier-stripped
        # core span overlaps (fully OR partially) an already-accepted longer span. Eliminates cross-phrase
        # boundary collisions (e.g. "gốc đồng" inside "nguồn gốc đồng bằng sông cửu long") with zero whitelists.
        # Exception: mention-only PhanNhomGiong descriptive stubs (e.g. "giống lúa ngắn ngày") and
        # 0-fact SanPhamVatTu stubs (e.g. "lá dứa") do not suppress an enclosed CayTrong/GiongCay.
        kept_items: list[dict[str, Any]] = []
        accepted_spans: list[tuple[int, int, bool, bool]] = []
        for _core_len, _best_len, _lbl_prio, _sc, _st, enriched in matched:
            st, en = enriched["_match_span"]
            cst, cen = enriched["_core_span"]
            e_lbl = str(enriched.get("label") or "")
            _cov_st = str(enriched.get("coverage_status") or "").strip()
            _is_zero_fact_stub = (
                _cov_st in {"mention_only", "stub_empty"}
                or (
                    enriched.get("fact_count") is not None
                    and int(enriched.get("fact_count") or 0) == 0
                    and not bool(enriched.get("has_dedicated_page"))
                )
            )
            _is_one_word_core = len(qn[cst:cen].split()) == 1
            is_stub_non_block = (
                (e_lbl == "PhanNhomGiong" and _cov_st == "mention_only")
                or (
                    e_lbl == "SanPhamVatTu"
                    and not bool(enriched.get("has_dedicated_page"))
                )
                or (e_lbl == "CayTrong" and _is_one_word_core and _is_zero_fact_stub)
            )
            _is_one_word_stub = is_stub_non_block and _is_one_word_core
            if any(
                (not (a_stub and e_lbl in {"CayTrong", "GiongCay"}))
                and ((not (en <= a_st or st >= a_en)) or (not (cen <= a_st or cst >= a_en)))
                for a_st, a_en, a_stub, _a_1w in accepted_spans
            ):
                continue
            accepted_spans.append((st, en, is_stub_non_block, _is_one_word_stub))
            clean_item = {k: v for k, v in enriched.items() if k not in {"_match_span", "_core_span", "_core_len", "_cov_rank", "_rich_score"}}
            kept_items.append(clean_item)
            if len(kept_items) >= max(limit * 2, limit + 8):
                break
        # F-02: Promote canonical GiongCay (fact_count > 0) when a zero-fact stub shadows exact surface (e.g. 'NK66' -> 'NK66 Bt/GT')
        stub_vars = [
            it for it in kept_items
            if str(it.get("label") or "") == "GiongCay"
            and (it.get("fact_count") is not None and int(it.get("fact_count") or 0) == 0)
            and not bool(it.get("has_dedicated_page"))
            and (
                len(str(it.get("ten") or "").strip()) >= 4
                or (len(str(it.get("ten") or "").strip()) >= 3 and any(ch.isdigit() for ch in str(it.get("ten") or "")))
            )
        ]
        if stub_vars and self.driver is not None:
            stub_terms = list(dict.fromkeys(str(it.get("ten") or "").strip().lower() for it in stub_vars))
            try:
                with self.driver.session(database=self.database) as sess:
                    sib_rows = sess.run(
                        """
                        MATCH (n:GiongCay)
                        WHERE coalesce(n.fact_count, 0) > 0
                          AND (
                            any(t IN $stub_terms WHERE toLower(coalesce(n.ten, '')) CONTAINS t)
                            OR any(t IN $stub_terms WHERE any(a IN coalesce(n.cach_goi, []) WHERE toLower(a) CONTAINS t))
                          )
                        RETURN labels(n) AS nhan,
                               coalesce(n.variety_key, n.key) AS entity_key,
                               n.ten AS ten_chinh,
                               coalesce(n.cach_goi, []) + coalesce(n.aliases, []) AS cach_goi,
                               coalesce(n.mo_ta, '') AS mo_ta,
                               n.has_dedicated_page AS has_dedicated_page,
                               n.dedicated_page_id AS dedicated_page_id,
                               coalesce(n.dedicated_page_type, '') AS dedicated_page_type,
                               n.fact_count AS fact_count,
                               n.degree AS degree,
                               n.coverage_status AS coverage_status
                        ORDER BY CASE WHEN n.has_dedicated_page = true THEN 0 ELSE 1 END,
                                 coalesce(n.fact_count, 0) DESC,
                                 size(coalesce(n.ten, '')) ASC
                        LIMIT 20
                        """,
                        stub_terms=stub_terms[:8],
                    ).data()
            except _NEO4J_SAFE_ERRORS:
                sib_rows = []
            if sib_rows:
                repl_map: dict[str, dict[str, Any]] = {}
                for st_t in stub_terms:
                    st_re = re.compile(rf"(?<!\w){re.escape(st_t)}(?!\w)", re.IGNORECASE)
                    for sr in sib_rows:
                        surfs_sr = [str(sr.get("ten_chinh") or ""), *(str(a) for a in (sr.get("cach_goi") or []))]
                        if any(st_re.search(sf) for sf in surfs_sr):
                            sr_ek = str(sr.get("entity_key") or "").strip()
                            if not sr_ek:
                                continue
                            repl_map[st_t] = {
                                "entity_key": sr_ek,
                                "label": "GiongCay",
                                "labels": sr.get("nhan") or ["ThucTheCayTrong", "GiongCay"],
                                "ten": str(sr.get("ten_chinh") or sr_ek),
                                "cach_goi": list(dict.fromkeys(str(a).strip() for a in (sr.get("cach_goi") or []) if str(a or "").strip()))[:12],
                                "mo_ta": str(sr.get("mo_ta") or ""),
                                "has_dedicated_page": bool(sr.get("has_dedicated_page")),
                                "dedicated_page_id": sr.get("dedicated_page_id"),
                                "dedicated_page_type": str(sr.get("dedicated_page_type") or ""),
                                "fact_count": int(sr.get("fact_count") or 0),
                                "degree": int(sr.get("degree") or 0),
                                "coverage_status": str(sr.get("coverage_status") or "full"),
                                "score": 10.0,
                            }
                            break
                if repl_map:
                    final_kept: list[dict[str, Any]] = []
                    seen_final: set[str] = set()
                    for it in kept_items:
                        it_tn = str(it.get("ten") or "").strip().lower()
                        if str(it.get("label") or "") == "GiongCay" and int(it.get("fact_count") or 0) == 0 and not bool(it.get("has_dedicated_page")) and it_tn in repl_map:
                            rep = repl_map[it_tn]
                            if rep["entity_key"] not in seen_final:
                                seen_final.add(rep["entity_key"])
                                final_kept.append(rep)
                            continue
                        it_ek = str(it.get("entity_key") or "")
                        if it_ek not in seen_final:
                            seen_final.add(it_ek)
                            final_kept.append(it)
                    kept_items = final_kept
        # Recover unaccented multi-word/code & typo entities strictly on uncovered spans
        # (exclude 1-word stub spans so e.g. 0-fact 'lan' never blocks fuzzy recovery for 'Khoai lang')
        cov_spans = [(st_a, en_a) for st_a, en_a, _a_stub, a_1w_stub in accepted_spans if not a_1w_stub]
        recovered_fuzzy: list[dict[str, Any]] = []
        if self.local_index is not None and hasattr(self.local_index, "find_fuzzy_entity_candidates"):
            fuzzy_hits = self.local_index.find_fuzzy_entity_candidates(
                query,
                covered_spans=cov_spans,
                allowed_labels=allowed_labels,
                limit=limit,
            )
            recovered_fuzzy.extend(fuzzy_hits)
        elif self.local_index is not None:
            from rapidfuzz import fuzz as _rf_fuzz

            q_tok_matches = [
                (m.group(0), m.start(), m.end())
                for m in re.finditer(r"[^\W_]+", qn, re.UNICODE)
            ]
            q_tok_folds = [(fold_text(t), st_t, en_t) for t, st_t, en_t in q_tok_matches]
            seen_fz: set[str] = {str(x.get("entity_key") or "") for x in kept_items}
            fuzzy_scored: list[tuple[float, int, str, tuple[int, int], dict[str, Any]]] = []
            for ent in self._local_entities():
                if not _is_local_rel_and_unit_safe(ent):
                    continue
                ek = str(
                    ent.get("entity_key")
                    or ent.get("key")
                    or ent.get("crop_key")
                    or ent.get("variety_key")
                    or ent.get("concept_key")
                    or ent.get("taxon_key")
                    or ""
                ).strip()
                if not ek or ek in seen_fz or ek in {"taxon:plantae", "phanloaisinhhoc:plantae"}:
                    continue
                sub_lbl = str(ent.get("sub_label") or ent.get("label") or "").strip()
                raw_nhan = ent.get("nhan") or ent.get("labels") or []
                if isinstance(raw_nhan, str):
                    raw_nhan = [raw_nhan]
                lbl = sub_lbl or next((str(x) for x in raw_nhan if str(x) not in {"ThucTheCayTrong", "KhaiNiemMien"}), "")
                if lbl not in allowed_labels or lbl not in {"CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh"}:
                    continue
                ten_val = str(ent.get("ten") or ent.get("ten_chinh") or ent.get("name") or ek)
                surfs_fz = [ten_val, *(str(a) for a in (ent.get("cach_goi") or []) if str(a or "").strip())]
                best_ratio = 0.0
                best_fz_span: tuple[int, int] | None = None
                for sf in surfs_fz:
                    sf_fold = fold_text(re.sub(r"^(?:cây|giống)\s+", "", norm_vi_key(sf))).strip()
                    sf_words = sf_fold.split()
                    if len(sf_words) < 2 or len(sf_words) > 5 or any(ch.isdigit() for ch in sf_fold):
                        continue
                    w_len = len(sf_words)
                    if len(q_tok_folds) < w_len:
                        continue
                    for idx_q in range(len(q_tok_folds) - w_len + 1):
                        win_st = q_tok_folds[idx_q][1]
                        win_en = q_tok_folds[idx_q + w_len - 1][2]
                        if any(not (win_en <= a_st or win_st >= a_en) for a_st, a_en in cov_spans):
                            continue
                        win_str = " ".join(q_tok_folds[j][0] for j in range(idx_q, idx_q + w_len))
                        ratio = float(_rf_fuzz.ratio(win_str, sf_fold))
                        if ratio >= 88.0 and ratio > best_ratio and all(
                            _rf_fuzz.ratio(q_tok_folds[idx_q + off][0], sf_words[off]) >= 75.0 for off in range(w_len)
                        ):
                            best_ratio = ratio
                            best_fz_span = (win_st, win_en)
                if best_fz_span is not None:
                    seen_fz.add(ek)
                    fc_fz = int(ent.get("fact_count") or 0)
                    has_ded_fz = bool(ent.get("has_dedicated_page"))
                    cov_fz = str(ent.get("coverage_status") or "").strip() or classify_coverage_status(
                        has_dedicated_page=has_ded_fz,
                        fact_count=fc_fz,
                        degree=int(ent.get("degree") or 0),
                    )
                    fuzzy_scored.append((
                        best_ratio,
                        fc_fz,
                        ek,
                        best_fz_span,
                        {
                            "entity_key": ek,
                            "label": lbl,
                            "labels": list(raw_nhan) if raw_nhan else [lbl],
                            "ten": ten_val,
                            "cach_goi": list(dict.fromkeys(str(a).strip() for a in [*(ent.get("cach_goi") or []), *(ent.get("aliases") or [])] if str(a or "").strip()))[:12],
                            "mo_ta": str(ent.get("mo_ta") or ""),
                            "has_dedicated_page": has_ded_fz,
                            "dedicated_page_id": ent.get("dedicated_page_id"),
                            "dedicated_page_type": str(ent.get("dedicated_page_type") or ""),
                            "fact_count": fc_fz,
                            "degree": int(ent.get("degree") or 0),
                            "coverage_status": cov_fz,
                            "score": round(best_ratio / 10.0, 4),
                            "_fz_span": best_fz_span,
                        },
                    ))
            fuzzy_scored.sort(key=lambda tup: (-tup[0], -tup[1], tup[2]))
            recovered_fuzzy.extend(tup[4] for tup in fuzzy_scored[:limit])

        if recovered_fuzzy:
            from rapidfuzz import fuzz as _rf_fuzz_sup

            q_tok_sup = [(fold_text(m.group(0)), m.start(), m.end()) for m in re.finditer(r"[^\W_]+", qn, re.UNICODE)]
            # Drop any accepted 1-word zero-fact stub whose span is overlapped by a richer recovered multi-word entity
            superseded_stub_keys: set[str] = set()
            for fh in recovered_fuzzy:
                fz_sp = fh.get("_fz_span")
                if not fz_sp:
                    fh_fold = re.sub(r"^(?:cay|giong)\s+", "", fold_text(str(fh.get("ten") or ""))).strip()
                    fh_words = fh_fold.split()
                    if len(fh_words) >= 2:
                        fz_sp = match_unaccented_window(norm_vi_key(str(fh.get("ten") or "")), qn)
                    if fz_sp is None and len(fh_words) >= 2 and len(q_tok_sup) >= len(fh_words):
                        w_len = len(fh_words)
                        best_r_sup = 0.0
                        for idx_s in range(len(q_tok_sup) - w_len + 1):
                            win_s = " ".join(q_tok_sup[j][0] for j in range(idx_s, idx_s + w_len))
                            r_sup = float(_rf_fuzz_sup.ratio(win_s, fh_fold))
                            if r_sup >= 88.0 and r_sup > best_r_sup:
                                best_r_sup = r_sup
                                fz_sp = (q_tok_sup[idx_s][1], q_tok_sup[idx_s + w_len - 1][2])
                is_rich_fh = bool(fh.get("has_dedicated_page")) or int(fh.get("fact_count") or 0) > 0
                if not is_rich_fh:
                    continue
                if fz_sp is not None:
                    f_st, f_en = fz_sp
                    for it_k, (a_st, a_en, _a_stub, a_1w_stub) in zip(kept_items, accepted_spans):
                        if a_1w_stub and not (f_en <= a_st or f_st >= a_en):
                            k_ek = str(it_k.get("entity_key") or "")
                            if k_ek:
                                superseded_stub_keys.add(k_ek)
            if superseded_stub_keys:
                kept_items = [it for it in kept_items if str(it.get("entity_key") or "") not in superseded_stub_keys]
            seen_kept = {str(x.get("entity_key") or "") for x in kept_items}
            for fh in recovered_fuzzy:
                clean_fh = {k: v for k, v in fh.items() if k != "_fz_span"}
                fek = str(clean_fh.get("entity_key") or "")
                if fek and fek not in seen_kept:
                    seen_kept.add(fek)
                    kept_items.append(clean_fh)
        elif self.driver is not None:
            from wikicrop_kg.web.answer_formatter import fuzzy_match_entity_in_query

            q_words_cov = [
                (m.group(0), m.start(), m.end())
                for m in re.finditer(r"[^\W_]+", qn, re.UNICODE)
                if len(m.group(0)) >= 4 and m.group(0) not in uni_stops
            ]
            uncov_words = [
                w for w, st_w, en_w in q_words_cov
                if not any(
                    a_st <= st_w and en_w <= a_en
                    for a_st, a_en, _a_stub, a_1w_stub in accepted_spans
                    if not a_1w_stub
                )
            ]
            if uncov_words:
                fz_q = " ".join(f"{_escape_lucene(w)}~1" for w in uncov_words[:6] if _escape_lucene(w))
                if fz_q:
                    try:
                        with self.driver.session(database=self.database) as sess:
                            fz_rows = sess.run(
                                """
                                MATCH (n)
                                SEARCH n IN (FULLTEXT INDEX wikicrop_vietnamese_ft FOR $search_text LIMIT 24)
                                SCORE AS score
                                WHERE (n:CayTrong OR n:GiongCay OR n:PhanNhomGiong OR n:SauBenh OR n:HoatChatDuongChat OR n:SanPhamVatTu OR n:NhomCay OR n:PhanLoaiSinhHoc)
                                  AND NOT coalesce(n.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                                RETURN labels(n) AS nhan,
                                       coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS entity_key,
                                       n.ten AS ten_chinh,
                                       coalesce(n.cach_goi, []) + coalesce(n.aliases, []) AS cach_goi,
                                       coalesce(n.mo_ta, '') AS mo_ta,
                                       score AS match_score
                                ORDER BY match_score DESC
                                LIMIT 24
                                """,
                                search_text=fz_q,
                            ).data()
                    except _NEO4J_SAFE_ERRORS:
                        fz_rows = []
                    seen_kept = {str(x.get("entity_key") or "") for x in kept_items}
                    for fr in fz_rows:
                        fek = str(fr.get("entity_key") or "").strip()
                        flbls = [lbl for lbl in (fr.get("nhan") or []) if lbl in allowed_labels]
                        if not fek or fek in seen_kept or not flbls:
                            continue
                        fent = {
                            "entity_key": fek,
                            "label": flbls[0],
                            "labels": fr.get("nhan") or flbls,
                            "ten": str(fr.get("ten_chinh") or fek),
                            "cach_goi": list(dict.fromkeys(str(a).strip() for a in (fr.get("cach_goi") or []) if str(a or "").strip()))[:12],
                            "mo_ta": str(fr.get("mo_ta") or ""),
                            "score": 7.5,
                        }
                        _fz_hit = False
                        if flbls[0] == "PhanNhomGiong":
                            for _sf_f in (fent["ten"], *fent["cach_goi"]):
                                if not _sf_f:
                                    continue
                                _mu_f = match_unaccented_window(norm_vi_key(_sf_f), qn)
                                if _mu_f is not None and not is_span_inside_pest_phrase(qn, _mu_f[0], _mu_f[1]):
                                    _fz_hit = True
                                    break
                        elif (
                            any(
                                match_unaccented_window(norm_vi_key(sf), qn) is not None
                                for sf in [fent["ten"], *fent["cach_goi"]]
                                if sf
                            )
                            or fuzzy_match_entity_in_query(query, fent) is not None
                            or (
                                flbls[0] in {"HoatChatDuongChat", "SanPhamVatTu", "SauBenh", "CayTrong"}
                                and fuzzy_match_single_word_entity(query, fent) is not None
                            )
                        ):
                            _fz_hit = True
                        if _fz_hit:
                            seen_kept.add(fek)
                            kept_items.append(fent)
        return post_filter_linked_entities(kept_items, query)[:max(1, min(len(kept_items), int(limit) + 6))]

    def get_crop_varieties_by_traits(
        self,
        crop_keys: list[str],
        trait_families: list[str],
        *,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Truy xuất trực tiếp các giống thuộc cây trồng theo nhóm tính trạng yêu cầu (năng suất, phẩm chất, ...)."""
        keys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        families = [str(tf).strip() for tf in (trait_families or []) if str(tf or "").strip()]
        if self.driver is None or not keys or not families:
            return []
        wanted = set(families)
        fetch_cap = 5000
        out_cap = max(1, min(max(int(limit), 500), 2000))
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                    WHERE coalesce(c.crop_key, c.key) IN $crop_keys
                      AND coalesce(q.source_quarantined, false) = false
                      AND coalesce(q.ocr_temp_suspect, false) = false
                      AND coalesce(q.unit_anomaly, false) = false
                      AND NOT EXISTS {{ MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }}
                    OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                    RETURN DISTINCT q.fact_id AS fact_id,
                           'QuanSatTinhTrang' AS fact_type,
                           coalesce(v.variety_key, v.key, '') AS subject_key,
                           v.ten AS subject_name,
                           c.ten AS crop_name,
                           t.ten AS trait_name,
                           coalesce(q.trait_family, '') AS trait_family,
                           coalesce(q.raw_value, '') AS raw_value,
                           coalesce(q.unit_raw, '') AS unit_raw,
                           q.gia_tri_min AS gia_tri_min,
                           q.gia_tri_max AS gia_tri_max,
                           q.canonical_value_min AS canonical_value_min,
                           q.canonical_value_max AS canonical_value_max,
                           coalesce(q.canonical_unit, '') AS canonical_unit,
                           coalesce(q.season, '') AS season,
                           [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, '')}} END) WHERE ev_i IS NOT NULL] AS evidence
                    LIMIT $limit
                    """,
                    crop_keys=keys[:6],
                    limit=fetch_cap,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []

        out: list[dict[str, Any]] = []
        for r in rows:
            tn_low = norm_vi_key(str(r.get("trait_name") or ""))
            tf = str(r.get("trait_family") or "").strip()
            if not tf or tf in {"khang_sau_benh_stress", "dat_ph_do_man"}:
                if not tf and any(k in tn_low for k in ("năng suất", "sản lượng")):
                    tf = "nang_suat"
                elif not tf and any(k in tn_low for k in ("chất lượng", "phẩm chất", "hương thơm", "mùi thơm", "hương vị", "vị ngọt", "độ ngọt", "brix", "cơm", "gạo", "dẻo", "đặc tính")):
                    tf = "pham_chat_cam_quan"
                elif not tf and any(k in tn_low for k in ("thời gian sinh trưởng", "tgst", "ngày thu hoạch", "chu kỳ", "ngắn ngày")):
                    tf = "thoi_gian_sinh_truong"
                else:
                    has_abiotic = any(
                        k in tn_low
                        for k in (
                            "chịu mặn", "chịu phèn", "phèn mặn", "chịu hạn", "chịu lạnh",
                            "chịu úng", "chịu ngập", "chịu chua", "đổ ngã", "chống đổ",
                            "chịu rét", "chịu nóng",
                        )
                    )
                    has_biotic = any(
                        k in tn_low
                        for k in (
                            "kháng", "sâu", "bệnh", "rầy", "rệp", "bọ", "nhện",
                            "nấm", "virus", "vi rút", "vi khuẩn", "nhiễm", "dịch hại", "phản ứng",
                        )
                    )
                    if tf == "dat_ph_do_man":
                        if "chong_chiu_moi_truong" in wanted and has_abiotic:
                            tf = "chong_chiu_moi_truong"
                    elif has_biotic and has_abiotic:
                        tf = "khang_sau_benh" if "khang_sau_benh" in wanted else ("chong_chiu_moi_truong" if "chong_chiu_moi_truong" in wanted else "khang_sau_benh")
                    elif has_abiotic:
                        tf = "chong_chiu_moi_truong"
                    elif has_biotic or "chống chịu" in tn_low:
                        tf = "khang_sau_benh"
            if tf not in wanted:
                continue
            evs = [
                ev for ev in (r.get("evidence") or [])
                if isinstance(ev, dict) and str(ev.get("unit_id") or "").strip()
            ]
            out.append({
                "fact_id": str(r.get("fact_id") or ""),
                "fact_type": "QuanSatTinhTrang",
                "subject_key": str(r.get("subject_key") or ""),
                "subject_name": str(r.get("subject_name") or ""),
                "crop_name": str(r.get("crop_name") or ""),
                "trait_name": str(r.get("trait_name") or ""),
                "trait_family": tf,
                "raw_value": str(r.get("raw_value") or ""),
                "unit_raw": str(r.get("unit_raw") or ""),
                "gia_tri_min": r.get("gia_tri_min"),
                "gia_tri_max": r.get("gia_tri_max"),
                "canonical_value_min": r.get("canonical_value_min"),
                "canonical_value_max": r.get("canonical_value_max"),
                "canonical_unit": str(r.get("canonical_unit") or ""),
                "season": str(r.get("season") or ""),
                "evidence": evs,
            })
            if len(out) >= out_cap:
                break
        return out

    def get_taxonomy_for_entities(self, entity_keys: list[str]) -> list[dict[str, Any]]:
        """Tra cứu chuỗi phân loại sinh học (Bộ/Họ/Chi/Loài) và nhóm cây trồng cho các thực thể đích."""
        keys = [str(k).strip() for k in (entity_keys or []) if str(k or "").strip()]
        if not keys or (self.driver is None and self.local_index is None):
            return []
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            rels = self._local_rels()
            bao_parents: dict[str, list[str]] = {}
            taxon_direct: dict[str, list[str]] = {}
            nhom_parents: dict[str, list[str]] = {}
            for r in rels:
                rt = str(r.get("rel_type") or "")
                sk = str(r.get("src_key") or "").strip()
                dk = str(r.get("dst_key") or "").strip()
                if not sk or not dk:
                    continue
                if rt == "BAO_GOM":
                    bao_parents.setdefault(dk, []).append(sk)
                    if "NhomCay" in self._local_entity_labels(emap.get(sk, {})):
                        nhom_parents.setdefault(dk, []).append(str(emap[sk].get("ten") or "").strip())
                elif rt == "THUOC_PHAN_LOAI":
                    taxon_direct.setdefault(sk, []).append(dk)

            rows: list[dict[str, Any]] = []
            for ek in keys[:10]:
                ent = emap.get(ek)
                if not ent:
                    continue
                subj_name = str(ent.get("ten") or ek)
                roots: list[tuple[str, int]] = [(ek, 0)]
                seen_anc: set[str] = {ek}
                frontier = [(ek, 0)]
                for _hop in range(1, 4):
                    nxt: list[tuple[str, int]] = []
                    for cur_k, cur_d in frontier:
                        for pk in bao_parents.get(cur_k, ()):
                            if pk in seen_anc:
                                continue
                            plbls = self._local_entity_labels(emap.get(pk, {}))
                            if any(lb in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lb in plbls):
                                seen_anc.add(pk)
                                roots.append((pk, cur_d + 1))
                                nxt.append((pk, cur_d + 1))
                    frontier = nxt
                    if not frontier:
                        break

                crop_groups: list[str] = []
                for anc_k, _ in roots:
                    for gn in nhom_parents.get(anc_k, ()):
                        if gn and gn not in crop_groups:
                            crop_groups.append(gn)

                taxa_list: list[dict[str, Any]] = []
                crop_name = subj_name
                for root_k, root_hop in roots:
                    root_ent = emap.get(root_k, {})
                    if "CayTrong" in self._local_entity_labels(root_ent) and root_ent.get("ten"):
                        crop_name = str(root_ent.get("ten") or crop_name)
                    for leaf_tk in taxon_direct.get(root_k, ()):
                        t_queue = [leaf_tk]
                        seen_tx: set[str] = set()
                        for _tstep in range(9):
                            if not t_queue:
                                break
                            nxt_t: list[str] = []
                            for tk in t_queue:
                                if tk in seen_tx or tk in {"taxon:plantae", "phanloaisinhhoc:plantae"}:
                                    continue
                                seen_tx.add(tk)
                                tent = emap.get(tk, {})
                                if tent and "PhanLoaiSinhHoc" in self._local_entity_labels(tent):
                                    taxa_list.append({
                                        "taxon_key": tk,
                                        "ten": str(tent.get("ten") or tk),
                                        "rank": str(tent.get("rank") or ""),
                                        "hop": 0 if root_k == ek else root_hop,
                                    })
                                    for ptk in bao_parents.get(tk, ()):
                                        if "PhanLoaiSinhHoc" in self._local_entity_labels(emap.get(ptk, {})):
                                            nxt_t.append(ptk)
                            t_queue = nxt_t
                rows.append({
                    "entity_key": ek,
                    "subject_name": subj_name,
                    "crop_name": crop_name,
                    "taxa": taxa_list,
                    "crop_groups": crop_groups,
                })
        else:
            try:
                with self.driver.session(database=self.database) as sess:
                    rows = sess.run(
                        """
                        MATCH (n:ThucTheCayTrong)
                        WHERE coalesce(n.crop_key, n.variety_key, n.key) IN $keys
                        OPTIONAL MATCH p_root = (n)<-[:BAO_GOM*0..3]-(root:CayTrong|GiongCay)-[:THUOC_PHAN_LOAI]->(leaf:PhanLoaiSinhHoc)<-[:BAO_GOM*0..8]-(t:PhanLoaiSinhHoc)
                        WHERE NOT coalesce(t.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                        OPTIONAL MATCH (n)<-[:BAO_GOM*0..3]-(c_grp:CayTrong)<-[:BAO_GOM]-(g:NhomCay)
                        OPTIONAL MATCH (n)<-[:BAO_GOM]-(g_dir:NhomCay)
                        WITH DISTINCT n, root, c_grp, t, g, g_dir, p_root
                        ORDER BY coalesce(n.crop_key, n.variety_key, n.key) ASC, coalesce(length(p_root), 1) ASC
                        RETURN coalesce(n.crop_key, n.variety_key, n.key) AS entity_key,
                               n.ten AS subject_name,
                               coalesce(root.ten, c_grp.ten, n.ten) AS crop_name,
                               collect(DISTINCT {taxon_key: t.taxon_key, ten: t.ten, rank: coalesce(t.rank, ''), hop: CASE WHEN root = n THEN 0 ELSE coalesce(length(p_root), 1) END}) AS taxa,
                               [x IN (collect(DISTINCT g.ten) + collect(DISTINCT g_dir.ten)) WHERE x IS NOT NULL] AS crop_groups
                        ORDER BY entity_key ASC
                        LIMIT 50
                        """,
                        keys=keys[:10],
                    ).data()
            except _NEO4J_SAFE_ERRORS:
                return []
        merged_by_ek: dict[str, dict[str, Any]] = {}
        for r in rows:
            ek_r = str(r.get("entity_key") or "").strip()
            if not ek_r:
                continue
            subj_r = str(r.get("subject_name") or "").strip()
            crop_r = str(r.get("crop_name") or "").strip()
            entry = merged_by_ek.get(ek_r)
            if entry is None:
                entry = {
                    "entity_key": ek_r,
                    "subject_name": subj_r,
                    "crop_name": crop_r,
                    "taxa_by_tk": {},
                    "groups_set": [],
                }
                merged_by_ek[ek_r] = entry
            elif crop_r and subj_r and crop_r != subj_r:
                entry["crop_name"] = crop_r
            for g in (r.get("crop_groups") or []):
                gs = str(g or "").strip()
                if gs and gs not in entry["groups_set"]:
                    entry["groups_set"].append(gs)
            for t in (r.get("taxa") or []):
                if not isinstance(t, dict) or not t.get("taxon_key"):
                    continue
                tk = str(t["taxon_key"])
                ten_t = str(t.get("ten") or "").strip()
                hop = int(t.get("hop") if t.get("hop") is not None else 1)
                rank = str(t.get("rank") or "").strip() or infer_taxon_rank(ten_t)
                prev = entry["taxa_by_tk"].get(tk)
                if prev is None or hop < int(prev["hop"]):
                    entry["taxa_by_tk"][tk] = {**t, "ten": ten_t, "rank": rank, "hop": hop}

        def _is_noisy_taxon_name(nm: str) -> int:
            low_n = (nm or "").strip().lower()
            if low_n.startswith(("họ ", "bộ ", "chi ", "loài ")) or low_n.endswith((" (họ)", " (bộ)", " (chi)", " (loài)")):
                return 1
            return 0

        out: list[dict[str, Any]] = []
        for entry in merged_by_ek.values():
            taxa = sorted(
                entry["taxa_by_tk"].values(),
                key=lambda x: (int(x["hop"]), _is_noisy_taxon_name(str(x.get("ten") or "")), str(x.get("ten") or "")),
            )
            groups = entry["groups_set"]
            if taxa or groups:
                out.append({
                    "entity_key": entry["entity_key"],
                    "subject_name": entry["subject_name"],
                    "crop_name": entry["crop_name"],
                    "taxa": taxa,
                    "crop_groups": groups,
                })
        return out

    def get_material_usage(self, material_keys: list[str]) -> list[dict[str, Any]]:
        """Tra cứu sản phẩm chứa hoạt chất và hướng dẫn đặc trị sâu bệnh / cây trồng sử dụng vật tư."""
        keys = [str(k).strip() for k in (material_keys or []) if str(k or "").strip()]
        if self.driver is None or not keys:
            return []
        try:
            with self.driver.session(database=self.database) as sess:
                prod_rows = sess.run(
                    """
                    MATCH (prod:SanPhamVatTu)-[:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]->(m:HoatChatDuongChat|SanPhamVatTu)
                    WHERE m.concept_key IN $keys
                    RETURN m.concept_key AS material_key,
                           m.ten AS material_name,
                           collect(DISTINCT prod.ten)[..12] AS linked_products
                    """,
                    keys=keys[:8],
                ).data()
                active_rows = sess.run(
                    """
                    MATCH (m:SanPhamVatTu)-[:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]->(ai:HoatChatDuongChat|SanPhamVatTu)
                    WHERE m.concept_key IN $keys
                    RETURN m.concept_key AS material_key,
                           m.ten AS material_name,
                           collect(DISTINCT ai.ten)[..12] AS active_ingredients
                    """,
                    keys=keys[:8],
                ).data()
                guide_rows = sess.run(
                    f"""
                    MATCH (m:HoatChatDuongChat|SanPhamVatTu)<-[:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT*0..1]-(mat)<-[:SU_DUNG_VAT_TU]-(gd:HuongDanDacTri)<-[:CO_HUONG_DAN_DAC_TRI]-(subj:ThucTheCayTrong)
                    WHERE m.concept_key IN $keys
                      AND coalesce(gd.generic_untargeted, false) = false
                      AND coalesce(gd.source_quarantined, false) = false
                    OPTIONAL MATCH (gd)-[:DAC_TRI_CHO]->(sb:SauBenh)
                    OPTIONAL MATCH (gd)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                    RETURN DISTINCT m.concept_key AS material_key,
                           m.ten AS material_name,
                           gd.fact_id AS fact_id,
                           subj.ten AS subject_name,
                           coalesce(subj.crop_key, subj.variety_key, subj.key, '') AS subject_key,
                           collect(DISTINCT sb.ten) AS target_pests,
                           collect(DISTINCT mat.ten) AS matched_products,
                           coalesce(gd.dosage_text, '') AS dosage_text,
                           coalesce(gd.timing_text, '') AS timing_text,
                           coalesce(gd.regulatory_status, 'standard') AS regulatory_status,
                           coalesce(gd.banned_materials, []) AS banned_materials,
                           [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, '')}} END) WHERE ev_i IS NOT NULL] AS evidence
                    LIMIT 25
                    """,
                    keys=keys[:8],
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []

        linked_by_key: dict[str, tuple[str, list[str]]] = {}
        for pr in prod_rows:
            mk = str(pr.get("material_key") or "")
            if mk:
                linked_by_key[mk] = (
                    str(pr.get("material_name") or ""),
                    [str(x).strip() for x in (pr.get("linked_products") or []) if str(x or "").strip()],
                )

        active_by_key: dict[str, tuple[str, list[str]]] = {}
        for ar in active_rows:
            mk = str(ar.get("material_key") or "")
            if mk:
                active_by_key[mk] = (
                    str(ar.get("material_name") or ""),
                    [str(x).strip() for x in (ar.get("active_ingredients") or []) if str(x or "").strip()],
                )

        out: list[dict[str, Any]] = []
        seen_fids: set[str] = set()
        seen_mkeys: set[str] = set()
        for gr in guide_rows:
            mk = str(gr.get("material_key") or "")
            fid = str(gr.get("fact_id") or "")
            if fid and fid in seen_fids:
                continue
            if fid:
                seen_fids.add(fid)
            seen_mkeys.add(mk)
            mname, linked_p = linked_by_key.get(mk, (str(gr.get("material_name") or ""), []))
            matched_p = [str(x).strip() for x in (gr.get("matched_products") or []) if str(x or "").strip()]
            combined_prods = list(dict.fromkeys([*matched_p, *linked_p]))[:12]
            evs = [
                ev for ev in (gr.get("evidence") or [])
                if isinstance(ev, dict) and str(ev.get("unit_id") or "").strip()
            ]
            out.append({
                "material_key": mk,
                "material_name": mname or str(gr.get("material_name") or ""),
                "linked_products": combined_prods,
                "active_ingredients": active_by_key.get(mk, ("", []))[1],
                "fact_id": fid,
                "subject_name": str(gr.get("subject_name") or ""),
                "subject_key": str(gr.get("subject_key") or ""),
                "target_pests": [str(x).strip() for x in (gr.get("target_pests") or []) if str(x or "").strip()],
                "dosage_text": str(gr.get("dosage_text") or ""),
                "timing_text": str(gr.get("timing_text") or ""),
                "regulatory_status": str(gr.get("regulatory_status") or "standard"),
                "banned_materials": list(gr.get("banned_materials") or []),
                "evidence": evs,
            })

        for mk, (mname, linked_p) in linked_by_key.items():
            if mk not in seen_mkeys and linked_p:
                seen_mkeys.add(mk)
                out.append({
                    "material_key": mk,
                    "material_name": mname,
                    "linked_products": linked_p,
                    "active_ingredients": active_by_key.get(mk, ("", []))[1],
                    "fact_id": "",
                    "subject_name": "",
                    "subject_key": "",
                    "target_pests": [],
                    "dosage_text": "",
                    "timing_text": "",
                    "evidence": [],
                })
        for mk, (mname, ais) in active_by_key.items():
            if mk not in seen_mkeys and ais:
                seen_mkeys.add(mk)
                out.append({
                    "material_key": mk,
                    "material_name": mname,
                    "linked_products": [],
                    "active_ingredients": ais,
                    "fact_id": "",
                    "subject_name": "",
                    "subject_key": "",
                    "target_pests": [],
                    "dosage_text": "",
                    "timing_text": "",
                    "evidence": [],
                })
        return out

    def get_global_source_excerpts(
        self,
        communities: list[dict[str, Any]],
        crop_groups: list[dict[str, Any]],
        *,
        focus_entity_keys: list[str] | None = None,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        """Lấy các đoạn mở đầu đại diện từ tài liệu gốc cho câu hỏi tổng quan hoặc theo chủ đề."""
        if self.driver is None:
            return []
        focus_keys = [str(k).strip() for k in (focus_entity_keys or []) if str(k or "").strip()]
        comm_keys = [str(c.get("community_key") or "") for c in (communities or []) if c.get("community_key")]
        group_keys = [str(g.get("key") or "") for g in (crop_groups or []) if g.get("key")]
        rows: list[dict[str, Any]] = []

        def _distinct_count(cur_rows: list[dict[str, Any]]) -> int:
            seen_p: set[Any] = set()
            seen_u: set[str] = set()
            cnt = 0
            for item in cur_rows:
                uid_i = str(item.get("unit_id") or "").strip()
                pid_i = item.get("page_id")
                if not uid_i or uid_i in seen_u or (pid_i is not None and pid_i in seen_p):
                    continue
                seen_u.add(uid_i)
                if pid_i is not None:
                    seen_p.add(pid_i)
                cnt += 1
            return cnt

        try:
            with self.driver.session(database=self.database) as sess:
                if focus_keys:
                    rows.extend(
                        sess.run(
                            f"""
                            MATCH (e:ThucTheCayTrong|KhaiNiemMien)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                            WHERE coalesce(e.crop_key, e.variety_key, e.concept_key, e.key, e.taxon_key) IN $focus_keys
                              AND {_DOC_SAFE_FILTER}
                              AND {_UNIT_SAFE_FILTER}
                              AND size(coalesce(u.clean_text, '')) >= 40
                            WITH doc, u
                            ORDER BY coalesce(u.order_index, 0) ASC
                            WITH doc, collect(u)[0] AS u
                            RETURN u.unit_id AS unit_id,
                                   doc.page_id AS page_id,
                                   doc.title AS page_title,
                                   coalesce(u.heading_path, u.section_path, '') AS section_path,
                                   coalesce(u.order_index, 0) AS unit_index,
                                   u.clean_text AS clean_text
                            LIMIT $limit
                            """,
                            focus_keys=focus_keys[:max(limit, 6)],
                            limit=limit,
                        ).data()
                    )
                    if _distinct_count(rows) < limit:
                        rows.extend(
                            sess.run(
                                f"""
                                MATCH (e:ThucTheCayTrong|KhaiNiemMien)-[:CO_QUAN_SAT|CO_BUOC_CANH_TAC|CO_HUONG_DAN_DAC_TRI]->(f:DuKienNongHoc)-[:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                                WHERE coalesce(e.crop_key, e.variety_key, e.concept_key, e.key, e.taxon_key) IN $focus_keys
                                  AND coalesce(f.source_quarantined, false) = false
                                  AND {_DOC_SAFE_FILTER}
                                  AND {_UNIT_SAFE_FILTER}
                                  AND size(coalesce(u.clean_text, '')) >= 40
                                WITH doc, u
                                ORDER BY coalesce(u.order_index, 0) ASC
                                WITH doc, collect(u)[0] AS u
                                RETURN u.unit_id AS unit_id,
                                       doc.page_id AS page_id,
                                       doc.title AS page_title,
                                       coalesce(u.heading_path, u.section_path, '') AS section_path,
                                       coalesce(u.order_index, 0) AS unit_index,
                                       u.clean_text AS clean_text
                                LIMIT $limit
                                """,
                                focus_keys=focus_keys[:max(limit, 6)],
                                limit=limit,
                            ).data()
                        )
                    if _distinct_count(rows) < limit:
                        rows.extend(
                            sess.run(
                                f"""
                                MATCH (root:ThucTheCayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                                WHERE coalesce(root.crop_key, root.key) IN $focus_keys
                                  AND {_DOC_SAFE_FILTER}
                                  AND {_UNIT_SAFE_FILTER}
                                  AND size(coalesce(u.clean_text, '')) >= 40
                                WITH doc, u
                                ORDER BY coalesce(u.order_index, 0) ASC
                                WITH doc, collect(u)[0] AS u
                                RETURN u.unit_id AS unit_id,
                                       doc.page_id AS page_id,
                                       doc.title AS page_title,
                                       coalesce(u.heading_path, u.section_path, '') AS section_path,
                                       coalesce(u.order_index, 0) AS unit_index,
                                       u.clean_text AS clean_text
                                LIMIT $limit
                                """,
                                focus_keys=focus_keys[:max(limit, 6)],
                                limit=limit,
                            ).data()
                        )
                    if _distinct_count(rows) < limit:
                        rows.extend(
                            sess.run(
                                f"""
                                MATCH (root:ThucTheCayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)-[:CO_QUAN_SAT|CO_BUOC_CANH_TAC|CO_HUONG_DAN_DAC_TRI]->(f:DuKienNongHoc)-[:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                                WHERE coalesce(root.crop_key, root.key) IN $focus_keys
                                  AND coalesce(f.source_quarantined, false) = false
                                  AND {_DOC_SAFE_FILTER}
                                  AND {_UNIT_SAFE_FILTER}
                                  AND size(coalesce(u.clean_text, '')) >= 40
                                WITH doc, u
                                ORDER BY coalesce(u.order_index, 0) ASC
                                WITH doc, collect(u)[0] AS u
                                RETURN u.unit_id AS unit_id,
                                       doc.page_id AS page_id,
                                       doc.title AS page_title,
                                       coalesce(u.heading_path, u.section_path, '') AS section_path,
                                       coalesce(u.order_index, 0) AS unit_index,
                                       u.clean_text AS clean_text
                                LIMIT $limit
                                """,
                                focus_keys=focus_keys[:max(limit, 6)],
                                limit=limit,
                            ).data()
                        )
                elif group_keys:
                    rows.extend(
                        sess.run(
                            f"""
                            MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                            WHERE g.key IN $group_keys
                              AND {_DOC_SAFE_FILTER}
                              AND {_UNIT_SAFE_FILTER}
                              AND coalesce(u.order_index, 0) <= 2
                              AND size(coalesce(u.clean_text, '')) >= 40
                            WITH g, doc, u
                            ORDER BY coalesce(u.order_index, 0) ASC
                            WITH g, doc, collect(u)[0] AS u
                            WITH g, collect({{
                                unit_id: u.unit_id,
                                page_id: doc.page_id,
                                page_title: doc.title,
                                section_path: coalesce(u.heading_path, u.section_path, ''),
                                unit_index: coalesce(u.order_index, 0),
                                clean_text: u.clean_text
                            }})[0] AS row
                            RETURN row.unit_id AS unit_id,
                                   row.page_id AS page_id,
                                   row.page_title AS page_title,
                                   row.section_path AS section_path,
                                   row.unit_index AS unit_index,
                                   row.clean_text AS clean_text
                            LIMIT $limit
                            """,
                            group_keys=group_keys[:max(limit, 12)],
                            limit=limit,
                        ).data()
                    )
                    if _distinct_count(rows) < limit:
                        rows.extend(
                            sess.run(
                                f"""
                                MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)-[:CO_QUAN_SAT|CO_BUOC_CANH_TAC|CO_HUONG_DAN_DAC_TRI]->(f:DuKienNongHoc)-[:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                                WHERE g.key IN $group_keys
                                  AND coalesce(f.source_quarantined, false) = false
                                  AND {_DOC_SAFE_FILTER}
                                  AND {_UNIT_SAFE_FILTER}
                                  AND size(coalesce(u.clean_text, '')) >= 40
                                WITH g, doc, u
                                ORDER BY coalesce(u.order_index, 0) ASC
                                WITH g, doc, collect(u)[0] AS u
                                WITH g, collect({{
                                    unit_id: u.unit_id,
                                    page_id: doc.page_id,
                                    page_title: doc.title,
                                    section_path: coalesce(u.heading_path, u.section_path, ''),
                                    unit_index: coalesce(u.order_index, 0),
                                    clean_text: u.clean_text
                                }})[0] AS row
                                RETURN row.unit_id AS unit_id,
                                       row.page_id AS page_id,
                                       row.page_title AS page_title,
                                       row.section_path AS section_path,
                                       row.unit_index AS unit_index,
                                       row.clean_text AS clean_text
                                LIMIT $limit
                                """,
                                group_keys=group_keys[:max(limit, 12)],
                                limit=limit,
                            ).data()
                        )
                # V7 fail-closed: TUYỆT ĐỐI không fallback sang cộng đồng sibling-crop khi focus_keys được chỉ định
                if not focus_keys and _distinct_count(rows) < limit and comm_keys:
                    rows.extend(
                        sess.run(
                            f"""
                            MATCH (c:CongDong)-[:TOM_TAT]->(e:ThucTheCayTrong)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                            WHERE c.community_key IN $comm_keys
                              AND {_DOC_SAFE_FILTER}
                              AND {_UNIT_SAFE_FILTER}
                              AND coalesce(u.order_index, 0) <= 2
                              AND size(coalesce(u.clean_text, '')) >= 40
                            WITH doc, u
                            ORDER BY doc.page_id ASC, coalesce(u.order_index, 0) ASC
                            WITH doc, collect(u)[0] AS u
                            RETURN u.unit_id AS unit_id,
                                   doc.page_id AS page_id,
                                   doc.title AS page_title,
                                   coalesce(u.heading_path, u.section_path, '') AS section_path,
                                   coalesce(u.order_index, 0) AS unit_index,
                                   u.clean_text AS clean_text
                            LIMIT $limit
                            """,
                            comm_keys=comm_keys[:max(limit, 6)],
                            limit=limit,
                        ).data()
                    )
        except _NEO4J_SAFE_ERRORS:
            return []

        excerpts: list[dict[str, Any]] = []
        seen_pages: set[Any] = set()
        seen_uids: set[str] = set()
        for r in rows:
            uid = str(r.get("unit_id") or "").strip()
            pid = r.get("page_id")
            if not uid or uid in seen_uids or (pid is not None and pid in seen_pages):
                continue
            txt = str(r.get("clean_text") or "").strip()
            sec = str(r.get("section_path") or "")
            if not txt or "tham khảo" in sec.lower() or "truy cập ngày" in txt.lower():
                continue
            seen_uids.add(uid)
            if pid is not None:
                seen_pages.add(pid)
            first_sent = txt.split(". ", 1)[0].strip()
            excerpts.append({
                "unit_id": uid,
                "page_id": pid,
                "page_title": str(r.get("page_title") or "Tài liệu gốc WikiCrop"),
                "section_path": str(r.get("section_path") or ""),
                "unit_index": r.get("unit_index"),
                "quotes": [first_sent] if len(first_sent) >= 20 else [],
                "full_text": txt,
                "excerpt_origin": "retrieved_passage",
                "score": None,
                "related_facts": [],
            })
            if len(excerpts) >= limit:
                break
        return excerpts

    def get_banned_material_facts(
        self,
        banned_names: list[str],
        *,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Truy vấn trực tiếp các dữ kiện `DuKienNongHoc` bị cấm/rút khỏi danh mục VN khớp hoạt chất nêu trong câu hỏi."""
        if self.driver is None or not banned_names:
            return []
        bases = sorted({
            re.sub(r"\s*\(.*?\)\s*", "", str(b or "")).strip().lower()
            for b in banned_names
            if str(b or "").strip()
        })
        bases = [b for b in bases if len(b) >= 3]
        if not bases:
            return []
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (f:DuKienNongHoc)
                    WHERE f.regulatory_status = 'banned_or_withdrawn_vn'
                      AND coalesce(f.source_quarantined, false) = false
                      AND any(
                        m IN coalesce(f.banned_materials, [])
                        WHERE any(b IN $bases WHERE toLower(m) CONTAINS b)
                      )
                    OPTIONAL MATCH (f)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                    OPTIONAL MATCH (f)-[:DAC_TRI_CHO]->(sb:SauBenh)
                    OPTIONAL MATCH (subj_n:ThucTheCayTrong)-[:CO_QUAN_SAT|CO_BUOC_CANH_TAC|CO_HUONG_DAN_DAC_TRI]->(f)
                    OPTIONAL MATCH (f)-[:SU_DUNG_VAT_TU]->(m_n)
                    WITH f, subj_n,
                         collect(DISTINCT m_n.ten) AS edge_mats,
                         collect(DISTINCT sb.ten) AS target_pests,
                         [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{
                           unit_id: u.unit_id,
                           page_title: doc.title,
                           quote: coalesce(ev.quote, '')
                         }} END) WHERE ev_i IS NOT NULL] AS evidence
                    RETURN f.fact_id AS fact_id,
                           coalesce(f.fact_type, [lbl IN labels(f) WHERE lbl <> 'DuKienNongHoc'][0], 'HuongDanDacTri') AS fact_type,
                           coalesce(CASE WHEN coalesce(f.subject_name, '') <> '' THEN f.subject_name ELSE null END, subj_n.ten, '') AS subject_name,
                           coalesce(CASE WHEN coalesce(f.subject_key, '') <> '' THEN f.subject_key ELSE null END, subj_n.variety_key, subj_n.crop_key, subj_n.key, '') AS subject_key,
                           coalesce(f.summary, '') AS summary,
                           coalesce(f.dosage_text, '') AS dosage_text,
                           coalesce(f.timing_text, '') AS timing_text,
                           CASE WHEN size(coalesce(f.materials, [])) > 0 THEN f.materials ELSE edge_mats END AS materials,
                           target_pests,
                           coalesce(f.regulatory_status, 'banned_or_withdrawn_vn') AS regulatory_status,
                           coalesce(f.banned_materials, []) AS banned_materials,
                           evidence
                    LIMIT $limit
                    """,
                    bases=bases,
                    limit=max(1, min(int(limit), 20)),
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        cleaned: list[dict[str, Any]] = []
        for r in rows:
            ev = [e for e in (r.get("evidence") or []) if isinstance(e, dict) and e.get("unit_id")]
            cleaned.append({**r, "evidence": ev})
        return cleaned

    def get_global_graph_relationships(
        self,
        communities: list[dict[str, Any]],
        crop_groups: list[dict[str, Any]],
        *,
        focus_entity_keys: list[str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Tạo cạnh đồ thị thật cho mọi truy vấn global (nhóm cây hoặc cộng đồng chủ đề)."""
        cap = int(limit) if (limit is not None and int(limit) > 0) else None
        if crop_groups:
            cg_edges: list[dict[str, Any]] = []
            seen_cg: set[tuple[str, str, str]] = set()
            for grp in crop_groups:
                g_name = str(grp.get("ten") or "").strip()
                g_key = str(grp.get("key") or "").strip() or f"nhomcay:{slugify_vi(g_name)}"
                if not g_name:
                    continue
                nodes_raw = grp.get("sample_crop_nodes") or [
                    {"key": f"caytrong:{slugify_vi(str(cn))}", "ten": str(cn)}
                    for cn in (grp.get("sample_crops") or [])
                    if str(cn or "").strip()
                ]
                for nd in nodes_raw:
                    c_name = str(nd.get("ten") or "").strip()
                    c_key = str(nd.get("key") or "").strip() or f"caytrong:{slugify_vi(c_name)}"
                    if not c_name:
                        continue
                    sig = (g_key, "BAO_GOM", c_key)
                    if sig in seen_cg or (cap is not None and len(cg_edges) >= cap):
                        continue
                    seen_cg.add(sig)
                    cg_edges.append({
                        "src_key": g_key,
                        "src_name": g_name,
                        "src_labels": ["NhomCay"],
                        "rel_type": "BAO_GOM",
                        "dst_key": c_key,
                        "dst_name": c_name,
                        "dst_labels": ["CayTrong"],
                    })
            if cg_edges:
                return cg_edges

        comm_keys = [str(c.get("community_key") or "").strip() for c in (communities or []) if str(c.get("community_key") or "").strip()]
        if self.driver is None or not comm_keys:
            return []
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (c:CongDong)-[:TOM_TAT]->(a:ThucTheCayTrong)-[r]->(b:ThucTheCayTrong|KhaiNiemMien)
                    WHERE c.community_key IN $comm_keys
                      AND NOT type(r) IN $internal_rels
                      AND {_REL_SAFE_FILTER}
                      AND NOT coalesce(b.taxon_key, '') IN ['taxon:plantae', 'phanloaisinhhoc:plantae']
                      AND a.ten IS NOT NULL AND b.ten IS NOT NULL
                    RETURN DISTINCT coalesce(a.crop_key, a.variety_key, a.concept_key, a.key, a.taxon_key) AS src_key,
                           a.ten AS src_name,
                           labels(a) AS src_labels,
                           type(r) AS rel_type,
                           coalesce(b.crop_key, b.variety_key, b.concept_key, b.key, b.taxon_key) AS dst_key,
                           b.ten AS dst_name,
                           labels(b) AS dst_labels
                    ORDER BY src_key ASC, rel_type ASC, dst_key ASC
                    LIMIT 500
                    """,
                    comm_keys=comm_keys,
                    internal_rels=sorted(_INTERNAL_REL_TYPES),
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []

        if not rows:
            return []
        focus_set = {str(k).strip() for k in (focus_entity_keys or []) if str(k or "").strip()}
        buckets: dict[str, list[dict[str, Any]]] = {}
        seen_sig: set[tuple[str, str, str]] = set()
        for r in rows:
            sk = str(r.get("src_key") or "").strip()
            dk = str(r.get("dst_key") or "").strip()
            rt = str(r.get("rel_type") or "").strip()
            if not sk or not dk or not rt or sk == dk:
                continue
            sig = (sk, rt, dk)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            buckets.setdefault(sk, []).append(r)

        ordered_srcs = sorted(buckets.keys(), key=lambda k: (0 if k in focus_set else 1, k))
        out: list[dict[str, Any]] = []
        max_len = max((len(v) for v in buckets.values()), default=0)
        for idx in range(max_len):
            for sk in ordered_srcs:
                b = buckets[sk]
                if idx < len(b):
                    out.append(b[idx])
                    if cap is not None and len(out) >= cap:
                        return out
        return out

    def get_taxon_member_crops(
        self,
        taxon_keys: list[str],
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Lấy toàn bộ cây trồng, giống trực tiếp, sâu hại và phân loại con thuộc một bộ/họ/chi/loài :PhanLoaiSinhHoc."""
        keys = [str(k).strip() for k in taxon_keys if str(k or "").strip()]
        if not keys or (self.driver is None and self.local_index is None):
            return []
        cap = 500 if (limit is None or int(limit) <= 0) else max(1, min(int(limit), 500))
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            rels = self._local_rels()
            crop_to_vars, _ = self._local_crop_varieties_index()
            taxon_children: dict[str, list[str]] = {}
            taxon_members: dict[str, list[str]] = {}
            for r in rels:
                rt = str(r.get("rel_type") or "")
                sk = str(r.get("src_key") or "").strip()
                dk = str(r.get("dst_key") or "").strip()
                if not sk or not dk:
                    continue
                if (
                    rt == "BAO_GOM"
                    and "PhanLoaiSinhHoc" in self._local_entity_labels(emap.get(sk, {}))
                    and "PhanLoaiSinhHoc" in self._local_entity_labels(emap.get(dk, {}))
                ):
                    taxon_children.setdefault(sk, []).append(dk)
                elif rt == "THUOC_PHAN_LOAI":
                    taxon_members.setdefault(dk, []).append(sk)

            rows = []
            meta_rows = []
            for tk in keys:
                tent = emap.get(tk)
                if not tent or "PhanLoaiSinhHoc" not in self._local_entity_labels(tent):
                    continue
                subtree: set[str] = set()
                frontier = [tk]
                for _depth in range(9):
                    if not frontier:
                        break
                    nxt: list[str] = []
                    for cur_t in frontier:
                        if cur_t in subtree:
                            continue
                        subtree.add(cur_t)
                        for ch_t in taxon_children.get(cur_t, ()):
                            if ch_t not in subtree:
                                nxt.append(ch_t)
                    frontier = nxt

                subtaxa = [
                    {
                        "taxon_key": ch_t,
                        "ten": str((emap.get(ch_t) or {}).get("ten") or ""),
                        "rank": str((emap.get(ch_t) or {}).get("rank") or ""),
                    }
                    for ch_t in dict.fromkeys(taxon_children.get(tk, ()))
                    if ch_t in emap
                ]
                direct_varieties: list[dict[str, str]] = []
                pest_members: list[dict[str, str]] = []
                seen_dv: set[str] = set()
                seen_pm: set[str] = set()
                crops_for_tk: dict[str, str] = {}
                for sub_t in subtree:
                    for mk in taxon_members.get(sub_t, ()):
                        ment = emap.get(mk, {})
                        if not ment:
                            continue
                        mlbls = self._local_entity_labels(ment)
                        mname = str(ment.get("ten") or "").strip()
                        if not mname:
                            continue
                        if "CayTrong" in mlbls:
                            crops_for_tk[mk] = mname
                        elif ("GiongCay" in mlbls or "PhanNhomGiong" in mlbls) and mk not in seen_dv:
                            seen_dv.add(mk)
                            direct_varieties.append({
                                "variety_key": mk,
                                "variety_name": mname,
                                "label": "GiongCay" if "GiongCay" in mlbls else "PhanNhomGiong",
                            })
                        elif "SauBenh" in mlbls and mk not in seen_pm:
                            seen_pm.add(mk)
                            pest_members.append({"pest_key": mk, "pest_name": mname})

                als = [str(a).strip() for a in [*(tent.get("cach_goi") or []), *(tent.get("aliases") or [])] if str(a or "").strip()]
                tname = str(tent.get("ten") or tk).strip()
                trank = str(tent.get("rank") or "").strip()
                meta_rows.append({
                    "taxon_key": tk,
                    "taxon_name": tname,
                    "taxon_rank": trank,
                    "taxon_aliases": als,
                    "subtaxa": subtaxa,
                    "direct_varieties": direct_varieties[:200],
                    "pest_members": pest_members[:100],
                })
                for ck, cn in crops_for_tk.items():
                    vkeys = crop_to_vars.get(ck, set())
                    rows.append({
                        "taxon_key": tk,
                        "taxon_name": tname,
                        "taxon_rank": trank,
                        "taxon_aliases": als,
                        "crop_key": ck,
                        "crop_name": cn,
                        "variety_count": len(vkeys),
                        "sample_varieties": [str((emap.get(vk) or {}).get("ten") or "") for vk in vkeys if (emap.get(vk) or {}).get("ten")],
                    })
            rows.sort(key=lambda r: (-int(r.get("variety_count") or 0), str(r.get("crop_name") or "")))
            rows = rows[:cap]
        else:
            try:
                with self.driver.session(database=self.database) as sess:
                    rows = sess.run(
                        """
                        MATCH (t:PhanLoaiSinhHoc)
                        WHERE t.taxon_key IN $keys
                        OPTIONAL MATCH (t)-[:BAO_GOM*0..8]->(leaf:PhanLoaiSinhHoc)<-[:THUOC_PHAN_LOAI]-(c:CayTrong)
                        WHERE c IS NOT NULL
                        WITH t, c
                        WHERE c IS NOT NULL
                        OPTIONAL MATCH (c)-[:BAO_GOM*1..3]->(v:GiongCay)
                        WHERE NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }
                        RETURN t.taxon_key AS taxon_key,
                               t.ten AS taxon_name,
                               coalesce(t.rank, '') AS taxon_rank,
                               coalesce(t.cach_goi, []) + coalesce(t.aliases, []) AS taxon_aliases,
                               c.crop_key AS crop_key,
                               c.ten AS crop_name,
                               count(DISTINCT v) AS variety_count,
                               collect(DISTINCT v.ten) AS sample_varieties
                        ORDER BY variety_count DESC, c.ten ASC
                        LIMIT $limit
                        """,
                        keys=keys,
                        limit=cap,
                    ).data()

                    meta_rows = sess.run(
                        """
                        MATCH (t:PhanLoaiSinhHoc)
                        WHERE t.taxon_key IN $keys
                        OPTIONAL MATCH (t)-[:BAO_GOM]->(child:PhanLoaiSinhHoc)
                        WITH t, [ch IN collect(DISTINCT {
                            taxon_key: child.taxon_key,
                            ten: child.ten,
                            rank: coalesce(child.rank, '')
                        }) WHERE ch.taxon_key IS NOT NULL] AS subtaxa
                        OPTIONAL MATCH (t)-[:BAO_GOM*0..8]->(leaf_v:PhanLoaiSinhHoc)<-[:THUOC_PHAN_LOAI]-(v:GiongCay|PhanNhomGiong)
                        WHERE v IS NOT NULL
                        WITH t, subtaxa, [vx IN collect(DISTINCT {
                            variety_key: coalesce(v.variety_key, v.key, ''),
                            variety_name: v.ten,
                            label: CASE WHEN v:GiongCay THEN 'GiongCay' ELSE 'PhanNhomGiong' END
                        }) WHERE vx.variety_key <> '' AND vx.variety_name IS NOT NULL][0..200] AS direct_varieties
                        OPTIONAL MATCH (t)-[:BAO_GOM*0..8]->(leaf_p:PhanLoaiSinhHoc)<-[:THUOC_PHAN_LOAI]-(sb:SauBenh)
                        WHERE sb IS NOT NULL
                        WITH t, subtaxa, direct_varieties, [px IN collect(DISTINCT {
                            pest_key: coalesce(sb.concept_key, sb.key, ''),
                            pest_name: sb.ten
                        }) WHERE px.pest_key <> '' AND px.pest_name IS NOT NULL][0..100] AS pest_members
                        RETURN t.taxon_key AS taxon_key,
                               t.ten AS taxon_name,
                               coalesce(t.rank, '') AS taxon_rank,
                               coalesce(t.cach_goi, []) + coalesce(t.aliases, []) AS taxon_aliases,
                               subtaxa,
                               direct_varieties,
                               pest_members
                        """,
                        keys=keys,
                    ).data()
            except _NEO4J_SAFE_ERRORS:
                return []

        meta_by_tk: dict[str, dict[str, Any]] = {}
        for mr in meta_rows:
            tk = str(mr.get("taxon_key") or "").strip()
            if not tk:
                continue
            als = list(dict.fromkeys(str(a).strip() for a in (mr.get("taxon_aliases") or []) if str(a or "").strip()))
            meta_by_tk[tk] = {
                "taxon_name": str(mr.get("taxon_name") or tk).strip(),
                "taxon_rank": str(mr.get("taxon_rank") or "").strip(),
                "taxon_aliases": als,
                "subtaxa": sorted(
                    [s for s in (mr.get("subtaxa") or []) if isinstance(s, dict) and s.get("ten")],
                    key=lambda x: norm_vi_key(str(x.get("ten") or "")),
                ),
                "direct_varieties": sorted(
                    [v for v in (mr.get("direct_varieties") or []) if isinstance(v, dict) and v.get("variety_name")],
                    key=lambda x: norm_vi_key(str(x.get("variety_name") or "")),
                ),
                "pest_members": sorted(
                    [p for p in (mr.get("pest_members") or []) if isinstance(p, dict) and p.get("pest_name")],
                    key=lambda x: norm_vi_key(str(x.get("pest_name") or "")),
                ),
            }

        out: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        tks_with_crops: set[str] = set()
        for r in rows:
            tk = str(r.get("taxon_key") or "").strip()
            ck = str(r.get("crop_key") or "").strip()
            cn = str(r.get("crop_name") or "").strip()
            if not tk or not ck or not cn or (tk, ck) in seen:
                continue
            seen.add((tk, ck))
            tks_with_crops.add(tk)
            meta = meta_by_tk.get(tk) or {}
            aliases = meta.get("taxon_aliases") or list(
                dict.fromkeys(str(a).strip() for a in (r.get("taxon_aliases") or []) if str(a or "").strip())
            )
            raw_samples = [str(v).strip() for v in (r.get("sample_varieties") or []) if str(v or "").strip()]
            samples = sorted(dict.fromkeys(raw_samples), key=lambda x: norm_vi_key(x))
            out.append({
                "taxon_key": tk,
                "taxon_name": str(r.get("taxon_name") or meta.get("taxon_name") or tk).strip(),
                "taxon_rank": str(r.get("taxon_rank") or meta.get("taxon_rank") or "").strip(),
                "taxon_aliases": aliases,
                "crop_key": ck,
                "crop_name": cn,
                "variety_count": int(r.get("variety_count") or 0),
                "sample_varieties": samples,
                "subtaxa": meta.get("subtaxa") or [],
                "direct_varieties": meta.get("direct_varieties") or [],
                "pest_members": meta.get("pest_members") or [],
            })

        # Also emit taxon entries that have direct varieties, pest members, or subtaxa even with 0 CayTrong
        for tk in keys:
            if tk in tks_with_crops:
                continue
            meta = meta_by_tk.get(tk)
            if not meta:
                continue
            if meta["direct_varieties"] or meta["pest_members"] or meta["subtaxa"]:
                out.append({
                    "taxon_key": tk,
                    "taxon_name": meta["taxon_name"],
                    "taxon_rank": meta["taxon_rank"],
                    "taxon_aliases": meta["taxon_aliases"],
                    "crop_key": "",
                    "crop_name": "",
                    "variety_count": len(meta["direct_varieties"]),
                    "sample_varieties": [str(v["variety_name"]) for v in meta["direct_varieties"]],
                    "subtaxa": meta["subtaxa"],
                    "direct_varieties": meta["direct_varieties"],
                    "pest_members": meta["pest_members"],
                })
        return out

    def get_location_member_plants(
        self,
        location_keys: list[str],
        *,
        crop_keys: list[str] | None = None,
        limit: int = 200,
    ) -> dict[str, Any] | None:
        """Truy xuất nghịch đảo cho :DiaDanh kèm phân cấp BAO_GOM 0..2 bước và giao với cây trồng nếu có.

        Tách bạch tuyệt đối `origin_plants` (CO_XUAT_XU_TU) với `adapted_plants` (THICH_NGHI_TAI).
        """
        lkeys = [str(k).strip() for k in (location_keys or []) if str(k or "").strip()]
        ckeys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        if not lkeys or (self.driver is None and self.local_index is None):
            return None
        cap = max(1, min(int(limit), 300))
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            rels = self._local_rels()
            _, plant_to_crop = self._local_crop_varieties_index()
            loc_children: dict[str, list[str]] = {}
            for r in rels:
                if r.get("rel_type") != "BAO_GOM":
                    continue
                sk = str(r.get("src_key") or "").strip()
                dk = str(r.get("dst_key") or "").strip()
                if (
                    sk
                    and dk
                    and "DiaDanh" in self._local_entity_labels(emap.get(sk, {}))
                    and "DiaDanh" in self._local_entity_labels(emap.get(dk, {}))
                ):
                    loc_children.setdefault(sk, []).append(dk)

            loc_rows: list[dict[str, Any]] = []
            sub_to_roots: dict[str, list[str]] = {}
            for lk in lkeys[:6]:
                lent = emap.get(lk)
                if not lent or "DiaDanh" not in self._local_entity_labels(lent):
                    continue
                sub_names: list[str] = []
                frontier = [lk]
                seen_loc = {lk}
                sub_to_roots.setdefault(lk, []).append(lk)
                for _d in range(2):
                    nxt: list[str] = []
                    for cur_l in frontier:
                        for ch_l in loc_children.get(cur_l, ()):
                            if ch_l in seen_loc:
                                continue
                            seen_loc.add(ch_l)
                            nxt.append(ch_l)
                            sub_to_roots.setdefault(ch_l, []).append(lk)
                            ch_name = str((emap.get(ch_l) or {}).get("ten") or "").strip()
                            if ch_name:
                                sub_names.append(ch_name)
                    frontier = nxt
                    if not frontier:
                        break
                loc_rows.append({
                    "location_key": lk,
                    "location_name": str(lent.get("ten") or ""),
                    "aliases": [*(lent.get("cach_goi") or []), *(lent.get("aliases") or [])],
                    "sub_locations": sub_names,
                })
            if not loc_rows:
                return None

            crop_filter_names = [
                str((emap.get(ck) or {}).get("ten") or "").strip()
                for ck in ckeys[:6]
                if (emap.get(ck) or {}).get("ten")
            ]
            ckey_set = set(ckeys[:6])
            plant_rows: list[dict[str, Any]] = []
            pest_rows: list[dict[str, Any]] = []
            for r in rels:
                rt = str(r.get("rel_type") or "")
                sk = str(r.get("src_key") or "").strip()
                dk = str(r.get("dst_key") or "").strip()
                if dk not in sub_to_roots:
                    continue
                sent = emap.get(sk, {})
                slbls = self._local_entity_labels(sent)
                sub_ent = emap.get(dk, {})
                if rt in {"CO_XUAT_XU_TU", "THICH_NGHI_TAI"} and any(lb in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lb in slbls):
                    pck = plant_to_crop.get(sk, "")
                    if ckey_set and sk not in ckey_set and pck not in ckey_set:
                        continue
                    plbl = "GiongCay" if "GiongCay" in slbls else ("CayTrong" if "CayTrong" in slbls else "PhanNhomGiong")
                    pc_name = str((emap.get(pck) or {}).get("ten") or "") if pck else ""
                    for root_lk in sub_to_roots[dk]:
                        plant_rows.append({
                            "loc_key": root_lk,
                            "loc_name": str((emap.get(root_lk) or {}).get("ten") or ""),
                            "sub_key": dk,
                            "sub_name": str(sub_ent.get("ten") or ""),
                            "rel_type": rt,
                            "plant_key": sk,
                            "plant_name": str(sent.get("ten") or ""),
                            "plant_label": plbl,
                            "parent_crop_key": pck,
                            "parent_crop_name": pc_name,
                            "quote": str(r.get("quote") or ""),
                            "unit_id": str(r.get("unit_id") or ""),
                        })
                elif rt == "PHAT_SINH_TAI" and "SauBenh" in slbls:
                    for root_lk in sub_to_roots[dk]:
                        pest_rows.append({
                            "pest_key": sk,
                            "pest_name": str(sent.get("ten") or ""),
                            "sub_name": str(sub_ent.get("ten") or ""),
                            "loc_name": str((emap.get(root_lk) or {}).get("ten") or ""),
                        })
            plant_rows = plant_rows[: cap * 2]
            pest_rows = pest_rows[:40]
        else:
            try:
                with self.driver.session(database=self.database) as sess:
                    loc_rows = sess.run(
                        """
                        MATCH (loc:DiaDanh)
                        WHERE coalesce(loc.concept_key, loc.key, loc.entity_key) IN $lkeys
                        OPTIONAL MATCH (loc)-[:BAO_GOM*1..2]->(sub:DiaDanh)
                        RETURN coalesce(loc.concept_key, loc.key, loc.entity_key) AS location_key,
                               coalesce(loc.ten, '') AS location_name,
                               coalesce(loc.cach_goi, []) + coalesce(loc.aliases, []) AS aliases,
                               collect(DISTINCT sub.ten) AS sub_locations
                        """,
                        lkeys=lkeys[:6],
                    ).data()
                    if not loc_rows:
                        return None

                    crop_filter_names = []
                    if ckeys:
                        cf_rows = sess.run(
                            "MATCH (c:CayTrong) WHERE coalesce(c.crop_key, c.key) IN $ckeys RETURN c.ten AS ten",
                            ckeys=ckeys[:6],
                        ).data()
                        crop_filter_names = [str(r["ten"]).strip() for r in cf_rows if r.get("ten")]

                    plant_rows = sess.run(
                        f"""
                        MATCH (loc:DiaDanh)-[:BAO_GOM*0..2]->(sub:DiaDanh)<-[r:CO_XUAT_XU_TU|THICH_NGHI_TAI]-(p)
                        WHERE coalesce(loc.concept_key, loc.key, loc.entity_key) IN $lkeys
                          AND (p:CayTrong OR p:GiongCay OR p:PhanNhomGiong)
                          AND {_REL_SAFE_FILTER}
                        OPTIONAL MATCH (parent:CayTrong)-[:BAO_GOM*1..3]->(p)
                        WITH loc, sub, r, p, head(collect(DISTINCT parent)) AS pc
                        WHERE size($ckeys) = 0
                           OR coalesce(p.crop_key, p.key, '') IN $ckeys
                           OR coalesce(pc.crop_key, pc.key, '') IN $ckeys
                        RETURN coalesce(loc.concept_key, loc.key, loc.entity_key) AS loc_key,
                               coalesce(loc.ten, '') AS loc_name,
                               coalesce(sub.concept_key, sub.key, sub.entity_key) AS sub_key,
                               coalesce(sub.ten, '') AS sub_name,
                               type(r) AS rel_type,
                               coalesce(p.variety_key, p.crop_key, p.key, '') AS plant_key,
                               coalesce(p.ten, '') AS plant_name,
                               CASE WHEN p:GiongCay THEN 'GiongCay' WHEN p:CayTrong THEN 'CayTrong' ELSE 'PhanNhomGiong' END AS plant_label,
                               coalesce(pc.crop_key, '') AS parent_crop_key,
                               coalesce(pc.ten, '') AS parent_crop_name,
                               coalesce(r.quote, '') AS quote,
                               coalesce(r.unit_id, '') AS unit_id
                        LIMIT $cap
                        """,
                        lkeys=lkeys[:6],
                        ckeys=ckeys[:6],
                        cap=cap * 2,
                    ).data()

                    pest_rows = sess.run(
                        f"""
                        MATCH (loc:DiaDanh)-[:BAO_GOM*0..2]->(sub:DiaDanh)<-[r:PHAT_SINH_TAI]-(sb:SauBenh)
                        WHERE coalesce(loc.concept_key, loc.key, loc.entity_key) IN $lkeys
                          AND {_REL_SAFE_FILTER}
                        RETURN DISTINCT coalesce(sb.concept_key, sb.key, '') AS pest_key,
                               coalesce(sb.ten, '') AS pest_name,
                               coalesce(sub.ten, '') AS sub_name,
                               coalesce(loc.ten, '') AS loc_name
                        LIMIT 40
                        """,
                        lkeys=lkeys[:6],
                    ).data()
            except _NEO4J_SAFE_ERRORS:
                return None

        locations = [
            {
                "location_key": str(r.get("location_key") or "").strip(),
                "location_name": str(r.get("location_name") or "").strip(),
                "aliases": list(dict.fromkeys(str(a).strip() for a in (r.get("aliases") or []) if str(a or "").strip())),
                "sub_locations": sorted(dict.fromkeys(str(s).strip() for s in (r.get("sub_locations") or []) if str(s or "").strip()), key=norm_vi_key),
            }
            for r in loc_rows
            if r.get("location_key") and r.get("location_name")
        ]
        origin_plants: list[dict[str, Any]] = []
        adapted_plants: list[dict[str, Any]] = []
        seen_origin: set[str] = set()
        seen_adapted: set[str] = set()
        for r in plant_rows:
            pk = str(r.get("plant_key") or "").strip()
            pn = str(r.get("plant_name") or "").strip()
            if not pk or not pn:
                continue
            item = {
                "plant_key": pk,
                "plant_name": pn,
                "plant_label": str(r.get("plant_label") or "GiongCay"),
                "parent_crop_key": str(r.get("parent_crop_key") or ""),
                "parent_crop_name": str(r.get("parent_crop_name") or ""),
                "loc_key": str(r.get("loc_key") or ""),
                "loc_name": str(r.get("loc_name") or ""),
                "sub_location_key": str(r.get("sub_key") or ""),
                "sub_location_name": str(r.get("sub_name") or ""),
                "quote": str(r.get("quote") or ""),
                "unit_id": str(r.get("unit_id") or ""),
            }
            if str(r.get("rel_type") or "") == "CO_XUAT_XU_TU":
                if pk not in seen_origin and len(origin_plants) < cap:
                    seen_origin.add(pk)
                    origin_plants.append(item)
            else:
                if pk not in seen_adapted and len(adapted_plants) < cap:
                    seen_adapted.add(pk)
                    adapted_plants.append(item)

        origin_plants.sort(key=lambda x: (0 if x["plant_label"] == "GiongCay" else 1, norm_vi_key(x["plant_name"])))
        adapted_plants.sort(key=lambda x: (0 if x["plant_label"] == "GiongCay" else 1, norm_vi_key(x["plant_name"])))
        pest_occurrences = [
            {
                "pest_key": str(r.get("pest_key") or ""),
                "pest_name": str(r.get("pest_name") or ""),
                "sub_location_name": str(r.get("sub_name") or ""),
                "loc_name": str(r.get("loc_name") or ""),
            }
            for r in pest_rows
            if r.get("pest_key") and r.get("pest_name")
        ]
        return {
            "locations": locations,
            "crop_filter_names": crop_filter_names,
            "origin_plants": origin_plants,
            "adapted_plants": adapted_plants,
            "pest_occurrences": pest_occurrences,
        }

    def get_author_member_plants(
        self,
        author_keys: list[str],
        *,
        crop_keys: list[str] | None = None,
        pest_keys: list[str] | None = None,
        limit: int = 200,
    ) -> dict[str, Any] | None:
        """Truy xuất nghịch đảo cho :TacGiaDonVi kèm phân cấp trung tâm trực thuộc và giao với cây trồng / sâu bệnh nếu có."""
        akeys = [str(k).strip() for k in (author_keys or []) if str(k or "").strip()]
        ckeys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        pkeys = [str(k).strip() for k in (pest_keys or []) if str(k or "").strip()]
        if self.driver is None or not akeys:
            return None
        cap = max(1, min(int(limit), 300))
        try:
            with self.driver.session(database=self.database) as sess:
                auth_rows = sess.run(
                    """
                    MATCH (a:TacGiaDonVi)
                    WHERE coalesce(a.concept_key, a.key, a.entity_key) IN $akeys
                    OPTIONAL MATCH (a)-[:BAO_GOM*1..2]->(sub:TacGiaDonVi)
                    RETURN coalesce(a.concept_key, a.key, a.entity_key) AS author_key,
                           coalesce(a.ten, '') AS author_name,
                           collect(DISTINCT sub.ten) AS sub_authors
                    """,
                    akeys=akeys[:6],
                ).data()
                if not auth_rows:
                    return None

                crop_filter_names: list[str] = []
                if ckeys:
                    cf_rows = sess.run(
                        "MATCH (c:CayTrong) WHERE coalesce(c.crop_key, c.key) IN $ckeys RETURN c.ten AS ten",
                        ckeys=ckeys[:6],
                    ).data()
                    crop_filter_names = [str(r["ten"]).strip() for r in cf_rows if r.get("ten")]

                pest_filter_names: list[str] = []
                if pkeys:
                    pf_rows = sess.run(
                        "MATCH (sb:SauBenh) WHERE coalesce(sb.concept_key, sb.key, sb.entity_key) IN $pkeys RETURN sb.ten AS ten",
                        pkeys=pkeys[:6],
                    ).data()
                    pest_filter_names = [str(r["ten"]).strip() for r in pf_rows if r.get("ten")]

                bred_rows = sess.run(
                    f"""
                    MATCH (a:TacGiaDonVi)-[:BAO_GOM*0..2]->(sub:TacGiaDonVi)<-[r:DUOC_CHON_TAO_BOI]-(p)
                    WHERE coalesce(a.concept_key, a.key, a.entity_key) IN $akeys
                      AND (p:CayTrong OR p:GiongCay OR p:PhanNhomGiong)
                      AND coalesce(a.source_quarantined, false) = false
                      AND coalesce(sub.source_quarantined, false) = false
                      AND coalesce(p.source_quarantined, false) = false
                      AND {_REL_SAFE_FILTER}
                    OPTIONAL MATCH (parent:CayTrong)-[:BAO_GOM*1..3]->(p)
                    WITH a, sub, r, p, head(collect(DISTINCT parent)) AS pc
                    WHERE size($ckeys) = 0
                       OR coalesce(p.crop_key, p.key, '') IN $ckeys
                       OR coalesce(pc.crop_key, pc.key, '') IN $ckeys
                    RETURN DISTINCT coalesce(a.concept_key, a.key, a.entity_key) AS author_key,
                           coalesce(a.ten, '') AS author_name,
                           coalesce(sub.concept_key, sub.key, sub.entity_key) AS sub_author_key,
                           coalesce(sub.ten, '') AS sub_author_name,
                           coalesce(p.variety_key, p.crop_key, p.key, '') AS plant_key,
                           coalesce(p.ten, '') AS plant_name,
                           CASE WHEN p:GiongCay THEN 'GiongCay' WHEN p:CayTrong THEN 'CayTrong' ELSE 'PhanNhomGiong' END AS plant_label,
                           coalesce(pc.crop_key, '') AS parent_crop_key,
                           coalesce(pc.ten, '') AS parent_crop_name,
                           coalesce(r.quote, '') AS quote,
                           coalesce(r.unit_id, '') AS unit_id
                    LIMIT $cap
                    """,
                    akeys=akeys[:6],
                    ckeys=ckeys[:6],
                    cap=cap,
                ).data()

                resistant_keys: set[str] = set()
                susceptible_keys: set[str] = set()
                if pkeys and bred_rows:
                    bkeys = list(dict.fromkeys(str(r.get("plant_key") or "").strip() for r in bred_rows if r.get("plant_key")))
                    pr_rows = sess.run(
                        f"""
                        MATCH (p)-[pr:KHANG|BI_HAI_BOI]->(sb:SauBenh)
                        WHERE coalesce(p.variety_key, p.crop_key, p.key, '') IN $bkeys
                          AND coalesce(sb.concept_key, sb.key, sb.entity_key) IN $pkeys
                          AND coalesce(p.source_quarantined, false) = false
                          AND coalesce(sb.source_quarantined, false) = false
                          AND {_rel_safe_filter("pr")}
                        RETURN DISTINCT coalesce(p.variety_key, p.crop_key, p.key, '') AS plant_key,
                               type(pr) AS rel_type
                        """,
                        bkeys=bkeys[:200],
                        pkeys=pkeys[:6],
                    ).data()
                    for pr in pr_rows:
                        pk_r = str(pr.get("plant_key") or "").strip()
                        rt_r = str(pr.get("rel_type") or "")
                        if not pk_r:
                            continue
                        if rt_r == "KHANG":
                            resistant_keys.add(pk_r)
                        elif rt_r == "BI_HAI_BOI":
                            susceptible_keys.add(pk_r)
        except _NEO4J_SAFE_ERRORS:
            return None

        authors = [
            {
                "author_key": str(r.get("author_key") or "").strip(),
                "author_name": str(r.get("author_name") or "").strip(),
                "sub_authors": sorted(dict.fromkeys(str(s).strip() for s in (r.get("sub_authors") or []) if str(s or "").strip()), key=norm_vi_key),
            }
            for r in auth_rows
            if r.get("author_key") and r.get("author_name")
        ]
        bred_plants: list[dict[str, Any]] = []
        seen_pk: set[str] = set()
        for r in bred_rows:
            pk = str(r.get("plant_key") or "").strip()
            pn = str(r.get("plant_name") or "").strip()
            if not pk or not pn or pk in seen_pk:
                continue
            seen_pk.add(pk)
            bred_plants.append({
                "plant_key": pk,
                "plant_name": pn,
                "plant_label": str(r.get("plant_label") or "GiongCay"),
                "parent_crop_key": str(r.get("parent_crop_key") or ""),
                "parent_crop_name": str(r.get("parent_crop_name") or ""),
                "author_key": str(r.get("author_key") or ""),
                "author_name": str(r.get("author_name") or ""),
                "sub_author_key": str(r.get("sub_author_key") or ""),
                "sub_author_name": str(r.get("sub_author_name") or ""),
                "quote": str(r.get("quote") or ""),
                "unit_id": str(r.get("unit_id") or ""),
            })
        bred_plants.sort(key=lambda x: (0 if x["plant_label"] == "GiongCay" else 1, norm_vi_key(x["plant_name"])))
        resistant_plants = [p for p in bred_plants if p["plant_key"] in resistant_keys] if pkeys else []
        susceptible_plants = [p for p in bred_plants if p["plant_key"] in susceptible_keys and p["plant_key"] not in resistant_keys] if pkeys else []
        return {
            "authors": authors,
            "crop_filter_names": crop_filter_names,
            "pest_filter_names": pest_filter_names,
            "pest_keys": pkeys,
            "bred_plants": bred_plants,
            "resistant_plants": resistant_plants,
            "susceptible_plants": susceptible_plants,
        }

    def find_inverse_concept_entities(
        self,
        query: str,
        *,
        labels: tuple[str, ...] = (
            "DieuKienMoiTruong",
            "CongDungSanPham",
            "TrieuChung",
            "TaiNguyenGen",
            "BoPhanCay",
            "GiaiDoanSinhTruong",
        ),
        allow_single_env: bool = True,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        """Tìm chính xác thực thể khái niệm nhiều từ (>= 2 tiếng; hoặc 1 tiếng :DieuKienMoiTruong có deg >= 5) cho truy vấn nghịch đảo an toàn."""
        if not (query or "").strip() or not labels:
            return []
        qn = norm_vi_key(query)
        qn_folded = fold_text(qn)
        sym_ctx_cues = (
            "triệu chứng", "trieu chung",
            "bệnh gì", "benh gi",
            "dấu hiệu", "dau hieu",
            "biểu hiện", "bieu hien",
            "sâu gì", "sau gi",
            "sâu nào", "sau nao",
            "do sâu", "do sau",
            "do bệnh", "do benh",
            "bị con gì", "bi con gi",
            "côn trùng gì", "con trung gi",
        )
        sym_ctx = any(k in qn or k in qn_folded for k in sym_ctx_cues)
        extra_sym_stops = {
            "triệu", "chứng", "bệnh", "dấu", "hiệu", "biểu", "hiện",
            "của", "làm", "gây", "bị", "là", "gì",
            "sâu", "do", "con", "côn", "trùng", "nào",
        }
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            candidates: list[dict[str, Any]] = []
            q_tokens = set(re.findall(r"[^\W_]+", qn, re.UNICODE))
            uni_stops_local = {
                "hãy", "của", "và", "trong", "với", "những", "như", "thế", "nào", "có", "được",
                "không", "là", "cho", "tôi", "biết", "giữa", "cần", "nên", "trên", "tại", "theo",
                "về", "để", "khi", "các", "loại", "cây", "trồng", "giống", "chịu", "tốt", "thích",
                "hợp", "phù", "gì", "sao", "ở", "ra", "vào", "hay", "nhất", "hơn", "một", "số",
            }
            matched_crop_tokens: set[str] = set()
            q_has_accents_local = bool(_VI_DIACRITIC_RE_EXP.search(query or ""))
            for ent_c in emap.values():
                if not _is_local_rel_and_unit_safe(ent_c):
                    continue
                lbls_c = set(self._local_entity_labels(ent_c))
                if not (lbls_c & {"CayTrong", "GiongCay"}):
                    continue
                for surf_c in [str(ent_c.get("ten") or ""), *(str(a) for a in (ent_c.get("cach_goi") or ent_c.get("aliases") or []))]:
                    sfn_c = norm_vi_key(surf_c)
                    sfn_core = re.sub(r"^(?:cây|giống)\s+", "", sfn_c).strip()
                    for cand_sf in (sfn_c, sfn_core):
                        if not cand_sf:
                            continue
                        cand_fold = fold_text(cand_sf)
                        if re.search(rf"(?<!\w){re.escape(cand_sf)}(?!\w)", qn) or (
                            (not q_has_accents_local or len(cand_sf.split()) >= 2)
                            and match_unaccented_window(cand_sf, qn) is not None
                        ) or (
                            not q_has_accents_local and cand_fold and re.search(rf"(?<!\w){re.escape(cand_fold)}(?!\w)", qn_folded)
                        ):
                            matched_crop_tokens.update(re.findall(r"[^\W_]+", sfn_c, re.UNICODE))
            sym_stops_local = uni_stops_local | extra_sym_stops
            sym_stops_folded = {fold_text(w) for w in sym_stops_local}
            matched_crop_folded = {fold_text(w) for w in matched_crop_tokens}
            symptom_query_tokens = {
                w for w in (q_tokens - matched_crop_tokens)
                if len(w) >= 2 and w not in sym_stops_local and fold_text(w) not in matched_crop_folded
            }
            unaccented_q_folded_tokens = {
                fold_text(w) for w in symptom_query_tokens
                if not _VI_DIACRITIC_RE_EXP.search(w)
            }
            symptom_query_folded = {fold_text(w) for w in symptom_query_tokens} - sym_stops_folded
            uni_stops_folded = {fold_text(w) for w in uni_stops_local}
            for ek, ent in emap.items():
                if not _is_local_rel_and_unit_safe(ent):
                    continue
                lbl = str(ent.get("sub_label") or ent.get("label") or "")
                if lbl not in labels:
                    continue
                deg_i = int(ent.get("degree") or 0)
                if lbl in {"GiaiDoanSinhTruong", "BoPhanCay"} and deg_i <= 0:
                    continue
                if lbl in {"GiaiDoanSinhTruong", "BoPhanCay"} and norm_vi_key(str(ent.get("ten") or "")) in {"trồng cây", "chăm sóc", "cây"}:
                    continue
                surfaces = [str(ent.get("ten") or ""), *(str(a) for a in (ent.get("cach_goi") or ent.get("aliases") or []))]
                best = 0.0
                best_hit_n = 0
                for surface in surfaces:
                    sn = norm_vi_key(surface)
                    sn_fold = fold_text(sn)
                    n_w = len(sn.split())
                    single_env_ok = (
                        allow_single_env
                        and lbl == "DieuKienMoiTruong"
                        and n_w == 1
                        and len(sn) >= 3
                        and sn not in uni_stops_local
                        and sn_fold not in uni_stops_folded
                        and deg_i >= 5
                    )
                    exact_surf_hit = False
                    if (
                        (n_w >= 2 or single_env_ok)
                        and sn
                        and (
                            re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", qn)
                            or (n_w >= 2 and match_unaccented_window(sn, qn) is not None)
                            or (not q_has_accents_local and sn_fold and re.search(rf"(?<!\w){re.escape(sn_fold)}(?!\w)", qn_folded))
                        )
                    ):
                        exact_surf_hit = True
                    if exact_surf_hit:
                        best = 1.0
                        if lbl == "TrieuChung":
                            st_ex_all = {w for w in re.findall(r"[^\W_]+", sn, re.UNICODE) if len(w) >= 2}
                            st_ex_clean = {w for w in st_ex_all if w not in sym_stops_local}
                            st_ex = st_ex_clean if len(st_ex_clean) >= 2 else st_ex_all
                            st_ex_hits = sum(
                                1 for w in st_ex
                                if w in symptom_query_tokens
                                or (
                                    (not q_has_accents_local and fold_text(w) in symptom_query_folded)
                                    or fold_text(w) in unaccented_q_folded_tokens
                                )
                            )
                            best_hit_n = max(best_hit_n, st_ex_hits or len(st_ex))
                        else:
                            best_hit_n = max(best_hit_n, n_w)
                    if lbl == "TrieuChung":
                        st_all = {w for w in re.findall(r"[^\W_]+", sn, re.UNICODE) if len(w) >= 2}
                        st_clean = {w for w in st_all if w not in sym_stops_local}
                        st = st_clean if len(st_clean) >= 2 else st_all
                        if len(st) >= 2:
                            hit_n = sum(
                                1 for w in st
                                if w in symptom_query_tokens
                                or (
                                    (not q_has_accents_local and fold_text(w) in symptom_query_folded)
                                    or fold_text(w) in unaccented_q_folded_tokens
                                )
                            )
                            overlap_ratio = hit_n / len(st)
                            if (
                                hit_n >= 2
                                and (overlap_ratio >= 0.75 or (sym_ctx and overlap_ratio >= 0.5))
                                and (overlap_ratio > best or (overlap_ratio == best and hit_n > best_hit_n))
                            ):
                                best = overlap_ratio
                                best_hit_n = hit_n
                if best >= 1.0 or (lbl == "TrieuChung" and best >= (0.5 if sym_ctx else 0.75)):
                    als = list(dict.fromkeys(str(a).strip() for a in (ent.get("cach_goi") or ent.get("aliases") or []) if str(a or "").strip()))
                    is_exact = best >= 1.0
                    if lbl == "TrieuChung":
                        tier = (
                            2
                            if (
                                (best >= 0.70 and best_hit_n >= 4)
                                or (is_exact and best_hit_n >= max(2, int(0.7 * max(1, len(symptom_query_tokens)))))
                            )
                            else (1 if is_exact else 0)
                        )
                    else:
                        tier = 2 if is_exact else 0
                    candidates.append({
                        "entity_key": ek,
                        "ten": str(ent.get("ten") or ""),
                        "label": lbl,
                        "cach_goi": als,
                        "degree": deg_i,
                        "match_score": best,
                        "exact_match": is_exact,
                        "_tier": tier,
                        "_hit_n": best_hit_n,
                    })
            max_sym_hits = max(
                (int(c.get("_hit_n") or 0) for c in candidates if c["label"] == "TrieuChung"),
                default=0,
            )
            if any(
                c["label"] == "TrieuChung"
                and c["exact_match"]
                and int(c.get("_hit_n") or 0) >= max_sym_hits
                and int(c.get("_hit_n") or 0) >= max(2, int(0.7 * max(1, len(symptom_query_tokens))))
                for c in candidates
            ):
                candidates = [c for c in candidates if c["label"] != "TrieuChung" or c["exact_match"]]
            candidates.sort(
                key=lambda x: (
                    -int(x.get("_tier") or 0),
                    -int(x.get("_hit_n") or 0),
                    -round(float(x.get("match_score") or 0.0), 4),
                    -int(x.get("degree") or 0),
                    x["entity_key"],
                )
            )
            return [
                {k: v for k, v in c.items() if k not in {"_tier", "_hit_n"}}
                for c in candidates[:max(1, int(limit))]
            ]
        if self.driver is None:
            return []
        raw_words = [w for w in re.findall(r"[^\W_]+(?:-[^\W_]+)*", qn, re.UNICODE) if len(w) >= 1]
        uni_stops_inv = {
            "hãy", "của", "và", "trong", "với", "những", "như", "thế", "nào", "có", "được",
            "không", "là", "cho", "tôi", "biết", "giữa", "cần", "nên", "trên", "tại", "theo",
            "về", "để", "khi", "các", "loại", "cây", "trồng", "giống", "chịu", "tốt", "thích",
            "hợp", "phù", "gì", "sao", "ở", "ra", "vào", "hay", "nhất", "hơn", "một", "số",
        }
        cand_terms: list[str] = []
        seen_c: set[str] = set()
        min_span = 1 if (allow_single_env and "DieuKienMoiTruong" in labels) else 2
        for span_len in range(min(10, len(raw_words)), min_span - 1, -1):
            for idx in range(len(raw_words) - span_len + 1):
                if span_len == 1:
                    w = raw_words[idx]
                    if len(w) < 3 or w in uni_stops_inv:
                        continue
                term = " ".join(raw_words[idx : idx + span_len])
                if term not in seen_c:
                    seen_c.add(term)
                    cand_terms.append(term)
        if not cand_terms:
            return []
        allowed = set(labels)
        label_clauses = " OR ".join(f"n:{lbl}" for lbl in labels if lbl.isidentifier())
        if not label_clauses:
            return []
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (n)
                    WHERE ({label_clauses})
                      AND (
                        toLower(coalesce(n.ten, '')) IN $terms
                        OR any(a IN (coalesce(n.cach_goi, []) + coalesce(n.aliases, [])) WHERE toLower(a) IN $terms)
                      )
                    WITH n,
                         labels(n) AS nhan,
                         coalesce(n.concept_key, n.key, n.entity_key) AS entity_key,
                         coalesce(n.ten, '') AS ten,
                         coalesce(n.cach_goi, []) + coalesce(n.aliases, []) AS cach_goi,
                         count {{ (n)--() }} AS deg,
                         size(coalesce(n.ten, '')) AS ten_len
                    ORDER BY ten_len DESC, deg DESC
                    RETURN nhan, entity_key, ten, cach_goi, deg
                    LIMIT 24
                    """,
                    terms=cand_terms[:240],
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        matched: list[tuple[int, int, int, dict[str, Any]]] = []
        for r in rows:
            ek = str(r.get("entity_key") or "").strip()
            lbls = [lbl for lbl in (r.get("nhan") or []) if lbl in allowed]
            if not ek or not lbls:
                continue
            lbl = lbls[0]
            deg_i = int(r.get("deg") or 0)
            ten = str(r.get("ten") or ek).strip()
            if lbl in {"GiaiDoanSinhTruong", "BoPhanCay"} and deg_i <= 0:
                continue
            if lbl in {"GiaiDoanSinhTruong", "BoPhanCay"} and norm_vi_key(ten) in {"trồng cây", "chăm sóc", "cây"}:
                continue
            als = list(dict.fromkeys(str(a).strip() for a in (r.get("cach_goi") or []) if str(a or "").strip()))
            best_len = 0
            best_span: tuple[int, int] | None = None
            for sf in [ten, *als]:
                sfn = norm_vi_key(sf)
                n_w = len(sfn.split())
                if n_w < 2 and not (
                    allow_single_env
                    and lbl == "DieuKienMoiTruong"
                    and n_w == 1
                    and len(sfn) >= 3
                    and sfn not in uni_stops_inv
                    and deg_i >= 5
                ):
                    continue
                m = re.search(rf"(?<!\w){re.escape(sfn)}(?!\w)", qn)
                if m and len(sfn) > best_len:
                    best_len = len(sfn)
                    best_span = (m.start(), m.end())
            if best_span is not None:
                matched.append((
                    best_len,
                    deg_i,
                    best_span[0],
                    {
                        "entity_key": ek,
                        "label": lbl,
                        "ten": ten,
                        "cach_goi": als,
                        "degree": deg_i,
                        "_span": best_span,
                    },
                ))
        matched.sort(key=lambda t: (-t[0], -t[1], t[2]))
        kept: list[dict[str, Any]] = []
        accepted: list[tuple[int, int, str, int]] = []
        for _ln, dg, _st, item in matched:
            st, en = item["_span"]
            lbl_i = str(item.get("label") or "")
            if any(
                not (en <= a_st or st >= a_en)
                and not (lbl_i == a_lbl and dg > a_dg)
                for a_st, a_en, a_lbl, a_dg in accepted
            ):
                continue
            accepted.append((st, en, lbl_i, dg))
            kept.append({k: v for k, v in item.items() if k != "_span"})
            if len(kept) >= limit:
                break

        # Token-set fallback for inverted Vietnamese :TrieuChung phrases & host-crop insertion
        sym_stops = uni_stops_inv | extra_sym_stops
        q_sym_toks = list(
            dict.fromkeys(
                w for w in raw_words
                if len(w) >= 2 and w not in sym_stops and "-" not in w
            )
        )
        matched_crop_toks: set[str] = set()
        if "TrieuChung" in allowed and sym_ctx and q_sym_toks:
            crop_terms = list(dict.fromkeys(
                [w for w in raw_words if len(w) >= 2 and w not in sym_stops] + cand_terms[:240]
            ))
            if crop_terms:
                try:
                    with self.driver.session(database=self.database) as sess:
                        c_rows = sess.run(
                            """
                            MATCH (c:CayTrong)
                            WHERE toLower(coalesce(c.ten, '')) IN $terms
                               OR replace(toLower(coalesce(c.ten, '')), 'cây ', '') IN $terms
                               OR any(a IN (coalesce(c.cach_goi, []) + coalesce(c.aliases, [])) WHERE toLower(a) IN $terms)
                            RETURN coalesce(c.ten, '') AS ten,
                                   coalesce(c.cach_goi, []) + coalesce(c.aliases, []) AS cach_goi
                            """,
                            terms=crop_terms[:260],
                        ).data()
                except _NEO4J_SAFE_ERRORS:
                    c_rows = []
                for cr in c_rows:
                    for sf in [cr.get("ten"), *(cr.get("cach_goi") or [])]:
                        sfn = norm_vi_key(str(sf or ""))
                        sfn_core = re.sub(r"^(?:cây|giống)\s+", "", sfn).strip()
                        if any(cand and re.search(rf"(?<!\w){re.escape(cand)}(?!\w)", qn) for cand in (sfn, sfn_core)):
                            matched_crop_toks.update(
                                w for w in re.findall(r"[^\W_]+", sfn, re.UNICODE) if len(w) >= 2
                            )
        if matched_crop_toks:
            q_sym_toks = [w for w in q_sym_toks if w not in matched_crop_toks]
        q_sym_set = set(q_sym_toks)
        exact_sym_covers_query = any(
            str(x.get("label") or "") == "TrieuChung"
            and len(
                {w for w in re.findall(r"[^\W_]+", norm_vi_key(str(x.get("ten") or "")), re.UNICODE) if len(w) >= 2 and w not in sym_stops}
                & q_sym_set
            ) >= max(2, int(0.7 * max(1, len(q_sym_set))))
            for x in kept
        )
        if not exact_sym_covers_query and "TrieuChung" in allowed and sym_ctx and len(q_sym_toks) >= 2:
            try:
                with self.driver.session(database=self.database) as sess:
                    s_rows = sess.run(
                        """
                        MATCH (n:TrieuChung)
                        WHERE count { (n)--() } >= 1
                          AND size([t IN $q_tokens WHERE toLower(coalesce(n.ten, '')) CONTAINS t]) >= 2
                        WITH n,
                             size([t IN $q_tokens WHERE toLower(coalesce(n.ten, '')) CONTAINS t]) AS hit_cnt,
                             count { (n)--() } AS deg
                        ORDER BY hit_cnt DESC, deg DESC, size(coalesce(n.ten, '')) DESC
                        RETURN coalesce(n.concept_key, n.key, n.entity_key) AS entity_key,
                               coalesce(n.ten, '') AS ten,
                               coalesce(n.cach_goi, []) + coalesce(n.aliases, []) AS cach_goi,
                               deg
                        LIMIT 30
                        """,
                        q_tokens=q_sym_toks[:16],
                    ).data()
            except _NEO4J_SAFE_ERRORS:
                s_rows = []
            scored_syms: list[tuple[int, int, float, int, dict[str, Any]]] = []
            for sr in s_rows:
                sek = str(sr.get("entity_key") or "").strip()
                sten = str(sr.get("ten") or "").strip()
                if not sek or not sten:
                    continue
                sn_all = [
                    w for w in re.findall(r"[^\W_]+", norm_vi_key(sten), re.UNICODE)
                    if len(w) >= 2
                ]
                sn_clean = [w for w in sn_all if w not in sym_stops]
                sn_toks = sn_clean if len(sn_clean) >= 2 else sn_all
                if not sn_toks:
                    continue
                sn_set = set(sn_toks)
                hit_n = len(q_sym_set & sn_set)
                overlap_ratio = hit_n / max(1, len(sn_set))
                if hit_n >= 2 and overlap_ratio >= 0.5:
                    scored_syms.append((
                        1 if overlap_ratio >= 0.70 else 0,
                        hit_n,
                        overlap_ratio,
                        -len(sten),
                        {
                            "entity_key": sek,
                            "label": "TrieuChung",
                            "ten": sten,
                            "cach_goi": list(dict.fromkeys(str(a).strip() for a in (sr.get("cach_goi") or []) if str(a or "").strip())),
                            "degree": int(sr.get("deg") or 0),
                        },
                    ))
            scored_syms.sort(key=lambda t: (-t[0], -t[1], -t[2], -t[3]))
            if scored_syms:
                best_sym_hits = scored_syms[0][1]
                kept_non_short_sym = [
                    x for x in kept
                    if str(x.get("label") or "") != "TrieuChung"
                    or len(
                        {w for w in re.findall(r"[^\W_]+", norm_vi_key(str(x.get("ten") or "")), re.UNICODE) if len(w) >= 2 and w not in sym_stops}
                        & q_sym_set
                    ) >= best_sym_hits
                ]
                seen_sym_ek = {str(x.get("entity_key") or "") for x in kept_non_short_sym}
                high_cov_syms = [
                    s_item for _tier, _hn, _ov, _nl, s_item in scored_syms
                    if _tier == 1 and s_item["entity_key"] not in seen_sym_ek
                ]
                other_syms = [
                    s_item for _tier, _hn, _ov, _nl, s_item in scored_syms
                    if _tier == 0 and s_item["entity_key"] not in seen_sym_ek
                ]
                kept = [*high_cov_syms, *kept_non_short_sym, *other_syms][:limit]
        return kept

    def get_concept_linked_entities(
        self,
        concept_keys: list[str],
        *,
        crop_keys: list[str] | None = None,
        limit: int = 120,
    ) -> dict[str, Any] | None:
        """Truy xuất nghịch đảo thống nhất cho :TaiNguyenGen, :BoPhanCay, :GiaiDoanSinhTruong (kèm fact canh tác nếu là giai đoạn)."""
        ckeys = [str(k).strip() for k in (concept_keys or []) if str(k or "").strip()]
        filt_crops = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        if self.driver is None or not ckeys:
            return None
        cap = max(1, min(int(limit), 200))
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (t)
                    WHERE coalesce(t.source_quarantined, false) = false
                      AND coalesce(t.concept_key, t.key, t.entity_key) IN $ckeys
                      AND (t:TaiNguyenGen OR t:BoPhanCay OR t:GiaiDoanSinhTruong)
                    OPTIONAL MATCH (p)-[r:CO_TAI_NGUYEN_GEN|CO_BO_PHAN|CO_GIAI_DOAN|BAO_GOM]-(t)
                    WHERE r IS NULL OR {_REL_SAFE_FILTER}
                    OPTIONAL MATCH (parent:CayTrong)-[:BAO_GOM*1..3]->(p)
                    WITH t, p, r, parent
                    WHERE (r IS NULL OR {_REL_SAFE_FILTER})
                      AND (p IS NULL OR coalesce(p.source_quarantined, false) = false)
                      AND (size($crop_keys) = 0 OR p IS NULL OR p:CayTrong OR p:PhanNhomGiong
                           OR coalesce(p.crop_key, p.key, '') IN $crop_keys
                           OR coalesce(parent.crop_key, parent.key, '') IN $crop_keys)
                    WITH t, p, r, parent
                    WHERE p IS NULL OR NOT coalesce(p.concept_key, p.key, p.entity_key, '') IN $ckeys
                    RETURN coalesce(t.concept_key, t.key, t.entity_key) AS concept_key,
                           [lbl IN labels(t) WHERE lbl IN ['TaiNguyenGen', 'BoPhanCay', 'GiaiDoanSinhTruong']][0] AS concept_label,
                           coalesce(t.ten, '') AS concept_name,
                           type(r) AS rel_type,
                           coalesce(p.variety_key, p.crop_key, p.concept_key, p.key, p.entity_key, '') AS linked_key,
                           coalesce(p.ten, '') AS linked_name,
                           CASE
                             WHEN p IS NULL THEN ''
                             WHEN p:GiongCay THEN 'GiongCay'
                             WHEN p:CayTrong THEN 'CayTrong'
                             WHEN p:PhanNhomGiong THEN 'PhanNhomGiong'
                             WHEN p:PhanLoaiSinhHoc THEN 'PhanLoaiSinhHoc'
                             WHEN p:BoPhanCay THEN 'BoPhanCay'
                             WHEN p:GiaiDoanSinhTruong THEN 'GiaiDoanSinhTruong'
                             WHEN p:TaiNguyenGen THEN 'TaiNguyenGen'
                             ELSE head(labels(p))
                           END AS linked_label
                    LIMIT $cap
                    """,
                    ckeys=ckeys[:6],
                    crop_keys=filt_crops[:6],
                    cap=cap,
                ).data()
                stage_facts: list[dict[str, Any]] = []
                stage_names = [
                    str(r.get("concept_name") or "").strip()
                    for r in rows
                    if r.get("concept_label") == "GiaiDoanSinhTruong" and r.get("concept_name")
                ]
                if stage_names:
                    sn_uniq = list(dict.fromkeys(stage_names))[:4]
                    sf_rows = sess.run(
                        """
                        MATCH (f:BuocCanhTac)
                        WHERE coalesce(f.source_quarantined, false) = false
                          AND any(sn IN $sn_list WHERE toLower(coalesce(f.stage_name, '') + ' ' + coalesce(f.summary, '')) CONTAINS toLower(sn))
                        RETURN coalesce(f.fact_id, '') AS fact_id,
                               coalesce(f.subject_name, '') AS subject_name,
                               coalesce(f.stage_name, '') AS stage,
                               coalesce(f.summary, f.raw_value, '') AS summary
                        LIMIT 8
                        """,
                        sn_list=sn_uniq,
                    ).data()
                    stage_facts = [
                        {
                            "subject_name": str(sr.get("subject_name") or "").strip(),
                            "stage": str(sr.get("stage") or "").strip(),
                            "summary": str(sr.get("summary") or "").strip(),
                        }
                        for sr in sf_rows
                        if sr.get("summary")
                    ]
        except _NEO4J_SAFE_ERRORS:
            return None
        if not rows:
            return None
        concepts_map: dict[str, dict[str, str]] = {}
        linked: list[dict[str, str]] = []
        seen_link: set[tuple[str, str, str]] = set()
        for r in rows:
            tk = str(r.get("concept_key") or "").strip()
            tl = str(r.get("concept_label") or "").strip()
            tn = str(r.get("concept_name") or "").strip()
            if tk and tn and tk not in concepts_map:
                concepts_map[tk] = {"concept_key": tk, "concept_label": tl, "concept_name": tn}
            lk = str(r.get("linked_key") or "").strip()
            ln = str(r.get("linked_name") or "").strip()
            ll = str(r.get("linked_label") or "").strip()
            rt = str(r.get("rel_type") or "").strip()
            if not lk or not ln or not rt:
                continue
            if filt_crops and ll == "CayTrong" and lk not in filt_crops:
                continue
            sig = (lk, rt, tk)
            if sig in seen_link:
                continue
            seen_link.add(sig)
            linked.append({
                "concept_key": tk,
                "concept_label": tl,
                "concept_name": tn,
                "rel_type": rt,
                "linked_key": lk,
                "linked_name": ln,
                "linked_label": ll,
            })
        if not linked and not stage_facts:
            return None
        return {
            "concepts": list(concepts_map.values()),
            "linked_entities": linked,
            "stage_facts": stage_facts,
        }

    def get_direct_typed_edges(
        self,
        entity_keys: list[str],
        rel_types: list[str],
        *,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Lấy trực tiếp các cạnh hiếm/chuyên biệt chạm vào thực thể đích (không bị cắt bởi hub cap 50 cạnh)."""
        ekeys = [str(k).strip() for k in (entity_keys or []) if str(k or "").strip()]
        rtypes = [str(r).strip() for r in (rel_types or []) if str(r or "").strip() and str(r).isidentifier()]
        if not ekeys or not rtypes:
            return []
        if self.driver is None and self.local_index is not None:
            allowed = set(rtypes)
            out = []
            for r in self._local_rels():
                sk, dk, rt = str(r.get("src_key") or ""), str(r.get("dst_key") or ""), str(r.get("rel_type") or "")
                if rt not in allowed or not ({sk, dk} & set(ekeys)):
                    continue
                src, dst = self._local_entity_map().get(sk, {}), self._local_entity_map().get(dk, {})
                if sk and dk:
                    out.append({"src_key": sk, "src_name": str(r.get("src_name") or src.get("ten") or ""), "src_labels": list(r.get("src_labels") or ([src.get("label")] if src.get("label") else [])), "rel_type": rt, "dst_key": dk, "dst_name": str(r.get("dst_name") or dst.get("ten") or ""), "dst_labels": list(r.get("dst_labels") or ([dst.get("label")] if dst.get("label") else []))})
            return out[:max(1, min(int(limit), 80))]
        if self.driver is None:
            return []
        rt_expr = "|".join(rtypes)
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (s)-[r:{rt_expr}]->(t)
                    WHERE (
                        coalesce(s.variety_key, s.crop_key, s.concept_key, s.key, s.entity_key, '') IN $ekeys
                        OR coalesce(t.variety_key, t.crop_key, t.concept_key, t.key, t.entity_key, '') IN $ekeys
                    )
                      AND {_rel_safe_filter("r")}
                    RETURN coalesce(s.variety_key, s.crop_key, s.concept_key, s.key, s.entity_key, '') AS src_key,
                           coalesce(s.ten, '') AS src_name,
                           labels(s) AS src_labels,
                           type(r) AS rel_type,
                           coalesce(t.variety_key, t.crop_key, t.concept_key, t.key, t.entity_key, '') AS dst_key,
                           coalesce(t.ten, '') AS dst_name,
                           labels(t) AS dst_labels
                    ORDER BY src_key ASC, rel_type ASC, dst_key ASC
                    LIMIT $cap
                    """,
                    ekeys=ekeys[:6],
                    cap=max(1, min(int(limit), 80)),
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        out: list[dict[str, Any]] = []
        for r in rows:
            sk, sn = str(r.get("src_key") or "").strip(), str(r.get("src_name") or "").strip()
            dk, dn = str(r.get("dst_key") or "").strip(), str(r.get("dst_name") or "").strip()
            rt = str(r.get("rel_type") or "").strip()
            if sk and sn and dk and dn and rt:
                out.append({
                    "src_key": sk,
                    "src_name": sn,
                    "src_labels": list(r.get("src_labels") or []),
                    "rel_type": rt,
                    "dst_key": dk,
                    "dst_name": dn,
                    "dst_labels": list(r.get("dst_labels") or []),
                })
        return out

    def get_environment_member_plants(
        self,
        env_keys: list[str],
        *,
        crop_keys: list[str] | None = None,
        limit: int = 150,
    ) -> dict[str, Any] | None:
        """Truy xuất nghịch đảo cho :DieuKienMoiTruong, tách bạch `suitable_plants` và `sensitive_plants`."""
        ekeys = [str(k).strip() for k in (env_keys or []) if str(k or "").strip()]
        ckeys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        if self.driver is None or not ekeys:
            return None
        cap = max(1, min(int(limit), 250))
        try:
            with self.driver.session(database=self.database) as sess:
                env_rows = sess.run(
                    """
                    MATCH (d:DieuKienMoiTruong)
                    WHERE coalesce(d.concept_key, d.key, d.entity_key) IN $ekeys
                    RETURN coalesce(d.concept_key, d.key, d.entity_key) AS env_key,
                           coalesce(d.ten, '') AS env_name
                    """,
                    ekeys=ekeys[:4],
                ).data()
                if not env_rows:
                    return None
                rows = sess.run(
                    f"""
                    MATCH (p)-[r:THICH_HOP_VOI|CHIU_DUOC|NHAY_CAM_VOI]->(d:DieuKienMoiTruong)
                    WHERE coalesce(d.concept_key, d.key, d.entity_key) IN $ekeys
                      AND (p:CayTrong OR p:GiongCay OR p:PhanNhomGiong)
                      AND {_REL_SAFE_FILTER}
                    OPTIONAL MATCH (parent:CayTrong)-[:BAO_GOM*1..3]->(p)
                    WITH d, r, p, head(collect(DISTINCT parent)) AS pc
                    WHERE size($ckeys) = 0
                       OR coalesce(p.crop_key, p.key, '') IN $ckeys
                       OR coalesce(pc.crop_key, pc.key, '') IN $ckeys
                    RETURN DISTINCT coalesce(d.concept_key, d.key, d.entity_key) AS env_key,
                           coalesce(d.ten, '') AS env_name,
                           type(r) AS rel_type,
                           coalesce(p.variety_key, p.crop_key, p.key, '') AS plant_key,
                           coalesce(p.ten, '') AS plant_name,
                           CASE WHEN p:GiongCay THEN 'GiongCay' WHEN p:CayTrong THEN 'CayTrong' ELSE 'PhanNhomGiong' END AS plant_label,
                           coalesce(pc.crop_key, '') AS parent_crop_key,
                           coalesce(pc.ten, '') AS parent_crop_name
                    LIMIT $cap
                    """,
                    ekeys=ekeys[:4],
                    ckeys=ckeys[:6],
                    cap=cap * 2,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return None
        suitable: list[dict[str, Any]] = []
        sensitive: list[dict[str, Any]] = []
        seen_suit: set[str] = set()
        seen_sens: set[str] = set()
        for r in rows:
            pk = str(r.get("plant_key") or "").strip()
            pn = str(r.get("plant_name") or "").strip()
            if not pk or not pn:
                continue
            item = {
                "plant_key": pk,
                "plant_name": pn,
                "plant_label": str(r.get("plant_label") or "CayTrong"),
                "parent_crop_key": str(r.get("parent_crop_key") or ""),
                "parent_crop_name": str(r.get("parent_crop_name") or ""),
                "env_key": str(r.get("env_key") or ""),
                "env_name": str(r.get("env_name") or ""),
                "rel_type": str(r.get("rel_type") or ""),
            }
            if str(r.get("rel_type") or "") == "NHAY_CAM_VOI":
                if pk not in seen_sens and len(sensitive) < cap:
                    seen_sens.add(pk)
                    sensitive.append(item)
            elif pk not in seen_suit and len(suitable) < cap:
                seen_suit.add(pk)
                suitable.append(item)
        suitable.sort(key=lambda x: (0 if x["plant_label"] == "CayTrong" else 1, norm_vi_key(x["plant_name"])))
        sensitive.sort(key=lambda x: (0 if x["plant_label"] == "CayTrong" else 1, norm_vi_key(x["plant_name"])))
        return {
            "conditions": [{"env_key": str(r["env_key"]), "env_name": str(r["env_name"])} for r in env_rows if r.get("env_key")],
            "suitable_plants": suitable,
            "sensitive_plants": sensitive,
        }

    def get_use_member_plants(
        self,
        use_keys: list[str],
        *,
        crop_keys: list[str] | None = None,
        limit: int = 150,
    ) -> dict[str, Any] | None:
        """Truy xuất nghịch đảo cho :CongDungSanPham qua cạnh DUNG_DE."""
        ukeys = [str(k).strip() for k in (use_keys or []) if str(k or "").strip()]
        ckeys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        if self.driver is None or not ukeys:
            return None
        cap = max(1, min(int(limit), 250))
        try:
            with self.driver.session(database=self.database) as sess:
                use_rows = sess.run(
                    """
                    MATCH (u:CongDungSanPham)
                    WHERE coalesce(u.concept_key, u.key, u.entity_key) IN $ukeys
                    RETURN coalesce(u.concept_key, u.key, u.entity_key) AS use_key,
                           coalesce(u.ten, '') AS use_name
                    """,
                    ukeys=ukeys[:4],
                ).data()
                if not use_rows:
                    return None
                rows = sess.run(
                    f"""
                    MATCH (p)-[r:DUNG_DE]->(u:CongDungSanPham)
                    WHERE coalesce(u.concept_key, u.key, u.entity_key) IN $ukeys
                      AND (p:CayTrong OR p:GiongCay OR p:PhanNhomGiong)
                      AND {_REL_SAFE_FILTER}
                    OPTIONAL MATCH (parent:CayTrong)-[:BAO_GOM*1..3]->(p)
                    WITH u, p, head(collect(DISTINCT parent)) AS pc
                    WHERE size($ckeys) = 0
                       OR coalesce(p.crop_key, p.key, '') IN $ckeys
                       OR coalesce(pc.crop_key, pc.key, '') IN $ckeys
                    RETURN DISTINCT coalesce(u.concept_key, u.key, u.entity_key) AS use_key,
                           coalesce(u.ten, '') AS use_name,
                           coalesce(p.variety_key, p.crop_key, p.key, '') AS plant_key,
                           coalesce(p.ten, '') AS plant_name,
                           CASE WHEN p:GiongCay THEN 'GiongCay' WHEN p:CayTrong THEN 'CayTrong' ELSE 'PhanNhomGiong' END AS plant_label,
                           coalesce(pc.crop_key, '') AS parent_crop_key,
                           coalesce(pc.ten, '') AS parent_crop_name
                    LIMIT $cap
                    """,
                    ukeys=ukeys[:4],
                    ckeys=ckeys[:6],
                    cap=cap,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return None
        plants: list[dict[str, Any]] = []
        seen_pk: set[str] = set()
        for r in rows:
            pk = str(r.get("plant_key") or "").strip()
            pn = str(r.get("plant_name") or "").strip()
            if not pk or not pn or pk in seen_pk:
                continue
            seen_pk.add(pk)
            plants.append({
                "plant_key": pk,
                "plant_name": pn,
                "plant_label": str(r.get("plant_label") or "CayTrong"),
                "parent_crop_key": str(r.get("parent_crop_key") or ""),
                "parent_crop_name": str(r.get("parent_crop_name") or ""),
                "use_key": str(r.get("use_key") or ""),
                "use_name": str(r.get("use_name") or ""),
            })
        plants.sort(key=lambda x: (0 if x["plant_label"] == "CayTrong" else 1, norm_vi_key(x["plant_name"])))
        return {
            "uses": [{"use_key": str(r["use_key"]), "use_name": str(r["use_name"])} for r in use_rows if r.get("use_key")],
            "plants": plants,
        }

    @staticmethod
    def _symptom_mentions_foreign_crop(
        symptom_name: str,
        target_crop_keys: list[str],
        all_crops: list[tuple[str, str]],
    ) -> bool:
        """Return True if a symptom explicitly names a KG CayTrong outside target_crop_keys."""
        if not symptom_name or not target_crop_keys:
            return False
        sn = norm_vi_key(symptom_name)
        if not sn:
            return False
        tgt_set = set(target_crop_keys)
        tgt_names = [norm_vi_key(cn) for ck, cn in all_crops if ck in tgt_set and cn]
        for ck, cn in all_crops:
            if ck in tgt_set:
                continue
            cnn = norm_vi_key(cn)
            if len(cnn) < 2:
                continue
            # Never flag a generic prefix/substring of the target crop (e.g. "cam" when target is "cam sành")
            if any(cnn == tn or cnn in tn for tn in tgt_names):
                continue
            if re.search(rf"(?<!\w){re.escape(cnn)}(?!\w)", sn):
                return True
        return False

    def get_symptom_linked_entities(
        self,
        symptom_keys: list[str],
        *,
        crop_keys: list[str] | None = None,
        limit: int = 100,
    ) -> dict[str, Any] | None:
        """Truy xuất nghịch đảo cho :TrieuChung qua cạnh CO_TRIEU_CHUNG kèm cây bị hại liên quan."""
        skeys = [str(k).strip() for k in (symptom_keys or []) if str(k or "").strip()]
        ckeys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        if not skeys:
            return None
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            rels = self._local_rels()
            syms = [emap[k] for k in skeys if k in emap and emap[k].get("label") == "TrieuChung"]
            if not syms:
                return None
            all_crops = [
                (str(x.get("crop_key") or x.get("entity_key") or ""), str(x.get("ten") or ""))
                for x in emap.values()
                if x.get("label") == "CayTrong" and str(x.get("ten") or "").strip()
            ]
            linked_pests, linked_plants, seen = [], [], set()
            result_syms = [{"symptom_key": k, "symptom_name": str(emap[k].get("ten") or "")} for k in skeys if k in emap and emap[k].get("label") == "TrieuChung"]
            for r in rels:
                if r.get("rel_type") != "CO_TRIEU_CHUNG" or str(r.get("dst_key") or "") not in skeys:
                    continue
                ek, sk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
                sym_name = str(emap.get(sk, {}).get("ten") or "")
                if ckeys and self._symptom_mentions_foreign_crop(sym_name, ckeys, all_crops):
                    continue
                ent = emap.get(ek, {})
                if not ent or ent.get("label") not in {"SauBenh", "CayTrong", "GiongCay"} or ek in seen:
                    continue
                hosts = [str(x.get("ten") or "") for x in emap.values() if x.get("label") == "CayTrong" and any(rr.get("rel_type") == "BI_HAI_BOI" and rr.get("src_key") == x.get("entity_key") and rr.get("dst_key") == ek for rr in rels)]
                if ckeys and ek not in ckeys and not any(str(x.get("crop_key") or x.get("entity_key") or "") in ckeys for x in emap.values() if x.get("label") == "CayTrong" and str(x.get("ten") or "") in hosts):
                    continue
                seen.add(ek)
                item = {"entity_key": ek, "entity_name": str(ent.get("ten") or ""), "entity_label": ent.get("label"), "symptom_key": sk, "symptom_name": sym_name, "host_crops": sorted(set(filter(None, hosts)), key=norm_vi_key)}
                (linked_pests if ent.get("label") == "SauBenh" else linked_plants).append(item)
            if ckeys:
                matched_skeys = {str(it.get("symptom_key") or "") for it in [*linked_pests, *linked_plants] if it.get("symptom_key")}
                result_syms = [rs for rs in result_syms if rs["symptom_key"] in matched_skeys]
            return {"symptoms": result_syms, "linked_pests": linked_pests, "linked_plants": linked_plants}
        if self.driver is None:
            return None
        cap = max(1, min(int(limit), 150))
        try:
            with self.driver.session(database=self.database) as sess:
                sym_rows = sess.run(
                    """
                    MATCH (s:TrieuChung)
                    WHERE coalesce(s.concept_key, s.key, s.entity_key) IN $skeys
                    RETURN coalesce(s.concept_key, s.key, s.entity_key) AS symptom_key,
                           coalesce(s.ten, '') AS symptom_name
                    """,
                    skeys=skeys[:4],
                ).data()
                if not sym_rows:
                    return None
                all_crops_neo: list[tuple[str, str]] = []
                if ckeys:
                    try:
                        c_rows = sess.run(
                            "MATCH (c:CayTrong) RETURN coalesce(c.crop_key, c.key, '') AS crop_key, coalesce(c.ten, '') AS ten"
                        ).data()
                        all_crops_neo = [
                            (str(cr.get("crop_key") or ""), str(cr.get("ten") or ""))
                            for cr in c_rows
                            if str(cr.get("ten") or "").strip()
                        ]
                    except _NEO4J_SAFE_ERRORS:
                        all_crops_neo = []
                rows = sess.run(
                    f"""
                    MATCH (e)-[r:CO_TRIEU_CHUNG]->(s:TrieuChung)
                    WHERE coalesce(s.concept_key, s.key, s.entity_key) IN $skeys
                      AND (e:SauBenh OR e:CayTrong OR e:GiongCay)
                      AND {_REL_SAFE_FILTER}
                    OPTIONAL MATCH (c:CayTrong)-[:BI_HAI_BOI]->(e)
                    WITH s, e, collect(DISTINCT c.ten) AS host_crops, collect(DISTINCT c.crop_key) AS host_crop_keys
                    WHERE size($ckeys) = 0
                       OR coalesce(e.crop_key, e.key, '') IN $ckeys
                       OR any(hk IN host_crop_keys WHERE hk IN $ckeys)
                    RETURN DISTINCT coalesce(s.concept_key, s.key, s.entity_key) AS symptom_key,
                           coalesce(s.ten, '') AS symptom_name,
                           coalesce(e.concept_key, e.crop_key, e.variety_key, e.key, '') AS entity_key,
                           coalesce(e.ten, '') AS entity_name,
                           CASE WHEN e:SauBenh THEN 'SauBenh' WHEN e:CayTrong THEN 'CayTrong' ELSE 'GiongCay' END AS entity_label,
                           host_crops
                    LIMIT $cap
                    """,
                    skeys=skeys[:4],
                    ckeys=ckeys[:6],
                    cap=cap,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return None
        linked_pests: list[dict[str, Any]] = []
        linked_plants: list[dict[str, Any]] = []
        seen_ek: set[str] = set()
        for r in rows:
            ek = str(r.get("entity_key") or "").strip()
            en = str(r.get("entity_name") or "").strip()
            sym_nm = str(r.get("symptom_name") or "")
            if not ek or not en or ek in seen_ek:
                continue
            if ckeys and all_crops_neo and self._symptom_mentions_foreign_crop(sym_nm, ckeys, all_crops_neo):
                continue
            seen_ek.add(ek)
            item = {
                "entity_key": ek,
                "entity_name": en,
                "entity_label": str(r.get("entity_label") or "SauBenh"),
                "symptom_key": str(r.get("symptom_key") or ""),
                "symptom_name": sym_nm,
                "host_crops": sorted(dict.fromkeys(str(h).strip() for h in (r.get("host_crops") or []) if str(h or "").strip()), key=norm_vi_key),
            }
            if item["entity_label"] == "SauBenh":
                linked_pests.append(item)
            else:
                linked_plants.append(item)
        out_syms = [{"symptom_key": str(r["symptom_key"]), "symptom_name": str(r["symptom_name"])} for r in sym_rows if r.get("symptom_key")]
        if ckeys:
            matched_skeys = {str(it.get("symptom_key") or "") for it in [*linked_pests, *linked_plants] if it.get("symptom_key")}
            out_syms = [rs for rs in out_syms if rs["symptom_key"] in matched_skeys]
        return {
            "symptoms": out_syms,
            "linked_pests": linked_pests,
            "linked_plants": linked_plants,
        }

    def get_rootstock_relations_for_group_keys(
        self,
        group_keys: list[str],
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Lấy các cạnh LAM_GOC_GHEP_CHO trỏ tới cây trồng hoặc giống trực thuộc :NhomCay."""
        keys = [str(k).strip() for k in (group_keys or []) if str(k or "").strip()]
        if self.driver is None or not keys:
            return []
        has_cap = limit is not None and int(limit) > 0
        limit_clause = "LIMIT $lim" if has_cap else ""
        params: dict[str, Any] = {"gkeys": keys}
        if has_cap:
            params["lim"] = int(limit)
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)
                    WHERE coalesce(g.group_key, g.key) IN $gkeys
                    OPTIONAL MATCH (c)-[:BAO_GOM*0..2]->(t:ThucTheCayTrong)
                    WITH DISTINCT t
                    WHERE t IS NOT NULL
                    MATCH (src:ThucTheCayTrong)-[r:LAM_GOC_GHEP_CHO]->(t)
                    WHERE {_REL_SAFE_FILTER}
                    RETURN DISTINCT coalesce(src.crop_key, src.variety_key, src.key, '') AS src_key,
                           coalesce(src.ten, '') AS src_name,
                           labels(src) AS src_labels,
                           coalesce(t.crop_key, t.variety_key, t.key, '') AS dst_key,
                           coalesce(t.ten, '') AS dst_name,
                           labels(t) AS dst_labels
                    {limit_clause}
                    """,
                    **params,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        out: list[dict[str, Any]] = []
        for r in rows:
            sn = str(r.get("src_name") or "").strip()
            dn = str(r.get("dst_name") or "").strip()
            if not sn or not dn:
                continue
            out.append({
                "src_key": str(r.get("src_key") or ""),
                "src_name": sn,
                "src_labels": list(r.get("src_labels") or []),
                "rel_type": "LAM_GOC_GHEP_CHO",
                "dst_key": str(r.get("dst_key") or ""),
                "dst_name": dn,
                "dst_labels": list(r.get("dst_labels") or []),
            })
        return out

    def has_direct_relation(
        self,
        entity_keys: list[str],
        rel_types: set[str] | list[str] | tuple[str, ...],
    ) -> bool:
        """Return True when any node in `entity_keys` has a direct safe edge of type in `rel_types`."""
        keys = [str(k).strip() for k in (entity_keys or []) if str(k or "").strip()]
        rtypes = [str(rt).strip().upper() for rt in (rel_types or ()) if str(rt or "").strip()]
        if not keys or not rtypes:
            return False
        if self.driver is None and self.local_index is not None:
            kset = set(keys[:6])
            rtset = set(rtypes)
            return any(
                str(r.get("rel_type") or "").upper() in rtset
                and (str(r.get("src_key") or "").strip() in kset or str(r.get("dst_key") or "").strip() in kset)
                for r in self._local_rels()
            )
        if self.driver is None:
            return False
        try:
            with self.driver.session(database=self.database) as sess:
                rec = sess.run(
                    f"""
                    MATCH (n:ThucTheCayTrong|KhaiNiemMien)-[r]-(:ThucTheCayTrong|KhaiNiemMien)
                    WHERE coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) IN $keys
                      AND type(r) IN $rtypes
                      AND {_rel_safe_filter("r")}
                    RETURN 1 AS hit
                    LIMIT 1
                    """,
                    keys=keys[:6],
                    rtypes=rtypes,
                ).single()
                return rec is not None
        except _NEO4J_SAFE_ERRORS:
            return False

    def get_crop_group_members(
        self,
        group_keys: list[str],
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Lấy toàn bộ danh sách cây trồng và số giống thuộc một hoặc nhiều :NhomCay chuẩn."""
        keys = [str(k).strip() for k in group_keys if str(k or "").strip()]
        if not keys or (self.driver is None and self.local_index is None):
            return []
        cap = 500 if (limit is None or int(limit) <= 0) else max(1, min(int(limit), 500))
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            rels = self._local_rels()
            crop_to_vars, _ = self._local_crop_varieties_index()
            bao_parents: dict[str, list[str]] = {}
            taxon_direct: dict[str, list[str]] = {}
            for r in rels:
                rt = str(r.get("rel_type") or "")
                sk = str(r.get("src_key") or "").strip()
                dk = str(r.get("dst_key") or "").strip()
                if rt == "BAO_GOM" and sk and dk:
                    bao_parents.setdefault(dk, []).append(sk)
                elif rt == "THUOC_PHAN_LOAI" and sk and dk:
                    taxon_direct.setdefault(sk, []).append(dk)

            def _find_family_name(ck_val: str) -> str:
                t_queue = list(taxon_direct.get(ck_val, ()))
                seen_t: set[str] = set()
                for _step in range(9):
                    if not t_queue:
                        break
                    nxt_t: list[str] = []
                    for tk in t_queue:
                        if tk in seen_t:
                            continue
                        seen_t.add(tk)
                        tent = emap.get(tk, {})
                        if tent and "PhanLoaiSinhHoc" in self._local_entity_labels(tent):
                            t_ten = str(tent.get("ten") or "").strip()
                            t_rank = str(tent.get("rank") or "").strip().lower() or infer_taxon_rank(t_ten)
                            if t_rank == "ho" and t_ten:
                                return t_ten
                            for ptk in bao_parents.get(tk, ()):
                                if "PhanLoaiSinhHoc" in self._local_entity_labels(emap.get(ptk, {})):
                                    nxt_t.append(ptk)
                    t_queue = nxt_t
                return ""

            rows = []
            for gk in keys:
                gent = emap.get(gk)
                if not gent or "NhomCay" not in self._local_entity_labels(gent):
                    continue
                gname = str(gent.get("ten") or gk).strip()
                for r in rels:
                    if r.get("rel_type") != "BAO_GOM" or str(r.get("src_key") or "").strip() != gk:
                        continue
                    ck = str(r.get("dst_key") or "").strip()
                    cent = emap.get(ck, {})
                    if not cent or "CayTrong" not in self._local_entity_labels(cent):
                        continue
                    cn = str(cent.get("ten") or "").strip()
                    vkeys = crop_to_vars.get(ck, set())
                    rows.append({
                        "group_key": gk,
                        "group_name": gname,
                        "crop_key": ck,
                        "crop_name": cn,
                        "family_name": _find_family_name(ck),
                        "variety_count": len(vkeys),
                        "sample_varieties": [str((emap.get(vk) or {}).get("ten") or "") for vk in vkeys if (emap.get(vk) or {}).get("ten")],
                    })
            rows.sort(key=lambda r: (-int(r.get("variety_count") or 0), str(r.get("crop_name") or "")))
            rows = rows[:cap]
        else:
            try:
                with self.driver.session(database=self.database) as sess:
                    rows = sess.run(
                        """
                        MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)
                        WHERE g.key IN $keys
                        OPTIONAL MATCH (c)-[:BAO_GOM*1..3]->(v:GiongCay)
                        WHERE NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }
                        OPTIONAL MATCH (c)-[:THUOC_PHAN_LOAI]->(:PhanLoaiSinhHoc)<-[:BAO_GOM*0..8]-(t_ho:PhanLoaiSinhHoc)
                        WHERE t_ho.rank = 'ho'
                        RETURN g.key AS group_key,
                               g.ten AS group_name,
                               c.crop_key AS crop_key,
                               c.ten AS crop_name,
                               head([x IN collect(DISTINCT t_ho.ten) WHERE x IS NOT NULL]) AS family_name,
                               count(DISTINCT v) AS variety_count,
                               collect(DISTINCT v.ten) AS sample_varieties
                        ORDER BY variety_count DESC, c.ten ASC
                        LIMIT $limit
                        """,
                        keys=keys,
                        limit=cap,
                    ).data()
            except _NEO4J_SAFE_ERRORS:
                return []
        out: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for r in rows:
            gk = str(r.get("group_key") or "").strip()
            ck = str(r.get("crop_key") or "").strip()
            cn = str(r.get("crop_name") or "").strip()
            if not gk or not ck or not cn or (gk, ck) in seen:
                continue
            seen.add((gk, ck))
            raw_samples = [str(v).strip() for v in (r.get("sample_varieties") or []) if str(v or "").strip()]
            samples = sorted(dict.fromkeys(raw_samples), key=lambda x: norm_vi_key(x))
            out.append({
                "group_key": gk,
                "group_name": str(r.get("group_name") or gk).strip(),
                "crop_key": ck,
                "crop_name": cn,
                "family_name": str(r.get("family_name") or "").strip(),
                "variety_count": int(r.get("variety_count") or 0),
                "sample_varieties": samples,
            })
        return out

    def get_excerpts_for_crops(
        self,
        crop_keys: list[str],
        *,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Lấy các đoạn dẫn chứng đầu trang (không phải Tham khảo) cho đúng danh sách :CayTrong."""
        keys = [str(k).strip() for k in crop_keys if str(k or "").strip()]
        if self.driver is None or not keys:
            return []
        cap = max(1, min(int(limit), 40))
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (c:CayTrong)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                    WHERE c.crop_key IN $keys
                      AND {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                      AND size(coalesce(u.clean_text, '')) >= 40
                    WITH doc, u
                    ORDER BY coalesce(u.order_index, 0) ASC
                    WITH doc, collect(u)[0] AS u
                    RETURN u.unit_id AS unit_id,
                           doc.page_id AS page_id,
                           doc.title AS page_title,
                           coalesce(u.heading_path, u.section_path, '') AS section_path,
                           coalesce(u.order_index, 0) AS unit_index,
                           u.clean_text AS clean_text
                    LIMIT $limit
                    """,
                    keys=keys[:30],
                    limit=cap,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        excerpts: list[dict[str, Any]] = []
        seen_uids: set[str] = set()
        seen_pages: set[Any] = set()
        for r in rows:
            uid = str(r.get("unit_id") or "").strip()
            pid = r.get("page_id")
            txt = str(r.get("clean_text") or "").strip()
            if not uid or not txt or uid in seen_uids or (pid is not None and pid in seen_pages):
                continue
            seen_uids.add(uid)
            if pid is not None:
                seen_pages.add(pid)
            first_sent = txt.split(". ", 1)[0].strip()
            excerpts.append({
                "unit_id": uid,
                "page_id": pid,
                "page_title": str(r.get("page_title") or "Tài liệu gốc WikiCrop"),
                "section_path": str(r.get("section_path") or ""),
                "unit_index": r.get("unit_index"),
                "quotes": [first_sent] if len(first_sent) >= 20 else [],
                "full_text": txt,
                "excerpt_origin": "retrieved_passage",
                "score": None,
                "related_facts": [],
            })
            if len(excerpts) >= cap:
                break
        return excerpts

    def get_excerpts_for_entities(
        self,
        entity_keys: list[str],
        *,
        keyword_terms: list[str] | None = None,
        entity_names: list[str] | None = None,
        parent_crop_keys: list[str] | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Lấy các đoạn dẫn chứng đúng cho từng thực thể kết quả nghịch đảo (tránh rơi về trang danh sách cây gốc)."""
        keys = list(dict.fromkeys(str(k).strip() for k in (entity_keys or []) if str(k or "").strip()))
        names = list(dict.fromkeys(str(nm).strip() for nm in (entity_names or []) if str(nm or "").strip()))
        kw_terms = [str(t).strip().lower() for t in (keyword_terms or []) if str(t or "").strip()]
        p_crop_keys = list(dict.fromkeys(str(k).strip() for k in (parent_crop_keys or []) if str(k or "").strip()))
        if self.driver is None or (not keys and not names):
            return []
        cap = max(1, min(int(limit), 24))

        def _pick_quote(full_text: str, ent_name: str = "") -> list[str]:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", full_text) if len(s.strip()) >= 15]
            en_low = ent_name.strip().lower()
            if kw_terms and en_low:
                for s in sents:
                    sl = s.lower()
                    if en_low in sl and any(kt in sl for kt in kw_terms):
                        return [s[:320]]
            if kw_terms:
                for s in sents:
                    sl = s.lower()
                    if any(kt in sl for kt in kw_terms):
                        return [s[:320]]
            if en_low:
                for s in sents:
                    if en_low in s.lower():
                        return [s[:320]]
            first = (sents[0] if sents else full_text.split(". ", 1)[0].strip())
            return [first[:320]] if len(first) >= 20 else []

        excerpts: list[dict[str, Any]] = []
        seen_uids: set[str] = set()
        covered_keys: set[str] = set()
        covered_names_low: set[str] = set()

        try:
            with self.driver.session(database=self.database) as sess:
                if keys:
                    rows = sess.run(
                        f"""
                        MATCH (n)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                        WHERE coalesce(n.variety_key, n.crop_key, n.key, n.entity_key) IN $keys
                          AND {_DOC_SAFE_FILTER}
                          AND {_UNIT_SAFE_FILTER}
                          AND size(coalesce(u.clean_text, '')) >= 40
                        WITH coalesce(n.variety_key, n.crop_key, n.key, n.entity_key) AS ekey,
                             coalesce(n.ten, '') AS ename,
                             doc,
                             u,
                             CASE
                               WHEN size(coalesce(n.ten, '')) >= 3
                                    AND toLower(coalesce(u.clean_text, '')) CONTAINS toLower(coalesce(n.ten, ''))
                               THEN 1 ELSE 0
                             END AS ent_hit,
                             CASE
                               WHEN size($kw_terms) > 0
                                    AND any(kt IN $kw_terms WHERE toLower(coalesce(u.clean_text, '')) CONTAINS kt)
                               THEN 1 ELSE 0
                             END AS kw_hit,
                             CASE
                               WHEN size(coalesce(n.ten, '')) >= 3
                                    AND toLower(coalesce(doc.title, '')) = toLower(coalesce(n.ten, ''))
                               THEN 1 ELSE 0
                             END AS title_exact,
                             CASE
                               WHEN toLower(coalesce(doc.title, '')) STARTS WITH 'danh sách'
                               THEN 1 ELSE 0
                             END AS is_list_page
                        WITH ekey, ename, doc, u, ent_hit, kw_hit, title_exact, is_list_page,
                             (ent_hit * 4 + kw_hit * 3 + title_exact * 2 - is_list_page * 3) AS rel_score
                        WHERE rel_score > 0
                        ORDER BY ekey ASC, rel_score DESC, ent_hit DESC, kw_hit DESC, coalesce(u.order_index, 0) ASC
                        WITH ekey, ename, collect({{
                            unit_id: u.unit_id,
                            page_id: doc.page_id,
                            page_title: doc.title,
                            section_path: coalesce(u.heading_path, u.section_path, ''),
                            unit_index: coalesce(u.order_index, 0),
                            clean_text: u.clean_text,
                            rel_score: rel_score
                        }})[0..3] AS cands
                        RETURN ekey AS entity_key, ename AS entity_name, cands
                        """,
                        keys=keys[:30],
                        kw_terms=kw_terms[:10],
                    ).data()
                    row_by_key = {str(r.get("entity_key") or "").strip(): r for r in rows}
                    for ek_ord in keys:
                        r = row_by_key.get(ek_ord)
                        if not r:
                            continue
                        en = str(r.get("entity_name") or "").strip()
                        cands = list(r.get("cands") or [])
                        picked = next((c for c in cands if str(c.get("unit_id") or "").strip() not in seen_uids), None)
                        if not picked:
                            continue
                        uid = str(picked.get("unit_id") or "").strip()
                        txt = str(picked.get("clean_text") or "").strip()
                        if not uid or not txt:
                            continue
                        seen_uids.add(uid)
                        covered_keys.add(ek_ord)
                        if en:
                            covered_names_low.add(en.lower())
                        excerpts.append({
                            "unit_id": uid,
                            "page_id": picked.get("page_id"),
                            "page_title": str(picked.get("page_title") or "Tài liệu gốc WikiCrop"),
                            "section_path": str(picked.get("section_path") or ""),
                            "unit_index": picked.get("unit_index"),
                            "quotes": _pick_quote(txt, en),
                            "full_text": txt,
                            "excerpt_origin": "retrieved_passage",
                            "score": None,
                            "related_facts": [],
                        })
                        if len(excerpts) >= cap:
                            break

                # Fallback theo tên thực thể cho các giống/đối tượng không có trang MO_TA_TRONG riêng
                missing_names: list[str] = []
                for idx_nm, nm in enumerate(names):
                    ek_i = keys[idx_nm] if idx_nm < len(keys) else ""
                    if (ek_i and ek_i in covered_keys) or nm.lower() in covered_names_low:
                        continue
                    missing_names.append(nm)
                fallback_budget = min(6, cap - len(excerpts))
                for nm in missing_names[: max(0, fallback_budget)]:
                    nm_low = nm.lower()
                    if len(nm_low) < 2:
                        continue
                    f_rows: list[dict[str, Any]] = []
                    if p_crop_keys:
                        f_rows = sess.run(
                            f"""
                            MATCH (c:CayTrong)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                            WHERE c.crop_key IN $crop_keys
                              AND {_DOC_SAFE_FILTER}
                              AND {_UNIT_SAFE_FILTER}
                              AND toLower(coalesce(u.clean_text, '')) CONTAINS $name_low
                              AND size(coalesce(u.clean_text, '')) >= 40
                            WITH doc, u,
                                 CASE WHEN toLower(coalesce(doc.title, '')) STARTS WITH 'danh sách' THEN 1 ELSE 0 END AS is_list_page,
                                 CASE
                                   WHEN size($kw_terms) > 0 AND any(kt IN $kw_terms WHERE toLower(coalesce(u.clean_text, '')) CONTAINS kt)
                                   THEN 1 ELSE 0
                                 END AS kw_hit
                            RETURN u.unit_id AS unit_id,
                                   doc.page_id AS page_id,
                                   doc.title AS page_title,
                                   coalesce(u.heading_path, u.section_path, '') AS section_path,
                                   coalesce(u.order_index, 0) AS unit_index,
                                   u.clean_text AS clean_text
                            ORDER BY is_list_page ASC, kw_hit DESC, unit_index ASC
                            LIMIT 3
                            """,
                            crop_keys=p_crop_keys[:10],
                            name_low=nm_low,
                            kw_terms=kw_terms[:10],
                        ).data()
                    if not f_rows:
                        f_rows = sess.run(
                            f"""
                            MATCH (doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                            WHERE {_DOC_SAFE_FILTER}
                              AND {_UNIT_SAFE_FILTER}
                              AND toLower(coalesce(u.clean_text, '')) CONTAINS $name_low
                              AND size(coalesce(u.clean_text, '')) >= 40
                            WITH doc, u,
                                 CASE WHEN toLower(coalesce(doc.title, '')) STARTS WITH 'danh sách' THEN 1 ELSE 0 END AS is_list_page,
                                 CASE
                                   WHEN size($kw_terms) > 0 AND any(kt IN $kw_terms WHERE toLower(coalesce(u.clean_text, '')) CONTAINS kt)
                                   THEN 1 ELSE 0
                                 END AS kw_hit
                            RETURN u.unit_id AS unit_id,
                                   doc.page_id AS page_id,
                                   doc.title AS page_title,
                                   coalesce(u.heading_path, u.section_path, '') AS section_path,
                                   coalesce(u.order_index, 0) AS unit_index,
                                   u.clean_text AS clean_text
                            ORDER BY is_list_page ASC, kw_hit DESC, unit_index ASC
                            LIMIT 3
                            """,
                            name_low=nm_low,
                            kw_terms=kw_terms[:10],
                        ).data()
                    for fr in f_rows:
                        uid = str(fr.get("unit_id") or "").strip()
                        txt = str(fr.get("clean_text") or "").strip()
                        if not uid or not txt or uid in seen_uids:
                            continue
                        seen_uids.add(uid)
                        covered_names_low.add(nm_low)
                        excerpts.append({
                            "unit_id": uid,
                            "page_id": fr.get("page_id"),
                            "page_title": str(fr.get("page_title") or "Tài liệu gốc WikiCrop"),
                            "section_path": str(fr.get("section_path") or ""),
                            "unit_index": fr.get("unit_index"),
                            "quotes": _pick_quote(txt, nm),
                            "full_text": txt,
                            "excerpt_origin": "retrieved_passage",
                            "score": None,
                            "related_facts": [],
                        })
                        break
                    if len(excerpts) >= cap:
                        break
        except _NEO4J_SAFE_ERRORS:
            return excerpts
        return excerpts

    def get_facts_for_entities(
        self,
        entity_keys: list[str],
        *,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Truy xuất trực tiếp các dữ kiện đa ngôi :DuKienNongHoc của các thực thể chỉ định."""
        keys = [str(k).strip() for k in (entity_keys or []) if str(k or "").strip()]
        if not keys or (self.driver is None and self.local_index is None):
            return []
        cap = max(1, min(int(limit), 120))
        keys_sliced = keys[:8]
        per_bucket_limit = max(30, cap)
        fetch_limit = max(cap * 4, 180 * max(1, len(keys_sliced)))

        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            by_subject = self._local_facts_by_subject()
            all_facts_flat = self._local_rows("facts")
            raw_units = self._local_rows("text_units")
            has_units_catalog = bool(raw_units)
            safe_unit_ids = {
                str(u.get("unit_id") or u.get("chunk_id") or "").strip()
                for u in raw_units
                if is_safe_text_unit(u) and _is_local_rel_and_unit_safe(u)
            }
            type_prio_map = {"QuanSatTinhTrang": 0, "BuocCanhTac": 1, "HuongDanDacTri": 2}
            rows: list[dict[str, Any]] = []
            for key in keys_sliced:
                raw_list = list(by_subject.get(key, []))
                if not raw_list and all_facts_flat:
                    raw_list = [f for f in all_facts_flat if str(f.get("subject_key") or "").strip() == key]
                eligible: list[dict[str, Any]] = []
                for f in raw_list:
                    if (
                        not isinstance(f, dict)
                        or not is_safe_fact(f)
                        or f.get("ocr_temp_suspect")
                        or f.get("unit_anomaly")
                        or f.get("generic_untargeted")
                    ):
                        continue
                    ftype = str(f.get("fact_type") or "").strip()
                    if not ftype:
                        ftype = (
                            "QuanSatTinhTrang"
                            if f.get("trait_name")
                            else (
                                "HuongDanDacTri"
                                if (f.get("dosage_text") or f.get("target_pests"))
                                else ("BuocCanhTac" if f.get("summary") else "DuKienNongHoc")
                            )
                        )
                    sname = str(f.get("subject_name") or (emap.get(key) or {}).get("ten") or "")
                    evs_clean = []
                    for ev in f.get("evidence") or []:
                        if not isinstance(ev, dict):
                            continue
                        uid_ev = str(ev.get("unit_id") or "").strip()
                        if not uid_ev:
                            continue
                        if has_units_catalog and uid_ev not in safe_unit_ids:
                            continue
                        evs_clean.append({
                            "unit_id": uid_ev,
                            "page_title": str(ev.get("page_title") or ""),
                            "quote": str(ev.get("quote") or ""),
                        })
                    eligible.append({
                        "fact_id": str(f.get("fact_id") or ""),
                        "fact_type": ftype,
                        "subject_key": key,
                        "subject_name": sname,
                        "trait_name": str(f.get("trait_name") or ""),
                        "trait_family": str(f.get("trait_family") or ""),
                        "raw_value": str(f.get("raw_value") or ""),
                        "unit_raw": str(f.get("unit_raw") or ""),
                        "gia_tri_min": f.get("gia_tri_min"),
                        "gia_tri_max": f.get("gia_tri_max"),
                        "canonical_value_min": f.get("canonical_value_min"),
                        "canonical_value_max": f.get("canonical_value_max"),
                        "canonical_unit": str(f.get("canonical_unit") or ""),
                        "season": str(f.get("season") or ""),
                        "phase": str(f.get("phase") or ""),
                        "summary": str(f.get("summary") or ""),
                        "dosage_text": str(f.get("dosage_text") or ""),
                        "timing_text": str(f.get("timing_text") or ""),
                        "regulatory_status": str(f.get("regulatory_status") or "standard"),
                        "banned_materials": list(f.get("banned_materials") or []),
                        "target_pests": [str(x) for x in (f.get("target_pests") or []) if str(x or "").strip()],
                        "materials": [str(x) for x in (f.get("materials") or []) if str(x or "").strip()],
                        "avoid_materials": [str(x) for x in (f.get("avoid_materials") or []) if str(x or "").strip()],
                        "evidence": evs_clean,
                    })
                eligible.sort(
                    key=lambda f: (
                        type_prio_map.get(f["fact_type"], 3),
                        0 if re.search(r"\d", f["raw_value"]) else 1,
                        f["fact_id"],
                    )
                )
                rows.extend(eligible[:per_bucket_limit])
        else:
            try:
                with self.driver.session(database=self.database) as sess:
                    rows = sess.run(
                        f"""
                        MATCH (s:ThucTheCayTrong|KhaiNiemMien)-[r:CO_QUAN_SAT|CO_HUONG_DAN_DAC_TRI|CO_BUOC_CANH_TAC]->(f:DuKienNongHoc)
                        WHERE coalesce(s.variety_key, s.crop_key, s.concept_key, s.key, s.entity_key) IN $keys
                          AND coalesce(f.generic_untargeted, false) = false
                          AND coalesce(f.source_quarantined, false) = false
                          AND coalesce(f.ocr_temp_suspect, false) = false
                          AND coalesce(f.unit_anomaly, false) = false
                          AND coalesce(f.exclude_from_retrieval, false) = false
                        OPTIONAL MATCH (f)-[:DO_TINH_TRANG]->(t:TinhTrang)
                        OPTIONAL MATCH (f)-[:DAC_TRI_CHO]->(p:SauBenh)
                        OPTIONAL MATCH (f)-[:SU_DUNG_VAT_TU]->(m)
                        OPTIONAL MATCH (f)-[:TRANH_VAT_TU]->(am:SanPhamVatTu|HoatChatDuongChat)
                        OPTIONAL MATCH (f)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                        WHERE {_DOC_SAFE_FILTER}
                          AND {_UNIT_SAFE_FILTER}
                        WITH s, f, t,
                             collect(DISTINCT p.ten) AS target_pests,
                             collect(DISTINCT m.ten) AS materials,
                             collect(DISTINCT am.ten) AS avoid_materials,
                             [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, '')}} END) WHERE ev_i IS NOT NULL] AS evidence
                        WITH coalesce(s.variety_key, s.crop_key, s.concept_key, s.key, s.entity_key, '') AS subject_key,
                             CASE
                               WHEN f:QuanSatTinhTrang THEN 0
                               WHEN f:BuocCanhTac THEN 1
                               WHEN f:HuongDanDacTri THEN 2
                               ELSE 3
                             END AS ft_prio,
                             CASE WHEN coalesce(f.raw_value, '') =~ '.*\\d.*' THEN 0 ELSE 1 END AS num_prio,
                             s, f, t, target_pests, materials, avoid_materials, evidence
                        ORDER BY subject_key ASC, ft_prio ASC, num_prio ASC, f.fact_id ASC
                        WITH subject_key, ft_prio,
                             collect({{
                               fact_id: f.fact_id,
                               fact_type: CASE
                                 WHEN f:QuanSatTinhTrang THEN 'QuanSatTinhTrang'
                                 WHEN f:HuongDanDacTri THEN 'HuongDanDacTri'
                                 WHEN f:BuocCanhTac THEN 'BuocCanhTac'
                                 ELSE 'DuKienNongHoc'
                               END,
                               subject_key: subject_key,
                               subject_name: coalesce(s.ten, ''),
                               trait_name: coalesce(t.ten, ''),
                               trait_family: coalesce(f.trait_family, ''),
                               raw_value: coalesce(f.raw_value, ''),
                               unit_raw: coalesce(f.unit_raw, ''),
                               gia_tri_min: f.gia_tri_min,
                               gia_tri_max: f.gia_tri_max,
                               canonical_value_min: f.canonical_value_min,
                               canonical_value_max: f.canonical_value_max,
                               canonical_unit: coalesce(f.canonical_unit, ''),
                               season: coalesce(f.season, ''),
                               phase: coalesce(f.phase, ''),
                               summary: coalesce(f.summary, ''),
                               dosage_text: coalesce(f.dosage_text, ''),
                               timing_text: coalesce(f.timing_text, ''),
                               regulatory_status: coalesce(f.regulatory_status, 'standard'),
                               banned_materials: coalesce(f.banned_materials, []),
                               target_pests: target_pests,
                               materials: materials,
                               avoid_materials: avoid_materials,
                               evidence: evidence
                             }})[0..$per_bucket_limit] AS bucket_rows
                        UNWIND bucket_rows AS _r
                        RETURN _r.fact_id AS fact_id,
                               _r.fact_type AS fact_type,
                               _r.subject_key AS subject_key,
                               _r.subject_name AS subject_name,
                               _r.trait_name AS trait_name,
                               _r.trait_family AS trait_family,
                               _r.raw_value AS raw_value,
                               _r.unit_raw AS unit_raw,
                               _r.gia_tri_min AS gia_tri_min,
                               _r.gia_tri_max AS gia_tri_max,
                               _r.canonical_value_min AS canonical_value_min,
                               _r.canonical_value_max AS canonical_value_max,
                               _r.canonical_unit AS canonical_unit,
                               _r.season AS season,
                               _r.phase AS phase,
                               _r.summary AS summary,
                               _r.dosage_text AS dosage_text,
                               _r.timing_text AS timing_text,
                               _r.regulatory_status AS regulatory_status,
                               _r.banned_materials AS banned_materials,
                               _r.target_pests AS target_pests,
                               _r.materials AS materials,
                               _r.avoid_materials AS avoid_materials,
                               _r.evidence AS evidence
                        LIMIT $fetch_limit
                        """,
                        keys=keys_sliced,
                        per_bucket_limit=per_bucket_limit,
                        fetch_limit=fetch_limit,
                    ).data()
            except _NEO4J_SAFE_ERRORS:
                return []
        # 2-level round-robin across (subject_key, fact_type) so no entity or fact type starves another
        buckets_by_subj: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for r in rows:
            sk_k = str(r.get("subject_key") or "")
            ft_k = str(r.get("fact_type") or "DuKienNongHoc")
            buckets_by_subj.setdefault(sk_k, {}).setdefault(ft_k, []).append(r)
        ordered_subjects = [k for k in keys_sliced if k in buckets_by_subj] + [
            k for k in sorted(buckets_by_subj) if k not in keys_sliced
        ]
        type_priority = ("QuanSatTinhTrang", "BuocCanhTac", "HuongDanDacTri")
        ordered_types_by_subj: dict[str, list[str]] = {}
        for sk_k in ordered_subjects:
            s_map = buckets_by_subj[sk_k]
            o_types = [t for t in type_priority if t in s_map]
            for t in sorted(s_map):
                if t not in o_types:
                    o_types.append(t)
            ordered_types_by_subj[sk_k] = o_types
        balanced_rows: list[dict[str, Any]] = []
        idx_t = 0
        while len(balanced_rows) < cap:
            progressed = False
            for ft_slot in range(max((len(v) for v in ordered_types_by_subj.values()), default=0)):
                for sk_k in ordered_subjects:
                    o_types = ordered_types_by_subj[sk_k]
                    if ft_slot >= len(o_types):
                        continue
                    lst = buckets_by_subj[sk_k][o_types[ft_slot]]
                    if idx_t < len(lst):
                        balanced_rows.append(lst[idx_t])
                        progressed = True
                        if len(balanced_rows) >= cap:
                            break
                if len(balanced_rows) >= cap:
                    break
            if not progressed:
                break
            idx_t += 1
        out: list[dict[str, Any]] = []
        for r in balanced_rows:
            evs = [ev for ev in (r.get("evidence") or []) if isinstance(ev, dict) and str(ev.get("unit_id") or "").strip()]
            out.append({
                "fact_id": str(r.get("fact_id") or ""),
                "fact_type": str(r.get("fact_type") or ""),
                "subject_key": str(r.get("subject_key") or ""),
                "subject_name": str(r.get("subject_name") or ""),
                "trait_name": str(r.get("trait_name") or ""),
                "trait_family": str(r.get("trait_family") or ""),
                "raw_value": str(r.get("raw_value") or ""),
                "unit_raw": str(r.get("unit_raw") or ""),
                "gia_tri_min": r.get("gia_tri_min"),
                "gia_tri_max": r.get("gia_tri_max"),
                "canonical_value_min": r.get("canonical_value_min"),
                "canonical_value_max": r.get("canonical_value_max"),
                "canonical_unit": str(r.get("canonical_unit") or ""),
                "season": str(r.get("season") or ""),
                "phase": str(r.get("phase") or ""),
                "summary": str(r.get("summary") or ""),
                "dosage_text": str(r.get("dosage_text") or ""),
                "timing_text": str(r.get("timing_text") or ""),
                "regulatory_status": str(r.get("regulatory_status") or "standard"),
                "banned_materials": list(r.get("banned_materials") or []),
                "target_pests": [str(x) for x in (r.get("target_pests") or []) if str(x or "").strip()],
                "materials": [str(x) for x in (r.get("materials") or []) if str(x or "").strip()],
                "avoid_materials": [str(x) for x in (r.get("avoid_materials") or []) if str(x or "").strip()],
                "evidence": evs,
            })
        return out

    def get_top_pests_for_crops(
        self,
        crop_keys: list[str],
        *,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Thống kê các sâu bệnh phổ biến nhất liên kết trực tiếp với danh sách :CayTrong."""
        keys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        if self.driver is None or not keys:
            return []
        cap = max(1, min(int(limit), 20))
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    """
                    MATCH (c:CayTrong)
                    WHERE c.crop_key IN $keys
                    OPTIONAL MATCH (c)-[:BAO_GOM*0..3]->(s:ThucTheCayTrong)-[:BI_HAI_BOI]->(p1:SauBenh)
                    OPTIONAL MATCH (c)-[:BAO_GOM*0..3]->(s2:ThucTheCayTrong)-[:CO_HUONG_DAN_DAC_TRI]->(f:HuongDanDacTri)-[:DAC_TRI_CHO]->(p2:SauBenh)
                    WHERE f IS NULL OR coalesce(f.source_quarantined, false) = false
                    WITH c, collect(DISTINCT p1) + collect(DISTINCT p2) AS ps
                    UNWIND ps AS p
                    WITH p, collect(DISTINCT c.ten) AS crops
                    WHERE p IS NOT NULL AND p.ten IS NOT NULL
                    RETURN p.ten AS pest_name,
                           size(crops) AS crop_count,
                           crops[0..5] AS sample_crops
                    ORDER BY crop_count DESC, pest_name ASC
                    LIMIT $limit
                    """,
                    keys=keys[:30],
                    limit=cap,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        return [
            {
                "pest_name": str(r.get("pest_name") or "").strip(),
                "crop_count": int(r.get("crop_count") or 0),
                "sample_crops": [str(x).strip() for x in (r.get("sample_crops") or []) if str(x or "").strip()],
            }
            for r in rows
            if str(r.get("pest_name") or "").strip()
        ]

    def get_material_active_ingredients(self, material_keys: list[str]) -> list[dict[str, Any]]:
        """Tra cứu danh sách hoạt chất (:HoatChatDuongChat) liên kết qua CHUA_HOAT_CHAT cho các vật tư chỉ định."""
        keys = [str(k).strip() for k in (material_keys or []) if str(k or "").strip()]
        if not keys:
            return []
        if self.driver is None and self.local_index is not None:
            emap, rels = self._local_entity_map(), self._local_rels()
            out = []
            for key in keys[:12]:
                m = emap.get(key, {})
                if not m:
                    continue
                ingredients = [str(emap.get(str(r.get("dst_key") or ""), {}).get("ten") or r.get("dst_name") or "").strip() for r in rels if r.get("rel_type") == "CHUA_HOAT_CHAT" and r.get("src_key") == key]
                out.append({"material_key": key, "material_name": str(m.get("ten") or ""), "label": str(m.get("label") or ""), "active_ingredients": list(dict.fromkeys(x for x in ingredients if x))})
            return out
        if self.driver is None:
            return []
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    """
                    MATCH (m)
                    WHERE (m:SanPhamVatTu OR m:HoatChatDuongChat)
                      AND coalesce(m.concept_key, m.key, m.entity_key) IN $keys
                    OPTIONAL MATCH (m)-[:CHUA_HOAT_CHAT]->(ai:HoatChatDuongChat)
                    RETURN coalesce(m.concept_key, m.key, m.entity_key) AS material_key,
                           coalesce(m.ten, '') AS material_name,
                           [lbl IN labels(m) WHERE NOT lbl IN ['KhaiNiemMien']][0] AS label,
                           collect(DISTINCT ai.ten) AS active_ingredients
                    """,
                    keys=keys[:12],
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        return [
            {
                "material_key": str(r.get("material_key") or "").strip(),
                "material_name": str(r.get("material_name") or "").strip(),
                "label": str(r.get("label") or "").strip(),
                "active_ingredients": [str(x).strip() for x in (r.get("active_ingredients") or []) if str(x or "").strip()],
            }
            for r in rows
            if str(r.get("material_name") or "").strip()
        ]

    def get_pest_symptoms_bulk(
        self,
        pest_keys: list[str],
        *,
        limit_per_pest: int = 12,
    ) -> list[dict[str, Any]]:
        """Fetch symptom descriptions and safe source evidence for multiple pests in one query."""
        keys = list(dict.fromkeys(str(k).strip() for k in (pest_keys or []) if str(k or "").strip()))
        if not keys:
            return []
        cap = max(1, int(limit_per_pest))

        def _sym_quote_pos(item: dict[str, Any]) -> tuple[int, str]:
            name = str(item.get("symptom_name") or "").lower()
            quote = str(((item.get("evidence") or [{}])[0]).get("quote") or "").lower()
            pos = quote.find(name) if name else -1
            return (pos if pos >= 0 else 10**6, norm_vi_key(name))

        if self.driver is None and self.local_index is not None:
            emap, rels = self._local_entity_map(), self._local_rels()
            units = {
                str(u.get("unit_id") or ""): u
                for u in self._local_rows("text_units")
                if u.get("unit_id") and _is_local_rel_and_unit_safe(u)
            }
            out = []
            for key in keys:
                pest = emap.get(key, {})
                if not pest or not _is_local_rel_and_unit_safe(pest):
                    continue
                pest_name = str(pest.get("ten") or "")
                symptoms = []
                for r in rels:
                    if not _is_local_rel_and_unit_safe(r):
                        continue
                    if r.get("rel_type") != "CO_TRIEU_CHUNG" or r.get("src_key") != key:
                        continue
                    sk = str(r.get("dst_key") or "")
                    sym = emap.get(sk, {})
                    if not sym or not _is_local_rel_and_unit_safe(sym):
                        continue
                    sym_name = str(sym.get("ten") or "")
                    evidence = []
                    uid = str(r.get("unit_id") or "")
                    if uid in units:
                        u = units[uid]
                        evidence.append({"unit_id": uid, "page_title": str(u.get("page_title") or ""), "quote": str(r.get("quote") or "")})
                    symptoms.append({"symptom_key": sk, "symptom_name": sym_name, "description": str(sym.get("mo_ta") or sym.get("description") or sym.get("summary") or ""), "evidence": evidence})
                symptoms.sort(key=_sym_quote_pos)
                out.append({"pest_key": key, "pest_name": pest_name, "symptoms": symptoms[:cap]})
            return out
        if self.driver is None:
            return []
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    UNWIND $pest_keys AS requested_key
                    MATCH (p:SauBenh)
                    WHERE coalesce(p.concept_key, p.key, p.entity_key) = requested_key
                    OPTIONAL MATCH (p)-[r:CO_TRIEU_CHUNG]->(s:TrieuChung)
                    WHERE {_rel_safe_filter("r")}
                    OPTIONAL MATCH (doc_r:TaiLieuNguon)-[:CO_DOAN_VAN]->(u_r:DoanVanBan {{unit_id: r.unit_id}})
                    WHERE r.unit_id IS NOT NULL
                      AND {doc_safe_cypher("doc_r")}
                      AND {unit_safe_cypher("u_r")}
                    OPTIONAL MATCH (s)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                      AND {_rel_safe_filter("ev")}
                    WITH requested_key, p, s,
                         collect(DISTINCT CASE
                           WHEN u_r IS NOT NULL THEN {{unit_id: u_r.unit_id, page_title: coalesce(doc_r.title, ''), quote: coalesce(r.quote, '')}}
                           WHEN u IS NOT NULL THEN {{unit_id: u.unit_id, page_title: coalesce(doc.title, ''), quote: coalesce(ev.quote, '')}}
                           ELSE null
                         END) AS evidence
                    WITH requested_key, p, s, evidence
                    ORDER BY coalesce(s.ten, '')
                    WITH requested_key, p, collect(CASE WHEN s IS NULL THEN null ELSE {{
                      symptom_key: coalesce(s.concept_key, s.key, s.entity_key, ''),
                      symptom_name: coalesce(s.ten, ''),
                      description: coalesce(s.mo_ta, s.description, s.summary, ''),
                      evidence: [item IN evidence WHERE item IS NOT NULL]
                    }} END)[..$fetch_cap] AS symptoms
                    RETURN requested_key AS pest_key, coalesce(p.ten, '') AS pest_name, symptoms
                    """,
                    pest_keys=keys,
                    fetch_cap=cap + 8,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        by_key = {str(row.get("pest_key") or ""): row for row in rows}
        out: list[dict[str, Any]] = []
        for key in keys:
            row = by_key.get(key)
            if row is None:
                continue
            pest_name = str(row.get("pest_name") or "").strip()
            symptoms = []
            for symptom in row.get("symptoms") or []:
                if not isinstance(symptom, dict) or not str(symptom.get("symptom_key") or "").strip():
                    continue
                sym_name = str(symptom.get("symptom_name") or "").strip()
                evidence = [
                    {"unit_id": str(ev.get("unit_id") or "").strip(), "page_title": str(ev.get("page_title") or "").strip(), "quote": str(ev.get("quote") or "").strip()}
                    for ev in (symptom.get("evidence") or [])
                    if isinstance(ev, dict) and str(ev.get("unit_id") or "").strip()
                ]
                symptoms.append({
                    "symptom_key": str(symptom.get("symptom_key") or "").strip(),
                    "symptom_name": sym_name,
                    "description": str(symptom.get("description") or "").strip(),
                    "evidence": evidence,
                })
            symptoms.sort(key=_sym_quote_pos)
            out.append({"pest_key": key, "pest_name": pest_name, "symptoms": symptoms[:cap]})
        return out

    def get_pest_transmission_info(self, pest_keys: list[str]) -> dict[str, Any]:
        """Tra cứu quan hệ môi giới truyền bệnh (TRUYEN_BOI) và tác nhân gây bệnh (CO_NGUON_GOC_TU) trên :SauBenh."""
        keys = [str(k).strip() for k in (pest_keys or []) if str(k or "").strip()]
        out: dict[str, Any] = {"vectors_of": {}, "transmitted_by": {}, "causes_of": {}, "vector_keys_of": {}}
        if not keys:
            return out
        if self.driver is None and self.local_index is not None:
            emap, rels = self._local_entity_map(), self._local_rels()
            for r in rels:
                if not _is_local_rel_and_unit_safe(r):
                    continue
                rt, dk, vk = str(r.get("rel_type") or ""), str(r.get("src_key") or ""), str(r.get("dst_key") or "")
                if (dk in emap and not _is_local_rel_and_unit_safe(emap[dk])) or (
                    vk in emap and not _is_local_rel_and_unit_safe(emap[vk])
                ):
                    continue
                if rt == "TRUYEN_BOI" and (dk in keys or vk in keys):
                    dn, vn = str(emap.get(dk, {}).get("ten") or r.get("src_name") or ""), str(emap.get(vk, {}).get("ten") or r.get("dst_name") or "")
                    if dk in keys and vn:
                        out["vectors_of"].setdefault(dk, []).append(vn)
                        out["vector_keys_of"].setdefault(dk, []).append(vk)
                    if vk in keys and dn:
                        out["transmitted_by"].setdefault(vk, []).append(dn)
                elif rt == "CO_NGUON_GOC_TU" and dk in keys:
                    cn = str(emap.get(vk, {}).get("ten") or r.get("dst_name") or "")
                    if cn:
                        out["causes_of"].setdefault(dk, []).append(cn)
            for mapping in out.values():
                for k, values in mapping.items(): mapping[k] = list(dict.fromkeys(values))
            return out
        if self.driver is None:
            return out
        try:
            with self.driver.session(database=self.database) as sess:
                tb_rows = sess.run(
                    f"""
                    MATCH (d:SauBenh)-[r:TRUYEN_BOI]->(v:SauBenh)
                    WHERE (coalesce(d.concept_key, d.key, d.entity_key) IN $keys
                           OR coalesce(v.concept_key, v.key, v.entity_key) IN $keys)
                      AND coalesce(d.source_quarantined, false) = false
                      AND coalesce(v.source_quarantined, false) = false
                      AND {_rel_safe_filter("r")}
                    RETURN coalesce(d.concept_key, d.key, d.entity_key) AS d_key,
                           coalesce(d.ten, '') AS d_name,
                           coalesce(v.concept_key, v.key, v.entity_key) AS v_key,
                           coalesce(v.ten, '') AS v_name
                    """,
                    keys=keys[:12],
                ).data()
                cause_rows = sess.run(
                    f"""
                    MATCH (d:SauBenh)-[r:CO_NGUON_GOC_TU]->(c:SauBenh)
                    WHERE coalesce(d.concept_key, d.key, d.entity_key) IN $keys
                      AND coalesce(d.source_quarantined, false) = false
                      AND coalesce(c.source_quarantined, false) = false
                      AND {_rel_safe_filter("r")}
                    RETURN coalesce(d.concept_key, d.key, d.entity_key) AS d_key,
                           coalesce(c.ten, '') AS c_name
                    """,
                    keys=keys[:12],
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return out
        for r in tb_rows:
            dk, dn = str(r.get("d_key") or "").strip(), str(r.get("d_name") or "").strip()
            vk, vn = str(r.get("v_key") or "").strip(), str(r.get("v_name") or "").strip()
            if dk and vn:
                lst = out["vectors_of"].setdefault(dk, [])
                if vn not in lst:
                    lst.append(vn)
                key_list = out["vector_keys_of"].setdefault(dk, [])
                if vk and vk not in key_list:
                    key_list.append(vk)
            if vk and dn:
                lst2 = out["transmitted_by"].setdefault(vk, [])
                if dn not in lst2:
                    lst2.append(dn)
        for r in cause_rows:
            dk, cn = str(r.get("d_key") or "").strip(), str(r.get("c_name") or "").strip()
            if dk and cn:
                lst3 = out["causes_of"].setdefault(dk, [])
                if cn not in lst3:
                    lst3.append(cn)
        return out

    def get_crop_varieties_overview(self, crop_key: str, *, limit: int | None = None) -> dict[str, Any] | None:
        """Tổng hợp toàn bộ giống (:GiongCay) của một loài cây (:CayTrong) kèm bảng thông số so sánh đa tiêu chí."""
        ck = str(crop_key or "").strip()
        if not ck:
            return None
        cap = 500 if (limit is None or int(limit) <= 0) else max(1, min(int(limit), 500))
        if self.driver is None and self.local_index is not None:
            emap, rels = self._local_entity_map(), self._local_rels()
            crop = emap.get(ck)
            if not crop:
                crop = next((e for e in emap.values() if (e.get("crop_key") or e.get("entity_key") or e.get("key")) == ck), None)
            if not crop:
                return None
            ckey = self._local_entity_key(crop) or ck
            children = [(str(r.get("dst_key") or ""), r) for r in rels if r.get("rel_type") == "BAO_GOM" and r.get("src_key") == ckey]
            subgroups, direct_keys, subgrouped_var_keys = [], set(), set()
            seen_subgroups: set[str] = set()
            all_var_keys = set()
            other_crop_owned = {
                str(rr.get("dst_key") or "")
                for rr in rels
                if rr.get("rel_type") == "BAO_GOM"
                and str(rr.get("src_key") or "") != ckey
                and "CayTrong" in self._local_entity_labels(emap.get(str(rr.get("src_key") or ""), {}))
            }
            for child_key, _ in children:
                child = emap.get(child_key, {})
                ch_lbls = self._local_entity_labels(child)
                if "PhanNhomGiong" in ch_lbls:
                    if child_key in seen_subgroups:
                        continue
                    seen_subgroups.add(child_key)
                    vars_here: list[str] = []
                    frontier_pg = [child_key]
                    visited_pg = {child_key}
                    for _depth_pg in range(2):
                        nxt_pg: list[str] = []
                        for pg_node in frontier_pg:
                            for rr in rels:
                                if rr.get("rel_type") != "BAO_GOM" or str(rr.get("src_key") or "") != pg_node:
                                    continue
                                d_k = str(rr.get("dst_key") or "")
                                if not d_k or d_k in visited_pg:
                                    continue
                                visited_pg.add(d_k)
                                d_lbls = self._local_entity_labels(emap.get(d_k, {}))
                                if "GiongCay" in d_lbls and d_k not in other_crop_owned:
                                    vars_here.append(d_k)
                                elif "PhanNhomGiong" in d_lbls:
                                    nxt_pg.append(d_k)
                        frontier_pg = nxt_pg
                        if not frontier_pg:
                            break
                    subgrouped_var_keys.update(vars_here)
                    all_var_keys.update(vars_here)
                    subgroups.append({"name": str(child.get("ten") or ""), "count": len(set(vars_here)), "varieties": [str(emap.get(vk, {}).get("ten") or "") for vk in dict.fromkeys(vars_here) if emap.get(vk, {}).get("ten")][:50]})
                elif "GiongCay" in ch_lbls:
                    direct_keys.add(child_key)
            # Also exclude varieties assigned to ANY PhanNhomGiong within 1..2 BAO_GOM hops (parity with NOT (:PhanNhomGiong)-[:BAO_GOM*1..2]->(v))
            any_pg_assigned: set[str] = set(subgrouped_var_keys)
            for pg_k, pg_ent in emap.items():
                if "PhanNhomGiong" not in self._local_entity_labels(pg_ent):
                    continue
                fr_p = [pg_k]
                vis_p = {pg_k}
                for _d_p in range(2):
                    nxt_p: list[str] = []
                    for cur_p in fr_p:
                        for rr in rels:
                            if rr.get("rel_type") == "BAO_GOM" and str(rr.get("src_key") or "") == cur_p:
                                dk_p = str(rr.get("dst_key") or "")
                                if dk_p and dk_p not in vis_p:
                                    vis_p.add(dk_p)
                                    if "GiongCay" in self._local_entity_labels(emap.get(dk_p, {})):
                                        any_pg_assigned.add(dk_p)
                                    else:
                                        nxt_p.append(dk_p)
                    fr_p = nxt_p
                    if not fr_p:
                        break
            subgroups.sort(key=lambda s: (-int(s.get("count") or 0), str(s.get("name") or "")))
            direct_keys = {vk for vk in (direct_keys - any_pg_assigned) if vk not in other_crop_owned}
            all_var_keys.update(direct_keys)
            all_sample_names = list(dict.fromkeys(str(emap.get(vk, {}).get("ten") or "") for vk in all_var_keys if emap.get(vk, {}).get("ten")))
            facts_map = self._local_facts_by_subject()
            sorted_var_keys = sorted(
                all_var_keys,
                key=lambda vk: (
                    -sum(
                        1 for f in facts_map.get(vk, [])
                        if isinstance(f, dict) and is_safe_fact(f) and not f.get("ocr_temp_suspect") and not f.get("unit_anomaly")
                    ),
                    str(emap.get(vk, {}).get("ten") or vk),
                ),
            )
            varieties = []
            for vk in sorted_var_keys[:cap]:
                v = emap.get(vk, {})
                facts = [f for f in facts_map.get(vk, []) if isinstance(f, dict) and is_safe_fact(f) and not f.get("ocr_temp_suspect") and not f.get("unit_anomaly")]
                slots = {"duration": [], "yield_val": [], "height": [], "resistance": [], "quality": [], "other_traits": [], "evidence": []}
                for f in facts:
                    trait, value = str(f.get("trait_name") or "").strip(), str(f.get("raw_value") or f.get("summary") or "").strip()
                    if trait and value:
                        tn = norm_vi_key(trait)
                        target = (
                            "duration" if any(x in tn for x in ("thời gian sinh trưởng", "tgst", "ngày thu hoạch", "chu kỳ"))
                            else "yield_val" if "năng suất" in tn
                            else "height" if "chiều cao" in tn
                            else "resistance" if any(x in tn for x in ("kháng", "chống chịu", "chịu", "nhiễm", "sâu bệnh"))
                            else "quality" if any(x in tn for x in ("chất lượng", "đặc tính", "hương", "độ ngọt", "brix", "cơm", "gạo", "khối lượng quả", "trọng lượng quả"))
                            else "other_traits"
                        )
                        slots[target].append(value if target != "other_traits" else f"{trait}: {value}")
                    for ev in f.get("evidence") or []:
                        if isinstance(ev, dict) and ev.get("unit_id"):
                            slots["evidence"].append({"unit_id": str(ev.get("unit_id")), "page_title": str(ev.get("page_title") or crop.get("ten") or ""), "quote": str(ev.get("quote") or "")})
                varieties.append({"variety_key": vk, "variety_name": str(v.get("ten") or vk), "fact_count": len(facts), **{k: ("; ".join(dict.fromkeys(vals) if k != "other_traits" else vals) if k != "evidence" else vals[:1]) for k, vals in slots.items()}})
            return {"crop_key": ckey, "crop_name": str(crop.get("ten") or ck), "total_varieties": len(all_var_keys), "varieties_with_data": sum(1 for vk in all_var_keys if any(isinstance(f, dict) and is_safe_fact(f) and not f.get("ocr_temp_suspect") and not f.get("unit_anomaly") for f in facts_map.get(vk, []))), "subgroups": subgroups, "direct_unassigned_varieties": [str(emap.get(vk, {}).get("ten") or "") for vk in sorted(direct_keys) if emap.get(vk, {}).get("ten")], "varieties": varieties, "all_sample_names": all_sample_names}
        if self.driver is None:
            return None
        try:
            with self.driver.session(database=self.database) as sess:
                tot_row = sess.run(
                    """
                    MATCH (c:CayTrong)
                    WHERE coalesce(c.crop_key, c.key) = $ck
                    OPTIONAL MATCH (c)-[:BAO_GOM*1..3]->(v:GiongCay)
                    WHERE NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }
                    RETURN coalesce(c.crop_key, c.key) AS crop_key,
                           coalesce(c.ten, '') AS crop_name,
                           count(DISTINCT v) AS total_varieties,
                           collect(DISTINCT v.ten) AS all_sample_names,
                           [x IN collect(DISTINCT CASE WHEN v IS NOT NULL AND NOT (:PhanNhomGiong)-[:BAO_GOM*1..2]->(v) THEN v.ten ELSE null END) WHERE x IS NOT NULL] AS direct_unassigned_varieties
                    LIMIT 1
                    """,
                    ck=ck,
                ).single()
                if not tot_row:
                    return None
                crop_name = str(tot_row["crop_name"] or ck).strip()
                total_varieties = int(tot_row["total_varieties"] or 0)
                all_sample_names = [str(x).strip() for x in (tot_row["all_sample_names"] or []) if str(x or "").strip()]
                if total_varieties == 0:
                    return None

                sub_rows = sess.run(
                    """
                    MATCH (c:CayTrong)-[:BAO_GOM]->(pg:PhanNhomGiong)
                    WHERE coalesce(c.crop_key, c.key) = $ck
                      AND coalesce(pg.source_quarantined, false) = false
                    WITH c, pg
                    OPTIONAL MATCH (pg)-[:BAO_GOM*1..2]->(v:GiongCay)
                    WHERE coalesce(v.source_quarantined, false) = false
                      AND NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }
                    RETURN pg.ten AS name, count(DISTINCT v) AS cnt,
                           collect(DISTINCT coalesce(v.ten, '')) AS varieties
                    ORDER BY cnt DESC, pg.ten ASC
                    LIMIT 30
                    """,
                    ck=ck,
                ).data()

                _sub_var_norms = {
                    norm_vi_key(str(vn))
                    for s in sub_rows
                    for vn in (s.get("varieties") or [])
                    if str(vn or "").strip()
                }
                for _sr in sub_rows:
                    if isinstance(_sr.get("varieties"), list):
                        _sr["varieties"] = [
                            v for v in _sr["varieties"] if str(v or "").strip()
                        ][:50]
                raw_unassigned = tot_row.get("direct_unassigned_varieties")
                if isinstance(raw_unassigned, list):
                    direct_unassigned_varieties = [
                        str(x).strip() for x in raw_unassigned if str(x or "").strip()
                    ]
                else:
                    direct_unassigned_varieties = [
                        nm for nm in all_sample_names if norm_vi_key(nm) not in _sub_var_norms
                    ]

                with_data_row = sess.run(
                    """
                    MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)
                    WHERE coalesce(c.crop_key, c.key) = $ck
                      AND coalesce(q.source_quarantined, false) = false
                      AND coalesce(q.ocr_temp_suspect, false) = false
                      AND coalesce(q.unit_anomaly, false) = false
                      AND NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }
                    RETURN count(DISTINCT v) AS cnt
                    """,
                    ck=ck,
                ).single()
                varieties_with_data = int(with_data_row["cnt"] or 0) if with_data_row else 0

                top_vars = sess.run(
                    """
                    MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)
                    WHERE coalesce(c.crop_key, c.key) = $ck
                      AND NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }
                    OPTIONAL MATCH (v)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)
                    WHERE coalesce(q.source_quarantined, false) = false
                      AND coalesce(q.ocr_temp_suspect, false) = false
                      AND coalesce(q.unit_anomaly, false) = false
                    WITH v, count(DISTINCT q) AS obs_cnt
                    ORDER BY obs_cnt DESC, v.ten ASC
                    LIMIT $cap
                    RETURN coalesce(v.variety_key, v.key, v.entity_key) AS variety_key,
                           coalesce(v.ten, '') AS variety_name,
                           obs_cnt
                    """,
                    ck=ck,
                    cap=cap,
                ).data()

                vkeys = [
                    str(r["variety_key"])
                    for r in top_vars
                    if r.get("variety_key") and int(r.get("obs_cnt") or 0) > 0
                ]
                obs_rows: list[dict[str, Any]] = []
                if vkeys:
                    obs_rows = sess.run(
                        f"""
                        MATCH (v:GiongCay)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)
                        WHERE coalesce(v.variety_key, v.key, v.entity_key) IN $vkeys
                          AND coalesce(q.source_quarantined, false) = false
                          AND coalesce(q.ocr_temp_suspect, false) = false
                      AND coalesce(q.unit_anomaly, false) = false
                        OPTIONAL MATCH (q)-[:DO_TINH_TRANG]->(t:TinhTrang)
                        OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                        WHERE {_DOC_SAFE_FILTER}
                          AND {_UNIT_SAFE_FILTER}
                        RETURN coalesce(v.variety_key, v.key, v.entity_key) AS variety_key,
                               coalesce(t.ten, q.trait_name, '') AS trait_name,
                               coalesce(q.raw_value, '') AS raw_value,
                               coalesce(q.unit_raw, '') AS unit_raw,
                               coalesce(q.season, '') AS season,
                               coalesce(t.scale_json, '') AS scale_json,
                               u.unit_id AS unit_id,
                               doc.title AS page_title,
                               coalesce(ev.quote, '') AS quote
                        """,
                        vkeys=vkeys,
                    ).data()
        except _NEO4J_SAFE_ERRORS:
            return None

        buckets: dict[str, dict[str, Any]] = {}
        for vr in top_vars:
            vk = str(vr.get("variety_key") or "").strip()
            vn = str(vr.get("variety_name") or vk).strip()
            if not vk:
                continue
            buckets[vk] = {
                "variety_key": vk,
                "variety_name": vn,
                "fact_count": int(vr.get("obs_cnt") or 0),
                "duration": [],
                "yield_val": [],
                "height": [],
                "resistance": [],
                "quality": [],
                "other_traits": [],
                "evidence": [],
                "_seen": set(),
            }

        for r in obs_rows:
            vk = str(r.get("variety_key") or "").strip()
            b = buckets.get(vk)
            if not b:
                continue
            tn = str(r.get("trait_name") or "").strip()
            rv = str(r.get("raw_value") or "").strip()
            ur = str(r.get("unit_raw") or "").strip()
            ssn = str(r.get("season") or "").strip()
            if tn and rv:
                val = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
                s_meta_raw = str(r.get("scale_json") or "").strip()
                s_meta = None
                if s_meta_raw:
                    try:
                        parsed_sm = json.loads(s_meta_raw)
                        if isinstance(parsed_sm, dict):
                            s_meta = parsed_sm
                    except (json.JSONDecodeError, ValueError):
                        s_meta = None
                val = annotate_agronomic_scale(tn, val, scale_meta=s_meta)
                if ssn and ssn.lower() not in val.lower():
                    val = f"{val} ({ssn})"
                tn_low = norm_vi_key(tn)
                val_low = norm_vi_key(val)
                # Bổ sung nhãn tính trạng cho giá trị quá cụt thiếu ngữ cảnh (vd "tốt", "trung bình", "cấp 1 đến 3")
                is_bare_adj = len(val_low.split()) <= 2 and val_low in {
                    "tốt", "khá", "khá tốt", "giỏi", "rất tốt", "đẹp", "ngon", "cao", "khá cao",
                    "thấp", "mạnh", "rất mạnh", "kém", "rất kém", "yếu", "ổn định", "bình thường",
                    "trung bình", "nhẹ", "nặng",
                }
                if any(k in tn_low for k in ("thời gian sinh trưởng", "tgst", "ngày thu hoạch", "chu kỳ")):
                    slot = "duration"
                elif "năng suất" in tn_low:
                    slot = "yield_val"
                    if is_bare_adj and tn_low != "năng suất":
                        val = f"{tn}: {val}"
                elif "chiều cao" in tn_low:
                    slot = "height"
                elif any(k in tn_low for k in ("kháng", "chống chịu", "sâu bệnh", "nhiễm", "chịu mặn", "chịu phèn", "chịu hạn")):
                    slot = "resistance"
                    needs_res_label = is_bare_adj or (
                        bool(re.match(r"^(?:cấp\s+)?\d", val_low))
                        and not any(w in val_low for w in ("kháng", "chịu", "nhiễm", "rầy", "đạo ôn", "bạc lá", "sâu", "bệnh"))
                    )
                    if needs_res_label:
                        val = f"{tn}: {val}"
                elif any(k in tn_low for k in ("chất lượng", "đặc tính", "hương thơm", "cơm", "gạo", "độ ngọt", "brix", "hương vị", "khối lượng quả", "trọng lượng quả")):
                    slot = "quality"
                    if is_bare_adj:
                        val = f"{tn}: {val}"
                else:
                    slot = "other_traits"
                    val = f"{tn}: {val}"
                sig = (slot, re.sub(r"\s*[–—-]\s*", "-", norm_vi_key(val)))
                if sig not in b["_seen"]:
                    b["_seen"].add(sig)
                    b[slot].append(val)
            uid = str(r.get("unit_id") or "").strip()
            if uid and not b["evidence"]:
                b["evidence"].append({
                    "unit_id": uid,
                    "page_title": str(r.get("page_title") or crop_name).strip(),
                    "quote": str(r.get("quote") or "").strip(),
                })

        varieties_out: list[dict[str, Any]] = []
        for vr in top_vars:
            vk = str(vr.get("variety_key") or "").strip()
            b = buckets.get(vk)
            if not b:
                continue
            varieties_out.append({
                "variety_key": b["variety_key"],
                "variety_name": b["variety_name"],
                "fact_count": b["fact_count"],
                "duration": "; ".join(b["duration"][:2]),
                "yield_val": "; ".join(b["yield_val"][:2]),
                "height": "; ".join(b["height"][:1]),
                "resistance": "; ".join(b["resistance"][:2]),
                "quality": "; ".join(b["quality"][:2]),
                "other_traits": b["other_traits"][:2],
                "evidence": b["evidence"],
            })

        return {
            "crop_key": str(tot_row["crop_key"] or ck).strip(),
            "crop_name": crop_name,
            "total_varieties": total_varieties,
            "varieties_with_data": varieties_with_data,
            "subgroups": [
                {
                    "name": str(s["name"]).strip(),
                    "count": int(s["cnt"] or 0),
                    "varieties": list(dict.fromkeys(
                        clean_name
                        for raw_name in (s.get("varieties") or [])
                        if (clean_name := str(raw_name or "").strip())
                    )),
                }
                for s in sub_rows
                if s.get("name")
            ],
            "direct_unassigned_varieties": direct_unassigned_varieties,
            "varieties": varieties_out,
            "all_sample_names": all_sample_names,
        }

    def get_edges_by_rel_types(
        self,
        rel_types: list[str],
        *,
        target_filter: str = "",
        target_keys: list[str] | set[str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Lấy trực tiếp các cạnh hợp lệ thuộc danh sách `rel_types` toàn kho (phục vụ truy vấn quan hệ không neo cây)."""
        rtypes = [str(r).strip() for r in (rel_types or []) if str(r or "").strip() and str(r).isidentifier()]
        if self.driver is None or not rtypes:
            return []
        rt_expr = "|".join(rtypes)
        tf = str(target_filter or "").strip().lower()
        tkeys = [str(k).strip() for k in (target_keys or []) if str(k or "").strip()]
        has_cap = limit is not None and int(limit) > 0
        limit_clause = "LIMIT $cap" if has_cap else ""
        params: dict[str, Any] = {"tf": tf, "tkeys": tkeys}
        if has_cap:
            params["cap"] = int(limit)
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (s:ThucTheCayTrong|KhaiNiemMien)-[r:{rt_expr}]->(t:ThucTheCayTrong|KhaiNiemMien)
                    WHERE {_REL_SAFE_FILTER}
                      AND coalesce(s.ten, '') <> '' AND coalesce(t.ten, '') <> ''
                      AND ($tf = '' OR toLower(coalesce(t.ten, '')) CONTAINS $tf OR toLower(coalesce(s.ten, '')) CONTAINS $tf)
                      AND (
                        size($tkeys) = 0
                        OR coalesce(t.variety_key, t.crop_key, t.concept_key, t.key, t.entity_key, '') IN $tkeys
                        OR coalesce(s.variety_key, s.crop_key, s.concept_key, s.key, s.entity_key, '') IN $tkeys
                      )
                    RETURN DISTINCT coalesce(s.variety_key, s.crop_key, s.concept_key, s.key, s.entity_key, '') AS src_key,
                           coalesce(s.ten, '') AS src_name,
                           labels(s) AS src_labels,
                           type(r) AS rel_type,
                           coalesce(t.variety_key, t.crop_key, t.concept_key, t.key, t.entity_key, '') AS dst_key,
                           coalesce(t.ten, '') AS dst_name,
                           labels(t) AS dst_labels,
                           coalesce(r.unit_id, '') AS unit_id,
                           coalesce(r.quote, '') AS quote
                    {limit_clause}
                    """,
                    **params,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        return [
            {
                "src_key": str(r.get("src_key") or "").strip(),
                "src_name": str(r.get("src_name") or "").strip(),
                "src_labels": [lb for lb in (r.get("src_labels") or []) if lb not in {"ThucTheCayTrong", "KhaiNiemMien"}],
                "rel_type": str(r.get("rel_type") or "").strip(),
                "dst_key": str(r.get("dst_key") or "").strip(),
                "dst_name": str(r.get("dst_name") or "").strip(),
                "dst_labels": [lb for lb in (r.get("dst_labels") or []) if lb not in {"ThucTheCayTrong", "KhaiNiemMien"}],
                "unit_id": str(r.get("unit_id") or "").strip(),
                "quote": str(r.get("quote") or "").strip(),
            }
            for r in rows
            if str(r.get("src_key") or "").strip() and str(r.get("dst_key") or "").strip()
        ]

    def find_concept_nodes_by_aliases(
        self,
        aliases: list[str],
        *,
        labels: tuple[str, ...] = (
            "DieuKienMoiTruong",
            "SanPhamVatTu",
            "HoatChatDuongChat",
            "TrieuChung",
            "TinhTrang",
            "GiaiDoanSinhTruong",
            "BoPhanCay",
            "CongDungSanPham",
            "TaiNguyenGen",
            "SauBenh",
        ),
        limit: int = 24,
    ) -> list[dict[str, Any]]:
        """Tìm các nút khái niệm/môi trường trên Neo4j theo danh sách alias có hậu kiểm ranh giới từ."""
        if self.driver is None or not aliases or not labels:
            return []
        als = list(dict.fromkeys(norm_vi_key(str(a or "")) for a in aliases if len(norm_vi_key(str(a or ""))) >= 2))[:8]
        safe_labels = [str(lb).strip() for lb in labels if str(lb).strip().isidentifier()]
        if not als or not safe_labels:
            return []
        cap = max(1, min(int(limit), 80))
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (n)
                    WHERE any(lb IN labels(n) WHERE lb IN $labels)
                      AND coalesce(n.ten, '') <> ''
                      AND (
                        any(al IN $als WHERE toLower(coalesce(n.ten, '')) CONTAINS al)
                        OR any(cg IN coalesce(n.cach_goi, []) WHERE any(al IN $als WHERE toLower(toString(cg)) CONTAINS al))
                      )
                    RETURN coalesce(n.variety_key, n.crop_key, n.concept_key, n.key, n.entity_key, '') AS entity_key,
                           [lb IN labels(n) WHERE lb IN $labels][0] AS label,
                           coalesce(n.ten, '') AS ten,
                           coalesce(n.cach_goi, []) AS cach_goi,
                           EXISTS {{
                             MATCH (n)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)
                             WHERE {_DOC_SAFE_FILTER}
                           }} AS has_dedicated_page
                    LIMIT $raw_cap
                    """,
                    labels=safe_labels,
                    als=als,
                    raw_cap=max(cap * 3, 40),
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for r in rows:
            ek = str(r.get("entity_key") or "").strip()
            ten = str(r.get("ten") or "").strip()
            cgs = [str(x).strip() for x in (r.get("cach_goi") or []) if str(x or "").strip()]
            if not ek or not ten or ek in seen:
                continue
            names_n = [norm_vi_key(ten), *(norm_vi_key(c) for c in cgs)]
            if not any(
                nm == al or (len(al) >= 4 and re.search(rf"(?<!\w){re.escape(al)}(?!\w)", nm))
                for nm in names_n
                for al in als
                if nm
            ):
                continue
            seen.add(ek)
            out.append({
                "entity_key": ek,
                "label": str(r.get("label") or ""),
                "ten": ten,
                "cach_goi": cgs,
                "has_dedicated_page": bool(r.get("has_dedicated_page")),
            })
            if len(out) >= cap:
                break
        return out

    def get_trait_metric_examples(
        self,
        trait_keywords: list[str],
        *,
        trait_families: list[str] | None = None,
        require_numeric: bool = False,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Lấy các ví dụ `QuanSatTinhTrang` khớp từ khóa tên chỉ tiêu và/hoặc nhóm `trait_family`."""
        if self.driver is None:
            return []
        kws = [str(k).strip().lower() for k in (trait_keywords or []) if str(k or "").strip()]
        fams = [str(f).strip() for f in (trait_families or []) if str(f or "").strip()]
        if not kws and not fams:
            return []
        cap = max(1, min(int(limit), 300))
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (s:ThucTheCayTrong)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                    WHERE coalesce(q.source_quarantined, false) = false
                      AND coalesce(q.ocr_temp_suspect, false) = false
                      AND coalesce(q.unit_anomaly, false) = false
                      AND (
                        (size($kws) > 0 AND size($fams) > 0 AND any(k IN $kws WHERE toLower(coalesce(t.ten, '')) CONTAINS k) AND coalesce(q.trait_family, '') IN $fams)
                        OR (size($kws) > 0 AND size($fams) = 0 AND any(k IN $kws WHERE toLower(coalesce(t.ten, '')) CONTAINS k))
                        OR (size($kws) = 0 AND size($fams) > 0 AND coalesce(q.trait_family, '') IN $fams)
                      )
                      AND (NOT $req_num OR q.gia_tri_min IS NOT NULL OR q.gia_tri_max IS NOT NULL OR coalesce(q.raw_value, '') =~ '.*\\d.*')
                    OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                    RETURN q.fact_id AS fact_id,
                           'QuanSatTinhTrang' AS fact_type,
                           coalesce(s.variety_key, s.crop_key, s.key, '') AS subject_key,
                           CASE WHEN s:GiongCay THEN 'GiongCay' ELSE 'CayTrong' END AS subject_label,
                           coalesce(s.ten, '') AS subject_name,
                           coalesce(t.ten, '') AS trait_name,
                           coalesce(q.trait_family, '') AS trait_family,
                           coalesce(q.raw_value, '') AS raw_value,
                           coalesce(q.unit_raw, '') AS unit_raw,
                           q.gia_tri_min AS gia_tri_min,
                           q.gia_tri_max AS gia_tri_max,
                           q.canonical_value_min AS canonical_value_min,
                           q.canonical_value_max AS canonical_value_max,
                           coalesce(q.canonical_unit, '') AS canonical_unit,
                           [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, '')}} END) WHERE ev_i IS NOT NULL] AS evidence
                    LIMIT $cap
                    """,
                    kws=kws[:8],
                    fams=fams[:8],
                    req_num=bool(require_numeric),
                    cap=cap,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        return [
            {
                **r,
                "evidence": [ev for ev in (r.get("evidence") or []) if isinstance(ev, dict) and ev.get("unit_id")],
            }
            for r in rows
            if r.get("fact_id") and str(r.get("raw_value") or "").strip()
        ]

    def get_practice_concept_evidence(
        self,
        keyword_phrases: list[str],
        *,
        phases: list[str] | None = None,
        limit: int = 24,
    ) -> dict[str, list[dict[str, Any]]]:
        """Lấy dữ kiện `BuocCanhTac`/`HuongDanDacTri` và đoạn văn chứa cụm thuật ngữ kỹ thuật canh tác."""
        if self.driver is None:
            return {"facts": [], "units": []}
        kws = [str(k).strip().lower() for k in (keyword_phrases or []) if str(k or "").strip()]
        phs = [str(p).strip() for p in (phases or []) if str(p or "").strip()]
        if not kws:
            return {"facts": [], "units": []}
        cap = max(1, min(int(limit), 40))
        try:
            with self.driver.session(database=self.database) as sess:
                f_rows = sess.run(
                    f"""
                    MATCH (s:ThucTheCayTrong)-[:CO_BUOC_CANH_TAC|CO_HUONG_DAN_DAC_TRI]->(f:DuKienNongHoc)
                    WHERE coalesce(f.source_quarantined, false) = false
                      AND coalesce(f.ocr_temp_suspect, false) = false
                      AND (
                        any(k IN $kws WHERE toLower(coalesce(f.summary, '') + ' ' + coalesce(f.timing_text, '') + ' ' + coalesce(f.dosage_text, '')) CONTAINS k)
                        OR (size($phs) > 0 AND coalesce(f.phase, '') IN $phs AND any(k IN $kws WHERE toLower(coalesce(f.summary, '')) CONTAINS k))
                      )
                    OPTIONAL MATCH (f)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                    RETURN f.fact_id AS fact_id,
                           CASE WHEN f:HuongDanDacTri THEN 'HuongDanDacTri' ELSE 'BuocCanhTac' END AS fact_type,
                           coalesce(s.ten, '') AS subject_name,
                           coalesce(f.summary, '') AS summary,
                           coalesce(f.timing_text, '') AS timing_text,
                           [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, '')}} END) WHERE ev_i IS NOT NULL] AS evidence
                    LIMIT $cap
                    """,
                    kws=kws[:6],
                    phs=phs[:4],
                    cap=cap,
                ).data()
                u_rows = sess.run(
                    f"""
                    MATCH (doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                      AND any(k IN $kws WHERE toLower(coalesce(u.clean_text, '')) CONTAINS k)
                    RETURN u.unit_id AS unit_id,
                           doc.page_id AS page_id,
                           doc.title AS page_title,
                           coalesce(u.heading_path, u.section_path, '') AS section_path,
                           u.clean_text AS clean_text
                    LIMIT 12
                    """,
                    kws=kws[:6],
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return {"facts": [], "units": []}
        return {"facts": f_rows, "units": u_rows}

    def get_all_banned_material_facts(self, *, limit: int = 25) -> list[dict[str, Any]]:
        """Lấy toàn bộ dữ kiện `DuKienNongHoc` đã gắn cờ `banned_or_withdrawn_vn` trong Neo4j."""
        if self.driver is None:
            return []
        cap = max(1, min(int(limit), 50))
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (f:DuKienNongHoc)
                    WHERE f.regulatory_status = 'banned_or_withdrawn_vn'
                      AND coalesce(f.source_quarantined, false) = false
                    OPTIONAL MATCH (f)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                    OPTIONAL MATCH (subj_n:ThucTheCayTrong)-[:CO_QUAN_SAT|CO_BUOC_CANH_TAC|CO_HUONG_DAN_DAC_TRI]->(f)
                    RETURN f.fact_id AS fact_id,
                           coalesce(f.fact_type, [lbl IN labels(f) WHERE lbl <> 'DuKienNongHoc'][0], 'HuongDanDacTri') AS fact_type,
                           coalesce(CASE WHEN coalesce(f.subject_name, '') <> '' THEN f.subject_name ELSE null END, subj_n.ten, '') AS subject_name,
                           coalesce(f.summary, '') AS summary,
                           coalesce(f.regulatory_status, 'banned_or_withdrawn_vn') AS regulatory_status,
                           coalesce(f.banned_materials, []) AS banned_materials,
                           [ev_i IN collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: doc.title, quote: coalesce(ev.quote, '')}} END) WHERE ev_i IS NOT NULL] AS evidence
                    LIMIT $cap
                    """,
                    cap=cap,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        return [
            {
                **r,
                "evidence": [e for e in (r.get("evidence") or []) if isinstance(e, dict) and e.get("unit_id")],
            }
            for r in rows
        ]

    def get_nutrient_member_plants(
        self,
        nutrient_keys: list[str],
        *,
        nutrient_names: list[str] | None = None,
        crop_keys: list[str] | None = None,
        limit: int = 80,
    ) -> dict[str, Any] | None:
        """Truy xuất nghịch đảo cây/giống cung cấp dưỡng chất qua `CUNG_CAP_DUONG_CHAT` và `QuanSatTinhTrang` dinh dưỡng."""
        nkeys = [str(k).strip() for k in (nutrient_keys or []) if str(k or "").strip()]
        nnames = [str(n).strip().lower() for n in (nutrient_names or []) if str(n or "").strip()]
        ckeys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        if (not nkeys and not nnames) or (self.driver is None and self.local_index is None):
            return None
        cap = max(1, min(int(limit), 150))
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            rels = self._local_rels()
            _, plant_to_crop = self._local_crop_varieties_index()
            nkey_set = set(nkeys[:6])
            nnames_slice = nnames[:6]
            nnames_fold = [fold_text(nn) for nn in nnames_slice if fold_text(nn)]
            ckey_set = set(ckeys[:6])

            def _matches_nutrient_name(cand: str) -> bool:
                low = (cand or "").strip().lower()
                if not low:
                    return False
                fld = fold_text(low)
                return any(nn in low for nn in nnames_slice) or any(nf in fld for nf in nnames_fold)

            edge_rows: list[dict[str, Any]] = []
            for r in rels:
                if r.get("rel_type") != "CUNG_CAP_DUONG_CHAT":
                    continue
                pk = str(r.get("src_key") or "").strip()
                nk = str(r.get("dst_key") or "").strip()
                pent = emap.get(pk, {})
                nent = emap.get(nk, {})
                plbls = self._local_entity_labels(pent)
                if not any(lb in {"CayTrong", "GiongCay", "PhanNhomGiong"} for lb in plbls):
                    continue
                n_ten = str(nent.get("ten") or r.get("dst_name") or "").strip()
                if not (nk in nkey_set or _matches_nutrient_name(n_ten)):
                    continue
                if ckey_set and pk not in ckey_set and plant_to_crop.get(pk, "") not in ckey_set:
                    continue
                edge_rows.append({
                    "plant_key": pk,
                    "plant_name": str(pent.get("ten") or r.get("src_name") or "").strip(),
                    "plant_label": "GiongCay" if "GiongCay" in plbls else ("CayTrong" if "CayTrong" in plbls else "PhanNhomGiong"),
                    "nutrient_key": nk,
                    "nutrient_name": n_ten,
                    "value_text": "",
                })
                if len(edge_rows) >= cap:
                    break

            obs_rows: list[dict[str, Any]] = []
            if nnames_slice:
                facts_pool = list(self._local_rows("facts"))
                if not facts_pool:
                    facts_pool = [f for fl in self._local_facts_by_subject().values() for f in (fl or ())]
                for f in facts_pool:
                    if (
                        not isinstance(f, dict)
                        or not is_safe_fact(f)
                        or f.get("ocr_temp_suspect")
                        or f.get("unit_anomaly")
                        or str(f.get("trait_family") or "") != "ham_luong_dinh_duong"
                    ):
                        continue
                    t_ten = str(f.get("trait_name") or "").strip()
                    if not _matches_nutrient_name(t_ten):
                        continue
                    pk = str(f.get("subject_key") or "").strip()
                    pent = emap.get(pk, {})
                    plbls = self._local_entity_labels(pent)
                    if not any(lb in {"CayTrong", "GiongCay"} for lb in plbls):
                        continue
                    if ckey_set and pk not in ckey_set and plant_to_crop.get(pk, "") not in ckey_set:
                        continue
                    obs_rows.append({
                        "plant_key": pk,
                        "plant_name": str(pent.get("ten") or f.get("subject_name") or "").strip(),
                        "plant_label": "GiongCay" if "GiongCay" in plbls else "CayTrong",
                        "nutrient_key": "",
                        "nutrient_name": t_ten,
                        "value_text": f"{str(f.get('raw_value') or '').strip()} {str(f.get('unit_raw') or '').strip()}".strip(),
                    })
                    if len(obs_rows) >= cap:
                        break
        else:
            try:
                with self.driver.session(database=self.database) as sess:
                    edge_rows = sess.run(
                        f"""
                        MATCH (p)-[r:CUNG_CAP_DUONG_CHAT]->(n:HoatChatDuongChat)
                        WHERE (p:CayTrong OR p:GiongCay OR p:PhanNhomGiong)
                          AND {_REL_SAFE_FILTER}
                          AND (coalesce(n.concept_key, n.key, '') IN $nkeys OR any(nn IN $nnames WHERE toLower(coalesce(n.ten, '')) CONTAINS nn))
                          AND (size($ckeys) = 0 OR coalesce(p.crop_key, p.key, '') IN $ckeys
                               OR (p:GiongCay AND EXISTS {{ MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(p)
                                                            WHERE coalesce(c.crop_key, c.key, '') IN $ckeys }}))
                        RETURN DISTINCT coalesce(p.variety_key, p.crop_key, p.key, '') AS plant_key,
                               coalesce(p.ten, '') AS plant_name,
                               CASE WHEN p:GiongCay THEN 'GiongCay' WHEN p:CayTrong THEN 'CayTrong' ELSE 'PhanNhomGiong' END AS plant_label,
                               coalesce(n.concept_key, n.key, '') AS nutrient_key,
                               coalesce(n.ten, '') AS nutrient_name,
                               '' AS value_text
                        LIMIT $cap
                        """,
                        nkeys=nkeys[:6],
                        nnames=nnames[:6],
                        ckeys=ckeys[:6],
                        cap=cap,
                    ).data()
                    obs_rows = sess.run(
                        """
                        MATCH (p)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                        WHERE (p:CayTrong OR p:GiongCay)
                          AND coalesce(q.source_quarantined, false) = false
                          AND coalesce(q.ocr_temp_suspect, false) = false
                          AND coalesce(q.unit_anomaly, false) = false
                          AND coalesce(q.trait_family, '') = 'ham_luong_dinh_duong'
                          AND size($nnames) > 0
                          AND any(nn IN $nnames WHERE toLower(coalesce(t.ten, '')) CONTAINS nn)
                          AND (size($ckeys) = 0 OR coalesce(p.crop_key, p.key, '') IN $ckeys
                               OR (p:GiongCay AND EXISTS { MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(p)
                                                            WHERE coalesce(c.crop_key, c.key, '') IN $ckeys }))
                        RETURN DISTINCT coalesce(p.variety_key, p.crop_key, p.key, '') AS plant_key,
                               coalesce(p.ten, '') AS plant_name,
                               CASE WHEN p:GiongCay THEN 'GiongCay' ELSE 'CayTrong' END AS plant_label,
                               '' AS nutrient_key,
                               coalesce(t.ten, '') AS nutrient_name,
                               trim(coalesce(q.raw_value, '') + ' ' + coalesce(q.unit_raw, '')) AS value_text
                        LIMIT $cap
                        """,
                        nnames=nnames[:6],
                        ckeys=ckeys[:6],
                        cap=cap,
                    ).data()
            except _NEO4J_SAFE_ERRORS as exc:
                logger.warning("Neo4j query failed in get_nutrient_member_plants: %s", exc)
                return None
        plants: list[dict[str, Any]] = []
        seen_pk: set[str] = set()
        nutrients_map: dict[str, dict[str, str]] = {}
        for r in [*edge_rows, *obs_rows]:
            pk = str(r.get("plant_key") or "").strip()
            pn = str(r.get("plant_name") or "").strip()
            nk = str(r.get("nutrient_key") or "").strip()
            nn = str(r.get("nutrient_name") or "").strip()
            if nk and nn and nk not in nutrients_map:
                nutrients_map[nk] = {"nutrient_key": nk, "nutrient_name": nn}
            if not pk or not pn or pk in seen_pk:
                continue
            seen_pk.add(pk)
            plants.append({
                "plant_key": pk,
                "plant_name": pn,
                "plant_label": str(r.get("plant_label") or "CayTrong"),
                "nutrient_key": nk,
                "nutrient_name": nn,
                "value_text": str(r.get("value_text") or "").strip(),
            })
        if not plants:
            return None
        plants.sort(key=lambda x: (0 if x["plant_label"] == "CayTrong" else 1, norm_vi_key(x["plant_name"])))
        if not nutrients_map and nnames:
            nutrients_map["q"] = {"nutrient_key": nkeys[0] if nkeys else "", "nutrient_name": (nutrient_names or [""])[0]}
        return {"nutrients": list(nutrients_map.values()), "plants": plants}

    def get_season_member_plants(
        self,
        season_terms: list[str],
        *,
        crop_keys: list[str] | None = None,
        limit: int = 80,
    ) -> dict[str, Any] | None:
        """Truy xuất nghịch đảo cây/giống gieo trồng hoặc có thông số theo mùa vụ."""
        terms = [str(t).strip().lower() for t in (season_terms or []) if str(t or "").strip()]
        ckeys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        if self.driver is None or not terms:
            return None
        cap = max(1, min(int(limit), 150))
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (p)-[:CO_QUAN_SAT|CO_BUOC_CANH_TAC]->(f:DuKienNongHoc)
                    WHERE (p:CayTrong OR p:GiongCay)
                      AND coalesce(p.source_quarantined, false) = false
                      AND coalesce(f.source_quarantined, false) = false
                      AND coalesce(f.ocr_temp_suspect, false) = false
                      AND any(t IN $terms WHERE toLower(coalesce(f.season, '') + ' ' + coalesce(f.summary, '')) CONTAINS t)
                    WITH p, f
                    OPTIONAL MATCH (parent:CayTrong)-[:BAO_GOM*1..3]->(p)
                    WITH p, f, parent
                    WHERE (size($ckeys) = 0 OR coalesce(p.crop_key, p.key, '') IN $ckeys
                           OR coalesce(parent.crop_key, parent.key, '') IN $ckeys)
                    OPTIONAL MATCH (f)-[:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                    RETURN DISTINCT coalesce(p.variety_key, p.crop_key, p.key, '') AS plant_key,
                           coalesce(p.ten, '') AS plant_name,
                           CASE WHEN p:GiongCay THEN 'GiongCay' ELSE 'CayTrong' END AS plant_label,
                           coalesce(f.summary, '') AS detail,
                           head([uid IN collect(DISTINCT u.unit_id) WHERE uid IS NOT NULL]) AS unit_id
                    LIMIT $cap
                    """,
                    terms=terms[:6],
                    ckeys=ckeys[:6],
                    cap=cap,
                ).data()
        except _NEO4J_SAFE_ERRORS as exc:
            logger.warning("Neo4j query failed in get_season_member_plants: %s", exc)
            return None
        plants: list[dict[str, Any]] = []
        seen_pk: set[str] = set()
        for r in rows:
            pk = str(r.get("plant_key") or "").strip()
            pn = str(r.get("plant_name") or "").strip()
            if not pk or not pn or pk in seen_pk:
                continue
            seen_pk.add(pk)
            plants.append({
                "plant_key": pk,
                "plant_name": pn,
                "plant_label": str(r.get("plant_label") or "CayTrong"),
                "detail": str(r.get("detail") or "").strip()[:220],
                "unit_id": str(r.get("unit_id") or "").strip(),
            })
        if not plants:
            return None
        plants.sort(key=lambda x: (0 if x["plant_label"] == "CayTrong" else 1, norm_vi_key(x["plant_name"])))
        return {"plants": plants}

    def get_dual_stress_varieties(
        self,
        stress_terms: list[str],
        *,
        crop_keys: list[str] | None = None,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        """Q52: Find varieties whose positive observations collectively cover every stress term."""
        terms = list(dict.fromkeys(str(t).strip().lower() for t in (stress_terms or []) if str(t or "").strip()))
        ckeys = [str(k).strip() for k in (crop_keys or []) if str(k or "").strip()]
        if len(terms) < 2 or (self.driver is None and self.local_index is None):
            return []
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            crop_to_vars, _ = self._local_crop_varieties_index()
            allowed_vkeys: set[str] | None = None
            if ckeys:
                allowed_vkeys = set()
                for ck in ckeys[:6]:
                    allowed_vkeys.update(crop_to_vars.get(ck, set()))
            by_subject = self._local_facts_by_subject()
            raw_units = self._local_rows("text_units")
            has_units_catalog = bool(raw_units)
            safe_unit_ids = {
                str(u.get("unit_id") or u.get("chunk_id") or "").strip()
                for u in raw_units
                if is_safe_text_unit(u) and _is_local_rel_and_unit_safe(u)
            }
            neg_re = re.compile(r"(?:nhạy cảm|mẫn cảm|không chịu|kém|yếu|nhiễm nặng|nhay cam|man cam|khong chiu|nhiem nang)", re.IGNORECASE)
            terms_fold = [fold_text(t) for t in terms]
            rows: list[dict[str, Any]] = []
            for vk, vent in emap.items():
                if "GiongCay" not in self._local_entity_labels(vent):
                    continue
                if allowed_vkeys is not None and vk not in allowed_vkeys:
                    continue
                vname = str(vent.get("ten") or "").strip()
                if not vname:
                    continue
                v_facts = [
                    f for f in by_subject.get(vk, [])
                    if isinstance(f, dict)
                    and is_safe_fact(f)
                    and not f.get("ocr_temp_suspect")
                    and not f.get("unit_anomaly")
                    and (
                        str(f.get("fact_type") or "") == "QuanSatTinhTrang"
                        or (not f.get("fact_type") and bool(f.get("trait_name")))
                    )
                ]
                covered_terms: set[int] = set()
                tol_vals: list[str] = []
                yield_vals: list[str] = []
                ev_list: list[dict[str, str]] = []
                seen_ev_uids: set[str] = set()
                for f in v_facts:
                    tn = str(f.get("trait_name") or "").strip()
                    rv = str(f.get("raw_value") or "").strip()
                    ur = str(f.get("unit_raw") or "").strip()
                    if str(f.get("trait_family") or "") == "nang_suat" and rv:
                        yv = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
                        if yv and yv not in yield_vals:
                            yield_vals.append(yv)
                    blob_l = f"{tn} {rv}".lower()
                    blob_f = fold_text(blob_l)
                    if neg_re.search(blob_l) or neg_re.search(blob_f):
                        continue
                    matched_here = False
                    for idx_t, (st_l, st_f) in enumerate(zip(terms, terms_fold)):
                        if st_l in blob_l or st_f in blob_f:
                            covered_terms.add(idx_t)
                            matched_here = True
                    if matched_here:
                        tv = f"{tn}: {rv}"
                        if tv not in tol_vals:
                            tol_vals.append(tv)
                        for ev in f.get("evidence") or []:
                            if not isinstance(ev, dict):
                                continue
                            uid_e = str(ev.get("unit_id") or "").strip()
                            if not uid_e or uid_e in seen_ev_uids:
                                continue
                            if has_units_catalog and uid_e not in safe_unit_ids:
                                continue
                            seen_ev_uids.add(uid_e)
                            ev_list.append({
                                "unit_id": uid_e,
                                "page_title": str(ev.get("page_title") or vname),
                                "quote": str(ev.get("quote") or ""),
                            })
                if len(covered_terms) == len(terms):
                    rows.append({
                        "variety_key": vk,
                        "variety_name": vname,
                        "tolerance_vals": tol_vals,
                        "yield_vals": yield_vals,
                        "evidence": ev_list,
                    })
            rows.sort(key=lambda r: (-len(r["tolerance_vals"]), -len(r["yield_vals"]), str(r["variety_name"])))
            return rows[:max(1, int(limit))]
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (v:GiongCay)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                    WHERE coalesce(q.source_quarantined, false) = false
                      AND coalesce(q.ocr_temp_suspect, false) = false
                      AND coalesce(q.unit_anomaly, false) = false
                      AND (
                        size($ckeys) = 0
                        OR EXISTS {{
                          MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v)
                          WHERE coalesce(c.crop_key, c.key, '') IN $ckeys
                        }}
                      )
                      AND any(st IN $terms WHERE toLower(coalesce(t.ten, '') + ' ' + coalesce(q.raw_value, '')) CONTAINS st)
                      AND NOT (toLower(coalesce(t.ten, '') + ' ' + coalesce(q.raw_value, '')) =~ '.*(nhạy cảm|mẫn cảm|không chịu|kém|yếu|nhiễm nặng).*')
                    WITH v, collect(DISTINCT {{q: q, trait_name: coalesce(t.ten, '')}}) AS stress_obs
                    WHERE all(st IN $terms WHERE any(obs IN stress_obs
                      WHERE toLower(obs.trait_name + ' ' + coalesce(obs.q.raw_value, '')) CONTAINS st))
                    UNWIND stress_obs AS obs
                    WITH v, obs.q AS q, obs.trait_name AS trait_name
                    OPTIONAL MATCH (v)-[:CO_QUAN_SAT]->(qy:QuanSatTinhTrang)
                    WHERE coalesce(qy.source_quarantined, false) = false
                      AND coalesce(qy.ocr_temp_suspect, false) = false
                      AND qy.trait_family = 'nang_suat'
                    OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {_DOC_SAFE_FILTER}
                      AND {_UNIT_SAFE_FILTER}
                      AND {_rel_safe_filter("ev")}
                    WITH v,
                         [x IN collect(DISTINCT CASE WHEN any(st IN $terms WHERE toLower(trait_name + ' ' + coalesce(q.raw_value, '')) CONTAINS st) THEN trait_name + ': ' + coalesce(q.raw_value, '') ELSE null END) WHERE x IS NOT NULL] AS tolerance_vals,
                         collect(DISTINCT CASE WHEN coalesce(qy.raw_value, '') <> '' THEN coalesce(qy.raw_value, '') + CASE WHEN coalesce(qy.unit_raw, '') <> '' AND NOT toLower(coalesce(qy.raw_value, '')) CONTAINS toLower(coalesce(qy.unit_raw, '')) THEN ' ' + qy.unit_raw ELSE '' END ELSE null END) AS yield_vals,
                         collect(DISTINCT CASE WHEN u IS NULL THEN null ELSE {{unit_id: u.unit_id, page_title: coalesce(doc.title, v.ten, ''), quote: coalesce(ev.quote, '')}} END) AS all_evidence
                    RETURN coalesce(v.variety_key, v.key, '') AS variety_key,
                           coalesce(v.ten, '') AS variety_name,
                           tolerance_vals,
                           yield_vals,
                           [ev_i IN all_evidence WHERE ev_i IS NOT NULL] AS evidence
                    ORDER BY size(tolerance_vals) DESC, size(yield_vals) DESC, variety_name ASC
                    LIMIT $cap
                    """,
                    terms=terms,
                    ckeys=ckeys[:6],
                    cap=max(1, int(limit)),
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        out: list[dict[str, Any]] = []
        for r in rows:
            vn = str(r.get("variety_name") or "").strip()
            if not vn:
                continue
            out.append({
                "variety_key": str(r.get("variety_key") or "").strip(),
                "variety_name": vn,
                "tolerance_vals": [str(x).strip() for x in (r.get("tolerance_vals") or []) if str(x or "").strip()],
                "yield_vals": [str(x).strip() for x in (r.get("yield_vals") or []) if str(x or "").strip()],
                "evidence": [ev for ev in (r.get("evidence") or []) if isinstance(ev, dict) and str(ev.get("unit_id") or "").strip()],
            })
        return out

    def get_crop_keys_by_names(
        self,
        terms: list[str] | tuple[str, ...] | set[str],
        limit: int = 12,
    ) -> list[str]:
        """Tra cứu danh sách crop_key của :CayTrong theo tên chuẩn (hỗ trợ cả Neo4j và local_index)."""
        raw_terms = [norm_vi_key(str(t)) for t in (terms or ()) if str(t or "").strip()]
        if not raw_terms or (self.driver is None and self.local_index is None):
            return []
        core_terms = [re.sub(r"^cây\s+", "", t).strip() for t in raw_terms]
        term_list = list(dict.fromkeys([*core_terms, *raw_terms]))
        term_set = set(term_list)
        cap = max(1, min(int(limit), 100))
        out: list[str] = []
        seen: set[str] = set()
        if self.driver is None and self.local_index is not None:
            for ent in self._local_entities():
                if not _is_local_rel_and_unit_safe(ent):
                    continue
                if "CayTrong" not in self._local_entity_labels(ent):
                    continue
                ek = self._local_entity_key(ent)
                ten_n = norm_vi_key(str(ent.get("ten") or ""))
                ten_core = re.sub(r"^cây\s+", "", ten_n).strip()
                if ek and (ten_core in term_set or ten_n in term_set) and ek not in seen:
                    seen.add(ek)
                    out.append(ek)
                    if len(out) >= cap:
                        break
            return out
        if self.driver is None:
            return []
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    """
                    MATCH (c:CayTrong)
                    WHERE coalesce(c.source_quarantined, false) = false
                      AND (
                        replace(toLower(coalesce(c.ten, '')), 'cây ', '') IN $terms
                        OR toLower(coalesce(c.ten, '')) IN $terms
                      )
                    RETURN DISTINCT coalesce(c.crop_key, c.key) AS ck
                    LIMIT $lim
                    """,
                    terms=term_list,
                    lim=cap,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        for row in rows:
            ck = str(row.get("ck") or "").strip()
            if ck and ck not in seen:
                seen.add(ck)
                out.append(ck)
        return out

    def get_pest_host_edges(
        self,
        pest_keys: list[str],
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Truy xuất nghịch đảo các cạnh ký chủ (BI_HAI_BOI/NHIEM/KHANG/CHONG_CHIU) nối :ThucTheCayTrong với :SauBenh."""
        keys = list(dict.fromkeys(str(k).strip() for k in (pest_keys or ()) if str(k or "").strip()))
        if not keys or (self.driver is None and self.local_index is None):
            return []
        cap = max(1, min(int(limit), 200))
        edges_out: list[dict[str, Any]] = []
        seen_r: set[tuple[str, str, str]] = set()
        if self.driver is None and self.local_index is not None:
            emap = self._local_entity_map()
            rels = self._local_rels()
            rel_allow = {"BI_HAI_BOI", "NHIEM", "KHANG", "CHONG_CHIU", "DAC_TRI_CHO"}
            plant_labels = {"CayTrong", "GiongCay", "PhanNhomGiong"}
            for pk in keys[:8]:
                pe = emap.get(pk) or {}
                pn = str(pe.get("ten") or pk).strip()
                for r in rels:
                    if not _is_local_rel_and_unit_safe(r):
                        continue
                    rt = str(r.get("rel_type") or "")
                    if rt not in rel_allow:
                        continue
                    sk = str(r.get("src_key") or "").strip()
                    dk = str(r.get("dst_key") or "").strip()
                    if pk not in {sk, dk}:
                        continue
                    other_k = sk if dk == pk else dk
                    oe = emap.get(other_k) or {}
                    olbls = self._local_entity_labels(oe)
                    ol = next((lb for lb in olbls if lb in plant_labels), "")
                    if not ol:
                        continue
                    on = str(oe.get("ten") or (r.get("src_name") if dk == pk else r.get("dst_name")) or other_k).strip()
                    sig = (other_k, rt, pk)
                    if sig not in seen_r:
                        seen_r.add(sig)
                        edges_out.append({
                            "src_key": other_k,
                            "src_name": on,
                            "src_labels": [ol],
                            "rel_type": rt,
                            "dst_key": pk,
                            "dst_name": pn,
                            "dst_labels": ["SauBenh"],
                            "unit_id": str(r.get("unit_id") or ""),
                            "quote": str(r.get("quote") or ""),
                        })
                        if len(edges_out) >= cap:
                            return edges_out
            return edges_out
        if self.driver is None:
            return []
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    f"""
                    MATCH (p:ThucTheCayTrong)-[r:BI_HAI_BOI|NHIEM|KHANG|CHONG_CHIU]->(sb:SauBenh)
                    WHERE coalesce(sb.concept_key, sb.key, sb.entity_key) IN $keys
                      AND coalesce(p.source_quarantined, false) = false
                      AND coalesce(sb.source_quarantined, false) = false
                      AND {_REL_SAFE_FILTER}
                    RETURN coalesce(p.crop_key, p.variety_key, p.key) AS plant_key,
                           coalesce([l IN labels(p) WHERE NOT l IN ['ThucTheCayTrong', 'KhaiNiemMien']][0], labels(p)[0]) AS plant_label,
                           coalesce(p.ten, '') AS plant_name,
                           type(r) AS rel_type,
                           coalesce(sb.concept_key, sb.key, sb.entity_key) AS pest_key,
                           coalesce(sb.ten, '') AS pest_name,
                           coalesce(r.unit_id, '') AS unit_id,
                           coalesce(r.quote, '') AS quote
                    LIMIT $lim
                    """,
                    keys=keys[:5],
                    lim=cap,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        for row in rows:
            ck_r = str(row.get("plant_key") or "").strip()
            pk_r = str(row.get("pest_key") or "").strip()
            if not ck_r or not pk_r:
                continue
            rt_r = str(row.get("rel_type") or "BI_HAI_BOI")
            sig = (ck_r, rt_r, pk_r)
            if sig in seen_r:
                continue
            seen_r.add(sig)
            edges_out.append({
                "src_key": ck_r,
                "src_name": str(row.get("plant_name") or ck_r),
                "src_labels": [str(row.get("plant_label") or "CayTrong")],
                "rel_type": rt_r,
                "dst_key": pk_r,
                "dst_name": str(row.get("pest_name") or pk_r),
                "dst_labels": ["SauBenh"],
                "unit_id": str(row.get("unit_id") or ""),
                "quote": str(row.get("quote") or ""),
            })
        return edges_out

    def get_parent_crop_keys_for_varieties(self, variety_keys: list[str]) -> list[str]:
        """Tra cứu danh sách crop_key của :CayTrong cha cho các giống (:GiongCay) qua BAO_GOM*1..3."""
        vkeys = list(dict.fromkeys(str(k).strip() for k in (variety_keys or ()) if str(k or "").strip()))
        if not vkeys or (self.driver is None and self.local_index is None):
            return []
        out_cks: list[str] = []
        seen_cks: set[str] = set()
        if self.driver is None and self.local_index is not None:
            _, plant_to_crop = self._local_crop_varieties_index()
            for vk in vkeys:
                ck = str(plant_to_crop.get(vk) or "").strip()
                if ck and ck not in seen_cks:
                    seen_cks.add(ck)
                    out_cks.append(ck)
            if not out_cks:
                emap = self._local_entity_map()
                for r in self._local_rels():
                    if not _is_local_rel_and_unit_safe(r) or r.get("rel_type") != "BAO_GOM":
                        continue
                    if str(r.get("dst_key") or "").strip() in vkeys:
                        sk = str(r.get("src_key") or "").strip()
                        if sk and "CayTrong" in self._local_entity_labels(emap.get(sk, {})) and sk not in seen_cks:
                            seen_cks.add(sk)
                            out_cks.append(sk)
            return out_cks
        if self.driver is None:
            return []
        try:
            with self.driver.session(database=self.database) as sess:
                rows = sess.run(
                    """
                    MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)
                    WHERE coalesce(v.variety_key, v.key, v.entity_key) IN $vks
                      AND coalesce(c.source_quarantined, false) = false
                      AND coalesce(v.source_quarantined, false) = false
                    RETURN DISTINCT coalesce(c.crop_key, c.key) AS ck
                    """,
                    vks=vkeys,
                ).data()
        except _NEO4J_SAFE_ERRORS:
            return []
        for row in rows:
            ck = str(row.get("ck") or "").strip()
            if ck and ck not in seen_cks:
                seen_cks.add(ck)
                out_cks.append(ck)
        return out_cks

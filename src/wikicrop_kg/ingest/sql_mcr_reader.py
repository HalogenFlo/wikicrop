"""Đọc trực tiếp SQL dump MediaWiki 1.4x (MCR hex-blob) bằng Python thuần, không cần MariaDB."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_INSERT_PREFIX_RE = re.compile(r"^INSERT INTO `([a-zA-Z0-9_]+)`(?:\s*\([^)]*\))?\s+VALUES\s*$")
_TT_ADDR_RE = re.compile(r"^tt:(\d+)$")

_TARGET_TABLES = frozenset({
    "page",
    "slots",
    "content",
    "text",
    "approve_queue",
    "pagelinks",
    "linktarget",
    "categorylinks",
    "plantdb_map",
})


@dataclass
class RawWikiPage:
    """Bản ghi trang NS0 đã giải mã hoàn chỉnh từ MCR hex-blob."""

    page_id: int
    title_db: str
    title: str
    is_redirect_flag: bool
    page_latest: int
    wikitext: str
    wiki_approval_status: str  # approved_current | approved_stale | pending | rejected | untracked
    resolved_links: list[str] = field(default_factory=list)
    unresolved_redlinks: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    plantdb_id: str | None = None


@dataclass
class WikiCorpus:
    """Toàn bộ dữ liệu thô đã giải mã từ mediawiki SQL dump."""

    pages: list[RawWikiPage]
    plantdb_map: dict[int, str]
    non_empty_categories: dict[str, list[int]]
    stats: dict[str, Any]


def _decode_bytes(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return unicodedata.normalize("NFC", val.decode("utf-8", errors="replace"))
    return unicodedata.normalize("NFC", str(val))


def _parse_sql_tuples(chunk: str) -> Iterator[list[Any]]:
    """Phân tích tuần tự các tuple SQL VALUES (...) hỗ trợ số, NULL, chuỗi thoát và literal 0x..."""
    n = len(chunk)
    i = 0
    while i < n:
        while i < n and chunk[i] != "(":
            i += 1
        if i >= n:
            break
        i += 1  # skip '('
        row: list[Any] = []
        while i < n:
            while i < n and chunk[i] in " \t\r\n":
                i += 1
            if i >= n:
                break
            ch = chunk[i]
            if ch == ")":
                i += 1
                break
            if ch == "'":
                i += 1
                buf: list[str] = []
                while i < n:
                    c = chunk[i]
                    if c == "\\":
                        i += 1
                        if i < n:
                            esc = chunk[i]
                            mapping = {"n": "\n", "r": "\r", "t": "\t", "0": "\x00", "'": "'", '"': '"', "\\": "\\"}
                            buf.append(mapping.get(esc, esc))
                            i += 1
                        continue
                    if c == "'":
                        if i + 1 < n and chunk[i + 1] == "'":
                            buf.append("'")
                            i += 2
                            continue
                        i += 1
                        break
                    buf.append(c)
                    i += 1
                row.append("".join(buf))
            elif ch == "0" and i + 1 < n and chunk[i + 1] in ("x", "X"):
                i += 2
                start = i
                while i < n and chunk[i] in "0123456789abcdefABCDEF":
                    i += 1
                hex_str = chunk[start:i]
                row.append(bytes.fromhex(hex_str))
            else:
                start = i
                while i < n and chunk[i] not in ",)":
                    i += 1
                tok = chunk[start:i].strip()
                if tok.upper() == "NULL":
                    row.append(None)
                else:
                    try:
                        row.append(int(tok))
                    except ValueError:
                        try:
                            row.append(float(tok))
                        except ValueError:
                            row.append(tok)
            while i < n and chunk[i] in " \t\r\n":
                i += 1
            if i < n and chunk[i] == ",":
                i += 1
            elif i < n and chunk[i] == ")":
                i += 1
                break
        if row:
            yield row


def read_sql_mcr_corpus(sql_path: Path) -> WikiCorpus:
    """Đọc file SQL dump và giải mã toàn bộ trang NS0 cùng liên kết, phê duyệt, plantdb_map."""
    if not sql_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file SQL dump: {sql_path}")

    pages_ns0: dict[int, tuple[str, bool, int]] = {}
    title_to_pid_norm: dict[str, int] = {}
    slots_main: dict[int, int] = {}  # revision_id -> content_id
    content_addr: dict[int, str] = {}  # content_id -> content_address
    texts_raw: dict[int, str] = {}  # old_id -> utf8 text
    approve_latest: dict[int, tuple[int, int, int, str]] = {}  # page_id -> (is_latest, aq_id, rev_id, status)
    pagelinks_ns0: list[tuple[int, int]] = []  # (pl_from, pl_target_id)
    linktargets_ns0: dict[int, str] = {}  # lt_id -> lt_title
    catlinks_raw: list[tuple[int, str]] = []  # (cl_from, cl_to)
    plantdb_map: dict[int, str] = {}

    current_table: str | None = None

    with sql_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if current_table is None:
                if line.startswith("INSERT INTO `"):
                    # Handle either "INSERT INTO `tbl` (...) VALUES\n" or single-line INSERT
                    m = re.match(r"^INSERT INTO `([a-zA-Z0-9_]+)`(?:\s*\([^)]*\))?\s+VALUES\s*(.*)$", line)
                    if m:
                        tbl = m.group(1)
                        rest = m.group(2).strip()
                        if tbl in _TARGET_TABLES:
                            current_table = tbl
                            if rest:
                                _consume_table_chunk(
                                    current_table, rest, pages_ns0, title_to_pid_norm,
                                    slots_main, content_addr, texts_raw, approve_latest,
                                    pagelinks_ns0, linktargets_ns0, catlinks_raw, plantdb_map,
                                )
                                if rest.endswith(";"):
                                    current_table = None
                continue

            stripped = line.rstrip("\r\n")
            _consume_table_chunk(
                current_table, stripped, pages_ns0, title_to_pid_norm,
                slots_main, content_addr, texts_raw, approve_latest,
                pagelinks_ns0, linktargets_ns0, catlinks_raw, plantdb_map,
            )
            if stripped.endswith(";"):
                current_table = None

    # Resolve MCR chain: page_latest -> slots -> content -> text
    raw_pages: list[RawWikiPage] = []
    missing_wikitext = 0
    approval_counts: dict[str, int] = {
        "approved_current": 0,
        "approved_stale": 0,
        "pending": 0,
        "rejected": 0,
        "untracked": 0,
    }

    # Build outbound links per page
    outbound_resolved: dict[int, list[str]] = {}
    outbound_redlinks: dict[int, list[str]] = {}
    for pl_from, pl_target_id in pagelinks_ns0:
        if pl_from not in pages_ns0:
            continue
        target_title_db = linktargets_ns0.get(pl_target_id)
        if not target_title_db:
            continue
        norm_key = target_title_db.replace(" ", "_").lower()
        target_display = target_title_db.replace("_", " ")
        if norm_key in title_to_pid_norm:
            outbound_resolved.setdefault(pl_from, []).append(target_display)
        else:
            outbound_redlinks.setdefault(pl_from, []).append(target_display)

    # Categories mapping (non-empty only)
    page_cats: dict[int, list[str]] = {}
    cat_pages: dict[str, list[int]] = {}
    for cl_from, cl_to in catlinks_raw:
        if cl_from not in pages_ns0:
            continue
        cat_name = cl_to.replace("_", " ").strip()
        if not cat_name:
            continue
        page_cats.setdefault(cl_from, []).append(cat_name)
        cat_pages.setdefault(cat_name, []).append(cl_from)

    for pid in sorted(pages_ns0):
        title_db, is_redir, page_latest = pages_ns0[pid]
        content_id = slots_main.get(page_latest)
        addr = content_addr.get(content_id, "") if content_id is not None else ""
        m_tt = _TT_ADDR_RE.match(addr)
        old_id = int(m_tt.group(1)) if m_tt else None
        wikitext = texts_raw.get(old_id, "") if old_id is not None else ""
        if not wikitext and old_id is None:
            missing_wikitext += 1

        aq = approve_latest.get(pid)
        if aq is None:
            app_status = "untracked"
        else:
            _, _, aq_rev, raw_status = aq
            if raw_status == "approved":
                app_status = "approved_current" if aq_rev == page_latest else "approved_stale"
            elif raw_status == "pending":
                app_status = "pending"
            elif raw_status == "rejected":
                app_status = "rejected"
            else:
                app_status = "untracked"
        approval_counts[app_status] = approval_counts.get(app_status, 0) + 1

        raw_pages.append(
            RawWikiPage(
                page_id=pid,
                title_db=title_db,
                title=title_db.replace("_", " "),
                is_redirect_flag=is_redir,
                page_latest=page_latest,
                wikitext=wikitext,
                wiki_approval_status=app_status,
                resolved_links=sorted(set(outbound_resolved.get(pid, []))),
                unresolved_redlinks=sorted(set(outbound_redlinks.get(pid, []))),
                categories=sorted(set(page_cats.get(pid, []))),
                plantdb_id=plantdb_map.get(pid),
            )
        )

    stats = {
        "ns0_pages_total": len(raw_pages),
        "missing_wikitext": missing_wikitext,
        "plantdb_map_total": len(plantdb_map),
        "non_empty_categories": len(cat_pages),
        "approval_counts": approval_counts,
        "resolved_links_total": sum(len(p.resolved_links) for p in raw_pages),
        "unresolved_redlinks_total": sum(len(p.unresolved_redlinks) for p in raw_pages),
    }
    return WikiCorpus(
        pages=raw_pages,
        plantdb_map=plantdb_map,
        non_empty_categories={k: sorted(set(v)) for k, v in cat_pages.items()},
        stats=stats,
    )


def _consume_table_chunk(
    tbl: str,
    chunk: str,
    pages_ns0: dict[int, tuple[str, bool, int]],
    title_to_pid_norm: dict[str, int],
    slots_main: dict[int, int],
    content_addr: dict[int, str],
    texts_raw: dict[int, str],
    approve_latest: dict[int, tuple[int, int, int, str]],
    pagelinks_ns0: list[tuple[int, int]],
    linktargets_ns0: dict[int, str],
    catlinks_raw: list[tuple[int, str]],
    plantdb_map: dict[int, str],
) -> None:
    for row in _parse_sql_tuples(chunk):
        if tbl == "page":
            pid, ns, title_b, is_redir, _is_new, _rand, _touched, _lu, latest = row[:9]
            if int(ns) == 0:
                title_db = _decode_bytes(title_b)
                pages_ns0[int(pid)] = (title_db, bool(is_redir), int(latest))
                title_to_pid_norm[title_db.replace(" ", "_").lower()] = int(pid)
        elif tbl == "slots":
            rev_id, role_id, content_id = int(row[0]), int(row[1]), int(row[2])
            if role_id == 1:
                slots_main[rev_id] = content_id
        elif tbl == "content":
            cid = int(row[0])
            addr = _decode_bytes(row[4])
            content_addr[cid] = addr
        elif tbl == "text":
            old_id = int(row[0])
            texts_raw[old_id] = _decode_bytes(row[1])
        elif tbl == "approve_queue":
            aq_id, aq_pid, aq_rev = int(row[0]), int(row[1]), int(row[2])
            aq_status = _decode_bytes(row[5])
            aq_is_latest = int(row[6])
            prev = approve_latest.get(aq_pid)
            candidate = (aq_is_latest, aq_id, aq_rev, aq_status)
            if prev is None or (candidate[0], candidate[1]) > (prev[0], prev[1]):
                approve_latest[aq_pid] = candidate
        elif tbl == "pagelinks":
            pl_from, pl_target_id, pl_from_ns = int(row[0]), int(row[1]), int(row[2])
            if pl_from_ns == 0:
                pagelinks_ns0.append((pl_from, pl_target_id))
        elif tbl == "linktarget":
            lt_id, lt_ns, lt_title_b = int(row[0]), int(row[1]), row[2]
            if lt_ns == 0:
                linktargets_ns0[lt_id] = _decode_bytes(lt_title_b)
        elif tbl == "categorylinks":
            cl_from, cl_to_b = int(row[0]), row[1]
            cl_type = _decode_bytes(row[6]) if len(row) > 6 else "page"
            if cl_type == "page":
                catlinks_raw.append((cl_from, _decode_bytes(cl_to_b)))
        elif tbl == "plantdb_map":
            pm_pid = int(row[0])
            pm_val = _decode_bytes(row[1]).strip()
            if pm_val:
                plantdb_map[pm_pid] = pm_val

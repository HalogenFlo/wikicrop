"""Chuẩn hóa bảng 2D cho toàn bộ wikitables (xử lý rowspan, colspan, bảng thiếu header !, divider giữa bảng)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import wikitextparser as wtp

from wikicrop_kg.ingest.wikitext_cleaner import clean_wikitext_fragment

_STYLE_ATTR_PREFIX_RE = re.compile(
    r"^(?:(?:style|class|align|valign|width|height|bgcolor|scope|rowspan|colspan)\s*=[^|\n]*\|)+",
    re.IGNORECASE,
)


@dataclass
class TableBatch:
    """Một lô dòng bảng đã tuyến tính hóa thành cặp Cột: Giá trị."""

    table_index: int
    batch_index: int
    heading_path: str
    headers: list[str]
    row_count: int
    raw_wikitext: str
    clean_text: str


@dataclass
class NormalizedTableResult:
    """Kết quả chuẩn hóa 1 bảng wikitable."""

    table_index: int
    is_empty_shell: bool
    has_bang_header: bool
    has_rowspan: bool
    has_colspan: bool
    raw_row_count: int
    data_row_count: int
    headers: list[str]
    batches: list[TableBatch] = field(default_factory=list)


def _cell_colspan(cell: Any) -> int:
    try:
        return int(cell.get_attr("colspan") or 1)
    except (TypeError, ValueError, AttributeError):
        return 1


def _merge_span_headers(span_headers: list[str]) -> str:
    """Gộp danh sách header của các cột liên tiếp bị partial-colspan mà không lặp giá trị ô."""
    deduped: list[str] = []
    for h in span_headers:
        if h and (not deduped or deduped[-1] != h):
            deduped.append(h)
    if len(deduped) <= 1:
        return deduped[0] if deduped else ""

    groups: list[tuple[str, list[str]]] = []
    for h in deduped:
        if " > " in h:
            prefix, leaf = h.rsplit(" > ", 1)
        else:
            prefix, leaf = "", h
        if groups and prefix and groups[-1][0] == prefix:
            if leaf not in groups[-1][1]:
                groups[-1][1].append(leaf)
        else:
            groups.append((prefix, [leaf]))

    formatted: list[str] = []
    for prefix, leaves in groups:
        joined = " / ".join(leaves)
        formatted.append(f"{prefix} > {joined}" if prefix else joined)
    return " / ".join(formatted)


def _strip_cell_attrs(raw_cell: str) -> str:
    txt = raw_cell.strip()
    if txt.startswith(("|", "!")):
        txt = txt[1:].strip()
    txt = _STYLE_ATTR_PREFIX_RE.sub("", txt).strip()
    return clean_wikitext_fragment(txt)


def normalize_page_tables(
    wikitext: str,
    *,
    section_locator: Any = None,
    batch_size: int = 8,
    wide_table_ncols: int = 6,
    wide_table_batch_size: int = 6,
) -> tuple[list[NormalizedTableResult], dict[str, int]]:
    """Phân tích và tuyến tính hóa toàn bộ wikitables trong 1 trang."""
    nfc = unicodedata.normalize("NFC", wikitext or "")
    parsed = wtp.parse(nfc)
    results: list[NormalizedTableResult] = []
    stats = {
        "tables_total": 0,
        "empty_tables_skipped": 0,
        "no_bang_header_tables": 0,
        "rowspan_tables": 0,
        "colspan_tables": 0,
        "total_data_rows": 0,
        "total_batches": 0,
    }

    for tbl_idx, tbl in enumerate(parsed.tables):
        stats["tables_total"] += 1
        raw_table_str = tbl.string
        low_raw = raw_table_str.lower()
        has_rowspan = "rowspan" in low_raw
        has_colspan = "colspan" in low_raw
        if has_rowspan:
            stats["rowspan_tables"] += 1
        if has_colspan:
            stats["colspan_tables"] += 1

        # Build explicit 2D grid from wtp.Table cells(span=True)
        cells_grid = tbl.cells(span=True)
        raw_rows = tbl.data(span=True)

        # Clean cell matrix; note tbl.cells(span=True) returns Cell objects with .is_header
        matrix_vals: list[list[str]] = []
        row_is_header: list[bool] = []
        row_full_colspan: list[bool] = []

        ncols = max((len(r) for r in raw_rows), default=0)
        for r_idx, row in enumerate(raw_rows):
            cleaned_row = [clean_wikitext_fragment(c or "") for c in row]
            while len(cleaned_row) < ncols:
                cleaned_row.append("")
            matrix_vals.append(cleaned_row)

            # Determine if this row uses '!' header syntax via tbl.cells if index matches
            c_row = cells_grid[r_idx] if r_idx < len(cells_grid) else []
            non_null_cells = [c for c in c_row if c is not None]
            is_hdr = bool(non_null_cells) and all(getattr(c, "is_header", False) for c in non_null_cells)
            row_is_header.append(is_hdr)

            # Mid-table full-width divider: merged single cell across entire row via colspan
            row_cells = c_row[:ncols]
            is_full_span = (
                ncols >= 2
                and len(row_cells) == ncols
                and row_cells[0] is not None
                and len({id(c) for c in row_cells if c is not None}) == 1
                and _cell_colspan(row_cells[0]) >= ncols
            )
            row_full_colspan.append(is_full_span)

        # Check empty shell table (all cells empty OR only 1 header row and 0 data rows with content)
        non_empty_rows = [i for i, r in enumerate(matrix_vals) if any(v.strip() for v in r)]
        if not non_empty_rows or (len(non_empty_rows) == 1 and row_is_header[non_empty_rows[0]]):
            stats["empty_tables_skipped"] += 1
            results.append(
                NormalizedTableResult(
                    table_index=tbl_idx,
                    is_empty_shell=True,
                    has_bang_header=any(row_is_header),
                    has_rowspan=has_rowspan,
                    has_colspan=has_colspan,
                    raw_row_count=len(matrix_vals),
                    data_row_count=0,
                    headers=[],
                    batches=[],
                )
            )
            continue

        has_bang = any(row_is_header)
        has_pipe_data = any(not row_is_header[i] for i in non_empty_rows)
        if not has_bang:
            stats["no_bang_header_tables"] += 1

        # Determine leading header rows cleanly:
        # 1) Normal tables (mix of '!' headers and '|' data rows): collect leading '!' rows.
        # 2) Uniform-syntax tables (either all-'!' e.g. pid=25,31,62 or no-'!' e.g. pid=31,61):
        #    collect row 0 plus any immediately following row joined via rowspan Cell identity.
        header_indices: list[int] = []
        if has_bang and has_pipe_data:
            for idx in non_empty_rows:
                if row_is_header[idx] and not row_full_colspan[idx]:
                    header_indices.append(idx)
                elif not header_indices and row_full_colspan[idx]:
                    continue
                else:
                    break
            if not header_indices:
                header_indices = [non_empty_rows[0]]
        else:
            first_idx = non_empty_rows[0]
            if not row_full_colspan[first_idx]:
                header_indices = [first_idx]
            elif len(non_empty_rows) > 1:
                header_indices = [non_empty_rows[1]]
            else:
                header_indices = [first_idx]
            # Extend header if any cell in header_indices[-1] rowspans into the next row(s),
            # or if row 0 is a '!' group header with partial colspan above a '!' subheader row.
            while header_indices[-1] + 1 < len(cells_grid):
                nxt = header_indices[-1] + 1
                prev_row_cells = cells_grid[header_indices[-1]]
                nxt_row_cells = cells_grid[nxt]
                has_rowspan_down = any(
                    c_nxt is not None and c_nxt is c_prev
                    for c_prev, c_nxt in zip(prev_row_cells, nxt_row_cells)
                )
                has_group_colspan_header = (
                    len(header_indices) == 1
                    and nxt < len(row_is_header)
                    and row_is_header[header_indices[-1]]
                    and row_is_header[nxt]
                    and any(1 < _cell_colspan(c) < ncols for c in prev_row_cells if c is not None)
                    and not any(_cell_colspan(c) > 1 for c in nxt_row_cells if c is not None)
                )
                if has_rowspan_down or has_group_colspan_header:
                    header_indices.append(nxt)
                else:
                    break

        # Check empty shell: header-only table with 0 rows after header_indices
        max_hdr_idx = max(header_indices)
        remaining_non_empty = [i for i in non_empty_rows if i > max_hdr_idx]
        if not remaining_non_empty:
            stats["empty_tables_skipped"] += 1
            results.append(
                NormalizedTableResult(
                    table_index=tbl_idx,
                    is_empty_shell=True,
                    has_bang_header=has_bang,
                    has_rowspan=has_rowspan,
                    has_colspan=has_colspan,
                    raw_row_count=len(matrix_vals),
                    data_row_count=0,
                    headers=[],
                    batches=[],
                )
            )
            continue

        # Merge multi-row headers into col_headers[col]
        col_headers: list[str] = []
        for col in range(ncols):
            parts: list[str] = []
            for h_idx in header_indices:
                val = re.sub(r"\s+", " ", matrix_vals[h_idx][col]).strip()
                if val and (not parts or parts[-1] != val):
                    parts.append(val)
            col_headers.append(" > ".join(parts) if parts else f"Cột {col + 1}")

        # Collect data lines after headers; handle mid-table full-width colspan banners as active banner context
        heading_path = section_locator(tbl.span[0]) if section_locator else "Bảng dữ liệu"
        active_banner: str | None = None
        if len(non_empty_rows) > 1 and row_full_colspan[non_empty_rows[0]] and non_empty_rows[0] not in header_indices:
            active_banner = next((v for v in matrix_vals[non_empty_rows[0]] if v), None)

        linear_lines: list[str] = []
        for r_idx in range(max_hdr_idx + 1, len(matrix_vals)):
            row_vals = matrix_vals[r_idx]
            if not any(v.strip() for v in row_vals):
                continue
            if row_full_colspan[r_idx]:
                banner_txt = next((v for v in row_vals if v.strip()), "")
                if banner_txt:
                    active_banner = banner_txt
                continue
            if has_pipe_data and row_is_header[r_idx]:
                # Mid-table repeated or subheader row in mixed tables: update headers
                new_hdrs = [v.strip() or col_headers[c] for c, v in enumerate(row_vals)]
                if any(new_hdrs[c] != col_headers[c] for c in range(ncols)):
                    col_headers = new_hdrs
                continue

            pairs: list[str] = []
            if active_banner:
                pairs.append(f"Phân mục bảng: {active_banner}")
            c_row = cells_grid[r_idx] if r_idx < len(cells_grid) else []
            col_idx = 0
            while col_idx < ncols:
                cell_obj = c_row[col_idx] if col_idx < len(c_row) else None
                end_idx = col_idx + 1
                if cell_obj is not None:
                    while (
                        end_idx < ncols
                        and end_idx < len(c_row)
                        and c_row[end_idx] is cell_obj
                    ):
                        end_idx += 1
                cell_clean = re.sub(r"\n+", "; ", row_vals[col_idx]).strip()
                if cell_clean:
                    if end_idx - col_idx > 1:
                        span_hdrs = [
                            col_headers[c] if c < len(col_headers) else f"Cột {c + 1}"
                            for c in range(col_idx, end_idx)
                        ]
                        hdr = _merge_span_headers(span_hdrs)
                    else:
                        hdr = col_headers[col_idx] if col_idx < len(col_headers) else f"Cột {col_idx + 1}"
                    pairs.append(f"{hdr}: {cell_clean}")
                col_idx = end_idx
            if pairs:
                linear_lines.append(" | ".join(pairs))

        if not linear_lines:
            stats["empty_tables_skipped"] += 1
            results.append(
                NormalizedTableResult(
                    table_index=tbl_idx,
                    is_empty_shell=True,
                    has_bang_header=has_bang,
                    has_rowspan=has_rowspan,
                    has_colspan=has_colspan,
                    raw_row_count=len(matrix_vals),
                    data_row_count=0,
                    headers=col_headers,
                    batches=[],
                )
            )
            continue

        caption_raw = getattr(tbl, "caption", None)
        caption = clean_wikitext_fragment(caption_raw.string if hasattr(caption_raw, "string") else caption_raw or "")
        effective_batch_size = (
            min(batch_size, wide_table_batch_size) if ncols >= wide_table_ncols else batch_size
        )
        effective_batch_size = max(1, effective_batch_size)
        batches: list[TableBatch] = []
        for b_idx, start in enumerate(range(0, len(linear_lines), effective_batch_size)):
            slice_lines = linear_lines[start : start + effective_batch_size]
            clean_batch = "\n".join(slice_lines)
            if caption:
                clean_batch = f"Bảng: {caption}\n{clean_batch}"
            batches.append(
                TableBatch(
                    table_index=tbl_idx,
                    batch_index=b_idx,
                    heading_path=heading_path,
                    headers=col_headers,
                    row_count=len(slice_lines),
                    raw_wikitext=raw_table_str if b_idx == 0 else "",
                    clean_text=clean_batch,
                )
            )

        stats["total_data_rows"] += len(linear_lines)
        stats["total_batches"] += len(batches)
        results.append(
            NormalizedTableResult(
                table_index=tbl_idx,
                is_empty_shell=False,
                has_bang_header=has_bang,
                has_rowspan=has_rowspan,
                has_colspan=has_colspan,
                raw_row_count=len(matrix_vals),
                data_row_count=len(linear_lines),
                headers=col_headers,
                batches=batches,
            )
        )

    return results, stats

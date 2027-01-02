"""WikiCrop page URL attachment and deduplication for entities, excerpts, and citations."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any

from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.web.neo4j_explorer import _NEO4J_SAFE_ERRORS, build_wikicrop_url

_MOTA_ELIGIBLE_LABELS: frozenset[str] = frozenset({
    "GiongCay",
    "CayTrong",
    "PhanNhomGiong",
    "SauBenh",
    "NhomCay",
    "HoatChatDuongChat",
    "SanPhamVatTu",
})
_mota_eligible_labels = _MOTA_ELIGIBLE_LABELS


@lru_cache(maxsize=1)
def _load_local_dedicated_page_map() -> dict[str, int]:
    """Đọc nhẹ ánh xạ entity_key -> dedicated_page_id từ index cục bộ (fallback khi không có Neo4j)."""
    out: dict[str, int] = {}
    for dname in ("graphrag_index_v60", "graphrag_index_v57", "graphrag_index_v56"):
        ep = settings.data_dir / dname / "entities.jsonl"
        if not ep.is_file():
            continue
        try:
            with ep.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    ek = str(obj.get("entity_key") or "").strip()
                    pid = obj.get("dedicated_page_id")
                    if ek and isinstance(pid, int) and pid > 0:
                        out[ek] = pid
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            logging.getLogger(__name__).warning(
                "Không thể đọc tệp dedicated_page_id cục bộ %s: %s",
                ep,
                exc,
            )
        if out:
            break
    return out


def _attach_wiki_links(
    entities: list[dict[str, Any]] | None,
    excerpts: list[dict[str, Any]] | None,
    citations: list[dict[str, Any]] | None = None,
    *,
    text_units: list[dict[str, Any]] | None = None,
    local_index: Any = None,
    explorer: Any = None,
    facts: list[dict[str, Any]] | None = None,
    relationships: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Gắn `wiki_url` cho thực thể/trích dẫn/excerpt và trả về danh sách `wiki_links` đã khử trùng."""
    ents_l = [e for e in (entities or []) if isinstance(e, dict)]
    ex_l = [x for x in (excerpts or []) if isinstance(x, dict)]
    cit_l = [c for c in (citations or []) if isinstance(c, dict)]
    tu_l = [u for u in (text_units or []) if isinstance(u, dict)]
    fact_l = [f for f in (facts or []) if isinstance(f, dict)]
    rel_l = [r for r in (relationships or []) if isinstance(r, dict)]

    # 1) Bảng tra cứu page_id / page_title từ Neo4j catalog (nếu có), excerpts, text_units và local index
    cat: dict[str, Any] = {}
    if explorer is not None and callable(getattr(explorer, "get_wiki_page_catalog", None)):
        try:
            cat = explorer.get_wiki_page_catalog() or {}
        except _NEO4J_SAFE_ERRORS:
            cat = {}
    page_title_by_id: dict[int, str] = dict(cat.get("page_title_by_id") or {})
    page_by_norm_title: dict[str, tuple[int | None, str]] = dict(
        cat.get("page_by_norm_title") or {}
    )
    dedicated_by_key: dict[str, tuple[int, str]] = dict(cat.get("dedicated_by_key") or {})

    page_by_title: dict[str, tuple[str, Any]] = {}
    for src in (*ex_l, *tu_l):
        pt = str(src.get("page_title") or src.get("trang_nguon") or "").strip()
        pid = src.get("page_id")
        pt_n = norm_vi_key(pt)
        if pt and pt_n not in {"main page", "main_page", "trang chinh"}:
            page_by_title.setdefault(pt_n, (pt, pid))
            pid_i = pid if isinstance(pid, int) and pid > 0 else None
            page_by_norm_title.setdefault(pt_n, (pid_i, pt))
            if pid_i is not None:
                page_title_by_id.setdefault(pid_i, pt)

    ded_pid_fallback: dict[str, int] = {}
    if not dedicated_by_key:
        if local_index is not None:
            for le in getattr(local_index, "entities", ()) or ():
                lek = str(le.get("entity_key") or "").strip()
                lpid = le.get("dedicated_page_id")
                if lek and isinstance(lpid, int) and lpid > 0:
                    ded_pid_fallback[lek] = lpid
        if not ded_pid_fallback:
            ded_pid_fallback = _load_local_dedicated_page_map()

    # 2) Gắn wiki_url vào từng excerpt & citation
    for ex in ex_l:
        pt = str(ex.get("page_title") or "").strip()
        pid = ex.get("page_id")
        uid = str(ex.get("unit_id") or "").strip()
        sp = str(ex.get("section_path") or "").strip()
        if not ex.get("wiki_page_url"):
            ex["wiki_page_url"] = build_wikicrop_url(pt, page_id=pid, unit_id=uid)
        if not ex.get("wiki_url"):
            ex["wiki_url"] = build_wikicrop_url(
                pt,
                page_id=pid,
                section_path=sp,
                unit_id=uid,
            )

    for cit in cit_l:
        if cit.get("wiki_url"):
            continue
        pt = str(cit.get("page_title") or "").strip()
        sid = str(cit.get("source_id") or cit.get("unit_id") or "").strip()
        if not sid.startswith(("bvtv_registry:", "comm:", "obs:", "step:", "pest:", "pg:")):
            pid = page_by_title.get(norm_vi_key(pt), (pt, None))[1] if pt else None
            u = build_wikicrop_url(pt, page_id=pid, unit_id=sid)
            if u:
                cit["wiki_url"] = u

    # 3) Gắn wiki_url vào từng thực thể có trang bài viết trên WikiCrop + dựng danh sách `wiki_links`
    wiki_links: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    def _push_link(
        title: str,
        url: str,
        *,
        kind: str,
        section: str = "",
        entity_key: str = "",
    ) -> None:
        if not url or not title or url in seen_urls:
            return
        seen_urls.add(url)
        item: dict[str, Any] = {"title": title, "url": url, "kind": kind}
        if section:
            item["section"] = section
        if entity_key:
            item["entity_key"] = entity_key
        wiki_links.append(item)

    def _set_entity_link(
        ent: dict[str, Any],
        use_title: str,
        use_pid: int | str | None,
        *,
        is_parent: bool = False,
    ) -> bool:
        url_e = build_wikicrop_url(use_title, page_id=use_pid)
        if not url_e:
            return False
        ek_e = str(ent.get("entity_key") or "").strip()
        ten_e = str(ent.get("ten") or ent.get("ten_chinh") or "").strip()
        ent["wiki_url"] = url_e
        if use_title:
            ent["wiki_page_title"] = use_title
        if is_parent or (use_title and norm_vi_key(use_title) != norm_vi_key(ten_e)):
            ent["wiki_is_parent_page"] = True
        _push_link(use_title or ten_e, url_e, kind="entity", entity_key=ek_e)
        return True

    # Chuẩn bị bảng tra phụ cho thực thể chưa có trang riêng (evidence facts + quan hệ BAO_GOM cây cha)
    fact_page_by_subj: dict[str, tuple[int | None, str]] = {}
    for f_it in fact_l:
        sk = str(f_it.get("subject_key") or "").strip()
        if not sk or sk in fact_page_by_subj:
            continue
        for ev_it in f_it.get("evidence") or ():
            if not isinstance(ev_it, dict):
                continue
            ev_pt = str(ev_it.get("page_title") or "").strip()
            ev_pid = ev_it.get("page_id")
            if ev_pt and norm_vi_key(ev_pt) not in {"main page", "main_page", "trang chinh"}:
                fact_page_by_subj[sk] = (
                    ev_pid if isinstance(ev_pid, int) else None,
                    ev_pt,
                )
                break

    parent_keys_by_child: dict[str, list[str]] = {}
    for r_it in rel_l:
        if str(r_it.get("rel_type") or "") == "BAO_GOM":
            p_k = str(r_it.get("src_key") or "").strip()
            c_k = str(r_it.get("dst_key") or "").strip()
            if p_k and c_k:
                parent_keys_by_child.setdefault(c_k, []).append(p_k)

    missing_mota_ents: list[dict[str, Any]] = []
    for e in ents_l:
        ek = str(e.get("entity_key") or "").strip()
        ten = str(e.get("ten") or e.get("ten_chinh") or "").strip()
        ten_n = norm_vi_key(ten)

        # Ưu tiên 1: Trang riêng xác thực từ dedicated_by_key (Neo4j TaiLieuNguon.title chính xác)
        ded_hit = dedicated_by_key.get(ek)
        if ded_hit is not None:
            d_pid, d_title = ded_hit
            _set_entity_link(e, d_title, d_pid, is_parent=False)
            continue
        raw_pid = e.get("dedicated_page_id") or ded_pid_fallback.get(ek)
        if isinstance(raw_pid, int) and raw_pid > 0:
            exact_title = page_title_by_id.get(raw_pid, "")
            # Nếu không có page_title_by_id (chế độ local không nối Neo4j), dùng ?curid= an toàn thay vì ghép tên sai 404
            _set_entity_link(e, exact_title, raw_pid, is_parent=False)
            continue

        # Ưu tiên 2: Trùng tên bài viết thật trên MediaWiki
        if ten_n and ten_n in page_by_norm_title:
            t_pid, t_title = page_by_norm_title[ten_n]
            _set_entity_link(e, t_title, t_pid, is_parent=False)
            continue

        e_lbl = str(e.get("sub_label") or e.get("label") or "").strip()
        if ek and e_lbl in _MOTA_ELIGIBLE_LABELS:
            missing_mota_ents.append(e)

    # Ưu tiên 3: Trang mô tả (MO_TA_TRONG / fact evidence / cây cha BAO_GOM) cho thực thể chưa có trang riêng
    if missing_mota_ents:
        unresolved_for_neo: list[str] = []
        still_missing: list[dict[str, Any]] = []
        for e in missing_mota_ents:
            ek = str(e.get("entity_key") or "").strip()
            e_lbl = str(e.get("sub_label") or e.get("label") or "").strip()
            linked = False
            # Macro crop-group nodes (NhomCay) never inherit an arbitrary child crop's fact/evidence page URL,
            # while still allowing explicit MO_TA_TRONG lookup on Neo4j.
            fp = None if e_lbl == "NhomCay" else fact_page_by_subj.get(ek)
            if fp is not None:
                linked = _set_entity_link(e, fp[1], fp[0], is_parent=True)
            if not linked and e_lbl != "NhomCay":
                for pk in parent_keys_by_child.get(ek, ()):
                    p_ded = dedicated_by_key.get(pk)
                    if p_ded is not None:
                        linked = _set_entity_link(e, p_ded[1], p_ded[0], is_parent=True)
                        if linked:
                            break
                    p_pid = ded_pid_fallback.get(pk)
                    if p_pid:
                        linked = _set_entity_link(
                            e,
                            page_title_by_id.get(p_pid, ""),
                            p_pid,
                            is_parent=True,
                        )
                        if linked:
                            break
            if not linked:
                unresolved_for_neo.append(ek)
                still_missing.append(e)

        if (
            unresolved_for_neo
            and explorer is not None
            and callable(getattr(explorer, "resolve_entity_describing_pages", None))
        ):
            try:
                mota_map = explorer.resolve_entity_describing_pages(unresolved_for_neo) or {}
            except _NEO4J_SAFE_ERRORS:
                mota_map = {}
            for e in still_missing:
                ek = str(e.get("entity_key") or "").strip()
                hit = mota_map.get(ek)
                if hit:
                    _set_entity_link(e, hit[1], hit[0], is_parent=True)

    for ex in ex_l:
        pt = str(ex.get("page_title") or "").strip()
        sp = str(ex.get("section_path") or "").strip()
        leaf = sp.split(">")[-1].strip() if sp else ""
        if leaf and norm_vi_key(leaf) in {
            "giới thiệu",
            "gioi thieu",
            "tham khảo",
            "tham khao",
        }:
            leaf = ""
        u = str(ex.get("wiki_url") or ex.get("wiki_page_url") or "").strip()
        if pt and u:
            disp = f"{pt} › {leaf}" if leaf else pt
            _push_link(disp, u, kind="section" if leaf else "page", section=leaf)

    return wiki_links


attach_wiki_links = _attach_wiki_links

__all__ = [
    "_MOTA_ELIGIBLE_LABELS",
    "_attach_wiki_links",
    "_load_local_dedicated_page_map",
    "_mota_eligible_labels",
    "attach_wiki_links",
]

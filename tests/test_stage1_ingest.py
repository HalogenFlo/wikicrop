"""Kiểm thử Stage 1 trên SQL dump thật document/mediawiki_20261027.sql."""

from __future__ import annotations

from pathlib import Path

import pytest

from wikicrop_kg.config import settings
from wikicrop_kg.ingest.block_builder import build_stage1_artifacts
from wikicrop_kg.ingest.sql_mcr_reader import read_sql_mcr_corpus


@pytest.mark.integration
def test_stage1_full_sql_corpus_and_all_59_wikitables(tmp_path: Path):
    assert settings.sql_path.exists(), f"Missing SQL dump at {settings.sql_path}"
    corpus = read_sql_mcr_corpus(settings.sql_path)

    assert corpus.stats["ns0_pages_total"] == 425
    assert corpus.stats["missing_wikitext"] == 0
    assert corpus.stats["plantdb_map_total"] == 24

    out = build_stage1_artifacts(corpus, output_dir=tmp_path / "stage1")
    stats = out.stats

    # 2 redirects (#REDIRECT / #đổi), 1 junk (pid=189 Test)
    assert stats["page_type_counts"].get("redirect", 0) == 2
    assert stats["page_type_counts"].get("junk", 0) == 1

    # All 59 wikitables accounted for, no crash, Lúa 84-row table un-truncated
    assert stats["tables_total"] == 59
    assert stats["rowspan_tables"] >= 15
    assert stats["colspan_tables"] >= 14
    assert stats["no_bang_header_tables"] >= 7
    # 329 raw rows minus 6 merged subheader rows across no-'!' tables (pid=31 tbl=1, pid=61 tbl=0..4) -> 323 true data rows
    assert stats["total_data_rows"] >= 320

    # Verify all-! tables (pid=25, pid=31, pid=62) produce table_row_batch chunks
    for check_pid in (25, 31, 62):
        assert any(u.page_id == check_pid and u.chunk_kind == "table_row_batch" for u in out.text_units), (
            f"All-'!' table on pid={check_pid} was dropped"
        )

    # pid=62 Lúa 84-row table exists cleanly
    pages_by_title = {p["title"]: p for p in out.pages_meta}
    lua_pid = pages_by_title["Lúa"]["page_id"]
    lua_units = [u for u in out.text_units if u.page_id == lua_pid and u.chunk_kind == "table_row_batch"]
    lua_rows = sum(len(u.clean_text.splitlines()) for u in lua_units)
    assert lua_rows >= 80, f"Expected >= 80 linearized rows for Lúa table, got {lua_rows}"

    # Verify pid=379 Ổi sẻ morphology_id & pid=163/718 redirects & Bo=Poaceae flag
    pages_by_pid = {p["page_id"]: p for p in out.pages_meta}
    assert "morphology" not in pages_by_pid[379]["flags"]
    assert len(pages_by_pid[379]["morphology_ids"]) >= 1
    assert pages_by_pid[163]["page_type"] == "redirect"
    assert pages_by_pid[718]["page_type"] == "redirect"
    assert "bo_poaceae_taxonomy_bug" in pages_by_pid[2]["flags"] or any(
        "bo_poaceae_taxonomy_bug" in p["flags"] for p in out.pages_meta
    )

    # Every non-redirect, non-junk page has >= 1 DoanVanBan and >= 1 ExtractionBlock
    expected_active_pids = {
        p["page_id"] for p in out.pages_meta if p["page_type"] not in {"redirect", "junk"}
    }
    assert len(expected_active_pids) == 422
    assert {u.page_id for u in out.text_units} == expected_active_pids
    assert {b.page_id for b in out.extraction_blocks} == expected_active_pids
    assert 422 <= stats["extraction_blocks_total"] <= 1400

    # Regression checks (REQ-01, REQ-02, REQ-12): 0 duplicate units in same page, 0 leftover HTML tags,
    # 0 split raw_wikitext dups, and no-'!' tables merge rowspan=2 subheaders cleanly
    import re

    seen_same_page: set[tuple[int, str]] = set()
    for idx, u in enumerate(out.text_units):
        if len(u.clean_text) > 80:
            key = (u.page_id, u.clean_text)
            assert key not in seen_same_page, f"Duplicate clean_text on page {u.page_id}: {u.unit_id}"
            seen_same_page.add(key)
        assert not re.search(r"</?(?:references|nowiki|blockquote)\b[^>]*>", u.clean_text, re.IGNORECASE), (
            f"Leftover HTML tag in {u.unit_id}"
        )
        if (
            idx > 0
            and out.text_units[idx - 1].page_id == u.page_id
            and out.text_units[idx - 1].heading_path == u.heading_path
            and len(u.raw_wikitext) > 3800
        ):
            assert u.raw_wikitext != out.text_units[idx - 1].raw_wikitext, (
                f"Split unit duplicated raw_wikitext on {u.unit_id}"
            )
    p61_tables = [u.clean_text for u in out.text_units if u.page_id == 61 and u.chunk_kind == "table_row_batch"]
    assert any("Bón thúc (%) > Khi lúa hồi xanh" in t for t in p61_tables)
    assert all("Giống: Giống" not in t for t in p61_tables)


def test_stage1_v52_ingest_regressions(tmp_path: Path):
    from wikicrop_kg.ingest.sql_mcr_reader import RawWikiPage, WikiCorpus
    from wikicrop_kg.ingest.wikitext_cleaner import clean_wikitext_fragment, inspect_page_metadata

    cleaned_frag = clean_wikitext_fragment(
        "#\n#   \nNhiệt độ \\(20^{\\circ}C\\); giống lai Ðặc biệt 1 ´ 2 m."
    )
    assert not cleaned_frag.startswith("#")
    assert "Nhiệt độ 20°C; giống lai Đặc biệt 1 × 2 m." in cleaned_frag

    wikitext_species = (
        "{{InfoPlant1\n"
        "|TenViet=Lạc\n"
        "|Bo=Fabales\n"
        "|Ho=Fabaceae\n"
        "|Chi=Arachis\n"
        "|CacLoai={{DanhsachLoai|Arachis hypogaea|Arachis pintoi}}\n"
        "}}\n"
        "Cây lạc là cây công nghiệp ngắn ngày.\n"
        "== Kỹ thuật ==\n"
        "{| class=\"wikitable\"\n"
        "|+ Lịch bón\n"
        "! Giai đoạn !! Phân urê !! Lượng\n"
        "|-\n"
        "| colspan=\"3\" | Vụ hè thu\n"
        "|-\n"
        "| Bón lót || 100 % || 20 kg/ha\n"
        "|}\n"
        "== Thu hoạch ==\n"
        "Thu hoạch sau 100 ngày.\n"
        "# [[Ref bỏ qua]]\n"
    )
    wikitext_variety = (
        "{{InfoCropPlant\n"
        "|TenViet=Lúa ST25\n"
        "|Bo=Poales\n"
        "|Ho=Poaceae\n"
        "|Chi=Oryza\n"
        "|TenLoai=Oryza sativa\n"
        "}}\n"
        "Giống lúa ST25 cho năng suất cao.\n"
    )
    corpus = WikiCorpus(
        pages=[
            RawWikiPage(
                page_id=70,
                title_db="Lạc",
                title="Lạc",
                is_redirect_flag=False,
                page_latest=1,
                wikitext=wikitext_species,
                wiki_approval_status="approved_current",
                resolved_links=["Cây công nghiệp"],
            ),
            RawWikiPage(
                page_id=620,
                title_db="Lúa_ST25",
                title="Lúa ST25",
                is_redirect_flag=False,
                page_latest=2,
                wikitext=wikitext_variety,
                wiki_approval_status="approved_current",
                resolved_links=["Lúa"],
            ),
        ],
        plantdb_map={},
        non_empty_categories={},
        stats={},
    )
    meta_70 = inspect_page_metadata(wikitext_species, 70, "Lạc")
    assert "Arachis hypogaea" in (meta_70.infobox.get("CacLoai") or "")
    assert meta_70.entity_scope == "species_taxon"

    out = build_stage1_artifacts(corpus, output_dir=tmp_path / "s1_v52")
    pages_by_pid = {p["page_id"]: p for p in out.pages_meta}
    assert pages_by_pid[70]["entity_scope"] == "species_taxon"
    assert pages_by_pid[620]["entity_scope"] == "cultivar_variety"

    u70 = [u for u in out.text_units if u.page_id == 70]
    assert not any(u.clean_text.strip().startswith("#") for u in u70)
    kinds_and_headings = [(u.chunk_kind, u.heading_path) for u in u70]
    tbl_pos = next(i for i, (k, _) in enumerate(kinds_and_headings) if k == "table_row_batch")
    harvest_pos = next(i for i, (_, h) in enumerate(kinds_and_headings) if "Thu hoạch" in h)
    assert tbl_pos < harvest_pos, f"Table must stay before Thu hoạch, got {kinds_and_headings}"

    tbl_text = u70[tbl_pos].clean_text
    assert "Bảng: Lịch bón" in tbl_text
    assert "Phân mục bảng: Vụ hè thu" in tbl_text
    assert "Giai đoạn: Vụ hè thu" not in tbl_text
    b70 = next(b for b in out.extraction_blocks if b.page_id == 70)
    assert b70.context_card["entity_scope"] == "species_taxon"
    assert b70.context_card["resolved_links"] == ["Cây công nghiệp"]


def test_stage1_v53_regressions(tmp_path: Path):
    from wikicrop_kg.ingest.sql_mcr_reader import RawWikiPage, WikiCorpus
    from wikicrop_kg.ingest.table_grid_normalizer import normalize_page_tables
    from wikicrop_kg.ingest.wikitext_cleaner import clean_wikitext_fragment, inspect_page_metadata

    # 1) Bidi invisible chars (\u200e / \u200f) removed
    cleaned_bidi = clean_wikitext_fragment("Mật độ\u200e 100\u200f cây/ha.")
    assert "\u200e" not in cleaned_bidi and "\u200f" not in cleaned_bidi
    assert cleaned_bidi == "Mật độ 100 cây/ha."

    # 2) entity_scope refinements (redirect, non_entity, variety_subgroup, species_taxon on InfoCropPlant)
    m_redir = inspect_page_metadata("#đổi [[Trang đích]]", 901, "Trang chuyển")
    assert m_redir.page_type == "redirect"
    assert m_redir.entity_scope == "redirect"

    m_main = inspect_page_metadata("Chào mừng", 1, "Main Page")
    assert m_main.entity_scope == "non_entity"

    m_subgrp = inspect_page_metadata(
        "{{InfoCropPlant\n|TenCayTrong=Cây nhóm X\n|TenGiong=X\n|LoaiGiong=Nhóm giống theo mùa\n}}\n"
        "Cây nhóm X là nhóm giống trồng vụ xuân.\n",
        902,
        "Cây nhóm X",
    )
    assert m_subgrp.entity_scope == "variety_subgroup"

    m_subgrp_lead = inspect_page_metadata(
        "{{InfoCropPlant\n|TenCayTrong=Nhóm mẫu Y\n|TenGiong=Y\n}}\n"
        "Nhóm mẫu Y là một nhóm cây hạt đen.\n",
        903,
        "Nhóm mẫu Y",
    )
    assert m_subgrp_lead.entity_scope == "variety_subgroup"

    m_sp_lead = inspect_page_metadata(
        "{{InfoCropPlant\n|TenCayTrong=Cây loài A\n|TenGiong=Cây loài A\n|TenLoai=Genus alpha\n}}\n"
        "Cây loài A là loài Genus alpha thuộc họ Alphaaceae.\n",
        904,
        "Cây loài A",
    )
    assert m_sp_lead.entity_scope == "species_taxon"

    m_sp_binom = inspect_page_metadata(
        "{{InfoCropPlant\n|TenCayTrong=Cây loài B\n|TenGiong=Cây loài B\n}}\n"
        "Cây loài B (Genus beta) là cây một năm thuộc họ Betaaceae.\n",
        905,
        "Cây loài B",
    )
    assert m_sp_binom.entity_scope == "species_taxon"

    m_cult = inspect_page_metadata(
        "{{InfoCropPlant\n|TenCayTrong=Giống C1\n|TenGiong=C1\n}}\n"
        "Giống C1 (Genus gamma) cho năng suất cao.\n",
        906,
        "Giống C1",
    )
    assert m_cult.entity_scope == "cultivar_variety"

    # 3) Partial colspan="3" must NOT repeat cell text 3 times + empty '!' top header + wide table batch_size=6
    tbl_wiki = (
        "{| class=\"wikitable\"\n"
        "|-\n"
        "! rowspan=\"2\"| Năm\n"
        "!\n"
        "! colspan=\"3\"| Liều lượng\n"
        "|-\n"
        "! Giai đoạn\n"
        "! N\n"
        "! P\n"
        "! K\n"
        "|-\n"
        "! 1\n"
        "! Bón lót\n"
        "! 10\n"
        "! 20\n"
        "! 30\n"
        "|-\n"
        "! 2 trở đi\n"
        "! Bón thúc\n"
        "! colspan=\"3\"| Tăng 10% theo năng suất\n"
        "|}\n"
    )
    t_res, _ = normalize_page_tables(tbl_wiki)
    assert len(t_res) == 1
    assert t_res[0].headers == ["Năm", "Giai đoạn", "Liều lượng > N", "Liều lượng > P", "Liều lượng > K"]
    batch_txt = t_res[0].batches[0].clean_text
    assert batch_txt.count("Tăng 10% theo năng suất") == 1
    assert "Liều lượng > N / P / K: Tăng 10% theo năng suất" in batch_txt

    wide_rows = "\n".join(f"|-\n| {i} || a || b || c || d || e || f" for i in range(1, 9))
    wide_tbl = "{| class=\"wikitable\"\n! C1 !! C2 !! C3 !! C4 !! C5 !! C6 !! C7\n" + wide_rows + "\n|}"
    wide_res, _ = normalize_page_tables(wide_tbl)
    assert wide_res[0].batches[0].row_count == 6
    assert wide_res[0].batches[1].row_count == 2

    # 4) Lead-in ':' paragraph stays with following table + preceding_section_tail + table merge limit + copy-paste flag
    long_p = " ".join(["Đoạn mô tả kỹ thuật canh tác dài."] * 120)  # >3800 chars -> splits into chunk0 + short tail ':' chunk1
    tbl_p = (
        "{| class=\"wikitable\"\n"
        "! Tuổi !! Lượng\n"
        "|-\n"
        "| 1 || 100 g\n"
        "|}"
    )
    p_lead = (
        "== Bón phân ==\n\n"
        f"{long_p}\n\n"
        "Lượng phân bón khuyến cáo như sau:\n\n"
        f"{tbl_p}\n"
    )
    big_tbl_rows_1 = "\n".join(
        f"|-\n| {i} || {'Mô tả chi tiết giống thử nghiệm dài. ' * 6}" for i in range(1, 7)
    )
    big_tbl_rows_2 = "\n".join(
        f"|-\n| {i} || {'Mô tả chi tiết giống thử nghiệm dài. ' * 6}" for i in range(7, 13)
    )
    p_two_tables = (
        "== Bảng lớn ==\n"
        "{| class=\"wikitable\"\n! STT !! Mô tả\n" + big_tbl_rows_1 + "\n|}\n\n"
        "{| class=\"wikitable\"\n! STT !! Mô tả\n" + big_tbl_rows_2 + "\n|}\n"
    )
    shared_lead = (
        "Giống Mẫu Alpha là giống cây trồng có nguồn gốc chọn tạo rõ ràng, "
        "thời gian sinh trưởng trung bình 100 ngày, thích nghi tốt với nhiều vùng sinh thái "
        "và đạt năng suất ổn định qua các vụ."
    )
    corpus = WikiCorpus(
        pages=[
            RawWikiPage(
                page_id=910,
                title_db="Trang_bảng_dẫn",
                title="Trang bảng dẫn",
                is_redirect_flag=False,
                page_latest=1,
                wikitext=p_lead,
                wiki_approval_status="pending",
            ),
            RawWikiPage(
                page_id=911,
                title_db="Cây_mẫu_Alpha",
                title="Cây mẫu Alpha",
                is_redirect_flag=False,
                page_latest=2,
                wikitext=(
                    "{{InfoCropPlant\n|TenCayTrong=Cây mẫu Alpha\n|TenGiong=Mẫu Alpha\n}}\n"
                    f"== Giới thiệu ==\n{shared_lead}\n"
                ),
                wiki_approval_status="pending",
            ),
            RawWikiPage(
                page_id=912,
                title_db="Cây_mẫu_Beta",
                title="Cây mẫu Beta",
                is_redirect_flag=False,
                page_latest=3,
                wikitext=(
                    "{{InfoCropPlant\n|TenCayTrong=Cây mẫu Alpha\n|TenGiong=Cây mẫu Alpha\n}}\n"
                    f"== Giới thiệu ==\n{shared_lead}\n"
                ),
                wiki_approval_status="pending",
            ),
            RawWikiPage(
                page_id=913,
                title_db="Trang_hai_bảng",
                title="Trang hai bảng",
                is_redirect_flag=False,
                page_latest=4,
                wikitext=p_two_tables,
                wiki_approval_status="pending",
            ),
        ],
        plantdb_map={},
        non_empty_categories={},
        stats={},
    )
    out = build_stage1_artifacts(corpus, output_dir=tmp_path / "s1_v53")
    b910 = [b for b in out.extraction_blocks if b.page_id == 910]
    assert len(b910) == 2
    tbl_blk = next(b for b in b910 if any(c["chunk_kind"] == "table_row_batch" for c in b.chunks))
    chunk_kinds = [c["chunk_kind"] for c in tbl_blk.chunks]
    assert chunk_kinds == ["prose_section", "table_row_batch"]
    assert any("khuyến cáo như sau:" in c["clean_text"] for c in tbl_blk.chunks)
    assert "preceding_section_tail" in tbl_blk.context_card
    assert len(tbl_blk.context_card["preceding_section_tail"]) <= 280

    b913 = [b for b in out.extraction_blocks if b.page_id == 913]
    assert len(b913) == 2
    for b in b913:
        assert sum(1 for c in b.chunks if c["chunk_kind"] == "table_row_batch") == 1

    by_pid = {p["page_id"]: p for p in out.pages_meta}
    assert "source_copy_paste_mismatch" not in by_pid[911]["flags"]
    assert "source_copy_paste_mismatch" in by_pid[912]["flags"]
    b912 = next(b for b in out.extraction_blocks if b.page_id == 912)
    assert "source_copy_paste_mismatch" in b912.context_card["flags"]
    assert b912.context_card["copy_paste_suspect_of"] == 911

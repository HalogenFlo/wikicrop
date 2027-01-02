/* Giao diện WikiCrop v6.5: Bố cục 2 cột, trích dẫn bấm được, đồ thị radial semantic + zoom/pan */

(function () {
  "use strict";

  const MODE_LABELS = {
    auto: "Tự động",
    local: "Tra chi tiết",
    global: "Tổng hợp",
    hybrid: "Kết hợp",
  };

  const ORIGIN_LABELS = {
    citation: { text: "Trích dẫn trực tiếp", cls: "badge-emerald" },
    fact_evidence: { text: "Chứng cứ dữ kiện", cls: "badge-amber" },
    retrieved_passage: { text: "Đoạn văn liên quan", cls: "badge-soft" },
  };

  const REL_LABELS_VI = {
    KHANG: "kháng",
    CHONG_CHIU: "chống chịu",
    BI_HAI_BOI: "bị hại bởi",
    NHIEM: "nhiễm",
    CHIU_DUOC: "chịu được",
    NHAY_CAM_VOI: "nhạy cảm với",
    THICH_HOP_VOI: "thích hợp",
    THICH_NGHI_TAI: "thích nghi tại",
    CO_XUAT_XU_TU: "xuất xứ",
    CO_NGUON_GOC_TU: "nguồn gốc",
    DUOC_CHON_TAO_BOI: "chọn tạo bởi",
    THUOC_PHAN_LOAI: "thuộc nhóm",
    BAO_GOM: "bao gồm",
    CHUA_HOAT_CHAT: "chứa hoạt chất",
    CUNG_CAP_DUONG_CHAT: "cung cấp",
    DAC_TRI_CHO: "đặc trị",
    SU_DUNG_VAT_TU: "dùng vật tư",
    TRANH_VAT_TU: "tránh vật tư",
    CO_TRIEU_CHUNG: "triệu chứng",
    LUAN_CANH_VOI: "luân canh với",
    XEN_CANH_VOI: "xen canh với",
    LAM_GOC_GHEP_CHO: "gốc ghép cho",
    KE_NHIEM: "kế nhiệm",
    THAY_THE_CHO: "thay thế",
    DOI_CHUNG_VOI: "đối chứng với",
    PHAT_SINH_TAI: "phát sinh tại",
    TRUYEN_BOI: "truyền bởi",
    DUNG_DE: "dùng để",
    CO_KY_CHU_PHU: "ký chủ phụ",
    HO_TRO_CHAN_GIO: "chắn gió cho",
    CO_TAI_NGUYEN_GEN: "tài nguyên gen",
    CO_BO_PHAN: "có bộ phận",
    CO_GIAI_DOAN: "giai đoạn",
    LIEN_QUAN_DEN: "liên quan",
  };

  const NODE_STYLES = {
    author: { fill: "#eff6ff", stroke: "#60a5fa", text: "#1e3a8a", dot: "#2563eb", legend: "Tác giả / Vùng" },
    place: { fill: "#fffbeb", stroke: "#d97706", text: "#78350f", dot: "#d97706", legend: "Địa danh" },
    pest: { fill: "#fef2f2", stroke: "#dc2626", text: "#7f1d1d", dot: "#dc2626", legend: "Bệnh hại" },
    taxon: { fill: "#f4f8ee", stroke: "#65a30d", text: "#365314", dot: "#65a30d", legend: "Nhóm phân loại" },
    material: { fill: "#f5f3ff", stroke: "#8b5cf6", text: "#4c1d95", dot: "#7c3aed", legend: "Vật tư / Hoạt chất" },
    plant: { fill: "#ffffff", stroke: "#0f6b58", text: "#134e4a", dot: "#14b8a6", legend: "Cây / Giống" },
  };

  function nodeCategoryFor(labels, key) {
    const lblSet = new Set((labels || []).map((x) => String(x || "").trim()));
    const k = String(key || "").trim().toLowerCase();
    if (
      lblSet.has("TacGiaDonVi") ||
      k.startsWith("tacgiadonvi:") ||
      k.startsWith("tacgia:") ||
      k.startsWith("donvi:") ||
      k.startsWith("author:") ||
      k.startsWith("org:")
    ) {
      return "author";
    }
    if (
      lblSet.has("DiaDanh") ||
      k.startsWith("diadanh:") ||
      k.startsWith("xuatxu:") ||
      k.startsWith("place:") ||
      k.startsWith("location:")
    ) {
      return "place";
    }
    if (
      lblSet.has("SauBenh") ||
      lblSet.has("TrieuChung") ||
      k.startsWith("saubenh:") ||
      k.startsWith("trieuchung:") ||
      k.startsWith("pest:") ||
      k.startsWith("disease:")
    ) {
      return "pest";
    }
    if (
      lblSet.has("PhanLoaiSinhHoc") ||
      lblSet.has("NhomCay") ||
      lblSet.has("PhanNhomGiong") ||
      k.startsWith("phannhomgiong:") ||
      k.startsWith("phanloaisinhhoc:") ||
      k.startsWith("nhomcay:") ||
      k.startsWith("taxon:") ||
      k.startsWith("group:")
    ) {
      return "taxon";
    }
    if (
      lblSet.has("HoatChatDuongChat") ||
      lblSet.has("SanPhamVatTu") ||
      k.startsWith("hoatchatduongchat:") ||
      k.startsWith("hoatchat:") ||
      k.startsWith("vattu:") ||
      k.startsWith("sanphamvattu:") ||
      k.startsWith("active:") ||
      k.startsWith("product:") ||
      k.startsWith("material:")
    ) {
      return "material";
    }
    return "plant";
  }

  function escapeHtml(raw) {
    return String(raw ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  async function safeJson(resp) {
    try {
      if (resp && typeof resp.text === "function") {
        const body = await resp.text();
        if (!body) return {};
        const parsed = JSON.parse(body);
        return parsed && typeof parsed === "object" ? parsed : {};
      }
      return await resp.json();
    } catch (_err) {
      return { detail: `HTTP ${resp && resp.status ? resp.status : "error"}` };
    }
  }

  function safeExternalHttpUrl(raw) {
    const s = String(raw || "").trim();
    if (/^https?:\/\/[^\s<>"]+$/i.test(s)) return s;
    return "";
  }

  const WEB_LINK_ICON_SVG =
    '<svg class="ext-web-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">' +
    '<circle cx="8" cy="8" r="6.5"/>' +
    '<path d="M1.8 8h12.4M8 1.5c1.9 2 2.9 4.2 2.9 6.5S9.9 12.5 8 14.5C6.1 12.5 5.1 10.3 5.1 8S6.1 3.5 8 1.5z"/>' +
    "</svg>";

  function renderWikiLinksSection(wikiLinks, expanded) {
    const links = (wikiLinks || []).filter((it) => it && safeExternalHttpUrl(it.url));
    if (!links.length) return "";
    const limit = expanded ? links.length : Math.min(links.length, 8);
    const pills = links
      .slice(0, limit)
      .map((it) => {
        const href = safeExternalHttpUrl(it.url);
        const cls = it.kind === "section" ? "wiki-link-pill is-section" : "wiki-link-pill";
        const tip = `Chuyển sang trang web wikicrop.lab.io.vn — ${it.section ? `mục «${it.section}»` : `bài «${it.title}»`} (tab mới)`;
        return `<a class="${cls}" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer" title="${escapeHtml(tip)}">${escapeHtml(it.title)} <span aria-hidden="true">↗</span></a>`;
      })
      .join("");
    const toggleBtn =
      links.length > 8
        ? `<button type="button" class="btn-ghost wiki-toggle-btn" data-wiki-toggle="1">${expanded ? "Thu gọn" : `Xem tất cả ${links.length} trang`}</button>`
        : "";
    return `
      <div class="wiki-links-box">
        <div class="wiki-links-header">
          <span class="wiki-links-title">${WEB_LINK_ICON_SVG} Mở trang web bài viết gốc (${links.length} trang) <span class="wiki-links-sub">· chuyển sang wikicrop.lab.io.vn (tab mới)</span></span>
          ${toggleBtn}
        </div>
        <div class="wiki-links-list">${pills}</div>
      </div>
    `;
  }

  function normGraphSearch(raw) {
    return String(raw || "")
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[đĐ]/g, "d")
      .toLowerCase()
      .trim();
  }

  function fmtIntVi(val) {
    if (typeof val !== "number" || Number.isNaN(val)) return String(val ?? "?");
    return val.toLocaleString("vi-VN");
  }

  function humanizeRelLabel(relType) {
    const key = String(relType || "").trim();
    return REL_LABELS_VI[key] || key.toLowerCase().replace(/_/g, " ");
  }

  function highlightQuotesInText(fullText, quotes) {
    const text = String(fullText || "");
    if (!text) return "";
    const validQuotes = (quotes || [])
      .map((q) => String(q || "").trim())
      .filter((q) => q.length >= 10);

    const ranges = [];
    const lowerText = text.toLowerCase();
    for (const q of validQuotes) {
      const idx = lowerText.indexOf(q.toLowerCase());
      if (idx !== -1) ranges.push([idx, idx + q.length]);
    }
    if (!ranges.length) return escapeHtml(text);
    ranges.sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const r of ranges) {
      if (!merged.length || r[0] > merged[merged.length - 1][1]) merged.push([...r]);
      else merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], r[1]);
    }
    let out = "";
    let cursor = 0;
    for (const [start, end] of merged) {
      if (start > cursor) out += escapeHtml(text.slice(cursor, start));
      out += `<mark>${escapeHtml(text.slice(start, end))}</mark>`;
      cursor = end;
    }
    if (cursor < text.length) out += escapeHtml(text.slice(cursor));
    return out;
  }

  function renderExcerptsHtml(excerpts) {
    if (!excerpts || !excerpts.length) {
      return '<p class="panel-hint">Chưa có đoạn trích xuất tài liệu gốc nào cho kết quả này.</p>';
    }
    return excerpts
      .map((ex, idx) => {
        const originMeta = ORIGIN_LABELS[ex.excerpt_origin] || ORIGIN_LABELS.retrieved_passage;
        const quotes = ex.quotes || [];
        const scorePart = typeof ex.score === "number" ? `<span>Độ khớp ${ex.score.toFixed(2)}</span>` : "";
        const factsPart = (ex.related_facts || []).length
          ? `<div class="excerpt-facts">${ex.related_facts
              .slice(0, 3)
              .map((rf) => `<span class="chip">${escapeHtml(rf)}</span>`)
              .join("")}</div>`
          : "";
        const bodyText = ex.full_text
          ? highlightQuotesInText(ex.full_text, quotes)
          : escapeHtml(quotes[0] || "");
        const titleRaw = ex.page_title || "Tài liệu gốc";
        const displayTitle = /wikicrop/i.test(titleRaw) ? titleRaw : `${titleRaw} — WikiCrop`;
        const wikiHref = safeExternalHttpUrl(ex.wiki_url || ex.wiki_page_url || "");
        const titleHtml = wikiHref
          ? `<a class="excerpt-title-link" href="${escapeHtml(wikiHref)}" target="_blank" rel="noopener noreferrer" title="Chuyển sang trang web wikicrop.lab.io.vn (tab mới)">${escapeHtml(displayTitle)} ↗</a>`
          : escapeHtml(displayTitle);
        const sectionLine = ex.section_path
          ? `<div class="excerpt-section-line">Mục: ${escapeHtml(ex.section_path)}</div>`
          : "";
        const wikiBtn = wikiHref
          ? `<a class="btn-wiki-link" href="${escapeHtml(wikiHref)}" target="_blank" rel="noopener noreferrer" title="Chuyển sang trang web wikicrop.lab.io.vn (tab mới)">${WEB_LINK_ICON_SVG} Mở trang web gốc <span aria-hidden="true">↗</span></a>`
          : "";

        return `
          <div class="excerpt-card" id="excerpt-card-${idx}" data-excerpt-idx="${idx}">
            <div class="excerpt-top">
              <div class="excerpt-title">${titleHtml}</div>
              <div class="excerpt-meta">
                <span class="badge ${originMeta.cls}">${escapeHtml(originMeta.text)}</span>
                ${scorePart}
              </div>
            </div>
            ${sectionLine}
            <div class="excerpt-full-text">${bodyText}</div>
            ${factsPart}
            <div class="excerpt-actions">
              ${wikiBtn}
              <button type="button" class="btn-ghost btn-view-passage" data-unit-id="${escapeHtml(ex.unit_id)}">
                Xem đoạn trước / sau
              </button>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function buildCitationUnitMap(excerpts, citations) {
    const unitToIdx = new Map();
    (excerpts || []).forEach((ex, i) => {
      const uid = String(ex && ex.unit_id ? ex.unit_id : "").trim();
      if (uid && !unitToIdx.has(uid)) unitToIdx.set(uid, i);
    });
    const orderedUids = [];
    const seen = new Set();
    for (const c of citations || []) {
      const uid = String((c && (c.source_id || c.unit_id || c.chunk_id)) || "").trim();
      if (uid && unitToIdx.has(uid) && !seen.has(uid)) {
        seen.add(uid);
        orderedUids.push(uid);
      }
    }
    return { unitToIdx, orderedUids };
  }

  function renderParagraphWithCites(text, idx, excerpts, citations, paragraphCitations = []) {
    const safe = escapeHtml(text);
    const trimmed = String(text || "").trim();
    if (/^(?:Lưu ý|\[Cảnh báo pháp lý)/i.test(trimmed)) return safe;
    const { unitToIdx, orderedUids } = buildCitationUnitMap(excerpts, citations);
    const entry = paragraphCitations.find((it) => it && typeof it === "object" && !Array.isArray(it) && it.paragraph_index === idx) ?? paragraphCitations[idx];
    let matchedUids = [];
    if (entry && typeof entry === "object" && !Array.isArray(entry)) {
      if (entry.is_safety === true) return safe;
      const explicitUids = Array.isArray(entry.unit_ids) ? entry.unit_ids : [];
      if (explicitUids.length === 0) return safe;
      matchedUids = explicitUids.map((c) => String(c)).filter((u) => unitToIdx.has(u));
    } else if (entry === undefined) {
      if (orderedUids[idx]) matchedUids = [orderedUids[idx]];
    } else if (Array.isArray(entry)) {
      matchedUids = entry.map((c) => String(c)).filter((u) => unitToIdx.has(u));
    }
    if (!orderedUids.length || !matchedUids.length) return safe;
    const seenIdxs = new Set();
    const badges = [];
    for (const u of matchedUids) {
      const targetExIdx = unitToIdx.get(u);
      if (targetExIdx === undefined || seenIdxs.has(targetExIdx)) continue;
      seenIdxs.add(targetExIdx);
      const citeNum = targetExIdx + 1;
      badges.push(`<button type="button" class="cite-sup" data-cite-idx="${targetExIdx}" data-unit-id="${escapeHtml(u)}" title="Xem dẫn chứng [${citeNum}] (${escapeHtml(u)})">[${citeNum}]</button>`);
      if (badges.length >= 3) break;
    }
    return badges.length ? `${safe} ${badges.join(" ")}` : safe;
  }

  // Per-container interactive pan, zoom, node-drag, and selection state for SVG graphs
  const graphViewStates = new WeakMap();
  let activeDragContainer = null;
  let activeNodeDrag = null;
  let canvasPanMoved = false;

  function getGraphView(container) {
    let st = graphViewStates.get(container);
    if (!st) {
      st = { scale: 1, tx: 0, ty: 0, dragging: false, startX: 0, startY: 0, origTx: 0, origTy: 0 };
      graphViewStates.set(container, st);
    }
    return st;
  }

  function clientToGraphPoint(container, clientX, clientY) {
    const svg = container.querySelector("svg");
    const vp = container.querySelector(".kg-viewport");
    if (svg && vp && typeof svg.createSVGPoint === "function" && typeof vp.getScreenCTM === "function") {
      const ctm = vp.getScreenCTM();
      if (ctm) {
        const pt = svg.createSVGPoint();
        pt.x = clientX;
        pt.y = clientY;
        const local = pt.matrixTransform(ctm.inverse());
        return { x: local.x, y: local.y };
      }
    }
    const st = getGraphView(container);
    if (svg && svg.viewBox && svg.viewBox.baseVal) {
      const rect = svg.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const vb = svg.viewBox.baseVal;
        const vx = vb.x + ((clientX - rect.left) / rect.width) * vb.width;
        const vy = vb.y + ((clientY - rect.top) / rect.height) * vb.height;
        return { x: (vx - st.tx) / (st.scale || 1), y: (vy - st.ty) / (st.scale || 1) };
      }
    }
    return { x: clientX, y: clientY };
  }

  function screenDeltaToSvg(container, dxScreen, dyScreen) {
    const svg = container.querySelector("svg");
    if (svg && svg.viewBox && svg.viewBox.baseVal) {
      const rect = svg.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        return {
          dx: (dxScreen / rect.width) * svg.viewBox.baseVal.width,
          dy: (dyScreen / rect.height) * svg.viewBox.baseVal.height,
        };
      }
    }
    return { dx: dxScreen, dy: dyScreen };
  }

  function boxWidthForNode(name, isFocus) {
    const s = String(name || "");
    const label = s.length > 22 ? `${s.slice(0, 20)}…` : s;
    return Math.max(isFocus ? 120 : 102, Math.min(188, label.length * 7.1 + (isFocus ? 32 : 24)));
  }

  function clampToNodeEdge(from, to, halfW, halfH) {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    if (Math.abs(dx) < 0.01 && Math.abs(dy) < 0.01) return { x: from.x, y: from.y };
    const tx = Math.abs(dx) > 0.01 ? halfW / Math.abs(dx) : Infinity;
    const ty = Math.abs(dy) > 0.01 ? halfH / Math.abs(dy) : Infinity;
    const t = Math.min(tx, ty);
    return { x: from.x + dx * t, y: from.y + dy * t };
  }

  function computeEdgeGeometry(edge, nodesMap, layoutMode, width, useCurve) {
    const s = nodesMap.get(edge.src_key);
    const d = nodesMap.get(edge.dst_key);
    if (!s || !d || s.key === d.key) return null;
    const sFocus = Boolean(s.isFocus || s.isCenter);
    const dFocus = Boolean(d.isFocus || d.isCenter);
    if (layoutMode === "bipartite" && !edge.dragged) {
      if (Math.abs(s.x - d.x) < 10) {
        const onLeft = s.x < width / 2;
        const side = onLeft ? -1 : 1;
        const sx = s.x + (side * boxWidthForNode(s.name, sFocus)) / 2;
        const dx = d.x + (side * (boxWidthForNode(d.name, dFocus) / 2 + 5));
        const cpx = sx + side * (56 + Math.min(48, Math.abs(d.y - s.y) * 0.25));
        const cpy = (s.y + d.y) / 2;
        return {
          d: `M ${sx.toFixed(1)} ${s.y.toFixed(1)} Q ${cpx.toFixed(1)} ${cpy.toFixed(1)}, ${dx.toFixed(1)} ${d.y.toFixed(1)}`,
          mx: 0.25 * sx + 0.5 * cpx + 0.25 * dx,
          my: cpy,
        };
      }
      const leftToRight = d.x >= s.x;
      const x1 = s.x + ((leftToRight ? 1 : -1) * boxWidthForNode(s.name, sFocus)) / 2;
      const x2 = d.x - ((leftToRight ? 1 : -1) * (boxWidthForNode(d.name, dFocus) / 2 + 5));
      const cpx = (x1 + x2) / 2;
      return {
        d: `M ${x1.toFixed(1)} ${s.y.toFixed(1)} C ${cpx.toFixed(1)} ${s.y.toFixed(1)}, ${cpx.toFixed(1)} ${d.y.toFixed(1)}, ${x2.toFixed(1)} ${d.y.toFixed(1)}`,
        mx: cpx,
        my: (s.y + d.y) / 2,
      };
    }
    const sPt = clampToNodeEdge(s, d, boxWidthForNode(s.name, sFocus) / 2 + 2, sFocus ? 21 : 19);
    const dPt = clampToNodeEdge(d, s, boxWidthForNode(d.name, dFocus) / 2 + 6, dFocus ? 23 : 21);
    const dx = dPt.x - sPt.x;
    const dy = dPt.y - sPt.y;
    const norm = Math.hypot(dx, dy) || 1;
    const curve = useCurve ? 14 : 6;
    const cpx = (sPt.x + dPt.x) / 2 - (dy / norm) * curve;
    const cpy = (sPt.y + dPt.y) / 2 + (dx / norm) * curve;
    return {
      d: `M ${sPt.x.toFixed(1)} ${sPt.y.toFixed(1)} Q ${cpx.toFixed(1)} ${cpy.toFixed(1)} ${dPt.x.toFixed(1)} ${dPt.y.toFixed(1)}`,
      mx: 0.25 * sPt.x + 0.5 * cpx + 0.25 * dPt.x,
      my: 0.25 * sPt.y + 0.5 * cpy + 0.25 * dPt.y,
    };
  }

  function initGraphPhysicsModel(container, model) {
    if (!model) return model;
    const nodeDomMap = new Map();
    container.querySelectorAll(".svg-node").forEach((g) => {
      const key = g.dataset.entityKey || "";
      if (!key) return;
      nodeDomMap.set(key, {
        g,
        rect: g.querySelector("rect"),
        text: g.querySelector("text"),
      });
    });

    const edgeDomList = [];
    container.querySelectorAll(".svg-edge").forEach((g) => {
      const idx = Number(g.dataset.edgeIdx);
      const edge = Number.isInteger(idx) ? model.edges[idx] : null;
      if (!edge) return;
      const lblGroup = g.querySelector(".svg-edge-label");
      const lblRect = lblGroup ? lblGroup.querySelector("rect") : null;
      const lblText = lblGroup ? lblGroup.querySelector("text") : null;
      const lblW = lblRect ? Number(lblRect.getAttribute("width")) || 46 : 46;
      edgeDomList.push({ g, path: g.querySelector(".svg-edge-path"), lblRect, lblText, lblW, edge });
    });

    const adjMap = new Map();
    const addAdjKey = (a, b) => {
      if (!adjMap.has(a)) adjMap.set(a, new Set());
      adjMap.get(a).add(b);
    };
    model.nodesMap.forEach((n, k) => {
      n.origX = n.x;
      n.origY = n.y;
      n.vx = 0;
      n.vy = 0;
      n.pinned = false;
      n.isDragging = false;
      n.halfW = boxWidthForNode(n.name, Boolean(n.isFocus || n.isCenter)) / 2;
      n.halfH = Boolean(n.isFocus || n.isCenter) ? 19 : 17;
      adjMap.set(k, new Set());
    });
    for (const e of model.edges) {
      const s = model.nodesMap.get(e.src_key);
      const d = model.nodesMap.get(e.dst_key);
      if (!s || !d || s.key === d.key) continue;
      const dist = Math.hypot(d.x - s.x, d.y - s.y);
      const minLen = s.halfW + d.halfW + 46;
      e.restLen = Math.max(minLen, Math.min(dist > 1 ? dist : minLen, 360));
      addAdjKey(s.key, d.key);
      addAdjKey(d.key, s.key);
    }

    model.nodeDomMap = nodeDomMap;
    model.edgeDomList = edgeDomList;
    model.adjMap = adjMap;
    model.rafId = 0;
    model.alpha = 0;
    model.activeDragKey = "";
    return model;
  }

  function stopGraphPhysics(container) {
    const model = container && container._kgGraph;
    if (!model) return;
    if (model.rafId) {
      window.cancelAnimationFrame(model.rafId);
      model.rafId = 0;
    }
    model.alpha = 0;
  }

  function renderPhysicsFrame(container, onlyEdgeKey) {
    const model = container && container._kgGraph;
    if (!model || !model.nodeDomMap || !model.edgeDomList) return;

    model.nodesMap.forEach((n, key) => {
      if (onlyEdgeKey && key !== onlyEdgeKey) return;
      const dom = model.nodeDomMap.get(key);
      if (!dom) return;
      if (dom.rect) {
        dom.rect.setAttribute("x", (n.x - n.halfW).toFixed(1));
        dom.rect.setAttribute("y", (n.y - n.halfH).toFixed(1));
      }
      if (dom.text) {
        dom.text.setAttribute("x", n.x.toFixed(1));
        dom.text.setAttribute("y", (n.y + 4.5).toFixed(1));
      }
      if (dom.g) {
        dom.g.classList.toggle("is-pinned", Boolean(n.pinned));
      }
    });

    for (let i = 0; i < model.edgeDomList.length; i += 1) {
      const item = model.edgeDomList[i];
      const e = item.edge;
      if (onlyEdgeKey && e.src_key !== onlyEdgeKey && e.dst_key !== onlyEdgeKey) continue;
      e.dragged = true;
      const geom = computeEdgeGeometry(e, model.nodesMap, model.layoutMode, model.width, model.useCurve);
      if (!geom) continue;
      if (item.path) item.path.setAttribute("d", geom.d);
      if (item.lblRect) {
        item.lblRect.setAttribute("x", (geom.mx - item.lblW / 2).toFixed(1));
        item.lblRect.setAttribute("y", (geom.my - 9.5).toFixed(1));
      }
      if (item.lblText) {
        item.lblText.setAttribute("x", geom.mx.toFixed(1));
        item.lblText.setAttribute("y", (geom.my + 3.5).toFixed(1));
      }
    }
  }

  function updateNodeAndConnectedEdges(container, nodeKey) {
    renderPhysicsFrame(container, nodeKey);
  }

  function getActiveCollisionNodes(model) {
    const allNodes = Array.from(model.nodesMap.values());
    if (allNodes.length <= 160) return allNodes;
    const activeKeys = new Set();
    const seed = model.activeDragKey || "";
    if (seed && model.nodesMap.has(seed)) {
      activeKeys.add(seed);
      const nb1 = model.adjMap.get(seed) || new Set();
      nb1.forEach((k1) => {
        activeKeys.add(k1);
        const nb2 = model.adjMap.get(k1) || new Set();
        nb2.forEach((k2) => {
          if (activeKeys.size < 160) activeKeys.add(k2);
        });
      });
    } else {
      model.nodesMap.forEach((n, k) => {
        if ((n.pinned || Math.abs(n.vx) > 0.05 || Math.abs(n.vy) > 0.05) && activeKeys.size < 160) {
          activeKeys.add(k);
          const nb1 = model.adjMap.get(k) || new Set();
          nb1.forEach((k1) => {
            if (activeKeys.size < 160) activeKeys.add(k1);
          });
        }
      });
    }
    if (!activeKeys.size) return [];
    const list = [];
    activeKeys.forEach((k) => {
      const n = model.nodesMap.get(k);
      if (n) list.push(n);
    });
    return list;
  }

  function stepGraphPhysics(container) {
    const model = container && container._kgGraph;
    if (!model || !document.body.contains(container)) {
      if (model) model.rafId = 0;
      return;
    }

    const alpha = model.alpha;
    const nodes = model.nodesMap;
    const activeDragNode = model.activeDragKey ? nodes.get(model.activeDragKey) : null;

    // 1) Spring attraction along every edge (Hooke's law toward rest length)
    const springK = 0.06 * Math.max(0.25, alpha);
    for (let i = 0; i < model.edges.length; i += 1) {
      const e = model.edges[i];
      const s = nodes.get(e.src_key);
      const d = nodes.get(e.dst_key);
      if (!s || !d || s.key === d.key) continue;
      let dx = d.x - s.x;
      let dy = d.y - s.y;
      let dist = Math.hypot(dx, dy);
      if (dist < 0.01) {
        dx = 1;
        dy = 0;
        dist = 1;
      }
      const rest = e.restLen || 140;
      const force = (dist - rest) * springK;
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      if (!s.pinned && !s.isDragging) {
        s.vx += fx;
        s.vy += fy;
      }
      if (!d.pinned && !d.isDragging) {
        d.vx -= fx;
        d.vy -= fy;
      }
    }

    // 2) Rectangular collision avoidance / repulsion between nearby nodes
    const colNodes = getActiveCollisionNodes(model);
    const padX = 16;
    const padY = 12;
    for (let i = 0; i < colNodes.length; i += 1) {
      const a = colNodes[i];
      for (let j = i + 1; j < colNodes.length; j += 1) {
        const b = colNodes[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const overlapX = a.halfW + b.halfW + padX - Math.abs(dx);
        const overlapY = a.halfH + b.halfH + padY - Math.abs(dy);
        if (overlapX > 0 && overlapY > 0) {
          let px = 0;
          let py = 0;
          if (overlapX < overlapY) {
            const signX = dx >= 0 ? 1 : -1;
            px = signX * Math.min(overlapX, 18) * 0.32;
          } else {
            const signY = dy >= 0 ? 1 : -1;
            py = signY * Math.min(overlapY, 18) * 0.32;
          }
          if (!a.pinned && !a.isDragging) {
            a.vx -= px;
            a.vy -= py;
          }
          if (!b.pinned && !b.isDragging) {
            b.vx += px;
            b.vy += py;
          }
        }
      }
    }

    // 3) Soft gravity tether toward initial layout + velocity damping + clamp
    const tetherK = 0.008;
    const damping = 0.78;
    const maxStep = 24;
    let maxVel = 0;
    nodes.forEach((n) => {
      if (n.pinned || n.isDragging) {
        n.vx = 0;
        n.vy = 0;
        return;
      }
      n.vx += (n.origX - n.x) * tetherK;
      n.vy += (n.origY - n.y) * tetherK;
      n.vx *= damping;
      n.vy *= damping;
      const spd = Math.hypot(n.vx, n.vy);
      if (spd > maxStep) {
        n.vx = (n.vx / spd) * maxStep;
        n.vy = (n.vy / spd) * maxStep;
      }
      if (spd > 0.02) {
        n.x += n.vx;
        n.y += n.vy;
        if (spd > maxVel) maxVel = spd;
      } else {
        n.vx = 0;
        n.vy = 0;
      }
    });

    renderPhysicsFrame(container, "");

    if (activeDragNode && activeDragNode.isDragging) {
      model.alpha = Math.max(0.30, model.alpha * 0.96);
    } else {
      model.alpha *= 0.92;
    }

    if (model.alpha > 0.015 || (activeDragNode && activeDragNode.isDragging) || maxVel > 0.15) {
      model.rafId = window.requestAnimationFrame(() => stepGraphPhysics(container));
    } else {
      model.rafId = 0;
      model.alpha = 0;
    }
  }

  function startGraphPhysics(container, alpha) {
    const model = container && container._kgGraph;
    if (!model) return;
    model.alpha = Math.max(model.alpha || 0, alpha || 0.35);
    if (!model.rafId) {
      model.rafId = window.requestAnimationFrame(() => stepGraphPhysics(container));
    }
  }

  function resetGraphPositionsAndView(container) {
    if (!container) return;
    stopGraphPhysics(container);
    const model = container._kgGraph;
    if (model && model.nodesMap) {
      model.nodesMap.forEach((n) => {
        n.x = n.origX;
        n.y = n.origY;
        n.vx = 0;
        n.vy = 0;
        n.pinned = false;
        n.isDragging = false;
      });
      for (let i = 0; i < model.edges.length; i += 1) {
        model.edges[i].dragged = false;
      }
      renderPhysicsFrame(container, "");
    }
    resetGraphTransform(container);
  }

  function renderSelectionBar(container, selectedKey, incidentCount) {
    const bar = container.querySelector(".graph-selection-bar");
    if (!bar) return;
    const model = container._kgGraph;
    if (!selectedKey || !model || !model.nodesMap.has(selectedKey)) {
      bar.classList.add("hidden");
      bar.innerHTML = "";
      return;
    }
    const node = model.nodesMap.get(selectedKey);
    bar.innerHTML = `
      <span class="graph-sel-info"><strong>${escapeHtml(node.name)}</strong> · ${incidentCount} quan hệ trực tiếp</span>
      <span class="graph-sel-actions">
        <button type="button" class="btn-ghost graph-sel-btn" data-open-entity-key="${escapeHtml(selectedKey)}">Xem hồ sơ</button>
        <button type="button" class="btn-ghost graph-sel-btn" data-clear-selection="1">Bỏ chọn</button>
      </span>
    `;
    bar.classList.remove("hidden");
  }

  function selectGraphNode(container, entityKey) {
    const model = container && container._kgGraph;
    if (!model) return;
    const nextKey = !entityKey || model.selectedKey === entityKey ? "" : entityKey;
    model.selectedKey = nextKey;

    const searchEl = container.querySelector(".graph-search-input");
    if (searchEl && searchEl.value) searchEl.value = "";

    const nodeEls = container.querySelectorAll(".svg-node");
    const edgeEls = container.querySelectorAll(".svg-edge");
    if (!nextKey) {
      nodeEls.forEach((el) => el.classList.remove("is-dimmed", "is-matched", "is-selected", "is-neighbor"));
      edgeEls.forEach((el) => el.classList.remove("is-dimmed", "is-matched"));
      renderSelectionBar(container, "", 0);
      return;
    }

    const neighborKeys = new Set([nextKey]);
    let incidentCount = 0;
    edgeEls.forEach((el) => {
      const sk = el.dataset.srcKey || "";
      const dk = el.dataset.dstKey || "";
      const hit = sk === nextKey || dk === nextKey;
      el.classList.toggle("is-matched", hit);
      el.classList.toggle("is-dimmed", !hit);
      if (hit) {
        incidentCount += 1;
        neighborKeys.add(sk);
        neighborKeys.add(dk);
      }
    });
    nodeEls.forEach((el) => {
      const ek = el.dataset.entityKey || "";
      const isSel = ek === nextKey;
      const isNb = !isSel && neighborKeys.has(ek);
      el.classList.toggle("is-selected", isSel);
      el.classList.toggle("is-neighbor", isNb);
      el.classList.toggle("is-matched", false);
      el.classList.toggle("is-dimmed", !isSel && !isNb);
    });
    renderSelectionBar(container, nextKey, incidentCount);
  }

  function toggleGraphLabels(container, btnEl) {
    if (!container) return;
    const svg = container.querySelector("svg");
    if (!svg) return;
    const hiddenNow = svg.classList.toggle("labels-hidden");
    if (container._kgGraph) container._kgGraph.labelsVisible = !hiddenNow;
    if (btnEl) btnEl.classList.toggle("is-active", !hiddenNow);
  }

  function syncLabelToggleBtn(container) {
    if (!container) return;
    const stage = container.closest(".graph-stage");
    if (!stage) return;
    const btn = stage.querySelector('[data-zoom="labels"]');
    const svg = container.querySelector("svg");
    if (btn && svg) {
      btn.classList.toggle("is-active", !svg.classList.contains("labels-hidden"));
    }
  }

  function applyGraphTransform(container) {
    if (!container) return;
    const vp = container.querySelector(".kg-viewport");
    if (!vp) return;
    const st = getGraphView(container);
    vp.setAttribute("transform", `translate(${st.tx.toFixed(1)}, ${st.ty.toFixed(1)}) scale(${st.scale.toFixed(3)})`);
  }

  function resetGraphTransform(container) {
    if (!container) return;
    const st = getGraphView(container);
    st.scale = 1;
    st.tx = 0;
    st.ty = 0;
    applyGraphTransform(container);
  }

  function handlePointerMove(clientX, clientY) {
    if (activeNodeDrag) {
      const { container, key, startClientX, startClientY, origNodeX, origNodeY, grabOffsetX, grabOffsetY } = activeNodeDrag;
      if (!document.body.contains(container) || !container._kgGraph) {
        activeNodeDrag = null;
        document.body.classList.remove("is-dragging-node");
        return false;
      }
      const dxScreen = clientX - startClientX;
      const dyScreen = clientY - startClientY;
      if (!activeNodeDrag.moved && Math.hypot(dxScreen, dyScreen) < 4) return true;
      const model = container._kgGraph;
      const node = model.nodesMap.get(key);
      if (!activeNodeDrag.moved) {
        activeNodeDrag.moved = true;
        document.body.classList.add("is-dragging-node");
        if (activeNodeDrag.nodeEl) activeNodeDrag.nodeEl.classList.add("is-dragging-node");
        if (node) {
          node.pinned = true;
          node.isDragging = true;
        }
        model.activeDragKey = key;
      }
      if (node) {
        const pt = clientToGraphPoint(container, clientX, clientY);
        node.x = Number.isFinite(pt.x) ? pt.x - grabOffsetX : origNodeX;
        node.y = Number.isFinite(pt.y) ? pt.y - grabOffsetY : origNodeY;
        node.vx = 0;
        node.vy = 0;
        updateNodeAndConnectedEdges(container, key);
        startGraphPhysics(container, 0.55);
      }
      return true;
    }

    const container = activeDragContainer;
    if (!container || !document.body.contains(container)) {
      activeDragContainer = null;
      return false;
    }
    const st = graphViewStates.get(container);
    if (!st || !st.dragging) return false;
    const dxScreen = clientX - st.startX;
    const dyScreen = clientY - st.startY;
    if (Math.hypot(dxScreen, dyScreen) >= 4) canvasPanMoved = true;
    const { dx } = screenDeltaToSvg(container, dxScreen, dyScreen);
    const factor = dxScreen ? dx / dxScreen : 1;
    st.tx = st.origTx + dxScreen * factor;
    st.ty = st.origTy + dyScreen * factor;
    applyGraphTransform(container);
    return true;
  }

  function handlePointerUp(targetEl) {
    if (activeNodeDrag) {
      const drag = activeNodeDrag;
      activeNodeDrag = null;
      document.body.classList.remove("is-dragging-node");
      if (drag.nodeEl) drag.nodeEl.classList.remove("is-dragging-node");
      const model = drag.container && drag.container._kgGraph;
      const node = model && model.nodesMap ? model.nodesMap.get(drag.key) : null;
      if (drag.moved && model) {
        if (node) {
          node.isDragging = false;
          node.pinned = true;
        }
        model.activeDragKey = "";
        startGraphPhysics(drag.container, 0.35);
      } else if (!drag.moved && document.body.contains(drag.container)) {
        selectGraphNode(drag.container, drag.key);
      }
      return;
    }
    const container = activeDragContainer;
    const moved = canvasPanMoved;
    activeDragContainer = null;
    canvasPanMoved = false;
    if (!container) return;
    const st = graphViewStates.get(container);
    if (st) st.dragging = false;
    container.classList.remove("is-dragging");
    if (!moved && targetEl && targetEl.closest && targetEl.closest("svg") && !targetEl.closest(".svg-node")) {
      selectGraphNode(container, "");
    }
  }

  // Single global window mouse/touch listeners to prevent listener leaks on re-render
  window.addEventListener("mousemove", (ev) => {
    handlePointerMove(ev.clientX, ev.clientY);
  });
  window.addEventListener("mouseup", (ev) => {
    handlePointerUp(ev.target);
  });
  window.addEventListener(
    "touchmove",
    (ev) => {
      if (!activeNodeDrag || !ev.touches || !ev.touches.length) return;
      const t = ev.touches[0];
      if (handlePointerMove(t.clientX, t.clientY)) ev.preventDefault();
    },
    { passive: false }
  );
  window.addEventListener("touchend", (ev) => {
    if (!activeNodeDrag) return;
    handlePointerUp(ev.target);
  });
  window.addEventListener("touchcancel", () => {
    if (!activeNodeDrag) return;
    handlePointerUp(null);
  });

  function startNodeDrag(container, nodeEl, clientX, clientY) {
    const key = nodeEl.dataset.entityKey || "";
    const model = container._kgGraph;
    const node = model && key ? model.nodesMap.get(key) : null;
    if (!node) return false;
    const grabPt = clientToGraphPoint(container, clientX, clientY);
    activeNodeDrag = {
      container,
      key,
      nodeEl,
      startClientX: clientX,
      startClientY: clientY,
      origNodeX: node.x,
      origNodeY: node.y,
      grabOffsetX: Number.isFinite(grabPt.x) ? grabPt.x - node.x : 0,
      grabOffsetY: Number.isFinite(grabPt.y) ? grabPt.y - node.y : 0,
      moved: false,
    };
    return true;
  }

  function bindGraphPanZoom(container) {
    if (!container || container.dataset.panZoomBound === "1") return;
    container.dataset.panZoomBound = "1";
    container.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0) return;
      const nodeEl = ev.target.closest(".svg-node");
      if (nodeEl) {
        if (startNodeDrag(container, nodeEl, ev.clientX, ev.clientY)) ev.preventDefault();
        return;
      }
      if (ev.target.closest(".graph-search-bar") || ev.target.closest(".graph-selection-bar")) return;
      const st = getGraphView(container);
      st.dragging = true;
      canvasPanMoved = false;
      st.startX = ev.clientX;
      st.startY = ev.clientY;
      st.origTx = st.tx;
      st.origTy = st.ty;
      activeDragContainer = container;
      container.classList.add("is-dragging");
    });
    container.addEventListener(
      "touchstart",
      (ev) => {
        if (!ev.touches || ev.touches.length !== 1) return;
        const nodeEl = ev.target.closest(".svg-node");
        if (!nodeEl) return;
        const t = ev.touches[0];
        if (startNodeDrag(container, nodeEl, t.clientX, t.clientY)) ev.preventDefault();
      },
      { passive: false }
    );
    container.addEventListener("dblclick", (ev) => {
      const nodeEl = ev.target.closest(".svg-node");
      if (!nodeEl) return;
      const ek = nodeEl.dataset.entityKey || "";
      if (ek) {
        switchView("explore");
        loadEntityDetail(ek);
      }
    });
    container.addEventListener("click", (ev) => {
      const clearBtn = ev.target.closest("[data-clear-selection]");
      if (clearBtn) {
        selectGraphNode(container, "");
        return;
      }
      const openBtn = ev.target.closest("[data-open-entity-key]");
      if (openBtn) {
        const ek = openBtn.dataset.openEntityKey || "";
        if (ek) {
          switchView("explore");
          loadEntityDetail(ek);
        }
      }
    });
    container.addEventListener(
      "wheel",
      (ev) => {
        const svg = container.querySelector("svg");
        if (!svg) return;
        ev.preventDefault();
        const st = getGraphView(container);
        const zoomFactor = ev.deltaY < 0 ? 1.18 : 1 / 1.18;
        const nextScale = Math.max(0.35, Math.min(8.0, st.scale * zoomFactor));
        const ratio = nextScale / st.scale;
        const rect = svg.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0 && svg.viewBox && svg.viewBox.baseVal) {
          const vb = svg.viewBox.baseVal;
          const mx = vb.x + ((ev.clientX - rect.left) / rect.width) * vb.width;
          const my = vb.y + ((ev.clientY - rect.top) / rect.height) * vb.height;
          st.tx = mx - (mx - st.tx) * ratio;
          st.ty = my - (my - st.ty) * ratio;
        }
        st.scale = nextScale;
        applyGraphTransform(container);
      },
      { passive: false }
    );
  }

  function buildLegendHtml(usedCategories, hasFocusNode = false) {
    const order = ["author", "place", "pest", "taxon", "material", "plant"];
    const items = [];
    for (const cat of order) {
      if (!usedCategories.has(cat)) continue;
      const st = NODE_STYLES[cat];
      items.push(`<span class="legend-item"><span class="legend-dot" style="background:${st.dot}"></span>${escapeHtml(st.legend)}</span>`);
    }
    if (hasFocusNode) {
      items.unshift('<span class="legend-item"><span class="legend-focus-ring" aria-hidden="true"></span>Đối tượng chính</span>');
    }
    return items.join("");
  }

  function renderGraphSvg(container, relationships, primaryEntityKey, options = {}) {
    const legendEl = options.legendEl || null;
    const viewId = String(options.viewId || container.id || "main").replace(/[^a-zA-Z0-9_-]/g, "_");
    const arrowId = `kg-arrow-${viewId}`;
    const vpId = `kg-viewport-${viewId}`;
    if (!relationships || !relationships.length) {
      stopGraphPhysics(container);
      container._kgGraph = null;
      container.innerHTML = '<p class="panel-hint" style="padding:20px;text-align:center">Chưa có cạnh quan hệ đồ thị trực tiếp để vẽ sơ đồ.</p>';
      if (legendEl) legendEl.innerHTML = "";
      return { renderedNodes: 0, renderedEdges: 0 };
    }

    const graphMode = String(options.graphMode || "entity_focus");
    const focusKeySet = new Set((options.focusKeys || []).filter(Boolean));
    if (primaryEntityKey) focusKeySet.add(primaryEntityKey);

    const allNodesMap = new Map();
    const degreeMap = new Map();
    const mergeNodeLabels = (node, rawLabels) => {
      if (!node) return;
      const lblSet = new Set((node.labels || []).map((x) => String(x || "").trim()).filter(Boolean));
      for (const lbl of rawLabels || []) {
        const s = String(lbl || "").trim();
        if (s) lblSet.add(s);
      }
      node.labels = Array.from(lblSet);
    };
    for (const r of relationships) {
      if (!r.src_key || !r.dst_key) continue;
      if (!allNodesMap.has(r.src_key)) {
        allNodesMap.set(r.src_key, { key: r.src_key, name: r.src_name || r.src_key, labels: [] });
      }
      mergeNodeLabels(allNodesMap.get(r.src_key), r.src_labels);
      if (!allNodesMap.has(r.dst_key)) {
        allNodesMap.set(r.dst_key, { key: r.dst_key, name: r.dst_name || r.dst_key, labels: [] });
      }
      mergeNodeLabels(allNodesMap.get(r.dst_key), r.dst_labels);
      degreeMap.set(r.src_key, (degreeMap.get(r.src_key) || 0) + 1);
      degreeMap.set(r.dst_key, (degreeMap.get(r.dst_key) || 0) + 1);
    }
    for (const ent of options.entities || []) {
      if (!ent) continue;
      const ek = String(ent.entity_key || ent.key || "").trim();
      if (!ek || !allNodesMap.has(ek)) continue;
      const node = allNodesMap.get(ek);
      const entLabels = [];
      if (ent.label) entLabels.push(ent.label);
      if (ent.sub_label) entLabels.push(ent.sub_label);
      if (Array.isArray(ent.labels)) entLabels.push(...ent.labels);
      else if (ent.labels) entLabels.push(ent.labels);
      mergeNodeLabels(node, entLabels);
      const displayName = ent.ten || ent.ten_chinh || ent.name;
      if ((!node.name || node.name === node.key) && displayName) {
        node.name = displayName;
      }
    }

    const boxWidthFor = boxWidthForNode;

    const usedCategories = new Set();
    let hasFocusNode = false;

    const drawEdgeEl = (r, edgeIdx, nodesMapArg, layoutModeArg, widthArg, useCurveArg) => {
      const geom = computeEdgeGeometry(r, nodesMapArg, layoutModeArg, widthArg, useCurveArg);
      if (!geom) return "";
      const s = nodesMapArg.get(r.src_key);
      const d = nodesMapArg.get(r.dst_key);
      const relTxt = humanizeRelLabel(r.rel_type);
      const edgeTitle = `${s.name} — ${relTxt} → ${d.name}`;
      const lblW = Math.max(46, relTxt.length * 6.0 + 14);
      const strokeOpacity = useCurveArg ? "0.95" : "0.55";
      const strokeWidth = useCurveArg ? "1.5" : "1.25";
      return `
        <g class="svg-edge" data-edge-idx="${edgeIdx}" data-src-key="${escapeHtml(s.key)}" data-dst-key="${escapeHtml(d.key)}">
          <title>${escapeHtml(edgeTitle)}</title>
          <path class="svg-edge-path" d="${geom.d}" fill="none" stroke="#9aaea6" stroke-opacity="${strokeOpacity}" stroke-width="${strokeWidth}" marker-end="url(#${arrowId})" />
          <g class="svg-edge-label">
            <rect x="${(geom.mx - lblW / 2).toFixed(1)}" y="${(geom.my - 9.5).toFixed(1)}" width="${lblW.toFixed(1)}" height="19" rx="9.5"
                  fill="#ffffff" stroke="#d5e0da" stroke-width="1" />
            <text x="${geom.mx.toFixed(1)}" y="${(geom.my + 3.5).toFixed(1)}" font-size="10.2" fill="#475569" text-anchor="middle">${escapeHtml(relTxt)}</text>
          </g>
        </g>
      `;
    };

    const drawSvgFrame = (width, height, edgesSvg, nodesSvg, hint = "", nodeCount = 0, labelsVisible = true, graphModel = null) => {
      const searchBarHtml =
        nodeCount > 10
          ? `<div class="graph-search-bar"><input type="search" class="graph-search-input" placeholder="Tìm / tô sáng nút trên sơ đồ (${nodeCount} nút)..." aria-label="Tìm nút trên sơ đồ"></div>`
          : "";
      const svgCls = labelsVisible ? "" : ' class="labels-hidden"';
      const inner = `
        ${searchBarHtml}
        <div class="graph-selection-bar hidden" aria-live="polite"></div>
        <svg${svgCls} viewBox="0 0 ${width} ${height}" width="100%" height="${Math.min(540, Math.max(410, height))}" role="img" aria-label="Sơ đồ quan hệ đồ thị tri thức">
          <defs>
            <marker id="${arrowId}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#8fa19a" />
            </marker>
          </defs>
          <g id="${vpId}" class="kg-viewport">${edgesSvg}${nodesSvg}</g>
        </svg>
        ${hint ? `<p class="graph-meta-bar">${escapeHtml(hint)}</p>` : ""}
      `;
      stopGraphPhysics(container);
      container.innerHTML = inner;
      container._kgGraph = initGraphPhysicsModel(container, graphModel);
      bindGraphPanZoom(container);
      resetGraphTransform(container);
      syncLabelToggleBtn(container);
      if (nodeCount > 10) {
        const searchEl = container.querySelector(".graph-search-input");
        if (searchEl) {
          searchEl.addEventListener("input", () => {
            const qRaw = String(searchEl.value || "").trim().toLowerCase();
            const qNorm = normGraphSearch(searchEl.value);
            if (container._kgGraph) container._kgGraph.selectedKey = "";
            renderSelectionBar(container, "", 0);
            const nodeEls = container.querySelectorAll(".svg-node");
            const edgeEls = container.querySelectorAll(".svg-edge");
            if (!qRaw) {
              nodeEls.forEach((el) => el.classList.remove("is-dimmed", "is-matched", "is-selected", "is-neighbor"));
              edgeEls.forEach((el) => el.classList.remove("is-dimmed", "is-matched"));
              return;
            }
            const matchedKeys = new Set();
            nodeEls.forEach((el) => {
              const titleRaw = (el.querySelector("title")?.textContent || "").toLowerCase();
              const titleNorm = normGraphSearch(titleRaw);
              const ek = el.dataset.entityKey || "";
              const ekRaw = ek.toLowerCase();
              const ekNorm = normGraphSearch(ek);
              const hit =
                titleRaw.includes(qRaw) ||
                ekRaw.includes(qRaw) ||
                (qNorm && (titleNorm.includes(qNorm) || ekNorm.includes(qNorm)));
              if (hit) matchedKeys.add(ek);
            });
            const neighborKeys = new Set();
            let incidentCount = 0;
            edgeEls.forEach((el) => {
              const sk = el.dataset.srcKey || "";
              const dk = el.dataset.dstKey || "";
              const hit = matchedKeys.has(sk) || matchedKeys.has(dk);
              el.classList.toggle("is-matched", hit);
              el.classList.toggle("is-dimmed", !hit);
              if (hit) {
                incidentCount += 1;
                neighborKeys.add(sk);
                neighborKeys.add(dk);
              }
            });
            nodeEls.forEach((el) => {
              const ek = el.dataset.entityKey || "";
              const isMatch = matchedKeys.has(ek);
              const isNb = !isMatch && neighborKeys.has(ek);
              el.classList.toggle("is-matched", isMatch);
              el.classList.toggle("is-neighbor", isNb);
              el.classList.toggle("is-selected", false);
              el.classList.toggle("is-dimmed", !isMatch && !isNb);
            });
            if (matchedKeys.size === 1) {
              const onlyKey = Array.from(matchedKeys)[0];
              if (container._kgGraph) container._kgGraph.selectedKey = onlyKey;
              renderSelectionBar(container, onlyKey, incidentCount);
            }
          });
        }
      }
      if (legendEl) legendEl.innerHTML = buildLegendHtml(usedCategories, hasFocusNode);
    };

    const drawNodeRect = (n, isCenter) => {
      const cat = nodeCategoryFor(n.labels, n.key);
      usedCategories.add(cat);
      if (isCenter) hasFocusNode = true;
      const st = NODE_STYLES[cat];
      const label = n.name.length > 22 ? `${n.name.slice(0, 20)}…` : n.name;
      const w = boxWidthFor(n.name, isCenter);
      const h = isCenter ? 38 : 34;
      const rx = isCenter ? 19 : 9;
      const nodeCls = isCenter ? "svg-node is-focus-node" : "svg-node";
      return `
        <g class="${nodeCls}" data-entity-key="${escapeHtml(n.key)}">
          <title>${escapeHtml(n.name)}</title>
          <rect x="${(n.x - w / 2).toFixed(1)}" y="${(n.y - h / 2).toFixed(1)}" width="${w.toFixed(1)}" height="${h}" rx="${rx}"
                fill="${st.fill}" stroke="${st.stroke}" stroke-width="${isCenter ? 2.6 : 1.5}" />
          <text x="${n.x.toFixed(1)}" y="${(n.y + 4.5).toFixed(1)}" font-size="${isCenter ? 13 : 12}" font-weight="${isCenter ? 700 : 600}"
                fill="${st.text}" text-anchor="middle">${escapeHtml(label)}</text>
        </g>
      `;
    };

    // Comparison / multi-entity / global analytical bipartite layout (zero truncation)
    if (graphMode === "analytical_ranking" || graphMode === "comparison") {
      const edges = relationships.filter((r) => r.src_key && r.dst_key && r.src_key !== r.dst_key);
      if (!edges.length) {
        stopGraphPhysics(container);
        container.innerHTML = '<p class="panel-hint" style="padding:20px;text-align:center">Chưa có cạnh quan hệ đồ thị trực tiếp.</p>';
        if (legendEl) legendEl.innerHTML = "";
        return { renderedNodes: 0, renderedEdges: 0 };
      }
      const leftMap = new Map();
      const rightMap = new Map();
      for (const r of edges) {
        if (!leftMap.has(r.src_key)) leftMap.set(r.src_key, { ...allNodesMap.get(r.src_key), isFocus: focusKeySet.has(r.src_key) });
        if (!rightMap.has(r.dst_key)) rightMap.set(r.dst_key, { ...allNodesMap.get(r.dst_key), isFocus: focusKeySet.has(r.dst_key) });
      }
      const leftNodes = Array.from(leftMap.values());
      const rightNodes = Array.from(rightMap.values()).filter((n) => !leftMap.has(n.key));
      const maxRows = Math.max(leftNodes.length, rightNodes.length, 1);

      // Large bipartite/global graphs (>18 rows) switch to clustered multi-ring radial layout
      // so the SVG stays roughly square (1:1) instead of collapsing into a thin vertical line.
      if (maxRows > 18) {
        const adjCount = new Map();
        const outBySrc = new Map();
        for (const r of edges) {
          adjCount.set(r.src_key, (adjCount.get(r.src_key) || 0) + 1);
          adjCount.set(r.dst_key, (adjCount.get(r.dst_key) || 0) + 1);
          if (!outBySrc.has(r.src_key)) outBySrc.set(r.src_key, []);
          outBySrc.get(r.src_key).push(r.dst_key);
        }
        const hubNodes = [...leftNodes].sort((a, b) => (adjCount.get(b.key) || 0) - (adjCount.get(a.key) || 0));
        const hubLimit = Math.min(hubNodes.length, 16);
        const hubs = hubNodes.slice(0, hubLimit);
        const extraNodes = [...hubNodes.slice(hubLimit), ...rightNodes];
        const placed = new Map();

        const innerR = hubs.length <= 6 ? 190 : Math.max(250, (hubs.length * 165) / (2 * Math.PI));
        hubs.forEach((h, i) => {
          const ang = (2 * Math.PI * i) / Math.max(hubs.length, 1) - Math.PI / 2;
          h.ang = ang;
          h.x = Math.cos(ang) * innerR;
          h.y = Math.sin(ang) * innerR;
          placed.set(h.key, h);
        });

        // Group outer nodes around their primary hub angle so edges radiate cleanly
        const hubAngMap = new Map(hubs.map((h) => [h.key, h.ang]));
        const outerWithAng = extraNodes.map((n, idx) => {
          let ang = (2 * Math.PI * idx) / Math.max(extraNodes.length, 1) - Math.PI / 2;
          for (const r of edges) {
            if (r.dst_key === n.key && hubAngMap.has(r.src_key)) {
              ang = hubAngMap.get(r.src_key);
              break;
            }
            if (r.src_key === n.key && hubAngMap.has(r.dst_key)) {
              ang = hubAngMap.get(r.dst_key);
              break;
            }
          }
          return { node: n, ang };
        });
        outerWithAng.sort((a, b) => a.ang - b.ang);

        let curIdx = 0;
        let ring = 0;
        let maxR = innerR;
        while (curIdx < outerWithAng.length) {
          const rad = innerR + 170 + ring * 138;
          const cap = Math.max(12, Math.floor((2 * Math.PI * rad) / 172));
          const slice = outerWithAng.slice(curIdx, curIdx + cap);
          slice.forEach((item, j) => {
            const theta = (2 * Math.PI * j) / Math.max(slice.length, 1) - Math.PI / 2;
            item.node.x = Math.cos(theta) * rad;
            item.node.y = Math.sin(theta) * rad;
            placed.set(item.node.key, item.node);
          });
          curIdx += slice.length;
          maxR = rad;
          ring += 1;
        }

        const size = Math.ceil((maxR + 140) * 2);
        const cx = size / 2;
        const cy = size / 2;
        placed.forEach((n) => {
          n.x += cx;
          n.y += cy;
        });

        const showInlineEdgeLabels = edges.length <= 45;
        const edgeModels = edges.map((r) => ({ ...r, dragged: false }));
        const edgesSvg = edgeModels
          .map((r, idx) => drawEdgeEl(r, idx, placed, "radial_large", size, showInlineEdgeLabels))
          .join("");
        const nodesSvg = Array.from(placed.values()).map((n) => drawNodeRect(n, n.isFocus)).join("");
        const totalNodes = placed.size;
        const hintTxt = `Hiển thị đủ ${totalNodes} thực thể · ${edges.length} quan hệ — kéo nút để di chuyển · nhấp nút để lọc quan hệ trực tiếp · nhấp đúp để xem hồ sơ`;
        drawSvgFrame(size, size, edgesSvg, nodesSvg, hintTxt, totalNodes, showInlineEdgeLabels, {
          nodesMap: placed,
          edges: edgeModels,
          selectedKey: "",
          labelsVisible: showInlineEdgeLabels,
          width: size,
          height: size,
          layoutMode: "radial_large",
          useCurve: showInlineEdgeLabels,
          arrowId,
        });
        return { renderedNodes: totalNodes, renderedEdges: edges.length };
      }

      const rowGap = 54;
      const width = 620;
      const height = Math.max(360, maxRows * rowGap + 74);
      const cy = height / 2;
      const posMap = new Map();
      const placeCol = (col, x) => {
        const span = (col.length - 1) * rowGap;
        col.forEach((n, idx) => {
          n.x = x;
          n.y = cy - span / 2 + idx * rowGap;
          posMap.set(n.key, n);
        });
      };
      placeCol(leftNodes, 125);
      placeCol(rightNodes, width - 125);

      const showInlineEdgeLabels = edges.length <= 45;
      const edgeModels = edges.map((r) => ({ ...r, dragged: false }));
      const edgesSvg = edgeModels
        .map((r, idx) => drawEdgeEl(r, idx, posMap, "bipartite", width, showInlineEdgeLabels))
        .join("");
      const nodesSvg = [...leftNodes, ...rightNodes].map((n) => drawNodeRect(n, n.isFocus)).join("");
      const totalNodes = new Set([...leftNodes, ...rightNodes].map((n) => n.key)).size;
      const hintTxt = `Hiển thị đủ ${totalNodes} thực thể · ${edges.length} quan hệ — kéo nút để di chuyển · nhấp nút để lọc quan hệ trực tiếp · nhấp đúp để xem hồ sơ`;
      drawSvgFrame(width, height, edgesSvg, nodesSvg, hintTxt, totalNodes, showInlineEdgeLabels, {
        nodesMap: posMap,
        edges: edgeModels,
        selectedKey: "",
        labelsVisible: showInlineEdgeLabels,
        width,
        height,
        layoutMode: "bipartite",
        useCurve: showInlineEdgeLabels,
        arrowId,
      });
      return { renderedNodes: totalNodes, renderedEdges: edges.length };
    }

    // Multi-hop entity_focus layout: preserve 100% of edges (1-hop, 2-hop, cross-edges)
    let centerKey = "";
    if (primaryEntityKey && allNodesMap.has(primaryEntityKey)) {
      centerKey = primaryEntityKey;
    } else if (!primaryEntityKey || options.allowFallbackCenter === true) {
      let bestDeg = -1;
      for (const [k, deg] of degreeMap.entries()) {
        if (deg > bestDeg) {
          bestDeg = deg;
          centerKey = k;
        }
      }
    }
    if (!centerKey) {
      stopGraphPhysics(container);
      container.innerHTML = '<p class="panel-hint" style="padding:20px;text-align:center">Thực thể này chưa có cạnh quan hệ trực tiếp (xem tab Dữ liệu trích xuất).</p>';
      if (legendEl) legendEl.innerHTML = "";
      return { renderedNodes: 0, renderedEdges: 0 };
    }

    const allEdges = relationships.filter((r) => r.src_key && r.dst_key && r.src_key !== r.dst_key);
    if (!allEdges.length) {
      stopGraphPhysics(container);
      container.innerHTML = '<p class="panel-hint" style="padding:20px;text-align:center">Thực thể này chưa có cạnh quan hệ trực tiếp (xem tab Dữ liệu trích xuất).</p>';
      if (legendEl) legendEl.innerHTML = "";
      return { renderedNodes: 0, renderedEdges: 0 };
    }

    const nodesMap = new Map();
    nodesMap.set(centerKey, { ...allNodesMap.get(centerKey), isCenter: true });
    const adj = new Map();
    const addAdj = (u, v) => {
      if (!adj.has(u)) adj.set(u, new Set());
      adj.get(u).add(v);
    };
    for (const r of allEdges) {
      if (!nodesMap.has(r.src_key)) nodesMap.set(r.src_key, { ...allNodesMap.get(r.src_key), isCenter: false });
      if (!nodesMap.has(r.dst_key)) nodesMap.set(r.dst_key, { ...allNodesMap.get(r.dst_key), isCenter: false });
      addAdj(r.src_key, r.dst_key);
      addAdj(r.dst_key, r.src_key);
    }

    // BFS hop distance from centerKey (disconnected nodes placed on outermost ring)
    const hopMap = new Map([[centerKey, 0]]);
    const queue = [centerKey];
    let maxReachableHop = 0;
    while (queue.length) {
      const cur = queue.shift();
      const d = hopMap.get(cur);
      for (const nxt of adj.get(cur) || []) {
        if (!hopMap.has(nxt)) {
          hopMap.set(nxt, d + 1);
          if (d + 1 > maxReachableHop) maxReachableHop = d + 1;
          queue.push(nxt);
        }
      }
    }
    const disconnectedHop = maxReachableHop + 1;
    const hopBuckets = new Map();
    for (const n of nodesMap.values()) {
      if (n.isCenter) continue;
      const h = hopMap.has(n.key) ? hopMap.get(n.key) : disconnectedHop;
      if (!hopBuckets.has(h)) hopBuckets.set(h, []);
      hopBuckets.get(h).push(n);
    }
    const sortedHops = Array.from(hopBuckets.keys()).sort((a, b) => a - b);
    const totalNeighbors = nodesMap.size - 1;
    let width = 620;
    let height = 410;
    let cx = width / 2;
    let cy = height / 2;

    if (totalNeighbors <= 8 && maxReachableHop <= 1 && sortedHops.length <= 1) {
      const neighbors = sortedHops.length ? hopBuckets.get(sortedHops[0]) : [];
      nodesMap.get(centerKey).x = cx;
      nodesMap.get(centerKey).y = cy;
      const rx = neighbors.length <= 5 ? 215 : 225;
      const ry = neighbors.length <= 5 ? 142 : 154;
      const startAngle = -Math.PI * 0.78;
      neighbors.forEach((n, idx) => {
        const ang = neighbors.length === 1 ? 0 : startAngle + (idx * 2 * Math.PI) / neighbors.length;
        n.x = cx + Math.cos(ang) * rx;
        n.y = cy + Math.sin(ang) * ry;
      });
    } else {
      // Multi-ring hop-grouped concentric radial layout so 1-hop, 2-hop, and cross-edges stay readable
      const ringPlacements = [];
      let ringIdx = 0;
      let maxR = 215;
      for (const h of sortedHops) {
        const bucket = hopBuckets.get(h) || [];
        let cursor = 0;
        while (cursor < bucket.length) {
          const radius = 215 + ringIdx * 148;
          const cap = Math.max(8, Math.floor((2 * Math.PI * radius) / 182));
          const slice = bucket.slice(cursor, cursor + cap);
          ringPlacements.push({ radius, slice, ringIdx, hop: h });
          cursor += slice.length;
          maxR = radius;
          ringIdx += 1;
        }
      }
      width = Math.max(620, Math.ceil((maxR + 135) * 2));
      height = Math.max(410, Math.ceil((maxR + 95) * 2));
      cx = width / 2;
      cy = height / 2;
      nodesMap.get(centerKey).x = cx;
      nodesMap.get(centerKey).y = cy;

      for (const ring of ringPlacements) {
        const count = ring.slice.length;
        const stagger = ring.ringIdx % 2 === 1 ? Math.PI / count : 0;
        const baseStart = -Math.PI / 2 + stagger;
        ring.slice.forEach((n, idx) => {
          const ang = baseStart + (idx * 2 * Math.PI) / count;
          n.x = cx + Math.cos(ang) * ring.radius;
          n.y = cy + Math.sin(ang) * ring.radius;
        });
      }
    }

    const showInlineEdgeLabels = allEdges.length <= 45;
    const relCounts = new Map();
    const edgeModels = allEdges.map((r) => ({ ...r, dragged: false }));
    for (const r of edgeModels) {
      const relTxt = humanizeRelLabel(r.rel_type);
      relCounts.set(relTxt, (relCounts.get(relTxt) || 0) + 1);
    }
    const edgesSvg = edgeModels
      .map((r, idx) => drawEdgeEl(r, idx, nodesMap, "entity_focus", width, showInlineEdgeLabels))
      .join("");

    const nodesSvg = Array.from(nodesMap.values()).map((n) => drawNodeRect(n, n.isCenter)).join("");
    let hintTxt = `Hiển thị đủ ${nodesMap.size} thực thể · ${allEdges.length} quan hệ`;
    if (maxReachableHop >= 2) hintTxt += ` (${maxReachableHop} tầng)`;
    if (!showInlineEdgeLabels) {
      const relSummary = Array.from(relCounts.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4)
        .map(([lbl, cnt]) => `${lbl}: ${cnt}`)
        .join(", ");
      hintTxt += ` (${relSummary}) — bấm Aa hiện tất cả nhãn`;
    }
    hintTxt += " · kéo nút để di chuyển · nhấp nút để lọc quan hệ trực tiếp · nhấp đúp xem hồ sơ";
    drawSvgFrame(width, height, edgesSvg, nodesSvg, hintTxt, nodesMap.size, showInlineEdgeLabels, {
      nodesMap,
      edges: edgeModels,
      selectedKey: "",
      labelsVisible: showInlineEdgeLabels,
      width,
      height,
      layoutMode: "entity_focus",
      useCurve: showInlineEdgeLabels,
      arrowId,
    });
    return { renderedNodes: nodesMap.size, renderedEdges: allEdges.length };
  }

  // DOM refs
  const healthPill = document.getElementById("health-pill");
  const healthText = document.getElementById("health-text");
  const askForm = document.getElementById("ask-form");
  const queryInput = document.getElementById("query-input");
  const askSubmit = document.getElementById("ask-submit");
  const useAiToggle = document.getElementById("use-ai-toggle");
  const aiToggleLabel = document.getElementById("ai-toggle-label");
  const askModeHint = document.getElementById("ask-mode-hint");
  const suggestionsList = document.getElementById("suggestions-list");
  const qaStatus = document.getElementById("qa-status");
  const qaResults = document.getElementById("qa-results");
  const answerModeBadge = document.getElementById("answer-mode-badge");
  const answerEntities = document.getElementById("answer-entities");
  const answerBody = document.getElementById("answer-body");
  const excerptsCount = document.getElementById("excerpts-count");
  const excerptsList = document.getElementById("excerpts-list");
  const qaGraphCanvas = document.getElementById("qa-graph-canvas");
  const qaGraphLegend = document.getElementById("qa-graph-legend");
  const qaFactsList = document.getElementById("qa-facts-list");
  const exploreForm = document.getElementById("explore-form");
  const exploreInput = document.getElementById("explore-input");
  const exploreResults = document.getElementById("explore-results");
  const exploreDetail = document.getElementById("explore-detail");
  const passageModal = document.getElementById("passage-modal");
  const modalBackdrop = document.getElementById("modal-backdrop");
  const modalClose = document.getElementById("modal-close");
  const modalTitle = document.getElementById("modal-title");
  const modalSubtitle = document.getElementById("modal-subtitle");
  const modalBody = document.getElementById("modal-body");

  const AI_PREF_KEY = "wikicrop_use_local_ai";
  let serverAiAvailable = true;
  let isAskingInFlight = false;
  let currentExcerpts = [];
  let currentWikiLinks = [];
  let wikiLinksExpanded = false;
  let visibleExcerptCount = 0;
  let activeJobId = null;
  let activePollTimer = null;
  let activeTickTimer = null;
  let activeJobStartMs = 0;
  let activeRunToken = 0;
  let lastProgressRenderKey = "";
  let lastRenderedPanelSig = "";
  let renderedBlockKeys = [];
  const origAskBtnText = askSubmit ? askSubmit.textContent : "Hỏi & Truy vết nguồn";

  function clearJobTimers() {
    if (activePollTimer !== null) {
      window.clearTimeout(activePollTimer);
      activePollTimer = null;
    }
    if (activeTickTimer !== null) {
      window.clearInterval(activeTickTimer);
      activeTickTimer = null;
    }
  }

  function finishAskUiState() {
    clearJobTimers();
    activeJobId = null;
    isAskingInFlight = false;
    syncAiToggleUi(serverAiAvailable);
    askSubmit.disabled = false;
    askSubmit.textContent = origAskBtnText;
    qaResults.style.opacity = "1";
  }

  function cancelActiveJob({ silent = false } = {}) {
    const jobIdToCancel = activeJobId;
    activeRunToken += 1;
    finishAskUiState();
    qaResults.classList.add("hidden");
    if (jobIdToCancel) {
      fetch(`/api/ask/cancel/${encodeURIComponent(jobIdToCancel)}`, { method: "POST" }).catch(() => {});
    }
    if (!silent) {
      qaStatus.className = "status-banner";
      qaStatus.textContent = "Đã hủy truy vấn.";
      qaStatus.classList.remove("hidden");
    }
  }

  if (qaStatus) {
    qaStatus.addEventListener("click", (ev) => {
      if (ev.target.closest("#qa-cancel-btn")) {
        cancelActiveJob({ silent: false });
      }
    });
  }

  function formatElapsedSec(ms) {
    const s = Math.max(0, Math.floor((ms || 0) / 1000));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${m}p ${String(rem).padStart(2, "0")}s`;
  }

  function buildNormNotice(data, query) {
    const cleanCmp = (s) => String(s || "").trim().toLowerCase().replace(/[?!.,;]+$/g, "").replace(/\s+/g, " ");
    return data && data.normalized_query && cleanCmp(data.normalized_query) !== cleanCmp(query)
      ? `<p class="panel-hint" style="margin:0 0 8px">Câu hỏi chuẩn hóa: <em>${escapeHtml(data.normalized_query)}</em></p>`
      : "";
  }

  function renderProgressBanner(snapshot, elapsedMs) {
    if (!qaStatus) return;
    const steps = Array.isArray(snapshot && snapshot.steps) ? snapshot.steps : [];
    const status = String((snapshot && snapshot.status) || "").toLowerCase();
    const defaultLabel = status === "queued" ? "Đang chờ xử lý truy vấn..." : "Đang xử lý truy vấn...";
    const label = String((snapshot && snapshot.stage_label) || defaultLabel);
    const renderKey = `${label}|${steps.map((s) => `${s.id}:${s.status}`).join(",")}`;
    qaStatus.className = "status-banner progress-banner";
    qaStatus.classList.remove("hidden");
    const elapsedText = formatElapsedSec(elapsedMs);
    const existingTimerEl = document.getElementById("qa-elapsed-val");
    if (existingTimerEl && renderKey === lastProgressRenderKey) {
      existingTimerEl.textContent = elapsedText;
      return;
    }
    lastProgressRenderKey = renderKey;
    const stepsHtml = steps.length
      ? `<div class="progress-steps">${steps
          .map((st, idx) => {
            const stStatus = st.status === "done" || st.status === "active" ? st.status : "pending";
            const mark =
              stStatus === "done"
                ? "✓"
                : stStatus === "active"
                  ? '<span class="step-spinner" aria-hidden="true"></span>'
                  : String(idx + 1);
            return `<span class="progress-step is-${stStatus}"><span class="progress-step-icon">${mark}</span><span>${escapeHtml(st.label || st.id)}</span></span>`;
          })
          .join("")}</div>`
      : "";
    qaStatus.innerHTML = `
      <div class="progress-head">
        <div class="progress-main">
          <span class="progress-dot" aria-hidden="true"></span>
          <span class="progress-label">${escapeHtml(label)}</span>
        </div>
        <div class="progress-actions">
          <span class="progress-timer">Đã chạy <strong id="qa-elapsed-val">${elapsedText}</strong></span>
          <button type="button" id="qa-cancel-btn" class="progress-cancel-btn">Hủy</button>
        </div>
      </div>
      ${stepsHtml}
    `;
  }

  function renderInitialSkeletons() {
    qaResults.classList.remove("hidden");
    qaResults.style.opacity = "1";
    answerModeBadge.textContent = "";
    answerModeBadge.classList.add("hidden");
    answerEntities.innerHTML =
      '<span class="skeleton-pill w-28"></span><span class="skeleton-pill w-20"></span><span class="skeleton-pill w-24"></span>';
    answerBody.innerHTML = `
      <div class="block-skeleton is-polishing">
        <div class="block-skeleton-tag">Đang phân tích &amp; truy vấn đồ thị tri thức...</div>
        <div class="skeleton-line w-92"></div>
        <div class="skeleton-line w-78"></div>
        <div class="skeleton-line w-60"></div>
      </div>
      <div class="block-skeleton">
        <div class="skeleton-line w-85"></div>
        <div class="skeleton-line w-68"></div>
      </div>
      <div class="block-skeleton">
        <div class="skeleton-line w-78"></div>
        <div class="skeleton-line w-52"></div>
      </div>
    `;
    excerptsCount.textContent = "Đang đối chiếu...";
    excerptsList.innerHTML = `
      <div class="skeleton-card"><div class="skeleton-line w-45"></div><div class="skeleton-line w-92"></div><div class="skeleton-line w-78"></div></div>
      <div class="skeleton-card"><div class="skeleton-line w-38"></div><div class="skeleton-line w-85"></div><div class="skeleton-line w-60"></div></div>
    `;
    qaGraphLegend.innerHTML = "";
    qaGraphCanvas.innerHTML = `
      <div class="graph-skeleton" aria-label="Đang dựng sơ đồ quan hệ">
        <div class="graph-skeleton-nodes">
          <span class="graph-sk-node lg"></span>
          <span class="graph-sk-node"></span>
          <span class="graph-sk-node"></span>
          <span class="graph-sk-node sm"></span>
        </div>
        <span class="graph-skeleton-label">Đang dựng sơ đồ quan hệ...</span>
      </div>
    `;
    qaFactsList.innerHTML = `
      <div class="skeleton-card"><div class="skeleton-line w-78"></div></div>
      <div class="skeleton-card"><div class="skeleton-line w-68"></div></div>
      <div class="skeleton-card"><div class="skeleton-line w-52"></div></div>
    `;
  }

  function computePanelSignature(data) {
    if (!data || typeof data !== "object") return "";
    const entityKeys = (data.entities || [])
      .map((e) => String((e && e.entity_key) || "").trim())
      .filter(Boolean)
      .join(",");
    const relCount = Array.isArray(data.relationships) ? data.relationships.length : 0;
    const factCount = Array.isArray(data.facts) ? data.facts.length : 0;
    const excerptCount = Array.isArray(data.source_excerpts) ? data.source_excerpts.length : 0;
    const primaryKey = String(data.primary_entity_key || "").trim();
    return `${primaryKey}|${entityKeys}|r:${relCount}|f:${factCount}|e:${excerptCount}`;
  }

  function renderSharedPanels(data) {
    const distinctPages = new Set(
      (data.source_excerpts || [])
        .map((ex) => String((ex && (ex.page_title || ex.trang_nguon)) || "").trim().toLowerCase())
        .filter(Boolean)
    );
    const srcCount = distinctPages.size || (data.source_excerpts || []).length;
    if (srcCount > 0) {
      answerModeBadge.textContent = `${srcCount} nguồn`;
      answerModeBadge.classList.remove("hidden");
    } else {
      answerModeBadge.textContent = "";
      answerModeBadge.classList.add("hidden");
    }

    const entList = data.entities || [];
    lastRenderedPanelSig = computePanelSignature(data);
    const extLabel = entList.length <= 8 ? "Mở trang web" : "Trang web";
    answerEntities.innerHTML = entList
      .map((e) => {
        const nm = e.ten || e.entity_key;
        const ek = e.entity_key || "";
        const wUrl = safeExternalHttpUrl(e.wiki_url || "");
        if (wUrl) {
          const wTip =
            e.wiki_is_parent_page && e.wiki_page_title
              ? `Mở trang «${e.wiki_page_title}» trên wikicrop.lab.io.vn (chứa thông tin về «${nm}») — tab mới`
              : `Chuyển sang trang web wikicrop.lab.io.vn để đọc bài «${nm}» (tab mới)`;
          return `<span class="chip-group"><button type="button" class="chip chip-clickable" data-entity-key="${escapeHtml(ek)}" title="Xem hồ sơ &amp; sơ đồ quan hệ của «${escapeHtml(nm)}»"><span class="chip-icon" aria-hidden="true">◎</span>${escapeHtml(nm)}</button><a class="chip-ext-link" href="${escapeHtml(wUrl)}" target="_blank" rel="noopener noreferrer" title="${escapeHtml(wTip)}">${WEB_LINK_ICON_SVG} ${extLabel} <span aria-hidden="true">↗</span></a></span>`;
        }
        return `<button type="button" class="chip chip-clickable" data-entity-key="${escapeHtml(ek)}" title="Xem hồ sơ &amp; sơ đồ quan hệ của «${escapeHtml(nm)}»">${escapeHtml(nm)}</button>`;
      })
      .join("");

    currentWikiLinks = data.wiki_links || [];
    wikiLinksExpanded = false;

    currentExcerpts = data.source_excerpts || [];
    visibleExcerptCount = Math.min(currentExcerpts.length, 6);
    renderVisibleExcerpts();

    const rels = data.relationships || [];
    const primaryKey = data.primary_entity_key || (data.entities && data.entities[0] && data.entities[0].entity_key) || "";
    const focusKeys = Array.isArray(data.focus_keys) && data.focus_keys.length
      ? data.focus_keys
      : (data.graph_mode === "comparison"
        ? (data.entities || []).filter((e) => e.exact_match || e.entity_key === primaryKey)
        : (data.entities || []).slice(0, 1)
      )
        .map((e) => e.entity_key)
        .filter(Boolean);
    const graphStats = renderGraphSvg(qaGraphCanvas, rels, primaryKey, {
      graphMode: data.graph_mode || "entity_focus",
      focusKeys,
      entities: entList,
      legendEl: qaGraphLegend,
      viewId: "qa",
    }) || { renderedNodes: 0, renderedEdges: 0 };

    const allFacts = data.facts || [];
    const activeEntityKeys = new Set(
      entList
        .map((e) => String((e && e.entity_key) || "").trim())
        .filter(Boolean)
    );
    if (primaryKey) activeEntityKeys.add(String(primaryKey).trim());
    for (const r of rels) {
      if (r && r.src_key) activeEntityKeys.add(String(r.src_key).trim());
      if (r && r.dst_key) activeEntityKeys.add(String(r.dst_key).trim());
    }
    const activeEntityNorms = new Set(
      entList
        .map((e) => String((e && (e.ten || e.ten_chinh)) || "").trim().toLowerCase())
        .filter(Boolean)
    );
    for (const r of rels) {
      if (r && r.src_name) activeEntityNorms.add(String(r.src_name).trim().toLowerCase());
      if (r && r.dst_name) activeEntityNorms.add(String(r.dst_name).trim().toLowerCase());
    }
    const facts =
      data.graph_mode === "entity_focus" && primaryKey && (activeEntityKeys.size || activeEntityNorms.size)
        ? allFacts.filter((f) => {
            if (!f) return false;
            const sk = String(f.subject_key || "").trim();
            if (sk) return activeEntityKeys.has(sk);
            const sn = String(f.subject_name || "").trim().toLowerCase();
            return Boolean(sn) && activeEntityNorms.has(sn);
          })
        : allFacts;
    const graphTabBtn = document.querySelector('.subtab[data-subtab="graph"]');
    const factsTabBtn = document.querySelector('.subtab[data-subtab="facts"]');
    if (graphTabBtn) {
      graphTabBtn.textContent = graphStats.renderedEdges
        ? `Sơ đồ quan hệ (${graphStats.renderedNodes} nút · ${graphStats.renderedEdges} cạnh)`
        : "Sơ đồ quan hệ";
    }
    if (factsTabBtn) {
      factsTabBtn.textContent = facts.length
        ? `Dữ liệu trích xuất (${facts.length})`
        : "Dữ liệu trích xuất";
    }
    qaFactsList.innerHTML = facts.length
      ? facts.map((f) => `<div class="fact-row">${escapeHtml(f.formatted || f.fact_id)}</div>`).join("")
      : '<p class="panel-hint">Không có dữ liệu trích xuất trực tiếp trong kết quả này.</p>';

    const autoSubtab = graphStats.renderedEdges ? "graph" : facts.length ? "facts" : "graph";
    document.querySelectorAll(".subtab").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.subtab === autoSubtab);
    });
    document.querySelectorAll(".subtab-body").forEach((p) => {
      p.classList.toggle("is-active", p.id === `subtab-${autoSubtab}`);
    });
  }

  function renderBlockSlotHtml(block, idx, excerpts, citations, editableTotal, editableOrdinal, paragraphCitations = []) {
    const status = String((block && block.status) || "pending");
    const txt = String((block && block.text) || "").trim();
    if ((status === "locked" || status === "done") && txt) {
      return `<p class="answer-para is-revealed">${renderParagraphWithCites(txt, idx, excerpts || [], citations || [], paragraphCitations || [])}</p>`;
    }
    const isPolishing = status === "polishing";
    const tagText = isPolishing
      ? `AI đang biên tập khối ${editableOrdinal}/${editableTotal}...`
      : "Đang chờ AI biên tập...";
    return `
      <div class="block-skeleton${isPolishing ? " is-polishing" : ""}">
        <div class="block-skeleton-tag">${escapeHtml(tagText)}</div>
        <div class="skeleton-line w-92"></div>
        <div class="skeleton-line w-78"></div>
        <div class="skeleton-line w-60"></div>
      </div>
    `;
  }

  function renderPartialPhase1(partial, blocks, query) {
    renderSharedPanels(partial);
    const wikiLinksSlotHtml = currentWikiLinks.length
      ? `<div id="answer-wiki-links-slot">${renderWikiLinksSection(currentWikiLinks, false)}</div>`
      : "";
    const specsHtml = renderSpecsSection(partial.key_specs || []);
    const normNotice = buildNormNotice(partial, query);
    const blkList = Array.isArray(blocks) ? blocks : [];
    const editableTotal = blkList.filter((b) => !b.locked).length;
    let editableOrd = 0;
    renderedBlockKeys = [];
    const slotsHtml = blkList
      .map((blk, idx) => {
        if (!blk.locked) editableOrd += 1;
        const inner = renderBlockSlotHtml(
          blk,
          idx,
          partial.source_excerpts || [],
          partial.citations || [],
          editableTotal,
          editableOrd,
          partial.paragraph_citations || []
        );
        renderedBlockKeys[idx] = `${blk.status}|${blk.text || ""}`;
        return `<div class="answer-block-slot" data-block-idx="${idx}">${inner}</div>`;
      })
      .join("");
    answerBody.innerHTML = `${normNotice}<div id="answer-blocks-live">${slotsHtml}</div>${specsHtml}${wikiLinksSlotHtml}`;
  }

  function updateProgressiveBlocks(blocks, partial) {
    const container = document.getElementById("answer-blocks-live");
    if (!container || !Array.isArray(blocks)) return;
    const editableTotal = blocks.filter((b) => !b.locked).length;
    let editableOrd = 0;
    blocks.forEach((blk, idx) => {
      if (!blk.locked) editableOrd += 1;
      const key = `${blk.status}|${blk.text || ""}`;
      if (renderedBlockKeys[idx] === key) return;
      const slotEl = container.querySelector(`.answer-block-slot[data-block-idx="${idx}"]`);
      if (!slotEl) return;
      slotEl.innerHTML = renderBlockSlotHtml(
        blk,
        idx,
        (partial && partial.source_excerpts) || currentExcerpts || [],
        (partial && partial.citations) || [],
        editableTotal,
        editableOrd,
        (partial && partial.paragraph_citations) || []
      );
      renderedBlockKeys[idx] = key;
    });
  }

  function renderFinalAnswer(data, query, { alreadyRenderedPanels = false } = {}) {
    const nextSig = computePanelSignature(data);
    const needShared =
      !alreadyRenderedPanels ||
      Boolean(data.refused) ||
      data.status === "mention_only" ||
      nextSig !== lastRenderedPanelSig;
    if (needShared) {
      renderSharedPanels(data);
    }
    const wikiLinksSlotHtml = currentWikiLinks.length
      ? `<div id="answer-wiki-links-slot">${renderWikiLinksSection(currentWikiLinks, false)}</div>`
      : "";
    if (data.refused) {
      answerBody.innerHTML = `<div class="refusal-box"><strong>Từ chối an toàn:</strong> ${escapeHtml(data.answer)}</div>${wikiLinksSlotHtml}`;
      return;
    }
    const paras = data.summary_paragraphs && data.summary_paragraphs.length ? data.summary_paragraphs : (data.answer_points || []);
    const proseHtml = paras
      .map((p, idx) => `<p class="answer-para is-revealed">${renderParagraphWithCites(p, idx, data.source_excerpts || [], data.citations || [], data.paragraph_citations || [])}</p>`)
      .join("");
    const specsHtml = renderSpecsSection(data.key_specs || []);
    const normNotice = buildNormNotice(data, query);
    answerBody.innerHTML =
      proseHtml || specsHtml
        ? `${normNotice}${proseHtml}${specsHtml}${wikiLinksSlotHtml}`
        : `${normNotice}<p class="answer-para is-revealed">${escapeHtml(data.answer || "Chưa tìm thấy thông tin phù hợp trong kho tri thức.")}</p>${wikiLinksSlotHtml}`;
  }

  function loadAiPref() {
    try {
      const saved = window.localStorage.getItem(AI_PREF_KEY);
      return saved === null ? true : saved === "true";
    } catch (_err) {
      return true;
    }
  }

  function saveAiPref(enabled) {
    try {
      window.localStorage.setItem(AI_PREF_KEY, enabled ? "true" : "false");
    } catch (_err) {
      // ignore storage errors
    }
  }

  function syncAiToggleUi(available) {
    if (!useAiToggle) return;
    serverAiAvailable = Boolean(available);
    if (!serverAiAvailable) {
      useAiToggle.checked = false;
      useAiToggle.disabled = true;
      if (aiToggleLabel) aiToggleLabel.textContent = "AI Cục bộ: Tắt";
      if (askModeHint) askModeHint.textContent = "Máy chủ chưa nạp mô hình AI cục bộ; đang tra cứu trực tiếp trên đồ thị tri thức.";
      return;
    }
    useAiToggle.disabled = isAskingInFlight;
    if (useAiToggle.checked) {
      if (aiToggleLabel) aiToggleLabel.textContent = "AI Cục bộ: Bật";
      if (askModeHint) askModeHint.textContent = "AI tự động chuẩn hóa câu hỏi, thẩm định tiền đề nông học và chọn chế độ truy xuất phù hợp.";
    } else {
      if (aiToggleLabel) aiToggleLabel.textContent = "AI Cục bộ: Tắt";
      if (askModeHint) askModeHint.textContent = "Chế độ nhanh (tắt AI): tra cứu trực tiếp đồ thị tri thức và trích nguyên văn.";
    }
  }

  if (useAiToggle) {
    useAiToggle.checked = loadAiPref();
    syncAiToggleUi(true);
    useAiToggle.addEventListener("change", () => {
      saveAiPref(useAiToggle.checked);
      syncAiToggleUi(serverAiAvailable);
    });
  }

  // Graph zoom, label toggle & reset controls
  document.querySelectorAll(".graph-ctrl-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const action = btn.dataset.zoom;
      const st = getGraphView(qaGraphCanvas);
      if (action === "in") {
        st.scale = Math.min(8.0, st.scale * 1.25);
        applyGraphTransform(qaGraphCanvas);
      } else if (action === "out") {
        st.scale = Math.max(0.35, st.scale / 1.25);
        applyGraphTransform(qaGraphCanvas);
      } else if (action === "labels") {
        toggleGraphLabels(qaGraphCanvas, btn);
      } else {
        resetGraphPositionsAndView(qaGraphCanvas);
      }
    });
  });

  bindGraphPanZoom(qaGraphCanvas);

  function renderVisibleExcerpts() {
    if (!currentExcerpts.length) {
      excerptsCount.textContent = "0 đoạn đối chiếu";
      excerptsList.innerHTML = renderExcerptsHtml([]);
      return;
    }
    const shownCount = Math.min(visibleExcerptCount, currentExcerpts.length);
    excerptsCount.textContent =
      shownCount < currentExcerpts.length
        ? `${shownCount} / ${currentExcerpts.length} đoạn đối chiếu`
        : `${currentExcerpts.length} đoạn đối chiếu`;
    const cardsHtml = renderExcerptsHtml(currentExcerpts.slice(0, shownCount));
    const moreBarHtml =
      shownCount < currentExcerpts.length
        ? `
        <div class="excerpts-more-bar">
          <button type="button" class="btn-ghost" data-excerpts-action="more">Xem thêm (+8 đoạn)</button>
          <button type="button" class="btn-ghost" data-excerpts-action="all">Xem tất cả (${currentExcerpts.length} đoạn)</button>
        </div>
      `
        : "";
    excerptsList.innerHTML = `${cardsHtml}${moreBarHtml}`;
  }

  function switchView(viewName) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.view === viewName);
    });
    document.getElementById("view-qa").classList.toggle("is-active", viewName === "qa");
    document.getElementById("view-explore").classList.toggle("is-active", viewName === "explore");
  }

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.querySelectorAll(".subtab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.subtab;
      document.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("is-active", b === btn));
      document.querySelectorAll(".subtab-body").forEach((p) => {
        p.classList.toggle("is-active", p.id === `subtab-${target}`);
      });
    });
  });

  let healthReqSeq = 0;
  async function loadHealth() {
    const seq = (healthReqSeq += 1);
    try {
      const res = await fetch("/api/health");
      const data = await safeJson(res);
      if (seq !== healthReqSeq) return;
      healthPill.classList.remove("is-loading", "is-ok", "is-degraded");
      if (data.neo4j_connected) {
        healthPill.classList.add("is-ok");
        const st = data.stats || {};
        healthText.textContent = `${fmtIntVi(st.pages)} bài viết · ${fmtIntVi(st.crops)} cây trồng · ${fmtIntVi(st.varieties)} giống`;
        healthPill.title = `${fmtIntVi(st.pages)} bài viết · ${fmtIntVi(st.crops)} cây trồng · ${fmtIntVi(st.varieties)} giống · ${fmtIntVi(st.facts)} dữ kiện`;
      } else {
        healthPill.classList.add("is-degraded");
        healthText.textContent = `Kho tri thức chưa sẵn sàng${data.error ? `: ${data.error}` : ""}`;
      }
      const aiAvail = !(data.local_ai && data.local_ai.available === false);
      if (useAiToggle) useAiToggle.checked = aiAvail ? loadAiPref() : false;
      syncAiToggleUi(aiAvail);
    } catch (_err) {
      healthPill.classList.remove("is-loading", "is-ok");
      healthPill.classList.add("is-degraded");
      healthText.textContent = "Không gọi được /api/health";
    }
  }

  function renderSpecsSection(specs) {
    if (!specs || !specs.length) return "";
    const groupOrder = [];
    const groupMap = new Map();
    for (const s of specs) {
      const subj = String(s.subject || "Thông số chung").trim() || "Thông số chung";
      if (!groupMap.has(subj)) {
        groupMap.set(subj, []);
        groupOrder.push(subj);
      }
      groupMap.get(subj).push(s);
    }
    if (groupOrder.length <= 1) {
      const onlyRows = groupMap.get(groupOrder[0]) || [];
      const bodyRows = onlyRows
        .map((s) => `<tr><td>${escapeHtml(s.label)}</td><td>${escapeHtml(s.value)}</td></tr>`)
        .join("");
      return `
        <div class="specs-section-title">Bảng Thông số Nông học</div>
        <div class="specs-box">
          <table class="specs-table is-single-subject">
            <thead><tr><th>Chỉ tiêu chính</th><th>Thông tin ghi nhận</th></tr></thead>
            <tbody>${bodyRows}</tbody>
          </table>
        </div>
      `;
    }
    const bodyRows = groupOrder
      .map((subj, gIdx) => {
        const rows = groupMap.get(subj) || [];
        return rows
          .map((s, rIdx) => {
            const trCls = gIdx > 0 && rIdx === 0 ? ' class="specs-group-start"' : "";
            const subjCell = rIdx === 0
              ? `<td rowspan="${rows.length}" class="specs-subj-cell"><strong>${escapeHtml(subj)}</strong></td>`
              : "";
            return `<tr${trCls}>${subjCell}<td>${escapeHtml(s.label)}</td><td>${escapeHtml(s.value)}</td></tr>`;
          })
          .join("");
      })
      .join("");
    return `
      <div class="specs-section-title">Bảng Thông số Nông học</div>
      <div class="specs-box">
        <table class="specs-table is-multi-subject">
          <thead><tr><th>Đối tượng</th><th>Chỉ tiêu</th><th>Thông tin ghi nhận</th></tr></thead>
          <tbody>${bodyRows}</tbody>
        </table>
      </div>
    `;
  }

  async function loadSuggestions() {
    try {
      const res = await fetch("/api/suggestions");
      const data = await safeJson(res);
      suggestionsList.innerHTML = (data.suggestions || [])
        .map((s) => `<button type="button" class="suggestion-chip" data-query="${escapeHtml(s.query)}">${escapeHtml(s.label)}</button>`)
        .join("");
    } catch (_err) {
      suggestionsList.innerHTML = "";
    }
  }

  suggestionsList.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".suggestion-chip");
    if (!btn) return;
    const selectedAi = Boolean(useAiToggle && useAiToggle.checked);
    if (isAskingInFlight || activeJobId) cancelActiveJob({ silent: true });
    if (useAiToggle) {
      useAiToggle.checked = selectedAi;
      useAiToggle.disabled = !serverAiAvailable;
    }
    queryInput.value = btn.dataset.query || "";
    askForm.requestSubmit();
  });

  async function openPassageModal(unitId) {
    modalTitle.textContent = "Đang tải đoạn tài liệu gốc...";
    modalSubtitle.textContent = "";
    modalBody.innerHTML = '<p class="panel-hint">Đang đọc dữ liệu tài liệu gốc...</p>';
    passageModal.classList.remove("hidden");
    try {
      const res = await fetch(`/api/document/passage/${encodeURIComponent(unitId)}`);
      if (!res.ok) {
        const err = await safeJson(res).catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const doc = await safeJson(res);
      modalTitle.textContent = doc.page_title || "Tài liệu gốc WikiCrop";
      modalSubtitle.textContent = doc.section_path ? `Mục: ${doc.section_path}` : "";
      const docWikiHref = safeExternalHttpUrl(doc.wiki_url || doc.wiki_page_url || "");
      const blocks = [];
      if (docWikiHref) {
        blocks.push(
          `<div style="margin-bottom:10px;display:flex;justify-content:flex-end"><a class="btn-wiki-link" href="${escapeHtml(docWikiHref)}" target="_blank" rel="noopener noreferrer" title="Chuyển sang trang web wikicrop.lab.io.vn (tab mới)">${WEB_LINK_ICON_SVG} Mở trang web gốc <span aria-hidden="true">↗</span></a></div>`
        );
      }
      if (doc.prev_unit) {
        blocks.push(`
          <div class="passage-block">
            <div class="passage-label">Đoạn liền trước</div>
            <div class="excerpt-full-text">${escapeHtml(doc.prev_unit.clean_text || "")}</div>
          </div>
        `);
      }
      blocks.push(`
        <div class="passage-block is-current">
          <div class="passage-label">Đoạn đang trích xuất</div>
          <div class="excerpt-full-text">${escapeHtml(doc.clean_text || "")}</div>
        </div>
      `);
      if (doc.next_unit) {
        blocks.push(`
          <div class="passage-block">
            <div class="passage-label">Đoạn liền sau</div>
            <div class="excerpt-full-text">${escapeHtml(doc.next_unit.clean_text || "")}</div>
          </div>
        `);
      }
      modalBody.innerHTML = blocks.join("");
    } catch (err) {
      modalBody.innerHTML = `<div class="status-banner is-error">Không tải được đoạn văn gốc: ${escapeHtml(err.message)}</div>`;
    }
  }

  function closeModal() {
    passageModal.classList.add("hidden");
  }

  modalClose.addEventListener("click", closeModal);
  modalBackdrop.addEventListener("click", closeModal);
  if (typeof document.addEventListener === "function") {
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !passageModal.classList.contains("hidden")) {
        closeModal();
      }
    });
  }

  document.body.addEventListener("click", (ev) => {
    const citeBtn = ev.target.closest(".cite-sup");
    if (citeBtn) {
      const idx = Number(citeBtn.dataset.citeIdx);
      if (Number.isInteger(idx) && idx >= 0) {
        if (idx >= visibleExcerptCount) {
          visibleExcerptCount = Math.min(currentExcerpts.length, idx + 1);
          renderVisibleExcerpts();
        }
        const card = document.getElementById(`excerpt-card-${idx}`);
        if (card) {
          card.scrollIntoView({ behavior: "smooth", block: "center" });
          card.classList.add("is-pulse");
          window.setTimeout(() => card.classList.remove("is-pulse"), 1800);
        }
      }
      return;
    }
    const moreBtn = ev.target.closest("[data-excerpts-action]");
    if (moreBtn) {
      const action = moreBtn.dataset.excerptsAction;
      visibleExcerptCount = action === "all" ? currentExcerpts.length : Math.min(currentExcerpts.length, visibleExcerptCount + 8);
      renderVisibleExcerpts();
      return;
    }
    const passBtn = ev.target.closest(".btn-view-passage");
    if (passBtn) {
      openPassageModal(passBtn.dataset.unitId || "");
      return;
    }
    const wikiToggle = ev.target.closest("[data-wiki-toggle]");
    if (wikiToggle) {
      wikiLinksExpanded = !wikiLinksExpanded;
      const box = document.getElementById("answer-wiki-links-slot");
      if (box) box.innerHTML = renderWikiLinksSection(currentWikiLinks, wikiLinksExpanded);
      return;
    }
    const entTarget = ev.target.closest("[data-entity-key]");
    if (entTarget && !entTarget.closest(".svg-node")) {
      const ek = entTarget.dataset.entityKey || "";
      if (ek) {
        switchView("explore");
        loadEntityDetail(ek);
      }
    }
  });

  askForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const query = queryInput.value.trim();
    if (!query) return;

    if (activeTickTimer) {
      window.clearInterval(activeTickTimer);
      activeTickTimer = null;
    }
    if (activeJobId) {
      cancelActiveJob({ silent: true });
    }
    const runToken = (activeRunToken += 1);
    const useLocalAi = Boolean(useAiToggle && !useAiToggle.disabled && useAiToggle.checked);
    isAskingInFlight = true;
    lastProgressRenderKey = "";
    lastRenderedPanelSig = "";
    renderedBlockKeys = [];
    activeJobStartMs = Date.now();
    if (useAiToggle) useAiToggle.disabled = true;
    askSubmit.disabled = true;
    askSubmit.textContent = "Đang tìm...";
    renderInitialSkeletons();
    renderProgressBanner(
      {
        stage_label: useLocalAi
          ? "Đang khởi tạo & chuẩn hóa câu hỏi bằng AI..."
          : "Đang khởi tạo truy vấn đồ thị tri thức...",
        steps: [
          { id: "analyze", label: "Phân tích & chuẩn hóa câu hỏi", status: "active" },
          { id: "retrieve", label: "Truy vấn đồ thị Neo4j & dẫn chứng", status: "pending" },
          { id: "synthesize", label: "Tổng hợp dữ kiện & bảng thông số", status: "pending" },
          ...(useLocalAi ? [{ id: "polish", label: "AI biên tập câu trả lời", status: "pending" }] : []),
        ],
      },
      0
    );

    activeTickTimer = window.setInterval(() => {
      if (runToken !== activeRunToken) return;
      const timerEl = document.getElementById("qa-elapsed-val");
      if (timerEl) timerEl.textContent = formatElapsedSec(Date.now() - activeJobStartMs);
    }, 1000);

    try {
      const startRes = await fetch("/api/ask/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, use_local_ai: useLocalAi }),
      });
      const startSnap = await safeJson(startRes);
      if (!startRes.ok) throw new Error(startSnap.detail || `HTTP ${startRes.status}`);
      if (runToken !== activeRunToken) {
        if (startSnap && startSnap.job_id) {
          fetch(`/api/ask/cancel/${encodeURIComponent(startSnap.job_id)}`, { method: "POST" }).catch(() => {});
        }
        return;
      }

      activeJobId = startSnap.job_id;
      let phase1Rendered = false;
      let transientErrors = 0 ;
      const jobId = startSnap.job_id;

      renderProgressBanner(startSnap, Date.now() - activeJobStartMs);

      const pollOnce = async () => {
        if (runToken !== activeRunToken || activeJobId !== jobId) return;
        try {
          const stRes = await fetch(`/api/ask/status/${encodeURIComponent(jobId)}`, {
            cache: "no-store",
          });
          if (stRes.status === 404) {
            throw new Error("Phiên truy vấn đã hết hạn trên máy chủ. Vui lòng thử lại.");
          }
          const snap = await safeJson(stRes);
          if (!stRes.ok) throw new Error(snap.detail || `HTTP ${stRes.status}`);
          if (runToken !== activeRunToken || activeJobId !== jobId) return;
          if (snap.status === "error" || snap.status === "failed" || snap.status === "cancelled") {
            finishAskUiState();
            qaResults.classList.add("hidden");
            if (snap.status === "cancelled") {
              qaStatus.className = "status-banner";
              qaStatus.textContent = "\u0110\u00e3 h\u1ee7y truy v\u1ea5n.";
            } else {
              qaStatus.className = "status-banner is-error";
              qaStatus.classList.add("is-error");
              qaStatus.textContent = `L\u1ed7i: ${snap.error || "C\u00f3 l\u1ed7i x\u1ea3y ra khi x\u1eed l\u00fd truy v\u1ea5n."}`;
            }
            qaStatus.classList.remove("hidden");
            return;
          }
          transientErrors = 0;

          if (snap.partial_ready && snap.partial && !phase1Rendered) {
            renderPartialPhase1(snap.partial, snap.blocks || [], query);
            phase1Rendered = true;
          } else if (phase1Rendered && snap.status === "running") {
            updateProgressiveBlocks(snap.blocks || [], snap.partial);
          }

          if (snap.status === "done") {
            finishAskUiState();
            qaStatus.classList.add("hidden");
            renderFinalAnswer(snap.result || {}, query, { alreadyRenderedPanels: phase1Rendered });
            return;
          }

          renderProgressBanner(snap, Math.max(snap.elapsed_ms || 0, Date.now() - activeJobStartMs));
          activePollTimer = window.setTimeout(pollOnce, 1000);
        } catch (pollErr) {
          if (runToken !== activeRunToken || activeJobId !== jobId) return;
          const isFatal =
            /hết hạn|Có lỗi|HTTP 4\d\d|HTTP 500/i.test(String(pollErr && pollErr.message)) ||
            transientErrors >= 5;
          if (!isFatal) {
            transientErrors += 1;
            activePollTimer = window.setTimeout(pollOnce, 1500);
            return;
          }
          finishAskUiState();
          qaResults.classList.add("hidden");
          qaStatus.className = "status-banner is-error";
          qaStatus.textContent = `Lỗi: ${pollErr.message}`;
          qaStatus.classList.remove("hidden");
        }
      };

      activePollTimer = window.setTimeout(pollOnce, 450);
    } catch (err) {
      if (runToken !== activeRunToken) return;
      finishAskUiState();
      qaResults.classList.add("hidden");
      qaStatus.className = "status-banner is-error";
      qaStatus.textContent = `Lỗi: ${err.message}`;
      qaStatus.classList.remove("hidden");
    }
  });

  let exploreSearchSeq = 0;
  let exploreDetailSeq = 0;
  exploreForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const q = exploreInput.value.trim();
    if (!q) return;
    const seq = (exploreSearchSeq += 1);
    exploreResults.innerHTML = '<p class="panel-hint">Đang tìm trong đồ thị tri thức...</p>';
    try {
      const res = await fetch(`/api/explore/search?q=${encodeURIComponent(q)}&limit=12`);
      const data = await safeJson(res);
      if (seq !== exploreSearchSeq) return;
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      const items = data.items || [];
      if (!items.length) {
        exploreResults.innerHTML = '<p class="panel-hint">Không tìm thấy thực thể nào phù hợp.</p>';
        return;
      }
      exploreResults.innerHTML = items
        .map(
          (it) => `
          <button type="button" class="explore-item" data-entity-key="${escapeHtml(it.entity_key)}">
            <div class="explore-item-title">${escapeHtml(it.ten)}</div>
            <div class="explore-item-sub">${escapeHtml(it.label)} · <code>${escapeHtml(it.entity_key)}</code></div>
          </button>
        `
        )
        .join("");
    } catch (err) {
      exploreResults.innerHTML = `<div class="status-banner is-error">Lỗi tìm kiếm: ${escapeHtml(err.message)}</div>`;
    }
  });

  async function loadEntityDetail(entityKey) {
    const seq = (exploreDetailSeq += 1);
    exploreDetail.classList.remove("hidden");
    exploreDetail.innerHTML = '<p class="panel-hint">Đang tải hồ sơ thực thể...</p>';
    try {
      const res = await fetch(`/api/explore/entity/${encodeURIComponent(entityKey)}`);
      const data = await safeJson(res);
      if (seq !== exploreDetailSeq) return;
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      const ent = data.entity || {};
      const taxHtml = (data.taxonomy || [])
        .map((t) => `<span class="chip">${escapeHtml(t.rank ? `${t.rank}: ` : "")}${escapeHtml(t.ten)}</span>`)
        .join("");
      const factsHtml = (data.facts || [])
        .map((f) => `<div class="fact-row">${escapeHtml(f.formatted || "")}</div>`)
        .join("");

      const entWikiHref = safeExternalHttpUrl(ent.wiki_url || "");
      const entWikiBtn = entWikiHref
        ? `<a class="btn-wiki-link" href="${escapeHtml(entWikiHref)}" target="_blank" rel="noopener noreferrer" title="Chuyển sang trang web wikicrop.lab.io.vn (tab mới)">${WEB_LINK_ICON_SVG} Mở trang web gốc <span aria-hidden="true">↗</span></a>`
        : "";
      exploreDetail.innerHTML = `
        <div class="panel-header">
          <div class="panel-title-row">
            <h2>${escapeHtml(ent.ten || entityKey)}</h2>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
              <span class="badge badge-emerald">${escapeHtml(ent.label || "")}</span>
              ${entWikiBtn}
            </div>
          </div>
          <div class="panel-hint"><code>${escapeHtml(ent.entity_key || "")}</code>${ent.cach_goi && ent.cach_goi.length ? ` · Đồng nghĩa: ${escapeHtml(ent.cach_goi.join(", "))}` : ""}</div>
          ${ent.mo_ta ? `<p style="margin:8px 0 0">${escapeHtml(ent.mo_ta)}</p>` : ""}
          ${taxHtml ? `<div class="chip-row">${taxHtml}</div>` : ""}
        </div>

        <h3 style="margin:14px 0 8px">Quan hệ 1 bước trên đồ thị</h3>
        <div class="graph-stage" style="margin-bottom:16px">
          <div class="graph-controls">
            <button type="button" class="btn-ghost explore-graph-ctrl" data-zoom="in" aria-label="Phóng to">+</button>
            <button type="button" class="btn-ghost explore-graph-ctrl" data-zoom="out" aria-label="Thu nhỏ">−</button>
            <button type="button" class="btn-ghost explore-graph-ctrl" data-zoom="labels" title="Bật/tắt tên quan hệ trên cạnh" aria-label="Bật tắt nhãn cạnh">Aa</button>
            <button type="button" class="btn-ghost explore-graph-ctrl" data-zoom="reset" aria-label="Đặt lại">↺</button>
          </div>
          <div id="explore-graph-canvas" class="graph-canvas"></div>
          <div id="explore-graph-legend" class="graph-legend"></div>
        </div>

        <h3 style="margin:14px 0 8px">Dữ liệu trích xuất (${(data.facts || []).length})</h3>
        <div class="facts-list" style="margin-bottom:16px">${factsHtml || '<p class="panel-hint">Không có dữ liệu trích xuất.</p>'}</div>

        <h3 style="margin:14px 0 8px">Trích xuất từ tài liệu gốc</h3>
        <div class="excerpts-list">${renderExcerptsHtml(data.source_excerpts || [])}</div>
      `;
      const exploreCanvas = document.getElementById("explore-graph-canvas");
      const entKey = ent.entity_key || entityKey;
      renderGraphSvg(
        exploreCanvas,
        data.relationships || [],
        entKey,
        {
          entities: entKey ? [{ ...ent, entity_key: entKey }] : [],
          legendEl: document.getElementById("explore-graph-legend"),
          viewId: "explore",
        }
      );
      exploreDetail.querySelectorAll(".explore-graph-ctrl").forEach((btn) => {
        btn.addEventListener("click", () => {
          const action = btn.dataset.zoom;
          const st = getGraphView(exploreCanvas);
          if (action === "in") {
            st.scale = Math.min(8.0, st.scale * 1.25);
            applyGraphTransform(exploreCanvas);
          } else if (action === "out") {
            st.scale = Math.max(0.35, st.scale / 1.25);
            applyGraphTransform(exploreCanvas);
          } else if (action === "labels") {
            toggleGraphLabels(exploreCanvas, btn);
          } else {
            resetGraphPositionsAndView(exploreCanvas);
          }
        });
      });
    } catch (err) {
      exploreDetail.innerHTML = `<div class="status-banner is-error">Lỗi tải thực thể: ${escapeHtml(err.message)}</div>`;
    }
  }

  loadHealth();
  loadSuggestions();
})();

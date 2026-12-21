/* Giao diện WikiCrop-KG: Hỏi đáp Neo4j, Trích xuất từ tài liệu gốc và Tra cứu đồ thị */

(function () {
  "use strict";

  const MODE_LABELS = {
    auto: "Tự động",
    local: "Tra chi tiết",
    global: "Tổng hợp toàn kho",
    hybrid: "Kết hợp chi tiết & tổng hợp",
  };

  const ORIGIN_LABELS = {
    citation: { text: "Trích dẫn trực tiếp", cls: "badge-emerald" },
    fact_evidence: { text: "Chứng cứ dữ kiện", cls: "badge-amber" },
    retrieved_passage: { text: "Đoạn văn liên quan", cls: "" },
  };

  function escapeHtml(raw) {
    return String(raw ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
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
      if (idx !== -1) {
        ranges.push([idx, idx + q.length]);
      }
    }
    if (!ranges.length) {
      return escapeHtml(text);
    }
    ranges.sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const r of ranges) {
      if (!merged.length || r[0] > merged[merged.length - 1][1]) {
        merged.push([...r]);
      } else {
        merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], r[1]);
      }
    }
    let out = "";
    let cursor = 0;
    for (const [start, end] of merged) {
      if (start > cursor) {
        out += escapeHtml(text.slice(cursor, start));
      }
      out += `<mark>${escapeHtml(text.slice(start, end))}</mark>`;
      cursor = end;
    }
    if (cursor < text.length) {
      out += escapeHtml(text.slice(cursor));
    }
    return out;
  }

  function renderExcerptsHtml(excerpts) {
    if (!excerpts || !excerpts.length) {
      return '<p class="panel-hint">Chưa có đoạn trích xuất tài liệu gốc nào cho kết quả này.</p>';
    }
    return excerpts
      .map((ex) => {
        const originMeta = ORIGIN_LABELS[ex.excerpt_origin] || ORIGIN_LABELS.retrieved_passage;
        const quotes = ex.quotes || [];
        const quoteBox = quotes.length
          ? `<div class="excerpt-quote-box"><strong>Trích dẫn dẫn chứng:</strong> ${quotes.map((q) => `“${escapeHtml(q)}”`).join(" · ")}</div>`
          : "";
        const sectionPart = ex.section_path ? `<span>Mục: ${escapeHtml(ex.section_path)}</span>` : "";
        const scorePart = typeof ex.score === "number" ? `<span>Độ khớp: ${ex.score.toFixed(3)}</span>` : "";
        const factsPart = (ex.related_facts || []).length
          ? `<div class="excerpt-facts">${ex.related_facts
              .slice(0, 4)
              .map((rf) => `<span class="chip">${escapeHtml(rf)}</span>`)
              .join("")}</div>`
          : "";
        const bodyText = ex.full_text
          ? highlightQuotesInText(ex.full_text, quotes)
          : escapeHtml(quotes[0] || "");

        return `
          <div class="excerpt-card">
            <div class="excerpt-top">
              <div class="excerpt-title">${escapeHtml(ex.page_title || "Tài liệu gốc WikiCrop")}</div>
              <div class="excerpt-meta">
                <span class="badge ${originMeta.cls}">${escapeHtml(originMeta.text)}</span>
                <code>${escapeHtml(ex.unit_id)}</code>
                ${sectionPart}
                ${scorePart}
              </div>
            </div>
            ${quoteBox}
            <div class="excerpt-full-text">${bodyText}</div>
            ${factsPart}
            <div class="excerpt-actions">
              <button type="button" class="btn-ghost btn-view-passage" data-unit-id="${escapeHtml(ex.unit_id)}">
                Xem đoạn trước / sau trong tài liệu gốc
              </button>
            </div>
          </div>
        `;
      })
      .join("");
  }

  const REL_LABELS_VI = {
    KHANG: "kháng",
    CHONG_CHIU: "chống chịu",
    BI_HAI_BOI: "bị hại bởi",
    NHIEM: "nhiễm",
    CHIU_DUOC: "chịu được",
    NHAY_CAM_VOI: "nhạy cảm với",
    THICH_HOP_VOI: "thích hợp với",
    THICH_NGHI_TAI: "thích nghi tại",
    CO_XUAT_XU_TU: "xuất xứ",
    CO_NGUON_GOC_TU: "nguồn gốc",
    DUOC_CHON_TAO_BOI: "chọn tạo bởi",
    THUOC_PHAN_LOAI: "phân loại",
    BAO_GOM: "bao gồm",
    CHUA_HOAT_CHAT: "chứa hoạt chất",
    CUNG_CAP_DUONG_CHAT: "cung cấp dưỡng chất",
    DAC_TRI_CHO: "đặc trị",
    SU_DUNG_VAT_TU: "dùng vật tư",
    TRANH_VAT_TU: "tránh vật tư",
    CO_TRIEU_CHUNG: "triệu chứng",
    LUAN_CANH_VOI: "luân canh với",
    XEN_CANH_VOI: "xen canh với",
    LAM_GOC_GHEP_CHO: "gốc ghép cho",
    KE_NHIEM: "kế nhiệm",
    THAY_THE_CHO: "thay thế cho",
    DOI_CHUNG_VOI: "đối chứng với",
    PHAT_SINH_TAI: "phát sinh tại",
    TRUYEN_BOI: "truyền bởi",
    DUNG_DE: "dùng để",
    LIEN_QUAN_DEN: "liên quan đến",
  };

  function humanizeRelLabel(relType) {
    const key = String(relType || "").trim();
    return REL_LABELS_VI[key] || key.toLowerCase().replace(/_/g, " ");
  }

  function renderGraphSvg(container, relationships, primaryEntityKey, options = {}) {
    if (!relationships || !relationships.length) {
      container.innerHTML = '<p class="panel-hint">Chưa có cạnh quan hệ đồ thị trực tiếp để vẽ sơ đồ.</p>';
      return;
    }

    const graphMode = String(options.graphMode || "entity_focus");
    const focusKeySet = new Set((options.focusKeys || []).filter(Boolean));
    if (primaryEntityKey) focusKeySet.add(primaryEntityKey);

    const allNodesMap = new Map();
    const degreeMap = new Map();
    for (const r of relationships) {
      if (!r.src_key || !r.dst_key) continue;
      if (!allNodesMap.has(r.src_key)) {
        allNodesMap.set(r.src_key, { key: r.src_key, name: r.src_name || r.src_key });
      }
      if (!allNodesMap.has(r.dst_key)) {
        allNodesMap.set(r.dst_key, { key: r.dst_key, name: r.dst_name || r.dst_key });
      }
      degreeMap.set(r.src_key, (degreeMap.get(r.src_key) || 0) + 1);
      degreeMap.set(r.dst_key, (degreeMap.get(r.dst_key) || 0) + 1);
    }

    const boxWidthFor = (name) => {
      const label = name.length > 26 ? `${name.slice(0, 24)}…` : name;
      return Math.max(108, Math.min(204, label.length * 6.8 + 22));
    };

    const renderBipartite = (edgeList) => {
      const edges = edgeList.filter((r) => r.src_key && r.dst_key).slice(0, 12);
      if (!edges.length) {
        container.innerHTML = '<p class="panel-hint">Chưa có cạnh quan hệ đồ thị trực tiếp để vẽ sơ đồ.</p>';
        return;
      }
      const leftMap = new Map();
      const rightMap = new Map();
      for (const r of edges) {
        if (!leftMap.has(r.src_key)) {
          leftMap.set(r.src_key, { ...allNodesMap.get(r.src_key), isFocus: focusKeySet.has(r.src_key) });
        }
        if (!rightMap.has(r.dst_key)) {
          rightMap.set(r.dst_key, { ...allNodesMap.get(r.dst_key), isFocus: focusKeySet.has(r.dst_key) });
        }
      }
      // Nếu một nút xuất hiện ở cả 2 bên, giữ ở bên nào ít xung đột hơn
      const leftNodes = Array.from(leftMap.values());
      const rightNodes = Array.from(rightMap.values()).filter((n) => !leftMap.has(n.key));
      const useRightOnly = rightNodes.length === 0;
      const rightCol = useRightOnly ? Array.from(rightMap.values()) : rightNodes;

      const rowGap = 50;
      const maxRows = Math.max(leftNodes.length, rightCol.length, 1);
      const width = 880;
      const height = Math.max(280, maxRows * rowGap + 72);
      const cy = height / 2;
      const leftX = 165;
      const rightX = width - 165;
      const posMap = new Map();

      const layoutCol = (col, x) => {
        const span = (col.length - 1) * rowGap;
        const startY = cy - span / 2;
        col.forEach((n, idx) => {
          n.x = x;
          n.y = startY + idx * rowGap;
          posMap.set(n.key, n);
        });
      };
      layoutCol(leftNodes, leftX);
      layoutCol(rightCol, rightX);

      const edgeSvg = edges
        .map((r) => {
          const s = posMap.get(r.src_key);
          const d = posMap.get(r.dst_key);
          if (!s || !d || s.key === d.key) return "";
          const sHalf = boxWidthFor(s.name) / 2;
          const dHalf = boxWidthFor(d.name) / 2;
          const x1 = s.x < d.x ? s.x + sHalf : s.x - sHalf;
          const x2 = s.x < d.x ? d.x - dHalf - 4 : d.x + dHalf + 4;
          const y1 = s.y;
          const y2 = d.y;
          const mx = (x1 + x2) / 2;
          const my = (y1 + y2) / 2;
          const relTxt = humanizeRelLabel(r.rel_type);
          const lblW = Math.max(46, relTxt.length * 5.8 + 12);
          return `
            <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"
                  stroke="#94a3b8" stroke-width="1.4" marker-end="url(#kg-arrow)" />
            <rect x="${(mx - lblW / 2).toFixed(1)}" y="${(my - 9).toFixed(1)}" width="${lblW.toFixed(1)}" height="17"
                  rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="0.8" />
            <text x="${mx.toFixed(1)}" y="${(my + 3).toFixed(1)}" font-size="9.5" fill="#334155" text-anchor="middle">${escapeHtml(relTxt)}</text>
          `;
        })
        .join("");

      const allPlaced = [...leftNodes, ...rightCol];
      const nodeSvg = allPlaced
        .map((n) => {
          const label = n.name.length > 26 ? `${n.name.slice(0, 24)}…` : n.name;
          const fill = n.isFocus ? "#0f766e" : "#ffffff";
          const textFill = n.isFocus ? "#ffffff" : "#18231e";
          const boxW = boxWidthFor(n.name);
          return `
            <g class="svg-node" data-entity-key="${escapeHtml(n.key)}" style="cursor:pointer">
              <rect x="${(n.x - boxW / 2).toFixed(1)}" y="${(n.y - 16).toFixed(1)}" width="${boxW}" height="32" rx="16" fill="${fill}" stroke="#0f766e" stroke-width="${n.isFocus ? 2.2 : 1.5}" />
              <text x="${n.x.toFixed(1)}" y="${(n.y + 4).toFixed(1)}" font-size="11.5" font-weight="600" fill="${textFill}" text-anchor="middle">${escapeHtml(label)}</text>
            </g>
          `;
        })
        .join("");

      container.innerHTML = `
        <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Sơ đồ quan hệ đồ thị tri thức">
          <defs>
            <marker id="kg-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
            </marker>
          </defs>
          ${edgeSvg}
          ${nodeSvg}
        </svg>
        <p class="panel-hint">Bấm vào bất kỳ nút nào trên sơ đồ để mở hồ sơ chi tiết từ Neo4j.</p>
      `;
    };

    // Chế độ phân tích toàn đồ thị hoặc so sánh đa thực thể: dùng bố cục 2 cột lưỡng phân tránh dây cắt ngang nút trung tâm giả
    if (graphMode === "analytical_ranking" || graphMode === "comparison") {
      renderBipartite(relationships);
      return;
    }

    // Chế độ tập trung 1 thực thể: CHỈ vẽ các cạnh nối trực tiếp với đúng nút được hỏi
    let centerKey = "";
    if (primaryEntityKey) {
      if (allNodesMap.has(primaryEntityKey)) {
        centerKey = primaryEntityKey;
      } else if (options.allowFallbackCenter === true) {
        let bestDeg = -1;
        for (const [k, deg] of degreeMap.entries()) {
          if (deg > bestDeg) {
            bestDeg = deg;
            centerKey = k;
          }
        }
      } else {
        container.innerHTML =
          '<p class="panel-hint">Thực thể này chưa có cạnh quan hệ nhị phân trực tiếp để vẽ sơ đồ (xem tab Dữ kiện đa ngôi).</p>';
        return;
      }
    } else {
      let bestDeg = -1;
      for (const [k, deg] of degreeMap.entries()) {
        if (deg > bestDeg) {
          bestDeg = deg;
          centerKey = k;
        }
      }
    }

    const directEdges = relationships
      .filter((r) => r.src_key === centerKey || r.dst_key === centerKey)
      .slice(0, 12);
    if (!directEdges.length) {
      container.innerHTML =
        '<p class="panel-hint">Thực thể này chưa có cạnh quan hệ nhị phân trực tiếp để vẽ sơ đồ (xem tab Dữ kiện đa ngôi).</p>';
      return;
    }

    const nodesMap = new Map();
    nodesMap.set(centerKey, { ...allNodesMap.get(centerKey), isCenter: true });
    for (const r of directEdges) {
      if (r.src_key && !nodesMap.has(r.src_key)) {
        nodesMap.set(r.src_key, { ...allNodesMap.get(r.src_key), isCenter: false });
      }
      if (r.dst_key && !nodesMap.has(r.dst_key)) {
        nodesMap.set(r.dst_key, { ...allNodesMap.get(r.dst_key), isCenter: false });
      }
    }

    const neighbors = Array.from(nodesMap.values()).filter((n) => !n.isCenter);
    const leftNodes = [];
    const rightNodes = [];
    neighbors.forEach((n, idx) => {
      if (idx % 2 === 0) leftNodes.push(n);
      else rightNodes.push(n);
    });

    const rowGap = 48;
    const maxRows = Math.max(leftNodes.length, rightNodes.length, 1);
    const width = 880;
    const height = Math.max(280, maxRows * rowGap + 72);
    const cx = width / 2;
    const cy = height / 2;
    const leftX = 140;
    const rightX = width - 140;

    nodesMap.get(centerKey).x = cx;
    nodesMap.get(centerKey).y = cy;

    function layoutColumn(colNodes, colX) {
      const span = (colNodes.length - 1) * rowGap;
      const startY = cy - span / 2;
      colNodes.forEach((n, idx) => {
        n.x = colX;
        n.y = startY + idx * rowGap;
      });
    }
    layoutColumn(leftNodes, leftX);
    layoutColumn(rightNodes, rightX);

    const nodes = Array.from(nodesMap.values());
    const edgeSvg = directEdges
      .map((r) => {
        const s = nodesMap.get(r.src_key);
        const d = nodesMap.get(r.dst_key);
        if (!s || !d) return "";
        const sHalf = boxWidthFor(s.name) / 2;
        const dHalf = boxWidthFor(d.name) / 2;
        let x1 = s.x;
        let y1 = s.y;
        let x2 = d.x;
        let y2 = d.y;
        if (Math.abs(s.x - d.x) > 40) {
          x1 = s.x < d.x ? s.x + sHalf : s.x - sHalf;
          x2 = s.x < d.x ? d.x - dHalf - 4 : d.x + dHalf + 4;
        }
        const mx = (x1 + x2) / 2;
        const my = (y1 + y2) / 2;
        const relTxt = humanizeRelLabel(r.rel_type);
        const lblW = Math.max(46, relTxt.length * 5.8 + 12);
        return `
          <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"
                stroke="#94a3b8" stroke-width="1.4" marker-end="url(#kg-arrow)" />
          <rect x="${(mx - lblW / 2).toFixed(1)}" y="${(my - 9).toFixed(1)}" width="${lblW.toFixed(1)}" height="17"
                rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="0.8" />
          <text x="${mx.toFixed(1)}" y="${(my + 3).toFixed(1)}" font-size="9.5" fill="#334155" text-anchor="middle">${escapeHtml(relTxt)}</text>
        `;
      })
      .join("");

    const nodeSvg = nodes
      .map((n) => {
        const label = n.name.length > 26 ? `${n.name.slice(0, 24)}…` : n.name;
        const fill = n.isCenter ? "#0f766e" : "#ffffff";
        const textFill = n.isCenter ? "#ffffff" : "#18231e";
        const stroke = "#0f766e";
        const boxW = boxWidthFor(n.name);
        return `
          <g class="svg-node" data-entity-key="${escapeHtml(n.key)}" style="cursor:pointer">
            <rect x="${(n.x - boxW / 2).toFixed(1)}" y="${(n.y - 16).toFixed(1)}" width="${boxW}" height="32" rx="16" fill="${fill}" stroke="${stroke}" stroke-width="${n.isCenter ? 2.2 : 1.5}" />
            <text x="${n.x.toFixed(1)}" y="${(n.y + 4).toFixed(1)}" font-size="11.5" font-weight="600" fill="${textFill}" text-anchor="middle">${escapeHtml(label)}</text>
          </g>
        `;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Sơ đồ quan hệ đồ thị tri thức">
        <defs>
          <marker id="kg-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
          </marker>
        </defs>
        ${edgeSvg}
        ${nodeSvg}
      </svg>
      <p class="panel-hint">Bấm vào bất kỳ nút nào trên sơ đồ để mở hồ sơ chi tiết từ Neo4j.</p>
    `;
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
  const AI_PREF_KEY = "wikicrop_use_local_ai";

  let serverAiAvailable = true;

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
      if (aiToggleLabel) aiToggleLabel.textContent = "Chế độ AI: Không khả dụng";
      if (askModeHint) {
        askModeHint.textContent = "Máy chủ chưa nạp mô hình AI cục bộ; đang tra cứu trực tiếp trên đồ thị.";
      }
      return;
    }
    useAiToggle.disabled = false;
    if (useAiToggle.checked) {
      if (aiToggleLabel) aiToggleLabel.textContent = "Chế độ AI: Bật";
      if (askModeHint) {
        askModeHint.textContent = "AI tự động chuẩn hóa câu hỏi, chọn chế độ tìm kiếm và biên tập câu trả lời.";
      }
    } else {
      if (aiToggleLabel) aiToggleLabel.textContent = "Chế độ AI: Tắt";
      if (askModeHint) {
        askModeHint.textContent = "Chế độ nhanh (tắt AI): tra cứu trực tiếp đồ thị tri thức và trích nguyên văn.";
      }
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
  const suggestionsList = document.getElementById("suggestions-list");
  const qaStatus = document.getElementById("qa-status");
  const qaResults = document.getElementById("qa-results");
  const answerModeBadge = document.getElementById("answer-mode-badge");
  const answerEntities = document.getElementById("answer-entities");
  const answerBody = document.getElementById("answer-body");
  const excerptsCount = document.getElementById("excerpts-count");
  const excerptsList = document.getElementById("excerpts-list");
  const qaGraphCanvas = document.getElementById("qa-graph-canvas");
  const qaFactsList = document.getElementById("qa-facts-list");
  const qaEntitiesDetail = document.getElementById("qa-entities-detail");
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

  let currentExcerpts = [];
  let visibleExcerptCount = 0;

  function renderVisibleExcerpts() {
    if (!currentExcerpts.length) {
      excerptsCount.textContent = "0 đoạn";
      excerptsList.innerHTML = renderExcerptsHtml([]);
      return;
    }
    const shownCount = Math.min(visibleExcerptCount, currentExcerpts.length);
    excerptsCount.textContent =
      shownCount < currentExcerpts.length
        ? `Hiển thị ${shownCount} / ${currentExcerpts.length} đoạn`
        : `${currentExcerpts.length} đoạn`;
    const cardsHtml = renderExcerptsHtml(currentExcerpts.slice(0, shownCount));
    const moreBarHtml =
      shownCount < currentExcerpts.length
        ? `
        <div class="excerpts-more-bar">
          <button type="button" class="btn-ghost" data-excerpts-action="more">Xem thêm (+10 đoạn)</button>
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

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      healthPill.classList.remove("is-loading", "is-ok", "is-degraded");
      if (data.neo4j_connected) {
        healthPill.classList.add("is-ok");
        const st = data.stats || {};
        healthText.textContent = `Neo4j (${data.database || "neo4j"}) · ${st.pages ?? "?"} trang · ${st.facts ?? "?"} dữ kiện`;
      } else {
        healthPill.classList.add("is-degraded");
        healthText.textContent = `Neo4j chưa sẵn sàng${data.error ? `: ${data.error}` : ""}`;
      }
      const aiAvail = !(data.local_ai && data.local_ai.available === false);
      if (useAiToggle) {
        useAiToggle.checked = aiAvail ? loadAiPref() : false;
      }
      syncAiToggleUi(aiAvail);
    } catch (err) {
      healthPill.classList.remove("is-loading", "is-ok");
      healthPill.classList.add("is-degraded");
      healthText.textContent = `Không gọi được /api/health`;
    }
  }

  async function loadSuggestions() {
    try {
      const res = await fetch("/api/suggestions");
      const data = await res.json();
      suggestionsList.innerHTML = (data.suggestions || [])
        .map(
          (s) => `
          <button type="button" class="suggestion-chip" data-query="${escapeHtml(s.query)}">
            ${escapeHtml(s.label)}
          </button>
        `
        )
        .join("");
    } catch (_err) {
      suggestionsList.innerHTML = "";
    }
  }

  suggestionsList.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".suggestion-chip");
    if (!btn) return;
    queryInput.value = btn.dataset.query || "";
    askForm.requestSubmit();
  });

  async function openPassageModal(unitId) {
    modalTitle.textContent = "Đang tải đoạn tài liệu gốc...";
    modalSubtitle.textContent = unitId;
    modalBody.innerHTML = '<p class="panel-hint">Đang đọc dữ liệu từ Neo4j...</p>';
    passageModal.classList.remove("hidden");
    try {
      const res = await fetch(`/api/document/passage/${encodeURIComponent(unitId)}`);
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const doc = await res.json();
      modalTitle.textContent = doc.page_title || "Tài liệu gốc WikiCrop";
      modalSubtitle.textContent = `${doc.unit_id}${doc.section_path ? ` · Mục: ${doc.section_path}` : ""}`;
      const blocks = [];
      if (doc.prev_unit) {
        blocks.push(`
          <div class="passage-block">
            <div class="passage-label">Đoạn liền trước (${escapeHtml(doc.prev_unit.unit_id)})</div>
            <div class="excerpt-full-text">${escapeHtml(doc.prev_unit.clean_text || "")}</div>
          </div>
        `);
      }
      blocks.push(`
        <div class="passage-block is-current">
          <div class="passage-label">Đoạn đang trích xuất (${escapeHtml(doc.unit_id)})</div>
          <div class="excerpt-full-text">${escapeHtml(doc.clean_text || "")}</div>
        </div>
      `);
      if (doc.next_unit) {
        blocks.push(`
          <div class="passage-block">
            <div class="passage-label">Đoạn liền sau (${escapeHtml(doc.next_unit.unit_id)})</div>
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

  document.body.addEventListener("click", (ev) => {
    const moreBtn = ev.target.closest("[data-excerpts-action]");
    if (moreBtn) {
      const action = moreBtn.dataset.excerptsAction;
      if (action === "all") {
        visibleExcerptCount = currentExcerpts.length;
      } else {
        visibleExcerptCount = Math.min(currentExcerpts.length, visibleExcerptCount + 10);
      }
      renderVisibleExcerpts();
      return;
    }
    const passBtn = ev.target.closest(".btn-view-passage");
    if (passBtn) {
      openPassageModal(passBtn.dataset.unitId || "");
      return;
    }
    const entTarget = ev.target.closest("[data-entity-key]");
    if (entTarget) {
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

    const useLocalAi = Boolean(useAiToggle && !useAiToggle.disabled && useAiToggle.checked);
    const origBtnText = askSubmit.textContent;
    askSubmit.disabled = true;
    askSubmit.textContent = "Đang tìm...";
    qaResults.style.opacity = "0.45";
    qaStatus.className = "status-banner";
    qaStatus.textContent = useLocalAi
      ? "Đang chuẩn hóa bằng AI và truy vấn Neo4j..."
      : "Đang truy vấn Neo4j và đối chiếu trích xuất tài liệu gốc...";
    qaStatus.classList.remove("hidden");
    qaStatus.scrollIntoView({ behavior: "smooth", block: "nearest" });

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, use_local_ai: useLocalAi }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }

      qaStatus.classList.add("hidden");
      qaResults.classList.remove("hidden");

      const modeLabel = MODE_LABELS[data.mode_used] || data.mode_used || "auto";
      const effK = data.effective_top_k ? ` · Tự động (${data.effective_top_k} tài liệu)` : "";
      const aiTag = data.slm_used ? " · AI Local" : (!useLocalAi ? " · Tắt AI" : "");
      answerModeBadge.textContent = `${modeLabel}${effK}${aiTag}`;
      answerEntities.innerHTML = (data.entities || [])
        .map(
          (e) =>
            `<button type="button" class="chip chip-clickable" data-entity-key="${escapeHtml(e.entity_key || "")}">${escapeHtml(e.ten || e.entity_key)} <small>(${escapeHtml(e.label || "")})</small></button>`
        )
        .join("");

      if (data.refused) {
        answerBody.innerHTML = `<div class="refusal-box"><strong>Từ chối an toàn:</strong> ${escapeHtml(data.answer)}</div>`;
      } else {
        const paras = data.summary_paragraphs && data.summary_paragraphs.length
          ? data.summary_paragraphs
          : (data.answer_points || []);
        const proseHtml = paras.map((p) => `<p class="answer-para">${escapeHtml(p)}</p>`).join("");

        const specs = data.key_specs || [];
        let specsHtml = "";
        if (specs.length) {
          const subjects = new Set(specs.map((s) => s.subject || "").filter(Boolean));
          const multiSubject = subjects.size > 1;
          const headCols = multiSubject
            ? "<th>Đối tượng</th><th>Chỉ tiêu</th><th>Thông tin ghi nhận</th>"
            : "<th>Chỉ tiêu chính</th><th>Thông tin ghi nhận</th>";
          const rowsHtml = specs
            .map((s) => {
              const subjCell = multiSubject ? `<td><strong>${escapeHtml(s.subject)}</strong></td>` : "";
              return `<tr>${subjCell}<td>${escapeHtml(s.label)}</td><td>${escapeHtml(s.value)}</td></tr>`;
            })
            .join("");
          specsHtml = `
            <div class="specs-box">
              <div class="specs-title">Thông số &amp; Dữ kiện chính</div>
              <table class="specs-table">
                <thead><tr>${headCols}</tr></thead>
                <tbody>${rowsHtml}</tbody>
              </table>
            </div>
          `;
        }
        const normNotice =
          data.normalized_query &&
          data.normalized_query.trim().toLowerCase() !== query.trim().toLowerCase()
            ? `<p class="panel-hint" style="margin-bottom:8px">Câu hỏi chuẩn hóa: <em>${escapeHtml(data.normalized_query)}</em></p>`
            : "";
        answerBody.innerHTML =
          proseHtml || specsHtml
            ? `${normNotice}${proseHtml}${specsHtml}`
            : `${normNotice}<p class="answer-para">${escapeHtml(data.answer || "Chưa tìm thấy thông tin phù hợp trong kho tri thức.")}</p>`;
      }

      currentExcerpts = data.source_excerpts || [];
      visibleExcerptCount = Math.min(currentExcerpts.length, Math.max(6, Math.min(data.effective_top_k || 6, 12)));
      renderVisibleExcerpts();

      const rels = data.relationships || [];
      const primaryKey = data.primary_entity_key || (data.entities && data.entities[0] && data.entities[0].entity_key) || "";
      const focusKeys = (data.entities || []).slice(0, 4).map((e) => e.entity_key).filter(Boolean);
      renderGraphSvg(qaGraphCanvas, rels, primaryKey, {
        graphMode: data.graph_mode || "entity_focus",
        focusKeys,
      });

      const facts = data.facts || [];
      qaFactsList.innerHTML = facts.length
        ? facts.map((f) => `<div class="fact-row">${escapeHtml(f.formatted || f.fact_id)}</div>`).join("")
        : '<p class="panel-hint">Không có dữ kiện đa ngôi trực tiếp trong kết quả này.</p>';

      const comms = data.communities || [];
      qaEntitiesDetail.innerHTML = `
        <div class="chip-row" style="margin-bottom:12px">
          ${(data.entities || [])
            .map(
              (e) =>
                `<button type="button" class="chip chip-clickable" data-entity-key="${escapeHtml(e.entity_key || "")}">${escapeHtml(e.ten)} (${escapeHtml(e.label || "")})</button>`
            )
            .join("") || '<span class="panel-hint">Không có thực thể neo.</span>'}
        </div>
        ${
          comms.length
            ? comms
                .map(
                  (c) => `<div class="fact-row"><strong>${escapeHtml(c.tieu_de || c.community_key)}</strong><br>${escapeHtml(c.tom_tat || "")}</div>`
                )
                .join("")
            : ""
        }
      `;

      // Tự động mở tab có dữ liệu khi không có cạnh quan hệ trực tiếp
      const autoSubtab = rels.length
        ? "graph"
        : facts.length
          ? "facts"
          : (data.entities || []).length || comms.length
            ? "entities"
            : "graph";
      document.querySelectorAll(".subtab").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.subtab === autoSubtab);
      });
      document.querySelectorAll(".subtab-body").forEach((p) => {
        p.classList.toggle("is-active", p.id === `subtab-${autoSubtab}`);
      });
    } catch (err) {
      qaResults.classList.add("hidden");
      qaStatus.className = "status-banner is-error";
      qaStatus.textContent = `Lỗi: ${err.message}`;
      qaStatus.classList.remove("hidden");
    } finally {
      askSubmit.disabled = false;
      askSubmit.textContent = origBtnText;
      qaResults.style.opacity = "1";
    }
  });

  exploreForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const q = exploreInput.value.trim();
    if (!q) return;
    exploreResults.innerHTML = '<p class="panel-hint">Đang tìm trong Neo4j...</p>';
    try {
      const res = await fetch(`/api/explore/search?q=${encodeURIComponent(q)}&limit=12`);
      const data = await res.json();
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
    exploreDetail.classList.remove("hidden");
    exploreDetail.innerHTML = '<p class="panel-hint">Đang tải hồ sơ thực thể từ Neo4j...</p>';
    try {
      const res = await fetch(`/api/explore/entity/${encodeURIComponent(entityKey)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      const ent = data.entity || {};
      const taxHtml = (data.taxonomy || [])
        .map((t) => `<span class="chip">${escapeHtml(t.rank ? `${t.rank}: ` : "")}${escapeHtml(t.ten)}</span>`)
        .join("");
      const factsHtml = (data.facts || [])
        .map((f) => `<div class="fact-row">${escapeHtml(f.formatted || "")}</div>`)
        .join("");

      exploreDetail.innerHTML = `
        <div class="panel-header">
          <div class="panel-title-row">
            <h2>${escapeHtml(ent.ten || entityKey)}</h2>
            <span class="badge badge-emerald">${escapeHtml(ent.label || "")}</span>
          </div>
          <div class="panel-hint"><code>${escapeHtml(ent.entity_key || "")}</code>${ent.cach_goi && ent.cach_goi.length ? ` · Đồng nghĩa: ${escapeHtml(ent.cach_goi.join(", "))}` : ""}</div>
          ${ent.mo_ta ? `<p style="margin:8px 0 0">${escapeHtml(ent.mo_ta)}</p>` : ""}
          ${taxHtml ? `<div class="chip-row">${taxHtml}</div>` : ""}
        </div>

        <h3>Quan hệ 1 bước trên Neo4j</h3>
        <div id="explore-graph-canvas" class="graph-canvas" style="margin-bottom:16px"></div>

        <h3>Dữ kiện đa ngôi (${(data.facts || []).length})</h3>
        <div class="facts-list" style="margin-bottom:16px">${factsHtml || '<p class="panel-hint">Không có dữ kiện đa ngôi.</p>'}</div>

        <h3>Trích xuất từ tài liệu gốc</h3>
        <div class="excerpts-list">${renderExcerptsHtml(data.source_excerpts || [])}</div>
      `;
      renderGraphSvg(document.getElementById("explore-graph-canvas"), data.relationships || [], ent.entity_key || entityKey);
    } catch (err) {
      exploreDetail.innerHTML = `<div class="status-banner is-error">Lỗi tải thực thể: ${escapeHtml(err.message)}</div>`;
    }
  }

  loadHealth();
  loadSuggestions();
})();

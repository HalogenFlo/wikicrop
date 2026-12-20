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

  function renderGraphSvg(container, relationships) {
    if (!relationships || !relationships.length) {
      container.innerHTML = '<p class="panel-hint">Chưa có cạnh quan hệ đồ thị trực tiếp để vẽ sơ đồ.</p>';
      return;
    }
    const nodesMap = new Map();
    const edges = relationships.slice(0, 16);
    for (const r of edges) {
      if (r.src_key && !nodesMap.has(r.src_key)) {
        nodesMap.set(r.src_key, { key: r.src_key, name: r.src_name || r.src_key });
      }
      if (r.dst_key && !nodesMap.has(r.dst_key)) {
        nodesMap.set(r.dst_key, { key: r.dst_key, name: r.dst_name || r.dst_key });
      }
    }
    const nodes = Array.from(nodesMap.values());
    const width = 820;
    const height = Math.max(300, Math.min(460, 180 + nodes.length * 14));
    const cx = width / 2;
    const cy = height / 2;
    const rx = width * 0.36;
    const ry = height * 0.36;

    nodes.forEach((n, idx) => {
      if (idx === 0) {
        n.x = cx;
        n.y = cy;
      } else {
        const angle = ((idx - 1) / Math.max(1, nodes.length - 1)) * Math.PI * 2;
        n.x = cx + rx * Math.cos(angle);
        n.y = cy + ry * Math.sin(angle);
      }
    });

    const edgeSvg = edges
      .map((r) => {
        const s = nodesMap.get(r.src_key);
        const d = nodesMap.get(r.dst_key);
        if (!s || !d) return "";
        const mx = (s.x + d.x) / 2;
        const my = (s.y + d.y) / 2;
        return `
          <line x1="${s.x.toFixed(1)}" y1="${s.y.toFixed(1)}" x2="${d.x.toFixed(1)}" y2="${d.y.toFixed(1)}" stroke="#94a3b8" stroke-width="1.4" />
          <text x="${mx.toFixed(1)}" y="${(my - 4).toFixed(1)}" font-size="10" fill="#475569" text-anchor="middle">${escapeHtml(r.rel_type)}</text>
        `;
      })
      .join("");

    const nodeSvg = nodes
      .map((n, idx) => {
        const label = n.name.length > 26 ? `${n.name.slice(0, 24)}…` : n.name;
        const fill = idx === 0 ? "#0f766e" : "#ffffff";
        const textFill = idx === 0 ? "#ffffff" : "#18231e";
        const stroke = idx === 0 ? "#0f766e" : "#0f766e";
        const boxW = Math.max(96, Math.min(185, label.length * 7 + 18));
        return `
          <g class="svg-node" data-entity-key="${escapeHtml(n.key)}" style="cursor:pointer">
            <rect x="${(n.x - boxW / 2).toFixed(1)}" y="${(n.y - 14).toFixed(1)}" width="${boxW}" height="28" rx="14" fill="${fill}" stroke="${stroke}" stroke-width="1.5" />
            <text x="${n.x.toFixed(1)}" y="${(n.y + 4).toFixed(1)}" font-size="11.5" font-weight="600" fill="${textFill}" text-anchor="middle">${escapeHtml(label)}</text>
          </g>
        `;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Sơ đồ quan hệ đồ thị tri thức">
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

    const origBtnText = askSubmit.textContent;
    askSubmit.disabled = true;
    askSubmit.textContent = "Đang tìm...";
    qaResults.style.opacity = "0.45";
    qaStatus.className = "status-banner";
    qaStatus.textContent = "Đang truy vấn Neo4j và đối chiếu trích xuất tài liệu gốc...";
    qaStatus.classList.remove("hidden");
    qaStatus.scrollIntoView({ behavior: "smooth", block: "nearest" });

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }

      qaStatus.classList.add("hidden");
      qaResults.classList.remove("hidden");

      const modeLabel = MODE_LABELS[data.mode_used] || data.mode_used || "auto";
      const effK = data.effective_top_k ? ` · Tự động (${data.effective_top_k} tài liệu)` : "";
      const aiTag = data.slm_used ? " · AI Local" : "";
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
      renderGraphSvg(qaGraphCanvas, rels);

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
      renderGraphSvg(document.getElementById("explore-graph-canvas"), data.relationships || []);
    } catch (err) {
      exploreDetail.innerHTML = `<div class="status-banner is-error">Lỗi tải thực thể: ${escapeHtml(err.message)}</div>`;
    }
  }

  loadHealth();
  loadSuggestions();
})();

/* WHT-HTO Studio v4.5 — Interactive Guide, Flowchart, Easy API Docs & Solver Setup Wizard
 * Classic script (window.WHTGuideWizard) — zero CORS errors on file:// standalone HTML.
 */
(function () {
  "use strict";

  const _esc = (v) =>
    String(v ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");

  const _copyText = async (text, notify) => {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      if (notify) notify("코드를 클립보드에 복사했습니다.", "success");
    } catch (_err) {
      if (notify) notify("복사 실패 — 코드 영역을 직접 선택해 복사하세요.", "warn");
    }
  };

  function buildFlowchartSvg(selectedId) {
    const nodeBox = (id, x, y, w, h, title, sub, color) => {
      const sel = id === selectedId;
      return `<g class="fc-node ${sel ? "active" : ""}" data-fc-id="${id}" style="cursor:pointer">
        <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="9" fill="${sel ? color : "var(--card)"}" fill-opacity="${sel ? "0.22" : "1"}" stroke="${sel ? color : "var(--border)"}" stroke-width="${sel ? "2.4" : "1.3"}"/>
        <text x="${x + w / 2}" y="${y + h * 0.42}" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="700">${_esc(title)}</text>
        <text x="${x + w / 2}" y="${y + h * 0.74}" text-anchor="middle" fill="var(--muted)" font-size="9.5">${_esc(sub)}</text>
      </g>`;
    };

    const arrow = (x1, y1, x2, y2, lbl, lx, ly) => {
      const lTag = lbl
        ? `<text x="${lx}" y="${ly}" text-anchor="middle" fill="var(--muted)" font-size="8.8" font-weight="600">${_esc(lbl)}</text>`
        : "";
      return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(--muted)" stroke-width="1.3" marker-end="url(#fcArr)"/>${lTag}`;
    };

    return `<svg viewBox="0 0 760 440" class="fc-svg" role="img" aria-label="WHT-HTO 이원 Smart Auto-Router 플로우차트">
      <defs>
        <marker id="fcArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted)"/>
        </marker>
      </defs>

      <!-- Layer bands -->
      <rect x="8" y="8" width="744" height="68" rx="10" fill="var(--surface)" fill-opacity="0.35"/>
      <text x="20" y="25" fill="var(--accent)" font-size="9.5" font-weight="700">LAYER 0 · 문제 진단 &amp; 보호 가드</text>
      <rect x="8" y="86" width="744" height="84" rx="10" fill="var(--surface)" fill-opacity="0.25"/>
      <text x="20" y="103" fill="var(--accent)" font-size="9.5" font-weight="700">LAYER 1 · 이원 자동 임계치 판단 (v3.30.0)</text>
      <rect x="8" y="180" width="744" height="106" rx="10" fill="var(--surface)" fill-opacity="0.35"/>
      <text x="20" y="197" fill="var(--accent)" font-size="9.5" font-weight="700">LAYER 2 · 정밀 물리 솔버 주 엔진 (auto가 선택하는 안전 경로)</text>
      <rect x="8" y="296" width="744" height="66" rx="10" fill="var(--surface)" fill-opacity="0.25"/>
      <text x="20" y="313" fill="var(--ok)" font-size="9.5" font-weight="700">LAYER 3 · 직교 결합 옵션 레이어 (PCG · TD 위에 조합)</text>
      <rect x="8" y="372" width="744" height="60" rx="10" fill="var(--surface)" fill-opacity="0.35"/>
      <text x="20" y="389" fill="var(--warn)" font-size="9.5" font-weight="700">LAYER 4 · 특화 / 연구 / 파라메트릭 트랙 (수동 선택 또는 ≥10회 탐색)</text>

      <!-- Nodes -->
      ${nodeBox("input_start", 55, 30, 250, 38, "문제 입력 (auto 시작)", "모델 · 격자 · 하중 · 제약 자동 점검", "#38bdf8")}
      ${nodeBox("guard_direct", 405, 30, 290, 38, "보호 가드 (직접해 필수?)", "Beyond-ESL · Free-Free · 응력/고유치 · Tet4", "#f59e0b")}

      ${nodeBox("crossover", 180, 108, 390, 50, "이원 크로스오버 임계치 (DoF)", "PyPARDISO ON: 50,000 DoF  |  SuperLU / CUDA: 6,000 DoF", "#38bdf8")}

      ${nodeBox("track_fem", 26, 208, 215, 62, "Track FEM (직접해)", "PyPARDISO mtype=2 → SuperLU\nIoU 100% · <50k TO 최속", "#a855f7")}
      ${nodeBox("track_pcg_bj", 272, 208, 215, 62, "Track A+PC+RB (BJ)", "Block-Jacobi · 0 B 3D K\n홀수/고종횡비/메모리 최소", "#22c55e")}
      ${nodeBox("track_pcg_gmg", 518, 208, 215, 62, "Track A+PC+RB (GMG)", "O(N) 다중격자 · Level 0 0 B K\n≥16k CPU / ≥10k CUDA 짝수 격자", "#06b6d4")}

      ${nodeBox("opt_itd", 110, 316, 245, 38, "+ITD 침지 경계 (누설 0.0)", "CAD 서브셀 · 비평면 롤러 · SPCD 자동 ON", "#22c55e")}
      ${nodeBox("opt_pcrb", 405, 316, 255, 38, "+PC+RB (예측-보정 + Deflated RB)", "사전학습 0초 · PCG 반복 ~48% 절감", "#22c55e")}

      ${nodeBox("track_td", 26, 388, 220, 36, "Track A (TD · 1D PGD)", "≥42k 단일탄성 0.40s / 1.5 MB", "#f59e0b")}
      ${nodeBox("track_b", 272, 388, 220, 36, "Track B (INN-TD 시드)", "10회+ 반복 탐색 (Zero-Shot 금지)", "#f59e0b")}
      ${nodeBox("track_c", 518, 388, 220, 36, "Track C (4D/5D A Priori)", "기구 치수 FE 전용 (SIMP 불가)", "#f59e0b")}

      <!-- Edges -->
      ${arrow(305, 49, 405, 49, "진단", 355, 43)}
      ${arrow(550, 68, 160, 208, "예 (안전)", 320, 92)}
      ${arrow(470, 68, 375, 108, "아니오", 455, 86)}
      ${arrow(260, 158, 134, 208, "< 임계치 / 다중하중", 160, 185)}
      ${arrow(375, 158, 380, 208, "≥ 임계 (소/홀수/BJ)", 380, 185)}
      ${arrow(495, 158, 624, 208, "≥ 임계 & GMG 적합", 595, 185)}
      ${arrow(379, 270, 232, 316, "", 0, 0)}
      ${arrow(625, 270, 532, 316, "", 0, 0)}
      ${arrow(515, 270, 265, 316, "", 0, 0)}
      ${arrow(400, 270, 505, 316, "", 0, 0)}
    </svg>`;
  }

  function init(opts) {
    const D = window.WHT_STUDIO_DATA;
    if (!D) return null;

    const modal = document.getElementById("guideHubModal");
    if (!modal) return null;

    const getStudioState = opts.getStudioState || (() => ({}));
    const applyStudioSettings = opts.applyStudioSettings || (() => {});
    const notify = opts.notify || (() => {});
    const isBackendOnline = opts.isBackendOnline || (() => false);
    const fetchWizard = opts.fetchWizardRecommendation || null;
    const fetchReports = opts.fetchPortalReports || null;
    let allReportsCache = null;
    let reportCat = "all";

    let activeTab = "wizard";
    let selectedFcId = "crossover";
    let lastWizardResult = null;

    const renderTabVisibility = () => {
      modal.querySelectorAll(".gh-tab").forEach((b) => {
        b.classList.toggle("active", b.dataset.ghTab === activeTab);
      });
      modal.querySelectorAll(".gh-pane").forEach((p) => {
        p.classList.toggle("active", p.id === `ghPane_${activeTab}`);
      });
    };

    const renderWizardResult = (res) => {
      lastWizardResult = res;
      const box = document.getElementById("wizResultBox");
      if (!box || !res) return;
      const srcBadge = res.source === "backend_live"
        ? `<span class="badge PASS">실시간 PC 진단</span>`
        : `<span class="badge WARN">오프라인 계산</span>`;
      const sumHtml = (res.plain_summary || []).map((line) => `<li>${_esc(line)}</li>`).join("");
      const cavHtml = (res.caveats || []).length
        ? `<div class="wiz-caveats"><b>⚠ 알아두세요:</b><ul>${res.caveats.map((c) => `<li>${_esc(c)}</li>`).join("")}</ul></div>`
        : "";
      const linkHtml = (res.portal_links || [])
        .map((lk) => `<a class="ghost wiz-link" href="${_esc(D.resolvePortalHref(lk.href))}" target="_blank" rel="noopener">📄 ${_esc(lk.label)}</a>`)
        .join("");

      box.innerHTML = `
        <div class="wiz-rec-head">
          <div>
            <div class="hint" style="margin-bottom:2px">추천 결과</div>
            <div class="wiz-rec-title">${_esc(res.recommended_label)}</div>
          </div>
          ${srcBadge}
        </div>
        <ul class="wiz-sum-list">${sumHtml}</ul>
        ${cavHtml}
        <div class="wiz-actions">
          <button type="button" class="primary" id="btnWizApply">✨ 이 설정 Studio에 바로 적용</button>
          <button type="button" class="ghost" id="btnWizCopyCode">📋 Python 코드 복사</button>
        </div>
        <pre class="code-block mt6"><code>${_esc(res.python_snippet || "")}</code></pre>
        <div class="wiz-links">${linkHtml}</div>
      `;

      const bApply = document.getElementById("btnWizApply");
      if (bApply) {
        bApply.onclick = () => {
          applyStudioSettings(res.studio_settings || {});
          close();
          notify(`위저드 추천 적용 완료: ${res.recommended_label}`, "success");
        };
      }
      const bCopy = document.getElementById("btnWizCopyCode");
      if (bCopy) {
        bCopy.onclick = () => _copyText(res.python_snippet || "", notify);
      }
    };

    const runWizard = async () => {
      const btn = document.getElementById("btnRunWizard");
      if (btn) btn.disabled = true;
      const ans = {
        goal: modal.querySelector('input[name="wizGoal"]:checked')?.value || "static_to",
        nx: Math.max(3, parseInt(document.getElementById("wizNx")?.value || "24", 10)),
        ny: Math.max(2, parseInt(document.getElementById("wizNy")?.value || "8", 10)),
        nz: Math.max(2, parseInt(document.getElementById("wizNz")?.value || "10", 10)),
        mesh_type: document.getElementById("wizMeshType")?.value || "structured_h8",
        memory_concern: Boolean(document.getElementById("wizMemConcern")?.checked),
        has_cad_or_nonplanar_bc: Boolean(document.getElementById("wizCadBc")?.checked),
        has_spcd: Boolean(document.getElementById("wizSpcd")?.checked),
        has_stress_or_freq: Boolean(document.getElementById("wizStressFreq")?.checked),
        is_free_free: Boolean(document.getElementById("wizFreeFree")?.checked),
        use_beyond_esl: Boolean(document.getElementById("wizBeyondEsl")?.checked),
        priority: modal.querySelector('input[name="wizPriority"]:checked')?.value || "auto_safe",
        assume_pardiso: Boolean(document.getElementById("wizAssumePardiso")?.checked),
      };
      try {
        if (isBackendOnline() && fetchWizard) {
          const live = await fetchWizard(ans);
          renderWizardResult(live);
        } else {
          renderWizardResult(D.computeOfflineWizardRecommendation(ans));
        }
      } catch (_err) {
        renderWizardResult(D.computeOfflineWizardRecommendation(ans));
        notify("백엔드 진단 실패 — 오프라인 기준으로 추천했습니다.", "warn");
      } finally {
        if (btn) btn.disabled = false;
      }
    };

    const renderFlowchartTab = () => {
      const canvas = document.getElementById("fcCanvasWrap");
      const detail = document.getElementById("fcDetailBox");
      if (canvas) {
        canvas.innerHTML = buildFlowchartSvg(selectedFcId);
        canvas.querySelectorAll(".fc-node").forEach((el) => {
          el.onclick = () => {
            selectedFcId = el.getAttribute("data-fc-id") || "crossover";
            renderFlowchartTab();
          };
        });
      }
      if (detail) {
        const info = D.FLOWCHART_NODES[selectedFcId] || D.FLOWCHART_NODES.crossover;
        detail.innerHTML = `
          <div class="badge INFO" style="margin-bottom:6px">${_esc(info.badge)}</div>
          <h3>${_esc(info.title)}</h3>
          <div class="hint" style="margin-bottom:8px">${_esc(info.subtitle)}</div>
          <p class="fc-p"><b>쉬운 비유:</b> ${_esc(info.analogy)}</p>
          <p class="fc-p"><b>언제 쓰나요?</b> ${_esc(info.whenToUse)}</p>
          <p class="fc-p"><b>대표 실측:</b> ${_esc(info.metrics)}</p>
          <pre class="code-block mt6"><code>${_esc(info.apiSnippet)}</code></pre>
          <div class="wiz-actions mt6">
            <button type="button" class="primary" id="btnFcApply">✨ Studio에 적용</button>
            <button type="button" class="ghost" id="btnFcCopy">📋 복사</button>
          </div>
        `;
        const bA = document.getElementById("btnFcApply");
        if (bA) {
          bA.onclick = () => {
            applyStudioSettings(info.studioSettings || {});
            close();
            notify(`플로우차트 설정 적용: ${info.title}`, "success");
          };
        }
        const bC = document.getElementById("btnFcCopy");
        if (bC) bC.onclick = () => _copyText(info.apiSnippet, notify);
      }
    };

    const renderGlossary = (filterText = "") => {
      const grid = document.getElementById("glossaryGrid");
      if (!grid) return;
      const q = String(filterText || "").trim().toLowerCase();
      const items = D.GLOSSARY_ITEMS.filter(
        ([t, d]) => !q || t.toLowerCase().includes(q) || d.toLowerCase().includes(q)
      );
      grid.innerHTML = items
        .map(([term, desc]) => `<div class="glossary-card"><strong>${_esc(term)}</strong><span>${_esc(desc)}</span></div>`)
        .join("");
    };

    const renderApiTab = () => {
      const liveCode = document.getElementById("livePythonCode");
      if (liveCode) {
        liveCode.textContent = D.generateLivePythonCode(getStudioState());
      }
      const list = document.getElementById("apiRecipesList");
      if (list && !list.dataset.built) {
        list.dataset.built = "1";
        list.innerHTML = D.API_RECIPES.map(
          (r) => `
          <article class="api-card">
            <div class="api-card-head">
              <h3>${_esc(r.title)}</h3>
              <button type="button" class="ghost btn-copy-recipe" data-rid="${_esc(r.id)}">📋 복사</button>
            </div>
            <p class="hint" style="margin:2px 0 6px">${_esc(r.desc)}</p>
            <pre class="code-block"><code>${_esc(r.code)}</code></pre>
          </article>`
        ).join("");
        list.querySelectorAll(".btn-copy-recipe").forEach((b) => {
          b.onclick = () => {
            const rec = D.API_RECIPES.find((x) => x.id === b.dataset.rid);
            if (rec) _copyText(rec.code, notify);
          };
        });
      }
    };

    const renderReportBrowserList = () => {
      const listEl = document.getElementById("repBrowserList");
      if (!listEl) return;
      const q = String(document.getElementById("repSearchInput")?.value || "").trim().toLowerCase();
      const rows = (allReportsCache || D.OFFLINE_ALL_REPORTS || []).filter((r) => {
        if (reportCat === "quickstart") {
          if (r.category !== "quickstart" && r.category !== "index") return false;
        } else if (reportCat !== "all" && r.category !== reportCat) {
          return false;
        }
        if (q && !String(r.title || "").toLowerCase().includes(q) && !String(r.url || "").toLowerCase().includes(q)) return false;
        return true;
      });
      const countEl = document.getElementById("repCountLbl");
      if (countEl) countEl.textContent = `${rows.length}개 리포트 표시 중`;
      listEl.innerHTML = rows
        .map(
          (lk) =>
            `<a class="bd-link-card" href="${_esc(D.resolvePortalHref(lk.url))}" target="_blank" rel="noopener">`
            + `<strong>↗ ${_esc(lk.title)}</strong>`
            + `<span class="hint">${_esc(lk.category_label || lk.category)} · ${_esc(lk.url)}</span>`
            + `</a>`
        )
        .join("") || `<div class="hint" style="padding:12px">조건에 맞는 리포트가 없습니다.</div>`;
    };

    const loadAllReports = async () => {
      if (allReportsCache) {
        renderReportBrowserList();
        return;
      }
      if (isBackendOnline() && fetchReports) {
        try {
          const data = await fetchReports();
          if (Array.isArray(data?.reports) && data.reports.length > 0) {
            allReportsCache = data.reports;
          }
        } catch (_e) {
          allReportsCache = null;
        }
      }
      if (!allReportsCache) allReportsCache = D.OFFLINE_ALL_REPORTS || [];
      renderReportBrowserList();
    };

    const renderBenchmarkTab = () => {
      const box = document.getElementById("benchDigestWrap");
      if (!box) return;
      if (!box.dataset.built) {
        box.dataset.built = "1";
        const bd = D.BENCHMARK_DIGEST;
        const cats = [
          ["all", "전체 (60)"],
          ["stage0", "Stage 0 (H01~17)"],
          ["stage1", "Stage 1 (S01~15)"],
          ["stage2", "Stage 2 (D01~07)"],
          ["stage_p", "Stage P (P01~12)"],
          ["stage_t", "Stage T (T01~06·RB)"],
          ["quickstart", "QS/통합"],
        ];
        box.innerHTML = `
          <div class="bd-kpi-grid">
            ${bd.kpis.map((k) => `<div class="bd-kpi"><div class="hint">${_esc(k.label)}</div><div class="bd-kpi-val">${_esc(k.val)}</div><div class="hint">${_esc(k.note)}</div></div>`).join("")}
          </div>
          <h3 class="bd-h3">1. 격자 크기별 속도 · 메모리 역전표 (실측 FP64)</h3>
          <div class="esl-wrap">
            <table class="cmp-table">
              <thead><tr><th style="text-align:left">격자 (DoF)</th><th>문제</th><th>PyPARDISO / FEM</th><th>GMG (Gal-V)</th><th>BJ-PCG</th><th>TD-Bal (v3.29)</th></tr></thead>
              <tbody>${bd.scalingRows.map((r) => `<tr>${r.map((c, i) => `<td style="${i === 0 ? "text-align:left;font-weight:600" : ""}">${_esc(c)}</td>`).join("")}</tr>`).join("")}</tbody>
            </table>
          </div>
          <h3 class="bd-h3">2. 주요 솔버 한눈에 비교 (13-Track 요약)</h3>
          <div class="esl-wrap">
            <table class="cmp-table">
              <thead><tr><th style="text-align:left">솔버</th><th>3D K</th><th>IoU</th><th>ΔC%</th><th style="text-align:left">언제 쓰면 좋은지 (쉬운 정리)</th></tr></thead>
              <tbody>${bd.trackSummaryRows.map((r) => `<tr>${r.map((c, i) => `<td style="${i === 0 || i === 4 ? "text-align:left" : ""}">${_esc(c)}</td>`).join("")}</tr>`).join("")}</tbody>
            </table>
          </div>
          <h3 class="bd-h3">3. 전체 벤치마크 HTML 리포트 브라우저 (<span id="repCountLbl">로딩 중...</span>)</h3>
          <div class="rep-toolbar">
            <div class="rep-filter-bar" id="repFilterBar">
              ${cats.map(([k, lbl]) => `<button type="button" class="rep-cat-btn ${k === "all" ? "active" : ""}" data-rcat="${k}">${_esc(lbl)}</button>`).join("")}
            </div>
            <input id="repSearchInput" type="search" placeholder="리포트 검색 (예: L-브래킷, H17, D03, CMS)..." style="max-width:250px" />
          </div>
          <div class="bd-link-grid" id="repBrowserList"></div>
        `;
        box.querySelectorAll(".rep-cat-btn").forEach((b) => {
          b.onclick = () => {
            const raw = b.dataset.rcat || "all";
            reportCat = raw;
            box.querySelectorAll(".rep-cat-btn").forEach((x) => x.classList.toggle("active", x === b));
            renderReportBrowserList();
          };
        });
        const rSearch = document.getElementById("repSearchInput");
        if (rSearch) rSearch.oninput = renderReportBrowserList;
      }
      loadAllReports();
    };

    const syncWizardMeshFromStudio = () => {
      const st = getStudioState();
      if (document.getElementById("wizNx") && st.nx) document.getElementById("wizNx").value = st.nx;
      if (document.getElementById("wizNy") && st.ny) document.getElementById("wizNy").value = st.ny;
      if (document.getElementById("wizNz") && st.nz) document.getElementById("wizNz").value = st.nz;
    };

    const open = (tab = "wizard") => {
      activeTab = tab;
      modal.classList.add("open");
      modal.setAttribute("aria-hidden", "false");
      renderTabVisibility();
      if (tab === "wizard") {
        syncWizardMeshFromStudio();
        if (!lastWizardResult) runWizard();
      } else if (tab === "flowchart") {
        renderFlowchartTab();
        renderGlossary(document.getElementById("glossarySearch")?.value || "");
      } else if (tab === "api") {
        renderApiTab();
      } else if (tab === "bench") {
        renderBenchmarkTab();
      }
    };

    const close = () => {
      modal.classList.remove("open");
      modal.setAttribute("aria-hidden", "true");
    };

    modal.querySelectorAll(".gh-tab").forEach((btn) => {
      btn.onclick = () => open(btn.dataset.ghTab || "wizard");
    });
    const btnClose = document.getElementById("btnCloseGuideHub");
    if (btnClose) btnClose.onclick = close;
    modal.addEventListener("click", (e) => {
      if (e.target === modal) close();
    });

    const btnRunWiz = document.getElementById("btnRunWizard");
    if (btnRunWiz) btnRunWiz.onclick = runWizard;
    const btnSyncMesh = document.getElementById("btnWizSyncMesh");
    if (btnSyncMesh) {
      btnSyncMesh.onclick = () => {
        syncWizardMeshFromStudio();
        runWizard();
      };
    }
    const gSearch = document.getElementById("glossarySearch");
    if (gSearch) gSearch.oninput = () => renderGlossary(gSearch.value);

    const btnRefreshLive = document.getElementById("btnRefreshLiveCode");
    if (btnRefreshLive) btnRefreshLive.onclick = renderApiTab;
    const btnCopyLive = document.getElementById("btnCopyLiveCode");
    if (btnCopyLive) {
      btnCopyLive.onclick = () => _copyText(document.getElementById("livePythonCode")?.textContent || "", notify);
    }

    const btnOpenWiz = document.getElementById("btnOpenWizard");
    if (btnOpenWiz) btnOpenWiz.onclick = () => open("wizard");
    const btnOpenGuide = document.getElementById("btnOpenGuide");
    if (btnOpenGuide) btnOpenGuide.onclick = () => open("api");
    const btnOpenReports = document.getElementById("btnOpenReports");
    if (btnOpenReports) btnOpenReports.onclick = () => open("bench");
    const btnWizInline = document.getElementById("btnInlineWizard");
    if (btnWizInline) btnWizInline.onclick = () => open("wizard");
    const btnFcInline = document.getElementById("btnInlineFlowchart");
    if (btnFcInline) btnFcInline.onclick = () => open("flowchart");

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal.classList.contains("open")) close();
    });

    return { open, close, runWizard };
  }

  window.WHTGuideWizard = { init };
})();

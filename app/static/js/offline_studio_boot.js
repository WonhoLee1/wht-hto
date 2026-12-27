/* WHT-HTO Studio v4.5 — Standalone Offline HTML Boot (for file:// double-click or no-backend static host)
 * Runs ONLY if ESM main.js did not boot (e.g., browser blocks module imports over file://).
 */
(function () {
  "use strict";

  const _bootOffline = () => {
    if (window.__WHT_ESM_BOOTED__ || window.__WHT_OFFLINE_BOOTED__) return;
    const D = window.WHT_STUDIO_DATA;
    if (!D) return;
    window.__WHT_OFFLINE_BOOTED__ = true;

    const $ = (id) => document.getElementById(id);
    const toast = (msg, kind = "info") => {
      const box = $("toastContainer");
      if (!box) return;
      const el = document.createElement("div");
      el.className = `toast ${kind}`;
      el.textContent = msg;
      box.appendChild(el);
      setTimeout(() => el.remove(), 4200);
    };

    // Show offline status bar & rewrite /portal/ links to relative ../../outputs/
    const offBar = $("offlineModeBar");
    if (offBar) offBar.classList.add("show");
    document.querySelectorAll('a[href^="/portal/"]').forEach((a) => {
      a.setAttribute("href", D.resolvePortalHref(a.getAttribute("href")));
    });

    // Hide CDN warning banner; render our interactive 2D-projected 3D Canvas instead
    const offBanner = $("offlineBanner");
    if (offBanner) offBanner.classList.remove("show");

    const state = {
      model: D.OFFLINE_MODELS[0],
      yaw: -0.68,
      pitch: 0.42,
      zoom: 1.0,
    };

    const getFormState = () => {
      const m = state.model || D.OFFLINE_MODELS[0];
      const nx = Math.max(3, parseInt($("meshNx")?.value || m.nx, 10));
      const ny = Math.max(2, parseInt($("meshNy")?.value || m.ny, 10));
      const nz = Math.max(2, parseInt($("meshNz")?.value || m.nz, 10));
      return {
        model: m,
        nx,
        ny,
        nz,
        analysisType: $("analysisType")?.value || "static",
        volFrac: parseFloat($("volFrac")?.value || m.default_vol_frac),
        nIter: parseInt($("nIter")?.value || "20", 10),
        E_mpa: parseFloat($("eMpa")?.value || "70000"),
        nu: parseFloat($("nuVal")?.value || "0.33"),
        rhoKg: parseFloat($("rhoKg")?.value || "2700"),
        optimizer: $("optimizer")?.value || "nlopt_mma",
        solverMode: $("solverMode")?.value || "auto",
        preconditioner: $("preconditioner")?.value || "auto",
        itdBcMode: $("itdBcMode")?.value || "auto",
        chkPcRb: Boolean($("chkPcRb")?.checked),
        pgdPreset: $("pgdPreset")?.value || "balanced",
        dynamicMethod: $("dynamicMethod")?.value || "esl",
        dynamicSource: $("dynSource")?.value || m.default_profile,
        symmetry: $("symCyclic")?.checked ? "cyclic" : ($("symY")?.checked ? "1-pln-y" : "none"),
        processConstraint: document.querySelector(".grp1-chk:checked")?.value || "none",
        mindimVoxels: $("chkMindim")?.checked ? parseInt($("mindimVoxels")?.value || "1", 10) : 1,
        minFreqHz: $("chkMinFreq")?.checked ? parseFloat($("minFreqHz")?.value || "80") : null,
        maxStressMpa: $("chkMaxStress")?.checked ? parseFloat($("maxStressMpa")?.value || "250") : null,
      };
    };

    const updateMeshStats = () => {
      const s = getFormState();
      const total = s.nx * s.ny * s.nz;
      const nDof = 3 * (s.nx + 1) * (s.ny + 1) * (s.nz + 1);
      const estMb = D.estimateMemoryMb("fem", nDof, total, s.nx, s.ny, s.nz, true);
      if ($("meshInfo")) {
        $("meshInfo").innerHTML = `<span><b>${total.toLocaleString()}</b> 복셀</span><span><b>${nDof.toLocaleString()}</b> DoF</span><span><b>~${estMb.toFixed(1)}</b> MB</span>`;
      }
      if ($("autoRouterLiveText")) {
        const plan = D.computeOfflineWizardRecommendation({
          goal: s.analysisType === "dynamic" ? "dynamic_to" : "static_to",
          nx: s.nx, ny: s.ny, nz: s.nz,
          priority: s.solverMode === "auto" ? "auto_safe" : "low_memory",
          assume_pardiso: true,
        });
        $("autoRouterLiveText").textContent = `${plan.recommended_label} · 임계 50,000 DoF (PyPARDISO 가정)`;
      }
    };

    // Interactive 2D-projected 3D Canvas Preview (no WebGL/Three.js required!)
    const vp = $("viewport");
    const cv = document.createElement("canvas");
    cv.className = "offline-canvas";
    if (vp) vp.insertBefore(cv, vp.firstChild);

    const drawCanvas = () => {
      if (!vp || !cv) return;
      const w = Math.max(vp.clientWidth, 100);
      const h = Math.max(vp.clientHeight, 100);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      cv.width = w * dpr;
      cv.height = h * dpr;
      cv.style.width = `${w}px`;
      cv.style.height = `${h}px`;
      const ctx = cv.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      ctx.fillStyle = isLight ? "#eef2f7" : "#0a101b";
      ctx.fillRect(0, 0, w, h);

      const m = state.model;
      const Lx = m.Lx || 300, Ly = m.Ly || 80, Lz = m.Lz || 100;
      const maxDim = Math.max(Lx, Ly, Lz);
      const scale = (Math.min(w, h) * 0.56 * state.zoom) / maxDim;
      const cyw = Math.cos(state.yaw), syw = Math.sin(state.yaw);
      const cph = Math.cos(state.pitch), sph = Math.sin(state.pitch);
      const cx0 = w * 0.5, cy0 = h * 0.52;

      const proj = (x, y, z) => {
        const px = x - Lx * 0.5;
        const x1 = px * cyw - y * syw;
        const y1 = px * syw + y * cyw;
        const z2 = z * cph - y1 * sph;
        return [cx0 + x1 * scale, cy0 - z2 * scale];
      };

      // Subtle axes grid
      ctx.strokeStyle = isLight ? "rgba(15,23,42,0.08)" : "rgba(148,163,184,0.10)";
      ctx.lineWidth = 1;
      for (let g = -4; g <= 4; g++) {
        const a = proj((g / 4) * Lx * 0.5 + Lx * 0.5, -Ly * 1.1, -Lz * 0.52);
        const b = proj((g / 4) * Lx * 0.5 + Lx * 0.5, Ly * 1.1, -Lz * 0.52);
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }

      // Draw box wireframe (plus L-bracket cutout hint)
      const hx = Lx, hy = Ly * 0.5, hz = Lz * 0.5;
      const pts = [
        proj(0, -hy, -hz), proj(hx, -hy, -hz), proj(hx, hy, -hz), proj(0, hy, -hz),
        proj(0, -hy, hz),  proj(hx, -hy, hz),  proj(hx, hy, hz),  proj(0, hy, hz),
      ];
      const drawFace = (idxs, fill, stroke) => {
        ctx.beginPath();
        ctx.moveTo(pts[idxs[0]][0], pts[idxs[0]][1]);
        for (let k = 1; k < idxs.length; k++) ctx.lineTo(pts[idxs[k]][0], pts[idxs[k]][1]);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      };
      const strokeC = isLight ? "rgba(2,132,199,0.75)" : "rgba(56,189,248,0.72)";
      const fillC = isLight ? "rgba(2,132,199,0.11)" : "rgba(56,189,248,0.12)";
      [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5]].forEach((f) => drawFace(f, fillC, strokeC));
      // Fixed support plane (x=0) highlighted in cyan/teal
      drawFace([0, 3, 7, 4], "rgba(6,182,212,0.34)", "#06b6d4");

      // Load force arrow at x=Lx
      const f = m.default_force_N || [0, 0, -1000];
      const fNorm = Math.hypot(f[0], f[1], f[2]) || 1;
      const aLen = maxDim * 0.34;
      const p0 = proj(Lx, 0, 0);
      const p1 = proj(Lx + (f[0] / fNorm) * aLen, (f[1] / fNorm) * aLen, (f[2] / fNorm) * aLen);
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
      ctx.fillStyle = "#ef4444";
      ctx.beginPath(); ctx.arc(p1[0], p1[1], 4.5, 0, Math.PI * 2); ctx.fill();

      if ($("hud")) {
        const s = getFormState();
        $("hud").innerHTML = `<b>[독립 HTML 프리뷰] ${m.id} · ${m.name}</b> — ${s.nx}×${s.ny}×${s.nz} (${(3 * (s.nx + 1) * (s.ny + 1) * (s.nz + 1)).toLocaleString()} DoF) · 드래그 회전 / 휠 줌`;
      }
    };

    let dragging = false, lx = 0, ly = 0;
    cv.addEventListener("pointerdown", (e) => { dragging = true; lx = e.clientX; ly = e.clientY; });
    window.addEventListener("pointerup", () => { dragging = false; });
    window.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      state.yaw += (e.clientX - lx) * 0.008;
      state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + (e.clientY - ly) * 0.008));
      lx = e.clientX; ly = e.clientY;
      drawCanvas();
    });
    cv.addEventListener("wheel", (e) => {
      e.preventDefault();
      state.zoom = Math.max(0.4, Math.min(2.6, state.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
      drawCanvas();
    }, { passive: false });
    window.addEventListener("resize", drawCanvas);

    // Populate model selector with categorized optgroups
    const sel = $("modelSelect");
    if (sel) {
      const groups = [
        ["정하중 기본 (M01~M04)", D.OFFLINE_MODELS.filter((m) => m.category === "static" && m.geometry_kind === "box")],
        ["동하중 70 kgf MBD (M05~M08)", D.OFFLINE_MODELS.filter((m) => m.category === "dynamic")],
        ["고해상도 S10~S15 (M09~M14)", D.OFFLINE_MODELS.filter((m) => m.geometry_kind !== "box")],
      ];
      sel.innerHTML = groups.map(([lbl, items]) =>
        `<optgroup label="${lbl}">${items.map((m) => `<option value="${m.id}">${m.id} — ${m.name}</option>`).join("")}</optgroup>`
      ).join("");
      sel.value = "M01";
      sel.onchange = () => {
        const m = D.OFFLINE_MODELS.find((x) => x.id === sel.value) || D.OFFLINE_MODELS[0];
        state.model = m;
        if ($("modelDesc")) $("modelDesc").textContent = m.description;
        if ($("meshNx")) $("meshNx").value = m.nx;
        if ($("meshNy")) $("meshNy").value = m.ny;
        if ($("meshNz")) $("meshNz").value = m.nz;
        if ($("volFrac")) $("volFrac").value = m.default_vol_frac;
        if ($("rhoInit")) $("rhoInit").value = Number(m.default_vol_frac).toFixed(2);
        updateMeshStats();
        drawCanvas();
      };
      if ($("modelDesc")) $("modelDesc").textContent = state.model.description;
    }

    const dsel = $("dynSource");
    if (dsel) {
      dsel.innerHTML = D.OFFLINE_PROFILES.map((p) => `<option value="${p}">${p}</option>`).join("");
    }

    // Sidebar tabs & bottom dock tabs
    document.querySelectorAll(".itab").forEach((btn) => {
      btn.onclick = () => {
        document.querySelectorAll(".itab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(btn.dataset.tab)?.classList.add("active");
      };
    });
    const switchChartTab = (id) => {
      [["tabConv", "convSvg"], ["tabProfile", "profileChartsBox"], ["tabOuter", "outerLogBox"], ["tabCompareRes", "compareResultBox"], ["tabSolverAdvice", "solverAdviceBox"]].forEach(([b, box]) => {
        $(b)?.classList.toggle("active", b === id);
        if ($(box)) $(box).style.display = b === id ? "" : "none";
      });
    };
    ["tabConv", "tabProfile", "tabOuter", "tabCompareRes", "tabSolverAdvice"].forEach((id) => {
      if ($(id)) $(id).onclick = () => switchChartTab(id);
    });

    // Auto / Expert toggle
    const setSolverUxMode = (mode) => {
      $("btnSolverSimple")?.classList.toggle("active", mode === "simple");
      $("btnSolverExpert")?.classList.toggle("active", mode === "expert");
      const wrap = $("expertSolverWrap");
      if (wrap) wrap.classList.toggle("collapsed", mode === "simple");
    };
    if ($("btnSolverSimple")) $("btnSolverSimple").onclick = () => setSolverUxMode("simple");
    if ($("btnSolverExpert")) $("btnSolverExpert").onclick = () => setSolverUxMode("expert");
    if ($("solverMode")) {
      $("solverMode").onchange = () => {
        if ($("pgdPresetRow")) $("pgdPresetRow").style.display = $("solverMode").value === "hidenn_td" ? "" : "none";
        updateMeshStats();
      };
    }

    // Theme, Views, Splitters, Collapsers
    if ($("btnTheme")) {
      $("btnTheme").onclick = () => {
        const cur = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
        document.documentElement.setAttribute("data-theme", cur);
        $("btnTheme").textContent = cur === "light" ? "🌙 Dark" : "☀ Light";
        drawCanvas();
      };
    }
    const views = {
      btnViewXY: [0, 1.44], btnViewYZ: [-Math.PI / 2, 0], btnViewZX: [0, 0], btnViewIso: [-0.68, 0.42],
    };
    Object.entries(views).forEach(([id, [yw, pt]]) => {
      if ($(id)) $(id).onclick = () => { state.yaw = yw; state.pitch = pt; drawCanvas(); };
    });
    if ($("btnFit")) $("btnFit").onclick = () => { state.zoom = 1.0; drawCanvas(); };
    if ($("btnToggleSidebar")) $("btnToggleSidebar").onclick = () => { document.body.classList.toggle("sidebar-collapsed"); drawCanvas(); };
    if ($("btnToggleBottom")) $("btnToggleBottom").onclick = () => { document.body.classList.toggle("bottom-collapsed"); drawCanvas(); };
    if ($("btnShortcuts")) $("btnShortcuts").onclick = () => $("shortcutModal")?.classList.add("open");
    if ($("btnCloseShortcuts")) $("btnCloseShortcuts").onclick = () => $("shortcutModal")?.classList.remove("open");

    ["meshNx", "meshNy", "meshNz", "analysisType"].forEach((id) => {
      $(id)?.addEventListener("input", updateMeshStats);
      $(id)?.addEventListener("change", () => {
        if ($("staticIterBox")) $("staticIterBox").style.display = $("analysisType").value === "dynamic" ? "none" : "";
        if ($("dynamicIterBox")) $("dynamicIterBox").style.display = $("analysisType").value === "dynamic" ? "" : "none";
        updateMeshStats();
        drawCanvas();
      });
    });

    // Backend-only action notices
    ["btnRun", "btnCmpRun", "btnRunParamSweep", "btnRecommendSolvers", "btnVerifyKratos", "btnExportStl", "btnExportVtk", "btnExportKratos"].forEach((id) => {
      const b = $(id);
      if (!b) return;
      b.onclick = () => {
        if (id === "btnRecommendSolvers" && window.__WHT_GW__) {
          window.__WHT_GW__.open("wizard");
          return;
        }
        toast("백엔드 미연결(독립 HTML 모드) — 실제 계산은 터미널에서 `uv run wht-hto-app --reload`를 실행하세요.", "warn");
      };
    });

    // Guide & Wizard Hub
    if (window.WHTGuideWizard) {
      window.__WHT_GW__ = window.WHTGuideWizard.init({
        getStudioState: getFormState,
        applyStudioSettings: (cfg) => {
          if (cfg.solverMode && $("solverMode")) $("solverMode").value = cfg.solverMode;
          if (cfg.preconditioner && $("preconditioner")) $("preconditioner").value = cfg.preconditioner;
          if (cfg.itdBcMode && $("itdBcMode")) $("itdBcMode").value = cfg.itdBcMode;
          if (cfg.chkPcRb != null && $("chkPcRb")) $("chkPcRb").checked = Boolean(cfg.chkPcRb);
          if (cfg.pgdPreset && $("pgdPreset")) $("pgdPreset").value = cfg.pgdPreset;
          if (cfg.optimizer && $("optimizer")) $("optimizer").value = cfg.optimizer;
          if (cfg.dynamicMethod && $("dynamicMethod")) $("dynamicMethod").value = cfg.dynamicMethod;
          if (cfg.solverMode && cfg.solverMode !== "auto") setSolverUxMode("expert");
          if ($("pgdPresetRow")) $("pgdPresetRow").style.display = $("solverMode")?.value === "hidenn_td" ? "" : "none";
          updateMeshStats();
        },
        notify: toast,
        isBackendOnline: () => false,
      });
    }

    updateMeshStats();
    drawCanvas();
    toast("독립 HTML 오프라인 모드 — 위저드 · 플로우차트 · API 설명서 · 벤치마크 · 3D 프리뷰를 바로 사용할 수 있습니다.", "info");
  };

  if (window.location.protocol === "file:") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", _bootOffline);
    } else {
      _bootOffline();
    }
  } else {
    window.addEventListener("load", () => setTimeout(_bootOffline, 600));
  }
})();

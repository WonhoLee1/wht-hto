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
    const bs = $("backendStatusBadge");
    if (bs) { bs.textContent = "🟠 독립 HTML"; bs.className = "badge WARN"; }
    document.querySelectorAll('a[href^="/portal/"]').forEach((a) => {
      a.setAttribute("href", D.resolvePortalHref(a.getAttribute("href")));
    });

    // If opened via file:// while backend is actually running at 127.0.0.1:8000, offer 1-click switch!
    if (window.location.protocol === "file:") {
      const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
      const timer = ctrl ? setTimeout(() => ctrl.abort(), 1200) : null;
      fetch("http://127.0.0.1:8000/api/health", ctrl ? { signal: ctrl.signal } : undefined)
        .then((r) => (r.ok ? r.json() : null))
        .then((info) => {
          if (!info || info.status !== "ok") return;
          if (bs) { bs.textContent = "🟢 서버 감지됨"; bs.className = "badge PASS"; }
          if (offBar) {
            offBar.innerHTML =
              `<span>🟢 로컬 백엔드(<code>http://127.0.0.1:8000</code>)가 실행 중입니다! <code>file://</code> 대신 백엔드 주소로 열면 3D Three.js·전체 해석이 활성화됩니다.</span> `
              + `<a class="primary" href="http://127.0.0.1:8000" style="text-decoration:none;padding:3px 10px;border-radius:5px;font-size:11px;margin-left:8px">⚡ 백엔드 모드로 바로 열기</a>`;
          }
        })
        .catch(() => {})
        .finally(() => { if (timer) clearTimeout(timer); });
    }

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
        symmetry: (() => {
          if ($("symCyclic")?.checked) return "cyclic";
          const xs = $("symX")?.checked, ys = $("symY")?.checked, zs = $("symZ")?.checked;
          if (xs && ys && zs) return "3-pln-xyz";
          if (xs && ys) return "2-pln-xy";
          if (xs && zs) return "2-pln-xz";
          if (ys && zs) return "2-pln-yz";
          if (xs) return "1-pln-x";
          if (ys) return "1-pln-y";
          if (zs) return "1-pln-z";
          return "none";
        })(),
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
        if ($("activeSolverSummary")) $("activeSolverSummary").textContent = `${plan.recommended_label} · 오프라인`;
      }
    };

    // Interactive 2D-projected 3D VOXEL Surface Preview (no WebGL/Three.js required!)
    const vp = $("viewport");
    const cv = document.createElement("canvas");
    cv.className = "offline-canvas";
    if (vp) vp.insertBefore(cv, vp.firstChild);

    const buildOfflineVoxelSample = (m) => {
      const cap = 16;
      const sx = Math.max(4, Math.min(cap, Math.round(m.nx * 0.6)));
      const sy = Math.max(3, Math.min(8, Math.round(m.ny * 0.6)));
      const sz = Math.max(4, Math.min(cap, Math.round(m.nz * 0.6)));
      const Lx = m.Lx || 300, Ly = m.Ly || 80, Lz = m.Lz || 100;
      const dx = Lx / sx, dy = Ly / sy, dz = Lz / sz;
      const gk = m.geometry_kind || "box";
      const solid = new Uint8Array(sx * sy * sz);
      const role = new Uint8Array(sx * sy * sz); // 0=design,1=non_design,2=bc,3=load
      const idxOf = (i, j, k) => (i * sy + j) * sz + k;
      const cutX = Math.max(1, Math.min(sx - 1, Math.floor(0.45 * sx)));
      const cutZ = Math.max(1, Math.min(sz - 1, Math.floor(0.45 * sz)));
      for (let i = 0; i < sx; i++) {
        for (let j = 0; j < sy; j++) {
          for (let k = 0; k < sz; k++) {
            const cx = (i + 0.5) * dx;
            const cy = -0.5 * Ly + (j + 0.5) * dy;
            const cz = -0.5 * Lz + (k + 0.5) * dz;
            let isVoid = false, r = 0;
            if (m.l_bracket_cutout) {
              isVoid = i >= cutX && k >= cutZ;
              if (k === sz - 1 && i < cutX) r = 2;
              else if (i === sx - 1 && k < cutZ) r = 3;
            } else if (gk === "analysis_ribbed_lbracket") {
              const inCut = i >= cutX && k >= cutZ;
              const frac = (i - cutX) / Math.max(sx - cutX, 1) + (k - cutZ) / Math.max(sz - cutZ, 1);
              isVoid = inCut && !(Math.abs(cy) <= Math.max(0.18 * Ly, 0.55 * dy) && frac <= 0.72);
              if (k === sz - 1 && i < cutX) r = 2;
              else if (i === sx - 1 && k < cutZ) r = 3;
            } else if (gk === "analysis_holed_plate") {
              isVoid = (i > 0) && (Math.hypot(cx - 0.5 * Lx, cz) <= 0.28 * Lz || (cx >= 0.80 * Lx && Math.abs(cz) >= 0.34 * Lz));
              if (i === 0) r = 2; else if (i === sx - 1) r = 3;
            } else if (gk === "analysis_stepped_ibeam") {
              isVoid = (i > 0 && i < sx - 1) && ((Math.abs(cy) > Math.max(0.16 * Ly, 0.55 * dy) && Math.abs(cz) < 0.32 * Lz) || (cx > 0.58 * Lx && Math.abs(cz) > 0.34 * Lz));
              if (i === 0) r = 2; else if (i === sx - 1) r = 3;
            } else if (gk === "analysis_arch_portal") {
              const ell = Math.pow((cx - 0.5 * Lx) / (0.30 * Lx), 2) + Math.pow((cz + 0.5 * Lz) / (0.62 * Lz), 2);
              isVoid = ell <= 1.0 && k < sz - 1 && i > 0 && i < sx - 1;
              if (k === 0) r = 2; else if (k === sz - 1 && Math.abs(cx - 0.5 * Lx) <= 0.14 * Lx) r = 3;
            } else if (gk === "analysis_hollow_arm") {
              const innerX = i > 0 && i < sx - 1;
              const win = ((cx >= 0.24 * Lx && cx <= 0.42 * Lx) || (cx >= 0.58 * Lx && cx <= 0.76 * Lx)) && Math.abs(cz) < 0.24 * Lz;
              isVoid = innerX && ((Math.abs(cy) < 0.28 * Ly && Math.abs(cz) < 0.28 * Lz) || win);
              if (i === 0) r = 2; else if (i === sx - 1) r = 3;
            } else if (m.robot_hub_link) {
              const ro = 0.5 * Lz, rb = 0.22 * Lz, xA = ro, xB = Lx - ro;
              const rA = Math.hypot(cx - xA, cz), rB = Math.hypot(cx - xB, cz);
              const inB = cx >= xA && cx <= xB && Math.abs(cz) <= 0.34 * Lz && Math.abs(cy) <= 0.38 * Ly;
              isVoid = !((rA <= ro || rB <= ro || inB) && rA > rb && rB > rb);
              if (!isVoid && rA <= 0.36 * Lz) r = 2; else if (!isVoid && rB <= 0.36 * Lz) r = 3;
            } else if (gk === "ge_bracket") {
              isVoid = (cx < 0.34 * Lx || cx > 0.66 * Lx) && cz > 0.1 * Lz;
              if (k === 0) r = 2; else if (k === sz - 1) r = 3;
            } else if (gk === "c_frame") {
              isVoid = i >= Math.floor(0.42 * sx) && Math.abs(cz) < 0.25 * Lz;
              if (k === 0) r = 2; else if (k === sz - 1 && i >= sx - 2) r = 3;
            } else if (gk === "void_torsion") {
              isVoid = cx > 0.32 * Lx && cx < 0.68 * Lx && Math.abs(cz) < 0.25 * Lz;
              if (i === 0) r = 2; else if (i === sx - 1) r = 3;
            } else {
              if (i === 0) r = 2; else if (i === sx - 1) r = 3;
            }
            if (!isVoid) {
              solid[idxOf(i, j, k)] = 1;
              role[idxOf(i, j, k)] = r;
            }
          }
        }
      }
      return { sx, sy, sz, dx, dy, dz, Lx, Ly, Lz, solid, role };
    };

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
      const vox = buildOfflineVoxelSample(m);
      const { sx, sy, sz, dx, dy, dz, Lx, Ly, Lz, solid, role } = vox;
      const maxDim = Math.max(Lx, Ly, Lz);
      const scale = (Math.min(w, h) * 0.56 * state.zoom) / maxDim;
      const cyw = Math.cos(state.yaw), syw = Math.sin(state.yaw);
      const cph = Math.cos(state.pitch), sph = Math.sin(state.pitch);
      const cx0 = w * 0.5, cy0 = h * 0.52;

      const proj = (x, y, z) => {
        const px = x - Lx * 0.5;
        const x1 = px * cyw - y * syw;
        const y1 = px * syw + y * cyw;
        const y2 = y1 * cph + z * sph;
        const z2 = z * cph - y1 * sph;
        return [cx0 + x1 * scale, cy0 - z2 * scale, y2];
      };

      const isSolid = (i, j, k) => (i >= 0 && i < sx && j >= 0 && j < sy && k >= 0 && k < sz) && solid[(i * sy + j) * sz + k] === 1;
      const roleCol = [
        [[96, 165, 250], [245, 158, 11], [6, 182, 212], [239, 68, 68]],
      ][0];
      const faces = [
        { di: 1, dj: 0, dk: 0, shade: 0.92, corners: [[1,0,0],[1,1,0],[1,1,1],[1,0,1]] },
        { di: -1, dj: 0, dk: 0, shade: 0.68, corners: [[0,0,0],[0,0,1],[0,1,1],[0,1,0]] },
        { di: 0, dj: 1, dk: 0, shade: 0.84, corners: [[0,1,0],[0,1,1],[1,1,1],[1,1,0]] },
        { di: 0, dj: -1, dk: 0, shade: 0.74, corners: [[0,0,0],[1,0,0],[1,0,1],[0,0,1]] },
        { di: 0, dj: 0, dk: 1, shade: 1.04, corners: [[0,0,1],[1,0,1],[1,1,1],[0,1,1]] },
        { di: 0, dj: 0, dk: -1, shade: 0.58, corners: [[0,0,0],[0,1,0],[1,1,0],[1,0,0]] },
      ];
      const drawList = [];
      let activeCount = 0;
      for (let i = 0; i < sx; i++) {
        for (let j = 0; j < sy; j++) {
          for (let k = 0; k < sz; k++) {
            const id = (i * sy + j) * sz + k;
            if (!solid[id]) continue;
            activeCount++;
            const x0 = i * dx, y0 = -0.5 * Ly + j * dy, z0 = -0.5 * Lz + k * dz;
            const rgb = roleCol[role[id]] || roleCol[0];
            for (let f = 0; f < 6; f++) {
              const fc = faces[f];
              if (isSolid(i + fc.di, j + fc.dj, k + fc.dk)) continue;
              const pts = [];
              let depth = 0;
              for (let c = 0; c < 4; c++) {
                const cr = fc.corners[c];
                const pr = proj(x0 + cr[0] * dx, y0 + cr[1] * dy, z0 + cr[2] * dz);
                pts.push(pr);
                depth += pr[2];
              }
              drawList.push({ pts, depth, rgb, shade: fc.shade });
            }
          }
        }
      }
      drawList.sort((a, b) => b.depth - a.depth);
      ctx.lineWidth = 0.6;
      ctx.strokeStyle = isLight ? "rgba(15,23,42,0.32)" : "rgba(15,23,42,0.62)";
      for (let q = 0; q < drawList.length; q++) {
        const d = drawList[q];
        const r = Math.min(255, Math.round(d.rgb[0] * d.shade));
        const g = Math.min(255, Math.round(d.rgb[1] * d.shade));
        const b = Math.min(255, Math.round(d.rgb[2] * d.shade));
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.beginPath();
        ctx.moveTo(d.pts[0][0], d.pts[0][1]);
        ctx.lineTo(d.pts[1][0], d.pts[1][1]);
        ctx.lineTo(d.pts[2][0], d.pts[2][1]);
        ctx.lineTo(d.pts[3][0], d.pts[3][1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }

      // Load force arrow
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
        $("hud").innerHTML = `<b>[독립 HTML 복셀 프리뷰] ${m.id} · ${m.name}</b> — 표시 ${activeCount}셀 (설정 ${s.nx}×${s.ny}×${s.nz}) · 파랑=설계 · 청록=BC · 빨강=하중 · 드래그 회전 / 휠 줌`;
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

    // Populate model selector with categorized optgroups (incl. A01~A05)
    const allOfflineModels = D.OFFLINE_MODELS.concat(D.OFFLINE_ANALYSIS_MODELS || []);
    const sel = $("modelSelect");
    if (sel) {
      const groups = [
        ["정하중 기본 (M01~M04)", D.OFFLINE_MODELS.filter((m) => m.category === "static" && m.geometry_kind === "box")],
        ["동하중 70 kgf MBD (M05~M08)", D.OFFLINE_MODELS.filter((m) => m.category === "dynamic")],
        ["고해상도 S10~S15 (M09~M14)", D.OFFLINE_MODELS.filter((m) => m.geometry_kind !== "box")],
        ["해석 전용 형상 (A01~A05)", D.OFFLINE_ANALYSIS_MODELS || []],
      ];
      sel.innerHTML = groups.map(([lbl, items]) =>
        `<optgroup label="${lbl}">${items.map((m) => `<option value="${m.id}">${m.id} — ${m.name}</option>`).join("")}</optgroup>`
      ).join("");
      sel.value = "M01";
      sel.onchange = () => {
        const m = allOfflineModels.find((x) => x.id === sel.value) || D.OFFLINE_MODELS[0];
        state.model = m;
        if ($("modelDesc")) $("modelDesc").textContent = m.description;
        if ($("meshNx")) $("meshNx").value = m.nx;
        if ($("meshNy")) $("meshNy").value = m.ny;
        if ($("meshNz")) $("meshNz").value = m.nz;
        if ($("volFrac")) $("volFrac").value = Math.min(0.9, m.default_vol_frac);
        if ($("rhoInit")) $("rhoInit").value = Number(Math.min(0.9, m.default_vol_frac)).toFixed(2);
        updateMeshStats();
        drawCanvas();
      };
      if ($("modelDesc")) $("modelDesc").textContent = state.model.description;
    }
    const acSel = $("acModel");
    if (acSel) {
      acSel.innerHTML = (D.OFFLINE_ANALYSIS_MODELS || []).map((m) => `<option value="${m.id}">${m.id} — ${m.name}</option>`).join("");
      acSel.onchange = () => {
        const m = allOfflineModels.find((x) => x.id === acSel.value);
        if (m) { state.model = m; drawCanvas(); }
      };
    }
    if ($("btnCmpSubAna")) {
      $("btnCmpSubAna").onclick = () => {
        $("btnCmpSubAna").classList.add("active");
        $("btnCmpSubTo")?.classList.remove("active");
        if ($("anaCompareWrap")) $("anaCompareWrap").style.display = "flex";
        if ($("paramCompareWrap")) $("paramCompareWrap").style.display = "none";
      };
    }
    if ($("btnCmpSubTo")) {
      $("btnCmpSubTo").onclick = () => {
        $("btnCmpSubTo").classList.add("active");
        $("btnCmpSubAna")?.classList.remove("active");
        if ($("anaCompareWrap")) $("anaCompareWrap").style.display = "none";
        if ($("paramCompareWrap")) $("paramCompareWrap").style.display = "flex";
      };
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
    ["btnRun", "btnAnalyze", "btnAcRun", "btnAcPreview", "btnCmpRun", "btnRunParamSweep", "btnRecommendSolvers", "btnVerifyKratos", "btnExportStl", "btnExportVtk", "btnExportKratos"].forEach((id) => {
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
    window.addEventListener("load", () => setTimeout(_bootOffline, 2500));
  }
})();

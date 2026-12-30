// WHT-HTO Studio v4.0 — Main UI Controller (No-Build ES Modules)
import {
  cancelOptimizationJob,
  downloadText,
  fetchJobFrame,
  fetchModels,
  fetchPortalReports,
  fetchPortalSummary,
  fetchPreview,
  fetchProfile,
  fetchSolverRecommendations,
  fetchTrackComparePreview,
  fetchWizardRecommendation,
  getExportUrl,
  runAnalysisCompare,
  runBucklingAnalysis,
  runMeshConvergence,
  runParametricSweep,
  runStandaloneAnalysis,
  runTrackCompare,
  startOptimizationJob,
  subscribeJobEvents,
  uploadCadMesh,
  uploadProfileCsv,
  verifyJobWithKratos,
} from "./api.js";
import {
  renderConvergenceChart,
  renderDynamicResponseChart,
  renderEmptyDynamicNotice,
  renderThreeAxisChart,
} from "./charts.js";
import { CAEViewer3D, decodeFloat32Base64, decodeUint8Base64 } from "./viewer3d.js";

const $ = (id) => document.getElementById(id);
// Mark ESM booted immediately at module evaluation to avoid race with offline_studio_boot.js fallback.
window.__WHT_ESM_BOOTED__ = true;

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(msg, kind = "info", timeoutMs = 4200) {
  const box = $("toastContainer");
  if (!box) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.2s";
    setTimeout(() => el.remove(), 220);
  }, timeoutMs);
}

// Application state
const state = {
  modelsMap: {},
  profiles: [],
  activeModelId: "M01",
  meshApplied: { nx: 28, ny: 8, nz: 8 },
  lastResult: null,
  isPreview: true,
  compareMode: false,
  currentJobId: null,
  activeJobId: null,
  completedJobId: null,
  activeSSE: null,
  running: false,
  profileData: null,       // { name, total_rows, has_inertia, t_ms, Fx, Fy, Fz, Mx, My, Mz, esl_t_ms }
  uploadedProfileName: null,
  frames: [],              // array of metadata + optional inline rho_u8/val_u8
  frameCache: new Map(),   // idx -> decoded { rho_u8, val_u8 }
  activeFlatCoords: null,  // Float32Array [x,y,z,...] matching active_flat_idx
  activeFrameIdx: -1,
  playTimer: null,
  activeChartTab: "conv",
  axisVisible: { Fx: true, Fy: true, Fz: true, Mx: true, My: true, Mz: true },
  lcSeq: 1,
  previewBaseArrows: [],
  liveArrows: null,
  activeLoadIdx: 0,
  rhoInitAuto: true,
  loadSelected: new Set(),
  selectionMode: false,
  regionByElem: new Map(),
  activeFlatIdx: null,
  lastDynamicResponse: null,
  lastAnaCompare: null,
  deformMode: "pct",   // "pct" | "factor"
  deformPct: 0.0,
  deformFactor: 0.0,
  appliedSolverId: null,
  lastAdviceRows: [],
};

let viewer = null;
try {
  viewer = new CAEViewer3D($("viewport"), $("triadCanvas"));
} catch (err) {
  console.error("Viewer init error:", err);
  $("offlineBanner").classList.add("show");
  $("offlineBanner").textContent = `3D 뷰어 초기화 실패: ${err.message}`;
}

// ---------- Theme Persistence ----------
function applyTheme(theme) {
  const t = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", t);
  localStorage.setItem("wht_hto_theme", t);
  $("btnTheme").textContent = t === "light" ? "🌙 Dark" : "☀ Light";
  if (viewer) viewer.setTheme(t);
  refreshAllCharts();
}

applyTheme(localStorage.getItem("wht_hto_theme") || "dark");
$("btnTheme").onclick = () => {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(cur === "dark" ? "light" : "dark");
};

// ---------- Inspector Tabs ----------
function activateInspectorTab(tabId) {
  const targetBtn = Array.from(document.querySelectorAll(".itab")).find((b) => b.dataset.tab === tabId);
  if (!targetBtn || !$(tabId)) return;
  const prevTab = document.querySelector(".itab.active")?.dataset.tab;
  document.querySelectorAll(".itab").forEach((b) => b.classList.remove("active"));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
  targetBtn.classList.add("active");
  $(tabId).classList.add("active");
  if (tabId !== "tabCompare" && prevTab === "tabCompare" && state.compareMode) {
    clearTimeout(_cmpDebounce);
    state.compareMode = false;
    loadModelPreview(state.activeModelId, true);
  }
}

document.querySelectorAll(".itab").forEach((btn) => {
  btn.onclick = () => activateInspectorTab(btn.dataset.tab);
});

// ---------- ViewTools Collapse ----------
$("vtToggle").onclick = () => {
  const body = $("vtBody");
  const open = body.style.display !== "none";
  body.style.display = open ? "none" : "flex";
  $("vtArrow").textContent = open ? "▸" : "▾";
};

// ---------- Toolbar View Controls ----------
$("btnViewXY").onclick = () => viewer?.setStandardView("xy");
$("btnViewYZ").onclick = () => viewer?.setStandardView("yz");
$("btnViewZX").onclick = () => viewer?.setStandardView("zx");
$("btnViewIso").onclick = () => viewer?.setStandardView("iso");
$("btnFit").onclick = () => viewer?.fitToView();
$("btnProj").onclick = () => {
  if (!viewer) return;
  const p = viewer.toggleProjection();
  $("btnProj").textContent = p === "ortho" ? "Ortho" : "Persp";
};

const MOUSE_HINTS = {
  hypermesh: "HyperMesh: 휠버튼 회전 · 우클릭 이동 · 휠 줌",
  ansys: "Ansys: 휠버튼/좌클릭 회전 · 우클릭 이동 · 휠 줌",
  orbit: "Orbit: 좌클릭 회전 · 우클릭 이동 · 휠 줌",
};

$("mousePreset").onchange = (e) => {
  const p = e.target.value;
  viewer?.setMousePreset(p);
  $("mouseHint").textContent = MOUSE_HINTS[p] || "";
};

// ---------- Helpers ----------
function clampInt(val, lo, hi, fallback) {
  const n = Math.round(+val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(lo, Math.min(hi, n));
}

function getMeshInputs() {
  const m = state.modelsMap[state.activeModelId];
  return {
    nx: clampInt($("meshNx").value, 3, 60, m ? m.nx : 28),
    ny: clampInt($("meshNy").value, 2, 24, m ? m.ny : 8),
    nz: clampInt($("meshNz").value, 2, 30, m ? m.nz : 8),
  };
}

function getAxisScales() {
  const num = (id) => {
    const v = parseFloat($(id).value);
    return Number.isFinite(v) ? v : 1.0;
  };
  return [
    num("scaleFx"), num("scaleFy"), num("scaleFz"),
    num("scaleMx"), num("scaleMy"), num("scaleMz"),
  ];
}

function getSelectedProcessConstraint() {
  const checked = document.querySelector(".grp1-chk:checked");
  return checked ? checked.value : "none";
}

function getSelectedSymmetry() {
  if ($("symCyclic").checked) return "cyclic";
  const sx = $("symX").checked;
  const sy = $("symY").checked;
  const sz = $("symZ").checked;
  const count = (sx ? 1 : 0) + (sy ? 1 : 0) + (sz ? 1 : 0);
  if (count === 0) return "none";
  if (count === 3) return "3-pln-xyz";
  if (sx && sy) return "2-pln-xy";
  if (sx && sz) return "2-pln-xz";
  if (sy && sz) return "2-pln-yz";
  if (sx) return "1-pln-x";
  if (sy) return "1-pln-y";
  return "1-pln-z";
}

function getArrowRefs() {
  const m = state.modelsMap[state.activeModelId];
  const f = m?.default_force_N || [0, 0, -1000];
  const mo = m?.default_moment_Nmm || [0, 0, 0];
  const fn = Math.hypot(f[0] || 0, f[1] || 0, f[2] || 0);
  const mn = Math.hypot(mo[0] || 0, mo[1] || 0, mo[2] || 0);
  return { forceRef: fn > 1e-9 ? fn : 1e-9, momentRef: mn > 1e-9 ? mn : 1e-9 };
}

function computeSelectionLoadGeometry() {
  const res = state.lastResult;
  const m = state.modelsMap[state.activeModelId];
  if (!res || !m || state.loadSelected.size === 0) return null;
  const nx = res.model?.nx ?? m.nx;
  const ny = res.model?.ny ?? m.ny;
  const nz = res.model?.nz ?? m.nz;
  const Lx = res.bbox?.[0] ?? m.Lx;
  const Ly = res.bbox?.[1] ?? m.Ly;
  const Lz = res.bbox?.[2] ?? m.Lz;
  const dx = Lx / nx, dy = Ly / ny, dz = Lz / nz;
  const seen = new Map();
  for (const raw of state.loadSelected) {
    const e = parseInt(raw, 10);
    if (!Number.isFinite(e) || e < 0 || e >= nx * ny * nz) continue;
    const ii = Math.floor(e / (ny * nz));
    const rem = e - ii * ny * nz;
    const jj = Math.floor(rem / nz);
    const kk = rem - jj * nz;
    for (const a of [ii, ii + 1]) {
      for (const b of [jj, jj + 1]) {
        for (const c of [kk, kk + 1]) {
          const x = Math.round(a * dx * 100) / 100;
          const y = Math.round((-0.5 * Ly + b * dy) * 100) / 100;
          const z = Math.round((-0.5 * Lz + c * dz) * 100) / 100;
          seen.set(`${x}|${y}|${z}`, [x, y, z]);
        }
      }
    }
  }
  const pts = [...seen.values()];
  if (pts.length === 0) return null;
  const centroid = [0, 1, 2].map((a) => Math.round((pts.reduce((s, p) => s + p[a], 0) / pts.length) * 100) / 100);
  return { points: pts, centroid };
}

function refreshSpiderFromSelection() {
  if (state.compareMode) {
    viewer?.renderRbeSpider(state.lastResult?.rbe_origin, state.lastResult?.load_points || []);
    return null;
  }
  const sel = computeSelectionLoadGeometry();
  if (sel) {
    viewer?.renderRbeSpider(sel.centroid, sel.points);
  } else {
    viewer?.renderRbeSpider(state.lastResult?.rbe_origin, state.lastResult?.load_points || []);
  }
  return sel;
}

function updateLoadSelInfo() {
  const el = $("loadSelInfo");
  if (!el) return;
  const sel = computeSelectionLoadGeometry();
  if (sel) {
    el.textContent = `선택 하중 영역: 요소 ${state.loadSelected.size}개 → RBE2 절점 ${sel.points.length}개 (중심 ${sel.centroid.map((v) => v.toFixed(1)).join(", ")})`;
  } else {
    el.textContent = "기본 하중면 사용 중 · 편집 모드에서 요소를 클릭해 영역 조정";
  }
}

function clearLoadSelection() {
  state.loadSelected.clear();
  viewer?.setSelectedElements([]);
  refreshSpiderFromSelection();
  updateLoadSelInfo();
  refreshLoadVectorDisplay(state.activeLoadIdx);
}

function getRbeOrigin() {
  const sel = computeSelectionLoadGeometry();
  if (sel) return sel.centroid;
  const res = state.lastResult;
  if (res?.rbe_origin) return res.rbe_origin;
  if (res?.load_arrows?.[0]?.origin) return res.load_arrows[0].origin;
  if (state.previewBaseArrows?.[0]?.origin) return state.previewBaseArrows[0].origin;
  return [res?.bbox?.[0] ?? 0, 0, 0];
}

function buildStaticPreviewArrows(origin) {
  const scale = +(parseFloat($("staticLoadScale").value) || 1.0);
  return Array.from($("lcContainer").children).map((el, idx) => {
    const type = el.querySelector(".lc-type")?.value || "force";
    const label = el.querySelector(".lc-name")?.value || `LC-${idx + 1}`;
    const v = (sel) => +(parseFloat(el.querySelector(sel)?.value) || 0);
    if (type === "displacement") {
      return {
        origin,
        label,
        force: [v(".ux") * scale, v(".uy") * scale, v(".uz") * scale],
        moment: [v(".rx") * scale, v(".ry") * scale, v(".rz") * scale],
      };
    }
    return {
      origin,
      label,
      force: [v(".fx") * scale, v(".fy") * scale, v(".fz") * scale],
      moment: [v(".mx") * scale, v(".my") * scale, v(".mz") * scale],
    };
  });
}

function buildDynamicPreviewArrows() {
  const ls = +(parseFloat($("loadScale").value) || 1.0);
  const sc = getAxisScales();
  return (state.previewBaseArrows || []).map((a) => {
    const f = a.force || [0, 0, 0];
    const m = a.moment || [0, 0, 0];
    return {
      ...a,
      force: [f[0] * ls * sc[0], f[1] * ls * sc[1], f[2] * ls * sc[2]],
      moment: [m[0] * ls * sc[3], m[1] * ls * sc[4], m[2] * ls * sc[5]],
    };
  });
}

function refreshLoadVectorDisplay(activeIdx = null) {
  if (!viewer || !state.lastResult) return;
  if (state.compareMode) {
    const arrows = state.lastResult.load_arrows || [];
    const maxF = Math.max(1.0, ...arrows.map((a) => {
      const f = a.force || [0, 0, 0];
      return Math.hypot(f[0], f[1], f[2]);
    }));
    state.liveArrows = arrows;
    viewer.renderLoadArrows(arrows, 0, $("chkAllArrows").checked, { forceRef: maxF, momentRef: 1e-9 });
    return;
  }
  const opts = getArrowRefs();
  const mode = $("analysisType").value;
  if (mode === "static") {
    const arrows = buildStaticPreviewArrows(getRbeOrigin());
    state.liveArrows = arrows;
    const idx = activeIdx == null ? (state.activeLoadIdx || 0) : activeIdx;
    const safeIdx = arrows.length > 0 ? Math.max(0, Math.min(idx, arrows.length - 1)) : 0;
    viewer.renderLoadArrows(arrows, safeIdx, $("chkAllArrows").checked, opts);
    return;
  }
  if (state.isPreview && state.previewBaseArrows.length > 0) {
    const arrows = buildDynamicPreviewArrows();
    state.liveArrows = arrows;
    viewer.renderLoadArrows(arrows, 0, $("chkAllArrows").checked, opts);
    return;
  }
  const arrows = state.lastResult.load_arrows || [];
  const idx = activeIdx == null ? (state.activeLoadIdx || 0) : activeIdx;
  viewer.renderLoadArrows(arrows, idx, $("chkAllArrows").checked, opts);
}

function syncManufacturingUI() {
  const proc = getSelectedProcessConstraint();
  $("procDetailBox").style.display = proc === "none" ? "none" : "grid";
  $("drawRevBox").style.display = proc === "single_draw" ? "block" : "none";
  $("splitIdxBox").style.display = proc === "split_draw" ? "block" : "none";
  $("cyclicBox").style.display = $("symCyclic").checked ? "grid" : "none";
  $("mindimVoxels").disabled = !$("chkMindim").checked;
  $("maxdimMm").disabled = !$("chkMaxdim").checked;
  $("minFreqHz").disabled = !$("chkMinFreq").checked;
  $("maxStressMpa").disabled = !$("chkMaxStress").checked;

  // Warn on monotonicity conflicts (e.g., Single Draw along axis a + symmetry along same axis a)
  const axis = parseInt($("processAxis").value, 10);
  const axisName = ["X", "Y", "Z"][axis] || "Z";
  const symSame = (axis === 0 && $("symX").checked) || (axis === 1 && $("symY").checked) || (axis === 2 && $("symZ").checked);
  const warnEl = $("mfgConflictWarn");
  if ((proc === "single_draw" || proc === "am_overhang") && symSame) {
    warnEl.textContent = `⚠ ${proc}(${axisName})와 ${axisName} 대칭은 단조성 충돌 가능성이 있습니다. Split Draw(${axisName}) 또는 다른 축 대칭을 권장합니다.`;
    warnEl.classList.add("show");
  } else if (proc === "am_overhang" && axis === 2 && $("chkMaxdim").checked) {
    warnEl.textContent = "";
    warnEl.classList.remove("show");
  } else {
    warnEl.textContent = "";
    warnEl.classList.remove("show");
  }
}

document.querySelectorAll(".grp1-chk").forEach((chk) => {
  chk.onchange = () => {
    if (chk.checked) {
      document.querySelectorAll(".grp1-chk").forEach((other) => {
        if (other !== chk) other.checked = false;
      });
    }
    syncManufacturingUI();
  };
});

$("symCyclic").onchange = () => {
  if ($("symCyclic").checked) {
    $("symX").checked = false;
    $("symY").checked = false;
    $("symZ").checked = false;
  }
  syncManufacturingUI();
};

["symX", "symY", "symZ"].forEach((id) => {
  $(id).onchange = () => {
    if ($(id).checked) $("symCyclic").checked = false;
    syncManufacturingUI();
  };
});

["processAxis", "chkMindim", "chkMaxdim", "chkMinFreq", "chkMaxStress"].forEach((id) => {
  $(id).onchange = syncManufacturingUI;
});

function updateTotalIterInfo() {
  const outer = Math.max(1, parseInt($("outerEslIters").value || "3", 10));
  const inner = Math.max(1, parseInt($("innerEslIters").value || "20", 10));
  const total = outer * inner;
  $("totalIterInfo").innerHTML = `<span>총 반복수: <b>${total.toLocaleString()}</b> (${outer} Outer × ${inner} Inner)</span>`;
}
$("outerEslIters").oninput = updateTotalIterInfo;
$("innerEslIters").oninput = updateTotalIterInfo;

function updateMeshInfoBanner() {
  const m = state.modelsMap[state.activeModelId];
  if (!m) return;
  const { nx, ny, nz } = getMeshInputs();
  const total = nx * ny * nz;
  const dx = (m.Lx / nx).toFixed(1);
  const dy = (m.Ly / ny).toFixed(1);
  const dz = (m.Lz / nz).toFixed(1);
  const nNodes = (nx + 1) * (ny + 1) * (nz + 1);
  const nDof = 3 * nNodes;
  $("meshInfo").innerHTML = `<span>총 <b>${total.toLocaleString()}</b> 복셀 · ${nDof.toLocaleString()} DoF</span><span>${dx}×${dy}×${dz} mm</span>`;
  const estMb = ((nDof * 8 * 12) / (1024 * 1024)).toFixed(1);
  $("meshCost").textContent = `추정 작업 메모리: ~${estMb} MB (FP64) · 인터랙티브 권장 ≤ 20,000 복셀`;
  const warn = $("meshWarn");
  if (total > 20000) {
    warn.textContent = `⚠ 복셀 ${total.toLocaleString()}개가 웹 한도(20,000)를 초과합니다.`;
    warn.classList.add("show");
  } else if (nDof >= 50000) {
    warn.textContent = `참고: ${nDof.toLocaleString()} DoF는 대형 구간 — Auto-Router가 hidenn_pcg+GMG(0 B 3D K)를 우선 선택합니다.`;
    warn.classList.add("show");
  } else if (nDof >= 42000) {
    warn.textContent = `참고: ${nDof.toLocaleString()} DoF — 단일 탄성 해석은 hidenn_td(S05 팁) 초저메모리, 0/1 TO는 PyPARDISO/GMG 권장.`;
    warn.classList.add("show");
  } else if (total > 5000) {
    warn.textContent = `참고: ${total.toLocaleString()} 복셀(${nDof.toLocaleString()} DoF) — PyPARDISO <50k 직접해 또는 Auto-Router 자동 전환.`;
    warn.classList.add("show");
  } else {
    warn.classList.remove("show");
  }
}

// ---------- Fallback Client Preview ----------
function buildClientFallbackPreview(m, nx, ny, nz) {
  const dx = m.Lx / nx, dy = m.Ly / ny, dz = m.Lz / nz;
  const cutX = Math.max(1, Math.min(nx - 1, Math.floor(0.45 * nx)));
  const cutZ = Math.max(1, Math.min(nz - 1, Math.floor(0.45 * nz)));
  const ro = 0.5 * m.Lz, rb = 0.22 * m.Lz;
  const rsBase = m.r_sleeve_mm || 0.35 * m.Lz;
  const rs = Math.min(ro, Math.max(rsBase, rb + 1.05 * Math.max(dx, dz)));
  const bh = 0.68 * m.Lz, bw = 0.76 * m.Ly;
  const xA = ro, xB = m.Lx - ro;
  const voxels = [];
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      for (let k = 0; k < nz; k++) {
        const cx = (i + 0.5) * dx;
        const cy = -0.5 * m.Ly + (j + 0.5) * dy;
        const cz = -0.5 * m.Lz + (k + 0.5) * dz;
        let isVoid = false, isND = false;
        if (m.robot_hub_link) {
          const rA = Math.hypot(cx - xA, cz), rB = Math.hypot(cx - xB, cz);
          const inBeam = cx >= xA && cx <= xB && Math.abs(cz) <= 0.5 * bh && Math.abs(cy) <= 0.5 * bw;
          const inDomain = (rA <= ro || rB <= ro || inBeam) && rA > rb && rB > rb;
          isVoid = !inDomain;
          isND = inDomain && (rA <= rs || rB <= rs);
        } else if (m.l_bracket_cutout) {
          isVoid = i >= cutX && k >= cutZ;
          isND = (i < cutX && k === nz - 1) || (i === nx - 1 && k < cutZ);
        } else {
          isND = i === 0 || i === nx - 1;
        }
        if (!isVoid) {
          const isLoad = i === nx - 1;
          const isBc = i === 0;
          const region = isLoad ? "load" : isBc ? "bc" : isND ? "non_design" : "design";
          voxels.push({
            elem_idx: i * ny * nz + j * nz + k, i, j, k,
            x: cx, y: cy, z: cz, rho: 1.0, val: isND ? 0.85 : 0.25,
            role: isND ? "non_design" : "design", region, is_load: isLoad, is_bc: isBc,
          });
        }
      }
    }
  }
  const arrowOrigin = m.robot_hub_link ? [xB, 0, 0] : (m.l_bracket_cutout ? [m.Lx, 0, -0.25 * m.Lz] : [m.Lx, 0, 0]);
  const loadPoints = [];
  for (let j = 0; j <= ny; j++) {
    for (let k = 0; k <= nz; k++) {
      loadPoints.push([m.Lx, -0.5 * m.Ly + j * (m.Ly / ny), -0.5 * m.Lz + k * (m.Lz / nz)]);
    }
  }
  return {
    preview: true,
    model: { ...m, nx, ny, nz },
    bbox: [m.Lx, m.Ly, m.Lz],
    voxel_size: [dx, dy, dz],
    voxels,
    fixed_points: [],
    rbe_origin: arrowOrigin,
    load_points: loadPoints,
    load_arrows: [{ origin: arrowOrigin, force: m.default_force_N, moment: m.default_moment_Nmm, label: "Default Load" }],
    metrics: { solid_voxels: voxels.length, mass_g: null },
  };
}

function getClipState() {
  return {
    x: +$("slClipX").value / 100.0,
    y: +$("slClipY").value / 100.0,
    z: +$("slClipZ").value / 100.0,
    flipX: $("flipX").checked,
    flipY: $("flipY").checked,
    flipZ: $("flipZ").checked,
  };
}

function setExportButtonsEnabled(enabled) {
  ["btnExportStl", "btnExportVtk", "btnExportKratos", "btnVerifyKratos", "btnExportJson", "btnExportEsl"].forEach((id) => {
    $(id).disabled = !enabled;
  });
}

function resetOptimizationResults() {
  stopPlayback();
  state.lastResult = null;
  state.isPreview = true;
  state.currentJobId = null;
  state.activeJobId = null;
  state.completedJobId = null;
  state.loadSelected.clear();
  viewer?.setSelectedElements([]);
  if (state.selectionMode) {
    state.selectionMode = false;
    viewer?.setSelectionMode(false);
    const btn = $("btnSelectMode");
    if (btn) { btn.textContent = "하중 영역 편집"; btn.classList.remove("active", "select-mode"); }
  }
  state.frames = [];
  state.frameCache.clear();
  state.activeFlatCoords = null;
  state.activeFrameIdx = -1;
  $("slFrame").min = "0";
  $("slFrame").max = "0";
  $("slFrame").value = "0";
  $("slFrame").disabled = true;
  $("btnPlay").disabled = true;
  $("pbInfo").textContent = "프레임 없음";
  $("kratosBadge").style.display = "none";
  $("auditList").innerHTML = `<div class="audit-item"><span>실행 대기 중</span><span class="badge INFO">READY</span></div>`;
  $("eslTableBody").innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--muted)">실행 후 로드케이스가 표시됩니다.</td></tr>`;
  $("outerLogBody").innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--muted)">동하중 실행 후 Outer ESL 이력이 표시됩니다.</td></tr>`;
  setExportButtonsEnabled(false);
  updateContinueState();
  refreshAllCharts();
}

function computeDeformScale(res, customVoxels = null) {
  if (state.isPreview || !res) {
    return { scale: 0, maxDisp: 0, maxSpan: 1, hasDisp: false };
  }
  const voxels = customVoxels || res.voxels || [];
  const nd = res.surface_mesh?.node_disp;
  const hasTetDisp = Array.isArray(nd) && nd.length > 0;
  const hasGridDisp = Boolean(res.grid_node_disp_b64);
  const hasVoxDisp = !hasTetDisp && !hasGridDisp && voxels.some((v) => v.ux != null);
  if (!hasTetDisp && !hasGridDisp && !hasVoxDisp) {
    return { scale: 0, maxDisp: 0, maxSpan: 1, hasDisp: false };
  }
  const maxSpan = Math.max(...(res.bbox || [100, 100, 100]), 1e-6);
  let maxDisp = Number(res.metrics?.max_disp_mm) || 0;
  if (maxDisp <= 0) {
    if (hasTetDisp) {
      for (let i = 0; i < nd.length; i += 3) {
        const d = Math.hypot(nd[i], nd[i + 1], nd[i + 2]);
        if (d > maxDisp) maxDisp = d;
      }
    } else if (hasGridDisp) {
      if (!res._decodedGridDisp) res._decodedGridDisp = decodeFloat32Base64(res.grid_node_disp_b64);
      const gd = res._decodedGridDisp;
      if (gd) {
        for (let i = 0; i < gd.length; i += 3) {
          const d = Math.hypot(gd[i], gd[i + 1], gd[i + 2]);
          if (d > maxDisp) maxDisp = d;
        }
      }
    } else {
      for (let i = 0; i < voxels.length; i++) {
        const v = voxels[i];
        if (v.ux == null) continue;
        const d = Math.hypot(v.ux || 0, v.uy || 0, v.uz || 0);
        if (d > maxDisp) maxDisp = d;
      }
    }
  }
  if (maxDisp <= 1e-18) {
    return { scale: 0, maxDisp: 0, maxSpan, hasDisp: false };
  }
  const scale = state.deformMode === "pct"
    ? ((state.deformPct / 100.0) * maxSpan) / maxDisp
    : Math.max(0, Number(state.deformFactor) || 0);
  return { scale, maxDisp, maxSpan, hasDisp: true };
}

function syncDeformUI(info) {
  const lbl = $("lblDeformScale");
  const sl = $("slDeformPct");
  const inp = $("deformFactor");
  if (!info.hasDisp) {
    if (lbl) lbl.textContent = "대기 (해석 후 활성)";
    return;
  }
  const pct = (info.scale * info.maxDisp / info.maxSpan) * 100.0;
  if (lbl) {
    if (info.scale <= 0) {
      lbl.textContent = "0× (원형)";
    } else {
      const fTxt = info.scale >= 100
        ? `${Math.round(info.scale).toLocaleString()}×`
        : info.scale >= 1
          ? `${info.scale.toFixed(1)}×`
          : `${info.scale.toFixed(2)}×`;
      lbl.textContent = `${fTxt} (${pct.toFixed(1)}%)`;
    }
  }
  if (sl && document.activeElement !== sl) {
    sl.value = String(Math.min(25, Math.max(0, pct)).toFixed(1));
  }
  if (inp && document.activeElement !== inp) {
    inp.value = info.scale <= 0
      ? "0"
      : (info.scale >= 100 ? String(Math.round(info.scale)) : String(Number(info.scale.toPrecision(4))));
  }
}

function renderCurrentScene(customVoxels = null, frameMeta = null) {
  if (!viewer || !state.lastResult) return;
  const res = state.lastResult;
  const voxels = customVoxels || res.voxels || [];
  const fieldMode = $("fieldMode").value;
  const deformInfo = computeDeformScale(res, customVoxels);
  syncDeformUI(deformInfo);
  const showUndeformed = Boolean($("chkUndeformed")?.checked ?? true);
  const contourOpacity = Math.max(20, Math.min(100, parseFloat($("slOpacity")?.value || "100"))) / 100.0;
  if ($("lblOpacity")) {
    $("lblOpacity").textContent = contourOpacity >= 0.995
      ? "100% (불투명)"
      : `${Math.round(contourOpacity * 100)}% (반투명)`;
  }
  const isRegions = fieldMode === "regions";
  $("regionLegend").style.display = isRegions ? "block" : "none";
  $("cbBar").style.background = isRegions
    ? "linear-gradient(90deg,#ef4444 0 25%,#06b6d4 25% 50%,#f59e0b 50% 75%,#60a5fa 75% 100%)"
    : "";
  const cbMin = $("cbMin");
  const cbMax = $("cbMax");
  if (fieldMode === "von_mises") {
    const vmMax = res.metrics?.vm_max_mpa;
    $("cbTitle").textContent = "von Mises 응력 (MPa)";
    if (cbMin) cbMin.textContent = "0.0";
    if (cbMax) cbMax.textContent = vmMax != null ? `${Number(vmMax).toFixed(2)} MPa` : "1.0";
  } else if (fieldMode === "disp_mag") {
    const dMax = res.metrics?.max_disp_mm;
    $("cbTitle").textContent = "변위 크기 |u| (mm)";
    if (cbMin) cbMin.textContent = "0.0";
    if (cbMax) cbMax.textContent = dMax != null ? `${Number(dMax).toFixed(4)} mm` : "1.0";
  } else {
    if (cbMin) cbMin.textContent = "0.0";
    if (cbMax) cbMax.textContent = "1.0";
    $("cbTitle").textContent = isRegions
      ? "영역 구분 (Load/BC/비설계/설계)"
      : state.isPreview
        ? "초기 설계영역 (파랑=설계, 주황=비설계)"
        : fieldMode === "density"
          ? "상대 밀도 ρ (pasteljet)"
          : "변형 에너지 (정규화 pasteljet)";
  }

  const isTet = Boolean(res.surface_mesh);
  let count = 0;
  if (isTet) {
    count = viewer.renderSurfaceMesh({
      surfaceMesh: res.surface_mesh,
      bbox: res.bbox,
      isPreview: state.isPreview,
      fieldMode,
      clip: getClipState(),
      showBBox: $("chkBBox").checked,
      showEdges: $("chkEdges").checked,
      deformScale: deformInfo.scale,
      showUndeformed,
      contourOpacity,
    });
    viewer.renderCadOverlay(null, false);
  } else {
    if (res.grid_node_disp_b64 && !res._decodedGridDisp) {
      res._decodedGridDisp = decodeFloat32Base64(res.grid_node_disp_b64);
    }
    count = viewer.renderVoxels({
      voxels,
      bbox: res.bbox,
      voxelSize: res.voxel_size,
      isPreview: state.isPreview,
      fieldMode,
      rhoCut: +$("slRho").value,
      clip: getClipState(),
      showBBox: $("chkBBox").checked,
      showGhost: $("chkGhost").checked,
      showEdges: $("chkEdges").checked,
      deformScale: deformInfo.scale,
      showUndeformed,
      gridShape: res.grid_shape || null,
      gridNodeDisp: res._decodedGridDisp || null,
      contourOpacity,
    });
    viewer.renderCadOverlay(res.cad_overlay || null, Boolean($("chkCadOverlay")?.checked ?? true));
  }

  const mmBadge = res.mesh_mode === "tet10"
    ? "Tet10(Gmsh 2차)"
    : res.mesh_mode === "tet4"
      ? "Tet4(Gmsh)"
      : res.mesh_mode === "itd_hex"
      ? "ITD 헥사"
      : res.mesh_mode === "voxel"
        ? "0/1 복셀"
        : "";
  const volErrTxt = (res.has_cad && res.metrics?.vol_err_pct != null)
    ? ` · ΔVol: ${escapeHtml(res.metrics.vol_err_pct)}%`
    : "";
  if (state.isPreview) {
    if (isTet) {
      $("hud").innerHTML =
        `<b>[${escapeHtml(res.model.id)}] ${escapeHtml(res.model.name)}</b>`
        + ` · [${mmBadge}] ${res.surface_mesh.n_tets} tets / ${res.surface_mesh.n_nodes} nodes (표시면 ${count})${volErrTxt}`
        + (res.metrics?.mass_g ? ` · 원질량: ${escapeHtml(res.metrics.mass_g)} g` : "");
    } else {
      const cutTxt = res.metrics?.n_cut_cells ? ` (컷셀 ${res.metrics.n_cut_cells})` : "";
      $("hud").innerHTML =
        `<b>[${escapeHtml(res.model.id)}] ${escapeHtml(res.model.name)} (${res.model.nx}×${res.model.ny}×${res.model.nz})</b>`
        + ` · [${mmBadge || "초기 설계영역"}] 활성 복셀: ${count}${cutTxt}${volErrTxt}`
        + (res.metrics?.mass_g ? ` · 원질량: ${escapeHtml(res.metrics.mass_g)} g` : "");
    }
  } else if (res.is_standalone_analysis) {
    const si = res.solver_info;
    const m = res.metrics || {};
    const f1Txt = m.f1_hz != null ? ` · f1: ${escapeHtml(m.f1_hz)} Hz` : "";
    const dafTxt = m.daf != null ? ` · DAF: ${escapeHtml(m.daf)}×` : "";
    const vmGpTxt = m.vm_gp_max_mpa != null ? ` (GP max: ${escapeHtml(m.vm_gp_max_mpa)})` : "";
    const vmTxt = m.vm_p99_mpa != null ? ` · σ_P99: ${escapeHtml(m.vm_p99_mpa)} MPa${vmGpTxt}` : "";
    const elemLbl = isTet ? `표면 ${count}△ (${res.surface_mesh.n_tets} tets)` : `활성 복셀: ${count}`;
    $("hud").innerHTML =
      `<b>[${escapeHtml(res.model.id)}] ${escapeHtml(res.model.name)}</b>`
      + ` · ${mmBadge ? `[${mmBadge}] ` : ""}${elemLbl}${volErrTxt} · |u|max: ${escapeHtml(m.max_disp_mm)} mm${vmTxt}${f1Txt}${dafTxt}`
      + (si ? ` · ${escapeHtml(si.effective_solver)} (${escapeHtml(si.elapsed_s)}s)` : "");
  } else {
    const si = res.solver_info;
    const siTxt = si ? ` · ${escapeHtml(si.effective_solver)}/${escapeHtml(si.optimizer)} (${escapeHtml(si.elapsed_s)}s)` : "";
    const frTxt = frameMeta
      ? ` · Frame ${state.activeFrameIdx + 1}/${state.frames.length} (O${(frameMeta.outer_cycle ?? 0) + 1}·E${frameMeta.eval_idx ?? state.activeFrameIdx + 1}, β=${escapeHtml(frameMeta.beta ?? "-")}, M_nd=${escapeHtml(frameMeta.mnd ?? "-")}%)`
      : "";
    $("hud").innerHTML =
      `<b>[${escapeHtml(res.model.id)}] ${escapeHtml(res.model.name)} (${res.model.nx}×${res.model.ny}×${res.model.nz})</b>`
      + ` · 표시 복셀: ${count} · 질량: ${escapeHtml(res.metrics.mass_g)} g · f1: ${escapeHtml(res.metrics.f1_hz)} Hz · 최대변위: ${escapeHtml(res.metrics.max_disp_mm)} mm${siTxt}${frTxt}`;
  }
}

async function loadModelPreview(modelId, forceFit = true) {
  const m = state.modelsMap[modelId];
  if (!m) return;
  const { nx, ny, nz } = getMeshInputs();
  updateMeshInfoBanner();
  if (nx * ny * nz > 20000) return;

  let data = null;
  const meshMode = $("meshMode")?.value || "auto";
  try {
    data = await fetchPreview(modelId, nx, ny, nz, meshMode, 2);
  } catch {
    data = buildClientFallbackPreview(m, nx, ny, nz);
  }
  state.meshApplied = { nx, ny, nz };
  state.isPreview = true;
  state.compareMode = false;
  state.currentJobId = null;
  state.activeJobId = null;
  state.completedJobId = null;
  state.lastResult = data;
  state.regionByElem = new Map((data.voxels || []).filter((v) => v.elem_idx != null).map((v) => [v.elem_idx, v.region || v.role || "design"]));
  state.loadSelected.clear();
  viewer?.setSelectedElements([]);
  updateContinueState();
  state.previewBaseArrows = data.load_arrows || [];
  state.activeLoadIdx = 0;
  data.rbe_origin = data.rbe_origin || data.load_arrows?.[0]?.origin || [data.bbox?.[0] || 0, 0, 0];
  data.load_points = data.load_points || [];
  renderCurrentScene();
  viewer?.renderSpcCones(data.fixed_points || [], Math.min(...(data.voxel_size || [10])));
  refreshSpiderFromSelection();
  updateLoadSelInfo();
  refreshLoadVectorDisplay(0);
  renderAdvisories([]);
  if (forceFit) viewer?.fitToView(data.bbox);
}

function handleVoxelInputChange() {
  const { nx, ny, nz } = getMeshInputs();
  updateMeshInfoBanner();
  if (nx === state.meshApplied.nx && ny === state.meshApplied.ny && nz === state.meshApplied.nz) {
    return;
  }
  // Requirement 3: Confirm before resetting if optimization results/frames exist.
  if (!state.isPreview && !state.compareMode && state.lastResult) {
    const ok = window.confirm(
      `복셀 크기를 ${state.meshApplied.nx}×${state.meshApplied.ny}×${state.meshApplied.nz} → ${nx}×${ny}×${nz}(으)로 변경하면 현재 최적화 결과와 프레임이 초기화됩니다. 계속하시겠습니까?`,
    );
    if (!ok) {
      $("meshNx").value = String(state.meshApplied.nx);
      $("meshNy").value = String(state.meshApplied.ny);
      $("meshNz").value = String(state.meshApplied.nz);
      updateMeshInfoBanner();
      return;
    }
    resetOptimizationResults();
    showToast(`복셀 변경(${nx}×${ny}×${nz})으로 결과가 초기화되었습니다.`, "warn");
  }
  loadModelPreview(state.activeModelId, true);
}

// ---------- Static Multi-Load Cases ----------
function addLoadCase(preset = {}) {
  const id = state.lcSeq++;
  const div = document.createElement("div");
  div.className = "lc-item";
  const bcType = preset.bc_type || "force";
  const f = preset.force_N || [0, 0, -1000];
  const m = preset.moment_Nmm || [0, 0, 0];
  const d = preset.disp_mm || [0, 0, -1.0];
  const r = preset.rot_deg || [0, 0, 0];
  div.innerHTML = `
    <div class="lc-head">
      <input class="lc-name" type="text" value="${escapeHtml(preset.name || "LC-" + id)}" style="width:74px;font-weight:700" />
      <select class="lc-type" style="width:120px">
        <option value="force" ${bcType === "force" ? "selected" : ""}>6-DoF 하중(N)</option>
        <option value="displacement" ${bcType === "displacement" ? "selected" : ""}>6-DoF 변위(SPCD)</option>
      </select>
      <input class="lc-w" type="number" step="0.1" min="0.1" value="${preset.weight || 1.0}" style="width:50px" title="가중치" />
      <button class="del" type="button">×</button>
    </div>
    <div class="lc-force-box">
      <div class="row3">
        <div><label>Fx(N)</label><input class="fx" type="number" value="${f[0]}" /></div>
        <div><label>Fy(N)</label><input class="fy" type="number" value="${f[1]}" /></div>
        <div><label>Fz(N)</label><input class="fz" type="number" value="${f[2]}" /></div>
      </div>
      <div class="row3 mt4">
        <div><label>Mx(Nmm)</label><input class="mx" type="number" value="${m[0]}" /></div>
        <div><label>My(Nmm)</label><input class="my" type="number" value="${m[1]}" /></div>
        <div><label>Mz(Nmm)</label><input class="mz" type="number" value="${m[2]}" /></div>
      </div>
    </div>
    <div class="lc-disp-box" style="display:none">
      <div class="row3">
        <div><label>ux(mm)</label><input class="ux" type="number" step="0.1" value="${d[0]}" /></div>
        <div><label>uy(mm)</label><input class="uy" type="number" step="0.1" value="${d[1]}" /></div>
        <div><label>uz(mm)</label><input class="uz" type="number" step="0.1" value="${d[2]}" /></div>
      </div>
      <div class="row3 mt4">
        <div><label>rx(deg)</label><input class="rx" type="number" step="0.1" value="${r[0]}" /></div>
        <div><label>ry(deg)</label><input class="ry" type="number" step="0.1" value="${r[1]}" /></div>
        <div><label>rz(deg)</label><input class="rz" type="number" step="0.1" value="${r[2]}" /></div>
      </div>
    </div>`;
  const selT = div.querySelector(".lc-type");
  const syncVis = () => {
    div.querySelector(".lc-force-box").style.display = selT.value === "force" ? "block" : "none";
    div.querySelector(".lc-disp-box").style.display = selT.value === "displacement" ? "block" : "none";
  };
  selT.onchange = syncVis;
  syncVis();
  div.querySelector(".del").onclick = () => {
    if ($("lcContainer").children.length > 1) {
      div.remove();
      state.activeLoadIdx = Math.min(state.activeLoadIdx, $("lcContainer").children.length - 1);
      refreshLoadVectorDisplay(state.activeLoadIdx);
    }
  };
  const onEdit = () => {
    state.activeLoadIdx = Array.from($("lcContainer").children).indexOf(div);
    refreshLoadVectorDisplay(state.activeLoadIdx);
  };
  div.querySelectorAll("input, select").forEach((el) => {
    el.addEventListener("input", onEdit);
    el.addEventListener("change", onEdit);
  });
  $("lcContainer").appendChild(div);
}
$("btnAddLC").onclick = () => {
  addLoadCase({ force_N: [0, 500, -500], moment_Nmm: [40000, 0, 0] });
  state.activeLoadIdx = $("lcContainer").children.length - 1;
  refreshLoadVectorDisplay(state.activeLoadIdx);
};
$("staticLoadScale").oninput = () => refreshLoadVectorDisplay();
$("loadScale").oninput = () => refreshLoadVectorDisplay();

// ---------- Analysis Mode Toggle & Dynamic Clearing (Req 8 & 10) ----------
function syncAnalysisModeUI() {
  const isDyn = $("analysisType").value === "dynamic";
  $("staticPanel").style.display = isDyn ? "none" : "block";
  $("dynamicPanel").style.display = isDyn ? "block" : "none";
  $("staticIterBox").style.display = isDyn ? "none" : "block";
  $("dynamicIterBox").style.display = isDyn ? "block" : "none";
  if ($("btnAnalyze") && !state.running) {
    $("btnAnalyze").textContent = isDyn ? "🔍 단독 동해석" : "🔍 단독 정해석";
  }

  if (!isDyn) {
    // Requirement 10: switching to static clears unrelated dynamic graphs/ESL logs.
    state.profileData = null;
    $("profileMeta").textContent = "";
    $("outerLogBody").innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--muted)">정하중 모드에서는 동하중 ESL 로그가 표시되지 않습니다.</td></tr>`;
    renderEmptyDynamicNotice($("forceSvg"), "정하중 모드 (동하중 프로파일 비활성)");
    renderEmptyDynamicNotice($("momentSvg"), "정하중 모드 (동하중 프로파일 비활성)");
    if (state.activeChartTab !== "conv") setChartTab("conv");
  } else {
    updateTotalIterInfo();
    const src = $("dynSource").value;
    if (src && !state.profileData) {
      loadProfilePreview(src);
    }
  }
  refreshLoadVectorDisplay(0);
  refreshAllCharts();
}
$("analysisType").onchange = syncAnalysisModeUI;

// ---------- 6-Axis CSV Profile Preview & Upload (Req 9 & 11) ----------
async function loadProfilePreview(name) {
  if (!name) return;
  try {
    const d = await fetchProfile(name, 250);
    state.profileData = {
      name: d.name,
      total_rows: d.total_rows,
      has_inertia: Boolean(d.has_inertia),
      t_ms: d.t_ms || [],
      Fx: d.Fx || [],
      Fy: d.Fy || [],
      Fz: d.Fz || [],
      Mx: d.Mx || [],
      My: d.My || [],
      Mz: d.Mz || [],
      esl_t_ms: [],
    };
    const inTag = d.has_inertia ? "관성열 포함 (ax_G..gz)" : "관성열 없음 (외력 전용)";
    $("profileMeta").textContent = `로드됨: ${d.name} (${d.total_rows}행, 피크보존 ${d.t_ms.length}점 · ${inTag})`;
    refreshProfileCharts();
  } catch (err) {
    showToast(`프로파일 로드 오류: ${err.message}`, "error");
  }
}

$("dynSource").onchange = () => {
  const name = $("dynSource").value;
  if ($("analysisType").value === "dynamic") {
    loadProfilePreview(name);
    setChartTab("profile");
  }
};

$("btnTriggerUpload").onclick = () => $("csvFileInput").click();
$("csvFileInput").onchange = async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const units = $("csvUnits").value;
    const d = await uploadProfileCsv(file.name, text, units);
    state.uploadedProfileName = d.name;
    // Ensure uploaded option appears in dropdown
    const sel = $("dynSource");
    let opt = Array.from(sel.options).find((o) => o.value === d.name);
    if (!opt) {
      opt = document.createElement("option");
      opt.value = d.name;
      opt.textContent = `[업로드] ${d.original_name || d.name}`;
      sel.appendChild(opt);
    }
    sel.value = d.name;
    state.profileData = {
      name: d.name,
      total_rows: d.total_rows,
      has_inertia: Boolean(d.has_inertia),
      t_ms: d.t_ms || [],
      Fx: d.Fx || [],
      Fy: d.Fy || [],
      Fz: d.Fz || [],
      Mx: d.Mx || [],
      My: d.My || [],
      Mz: d.Mz || [],
      esl_t_ms: [],
    };
    const inTag = d.has_inertia ? "관성열 감지됨" : "관성열 없음";
    $("profileMeta").textContent = `업로드 완료: ${d.original_name || d.name} (${d.total_rows}행 · ${inTag} · ${units})`;
    setChartTab("profile");
    refreshProfileCharts();
    showToast(`외부 6축 CSV 업로드 완료 (${d.total_rows}행)`, "success");
  } catch (err) {
    showToast(`CSV 업로드 실패: ${err.message}`, "error");
  } finally {
    e.target.value = "";
  }
};

$("btnResetScales").onclick = () => {
  ["scaleFx", "scaleFy", "scaleFz", "scaleMx", "scaleMy", "scaleMz"].forEach((id) => {
    $(id).value = "1.0";
  });
  refreshProfileCharts();
  refreshLoadVectorDisplay();
};

["scaleFx", "scaleFy", "scaleFz", "scaleMx", "scaleMy", "scaleMz"].forEach((id) => {
  $(id).oninput = () => {
    refreshProfileCharts();
    refreshLoadVectorDisplay();
  };
});

document.querySelectorAll(".vis-chk").forEach((chk) => {
  chk.onchange = () => {
    state.axisVisible[chk.dataset.k] = chk.checked;
    refreshProfileCharts();
  };
});

// ---------- Charts ----------
function setChartTab(tab) {
  state.activeChartTab = tab;
  $("tabConv").classList.toggle("active", tab === "conv");
  $("tabProfile").classList.toggle("active", tab === "profile");
  $("tabOuter").classList.toggle("active", tab === "outer");
  if ($("tabCompareRes")) $("tabCompareRes").classList.toggle("active", tab === "compare");
  if ($("tabSolverAdvice")) $("tabSolverAdvice").classList.toggle("active", tab === "advice");
  $("convSvg").style.display = tab === "conv" ? "block" : "none";
  $("profileChartsBox").style.display = tab === "profile" ? "grid" : "none";
  $("outerLogBox").style.display = tab === "outer" ? "block" : "none";
  if ($("compareResultBox")) $("compareResultBox").style.display = tab === "compare" ? "grid" : "none";
  if ($("solverAdviceBox")) $("solverAdviceBox").style.display = tab === "advice" ? "block" : "none";
  if (tab !== "compare" && tab !== "advice") refreshAllCharts();
}

$("tabConv").onclick = () => setChartTab("conv");
$("tabProfile").onclick = () => setChartTab("profile");
$("tabOuter").onclick = () => setChartTab("outer");
if ($("tabCompareRes")) $("tabCompareRes").onclick = () => setChartTab("compare");
if ($("tabSolverAdvice")) $("tabSolverAdvice").onclick = () => setChartTab("advice");

function _formatAppliedSolverTag(si) {
  if (!si) return "-";
  const base = si.effective_solver || "-";
  const isTd = base === "hidenn_td" || String(si.effective_solver_key || "").startsWith("track_a_td");
  const extras = [];
  if (isTd && si.pgd_preset && !String(base).toLowerCase().includes(String(si.pgd_preset).toLowerCase())) {
    extras.push(si.pgd_preset);
  }
  if (si.effective_preconditioner && si.effective_preconditioner !== "none" && si.effective_preconditioner !== "auto") {
    extras.push(si.effective_preconditioner === "gmg" ? "GMG" : "BJ");
  }
  if (si.use_pc_rb) extras.push("+PC+RB");
  if (si.use_itd_bc) extras.push("+ITD");
  if (si.use_chidenn) extras.push("C-HiDeNN");
  return extras.length ? `${base} (${extras.join("·")})` : base;
}

let _ctxSolverCandidate = null;

function closeSolverContextMenu() {
  const menu = $("solverContextMenu");
  if (!menu) return;
  menu.classList.remove("open");
  menu.setAttribute("aria-hidden", "true");
  _ctxSolverCandidate = null;
}

function openSolverContextMenu(candidate, x, y) {
  const menu = $("solverContextMenu");
  if (!menu || !candidate) return;
  _ctxSolverCandidate = candidate;
  const titleEl = $("ctxSolverTitle");
  if (titleEl) titleEl.textContent = candidate.name || candidate.solver_id || "솔버 선택";
  const hasKw = Boolean(
    candidate.eligible && candidate.status === "ready"
    && candidate.solve_kwargs && Object.keys(candidate.solve_kwargs).length > 0,
  );
  const applyBtn = $("ctxApplySolver");
  if (applyBtn) {
    applyBtn.disabled = !hasKw;
    const stLbl = String(candidate.status || "").toUpperCase();
    applyBtn.textContent = hasKw
      ? "✅ 이 알고리즘 조합 적용 (수동 모드)"
      : `⛔ 직접 적용 불가 (${candidate.eligible ? stLbl : "제외"})`;
  }
  menu.classList.add("open");
  menu.setAttribute("aria-hidden", "false");
  const mw = menu.offsetWidth || 260;
  const mh = menu.offsetHeight || 130;
  const left = Math.max(8, Math.min(window.innerWidth - mw - 8, x));
  const top = Math.max(8, Math.min(window.innerHeight - mh - 8, y));
  menu.style.left = `${left}px`;
  menu.style.top = `${top}px`;
}

function _flashControl(id) {
  const el = $(id);
  if (!el) return;
  el.classList.remove("ctrl-applied-flash");
  void el.offsetWidth;
  el.classList.add("ctrl-applied-flash");
  setTimeout(() => el.classList.remove("ctrl-applied-flash"), 1250);
}

function _refreshSolverAdviceHighlights() {
  const tb = $("solverAdviceBody");
  if (!tb) return;
  tb.querySelectorAll("tr").forEach((tr) => {
    const cid = tr.dataset.solverId || "";
    const isApplied = Boolean(state.appliedSolverId && cid && cid === state.appliedSolverId);
    tr.classList.toggle("solver-row-applied", isApplied);
    const btn = tr.querySelector(".btn-apply-solver");
    if (btn) btn.textContent = isApplied ? "적용됨" : "적용";
  });
}

function _matchesAppliedCandidate(c) {
  if (!c || !c.solve_kwargs) return false;
  const kw = c.solve_kwargs;
  const expSolver = kw.solver_mode || "auto";
  const expPrec = expSolver === "fem_3d" ? "auto" : (kw.preconditioner || "auto");
  const expPgd = kw.pgd_preset || "balanced";
  const expItd = kw.use_itd_bc === true ? "on" : (kw.use_itd_bc === false ? "off" : "auto");
  const expPcRb = Boolean(kw.use_pc_rb);
  const expChidenn = Boolean(kw.use_chidenn);
  if (($("solverMode")?.value || "auto") !== expSolver) return false;
  if (expSolver !== "fem_3d" && ($("preconditioner")?.value || "auto") !== expPrec) return false;
  if (expSolver === "hidenn_td" && ($("pgdPreset")?.value || "balanced") !== expPgd) return false;
  if (($("itdBcMode")?.value || "auto") !== expItd) return false;
  if (Boolean($("chkPcRb")?.checked) !== expPcRb) return false;
  if (Boolean($("chkChidenn")?.checked) !== expChidenn) return false;
  return true;
}

function applySolverCandidateToSidebar(c) {
  if (!c || !c.solve_kwargs) return;
  const kw = c.solve_kwargs;
  const nextSolver = kw.solver_mode || "auto";
  const nextPrec = nextSolver === "fem_3d" ? "auto" : (kw.preconditioner || "auto");
  const nextPgd = kw.pgd_preset || "balanced";
  const nextItd = kw.use_itd_bc === true ? "on" : (kw.use_itd_bc === false ? "off" : "auto");
  const nextPcRb = Boolean(kw.use_pc_rb);
  const nextChidenn = Boolean(kw.use_chidenn);

  if ($("solverMode")) $("solverMode").value = nextSolver;
  if ($("preconditioner")) $("preconditioner").value = nextPrec;
  if ($("pgdPreset")) $("pgdPreset").value = nextPgd;
  if ($("itdBcMode")) $("itdBcMode").value = nextItd;
  if ($("chkPcRb")) $("chkPcRb").checked = nextPcRb;
  if ($("chkChidenn")) $("chkChidenn").checked = nextChidenn;

  const rowPgd = $("pgdPresetRow");
  if (rowPgd) rowPgd.style.display = nextSolver === "hidenn_td" ? "" : "none";

  // Automatically switch left sidebar to [솔버·고급] + Manual(Expert) mode.
  activateInspectorTab("tabSolver");
  _setSolverUxMode("expert");
  state.appliedSolverId = c.solver_id || c.name;
  _updateAutoRouterLiveCard();
  _refreshSolverAdviceHighlights();
  ["solverMode", "preconditioner", "pgdPreset", "itdBcMode", "chkPcRb", "chkChidenn"].forEach(_flashControl);

  const parts = [nextSolver];
  if (nextSolver === "hidenn_td") parts.push(nextPgd);
  if (nextSolver !== "fem_3d" && nextPrec !== "auto") parts.push(`prec=${nextPrec}`);
  if (nextPcRb) parts.push("+PC+RB");
  if (nextSolver !== "fem_3d" && nextItd !== "auto") parts.push(`ITD=${nextItd}`);
  if (nextChidenn) parts.push("C-HiDeNN");
  showToast(`수동 적용 완료: ${c.name} → ${parts.join(" · ")}`, "success", 4200);
}

function resetSolverSettingsToAuto() {
  if ($("solverMode")) $("solverMode").value = "auto";
  if ($("preconditioner")) $("preconditioner").value = "auto";
  if ($("itdBcMode")) $("itdBcMode").value = "auto";
  if ($("pgdPreset")) $("pgdPreset").value = "balanced";
  if ($("chkPcRb")) $("chkPcRb").checked = false;
  if ($("chkChidenn")) $("chkChidenn").checked = false;
  const rowPgd = $("pgdPresetRow");
  if (rowPgd) rowPgd.style.display = "none";
  state.appliedSolverId = null;
  _updateAutoRouterLiveCard();
  _refreshSolverAdviceHighlights();
  ["solverMode", "preconditioner", "itdBcMode"].forEach(_flashControl);
  showToast("솔버 설정을 Auto (자동 라우터)로 되돌렸습니다.", "info");
}

function _wireSolverContextMenu() {
  const menu = $("solverContextMenu");
  if (!menu) return;
  $("ctxApplySolver")?.addEventListener("click", () => {
    const c = _ctxSolverCandidate;
    closeSolverContextMenu();
    if (c) applySolverCandidateToSidebar(c);
  });
  $("ctxResetAuto")?.addEventListener("click", () => {
    closeSolverContextMenu();
    resetSolverSettingsToAuto();
  });
  $("ctxInspectSolver")?.addEventListener("click", () => {
    const c = _ctxSolverCandidate;
    closeSolverContextMenu();
    if (!c) return;
    const msg = `${c.name} — ${c.rationale || ""} | 속도: ${c.benchmark_speed || "-"} | 정확도: ${c.benchmark_accuracy || "-"}${c.caveat ? " | 주의: " + c.caveat : ""}`;
    showToast(msg, "info", 6500);
  });
  document.addEventListener("click", (e) => {
    if (!menu.classList.contains("open")) return;
    if (!menu.contains(e.target)) closeSolverContextMenu();
  });
  document.addEventListener("contextmenu", (e) => {
    if (!menu.classList.contains("open")) return;
    if (!e.target.closest("#solverAdviceBody tr")) closeSolverContextMenu();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeSolverContextMenu();
  });
  window.addEventListener("resize", closeSolverContextMenu);
  window.addEventListener("scroll", closeSolverContextMenu, true);
}

function renderSolverAdviceTable(candidates, problemSummary = null, hardware = null, solverInfo = null) {
  const tb = $("solverAdviceBody");
  const meta = $("solverAdviceMeta");
  if (!tb) return;
  tb.innerHTML = "";
  const rows = candidates || [];
  state.lastAdviceRows = rows;
  if (meta) {
    if (problemSummary && hardware) {
      const ramTxt = hardware.available_ram_mb != null ? `${Math.round(hardware.available_ram_mb)} MB` : "미확인";
      const devTxt = hardware.cuda_available ? `CUDA(${hardware.cuda_device_name || "GPU"})` : "CPU 전용";
      const xoTxt = problemSummary.auto_crossover_dof != null
        ? ` · 임계 ${Number(problemSummary.auto_crossover_dof).toLocaleString()} DoF`
        : "";
      meta.textContent =
        `${problemSummary.nx}×${problemSummary.ny}×${problemSummary.nz} (${Number(problemSummary.n_dof).toLocaleString()} DoF, 채움률 ${(problemSummary.fill_ratio * 100).toFixed(1)}%)${xoTxt} · `
        + `${devTxt} · 가용 RAM ${ramTxt} · PyPARDISO ${hardware.pardiso_available ? "ON" : "OFF"} · Warp ${hardware.warp_available ? "ON" : "OFF"} (행 우클릭: 수동 적용)`;
    } else if (solverInfo) {
      const db = solverInfo.direct_backend === "pypardiso" ? "PyPARDISO" : "SuperLU";
      const xo = solverInfo.auto_crossover_dof ?? solverInfo.router_decision?.auto_crossover_dof;
      const xoTxt = xo != null ? ` · 임계 ${Number(xo).toLocaleString()} DoF (${db})` : ` · 백엔드 ${db}`;
      const s05 = (solverInfo.smart_suggestions || []).some((s) => s.code === "S05_LARGE_SMOOTH_TD")
        ? " · S05(≥42k TD) 팁 활성"
        : "";
      meta.textContent = `실행 솔버: ${solverInfo.effective_solver} (${solverInfo.effective_preconditioner || "none"})${xoTxt}${s05} (행 우클릭: 수동 적용)`;
    }
  }
  if (rows.length === 0) {
    tb.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--muted)">추천 데이터 없음</td></tr>`;
    return;
  }
  rows.forEach((c) => {
    const tr = document.createElement("tr");
    const cid = c.solver_id || c.name || "";
    tr.dataset.solverId = cid;
    const isApplied = Boolean(state.appliedSolverId && cid === state.appliedSolverId);
    if (isApplied) tr.classList.add("solver-row-applied");
    const rk = c.eligible ? (c.rank === 1 ? `<b>#${c.rank}</b>` : `#${c.rank}`) : "제외";
    const stMap = { ready: "PASS", roadmap: "INFO", installable: "INFO", unavailable: "WARN" };
    const stCls = stMap[c.status] || "INFO";
    const stLbl = String(c.status || "").toUpperCase();
    const memTxt = `${Number(c.est_peak_mem_mb).toFixed(1)} MB (${c.memory_tier}${c.oom_risk ? ", OOM!" : ""})`;
    const hasKw = c.eligible && c.status === "ready" && c.solve_kwargs && Object.keys(c.solve_kwargs).length > 0;
    const tipTxt = `${c.caveat ? `${c.rationale} | 주의: ${c.caveat}` : c.rationale} (우클릭: 컨텍스트 메뉴)`;
    const subReason = c.caveat
      ? `${c.rationale} · ⚠ ${c.caveat}`
      : (c.rationale || "");
    tr.title = tipTxt;
    tr.innerHTML =
      `<td>${rk}</td>`
      + `<td style="text-align:left;font-weight:${c.rank === 1 && c.eligible ? "700" : "500"}">${escapeHtml(c.name)}${subReason ? `<div class="solver-sub-reason">${escapeHtml(subReason)}</div>` : ""}</td>`
      + `<td><span class="badge ${escapeHtml(stCls)}">${escapeHtml(stLbl)}</span></td>`
      + `<td>${c.eligible ? Number(c.recommended_score).toFixed(1) : "-"}</td>`
      + `<td>${escapeHtml(memTxt)}</td>`
      + `<td style="text-align:left;font-size:9.5px">${escapeHtml(c.benchmark_speed)}</td>`
      + `<td style="text-align:left;font-size:9.5px">${escapeHtml(c.benchmark_accuracy)}</td>`
      + `<td>${hasKw ? `<button type="button" class="ghost btn-apply-solver" style="padding:1px 6px;font-size:9.5px">${isApplied ? "적용됨" : "적용"}</button>` : `<span class="hint">-</span>`}</td>`;
    tr.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      openSolverContextMenu(c, e.clientX, e.clientY);
    });
    if (hasKw) {
      const btn = tr.querySelector(".btn-apply-solver");
      btn.onclick = () => applySolverCandidateToSidebar(c);
    }
    tb.appendChild(tr);
  });
}

function refreshProfileCharts() {
  if ($("analysisType").value !== "dynamic" || !state.profileData) {
    renderEmptyDynamicNotice($("forceSvg"), "정하중 모드 또는 동하중 프로파일 없음");
    renderEmptyDynamicNotice($("momentSvg"), "정하중 모드 또는 동하중 프로파일 없음");
    return;
  }
  const pd = state.profileData;
  const scales = getAxisScales();
  const eslT = (state.lastResult?.timeseries?.esl_t_ms && $("analysisType").value === "dynamic")
    ? state.lastResult.timeseries.esl_t_ms
    : pd.esl_t_ms || [];

  renderThreeAxisChart($("forceSvg"), {
    t_ms: pd.t_ms,
    series: { Fx: pd.Fx, Fy: pd.Fy, Fz: pd.Fz },
    keys: ["Fx", "Fy", "Fz"],
    scales: scales.slice(0, 3),
    esl_t_ms: eslT,
    unit: "N",
    visible: state.axisVisible,
  });
  renderThreeAxisChart($("momentSvg"), {
    t_ms: pd.t_ms,
    series: { Mx: pd.Mx, My: pd.My, Mz: pd.Mz },
    keys: ["Mx", "My", "Mz"],
    scales: scales.slice(3, 6),
    esl_t_ms: eslT,
    unit: "N·m",
    visible: state.axisVisible,
  });
}

function refreshAllCharts() {
  if (state.lastDynamicResponse && (!state.frames || state.frames.length === 0)) {
    renderDynamicResponseChart($("convSvg"), state.lastDynamicResponse);
    refreshProfileCharts();
    return;
  }
  const frames = state.frames || [];
  let history = [];
  let vfHistory = [];
  const outerBoundaries = [];
  if (frames.length > 0) {
    history = frames.map((f) => f.obj);
    vfHistory = frames.map((f) => f.vf);
    let lastO = -1;
    frames.forEach((f, i) => {
      if ((f.outer_cycle ?? 0) !== lastO) {
        lastO = f.outer_cycle ?? 0;
        if (i > 0) outerBoundaries.push({ idx: i, outer: lastO + 1 });
      }
    });
  } else if (state.lastResult?.metrics?.compliance_history) {
    history = state.lastResult.metrics.compliance_history;
  }
  const normalized = Boolean(state.lastResult?.solver_info?.normalize_loadcases || $("chkNormLoadcases").checked);
  renderConvergenceChart($("convSvg"), {
    history,
    vfHistory,
    outerBoundaries,
    activeIdx: state.activeFrameIdx,
    normalized,
    onSelectIndex: (idx) => {
      if (state.frames.length > 0 && idx >= 0 && idx < state.frames.length) {
        selectFrame(idx);
      }
    },
  });
  refreshProfileCharts();
}

// ---------- Audit / Outer ESL / ESL LoadCases Tables ----------
function renderAdvisories(advisories, routerDecision = null, smartSuggestions = []) {
  const box = $("advisoryList");
  if (!box) return;
  box.innerHTML = "";
  if (routerDecision && routerDecision.reason) {
    const rd = document.createElement("div");
    rd.className = "audit-item";
    const db = routerDecision.direct_backend === "pypardiso" ? "PyPARDISO" : "SuperLU";
    const isAuto = String(routerDecision.requested_solver_mode || "auto") === "auto";
    const hdrTag = isAuto ? "[AUTO ROUTER]" : "[SOLVER PLAN]";
    const badgeTag = isAuto ? "AUTO" : "MANUAL";
    const xoTxt = routerDecision.auto_crossover_dof != null
      ? ` · 임계 ${Number(routerDecision.auto_crossover_dof).toLocaleString()} DoF`
      : "";
    rd.innerHTML =
      `<div><div style="font-weight:600;font-size:10.5px">${hdrTag} ${escapeHtml(routerDecision.reason)}</div>`
      + `<div class="hint" style="font-size:9.5px">직접해 백엔드: ${escapeHtml(db)}${xoTxt} · 전처리기: ${escapeHtml(routerDecision.effective_preconditioner || "none")} · +ITD: ${routerDecision.use_itd_bc ? "ON" : "OFF"} · +PC+RB: ${routerDecision.use_pc_rb ? "ON" : "OFF"}</div>`
      + `</div><span class="badge PASS">${badgeTag}</span>`;
    box.appendChild(rd);
  }
  (smartSuggestions || []).forEach((s) => {
    const sev = String(s.severity || "info").toUpperCase();
    const badgeCls = sev === "WARN" || sev === "CAUTION" ? "WARN" : "INFO";
    const div = document.createElement("div");
    div.className = "audit-item";
    div.innerHTML =
      `<div><div style="font-weight:600;font-size:10.5px">[${escapeHtml(s.code)}] ${escapeHtml(s.title)}</div>`
      + `<div class="hint" style="font-size:9.5px">${escapeHtml(s.message)}</div>`
      + `</div><span class="badge ${escapeHtml(badgeCls)}">TIP</span>`;
    box.appendChild(div);
  });
  (advisories || []).forEach((a) => {
    const sev = String(a.severity || "info").toUpperCase();
    const badgeCls = sev === "WARN" || sev === "CAUTION" ? "WARN" : "INFO";
    const div = document.createElement("div");
    div.className = "audit-item";
    div.title = a.recommendation || "";
    div.innerHTML =
      `<div><div style="font-weight:600;font-size:10.5px">[${escapeHtml(a.code)}] ${escapeHtml(a.title)}</div>`
      + `<div class="hint" style="font-size:9.5px">${escapeHtml(a.message)}</div>`
      + (a.recommendation ? `<div class="hint" style="font-size:9.5px;color:var(--accent)">→ ${escapeHtml(a.recommendation)}</div>` : "")
      + `</div><span class="badge ${escapeHtml(badgeCls)}">${escapeHtml(sev)}</span>`;
    box.appendChild(div);
  });
}

function renderAudit(checks) {
  const box = $("auditList");
  box.innerHTML = "";
  (checks || []).forEach((c) => {
    const div = document.createElement("div");
    div.className = "audit-item";
    div.innerHTML = `<div><div style="font-weight:600">${escapeHtml(c.name)}</div><div class="hint" style="font-size:10px">${escapeHtml(c.value)}</div></div><span class="badge ${escapeHtml(c.status)}">${escapeHtml(c.status)}</span>`;
    box.appendChild(div);
  });
}

function renderOuterLog(records) {
  const tb = $("outerLogBody");
  tb.innerHTML = "";
  if (!records || records.length === 0) {
    tb.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--muted)">Outer ESL 이력 없음</td></tr>`;
    return;
  }
  records.forEach((r) => {
    const tr = document.createElement("tr");
    const dEsl = r.esl_rel_change == null ? "-" : (r.esl_rel_change * 100).toFixed(2) + "%";
    const dRho = r.rho_rel_change == null ? "-" : (r.rho_rel_change * 100).toFixed(2) + "%";
    tr.innerHTML = `<td>O${r.outer_cycle + 1}</td><td>${r.n_inner_iters}</td><td>${r.f1_hz}</td><td>${r.daf}</td><td>${dEsl}</td><td>${dRho}</td><td>${r.final_compliance_Nmm}</td>`;
    tb.appendChild(tr);
  });
}

function renderEslTable(cases, arrows) {
  const tb = $("eslTableBody");
  tb.innerHTML = "";
  if (!cases || cases.length === 0) {
    tb.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--muted)">로드케이스 없음</td></tr>`;
    return;
  }
  cases.forEach((c, idx) => {
    const tr = document.createElement("tr");
    tr.className = "esl-row" + (idx === 0 ? " active" : "");
    const myDisp = c.mode === "SPCD" ? `${c.My_Nmm}°` : `${(c.My_Nmm / 1000).toFixed(1)}`;
    tr.innerHTML = `<td style="text-align:left"><b>${escapeHtml(c.esl_id)}</b></td><td>${escapeHtml(c.t_ms)}</td><td>${escapeHtml(c.Fx_N)}</td><td>${escapeHtml(c.Fz_N)}</td><td>${escapeHtml(myDisp)}</td><td>${escapeHtml(c.inertia_norm_N)}</td>`;
    tr.onclick = () => {
      document.querySelectorAll(".esl-row").forEach((el) => el.classList.remove("active"));
      tr.classList.add("active");
      state.activeLoadIdx = idx;
      if ($("analysisType").value === "static" && state.liveArrows) {
        viewer?.renderLoadArrows(state.liveArrows, idx, $("chkAllArrows").checked, getArrowRefs());
      } else {
        viewer?.renderLoadArrows(arrows, idx, $("chkAllArrows").checked, getArrowRefs());
      }
    };
    tb.appendChild(tr);
  });
}

// ---------- Iteration Frame Playback (Compressed uint8 Base64) ----------
function decodeFrameVoxels(idx, frameObj, rhoU8, valU8) {
  if (!state.activeFlatCoords || !rhoU8) return null;
  const n = rhoU8.length;
  const out = new Array(n);
  const c = state.activeFlatCoords;
  for (let i = 0; i < n; i++) {
    const rho = rhoU8[i] / 255.0;
    const val = valU8 ? valU8[i] / 255.0 : rho;
    const elemIdx = state.activeFlatIdx ? state.activeFlatIdx[i] : null;
    out[i] = {
      x: c[3 * i], y: c[3 * i + 1], z: c[3 * i + 2], rho, val,
      elem_idx: elemIdx,
      region: elemIdx != null ? (state.regionByElem.get(elemIdx) || "design") : "design",
    };
  }
  return out;
}

async function selectFrame(idx) {
  if (!state.frames || idx < 0 || idx >= state.frames.length) return;
  state.activeFrameIdx = idx;
  $("slFrame").value = String(idx);
  const fr = state.frames[idx];
  $("pbInfo").textContent =
    `${idx + 1}/${state.frames.length} · O${(fr.outer_cycle ?? 0) + 1}·#${fr.eval_idx ?? idx + 1} · β=${fr.beta ?? "-"} · vf=${((fr.vf ?? 0) * 100).toFixed(1)}% · M_nd=${fr.mnd ?? "-"}%`;

  let decoded = state.frameCache.get(idx);
  if (!decoded) {
    if (fr.rho_u8) {
      decoded = { rhoU8: decodeUint8Base64(fr.rho_u8), valU8: decodeUint8Base64(fr.val_u8) };
      state.frameCache.set(idx, decoded);
    } else if (state.completedJobId) {
      try {
        const fetched = await fetchJobFrame(state.completedJobId, idx);
        if (state.activeFrameIdx !== idx) return;
        decoded = { rhoU8: decodeUint8Base64(fetched.rho_u8), valU8: decodeUint8Base64(fetched.val_u8) };
        state.frameCache.set(idx, decoded);
      } catch (err) {
        if (state.activeFrameIdx !== idx) return;
        showToast(`프레임 로드 실패: ${err.message}`, "error");
        return;
      }
    }
  }
  if (state.activeFrameIdx !== idx) return;
  if (decoded) {
    const vox = decodeFrameVoxels(idx, fr, decoded.rhoU8, decoded.valU8);
    if (vox) renderCurrentScene(vox, fr);
  }
  refreshAllCharts();
}

function stopPlayback() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  $("btnPlay").textContent = "▶ 재생";
}

function togglePlayback() {
  if (!state.frames || state.frames.length < 2) return;
  if (state.playTimer) {
    stopPlayback();
    return;
  }
  $("btnPlay").textContent = "⏸ 정지";
  const delay = parseInt($("playSpeed").value || "220", 10);
  state.playTimer = setInterval(() => {
    const next = (state.activeFrameIdx + 1) % state.frames.length;
    selectFrame(next);
  }, delay);
}

$("btnPlay").onclick = togglePlayback;
$("playSpeed").onchange = () => {
  if (state.playTimer) {
    stopPlayback();
    togglePlayback();
  }
};
$("slFrame").oninput = (e) => {
  stopPlayback();
  selectFrame(parseInt(e.target.value, 10));
};

// ---------- Viewport Filter Listeners ----------
$("fieldMode").onchange = () => {
  if (state.activeFrameIdx >= 0 && state.frameCache.has(state.activeFrameIdx)) selectFrame(state.activeFrameIdx);
  else renderCurrentScene();
};
$("slRho").oninput = (e) => {
  $("lblRho").textContent = (+e.target.value).toFixed(2);
  if (state.activeFrameIdx >= 0 && state.frameCache.has(state.activeFrameIdx)) selectFrame(state.activeFrameIdx);
  else renderCurrentScene();
};
[["slClipX", "lblClipX"], ["slClipY", "lblClipY"], ["slClipZ", "lblClipZ"]].forEach(([sid, lid]) => {
  $(sid).oninput = (e) => {
    $(lid).textContent = `${e.target.value}%`;
    if (state.activeFrameIdx >= 0 && state.frameCache.has(state.activeFrameIdx)) selectFrame(state.activeFrameIdx);
    else renderCurrentScene();
  };
});
["flipX", "flipY", "flipZ", "chkBBox", "chkGhost", "chkEdges", "chkCadOverlay", "chkUndeformed"].forEach((id) => {
  if (!$(id)) return;
  $(id).onchange = () => {
    if (state.activeFrameIdx >= 0 && state.frameCache.has(state.activeFrameIdx)) selectFrame(state.activeFrameIdx);
    else renderCurrentScene();
  };
});
$("chkAllArrows").onchange = () => {
  refreshLoadVectorDisplay();
};

// ---------- Build Job Payload & Run Async SSE Job ----------
function buildRunPayload() {
  const mode = $("analysisType").value;
  const dims = getMeshInputs();
  const proc = getSelectedProcessConstraint();
  const sym = getSelectedSymmetry();
  const splitRaw = $("splitIndex").value.trim();

  let staticLoadcases = null;
  if (mode === "static") {
    staticLoadcases = Array.from($("lcContainer").children).map((el) => ({
      name: el.querySelector(".lc-name").value || "LC",
      weight: +(el.querySelector(".lc-w").value || 1.0),
      bc_type: el.querySelector(".lc-type").value,
      force_N: [+(el.querySelector(".fx").value || 0), +(el.querySelector(".fy").value || 0), +(el.querySelector(".fz").value || 0)],
      moment_Nmm: [+(el.querySelector(".mx").value || 0), +(el.querySelector(".my").value || 0), +(el.querySelector(".mz").value || 0)],
      disp_mm: [+(el.querySelector(".ux").value || 0), +(el.querySelector(".uy").value || 0), +(el.querySelector(".uz").value || 0)],
      rot_deg: [+(el.querySelector(".rx").value || 0), +(el.querySelector(".ry").value || 0), +(el.querySelector(".rz").value || 0)],
    }));
  }

  const outerIters = mode === "dynamic" ? Math.max(1, parseInt($("outerEslIters").value || "3", 10)) : null;
  const innerIters = mode === "dynamic" ? Math.max(1, parseInt($("innerEslIters").value || "20", 10)) : null;
  const nIter = mode === "dynamic"
    ? outerIters * innerIters
    : Math.max(1, parseInt($("nIter").value || "20", 10));

  return {
    model_id: state.activeModelId,
    analysis_type: mode,
    E_mpa: +(parseFloat($("eMpa").value) || 70000),
    nu: +(parseFloat($("nuVal").value) || 0.33),
    density_kg_m3: +(parseFloat($("rhoKg").value) || 2700),
    vol_frac: +(parseFloat($("volFrac").value) || 0.35),
    n_iter: nIter,
    outer_esl_iters: outerIters,
    inner_esl_iters: innerIters,
    esl_tol: +(parseFloat($("eslTol").value) || 0.03),
    nx: dims.nx,
    ny: dims.ny,
    nz: dims.nz,
    mesh_mode: $("meshMode") ? $("meshMode").value : "auto",
    load_scale: mode === "dynamic"
      ? +(parseFloat($("loadScale").value) || 1.0)
      : +(parseFloat($("staticLoadScale").value) || 1.0),
    axis_scales: mode === "dynamic" ? getAxisScales() : [1, 1, 1, 1, 1, 1],
    static_loadcases: staticLoadcases,
    dynamic_source: mode === "dynamic" ? $("dynSource").value : null,
    aggregation: $("aggregation").value,
    process_constraint: proc,
    process_axis: parseInt($("processAxis").value || "2", 10),
    draw_reverse: $("chkDrawReverse").checked,
    split_index: proc === "split_draw" && splitRaw !== "" ? parseInt(splitRaw, 10) : null,
    symmetry: sym,
    cyclic_order: parseInt($("cyclicOrder").value || "4", 10),
    cyclic_axis: parseInt($("cyclicAxis").value || "0", 10),
    mindim_voxels: $("chkMindim").checked ? Math.max(1, parseInt($("mindimVoxels").value || "1", 10)) : 1,
    maxdim_mm: $("chkMaxdim").checked ? +(parseFloat($("maxdimMm").value) || 60.0) : null,
    min_freq_hz: $("chkMinFreq").checked ? +(parseFloat($("minFreqHz").value) || 80.0) : null,
    max_stress_mpa: $("chkMaxStress").checked ? +(parseFloat($("maxStressMpa").value) || 250.0) : null,
    optimizer: $("optimizer").value,
    solver_mode: $("solverMode").value,
    preconditioner: $("preconditioner") ? $("preconditioner").value : "auto",
    pgd_preset: $("pgdPreset") ? $("pgdPreset").value : "balanced",
    use_chidenn: $("chkChidenn").checked,
    use_itd_bc: $("itdBcMode")
      ? ($("itdBcMode").value === "on" ? true : ($("itdBcMode").value === "off" ? false : null))
      : null,
    use_pc_rb: ($("chkPcRb") && $("chkPcRb").checked)
      ? true
      : ($("solverMode").value === "auto" ? null : false),
    dynamic_method: mode === "dynamic" ? $("dynamicMethod").value : "esl",
    fast_iter: $("chkFastIter").checked,
    include_inertia_sensitivity: $("chkInertiaSens").checked,
    normalize_loadcases: $("chkNormLoadcases").checked,
    mma_obj_scale: Math.max(1e-4, parseFloat($("mmaObjScale").value) || 10.0),
    initial_density: Math.min(0.99, Math.max(0.01,
      parseFloat($("rhoInit").value) || (parseFloat($("volFrac").value) || 0.35))),
    load_element_indices: state.loadSelected.size > 0 ? [...state.loadSelected].sort((a, b) => a - b) : null,
    auto_verify_kratos: Boolean($("chkAutoKratos")?.checked),
  };
}

function canContinueOptimization() {
  return Boolean(state.lastResult && !state.isPreview && state.completedJobId);
}

function updateContinueState() {
  $("btnContinue").disabled = state.running || !canContinueOptimization();
  $("btnReset").disabled = state.running;
}

function setRunningUI(running) {
  state.running = running;
  $("btnRun").disabled = running;
  $("btnRun").textContent = running ? "계산 중..." : "▶ 위상최적화 실행";
  if ($("btnAnalyze")) {
    const isDyn = $("analysisType").value === "dynamic";
    $("btnAnalyze").disabled = running;
    $("btnAnalyze").textContent = running ? "해석 중..." : (isDyn ? "🔍 단독 동해석" : "🔍 단독 정해석");
  }
  $("btnCancel").style.display = running ? "inline-block" : "none";
  $("progressWrap").classList.toggle("show", running);
  $("progressText").style.display = running ? "block" : "none";
  if (!running) $("progressFill").style.width = "0%";
  updateContinueState();
}

function applyFinishedResult(jobId, data) {
  state.currentJobId = jobId;
  state.completedJobId = jobId;
  state.activeJobId = null;
  state.lastResult = data;
  state.isPreview = false;
  state.compareMode = false;
  state.meshApplied = { nx: data.model.nx, ny: data.model.ny, nz: data.model.nz };
  state.frameCache.clear();
  state.frames = data.frames || [];
  state.activeFlatCoords = null;

  if (data.active_flat_coords && data.active_flat_coords.length > 0) {
    state.activeFlatCoords = new Float32Array(data.active_flat_coords);
  }
  state.activeFlatIdx = data.active_flat_idx ? new Int32Array(data.active_flat_idx) : null;
  state.regionByElem = new Map((data.voxels || []).filter((v) => v.elem_idx != null).map((v) => [v.elem_idx, v.region || v.role || "design"]));

  // Enable playback slider if frames exist
  if (state.frames.length > 0) {
    $("slFrame").min = "0";
    $("slFrame").max = String(state.frames.length - 1);
    $("slFrame").disabled = false;
    $("btnPlay").disabled = state.frames.length < 2;
    selectFrame(state.frames.length - 1);
  } else {
    state.activeFrameIdx = -1;
    $("slFrame").disabled = true;
    $("btnPlay").disabled = true;
    $("pbInfo").textContent = "프레임 없음";
    renderCurrentScene();
  }

  state.previewBaseArrows = data.load_arrows || [];
  state.liveArrows = data.load_arrows || [];
  state.activeLoadIdx = 0;
  data.rbe_origin = data.rbe_origin || data.load_arrows?.[0]?.origin || [data.bbox?.[0] || 0, 0, 0];
  data.load_points = data.load_points || [];
  viewer?.renderSpcCones(data.fixed_points || [], Math.min(...(data.voxel_size || [10])));
  refreshSpiderFromSelection();
  updateLoadSelInfo();
  refreshLoadVectorDisplay(0);
  renderAudit(data.audit_checks || []);
  renderAdvisories(
    data.solver_info?.router_advisories || [],
    data.solver_info?.router_decision || null,
    data.solver_info?.smart_suggestions || [],
  );
  if (Array.isArray(data.solver_info?.solver_rankings) && data.solver_info.solver_rankings.length > 0) {
    renderSolverAdviceTable(data.solver_info.solver_rankings, null, null, data.solver_info);
  }
  renderEslTable(data.extracted_esl_loadcases || [], data.load_arrows || []);
  renderOuterLog(data.outer_esl_history || []);
  if (data.timeseries && $("analysisType").value === "dynamic" && state.profileData) {
    state.profileData.esl_t_ms = data.timeseries.esl_t_ms || [];
  }
  refreshAllCharts();
  setExportButtonsEnabled(true);
  if (data.kratos_verification) {
    renderKratosBadge(data.kratos_verification);
  } else {
    $("kratosBadge").style.display = "none";
  }

  updateContinueState();
  const statusMsg = data.cancelled ? "중지됨 — 현재까지 최적 형상 표시" : `최적화 완료 (${data.solver_info?.elapsed_s ?? "-"}s)`;
  showToast(statusMsg, data.cancelled ? "warn" : "success");

  // Update floating KPI chip strip in 3D viewport
  const strip = $("kpiStrip");
  if (strip && data.metrics) {
    const m = data.metrics;
    const si = data.solver_info || {};
    const kTxt = si.effective_solver === "fem_3d" ? "Sparse K" : "0 B K";
    strip.innerHTML =
      `<span class="kpi-chip">솔버 <b class="kpi-chip-val">${escapeHtml(_formatAppliedSolverTag(si))}</b></span>`
      + `<span class="kpi-chip">메모리 <b class="kpi-chip-val">${kTxt}</b></span>`
      + `<span class="kpi-chip">C <b class="kpi-chip-val">${m.final_compliance_Nmm != null ? Number(m.final_compliance_Nmm).toFixed(1) : "-"}</b></span>`
      + `<span class="kpi-chip">f1 <b class="kpi-chip-val">${m.f1_hz != null ? Number(m.f1_hz).toFixed(1) + " Hz" : "-"}</b></span>`
      + `<span class="kpi-chip">DAF <b class="kpi-chip-val">${m.daf != null ? Number(m.daf).toFixed(2) + "×" : "-"}</b></span>`
      + `<span class="kpi-chip">시간 <b class="kpi-chip-val">${si.elapsed_s ?? "-"}s</b></span>`;
    strip.classList.add("show");
  }
}

async function launchOptimizationJob(payload, label = "") {
  if (state.running) return;
  stopPlayback();
  if (payload.nx * payload.ny * payload.nz > 20000) {
    showToast("복셀 수가 20,000 한도를 초과했습니다.", "error");
    return;
  }
  setRunningUI(true);
  $("progressText").textContent = label ? `${label} 작업 생성 중...` : "작업 생성 중...";
  try {
    const startResp = await startOptimizationJob(payload);
    const jobId = startResp.job_id;
    state.activeJobId = jobId;
    state.activeSSE?.close();
    state.activeSSE = subscribeJobEvents(jobId, {
      onProgress: (ev) => {
        const pct = Math.max(0, Math.min(100, (ev.step / Math.max(ev.total_steps || 1, 1)) * 100));
        $("progressFill").style.width = `${pct.toFixed(1)}%`;
        $("progressText").textContent =
          `${label ? label + " · " : ""}O${(ev.outer_cycle ?? 0) + 1} · ${ev.step}/${ev.total_steps || "?"} · C=${ev.obj ? ev.obj.toExponential(2) : "-"} · vf=${ev.vf != null ? (ev.vf * 100).toFixed(1) + "%" : "-"} · β=${ev.beta ?? "-"}`;
      },
      onDone: (ev) => {
        state.activeSSE = null;
        setRunningUI(false);
        applyFinishedResult(jobId, ev.result);
      },
      onError: (ev) => {
        state.activeSSE = null;
        state.activeJobId = null;
        state.currentJobId = state.completedJobId;
        setRunningUI(false);
        showToast(`오류: ${ev.detail || "작업 실패"}`, "error", 6000);
      },
    });
  } catch (err) {
    setRunningUI(false);
    showToast(`오류: ${err.message}`, "error", 6000);
  }
}

$("btnRun").onclick = async () => {
  state.lastDynamicResponse = null;
  await launchOptimizationJob(buildRunPayload());
};

function applyStandaloneAnalysisResult(data) {
  stopPlayback();
  state.isPreview = false;
  state.compareMode = false;
  state.currentJobId = null;
  state.completedJobId = null;
  state.activeJobId = null;
  state.frames = [];
  state.frameCache.clear();
  state.activeFlatCoords = null;
  state.activeFlatIdx = null;
  state.activeFrameIdx = -1;
  state.lastResult = data;
  state.lastDynamicResponse = data.dynamic_response || null;
  state.regionByElem = new Map((data.voxels || []).filter((v) => v.elem_idx != null).map((v) => [v.elem_idx, v.region || v.role || "design"]));
  state.previewBaseArrows = data.load_arrows || [];
  state.liveArrows = data.load_arrows || [];
  state.activeLoadIdx = 0;
  $("slFrame").disabled = true;
  $("btnPlay").disabled = true;
  $("pbInfo").textContent = "단독 해석 결과 (프레임 없음)";
  // Auto-switch scalar field to von Mises stress for standalone FE readability
  if ($("fieldMode") && $("fieldMode").value === "density") $("fieldMode").value = "von_mises";
  renderCurrentScene();
  viewer?.renderSpcCones(data.fixed_points || [], Math.min(...(data.voxel_size || [10])));
  refreshSpiderFromSelection();
  refreshLoadVectorDisplay(0);
  renderAudit(data.audit_checks || []);
  renderAdvisories([]);
  renderEslTable(data.extracted_esl_loadcases || [], data.load_arrows || []);
  refreshAllCharts();
  if (data.dynamic_response) setChartTab("conv");
  setExportButtonsEnabled(false);
  if ($("btnExportJson")) $("btnExportJson").disabled = false;
  updateContinueState();

  const strip = $("kpiStrip");
  if (strip && data.metrics) {
    const m = data.metrics;
    const si = data.solver_info || {};
    const kTxt = (si.k_mem_mb || 0) <= 0 ? "0 B K" : `${Number(si.k_mem_mb).toFixed(1)} MB`;
    strip.innerHTML =
      `<span class="kpi-chip">솔버 <b class="kpi-chip-val">${escapeHtml(_formatAppliedSolverTag(si))}</b></span>`
      + `<span class="kpi-chip">메모리 <b class="kpi-chip-val">${kTxt}</b></span>`
      + `<span class="kpi-chip" title="요소 중심 P99 응력${m.vm_gp_max_mpa != null ? ' · 가우스점 최대 ' + Number(m.vm_gp_max_mpa).toFixed(2) + ' MPa' : ''}">σ_P99 <b class="kpi-chip-val">${m.vm_p99_mpa != null ? Number(m.vm_p99_mpa).toFixed(2) + " MPa" : "-"}</b>${m.vm_gp_max_mpa != null ? ` <small style="opacity:.78">(GP ${Number(m.vm_gp_max_mpa).toFixed(1)})</small>` : ""}</span>`
      + `<span class="kpi-chip">|u|max <b class="kpi-chip-val">${m.max_disp_mm != null ? Number(m.max_disp_mm).toFixed(4) + " mm" : "-"}</b></span>`
      + (m.f1_hz != null ? `<span class="kpi-chip">f1 <b class="kpi-chip-val">${Number(m.f1_hz).toFixed(1)} Hz</b></span>` : "")
      + (m.daf != null ? `<span class="kpi-chip">DAF <b class="kpi-chip-val">${Number(m.daf).toFixed(2)}×</b></span>` : "")
      + `<span class="kpi-chip">시간 <b class="kpi-chip-val">${si.elapsed_s ?? "-"}s</b></span>`;
    strip.classList.add("show");
  }
}

if ($("btnAnalyze")) {
  $("btnAnalyze").onclick = async () => {
    if (state.running) return;
    const p = buildRunPayload();
    if (p.nx * p.ny * p.nz > 20000) {
      showToast("복셀 수가 20,000 한도를 초과했습니다.", "error");
      return;
    }
    setRunningUI(true);
    $("progressFill").style.width = "45%";
    $("progressText").textContent = p.analysis_type === "dynamic" ? "단독 동해석 수행 중..." : "단독 정해석 수행 중...";
    try {
      const res = await runStandaloneAnalysis({
        model_id: p.model_id,
        analysis_type: p.analysis_type,
        mesh_mode: $("meshMode")?.value || "auto",
        hex_formulation: $("hexFormulation")?.value || "standard",
        n_sub: 2,
        E_mpa: p.E_mpa,
        nu: p.nu,
        density_kg_m3: p.density_kg_m3,
        nx: p.nx,
        ny: p.ny,
        nz: p.nz,
        load_scale: p.load_scale,
        axis_scales: p.axis_scales,
        static_loadcases: p.static_loadcases,
        dynamic_source: p.dynamic_source,
        solver_mode: p.solver_mode,
        preconditioner: p.preconditioner,
        pgd_preset: p.pgd_preset,
        use_chidenn: p.use_chidenn,
        use_itd_bc: p.use_itd_bc,
        dynamic_algo: $("dynAlgo")?.value || "dyn_fem_modal",
        damping_zeta: 0.03,
        n_modes: 6,
        load_element_indices: p.load_element_indices,
      });
      setRunningUI(false);
      applyStandaloneAnalysisResult(res);
      showToast(`단독 ${p.analysis_type === "dynamic" ? "동해석" : "정해석"} 완료 (${res.solver_info?.elapsed_s ?? "-"}s)`, "success");
    } catch (err) {
      setRunningUI(false);
      showToast(`단독 해석 실패: ${err.message}`, "error", 6000);
    }
  };
}

$("btnContinue").onclick = async () => {
  if (state.running) return;
  if (!canContinueOptimization()) {
    showToast("먼저 위상최적화를 완료해야 +1 반복을 진행할 수 있습니다.", "warn");
    return;
  }
  const payload = buildRunPayload();
  if (payload.analysis_type === "static") {
    payload.n_iter = 1;
    payload.outer_esl_iters = null;
    payload.inner_esl_iters = null;
  } else {
    payload.n_iter = 1;
    payload.outer_esl_iters = 1;
    payload.inner_esl_iters = 1;
  }
  payload.warm_start_job_id = state.completedJobId;
  await launchOptimizationJob(payload, "+1 반복");
};

$("btnReset").onclick = () => {
  if (state.running) return;
  stopPlayback();
  resetOptimizationResults();
  loadModelPreview(state.activeModelId, false);
  showToast("최적화 결과를 초기화했습니다.", "info");
};

$("volFrac").oninput = () => {
  if (state.rhoInitAuto) $("rhoInit").value = $("volFrac").value;
};
$("rhoInit").oninput = () => {
  const rv = parseFloat($("rhoInit").value);
  const vf = parseFloat($("volFrac").value);
  state.rhoInitAuto = Number.isFinite(rv) && Number.isFinite(vf) && Math.abs(rv - vf) < 1e-9;
};

if (viewer) {
  viewer.onElementPick = (elemIdx) => {
    if (state.loadSelected.has(elemIdx)) state.loadSelected.delete(elemIdx);
    else state.loadSelected.add(elemIdx);
    viewer.setSelectedElements([...state.loadSelected]);
    refreshSpiderFromSelection();
    updateLoadSelInfo();
    refreshLoadVectorDisplay(state.activeLoadIdx);
  };
}

$("btnSelectMode").onclick = () => {
  if (!viewer) return;
  state.selectionMode = !state.selectionMode;
  viewer.setSelectionMode(state.selectionMode);
  const btn = $("btnSelectMode");
  btn.textContent = state.selectionMode ? "편집 종료" : "하중 영역 편집";
  btn.classList.toggle("active", state.selectionMode);
  btn.classList.toggle("select-mode", state.selectionMode);
  $("mouseHint").textContent = state.selectionMode
    ? "하중 영역 편집: 요소를 클릭해 선택/취소 (드래그 회전 비활성)"
    : (MOUSE_HINTS[$("mousePreset").value] || MOUSE_HINTS.hypermesh);
};

$("btnClearLoadSel").onclick = () => {
  clearLoadSelection();
  showToast("기본 하중면으로 복원했습니다.", "info");
};

$("btnCancel").onclick = async () => {
  const targetId = state.activeJobId || state.currentJobId;
  if (!targetId) return;
  try {
    await cancelOptimizationJob(targetId);
    $("progressText").textContent = "중지 요청됨 — 현재 반복 종료 후 최적해 저장 중...";
    showToast("중지 요청을 전달했습니다.", "warn");
  } catch (err) {
    showToast(`중지 요청 실패: ${err.message}`, "error");
  }
};

// ---------- Exports & Kratos Independent Verification ----------
$("btnExportStl").onclick = () => { if (state.completedJobId) window.open(getExportUrl(state.completedJobId, "stl"), "_blank"); };
$("btnExportVtk").onclick = () => { if (state.completedJobId) window.open(getExportUrl(state.completedJobId, "vtk"), "_blank"); };
$("btnExportKratos").onclick = () => { if (state.completedJobId) window.open(getExportUrl(state.completedJobId, "kratos"), "_blank"); };

function renderKratosBadge(rep) {
  const el = $("kratosBadge");
  if (!el || !rep) return;
  const modeTag = rep.material_mode === "binary" ? "0/1" : "SIMP";
  const f1Kr = rep.modal?.frequencies_hz?.[0];
  const gapF = rep.surrogate_gap?.freq_gap_pct;
  const gapU = rep.surrogate_gap?.disp_gap_pct;
  const vmKr = rep.static?.vm_max_mpa;
  const mnd = rep.grayness_mnd_pct;
  const verdict = rep.verdict || (gapF <= 10 ? "PASS" : "WARN");
  const cls = verdict === "PASS" ? "PASS" : (verdict === "WARN" ? "WARN" : "FAIL");
  const parts = [`KRATOS ${modeTag} ${verdict}`];
  if (f1Kr != null) parts.push(`f1=${f1Kr}Hz(Δ${gapF}%)`);
  if (rep.static != null && gapU != null) parts.push(`|u|Δ${gapU}%`);
  if (vmKr != null) parts.push(`σ=${Number(vmKr).toFixed(1)}MPa`);
  el.style.display = "inline-block";
  el.textContent = parts.join(" · ");
  el.className = `badge ${cls}`;
  el.title = `모드: ${modeTag} (임계 ρ≥${rep.solid_threshold ?? 0.45}) · 회색도 Mnd=${mnd ?? "-"}% · C Δ=${rep.compliance_gap_pct ?? "-"}% · Kratos σ_P99=${rep.static?.vm_p99_mpa ?? "-"} MPa`;
}

function renderMeshConvergenceCard(rep) {
  const card = $("meshConvCard");
  if (!card || !rep) return;
  const cls = rep.verdict === "CONVERGED" ? "PASS" : (rep.verdict === "MARGINAL" ? "WARN" : "FAIL");
  const rowsHtml = (rep.levels || []).map((lv) =>
    `<tr>`
    + `<td>${escapeHtml(lv.label)}</td>`
    + `<td>${lv.nx}×${lv.ny}×${lv.nz}</td>`
    + `<td>${Number(lv.h_char_mm).toFixed(2)}</td>`
    + `<td>${Number(lv.max_disp_mm).toFixed(5)}</td>`
    + `<td>${Number(lv.vm_gp_max_mpa).toFixed(2)}</td>`
    + `</tr>`
  ).join("");
  const gciTxt = rep.gci_fine_disp_pct != null ? `GCI=${Number(rep.gci_fine_disp_pct).toFixed(2)}%` : "GCI=N/A";
  const pTxt = rep.p_obs_disp != null ? `p=${Number(rep.p_obs_disp).toFixed(2)}` : rep.convergence_type;
  const extTxt = rep.u_extrap_mm != null ? ` · u_ext=${Number(rep.u_extrap_mm).toFixed(5)}mm` : "";
  card.style.display = "block";
  card.innerHTML =
    `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px">`
    + `<b style="font-size:10.5px">📏 메쉬 수렴성 (${escapeHtml(rep.mesh_mode)})</b>`
    + `<span class="badge ${cls}">${escapeHtml(rep.verdict)}</span></div>`
    + `<table style="width:100%;font-size:9.5px;border-collapse:collapse;margin-bottom:3px">`
    + `<thead><tr style="opacity:.75"><th style="text-align:left">단계</th><th>격자</th><th>h(mm)</th><th>|u|(mm)</th><th>σ_GP</th></tr></thead>`
    + `<tbody>${rowsHtml}</tbody></table>`
    + `<div style="font-size:9.5px;opacity:.9">Δu₂₁=${Number(rep.delta_disp_21_pct).toFixed(2)}% · ΔC₂₁=${Number(rep.delta_c_21_pct).toFixed(2)}% · ${escapeHtml(pTxt)} · ${escapeHtml(gciTxt)}${escapeHtml(extTxt)} (${rep.total_elapsed_s}s)</div>`
    + `<div style="font-size:9.5px;opacity:.8;margin-top:2px">${escapeHtml(rep.recommendation || "")}</div>`;
}

function renderBucklingCard(buck) {
  const card = $("bucklingCard");
  if (!card || !buck) return;
  card.style.display = "block";
  const lam1 = buck.critical_load_factor;
  const rev1 = (buck.reverse_load_factors && buck.reverse_load_factors.length > 0) ? buck.reverse_load_factors[0] : null;
  const cls = lam1 === null ? "PASS" : (lam1 >= 1.5 ? "PASS" : (lam1 >= 1.0 ? "WARN" : "FAIL"));
  const badgeTxt = lam1 === null ? "STABLE" : (lam1 >= 1.5 ? `λ₁=${Number(lam1).toFixed(3)}` : `λ₁=${Number(lam1).toFixed(3)}`);
  const modesHtml = (buck.buckling_load_factors || []).slice(0, 6).map((lv, idx) => {
    const res = buck.mode_residuals && buck.mode_residuals[idx] !== undefined ? buck.mode_residuals[idx] : 0;
    return `<tr><td>M${idx + 1}</td><td style="text-align:right"><b>${Number(lv).toFixed(4)}</b></td><td style="text-align:right">${Number(res).toExponential(1)}</td></tr>`;
  }).join("");
  const revTxt = rev1 !== null ? ` · 역하중 λ_rev=${Number(rev1).toFixed(3)}` : "";
  card.innerHTML =
    `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px">`
    + `<b style="font-size:10.5px">⚡ 선형 좌굴 (${escapeHtml(buck.mesh_type)} · ${escapeHtml(buck.hex_formulation)})</b>`
    + `<span class="badge ${cls}">${escapeHtml(badgeTxt)}</span></div>`
    + (modesHtml
      ? `<table style="width:100%;font-size:9.5px;border-collapse:collapse;margin-bottom:3px">`
        + `<thead><tr style="opacity:.75"><th style="text-align:left">모드</th><th style="text-align:right">좌굴 계수 λ</th><th style="text-align:right">잔차</th></tr></thead>`
        + `<tbody>${modesHtml}</tbody></table>`
      : `<div style="font-size:9.5px;opacity:.9">양의 방향 좌굴 모드 없음 (인장 안정 상태)</div>`)
    + `<div style="font-size:9.5px;opacity:.85">좌굴 전 |u|=${Number(buck.pre_buckling_max_disp_mm).toFixed(5)} mm · σ_GP=${Number(buck.pre_buckling_vm_gp_max_mpa).toFixed(2)} MPa${escapeHtml(revTxt)} (${buck.elapsed_s}s)</div>`;
}

if ($("btnBuckling")) {
  $("btnBuckling").onclick = async () => {
    if (state.running) {
      showToast("다른 작업이 실행 중입니다.", "warn");
      return;
    }
    const btn = $("btnBuckling");
    const dims = getMeshDims();
    state.running = true;
    btn.disabled = true;
    btn.textContent = "좌굴 해석 중...";
    try {
      const data = await runBucklingAnalysis({
        model_id: state.activeModelId || "A01",
        mesh_mode: $("meshMode")?.value || "auto",
        hex_formulation: $("hexFormulation")?.value || "q1m6",
        nx: Math.max(3, Math.min(40, dims.nx)),
        ny: Math.max(2, Math.min(18, dims.ny)),
        nz: Math.max(2, Math.min(24, dims.nz)),
        E_mpa: +(parseFloat($("eMpa")?.value) || 70000),
        nu: +(parseFloat($("nuVal")?.value) || 0.33),
        density_kg_m3: +(parseFloat($("rhoKg")?.value) || 2700),
        load_scale: +(parseFloat($("staticLoadScale")?.value) || 1.0),
        n_modes: 6,
      });
      renderBucklingCard(data.buckling);
      if (data.viewer_payload) {
        applyStandaloneAnalysisResult(data.viewer_payload);
      }
      const lam1 = data.buckling?.critical_load_factor;
      showToast(
        lam1 !== null && lam1 !== undefined
          ? `선형 좌굴 완료: λ₁=${Number(lam1).toFixed(4)} (${data.buckling.elapsed_s}s)`
          : `선형 좌굴 완료: 인장 안정 (${data.buckling?.elapsed_s ?? "-"}s)`,
        lam1 !== null && lam1 < 1.0 ? "warn" : "success",
        6000,
      );
    } catch (err) {
      showToast(`선형 좌굴 실패: ${err.message}`, "error", 6000);
    } finally {
      state.running = false;
      btn.disabled = false;
      btn.textContent = "⚡ 선형 좌굴 해석 (λ_cr)";
    }
  };
}

if ($("btnMeshConvergence")) {
  $("btnMeshConvergence").onclick = async () => {
    if (state.running) {
      showToast("다른 작업이 실행 중입니다.", "warn");
      return;
    }
    const btn = $("btnMeshConvergence");
    const dims = getMeshDims();
    const isDyn = $("analysisType")?.value === "dynamic";
    state.running = true;
    btn.disabled = true;
    btn.textContent = "수렴성 분석 중...";
    try {
      const rep = await runMeshConvergence({
        model_id: state.activeModelId || "A01",
        analysis_type: isDyn ? "dynamic" : "static",
        mesh_mode: $("meshMode")?.value || "auto",
        nx: Math.max(6, Math.min(32, dims.nx)),
        ny: Math.max(3, Math.min(14, dims.ny)),
        nz: Math.max(3, Math.min(20, dims.nz)),
        E_mpa: +(parseFloat($("eMpa")?.value) || 70000),
        nu: +(parseFloat($("nuVal")?.value) || 0.33),
        density_kg_m3: +(parseFloat($("rhoKg")?.value) || 2700),
        load_scale: isDyn ? +(parseFloat($("loadScale")?.value) || 1.0) : +(parseFloat($("staticLoadScale")?.value) || 1.0),
        solver_mode: "track_fem",
        dynamic_algo: "dyn_fem_modal",
        dynamic_source: isDyn ? ($("dynSource")?.value || "half_sine") : null,
        n_modes: 6,
      });
      renderMeshConvergenceCard(rep);
      showToast(`메쉬 수렴성 완료: ${rep.verdict} (Δu=${rep.delta_disp_21_pct}%)`, rep.verdict === "CONVERGED" ? "success" : "warn", 6000);
    } catch (err) {
      showToast(`메쉬 수렴성 실패: ${err.message}`, "error", 6000);
    } finally {
      state.running = false;
      btn.disabled = false;
      btn.textContent = "📏 메쉬 수렴성 체크 (3단계 h-Refinement)";
    }
  };
}

$("btnVerifyKratos").onclick = async () => {
  if (!state.completedJobId) return;
  const btn = $("btnVerifyKratos");
  btn.disabled = true;
  btn.textContent = "검증중";
  try {
    const thresh = parseFloat($("slRho")?.value || "0.45");
    const rep = await verifyJobWithKratos(state.completedJobId, {
      material_mode: "binary",
      solid_threshold: thresh,
      run_static: true,
    });
    renderKratosBadge(rep);
    const f1Kr = rep.modal?.frequencies_hz?.[0];
    const gapF = rep.surrogate_gap?.freq_gap_pct;
    const gapU = rep.surrogate_gap?.disp_gap_pct;
    showToast(`Kratos 0/1 검증 ${rep.verdict}: f1=${f1Kr} Hz (Δ${gapF}%), |u| Δ${gapU}%`, rep.verdict === "PASS" ? "success" : "warn", 6000);
  } catch (err) {
    showToast(`Kratos 검증 실패: ${err.message}`, "error", 6000);
  } finally {
    btn.disabled = false;
    btn.textContent = "검증";
  }
};

$("btnExportJson").onclick = () => {
  if (!state.lastResult) return;
  const summary = {
    model: state.lastResult.model,
    metrics: state.lastResult.metrics,
    solver_info: state.lastResult.solver_info,
    audit_checks: state.lastResult.audit_checks,
    outer_esl_history: state.lastResult.outer_esl_history,
    extracted_esl_loadcases: state.lastResult.extracted_esl_loadcases,
  };
  downloadText(`wht_hto_${state.lastResult.model.id}_report.json`, JSON.stringify(summary, null, 2), "application/json");
};

$("btnExportEsl").onclick = () => {
  if (!state.lastResult) return;
  const hdr = "esl_id,mode,t_ms,Fx_N,Fy_N,Fz_N,Mx_Nmm,My_Nmm,Mz_Nmm,inertia_norm_N\n";
  const rows = (state.lastResult.extracted_esl_loadcases || [])
    .map((c) => `${c.esl_id},${c.mode},${c.t_ms},${c.Fx_N},${c.Fy_N},${c.Fz_N},${c.Mx_Nmm},${c.My_Nmm},${c.Mz_Nmm},${c.inertia_norm_N}`)
    .join("\n");
  downloadText(`wht_hto_${state.lastResult.model.id}_esl.csv`, hdr + rows, "text/csv");
};

// ---------- Keyboard Shortcuts ----------
window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if (e.key === "1") viewer?.setStandardView("xy");
  else if (e.key === "2") viewer?.setStandardView("yz");
  else if (e.key === "3") viewer?.setStandardView("zx");
  else if (e.key === "0") viewer?.setStandardView("iso");
  else if (e.key.toLowerCase() === "f") viewer?.fitToView();
  else if (e.key.toLowerCase() === "p") $("btnProj").click();
  else if (e.key === " ") {
    e.preventDefault();
    togglePlayback();
  } else if (e.key === "[") {
    document.body.classList.toggle("sidebar-collapsed");
    viewer?.resize();
  } else if (e.key === "]") {
    document.body.classList.toggle("bottom-collapsed");
    viewer?.resize();
  } else if (e.key === "?") {
    $("shortcutModal")?.classList.toggle("open");
  }
});

// ---------- Studio v4.5 Helpers: Splitters, Auto/Expert, Guide/Wizard ----------
let _backendOnline = true;

function _getStudioFormStateForGuide() {
  const m = state.modelsMap[state.activeModelId] || window.WHT_STUDIO_DATA?.OFFLINE_MODELS?.[0];
  const dims = getMeshInputs();
  return {
    model: m,
    nx: dims.nx,
    ny: dims.ny,
    nz: dims.nz,
    analysisType: $("analysisType")?.value || "static",
    volFrac: parseFloat($("volFrac")?.value || "0.35"),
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
    dynamicSource: $("dynSource")?.value || null,
    symmetry: getSelectedSymmetry(),
    processConstraint: document.querySelector(".grp1-chk:checked")?.value || "none",
    mindimVoxels: $("chkMindim")?.checked ? parseInt($("mindimVoxels")?.value || "1", 10) : 1,
    minFreqHz: $("chkMinFreq")?.checked ? parseFloat($("minFreqHz")?.value || "80") : null,
    maxStressMpa: $("chkMaxStress")?.checked ? parseFloat($("maxStressMpa")?.value || "250") : null,
  };
}

function _setSolverUxMode(mode) {
  $("btnSolverSimple")?.classList.toggle("active", mode === "simple");
  $("btnSolverExpert")?.classList.toggle("active", mode === "expert");
  $("expertSolverWrap")?.classList.toggle("collapsed", mode === "simple");
  try { localStorage.setItem("wht_solver_ux_mode", mode); } catch (_e) {}
}

function _collectActiveSolverSummary() {
  const st = _getStudioFormStateForGuide();
  const overrides = [];
  if (st.solverMode && st.solverMode !== "auto") {
    overrides.push(st.solverMode === "hidenn_td" ? `hidenn_td(${st.pgdPreset})` : st.solverMode);
  }
  if (st.solverMode !== "fem_3d" && st.preconditioner && st.preconditioner !== "auto") {
    overrides.push(st.preconditioner === "gmg" ? "GMG" : "BJ");
  }
  if (st.chkPcRb) overrides.push("+PC+RB");
  if (st.solverMode !== "fem_3d" && st.itdBcMode && st.itdBcMode !== "auto") {
    overrides.push(`ITD=${st.itdBcMode.toUpperCase()}`);
  }
  if ($("chkChidenn")?.checked) overrides.push("C-HiDeNN");
  const isManual = overrides.length > 0;
  const optMap = { nlopt_mma: "MMA", nlopt_ccsaq: "CCSAQ", oc: "OC" };
  const optTag = optMap[st.optimizer] || st.optimizer;
  const dynMap = { esl: "ESL", modal_adjoint: "ModalAdj", direct_adjoint: "DirectAdj" };
  const modeSuffix = st.analysisType === "dynamic"
    ? `${optTag}·${dynMap[st.dynamicMethod] || st.dynamicMethod}`
    : optTag;
  return { st, overrides, isManual, optTag: modeSuffix };
}

function _updateAutoRouterLiveCard() {
  const box = $("autoRouterLiveText");
  const badge = $("solverModeBadge");
  const resetBtn = $("btnResetSolverAuto");
  const bar = $("activeSolverBadgeBar");
  const barTag = $("activeSolverModeTag");
  const barTxt = $("activeSolverSummary");
  const D = window.WHT_STUDIO_DATA;
  const { st, overrides, isManual, optTag } = _collectActiveSolverSummary();
  const hasCadSubcell = Boolean(st.model?.has_cad && ($("meshMode")?.value || "auto") !== "voxel");
  const hasSpcd = st.analysisType === "static"
    && [...document.querySelectorAll("#lcContainer .lc-type")].some((el) => el.value === "displacement");
  const rec = D
    ? D.computeOfflineWizardRecommendation({
      goal: st.analysisType === "dynamic" ? "dynamic_to" : (hasCadSubcell ? "cad_to" : "static_to"),
      nx: st.nx,
      ny: st.ny,
      nz: st.nz,
      has_cad_or_nonplanar_bc: hasCadSubcell,
      has_spcd: hasSpcd,
      has_stress_or_freq: Boolean(st.minFreqHz || st.maxStressMpa),
      use_beyond_esl: st.dynamicMethod !== "esl",
      priority: st.solverMode === "auto" ? "auto_safe" : (st.solverMode === "hidenn_td" ? "research_td" : "low_memory"),
      assume_pardiso: true,
    })
    : null;
  const xoTxt = `${(rec?.plan?.auto_crossover_dof || 50000).toLocaleString()} DoF`;

  if (badge) {
    badge.textContent = isManual ? "MANUAL · 수동" : "AUTO SAFE";
    badge.className = isManual ? "badge WARN" : "badge PASS";
  }
  if (resetBtn) resetBtn.style.display = isManual ? "block" : "none";
  if (box) {
    if (isManual) {
      box.textContent = `수동 설정 활성: ${overrides.join(" · ")} (${optTag}) · 임계 ${xoTxt}`;
    } else if (rec) {
      box.textContent = `${rec.recommended_label} · 임계 ${xoTxt}`;
    }
  }
  if (bar && barTag && barTxt) {
    bar.classList.toggle("is-manual", isManual);
    barTag.textContent = isManual ? "수동" : "AUTO";
    barTag.className = isManual ? "badge WARN" : "badge PASS";
    barTxt.textContent = isManual
      ? `${overrides.join(" · ")} · ${optTag}`
      : `${rec?.recommended_label || "Auto-Router"} · ${optTag}`;
  }
  if (state.appliedSolverId) {
    const matched = (state.lastAdviceRows || []).find((r) => (r.solver_id || r.name) === state.appliedSolverId);
    if (!isManual || (matched && !_matchesAppliedCandidate(matched))) {
      state.appliedSolverId = null;
      _refreshSolverAdviceHighlights();
    }
  }
}

function _wireWorkspaceChrome() {
  try {
    const savedW = localStorage.getItem("wht_sidebar_w");
    if (savedW) document.documentElement.style.setProperty("--sidebar-w", `${savedW}px`);
    const savedH = localStorage.getItem("wht_bottom_h");
    if (savedH && $("bottom")) $("bottom").style.height = `${savedH}px`;
    const savedUx = localStorage.getItem("wht_solver_ux_mode");
    if (savedUx === "expert") _setSolverUxMode("expert");
  } catch (_e) {}

  $("btnToggleSidebar")?.addEventListener("click", () => {
    document.body.classList.toggle("sidebar-collapsed");
    viewer?.resize();
  });
  $("btnToggleBottom")?.addEventListener("click", () => {
    document.body.classList.toggle("bottom-collapsed");
    viewer?.resize();
  });
  $("btnShortcuts")?.addEventListener("click", () => $("shortcutModal")?.classList.add("open"));
  $("btnCloseShortcuts")?.addEventListener("click", () => $("shortcutModal")?.classList.remove("open"));
  $("shortcutModal")?.addEventListener("click", (e) => {
    if (e.target === $("shortcutModal")) $("shortcutModal").classList.remove("open");
  });

  $("btnSolverSimple")?.addEventListener("click", () => {
    _setSolverUxMode("simple");
    if (_collectActiveSolverSummary().isManual) {
      showToast("수동 설정이 활성 상태입니다. 자동 라우터로 돌아가려면 [↺ Auto로 되돌리기]를 누르세요.", "warn", 4200);
    }
  });
  $("btnSolverExpert")?.addEventListener("click", () => _setSolverUxMode("expert"));
  $("btnResetSolverAuto")?.addEventListener("click", resetSolverSettingsToAuto);
  $("activeSolverBadgeBar")?.addEventListener("click", () => {
    activateInspectorTab("tabSolver");
    if (_collectActiveSolverSummary().isManual) _setSolverUxMode("expert");
  });
  _wireSolverContextMenu();

  const rsV = $("resizerSidebar");
  if (rsV) {
    let dragV = false;
    rsV.addEventListener("pointerdown", () => { dragV = true; rsV.classList.add("dragging"); });
    window.addEventListener("pointermove", (e) => {
      if (!dragV) return;
      const w = Math.max(300, Math.min(540, e.clientX));
      document.documentElement.style.setProperty("--sidebar-w", `${w}px`);
      try { localStorage.setItem("wht_sidebar_w", String(w)); } catch (_e) {}
      viewer?.resize();
    });
    window.addEventListener("pointerup", () => { dragV = false; rsV.classList.remove("dragging"); });
  }

  const rsH = $("resizerBottom");
  if (rsH && $("bottom")) {
    let dragH = false;
    rsH.addEventListener("pointerdown", () => { dragH = true; rsH.classList.add("dragging"); });
    window.addEventListener("pointermove", (e) => {
      if (!dragH) return;
      const h = Math.max(150, Math.min(440, window.innerHeight - e.clientY));
      $("bottom").style.height = `${h}px`;
      try { localStorage.setItem("wht_bottom_h", String(h)); } catch (_e) {}
      viewer?.resize();
    });
    window.addEventListener("pointerup", () => { dragH = false; rsH.classList.remove("dragging"); });
  }

  $("chkGrid")?.addEventListener("change", (e) => viewer?.setGridVisible(e.target.checked));
  $("btnCapturePng")?.addEventListener("click", () => {
    if (!viewer) return;
    const url = viewer.capturePngDataUrl();
    const a = document.createElement("a");
    a.href = url;
    a.download = `wht_hto_${state.activeModelId || "view"}.png`;
    a.click();
    showToast("3D 뷰포트 PNG를 저장했습니다.", "success");
  });

  if (window.WHTGuideWizard) {
    window.WHTGuideWizard.init({
      getStudioState: _getStudioFormStateForGuide,
      applyStudioSettings: (cfg) => {
        if (cfg.solverMode && $("solverMode")) $("solverMode").value = cfg.solverMode;
        if (cfg.preconditioner && $("preconditioner")) $("preconditioner").value = cfg.preconditioner;
        if (cfg.itdBcMode && $("itdBcMode")) $("itdBcMode").value = cfg.itdBcMode;
        if (cfg.chkPcRb != null && $("chkPcRb")) $("chkPcRb").checked = Boolean(cfg.chkPcRb);
        if ($("chkChidenn")) $("chkChidenn").checked = Boolean(cfg.chkChidenn);
        if (cfg.pgdPreset && $("pgdPreset")) $("pgdPreset").value = cfg.pgdPreset;
        if (cfg.optimizer && $("optimizer")) $("optimizer").value = cfg.optimizer;
        if (cfg.dynamicMethod && $("dynamicMethod")) $("dynamicMethod").value = cfg.dynamicMethod;
        if (cfg.solverMode && cfg.solverMode !== "auto") _setSolverUxMode("expert");
        if ($("pgdPresetRow")) $("pgdPresetRow").style.display = $("solverMode")?.value === "hidenn_td" ? "" : "none";
        state.appliedSolverId = null;
        _refreshSolverAdviceHighlights();
        _updateAutoRouterLiveCard();
      },
      notify: showToast,
      isBackendOnline: () => _backendOnline,
      fetchWizardRecommendation,
      fetchPortalReports,
    });
  }

  [
    "meshNx", "meshNy", "meshNz", "meshMode", "analysisType", "solverMode",
    "preconditioner", "itdBcMode", "chkPcRb", "pgdPreset", "optimizer",
    "chkChidenn", "chkNormLoadcases", "mmaObjScale", "chkMinFreq", "chkMaxStress", "dynamicMethod", "dynAlgo",
  ].forEach((id) => {
    $(id)?.addEventListener("change", _updateAutoRouterLiveCard);
    $(id)?.addEventListener("input", _updateAutoRouterLiveCard);
  });
  _updateAutoRouterLiveCard();
}

// ---------- Initialization ----------
async function init() {
  window.__WHT_ESM_BOOTED__ = true;
  _wireWorkspaceChrome();
  try {
    let data;
    try {
      data = await fetchModels();
      _backendOnline = true;
      const bs = $("backendStatusBadge");
      if (bs) { bs.textContent = "🟢 백엔드 연결됨"; bs.className = "badge PASS"; }
    } catch (_netErr) {
      _backendOnline = false;
      const bs = $("backendStatusBadge");
      if (bs) { bs.textContent = "🟠 오프라인 HTML"; bs.className = "badge WARN"; }
      const D = window.WHT_STUDIO_DATA;
      if (!D) throw _netErr;
      data = { models: D.OFFLINE_MODELS, analysis_models: D.OFFLINE_ANALYSIS_MODELS || [], profiles: D.OFFLINE_PROFILES, uploaded_cads: [] };
      $("offlineModeBar")?.classList.add("show");
      showToast("백엔드 미연결 — 오프라인 프리뷰·위저드·API 가이드 모드로 전환되었습니다.", "warn", 5500);
    }
    const sel = $("modelSelect");
    sel.innerHTML = "";
    data.models.forEach((m) => { state.modelsMap[m.id] = m; });
    (data.analysis_models || []).forEach((m) => { state.modelsMap[m.id] = m; });
    const groups = [
      ["정하중 기본 (M01~M04)", data.models.filter((m) => m.category === "static" && (m.geometry_kind || "box") === "box")],
      ["동하중 70 kgf MBD (M05~M08)", data.models.filter((m) => m.category === "dynamic")],
      ["고해상도 S10~S15 (M09~M14)", data.models.filter((m) => (m.geometry_kind || "box") !== "box")],
      ["해석 전용 형상 (A01~A05)", data.analysis_models || []],
    ];
    groups.forEach(([lbl, items]) => {
      if (!items.length) return;
      const og = document.createElement("optgroup");
      og.label = lbl;
      items.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `[${m.id}] ${m.name}`;
        og.appendChild(opt);
      });
      sel.appendChild(og);
    });
    (data.uploaded_cads || []).forEach((m) => {
      state.modelsMap[m.id] = m;
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `[CAD] ${m.name} (업로드)`;
      sel.appendChild(opt);
    });

    const dsel = $("dynSource");
    dsel.innerHTML = "";
    (data.profiles || []).forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p;
      opt.textContent = p;
      dsel.appendChild(opt);
    });
    state.profiles = data.profiles || [];

    // Default model selection while KEEPING analysisType default = "static" (Req 8).
    sel.value = "M01";
    state.activeModelId = "M01";
    const applyModelSelection = (mid, resetAnalysis = false) => {
      state.activeModelId = mid;
      const m = state.modelsMap[mid];
      if (!m) return;
      $("modelDesc").textContent = m.description;
      if (resetAnalysis) $("analysisType").value = m.category;
      const vfSafe = Math.min(0.9, Math.max(0.1, Number(m.default_vol_frac) || 0.35));
      $("volFrac").value = vfSafe;
      $("rhoInit").value = vfSafe.toFixed(2);
      state.rhoInitAuto = true;
      $("meshNx").value = m.nx;
      $("meshNy").value = m.ny;
      $("meshNz").value = m.nz;

      // Map preset default symmetry to checkboxes
      $("symCyclic").checked = m.default_symmetry === "cyclic";
      $("symX").checked = ["1-pln-x", "2-pln-xy", "2-pln-xz", "3-pln-xyz"].includes(m.default_symmetry);
      $("symY").checked = ["1-pln-y", "2-pln-xy", "2-pln-yz", "3-pln-xyz"].includes(m.default_symmetry);
      $("symZ").checked = ["1-pln-z", "2-pln-xz", "2-pln-yz", "3-pln-xyz"].includes(m.default_symmetry);
      syncManufacturingUI();

      if (m.default_profile && Array.from(dsel.options).some((o) => o.value === m.default_profile)) {
        dsel.value = m.default_profile;
      }

      $("lcContainer").innerHTML = "";
      state.lcSeq = 1;
      addLoadCase({ name: "LC-1", force_N: m.default_force_N, moment_Nmm: m.default_moment_Nmm });
      state.profileData = null;
      syncAnalysisModeUI();
      loadModelPreview(mid, true);
    };

    sel.onchange = () => {
      if (!state.isPreview && !state.compareMode && state.lastResult) {
        const ok = window.confirm("모델을 변경하면 현재 최적화 결과가 초기화됩니다. 계속하시겠습니까?");
        if (!ok) {
          sel.value = state.activeModelId;
          return;
        }
        resetOptimizationResults();
      }
      // Do NOT overwrite user-selected analysis type when switching models (Req 8).
      applyModelSelection(sel.value, false);
    };

    ["meshNx", "meshNy", "meshNz"].forEach((id) => {
      $(id).oninput = updateMeshInfoBanner;
      $(id).onchange = handleVoxelInputChange;
    });
    $("btnApplyMesh").onclick = handleVoxelInputChange;
    if ($("meshMode")) {
      $("meshMode").onchange = () => loadModelPreview(state.activeModelId, false);
    }
    // Deformation scaling controls (bidirectional % <-> factor + presets)
    if ($("slDeformPct")) {
      $("slDeformPct").oninput = () => {
        state.deformMode = "pct";
        state.deformPct = Math.max(0, parseFloat($("slDeformPct").value) || 0);
        renderCurrentScene();
      };
    }
    if ($("deformFactor")) {
      const onFac = () => {
        state.deformMode = "factor";
        state.deformFactor = Math.max(0, parseFloat($("deformFactor").value) || 0);
        renderCurrentScene();
      };
      $("deformFactor").oninput = onFac;
      $("deformFactor").onchange = onFac;
    }
    if ($("btnDeformZero")) {
      $("btnDeformZero").onclick = () => {
        state.deformMode = "pct";
        state.deformPct = 0.0;
        state.deformFactor = 0.0;
        renderCurrentScene();
      };
    }
    if ($("btnDeformTrue")) {
      $("btnDeformTrue").onclick = () => {
        state.deformMode = "factor";
        state.deformFactor = 1.0;
        renderCurrentScene();
      };
    }
    if ($("btnDeformAuto")) {
      $("btnDeformAuto").onclick = () => {
        state.deformMode = "pct";
        state.deformPct = 10.0;
        renderCurrentScene();
      };
    }
    if ($("slOpacity")) {
      $("slOpacity").oninput = () => renderCurrentScene();
    }
    if ($("btnOpacitySolid")) {
      $("btnOpacitySolid").onclick = () => {
        if ($("slOpacity")) $("slOpacity").value = "100";
        renderCurrentScene();
      };
    }
    if ($("btnOpacityXray")) {
      $("btnOpacityXray").onclick = () => {
        if ($("slOpacity")) $("slOpacity").value = "55";
        renderCurrentScene();
      };
    }

    const btnCad = $("btnTriggerCadUpload");
    const cadInput = $("cadFileInput");
    if (btnCad && cadInput) {
      btnCad.onclick = () => cadInput.click();
      cadInput.onchange = async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        try {
          const buf = await file.arrayBuffer();
          const bytes = new Uint8Array(buf);
          let bin = "";
          for (let i = 0; i < bytes.length; i += 0x8000) {
            bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
          }
          const b64 = btoa(bin);
          const dims = getMeshInputs();
          $("cadUploadMeta").textContent = `업로드/복셀화 중: ${file.name}...`;
          const resp = await uploadCadMesh(file.name, b64, dims.nx, dims.ny, dims.nz, 2);
          const cad = resp.cad;
          state.modelsMap[cad.id] = {
            ...cad,
            category: "static",
            default_force_N: [0, 0, -1000],
            default_moment_Nmm: [0, 0, 0],
            default_vol_frac: 0.40,
            default_symmetry: "none",
          };
          const opt = document.createElement("option");
          opt.value = cad.id;
          opt.textContent = `[CAD] ${cad.name} (업로드)`;
          sel.appendChild(opt);
          sel.value = cad.id;
          if ($("itdBcMode")) $("itdBcMode").value = "auto";
          $("cadUploadMeta").textContent = `완료: ${cad.name} (${cad.n_triangles.toLocaleString()} tris, fill ${(cad.fill_ratio * 100).toFixed(1)}%) · +ITD 자동 활성`;
          applyModelSelection(cad.id, false);
          showToast(`외부 CAD 복셀화 완료: ${cad.name}`, "success");
        } catch (err) {
          $("cadUploadMeta").textContent = "";
          showToast(`CAD 업로드 실패: ${err.message}`, "error", 6000);
        } finally {
          e.target.value = "";
        }
      };
    }

    // Toggle 1D PGD preset selector only when Track A (TD) is selected
    const syncPgdPresetRow = () => {
      const row = $("pgdPresetRow");
      if (row) row.style.display = $("solverMode").value === "hidenn_td" ? "" : "none";
    };
    $("solverMode").addEventListener("change", syncPgdPresetRow);
    syncPgdPresetRow();

    const btnRec = $("btnRecommendSolvers");
    if (btnRec) {
      btnRec.onclick = async () => {
        btnRec.disabled = true;
        try {
          const dims = getMeshInputs();
          const mode = $("analysisType").value === "dynamic" ? "dynamic" : "static";
          const report = await fetchSolverRecommendations({
            model_id: state.activeModelId,
            nx: dims.nx,
            ny: dims.ny,
            nz: dims.nz,
            mesh_mode: $("meshMode")?.value || "auto",
            analysis_type: mode,
            optimizer: $("optimizer").value,
            dynamic_method: $("dynamicMethod") ? $("dynamicMethod").value : "esl",
            min_freq_hz: $("chkMinFreq").checked ? (+(parseFloat($("minFreqHz").value) || 80.0)) : null,
            max_stress_mpa: $("chkMaxStress").checked ? (+(parseFloat($("maxStressMpa").value) || 250.0)) : null,
            n_loadcases: mode === "static" ? Math.max(1, document.querySelectorAll("#lcContainer .lc-item").length) : 3,
            has_spcd: mode === "static" && [...document.querySelectorAll("#lcContainer .lc-type")].some((el) => el.value === "displacement"),
          });
          renderSolverAdviceTable(report.candidates || [], report.problem_summary, report.hardware);
          setChartTab("advice");
          showToast("추천 솔버 순위표를 갱신했습니다.", "success");
        } catch (err) {
          showToast(`추천 솔버 분석 실패: ${err.message}`, "error");
        } finally {
          btnRec.disabled = false;
        }
      };
    }

    // Initial load: representative model M01 with analysisType = "static" default (Req 8)
    applyModelSelection("M01", false);
    updateContinueState();
    _updateAutoRouterLiveCard();

    // Non-blocking verification portal badge update
    fetchPortalSummary()
      .then((ps) => {
        const btn = $("btnPortal");
        if (btn && ps?.available) {
          btn.textContent = `📊 검증 포털 (${ps.n_html})`;
          const pc = ps.stage0_primary_counts;
          if (pc) {
            const spNote = ps.n_stage_p_benchmarks ? ` · Stage P ${ps.n_stage_p_benchmarks}종` : "";
            btn.title = `전 ${ps.n_html} HTML 포털 · Stage 0 주력 Go ${pc.Go} / Cond ${pc["Conditional-Go"]} / No-Go ${pc["No-Go"]}${spNote}`;
          }
        }
      })
      .catch(() => {});

    const btnParam = $("btnRunParamSweep");
    if (btnParam) {
      btnParam.onclick = async () => {
        const box = $("paramSweepResult");
        btnParam.disabled = true;
        if (box) box.textContent = "추론 실행 중...";
        try {
          const r = await runParametricSweep({
            method: $("paramMethod").value,
            nu_query: parseFloat($("paramNu").value) || 0.33,
            sx_query: parseFloat($("paramSx").value) || 1.0,
            perturb_stiffness: $("chkParamPerturb").checked,
          });
          if (r.method === "track_e") {
            box.innerHTML =
              `<b>+RB (Greedy RB, 구 Track E)</b>: 기저 <b>${r.n_basis}</b>개 · 정직교 <code>${r.orthonormality_err.toExponential(1)}</code><br>`
              + `u_L2: <b>${(r.u_rel_l2 * 100).toFixed(4)}%</b> · 가속: <b>${r.speedup}×</b> (${r.online_ms} ms vs ${r.fem_ms} ms)<br>`
              + `<a href="${r.portal_url}" target="_blank" style="color:var(--accent)">→ H16 상세 리포트 열기</a>`;
          } else {
            const modeTxt = r.corrected ? `자동 보정 (${r.pcg_iters} PCG)` : "게이트 즉시 통과 (0 PCG)";
            box.innerHTML =
              `<b>+PC (Predict-Correct +ITD, 구 Track D)</b>: <b>${modeTxt}</b> · BC 누설 <code>${r.bc_leakage_after.toExponential(1)}</code><br>`
              + `잔차: <code>${r.rel_res_before.toExponential(1)} → ${r.rel_res_after.toExponential(1)}</code><br>`
              + `u_L2: <b>${(r.u_rel_l2_before * 100).toFixed(3)}% → ${(r.u_rel_l2_after * 100).toFixed(4)}%</b> · 가속 <b>${r.speedup}×</b><br>`
              + `<a href="${r.portal_url}" target="_blank" style="color:var(--accent)">→ H15 상세 리포트 열기</a>`;
          }
          showToast(`파라메트릭 추론 완료 (${r.method.toUpperCase()})`, "success");
        } catch (err) {
          if (box) box.textContent = `오류: ${err.message}`;
          showToast(`파라메트릭 추론 실패: ${err.message}`, "error");
        } finally {
          btnParam.disabled = false;
        }
      };
    }

    initTrackCompareUI();
    initAnalysisCompareUI(data);
  } catch (err) {
    showToast(`초기화 오류: ${err.message}`, "error", 6000);
  }
}

// ---------- Interactive Load-Angle & Support-BC Track Comparator ----------
let _cmpDebounce = null;
let _cmpPreviewSeq = 0;

const _CMP_SUPPORT_RANGES = {
  cantilever_3d: [0.0, 0.45],
  ge_bracket_3d: [0.10, 0.40],
  mbb_beam_3d: [0.0, 0.35],
};

function enterCompareViewportState(isPreviewFlag) {
  stopPlayback();
  state.compareMode = true;
  state.isPreview = Boolean(isPreviewFlag);
  state.activeFrameIdx = -1;
  state.frames = [];
  state.frameCache.clear();
  state.activeFlatCoords = null;
  state.activeFlatIdx = null;
  state.loadSelected.clear();
  viewer?.setSelectedElements([]);
  $("slFrame").disabled = true;
  $("btnPlay").disabled = true;
  $("pbInfo").textContent = "Track 비교 모드";
  if ($("btnContinue")) $("btnContinue").disabled = true;
  setExportButtonsEnabled(false);
}

function getCmpPayload() {
  const taskType = $("cmpTask").value;
  const tracks = ["track_fem"];
  document.querySelectorAll(".cmp-track-chk").forEach((chk) => {
    if (!chk.checked) return;
    const row = chk.closest("label");
    if (row && row.style.display === "none") return;
    if (!tracks.includes(chk.value)) tracks.push(chk.value);
  });
  return {
    geometry_preset: $("cmpGeom").value,
    task_type: taskType,
    nx: Math.max(6, Math.min(32, parseInt($("cmpNx").value || "16", 10))),
    ny: Math.max(3, Math.min(14, parseInt($("cmpNy").value || "6", 10))),
    nz: Math.max(3, Math.min(14, parseInt($("cmpNz").value || "6", 10))),
    load_angle_deg: parseFloat($("cmpAngle").value || "0"),
    load_mag_N: 1000.0,
    support_pos_ratio: parseFloat($("cmpSupportPos").value || "0"),
    support_type: $("cmpSupportType").value,
    vol_frac: Math.max(0.15, Math.min(0.80, parseFloat($("cmpVolFrac").value || "0.35"))),
    n_iter: Math.max(2, Math.min(60, parseInt($("cmpNIter").value || "14", 10))),
    preconditioner: $("cmpPreconditioner")?.value || "auto",
    tracks,
  };
}

function syncCmpSupportRange() {
  const rng = _CMP_SUPPORT_RANGES[$("cmpGeom").value] || [0.0, 0.40];
  const el = $("cmpSupportPos");
  if (!el) return;
  el.min = String(rng[0]);
  el.max = String(rng[1]);
  const v = Math.max(rng[0], Math.min(rng[1], parseFloat(el.value || "0")));
  el.value = v.toFixed(2);
  if ($("lblCmpSupportPos")) $("lblCmpSupportPos").textContent = v.toFixed(2);
}

function syncCmpTaskUI() {
  const isFe = $("cmpTask").value === "fe_analysis";
  if ($("cmpToOnlyRow")) $("cmpToOnlyRow").style.display = isFe ? "none" : "grid";
  if ($("cmpLblPcgItd")) $("cmpLblPcgItd").style.display = isFe ? "" : "none";
  if ($("cmpLblDe")) $("cmpLblDe").style.display = isFe ? "none" : "";
  if ($("cmpLblDeItd")) $("cmpLblDeItd").style.display = isFe ? "none" : "";
  if ($("cmpAccHdr")) $("cmpAccHdr").textContent = isFe ? "u_L2%" : "IoU%";
}

function displayTrackCompareResult(rec, taskType) {
  const vp = rec.viewer_payload;
  if (!vp) return;
  enterCompareViewportState(false);
  state.lastResult = vp;
  state.regionByElem = new Map((vp.voxels || []).filter((v) => v.elem_idx != null).map((v) => [v.elem_idx, v.region || "design"]));
  state.previewBaseArrows = vp.load_arrows || [];
  state.liveArrows = vp.load_arrows || [];
  state.activeLoadIdx = 0;
  renderCurrentScene();
  viewer?.renderSpcCones(vp.fixed_points || [], Math.min(...(vp.voxel_size || [10])));
  refreshSpiderFromSelection();
  refreshLoadVectorDisplay(0);
  const accTxt = taskType === "fe_analysis"
    ? `u_L2=${rec.u_rel_l2_pct.toFixed(3)}%`
    : `IoU=${rec.iou_vs_fem_pct.toFixed(1)}%`;
  const leakTxt = rec.bc_leakage == null
    ? "N/A"
    : (rec.bc_leakage === 0 ? "0.0" : rec.bc_leakage.toExponential(1));
  $("hud").innerHTML =
    `<b>[Track 비교] ${escapeHtml(rec.track_name)}</b> · ${rec.elapsed_ms.toFixed(1)} ms (${rec.speedup_vs_fem.toFixed(2)}×)`
    + ` · ΔC=${rec.dc_signed_pct >= 0 ? "+" : ""}${rec.dc_signed_pct.toFixed(2)}% · ${escapeHtml(accTxt)}`
    + ` · σ_P99=${rec.vm_p99_mpa.toFixed(3)} MPa · BC누설=${escapeHtml(leakTxt)}`;
}

function renderCmpBarChart(svgEl, results, taskType) {
  if (!svgEl) return;
  const W = 360;
  const H = 155;
  const padL = 88;
  const padR = 38;
  const padT = 22;
  const n = Math.max(1, results.length);
  const rowH = Math.min(22, (H - padT - 10) / n);
  const maxSp = Math.max(1.2, ...results.map((r) => r.speedup_vs_fem || 0));
  const barW = W - padL - padR;
  let out = `<text x="8" y="13" fill="var(--muted)" font-size="9.5" font-weight="700">가속비(×, 파랑) · 정확도(%, 초록) — ${taskType === "fe_analysis" ? "100-u_L2" : "IoU"}</text>`;
  results.forEach((r, idx) => {
    const y = padT + idx * rowH;
    const hSub = Math.max(4, (rowH - 5) / 2);
    const wSp = Math.max(2, (Math.min(r.speedup_vs_fem, maxSp) / maxSp) * barW);
    const acc = Math.max(0, Math.min(100, r.accuracy_pct ?? 0));
    const wAcc = Math.max(2, (acc / 100.0) * barW);
    const shortName = String(r.track_name || "").replace("Track ", "");
    out += `<text x="${padL - 4}" y="${y + hSub + 3}" text-anchor="end" fill="var(--text)" font-size="8.5">${escapeHtml(shortName.slice(0, 16))}</text>`;
    out += `<rect x="${padL}" y="${y}" width="${wSp.toFixed(1)}" height="${hSub.toFixed(1)}" fill="#38bdf8" rx="1.5" />`;
    out += `<text x="${padL + wSp + 3}" y="${y + hSub - 0.5}" fill="#38bdf8" font-size="7.5">${r.speedup_vs_fem.toFixed(2)}×</text>`;
    out += `<rect x="${padL}" y="${(y + hSub + 1.5).toFixed(1)}" width="${wAcc.toFixed(1)}" height="${hSub.toFixed(1)}" fill="#22c55e" rx="1.5" />`;
    out += `<text x="${padL + wAcc + 3}" y="${(y + 2 * hSub + 1).toFixed(1)}" fill="#22c55e" font-size="7.5">${acc.toFixed(1)}%</text>`;
  });
  svgEl.innerHTML = out;
}

function renderTrackCompareResults(data) {
  const tbody = $("cmpTableBody");
  if (!tbody) return;
  const isFe = data.task_type === "fe_analysis";
  if ($("cmpAccHdr")) $("cmpAccHdr").textContent = isFe ? "u_L2%" : "IoU%";
  tbody.innerHTML = "";
  (data.results || []).forEach((rec, idx) => {
    const tr = document.createElement("tr");
    tr.dataset.idx = String(idx);
    const accCell = isFe ? `${rec.u_rel_l2_pct.toFixed(3)}%` : `${rec.iou_vs_fem_pct.toFixed(1)}%`;
    const kCell = rec.k_mem_mb <= 0
      ? "0 B"
      : (rec.k_mem_mb < 0.1 ? `${(rec.k_mem_mb * 1024).toFixed(0)}K` : `${rec.k_mem_mb.toFixed(1)}M`);
    const leakCell = rec.bc_leakage == null
      ? "-"
      : (rec.bc_leakage === 0 ? "0.0" : rec.bc_leakage.toExponential(1));
    const tCell = rec.elapsed_s < 0.1
      ? `${rec.elapsed_ms.toFixed(1)}ms`
      : `${rec.elapsed_s.toFixed(2)}s`;
    tr.innerHTML =
      `<td style="text-align:left;font-weight:600">${escapeHtml(rec.track_name)}</td>`
      + `<td>${tCell} (${rec.speedup_vs_fem.toFixed(2)}×)</td>`
      + `<td>${rec.dc_signed_pct >= 0 ? "+" : ""}${rec.dc_signed_pct.toFixed(2)}%</td>`
      + `<td>${accCell}</td>`
      + `<td>${rec.vm_p99_mpa.toFixed(3)}</td>`
      + `<td>${escapeHtml(leakCell)}</td>`
      + `<td>${kCell}</td>`;
    tr.onclick = () => {
      tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("active"));
      tr.classList.add("active");
      displayTrackCompareResult(rec, data.task_type);
    };
    tbody.appendChild(tr);
  });
  renderCmpBarChart($("cmpBarSvg"), data.results || [], data.task_type);
  const pickIdx = (data.results && data.results.length > 1) ? 1 : 0;
  const pickRow = tbody.querySelector(`tr[data-idx="${pickIdx}"]`);
  if (pickRow) pickRow.click();
}

async function refreshTrackComparePreview(forceFit = false) {
  const seq = ++_cmpPreviewSeq;
  try {
    const p = getCmpPayload();
    const data = await fetchTrackComparePreview(p);
    if (seq !== _cmpPreviewSeq) return;
    if (document.querySelector(".itab.active")?.dataset.tab !== "tabCompare") return;
    enterCompareViewportState(true);
    state.lastResult = data;
    state.regionByElem = new Map((data.voxels || []).filter((v) => v.elem_idx != null).map((v) => [v.elem_idx, v.region || "design"]));
    state.previewBaseArrows = data.load_arrows || [];
    state.activeLoadIdx = 0;
    renderCurrentScene();
    viewer?.renderSpcCones(data.fixed_points || [], Math.min(...(data.voxel_size || [10])));
    refreshSpiderFromSelection();
    refreshLoadVectorDisplay(0);
    if (forceFit) viewer?.fitToView(data.bbox);
    const m = data.meta;
    if ($("cmpStatus") && m) {
      $("cmpStatus").textContent = `${m.geometry_name} · ${m.n_dof.toLocaleString()} DoF · θ=${m.load_angle_deg >= 0 ? "+" : ""}${m.load_angle_deg}° · ξ=${m.effective_support_ratio.toFixed(2)} (${m.support_type}) · 최소vf≥${m.min_feasible_vol_frac.toFixed(2)}`;
    }
  } catch (err) {
    if (seq === _cmpPreviewSeq && $("cmpStatus")) $("cmpStatus").textContent = `미리보기 오류: ${err.message}`;
  }
}

function scheduleCmpPreview(forceFit = false) {
  clearTimeout(_cmpDebounce);
  _cmpDebounce = setTimeout(() => refreshTrackComparePreview(forceFit), 120);
}

function initTrackCompareUI() {
  if (!$("cmpGeom")) return;
  syncCmpSupportRange();
  syncCmpTaskUI();
  const updLabels = () => {
    const ang = parseFloat($("cmpAngle").value || "0");
    if ($("lblCmpAngle")) $("lblCmpAngle").textContent = `${ang >= 0 ? "+" : ""}${ang}°`;
    if ($("lblCmpSupportPos")) $("lblCmpSupportPos").textContent = parseFloat($("cmpSupportPos").value || "0").toFixed(2);
  };
  updLabels();

  $("cmpTask").addEventListener("change", () => {
    syncCmpTaskUI();
    scheduleCmpPreview(false);
  });
  $("cmpAngle").addEventListener("input", () => { updLabels(); scheduleCmpPreview(false); });
  $("cmpSupportPos").addEventListener("input", () => { updLabels(); scheduleCmpPreview(false); });
  $("cmpSupportType").addEventListener("change", () => scheduleCmpPreview(false));
  $("cmpGeom").addEventListener("change", () => {
    syncCmpSupportRange();
    scheduleCmpPreview(true);
  });
  ["cmpNx", "cmpNy", "cmpNz"].forEach((id) => $(id).addEventListener("change", () => scheduleCmpPreview(true)));
  $("btnCmpPreview").onclick = () => refreshTrackComparePreview(true);

  const tabCmpBtn = document.querySelector('.itab[data-tab="tabCompare"]');
  if (tabCmpBtn) {
    tabCmpBtn.addEventListener("click", () => {
      scheduleCmpPreview(true);
    });
  }

  $("btnCmpRun").onclick = async () => {
    if (state.running) {
      showToast("다른 최적화 작업이 실행 중입니다.", "warn");
      return;
    }
    const payload = getCmpPayload();
    if (payload.tracks.length < 2) {
      showToast("Track FEM 외에 비교할 Track을 최소 1개 이상 선택하세요.", "warn");
      return;
    }
    clearTimeout(_cmpDebounce);
    _cmpPreviewSeq++;
    state.running = true;
    $("btnCmpRun").disabled = true;
    $("btnCmpPreview").disabled = true;
    $("btnRun").disabled = true;
    if ($("btnContinue")) $("btnContinue").disabled = true;
    $("btnReset").disabled = true;
    if ($("cmpStatus")) $("cmpStatus").textContent = `Track ${payload.tracks.length}종 실측 비교 실행 중...`;
    try {
      const data = await runTrackCompare(payload);
      setChartTab("compare");
      renderTrackCompareResults(data);
      if ($("cmpStatus")) {
        const db = data.direct_backend === "pypardiso" ? "PyPARDISO" : "SuperLU";
        $("cmpStatus").textContent = `완료 (${data.total_elapsed_s}s) · ${data.meta.n_dof.toLocaleString()} DoF · 기준선 ${db} · 전처리기 ${data.preconditioner || "auto"} · 하단 표 행 클릭 → 3D 전환`;
      }
      showToast(`Track 비교 완료 (${data.results.length}종, ${data.total_elapsed_s}s)`, "success");
    } catch (err) {
      if ($("cmpStatus")) $("cmpStatus").textContent = `오류: ${err.message}`;
      showToast(`Track 비교 실패: ${err.message}`, "error", 6000);
    } finally {
      state.running = false;
      $("btnCmpRun").disabled = false;
      $("btnCmpPreview").disabled = false;
      $("btnRun").disabled = false;
      $("btnReset").disabled = false;
      updateContinueState();
    }
  };
}

// ---------- Standalone Static/Dynamic Analysis Comparator (A01~A05, FEM vs Others / A vs B) ----------
const _AC_STATIC_ALGOS = [
  ["track_fem", "Track FEM (직접해)"],
  ["track_a_pcg", "Track A (PCG · 0 B K)"],
  ["track_a_pcg_itd", "Track A (PCG)+ITD"],
  ["track_a_td_base", "Track A (TD-Base)"],
  ["track_a_td_balanced", "Track A (TD-Balanced)"],
  ["track_a_td_refined", "Track A (TD-Refined)"],
  ["track_a_td_bal_itd", "Track A (TD-Bal)+ITD"],
];
const _AC_DYNAMIC_ALGOS = [
  ["dyn_fem_modal", "Full FEM 모달 (Newmark-β)"],
  ["dyn_cms", "Craig-Bampton CMS 축소"],
  ["dyn_td_modal", "1D-TD 모달 (0 B K/M)"],
  ["dyn_esl_peak", "동적 ESL 피크 스냅샷"],
  ["dyn_spacetime_pgd", "4D Space-Time PGD"],
];

function _displayAnaComparePayload(vp, titleSuffix = "") {
  if (!vp) return;
  state.isPreview = false;
  state.compareMode = true;
  state.lastResult = vp;
  state.regionByElem = new Map((vp.voxels || []).filter((v) => v.elem_idx != null).map((v) => [v.elem_idx, v.region || "design"]));
  state.previewBaseArrows = vp.load_arrows || [];
  state.liveArrows = vp.load_arrows || [];
  state.activeLoadIdx = 0;
  if ($("fieldMode") && $("fieldMode").value === "density") $("fieldMode").value = "von_mises";
  renderCurrentScene();
  viewer?.renderSpcCones(vp.fixed_points || [], Math.min(...(vp.voxel_size || [10])));
  refreshSpiderFromSelection();
  refreshLoadVectorDisplay(0);
  if (titleSuffix && $("hud")) $("hud").innerHTML += ` · <b>${escapeHtml(titleSuffix)}</b>`;
}

function initAnalysisCompareUI(catalogData) {
  const selM = $("acModel");
  if (!selM) return;

  // Sub-panel switcher inside tabCompare
  const setSub = (which) => {
    $("btnCmpSubAna")?.classList.toggle("active", which === "ana");
    $("btnCmpSubTo")?.classList.toggle("active", which === "to");
    if ($("anaCompareWrap")) $("anaCompareWrap").style.display = which === "ana" ? "flex" : "none";
    if ($("paramCompareWrap")) $("paramCompareWrap").style.display = which === "to" ? "flex" : "none";
  };
  $("btnCmpSubAna")?.addEventListener("click", () => { setSub("ana"); loadAcPreview(true); });
  $("btnCmpSubTo")?.addEventListener("click", () => { setSub("to"); scheduleCmpPreview(true); });

  // Populate model selector (A01~A05 first, then M01~M14)
  selM.innerHTML = "";
  const grpA = document.createElement("optgroup");
  grpA.label = "해석 전용 형상 (A01~A05)";
  (catalogData.analysis_models || []).forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `[${m.id}] ${m.name}`;
    grpA.appendChild(opt);
  });
  selM.appendChild(grpA);
  const grpM = document.createElement("optgroup");
  grpM.label = "위상최적화 프리셋 (M01~M14)";
  (catalogData.models || []).forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `[${m.id}] ${m.name}`;
    grpM.appendChild(opt);
  });
  selM.appendChild(grpM);
  if ((catalogData.analysis_models || []).length > 0) selM.value = "A01";

  const syncMeshFromModel = () => {
    const m = state.modelsMap[selM.value];
    if (!m) return;
    if ($("acNx")) $("acNx").value = m.nx;
    if ($("acNy")) $("acNy").value = m.ny;
    if ($("acNz")) $("acNz").value = m.nz;
  };
  syncMeshFromModel();

  const syncModeUI = () => {
    const isDyn = $("acAnalysisType").value === "dynamic";
    const cmpMode = $("acCompareMode").value;
    const isCross = cmpMode === "cross_mesh";
    const isPair = cmpMode === "pair_ab";
    const mInfo = state.modelsMap[selM.value] || {};
    const hasCad = Boolean(mInfo.cad_path || mInfo.is_uploaded_cad || mInfo.has_cad);
    if ($("acStaticLoadBox")) $("acStaticLoadBox").style.display = isDyn ? "none" : "";
    if ($("acDynZetaBox")) $("acDynZetaBox").style.display = isDyn ? "" : "none";
    if ($("acDynSourceBox")) $("acDynSourceBox").style.display = isDyn ? "" : "none";
    if ($("acCrossMeshBox")) $("acCrossMeshBox").style.display = isCross ? "" : "none";
    if ($("acCrossStaticChks")) $("acCrossStaticChks").style.display = isDyn ? "none" : "grid";
    if ($("acCrossDynChks")) $("acCrossDynChks").style.display = isDyn ? "grid" : "none";
    if ($("acStaticChks")) $("acStaticChks").style.display = isDyn ? "none" : "grid";
    if ($("acDynChks")) $("acDynChks").style.display = isDyn ? "grid" : "none";
    if ($("acVsFemBox")) $("acVsFemBox").style.display = (!isPair && !isCross) ? "" : "none";
    if ($("acPairBox")) $("acPairBox").style.display = isPair ? "" : "none";
    const baseList = isDyn ? _AC_DYNAMIC_ALGOS : _AC_STATIC_ALGOS;
    const list = hasCad
      ? (isDyn
        ? [
          ["tet10::dyn_tet10_modal", "[Tet10 Gmsh 2차] 모달 (Consistent M · Mode-Accel)"],
          ["tet4::dyn_tet4_modal", "[Tet4 Gmsh] 모달 (Newmark-β · Mode-Accel)"],
          ["itd_hex::dyn_fem_modal", "[ITD헥사] FEM 모달 (Mode-Accel)"],
          ["itd_hex::dyn_td_modal", "[ITD헥사] 1D-TD 모달"],
          ["voxel::dyn_fem_modal", "[0/1복셀] FEM 모달 (Mode-Accel)"],
          ...baseList,
        ]
        : [
          ["tet10::tet10_fem", "[Tet10 Gmsh 2차] 고정밀 FEM"],
          ["tet4::tet4_fem", "[Tet4 Gmsh] 적합 FEM"],
          ["itd_hex::track_a_pcg_itd", "[ITD헥사] Track A+ITD"],
          ["itd_hex::track_fem", "[ITD헥사] Track FEM"],
          ["voxel::track_fem", "[0/1복셀] Track FEM"],
          ["voxel::track_a_pcg", "[0/1복셀] Track A (PCG)"],
          ...baseList,
        ])
      : baseList;
    const fillSel = (el, defIdx) => {
      if (!el) return;
      el.innerHTML = list.map(([k, lbl]) => `<option value="${k}">${escapeHtml(lbl)}</option>`).join("");
      el.value = list[Math.min(defIdx, list.length - 1)][0];
    };
    fillSel($("acAlgoA"), 0);
    fillSel($("acAlgoB"), 1);
  };
  syncModeUI();
  $("acAnalysisType")?.addEventListener("change", syncModeUI);
  $("acCompareMode")?.addEventListener("change", syncModeUI);

  const loadAcPreview = async (forceFit = true) => {
    const mid = selM.value || "A01";
    const nx = Math.max(4, Math.min(40, parseInt($("acNx")?.value || "20", 10)));
    const ny = Math.max(3, Math.min(18, parseInt($("acNy")?.value || "8", 10)));
    const nz = Math.max(3, Math.min(24, parseInt($("acNz")?.value || "20", 10)));
    const acMesh = $("acMeshMode")?.value || "auto";
    try {
      const data = await fetchPreview(mid, nx, ny, nz, acMesh, 2);
      enterCompareViewportState(true);
      state.lastResult = data;
      state.regionByElem = new Map((data.voxels || []).filter((v) => v.elem_idx != null).map((v) => [v.elem_idx, v.region || "design"]));
      state.previewBaseArrows = data.load_arrows || [];
      state.activeLoadIdx = 0;
      renderCurrentScene();
      viewer?.renderSpcCones(data.fixed_points || [], Math.min(...(data.voxel_size || [10])));
      refreshSpiderFromSelection();
      refreshLoadVectorDisplay(0);
      if (forceFit) viewer?.fitToView(data.bbox);
      if ($("acStatus")) {
        const countTxt = data.surface_mesh
          ? `${data.surface_mesh.cell_type === "tet10" ? "Tet10" : "Tet4"} ${data.surface_mesh.n_tets} tets (ΔVol ${data.metrics?.vol_err_pct ?? 0}%)`
          : `활성 복셀 ${data.voxels.length.toLocaleString()}개${data.has_cad ? ` (ΔVol ${data.metrics?.vol_err_pct ?? 0}%)` : ""}`;
        $("acStatus").textContent = `[${mid}] ${data.model.name} · ${countTxt} 프리뷰 표시`;
      }
    } catch (err) {
      if ($("acStatus")) $("acStatus").textContent = `프리뷰 오류: ${err.message}`;
    }
  };
  selM.addEventListener("change", () => { syncMeshFromModel(); syncModeUI(); loadAcPreview(true); });
  $("acMeshMode")?.addEventListener("change", () => loadAcPreview(false));
  $("btnAcPreview")?.addEventListener("click", () => loadAcPreview(true));
  document.querySelector('.itab[data-tab="tabCompare"]')?.addEventListener("click", () => {
    if ($("btnCmpSubAna")?.classList.contains("active")) loadAcPreview(true);
  });

  $("btnAcRun")?.addEventListener("click", async () => {
    if (state.running) {
      showToast("다른 작업이 실행 중입니다.", "warn");
      return;
    }
    const isDyn = $("acAnalysisType").value === "dynamic";
    const mode = $("acCompareMode").value;
    const algos = [];
    if (mode === "cross_mesh") {
      algos.push(isDyn ? "tet4::dyn_tet4_modal" : "tet4::tet4_fem");
      document.querySelectorAll(isDyn ? ".ac-cross-dyn-chk" : ".ac-cross-chk").forEach((c) => {
        if (c.checked) algos.push(c.value);
      });
    } else if (mode === "vs_fem") {
      document.querySelectorAll(isDyn ? ".ac-dyn-chk" : ".ac-algo-chk").forEach((c) => {
        if (c.checked) algos.push(c.value);
      });
    }
    const payload = {
      model_id: selM.value || "A01",
      analysis_type: isDyn ? "dynamic" : "static",
      compare_mode: mode,
      mesh_mode: $("acMeshMode")?.value || "auto",
      hex_formulation: $("hexFormulation")?.value || "standard",
      n_sub: 2,
      algorithms: (mode === "vs_fem" || mode === "cross_mesh") ? algos : null,
      algo_a: mode === "pair_ab" ? $("acAlgoA").value : null,
      algo_b: mode === "pair_ab" ? $("acAlgoB").value : null,
      E_mpa: +(parseFloat($("eMpa")?.value) || 70000),
      nu: +(parseFloat($("nuVal")?.value) || 0.33),
      density_kg_m3: +(parseFloat($("rhoKg")?.value) || 2700),
      nx: Math.max(4, Math.min(40, parseInt($("acNx")?.value || "20", 10))),
      ny: Math.max(3, Math.min(18, parseInt($("acNy")?.value || "8", 10))),
      nz: Math.max(3, Math.min(24, parseInt($("acNz")?.value || "20", 10))),
      preconditioner: $("acPrec")?.value || "auto",
      load_angle_deg: parseFloat($("acLoadAngle")?.value || "0"),
      load_scale: 1.0,
      dynamic_source: isDyn ? ($("acDynSource")?.value || "half_sine") : null,
      damping_zeta: parseFloat($("acZeta")?.value || "0.03"),
      n_modes: 6,
    };
    state.running = true;
    $("btnAcRun").disabled = true;
    $("btnRun").disabled = true;
    if ($("btnAnalyze")) $("btnAnalyze").disabled = true;
    if ($("acStatus")) $("acStatus").textContent = `${payload.model_id} ${isDyn ? "동해석" : "정해석"} ${mode === "cross_mesh" ? "3-메쉬 교차 비교" : "비교"} 실행 중...`;
    try {
      const data = await runAnalysisCompare(payload);
      state.lastAnaCompare = data;
      // Reuse bottom Track comparison table & SVG bar chart
      setChartTab("compare");
      const tbody = $("cmpTableBody");
      if ($("cmpAccHdr")) $("cmpAccHdr").textContent = isDyn ? "f1 / ΔVol%" : (data.same_mesh ? "u_L2%" : "ΔVol% / Δ|u|%");
      if (tbody) {
        tbody.innerHTML = "";
        (data.results || []).forEach((rec, idx) => {
          const tr = document.createElement("tr");
          let accCell = "";
          if (isDyn) {
            accCell = `${rec.f1_hz != null ? rec.f1_hz.toFixed(1) + "Hz" : "-"} / ${Number(rec.vol_err_pct ?? 0).toFixed(2)}%`;
          } else if (rec.u_rel_l2_pct != null) {
            accCell = `${rec.u_rel_l2_pct.toFixed(3)}%`;
          } else {
            const du = rec.max_disp_diff_pct ?? 0;
            accCell = `${Number(rec.vol_err_pct ?? 0).toFixed(2)}% / ${du >= 0 ? "+" : ""}${du.toFixed(1)}%`;
          }
          const kCell = rec.k_mem_mb <= 0 ? "0 B" : `${rec.k_mem_mb.toFixed(1)}M`;
          const leakCell = rec.bc_leakage === 0 ? "0.0" : rec.bc_leakage.toExponential(1);
          tr.innerHTML =
            `<td style="text-align:left;font-weight:600">${escapeHtml(rec.track_name)}</td>`
            + `<td>${rec.elapsed_ms.toFixed(1)}ms (${rec.speedup_vs_ref.toFixed(2)}×)</td>`
            + `<td>${rec.dc_signed_pct >= 0 ? "+" : ""}${rec.dc_signed_pct.toFixed(2)}%</td>`
            + `<td>${escapeHtml(accCell)}</td>`
            + `<td>${rec.vm_p99_mpa.toFixed(3)}</td>`
            + `<td>${escapeHtml(leakCell)}</td>`
            + `<td>${kCell}</td>`;
          tr.onclick = () => {
            tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("active"));
            tr.classList.add("active");
            _displayAnaComparePayload(rec.viewer_payload, `[${rec.track_name}]`);
          };
          if (idx === 0) tr.classList.add("active");
          tbody.appendChild(tr);
        });
      }
      renderCmpBarChart($("cmpBarSvg"), data.results || [], "fe_analysis");

      // Render dynamic response curves in convSvg if dynamic
      if (data.dynamic_response) {
        state.lastDynamicResponse = data.dynamic_response;
        renderDynamicResponseChart($("convSvg"), data.dynamic_response);
      }

      // Show A/B pairwise summary card & |B-A| diff field button (only when same_mesh hex)
      const pCard = $("acPairSummary");
      if (pCard) {
        if (data.pairwise_summary) {
          const ps = data.pairwise_summary;
          const hasDiff = Boolean(data.diff_viewer_payload);
          const uTxt = ps.u_diff_l2_pct != null
            ? `u_L2: <b>${ps.u_diff_l2_pct.toFixed(3)}%</b>`
            : `ΔVol A/B: <b>${Number(ps.vol_err_a_pct ?? 0).toFixed(2)}% / ${Number(ps.vol_err_b_pct ?? 0).toFixed(2)}%</b> · Δ|u|: <b>${Number(ps.max_disp_diff_pct ?? 0).toFixed(2)}%</b>`;
          pCard.style.display = "block";
          pCard.innerHTML =
            `<b>1:1 비교:</b> ${escapeHtml(ps.algo_a_name)} vs ${escapeHtml(ps.algo_b_name)}<br>`
            + `속도비 B/A: <b>${ps.speedup_b_vs_a.toFixed(2)}×</b> · ${uTxt} · ΔC: <b>${ps.dc_diff_pct.toFixed(3)}%</b> · Δσ_P99: <b>${ps.vm_p99_diff_pct.toFixed(3)}%</b>`
            + (ps.f1_diff_pct != null ? ` · Δf1: <b>${ps.f1_diff_pct.toFixed(2)}%</b>` : "")
            + `<div class="pair-ab-btns">`
            + `<button type="button" class="ghost" id="btnViewPairA">A 보기</button>`
            + `<button type="button" class="ghost" id="btnViewPairB">B 보기</button>`
            + (hasDiff ? `<button type="button" class="primary" id="btnViewPairDiff" style="padding:3px 6px;font-size:10px">|B-A| 차이장</button>` : `<span class="hint" style="align-self:center">이종 메쉬(차이장 비활성)</span>`)
            + `</div>`;
          $("btnViewPairA").onclick = () => _displayAnaComparePayload(data.results[0].viewer_payload, `[A] ${ps.algo_a_name}`);
          $("btnViewPairB").onclick = () => _displayAnaComparePayload(data.results[1].viewer_payload, `[B] ${ps.algo_b_name}`);
          if (hasDiff) $("btnViewPairDiff").onclick = () => _displayAnaComparePayload(data.diff_viewer_payload, "[|B-A| 차이장]");
          _displayAnaComparePayload(data.results[1].viewer_payload, `[B] ${ps.algo_b_name}`);
        } else {
          pCard.style.display = "none";
          const pick = data.results.length > 1 ? data.results[1] : data.results[0];
          _displayAnaComparePayload(pick.viewer_payload, `[${pick.track_name}]`);
        }
      }
      if ($("acStatus")) {
        const refTag = data.same_mesh ? `${data.meta.n_elems_active.toLocaleString()} 요소` : `3-메쉬 (기준 ${data.reference_label})`;
        $("acStatus").textContent = `완료 (${data.total_elapsed_s}s) · ${refTag} · ${data.results.length}건 비교됨`;
      }
      showToast(`해석 비교 완료 (${data.results.length}종, ${data.total_elapsed_s}s)`, "success");
    } catch (err) {
      if ($("acStatus")) $("acStatus").textContent = `오류: ${err.message}`;
      showToast(`해석 비교 실패: ${err.message}`, "error", 6000);
    } finally {
      state.running = false;
      $("btnAcRun").disabled = false;
      $("btnRun").disabled = false;
      if ($("btnAnalyze")) $("btnAnalyze").disabled = false;
      updateContinueState();
    }
  });
}

init();

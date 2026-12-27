// WHT-HTO Studio v4.0 — SVG Charts (2-axis Convergence + Dual 6-Axis Relative-Scale Profiles)

const AXIS_COLORS = {
  Fx: "#ef4444",
  Fy: "#22c55e",
  Fz: "#38bdf8",
  Mx: "#f97316",
  My: "#a855f7",
  Mz: "#eab308",
};

function cssVar(name, fallback) {
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

function escapeXml(str) {
  return String(str).replace(/[<>&'"]/g, (ch) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", "'": "&apos;", '"': "&quot;" }[ch]));
}

function formatTick(v) {
  const av = Math.abs(v);
  if (av === 0) return "0";
  if (av >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (av >= 1e3) return (v / 1e3).toFixed(1) + "k";
  if (av >= 10) return v.toFixed(0);
  if (av >= 1) return v.toFixed(1);
  return v.toFixed(2);
}

/**
 * Render dual-axis SVG chart: Compliance (or dimensionless normalized objective) + Volume Fraction.
 * Includes Outer ESL vertical dashed boundaries and clickable cursor synced to playback slider.
 */
export function renderConvergenceChart(svgEl, {
  history = [],
  vfHistory = [],
  outerBoundaries = [],
  activeIdx = -1,
  normalized = false,
  onSelectIndex = null,
}) {
  if (!svgEl) return;
  const muted = cssVar("--muted", "#94a3b8");
  const grid = cssVar("--chart-grid", "#23304a");
  const okColor = cssVar("--ok", "#22c55e");
  const accent = cssVar("--accent", "#38bdf8");
  const warn = cssVar("--warn", "#f59e0b");

  if (!history || history.length < 1) {
    svgEl.setAttribute("viewBox", "0 0 600 175");
    svgEl.innerHTML = `<text x="20" y="92" fill="${muted}" font-size="12">실행 후 수렴 곡선(목적값 + 체적비)이 표시됩니다.</text>`;
    return;
  }

  const W = 600, H = 175;
  const padL = 56, padR = 46, padT = 22, padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const n = history.length;

  const cMin = Math.min(...history);
  const cMax = Math.max(...history);
  const cSpan = Math.max(cMax - cMin, Math.abs(cMax) * 0.05, 1e-9);
  const loC = cMin - 0.06 * cSpan;
  const hiC = cMax + 0.08 * cSpan;

  const xOf = (i) => (n === 1 ? padL + plotW * 0.5 : padL + (i / (n - 1)) * plotW);
  const yCOf = (c) => padT + plotH - ((c - loC) / (hiC - loC)) * plotH;
  const yVOf = (v) => padT + plotH - Math.max(0, Math.min(1, v)) * plotH;

  const yGrid = [0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
    const y = (padT + plotH - frac * plotH).toFixed(1);
    const cv = loC + frac * (hiC - loC);
    const vf = frac;
    return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${grid}" stroke-width="0.8"/>`
      + `<text x="${padL - 5}" y="${(+y + 3).toFixed(1)}" fill="${okColor}" font-size="9" text-anchor="end">${formatTick(cv)}</text>`
      + `<text x="${W - padR + 5}" y="${(+y + 3).toFixed(1)}" fill="${accent}" font-size="9">${(vf * 100).toFixed(0)}%</text>`;
  }).join("");

  const outerLines = (outerBoundaries || []).map((ob) => {
    if (ob.idx <= 0 || ob.idx >= n) return "";
    const x = xOf(ob.idx).toFixed(1);
    return `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="${warn}" stroke-dasharray="4 3" stroke-width="1.2"/>`
      + `<text x="${(+x + 2).toFixed(1)}" y="${padT + 9}" fill="${warn}" font-size="8.5">O${escapeXml(ob.outer)}</text>`;
  }).join("");

  const cPts = history.map((c, i) => `${xOf(i).toFixed(1)},${yCOf(c).toFixed(1)}`).join(" ");
  let vfSvg = "";
  if (vfHistory && vfHistory.length === n) {
    const vPts = vfHistory.map((v, i) => `${xOf(i).toFixed(1)},${yVOf(v).toFixed(1)}`).join(" ");
    vfSvg = `<polyline fill="none" stroke="${accent}" stroke-width="1.6" stroke-dasharray="3 2" points="${vPts}"/>`;
  }

  let cursorSvg = "";
  if (activeIdx >= 0 && activeIdx < n) {
    const cx = xOf(activeIdx).toFixed(1);
    const cy = yCOf(history[activeIdx]).toFixed(1);
    cursorSvg = `<line x1="${cx}" y1="${padT}" x2="${cx}" y2="${padT + plotH}" stroke="#ef4444" stroke-width="1.2" opacity="0.85"/>`
      + `<circle cx="${cx}" cy="${cy}" r="3.8" fill="#ef4444" stroke="#ffffff" stroke-width="1"/>`;
  }

  const yTitle = normalized ? "무차원 정규화 목적값" : "컴플라이언스 (N·mm)";
  const lastVal = history[n - 1];
  const firstVal = history[0];
  const summaryTxt = `${yTitle}: ${formatTick(firstVal)} → ${formatTick(lastVal)}`;

  svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svgEl.innerHTML = `${yGrid}${outerLines}`
    + `<polyline fill="none" stroke="${okColor}" stroke-width="2" points="${cPts}"/>`
    + `${vfSvg}${cursorSvg}`
    + `<text x="${padL}" y="13" fill="${okColor}" font-size="9.5" font-weight="600">${escapeXml(summaryTxt)}</text>`
    + `<text x="${W - padR}" y="13" fill="${accent}" font-size="9.5" text-anchor="end">체적비 (%)</text>`
    + `<text x="${padL + plotW * 0.5}" y="${H - 6}" fill="${muted}" font-size="9" text-anchor="middle">평가 / 반복 인덱스 (클릭하여 프레임 이동)</text>`;

  svgEl.onclick = (ev) => {
    if (!onSelectIndex || n < 1) return;
    const rect = svgEl.getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * W;
    const frac = Math.max(0, Math.min(1, (mx - padL) / plotW));
    const idx = Math.round(frac * (n - 1));
    onSelectIndex(idx);
  };
}

/**
 * Render one 3-axis shared-Y profile chart (Forces: Fx/Fy/Fz, or Moments: Mx/My/Mz).
 * Applies live per-axis scale factors so relative magnitudes update immediately.
 */
export function renderThreeAxisChart(svgEl, {
  t_ms = [],
  series = {},
  keys = ["Fx", "Fy", "Fz"],
  scales = [1, 1, 1],
  esl_t_ms = [],
  unit = "N",
  visible = { Fx: true, Fy: true, Fz: true },
}) {
  if (!svgEl) return;
  const muted = cssVar("--muted", "#94a3b8");
  const grid = cssVar("--chart-grid", "#23304a");

  if (!t_ms || t_ms.length < 2) {
    svgEl.setAttribute("viewBox", "0 0 380 135");
    svgEl.innerHTML = `<text x="14" y="70" fill="${muted}" font-size="10.5">동하중 CSV 프로파일 없음</text>`;
    return;
  }

  const W = 380, H = 135;
  const padL = 44, padR = 10, padT = 10, padB = 20;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const tMin = Math.min(...t_ms);
  const tMax = Math.max(...t_ms, tMin + 1e-6);

  // Compute shared Y range strictly across active scaled curves for honest relative magnitude display.
  let yMin = Infinity;
  let yMax = -Infinity;
  const scaledData = {};
  keys.forEach((k, idx) => {
    const arr = series[k] || [];
    const s = Number.isFinite(scales[idx]) ? scales[idx] : 1.0;
    const sc = arr.map((v) => v * s);
    scaledData[k] = sc;
    if (visible[k] !== false) {
      for (let i = 0; i < sc.length; i++) {
        if (sc[i] < yMin) yMin = sc[i];
        if (sc[i] > yMax) yMax = sc[i];
      }
    }
  });
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    yMin = -1; yMax = 1;
  }
  const yAbsMax = Math.max(Math.abs(yMin), Math.abs(yMax), 1e-9);
  const span = Math.max(yMax - yMin, yAbsMax * 0.1, 1e-9);
  const loY = Math.min(0, yMin) - 0.06 * span;
  const hiY = Math.max(0, yMax) + 0.08 * span;

  const xOf = (t) => padL + ((t - tMin) / (tMax - tMin)) * plotW;
  const yOf = (y) => padT + plotH - ((y - loY) / (hiY - loY)) * plotH;

  const ticks = [loY, 0.5 * (loY + hiY), hiY];
  const gridSvg = ticks.map((tv) => {
    const y = yOf(tv).toFixed(1);
    return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${grid}" stroke-width="0.7"/>`
      + `<text x="${padL - 4}" y="${(+y + 3).toFixed(1)}" fill="${muted}" font-size="8.5" text-anchor="end">${formatTick(tv)}</text>`;
  }).join("");

  const zeroY = yOf(0).toFixed(1);
  const zeroLine = `<line x1="${padL}" y1="${zeroY}" x2="${W - padR}" y2="${zeroY}" stroke="${muted}" stroke-width="0.8" opacity="0.5"/>`;

  const eslSvg = (esl_t_ms || []).map((et, i) => {
    const x = xOf(et).toFixed(1);
    return `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="#ef4444" stroke-dasharray="3 2" stroke-width="1" opacity="0.75"/>`
      + `<text x="${(+x + 2).toFixed(1)}" y="${padT + 8}" fill="#ef4444" font-size="7.5">E${i + 1}</text>`;
  }).join("");

  const linesSvg = keys.map((k) => {
    if (visible[k] === false) return "";
    const sc = scaledData[k];
    if (!sc || sc.length !== t_ms.length) return "";
    const pts = t_ms.map((t, i) => `${xOf(t).toFixed(1)},${yOf(sc[i]).toFixed(1)}`).join(" ");
    return `<polyline fill="none" stroke="${AXIS_COLORS[k] || "#38bdf8"}" stroke-width="1.65" stroke-linejoin="round" points="${pts}"/>`;
  }).join("");

  svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svgEl.innerHTML = `${gridSvg}${zeroLine}${eslSvg}${linesSvg}`
    + `<line class="chart-crosshair" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="${cssVar("--accent", "#38bdf8")}" stroke-dasharray="2 2" stroke-width="1" opacity="0"/>`
    + `<text class="chart-hover-label" x="${padL + 4}" y="${padT + 10}" fill="${cssVar("--text", "#e6edf7")}" font-size="8.5" font-weight="600" opacity="0"></text>`
    + `<text x="${padL}" y="${H - 5}" fill="${muted}" font-size="8">${tMin.toFixed(0)} ms</text>`
    + `<text x="${W - padR}" y="${H - 5}" fill="${muted}" font-size="8" text-anchor="end">${tMax.toFixed(0)} ms (${escapeXml(unit)})</text>`;

  svgEl.onmousemove = (ev) => {
    const rect = svgEl.getBoundingClientRect();
    const sx = ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * W;
    const ch = svgEl.querySelector(".chart-crosshair");
    const lb = svgEl.querySelector(".chart-hover-label");
    if (!ch || !lb || sx < padL || sx > W - padR) {
      if (ch) ch.setAttribute("opacity", "0");
      if (lb) lb.setAttribute("opacity", "0");
      return;
    }
    const frac = (sx - padL) / plotW;
    const idx = Math.max(0, Math.min(t_ms.length - 1, Math.round(frac * (t_ms.length - 1))));
    ch.setAttribute("x1", String(xOf(t_ms[idx]).toFixed(1)));
    ch.setAttribute("x2", String(xOf(t_ms[idx]).toFixed(1)));
    ch.setAttribute("opacity", "0.75");
    const summary = keys
      .filter((k) => visible[k] !== false && scaledData[k])
      .map((k) => `${k}:${formatTick(scaledData[k][idx])}`)
      .join("  ");
    lb.textContent = `${t_ms[idx].toFixed(1)} ms  ${summary}`;
    lb.setAttribute("opacity", "1");
  };
  svgEl.onmouseleave = () => {
    const ch = svgEl.querySelector(".chart-crosshair");
    const lb = svgEl.querySelector(".chart-hover-label");
    if (ch) ch.setAttribute("opacity", "0");
    if (lb) lb.setAttribute("opacity", "0");
  };
}

export function renderEmptyDynamicNotice(svgEl, message) {
  if (!svgEl) return;
  const muted = cssVar("--muted", "#94a3b8");
  svgEl.setAttribute("viewBox", "0 0 380 135");
  svgEl.innerHTML = `<text x="14" y="70" fill="${muted}" font-size="10.5">${escapeXml(message)}</text>`;
}

/**
 * Render multi-series dynamic energy response curves U(t) (N*mm) over time (ms).
 * Used for standalone dynamic analysis and dynamic algorithm comparisons.
 */
export function renderDynamicResponseChart(svgEl, {
  t_ms = [],
  series = [],
  title = "동적 변형에너지 응답 U(t) (N·mm)",
}) {
  if (!svgEl) return;
  const muted = cssVar("--muted", "#94a3b8");
  const grid = cssVar("--chart-grid", "#23304a");
  if (!t_ms || t_ms.length < 2 || !series || series.length === 0) {
    svgEl.setAttribute("viewBox", "0 0 600 175");
    svgEl.innerHTML = `<text x="20" y="92" fill="${muted}" font-size="12">동해석 실행 후 시간 응답 곡선 U(t)가 표시됩니다.</text>`;
    return;
  }

  const W = 600, H = 175;
  const padL = 56, padR = 16, padT = 26, padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const tMin = Math.min(...t_ms);
  const tMax = Math.max(...t_ms, tMin + 1e-6);
  let yMax = 0;
  series.forEach((s) => {
    (s.values || []).forEach((v) => {
      if (Number.isFinite(v) && v > yMax) yMax = v;
    });
  });
  yMax = Math.max(yMax * 1.08, 1e-9);

  const xOf = (t) => padL + ((t - tMin) / (tMax - tMin)) * plotW;
  const yOf = (y) => padT + plotH - (Math.max(0, y) / yMax) * plotH;

  const gridSvg = [0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
    const y = (padT + plotH - frac * plotH).toFixed(1);
    return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${grid}" stroke-width="0.8"/>`
      + `<text x="${padL - 5}" y="${(+y + 3).toFixed(1)}" fill="${muted}" font-size="9" text-anchor="end">${formatTick(frac * yMax)}</text>`;
  }).join("");

  const linesSvg = series.map((s) => {
    const vals = s.values || [];
    if (vals.length !== t_ms.length) return "";
    const pts = t_ms.map((t, i) => `${xOf(t).toFixed(1)},${yOf(vals[i]).toFixed(1)}`).join(" ");
    const dash = s.dashed ? ` stroke-dasharray="5 3"` : "";
    return `<polyline fill="none" stroke="${s.color || "#38bdf8"}" stroke-width="1.9"${dash} points="${pts}"/>`;
  }).join("");

  const legendSvg = series.slice(0, 5).map((s, idx) => {
    const lx = padL + idx * 106;
    const lbl = String(s.label || "").slice(0, 14);
    return `<rect x="${lx}" y="8" width="10" height="3" fill="${s.color || "#38bdf8"}"/>`
      + `<text x="${lx + 14}" y="13" fill="${muted}" font-size="8.6">${escapeXml(lbl)}</text>`;
  }).join("");

  svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svgEl.innerHTML = `${gridSvg}${linesSvg}${legendSvg}`
    + `<text x="${W - padR}" y="13" fill="${muted}" font-size="8.8" text-anchor="end">${escapeXml(title)}</text>`
    + `<text x="${padL}" y="${H - 7}" fill="${muted}" font-size="8.8">${tMin.toFixed(1)} ms</text>`
    + `<text x="${W - padR}" y="${H - 7}" fill="${muted}" font-size="8.8" text-anchor="end">${tMax.toFixed(1)} ms</text>`
    + `<text x="${padL + plotW * 0.5}" y="${H - 7}" fill="${muted}" font-size="8.8" text-anchor="middle">시간 (ms)</text>`;
}

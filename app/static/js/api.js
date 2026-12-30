// WHT-HTO Studio v4.0 — REST + SSE + Upload + Cancel + Export API Client

export async function fetchModels() {
  const res = await fetch("/api/models");
  if (!res.ok) throw new Error(`모델 목록 조회 실패 (${res.status})`);
  return res.json();
}

export async function fetchPreview(modelId, nx, ny, nz, meshMode = "auto", nSub = 2) {
  const q = new URLSearchParams({
    nx: String(nx),
    ny: String(ny),
    nz: String(nz),
    mesh_mode: String(meshMode || "auto"),
    n_sub: String(nSub || 2),
  });
  const res = await fetch(`/api/preview/${encodeURIComponent(modelId)}?${q.toString()}`);
  if (!res.ok) throw new Error(`프리뷰 조회 실패 (${res.status})`);
  return res.json();
}

export async function fetchProfile(name, maxPoints = 250) {
  const q = new URLSearchParams({ max_points: String(maxPoints) });
  const res = await fetch(`/api/profile/${encodeURIComponent(name)}?${q.toString()}`);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `프로파일 조회 실패 (${res.status})`);
  return data;
}

export async function uploadProfileCsv(filename, contentText, inputUnits = "mm_N_s") {
  const res = await fetch("/api/profile/upload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename, content_text: contentText, input_units: inputUnits }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `CSV 업로드 실패 (${res.status})`);
  return data;
}

export async function uploadCadMesh(filename, contentB64, nx = 20, ny = 8, nz = 8, nSub = 2) {
  const res = await fetch("/api/cad/upload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename, content_b64: contentB64, nx, ny, nz, n_sub: nSub }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `CAD 업로드 실패 (${res.status})`);
  return data;
}

export async function startOptimizationJob(payload) {
  const res = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `최적화 작업 시작 실패 (${res.status})`);
  return data;
}

export async function cancelOptimizationJob(jobId) {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `취소 요청 실패 (${res.status})`);
  return data;
}

export async function fetchJobFrame(jobId, frameIdx) {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/frame/${frameIdx}`);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `프레임 로드 실패 (${res.status})`);
  return data;
}

export async function verifyJobWithKratos(jobId, opts = {}) {
  const q = new URLSearchParams({
    material_mode: String(opts.material_mode || "binary"),
    solid_threshold: String(opts.solid_threshold ?? 0.45),
    n_modes: String(opts.n_modes ?? 6),
    run_static: String(opts.run_static !== false),
  });
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/verify/kratos?${q.toString()}`, { method: "POST" });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `Kratos 검증 실패 (${res.status})`);
  return data;
}

export async function runMeshConvergence(payload) {
  const res = await fetch("/api/analysis/mesh-convergence", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `메쉬 수렴성 체크 실패 (${res.status})`);
  return data;
}

export async function runBucklingAnalysis(payload) {
  const res = await fetch("/api/analysis/buckling", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `선형 좌굴 해석 실패 (${res.status})`);
  return data;
}

export function getExportUrl(jobId, fmt) {
  return `/api/jobs/${encodeURIComponent(jobId)}/export/${encodeURIComponent(fmt)}`;
}

export async function fetchPortalSummary() {
  const res = await fetch("/api/portal/summary");
  if (!res.ok) throw new Error(`포털 요약 조회 실패 (${res.status})`);
  return res.json();
}

export async function runParametricSweep(payload) {
  const res = await fetch("/api/parametric/sweep", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `파라메트릭 추론 실패 (${res.status})`);
  return data;
}

export async function fetchTrackComparePreview(payload) {
  const res = await fetch("/api/track-compare/preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `Track 비교 미리보기 실패 (${res.status})`);
  return data;
}

export async function runTrackCompare(payload) {
  const res = await fetch("/api/track-compare/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `Track 비교 실행 실패 (${res.status})`);
  return data;
}

export async function fetchSolverRecommendations(payload) {
  const res = await fetch("/api/solver/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `추천 솔버 분석 실패 (${res.status})`);
  return data;
}

export async function fetchWizardRecommendation(payload) {
  const res = await fetch("/api/wizard/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `위저드 분석 실패 (${res.status})`);
  return data;
}

export async function fetchHealth() {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(`헬스 체크 실패 (${res.status})`);
  return res.json();
}

export async function fetchPortalReports() {
  const res = await fetch("/api/portal/reports");
  if (!res.ok) throw new Error(`리포트 목록 조회 실패 (${res.status})`);
  return res.json();
}

export async function runStandaloneAnalysis(payload) {
  const res = await fetch("/api/analysis/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `단독 구조해석 실패 (${res.status})`);
  return data;
}

export async function runAnalysisCompare(payload) {
  const res = await fetch("/api/analysis/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `해석 비교 실패 (${res.status})`);
  return data;
}

export function subscribeJobEvents(jobId, handlers) {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  es.addEventListener("progress", (ev) => {
    if (handlers.onProgress) handlers.onProgress(JSON.parse(ev.data));
  });
  es.addEventListener("done", (ev) => {
    es.close();
    if (handlers.onDone) handlers.onDone(JSON.parse(ev.data));
  });
  es.addEventListener("error_event", (ev) => {
    es.close();
    if (handlers.onError) handlers.onError(JSON.parse(ev.data));
  });
  es.onerror = () => {
    if (es.readyState === EventSource.CLOSED) return;
    es.close();
    if (handlers.onError) handlers.onError({ detail: "SSE 연결이 종료되었습니다." });
  };
  return es;
}

export function downloadText(filename, content, mime) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type: mime }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

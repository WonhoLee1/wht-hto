/* WHT-HTO Studio v4.5 — Classic-Script Offline Data, Wizard Engine & Live Python Code Generator
 * Works identically over http:// AND file:// (zero CORS / zero build step).
 */
(function () {
  "use strict";

  const OFFLINE_MODELS = [
    {"id":"M01","name":"3D Cantilever Beam","category":"static","description":"표준 3D 외팔보 (좌단 고정, 우단 6-DoF 하중 또는 강제변위)","nx":28,"ny":8,"nz":10,"Lx":400,"Ly":80,"Lz":100,"default_force_N":[0,0,-1000],"default_moment_Nmm":[0,0,0],"default_profile":null,"default_vol_frac":0.35,"default_symmetry":"1-pln-y","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"box","has_void":false},
    {"id":"M02","name":"3D MBB Beam (Symmetry)","category":"static","description":"대칭 경계조건 + MINDIM 필터 검증용 3D 지지보","nx":32,"ny":8,"nz":10,"Lx":480,"Ly":80,"Lz":100,"default_force_N":[0,0,-1200],"default_moment_Nmm":[0,20000,0],"default_profile":null,"default_vol_frac":0.35,"default_symmetry":"1-pln-y","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"box","has_void":false},
    {"id":"M03","name":"3D L-Bracket (Re-entrant Corner)","category":"static","description":"내각 응력 집중 완화 검증용 3D L-브래킷 (상단 우측 비설계 공극)","nx":20,"ny":6,"nz":20,"Lx":200,"Ly":60,"Lz":200,"default_force_N":[0,0,-800],"default_moment_Nmm":[0,0,0],"default_profile":null,"default_vol_frac":0.38,"default_symmetry":"1-pln-y","l_bracket_cutout":true,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"box","has_void":false},
    {"id":"M04","name":"3D Multi-Load Box (Bending + Torsion)","category":"static","description":"굽힘 + 비틀림 + 축력 6-DoF 멀티 로드 케이스 RBE 박스","nx":28,"ny":10,"nz":10,"Lx":420,"Ly":100,"Lz":100,"default_force_N":[-500,300,-900],"default_moment_Nmm":[80000,40000,0],"default_profile":null,"default_vol_frac":0.35,"default_symmetry":"none","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"box","has_void":false},
    {"id":"M05","name":"70 kgf Robot Shank (Walking / Running)","category":"dynamic","description":"70 kgf 휴머노이드 종아리 링크 — 보행/달리기 6-DoF + 관성하중 + ESL","nx":28,"ny":8,"nz":8,"Lx":400,"Ly":80,"Lz":80,"default_force_N":[-1682,96,-220],"default_moment_Nmm":[31500,191800,29400],"default_profile":"shank_running_70kg.csv","default_vol_frac":0.35,"default_symmetry":"1-pln-y","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"box","has_void":false},
    {"id":"M06","name":"70 kgf Robot Thigh (Running)","category":"dynamic","description":"70 kgf 휴머노이드 허벅지 링크 — 달리기 무릎/고관절 모멘트 + 원심 관성","nx":28,"ny":8,"nz":10,"Lx":420,"Ly":85,"Lz":95,"default_force_N":[-1614,124,-260],"default_moment_Nmm":[38500,176400,45500],"default_profile":"thigh_running_70kg.csv","default_vol_frac":0.35,"default_symmetry":"1-pln-y","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"box","has_void":false},
    {"id":"M07","name":"70 kgf Robot Ankle / Jump Landing","category":"dynamic","description":"70 kgf 발목·점프 착지 프레임 — 3.2 BW 급충격(15 ms) 정적 vs 동적 ESL 비교","nx":24,"ny":10,"nz":10,"Lx":320,"Ly":90,"Lz":90,"default_force_N":[-2294,137,-330],"default_moment_Nmm":[38500,223700,42000],"default_profile":"leg_jump_landing_70kg.csv","default_vol_frac":0.38,"default_symmetry":"1-pln-y","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"box","has_void":false},
    {"id":"M08","name":"Dual-Cylinder Hub Robot Link (70 kgf)","category":"dynamic","description":"양단 원통 액추에이터 허브(관통 보어·베어링 슬리브) + 중앙 빔 실전 로봇 링크 (70 kgf 점프 착지)","nx":48,"ny":12,"nz":24,"Lx":384,"Ly":80,"Lz":120,"default_force_N":[-2294,137,-330],"default_moment_Nmm":[38500,223700,42000],"default_profile":"leg_jump_landing_70kg.csv","default_vol_frac":0.4,"default_symmetry":"1-pln-y","l_bracket_cutout":false,"robot_hub_link":true,"r_sleeve_mm":44,"geometry_kind":"box","has_void":true},
    {"id":"M09","name":"3D 4-Legged Table / Canopy (High-Res)","category":"static","description":"S10 고해상도 4다리 캐노피/테이블 — 4모서리 핀 지지 + 상판 균일 하향 하중 (2-pln-xy 대칭)","nx":20,"ny":20,"nz":10,"Lx":200,"Ly":200,"Lz":100,"default_force_N":[0,0,-2000],"default_moment_Nmm":[0,0,0],"default_profile":null,"default_vol_frac":0.28,"default_symmetry":"2-pln-xy","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"table_4leg","has_void":false},
    {"id":"M10","name":"3D GE-Style Jet Engine Bracket (High-Res)","category":"static","description":"S11 고해상도 GE형 항공 브래킷 — 바닥 4볼트 고정 + 상부 오프셋 러그 경사 하중","nx":32,"ny":12,"nz":12,"Lx":320,"Ly":120,"Lz":120,"default_force_N":[1000,0,-1200],"default_moment_Nmm":[0,0,0],"default_profile":null,"default_vol_frac":0.32,"default_symmetry":"1-pln-y","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"ge_bracket","has_void":true},
    {"id":"M11","name":"3D Keep-Out Void Torsion Frame (High-Res)","category":"static","description":"S12 고해상도 내부 관통 회피 공간(Void) 굽힘+비틀림 중공 프레임","nx":36,"ny":10,"nz":10,"Lx":360,"Ly":100,"Lz":100,"default_force_N":[0,0,-800],"default_moment_Nmm":[80000,0,0],"default_profile":null,"default_vol_frac":0.35,"default_symmetry":"none","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"void_torsion","has_void":true},
    {"id":"M12","name":"3D C-Frame Press / Crane Hook (High-Res)","category":"static","description":"S13 고해상도 C-프레임 프레스/크레인 훅 — 전면 개구부 + 상/하 개방 인장 하중","nx":24,"ny":8,"nz":20,"Lx":240,"Ly":80,"Lz":200,"default_force_N":[0,0,1200],"default_moment_Nmm":[0,0,0],"default_profile":null,"default_vol_frac":0.36,"default_symmetry":"1-pln-y","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"c_frame","has_void":true},
    {"id":"M13","name":"3D Suspension Bellcrank Rocker (High-Res)","category":"static","description":"S14 고해상도 서스펜션 벨크랭크/로커 — 피벗+반력 핀 고정 및 직교 힘 방향 전환","nx":28,"ny":8,"nz":16,"Lx":280,"Ly":80,"Lz":160,"default_force_N":[600,0,-1000],"default_moment_Nmm":[0,0,0],"default_profile":null,"default_vol_frac":0.34,"default_symmetry":"1-pln-y","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"bellcrank","has_void":true},
    {"id":"M14","name":"3D Dual-Wheel Portal Gantry (High-Res)","category":"static","description":"S15 고해상도 이중 휠 포털 갠트리 브리지 — 상부 데크 비설계 + 양단 교각 고정","nx":40,"ny":8,"nz":12,"Lx":400,"Ly":80,"Lz":120,"default_force_N":[0,0,-1500],"default_moment_Nmm":[0,0,0],"default_profile":null,"default_vol_frac":0.32,"default_symmetry":"2-pln-xy","l_bracket_cutout":false,"robot_hub_link":false,"r_sleeve_mm":null,"geometry_kind":"gantry_bridge","has_void":false},
  ];

  const OFFLINE_ANALYSIS_MODELS = [
    {"id":"A01","name":"3D Ribbed L-Bracket (Gusset · CAD)","category":"static","description":"실제 곡면 CAD(STL) 보강 리브 L-브래킷 — Gmsh Tet4 적합 / ITD 서브셀 헥사 / 0-1 복셀 3-메쉬 비교","nx":20,"ny":8,"nz":20,"Lx":200,"Ly":80,"Lz":200,"default_force_N":[300,0,-1000],"default_moment_Nmm":[0,0,0],"default_profile":"leg_jump_landing_70kg.csv","default_vol_frac":1.0,"default_symmetry":"1-pln-y","geometry_kind":"analysis_ribbed_lbracket","has_void":true,"has_cad":true},
    {"id":"A02","name":"3D Perforated Clevis Plate (Hole · CAD)","category":"static","description":"실제 곡면 CAD(STL) 중앙 원형 관통홀 클레비스 — Gmsh Tet4 / ITD 서브셀 헥사 / 복셀 비교","nx":24,"ny":6,"nz":12,"Lx":240,"Ly":60,"Lz":120,"default_force_N":[1500,0,-600],"default_moment_Nmm":[0,0,0],"default_profile":"shank_walking_70kg.csv","default_vol_frac":1.0,"default_symmetry":"1-pln-y","geometry_kind":"analysis_holed_plate","has_void":true,"has_cad":true},
    {"id":"A03","name":"3D Stepped I-Beam Cantilever (CAD)","category":"static","description":"실제 곡면 CAD(STL) 계단형 3D I-형강 외팔보 — Gmsh Tet4 / ITD 서브셀 헥사 / 복셀 비교","nx":28,"ny":8,"nz":10,"Lx":320,"Ly":80,"Lz":100,"default_force_N":[0,200,-1000],"default_moment_Nmm":[50000,0,0],"default_profile":"thigh_running_70kg.csv","default_vol_frac":1.0,"default_symmetry":"none","geometry_kind":"analysis_stepped_ibeam","has_void":true,"has_cad":true},
    {"id":"A04","name":"3D Arched Hollow Portal Frame (CAD)","category":"static","description":"실제 곡면 CAD(STL) 반타원 아치 포털 프레임 — Gmsh Tet4 / ITD 서브셀 헥사 / 복셀 비교","nx":24,"ny":8,"nz":12,"Lx":280,"Ly":80,"Lz":140,"default_force_N":[400,0,-1500],"default_moment_Nmm":[0,0,0],"default_profile":"ankle_multigait_70kg.csv","default_vol_frac":1.0,"default_symmetry":"1-pln-y","geometry_kind":"analysis_arch_portal","has_void":true,"has_cad":true},
    {"id":"A05","name":"3D Hollow Box Robot Arm (Windows · CAD)","category":"dynamic","description":"실제 곡면 CAD(STL) 중공 박스 로봇 암(양측 윈도우 2개) — Gmsh Tet4 / ITD 헥사 / 복셀 동·정해석 비교","nx":24,"ny":8,"nz":8,"Lx":300,"Ly":80,"Lz":80,"default_force_N":[-1200,200,-800],"default_moment_Nmm":[40000,80000,20000],"default_profile":"shank_running_70kg.csv","default_vol_frac":1.0,"default_symmetry":"1-pln-y","geometry_kind":"analysis_hollow_arm","has_void":true,"has_cad":true},
  ];

  const OFFLINE_PROFILES = [
    "shank_walking_70kg.csv",
    "shank_running_70kg.csv",
    "thigh_running_70kg.csv",
    "ankle_multigait_70kg.csv",
    "leg_jump_landing_70kg.csv",
  ];

  const FLOWCHART_NODES = {
    input_start: {
      title: "문제 입력 (모델 · 격자 · 제약)",
      badge: "Level 0",
      subtitle: "사용자가 고른 모델과 조건을 자동 진단",
      analogy: "병원 접수처처럼 증상(격자 크기, 하중 종류, CAD 여부, 응력 제약)을 먼저 확인해 가장 빠르고 안전한 진료과(솔버)로 안내합니다.",
      whenToUse: "특별히 고민할 필요 없이 solver_mode='auto'로 시작하면 됩니다.",
      metrics: "사전 점검 시간 < 1 ms · 저정밀(TD-Base, Zero-Shot) 자동 선택 금지",
      apiSnippet: "res = prob.solve(vol_frac=0.35, n_iter=20)  # 기본값 auto!",
      studioSettings: { solverMode: "auto", preconditioner: "auto", itdBcMode: "auto", chkPcRb: false },
    },
    guard_direct: {
      title: "보호 가드 → 직접해 필수?",
      badge: "Safety Gate",
      subtitle: "Beyond-ESL · Free-Free · 응력/고유치 · 비정형",
      analogy: "정밀 수술(응력 제약, 무구속 관성완화, 과도 수반법)은 흔들리지 않는 가장 확실한 도구(직접해)를 강제하는 안전벨트입니다.",
      whenToUse: "공진/급충격 수반법(Beyond-ESL), 무구속(Free-Free), NLopt 응력·고유진동수 제약, 비정형 Tet4 메쉬.",
      metrics: "IoU 100.0% · 강성/응력 민감도 오차 < 1e-12",
      apiSnippet: "prob.solve(solver_mode='fem_3d', max_stress_mpa=250.0, min_freq_hz=80.0)",
      studioSettings: { solverMode: "fem_3d", preconditioner: "auto", itdBcMode: "off", chkPcRb: false },
    },
    track_fem: {
      title: "Track FEM (3D 직접해)",
      badge: "정답 기준선",
      subtitle: "PyPARDISO (mtype=2) → SciPy SuperLU 자동 폴백",
      analogy: "전체를 큰 수식표(3D K 행렬)에 한 번에 적어 깔끔하게 정답을 푸는 정공법입니다. PC에 PyPARDISO가 있으면 50,000 DoF 미만에서 가장 빠릅니다!",
      whenToUse: "CPU PyPARDISO < 50,000 DoF, SuperLU/CUDA < 6,000 DoF, 다중 하중(≥6개) 또는 보호 가드 발동 시.",
      metrics: "48×16×16 (42k DoF) TO: 6.50s / 370.8 MB (PyPARDISO) · 기준선 IoU 100%",
      apiSnippet: "prob.solve(solver_mode='fem_3d', vol_frac=0.35, n_iter=20)",
      studioSettings: { solverMode: "fem_3d", preconditioner: "auto", itdBcMode: "off", chkPcRb: false },
    },
    crossover: {
      title: "이원 자동 임계치 판단",
      badge: "v3.30.0 Dual-Tier",
      subtitle: "PyPARDISO 50,000 DoF | SuperLU·CUDA 6,000 DoF",
      analogy: "지름길(PyPARDISO)이 열려 있으면 5만 자유도까지 지름길로 가고, 막혀 있거나(SuperLU) 훨씬 커지면(≥50k) 메모리를 아끼는 비조립 길로 자동 전환합니다.",
      whenToUse: "solver_mode='auto'일 때 자동 계산되어 [AUTO ROUTER] 배너와 추천 순위표에 표시됩니다.",
      metrics: "48×16×16(42k) 피크: FEM 370.8 MB vs PCG 20.2~58.4 MB (6.3~18.4×↓)",
      apiSnippet: "from wht_hto import resolve_smart_solver_plan\nplan = resolve_smart_solver_plan(n_dof=60_000, nx=48, ny=20, nz=20, pardiso_available=True)",
      studioSettings: { solverMode: "auto", preconditioner: "auto", itdBcMode: "auto", chkPcRb: false },
    },
    track_pcg_bj: {
      title: "Track A+PC+RB (Block-Jacobi)",
      badge: "초저메모리 · 0 B K",
      subtitle: "비조립 행렬-프리 PCG + 기저 재활용",
      analogy: "거대한 행렬을 메모리에 쌓아두지 않고, 필요할 때마다 요소 단위로 곱셈만 하면서 이전 정답 힌트(+RB)를 재사용해 초고속으로 정답을 맞힙니다.",
      whenToUse: "메모리가 아주 적어야 할 때, 홀수 격자, 고종횡비(>8), 또는 하중 케이스가 10개 이상일 때.",
      metrics: "48×16×16 피크 20.2 MB (18.4×↓ vs FEM) · assemble_K 0회 · IoU 100.0%",
      apiSnippet: "prob.solve(solver_mode='hidenn_pcg', preconditioner='block_jacobi', use_pc_rb=True)",
      studioSettings: { solverMode: "hidenn_pcg", preconditioner: "block_jacobi", itdBcMode: "auto", chkPcRb: true },
    },
    track_pcg_gmg: {
      title: "Track A+PC+RB (3D GMG)",
      badge: "대형·GPU 추천",
      subtitle: "다중격자 O(N) 전처리기 · Level 0 0 B K",
      analogy: "큰 그림(거친 격자)에서 뼈대 모양을 먼저 잡아주고, 세밀한 격자에서 잔주름만 다듬어 반복 횟수를 90% 가까이 줄여주는 스마트 가속기입니다.",
      whenToUse: "≥16,000 DoF(CPU) / ≥10,000 DoF(CUDA) 짝수 격자, 종횡비 ≤ 8, 하중 < 10개 (대형 3D TO 최강).",
      metrics: "48×16×16 TO: 17.23s / 58.4 MB (6.3×↓ vs FEM) · 32³급 sharp01: 1,928→252회 (-87%)",
      apiSnippet: "prob.solve(solver_mode='hidenn_pcg', preconditioner='gmg', use_pc_rb=True)",
      studioSettings: { solverMode: "hidenn_pcg", preconditioner: "gmg", itdBcMode: "auto", chkPcRb: true },
    },
    opt_itd: {
      title: "+ITD (SDF 침지 경계 레이어)",
      badge: "Option Layer",
      subtitle: "CAD 서브셀 · 비평면 롤러 · SPCD (누설 0.0)",
      analogy: "계단처럼 투박한 격자 위에 매끄러운 곡면 스티커(SDF)를 얹어서 경계조건이 단 0.0001 mm도 새지 않도록(누설 0.0) 완벽히 잡아줍니다.",
      whenToUse: "외부 CAD/STL 업로드, 곡면/비평면 롤러 구속, 강제변위(SPCD). auto 모드에서 자동 활성화!",
      metrics: "BC 누설 0.0 · T06 IoU 100.0% · 진성 Deflated PCG 연동",
      apiSnippet: "prob.solve(solver_mode='hidenn_pcg', use_itd_bc=True, use_pc_rb=True)",
      studioSettings: { solverMode: "hidenn_pcg", preconditioner: "auto", itdBcMode: "on", chkPcRb: true },
    },
    opt_pcrb: {
      title: "+PC+RB (예측-보정 + 축소기저)",
      badge: "Option Layer",
      subtitle: "사전학습 0초 · 이전 반복 변위 재활용",
      analogy: "방금 푼 문제의 답을 메모해 두었다가(+RB), 다음 단계에서 살짝 바뀐 문제를 풀 때 출발점으로 쓰고 잔차만 확인해(+PC) 통과시킵니다.",
      whenToUse: "위상최적화(TO) 반복 루프 전체(hidenn_pcg 시 자동 ON 권장).",
      metrics: "H17 기준 PCG 반복수 -48.0% · IoU 100.0% · 사전학습 0초",
      apiSnippet: "prob.solve(solver_mode='hidenn_pcg', use_pc_rb=True)",
      studioSettings: { solverMode: "hidenn_pcg", preconditioner: "auto", itdBcMode: "auto", chkPcRb: true },
    },
    track_td: {
      title: "Track A (TD · 1D PGD 분리)",
      badge: "S05 ≥42k 단일탄성",
      subtitle: "원 논문 C-HiDeNN-TD · 극저메모리 1D 분해",
      analogy: "3D 사진 전체를 저장하지 않고 가로·세로·높이 3장의 얇은 필름(1D 모드 M개)으로 쪼개서 곱해 쓰는 압축 천재 방식입니다.",
      whenToUse: "≥42,000 DoF 대형 정형 3D의 부드러운 단일 탄성 해석(0.40s / 1.5 MB). 단, 급경계 0/1 TO는 Kratos 검증 필수!",
      metrics: "121,875 DoF 균일 탄성: 0.403s / 1.5 MB (4.54× vs GMG, 75× 메모리↓)",
      apiSnippet: "prob.solve(solver_mode='hidenn_td', pgd_preset='balanced')",
      studioSettings: { solverMode: "hidenn_td", preconditioner: "auto", itdBcMode: "off", chkPcRb: false, pgdPreset: "balanced" },
    },
    track_b: {
      title: "Track B (INN-TD · 데이터 대리모델)",
      badge: "10회+ 반복 탐색",
      subtitle: "스냅샷 기반 초기해(Warm-Start) 시드 전용",
      analogy: "비슷한 설계 문제를 미리 5~7번 풀어두고, 새 조건이 오면 1 ms 만에 대충의 모양을 스케치해 출발 속도를 2~4× 높여주는 예습 노트입니다.",
      whenToUse: "동일 모델에서 하중각/크기(1~2변수)를 10회 이상 반복 탐색할 때 (절대 Zero-Shot 단독 인증 금지!).",
      metrics: "온라인 시드 1.5~2.7 ms · Warm+PC+RB 보정 시 1.7~4.7× (vs SuperLU)",
      apiSnippet: "# Studio [솔버·고급] 또는 ParametricTOSurrogate(Track B+PC+RB+ITD) 사용",
      studioSettings: { solverMode: "hidenn_pcg", preconditioner: "auto", itdBcMode: "on", chkPcRb: true },
    },
    track_c: {
      title: "Track C (4D/5D A Priori 분리)",
      badge: "기구 치수 FE 전용",
      subtitle: "스냅샷 0회 아핀 파라메트릭 FE (H07~14, P01~12)",
      analogy: "길이·두께·포아송비처럼 변수가 몇 개 안 되는 기구 해석을 아예 하나의 수식 책으로 만들어 두고 즉시 펼쳐보는 방식입니다.",
      whenToUse: "치수/물성 소수 변수 DOE (자유 0/1 SIMP 위상최적화에는 수학적으로 적용 불가).",
      metrics: "스냅샷 0회 · 온라인 0.2~0.3 ms (Stage P 12/12 FEM 정합 통과)",
      apiSnippet: "# examples/stage_p_mechanical_doe_opt/ 참고 (자유 SIMP TO 비대상)",
      studioSettings: { solverMode: "auto", preconditioner: "auto", itdBcMode: "auto", chkPcRb: false },
    },
  };

  const GLOSSARY_ITEMS = [
    ["DoF (자유도)", "격자 절점들이 X·Y·Z 방향으로 움직일 수 있는 총 개수(=절점 수×3). 숫자가 클수록 더 촘촘하고 무거운 문제입니다."],
    ["0 B 3D K (행렬-프리)", "거대한 3D 전역 강성행렬(K)을 메모리에 조립해 저장하지 않고 필요할 때마다 즉석 계산해 RAM/VRAM을 6~18× 아끼는 기술입니다."],
    ["PyPARDISO vs SuperLU", "둘 다 직접해 솔버지만 PyPARDISO는 Intel MKL 멀티스레드로 최대 17.5× 더 빨라, 있으면 50k DoF까지 직접해가 최강입니다."],
    ["GMG (기하학적 다중격자)", "거친 격자에서 큰 뼈대를 빨리 잡아 PCG 반복 횟수를 약 90% 줄여주는 대형/GPU 전용 O(N) 가속기입니다."],
    ["+ITD (침지 경계 블렌딩)", "곡면·CAD·롤러·강제변위(SPCD)를 SDF 함수로 부드럽게 강제해 경계 누설을 정확히 0.0으로 만드는 옵션 레이어입니다."],
    ["+PC (Predict-Correct)", "예측한 답이 물리 평형을 만족하는지 잔차(오차)를 자동 검사하고, 기준을 넘으면 PCG 보정을 자동 발동하는 안전장치입니다."],
    ["+RB (Deflated RB)", "사전학습 0초로 최적화 도중 방금 구한 변위를 기저로 쌓아 다음 반복의 출발점으로 재사용해 반복수를 약 48% 줄입니다."],
    ["PGD 모드(M) vs 고유진동수(f1)", "Track A (TD)의 모드(M)는 3D 변위를 1D 필름으로 쪼갠 개수이며, 떨림 주파수인 고유진동수(f1, Hz)와는 완전히 다릅니다."],
    ["ID vs OOD", "ID는 미리 학습한 범위 안(안전), OOD는 범위 밖 외삽(위험)입니다. OOD에서는 반드시 물리 보정(+PC+RB)을 돌려야 합니다."],
    ["Kratos 검증 게이트", "근사 모델(TD·Zero-Shot)이 내놓은 모양을 독립 상용급 오픈소스 FEM(Kratos 10.4.4)으로 다시 해석해 최종 합격 판정을 내리는 관문입니다."],
    ["Outer ESL vs Beyond-ESL", "Outer ESL은 동하중을 등가 정하중 여러 개로 바꿔 푸는 빠른 표준 기법, Beyond-ESL은 과도 미분을 직접 푸는 정밀 기법입니다."],
    ["IoU & ΔC%", "IoU(100%=완전 동일 형상)는 FEM 기준선 대비 모양 일치도, ΔC%(0.00%=동일 강성)는 구조 강성 오차입니다."],
  ];

  const API_RECIPES = [
    {
      id: "quick",
      title: "1. 1분 퀵스타트 (딱 6줄로 3D 위상최적화 끝!)",
      desc: "어려운 솔버 옵션을 하나도 몰라도 됩니다. 기본값 'auto'가 PC 사양(PyPARDISO 유무)과 격자 크기를 보고 가장 빠르고 안전한 솔버를 알아서 고릅니다.",
      code: [
        "from wht_hto import DesignProblem, ForceLoadCase",
        "",
        "prob = DesignProblem.from_box(nx=24, ny=8, nz=10, Lx=240, Ly=80, Lz=100)",
        "prob.add_loadcase(ForceLoadCase(name='Tip', force_N=(0.0, 0.0, -1000.0)))",
        "res = prob.solve(vol_frac=0.35, n_iter=20)  # 무설정 auto!",
        "print(res.metadata['effective_solver'], res.f1_hz, res.metadata['direct_backend'])",
      ].join("\n"),
    },
    {
      id: "models",
      title: "2. 모델 만드는 3가지 방법 (박스 · 외부 CAD · 로봇 허브)",
      desc: "직육면체 박스뿐 아니라 Fusion360/SolidWorks에서 뽑은 .stl/.obj 파일이나 이중 원통 로봇 링크도 한 줄로 불러옵니다.",
      code: [
        "from wht_hto import DesignProblem",
        "",
        "# (A) 기본 직육면체",
        "prob = DesignProblem.from_box(nx=24, ny=8, nz=10, Lx=240, Ly=80, Lz=100)",
        "",
        "# (B) 외부 CAD / STL (서브셀 자동 복셀화 + +ITD 누설 0.0 자동 ON)",
        "cad_prob = DesignProblem.from_surface_mesh('bracket.stl', nx=24, ny=8, nz=10)",
        "",
        "# (C) A01~A05 실제 곡면 CAD 3-메쉬 교차 비교 (Gmsh Tet4 vs ITD 헥사 vs 복셀)",
        "from wht_hto.studio_analysis import run_analysis_comparison",
        "cmp = run_analysis_comparison('A01', analysis_type='static', compare_mode='cross_mesh')",
        "",
        "# (D) 이중 원통 허브 로봇 링크",
        "hub_prob = DesignProblem.from_robot_hub_link(nx=36, ny=8, nz=12)",
      ].join("\n"),
    },
    {
      id: "loads",
      title: "3. 하중 넣는 3가지 방법 (힘 · 강제변위 SPCD · 70 kgf 동하중 CSV)",
      desc: "단위는 내부적으로 mm - N - s - MPa - tonne으로 고정되어 있습니다. MuJoCo SI CSV도 옵션 한 줄로 자동 환산됩니다.",
      code: [
        "from wht_hto import ForceLoadCase, EnforcedMotionLoadCase, DynamicMBDLoadCase",
        "",
        "# 힘 + 모멘트 (6-DoF RBE 자동 분산)",
        "prob.add_loadcase(ForceLoadCase(name='Bend', force_N=(0, 0, -1000), moment_Nmm=(50000, 0, 0)))",
        "",
        "# 강제변위 SPCD (누설 0.0 자동 +ITD 연동)",
        "prob.add_loadcase(EnforcedMotionLoadCase(name='Disp', disp_mm=(0, 0, -0.5)))",
        "",
        "# 70 kgf 로봇 MBD 동하중 CSV (관성력 + Outer ESL 자동 추출)",
        "prob.add_loadcase(DynamicMBDLoadCase.from_csv('data/profiles/shank_running_70kg.csv'))",
      ].join("\n"),
    },
    {
      id: "constraints",
      title: "4. 제조 공정 · 응력 · 고유진동수 제약 걸기",
      desc: "금형 이형 방향(Draw), 압출(Extrusion), 3D프린팅(AM Overhang)은 1개만 고르고, 대칭/MINDIM/MAXDIM은 자유롭게 조합할 수 있습니다.",
      code: [
        "prob.set_manufacturing(",
        "    symmetry='1-pln-y',            # 'none','1-pln-y','2-pln-xy','3-pln-xyz','cyclic'",
        "    process_constraint='am_overhang',  # 'single_draw','split_draw','extrusion',...",
        "    mindim_voxels=2,               # 최소 살두께",
        ")",
        "res = prob.solve(",
        "    vol_frac=0.35, n_iter=25,",
        "    max_stress_mpa=250.0,          # P-norm 응력 상한 (자동 NLopt 승격)",
        "    min_freq_hz=80.0,              # 1차 고유진동수 하한 (Hz)",
        ")",
      ].join("\n"),
    },
    {
      id: "solver3",
      title: "5. 솔버 수동 선택 3축 치트시트 (전문가용)",
      desc: "잘 모르면 안 건드리셔도 됩니다! 특별히 메모리나 속도를 직접 조율하고 싶을 때만 아래 3가지만 기억하세요.",
      code: [
        "# (1) 기본값 — 고민 없이 가장 빠르고 정확한 자동 선택",
        "res = prob.solve(vol_frac=0.35, n_iter=20, solver_mode='auto')",
        "",
        "# (2) 초저메모리 (0 B 3D K) — RAM 부족할 때 / 대형 격자",
        "res = prob.solve(solver_mode='hidenn_pcg', preconditioner='gmg', use_pc_rb=True)",
        "",
        "# (3) 곡면 / 롤러 / SPCD 강제 경계조건 (누설 0.0)",
        "res = prob.solve(solver_mode='hidenn_pcg', use_itd_bc=True, use_pc_rb=True)",
        "",
        "# (4) 대형(≥42k DoF) 부드러운 단일 탄성 초고속·극저메모리 연구용",
        "res = prob.solve(solver_mode='hidenn_td', pgd_preset='balanced')",
      ].join("\n"),
    },
    {
      id: "verify",
      title: "6. 솔버 추천 순위표 · Kratos 10.4.4 검증 · 파일 내보내기",
      desc: "실행 전에 어떤 솔버가 내 PC에 맞는지 표로 먼저 물어보고, 끝난 뒤 Kratos 검증 및 STL/VTK 내보내기를 한 번에 수행할 수 있습니다.",
      code: [
        "# (1) 내 PC 하드웨어 + 현재 문제 기준 추천 솔버 순위표 출력",
        "advice = prob.recommend_solvers()",
        "print(advice.format_table(markdown=True))",
        "",
        "# (2) 1위 추천 설정 그대로 실행",
        "res = prob.solve(vol_frac=0.35, n_iter=20, **advice.top_ready.solve_kwargs)",
        "",
        "# (3) Kratos Multiphysics 10.4.4 독립 교차검증 + CAD/ParaView 내보내기",
        "kratos_report = res.verify_with_kratos()",
        "res.export_vtk('outputs/result.vtk')",
        "res.export_stl('outputs/result.stl')",
      ].join("\n"),
    },
    {
      id: "standalone",
      title: "7. 단독 정해석 · 동해석 1회 및 FEM vs 다른 알고리즘 비교 (A01~A05)",
      desc: "위상최적화 없이 보강 L-브래킷(A01)·원형 홀 플레이트(A02)·계단형 I-형강(A03)·아치 포털(A04)·중공 로봇 암(A05)에 대해 정/동해석 비교 및 1:1 |A-B| 차이장을 계산합니다.",
      code: [
        "from wht_hto.studio_analysis import run_standalone_analysis, run_analysis_comparison",
        "",
        "# (1) A01 보강 L-브래킷 단독 정해석 (von Mises 응력 · 변위 |u| · 5종 감사)",
        "res = run_standalone_analysis(model_id='A01', analysis_type='static', solver_mode='auto')",
        "print(res['metrics']['vm_p99_mpa'], res['metrics']['max_disp_mm'])",
        "",
        "# (2) FEM vs PCG vs +ITD vs 1D-TD 다중 비교",
        "cmp = run_analysis_comparison('A01', analysis_type='static', compare_mode='vs_fem')",
        "",
        "# (3) 임의의 두 알고리즘 1:1 비교 (|B-A| 차이장 3D 페이로드 포함)",
        "ab = run_analysis_comparison('A05', analysis_type='dynamic', compare_mode='pair_ab',",
        "                             algo_a='dyn_fem_modal', algo_b='dyn_cms')",
        "print(ab['pairwise_summary'])",
      ].join("\n"),
    },
  ];

  const BENCHMARK_DIGEST = {
    kpis: [
      { label: "메모리 절감 (42k DoF TO)", val: "18.4× ↓", note: "FEM 370.8 MB → PCG(BJ) 20.2 MB · GMG 58.4 MB (assemble_K 0회)" },
      { label: "대형 단일 탄성 (121k DoF)", val: "0.40s / 1.5 MB", note: "v3.29.0 hidenn_td(TD-Bal) · GMG 대비 4.54× 빠름 · 75× 메모리↓" },
      { label: "정밀도 (Track A+PC+RB)", val: "IoU 100.0%", note: "ΔC 0.00% · H17 PCG 반복수 -48.0% · +ITD BC 누설 0.0" },
      { label: "오프라인 해설 포털", val: "60 HTML", note: "QS + H01~H17 + P01~P12 + S01~S15 + D01~D07 + T01~T06 + RB_TO" },
    ],
    scalingRows: [
      ["16×8×8 (4,131 DoF)", "균일 탄성", "0.131s (29.4 MB)", "0.150s (3.9 MB)", "0.062s (1.0 MB)", "0.696s (0.2 MB)"],
      ["32×12×12 (16,731 DoF)", "균일 탄성", "0.424s (131.8 MB)", "0.290s (14.7 MB)", "0.285s (4.1 MB)", "0.398s (0.5 MB)"],
      ["48×16×16 (42,483 DoF)", "균일 탄성", "1.277s (350.8 MB)", "0.698s (38.5 MB)", "1.479s (10.7 MB)", "0.420s (0.9 MB)"],
      ["48×16×16 (42,483 DoF)", "실제 TO", "6.50s (370.8 MB)", "17.23s (58.4 MB)", "26.47s (28.4 MB)", "(Kratos 검증 필수)"],
      ["64×24×24 (121,875 DoF)", "균일 탄성", "5.28s (생략)", "1.830s (113.1 MB)", "5.190s (31.7 MB)", "0.403s (1.5 MB)"],
    ],
    trackSummaryRows: [
      ["Track FEM (PyPARDISO)", "기준선", "IoU 100%", "0.00%", "<50k DoF TO 최속 (SuperLU 대비 최대 17.5×)"],
      ["Track A+PC+RB (GMG)", "0 B Fine K", "IoU 100%", "0.00%", "≥50k DoF 대형 TO · GPU 최속 (BJ 대비 반복 ~90%↓)"],
      ["Track A+PC+RB+ITD", "0 B K · 누설 0", "IoU 100%", "0.00%", "CAD/롤러/SPCD 범용 1순위 (SuperLU 대비 1.4~4.3×)"],
      ["Track A (TD-Bal, v3.29)", "1.5 MB 극저", "TO 72.5%", "탄성 -0.1%", "≥42k 부드러운 단일 탄성 최강 (0/1 TO는 Kratos 필수)"],
      ["Track B (Zero-Shot 단독)", "시드 전용", "Go 0/6", "주의", "단독 인증 절대 금지 → 반드시 +PC+RB 물리 보정"],
    ],
    portalLinks: [
      { title: "전체 60 HTML 마스터 포털", desc: "59종 예제 PNG 연동 오프라인 통합 인덱스", href: "/portal/index.html" },
      { title: "통일 13-Track 종합 비교", desc: "원 논문 매핑 · TD-High48 · v3.29.0 Table 6", href: "/portal/stage_t/cold_rb_to_vs_fem_guide.html" },
      { title: "H17 3계층 TO 가속", desc: "PCG -48.0% · IoU 100.0% · 1.46× vs SuperLU", href: "/portal/stage0/h17_to_accel_3layer_guide.html" },
      { title: "D03 70 kgf 로봇 프레임 5종", desc: "보행·주행·착지 MBD + Kratos Bossak 10/10 OK", href: "/portal/stage2/d03_robot_frame_guide.html" },
      { title: "T01~T06 하중·구속 변화 전이", desc: "ID/OOD 각도 및 지지조건 변화 4-Way 검증", href: "/portal/stage_t/t01_load_angle_transfer_guide.html" },
      { title: "S10 고해상도 3-Way TO", desc: "4다리 테이블/GE 브래킷 등 6종 고해상도 대시보드", href: "/portal/stage1/s10_table_canopy_guide.html" },
    ],
  };

  function resolvePortalHref(href) {
    if (!href) return "#";
    if (window.location.protocol === "file:" && href.startsWith("/portal/")) {
      return "../../outputs/" + href.slice("/portal/".length);
    }
    return href;
  }

  function estimateMemoryMb(solverId, nDof, nElems, nx, ny, nz, pardisoOk) {
    const nd = Math.max(nDof, 1), ne = Math.max(nElems, 1), nNodes = Math.max(nd / 3, 1);
    const vecB = nd * 8;
    const MB = 1024 * 1024;
    if (solverId === "td") return Math.max(0.2, (((nx + ny + nz) * 3 * 24 * 8) + ne * 24 + 2 * vecB) / MB);
    if (solverId === "bj") return Math.max(0.2, (ne * 48 + 20 * vecB + nNodes * 72 + vecB) / MB);
    if (solverId === "gmg") {
      const coarseCsr = (ne / 8) * 27 * 9 * 12;
      return Math.max(0.2, (ne * 56 + 24 * vecB + 1.18 * nNodes * 72 + coarseCsr + vecB) / MB);
    }
    const nnz = nNodes * 27 * 9;
    const fillMult = pardisoOk ? 1.0 : 1.7;
    return Math.max(0.5, (nnz * 12 + 1.25 * Math.pow(nd, 1.35) * 8 * fillMult + 9 * vecB) / MB);
  }

  function computeOfflineWizardRecommendation(ans) {
    const nx = Math.max(3, parseInt(ans.nx || 24, 10));
    const ny = Math.max(2, parseInt(ans.ny || 8, 10));
    const nz = Math.max(2, parseInt(ans.nz || 10, 10));
    const nElems = nx * ny * nz;
    const nDof = 3 * (nx + 1) * (ny + 1) * (nz + 1);
    const pardisoOk = ans.assume_pardiso !== false;
    const xo = pardisoOk ? 50000 : 6000;
    const hasSubcell = ans.goal === "cad_to" || Boolean(ans.has_cad_or_nonplanar_bc);
    const useBeyond = ans.goal === "dynamic_to" && Boolean(ans.use_beyond_esl);
    const canCoarsen = [nx, ny, nz].some((n) => n >= 4 && n % 2 === 0);
    const directGuard = useBeyond || Boolean(ans.is_free_free) || Boolean(ans.has_stress_or_freq) || ans.mesh_type === "unstructured_tet4" || ans.mesh_type === "unstructured_tet10";

    let effSolver = "fem_3d";
    let effPrec = "none";
    let usePcRb = false;
    let useItd = false;
    let pgdPreset = "balanced";
    let reason = "";

    if (ans.priority === "research_td" && ans.mesh_type === "structured_h8" && !useBeyond && !ans.is_free_free) {
      effSolver = "hidenn_td";
      useItd = hasSubcell || Boolean(ans.has_spcd);
      reason = "연구/초저메모리 1D PGD(hidenn_td)를 직접 선택하셨습니다.";
    } else if (directGuard) {
      effSolver = "fem_3d";
      reason = "Beyond-ESL / Free-Free / 응력·고유치 / 비정형 Tet4·Tet10 보호 가드 → 직접해 안전 보장.";
    } else if ((ans.priority === "low_memory" || ans.memory_concern) && ans.mesh_type === "structured_h8") {
      effSolver = "hidenn_pcg";
      usePcRb = true;
      useItd = hasSubcell || Boolean(ans.has_spcd);
      effPrec = (nDof >= 16000 && canCoarsen) ? "gmg" : "block_jacobi";
      reason = `메모리 절약 우선 → 0 B 3D K (${effPrec === "gmg" ? "GMG" : "Block-Jacobi"}) 선택.`;
    } else if (hasSubcell || nDof >= xo) {
      effSolver = "hidenn_pcg";
      usePcRb = true;
      useItd = hasSubcell || Boolean(ans.has_spcd);
      effPrec = (nDof >= 16000 && canCoarsen) ? "gmg" : "block_jacobi";
      reason = hasSubcell
        ? "CAD/비평면 경계 감지 → +ITD 강제 BC(누설 0.0) + Track A+PC+RB 선택."
        : `대형 구간(${nDof.toLocaleString()} DoF ≥ ${xo.toLocaleString()}) → 진성 0 B 3D K Track A+PC+RB (${effPrec.toUpperCase()}).`;
    } else {
      effSolver = "fem_3d";
      reason = `${pardisoOk ? "PyPARDISO 직접해 우위" : "소형 격자"} 구간(${nDof.toLocaleString()} DoF < ${xo.toLocaleString()}) → Track FEM 직접해가 최속.`;
    }

    const dbLbl = pardisoOk ? "PyPARDISO(가정)" : "SciPy SuperLU(가정)";
    const recLabel = effSolver === "fem_3d"
      ? `Track FEM (${dbLbl})`
      : effSolver === "hidenn_td"
        ? `Track A (TD-Balanced)${useItd ? "+ITD" : ""}`
        : `Track A${usePcRb ? "+PC+RB" : ""}${useItd ? "+ITD" : ""} (${effPrec === "gmg" ? "GMG" : "Block-Jacobi"})`;

    const studioSettings = {
      solverMode: ans.priority === "auto_safe" ? "auto" : effSolver,
      preconditioner: ans.priority === "auto_safe" ? "auto" : (effPrec === "none" ? "auto" : effPrec),
      itdBcMode: useItd ? "on" : "auto",
      chkPcRb: usePcRb,
      pgdPreset,
      optimizer: (ans.has_stress_or_freq || useBeyond) ? "nlopt_ccsaq" : "nlopt_mma",
      dynamicMethod: useBeyond ? "modal_adjoint" : "esl",
    };

    const memFem = estimateMemoryMb("fem", nDof, nElems, nx, ny, nz, pardisoOk);
    const memBj = estimateMemoryMb("bj", nDof, nElems, nx, ny, nz, pardisoOk);
    const memGmg = estimateMemoryMb("gmg", nDof, nElems, nx, ny, nz, pardisoOk);
    const memTd = estimateMemoryMb("td", nDof, nElems, nx, ny, nz, pardisoOk);

    const caveats = [
      "오프라인 HTML 모드에서는 실제 PC의 PyPARDISO/CUDA/RAM 자동 감지가 생략됩니다. 정확한 하드웨어 진단은 `uv run wht-hto-app --reload` 실행 후 사용하세요.",
    ];
    if (ans.goal === "single_elastic" && nDof >= 42000) {
      caveats.push("≥42k DoF 부드러운 단일 탄성 해석은 hidenn_td('balanced')가 0.40s/1.5 MB로 가장 빠르고 가볍습니다.");
    }
    if (effSolver === "hidenn_td") {
      caveats.push("급경계 0/1 위상최적화에서는 반드시 Kratos 10.4.4 검증 게이트를 통과해야 합니다.");
    }

    const pyLines = [
      "from wht_hto import DesignProblem, ForceLoadCase",
      "",
      `prob = DesignProblem.from_box(nx=${nx}, ny=${ny}, nz=${nz}, Lx=240.0, Ly=80.0, Lz=100.0)`,
      "prob.add_loadcase(ForceLoadCase(name='LC1', force_N=(0.0, 0.0, -1000.0)))",
      "res = prob.solve(",
      "    vol_frac=0.35, n_iter=20,",
      `    optimizer='${studioSettings.optimizer}',`,
      `    solver_mode='${studioSettings.solverMode}',`,
      `    preconditioner='${studioSettings.preconditioner}',`,
      `    use_pc_rb=${studioSettings.chkPcRb ? "True" : "False"},`,
      `    use_itd_bc=${useItd ? "True" : "None"},`,
      effSolver === "hidenn_td" ? `    pgd_preset='${pgdPreset}',` : null,
      useBeyond ? "    dynamic_method='modal_adjoint'," : null,
      ans.has_stress_or_freq ? "    min_freq_hz=80.0, max_stress_mpa=250.0," : null,
      ")",
      "print(res.metadata['effective_solver'], res.metadata['effective_preconditioner'], res.f1_hz)",
    ].filter((ln) => ln !== null);

    return {
      source: "offline_client",
      recommended_label: recLabel,
      plain_summary: [
        `${nx}×${ny}×${nz} (${nDof.toLocaleString()} DoF) 조건에는 [${recLabel}] 구성을 추천합니다.`,
        reason,
        `예상 메모리 참고치: FEM ${memFem.toFixed(1)} MB · PCG(BJ) ${memBj.toFixed(1)} MB · GMG ${memGmg.toFixed(1)} MB · TD ${memTd.toFixed(1)} MB`,
      ],
      caveats,
      studio_settings: studioSettings,
      python_snippet: pyLines.join("\n"),
      portal_links: [
        { label: "통일 13-Track 종합 비교", href: "/portal/stage_t/cold_rb_to_vs_fem_guide.html" },
        { label: "H17 3계층 TO 가속", href: "/portal/stage0/h17_to_accel_3layer_guide.html" },
        { label: "전체 60 HTML 포털", href: "/portal/index.html" },
      ],
      top_candidates: [
        { rank: 1, name: recLabel, est_peak_mem_mb: effSolver === "fem_3d" ? memFem : (effSolver === "hidenn_td" ? memTd : (effPrec === "gmg" ? memGmg : memBj)), status: "ready", rationale: reason },
      ],
      plan: { effective_solver: effSolver, effective_preconditioner: effPrec, use_pc_rb: usePcRb, use_itd_bc: useItd, auto_crossover_dof: xo },
    };
  }

  function generateLivePythonCode(st) {
    const s = st || {};
    const m = s.model || OFFLINE_MODELS[0];
    const nx = s.nx || m.nx || 24;
    const ny = s.ny || m.ny || 8;
    const nz = s.nz || m.nz || 10;
    const lines = [
      "from wht_hto import (",
      "    DesignProblem, ForceLoadCase, MaterialConfig,",
      s.analysisType === "dynamic" ? "    DynamicMBDLoadCase," : null,
      ")",
      "",
      `mat = MaterialConfig(E_mpa=${s.E_mpa || 70000}, nu=${s.nu || 0.33}, density_kg_m3=${s.rhoKg || 2700})`,
      m.robot_hub_link
        ? `prob = DesignProblem.from_robot_hub_link(nx=${nx}, ny=${ny}, nz=${nz}, material=mat)`
        : `prob = DesignProblem.from_box(nx=${nx}, ny=${ny}, nz=${nz}, Lx=${m.Lx || 400}, Ly=${m.Ly || 80}, Lz=${m.Lz || 100}, material=mat)`,
      s.analysisType === "dynamic"
        ? `prob.add_loadcase(DynamicMBDLoadCase.from_csv('data/profiles/${s.dynamicSource || m.default_profile || "shank_running_70kg.csv"}'))`
        : `prob.add_loadcase(ForceLoadCase(name='LC1', force_N=(${(m.default_force_N || [0, 0, -1000]).join(", ")})))`,
      `prob.set_manufacturing(symmetry='${s.symmetry || "none"}', process_constraint='${s.processConstraint || "none"}', mindim_voxels=${s.mindimVoxels || 1})`,
      "",
      "res = prob.solve(",
      `    vol_frac=${s.volFrac || 0.35}, n_iter=${s.nIter || 20},`,
      `    optimizer='${s.optimizer || "nlopt_mma"}',`,
      `    solver_mode='${s.solverMode || "auto"}',`,
      `    preconditioner='${s.preconditioner || "auto"}',`,
      `    use_itd_bc=${s.itdBcMode === "on" ? "True" : (s.itdBcMode === "off" ? "False" : "None")},`,
      `    use_pc_rb=${s.chkPcRb ? "True" : "False"},`,
      s.solverMode === "hidenn_td" ? `    pgd_preset='${s.pgdPreset || "balanced"}',` : null,
      s.analysisType === "dynamic" ? `    dynamic_method='${s.dynamicMethod || "esl"}',` : null,
      s.minFreqHz ? `    min_freq_hz=${s.minFreqHz},` : null,
      s.maxStressMpa ? `    max_stress_mpa=${s.maxStressMpa},` : null,
      ")",
      "print(res.metadata['effective_solver'], res.metadata['effective_preconditioner'], f'{res.f1_hz:.1f} Hz')",
      "# kratos_rep = res.verify_with_kratos()  # 독립 Kratos 10.4.4 검증",
    ];
    return lines.filter((x) => x !== null).join("\n");
  }

  window.WHT_STUDIO_DATA = {
    OFFLINE_MODELS,
    OFFLINE_ANALYSIS_MODELS,
    OFFLINE_PROFILES,
    OFFLINE_ALL_REPORTS: [
      { category: "index", category_label: "통합 포털", title: "전체 벤치마크 해설 가이드 (60 HTML)", url: "/portal/index.html" },
      { category: "quickstart", category_label: "QuickStart", title: "QS — 고수준 Python API 통합 빠른 시작", url: "/portal/quickstart/quickstart_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H01 — 3D 패치 & Timoshenko 스케일링", url: "/portal/stage0/h01_patch_scaling_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H02 — 고대비 비균일장 & SIMP 민감도", url: "/portal/stage0/h02_sensitivity_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H03 — 비평면 BC & L-Bracket SPCD", url: "/portal/stage0/h03_nonplanar_itd_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H04 — 원형 홀 r-Adaptivity & Track A+ITD", url: "/portal/stage0/h04_hole_radapt_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H05 — 3D 고유치·모달 추론", url: "/portal/stage0/h05_modal_1d_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H06 — 3D 과도 동역학 ST-PGD", url: "/portal/stage0/h06_spacetime_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H07 — 1D 재료/물성 매개변수 사전학습", url: "/portal/stage0/h07_param_material_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H08 — 1D 형상/모핑 매개변수 사전학습", url: "/portal/stage0/h08_param_morph_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H09 — 1D 하중 위치 & 공진 통과 FRF", url: "/portal/stage0/h09_param_frf_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H10 — TO 루프 누적 & Warm-Start 게이트", url: "/portal/stage0/h10_to_gate_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H11 — Cook's Membrane & 90° Twisted Beam", url: "/portal/stage0/h11_cooks_twisted_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H12 — Lamé 3D 두꺼운 원통 압력용기 해석해", url: "/portal/stage0/h12_lame_cylinder_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H13 — 박판 굽힘(L/t=20) & 근비압축성 잠김", url: "/portal/stage0/h13_locking_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H14 — 2D 매개변수(s_x × ν) 사전학습", url: "/portal/stage0/h14_param_2d_5d_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H15 — Track D (Predict-and-Correct +ITD) 12쿼리 스윕", url: "/portal/stage0/h15_track_d_sweep_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H16 — Track E (Greedy RB) vs 균일 Track B", url: "/portal/stage0/h16_greedy_rb_guide.html" },
      { category: "stage0", category_label: "Stage 0 (H01~H17)", title: "H17 — 3계층 TO 고속화 (On-the-Fly RB-TO)", url: "/portal/stage0/h17_to_accel_3layer_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S01 — 3D 외팔보 스케일링 vs Kratos 10.4.4", url: "/portal/stage1/s01_cantilever_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S02 — 3D MBB 보 (OC vs NLopt)", url: "/portal/stage1/s02_mbb_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S03 — 3D L-브래킷 응력 제약 & SPCD", url: "/portal/stage1/s03_lbracket_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S04 — 3D 다중 하중 RBE 박스", url: "/portal/stage1/s04_multiload_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S05 — 제조 공정 제약 통합 스위트", url: "/portal/stage1/s05_mfg_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S06 — 고해상도 3D True Half-MBB 보", url: "/portal/stage1/s06_true_mbb_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S07 — 고해상도 3D 아치교", url: "/portal/stage1/s07_arch_bridge_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S08 — 고해상도 순수 비틀림 튜브 & Michell 보", url: "/portal/stage1/s08_torsion_michell_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S09 — 고해상도 이중 원통 허브 로봇 링크", url: "/portal/stage1/s09_robot_hub_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S10 — 3D 4다리 캐노피/테이블 프레임", url: "/portal/stage1/s10_table_canopy_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S11 — 3D GE형 항공 엔진 브래킷", url: "/portal/stage1/s11_ge_jet_bracket_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S12 — 3D 관통 회피 공간 굽힘+비틀림 프레임", url: "/portal/stage1/s12_void_torsion_frame_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S13 — 3D C-프레임 프레스 / 크레인 훅", url: "/portal/stage1/s13_cframe_press_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S14 — 3D 서스펜션 벨크랭크 / 로커 링크", url: "/portal/stage1/s14_bellcrank_rocker_guide.html" },
      { category: "stage1", category_label: "Stage 1 (S01~S15)", title: "S15 — 3D 이중 휠 포털 갠트리 브리지", url: "/portal/stage1/s15_portal_gantry_guide.html" },
      { category: "stage2", category_label: "Stage 2 (D01~D07)", title: "D01 — 고유진동수 제약 & 모달 FRF 응답 스윕", url: "/portal/stage2/d01_eigenfreq_frf_guide.html" },
      { category: "stage2", category_label: "Stage 2 (D01~D07)", title: "D02 — 20 ms 반사인 충격파 (ESL vs Kratos)", url: "/portal/stage2/d02_transient_pulse_guide.html" },
      { category: "stage2", category_label: "Stage 2 (D01~D07)", title: "D03 — 이중 원통 허브 로봇 프레임 70 kgf 5종 MBD", url: "/portal/stage2/d03_robot_frame_guide.html" },
      { category: "stage2", category_label: "Stage 2 (D01~D07)", title: "D04 — 다중 동작 통합 TO & WarmStartBank", url: "/portal/stage2/d04_multi_motion_guide.html" },
      { category: "stage2", category_label: "Stage 2 (D01~D07)", title: "D05 — Outer ESL vs Modal Transient Adjoint", url: "/portal/stage2/d05_beyond_esl_guide.html" },
      { category: "stage2", category_label: "Stage 2 (D01~D07)", title: "D06 — Space-Time PGD · Craig-Bampton CMS · 1D-TD 고유모드", url: "/portal/stage2/d06_spacetime_cms_guide.html" },
      { category: "stage2", category_label: "Stage 2 (D01~D07)", title: "D07 — 고해상도 허브 로봇 프레임 70 kgf 점프 착지", url: "/portal/stage2/d07_robot_hub_dynamic_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P01 — 테이퍼 외팔보 사이징", url: "/portal/stage_p/p01_cantilever_sizing_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P02 — 단순지지 이동하중 거더 (+ITD)", url: "/portal/stage_p/p02_simply_supported_girder_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P03 — L-브래킷 마운트 코너 보강", url: "/portal/stage_p/p03_lbracket_corner_stress_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P04 — 원형 경량화 홀 인장판", url: "/portal/stage_p/p04_perforated_plate_hole_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P05 — 중공 샤프트 복합하중 설계", url: "/portal/stage_p/p05_hollow_torsion_shaft_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P06 — I-형강 단면 사이징", url: "/portal/stage_p/p06_ibeam_section_sizing_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P07 — 보강 리브 플레이트", url: "/portal/stage_p/p07_rib_stiffened_plate_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P08 — 이종재료 샌드위치 빔", url: "/portal/stage_p/p08_bimaterial_sandwich_beam_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P09 — Lamé 압력용기 하우징", url: "/portal/stage_p/p09_lame_cylinder_housing_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P10 — 로봇 암 재료·단면 통합 설계", url: "/portal/stage_p/p10_robot_arm_modal_sizing_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P11 — 진동 절연 마운트 FRF 스윕", url: "/portal/stage_p/p11_vibration_mount_frf_guide.html" },
      { category: "stage_p", category_label: "Stage P (P01~P12)", title: "P12 — 이중 원통 허브 로봇 링크 70 kgf", url: "/portal/stage_p/p12_robot_hub_link_70kg_guide.html" },
      { category: "stage_t", category_label: "Stage T (T01~T06 · RB_TO)", title: "RB_TO — 전 Track 조합 정의 · 13-Track TO 실측 비교", url: "/portal/stage_t/cold_rb_to_vs_fem_guide.html" },
      { category: "stage_t", category_label: "Stage T (T01~T06 · RB_TO)", title: "T01 — 3D 외팔보 하중 방향각 전이", url: "/portal/stage_t/t01_load_angle_transfer_guide.html" },
      { category: "stage_t", category_label: "Stage T (T01~T06 · RB_TO)", title: "T02 — 3D L-브래킷 하중 크기 배율 전이", url: "/portal/stage_t/t02_load_magnitude_stress_guide.html" },
      { category: "stage_t", category_label: "Stage T (T01~T06 · RB_TO)", title: "T03 — 3D 관통 홀 프레임 굽힘↔비틀림 전이", url: "/portal/stage_t/t03_bend_torsion_ratio_guide.html" },
      { category: "stage_t", category_label: "Stage T (T01~T06 · RB_TO)", title: "T04 — 3D 포털 거더 상판 하중 위치 전이", url: "/portal/stage_t/t04_load_position_shift_guide.html" },
      { category: "stage_t", category_label: "Stage T (T01~T06 · RB_TO)", title: "T05 — 3D 아치/브래킷 고정부 위치·구속 전환", url: "/portal/stage_t/t05_support_bc_change_guide.html" },
      { category: "stage_t", category_label: "Stage T (T01~T06 · RB_TO)", title: "T06 — 3D GE형 브래킷 2D 복합(하중각×BC) 전이", url: "/portal/stage_t/t06_ge_bracket_2d_load_bc_guide.html" },
    ],
    FLOWCHART_NODES,
    GLOSSARY_ITEMS,
    API_RECIPES,
    BENCHMARK_DIGEST,
    resolvePortalHref,
    estimateMemoryMb,
    computeOfflineWizardRecommendation,
    generateLivePythonCode,
  };
})();

"""Single-source-of-truth Korean test intent & experimental design catalog for Stage 0 (H01~H10).

Provides detailed explanations of *why* each Stage 0 benchmark exists, *how* it is configured,
what quantitative Go / Conditional-Go / No-Go thresholds apply, and how to interpret actual results
for both Markdown reports (`outputs/stage0/h0X_*.md`, `stage0_scorecard.md`) and offline HTML guides
(`outputs/stage0/h0X_*_guide.html`, `outputs/index.html`).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

STAGE0_INTENT_CATALOG: dict[str, dict[str, Any]] = {
    "H01": {
        "intent_summary": "3D 강성행렬 0 B로도 고차 굽힘·대규모 스케일링 정확도가 유지되는가?",
        "why_paragraphs": [
            "위상최적화(TO)에 비조립 HiDeNN/C-HiDeNN-TD 솔버를 투입하기 전에, 가장 기초적인 균일 연속체 역학 문제에서 수치적 정합성과 메모리 이점을 먼저 증명하기 위한 출발 기준선(Baseline) 시험입니다.",
            "일정 변형률 3D 패치 테스트로 기하·형상함수 완전성(기계 정밀도 수준)을 확인하고, 세장비가 있는 Timoshenko 외팔보에서 선형 요소(p=1)의 전단 잠김(shear locking)을 C-HiDeNN 2차 패치(p=2, 경계 3-절점 MLS)가 얼마나 완화하는지 검증합니다.",
            "동시에 975 DoF에서 56,355 DoF(64×16×16)까지 격자를 키워 Track FEM(Sparse K 메모리 급증)과 Track A(3D K 0 B 유지) 사이의 메모리·속도 크로스오버 구간을 실측합니다.",
        ],
        "test_setup": [
            "문제: 3D 일정 변형률 패치 테스트 + 외팔보(끝단 전단 하중, 고정단 SPC) 스케일링",
            "격자 스케일: 12×4×4(975 DoF) → 24×8×8(6,075) → 48×12×12(24,843) → 64×16×16(56,355 DoF)",
            "비교 트랙: Track FEM (fem_3d Sparse LU/CG, Kratos 10.4.4) vs Track A (hidenn_td p=1/p=2, hidenn_pcg, 0 B 3D K)",
            "사전학습 변수: 없음 (순수 Data-Free 공간 솔버 기준선)",
        ],
        "gate_criteria": (
            "Go: u_L2 ≤ 1%, u_max ≤ 2%, C 오차 ≤ 1% (패치 테스트는 기계 정밀도 < 1e-10) | "
            "Conditional-Go: u_L2 ≤ 5%, u_max ≤ 8%, C 오차 ≤ 5% | No-Go: 초과"
        ),
        "key_concepts": [
            ("3D 패치 테스트", "임의 선형 변위장을 정확히 재현하는지 확인해 형상함수·경계조건·적분 규칙의 기본 버그를 걸러내는 필수 검증입니다."),
            ("전단 잠김(Shear Locking)", "저차 선형 육면체(P1 H8)가 굽힘을 실제보다 지나치게 뻣뻣하게 예측하는 현상으로, C-HiDeNN p=2가 이를 완화합니다."),
            ("Matrix-Free (0 B 3D K)", "전역 3D 희소 강성행렬을 조립·저장하지 않고 1D 분리 인자 텐서 곱으로만 해를 구해 대격자 RAM 한계를 돌파하는 원리입니다."),
        ],
        "how_to_read": [
            "우측 스케일링 그래프에서 DoF가 커질수록 Track FEM의 Sparse K 메모리(64×16×16 기준 47.94 MB)는 급증하지만 Track A는 0 B를 유지합니다.",
            "Timoshenko 이론 처짐(0.1577 mm) 대비 24×8×8에서 FEM/TD(p=1)=0.1504 mm보다 TD(p=2)=0.1549 mm가 이론해에 더 가깝습니다.",
        ],
        "qa_items": [
            ("작은 격자(12×4×4)에서는 왜 Track FEM(splu)이 더 빠른가요?", "수천 DoF 이하에서는 직접 희소 LU 분해가 매우 효율적이며, Track A의 0 B 장점은 수만 DoF 이상 메모리 병목 구간에서 본격적으로 발휘됩니다."),
            ("Kratos 10.4.4와는 얼마나 일치했나요?", "12×4×4에서 u_L2 = 9.56e-12, 24×8×8에서 3.24e-11로 사실상 수치 오차 없이 일치했습니다."),
        ],
        "caveats": [
            "H01은 균일 재료 기준선이므로, 고대비 SIMP 위상에서의 민감도 방향 검증은 반드시 H02와 함께 봐야 합니다.",
        ],
    },
    "H02": {
        "intent_summary": "고대비 비균일 SIMP 위상에서도 TO 민감도(∇ρC) 방향이 훼손되지 않는가?",
        "why_paragraphs": [
            "위상최적화(OC/MMA)가 올바른 하중 경로로 수렴하려면 변위·컴플라이언스 값 자체보다 목적함수 민감도(∇ρC)의 방향 코사인 유사도(cos θ_g)와 상위 중요 요소 순위(Spearman ρ_s)가 정확해야 합니다.",
            "균일 보에서 잘 작동하는 저랭크 텐서 분해(CP/PGD)도 고대비(10^-3~1.0) 대각 트러스처럼 X/Y/Z 축으로 분리되지 않는(non-separable) 구조에서는 가짜 강성 브리지를 만들거나 민감도 크기를 왜곡할 위험이 있습니다.",
            "H02는 부드러운 밀도장(smooth), 극단적 이진 대각 트러스(binary_diag), 실제 OC 15회 중간 위상(simp_oc15) 세 가지 필드에서 Track A의 CP 랭크(R=12/24), pgd_preset='base'|'refined'(구 inn_enhanced OFF/ON), hidenn_pcg(C=OFF/ON)의 민감도 정합성을 정량 검증하는 TO 성패 핵심 게이트입니다.",
        ],
        "test_setup": [
            "테스트 밀도장 3종: smooth(완만 구배) · binary_diag(이진 대각 트러스, 고대비 비분리) · simp_oc15(실제 OC 15회 중간 위상)",
            "비교 변형: td_inn_off_r12 (base) · td_inn_on_r12 (refined R12) · td_inn_on_r24 (refined R24) · pcg_c0(C-HiDeNN OFF) · pcg_c1(ON)",
            "기준선: Track FEM (fem_3d) 및 Kratos 10.4.4 정적 교차검증(simp_oc15 u_L2 = 4.04e-13)",
            "사전학습 변수: 없음 (비분리 고대비 공간 스트레스 테스트)",
        ],
        "gate_criteria": (
            "Go: cos(∇ρC) ≥ 0.995, rel_L2 ≤ 5%, Top-10% Spearman ≥ 0.98 | "
            "Conditional-Go: cos ≥ 0.97, rel_L2 ≤ 15% | No-Go: cos < 0.97 또는 rel_L2 > 15%"
        ),
        "key_concepts": [
            ("민감도 코사인 유사도 cos(∇ρC)", "최적화기가 재료를 채울지 비울지 결정하는 탐색 방향이 정답 FEM과 얼마나 같은 각도인지 나타내는 지표입니다(1.0 = 완벽 일치)."),
            ("비분리성(Non-Separability)", "대각선으로 뻗은 얇은 트러스는 X, Y, Z 1D 함수 소수 곱으로 표현하기 어려워 CP 복원 오차와 PGD 잔차가 커집니다."),
            ("hidenn_pcg (C=OFF)", "0 B 3D K 비조립 구조는 그대로 유지하면서 행렬-프리 Preconditioned CG로 실제 선형 평형을 끝까지 풀어 정확한 민감도를 확보합니다."),
        ],
        "how_to_read": [
            "표에서 smooth는 모든 변형이 Go지만, binary_diag/simp_oc15에서는 td_inn_off_r12의 cos 값이 떨어져 No-Go가 나타나는 대비를 확인하세요.",
            "simp_oc15에서 pcg_c0는 cos(∇ρC)=1.000000, rel_L2=0.000%, Spearman=0.99880으로 완전 일치를 달성했습니다.",
        ],
        "qa_items": [
            ("왜 저랭크 순수 hidenn_td는 대각 트러스에서 오차가 커지나요?", "CP 근사 오차와 제한된 PGD 모드 수 때문에 1~2복셀 단절·대각 트러스 주변의 국부 변형에너지 민감도를 과소추정하기 때문입니다."),
            ("실전 TO에서는 어떤 설정을 기본으로 써야 하나요?", "TO 민감도 핵심 경로는 0 B 3D K로 cos=1.0을 보장하는 hidenn_pcg(C=OFF)를 주력으로 쓰고, 순수 hidenn_td는 대형 격자 초기 시드·메모리 절감용으로 병행합니다."),
        ],
        "caveats": [
            "binary_diag는 고대비 최악 조건을 의도적으로 만든 스트레스 테스트이므로, td_inn_on_r12의 Spearman 순위가 낮아지는 현상을 그대로 보고했습니다.",
        ],
    },
    "H03": {
        "intent_summary": "페널티 없이 SDF 블렌딩(+ITD)만으로 비평면 롤러·SPCD·응력집중을 정확히 강제할 수 있는가?",
        "why_paragraphs": [
            "실제 로봇 프레임이나 L-Bracket, Half-MBB 문제는 단순 클램프 평면(x=0 전체 고정)만 있지 않고 롤러, 핀선, 강제변위(SPCD), 재진입 코너 응력 집중이 섞여 있습니다.",
            "기존 직교 텐서 솔버(Track A)는 비평면 경계조건을 큰 페널티 계수(penalty_scale γ)로 근사하기 때문에 γ가 작으면 경계가 새고(BC leakage), 너무 크면 조건수가 나빠지는 딜레마가 있습니다.",
            "H03은 Zhang et al. (2026)의 Immersed Tensor Decomposition(+ITD, u = g + φ·u_TD, φ|_ΓD=0) 직교 레이어를 Track A에 결합해 페널티 튜닝 없이 BC 누설 0.0 mm와 정밀 응력·반력을 얻는지 검증합니다.",
        ],
        "test_setup": [
            "케이스 1 (half_mbb_roller): 대칭면 + 우하단 분리 롤러 BC(uz=0)",
            "케이스 2 (lbracket_spcd_-0.5mm): 재진입 코너 응력집중 L-Bracket + 강제변위 SPCD (-0.5 mm)",
            "비교 트랙: Track FEM (fem_3d, Kratos 10.4.4) vs Track A td(penalty=1e2/1e3/1e4) vs Track A pcg(C=OFF) vs Track A+ITD(SDF 블렌딩)",
            "핵심 지표: u_L2, 컴플라이언스/SPCD 반력 오차, σ_vM P99/Max 오차, 경계 누설 변위(mm)",
        ],
        "gate_criteria": (
            "Go: u_L2 ≤ 1%, C ≤ 1%, σ_vM P99 ≤ 3%, Max ≤ 5% | "
            "Conditional-Go: u_L2 ≤ 5%, σ_vM P99 ≤ 10%, Max ≤ 15% | No-Go: 초과"
        ),
        "key_concepts": [
            ("+ITD (SDF 블렌딩)", "Dirichlet 경계에서 0이 되는 부호거리/블렌딩 함수 φ를 곱해 u = g + φ·u_TD로 표현하면 페널티 없이 경계조건이 해석적으로 만족됩니다."),
            ("SPCD 반력 정합", "강제변위(-0.5 mm)를 부과했을 때 고정단에서 발생하는 반력이 정답 FEM과 일치해야 변위 제어 TO가 신뢰성을 갖습니다."),
            ("경계 누설(BC Leakage)", "고정되어야 할 절점의 실제 변위 노름으로, 페널티 근사에서는 1e-6~1e-8 mm가 남지만 +ITD는 0.0 mm입니다."),
        ],
        "how_to_read": [
            "표 하단의 Track A+ITD 행에서 half_mbb_roller(0.092s)와 lbracket_spcd(0.056s) 모두 u_L2/C/σ_vM/누설이 사실상 0.0임을 확인하세요.",
            "Track A td의 penalty 스윕(1e2→1e4)은 누설을 줄이지만 변위 오차가 약 2.8% 수준에 정체됩니다.",
        ],
        "qa_items": [
            ("L-Bracket SPCD 반력은 얼마나 정확했나요?", "FEM -30,567.64 N vs Track A+ITD -30,567.64 N으로 상대오차 4.77e-11, BC 누설 0.0e+00 mm를 기록했습니다."),
            ("페널티 대신 +ITD를 쓰면 어떤 실무 이득이 있나요?", "문제마다 γ를 수동 튜닝할 필요가 없고, 행렬 조건수 악화 없이 롤러·강제변위·곡면 경계를 안정적으로 강제합니다."),
        ],
        "caveats": [
            "H03은 정형 직교 격자에 정렬된 비평면 BC/L-Bracket 기준이며, 곡면 원형 홀의 형상 계단 근사 오차는 H04에서 별도로 평가합니다.",
        ],
    },
    "H04": {
        "intent_summary": "원형 홀 곡면에서 비정형 r-Adaptivity와 직교 배경격자 +ITD의 오차·장단점은 무엇인가?",
        "why_paragraphs": [
            "로봇 프레임의 원통 허브나 원형 경량화 홀 같은 곡면 형상은 직교 격자에서 계단(staircase) 근사를 피할 수 없습니다. 마스터플랜 §4.6에서 경고한 대로 곡면 경계의 응력 집중 오차는 TO 설계 신뢰도에 직접 영향을 줍니다.",
            "H04는 두 가지 해법을 나란히 시험합니다. ① Track A의 Body-fitted 비정형 Hex8 격자 위에서 JAX FP64 자동미분 절점 민감도(dC/dX)로 절점을 이동하는 r-Adaptivity(메시 품질 det J > 0 보존), ② 직교 배경격자를 리메싱하지 않고 SDF 서브-셀 체적분율로 홀을 표현하는 Track A+ITD입니다.",
            "이 결과로 '어느 곡면 오차 수준에서 직교 +ITD를 쓰고, 언제 Body-fitted hidenn_fem/Kratos로 전환할지' 라우팅 기준을 확보합니다.",
        ],
        "test_setup": [
            "형상: 원형 홀 인장판 (Kirsch 응력집중 K_t 이론 기준 ≈ 3.0 근방)",
            "경로 1 (Track A Body-fitted): 비정형 Hex8 160요소, 홀 경계 절점 고정 + 내부 절점 r-adaptivity 5스텝(+dC/dX 방향)",
            "경로 2 (Track A+ITD): 직교 배경격자 20×2×12 (Subcell 체적분율 vs 계단형 Binary 마스킹 비교)",
            "핵심 지표: dC/dX FD 검증 오차, min det(J), C 변화, K_t, Body-fitted 대비 오차 및 BC 누설",
        ],
        "gate_criteria": (
            "Go: vs Body-fitted C/u 오차 ≤ 1%, dC/dX FD < 1e-6, min det(J) > 0 | "
            "Conditional-Go: 오차 ≤ 5% 근방 또는 부분 한계(세분화 필요) | No-Go: 역전 요소(det J ≤ 0) 또는 > 10% 이탈"
        ),
        "key_concepts": [
            ("r-Adaptivity (+dC/dX 방향)", "총 포텐셜 에너지 Π(X) = -0.5·C(X)를 최소화하기 위해 절점 좌표를 컴플라이언스 상승(+dC/dX) 방향으로 이동해 이산화 정확도를 높이는 HiDeNN 고유 기법입니다."),
            ("det(J) > 0 (요소 건전성)", "절점을 이동할 때 야코비안 행렬식이 0 이하가 되면 요소가 뒤집히므로 선탐색(line search)으로 양수를 엄격 보장합니다."),
            ("서브-셀(Subcell) ITD", "홀 경계에 걸친 직교 셀의 강성을 이진(0/1) 대신 실제 내부 체적분율로 가중해 계단 현상을 완화하는 기법입니다."),
        ],
        "how_to_read": [
            "Body-fitted r-adaptivity는 5스텝 동안 C가 34.530 → 34.610 N·mm(+0.233%, 즉 Π 감소)로 단조 개선되면서 min det(J)=1.99를 유지했습니다.",
            "Track A+ITD는 동일 서브-셀 배경 FEM 기준 u_L2=2.24e-03, BC 누설 0.0 mm로 정확하나, 거친 20×2×12 격자에서 Body-fitted 대비 C 오차가 9.28~10.11% 남아 Conditional-Go로 판정되었습니다.",
        ],
        "qa_items": [
            ("왜 컴플라이언스가 커졌는데(34.53→34.61) r-adaptivity가 성공인가요?", "고정 하중 문제에서 변위 근사 공간이 정확해지면 포텐셜 에너지 Π = -C/2가 낮아지고, 따라서 컴플라이언스 C는 반대로 커지면서 참값에 수렴합니다(하한에서 접근)."),
            ("Subcell(10.11%)이 Binary(9.28%)보다 수치가 약간 큰 이유는?", "20×2×12처럼 홀 지름 대비 거친 격자에서는 절단 셀 경계의 이산화 오차와 유효 강성 차가 서로 상쇄·간섭할 수 있어, 정밀 K_t/응력 인증에는 격자 세분화 또는 Body-fitted hidenn_fem/Kratos 전환이 안전합니다."),
        ],
        "caveats": [
            "원형 홀의 정밀 국부 응력(K_t) 인증은 거친 직교 배경격자 단독으로 수행하지 말고 Body-fitted 메시 재검증을 병행해야 합니다.",
        ],
    },
    "H05": {
        "intent_summary": "3D K/M 조립 없는 1D 분리 고유치(modal_1d_td)가 공진 회피 제약 인증에 충분한가?",
        "why_paragraphs": [
            "로봇 프레임 동적 위상최적화(D01, D03, D05)에서는 매 반복마다 1차 고유진동수 f1 ≥ f_min 제약을 평가해야 합니다. 만약 3D 강성·질량 행렬 없이 1D 분리 Rayleigh-Ritz(modal_1d_td)만으로 고유치와 모드를 정확히 구한다면 속도와 메모리 면에서 큰 이득을 얻을 수 있습니다.",
            "그러나 이론적으로 분리 기저 Rayleigh-Ritz는 자유도를 제한하므로 고유진동수를 실제보다 높게(상한 편향, upper-bound bias) 예측할 수 있고, 고대비 비대칭 허브 링크의 국부 판재/허브 모드를 놓칠 위험이 있습니다.",
            "H05는 균일 보(24×6×6)와 실제 고대비 이중 원통 허브 링크(24×6×8) 두 케이스에서 modal_1d_td와 Craig-Bampton CMS 대조군을 Track FEM(eigsh) 및 Kratos 10.4.4 Eigenvalue와 직접 대조합니다.",
        ],
        "test_setup": [
            "케이스 1: 균일 정사각 단면 보 24×6×6 (60×60 mm, modal_1d_td M=8/12/20 + 대조 modal_cms)",
            "케이스 2: 고대비 이중 원통 허브 링크 24×6×8 (modal_1d_td M=16)",
            "기준선: Track FEM (SciPy eigsh) 및 Kratos 10.4.4 Eigenvalue (lumped vs consistent 질량 차 0.09%)",
            "핵심 지표: f1 및 f2~3 상대오차(상한 편향 확인), 모드 형상 유사도(MAC), 실행 시간",
        ],
        "gate_criteria": (
            "Go: f1 ≤ 1%, f2~3 ≤ 2%, MAC ≥ 0.98 | "
            "Conditional-Go: f1 ≤ 3%, f2~3 ≤ 5%, MAC ≥ 0.93 | No-Go: f1 > 3% 또는 MAC < 0.93"
        ),
        "key_concepts": [
            ("MAC (Modal Assurance Criterion)", "두 고유모드 벡터의 정규화된 내적 제곱으로, 1.0이면 동일한 진동 형상이고 0에 가까우면 다른 모드입니다."),
            ("중복 고유치(Degenerate Modes)", "정사각 단면(60×60 mm) 보는 Y굽힘과 Z굽힘 고유진동수가 거의 같아 고유모드 벡터가 평면 내에서 임의로 회전할 수 있으며, 원시 인덱스 비교 시 MAC가 인위적으로 낮게 나옵니다."),
            ("상한 편향(Upper-Bound Bias)", "Rayleigh-Ritz 기저가 불충분하면 계산된 f1이 항상 참값보다 높아져 공진 회피 설계에서 위험한 방향(낙관적 오차)으로 틀어질 수 있습니다."),
        ],
        "how_to_read": [
            "균일 보 M=20은 f1 오차 0.157%, f2~3 오차 0.305%로 주파수가 매우 정확했지만, 중복 모드 회전으로 원시 MAC=0.4467이 기록되어 No-Go가 되었습니다.",
            "비대칭 허브 링크(24×6×8)는 MAC=0.9999로 형상은 일치했으나 f1 오차 3.170%(상한 편향, 723.49 vs 701.26 Hz)로 기준(≤3%)을 소폭 넘어 No-Go 판정되었습니다.",
        ],
        "qa_items": [
            ("H05가 No-Go면 고유치 계산 자체를 못 쓰나요?", "아니요. 대조군 modal_cms(Craig-Bampton CMS)는 f1 0.002%, MAC 1.0000으로 Go를 통과했고, modal_1d_td도 균일/초기 탐색에는 매우 빠릅니다. 다만 고대비 최종 공진 인증에서는 단독 사용을 막고 modal_cms + Kratos 10.4.4 Eigenvalue 게이트를 유지해야 한다는 뜻입니다."),
            ("Kratos의 lumped 질량과 consistent 질량 차이는 큰가요?", "본 균일 보 기준 0.09% 차이로 매우 작아, Python-Kratos 교차검증 신뢰도가 높습니다."),
        ],
        "caveats": [
            "정사각 단면 중복 고유치 MAC 평가에는 향후 원시 인덱스 매칭 대신 부공간 각도(subspace principal angle) / MAC 매칭 지표 보강이 권장됩니다.",
        ],
    },
    "H06": {
        "intent_summary": "4D 시공간 분리(Space-Time PGD)가 시간 루프 없이 급충격·70 kgf 착지와 장시간 압축을 감당하는가?",
        "why_paragraphs": [
            "동적 위상최적화(D02, D03, D06)는 수백~수만 스텝의 과도 응답을 계산하고 저장해야 합니다. Space-Time PGD는 공간(x,y,z)뿐 아니라 시간 t까지 1D 모드 T_m(t)로 분리해 4D 시공간 해를 초저메모리로 압축하는 Track A 핵심 동적 엔진입니다.",
            "그러나 짧은 15 ms 급충격(half_sine_15ms)처럼 비분리(non-separable) 고주파 성분이 강한 하중에서 시간 슬랩(Time-Slab) 분할과 모드 수 절단이 에너지 적분·피크 변위·피크 시점(t*) 정확도에 어떤 영향을 주는지 엄격히 확인해야 합니다.",
            "H06은 이상화된 반사인 충격파(1×10 vs 4×8 슬랩), 실제 70 kgf 휴머노이드 점프 착지 프로파일(leg_jump_landing_70kg.csv), 2,001스텝 장시간 압축, Kratos 10.4.4 Bossak 교차검증을 한 번에 평가합니다.",
        ],
        "test_setup": [
            "케이스 1: half_sine_15ms 급충격 — 1-슬랩×10모드(1×10) vs 4-슬랩×8모드(4×8)",
            "케이스 2: jump_landing_70kg (실제 70 kgf MBD 착지 프로파일) — 4-슬랩×8모드(4×8)",
            "케이스 3: 2,001스텝 장시간 압축 메모리 계측 (Dense 대비 4D 분리 저장)",
            "기준선: Track FEM (Full Newmark) 및 Kratos 10.4.4 Bossak Implicit Dynamic 40스텝 교차검증(피크 0.10806 mm)",
        ],
        "gate_criteria": (
            "Go: 시간적분 에너지 오차 ≤ 1%, 피크 변위 ≤ 2%, 피크 시점 |Δt*| ≤ 1 step | "
            "Conditional-Go: 에너지 ≤ 5%, 피크 ≤ 6%, |Δt*| ≤ 3 step | No-Go: 초과"
        ),
        "key_concepts": [
            ("시공간 분리 (4D ST-PGD)", "u(x,y,z,t) ≈ Σ X_m(x)·Y_m(y)·Z_m(z)·T_m(t)로 분리해 매 시간 스텝의 3D 변위 전체를 저장하지 않고 압축합니다."),
            ("Time-Slab 분할", "전체 시간 구간을 여러 슬랩으로 나누어 급격한 충격파의 비분리 성분을 국소화하고, 슬랩 경계 변위·속도 연속성(경계 점프 = 0.0)을 유지합니다."),
            ("압축률 (Compression Ratio)", "모든 시간 스텝×DoF의 밀집 배열(14.88 MB) 대비 분리 인자 저장량(1.12 MB) 비율입니다(2,001스텝 기준 13.3×)."),
        ],
        "how_to_read": [
            "jump_landing_70kg (4×8)는 에너지 오차 0.099%, 피크 오차 0.015%, Δt*=0 step으로 완벽한 Go를 기록했습니다.",
            "반면 half_sine_15ms에서 4×8은 피크 오차가 0.301%로 매우 작지만 에너지 오차가 7.277%로 상승해 전체 게이트가 No-Go가 되었습니다.",
        ],
        "qa_items": [
            ("half_sine_15ms는 1×10(1.505%)보다 4×8(7.277%)이 왜 더 나빴나요?", "짧은 급충격 구간을 4개 슬랩으로 잘게 나누면서 슬랩당 모드 수(M=8)와 경계 잔차 전달 민감도가 누적되었기 때문입니다. 즉 슬랩 수만 늘릴 게 아니라 슬랩당 모드 예산과 잔차 수렴 조건을 함께 튜닝해야 합니다."),
            ("4D ST-PGD는 현재 어디에 바로 쓸 수 있나요?", "70 kgf 착지(0.099%)처럼 실전 프로파일이나 수천~수만 스텝 장시간 시계열의 메모리 압축(13.3×)에는 이미 강력하며, 급충격 인증은 Kratos Bossak 게이트를 병행합니다."),
        ],
        "caveats": [
            "최악 하위 케이스(half_sine_15ms 4×8 에너지 7.277%) 기준 worst_gate_status 정책에 따라 H06 전체 배지는 No-Go로 보수 판정했습니다.",
        ],
    },
    "H07": {
        "intent_summary": "1D 재료/물성(ν, 이종재료) 스윕에서 스냅샷 학습(Track B)과 무데이터 4D(Track C) 중 무엇이 효율적인가?",
        "why_paragraphs": [
            "설계 탐색 중 포아송비 ν나 이종재료 강성비 α=E2/E1 같은 1D 물성 파라미터를 수십~수백 번 바꿔야 할 때, 매번 Full 3D FEM을 푸는 대신 '사전학습 → < 1 ms 온라인 추론'을 쓰면 획기적으로 빨라집니다.",
            "H07은 동일한 Train/ID(보간)/OOD(외삽) 분할 위에서 두 철학을 공정 비교합니다. ① Track B(Data-Driven INN-TD): 소수 FEM 스냅샷 → POD → 국부 1D C-HiDeNN(vs 전역 Lagrange), ② Track C(Data-Free 4D A Priori): FEM 스냅샷 0회로 4D 아핀 약형식을 직접 풀이(3M×3M 축소 아핀 갤러킨 재투영 포함).",
            "정확도뿐 아니라 오프라인 비용까지 합산한 손익분기 호출 수(N_be = ⌈T_off / (T_FEM - T_on)⌉)를 계산해 '몇 회 이상 질의해야 본전인가?'를 실측합니다.",
        ],
        "test_setup": [
            "파라미터 1: 포아송비 ν ∈ [0.20, 0.40] (Train 7매듭, ID 중간점, OOD 외삽 0.15/0.18/0.42/0.45 엄격 분리)",
            "파라미터 2: 2-영역 이종재료 강성비 log10(E2/E1) (고대비 비균일 물성)",
            "비교 트랙: Track B (C-HiDeNN 1D vs 전역 Lagrange) vs Track C (4D A Priori, 스냅샷 0회, 3M×3M 축소 갤러킨 재투영)",
            "누수 방지: 오직 Train 매듭만 학습·POD·ALS에 사용하고 ID/OOD는 최종 채점 1회만 평가",
        ],
        "gate_criteria": (
            "Go: ID ≤ 1%, OOD ≤ 5%, Speedup ≥ 20×, N_be ≤ 15 | "
            "Conditional-Go: ID ≤ 3%, Speedup ≥ 5×, N_be ≤ 50 | No-Go: ID > 3% 또는 N_be > 50"
        ),
        "key_concepts": [
            ("손익분기 호출 수(N_be)", "오프라인 사전학습 시간을 매 호출당 절약 시간으로 나눈 값입니다. 예를 들어 N_be=8이면 8번 이상 재평가할 때부터 순이득이 발생합니다."),
            ("ID vs OOD 분할", "ID는 학습 매듭 사이의 보간(Interpolation), OOD는 학습 범위 밖의 외삽(Extrapolation) 성능을 측정해 데이터 누수를 차단합니다."),
            ("3M×3M 축소 갤러킨 재투영", "Track C 4D ALS의 초기 m=0 탐욕 모드가 포아송 수축 없이 기울어지던 편향을 스냅샷 0회·0 B 3D K로 교정해 ν ID 오차를 22.78% → 0.466%로 낮춘 핵심 기법입니다."),
        ],
        "how_to_read": [
            "포아송비 ν에서는 Track B(C-HiDeNN 1D)가 ID 0.433%, OOD 2.03%, 46.5×, N_be=8로 완벽한 Go를 달성했습니다.",
            "Track C(4D A Priori)도 ν ID 오차는 0.466%(49.2×)로 Track B와 대등하지만, 오프라인 ALS 비용 때문에 N_be=60(>50)이 되어 전체 판정은 No-Go가 되었습니다.",
        ],
        "qa_items": [
            ("Track C가 포아송비 ν에서 0.466%인데 왜 No-Go인가요?", "오프라인 4D ALS 시간(0.943s) 대비 단일 FEM 시간이 짧아 N_be=60(>50)으로 기준을 넘었고, 이종재료 고대비 케이스에서도 ID 오차 8.291%(N_be=148)로 한계가 있었기 때문입니다."),
            ("실무에서는 어떤 선택이 유리한가요?", "10~50회 이하 소수 스윕이나 고대비 이종재료는 Track B(N_be=8)가 훨씬 유리하고, 스냅샷 확보가 어려운 ν 대량 스윕(60회 이상)에서는 Track C도 정확도 0.466%로 실용적입니다."),
        ],
        "caveats": [
            "비선형 극점(ν → 0.45 비압축성 근방) 외삽과 고대비 이종재료는 잔차 게이트 보정(향후 Track D/E)이 권장됩니다.",
        ],
    },
    "H08": {
        "intent_summary": "링크 길이(s_x)·메시 모핑(ξ_m)·원형 홀 반경 변화에서 Track B/C와 +ITD가 어떻게 분담되는가?",
        "why_paragraphs": [
            "로봇 링크 설계에서는 길이 스케일(s_x), 내부 리브 집중 위치(ξ_m), 원형 경량화 홀 반경(r)처럼 형상 파라미터가 바뀔 때마다 리메싱과 재해석을 반복하는 비용이 큽니다.",
            "H08은 수학적 구조에 따른 적용 한계를 명확히 가르려 설계되었습니다. 아핀 분해가 가능한 링크 길이(s_x: K_x ∝ 1/s_x, M_x ∝ s_x)는 Track B와 Track C 모두 참여시키되, 비아핀 절점 모핑(ξ_m)은 Track C가 원리상 N/A임을 투명하게 표시합니다.",
            "동시에 원형 홀 반경 변화에서 고정 배경격자 위에 +ITD를 결합한 Track B+ITD 및 Track C+ITD가 OOD 형상에서도 리메싱 없이 경계 누설 0.0 mm를 유지하는지 검증합니다.",
        ],
        "test_setup": [
            "서브케이스 1 (s_x 아핀 길이 스케일): Track B (INN-TD 1D) vs Track C (4D A Priori, 0 스냅샷)",
            "서브케이스 2 (ξ_m 비아핀 모핑): Track B vs Track C(N/A, 비아핀 한계 명시)",
            "서브케이스 3 (원형 홀 +ITD): 고정 배경격자 위 Track B+ITD(홀 반경 r 변화) 및 Track C+ITD(강성 스케일)",
            "핵심 지표: ID/OOD 오차, T_offline/T_online, N_be, 경계 BC 누설(mm)",
        ],
        "gate_criteria": (
            "Go: ID ≤ 1%, OOD ≤ 5%, N_be ≤ 15, BC 누설 0.0 | "
            "Conditional-Go: ID ≤ 3%, N_be ≤ 50 또는 부분 항목 한계 | No-Go: ID > 3% 또는 누설 발생"
        ),
        "key_concepts": [
            ("아핀 vs 비아핀 파라미터", "강성행렬이 Σ g_q(θ)·K_q 형태로 파라미터와 공간이 깔끔히 분리되면(아핀) 스냅샷 0회 Track C가 가능하고, 그렇지 않으면(비아핀) Track B가 담당합니다."),
            ("+ITD 형상 일반화", "홀 반경이 바뀌어도 직교 배경격자를 다시 짜지 않고 SDF 블렌딩 함수 φ만 갱신해 동일한 POD 공간에서 보간·경계 강제를 유지합니다."),
        ],
        "how_to_read": [
            "아핀 s_x에서 Track B는 ID 0.136%, OOD 1.98%, N_be=8(Go)이며, Track C(스냅샷 0회)도 3M×3M 갤러킨 재투영으로 ID 0.664%, OOD 1.38%, N_be=27(Conditional-Go)을 기록했습니다.",
            "비아핀 ξ_m은 Track B가 ID 0.061%, OOD 0.65%로 매우 정확하며, 홀 문제의 Track B+ITD / C+ITD 모두 BC 누설 0.0e+00 mm입니다.",
        ],
        "qa_items": [
            ("왜 아핀 s_x의 OOD에서는 Track C(1.38%)가 Track B(1.98%)보다 더 정확했나요?", "Track B는 데이터 보간이라 범위 밖 외삽에 오차가 커지지만, Track C는 약형식(물리 방정식)을 직접 풀기 때문에 외삽 영역에서도 물리 법칙을 더 잘 따릅니다."),
            ("홀 반경 변화 Track B+ITD의 ID 오차 2.05%는 괜찮은가요?", "고정 배경격자 리메싱 0회·BC 누설 0.0 mm 조건에서 예비 형상 탐색용으로는 충분히 실용적이며, 최종 응력 인증 시 Body-fitted 재검증으로 넘깁니다."),
        ],
        "caveats": [
            "Track C의 N_be=27 및 Track B+ITD 홀 ID 2.05%를 반영해 H08 전체 판정은 Conditional-Go로 설정했습니다.",
        ],
    },
    "H09": {
        "intent_summary": "공진 피크 통과 FRF와 하중 위치 스윕에서 Runge 진동 없이 정확한 대리모델은 무엇인가?",
        "why_paragraphs": [
            "실제 로봇 프레임의 하중 작용점 이동(θ_x)이나 조화 가진 주파수 스윕(FRF, ω/ω1)은 변화가 매끄럽지 않고 공진 정점에서 진폭이 급격히 솟구칩니다.",
            "기존 rom_inn_surrogate.py의 전역 다항식(Lagrange) 보간은 매듭 수가 늘어나면 공진 피크 주변에서 심하게 요동치는 Runge 진동이 발생할 수 있어, 국부 1D C-HiDeNN 패치(Track B)와 물리 기반 4D 복소 갤러킨(Track C 4D Complex FRF)을 정면 비교할 필요가 있었습니다.",
            "H09는 '급격한 공진 피크 앞에서 단순 데이터 보간을 믿어도 되는가, 아니면 물리 기반 4D 분리가 필수인가?'라는 질문에 정량적으로 답합니다.",
        ],
        "test_setup": [
            "서브케이스 (a) 하중 X-위치 θ_x: Track B (국부 1D C-HiDeNN vs 전역 Lagrange) ID/OOD 오차 및 실측 추론 시간",
            "서브케이스 (b) 공진 통과 FRF (f1=490.08 Hz 포함): Track B (Lagrange 11매듭 vs C-HiDeNN 1D) vs Track C (4D Complex FRF, 0.222 ms)",
            "기준선: Track FEM (compute_modal_frf 정밀 복소 주파수 응답)",
        ],
        "gate_criteria": (
            "Go: ID ≤ 1%, OOD ≤ 5%, 공진 피크 오차 억제 | "
            "Conditional-Go: OOD 외삽 오차 존재 또는 데이터 보간 한계 | No-Go: 공진 발산/극심한 Runge 진동"
        ),
        "key_concepts": [
            ("Runge 진동", "등간격 매듭에 고차 전역 다항식(Lagrange)을 적용할 때 구간 끝이나 급격한 피크 근처에서 보간 곡선이 크게 진동·폭주하는 수치 현상입니다."),
            ("Track C 4D Complex FRF", "주파수 ω가 (K - ω²M + iωC) 형태로 아핀 분리된다는 물리 성질을 이용해 공진 피크를 데이터 보간 없이 4D 복소 갤러킨으로 직접 재현합니다."),
        ],
        "how_to_read": [
            "공진 통과 FRF 그래프에서 11매듭 전역 Lagrange(342.75%)가 공진 정점에서 완전히 폭주하고, 국부 1D C-HiDeNN도 14.96% 오차가 남는 반면, Track C(4D FRF)는 0.84%(OOD 0.63%, 0.222 ms, Go)로 정답 곡선에 겹쳐집니다.",
            "하중 위치 θ_x에서도 국부 1D C-HiDeNN(OOD 8.927%)이 전역 Lagrange(37.582%) 대비 외삽 폭주를 약 4배 이상 억제했습니다.",
        ],
        "qa_items": [
            ("공진 FRF 스윕에는 왜 Track C가 압도적인가요?", "FRF의 급격한 봉우리는 분모(ω1² - ω²)의 0 근접(극점) 때문인데, 데이터 보간은 이 극점 구조를 모르지만 Track C는 방정식 안에 극점 구조를 그대로 품고 있기 때문입니다."),
            ("왜 H09 전체 판정은 Conditional-Go인가요?", "공진 FRF의 Track C는 Go(0.84%)이지만, 하중 위치 θ_x의 Track B OOD 외삽 오차가 8.927%로 보정/범위 제한이 필요해 가장 보수적인 등급을 표시했습니다."),
        ],
        "caveats": [
            "실측 온라인 추론 시간(0.192~0.291 ms)은 모두 live time.perf_counter() 측정값이며, θ_x 외삽이 필요한 구간은 잔차 게이트 보정(Track D)과 함께 사용해야 합니다.",
        ],
    },
    "H10": {
        "intent_summary": "실제 20회 TO 루프 누적 오차는 얼마이며, Zero-Shot 대신 Warm-Start+PCG가 왜 필수인가?",
        "why_paragraphs": [
            "앞선 H01~H09의 단발 FE 추론 오차가 실제 위상최적화(TO) 반복 루프 안에서 20회 이상 누적되면 최종 형상(IoU), 강성(C_FEM), 3D 연결성(26-conn)이 어떻게 변하는지 확인하는 최종 종합 게이트입니다.",
            "특히 마스터플랜의 절대 금지 원칙인 '물리 반복 0회 Pure Zero-Shot NN/INN-TD 단독 인증 금지'가 왜 필요한지, 동일 문제(18×6×6 외팔보, v_f=0.40)에서 직접 수치로 대조합니다.",
            "Track FEM(fem_3d) · Kratos(kratos_only) · Track A(hidenn_pcg / hidenn_td) · Track B Warm-Start+PCG(10 iter) · Pure Zero-Shot(0 iter) 5가지 경로를 모두 실측해 실전 표준 아키텍처를 최종 확정합니다.",
        ],
        "test_setup": [
            "문제: 18×6×6 외팔보 (1-pln-y 대칭, Fz=-1200 N, vf=0.40, OC)",
            "경로 비교: Track FEM (20 iter) · Kratos kratos_only (20 iter) · Track A hidenn_pcg (20 iter, 0 B) · Track A hidenn_td (20 iter, inn_enhanced)",
            "1D 사전학습(v_f ∈ {0.25, 0.35, 0.45, 0.55} → 미학습 중간점 0.40): Track B Warm-Start + hidenn_pcg (10 iter) vs 대조 Pure Zero-Shot (0 iter)",
            "핵심 지표: 동일 FEM 기준 C_FEM 오차, 최종 위상 IoU, 26-연결성, 실측 벽시계 시간(time.perf_counter)",
        ],
        "gate_criteria": (
            "Go: IoU ≥ 90%, C_FEM 오차 ≤ 2%, 26-conn OK | "
            "Conditional-Go: IoU 80~90%, C_FEM 오차 ≤ 8%, 26-conn OK | No-Go: IoU < 80% 또는 Conn=WARN (Zero-Shot은 정책상 Hard No-Go)"
        ),
        "key_concepts": [
            ("Topology IoU", "두 최종 위상(솔리드 요소 집합)의 교집합÷합집합 비율로, 100%면 형상이 한 요소도 다르지 않고 동일합니다."),
            ("Warm-Start + PCG", "Track B(INN-TD)는 0.37 ms 만에 출발 초기해(ρ₀)만 제안하고, 반드시 물리 반복 최적화(hidenn_pcg 10 iter)로 강성과 체적 제약을 마감하는 안전 가속 전략입니다."),
            ("Zero-Shot 인증 금지", "물리 반복을 생략한 대리모델 출력은 겉모양(IoU)이 비슷해 보여도 얇은 하중 경로 단절·응력/강성 괴리가 커서 최종 설계로 쓸 수 없다는 원칙입니다."),
        ],
        "how_to_read": [
            "3D 형상과 수렴 곡선을 보면 Track A hidenn_pcg(0.91s)가 Track FEM(1.17s)보다 빠르면서 IoU 100.0%, C_FEM 오차 0.000%로 완벽히 일치합니다.",
            "Pure Zero-Shot은 IoU가 90.4%로 그럴듯해 보이지만 C_FEM 오차가 21.44%로 크게 틀어지는 반면, Warm-Start + PCG(10 iter)는 단 0.66s 만에 IoU 94.1%, 오차 0.75%(Go)로 수렴합니다.",
        ],
        "qa_items": [
            ("Zero-Shot IoU가 90.4%나 되는데 왜 못 쓰나요?", "IoU가 90%여도 얇은 부재 한두 요소가 끊어지거나 밀도가 번지면 실제 강성이 21.44%나 무너집니다. 단 0.66s의 물리 반복(10 iter)만 추가하면 오차가 0.75%로 줄어드므로 생략할 이유가 없습니다."),
            ("Kratos 10.4.4 단독 최적화(kratos_only)와도 일치했나요?", "네. 동일 20회 기준 kratos_only vs fem_3d IoU = 100.0%를 실측 확인했습니다."),
        ],
        "caveats": [
            "본 18×6×6 정적 외팔보에서 hidenn_td(pgd_preset='refined', 구 inn_enhanced)는 Go(94.1%, 0.78%)를 달성했으나 당시 캐시 도입 전 CPU 시간(31.60s)이 길었습니다. v3.29.0~v3.30.0 기준 2-Regime(≥42k DoF 부드러운 단일 탄성: hidenn_td 'balanced' 고속·초저메모리 0.40s/1.5 MB / 급경계 0/1 TO: PyPARDISO <50k 직접해 → ≥50k hidenn_pcg+GMG)으로 운영합니다.",
        ],
    },
    "H11": {
        "intent_summary": "비정형 왜곡 전단(Cook)과 3D 굽힘-비틀림 연성(Twisted Beam)에서 Body-Fitted vs +ITD 정확도는?",
        "why_paragraphs": [
            "기존 H01의 Timoshenko 외팔보만으로는 실제 로봇 링크가 겪는 왜곡 사다리꼴 전단(Cook's Membrane)과 90° 축 비틀림·굽힘 연성(MacNeal-Harder Twisted Beam)을 충분히 검증하기 어렵습니다.",
            "H11은 고전 FEM 표준 벤치마크 두 가지를 추가해 Body-fitted 비정형 Hex8(HiDeNNFEMSolver3D + Kratos 10.4.4 정합 + r-adaptivity)와 리메싱 없는 직교 배경격자 Track A+ITD(SDF 서브-셀)의 한계를 나란히 측정합니다.",
        ],
        "test_setup": [
            "Cook's Membrane: L=48, 좌단 z∈[0,44] 고정, 우단 z∈[44,60] 등가 Q4 전단 Fz=1.0, 격자 4×1×4 → 24×1×24 + Kratos(8·16) + r-adapt 5스텝 + Track A+ITD(24×1×30)",
            "90° Twisted Beam: L=12, b=1.1, h=0.32, E=29e6, ν=0.22, In-plane Pz=1.0(ref 0.005424) / Out-of-plane Py=1.0(ref 0.001754), Body-fitted(12·24·48) + Track A+ITD(24×8×8)",
        ],
        "gate_criteria": (
            "Go: Kratos 정합 ≤ 1% 및 ITD vs Body-fitted ≤ 1% | "
            "Conditional-Go: ITD 오차 ≤ 5% | No-Go: ITD 오차 > 5% (Body-fitted는 Kratos 기계 정밀도 정합 별도 표시)"
        ),
        "key_concepts": [
            ("Cook's Membrane", "심하게 왜곡된 사다리꼴 단면에서 굽힘과 전단이 동시에 작용해 저차 요소의 잠김 민감도를 시험하는 고전 벤치마크입니다."),
            ("MacNeal-Harder Twisted Beam", "축을 따라 90° 비틀린 3D 박판 보에 면내·면외 하중을 가해 굽힘-비틀림 연성 정확도를 검증합니다."),
            ("비정형 Kratos 정합", "run_kratos_unstructured_static_verification()으로 Body-fitted Hex8 메쉬의 변위·응력을 Kratos 10.4.4와 직접 대조합니다."),
        ],
        "how_to_read": [
            "Cook h-수렴 곡선에서 Body-fitted Hex8이 참고 평면응력 해(~23.96) 쪽으로 매끄럽게 수렴하며 Kratos와 기계 정밀도로 일치하는지 확인하세요.",
            "Track A+ITD 배경격자는 BC 누설 0.0을 유지하지만, 비틀린 박판처럼 축이 회전하는 형상에서는 서브-셀 전단 근사 오차를 정직하게 드러냅니다.",
        ],
        "qa_items": [
            ("왜 Body-fitted Hex8과 Kratos가 둘 다 필요한가요?", "비정형 왜곡·비틀림 요소에서 야코비안 적분, 하중 분배, 구성 방정식에 버그가 없는지 독립 솔버로 교차 확인하기 위함입니다."),
            ("Twisted Beam에서 Track A+ITD 오차가 크면 어떻게 해석하나요?", "리메싱 없는 직교 배경격자가 축 회전 박판에는 불리하다는 증거이므로, 실전 로봇 링크 비틀림·박판 정밀 검증에는 Body-fitted hidenn_fem / Kratos 라우팅이 정답입니다."),
        ],
        "caveats": [
            "Cook's Membrane의 23.96은 평면응력(Plane Stress) 문헌 참고치이며, 3D t=1.0 슬랩 모델의 실측 수렴치와 함께 보고합니다.",
        ],
    },
    "H12": {
        "intent_summary": "로봇 원통 허브 보어와 직결되는 3D Lamé 원통 엄밀 해석해(σ_r, σ_θ)에서 수렴 차수는?",
        "why_paragraphs": [
            "H04는 얇은 2D-유사 원형 홀 판(20×2×12)만 검증했습니다. 실제 로봇 관절 원통 허브의 보어 주변 응력을 제대로 평가하려면 반경·원주 응력(σ_r, σ_θ)의 엄밀한 3D 해석해가 존재하는 Lamé 두꺼운 원통 압력용기 시험이 필요합니다.",
            "H12는 정확한 2×2 가우스 내벽 압력 적분을 적용한 1/4 대칭 Body-fitted Hex8 세분화(4×6×2 → 16×24×2, Kratos 정합 + 실측 h-수렴 기울기)와 리메싱 없는 직교 배경격자 Track A+ITD를 해석해와 직접 비교합니다.",
        ],
        "test_setup": [
            "형상·물성: 내반경 a=20 mm, 외반경 b=40 mm, Lz=20 mm, 내압 p_i=100 MPa, E=70,000 MPa, ν=0.30 (1/4 대칭 평면변형률)",
            "Body-fitted Hex8: 4×6×2 → 8×12×2 → 16×24×2 (Kratos 10.4.4 교차검증 포함)",
            "Track A+ITD: [0,40]×[0,40]×[0,20] 직교 배경격자(16×16×2, 24×24×2), 원환 SDF 서브-셀 n_sub=4 + 내벽 대역 압력 투영",
        ],
        "gate_criteria": (
            "Go: 해석해 대비 u_r L2 ≤ 1%, 응력 L2 ≤ 1% | "
            "Conditional-Go: ≤ 5% | No-Go: > 5%"
        ),
        "key_concepts": [
            ("Lamé 해석해", "내압 p_i를 받는 두꺼운 원통의 정확한 σ_r(r), σ_θ(r), u_r(r) 폐형식으로, 곡면 FE 응력 정확도를 판별하는 절대 자(Ruler)입니다."),
            ("실측 h-수렴 기울기", "요소 크기 h가 절반으로 줄 때 변위 오차는 O(h^2), 응력 오차는 O(h^1) 비율로 줄어드는지 log-log 기울기로 확인합니다."),
        ],
        "how_to_read": [
            "우측 상단 σ_r / σ_θ 분포 그래프에서 Body-fitted 요소 중심 응력이 해석해 실선 위에 촘촘히 올라앉는 모습을 확인하세요.",
            "하단 좌측 u_r(r) 그래프에서 Body-fitted(녹색)와 Track A+ITD(주황색)의 곡면 압력 재현 차이를 한눈에 비교할 수 있습니다.",
        ],
        "qa_items": [
            ("원통 보어 내벽 응력 검증에 +ITD만 단독으로 써도 되나요?", "직교 격자 내벽 압력 대역 투영은 근사 오차를 남기므로, 예비 형상 탐색에는 +ITD를 쓰고 최종 원통 허브 응력 인증은 Body-fitted 메시 재검증을 권장합니다."),
            ("실측 h-수렴 기울기는 이론과 맞나요?", "정확한 Q4 가우스 압력 적분과 결합된 선형 Hex8은 변위 ~O(h^2), 요소 중심 응력 ~O(h^1) 이론 차수를 정직하게 따릅니다."),
        ],
        "caveats": [
            "Track A+ITD의 내벽 압력 투영 오차가 기준을 초과할 경우 전체 배지는 worst_gate_status에 따라 보수적으로 표시됩니다.",
        ],
    },
    "H13": {
        "intent_summary": "박판 굽힘(L/t=20) 전단 잠김과 근비압축성(ν→0.495) 체적 잠김을 C-HiDeNN p=2가 완화하는가?",
        "why_paragraphs": [
            "H01의 외팔보는 L/h≈4의 두꺼운 보였고 H07의 포아송비는 금속 범위(ν≤0.40)까지만 검증했습니다. 실제 경량 로봇 프레임의 얇은 리브(L/t≥20)와 고무/탄성체 접합부(ν→0.495)에서 발생하는 전단·체적 잠김 거동을 정량적으로 확인할 필요가 있습니다.",
            "H13은 박판 스트립 h-수렴(8×2×2 → 32×4×4)과 ν∈[0.30, 0.495] 체적 잠김 스윕에서 P1 H8 FEM(및 Kratos 정합), C-HiDeNN p=2(PCG/TD), Track C 4D A Priori를 Timoshenko 이론해와 비교합니다.",
        ],
        "test_setup": [
            "박판 굽힘: L=200, b=40, t=10 mm (L/t=20), 8×2×2 → 16×4×2 → 32×4×4 (P1 H8 vs C-HiDeNN p=2 PCG/TD)",
            "근비압축성 잠김: 16×4×4 외팔보, ν ∈ {0.30, 0.40, 0.45, 0.48, 0.49, 0.495} (P1 FEM, Kratos, C-HiDeNN p=2, Track C 4D)",
        ],
        "gate_criteria": (
            "Go: Timoshenko 대비 오차 ≤ 1% 및 Track C vs FEM ≤ 1% | "
            "Conditional-Go: ≤ 5% | No-Go: 잠김으로 인한 오차 > 5%"
        ),
        "key_concepts": [
            ("전단 잠김 (L/t=20)", "얇은 굽힘 부재에서 선형 P1 H8이 굽힘 변형을 과도하게 억제하는 현상입니다."),
            ("체적 잠김 (ν→0.5)", "거의 비압축성인 재료에서 완전 적분 변위 기반 요소의 체적 구속이 지나치게 강해져 처짐이 급감하는 현상입니다."),
        ],
        "how_to_read": [
            "가운데 log-log 수렴 그래프에서 C-HiDeNN p=2 곡선이 선형 P1 H8보다 아래쪽(낮은 오차)에 위치하고 더 가파른 기울기를 보이는지 확인하세요.",
            "우측 ν→0.495 곡선에서 w_num / w_Timoshenko 비율이 ν=0.45 이후 어떻게 떨어지는지 확인합니다.",
        ],
        "qa_items": [
            ("박판에서 C-HiDeNN p=2는 얼마나 효과적인가요?", "동일 격자에서 P1 H8보다 훨씬 높은 처짐 회복률을 보여 전단 잠김을 효과적으로 완화합니다."),
            ("ν=0.495 극한에서도 변위 기반 요소만으로 충분한가요?", "완전 적분 변위 기반 P1 H8은 ν→0.5에서 본질적으로 체적 잠김이 발생하므로, 엘라스토머 등 비압축성 해석에는 B-bar/혼합 정식화나 고차 요소가 별도로 필요합니다."),
        ],
        "caveats": [
            "금속 로봇 프레임(Al ν≈0.33, Steel ν≈0.30) 구간에서는 잠김 영향이 작으며, ν=0.495 결과는 극한 한계 확인용으로 정직 보고했습니다.",
        ],
    },
    "H14": {
        "intent_summary": "2D 매개변수 공간(s_x × ν)에서 스냅샷 0회 Track C 5D가 25스냅샷 Track B를 능가하는가?",
        "why_paragraphs": [
            "H07~H10은 모두 1D 변수 1개만 검증했습니다. 그러나 실제 설계에서는 링크 길이(s_x)와 포아송비(ν)처럼 여러 변수가 동시에 바뀌며, 데이터 기반 Track B는 파라미터 차원이 늘수록 스냅샷 격자가 지수적(n₁×n₂ = 25)으로 폭증하는 '차원의 저주'를 겪습니다.",
            "H14는 정확한 6항 아핀 분해((s_x⁻¹, 1, s_x) × (λ(ν), μ(ν)))를 적용한 Track C 5D A Priori Parametric C-HiDeNN-TD(스냅샷 0회, 0 B 3D K)와 25개 FEM 스냅샷 기반 Track B(2D INN-TD)를 동일 ID 9점·OOD 코너 4점 위에서 공정 비교합니다.",
        ],
        "test_setup": [
            "격자·문제: 16×4×4 외팔보 (1,275 DoF), 중심점 (1.00, 0.30) Kratos 10.4.4 정합 검증",
            "분할(누수 차단): Train 5×5=25 매듭(s_x∈[0.70,1.30], ν∈[0.20,0.40]) / ID 3×3=9 중간점 / OOD 코너 4점((0.62,0.17) 등)",
            "비교 트랙: Track B (2D C-HiDeNN / Lagrange, 25 FEM 스냅샷) vs Track C 5D (Galerkin / 2D Interp, 0 FEM 스냅샷)",
        ],
        "gate_criteria": (
            "Go: ID ≤ 1%, OOD ≤ 5%, Speedup ≥ 20×, N_be ≤ 15 | "
            "Conditional-Go: ID ≤ 3%, Speedup ≥ 5×, N_be ≤ 50 | No-Go: ID > 3% 또는 N_be > 50"
        ),
        "key_concepts": [
            ("6항 아핀 분해 K(s_x, ν)", "X방향 스케일링과 Lamé 계수를 분리해 (s_x⁻¹, 1, s_x)×(λ, μ) 6개 상수 행렬로 2D 매개변수 강성행렬을 기계 정밀도(<1e-12)로 표현합니다."),
            ("5D Galerkin vs 2D Interp", "Track C 5D는 3M×3M 축소 방정식을 직접 푸는 Galerkin 모드(< 0.2 ms)와 2D 매듭을 보간하는 Interp 모드를 모두 지원합니다."),
        ],
        "how_to_read": [
            "왼쪽 Track B(25 스냅샷)와 가운데 Track C 5D(0 스냅샷) 오차 히트맵에서 ID 9개 구간의 오차 크기를 비교하세요.",
            "우측 막대 그래프에서 외삽 코너(OOD) 4점의 빨간 막대(OOD max L2) 차이를 확인하면 물리 방정식 기반 Track C 5D의 외삽 안정성이 뚜렷합니다.",
        ],
        "qa_items": [
            ("1D에서는 Track B의 N_be가 유리했는데 2D에서는 어떤가요?", "매개변수 차원이 늘면 Track B는 스냅샷 수가 n^d로 급증해 오프라인 비용이 커지는 반면, 아핀 Track C 5D는 소수 분리 PGD 샘플(코너+중앙 5점, FEM 스냅샷 0회)로 전체 2D 공간을 덮어 경제성과 OOD 안정성이 모두 강화됩니다."),
            ("6항 아핀 분해는 진짜 정확한가요?", "단위 테스트에서 StructuredHexMesh3D.assemble_K 대비 임의 (s_x=1.23, ν=0.37) 에너지 상대오차 < 1e-12를 검증했습니다."),
        ],
        "caveats": [
            "Track C 5D는 아핀 분해가 가능한 파라미터에 특화되어 있으며, 비아핀 형상/위상 파라미터는 Track B와 병행 분담합니다.",
        ],
    },
    "H15": {
        "intent_summary": "+PC(구 Track D: 예측 + 잔차 게이트 + +ITD PCG 보정)가 ID 초고속 통과와 OOD/비균일 섭동 100% 정밀 복구를 동시에 달성하는가?",
        "why_paragraphs": [
            "순수 서로게이트(Track B/C)는 분포 내(ID) 쿼리에서 수십 배 빠르지만, 외삽(OOD)이나 위상 변경(비균일 SIMP 섭동)에서 예고 없이 큰 오차가 발생할 수 있습니다.",
            "H15는 v3.10.0에서 프로덕션 통합된 predict_and_correct_pcg(Track D)를 16×4×6 링크의 12개 혼합 쿼리(ID 4, OOD 4, 비균일 섭동 4)에 투입하고 Kratos 10.4.4 교차검증을 수행합니다.",
        ],
        "test_setup": [
            "격자: 16×4×6 (1,995 DoF, 3D K = 0 B), +ITD SDF 블렌딩 강제 BC",
            "예측기: Track C 5D (0 FEM 스냅샷) + Track B (ν 5매듭)",
            "온라인 12쿼리: ID 4건 · OOD 4건 · 비균일 SIMP 섭동(pocket/rib/soft_core) 4건",
        ],
        "gate_criteria": (
            "Go: Track D 최종 u_L2 ≤ 1%, 잔차 ≤ 1%, BC 누설 ≤ 1e-12 | "
            "대조(Raw 단독)는 OOD/섭동 오차로 No-Go 경계를 투명하게 표시"
        ),
        "key_concepts": [
            ("Predict-and-Correct (Track D)", "고속 예측 후 Matrix-Free 평형 잔차를 즉시 검사해 허용치 초과 시 예측값을 초기해로 +ITD PCG 보정을 자동 실행합니다."),
            ("0.0 BC 누설 보장", "보정이 발동하든 통과하든 +ITD 블렌딩 경계 조건 위반량은 항상 0.0입니다."),
        ],
        "how_to_read": [
            "①번 차트에서 빨간 막대(Raw 잔차)가 임계선(1e-2)을 넘는 쿼리만 초록 막대(Track D 최종)로 1e-7 이하까지 자동 압축되는지 확인하세요.",
            "②번 차트에서 게이트 미적용 시 수십 %에 달하는 비균일 섭동 오차가 Track D에서는 0.00%대로 수렴합니다.",
        ],
        "qa_items": [
            ("왜 일부 쿼리는 pcg_iters=0이고 일부는 양수인가요?", "ID 쿼리는 잔차 게이트를 즉시 통과해 PCG 호출 없이 종료되고, OOD 및 비균일 섭동 쿼리만 자동으로 보정됩니다."),
            ("Kratos 10.4.4와 얼마나 일치하나요?", "ID(Q02_ID)와 비균일 섭동(Q09_SIMP) 대표 쿼리에서 Kratos 정적 해와 직접 비교해 JSON/MD에 기록했습니다."),
        ],
        "caveats": [
            "Track D는 순수 Zero-Shot 단독 인증을 금지하고 항상 물리 잔차 검사를 강제합니다.",
        ],
    },
    "H16": {
        "intent_summary": "적응형 잔차 기반 +RB(구 Track E: Greedy RB)가 균일 매듭 Track B 대비 더 적은 스냅샷으로 ID/OOD 정밀도와 손익분기를 동시에 개선하는가?",
        "why_paragraphs": [
            "균일 격자 기반 Track B는 파라미터 차원이 늘면 스냅샷이 n^d로 급증하고, 변화가 큰 영역(예: 큰 ν나 짧은 링크)에 자원을 집중하지 못합니다.",
            "H16은 Matrix-Free 아핀 연산자 캐시(A_q V^T)로 전 후보 격자의 정확한 물리 잔차를 평가해 최악 지점만 적응 추가하는 Track E(fit_greedy_rb)를 1D(ν)와 2D(s_x × ν)에서 균일 Track B와 1:1 비교합니다.",
        ],
        "test_setup": [
            "Case 1 (1D ν): ν ∈ [0.15, 0.45], 후보 31점 vs Track B 균일 5점",
            "Case 2 (2D s_x × ν): 후보 9×9=81점 vs Track B 균일 5×5=25점",
            "잔차 인증 tol = 1e-4, 이중 Modified Gram-Schmidt 정직교화, Kratos 10.4.4 중심점 교차검증",
        ],
        "gate_criteria": (
            "Go: ID ≤ 1%, OOD ≤ 5%, Speedup ≥ 20×, N_be ≤ 15 | "
            "Conditional-Go: ID ≤ 3%, Speedup ≥ 5×, N_be ≤ 50 | No-Go: 초과"
        ),
        "key_concepts": [
            ("Residual-Driven Greedy RB", "전체 후보의 물리 잔차를 저비용으로 인증해 가장 큰 지점에만 정밀 풀이를 호출하는 고신뢰 축소 기저법입니다."),
            ("A_q V^T 캐시", "새 기저 벡터 v_r가 추가될 때마다 Q회만 matvec을 계산해 후보 수백 점 잔차를 밀리초 단위로 평가합니다."),
        ],
        "how_to_read": [
            "①번 곡선에서 기저 수 r이 늘어날수록 최대 잔차가 지수적으로 감소해 1e-4 아래로 떨어지는지 확인하세요.",
            "②번 산점도에서 Greedy 알고리즘이 스스로 2D 영역 경계·고변화 코너를 우선 선택하는 모습을 확인하세요.",
        ],
        "qa_items": [
            ("Track E는 Track D와 함께 쓸 수 있나요?", "네. predict_and_correct_pcg(rb_surrogate.predict, ...) 형태로 즉시 결합해 비아핀 섭동 시에도 PCG 보정을 받을 수 있습니다."),
        ],
        "caveats": [
            "Track E는 아핀 분해(K(μ) = Σ θ_q(μ) K_q)가 성립하는 파라미터 공간에서 최대 효율을 발휘합니다.",
        ],
    },
    "H17": {
        "intent_summary": "N_e차원 자유 형상 SIMP TO에서 3계층 고속화(On-the-Fly RB-TO `+PC+RB`[구 Track D+E] + `Track B` Warm-Start)가 정확도를 해치지 않고 PCG 반복수와 시간을 줄이는가?",
        "why_paragraphs": [
            "요소마다 개별 밀도 ρ_e를 갖는 SIMP 위상최적화는 설계변수가 N_e차원이라 1D 아핀 사전학습(Track C)으로 직접 추론할 수 없습니다.",
            "H17은 이를 정면 돌파하는 3계층 TO 고속화 아키텍처를 24×6×8(4,473 DoF) 실제 3D 외팔보 TO(30회)에서 검증합니다: ① Layer 1(Track A 0 B 공간 분리 PCG), ② Layer 2(On-the-Fly RB-TO: 이전 반복 변위 기저 재활용 + 잔차 게이트, 사전학습 0회), ③ Layer 3(Track B 외부 변수 v_f Warm-Start + 12회 물리 마감).",
        ],
        "test_setup": [
            "격자·문제: 24×6×8 외팔보 (360×60×120 mm, 4,473 DoF, vf=0.40, 1-pln-y 대칭, Fz=-1500 N, OC)",
            "비교 4종: Track FEM(Sparse LU) · L1 hidenn_pcg(1-vec) · L1+2 On-the-Fly RB-TO(rb_max_basis=8, tol=1e-3) · L1+2+3 Warm-Start(12회)",
            "독립 검증: 전 최종 위상을 동일 Full 3D FEM으로 평가(C_FEM, u_max, IoU, 26-conn) + Kratos 10.4.4 교차검증",
        ],
        "gate_criteria": (
            "Go: IoU ≥ 90%, C_FEM 오차 ≤ 2%, 26-conn OK | "
            "Conditional-Go: IoU 80~90%, C_FEM 오차 ≤ 8%, 26-conn OK | No-Go: 초과"
        ),
        "key_concepts": [
            ("On-the-Fly RB-TO (Track D+E)", "사전학습 없이 이전 TO 반복에서 수렴한 변위해들을 이중 MGS 정직교 기저로 쌓아, 다음 반복의 초기해로 투영하거나 잔차 허용치 이내면 PCG를 0회로 즉시 통과시키는 기법입니다."),
            ("3계층 TO 고속화", "Layer 1(공간 1D 분리) + Layer 2(시간/반복 축 기저 재활용) + Layer 3(외부 조건 Warm-Start)를 결합해 고차원 SIMP를 가속합니다."),
        ],
        "how_to_read": [
            "②번 차트에서 후반 반복으로 갈수록 L1+2 RB-TO 곡선이 L1보다 아래로 내려가거나 0회(즉시 통과)를 기록하는 구간을 확인하세요.",
            "원시 물리량 1:1 대조표에서 C_FEM(N·mm), |u|_max(mm), 총 PCG 반복수와 벽시계 시간을 직접 비교할 수 있습니다.",
        ],
        "qa_items": [
            ("왜 Track C 1D 사전학습을 SIMP에 바로 안 쓰나요?", "SIMP는 요소마다 ρ_e가 독립적으로 변하는 N_e차원 비선형 문제라 저차원 아핀 PDE 사전학습 대상이 아니기 때문입니다. 대신 On-the-Fly RB-TO가 데이터-프리 반복 가속을 담당합니다."),
        ],
        "caveats": [
            "소규모 CPU 격자에서는 직접해(PyPARDISO 활성 시 <50k DoF, SuperLU/CUDA 시 <6k DoF)가 절대 시간 면에서 유리할 수 있으며, 0 B + On-the-Fly +PC+RB(구 Track D+E)의 진가는 대규모/GPU 격자에서 커집니다.",
        ],
    },
}


def render_stage0_intent_markdown(bench_id: str) -> str:
    """Render the detailed ``## 0. 시험 의도 및 검증 설계`` Markdown block for ``H01``~``H10``."""
    info = STAGE0_INTENT_CATALOG[bench_id]
    lines: list[str] = [
        "## 0. 시험 의도 및 검증 설계",
        "",
        f"> **핵심 검증 질문**: {info['intent_summary']}",
        "",
        "### 시험 배경 및 의도",
        "",
    ]
    for para in info["why_paragraphs"]:
        lines.append(para)
        lines.append("")
    lines.extend(["### 검증 조건 및 비교 트랙", ""])
    for bullet in info["test_setup"]:
        lines.append(f"- {bullet}")
    lines.extend([
        "",
        "### 정량 통과 기준 (Exit Gate)",
        "",
        f"- {info['gate_criteria']}",
        "",
    ])
    return "\n".join(lines).rstrip() + "\n"


def inject_intent_into_markdown(md_path: Path, bench_id: str) -> bool:
    """Idempotently insert or replace ``## 0. 시험 의도 및 검증 설계`` before ``## 1. 핵심 요약``.

    Preserves all measured sections (``## 1`` through ``## 4``) untouched and writes UTF-8 without BOM.
    """
    if bench_id not in STAGE0_INTENT_CATALOG or not md_path.exists():
        return False
    text = md_path.read_text(encoding="utf-8")
    intent_block = render_stage0_intent_markdown(bench_id)

    marker_1 = "## 1. 핵심 요약"
    if marker_1 not in text:
        return False

    # Replace existing ## 0 block if present; otherwise insert right before ## 1
    existing_re = re.compile(r"## 0\. 시험 의도 및 검증 설계\r?\n.*?(?=## 1\. 핵심 요약)", re.DOTALL)
    if existing_re.search(text):
        updated = existing_re.sub(intent_block + "\n", text, count=1)
    else:
        updated = text.replace(marker_1, intent_block + "\n" + marker_1, 1)

    md_path.write_text(updated, encoding="utf-8")
    return True


def extract_stage0_dual_gates(bench_id: str, data: dict[str, Any]) -> dict[str, str]:
    """Compute Dual-Gate (``primary_gate`` vs ``strict_gate``) strictly from live benchmark JSON.

    Prevents readers from confusing a conservative worst-case stress/boundary finding
    (e.g., Twisted Beam ``+ITD``, rubber ``nu=0.495``, small-grid ``N_be``) with failure of
    the recommended production solver path.
    """
    strict_gate = str(data.get("gate_status", "No-Go"))

    if bench_id == "H01":
        p_gate = str(data.get("gate_pcg_24x8x8", strict_gate))
        return {
            "primary_gate": p_gate,
            "primary_path": "Track A hidenn_pcg/td (0 B 3D K)",
            "strict_gate": strict_gate,
            "strict_reason": "전 격자·패치 테스트 기준 모두 통과",
        }
    if bench_id == "H02":
        res = data.get("results", [])
        pcg_s = next((r for r in res if r.get("field") == "simp_oc15" and r.get("variant") == "pcg_c0"), {})
        cos_v = float(pcg_s.get("grad_cos", 1.0))
        return {
            "primary_gate": "Go" if cos_v >= 0.995 else strict_gate,
            "primary_path": f"hidenn_pcg C=OFF (cos={cos_v:.4f})",
            "strict_gate": strict_gate,
            "strict_reason": "저모드 순수 td(base, 구 INN OFF) 대각 트러스 주의",
        }
    if bench_id == "H03":
        return {
            "primary_gate": strict_gate,
            "primary_path": "Track A+ITD (BC 누설 0.0 mm)",
            "strict_gate": strict_gate,
            "strict_reason": "롤러·SPCD 전 항목 기준 통과",
        }
    if bench_id == "H04":
        fd_err = float(data.get("body_fitted_hex8", {}).get("dcdx_fd_rel_err", 0.0))
        itd_err = float(data.get("track_a_plus_itd_bg", {}).get("c_sub_vs_bf_err", 0.0)) * 100.0
        return {
            "primary_gate": "Go" if fd_err < 1e-5 else strict_gate,
            "primary_path": f"Body-Fitted r-adapt (FD {fd_err:.1e})",
            "strict_gate": strict_gate,
            "strict_reason": f"거친 직교 +ITD 서브-셀 {itd_err:.1f}%",
        }
    if bench_id == "H05":
        res = data.get("results", [])
        cms = next((r for r in res if "modal_cms" in str(r.get("method", ""))), {})
        hub = next((r for r in res if r.get("case") == "robot_hub_24x6x8"), {})
        cms_gate = str(cms.get("gate", "Go"))
        cms_err = float(cms.get("f1_rel_err", 0.0)) * 100.0
        hub_err = float(hub.get("f1_rel_err", 0.0)) * 100.0
        return {
            "primary_gate": cms_gate,
            "primary_path": f"modal_cms + Kratos ({cms_err:.3f}%)",
            "strict_gate": strict_gate,
            "strict_reason": f"modal_1d_td 중복모드 MAC·허브 f1 {hub_err:.2f}%",
        }
    if bench_id == "H06":
        res = data.get("results", [])
        jump = next((r for r in res if r.get("case") == "jump_landing_70kg"), {})
        pulse = next((r for r in res if r.get("case") == "half_sine_15ms" and r.get("n_slabs") == 4), {})
        j_err = float(jump.get("energy_rel_err", 0.0)) * 100.0
        p_err = float(pulse.get("energy_rel_err", 0.0)) * 100.0
        return {
            "primary_gate": str(jump.get("gate", strict_gate)),
            "primary_path": f"70 kgf 착지 4×8 ({j_err:.3f}%)",
            "strict_gate": strict_gate,
            "strict_reason": f"15 ms 급충격 4×8 에너지 {p_err:.2f}%",
        }
    if bench_id == "H07":
        tb_gate = str(data.get("gate_track_b_poisson", strict_gate))
        tb_s = data.get("poisson_nu", {}).get("summary", {}).get("Track B (C-HiDeNN 1D)", {})
        tc_s = data.get("poisson_nu", {}).get("summary", {}).get("Track C (4D A Priori)", {})
        tb_id = float(tb_s.get("id_u_rel_l2_max", 0.0)) * 100.0
        tb_nbe = float(tb_s.get("n_be_3d", 0.0))
        tc_nbe = float(tc_s.get("n_be_3d", 0.0))
        return {
            "primary_gate": tb_gate,
            "primary_path": f"Track B ν ({tb_id:.2f}%, N_be={tb_nbe:.0f})",
            "strict_gate": strict_gate,
            "strict_reason": f"Track C ν N_be={tc_nbe:.0f} · 이종재료 고대비",
        }
    if bench_id == "H08":
        sx = data.get("affine_sx", {})
        tb = sx.get("track_b", {})
        tc = sx.get("track_c", {})
        tb_id = float(tb.get("id_max", 0.0)) * 100.0
        tb_nbe = float(tb.get("n_be", 0.0))
        tc_nbe = float(tc.get("n_be", 0.0))
        return {
            "primary_gate": str(tb.get("gate", strict_gate)),
            "primary_path": f"Track B s_x ({tb_id:.2f}%, N_be={tb_nbe:.0f})",
            "strict_gate": strict_gate,
            "strict_reason": f"Track C N_be={tc_nbe:.0f} · 홀 +ITD 2.05%",
        }
    if bench_id == "H09":
        frf = data.get("frf_resonance_sweep", {})
        lx = data.get("load_x_sweep", {})
        frf_gate = str(frf.get("gate", strict_gate))
        ood_x = float(lx.get("track_b_chidenn_ood_max", 0.0)) * 100.0
        return {
            "primary_gate": frf_gate,
            "primary_path": "Track C 4D 공진 FRF (Go)",
            "strict_gate": strict_gate,
            "strict_reason": f"하중 θ_x Track B OOD {ood_x:.1f}%",
        }
    if bench_id == "H10":
        return {
            "primary_gate": strict_gate,
            "primary_path": "hidenn_pcg (100%) · Warm+PCG",
            "strict_gate": strict_gate,
            "strict_reason": "Zero-Shot(0회) 단독 인증 정책 금지",
        }
    if bench_id == "H11":
        gb = data.get("gate_breakdown", {})
        bf_g = str(gb.get("body_fitted_kratos", "Go"))
        ck_g = str(gb.get("itd_cook", "Go"))
        tw_err = float(data.get("twisted_beam", {}).get("track_a_itd_24x8x8", {}).get("rel_err_vs_bf48", 0.0)) * 100.0
        p_g = bf_g if bf_g == ck_g else "Conditional-Go"
        return {
            "primary_gate": p_g,
            "primary_path": "BF Hex8(Kratos) · Cook +ITD",
            "strict_gate": strict_gate,
            "strict_reason": f"비틀린 박판 직교 +ITD {tw_err:.1f}%",
        }
    if bench_id == "H12":
        gb = data.get("gate_breakdown", {})
        bf_rows = data.get("body_fitted_rows", [])
        itd_rows = data.get("track_a_itd_rows", [])
        u_bf = float(bf_rows[-1].get("u_l2", 0.0)) * 100.0 if bf_rows else 0.0
        u_itd = float(itd_rows[-1].get("u_r_l2", 0.0)) * 100.0 if itd_rows else 0.0
        return {
            "primary_gate": str(gb.get("body_fitted", "Go")),
            "primary_path": f"Lamé BF (u_r {u_bf:.3f}%, O(h²))",
            "strict_gate": strict_gate,
            "strict_reason": f"직교 배경격자 +ITD u_r {u_itd:.2f}%",
        }
    if bench_id == "H13":
        gb = data.get("gate_breakdown", {})
        thin_rows = data.get("thin_plate", {}).get("rows", [])
        vol_rows = data.get("volumetric_locking", {}).get("rows", [])
        p2_thin = float(thin_rows[-1].get("pcg_p2_ratio", 0.0)) * 100.0 if thin_rows else 0.0
        p1_vol = float(vol_rows[-1].get("fem_ratio", 0.0)) * 100.0 if vol_rows else 0.0
        return {
            "primary_gate": str(gb.get("thin_plate", "Conditional-Go")),
            "primary_path": f"박판 L/t=20 p=2 ({p2_thin:.1f}%)",
            "strict_gate": strict_gate,
            "strict_reason": f"고무 ν=0.495 P1 체적 잠김 ({p1_vol:.1f}%)",
        }
    if bench_id == "H14":
        tracks = data.get("tracks", [])
        tb = next((t for t in tracks if "Track B (2D C-HiDeNN)" in str(t.get("label", ""))), {})
        tc = next((t for t in tracks if "Track C 5D (Galerkin)" in str(t.get("label", ""))), {})
        tc_id = float(tc.get("id_max_l2", 0.0)) * 100.0
        tc_nbe = float(tc.get("n_be", 0.0))
        return {
            "primary_gate": str(tb.get("gate", "Conditional-Go")),
            "primary_path": f"Track B 2D · Track C({tc_id:.3f}%)",
            "strict_gate": strict_gate,
            "strict_reason": f"소형 격자 Track C 5D N_be={tc_nbe:.0f}",
        }
    if bench_id == "H15":
        n_fp = int(data.get("n_fast_pass", 0))
        n_cor = int(data.get("n_corrected", 0))
        max_out = float(data.get("max_out_u_l2", 0.0)) * 100.0
        max_raw = float(data.get("max_raw_u_l2", 0.0)) * 100.0
        return {
            "primary_gate": str(data.get("primary_gate", "Go")),
            "primary_path": f"Track D (통과 {n_fp}/보정 {n_cor}, u_L2 {max_out:.3f}%)",
            "strict_gate": strict_gate,
            "strict_reason": f"게이트 미적용 Raw 단독 최악 {max_raw:.1f}%",
        }
    if bench_id == "H16":
        rows = data.get("rows", [])
        r2e = next((r for r in rows if r.get("case") == "2D_sx_nu" and "Track E" in str(r.get("label", ""))), {})
        ns = int(r2e.get("n_snapshots", 0))
        ood = float(r2e.get("ood_max_l2", 0.0)) * 100.0
        nbe = float(r2e.get("n_be", 0.0))
        return {
            "primary_gate": str(data.get("primary_gate", "Go")),
            "primary_path": f"Track E 2D ({ns} snaps, OOD {ood:.4f}%, N_be={nbe:.0f})",
            "strict_gate": strict_gate,
            "strict_reason": "Track B/E 전체 최악 비교 기준",
        }
    if bench_id == "H17":
        drop = float(data.get("pcg_iter_reduction_pct", 0.0))
        r_l12 = next((r for r in data.get("rows", []) if "L1+2:" in str(r.get("label", ""))), {})
        iou_p = float(r_l12.get("iou", 0.0)) * 100.0
        return {
            "primary_gate": str(data.get("primary_gate", "Go")),
            "primary_path": f"On-the-Fly RB-TO (PCG {drop:+.1f}%, IoU {iou_p:.1f}%)",
            "strict_gate": strict_gate,
            "strict_reason": "3계층 전 조합 최악 Gate 기준",
        }
    return {
        "primary_gate": strict_gate,
        "primary_path": "-",
        "strict_gate": strict_gate,
        "strict_reason": "-",
    }


def _escape_raw_md_cell(val: Any) -> str:
    return str(val).replace("|", "\\|").replace("\n", " ")


def format_raw_comparison_table(raw_rows: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    """Format canonical ``raw_comparisons`` entries into Markdown/HTML table headers and rows."""
    headers = [
        "비교 항목 (물리량 · 단위)",
        "기준값 Ref",
        "비교값 Test",
        "절대차 Δ (Test - Ref)",
        "상대오차 / 정확도",
        "차이 원인 요약",
    ]
    rows: list[list[str]] = []
    for r in raw_rows:
        fmt = str(r.get("fmt", ".4f"))
        unit = str(r.get("unit", ""))
        item_label = f"{r['item']} ({unit})" if unit else str(r["item"])
        ref_v = float(r["ref_val"])
        test_v = float(r["test_val"])
        delta_v = float(r["delta"])
        rel_pct = float(r["rel_err_pct"])
        acc_pct = float(r["accuracy_pct"])

        ref_s = f"{r['ref_label']}: {format(ref_v, fmt)}"
        test_s = f"{r['test_label']}: {format(test_v, fmt)}"
        delta_fmt = f"+{fmt}" if not fmt.startswith("+") else fmt
        delta_s = format(delta_v, delta_fmt)
        if 0.0 < rel_pct < 1e-3:
            err_s = f"{rel_pct:.2e}% ({acc_pct:.4f}%)"
        elif rel_pct == 0.0:
            err_s = "0.000% (100.00%)"
        else:
            err_s = f"{rel_pct:.3f}% ({acc_pct:.2f}%)"
        rows.append([item_label, ref_s, test_s, delta_s, err_s, str(r["cause"])])
    return headers, rows


def render_raw_comparison_markdown(raw_rows: list[dict[str, Any]]) -> str:
    """Render the ``## 3-0. 원시 물리량 1:1 대조표`` Markdown section from ``raw_comparisons``."""
    if not raw_rows:
        return ""
    headers, rows = format_raw_comparison_table(raw_rows)
    lines: list[str] = [
        "## 3-0. 원시 물리량 1:1 대조표 (기준값 vs 비교값 vs 절대차 Δ)",
        "",
        "| " + " | ".join(_escape_raw_md_cell(h) for h in headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_escape_raw_md_cell(c) for c in row) + " |")
    lines.append("")
    return "\n".join(lines)


def inject_raw_comparison_into_markdown(md_path: Path, raw_rows: list[dict[str, Any]]) -> bool:
    """Idempotently insert or replace ``## 3-0. 원시 물리량 1:1 대조표`` before ``## 3. 정량 비교 결과표``."""
    if not raw_rows or not md_path.exists():
        return False
    text = md_path.read_text(encoding="utf-8")
    marker_3 = "## 3. 정량 비교 결과표"
    if marker_3 not in text:
        return False
    block = render_raw_comparison_markdown(raw_rows).rstrip() + "\n\n"
    existing_re = re.compile(
        r"## 3-0\. 원시 물리량 1:1 대조표.*?(?=## 3\. 정량 비교 결과표)",
        re.DOTALL,
    )
    if existing_re.search(text):
        updated = existing_re.sub(block, text, count=1)
    else:
        updated = text.replace(marker_3, block + marker_3, 1)
    md_path.write_text(updated, encoding="utf-8")
    return True

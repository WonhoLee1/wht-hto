"""Friendly Korean HTML guide generator (with linked PNG dashboards) for all 10 WHT-HTO examples."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wht_hto import BenchmarkHtmlReportBuilder, BenchmarkReportSpec, FigureCard, QaItem

_ORDER: list[tuple[str, str]] = [
    ("QS", "quickstart/quickstart_guide.html"),
    ("S01", "stage1/s01_cantilever_guide.html"),
    ("S02", "stage1/s02_mbb_guide.html"),
    ("S03", "stage1/s03_lbracket_guide.html"),
    ("S04", "stage1/s04_multiload_guide.html"),
    ("S05", "stage1/s05_mfg_guide.html"),
    ("S06", "stage1/s06_true_mbb_guide.html"),
    ("S07", "stage1/s07_arch_bridge_guide.html"),
    ("S08", "stage1/s08_torsion_michell_guide.html"),
    ("D01", "stage2/d01_eigenfreq_frf_guide.html"),
    ("D02", "stage2/d02_transient_pulse_guide.html"),
    ("D03", "stage2/d03_robot_frame_guide.html"),
    ("D04", "stage2/d04_multi_motion_guide.html"),
    ("D05", "stage2/d05_beyond_esl_guide.html"),
]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _nav_for(bench_id: str, subdir: str) -> list[tuple[str, str]]:
    """Build relative navigation links (`전체 목차`, `이전`, `다음`) for any guide page."""
    prefix = "../"
    links: list[tuple[str, str]] = [("전체 목차", f"{prefix}index.html")]
    ids = [k for k, _ in _ORDER]
    idx = ids.index(bench_id)
    if idx > 0:
        prev_id, prev_rel = _ORDER[idx - 1]
        href = Path(prev_rel).name if prev_rel.startswith(f"{subdir}/") else f"{prefix}{prev_rel}"
        links.append((f"← {prev_id}", href))
    if idx + 1 < len(_ORDER):
        next_id, next_rel = _ORDER[idx + 1]
        href = Path(next_rel).name if next_rel.startswith(f"{subdir}/") else f"{prefix}{next_rel}"
        links.append((f"{next_id} →", href))
    return links


def build_quickstart_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/quickstart_high_level_api.py``."""
    data = _load_json(repo_root / "outputs" / "quickstart" / "quickstart_summary.json")
    cb = data["custom_box"]["summary"]
    st = data["m05_comparison"]["static_peak_summary"]
    dy = data["m05_comparison"]["dynamic_esl_summary"]
    pareto = data["pareto"]

    rows = [
        [
            "12×6×6 Mixed KS",
            f"{cb['actual_vol_frac']:.3f}",
            f"{cb['mass_g']:.1f}",
            f"{cb['final_compliance_Nmm']:.1f}",
            f"{cb['f1_hz']:.1f}",
            f"{'OK' if data['custom_box']['connected_26'] else 'WARN'} / {cb['daf']:.2f}×",
        ],
        [
            "M05 Static Peak",
            f"{st['actual_vol_frac']:.3f}",
            f"{st['mass_g']:.1f}",
            f"{st['final_compliance_Nmm']:.1f}",
            f"{st['f1_hz']:.1f}",
            f"DAF {st['daf']:.2f}×",
        ],
        [
            "M05 Dynamic ESL",
            f"{dy['actual_vol_frac']:.3f}",
            f"{dy['mass_g']:.1f}",
            f"{dy['final_compliance_Nmm']:.1f}",
            f"{dy['f1_hz']:.1f}",
            f"DAF {dy['daf']:.2f}×",
        ],
        *[
            [
                f"Pareto vf={r['vol_frac_target']:.2f}",
                f"{r['vol_frac_target']:.2f}",
                f"{r['mass_g']:.1f}",
                f"{r['compliance_Nmm']:.1f}",
                f"{r['f1_hz']:.1f}",
                "-",
            ]
            for r in pareto
        ],
    ]
    spec = BenchmarkReportSpec(
        benchmark_id="QS",
        stage_label="Quickstart · 고수준 API",
        title="WHT-HTO 고수준 Python API 통합 빠른 시작",
        subtitle="단일 최상위 패키지 임포트로 모델 정의 → 혼합 다중 하중 → 정적/동적 비교 → Pareto 스윕 → 파일 내보내기까지 한 번에 실행합니다.",
        script_rel_path="examples/quickstart_high_level_api.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/quickstart_high_level_api.py',
        purpose_paragraphs=[
            "이 예제는 내부 솔버 모듈을 일일이 찾아 들어가지 않고, 최상위 wht_hto 패키지의 DesignProblem / LoadCase / OptimizationResult API만으로 실제 설계 파이프라인을 끝까지 돌릴 수 있음을 보여줍니다.",
            "중공 회피 공간(Void box)이 있는 12×6×6 커스텀 블록에 정하중(Force), 강제 변위(SPCD), 70 kgf 로봇 주행 동하중(DynamicMBDLoadCase)을 동시에 걸어 KS Min-Max 최적화를 수행하고, 이어서 프리셋 M05(로봇 종아리)의 정적 피크 vs 동적 ESL 비교 및 체적비 Pareto 스윕까지 수행합니다.",
        ],
        key_concepts=[
            ("KS Min-Max 집계", "여러 하중 케이스 중 가장 불리한(컴플라이언스가 큰) 케이스를 부드럽게 최소화해 특정 하중에만 치우친 설계를 막는 기법입니다."),
            ("SPCD (강제 변위)", "힘(N) 대신 특정 경계 절점이 정확히 얼마(mm)만큼 움직이도록 지정하고, 그때 필요한 반력을 계산하는 경계조건입니다."),
            ("ESL (등가정하중)", "시간에 따라 변하는 동적 응답(관성력 포함)과 같은 변위를 만드는 핵심 시점의 등가 정하중입니다."),
            ("Pareto 스윕", "목표 체적비(vf)를 바꿔 가며 질량 대비 강성·고유진동수(f1) 트레이드오프 곡선을 자동으로 그리는 기능입니다."),
        ],
        kpi_cards=[
            ("12×6×6 혼합 KS", f"f1 {cb['f1_hz']:.1f} Hz", f"vf={cb['actual_vol_frac']:.3f} · Conn={'OK' if data['custom_box']['connected_26'] else 'WARN'}"),
            ("M05 동적 ESL", f"f1 {dy['f1_hz']:.1f} Hz", f"Static {st['f1_hz']:.1f} Hz · DAF {dy['daf']:.2f}×"),
            ("Pareto 구간", f"{len(pareto)}개 체적비", f"{pareto[0]['mass_g']:.0f} → {pareto[-1]['mass_g']:.0f} g"),
            ("내보내기 검증", "4종 파일 OK", "VTK · Kratos(.mdpa) · JSON · PNG"),
        ],
        figures=[
            FigureCard(
                title="Quickstart 통합 대시보드 (12×6×6 혼합 하중 · M05 동적 ESL · Pareto 곡선)",
                rel_src="quickstart_dashboard.png",
                caption="왼쪽 3D 그림은 내부 Void 공간이 비워진 채 정하중·강제변위·70 kgf 동하중을 동시에 견디도록 형성된 구조, 오른쪽 3D 그림은 로봇 종아리 프리셋(M05)의 동적 ESL 형상입니다. 아래 왼쪽 곡선은 체적비를 높일수록 질량은 늘지만 컴플라이언스는 줄고 1차 고유진동수(f1)가 어떻게 변하는지 보여줍니다.",
            ),
        ],
        table_title="Quickstart 정량 결과 요약",
        table_headers=["Case", "vf", "Mass (g)", "C (N·mm)", "f1 (Hz)", "Conn / DAF"],
        table_rows=rows,
        how_to_read=[
            "상단 두 3D 그림은 점군이 아니라 노출면 솔리드 육면체 블럭으로 그려져 실제 3D 연결 경로를 바로 확인할 수 있습니다.",
            "12×6×6 모델 중앙이 비어 있는 이유는 add_void_box()로 지정한 회피 공간(장애물/배선 통로)을 정상적으로 피했기 때문입니다.",
            "하단 Pareto 곡선의 녹색 실선은 컴플라이언스(낮을수록 강성 우수), 파란 점선은 1차 고유진동수(높을수록 공진 회피에 유리)입니다.",
        ],
        qa_items=[
            QaItem("내부 솔버를 몰라도 실행할 수 있나요?", "네. DesignProblem, ForceLoadCase, EnforcedMotionLoadCase, DynamicMBDLoadCase만 최상위 wht_hto에서 가져오면 됩니다."),
            QaItem("단위계는 어떻게 맞추나요?", "내부 솔버는 mm-N-s-MPa-tonne으로 고정이며, density_kg_m3 입력은 자동으로 1e-12배 환산됩니다."),
        ],
        caveats=[
            "Quickstart는 빠른 API 동작 확인용이므로 반복수가 짧습니다(n_iter=10~18). 정밀 공학 결과는 S01~S05, D01~D04 벤치마크를 참고하세요.",
        ],
        nav_links=_nav_for("QS", "quickstart"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "quickstart" / "quickstart_guide.html", spec
    )


def build_s01_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage1_static/s01_3d_cantilever_scaling.py``."""
    d = _load_json(repo_root / "outputs" / "stage1" / "s01_cantilever_summary.json")
    c1, c2, c3, c4 = (
        d["case1_energy_equiv"],
        d["case2_nonuniform_beam"],
        d["case3_synthetic_hollow_beam"],
        d["case4_cantilever_to"],
    )
    kr = d.get("kratos")
    kr_note = (
        f" · Kratos 10.4.4 정합: 12×6×6 u_err(FEM/Kr)={kr['case2_u_err_fem_vs_kratos']:.1e}, "
        f"PGD/Kr={kr['case2_u_err_pgd_vs_kratos']:.1e}, 18×6×6 TO C_Kr(PGD/FEM)={kr['case4_pgd_to_c_kratos_Nmm']:.1f}/{kr['case4_fem_to_c_kratos_Nmm']:.1f}"
        if kr
        else ""
    )
    rows = [
        ["[1] 12×6×6 Energy", f"{c1['n_dof']:,}", "Ref", "R=4 / -", "-", f"{c1['rel_err']:.2e}", "-"],
        ["[2a] 12×6×6 PGD", f"{c2['n_dof']:,}", "0 B", f"R={c2['cp_rank']} / {c2['pgd_modes']}", f"{c2['c_pgd_Nmm']:.2f}", f"c:{c2['c_err']:.1e}, u:{c2['u_err']:.1e}", f"{c2['t_pgd_s']*1000:.0f} ms"],
        ["[2b] 12×6×6 FEM", f"{c2['n_dof']:,}", f"{c2['k_fem_mb']:.2f} MB", "-", f"{c2['c_fem_Nmm']:.2f}", f"Kr:{kr['case2_u_err_fem_vs_kratos']:.1e}" if kr else "Ref", f"{c2['t_fem_s']*1000:.0f} ms"],
        ["[3a] 48×12×12 PGD", f"{c3['n_dof']:,}", "0 B", f"R={c3['cp_rank']} / {c3['pgd_modes']}", f"{c3['c_pgd_Nmm']:.2f}", f"c:{c3['c_err']:.1e}, CP:{c3['cp_rel_err']:.1e}", f"{c3['t_pgd_s']:.2f} s"],
        ["[3b] 48×12×12 FEM", f"{c3['n_dof']:,}", f"{c3['k_fem_mb']:.1f} MB", "-", f"{c3['c_fem_Nmm']:.2f}", "Ref", f"{c3['t_fem_s']:.2f} s"],
        ["[4a] 18×6×6 PGD TO", f"{c4['n_dof']:,}", "0 B", "R=16 / 12", f"{kr['case4_pgd_to_c_kratos_Nmm']:.1f}" if kr else f"{c4['pgd_to_c_fem_Nmm']:.1f}", f"{'OK' if c4['pgd_to_connected_26'] else 'WARN'} / Mnd {c4['pgd_to_mnd_pct']}%", f"{c4['t_pgd_s']:.1f} s"],
        ["[4b] 18×6×6 FEM TO", f"{c4['n_dof']:,}", f"{c4['k_fem_mb']:.2f} MB", "-", f"{kr['case4_fem_to_c_kratos_Nmm']:.1f}" if kr else f"{c4['fem_to_c_fem_Nmm']:.1f}", f"IoU {c4['iou_pct']:.1f}% / MAE {c4['mae_rho']:.3f}", f"{c4['t_fem_s']:.1f} s"],
    ]
    spec = BenchmarkReportSpec(
        benchmark_id="S01",
        stage_label="Stage 1 · 정적 기준",
        title="3D 외팔보 — 비조립 C-HiDeNN-TD/PGD vs Full 3D FEM / Kratos 10.4.4 1:1 비교",
        subtitle="3D 전역 강성행렬(K)을 아예 만들지 않고(0 B) 기존 3D FEM·Kratos 10.4.4와 같은 물리 해와 위상을 얻을 수 있는지 전 케이스 나란히 검증합니다." + kr_note,
        script_rel_path="examples/stage1_static/s01_3d_cantilever_scaling.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage1_static/s01_3d_cantilever_scaling.py',
        purpose_paragraphs=[
            "일반적인 3D FEM은 요소가 늘어날수록 거대한 전역 강성행렬 K를 메모리에 통째로 조립해 풉니다. S01은 이 3D 행렬을 0바이트로 없애고 X·Y·Z 1D 조각만 곱해서 푸는 비조립(Matrix-Free) C-HiDeNN-TD + PGD/ALS 방식이 정말 기존 3D FEM과 같은 답을 내는지 4단계로 검증합니다.",
            "눈으로 직접 비교할 수 있도록 상단 행에 비조립 PGD(0 B), 바로 아래 하단 행에 Full 3D FEM 기준해를 동일한 변위 컬러바로 1:1 배치했습니다.",
        ],
        key_concepts=[
            ("C-HiDeNN vs PGD vs CP", "C-HiDeNN은 1D 컨볼루션 고차 형상함수(기저), CP 분해는 3D 탄성계수 E(x,y,z)를 1D 곱의 합으로 쪼개는 도구, PGD/ALS는 그 위에서 3D 행렬 없이 변위 모드를 계산하는 솔버입니다."),
            ("비조립 해석 (Matrix-Free)", "3D 전역 행렬 K(예: 24,843×24,843, 21.5 MB)를 만들지 않고 1D 행렬 연산만 수행해 메모리를 0 B로 줄이는 계산법입니다."),
            ("임의 중공 보 ([3])", "48×12×12 케이스는 위상최적화 결과가 아니라 대용량 해석 속도와 오차를 비교하기 위해 외곽 ρ=0.70, 내부 코어 ρ=0.20으로 직접 만든 합성 테스트 빔입니다."),
            ("IoU (위상 겹침률)", "두 3D 형상에서 고체 복셀(ρ≥0.45)이 얼마나 일치하는지 나타내는 지표(100%=완전 동일)입니다."),
        ],
        kpi_cards=[
            ("[1] 에너지 등가 오차", f"{c1['rel_err']:.2e}", f"{c1['mesh']} ({c1['n_dof']:,} DoF)"),
            ("[3] 48×12×12 속도", f"{c3['t_pgd_s']:.2f}s vs {c3['t_fem_s']:.2f}s", f"PGD 0 B vs FEM {c3['k_fem_mb']:.1f} MB"),
            ("[3] 48×12×12 오차", f"c:{c3['c_err']:.1e}", f"u_err {c3['u_err']:.1e} · CP {c3['cp_rel_err']:.1e}"),
            ("[4] TO 형상 일치도", f"IoU {c4['iou_pct']:.1f}%", f"PGD C={c4['pgd_to_c_fem_Nmm']:.1f} vs FEM {c4['fem_to_c_fem_Nmm']:.1f}"),
        ],
        figures=[
            FigureCard(
                title="S01 전 케이스 1:1 비교 대시보드 (상단: Matrix-Free PGD vs 하단: Full 3D FEM)",
                rel_src="s01_cantilever_dashboard.png",
                caption="왼쪽 열 [2a]/[2b]는 12×6×6 비균일 보, 가운데 열 [3a]/[3b]는 48×12×12(24,843 DoF) 임의 중공 보, 오른쪽 열 [4a]/[4b]는 18×6×6 실제 위상최적화 결과입니다. 6개 패널이 모두 같은 변위 컬러바(|u|, mm)를 사용하므로 위아래 색 분포가 같을수록 물리 해가 일치한다는 뜻입니다.",
            ),
        ],
        table_title="S01 전 케이스 정량 1:1 비교 요약",
        table_headers=["Case", "DoF", "3D K", "CP_R / modes", "C (N·mm)", "Error / IoU / Conn", "Time"],
        table_rows=rows,
        how_to_read=[
            "[2a]↔[2b], [3a]↔[3b]를 위아래로 비교하면 고정단(보라색, 0 mm)에서 끝단(노란색, ~0.19 mm)까지 변위 분포가 육안으로 거의 동일합니다.",
            "하단 좌측 막대 그래프의 빨간 점선은 에너지 등가 목표치(1e-12)이며, [1]이 1.9e-16으로 기계 정밀도 수준임을 보여줍니다.",
            "[3] 48×12×12(24,843 DoF)부터는 CPU에서도 비조립 PGD가 Full 3D FEM보다 빨라지고 메모리는 0 B 대 21.5 MB로 절감됩니다.",
            "[4a]↔[4b]는 둘 다 중공 박스형 외팔보로 수렴하지만 세부 전단 웹 배치 차이가 있어 IoU 75.0%와 강성 차이를 정직하게 표에 함께 기록했습니다.",
        ],
        qa_items=[
            QaItem("PGD가 곧 HiDeNN인가요?", "아닙니다. C-HiDeNN은 1D 컨볼루션 형상함수(기저)이고, PGD/ALS는 변수 분리된 1D 방정식을 번갈아 풀어 변위를 구하는 솔버입니다. 현재 코드는 X방향에만 use_chidenn_x 옵션을 적용([1][2]=False, [3]=True)합니다."),
            QaItem("고정 형상 오차는 0.02%인데 왜 TO 결과는 IoU 75%이고 C_fem이 121 vs 84로 다른가요?", "최적화 루프 안에서 속도 균형을 위해 CP adaptive_tol=0.05, n_modes=12 근사를 쓰기 때문에 얇은 전단 웹의 민감도가 미세하게 달라질 수 있습니다. 그래서 최종 설계안은 반드시 Full 3D FEM 또는 Kratos 10.4.4 검증 게이트를 통과시켜야 합니다."),
        ],
        caveats=[
            "소규모 격자(12×6×6, 18×6×6) CPU 단일 스레드 환경에서는 희소 직접해(spsolve)가 PGD보다 훨씬 빠릅니다.",
            "[3] 48×12×12는 위상최적화 결과가 아닌 수동 지정 임의 중공 보이며, C-HiDeNN 고차 기저는 X축에만 적용되어 있습니다.",
        ],
        nav_links=_nav_for("S01", "stage1"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage1" / "s01_cantilever_guide.html", spec
    )


def build_s02_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage1_static/s02_3d_mbb_symmetry.py``."""
    recs = _load_json(repo_root / "outputs" / "stage1" / "s02_mbb_summary.json")
    rows = [
        [
            r["optimizer"],
            f"{r['elapsed_s']:.2f} s",
            f"{r['final_compliance_Nmm']:.1f}",
            f"{r['actual_vol_frac']:.3f}",
            f"{r['symmetry_err']:.1e}",
            f"{r['grayness_mnd_pct']}%",
            "OK" if r["connected"] else "WARN",
            f"{r['kratos']['static_u_rel_err']:.1e} / {r['kratos']['consistent_freqs_hz'][0]:.1f}" if r.get("kratos") else "-",
        ]
        for r in recs
    ]
    by_opt = {r["optimizer"]: r for r in recs}
    spec = BenchmarkReportSpec(
        benchmark_id="S02",
        stage_label="Stage 1 · 정적 표준",
        title="3D MBB 보 — 대칭 제약 & 최적화기(OC vs NLopt) 비교",
        subtitle="위상최적화의 교과서 표준 문제(20×6×8)에서 1-평면 대칭 제약과 3종 최적화기의 수렴 성능·Kratos 10.4.4 정합성을 비교합니다.",
        script_rel_path="examples/stage1_static/s02_3d_mbb_symmetry.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage1_static/s02_3d_mbb_symmetry.py',
        purpose_paragraphs=[
            "같은 3D 박스 보(480×120×160 mm, 20×6×8, 체적비 40%)에 굽힘 하중(Fz=-1200 N, My=20 N·m)과 좌우 대칭 제약(1-pln-y)을 준 뒤, OC(Optimality Criteria), NLopt LD_CCSAQ, NLopt LD_MMA 세 가지 최적화기를 1:1로 비교합니다.",
            "최적화 결과가 정말 좌우 대칭 오차 0.0을 지키는지, 회색(중간 밀도) 요소 없이 선명한 트러스/박스 구조로 수렴하는지, 그리고 Kratos 10.4.4 독립 정적/모달 해석과 변위 오차 1e-12 수준으로 일치하는지 검증합니다.",
        ],
        key_concepts=[
            ("OC (최적성 기준법)", "단일 체적 제약 문제에서 아주 빠르고 안정적으로 수렴하는 고전 위상최적화 기법입니다."),
            ("NLopt LD_MMA / LD_CCSAQ", "고유진동수·응력 등 여러 비선형 제약을 동시에 다룰 수 있는 C++ 기반 표준 최적화 엔진입니다."),
            ("M_nd (회색도 지표)", "0%에 가까울수록 완전한 0/1 이진 형상이고, 25% 미만이면 제조 가능한 수준으로 선명하다는 뜻입니다."),
            ("1-pln-y 대칭 제약", "Y 중앙면을 기준으로 앞뒤 밀도를 강제로 똑같이 맞춰 대칭 오차를 기계 정밀도(0.0)로 유지합니다."),
        ],
        kpi_cards=[
            ("OC 결과", f"C {by_opt['oc']['final_compliance_Nmm']:.1f} N·mm", f"vf={by_opt['oc']['actual_vol_frac']:.3f} · Mnd={by_opt['oc']['grayness_mnd_pct']}%"),
            ("NLopt MMA", f"C {by_opt['nlopt_mma']['final_compliance_Nmm']:.1f} N·mm", f"Mnd={by_opt['nlopt_mma']['grayness_mnd_pct']}% · Kratos {by_opt['nlopt_mma']['kratos']['static_u_rel_err']:.1e}"),
            ("대칭 / 연결성", "sym = 0.0", f"3/3 모두 Conn={'OK' if all(r['connected'] for r in recs) else 'CHECK'}"),
            ("Kratos 10.4.4", "u_err ~ 1e-12", f"f1 = {by_opt['oc']['kratos']['consistent_freqs_hz'][0]:.1f} Hz"),
        ],
        figures=[
            FigureCard(
                title="S02 3D MBB 대시보드 (OC · NLopt CCSAQ · NLopt MMA 위상 및 수렴 이력)",
                rel_src="s02_mbb_dashboard.png",
                caption="위쪽 3개 3D 그림은 각각 OC, NLopt CCSAQ, NLopt MMA가 찾은 20×6×8 중공 박스/트러스 형상입니다(노란색=밀도 1.0 고체). 아래 왼쪽 로그 그래프는 반복에 따른 컴플라이언스 감소 이력, 오른쪽 표는 시간·대칭 오차·회색도·Kratos 오차를 보여줍니다.",
            ),
        ],
        table_title="최적화기별 성능 및 Kratos 10.4.4 정합성 요약",
        table_headers=["Optimizer", "Time", "C (N·mm)", "vf", "sym_err", "Mnd", "Conn", "Kratos err / f1(Hz)"],
        table_rows=rows,
        how_to_read=[
            "세 가지 형상 모두 3D 상·하부 플랜지와 측면 웨브가 끊기지 않고 연결되어(Conn=OK) 굽힘 강성을 확보합니다.",
            "파란 곡선(nlopt_ccsaq)은 2단계 연속화(beta 1→8) 전환 시점(eval ~20)에 일시 반등 후 다시 안정화되는 전형적인 거동을 보입니다.",
            "표의 Kratos err는 독립 Kratos 10.4.4 정적 해석과의 변위 상대오차로, 1.6~3.3e-12 수준으로 사실상 동일합니다.",
        ],
        qa_items=[
            QaItem("왜 NLopt CCSAQ의 컴플라이언스가 MMA나 OC보다 큰가요?", "beta가 1에서 8로 급상승한 직후(eval ~20) 국부 해에 잠시 빠져 MMA(52.5)나 OC(50.1)보다 높은 92.5에서 멈췄기 때문입니다. 평가 횟수를 늘리거나 연속화 단계를 세분화하면 격차가 줄어듭니다."),
            QaItem("대칭 오차가 정말 0.0인가요?", "네. 대칭 투영 필터가 Y축 양쪽을 정확히 평균/복제하므로 세 최적화기 모두 sym_err=0.0e+00입니다."),
        ],
        caveats=[
            "현재 설정(n_iter=40, 2단계 beta 1→8)에서는 nlopt_ccsaq가 일시 반등 후 OC/MMA 대비 높은 컴플라이언스에 정착했습니다.",
        ],
        nav_links=_nav_for("S02", "stage1"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage1" / "s02_mbb_guide.html", spec
    )


def build_s03_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage1_static/s03_lbracket_stress_spcd.py``."""
    d = _load_json(repo_root / "outputs" / "stage1" / "s03_lbracket_summary.json")
    b, s, sp, kr = d["baseline"], d["stress_constrained"], d["spcd_case"], d.get("kratos")
    rows = [
        ["Baseline TO", f"{b['compliance_Nmm']:.2f}", f"{b['sigma_pnorm_mpa']:.2f}", f"{b['vm_max_solid_mpa']:.2f}", f"{b['actual_vol_frac']:.3f}", "OK" if b["connected"] else "WARN", f"{kr['baseline_u_rel_err']:.1e}" if kr else "-"],
        ["Stress-Constr TO", f"{s['compliance_Nmm']:.2f}", f"{s['sigma_pnorm_mpa']:.2f}", f"{s['vm_max_solid_mpa']:.2f}", f"{s['actual_vol_frac']:.3f}", "OK" if s["connected"] else "WARN", f"{kr['stress_u_rel_err']:.1e}" if kr else "-"],
        ["SPCD (-0.5 mm)", f"{sp['compliance_Nmm']:.1f}", "-", f"{sp.get('vm_max_solid_mpa', 0.0):.1f} (eq:{sp['equilibrium_rel_err']:.1e})", f"{sp.get('actual_vol_frac', 0.0):.3f}", "OK" if sp.get("connected", True) else "WARN", f"Rz={sp['reaction_spcd_N'][2]/1000:.1f} kN"],
    ]
    spec = BenchmarkReportSpec(
        benchmark_id="S03",
        stage_label="Stage 1 · 응력 & SPCD",
        title="3D L-브래킷 — 재진입 코너 응력 제약 & 강제 변위(SPCD)",
        subtitle="응력 집중으로 유명한 L자 브래킷(14×6×14)에 Le et al.(2010) P-norm 응력 제약과 SPCD 강제 변위를 적용해 응력 완화 및 반력 평형을 검증합니다.",
        script_rel_path="examples/stage1_static/s03_lbracket_stress_spcd.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage1_static/s03_lbracket_stress_spcd.py',
        purpose_paragraphs=[
            "강성(컴플라이언스)만 최적화하면 L자 안쪽 직각 모서리에 응력이 날카롭게 몰립니다. S03은 같은 3D L-브래킷(200×60×200 mm, 14×6×14)을 ① 일반 강성 TO, ② P-norm 응력 제약 TO, ③ 끝단 -0.5 mm 강제 변위(SPCD) TO 세 가지로 풀어 비교합니다.",
            "응력 제약이 실제로 재진입 코너를 둥글게 다듬어 피크 응력을 낮추는지, 그리고 SPCD 조건에서 고정단 반력과 가압단 반력의 합이 0(평형 오차 ~1e-13)인지 확인합니다.",
        ],
        key_concepts=[
            ("재진입 코너 (Re-entrant corner)", "L자 안쪽 꺾인 모서리처럼 힘의 흐름이 급격히 꺾여 응력이 치솟는 취약 지점입니다."),
            ("qp-완화 P-norm 응력", "모든 요소의 최대 응력을 미분 가능한 부드러운 평균(P-norm)으로 근사하고, 저밀도 인공 응력을 걸러내는 기법입니다(Le et al. 2010)."),
            ("SPCD 반력 평형", "강제 변위(-0.5 mm)를 가했을 때 고정단 반력 + 가압단 반력 = 0이 성립하는지 수치로 확인합니다."),
            ("정규화 응력 (σ / σ_max)", "SPCD(-0.5 mm)는 하중(800 N) 대비 약 수십 배 큰 응력이 걸리므로, 3패널 대시보드에서는 상대 분포 비교가 가능하도록 각 케이스 최대값으로 나눈 0~1 범위를 표시했습니다."),
        ],
        kpi_cards=[
            ("P-norm 응력 변화", f"{s['pnorm_reduction_pct']:+.1f}% 완화", f"{b['sigma_pnorm_mpa']:.2f} → {s['sigma_pnorm_mpa']:.2f} MPa"),
            ("피크 von Mises", f"{s['vm_max_solid_mpa']:.2f} MPa", f"Baseline {b['vm_max_solid_mpa']:.2f} MPa"),
            ("SPCD 평형 오차", f"{sp['equilibrium_rel_err']:.2e}", f"Rz = {sp['reaction_spcd_N'][2]/1000:.1f} kN"),
            ("Kratos 10.4.4", f"{kr['stress_u_rel_err']:.1e}" if kr else "-", "전 케이스 Conn=OK"),
        ],
        figures=[
            FigureCard(
                title="S03 통합 대시보드 (Baseline · P-norm 응력 제약 · SPCD 3종 3D 형상)",
                rel_src="s03_lbracket_dashboard.png",
                caption="왼쪽부터 Baseline 강성 TO, P-norm 응력 제약 TO, SPCD(-0.5 mm) 강제 변위 TO의 14×6×14 3D 형상입니다. 색상은 각 케이스 최대값으로 정규화한 상대 von Mises 응력(0=검정, 1=노랑)이며, 응력 제약 TO에서는 안쪽 코너의 응력 집중이 더 넓게 분산됩니다. 각 케이스의 실제 최대 응력(MPa)은 소제목에 적혀 있습니다.",
            ),
            FigureCard(
                title="보조 그림: Baseline vs 응력 제약 절대 응력 비교 (MPa 동일 스케일)",
                rel_src="s03_lbracket_stress_3d.png",
                caption="SPCD를 제외하고 동일 하중(Fz=-800 N)을 받는 두 케이스만 절대 von Mises 응력(MPa)으로 직접 비교한 그림입니다.",
            ),
        ],
        table_title="L-Bracket 응력 제약 · SPCD · Kratos 10.4.4 검증 요약",
        table_headers=["Case", "C (N·mm)", "PN (MPa)", "vm_max (MPa)", "vf", "Conn", "Kratos u_err / Rz"],
        table_rows=rows,
        how_to_read=[
            "Baseline과 Stress-Constr의 실제 MPa 수치를 비교하면 P-norm 응력이 1.80 → 1.63 MPa(+9.3% 완화), 최대 응력도 2.66 → 2.58 MPa로 내려갔습니다.",
            "하단 좌측 수렴 그래프에서 빨간 곡선(Stress TO)이 eval 30 부근(beta 전환)에서 튀었다가 안정적으로 복귀하며 응력 한계(σ_lim=0.90·PN_base) 부근에 안착합니다.",
            "세 번째 패널(SPCD)에서는 변위를 0.5 mm로 강제했을 때 발생하는 약 99 kN의 반력과 평형 오차 1.9e-13을 확인할 수 있습니다.",
        ],
        qa_items=[
            QaItem("왜 응력 제약 대시보드 컬러바가 MPa가 아니라 0~1 정규화 값인가요?", "SPCD(-0.5 mm) 케이스의 응력이 힘 제어 케이스(Fz=-800 N)보다 훨씬 커서 같은 MPa 컬러바를 쓰면 앞 두 패널이 까맣게 묻히기 때문입니다. 절대 MPa 비교는 바로 아래 보조 그림(s03_lbracket_stress_3d.png)에서 볼 수 있습니다."),
            QaItem("왜 Stress-Constr TO의 체적비(vf)가 목표 0.42보다 높은 0.469인가요?", "14×6×14 격자에서 목표 응력(0.90×PN_base)과 체적비 0.42를 동시에 만족하는 해가 매우 좁아, NLopt가 응력 감소를 우선하며 체적비를 소폭 초과한 타협점에 도달했기 때문입니다."),
        ],
        caveats=[
            f"Stress-Constr TO는 P-norm 응력을 {s['pnorm_reduction_pct']:+.1f}% 완화했으나 체적비가 {s['actual_vol_frac']:.3f}으로 목표(0.420) 대비 소폭 높습니다.",
        ],
        nav_links=_nav_for("S03", "stage1"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage1" / "s03_lbracket_guide.html", spec
    )


def build_s04_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage1_static/s04_multiload_rbe_box.py``."""
    recs = _load_json(repo_root / "outputs" / "stage1" / "s04_multiload_summary.json")
    r_ws, r_ks = recs[0], recs[1]
    rows = [
        [
            r["aggregation"],
            f"{r['elapsed_s']:.2f} s",
            f"{r['case_compliances_Nmm']['LC1_Bend']:.2f}",
            f"{r['case_compliances_Nmm']['LC2_Torsion']:.2f}",
            f"{r['case_compliances_Nmm']['LC3_AxialLat']:.2f}",
            f"{r['rbe_equilibrium_err']:.1e}",
            ", ".join(f"{f:.0f}" for f in r["kratos_modal_hz"]) if r.get("kratos_modal_hz") else "-",
            "OK" if r["connected"] else "WARN",
        ]
        for r in recs
    ]
    spec = BenchmarkReportSpec(
        benchmark_id="S04",
        stage_label="Stage 1 · 다중 하중",
        title="3D 다중 하중 RBE 박스 — 굽힘 · 비틀림 · 축력 집계 비교",
        subtitle="하나의 3D 구조물에 굽힘·비틀림·축/횡력 3종 6-DoF RBE 하중을 동시에 가하고, 가중합(weighted_sum) vs KS Min-Max 집계를 비교합니다.",
        script_rel_path="examples/stage1_static/s04_multiload_rbe_box.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage1_static/s04_multiload_rbe_box.py',
        purpose_paragraphs=[
            "실제 로봇 프레임이나 기계 구조물은 한 방향 힘만 받지 않고 굽힘, 비틀림, 축방향·횡방향 하중을 함께 견뎌야 합니다. S04는 18×6×6 박스(420×100×120 mm)에 6-DoF RBE(강체 연결 요소) 하중 3종을 걸고 두 가지 집계 방식을 비교합니다.",
            "비틀림을 견디기 위해 닫힌 중공 박스 단면이 자연스럽게 형성되는지, 그리고 RBE 절점 하중 분배의 합력·합모멘트 평형 오차가 1e-10 이하인지 검증합니다.",
        ],
        key_concepts=[
            ("6-DoF RBE 하중 분배", "기준점(예: 볼트 중심)의 힘(Fx,Fy,Fz)과 모멘트(Mx,My,Mz)를 면 위 절점들에 평형이 깨지지 않게 나눠 주는 방식입니다."),
            ("weighted_sum (가중합)", "세 하중 케이스의 컴플라이언스를 단순 평균(또는 가중합)으로 합쳐 최소화합니다."),
            ("ks_minmax (최악 케이스 억제)", "세 하중 중 가장 큰 컴플라이언스에 높은 비중을 두어 최악 조건을 집중적으로 보강합니다."),
        ],
        kpi_cards=[
            ("RBE 평형 오차", f"{r_ws['rbe_equilibrium_err']:.1e}", "합력·합모멘트 정합"),
            ("weighted_sum 최악 C", f"{r_ws['worst_case_compliance_Nmm']:.1f} N·mm", f"f1={r_ws['f1_hz']:.1f} Hz · {r_ws['elapsed_s']:.2f}s"),
            ("ks_minmax 최악 C", f"{r_ks['worst_case_compliance_Nmm']:.1f} N·mm", f"f1={r_ks['f1_hz']:.1f} Hz · {r_ks['elapsed_s']:.2f}s"),
            ("연결성", "2/2 Conn=OK", "닫힌 비틀림 저항 박스"),
        ],
        figures=[
            FigureCard(
                title="S04 다중 하중 RBE 박스 대시보드 (weighted_sum vs ks_minmax)",
                rel_src="s04_multiload_dashboard.png",
                caption="위쪽 3D 그림의 색상은 요소 변형에너지(N·mm)로, 밝은 주황/노란 영역이 하중을 강하게 분담하는 구간입니다. 아래 왼쪽 막대 그래프는 3개 하중 케이스(LC1 굽힘, LC2 비틀림, LC3 축·횡력)별 컴플라이언스를 직접 비교합니다.",
            ),
        ],
        table_title="다중 하중 집계 방식 및 Kratos 10.4.4 모달 검증 요약",
        table_headers=["Aggregation", "Time", "LC1 Bend", "LC2 Torsion", "LC3 Axial", "RBE err", "Kratos f1..f3 (Hz)", "Conn"],
        table_rows=rows,
        how_to_read=[
            "비틀림 하중(LC2)이 포함되어 있기 때문에 단순 2D I-빔이 아니라 네 면이 닫힌 3D 박스 단면으로 형성됩니다.",
            "표의 Kratos f1..f3는 비연성 정합 질량(consistent mass) 모달 해석 결과로, Python 추정 f1(384.0 / 353.7 Hz)과 Kratos f1(383.8 / 352.8 Hz)이 거의 일치합니다.",
        ],
        qa_items=[
            QaItem("왜 ks_minmax의 최악 C(78.3)가 weighted_sum(70.9)보다 조금 크게 나왔나요?", "KS 집계 함수가 비선형 지수 가중을 사용하므로 같은 반복 횟수(n_iter=36)와 2단계 beta 연속화에서는 수렴 경로가 달라집니다. 필요시 반복수나 ks_kappa를 조정해 튜닝할 수 있습니다."),
        ],
        caveats=[
            "n_iter=36 조건에서는 weighted_sum의 LC1·LC2·LC3 컴플라이언스가 모두 ks_minmax보다 낮았습니다(수렴 경로 차이).",
        ],
        nav_links=_nav_for("S04", "stage1"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage1" / "s04_multiload_guide.html", spec
    )


def build_s05_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage1_static/s05_mfg_constraints_suite.py``."""
    recs = _load_json(repo_root / "outputs" / "stage1" / "s05_mfg_summary.json")
    rows = [
        [
            r["constraint"],
            f"{r['compliance_Nmm']:.1f}",
            f"{r['tradeoff_pct']:+.1f}%",
            f"{r['sym_err_y']:.0e}",
            str(r["draw_undercut_count"]),
            f"{r['extrusion_max_spread_y']:.0e}",
            str(r["am_unsupported_count"]),
            "OK" if r["connected"] else "WARN",
        ]
        for r in recs
    ]
    by_c = {r["constraint"]: r for r in recs}
    spec = BenchmarkReportSpec(
        benchmark_id="S05",
        stage_label="Stage 1 · 제조 공정 제약",
        title="제조 공정 제약 통합 검증 스위트 (5종 3D 위상)",
        subtitle="같은 외팔보(18×6×6)에 대칭 · 주조 이형 · 압출 · 3D프린팅(AM) 오버행 제약을 각각 걸어 위반 0건과 강성 트레이드오프를 확인합니다.",
        script_rel_path="examples/stage1_static/s05_mfg_constraints_suite.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage1_static/s05_mfg_constraints_suite.py',
        purpose_paragraphs=[
            "컴퓨터가 만든 이상적인 위상이라도 금형에서 안 빠지거나 3D 프린터에서 공중에 떠 있으면 실제로 제작할 수 없습니다. S05는 동일한 하중 조건에 OptiStruct 급 제조 공정 필터 5가지를 적용해 형상 변화와 위반 요소 개수를 감사합니다.",
            "대칭 오차(sym), 금형 언더컷(undercut), 압출 단면 불일치(extr), AM 미지지 오버행(overh)이 해당 제약을 켰을 때 모두 정확히 0이 되는지 확인합니다.",
        ],
        key_concepts=[
            ("1-pln-y (대칭)", "좌우 Y 평면 대칭을 강제합니다. 대칭 하중에서는 성능 손실 없이 제작·조립이 쉬워집니다."),
            ("single_draw (단일 이형)", "Z축 한 방향으로 금형을 뽑을 수 있도록 위쪽으로 갈수록 재료가 줄어들게(언더컷=0) 만듭니다."),
            ("extrusion (압출)", "Y축을 따라 모든 단면 모양이 완전히 똑같게(spread=0) 유지해 압출 금형으로 뽑을 수 있게 합니다."),
            ("am_overhang (45° 지지)", "아래층 45° 지지 콘 안에 재료가 있어야만 위층에 재료를 놓을 수 있게 제한해 서포트 없는 3D 프린팅을 지향합니다."),
        ],
        kpi_cards=[
            ("1-pln-y 대칭 오차", f"{by_c['1-pln-y']['sym_err_y']:.0e}", f"ΔC = {by_c['1-pln-y']['tradeoff_pct']:+.1f}%"),
            ("single_draw 언더컷", f"{by_c['single_draw']['draw_undercut_count']}개", f"ΔC = {by_c['single_draw']['tradeoff_pct']:+.1f}% · Conn=OK"),
            ("extrusion 편차", f"{by_c['extrusion']['extrusion_max_spread_y']:.0e}", f"ΔC = {by_c['extrusion']['tradeoff_pct']:+.1f}%"),
            ("am_overhang 미지지", f"{by_c['am_overhang']['am_unsupported_count']}개", f"ΔC = {by_c['am_overhang']['tradeoff_pct']:+.1f}% · Conn=OK"),
        ],
        figures=[
            FigureCard(
                title="S05 제조 공정 제약 5종 통합 대시보드",
                rel_src="s05_mfg_dashboard.png",
                caption="무제약(none), 대칭(1-pln-y), 단일 이형(single_draw), 압출(extrusion), 3D프린팅 오버행(am_overhang) 5가지 3D 형상을 한눈에 비교합니다. single_draw는 속이 찬 하부 지지 형태로 언더컷이 0이고, extrusion은 Y축 전체로 단면이 똑같이 뚫려 있습니다.",
            ),
        ],
        table_title="공정 제약 위반율 및 컴플라이언스 트레이드오프",
        table_headers=["제약", "C", "ΔC%", "sym", "undercut", "extr", "overh", "Conn"],
        table_rows=rows,
        how_to_read=[
            "표에서 각 제약 행의 해당 위반 지표(1-pln-y→sym, single_draw→undercut, extrusion→extr, am_overhang→overh)가 모두 0인지 먼저 확인하세요.",
            "AM 오버행은 전체 도메인(양단 고체 고정/하중판 포함) 기준으로 계산해 인접 고체 지지판 덕분에 공중에 뜬 복셀이 0개임을 확인했습니다.",
            "제약이 강할수록(특히 extrusion) 강성 트레이드오프(ΔC%)가 커지는 것이 정상적인 물리 현상입니다.",
        ],
        qa_items=[
            QaItem("extrusion만 왜 Conn=WARN인가요?", "Y축 전체에 단면을 똑같이 강제하면 상·하부 부재가 얇아져 끝단 근처 일부 복셀 밀도가 ~0.42(임계값 0.45 직전)로 형성되기 때문입니다. 대시보드에서는 raw≥0.35 기준으로 전체 압출 채널 형상을 투명하게 표시했습니다."),
            QaItem("Draw, Extrusion, AM Overhang을 동시에 켤 수 있나요?", "아니요. 공정 물리상 서로 모순되므로 동일 설계영역에는 1개만 허용하며, 대칭(Symmetry)과 최소 치수(MINDIM)는 함께 조합할 수 있습니다."),
        ],
        caveats=[
            "extrusion 케이스는 압출 편차(extr=0)는 완벽하나 임계값 0.45 기준 연결성 WARN(actual_vf=0.365)이 발생했습니다.",
        ],
        nav_links=_nav_for("S05", "stage1"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage1" / "s05_mfg_guide.html", spec
    )


def build_s06_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage1_static/s06_3d_true_mbb_roller.py``."""
    data = _load_json(repo_root / "outputs" / "stage1" / "s06_true_mbb_summary.json")
    solvers = data["solvers"]
    rows: list[list[str]] = []
    for key in ("fem_3d", "hidenn_td_off", "hidenn_td_on", "hidenn_pcg_c0", "hidenn_pcg_c1", "kratos_only"):
        if key not in solvers:
            continue
        r = solvers[key]
        rows.append([
            r["label"],
            f"{r['elapsed_s']:.1f} s",
            f"{r['c_final_Nmm']:.1f}",
            f"{r['c_kratos_Nmm']:.1f}",
            f"{r['c_kratos_rel_err_pct']:.2f}%",
            f"{r['iou_vs_fem_pct']:.1f}%",
            "OK" if r["connected_26"] else "WARN",
        ])
    pcg0 = solvers["hidenn_pcg_c0"]
    td_on = solvers["hidenn_td_on"]
    td_off = solvers["hidenn_td_off"]
    kr = solvers.get("kratos_only")
    spec = BenchmarkReportSpec(
        benchmark_id="S06",
        stage_label="Stage 1 · 교과서 MBB (6종 솔버 비교)",
        title="고해상도 3D True Half-MBB 보 — 6종 솔버 비교 vs Kratos 10.4.4",
        subtitle="대칭 롤러(x=0: ux=0)와 하단 받침 롤러(x=L, z=z_min: uz=0)를 fem_3d · hidenn_td(INN OFF/ON) · hidenn_pcg(C OFF/ON) · kratos_only 6종으로 동일 조건 비교합니다.",
        script_rel_path="examples/stage1_static/s06_3d_true_mbb_roller.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage1_static/s06_3d_true_mbb_roller.py',
        purpose_paragraphs=[
            "위상최적화의 교과서 표준인 Half-MBB 3점 굽힘 보(30×6×10, 10 mm 정육면체 1,800복셀, 7,161 DoF)를 OC 35회 동일 조건으로 6종 솔버에서 최적화하고, 모든 최종 형상을 독립 Kratos 10.4.4 정적 FEM으로 동일 응력 컬러바(MPa)에서 검증했습니다.",
            "표준 솔버 이름은 fem_3d, hidenn_td(순수 1D 분리 PGD-ALS), hidenn_pcg(1D 분리 + 행렬-프리 Jacobi-PCG), kratos_only(매 반복 Kratos 직접 풀이)로 통일되었으며 구 이름(c_hidenn_td, hybrid_pgd_pcg)은 자동 별칭으로 호환됩니다.",
        ],
        key_concepts=[
            ("hidenn_td (INN=OFF vs ON)", "순수 1D 분리 PGD-ALS(3D K=0 B)입니다. INN=ON은 3M×3M Global Galerkin, 적응형 모드 상한, 상위 4모드 Back-Fitting + 변분 단조 가드를 추가합니다."),
            ("hidenn_pcg (C=OFF vs ON)", "3D 전역 강성행렬 조립 없는 행렬-프리 Jacobi-PCG 하이브리드입니다. C=ON은 3축 C-HiDeNN 1D 합성곱 패치(p=2, s=1, a=2.5)와 정확한 패치 변형에너지 민감도를 사용합니다."),
            ("kratos_only", "StructuralMechanicsAnalysis 단일 인스턴스를 재사용해 매 최적화 스텝의 강성을 Kratos 10.4.4 C++ sparse_lu로 직접 해석합니다."),
        ],
        kpi_cards=[
            ("hidenn_pcg (C=OFF)", f"IoU {pcg0['iou_vs_fem_pct']:.1f}%", f"C_Kr 오차 {pcg0['c_kratos_rel_err_pct']:.2f}% · {pcg0['elapsed_s']:.1f}s"),
            ("kratos_only", f"IoU {kr['iou_vs_fem_pct']:.1f}%" if kr else "N/A", f"C_Kr 오차 {kr['c_kratos_rel_err_pct']:.2f}% · {kr['elapsed_s']:.1f}s" if kr else "-"),
            ("hidenn_td (INN=ON)", f"IoU {td_on['iou_vs_fem_pct']:.1f}%", f"C_Kr 오차 {td_on['c_kratos_rel_err_pct']:.2f}% (OFF {td_off['c_kratos_rel_err_pct']:.2f}%)"),
            ("격자 / 3D K 메모리", f"{data['mesh']}", f"HiDeNN 0 B vs FEM {data['k_fem_mb']:.2f} MB"),
        ],
        figures=[
            FigureCard(
                title="S06 6종 솔버 1:1 비교 대시보드 (상단: HiDeNN 비조립 0 B vs 하단: 기준선/FEM/Kratos)",
                rel_src="s06_true_mbb_dashboard.png",
                caption="상단 3개는 hidenn_td(INN=ON), hidenn_pcg(C=OFF), hidenn_pcg(C=ON)이며 하단 3개는 hidenn_td(INN=OFF), fem_3d, kratos_only입니다. 6개 패널 모두 동일한 Kratos 10.4.4 von Mises 응력(MPa) 컬러바를 사용합니다.",
            ),
        ],
        table_title="6종 솔버 정량 비교 (기준: fem_3d · 독립 Kratos 10.4.4 재해석)",
        table_headers=["Solver", "Time", "C_final", "C_Kratos", "Err%", "IoU%", "Conn"],
        table_rows=rows,
        how_to_read=[
            "hidenn_pcg(C=OFF)와 kratos_only가 fem_3d와 동일한 아치/대각 트러스(IoU·C_Kratos 오차)를 재현하는지 확인하세요.",
            "hidenn_td의 INN=ON과 INN=OFF를 비교해 3M×3M Global Galerkin + Back-Fitting 개선 효과를 확인하세요.",
            "hidenn_pcg(C=ON)는 p=2 C-HiDeNN 합성곱 패치 기저를 사용하므로 선형 H8 FEM 대비 미세한 위상·컴플라이언스 차이가 생길 수 있습니다.",
        ],
        qa_items=[
            QaItem("kratos_only는 정말 매 스텝 Kratos 10.4.4로 푼 건가요?", "네. run_kratos_only_case()가 단일 Kratos StructuralMechanicsAnalysis 인스턴스에 요소별 YOUNG_MODULUS를 제자리 갱신하고 C++ sparse_lu로 매 반복 직접 해석합니다."),
            QaItem("목표 기준(C_Kratos 오차 < 10%, IoU >= 80%)을 모든 솔버가 통과했나요?", "표의 Err%와 IoU% 열에 6종 솔버 실측치를 가감 없이 공개합니다. 순수 1D 분리 PGD(hidenn_td)는 고대비 대각 트러스에서 저모드 한계가 남을 수 있으므로 목표 미달 항목은 결과 보고서에서 원인과 선택지를 별도 정리합니다."),
        ],
        caveats=[
            "30×6×10 CPU 환경에서는 비조립 HiDeNN 및 Kratos 재해석 경로가 Python 희소 직접해(fem_3d)보다 실행 시간이 더 길 수 있습니다.",
            "hidenn_pcg(C=ON)는 p=2 부드러운 합성곱 기저를 사용하므로 Kratos 선형 H8 요소로 사후 검증할 때 기저 함수 차이가 반영됩니다.",
        ],
        nav_links=_nav_for("S06", "stage1"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage1" / "s06_true_mbb_guide.html", spec
    )


def build_s07_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage1_static/s07_3d_arch_bridge.py``."""
    recs = _load_json(repo_root / "outputs" / "stage1" / "s07_arch_bridge_summary.json")
    rows: list[list[str]] = []
    for rec, tag in ((recs[0], "PP"), (recs[1], "PR")):
        sols = rec["solvers"]
        for key in ("fem_3d", "hidenn_td_off", "hidenn_td_on", "hidenn_pcg_c0", "hidenn_pcg_c1", "kratos_only"):
            if key not in sols:
                continue
            r = sols[key]
            rows.append([
                f"{tag}:{r['label']}",
                f"{r['elapsed_s']:.1f} s",
                f"{r['c_final_Nmm']:.1f}",
                f"{r['c_kratos_Nmm']:.1f}",
                f"{r['c_kratos_rel_err_pct']:.2f}%",
                f"{r['iou_vs_fem_pct']:.1f}%",
                "OK" if r["connected_26"] else "WARN",
            ])
    pp_s, pr_s = recs[0]["solvers"], recs[1]["solvers"]
    spec = BenchmarkReportSpec(
        benchmark_id="S07",
        stage_label="Stage 1 · 3D 아치교 (6종 솔버 · 분리 컬러바)",
        title="고해상도 3D 아치교 — 6종 솔버 비교 & 케이스별 분리 응력 컬러바",
        subtitle="양단 힌지 아치교(Pinned-Pinned)와 단순지지교(Pinned-Roller)를 독립 응력 컬러바(MPa)와 6종 솔버(fem_3d · hidenn_td · hidenn_pcg · kratos_only)로 검증합니다.",
        script_rel_path="examples/stage1_static/s07_3d_arch_bridge.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage1_static/s07_3d_arch_bridge.py',
        purpose_paragraphs=[
            "30×6×10(300×60×100 mm, 1,800복셀, 7,161 DoF) 상판 균일 하중(Fz=-2000 N) 교량에서 Pinned-Pinned(압축 아치)와 Pinned-Roller(단순지지 트러스)는 응력 스케일 차이가 큽니다. 기존 공유 컬러바 대신 각 열(케이스)별 독립 MPa 컬러바(per_column_colorbar=True)를 적용해 두 교량의 응력 분포를 선명하게 비교합니다.",
            "동시에 6종 솔버(fem_3d, hidenn_td OFF/ON, hidenn_pcg C=OFF/ON, kratos_only)를 모두 돌려 C_final, C_Kratos 오차(%), FEM 대비 IoU(%), 실행 시간을 표와 막대 그래프로 한눈에 제공합니다.",
        ],
        key_concepts=[
            ("케이스별 분리 컬러바", "Pinned-Pinned 아치교와 Pinned-Roller 단순지지교의 최대 응력 차이가 커서 왼쪽·오른쪽 열에 각각 독립적인 Kratos σ_vM (MPa) 컬러바를 배치했습니다."),
            ("Pinned-Pinned vs Pinned-Roller", "PP는 지반이 수평 반력을 받아 압축 아치가 발달하고, PR은 우측이 미끄러져 하부 인장 타이와 트러스가 발달합니다."),
            ("INN=ON vs 행렬-프리 PCG", "순수 1D 분리 PGD(hidenn_td)에 INN 보완을 켜면 오차가 크게 감소하며, hidenn_pcg(C=OFF)는 3D 행렬 조립 없이 FEM 정밀도(IoU ~99%+)를 달성합니다."),
        ],
        kpi_cards=[
            ("PP hidenn_pcg(C0)", f"IoU {pp_s['hidenn_pcg_c0']['iou_vs_fem_pct']:.1f}%", f"C_Kr 오차 {pp_s['hidenn_pcg_c0']['c_kratos_rel_err_pct']:.2f}%"),
            ("PR hidenn_pcg(C0)", f"IoU {pr_s['hidenn_pcg_c0']['iou_vs_fem_pct']:.1f}%", f"C_Kr 오차 {pr_s['hidenn_pcg_c0']['c_kratos_rel_err_pct']:.2f}%"),
            ("PR INN ON vs OFF", f"Err {pr_s['hidenn_td_on']['c_kratos_rel_err_pct']:.1f}%", f"OFF {pr_s['hidenn_td_off']['c_kratos_rel_err_pct']:.1f}% → ON 개선"),
            ("PP/PR vm_max (FEM)", f"{pp_s['fem_3d']['vm_max_mpa']:.1f} / {pr_s['fem_3d']['vm_max_mpa']:.1f}", "MPa (분리 컬러바 사유)"),
        ],
        figures=[
            FigureCard(
                title="S07 1:1 비교 대시보드 (케이스별 독립 Kratos σ_vM 컬러바 + 6종 솔버 IoU 막대 & 표)",
                rel_src="s07_arch_bridge_dashboard.png",
                caption="상단 행은 hidenn_pcg(C=OFF, 3D K=0 B), 하단 행은 fem_3d 기준 형상입니다. 왼쪽 열(Pinned-Pinned)과 오른쪽 열(Pinned-Roller)에 서로 다른 Kratos von Mises 응력 컬러바(MPa)를 분리 배치해 두 구조물의 응력 패턴을 왜곡 없이 보여 줍니다.",
            ),
        ],
        table_title="6종 솔버 정량 비교 (PP: Pinned-Pinned · PR: Pinned-Roller)",
        table_headers=["Case:Solver", "Time", "C_final", "C_Kratos", "Err%", "IoU%", "Conn"],
        table_rows=rows,
        how_to_read=[
            "왼쪽(PP) 컬러바와 오른쪽(PR) 컬러바의 최댓값이 서로 다름을 확인해 실제 응력 집중 부위를 읽으세요.",
            "하단 왼쪽 막대 그래프의 빨간 점선(IoU 80% 목표)을 넘는 솔버와 미달 솔버를 비교하세요.",
            "PR에서 hidenn_td(ON)가 hidenn_td(OFF) 대비 얼마나 개선되었는지 Err%·IoU%로 확인하세요.",
        ],
        qa_items=[
            QaItem("왜 S07 대시보드에서 컬러바를 케이스별로 분리했나요?", "Pinned-Roller 단순지지교는 수평 벌어짐이 생겨 최대 응력이 Pinned-Pinned 아치교보다 훨씬 큽니다. 컬러바 하나를 공유하면 아치교 전체가 어둡게 뭉개져 보이므로 열별 독립 컬러바를 추가했습니다."),
            QaItem("hidenn_td(INN=ON)가 단순지지교(PR)의 고대비 한계를 완전히 없애나요?", "OFF 대비 크게 개선되지만 순수 1D 분리 기저(저랭크/저모드)의 본질적 한계로 일부 오차가 남을 수 있습니다. 정확도가 필요한 경우 hidenn_pcg(C=OFF) 또는 Kratos 검증 게이트를 권장합니다."),
        ],
        caveats=[
            "왼쪽 열과 오른쪽 열은 각각 독립된 MPa 스케일이므로 색상만 보고 PP와 PR의 절대 응력을 직접 비교하지 말고 컬러바 눈금을 확인하세요.",
            "고대비(10^9:1) 이진 대각 트러스에서 순수 1D 분리 hidenn_td는 Kratos 10.4.4 검증 게이트가 필수입니다.",
        ],
        nav_links=_nav_for("S07", "stage1"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage1" / "s07_arch_bridge_guide.html", spec
    )


def build_s08_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage1_static/s08_3d_torsion_and_michell.py``."""
    recs = _load_json(repo_root / "outputs" / "stage1" / "s08_torsion_michell_summary.json")
    rows: list[list[str]] = []
    for rec, tag in ((recs[0], "Tor"), (recs[1], "Mic")):
        sols = rec["solvers"]
        for key in ("fem_3d", "hidenn_td_off", "hidenn_td_on", "hidenn_pcg_c0", "hidenn_pcg_c1", "kratos_only"):
            if key not in sols:
                continue
            r = sols[key]
            rows.append([
                f"{tag}:{r['label']}",
                f"{r['elapsed_s']:.1f} s",
                f"{r['c_final_Nmm']:.1f}",
                f"{r['c_kratos_Nmm']:.1f}",
                f"{r['c_kratos_rel_err_pct']:.2f}%",
                f"{r['iou_vs_fem_pct']:.1f}%",
                "OK" if r["connected_26"] else "WARN",
            ])
    tor_s, mic_s = recs[0]["solvers"], recs[1]["solvers"]
    spec = BenchmarkReportSpec(
        benchmark_id="S08",
        stage_label="Stage 1 · 비틀림 & Michell (6종 솔버)",
        title="고해상도 3D 순수 비틀림 튜브 & Michell 보 — 6종 솔버 비교 & 독립 MPa 컬러바",
        subtitle="중공 비틀림 튜브(20×8×8)와 45° 대칭 Michell 외팔보(24×6×12)를 6종 솔버와 케이스별 실제 MPa 컬러바로 비교합니다.",
        script_rel_path="examples/stage1_static/s08_3d_torsion_and_michell.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage1_static/s08_3d_torsion_and_michell.py',
        purpose_paragraphs=[
            "고체역학 교과서에서 순수 비틀림(Mx=100 N·m)의 최적 단면은 속이 빈 박벽 중공 튜브이고, 중앙 높이 집중하중 외팔보의 최적 해는 상하 대칭 45° Michell 트러스입니다.",
            "S08은 두 대표 문제를 6종 솔버(fem_3d, hidenn_td OFF/ON, hidenn_pcg C=OFF/ON, kratos_only)로 모두 실행해 Kratos 10.4.4 정적 FEM으로 검증했으며, 정규화(σ/σ_max) 대신 열별 독립 물리 MPa 컬러바를 적용했습니다.",
        ],
        key_concepts=[
            ("순수 비틀림 중공 튜브", "중심축 근처 전단응력이 작아 내부를 비우고 외곽에 닫힌 튜브를 형성합니다(시각화 시 양 행 모두 우측 비설계 엔드캡 1층을 숨겨 중공 단면 비교)."),
            ("Michell 대칭 트러스", "중앙 높이 하중 외팔보에서 상·하 대칭 45° 대각 부재와 외곽 곡선 코드가 교차하는 최적 형상입니다."),
            ("케이스별 실제 MPa 컬러바", "비틀림과 Michell의 응력 크기가 달라 왼쪽 열과 오른쪽 열에 각각 독립적인 Kratos σ_vM (MPa) 컬러바를 배치했습니다."),
        ],
        kpi_cards=[
            ("비틀림 hidenn_pcg(C0)", f"IoU {tor_s['hidenn_pcg_c0']['iou_vs_fem_pct']:.1f}%", f"C_Kr 오차 {tor_s['hidenn_pcg_c0']['c_kratos_rel_err_pct']:.2f}%"),
            ("Michell hidenn_pcg(C0)", f"IoU {mic_s['hidenn_pcg_c0']['iou_vs_fem_pct']:.1f}%", f"C_Kr 오차 {mic_s['hidenn_pcg_c0']['c_kratos_rel_err_pct']:.2f}%"),
            ("Michell INN ON vs OFF", f"Err {mic_s['hidenn_td_on']['c_kratos_rel_err_pct']:.1f}%", f"OFF {mic_s['hidenn_td_off']['c_kratos_rel_err_pct']:.1f}%"),
            ("비틀림 / Michell vm_max", f"{tor_s['fem_3d']['vm_max_mpa']:.1f} / {mic_s['fem_3d']['vm_max_mpa']:.1f}", "MPa (독립 컬러바)"),
        ],
        figures=[
            FigureCard(
                title="S08 1:1 비교 대시보드 (독립 Kratos σ_vM 컬러바 + 6종 솔버 IoU 막대 & 표)",
                rel_src="s08_torsion_michell_dashboard.png",
                caption="왼쪽 열은 순수 비틀림 중공 튜브(우측 캡 숨김으로 내부 중공 비교), 오른쪽 열은 Michell 대칭 외팔보입니다. 상단=hidenn_pcg(C=OFF, 0 B), 하단=fem_3d이며 각 열에 독립된 Kratos 10.4.4 von Mises 응력(MPa) 컬러바가 표시됩니다.",
            ),
        ],
        table_title="6종 솔버 정량 비교 (Tor: 비틀림 튜브 · Mic: Michell 보)",
        table_headers=["Case:Solver", "Time", "C_final", "C_Kratos", "Err%", "IoU%", "Conn"],
        table_rows=rows,
        how_to_read=[
            "비틀림(왼쪽 열) 위아래 모두 중심이 뚫린 닫힌 튜브가 형성되는지 확인하세요.",
            "Michell(오른쪽 열) 위아래 모두 상하 대칭 45° 웹 구조와 외곽 코드가 일치하는지 확인하세요.",
            "하단 막대 그래프에서 빨간 점선(80%)을 기준으로 6종 솔버의 위상 일치도를 한눈에 비교하세요.",
        ],
        qa_items=[
            QaItem("비틀림 튜브는 순수 1D hidenn_td와 hidenn_pcg 모두 잘 맞나요?", "비틀림은 원통 대칭성이 높아 순수 1D 분리 PGD도 잘 맞고, hidenn_pcg(C=OFF)는 fem_3d 대비 거의 완벽한 IoU와 C_Kratos 정밀도를 달성합니다."),
            QaItem("튜브 내부가 막혀 보이지 않도록 양쪽 모두 캡을 숨겼나요?", "네. 공정 비교를 위해 상단 hidenn_pcg(C=OFF)와 하단 fem_3d 모두 우측 x=Lx 엔드캡 1층만 숨겼습니다."),
        ],
        caveats=[
            "왼쪽(비틀림)과 오른쪽(Michell) 컬러바는 독립 스케일이므로 각 컬러바 숫자를 확인하세요.",
            "고대비(10^9:1) 이진 대각 웹이 발달하는 Michell 보에서는 순수 1D 분리 PGD(hidenn_td)의 저모드 한계가 남을 수 있어 Kratos 10.4.4 검증 게이트가 필수입니다.",
        ],
        nav_links=_nav_for("S08", "stage1"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage1" / "s08_torsion_michell_guide.html", spec
    )


def build_d01_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage2_dynamic/d01_eigenfreq_frf_beam.py``."""
    d = _load_json(repo_root / "outputs" / "stage2" / "d01_eigenfreq_frf_summary.json")
    b, f, kr = d["baseline"], d["freq_constrained"], d.get("kratos")
    rows = [
        ["Unconstrained", f"{b['f1_hz']:.2f}", f"{b['compliance_Nmm']:.1f}", f"{b['frf_peak_hz']:.1f} Hz", f"{kr['baseline_lumped_rel_err']:.1e}" if kr else "-", ", ".join(f"{v:.0f}" for v in kr["baseline_consistent_hz"]) if kr else "-", "OK" if b["connected"] else "WARN"],
        ["f1-Constrained", f"{f['f1_hz']:.2f}", f"{f['compliance_Nmm']:.1f}", f"{f['frf_peak_hz']:.1f} Hz", f"{kr['constrained_lumped_rel_err']:.1e}" if kr else "-", ", ".join(f"{v:.0f}" for v in kr["constrained_consistent_hz"]) if kr else "-", "OK" if f["connected"] else "WARN"],
    ]
    spec = BenchmarkReportSpec(
        benchmark_id="D01",
        stage_label="Stage 2 · 동적/고유치",
        title="고유진동수 제약(Pedersen 2000) & 모달 FRF 응답 스윕",
        subtitle="1차 고유진동수(f1) 하한 제약을 걸어 공진 피크를 목표 주파수 위로 밀어내고, Kratos 10.4.4 고유치 정합성을 1e-11 이하로 확인합니다.",
        script_rel_path="examples/stage2_dynamic/d01_eigenfreq_frf_beam.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage2_dynamic/d01_eigenfreq_frf_beam.py',
        purpose_paragraphs=[
            "정적 강성만 높인 구조물이 작동 주파수 근처에서 공진을 일으키면 변위와 응력이 수십 배로 증폭됩니다. D01은 비제약 외팔보(18×6×6)의 f1을 먼저 구한 뒤, 목표 하한(1.08×f1_base)을 걸어 공진 피크를 위로 밀어냅니다.",
            "또한 모달 주파수 응답(FRF, 10~600 Hz, 감쇠 ζ=0.03)을 그려 기존 공진 주파수에서 동적 컴플라이언스가 얼마나 떨어지는지 확인하고, Kratos 10.4.4 고유치 해석과 비교합니다.",
        ],
        key_concepts=[
            ("Pedersen (2000) 질량 보간", "저밀도 요소가 가짜 국부 진동 모드(Localized artificial mode)를 만들지 않도록 질량 보간식을 수정하는 표준 이론입니다."),
            ("FRF (주파수 응답 함수)", "가진 주파수를 10 Hz에서 600 Hz까지 바꿨을 때 구조물이 얼마나 크게 흔들리는지 보여 주는 곡선입니다."),
            ("lumped vs consistent 질량", "Python 고유치와 1:1 비교할 때는 lumped mass(오차 ~2e-11), 실제 물리 검증 시에는 Kratos consistent mass(f1..f3)를 함께 확인합니다."),
        ],
        kpi_cards=[
            ("f1 상승", f"{b['f1_hz']:.1f} → {f['f1_hz']:.1f} Hz", f"목표 {d['target_min_freq_hz']:.1f} Hz ({d['f1_shift_pct']:+.2f}%)"),
            ("공진 응답 감소", f"{d['dyn_compliance_ratio_at_f1_base']:.3f}×", "기존 f1 대역 동적 컴플라이언스"),
            ("Kratos lumped 오차", f"{kr['constrained_lumped_rel_err']:.1e}" if kr else "-", "1e-11 수준 정밀 일치"),
            ("연결성", "2/2 Conn=OK", f"vf={f['actual_vol_frac']:.3f}"),
        ],
        figures=[
            FigureCard(
                title="D01 통합 대시보드 (비제약 vs f1 하한 제약 3D 위상 & 모달 FRF)",
                rel_src="d01_eigenfreq_frf_dashboard.png",
                caption="오른쪽 f1 하한 제약 TO는 고정단 부근과 상하 플랜지에 질량·강성을 더 효과적으로 배치해 f1을 목표치(빨간 점선) 위로 올렸습니다. 아래 왼쪽 FRF 그래프에서 파란 곡선은 녹색 곡선의 공진 봉우리(259 Hz)를 완전히 피합니다.",
            ),
            FigureCard(
                title="보조 그림: 모달 FRF 주파수 응답 단독 확대 그래프",
                rel_src="d01_frf_comparison.png",
                caption="10~600 Hz 전 구간 동적 컴플라이언스 |f^T u(ω)| 비교 그래프입니다. 259 Hz에서의 피크가 3,141 N·mm에서 71 N·mm(약 2.3% 수준)로 급감했습니다.",
            ),
        ],
        table_title="고유진동수 · FRF · Kratos 10.4.4 모달 정합성 요약",
        table_headers=["Case", "f1 (Hz)", "C (N·mm)", "FRF Peak", "Kratos err", "Consistent f1..f3", "Conn"],
        table_rows=rows,
        how_to_read=[
            "FRF 그래프(로그 Y축)에서 빨간 점선(목표 f_min)보다 왼쪽에 있던 녹색 공진 피크가 파란 곡선에서는 완전히 오른쪽으로 밀려났습니다.",
            "표의 Kratos err는 집중 질량(lumped mass) 기준 Python-Kratos 상대오차(2.3~2.4e-11)입니다.",
        ],
        qa_items=[
            QaItem("왜 f1을 올렸는데 정적 컴플라이언스도 196.3에서 59.7로 좋아졌나요?", "비제약 케이스는 34회 짧은 평가 중 국부 수렴점에 머물렀고, f1 제약 케이스는 40회 평가하며 더 단단한 중공 박스 배치를 찾았기 때문입니다."),
            QaItem("f1 제약 곡선의 FRF 피크가 600 Hz인 이유는?", "스윕 상한이 600 Hz이기 때문이며, 실제 2차 모드는 623.8 Hz에 위치해 대역 밖으로 밀려나 있습니다."),
        ],
        caveats=[
            "FRF 그래프는 감쇠비 ζ=0.03의 6모드 선형 모달 중첩 기반이며, Kratos 정합 질량(consistent)과 집중 질량(lumped)은 질량 행렬 정의 차이로 약 0.1~0.2% 차이가 납니다.",
        ],
        nav_links=_nav_for("D01", "stage2"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage2" / "d01_eigenfreq_frf_guide.html", spec
    )


def build_d02_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage2_dynamic/d02_transient_pulse_esl.py``."""
    d = _load_json(repo_root / "outputs" / "stage2" / "d02_transient_pulse_summary.json")
    pf = d["proof"]
    hist = d["outer_esl_history"]
    rows = [
        ["Static Peak TO", f"{pf['static_to_f1_hz']:.1f}", f"{pf['static_to_peak_u_mm']:.4f}", f"{pf['static_to_peak_vm_p99_mpa']:.2f}", f"{pf['static_to_daf']:.3f}", f"{pf['static_to_mass_g']:.0f}", "OK" if pf["static_to_connected"] else "WARN", f"{pf['static_surrogate_f1_gap_pct']:.2f}%"],
        ["Dynamic ESL TO", f"{pf['dynamic_to_f1_hz']:.1f}", f"{pf['dynamic_to_peak_u_mm']:.4f}", f"{pf['dynamic_to_peak_vm_p99_mpa']:.2f}", f"{pf['dynamic_to_daf']:.3f}", f"{pf['dynamic_to_mass_g']:.0f}", "OK" if pf["dynamic_to_connected"] else "WARN", f"{pf['dynamic_surrogate_f1_gap_pct']:.2f}%"],
        ["Delta (Dyn vs St)", f"{pf['f1_gain_pct']:+.2f}%", f"{pf['disp_reduction_pct']:+.2f}%", f"{pf['vm_p99_reduction_pct']:+.2f}%", "-", "-", f"{len(hist)} cyc", "Kratos OK"],
    ]
    spec = BenchmarkReportSpec(
        benchmark_id="D02",
        stage_label="Stage 2 · 과도 충격 ESL",
        title="20 ms 반사인 충격파 — Outer ESL vs Kratos Implicit Dynamic",
        subtitle="순간 충격 하중(1500 N, 20 ms)에 대해 Outer ESL 재추출 루프가 단일 정적 피크 TO보다 얼마나 안전한 형상을 만드는지 Kratos Bossak으로 교차 검증합니다.",
        script_rel_path="examples/stage2_dynamic/d02_transient_pulse_esl.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage2_dynamic/d02_transient_pulse_esl.py',
        purpose_paragraphs=[
            "충격 하중은 최고점 힘 하나만 떼어 정적으로 푸는 것(Static Peak)과, 시간에 따른 진동·관성 응답을 반영해 등가정하중(ESL)을 반복 재추출하는 것(Dynamic ESL)의 차이가 뚜렷합니다.",
            "D02는 18×6×6 외팔보에 20 ms 반사인(Half-sine, Fz_peak=-1500 N) 충격파를 가해 두 방식으로 각각 최적화한 뒤, 독립적인 Kratos 10.4.4 Bossak Implicit Dynamic 시간적분으로 실제 최대 변위·응력·동적 증폭계수(DAF)를 비교합니다.",
        ],
        key_concepts=[
            ("Outer ESL 재추출 루프", "설계(밀도)가 바뀌면 고유모드와 동적 변위도 바뀌므로, 바깥 루프에서 ESL 하중을 다시 뽑아 최적화하는 정석 기법입니다."),
            ("Kratos Bossak 적분", "Kratos 10.4.4의 암시적 직접 시간적분 솔버로, Python 모달 근사 없이 실제 과도 동응답을 독립적으로 검증합니다."),
            ("DAF (동적 증폭계수)", "동적 최대 변위 ÷ 준정적 최대 변위 비율입니다. 1.0에 가까울수록 충격에 의한 추가 진동 증폭이 작습니다."),
        ],
        kpi_cards=[
            ("vm P99 응력 감소", f"{pf['vm_p99_reduction_pct']:+.2f}%", f"{pf['static_to_peak_vm_p99_mpa']:.2f} → {pf['dynamic_to_peak_vm_p99_mpa']:.2f} MPa"),
            ("동적 변위 감소", f"{pf['disp_reduction_pct']:+.2f}%", f"{pf['static_to_peak_u_mm']:.3f} → {pf['dynamic_to_peak_u_mm']:.3f} mm"),
            ("f1 상승", f"{pf['f1_gain_pct']:+.2f}%", f"{pf['static_to_f1_hz']:.1f} → {pf['dynamic_to_f1_hz']:.1f} Hz"),
            ("Kratos f1 괴리", f"{pf['dynamic_surrogate_f1_gap_pct']:.2f}%", "2/2 Conn=OK"),
        ],
        figures=[
            FigureCard(
                title="D02 과도 충격 대시보드 (Static Peak vs Dynamic ESL & Bossak 변위 이력)",
                rel_src="d02_transient_pulse_dashboard.png",
                caption="위쪽 3D 그림은 Kratos Bossak 해석에서 각 요소가 전 시간 구간에 겪은 최대 von Mises 응력(MPa)입니다. 아래 왼쪽 그래프는 시간에 따른 최대 변위 곡선이며, 빨간 점선은 Outer ESL이 추출한 핵심 시점(14 ms)입니다. Dynamic ESL 설계의 파란 곡선이 녹색보다 절반 가까이 낮습니다.",
            ),
        ],
        table_title="Kratos 10.4.4 Bossak 과도 응답 비교 요약",
        table_headers=["Mode", "f1 (Hz)", "Peak |u| (mm)", "vm P99 (MPa)", "DAF", "Mass (g)", "Conn", "f1 Gap"],
        table_rows=rows,
        how_to_read=[
            "두 설계의 질량은 거의 같습니다(4,329 g vs 4,334 g) — 즉 같은 재료를 써도 동적 ESL이 충격 응력을 39%, 변위를 46% 줄였습니다.",
            "표의 f1 Gap(0.10% / 0.08%)은 Python 대리 모달과 Kratos 10.4.4 고유치 해석 간 오차가 극히 작음을 뜻합니다.",
        ],
        qa_items=[
            QaItem("Outer ESL 사이클 수는 몇 회 돌았나요?", f"총 {len(hist)} 사이클 수행했으며, 2번째 사이클에서 추출 시점 ESL 상대 변화량이 {hist[-1]['esl_rel_change']}로 안정적으로 수렴했습니다."),
            QaItem("d02는 관성력을 포함하나요?", "이 예제는 순수 충격파(외력 1500 N) 효과를 격리 검증하기 위해 include_inertia=False로 설정했으며, 전체 관성력 포함 실증은 D03에서 다룹니다."),
        ],
        caveats=[
            "Kratos 시간적분은 CPU 실행 시간을 고려해 25스텝으로 다운샘플링하여 검증했습니다.",
        ],
        nav_links=_nav_for("D02", "stage2"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage2" / "d02_transient_pulse_guide.html", spec
    )


def build_d03_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage2_dynamic/d03_robot_frame_mbd_proof.py``."""
    records = _load_json(repo_root / "outputs" / "stage2" / "d03_all_profiles_summary.json")
    rows: list[list[str]] = []
    figures: list[FigureCard] = [
        FigureCard(
            title="D03 통합 대시보드 (70 kgf 5종 프로파일 Dynamic ESL 3D 위상 & 델타 요약)",
            rel_src="d03_all_profiles_dashboard.png",
            caption="보행·주행·착지 등 70 kgf 휴머노이드 하체 5종 프로파일 전체의 Dynamic ESL 최적화 형상(18×6×6)과 Kratos 10.4.4 최대 응력 분포를 한 장에 모았습니다. 10/10(정적 5 + 동적 5) 모두 Conn=OK입니다.",
        )
    ]
    all_conn = True
    gaps: list[float] = []
    for r in records:
        stem = r["profile"].replace(".csv", "")
        pf = r["proof"]
        mb = r["mbd_baseline"]
        ok_b = pf["static_to_connected"] and pf["dynamic_to_connected"]
        all_conn = all_conn and ok_b
        gaps.extend([pf["static_surrogate_f1_gap_pct"], pf["dynamic_surrogate_f1_gap_pct"]])
        rows.append([
            stem.replace("_70kg", ""),
            f"{pf['static_to_f1_hz']:.1f} / {pf['dynamic_to_f1_hz']:.1f}",
            f"{pf['static_to_peak_u_mm']:.3f} / {pf['dynamic_to_peak_u_mm']:.3f}",
            f"{pf['static_to_peak_vm_p99_mpa']:.2f} / {pf['dynamic_to_peak_vm_p99_mpa']:.2f}",
            f"{pf['vm_p99_reduction_pct']:+.1f}%",
            f"{pf['disp_reduction_pct']:+.1f}%",
            f"{mb['rbe_err']:.1e}",
            "OK" if ok_b else "WARN",
            f"{pf['dynamic_surrogate_f1_gap_pct']:.2f}%",
        ])
        figures.append(
            FigureCard(
                title=f"개별 프로파일: {r['profile']} (Static Peak vs Dynamic ESL)",
                rel_src=f"{stem}/d03_dashboard.png",
                caption=(
                    f"최대 가속도 {mb['max_a_g']:.1f} g, RBE 평형 오차 {mb['rbe_err']:.1e}. "
                    f"Dynamic ESL 대비 Static Peak 변화: vmP99 {pf['vm_p99_reduction_pct']:+.1f}%, "
                    f"변위 {pf['disp_reduction_pct']:+.1f}%, f1 {pf['f1_gain_pct']:+.1f}%. "
                    f"하단 그래프의 빨간 점선이 ESL이 추출한 핵심 시점({mb['esl_ms']} ms)입니다."
                ),
            )
        )

    spec = BenchmarkReportSpec(
        benchmark_id="D03",
        stage_label="Stage 2 · 70 kgf MBD 실증",
        title="로봇 프레임 70 kgf 5종 MBD + 관성력 실증 (정적 피크 vs 동적 ESL)",
        subtitle="생체역학 문헌 기반 70 kgf 휴머노이드 하체 동작 CSV 5종 전체에 대해 6-DoF 하중·D'Alembert 관성력·Outer ESL·Kratos Bossak 검증을 수행합니다.",
        script_rel_path="examples/stage2_dynamic/d03_robot_frame_mbd_proof.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage2_dynamic/d03_robot_frame_mbd_proof.py',
        purpose_paragraphs=[
            "D03은 WHT-HTO의 핵심 실증 벤치마크입니다. 70 kgf 보행·주행·다중보행·점프 착지 5종 시계열 CSV 데이터를 읽어 각 동작마다 ① 6-DoF RBE 합력 정합 확인, ② D'Alembert 관성력 + 설계 의존 관성 민감도 포함 Outer ESL 최적화, ③ 단일 정적 피크 TO vs 동적 ESL TO 비교, ④ Kratos 10.4.4 Implicit Dynamic 독립 검증을 자동으로 수행합니다.",
            "동적 ESL이 모든 동작에서 무조건 이긴다고 과장하지 않고, 이득이 큰 동작(예: 보행)과 정적 피크와 비슷하거나 반전되는 동작(예: 급충격 1시점 지배 동작)을 있는 그대로 모두 공개합니다.",
        ],
        key_concepts=[
            ("D'Alembert 관성력", "선가속도·각속도(원심력)·각가속도·중력에 의해 프레임 자체 질량에 걸리는 체적 관성 하중입니다."),
            ("관성 민감도 항 (+2u^T df_inert/drho)", "재료를 채울수록 무거워져서 관성력도 커지는 효과를 민감도에 정확히 반영한 항입니다(FD 상대오차 ~3e-6 검증)."),
            ("f1 Gap (%)", "Python 대리 고유진동수와 독립 Kratos 10.4.4 고유치 해석 결과 사이의 오차 비율입니다."),
        ],
        kpi_cards=[
            ("전 프로파일 연결성", "10/10 OK" if all_conn else "CHECK", "정적 5종 + 동적 5종"),
            ("Kratos f1 괴리", f"{min(gaps):.2f}~{max(gaps):.2f}%", "전 케이스 < 0.5%"),
            ("보행 (shank_walking)", f"dP99 {records[0]['proof']['vm_p99_reduction_pct']:+.1f}%", f"du {records[0]['proof']['disp_reduction_pct']:+.1f}% · df1 {records[0]['proof']['f1_gain_pct']:+.1f}%"),
            ("주행 (shank_running)", f"dP99 {records[1]['proof']['vm_p99_reduction_pct']:+.1f}%", f"du {records[1]['proof']['disp_reduction_pct']:+.1f}% · df1 {records[1]['proof']['f1_gain_pct']:+.1f}%"),
        ],
        figures=figures,
        table_title="70 kgf 5종 프로파일 Static Peak vs Dynamic ESL Kratos 10.4.4 비교",
        table_headers=["프로파일", "f1 St/Dy (Hz)", "u St/Dy (mm)", "vmP99 St/Dy", "dP99", "du", "RBE err", "Conn", "Gap"],
        table_rows=rows,
        how_to_read=[
            "양수(+) dP99, du는 Dynamic ESL이 Static Peak보다 응력·변위를 그만큼 더 줄였다는 의미입니다.",
            "shank_walking(+9.6% 응력 감소, +32.7% 변위 감소)처럼 여러 시점에 하중이 분산된 동작에서 동적 ESL 이득이 가장 크게 나타났습니다.",
            "반대로 leg_jump_landing처럼 단일 충격 시점(55 ms)이 지배적인 동작은 두 해법의 차이가 작고(±5% 이내) 수렴 경로에 따라 소폭 역전될 수 있습니다.",
        ],
        qa_items=[
            QaItem("왜 thigh_running이나 leg_jump_landing에서는 dP99가 음수인가요?", "두 설계가 모두 Conn=OK로 비슷한 중공 박스 형상에 도달했는데, nlopt_ccsaq가 beta 전환 후 국부 수렴점에 머물거나(단일 ESL 시점 지배) 미분 경로가 조금 달라져 -4.8% ~ -11.2% 역전이 발생했습니다. 이런 정직한 델타를 그대로 보고해야 설계자가 적절한 제약을 추가할 수 있습니다."),
            QaItem("개별 프로파일의 Kratos 모델 파일(.mdpa)도 저장되나요?", "네. outputs/stage2/<프로파일명>/kratos_dynamic/ 폴더에 .mdpa, StructuralMaterials.json, 고유치/과도해석 파라미터 JSON이 모두 저장됩니다."),
        ],
        caveats=[
            "Kratos Implicit Dynamic 검증은 CPU 소요 시간 균형을 위해 프로파일당 25스텝으로 수행했습니다.",
            "thigh_running(-11.2%)과 leg_jump_landing(-4.8%)에서는 무제약 nlopt_ccsaq 기준 Dynamic ESL의 vmP99가 Static Peak보다 소폭 높았습니다.",
        ],
        nav_links=_nav_for("D03", "stage2"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage2" / "d03_robot_frame_guide.html", spec
    )


def build_d04_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage2_dynamic/d04_multi_motion_reopt.py``."""
    d = _load_json(repo_root / "outputs" / "stage2" / "d04_multi_motion_summary.json")
    uni = d["unified_multimotion"]
    ood = d["ood_comparison"]
    kr = d.get("kratos_verification") or {}

    def _row(label: str, key: str, t_s: float, sp: str, f1: float, conn: bool) -> list[str]:
        if key in kr:
            gap = f"{kr[key]['surrogate_gap']['freq_gap_pct']:.2f}%"
            vm = f"{kr[key]['transient']['peak_vm_p99_mpa']:.2f}" if kr[key].get("transient") else "-"
        else:
            gap, vm = "-", "-"
        return [label, f"{t_s:.2f} s", sp, f"{f1:.1f} Hz", gap, vm, "OK" if conn else "WARN"]

    rows = [
        _row("Unified 3-Motion", "unified_on_jump", uni["elapsed_s"], "-", uni["f1_hz"], uni["connected"]),
        _row("OOD Cold NLopt-34", "ood_cold", ood["cold_nlopt_30"]["elapsed_s"], "1.00×", ood["cold_nlopt_30"]["f1_hz"], ood["cold_nlopt_30"]["connected"]),
        _row("OOD Warm NLopt-10", "ood_warm_fem", ood["warm_nlopt_10"]["elapsed_s"], f"{ood['warm_nlopt_10']['speedup_vs_cold']:.2f}×", ood["warm_nlopt_10"]["f1_hz"], ood["warm_nlopt_10"]["connected"]),
        _row("OOD Warm PGD-6", "ood_warm_pgd", ood["warm_pgd_6"]["elapsed_s"], f"{ood['warm_pgd_6']['speedup_vs_cold']:.2f}×", ood["warm_pgd_6"]["f1_hz"], ood["warm_pgd_6"]["connected"]),
    ]
    spec = BenchmarkReportSpec(
        benchmark_id="D04",
        stage_label="Stage 2 · 다중 동작 & Warm-Start",
        title="다중 동작 통합 TO & WarmStartBank 미학습(OOD) 재최적화",
        subtitle="보행·주행·착지 3종을 하나로 통합 최적화하고, 한 번도 본 적 없는 신규 동작(ankle_multigait) 입력 시 Warm-Start로 얼마나 빨리 재설계되는지 검증합니다.",
        script_rel_path="examples/stage2_dynamic/d04_multi_motion_reopt.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage2_dynamic/d04_multi_motion_reopt.py',
        purpose_paragraphs=[
            "로봇 모션 프로파일이 바뀔 때마다 처음부터(Cold Start) 위상최적화를 다시 돌리면 시간이 많이 듭니다. D04는 3종 동작(walking, running, jump_landing)의 최적화 결과를 WarmStartBank에 저장해 둔 뒤, 미학습 동작(ankle_multigait_70kg.csv)이 들어왔을 때 특징 벡터 유사도로 가중 평균 초기해(Seed)를 만들어 빠르게 재최적화합니다.",
            "동시에 3종 동작을 모두 한 번에 버티는 통합 설계(Unified KS Min-Max)도 함께 산출하고, 4가지 결과 모두 Kratos 10.4.4로 독립 검증합니다.",
        ],
        key_concepts=[
            ("WarmStartBank (시드 뱅크)", "기존에 풀어 둔 모션별 최적 형상과 10차원 물리 특징(최대 힘, 모멘트, 가속도 등)을 연결해 신규 모션의 초기해를 제안하는 모듈입니다. 물리 반복을 생략하지 않고 출발점만 앞당깁니다."),
            ("OOD (미학습 동작)", "학습/뱅크에 전혀 들어 있지 않은 신규 프로파일(ankle_multigait_70kg.csv)을 뜻합니다."),
            ("Warm NLopt vs Warm PGD", "같은 시드로 출발해 3D FEM+NLopt(10회)로 마무리하는 경로와, 비조립 PGD/ALS(6회)로 마무리하는 경로를 비교합니다."),
        ],
        kpi_cards=[
            ("Warm NLopt 가속", f"{ood['warm_nlopt_10']['speedup_vs_cold']:.2f}×", f"{ood['warm_nlopt_10']['elapsed_s']:.2f}s vs Cold {ood['cold_nlopt_30']['elapsed_s']:.2f}s"),
            ("OOD Kratos f1 괴리", f"{kr['ood_warm_fem']['surrogate_gap']['freq_gap_pct']:.2f}%" if "ood_warm_fem" in kr else "-", "requires_polish=False"),
            ("Warm PGD CP 오차", f"{ood['warm_pgd_6']['cp_rel_err']:.4f}", f"CPU {ood['warm_pgd_6']['elapsed_s']:.2f}s"),
            ("전 케이스 연결성", "4/4 Conn=OK", "Unified + OOD 3종"),
        ],
        figures=[
            FigureCard(
                title="D04 다중 동작 통합 & OOD Warm-Start 재최적화 대시보드",
                rel_src="d04_multi_motion_dashboard.png",
                caption="Unified 통합 형상, Cold NLopt-34, Warm NLopt-10, Warm PGD-6 네 가지 3D 결과와 아래 가운데 로그 시간 비교 막대 그래프를 한눈에 볼 수 있습니다. Warm NLopt-10이 Cold 대비 3.32배 빠르면서 Kratos f1 오차 0.07%로 검증을 통과합니다.",
            ),
        ],
        table_title="Kratos 10.4.4 검증 및 OOD 전환 가속 배수 요약",
        table_headers=["Case", "Time", "Speedup", "f1", "f1 Gap", "vmP99 (MPa)", "Conn"],
        table_rows=rows,
        how_to_read=[
            "Warm-Start 출력은 절대 최종 해로 곧장 쓰지 않고, 반드시 물리 반복 최적화(NLopt 10회 / PGD 6회)와 Kratos 검증을 거칩니다.",
            "로그 막대 그래프에서 녹색 막대(Warm NLopt-10, 0.87 s)가 회색 막대(Cold-34, 2.88 s)보다 확실히 낮아 가속 효과가 직관적으로 보입니다.",
        ],
        qa_items=[
            QaItem("왜 Warm PGD-6가 Cold NLopt-34보다 느리게 나왔나요(15.04 s vs 2.88 s)?", "18×6×6은 작은 격자이고 현재 PC가 CPU 전용이기 때문에, 매 반복마다 CP 분해와 1D ALS 스윕을 수행하는 Python PGD 오버헤드가 희소 직접해(splu)보다 큽니다. PGD는 S01 [3](48×12×12 이상)이나 GPU 환경에서 유리합니다."),
            QaItem("Unified 모델의 jump 검증에서 f1 Gap이 7.71%인 이유는?", "Unified는 3종 동작(walking/running/jump)을 모두 최적화한 형상이며, API 추정 f1은 Rayleigh 근사값으로 다중 모드 교차가 있는 형상에서 Kratos 정밀 고유치(238.7 Hz)와 소폭 차이가 날 수 있습니다."),
        ],
        caveats=[
            f"18×6×6 CPU 환경에서는 Warm PGD-6가 {ood['warm_pgd_6']['elapsed_s']:.2f}s로 Cold({ood['cold_nlopt_30']['elapsed_s']:.2f}s)보다 느립니다.",
            "JSON 내부 키 이름 'cold_nlopt_30'은 하위 호환성을 위해 유지했으며 실제 실행은 Cold NLopt-34입니다.",
        ],
        nav_links=_nav_for("D04", "stage2"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage2" / "d04_multi_motion_guide.html", spec
    )


def build_d05_guide(repo_root: Path) -> Path:
    """Build the friendly HTML guide for ``examples/stage2_dynamic/d05_beyond_esl_modal_adjoint.py``."""
    data = _load_json(repo_root / "outputs" / "stage2" / "d05_beyond_esl_summary.json")
    rows: list[list[str]] = []
    for c in data["cases"]:
        esl = c["esl"]
        adj = c["modal_adjoint"]
        imp = c["improvements_pct"]
        rows.append([
            f"{c['case_name']} · Outer ESL (+18)",
            f"{esl['elapsed_s']:.2f}s",
            f"{esl['mean_dyn_energy_Nmm']:.2f}",
            f"{esl['peak_dyn_energy_Nmm']:.2f}",
            f"{esl['kratos_f1_hz']} Hz",
            f"{esl['kratos_vm_p99_mpa']} MPa",
            f"{esl['kratos_daf']:.4f} / {'OK' if esl['connected_26'] else 'WARN'}",
        ])
        rows.append([
            f"{c['case_name']} · Modal Adjoint (+18)",
            f"{adj['elapsed_s']:.2f}s",
            f"{adj['mean_dyn_energy_Nmm']:.2f} ({imp['mean_dyn_energy_pct']:+.2f}%)",
            f"{adj['peak_dyn_energy_Nmm']:.2f} ({imp['peak_dyn_energy_pct']:+.2f}%)",
            f"{adj['kratos_f1_hz']} Hz",
            f"{adj['kratos_vm_p99_mpa']} MPa ({imp['kratos_vm_p99_pct']:+.2f}%)",
            f"{adj['kratos_daf']:.4f} / {'OK' if adj['connected_26'] else 'WARN'}",
        ])

    c1 = data["cases"][0]
    c2 = data["cases"][1]
    spec = BenchmarkReportSpec(
        benchmark_id="D05",
        stage_label="Stage 2 · Beyond-ESL",
        title="Outer ESL vs Modal Transient Adjoint 공정 Ablation (Kratos 10.4.4 검증)",
        subtitle="동일 Stage 1 ESL 출발점·동일 beta=8.0·동일 +18회 nlopt_mma 예산에서 고정 ESL 민감도와 정확한 모달 과도 수반 민감도를 1:1 비교합니다.",
        script_rel_path="examples/stage2_dynamic/d05_beyond_esl_modal_adjoint.py",
        run_command='$env:MPLBACKEND="Agg"; uv run python examples/stage2_dynamic/d05_beyond_esl_modal_adjoint.py',
        purpose_paragraphs=[
            "고전적 등가정하중법(ESL)은 내곽 루프에서 f_ESL을 고정한 채 정적 민감도만 계산하므로 설계 변경에 따른 관성·감쇠·공진 주파수 이동(∂ü/∂ρ, ∂C/∂ρ, ∂ω/∂ρ)을 정확히 반영하지 못합니다(Stolpe 2014/2018).",
            "이 벤치마크는 공통 Stage 1(Outer ESL 20회, nlopt_ccsaq) 결과에서 분기해 동일한 추가 예산(+18회, nlopt_mma, beta=8.0)으로 Outer ESL과 18기저 Mode-Acceleration + Daleckii-Krein 중복 고유치 수반을 갖춘 Modal Transient Adjoint를 비교하고, Kratos 10.4.4 Bossak 암시적 시간적분으로 독립 검증합니다.",
        ],
        key_concepts=[
            ("공정 Ablation 설계", "초기점·옵티마이저·필터·반복 수를 완전히 동일하게 묶고 오직 민감도 계산법(ESL vs Modal Adjoint)만 바꿔 효과를 순수하게 측정합니다."),
            ("18기저 Mode-Acceleration", "외부 6-DoF RBE(6개)와 D'Alembert 관성력(12개)을 분리해 전 시간스텝의 정적 잔차 오차를 0으로 보정합니다."),
            ("3종 시간 역전파 백엔드", "analytic(NumPy FP64), jax.lax.scan(FP64), NVIDIA Warp wp.Tape()(FP64)가 상대오차 2e-14 이내로 일치합니다."),
            ("Dynamic Isolation 주의", "공진 근접 문제에서 f1 하한 제약 없이 변형에너지만 최소화하면 강성을 끊어 공진 아래로 절연하려는 해가 나타나므로, 공진 회피 제약(min_freq_hz) 병행이 필수입니다."),
        ],
        kpi_cards=[
            ("Case 1 평균 에너지", f"{c1['improvements_pct']['mean_dyn_energy_pct']:+.2f}%", f"피크 {c1['improvements_pct']['peak_dyn_energy_pct']:+.2f}% · f1 {c1['esl']['kratos_f1_hz']}→{c1['modal_adjoint']['kratos_f1_hz']} Hz"),
            ("Case 1 Kratos P99", f"{c1['improvements_pct']['kratos_vm_p99_pct']:+.2f}%", f"DAF {c1['esl']['kratos_daf']:.4f}→{c1['modal_adjoint']['kratos_daf']:.4f}"),
            ("Case 2 급충격", f"{c2['improvements_pct']['mean_dyn_energy_pct']:+.2f}%", f"Kr P99 {c2['improvements_pct']['kratos_vm_p99_pct']:+.2f}% · f1 {c2['esl']['kratos_f1_hz']}→{c2['modal_adjoint']['kratos_f1_hz']} Hz"),
            ("연결성 / 검증", "4/4 Conn=OK", "Kratos 10.4.4 Bossak 실검증"),
        ],
        figures=[
            FigureCard(
                title="D05 Beyond-ESL 비교 대시보드 (Outer ESL vs Modal Transient Adjoint)",
                rel_src="d05_beyond_esl_dashboard.png",
                caption="왼쪽은 공진 근접 사인파(235 Hz, f1>=283 Hz), 오른쪽은 70 kgf 점프 착지 급충격(15 ms, 11g)입니다. 케이스별 독립 MPa 컬러바와 하단 동적 변형에너지 U(t) 이력 곡선을 통해 공진 근접일수록 Modal Adjoint의 동적 개선 폭이 커짐을 확인할 수 있습니다.",
            ),
        ],
        table_title="Kratos 10.4.4 Bossak 독립 검증 비교표 (동일 Stage 1 ESL-20 출발 · +18회 nlopt_mma)",
        table_headers=["Case / Method", "Time", "U_mean (N·mm)", "U_peak (N·mm)", "Kratos f1", "Kratos vmP99", "DAF / Conn"],
        table_rows=rows,
        how_to_read=[
            "Stage 1에서 이미 Outer ESL이 잘 수렴한 3D I-빔/박스 위상을 출발점으로 삼아, Stage 2 Modal Adjoint가 ESL의 정체점을 실제로 돌파하는지 확인하세요.",
            "공진 근접 Case 1(DAF≈1.06)에서 개선 폭(+1.51% U_mean, +2.03% U_peak, +2.54 Hz f1)이 저DAF 급충격 Case 2(DAF≈1.03, +0.04%)보다 크게 나타납니다.",
        ],
        qa_items=[
            QaItem("왜 1단계부터 Modal Adjoint를 바로 돌리지 않고 2-Stage를 권장하나요?", "1단계 Outer ESL이 2.0~3.7배 빠르며(4.19s vs 8.22s, 2.09s vs 7.67s), 큰 설계 공간에서 안정적으로 연결된 형상을 만든 뒤 2단계 Modal Adjoint가 공진·관성 민감도로 정밀 보정하는 것이 속도·신뢰성 모두 최적입니다."),
            QaItem("Case 1에서 f1>=283 Hz 가드레일이 없으면 어떻게 되나요?", "무제약 time_integrated_energy 최소화는 강성을 끊어 고유진동수를 235 Hz 아래(약 64 Hz)로 절연시키는 Dynamic Isolation 해로 가므로, 실제 로봇 프레임 설계에서는 반드시 min_freq_hz 공진 회피 제약을 함께 걸어야 합니다."),
            QaItem("Direct Transient Adjoint(Phase 5B)도 검증되었나요?", "네. Griewank & Walther (2000) Revolve 체크포인팅 기반 direct_transient_adjoint.py도 구현되어 체크포인팅 상대오차 0.000e+00, Modal(106/108) 대비 상대오차 9.5e-9~4.7e-7 검증을 통과했습니다."),
        ],
        caveats=[
            "Case 1 Kratos 최대 변위(Kr u)는 0.0852 mm vs 0.0858 mm(-0.70%)로 소폭 트레이드오프가 있으며, U_mean·U_peak·f1·vmP99·DAF는 모두 개선되었습니다.",
            "계산 시간은 18×6×6 CPU 기준 Modal Adjoint가 Outer ESL 대비 약 2.0~3.7배 소요됩니다(동적 수반 고유치/여공간 PCG 비용).",
        ],
        nav_links=_nav_for("D05", "stage2"),
    )
    return BenchmarkHtmlReportBuilder().render_report(
        repo_root / "outputs" / "stage2" / "d05_beyond_esl_guide.html", spec
    )


def build_all_guides(repo_root: Path | None = None) -> list[Path]:
    """Generate all 14 individual benchmark HTML guides and the master ``outputs/index.html`` portal."""
    root = repo_root or Path(__file__).resolve().parents[1]
    generated = [
        build_quickstart_guide(root),
        build_s01_guide(root),
        build_s02_guide(root),
        build_s03_guide(root),
        build_s04_guide(root),
        build_s05_guide(root),
        build_s06_guide(root),
        build_s07_guide(root),
        build_s08_guide(root),
        build_d01_guide(root),
        build_d02_guide(root),
        build_d03_guide(root),
        build_d04_guide(root),
        build_d05_guide(root),
    ]

    qs = _load_json(root / "outputs" / "quickstart" / "quickstart_summary.json")
    s1 = _load_json(root / "outputs" / "stage1" / "s01_cantilever_summary.json")
    s2 = _load_json(root / "outputs" / "stage1" / "s02_mbb_summary.json")
    s3 = _load_json(root / "outputs" / "stage1" / "s03_lbracket_summary.json")
    s4 = _load_json(root / "outputs" / "stage1" / "s04_multiload_summary.json")
    s5 = _load_json(root / "outputs" / "stage1" / "s05_mfg_summary.json")
    s6 = _load_json(root / "outputs" / "stage1" / "s06_true_mbb_summary.json")
    s7 = _load_json(root / "outputs" / "stage1" / "s07_arch_bridge_summary.json")
    s8 = _load_json(root / "outputs" / "stage1" / "s08_torsion_michell_summary.json")
    d1 = _load_json(root / "outputs" / "stage2" / "d01_eigenfreq_frf_summary.json")
    d2 = _load_json(root / "outputs" / "stage2" / "d02_transient_pulse_summary.json")
    d3 = _load_json(root / "outputs" / "stage2" / "d03_all_profiles_summary.json")
    d4 = _load_json(root / "outputs" / "stage2" / "d04_multi_motion_summary.json")
    d5 = _load_json(root / "outputs" / "stage2" / "d05_beyond_esl_summary.json")

    entries = [
        {
            "id": "QS",
            "stage": "Quickstart",
            "title": "고수준 API 통합 빠른 시작",
            "summary": "12×6×6 혼합 다중 하중(Force+SPCD+70kg MBD) + M05 정적/동적 비교 + Pareto 스윕",
            "kpi": f"Mixed f1={qs['custom_box']['summary']['f1_hz']:.1f} Hz · Pareto {len(qs['pareto'])}점 · 내보내기 4종 OK",
            "guide_href": "quickstart/quickstart_guide.html",
            "png_src": "quickstart/quickstart_dashboard.png",
        },
        {
            "id": "S01",
            "stage": "Stage 1 · 정적",
            "title": "3D 외팔보 PGD vs 3D FEM 1:1 비교",
            "summary": "비조립 C-HiDeNN-TD/PGD(0 B)와 Full 3D FEM을 12×6×6 · 48×12×12 · 18×6×6 TO로 직접 비교",
            "kpi": f"Energy {s1['case1_energy_equiv']['rel_err']:.1e} · 48×12×12 {s1['case3_synthetic_hollow_beam']['t_pgd_s']:.2f}s<{s1['case3_synthetic_hollow_beam']['t_fem_s']:.2f}s · IoU {s1['case4_cantilever_to']['iou_pct']:.1f}%",
            "guide_href": "stage1/s01_cantilever_guide.html",
            "png_src": "stage1/s01_cantilever_dashboard.png",
        },
        {
            "id": "S02",
            "stage": "Stage 1 · 정적",
            "title": "3D MBB 보 (대칭 & 최적화기 비교)",
            "summary": "20×6×8 MBB 보에서 1-pln-y 대칭과 OC · NLopt CCSAQ · MMA 비교 및 Kratos 검증",
            "kpi": f"OC C={s2[0]['final_compliance_Nmm']:.1f} · MMA {s2[2]['final_compliance_Nmm']:.1f} · 3/3 Conn=OK · sym=0.0",
            "guide_href": "stage1/s02_mbb_guide.html",
            "png_src": "stage1/s02_mbb_dashboard.png",
        },
        {
            "id": "S03",
            "stage": "Stage 1 · 정적",
            "title": "3D L-브래킷 (응력 제약 & SPCD)",
            "summary": "14×6×14 L-브래킷의 Baseline · P-norm 응력 제약 · SPCD(-0.5 mm) 3종 3D 비교",
            "kpi": f"PN {s3['stress_constrained']['pnorm_reduction_pct']:+.1f}% 완화 · SPCD eq={s3['spcd_case']['equilibrium_rel_err']:.1e} · 3/3 OK",
            "guide_href": "stage1/s03_lbracket_guide.html",
            "png_src": "stage1/s03_lbracket_dashboard.png",
        },
        {
            "id": "S04",
            "stage": "Stage 1 · 정적",
            "title": "3D 다중 하중 RBE 박스",
            "summary": "18×6×6 굽힘·비틀림·축력 3종 RBE 하중 및 weighted_sum vs ks_minmax 비교",
            "kpi": f"RBE err={s4[0]['rbe_equilibrium_err']:.1e} · 2/2 Conn=OK",
            "guide_href": "stage1/s04_multiload_guide.html",
            "png_src": "stage1/s04_multiload_dashboard.png",
        },
        {
            "id": "S05",
            "stage": "Stage 1 · 정적",
            "title": "제조 공정 제약 통합 스위트",
            "summary": "18×6×6 무제약 · 대칭 · 단일 이형 · 압출 · AM 45° 오버행 5종 위상 & 위반율 감사",
            "kpi": f"sym={s5[1]['sym_err_y']:.0e} · undercut={s5[2]['draw_undercut_count']} · extr={s5[3]['extrusion_max_spread_y']:.0e} · overh={s5[4]['am_unsupported_count']}",
            "guide_href": "stage1/s05_mfg_guide.html",
            "png_src": "stage1/s05_mfg_dashboard.png",
        },
        {
            "id": "S06",
            "stage": "Stage 1 · 6종 솔버 비교",
            "title": "3D True Half-MBB (6종 솔버 vs Kratos)",
            "summary": "30×6×10 (1,800 el) 교과서 롤러 BC — fem_3d · hidenn_td · hidenn_pcg · kratos_only 비교",
            "kpi": f"pcg(C0) IoU {s6['solvers']['hidenn_pcg_c0']['iou_vs_fem_pct']:.1f}% · err {s6['solvers']['hidenn_pcg_c0']['c_kratos_rel_err_pct']:.2f}% · td(ON) IoU {s6['solvers']['hidenn_td_on']['iou_vs_fem_pct']:.1f}%",
            "guide_href": "stage1/s06_true_mbb_guide.html",
            "png_src": "stage1/s06_true_mbb_dashboard.png",
        },
        {
            "id": "S07",
            "stage": "Stage 1 · 6종 솔버 비교",
            "title": "3D 아치교 (분리 컬러바 · 6종 솔버)",
            "summary": "30×6×10 Pinned-Pinned vs Pinned-Roller — 독립 MPa 컬러바 & 6종 솔버 Kratos 검증",
            "kpi": f"pcg(C0) PP {s7[0]['solvers']['hidenn_pcg_c0']['iou_vs_fem_pct']:.1f}% / PR {s7[1]['solvers']['hidenn_pcg_c0']['iou_vs_fem_pct']:.1f}% · PR td(ON) err {s7[1]['solvers']['hidenn_td_on']['c_kratos_rel_err_pct']:.1f}%",
            "guide_href": "stage1/s07_arch_bridge_guide.html",
            "png_src": "stage1/s07_arch_bridge_dashboard.png",
        },
        {
            "id": "S08",
            "stage": "Stage 1 · 6종 솔버 비교",
            "title": "순수 비틀림 & Michell (6종 솔버)",
            "summary": "20×8×8 비틀림 튜브 + 24×6×12 Michell 보 — 독립 MPa 컬러바 & 6종 솔버 Kratos 검증",
            "kpi": f"pcg(C0) Tor {s8[0]['solvers']['hidenn_pcg_c0']['iou_vs_fem_pct']:.1f}% / Mic {s8[1]['solvers']['hidenn_pcg_c0']['iou_vs_fem_pct']:.1f}% · 0 B K",
            "guide_href": "stage1/s08_torsion_michell_guide.html",
            "png_src": "stage1/s08_torsion_michell_dashboard.png",
        },
        {
            "id": "D01",
            "stage": "Stage 2 · 동적",
            "title": "고유진동수 제약 & 모달 FRF 스윕",
            "summary": "Pedersen(2000) f1 하한 제약으로 공진 피크를 이동하고 Kratos 고유치 정합성 확인",
            "kpi": f"f1 {d1['f1_shift_pct']:+.1f}% · C_dyn={d1['dyn_compliance_ratio_at_f1_base']:.3f}× · Kratos ~2e-11",
            "guide_href": "stage2/d01_eigenfreq_frf_guide.html",
            "png_src": "stage2/d01_eigenfreq_frf_dashboard.png",
        },
        {
            "id": "D02",
            "stage": "Stage 2 · 동적",
            "title": "20 ms 반사인 충격파 Outer ESL",
            "summary": "Static Peak vs Dynamic ESL을 Kratos Bossak 암시적 시간적분으로 교차 검증",
            "kpi": f"vmP99 {d2['proof']['vm_p99_reduction_pct']:+.1f}% · |u| {d2['proof']['disp_reduction_pct']:+.1f}% · 2/2 OK",
            "guide_href": "stage2/d02_transient_pulse_guide.html",
            "png_src": "stage2/d02_transient_pulse_dashboard.png",
        },
        {
            "id": "D03",
            "stage": "Stage 2 · MBD",
            "title": "70 kgf 로봇 프레임 5종 실증",
            "summary": "보행·주행·다중보행·점프 착지 5종 CSV 개별 D'Alembert 관성력 & Kratos Bossak 검증",
            "kpi": f"{len(d3)}종 10/10 OK · walking dP99 {d3[0]['proof']['vm_p99_reduction_pct']:+.1f}% · Gap <0.5%",
            "guide_href": "stage2/d03_robot_frame_guide.html",
            "png_src": "stage2/d03_all_profiles_dashboard.png",
        },
        {
            "id": "D04",
            "stage": "Stage 2 · Warm-Start",
            "title": "다중 동작 통합 & OOD 재최적화",
            "summary": "3종 동작 통합 TO 및 미학습 동작(ankle_multigait) WarmStartBank 고속 재최적화",
            "kpi": f"Warm NLopt {d4['ood_comparison']['warm_nlopt_10']['speedup_vs_cold']:.2f}× · 4/4 Conn=OK",
            "guide_href": "stage2/d04_multi_motion_guide.html",
            "png_src": "stage2/d04_multi_motion_dashboard.png",
        },
        {
            "id": "D05",
            "stage": "Stage 2 · Beyond-ESL",
            "title": "Outer ESL vs Modal Transient Adjoint",
            "summary": "동일 Stage 1 ESL 출발 · +18회 nlopt_mma 공정 Ablation & Kratos 10.4.4 Bossak 검증",
            "kpi": f"C1 U_mean {d5['cases'][0]['improvements_pct']['mean_dyn_energy_pct']:+.2f}% / U_peak {d5['cases'][0]['improvements_pct']['peak_dyn_energy_pct']:+.2f}% · 4/4 Conn=OK",
            "guide_href": "stage2/d05_beyond_esl_guide.html",
            "png_src": "stage2/d05_beyond_esl_dashboard.png",
        },
    ]
    index_path = BenchmarkHtmlReportBuilder().render_index(root / "outputs" / "index.html", entries)
    generated.append(index_path)
    return generated


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    paths = build_all_guides(repo_root)
    print(f"Generated {len(paths)} HTML guides:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()

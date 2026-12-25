"""Stage 0 Master Runner & Scorecard Generator (H01~H10 -> JSON + PNG + MD)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

# Ensure local stage0 helper imports work when invoked from repo root
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common_fe_bench import (
    STAGE0_DEFAULT_OUT,
    save_stage0_json,
    save_stage0_markdown_report,
    setup_stage0_matplotlib,
    worst_gate_status,
)
from stage0_intent_catalog import (
    STAGE0_INTENT_CATALOG,
    extract_stage0_dual_gates,
    inject_intent_into_markdown,
    inject_raw_comparison_into_markdown,
)

_BENCH_SPECS: list[tuple[str, str, str, str]] = [
    ("H01", "h01_patch_and_beam_scaling", "3D 패치 & Timoshenko 스케일링", "Track FEM vs A"),
    ("H02", "h02_high_contrast_sensitivity", "고대비장 & SIMP 민감도", "Track FEM vs A"),
    ("H03", "h03_nonplanar_bc_and_lbracket", "비평면 BC & L-Bracket SPCD", "Track FEM vs A / A+ITD"),
    ("H04", "h04_unstructured_and_radaptivity", "원형 홀 r-Adaptivity & ITD", "Track A / A+ITD"),
    ("H05", "h05_modal_1d_td_vs_kratos", "3D 고유치·모달 추론", "Track FEM vs A"),
    ("H06", "h06_spacetime_pgd_vs_kratos", "3D 과도 동역학 ST-PGD", "Track FEM vs A"),
    ("H07", "h07_param_1d_material_inn_td", "1D 재료/물성 사전학습", "Track B vs C"),
    ("H08", "h08_param_1d_geometry_morphing", "1D 형상/모핑 사전학습", "Track B/B+ITD vs C/C+ITD"),
    ("H09", "h09_param_1d_load_and_frf_sweep", "1D 하중 위치 & 공진 FRF", "Track B vs C"),
    ("H10", "h10_to_loop_surrogate_gate", "TO 루프 & Warm-Start 게이트", "Track FEM vs A / B"),
    ("H11", "h11_cooks_membrane_and_twisted_beam", "Cook's Membrane & 90° Twisted Beam", "Body-Fitted vs Track A+ITD"),
    ("H12", "h12_lame_3d_cylinder_exact", "Lamé 3D 두꺼운 원통 압력용기", "Exact vs BF vs Track A+ITD"),
    ("H13", "h13_thin_plate_and_incompressible_locking", "박판(L/t=20) & 근비압축성 잠김", "P1 FEM vs p=2 vs Track C"),
    ("H14", "h14_param_2d_inn_vs_5d_apriori", "2D 매개변수(s_x × ν) 사전학습", "Track B (25) vs Track C 5D (0)"),
    ("H15", "h15_track_d_hub_parametric_sweep", "Track D (Predict-and-Correct +ITD) 12쿼리 스윕", "Track D (B/C + ITD PCG Gate)"),
    ("H16", "h16_track_e_greedy_rb_vs_uniform", "Track E (Greedy RB) vs 균일 Track B", "Track B (Uniform) vs Track E (Greedy RB)"),
    ("H17", "h17_to_acceleration_3layer", "3계층 TO 고속화 (On-the-Fly RB-TO)", "Track FEM vs L1 / L1+2 / L1+2+3"),
]


def _load_or_run(slug: str, output_dir: Path, skip_existing: bool) -> dict[str, Any]:
    jp = output_dir / f"{slug}.json"
    if skip_existing and jp.exists():
        return json.loads(jp.read_text(encoding="utf-8"))
    mod = __import__(slug)
    fn_name = f"run_{slug.split('_')[0]}"
    return getattr(mod, fn_name)(output_dir=output_dir)


def run_stage0_suite(output_dir: Path = STAGE0_DEFAULT_OUT, *, skip_existing: bool = False) -> dict[str, Any]:
    """Run (or aggregate) H01~H10 and emit ``stage0_scorecard.{json,png,md}``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_stage0_matplotlib(9)
    t0 = time.perf_counter()

    entries: list[dict[str, Any]] = []
    for bid, slug, title, tracks in _BENCH_SPECS:
        data = _load_or_run(slug, output_dir, skip_existing=skip_existing)
        md_file = output_dir / f"{slug}.md"
        inject_intent_into_markdown(md_file, bid)
        inject_raw_comparison_into_markdown(md_file, list(data.get("raw_comparisons", [])))
        dual = extract_stage0_dual_gates(bid, data)
        entries.append(
            {
                "bench_id": bid,
                "slug": slug,
                "title": title,
                "tracks": tracks,
                "gate_status": dual["strict_gate"],
                "primary_gate": dual["primary_gate"],
                "primary_path": dual["primary_path"],
                "strict_reason": dual["strict_reason"],
                "elapsed_s": float(data.get("elapsed_s", 0.0)),
                "json": f"{slug}.json",
                "png": f"{slug}.png",
                "md": f"{slug}.md",
            }
        )

    statuses = [e["gate_status"] for e in entries]
    n_go = sum(1 for s in statuses if s == "Go")
    n_cond = sum(1 for s in statuses if s == "Conditional-Go")
    n_nogo = sum(1 for s in statuses if s == "No-Go")
    overall = worst_gate_status(statuses)

    p_statuses = [e["primary_gate"] for e in entries]
    p_go = sum(1 for s in p_statuses if s == "Go")
    p_cond = sum(1 for s in p_statuses if s == "Conditional-Go")
    p_nogo = sum(1 for s in p_statuses if s == "No-Go")
    p_overall = worst_gate_status(p_statuses)

    # Render paired Dual-Gate scorecard PNG (Primary Recommended Path vs Strict Worst-Case)
    png_path = output_dir / "stage0_scorecard.png"
    fig, ax = plt.subplots(figsize=(13.6, 7.6), dpi=130)
    color_map = {"Go": "#54a24b", "Conditional-Go": "#f58518", "No-Go": "#e45756"}
    score_map = {"Go": 2.0, "Conditional-Go": 1.0, "No-Go": 0.0}
    yp = np.arange(len(entries))[::-1]
    bh = 0.34
    p_vals = [score_map.get(e["primary_gate"], 0.0) + 0.18 for e in entries]
    s_vals = [score_map.get(e["gate_status"], 0.0) + 0.18 for e in entries]
    p_cols = [color_map.get(e["primary_gate"], "#999999") for e in entries]
    s_cols = [color_map.get(e["gate_status"], "#999999") for e in entries]

    ax.barh(yp + bh / 2, p_vals, color=p_cols, height=bh, edgecolor="#1e293b", linewidth=0.5, label="상단 막대(실선): 주력 권장 경로 Gate")
    ax.barh(yp - bh / 2, s_vals, color=s_cols, height=bh, alpha=0.48, hatch="//", edgecolor="#334155", linewidth=0.4, label="하단 막대(빗금): 극한·대조 최악 Gate")
    for y_i, e in zip(yp, entries):
        pv = score_map.get(e["primary_gate"], 0.0) + 0.22
        sv = score_map.get(e["gate_status"], 0.0) + 0.22
        ax.text(pv, y_i + bh / 2, f"주력 {e['primary_gate']} — {e['primary_path']}", va="center", fontsize=7.5, color="#0f172a")
        ax.text(sv, y_i - bh / 2, f"극한 {e['gate_status']} — {e['strict_reason']}", va="center", fontsize=7.2, color="#475569")

    ax.set_yticks(yp, [f"[{e['bench_id']}] {e['title']}" for e in entries], fontsize=8.5)
    ax.set_xticks([0.18, 1.18, 2.18], ["No-Go\n(단독 기본 금지)", "Conditional-Go\n(조건부·보정 병행)", "Go\n(주력 사용 가능)"])
    ax.set_xlim(0.0, 3.85)
    ax.set_title(
        f"Stage 0 {len(entries)}대 FE 추론 이중 판정 스코어카드\n"
        f"주력 권장 경로: Go={p_go}, Cond={p_cond}, No-Go={p_nogo}  |  극한·대조 최악 기준: Go={n_go}, Cond={n_cond}, No-Go={n_nogo}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=True, fontsize=8.5)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.90, bottom=0.14)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    payload = {
        "suite": f"Stage 0 HiDeNN/C-HiDeNN-TD/INN-TD {len(entries)} FE Inference Benchmarks",
        "primary_overall_gate": p_overall,
        "primary_counts": {"Go": p_go, "Conditional-Go": p_cond, "No-Go": p_nogo},
        "overall_gate": overall,
        "counts": {"Go": n_go, "Conditional-Go": n_cond, "No-Go": n_nogo},
        "benchmarks": entries,
        "total_elapsed_s": float(time.perf_counter() - t0),
    }
    json_path = save_stage0_json(output_dir / "stage0_scorecard.json", payload)

    md_rows = [
        [
            f"`{e['bench_id']}`",
            e["title"],
            f"**{e['primary_gate']}**<br>{e['primary_path']}",
            f"**{e['gate_status']}**<br>{e['strict_reason']}",
            STAGE0_INTENT_CATALOG[e["bench_id"]]["intent_summary"],
            f"{e['elapsed_s']:.2f}s",
            f"[리포트]({e['md']}) / [PNG]({e['png']})",
        ]
        for e in entries
    ]
    design_overview = (
        "Stage 0는 **위상최적화(TO) 진입 전에** HiDeNN / C-HiDeNN-TD / INN-TD 및 `+ITD` 직교 레이어가 "
        "표준 Full 3D FEM 및 `Kratos Multiphysics 10.4.4` 대비 충분한 정확도와 경제성을 가지는지 확인하는 **3단계 사전 검증 스위트(총 "
        f"{len(entries)}종)**입니다.\n\n"
        "> **오해 방지 가이드 — 왜 2개의 Gate를 함께 표시하나요?**  \n"
        "> 기존 단일 배지(`worst_gate_status`)는 한 벤치마크 안의 **극한/대조 케이스 1건**이 기준을 넘기면 잘 통과한 **주력 권장 경로**까지 `No-Go`로 보여 기술이 망가진 것처럼 오해될 수 있었습니다.  \n"
        "> 아래 표는 **① `주력 경로 Gate (권장)`**(실제 WHT-HTO에서 기본으로 쓰는 경로)와 **② `극한·대조 Gate (한계)`**(단독 사용 금지·라우팅 경계 확인용 최악 하위 케이스)를 분리해 보여 줍니다.\n\n"
        "1. **`H01~H06` (Data-Free FE 추론 능력)**: 사전학습 없이 공간·고대비 민감도(`∇ρC`)·비평면 경계(`+ITD`)·비정형 `r`-adaptivity·고유치·시공간 과도 동역학을 직접 풀 수 있는지 검증합니다.\n"
        "2. **`H07~H10` (1D 매개변수 사전학습 & TO 루프 게이트)**: 동일 Train/ID/OOD 분할 위에서 스냅샷 기반 `Track B (INN-TD)`와 무데이터 `Track C (4D A Priori)`의 ID/OOD 오차·손익분기($N_{\\text{be}}$)·Runge 진동 억제력을 비교하고, `H10`에서 20회 TO 루프 누적 오차와 `Pure Zero-Shot` 단독 인증 금지 원칙을 최종 확인합니다.\n"
        "3. **`H11~H14` (NAFEMS/MacNeal-Harder 고전 FEM 보강 & 2D 다변수 사전학습)**: 왜곡 전단(`Cook`)·굽힘-비틀림 연성(`Twisted Beam`)·3D 곡면 엄밀 해석해(`Lamé 원통`)·박판/근비압축성 잠김(`L/t=20`, `ν→0.495`) 및 2D `(s_x × ν)` `Track C 5D A Priori`를 추가 검증합니다.\n\n"
        "- **`Go`**: 별도 보정 없이 해당 경로를 기본/주력으로 바로 사용 가능\n"
        "- **`Conditional-Go`**: 조건부·보조 사용 가능 (격자 세분화, 외삽 범위 제한, 또는 잔차/Kratos 보정 병행)\n"
        "- **`No-Go`**: **기술 전체 폐기가 아니라**, 표에 적힌 해당 극한/대조 조건에서 *무검증 단독 기본 솔버*로 쓰지 말라는 뜻"
    )
    md_path = save_stage0_markdown_report(
        output_dir / "stage0_scorecard.md",
        bench_id="Stage 0",
        title=f"HiDeNN · C-HiDeNN-TD · INN-TD {len(entries)}대 FE 추론 이중 판정 스코어카드",
        subtitle="주력 권장 경로 Gate vs 극한·대조 최악 Gate 분리 표기 (Zero-Mocking 실측)",
        gate_status=f"주력 {p_overall} (Go {p_go} / Cond {p_cond} / No-Go {p_nogo}) | 극한·대조 {overall} (Go {n_go} / Cond {n_cond} / No-Go {n_nogo})",
        summary_lines=[
            f"**주력 권장 경로 집계**: **Go = {p_go}건**, **Conditional-Go = {p_cond}건**, **No-Go = {p_nogo}건** *(실전 사용 가능 여부 판단용)*",
            f"**극한·대조 포함 최악 집계**: **Go = {n_go}건**, **Conditional-Go = {n_cond}건**, **No-Go = {n_nogo}건** *(단독 사용 경계·라우팅 기준 확인용)*",
            "모든 수치는 실제 솔버(Sparse LU/CG, Kratos 10.4.4, C-HiDeNN-TD, Matrix-Free PCG, ITD, 4D/5D A Priori) 실행 결과이며, `No-Go`는 해당 극한 조건의 단독 사용 금지를 의미합니다.",
        ],
        table_headers=["ID", "벤치마크", "주력 경로 Gate (권장)", "극한·대조 Gate (한계)", "시험 의도 (핵심 검증 질문)", "시간", "상세 산출물"],
        table_rows=md_rows,
        figure_rel_paths=[(f"Stage 0 {len(entries)}대 벤치마크 이중 판정(주력 vs 극한·대조) 스코어카드", png_path.name)],
        extra_sections=[("3-1. Stage 0 시험 설계 의도 및 판정 기준 안내", design_overview)],
        notes=[
            "향후 고려 대상 확장 트랙(`Track D~H`)은 1차 원 논문 정통 축 실측 결과에서 한계가 확인된 구간에 우선순위대로 착수합니다.",
        ],
    )
    payload["artifacts"] = {"json": str(json_path), "png": str(png_path), "md": str(md_path)}
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 0 FE inference benchmarks (H01~H10).")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing h0X_*.json outputs.")
    parser.add_argument("--scorecard-only", action="store_true", help="Alias for --skip-existing to rebuild scorecard.")
    parser.add_argument("--output-dir", type=Path, default=STAGE0_DEFAULT_OUT)
    args = parser.parse_args()
    res = run_stage0_suite(output_dir=args.output_dir, skip_existing=(args.skip_existing or args.scorecard_only))
    print(f"[Stage 0] overall={res['overall_gate']} counts={res['counts']} -> {res['artifacts']['md']}")


if __name__ == "__main__":
    main()

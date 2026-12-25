"""Stage 1 [S14]: High-Resolution 3D Suspension Bellcrank Rocker (28x8x16 = 3,584 el, M13)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common_to_highres import STAGE1_DEFAULT_OUT, run_highres_3way_to_benchmark


def run_s14(output_dir: Path = STAGE1_DEFAULT_OUT, *, use_kratos: bool = True, n_iter: int = 28) -> dict[str, Any]:
    return run_highres_3way_to_benchmark(
        bench_id="S14",
        slug="bellcrank_rocker",
        model_id="M13",
        title="3D 서스펜션 벨크랭크 / 로커 링크",
        subtitle="좌측 피벗+반력 핀 고정 및 우하단 레버 끝단 하중(600, 0, -1,000 N)의 힘 방향 전환 구조 3-Way 비교입니다.",
        n_iter=n_iter,
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_s14()

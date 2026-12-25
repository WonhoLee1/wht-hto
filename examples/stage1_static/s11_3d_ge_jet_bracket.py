"""Stage 1 [S11]: High-Resolution 3D GE-Style Jet Engine Bracket (32x12x12 = 4,608 el, M10)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common_to_highres import STAGE1_DEFAULT_OUT, run_highres_3way_to_benchmark


def run_s11(output_dir: Path = STAGE1_DEFAULT_OUT, *, use_kratos: bool = True, n_iter: int = 28) -> dict[str, Any]:
    return run_highres_3way_to_benchmark(
        bench_id="S11",
        slug="ge_jet_bracket",
        model_id="M10",
        title="3D GE형 항공 엔진 브래킷",
        subtitle="바닥 4볼트 고정 + 상부 오프셋 러그 경사 하중(1,000, 0, -1,200 N)에서 다축 아치 스트럿 형성을 3-Way로 비교합니다.",
        n_iter=n_iter,
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_s11()

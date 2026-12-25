"""Stage 1 [S10]: High-Resolution 3D 4-Legged Table / Canopy (20x20x10 = 4,000 el, M09)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common_to_highres import STAGE1_DEFAULT_OUT, run_highres_3way_to_benchmark


def run_s10(output_dir: Path = STAGE1_DEFAULT_OUT, *, use_kratos: bool = True, n_iter: int = 28) -> dict[str, Any]:
    return run_highres_3way_to_benchmark(
        bench_id="S10",
        slug="table_canopy",
        model_id="M09",
        title="3D 4다리 캐노피/테이블 프레임",
        subtitle="바닥 4모서리 핀 지지 + 상판 비설계 데크 균일 하향 하중(-2,000 N)에서 3D 아치형 하중 경로 형성을 3-Way로 비교합니다.",
        n_iter=n_iter,
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_s10()

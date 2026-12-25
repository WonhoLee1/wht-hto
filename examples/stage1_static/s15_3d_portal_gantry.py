"""Stage 1 [S15]: High-Resolution 3D Dual-Wheel Portal Gantry (40x8x12 = 3,840 el, M14)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common_to_highres import STAGE1_DEFAULT_OUT, run_highres_3way_to_benchmark


def run_s15(output_dir: Path = STAGE1_DEFAULT_OUT, *, use_kratos: bool = True, n_iter: int = 28) -> dict[str, Any]:
    return run_highres_3way_to_benchmark(
        bench_id="S15",
        slug="portal_gantry",
        model_id="M14",
        title="3D 이중 휠 포털 갠트리 브리지",
        subtitle="상부 비설계 데크 + 양단 교각 고정 + 0.30L/0.70L 이중 휠 하중(-1,500 N)의 트러스/아치 3-Way 비교입니다.",
        n_iter=n_iter,
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_s15()

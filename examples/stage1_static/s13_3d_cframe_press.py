"""Stage 1 [S13]: High-Resolution 3D C-Frame Press / Crane Hook (24x8x20 = 3,840 el, M12)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common_to_highres import STAGE1_DEFAULT_OUT, run_highres_3way_to_benchmark


def run_s13(output_dir: Path = STAGE1_DEFAULT_OUT, *, use_kratos: bool = True, n_iter: int = 28) -> dict[str, Any]:
    return run_highres_3way_to_benchmark(
        bench_id="S13",
        slug="cframe_press",
        model_id="M12",
        title="3D C-프레임 프레스 / 크레인 훅",
        subtitle="전면 개구부 공극과 상/하 조우 개방 인장 하중(+1,200 N)이 작용하는 이중 내각 C형 경로 3-Way 비교입니다.",
        n_iter=n_iter,
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_s13()

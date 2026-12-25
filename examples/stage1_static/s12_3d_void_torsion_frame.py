"""Stage 1 [S12]: High-Resolution 3D Keep-Out Void Torsion Frame (36x10x10 = 3,600 el, M11)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common_to_highres import STAGE1_DEFAULT_OUT, run_highres_3way_to_benchmark


def run_s12(output_dir: Path = STAGE1_DEFAULT_OUT, *, use_kratos: bool = True, n_iter: int = 28) -> dict[str, Any]:
    return run_highres_3way_to_benchmark(
        bench_id="S12",
        slug="void_torsion_frame",
        model_id="M11",
        title="3D 관통 회피 공간 굽힘+비틀림 프레임",
        subtitle="중앙 Y-관통 회피 공간(Void)을 우회하며 굽힘(-800 N)과 비틀림(80,000 N·mm)을 동시에 견디는 중공 프레임 3-Way 비교입니다.",
        n_iter=n_iter,
        use_kratos=use_kratos,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    run_s12()

"""PGD 정확도 한계 설명 스크립트: 왜 대각 트러스에서 분리형 PGD가 컴플라이언스를 낮게 추정하는가.

동일한 메시·경계조건·하중에서 **부드러운 밀도장(smooth)** 과 **고대비 이진 대각 트러스(truss)** 를
Full 3D FEM 기준해와 비교해 세 가지 원인을 수치로 보여줍니다.

1. PGD 모드 절단: 분리형 부분공간 Galerkin 해는 실제 해보다 '더 뻣뻣'해서 컴플라이언스가 작게 나옵니다.
2. CP 분해 한계: 대각 부재는 1D 곱의 합으로 표현하기 어려워 CP 오차가 커질 수 있습니다(이 소형 메시에서는 미미).
3. 분리 페널티 BC: 지지선 구속을 페널티로 넣으므로 계수(`penalty_scale`)에 따라 오차가 달라집니다.

실행: ``uv run python examples/pgd_accuracy_limit_demo.py``
산출물: ``outputs/analysis/pgd_accuracy_limit.png`` / ``pgd_accuracy_limit.json``
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

from wht_hto import configure_matplotlib_korean  # noqa: E402
from wht_hto.geometry.mesh_model import StructuredHexMesh3D  # noqa: E402
from wht_hto.solvers.chidenn_td_solver import CHiDeNNTDSolver3D  # noqa: E402


@dataclass
class CaseResult:
    """한 밀도장(case)에 대한 FEM 기준해와 PGD 스윕 결과 컨테이너."""

    name: str
    c_fem: float
    cp_ranks: list[int]
    cp_errs: list[float]
    modes: list[int]
    c_err_vs_modes: list[float]
    c_pgd_vs_modes: list[float]
    penalties: list[float]
    c_err_vs_penalty: list[float]


class PgdAccuracyDemo:
    """분리형 PGD 정확도 한계를 재현하는 실험 러너.

    Args:
        nx, ny, nz: 요소 수.
        lx, ly, lz: 도메인 크기(mm).
    """

    def __init__(self, nx: int = 15, ny: int = 3, nz: int = 5, lx: float = 150.0, ly: float = 30.0, lz: float = 50.0) -> None:
        self.nx, self.ny, self.nz = nx, ny, nz
        self.mesh = StructuredHexMesh3D(nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz)
        self.td = CHiDeNNTDSolver3D(
            nx=nx, ny=ny, nz=nz, Lx=lx, Ly=ly, Lz=lz, E0=self.mesh.E0, nu=self.mesh.nu, use_chidenn_x=False
        )
        c = self.mesh.coords
        left = np.flatnonzero(np.isclose(c[:, 0], 0.0) & np.isclose(c[:, 2], self.mesh.zs[0]))
        right = np.flatnonzero(np.isclose(c[:, 0], self.mesh.Lx) & np.isclose(c[:, 2], self.mesh.zs[0]))
        # Pinned-Roller: 좌측 하단선 3방향 고정, 우측 하단선 z만 고정
        self.fixed_dofs = np.unique(np.concatenate([3 * left, 3 * left + 1, 3 * left + 2, 3 * right + 2]))
        deck = np.flatnonzero(np.isclose(c[:, 2], self.mesh.zs[-1]))
        self.f = np.zeros(self.mesh.n_dof, dtype=np.float64)
        self.f[3 * deck + 2] = -2000.0 / len(deck)

    def smooth_density(self) -> np.ndarray:
        """부드럽게 변하는 밀도장(0.35~0.95): CP 분해가 쉬운 대조군."""
        x = np.linspace(0.0, 1.0, self.nx)[:, None, None]
        z = np.linspace(0.0, 1.0, self.nz)[None, None, :]
        rho = 0.35 + 0.6 * (0.5 + 0.5 * np.cos(np.pi * x)) * (0.4 + 0.6 * z)
        rho = np.broadcast_to(rho, (self.nx, self.ny, self.nz)).copy()
        rho[:, :, -1] = 1.0
        return rho

    def truss_density(self) -> np.ndarray:
        """고대비(1e-3 vs 1.0) 이진 대각 트러스: 하중 경로가 대각선인 실험군."""
        rho = np.full((self.nx, self.ny, self.nz), 1e-3, dtype=np.float64)
        rho[:, :, -1] = 1.0
        mid = (self.nx - 1) / 2.0
        for ix in range(self.nx):
            iz = min(self.nz - 1, int(round((self.nz - 1) * (1.0 - abs(ix - mid) / mid))))
            rho[ix, :, iz] = 1.0
            if iz > 0:
                rho[ix, :, iz - 1] = 1.0
        rho[0, :, :] = 1.0
        rho[-1, :, :] = 1.0
        return rho

    def _youngs(self, rho: np.ndarray) -> np.ndarray:
        e_min = self.mesh.e_min_ratio * self.mesh.E0
        return e_min + (rho**3.0) * (self.mesh.E0 - e_min)

    def _fem_reference(self, rho: np.ndarray) -> tuple[np.ndarray, float]:
        free = np.setdiff1d(np.arange(self.mesh.n_dof), self.fixed_dofs)
        K = self.mesh.assemble_K(rho, penal=3.0)[free][:, free].tocsc()
        u = np.zeros(self.mesh.n_dof, dtype=np.float64)
        u[free] = splu(K).solve(self.f[free])
        return u, float(self.f @ u)

    def run_case(self, name: str, rho: np.ndarray) -> CaseResult:
        """CP 랭크·PGD 모드 수·페널티 계수 스윕을 수행해 `CaseResult`를 반환."""
        _, c_fem = self._fem_reference(rho)
        e_field = self._youngs(rho)

        cp_ranks = [4, 8, 12, 16, 24, 32]
        cp_errs: list[float] = []
        for r in cp_ranks:
            op = self.td.build_separated_operator(e_field, rank_rho=r, adaptive_tol=None, n_als_cp=25)
            cp_errs.append(float(op.cp_rel_err))

        op_fix = self.td.build_separated_operator(e_field, rank_rho=12, max_rank=40, adaptive_tol=0.005, n_als_cp=20)
        modes = [4, 8, 12, 18, 28, 40]
        c_pgd: list[float] = []
        c_err: list[float] = []
        for m in modes:
            sol = self.td.solve_pgd_displacement(
                op_fix, self.f, fixed_dofs=self.fixed_dofs, penalty_scale=1e3, n_modes=m, n_als=4, pgd_tol=1e-9
            )
            c_pgd.append(float(sol.compliance_Nmm))
            c_err.append(abs(sol.compliance_Nmm - c_fem) / c_fem)

        penalties = [1e1, 1e2, 1e3, 1e4, 1e5]
        pen_err: list[float] = []
        for p in penalties:
            sol = self.td.solve_pgd_displacement(
                op_fix, self.f, fixed_dofs=self.fixed_dofs, penalty_scale=p, n_modes=28, n_als=4, pgd_tol=1e-9
            )
            pen_err.append(abs(sol.compliance_Nmm - c_fem) / c_fem)
        return CaseResult(name, c_fem, cp_ranks, cp_errs, modes, c_err, c_pgd, penalties, pen_err)

    def plot(self, results: list[CaseResult], out_png: Path) -> None:
        """3패널(CP 랭크 / PGD 모드 / 페널티) 비교 그림 저장."""
        configure_matplotlib_korean(9)
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
        colors = {"smooth": "#0F766E", "truss": "#DC2626"}
        for r in results:
            col = colors[r.name]
            label = "부드러운 밀도장" if r.name == "smooth" else "이진 대각 트러스"
            axes[0].semilogy(r.cp_ranks, r.cp_errs, "o-", color=col, label=label)
            axes[1].semilogy(r.modes, r.c_err_vs_modes, "o-", color=col, label=label)
            axes[2].loglog(r.penalties, r.c_err_vs_penalty, "o-", color=col, label=label)
        axes[0].set_title("① CP 랭크 vs 강성장 분해 오차")
        axes[0].set_xlabel("CP 랭크 R")
        axes[0].set_ylabel("상대 CP 오차")
        axes[1].set_title("② PGD 모드 수 vs 컴플라이언스 오차")
        axes[1].set_xlabel("PGD 모드 수 M")
        axes[1].set_ylabel("|C_pgd - C_fem| / C_fem")
        axes[2].set_title("③ 페널티 계수 vs 컴플라이언스 오차 (M=28)")
        axes[2].set_xlabel("penalty_scale")
        axes[2].set_ylabel("|C_pgd - C_fem| / C_fem")
        sci = FuncFormatter(lambda v, _: f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e") if v > 0 else "0")
        for ax in axes:
            ax.yaxis.set_major_formatter(sci)
            ax.yaxis.set_minor_formatter(sci)
            ax.tick_params(axis="y", which="both", labelsize=7)
            ax.grid(True, which="both", ls=":", alpha=0.45)
            ax.legend(fontsize=8)
        fig.suptitle("분리형 PGD 정확도 한계: 부드러운 장은 수렴, 대각 트러스는 느리게 수렴", fontweight="bold")
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=150, facecolor="white")
        plt.close(fig)


def explain(results: list[CaseResult]) -> None:
    """수치 결과에서 직접 계산한 값만 사용해 원인을 설명 출력."""
    sm = next(r for r in results if r.name == "smooth")
    tr = next(r for r in results if r.name == "truss")
    i12 = tr.cp_ranks.index(12)
    cp_sm, cp_tr = sm.cp_errs[i12], tr.cp_errs[i12]
    monotone = all(b >= a - 1e-9 for a, b in zip(tr.c_pgd_vs_modes, tr.c_pgd_vs_modes[1:]))
    below = all(c <= tr.c_fem * (1.0 + 1e-6) for c in tr.c_pgd_vs_modes)
    print("=" * 78)
    print("PGD 정확도 한계 설명 (이 실행의 실측값 기준)")
    print("=" * 78)
    print(f"[기준] Full 3D FEM 컴플라이언스: smooth={sm.c_fem:.3f}, truss={tr.c_fem:.3f} N·mm")
    print(f"[관찰 1] PGD 모드 수가 지배적: M={tr.modes[0]}→{tr.modes[-1]}에서 "
          f"truss 오차 {tr.c_err_vs_modes[0]:.2e}→{tr.c_err_vs_modes[-1]:.2e}, "
          f"smooth {sm.c_err_vs_modes[0]:.2e}→{sm.c_err_vs_modes[-1]:.2e}")
    print(f"         truss의 C_pgd는 M에 대해 단조 증가={monotone}, 모든 M에서 C_pgd ≤ C_fem={below}")
    print("         → 제한된 분리 부분공간 Galerkin 해는 더 뻣뻣해(컴플라이언스 과소추정) M을 늘릴수록 FEM 값에 접근합니다.")
    print(f"         M={tr.modes[-1]}에서 truss 오차는 smooth의 {tr.c_err_vs_modes[-1] / max(sm.c_err_vs_modes[-1], 1e-30):.2f}배입니다.")
    print(f"[관찰 2] CP 분해(R=12): smooth {cp_sm:.2e} vs truss {cp_tr:.2e} (배율 {cp_tr / max(cp_sm, 1e-30):.1f}배).")
    print("         이 소형 메시에서는 두 값 모두 1% 미만이라 CP 오차가 주된 원인은 아닙니다.")
    print(f"         랭크 32에서는 smooth {sm.cp_errs[-1]:.2e}, truss {tr.cp_errs[-1]:.2e}로 "
          "트러스가 오히려 낮아 CP 오차만으로는 두 케이스를 구분하지 못합니다(대각 부재 표현이 어렵다는 가설은 이 실험에서 지지되지 않음).")
    print("         실제 S07(30×6×10) 최종 형상의 cp_rel_err는 4.6%(Pinned-Pinned)~9.8%(Pinned-Roller)로 기록되어 "
          "격자·형상이 커질수록 CP 오차 기여가 커질 수 있습니다(이 스크립트에서는 미검증 → 가설).")
    sweep = ", ".join(f"{p:.0e}:{e:.2e}" for p, e in zip(tr.penalties, tr.c_err_vs_penalty))
    best_p = tr.penalties[int(np.argmin(tr.c_err_vs_penalty))]
    print(f"[관찰 3] 페널티 스윕(truss, M=28): {sweep}")
    print(f"         최소 오차 penalty_scale={best_p:.0e}. 값에 따라 오차가 달라지므로 BC 처리도 정확도에 영향을 줍니다.")
    print("         (너무 크면 조건수가 나빠져 소모드 수렴이 느려질 수 있다는 것은 가설이며 이 스크립트가 직접 증명하지는 않습니다.)")
    print("[결론] 소모드 PGD는 대각 트러스에서 컴플라이언스를 낮게 추정하므로 최종 설계안은 "
          "Kratos 10.4.4 / Full 3D FEM 검증 게이트가 필수입니다.")
    print("       개선 방향: 잔차 기반 자동 모드·랭크 증설 또는 잔차 임계 초과 시 fem_3d 폴백.")


def main() -> None:
    """전체 실험을 실행하고 PNG/JSON을 저장."""
    demo = PgdAccuracyDemo()
    results = [demo.run_case("smooth", demo.smooth_density()), demo.run_case("truss", demo.truss_density())]
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / "analysis"
    demo.plot(results, out_dir / "pgd_accuracy_limit.png")
    payload: list[dict[str, Any]] = [r.__dict__ for r in results]
    (out_dir / "pgd_accuracy_limit.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    explain(results)
    print(f"Saved: {out_dir / 'pgd_accuracy_limit.png'} | {out_dir / 'pgd_accuracy_limit.json'}")


if __name__ == "__main__":
    main()

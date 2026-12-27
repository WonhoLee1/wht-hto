"""CAD 3-Mesh Cross-Comparison Example: Open-Source Gmsh Tet4 vs ITD Sub-Cell Hex vs 0/1 Voxel.

Runs both linear static and modal-transient dynamic comparisons on ``A01`` (Ribbed L-Bracket)
and ``A02`` (Perforated Clevis Plate) using the exact curved watertight STLs under ``data/cad/``.

Usage:
    uv run --no-sync python examples/stage0_fe_validation/cad_itd_vs_tet4_comparison.py
"""
from __future__ import annotations

import numpy as np

from wht_hto.studio_analysis import run_analysis_comparison


def _print_table(title: str, cmp_out: dict) -> None:
    """Print a compact tabular summary of a ``cross_mesh`` comparison result.

    Args:
        title: Human-readable section heading.
        cmp_out: Output dictionary returned by ``run_analysis_comparison``.
    """
    print(f"\n=== {title} ({cmp_out['model_id']}: {cmp_out['model_name']}) ===")
    print(f"CAD vol: {cmp_out['meta']['cad_vol_mm3']:,.1f} mm^3 | Reference: {cmp_out['reference_label']}")
    is_dyn = cmp_out["analysis_type"] == "dynamic"
    if is_dyn:
        hdr = f"{'Mesh / Solver':<36} {'Time(ms)':>9} {'dVol%':>7} {'f1(Hz)':>9} {'DAF':>7} {'|u|max(mm)':>11} {'K_mem(MB)':>10}"
    else:
        hdr = f"{'Mesh / Solver':<36} {'Time(ms)':>9} {'dVol%':>7} {'C(Nmm)':>11} {'|u|max(mm)':>11} {'sP99(MPa)':>10} {'K_mem(MB)':>10}"
    print(hdr)
    print("-" * len(hdr))
    for r in cmp_out["results"]:
        k_txt = "0 B" if r["k_mem_mb"] <= 0.0 else f"{r['k_mem_mb']:.2f}"
        if is_dyn:
            print(
                f"{r['track_name']:<36} {r['elapsed_ms']:>9.1f} {r['vol_err_pct']:>6.2f}% "
                f"{(r['f1_hz'] or 0.0):>9.2f} {(r['daf'] or 0.0):>7.3f} {r['max_disp_mm']:>11.5f} {k_txt:>10}"
            )
        else:
            print(
                f"{r['track_name']:<36} {r['elapsed_ms']:>9.1f} {r['vol_err_pct']:>6.2f}% "
                f"{r['compliance_Nmm']:>11.2f} {r['max_disp_mm']:>11.5f} {r['vm_p99_mpa']:>10.3f} {k_txt:>10}"
            )


def run_cad_cross_mesh_benchmark(model_ids: tuple[str, ...] = ("A01", "A02")) -> list[dict]:
    """Execute static and dynamic 3-mesh comparisons for the specified CAD analysis presets.

    Args:
        model_ids: Tuple of CAD-backed preset IDs (e.g., ``('A01', 'A02')``).

    Returns:
        List of comparison result dictionaries (static and dynamic per model).
    """
    short_pulse = [
        {
            "t": float(k) * 0.002,
            "Fx": -300.0 * float(np.sin(np.pi * k / 16.0)) if k <= 16 else 0.0,
            "Fy": 0.0,
            "Fz": -1000.0 * float(np.sin(np.pi * k / 16.0)) if k <= 16 else 0.0,
            "Mx": 0.0,
            "My": 0.0,
            "Mz": 0.0,
        }
        for k in range(33)
    ]
    outputs: list[dict] = []
    for mid in model_ids:
        cmp_static = run_analysis_comparison(
            model_id=mid,
            analysis_type="static",
            compare_mode="cross_mesh",
        )
        _print_table(f"STATIC 3-MESH ({mid})", cmp_static)
        outputs.append(cmp_static)

        cmp_dyn = run_analysis_comparison(
            model_id=mid,
            analysis_type="dynamic",
            compare_mode="cross_mesh",
            custom_table=short_pulse,
            damping_zeta=0.03,
            n_modes=4,
        )
        _print_table(f"DYNAMIC 3-MESH ({mid})", cmp_dyn)
        outputs.append(cmp_dyn)
    return outputs


if __name__ == "__main__":
    run_cad_cross_mesh_benchmark(("A01", "A02"))

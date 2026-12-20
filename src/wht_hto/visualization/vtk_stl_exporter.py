"""ParaView Legacy VTK exporter for structured 3D topology density & stress fields."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def export_structured_vtk(
    path: str | Path,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    cell_fields: dict[str, np.ndarray],
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    lines = [
        "# vtk DataFile Version 3.0",
        "WHT-HTO Structured Grid",
        "ASCII",
        "DATASET RECTILINEAR_GRID",
        f"DIMENSIONS {len(xs)} {len(ys)} {len(zs)}",
        f"X_COORDINATES {len(xs)} double",
        " ".join(f"{v:.6f}" for v in xs),
        f"Y_COORDINATES {len(ys)} double",
        " ".join(f"{v:.6f}" for v in ys),
        f"Z_COORDINATES {len(zs)} double",
        " ".join(f"{v:.6f}" for v in zs),
        f"CELL_DATA {nx * ny * nz}",
    ]
    for name, arr in cell_fields.items():
        # VTK rectilinear cell ordering is Fortran (x fastest, then y, then z)
        vals = np.asarray(arr, dtype=np.float64).reshape(nx, ny, nz).ravel(order="F")
        lines.append(f"SCALARS {name} double 1")
        lines.append("LOOKUP_TABLE default")
        lines.extend(f"{v:.6e}" for v in vals)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out

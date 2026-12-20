"""WHT-HTO Lightweight Local CAE Web App (FastAPI + No-Build Three.js 60fps WebGL)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from wht_hto.examples_catalog import list_models, run_interactive_to_job

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = REPO_ROOT / "data" / "profiles"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="WHT-HTO Interactive Dynamic TO Studio", version="1.7.1")


class StaticLoadCase(BaseModel):
    name: str = "LC-1"
    weight: float = Field(default=1.0, gt=0.0)
    bc_type: Literal["force", "displacement"] = "force"
    force_N: list[float] = Field(default_factory=lambda: [0.0, 0.0, -1000.0])
    moment_Nmm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    disp_mm: list[float] = Field(default_factory=lambda: [0.0, 0.0, -1.0])
    rot_deg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class RunJobRequest(BaseModel):
    model_id: str = "M05"
    analysis_type: Literal["static", "dynamic"] = "dynamic"
    E_mpa: float = Field(default=70000.0, gt=0.0)
    nu: float = Field(default=0.33, ge=0.0, lt=0.5)
    density_kg_m3: float = Field(default=2700.0, gt=0.0)
    vol_frac: float = Field(default=0.35, gt=0.1, lt=0.9)
    n_iter: int = Field(default=8, ge=1, le=40)
    force_N: list[float] | None = None
    moment_Nmm: list[float] | None = None
    load_scale: float = Field(default=1.0, gt=0.05, le=10.0)
    static_loadcases: list[StaticLoadCase] | None = None
    dynamic_source: str | None = None
    custom_table: list[dict[str, float]] | None = None
    process_constraint: Literal["none", "single_draw", "extrusion", "am_overhang"] = "none"
    symmetry: Literal["none", "1-pln-y", "1-pln-z", "2-pln-yz"] | None = None


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    profiles = sorted(p.name for p in PROFILES_DIR.glob("*.csv")) if PROFILES_DIR.exists() else []
    return {"models": list_models(), "profiles": profiles}


@app.get("/api/profile/{name}")
def get_profile_preview(name: str) -> dict[str, Any]:
    p = (PROFILES_DIR / name).resolve()
    if not p.exists() or p.parent != PROFILES_DIR.resolve():
        raise HTTPException(status_code=404, detail=f"Profile not found: {name}")
    df = pd.read_csv(p)
    stride = max(1, len(df) // 25)
    cols = ["t", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    rows = df.iloc[::stride][cols].round(2).to_dict(orient="records")
    return {"name": name, "total_rows": len(df), "rows": rows}


@app.post("/api/run")
def run_job(req: RunJobRequest) -> dict[str, Any]:
    try:
        return run_interactive_to_job(
            model_id=req.model_id,
            analysis_type=req.analysis_type,
            E_mpa=req.E_mpa,
            nu=req.nu,
            density_kg_m3=req.density_kg_m3,
            vol_frac=req.vol_frac,
            n_iter=req.n_iter,
            force_N=req.force_N,
            moment_Nmm=req.moment_Nmm,
            load_scale=req.load_scale,
            static_loadcases=[lc.model_dump() for lc in req.static_loadcases] if req.static_loadcases else None,
            dynamic_source=req.dynamic_source,
            custom_table=req.custom_table,
            process_constraint=req.process_constraint,
            symmetry=req.symmetry,
            profiles_dir=PROFILES_DIR,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="127.0.0.1", port=8000, reload=True)

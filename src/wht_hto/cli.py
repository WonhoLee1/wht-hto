"""Command-line entrypoints for WHT-HTO (environment diagnostics & 3D CAE web app launcher)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from wht_hto import __version__, is_kratos_available, list_models
from wht_hto.backends.device_manager import resolve_compute_context
from wht_hto.config import ComputeConfig


def print_info() -> None:
    """Print WHT-HTO version, compute backend, Kratos status, and available preset models."""
    ctx = resolve_compute_context(ComputeConfig())
    print(f"WHT-HTO v{__version__}")
    print(f"  Python          : {sys.version.split()[0]}")
    print(
        f"  Compute Backend : {ctx.active_backend} "
        f"(device={ctx.active_device}, precision={ctx.precision}, "
        f"warp={ctx.warp_available}, jax={ctx.jax_available})"
    )
    print(f"  Kratos 10.4.4   : {'Available' if is_kratos_available() else 'Not installed (optional --extra kratos)'}")
    models = list_models()
    id_range = f"{models[0]['id']}..{models[-1]['id']}" if models else "none"
    print(f"  Preset Models   : {len(models)} models ({id_range})")


def launch_app(argv: list[str] | None = None) -> None:
    """Launch the FastAPI + No-Build Three.js 3D CAE workbench."""
    parser = argparse.ArgumentParser(description="Launch WHT-HTO 3D CAE Web Workbench")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit(
            "FastAPI/Uvicorn not installed. Run: uv sync --extra app"
        ) from exc

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    uvicorn.run("app.server:app", host=args.host, port=args.port, reload=args.reload)

"""Optional CyIPOPT (COIN-OR IPOPT) backend for large-scale multi-constraint nonlinear TO."""
from __future__ import annotations

try:
    import cyipopt  # type: ignore  # noqa: F401

    HAS_IPOPT = True
except Exception:  # pragma: no cover
    HAS_IPOPT = False

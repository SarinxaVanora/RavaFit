from __future__ import annotations

import sys
import os
from pathlib import Path

# SolverHost is launched with Python -I in production. Isolated mode deliberately
# does not prepend the script directory to sys.path, so establish our own trusted
# local module root before importing sibling runtime modules.
SOLVER_TOOLS = Path(__file__).resolve().parent
_solver_tools = str(SOLVER_TOOLS)
if _solver_tools not in sys.path:
    sys.path.insert(0, _solver_tools)

# The host also sets this before launch. Direct CPU/Linux invocations use
# the same conservative limit to avoid oversubscribing independent fits.
os.environ.setdefault("NUMBA_NUM_THREADS","2" if (os.cpu_count() or 1)>=8 else "1")
import server_core as _server
from core_fit_entrypoint import install_core_fit_entrypoint


_original_load_production_module = _server._load_production_module


def _load_production_module():
    production = _original_load_production_module()
    install_core_fit_entrypoint(production)
    return production


_server._load_production_module = _load_production_module


if __name__ == "__main__":
    if "--health-json" in sys.argv[1:]:
        raise SystemExit(_server._health_cli())
    _server.main()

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
from thread_budget import prepare_pool
_default_numba_threads=prepare_pool()
if __name__ == "__main__":
    from rpc_stdio import reserve
    reserve()
import server_core as _server
from numba import set_num_threads
set_num_threads(_default_numba_threads)
if __name__ == "__main__":
    if "--health-json" in sys.argv[1:]:
        raise SystemExit(_server._health_cli())
    _server.main()

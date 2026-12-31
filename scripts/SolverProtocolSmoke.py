"""Exercise the exact runtime stdout contract, including native/child diagnostics.

Runs with the embedded interpreter in Windows packaging CI and system Python
in Linux unit CI. No solver assets or scientific packages are necessary.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    solver = args.runtime.resolve() / "solver"
    script = r'''
import os
import subprocess
import sys
sys.path.insert(0, sys.argv[1])
from rpc_stdio import reserve
reserve()
print("python import diagnostic", flush=True)
import server_core

def noisy(payload):
    print("pass 0 exposed hidden triangles 2 unexpected other 0", flush=True)
    sys.__stdout__.write("original Python stream diagnostic\n")
    sys.__stdout__.flush()
    os.write(1, b"raw descriptor diagnostic\n")
    subprocess.run([sys.executable, "-I", "-c", "print('child diagnostic')"], check=True)
    if os.name == "nt":
        from ctypes import WinDLL, byref, wintypes, c_void_p, c_char_p
        kernel = WinDLL("kernel32", use_last_error=True)
        kernel.GetStdHandle.argtypes = (wintypes.DWORD,)
        kernel.GetStdHandle.restype = wintypes.HANDLE
        kernel.WriteFile.argtypes = (wintypes.HANDLE, c_char_p, wintypes.DWORD,
                                    c_void_p, c_void_p)
        kernel.WriteFile.restype = wintypes.BOOL
        data = b"Win32 native diagnostic\n"
        written = wintypes.DWORD()
        assert kernel.WriteFile(kernel.GetStdHandle(wintypes.DWORD(-11)),
                                data, len(data), byref(written), None)
        assert written.value == len(data)
    if payload.get("fail"):
        raise ValueError("expected RPC error")
    return {"ok": True, "result": "valid response"}
server_core.METHODS["noisy"] = noisy
server_core.main()
'''
    requests = [{"id": 1, "method": "noisy"}, {"id": 2, "method": "noisy", "payload": {"fail": True}},
                {"id": 3, "method": "noisy"}]
    result = subprocess.run(
        [sys.executable, "-I", "-u", "-c", script, str(solver)],
        input="".join(json.dumps(row) + "\n" for row in requests),
        text=True, encoding="utf-8", capture_output=True, check=True, timeout=60)
    lines = result.stdout.splitlines()
    assert len(lines) == 3, repr(result.stdout)
    replies = [json.loads(line) for line in lines]
    assert [r["id"] for r in replies] == [1, 2, 3]
    assert replies[0]["ok"] and replies[2]["ok"] and not replies[1]["ok"]
    assert "expected RPC error" in replies[1]["error"]
    for diagnostic in ["python import diagnostic", "pass 0 exposed hidden triangles",
                       "original Python stream diagnostic", "raw descriptor diagnostic",
                       "child diagnostic", "expected RPC error"]:
        assert diagnostic in result.stderr, repr(result.stderr)
    if sys.platform == "win32":
        assert "Win32 native diagnostic" in result.stderr, repr(result.stderr)
    # Also exercise the actual entry point. Invalid method avoids depending on
    # scientific imports and still must yield exactly one structured error.
    entry = subprocess.run([sys.executable, "-I", "-u", str(solver / "server.py")],
                           input='{"id":42,"method":"not_a_real_method"}\n',
                           text=True, encoding="utf-8", capture_output=True, check=True, timeout=60)
    reply = json.loads(entry.stdout)
    assert reply["id"] == 42 and not reply["ok"] and "Unknown solver method" in reply["error"]
    assert len(entry.stdout.splitlines()) == 1
    print("SOLVER_RPC_STDOUT_ISOLATION_OK")


if __name__ == "__main__":
    main()

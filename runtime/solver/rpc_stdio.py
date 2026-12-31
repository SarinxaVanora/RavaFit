"""Reserve the original stdout pipe for SolverHost JSON responses only.

Scientific Python and native libraries (including child processes) may emit
diagnostics during a solve. Redirect the actual process output descriptor, not
just Python's print(), before importing any solver dependencies.
"""
import os
import sys

_response_stream = None


def reserve():
    global _response_stream
    if _response_stream is not None:
        return _response_stream
    sys.stdout.flush()
    sys.stderr.flush()
    fd = sys.stdout.fileno()
    diagnostic_fd = sys.stderr.fileno()
    response_fd = os.dup(fd)
    try:
        os.dup2(diagnostic_fd, fd)
        if os.name == "nt":
            # Native code can write directly to the Win32 standard handle
            # instead of the Python/MSVCRT descriptor.
            import ctypes
            from ctypes import wintypes
            import msvcrt
            set_std_handle = ctypes.WinDLL("kernel32", use_last_error=True).SetStdHandle
            set_std_handle.argtypes = (wintypes.DWORD, wintypes.HANDLE)
            set_std_handle.restype = wintypes.BOOL
            if not set_std_handle(wintypes.DWORD(-11), msvcrt.get_osfhandle(fd)):
                raise ctypes.WinError(ctypes.get_last_error())
        _response_stream = os.fdopen(response_fd, "w", encoding="utf-8",
                                     newline="\n", buffering=1)
    except BaseException:
        os.close(response_fd)
        raise
    # Python diagnostics now inherit stderr's encoding/error policy. The
    # original __stdout__ also targets stderr through the redirected descriptor.
    sys.stdout = sys.stderr
    return _response_stream


def response_stream():
    return _response_stream if _response_stream is not None else sys.stdout

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party"
# UniDepthV2 variant -> Hugging Face id. "s" is the model of Parts 2 and 3; "l" only replicates Part 3 (PART3_PLAN.md section 10).
UNIDEPTH = {"s": "lpiccinelli/unidepth-v2-vits14", "l": "lpiccinelli/unidepth-v2-vitl14"}


def add_third_party(name):
    """Make an official repo under third_party/ importable (we run Python with -I, so nothing is on sys.path by default)."""
    path = str(THIRD_PARTY / name)
    if path not in sys.path:
        sys.path.insert(0, path)


def disable_power_throttling():
    """Ask Windows not to throttle this process. Returns True if the request was accepted; a no-op elsewhere.

    Left to itself, Windows may run a process started from a background shell in its power-saving
    QoS class, which on a hybrid CPU means the efficiency cores. The loops timed in this project
    are bound by host-side work, so the same code then takes about twice as long (measured:
    39.6 ms throttled against 20.3 ms per image for UniDepthV2-S, same images, one process).
    Every script that reports a time calls this first, so that its numbers do not depend on
    which window had the focus.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    # ProcessPowerThrottling = 4; control the execution-speed bit (0x1) and leave it cleared = never throttle
    state = PowerThrottlingState(Version=1, ControlMask=0x1, StateMask=0x0)
    return bool(kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))

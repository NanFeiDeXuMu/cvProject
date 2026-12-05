import sys
import time

import numpy as np
import torch


class GpuProfiler:
    """Per-call wall time (synchronized) and peak allocated GPU memory over a run."""

    def __init__(self, device="cuda"):
        self.device = device
        self.times = []
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.times.append(time.perf_counter() - self._t0)
        return False

    def summary(self, skip_first=0):
        t = np.array(self.times[skip_first:]) * 1000.0
        peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else float("nan")
        return {
            "calls": int(t.size),
            "ms_mean": float(t.mean()) if t.size else float("nan"),
            "ms_std": float(t.std()) if t.size else float("nan"),
            "peak_mem_MiB": float(peak),
        }


def disable_power_throttling():
    """Ask Windows not to throttle this process. Returns True if the request was accepted; a no-op elsewhere.

    Left to itself, Windows may run a process started from a background shell in its power-saving
    QoS class, which on a hybrid CPU means the efficiency cores. The inference loops here are
    bound by single-thread host work, so the same code then takes about twice as long per image
    (measured: 39.6 ms throttled against 20.3 ms on the same images in one process). Timing
    scripts call this first so that their numbers do not depend on which window had the focus.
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


def hardware_string():
    if not torch.cuda.is_available():
        return "CPU"
    p = torch.cuda.get_device_properties(0)
    return f"{p.name} ({p.total_memory / 2**30:.0f} GB), torch {torch.__version__}, CUDA {torch.version.cuda}"

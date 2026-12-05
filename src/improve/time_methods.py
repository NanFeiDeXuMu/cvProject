"""Part 3 efficiency: the unchanged model against the fixed-focal method, timed back to back.

Interleaved rounds over the same test images (RGB only; no ground truth is read), each round
after its own warm-up, with the same timed region as run_unidepth.py (preprocessing, forward
pass, copy of the depth map to host memory).

Identical code measured about 20 ms and about 40 ms per image in different sessions on this
machine. The cause is Windows throttling background processes onto efficiency cores (see
utils.profiler.disable_power_throttling). One round is therefore timed as launched, for the
record, and the reported rounds run after the process has opted out of throttling. A CPU-only
and a GPU-only reference loop are timed in every round to show which side moves.

Usage: python -I src/improve/time_methods.py [--images 200] [--rounds 3]
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from src.nyu.run_unidepth import fixed_focal_K, load_model, network_input_size, predict
from src.utils import ROOT
from src.utils.profiler import GpuProfiler, disable_power_throttling, hardware_string


def cpu_reference_ms():
    """A fixed single-thread Python workload."""
    t0 = time.perf_counter()
    total = 0
    for i in range(400_000):
        total += (i * i) % 7
    return (time.perf_counter() - t0) * 1000


def gpu_reference_ms():
    """A fixed GPU workload with almost no host-side work."""
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        x @ x
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    f = json.load(open(ROOT / "results/part3_frozen.json"))["parameters"]["M2"]["f"]
    settings = [("M0 unchanged (RGB only)", None), (f"M2 fixed focal {f:g} px", fixed_focal_K(f))]
    rgb = np.load(ROOT / "data/nyu/test_rgb.npy", mmap_mode="r")[:args.images]
    images = [np.array(im) for im in rgb]  # read from disk before timing
    model = load_model()
    net_w, net_h = network_input_size(model)
    gpu_reference_ms()  # first call pays for cuBLAS start-up

    rows = []
    for r in range(-1, args.rounds):  # round -1 runs as launched, the rest with throttling off
        if r == 0:
            accepted = disable_power_throttling()
        qos = "as launched (system-managed)" if r < 0 else "throttling off" if accepted else "as launched (opt-out not available)"
        cpu_ms, gpu_ms = cpu_reference_ms(), gpu_reference_ms()
        for name, K in settings:
            for _ in range(args.warmup):
                predict(model, images[0], K)
            prof = GpuProfiler()
            for im in images:
                with prof:
                    depth, _ = predict(model, im, K)
                    depth.cpu().numpy()
            rows.append({"setting": name, "round": r, "process_qos": qos, **prof.summary(), "cpu_reference_ms": cpu_ms, "gpu_reference_ms": gpu_ms})
    df = pd.DataFrame(rows)
    df["images"], df["net_input"], df["precision"] = args.images, f"{net_w}x{net_h}", "FP16 autocast"
    df["hardware"], df["measured_at"] = hardware_string(), datetime.now().astimezone().isoformat(timespec="seconds")
    df.to_csv(ROOT / "results/part3_efficiency.csv", index=False, float_format="%.3f")

    summary = df[df["round"] >= 0].groupby("setting", sort=False).agg(ms_mean=("ms_mean", "mean"), ms_min_round=("ms_mean", "min"), ms_max_round=("ms_mean", "max"),
                                                                    peak_mem_MiB=("peak_mem_MiB", "max"))
    print(df[["setting", "round", "process_qos", "ms_mean", "ms_std", "peak_mem_MiB", "cpu_reference_ms", "gpu_reference_ms"]].to_string(index=False, float_format="%.2f"))
    print("\n" + summary.to_string(float_format="%.2f"))
    extra = summary.ms_mean.iloc[1] - summary.ms_mean.iloc[0]
    print(f"\nfixed focal costs {extra:+.2f} ms per image ({100 * extra / summary.ms_mean.iloc[0]:+.1f}%); {hardware_string()}")


if __name__ == "__main__":
    main()

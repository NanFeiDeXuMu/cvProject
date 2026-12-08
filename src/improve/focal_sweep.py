"""Part 3, E2: response tables on the NYU *train* split. This script never opens the test split.

For the model's own camera ("raw", from the predictions saved by run_unidepth.py --split train),
for NYU's calibrated camera (diagnostic) and for each fixed focal length f, it stores per train image
  - the metric table over calibration.SCALES,
  - the prediction at N_SAMPLES fixed pixels inside the evaluation mask (for the sparse / noisy
    calibration experiments),
  - the median(GT / pred) ratio and the camera head's own intrinsics.
Full depth maps of the fixed-camera passes are not kept.

Stage 1 runs a coarse focal grid plus the label-free consensus focal (median of the model's own fx
over the train images). Stage 2 adds four focals around the coarse minimum and then the
parabola-refined minimum itself, so the fitted focal is always a value that was actually evaluated.
Finished settings are skipped on re-runs.

No plotting here: matplotlib after torch's OpenMP runtime aborts on Windows. fit_calibration.py draws.

Usage: python -I src/nyu/run_unidepth.py --split train      (once, first)
       python -I src/improve/focal_sweep.py [--model s]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from tqdm import tqdm

from src.improve.calibration import ABS_REL, N_SAMPLES, ONE, SCALES, argmin_parabola, run_names, sample_pixels, scale_table
from src.nyu.run_unidepth import NYU_K, fixed_focal_K, load_model, predict
from src.utils import ROOT, UNIDEPTH
from src.utils.metrics import NYU_MAX_DEPTH, NYU_MIN_DEPTH, nyu_eval_mask

COARSE = [360, 400, 440, 470, 490, 505, 518.86, 535, 550, 600, 640, 700]  # px; 518.86 is NYU's calibrated fx
REFINE = [0.96, 0.98, 1.02, 1.04]  # multiples of the coarse minimum
SAME = 0.003  # focals closer than 0.3% count as already evaluated


def metric_table(p, g, scales):
    """[S, 7] metrics of one image at every scale, on the GPU. Same math and order as utils.metrics.depth_metrics."""
    out = []
    for s in scales.split(32):
        q = (s[:, None] * p[None]).clamp(NYU_MIN_DEPTH, NYU_MAX_DEPTH)
        d = q - g
        ratio = torch.maximum(q / g, g / q)
        out.append(torch.stack([
            (d.abs() / g).mean(1), d.pow(2).mean(1).sqrt(), (ratio < 1.25).double().mean(1),
            (d.pow(2) / g).mean(1), (q.log() - g.log()).pow(2).mean(1).sqrt(),
            (ratio < 1.25**2).double().mean(1), (ratio < 1.25**3).double().mean(1),
        ], 1))
    return torch.cat(out)


class Train:
    """Train images, ground truth, evaluation masks and the fixed sample pixels."""

    def __init__(self, out):
        self.rgb = np.load(ROOT / "data/nyu/train_rgb.npy", mmap_mode="r")
        self.gt = np.load(ROOT / "data/nyu/train_depth.npy", mmap_mode="r")
        self.n = len(self.gt)
        self.scales = torch.from_numpy(SCALES).cuda()
        self.masks = [nyu_eval_mask(np.asarray(self.gt[i])) for i in tqdm(range(self.n), desc="masks")]
        self.sample_idx = np.stack([sample_pixels(m, i) for i, m in enumerate(self.masks)])
        gt_samples = np.stack([np.asarray(self.gt[i]).ravel()[self.sample_idx[i]] for i in range(self.n)])
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "common.npz", gt_samples=gt_samples, sample_idx=self.sample_idx, scales=SCALES)

    def score(self, i, depth):
        """depth: 480x640 float32 GPU tensor -> (table [S, 7], samples [n], median GT / pred)."""
        mask = torch.from_numpy(self.masks[i]).cuda()
        g = torch.from_numpy(np.asarray(self.gt[i])).cuda()[mask].double()
        p = depth[mask].double()
        ratio = (g / p.clamp(min=NYU_MIN_DEPTH)).median()
        samples = depth.flatten()[torch.from_numpy(self.sample_idx[i]).cuda()]
        return metric_table(p, g, self.scales).float().cpu().numpy(), samples.cpu().numpy(), float(ratio)

    def run(self, path, depth_of, **extra):
        """Score every train image with depth_of(i) -> (depth, predicted K) and save one npz."""
        table = np.empty((self.n, len(SCALES), 7), np.float32)
        samples = np.empty((self.n, N_SAMPLES), np.float32)
        ratio = np.empty(self.n, np.float32)
        K_pred = np.empty((self.n, 3, 3), np.float32)
        for i in tqdm(range(self.n), desc=path.stem):
            depth, K = depth_of(i)
            table[i], samples[i], ratio[i] = self.score(i, depth)
            K_pred[i] = K
        np.savez(path, table=table, samples=samples, med_ratio=ratio, K_pred=K_pred, **extra)
        return table[:, ONE, ABS_REL].mean()


def fixed_path(out, f):
    return out / f"fx_{f:07.2f}.npz"


def evaluated(out):
    """{focal: mean train AbsRel at scale 1} of every fixed-focal pass on disk."""
    return {float(d["fx"]): float(d["table"][:, ONE, ABS_REL].mean()) for d in map(np.load, sorted(out.glob("fx_*.npz")))}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="s", choices=list(UNIDEPTH), help="UniDepthV2 variant")
    names = run_names(ap.parse_args().model)
    OUT = names.sweep
    train = Train(OUT)

    # raw: tables from the saved unchanged-model predictions, no inference
    raw_depth = np.load(ROOT / f"outputs/nyu/{names.pred}_train_depth.npy", mmap_mode="r")
    raw_K = np.load(ROOT / f"outputs/nyu/{names.pred}_train_intrinsics.npy")
    assert len(raw_depth) == train.n
    if not (OUT / "raw.npz").exists():
        train.run(OUT / "raw.npz", lambda i: (torch.from_numpy(np.array(raw_depth[i])).cuda(), raw_K[i]))
    raw = np.load(OUT / "raw.npz")
    for i in (0, 1, 2):  # the GPU tables must agree with the numpy protocol code
        ref = scale_table(np.asarray(raw_depth[i]), np.asarray(train.gt[i]), train.masks[i], scales=[0.9, 1.0])
        got = raw["table"][i][[int(np.argmin(np.abs(SCALES - 0.9))), ONE]]
        assert np.allclose(got, ref, rtol=1e-4, atol=1e-5), (i, got, ref)

    model = load_model(names.variant)

    def fixed(K):
        def depth_of(i):
            depth, K_pred = predict(model, train.rgb[i], K)
            return depth, K_pred.cpu().numpy()
        return depth_of

    def run_focal(f):
        f = round(float(f), 2)
        if any(abs(f / done - 1) < SAME for done in evaluated(OUT)):
            return
        train.run(fixed_path(OUT, f), fixed(fixed_focal_K(f)), fx=f)

    if not (OUT / "nyuK.npz").exists():
        train.run(OUT / "nyuK.npz", fixed(NYU_K))

    consensus = round(float(np.median(raw_K[:, 0, 0])), 2)  # A1: needs no ground truth
    for f in COARSE + [consensus]:
        run_focal(f)

    done = evaluated(OUT)
    coarse_best = min(done, key=done.get)
    for m in REFINE:
        run_focal(coarse_best * m)

    done = dict(sorted(evaluated(OUT).items()))
    run_focal(np.exp(argmin_parabola(np.log(list(done)), list(done.values()))))

    done = dict(sorted(evaluated(OUT).items()))
    print(f"\n{names.label}, raw (model's own camera): train AbsRel {raw['table'][:, ONE, ABS_REL].mean():.4f}, "
          f"median fx {consensus:.2f} px, median GT/pred {np.median(raw['med_ratio']):.3f}")
    print(f"NYU calibrated K (diagnostic): train AbsRel {np.load(OUT / 'nyuK.npz')['table'][:, ONE, ABS_REL].mean():.4f}")
    for f, a in done.items():
        print(f"  fixed f = {f:7.2f} px   train AbsRel {a:.4f}" + ("   <- minimum" if a == min(done.values()) else ""))


if __name__ == "__main__":
    main()

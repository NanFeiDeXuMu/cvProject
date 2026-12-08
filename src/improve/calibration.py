"""Part 3 calibration library: constants and fitting routines shared by the sweep, the fit and the tests.

numpy / scipy only (no torch), and nothing in here opens the test split.

Everything is fitted from *response tables* built once on NYU train by focal_sweep.py:

    table[i, j, m] = METRIC_NAMES[m] of train image i when its prediction is multiplied by SCALES[j]

(scaled first, then clipped to the evaluation range: the same order as the test protocol). There is
one table per camera setting: "raw" (the model's own camera estimate) and one per fixed focal length.
M1 (global depth scale) moves along the scale axis of the raw table; M2 (global focal length) picks
one focal table at scale 1.
"""
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from src.utils import ROOT, UNIDEPTH
from src.utils.metrics import METRIC_NAMES, NYU_MAX_DEPTH, NYU_MIN_DEPTH, depth_metrics

SCALES = np.round(np.arange(0.60, 1.6001, 0.005), 3)  # 201 values
ONE = int(np.argmin(np.abs(SCALES - 1.0)))  # SCALES[ONE] == 1.0
N_SAMPLES = 2000  # pixels kept per train image for the sparse / noisy calibration experiments
ABS_REL = METRIC_NAMES.index("abs_rel")
F_REF = 550.0  # px; only centers the regressor of fit_focal_regression
assert SCALES[ONE] == 1.0


def run_names(variant="s"):
    """Where the Part 3 files of one UniDepthV2 variant live. ViT-S keeps the names of the first round."""
    assert variant in UNIDEPTH, variant
    tag = "" if variant == "s" else f"vit{variant}_"
    return SimpleNamespace(
        variant=variant,
        label=f"UniDepthV2-{variant.upper()}",
        pred=f"unidepthv2_{variant}",  # outputs/nyu/<pred>_<split>_depth.npy
        tag=tag,  # results/part3_<tag>*.csv
        sweep=ROOT / "outputs/part3" / f"train_sweep{tag and '_' + tag[:-1]}",
        frozen=ROOT / "results" / f"part3_{tag}frozen.json",
    )


# ---------- tables ----------

def scale_table(pred, gt, mask, scales=SCALES):
    """Reference (slow) numpy table for one image: [len(scales), len(METRIC_NAMES)]."""
    return np.array([[depth_metrics(s * pred, gt, mask)[k] for k in METRIC_NAMES] for s in scales])


def sample_pixels(mask, i, n=N_SAMPLES):
    """n flat pixel indices inside the evaluation mask of image i; the same ones on every call."""
    idx = np.flatnonzero(mask)
    return np.random.default_rng(10_000 + i).choice(idx, n, replace=idx.size < n)


def at_scale(table, s):
    """Metrics of every image at scale s (one number or one per image): [N, S, M] -> [N, M], linear in s."""
    s = np.broadcast_to(np.clip(np.asarray(s, np.float64), SCALES[0], SCALES[-1]), table.shape[:1])
    pos = (s - SCALES[0]) / (SCALES[1] - SCALES[0])
    j = np.clip(np.floor(pos).astype(int), 0, len(SCALES) - 2)
    w = (pos - j)[:, None]
    rows = np.arange(len(table))
    return (1 - w) * table[rows, j] + w * table[rows, j + 1]


def load_sweep(folder):
    """Read everything focal_sweep.py wrote. Focal tables are sorted by focal length."""
    common = np.load(folder / "common.npz")
    raw = np.load(folder / "raw.npz")
    fixed = sorted((np.load(p) for p in folder.glob("fx_*.npz")), key=lambda d: float(d["fx"]))
    out = SimpleNamespace(
        gt_samples=common["gt_samples"].astype(np.float64),
        raw_table=raw["table"].astype(np.float64),
        raw_samples=raw["samples"].astype(np.float64),
        raw_ratio=raw["med_ratio"].astype(np.float64),
        fx_pred=raw["K_pred"][:, 0, 0].astype(np.float64),
        focals=np.array([float(d["fx"]) for d in fixed]),
        tables=np.stack([d["table"] for d in fixed]).astype(np.float64),  # [F, N, S, M]
        samples=np.stack([d["samples"] for d in fixed]).astype(np.float64),  # [F, N, n]
        ratios=np.stack([d["med_ratio"] for d in fixed]).astype(np.float64),  # [F, N]
    )
    nyu_k = folder / "nyuK.npz"
    out.nyuK_table = np.load(nyu_k)["table"].astype(np.float64) if nyu_k.exists() else None
    assert np.array_equal(common["scales"], SCALES), "tables were built with a different scale grid"
    return out


# ---------- cross-validation folds ----------

def scene_folds(scenes, k=5, seed=0):
    """Fold id per image. All frames of a scene share a fold; folds are balanced in image count."""
    scenes = np.asarray(scenes)
    names, counts = np.unique(scenes, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(names))
    order = order[np.argsort(-counts[order], kind="stable")]  # largest scenes first, random among equals
    size, fold_of = np.zeros(k, int), {}
    for j in order:
        f = int(np.argmin(size))
        fold_of[names[j]] = f
        size[f] += counts[j]
    return np.array([fold_of[s] for s in scenes])


# ---------- one-dimensional fits ----------

def zero_crossing(x, y):
    """x where y, sampled on increasing x, first crosses zero (linear interpolation); nan if it never does."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    for j in range(len(x) - 1):
        if y[j] == 0 or y[j] * y[j + 1] < 0:
            return float(x[j] - y[j] * (x[j + 1] - x[j]) / (y[j + 1] - y[j]))
    return float(x[-1]) if y[-1] == 0 else float("nan")


def argmin_parabola(x, y):
    """Minimum of y(x) on a grid, refined with the parabola through the lowest point and its neighbours."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    j = int(np.argmin(y))
    if j == 0 or j == len(x) - 1:
        return float(x[j])
    (x0, x1, x2), (y0, y1, y2) = x[j - 1:j + 2], y[j - 1:j + 2]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denom
    return float(-b / (2 * a)) if a > 0 else float(x[j])


def fit_scale(table):
    """M1: the global depth scale that minimizes the mean per-image AbsRel of these images."""
    return argmin_parabola(SCALES, table[:, :, ABS_REL].mean(0))


def fit_focal(tables):
    """M2: index of the focal table [F, n, S, M] with the lowest mean per-image AbsRel at scale 1."""
    return int(np.argmin(tables[:, :, ONE, ABS_REL].mean(1)))


def fit_focal_and_scale(tables):
    """A3: focal index and residual depth scale minimizing the mean AbsRel jointly."""
    curve = tables[:, :, :, ABS_REL].mean(1)  # [F, S]
    k = int(np.argmin(curve.min(1)))
    return k, argmin_parabola(SCALES, curve[k])


def focal_regression_scale(params, fx_pred):
    """A2: per-image depth scale predicted from the model's own focal estimate, log s = a + b log(f / F_REF)."""
    a, b = params
    return np.exp(a + b * np.log(fx_pred / F_REF))


def fit_focal_regression(table, fx_pred):
    """A2: (a, b) minimizing the mean per-image AbsRel; no re-inference, raw predictions only."""
    loss = lambda p: at_scale(table, focal_regression_scale(p, fx_pred))[:, ABS_REL].mean()
    start = np.array([np.log(fit_scale(table)), 0.0])
    simplex = start + np.array([[0, 0], [0.02, 0], [0, 0.1]])
    return minimize(loss, start, method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 1e-5, "fatol": 1e-8}).x


# ---------- fits from pixel samples ----------

def sample_abs_rel(p, g):
    """Mean over images of the per-image AbsRel on sampled pixels. p, g: [n, pixels]."""
    return (np.abs(np.clip(p, NYU_MIN_DEPTH, NYU_MAX_DEPTH) - g) / g).mean(1).mean()


def fit_power(p, g):
    """A4: (s, gamma) of Z' = s * Z**gamma minimizing the sampled AbsRel."""
    logp = np.log(np.clip(p, NYU_MIN_DEPTH, None))
    loss = lambda q: sample_abs_rel(np.exp(q[0] + q[1] * logp), g)
    start = np.array([0.0, 1.0])
    simplex = start + np.array([[0, 0], [0.05, 0], [0, 0.05]])
    log_s, gamma = minimize(loss, start, method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 1e-5, "fatol": 1e-8}).x
    return float(np.exp(log_s)), float(gamma)


def fit_scale_from_points(p, g):
    """Global scale from a handful of (prediction, reference depth) points.

    argmin_s mean |s p - g| / g = argmin_s sum (p / g) |s - g / p|, a weighted median of g / p.
    Exact for the unclipped AbsRel; the clip at 10 m touches too few pixels to matter here.
    """
    p, g = np.ravel(p), np.ravel(g)
    r, w = g / p, p / g
    order = np.argsort(r)
    cum = np.cumsum(w[order])
    return float(r[order][np.searchsorted(cum, 0.5 * cum[-1])])


def fit_focal_from_points(p_by_focal, g):
    """Index of the focal whose predictions at these points have the lowest AbsRel. p_by_focal: [F, points]."""
    p = np.clip(p_by_focal.reshape(len(p_by_focal), -1), NYU_MIN_DEPTH, NYU_MAX_DEPTH)
    return int(np.argmin((np.abs(p - np.ravel(g)) / np.ravel(g)).mean(1)))

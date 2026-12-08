"""Part 3, E1 + E3-E5: fit the calibration candidates on NYU train, cross-validate them, choose the
primary method with the rule fixed in PART3_PLAN.md, and freeze everything the test run will use.

Reads train data only: the response tables from focal_sweep.py, train_meta.json and, for the
power-law ablation, the saved train predictions. Writes results/part3_*.csv and, once,
results/part3_frozen.json. An existing freeze is kept unless --refreeze is given, so that nothing
can be re-fitted by accident after the test split has been scored.

--model l fits the UniDepthV2-L replication (PART3_PLAN.md section 10) into results/part3_vitl_*.

Usage: python -I src/improve/fit_calibration.py [--refreeze] [--model s]
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.improve.calibration import (ABS_REL, N_SAMPLES, ONE, SCALES, argmin_parabola, at_scale, fit_focal,
                                     fit_focal_and_scale, fit_focal_from_points, fit_focal_regression, fit_power,
                                     fit_scale, fit_scale_from_points, focal_regression_scale, load_sweep, run_names,
                                     scene_folds)
from src.utils import ROOT, UNIDEPTH
from src.utils.metrics import METRIC_NAMES, NYU_MIN_DEPTH, depth_metrics, nyu_eval_mask

RES = ROOT / "results"
NYU_FX = 518.8579  # NYU toolbox calibration; used for reporting only, never for fitting
K_FOLDS, SEED = 5, 0

LABELS = {
    "M0": ("{model}, unchanged", 0, "nothing"),
    "M1": ("global depth scale: Z' = s Z", 1, "train depth"),
    "M2": ("global focal length: infer with K(f)", 1, "train depth"),
    "A1": ("consensus focal: infer with K(median predicted fx)", 0, "train RGB only"),
    "A2": ("depth scale from the predicted focal: log s = a + b log fx", 2, "train depth"),
    "A3": ("global focal length + residual depth scale", 2, "train depth"),
    "A4": ("power law: Z' = s Z^gamma", 2, "train depth"),
    "D1": ("diagnostic: per-image median scale (uses each image's own GT)", 0, "oracle"),
    "D2": ("diagnostic: NYU calibrated K", 0, "camera calibration file"),
}
RULE = ("Primary = whichever of M1 / M2 has the lower out-of-fold AbsRel on train (5 folds grouped by scene); "
        "if M2 wins by less than one fold-to-fold standard deviation, take the simpler M1. "
        "The standard deviation is the larger of std(M2 fold means) and std(per-fold M1 - M2 differences).")
EXPECTED = {  # written in PART3_PLAN.md before any fit: section 2 for ViT-S, section 10.2 for ViT-L
    "s": {
        "Q1": "s* in [0.94, 0.97]; M1 lowers test AbsRel by at most 5% relative; images already too near get worse",
        "Q2": "f* in [500, 540] px; M2 test AbsRel in [0.090, 0.095]",
        "Q3": "f* varies less across scene types than s*; <= 10 labelled images reach 98% of the full-fit gain",
        "Q4": "after a per-image oracle scale, more than half of the raw error remains",
    },
    "l": {
        "1": "M0 test AbsRel in [0.05, 0.08]",
        "2": "median predicted fx on train within 5% of 518.9 px; fewer than 2% of train images below 400 px",
        "3": "s* in [0.96, 1.02]; M1 lowers test AbsRel by less than 5% relative",
        "4": "M2 lowers test AbsRel by less than 10% relative; f* in [480, 519] px",
        "5": "the selection rule picks M1",
        "6": "alpha = d log depth / d log focal in [0.3, 0.6]",
        "7": "the calibrated K (D2) lowers test AbsRel by less than 10% relative",
    },
}


def build_methods(sw, pred_all, gt_all):
    """name -> (fit(train idx) -> params, score(params, idx) -> [n, metrics])."""
    nearest = lambda f: int(np.argmin(np.abs(np.log(sw.focals / f))))

    def power_scores(p, idx):  # exact, from the full train predictions
        rows = []
        for i in idx:
            gt = np.asarray(gt_all[i])
            pred = p["s"] * np.clip(np.asarray(pred_all[i], np.float64), NYU_MIN_DEPTH, None) ** p["gamma"]
            rows.append([depth_metrics(pred, gt, nyu_eval_mask(gt))[k] for k in METRIC_NAMES])
        return np.array(rows)

    def fit_a3(tr):
        k, s = fit_focal_and_scale(sw.tables[:, tr])
        return {"f": sw.focals[k], "s": s}

    return {
        "M0": (lambda tr: {}, lambda p, te: sw.raw_table[te, ONE]),
        "M1": (lambda tr: {"s": fit_scale(sw.raw_table[tr])}, lambda p, te: at_scale(sw.raw_table[te], p["s"])),
        "M2": (lambda tr: {"f": sw.focals[fit_focal(sw.tables[:, tr])]}, lambda p, te: sw.tables[nearest(p["f"]), te, ONE]),
        # A1 uses the evaluated focal closest to the median predicted fx of the fitting images
        "A1": (lambda tr: {"f": sw.focals[nearest(np.median(sw.fx_pred[tr]))], "median_fx_pred": np.median(sw.fx_pred[tr])},
               lambda p, te: sw.tables[nearest(p["f"]), te, ONE]),
        "A2": (lambda tr: dict(zip("ab", fit_focal_regression(sw.raw_table[tr], sw.fx_pred[tr]))),
               lambda p, te: at_scale(sw.raw_table[te], focal_regression_scale((p["a"], p["b"]), sw.fx_pred[te]))),
        "A3": (fit_a3, lambda p, te: at_scale(sw.tables[nearest(p["f"]), te], p["s"])),
        "A4": (lambda tr: dict(zip(("s", "gamma"), fit_power(sw.raw_samples[tr], sw.gt_samples[tr]))), power_scores),
        "D1": (lambda tr: {}, lambda p, te: at_scale(sw.raw_table[te], sw.raw_ratio[te])),
        "D2": (lambda tr: {}, lambda p, te: sw.nyuK_table[te, ONE]),
    }


def continuous_focal(sw, idx):
    """AbsRel-optimal focal of a set of images, refined between grid points (reporting only)."""
    return float(np.exp(argmin_parabola(np.log(sw.focals), sw.tables[:, idx, ONE, ABS_REL].mean(1))))


def clean(obj):
    """numpy scalars -> plain Python, for JSON."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    return round(float(obj), 6) if isinstance(obj, (float, np.floating)) else int(obj) if isinstance(obj, np.integer) else obj


def train_diagnostics(sw):
    """E1: does the train split show what the Part 2 diagnostics showed on test?"""
    fx, ratio = sw.fx_pred, sw.raw_ratio
    q = lambda a, p: float(np.percentile(a, p))
    return {
        "images": len(fx),
        "abs_rel": sw.raw_table[:, ONE, ABS_REL].mean(),
        "rmse": sw.raw_table[:, ONE, 1].mean(),
        "delta1": sw.raw_table[:, ONE, 2].mean(),
        "median_gt_over_pred": np.median(ratio), "ratio_q25": q(ratio, 25), "ratio_q75": q(ratio, 75),
        "images_pred_too_far_10pct": int((ratio < 0.9).sum()), "images_pred_too_near_10pct": int((ratio > 1.1).sum()),
        "median_fx_pred": np.median(fx), "fx_pred_over_nyu_fx": np.median(fx) / NYU_FX,
        "images_fx_below_400": int((fx < 400).sum()), "images_fx_560_640": int(((fx >= 560) & (fx < 640)).sum()),
        "corr_fx_error_vs_ratio": np.corrcoef(fx / NYU_FX - 1, ratio)[0, 1],
        "abs_rel_fx_below_400": sw.raw_table[fx < 400, ONE, ABS_REL].mean() if (fx < 400).any() else None,  # ViT-L has none
    }


def focal_response(sw):
    """E2 summary: one row per evaluated focal, plus how strongly predicted depth follows the given focal."""
    rows = []
    for k, f in enumerate(sw.focals):
        t = sw.tables[k]
        s_best = fit_scale(t)
        q25, q50, q75 = np.percentile(1 / sw.ratios[k], [25, 50, 75])  # per-image median(pred / GT)
        rows.append({"fx": f, "abs_rel": t[:, ONE, ABS_REL].mean(), "rmse": t[:, ONE, 1].mean(), "delta1": t[:, ONE, 2].mean(),
                     "pred_over_gt_q25": q25, "pred_over_gt_median": q50, "pred_over_gt_q75": q75,
                     "best_residual_scale": s_best, "abs_rel_with_residual_scale": at_scale(t, s_best)[:, ABS_REL].mean()})
    # alpha_i = d log(depth) / d log(focal) for image i: 1 would mean depth simply proportional to the focal given
    x, y = np.log(sw.focals), -np.log(sw.ratios)  # log pred = log gt - log ratio, and gt is fixed per image
    slope = lambda sel: ((x[sel] - x[sel].mean())[:, None] * (y[sel] - y[sel].mean(0))).sum(0) / ((x[sel] - x[sel].mean()) ** 2).sum()
    near = np.abs(np.log(sw.focals / NYU_FX)) < 0.13
    alpha = {"all_focals": slope(np.ones_like(near)), "within_13pct_of_nyu_fx": slope(near)}
    return pd.DataFrame(rows), {k: {"median": np.median(v), "q25": np.percentile(v, 25), "q75": np.percentile(v, 75)} for k, v in alpha.items()}


def cross_validate(methods, folds):
    """Out-of-fold metrics [N, metrics] per method, per-fold means and per-fold parameters."""
    n = len(folds)
    oof = {m: np.empty((n, len(METRIC_NAMES))) for m in methods}
    fold_mean = {m: [] for m in methods}
    fold_params = {m: [] for m in methods}
    for k in range(K_FOLDS):
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        for m, (fit, score) in methods.items():
            params = fit(tr)
            oof[m][te] = score(params, te)
            fold_mean[m].append(oof[m][te].mean(0))
            fold_params[m].append(clean(params))
    return oof, {m: np.array(v) for m, v in fold_mean.items()}, fold_params


def sample_efficiency(sw, repeats=200):
    """E4: how many labelled images, how many depth points per image, and how much noise can the calibration take?

    Each draw fits M1 and M2 on n random train images and scores all three on the remaining ones.
    'all' uses every pixel of the chosen images; otherwise m random pixels per image whose reference
    depth is multiplied by exp(sigma * N(0, 1)). Fitted scales are limited to the tabulated 0.6-1.6.
    """
    rng = np.random.default_rng(SEED)
    n_total = len(sw.fx_pred)
    everything = np.arange(n_total)
    conditions = [("all", 0.0)] + [(m, s) for m in (1, 10, 100) for s in (0.0, 0.05, 0.10, 0.20)]
    rows = []
    for n in (1, 2, 5, 10, 20, 50, 100, 200):
        for m, sigma in conditions:
            err = {"M0": [], "M1": [], "M2": []}
            par = {"M1": [], "M2": []}
            for _ in range(repeats):
                sel = rng.choice(n_total, n, replace=False)
                rest = np.setdiff1d(everything, sel)
                if m == "all":
                    s, k = fit_scale(sw.raw_table[sel]), fit_focal(sw.tables[:, sel])
                else:
                    rows_, cols = sel[:, None], rng.choice(N_SAMPLES, m, replace=False)
                    g = sw.gt_samples[rows_, cols] * np.exp(sigma * rng.standard_normal((n, m)))
                    s = float(np.clip(fit_scale_from_points(sw.raw_samples[rows_, cols], g), SCALES[0], SCALES[-1]))
                    k = fit_focal_from_points(sw.samples[:, rows_, cols], g)
                err["M0"].append(sw.raw_table[rest, ONE, ABS_REL].mean())
                err["M1"].append(at_scale(sw.raw_table[rest], s)[:, ABS_REL].mean())
                err["M2"].append(sw.tables[k, rest, ONE, ABS_REL].mean())
                par["M1"].append(s)
                par["M2"].append(sw.focals[k])
            base = np.array(err["M0"])
            for name in ("M1", "M2"):
                e, p = np.array(err[name]), np.array(par[name])
                rows.append({"images": n, "points_per_image": m, "noise_sigma": sigma, "method": name,
                             "heldout_abs_rel_mean": e.mean(), "heldout_abs_rel_p05": np.percentile(e, 5),
                             "heldout_abs_rel_median": np.median(e), "heldout_abs_rel_p95": np.percentile(e, 95),
                             "unchanged_abs_rel_mean": base.mean(), "frac_draws_better_than_unchanged": (e < base).mean(),
                             "param_mean": p.mean(), "param_std": p.std()})
    return pd.DataFrame(rows)


def leave_scene_type_out(sw, scene_types, min_images=20):
    """E5: fit on every other scene type, score on the held-out one. 'own' = fitted on the held-out type itself."""
    rows = []
    for t in sorted(set(scene_types)):
        te, tr = np.flatnonzero(scene_types == t), np.flatnonzero(scene_types != t)
        if len(te) < min_images:
            continue
        s, k = fit_scale(sw.raw_table[tr]), fit_focal(sw.tables[:, tr])
        s_own, k_own = fit_scale(sw.raw_table[te]), fit_focal(sw.tables[:, te])
        m1, m2 = at_scale(sw.raw_table[te], s)[:, ABS_REL].mean(), sw.tables[k, te, ONE, ABS_REL].mean()
        rows.append({"scene_type": t, "images": len(te), "M0_abs_rel": sw.raw_table[te, ONE, ABS_REL].mean(),
                     "M1_abs_rel": m1, "M2_abs_rel": m2, "s_from_other_types": s, "s_own": s_own,
                     "f_from_other_types": sw.focals[k], "f_own": continuous_focal(sw, te),
                     "M1_regret": m1 - at_scale(sw.raw_table[te], s_own)[:, ABS_REL].mean(),
                     "M2_regret": m2 - sw.tables[k_own, te, ONE, ABS_REL].mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refreeze", action="store_true", help="overwrite an existing freeze")
    ap.add_argument("--model", default="s", choices=list(UNIDEPTH), help="UniDepthV2 variant")
    args = ap.parse_args()
    names = run_names(args.model)
    FROZEN = names.frozen
    res = lambda stem: RES / f"part3_{names.tag}{stem}"
    descriptions = {m: LABELS[m][0].format(model=names.label) for m in LABELS}
    RES.mkdir(exist_ok=True)

    sw = load_sweep(names.sweep)
    meta = json.load(open(ROOT / "data/nyu/train_meta.json"))
    scenes, scene_types = np.array([m["scene"] for m in meta]), np.array([m["scene_type"] for m in meta])
    n = len(meta)
    assert sw.raw_table.shape[0] == sw.tables.shape[1] == n == 795, (sw.raw_table.shape, sw.tables.shape, n)
    pred_all = np.load(ROOT / f"outputs/nyu/{names.pred}_train_depth.npy", mmap_mode="r")
    gt_all = np.load(ROOT / "data/nyu/train_depth.npy", mmap_mode="r")
    methods = build_methods(sw, pred_all, gt_all)
    everything = np.arange(n)

    # E1
    diag = train_diagnostics(sw)
    pd.DataFrame([diag]).to_csv(res("train_diagnostics.csv"), index=False, float_format="%.4f")
    print(f"{names.label}\nE1 train diagnostics:", json.dumps(clean(diag), indent=1))

    # E2 summary
    response, alpha = focal_response(sw)
    response.to_csv(res("focal_response.csv"), index=False, float_format="%.5f")
    print("\nE2 focal response (train):\n" + response.to_string(index=False, float_format="%.4f"))
    print("alpha = d log depth / d log focal:", json.dumps(clean(alpha)))

    # E3
    folds = scene_folds(scenes, K_FOLDS, SEED)
    oof, fold_mean, fold_params = cross_validate(methods, folds)
    full = {m: clean(fit(everything)) for m, (fit, _) in methods.items()}
    cv_rows = []
    for m in methods:
        _, n_params, uses = LABELS[m]
        row = {"method": m, "description": descriptions[m], "fitted_params": n_params, "uses": uses}
        row.update({f"oof_{k}": oof[m][:, j].mean() for j, k in enumerate(METRIC_NAMES)})
        row["fold_std_abs_rel"] = fold_mean[m][:, ABS_REL].std(ddof=1)
        row["images_better_than_M0"] = int((oof[m][:, ABS_REL] < oof["M0"][:, ABS_REL] - 0.005).sum())
        row["images_worse_than_M0"] = int((oof[m][:, ABS_REL] > oof["M0"][:, ABS_REL] + 0.005).sum())
        row["params_full_train"] = json.dumps(full[m])
        row["params_per_fold"] = json.dumps(fold_params[m])
        cv_rows.append(row)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(res("cv.csv"), index=False, float_format="%.5f")
    per_image = pd.DataFrame({"i": everything, "scene": scenes, "scene_type": scene_types, "fold": folds,
                              "fx_pred": sw.fx_pred, "median_gt_over_pred": sw.raw_ratio,
                              **{f"abs_rel_{m}": oof[m][:, ABS_REL] for m in methods}})
    per_image.to_csv(res("cv_per_image.csv"), index=False, float_format="%.5f")
    print("\nE3 out-of-fold results on train (5 folds grouped by scene):")
    print(cv[["method", "description", "oof_abs_rel", "oof_rmse", "oof_delta1", "fold_std_abs_rel",
              "images_better_than_M0", "images_worse_than_M0", "params_full_train"]].to_string(index=False, float_format="%.4f"))

    diff = fold_mean["M1"][:, ABS_REL] - fold_mean["M2"][:, ABS_REL]
    advantage = float(oof["M1"][:, ABS_REL].mean() - oof["M2"][:, ABS_REL].mean())
    fold_std = float(max(fold_mean["M2"][:, ABS_REL].std(ddof=1), diff.std(ddof=1)))
    primary = "M2" if advantage > fold_std else "M1"
    print(f"\nSelection: M2 is better than M1 by {advantage:.4f} AbsRel out of fold; fold std {fold_std:.4f} -> primary = {primary}")

    # E4, E5
    eff = sample_efficiency(sw)
    eff.to_csv(res("sample_efficiency.csv"), index=False, float_format="%.5f")
    clean_rows = eff[(eff.points_per_image == "all")]
    print("\nE4 calibration from n images, all pixels, no noise (held-out train AbsRel, mean over 200 draws):")
    print(clean_rows.pivot(index="images", columns="method", values="heldout_abs_rel_mean").to_string(float_format="%.4f"))
    lso = leave_scene_type_out(sw, scene_types)
    lso.to_csv(res("leave_scene_type_out.csv"), index=False, float_format="%.5f")
    print("\nE5 leave one scene type out:\n" + lso.to_string(index=False, float_format="%.4f"))

    # freeze
    if FROZEN.exists() and not args.refreeze:
        print(f"\n{FROZEN.name} already exists and was left untouched (use --refreeze to replace it).")
        return
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    frozen = {
        "model": UNIDEPTH[names.variant],
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "code_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes_at_freeze": bool(git("status", "--porcelain")),
        "fitted_on": {"split": "NYU Depth V2 train", "images": n, "scenes": len(set(scenes)), "test_images_used": 0},
        "protocol": "480x640, crop [45:471, 41:601], GT in [0.001, 10] m, correction applied before clipping the "
                    "prediction to that range, per-image metrics averaged over images, no test-time alignment",
        "selection_rule": RULE,
        "selection": {"oof_abs_rel": {m: oof[m][:, ABS_REL].mean() for m in methods}, "M2_advantage_over_M1": advantage,
                      "fold_std": fold_std, "primary": primary},
        "parameters": full,
        "camera_for_focal_methods": "fx = fy = f, principal point (320, 240); see run_unidepth.fixed_focal_K",
        "test_rows": {"main": ["M0", "M1", "M2", "A1"], "ablation": ["A2", "A3", "A4"], "diagnostic": ["D1", "D2"]},
        "descriptions": descriptions,
        "expectations_written_before_fitting": EXPECTED[names.variant],
        "train_findings": {"diagnostics": diag, "alpha_dlogdepth_dlogfocal": alpha,
                           "evaluated_focals_px": sw.focals, "continuous_optimal_focal_px": continuous_focal(sw, everything)},
    }
    json.dump(clean(frozen), open(FROZEN, "w"), indent=2)
    print(f"\nfroze results/{FROZEN.name}: primary = {primary}, parameters = {json.dumps(clean(full))}")


if __name__ == "__main__":
    main()

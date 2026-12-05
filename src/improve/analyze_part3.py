"""Part 3, E7: analysis of the frozen test results, plus two train-side follow-ups.

Reads per-image results that are already on disk; fits and selects nothing. All of it was done
after the test split had been scored, so it describes the result and cannot be used to choose a
method. Comparisons that were not rows of the freeze are labelled post hoc.

Writes results/part3_analysis.json (the numbers quoted in the README and report) and the small
tables the figures are drawn from.

Usage: python -I src/improve/analyze_part3.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.utils import ROOT
from src.utils.metrics import nyu_eval_mask

RES = ROOT / "results"
NYU_FX = 518.8579
SHORT_FOCAL = 400.0  # px; the model's own focal estimates below this form a separate cluster
SAME = 0.005  # |change in AbsRel| below this counts as unchanged
FAR_BINS = [0, 3, 4, 5, 6, 7, 8, 11]  # m, 95th percentile of GT depth inside the evaluation mask


def depth_stats(split):
    """Median and 95th percentile of GT depth inside the evaluation mask, per image."""
    gt = np.load(ROOT / f"data/nyu/{split}_depth.npy", mmap_mode="r")
    rows = []
    for i in range(len(gt)):
        g = np.asarray(gt[i])
        rows.append((i, *np.percentile(g[nyu_eval_mask(g)], [50, 95])))
    return pd.DataFrame(rows, columns=["i", "gt_median", "gt_p95"])


def paired(a, b, rng, draws=10_000):
    """Mean of a - b over images with a bootstrap 95% interval."""
    d = np.asarray(a) - np.asarray(b)
    lo, hi = np.percentile(d[rng.integers(0, len(d), (draws, len(d)))].mean(1), [2.5, 97.5])
    return {"mean": d.mean(), "ci_lo": lo, "ci_hi": hi, "better": int((d < -SAME).sum()), "worse": int((d > SAME).sum())}


def cluster_rows(split, t):
    """Images whose focal the model estimates below SHORT_FOCAL against all the others."""
    rows = []
    for name, sel in (("focal < 400 px", t.fx_pred < SHORT_FOCAL), ("others", t.fx_pred >= SHORT_FOCAL)):
        g = t[sel]
        rows.append({"split": split, "group": name, "images": len(g), "scenes": g.scene.nunique(),
                     "median_fx_pred": g.fx_pred.median(), "median_gt_over_pred": g.ratio.median(),
                     "median_gt_depth_m": g.gt_median.median(), "median_gt_p95_m": g.gt_p95.median(),
                     "abs_rel_M0": g.M0.mean(), "abs_rel_M1": g.M1.mean(), "abs_rel_M2": g.M2.mean()})
    return rows


def share_by_far_depth(split, t):
    cut = pd.cut(t.gt_p95, FAR_BINS)
    g = t.assign(far_depth_bin=cut, short=t.fx_pred < SHORT_FOCAL).groupby("far_depth_bin", observed=False)
    out = g.agg(images=("short", "size"), short_focal=("short", "sum"), share=("short", "mean")).reset_index()
    out.insert(0, "split", split)
    return out


def binned(t, column, edges, labels):
    g = t.assign(bin=pd.cut(t[column], edges, labels=labels)).groupby("bin", observed=False)
    return g.agg(images=("M0", "size"), M0=("M0", "mean"), M1=("M1", "mean"), M2=("M2", "mean"), D2=("D2", "mean"), D1=("D1", "mean"),
                 frac_worse_M1=("M1", lambda s: (s - t.M0[s.index] > SAME).mean()),
                 frac_worse_M2=("M2", lambda s: (s - t.M0[s.index] > SAME).mean())).reset_index()


def main():
    rng = np.random.default_rng(0)
    frozen = json.load(open(RES / "part3_frozen.json"))
    P = frozen["parameters"]

    # ---------- test: one row per image ----------
    long = pd.read_csv(RES / "part3_test_per_image.csv")
    base = long[long.method == "M0"].set_index("i")[["scene", "scene_type", "fx_pred", "median_gt_over_pred"]].rename(columns={"median_gt_over_pred": "ratio"})
    t = base.join(long.pivot(index="i", columns="method", values="abs_rel")).join(depth_stats("test").set_index("i")).reset_index()
    t.to_csv(RES / "part3_test_analysis_per_image.csv", index=False, float_format="%.5f")
    mean = t.mean(numeric_only=True)

    by_ratio = binned(t, "ratio", [0, 0.90, 0.97, 1.03, 1.10, 9], ["< 0.90 (too far)", "0.90-0.97", "0.97-1.03 (right)", "1.03-1.10", "> 1.10 (too near)"])
    by_ratio.to_csv(RES / "part3_test_by_raw_scale_ratio.csv", index=False, float_format="%.4f")
    by_depth = binned(t, "gt_median", [0, 1.5, 2.5, 3.5, 99], ["< 1.5 m", "1.5-2.5 m", "2.5-3.5 m", "> 3.5 m"])
    by_depth.insert(2, "median_gt_over_pred", t.groupby(pd.cut(t.gt_median, [0, 1.5, 2.5, 3.5, 99]), observed=False).ratio.median().to_numpy())
    by_depth.to_csv(RES / "part3_test_by_scene_depth.csv", index=False, float_format="%.4f")

    # failure cases, each picked by a fixed rule
    d1, d2 = t.M1 - t.M0, t.M2 - t.M0
    rules = [("largest AbsRel increase under M1", d1.idxmax()), ("largest AbsRel increase under M2", d2.idxmax()),
             ("largest AbsRel left after a per-image oracle scale", t.D1.idxmax()), ("largest AbsRel decrease under M2", d2.idxmin())]
    cases = pd.DataFrame([{"rule": rule, **t.loc[j, ["i", "scene_type", "fx_pred", "ratio", "gt_median", "M0", "M1", "M2", "D1", "D2"]].to_dict()} for rule, j in rules])
    cases.to_csv(RES / "part3_failure_cases.csv", index=False, float_format="%.4f")

    # ---------- train: the short-focal cluster ----------
    cv = pd.read_csv(RES / "part3_cv_per_image.csv").rename(columns={"median_gt_over_pred": "ratio", "abs_rel_M0": "M0", "abs_rel_M1": "M1", "abs_rel_M2": "M2"})
    tr = cv[["i", "scene", "scene_type", "fx_pred", "ratio", "M0", "M1", "M2"]].merge(depth_stats("train"), on="i")
    tr.to_csv(RES / "part3_train_image_stats.csv", index=False, float_format="%.5f")
    pd.DataFrame(cluster_rows("train", tr) + cluster_rows("test", t)).to_csv(RES / "part3_short_focal_cluster.csv", index=False, float_format="%.4f")
    share = pd.concat([share_by_far_depth("train", tr), share_by_far_depth("test", t)])
    share.to_csv(RES / "part3_short_focal_share_by_depth.csv", index=False, float_format="%.4f")

    # ---------- why the fitted focal is shorter than the calibrated one (train) ----------
    r = pd.read_csv(RES / "part3_focal_response.csv")
    f_unbiased = float(np.exp(np.interp(0.0, np.log(r.pred_over_gt_median), np.log(r.fx))))  # median(pred / GT) = 1
    at = lambda f: r.iloc[(r.fx - f).abs().argmin()]
    focal_gap = {
        "nyu_calibrated_fx": NYU_FX, "pred_over_gt_median_at_calibrated_fx": at(NYU_FX).pred_over_gt_median,
        "focal_with_unbiased_median_depth": f_unbiased, "abs_rel_optimal_scale_at_that_focal": at(f_unbiased).best_residual_scale,
        "fitted_focal": P["M2"]["f"], "pred_over_gt_median_at_fitted_focal": at(P["M2"]["f"]).pred_over_gt_median,
        "note": "calibrated -> unbiased focal is the model's own depth bias under the true camera; unbiased -> fitted focal "
                "is AbsRel preferring slightly short predictions (overestimates cost more than underestimates)",
    }

    # ---------- expectations written before fitting ----------
    lso = pd.read_csv(RES / "part3_leave_scene_type_out.csv")
    eff = pd.read_csv(RES / "part3_sample_efficiency.csv", dtype={"points_per_image": str})
    e10 = eff[(eff.points_per_image == "all") & (eff.images == 10) & (eff.method == "M2")].iloc[0]
    cvt = pd.read_csv(RES / "part3_cv.csv").set_index("method").oof_abs_rel
    gain10 = (e10.unchanged_abs_rel_mean - e10.heldout_abs_rel_mean) / (cvt["M0"] - cvt["M2"])
    near = t.ratio > 1.10
    rel = lambda m: (mean.M0 - mean[m]) / mean.M0
    cv_of = lambda s: s.std(ddof=1) / s.mean()
    scorecard = [
        {"expectation": "s* in [0.94, 0.97]", "outcome": P["M1"]["s"], "held": 0.94 <= P["M1"]["s"] <= 0.97, "where": "train fit"},
        {"expectation": "M1 lowers test AbsRel by at most 5% relative", "outcome": rel("M1"), "held": rel("M1") <= 0.05, "where": "test"},
        {"expectation": "images already predicted too near get worse under M1", "outcome": {"M0": t.M0[near].mean(), "M1": t.M1[near].mean(), "images": int(near.sum())},
         "held": t.M1[near].mean() > t.M0[near].mean(), "where": "test, median GT/pred > 1.10"},
        {"expectation": "f* in [500, 540] px", "outcome": P["M2"]["f"], "held": 500 <= P["M2"]["f"] <= 540, "where": "train fit"},
        {"expectation": "M2 test AbsRel in [0.090, 0.095]", "outcome": mean.M2, "held": 0.090 <= mean.M2 <= 0.095, "where": "test"},
        {"expectation": "f* varies less across scene types than s*", "outcome": {"cv_f_own": cv_of(lso.f_own), "cv_s_own": cv_of(lso.s_own)},
         "held": cv_of(lso.f_own) < cv_of(lso.s_own), "where": "train, per scene type"},
        {"expectation": "<= 10 labelled images reach 98% of the full-fit gain", "outcome": gain10, "held": gain10 >= 0.98, "where": "train, M2, all pixels"},
        {"expectation": "after a per-image oracle scale more than half of the raw error remains", "outcome": mean.D1 / mean.M0, "held": mean.D1 / mean.M0 > 0.5, "where": "test"},
    ]

    low = t.fx_pred < 480
    analysis = {
        "test": {
            "abs_rel": {m: mean[m] for m in ("M0", "M1", "M2", "A1", "A2", "A3", "A4", "D1", "D2", "M2+D1")},
            "relative_gain": {m: rel(m) for m in ("M1", "M2", "D2")},
            "post_hoc_paired_abs_rel": {"M2_minus_M1": paired(t.M2, t.M1, rng), "M2_minus_D2": paired(t.M2, t.D2, rng), "A3_minus_M2": paired(t.A3, t.M2, rng)},
            "gap_to_per_image_oracle_closed": {m: (mean.M0 - mean[m]) / (mean.M0 - mean.D1) for m in ("M1", "M2")},
            "per_image_scale_error": {"unchanged": mean.M0 - mean.D1, "M1": mean.M1 - mean.D1, "M2": mean.M2 - mean["M2+D1"]},
            "left_after_oracle_scale": {"unchanged_and_M1": mean.D1, "M2": mean["M2+D1"]},
            "M2_advantage_over_M1": {"all_images": mean.M1 - mean.M2, "images_with_fx_pred_below_480": int(low.sum()),
                                     "share_from_those_images": ((t.M1 - t.M2)[low].sum() / len(t)) / (mean.M1 - mean.M2)},
            "spearman_with_change_under_M2": {c: (t.M2 - t.M0).corr(t[c], method="spearman") for c in ("ratio", "M0", "fx_pred", "gt_median")},
            "scene_types_with_at_least_10_images": {"total": int((t.groupby("scene_type").size() >= 10).sum()),
                                                    "M2_better_than_M0": int(((g := t.groupby("scene_type").agg(n=("M0", "size"), M0=("M0", "mean"), M1=("M1", "mean"), M2=("M2", "mean")))[g.n >= 10].eval("M2 < M0")).sum()),
                                                    "M2_better_than_M1": int((g[g.n >= 10].eval("M2 < M1")).sum())},
        },
        "train_vs_test_relative_gain": {"M1": {"train_out_of_fold": (cvt["M0"] - cvt["M1"]) / cvt["M0"], "test": rel("M1")},
                                        "M2": {"train_out_of_fold": (cvt["M0"] - cvt["M2"]) / cvt["M0"], "test": rel("M2")}},
        "why_the_fitted_focal_is_short": focal_gap,
        "expectations": scorecard,
    }

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (bool, np.bool_)):
            return bool(o)
        return round(float(o), 7) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o

    json.dump(clean(analysis), open(RES / "part3_analysis.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    print("test, by the unchanged model's scale ratio median(GT / pred):\n" + by_ratio.to_string(index=False, float_format="%.4f"))
    print("\ntest, by scene depth (GT median):\n" + by_depth.to_string(index=False, float_format="%.4f"))
    print("\nshort-focal cluster:\n" + pd.read_csv(RES / "part3_short_focal_cluster.csv").to_string(index=False))
    print("\nshare of images with focal < 400 px by far depth:\n" + share.pivot(index="far_depth_bin", columns="split", values="share").round(3).to_string())
    print("\nfailure cases:\n" + cases.to_string(index=False, float_format="%.3f"))
    print("\n" + json.dumps(clean({k: analysis[k] for k in ("train_vs_test_relative_gain", "why_the_fitted_focal_is_short")}), indent=1))
    print(json.dumps(clean({k: v for k, v in analysis["test"].items() if k != "abs_rel"}), indent=1))
    print("\nexpectations:")
    for s in clean(scorecard):
        print(f"  [{'held' if s['held'] else 'did not hold'}] {s['expectation']}  ->  {s['outcome']}  ({s['where']})")


if __name__ == "__main__":
    main()

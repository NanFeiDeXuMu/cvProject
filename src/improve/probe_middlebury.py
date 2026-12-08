"""Part 3, G1 (PART3_PLAN.md section 10.1): does the NYU calibration transfer to another camera?

Runs UniDepthV2 on the 15 Middlebury trainingQ left images of Part 1 and scores it against the
depth that the ground-truth disparity and calib.txt give. Nothing is fitted here: the scale s and
the focal length f* are read from the model's NYU freeze and applied as they are.

Rows (all on the same pixels: finite, positive ground-truth disparity; no crop, no depth cap):
  P0  unchanged, RGB only
  P1  P0 times the NYU scale s
  P2  the NYU focal f* in pixels, centered principal point (the frozen number used verbatim)
  P3  the NYU focal as a ratio: the calibrated camera with its focal length times f* / 518.86
  PK  the calibrated camera from calib.txt (diagnostic, the D2 of this dataset)
  PO  per-image oracle scale median(GT / P0) (diagnostic, the D1 of this dataset)
plus a focal response: the calibrated camera with its focal length times r, for r in R_GRID.
R_EXTRA was added after the first run, because the minimum lay below the grid written down in
the plan; alpha is still computed on that original grid.

Three of the 15 images are another exposure or rectification of a scene that is already there
(MotorcycleE, PianoL, PlaytableP), so intervals are bootstrapped over the 12 scenes, not the 15 images.

No plotting here (torch + matplotlib abort on Windows); make_generalization_figures.py draws.

Usage: python -I src/improve/probe_middlebury.py [--model s]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd
import torch

from src.improve.calibration import argmin_parabola, run_names, zero_crossing
from src.nyu.run_unidepth import NYU_K, fixed_focal_K, load_model, predict
from src.utils import ROOT, UNIDEPTH
from src.utils.io import read_middlebury_calib, read_pfm

DATA = ROOT / "data/middlebury/MiddEval3/trainingQ"
R_GRID = [0.70, 0.80, 0.85, 0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10, 1.20, 1.30]  # PART3_PLAN.md section 10.1
R_EXTRA = [0.30, 0.40, 0.50, 0.60]  # post hoc, see the docstring
MIN_DEPTH = 1e-3
SAME = 0.005  # |change in AbsRel| below this counts as unchanged, as in eval_part3.py
VARIANT_OF = {"MotorcycleE": "Motorcycle", "PianoL": "Piano", "PlaytableP": "Playtable"}
ROWS = ["P0", "P1", "P2", "P3", "PK", "PO"]
TEXT = {
    "P0": "unchanged, RGB only",
    "P1": "NYU depth scale: s * P0",
    "P2": "NYU focal in pixels, centered principal point",
    "P3": "NYU focal as a ratio of the calibrated focal",
    "PK": "diagnostic: calibrated camera from calib.txt",
    "PO": "diagnostic: per-image oracle scale",
}


def load_scene(folder):
    """-> RGB uint8, ground-truth depth in meters, valid mask, calibrated 3x3 K (quarter resolution)."""
    calib = read_middlebury_calib(folder / "calib.txt")
    rgb = cv2.cvtColor(cv2.imread(str(folder / "im0.png")), cv2.COLOR_BGR2RGB)
    disp = read_pfm(folder / "disp0GT.pfm")
    valid = np.isfinite(disp) & (disp > 0)
    depth = np.zeros(disp.shape, np.float64)
    depth[valid] = calib["cam0"][0, 0] * calib["baseline"] / (disp[valid].astype(np.float64) + calib["doffs"]) / 1000.0
    assert rgb.shape[:2] == disp.shape, (folder.name, rgb.shape, disp.shape)
    return rgb, depth, valid, calib["cam0"].astype(np.float32)


def scaled_focal(K, r):
    K = K.copy()
    K[0, 0] *= r
    K[1, 1] *= r
    return K


def metrics(pred, gt):
    """AbsRel, RMSE, delta1 and the median pred / GT of one image; 1-D arrays of its valid pixels."""
    p = np.clip(pred.astype(np.float64), MIN_DEPTH, None)
    ratio = np.maximum(p / gt, gt / p)
    return {"abs_rel": float(np.mean(np.abs(p - gt) / gt)), "rmse": float(np.sqrt(np.mean((p - gt) ** 2))),
            "delta1": float(np.mean(ratio < 1.25)), "pred_over_gt": float(np.median(p / gt))}


def scene_bootstrap(d, groups, rng, draws=10_000):
    """95% interval of mean(d), resampling scenes (a scene's variants stay together)."""
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    pick = rng.integers(0, len(members), (draws, len(members)))
    means = [d[np.concatenate([members[j] for j in row])].mean() for row in pick]
    return np.percentile(means, [2.5, 97.5])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="s", choices=list(UNIDEPTH), help="UniDepthV2 variant")
    names = run_names(ap.parse_args().model)
    frozen = json.load(open(names.frozen))
    s_nyu, f_nyu = frozen["parameters"]["M1"]["s"], frozen["parameters"]["M2"]["f"]
    r_nyu = f_nyu / float(NYU_K[0, 0])
    res = lambda stem: ROOT / "results" / f"part3_{names.tag}middlebury_{stem}"

    model = load_model(names.variant)
    scenes = sorted(p.name for p in DATA.iterdir() if (p / "disp0GT.pfm").exists())
    assert len(scenes) == 15, scenes
    records, response = [], []
    for scene in scenes:
        rgb, gt_map, valid, K = load_scene(DATA / scene)
        gt = gt_map[valid]
        run = lambda camera: predict(model, rgb, camera)
        raw_map, K_pred = run(None)
        raw = raw_map.cpu().numpy()[valid]
        oracle = float(np.median(gt / np.clip(raw, MIN_DEPTH, None)))
        preds = {
            "P0": (raw, float("nan")),
            "P1": (s_nyu * raw, float("nan")),
            "P2": (run(fixed_focal_K(f_nyu, rgb.shape[:2]))[0].cpu().numpy()[valid], f_nyu),
            "P3": (run(scaled_focal(K, r_nyu))[0].cpu().numpy()[valid], r_nyu * float(K[0, 0])),
            "PK": (run(K)[0].cpu().numpy()[valid], float(K[0, 0])),
            "PO": (oracle * raw, float("nan")),
        }
        base = {"scene": scene, "group": VARIANT_OF.get(scene, scene), "width": rgb.shape[1], "height": rgb.shape[0],
                "f_calib": float(K[0, 0]), "fx_pred": float(K_pred[0, 0]), "fx_pred_over_calib": float(K_pred[0, 0] / K[0, 0]),
                "hfov_deg": float(2 * np.degrees(np.arctan(rgb.shape[1] / 2 / K[0, 0]))),
                "gt_depth_p05": float(np.percentile(gt, 5)), "gt_depth_median": float(np.median(gt)),
                "gt_depth_p95": float(np.percentile(gt, 95)), "valid_fraction": float(valid.mean()), "oracle_scale": oracle}
        for row, (pred, f_given) in preds.items():
            records.append({"row": row, **base, "f_given": f_given, **metrics(pred, gt)})
        for r in R_EXTRA + R_GRID:
            response.append({"scene": scene, "group": base["group"], "r": r, "in_planned_grid": r in R_GRID,
                             **metrics(run(scaled_focal(K, r))[0].cpu().numpy()[valid], gt)})
        print(f"{scene:12s} f {K[0, 0]:7.1f} px, model's own {K_pred[0, 0]:7.1f} px, "
              f"AbsRel P0 {records[-6]['abs_rel']:.3f}  PK {records[-2]['abs_rel']:.3f}")

    df = pd.DataFrame(records)
    df.to_csv(res("per_image.csv"), index=False, float_format="%.5f")
    resp = pd.DataFrame(response)
    resp.to_csv(res("focal_response_per_image.csv"), index=False, float_format="%.5f")

    rng = np.random.default_rng(0)
    wide = df.pivot(index="scene", columns="row", values="abs_rel").loc[scenes]
    groups = df[df.row == "P0"].set_index("scene").loc[scenes, "group"].to_numpy()
    summary = []
    for row in ROWS:
        sel = df[df.row == row]
        line = {"row": row, "description": TEXT[row], "abs_rel": sel.abs_rel.mean(), "rmse": sel.rmse.mean(),
                "delta1": sel.delta1.mean(), "median_pred_over_gt": sel.pred_over_gt.median()}
        if row != "P0":
            d = (wide[row] - wide["P0"]).to_numpy()
            lo, hi = scene_bootstrap(d, groups, rng)
            line.update({"d_abs_rel": d.mean(), "d_abs_rel_ci_lo": lo, "d_abs_rel_ci_hi": hi,
                         "better": int((d < -SAME).sum()), "same": int((np.abs(d) <= SAME).sum()), "worse": int((d > SAME).sum())})
        summary.append(line)
    summary = pd.DataFrame(summary)
    summary.to_csv(res("summary.csv"), index=False, float_format="%.5f")

    # focal response: mean AbsRel and the across-image median of median(pred / GT), per r
    curve = resp.groupby("r").agg(in_planned_grid=("in_planned_grid", "first"), abs_rel=("abs_rel", "mean"), delta1=("delta1", "mean"),
                                  pred_over_gt_median=("pred_over_gt", "median")).reset_index()
    curve.to_csv(res("focal_response.csv"), index=False, float_format="%.5f")
    x = np.log(np.array(R_GRID))
    y = np.log(resp.pivot(index="r", columns="scene", values="pred_over_gt").loc[R_GRID, scenes].to_numpy())  # [R, scenes]
    alpha = ((x - x.mean())[:, None] * (y - y.mean(0))).sum(0) / ((x - x.mean()) ** 2).sum()
    p0 = df[df.row == "P0"]
    facts = {
        "model": UNIDEPTH[names.variant], "images": len(scenes), "scenes": int(len(np.unique(groups))),
        "nyu_freeze": {"file": names.frozen.name, "frozen_at": frozen["frozen_at"], "s": s_nyu, "f_px": f_nyu, "f_over_nyu_calibrated_fx": r_nyu},
        "protocol": "valid = finite positive GT disparity; no crop, no depth cap, predictions floored at 0.001 m; per-image metrics averaged over the 15 images; nothing fitted on Middlebury",
        "fx_pred_over_calib": {"median": float(p0.fx_pred_over_calib.median()), "min": float(p0.fx_pred_over_calib.min()),
                               "max": float(p0.fx_pred_over_calib.max()), "images_below_1": int((p0.fx_pred_over_calib < 1).sum())},
        "oracle_scale_P0": {"median": float(p0.oracle_scale.median()), "min": float(p0.oracle_scale.min()), "max": float(p0.oracle_scale.max())},
        "response": {"r_min_abs_rel": float(np.exp(argmin_parabola(np.log(curve.r.to_numpy()), curve.abs_rel.to_numpy()))),
                     "r_unbiased": float(np.exp(zero_crossing(np.log(curve.r.to_numpy()), np.log(curve.pred_over_gt_median.to_numpy())))),
                     "r_min_abs_rel_planned_grid": float(np.exp(argmin_parabola(x, curve.abs_rel.to_numpy()[curve.in_planned_grid.to_numpy()]))),
                     "alpha_median": float(np.median(alpha)), "alpha_q25": float(np.percentile(alpha, 25)),
                     "alpha_q75": float(np.percentile(alpha, 75))},
    }
    json.dump(facts, open(res("facts.json"), "w"), indent=2)

    print(f"\n{names.label} on Middlebury trainingQ (15 images, 12 scenes); NYU freeze: s = {s_nyu}, f* = {f_nyu} px (ratio {r_nyu:.4f})")
    print(summary.drop(columns="description").to_string(index=False, float_format="%.4f"))
    print("\n" + curve.to_string(index=False, float_format="%.4f"))
    print(json.dumps({k: facts[k] for k in ("fx_pred_over_calib", "oracle_scale_P0", "response")}, indent=1))


if __name__ == "__main__":
    main()

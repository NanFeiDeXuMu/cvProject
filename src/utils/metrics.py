import numpy as np

# Course protocol for NYU Depth V2 (Section 6.2 of the handout)
NYU_SHAPE = (480, 640)
NYU_CROP = (slice(45, 471), slice(41, 601))
NYU_MIN_DEPTH, NYU_MAX_DEPTH = 1e-3, 10.0

# The first three are the course metrics. The rest are reported as extra columns only.
METRIC_NAMES = ("abs_rel", "rmse", "delta1", "sq_rel", "rmse_log", "delta2", "delta3")


def nyu_eval_mask(gt):
    """Valid pixels inside the evaluation crop with GT in [0.001, 10] m."""
    assert gt.shape == NYU_SHAPE, gt.shape
    mask = np.zeros(NYU_SHAPE, dtype=bool)
    mask[NYU_CROP] = True
    return mask & (gt >= NYU_MIN_DEPTH) & (gt <= NYU_MAX_DEPTH)


def depth_metrics(pred, gt, mask):
    """Metrics on masked pixels. Predictions are clipped to the evaluation range; no scale alignment.

    A calibrated method passes its already-corrected prediction (e.g. s * pred), so the correction
    is applied before the clip, the same order for every method.
    """
    p = np.clip(pred[mask].astype(np.float64), NYU_MIN_DEPTH, NYU_MAX_DEPTH)
    g = gt[mask].astype(np.float64)
    ratio = np.maximum(p / g, g / p)
    return {
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "sq_rel": float(np.mean((p - g) ** 2 / g)),
        "rmse_log": float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2))),
        "delta2": float(np.mean(ratio < 1.25**2)),
        "delta3": float(np.mean(ratio < 1.25**3)),
    }


def evaluate_split(pred_all, gt_all, meta=None, intrinsics=None):
    """Per-image protocol metrics for a whole split: one dict per image.

    Shared by the Part 2 evaluation and the Part 3 calibration so that fitting on train and
    scoring on test use the same crop, mask and clipping code. The median(GT / pred) ratio and
    the predicted focal length are diagnostics; they never change the metrics.
    """
    assert len(pred_all) == len(gt_all), (len(pred_all), len(gt_all))
    rows = []
    for i in range(len(gt_all)):
        gt, pred = np.asarray(gt_all[i]), np.asarray(pred_all[i])
        mask = nyu_eval_mask(gt)
        row = {"i": i, **(meta[i] if meta is not None else {}), **depth_metrics(pred, gt, mask)}
        row["diag_median_gt_over_pred"] = float(np.median(gt[mask] / np.clip(pred[mask], NYU_MIN_DEPTH, None)))
        if intrinsics is not None:
            row["fx_pred"] = float(intrinsics[i][0, 0])
        rows.append(row)
    return rows


def stereo_metrics(pred_disp, pred_valid, gt_disp, nocc_mask=None):
    """Middlebury exercise metrics on finite, positive GT disparities."""
    gt_valid = np.isfinite(gt_disp) & (gt_disp > 0)
    both = gt_valid & pred_valid
    err = np.abs(pred_disp[both] - gt_disp[both])
    out = {
        "mae_px": float(err.mean()) if err.size else float("nan"),
        "valid_frac": float(both.sum() / max(gt_valid.sum(), 1)),
        "bad2": float((err > 2.0).mean()) if err.size else float("nan"),
    }
    if nocc_mask is not None:
        both_nocc = both & nocc_mask
        out["mae_px_nocc"] = float(np.abs(pred_disp[both_nocc] - gt_disp[both_nocc]).mean())
    return out

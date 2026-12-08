"""Checks for the Part 3 calibration code on synthetic data (no dataset, no GPU needed).

Usage: python -I tests/test_calibration.py      (also collected by pytest)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.improve import calibration as cal
from src.utils.metrics import METRIC_NAMES, NYU_CROP, NYU_SHAPE, depth_metrics, nyu_eval_mask


def synthetic(n=6, true_scale=0.95, noise=0.03, seed=0):
    """Images whose prediction is GT / true_scale times small multiplicative noise."""
    rng = np.random.default_rng(seed)
    gt = rng.uniform(0.6, 6.0, (n, *NYU_SHAPE)).astype(np.float32)
    pred = (gt / true_scale * np.exp(noise * rng.standard_normal(gt.shape))).astype(np.float32)
    return pred, gt


def test_metrics_perfect_prediction():
    gt = np.full(NYU_SHAPE, 2.0, np.float32)
    m = depth_metrics(gt, gt, nyu_eval_mask(gt))
    assert m["abs_rel"] == 0 and m["rmse"] == 0 and m["sq_rel"] == 0 and m["rmse_log"] == 0
    assert m["delta1"] == m["delta2"] == m["delta3"] == 1


def test_metrics_known_values():
    gt = np.full(NYU_SHAPE, 2.0, np.float32)
    m = depth_metrics(gt * 1.5, gt, nyu_eval_mask(gt))  # every pixel 50% too far
    assert np.isclose(m["abs_rel"], 0.5) and np.isclose(m["rmse"], 1.0) and np.isclose(m["sq_rel"], 0.5)
    assert m["delta1"] == 0 and m["delta2"] == 1  # 1.25 < 1.5 < 1.5625


def test_eval_mask_is_the_eigen_crop():
    gt = np.full(NYU_SHAPE, 2.0, np.float32)
    mask = nyu_eval_mask(gt)
    assert mask.sum() == 426 * 560 and mask[NYU_CROP].all()
    assert not mask[44].any() and not mask[471].any() and not mask[:, 40].any() and not mask[:, 601].any()
    gt[100, 100], gt[101, 100] = 0.0, 10.5  # missing and beyond the 10 m cap
    assert nyu_eval_mask(gt).sum() == 426 * 560 - 2


def test_clip_is_applied_after_scaling():
    gt = np.full(NYU_SHAPE, 9.0, np.float32)
    mask = nyu_eval_mask(gt)
    assert np.isclose(depth_metrics(1.5 * gt, gt, mask)["abs_rel"], 1 / 9)  # 13.5 m is clipped to 10 m
    table = cal.scale_table(gt, gt, mask, scales=[1.5])
    assert np.isclose(table[0, cal.ABS_REL], 1 / 9)


def test_scale_grid():
    assert cal.SCALES[cal.ONE] == 1.0 and len(cal.SCALES) == 201
    assert np.allclose(np.diff(cal.SCALES), 0.005)


def test_fit_scale_recovers_known_scale():
    pred, gt = synthetic()
    scales = cal.SCALES[(cal.SCALES > 0.85) & (cal.SCALES < 1.05)]  # keep the slow reference table small
    rows = [cal.scale_table(p, g, nyu_eval_mask(g), scales) for p, g in zip(pred, gt)]
    s = cal.argmin_parabola(scales, np.mean([r[:, cal.ABS_REL] for r in rows], 0))
    assert abs(s - 0.95) < 2e-3, s


def test_at_scale_interpolates_between_grid_points():
    table = np.zeros((3, len(cal.SCALES), len(METRIC_NAMES)))
    table[:, :, 0] = cal.SCALES  # metric 0 equals the scale itself
    got = cal.at_scale(table, np.array([0.6, 0.9512, 1.6]))[:, 0]
    assert np.allclose(got, [0.6, 0.9512, 1.6])
    assert np.allclose(cal.at_scale(table, 5.0)[:, 0], 1.6)  # clamped to the grid


def test_fit_scale_from_points_matches_grid_search():
    pred, gt = synthetic(n=1)
    idx = cal.sample_pixels(nyu_eval_mask(gt[0]), 0)
    p, g = pred[0].ravel()[idx].astype(np.float64), gt[0].ravel()[idx].astype(np.float64)
    s = cal.fit_scale_from_points(p, g)
    brute = min(np.arange(0.90, 1.00, 0.0005), key=lambda t: np.mean(np.abs(t * p - g) / g))
    assert abs(s - brute) < 1e-3 and abs(s - 0.95) < 5e-3, (s, brute)


def test_fit_power_recovers_scale_and_exponent():
    rng = np.random.default_rng(1)
    g = rng.uniform(0.6, 6.0, (20, 500))
    p = (g / 0.9) ** (1 / 1.1)  # so that g = 0.9 * p**1.1
    s, gamma = cal.fit_power(p, g)
    assert abs(s - 0.9) < 5e-3 and abs(gamma - 1.1) < 5e-3, (s, gamma)


def test_focal_fits_pick_the_best_table():
    n, n_metrics = 10, len(METRIC_NAMES)
    tables = np.ones((3, n, len(cal.SCALES), n_metrics))
    tables[1, :, :, cal.ABS_REL] = 0.5 + (cal.SCALES - 1.1) ** 2  # focal 1 is best, at scale 1.1
    assert cal.fit_focal(tables) == 1
    k, s = cal.fit_focal_and_scale(tables)
    assert k == 1 and abs(s - 1.1) < 1e-6
    points = np.stack([np.full(50, 2.5), np.full(50, 2.0), np.full(50, 1.2)])
    assert cal.fit_focal_from_points(points, np.full(50, 2.0)) == 1


def test_focal_regression_recovers_a_focal_dependent_scale():
    rng = np.random.default_rng(2)
    fx = rng.uniform(300, 650, 40)
    true_scale = np.exp(-0.05 - 0.3 * np.log(fx / cal.F_REF))
    table = np.zeros((40, len(cal.SCALES), len(METRIC_NAMES)))
    table[:, :, cal.ABS_REL] = np.abs(cal.SCALES[None] - true_scale[:, None])  # each image is best at its own scale
    a, b = cal.fit_focal_regression(table, fx)
    assert abs(a + 0.05) < 5e-3 and abs(b + 0.3) < 2e-2, (a, b)


def test_scene_folds_keep_scenes_together():
    rng = np.random.default_rng(3)
    scenes = np.array([f"scene_{j:03d}" for j in rng.integers(0, 60, 400)])
    folds = cal.scene_folds(scenes, k=5)
    for name in np.unique(scenes):
        assert len(set(folds[scenes == name])) == 1
    counts = np.bincount(folds, minlength=5)
    assert counts.min() > 0 and counts.max() - counts.min() <= 10, counts
    assert np.array_equal(folds, cal.scene_folds(scenes, k=5))  # deterministic


def test_sample_pixels_are_fixed_and_inside_the_mask():
    gt = np.full(NYU_SHAPE, 2.0, np.float32)
    mask = nyu_eval_mask(gt)
    a, b = cal.sample_pixels(mask, 7), cal.sample_pixels(mask, 7)
    assert np.array_equal(a, b) and len(a) == cal.N_SAMPLES and mask.ravel()[a].all()
    assert not np.array_equal(a, cal.sample_pixels(mask, 8))


def test_backproject_places_pixels_where_the_camera_says():
    from src.utils.camera import backproject, fixed_focal_K

    K = fixed_focal_K(500)
    assert K[0, 2] == 320 and K[1, 2] == 240 and K[0, 0] == K[1, 1] == 500
    points = backproject(np.full(NYU_SHAPE, 2.0), K)
    assert points.shape == (*NYU_SHAPE, 3) and np.all(points[..., 2] == 2.0)
    assert np.isclose(points[0, 569, 0], (569.5 - 320) / 500 * 2.0) and np.isclose(points[39, 0, 1], (39.5 - 240) / 500 * 2.0)
    assert np.allclose(points[239:241, 319:321, :2].mean((0, 1)), 0)  # the four central pixels straddle the optical axis
    # halving the focal length doubles the lateral size of the same depth map
    wide = backproject(np.full(NYU_SHAPE, 2.0), fixed_focal_K(250))
    assert np.allclose(wide[..., :2], 2 * points[..., :2])


def test_run_names_keep_the_first_round_paths_for_vit_s():
    s, l = cal.run_names("s"), cal.run_names("l")
    assert (s.frozen.name, s.sweep.name, s.pred, s.tag) == ("part3_frozen.json", "train_sweep", "unidepthv2_s", "")
    assert (l.frozen.name, l.sweep.name, l.pred, l.tag) == ("part3_vitl_frozen.json", "train_sweep_vitl", "unidepthv2_l", "vitl_")
    assert s.frozen.parent == l.frozen.parent and s.sweep.parent == l.sweep.parent


def test_zero_crossing_interpolates_and_reports_no_crossing():
    assert np.isclose(cal.zero_crossing([0.0, 1.0, 2.0], [-1.0, 1.0, 3.0]), 0.5)
    assert np.isclose(cal.zero_crossing([0.0, 1.0, 2.0], [-2.0, -1.0, 0.0]), 2.0)
    assert np.isnan(cal.zero_crossing([0.0, 1.0, 2.0], [0.2, 0.5, 0.9]))


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")

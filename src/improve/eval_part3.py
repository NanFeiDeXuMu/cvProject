"""Part 3, E6: score every row listed in results/part3_frozen.json on the NYU test split, once.

Nothing is fitted or chosen here. Parameters, focal lengths and the list of rows come from the
freeze written by fit_calibration.py; this script only applies them and measures.

Rows built from the unchanged model's saved predictions (so M0 is exactly the Part 2 number):
  M0, M1 (times s), A2 (times a per-image scale from the predicted focal), A4 (power law),
  D1 (per-image oracle scale, diagnostic).
Rows that need a forward pass with a fixed camera: M2, A1, A3 (one pass per distinct focal) and
D2 (NYU's calibrated K, diagnostic). The unchanged model is also run again here, only to time it
back to back with the fixed-camera passes and to check that it reproduces the saved predictions.

Safeguards for the test split: the freeze must be committed, and an existing test result is not
overwritten (--rerun repeats the same frozen evaluation; it cannot change any parameter).
--split train --limit N is a dry run that writes to outputs/part3/dryrun instead of results/.

No plotting here (torch + matplotlib abort on Windows); make_part3_figures.py draws from the CSVs.

--model l scores the UniDepthV2-L replication (PART3_PLAN.md section 10) from its own freeze,
results/part3_vitl_frozen.json, into results/part3_vitl_test_*.

Usage: python -I src/improve/eval_part3.py [--model s]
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
import torch
from scipy.stats import wilcoxon
from tqdm import tqdm

from src.improve.calibration import F_REF, SCALES, focal_regression_scale, run_names
from src.nyu.run_unidepth import NYU_K, fixed_focal_K, load_model, network_input_size, predict
from src.utils import ROOT, UNIDEPTH
from src.utils.metrics import METRIC_NAMES, NYU_MIN_DEPTH, NYU_SHAPE, depth_metrics, nyu_eval_mask
from src.utils.profiler import GpuProfiler, disable_power_throttling, hardware_string

SAME = 0.005  # |change in AbsRel| below this counts as unchanged for the better / worse tallies
assert F_REF == 550.0  # the frozen A2 coefficients are relative to this reference focal


def run_pass(model, rgb, K, desc, warmup=5):
    """Predictions of one camera setting for the whole split, with per-image time and peak memory."""
    preds = np.empty((len(rgb), *NYU_SHAPE), np.float32)
    for _ in range(warmup):
        predict(model, rgb[0], K)
    prof = GpuProfiler()
    for i in tqdm(range(len(rgb)), desc=desc):
        with prof:
            depth, _ = predict(model, rgb[i], K)
            preds[i] = depth.cpu().numpy()
    return preds, prof.summary()


def paired(a, base, rng, draws=10_000):
    """Change in per-image AbsRel against the unchanged model: mean, bootstrap 95% interval, Wilcoxon p, tallies."""
    d = a - base
    boot = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"d_abs_rel": d.mean(), "d_abs_rel_ci_lo": lo, "d_abs_rel_ci_hi": hi,
            "wilcoxon_p": wilcoxon(a, base).pvalue if np.any(d != 0) else 1.0,
            "better": int((d < -SAME).sum()), "same": int((np.abs(d) <= SAME).sum()), "worse": int((d > SAME).sum())}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--limit", type=int, help="dry run on the first N images")
    ap.add_argument("--rerun", action="store_true", help="repeat the frozen test evaluation and overwrite its results")
    ap.add_argument("--model", default="s", choices=list(UNIDEPTH), help="UniDepthV2 variant")
    args = ap.parse_args()
    names = run_names(args.model)
    FROZEN = names.frozen
    frozen_rel = FROZEN.relative_to(ROOT).as_posix()
    disable_power_throttling()
    real = args.split == "test" and args.limit is None
    out = ROOT / "results" if real else ROOT / "outputs/part3/dryrun"
    out.mkdir(parents=True, exist_ok=True)
    res = lambda stem: out / f"part3_{names.tag}{stem}"

    frozen = json.load(open(FROZEN))
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if real:
        if git("status", "--porcelain", "--", frozen_rel) or not git("log", "-1", "--format=%H", "--", frozen_rel):
            sys.exit(f"{frozen_rel} is not committed. Commit the freeze before scoring the test split.")
        if res("test_per_image.csv").exists() and not args.rerun:
            sys.exit(f"The test split has already been scored ({res('test_per_image.csv').name}). Use --rerun to repeat it.")

    P = frozen["parameters"]
    rows_wanted = [m for group in ("main", "ablation", "diagnostic") for m in frozen["test_rows"][group]]
    n = args.limit or None
    rgb = np.load(ROOT / f"data/nyu/{args.split}_rgb.npy", mmap_mode="r")[:n]
    gt_all = np.load(ROOT / f"data/nyu/{args.split}_depth.npy", mmap_mode="r")[:n]
    meta = json.load(open(ROOT / f"data/nyu/{args.split}_meta.json"))[:n]
    raw = np.load(ROOT / f"outputs/nyu/{names.pred}_{args.split}_depth.npy", mmap_mode="r")[:n]
    fx_pred = np.load(ROOT / f"outputs/nyu/{names.pred}_{args.split}_intrinsics.npy")[:n, 0, 0].astype(np.float64)
    assert len(rgb) == len(gt_all) == len(raw) == len(meta) and (not real or len(rgb) == 654)

    # forward passes: unchanged (timing + consistency only), one per distinct frozen focal, NYU K
    model = load_model(names.variant)
    rerun, timing = {}, {}
    rerun["M0"], timing["M0"] = run_pass(model, rgb, None, "unchanged (timing)")
    focals = sorted({P[m]["f"] for m in ("M2", "A1", "A3")})
    by_focal = {}
    for f in focals:
        by_focal[f], timing[f] = run_pass(model, rgb, fixed_focal_K(f), f"fixed focal {f:g}")
    nyuK_pred, timing["D2"] = run_pass(model, rgb, NYU_K, "NYU K (diagnostic)")
    net_w, net_h = network_input_size(model)
    del model
    if real:
        np.save(ROOT / f"outputs/nyu/{names.pred}_fx{P['M2']['f']:g}_test_depth.npy", by_focal[P["M2"]["f"]])

    def corrected(m, i, oracle):
        r = np.asarray(raw[i])
        if m == "M0":
            return r
        if m == "M1":
            return P["M1"]["s"] * r
        if m in ("M2", "A1"):
            return by_focal[P[m]["f"]][i]
        if m == "A2":  # same limits as the tabulated scales used when it was fitted
            return float(np.clip(focal_regression_scale((P["A2"]["a"], P["A2"]["b"]), fx_pred[i]), SCALES[0], SCALES[-1])) * r
        if m == "A3":
            return P["A3"]["s"] * by_focal[P["A3"]["f"]][i]
        if m == "A4":
            return P["A4"]["s"] * np.clip(r.astype(np.float64), NYU_MIN_DEPTH, None) ** P["A4"]["gamma"]
        if m == "D1":
            return oracle(r) * r
        if m == "D2":
            return nyuK_pred[i]
        raise KeyError(m)

    records = []
    extra = {"M0_rerun": lambda i, o: rerun["M0"][i],  # consistency check of the timing pass
             "M2+D1": lambda i, o: o(by_focal[P["M2"]["f"]][i]) * by_focal[P["M2"]["f"]][i]}  # error decomposition only
    for i in tqdm(range(len(rgb)), desc="metrics"):
        gt = np.asarray(gt_all[i])
        mask = nyu_eval_mask(gt)
        oracle = lambda pred: float(np.median(gt[mask] / np.clip(pred[mask], NYU_MIN_DEPTH, None)))
        base = {"i": i, **meta[i], "fx_pred": fx_pred[i], "median_gt_over_pred": oracle(np.asarray(raw[i]))}
        for m in rows_wanted:
            records.append({"method": m, **base, **depth_metrics(corrected(m, i, oracle), gt, mask)})
        for m, fn in extra.items():
            records.append({"method": m, **base, **depth_metrics(fn(i, oracle), gt, mask)})
    df = pd.DataFrame(records)
    df.to_csv(res("test_per_image.csv"), index=False, float_format="%.5f")

    # main table
    rng = np.random.default_rng(0)
    wide = df.pivot(index="i", columns="method", values="abs_rel")
    timed_as = {"M0": "M0", "M1": "M0", "A2": "M0", "A4": "M0", "D1": "M0", "M2": P["M2"]["f"], "A1": P["A1"]["f"], "A3": P["A3"]["f"], "D2": "D2"}
    table = []
    for m in rows_wanted:
        t = timing[timed_as[m]]
        row = {"method": m, "description": frozen["descriptions"][m], "primary": m == frozen["selection"]["primary"],
               "parameters": json.dumps(P.get(m, {})), **{k: df[df.method == m][k].mean() for k in METRIC_NAMES}}
        row.update(paired(wide[m].to_numpy(), wide["M0"].to_numpy(), rng) if m != "M0" else {})
        row.update({"ms_per_image": t["ms_mean"], "ms_std": t["ms_std"], "peak_mem_MiB": t["peak_mem_MiB"],
                    "extra_inference": "none (post hoc on the unchanged output)" if timed_as[m] == "M0" and m != "M0" else "one forward pass, same as unchanged" if m != "M0" else "-"})
        table.append(row)
    main_table = pd.DataFrame(table)
    main_table.to_csv(res("test_main.csv"), index=False, float_format="%.5f")

    # where the error goes: global scalar -> per-image oracle scale, for the raw and the fixed-focal predictions
    mean = lambda m: df[df.method == m].abs_rel.mean()
    decomposition = pd.DataFrame([
        {"prediction": "unchanged", "as_is": mean("M0"), "with_global_scale": mean("M1"), "with_per_image_oracle_scale": mean("D1")},
        {"prediction": "fixed focal (M2)", "as_is": mean("M2"), "with_global_scale": mean("A3") if P["A3"]["f"] == P["M2"]["f"] else np.nan,
         "with_per_image_oracle_scale": mean("M2+D1")},
    ])
    decomposition.to_csv(res("test_decomposition.csv"), index=False, float_format="%.5f")

    # who benefits: by scene type and by the model's own focal estimate
    main_rows = frozen["test_rows"]["main"]
    by_scene = df[df.method.isin(main_rows)].pivot_table(index="scene_type", columns="method", values="abs_rel", aggfunc="mean")[main_rows]
    by_scene.insert(0, "images", df[df.method == "M0"].groupby("scene_type").size())
    by_scene.sort_values("images", ascending=False).to_csv(res("test_by_scene_type.csv"), float_format="%.4f")
    bins = pd.cut(df.fx_pred, [0, 400, 480, 560, 640, np.inf], labels=["<400", "400-480", "480-560", "560-640", ">=640"])
    by_focal_bin = df[df.method.isin(main_rows)].assign(fx_pred_bin=bins).pivot_table(index="fx_pred_bin", columns="method", values="abs_rel", aggfunc="mean", observed=False)[main_rows]
    by_focal_bin.insert(0, "images", df[df.method == "M0"].assign(fx_pred_bin=bins).groupby("fx_pred_bin", observed=False).size())
    by_focal_bin.to_csv(res("test_by_predicted_focal.csv"), float_format="%.4f")

    info = {
        "model": UNIDEPTH[names.variant], "scored_at": datetime.now().astimezone().isoformat(timespec="seconds"), "split": args.split, "images": len(rgb),
        "code_commit": git("rev-parse", "HEAD"), "freeze": frozen["frozen_at"], "hardware": hardware_string(),
        "net_input": f"{net_w}x{net_h}", "precision": "FP16 autocast (repository default in infer)",
        "unchanged_rerun_vs_saved": {"abs_rel_saved": mean("M0"), "abs_rel_rerun": mean("M0_rerun"),
                                     "max_abs_depth_difference_m": float(max(np.abs(rerun["M0"][i] - raw[i]).max() for i in range(len(rgb))))},
        "timing": {str(k): v for k, v in timing.items()},
    }
    json.dump(info, open(res("test_run_info.json"), "w"), indent=2)

    cols = ["method", "abs_rel", "rmse", "delta1", "d_abs_rel", "d_abs_rel_ci_lo", "d_abs_rel_ci_hi", "wilcoxon_p", "better", "same", "worse", "ms_per_image", "peak_mem_MiB"]
    print(f"\n{names.label}, {args.split} ({len(rgb)} images){'' if real else '  [DRY RUN]'}; primary = {frozen['selection']['primary']}")
    print(main_table[cols].to_string(index=False, float_format="%.4f"))
    print("\n" + decomposition.to_string(index=False, float_format="%.4f"))
    print("\n" + by_focal_bin.to_string(float_format="%.4f"))
    print("\nunchanged model, re-run vs saved:", json.dumps(info["unchanged_rerun_vs_saved"]))
    print(f"wrote {out.relative_to(ROOT).as_posix()}/part3_{names.tag}test_*.csv")


if __name__ == "__main__":
    main()

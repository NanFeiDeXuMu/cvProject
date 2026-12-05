"""Part 3 figures drawn from results/part3_*.csv (train-side: focal response, cross-validation, sample efficiency).

No torch import, so plotting is safe on Windows. Colors follow the entity everywhere in Part 3:
unchanged model = grey, M1 (depth scale) = blue, M2 (focal length) = orange, A1 (consensus focal) = aqua.

Usage: python -I src/improve/make_part3_figures.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

from src.utils import ROOT

RES, FIG = ROOT / "results", ROOT / "figures"
NYU_FX = 518.8579
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"M0": "#8c8c8c", "M1": "#257de0", "M2": "#f47230", "A1": "#00b894"}
NEUTRAL = "#4d4d4d"
SHORT = {"M0": "unchanged", "M1": "M1 depth scale", "M2": "M2 focal length", "A1": "A1 consensus focal"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "legend.frameon": False, "legend.fontsize": 8.5, "savefig.dpi": 160, "figure.dpi": 100})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.7)


def line(ax, x, y, key, **kw):
    kw = {"lw": 2, "marker": "o", "ms": 6, "mec": "white", "mew": 1.3, "solid_capstyle": "round", **kw}
    return ax.plot(x, y, color=COLOR[key], **kw)[0]


def plain_log_axis(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def focal_response(frozen, cv):
    r = pd.read_csv(RES / "part3_focal_response.csv")
    oof = cv.set_index("method").oof_abs_rel
    f_star = frozen["parameters"]["M2"]["f"]
    f_cons = frozen["parameters"]["A1"]["median_fx_pred"]
    raw = frozen["train_findings"]["diagnostics"]["abs_rel"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})

    # (a) error against the focal length given to the model
    line(a, r.fx, r.abs_rel, "M2")
    star = r.iloc[(r.fx - f_star).abs().argmin()]
    a.plot(star.fx, star.abs_rel, "o", ms=10, color=COLOR["M2"], mec="white", mew=1.6, zorder=5)
    lo, hi = r.abs_rel.min(), max(r.abs_rel.max(), raw)
    a.set_ylim(lo - 0.30 * (hi - lo), hi + 0.16 * (hi - lo))  # room under the curve for the f* label
    a.annotate(f"f* = {star.fx:.0f} px, AbsRel {star.abs_rel:.4f}", (star.fx, star.abs_rel), xytext=(0, -11),
               textcoords="offset points", ha="center", va="top", fontsize=8.5)
    # right of the minimum the curve climbs away from both reference lines, so their labels sit under them there
    for value, label, key in [(raw, f"unchanged model {raw:.4f}", "M0"), (oof["M1"], f"M1 depth scale {oof['M1']:.4f}", "M1")]:
        a.axhline(value, color=COLOR[key], lw=1.4, zorder=1)
        a.text(r.fx.max(), value - 0.012 * (hi - lo), label, ha="right", va="top", fontsize=8.5)
    top = a.get_ylim()[1]
    for x, label, align in [(NYU_FX, f"NYU calibration\n{NYU_FX:.0f} px", "right"), (f_cons, f"model's median\nestimate {f_cons:.0f} px", "left")]:
        a.axvline(x, color="#a6a6a6", lw=0.9, zorder=0)
        a.text(x + (-5 if align == "right" else 5), top, label, ha=align, va="top", fontsize=8, color=INK2)
    a.set_xlabel("focal length given to every image (px)")
    a.set_ylabel("mean AbsRel, 795 train images")
    a.set_title("(a) One focal length for all images: error on NYU train")
    grid(a)

    # (b) how far the predicted depth follows the focal it is given
    b.fill_between(r.fx, r.pred_over_gt_q25, r.pred_over_gt_q75, color=COLOR["M2"], alpha=0.12, lw=0)
    line(b, r.fx, r.pred_over_gt_median, "M2")
    anchor = float(np.exp(np.interp(0.0, np.log(r.pred_over_gt_median), np.log(r.fx))))  # focal where the median is 1
    xs = np.array([r.fx.min(), r.fx.max()])
    b.plot(xs, xs / anchor, color="#a6a6a6", lw=1.2, zorder=1)
    b.axhline(1.0, color="#bdbdbd", lw=0.9, zorder=0)
    b.set_xscale("log"), b.set_yscale("log")
    plain_log_axis(b.xaxis, [400, 500, 600, 700])
    plain_log_axis(b.yaxis, [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
    alpha = frozen["train_findings"]["alpha_dlogdepth_dlogfocal"]["all_focals"]["median"]
    b.text(xs[1], xs[1] / anchor, "depth ∝ focal ", ha="right", va="bottom", fontsize=8.5, color=INK2)
    b.text(0.97, 0.05, f"measured: depth ∝ focal^{alpha:.2f}\n(median over images)", transform=b.transAxes,
           ha="right", va="bottom", fontsize=8.5)
    b.set_xlabel("focal length given to every image (px, log scale)")
    b.set_ylabel("per-image median(pred / GT), median and IQR")
    b.set_title("(b) Predicted depth scale against the given focal")
    grid(b)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG / "part3_focal_response.png")
    plt.close(fig)


def cross_validation(cv):
    order = ["M0", "M1", "A4", "A2", "A1", "M2", "A3", "D2", "D1"]
    cv = cv.set_index("method").loc[order]
    names = {"M0": "M0  unchanged model", "M1": "M1  global depth scale", "A4": "A4  power law  s·Z^γ",
             "A2": "A2  scale from predicted focal", "A1": "A1  consensus focal (no depth GT)", "M2": "M2  global focal length",
             "A3": "A3  focal + residual scale", "D2": "D2  NYU calibrated K (diagnostic)", "D1": "D1  per-image oracle scale (diagnostic)"}
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    y = np.arange(len(order))[::-1].astype(float)
    y[-2:] -= 0.5  # set the two diagnostics apart
    for yi, m in zip(y, order):
        row = cv.loc[m]
        diagnostic = m.startswith("D")
        color = COLOR.get(m, NEUTRAL)
        ax.plot([row.oof_abs_rel - row.fold_std_abs_rel, row.oof_abs_rel + row.fold_std_abs_rel], [yi, yi], color=color, lw=1.4,
                solid_capstyle="round", alpha=0.55)
        ax.plot(row.oof_abs_rel, yi, "o", ms=8, color="white" if diagnostic else color, mec=color, mew=1.6 if diagnostic else 0)
        ax.text(row.oof_abs_rel + row.fold_std_abs_rel + 0.0012, yi, f"{row.oof_abs_rel:.4f}", va="center", fontsize=8.5)
    ax.axvline(cv.loc["M0"].oof_abs_rel, color=COLOR["M0"], lw=0.9, zorder=0)
    ax.set_yticks(y, [names[m] for m in order])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlabel("out-of-fold AbsRel on NYU train\n(5 folds grouped by scene; whisker = ±1 std across folds)")
    ax.set_xlim(right=ax.get_xlim()[1] + 0.006)
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    fig.tight_layout()
    fig.savefig(FIG / "part3_cv.png")
    plt.close(fig)


def sample_efficiency():
    e = pd.read_csv(RES / "part3_sample_efficiency.csv", dtype={"points_per_image": str})
    panels = [("all", 0.0, "(a) every pixel of n labelled images"), ("10", 0.10, "(b) 10 depth points per image, 10% noise"),
              ("1", 0.20, "(c) 1 depth point per image, 20% noise")]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
    for ax, (points, sigma, title) in zip(axes, panels):
        d = e[(e.points_per_image == points) & np.isclose(e.noise_sigma, sigma)]
        ax.axhline(d.unchanged_abs_rel_mean.mean(), color=COLOR["M0"], lw=1.4, zorder=1)
        for m in ("M1", "M2"):
            dm = d[d.method == m]
            ax.fill_between(dm.images, dm.heldout_abs_rel_p05, dm.heldout_abs_rel_p95, color=COLOR[m], alpha=0.12, lw=0)
            line(ax, dm.images, dm.heldout_abs_rel_mean, m, label=f"{SHORT[m]}: mean and 5th-95th percentile of 200 random draws")
        ax.set_xscale("log")
        plain_log_axis(ax.xaxis, [1, 2, 5, 10, 20, 50, 100, 200])
        ax.set_xlabel("labelled train images used to calibrate (n)")
        ax.set_title(title)
        grid(ax)
    shown = e[e.points_per_image.isin(["all", "10", "1"])]
    axes[0].set_ylim(shown.heldout_abs_rel_p05.min() - 0.008, min(max(shown.heldout_abs_rel_p95.max(), 0.13), 0.20))
    axes[0].set_ylabel("AbsRel on the other train images")
    axes[0].text(200, e.unchanged_abs_rel_mean.mean(), "unchanged model", ha="right", va="bottom", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.5, rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.savefig(FIG / "part3_sample_efficiency.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    frozen = json.load(open(RES / "part3_frozen.json"))
    cv = pd.read_csv(RES / "part3_cv.csv")
    focal_response(frozen, cv)
    cross_validation(cv)
    sample_efficiency()
    print("wrote figures/part3_focal_response.png, part3_cv.png, part3_sample_efficiency.png")


if __name__ == "__main__":
    main()

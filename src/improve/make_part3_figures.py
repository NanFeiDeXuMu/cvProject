"""Part 3 figures, drawn from results/part3_*.csv and results/part3_analysis.json.

Train side: focal response, cross-validation, sample efficiency, the short-focal cluster.
Test side:  who gains and who loses, failure cases.

No torch import, so plotting is safe on Windows. Chart colors follow the method everywhere in
Part 3: unchanged model = grey, M1 (depth scale) = blue, M2 (focal length) = orange, A1 = aqua.
Depth and error images keep the Part 2 conventions (turbo_r for metric depth, magma for AbsRel).

Usage: python -I src/improve/analyze_part3.py && python -I src/improve/make_part3_figures.py
"""
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

from src.utils import ROOT
from src.utils.metrics import NYU_CROP, NYU_MAX_DEPTH, NYU_MIN_DEPTH, nyu_eval_mask
from src.utils.viz import colorize

RES, FIG = ROOT / "results", ROOT / "figures"
NYU_FX = 518.8579
SHORT_FOCAL = 400.0
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"M0": "#8c8c8c", "M1": "#257de0", "M2": "#f47230", "A1": "#00b894"}
NEUTRAL, LIGHT = "#4d4d4d", "#d6d6d6"
GREY_RGB = (150, 150, 150)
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
    kw = {"lw": 2, "marker": "o", "ms": 6, "mec": "white", "mew": 1.3, "solid_capstyle": "round", "color": COLOR.get(key, key), **kw}
    return ax.plot(x, y, **kw)[0]


def plain_log_axis(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


# ---------------------------------------------------------------- train side

def focal_response(frozen, cv):
    r = pd.read_csv(RES / "part3_focal_response.csv")
    oof = cv.set_index("method").oof_abs_rel
    f_star = frozen["parameters"]["M2"]["f"]
    f_cons = frozen["parameters"]["A1"]["median_fx_pred"]
    raw = frozen["train_findings"]["diagnostics"]["abs_rel"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})

    # (a) error against the focal length given to the model, with and without a residual depth scale
    line(a, r.fx, r.abs_rel_with_residual_scale, NEUTRAL, ms=4.5, lw=1.6, label="fixed focal + global depth scale (A3)")
    line(a, r.fx, r.abs_rel, "M2", label="fixed focal only (M2)")
    star = r.iloc[(r.fx - f_star).abs().argmin()]
    a.plot(star.fx, star.abs_rel, "o", ms=10, color=COLOR["M2"], mec="white", mew=1.6, zorder=5)
    lo, hi = r.abs_rel.min(), max(r.abs_rel.max(), raw)
    a.set_ylim(lo - 0.30 * (hi - lo), hi + 0.16 * (hi - lo))  # room under the curve for the f* label
    a.annotate(f"f* = {star.fx:.0f} px, AbsRel {star.abs_rel:.4f}", (star.fx, star.abs_rel), xytext=(0, -11),
               textcoords="offset points", ha="center", va="top", fontsize=8.5)
    for value, label, key in [(raw, f"unchanged model, {raw:.4f}", "M0"), (oof["M1"], f"M1 depth scale, {oof['M1']:.4f} out of fold", "M1")]:
        a.axhline(value, color=COLOR[key], lw=1.4, zorder=1, label=label)
    top = a.get_ylim()[1]
    for x, label, align in [(NYU_FX, f"NYU calibration\n{NYU_FX:.0f} px", "right"), (f_cons, f"model's median\nestimate {f_cons:.0f} px", "left")]:
        a.axvline(x, color="#a6a6a6", lw=0.9, zorder=0)
        a.text(x + (-5 if align == "right" else 5), top, label, ha=align, va="top", fontsize=8, color=INK2)
    handles, labels = a.get_legend_handles_labels()
    order = [1, 0, 2, 3]  # M2, A3, unchanged, M1
    a.legend([handles[j] for j in order], [labels[j] for j in order], loc="upper left", bbox_to_anchor=(0.0, 0.9), handlelength=1.6,
             frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=0.2, labelspacing=0.35)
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


def short_focal_cluster():
    """Which images does the model take for wide-angle shots? Train split only."""
    tr = pd.read_csv(RES / "part3_train_image_stats.csv")
    share = pd.read_csv(RES / "part3_short_focal_share_by_depth.csv")
    rgb = np.load(ROOT / "data/nyu/train_rgb.npy", mmap_mode="r")
    short = tr.fx_pred < SHORT_FOCAL
    fig = plt.figure(figsize=(12.6, 6.1))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.42], hspace=0.30, left=0.06, right=0.985, top=0.95, bottom=0.015)
    charts = outer[0].subgridspec(1, 13, wspace=0.25)
    thumbs = outer[1].subgridspec(2, 6, hspace=0.16, wspace=0.06)

    a = fig.add_subplot(charts[0, :6])
    a.hist(tr.fx_pred, bins=np.arange(140, 760, 20), color=COLOR["M0"], edgecolor="white", lw=0.8)
    a.axvline(NYU_FX, color=INK, lw=1.0)
    a.text(NYU_FX - 6, a.get_ylim()[1] * 0.97, f"NYU calibration {NYU_FX:.0f} px", ha="right", va="top", fontsize=8.5)
    a.annotate(f"{int(short.sum())} images below {SHORT_FOCAL:.0f} px\n(median {tr.fx_pred[short].median():.0f} px)", (tr.fx_pred[short].median(), 30),
               xytext=(250, a.get_ylim()[1] * 0.45), ha="center", fontsize=8.5, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    a.set_xlabel("focal length estimated by the unchanged model (px)")
    a.set_ylabel("train images")
    a.set_title("(a) The model's own focal estimates on NYU train (795 images, one camera)")
    grid(a)

    b = fig.add_subplot(charts[0, 7:])
    labels = ["< 3", "3-4", "4-5", "5-6", "6-7", "7-8", "> 8"]
    for split, color, marker in (("train", NEUTRAL, "o"), ("test", "#a6a6a6", "s")):
        d = share[share.split == split]
        b.plot(range(len(d)), 100 * d.share, color=color, lw=2, marker=marker, ms=6.5, mec="white", mew=1.3, label=f"{split} ({int(d.images.sum())} images)")
        b.text(len(d) - 1 + 0.12, 100 * d.share.iloc[-1], f"{100 * d.share.iloc[-1]:.0f}%", va="center", fontsize=8.5)
    b.set_xticks(range(len(labels)), labels)
    b.set_xlim(-0.3, len(labels) - 0.45)
    b.set_ylim(bottom=0)
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    b.set_xlabel("95th percentile of GT depth in the image (m)")
    b.set_ylabel(f"share with focal est. < {SHORT_FOCAL:.0f} px")
    b.set_title("(b) Deep scenes are the ones taken for wide-angle shots")
    b.legend(loc="upper left")
    grid(b)

    # thumbnails picked by rule: evenly spaced through each group after sorting
    groups = [(tr[short].sort_values("fx_pred"), f"estimated focal < {SHORT_FOCAL:.0f} px\n(sorted by the estimate)"),
              (tr[~short].sort_values("gt_p95"), "all other images\n(sorted by far depth)")]
    for row, (g, label) in enumerate(groups):
        picks = g.iloc[np.linspace(0, len(g) - 1, 6).round().astype(int)]
        for j, (_, p) in enumerate(picks.iterrows()):
            ax = fig.add_subplot(thumbs[row, j])
            ax.imshow(np.asarray(rgb[int(p.i)]))
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"focal est. {p.fx_pred:.0f} px · far depth {p.gt_p95:.1f} m", fontsize=8, loc="center", pad=3)
            if j == 0:
                ax.set_ylabel(label, fontsize=8.5)
    fig.savefig(FIG / "part3_short_focal_cluster.png")
    plt.close(fig)


# ---------------------------------------------------------------- test side

def who_benefits():
    t = pd.read_csv(RES / "part3_test_analysis_per_image.csv")
    A = json.load(open(RES / "part3_analysis.json"))["test"]
    short = t.fx_pred < SHORT_FOCAL
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), gridspec_kw={"width_ratios": [1, 1, 0.92]})
    for ax, m, title in zip(axes[:2], ("M1", "M2"), ("(a) M1, one global depth scale", "(b) M2, one global focal length")):
        d = t[m] - t.M0
        ax.axhline(0, color="#a6a6a6", lw=0.9, zorder=1)
        ax.axvline(1, color="#a6a6a6", lw=0.9, zorder=1)
        ax.scatter(t.ratio[~short], d[~short], s=15, color=COLOR[m], alpha=0.5, lw=0, zorder=2, label="other images")
        ax.scatter(t.ratio[short], d[short], s=24, facecolor="white", edgecolor=INK, lw=1.1, zorder=3,
                   label=f"focal estimated < {SHORT_FOCAL:.0f} px ({int(short.sum())} images)")
        ax.set_title(title)
        ax.set_xlabel("unchanged model: median(GT / pred) of the image\n(< 1 predicted too far, > 1 too near)")
        grid(ax)
    axes[1].sharey(axes[0])
    axes[0].set_ylabel("change in AbsRel against the unchanged model\n(below 0 = better)")
    axes[0].legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)

    # (c) how much of each method's error a per-image scale could still remove
    ax = axes[2]
    left, per_image = A["left_after_oracle_scale"], A["per_image_scale_error"]
    rows = [("M0  unchanged", left["unchanged_and_M1"], per_image["unchanged"], A["abs_rel"]["M0"]),
            ("M1  depth scale", left["unchanged_and_M1"], per_image["M1"], A["abs_rel"]["M1"]),
            ("M2  focal length", left["M2"], per_image["M2"], A["abs_rel"]["M2"])]
    y = np.arange(len(rows))[::-1]
    for yi, (_, base, extra, total) in zip(y, rows):
        ax.barh(yi, base, 0.3, color=LIGHT, edgecolor="white", lw=1.5)
        ax.barh(yi, extra, 0.3, left=base, color=NEUTRAL, edgecolor="white", lw=1.5)
        ax.text(base / 2, yi, f"{base:.4f}", ha="center", va="center", fontsize=8.5)
        ax.text(base + extra / 2, yi, f"{extra:.4f}", ha="center", va="center", fontsize=8.5, color="white")
        ax.text(base + extra + 0.002, yi, f"{total:.4f}", ha="left", va="center", fontsize=8.5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(-0.6, len(rows) + 0.25)
    ax.set_xlim(0, max(r[3] for r in rows) * 1.2)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Patch(color=LIGHT, label="left after a per-image oracle scale"), Patch(color=NEUTRAL, label="removable only by a per-image scale")],
              loc="upper left", borderaxespad=0.1)
    ax.set_xlabel("mean AbsRel, 654 test images")
    ax.set_title("(c) Error that is per-image scale")
    grid(ax, "x")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG / "part3_test_who_benefits.png")
    plt.close(fig)


def failure_cases(frozen):
    cases = pd.read_csv(RES / "part3_failure_cases.csv")
    P = frozen["parameters"]
    rgb = np.load(ROOT / "data/nyu/test_rgb.npy", mmap_mode="r")
    gt_all = np.load(ROOT / "data/nyu/test_depth.npy", mmap_mode="r")
    raw = np.load(ROOT / "outputs/nyu/unidepthv2_s_test_depth.npy", mmap_mode="r")
    m2 = np.load(ROOT / f"outputs/nyu/unidepthv2_s_fx{P['M2']['f']:g}_test_depth.npy", mmap_mode="r")
    titles = ["RGB (eval crop boxed)", "GT depth", "unchanged model", f"M2: focal {P['M2']['f']:g} px", "AbsRel 0-0.3, unchanged",
              f"AbsRel, M1: scale {P['M1']['s']:.3f}", "AbsRel, M2"]
    fig, axes = plt.subplots(len(cases), 7, figsize=(15.6, 2.02 * len(cases)))
    for r, case in cases.iterrows():
        i = int(case.i)
        gt = np.asarray(gt_all[i])
        mask = nyu_eval_mask(gt)
        lo, hi = np.percentile(gt[mask], [1, 99])
        depth = lambda d: colorize(d, lo, hi, "turbo_r")
        error = lambda d: colorize(np.where(mask, np.abs(np.clip(d, NYU_MIN_DEPTH, NYU_MAX_DEPTH) - gt) / np.maximum(gt, NYU_MIN_DEPTH), np.nan),
                                   0, 0.3, "magma", ~mask, GREY_RGB)
        unchanged, focal = np.asarray(raw[i]), np.asarray(m2[i])
        images = [np.asarray(rgb[i]), colorize(gt, lo, hi, "turbo_r", ~mask, GREY_RGB), depth(unchanged), depth(focal),
                  error(unchanged), error(P["M1"]["s"] * unchanged), error(focal)]
        for c, img in enumerate(images):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(titles[c], fontsize=9, loc="center")
        yy, xx = NYU_CROP
        axes[r, 0].add_patch(plt.Rectangle((xx.start, yy.start), xx.stop - xx.start, yy.stop - yy.start, fill=False, ec="w", lw=1, ls="--"))
        axes[r, 0].set_ylabel(textwrap.fill(case.rule, 27) + f"\n#{i} {case.scene_type}, {lo:.1f}-{hi:.1f} m\nAbsRel {case.M0:.3f} / {case.M1:.3f} / {case.M2:.3f}",
                              fontsize=7.5, labelpad=6)
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    fig.savefig(FIG / "part3_failure_cases.png", dpi=130)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    frozen = json.load(open(RES / "part3_frozen.json"))
    cv = pd.read_csv(RES / "part3_cv.csv")
    focal_response(frozen, cv)
    cross_validation(cv)
    sample_efficiency()
    short_focal_cluster()
    who_benefits()
    failure_cases(frozen)
    print("wrote figures/part3_{focal_response,cv,sample_efficiency,short_focal_cluster,test_who_benefits,failure_cases}.png")


if __name__ == "__main__":
    main()

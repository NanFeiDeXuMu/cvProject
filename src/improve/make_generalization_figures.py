"""Figures of the generalization round (PART3_PLAN.md section 10), drawn from results/ only.

  figures/part3_generalization_focal.png       focal response of each model on NYU train and on Middlebury
  figures/part3_generalization_middlebury.png  per-image AbsRel of the Middlebury rows

No torch import, so plotting is safe on Windows. Colors follow the method, as in make_part3_figures.py:
unchanged model = grey, NYU depth scale = blue, focal length given to the model = orange,
calibrated camera = dark neutral. A model variant whose results are missing is left out.

Usage: python -I src/improve/make_generalization_figures.py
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
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

from src.improve.calibration import run_names
from src.utils import ROOT, UNIDEPTH

RES, FIG = ROOT / "results", ROOT / "figures"
NYU_FX = 518.8579
INK, INK2, GRID, RULE = "#191919", "#666666", "#e4e4e4", "#a6a6a6"
GREY, BLUE, ORANGE, NEUTRAL = "#8c8c8c", "#257de0", "#f47230", "#4d4d4d"
R_TICKS = [0.3, 0.4, 0.5, 0.7, 1.0, 1.3]
R_LIM = (0.27, 1.45)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "legend.frameon": False, "legend.fontsize": 8.5, "savefig.dpi": 160, "figure.dpi": 100})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.7)


def plain_log_axis(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def load(variant):
    """Everything one model variant contributes, or None if its train fit or its Middlebury probe is missing."""
    n = run_names(variant)
    res = lambda stem: RES / f"part3_{n.tag}{stem}"
    if not (n.frozen.exists() and res("middlebury_facts.json").exists()):
        return None
    frozen = json.load(open(n.frozen))
    nyu = pd.read_csv(res("focal_response.csv"))
    nyu["r"] = nyu.fx / NYU_FX
    return {
        "label": n.label.replace("UniDepthV2-", "ViT-"), "frozen": frozen, "nyu": nyu,
        "nyu_raw": frozen["train_findings"]["diagnostics"]["abs_rel"],
        "nyu_alpha": frozen["train_findings"]["alpha_dlogdepth_dlogfocal"]["all_focals"]["median"],
        "mb": pd.read_csv(res("middlebury_focal_response.csv")), "mb_rows": pd.read_csv(res("middlebury_summary.csv")).set_index("row"),
        "mb_images": pd.read_csv(res("middlebury_per_image.csv")), "mb_facts": json.load(open(res("middlebury_facts.json"))),
    }


def curve(ax, r, y, planned):
    """The response line. Filled markers: ratios written down in the plan; open markers: added after the first run."""
    ax.plot(r, y, color=ORANGE, lw=2, solid_capstyle="round", zorder=3)
    ax.plot(r[planned], y[planned], "o", ms=6, color=ORANGE, mec="white", mew=1.3, zorder=4)
    ax.plot(r[~planned], y[~planned], "o", ms=5.5, color="white", mec=ORANGE, mew=1.5, zorder=4)


def response_panel(ax, r, abs_rel, planned, unchanged, r_min, ylim, mark=None):
    """Mean AbsRel against the focal ratio r. Returns what label_response needs once the layout is final."""
    ax.axvline(1.0, color=RULE, lw=0.9, zorder=0)
    ax.axhline(unchanged, color=GREY, lw=1.4, zorder=1)
    curve(ax, r, abs_rel, planned)
    y_min = float(np.interp(np.log(r_min), np.log(r), abs_rel))
    ax.plot(r_min, y_min, "o", ms=10, color=ORANGE, mec="white", mew=1.6, zorder=5)
    if mark is not None:
        mark = (mark[0], float(np.interp(np.log(mark[0]), np.log(r), abs_rel)), mark[1])
        ax.plot(mark[0], mark[1], "o", ms=9, color="none", mec=INK, mew=1.4, zorder=6)
    ax.set_xscale("log")
    ax.set_xlim(*R_LIM)
    ax.set_ylim(*ylim)
    plain_log_axis(ax.xaxis, R_TICKS)
    grid(ax)
    return {"ax": ax, "r": r, "abs_rel": abs_rel, "unchanged": unchanged, "min": (r_min, y_min), "mark": mark}


def label_response(p, renderer):
    """Direct labels of one response panel. Each label takes the first candidate position that lies inside the
    axes and is clear of the curve, of the unchanged level (where given) and of the labels placed before it."""
    ax = p["ax"]
    frame = ax.get_window_extent(renderer)
    dense = np.exp(np.linspace(np.log(p["r"].min()), np.log(p["r"].max()), 600))
    line = ax.transData.transform(np.c_[dense, np.interp(np.log(dense), np.log(p["r"]), p["abs_rel"])])
    level = ax.transData.transform(np.c_[np.exp(np.linspace(*np.log(R_LIM), 300)), np.full(300, p["unchanged"])])
    placed = []

    def put(candidates, obstacles):
        """candidates: dicts for ax.annotate (text, xy, xytext, ha, va, ...). The last one is kept if none is free."""
        for k, kw in enumerate(candidates):
            t = ax.annotate(textcoords="offset points", fontsize=8.5, linespacing=1.25, **kw)
            t.update_positions(renderer)
            box = Text.get_window_extent(t, renderer).expanded(1.03, 1.12)  # the text alone, without a leader line
            inside =box.x0 >= frame.x0 and box.x1 <= frame.x1 + 1 and box.y0 >= frame.y0 and box.y1 <= frame.y1
            hit = any(np.any((o[:, 0] > box.x0) & (o[:, 0] < box.x1) & (o[:, 1] > box.y0) & (o[:, 1] < box.y1)) for o in obstacles)
            if (inside and not hit and not any(box.overlaps(b) for b in placed)) or k == len(candidates) - 1:
                placed.append(box)
                return
            t.remove()

    r_min, y_min = p["min"]
    put([dict(text=f"lowest at r = {r_min:.2f}\nAbsRel {y_min:.3f}", xy=(r_min, y_min), xytext=(0, -11), ha="center", va="top")], [])

    # the unchanged level: on the line, above or below it, sliding along it; a shorter text if the full one fits nowhere
    u = p["unchanged"]
    spots = [(0.03, "left"), (1.0, "right"), (0.15, "left"), (0.3, "left"), (0.45, "left"), (0.6, "left")]
    put([dict(text=text, xy=(x, u), xycoords=("axes fraction", "data"), xytext=(0, dy), ha=ha, va=va, color=INK2)
         for text in (f"unchanged {u:.3f}", f"unchanged\n{u:.3f}", f"{u:.3f}")
         for dy, va in ((3, "bottom"), (-3, "top")) for x, ha in spots], [line])

    # the NYU ratio on this curve: next to its marker, further out (with a leader) if the near positions are taken
    if p["mark"] is not None:
        r_mark, y_mark, text = p["mark"]
        candidates = []
        for radius in (11, 24, 38, 54, 72):
            for angle in (135, 45, -45, -135, 90, 180, 0, -90):
                dx, dy = radius * np.cos(np.radians(angle)), radius * np.sin(np.radians(angle))
                leader = dict(arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=1, shrinkB=6)) if radius > 12 else {}
                candidates.append(dict(text=text.format(y=y_mark), xy=(r_mark, y_mark), xytext=(dx, dy),
                                       ha="right" if dx < -3 else "left" if dx > 3 else "center",
                                       va="bottom" if dy > 3 else "top" if dy < -3 else "center", **leader))
        put(candidates, [line, level])


def bias_panel(ax, r, bias, planned, alpha):
    """Across-image median of median(pred / GT) against the focal ratio, on log axes: the slope is alpha."""
    ax.axvline(1.0, color=RULE, lw=0.9, zorder=0)
    ax.axhline(1.0, color=RULE, lw=0.9, zorder=0)
    curve(ax, r, bias, planned)
    at_one = float(np.exp(np.interp(0.0, np.log(r), np.log(bias))))
    ax.text(0.04, 0.95, f"depth ∝ focal^{alpha:.2f}\nat r = 1: {100 * (at_one - 1):+.0f}%", transform=ax.transAxes, ha="left", va="top",
            fontsize=8.5, linespacing=1.3)
    ax.set_xscale("log"), ax.set_yscale("log")
    plain_log_axis(ax.xaxis, R_TICKS)
    plain_log_axis(ax.yaxis, [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4])
    ax.set_ylim(0.55, 1.5)  # the same on every panel, so that equal slopes look equal
    grid(ax)


def focal_figure(models):
    cols = [(m, d) for d in ("nyu", "mb") for m in models]
    width = 2.95 * len(cols) + 0.7
    fig, axes = plt.subplots(2, len(cols), figsize=(width, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.16, "wspace": 0.30})

    def shared_ylim(values):  # one AbsRel range per dataset, with room under the curves for the label of the minimum
        lo, hi = min(values), max(values)
        return lo - 0.28 * (hi - lo), hi + 0.08 * (hi - lo)

    ylim = {"nyu": shared_ylim([v for m in models for v in (*m["nyu"].abs_rel, m["nyu_raw"])]),
            "mb": shared_ylim([v for m in models for v in (*m["mb"].abs_rel, m["mb_rows"].abs_rel["P0"])])}
    panels = []
    for j, (m, d) in enumerate(cols):
        top, bottom = axes[0, j], axes[1, j]
        if d == "nyu":
            t = m["nyu"]
            r, planned = t.r.to_numpy(), np.ones(len(t), bool)
            r_min = m["frozen"]["train_findings"]["continuous_optimal_focal_px"] / NYU_FX
            panels.append(response_panel(top, r, t.abs_rel.to_numpy(), planned, m["nyu_raw"], r_min, ylim[d]))
            bias_panel(bottom, r, t.pred_over_gt_median.to_numpy(), planned, m["nyu_alpha"])
            top.set_title(f"NYU train, {m['label']}\n795 images, one camera (63° wide)", linespacing=1.3)
        else:
            t, facts = m["mb"], m["mb_facts"]
            r, planned = t.r.to_numpy(), t.in_planned_grid.to_numpy(bool)
            r_nyu = facts["nyu_freeze"]["f_over_nyu_calibrated_fx"]
            fov = m["mb_images"].hfov_deg
            panels.append(response_panel(top, r, t.abs_rel.to_numpy(), planned, float(m["mb_rows"].abs_rel["P0"]),
                                         facts["response"]["r_min_abs_rel"], ylim[d],
                                         mark=(r_nyu, "NYU's r = " + f"{r_nyu:.2f}" + "\nAbsRel {y:.3f}")))
            bias_panel(bottom, r, t.pred_over_gt_median.to_numpy(), planned, facts["response"]["alpha_median"])
            top.set_title(f"Middlebury, {m['label']}\n15 images, cameras {fov.min():.0f}°–{fov.max():.0f}° wide", linespacing=1.3)
        bottom.set_xlabel("focal length given / calibrated (r)")
    for j in (0, len(models)):  # first column, and again where the dataset changes
        axes[0, j].set_ylabel("mean AbsRel")
        axes[1, j].set_ylabel("predicted / true depth")
    handles = [Line2D([], [], color=ORANGE, lw=2, marker="o", ms=6, mec="white", mew=1.3, label="one focal ratio r for every image"),
               Line2D([], [], color=ORANGE, lw=0, marker="o", ms=5.5, mfc="white", mec=ORANGE, mew=1.5, label="ratios added after the first run"),
               Line2D([], [], color=GREY, lw=1.4, label="unchanged model (its own camera estimate)"),
               Line2D([], [], color=RULE, lw=0.9, label="calibrated focal length, r = 1")]
    wide = len(cols) > 2
    fig.legend(handles=handles, loc="lower center", ncol=4 if wide else 2, bbox_to_anchor=(0.5, -0.005), handlelength=1.8, columnspacing=1.6)
    fig.suptitle("Giving the model a focal length: the slope carries over, the best ratio does not", x=0.005, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.subplots_adjust(left=0.68 / width, right=0.99, top=0.865, bottom=0.135 if wide else 0.17)
    fig.canvas.draw()  # labels are placed against the final layout
    for p in panels:
        label_response(p, fig.canvas.get_renderer())
    fig.savefig(FIG / "part3_generalization_focal.png")
    plt.close(fig)


def middlebury_figure(models):
    order = models[0]["mb_images"].query("row == 'P0'").sort_values("hfov_deg").scene.tolist()  # narrowest field of view on top
    rows = [("P0", "unchanged, RGB only", GREY, "o", 7), ("P1", "NYU depth scale", BLUE, "s", 6),
            ("P3", "NYU focal ratio", ORANGE, "D", 6), ("PK", "calibrated camera (diagnostic)", NEUTRAL, "^", 7)]
    keys = [k for k, *_ in rows]
    width = 4.6 * len(models) + 1.9
    fig, axes = plt.subplots(1, len(models), figsize=(width, 5.4), sharey=True, sharex=True, gridspec_kw={"wspace": 0.06})
    axes = np.atleast_1d(axes)
    y = np.arange(len(order))[::-1]
    for ax, m in zip(axes, models):
        wide = m["mb_images"].pivot(index="scene", columns="row", values="abs_rel").loc[order]
        info = m["mb_images"].query("row == 'P0'").set_index("scene").loc[order]
        ax.hlines(y, wide[keys].min(1), wide[keys].max(1), color="#d6d6d6", lw=1.2, zorder=1)
        for key, _, color, marker, size in rows:
            ax.plot(wide[key], y, marker, ms=size, color=color, mec="white", mew=1.2, zorder=4 if key == "P0" else 3)
        means = m["mb_rows"].abs_rel
        ax.set_title(f"{m['label']}: mean AbsRel  unchanged {means['P0']:.3f},  NYU scale {means['P1']:.3f},\n"
                     f"NYU focal ratio {means['P3']:.3f},  calibrated camera {means['PK']:.3f}", linespacing=1.35)
        ax.set_xlabel("AbsRel of the image")
        ax.set_yticks(y)
        if ax is axes[0]:
            ax.set_yticklabels([f"{s}  ({info.hfov_deg[s]:.0f}°)" for s in order], color=INK)
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.set_xlim(left=0)
        grid(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=c, lw=0, marker=mk, ms=s, mec="white", mew=1.2, label=text) for _, text, c, mk, s in rows]
    several = len(models) > 1
    fig.legend(handles=handles, loc="lower center", ncol=4 if several else 2, bbox_to_anchor=(0.5, 0.0), columnspacing=1.8, handletextpad=0.3)
    fig.suptitle("Middlebury, image by image: no NYU-fitted number helps reliably", x=0.005, ha="left", fontsize=10.5, fontweight="bold")
    fig.text(0.005, 0.925, "Rows are sorted by horizontal field of view (in brackets); NYU's camera has 63°. "
             "Motorcycle / MotorcycleE, Piano / PianoL and Playtable / PlaytableP are the same scenes.", ha="left", va="top",
             fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=1.42 / width, right=0.99, top=0.80, bottom=0.135 if several else 0.17)
    fig.savefig(FIG / "part3_generalization_middlebury.png")
    plt.close(fig)


def main():
    models = [m for m in map(load, UNIDEPTH) if m is not None]
    assert models, "run fit_calibration.py and probe_middlebury.py first"
    focal_figure(models)
    middlebury_figure(models)
    print("wrote figures/part3_generalization_{focal,middlebury}.png for", ", ".join(m["label"] for m in models))


if __name__ == "__main__":
    main()

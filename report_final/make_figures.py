"""Image figures for the report, drawn at their printed size (CVPR column 3.25 in, text width 6.875 in).

The figures in ../figures were laid out for the README, 10 to 17 inches wide, so their labels become
unreadable in a column. This script redraws the four image grids from the same saved outputs with the
same color conventions (src/utils/viz.py): disparity and relative depth in turbo, metric depth in
turbo_r, AbsRel in magma, near = warm. The line charts are taken from ../figures unchanged.

No torch import. Needs the outputs of the scripts listed in the repository README.

Usage: python -I paper/make_figures.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

from src.app.pointcloud import Test, pick_scenes
from src.utils import ROOT
from src.utils.io import read_middlebury_calib, read_pfm
from src.utils.metrics import NYU_CROP, NYU_MAX_DEPTH, NYU_MIN_DEPTH, nyu_eval_mask
from src.utils.viz import colorize

OUT = Path(__file__).resolve().parent / "fig"
RES = ROOT / "results"
COLUMN, TEXT = 3.25, 6.875  # inches
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
CLOUD = {"GT": "#c2c2c2", "unchanged": "#4d4d4d", "M2": "#f47230"}
GREY_RGB = (150, 150, 150)

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.linewidth": 0.5, "legend.frameon": False, "legend.fontsize": 6.5, "savefig.dpi": 300, "pdf.fonttype": 42})


def bare(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def image_grid(rows, cols, width, aspect, left=0.16, top=0.15, gap=0.03, bottom=0.01, right=0.0):
    """A grid of equal image panels with margins in inches; aspect = panel height / panel width."""
    w = (width - left - right - gap * (cols - 1)) / cols
    h = w * aspect
    height = top + rows * h + gap * (rows - 1) + bottom
    fig = plt.figure(figsize=(width, height))
    axes = np.empty((rows, cols), object)
    for r in range(rows):
        for c in range(cols):
            axes[r, c] = fig.add_axes([(left + c * (w + gap)) / width, (bottom + (rows - 1 - r) * (h + gap)) / height, w / width, h / height])
            bare(axes[r, c])
    return fig, axes


def center_crop(img, aspect):
    """Crop to height / width = aspect around the center."""
    h, w = img.shape[:2]
    if h / w > aspect:
        nh = int(round(w * aspect))
        return img[(h - nh) // 2:(h - nh) // 2 + nh]
    nw = int(round(h / aspect))
    return img[:, (w - nw) // 2:(w - nw) // 2 + nw]


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote fig/{name}.pdf")


# ---------------------------------------------------------------- Part 1.1: stereo

def stereo(scenes=("Adirondack", "Jadeplant")):
    data = ROOT / "data/middlebury/MiddEval3/trainingQ"
    titles = ["left image", "ground truth", "StereoBM", "StereoSGBM"]
    aspect = 0.72
    fig, axes = image_grid(len(scenes), 4, COLUMN, aspect)
    for r, scene in enumerate(scenes):
        calib = read_middlebury_calib(data / scene / "calib.txt")
        vmin, vmax = calib["vmin"], calib["vmax"]
        gt = read_pfm(data / scene / "disp0GT.pfm")
        gt_valid = np.isfinite(gt) & (gt > 0)
        images = [cv2.cvtColor(cv2.imread(str(data / scene / "im0.png")), cv2.COLOR_BGR2RGB), colorize(gt, vmin, vmax, "turbo", ~gt_valid)]
        for kind in ("BM", "SGBM"):
            disp = np.load(ROOT / f"outputs/stereo/{kind}/{scene}_disp.npy")
            images.append(colorize(disp, vmin, vmax, "turbo", ~np.isfinite(disp)))
        for c, img in enumerate(images):
            axes[r, c].imshow(center_crop(img, aspect))
            if r == 0:
                axes[r, c].set_title(titles[c], pad=2.5)
        axes[r, 0].set_ylabel(scene, labelpad=2)
    save(fig, "stereo")


# ---------------------------------------------------------------- Parts 1.2 and 2.2: video

def video(frame=23, row=200, zoom=(slice(120, 260), slice(380, 600)), xt=(slice(30, 70), slice(250, 520))):
    out = ROOT / "outputs/video"
    frames = np.load(out / "frames.npz")["frames"]
    ranges = json.load(open(out / "normalization.json"))
    methods = [("dav2_small_framewise", "frame-wise (Depth Anything V2-S)"), ("vda_small", "video (Video Depth Anything-S)")]
    depth = {k: np.load(out / f"{k}.npz")["depths"] for k, _ in methods}
    color = lambda k, d: colorize(d, ranges[k]["vmin"], ranges[k]["vmax"], "turbo")

    left, gap, top = 0.16, 0.03, 0.15
    w = (COLUMN - left - 2 * gap) / 3
    h_frame, h_zoom, h_xt = w * 360 / 640, w * 140 / 220, 0.82
    w_xt = (COLUMN - left - gap) / 2
    label_gap = 0.14  # room for the x-t titles
    height = top + h_frame + gap + h_zoom + label_gap + h_xt + 0.01
    fig = plt.figure(figsize=(COLUMN, height))
    box = lambda x, y_top, bw, bh: fig.add_axes([x / COLUMN, 1 - (y_top + bh) / height, bw / COLUMN, bh / height])

    panels = [frames[frame]] + [color(k, depth[k][frame]) for k, _ in methods]
    titles = ["RGB", "frame-wise", "video"]
    y, x = zoom
    for c, img in enumerate(panels):
        ax = box(left + c * (w + gap), top, w, h_frame)
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((x.start, y.start), x.stop - x.start, y.stop - y.start, fill=False, ec="w", lw=0.6))
        ax.set_title(titles[c], pad=2.5)
        bare(ax)
        if c == 0:
            ax.set_ylabel(f"frame {frame}", labelpad=2)
        ax = box(left + c * (w + gap), top + h_frame + gap, w, h_zoom)
        ax.imshow(img[zoom], interpolation="nearest")
        bare(ax)
        if c == 0:
            ax.set_ylabel("zoom", labelpad=2)

    t, xs = xt
    for c, (k, name) in enumerate(methods):
        ax = box(left + c * (w_xt + gap), top + h_frame + gap + h_zoom + label_gap, w_xt, h_xt)
        ax.imshow(color(k, depth[k][t, row, xs]), aspect="auto", interpolation="nearest", extent=(xs.start, xs.stop, t.stop - 0.5, t.start - 0.5))
        ax.set_title("x-t slice, " + name.split(" (")[0], pad=2.5)
        ax.set_xticks([])
        ax.set_yticks([40, 50, 60] if c == 0 else [])
        ax.tick_params(length=1.5, width=0.4, pad=1)
        for s in ax.spines.values():
            s.set_visible(False)
        if c == 0:
            ax.set_ylabel("frame", labelpad=1)
    save(fig, "video")


# ---------------------------------------------------------------- Part 3: failure cases

def failure_cases(rows=(0, 1, 2, 3)):
    cases = pd.read_csv(RES / "part3_failure_cases.csv").iloc[list(rows)]
    P = json.load(open(RES / "part3_frozen.json"))["parameters"]
    rgb = np.load(ROOT / "data/nyu/test_rgb.npy", mmap_mode="r")
    gt_all = np.load(ROOT / "data/nyu/test_depth.npy", mmap_mode="r")
    raw = np.load(ROOT / "outputs/nyu/unidepthv2_s_test_depth.npy", mmap_mode="r")
    m2 = np.load(ROOT / f"outputs/nyu/unidepthv2_s_fx{P['M2']['f']:g}_test_depth.npy", mmap_mode="r")
    titles = ["RGB", "GT depth", "M0 (unchanged)", "M2 (focal length)", "AbsRel, M0", "AbsRel, M1", "AbsRel, M2"]
    fig, axes = image_grid(len(cases), 7, TEXT, 0.75, left=0.30)
    outline = [pe.withStroke(linewidth=1.4, foreground="black")]
    for r, (_, case) in enumerate(cases.iterrows()):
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
            axes[r, c].imshow(img)
            if r == 0:
                axes[r, c].set_title(titles[c], pad=2.5)
        for c, key in zip((4, 5, 6), ("M0", "M1", "M2")):
            axes[r, c].text(0.97, 0.05, f"{np.floor(case[key] * 1000 + 0.5) / 1000:.3f}", transform=axes[r, c].transAxes, ha="right", va="bottom", color="white",
                            fontsize=7, path_effects=outline)
        axes[r, 1].text(0.97, 0.05, f"{lo:.1f}-{hi:.1f} m", transform=axes[r, 1].transAxes, ha="right", va="bottom", color="white",
                        fontsize=6.5, path_effects=outline)
        yy, xx = NYU_CROP
        axes[r, 0].add_patch(plt.Rectangle((xx.start, yy.start), xx.stop - xx.start, yy.stop - yy.start, fill=False, ec="w", lw=0.6, ls="--"))
        axes[r, 0].set_ylabel(f"({'abcd'[r]}) #{i}\n{case.scene_type.replace('_', ' ')}", labelpad=2, fontsize=6.5)
    save(fig, "failure_cases")


# ---------------------------------------------------------------- application: point clouds from above

def pointcloud(which=(0, 1)):
    test = Test()
    df = pd.read_csv(RES / "part3_app_pointcloud_per_image.csv")
    scenes = [pick_scenes(df)[k] for k in which]
    per_image = df.set_index(["i", "method"])
    height = 1.50
    fig = plt.figure(figsize=(TEXT, height))
    w_rgb, w_cloud, gap, pad = 0.90, 0.97, 0.10, 0.20  # inches; pad = room for a y axis
    block = w_rgb + 2 * (pad + w_cloud) + 0.04
    top, bottom = 0.17, 0.50
    h = height - top - bottom
    panels = []
    for b, (i, _) in enumerate(scenes):
        x0 = b * (block + gap) + 0.07
        c = test.clouds(i)
        mask = nyu_eval_mask(np.asarray(test.gt[i]))
        level = mask & (c["GT"][..., 1] > -1.0) & (c["GT"][..., 1] < 0.5)  # eye-level points, as in src/app/pointcloud.py
        level = level if level.sum() > 2000 else mask
        pick = np.random.default_rng(i).choice(np.flatnonzero(level.ravel()), min(12000, int(level.sum())), replace=False)
        xz = {k: c[k].reshape(-1, 3)[pick][:, [0, 2]] for k in ("GT", "unchanged", "M2")}
        both = np.concatenate(list(xz.values()))
        half = np.percentile(np.abs(both[:, 0]), 99.5) * 1.08
        far = min(np.percentile(both[:, 1], 99.5), 1.3 * np.percentile(xz["GT"][:, 1], 99.5)) * 1.06

        h_rgb = w_rgb * 480 / 640
        ax = fig.add_axes([x0 / TEXT, (bottom + h - h_rgb) / height, w_rgb / TEXT, h_rgb / height])
        ax.imshow(np.asarray(test.rgb[i]))
        bare(ax)
        ax.set_title(f"#{i} {test.meta[i]['scene_type'].replace('_', ' ')}", pad=2.5, loc="left")
        ax.set_xlabel(f"focal estimate {test.K_pred[i, 0, 0]:.0f} px\n(true: 519 px)", labelpad=3, fontsize=6.5)
        for k, name in enumerate(("unchanged", "M2")):
            ax = fig.add_axes([(x0 + w_rgb + pad + k * (w_cloud + pad)) / TEXT, bottom / height, w_cloud / TEXT, h / height])
            ax.scatter(*xz["GT"].T, s=0.5, color=CLOUD["GT"], lw=0, rasterized=True)
            ax.scatter(*xz[name].T, s=0.5, color=CLOUD[name], lw=0, alpha=0.55, rasterized=True)
            ax.plot(0, 0, marker="^", ms=3.5, color=INK, mec="white", mew=0.5, clip_on=False, zorder=5)
            shape = h / w_cloud
            hx, fz = (half, 2 * half * shape) if far < 2 * half * shape else (far / shape / 2, far)
            ax.set_xlim(-hx, hx), ax.set_ylim(0, fz)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MultipleLocator(1))
                axis.set_major_formatter(FuncFormatter(lambda v, _, sparse=hx > 3: f"{v:g}" if not sparse or v % 2 == 0 else ""))
            ax.grid(color=GRID, lw=0.4)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=1.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            m = per_image.loc[(i, name)]
            ax.set_title("unchanged model" if name == "unchanged" else "M2", pad=2.5, loc="left")
            ax.set_xlabel(f"width ×{m.width_ratio:.2f}\n3D error {100 * m.rel_3d_error:.0f}%", labelpad=2, fontsize=6.5)
            if k == 0:
                ax.set_ylabel("distance (m)", labelpad=1)
    labels = {"GT": "ground-truth depth, calibrated camera", "unchanged": "unchanged model, its own depth and camera", "M2": "M2, one fitted focal length for depth and camera"}
    handles = [Line2D([], [], marker="o", ls="", ms=3.5, color=CLOUD[k], label=labels[k]) for k in ("GT", "unchanged", "M2")]
    fig.legend(handles=handles, loc="lower center", ncol=3, handletextpad=0.1, columnspacing=1.5, borderaxespad=0.1)
    save(fig, "pointcloud")


if __name__ == "__main__":
    stereo()
    video()
    failure_cases()
    pointcloud()


"""Application demo for Part 3: metric point clouds from single NYU test images.

A point cloud needs a depth map and a camera. Each scene is built four ways:
  GT         GT depth, NYU's calibrated camera
  unchanged  UniDepthV2-S depth with the camera the model estimated for that image
  M1         the unchanged cloud times the frozen global scale (in the table only)
  M2         depth predicted with the train-fitted focal length, back-projected with that same camera

Outputs
  results/part3_app_pointcloud.csv            3D error and size ratios over all 654 test images
  results/part3_app_pointcloud_per_image.csv
  figures/part3_app_pointcloud.png            bird's-eye views with a 1 m grid, three scenes picked by rule
  figures/part3_app_pointcloud_views.png      stills of the orbit video
  outputs/app/pointcloud_orbit.mp4            colored clouds seen from an orbiting camera: GT | unchanged | M2

The 3D numbers were defined after the test split had been scored. They describe the application
output and played no part in choosing the method.

No torch import, so drawing is safe on Windows.

Usage: python -I src/app/pointcloud.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

from src.utils import ROOT
from src.utils.camera import NYU_K, backproject, fixed_focal_K
from src.utils.metrics import NYU_CROP, NYU_SHAPE, nyu_eval_mask

RES, FIG, OUT = ROOT / "results", ROOT / "figures", ROOT / "outputs/app"
SHORT_FOCAL = 400.0
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"GT": "#c2c2c2", "unchanged": "#4d4d4d", "M2": "#f47230"}
LABEL = {"GT": "GT depth + NYU calibrated camera", "unchanged": "unchanged model: its own depth and camera", "M2": "M2: one fitted focal length for depth and camera"}
PANE, FPS, FRAMES = (448, 336), 20, 60  # orbit video: pane size (w, h), frame rate, frames per scene

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 8.5, "savefig.dpi": 160})


class Test:
    """Test images, GT, the saved predictions and the cameras each cloud is built with."""

    def __init__(self):
        self.P = json.load(open(RES / "part3_frozen.json"))["parameters"]
        self.rgb = np.load(ROOT / "data/nyu/test_rgb.npy", mmap_mode="r")
        self.gt = np.load(ROOT / "data/nyu/test_depth.npy", mmap_mode="r")
        self.raw = np.load(ROOT / "outputs/nyu/unidepthv2_s_test_depth.npy", mmap_mode="r")
        self.m2 = np.load(ROOT / f"outputs/nyu/unidepthv2_s_fx{self.P['M2']['f']:g}_test_depth.npy", mmap_mode="r")
        self.K_pred = np.load(ROOT / "outputs/nyu/unidepthv2_s_test_intrinsics.npy")
        self.K_m2 = fixed_focal_K(self.P["M2"]["f"])
        self.meta = json.load(open(ROOT / "data/nyu/test_meta.json"))

    def clouds(self, i):
        unchanged = backproject(self.raw[i], self.K_pred[i])
        return {"GT": backproject(self.gt[i], NYU_K), "unchanged": unchanged, "M1": self.P["M1"]["s"] * unchanged,
                "M2": backproject(self.m2[i], self.K_m2),
                "M2 depth + NYU camera (diagnostic)": backproject(self.m2[i], NYU_K)}


def extent(x):
    lo, hi = np.percentile(x, [5, 95])
    return hi - lo


def cloud_metrics(points, gt, mask):
    """How far a cloud is from the GT cloud, on the evaluation pixels."""
    p, g = points[mask], gt[mask]
    return {"rel_3d_error": float(np.mean(np.linalg.norm(p - g, axis=1) / np.linalg.norm(g, axis=1))),
            "width_ratio": float(extent(p[:, 0]) / extent(g[:, 0])),  # lateral extent, prediction / GT
            "depth_ratio": float(np.median(p[:, 2]) / np.median(g[:, 2]))}


def evaluate(test):
    rows = []
    for i in range(len(test.gt)):
        mask = nyu_eval_mask(np.asarray(test.gt[i]))
        c = test.clouds(i)
        for name in list(c)[1:]:
            rows.append({"i": i, "scene_type": test.meta[i]["scene_type"], "fx_pred": float(test.K_pred[i, 0, 0]), "method": name, **cloud_metrics(c[name], c["GT"], mask)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "part3_app_pointcloud_per_image.csv", index=False, float_format="%.5f")
    groups = {"all 654 test images": df.fx_pred > 0, "focal estimated < 400 px": df.fx_pred < SHORT_FOCAL, "other images": df.fx_pred >= SHORT_FOCAL}
    summary = []
    for group, sel in groups.items():
        for name, g in df[sel].groupby("method", sort=False):
            summary.append({"images": group, "n": len(g), "method": name, "rel_3d_error_mean": g.rel_3d_error.mean(), "rel_3d_error_median": g.rel_3d_error.median(),
                            "width_ratio_median": g.width_ratio.median(), "width_off_by_more_than_10pct": ((g.width_ratio - 1).abs() > 0.10).mean(),
                            "depth_ratio_median": g.depth_ratio.median()})
    summary = pd.DataFrame(summary)
    summary.to_csv(RES / "part3_app_pointcloud.csv", index=False, float_format="%.4f")
    return df, summary


def pick_scenes(df):
    """Three scenes by rule: a typical one, a typical short-focal one, and the image M2 hurts most."""
    u = df[df.method == "unchanged"].set_index("i")
    median_of = lambda s: int((s.rel_3d_error - s.rel_3d_error.median()).abs().idxmin())
    cases = pd.read_csv(RES / "part3_failure_cases.csv")
    hurt = int(cases[cases.rule == "largest AbsRel increase under M2"].i.iloc[0])
    return [(median_of(u[u.fx_pred >= SHORT_FOCAL]), "typical image\n(median 3D error of the unchanged model)"),
            (median_of(u[u.fx_pred < SHORT_FOCAL]), "typical image the model takes for wide-angle\n(median 3D error among focal est. < 400 px)"),
            (hurt, "the image M2 hurts most\n(largest AbsRel increase)")]


# ---------------------------------------------------------------- bird's-eye figure

def birds_eye(test, df, scenes):
    fig, axes = plt.subplots(len(scenes), 3, figsize=(11.8, 3.5 * len(scenes)), gridspec_kw={"width_ratios": [1.0, 1, 1]})
    per_image = df.set_index(["i", "method"])
    panels = []
    for r, (i, why) in enumerate(scenes):
        c = test.clouds(i)
        mask = nyu_eval_mask(np.asarray(test.gt[i]))
        # eye-level points only (GT height within 1 m above and 0.5 m below the camera), so walls and furniture outline the room
        level = mask & (c["GT"][..., 1] > -1.0) & (c["GT"][..., 1] < 0.5)
        level = level if level.sum() > 2000 else mask
        pick = np.random.default_rng(i).choice(np.flatnonzero(level.ravel()), min(12000, int(level.sum())), replace=False)
        xz = {k: c[k].reshape(-1, 3)[pick][:, [0, 2]] for k in ("GT", "unchanged", "M2")}
        both = np.concatenate(list(xz.values()))
        half = np.percentile(np.abs(both[:, 0]), 99.5) * 1.08
        # depth axis follows the GT cloud; a prediction that runs far beyond it is cut off at 1.3x
        far = min(np.percentile(both[:, 1], 99.5), 1.3 * np.percentile(xz["GT"][:, 1], 99.5)) * 1.06

        ax = axes[r, 0]
        ax.imshow(np.asarray(test.rgb[i]))
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"#{i} {test.meta[i]['scene_type']} · model's focal estimate {test.K_pred[i, 0, 0]:.0f} px", fontsize=9, loc="left")
        ax.set_xlabel(why, fontsize=8.5)

        for ax, name in zip(axes[r, 1:], ("unchanged", "M2")):
            ax.scatter(*xz["GT"].T, s=1.5, color=COLOR["GT"], lw=0, rasterized=True)
            ax.scatter(*xz[name].T, s=1.5, color=COLOR[name], lw=0, alpha=0.55, rasterized=True)
            ax.plot(0, 0, marker="^", ms=7, color=INK, mec="white", mew=1, clip_on=False, zorder=5)
            panels.append((ax, half, far))
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MultipleLocator(1))
                axis.set_major_formatter(FuncFormatter(lambda v, _, sparse=far > 7: f"{v:g}" if not sparse or v % 2 == 0 else ""))
            ax.grid(color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelsize=7.5)
            m = per_image.loc[(i, name)]
            ax.set_title(f"{'unchanged' if name == 'unchanged' else 'M2'}: width ×{m.width_ratio:.2f}, depth ×{m.depth_ratio:.2f}, 3D error {100 * m.rel_3d_error:.0f}%",
                         fontsize=9, loc="left")
            ax.set_xlabel("lateral position (m), 1 m grid")
        axes[r, 1].set_ylabel("distance from the camera (m)")
    handles = [Line2D([], [], marker="o", ls="", ms=6, color=COLOR[k], label=LABEL[k]) for k in ("GT", "unchanged", "M2")]
    fig.tight_layout(h_pad=1.6, rect=(0, 0.035, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, handletextpad=0.2)
    fig.canvas.draw()
    for ax, half, far in panels:  # widen whichever range is too short for the panel's shape
        box = ax.get_window_extent()
        shape = box.height / box.width
        half, far = (half, 2 * half * shape) if far < 2 * half * shape else (far / shape / 2, far)
        ax.set_xlim(-half, half), ax.set_ylim(0, far)
    fig.savefig(FIG / "part3_app_pointcloud.png")
    plt.close(fig)


# ---------------------------------------------------------------- orbit video

def rotation(azimuth, elevation):
    ca, sa, ce, se = np.cos(azimuth), np.sin(azimuth), np.cos(elevation), np.sin(elevation)
    around_y = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    around_x = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
    return around_x @ around_y


def render(points, colors, pivot, azimuth, elevation=np.deg2rad(-12), pull_back=0.35):
    """Colored points seen from a pinhole camera orbiting the pivot: far points are drawn first, each as a 2x2 splat."""
    w, h = PANE
    p = (points - pivot) @ rotation(azimuth, elevation).T + pivot
    p[:, 2] += pull_back * pivot[2]
    keep = p[:, 2] > 0.1
    p, colors = p[keep], colors[keep]
    focal = 0.8 * w
    u = np.floor(focal * p[:, 0] / p[:, 2] + w / 2).astype(np.int64)
    v = np.floor(focal * p[:, 1] / p[:, 2] + h / 2).astype(np.int64)
    us = np.concatenate([u, u + 1, u, u + 1])
    vs = np.concatenate([v, v, v + 1, v + 1])
    zs, cs = np.tile(p[:, 2], 4), np.tile(colors, (4, 1))
    inside = (us >= 0) & (us < w) & (vs >= 0) & (vs < h)
    order = np.argsort(-zs[inside], kind="stable")
    image = np.full((h, w, 3), 24, np.uint8)
    image[vs[inside][order], us[inside][order]] = cs[inside][order]  # repeated pixels keep the last, i.e. nearest, point
    return image


def strip(width, text, height=28, scale=0.5):
    bar = np.full((height, width, 3), 24, np.uint8)
    cv2.putText(bar, text, (8, height - 9), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), 1, cv2.LINE_AA)
    return bar


def frame(test, i, why, clouds, azimuth, per_image):
    names = ("GT", "unchanged", "M2")
    crop = np.zeros(NYU_SHAPE, bool)
    crop[NYU_CROP] = True  # the border of an NYU image is a white frame
    colors = np.asarray(test.rgb[i])[crop]
    pivot = np.array([0.0, 0.0, np.median(clouds["GT"][crop][:, 2])])  # same virtual camera for the three clouds
    panes = [render(clouds[k][crop], colors, pivot, azimuth) for k in names]
    captions = ["GT depth + NYU camera"] + [f"{'unchanged model' if k == 'unchanged' else 'M2 fixed focal'}: width x{per_image.loc[(i, k)].width_ratio:.2f}, 3D error {100 * per_image.loc[(i, k)].rel_3d_error:.0f}%"
                                              for k in names[1:]]
    header = np.concatenate([strip(PANE[0], c) for c in captions], 1)
    footer = strip(PANE[0] * 3, f"NYU test #{i} ({test.meta[i]['scene_type']}): {why.splitlines()[0]}. Same virtual camera for all three point clouds.", scale=0.45)
    return np.concatenate([header, np.concatenate(panes, 1), footer], 0)


def orbit(test, df, scenes):
    OUT.mkdir(parents=True, exist_ok=True)
    per_image = df.set_index(["i", "method"])
    swing = np.deg2rad(28) * np.sin(np.linspace(0, 2 * np.pi, FRAMES, endpoint=False))  # left, right and back
    stills = []
    with imageio.get_writer(OUT / "pointcloud_orbit.mp4", fps=FPS, codec="libx264", macro_block_size=1, ffmpeg_params=["-crf", "20"]) as writer:
        for i, why in scenes:
            clouds = test.clouds(i)
            for k, azimuth in enumerate(swing):
                image = frame(test, i, why, clouds, azimuth, per_image)
                writer.append_data(image)
                if k == FRAMES // 4:  # furthest swing to one side
                    stills.append(image)
    imageio.imwrite(FIG / "part3_app_pointcloud_views.png", np.concatenate(stills, 0))


def main():
    FIG.mkdir(exist_ok=True)
    test = Test()
    df, summary = evaluate(test)
    pd.set_option("display.width", 220)
    print(summary.to_string(index=False, float_format="%.3f"))
    scenes = pick_scenes(df)
    print("scenes:", [(i, why.splitlines()[0]) for i, why in scenes])
    birds_eye(test, df, scenes)
    orbit(test, df, scenes)
    print("wrote figures/part3_app_pointcloud.png, figures/part3_app_pointcloud_views.png, outputs/app/pointcloud_orbit.mp4")


if __name__ == "__main__":
    main()

"""Part 2.1: zero-shot metric depth with UniDepthV2-S on NYU Depth V2.

RGB only (no camera intrinsics given), repository defaults otherwise: default resolution bounds,
bilinear output interpolation, FP16 autocast inside infer(). No scale fitting of any kind.
Saves raw metric depth (already at 480x640) and the predicted intrinsics.

--gt_intrinsics is a DIAGNOSTIC only: it feeds NYU's calibrated camera to separate camera-estimation
error from depth error. It uses information the course protocol does not give the model, so its
numbers are never reported as the reproduction result.

--fx F is the Part 3 method (camera-side calibration): every image gets the same pinhole camera
with focal length F px and a centered principal point. F is fitted on the train split by
src/improve/fit_calibration.py; it is not read from NYU's calibration file.

Usage: python -I src/nyu/run_unidepth.py [--split test] [--gt_intrinsics | --fx F]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.utils import ROOT, add_third_party
from src.utils.metrics import NYU_SHAPE
from src.utils.profiler import GpuProfiler, hardware_string

MODEL_ID = "lpiccinelli/unidepth-v2-vits14"
# NYU toolbox camera_params.m (RGB camera)
NYU_K = np.array([[518.8579, 0, 325.5824], [0, 519.4696, 253.7362], [0, 0, 1]], np.float32)


def fixed_focal_K(f, shape=NYU_SHAPE):
    """Pinhole camera with fx = fy = f (px) and the principal point at the image center.

    UniDepth puts pixel centers at +0.5, so the center of an H x W image is (W/2, H/2).
    """
    h, w = shape
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)


def load_model():
    add_third_party("UniDepth")
    from unidepth.models import UniDepthV2

    model = UniDepthV2.from_pretrained(MODEL_ID)
    model.interpolation_mode = "bilinear"
    return model.to("cuda").eval()


def predict(model, rgb, K=None):
    """One HxWx3 uint8 image (+ optional 3x3 numpy camera) -> (depth HxW, predicted intrinsics 3x3), float32 on GPU.

    The camera head still runs when K is given, so the returned intrinsics are always the model's
    own estimate; a given K only replaces the rays that condition the depth decoder.
    """
    image = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)  # copy out of the read-only mmap; uint8 C,H,W
    camera = None if K is None else torch.tensor(K)  # fresh tensor: infer() rescales its camera in place
    out = model.infer(image, camera)
    depth = out["depth"].float()
    if depth.shape[-2:] != rgb.shape[:2]:
        depth = F.interpolate(depth, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return depth[0, 0], out["intrinsics"][0].float()


def network_input_size(model, shape=NYU_SHAPE):
    """Network input (width, height), computed with the repo's own preprocessing helpers."""
    from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor

    sc = model.shape_constraints
    _, padded = get_paddings(shape, sc["ratio_bounds"])
    _, (net_h, net_w) = get_resize_factor(padded, [sc["pixels_min"], sc["pixels_max"]])
    return net_w, net_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--warmup", type=int, default=5)
    camera_arg = ap.add_mutually_exclusive_group()
    camera_arg.add_argument("--gt_intrinsics", action="store_true", help="diagnostic: give the model NYU's calibrated camera")
    camera_arg.add_argument("--fx", type=float, help="Part 3: give every image a centered pinhole camera with this focal length (px)")
    args = ap.parse_args()

    model = load_model()
    rgb = np.load(ROOT / f"data/nyu/{args.split}_rgb.npy", mmap_mode="r")
    n = len(rgb)
    preds = np.empty((n, *NYU_SHAPE), np.float32)
    intrinsics = np.empty((n, 3, 3), np.float32)

    if args.gt_intrinsics:
        name, K = "unidepthv2_s_gtK", NYU_K
        label, given = "UniDepthV2-S + GT intrinsics (diagnostic)", "RGB + NYU calibrated K"
    elif args.fx is not None:
        name, K = f"unidepthv2_s_fx{args.fx:g}", fixed_focal_K(args.fx)
        label, given = f"UniDepthV2-S + fixed focal {args.fx:g} px (train-fitted)", f"RGB + one fixed pinhole camera (f = {args.fx:g} px, centered)"
    else:
        name, K = "unidepthv2_s", None
        label, given = "UniDepthV2-S (zero-shot, RGB only)", "RGB only"

    with torch.no_grad():
        for _ in range(args.warmup):
            predict(model, rgb[0], K)
        prof = GpuProfiler()
        for i in tqdm(range(n), desc=f"{name} {args.split}"):
            with prof:
                depth, K_pred = predict(model, rgb[i], K)
                preds[i] = depth.cpu().numpy()
            intrinsics[i] = K_pred.cpu().numpy()

    net_w, net_h = network_input_size(model)
    out_dir = ROOT / "outputs/nyu"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{name}_{args.split}_depth.npy", preds)
    np.save(out_dir / f"{name}_{args.split}_intrinsics.npy", intrinsics)
    stats = {
        "model": MODEL_ID,
        "label": label,
        "split": args.split,
        "images": n,
        "input": given + ", 480x640 uint8; repo preprocessing (pad + resize to default pixel bounds)",
        "net_input": f"{net_w}x{net_h}",
        "precision": "FP16 autocast (repository default in infer)",
        "hardware": hardware_string(),
        **prof.summary(),
    }
    json.dump(stats, open(out_dir / f"{name}_{args.split}_profile.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

"""Pinhole cameras for NYU Depth V2 and back-projection. numpy only, so plotting scripts can import it."""
import numpy as np

from src.utils.metrics import NYU_SHAPE

# NYU toolbox camera_params.m (RGB camera)
NYU_K = np.array([[518.8579, 0, 325.5824], [0, 519.4696, 253.7362], [0, 0, 1]], np.float32)


def fixed_focal_K(f, shape=NYU_SHAPE):
    """Pinhole camera with fx = fy = f (px) and the principal point at the image center.

    UniDepth puts pixel centers at +0.5, so the center of an H x W image is (W/2, H/2).
    """
    h, w = shape
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)


def backproject(depth, K):
    """z-depth map (H x W, meters) and a 3x3 pinhole K -> points H x W x 3 in the camera frame.

    x points right, y down, z forward; pixel centers at +0.5 as in fixed_focal_K.
    """
    h, w = depth.shape
    depth = np.asarray(depth, np.float64)
    u, v = np.arange(w) + 0.5, np.arange(h) + 0.5
    x = (u[None, :] - K[0, 2]) / K[0, 0] * depth
    y = (v[:, None] - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], -1)

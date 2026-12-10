"""Pack the deliverables into depth_results.zip (handout section 2, "Depth Demo & Video").

The archive is not tracked. The two videos are also copied to demo/, which is tracked, so that
they can be watched on GitHub without running anything.

Usage: python -I scripts/pack_results.py
"""
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
FILES = [
    ("outputs/video/davis_rollercoaster_side_by_side.mp4", "davis_rollercoaster_side_by_side.mp4"),
    ("outputs/app/pointcloud_orbit.mp4", "pointcloud_orbit.mp4"),
    ("figures/part3_app_pointcloud.png", "pointcloud_birds_eye.png"),
]
NOTE = """depth_results.zip - AIAA 3201 Project 3, Monocular Metric Depth Estimation & Video Consistency
Code and full results: https://github.com/NanFeiDeXuMu/cvProject

davis_rollercoaster_side_by_side.mp4
    RGB | Depth Anything V2-Small, frame by frame | Video Depth Anything-Small, offline.
    The first 100 frames were requested; the provided clip has 70, so this is the whole clip.
    Both models see the same frames (640x360, network input 924x518). Relative depth, same
    palette (near = warm). Each method has one normalization, the 2nd-98th percentile of its own
    predictions over all frames, frozen for every frame. Colors are not a shared metric scale.

pointcloud_orbit.mp4
    Application output: metric point clouds from three single NYU Depth V2 test images, seen
    from one orbiting virtual camera. Left: GT depth with NYU's calibrated camera. Middle: the
    unchanged UniDepthV2-S with its own depth and camera estimate. Right: the Part 3 method,
    one focal length fitted on the train split, used for both depth prediction and back-projection.
    The scenes were picked by rule: a typical image, a typical image whose focal length the model
    badly underestimates, and the image the method hurts most by AbsRel.

pointcloud_birds_eye.png
    The same three scenes from above on a 1 m grid, with the width, depth and 3D error of each
    cloud relative to ground truth.
"""


def main():
    missing = [src for src, _ in FILES if not (ROOT / src).exists()]
    if missing:
        sys.exit("missing, run the scripts in the README first: " + ", ".join(missing))
    out = ROOT / "depth_results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for src, name in FILES:
            z.write(ROOT / src, name)
        z.writestr("README.txt", NOTE)
    with zipfile.ZipFile(out) as z:
        for info in z.infolist():
            print(f"  {info.filename:40s} {info.file_size / 2**20:6.2f} MiB")
    print(f"wrote {out.name} ({out.stat().st_size / 2**20:.2f} MiB)")
    DEMO.mkdir(exist_ok=True)
    videos = [(src, name) for src, name in FILES if name.endswith(".mp4")]
    for src, name in videos:
        shutil.copyfile(ROOT / src, DEMO / name)
    print(f"copied {len(videos)} videos to {DEMO.name}/")


if __name__ == "__main__":
    main()

# Monocular Metric Depth Estimation & Video Consistency

AIAA 3201 (Introduction to Computer Vision), Project 3. Classical stereo on Middlebury, zero-shot metric depth (UniDepthV2-S) on NYU Depth V2, frame-wise vs video depth (Depth Anything V2-S vs Video Depth Anything-S) on the DAVIS rollercoaster clip, and one improvement: a single calibration scalar fitted on NYU train, placed either on the depth or on the camera.

Plans (Chinese): [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for the whole project, [PART3_PLAN.md](PART3_PLAN.md) for Part 3 (written before any Part 3 fit).

| Part | Status |
|---|---|
| 1.1 Classical stereo (Middlebury trainingQ) | done |
| 1.2 / 2.2 Frame-wise vs video depth (DAVIS clip) | done |
| 2.1 Metric depth on NYU (UniDepthV2-S) | done |
| 3 Improvement (scale / camera calibration) + point-cloud application | done |
| 3, second round: another camera (Middlebury) and another model size (UniDepthV2-L) | done |

## Setup

Tested on Windows 11, NVIDIA RTX 5070 Ti 16 GB, Intel i5-14600KF, Python 3.11, PyTorch 2.10 (CUDA 12.8).

```bash
git clone --recurse-submodules https://github.com/NanFeiDeXuMu/cvProject.git
cd cvProject
conda create -n depth python=3.11 -y && conda activate depth
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # Blackwell GPUs need CUDA 12.8+
pip install -r requirements.txt
```

The three official repositories are git submodules under `third_party/` and are imported directly; none of them is modified. Their pinned `torch==2.1.1` / `xformers` requirements are not installed, because those builds do not run on sm_120 GPUs; all three fall back to standard attention without xformers.

## Data and weights

```bash
bash scripts/download_data.sh           # Middlebury Q (~43 MB), DA-V2-S + VDA-S weights, NYU labeled .mat (2.8 GB) + splits
python -I src/nyu/extract_nyu.py        # NYU .mat -> data/nyu/{test,train}_{rgb,depth}.npy + scene metadata
```

The NYU file is fetched with 16 parallel range requests (`scripts/parallel_fetch.sh`), since the server limits per-connection speed. UniDepthV2-S (`lpiccinelli/unidepth-v2-vits14`) is downloaded from Hugging Face on first use; so is UniDepthV2-L (`lpiccinelli/unidepth-v2-vitl14`, 1.35 GiB), which only the second round of Part 3 needs. The video clip ships with the Video Depth Anything submodule.

Layout after download: `data/middlebury/MiddEval3/trainingQ/<scene>/`, `data/raw/nyu/`, `data/nyu/`, `checkpoints/`.

## Reproduce

All scripts run from the repository root. `-I` keeps Python from importing anything from the working directory; each script adds the repo root itself.

```bash
# Parts 1 and 2
python -I src/stereo/run_stereo.py              # Part 1.1 -> results/stereo_*.csv, figures/stereo_overview.png, per-scene panels in outputs/stereo/figures/
python -I src/video/run_video_depth.py          # Part 1.2 + 2.2 inference -> outputs/video/*.npz, results/video_efficiency.csv
python -I src/video/temporal_consistency.py     # optional RAFT-warped temporal error -> results/video_temporal_*.csv
python -I src/video/make_video_figures.py       # side-by-side mp4 + figures/video_*.png
python -I src/nyu/run_unidepth.py               # Part 2.1 inference on the 654 test images
python -I src/nyu/eval_nyu.py                   # course metrics -> results/nyu_unidepthv2_s_*.csv, figures/nyu_*.png
python -I src/nyu/run_unidepth.py --gt_intrinsics && python -I src/nyu/eval_nyu.py --name unidepthv2_s_gtK --no-figures   # diagnostic only

# Part 3 (train only until the freeze is committed)
python -I src/nyu/run_unidepth.py --split train # unchanged model on the 795 train images
python -I src/improve/focal_sweep.py            # train response tables for 17 fixed focal lengths (~20 min)
python -I src/improve/fit_calibration.py        # fits, 5-fold CV, ablations -> results/part3_*.csv; writes results/part3_frozen.json once
git add results/part3_frozen.json && git commit -m "Freeze Part 3 parameters"
python -I src/improve/eval_part3.py             # the frozen rows on NYU test, once; refuses to run on an uncommitted freeze
python -I src/improve/analyze_part3.py          # post-test description -> results/part3_analysis.json and small tables
python -I src/improve/make_part3_figures.py     # figures/part3_*.png
python -I src/improve/time_methods.py           # unchanged vs fixed focal, timed back to back -> results/part3_efficiency.csv
python -I src/app/pointcloud.py                 # application: 3D scores, bird's-eye figure, orbit video
python -I tests/test_calibration.py             # 16 checks on synthetic data, no dataset or GPU needed
python -I scripts/pack_results.py               # depth_results.zip, and the two videos copied to demo/

# Part 3, second round: another model size and another camera (nothing about ViT-S is refitted or re-scored)
python -I src/nyu/run_unidepth.py --split train --model l   # UniDepthV2-L, unchanged, on the 795 train images
python -I src/improve/focal_sweep.py --model l              # its train response tables (~15 min)
python -I src/improve/fit_calibration.py --model l          # -> results/part3_vitl_*.csv; writes results/part3_vitl_frozen.json once
git add results/part3_vitl_frozen.json && git commit -m "Freeze Part 3 parameters for ViT-L"
python -I src/nyu/run_unidepth.py --model l                 # UniDepthV2-L, unchanged, on the 654 test images
python -I src/improve/eval_part3.py --model l               # its frozen rows on NYU test, once -> results/part3_vitl_test_*
python -I src/improve/probe_middlebury.py                   # NYU-frozen numbers applied to the 15 Middlebury images -> results/part3_middlebury_*
python -I src/improve/probe_middlebury.py --model l         # -> results/part3_vitl_middlebury_*
python -I src/improve/make_generalization_figures.py        # figures/part3_generalization_*.png
```

On Windows, scripts that import PyTorch do no plotting: matplotlib's text layout aborts with a duplicate `libiomp5md.dll` once PyTorch's OpenMP runtime is loaded. Plots are drawn in separate scripts from saved results.

**Timing.** Every script that reports a time first asks Windows not to throttle its process (`src/utils/__init__.py: disable_power_throttling`). Without that, a process started from a background shell can be moved to the efficiency cores of a hybrid CPU, and the same inference loop takes about twice as long (39.6 ms against 20.3 ms per image for UniDepthV2-S, measured in one process on the same images). All times below were measured with throttling off; predictions and metrics are bit-identical either way.

## Results

### Part 1.1: Classical stereo (Middlebury v3, 15 trainingQ pairs)

OpenCV StereoBM (block 15) and StereoSGBM (block 5, 3-way, P1 = 8·3·25, P2 = 32·3·25), `numDisparities` = calib `ndisp` rounded up to a multiple of 16. Disparity = OpenCV output / 16. Depth: `Z = f · baseline / (d + doffs) / 1000` m.

**Invalid-prediction rule:** a pixel is invalid if `d <= 0` after dividing by 16 (OpenCV writes `minDisparity - 1` for unmatched and speckle-filtered pixels). `SGBM+LR` also drops pixels where `|d_L(x) - d_R(x - d_L(x))| > 1 px`. Errors are computed on pixels with finite, positive GT where the prediction is valid; "valid" is that count divided by the number of GT-valid pixels.

| Method | MAE (px) | MAE non-occluded (px) | Valid predictions | bad-2.0 | Depth AbsRel | Time / pair (ms, CPU) |
|---|---:|---:|---:|---:|---:|---:|
| StereoBM | 1.560 | 1.128 | 58.5% | 10.0% | 0.019 | 5.3 |
| StereoSGBM | 1.873 | 1.389 | 75.9% | 12.2% | 0.021 | 13.6 |
| StereoSGBM + LR check | 1.376 | 1.040 | 64.0% | 9.2% | 0.016 | 35.1 |

Mean over the 15 scenes; per-scene numbers in `results/stereo_per_scene.csv`. Lower MAE for BM comes with far fewer valid pixels: it only answers on well-textured regions. The hardest scenes are Jadeplant (thin branches, large occlusions) and PianoL (illumination change between views).

![stereo overview](figures/stereo_overview.png)

### Part 2.1: Zero-shot metric depth on NYU Depth V2 (654 test images)

Course protocol: predictions at 480×640, Eigen crop `[45:471, 41:601]`, GT in [0.001, 10] m, predictions clipped to that range, per-image metrics averaged over all 654 test images, no scale alignment. The model gets RGB only and runs with repository defaults.

| Method | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | Network input | Precision | ms / image | Peak GPU memory |
|---|---:|---:|---:|---|---|---:|---:|
| **UniDepthV2-S, zero-shot, RGB only** | **0.1145** | **0.399** | **0.892** | 644×490 | FP16 autocast (repo default) | 20.9 | 490 MiB |
| *Diagnostic only:* same model given NYU's calibrated intrinsics | 0.0922 | 0.358 | 0.926 | 644×490 | FP16 autocast | 22.5 | 491 MiB |

The diagnostic row uses camera information the protocol does not give the model, so it is not a reproduction result. It shows how much of the error comes from estimating the camera.

- **Distribution.** The median image has AbsRel 0.101 and δ1 0.955; 71 images with AbsRel > 0.2 pull the mean down. Per-image and per-scene-type numbers are in `results/nyu_unidepthv2_s_*.csv`, which also carry SqRel, RMSE-log, δ2 and δ3 as extra columns.
- **Absolute scale.** Per-image median(GT / pred) is 0.955 (IQR 0.908–1.006): predictions are typically 4–5% too far. Predicted focal length has a median of 574 px against NYU's 518.9 px (+10.6%), and a separate cluster of images with focal estimates 60–70% too short comes out too near. Focal error and scale error correlate at −0.58. With the calibrated camera that correlation drops to −0.05 and AbsRel falls to 0.092.
- **Precision is not a factor.** FP16 and FP32 give identical AbsRel on the first 100 test images.
- **Failure cases** (`figures/nyu_worst3.png`): glass doors and mirrors, large open spaces (bookstore), and dark objects where the Kinect ground truth is itself in-painted.

![NYU qualitative](figures/nyu_qualitative.png)
![NYU worst cases](figures/nyu_worst3.png)
![NYU scale diagnostics](figures/nyu_scale_diagnostics.png)

### Part 1.2 / 2.2: Frame-wise vs video depth (davis_rollercoaster.mp4)

The provided clip has **70 frames** (960×540, 24 fps), so "the first 100 frames" is the whole clip; `--max_len 100` has no effect. Both models receive the same 70 frames, read by Video Depth Anything's reader with `--max_res 640` (640×360), and both use `input_size 518` (network input 924×518). Outputs are relative depth.

Each method gets one normalization, the 2nd-98th percentile of its own predictions over all frames, frozen for every frame (`outputs/video/normalization.json`). Both use the same palette (turbo, near = warm). Colors do not represent a shared metric scale.

| Method | Precision | ms / frame | Peak GPU memory |
|---|---|---:|---:|
| Depth Anything V2-Small, frame-wise | FP32 (repo default) | 49.9 | 415 MiB |
| Video Depth Anything-Small, offline | FP16 autocast (repo default) | 76.8 | 8015 MiB |

Times include pre/post-processing; VDA's time is one call over the whole clip divided by 70. VDA processes 32-frame windows with 10-frame overlap, which accounts for most of its memory.

Side-by-side video (RGB | frame-wise | video): [demo/davis_rollercoaster_side_by_side.mp4](demo/davis_rollercoaster_side_by_side.mp4) (3 MB; the scripts write it to `outputs/video/`).

![video key frames](figures/video_keyframes.png)

The x-t slice stacks image row y = 200 over time. Flicker shows up as horizontal streaks across a beam's track; the frame-wise model has visibly more of them, especially on the coaster car (frames 45-65).

![x-t slice](figures/video_xt_slice.png)

Per-frame mean and 90th percentile of each model's raw output, divided by its clip mean. Both follow the same slow trend as the camera pans, but the frame-wise 90th percentile jitters from frame to frame while the video model's curve is smooth.

![scale curve](figures/video_scale_curve.png)

**Optional numeric check.** RAFT-large flow between consecutive frames, a forward-backward test to drop occluded pixels, then `|d_t - warp(d_{t+1})|` with each method's depth mapped to [0, 1] by its frozen clip range. Both methods are scored on identical pixels; sky is excluded using the frame-wise model, which outputs exactly 0 there.

| Method | Mean warp error (fraction of clip range) | Max over 69 pairs |
|---|---:|---:|
| Depth Anything V2-S, frame-wise | 0.047 | 0.063 |
| Video Depth Anything-S | 0.038 | 0.046 |

VDA is about 20% lower, consistently across the clip. Both share an error floor from flow mistakes at the edges of thin beams.

**Remaining artifact.** VDA stitches its 32-frame windows with a scale + shift alignment that is only clipped below zero. The sky is exactly 0 in the first window (frames 0–23) and drifts up to 0.4% of VDA's range by frame 69 (`results/video_sky_level.csv`). That is too small to see in the colorized video, but it means VDA no longer outputs exactly 0 at infinity after its first window. Any metric that masks sky by thresholding VDA's own output will silently include sky pixels from frame 24 on.

![temporal error](figures/video_temporal_error.png)

### Part 3: One calibration scalar, on the depth or on the camera?

**The limitation.** Part 2.1 traced much of UniDepthV2-S's scale error on NYU to its own camera estimate: the median focal estimate is 11% too long, about 7% of the images get an estimate near a third of the true value, and with NYU's calibrated intrinsics AbsRel falls from 0.1145 to 0.0922.

**The one improvement** is direction B, metric scale calibration: fit a single number on the 795 NYU train images, freeze it, apply it to all 654 test images. The question is where that number should sit.

| | Method | Fitted on train | Extra cost at test time |
|---|---|---|---|
| M0 | UniDepthV2-S, unchanged | – | – |
| M1 | Global depth scale, `Z' = s · Z` (direction B as the handout states it) | s = 0.944 | none |
| **M2** | Global focal length: every image is given the same pinhole camera (`fx = fy = f`, centered principal point) through the model's camera input | f = 488.4 px | +1.6 ms per image |

M2 uses the same information as M1: the train depth maps and the fact that all images come from one camera. NYU's calibration file is not read; f is the value that minimizes train AbsRel.

**Protocol.** The plan, the selection rule and the expected outcomes were written before any fit ([PART3_PLAN.md](PART3_PLAN.md)). Everything was fitted on train. The primary method was chosen by 5-fold cross-validation grouped by scene: M2 beat M1 by 0.0098 AbsRel out of fold, against a fold-to-fold standard deviation of 0.0053. Parameters and the list of rows were frozen in `results/part3_frozen.json` and committed (`cff09bd`) before the test split was scored, once (`1f7d233`). The analysis further down was done after that and selects nothing.

**Test results**, course protocol, 654 images. "Train" is the out-of-fold AbsRel on the train split; the change column is against M0 with a 95% bootstrap interval over images.

| | Method | Train AbsRel | Test AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | Change in test AbsRel | Images better / same / worse |
|---|---|---:|---:|---:|---:|---|---|
| M0 | unchanged | 0.1179 | 0.1145 | 0.399 | 0.892 | – | – |
| M1 | global depth scale | 0.1042 | 0.1015 | 0.394 | 0.898 | −0.0131 (−0.0162 to −0.0099) | 380 / 33 / 241 |
| **M2** | **global focal length (primary)** | **0.0944** | **0.0898** | **0.359** | **0.932** | **−0.0247 (−0.0284 to −0.0211)** | 426 / 44 / 184 |
| A1 | consensus focal: the model's own median estimate, 573 px, no depth GT | 0.1167 | 0.1112 | 0.383 | 0.901 | −0.0033 (−0.0061 to −0.0005) | 219 / 278 / 157 |
| A2 | per-image depth scale predicted from the model's focal estimate, no re-inference (2 parameters) | 0.0987 | 0.0943 | 0.371 | 0.925 | −0.0202 (−0.0237 to −0.0167) | 408 / 44 / 202 |
| A3 | focal length + residual depth scale (2 parameters) | 0.0943 | 0.0892 | 0.357 | 0.933 | −0.0253 (−0.0289 to −0.0217) | 436 / 32 / 186 |
| A4 | power law `s · Z^γ` (2 parameters) | 0.1039 | 0.1006 | 0.391 | 0.900 | −0.0139 (−0.0171 to −0.0106) | 391 / 28 / 235 |
| *D2* | *diagnostic: NYU's calibrated K* | 0.0971 | 0.0922 | 0.358 | 0.926 | −0.0223 (−0.0253 to −0.0194) | 438 / 50 / 166 |
| *D1* | *diagnostic: per-image oracle scale (uses each test image's GT)* | 0.0647 | 0.0604 | 0.295 | 0.949 | −0.0542 (−0.0585 to −0.0499) | 526 / 128 / 0 |

M1 lowers test AbsRel by 11.4% and M2 by 21.6% (11.6% and 20.0% out of fold on train). Same network input (644×490), FP16, one forward pass per image for every row. Timed back to back on 200 test images: 19.8 ms per image unchanged, 21.3 ms with a given camera, 489 MiB peak for both (`results/part3_efficiency.csv`); M1, A2 and A4 are arithmetic on the unchanged output.

![focal response](figures/part3_focal_response.png)

**What the focal sweep on train shows**

- **The best focal is not the true focal.** Given the calibrated 519 px the model still predicts 1.3% too far; its median depth is unbiased at 503 px; AbsRel, which charges more for overestimates, is lowest at 488 px. On test the fitted focal beats the calibrated camera by 0.0024 AbsRel (−0.0036 to −0.0012, a comparison made after scoring).
- **Depth follows the given focal only partly:** predicted depth scales as focal^0.43, not focal^1.
- **One camera for all images is necessary but not sufficient.** With the model's own median focal for everyone (A1) almost nothing is gained. With any common focal from 360 to 700 px plus one global depth scale, train AbsRel is 0.094–0.100: the gain needs the bias removed and the per-image camera variation removed, and the scalar can sit on either side. That is also why A3 does not beat M2.
- **A constant on the output cannot do this.** M1 and the power law A4 stop at 0.10. A2, which reads the model's focal estimate to choose a per-image scale without re-running the network, recovers 82% of M2's gain.

**Who gains and who loses** (after scoring)

![who benefits](figures/part3_test_who_benefits.png)

- **Both corrections hurt images whose scale was already right.** Of the 149 test images with median(GT / pred) in 0.97–1.03, M1 makes 77% worse and M2 69% (mean AbsRel 0.058 → 0.077 and 0.078).
- **M2's edge over M1 comes from the images the model takes for wide-angle shots.** 70% of it comes from the 67 images with a focal estimate below 480 px. They are predicted too near; M1 pushes them nearer (0.155 → 0.193 for the 48 below 400 px), M2 repairs them (0.100).
- **Those are deep, open scenes.** On train the share of images with a focal estimate below 400 px rises from 1% when the far depth is under 3 m to 33% above 8 m (41% on test).
- **What is left.** A per-image oracle scale would remove 0.054 from the unchanged model's AbsRel, 0.041 after M1 and 0.033 after M2; 0.057–0.060 remains that no scale can remove. M2 closes 46% of the gap between the unchanged model and that oracle, M1 24%.

![short focal cluster](figures/part3_short_focal_cluster.png)

**How much labelled data, and does it carry over?**

![sample efficiency](figures/part3_sample_efficiency.png)

- Calibrating M2 on 5, 10 and 50 random train images gives 0.099, 0.097 and 0.095 on the other train images (0.0944 with all 795). M1 calibrated on a single image is worse on average than no calibration (0.133 against 0.118).
- With one depth point per image carrying 20% noise, M2 breaks even at about 10 images and reaches 0.107 with 50.
- Leaving one scene type out of the fit, M2 beats the unchanged model on all 10 held-out types and M1 on 9. The best focal still differs between scene types (408–518 px), so the fitted value is not a pure camera constant: it also absorbs scene-dependent depth bias.
- A different camera needs its own calibration images. The second round below tests this on Middlebury: neither fitted number carries over.

**Expectations written before fitting**

| Expectation | Outcome | |
|---|---|---|
| s in 0.94–0.97 | 0.944 | held |
| M1 lowers test AbsRel by at most 5% | 11.4% | did not hold |
| Images already predicted too near get worse under M1 | 0.160 → 0.203 on the 58 such test images | held |
| f in 500–540 px | 488.4 px | did not hold |
| M2 test AbsRel in 0.090–0.095 | 0.0898 | did not hold (slightly better) |
| The best f varies less across scene types than the best s | 7.5% against 2.9% (comparable once converted to depth) | did not hold |
| 10 labelled images reach 98% of the full-fit gain | 90% with 10, 98% with about 50 | did not hold |
| After a per-image oracle scale, more than half of the error remains | 53% | held |

**Failure cases**, each picked by a fixed rule (`results/part3_failure_cases.csv`). Columns: RGB, GT, unchanged, M2, then AbsRel maps for unchanged, M1 and M2.

![failure cases](figures/part3_failure_cases.png)

- **Largest loss under M1** (#550, living room): the scale was right, so a global factor adds error everywhere (0.066 → 0.119).
- **Largest loss under M2** (#40, bookstore): the model's own short focal estimate happened to pair with the right depth; replacing the camera breaks that pair (0.081 → 0.234; the calibrated camera is worse still, 0.266).
- **Largest error after an oracle scale** (#201, bedroom): shape error next to in-painted ground truth; no scalar helps (0.381, still 0.335 with the image's own oracle scale).
- **Largest gain under M2** (#184, study): a view through a doorway, still poor after the correction (0.563 → 0.382).

### Part 3, second round: does it carry over?

The first round left two questions open: is the fitted number a property of the camera, of the model, or only of this pair, and is "the best focal is not the true focal" specific to the small model? This round was designed after the first round's test results were known ([PART3_PLAN.md](PART3_PLAN.md) section 10, expectations again written before running). It adds no second improvement, refits nothing for ViT-S and does not score the ViT-S test split again.

**Another model size: UniDepthV2-L on NYU.** Same pipeline, focal grid and selection rule, with its own freeze (`results/part3_vitl_frozen.json`, committed in `2edee4f` before its test split was scored, once). First the train side: AbsRel out of fold on the 795 train images, 5 folds grouped by scene.

| | ViT-S | ViT-L |
|---|---:|---:|
| M0 unchanged | 0.1179 | 0.0838 |
| M1 global depth scale | 0.1042 (s = 0.944) | 0.0783 (s = 0.969) |
| M2 global focal length | 0.0944 (f = 488.4 px) | 0.0744 (f = 502.3 px) |
| *D2 diagnostic: NYU's calibrated K* | 0.0971 | 0.0756 |
| *D1 diagnostic: per-image oracle scale* | 0.0647 | 0.0515 |
| M2's edge over M1 / fold-to-fold standard deviation | 0.0098 / 0.0053 | 0.0039 / 0.0062 |
| Primary method by the rule | M2 | M1 |
| Model's median focal estimate (true 519 px) | 573 px | 541 px |
| Train images with a focal estimate below 400 px | 48 | 0 |
| Focal at which the median depth is unbiased | 503 px | 510 px |
| Predicted depth scales as focal^α | α = 0.43 | α = 0.45 |

- **Both corrections shrink with the better camera estimate of the larger model:** M1 lowers train AbsRel by 6.5% (ViT-S: 11.6%) and M2 by 11.2% (20.0%).
- **For ViT-L the rule picks M1.** M2 is still ahead, but by less than one fold-to-fold standard deviation.
- **The best focal is again below the true one**, 502 px against 519 px, and again slightly better than the calibrated camera (0.0744 against 0.0756).

ViT-L on NYU test, course protocol, 654 images; columns as in the first-round table. The ablations A2–A4 are in `results/part3_vitl_test_main.csv`.

| | Method | Train AbsRel | Test AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | Change in test AbsRel | Images better / same / worse |
|---|---|---:|---:|---:|---:|---|---|
| M0 | unchanged | 0.0838 | 0.0794 | 0.324 | 0.947 | – | – |
| **M1** | **global depth scale (primary for ViT-L)** | **0.0783** | **0.0738** | **0.320** | **0.954** | **−0.0056 (−0.0073 to −0.0039)** | 342 / 77 / 235 |
| M2 | global focal length | 0.0744 | 0.0695 | 0.309 | 0.957 | −0.0099 (−0.0118 to −0.0080) | 366 / 82 / 206 |
| A1 | consensus focal: the model's own median estimate, 541 px, no depth GT | 0.0814 | 0.0769 | 0.319 | 0.949 | −0.0025 (−0.0034 to −0.0016) | 212 / 326 / 116 |
| *D2* | *diagnostic: NYU's calibrated K* | 0.0756 | 0.0707 | 0.311 | 0.954 | −0.0087 (−0.0101 to −0.0073) | 345 / 184 / 125 |
| *D1* | *diagnostic: per-image oracle scale (uses each test image's GT)* | 0.0515 | 0.0458 | 0.260 | 0.965 | −0.0336 (−0.0371 to −0.0303) | 472 / 182 / 0 |

- **Test agrees with train.** M1 lowers test AbsRel by 7.0% and M2 by 12.5% (6.5% and 11.2% out of fold on train); for ViT-S the figures were 11.4% and 21.6%.
- **The rule was cautious for ViT-L.** M1 stays the primary row because it was frozen as such. On test M2 is better than M1 by 0.0043 (95% interval 0.0034 to 0.0053 over images, 0.0033 to 0.0056 when whole scenes are resampled). The standard deviation the rule compared against (0.0062) was the spread of M2's fold means, which mostly measures how hard a fold's scenes are and is shared by both methods. This comparison was made after scoring and selects nothing.
- **The fitted focal again edges out the calibrated camera**, 0.0695 against 0.0707 (difference 0.0012, interval 0.0005 to 0.0019); for ViT-S it was 0.0898 against 0.0922.
- **Cost.** Network input 644×490, FP16, one forward pass per image for every row: 46.7 ms per image unchanged and 50.1 ms with a given camera, about 2650 MiB peak, both measured during the evaluation run (ViT-S: 19.8 ms, 21.3 ms, 489 MiB).

**Another camera: the 15 Middlebury images of Part 1.** Ground-truth depth comes from the ground-truth disparity and `calib.txt`. Nothing is fitted on Middlebury; each row applies a number frozen on NYU. AbsRel is averaged over the 15 images, on all pixels with ground truth, without a depth cap; intervals are 95% bootstrap intervals over the 12 scenes (three images are a second exposure of a scene).

| Row | ViT-S AbsRel | Change (interval), better / same / worse | ViT-L AbsRel | Change (interval), better / same / worse |
|---|---:|---|---:|---|
| Unchanged, RGB only | 0.238 | – | 0.211 | – |
| NYU depth scale (× 0.944, × 0.969) | 0.218 | −0.020 (−0.045 to +0.013), 8 / 0 / 7 | 0.217 | +0.005 (−0.012 to +0.023), 4 / 1 / 10 |
| NYU focal in pixels (488 px, 502 px, centered) | 0.222 | −0.016 (−0.055 to +0.025), 7 / 2 / 6 | 0.241 | +0.030 (−0.012 to +0.068), 3 / 0 / 12 |
| NYU focal as a ratio of the calibrated focal (× 0.941, × 0.968) | 0.290 | +0.052 (−0.059 to +0.159), 5 / 0 / 10 | 0.214 | +0.002 (−0.083 to +0.084), 8 / 0 / 7 |
| *Diagnostic: calibrated camera from `calib.txt`* | 0.314 | +0.076 (−0.050 to +0.190), 5 / 0 / 10 | 0.219 | +0.007 (−0.087 to +0.091), 8 / 0 / 7 |
| *Diagnostic: per-image oracle scale* | 0.065 | −0.173 (−0.242 to −0.113) | 0.045 | −0.166 (−0.236 to −0.101) |

![focal response on two datasets and two model sizes](figures/part3_generalization_focal.png)

- **No number fitted on NYU carries over reliably.** Every interval of a non-oracle row includes zero, for both models. The NYU depth scale even changes sign: ViT-S predicts the median Middlebury image 15% too far, so a scale below 1 helps a little; ViT-L predicts it 12% too near, so the same kind of scale hurts.
- **The true camera does not help here.** On NYU the calibrated camera was one of the best rows. On Middlebury it makes ViT-S worse on 10 of 15 images and leaves ViT-L where it was. Both models underestimate the focal length on all 15 images (median 68% and 63% of the calibrated value), and with the calibrated camera their depth is too far (+27% and +5% for the median image).
- **The best focal ratio is not a constant of the model.** AbsRel is lowest at 0.94 (ViT-S) and 0.97 (ViT-L) times the calibrated focal on NYU, and at 0.58 and 0.76 on Middlebury. It is below 1 in all four cases, so the direction of the first-round finding holds; its size belongs to the data.
- **What carries over is the slope.** Predicted depth scales as focal^0.43 and focal^0.45 on NYU and as focal^0.43 and focal^0.42 on Middlebury: both models follow the camera they are given to the same partial degree on both datasets.
- **Consequence.** The fitted scalar calibrates one model on one camera and scene distribution. It should not be read as the camera's focal length, and a new camera needs its own labelled images (about 10 to 50 in the first round).

![Middlebury image by image](figures/part3_generalization_middlebury.png)

Limits of this probe: 15 images of 12 close-range indoor scenes (1.3–7.3 m) with fields of view of 17°–61° against NYU's 63°, so the intervals are wide. The focal ratios below 0.70 were added after the first run, because the minimum lay below the grid written down in the plan (open markers in the figure).

**Expectations written before this round**

| Expectation | Outcome | |
|---|---|---|
| The NYU focal in pixels is worse than the unchanged model on Middlebury | ViT-S 0.222 against 0.238; ViT-L 0.241 against 0.211 | did not hold for ViT-S |
| The NYU depth scale makes more images worse than better | ViT-S 8 better, 7 worse; ViT-L 4 better, 10 worse | held for ViT-L only; the reason given (depth too near) was wrong for ViT-S |
| The model's focal estimate is below the calibrated one, median ratio 0.6–0.95 | 15 of 15 images; 0.68 and 0.63 | held |
| α in 0.3–0.6 on Middlebury | 0.43 and 0.42 | held |
| The calibrated camera beats the unchanged model | 0.314 against 0.238; 0.219 against 0.211 | did not hold |
| The best focal ratio on Middlebury is in 0.90–1.00 | 0.58 and 0.76 | did not hold |
| ViT-L: median focal estimate within 5% of 519 px, under 2% of train images below 400 px | +4.2%, none | held |
| ViT-L: s in 0.96–1.02, f in 480–519 px, α in 0.3–0.6 | 0.969, 502.3 px, 0.45 | held |
| ViT-L: the rule picks M1 | M1 | held |
| ViT-L on test: unchanged AbsRel in 0.05–0.08 | 0.0794 | held (at the upper edge) |
| ViT-L on test: M1 gains under 5%, M2 and the calibrated camera under 10% | 7.0%, 12.5%, 10.9% | did not hold (the gains are larger) |

### Application: metric point clouds

A point cloud needs the camera as well as the depth, so it shows what AbsRel cannot. `src/app/pointcloud.py` back-projects each NYU test image three ways and compares with the cloud from GT depth and NYU's calibrated camera. The 3D scores were defined after the test split had been scored and played no part in choosing the method.

| Cloud | Mean relative 3D error ↓ | Median width, relative to GT | Images with width off by more than 10% ↓ |
|---|---:|---:|---:|
| Unchanged model, its own depth and camera | 14.3% | ×0.95 | 40% |
| M1, global depth scale | 13.1% | ×0.90 | 62% |
| M2, global focal length for depth and camera | 10.3% | ×1.04 | 33% |
| *Diagnostic: M2 depth with NYU's calibrated camera* | 9.1% | ×0.98 | 27% |

- **M1 fixes depth and makes rooms narrower.** In the unchanged model a 5% depth overestimate and an 11% focal overestimate partly cancel in the lateral direction; rescaling the depth removes one of the two errors and exposes the other.
- **M2's remaining lateral error is its focal:** 488 px is 6% short of the true 519 px, so clouds come out 4% too wide.
- **The 48 images taken for wide-angle shots** come out 2.3 times too wide in the unchanged model (47% 3D error); M2 brings them to ×1.00 and 11%.
- **Image #40, the one M2 hurts most by AbsRel, is better in 3D** (54% → 30%), because the unchanged cloud is 2.5 times too wide.

![point clouds from above](figures/part3_app_pointcloud.png)

Bird's-eye views with a 1 m grid for three scenes picked by rule. The orbit video [demo/pointcloud_orbit.mp4](demo/pointcloud_orbit.mp4) (4 MB; written to `outputs/app/`) shows the same three scenes as colored clouds (GT | unchanged | M2) from one moving virtual camera; stills:

![orbit stills](figures/part3_app_pointcloud_views.png)

## depth_results.zip

`python -I scripts/pack_results.py` packs the two deliverables: the side-by-side RGB / frame-wise / video depth comparison on the rollercoaster clip (`outputs/video/davis_rollercoaster_side_by_side.mp4`) and the application output (`outputs/app/pointcloud_orbit.mp4` with the bird's-eye figure). The archive is submitted on Canvas and is not kept in this repository. The same script copies the two videos to [demo/](demo/), which is tracked, so they can be watched here without running anything.

## Acknowledgements

Datasets: Middlebury Stereo 2014 (Scharstein et al., GCPR 2014), NYU Depth V2 (Silberman et al., ECCV 2012), DAVIS clip from the Video Depth Anything repository. Models and code: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything), [UniDepth](https://github.com/lpiccinelli-eth/UniDepth). Each is used under its own license.

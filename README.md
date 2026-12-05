# MetricVision

[![CI](https://github.com/MR-project-1/MetricVision/actions/workflows/ci.yml/badge.svg)](https://github.com/MR-project-1/MetricVision/actions/workflows/ci.yml)
[![Project page](https://img.shields.io/badge/project%20page-github.io-0891b2)](https://mr-project-1.github.io/MetricVision/)

MetricVision compares classical and learned stereo visual odometry (VO) on a powered wheelchair with two
Intel RealSense cameras. Run it live with ROS 2 Humble or offline on recorded ROS bags, KITTI, and EuRoC.
The two sparse front ends use the same rigid-rig pose refinement and sliding-window bundle adjustment (BA).

| Approach | Front end |
| --- | --- |
| Classical | FAST corners, ORB stereo matching, and KLT tracking with a circular left/right check |
| Learned | SuperPoint keypoints and LightGlue matching with epipolar filtering and KLT subpixel refinement |

![Wheelchair VO debug view with tracked features, stereo matches, and the estimated path](assets/readme/wheelchair_vo_debug.jpg)

[Quick start](#quick-start) · [Live ROS 2](#live-ros-2) · [Offline evaluation](#offline-evaluation) ·
[Benchmark results](#benchmark-results) · [Calibration](#camera-calibration) · [Repository layout](#repository-layout)

## Quick start

Install `uv` and run the built-in synthetic sequence. It runs on CPU without ROS, a GPU, or a dataset download.
The repository pins Python 3.10 to match ROS 2 Humble.

```bash
git clone https://github.com/MR-project-1/MetricVision.git
cd MetricVision
uv sync
uv run metricvision run configs/synthetic.yaml
```

The run prints a metrics summary and saves its trajectory and frame statistics to `results/synthetic/orb/`.
Use `uv run metricvision list` to see the available datasets, front ends, and depth estimators.

For SuperPoint, ALIKED, SegFormer, or Depth Anything V2, install the optional learned dependencies with
`uv sync --extra learned`. The first run can download model weights.

## Live ROS 2

Open the repository in VS Code and select **Dev Containers: Reopen in Container**, then choose
**metricvision (laptop, CUDA)**. The host needs Docker, the NVIDIA Container Toolkit, and an NVIDIA driver
version 550 or newer. The container installs ROS 2 Humble, creates the Python environment with the learned
extra, and builds `metricvision_ros`. Host `~/datasets` is mounted at `/data`. Set `ROS_DOMAIN_ID` on the host
before opening the container if your robot uses a different domain than the default, `7`.

The launch expects `cam1` on the left and `cam2` on the right, both streaming color at 640 × 480 and 15 fps.
If the wheelchair streams are down, start the cameras in separate ROS terminals with the RealSense driver installed.

```bash
ros2 launch realsense2_camera rs_launch.py camera_name:=cam1 camera_namespace:=cam1 \
  serial_no:="'203522252036'" rgb_camera.color_profile:=640x480x15
ros2 launch realsense2_camera rs_launch.py camera_name:=cam2 camera_namespace:=cam2 \
  serial_no:="'234322307090'" rgb_camera.color_profile:=640x480x15
```

Run from the repository root in a container terminal.

```bash
# Compare both approaches with RViz and the dashboard.
ros2 launch metricvision_ros vo.launch.py

# Run the classical approach headlessly without learned models.
ros2 launch metricvision_ros vo.launch.py approaches:=classical \
  dynamic_mask:=false rviz:=false dashboard:=false

# Record a bag alongside the live report.
ros2 launch metricvision_ros vo.launch.py record:=true

# Replay a recorded bag at half speed. Replace run_01 with your bag name.
ros2 launch metricvision_ros vo.launch.py bag:="$PWD/ros_bags/run_01" rate:=0.5
```

The default launch enables five-keyframe BA and SegFormer people masking. Set `window:=0` to disable BA,
`dynamic_gate:=true` to reject stereo observations inconsistent with their landmarks, or `depth_prior:=true`
to enable gated monocular depth priors. `approaches` also accepts `aliked`, `superpoint`, and `mast3r` for the
dense front ends. Run `ros2 launch metricvision_ros vo.launch.py --show-args` for launch options. Camera topics,
reference topics, and tracking parameters are in [vo_params.yaml](ros2_ws/src/metricvision_ros/config/vo_params.yaml).

The dashboard shows depth, the people mask, VO tracks, and path and heading comparisons. It can also plot gyro
heading from `/livox/imu`. The live comparison uses DLIO lidar odometry (`/Odometry`) when available, with wheel
odometry (`/odom`) as the fallback. The first approach publishes to `/vo/*`, and additional approaches use
`/vo_<approach>/*`.

Press **Ctrl+C** once to finish saving. Open `results/live/<timestamp>/report.html` for the comparison,
interactive plots, and available recordings. The run folder also holds TUM trajectories, per-frame CSVs,
calibration snapshots, and a `bag/` if recording was enabled. To save a report during a run, use **Save full
report** in the dashboard or call `ros2 service call /vo/save std_srvs/srv/Trigger`. To rebuild a report
from saved data, run `python -m metricvision.evaluation.live_report results/live/<timestamp>` with your run path.

<details>
<summary>Jetson AGX Orin setup</summary>

On the Jetson, read `/etc/nv_tegra_release` and set `L4T_TAG` in the
[Jetson dev container configuration](.devcontainer/jetson/devcontainer.json) to the matching release.
Connect to the Jetson with VS Code Remote SSH, open the repository, and select **metricvision (Jetson AGX)**
when reopening in a container. Run the synthetic sequence from the quick start to verify the environment.

</details>

## Offline evaluation

The CLI reads KITTI, EuRoC, and SQLite ROS 2 bags directly. From the host, download a single sequence with
the repository’s dataset helper. Inside the laptop container, use `/data` in place of `$HOME/datasets`.

```bash
uv run --with remotezip python scripts/download_datasets.py kitti \
  --sequence 00 --out "$HOME/datasets/kitti"
uv run --with remotezip python scripts/download_datasets.py euroc \
  --sequence MH_01_easy --out "$HOME/datasets/euroc"
```

| Dataset | Expected layout | Reference |
| --- | --- | --- |
| KITTI odometry | `kitti/sequences/00/` and `kitti/poses/00.txt` | Left camera ground truth for sequences 00–10 |
| EuRoC MAV | `euroc/MH_01_easy/mav0/` | IMU body-frame ground truth |
| Wheelchair bags | `ros_bags/<name>/` containing `metadata.yaml` and `.db3` files | Wheel odometry by default, DLIO for the bag study |

### Single sequence

```bash
uv run metricvision run configs/kitti.yaml --dataset-root "$HOME/datasets/kitti" \
  --sequence 00 --pipeline sparse --window 5 --run-name classical

uv run metricvision run configs/euroc.yaml --dataset-root "$HOME/datasets/euroc/MH_01_easy" \
  --pipeline sparse --window 5 --run-name classical

uv run metricvision run configs/wheelchair.yaml --dataset-root ros_bags/run_01 \
  --pipeline sparse --window 5 --run-name classical
```

Add `--max-frames 300` for a short run or `--stereo-frontend superpoint_lightglue --run-name learned` to
run the learned sparse approach. The dense pipeline uses SGBM stereo depth by default and accepts `--matcher`
values such as `orb`, `sift`, `superpoint_lightglue`, `aliked_lightglue`, and `mast3r`.
MASt3R requires an additional checkout and model weights. [MASt3R setup](src/metricvision/frontend/dense_mast3r.py)

Each run writes `summary.json`, `frame_stats.csv`, and trajectories in TUM and KITTI formats to
`results/<sequence>/<run-name>/`. Use `--output-dir` to change the results root.

### Batch comparisons and visualization

Install the learned extra before running either comparison script.

```bash
# Compare the classical and learned approaches on available bags, KITTI 00, and EuRoC MH_01.
BAGS_DIR=ros_bags KITTI_ROOT="$HOME/datasets/kitti" \
  EUROC_ROOT="$HOME/datasets/euroc/MH_01_easy" scripts/run_simulation.sh

# Compare four variants per bag, with and without the people mask and geometric gate.
BAGS_DIR=rosbags_all JOBS=1 scripts/run_bag_study.sh

# Watch both approaches on one bag, or render a standalone VO video.
uv run python scripts/compare_live.py --bag ros_bags/run_01
uv run python scripts/visualize_vo.py --bag ros_bags/run_01 \
  --video results/vo.mp4 --no-show
```

The two batch scripts produce `report.html`, `report.md`, `summary.csv`, plots, and per-run logs in
`results/simulation/` and `results/rosbags_all/`, respectively. Reports include tracking loss, speed,
SE(3)-aligned absolute trajectory error (ATE), and relative pose error (RPE). The simulation report also
compares end position, heading, and path length with both trajectories anchored at the start.

The bag study defaults to [the November 29 wheelchair configuration](configs/wheelchair_20261129.yaml).
Set `CONFIG` to use a rig calibration and topic layout that match your bags.

## Benchmark results

### KITTI 00 and EuRoC MH_01

| Configuration | KITTI ATE | KITTI translation drift | KITTI rotation drift | EuRoC ATE |
| --- | ---: | ---: | ---: | ---: |
| Dense ORB + SGBM | 8.97 m | 1.73% | 0.79°/100 m | 13.7 cm |
| Sparse FAST/ORB/KLT + fused landmarks + rigid-rig pose refinement | 10.38 m | 1.39% | 0.50°/100 m | 5.2 cm |
| Sparse + five-keyframe BA | **6.33 m** | **1.18%** | **0.39°/100 m** | **5.1 cm** |
| Sparse + BA + gated Depth Anything V2 priors | 7.51 m | 1.33% | 0.45°/100 m | 6.5 cm |
| Left-camera VO with Depth Anything V2 | 116.5 m | 12.6% | 3.36°/100 m | 216.6 cm |

ATE uses rigid SE(3) alignment with scale fixed. KITTI drift uses 100–800 m segments.

<details>
<summary>Reproduce the ablations</summary>

The experiment runner compares the dense and sparse baselines, point anchoring, and PnP refinement options
across both datasets. The CLI adds windowed BA, depth priors, and dynamic filtering.

```bash
KITTI_ROOT="$HOME/datasets/kitti" EUROC_ROOT="$HOME/datasets/euroc/MH_01_easy" \
  JOBS=2 scripts/run_experiments.sh

uv run metricvision run configs/kitti.yaml --dataset-root "$HOME/datasets/kitti" \
  --sequence 00 --pipeline sparse --window 5 --run-name sparse_fused_lm_ba5

uv run metricvision run configs/kitti.yaml --dataset-root "$HOME/datasets/kitti" \
  --sequence 00 --pipeline sparse --window 5 --depth-prior --run-name sparse_ba5_prior

uv run metricvision run configs/kitti.yaml --dataset-root "$HOME/datasets/kitti" \
  --sequence 07 --pipeline sparse --window 5 --dynamic-gate --dynamic-mask \
  --run-name sparse_ba5_gate_mask
```

To reproduce the monocular baseline, use `--pipeline dense --depth depth_anything_v2`. Depth Anything V2
and the semantic mask require `uv sync --extra learned`.

</details>

In a separate experimental revision, the hybrid SuperPoint + LightGlue system with GTSAM BA and DINOv2
loop closure reached 1.73 m ATE on KITTI 00. The simulated darkness, blur, and fast-motion tests recorded 0%
tracking loss for the learned front end and 2–5% for the classical front end.
[Trajectory and robustness figures](https://mr-project-1.github.io/MetricVision/#results)

### Classical and learned comparison

Both approaches used the sparse pipeline and five-keyframe BA. KITTI 00 was evaluated against ground truth,
and the three wheelchair bags were evaluated against wheel odometry.

| Sequence | Classical ATE | Learned ATE | Classical speed | Learned speed |
| --- | ---: | ---: | ---: | ---: |
| KITTI 00 | 6.628 m | 7.571 m | 12.6 fps | 7.1 fps |
| `run_01` | 0.275 m | 0.290 m | 25.4 fps | 11.8 fps |
| `small_run_01` | 0.030 m | 0.026 m | 24.9 fps | 8.4 fps |
| `small_run_02` | 0.052 m | 0.073 m | 22.8 fps | 12.8 fps |

### Wheelchair bag study

On the 28 m `run_human_long_loop`, with a person visible in 37% of frames, dynamic filtering lowered the
learned approach’s ATE and raised the classical approach’s ATE. The reference was DLIO lidar odometry.

| Approach | ATE |
| --- | ---: |
| Classical | **0.46 m** |
| Classical + people mask and geometric gate | 0.65 m |
| Learned | 0.79 m |
| Learned + people mask and geometric gate | 0.58 m |

![People masks and tracked features on the wheelchair, alongside the four trajectories against lidar](assets/readme/wheelchair_demo.jpg)

## Camera calibration

`cam1` is physically left and `cam2` right. The [rig files](configs/wheelchair/) store RealSense intrinsics,
the stereo transform (`right_from_left`), and the camera-to-wheelchair transform (`body_from_left`).
`rig_640x480_live.yaml` is the live default. `rig_640x480.yaml` is the default for the original recorded bags.

The live node checks vertical alignment at startup and after repeated tracking loss. If the stereo rotation
has drifted, it estimates a new rotation from image matches while keeping the MC-Calib baseline length.

<details>
<summary>Recalibrate after moving the cameras</summary>

Run MC-Calib with a ChArUco board, assigning `camera_0` to `cam1` and `camera_1` to `cam2`.
Save the resulting YAML and supply its path with `--mc-calib`. Record a short bag with both cameras at 640 × 480.
Start with about 20 seconds stationary, then drive several metres straight and make a clear turn with
wheel odometry active.

Run the following commands with your bag’s parent directory in `run_dir`. The first command uses the
MC-Calib baseline and the stationary frames to check rectification. If the MC-Calib rotation exceeds the
vertical-disparity threshold, the script fits the stereo rotation from the bag images. The final command
fits the camera-to-wheelchair rotation from VO and wheel odometry.

```bash
run_dir=results/live/YYYYMMDD_HHMMSS
rig=configs/wheelchair/rig_640x480_live.yaml

uv run python scripts/calibrate_rig_from_bags.py "$run_dir/bag" \
  --mc-calib configs/wheelchair/mc_calib_1280x720.yaml --out "$rig"

uv run metricvision run configs/wheelchair.yaml --dataset-root "$run_dir/bag" \
  --pipeline sparse --window 5 --calibration "$rig" \
  --run-name classical --output-dir results/simulation

uv run python scripts/estimate_camera_to_base.py --bags "$run_dir" \
  --run classical --calibration "$rig"
```

</details>

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No camera frames | Verify the camera topics and match `ROS_DOMAIN_ID` to the wheelchair (`7` by default). |
| Tracking failures | Inspect `/vo/debug_image` and the node’s tracking diagnostics. |
| RViz or the dashboard is slow | Try the headless classical launch in [Live ROS 2](#live-ros-2). |
| First learned run is slow to start | Check whether the model weights are downloading. The laptop container caches them across rebuilds. |

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/metricvision/`](src/metricvision/) | VO library, datasets, evaluation, and CLI |
| [`ros2_ws/src/metricvision_ros/`](ros2_ws/src/metricvision_ros/) | ROS 2 launch files, parameters, and RViz configuration |
| [`configs/`](configs/) | Dataset and experiment settings, plus wheelchair rig calibrations |
| [`scripts/`](scripts/) | Dataset downloads, batch runs, calibration, and report generation |
| [`tests/`](tests/) | Tests that run without external datasets or a GPU |
| [`site/`](site/) | GitHub Pages project site and citation |

Run `uv run pytest` for the test suite. The lint, formatting, and type-check commands are in the
[CI workflow](.github/workflows/ci.yml).

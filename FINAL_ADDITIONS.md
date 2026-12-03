# Final-submission additions

These additions close the gap between the final report and this branch, and add what the research problem
statement (RQ1: does the rigid-rig constraint help, and how does it compare with independent cameras?) still needed.
**All defaults are unchanged**: every existing config, the ROS 2 node and the reported VO numbers behave exactly
as before until an option is switched on (verified: identical trajectories with the default config, sparse with and
without window BA, and dense). 45 existing tests + 23 new tests pass (`tests/test_final_additions.py`).

## 1. What was missing and why it matters

| Report / proposal claim | Before | Now |
|---|---|---|
| Sec. 4.4: window BA "also in GTSAM ... fixed oldest keyframe or a prior from its previous marginal covariance" (Table 1 row 8) | only in commit `f3a98c4`, not on this branch | `odometry.window_solver: gtsam`, `odometry.window_gauge: fix/prior` |
| Sec. 4.5: loop closure, DINOv2/thumbnail place recognition, PnP verification, GTSAM pose graph (row 9, 32/37 loops) | only in `f3a98c4` | `odometry.loop_closure: true`, `odometry.loop.descriptor: thumbnail/dinov2` |
| Sec. 8 / proposal RQ1: per-camera vs averaged vs rigid comparison "remains to be run" | not implementable | `odometry.rig_mode: rigid/independent/averaged` + implied-extrinsic deviation + vertical-disparity monitor |
| No confidence intervals / significance | none | `scripts/compare_runs.py` (paired Wilcoxon on block means + block-bootstrap 95 % CI) |
| Consistency of the uncertainty used for weighting | none | LM pose covariance, frame-to-frame NEES in `summary.json` |
| Frame-rate independent drift (KITTI 10 Hz vs EuRoC 20 Hz) | 1-frame RPE only | `rpe_1s_trans_rmse_m`, `rpe_1s_rot_rmse_deg` |
| External baselines (ORB-SLAM3, VINS-Fusion) evaluated the same way | none | `scripts/evaluate_external.py` |
| Calibration sensitivity (metric scale vs extrinsic error) | none | KITTI `calib_file`, `baseline_scale` |
| RQ2: covariance weighting needs a heuristic baseline to beat | none | `odometry.max_depth_baselines` (classic "ignore points beyond N·B" gate) |
| RQ2: fused anchors treat the observing pose as exact, so repeated fusion gets over-confident | none | `odometry.anchor_pose_inflation` (adds R J Σ_T Jᵀ Rᵀ) |
| Consistency of the bundle-adjusted solution (the frame NEES ignores landmark uncertainty) | none | window marginal covariance (Schur inverse or GTSAM `Marginals`) → `ba_consistency` |
| Drift without ground truth (wheelchair loops), open-loop end-point error | none | `loop_closure_error_m/_pct`, `estimated_path_length_m`, `errors.final_position_error_m/_pct` |
| RQ3: how fragile is the rigid rig when the real rig differs from its calibration (knocked / flexing mount)? | only a baseline scale on KITTI | `rig_perturbation` for any dataset: exact right-camera rotation (pitch / yaw / roll) by image homography, baseline scale, mid-run onset |
| RQ3: can the system tell that the rig is no longer rigid? | monitors logged, nothing acts on them | rigidity alarm (row offset, roll tilt, implied-extrinsic rotation; running medians), `rigidity_monitor_interval` in rigid mode |
| Final report tables across ~20 settings x many sequences | by hand | `scripts/make_tables.py` (Markdown, LaTeX, CSV, significance), `config.yaml` saved per run |

## 2. New and changed files

New:

* `src/metricvision/backend/gtsam_window.py`: the existing `WindowBAProblem` solved in GTSAM.
  * `GenericStereoFactor3D` on `StereoPoint2(u_l, u_r, v)`: the same (u_l, v_l, u_r) residual as our LM.
  * Depth priors as a 1-D `CustomFactor`.
  * Huber on every factor.
  * Gauge: `NonlinearEqualityPose3`, or `PriorFactorPose3` built from the stored marginal.
  * Keyframe marginals via `gtsam.Marginals`.
  * On the KITTI-like test window it matches the NumPy solver to < 0.1 mm, with identical inlier sets.
* `src/metricvision/backend/loop_closure.py`: keyframe database, global descriptor, ORB matching plus PnP
  RANSAC plus rig LM verification, and a GTSAM pose graph.
  * Global descriptor: thumbnail, or DINOv2-small CLS.
  * Pose graph: VO edges with distance-scaled noise, and Huber-robust loop edges.
  * Outputs: a causal corrected pose (correction ∘ VO; the tracking state stays in the VO frame) and a smoothed
    trajectory.
* `src/metricvision/evaluation/consistency.py`: `se3_log` and frame-to-frame NEES.
* `src/metricvision/evaluation/statistics.py`: `paired_comparison`.
* `scripts/compare_runs.py`: paired comparison of two run sets.
  * Pairs per pose (ATE), per 1 s window (RPE) and per KITTI segment.
  * Pooled across sequences.
* `scripts/evaluate_external.py`: puts an external TUM/KITTI trajectory through our metrics.
* `src/metricvision/datasets/perturbation.py`: `PerturbedRigDataset`, wrapping any dataset (top-level config
  section `rig_perturbation`).
* `scripts/make_tables.py`: collects every `summary.json` (and `config.yaml`) into the report tables, with KITTI devkit
  errors and the paired-statistics table.
* `scripts/run_ablations.sh`: the final ablation matrix, the RQ3 sweep, statistics and tables (Section 4).
* `tests/test_final_additions.py`: 23 tests.

Changed (all additive):

* `backend/odometry.py`: new `OdometryConfig` keys `window_solver`, `window_gauge`, `rig_mode`, `loop_closure`,
  `loop`, `max_depth_baselines`, `anchor_pose_inflation`.
* `backend/window_ba.py`: `WindowBAResult.pose_covariances` (Schur-complement inverse at the solution). It matches
  GTSAM's `Marginals` to 4 significant digits; Monte Carlo mean NEES is 6.1 (ideal 6).
* `backend/keyframe_window.py`: solver/gauge selection, stored marginals, `newest_covariance` (both solvers) and the
  window consistency record.
* `backend/stereo_odometry.py`:
  * rig modes and the vertical-disparity monitor;
  * loop-closure integration (`vo_trajectory`, `loop_closed_trajectory()`, `num_loops`);
  * covariance export;
  * the depth gate, pose-uncertainty inflation of new birth/fused observations, and `ba_records`;
  * the rigidity monitor and alarm (`_rigidity_check`).
* `backend/lm.py`: `LMResult.covariance`, the inverse Gauss-Newton information of the whitened inlier residuals.
* `backend/pose.py`: `PoseEstimate.covariance`; `pnp.ransac: stereo` (P3P + MSAC on the stereo residual).
* `backend/stats.py`: new per-frame columns.
  * `vertical_disparity_px` and `vertical_disparity_mad_px`;
  * `extrinsic_dev_trans_m` and `extrinsic_dev_rot_deg`;
  * `loop_closed`;
  * the pose covariance, which goes to `covariances.npz`, not the CSV.
* `pipeline.py`:
  * new `summary.json` fields: `num_loops`, `errors_loop`, `consistency` (frame NEES), `ba_consistency` (window
    NEES), `estimated_path_length_m`, `loop_closure_error_m/_pct`, and the means of the new columns;
  * new outputs: `trajectory_loop.{tum,kitti}` and `covariances.npz`.
* `evaluation/trajectory_metrics.py`: RPE over 1 s, open-loop end-point error, path length, and per-pose ATE errors
  for paired tests.
* `evaluation/consistency.py`: also `window_nees`.
* `evaluation/kitti_metrics.py`: per-segment error list.
* `config.py` and `cli.py`: generic `--set section.key=value` overrides, re-parsed, so typos fail loudly; the
  `rig_perturbation` section.
* `pipeline.py` also writes `config.yaml` (the exact settings) into every run folder, and the rigidity fields
  (`median_vertical_offset_px`, `median_vertical_tilt_px`, `rigidity_alarm_fraction`, `first_rigidity_alarm_frame`).
* `datasets/kitti.py`: `calib_file` and `baseline_scale`.
* `configs/{kitti,euroc,synthetic}.yaml`: the new keys with their defaults.
* `pyproject.toml`: the `factorgraph` extra (`gtsam>=4.2`).

## 3. How to use

```bash
uv sync --extra factorgraph            # + --extra learned for DINOv2
K="uv run metricvision run configs/kitti.yaml --dataset-root ~/datasets/kitti --pipeline sparse --anchor fused --refine lm"

$K --run-name vo                                                     # report row 7
$K --window 5 --set odometry.window_solver=gtsam --run-name ba_gtsam  # row 8
$K --window 5 --set odometry.window_solver=gtsam --set odometry.window_gauge=prior --run-name ba_gtsam_prior
$K --window 5 --set odometry.window_solver=gtsam --set odometry.loop_closure=true --run-name loop_thumb   # row 9
$K --window 5 --set odometry.window_solver=gtsam --set odometry.loop_closure=true \
   --set odometry.loop.descriptor=dinov2 --set odometry.loop.min_similarity=0.7 --run-name loop_dinov2
$K --set odometry.rig_mode=independent --run-name rig_independent     # RQ1
$K --set odometry.rig_mode=averaged --run-name rig_averaged           # RQ1
$K --set odometry.lm_right_residuals=false --run-name vo_mono_lm      # RQ1 (rig residuals off)
$K --set dataset.baseline_scale=1.01 --run-name vo_b101               # calibration sensitivity
$K --set odometry.max_depth_baselines=40 --run-name vo_depth_gate     # RQ2 heuristic baseline
$K --set odometry.anchor_pose_inflation=true --run-name vo_inflation  # RQ2 consistent anchors
$K --set odometry.pnp.lm_pixel_sigma=0.5 --run-name vo_sigma05        # RQ2 one noise model
# RQ3: right camera yawed by 0.1 deg; rigid rig with the monitor, then the same with averaged cameras
R3="--set rig_perturbation.rotation_deg=[0,0.1,0] --set odometry.rigidity_monitor_interval=5 --set stereo_frontend.epipolar_tolerance_px=3"
$K $R3 --run-name rq3_rigid_yaw0.1
$K $R3 --set odometry.rig_mode=averaged --run-name rq3_averaged_yaw0.1
# a mount knocked at frame 2000: when does the alarm fire? (first_rigidity_alarm_frame in summary.json)
$K --set rig_perturbation.rotation_deg=[0.1,0,0] --set rig_perturbation.onset_frame=2000 --run-name rq3_onset

uv run python scripts/make_tables.py --results results --kitti-poses ~/datasets/kitti/poses   # -> results/tables/

uv run python scripts/compare_runs.py --a results/kitti_00/vo --b results/kitti_00/rig_averaged \
    --label-a rigid --label-b averaged --kitti-poses ~/datasets/kitti/poses --out results/stats/rq1.json
```

With loop closure, `trajectory.tum` is the causal output: it jumps once per accepted loop. `trajectory_loop.tum` is
the smoothed pose-graph trajectory, and the report's loop-closure rows correspond to it (`errors_loop` in
`summary.json`).

## 4. Experiments to run for the final submission

`KITTI_ROOT=... EUROC_ROOT=... SEQS="00 05 07" scripts/run_ablations.sh` runs the full matrix and writes paired
statistics to `results/stats/`.

1. **RQ1 (the core research question).** Compare rigid (`vo`) with three alternatives:
   * `vo_mono_lm`: rig residuals off;
   * `rig_independent`;
   * `rig_averaged`.

   Report ATE, t_rel, RPE over 1 s with 95 % CIs, and the mean implied-extrinsic deviation. The deviation shows
   how far independent cameras drift from a physically consistent rig.
2. **RQ2 (uncertainty).** Compare `vo` with three alternatives:
   * `vo_depth_gate` and `vo_no_cov_gate`: does covariance weighting beat the classic depth gate?
   * `vo_inflation`: accuracy, and `consistency.mean_nees`, which should move towards 6.
   * `vo_sigma05`: one noise model in the LM and the triangulation.

   With BA on, also report `ba_consistency.mean_nees`.
3. **RQ3 (fragility of rigidity, the strongest result in our earlier synthetic study).** For each right-camera rotation
   (pitch 0.05 / 0.1°, yaw 0.05 / 0.1 / 0.25°, roll 0.1°) compare rigid, independent and averaged: ATE, t_rel,
   NEES, and when and how often the alarm fires. Questions to answer: how much error the constraint adds once the
   extrinsic is wrong, which axis matters (yaw silently scales depth, pitch kills stereo matching), whether the
   alarm catches each case, and how quickly it catches a mid-run onset (`onset_frame`). On synthetic data a 0.3° yaw
   raised the rigid rig's ATE about 200x and its NEES from about 1 to about 400, while the alarm fired from frame 10.
4. **Calibration sensitivity.** Run `vo_b099`, `vo_b101` and `rig_averaged_b101`. A 1 % baseline error should
   show up as roughly 1 % scale error in the rigid rig; the comparison shows whether averaging hides or amplifies
   it. On the wheelchair rig, the vertical-disparity monitor tracks rectification drift online.
5. **Back end.**
   * `ba_numpy` vs `ba_gtsam`: the same factors, so they should be statistically indistinguishable. This is
     the solver validation.
   * `ba_gtsam_prior`: shows whether marginal priors beat a fixed oldest keyframe.
6. **Loop closure.** `loop_thumb` vs `loop_dinov2`: loop count, ATE of `trajectory_loop.tum`, and the causal vs
   smoothed comparison.
7. **Wheelchair loops (no ground truth).** Report `loop_closure_error_pct` of `vo`, `ba_gtsam` and `loop_thumb`
   for sequences that end where they started.
8. **External baselines.** Run ORB-SLAM3 stereo (VO-only or full) on the same sequences, convert the results with
   `evaluate_external.py`, then compare them with `compare_runs.py`.

## 5. Caveats

* These versions of GTSAM BA and loop closure are integrated with this branch: they keep the NumPy BA and the
  Depth Anything V2 priors. They are not the `f3a98c4` code that produced the report's rows 8–9. Re-run those rows
  with this branch, or merge `f3a98c4` if the exact numbers must be reproduced.
* All validation here is on synthetic data (exact rendering) and analytic unit problems:
  * GTSAM vs NumPy agree;
  * loop closure removes injected drift (13 cm to 3 cm);
  * stereo RANSAC rejects 30 % outliers;
  * the LM covariance gives NEES ≈ 6 under the true noise model.

  The loop thresholds (`min_similarity`, `min_inliers`, `min_frame_gap`) need a quick check on KITTI 00, where the
  report found 32 loops with thumbnails.
* The LM covariance treats the map as known, except for the triangulation covariance already folded into the
  whitening. Real-data NEES above 6 is therefore expected, so use it to compare settings rather than as an
  absolute verdict.
* With window BA on, the output pose of a keyframe is BA-refined, while the frame NEES covariance is from the
  per-frame LM. `ba_consistency` is the matching test for the bundle-adjusted poses. It is computed only with
  `window_gauge: fix`, because with the prior gauge the covariance is no longer relative to the oldest keyframe.
* `loop_closure_error` is meaningful only for sequences that return to their start.
* Rig perturbation simulates rotations exactly (a homography, independent of depth). A sideways or vertical shift of
  the right camera cannot be simulated by warping a real image, because it depends on depth; only the baseline
  error is simulated, through `baseline_scale`.
* The stereo matcher accepts pairs within `epipolar_tolerance_px` of the same row (1.5 px on KITTI). A pitch that
  moves rows further than that loses every stereo match, so tracking fails before the row monitor can measure
  anything. That is why the RQ3 sweep widens the tolerance to 3 px; report this behaviour as a failure mode.
* The alarm reacts after about half its window (`rigidity_alarm_window`, 30 frames). Yaw is visible only to the
  implied-extrinsic check, so enable `rigidity_monitor_interval` in rigid mode. It costs two extra monocular PnP
  solves per checked frame.
* The thresholds (0.5 px, 0.1°) are synthetic-data defaults. Check the clean KITTI / EuRoC / wheelchair runs for false
  alarms, especially the unsynchronised wheelchair rig (row tolerance 2 px), and adjust them before reporting.
* Publication stage, not needed for the course: online estimation of the extrinsic in the window BA once the alarm
  fires (rigidity-aware stereo odometry), and stereo-inertial odometry (IMU preintegration in the GTSAM window;
  EuRoC and the D455 have IMUs).
* Earlier optional upgrades that are deliberately **not** included (not validated on real data, and not needed by
  the research questions):
  * inverse-depth landmarks and the adaptive noise model;
  * re-alignment of tracks to their birth template, and KLT stereo matching;
  * SOFT / 3D–3D estimators;
  * COLMAP rig RANSAC and the Ceres cross-check;
  * the ChArUco and Kalibr tools (the team uses MC-Calib and its own self-calibration).
* `rig_mode` independent/averaged runs two extra monocular PnP+LM solves per frame, so it is slower. It is an
  ablation, not a deployment mode.

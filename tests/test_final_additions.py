"""Tests for the final-submission additions: GTSAM window BA, loop closure, rig modes, stereo RANSAC,
LM covariance / NEES, RPE over 1 s, paired statistics, ``--set`` overrides and the KITTI calibration override."""

from __future__ import annotations  # Postponed evaluation of type hints.

import importlib.util  # Optional-dependency check.
import sys  # Reuse helpers of other test modules.
from dataclasses import replace  # Config variants.
from pathlib import Path  # Temporary folders.

import cv2  # Images for the KITTI fixture.
import numpy as np  # Arrays.
import pytest  # Test framework.

sys.path.insert(0, str(Path(__file__).parent))  # Import sibling test helpers.

from test_pipeline import _config  # noqa: E402  # Small synthetic experiment.
from test_window_ba import CAMERA, K, _window  # noqa: E402  # KITTI-like window problem.

from metricvision.backend.lm import refine_pose_lm  # noqa: E402
from metricvision.backend.odometry import OdometryConfig  # noqa: E402
from metricvision.backend.pose import PnPConfig, PnPPoseEstimator  # noqa: E402
from metricvision.backend.window_ba import WindowBAConfig, windowed_ba  # noqa: E402
from metricvision.config import ExperimentConfig  # noqa: E402
from metricvision.core.geometry import invert_pose, make_pose, se3_exp  # noqa: E402
from metricvision.core.types import Trajectory  # noqa: E402
from metricvision.datasets.kitti import KittiOdometryDataset  # noqa: E402
from metricvision.datasets.synthetic import SyntheticPlaneDataset  # noqa: E402
from metricvision.evaluation.consistency import se3_log  # noqa: E402
from metricvision.evaluation.statistics import paired_comparison  # noqa: E402
from metricvision.evaluation.trajectory_metrics import rpe_over_time  # noqa: E402
from metricvision.pipeline import ExperimentRunner  # noqa: E402

needs_gtsam = pytest.mark.skipif(importlib.util.find_spec("gtsam") is None, reason="factorgraph extra (gtsam) not installed")


# ----------------------------------------------------------------------------- GTSAM window BA
@needs_gtsam
def test_gtsam_window_matches_numpy_solver() -> None:
    """Same factors, two solvers: poses and landmarks must agree to well below the noise level."""
    from metricvision.backend.gtsam_window import windowed_ba_gtsam

    problem, _, _ = _window(0)
    config = WindowBAConfig(max_iterations=30, pixel_sigma=0.5)
    ours = windowed_ba(problem, K, CAMERA.baseline, config)
    theirs = windowed_ba_gtsam(problem, K, CAMERA.baseline, config)
    for a, b in zip(ours.poses, theirs.result.poses, strict=True):
        assert np.linalg.norm(a[:3, 3] - b[:3, 3]) < 1e-4  # 0.1 mm.
    assert abs(ours.final_cost - theirs.result.final_cost) / ours.final_cost < 1e-3
    assert np.array_equal(ours.obs_inliers, theirs.result.obs_inliers)
    assert np.isfinite(theirs.marginals[1:]).all()  # Free keyframes have marginals.


@needs_gtsam
def test_gtsam_gauge_prior_runs_in_pipeline(tmp_path: Path) -> None:
    """GTSAM window with the marginal-covariance gauge must track the synthetic sequence like the NumPy window."""
    config = replace(
        _config("orb", tmp_path),
        pipeline="sparse",
        odometry=OdometryConfig(pnp=PnPConfig(refine="lm"), sparse_point_anchor="fused", window_size=5, window_solver="gtsam", window_gauge="prior"),
        run_name="gtsam_prior",
    )
    summary = ExperimentRunner(config).run(show_progress=False)
    assert summary.num_tracking_failures == 0
    assert summary.errors is not None and summary.errors.ate_rmse_m < 0.02


def test_prior_gauge_requires_gtsam() -> None:
    """The marginal prior only exists with GTSAM."""
    from metricvision.backend.keyframe_window import KeyframeWindow

    with pytest.raises(ValueError):
        KeyframeWindow(5, solver="numpy", gauge="prior")


# ----------------------------------------------------------------------------- loop closure
class _OutAndBack(SyntheticPlaneDataset):
    """Synthetic sequence that returns along its own path (revisits every view)."""

    def world_from_camera(self, index: int) -> np.ndarray:
        half = self._num_frames // 2
        return super().world_from_camera(index if index <= half else 2 * half - index)


@needs_gtsam
def test_loop_closure_removes_injected_drift() -> None:
    """A loop to the start must pull a drifting trajectory back towards the truth."""
    from metricvision.backend.loop_closure import LoopCloser, LoopClosureConfig
    from metricvision.frontend import STEREO_FRONTENDS
    from metricvision.frontend.stereo_klt import StereoTracks

    data = _OutAndBack(num_frames=60)
    frontend = STEREO_FRONTENDS.create("fast_orb_klt")
    closer = LoopCloser(data.camera, LoopClosureConfig(keyframe_interval=3, min_frame_gap=20, min_similarity=0.5, min_inliers=30))
    drift, vo, frames = np.eye(4), Trajectory(), []
    for i in range(len(data)):
        frame = data.load_frame(i)
        if i > 0:
            drift = drift @ se3_exp(np.array([0.002, 0.0, 0.001, 0.0, 0.0005, 0.0]))  # Systematic drift.
        pose = drift @ data.world_from_camera(i)
        tracks = frontend.detect(frame.left, frame.right, StereoTracks.empty())
        closer.process(i, frame.left, tracks.left, tracks.right, pose)
        vo.append(frame.timestamp, pose)
        frames.append(i)
    truth = data.world_from_camera(len(data) - 1)[:3, 3]
    smoothed = closer.smooth(vo, frames)
    assert len(closer.loops) >= 1
    assert np.linalg.norm(smoothed.poses[-1][:3, 3] - truth) < 0.4 * np.linalg.norm(vo.poses[-1][:3, 3] - truth)


@needs_gtsam
def test_loop_closure_pipeline_writes_loop_trajectory(tmp_path: Path) -> None:
    """With loop closure enabled (no revisit here) the run must be unchanged and write trajectory_loop.tum."""
    config = replace(
        _config("orb", tmp_path),
        pipeline="sparse",
        odometry=OdometryConfig(pnp=PnPConfig(refine="lm"), sparse_point_anchor="fused", loop_closure=True, loop={"min_frame_gap": 15}),
        run_name="loop",
    )
    runner = ExperimentRunner(config)
    summary = runner.run(show_progress=False)
    assert (runner.output_dir / "trajectory_loop.tum").exists()
    assert summary.errors is not None and summary.errors.ate_rmse_m < 0.02
    assert summary.errors_loop is not None and summary.errors_loop.ate_rmse_m < 0.02


# ----------------------------------------------------------------------------- rig modes and stereo RANSAC
@pytest.mark.parametrize("mode", ["independent", "averaged"])
def test_rig_modes_track_and_report_extrinsic_deviation(mode: str, tmp_path: Path) -> None:
    """Independent / averaged cameras must still track; the implied extrinsic must match the calibrated one."""
    config = replace(
        _config("orb", tmp_path),
        pipeline="sparse",
        odometry=OdometryConfig(pnp=PnPConfig(refine="lm"), sparse_point_anchor="fused", rig_mode=mode),
        run_name=mode,
    )
    summary = ExperimentRunner(config).run(show_progress=False)
    assert summary.num_tracking_failures == 0
    assert summary.errors is not None and summary.errors.ate_rmse_m < 0.02
    assert summary.mean_extrinsic_dev_trans_m < 0.01  # Perfect rig: < 1 cm.
    assert summary.mean_vertical_disparity_px < 0.5  # Rectified synthetic pair.


def test_stereo_ransac_rejects_outliers() -> None:
    """P3P + stereo MSAC must recover the pose with 30% gross outliers."""
    rng = np.random.default_rng(1)
    points = np.column_stack([rng.uniform(-8, 8, 300), rng.uniform(-2, 2, 300), rng.uniform(5, 40, 300)])
    truth = make_pose(cv2.Rodrigues(np.array([0.01, 0.03, -0.02]))[0], np.array([0.2, -0.05, 0.8]))
    p = points @ truth[:3, :3].T + truth[:3, 3]
    left = np.column_stack([K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2], K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]]) + rng.normal(0, 0.3, (300, 2))
    right = left.copy()
    right[:, 0] -= K[0, 0] * CAMERA.baseline / p[:, 2]
    bad = rng.random(300) < 0.3
    left[bad] += rng.uniform(-60, 60, (bad.sum(), 2))
    estimator = PnPPoseEstimator(PnPConfig(refine="lm", ransac="stereo"))
    estimate = estimator.estimate(points, left, K, None, points_2d_right=right, baseline=CAMERA.baseline)
    assert estimate.success
    assert np.linalg.norm(estimate.camera_from_reference[:3, 3] - truth[:3, 3]) < 0.02
    assert estimate.inlier_mask[bad].mean() < 0.05


# ----------------------------------------------------------------------------- consistency, RPE, statistics
def test_se3_log_inverts_exp() -> None:
    """log(exp(xi)) == xi."""
    xi = np.array([0.3, -0.2, 1.1, 0.4, -0.7, 0.2])
    assert np.allclose(se3_log(se3_exp(xi)), xi, atol=1e-9)


def test_lm_covariance_is_consistent() -> None:
    """With the true noise model, the LM covariance must give a mean NEES close to 6."""
    rng = np.random.default_rng(3)
    sigma, values = 0.7, []
    truth = make_pose(cv2.Rodrigues(np.array([0.02, -0.01, 0.03]))[0], np.array([0.1, 0.05, 0.6]))
    for _ in range(200):
        points = np.column_stack([rng.uniform(-6, 6, 150), rng.uniform(-2, 2, 150), rng.uniform(4, 30, 150)])
        p = points @ truth[:3, :3].T + truth[:3, 3]
        left = np.column_stack([K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2], K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]]) + rng.normal(0, sigma, (150, 2))
        right = np.column_stack([K[0, 0] * (p[:, 0] - CAMERA.baseline) / p[:, 2] + K[0, 2] + rng.normal(0, sigma, 150), left[:, 1]])
        from metricvision.backend.lm import LMConfig

        result = refine_pose_lm(truth, points, left, K, right, CAMERA.baseline, None, LMConfig(pixel_sigma=sigma, huber_delta=100.0))
        delta = se3_log(result.camera_from_reference @ invert_pose(truth))
        values.append(float(delta @ np.linalg.solve(result.covariance, delta)))
    assert 5.0 < np.mean(values) < 7.0


def test_rpe_over_time_is_zero_for_perfect_estimate() -> None:
    """A perfect estimate has zero 1 s RPE."""
    data = SyntheticPlaneDataset(num_frames=50)
    truth = data.ground_truth()
    t_rmse, r_rmse, errors = rpe_over_time(truth, truth, 1.0)
    assert t_rmse < 1e-9 and r_rmse < 1e-6 and errors.size == 50 - 20


def test_paired_comparison_detects_real_differences_only() -> None:
    """Same errors -> not significant; a clear improvement -> significant with a CI below zero."""
    rng = np.random.default_rng(0)
    a = np.abs(np.cumsum(rng.normal(0, 0.1, 400))) + 1.0  # Autocorrelated errors.
    same = paired_comparison(a, a + rng.normal(0, 1e-3, a.size))
    better = paired_comparison(a, 0.7 * a)
    assert not same.significant
    assert better.significant and better.ci_high < 0 and better.rmse_ratio_ci_high < 0.75


# ----------------------------------------------------------------------------- configuration
def test_set_overrides_reach_nested_keys() -> None:
    """--set must reach odometry, nested pnp/loop sections and component params; unknown keys must fail."""
    base = ExperimentConfig.from_yaml(Path(__file__).parents[1] / "configs" / "synthetic.yaml")
    config = base.with_settings(
        ["odometry.window_solver=gtsam", "odometry.pnp.ransac=stereo", "odometry.loop.descriptor=dinov2", "dataset.num_frames=7", "pipeline=sparse"]
    )
    assert config.odometry.window_solver == "gtsam"
    assert config.odometry.pnp.ransac == "stereo"
    assert config.odometry.loop["descriptor"] == "dinov2"
    assert config.dataset.params["num_frames"] == 7 and config.pipeline == "sparse"
    assert base.with_settings([]) is base
    with pytest.raises(TypeError):
        base.with_settings(["odometry.no_such_key=1"])


def test_kitti_baseline_scale_and_calib_override(tmp_path: Path) -> None:
    """``baseline_scale`` scales the baseline; ``calib_file`` replaces calib.txt."""
    sequence_dir = tmp_path / "sequences" / "00"
    for camera in ("image_0", "image_1"):
        (sequence_dir / camera).mkdir(parents=True)
        cv2.imwrite(str(sequence_dir / camera / "000000.png"), np.zeros((376, 1241), dtype=np.uint8))
    p0 = "7.188560e+02 0 6.071928e+02 0 0 7.188560e+02 1.852157e+02 0 0 0 1 0"
    p1 = "7.188560e+02 0 6.071928e+02 -3.861448e+02 0 7.188560e+02 1.852157e+02 0 0 0 1 0"
    (sequence_dir / "calib.txt").write_text(f"P0: {p0}\nP1: {p1}\n")
    (sequence_dir / "times.txt").write_text("0.0\n")
    other = tmp_path / "calib_perturbed.txt"
    other.write_text(f"P0: {p0}\nP1: {p1.replace('-3.861448e+02', '-3.900000e+02')}\n")
    assert abs(KittiOdometryDataset(tmp_path, 0, baseline_scale=1.01).camera.baseline - 1.01 * 0.53716) < 1e-4
    assert abs(KittiOdometryDataset(tmp_path, 0, calib_file=other).camera.baseline - 390.0 / 718.856) < 1e-6


# ----------------------------------------------------------------------------- depth gate, pose inflation, BA consistency
def test_window_covariance_is_consistent() -> None:
    """The Schur-inverse covariance of the newest keyframe must give a mean NEES close to 6 (Monte Carlo)."""
    values = []
    for seed in range(40):
        problem, true_poses, _ = _window(seed, n_points=200)
        result = windowed_ba(problem, K, CAMERA.baseline, WindowBAConfig(max_iterations=20, pixel_sigma=0.5))
        delta = se3_log(result.poses[-1] @ invert_pose(true_poses[-1]))
        values.append(float(delta @ np.linalg.solve(result.pose_covariances[-1], delta)))
    assert 4.5 < np.mean(values) < 7.5
    assert np.isnan(result.pose_covariances[0]).all()  # Fixed gauge pose.


@needs_gtsam
def test_numpy_window_covariance_matches_gtsam_marginals() -> None:
    """Our Schur inverse and GTSAM's Marginals must agree (after the [rot, trans] -> [trans, rot] block swap)."""
    from metricvision.backend.gtsam_window import windowed_ba_gtsam

    problem, _, _ = _window(0)
    config = WindowBAConfig(max_iterations=30, pixel_sigma=0.5)
    ours = windowed_ba(problem, K, CAMERA.baseline, config)
    theirs = windowed_ba_gtsam(problem, K, CAMERA.baseline, config)
    order = [3, 4, 5, 0, 1, 2]
    for k in (1, 4):
        assert np.allclose(np.sqrt(np.diag(ours.pose_covariances[k])), np.sqrt(np.diag(theirs.marginals[k][np.ix_(order, order)])), rtol=1e-3)


def test_bundle_adjusted_consistency_and_ground_truth_free_metrics(tmp_path: Path) -> None:
    """With window BA the summary must carry the window NEES, the open-loop end-point error and the closure error."""
    config = replace(
        _config("orb", tmp_path),
        pipeline="sparse",
        odometry=OdometryConfig(pnp=PnPConfig(refine="lm"), sparse_point_anchor="fused", window_size=5),
        run_name="ba_nees",
    )
    summary = ExperimentRunner(config).run(show_progress=False)
    assert summary.ba_consistency is not None and summary.ba_consistency["num_frames"] >= 3
    assert summary.errors is not None and summary.errors.final_position_error_m < 0.01
    assert summary.estimated_path_length_m > 0.5 and np.isfinite(summary.loop_closure_error_pct)


def test_depth_gate_limits_points_and_keeps_accuracy(tmp_path: Path) -> None:
    """A generous gate leaves the result unchanged; a gate in front of the scene removes every point."""

    def run(gate: float, name: str):  # noqa: ANN202
        config = replace(
            _config("orb", tmp_path),
            pipeline="sparse",
            odometry=OdometryConfig(pnp=PnPConfig(refine="lm"), sparse_point_anchor="fused", max_depth_baselines=gate),
            run_name=name,
        )
        return ExperimentRunner(config).run(show_progress=False)

    generous, blocking = run(100.0, "gate100"), run(10.0, "gate10")  # Plane at 4 m, baseline 0.12 m: 12 m vs 1.2 m.
    assert generous.num_tracking_failures == 0 and generous.errors is not None and generous.errors.ate_rmse_m < 0.02
    assert blocking.mean_matches_with_depth == 0 and blocking.num_tracking_failures == len(range(1, 30))


def test_pose_inflation_adds_pose_uncertainty() -> None:
    """With inflation, a new observation's covariance grows by R J Sigma_T J^T R^T (and stays PSD)."""
    from metricvision.backend.stereo_odometry import SparseStereoOdometry
    from metricvision.frontend import STEREO_FRONTENDS
    from metricvision.frontend.stereo_klt import StereoTracks

    data = SyntheticPlaneDataset(num_frames=2)
    frame = data.load_frame(0)
    tracks = STEREO_FRONTENDS.create("fast_orb_klt").detect(frame.left, frame.right, StereoTracks.empty())
    plain = SparseStereoOdometry(data.camera, STEREO_FRONTENDS.create("fast_orb_klt"), OdometryConfig(sparse_point_anchor="fused"))
    inflated = SparseStereoOdometry(
        data.camera, STEREO_FRONTENDS.create("fast_orb_klt"), OdometryConfig(sparse_point_anchor="fused", anchor_pose_inflation=True)
    )
    inflated._pose_cov = np.diag([1e-4] * 3 + [1e-6] * 3)  # 1 cm, ~0.06 deg.
    pose = make_pose(np.eye(3), np.array([0.3, 0.0, 1.0]))
    _, c0 = plain._to_world(tracks, pose)
    _, c1 = inflated._to_world(tracks, pose)
    extra = c1 - c0
    ok = np.isfinite(extra).all(axis=(1, 2))
    assert ok.any()
    assert np.all(np.linalg.eigvalsh(extra[ok]) > -1e-12)  # PSD.
    assert np.all(np.trace(extra[ok], axis1=1, axis2=2) >= 3e-4 - 1e-9)  # At least the translation part.

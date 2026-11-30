"""Sliding-window rigid-rig bundle adjustment solved with GTSAM (``odometry.window_solver: gtsam``).

Solves exactly the same ``WindowBAProblem`` as the NumPy solver in ``window_ba.py``:

* stereo factors: ``GenericStereoFactor3D`` measures ``StereoPoint2(u_l, u_r, v)``, i.e. the same 3-D rigid-rig
  residual (u_l, v_l, u_r) with one row coordinate, so the model is identical to the per-frame LM;
* monocular depth priors: a 1-D ``CustomFactor`` r = (z(T_k P_j) - d*) / sigma* (same residual as ``window_ba``);
* every factor uses a Huber noise model with the same threshold;
* gauge: the fixed keyframes are held constant (``NonlinearEqualityPose3``), or, with ``gauge_prior``, the oldest
  keyframe is tied to its previous marginal covariance by a ``PriorFactorPose3`` (approximate marginalisation of
  the keyframes that left the window instead of treating the oldest pose as perfect).

After the solve, ``gtsam.Marginals`` gives every keyframe's pose covariance (returned for the next window's prior).
GTSAM is optional: ``uv sync --extra factorgraph`` (or ``pip install gtsam``).
"""

from __future__ import annotations  # Postponed evaluation of type hints.

from dataclasses import dataclass  # Result container.

import numpy as np  # Arrays.

from metricvision.backend.window_ba import WindowBAConfig, WindowBAProblem, WindowBAResult, _linearise  # Shared problem and residuals.
from metricvision.core.geometry import invert_pose  # Rigid inverse.
from metricvision.core.types import FloatArray  # Shared types.


def require_gtsam():  # noqa: ANN201
    """Import GTSAM or explain how to install it.

    Returns:
        The gtsam module.

    Raises:
        ImportError: If GTSAM is not installed.
    """
    try:
        import gtsam  # noqa: PLC0415  # Optional dependency.
    except ImportError as error:  # pragma: no cover - environment dependent.
        raise ImportError("GTSAM is needed here: `uv sync --extra factorgraph` (or `pip install gtsam`)") from error
    return gtsam


@dataclass(frozen=True)
class GtsamWindowResult:
    """GTSAM solve plus marginals.

    Attributes:
        result: Same fields as the NumPy solver (poses, points, costs, iterations, inlier flags).
        marginals: (K, 6, 6) GTSAM marginal covariance of every keyframe pose (T_world,cam tangent, order
            [rotation, translation]); NaN where it could not be computed.
    """

    result: WindowBAResult  # Shared result type.
    marginals: FloatArray  # Pose covariances.


def windowed_ba_gtsam(
    problem: WindowBAProblem,
    camera_matrix: FloatArray,
    baseline: float,
    config: WindowBAConfig | None = None,
    gauge_prior: FloatArray | None = None,
) -> GtsamWindowResult:
    """Solve one window with GTSAM Levenberg-Marquardt.

    Args:
        problem: Keyframes, landmarks, stereo observations and depth priors.
        camera_matrix: 3x3 rectified intrinsics.
        baseline: Stereo baseline in metres.
        config: BA settings (iterations, pixel sigma, Huber threshold, chi^2 test).
        gauge_prior: Optional 6x6 GTSAM marginal of the oldest keyframe: a prior replaces its equality constraint.

    Returns:
        Optimised poses and landmarks (T_cam,world, world points) and the keyframe marginals.
    """
    gtsam = require_gtsam()
    config = config or WindowBAConfig()
    k = camera_matrix
    calibration = gtsam.Cal3_S2Stereo(float(k[0, 0]), float(k[1, 1]), 0.0, float(k[0, 2]), float(k[1, 2]), float(baseline))
    huber = gtsam.noiseModel.mEstimator.Huber.Create(config.huber_delta)
    stereo_noise = gtsam.noiseModel.Robust.Create(huber, gtsam.noiseModel.Isotropic.Sigma(3, config.pixel_sigma))
    x = [gtsam.symbol("x", i) for i in range(len(problem.poses))]
    p = [gtsam.symbol("p", i) for i in range(len(problem.points))]
    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for kf, j, (u_l, v_l, u_r) in zip(problem.obs_keyframe.tolist(), problem.obs_point.tolist(), problem.obs_pixels, strict=True):
        graph.add(gtsam.GenericStereoFactor3D(gtsam.StereoPoint2(float(u_l), float(u_r), float(v_l)), stereo_noise, x[kf], p[j], calibration))

    def depth_error(depth: float):  # noqa: ANN202
        """1-D depth-prior residual z(T_k P_j) - d* (sigma applied by the noise model)."""

        def error(this, values, jacobians):  # noqa: ANN001, ANN202
            pose = values.atPose3(this.keys()[0])
            point = values.atPoint3(this.keys()[1])
            h_pose, h_point = np.zeros((3, 6), order="F"), np.zeros((3, 3), order="F")
            local = pose.transformTo(point, h_pose, h_point)  # Point in the camera, with Jacobians.
            if jacobians is not None:
                jacobians[0] = h_pose[2:3, :]
                jacobians[1] = h_point[2:3, :]
            return np.array([local[2] - depth])

        return error

    for kf, j, depth, sigma in zip(
        problem.prior_keyframe.tolist(), problem.prior_point.tolist(), problem.prior_depth.tolist(), problem.prior_sigma.tolist(), strict=True
    ):
        noise = gtsam.noiseModel.Robust.Create(huber, gtsam.noiseModel.Isotropic.Sigma(1, float(sigma)))
        graph.add(gtsam.CustomFactor(noise, [x[kf], p[j]], depth_error(float(depth))))
    for i, pose in enumerate(problem.poses):
        values.insert(x[i], gtsam.Pose3(invert_pose(pose)))  # GTSAM poses are T_world,cam.
    for j, point in enumerate(problem.points):
        values.insert(p[j], gtsam.Point3(*point))
    for i in np.flatnonzero(problem.fixed).tolist():  # Gauge.
        pose = gtsam.Pose3(invert_pose(problem.poses[i]))
        if i == 0 and gauge_prior is not None and np.isfinite(gauge_prior).all():
            graph.add(gtsam.PriorFactorPose3(x[i], pose, gtsam.noiseModel.Gaussian.Covariance(gauge_prior + 1e-12 * np.eye(6))))
        else:
            graph.add(gtsam.NonlinearEqualityPose3(x[i], pose))
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(config.max_iterations)
    params.setlambdaInitial(config.initial_lambda)
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, values, params)
    initial_cost = float(graph.error(values))
    try:
        solution = optimizer.optimize()
    except RuntimeError:  # Indeterminant system: keep the input.
        solution = values
    poses = np.array([invert_pose(solution.atPose3(x[i]).matrix()) for i in range(len(problem.poses))])
    points = np.array([np.asarray(solution.atPoint3(p[j])) for j in range(len(problem.points))]).reshape(-1, 3)
    marginals = np.full((len(problem.poses), 6, 6), np.nan)
    try:
        marginal = gtsam.Marginals(graph, solution)
        for i in range(len(problem.poses)):
            marginals[i] = marginal.marginalCovariance(x[i])
    except RuntimeError:
        pass
    _, _, chi2 = _linearise(problem, poses, points, camera_matrix, baseline, config)  # Same inlier test as the NumPy solver.
    result = WindowBAResult(poses, points, initial_cost, float(graph.error(solution)), int(optimizer.iterations()), chi2 < config.inlier_chi2)
    return GtsamWindowResult(result, marginals)

"""Estimator consistency: normalised estimation error squared (NEES) of the frame-to-frame pose.

For frame k the LM reports a 6x6 covariance Sigma_k of T_k = T_cam_k,world (left perturbation, [rho, phi]).
Holding the previous estimate fixed, the true current pose is T_rel_true * T_{k-1}, so the error is
delta_k = log(T_rel_est * T_rel_true^-1) and NEES_k = delta_k^T Sigma_k^-1 delta_k.
A consistent estimator gives mean NEES = 6 (chi^2 with 6 dof); much larger means overconfident covariances.
The LM covariance treats the map as known (up to the propagated point covariance), so it is a lower bound and
the NEES is mainly useful to compare configurations (e.g. pixel noise settings, covariance weighting on/off).
"""

from __future__ import annotations  # Postponed evaluation of type hints.

from dataclasses import asdict, dataclass  # Result container.

import numpy as np  # Arrays.
from scipy.stats import chi2  # Bounds.

from metricvision.core.geometry import invert_pose  # Rigid inverse.
from metricvision.core.types import FloatArray, Trajectory  # Shared types.


def se3_log(pose: FloatArray) -> FloatArray:
    """Logarithm of a rigid transform, translation first (inverse of ``core.geometry.se3_exp``).

    Args:
        pose: 4x4 rigid transform.

    Returns:
        6-vector (rho, phi).
    """
    rotation, translation = pose[:3, :3], pose[:3, 3]
    cos = np.clip(0.5 * (np.trace(rotation) - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos))
    if theta < 1e-8:
        phi = 0.5 * np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    else:
        phi = (
            theta
            / (2.0 * np.sin(theta))
            * np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
        )
    hat = np.array([[0, -phi[2], phi[1]], [phi[2], 0, -phi[0]], [-phi[1], phi[0], 0]])
    if theta < 1e-8:
        v_inv = np.eye(3) - 0.5 * hat
    else:
        v_inv = np.eye(3) - 0.5 * hat + (1.0 / theta**2) * (1.0 - theta * np.sin(theta) / (2.0 * (1.0 - np.cos(theta)))) * hat @ hat
    return np.concatenate([v_inv @ translation, phi])


@dataclass(frozen=True)
class ConsistencyStats:
    """NEES summary.

    Attributes:
        mean_nees: Mean NEES (6 for a consistent estimator).
        median_nees: Median NEES (chi^2_6 median is 5.35).
        fraction_in_95: Fraction of frames inside the two-sided 95% chi^2_6 interval (0.95 when consistent).
        num_frames: Frames with a covariance and ground truth.
    """

    mean_nees: float
    median_nees: float
    fraction_in_95: float
    num_frames: int

    def to_dict(self) -> dict[str, float | int]:
        """Plain dictionary.

        Returns:
            Field name -> value mapping.
        """
        return asdict(self)


def frame_to_frame_nees(
    estimate: Trajectory, reference: Trajectory, covariances: dict[float, FloatArray], max_time_diff_s: float = 0.01
) -> tuple[ConsistencyStats, FloatArray]:
    """NEES of every frame-to-frame step that has a covariance.

    Args:
        estimate: Estimated camera trajectory (T_world,cam per frame; same camera frame as the reference).
        reference: Ground-truth camera trajectory.
        covariances: Timestamp -> 6x6 covariance of the estimate at that frame.
        max_time_diff_s: Timestamp association tolerance.

    Returns:
        The summary and the per-frame NEES values.
    """
    ref_t = np.asarray(reference.timestamps)
    values = []
    for k in range(1, len(estimate)):
        t = estimate.timestamps[k]
        cov = covariances.get(t)
        if cov is None:
            continue
        i, j = (int(np.argmin(np.abs(ref_t - x))) for x in (estimate.timestamps[k - 1], t))
        if abs(ref_t[i] - estimate.timestamps[k - 1]) > max_time_diff_s or abs(ref_t[j] - t) > max_time_diff_s or i == j:
            continue
        rel_true = invert_pose(reference.poses[j]) @ reference.poses[i]  # T_cam_k,cam_k-1 (true).
        rel_est = invert_pose(estimate.poses[k]) @ estimate.poses[k - 1]
        delta = se3_log(rel_est @ invert_pose(rel_true))
        try:
            values.append(float(delta @ np.linalg.solve(cov, delta)))
        except np.linalg.LinAlgError:
            continue
    nees = np.asarray(values)
    if nees.size == 0:
        return ConsistencyStats(float("nan"), float("nan"), float("nan"), 0), nees
    lo, hi = chi2.ppf(0.025, 6), chi2.ppf(0.975, 6)
    return ConsistencyStats(float(nees.mean()), float(np.median(nees)), float(((nees > lo) & (nees < hi)).mean()), int(nees.size)), nees


def window_nees(
    records: list[tuple[float, float, FloatArray, FloatArray, FloatArray]], reference: Trajectory, max_time_diff_s: float = 0.01
) -> tuple[ConsistencyStats, FloatArray]:
    """NEES of every bundle-adjusted window: the newest keyframe's motion relative to the fixed oldest keyframe.

    With the oldest keyframe as the gauge, the marginal covariance of the newest pose (Schur inverse or GTSAM
    ``Marginals``) is the covariance of T_new,old, so the frame-to-frame test applies over the whole window and
    checks the uncertainty of the bundle-adjusted solution (landmark uncertainty included, unlike the per-frame LM).

    Args:
        records: (oldest t, newest t, T_cam,world oldest, T_cam,world newest, 6x6 covariance) per window.
        reference: Ground-truth camera trajectory (T_world,cam).
        max_time_diff_s: Timestamp association tolerance.

    Returns:
        The summary and the per-window NEES values.
    """
    ref_t = np.asarray(reference.timestamps)
    values = []
    for t_old, t_new, cw_old, cw_new, cov in records:
        i, j = int(np.argmin(np.abs(ref_t - t_old))), int(np.argmin(np.abs(ref_t - t_new)))
        if abs(ref_t[i] - t_old) > max_time_diff_s or abs(ref_t[j] - t_new) > max_time_diff_s or i == j or not np.isfinite(cov).all():
            continue
        rel_true = invert_pose(reference.poses[j]) @ reference.poses[i]  # T_new,old (true).
        delta = se3_log(cw_new @ invert_pose(cw_old) @ invert_pose(rel_true))
        try:
            values.append(float(delta @ np.linalg.solve(cov, delta)))
        except np.linalg.LinAlgError:
            continue
    nees = np.asarray(values)
    if nees.size == 0:
        return ConsistencyStats(float("nan"), float("nan"), float("nan"), 0), nees
    lo, hi = chi2.ppf(0.025, 6), chi2.ppf(0.975, 6)
    return ConsistencyStats(float(nees.mean()), float(np.median(nees)), float(((nees > lo) & (nees < hi)).mean()), int(nees.size)), nees

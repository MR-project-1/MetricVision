from __future__ import annotations  # Postponed evaluation of type hints.

from dataclasses import dataclass  # Config and result containers.

import cv2  # solvePnPRansac and Levenberg-Marquardt refinement.
import numpy as np  # Array handling.

from metricvision.backend.lm import LMConfig, refine_pose_lm  # Rigid-rig Levenberg-Marquardt with analytic Jacobians.
from metricvision.core.geometry import pose_from_rvec_tvec, rvec_tvec_from_pose  # OpenCV pose conversions.
from metricvision.core.types import BoolArray, FloatArray  # Shared types.


@dataclass(frozen=True)
class PnPConfig:
    """Settings for robust PnP. Keep identical across extractors so only the front end varies.

    Attributes:
        reprojection_error_px: RANSAC inlier threshold on reprojection error, in pixels.
        iterations: Maximum RANSAC iterations.
        confidence: RANSAC confidence level.
        min_inliers: Fewer inliers than this counts as a tracking failure.
        refine: Inlier refinement: ``"none"``, ``"opencv"`` (cv2.solvePnPRefineLM, left image only) or
            ``"lm"`` (our covariance-weighted rigid-rig LM, using the right image too when available).
            Booleans are accepted for backward compatibility (True = "opencv").
        lm_iterations: Maximum LM iterations for ``refine="lm"``.
        lm_pixel_sigma: Observation noise (pixels) assumed by the LM weighting.
        lm_huber_delta: Huber threshold of the LM, in standard deviations.
        ransac: ``opencv`` (cv2.solvePnPRansac on the left image) or ``stereo`` (P3P minimal solver, hypotheses
            scored by MSAC on the full stereo residual (u_l, v_l, u_r) when right observations are given, so a
            hypothesis must also explain the disparity; falls back to opencv without right observations).
    """

    reprojection_error_px: float = 2.0  # Inlier threshold.
    iterations: int = 200  # RANSAC budget.
    confidence: float = 0.999  # RANSAC confidence.
    min_inliers: int = 15  # Failure threshold.
    refine: bool | str = "opencv"  # Refinement method.
    lm_iterations: int = 20  # LM budget.
    lm_pixel_sigma: float = 1.0  # LM pixel noise.
    lm_huber_delta: float = 2.0  # LM robust threshold.
    ransac: str = "opencv"  # opencv | stereo.

    @property
    def refine_method(self) -> str:
        """Return the refinement method as a string.

        Returns:
            One of ``"none"``, ``"opencv"`` or ``"lm"``.

        Raises:
            ValueError: If the configured value is unknown.
        """
        if isinstance(self.refine, bool):  # Legacy on/off flag.
            return "opencv" if self.refine else "none"  # True meant OpenCV's LM.
        if self.refine not in ("none", "opencv", "lm"):  # Typo guard.
            raise ValueError(f"Unknown pnp.refine '{self.refine}'; use none, opencv or lm")  # Clear error.
        return self.refine  # Already a valid name.


@dataclass(frozen=True)
class PoseEstimate:
    """Result of one PnP solve.

    Attributes:
        success: Whether a pose with enough inliers was found.
        camera_from_reference: T_cam_ref, mapping reference-frame points into the current camera.
        inlier_mask: Boolean mask over the input correspondences.
        num_inliers: Number of RANSAC inliers.
        refined_inlier_mask: Inliers of the LM chi^2 test at the refined pose (only with ``refine="lm"``).
        covariance: 6x6 covariance of T_cam,ref from the LM (left perturbation, [rho, phi]); None otherwise.
    """

    success: bool  # Outcome flag.
    camera_from_reference: FloatArray  # Estimated relative pose (identity on failure).
    inlier_mask: BoolArray  # Per-correspondence inlier flags.
    num_inliers: int  # Inlier count.
    refined_inlier_mask: BoolArray | None = None  # Post-LM inliers, if LM ran.
    covariance: FloatArray | None = None  # LM pose covariance, if LM ran.

    @classmethod
    def failure(cls, num_points: int) -> PoseEstimate:
        """Create a failed estimate.

        Args:
            num_points: Number of input correspondences, to size the mask.

        Returns:
            An estimate with success=False and no inliers.
        """
        return cls(False, np.eye(4, dtype=np.float64), np.zeros(num_points, dtype=bool), 0)  # Neutral values.


class PnPPoseEstimator:
    """Estimates camera pose from 3D points (reference frame) and their 2D projections (current frame)."""

    def __init__(self, config: PnPConfig | None = None) -> None:
        """Store the configuration.

        Args:
            config: PnP settings; defaults are used when omitted.
        """
        self._config = config or PnPConfig()  # Fall back to defaults.

    def estimate(
        self,
        points_3d: FloatArray,
        points_2d: FloatArray,
        camera_matrix: FloatArray,
        initial_guess: FloatArray | None = None,
        points_2d_right: FloatArray | None = None,
        baseline: float = 0.0,
        covariances: FloatArray | None = None,
    ) -> PoseEstimate:
        """Solve PnP robustly, then optionally refine on inliers.

        Args:
            points_3d: (N, 3) points in the reference camera frame.
            points_2d: (N, 2) observations of those points in the current image.
            camera_matrix: 3x3 intrinsic matrix (images are rectified, so no distortion).
            initial_guess: Optional T_cam_ref prior (e.g. from a constant-velocity model).
            points_2d_right: Optional (N, 2) observations in the current right image (rigid-rig LM only).
            baseline: Stereo baseline in metres (needed with ``points_2d_right``).
            covariances: Optional (N, 3, 3) covariances of ``points_3d`` used to weight the LM.

        Returns:
            The pose estimate with its inlier mask.
        """
        num_points = int(points_3d.shape[0])
        if num_points < max(self._config.min_inliers, 6):
            return PoseEstimate.failure(num_points)
        object_points = np.ascontiguousarray(points_3d, dtype=np.float64)  # OpenCV wants contiguous float64.
        image_points = np.ascontiguousarray(points_2d, dtype=np.float64)  # Same for 2D points.
        use_guess = initial_guess is not None
        rvec0, tvec0 = rvec_tvec_from_pose(initial_guess) if initial_guess is not None else (np.zeros((3, 1)), np.zeros((3, 1)))  # Prior or zeros.
        if self._config.ransac not in ("opencv", "stereo"):
            raise ValueError(f"pnp.ransac must be opencv or stereo, got {self._config.ransac}")
        if self._config.ransac == "stereo" and points_2d_right is not None:  # Stereo-residual MSAC.
            ok, rvec, tvec, inliers = self._stereo_ransac(object_points, image_points, np.asarray(points_2d_right, np.float64), camera_matrix, baseline)
        else:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(  # Robust PnP.
                object_points,  # 3D points in the reference frame.
                image_points,  # 2D points in the current image.
                camera_matrix,  # Intrinsics.
                None,  # No distortion: images are rectified.
                rvec=rvec0.copy(),  # Initial rotation (used only if use_guess).
                tvec=tvec0.copy(),  # Initial translation (used only if use_guess).
                useExtrinsicGuess=use_guess,  # Seed the iterative solver with the prior.
                iterationsCount=self._config.iterations,  # RANSAC budget.
                reprojectionError=self._config.reprojection_error_px,  # Inlier threshold.
                confidence=self._config.confidence,  # RANSAC confidence.
                flags=cv2.SOLVEPNP_ITERATIVE,  # Levenberg-Marquardt based solver.
            )
        if not ok or inliers is None or len(inliers) < self._config.min_inliers:  # Solver failed or support too weak.
            return PoseEstimate.failure(num_points)  # Report failure.
        inlier_index = inliers.reshape(-1)  # OpenCV returns an (K, 1) index array.
        method = self._config.refine_method  # Which refinement to run.
        if method == "opencv":  # Polish the RANSAC pose using all inliers.
            rvec, tvec = cv2.solvePnPRefineLM(
                object_points[inlier_index], image_points[inlier_index], camera_matrix, None, rvec, tvec
            )  # Minimise reprojection error.
        mask = np.zeros(num_points, dtype=bool)  # Per-correspondence inlier flags.
        mask[inlier_index] = True  # Mark inliers.
        pose = pose_from_rvec_tvec(np.asarray(rvec, dtype=np.float64), np.asarray(tvec, dtype=np.float64))  # 4x4 T_cam_ref.
        refined_mask = None  # Only set by the LM path.
        covariance = None  # Only set by the LM path.
        if method == "lm":  # Covariance-weighted rigid-rig LM on the RANSAC inliers.
            lm_config = LMConfig(  # Settings from the PnP config.
                max_iterations=self._config.lm_iterations,
                pixel_sigma=self._config.lm_pixel_sigma,
                huber_delta=self._config.lm_huber_delta,
            )
            result = refine_pose_lm(  # Analytic-Jacobian LM.
                pose,
                object_points[inlier_index],
                image_points[inlier_index],
                camera_matrix,
                observations_right=None if points_2d_right is None else np.asarray(points_2d_right, dtype=np.float64)[inlier_index],
                baseline=baseline,
                covariances=None if covariances is None else covariances[inlier_index],
                config=lm_config,
            )
            pose = result.camera_from_reference  # Refined T_cam_ref.
            covariance = result.covariance  # Pose uncertainty.
            refined_mask = np.zeros(num_points, dtype=bool)  # Map LM inliers back to all correspondences.
            refined_mask[inlier_index[result.inlier_mask]] = True  # RANSAC inlier and chi^2 inlier.
        return PoseEstimate(True, pose, mask, int(inlier_index.size), refined_mask, covariance)  # Successful estimate.

    def _stereo_ransac(
        self, points_3d: FloatArray, left: FloatArray, right: FloatArray, camera_matrix: FloatArray, baseline: float
    ) -> tuple[bool, FloatArray, FloatArray, np.ndarray | None]:
        """P3P hypotheses scored by MSAC on the stereo residual (u_l, v_l, u_r).

        Args:
            points_3d: (N, 3) reference points.
            left: (N, 2) left observations.
            right: (N, 2) right observations.
            camera_matrix: Intrinsics.
            baseline: Stereo baseline.

        Returns:
            Same tuple as cv2.solvePnPRansac: (ok, rvec, tvec, (K, 1) inlier indices).
        """
        fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
        n = len(points_3d)
        threshold2 = self._config.reprojection_error_px**2
        rng = np.random.default_rng(0)  # Deterministic runs.
        best_score, best_pose = np.inf, None
        max_iterations, iteration = self._config.iterations, 0
        while iteration < max_iterations:
            iteration += 1
            sample = rng.choice(n, 4, replace=False)  # 3 for P3P + 1 to pick among its solutions.
            count, rvecs, tvecs = cv2.solveP3P(points_3d[sample[:3]], left[sample[:3]], camera_matrix, None, flags=cv2.SOLVEPNP_AP3P)
            for k in range(count or 0):
                pose = pose_from_rvec_tvec(np.asarray(rvecs[k], np.float64), np.asarray(tvecs[k], np.float64))
                p = points_3d @ pose[:3, :3].T + pose[:3, 3]
                z = np.where(p[:, 2] > 1e-6, p[:, 2], np.nan)
                err2 = (fx * p[:, 0] / z + cx - left[:, 0]) ** 2 + (fy * p[:, 1] / z + cy - left[:, 1]) ** 2
                err2 = np.maximum(err2, (fx * (p[:, 0] - baseline) / z + cx - right[:, 0]) ** 2)  # Worst of left / right.
                err2 = np.where(np.isfinite(err2), err2, np.inf)
                score = float(np.minimum(err2, threshold2).sum())  # MSAC.
                if score < best_score:
                    best_score, best_pose, best_err = score, pose, err2
                    ratio = float((err2 < threshold2).mean())  # Adaptive stopping.
                    if ratio > 0:
                        needed = np.log(1 - self._config.confidence) / np.log(max(1 - ratio**3, 1e-12))
                        max_iterations = min(max_iterations, int(np.ceil(needed)))
        if best_pose is None:
            return False, np.zeros((3, 1)), np.zeros((3, 1)), None
        inliers = np.flatnonzero(best_err < threshold2)
        if inliers.size < 6:
            return False, np.zeros((3, 1)), np.zeros((3, 1)), None
        rvec, tvec = rvec_tvec_from_pose(best_pose)
        rvec, tvec = cv2.solvePnPRefineLM(points_3d[inliers], left[inliers], camera_matrix, None, rvec, tvec)  # Polish on inliers.
        return True, rvec, tvec, inliers.reshape(-1, 1)

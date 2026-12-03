"""Rig perturbation (RQ3: how fragile is the rigid-rig constraint when the real rig differs from its calibration?).

Wraps any ``StereoDataset`` and makes the rig the estimator sees differ from the calibrated one:

* ``rotation_deg`` (rx, ry, rz): the physical right camera is rotated by this small rotation about its own x (pitch),
  y (yaw) and z (roll) axes, from ``onset_frame`` on (a mount knocked mid-run when ``onset_frame`` > 0). A pure
  rotation is simulated exactly, independent of depth, by warping the rectified right image with the homography
  H = K R^T K^-1 (bilinear). Pitch and roll break the row alignment (vertical disparity); yaw shifts every disparity
  by about fx * ry, i.e. a depth / scale error that grows with depth.
* ``baseline_scale``: the estimator is told baseline * scale (a translation error of the extrinsic along x).

The calibration given to the estimator is left unchanged otherwise, exactly as with a real deformed mount.
Ground truth, timestamps and the body frame are those of the wrapped dataset.
"""

from __future__ import annotations  # Postponed evaluation of type hints.

from dataclasses import replace  # Modified camera.

import cv2  # Image warping.
import numpy as np  # Arrays.
from scipy.spatial.transform import Rotation  # Small rotations.

from metricvision.core.types import FloatArray, StereoCamera, StereoFrame, Trajectory  # Shared types.
from metricvision.datasets.base import StereoDataset  # Base class.


class PerturbedRigDataset(StereoDataset):
    """A dataset whose physical rig no longer matches the calibration handed to the estimator."""

    def __init__(
        self,
        dataset: StereoDataset,
        rotation_deg: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
        baseline_scale: float = 1.0,
        onset_frame: int = 0,
    ) -> None:
        """Wrap a dataset.

        Args:
            dataset: The unperturbed dataset.
            rotation_deg: Rotation of the physical right camera about its x, y, z axes, in degrees.
            baseline_scale: Factor applied to the baseline the estimator is told.
            onset_frame: First frame with the rotated right camera (0 = whole sequence).

        Raises:
            ValueError: If ``rotation_deg`` does not have three entries or ``baseline_scale`` is not positive.
        """
        if len(rotation_deg) != 3 or baseline_scale <= 0:
            raise ValueError("rotation_deg needs (rx, ry, rz) and baseline_scale must be > 0")
        self._dataset = dataset
        self._rotation_deg = tuple(float(r) for r in rotation_deg)
        self._onset = int(onset_frame)
        self._camera = replace(dataset.camera, baseline=dataset.camera.baseline * float(baseline_scale))
        k = dataset.camera.intrinsic_matrix
        rotation = Rotation.from_euler("xyz", self._rotation_deg, degrees=True).as_matrix()
        self._homography = k @ rotation.T @ np.linalg.inv(k)  # Old right pixel -> pixel of the rotated camera.
        self._active = any(abs(r) > 0 for r in self._rotation_deg)

    @property
    def camera(self) -> StereoCamera:
        """Calibration the estimator is given (baseline possibly scaled)."""
        return self._camera

    @property
    def tag(self) -> str:
        """Same tag as the wrapped dataset, so runs land next to the unperturbed ones."""
        return self._dataset.tag

    @property
    def body_from_camera(self) -> FloatArray:
        """Body frame of the wrapped dataset."""
        return self._dataset.body_from_camera

    @property
    def homography(self) -> FloatArray:
        """3x3 homography applied to the right image."""
        return self._homography

    def __len__(self) -> int:
        """Frame count of the wrapped dataset."""
        return len(self._dataset)

    def load_frame(self, index: int) -> StereoFrame:
        """Load a frame and, from the onset on, re-render the right image as seen by the rotated camera.

        Args:
            index: Frame index.

        Returns:
            The (possibly perturbed) frame.
        """
        frame = self._dataset.load_frame(index)
        if not self._active or index < self._onset:
            return frame
        height, width = frame.right.shape[:2]
        right = cv2.warpPerspective(frame.right, self._homography, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return replace(frame, right=right)

    def ground_truth(self) -> Trajectory | None:
        """Ground truth of the wrapped dataset."""
        return self._dataset.ground_truth()

    def __getattr__(self, name: str):  # noqa: ANN204
        """Delegate dataset-specific attributes (e.g. odometry readers) to the wrapped dataset."""
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._dataset, name)

"""Per-frame measurements recorded by the odometry pipeline."""

from __future__ import annotations  # Postponed evaluation of type hints.

from dataclasses import asdict, dataclass  # Record container and dict conversion.


@dataclass(frozen=True)
class FrameStats:
    """Everything measured while processing one frame.

    Attributes:
        frame_index: Frame position in the sequence.
        timestamp: Frame time in seconds.
        num_matches: Correspondences returned by the front end (keyframe -> current).
        num_matches_with_depth: Matches whose keyframe pixel has valid stereo depth.
        num_pnp_inliers: Matches consistent with the PnP pose.
        essential_inlier_ratio: 2D-2D RANSAC inlier ratio (front-end-only quality); NaN if undefined.
        tracking_ok: Whether PnP succeeded; False counts as a tracking failure.
        is_keyframe: Whether this frame became the new keyframe.
        match_ms: Front-end time (extraction + matching).
        pose_ms: 3D lifting + PnP time.
        depth_ms: Stereo depth time (non-zero only on keyframes).
        total_ms: Whole pipeline time for the frame, excluding measurement-only metrics.
        ba_ms: Windowed bundle adjustment time (sparse pipeline keyframes only).
        ba_landmarks: Landmarks optimised by the windowed BA at this frame (0 if it did not run).
        prior_factors: Monocular depth-prior factors in that BA.
        prior_scale: Median stereo / network depth ratio at this keyframe (NaN if not computed).
        dynamic_rejected: Tracks or matches dropped by the dynamic-object mask and the dynamic/occlusion gate.
        vertical_disparity_px: Median |v_left - v_right| of the tracked pairs (rectification/extrinsic drift monitor).
        vertical_disparity_mad_px: Median absolute deviation of v_left - v_right.
        extrinsic_dev_trans_m: ``rig_mode`` independent/averaged: translation deviation of the extrinsic implied by
            the two independently estimated camera poses from the calibrated one (NaN in rigid mode).
        extrinsic_dev_rot_deg: The same for rotation, in degrees.
        vertical_offset_px: Row offset of the stereo pairs (robust line fit v_l - v_r = a + b (u - cx): a), pitch cue.
        vertical_tilt_px: Row tilt of that fit at the image edge (b * width / 2), roll cue.
        rigidity_alarm: The running medians of the row offset/tilt or of the implied-extrinsic rotation deviation
            exceed their thresholds: the rig probably no longer matches its calibration.
        loop_closed: A loop closure was accepted at this frame.
        pose_covariance: Flattened 6x6 covariance of the frame-to-frame pose estimate (left perturbation of
            T_cam,world, [rho, phi]); empty when unavailable. Used for consistency (NEES) evaluation.
    """

    frame_index: int  # Position in sequence.
    timestamp: float  # Seconds.
    num_matches: int  # Raw match count.
    num_matches_with_depth: int  # Matches usable by PnP.
    num_pnp_inliers: int  # Geometrically verified matches.
    essential_inlier_ratio: float  # Front-end quality in [0, 1].
    tracking_ok: bool  # Success flag.
    is_keyframe: bool  # Keyframe flag.
    match_ms: float  # Front-end runtime.
    pose_ms: float  # Pose-estimation runtime.
    depth_ms: float  # Depth runtime.
    total_ms: float  # End-to-end runtime.
    ba_ms: float = 0.0  # BA runtime.
    ba_landmarks: int = 0  # BA size.
    prior_factors: int = 0  # Depth priors used.
    prior_scale: float = float("nan")  # Network scale check.
    dynamic_rejected: int = 0  # Dynamic/occlusion rejections.
    vertical_disparity_px: float = float("nan")  # Rectification monitor.
    vertical_disparity_mad_px: float = float("nan")  # Its spread.
    extrinsic_dev_trans_m: float = float("nan")  # Implied-extrinsic deviation (RQ1).
    extrinsic_dev_rot_deg: float = float("nan")  # Implied-extrinsic deviation (RQ1).
    vertical_offset_px: float = float("nan")  # Pitch cue.
    vertical_tilt_px: float = float("nan")  # Roll cue.
    rigidity_alarm: bool = False  # RQ3 alarm.
    loop_closed: bool = False  # Loop-closure event.
    pose_covariance: tuple[float, ...] = ()  # 36 values or empty.

    def to_dict(self) -> dict[str, float | int | bool]:
        """Convert to a plain dictionary for CSV output.

        Returns:
            Field name -> value mapping.
        """
        data = asdict(self)  # Dataclass fields as a dict.
        data.pop("pose_covariance")  # Not a CSV column (exported separately as covariances.npz).
        return data

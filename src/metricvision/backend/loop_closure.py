"""Loop closure for the sparse stereo VO: place recognition, geometric verification, GTSAM pose graph.

1. **Keyframes.** Every ``keyframe_interval`` tracked frames, the frame is stored with its VO pose, a global image
   descriptor, ORB descriptors at its tracked stereo pairs and their triangulated 3-D points (keyframe camera frame).
2. **Place recognition.** The global descriptor is either a ``thumbnail`` (down-sampled, zero-mean, unit-norm image;
   no network) or ``dinov2`` (DINOv2-small CLS token; needs the ``learned`` extra). Candidates are the most similar
   keyframes at least ``min_frame_gap`` frames older than the query, above ``min_similarity``.
3. **Geometric verification.** ORB matches (ratio test) between query and candidate give 3-D candidate points and 2-D
   query observations; PnP + RANSAC and the rigid-rig LM (with the query's right observations) estimate the relative
   pose. A loop is accepted with at least ``min_inliers`` inliers and an inlier ratio of ``min_inlier_ratio``.
4. **Pose graph.** Keyframes are nodes (T_world,cam); consecutive keyframes are linked by their VO relative pose,
   accepted loops by the verified relative pose (Huber noise model, so a wrong loop cannot dominate). GTSAM
   Levenberg-Marquardt redistributes the drift over the trajectory.

Outputs: an online correction (``correction``: corrected_world <- vo_world, updated at every accepted loop, so the
causal output jumps once per loop) and, at the end, a smoothed trajectory in which every frame follows its
preceding keyframe's optimised pose (``smooth``). GTSAM is optional: ``uv sync --extra factorgraph``.
"""

from __future__ import annotations  # Postponed evaluation of type hints.

from dataclasses import dataclass  # Containers.

import cv2  # ORB descriptors, matching, resizing.
import numpy as np  # Arrays.

from metricvision.backend.gtsam_window import require_gtsam  # Optional dependency helper.
from metricvision.backend.pose import PnPConfig, PnPPoseEstimator  # PnP + RANSAC + rig LM.
from metricvision.core.geometry import invert_pose  # Rigid inverse.
from metricvision.core.stereo import triangulate_rectified, triangulation_covariance  # Stereo points.
from metricvision.core.types import FloatArray, ImageArray, StereoCamera, Trajectory  # Shared types.


@dataclass(frozen=True)
class LoopClosureConfig:
    """Loop-closure settings.

    Attributes:
        descriptor: ``thumbnail`` or ``dinov2``.
        keyframe_interval: Store a loop keyframe every this many frames.
        min_frame_gap: Candidates must be at least this many frames older than the query.
        min_similarity: Cosine similarity a candidate needs (thumbnail ~0.85, DINOv2 ~0.7 are reasonable starts).
        num_candidates: Most similar candidates verified per query.
        min_inliers: Verified PnP inliers needed to accept a loop.
        min_inlier_ratio: Inliers / ORB matches needed to accept a loop.
        cooldown: Keyframes without loop search after an accepted loop.
        odometry_sigma_rot: Rotation std of a VO edge (rad) per metre travelled between keyframes (plus 1e-3 rad).
        odometry_sigma_trans: Translation std of a VO edge, fraction of the distance travelled (plus 1 cm).
        loop_sigma_rot: Rotation std of a loop edge (rad).
        loop_sigma_trans: Translation std of a loop edge (m).
        huber: Huber threshold of the loop edges (whitened units).
        thumbnail_width: Width of the thumbnail descriptor in pixels.
    """

    descriptor: str = "thumbnail"
    keyframe_interval: int = 3
    min_frame_gap: int = 150
    min_similarity: float = 0.85
    num_candidates: int = 3
    min_inliers: int = 40
    min_inlier_ratio: float = 0.3
    cooldown: int = 5
    odometry_sigma_rot: float = 2e-3
    odometry_sigma_trans: float = 0.02
    loop_sigma_rot: float = 0.003
    loop_sigma_trans: float = 0.02
    huber: float = 3.0
    thumbnail_width: int = 64


@dataclass
class LoopKeyframe:
    """One stored keyframe.

    Attributes:
        frame_index: Frame number.
        vo_pose: VO pose T_world,cam (uncorrected VO frame).
        descriptor: Unit-norm global descriptor.
        orb: (N, 32) ORB descriptors at the stored pairs.
        left: (N, 2) left pixels.
        right: (N, 2) right pixels.
        points: (N, 3) triangulated points in this keyframe's camera frame.
        covariances: (N, 3, 3) their covariances.
    """

    frame_index: int
    vo_pose: FloatArray
    descriptor: FloatArray
    orb: np.ndarray
    left: FloatArray
    right: FloatArray
    points: FloatArray
    covariances: FloatArray


@dataclass(frozen=True)
class LoopEdge:
    """An accepted loop.

    Attributes:
        query: Index (in the keyframe list) of the newer keyframe.
        match: Index of the older keyframe.
        match_from_query: Verified relative pose T_match,query (camera frames).
        inliers: PnP inliers.
    """

    query: int
    match: int
    match_from_query: FloatArray
    inliers: int


class _Dinov2:
    """DINOv2-small global descriptor (CLS token), loaded lazily."""

    def __init__(self) -> None:
        import torch  # noqa: PLC0415  # Optional dependency (learned extra).
        from transformers import AutoImageProcessor, AutoModel  # noqa: PLC0415

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        self._model = AutoModel.from_pretrained("facebook/dinov2-small").to(self._device).eval()

    def __call__(self, image: ImageArray) -> FloatArray:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image
        with self._torch.no_grad():
            inputs = self._processor(images=rgb, return_tensors="pt").to(self._device)
            cls = self._model(**inputs).last_hidden_state[0, 0].float().cpu().numpy()
        return cls / max(float(np.linalg.norm(cls)), 1e-12)


class LoopCloser:
    """Keyframe database, loop detection and pose-graph optimisation."""

    def __init__(
        self, camera: StereoCamera, config: LoopClosureConfig | None = None, pnp: PnPConfig | None = None, stereo_sigma_px: float = 0.5
    ) -> None:
        """Create an empty database.

        Args:
            camera: Rectified stereo camera.
            config: Loop-closure settings.
            pnp: PnP settings for verification (defaults: rig LM refinement).
            stereo_sigma_px: Pixel noise for the triangulation covariance.

        Raises:
            ValueError: If the descriptor is unknown.
        """
        self._config = config or LoopClosureConfig()
        if self._config.descriptor not in ("thumbnail", "dinov2"):
            raise ValueError(f"loop descriptor must be thumbnail or dinov2, got {self._config.descriptor}")
        self._camera = camera
        self._sigma = stereo_sigma_px
        self._gtsam = require_gtsam()
        self._estimator = PnPPoseEstimator(pnp or PnPConfig(refine="lm", lm_pixel_sigma=stereo_sigma_px))
        self._orb = cv2.ORB_create()
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._dinov2: _Dinov2 | None = None
        self.reset()

    def reset(self) -> None:
        """Forget everything."""
        self.keyframes: list[LoopKeyframe] = []
        self.loops: list[LoopEdge] = []
        self._optimised: dict[int, FloatArray] = {}  # Keyframe index -> optimised T_world,cam.
        self.correction = np.eye(4)  # corrected_world <- vo_world.
        self._cooldown = 0
        self._frames_since = 0

    # ------------------------------------------------------------------ descriptors
    def _global(self, image: ImageArray) -> FloatArray:
        """Global descriptor of a left image."""
        if self._config.descriptor == "dinov2":
            if self._dinov2 is None:
                self._dinov2 = _Dinov2()
            return self._dinov2(image)
        h, w = image.shape[:2]
        width = self._config.thumbnail_width
        thumb = cv2.resize(image, (width, max(8, round(width * h / w))), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
        thumb -= thumb.mean()
        return thumb / max(float(np.linalg.norm(thumb)), 1e-12)

    def _local(self, image: ImageArray, left: FloatArray) -> tuple[np.ndarray, np.ndarray]:
        """ORB descriptors at given pixels; returns descriptors and the indices of the pixels that kept one."""
        keypoints = [cv2.KeyPoint(float(u), float(v), 31.0, -1, 0, 0, i) for i, (u, v) in enumerate(left)]
        keypoints, descriptors = self._orb.compute(image, keypoints)
        if descriptors is None:
            return np.zeros((0, 32), np.uint8), np.zeros(0, np.int64)
        return descriptors, np.array([kp.class_id for kp in keypoints], dtype=np.int64)

    # ------------------------------------------------------------------ main entry
    def process(self, frame_index: int, image_left: ImageArray, left: FloatArray, right: FloatArray, vo_pose: FloatArray) -> bool:
        """Offer the current frame; stores a keyframe every ``keyframe_interval`` frames and searches for a loop.

        Args:
            frame_index: Frame number.
            image_left: Rectified left image.
            left: (N, 2) tracked left pixels.
            right: (N, 2) their right pixels.
            vo_pose: VO pose T_world,cam (uncorrected).

        Returns:
            Whether a loop was accepted (the correction changed).
        """
        self._frames_since += 1
        if self.keyframes and self._frames_since < self._config.keyframe_interval:
            return False
        self._frames_since = 0
        left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
        orb, kept = self._local(image_left, left)
        left, right = left[kept], right[kept]
        points, valid = triangulate_rectified(left.astype(np.float32), (left[:, 0] - right[:, 0]).astype(np.float32), self._camera)
        cov = np.full((len(left), 3, 3), np.nan)
        cov[valid] = triangulation_covariance(left[valid], left[valid, 0] - right[valid, 0], self._camera, self._sigma)
        keyframe = LoopKeyframe(frame_index, vo_pose.copy(), self._global(image_left), orb, left, right, points, cov)
        self.keyframes.append(keyframe)
        query = len(self.keyframes) - 1
        if self._cooldown > 0:
            self._cooldown -= 1
            return False
        edge = self._detect(query)
        if edge is None:
            return False
        self.loops.append(edge)
        self._optimise()
        self._cooldown = self._config.cooldown
        return True

    def _detect(self, query: int) -> LoopEdge | None:
        """Place recognition + geometric verification for one query keyframe."""
        q = self.keyframes[query]
        old = [i for i, kf in enumerate(self.keyframes[:query]) if q.frame_index - kf.frame_index >= self._config.min_frame_gap]
        if not old or len(q.orb) < self._config.min_inliers:
            return None
        similarity = np.array([float(self.keyframes[i].descriptor @ q.descriptor) for i in old])
        order = np.argsort(-similarity)[: self._config.num_candidates]
        for rank in order:
            if similarity[rank] < self._config.min_similarity:
                break
            edge = self._verify(query, old[int(rank)])
            if edge is not None:
                return edge
        return None

    def _verify(self, query: int, match: int) -> LoopEdge | None:
        """ORB matching + PnP/RANSAC + rig LM between two keyframes."""
        q, c = self.keyframes[query], self.keyframes[match]
        if len(c.orb) < 2 or len(q.orb) < 2:
            return None
        pairs = self._matcher.knnMatch(q.orb, c.orb, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        qi = np.array([m.queryIdx for m in good], dtype=np.int64)
        ci = np.array([m.trainIdx for m in good], dtype=np.int64)
        if qi.size < self._config.min_inliers:
            return None
        ok = np.isfinite(c.points[ci]).all(axis=1) & np.isfinite(c.covariances[ci]).all(axis=(1, 2))
        qi, ci = qi[ok], ci[ok]
        if qi.size < self._config.min_inliers:
            return None
        estimate = self._estimator.estimate(
            c.points[ci],
            q.left[qi],
            self._camera.intrinsic_matrix,
            None,
            points_2d_right=q.right[qi],
            baseline=self._camera.baseline,
            covariances=c.covariances[ci],
        )
        inliers = estimate.refined_inlier_mask if estimate.refined_inlier_mask is not None else estimate.inlier_mask
        count = int(inliers.sum()) if estimate.success else 0
        if count < self._config.min_inliers or count < self._config.min_inlier_ratio * len(good):
            return None
        return LoopEdge(query, match, invert_pose(estimate.camera_from_reference), count)  # T_match,query.

    # ------------------------------------------------------------------ pose graph
    def _optimise(self) -> None:
        """Rebuild and solve the pose graph; update the online correction."""
        gtsam = self._gtsam
        cfg = self._config
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        keys = [gtsam.symbol("k", i) for i in range(len(self.keyframes))]
        for i, kf in enumerate(self.keyframes):
            values.insert(keys[i], gtsam.Pose3(self._optimised.get(i, self.correction @ kf.vo_pose)))
        graph.add(gtsam.PriorFactorPose3(keys[0], gtsam.Pose3(self.keyframes[0].vo_pose), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
        for i in range(1, len(self.keyframes)):
            a, b = self.keyframes[i - 1].vo_pose, self.keyframes[i].vo_pose
            relative = invert_pose(a) @ b
            distance = float(np.linalg.norm(relative[:3, 3]))
            sig_r = 1e-3 + cfg.odometry_sigma_rot * distance
            sig_t = 0.01 + cfg.odometry_sigma_trans * distance
            noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([sig_r] * 3 + [sig_t] * 3))
            graph.add(gtsam.BetweenFactorPose3(keys[i - 1], keys[i], gtsam.Pose3(relative), noise))
        loop_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(cfg.huber),
            gtsam.noiseModel.Diagonal.Sigmas(np.array([cfg.loop_sigma_rot] * 3 + [cfg.loop_sigma_trans] * 3)),
        )
        for edge in self.loops:
            graph.add(gtsam.BetweenFactorPose3(keys[edge.match], keys[edge.query], gtsam.Pose3(edge.match_from_query), loop_noise))
        params = gtsam.LevenbergMarquardtParams()
        params.setMaxIterations(50)
        result = gtsam.LevenbergMarquardtOptimizer(graph, values, params).optimize()
        self._optimised = {i: result.atPose3(keys[i]).matrix() for i in range(len(self.keyframes))}
        last = len(self.keyframes) - 1
        self.correction = self._optimised[last] @ invert_pose(self.keyframes[last].vo_pose)

    def smooth(self, vo_trajectory: Trajectory, frame_indices: list[int]) -> Trajectory:
        """Loop-closed trajectory: every frame follows its preceding keyframe's optimised pose.

        Args:
            vo_trajectory: Uncorrected VO poses T_world,cam, one per processed frame.
            frame_indices: Frame number of each trajectory entry.

        Returns:
            The smoothed trajectory (identical to the VO when no loop was accepted).
        """
        out = Trajectory()
        kf_frames = [kf.frame_index for kf in self.keyframes]
        corrections = [self._optimised[i] @ invert_pose(kf.vo_pose) if i in self._optimised else np.eye(4) for i, kf in enumerate(self.keyframes)]
        for t, pose, f in zip(vo_trajectory.timestamps, vo_trajectory.poses, frame_indices, strict=True):
            i = int(np.searchsorted(kf_frames, f, side="right")) - 1
            out.append(t, (corrections[i] if i >= 0 and corrections else np.eye(4)) @ pose)
        return out

"""Live dashboard next to rviz2: depth heat map, people mask, VO view and the odometry comparison in one window.

One window (matplotlib in Tk), its own process so drawing never slows the VO down:

* **People mask**: the rectified left image with the people masked by ``dynamic_mask`` in red (the VO detects and
  tracks nothing there). Says so when ``dynamic_mask`` is off.
* **Depth** as a heat map, near = red, far = blue, scale in metres (``depth_source``): ``sgbm`` stereo depth on the
  rectified pair, ``dav2`` Depth Anything V2 (metric indoor head, left image only, GPU), or ``both`` side by side with
  the DAv2/stereo scale (median ratio where both have depth: 1.00 = the network's metres match the stereo baseline).
* **VO view**: ``/vo/debug_image`` (keypoints, stereo matches, inliers, numbers).
* **Paths** from above (wheel, lidar, every VO approach) and each VO's distance to the reference over time.

Recording (``record``, on when ``output_dir`` is set): ``dashboard.webm`` (the whole window), ``depth.webm`` and
``people_mask.webm`` in the run folder, closed on Ctrl+C together with the node's report, plus
``plots/dashboard_final.png``. Buttons: **Save snapshot** (``plots/dashboard_<time>.png``) and **Save full report**
(``/vo/save``).

Inputs from ``vo_node`` (published only while this window runs): ``/vo/rectified/{left,right,camera_info}``,
``/vo/dynamic_mask``, ``/vo/debug_image`` and the paths. Run through the launch file (``dashboard:=true``, the default)
or ``ros2 run metricvision_ros vo_dashboard``.
"""

from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_srvs.srv import Trigger

from metricvision.core.types import StereoCamera
from metricvision.depth import DEPTH_ESTIMATORS
from metricvision.ros.vo_plot import VOPlotNode, _spin, draw

cv2.setNumThreads(2)  # Shares the CPU with the VO.

DEPTH_TICKS_M = (1, 2, 3, 5, 7, 10, 15, 20)  # Scale labels.


def image_from_msg(msg: Image) -> np.ndarray | None:
    """mono8 / bgr8 / rgb8 message -> uint8 array (BGR for colour), or None for other encodings."""
    channels = {"mono8": 1, "bgr8": 3, "rgb8": 3}.get(msg.encoding)
    if channels is None:
        return None
    data = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, : msg.width * channels]
    image = data.reshape(msg.height, msg.width, channels) if channels == 3 else data.reshape(msg.height, msg.width)
    return image[:, :, ::-1].copy() if msg.encoding == "rgb8" else image.copy()


def depth_heatmap(depth: np.ndarray, min_depth: float, max_depth: float, legend: bool = True) -> np.ndarray:
    """Depth (m, NaN = unknown) -> BGR heat map: near = red, far = blue (log scale), unknown = black, with a scale bar."""
    d = np.clip(np.nan_to_num(depth, nan=max_depth), min_depth, max_depth)
    near = 1.0 - np.log(d / min_depth) / np.log(max_depth / min_depth)  # 1 = nearest.
    out = cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[~np.isfinite(depth)] = 0
    if legend:
        h, w = out.shape[:2]
        x0, top, bottom = w - 58, 16, h - 16
        ramp = np.linspace(1.0, 0.0, bottom - top)[:, None]  # Top = near (red).
        out[top:bottom, x0 : x0 + 12] = cv2.applyColorMap((np.repeat(ramp, 12, axis=1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        for tick in DEPTH_TICKS_M:
            if min_depth <= tick <= max_depth:
                y = int(top + (bottom - top) * np.log(tick / min_depth) / np.log(max_depth / min_depth))
                cv2.putText(out, f"{tick} m", (x0 + 15, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def mask_overlay(left: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Left image with the masked pixels tinted red and outlined (BGR)."""
    out = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR) if left.ndim == 2 else left.copy()
    if mask is not None and mask.shape == out.shape[:2] and mask.any():
        m = mask.astype(bool)
        out[m] = (0.45 * out[m] + np.array([0, 0, 140])).clip(0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 0, 255), 2)
    return out


class _SourceMonitor:
    """Is a reference topic alive, how fast, and did it move (so the window can say why a line is missing)."""

    def __init__(self, label: str, topic: str) -> None:
        self.label, self.topic = label, topic
        self.count, self.last, self.moved = 0, 0.0, 0.0
        self.first: float | None = None
        self.prev: tuple[float, float] | None = None

    def odometry(self, msg: Odometry) -> None:
        now = time.monotonic()
        self.first = now if self.first is None else self.first
        self.count, self.last = self.count + 1, now
        pos = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        if self.prev is None or np.hypot(pos[0] - self.prev[0], pos[1] - self.prev[1]) > 0.01:  # 1 cm steps: no jitter.
            if self.prev is not None:
                self.moved += float(np.hypot(pos[0] - self.prev[0], pos[1] - self.prev[1]))
            self.prev = pos

    def tick(self) -> None:
        now = time.monotonic()
        self.first = now if self.first is None else self.first
        self.count, self.last = self.count + 1, now

    def status(self, moving_matters: bool = True) -> str:
        if self.count == 0:
            return f"{self.label} {self.topic}: NO DATA"
        age = time.monotonic() - self.last
        if age > 2.0:
            return f"{self.label} {self.topic}: STOPPED {age:.0f} s ago"
        rate = self.count / max(self.last - (self.first or self.last), 1e-3)
        text = f"{self.label} {self.topic}: {rate:.0f} Hz"
        if moving_matters:
            text += f", moved {self.moved:.2f} m" + (" (wheels not turning: pushed by hand?)" if self.moved < 0.05 else "")
        return text


class _GyroHeading:
    """Heading from the IMU gyro: yaw rate = angular velocity along gravity (works for any IMU mounting), integrated.

    The gyro bias is taken from the first second while the chair stands still. Good over minutes (no position).
    """

    def __init__(self) -> None:
        self.up: np.ndarray | None = None  # Gravity direction (accelerometer, low-passed) in the IMU frame.
        self.yaw = 0.0
        self.bias: float | None = None
        self.calib: list[float] = []
        self.prev_t: float | None = None
        self.history: list[tuple[float, float]] = []  # (stamp, yaw rad), ~20 Hz.

    def add(self, msg: Imu) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        a = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        w = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        if np.linalg.norm(a) > 1e-6:
            u = a / np.linalg.norm(a)
            self.up = u if self.up is None else self.up + 0.01 * (u - self.up)
        if self.up is None:
            return
        rate = float(w @ (self.up / np.linalg.norm(self.up)))  # rad/s about the vertical (counter-clockwise +).
        if self.bias is None:  # First ~1 s (200 samples at 200 Hz): bias, if the chair stands still.
            self.calib.append(rate)
            if len(self.calib) >= 200:
                spread = float(np.std(self.calib))
                self.bias = float(np.mean(self.calib)) if spread < 0.02 else 0.0
            self.prev_t = t
            return
        # Integrate across gaps too (recorded bags drop IMU messages: in run_static_1, 79 of 150 s are gaps > 0.1 s;
        # skipping them lost 2/3 of the turning). Gaps over 1 s are skipped: the rate there is unknown.
        if self.prev_t is not None and 0.0 < t - self.prev_t < 1.0:
            self.yaw += (rate - self.bias) * (t - self.prev_t)
        self.prev_t = t
        if not self.history or t - self.history[-1][0] >= 0.05:
            self.history.append((t, self.yaw))


class DashboardNode(VOPlotNode):
    """Paths (from VOPlotNode) plus the rectified pair, mask and debug image; stereo depth in a worker thread."""

    def __init__(self) -> None:
        super().__init__("metricvision_vo_dashboard")
        self.rate_hz = max(float(self.declare_parameter("rate_hz", 5.0).value), 0.5)
        self.record = bool(self.declare_parameter("record", True).value) and bool(self.output_dir)
        self.min_depth = float(self.declare_parameter("min_depth", 0.9).value)
        self.max_depth = float(self.declare_parameter("max_depth", 10.0).value)
        # 256 disparities: fx * B is ~222 px*m on the wheelchair, so depth down to ~0.9 m (a person close in front).
        self.pad = int(self.declare_parameter("num_disparities", 256).value)
        self.sgbm = DEPTH_ESTIMATORS.create(
            "sgbm",
            num_disparities=self.pad,
            block_size=int(self.declare_parameter("block_size", 5).value),
            min_depth=self.min_depth,
            max_depth=self.max_depth,
        )
        self.depth_source = str(self.declare_parameter("depth_source", "both").value).lower()
        if self.depth_source not in ("sgbm", "dav2", "both"):
            raise ValueError(f"depth_source must be sgbm, dav2 or both, got {self.depth_source}")
        self.dav2_model = (str(self.declare_parameter("dav2_variant", "indoor").value), str(self.declare_parameter("dav2_size", "small").value))
        self.dav2: Any = None  # Depth Anything V2, loaded in the worker on the first frame (GPU, a few seconds).
        self.dav2_error = ""
        self.parts: dict[str, dict[float, Any]] = {"left": {}, "right": {}, "info": {}, "mask": {}}  # Stamp -> message part.
        self.mask_seen = False
        self.job: tuple[float, np.ndarray, np.ndarray, CameraInfo] | None = None
        self.frame: dict[str, Any] | None = None  # Newest {stamp, left, depth, mask}.
        self.debug: np.ndarray | None = None
        self.cv = threading.Condition()
        self.running = True
        self.create_subscription(Image, "/vo/rectified/left", lambda m: self._keep("left", m), 2)
        self.create_subscription(Image, "/vo/rectified/right", lambda m: self._keep("right", m), 2)
        self.create_subscription(CameraInfo, "/vo/rectified/camera_info", lambda m: self._keep("info", m), 2)
        self.create_subscription(Image, "/vo/dynamic_mask", lambda m: self._keep("mask", m), 2)
        self.create_subscription(Image, "/vo/debug_image", self._on_debug, 2)
        self.sources = {
            "wheel": _SourceMonitor("wheel odom", str(self.declare_parameter("wheel_topic", "/odom").value)),
            "lidar": _SourceMonitor("lidar odom", str(self.declare_parameter("lidar_topic", "/Odometry").value)),
            "imu": _SourceMonitor("IMU", str(self.declare_parameter("imu_topic", "/livox/imu").value)),
        }
        self.gyro = _GyroHeading()
        for key in ("wheel", "lidar"):
            self.create_subscription(Odometry, self.sources[key].topic, self.sources[key].odometry, 20)
        self.create_subscription(Imu, self.sources["imu"].topic, self._on_imu, 50)
        self.recorder: _Recorder | None = None  # Set by main() when recording.
        self.worker = threading.Thread(target=self._depth_loop, daemon=True)
        self.worker.start()

    @staticmethod
    def _stamp(msg: Any) -> float:
        return float(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)

    def _keep(self, part: str, msg: Any) -> None:
        """Store one part of a dashboard frame; once left, right and camera of a stamp are in, hand it to the worker."""
        stamp = self._stamp(msg)
        with self.cv:
            store = self.parts[part]
            store[stamp] = msg
            while len(store) > 6:
                del store[min(store)]
            if part == "mask":
                self.mask_seen = True
                return
            left, right, info = (self.parts[k].get(stamp) for k in ("left", "right", "info"))
            if left is None or right is None or info is None:
                return
            for k in ("left", "right", "info"):
                self.parts[k].pop(stamp, None)
        left_image, right_image = image_from_msg(left), image_from_msg(right)
        if left_image is None or right_image is None or left_image.ndim != 2:
            return
        with self.cv:
            self.job = (stamp, left_image, right_image, info)  # Newest wins.
            self.cv.notify()

    def _on_imu(self, msg: Imu) -> None:
        self.sources["imu"].tick()
        with self.lock:
            self.gyro.add(msg)

    def headings(self) -> tuple[dict[str, np.ndarray], np.ndarray, float | None]:
        """Path headings (topic -> (N, 2) stamp, yaw) and the IMU heading (M, 2), with the VO start stamp."""
        with self.lock:
            paths = {t: d[:, 2:4].copy() for t, d in self.paths.items() if d.shape[1] >= 4}
            imu = np.array(self.gyro.history) if self.gyro.history else np.zeros((0, 2))
            return paths, imu, self.t0

    def reference_status(self) -> str:
        return "   |   ".join(s.status(moving_matters=k != "imu") for k, s in self.sources.items())

    def _on_debug(self, msg: Image) -> None:
        image = image_from_msg(msg)
        with self.cv:
            self.debug = image

    def _depth_loop(self) -> None:
        while self.running:
            with self.cv:
                while self.job is None and self.running:
                    self.cv.wait(0.2)
                if not self.running or self.job is None:
                    return
                stamp, left, right, info = self.job
                self.job = None
                mask_msg = self.parts["mask"].get(stamp)
            p = info.p
            camera = StereoCamera(p[0], p[5], p[2], p[6], -p[3] / p[0] if p[0] else 0.0, int(info.width), int(info.height))
            stereo = dav2 = None
            try:
                # SGBM leaves the first num_disparities columns empty (its search runs off the image): pad both images
                # on the left with black and crop, so the whole width gets depth where the right camera sees it.
                if self.depth_source in ("sgbm", "both"):
                    if camera.baseline > 0:
                        pad = ((0, 0), (self.pad, 0))
                        stereo = self.sgbm.compute(np.pad(left, pad), np.pad(right, pad), camera)[:, self.pad :]
                    else:
                        stereo = np.full(left.shape, np.nan, np.float32)
                if self.depth_source in ("dav2", "both"):
                    dav2 = self._dav2(left, right, camera)
            except Exception as exc:  # noqa: BLE001 - keep the window alive.
                self.get_logger().warn(f"depth failed: {exc}")
                continue
            scale = float("nan")  # DAv2 / stereo, median over pixels where both have depth.
            if stereo is not None and dav2 is not None:
                both = np.isfinite(stereo) & np.isfinite(dav2)
                if both.mean() > 0.02:
                    scale = float(np.median(dav2[both] / stereo[both]))
            parts = [d for d in (stereo, dav2) if d is not None] or [np.full(left.shape, np.nan, np.float32)]
            gap = np.full((left.shape[0], 8), np.nan, np.float32)
            depth = parts[0] if len(parts) == 1 else np.hstack([parts[0], gap, parts[1]])
            mask_image = image_from_msg(mask_msg) if mask_msg is not None else None
            mask = None if mask_image is None else mask_image > 127
            overlay = mask_overlay(left, mask)
            if self.recorder is not None:  # Panels recorded here, at the frame rate, independent of the window redraw.
                self.recorder.write("depth.webm", depth_heatmap(depth, self.min_depth, self.max_depth))
                self.recorder.write("people_mask.webm", overlay)
            with self.cv:
                self.frame = {
                    "stamp": stamp,
                    "left": left,
                    "depth": depth,
                    "stereo": stereo,
                    "dav2": dav2,
                    "scale": scale,
                    "mask": mask,
                    "overlay": overlay,
                }

    def _dav2(self, left: np.ndarray, right: np.ndarray, camera: StereoCamera) -> np.ndarray:
        """Depth Anything V2 metric depth of the left image (NaN everywhere while it cannot load)."""
        if self.dav2 is None and not self.dav2_error:
            try:
                self.get_logger().info("loading Depth Anything V2 (metric indoor, small, GPU fp16)")
                self.dav2 = DEPTH_ESTIMATORS.create(
                    "depth_anything_v2",
                    variant=self.dav2_model[0],
                    size=self.dav2_model[1],
                    min_depth=self.min_depth,
                    max_depth=self.max_depth,
                )
                self.get_logger().info("Depth Anything V2 ready")
            except Exception as exc:  # noqa: BLE001 - torch/transformers missing, no weights, no GPU memory.
                self.dav2_error = f"{type(exc).__name__}: {exc}"[:90]
                self.get_logger().error(f"Depth Anything V2 unavailable ({self.dav2_error}); showing stereo only")
        if self.dav2 is None:
            return np.full(left.shape, np.nan, np.float32)
        return np.asarray(self.dav2.compute(left, right, camera), np.float32)

    def latest(self) -> tuple[dict[str, Any] | None, np.ndarray | None, bool]:
        with self.cv:
            return self.frame, self.debug, self.mask_seen

    def stop(self) -> None:
        self.running = False
        with self.cv:
            self.cv.notify_all()
        self.worker.join(timeout=2.0)


class _Recorder:
    """VP8 .webm writers (play in any browser, so report.html can embed them), opened on the first frame.

    Frames are repeated to follow the wall clock, so a video plays back in real time even when frames come slower
    than ``fps`` (the window redraw competes with the VO for the CPU).
    """

    def __init__(self, folder: Path, fps: float) -> None:
        self.folder, self.fps = folder, fps
        self.writers: dict[str, tuple[Any, tuple[int, int], float, int]] = {}  # name -> (writer, size, start, frames).
        self.lock = threading.Lock()

    def write(self, name: str, frame: np.ndarray) -> None:
        now = time.monotonic()
        with self.lock:
            if name not in self.writers:
                size = (frame.shape[1] // 2 * 2, frame.shape[0] // 2 * 2)
                writer = cv2.VideoWriter(str(self.folder / name), cv2.VideoWriter_fourcc(*"VP80"), self.fps, size)  # type: ignore[attr-defined]
                if not writer.isOpened():
                    return
                self.writers[name] = (writer, size, now, 0)
            writer, size, start, written = self.writers[name]
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            due = int((now - start) * self.fps) + 1  # Frames the video should hold by now.
            if due - written > 2 * self.fps:  # A pause (no data) longer than 2 s is cut, not filled.
                start, due = now - written / self.fps, written + 1
            for _ in range(due - written):  # Repeat the frame up to the clock (none if frames come faster than fps).
                writer.write(frame)
            self.writers[name] = (writer, size, start, max(due, written))

    def close(self) -> list[str]:
        with self.lock:
            for writer, *_ in self.writers.values():
                writer.release()
            names = sorted(self.writers)
            self.writers.clear()
        return names


def draw_headings(ax: Any, paths: dict[str, np.ndarray], imu: np.ndarray, t0: float | None, series: dict[str, tuple[str, str, float]]) -> None:
    """Heading over time from the start, for every path (VO approaches, wheels, lidar) and the IMU gyro."""
    ax.clear()
    if t0 is not None:
        for topic, (label, colour, width) in series.items():
            data = paths.get(topic)
            if data is None or len(data) < 2:
                continue
            yaw = np.degrees(np.unwrap(data[:, 1]))
            ax.plot(data[:, 0] - t0, yaw - yaw[0], color=colour, lw=width * 0.8, label=label)
        if len(imu) > 1:
            after = imu[imu[:, 0] >= t0]
            if len(after) > 1:
                ax.plot(after[:, 0] - t0, np.degrees(after[:, 1] - after[0, 1]), color="black", lw=1.2, ls="--", label="IMU gyro")
    ax.set_title("Heading from the start (IMU gyro = dashed)", fontsize=9)
    ax.set_xlabel("time [s]", fontsize=8)
    ax.set_ylabel("[deg]", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3)
    if ax.lines:
        ax.legend(fontsize=7, loc="best")


def depth_title(frame: dict[str, Any], source: str, dav2_ready: bool, dav2_error: str) -> str:
    """Depth panel title: valid share and nearest depth of each map, and the DAv2/stereo scale."""

    def describe(name: str, depth: np.ndarray | None) -> str:
        if depth is None:
            return ""
        valid = np.isfinite(depth)
        nearest = float(np.nanpercentile(depth, 2)) if valid.mean() > 0.01 else float("nan")
        return f"{name}: {100 * valid.mean():.0f} % valid, nearest {nearest:.1f} m"

    parts = [describe("Stereo", frame["stereo"])]
    if source != "sgbm":
        if dav2_error:
            parts.append(f"DAv2 off ({dav2_error[:40]})")
        elif not dav2_ready:
            parts.append("DAv2 loading…")
        else:
            parts.append(describe("DAv2", frame["dav2"]))
    title = "   |   ".join(p for p in parts if p)
    if np.isfinite(frame["scale"]):
        title += f"\nDAv2 / stereo scale {frame['scale']:.2f}  (left = stereo SGBM, right = Depth Anything V2)"
    return title


def main(args: list[str] | None = None) -> None:
    """Entry point: ROS in a background thread, the window in the main thread."""
    import matplotlib

    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.widgets import Button

    # Ctrl+C / launch shutdown: only set a flag. A KeyboardInterrupt raised inside a Tk callback is swallowed by Tk,
    # the window would stay open and be killed, leaving the videos unfinished; the redraw timer closes cleanly instead.
    stop = threading.Event()
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    node = DashboardNode()
    spinner = threading.Thread(target=lambda: _spin(node), daemon=True)
    spinner.start()

    fig = plt.figure("MetricVision: live dashboard", figsize=(15, 9), dpi=80)
    grid = fig.add_gridspec(2, 3, left=0.04, right=0.98, top=0.95, bottom=0.14, hspace=0.25, wspace=0.18, height_ratios=(1.0, 1.0))
    ax_mask, ax_depth, ax_debug = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 2])
    ax_map = fig.add_subplot(grid[1, 0:2])
    right = grid[1, 2].subgridspec(2, 1, hspace=0.55)
    ax_err, ax_head = fig.add_subplot(right[0]), fig.add_subplot(right[1])
    sources_text = fig.text(0.04, 0.085, "", fontsize=9, va="center", family="monospace")
    blank = np.zeros((480, 640), dtype=np.float32)
    im_mask = ax_mask.imshow(np.zeros((480, 640, 3), np.uint8))
    cmap = plt.get_cmap("turbo_r").copy()
    cmap.set_bad("black")
    im_depth = ax_depth.imshow(np.full_like(blank, np.nan), cmap=cmap, norm=LogNorm(node.min_depth, node.max_depth))
    bar = fig.colorbar(im_depth, ax=ax_depth, fraction=0.035, pad=0.01)
    bar.set_ticks([t for t in DEPTH_TICKS_M if node.min_depth <= t <= node.max_depth])
    bar.set_ticklabels([f"{t} m" for t in DEPTH_TICKS_M if node.min_depth <= t <= node.max_depth])
    im_debug = ax_debug.imshow(np.zeros((480, 640, 3), np.uint8))
    depth_names = {"sgbm": "Stereo depth", "dav2": "Depth Anything V2", "both": "Stereo | Depth Anything V2"}
    for ax, title in ((ax_mask, "People mask"), (ax_depth, f"{depth_names[node.depth_source]} (near = red)"), (ax_debug, "VO view")):
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    status = fig.text(0.62, 0.035, "", fontsize=9, va="center")
    ax_snap, ax_report = fig.add_axes((0.04, 0.015, 0.16, 0.045)), fig.add_axes((0.22, 0.015, 0.18, 0.045))
    snap_button, report_button = Button(ax_snap, "Save snapshot"), Button(ax_report, "Save full report")

    def run_dir() -> Path:
        folder = Path(node.output_dir).resolve() if node.output_dir else Path.cwd() / "results" / "live"
        (folder / "plots").mkdir(parents=True, exist_ok=True)
        return folder

    recorder = _Recorder(run_dir(), node.rate_hz) if node.record else None
    node.recorder = recorder
    if recorder is not None:
        fig.text(0.42, 0.035, "● recording dashboard, depth and mask videos", color="#d6453d", fontsize=9, va="center")

    def snapshot(_: Any = None, name: str | None = None) -> None:
        path = run_dir() / "plots" / (name or f"dashboard_{time.strftime('%H%M%S')}.png")
        fig.savefig(path, dpi=100)
        status.set_text(f"saved {path.name}")

    def save_report(_: Any) -> None:
        if not node.save_client.service_is_ready():
            status.set_text("vo_node not running (/vo/save missing)")
            return
        future = node.save_client.call_async(Trigger.Request())
        future.add_done_callback(lambda f: status.set_text((f.result().message if f.result() else "save failed")[-70:]))
        snapshot()

    snap_button.on_clicked(snapshot)
    report_button.on_clicked(save_report)
    state: dict[str, Any] = {"stamp": None, "map_t": 0.0}

    def redraw() -> None:
        if stop.is_set() or not rclpy.ok():  # Ctrl+C / SIGTERM.
            timer.stop()
            plt.close(fig)
            return
        frame, debug, mask_seen = node.latest()
        now = time.monotonic()
        if now - state["map_t"] >= 1.0:  # Paths: once a second is plenty (the heaviest part of the redraw).
            state["map_t"] = now
            draw(ax_map, ax_err, *node.snapshot(), node.series)
            draw_headings(ax_head, *node.headings(), node.series)
            sources_text.set_text("References:  " + node.reference_status())
        new_frame = frame is not None and frame["stamp"] != state["stamp"]
        if frame is not None and new_frame:
            state["stamp"] = frame["stamp"]
            overlay = frame["overlay"]
            share = 100.0 * float(frame["mask"].mean()) if frame["mask"] is not None else 0.0
            im_mask.set_data(overlay[:, :, ::-1])
            ax_mask.set_title(f"People mask: {share:.0f} % of the image" if mask_seen else "People mask: off (dynamic_mask:=true)", fontsize=10)
            depth = frame["depth"]
            im_depth.set_data(depth)
            im_depth.set_extent((0, depth.shape[1], depth.shape[0], 0))
            ax_depth.set_xlim(0, depth.shape[1])
            ax_depth.set_ylim(depth.shape[0], 0)
            ax_depth.set_title(depth_title(frame, node.depth_source, node.dav2 is not None, node.dav2_error), fontsize=9)
        if debug is not None:
            im_debug.set_data(debug[:, :, ::-1] if debug.ndim == 3 else debug)
            im_debug.set_extent((0, debug.shape[1], debug.shape[0], 0))
            ax_debug.set_xlim(0, debug.shape[1])
            ax_debug.set_ylim(debug.shape[0], 0)
        if recorder is not None and new_frame:
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())  # type: ignore[attr-defined]  # Agg-based canvas (TkAgg).
            recorder.write("dashboard.webm", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
        else:
            fig.canvas.draw_idle()

    timer = fig.canvas.new_timer(interval=int(1000 / node.rate_hz))
    timer.add_callback(redraw)
    timer.start()
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        if recorder is not None:
            saved = recorder.close()  # First: finished videos matter more than the snapshot.
            _, imu, _ = node.headings()
            if len(imu):  # IMU heading for later comparisons (the bag has /livox/imu only with record:=true).
                (run_dir() / "data").mkdir(exist_ok=True)
                np.savetxt(
                    run_dir() / "data" / "imu_heading.csv",
                    np.c_[imu[:, 0], np.degrees(imu[:, 1])],
                    fmt="%.4f",
                    delimiter=",",
                    header="stamp,yaw_deg",
                    comments="",
                )
            try:
                snapshot(name="dashboard_final.png")
            except Exception:  # noqa: BLE001 - the window may already be gone.
                pass
            print(f"[metricvision_vo_dashboard] saved {', '.join(saved) or 'no video'} in {run_dir()}", flush=True)
        if rclpy.ok():
            rclpy.shutdown()  # Stops the spin thread first: destroying a node it still spins can hang.
        spinner.join(timeout=2.0)
        # Everything is saved: leave now. Tk and ROS teardown in the interpreter's exit can hang or abort after a
        # signal, which would make the launch escalate to SIGKILL.
        os._exit(0)


if __name__ == "__main__":
    main()

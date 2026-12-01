"""Demo figure of the wheelchair bag study: dynamic filtering at work on our own robot, and every path against the lidar.

Left, a 2x2 grid of camera frames where people walk past the wheelchair. The sparse pipeline (people mask + geometric
gate on, as in the ``*_dynamic`` runs) is run over a short warm-up segment ending at each frame, and the frame shows:

* the SegFormer people mask (tinted red),
* tracks kept for pose estimation (green dots),
* tracks dropped by the people mask (red crosses),
* tracks dropped by the geometric Mahalanobis gate against their fused landmark (yellow rings).

Right, the top-down paths of the four study variants and the wheel odometry, each aligned to the lidar-inertial
odometry (DLIO ``/Odometry``) with SE(3), stretches with a person in view marked on the lidar path.

Unless ``--frames`` is given, ``--candidates`` frames with a person covering about 20 % of the image are taken from the
study's ``people.json`` and rendered, and the panels are the ones where the filtering removes the most tracks, at least
10 s apart. Nothing in the pipeline is modified: the script only wraps ``pixels_in_mask``
and ``SparseStereoOdometry._fuse`` to record their inputs and outputs. SegFormer runs on the CPU by default.

Usage (repository root, after ``scripts/run_bag_study.sh`` has produced results for the bag):
    uv run python scripts/make_wheelchair_demo.py --bag rosbags_all/run_human_long_loop \
        --out docs/final/figures/wheelchair_demo.pdf docs/final/figures/wheelchair_demo.png assets/readme/wheelchair_demo.jpg
"""

from __future__ import annotations  # Postponed evaluation of type hints.

import argparse  # Command-line arguments.
import json  # Study summaries and people timeline.
from dataclasses import replace  # Copy-with-changes for frozen configs.
from pathlib import Path  # Paths.
from typing import Any  # Loosely typed records.

import matplotlib  # Plotting backend selection.

matplotlib.use("Agg")  # Headless rendering.
import matplotlib.pyplot as plt  # noqa: E402  # Plotting (after the backend is chosen).
import numpy as np  # noqa: E402  # Arrays.
from evo.core import sync  # noqa: E402  # Timestamp association.
from evo.tools import file_interface  # noqa: E402  # TUM reader.
from PIL import Image  # noqa: E402  # JPEG export for the README.

import metricvision.backend.stereo_odometry as sparse_module  # noqa: E402  # Module whose helpers are wrapped.
from metricvision.backend.stereo_odometry import SparseStereoOdometry  # noqa: E402  # Sparse pipeline.
from metricvision.config import ComponentConfig, ExperimentConfig  # noqa: E402  # Settings.
from metricvision.datasets import DATASETS  # noqa: E402  # Loaders.
from metricvision.pipeline import build_odometry  # noqa: E402  # Same construction as the CLI.

VARIANTS = (  # (run folder, legend label, colour, line style), as in the study.
    ("classical", "classical", "#1f77b4", "-"),
    ("classical_dynamic", "classical + dynamic", "#1f77b4", "--"),
    ("learned", "learned", "#8e44ad", "-"),
    ("learned_dynamic", "learned + dynamic", "#8e44ad", "--"),
)
MASK_TINT = np.array([220.0, 40.0, 40.0])  # RGB tint of the people mask.


class Recorder:
    """Wraps the mask lookup and the landmark fusion of the sparse pipeline and keeps the last frame's results."""

    def __init__(self) -> None:
        """Install the wrappers.

        Returns:
            None.
        """
        self.last: dict[str, Any] = {}  # Records of the most recent frame.
        original_lookup = sparse_module.pixels_in_mask  # The pipeline's mask lookup.
        original_fuse = SparseStereoOdometry._fuse  # The pipeline's landmark fusion (computes the gate).
        recorder = self  # Closure handle.

        def lookup(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
            """Record which tracked points the mask removes.

            Args:
                mask: People mask.
                points: Tracked left-image points.

            Returns:
                The original lookup result.
            """
            hit = original_lookup(mask, points)  # Unchanged behaviour.
            recorder.last["mask"] = mask  # Current mask.
            recorder.last["masked"] = np.asarray(points)[hit]  # Tracks dropped by the mask.
            return hit  # Pass through.

        def fuse(odometry: SparseStereoOdometry, anchors: Any, tracks: Any, world_from_camera: np.ndarray) -> Any:
            """Record which tracks pass the geometric gate.

            Args:
                odometry: The pipeline instance.
                anchors: Landmark points and covariances.
                tracks: Current observations of those tracks.
                world_from_camera: Current pose.

            Returns:
                The original fusion result.
            """
            result = original_fuse(odometry, anchors, tracks, world_from_camera)  # Unchanged behaviour.
            consistent = result[2]  # Gate decision per track.
            recorder.last["kept"] = tracks.left[consistent]  # Tracks kept for the next frame.
            recorder.last["gated"] = tracks.left[~consistent]  # Tracks dropped by the gate.
            return result  # Pass through.

        sparse_module.pixels_in_mask = lookup  # type: ignore[assignment]  # Install the lookup wrapper.
        SparseStereoOdometry._fuse = fuse  # type: ignore[method-assign]  # Install the fusion wrapper.


def candidate_frames(timeline: list[list[float]], count: int, warmup: int, min_gap: int = 45) -> list[int]:
    """Frames with a person clearly in view but most of the image still static, spread over the bag.

    Args:
        timeline: Per-frame ``[seconds since start, share of the image masked]`` from ``people.json``.
        count: How many candidates to return.
        warmup: Frames needed before a target (the earliest frame that can be shown).
        min_gap: Minimum distance between candidates, in frames (45 = 3 s at 15 fps), so they cover different events.

    Returns:
        Up to ``count`` frame indices, the share closest to 20 % first.
    """
    share = np.array([s for _, s in timeline])  # Masked share per frame.
    ranked = [int(i) for i in np.argsort(np.abs(share - 0.2)) if warmup <= i and 0.06 <= share[i] <= 0.4]  # Near 20 % first.
    picked: list[int] = []  # Spread-out candidates.
    for index in ranked:  # Best first.
        if all(abs(index - p) >= min_gap for p in picked):  # A different moment of the bag.
            picked.append(index)  # Keep.
        if len(picked) == count:  # Enough.
            break
    return picked  # Candidates.


def choose_panels(records: list[dict[str, Any]], count: int, min_gap: int = 150) -> list[dict[str, Any]]:
    """Keep the frames where the dynamic filtering removes the most tracks, at least ``min_gap`` frames apart.

    Args:
        records: Rendered candidates.
        count: Panels to keep.
        min_gap: Minimum distance between panels, in frames (150 = 10 s at 15 fps).

    Returns:
        Up to ``count`` records in time order.
    """
    ranked = sorted(records, key=lambda r: len(r["masked"]) + len(r["gated"]), reverse=True)  # Most removed first.
    chosen: list[dict[str, Any]] = []  # Panels.
    for record in ranked:  # Best first.
        if all(abs(record["index"] - c["index"]) >= min_gap for c in chosen):  # Different moments.
            chosen.append(record)  # Keep.
        if len(chosen) == count:  # Enough.
            break
    return sorted(chosen, key=lambda r: r["index"])  # Time order.


def render_frames(args: argparse.Namespace, frames: list[int]) -> list[dict[str, Any]]:
    """Run the dynamic pipeline over a warm-up segment before each frame and record what it removes.

    Args:
        args: Parsed arguments (config, bag, warm-up, device).
        frames: Frames to render.

    Returns:
        One record per frame that tracked: frame index, time, image, mask and the three track sets.
    """
    config = ExperimentConfig.from_yaml(args.config).with_overrides(
        dataset_root=args.bag, dynamic_mask=True, dynamic_gate=True
    )  # Sparse pipeline with both dynamic modules on.
    masker_params = {**config.dynamic_masker.params, "device": args.device, "half": args.device != "cpu"}  # fp32 on the CPU.
    config = replace(config, pipeline="sparse", dynamic_masker=ComponentConfig(config.dynamic_masker.name, masker_params))  # Apply.
    dataset = DATASETS.create(config.dataset.name, **config.dataset.params)  # Bag loader (pairs + rectifies).
    recorder = Recorder()  # Install the wrappers before the pipeline runs.
    odometry = build_odometry(config, dataset.camera)  # Same construction as the CLI.
    start_time = dataset.load_frame(0).timestamp  # Bag start, for the panel labels.
    panels: list[dict[str, Any]] = []  # Results.
    for target in frames:  # Every requested frame.
        odometry.reset()  # Fresh start for each segment.
        for index in range(max(0, target - args.warmup), target + 1):  # Warm-up, then the target.
            recorder.last = {}  # Records of this frame only.
            frame = dataset.load_frame(index)  # Stereo pair.
            odometry.process(frame)  # Track it.
        if "kept" not in recorder.last or "mask" not in recorder.last:  # Tracking failed here: try the next candidate.
            print(f"frame {target}: no tracks recorded, skipped")
            continue
        record = {"index": target, "t": frame.timestamp - start_time, "image": frame.left, **recorder.last}  # Panel data.
        panels.append(record)  # Keep.
        print(f"frame {target} (t={record['t']:.0f} s): kept {len(record['kept'])}, mask {len(record['masked'])}, gate {len(record['gated'])}")
    return panels  # Rendered frames.


def read_aligned(est_file: Path, ref: Any) -> np.ndarray | None:
    """Read a TUM trajectory and align it to the reference with SE(3) (no scale: stereo is metric).

    Args:
        est_file: TUM file of the estimate.
        ref: Reference trajectory (evo PoseTrajectory3D).

    Returns:
        (N, 3) aligned positions, or None if the file is missing or shares too few timestamps.
    """
    if not est_file.is_file():  # Variant not run (yet).
        return None
    est = file_interface.read_tum_trajectory_file(str(est_file))  # Estimate.
    try:
        ref_sync, est_sync = sync.associate_trajectories(ref, est, max_diff=0.06)  # Common timestamps (wheels run at 10 Hz).
    except sync.SyncException:  # No overlap.
        return None
    est_sync.align(ref_sync, correct_scale=False)  # SE(3) alignment, as in the ATE.
    return np.asarray(est_sync.positions_xyz)  # Aligned positions.


def draw(args: argparse.Namespace, panels: list[dict[str, Any]], results: Path, people: dict[str, Any]) -> plt.Figure:
    """Compose the 2x2 frame grid and the top-down path panel.

    Args:
        args: Parsed arguments.
        panels: Recorded frames.
        results: The bag's study folder (``results/rosbags_all/wheelchair_<bag>``).
        people: The bag's ``people.json``.

    Returns:
        The figure.
    """
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "legend.fontsize": 6})  # Sized for a full-width report figure.
    fig = plt.figure(figsize=(7.2, 3.3))  # Report text width.
    outer = fig.add_gridspec(1, 2, width_ratios=[2.0, 1.25], wspace=0.13, left=0.005, right=0.995, top=0.92, bottom=0.11)  # Frames | paths.
    frames_grid = outer[0].subgridspec(2, 2, wspace=0.03, hspace=0.17)  # 2x2 camera frames.
    for slot, panel in enumerate(panels[:4]):  # 2x2 frames.
        ax = fig.add_subplot(frames_grid[slot // 2, slot % 2])  # Frame axes.
        rgb = np.repeat(panel["image"][:, :, None], 3, axis=2).astype(np.float64)  # Grey to RGB.
        rgb[panel["mask"]] = 0.55 * rgb[panel["mask"]] + 0.45 * MASK_TINT  # Tint the people mask.
        ax.imshow(rgb.astype(np.uint8))  # Frame.
        for key, style in (
            ("kept", {"s": 2.5, "c": "#2ecc40", "marker": "o", "linewidths": 0}),
            ("masked", {"s": 9, "c": "#ff2a2a", "marker": "x", "linewidths": 0.8}),
            ("gated", {"s": 22, "facecolors": "none", "edgecolors": "#ffd400", "marker": "o", "linewidths": 0.9}),
        ):  # Three track sets.
            points = np.asarray(panel.get(key, np.zeros((0, 2))))  # (N, 2) pixels.
            if len(points):  # Draw only what exists.
                ax.scatter(points[:, 0], points[:, 1], **style)  # Markers.
        ax.set_title(
            f"{panel['t']:.0f} s: {len(panel['kept'])} kept, {len(panel['masked'])} by mask, {len(panel['gated'])} by gate", fontsize=6, pad=2
        )  # What the frame shows.
        ax.set_axis_off()  # Image only.

    ax = fig.add_subplot(outer[1])  # Paths.
    ref = file_interface.read_tum_trajectory_file(str(results / "classical" / "reference.tum"))  # Lidar odometry at image times.
    ref_xyz = np.asarray(ref.positions_xyz)  # Reference positions.
    shares = np.array([s for _, s in people["timeline"]])  # Masked share per frame (same frames as reference.tum).
    if len(shares) == len(ref_xyz):  # Same frames: mark where a person is in view.
        seen = shares > 0.02  # Person in view.
        label = f"person in view ({people['share_pct']:.0f}% of frames)"  # Legend entry.
        ax.scatter(ref_xyz[seen, 0], ref_xyz[seen, 1], s=14, c="#ff2a2a", alpha=0.08, linewidths=0, zorder=1)  # Faint: dense dots add up.
        ax.scatter([], [], s=30, c="#ff2a2a", alpha=0.45, linewidths=0, label=label)  # Legend proxy (one faint dot would be invisible).
    ax.plot(ref_xyz[:, 0], ref_xyz[:, 1], color="black", lw=1.1, ls=(0, (4, 2)), zorder=3, label="lidar odometry (reference)")  # Reference.
    wheel = read_aligned(results / "wheel_odom.tum", ref)  # Wheel odometry.
    if wheel is not None:
        ax.plot(wheel[:, 0], wheel[:, 1], color="#2ca02c", lw=0.9, zorder=2, label="wheel odometry")
    for run, label, colour, style in VARIANTS:  # Study variants.
        xyz = read_aligned(results / run / "trajectory.tum", ref)  # Aligned path.
        summary_file = results / run / "summary.json"  # Its ATE against the lidar.
        if xyz is None or not summary_file.is_file():  # Not run.
            continue
        ate = json.loads(summary_file.read_text())["errors"]["ate_rmse_m"]  # ATE vs lidar.
        ax.plot(xyz[:, 0], xyz[:, 1], color=colour, lw=1.0, ls=style, zorder=4, label=f"{label} (ATE {ate:.2f} m)")
    ax.set_aspect("equal", adjustable="datalim")  # Metric proportions.
    ax.grid(alpha=0.25, lw=0.5)  # Light grid.
    ax.set_xlabel("x [m]", labelpad=1)
    ax.set_ylabel("y [m]", labelpad=1)
    ax.tick_params(labelsize=6, pad=1)
    ax.set_title(f"{Path(args.bag).name}: paths aligned to the lidar", fontsize=7, pad=3)
    ax.legend(loc="best", frameon=True, framealpha=0.85, borderpad=0.4, handlelength=2.2)
    return fig


def main() -> None:
    """Pick frames, render them, draw the paths and write every output.

    Returns:
        None.

    Raises:
        FileNotFoundError: If the bag's study results are missing.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # CLI.
    parser.add_argument("--config", default="configs/wheelchair_20261129.yaml", help="experiment config")  # Settings.
    parser.add_argument("--bag", default="rosbags_all/run_human_long_loop", help="bag folder")  # Data.
    parser.add_argument("--results", type=Path, default=Path("results/rosbags_all"), help="bag study results")  # Study.
    parser.add_argument("--frames", type=int, nargs="*", default=None, help="frames to show (default: picked from people.json)")
    parser.add_argument("--panels", type=int, default=4, help="number of frames (the grid shows 4)")  # Panel count.
    parser.add_argument("--candidates", type=int, default=12, help="frames rendered to choose the panels from")  # Search width.
    parser.add_argument("--warmup", type=int, default=10, help="frames tracked before each shown frame")  # Landmark history.
    parser.add_argument("--device", default="cpu", help="SegFormer device (cpu keeps memory low)")  # Masker device.
    parser.add_argument(
        "--out", type=Path, nargs="+", default=[Path("docs/final/figures/wheelchair_demo.png")], help="outputs (.pdf, .png, .jpg)"
    )  # Outputs.
    args = parser.parse_args()  # Parse.

    results = args.results / f"wheelchair_{Path(args.bag).name}"  # The bag's study folder.
    people_file = results / "people.json"  # People timeline written by the study.
    if not people_file.is_file():  # Study not run for this bag.
        raise FileNotFoundError(f"{people_file} missing: run scripts/run_bag_study.sh {args.bag} first")
    people = json.loads(people_file.read_text())  # People in view per frame.
    frames = args.frames if args.frames else candidate_frames(people["timeline"], args.candidates, args.warmup)  # Targets.
    records = render_frames(args, frames)  # Run the pipeline segments.
    panels = sorted(records, key=lambda r: r["index"]) if args.frames else choose_panels(records, args.panels)  # Shown frames.
    fig = draw(args, panels, results, people)  # Compose.
    for out in args.out:  # Every destination.
        out.parent.mkdir(parents=True, exist_ok=True)  # Ensure the folder exists.
        if out.suffix.lower() in (".jpg", ".jpeg"):  # JPEG via PNG (matplotlib's JPEG needs extra options).
            png = out.with_suffix(".png")  # Temporary PNG.
            fig.savefig(png, dpi=220)  # Render.
            Image.open(png).convert("RGB").save(out, quality=90)  # Convert.
            png.unlink()  # Clean up.
        else:  # PDF or PNG.
            fig.savefig(out, dpi=300)  # Write.
        print(f"wrote {out}")


if __name__ == "__main__":  # Script entry point.
    main()  # Run.

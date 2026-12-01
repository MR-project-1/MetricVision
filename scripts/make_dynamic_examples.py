"""Qualitative figure of the dynamic-object handling: what the semantic mask and the geometric gate remove.

For each selected KITTI frame, the sparse pipeline (with ``dynamic_mask`` and ``dynamic_gate`` on) is run over a
short warm-up segment ending at that frame, and the tracks of the last frame are drawn:

* the SegFormer movable-object mask (tinted),
* tracks kept for pose estimation (green dots),
* tracks dropped by the semantic mask (red crosses),
* tracks dropped by the geometric Mahalanobis gate against their fused landmark (yellow circles).

Nothing in the pipeline is modified: the script only wraps ``pixels_in_mask`` and ``SparseStereoOdometry._fuse``
to record their inputs and outputs. SegFormer runs on the CPU by default to keep host and GPU memory low.

Usage:
    uv run python scripts/make_dynamic_examples.py --kitti ~/datasets/kitti --sequence 07 --frames 639 438 42 750
"""

from __future__ import annotations  # Postponed evaluation of type hints.

import argparse  # Command-line arguments.
from dataclasses import replace  # Copy-with-changes for frozen configs.
from pathlib import Path  # Paths.
from typing import Any  # Loosely typed records.

import cv2  # Drawing.
import numpy as np  # Arrays.

import metricvision.backend.stereo_odometry as sparse_module  # Module whose helpers are wrapped.
from metricvision.backend.stereo_odometry import SparseStereoOdometry  # Sparse pipeline.
from metricvision.config import ComponentConfig, ExperimentConfig  # Settings.
from metricvision.datasets import DATASETS  # Loaders.
from metricvision.pipeline import build_odometry  # Same construction as the CLI.

GREEN, RED, YELLOW = (60, 200, 60), (40, 40, 230), (0, 220, 255)  # BGR colours: kept, masked, gated.
MASK_TINT = np.array([200, 60, 200], dtype=np.float32)  # BGR tint of the movable-object mask (magenta).


class Recorder:
    """Wraps the mask lookup and the landmark fusion of the sparse pipeline and keeps their last results."""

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
                mask: Movable-object mask.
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


def render(image: np.ndarray, record: dict[str, Any], title: str) -> np.ndarray:
    """Draw the mask and the three track classes on one frame.

    Args:
        image: Grayscale left image.
        record: The recorder's entries for this frame.
        title: Text drawn in the top-left corner.

    Returns:
        BGR image.
    """
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).astype(np.float32)  # Colour canvas.
    mask = record.get("mask")  # Movable-object mask (may be absent).
    if mask is not None:  # Tint masked pixels.
        canvas[mask] = 0.55 * canvas[mask] + 0.45 * MASK_TINT  # Blend.
    canvas = canvas.astype(np.uint8)  # Back to bytes.
    for x, y in record.get("kept", np.zeros((0, 2))):  # Kept tracks.
        cv2.circle(canvas, (int(round(x)), int(round(y))), 3, GREEN, -1, cv2.LINE_AA)  # Dot.
    for x, y in record.get("masked", np.zeros((0, 2))):  # Removed by the mask.
        cx, cy = int(round(x)), int(round(y))  # Integer centre.
        cv2.line(canvas, (cx - 5, cy - 5), (cx + 5, cy + 5), RED, 2, cv2.LINE_AA)  # Cross, first stroke.
        cv2.line(canvas, (cx - 5, cy + 5), (cx + 5, cy - 5), RED, 2, cv2.LINE_AA)  # Cross, second stroke.
    for x, y in record.get("gated", np.zeros((0, 2))):  # Removed by the gate.
        cv2.circle(canvas, (int(round(x)), int(round(y))), 7, YELLOW, 2, cv2.LINE_AA)  # Ring.
    counts = f"kept {len(record.get('kept', []))}   mask {len(record.get('masked', []))}   gate {len(record.get('gated', []))}"  # Legend.
    box = canvas[:70, :470].astype(np.float32)  # Label background region.
    canvas[:70, :470] = (0.35 * box).astype(np.uint8)  # Darken it so labels stay readable on bright frames.
    for text, row in ((title, 28), (counts, 58)):  # Two text lines.
        cv2.putText(canvas, text, (12, row), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)  # Text.
    return canvas  # Annotated frame.


def main() -> None:
    """Run the warm-up segments, render the selected frames and write the stacked figure.

    Returns:
        None.

    Raises:
        RuntimeError: If a frame produced no records (e.g. tracking failed on it).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # CLI.
    parser.add_argument("--config", default="configs/kitti.yaml", help="experiment config")  # Settings.
    parser.add_argument("--kitti", type=Path, required=True, help="KITTI root")  # Data.
    parser.add_argument("--sequence", default="07", help="KITTI sequence")  # Sequence.
    parser.add_argument("--frames", type=int, nargs="+", default=[639, 438, 42, 750], help="frames to show")  # Targets.
    parser.add_argument("--warmup", type=int, default=10, help="frames tracked before each target")  # Landmark history.
    parser.add_argument("--cols", type=int, default=2, help="panels per row in the output grid")  # Layout.
    parser.add_argument("--device", default="cpu", help="SegFormer device (cpu keeps memory low)")  # Masker device.
    parser.add_argument("--out", type=Path, nargs="+", default=[Path("docs/final/figures/dynamic_examples.jpg")], help="output images")  # Outputs.
    args = parser.parse_args()  # Parse.

    config = ExperimentConfig.from_yaml(args.config).with_overrides(
        dataset_root=str(args.kitti.expanduser()), sequence=args.sequence, dynamic_mask=True, dynamic_gate=True
    )  # Sparse pipeline with both dynamic modules on.
    masker_params = {**config.dynamic_masker.params, "device": args.device, "half": args.device != "cpu"}  # fp32 on the CPU.
    config = replace(config, pipeline="sparse", dynamic_masker=ComponentConfig(config.dynamic_masker.name, masker_params))  # Apply.
    dataset = DATASETS.create(config.dataset.name, **config.dataset.params)  # Loader.
    recorder = Recorder()  # Install the wrappers before the pipeline runs.
    odometry = build_odometry(config, dataset.camera)  # Same construction as the CLI.

    panels = []  # One annotated frame per target.
    for target in args.frames:  # Every requested frame.
        odometry.reset()  # Fresh start for each segment.
        for index in range(max(0, target - args.warmup), target + 1):  # Warm-up, then the target.
            recorder.last = {}  # Records of this frame only.
            frame = dataset.load_frame(index)  # Stereo pair.
            odometry.process(frame)  # Track it.
        if "kept" not in recorder.last:  # Fusion did not run (tracking failure).
            raise RuntimeError(f"no tracks recorded for frame {target}")
        panels.append(render(frame.left, recorder.last, f"KITTI {args.sequence}, frame {target}"))  # Draw.
        print(target, {k: len(v) for k, v in recorder.last.items() if k != "mask"})  # Counts for the caption.

    while len(panels) % args.cols:  # Pad the last row with blank panels.
        panels.append(np.full_like(panels[0], 255))  # White filler.
    rows = [np.hstack(panels[i : i + args.cols]) for i in range(0, len(panels), args.cols)]  # Grid rows.
    figure = np.vstack(rows)  # Full grid.
    for out in args.out:  # Every destination.
        out.parent.mkdir(parents=True, exist_ok=True)  # Ensure the folder exists.
        cv2.imwrite(str(out), figure, [cv2.IMWRITE_JPEG_QUALITY, 90])  # Write.


if __name__ == "__main__":  # Script entry point.
    main()  # Run.

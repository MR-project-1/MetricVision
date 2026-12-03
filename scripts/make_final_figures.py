"""Generate the figures specific to the final report (docs/final/figures).

The figure plots KITTI devkit drift per segment length for exactly the runs in the final report's back-end
ablation table, so the figure and the table come from the same trajectories.

Usage:
    uv run python scripts/make_final_figures.py --kitti ~/datasets/kitti --out docs/final/figures
"""

from __future__ import annotations  # Postponed evaluation of type hints.

import argparse  # Command-line arguments.
from pathlib import Path  # Paths.

import matplotlib  # Plotting backend selection.
import numpy as np  # Arrays.

matplotlib.use("Agg")  # Headless rendering.
import matplotlib.pyplot as plt  # noqa: E402  # Plotting (after the backend is chosen).

from metricvision.evaluation.kitti_metrics import SEGMENT_LENGTHS_M, kitti_segment_errors, load_kitti_poses  # noqa: E402  # Devkit metric.

ABLATION_RUNS = (  # (run name, legend label, colour, line style), in table order.
    ("sparse_f2f_none", "1 frame-to-frame, PnP only", "#f4a582", "-"),  # Row 1.
    ("sparse_f2f_lm", "2 frame-to-frame + rig LM", "#d6604d", "-"),  # Row 2.
    ("sparse_birth_lm", "3 birth anchors, rig LM", "#b2abd2", "-"),  # Row 3.
    ("sparse_fused_opencv", "4 fused, OpenCV LM", "#8c6d31", "-"),  # Row 4.
    ("sparse_fused_lm", "5 fused, rig LM", "#4393c3", "-"),  # Row 5.
    ("sparse_fused_lm_ba5", "6 fused, rig LM + window BA", "#1a9850", "-"),  # Row 6.
    ("dense_orb_lm", "dense ORB + SGBM, rig LM", "#999999", "--"),  # Dense reference.
    ("dense_sift_lm", "dense SIFT + SGBM, rig LM", "#5ab4ac", "--"),  # Dense reference.
)


def devkit_figure(results_dir: Path, gt_path: Path, out_dir: Path) -> None:
    """Plot devkit translation and rotation drift against segment length for the ablation runs.

    Args:
        results_dir: The `results/kitti_00` directory with one folder per run.
        gt_path: KITTI ground-truth pose file for sequence 00.
        out_dir: Output directory; `kitti_00_ablation_devkit.{pdf,png}` are written there.

    Returns:
        None.

    Raises:
        FileNotFoundError: If a run's `trajectory.kitti` or the ground truth is missing.
    """
    gt_poses = load_kitti_poses(gt_path)  # Ground truth, one pose per frame.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))  # Translation and rotation panels.
    for run, label, colour, style in ABLATION_RUNS:  # Every table row plus the dense references.
        est_poses = load_kitti_poses(results_dir / run / "trajectory.kitti")  # Estimated poses.
        per_len = [kitti_segment_errors(est_poses, gt_poses[: len(est_poses)], [length]) for length in SEGMENT_LENGTHS_M]  # Per length.
        axes[0].plot(SEGMENT_LENGTHS_M, [e.translation_percent for e in per_len], marker="o", ms=3, ls=style, color=colour, label=label)  # t_rel.
        axes[1].plot(SEGMENT_LENGTHS_M, [e.rotation_deg_per_100m for e in per_len], marker="o", ms=3, ls=style, color=colour, label=label)  # r_rel.
    axes[0].set_ylabel("translation error [%]")  # Units.
    axes[1].set_ylabel("rotation error [deg/100 m]")  # Units.
    for ax in axes:  # Shared styling.
        ax.set_xlabel("segment length [m]")  # Abscissa.
        ax.grid(alpha=0.3)  # Light grid.
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)  # Legend outside.
    fig.tight_layout()  # Compact layout.
    out_dir.mkdir(parents=True, exist_ok=True)  # Ensure the folder exists.
    fig.savefig(out_dir / "kitti_00_ablation_devkit.pdf")  # Vector for LaTeX.
    fig.savefig(out_dir / "kitti_00_ablation_devkit.png", dpi=150)  # Raster for Markdown.
    plt.close(fig)  # Free memory.


def pipeline_thumbnails(kitti_root: Path, results_dir: Path, out_dir: Path) -> None:
    """Write the small images used inside the system-overview diagram (Fig. 2 of the final report).

    Args:
        kitti_root: KITTI root (stereo images of sequence 00 and its ground truth).
        results_dir: The `results/kitti_00` directory (the windowed-BA run is drawn as the output trajectory).
        out_dir: Output directory; files `thumb_*.{jpg,png}` are written there.

    Returns:
        None.

    Raises:
        FileNotFoundError: If an input image or trajectory is missing.
    """
    from PIL import Image  # Image cropping (Pillow ships with matplotlib).

    out_dir.mkdir(parents=True, exist_ok=True)  # Ensure the folder exists.
    for side, folder in (("left", "image_0"), ("right", "image_1")):  # Stereo input pair.
        image = Image.open(kitti_root / "sequences" / "00" / folder / "000300.png").convert("L")  # Frame 300.
        image.resize((620, 188)).save(out_dir / f"thumb_{side}.jpg", quality=90)  # Small copy.
    depth = Image.open(Path("docs/poc/figures/poc_depth_kitti_00.png")).convert("RGB")  # Network-depth panel source (drop alpha).
    depth.crop((1392, 168, 2590, 528)).resize((620, 186)).save(out_dir / "thumb_depth.jpg", quality=90)  # Depth Anything V2 panel.
    dynamic = Image.open(Path("assets/readme/dynamic_examples.jpg"))  # Dynamic-handling examples.
    dynamic.crop((1226, 75, 2452, 370)).resize((620, 149)).save(out_dir / "thumb_mask.jpg", quality=90)  # Frame 438 (cyclist), no label box.
    gt = np.array([pose[:3, 3] for pose in load_kitti_poses(kitti_root / "poses" / "00.txt")])  # Ground-truth positions.
    est = np.array([pose[:3, 3] for pose in load_kitti_poses(results_dir / "sparse_fused_lm_ba5" / "trajectory.kitti")])  # Windowed-BA run.
    fig, ax = plt.subplots(figsize=(2.0, 2.0))  # Square thumbnail.
    ax.plot(gt[:, 0], gt[:, 2], "k--", lw=1.0)  # Ground truth (top view, x-z).
    ax.plot(est[:, 0], est[:, 2], color="#1a9850", lw=1.4)  # Estimate.
    ax.set_aspect("equal")  # Metric proportions.
    ax.axis("off")  # Icon style.
    fig.savefig(out_dir / "thumb_trajectory.png", dpi=200, bbox_inches="tight", pad_inches=0.02, transparent=True)  # Write.
    plt.close(fig)  # Free memory.


def main() -> None:
    """Parse arguments and write the final-report figures.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)  # CLI.
    parser.add_argument("--kitti", type=Path, required=True, help="KITTI root with poses/00.txt")  # Ground truth.
    parser.add_argument("--results", type=Path, default=Path("results/kitti_00"), help="KITTI 00 results directory")  # Runs.
    parser.add_argument("--out", type=Path, default=Path("docs/final/figures"), help="output directory")  # Destination.
    args = parser.parse_args()  # Parse.
    devkit_figure(args.results, args.kitti.expanduser() / "poses" / "00.txt", args.out)  # Devkit drift figure.
    pipeline_thumbnails(args.kitti.expanduser(), args.results, args.out)  # Images inside the system diagram.


if __name__ == "__main__":  # Script entry point.
    main()  # Run.

"""Evaluate an external system's trajectory (ORB-SLAM3, VINS-Fusion, Basalt, ...) with exactly our metrics.

The external estimate is converted into a run folder that ``compare_runs.py`` understands (``trajectory.tum`` +
``reference.tum`` + ``summary.json``), so external baselines and our configurations go through one evaluation path.

Inputs:
* ``--estimate``: TUM file (``t x y z qx qy qz qw``) or, with ``--kitti-format``, a KITTI pose file (one 3x4 per line;
  timestamps then come from the reference run).
* ``--reference-run``: one of our run folders on the same sequence (its ``reference.tum`` is the ground truth in the
  body frame we evaluate in).
* ``--body-from-estimate``: optional 4x4 (16 numbers, row-major) if the external system reports another frame
  (e.g. an IMU/body frame instead of the left camera); poses are conjugated into our body frame.

Usage:
    uv run python scripts/evaluate_external.py --estimate orbslam3_kitti00.txt --kitti-format \
        --reference-run results/kitti_00/fast_orb_klt --out results/kitti_00/orbslam3_stereo
"""

from __future__ import annotations  # Postponed evaluation of type hints.

import argparse  # CLI.
import json  # Output.
from pathlib import Path  # Paths.

import numpy as np  # Arrays.

from metricvision.core.types import Trajectory  # Trajectory type.
from metricvision.evaluation.kitti_metrics import kitti_segment_errors, load_kitti_poses  # Devkit metric.
from metricvision.evaluation.live_report import read_tum  # TUM reader.
from metricvision.evaluation.trajectory_metrics import evaluate_trajectory  # ATE / RPE.
from metricvision.evaluation.writers import sanitise_for_json, write_kitti, write_tum  # Writers.


def main() -> None:
    """Convert, evaluate and write."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--estimate", type=Path, required=True)
    parser.add_argument("--kitti-format", action="store_true", help="Estimate is a KITTI pose file (frame-aligned with the reference).")
    parser.add_argument("--reference-run", type=Path, required=True, help="Our run folder on the same sequence (provides reference.tum).")
    parser.add_argument("--body-from-estimate", type=float, nargs=16, help="Row-major 4x4 T_body,estimate-frame.")
    parser.add_argument("--max-time-diff", type=float, default=0.01, help="Timestamp association tolerance (s).")
    parser.add_argument("--out", type=Path, required=True, help="Output run folder.")
    args = parser.parse_args()
    reference = read_tum(args.reference_run / "reference.tum")
    if args.kitti_format:
        poses = load_kitti_poses(args.estimate)
        estimate = Trajectory()
        for t, pose in zip(reference.timestamps, poses, strict=False):
            estimate.append(t, pose)
    else:
        estimate = read_tum(args.estimate)
    if args.body_from_estimate:
        estimate = estimate.conjugated(np.asarray(args.body_from_estimate).reshape(4, 4))
    errors = evaluate_trajectory(estimate, reference, args.max_time_diff)
    summary = {"run": args.out.name, "source": str(args.estimate), "num_frames": len(estimate), "errors": errors.to_dict()}
    if args.kitti_format or "kitti" in str(args.reference_run):
        n = min(len(estimate), len(reference))
        kitti = kitti_segment_errors(estimate.poses[:n], reference.poses[:n])
        summary["kitti"] = {"t_rel_pct": kitti.translation_percent, "r_rel_deg_per_100m": kitti.rotation_deg_per_100m, "segments": kitti.num_segments}
    args.out.mkdir(parents=True, exist_ok=True)
    write_tum(estimate, args.out / "trajectory.tum")
    write_kitti(estimate, args.out / "trajectory.kitti")
    write_tum(reference, args.out / "reference.tum")
    (args.out / "summary.json").write_text(json.dumps(sanitise_for_json(summary), indent=2))
    print(json.dumps(sanitise_for_json(summary), indent=2))


if __name__ == "__main__":
    main()

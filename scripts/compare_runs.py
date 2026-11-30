"""Paired statistical comparison of two VO configurations (baseline A vs candidate B).

Each run folder is a ``metricvision run`` output (``trajectory.tum`` + ``reference.tum``). Pass the same sequences
in the same order for A and B; errors are paired per pose (ATE after alignment), per 1 s window (RPE) and, with
``--kitti-poses``, per devkit segment (t_rel). Per-sequence and pooled results are printed and written as JSON.

Usage:
    uv run python scripts/compare_runs.py \
        --a results/kitti_00/numpy_ba results/kitti_05/numpy_ba \
        --b results/kitti_00/gtsam_ba results/kitti_05/gtsam_ba \
        --label-a "NumPy BA" --label-b "GTSAM BA" --out results/compare_ba.json
    # KITTI segments: add --kitti-poses ~/datasets/kitti/poses (sequence id taken from the folder name, kitti_XX)
"""

from __future__ import annotations  # Postponed evaluation of type hints.

import argparse  # CLI.
import json  # Output.
import re  # Sequence id from the folder name.
from pathlib import Path  # Paths.

import numpy as np  # Arrays.

from metricvision.evaluation.kitti_metrics import kitti_segment_error_list, load_kitti_poses  # Devkit segments.
from metricvision.evaluation.live_report import read_tum  # TUM reader.
from metricvision.evaluation.statistics import paired_comparison  # Tests.
from metricvision.evaluation.trajectory_metrics import ate_errors, rpe_over_time  # Per-pose errors.
from metricvision.evaluation.writers import sanitise_for_json  # NaN-safe JSON.


def _paired_by_time(ta: np.ndarray, ea: np.ndarray, tb: np.ndarray, eb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the timestamps both runs have."""
    common, ia, ib = np.intersect1d(np.round(ta, 4), np.round(tb, 4), return_indices=True)
    return ea[ia], eb[ib]


def _rpe_pairs(run: Path, trajectory: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-window RPE errors with the start timestamp of each window."""
    est, ref = read_tum(run / trajectory), read_tum(run / "reference.tum")
    _, _, errors = rpe_over_time(est, ref, 1.0)
    return np.asarray(est.timestamps[: len(errors)]), errors


def main() -> None:
    """Run the comparison."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", nargs="+", type=Path, required=True, help="Baseline run folders.")
    parser.add_argument("--b", nargs="+", type=Path, required=True, help="Candidate run folders (same sequences, same order).")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    parser.add_argument("--trajectory", default="trajectory.tum", help="Trajectory file in each folder (e.g. trajectory_loop.tum).")
    parser.add_argument("--trajectory-b", help="Trajectory file for B if different (e.g. compare VO vs its loop-closed output).")
    parser.add_argument("--kitti-poses", type=Path, help="KITTI poses/ folder: adds paired devkit segment errors.")
    parser.add_argument("--block", type=int, default=20, help="Block length (pairs) for bootstrap and block means.")
    parser.add_argument("--out", type=Path, help="JSON output.")
    args = parser.parse_args()
    if len(args.a) != len(args.b):
        parser.error("--a and --b need the same number of runs")
    traj_b = args.trajectory_b or args.trajectory
    pooled: dict[str, tuple[list, list]] = {"ate_m": ([], []), "rpe_1s_m": ([], []), "kitti_t_rel_pct": ([], [])}
    report: dict[str, dict] = {"per_sequence": {}, "pooled": {}, "labels": {"a": args.label_a, "b": args.label_b}}
    for run_a, run_b in zip(args.a, args.b, strict=True):
        ref = read_tum(run_a / "reference.tum")
        ta, ea = ate_errors(read_tum(run_a / args.trajectory), ref)
        tb, eb = ate_errors(read_tum(run_b / traj_b), read_tum(run_b / "reference.tum"))
        seq: dict[str, dict] = {}
        pa, pb = _paired_by_time(ta, ea, tb, eb)
        seq["ate_m"] = paired_comparison(pa, pb, args.block).to_dict()
        pooled["ate_m"][0].append(pa), pooled["ate_m"][1].append(pb)
        (ra_t, ra), (rb_t, rb) = _rpe_pairs(run_a, args.trajectory), _rpe_pairs(run_b, traj_b)
        pa, pb = _paired_by_time(ra_t, ra, rb_t, rb)
        if pa.size >= 4:
            seq["rpe_1s_m"] = paired_comparison(pa, pb, args.block).to_dict()
            pooled["rpe_1s_m"][0].append(pa), pooled["rpe_1s_m"][1].append(pb)
        match = re.search(r"kitti_(\d{2})", str(run_a))
        if args.kitti_poses and match:
            gt = load_kitti_poses(args.kitti_poses / f"{match.group(1)}.txt")
            ka = load_kitti_poses(run_a / args.trajectory.replace(".tum", ".kitti"))
            kb = load_kitti_poses(run_b / traj_b.replace(".tum", ".kitti"))
            n = min(len(gt), len(ka), len(kb))
            _, sa, _ = kitti_segment_error_list(ka[:n], gt[:n])
            _, sb, _ = kitti_segment_error_list(kb[:n], gt[:n])
            if sa.size >= 4:
                seq["kitti_t_rel_pct"] = paired_comparison(sa, sb, max(1, args.block // 5)).to_dict()
                pooled["kitti_t_rel_pct"][0].append(sa), pooled["kitti_t_rel_pct"][1].append(sb)
        report["per_sequence"][str(run_a.parent.name)] = seq
    for metric, (xa, xb) in pooled.items():
        if xa:
            report["pooled"][metric] = paired_comparison(np.concatenate(xa), np.concatenate(xb), args.block).to_dict()
    print(f"{'sequence':<16}{'metric':<18}{args.label_a:>12}{args.label_b:>12}{'diff [95% CI]':>32}{'p':>9}  sig")
    rows = [(k, m, v) for k, seq in report["per_sequence"].items() for m, v in seq.items()] + [("POOLED", m, v) for m, v in report["pooled"].items()]
    for name, metric, v in rows:
        ci = f"{v['mean_diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]"
        print(f"{name:<16}{metric:<18}{v['mean_a']:>12.4f}{v['mean_b']:>12.4f}{ci:>32}{v['p_value']:>9.3g}  {'*' if v['significant'] else ''}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(sanitise_for_json(report), indent=2))


if __name__ == "__main__":
    main()

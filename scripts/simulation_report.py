"""Comparison report of the two approaches (classical vs learned front end, same rigid-rig back end).

Reads ``<results>/<sequence>/{classical,learned}/`` written by ``metricvision run`` (``scripts/run_simulation.sh``):
``trajectory.tum``, ``reference.tum`` (ground truth: KITTI/EuRoC poses, wheel /odom for the wheelchair bags) and
``summary.json``, and writes::

    <results>/report.html     tables + plots, open in a browser
    <results>/report.md       the same tables as text
    <results>/summary.csv     one row per sequence and approach
    <results>/plots/<sequence>_topdown.png, <sequence>_error.png

Metrics per run: tracking failures, speed, SE(3)-aligned ATE and per-frame RPE (from the run), and, with both paths
anchored at the first frame (no fitting): end-point difference, drift % of the path, VO/reference length ratio
(metric-scale check of the stereo baseline) and final heading difference.

Usage:
    uv run python scripts/simulation_report.py --results results/simulation
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from metricvision.core.geometry import invert_pose, make_pose  # noqa: E402
from metricvision.datasets.rosbag_stereo import interpolate_poses  # noqa: E402

APPROACHES = {  # name: (label, colour); the *_dynamic variants are drawn dashed.
    "classical": ("Classical: FAST/ORB + KLT, rigid-rig LM + window BA", "#1f7ae0"),
    "classical_dynamic": ("Classical + dynamic filtering (people mask + dynamic gate)", "#7fb8f0"),
    "learned": ("Learned: SuperPoint + LightGlue, rigid-rig LM + window BA", "#8e44ad"),
    "learned_dynamic": ("Learned + dynamic filtering (people mask + dynamic gate)", "#c39bd3"),
}


def style(name: str) -> str:
    return "--" if name.endswith("_dynamic") else "-"


def read_tum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(N,) times and (N, 4, 4) poses."""
    rows = np.loadtxt(path, ndmin=2)
    poses = np.array([make_pose(Rotation.from_quat(r[4:8]).as_matrix(), r[1:4]) for r in rows])
    return rows[:, 0], poses


def path_length(xy: np.ndarray, min_step_m: float = 0.02) -> float:
    """Distance travelled, ignoring jitter below ``min_step_m``."""
    total, anchor = 0.0, xy[0]
    for point in xy[1:]:
        step = float(np.linalg.norm(point - anchor))
        if step >= min_step_m:
            total, anchor = total + step, point
    return total + float(np.linalg.norm(xy[-1] - anchor))


def yaw(poses: np.ndarray) -> np.ndarray:
    return np.asarray(np.degrees(np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))))


def ate_se3(est: np.ndarray, ref: np.ndarray) -> float:
    """RMSE of the positions after the best rigid (SE(3), no scale) alignment of est onto ref (Umeyama)."""
    e, r = est[:, :3, 3], ref[:, :3, 3]
    me, mr = e.mean(axis=0), r.mean(axis=0)
    u, _, vt = np.linalg.svd((e - me).T @ (r - mr))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rot = vt.T @ d @ u.T
    return float(np.sqrt(np.mean(np.sum((r - (e @ rot.T + (mr - rot @ me))) ** 2, axis=1))))


def rpe_frame(est: np.ndarray, ref: np.ndarray) -> float:
    """RMSE of the frame-to-frame translation error."""
    de = np.array([(invert_pose(a) @ b)[:3, 3] for a, b in zip(est[:-1], est[1:], strict=True)])
    dr = np.array([(invert_pose(a) @ b)[:3, 3] for a, b in zip(ref[:-1], ref[1:], strict=True)])
    return float(np.sqrt(np.mean(np.sum((de - dr) ** 2, axis=1))))


def compare(run: Path, reference: Path | None = None) -> dict[str, Any] | None:
    """Metrics of one run folder, plus the anchored series for the plots.

    Args:
        run: Run folder (trajectory.tum, reference.tum, summary.json).
        reference: Another reference trajectory (TUM) to evaluate against instead of the run's own reference.tum
            (e.g. the wheel odometry next to a lidar-referenced run); ATE and RPE are then computed here.
    """
    ref_file = reference or run / "reference.tum"
    if not (run / "trajectory.tum").is_file() or not ref_file.is_file():
        return None
    summary = json.loads((run / "summary.json").read_text())
    t, est = read_tum(run / "trajectory.tum")
    rt, ref = read_tum(ref_file)
    keep = np.concatenate([[True], np.diff(rt) > 0])
    ref_i, inside = interpolate_poses(rt[keep], list(ref[keep]), t)
    t, est = t[inside], est[inside]
    if len(t) < 2:
        return None
    est = np.array([invert_pose(est[0]) @ p for p in est])  # Both anchored at the first common frame.
    ref_i = np.array([invert_pose(ref_i[0]) @ p for p in ref_i])
    diff = np.linalg.norm(est[:, :3, 3] - ref_i[:, :3, 3], axis=1)
    ref_len, est_len = path_length(ref_i[:, :3, 3]), path_length(est[:, :3, 3])
    errors = dict(summary.get("errors") or {})
    if reference is not None:  # Own evaluation against the other reference.
        errors = {"ate_rmse_m": ate_se3(est, ref_i), "rpe_trans_rmse_m": rpe_frame(est, ref_i)}
    rejected = float("nan")
    if (run / "frame_stats.csv").is_file():
        with (run / "frame_stats.csv").open() as handle:
            stats = list(csv.DictReader(handle))
        if stats and "dynamic_rejected" in stats[0]:
            rejected = float(sum(float(s["dynamic_rejected"] or 0) for s in stats))
    return {
        "dynamic_rejected": rejected,
        "frames": summary["num_frames"],
        "failures_pct": 100.0 * summary["num_tracking_failures"] / max(summary["num_frames"], 1),
        "fps": summary["fps"],
        "ate_m": errors.get("ate_rmse_m", float("nan")),
        "rpe_m": errors.get("rpe_trans_rmse_m", float("nan")),
        "ref_length_m": ref_len,
        "length_ratio": est_len / ref_len if ref_len > 0.05 else float("nan"),
        "end_diff_m": float(diff[-1]),
        "drift_pct": 100.0 * float(diff[-1]) / ref_len if ref_len > 0.05 else float("nan"),
        "heading_diff_deg": float(abs((yaw(est)[-1] - yaw(ref_i)[-1] + 180.0) % 360.0 - 180.0)),
        "_t": t - t[0],
        "_est": est,
        "_ref": ref_i,
        "_diff": diff,
    }


def plane_axes(ref: np.ndarray) -> tuple[int, int]:
    """The two axes of the ground plane: x/y for the wheelchair (z up), x/z for KITTI/EuRoC camera frames."""
    spread = np.ptp(ref[:, :3, 3], axis=0)
    return (0, 1) if spread[2] <= min(spread[0], spread[1]) else (0, 2)


def plot(
    sequence: str, runs: dict[str, dict[str, Any]], out: Path, reference_name: str = "reference", second: dict[str, Any] | None = None
) -> tuple[str, str]:
    first = next(iter(runs.values()))
    a, b = plane_axes(first["_ref"])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(first["_ref"][:, a, 3], first["_ref"][:, b, 3], "k-", lw=2.4, label=f"{reference_name} ({first['ref_length_m']:.1f} m)")
    if second is not None:  # Second reference (wheel odometry), anchored at the same first frame.
        ax.plot(
            second["_ref"][:, a, 3],
            second["_ref"][:, b, 3],
            "-",
            color="#1a9b55",
            lw=2.0,
            label=f"wheel odometry /odom ({second['ref_length_m']:.1f} m)",
        )
    for name, m in runs.items():
        label, colour = APPROACHES[name]
        ax.plot(m["_est"][:, a, 3], m["_est"][:, b, 3], style(name), color=colour, lw=1.5, label=f"{label} (ATE {m['ate_m']:.3f} m)")
    ax.plot(0, 0, "ko")
    ax.set(title=f"{sequence}: top-down, anchored at the first frame", xlabel="xyz"[a] + " [m]", ylabel="xyz"[b] + " [m]")
    ax.axis("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    topdown = out / f"{sequence}_topdown.png"
    fig.savefig(topdown, dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for name, m in runs.items():
        label, colour = APPROACHES[name]
        ax.plot(m["_t"], m["_diff"], style(name), color=colour, label=label)
    ax.set(title=f"{sequence}: position difference to the reference (anchored, no fitting)", xlabel="time [s]", ylabel="[m]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    error = out / f"{sequence}_error.png"
    fig.savefig(error, dpi=130)
    plt.close(fig)
    return topdown.name, error.name


COLUMNS = [
    ("frames", "Frames", "{:.0f}"),
    ("failures_pct", "Tracking lost", "{:.1f} %"),
    ("fps", "Speed", "{:.1f} fps"),
    ("ate_m", "ATE (SE3)", "{:.3f} m"),
    ("rpe_m", "RPE / frame", "{:.4f} m"),
    ("end_diff_m", "End difference", "{:.3f} m"),
    ("drift_pct", "Drift", "{:.2f} %"),
    ("length_ratio", "Length ratio", "{:.3f}"),
    ("heading_diff_deg", "Heading diff", "{:.1f}°"),
    ("dynamic_rejected", "Dropped as moving", "{:.0f}"),
]


def fmt(value: float, pattern: str) -> str:
    return "—" if value is None or (isinstance(value, float) and not np.isfinite(value)) else pattern.format(value)


def summary_chart(rows: list[dict[str, Any]], out: Path, title: str) -> str | None:
    """One figure for all sequences: ATE and drift per sequence, classical next to learned (the headline proof)."""
    sequences = sorted({r["sequence"] for r in rows})
    if not sequences:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    names = [n for n in APPROACHES if any(r["approach"] == n for r in rows)]
    width = 0.8 / max(len(names), 1)
    x = np.arange(len(sequences))
    for k, (key, title) in enumerate((("ate_m", "ATE (SE3-aligned) [m]"), ("drift_pct", "End drift [% of path]"), ("fps", "Speed [frames/s]"))):
        ax = axes[k]
        for j, name in enumerate(names):
            colour = APPROACHES[name][1]
            values = [next((r[key] for r in rows if r["sequence"] == seq and r["approach"] == name), np.nan) for seq in sequences]
            bars = ax.bar(
                x + (j - (len(names) - 1) / 2) * width, values, width, color=colour, label=name, hatch="//" if name.endswith("_dynamic") else None
            )
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        ax.set_xticks(x, [s.replace("wheelchair_", "wc_") for s in sequences], rotation=20, fontsize=8)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
        if key == "ate_m":
            ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{title} (lower ATE / drift is better)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=130)
    plt.close(fig)
    return "overview.png"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/simulation"))
    parser.add_argument("--title", default="Simulation results: classical vs learned front end (same rigid-rig back end)")
    parser.add_argument("--reference", default="KITTI/EuRoC ground truth; wheel odometry `/odom` for the wheelchair bags (it slips and drifts too)")
    args = parser.parse_args()
    plots = args.results / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    md = [f"# {args.title}", ""]
    md += [f"- **{name}**: {label}" for name, (label, _) in APPROACHES.items()]
    md += [f"- Reference: {args.reference}.", ""]
    sections, rows = [], []
    for sequence_dir in sorted(d for d in args.results.iterdir() if d.is_dir() and d.name not in ("plots", "logs")):
        runs = {name: m for name in APPROACHES if (m := compare(sequence_dir / name)) is not None}
        if not runs:
            continue
        wheel_file = sequence_dir / "wheel_odom.tum"
        wheel_runs = {name: m for name in APPROACHES if (m := compare(sequence_dir / name, wheel_file)) is not None} if wheel_file.is_file() else {}
        topdown, error = plot(
            sequence_dir.name, runs, plots, "lidar odometry /Odometry" if wheel_runs else "reference", next(iter(wheel_runs.values()), None)
        )
        people_note, people_img = "", ""
        if (sequence_dir / "people.json").is_file():
            people = json.loads((sequence_dir / "people.json").read_text())
            people_note = (
                f"People in view (people mask): {people['frames_with_person']} of {people['frames']} stereo frames ({people['share_pct']} %)."
            )
            md += [people_note, ""]
            if (sequence_dir / "people.jpg").is_file():
                people_img = f'<p><img src="{sequence_dir.name}/people.jpg" style="max-width:100%"></p>'
                md += [f"![people]({sequence_dir.name}/people.jpg)", ""]
        header = "| Approach | " + " | ".join(title for _, title, _ in COLUMNS) + " |"
        md += [f"## {sequence_dir.name} (reference path {next(iter(runs.values()))['ref_length_m']:.1f} m)", ""]
        tables_html = ""
        references = [("lidar" if wheel_runs else "reference", args.reference, runs)]
        if wheel_runs:
            references.append(("wheel", "wheel odometry /odom", wheel_runs))
        for ref_key, ref_label, ref_runs in references:
            md += [f"Against {ref_label}:", "", header, "|" + "---|" * (len(COLUMNS) + 1)]
            table_rows = []
            for name, m in ref_runs.items():
                cells = [fmt(m[key], pattern) for key, _, pattern in COLUMNS]
                md.append(f"| {name} | " + " | ".join(cells) + " |")
                table_rows.append(f"<tr><td>{html.escape(APPROACHES[name][0])}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
                rows.append({"sequence": sequence_dir.name, "reference": ref_key, "approach": name, **{k: m[k] for k, _, _ in COLUMNS}})
            md.append("")
            tables_html += (
                f"<h3>Against {html.escape(ref_label)}</h3><table><tr><th>Approach</th>"
                + "".join(f"<th>{t}</th>" for _, t, _ in COLUMNS)
                + "</tr>"
                + "".join(table_rows)
                + "</table>"
            )
        md += [f"![top-down](plots/{topdown})", f"![error](plots/{error})", ""]
        sections.append(
            f"<h2>{html.escape(sequence_dir.name)}</h2>"
            + tables_html
            + f'<div class="plots"><img src="plots/{topdown}"><img src="plots/{error}"></div>'
            + (f"<p>{html.escape(people_note)}</p>" if people_note else "")
            + people_img
        )
    overview = summary_chart([r for r in rows if r["reference"] in ("lidar", "reference")], plots, args.title)
    if overview:
        header_end = md.index("", 2) + 1  # After the title and the approach list.
        md[header_end:header_end] = [f"![overview](plots/{overview})", ""]
        sections.insert(0, f'<h2>Overview</h2><div class="plots" style="grid-template-columns:1fr"><img src="plots/{overview}"></div>')
    (args.results / "report.md").write_text("\n".join(md) + "\n")
    with (args.results / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence", "reference", "approach"] + [k for k, _, _ in COLUMNS])
        writer.writeheader()
        writer.writerows(rows)
    legend = "".join(f"<li><b>{n}</b>: {html.escape(label)}</li>" for n, (label, _) in APPROACHES.items())
    (args.results / "report.html").write_text(
        "<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Simulation results</title><style>"
        "body{font:14px/1.45 system-ui,sans-serif;max-width:1200px;margin:0 auto;padding:20px 16px;color:#1d1d21;background:#f7f7f8}"
        "table{border-collapse:collapse;width:100%;background:#fff;margin:8px 0}th,td{border-bottom:1px solid #e3e3e8;padding:6px 8px;"
        "text-align:left;font-variant-numeric:tabular-nums}th{color:#6b6b76;font-weight:500;font-size:12px}"
        ".plots{display:grid;grid-template-columns:1fr 1.3fr;gap:10px}.plots img{width:100%;background:#fff;border:1px solid #e3e3e8}"
        "@media (max-width:800px){.plots{grid-template-columns:1fr}}"
        f"</style></head><body><h1>{html.escape(args.title)}</h1><p>Same rigid-rig back end (LM + "
        f"sliding-window BA). Reference: {html.escape(args.reference)}.</p><ul>{legend}</ul>" + "".join(sections) + "</body></html>"
    )
    print(f"wrote {args.results}/report.html, report.md, summary.csv, plots/")


if __name__ == "__main__":
    main()

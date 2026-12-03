"""Collect run summaries into the final report's tables (Markdown, LaTeX and CSV).

Scans ``<results>/<dataset>/<run>/summary.json`` (plus ``config.yaml`` for the rig perturbation) and writes:

* ``runs.{md,tex,csv}``: one row per (dataset, run) with accuracy, drift, consistency, rigidity monitor and speed;
* ``pivot_<metric>.{md,tex}``: runs x datasets for each headline metric, with a mean column (runs missing a dataset
  get no mean, so averages always cover the same sequences);
* ``significance.{md,tex}``: every ``results/stats/*.json`` written by ``compare_runs.py`` (pooled and per sequence).

With ``--kitti-poses`` the devkit t_rel / r_rel are computed from ``trajectory.kitti`` for ``kitti_XX`` datasets.

Usage:
    uv run python scripts/make_tables.py --results results --out results/tables --kitti-poses ~/datasets/kitti/poses
    uv run python scripts/make_tables.py --runs vo ba_gtsam loop_thumb --metrics ate_rmse_m kitti_t_rel_pct
"""

from __future__ import annotations  # Postponed evaluation of type hints.

import argparse  # CLI.
import csv  # CSV output.
import json  # Summaries.
import math  # NaN checks.
import re  # Sequence ids.
from pathlib import Path  # Paths.
from typing import Any  # Loose rows.

import yaml  # Run configs.

from metricvision.evaluation.kitti_metrics import kitti_segment_errors, load_kitti_poses  # Devkit metric.

COLUMNS: list[tuple[str, str, str]] = [  # (key, header, format)
    ("ate_rmse_m", "ATE [m]", "{:.3f}"),
    ("kitti_t_rel_pct", "t_rel [%]", "{:.2f}"),
    ("kitti_r_rel_deg_100m", "r_rel [°/100m]", "{:.2f}"),
    ("rpe_1s_trans_rmse_m", "RPE 1 s [m]", "{:.3f}"),
    ("final_position_error_pct", "end err [%]", "{:.2f}"),
    ("loop_closure_error_pct", "closure [%]", "{:.2f}"),
    ("ate_loop_rmse_m", "ATE loop [m]", "{:.3f}"),
    ("num_loops", "loops", "{:d}"),
    ("mean_nees", "NEES", "{:.1f}"),
    ("ba_mean_nees", "BA NEES", "{:.1f}"),
    ("mean_extrinsic_dev_rot_deg", "ext. dev [°]", "{:.3f}"),
    ("median_vertical_offset_px", "row off [px]", "{:.2f}"),
    ("rigidity_alarm_fraction", "alarm", "{:.2f}"),
    ("failure_rate", "fail", "{:.3f}"),
    ("fps", "FPS", "{:.1f}"),
]
DEFAULT_PIVOTS = ["ate_rmse_m", "kitti_t_rel_pct", "rpe_1s_trans_rmse_m", "mean_nees"]


def _flatten(summary: dict[str, Any], config: dict[str, Any] | None) -> dict[str, Any]:
    """Pick the table fields out of a summary."""
    errors = summary.get("errors") or {}
    loop = summary.get("errors_loop") or {}
    row: dict[str, Any] = {**{k: v for k, v in summary.items() if not isinstance(v, dict)}, **errors}
    row["ate_loop_rmse_m"] = loop.get("ate_rmse_m", float("nan"))
    row["mean_nees"] = (summary.get("consistency") or {}).get("mean_nees", float("nan"))
    row["ba_mean_nees"] = (summary.get("ba_consistency") or {}).get("mean_nees", float("nan"))
    perturbation = (config or {}).get("rig_perturbation") or {}
    row["perturbation"] = ", ".join(f"{k}={v}" for k, v in perturbation.items()) or "-"
    return row


def _kitti(run: Path, dataset: str, poses: Path | None) -> tuple[float, float]:
    """Devkit t_rel / r_rel of a KITTI run (NaN when unavailable)."""
    match = re.fullmatch(r"kitti_(\d{2})", dataset)
    if poses is None or match is None or not (run / "trajectory.kitti").exists():
        return float("nan"), float("nan")
    gt = load_kitti_poses(poses / f"{match.group(1)}.txt")
    est = load_kitti_poses(run / "trajectory.kitti")
    n = min(len(gt), len(est))
    errors = kitti_segment_errors(est[:n], gt[:n])
    return errors.translation_percent, errors.rotation_deg_per_100m


def _fmt(value: Any, spec: str) -> str:
    """Format a cell (NaN / missing -> en dash)."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    try:
        return spec.format(int(value)) if spec == "{:d}" else spec.format(float(value))
    except (TypeError, ValueError):
        return str(value)


def _write(table: list[list[str]], header: list[str], stem: Path, caption: str, text_columns: int = 2) -> None:
    """Write a table as Markdown and LaTeX (booktabs)."""
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in table]
    stem.with_suffix(".md").write_text(f"**{caption}**\n\n" + "\n".join(md) + "\n")
    esc = lambda x: x.replace("_", r"\_").replace("%", r"\%").replace("°", r"$^\circ$").replace("–", "--")  # noqa: E731
    tex = [
        r"\begin{table}[t]\centering\small",
        rf"\caption{{{esc(caption)}}}",
        r"\begin{tabular}{" + "l" * text_columns + "r" * (len(header) - text_columns) + "}",
        r"\toprule",
        " & ".join(esc(h) for h in header) + r" \\",
        r"\midrule",
        *[" & ".join(esc(c) for c in r) + r" \\" for r in table],
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    stem.with_suffix(".tex").write_text("\n".join(tex) + "\n")


def main() -> None:
    """Collect and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, help="Output folder (default: <results>/tables).")
    parser.add_argument("--runs", nargs="*", help="Run names to include, in this order (default: all).")
    parser.add_argument("--datasets", nargs="*", help="Dataset tags to include (default: all).")
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_PIVOTS, help="Metrics for the pivot tables.")
    parser.add_argument("--kitti-poses", type=Path, help="KITTI poses/ folder: adds devkit t_rel / r_rel.")
    args = parser.parse_args()
    out = args.out or args.results / "tables"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(args.results.glob("*/*/summary.json")):
        run_dir = summary_path.parent
        dataset, run = run_dir.parent.name, run_dir.name
        if (args.runs and run not in args.runs) or (args.datasets and dataset not in args.datasets):
            continue
        config_path = run_dir / "config.yaml"
        config = yaml.safe_load(config_path.read_text()) if config_path.exists() else None
        row = _flatten(json.loads(summary_path.read_text()), config)
        row["dataset"], row["run"] = dataset, run
        row["kitti_t_rel_pct"], row["kitti_r_rel_deg_100m"] = _kitti(run_dir, dataset, args.kitti_poses)
        rows.append(row)
    if not rows:
        raise SystemExit(f"no summary.json under {args.results}/<dataset>/<run>/")
    order = {name: i for i, name in enumerate(args.runs or [])}
    rows.sort(key=lambda r: (r["dataset"], order.get(r["run"], len(order)), r["run"]))
    used = [c for c in COLUMNS if any(isinstance(r.get(c[0]), (int, float)) and math.isfinite(float(r.get(c[0]))) for r in rows)]

    header = ["dataset", "run", "perturbation"] + [h for _, h, _ in used]
    table = [[r["dataset"], r["run"], r["perturbation"]] + [_fmt(r.get(k), f) for k, _, f in used] for r in rows]
    _write(table, header, out / "runs", "All runs", text_columns=3)
    with (out / "runs.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "run", "perturbation"] + [k for k, _, _ in used])
        writer.writerows([[r["dataset"], r["run"], r["perturbation"]] + [r.get(k) for k, _, _ in used] for r in rows])

    datasets = sorted({r["dataset"] for r in rows})
    runs = list(dict.fromkeys(r["run"] for r in rows))
    lookup = {(r["dataset"], r["run"]): r for r in rows}
    specs = {k: (h, f) for k, h, f in COLUMNS}
    for metric in args.metrics:
        header_name, spec = specs.get(metric, (metric, "{:.3f}"))
        pivot = []
        for run in runs:
            values = [lookup.get((d, run), {}).get(metric) for d in datasets]
            finite = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
            mean = sum(finite) / len(finite) if len(finite) == len(datasets) else float("nan")
            pivot.append([run, *[_fmt(v, spec) for v in values], _fmt(mean, spec)])
        _write(pivot, ["run", *datasets, "mean"], out / f"pivot_{metric}", f"{header_name} per sequence", text_columns=1)

    sig_rows = []
    for stats_path in sorted((args.results / "stats").glob("*.json")):
        report = json.loads(stats_path.read_text())
        labels = report.get("labels", {})
        scopes = [("pooled", report.get("pooled", {}))] + list(report.get("per_sequence", {}).items())
        for scope, metrics in scopes:
            for metric, v in metrics.items():
                sig_rows.append(
                    [
                        f"{labels.get('a', 'A')} → {labels.get('b', 'B')}",
                        scope,
                        metric,
                        _fmt(v["mean_a"], "{:.4f}"),
                        _fmt(v["mean_b"], "{:.4f}"),
                        f"{v['mean_diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]",
                        _fmt(v["rmse_ratio"], "{:.3f}"),
                        _fmt(v["p_value"], "{:.3g}"),
                        "yes" if v["significant"] else "no",
                    ]
                )
    if sig_rows:
        _write(
            sig_rows,
            ["comparison", "scope", "metric", "A", "B", "B−A [95% CI]", "RMSE B/A", "p", "sig."],
            out / "significance",
            "Paired comparisons",
            text_columns=3,
        )
    print(f"{len(rows)} runs, {len(datasets)} datasets -> {out}/ (runs, pivot_*, significance)")


if __name__ == "__main__":
    main()

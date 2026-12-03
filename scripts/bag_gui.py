"""One window for the wheelchair bags: pick a bag, replay it in rviz + dashboard, run all four variants, compare.

1. Replay: ``ros2 launch metricvision_ros vo.launch.py bag:=...`` (rviz2, dashboard with depth / people mask / VO view /
   paths, videos) at the chosen rate, on ROS_DOMAIN_ID 42 so it never mixes with the live wheelchair (domain 7).
   Saved to ``results/live/replay_<bag>_<time>/``.
2. Run all 4 variants: ``scripts/run_bag_study.sh <bag>`` (classical, classical + dynamic filtering, learned,
   learned + dynamic filtering, full speed, plus the wheel odometry and people count), into ``results/rosbags_all/``.
3. Compare: every path of that bag on one top-down plot (lidar /Odometry, wheel /odom, the 4 variants and the
   latest replay) with the difference over time and a table against the lidar and against the wheels.

Usage (repository root):
    uv run python scripts/bag_gui.py
"""

from __future__ import annotations

import csv
import json
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

import matplotlib

matplotlib.use("TkAgg")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulation_report import APPROACHES, ate_se3, path_length, read_tum, yaw  # noqa: E402

from metricvision.core.geometry import invert_pose  # noqa: E402
from metricvision.datasets.rosbag_stereo import interpolate_poses  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BAGS = ROOT / "rosbags_all"
STUDY = ROOT / "results" / "rosbags_all"
LIVE = ROOT / "results" / "live"
CALIBRATION = "configs/wheelchair/rig_640x480_20261129.yaml"
REPLAY_STYLE = {"classical": ("replay classical (live node)", "#e67e22"), "learned": ("replay learned (live node)", "#c0392b")}
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
# Where metricvision_ros may be built: the laptop dev container builds it into /opt/ros2_ws, outside the bind-mounted
# checkout (.devcontainer/laptop/devcontainer.json, README part 1); a native Humble install builds it into ros2_ws/.
WORKSPACE_SETUPS = (Path("/opt/ros2_ws/install/setup.bash"), ROOT / "ros2_ws" / "install" / "setup.bash")


def ros_setup() -> tuple[str | None, str]:
    """Shell prefix that sources ROS 2 Humble and the built metricvision_ros workspace.

    Returns:
        (prefix, problem): ``"source ... && source ... && "`` and an empty string, or None and what is missing.
    """
    if not (ROS_SETUP.parent / "bin" / "ros2").is_file():  # A real install has the ros2 CLI, not just setup files.
        return None, (
            f"ROS 2 Humble is not installed here ({ROS_SETUP.parent}/bin/ros2 not found). "
            "Replay from the laptop dev container (.devcontainer/laptop) or a machine with Humble."
        )
    workspace = next((path for path in WORKSPACE_SETUPS if path.is_file()), None)
    if workspace is None:
        return None, ("metricvision_ros is not built (no /opt/ros2_ws/install or ros2_ws/install). Build it with colcon as in README part 1.")
    return f"source {shlex.quote(str(ROS_SETUP))} && source {shlex.quote(str(workspace))} && ", ""


def evaluate(est_file: Path, ref_file: Path) -> dict[str, Any] | None:
    """Both paths anchored at the first common frame; ATE after the best rigid alignment, drift without fitting."""
    if not est_file.is_file() or not ref_file.is_file():
        return None
    try:
        t, est = read_tum(est_file)
        rt, ref = read_tum(ref_file)
    except (ValueError, IndexError):
        return None
    keep = np.concatenate([[True], np.diff(rt) > 0])
    ref_i, inside = interpolate_poses(rt[keep], list(ref[keep]), t)
    t, est = t[inside], est[inside]
    if len(t) < 2:
        return None
    est = np.array([invert_pose(est[0]) @ p for p in est])
    ref_i = np.array([invert_pose(ref_i[0]) @ p for p in ref_i])
    diff = np.linalg.norm(est[:, :3, 3] - ref_i[:, :3, 3], axis=1)
    ref_len, est_len = path_length(ref_i[:, :3, 3]), path_length(est[:, :3, 3])
    return {
        "ate": ate_se3(est, ref_i),
        "end": float(diff[-1]),
        "drift": 100.0 * float(diff[-1]) / ref_len if ref_len > 0.05 else float("nan"),
        "ratio": est_len / ref_len if ref_len > 0.05 else float("nan"),
        "heading": float(abs((yaw(est)[-1] - yaw(ref_i)[-1] + 180.0) % 360.0 - 180.0)),
        "ref_len": ref_len,
        "t": t - t[0],
        "est": est,
        "ref": ref_i,
        "diff": diff,
    }


def bag_info(bag: Path) -> str:
    try:
        info = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        seconds = info["duration"]["nanoseconds"] * 1e-9
        size = sum(f.stat().st_size for f in bag.glob("*.db3")) / 1e9
        topics = {t["topic_metadata"]["name"] for t in info["topics_with_message_count"]}
        have = [n for n in ("/Odometry", "/odom", "/livox/imu", "/livox/lidar") if n in topics]
        return f"{seconds:.0f} s, {size:.1f} GB, references: {', '.join(have) or 'none'}"
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        return f"cannot read metadata.yaml ({exc})"


def ros_env() -> dict[str, str]:
    """This process's environment without the uv virtualenv (ros2 and its nodes use the system python)."""
    env = dict(os.environ)
    venv = env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    if venv:
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not p.startswith(venv))
    env["ROS_DOMAIN_ID"] = "42"
    return env


class Job:
    """A child process in its own process group, its output lines going to a queue."""

    def __init__(self, name: str, cmd: list[str], out: queue.Queue[str], env: dict[str, str] | None = None) -> None:
        self.name = name
        self.proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True
        )
        threading.Thread(target=self._pump, args=(out,), daemon=True).start()

    def _pump(self, out: queue.Queue[str]) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            out.put(f"[{self.name}] {line.rstrip()}")
        out.put(f"[{self.name}] finished (exit code {self.proc.wait()})")

    def running(self) -> bool:
        return self.proc.poll() is None

    def stop(self) -> None:
        """Ctrl+C to the whole group (the launch then saves its report and videos), harder if it does not exit."""
        if not self.running():
            return
        pgid = os.getpgid(self.proc.pid)
        os.killpg(pgid, signal.SIGINT)

        def escalate() -> None:
            for sig, wait in ((signal.SIGTERM, 25.0), (signal.SIGKILL, 10.0)):
                try:
                    self.proc.wait(timeout=wait)
                    return
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(pgid, sig)
                    except ProcessLookupError:
                        return

        threading.Thread(target=escalate, daemon=True).start()


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.lines: queue.Queue[str] = queue.Queue()
        self.replay: Job | None = None
        self.study: Job | None = None
        self._study_refresh = False
        root.title("MetricVision bag runner")
        root.geometry("1400x900")
        root.protocol("WM_DELETE_WINDOW", self.close)

        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Bag:").pack(side="left")
        self.bag = tk.StringVar()
        bags = sorted(p.name for p in BAGS.iterdir() if (p / "metadata.yaml").is_file()) if BAGS.is_dir() else []
        box = ttk.Combobox(top, textvariable=self.bag, values=bags, state="readonly", width=28)
        box.pack(side="left", padx=6)
        box.bind("<<ComboboxSelected>>", lambda _: self.select())
        self.info = ttk.Label(top, text="")
        self.info.pack(side="left", padx=10)

        controls = ttk.Frame(root, padding=(8, 0))
        controls.pack(fill="x")
        replay = ttk.LabelFrame(controls, text="1. Replay in rviz + dashboard (live VO node)", padding=8)
        replay.pack(side="left", fill="y", padx=(0, 8))
        self.use = {name: tk.BooleanVar(value=True) for name in ("classical", "learned")}
        for name, var in self.use.items():
            ttk.Checkbutton(replay, text=name, variable=var).grid(row=0, column=list(self.use).index(name), sticky="w")
        self.mask = tk.BooleanVar(value=True)
        self.gate = tk.BooleanVar(value=False)
        ttk.Checkbutton(replay, text="people mask", variable=self.mask).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(replay, text="dynamic gate", variable=self.gate).grid(row=1, column=1, sticky="w")
        ttk.Label(replay, text="rate").grid(row=0, column=2, padx=(12, 2))
        self.rate = tk.StringVar(value="1.0")
        ttk.Combobox(replay, textvariable=self.rate, values=["0.25", "0.5", "1.0", "2.0"], width=5).grid(row=0, column=3)
        ttk.Label(replay, text="depth").grid(row=2, column=0, sticky="w")
        self.depth = tk.StringVar(value="both")
        ttk.Combobox(replay, textvariable=self.depth, values=["both", "dav2", "sgbm"], state="readonly", width=6).grid(row=2, column=1, sticky="w")
        ttk.Label(replay, text="both = stereo | Depth Anything V2", foreground="#666").grid(row=2, column=2, columnspan=2, sticky="w")
        self.replay_btn = ttk.Button(replay, text="Start replay", command=self.toggle_replay)
        self.replay_btn.grid(row=1, column=2, columnspan=2, padx=(12, 0), sticky="ew")

        study = ttk.LabelFrame(controls, text="2. All 4 variants offline (full speed, ~5-10 min)", padding=8)
        study.pack(side="left", fill="y", padx=(0, 8))
        ttk.Label(study, text="classical, classical + dynamic,\nlearned, learned + dynamic").grid(row=0, column=0, sticky="w")
        self.study_btn = ttk.Button(study, text="Run all 4", command=self.toggle_study)
        self.study_btn.grid(row=1, column=0, sticky="ew", pady=(4, 0))

        compare = ttk.LabelFrame(controls, text="3. Compare", padding=8)
        compare.pack(side="left", fill="y")
        ttk.Button(compare, text="Refresh comparison", command=self.compare).grid(row=0, column=0, sticky="ew")
        ttk.Button(compare, text="Open full report", command=self.open_report).grid(row=1, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(compare, text="Open replay folder", command=self.open_replay).grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self.status = ttk.Label(controls, text="", foreground="#555")
        self.status.pack(side="left", padx=12)

        body = ttk.PanedWindow(root, orient="vertical")
        body.pack(fill="both", expand=True, padx=8, pady=8)
        plots = ttk.Frame(body)
        self.fig = Figure(figsize=(12, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=plots)
        NavigationToolbar2Tk(self.canvas, plots).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        body.add(plots, weight=5)

        columns = ("run", "against", "ate", "drift", "end", "heading", "ratio", "lost", "fps")
        titles = ("Run", "Against", "ATE [m]", "Drift [%]", "End diff [m]", "Heading diff [°]", "Length ratio", "Tracking lost [%]", "Speed [fps]")
        table = ttk.Frame(body)
        self.table = ttk.Treeview(table, columns=columns, show="headings", height=8)
        for col, title in zip(columns, titles, strict=True):
            self.table.heading(col, text=title)
            self.table.column(col, width=320 if col == "run" else 110, anchor="w" if col in ("run", "against") else "e")
        self.table.pack(fill="both", expand=True)
        body.add(table, weight=2)

        self.log = tk.Text(body, height=8, font=("monospace", 9), bg="#111", fg="#ddd")
        body.add(self.log, weight=1)

        if bags:
            self.bag.set(bags[0])
            self.select()
        self.root.after(200, self.pump)

    # ---- helpers -------------------------------------------------------------------------------------------------
    def say(self, text: str) -> None:
        self.log.insert("end", text + "\n")
        if int(self.log.index("end-1c").split(".")[0]) > 3000:
            self.log.delete("1.0", "1000.0")
        self.log.see("end")

    def pump(self) -> None:
        try:
            while True:
                self.say(self.lines.get_nowait())
        except queue.Empty:
            pass
        replaying = self.replay is not None and self.replay.running()
        studying = self.study is not None and self.study.running()
        self.replay_btn.config(text="Stop replay (saves report)" if replaying else "Start replay")
        self.study_btn.config(text="Stop" if studying else "Run all 4")
        if self.study is not None and not studying and self._study_refresh:
            self._study_refresh = False
            self.compare()
        self.status.config(text=" | ".join(s for s in ("replay running" if replaying else "", "offline runs running" if studying else "") if s))
        self.root.after(200, self.pump)

    def bag_path(self) -> Path:
        return BAGS / self.bag.get()

    def latest_replay(self) -> Path | None:
        runs = sorted(LIVE.glob(f"replay_{self.bag.get()}_*"), key=lambda p: p.stat().st_mtime) if LIVE.is_dir() else []
        return runs[-1] if runs else None

    def select(self) -> None:
        self.info.config(text=bag_info(self.bag_path()))
        self.compare()

    # ---- actions -------------------------------------------------------------------------------------------------
    def toggle_replay(self) -> None:
        if self.replay is not None and self.replay.running():
            self.say("[gui] stopping the replay (Ctrl+C: rviz/dashboard close, report and videos are saved)")
            self.replay.stop()
            self.root.after(15000, self.compare)
            return
        approaches = [n for n, v in self.use.items() if v.get()]
        if not approaches:
            messagebox.showwarning("Replay", "Pick classical and/or learned.")
            return
        prefix, problem = ros_setup()
        if prefix is None:
            self.say(f"[gui] replay not started: {problem}")
            messagebox.showerror("Replay", problem)
            return
        out = LIVE / f"replay_{self.bag.get()}_{time.strftime('%Y%m%d_%H%M%S')}"
        launch = (
            f"ros2 launch metricvision_ros vo.launch.py bag:={shlex.quote(str(self.bag_path()))} rate:={self.rate.get()} "
            f"calibration:={CALIBRATION} approaches:={','.join(approaches)} dynamic_mask:={str(self.mask.get()).lower()} "
            f"dynamic_gate:={str(self.gate.get()).lower()} dashboard_depth:={self.depth.get()} output_dir:={shlex.quote(str(out))}"
        )
        cmd = ["bash", "-c", f"{prefix}exec {launch}"]
        self.say(f"[gui] ROS_DOMAIN_ID=42 {launch}")
        self.replay = Job("replay", cmd, self.lines, ros_env())

    def toggle_study(self) -> None:
        if self.study is not None and self.study.running():
            self.say("[gui] stopping the offline runs")
            self.study.stop()
            return
        bag = f"rosbags_all/{self.bag.get()}"
        self.say(f"[gui] scripts/run_bag_study.sh {bag}")
        self.study = Job("study", ["bash", "scripts/run_bag_study.sh", bag], self.lines)
        self._study_refresh = True

    def open_report(self) -> None:
        report = STUDY / "report.html"
        if report.is_file():
            webbrowser.open(report.as_uri())
        else:
            messagebox.showinfo("Report", "No report yet: run all 4 variants first.")

    def open_replay(self) -> None:
        run = self.latest_replay()
        if run is None:
            messagebox.showinfo("Replay", "No replay of this bag yet.")
            return
        subprocess.Popen(["xdg-open", str(run)], start_new_session=True)

    # ---- comparison ----------------------------------------------------------------------------------------------
    def compare(self) -> None:
        seq = STUDY / f"wheelchair_{self.bag.get()}"
        wheel = seq / "wheel_odom.tum"
        runs: list[tuple[str, str, str, str, Path, Path | None]] = []  # (key, label, colour, style, trajectory, run folder)
        for name, (label, colour) in APPROACHES.items():
            runs.append((name, label, colour, "--" if name.endswith("_dynamic") else "-", seq / name / "trajectory.tum", seq / name))
        replay = self.latest_replay()
        lidar_replay = replay / "data" / "lidar.tum" if replay else None
        if replay is not None:
            for name, file in (("classical", "vo.tum"), ("learned", "vo_learned.tum")):
                label, colour = REPLAY_STYLE[name]
                runs.append((f"replay_{name}", f"{label}, {replay.name}", colour, ":", replay / "data" / file, None))

        self.table.delete(*self.table.get_children())
        self.fig.clf()
        ax_top, ax_err = self.fig.add_subplot(1, 2, 1), self.fig.add_subplot(1, 2, 2)
        drawn_ref, drawn_wheel, any_run = False, False, False
        for key, label, colour, style, traj, folder in runs:
            lidar = folder / "reference.tum" if folder is not None else lidar_replay
            m = evaluate(traj, lidar) if lidar is not None else None
            if m is None:
                continue
            any_run = True
            summary: dict[str, Any] = {}
            if folder is not None and (folder / "summary.json").is_file():
                summary = json.loads((folder / "summary.json").read_text())
            elif replay is not None and (replay / "data" / ("frames.csv" if key == "replay_classical" else "frames_learned.csv")).is_file():
                summary = replay_stats(replay / "data" / ("frames.csv" if key == "replay_classical" else "frames_learned.csv"))
            lost = 100.0 * summary["num_tracking_failures"] / max(summary["num_frames"], 1) if "num_frames" in summary else float("nan")
            fps = summary.get("fps", float("nan"))
            if not drawn_ref:
                ax_top.plot(m["ref"][:, 0, 3], m["ref"][:, 1, 3], "k-", lw=2.6, label=f"lidar /Odometry ({m['ref_len']:.1f} m)")
                drawn_ref = True
            ax_top.plot(m["est"][:, 0, 3], m["est"][:, 1, 3], style, color=colour, lw=1.5, label=f"{key} (ATE {m['ate']:.2f} m)")
            ax_err.plot(m["t"], m["diff"], style, color=colour, label=key)
            self.row(label, "lidar /Odometry", m, lost, fps)
            ref_wheel = wheel if wheel.is_file() else (replay / "data" / "odom.tum" if replay else None)
            w = evaluate(traj, ref_wheel) if ref_wheel is not None else None
            if w is not None:
                if not drawn_wheel:
                    ax_top.plot(w["ref"][:, 0, 3], w["ref"][:, 1, 3], "-", color="#1a9b55", lw=2.0, label=f"wheel /odom ({w['ref_len']:.1f} m)")
                    drawn_wheel = True
                self.row(label, "wheel /odom", w, lost, fps)
        if not any_run:
            ax_top.text(0.5, 0.5, "No results for this bag yet:\nreplay it (1) or run all 4 variants (2).", ha="center", va="center")
        ax_top.plot(0, 0, "ko")
        ax_top.set(title=f"{self.bag.get()}: top-down, anchored at the first frame", xlabel="x [m]", ylabel="y [m]")
        ax_top.axis("equal")
        ax_top.grid(alpha=0.3)
        ax_err.set(title="position difference to the lidar (anchored, no fitting)", xlabel="time [s]", ylabel="[m]")
        ax_err.grid(alpha=0.3)
        if any_run:
            ax_top.legend(fontsize=7, loc="best")
            ax_err.legend(fontsize=7, loc="upper left")
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def row(self, label: str, against: str, m: dict[str, Any], lost: float, fps: float) -> None:
        def f(v: float, pattern: str) -> str:
            return pattern.format(v) if np.isfinite(v) else "—"

        self.table.insert(
            "",
            "end",
            values=(
                label,
                against,
                f(m["ate"], "{:.3f}"),
                f(m["drift"], "{:.1f}"),
                f(m["end"], "{:.2f}"),
                f(m["heading"], "{:.1f}"),
                f(m["ratio"], "{:.3f}"),
                f(lost, "{:.1f}"),
                f(fps, "{:.1f}"),
            ),
        )

    def close(self) -> None:
        jobs = [j for j in (self.replay, self.study) if j is not None and j.running()]
        if jobs and not messagebox.askyesno("Quit", "A replay or offline run is still going. Stop it and quit?"):
            return
        for job in jobs:
            job.stop()
        self.root.destroy()


def replay_stats(frames_csv: Path) -> dict[str, Any]:
    """Frames, tracking failures and speed of a live replay from its frames CSV."""
    with frames_csv.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    ok_key = next((k for k in ("tracking_ok", "ok") if k in rows[0]), None)
    ms_key = next((k for k in ("total_ms", "ms") if k in rows[0]), None)
    failures = sum(1 for r in rows if ok_key and r[ok_key] in ("0", "False", "false"))
    ms = [float(r[ms_key]) for r in rows if ms_key and r[ms_key]]
    return {"num_frames": len(rows), "num_tracking_failures": failures, "fps": 1000.0 / float(np.mean(ms)) if ms else float("nan")}


def main() -> None:
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()

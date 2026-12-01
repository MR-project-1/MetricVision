"""Estimate where the left camera sits on the wheelchair (x, y of ``body_from_left``) from live runs with turns.

The VO measures the camera's motion and reports the wheelchair base by moving it through ``body_from_left``. A wrong
camera position does not show while driving straight, but every turn swings the reported base along a wrong arc
(a 90 deg turn moves it by ~1.4x the position error). The lidar odometry (DLIO ``/Odometry``) is reported for
``base_footprint`` directly, so the camera position that makes the VO base path match it is the mounting offset
(hand-eye calibration; height z is not observable from turns about the vertical, so it is kept).

Usage (run folders of ``vo.launch.py``, with turns of 45 deg or more in both directions, lidar running):
    uv run python scripts/estimate_camera_offset.py results/live/<run1> results/live/<run2>
    uv run python scripts/estimate_camera_offset.py results/live/<run> --write configs/wheelchair/rig_640x480_live.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def read_tum_poses(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """TUM file -> stamps (N,) and poses (N, 4, 4)."""
    rows = np.loadtxt(path, ndmin=2)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
    poses[:, :3, 3] = rows[:, 1:4]
    return rows[:, 0], poses


def run_pairs(folder: Path, body_from_left: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Camera motion (from vo.tum, undoing the camera offset it was saved with) and lidar base motion, matched in time.

    Returns:
        (N, 4, 4) camera motion from the first frame, (N, 4, 4) lidar base motion, turn range in degrees.
    """
    saved = folder / "calibration" / "rig_at_start.yaml"
    x_saved = np.array(yaml.safe_load(saved.read_text())["body_from_left"]).reshape(4, 4) if saved.is_file() else body_from_left
    t_vo, vo = read_tum_poses(folder / "data" / "vo.tum")
    t_li, lidar = read_tum_poses(folder / "data" / "lidar.tum")
    keep = (t_vo >= t_li[0]) & (t_vo <= t_li[-1])
    t_vo, vo = t_vo[keep], vo[keep]
    idx = np.searchsorted(t_li, t_vo).clip(1, len(t_li) - 1)
    idx -= (t_vo - t_li[idx - 1]) < (t_li[idx] - t_vo)  # Nearest lidar pose.
    lidar = np.linalg.inv(lidar[idx][0]) @ lidar[idx]
    camera = np.linalg.inv(x_saved) @ (np.linalg.inv(vo[0]) @ vo) @ x_saved  # Independent of the offset used live.
    yaw = np.degrees(np.unwrap(Rotation.from_matrix(lidar[:, :3, :3]).as_euler("zyx")[:, 0]))
    return camera, lidar, float(yaw.max() - yaw.min())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="Live run folders (results/live/<time>).")
    parser.add_argument("--calibration", type=Path, default=Path("configs/wheelchair/rig_640x480_live.yaml"))
    parser.add_argument("--write", type=Path, help="Write the fitted x, y into this rig file (rotation and z kept).")
    args = parser.parse_args()

    rig = yaml.safe_load(args.calibration.read_text())
    x_rig = np.array(rig["body_from_left"]).reshape(4, 4)
    pairs = []
    for folder in args.runs:
        camera, lidar, turn = run_pairs(folder, x_rig)
        print(f"{folder.name}: {len(camera)} poses, turn range {turn:.0f} deg")
        if turn < 30:
            print("  little turning: the offset is weakly observable from this run")
        pairs.append((camera, lidar))

    def residuals(xy: np.ndarray) -> np.ndarray:
        x = x_rig.copy()
        x[:2, 3] = xy
        out = [((x @ cam @ np.linalg.inv(x))[:, :2, 3] - li[:, :2, 3]).ravel() for cam, li in pairs]
        return np.concatenate(out)

    before = residuals(x_rig[:2, 3]).reshape(-1, 2)
    fit = least_squares(residuals, x_rig[:2, 3], loss="huber", f_scale=0.03)
    after = residuals(fit.x).reshape(-1, 2)
    print(f"camera x, y in base: {x_rig[0, 3]:.3f}, {x_rig[1, 3]:.3f} m (rig file) -> {fit.x[0]:.3f}, {fit.x[1]:.3f} m (fit)")
    print(
        f"VO base vs lidar position error RMS: {np.sqrt((np.linalg.norm(before, axis=1) ** 2).mean()):.3f} -> "
        f"{np.sqrt((np.linalg.norm(after, axis=1) ** 2).mean()):.3f} m"
    )
    if args.write:
        target = yaml.safe_load(args.write.read_text())
        x = np.array(target["body_from_left"]).reshape(4, 4)
        x[:2, 3] = fit.x
        target["body_from_left"] = x.round(6).tolist()
        args.write.write_text(yaml.safe_dump(target, sort_keys=False, default_flow_style=None))
        print(f"wrote x, y into {args.write}")


if __name__ == "__main__":
    main()

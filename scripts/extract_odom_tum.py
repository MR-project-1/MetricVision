"""Write an odometry topic of a bag as a TUM trajectory (stamp x y z qx qy qz qw), e.g. the wheel odometry ``/odom``.

The bag study uses it to evaluate every run against a second reference besides the lidar odometry the runs were made
with (``simulation_report.py`` reads ``<results>/<sequence>/wheel_odom.tum``).

Usage:
    uv run --with rosbags python scripts/extract_odom_tum.py rosbags_all/run_static_loop \
        --topic /odom --out results/rosbags_all/wheelchair_run_static_loop/wheel_odom.tum
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from rosbags.typesys import Stores, get_typestore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--topic", default="/odom")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    con = sqlite3.connect(str(next(args.bag.glob("*.db3"))))
    topics = {name: (tid, typ) for tid, name, typ in con.execute("select id, name, type from topics")}
    if args.topic not in topics:
        raise SystemExit(f"{args.topic} is not in {args.bag}")
    tid, typ = topics[args.topic]
    lines = []
    for _, data in con.execute("select timestamp, data from messages where topic_id = ? order by timestamp", (tid,)):
        msg = typestore.deserialize_cdr(data, typ)
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        lines.append(f"{stamp:.9f} {p.x:.6f} {p.y:.6f} {p.z:.6f} {q.x:.9f} {q.y:.9f} {q.z:.9f} {q.w:.9f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"{args.bag.name}: {len(lines)} poses of {args.topic} -> {args.out}")


if __name__ == "__main__":
    main()

"""How much of a wheelchair bag has people in view: the people mask (SegFormer, as in the VO) on the left images.

Writes ``<out>/people.json`` (frames checked, frames with a person, share per frame over time) and ``people.jpg``
(the six frames with the most person in view, mask in red), so a bag study can say whether the dynamic filtering
had anything to do.

Usage:
    uv run python scripts/people_in_bag.py rosbags_all/run_human_short --config configs/wheelchair_20261129.yaml \
        --out results/rosbags_all/wheelchair_run_human_short
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from metricvision.config import ExperimentConfig
from metricvision.datasets import DATASETS
from metricvision.dynamic import MASKERS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/wheelchair_20261129.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-share", type=float, default=0.005, help="A frame 'has a person' above this masked share.")
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config).with_overrides(dataset_root=str(args.bag))
    dataset = DATASETS.create(config.dataset.name, **config.dataset.params)
    masker = MASKERS.create(config.dynamic_masker.name, **config.dynamic_masker.params)
    timeline: list[tuple[float, float]] = []
    best: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    t0 = None
    for frame in dataset:
        t0 = frame.timestamp if t0 is None else t0
        mask = masker.mask(frame.left)
        share = float(mask.mean())
        timeline.append((round(frame.timestamp - t0, 2), round(share, 4)))
        if share > args.min_share:
            best.append((share, frame.timestamp - t0, frame.left, mask))
            best = sorted(best, key=lambda b: -b[0])[:6]
    with_person = sum(1 for _, s in timeline if s > args.min_share)
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "bag": str(args.bag),
        "frames": len(timeline),
        "frames_with_person": with_person,
        "share_pct": round(100.0 * with_person / max(len(timeline), 1), 1),
        "timeline": timeline,
    }
    (args.out / "people.json").write_text(json.dumps(result) + "\n")
    if best:
        tiles = []
        for share, t, left, mask in sorted(best, key=lambda b: b[1]):
            img = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
            img[mask] = (0.45 * img[mask] + np.array([0, 0, 140])).clip(0, 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (0, 0, 255), 2)
            cv2.putText(img, f"t={t:.0f}s  {100 * share:.0f}% masked", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(cv2.resize(img, (400, 300)))
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]
        cv2.imwrite(str(args.out / "people.jpg"), np.vstack(rows))
    print(f"{args.bag.name}: {len(timeline)} stereo frames, person in view in {with_person} ({result['share_pct']} %)")


if __name__ == "__main__":
    main()

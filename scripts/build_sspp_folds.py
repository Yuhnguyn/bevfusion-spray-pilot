#!/usr/bin/env python3
"""Chia 207 scene SSPP thành 3 fold leave-speed-out (ADR-0006 D1).

Quy tắc tất định ``fold = rank(speed) mod 3 + 1`` trên 9 tốc độ 50…130 km/h đã
sort, cho ra ba bộ tốc độ test rời nhau::

    fold 1: [50, 80, 110]    fold 2: [60, 90, 120]    fold 3: [70, 100, 130]

Mỗi tốc độ có đúng 4 scene human (9 × 4 = 36) ⇒ mỗi fold test 12 scene human,
train 24. Cộng 3 fold test phủ **207 scene / 17.419 frame** không trùng.

Ghi ``data/sspp_folds.json``::

    CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \
        scripts/build_sspp_folds.py --dataset-root data/SemanticSprayDataset \
        --out data/sspp_folds.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spray.sspp_adapter import read_metadata  # noqa: E402

GROUPS = ("Crafter_dynamic", "Golf_dynamic")
SPEEDS_KMH = (50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0)
FOLDS = (1, 2, 3)
FOLD_RULE = "fold = rank(speed) mod 3 + 1 (rank 0-based trên 9 tốc độ 50..130)"


def fold_for_speed(speed_kmh: float) -> int:
    """``fold = rank(speed) mod 3 + 1`` — rule tất định của ADR-0006 D1."""

    try:
        rank = SPEEDS_KMH.index(float(speed_kmh))
    except ValueError as exc:
        raise ValueError(
            f"tốc độ {speed_kmh!r} không nằm trong 9 mốc 50..130 km/h"
        ) from exc
    return rank % 3 + 1


def speeds_for_fold(fold: int) -> list[float]:
    if fold not in FOLDS:
        raise ValueError(f"fold không hợp lệ: {fold!r}")
    return [speed for speed in SPEEDS_KMH if fold_for_speed(speed) == fold]


def build_folds(scene_rows: list[dict]) -> dict:
    """Chia ``scene_rows`` thành 3 fold leave-speed-out.

    Args:
        scene_rows: mỗi phần tử ``{"scene": str, "speed": float,
            "frames": int, "human": bool}``. Không đọc đĩa để test được.

    Returns:
        ``{"folds": [ {...}, {...}, {...} ], "rule": ...}``; mỗi fold có
        ``test``/``train`` với ``scenes``, ``human_scenes``, ``frames``,
        và ``test`` thêm ``speeds``.
    """

    folds = []
    for fold in FOLDS:
        held = set(speeds_for_fold(fold))
        test_rows = [row for row in scene_rows if row["speed"] in held]
        train_rows = [row for row in scene_rows if row["speed"] not in held]
        folds.append(
            {
                "fold": fold,
                "test": {
                    "speeds": sorted(held),
                    "scenes": [row["scene"] for row in test_rows],
                    "human_scenes": [
                        row["scene"] for row in test_rows if row["human"]
                    ],
                    "frames": sum(row["frames"] for row in test_rows),
                },
                "train": {
                    "scenes": [row["scene"] for row in train_rows],
                    "human_scenes": [
                        row["scene"] for row in train_rows if row["human"]
                    ],
                    "frames": sum(row["frames"] for row in train_rows),
                },
            }
        )
    return {
        "rule": FOLD_RULE,
        "speeds_kmh": list(SPEEDS_KMH),
        "folds": folds,
    }


def read_scene_rows(dataset_root: Path) -> list[dict]:
    """Đọc 207 scene: ``speed`` từ metadata, ``frames`` từ ``velodyne/``."""

    rows: list[dict] = []
    for group in GROUPS:
        group_dir = dataset_root / group
        if not group_dir.is_dir():
            raise FileNotFoundError(f"thiếu group: {group_dir}")
        for scene_dir in sorted(group_dir.iterdir(), key=lambda p: p.name):
            if not scene_dir.is_dir():
                continue
            metadata_row = read_metadata(scene_dir / "metadata.txt")
            speed = float(round(float(metadata_row["object_velocity"])))
            frames = len(list((scene_dir / "velodyne").glob("*.bin")))
            human = (scene_dir / "object_labels" / "lidar").is_dir()
            rows.append(
                {
                    "scene": f"{group}/{scene_dir.name}",
                    "speed": speed,
                    "frames": frames,
                    "human": human,
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chia 207 scene SSPP thành 3 fold leave-speed-out."
    )
    parser.add_argument(
        "--dataset-root", default=str(REPO / "data" / "SemanticSprayDataset")
    )
    parser.add_argument("--out", default=str(REPO / "data" / "sspp_folds.json"))
    args = parser.parse_args(argv)

    rows = read_scene_rows(Path(args.dataset_root))
    folds = build_folds(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(folds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    test_scenes = sum(len(fold["test"]["scenes"]) for fold in folds["folds"])
    test_frames = sum(fold["test"]["frames"] for fold in folds["folds"])
    print(
        f"SSPP_FOLDS folds={len(folds['folds'])} test_scenes={test_scenes} "
        f"test_frames={test_frames}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Test cho ``scripts/build_sspp_folds.py`` — fold leave-speed-out, không đọc đĩa.

Fixture ``scene_rows`` dựng từ **số đã đếm trên đĩa**: 207 scene, 17.419 frame,
36 scene human (2.587 frame), mỗi tốc độ đúng 4 scene human. Nhờ vậy test khẳng
định đúng con số thật mà không cần ``data/``.
"""

import pytest

from scripts.build_sspp_folds import build_folds

# (tốc độ): (số scene, tổng frame, frame human) — đếm trên 207 scene SSPP.
INVENTORY = {
    50: (24, 2844, 374),
    60: (24, 2107, 319),
    70: (24, 1981, 304),
    80: (20, 1650, 307),
    90: (19, 1347, 332),
    100: (24, 1564, 256),
    110: (24, 2213, 205),
    120: (24, 1884, 242),
    130: (24, 1829, 248),
}
HUMAN_SCENES_PER_SPEED = 4


def _split(total, parts):
    """Chia ``total`` thành ``parts`` số nguyên gần đều, tổng giữ nguyên."""

    base = total // parts
    remainder = total % parts
    return [base + (1 if index < remainder else 0) for index in range(parts)]


@pytest.fixture(scope="module")
def scene_rows():
    rows = []
    for speed, (n_scene, n_frame, human_frames) in INVENTORY.items():
        human_counts = _split(human_frames, HUMAN_SCENES_PER_SPEED)
        other_counts = _split(
            n_frame - human_frames, n_scene - HUMAN_SCENES_PER_SPEED
        )
        for position in range(HUMAN_SCENES_PER_SPEED):
            rows.append(
                {
                    "scene": f"Golf_dynamic/h{speed:03d}_{position}",
                    "speed": float(speed),
                    "frames": human_counts[position],
                    "human": True,
                }
            )
        for position in range(n_scene - HUMAN_SCENES_PER_SPEED):
            rows.append(
                {
                    "scene": f"Golf_dynamic/p{speed:03d}_{position}",
                    "speed": float(speed),
                    "frames": other_counts[position],
                    "human": False,
                }
            )
    return rows


def test_folds_are_disjoint_and_cover_every_scene(scene_rows):
    folds = build_folds(scene_rows)
    assert len(folds["folds"]) == 3
    test_scenes = [s for fold in folds["folds"] for s in fold["test"]["scenes"]]
    assert len(test_scenes) == len(set(test_scenes)) == 207
    assert sum(f["test"]["frames"] for f in folds["folds"]) == 17_419


def test_each_fold_keeps_24_human_train_scenes(scene_rows):
    folds = build_folds(scene_rows)
    for fold in folds["folds"]:
        assert len(fold["train"]["human_scenes"]) == 24
        assert len(fold["test"]["human_scenes"]) == 12


def test_test_speeds_match_the_ranking_rule(scene_rows):
    folds = build_folds(scene_rows)
    assert [f["test"]["speeds"] for f in folds["folds"]] == [
        [50.0, 80.0, 110.0],
        [60.0, 90.0, 120.0],
        [70.0, 100.0, 130.0],
    ]

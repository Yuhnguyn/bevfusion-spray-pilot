"""Pseudo box từ ``label == 1``: gate phải loại frame rác, và box phải khớp human."""

import numpy as np
import pytest

from scripts.build_sspp_pseudo_boxes import (
    CLASS_CONSTANTS,
    build_pseudo_box,
    vehicle_class_for_scene,
)

CAR = CLASS_CONSTANTS["Car"]


def _vehicle_cloud(n=300, rear_x=20.0, seed=0):
    """Đám điểm thân xe: mặt sau ở ``rear_x``, dài 4,25, rộng 2,02."""
    rng = np.random.default_rng(seed)
    x = rear_x + rng.uniform(0.0, 4.25, n)
    y = rng.normal(0.0, 0.45, n)
    z = rng.uniform(-0.35, 1.05, n)
    return np.column_stack([x, y, z])


def test_pseudo_box_matches_a_clean_vehicle_cloud():
    points = _vehicle_cloud()
    labels = np.ones(len(points), dtype=np.uint32)
    road = np.column_stack(
        [
            np.random.default_rng(9).uniform(4, 30, 400),
            np.random.default_rng(8).uniform(-2, 2, 400),
            np.full(400, -0.40),
        ]
    )
    box = build_pseudo_box(points, labels, "Car", road_points=road)
    assert box is not None
    assert box.shape == (1, 9)
    assert box[0, 3] == pytest.approx(CAR["size_x"], abs=1e-6)  # dài 4,2503
    assert box[0, 4] == pytest.approx(CAR["size_y"], abs=1e-6)  # rộng 2,0215
    assert box[0, 5] == pytest.approx(CAR["size_z"], abs=1e-6)  # cao 1,5006
    assert box[0, 6] == 0.0  # yaw = 0
    # đáy box lấy từ mặt đường, không từ điểm thấp nhất của thân xe
    assert box[0, 2] == pytest.approx(-0.40, abs=0.20)


def test_gate_rejects_a_spray_dominated_cluster():
    rng = np.random.default_rng(3)
    spray = np.column_stack(
        [
            rng.uniform(5, 15, 500),
            rng.normal(0, 1.5, 500),
            rng.uniform(-0.3, 1.6, 500),
        ]
    )
    vehicle = _vehicle_cloud(n=40)
    points = np.vstack([spray, vehicle])
    labels = np.concatenate(
        [
            np.ones(len(spray), dtype=np.uint32),
            np.ones(len(vehicle), dtype=np.uint32),
        ]
    )
    assert build_pseudo_box(points, labels, "Car", road_points=None) is None


def test_too_few_points_returns_none():
    points = _vehicle_cloud(n=5)
    labels = np.ones(5, dtype=np.uint32)
    assert build_pseudo_box(points, labels, "Car", road_points=None) is None


def test_van_uses_the_crafter_constants():
    assert CLASS_CONSTANTS["Van"]["size_x"] == 6.8288
    points = _vehicle_cloud()
    labels = np.ones(len(points), dtype=np.uint32)
    box = build_pseudo_box(points, labels, "Van", road_points=None)
    assert box is not None
    assert box[0, 3] == pytest.approx(6.8288, abs=1e-4)


def _write_metadata(scene_dir, object_name):
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "metadata.txt").write_text(
        "file_name,object_name,object_velocity,ego_velocity\n"
        f"scene.bag,{object_name},60,60\n",
        encoding="utf-8",
    )
    return scene_dir


def test_vehicle_class_comes_from_metadata_not_the_folder_name(tmp_path):
    crafter = _write_metadata(tmp_path / "Golf_dynamic" / "looks_like_golf", "Crafter")
    golf = _write_metadata(tmp_path / "Crafter_dynamic" / "looks_like_crafter", "Golf")

    assert vehicle_class_for_scene(crafter) == "Van"
    assert vehicle_class_for_scene(golf) == "Car"


def test_unknown_object_name_raises(tmp_path):
    scene_dir = _write_metadata(tmp_path / "Golf_dynamic" / "0000_scene", "Unimog")

    with pytest.raises(ValueError) as excinfo:
        vehicle_class_for_scene(scene_dir)
    assert "Unimog" in str(excinfo.value)
    assert "0000_scene" in str(excinfo.value)

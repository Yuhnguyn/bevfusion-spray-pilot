"""Ticket 06 — nuScenes boxes into the plume generator's convention.

Two conventions differ and mixing them sprays the plume into the car body:

    nuScenes / mmdet3d  (x, y, z_CENTRE, w, l, h, yaw)
    generator           (x, y, z_BOTTOM, length, width, height, yaw, vx, vy)

``nuscenes_box_to_plume`` moves ``z`` to the box bottom and swaps ``w``/``l``;
``select_lead_box`` keeps the nearest vehicle ahead; ``sample_augmented_speed_kmh``
draws one measured speed per scene; ``build_nuscenes_context`` assembles the
``PlumeContext`` and the paper vehicle class the generator understands.
"""

import numpy as np
import pytest

from spray.nuscenes_context import (
    MEASURED_SPEEDS_KMH,
    build_nuscenes_context,
    explain_lead_selection,
    generator_vehicle_class,
    nuscenes_boxes_to_plume,
    sample_augmented_speed_kmh,
    select_lead_box,
)
from spray.plume import cluster_visible_target_for_speed

# 4,60 m long along yaw, 1,90 m wide, 1,75 m tall, centre at 1,175 m
# => box bottom 0,300 m.
NU_BOX = np.array([[10.0, 0.0, 1.175, 1.90, 4.60, 1.75, 0.25]], np.float32)
VELOCITY = np.array([[12.0, 1.0]], np.float32)

INFO = {
    "scene_token": "scene-0001",
    "timestamp": 1533151603547590,
    "ego2global_translation": [0.0, 0.0, 0.0],
    "ego2global_rotation": [1.0, 0.0, 0.0, 0.0],
    "lidar2ego_translation": [0.0, 0.0, 1.84],
    "lidar2ego_rotation": [1.0, 0.0, 0.0, 0.0],
    "gt_boxes": NU_BOX,
    "gt_velocity": VELOCITY,
    "gt_names": np.array(["car"]),
}


def _plume_box(x, y=0.0, length=4.6):
    return np.array([x, y, 0.3, length, 1.9, 1.75, 0.0, 0.0, 0.0], np.float32)


# --------------------------------------------------------------------------
# Group A — convention conversion (8 tests)
# --------------------------------------------------------------------------


def test_z_is_bottom_not_centre():
    out = nuscenes_boxes_to_plume(NU_BOX, VELOCITY, np.array(["car"]))

    assert out.shape == (1, 9)
    assert out[0, 2] == pytest.approx(1.175 - 1.75 / 2.0)


def test_length_slot_holds_the_long_side():
    out = nuscenes_boxes_to_plume(NU_BOX, VELOCITY, np.array(["car"]))

    assert out[0, 3] == pytest.approx(4.60)
    assert out[0, 4] == pytest.approx(1.90)


def test_yaw_and_velocity_are_carried_through():
    out = nuscenes_boxes_to_plume(NU_BOX, VELOCITY, np.array(["car"]))

    assert out[0, 6] == pytest.approx(0.25)
    assert out[0, 7] == pytest.approx(12.0)
    assert out[0, 8] == pytest.approx(1.0)


def test_empty_input_is_empty_output():
    out = nuscenes_boxes_to_plume(np.zeros((0, 7)), None, np.array([], dtype="<U1"))

    assert out.shape == (0, 9)


def test_velocity_may_be_missing():
    out = nuscenes_boxes_to_plume(NU_BOX, None, np.array(["car"]))

    assert out.shape == (1, 9)
    assert out[0, 7] == pytest.approx(0.0)
    assert out[0, 8] == pytest.approx(0.0)


def test_only_vehicle_classes_spray():
    boxes = np.repeat(NU_BOX, 3, axis=0)
    names = np.array(["car", "pedestrian", "truck"])

    out = nuscenes_boxes_to_plume(boxes, np.zeros((3, 2), np.float32), names)

    assert out.shape == (2, 9)


def test_velocity_is_filtered_with_the_boxes():
    boxes = np.repeat(NU_BOX, 2, axis=0)
    names = np.array(["car", "bicycle"])
    velocity = np.array([[12.0, 1.0], [5.0, 0.0]], np.float32)

    out = nuscenes_boxes_to_plume(boxes, velocity, names)

    assert out.shape == (1, 9)
    assert out[0, 7] == pytest.approx(12.0)


def test_none_keeps_every_box():
    boxes = np.repeat(NU_BOX, 2, axis=0)
    names = np.array(["car", "pedestrian"])
    velocity = np.zeros((2, 2), np.float32)

    out = nuscenes_boxes_to_plume(
        boxes, velocity, names, plume_classes=None
    )

    assert out.shape == (2, 9)


# --------------------------------------------------------------------------
# Group B — input errors (3 tests)
# --------------------------------------------------------------------------


def test_unknown_class_never_reaches_the_generator():
    out = nuscenes_boxes_to_plume(NU_BOX, VELOCITY, np.array(["pedestrian"]))

    assert out.shape == (0, 9)


def test_missing_names_with_default_filter_raises():
    with pytest.raises(ValueError, match="gt_names is required"):
        nuscenes_boxes_to_plume(NU_BOX, VELOCITY, None)


def test_velocity_row_count_mismatch_raises():
    boxes = np.repeat(NU_BOX, 2, axis=0)
    velocity = np.zeros((1, 2), np.float32)
    names = np.array(["car", "car"])

    with pytest.raises(ValueError):
        nuscenes_boxes_to_plume(boxes, velocity, names)


# --------------------------------------------------------------------------
# Group C — lead box selection (5 tests)
# --------------------------------------------------------------------------


def test_lead_box_is_the_nearest_vehicle_ahead():
    boxes = np.stack([_plume_box(30.0), _plume_box(12.0), _plume_box(45.0)])

    out = select_lead_box(boxes)

    assert out.shape == (1, 9)
    assert out[0, 0] == pytest.approx(12.0)


def test_no_lead_box_when_every_vehicle_is_behind_the_ego():
    boxes = np.stack([_plume_box(-8.0), _plume_box(-25.0)])

    out = select_lead_box(boxes)

    assert out.shape == (0, 9)


def test_no_lead_box_beyond_the_generator_range():
    out = select_lead_box(np.stack([_plume_box(62.0)]))

    assert out.shape == (0, 9)


def test_no_lead_box_in_another_lane():
    out = select_lead_box(np.stack([_plume_box(20.0, y=7.5)]))

    assert out.shape == (0, 9)


def test_tie_breaks_toward_the_ego_lane():
    boxes = np.stack([_plume_box(20.0, y=3.0), _plume_box(20.0, y=-0.5)])

    out = select_lead_box(boxes)

    assert out.shape == (1, 9)
    assert out[0, 1] == pytest.approx(-0.5)


# --------------------------------------------------------------------------
# Group D — speed sampling and context (4 tests)
# --------------------------------------------------------------------------


def test_speed_draw_is_deterministic_and_in_the_measured_domain():
    first = sample_augmented_speed_kmh("scene-0001", 0, 0)
    second = sample_augmented_speed_kmh("scene-0001", 0, 0)

    assert first == second
    assert first in MEASURED_SPEEDS_KMH
    assert 50 <= first <= 130


def test_every_draw_lands_on_a_measured_speed_and_uses_more_than_one():
    draws = {sample_augmented_speed_kmh(f"scene-{i:04d}") for i in range(200)}

    assert draws <= set(MEASURED_SPEEDS_KMH)
    assert len(draws) >= 7


def test_context_carries_sampled_speed_not_ego_speed():
    expected = sample_augmented_speed_kmh("scene-0001", 0, 0)

    context, boxes, _ = build_nuscenes_context(
        INFO, frame_index=0, road_z_m=-1.84
    )

    assert context.ego_speed_mps == pytest.approx(expected / 3.6)
    assert context.object_speed_mps == pytest.approx(expected / 3.6)
    assert context.road_z_m == pytest.approx(-1.84)
    assert boxes.shape == (1, 9)
    assert 0.0 < context.wfh_mm <= 1.2


def test_road_z_is_not_guessed():
    low, _, _ = build_nuscenes_context(INFO, frame_index=0, road_z_m=-1.5)
    high, _, _ = build_nuscenes_context(INFO, frame_index=0, road_z_m=-2.0)

    assert low.road_z_m == pytest.approx(-1.5)
    assert high.road_z_m == pytest.approx(-2.0)


def test_car_maps_to_golf_and_truck_maps_to_crafter():
    assert generator_vehicle_class("car") == "golf"
    assert generator_vehicle_class("truck") == "crafter"
    assert generator_vehicle_class("pedestrian") == "crafter"


def test_context_returns_a_class_the_generator_accepts():
    info = dict(INFO, gt_names=np.array(["car"]))

    _, _, vehicle_class = build_nuscenes_context(
        info, frame_index=0, road_z_m=-1.84
    )

    assert vehicle_class == "golf"
    cluster_visible_target_for_speed(100.0, vehicle_class)


# --------------------------------------------------------------------------
# Group E — vehicle_class follows the SELECTED box, not the first one
# --------------------------------------------------------------------------


def test_vehicle_class_follows_the_lead_box_not_the_first_box():
    """Xe tải ở xa, xe con ở gần ⇒ chọn xe con ⇒ bảng cụm phải là ``golf``.

    Lấy ``gt_names[0]`` (truck ⇒ ``crafter``) sẽ dùng bảng Crafter cho plume
    của một chiếc sedan — bảng đó nặng hơn 1,3–1,5× (35,86 vs 22,56 cụm/frame
    ở 100 km/h), nên mọi scene có thứ tự box "tải trước, con sau" đều thừa cụm.
    """
    boxes = np.array(
        [
            [30.0, 0.0, 1.4, 2.5, 9.0, 2.8, 0.0],  # truck, xa
            [12.0, 0.0, 1.1, 1.9, 4.6, 1.75, 0.0],  # car, gần
        ],
        np.float32,
    )
    info = dict(
        INFO,
        gt_boxes=boxes,
        gt_velocity=np.array([[15.0, 0.0], [12.0, 0.0]], np.float32),
        gt_names=np.array(["truck", "car"]),
    )

    _, lead, vehicle_class = build_nuscenes_context(
        info, frame_index=0, road_z_m=-1.84
    )

    assert lead.shape == (1, 9)
    assert lead[0, 0] == pytest.approx(12.0)  # xe con ở gần
    assert vehicle_class == "golf"


def test_vehicle_class_follows_the_lead_box_when_only_a_truck_is_present():
    boxes = np.array([[30.0, 0.0, 1.4, 2.5, 9.0, 2.8, 0.0]], np.float32)
    info = dict(
        INFO,
        gt_boxes=boxes,
        gt_velocity=np.array([[15.0, 0.0]], np.float32),
        gt_names=np.array(["truck"]),
    )

    _, _, vehicle_class = build_nuscenes_context(
        info, frame_index=0, road_z_m=-1.84
    )

    assert vehicle_class == "crafter"


def test_context_without_lead_box_uses_the_generator_default_class():
    info = dict(
        INFO,
        gt_boxes=np.zeros((0, 7), np.float32),
        gt_velocity=np.zeros((0, 2), np.float32),
        gt_names=np.array([], dtype="<U1"),
    )

    context, lead, vehicle_class = build_nuscenes_context(
        info, frame_index=0, road_z_m=-1.84
    )

    assert lead.shape == (0, 9)
    assert vehicle_class == "crafter"  # mặc định của generator, không dùng tới
    assert context.boxes is not None and context.boxes.shape == (0, 9)


# --------------------------------------------------------------------------
# Group F — input shapes that would otherwise crash late
# --------------------------------------------------------------------------


def test_one_dimensional_input_raises_value_error():
    """``boxes[0]`` truyền nhầm vào thay vì ``boxes`` ⇒ lỗi rõ, không IndexError.

    ``IndexError: too many indices for array`` không nói gì về nguyên nhân và
    sẽ nổ ở giữa dataloader; ``ValueError`` nêu shape thật thì sửa được ngay.
    """
    with pytest.raises(ValueError, match="must have shape"):
        select_lead_box(np.zeros(9))

    with pytest.raises(ValueError, match="must have shape"):
        nuscenes_boxes_to_plume(np.zeros(7), None, plume_classes=None)


def test_select_lead_box_rejects_wrong_column_count():
    with pytest.raises(ValueError, match="must have shape"):
        select_lead_box(np.zeros((2, 7)))  # 7 cột là box nuScenes, chưa đổi


# --------------------------------------------------------------------------
# Group G — lý do loại xe dẫn, cho marker PLUME_LEAD của builder cache
# --------------------------------------------------------------------------


def test_explain_counts_sum_to_the_input():
    boxes = np.array(
        [_plume_box(-5.0), _plume_box(70.0), _plume_box(20.0, y=9.0), _plume_box(15.0)],
        dtype=np.float64,
    )

    counts = explain_lead_selection(boxes)

    assert counts == {
        "no_box": 0,
        "behind": 1,
        "too_far": 1,
        "off_lane": 1,
        "selected": 1,
    }
    assert sum(counts.values()) == boxes.shape[0]


def test_explain_reports_no_box_for_empty_input():
    counts = explain_lead_selection(np.zeros((0, 9)))

    assert counts["no_box"] == 1
    assert counts["behind"] == 0
    assert counts["too_far"] == 0
    assert counts["off_lane"] == 0
    assert counts["selected"] == 0


"""nuScenes ``info`` dicts into the plume generator's box convention.

Two box conventions meet here and mixing them sprays the plume into the car
body without raising anything:

    nuScenes / mmdet3d   [x, y, z_CENTRE, w, l, h, yaw]            (7 columns)
    plume generator      [x, y, z_BOTTOM, length, width, height, yaw, vx, vy]

``mit/bevfusion/tools/data_converter/nuscenes_converter.py:250`` builds
``dims`` from ``b.wlh`` (slot 3 = width, slot 4 = length) and
``nuscenes_dataset.py:137`` uses ``box_type_3d="LiDAR"``, which reads them the
same way.  ``spray/plume.py`` expects the adapter convention
(``spray/sspp_adapter.py``): bottom instead of centre, length before width.

The generator also only knows the paper's two reference vehicles (``crafter``,
``golf``); nuScenes class names must be filtered and mapped before they reach
it.  Urban nuScenes drives far below the generator's 50 km/h calibration start,
so the speed is drawn from the measured table once per scene instead of read
from the ego pose.
"""

from __future__ import annotations

import hashlib

import numpy as np

from spray.plume_context import PlumeContext, sample_wfh_mm

# Measured speeds of the generator's cluster table (``spray/plume.py``); each
# entry has a real clusters-per-frame number behind it, so the draw is discrete
# and never lands on an unmeasured value such as 87 km/h.
MEASURED_SPEEDS_KMH: tuple[float, ...] = (
    50.0,
    60.0,
    70.0,
    80.0,
    90.0,
    100.0,
    110.0,
    120.0,
    130.0,
)

# Only these two nuScenes classes have wheels and a measured spray table.
DEFAULT_PLUME_CLASSES: tuple[str, ...] = ("car", "truck")

# Ánh xạ lớp nuScenes -> lớp tham chiếu của paper. Chỉ hai lớp này có bảng cụm đo được.
# Bảng `golf` nhẹ hơn `crafter` ~1,3–1,5× (docs/measurements/sspp-cluster-size-distribution.md),
# nên chọn theo kích thước xe chứ không mặc định một lớp.
VEHICLE_CLASS_BY_NAME: dict[str, str] = {
    "car": "golf",  # sedan/hatchback — gần VW Golf
    "truck": "crafter",  # xe tải — gần VW Crafter
}

# Số cột box theo quy ước generator — xem ``docs/pipeline-map.md``.
PLUME_BOX_DIM = 9  # [x, y, z_đáy, dài, rộng, cao, yaw, vx, vy]


def nuscenes_boxes_to_plume(
    gt_boxes,
    gt_velocity=None,
    gt_names=None,
    plume_classes=DEFAULT_PLUME_CLASSES,
) -> np.ndarray:
    """Convert nuScenes 7-column boxes to the generator's 9-column layout.

    Two fixes at once: ``z`` moves from the box centre to its bottom
    (``z - h/2``) and ``w``/``l`` are swapped, because nuScenes stores ``wlh``
    while the generator reads length first.  A box that misses the swap is
    simply rotated 90 degrees — no error, just spray in the wrong place.

    ``plume_classes`` filters by ``gt_names``; ``None`` keeps every box (tests
    and probes).  Returns ``(M, 9)`` float32, empty input gives ``(0, 9)``.
    """
    if gt_boxes is None:
        return np.zeros((0, 9), dtype=np.float32)

    boxes = np.asarray(gt_boxes, dtype=np.float32)
    if boxes.size == 0:
        return np.zeros((0, 9), dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] < 7:
        raise ValueError(
            f"gt_boxes must have shape (M, >=7) in the nuScenes wlh convention, "
            f"got {boxes.shape}"
        )

    if plume_classes is not None and gt_names is None:
        raise ValueError(
            "gt_names is required when plume_classes is not None"
        )

    names = None
    if gt_names is not None:
        names = np.asarray(gt_names)
        if names.shape[0] != boxes.shape[0]:
            raise ValueError(
                f"gt_names has {names.shape[0]} rows, gt_boxes has "
                f"{boxes.shape[0]}"
            )

    velocity = None
    if gt_velocity is not None:
        velocity = np.asarray(gt_velocity, dtype=np.float32)
        if velocity.ndim != 2 or velocity.shape[1] < 2:
            raise ValueError(
                f"gt_velocity must have shape (M, >=2), got {velocity.shape}"
            )
        if velocity.shape[0] != boxes.shape[0]:
            raise ValueError(
                f"gt_velocity has {velocity.shape[0]} rows, gt_boxes has "
                f"{boxes.shape[0]}"
            )

    if boxes.shape[0] == 0:
        return np.zeros((0, 9), dtype=np.float32)

    if plume_classes is None:
        keep = np.arange(boxes.shape[0])
    else:
        keep = _plume_class_indices(names, plume_classes)

    selected = boxes[keep]
    out = np.zeros((selected.shape[0], 9), dtype=np.float32)
    out[:, 0] = selected[:, 0]
    out[:, 1] = selected[:, 1]
    out[:, 2] = selected[:, 2] - selected[:, 5] / 2.0
    out[:, 3] = selected[:, 4]
    out[:, 4] = selected[:, 3]
    out[:, 5] = selected[:, 5]
    out[:, 6] = selected[:, 6]
    if velocity is not None:
        out[:, 7:9] = velocity[keep][:, :2]
    return out


def select_lead_box(
    boxes,
    max_range_m: float = 50.0,
    max_lateral_m: float = 5.0,
    ahead_only: bool = True,
) -> np.ndarray:
    """Keep the nearest vehicle ahead inside the paper's spray filter region.

    Three filters, all in the ego LiDAR frame:

    - ``ahead_only``: ``x > 0`` — paper A §III-B "spray filter region behind
      the vehicle", so a box behind the ego cannot be the emitter.
    - ``max_range_m``: ``x <= 50`` — matches ``PlumeStateConfig.max_range_m``.
    - ``max_lateral_m``: ``|y| <= 5`` — half the A3-V measurement region width.

    Nearest is smallest ``x``; ties go to the smaller ``|y|`` (the ego lane).
    Returns one row or ``(0, 9)``.

    ``Note``: input must already be 2-D ``(M, 9)``. Passing ``boxes[0]``
    instead of ``boxes`` raises ``ValueError`` with the shape rather than an
    ``IndexError`` from deep inside the dataloader.
    """
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 9), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 9:
        raise ValueError(
            f"boxes must have shape (M, 9) in the generator convention, "
            f"got {arr.shape}"
        )

    index = _lead_index(arr, max_range_m, max_lateral_m, ahead_only)
    if index is None:
        return np.zeros((0, 9), dtype=np.float32)
    return arr[index : index + 1].copy()


def explain_lead_selection(
    boxes: np.ndarray,
    *,
    max_range_m: float = 50.0,
    max_lateral_m: float = 5.0,
    ahead_only: bool = True,
) -> dict[str, int]:
    """Đếm lý do loại, dùng cho log/census. Cùng điều kiện với ``select_lead_box``.

    Thứ tự lọc khớp ``_lead_index``: phía sau → quá xa → lệch làn. ``selected``
    là 1 nếu có ít nhất một box qua hết ba cửa, ngược lại 0.
    """
    if boxes is None or np.asarray(boxes).size == 0:
        return {"no_box": 1, "behind": 0, "too_far": 0, "off_lane": 0, "selected": 0}
    array = np.asarray(boxes, dtype=np.float64).reshape(-1, PLUME_BOX_DIM)
    if ahead_only:
        behind = int((array[:, 0] <= 0.0).sum())
        ahead = array[array[:, 0] > 0.0]
    else:
        behind = 0
        ahead = array
    too_far = int((ahead[:, 0] > max_range_m).sum())
    near = ahead[ahead[:, 0] <= max_range_m]
    off_lane = int((np.abs(near[:, 1]) > max_lateral_m).sum())
    return {
        "no_box": 0,
        "behind": behind,
        "too_far": too_far,
        "off_lane": off_lane,
        "selected": 1 if len(near) - off_lane > 0 else 0,
    }


def sample_augmented_speed_kmh(
    scene_token: str, epoch: int = 0, base_seed: int = 0
) -> float:
    """Draw one measured speed (km/h) per scene, reproducibly.

    The detector input carries no velocity, so the plume may use any speed in
    the paper's calibration domain.  The draw is discrete over
    ``MEASURED_SPEEDS_KMH`` because each entry has a measured clusters-per-frame
    count behind it.  It is drawn per scene, not per frame, so a plume cohort
    does not change speed and lifetime every frame.

    Seeded from ``(scene_token, epoch, base_seed)`` with ``hashlib``: ``hash()``
    re-randomises per process and would break reproducibility.
    """
    payload = f"speed:{scene_token}:{int(epoch)}:{int(base_seed)}"
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    index = int.from_bytes(digest, "little") % len(MEASURED_SPEEDS_KMH)
    return float(MEASURED_SPEEDS_KMH[index])


def generator_vehicle_class(gt_name: str, default: str = "crafter") -> str:
    """Lớp xe tham chiếu của paper cho một tên lớp nuScenes.

    Trả ``"golf"`` cho ``car``, ``"crafter"`` cho ``truck``; tên lạ rơi về ``default``.
    Không raise: hàm này chỉ chọn BẢNG cụm, không phải cổng lọc lớp
    (việc lọc đã làm ở :func:`nuscenes_boxes_to_plume`).
    """
    return VEHICLE_CLASS_BY_NAME.get(str(gt_name).lower(), default)


def scene_token_for(info: dict, scene_map: dict | None = None) -> str:
    """Scene token của một info nuScenes, hoặc raise nếu không suy được.

    ``nuscenes_infos_*.pkl`` do ``tools/create_data.py`` sinh ra KHÔNG chứa
    ``scene_token`` — vendor converter chỉ dùng nó làm biến cục bộ
    (``nuscenes_converter.py:138``) rồi bỏ. Không được lặng lẽ rơi về ``token``:
    mỗi frame sẽ thành một scene riêng, ``PlumeState`` reset mỗi frame, mật độ
    plume sụp mà không có lỗi nào.

    ``scene_map`` (dict ``token -> scene_token``) vá phần thiếu mà không phải
    sửa vendor converter.
    """
    scene_token = info.get("scene_token")
    if scene_token:
        return str(scene_token)
    token = info.get("token")
    if scene_map is not None and token is not None:
        mapped = scene_map.get(token)
        if mapped:
            return str(mapped)
    raise KeyError(
        f"info {token!r} has no 'scene_token'. nuScenes infos from the "
        "vendor converter omit it; regenerate with the scene token attached, or "
        "pass --scene-map <pkl> mapping token -> scene_token"
    )


def build_nuscenes_context(
    info: dict,
    *,
    frame_index: int,
    epoch: int = 0,
    road_z_m: float,
    base_seed: int = 0,
    scene_token: str | None = None,
) -> tuple[PlumeContext, np.ndarray, str]:
    """Assemble ``(context, boxes, vehicle_class)`` for one nuScenes frame.

    ``vehicle_class`` is the paper table name (``"golf"`` / ``"crafter"``) the
    Phase 3 caller passes to ``inject_plume_stateful``; it is ``"crafter"`` when
    no box survives the filter (unused, since nothing spawns then).

    Both speeds receive the same sampled value: ``advance`` subtracts the ego
    speed while ``spawn`` adds the object velocity, so a mismatch drifts the
    plume backwards through the sensor.

    ``road_z_m`` is a parameter because the road plane differs per dataset and
    per area; ``wfh_mm`` is sampled per scene by ``sample_wfh_mm``.

    ``scene_token`` may be passed explicitly (resolved from ``--scene-map`` by
    the cache builder); otherwise it is read from ``info`` via
    :func:`scene_token_for`, which raises instead of falling back to the frame
    token.
    """
    if scene_token is None:
        scene_token = scene_token_for(info)
    speed_kmh = sample_augmented_speed_kmh(scene_token, epoch, base_seed)
    speed_mps = speed_kmh / 3.6

    names = np.asarray(info["gt_names"])
    kept_names = names[_plume_class_indices(names, DEFAULT_PLUME_CLASSES)]

    boxes = nuscenes_boxes_to_plume(
        info["gt_boxes"], info["gt_velocity"], info["gt_names"]
    )
    lead = select_lead_box(boxes)

    velocity = None
    vehicle_class = "crafter"
    if lead.shape[0] > 0:
        lead_index = _lead_index(boxes)
        vehicle_class = generator_vehicle_class(kept_names[lead_index])
        velocity = np.array([lead[0, 7], lead[0, 8], 0.0], dtype=np.float64)

    context = PlumeContext(
        scene_token=scene_token,
        frame_index=frame_index,
        epoch=epoch,
        sensor_origin=np.asarray(info["lidar2ego_translation"], dtype=np.float64),
        ego_speed_mps=speed_mps,
        object_speed_mps=speed_mps,
        wfh_mm=sample_wfh_mm(scene_token, epoch, base_seed),
        road_z_m=road_z_m,
        boxes=lead,
        object_velocity_ego_mps=velocity,
    )
    return context, lead, vehicle_class


def _plume_class_indices(names, plume_classes) -> np.ndarray:
    allowed = {str(name).lower() for name in plume_classes}
    return np.flatnonzero(
        np.array([str(name).lower() in allowed for name in names], dtype=bool)
    )


def _lead_index(
    boxes: np.ndarray,
    max_range_m: float = 50.0,
    max_lateral_m: float = 5.0,
    ahead_only: bool = True,
) -> int | None:
    if boxes.shape[0] == 0:
        return None
    x = boxes[:, 0]
    y = boxes[:, 1]
    keep = (x <= max_range_m) & (np.abs(y) <= max_lateral_m)
    if ahead_only:
        keep &= x > 0.0
    candidates = np.flatnonzero(keep)
    if candidates.size == 0:
        return None
    # lexsort's last key is primary: smallest x, then smallest |y|.
    order = np.lexsort((np.abs(y[candidates]), x[candidates]))
    return int(candidates[order[0]])

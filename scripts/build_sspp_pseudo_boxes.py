#!/usr/bin/env python3
"""Dựng pseudo 3D box cho 171 scene SSPP không có human box.

Bối cảnh: ``data/sspp_infos_{train,val,test}.pkl`` chỉ chứa 36 scene có
``object_labels/lidar`` (2.587 frame). 171 scene còn lại (14.832 frame) **không
có box** nhưng **có** ``labels/*.label`` (nhãn ngữ nghĩa ``uint32`` với giá trị
``{0, 1, 2}``), nên dựng được box từ chính điểm ``label == 1``.

Nguồn học thuật: ``.scratch/roadspray-cal/pseudo-boxes.md`` §3 (rule) +
``constants.json`` (hằng số đã fit). **Chép nguyên hằng số, không fit lại** —
chúng đã validate held-out 3-fold (BEV IoU p5 0,844 / p50 0,929 trên 12 scene
không dùng để fit).

Hai lệnh con::

    # Mở rộng infos: 36 scene giữ nguyên, 171 scene mới dựng pseudo box
    CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \
        scripts/build_sspp_pseudo_boxes.py build \
        --dataset-root data/SemanticSprayDataset --infos-dir data \
        --splits train val test

    # Kiểm payoff trên 36 scene có human box (BEV/3D IoU)
    CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \
        scripts/build_sspp_pseudo_boxes.py validate \
        --dataset-root data/SemanticSprayDataset --max-frames 600

Chỉ dùng cho TRAIN. Không dùng cho val/test/metric: 3D IoU p50 0,872 nghĩa là
metric trên pseudo box bị chính label noise chi phối. Ngoài ra pseudo scene là
``itr_after_water`` 2…6 (khô hơn) còn 36 scene human đều ``itr = 1`` ⇒ đổi cả
phân bố spray, không chỉ đổi nhãn.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spray.sspp_adapter import (  # noqa: E402
    BOX_DIM,
    ego_speed_kmh,
    object_speed_kmh,
    read_frame_boxes,
    read_metadata,
)

# Hằng số fit trên 36 scene CÓ box, scene-CV ổn định. Không fit lại.
CLASS_CONSTANTS = {
    "Car": dict(size_x=4.2503, size_y=2.0215, size_z=1.5006, dx=0.1268, dy=0.0194),
    "Van": dict(size_x=6.8288, size_y=2.4186, size_z=2.6206, dx=0.1864, dy=0.0762),
}
VEHICLE_LABEL = 1
ROAD_LABEL = 0
DBSCAN_EPS_M = 0.7
DBSCAN_MIN_SAMPLES = 8
MIN_PRIMARY_POINTS = 50
MIN_PURITY = 0.7

# ``object_name`` của campaign → class của detection domain.
CLASS_BY_OBJECT = {"Golf": "Car", "Crafter": "Van"}

# ADR-0005: chia split theo ``object_velocity`` (km/h).
SPLIT_BY_VELOCITY = {
    "train": (60, 80, 100, 120),
    "val": (70, 110),
    "test": (50, 90, 130),
}

GROUPS = ("Crafter_dynamic", "Golf_dynamic")

# Ground plane: bbox quanh xe của study §3 step 5.
ROAD_Y_HALF_WIDTH_M = 2.0
ROAD_X_NEAR_M = 4.0
ROAD_X_FAR_MARGIN_M = 8.0
ROAD_Z_MIN_M = -2.5
ROAD_Z_MAX_M = 0.6

# Ngưỡng chặn của ``validate``.
MIN_BEV_IOU_P50 = 0.90
MIN_IOU3D_P50 = 0.85


def vehicle_class_for_scene(scene_dir: pathlib.Path) -> str:
    """``"Van"`` cho Crafter, ``"Car"`` cho Golf — đọc ``metadata.txt``.

    ``object_name`` là nguồn chuẩn, không đoán theo tên thư mục (thư mục
    ``Crafter_dynamic/…`` mang tên campaign nhưng class phải lấy từ metadata).
    """

    row = read_metadata(Path(scene_dir) / "metadata.txt")
    name = row.get("object_name", "")
    try:
        return CLASS_BY_OBJECT[name]
    except KeyError:
        raise ValueError(
            f"{scene_dir}: object_name={name!r} không thuộc {sorted(CLASS_BY_OBJECT)}"
        ) from None


def _largest_cluster(points_xyz: np.ndarray) -> np.ndarray:
    from sklearn.cluster import DBSCAN

    if points_xyz.shape[0] < DBSCAN_MIN_SAMPLES:
        return points_xyz
    labels = DBSCAN(eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(
        points_xyz
    )
    keep = labels >= 0
    if not keep.any():
        return points_xyz
    values, counts = np.unique(labels[keep], return_counts=True)
    best = values[int(np.argmax(counts))]
    return points_xyz[labels == best]


def _ground_z(x: float, y: float, road_points: np.ndarray | None) -> float | None:
    if road_points is None or road_points.shape[0] < 30:
        return None
    design = np.column_stack(
        [np.ones(len(road_points)), road_points[:, 0], road_points[:, 1]]
    )
    solution, *_ = np.linalg.lstsq(design, road_points[:, 2], rcond=None)
    residual = road_points[:, 2] - design @ solution
    keep = np.abs(residual - np.median(residual)) < 0.35
    if keep.sum() >= 20:
        solution, *_ = np.linalg.lstsq(design[keep], road_points[keep, 2], rcond=None)
    return float(solution[0] + solution[1] * x + solution[2] * y)


def _primary_cluster(
    points: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, int, float] | None:
    """Cluster xe lớn nhất + ``(cluster, n_primary_total, purity)``, hoặc ``None``.

    Gate ``MIN_PRIMARY_POINTS`` áp trước khi DBSCAN để đỡ tốn; phần purity gate
    do caller kiểm sau khi có ``cluster``.
    """

    mask = labels == VEHICLE_LABEL
    n_primary_total = int(mask.sum())
    if n_primary_total < MIN_PRIMARY_POINTS:
        return None
    cluster = _largest_cluster(np.asarray(points[mask][:, :3], dtype=np.float64))
    purity = cluster.shape[0] / float(n_primary_total)
    return cluster, n_primary_total, purity


def _center_from_cluster(
    cluster: np.ndarray, vehicle_class: str
) -> tuple[float, float]:
    constants = CLASS_CONSTANTS[vehicle_class]
    rear_x = float(np.percentile(cluster[:, 0], 2.0))
    center_x = rear_x - constants["dx"] + constants["size_x"] / 2.0
    center_y = float(np.median(cluster[:, 1])) + constants["dy"]
    return center_x, center_y


def _box_from_cluster(
    cluster: np.ndarray,
    vehicle_class: str,
    road_points: np.ndarray | None,
) -> np.ndarray:
    constants = CLASS_CONSTANTS[vehicle_class]
    center_x, center_y = _center_from_cluster(cluster, vehicle_class)

    ground = _ground_z(center_x, center_y, road_points)
    if ground is None:
        ground = float(np.percentile(cluster[:, 2], 2.0)) - 0.35
    return np.array(
        [
            [
                center_x,
                center_y,
                ground,
                constants["size_x"],
                constants["size_y"],
                constants["size_z"],
                0.0,
                0.0,
                0.0,
            ]
        ],
        dtype=np.float32,
    )


def _road_for_cluster(
    points: np.ndarray,
    labels: np.ndarray,
    cluster: np.ndarray,
) -> np.ndarray:
    """Điểm road trong cửa sổ ``x < rear_anchor + 8`` (study §3 step 5).

    Study truyền **rear anchor** (percentile-2 x của cụm xe) vào cửa sổ road,
    không phải tâm box; giữ đúng như vậy.
    """

    rear_x = float(np.percentile(cluster[:, 0], 2.0))
    return _road_points(points, labels, rear_x)


def build_pseudo_box(
    points: np.ndarray,
    labels: np.ndarray,
    vehicle_class: str,
    road_points: np.ndarray | None = None,
) -> np.ndarray | None:
    """Một box ``[x, y, z_đáy, dài, rộng, cao, yaw, 0, 0]`` hoặc ``None`` khi gate loại."""

    primary = _primary_cluster(points, labels)
    if primary is None:
        return None
    cluster, _, purity = primary
    if cluster.shape[0] < MIN_PRIMARY_POINTS or purity < MIN_PURITY:
        return None
    return _box_from_cluster(cluster, vehicle_class, road_points)


# ---------------------------------------------------------------------------
# Đọc scene mới
# ---------------------------------------------------------------------------


def _road_points(points: np.ndarray, labels: np.ndarray, center_x: float) -> np.ndarray:
    """Điểm ``label == 0`` quanh xe, dùng fit ground plane (study §3 step 5)."""

    road = np.asarray(points[labels == ROAD_LABEL][:, :3], dtype=np.float64)
    if road.shape[0] == 0:
        return road
    keep = (
        (np.abs(road[:, 1]) < ROAD_Y_HALF_WIDTH_M)
        & (road[:, 0] > ROAD_X_NEAR_M)
        & (road[:, 0] < center_x + ROAD_X_FAR_MARGIN_M)
        & (road[:, 2] > ROAD_Z_MIN_M)
        & (road[:, 2] < ROAD_Z_MAX_M)
    )
    return road[keep]


def _load_points(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(-1, 5)


def _load_labels(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint32)


def split_for_velocity(velocity_kmh: int) -> str:
    for split, velocities in SPLIT_BY_VELOCITY.items():
        if velocity_kmh in velocities:
            return split
    raise ValueError(f"object_velocity lạ: {velocity_kmh} km/h")


def discover_scenes(dataset_root: Path) -> list[tuple[str, Path]]:
    """Mọi thư mục ``<group>/<scene>``, sắp theo đường dẫn tương đối."""

    scenes: list[tuple[str, Path]] = []
    for group in GROUPS:
        group_dir = dataset_root / group
        if not group_dir.is_dir():
            raise FileNotFoundError(f"thiếu group: {group_dir}")
        for scene_dir in sorted(group_dir.iterdir(), key=lambda p: p.name):
            if scene_dir.is_dir():
                scenes.append((f"{group}/{scene_dir.name}", scene_dir))
    return scenes


def _read_frame(
    dataset_root: Path, rel_scene: str, scan_id: str
) -> tuple[np.ndarray, np.ndarray]:
    points = _load_points(dataset_root / rel_scene / "velodyne" / f"{scan_id}.bin")
    labels = _load_labels(dataset_root / rel_scene / "labels" / f"{scan_id}.label")
    if labels.size != points.shape[0]:
        raise ValueError(
            f"{rel_scene}/{scan_id}: {labels.size} label vs {points.shape[0]} điểm"
        )
    return points, labels


def _base_info(
    rel_scene: str,
    scan_id: str,
    metadata_row: dict[str, str],
    frame_index: int,
) -> dict:
    """Info dict của frame chưa có box — cùng shape ``sspp_adapter.build_info``.

    Không gọi ``build_info`` vì nó luôn đọc ``object_labels/lidar/<scan>.json``,
    mà 171 scene này không có thư mục đó (đó chính là lý do cần pseudo box).
    """

    object_kmh = object_speed_kmh(metadata_row)
    ego_kmh = ego_speed_kmh(metadata_row, object_kmh)
    group = rel_scene.split("/")[0]
    return {
        "token": f"{rel_scene}/{scan_id}",
        "lidar_path": f"{rel_scene}/velodyne/{scan_id}.bin",
        "sweeps": [],
        "timestamp": int(frame_index),
        "location": group,
        "ego2global": np.eye(4, dtype=np.float32),
        "lidar2ego": np.eye(4, dtype=np.float32),
        "ego2global_rotation": [1.0, 0.0, 0.0, 0.0],
        "ego2global_translation": [0.0, 0.0, 0.0],
        "lidar2ego_rotation": [1.0, 0.0, 0.0, 0.0],
        "lidar2ego_translation": [0.0, 0.0, 0.0],
        "gt_boxes": np.zeros((0, BOX_DIM), dtype=np.float32),
        "gt_names": np.zeros(0, dtype="<U16"),
        "num_lidar_pts": np.zeros(0, dtype=np.int64),
        "valid_flag": np.zeros(0, dtype=bool),
        "ego_speed_kmh": ego_kmh,
        "group": group,
        "scene": rel_scene.split("/")[-1],
        "scan_id": scan_id,
    }


def _pseudo_info(
    dataset_root: Path,
    rel_scene: str,
    scan_id: str,
    metadata_row: dict[str, str],
    vehicle_class: str,
    frame_index: int,
) -> tuple[dict | None, float | None]:
    """Info của frame KHÔNG có box; ``(None, None)`` khi gate loại."""

    points, labels = _read_frame(dataset_root, rel_scene, scan_id)

    primary = _primary_cluster(points, labels)
    if primary is None:
        return None, None
    cluster, n_primary_total, purity = primary
    if cluster.shape[0] < MIN_PRIMARY_POINTS or purity < MIN_PURITY:
        return None, None

    road = _road_for_cluster(points, labels, cluster)
    box = _box_from_cluster(cluster, vehicle_class, road)

    info = _base_info(rel_scene, scan_id, metadata_row, frame_index)
    info["gt_boxes"] = np.asarray(box, dtype=np.float32)
    info["gt_names"] = np.asarray([vehicle_class], dtype="<U16")
    info["num_lidar_pts"] = np.asarray([cluster.shape[0]], dtype=np.int64)
    info["valid_flag"] = np.ones(1, dtype=bool)
    info["pseudo"] = True
    info["purity"] = float(purity)
    info["n_primary"] = int(n_primary_total)
    return info, float(purity)


# ---------------------------------------------------------------------------
# Lệnh ``build``
# ---------------------------------------------------------------------------


def run_build(args) -> int:
    dataset_root = Path(args.dataset_root)
    infos_dir = Path(args.infos_dir)

    existing: dict[str, dict] = {}
    next_timestamp: dict[str, int] = {}
    for split in args.splits:
        path = infos_dir / f"sspp_infos_{split}.pkl"
        with path.open("rb") as handle:
            infos = pickle.load(handle)
        for info in infos:
            existing[info["token"]] = info
        next_timestamp[split] = len(infos)

    frames_by_split: dict[str, list[dict]] = {split: [] for split in args.splits}
    stats = {
        split: {"frames": 0, "built": 0, "dropped": 0, "purities": []}
        for split in args.splits
    }

    for rel_scene, scene_dir in discover_scenes(dataset_root):
        metadata_row = read_metadata(scene_dir / "metadata.txt")
        velocity = int(round(float(metadata_row["object_velocity"])))
        split = split_for_velocity(velocity)
        if split not in frames_by_split:
            continue
        has_human_box = (scene_dir / "object_labels" / "lidar").is_dir()
        vehicle_class = vehicle_class_for_scene(scene_dir)
        scan_ids = sorted(path.stem for path in (scene_dir / "velodyne").glob("*.bin"))

        for scan_id in scan_ids:
            token = f"{rel_scene}/{scan_id}"
            kept = existing.get(token)
            if kept is not None:
                frames_by_split[split].append(kept)
                stats[split]["frames"] += 1
                continue

            if has_human_box:
                raise AssertionError(f"{token}: scene có human box nhưng thiếu trong infos")

            info, purity = _pseudo_info(
                dataset_root,
                rel_scene,
                scan_id,
                metadata_row,
                vehicle_class,
                next_timestamp[split],
            )
            next_timestamp[split] += 1
            stats[split]["frames"] += 1
            if info is None:
                stats[split]["dropped"] += 1
                continue
            stats[split]["built"] += 1
            stats[split]["purities"].append(purity)
            frames_by_split[split].append(info)

    for split in args.splits:
        out_path = infos_dir / f"sspp_infos_{split}_pseudo.pkl"
        frames_by_split[split].sort(key=lambda item: item["timestamp"])
        with out_path.open("wb") as handle:
            pickle.dump(
                frames_by_split[split], handle, protocol=pickle.HIGHEST_PROTOCOL
            )
        purities = stats[split]["purities"]
        pure_p50 = float(np.percentile(purities, 50)) if purities else float("nan")
        print(
            f"PSEUDO_BOX split={split} frames={stats[split]['frames']} "
            f"built={stats[split]['built']} dropped={stats[split]['dropped']} "
            f"pure_p50={pure_p50:.4f}",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# Lệnh ``validate``
# ---------------------------------------------------------------------------


def _bev_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    from proxy_eval.matcher import bev_corners, _clip_polygon, _polygon_area

    poly_a = bev_corners(np.asarray(box_a, dtype=np.float64)[:7])
    poly_b = bev_corners(np.asarray(box_b, dtype=np.float64)[:7])
    inter = _polygon_area(_clip_polygon(poly_a, poly_b))
    if inter <= 0.0:
        return 0.0
    return float(
        inter / (_polygon_area(poly_a) + _polygon_area(poly_b) - inter)
    )


def _iou_3d(box_a: np.ndarray, box_b: np.ndarray) -> float:
    from proxy_eval.matcher import bev_corners, _clip_polygon, _polygon_area

    box_a = np.asarray(box_a, dtype=np.float64)
    box_b = np.asarray(box_b, dtype=np.float64)
    inter_area = _polygon_area(
        _clip_polygon(bev_corners(box_a[:7]), bev_corners(box_b[:7]))
    )
    z_overlap = min(box_a[2] + box_a[5], box_b[2] + box_b[5]) - max(
        box_a[2], box_b[2]
    )
    if inter_area <= 0.0 or z_overlap <= 0.0:
        return 0.0
    inter = inter_area * z_overlap
    vol_a = box_a[3] * box_a[4] * box_a[5]
    vol_b = box_b[3] * box_b[4] * box_b[5]
    return float(inter / (vol_a + vol_b - inter))


def _human_box_array(box: dict) -> np.ndarray:
    return np.array(
        [
            box["x"],
            box["y"],
            box["z_bottom"],
            box["size_x"],
            box["size_y"],
            box["size_z"],
            box["yaw"],
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )


def run_validate(args) -> int:
    dataset_root = Path(args.dataset_root)
    bevs: list[float] = []
    ious: list[float] = []
    n_frames = 0

    for rel_scene, scene_dir in discover_scenes(dataset_root):
        labels_dir = scene_dir / "object_labels" / "lidar"
        if not labels_dir.is_dir():
            continue
        vehicle_class = vehicle_class_for_scene(scene_dir)
        for json_path in sorted(labels_dir.glob("*.json"), key=lambda p: p.name):
            if n_frames >= args.max_frames:
                break
            boxes = read_frame_boxes(json_path)
            if not boxes:
                continue
            human = boxes[0]
            scan_id = json_path.stem
            points, labels = _read_frame(dataset_root, rel_scene, scan_id)

            primary = _primary_cluster(points, labels)
            n_frames += 1
            if primary is None:
                continue
            cluster, _n_total, purity = primary
            if cluster.shape[0] < MIN_PRIMARY_POINTS or purity < MIN_PURITY:
                continue
            road = _road_for_cluster(points, labels, cluster)
            pseudo = _box_from_cluster(cluster, vehicle_class, road)[0].astype(
                np.float64
            )
            target = _human_box_array(human)
            bevs.append(_bev_iou(pseudo, target))
            ious.append(_iou_3d(pseudo, target))
        if n_frames >= args.max_frames:
            break

    if not bevs:
        print(
            f"PSEUDO_VALIDATE frames={n_frames} bev_iou_p50=nan iou3d_p50=nan ge07=0.0",
            flush=True,
        )
        return 1

    bev_arr = np.asarray(bevs)
    iou_arr = np.asarray(ious)
    bev_p50 = float(np.percentile(bev_arr, 50))
    iou_p50 = float(np.percentile(iou_arr, 50))
    ge07 = float(np.mean(bev_arr >= 0.7))
    print(
        f"PSEUDO_VALIDATE frames={n_frames} bev_iou_p50={bev_p50:.4f} "
        f"iou3d_p50={iou_p50:.4f} ge07={ge07:.4f}",
        flush=True,
    )
    if bev_p50 < MIN_BEV_IOU_P50 or iou_p50 < MIN_IOU3D_P50:
        print(
            f"PSEUDO_VALIDATE_FAIL bev_iou_p50={bev_p50:.4f} "
            f"(cần ≥ {MIN_BEV_IOU_P50}) iou3d_p50={iou_p50:.4f} "
            f"(cần ≥ {MIN_IOU3D_P50})",
            flush=True,
        )
        return 1
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dựng pseudo box cho các scene SSPP không có human box."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="mở rộng infos sang 207 scene")
    build.add_argument(
        "--dataset-root", default=str(REPO / "data" / "SemanticSprayDataset")
    )
    build.add_argument("--infos-dir", default=str(REPO / "data"))
    build.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=list(SPLIT_BY_VELOCITY),
    )
    build.set_defaults(func=run_build)

    validate = subparsers.add_parser(
        "validate", help="kiểm payoff trên 36 scene có human box"
    )
    validate.add_argument(
        "--dataset-root", default=str(REPO / "data" / "SemanticSprayDataset")
    )
    validate.add_argument("--max-frames", type=int, default=600)
    validate.set_defaults(func=run_validate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Sinh `dbinfos` + `gt_database` cho nuScenes mà không cần vendor `create_data.py`.

Vì sao cần: `create_data.py nuscenes` của pin `da93b27` **không chạy được
end-to-end**. `tools/data_converter/create_gt_database.py:274` đọc
`example["sample_idx"]`, nhưng `mmdet3d/datasets/nuscenes_dataset.py:209-260`
(`NuScenesDataset.get_data_info`) không trả field đó — chỉ
`mmdet3d/datasets/custom_3d.py:111` (`Custom3DDataset`) mới sinh nó. Hai file
trong cùng một commit mâu thuẫn nhau; `create_gt_database.py` viết cho
`Custom3DDataset` rồi dùng cho `NuScenesDataset`.

Vì sao **không** sửa vendor: `mit/bevfusion/` là pin cố định (ADR 0001) và
`bootstrap.clone_pin()` git-clone lại trên Kaggle — sửa trong đó sẽ biến mất,
và pin không còn là pin.

**Ràng buộc số học: script này phải giống vendor TỪNG BIT, kể cả khi vendor
sai.** `num_points_in_gt` được `DataBaseSampler` dùng để lọc box khi sample; nếu
ta "sửa cho đúng" thì phân bố box sample khác bản MIT công bố, và A/B không còn
so sánh được với checkpoint `lidar-only-det.pth` (train bằng đúng code MIT).

Hai chỗ dễ "sửa cho đúng" nhất, cả hai đều cố ý lặp lại hành vi vendor:

1. `origin=(0.5, 0.5, 0)` ⇒ **z là ĐÁY box**, không phải tâm. Với infos nuScenes
   (z là tâm) box bị lệch **lên** `h/2`; box `h=1.5` lệch 0,75 m. Vendor gọi
   `points_in_rbbox(points, gt_boxes_3d)` bằng mặc định nên lặp lại y hệt.
2. `gt_points[:, :3] -= gt_boxes_3d[i, :3]` ⇒ **TRỪ TÂM BOX**, không phải trừ
   đáy. `ObjectPaste` cộng tâm mới vào lúc paste.

Dùng:
    $PY scripts/patch_dbinfos.py \\
        --infos data/nuscenes_prepared/nuscenes_infos_train.pkl \\
        --dataset-root data/nuscenes/v1.0-mini \\
        --out-dir data/nuscenes_prepared \\
        --extra-tag nuscenes

Chỉ dùng stdlib + numpy — không mmcv, không mmdet3d, không numba, không import
gì từ `mit/bevfusion/`. Nó phải chạy bằng python hệ thống trên Kaggle.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

#: `origin` mặc định của `box_np_ops.points_in_rbbox` (`box_np_ops.py:430`).
#: z = 0 nghĩa là ĐÁY box; xem docstring `points_in_rbbox` để biết vì sao cố ý.
ORIGIN = (0.5, 0.5, 0.0)

#: Thứ tự góc của vendor: `corners_norm[[0, 1, 3, 2, 4, 5, 7, 6]]` trên
#: `unravel_index(arange(8), [2, 2, 2])` (`box_np_ops.py:75`).
CORNER_ORDER = (0, 1, 3, 2, 4, 5, 7, 6)

#: Chỉ số 4 mặt bên + 2 mặt đáy/nắp, chép từ `corner_to_surfaces_3d`
#: (`box_np_ops.py:406`). Thứ tự quan trọng vì vector pháp tuyến phải hướng vào
#: trong, nếu không dấu `sign >= 0` sẽ đảo và mọi điểm thành "ngoài".
SURFACE_ORDER = (
    (0, 1, 2, 3),
    (7, 6, 5, 4),
    (0, 3, 7, 4),
    (1, 5, 6, 2),
    (0, 4, 5, 1),
    (3, 2, 6, 7),
)


def boxes_to_corners_3d(boxes: np.ndarray) -> np.ndarray:
    """`(N, 7)` box `[x, y, z, w, l, h, yaw]` ⇒ `(N, 8, 3)` góc.

    Lặp lại `center_to_corner_box3d(centers, dims, angles, origin=(0.5,0.5,0),
    axis=2)` của vendor (`box_np_ops.py:212`): `corners_nd` dựng góc theo thứ tự
    `CORNER_ORDER`, xoay quanh trục z (yaw dương ngược chiều kim đồng hồ), rồi
    cộng tâm.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 7)
    if len(boxes) == 0:
        return np.zeros((0, 8, 3), dtype=np.float32)

    # dims: vendor nhận (w, l, h) cho lidar — `rbbox[:, 3:6]` (`box_np_ops.py:447`)
    dims = boxes[:, 3:6]

    # corners_norm = unravel_index(arange(8), [2,2,2]) rồi đảo theo CORNER_ORDER.
    # unravel_index cho (z, y, x) khi shape [2,2,2]; vendor dùng trực tiếp nên
    # giữ nguyên thứ tự đó — đây là lý do bảng góc trông "lạ" so với trực giác.
    corners_norm = np.stack(np.unravel_index(np.arange(8), [2, 2, 2]), axis=1).astype(
        np.float32
    )
    corners_norm = corners_norm[list(CORNER_ORDER)]
    corners_norm = corners_norm - np.array(ORIGIN, dtype=np.float32)
    corners = dims.reshape([-1, 1, 3]) * corners_norm.reshape([1, 8, 3])

    # Xoay quanh z. Vendor: `rotation_3d_in_axis(corners, angles, axis=2)` ở
    # `box_np_ops.py:178` dựng
    #     rot_mat_T = [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]
    # rồi `np.einsum("aij,jka->aik", points, rot_mat_T)`, tức `out_k = Σ_j p_j·R[j][k]`
    # (`p · R`, KHÔNG phải `R · p`). Hệ quả: yaw dương quay **cùng** chiều kim
    # đồng hồ trong mặt xy ⇒ `x' = x·cos + y·sin`, `y' = -x·sin + y·cos`.
    # Viết nhầm thành `R · p` sẽ cho `x' = x·cos - y·sin` — lệch tới 2,68 m trên
    # box 3 m, và `points_in_rbbox` vẫn "chạy được" nên rất khó thấy.
    yaw = boxes[:, 6]
    cos, sin = np.cos(yaw), np.sin(yaw)
    x, y = corners[:, :, 0], corners[:, :, 1]
    rotated = np.stack(
        [
            x * cos[:, None] + y * sin[:, None],
            -x * sin[:, None] + y * cos[:, None],
            corners[:, :, 2],
        ],
        axis=2,
    )

    rotated += boxes[:, :3].reshape([-1, 1, 3])
    return rotated.astype(np.float32)


def points_in_rbbox(points: np.ndarray, gt_boxes_3d: np.ndarray) -> np.ndarray:
    """`(N, 3+dim)` điểm × `(M, 7)` box ⇒ mask `(N, M)` bool.

    Lặp lại `box_np_ops.points_in_rbbox(points, rbbox, z_axis=2,
    origin=(0.5, 0.5, 0))` (`box_np_ops.py:430`): dựng 8 góc, dựng 6 mặt, rồi
    kiểm `sign = p·n + d < 0` cho **mọi** mặt — dấu `>= 0` là ngoài
    (`box_np_ops.py:742-750`).

    **`origin` có z = 0, nghĩa là z là ĐÁY box, không phải tâm.** Với infos
    nuScenes (z là tâm) điều này làm box lệch LÊN `h/2` — box `h=1.5` lệch
    0,75 m. Đây là hành vi của vendor và script này **cố ý** lặp lại: `num_points_in_gt`
    khoá phân bố box mà `DataBaseSampler` sample, và checkpoint
    `lidar-only-det.pth` train bằng đúng code MIT. Đừng "sửa cho đúng".
    """
    points = np.asarray(points, dtype=np.float32)
    gt_boxes_3d = np.asarray(gt_boxes_3d, dtype=np.float32).reshape(-1, 7)
    num_points = len(points)
    num_boxes = len(gt_boxes_3d)
    if num_points == 0 or num_boxes == 0:
        return np.zeros((num_points, num_boxes), dtype=np.bool_)

    corners = boxes_to_corners_3d(gt_boxes_3d)  # (M, 8, 3)

    # 6 mặt × 4 góc: (M, 6, 4, 3), chép `corner_to_surfaces_3d`
    surfaces = np.stack(
        [corners[:, list(idx)] for idx in SURFACE_ORDER], axis=1
    )  # (M, 6, 4, 3)

    # `surface_equ_3d` (`box_np_ops.py:692`): n = cross(s0-s1, s1-s2), d = -n·s0
    surface_vec = surfaces[:, :, :2, :] - surfaces[:, :, 1:3, :]
    normal_vec = np.cross(surface_vec[:, :, 0, :], surface_vec[:, :, 1, :])
    d = -np.einsum("mij,mij->mi", normal_vec, surfaces[:, :, 0, :])

    # sign = p·n + d; `sign >= 0` ⇒ ngoài (`box_np_ops.py:742-750`).
    #
    # Cộng TUẦN TỰ từng số hạng thay vì `einsum`: numba của vendor tính
    # `p0*n0 + p1*n1 + p2*n2 + d` left-assoc trong float32, còn `einsum` có thể
    # dùng thứ tự khác ⇒ điểm nằm đúng trên mặt (`sign ≈ 0`) lật kết quả. Đo
    # được: 3/3000 điểm lệch khi dùng `einsum`, 0 khi cộng tuần tự.
    sign = (
        points[:, 0:1, None] * normal_vec[None, :, :, 0]
        + points[:, 1:2, None] * normal_vec[None, :, :, 1]
        + points[:, 2:3, None] * normal_vec[None, :, :, 2]
        + d[None, :, :]
    )
    return (sign < 0).all(axis=2)


def _load_points(path: Path) -> np.ndarray:
    """Đọc `.bin` raw float32, giữ **nguyên số cột** (thường 5: x, y, z, i, ring)."""
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size % 5 == 0:
        return raw.reshape(-1, 5)
    if raw.size % 4 == 0:
        return raw.reshape(-1, 4)
    # Không đoán bừa: đọc dạng phẳng rồi để chỗ gọi lấy 3 cột đầu
    return raw.reshape(-1, 1)


def load_infos(path: Path) -> list[dict]:
    """Đọc file infos, trả **list** info dict.

    Hai định dạng tồn tại trong repo, và script này phải nhận cả hai:

    - **nuScenes** (vendor ``nuscenes_converter.py:105,114``) ghi
      ``dict(infos=[...], metadata={"version": ...})``;
    - **SSPP** (``scripts/build_sspp_pseudo_boxes.py``) ghi thẳng ``[...]``.

    Lặp qua một ``dict`` sẽ nhận **khoá dạng chuỗi** thay vì info dict, triệu
    chứng là ``AttributeError: 'str' object has no attribute 'get'`` — đúng lỗi
    đã làm kernel prepare v2 chết (2026-11-30, ``patch_dbinfos.py:203``). Test
    cục bộ không bắt được vì nó dựng ``list`` trực tiếp, còn nuScenes thật đi qua
    converter của vendor.
    """
    with open(path, "rb") as handle:
        payload = pickle.load(handle)

    if isinstance(payload, dict):
        if "infos" not in payload:
            raise SystemExit(
                f"DBINFOS_BAD_INFOS {path}: dict nhưng thiếu khoá 'infos' "
                f"(có {sorted(payload)})"
            )
        infos = payload["infos"]
    elif isinstance(payload, list):
        infos = payload
    else:
        raise SystemExit(
            f"DBINFOS_BAD_INFOS {path}: cần list hoặc dict, "
            f"thực tế {type(payload).__name__}"
        )

    if not isinstance(infos, list):
        raise SystemExit(
            f"DBINFOS_BAD_INFOS {path}: 'infos' phải là list, "
            f"thực tế {type(infos).__name__}"
        )
    for index, info in enumerate(infos):
        if not isinstance(info, dict):
            raise SystemExit(
                f"DBINFOS_BAD_INFOS {path}: infos[{index}] là "
                f"{type(info).__name__}, cần dict"
            )
    return infos


def write_gt_database(
    infos: list[dict],
    dataset_root: Path,
    out_dir: Path,
    extra_tag: str,
) -> dict:
    """Sinh `dbinfos` + `gt_database`, trả dict tổng kết.

    Lặp lại `create_groundtruth_database` (`create_gt_database.py:322-355`) từng
    chi tiết: tên file `<token>_<class>_<i>.bin`, raw float32 qua `tofile()`,
    điểm đã **trừ tâm box**, `num_points_in_gt` = số điểm trong box,
    `group_id = i` (nuScenes không có `group_ids`, `arange(num_obj)` ⇒ mỗi object
    một group), `difficulty = 0`.
    """
    dataset_root = Path(dataset_root)
    out_dir = Path(out_dir)
    gt_db_dir = out_dir / f"{extra_tag}_gt_database"
    gt_db_dir.mkdir(parents=True, exist_ok=True)

    database: dict[str, list[dict]] = defaultdict(list)
    total_points = 0
    files_written = 0

    for info in infos:
        gt_boxes = np.asarray(info.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32)
        if gt_boxes.size == 0 or len(gt_boxes) == 0:
            continue  # yêu cầu 6: bỏ qua info không có box

        names = np.asarray(info["gt_names"])
        if len(names) != len(gt_boxes):
            raise ValueError(
                f"{info.get('token', '?')}: gt_boxes {len(gt_boxes)} != gt_names {len(names)}"
            )

        # --- 9 CỘT, KHÔNG PHẢI 7 — đo 2026-12-01, kernel v11 ---
        # Vendor `create_gt_database.py:276` lấy
        #     gt_boxes_3d = annos["gt_bboxes_3d"].tensor.numpy()
        # tức output của `NuScenesDataset.get_ann_info`, mà hàm đó
        # (`nuscenes_dataset.py:304-307`) ghép thêm 2 cột velocity khi
        # `with_velocity=True` (mặc định của class, dòng 133):
        #     gt_bboxes_3d = np.concatenate([gt_bboxes_3d, gt_velocity], axis=-1)
        # ⇒ `box3d_lidar` trong dbinfos vendor là **[x,y,z,w,l,h,yaw,vx,vy]**.
        #
        # Bản trước của hàm này chỉ lưu `info["gt_boxes"]` (7 cột, chưa ghép),
        # nên `ObjectPaste` nổ khi ghép với box 9 cột của dataset:
        #     ValueError: all the input array dimensions for the concatenation
        #     axis must match exactly, but along dimension 1, the array at index
        #     0 has size 9 and the array at index 1 has size 7
        #       dbsampler.py:304  boxes = np.concatenate([gt_bboxes, sp_boxes])
        #
        # Khớp `code_size = 10` của head (7 box + 2 velocity + 1 label).
        velocity = np.asarray(info.get("gt_velocity", np.zeros((0, 2))), dtype=np.float32)
        if velocity.size and len(velocity) == len(gt_boxes):
            nan_mask = np.isnan(velocity[:, 0])
            velocity = velocity.copy()
            velocity[nan_mask] = [0.0, 0.0]
            gt_boxes_stored = np.concatenate([gt_boxes, velocity], axis=-1)
        else:
            # Không có velocity ⇒ 0, đúng như `nan_mask` ở trên xử lý.
            gt_boxes_stored = np.concatenate(
                [gt_boxes, np.zeros((len(gt_boxes), 2), dtype=np.float32)], axis=-1
            )
        if gt_boxes_stored.shape[1] != 9:
            raise SystemExit(
                "DBINFOS_BAD_BOX_COLS %s: %d cột, cần 9 (7 box + vx,vy) — "
                "ObjectPaste ghép với box 9 cột của dataset"
                % (info.get("token", "?"), gt_boxes_stored.shape[1])
            )

        lidar_path = dataset_root / info["lidar_path"]
        if not lidar_path.is_file():
            raise SystemExit(f"DBINFOS_MISSING_LIDAR {lidar_path}")

        points = _load_points(lidar_path)
        # Vendor dùng `points` đã qua pipeline (5 cột cho nuScenes). Nếu file chỉ
        # có 4 cột thì vẫn giữ 4 — số cột phải khớp để paste lại không lệch chiều.
        if points.shape[1] < 4:
            raise SystemExit(
                f"DBINFOS_BAD_LIDAR {lidar_path}: {points.shape[1]} cột, cần >= 4"
            )

        point_indices = points_in_rbbox(points, gt_boxes)  # (N, M)

        token = info["token"]
        for i in range(len(gt_boxes)):
            # Vendor: filename = f"{image_idx}_{names[i]}_{i}.bin"
            # `.bin` + `tofile()`, KHÔNG `np.save` (`create_gt_database.py:323`)
            filename = f"{token}_{names[i]}_{i}.bin"
            abs_filepath = gt_db_dir / filename
            rel_filepath = f"{extra_tag}_gt_database/{filename}"

            gt_points = points[point_indices[:, i]]
            # TRỪ TÂM BOX — `create_gt_database.py:330`. ObjectPaste cộng lại.
            gt_points[:, :3] -= gt_boxes[i, :3]

            with open(abs_filepath, "wb") as handle:
                gt_points.tofile(handle)

            total_points += gt_points.shape[0]
            files_written += 1

            database[str(names[i])].append(
                {
                    "name": str(names[i]),
                    "path": rel_filepath,
                    "image_idx": token,  # vendor dùng sample_idx; ta dùng token
                    "gt_idx": i,
                    "box3d_lidar": gt_boxes_stored[i],
                    "num_points_in_gt": int(gt_points.shape[0]),
                    "difficulty": 0,  # vendor: zeros khi annos không có difficulty
                    "group_id": i,  # nuScenes: mỗi object một group
                }
            )

    if not database:
        raise SystemExit(
            "DBINFOS_EMPTY không info nào có gt_boxes — kiểm "
            "--infos và gt_boxes trong pickle; chạy tiếp sẽ làm ObjectPaste "
            "nổ ở epoch 0 với lỗi khó đọc."
        )

    dbinfos_path = out_dir / f"{extra_tag}_dbinfos_train.pkl"
    with open(dbinfos_path, "wb") as handle:
        pickle.dump(dict(database), handle)

    summary = {
        "dbinfos": str(dbinfos_path),
        "gt_database": str(gt_db_dir),
        "classes": len(database),
        "boxes": sum(len(rows) for rows in database.values()),
        "files": files_written,
        "points": total_points,
    }

    # In số cột — đây là thứ tôi đã KHÔNG kiểm được sau prepare v5, phải tải
    # pkl về máy mới biết (14024/14024 box đều 9 cột). Lần này in ngay trong
    # log để một lượt GPU là đủ.
    stored_shapes = sorted(
        {tuple(np.asarray(row["box3d_lidar"]).shape) for rows in database.values() for row in rows}
    )
    print(
        f"DBINFOS_OK classes={summary['classes']} boxes={summary['boxes']} "
        f"files={summary['files']} points={summary['points']} "
        f"box_shape={stored_shapes}"
    )
    for name in sorted(database):
        rows = database[name]
        print(
            f"DBINFOS_CLASS {name} boxes={len(rows)} "
            f"points={sum(r['num_points_in_gt'] for r in rows)}"
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infos", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--extra-tag", default="nuscenes")
    args = parser.parse_args(argv)

    if not args.infos.is_file():
        raise SystemExit(f"DBINFOS_MISSING_INFOS {args.infos}")

    infos = load_infos(args.infos)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_gt_database(infos, args.dataset_root, args.out_dir, args.extra_tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())

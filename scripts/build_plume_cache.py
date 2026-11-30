#!/usr/bin/env python3
"""Sinh plume một lần, tuần tự, đúng chu kỳ 0,1 s, rồi ghi cache theo token.

Vì sao tuần tự: generator **có trạng thái** — cụm sống qua frame, trôi, tan.
Chạy song song là mỗi process một trạng thái riêng, mỗi worker chỉ thấy một
phần frame, nên mật độ plume thưa đi mà không báo lỗi. Ở đây trạng thái chỉ tồn
tại trong một vòng lặp theo đúng thứ tự thời gian của từng scene.

Vì sao cache: train đọc lại cùng một đám mây ở mọi epoch. Cache keyed theo token
làm phép A/B sạch hơn (biến thiên duy nhất giữa hai arm là *có plume hay không*)
và cắt chi phí raycast khỏi vòng train. Dataloader nhiều worker chỉ tra cứu.

Frame dài hơn 0,1 s (nuScenes keyframe 0,5 s) phải dùng ``substeps=5``: truyền
``dt=0.5`` một bước làm ``prune`` dùng ``exp(−0,5/T)`` ⇒ cụm tan nhanh hơn ~5×
mỗi bước, nên số cụm sống thưa đi còn ~0,2–0,7× tuỳ tốc độ. ``dt`` cố định
bằng chu kỳ cập nhật của generator (``_UPDATE_CYCLE_TIME_S = 0.1``).

**Một** ``PlumeState`` cho cả lần chạy, không phải một state mỗi scene:
``PlumeState`` đã tự reset khi ``context.scene_token`` đổi
(``spray/plume_state.py``, nhánh ``if context.scene_token != self._scene_token``),
nên state dùng xuyên scene là đúng. Tạo state mới mỗi scene sẽ làm frame đầu mỗi
scene thưa bất thường — đừng "sửa" đoạn này thành state-mỗi-scene.

Hai dataset, hai quy ước box khác nhau (``--box-convention``):

================  ==================================  ================================
                  ``nuscenes``                        ``sspp``
================  ==================================  ================================
quy ước           đổi qua ``nuscenes_boxes_to_plume``  **không đổi** — đã 9 cột đúng
                                                      quy ước generator
lọc lớp           ``("car", "truck")``                 ``("Car", "Van")``
chọn xe dẫn       ``select_lead_box``                  ``select_lead_box``
================  ==================================  ================================

SSPP ``gt_boxes`` đã là ``[x, y, z_BOTTOM, length, width, height, yaw, vx, vy]``;
cho qua ``nuscenes_boxes_to_plume`` lần nữa sẽ ra ``z − h/2`` (box lún 1,3 m) và
``length``/``width`` đổi chỗ (box xoay 90°).

Chạy với::

    CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \
        scripts/build_plume_cache.py --infos data/nuscenes_infos_val.pkl \
        --out cache_val.npz --road-z-m -1.84 --substeps 5
"""

from __future__ import annotations

import argparse
import pathlib
import pickle
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spray.beam_model import load_nuscenes_beam_table  # noqa: E402
from spray.nuscenes_context import (  # noqa: E402
    build_nuscenes_context,
    explain_lead_selection,
    generator_vehicle_class,
    nuscenes_boxes_to_plume,
    scene_token_for,
    select_lead_box,
)
from spray.plume import PlumeConfig, inject_plume_stateful  # noqa: E402
from spray.plume_context import PlumeContext, sample_wfh_mm  # noqa: E402
from spray.plume_state import PlumeState  # noqa: E402
from spray.raycast import raycast_frame  # noqa: E402
from spray.sspp_adapter import BOX_DIM as SSPP_BOX_DIM  # noqa: E402
from spray.sspp_adapter import load_points as sspp_load_points  # noqa: E402

BOX_CONVENTIONS = ("nuscenes", "sspp")
SSPP_PLUME_CLASSES = ("Car", "Van")
# Chu kỳ cập nhật của generator; ``substeps`` gộp nhiều chu kỳ trong một frame.
DT_S = 0.1


def _sspp_boxes(info: dict, plume_classes=SSPP_PLUME_CLASSES) -> np.ndarray:
    """SSPP ``gt_boxes`` đã 9 cột đúng quy ước generator ⇒ lọc lớp, KHÔNG đổi gì."""
    boxes = np.asarray(
        info.get("gt_boxes", np.zeros((0, SSPP_BOX_DIM), np.float32)), np.float32
    ).reshape(-1, SSPP_BOX_DIM)
    names = np.asarray(info.get("gt_names", []))
    if plume_classes is None or names.size == 0:
        return boxes
    allowed = {str(n).lower() for n in plume_classes}
    keep = np.array([str(n).lower() in allowed for n in names], dtype=bool)
    return boxes[keep]


def _sspp_names(info: dict, plume_classes=SSPP_PLUME_CLASSES) -> np.ndarray:
    """``gt_names`` đã lọc cùng điều kiện với :func:`_sspp_boxes`."""
    names = np.asarray(info.get("gt_names", []), dtype=object)
    if plume_classes is None or names.size == 0:
        return names
    allowed = {str(n).lower() for n in plume_classes}
    return names[np.array([str(n).lower() in allowed for n in names], dtype=bool)]


def _sspp_vehicle_class(info: dict, plume_classes=SSPP_PLUME_CLASSES) -> str:
    """Lớp bảng cụm của **box xe dẫn**, không phải box đầu tiên.

    SSPP ghi hoa (``Car``/``Van``); :func:`generator_vehicle_class` hạ chữ thường
    và trả ``golf`` cho ``car``, ``crafter`` cho ``van`` (rơi về mặc định).
    """
    boxes = _sspp_boxes(info, plume_classes)
    lead = select_lead_box(boxes)
    if lead.shape[0] == 0:
        return "crafter"
    names = _sspp_names(info, plume_classes)
    matches = np.flatnonzero((boxes == lead[0]).all(axis=1))
    if matches.size == 0 or matches[0] >= names.size:
        return "crafter"
    return generator_vehicle_class(str(names[matches[0]]))


def _sspp_scene_key(info: dict) -> str:
    """Khoá scene cho SSPP: ``"<group>/<scene>"``, trùng ``rel_scene``.

    ``spray/sspp_adapter.py`` đặt ``scene`` = tên scene và ``group`` = thư mục
    nhóm, nên ghép lại đúng khoá mà ``PlumeContext`` của SSPP dùng.
    """
    scene = info.get("scene")
    if not scene:
        return str(info["token"]).rsplit("/", 1)[0]
    group = info.get("group")
    if group and "/" not in str(scene):
        return f"{group}/{scene}"
    return str(scene)


# Tên cũ, giữ để lệnh kiểm chứng của ticket vẫn import được.
_scene_token = _sspp_scene_key


def _scene_key(info: dict, box_convention: str, scene_map=None) -> str:
    """Khoá scene theo quy ước box: nuScenes lấy ``scene_token``, SSPP ghép chuỗi."""
    if box_convention == "sspp":
        return _sspp_scene_key(info)
    return scene_token_for(info, scene_map)


def _frame_index(info: dict) -> int:
    """``frame_index`` nếu có; SSPP để ``None`` nên rơi về ``scan_id``."""
    value = info.get("frame_index")
    if value is not None:
        return int(value)
    scan = info.get("scan_id")
    if scan is not None:
        return int(scan)
    return 0


def _sspp_context(
    info: dict, *, road_z_m: float, base_seed: int
) -> PlumeContext:
    """``PlumeContext`` từ chính các field SSPP có.

    SSPP **không** có ``gt_velocity``/``scene_token`` như info nuScenes, nên
    ``build_nuscenes_context`` ném ``KeyError`` ở đây. Đại lượng lấy đúng nguồn
    thật của SSPP: tốc độ vật thể từ cột 7 của ``gt_boxes``, tốc độ ego từ
    ``ego_speed_kmh`` (giống ``scripts/smoke_sspp_paperpath.py:build_context``).
    """
    scene_token = _sspp_scene_key(info)
    boxes = np.asarray(
        info.get("gt_boxes", np.zeros((0, SSPP_BOX_DIM), np.float32)), np.float32
    ).reshape(-1, SSPP_BOX_DIM)
    object_speed_mps = (
        float(np.max(np.abs(boxes[:, 7].astype(np.float64))))
        if boxes.shape[0]
        else 0.0
    )
    ego_kmh = info.get("ego_speed_kmh")
    ego_speed_mps = (
        float(ego_kmh) / 3.6 if ego_kmh is not None else object_speed_mps
    )
    lead = select_lead_box(_sspp_boxes(info))
    velocity = (
        np.array([lead[0, 7], lead[0, 8], 0.0], dtype=np.float64)
        if lead.shape[0]
        else None
    )
    return PlumeContext(
        scene_token=scene_token,
        frame_index=_frame_index(info),
        epoch=0,
        sensor_origin=np.asarray(
            info.get("lidar2ego_translation", np.zeros(3)), dtype=np.float64
        ),
        ego_speed_mps=ego_speed_mps,
        object_speed_mps=object_speed_mps,
        wfh_mm=sample_wfh_mm(scene_token, 0, base_seed),
        road_z_m=road_z_m,
        boxes=lead,
        object_velocity_ego_mps=velocity,
    )


def _census_boxes(info: dict, box_convention: str) -> np.ndarray:
    """Mọi box ứng viên theo quy ước generator, để đếm lý do loại xe dẫn."""
    if box_convention == "sspp":
        return _sspp_boxes(info)
    return nuscenes_boxes_to_plume(
        info["gt_boxes"], info["gt_velocity"], info["gt_names"]
    )


def build_cache(
    dataset,
    *,
    road_z_m: float,
    substeps: int,
    frames_per_scene: int = 0,
    base_seed: int = 0,
    box_convention: str = "nuscenes",
    scene_map=None,
    config=None,
) -> dict:
    """Sinh plume cho mọi frame của ``dataset`` và trả ``tokens/offsets/points``.

    ``dataset`` cần ``infos`` (list info dict) và ``load_points(info)``.

    Thứ tự xử lý là thời gian **trong từng scene**; chỉ có **một** ``PlumeState``
    xuyên suốt (**nó tự reset khi ``scene_token`` đổi** — xem docstring module).
    ``frames_per_scene > 0`` cắt bớt số frame mỗi scene (giữ frame sớm nhất).

    ``scene_map`` (dict ``token -> scene_token``) vá ``scene_token`` thiếu trong
    infos nuScenes do vendor converter sinh ra; ``scene_token_for`` raise nếu
    vẫn không suy được. ``frame_index`` của nuScenes là **số thứ tự thời gian
    trong scene**, không phải ``token``.

    Frame không có xe dẫn vẫn có entry rỗng ``(0, 5)`` trong cache: dataloader
    tra token nào cũng phải thấy, kể cả khi frame đó không có plume.
    """
    if box_convention not in BOX_CONVENTIONS:
        raise ValueError(
            f"box_convention must be one of {BOX_CONVENTIONS}, got {box_convention!r}"
        )
    cfg = config or PlumeConfig()
    table = load_nuscenes_beam_table()
    detections: dict[str, np.ndarray] = {}
    lead_counts = {"no_box": 0, "behind": 0, "too_far": 0, "off_lane": 0, "selected": 0}
    state = PlumeState()

    order = sorted(
        range(len(dataset.infos)),
        key=lambda i: (
            _scene_key(dataset.infos[i], box_convention, scene_map),
            dataset.infos[i]["timestamp"],
        ),
    )
    if frames_per_scene > 0:
        seen: dict[str, int] = {}
        limited = []
        for position in order:
            key = _scene_key(dataset.infos[position], box_convention, scene_map)
            if seen.get(key, 0) >= frames_per_scene:
                continue
            seen[key] = seen.get(key, 0) + 1
            limited.append(position)
        order = limited

    frame_ordinal: dict[str, int] = {}
    for position in order:
        info = dataset.infos[position]
        token = str(info["token"])
        scene_key = _scene_key(info, box_convention, scene_map)
        ordinal = frame_ordinal.get(scene_key, 0)
        frame_ordinal[scene_key] = ordinal + 1
        points = np.asarray(dataset.load_points(info), dtype=np.float32)

        counts = explain_lead_selection(_census_boxes(info, box_convention))
        for key, value in counts.items():
            lead_counts[key] += value

        if box_convention == "sspp":
            # Lọc lớp rồi vẫn đi qua ``select_lead_box`` — cùng một hàm quyết định
            # xe dẫn cho cả hai dataset, không có hai đường logic.
            boxes = select_lead_box(_sspp_boxes(info))
            vehicle_class = _sspp_vehicle_class(info)
            context = _sspp_context(info, road_z_m=road_z_m, base_seed=base_seed)
        else:
            context, boxes, vehicle_class = build_nuscenes_context(
                info,
                frame_index=ordinal,
                epoch=0,
                road_z_m=road_z_m,
                base_seed=base_seed,
                scene_token=scene_key,
            )

        if boxes.shape[0] == 0:
            detections[token] = np.zeros((0, 5), dtype=np.float32)
            continue

        result = inject_plume_stateful(
            points,
            boxes,
            context,
            state,
            seed=base_seed,
            token=token,
            config=cfg,
            dt=DT_S,
            substeps=substeps,
            vehicle_class=vehicle_class,
        )
        cast = raycast_frame(
            result.points_clean,
            state.select_alive(),
            table=table,
            road_z_m=road_z_m,
            rng=np.random.default_rng(base_seed),
        )
        detections[token] = np.asarray(cast.detections, dtype=np.float32).reshape(-1, 5)

    tokens = sorted(detections)
    offsets = np.zeros(len(tokens) + 1, dtype=np.int64)
    for index, token in enumerate(tokens):
        offsets[index + 1] = offsets[index] + detections[token].shape[0]
    points_out = (
        np.concatenate([detections[token] for token in tokens], axis=0)
        if tokens and offsets[-1] > 0
        else np.zeros((0, 5), dtype=np.float32)
    )
    return {
        "tokens": tokens,
        "offsets": offsets,
        "points": points_out.astype(np.float32),
        "lead": lead_counts,
    }


def write_cache(cache: dict, path) -> None:
    """Ghi ``(tokens, offsets, points)`` ra ``.npz`` để ``PlumeCache`` đọc lại."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        tokens=np.array(cache["tokens"]),
        offsets=cache["offsets"],
        points=cache["points"],
    )


class _InfoDataset:
    """Dataset tối thiểu cho CLI: ``infos`` + đọc ``lidar_path`` thành ``(N, 5)``."""

    def __init__(self, infos: list[dict], dataset_root=None, box_convention="nuscenes"):
        self.infos = infos
        self.dataset_root = None if dataset_root is None else pathlib.Path(dataset_root)
        self.box_convention = box_convention

    def load_points(self, info: dict) -> np.ndarray:
        if self.box_convention == "sspp":
            return sspp_load_points(info, self.dataset_root)
        path = pathlib.Path(info["lidar_path"])
        if self.dataset_root is not None and not path.is_absolute():
            path = self.dataset_root / path
        raw = np.fromfile(path, dtype=np.float32)
        if raw.size % 5:
            raise ValueError(f"{path}: {raw.size} floats is not a multiple of 5")
        return raw.reshape(-1, 5)


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--infos", required=True, help="pickle chứa list info dict")
    parser.add_argument("--dataset-root", default=None, help="gốc chứa lidar_path")
    parser.add_argument("--out", required=True, help="đường dẫn .npz đầu ra")
    parser.add_argument("--road-z-m", type=float, required=True, help="cao độ mặt đường (m)")
    parser.add_argument("--substeps", type=int, default=5, help="chu kỳ 0,1 s mỗi frame")
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument(
        "--box-convention", choices=BOX_CONVENTIONS, default="nuscenes"
    )
    parser.add_argument(
        "--scene-map",
        default=None,
        help="pickle dict token -> scene_token, vá scene_token thiếu trong infos "
        "nuScenes do vendor converter sinh ra",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="chỉ xử lý N info đầu tiên (0 = tất cả)"
    )
    args = parser.parse_args(argv)

    with open(args.infos, "rb") as handle:
        infos = pickle.load(handle)
    # nuScenes ghi ``dict(infos=[...], metadata={...})``
    # (``nuscenes_converter.py:105,114``) còn SSPP ghi list trần. Đọc thẳng
    # ``pickle.load`` rồi cắt ``[:limit]`` trên dict sẽ ném
    # ``KeyError: 0`` ở ``build_cache`` — đúng lỗi làm kernel prepare v3 chết ở
    # bước 4 (2026-11-30). Cùng gốc với ``patch_dbinfos.load_infos``.
    if isinstance(infos, dict):
        if "infos" not in infos:
            raise SystemExit(
                f"PLUME_CACHE_BAD_INFOS {args.infos}: dict thiếu khoá 'infos' "
                f"(có {sorted(infos)})"
            )
        infos = infos["infos"]
    if not isinstance(infos, list):
        raise SystemExit(
            f"PLUME_CACHE_BAD_INFOS {args.infos}: cần list hoặc dict có 'infos', "
            f"thực tế {type(infos).__name__}"
        )
    if args.limit > 0:
        infos = infos[: args.limit]

    scene_map = None
    if args.scene_map:
        with open(args.scene_map, "rb") as handle:
            scene_map = pickle.load(handle)

    dataset = _InfoDataset(infos, args.dataset_root, args.box_convention)
    cache = build_cache(
        dataset,
        road_z_m=args.road_z_m,
        substeps=args.substeps,
        base_seed=args.base_seed,
        box_convention=args.box_convention,
        scene_map=scene_map,
    )
    write_cache(cache, args.out)

    empty = sum(
        1
        for index in range(len(cache["tokens"]))
        if cache["offsets"][index + 1] == cache["offsets"][index]
    )
    print(
        f"PLUME_CACHE tokens={len(cache['tokens'])} "
        f"points={cache['points'].shape[0]} empty={empty} out={args.out}",
        flush=True,
    )
    lead = cache["lead"]
    print(
        f"PLUME_LEAD no_box={lead['no_box']} behind={lead['behind']} "
        f"too_far={lead['too_far']} off_lane={lead['off_lane']} "
        f"selected={lead['selected']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

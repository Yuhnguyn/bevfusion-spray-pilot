"""Hai config train A/B dựng từ YAML thật của BEVFusion, khác nhau đúng một bước.

Phép so sánh "có plume hay không" chỉ có nghĩa khi hai arm cùng ngân sách train
và pipeline khác nhau đúng chỗ chèn plume. Module này dựng hai arm đó và assert
bất biến ấy, để một lần lỡ tay đổi thêm thứ khác trong pipeline sẽ đỏ ngay chứ
không lặng lẽ làm hỏng so sánh.
"""

from __future__ import annotations

import copy
import pathlib

import yaml

PLUME_STEP = "PlumeCacheTransform"
PLUME_ANCHOR = "LoadAnnotations3D"
#: Leaf của dây train A/B. **Không** phải `nuscenes/default.yaml`: file đó là dây
#: đầy đủ (camera + map + `use_camera: true`), chạy với checkpoint lidar-only sẽ
#: chết ở frame đầu. `configs/mini_lidar.yaml` merge chain vendor rồi bỏ 6 bước
#: camera/map và tắt `use_camera` — xem `tests/test_mini_lidar_config.py`.
CONFIG_NAME = "mini_lidar"
DEFAULT_CACHE_PATH = "data/plume_cache/sspp_train.npz"

TRAIN_SPEC = dict(
    seed=0,
    max_iters=2000,
    eval_every=500,
    optimizer="AdamW",
    lr=1e-4,
    weight_decay=0.01,
    grad_clip=35.0,
    warmup_iters=0,
    batch_size=4,
)


def load_base_pipeline() -> list[dict]:
    """``train_pipeline`` của leaf ``mini_lidar``, đã resolve và giữ thứ tự.

    Đi qua ``scripts/sspp_infer.load_config`` chứ không đọc YAML trực tiếp: leaf
    này là **phần ghi đè** lên chain 7 file của vendor, nên đọc thô sẽ thiếu mọi
    khoá kế thừa (``optimizer``, ``point_cloud_range``, ``voxel_size``, và chính
    ``train_pipeline`` nếu sau này leaf không khai lại).
    """
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from scripts.sspp_infer import load_config

    config, _files = load_config(CONFIG_NAME)
    pipeline = config["train_pipeline"]
    if not isinstance(pipeline, list):
        raise ValueError(
            f"{CONFIG_NAME}: train_pipeline phải là list, thực tế {type(pipeline).__name__}"
        )
    for index, step in enumerate(pipeline):
        if not isinstance(step, dict) or "type" not in step:
            raise ValueError(
                f"{CONFIG_NAME}: train_pipeline[{index}] thiếu 'type' ({step!r})"
            )
    return pipeline


def build_cfg(arm: str, cache_path: str = DEFAULT_CACHE_PATH) -> dict:
    """Config của arm ``A`` (không plume) hoặc ``B`` (chèn plume sau anchor)."""
    if arm not in ("A", "B"):
        raise ValueError(f"arm phải là 'A' hoặc 'B', thực tế {arm!r}")

    pipeline = copy.deepcopy(load_base_pipeline())
    if arm == "B":
        anchor = next(
            (i for i, s in enumerate(pipeline) if s["type"] == PLUME_ANCHOR), None
        )
        if anchor is None:
            raise ValueError(f"train_pipeline không có bước neo {PLUME_ANCHOR!r}")
        pipeline.insert(anchor + 1, {"type": PLUME_STEP, "cache_path": cache_path})

    return {"arm": arm, "train_pipeline": pipeline, "spec": TRAIN_SPEC}


def diff_paths(a: dict, b: dict) -> list[str]:
    """Đường dẫn khác nhau giữa hai arm, so theo CHUỖI TYPE của pipeline.

    Không so đệ quy theo index: chèn một bước làm lệch index toàn bộ phần sau,
    nên so index báo hàng trăm đường khác nhau cho đúng một lần chèn.
    """
    ta = [s["type"] for s in a["train_pipeline"]]
    tb = [s["type"] for s in b["train_pipeline"]]
    if ta == tb:
        return []
    extra = [t for t in tb if t not in ta]
    if len(tb) == len(ta) + len(extra) and [t for t in tb if t in ta] == ta:
        return [f"train_pipeline.{tb.index(t)}.type" for t in extra]
    return ["train_pipeline.<length differs>"]


def assert_one_difference(cfg_a: dict, cfg_b: dict) -> None:
    """Raise nếu hai arm không khác nhau đúng một đường."""
    paths = diff_paths(cfg_a, cfg_b)
    if len(paths) != 1:
        raise AssertionError(
            f"hai arm phải khác đúng 1 đường, thực tế {len(paths)}: {paths}"
        )

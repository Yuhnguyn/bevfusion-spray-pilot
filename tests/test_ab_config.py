"""Hai arm A/B chỉ được khác nhau đúng một bước pipeline.

Ticket 09. Phép so sánh "có plume hay không" chỉ hợp lệ khi hai arm cùng ngân
sách train và pipeline khác nhau đúng một chỗ. Test tìm vị trí theo ``type``,
không hard-code index, để config đổi mà test không vỡ.
"""

import pytest

from spray.ab_config import (
    assert_one_difference,
    build_cfg,
    diff_paths,
    load_base_pipeline,
)


def _types(cfg):
    return [s["type"] for s in cfg["train_pipeline"]]


def test_arms_differ_at_exactly_one_pipeline_path():
    cfg_a, cfg_b = build_cfg("A"), build_cfg("B")

    paths = diff_paths(cfg_a, cfg_b)

    assert len(paths) == 1
    assert paths[0].endswith(".type")
    index = int(paths[0].split(".")[1])
    assert cfg_b["train_pipeline"][index]["type"] == "PlumeCacheTransform"


def test_arms_share_the_same_spec():
    cfg_a, cfg_b = build_cfg("A"), build_cfg("B")

    assert cfg_a["spec"] == cfg_b["spec"]
    assert cfg_a["spec"]["grad_clip"] == 35.0
    assert cfg_a["spec"]["warmup_iters"] == 0
    assert cfg_a["spec"]["batch_size"] == 4


def test_arm_a_has_no_plume_step():
    cfg_a, _ = build_cfg("A"), build_cfg("B")

    assert "PlumeCacheTransform" not in _types(cfg_a)


def test_plume_step_sits_before_the_geometric_augment():
    _, cfg_b = build_cfg("A"), build_cfg("B")
    types = _types(cfg_b)

    i_plume = types.index("PlumeCacheTransform")
    assert i_plume < types.index("GlobalRotScaleTrans")
    assert i_plume < types.index("RandomFlip3D")


def test_plume_step_sits_after_annotations_are_loaded():
    _, cfg_b = build_cfg("A"), build_cfg("B")
    types = _types(cfg_b)

    assert (
        types.index("LoadAnnotations3D")
        < types.index("PlumeCacheTransform")
        < types.index("GlobalRotScaleTrans")
    )


def test_exactly_one_plume_step():
    _, cfg_b = build_cfg("A"), build_cfg("B")

    assert _types(cfg_b).count("PlumeCacheTransform") == 1


def test_removing_the_plume_step_makes_the_invariant_fail():
    cfg_a, cfg_b = build_cfg("A"), build_cfg("B")
    cfg_b["train_pipeline"] = [
        s for s in cfg_b["train_pipeline"] if s["type"] != "PlumeCacheTransform"
    ]

    with pytest.raises(AssertionError):
        assert_one_difference(cfg_a, cfg_b)


def test_base_pipeline_is_the_lidar_only_leaf():
    """12 bước của `configs/mini_lidar.yaml`, không phải 17 bước của config đầy đủ.

    Đổi 2026-11-30: `ab_config` trước đọc `nuscenes/default.yaml` (17 bước, có
    camera + map + `use_camera: true`). File đó không dùng được với checkpoint
    lidar-only — xem `tests/test_mini_lidar_config.py`.
    """
    base = load_base_pipeline()
    types = [s["type"] for s in base]

    assert len(base) == 12, types
    assert types[0] == "LoadPointsFromFile"
    assert types[-1] == "Collect3D"
    assert "PlumeCacheTransform" not in types
    for dropped in (
        "LoadMultiViewImageFromFiles",
        "ImageAug3D",
        "LoadBEVSegmentation",
        "ImageNormalize",
        "GridMask",
    ):
        assert dropped not in types, f"{dropped} phải bị bỏ"


def test_identical_arms_fail_the_invariant():
    """Hai arm y hệt nhau phải đỏ — nếu không, test 7 chỉ bắt được chiều "xoá".

    Bất biến là "khác **đúng một** đường", không phải "khác **ít nhất một**".
    Thiếu test này thì `assert_one_difference(A, A)` lọt nếu ai đó viết
    `if len(paths) > 1` thay vì `!= 1`.
    """
    cfg_a = build_cfg("A")

    with pytest.raises(AssertionError, match="0"):
        assert_one_difference(cfg_a, build_cfg("A"))


def test_unknown_arm_raises():
    with pytest.raises(ValueError, match="arm"):
        build_cfg("C")


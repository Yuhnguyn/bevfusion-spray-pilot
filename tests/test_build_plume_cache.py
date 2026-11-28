"""Builder cache: token nào có trong infos thì phải có trong cache, theo đúng thứ tự.

Ticket 07. Generator có trạng thái, nên cache phải sinh **một lần, tuần tự**;
mỗi frame tra đúng một khoá để dataloader nhiều worker không đổi mật độ plume.
"""

import numpy as np
import pytest

from scripts.build_plume_cache import _sspp_boxes, build_cache


class _FakeDataset:
    """Dataset tối thiểu cho builder: chỉ cần infos + load_points."""

    def __init__(self, infos, points):
        self.infos = infos
        self._points = points

    def load_points(self, info):
        return self._points


def _info(token, scene, frame, with_lead=True):
    """Info giả. ``with_lead=False`` đặt box **sau** ego để test nhánh không-plume."""
    x = 15.0 if with_lead else -12.0
    return {
        "token": token,
        "scene_token": scene,
        "timestamp": frame * 500_000,
        "lidar2ego_translation": [0.0, 0.0, 1.84],
        "gt_boxes": np.array([[x, 0.0, 0.9, 1.9, 4.6, 1.75, 0.0]], dtype=np.float32),
        "gt_names": np.array(["car"]),
        "gt_velocity": np.array([[10.0, 0.0]], dtype=np.float32),
        "frame_index": frame,
    }


def test_one_entry_per_token_and_offsets_line_up():
    infos = [_info("t0", "s0", 0), _info("t1", "s0", 1), _info("t2", "s1", 0)]
    points = np.zeros((50, 5), dtype=np.float32)

    cache = build_cache(
        _FakeDataset(infos, points),
        road_z_m=-1.84,
        substeps=5,
        frames_per_scene=10,
        base_seed=0,
    )

    assert sorted(cache["tokens"]) == ["t0", "t1", "t2"]
    assert len(cache["offsets"]) == len(cache["tokens"]) + 1
    assert cache["offsets"][-1] == cache["points"].shape[0]
    assert cache["points"].shape[1] == 5


def test_frame_without_a_lead_vehicle_gets_an_empty_entry():
    """Không có xe dẫn ⇒ entry rỗng, KHÔNG bị bỏ khỏi cache và KHÔNG raise."""
    infos = [_info("t0", "s0", 0, with_lead=False)]
    points = np.zeros((500, 5), dtype=np.float32)

    cache = build_cache(
        _FakeDataset(infos, points),
        road_z_m=-1.84,
        substeps=5,
        frames_per_scene=10,
        base_seed=0,
    )

    assert cache["tokens"] == ["t0"]
    assert cache["offsets"].tolist() == [0, 0]
    assert cache["points"].shape == (0, 5)


def test_cache_is_reproducible():
    infos = [_info("t0", "s0", 0)]
    points = np.random.default_rng(0).normal(size=(300, 5)).astype(np.float32)

    first = build_cache(
        _FakeDataset(infos, points), road_z_m=-1.84, substeps=5,
        frames_per_scene=10, base_seed=0,
    )
    second = build_cache(
        _FakeDataset(infos, points), road_z_m=-1.84, substeps=5,
        frames_per_scene=10, base_seed=0,
    )

    assert np.array_equal(first["points"], second["points"])


def test_sspp_boxes_are_not_converted_twice():
    """SSPP ``gt_boxes`` ĐÃ là 9 cột đúng quy ước generator.

    ``[x, y, z_BOTTOM, length, width, height, yaw, vx, vy]``. Cho box này qua
    ``nuscenes_boxes_to_plume`` lần nữa sẽ ra ``z = −1,454`` (lún thêm h/2) và
    ``length = 2,4206`` (lấy nhầm width) — so thẳng giá trị box, không đếm cụm.
    """
    sspp = np.array(
        [[20.7786, -0.021, -0.14525, 6.8328, 2.4206, 2.6189, -0.024,
          19.444445, 0.0]],
        dtype=np.float32,
    )
    info = {"gt_boxes": sspp.copy(), "gt_names": np.array(["Van"])}

    out = _sspp_boxes(info)

    assert np.array_equal(out, sspp)
    assert out[0, 3] == pytest.approx(6.8328, abs=1e-4)      # dài, KHÔNG phải 2.4206
    assert out[0, 2] == pytest.approx(-0.14525, abs=1e-4)    # đáy, KHÔNG phải −1.45445


def test_unknown_box_convention_raises():
    infos = [_info("t0", "s0", 0)]

    with pytest.raises(ValueError):
        build_cache(
            _FakeDataset(infos, np.zeros((10, 5), dtype=np.float32)),
            road_z_m=-1.84,
            substeps=5,
            box_convention="foo",
        )

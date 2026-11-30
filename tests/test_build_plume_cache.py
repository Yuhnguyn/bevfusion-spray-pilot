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


# ---------------------------------------------------------------------------
# Ticket 11 — infos nuScenes thật: scene token, scene map, frame_index thứ tự
# ---------------------------------------------------------------------------


def _nuscenes_info(token, *, scene=None, timestamp=0, with_lead=True):
    """Info đúng các field ``tools/create_data.py`` sinh ra (KHÔNG scene_token)."""
    x = 15.0 if with_lead else -12.0
    info = {
        "lidar_path": f"/tmp/{token}.bin",
        "token": token,
        "sweeps": [],
        "cams": {},
        "lidar2ego_translation": [0.0, 0.0, 1.84],
        "lidar2ego_rotation": [1.0, 0.0, 0.0, 0.0],
        "ego2global_translation": [0.0, 0.0, 0.0],
        "ego2global_rotation": [1.0, 0.0, 0.0, 0.0],
        "timestamp": timestamp,
        "location": "boston-seaport",
        "gt_boxes": np.array([[x, 0.0, 0.9, 1.9, 4.6, 1.75, 0.0]], np.float32),
        "gt_names": np.array(["car"]),
        "gt_velocity": np.array([[10.0, 0.0]], np.float32),
    }
    if scene is not None:
        info["scene_token"] = scene
    return info


def test_nuscenes_info_without_scene_token_raises_clearly():
    from spray.nuscenes_context import scene_token_for

    info = _nuscenes_info("abc123")

    with pytest.raises(KeyError) as error:
        scene_token_for(info)

    message = str(error.value)
    assert "scene_token" in message
    assert "--scene-map" in message


def test_scene_map_supplies_the_missing_scene_token():
    from spray.nuscenes_context import scene_token_for

    info = _nuscenes_info("abc123")

    assert scene_token_for(info, {"abc123": "scene-xyz"}) == "scene-xyz"


def test_frame_index_follows_temporal_order_within_a_scene(monkeypatch):
    import scripts.build_plume_cache as build_plume_cache

    seen = {}
    real = build_plume_cache.build_nuscenes_context

    def capture(info, *, frame_index, **kwargs):
        seen[info["token"]] = frame_index
        return real(info, frame_index=frame_index, **kwargs)

    monkeypatch.setattr(build_plume_cache, "build_nuscenes_context", capture)
    infos = [
        _nuscenes_info("t0", scene="scene-1", timestamp=0),
        _nuscenes_info("t1", scene="scene-1", timestamp=500_000),
    ]

    build_cache(
        _FakeDataset(infos, np.zeros((50, 5), np.float32)),
        road_z_m=-1.84,
        substeps=5,
        base_seed=0,
    )

    assert seen == {"t0": 0, "t1": 1}


def test_frame_index_reaches_the_context():
    from spray.nuscenes_context import build_nuscenes_context

    info = _nuscenes_info("t0", scene="scene-1")

    context, _, _ = build_nuscenes_context(info, frame_index=1, road_z_m=-1.84)

    assert context.frame_index == 1


def test_two_frames_of_one_scene_share_the_state(monkeypatch):
    import scripts.build_plume_cache as build_plume_cache

    snapshots = []
    real = build_plume_cache.inject_plume_stateful

    def capture(points, boxes, context, state, **kwargs):
        result = real(points, boxes, context, state, **kwargs)
        snapshots.append(
            (context.scene_token, [id(cluster) for cluster in state.all_alive()])
        )
        return result

    monkeypatch.setattr(build_plume_cache, "inject_plume_stateful", capture)
    infos = [
        _nuscenes_info("t0", timestamp=0),
        _nuscenes_info("t1", timestamp=500_000),
        _nuscenes_info("t2", timestamp=1_000_000),
    ]

    build_cache(
        _FakeDataset(infos, np.zeros((50, 5), np.float32)),
        road_z_m=-1.84,
        substeps=5,
        base_seed=0,
        scene_map={"t0": "scene-A", "t1": "scene-A", "t2": "scene-A"},
    )

    assert [scene for scene, _ in snapshots] == ["scene-A"] * 3
    frame_one = set(snapshots[1][1])
    frame_two = set(snapshots[2][1])
    assert frame_one and frame_two
    assert frame_one & frame_two, "state was reset between frames of one scene"


def test_sspp_path_is_unchanged():
    from scripts.build_plume_cache import _sspp_scene_key

    info = {"scene": "s1", "group": "G", "token": "t1"}

    assert _sspp_scene_key(info) == "G/s1"


# --- ticket 13 follow-up ------------------------------------------------
def _write_infos_pickle(path, infos, wrapped):
    """Ghi infos đúng định dạng nuScenes (``dict``) hoặc SSPP (list)."""
    import pickle

    payload = {"infos": infos, "metadata": {"version": "v1.0-mini"}} if wrapped else infos
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def test_main_accepts_the_nuscenes_dict_wrapper(tmp_path):
    """``_main`` phải unwrap ``dict(infos=...)`` trước khi index.

    nuScenes ghi ``dict(infos=[...], metadata={...})``
    (``nuscenes_converter.py:105,114``), SSPP ghi list trần. ``_main`` trước đây
    đọc thẳng ``pickle.load`` rồi truyền vào ``_InfoDataset``, nên
    ``dataset.infos[i]`` với ``i=0`` là **key** chứ không phải index ⇒
    ``KeyError: 0``.

    Đây đúng là lỗi làm kernel prepare v3 chết ở bước 4 (2026-11-30). Toàn bộ
    test cũ trong file này dựng ``_FakeDataset(infos=[...])`` với list dựng sẵn,
    nên **không** đi qua bước đọc file và không bắt được lỗi.
    """
    import pickle

    import numpy as np

    from scripts.build_plume_cache import _main

    info = _info("tok-a", "scene-1", 0.0)
    info["lidar_path"] = "samples/LIDAR_TOP/x.bin"
    info["scene_token"] = "scene-1"
    infos = [info]
    # File lidar thật: `load_points` đọc `np.fromfile` nên phải tồn tại.
    lidar = tmp_path / "samples" / "LIDAR_TOP" / "x.bin"
    lidar.parent.mkdir(parents=True)
    import numpy as _np

    _np.zeros((20, 5), dtype=_np.float32).tofile(lidar)
    infos_path = tmp_path / "nuscenes_infos_train.pkl"
    _write_infos_pickle(infos_path, infos, wrapped=True)

    # Dataset root rỗng + 1 frame: đủ để đi qua nhánh đọc infos rồi dựng cache.
    # Nếu unwrap sai thì KeyError: 0 nổ ngay ở bước sắp thứ tự.
    rc = _main([
        "--infos", str(infos_path),
        "--dataset-root", str(tmp_path),
        "--out", str(tmp_path / "cache.npz"),
        "--road-z-m", "-1.84",
    ])

    assert rc == 0
    # `--out` là **file** `.npz` (write_cache), không phải thư mục.
    assert (tmp_path / "cache.npz").is_file()


def test_main_rejects_a_dict_without_infos_key(tmp_path):
    """Dict lạ phải dừng với marker grep được, không ``KeyError: 0`` khó đọc."""
    import pickle

    from scripts.build_plume_cache import _main

    bad = tmp_path / "bad.pkl"
    with bad.open("wb") as handle:
        pickle.dump({"metadata": {"version": "v1.0-mini"}}, handle)

    with pytest.raises(SystemExit, match="PLUME_CACHE_BAD_INFOS"):
        _main([
            "--infos", str(bad),
            "--dataset-root", str(tmp_path),
            "--out", str(tmp_path / "cache"),
            "--road-z-m", "-1.84",
        ])

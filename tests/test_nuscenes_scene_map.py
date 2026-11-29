"""``scripts/nuscenes_scene_map.py``: build ``token -> scene_token`` from sample.json.

Ticket 12. ``nuscenes_infos_*.pkl`` do vendor ``tools/create_data.py`` sinh ra
**không** có ``scene_token`` — converter chỉ dùng nó làm biến cục bộ rồi bỏ
(``nuscenes_converter.py:138``). ``spray/nuscenes_context.scene_token_for`` vá
bằng dict ``token -> scene_token``, nhưng chưa ai sinh file đó.

Hai test cuối khoá đúng rủi ro thật: nối **sai khoá** (ví dụ map từ
sample_data token thay vì sample token) thì map vẫn "chạy", plume vẫn bắn, chỉ
là mỗi frame thành một scene riêng và mật độ plume sụp im lặng. Cross-check
``--infos`` là cổng bắt được lỗi đó trước khi nó tới dataloader.
"""

import json
import pickle

import pytest

from scripts.nuscenes_scene_map import (
    assert_covers,
    build_scene_map,
    check_against_infos,
    write_scene_map,
)

SAMPLES = [
    {"token": "S1", "timestamp": 1, "prev": "", "next": "", "scene_token": "SC-A"},
    {"token": "S2", "timestamp": 2, "prev": "", "next": "", "scene_token": "SC-A"},
    {"token": "S3", "timestamp": 3, "prev": "", "next": "", "scene_token": "SC-B"},
]


def _write_samples(directory, samples=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sample.json").write_text(
        json.dumps(SAMPLES if samples is None else samples), encoding="utf-8"
    )
    return directory


def test_build_scene_map_from_samples(tmp_path):
    dataroot = _write_samples(tmp_path / "v1.0-mini")

    scene_map = build_scene_map(dataroot)

    assert scene_map == {"S1": "SC-A", "S2": "SC-A", "S3": "SC-B"}
    assert len(scene_map) == 3
    assert len(set(scene_map.values())) == 2


def test_missing_sample_json_exits(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(SystemExit) as excinfo:
        build_scene_map(empty)

    assert "sample.json" in str(excinfo.value)


def test_one_level_nesting_is_found(tmp_path):
    _write_samples(tmp_path / "v1.0-mini")

    scene_map = build_scene_map(tmp_path)

    assert scene_map["S1"] == "SC-A"
    assert len(scene_map) == 3


def test_record_without_scene_token_raises(tmp_path):
    dataroot = _write_samples(
        tmp_path / "v1.0-mini",
        [SAMPLES[0], {"token": "S9", "timestamp": 9}, SAMPLES[2]],
    )

    with pytest.raises(ValueError) as excinfo:
        build_scene_map(dataroot)

    assert "index" in str(excinfo.value)
    assert "1" in str(excinfo.value)


def test_crosscheck_against_infos_passes(tmp_path):
    scene_map = build_scene_map(_write_samples(tmp_path / "v1.0-mini"))
    infos = [{"token": "S1"}, {"token": "S2"}, {"token": "S3"}]

    assert check_against_infos(scene_map, infos) == []
    assert assert_covers(scene_map, infos) is None


def test_crosscheck_reports_missing_tokens(tmp_path):
    scene_map = build_scene_map(_write_samples(tmp_path / "v1.0-mini"))
    infos = [{"token": "S1"}, {"token": "S2"}, {"token": "sample-data-token"}]

    missing = check_against_infos(scene_map, infos)

    assert missing == ["sample-data-token"]
    with pytest.raises(SystemExit) as excinfo:
        assert_covers(scene_map, infos)
    assert "1" in str(excinfo.value)
    assert "sample-data-token" in str(excinfo.value)


def test_roundtrip_pickle(tmp_path):
    scene_map = build_scene_map(_write_samples(tmp_path / "v1.0-mini"))
    path = tmp_path / "nested" / "scene_map.pkl"

    write_scene_map(scene_map, path)

    with path.open("rb") as handle:
        loaded = pickle.load(handle)
    assert loaded == scene_map

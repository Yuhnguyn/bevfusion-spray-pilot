"""``PlumeCacheTransform`` chỉ đọc cache: không state, cùng input ⇒ cùng output.

Ticket 07. Dataloader nhiều worker không được tự sinh plume (mỗi worker một
``PlumeState`` ⇒ mật độ thưa âm thầm), nên transform này chỉ tra cứu token.
"""

import numpy as np
import pytest

from spray.plume_cache_transform import PlumeCache, PlumeCacheTransform


def _write_cache(path, token, detections):
    np.savez_compressed(
        path,
        tokens=np.array([token]),
        offsets=np.array([0, len(detections)]),
        points=np.asarray(detections, dtype=np.float32).reshape(-1, 5),
    )


def test_appends_cached_detections_and_keeps_points_clean(tmp_path):
    cache_path = tmp_path / "cache.npz"
    detections = np.array([[5.0, 0.0, 0.5, 40.0, 3.0]] * 7, dtype=np.float32)
    _write_cache(cache_path, "tok-1", detections)
    transform = PlumeCacheTransform(cache_path=str(cache_path))
    points = np.zeros((100, 5), dtype=np.float32)

    out = transform({"points": points, "metadata": {"token": "tok-1"}})

    assert out["points"].shape == (107, 5)
    assert np.array_equal(out["points_clean"], points)
    assert np.array_equal(out["points"][100:], detections)
    assert out["spray_stats"] == {"injected": 7}


def test_two_calls_are_byte_identical(tmp_path):
    cache_path = tmp_path / "cache.npz"
    _write_cache(cache_path, "tok-1", np.ones((3, 5), dtype=np.float32))
    transform = PlumeCacheTransform(cache_path=str(cache_path))
    points = np.arange(20, dtype=np.float32).reshape(4, 5)

    first = transform({"points": points, "metadata": {"token": "tok-1"}})["points"]
    second = transform({"points": points, "metadata": {"token": "tok-1"}})["points"]

    assert np.array_equal(first, second)


def test_missing_token_raises_instead_of_silently_skipping(tmp_path):
    cache_path = tmp_path / "cache.npz"
    _write_cache(cache_path, "tok-1", np.zeros((2, 5), dtype=np.float32))
    transform = PlumeCacheTransform(cache_path=str(cache_path))

    with pytest.raises(KeyError):
        transform({"points": np.zeros((4, 5), dtype=np.float32),
                   "metadata": {"token": "tok-absent"}})


def test_disabled_is_a_passthrough(tmp_path):
    cache_path = tmp_path / "cache.npz"
    _write_cache(cache_path, "tok-1", np.ones((3, 5), dtype=np.float32))
    transform = PlumeCacheTransform(cache_path=str(cache_path), enabled=False)
    points = np.arange(20, dtype=np.float32).reshape(4, 5)

    out = transform({"points": points, "metadata": {"token": "tok-1"}})

    assert np.array_equal(out["points"], out["points_clean"])
    assert out["points"].shape == (4, 5)


def test_cache_object_is_reused_without_mutation(tmp_path):
    cache_path = tmp_path / "cache.npz"
    detections = np.arange(10, dtype=np.float32).reshape(2, 5)
    _write_cache(cache_path, "tok-1", detections)
    cache = PlumeCache(cache_path)

    first = cache.get("tok-1")
    first[0, 0] = 999.0
    second = cache.get("tok-1")

    assert second[0, 0] == pytest.approx(0.0)
    assert np.array_equal(second, detections)

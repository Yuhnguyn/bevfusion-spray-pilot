"""``PlumeCacheTransform`` chỉ đọc cache: không state, cùng input ⇒ cùng output.

Ticket 07. Dataloader nhiều worker không được tự sinh plume (mỗi worker một
``PlumeState`` ⇒ mật độ thưa âm thầm), nên transform này chỉ tra cứu token.

Ticket 11 thêm nhóm test ``BasePoints``: trên laptop không có mmdet3d nên
transform trả ndarray và mọi test cũ vẫn xanh, trong khi arm B crash thật trên
Kaggle ở ``ObjectPaste``/``GlobalRotScaleTrans``/``RandomFlip3D``/
``PointsRangeFilter``. Các test dưới dùng một lớp giả lập đúng những method mà
pipeline vendor gọi, để lỗi mất type không thể tái phát mà không ai biết.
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


# ---------------------------------------------------------------- BasePoints


class _FakePoints:
    """Giả lập ``mmdet3d.core.points.BasePoints`` **khít** với vendor.

    Cài đúng những gì pipeline vendor gọi (``transforms_3d.py`` /
    ``formating.py``): ``coord``, ``rotate``, ``translate``, ``scale``,
    ``flip``, ``in_range_3d``, ``tensor``.

    **Cố ý KHÔNG cài ``__array__``.** Vendor cũng không có (``base_points.py``):
    nó là class Python thuần, bọc ``torch.Tensor`` ở ``.tensor``, **có**
    ``__len__`` (dòng 348) và ``__getitem__`` (dòng 274) — và ``__getitem__(int)``
    trả một **``BasePoints`` mới**, không phải một hàng số.

    Chính tổ hợp đó làm ``np.asarray(points)`` nổ thật trên kernel v8: NumPy
    thấy object như sequence, lặp 268112 lần, mỗi lần nhận một object ⇒

        ValueError: setting an array element with a sequence. The requested
        array has an inhomogeneous shape after 1 dimensions. The detected
        shape was (268112,) + inhomogeneous part.

    Bản trước của fake này **có** ``__array__`` nên ``np.asarray`` chạy trót
    lọt trong test mà nổ thật trên GPU — fake dễ hơn thật ⇒ test xanh ⇒ lỗi lọt
    8 lượt kernel. Đừng nới lại.
    """

    def __init__(self, tensor, points_dim=5, attribute_dims=None):
        self.tensor = np.asarray(tensor, dtype=np.float32)
        self.points_dim = points_dim
        self.attribute_dims = attribute_dims

    def __len__(self):
        return self.tensor.shape[0]

    def __getitem__(self, item):
        """Như vendor: trả ``BasePoints`` mới, **không** trả hàng số.

        Phải raise ``IndexError`` khi ra ngoài biên — protocol sequence của NumPy
        dựa vào đó để dừng. Vendor cũng vậy: ``self.tensor[item]`` với torch
        raise ``IndexError``. Thiếu chỗ này thì ``np.asarray`` lặp **vô hạn**
        (slice rỗng không bao giờ báo lỗi) và test treo thay vì nổ.
        """
        if isinstance(item, int):
            if not -len(self) <= item < len(self):
                raise IndexError(item)
            return type(self)(
                self.tensor[item : item + 1], self.points_dim, self.attribute_dims
            )
        return type(self)(self.tensor[item], self.points_dim, self.attribute_dims)

    @property
    def coord(self):
        return self.tensor[:, :3]

    def rotate(self, angle):
        self.tensor[:, 0] = self.tensor[:, 0]  # method co mat la du
        return self.tensor

    def translate(self, offset):
        self.tensor[:, :3] += offset
        return self.tensor

    def scale(self, factor):
        self.tensor[:, :3] *= factor
        return self.tensor

    def flip(self, direction):
        return self.tensor

    def in_range_3d(self, rng):
        return np.ones(len(self), dtype=bool)


def _fake_pipeline_tail(points):
    """Ba method vendor gọi ngay sau ``PlumeCacheTransform`` trong arm B."""
    points.coord                       # ObjectPaste:  points.coord.numpy()
    points.rotate(0.1)                 # GlobalRotScaleTrans
    points.flip("horizontal")          # RandomFlip3D
    points.in_range_3d(None)           # PointsRangeFilter
    return points


def test_transform_preserves_basetype(tmp_path):
    """Type của ``points`` phải giữ nguyên — không được hạ xuống ndarray."""
    cache_path = tmp_path / "cache.npz"
    _write_cache(cache_path, "tok-1", np.ones((7, 5), dtype=np.float32))
    transform = PlumeCacheTransform(cache_path=str(cache_path))
    original = _FakePoints(np.zeros((100, 5), dtype=np.float32))

    out = transform({"points": original, "metadata": {"token": "tok-1"}})

    assert type(out["points"]) is _FakePoints, (
        f"transform trả {type(out['points']).__name__}; pipeline vendor cần "
        "__FakePoints/BasePoints, không phải ndarray"
    )
    assert len(out["points"]) == 107


def test_transform_survives_the_vendor_pipeline_tail(tmp_path):
    """Đây là test khoá lỗi: arm B phải qua được ObjectPaste/GRS/Flip/Filter."""
    cache_path = tmp_path / "cache.npz"
    _write_cache(cache_path, "tok-1", np.ones((7, 5), dtype=np.float32))
    transform = PlumeCacheTransform(cache_path=str(cache_path))

    out = transform({"points": _FakePoints(np.zeros((100, 5), dtype=np.float32)),
                    "metadata": {"token": "tok-1"}})

    # Nếu transform trả ndarray, dòng dưới nổ AttributeError y như trên Kaggle.
    _fake_pipeline_tail(out["points"])


def test_transform_keeps_points_dim_and_attribute_dims(tmp_path):
    """Bọc lại phải giữ ``points_dim`` và ``attribute_dims`` (timestamp sweeps)."""
    cache_path = tmp_path / "cache.npz"
    _write_cache(cache_path, "tok-1", np.ones((2, 5), dtype=np.float32))
    transform = PlumeCacheTransform(cache_path=str(cache_path))
    original = _FakePoints(
        np.zeros((10, 5), dtype=np.float32),
        points_dim=5,
        attribute_dims={"timestamp": 4},
    )

    out = transform({"points": original, "metadata": {"token": "tok-1"}})

    assert out["points"].points_dim == 5
    assert out["points"].attribute_dims == {"timestamp": 4}


def test_transform_rejects_cache_with_wrong_column_count(tmp_path):
    """Cache 4 cột mà points 5 cột ⇒ phải raise, không được concat mù."""
    cache_path = tmp_path / "cache.npz"
    np.savez_compressed(
        cache_path,
        tokens=np.array(["tok-1"]),
        offsets=np.array([0, 2]),
        points=np.zeros((2, 4), dtype=np.float32),
    )
    transform = PlumeCacheTransform(cache_path=str(cache_path))

    with pytest.raises((ValueError, IndexError)):
        transform({"points": _FakePoints(np.zeros((10, 5), dtype=np.float32)),
                   "metadata": {"token": "tok-1"}})


def test_ndarray_input_still_returns_ndarray(tmp_path):
    """Không có mmdet3d (laptop) thì ``_like`` trả ndarray — đường cũ không đổi."""
    cache_path = tmp_path / "cache.npz"
    _write_cache(cache_path, "tok-1", np.ones((3, 5), dtype=np.float32))
    transform = PlumeCacheTransform(cache_path=str(cache_path))

    out = transform({"points": np.zeros((4, 5), dtype=np.float32),
                     "metadata": {"token": "tok-1"}})

    assert isinstance(out["points"], np.ndarray)
    assert out["points"].shape == (7, 5)


def test_as_array_reads_tensor_instead_of_iterating_the_object(tmp_path):
    """``_as_array`` phải đọc ``.tensor``, không được ``np.asarray(obj)``.

    ``BasePoints`` thật không có ``__array__``/``__len__`` (``base_points.py:7``).
    ``np.asarray`` duyệt nó như sequence các thuộc tính ⇒ mảng răng cưa ⇒

        ValueError: setting an array element with a sequence...

    Đã nổ thật trên kernel v8 ở ``plume_cache_transform.py:73``. Test này ghim
    hành vi đúng trên một object **không** có ``__array__``, giống hệt vendor.
    """
    from spray.plume_cache_transform import _as_array

    raw = np.arange(20, dtype=np.float32).reshape(4, 5)
    points = _FakePoints(raw)  # không có __array__, không có __len__

    got = _as_array(points)

    assert isinstance(got, np.ndarray)
    assert got.shape == (4, 5), got.shape
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, raw)


def test_transform_works_when_points_lack_dunder_array(tmp_path):
    """Cả transform phải chạy với object không có ``__array__``."""
    import numpy as np

    from spray.plume_cache_transform import PlumeCacheTransform

    cache_path = tmp_path / "cache.npz"
    np.savez(
        cache_path,
        tokens=np.array(["tok"]),
        offsets=np.array([0, 2], dtype=np.int64),
        points=np.array([[1, 0, 0, 0, 1], [2, 0, 0, 0, 1]], dtype=np.float32),
    )

    transform = PlumeCacheTransform(str(cache_path))
    raw = np.zeros((10, 5), dtype=np.float32)
    results = {"points": _FakePoints(raw), "metadata": {"token": "tok"}}

    out = transform(results)

    assert out["points_clean"].shape == (10, 5)
    assert isinstance(out["points"], _FakePoints), "phải giữ type"
    assert out["points"].tensor.shape == (12, 5), out["points"].tensor.shape
    assert out["spray_stats"]["injected"] == 2

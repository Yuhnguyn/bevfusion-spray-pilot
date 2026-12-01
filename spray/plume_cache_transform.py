"""Transform mmdet3d đọc plume đã sinh sẵn từ cache — KHÔNG có trạng thái.

Generator plume có trạng thái (cụm sống qua frame), nên để dataloader nhiều
worker tự sinh plume là sai: mỗi worker một ``PlumeState`` riêng và mỗi worker
chỉ thấy một phần frame, nên mật độ plume thưa đi mà không báo lỗi. Builder
(`scripts/build_plume_cache.py`) sinh plume **một lần, tuần tự**; transform này
chỉ tra ``token -> (M, 5)``, nên mật độ không phụ thuộc số worker.
"""

from __future__ import annotations

import pathlib

import numpy as np

try:  # pragma: no cover - chỉ chạy trong môi trường MIT đã pin
    from mmdet3d.datasets import PIPELINES
except Exception:  # noqa: BLE001 - laptop không có mmdet3d
    PIPELINES = None


def _register(cls):
    if PIPELINES is None:
        return cls
    return PIPELINES.register_module()(cls)


class PlumeCache:
    """Tra cứu ``token -> (M, 5)`` từ một file ``.npz`` (tokens, offsets, points)."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        with np.load(self.path) as payload:
            self._tokens = [str(t) for t in payload["tokens"]]
            self._offsets = payload["offsets"].astype(np.int64)
            self._points = payload["points"].astype(np.float32)
        self._index = {t: i for i, t in enumerate(self._tokens)}

    def get(self, token: str) -> np.ndarray:
        """Điểm của ``token``. **Copy** — caller sửa cũng không ảnh hưởng cache."""
        if token not in self._index:
            raise KeyError(
                f"{self.path}: no cached plume for token {token!r} "
                f"({len(self._tokens)} tokens in cache)"
            )
        i = self._index[token]
        return self._points[int(self._offsets[i]) : int(self._offsets[i + 1])].copy()

    def __len__(self) -> int:
        return len(self._tokens)


@_register
class PlumeCacheTransform:
    """Nối điểm plume đã cache vào ``points``, giữ ``points_clean`` nguyên bản.

    **Phải giữ type ``BasePoints`` của ``results["points"]``.** Các bước sau
    trong ``train_pipeline`` vendor gọi method của ``BasePoints`` chứ không
    phải ndarray: ``ObjectPaste`` (``points.coord.numpy()``),
    ``GlobalRotScaleTrans`` (``.rotate/.translate/.scale``), ``RandomFlip3D``
    (``.flip``), ``PointsRangeFilter`` (``.in_range_3d``), và
    ``DefaultFormatBundle3D`` assert ``isinstance(..., BasePoints)``. Trả
    ndarray thuần ⇒ arm B crash ngay bước kế tiếp, plume không bao giờ tới
    model mà không có dấu hiệu gì ngoài ``AttributeError``.
    """

    def __init__(self, cache_path, enabled: bool = True, **kwargs):
        self.cache = PlumeCache(cache_path)
        self.enabled = bool(enabled)

    def __call__(self, results: dict) -> dict:
        original = results["points"]
        points = _as_array(original)
        results["points_clean"] = points.copy()
        if not self.enabled:
            return results
        metadata = results.get("metadata") or {}
        token = str(metadata.get("token", results.get("token", "")))
        detections = self.cache.get(token)
        if detections.size == 0:
            return results

        merged = np.concatenate([points, detections], axis=0)
        results["points"] = _like(original, merged)
        results["spray_stats"] = {"injected": int(detections.shape[0])}
        return results


def _as_array(points) -> np.ndarray:
    """Đọc ``points`` ra ndarray ``(N, D)`` float32, chịu được cả ``BasePoints``.

    **Không** dùng ``np.asarray(points)``. ``BasePoints`` là class Python thuần
    (``base_points.py:7``) bọc ``torch.Tensor`` ở ``.tensor``, **không** có
    ``__array__``/``__len__``. NumPy vì thế duyệt nó như một sequence các thuộc
    tính, ra mảng răng cưa, và nổ thật trên kernel v8:

        File "spray/plume_cache_transform.py", line 73, in __call__
            points = np.asarray(original, dtype=np.float32)
        ValueError: setting an array element with a sequence. The requested array
        has an inhomogeneous shape after 1 dimensions. The detected shape was
        (268112,) + inhomogeneous part.

    Laptop không có mmdet3d nên test cũ chỉ thấy ndarray và không bắt được lỗi
    này — đó là lý do nó lọt tới lượt GPU thứ 8.
    """
    if isinstance(points, np.ndarray):
        return np.asarray(points, dtype=np.float32)
    tensor = getattr(points, "tensor", None)
    if tensor is not None:
        # Vendor giữ ``torch.Tensor`` (``base_points.py:31``); một số fake trong
        # test giữ ndarray. Chịu cả hai.
        if hasattr(tensor, "detach"):
            tensor = tensor.detach().cpu().numpy()
        return np.asarray(tensor, dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def _like(original, array: np.ndarray):
    """Bọc ``array`` lại đúng type của ``original``, giữ ``points_dim``/``attribute_dims``.

    Laptop không có mmdet3d nên ``original`` là ndarray — trả thẳng. Trên môi
    trường MIT đã pin, ``original`` là ``BasePoints`` và phải dựng lại bằng
    ``type(original)`` + metadata của chính nó, nếu không các bước sau
    (``ObjectPaste``/``GlobalRotScaleTrans``/``RandomFlip3D``/
    ``PointsRangeFilter``/``DefaultFormatBundle3D``) sẽ nhận ndarray và nổ.
    """
    if isinstance(original, np.ndarray):
        return array

    cls = type(original)
    points_dim = getattr(original, "points_dim", array.shape[-1])
    attribute_dims = getattr(original, "attribute_dims", None)
    if merged_dim := array.shape[-1]:
        if merged_dim != points_dim:
            raise ValueError(
                f"plume cache có {merged_dim} cột nhưng points có points_dim="
                f"{points_dim}; cache phải cùng số cột (config use_dim)"
            )
    return cls(array, points_dim=points_dim, attribute_dims=attribute_dims)

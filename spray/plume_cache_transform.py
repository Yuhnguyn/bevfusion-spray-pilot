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
    """Nối điểm plume đã cache vào ``points``, giữ ``points_clean`` nguyên bản."""

    def __init__(self, cache_path, enabled: bool = True, **kwargs):
        self.cache = PlumeCache(cache_path)
        self.enabled = bool(enabled)

    def __call__(self, results: dict) -> dict:
        points = np.asarray(results["points"], dtype=np.float32)
        results["points_clean"] = points.copy()
        if not self.enabled:
            return results
        metadata = results.get("metadata") or {}
        token = str(metadata.get("token", results.get("token", "")))
        detections = self.cache.get(token)
        if detections.size == 0:
            return results
        results["points"] = np.concatenate([points, detections], axis=0)
        results["spray_stats"] = {"injected": int(detections.shape[0])}
        return results

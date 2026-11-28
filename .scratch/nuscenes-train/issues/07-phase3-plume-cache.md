# Ticket 07 — Phase 3: cache plume offline (transform + builder)

**Skill:** không
**PHỤ THUỘC:** ticket 06 đã commit (`1b83d47`).
`git status` phải sạch ngoài `.scratch/`.

## Mục tiêu (một câu)

Sinh plume **một lần, tuần tự, đúng chu kỳ 0,1 s** rồi ghi ra `.npz` keyed theo
token, để dataloader nhiều worker chỉ việc tra cứu — nhờ đó mật độ plume không
phụ thuộc số worker.

## Bối cảnh — vì sao phải cache

`PlumeTransform` **có trạng thái**: nó giữ `self._state` (một `PlumeState`).
Cụm bụi sống qua nhiều frame, trôi theo vận tốc, tan dần. Dataloader chia frame
giữa `num_workers` process; mỗi process có một `PlumeState` **riêng**, và frame
liên tiếp thường rơi vào 4 process khác nhau. Hệ quả: mỗi worker chỉ thấy ~1/4
số frame ⇒ trạng thái không bao giờ tích luỹ đủ ⇒ **mật độ plume thưa đi một
cách âm thầm**, không có lỗi nào bật ra.

Cache keyed theo token làm điều đó thành bất khả: mỗi frame chỉ tra một khoá.

### Ba lỗi của bản plan cũ — brief này đã sửa, agent đừng lặp lại

Bản plan (`.hermes/plans/2026-11-26_164632-nuscenes-train-plume-ab.md` dòng
1244–1360) có **bốn** chỗ sai. Đã kiểm bằng code, đây là bản đúng:

**Lỗi 1 — `build_nuscenes_context` trả 3 giá trị, plan gọi 2.**
Plan dòng 1265: `context, boxes = build_nuscenes_context(...)` ⇒ `ValueError:
too many values to unpack`. Ticket 06 đổi chữ ký thành
`-> tuple[PlumeContext, np.ndarray, str]`. Phải viết
`context, boxes, vehicle_class = build_nuscenes_context(...)`.

**Lỗi 2 — plan hardcode `vehicle_class="crafter"` (dòng 1281).**
Sai cho xe con: bảng `crafter` nặng hơn `golf` 1,59× ở 100 km/h (35,86 vs 22,56
cụm/frame). Phải truyền `vehicle_class` mà ticket 06 trả về.

**Lỗi 3 — tên field kết quả (plan đúng, nhưng ghi ra đây để khỏi đoán).**
Đã kiểm bằng `dataclasses.fields`:

```
PlumeResult   = ['points_clean', 'stats']
RaycastResult = ['detections', 'real_points', 'stats']
```

Nên dùng `result.points_clean` và `cast.detections` — **cả hai đều có thật**.
Đừng `hasattr` dò, đừng đoán tên khác.

**Lỗi 4 (nặng nhất) — plan định chạy cả SSPP qua `nuscenes_boxes_to_plume`.**
SSPP `gt_boxes` đã là **9 cột đúng quy ước generator**:

```
[x, y, z_BOTTOM, length, width, height, yaw, vx, vy]
[20.7786, -0.021, -0.14525, 6.8328, 2.4206, 2.6189, -0.024, 19.444, 0.0]
```

Đo thật: cho box này qua `nuscenes_boxes_to_plume` thì
`z: -0.145 → -1.454` (trừ h/2 lần nữa, box lún 1,3 m xuống đất) và
`length: 6.83 → 2.42` (lấy nhầm width, box xoay 90°).

⇒ **Hai dataset phải dùng hai hàm đổi quy ước khác nhau.** Builder nhận tham
số `box_convention` với hai giá trị `"nuscenes"` / `"sspp"`, và `"sspp"` chỉ
lọc lớp + chọn xe dẫn, **không** đổi gì.

## Việc phải làm

Bốn file mới, hai file sửa.

### A. `scripts/__init__.py` (mới, rỗng)

Không tồn tại. Test cần `from scripts.build_plume_cache import ...`.

### B. `spray/plume_cache_transform.py` (mới)

```python
"""Transform mmdet3d đọc plume đã sinh sẵn từ cache — KHÔNG có trạng thái."""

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
```

### C. `spray/nuscenes_context.py` — thêm `explain_lead_selection`

Plan dòng 1320 có code nhưng dùng `PLUME_BOX_DIM`, một hằng **không tồn tại
trong repo**. Sửa thành hằng cục bộ trong module:

```python
PLUME_BOX_DIM = 9   # [x, y, z_đáy, dài, rộng, cao, yaw, vx, vy]


def explain_lead_selection(
    boxes: np.ndarray,
    *,
    max_range_m: float = 50.0,
    max_lateral_m: float = 5.0,
    ahead_only: bool = True,
) -> dict[str, int]:
    """Đếm lý do loại, dùng cho log/census. Cùng điều kiện với ``select_lead_box``.

    Thứ tự lọc khớp ``_lead_index``: phía sau → quá xa → lệch làn. ``selected``
    là 1 nếu có ít nhất một box qua hết ba cửa, ngược lại 0.
    """
    if boxes is None or np.asarray(boxes).size == 0:
        return {"no_box": 1, "behind": 0, "too_far": 0, "off_lane": 0, "selected": 0}
    array = np.asarray(boxes, dtype=np.float64).reshape(-1, PLUME_BOX_DIM)
    if ahead_only:
        behind = int((array[:, 0] <= 0.0).sum())
        ahead = array[array[:, 0] > 0.0]
    else:
        behind = 0
        ahead = array
    too_far = int((ahead[:, 0] > max_range_m).sum())
    near = ahead[ahead[:, 0] <= max_range_m]
    off_lane = int((np.abs(near[:, 1]) > max_lateral_m).sum())
    return {
        "no_box": 0,
        "behind": behind,
        "too_far": too_far,
        "off_lane": off_lane,
        "selected": 1 if len(near) - off_lane > 0 else 0,
    }
```

### D. `scripts/build_plume_cache.py` (mới)

Điểm quan trọng — **khác plan**:

```python
def build_cache(
    dataset,
    *,
    road_z_m: float,
    substeps: int,
    frames_per_scene: int = 0,
    base_seed: int = 0,
    box_convention: str = "nuscenes",
    config=None,
) -> dict:
```

`box_convention` quyết định đường đổi box:

| | `"nuscenes"` | `"sspp"` |
|---|---|---|
| đổi quy ước | `nuscenes_boxes_to_plume` (z→đáy, đảo w↔l) | **không đổi** — đã 9 cột |
| lọc lớp | `("car","truck")` | `("Car","Van")` (SSPP ghi hoa) |
| chọn xe dẫn | `select_lead_box` | `select_lead_box` (vẫn đi qua) |
| `vehicle_class` | theo box được chọn | theo `gt_names` của box đó |

Giá trị khác hai cái trên ⇒ `ValueError`.

Vòng lặp, theo đúng thứ tự thời gian **trong từng scene**:

```python
order = sorted(
    range(len(dataset.infos)),
    key=lambda i: (dataset.infos[i]["scene_token"], dataset.infos[i]["timestamp"]),
)
state = PlumeState()          # dùng MỘT state xuyên scene
for position in order:
    info = dataset.infos[position]
    token = str(info["token"])
    points = np.asarray(dataset.load_points(info), dtype=np.float32)
    context, boxes, vehicle_class = build_nuscenes_context(
        info, frame_index=int(info.get("frame_index", 0)),
        epoch=0, road_z_m=road_z_m, base_seed=base_seed,
    )
    if box_convention == "sspp":
        boxes = _sspp_boxes(info)              # không đổi quy ước
        vehicle_class = _sspp_vehicle_class(info)
    ...
```

**`PlumeState` tự reset khi `scene_token` đổi** — đã kiểm
`plume_state.py:391` (`if context.scene_token != self._scene_token: ... reset`).
Nên dùng một `state` xuyên suốt là **đúng**; đừng tạo state mới mỗi scene
(sẽ mất `warm_start` và làm frame đầu mỗi scene thưa bất thường).

Ghi ý nghĩa này vào docstring để người sau không "sửa" thành state-mỗi-scene.

Gọi generator:

```python
result = inject_plume_stateful(
    points, boxes, context, state,
    seed=base_seed, token=token, config=cfg,
    dt=0.1, substeps=substeps, vehicle_class=vehicle_class,
)
cast = raycast_frame(
    result.points_clean, state.select_alive(), table=table,
    road_z_m=road_z_m, rng=np.random.default_rng(base_seed),
)
detections[token] = np.asarray(cast.detections, dtype=np.float32).reshape(-1, 5)
```

**`dt=0.1` cố định, không phải `dt=timestamp_diff`.** Đây là chu kỳ cập nhật
của generator (`_UPDATE_CYCLE_TIME_S = 0.1`). nuScenes keyframe cách 0,5 s ⇒
`substeps=5`. Truyền `dt=0.5` một bước thì `prune` dùng `exp(−0,5/T)` ⇒ cụm
tan nhanh hơn 5× mỗi bước ⇒ **thưa** đi còn 0,23–0,67× tuỳ tốc độ.

Frame không có xe dẫn ⇒ entry rỗng, **vẫn có** trong cache:

```python
if boxes.shape[0] == 0:
    detections[token] = np.zeros((0, 5), dtype=np.float32)
    continue
```

**CLI:** `--infos`, `--dataset-root`, `--out`, `--road-z-m`, `--substeps`,
`--base-seed`, `--box-convention {nuscenes,sspp}`, `--limit`.

Hai marker bắt buộc ra stdout:

```
PLUME_CACHE tokens=<n> points=<N> empty=<k> out=<path>
PLUME_LEAD no_box=<a> behind=<b> too_far=<c> off_lane=<d> selected=<e>
```

`PLUME_LEAD` cộng dồn qua **mọi** frame, tính bằng `explain_lead_selection`.

## Test phải viết

### `tests/test_plume_cache_transform.py` — 5 test

Dùng `tmp_path` + helper `_write_cache(path, token, detections)` như plan dòng
893. Năm test:

| # | test | khẳng định |
|---|---|---|
| 1 | `test_appends_cached_detections_and_keeps_points_clean` | 100 điểm + 7 plume ⇒ `(107,5)`; `points_clean` bằng đúng 100 điểm vào |
| 2 | `test_two_calls_are_byte_identical` | gọi 2 lần cùng input ⇒ `array_equal` |
| 3 | `test_missing_token_raises_instead_of_silently_skipping` | `pytest.raises(KeyError)` |
| 4 | `test_disabled_is_a_passthrough` | `enabled=False` ⇒ `points == points_clean` |
| 5 | `test_cache_object_is_reused_without_mutation` | `cache.get(t)[0,0]=999` rồi `get(t)` lại ⇒ vẫn giá trị cũ |

### `tests/test_build_plume_cache.py` — 5 test

Plan có 3 test; thêm 2 test cho lỗi 4 (nặng nhất).

Helper `_FakeDataset` + `_info(...)` như plan dòng 1137–1160.

| # | test | khẳng định |
|---|---|---|
| 1 | `test_one_entry_per_token_and_offsets_line_up` | `tokens == ["t0","t1","t2"]`; `len(offsets) == len(tokens)+1`; `offsets[-1] == points.shape[0]` |
| 2 | `test_frame_without_a_lead_vehicle_gets_an_empty_entry` | `offsets.tolist() == [0,0]`; `points.shape == (0,5)`; **không** raise |
| 3 | `test_cache_is_reproducible` | chạy 2 lần ⇒ `array_equal` |
| 4 | `test_sspp_boxes_are_not_converted_twice` | `_sspp_boxes(info)` trả **y hệt** input: `np.array_equal(out, sspp)`; riêng `out[0,3] == 6.8328` (dài, **không** phải 2.4206 = width) và `out[0,2] == -0.145` (**không** phải −1.454) |
| 5 | `test_unknown_box_convention_raises` | `box_convention="foo"` ⇒ `ValueError` |

Test 4 khoá lỗi nặng nhất. **Đừng** kiểm bằng cách đếm số cụm sinh ra — đã thử
và không phân biệt được (21 cụm đúng vs 19 cụm sai, chênh trong nhiễu). Phải
so **thẳng giá trị box** sau khi qua `_sspp_boxes`. Số đo thật:

```
input : [20.7786 -0.021  -0.145   6.8328  2.4206  2.6189 -0.024 19.44 0.]
đúng  : [20.7786 -0.021  -0.145   6.8328  2.4206  2.6189 -0.024 19.44 0.]   array_equal True
qua nuscenes_boxes_to_plume (SAI):
        [20.7786 -0.021  -1.45445 2.4206  6.8328  2.6189 -0.024 19.44 0.]
                              ↑ lún 1,3 m   ↑ dài biến thành width
```

Nên `build_plume_cache.py` phải có hàm `_sspp_boxes(info, plume_classes=("Car","Van"))`
tách riêng để test gọi trực tiếp được:

```python
def _sspp_boxes(info: dict, plume_classes=("Car", "Van")) -> np.ndarray:
    """SSPP ``gt_boxes`` đã 9 cột đúng quy ước generator ⇒ lọc lớp, KHÔNG đổi gì."""
    boxes = np.asarray(
        info.get("gt_boxes", np.zeros((0, 9), np.float32)), np.float32
    ).reshape(-1, 9)
    names = np.asarray(info.get("gt_names", []))
    if plume_classes is None or names.size == 0:
        return boxes
    allowed = {str(n).lower() for n in plume_classes}
    keep = np.array([str(n).lower() in allowed for n in names], dtype=bool)
    return boxes[keep]
```

### `tests/test_nuscenes_context.py` — thêm 2 test

| # | test | khẳng định |
|---|---|---|
| 1 | `test_explain_counts_sum_to_the_input` | 4 box `[-5, 70, (20,y=9), 15]` ⇒ `{"no_box":0,"behind":1,"too_far":1,"off_lane":1,"selected":1}`; `sum(counts.values()) == 4` |
| 2 | `test_explain_reports_no_box_for_empty_input` | `explain_lead_selection(np.zeros((0,9)))` ⇒ `no_box == 1`, các khoá khác 0 |

## Thứ tự làm

1. `scripts/__init__.py` rỗng.
2. Viết **cả ba** file test trước (5 + 5 + 2 = 12 test).
3. Chạy: phải đỏ bằng `ModuleNotFoundError`.
4. Viết `spray/plume_cache_transform.py`, thêm `explain_lead_selection` vào
   `spray/nuscenes_context.py`, viết `scripts/build_plume_cache.py`.
5. Chạy tới **12 passed** ở ba file đó.
6. Chạy toàn repo.

## Cách chạy Python (bắt buộc)

`python` / `python3` / `pytest` / `pip` / `conda` trần **hỏng** — trỏ vào conda
23.9.0 và chết bằng `An unexpected error has occurred.`

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

`timeout` **không có** trên macOS. **Baseline hiện tại: 238 passed.**
Đọc ra số khác ⇒ DỪNG, báo PM.

Kỳ vọng sau khi xong: **250 passed** (238 + 12).

## Ràng buộc

- **KHÔNG** sửa `spray/plume.py`, `spray/plume_state.py`, `spray/plume_context.py`,
  `spray/raycast.py`, `spray/beam_model.py`, `spray/sspp_adapter.py`.
- **KHÔNG** sửa `mit/bevfusion/`.
- **KHÔNG** sửa test cũ. Chỉ **thêm** vào `tests/test_nuscenes_context.py`.
- **KHÔNG** thêm dependency ngoài numpy.
- **KHÔNG** chạy builder trên dữ liệu thật — chưa có `nuscenes_infos_*.pkl`
  trên đĩa. Task này chỉ code + test giả lập.
- Không `git commit`.

## Xong khi

1. `... -m pytest tests/test_plume_cache_transform.py tests/test_build_plume_cache.py tests/test_nuscenes_context.py -q`
   → **39 passed** (5 + 5 + 29).
2. `... -m pytest -q` toàn repo → **250 passed**, 0 failed, 0 skipped.
3. Ba invariant còn đúng:

```bash
grep -nE 'MAX_AGE_FACTOR =|RADIUS_MAX_M =' spray/plume_state.py
grep -c sample_wfh_mm spray/plume.py
grep -rn diffusion_alpha spray/ | wc -l
```

4. Chứng minh bằng số — chạy và in kết quả:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -c "
import numpy as np
from spray.nuscenes_context import explain_lead_selection
b = np.array([[-5,0,.3,4.6,1.9,1.75,0,0,0],[70,0,.3,4.6,1.9,1.75,0,0,0],
              [20,9,.3,4.6,1.9,1.75,0,0,0],[15,0,.3,4.6,1.9,1.75,0,0,0]], float)
c = explain_lead_selection(b)
print('explain =', c, '| tong =', sum(c.values()), '(ky vong 4)')
"
```

5. Ghi vào câu trả lời: số `passed` trước/sau, output ba lệnh invariant, và
   dòng `explain =` ở mục 4.

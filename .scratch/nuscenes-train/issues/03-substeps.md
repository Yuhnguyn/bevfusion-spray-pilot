# Ticket 03 — `substeps`: chạy đúng số chu kỳ 0,1 s khi frame dài hơn 0,1 s

## Bối cảnh

`spray/plume.py::inject_plume_stateful` nhận `dt` mặc định `_UPDATE_CYCLE_TIME_S = 0.1`
giây. `dt` được dùng cho **ba** việc, cả ba giả định một lần gọi = **một** chu kỳ 0,1 s:

1. `state.advance(dt, ...)` — đẩy cụm bay tới (dòng 366)
2. `state.prune(dt=dt, rng=rng)` — xác suất tan `exp(−Δt/T)` (dòng 369, xem
   `plume_state.py:566`)
3. `slab_length = |object_speed_mps| · dt` — độ dài khối sinh sau đuôi xe (dòng 402)

nuScenes keyframe cách nhau **0,5 s** (`[ĐO]`, p50 0,50 s). Nếu caller truyền `dt=0.5`
một lần thì cả ba đều sai.

### Hướng của lỗi — đo, không suy luận

Đo bằng cách gọi hàm nhiều lần trong một frame (mô phỏng `substeps` trước khi implement),
cùng **8 giây** mô phỏng, ego đứng yên, `vehicle_class="golf"`, tắt lọc range:

```
tốc độ   target paper   ĐÚNG dt=0,1×5   LỖI dt=0,5×1   tỉ lệ
  60 km/h          9            13,0             3,0    0,23×
  80 km/h         18            18,0            13,0    0,72×
 100 km/h         23            19,0            12,8    0,67×
 130 km/h         25            24,2            12,4    0,51×
```

`target` = `visible_cluster_count_for_speed(speed, PlumeConfig(), "golf")`.

**Lỗi làm cụm THƯA đi, không phải dày lên.** Nguyên nhân: `prune` dùng
`survival = exp(−dt / ttl)` (`plume_state.py:566`). Một bước `dt = 0,5` giết cụm với xác
suất `1 − exp(−0,5/T)` ≈ 5× lớn hơn `1 − exp(−0,1/T)`. Cụm sinh ra bằng nhau nhưng chết
nhanh hơn nhiều, nên số cụm sống giảm.

Nghĩa là `dt=0,5` **không** phải "cụm sống 5× quá lâu" như ghi trong plan cũ và trong các
ghi chú trước (dòng cũ "cụm sống lâu gấp 5 lần", "mật độ dày ~5×", "sai ~28×"). Đó là
**sai**. Con số đúng: mật độ thưa **0,2–0,7×** tuỳ tốc độ, nặng nhất ở tốc độ thấp.

Cộng với bảng tia đã sửa (`af67bb7`, bụi gần từ 0 tia → có tia), tổng sai **không phải**
"dày 28×" mà là hai lỗi **ngược chiều**, phải đo lại trên dữ liệu thật sau khi sửa cả hai.

**User đã chốt (2026-11-27): được phép sửa `spray/plume.py`.** Đây là sửa **bộ tích phân**
(chia một bước lớn thành N bước nhỏ), **không** đổi một tham số vật lý nào.

## Việc phải làm

### 1. Thêm tham số `substeps` vào `inject_plume_stateful` (dòng 307)

Signature hiện tại (dòng 307–323):

```python
def inject_plume_stateful(
    points: np.ndarray,
    boxes: np.ndarray,
    context,
    state,
    *,
    seed: int,
    token: str = "",
    config: PlumeConfig | None = None,
    dt: float = _UPDATE_CYCLE_TIME_S,
    wet_ground: WetGroundConfig | None = None,
    vehicle_class: str = "crafter",
    sample_water_film: bool = True,
    water_film_mm: float | None = None,
) -> PlumeResult:
```

Thêm **một** dòng ngay sau `dt: float = _UPDATE_CYCLE_TIME_S,`:

```python
    substeps: int = 1,
```

Ngữ nghĩa: `dt` là độ dài **một** chu kỳ; tổng thời gian một lần gọi là
`dt * substeps`. Keyframe 0,5 s dùng `dt=0.1, substeps=5` — **không** dùng
`dt=0.5, substeps=1`.

### 2. Docstring — thêm một gạch đầu dòng

Thêm vào danh sách gạch đầu dòng (sau gạch về mức ẩm, trước đoạn "Box theo quy ước
adapter"):

```
    - ``substeps``: số chu kỳ ``dt`` gộp trong một lần gọi. ``dt`` là độ dài
      **một** chu kỳ; tổng thời gian là ``dt * substeps``. Frame 0,1 s (SSPP)
      dùng ``substeps = 1``; keyframe 0,5 s (nuScenes) dùng ``dt = 0.1,
      substeps = 5``. Không đổi mô hình — chỉ chạy đúng số chu kỳ.
```

### 3. Thân hàm — bọc `advance`/`prune` + vòng box trong `substeps`

Đọc lại file trước khi sửa vì dòng đã trôi. Trạng thái hiện tại:

```
362      box_arr = _as_boxes(boxes)
363      rng = _rng(seed, token or context.scene_token)
364      stats = PlumeStats()
365
366–369  state.advance(dt, ...) ; expired = state.prune(dt=dt, rng=rng)
370
371–384  khối wfh (if water_film_mm ... elif sample_water_film ... else ...)
385
386      spawned = 0
387      assumed = False
388–447  for index, box in enumerate(box_arr):   ... toàn bộ thân vòng ...
448
449      stats.clusters = len(state.select_alive())
```

**Ba thay đổi:**

**(a)** Khối `wfh` (371–384) giữ **nguyên văn**, nằm **ngoài** vòng `substeps` — mỗi lần gọi
chỉ lấy mẫu `wfh` **một** lần.

**(b)** Khối `advance`+`prune` (366–369) **di chuyển xuống** vào đầu vòng `substeps`. Ban đầu
nó nằm **trên** khối wfh; sau khi sửa nó nằm **dưới**. Đây là chỗ dễ nhầm nhất.

**(c)** Vòng `for index, box` (388–447) **lùi thêm 4 cột**.

Kết quả phải đúng như sau (từ dòng 362):

```python
    box_arr = _as_boxes(boxes)
    rng = _rng(seed, token or context.scene_token)
    stats = PlumeStats()

    # ... khối wfh 371–384 giữ NGUYÊN VĂN, nằm ở đây, ngoài vòng substeps ...

    steps = max(1, int(substeps))
    spawned = 0
    assumed = False
    expired = 0
    for _ in range(steps):
        state.advance(
            dt, ego_velocity=np.array([context.ego_speed_mps, 0.0, 0.0])
        )
        expired += state.prune(dt=dt, rng=rng)

        for index, box in enumerate(box_arr):
            # ... toàn bộ thân vòng 388–447, chỉ lùi thêm 4 cột ...
            if created:
                stats.eligible_boxes += 1
                stats.clusters_spawned += len(created)
                spawned += len(created)
                assumed = assumed or any(
                    cluster.velocity_assumed for cluster in created
                )

    stats.clusters = len(state.select_alive())
```

`expired` là **tổng** qua các bước (`+=`), không phải gán. `spawned`, `assumed`,
`stats.eligible_boxes`, `stats.clusters_spawned` cũng tích luỹ — vì thế khai báo **ngoài**
vòng.

### 4. Marker `PLUME_STATE` — thêm `substeps`

Trong `print("PLUME_STATE ...")` (dòng 454–462), thêm ngay sau `frame=`:

```python
        f"substeps={steps} "
```

### 5. `substeps=1` phải là no-op tuyệt đối

Không test cũ nào được đổi kỳ vọng. Nếu có test đỏ, đó là **lỗi ở bước 3** — sửa code,
không sửa test.

## Test phải viết

**Files:** tạo `tests/test_plume_substeps.py`

**Chú ý — test trong plan cũ (`Task T3`, dòng 297–367) SAI, không dùng.** Nó khẳng định
`dt=0.5, substeps=1` cho **ít hơn 0,5 × target**, nhưng đo thật cho **0,67 × target** ở
100 km/h ⇒ test đó đỏ ngay cả với code đúng. Viết theo bảng dưới.

Ba test, dùng đúng số đã đo:

```python
"""``inject_plume_stateful`` phải chạy đúng số chu kỳ 0,1 s, không phụ thuộc ``dt``."""

import numpy as np
import pytest

from spray.plume import (
    PlumeConfig,
    inject_plume_stateful,
    visible_cluster_count_for_speed,
)
from spray.plume_context import PlumeContext
from spray.plume_state import PlumeState, PlumeStateConfig

BOX = np.array([[20.0, 0.0, 0.0, 4.25, 2.02, 1.50, 0.0, 0.0, 0.0]], dtype=np.float32)


def _context(speed_kmh, frame_index):
    return PlumeContext(
        scene_token="scene-substeps",
        frame_index=frame_index,
        epoch=0,
        sensor_origin=np.zeros(3, dtype=np.float64),
        # ego đứng yên: cô lập hiệu ứng ``dt`` khỏi hiệu ứng cụm bị đẩy quá 50 m.
        ego_speed_mps=0.0,
        object_speed_mps=speed_kmh / 3.6,
        wfh_mm=1.0,
        road_z_m=-0.36,
    )


def _state():
    # Tắt lọc range: ở 100 km/h cụm bay tới ~47 m sau 8 s, chạm trần 50 m
    # và bị ``select_alive`` loại — đó là hành vi khác, không phải lỗi ``dt``.
    return PlumeState(PlumeStateConfig(min_range_m=0.0, max_range_m=float("inf")))


def _steady_alive(speed_kmh, dt, substeps, frames, seed=0):
    state = _state()
    clean = np.zeros((10, 5), dtype=np.float32)
    seen = []
    for index in range(frames):
        inject_plume_stateful(
            clean,
            BOX,
            _context(speed_kmh, index),
            state,
            seed=seed,
            config=PlumeConfig(),
            dt=dt,
            substeps=substeps,
            vehicle_class="golf",
        )
        seen.append(len(state.select_alive()))
    return float(np.mean(seen[-5:]))


@pytest.mark.parametrize("speed_kmh", [60.0, 100.0, 130.0])
def test_substeps_recover_the_paper_cycle(speed_kmh):
    """``dt=0.1, substeps=5`` phải khớp ``dt=0.1, substeps=1`` — cùng tổng thời gian."""
    target = visible_cluster_count_for_speed(speed_kmh, PlumeConfig(), "golf")
    assert target > 0
    # 16 frame × 0,5 s = 80 frame × 0,1 s = 8 s
    reference = _steady_alive(speed_kmh, 0.1, 1, frames=80)
    long_frame = _steady_alive(speed_kmh, 0.1, 5, frames=16)
    assert reference == pytest.approx(target, rel=0.35)
    assert long_frame == pytest.approx(reference, rel=0.20)


def test_single_step_long_frame_thins_out():
    """Chứng minh lỗi cũ: ``dt=0,5`` một bước làm cụm THƯA đi, không dày lên.

    Đo thật (ego đứng yên, 8 s): 100 km/h cho 12,8 cụm thay vì 19,0 ⇒ 0,67×.
    Dùng ngưỡng rộng ``< 0,85 ×`` để test không giòn; điều cần khẳng định là
    **thưa hơn**, không phải một tỉ lệ chính xác.
    """
    reference = _steady_alive(100.0, 0.1, 1, frames=80)
    broken = _steady_alive(100.0, 0.5, 1, frames=16)
    assert broken < 0.85 * reference
```

**Bốn điều bắt buộc trong test này, đừng bỏ:**

1. `ego_speed_mps=0.0` — nếu ego chạy 100 km/h, `advance` đẩy cụm ra xa theo `dt` và cụm
   bay khỏi 50 m, làm phép đo lẫn hai hiệu ứng.
2. `PlumeStateConfig(min_range_m=0.0, max_range_m=float("inf"))` — mặc định là `2.5 / 50.0`
   (`plume_state.py:143-144`), và ở 100 km/h cụm tới ~47 m sau 8 s nên chạm trần.
3. `vehicle_class="golf"` — `_CLUSTER_VISIBLE_BY_SPEED` chỉ có `crafter` và `golf`; lớp khác
   ném `ValueError: expected one of crafter, golf`.
4. So **cùng tổng thời gian**: 16 frame × 0,5 s = 80 frame × 0,1 s = 8 s. So 16 frame với
   80 frame mà không quy đổi thời gian là so sai.

`rel=0.35` và `rel=0.20` là rộng có chủ ý — quá trình ngẫu nhiên, 5 frame cuối vẫn dao động.
Đo thật cho 13,0 / 18,0 / 19,0 / 24,2 so với target 9 / 18 / 23 / 25, nên sai lệch lớn nhất
là 13,0 vs 9 (1,44×) ở 60 km/h.

## Cách chạy Python trong repo này (đọc trước, đừng đoán)

`python` / `python3` / `pytest` trần **hỏng** — trỏ vào conda 23.9.0 và chết bằng:

```
An unexpected error has occurred. Conda has prepared the above report.
```

Đừng chạy `python`, `python3`, `pip install`, `conda activate`. Luôn dùng:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

Baseline **hiện tại: 207 passed**. `timeout` **không có** trên macOS — đừng bọc lệnh bằng nó.

## Ràng buộc

- **KHÔNG** đổi hằng số vật lý: `MAX_AGE_FACTOR` = `12.0`, `RADIUS_MAX_M` = `float("inf")`,
  `RADIUS_SIGMA` = `0.8`, `DEFAULT_DT_S` = `0.1`, `_UPDATE_CYCLE_TIME_S` = `0.1`,
  `SPAWN_BOX_WIDTH_M` = `3.4`.
- **KHÔNG** đổi `_CLUSTER_VISIBLE_BY_SPEED`, `visible_cluster_count_for_speed`,
  `steady_state_alive_factor`, `PlumeConfig`.
- **KHÔNG** đổi mặc định `min_range_m` / `max_range_m` của `PlumeStateConfig`. Test truyền
  giá trị riêng, không sửa default.
- **KHÔNG** sửa `spray/plume_state.py`, `spray/raycast.py`, `spray/beam_model.py`,
  `spray/plume_transform.py`.
- **KHÔNG** sửa test cũ để nó pass.
- **KHÔNG** gọi `inject_plume_stateful` N lần từ ngoài để thay `substeps` — mỗi lần gọi sinh
  thêm một lứa cụm.
- Không thêm dependency. Không commit.

## Xong khi

1. `CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest tests/test_plume_substeps.py -q`
   → **4 passed** (3 tham số hoá + 1).
2. `... -m pytest -q` toàn repo → **211 passed**, 0 failed, 0 skipped.
3. Bốn invariant còn đúng:

```bash
grep -nE 'MAX_AGE_FACTOR|RADIUS_MAX_M' spray/plume_state.py   # 12.0 / float("inf")
grep -c sample_wfh_mm spray/plume.py                          # 3
grep -rn diffusion_alpha spray/ | wc -l                       # 0
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -c \
  "from spray.beam_model import load_beam_table as a, load_nuscenes_beam_table as b; \
   print(len(a().elevation_deg), len(b().elevation_deg))"     # 30 32
```

4. Chứng minh lỗi cũ đã hết, bằng số thật. Chạy 8 giây ở 100 km/h (ego đứng yên, tắt lọc
   range) cho ba cấu hình và ghi ba số vào câu trả lời:

```
dt=0.1 substeps=1 (80 frame)   →  <số>    kỳ vọng ≈ 19
dt=0.1 substeps=5 (16 frame)   →  <số>    kỳ vọng ≈ 19  (bằng dòng trên)
dt=0.5 substeps=1 (16 frame)   →  <số>    kỳ vọng ≈ 13  (hành vi cũ, THƯA hơn)
```

5. Ghi vào câu trả lời: số `passed` trước/sau, output của bốn lệnh ở mục 3, ba số ở mục 4.

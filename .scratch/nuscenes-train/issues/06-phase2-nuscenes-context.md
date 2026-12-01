# Ticket 06 — Phase 2: `PlumeContext` cho nuScenes (đổi quy ước box + lấy mẫu tốc độ)

**Skill:** không
**PHỤ THUỘC:** ticket 03 đã commit (`69b32ca`, có `substeps`).
`git status` phải sạch ngoài `.scratch/`.

## Mục tiêu (một câu)

Viết `spray/nuscenes_context.py` gồm ba hàm — đổi box nuScenes sang quy ước generator,
chọn xe dẫn, dựng `PlumeContext` — để đầu vào của dataloader nuScenes sinh được plume.

## Bối cảnh — đọc kỹ, đây là chỗ dễ sai nhất

### Hai quy ước box khác nhau, lẫn là plume phun vào thân xe

```
nuScenes / mmdet3d   [x, y, z_TÂM,   w, l, h, yaw]      ← 7 cột
generator plume      [x, y, z_ĐÁY,   dài, rộng, cao, yaw, vx, vy]   ← 9 cột
```

Đã kiểm bằng code, không đoán:

- `mit/bevfusion/tools/data_converter/nuscenes_converter.py:250` — `dims = np.array([b.wlh for b in boxes])`
  ⇒ **slot 3 = w (ngang), slot 4 = l (dọc)**.
- Dòng 276 — `gt_boxes = np.concatenate([locs, dims, -rots - np.pi/2], axis=1)`
  ⇒ vẫn thứ tự `wlh`, chỉ yaw bị đổi dấu và lệch 90°.
- `nuscenes_dataset.py:137` — `box_type_3d="LiDAR"` ⇒ `LiDARInstance3DBoxes` dùng `wlh`.
- `spray/sspp_adapter.py:140-142` — generator đọc `[x, y, z_bottom, size_x, size_y, size_z, yaw, speed, 0]`.

⇒ Phải làm hai việc: `z_tâm → z_đáy` (trừ h/2), và **đảo w↔l** (slot 3 nhận l, slot 4 nhận w).
Không đảo thì box xoay 90° — mà không có lỗi nào bật ra, chỉ là plume phun sai chỗ.

### Chỉ sinh plume sau xe ô tô — điều kiện vật lý

`_CLUSTER_VISIBLE_BY_SPEED` (`spray/plume.py:26`) **chỉ có hai khoá**: `crafter`, `golf`.
Truyền lớp khác thì `_visible_table` raise
(`plume.py:158` — `ValueError: unknown vehicle class ...; expected one of crafter, golf`).

Vì vậy `nuscenes_boxes_to_plume` **phải** lọc lớp trước khi box tới generator. Mặc định
`("car", "truck")` — hai lớp trong `object_classes` của `mit/bevfusion/configs/nuscenes/default.yaml`
là xe có bánh hơi; 8 lớp còn lại (bus, trailer, barrier, motorcycle, bicycle, pedestrian,
traffic_cone, construction_vehicle) đều bị loại.

#### ⚠️ `"car"` KHÔNG phải `"crafter"` — phải thêm hàm ánh xạ

`crafter` và `golf` là **tên xe tham chiếu của paper** (VW Crafter, VW Golf), không phải
tên lớp nuScenes. Đo thật:

```
cluster_visible_target_for_speed(100.0, "car")      -> ValueError: unknown vehicle class 'car'
cluster_visible_target_for_speed(100.0, "crafter")  -> 35.86
```

Nên `build_nuscenes_context` **không được** truyền tên lớp nuScenes xuống generator. Thêm
hàm thứ tư vào module:

```python
# Ánh xạ lớp nuScenes -> lớp tham chiếu của paper. Chỉ hai lớp này có bảng cụm đo được.
# Bảng `golf` nhẹ hơn `crafter` ~1,3–1,5× (docs/measurements/sspp-cluster-size-distribution.md),
# nên chọn theo kích thước xe chứ không mặc định một lớp.
VEHICLE_CLASS_BY_NAME: dict[str, str] = {
    "car": "golf",        # sedan/hatchback — gần VW Golf
    "truck": "crafter",   # xe tải — gần VW Crafter
}


def generator_vehicle_class(gt_name: str, default: str = "crafter") -> str:
    """Lớp xe tham chiếu của paper cho một tên lớp nuScenes.

    Trả ``"golf"`` cho ``car``, ``"crafter"`` cho ``truck``; tên lạ rơi về ``default``.
    Không raise: hàm này chỉ chọn BẢNG cụm, không phải cổng lọc lớp
    (việc lọc đã làm ở :func:`nuscenes_boxes_to_plume`).
    """
    return VEHICLE_CLASS_BY_NAME.get(str(gt_name).lower(), default)
```

`build_nuscenes_context` **phải** trả thêm lớp này để Phase 3 truyền xuống
`inject_plume_stateful(..., vehicle_class=...)`. Đổi chữ ký hàm thành ba giá trị:

```python
def build_nuscenes_context(...) -> tuple[PlumeContext, np.ndarray, str]:
    """... Trả ``(context, boxes, vehicle_class)`` — ``vehicle_class`` là "golf"/"crafter"."""
```

Khi không có box nào (`boxes.shape[0] == 0`), `vehicle_class` trả `"crafter"` (giá trị mặc
định của generator) — nó không được dùng tới vì không sinh cụm.


### Tốc độ là LẤY MẪU, không phải tốc độ ego

nuScenes đô thị chạy p50 **18,4 km/h** (`[ĐO]`, `docs/measurements/nuscenes-mini-census.md`),
dưới mốc 50 km/h nên generator trả **0 cụm**. Không thể dùng tốc độ thật.

Bù lại: đầu vào của detector **không có vận tốc**, nên plume được phép dùng một tốc độ
trong miền hiệu chuẩn của paper. Chọn **rời rạc trên 9 mốc đo** (50…130), không nội suy
liên tục — mỗi mốc có số cụm/frame đo thật đứng sau, giá trị 87 km/h thì không có số đo nào.

Bốc **một lần cho cả scene**, không bốc mỗi frame: bốc lại mỗi frame làm cụm nhảy tốc độ
và tuổi thọ đổi liên tục.

## Việc phải làm

Tạo `spray/nuscenes_context.py` với ba hàm, và `tests/test_nuscenes_context.py`.

### 1. `nuscenes_boxes_to_plume(gt_boxes, gt_velocity=None, gt_names=None, plume_classes=("car","truck"))`

Trả `(M, 9)` float32.

```
out[:, 0] = boxes[:, 0]                    # x
out[:, 1] = boxes[:, 1]                    # y
out[:, 2] = boxes[:, 2] - boxes[:, 5]/2    # z_tâm -> z_đáy  (h ở slot 5)
out[:, 3] = boxes[:, 4]                    # l  <- slot 4  KHÔNG phải slot 3
out[:, 4] = boxes[:, 3]                    # w  <- slot 3
out[:, 5] = boxes[:, 5]                    # h
out[:, 6] = boxes[:, 6]                    # yaw
out[:, 7:9] = velocity[keep]               # vx, vy (0 nếu không có)
```

Hợp đồng lỗi, phải raise `ValueError`:
- `gt_boxes` khác `None` nhưng `ndim != 2` hoặc `shape[1] < 7`
- `gt_velocity` có số hàng khác `gt_boxes`
- `gt_names` có số hàng khác `gt_boxes`
- `plume_classes` khác `None` mà `gt_names is None` → thông điệp phải chứa
  `"gt_names is required"`

`plume_classes=None` ⇒ giữ **mọi** box (dùng cho test và probe).
`gt_boxes is None` hoặc rỗng ⇒ trả `(0, 9)`.

### 2. `select_lead_box(boxes, max_range_m=50.0, max_lateral_m=5.0, ahead_only=True)`

Chọn **một** box hoặc trả `(0, 9)`. Ba điều kiện lọc, rồi chọn `x` nhỏ nhất (hoà thì `|y|` nhỏ nhất):

```
ahead_only    x > 0          paper A §III-B: "spray filter region behind the vehicle"
max_range_m   x <= 50        trùng PlumeStateConfig.max_range_m của generator
max_lateral_m |y| <= 5       trùng nửa chiều rộng vùng đo A3-V
```

`boxes` rỗng ⇒ `(0, 9)`.

### 3. `sample_augmented_speed_kmh(scene_token, epoch=0, base_seed=0)`

Trả một phần tử của `MEASURED_SPEEDS_KMH = (50,60,70,80,90,100,110,120,130)`,
deterministic theo `(scene_token, epoch, base_seed)`.

Dùng `hashlib` hoặc `zlib.crc32`, **không** dùng `hash()` — `hash()` bị đổi theo
`PYTHONHASHSEED` nên không tái lập được giữa các tiến trình. Xem
`spray/plume_context.py:204 seed_for` đã làm đúng mẫu này.

### 4. `build_nuscenes_context(info, *, frame_index, epoch=0, road_z_m, base_seed=0)`

Trả `(PlumeContext, boxes, vehicle_class)` — **ba** giá trị, không phải hai.

```
scene_token = info.get("scene_token") or info.get("scene")   # thiếu -> KeyError
speed_kmh   = sample_augmented_speed_kmh(scene_token, epoch, base_seed)
boxes       = nuscenes_boxes_to_plume(info["gt_boxes"], info["gt_velocity"], info["gt_names"])
boxes       = select_lead_box(boxes)          # 0 hoặc 1 box
velocity    = [boxes[0,7], boxes[0,8], 0.0] nếu có box, ngược lại None
origin      = info["lidar2ego_translation"]   # có thật, converter dòng 198
```

`PlumeContext` (`spray/plume_context.py:24`, `frozen=True`) có đúng các field cần:
`scene_token, frame_index, epoch, sensor_origin, ego_speed_mps, object_speed_mps, wfh_mm,
road_z_m, ego_pose, elevation_angles_deg, boxes, object_velocity_ego_mps`.

**`ego_speed_mps` VÀ `object_speed_mps` cùng nhận `speed_kmh/3.6`.** Không được để khác
nhau: `state.advance` trừ ego một đằng trong khi `spawn` cộng vận tốc vật thể một nẻo
⇒ cụm trôi ngược qua cảm xạ.

**`road_z_m` là tham số, không tự suy.** nuScenes có cao độ mặt đường khác SSPP và khác
theo từng khu vực. Caller truyền vào.

**`wfh_mm` dùng `sample_wfh_mm(scene_token, epoch, base_seed)`** — có sẵn ở
`spray/plume_context.py:224`, trả `0.1 … 1.2` mm, deterministic theo scene.

## Test phải viết

**File:** `tests/test_nuscenes_context.py`. Viết **đủ** 22 test dưới đây.

Nhóm A — đổi quy ước (8 test), dùng
`NU_BOX = np.array([[10.0, 0.0, 1.175, 1.90, 4.60, 1.75, 0.25]], np.float32)`
(xe 4,60 dọc × 1,90 ngang × 1,75 cao, tâm cao 1,175 m ⇒ đáy 0,30 m):

| # | test | khẳng định |
|---|---|---|
| 1 | `test_z_is_bottom_not_centre` | `out.shape == (1,9)` và `out[0,2] ≈ 1.175 − 1.75/2 = 0.300` |
| 2 | `test_length_slot_holds_the_long_side` | `out[0,3] ≈ 4.60` (l) và `out[0,4] ≈ 1.90` (w) — **không swap nhầm** |
| 3 | `test_yaw_and_velocity_are_carried_through` | `out[0,6] ≈ 0.25`, `out[0,7] ≈ 12.0`, `out[0,8] ≈ 1.0` |
| 4 | `test_empty_input_is_empty_output` | `np.zeros((0,7))` ⇒ `(0,9)` |
| 5 | `test_velocity_may_be_missing` | `gt_velocity=None` ⇒ cột 7,8 = 0 |
| 6 | `test_only_vehicle_classes_spray` | 3 box `["car","pedestrian","truck"]` ⇒ `(2,9)` |
| 7 | `test_velocity_is_filtered_with_the_boxes` | `["car","bicycle"]` ⇒ `(1,9)`, `out[0,7] ≈ 12.0` |
| 8 | `test_none_keeps_every_box` | `plume_classes=None` ⇒ giữ cả 2 |

Nhóm B — lỗi đầu vào (3 test):

| # | test | khẳng định |
|---|---|---|
| 9 | `test_unknown_class_never_reaches_the_generator` | chỉ `["pedestrian"]` ⇒ `(0,9)` |
| 10 | `test_missing_names_with_default_filter_raises` | `pytest.raises(ValueError, match="gt_names is required")` |
| 11 | `test_velocity_row_count_mismatch_raises` | 2 box + 1 velocity ⇒ `ValueError` |

Nhóm C — chọn xe dẫn (5 test), dùng helper
`_plume_box(x, y=0.0, length=4.6) -> [x, y, 0.3, length, 1.9, 1.75, 0.0, 0.0, 0.0]`:

| # | test | khẳng định |
|---|---|---|
| 12 | `test_lead_box_is_the_nearest_vehicle_ahead` | box ở 30/12/45 ⇒ chọn `x ≈ 12` |
| 13 | `test_no_lead_box_when_every_vehicle_is_behind_the_ego` | −8, −25 ⇒ `(0,9)` |
| 14 | `test_no_lead_box_beyond_the_generator_range` | 62 ⇒ `(0,9)` |
| 15 | `test_no_lead_box_in_another_lane` | `y=7.5` ⇒ `(0,9)` |
| 16 | `test_tie_breaks_toward_the_ego_lane` | hai box cùng `x=20`, `y=3.0` và `y=-0.5` ⇒ chọn `y ≈ -0.5` |

Nhóm D — tốc độ và context (4 test):

| # | test | khẳng định |
|---|---|---|
| 17 | `test_speed_draw_is_deterministic_and_in_the_measured_domain` | gọi 2 lần cùng tham số ⇒ bằng nhau; kết quả `in MEASURED_SPEEDS_KMH`; `50 <= a <= 130` |
| 18 | `test_every_draw_lands_on_a_measured_speed_and_uses_more_than_one` | 200 scene ⇒ `draws <= set(MEASURED_SPEEDS_KMH)` và `len(draws) >= 7` |
| 19 | `test_context_carries_sampled_speed_not_ego_speed` | `ego_speed_mps == object_speed_mps == expected/3.6`; `road_z_m == -1.84`; `boxes.shape == (1,9)`; `0.0 < wfh_mm <= 1.2` |
| 20 | `test_road_z_is_not_guessed` | gọi với `road_z_m=-1.5` và `-2.0` ⇒ `context.road_z_m` đúng từng số, **không** phụ thuộc `lidar2ego_translation` |
| 21 | `test_car_maps_to_golf_and_truck_maps_to_crafter` | `generator_vehicle_class("car") == "golf"`, `generator_vehicle_class("truck") == "crafter"`; name lạ (`"pedestrian"`) rơi về `"crafter"`, **không raise** |
| 22 | `test_context_returns_a_class_the_generator_accepts` | với info có `gt_names=["car"]`, hàm trả `vehicle_class == "golf"`, và `cluster_visible_target_for_speed(100.0, vehicle_class)` **không raise** |

Test 19/20 dùng info dict này:

```python
INFO = {
    "scene_token": "scene-0001",
    "timestamp": 1533151603547590,
    "ego2global_translation": [0.0, 0.0, 0.0],
    "ego2global_rotation": [1.0, 0.0, 0.0, 0.0],
    "lidar2ego_translation": [0.0, 0.0, 1.84],
    "lidar2ego_rotation": [1.0, 0.0, 0.0, 0.0],
    "gt_boxes": NU_BOX,
    "gt_velocity": VELOCITY,
    "gt_names": np.array(["car"]),
}
```

## Thứ tự làm (quan trọng — đừng nhảy)

1. Viết `tests/test_nuscenes_context.py` **trước**, đủ 22 test.
2. Chạy: phải **fail** bằng `ModuleNotFoundError: No module named 'spray.nuscenes_context'`.
3. Viết `spray/nuscenes_context.py`.
4. Chạy lại tới khi **22 passed**.
5. Chạy toàn repo.

## Cách chạy Python trong repo này (bắt buộc)

`python` / `python3` / `pytest` / `pip` / `conda` trần **hỏng** — chúng trỏ vào conda 23.9.0
và chết bằng `An unexpected error has occurred. Conda has prepared the above report.`

Luôn dùng đúng:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

`timeout` **không có** trên macOS — đừng bọc lệnh bằng nó. Không cần cài gì thêm.

**Baseline hiện tại: 211 passed.** Đọc ra số khác ⇒ DỪNG, báo PM.

Kỳ vọng sau khi xong: **233 passed** (211 + 22).

## Ràng buộc

- **KHÔNG** sửa `spray/plume.py`, `spray/plume_state.py`, `spray/plume_context.py`,
  `spray/raycast.py`, `spray/beam_model.py`, `spray/sspp_adapter.py`.
- **KHÔNG** sửa `mit/bevfusion/` (thư viện upstream).
- **KHÔNG** sửa test cũ.
- **KHÔNG** thêm dependency ngoài numpy.
- **KHÔNG** dùng `hash()` cho seed — phải `hashlib` hoặc `zlib.crc32`.
- Không `git commit`.

## Xong khi

1. `CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest tests/test_nuscenes_context.py -q`
   → **22 passed**.
2. `... -m pytest -q` toàn repo → **233 passed**, 0 failed, 0 skipped.
3. Ba invariant còn đúng:

```bash
grep -nE 'MAX_AGE_FACTOR|RADIUS_MAX_M' spray/plume_state.py   # 12.0 / float("inf")
grep -c sample_wfh_mm spray/plume.py                          # 3
grep -rn diffusion_alpha spray/ | wc -l                       # 0
```

4. Chứng minh bằng số, in ra trong câu trả lời — chạy đoạn này và ghi kết quả:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -c "
import numpy as np
from spray.nuscenes_context import nuscenes_boxes_to_plume, sample_augmented_speed_kmh, MEASURED_SPEEDS_KMH
b = np.array([[10.0, 0.0, 1.175, 1.90, 4.60, 1.75, 0.25]], np.float32)
out = nuscenes_boxes_to_plume(b, np.array([[12.,1.]], np.float32), np.array(['car']))
print('z_day =', round(float(out[0,2]),4), '(ky vong 0.3000)')
print('dai   =', round(float(out[0,3]),4), '(ky vong 4.6000)')
print('rong  =', round(float(out[0,4]),4), '(ky vong 1.9000)')
d = sorted({sample_augmented_speed_kmh(f'scene-{i:04d}') for i in range(200)})
print('so moc toc do boc duoc tren 200 scene =', len(d), '/', len(MEASURED_SPEEDS_KMH))
"
```

5. Ghi vào câu trả lời: số `passed` trước/sau, output ba lệnh invariant, và bốn dòng ở mục 4.

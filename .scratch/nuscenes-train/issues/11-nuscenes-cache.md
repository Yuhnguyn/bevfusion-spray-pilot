# Ticket 11 — `build_plume_cache.py` chạy được trên nuScenes thật

**Skill:** không
**PHỤ THUỘC:** ticket 10 đã commit (`07277fa`).
`git status` phải sạch ngoài `.scratch/`.

## Mục tiêu (một câu)

Làm `scripts/build_plume_cache.py --box-convention nuscenes` chạy được trên
`nuscenes_infos_*.pkl` do `mit/bevfusion/tools/create_data.py` sinh ra — hiện
nó **crash** vì info nuScenes thiếu ba field.

## Bối cảnh: nhánh `nuscenes` đã có, nhưng chưa bao giờ chạy với infos thật

`build_plume_cache.py` **đã** hỗ trợ `--box-convention nuscenes` (dòng 74,
191–197, 261–268). Nhưng test hiện tại (5 test) chỉ dùng info **tự bịa** hoặc
SSPP — không test nào chạy qua info do converter nuScenes sinh ra. Vì thế ba
lỗi dưới đây chưa ai thấy.

## Ba lỗi phải sửa

### 1. `nuscenes_infos_*.pkl` KHÔNG có `scene` lẫn `scene_token`

Đọc `mit/bevfusion/tools/data_converter/nuscenes_converter.py:193-204`, info
dict thật chỉ có:

```python
info = {
    "lidar_path", "token", "sweeps", "cams",
    "lidar2ego_translation", "lidar2ego_rotation",
    "ego2global_translation", "ego2global_rotation",
    "timestamp", "location",
}
```

`scene_token` chỉ là **biến cục bộ** ở dòng 138 (`scene_token = scene["token"]`),
**không được ghi vào info**. Grep `info["scene"]` → không có.

Nhưng `spray/nuscenes_context.py:258`:

```python
scene_token = info["scene_token"] if info.get("scene_token") else info["scene"]
```

⇒ `KeyError: 'scene'`.

Và `build_plume_cache.py:126-132` (`_scene_token`) cũng đọc `info.get("scene")`,
rơi về `token.rsplit("/", 1)[0]` — với nuScenes token không có `/`, nên **mỗi
frame thành một scene riêng**. Hậu quả: `PlumeState` reset mỗi frame, cụm plume
không bao giờ sống qua frame, mật độ sụp về gần 0. Không có lỗi nào bật ra —
chỉ là plume thưa bất thường.

**Cách sửa:** thêm hàm `scene_key_for_nuscenes(info)` trong
`spray/nuscenes_context.py`, dẫn xuất scene từ `token` bằng **quan hệ thật của
nuScenes**: token của keyframe và của scene cùng dạng `xxxxxxxx` (32 hex), nhưng
không suy ra được từ nhau.

⇒ Cách đúng: **đọc `scene_token` từ nguồn sinh infos**. Không phải sửa
converter (vendor). Thay vào đó:

- Nếu info có `scene_token` ⇒ dùng.
- Nếu không ⇒ **raise `KeyError` với thông điệp rõ**, chỉ đúng cách sửa:

```python
raise KeyError(
    f"info {info['token']!r} has no 'scene_token'. nuScenes infos from the "
    "vendor converter omit it; regenerate with the scene token attached, or "
    "pass --scene-map <pkl> mapping token -> scene_token"
)
```

KHÔNG được lặng lẽ rơi về `token` — đó chính là lỗi hiện tại.

**Cộng thêm:** tham số `--scene-map <pkl>` (dict `token -> scene_token`) để
người chạy có thể vá infos mà không sửa vendor. Ghi rõ trong `--help`.

### 2. `frame_index` luôn bằng 0 — hậu quả **hẹp hơn** tưởng, nhưng vẫn sai

`build_nuscenes_context(..., frame_index=_frame_index(info), ...)` —
`_frame_index` (dòng 135–143) đọc `frame_index` rồi `scan_id`, cả hai đều không
có trong info nuScenes ⇒ trả `0` cho **mọi frame**.

**Đã kiểm cái này KHÔNG gây ra lỗi lớn như bản nháp đầu của brief viết.** Lý do:
`inject_plume_stateful` gọi `_rng(seed, token)` (`plume.py:368`, `:501-503`), và
`_rng` hash **token** chứ không phải `frame_index`. Token mỗi frame khác nhau,
nên mỗi frame vẫn có RNG khác nhau — plume **không** giống hệt nhau.

Thật ra `frame_index` chỉ được dùng ở hai chỗ:

```
plume_context.py:213   seed_for(scene_token, frame_index, epoch, base_seed)
plume.py:469           dòng log "frame=..."
```

và `seed_for` **không được gọi** trên đường `build_plume_cache` (chỉ
`plume_transform.py`, `sspp_infer.py`, hai script visualize gọi). Trên đường
cache, `inject_plume_stateful` nhận `seed=base_seed` + `token=token` và dùng
`_rng(seed, token)`.

**Nên hậu quả thật là:** `PlumeContext.frame_index` sai (luôn 0), nên nếu sau
này ai thêm `seed_for` vào đường cache thì mọi frame cùng scene sẽ cùng seed.
Đây là **bom hẹn giờ**, không phải lỗi đang cháy.

**Vẫn phải sửa** vì:
- `frame_index` là thông tin thật (thứ tự thời gian), dùng cho log và cho
  `PlumeContext` — ghi 0 cho mọi frame là sai dữ liệu;
- `seed_for` là API công khai, người sau rất dễ gọi nó trên đường cache.

**Cách sửa:** dẫn xuất `frame_index` từ **thứ tự thời gian trong scene**.
`build_cache` đã sort theo `(_scene_token(...), timestamp)` (dòng 231–234), nên
truyền được số thứ tự đó:

```python
# trong build_cache, sau khi sort
frame_ordinal = {}      # scene_key -> số frame đã thấy
...
scene_key = _scene_token(info)
ordinal = frame_ordinal.get(scene_key, 0)
frame_ordinal[scene_key] = ordinal + 1
```

rồi truyền `frame_index=ordinal` thay cho `_frame_index(info)` ở nhánh
`nuscenes`. **Giữ `_frame_index` cho SSPP** — nó có `scan_id` thật.

### 3. `PlumeContext` cần `scene_token` nhưng `_scene_token` trả key ghép

Với SSPP, `_scene_token` ghép `"<group>/<scene>"` — đúng, vì
`spray/sspp_adapter.py` dùng dạng đó. Với nuScenes phải trả scene token **gốc**,
không ghép gì. Kiểm lại `build_cache` dùng `_scene_token` cho **cả hai** mục
đích (sort + gán context): tách ra, hoặc đảm bảo hàm trả đúng cho từng
convention.

## Việc phải làm

### `spray/nuscenes_context.py`

Thêm (không đổi `build_nuscenes_context` đã có, trừ khi cần):

```python
def scene_token_for(info: dict, scene_map: dict | None = None) -> str:
    """Scene token của một info nuScenes, hoặc raise nếu không suy được.

    `nuscenes_infos_*.pkl` do `tools/create_data.py` sinh ra KHÔNG chứa
    `scene_token` — vendor converter chỉ dùng nó làm biến cục bộ
    (`nuscenes_converter.py:138`) rồi bỏ. Không được lặng lẽ rơi về `token`:
    mỗi frame sẽ thành một scene riêng, `PlumeState` reset mỗi frame, mật độ
    plume sụp mà không có lỗi nào.
    """
```

### `scripts/build_plume_cache.py`

- `--scene-map <pkl>` (mới)
- tính `frame_index` theo thứ tự trong scene (sửa mục 2)
- nhánh `nuscenes` gọi `scene_token_for` (mục 1) và không dùng `_scene_token`
- `_scene_token` giữ nguyên cho SSPP, đổi tên thành `_sspp_scene_key` nếu thấy rõ hơn

## Test phải viết — `tests/test_build_plume_cache.py`, thêm 6 test

Info nuScenes thật trông thế này (đúng field, không thêm gì):

```python
{
    "lidar_path": "...", "token": "abc123...", "sweeps": [], "cams": {},
    "lidar2ego_translation": [0.0, 0.0, 1.84], "lidar2ego_rotation": [...],
    "ego2global_translation": [...], "ego2global_rotation": [...],
    "timestamp": 1533151603547590, "location": "boston-seaport",
    "gt_boxes": np.array([[12.0, 0.0, -1.84, 4.6, 1.9, 1.7, 0.0]]),
    "gt_names": np.array(["car"]),
    "gt_velocity": np.array([[5.0, 0.0]]),
}
```

| # | test | khẳng định |
|---|---|---|
| 1 | `test_nuscenes_info_without_scene_token_raises_clearly` | info thiếu `scene_token`, không có `--scene-map` ⇒ `KeyError` với message chứa `"scene_token"` và `"--scene-map"`; **không** được trả về `token` |
| 2 | `test_scene_map_supplies_the_missing_scene_token` | `--scene-map {"abc123": "scene-xyz"}` ⇒ `scene_token_for(...) == "scene-xyz"` |
| 3 | `test_frame_index_follows_temporal_order_within_a_scene` | hai frame cùng scene, `timestamp` tăng ⇒ `frame_index` là `0`, `1` (không phải `0`, `0`) |
| 4 | `test_frame_index_reaches_the_context` | dựng `PlumeContext` qua `build_nuscenes_context(frame_index=1, ...)` ⇒ `context.frame_index == 1`. **Không** assert "plume khác nhau" — `_rng` hash token chứ không hash `frame_index`, nên hai frame khác token vốn đã khác nhau; assert vậy là test giả |
| 5 | `test_two_frames_of_one_scene_share_the_state` | 3 frame cùng scene, xe dẫn ở frame 1 ⇒ frame 2 phải có plume **nhiều hơn hoặc bằng** frame 1, không reset về 0 (chứng minh state sống xuyên frame) |
| 6 | `test_sspp_path_is_unchanged` | info SSPP cũ (có `scene` + `group`) vẫn cho `_sspp_scene_key` đúng như trước — test 5 cũ phải còn xanh |

Test 3, 4, 5 là bộ khoá lỗi mục 2 — chúng không thể xanh nếu `frame_index` là 0
cho mọi frame.

## Thứ tự làm

1. Viết 6 test **trước** vào `tests/test_build_plume_cache.py`.
2. Chạy: 5 test cũ xanh, 6 test mới đỏ.
3. Sửa `spray/nuscenes_context.py` + `scripts/build_plume_cache.py`.
4. Tới **11 passed** (5 cũ + 6 mới).
5. Chạy toàn repo.

## Cách chạy Python (bắt buộc)

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

`python`/`python3`/`pytest`/`pip`/`conda` trần **hỏng** (conda 23.9.0 plugin).

**Baseline: 283 passed.** Số khác ⇒ DỪNG, báo PM.

Kỳ vọng sau khi xong: **289 passed** (283 + 6).

## Ràng buộc

- **KHÔNG** sửa `mit/bevfusion/` (kể cả `tools/data_converter/`). Nếu thấy
  converter thiếu `scene_token`, đó **chính là** lý do có `--scene-map`, không
  phải lý do sửa vendor.
- **KHÔNG** sửa `spray/plume*.py`, `raycast`, `beam_model`, `sspp_adapter`,
  `plume_cache_transform`, `ab_config`.
- **KHÔNG** đổi hành vi SSPP — test 5 cũ và `test_sspp_boxes_are_not_converted_twice`
  phải còn xanh.
- **KHÔNG** commit, không gọi Kaggle.

## Xong khi

1. `... -m pytest tests/test_build_plume_cache.py -q` → **11 passed**.
2. `... -m pytest -q` → **289 passed**, 0 failed, 0 skipped.
3. Ba invariant còn đúng:

```bash
grep -nE 'MAX_AGE_FACTOR =|RADIUS_MAX_M =' spray/plume_state.py
grep -c sample_wfh_mm spray/plume.py
grep -rn diffusion_alpha spray/ | wc -l
```

4. Chứng minh bằng số — chạy và in:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -c "
import numpy as np, pathlib, tempfile, pickle
from spray.nuscenes_context import scene_token_for

info = {
    'lidar_path': '/tmp/x.bin', 'token': 'abc123', 'sweeps': [], 'cams': {},
    'lidar2ego_translation': [0.0, 0.0, 1.84], 'lidar2ego_rotation': [1,0,0,0],
    'ego2global_translation': [0,0,0], 'ego2global_rotation': [1,0,0,0],
    'timestamp': 1533151603547590, 'location': 'boston-seaport',
}
try:
    scene_token_for(info)
    print('FAIL: khong raise')
except KeyError as e:
    print('scene_token_for raise:', str(e)[:90])

print('co scene-map    :', scene_token_for(info, {'abc123': 'scene-xyz'}))
print()
print('frame_index theo thu tu:')
from scripts.build_plume_cache import _scene_token
print('  _scene_token(sspp-like):', _scene_token({'scene':'s1','group':'G','token':'t1'}))
"
```

5. Ghi vào câu trả lời: số `passed` trước/sau, ba lệnh invariant, toàn bộ output
   mục 4.

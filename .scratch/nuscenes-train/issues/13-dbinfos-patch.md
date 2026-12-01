# Ticket 13 — vá `sample_idx` cho `create_groundtruth_database`

**Skill:** không
**PHỤ THUỘC:** ticket 12 đã commit (`40d19e8`).

## Chuyện đã xảy ra (đo được, không phỏng đoán)

Kernel `prepare_nuscenes` version 1, `--steps=1` → **ERROR** sau 10 phút. Nhưng
nó đi **rất xa**: bước 1 qua, bước 2 cài venv xong, `create_nuscenes_infos`
chạy xong (`train sample: 323, val sample: 81`), rồi chết ở
`create_groundtruth_database`:

```
File "/kaggle/working/repo/mit/bevfusion/tools/create_data.py", line 45, in nuscenes_data_prep
    create_groundtruth_database(
File ".../tools/data_converter/create_gt_database.py", line 274, in create_groundtruth_database
    image_idx = example["sample_idx"]
KeyError: 'sample_idx'
```

**Nghĩa là:** đường ống dữ liệu chạy đúng tới 90 %. Infos sinh ra đủ
(404 = 323 train + 81 val, đúng chuẩn Mini). Chỉ dbinfos + gt_database hỏng —
mà hai thứ đó chỉ cần cho `ObjectPaste` của nhánh augmentation arm B.

## Nguyên nhân: lỗi trong pin MIT gốc

Kiểm bằng `git`, không suy đoán:

```
$ cd mit/bevfusion && git status --porcelain
(rong — vendor chua bi sua)

$ git log --oneline -1 -- mmdet3d/datasets/nuscenes_dataset.py
da93b27 [Major] Code release.

$ git show HEAD:mmdet3d/datasets/nuscenes_dataset.py | grep -c sample_idx
0

$ git show HEAD:tools/data_converter/create_gt_database.py | grep -n sample_idx
274:        image_idx = example["sample_idx"]
```

Hai file trong **cùng một commit** mâu thuẫn nhau:

- `create_gt_database.py:274` đọc `example["sample_idx"]`
- `NuScenesDataset.get_data_info` (dòng 209-260) **không** trả `sample_idx`
  — nó trả `token, lidar_path, sweeps, timestamp, location, ego2global,
  lidar2ego, ann_info` (và các field camera nếu `use_camera`)
- Pipeline mà `create_groundtruth_database` tự dựng cho NuScenesDataset
  (`create_gt_database.py:182-192`) chỉ có `LoadPointsFromFile`,
  `LoadPointsFromMultiSweeps`, `LoadAnnotations3D` — **không** transform nào
  sinh `sample_idx`

`Custom3DDataset.get_data_info` (`custom_3d.py:111`) **có** sinh
`sample_idx = info["point_cloud"]["lidar_idx"]`, nhưng `NuScenesDataset` override
nó và bỏ field đó. `create_gt_database.py` là code dùng chung cho cả hai lớp —
viết cho Custom3D rồi dùng cho NuScenes mà không sửa.

Kết luận: **upstream hỏng**, không phải repo ta. `create_data.py nuscenes` của
MIT ở commit `da93b27` không chạy được end-to-end.

## Cách sửa: chọn (a), không chọn (b)

**KHÔNG sửa `mit/bevfusion/`.** Đó là vendor ở pin cố định, `PIN.md` ghi rõ, và
`docs/adr/0001-mit-bevfusion-pin.md` chốt lý do. Sửa vendor nghĩa là pin không
còn là pin, và lần sau `clone_pin()` trên Kaggle sẽ trả về code khác laptop.

**Sửa ở phía ta:** thêm script `scripts/patch_dbinfos.py` chạy **sau**
`create_data.py` nhưng **trước** `build_plume_cache.py`, tự sinh dbinfos +
gt_database mà không cần vendor.

Lý do khả thi: `create_groundtruth_database` chỉ làm ba việc, tất cả đều làm
được bằng numpy thuần, không cần mmcv/mmdet3d:

1. với mỗi info, cắt điểm trong từng box (`points_in_rbbox`)
2. lưu điểm đó thành `npy` trong `<extra_tag>_gt_database/`
3. ghi dict `{class_name: [ {box3d, num_points_in_gt, path, ...}, ... ]}`
   vào `<extra_tag>_dbinfos_train.pkl`

Nên viết lại độc lập, dùng đúng thuật toán `points_in_rbbox` của vendor
(`mmdet3d/core/bbox/box_np_ops.py`, numba) — hoặc cài đặt lại bằng numpy nếu
muốn tránh numba.

## Yêu cầu kỹ thuật cho `scripts/patch_dbinfos.py`

CLI:

```bash
$PY scripts/patch_dbinfos.py \
    --infos data/nuscenes_prepared/nuscenes_infos_train.pkl \
    --dataset-root data/nuscenes/v1.0-mini \
    --out-dir data/nuscenes_prepared \
    --extra-tag nuscenes
```

Sinh ra, đúng đường dẫn mà `ObjectPaste` mong đợi:

```
<out-dir>/<extra_tag>_dbinfos_train.pkl
<out-dir>/<extra_tag>_gt_database/{token}_{class}_{i}.bin
```

Bốn hàm public:

```python
def boxes_to_corners_3d(boxes) -> np.ndarray:      # (N,8,3), thứ tự góc của vendor
def points_in_rbbox(points, gt_boxes_3d) -> np.ndarray:  # (N, M) bool
def write_gt_database(infos, dataset_root, out_dir, extra_tag) -> dict
def main(argv) -> int
```

Ràng buộc số học — phải khớp vendor để `ObjectPaste` không lệch:

1. **Thứ tự góc** phải giống `corners_nd(dims, origin=(0.5, 0.5, 0))` của vendor,
   KHÔNG tự đặt. Đã tính sẵn bằng tay cho box `w=2, l=4, h=1.5, yaw=0, tâm gốc`:

   ```
   [0] [-1. -2.  0. ]     [4] [ 1. -2.  0. ]
   [1] [-1. -2.  1.5]     [5] [ 1. -2.  1.5]
   [2] [-1.  2.  1.5]     [6] [ 1.  2.  1.5]
   [3] [-1.  2.  0. ]     [7] [ 1.  2.  0. ]
   ```

   Thứ tự này là `corners_norm[[0,1,3,2,4,5,7,6]]` trên `unravel_index(arange(8), [2,2,2])`.
   Test 1 phải so **đúng bảng này**, không chỉ so `shape`.

2. **`origin=(0.5, 0.5, 0)` — z là ĐÁY box, không phải tâm.** Đã đọc code, không
   phải đoán:

   ```python
   # box_np_ops.py:430
   def points_in_rbbox(points, rbbox, z_axis=2, origin=(0.5, 0.5, 0)):
       rbbox_corners = center_to_corner_box3d(
           rbbox[:, :3], rbbox[:, 3:6], rbbox[:, 6], origin=origin, axis=z_axis)
   ```

   Với `origin=(0.5, 0.5, 0)`, góc z đi từ `0` tới `h`: **box bắt đầu ở `z` và
   đi lên `h`**. Test bằng tay ở trên xác nhận: box `z=0, h=1.5` cho góc
   `z ∈ {0, 1.5}`, và điểm `(0, 0, 0.8)` nằm **ngoài** (vì `h/2 = 0.75`).

   **Hệ quả với nuScenes:** infos nuScenes ghi `z` là **tâm** box. Dùng
   `origin=(0.5,0.5,0)` lên box nuScenes nghĩa là box lệch **lên** `h/2` so với
   thực tế. Đây là hành vi **của vendor** — `create_gt_database.py` gọi đúng
   `points_in_rbbox(points, gt_boxes_3d)` với mặc định, nên muốn khớp vendor thì
   phải lặp lại đúng hành vi đó, kể cả khi nó lệch.

   **Quyết định:** `patch_dbinfos.py` phải **giống vendor từng bit** —
   `origin=(0.5, 0.5, 0)`, kể cả hệ quả lệch. Lý do: `num_points_in_gt` dùng để
   `DataBaseSampler` lọc box khi sample; nếu ta "sửa cho đúng" thì phân bố box
   được sample khác bản MIT công bố, và A/B không còn so sánh được với
   checkpoint `lidar-only-det.pth` (train bằng đúng code MIT).

   Ghi rõ trong docstring của `points_in_rbbox` rằng sự lệch này là **cố ý**,
   kèm con số: box `h=1.5` lệch 0,75 m theo z.

3. **Box format** trong infos nuScenes là `[x, y, z, w, l, h, yaw]`, `gt_boxes`
   đã ở frame LIDAR, `z` là **tâm box**. `points_in_rbbox` nhận `rbbox[:, 3:6]`
   là `(w, l, h)` — đúng thứ tự này, không phải `(l, w, h)`.

   > ⚠️ **ĐÍNH CHÍNH 2026-12-01 (kernel v11 ERROR).** `box3d_lidar` ghi vào
   > dbinfos là **9 cột**, không phải 7:
   >
   >     [x, y, z, w, l, h, yaw, vx, vy]
   >
   > Không phải `info["gt_boxes"]`. Vendor `create_gt_database.py:276` lấy
   > `annos["gt_bboxes_3d"].tensor.numpy()` — output của
   > `NuScenesDataset.get_ann_info`, mà hàm đó (`nuscenes_dataset.py:304-307`)
   > **ghép thêm** `gt_velocity` khi `with_velocity=True` (mặc định của class,
   > dòng 133). Khớp `code_size = 10` của head (7 box + 2 velocity + 1 label).
   >
   > Ghi 7 cột thì `ObjectPaste` nổ ngay batch đầu:
   >
   >     ValueError: all the input array dimensions for the concatenation axis
   >     must match exactly, but along dimension 1, the array at index 0 has
   >     size 9 and the array at index 1 has size 7
   >       dbsampler.py:304  boxes = np.concatenate([gt_bboxes, sp_boxes])
   >
   > `nan` velocity → `[0,0]` (vendor `nan_mask`, `nuscenes_dataset.py:306-307`).
   > `patch_dbinfos.py` đã sửa + 3 test (`test_box3d_lidar_has_velocity_columns`,
   > `..._zero_fills_missing_velocity`, `..._replaces_nan_velocity_with_zero`).
   >
   > Điểm 1-2 (thứ tự góc, `origin=(0.5,0.5,0)`) **vẫn đúng** — chúng chỉ dùng
   > 7 cột đầu như vendor (`points_in_rbbox` reshape `-1, 7`).
4. **`num_points_in_gt`** = số điểm nằm trong box, dùng để lọc khi sample.
5. **`path`** tương đối so với `--out-dir`, dạng
   `<extra_tag>_gt_database/<token>_<class>_<i>.bin`.
6. **Chỉ dùng info có `gt_boxes` khác rỗng.** Info không có box ⇒ bỏ qua.
7. **Ghi `npy` bằng `np.save`, float32** — `DataBaseSampler` load bằng `np.load`.
8. In marker: `DBINFOS_OK classes=<n> boxes=<m> files=<k> points=<p>` và
   `DBINFOS_CLASS <name> boxes=<m> points=<p>`.

### Chi tiết vendor phải lặp lại y hệt (`create_gt_database.py:322-355`)

Đọc code, không đoán:

```python
for i in range(num_obj):
    filename = f"{image_idx}_{names[i]}_{i}.bin"          # .bin, KHÔNG phải .npy
    abs_filepath = osp.join(database_save_path, filename)
    rel_filepath = osp.join(f"{info_prefix}_gt_database", filename)

    gt_points = points[point_indices[:, i]]
    gt_points[:, :3] -= gt_boxes_3d[i, :3]                # TRỪ TÂM BOX

    with open(abs_filepath, "w") as f:
        gt_points.tofile(f)                               # raw binary, KHÔNG np.save

    db_info = {
        "name": names[i],
        "path": rel_filepath,
        "image_idx": image_idx,
        "gt_idx": i,
        "box3d_lidar": gt_boxes_3d[i],
        "num_points_in_gt": gt_points.shape[0],
        "difficulty": difficulty[i],
        "group_id": ...,
    }
```

Bốn điểm phải khớp, nếu không `DataBaseSampler` đọc sai:

1. **Đuôi file là `.bin`**, raw float32 qua `tofile()`, **không** `np.save`
   (`.npy` có header, `np.fromfile` sẽ đọc ra rác).
2. **Toạ độ điểm đã TRỪ tâm box** — `gt_points[:, :3] -= gt_boxes_3d[i, :3]`.
   Khi paste lại, `ObjectPaste` cộng tâm mới vào. Quên bước trừ này ⇒ box dán ra
   chỗ khác hoàn toàn.
3. **`points` là mảng `[N, 5]`** (x, y, z, intensity + ring), không phải 3 cột.
   Phải giữ nguyên số cột trong `gt_points` để paste lại không lệch chiều.
4. **`db_info` có `image_idx`** — chính field gây ra `KeyError: 'sample_idx'`.
   Ta đặt `image_idx = info["token"]` (chuỗi), vì đó là định danh frame trong
   nuScenes. Không có `custom_3d` nào đọc lại field này ở đây.
5. **`group_id`**: vendor gán `group_dict[local_group_id]` tăng dần. Với nuScenes
   không có `group_ids` trong annos nên `group_ids = arange(num_obj)`, mỗi object
   một group riêng ⇒ `group_id = i`. Lặp lại đúng.

Vậy hàm nội bộ phải là `write_gt_database(...)` ghi `tofile()`, và helper
`points_in_rbbox` trả mask `(N, M)`.

`db_info["difficulty"]` = `0` (vendor: `np.zeros(num_obj, np.int32)` khi annos
không có `difficulty`).

Nếu `--infos` không có box nào ⇒ `SystemExit` với `DBINFOS_EMPTY` (chạy tiếp
với dbinfos rỗng sẽ làm `ObjectPaste` nổ ở epoch 0 với lỗi khó đọc).

## Việc 2 — sửa `kaggle/prepare_nuscenes/main.py`

Bước 2 hiện gọi `run_create_data` (một lần, gồm cả gt_database) rồi copy ba thứ.
Phải tách:

1. `run_create_data` **chỉ** sinh infos. Cách: gọi `tools/create_data.py` với
   `--extra-tag` nhưng thêm đường thoát — xem "Cách tách" bên dưới.
2. Gọi `scripts/patch_dbinfos.py` để sinh dbinfos + gt_database.
3. Copy ba thứ như cũ.

### Cách tách `create_data.py` (chọn một, ưu tiên A)

**A. Gọi thẳng hàm converter bằng python trong venv.** Không gọi
`create_data.py` nữa:

```python
code = (
    "import sys; sys.path.insert(0, %r);"
    "from tools.data_converter import nuscenes_converter;"
    "nuscenes_converter.create_nuscenes_infos(%r, %r, version=%r, max_sweeps=10)"
    % (str(bootstrap.MIT), str(root), EXTRA_TAG, VERSION)
)
bootstrap.stream([str(bootstrap.PY), "-c", code], cwd=root, env=env, ...)
```

Đây là hàm thật mà `create_data.py:34` gọi, và nó **chỉ** sinh infos — không
chạm `create_groundtruth_database`. Rẻ, không patch vendor, không cần
`create_data.py` nữa.

**B.** Giữ `create_data.py` và chịu nó chết ở gt_database, bắt `KeyError` rồi
coi như thành công nếu infos đã có. **Không chọn** — nuốt lỗi thật.

Ưu tiên **A**.

### Test cho phần này

| # | test | khẳng định |
|---|---|---|
| 1 | `test_step_two_calls_converter_not_create_data` | `main.py` chứa `create_nuscenes_infos`, **không** chứa `create_data.py` trong `run_create_data` |
| 2 | `test_step_two_calls_patch_dbinfos` | có `patch_dbinfos` trong `step_create_data` |
| 3 | `test_step_two_copies_dbinfos_and_gt_database` | vẫn copy `dbinfos` + `gt_database` sang `out` |
| 4 | `test_missing_dbinfos_fails_loudly` | thiếu dbinfos sau patch ⇒ `SystemExit` nêu `DBINFOS_MISSING` |

## Test cho `patch_dbinfos.py` — `tests/test_patch_dbinfos.py`, 11 test

| # | test | khẳng định |
|---|---|---|
| 1 | `test_boxes_to_corners_matches_vendor_order` | 1 box `w=2,l=4,h=1.5,yaw=0` ⇒ 8 góc **đúng bảng trong brief**, đúng thứ tự |
| 2 | `test_points_in_rbbox_selects_only_inside` | điểm trong/ngoài box ⇒ mask đúng |
| 3 | `test_points_in_rbbox_respects_yaw` | box xoay 90° ⇒ trục trước đúng, trục ngang sai |
| 4 | `test_points_in_rbbox_uses_box_bottom_not_center` | điểm ở `z = h/2 + 0.1` phải **NGOÀI** (vì origin z=0) — khoá hành vi vendor |
| 5 | `test_write_gt_database_creates_bin_per_box` | 2 box ⇒ 2 file `.bin` (không phải `.npy`) |
| 6 | `test_bin_file_is_raw_float32_readable_by_fromfile` | `np.fromfile` đọc lại đúng số điểm × số cột, không có header |
| 7 | `test_gt_points_are_centered_on_the_box` | toạ độ điểm trong file đã **trừ tâm box** (trung bình gần 0) |
| 8 | `test_write_gt_database_records_num_points` | `num_points_in_gt` bằng số điểm thật trong box |
| 9 | `test_dbinfos_grouped_by_class_name` | box `car` và `truck` ⇒ hai khoá riêng |
| 10 | `test_path_is_relative_to_out_dir` | `path` KHÔNG tuyệt đối, trỏ đúng file có thật |
| 11 | `test_skips_infos_without_boxes_and_empty_raises` | info rỗng bị bỏ qua; **toàn bộ** rỗng ⇒ `SystemExit` có `DBINFOS_EMPTY` |

Test 1 là cổng quan trọng nhất: thứ tự góc sai thì `bev_iou` giữa box gốc và
box từ dbinfos lệch, `ObjectPaste` không báo gì — chỉ làm arm B dở hơn mà không
biết tại sao. Test 4 và 7 khoá hai chỗ dễ "sửa cho đúng" nhất.

## Thứ tự làm

1. Viết `tests/test_patch_dbinfos.py` (9 test) → chạy đỏ.
2. Viết `scripts/patch_dbinfos.py` → **11 passed**.
3. Sửa `kaggle/prepare_nuscenes/main.py` (cách A + gọi patch).
4. Viết 4 test mới cho main → **15 passed** tổng cho ticket này.
5. Chạy toàn repo.

## Cách chạy Python (bắt buộc)

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

`python`/`python3`/`pytest`/`pip`/`conda` trần **hỏng** (conda 23.9.0 plugin).

**Baseline: 355 passed.** Số khác ⇒ DỪNG, báo PM.

Kỳ vọng sau khi xong: **370 passed** (355 + 11 + 4).

## Ràng buộc

- **TUYỆT ĐỐI KHÔNG** sửa `mit/bevfusion/` — kể cả một dòng. Đây là pin.
- **KHÔNG** sửa `spray/`, `scripts/build_plume_cache.py`,
  `scripts/nuscenes_scene_map.py`, `kaggle/train_nuscenes/`.
- **KHÔNG** gọi Kaggle API, không push, không commit.
- `scripts/patch_dbinfos.py` chỉ được dùng **stdlib + numpy**. Không mmcv,
  không mmdet3d, không numba — nó phải chạy bằng python hệ thống trên Kaggle.
- Không import gì từ `mit/bevfusion/`.

## Xong khi

1. `... -m pytest tests/test_patch_dbinfos.py -q` → **11 passed**
2. `... -m pytest -q` → **370 passed**, 0 failed
3. `git status --short mit/` → **rỗng** (vendor không bị đụng)
4. Ba invariant còn đúng:

```bash
grep -nE 'MAX_AGE_FACTOR =|RADIUS_MAX_M =' spray/plume_state.py
grep -c sample_wfh_mm spray/plume.py
grep -rn diffusion_alpha spray/ | wc -l
```

5. Chứng minh bằng số — chạy và in:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -c "
import numpy as np, pathlib, tempfile, pickle, json
from scripts.patch_dbinfos import boxes_to_corners_3d, points_in_rbbox, write_gt_database

# box don vi tai goc, yaw=0, [x,y,z,w,l,h,yaw]
box = np.array([[0.0, 0.0, 0.0, 2.0, 4.0, 1.5, 0.0]], np.float32)
corners = boxes_to_corners_3d(box)
print('corners shape =', corners.shape)
print('corners ='); print(np.round(corners[0], 3))

pts = np.array([
    [0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [2.1, 0.0, 0.0],
    [0.0, 0.9, 0.0], [0.0, 0.0, 0.7], [0.0, 0.0, 0.8],
], np.float32)
mask = points_in_rbbox(pts, box)
print()
print('mask =', mask.reshape(-1))

d = pathlib.Path(tempfile.mkdtemp())
infos = [{'token':'a'*8, 'lidar_path':'a.bin',
          'gt_boxes': box, 'gt_names': np.array(['car'])}]
# file .bin gia: 4 cot x,y,z,intensity
raw = np.hstack([pts[:, :3], np.ones((len(pts),1), np.float32)]).astype(np.float32)
(d/'a.bin').write_bytes(raw.tobytes())
summary = write_gt_database(infos, d, d/'out', 'nuscenes')
print()
print('summary =', summary)
db = pickle.load((d/'out'/'nuscenes_dbinfos_train.pkl').open('rb'))
print('classes =', sorted(db))
print('num_points_in_gt =', [r['num_points_in_gt'] for r in db['car']])
print('path =', db['car'][0]['path'])
saved = np.fromfile(d/'out'/db['car'][0]['path'], dtype=np.float32)
print('file exists =', (d/'out'/db['car'][0]['path']).is_file())
print('saved shape =', saved.reshape(-1, 4).shape)
print('saved z (da tru tam box) =', saved.reshape(-1,4)[:,2].tolist())
print('=> num_points_in_gt phai == 4 (mask [1 0 0 1 1 0])')
"
```

6. Ghi vào câu trả lời: số `passed` trước/sau, ba lệnh invariant, `git status mit/`,
   và toàn bộ output mục 5.

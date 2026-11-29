# Ticket 12 — `scripts/nuscenes_scene_map.py` + `kaggle/prepare_nuscenes/`

**Skill:** không
**PHỤ THUỘC:** ticket 11 đã commit (`bf5b984`).
`git status` phải sạch ngoài `.scratch/`.

## Mục tiêu (một câu)

Sinh `scene_map.pkl` (dict `token → scene_token`) từ `sample.json` của nuScenes,
để `build_plume_cache.py --scene-map` chạy được — và đóng gói toàn bộ chuỗi
chuẩn bị dữ liệu thành một kernel Kaggle.

## Bối cảnh: `scene_map` lấy từ đâu

Ticket 11 đã thêm `--scene-map`, nhưng **chưa ai sinh ra file đó**. Câu trả lời:

`v1.0-mini/sample.json` (hoặc `v1.0-trainval/sample.json`) có schema chuẩn
nuScenes:

```json
[{"token": "abc123...", "timestamp": 1533151603547590,
  "prev": "", "next": "def456...", "scene_token": "scene-xyz..."}, ...]
```

`token` ở đây **chính là** field `info["token"]` mà `nuscenes_converter.py:195`
ghi vào info (`"token": sample["token"]`). Nên map là phép nối trực tiếp:

```python
scene_map = {record["token"]: record["scene_token"] for record in samples}
```

Không cần đọc `scene.json`, không cần devkit.

**Kiểm được:** `nuscenes_converter.py:195` ghi `info["token"] = sample["token"]`,
và `sample.json` có `scene_token` — nên phép nối là đúng khoá.

## Việc 1 — `scripts/nuscenes_scene_map.py`

CLI:

```bash
$PY scripts/nuscenes_scene_map.py \
    --dataroot data/nuscenes/v1.0-mini \
    --out data/nuscenes/scene_map.pkl
```

Hai hàm public:

```python
def build_scene_map(dataroot) -> dict[str, str]:
    """token -> scene_token từ <dataroot>/sample.json."""

def write_scene_map(scene_map, path) -> None:
    """Ghi pickle dict, tạo thư mục cha."""
```

Yêu cầu:

1. Đọc `<dataroot>/sample.json`; thiếu ⇒ `SystemExit` với message nêu đường dẫn.
2. Mỗi record phải có `token` và `scene_token`; thiếu ⇒ `ValueError` nêu index.
3. In marker: `SCENE_MAP samples=<n> scenes=<m> out=<path>`.
4. `dataroot` nhận **cả hai** dạng: `<root>/v1.0-mini` và `<root>/nuscenes/v1.0-mini`
   — nếu `sample.json` không có ở đường dẫn trực tiếp, thử
   `<dataroot>/<mọi thư mục con chứa sample.json>`. Nhưng **không** đệ quy vô hạn:
   chỉ một tầng.
5. Không import mmcv/mmdet3d — script này chạy bằng system python (JSON + pickle).

**Cross-check bắt buộc** (chống nối sai khoá): nếu có `--infos <pkl>`, kiểm mọi
`info["token"]` có trong map; thiếu ⇒ `SystemExit` nêu số token thiếu và 3 ví dụ.
Đây là cổng thật — nếu `token` trong infos là loại khác (ví dụ sample_data token
thay vì sample token), cổng này bắt được ngay.

### Test — `tests/test_nuscenes_scene_map.py`, 7 test

| # | test | khẳng định |
|---|---|---|
| 1 | `test_build_scene_map_from_samples` | 3 sample thuộc 2 scene ⇒ map 3 khoá, đúng giá trị |
| 2 | `test_missing_sample_json_exits` | `dataroot` rỗng ⇒ `SystemExit` có chữ `sample.json` |
| 3 | `test_one_level_nesting_is_found` | `sample.json` ở `<root>/v1.0-mini/` ⇒ `build_scene_map(root)` vẫn tìm ra |
| 4 | `test_record_without_scene_token_raises` | record thiếu `scene_token` ⇒ `ValueError` nêu index |
| 5 | `test_crosscheck_against_infos_passes` | map phủ hết `token` của infos ⇒ `check_against_infos` trả `[]` |
| 6 | `test_crosscheck_reports_missing_tokens` | infos có token lạ ⇒ trả list, và **raise** khi gọi `assert_covers` |
| 7 | `test_roundtrip_pickle` | `write_scene_map` rồi `pickle.load` ⇒ dict bằng nhau |

Test 5 và 6 khoá đúng rủi ro thật: nối sai khoá thì test 6 đỏ.

## Việc 2 — `kaggle/prepare_nuscenes/`

Bốn file:

```
kaggle/prepare_nuscenes/kernel-metadata.json
kaggle/prepare_nuscenes/main.py
kaggle/prepare_nuscenes/task_args.txt
tests/test_prepare_nuscenes.py        # 6 test, chạy local
```

### `kernel-metadata.json`

```json
{
  "id": "nguynhuy9669/bevfusion-prepare-nuscenes",
  "title": "BEVFusion prepare nuscenes infos + plume cache",
  "code_file": "main.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": true,
  "keywords": [],
  "dataset_sources": [
    "aadimator/nuscenes-mini",
    "nguynhuy9669/bevfusion-spray-pilot-code",
    "nguynhuy9669/sspp-gate-c-code"
  ],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
```

`aadimator/nuscenes-mini` là dataset public 4,2 GB đã kiểm có `maps/` (4 PNG) và
`samples/`. Kernel này **không** train, chỉ chuẩn bị dữ liệu, nên chạy trên CPU
cũng được — nhưng `create_data.py` cần mmcv nên vẫn dùng `bootstrap.py` của
ticket 10 (copy sang đây hoặc import từ `kaggle/train_nuscenes/`).

### `main.py` — bốn bước, mỗi bước một marker

```
STEP 1/4  Tìm nuScenes root trong /kaggle/input (một tầng lồng)
          marker: NUSC_ROOT <path>  |  thiếu ⇒ MISSING_DATA nuscenes_root <đã-tìm-gì>
STEP 2/4  tools/create_data.py nuscenes --root-path <root> --out-dir <out>
              --extra-tag nuscenes --version v1.0-mini
          marker: CREATE_DATA_OK infos=<n> dbinfos=<path> size=<bytes>
          (chạy trong venv pin của bootstrap; cần mmcv + mmdet3d + devkit)
STEP 3/4  scripts/nuscenes_scene_map.py --dataroot <root> --out <out>/scene_map.pkl
              --infos <out>/nuscenes_infos_train.pkl
          marker: SCENE_MAP samples=<n> scenes=<m>
STEP 4/4  scripts/build_plume_cache.py --infos <out>/nuscenes_infos_train.pkl
              --dataset-root <root> --out <out>/plume_cache/nuscenes_train.npz
              --box-convention nuscenes --scene-map <out>/scene_map.pkl
              --road-z-m -1.84 --substeps 5
          marker: PLUME_CACHE tokens=<n> points=<n> empty=<e>
          PLUME_LEAD no_box=.. behind=.. too_far=.. off_lane=.. selected=..
```

**`--road-z-m -1.84` — và một cảnh báo phải đọc**

`−1,84` là p50 mặt đường nuScenes Mini đo được
(`docs/measurements/nuscenes-mini-census.md:105`, cột "p50 z mặt đường"). Dùng
làm mặc định cho kernel này.

Nhưng cùng file, dòng 145, tự cảnh báo:

> Cân nhắc `road_z_m` phải là **hằng số đo được**, không phải −1,84 lấy từ doc:
> Mini có nhiều cao độ khác nhau (bãi đỗ, cầu).

Nghĩa là `−1,84` **đúng cho p50 nhưng sai cho từng frame** ở scene có bãi đỗ hoặc
cầu. Đây là hạn chế đã biết, không phải lỗi ticket này. Kernel **phải in ra** để
người đọc biết:

```
ROAD_Z assumed=-1.84 source=mini_p50 caveat=per_frame_variation_up_to_1.45m
```

Con số `1,45 m` lấy từ `model0-blindness-diagnosis.md:120` (gốc z lệch ~1,45 m
giữa SSPP và nuScenes).

Và thêm một **kiểm tra phát hiện bất thường** (không cần sửa gì, chỉ báo): sau
bước 4, đếm số frame mà `PLUME_RAYCAST` có `hit=0` — nếu tỉ lệ đó cao bất thường
thì `road_z` sai cho scene đó. In `ROAD_Z_SUSPECT frames_zero_hit=<n>/<total>`.
Không chặn, chỉ báo.

Cuối cùng in:

```
PREPARE_OK infos=<n> cache_tokens=<n> cache_points=<n> empty=<e> out=<dir>
```

### `task_args.txt`

```
--out=/kaggle/working/nuscenes_prepared
```

### Bốn assert bắt buộc trong `main.py`

1. `empty` của cache **không** được bằng `tokens` — nếu mọi frame rỗng thì plume
   không sinh được, `SystemExit(3)` với message nêu `PLUME_LEAD` để biết lý do
   (`no_box` cao ⇒ nuScenes Mini không có xe dẫn đủ gần).
2. `infos` phải > 300 (Mini có 404 keyframe; dưới 300 là sinh thiếu).
3. `scene_map` phải có **nhiều hơn 1** scene — nếu ra 1 scene thì map sai, và
   plume sẽ sập như lỗi ticket 11.
4. Mỗi bước fail phải in `STEP_FAILED <số>/4 <chi tiết>`, không nuốt exception.

### Test — `tests/test_prepare_nuscenes.py`, 6 test

| # | test | khẳng định |
|---|---|---|
| 1 | `test_kernel_metadata_valid` | `id` bắt đầu `nguynhuy9669/`; `enable_gpu` bool; `code_file == "main.py"` |
| 2 | `test_metadata_cites_the_public_nuscenes_dataset` | `dataset_sources` chứa `aadimator/nuscenes-mini` |
| 3 | `test_task_args_parse` | đọc `task_args.txt` ⇒ có `--out=` |
| 4 | `test_main_has_the_four_step_markers` | `main.py` chứa `STEP 1/4`, `STEP 2/4`, `STEP 3/4`, `STEP 4/4`, `PREPARE_OK`, `STEP_FAILED`, `ROAD_Z` |
| 5 | `test_main_uses_v1_0_mini_and_documented_road_z` | chứa `v1.0-mini` và `-1.84` và `per_frame_variation_up_to_1.45m`; **không** chứa `v1.0-trainval` (bản full, không phải ticket này) |
| 6 | `test_main_py_compiles` | `py_compile.compile(..., doraise=True)` qua |

Test 5 khoá hai hằng số dễ bị "sửa cho tốt hơn": version và `road_z`.

## Thứ tự làm

1. Viết `tests/test_nuscenes_scene_map.py` (7 test) → chạy đỏ.
2. Viết `scripts/nuscenes_scene_map.py` → **7 passed**.
3. Viết `tests/test_prepare_nuscenes.py` (6 test) → chạy đỏ.
4. Viết `kaggle/prepare_nuscenes/{kernel-metadata.json,task_args.txt,main.py}` → **6 passed**.
5. Chạy toàn repo.

## Cách chạy Python (bắt buộc)

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

`python`/`python3`/`pytest`/`pip`/`conda` trần **hỏng** (conda 23.9.0 plugin).
`timeout` không có trên macOS.

**Baseline: 289 passed.** Số khác ⇒ DỪNG, báo PM.

Kỳ vọng sau khi xong: **302 passed** (289 + 7 + 6).

## Ràng buộc

- **KHÔNG** sửa `mit/bevfusion/` (kể cả `tools/create_data.py`).
- **KHÔNG** sửa `spray/`, `scripts/build_plume_cache.py`, `kaggle/train_nuscenes/`.
- **KHÔNG** gọi Kaggle API, không push kernel, không upload dataset.
- **KHÔNG** commit.
- `kaggle/prepare_nuscenes/main.py` **phải** chạy được bằng `py_compile` trên
  laptop dù nó chỉ chạy thật trên Kaggle. Không import mmcv/mmdet3d ở top-level.

## Xong khi

1. `... -m pytest tests/test_nuscenes_scene_map.py tests/test_prepare_nuscenes.py -q`
   → **13 passed**.
2. `... -m pytest -q` → **302 passed**, 0 failed, 0 skipped.
3. Ba invariant còn đúng:

```bash
grep -nE 'MAX_AGE_FACTOR =|RADIUS_MAX_M =' spray/plume_state.py
grep -c sample_wfh_mm spray/plume.py
grep -rn diffusion_alpha spray/ | wc -l
```

4. Chứng minh bằng số — chạy và in:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -c "
import json, pathlib, pickle, tempfile, py_compile
from scripts.nuscenes_scene_map import build_scene_map, write_scene_map

d = pathlib.Path(tempfile.mkdtemp()) / 'v1.0-mini'
d.mkdir(parents=True)
samples = [
    {'token': 'S1', 'timestamp': 1, 'prev': '', 'next': '', 'scene_token': 'SC-A'},
    {'token': 'S2', 'timestamp': 2, 'prev': '', 'next': '', 'scene_token': 'SC-A'},
    {'token': 'S3', 'timestamp': 3, 'prev': '', 'next': '', 'scene_token': 'SC-B'},
]
json.dump(samples, (d / 'sample.json').open('w'))
m = build_scene_map(d.parent)
print('map =', m)
print('scenes =', len(set(m.values())))
write_scene_map(m, d / 'scene_map.pkl')
print('roundtrip ok =', pickle.load((d / 'scene_map.pkl').open('rb')) == m)

meta = json.load(open('kaggle/prepare_nuscenes/kernel-metadata.json'))
print()
print('kernel id =', meta['id'])
print('sources   =', meta['dataset_sources'])
print('args      =', pathlib.Path('kaggle/prepare_nuscenes/task_args.txt').read_text().strip())
mm = pathlib.Path('kaggle/prepare_nuscenes/main.py').read_text()
for s in ('STEP 1/4','STEP 2/4','STEP 3/4','STEP 4/4','PREPARE_OK','STEP_FAILED','v1.0-mini','-1.84'):
    print(' marker', s, '=', s in mm)
py_compile.compile('kaggle/prepare_nuscenes/main.py', doraise=True)
py_compile.compile('scripts/nuscenes_scene_map.py', doraise=True)
print('COMPILE_OK')
"
```

5. Ghi vào câu trả lời: số `passed` trước/sau, ba lệnh invariant, toàn bộ output
   mục 4.

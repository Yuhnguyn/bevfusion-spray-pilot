# Ticket 09 — Phase 5a: `spray/ab_config.py` (A/B config, khác đúng một đường)

**Skill:** không
**PHỤ THUỘC:** ticket 08 đã commit (`785187f`).
`git status` phải sạch ngoài `.scratch/`.

## Mục tiêu (một câu)

Dựng hai config train A/B từ YAML thật của BEVFusion, và **assert hai config
khác nhau đúng một đường** — để phép so sánh là "có plume hay không", không
phải "hai dây khác nhau".

## Bối cảnh — plan đã sai ba chỗ, brief này là bản đúng

### `train_pipeline` thật có **17** bước, không phải 18

Đếm từ `mit/bevfusion/configs/nuscenes/default.yaml` dòng 55–179:

```
 0  LoadMultiViewImageFromFiles
 1  LoadPointsFromFile
 2  LoadPointsFromMultiSweeps
 3  LoadAnnotations3D
 4  ObjectPaste
 5  ImageAug3D
 6  GlobalRotScaleTrans          ← xoay + scale points
 7  LoadBEVSegmentation
 8  RandomFlip3D                 ← flip points + boxes
 9  PointsRangeFilter
10  ObjectRangeFilter
11  ObjectNameFilter
12  ImageNormalize
13  GridMask
14  PointShuffle
15  DefaultFormatBundle3D
16  Collect3D
```

**Không hard-code số bước.** Test phải **tìm** vị trí theo `type`, để config
đổi mà test không vỡ.

### Plume phải chèn **TRƯỚC `GlobalRotScaleTrans`**, không phải sau `RandomFlip3D`

Plan dòng 1753 đặt `PLUME_ANCHOR = "RandomFlip3D"`. **Sai**, và sai theo kiểu
hỏng âm thầm:

- `PlumeCacheTransform` nối vào `results["points"]` một mảng điểm **tĩnh** sinh
  ở hệ ego gốc (cache offline, không biết gì về augmentation).
- `GlobalRotScaleTrans` (index 6) và `RandomFlip3D` (index 8) biến đổi `points`
  — nên nếu chèn **sau** chúng, plume không bị biến đổi và **lệch chỗ so với
  xe** ở mọi frame có xoay/flip. Không có lỗi nào bật ra.

`RandomFlip3D.__call__` (`transforms_3d.py:256`) chỉ flip `data["points"]` và
`data["gt_bboxes_3d"]`. Nó **không** biết `points_clean` tồn tại.

⇒ Chèn ngay **sau `LoadAnnotations3D`** (index 3, tức plume thành index 4, nằm
giữa `LoadAnnotations3D` và `ObjectPaste`). Như vậy plume là một phần của
`points` và chịu **mọi** phép biến đổi hình học như khung điểm thật — đúng
vật lý.

`PLUME_ANCHOR = "LoadAnnotations3D"` (chèn sau bước này).

> **Vị trí tương đối với `ObjectPaste` — ghi để khỏi nhầm:** chèn sau
> `LoadAnnotations3D` đặt plume **trước** `ObjectPaste`. Trace `Lidar` đặt
> `gt_paste_stop_epoch: 15`
> (`configs/nuscenes/det/transfusion/secfpn/lidar/default.yaml:5`, override
> giá trị `-1` của base), nên `ObjectPaste` **chạy thật** ở epoch 0–14 và gọi
> `remove_points_in_boxes(points, sampled_gt_bboxes_3d)` — tức nó xoá điểm
> **có cả plume** trong vùng box vừa paste (xe nhân tạo đè lên plume là hợp lý,
> vì box đó che khuất). Chấp nhận được, nhưng **phải khai trong báo cáo**.
>
> Nếu đặt plume **sau** `ObjectPaste`, plume không bị xoá nhưng cũng không
> được xử lý — và nó sẽ nằm trong box nhân tạo. Trước là lựa chọn đúng hơn.


> **Kiểm được bằng số:** sau `RandomFlip3D`, nếu plume bị flip cùng points thì
> `PointsRangeFilter` cắt nó như cắt điểm thật. Nếu không, plume nằm ngoài
> `point_cloud_range` ở frame bị flip và **biến mất** — test dưới bắt được.

### `T19b` (`spray/pipeline.py`, `CleanPointsCollect3D`) **bỏ khỏi phạm vi**

Plan dòng 1781 nói `Collect3D` "**raise `KeyError`** nếu key thiếu". Đọc code
thật — `formating.py:185-187`:

```python
for key in self.keys:
    if key not in self.meta_keys:
        data[key] = results[key]
```

Dòng 188 có `if key in results` ở vòng `meta_keys`, và vòng `keys` chỉ chạy với
key **có trong `self.keys`**. Không raise.

Và quan trọng hơn: `BEVFusion.forward`
(`models/fusion_models/bevfusion.py:149`) nhận
`(img, points, camera2ego, lidar2ego, lidar2camera, lidar2image,
camera_intrinsics, img_aug_matrix, lidar_aug_matrix, metas, gt_masks_bev)`
— **không có `points_clean`**. Grep `mit/bevfusion/mmdet3d/models/` cho
`points_clean`: **0 kết quả**.

⇒ `points_clean` không có chỗ dùng. Giữ nó chỉ để "có" là thêm một key chết
đi qua dataloader. Bỏ `T19b`, giữ nguyên `DefaultFormatBundle3D` + `Collect3D`
của pin.

## Việc phải làm

### `spray/ab_config.py`

Bốn hàm public:

```python
PLUME_STEP = "PlumeCacheTransform"
PLUME_ANCHOR = "LoadAnnotations3D"     # chèn NGAY SAU bước này
CONFIG_PATH = "mit/bevfusion/configs/nuscenes/default.yaml"

TRAIN_SPEC = dict(
    seed=0,
    max_iters=2000,
    eval_every=500,
    optimizer="AdamW",
    lr=1e-4,
    weight_decay=0.01,
    grad_clip=35.0,
    warmup_iters=0,
    batch_size=4,
)
```

| hàm | trả về |
|---|---|
| `load_base_pipeline()` | `list[dict]` — 17 bước, đọc YAML, giữ nguyên thứ tự |
| `build_cfg(arm)` | `dict` với `train_pipeline`, `spec`, `arm`; `arm` ∈ `{"A","B"}`, khác ⇒ `ValueError` |
| `diff_paths(cfg_a, cfg_b)` | `list[str]` đường dẫn khác nhau, dạng `"train_pipeline.10.type"` |
| `assert_one_difference(cfg_a, cfg_b)` | raise `AssertionError` nếu `len(diff_paths(...)) != 1` |

`build_cfg("A")` = pipeline gốc, không có bước plume.
`build_cfg("B")` = pipeline gốc + `{"type": "PlumeCacheTransform", "cache_path": <tham số>}` chèn sau `LoadAnnotations3D`.

`cache_path` của arm B: lấy từ tham số `cache_path=None` của `build_cfg`, mặc
định `"data/plume_cache/sspp_train.npz"`. Cả hai arm có `spec` **giống hệt**
(cùng object sau `==`), vì phép so sánh phải là cùng ngân sách.

`diff_paths` **so theo chuỗi `type`, không theo index** — và đây là chỗ bản
nháp đầu của brief này sai. Chèn một phần tử vào list làm **lệch index của mọi
phần tử phía sau**, nên so đệ quy theo đường dẫn index cho ra **174 đường khác
nhau** thay vì 1. Đã chạy thử:

```
so đệ quy theo index:  174 đường   ← test T1 đỏ
so theo chuỗi type:      1 đường   ['train_pipeline.4.type']   ← đúng
```

Cách đúng:

```python
def diff_paths(a: dict, b: dict) -> list[str]:
    """Đường dẫn khác nhau giữa hai arm, so theo CHUỖI TYPE của pipeline.

    Không so đệ quy theo index: chèn một bước làm lệch index toàn bộ phần sau,
    nên so index báo hàng trăm đường khác nhau cho đúng một lần chèn.
    """
    ta = [s["type"] for s in a["train_pipeline"]]
    tb = [s["type"] for s in b["train_pipeline"]]
    if ta == tb:
        return []
    extra = [t for t in tb if t not in ta]
    if len(tb) == len(ta) + len(extra) and [t for t in tb if t in ta] == ta:
        return [f"train_pipeline.{tb.index(t)}.type" for t in extra]
    return ["train_pipeline.<length differs>"]
```

Hai arm có cùng `spec` (cùng object sau `==`), vì phép so phải là cùng ngân
sách. `spec` **không** nằm trong `diff_paths` — nếu nó khác thì đó là lỗi cấu
hình, test T2 bắt riêng.

**Đọc YAML thế nào — chỗ này dễ sai, plan cũng sai:** `train_pipeline` nằm ở
**top-level** của file, không nằm trong `data`. Đã kiểm bằng `yaml.safe_load`:

```python
import yaml, pathlib
c = yaml.safe_load(pathlib.Path(CONFIG_PATH).read_text())
steps = c["train_pipeline"]                   # list 17 dict — ĐÚNG

c["data"]["train"]["dataset"]["pipeline"]     # '$train_pipeline' — SAI, chỉ là string
```

`data.train.dataset.pipeline` là **string** `"${train_pipeline}"` (tham chiếu
OmegaConf chưa resolve), không phải list. Code nào đi đường đó sẽ nhận string
và crash khi `s["type"]`.

Đừng resolve `${...}` — chỉ cần `type` của từng bước. Nếu một bước thiếu
`type` ⇒ `ValueError` nêu index. Nếu `train_pipeline` không phải `list` ⇒
`ValueError` nêu kiểu thật.

## Test phải viết — `tests/test_ab_config.py`, 8 test

| # | test | khẳng định |
|---|---|---|
| 1 | `test_arms_differ_at_exactly_one_pipeline_path` | `len(diff_paths(A,B)) == 1`; đường đó `.endswith(".type")`; tại index đó `cfg_b` có `type == "PlumeCacheTransform"` |
| 2 | `test_arms_share_the_same_spec` | `cfg_a["spec"] == cfg_b["spec"]`; và `spec["grad_clip"] == 35.0`, `spec["warmup_iters"] == 0`, `spec["batch_size"] == 4` |
| 3 | `test_arm_a_has_no_plume_step` | `"PlumeCacheTransform" not in [s["type"] for s in cfg_a["train_pipeline"]]` |
| 4 | `test_plume_step_sits_before_the_geometric_augment` | index(`PlumeCacheTransform`) < index(`GlobalRotScaleTrans`) **và** < index(`RandomFlip3D`) — đây là invariant mới, thay cho "sau RandomFlip3D" của plan |
| 5 | `test_plume_step_sits_after_annotations_are_loaded` | index(`LoadAnnotations3D`) < index(`PlumeCacheTransform`) < index(`GlobalRotScaleTrans`) |
| 6 | `test_exactly_one_plume_step` | `types.count("PlumeCacheTransform") == 1` |
| 7 | `test_removing_the_plume_step_makes_the_invariant_fail` | xoá bước plume khỏi B ⇒ `assert_one_difference` raise `AssertionError` |
| 8 | `test_base_pipeline_matches_the_vendor_yaml` | `len(load_base_pipeline()) == 17`; `types[0] == "LoadMultiViewImageFromFiles"`; `types[-1] == "Collect3D"`; và **không** có `PlumeCacheTransform` |

Test 4 và 5 là cặp quan trọng nhất — chúng khoá đúng lỗi thiết kế vừa sửa.
Test 8 khoá số bước: nếu config đổi, test đỏ và người sau biết phải xem lại
vị trí chèn.

## Thứ tự làm

1. Viết `tests/test_ab_config.py` (8 test) **trước**.
2. Chạy: phải đỏ bằng `ModuleNotFoundError: No module named 'spray.ab_config'`.
3. Viết `spray/ab_config.py`.
4. Chạy tới **8 passed**.
5. Chạy toàn repo.

## Cách chạy Python (bắt buộc)

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

`python` / `python3` / `pytest` / `pip` / `conda` trần **hỏng** (conda 23.9.0).
`timeout` **không có** trên macOS. `pyyaml` có sẵn (6.0.1).

**Baseline: 259 passed.** Số khác ⇒ DỪNG, báo PM.

Kỳ vọng sau khi xong: **267 passed** (259 + 8).

## Ràng buộc

- **KHÔNG** sửa `mit/bevfusion/` (thư viện upstream, kể cả `configs/`).
- **KHÔNG** sửa `spray/plume*.py`, `raycast`, `beam_model`, `sspp_adapter`,
  `nuscenes_context`, `plume_cache_transform`, `pipeline` (chưa có).
- **KHÔNG** tạo `spray/pipeline.py` — `T19b` đã bỏ khỏi phạm vi (lý do ở trên).
- **KHÔNG** sửa test cũ.
- **KHÔNG** thêm dependency ngoài `pyyaml` (đã có).
- Không `git commit`.

## Xong khi

1. `... -m pytest tests/test_ab_config.py -q` → **8 passed**.
2. `... -m pytest -q` → **267 passed**, 0 failed, 0 skipped.
3. Ba invariant còn đúng:

```bash
grep -nE 'MAX_AGE_FACTOR =|RADIUS_MAX_M =' spray/plume_state.py
grep -c sample_wfh_mm spray/plume.py
grep -rn diffusion_alpha spray/ | wc -l
```

4. Chứng minh bằng số — chạy và in:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -c "
from spray.ab_config import build_cfg, diff_paths, load_base_pipeline
base = load_base_pipeline()
print('base steps =', len(base), '(ky vong 17)')
a, b = build_cfg('A'), build_cfg('B')
d = diff_paths(a, b)
print('so duong khac =', len(d), '(ky vong 1)')
print('duong do      =', d)
types_b = [s['type'] for s in b['train_pipeline']]
i_ann = types_b.index('LoadAnnotations3D')
i_pl  = types_b.index('PlumeCacheTransform')
i_grs = types_b.index('GlobalRotScaleTrans')
i_flip= types_b.index('RandomFlip3D')
print(f'thu tu: LoadAnnotations3D={i_ann} < Plume={i_pl} < GlobalRotScaleTrans={i_grs} < RandomFlip3D={i_flip}')
print('dung thu tu?', i_ann < i_pl < i_grs < i_flip)
print('spec =', b['spec'])
"
```

5. Ghi vào câu trả lời: số `passed` trước/sau, ba lệnh invariant, và toàn bộ
   output ở mục 4.

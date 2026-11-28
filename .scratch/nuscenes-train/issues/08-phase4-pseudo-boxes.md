# Ticket 08 — Phase 4: pseudo box cho 171 scene SSPP + 3 fold

**Skill:** không
**PHỤ THUỘC:** ticket 07 đã commit (`13d0e9b`).
`git status` phải sạch ngoài `.scratch/`.

## Mục tiêu (một câu)

Dựng pseudo 3D box cho 14.832 frame thuộc 171 scene SSPP không có nhãn tay, rồi
chia 207 scene thành 3 fold leave-speed-out — để tầng chấm có đủ mẫu.

## Bối cảnh — số đo đã xác nhận, không cần đoán

Đã đếm trên đĩa (không đọc doc):

```
tổng scene trên đĩa          207
  có  object_labels/lidar     36 scene   2.587 frame     ← có box human
  không object_labels        171 scene  14.832 frame     ← cần pseudo box
tổng frame                              17.419
```

Mọi con số khớp plan dòng 146–148 và 216. Cả 171 scene đều **có** `labels/*.label`
(nhãn ngữ nghĩa, `uint32`, giá trị `{0,1,2}`), nên dựng pseudo box được.

Phân bố nhãn giống nhau giữa hai nhóm (đo 3 frame mỗi scene, 1 scene mỗi nhóm):

```
scene CÓ  box:  label==1 chiếm 1,30 % / 1,27 % / 1,11 %
scene KHÔNG box: label==1 chiếm 1,27 % / 1,28 % / 1,08 %
```

⇒ 171 scene không khác bản chất, chỉ thiếu người gán box.

### Vì sao infos hiện chỉ có 36 scene

`scripts/build_sspp_split.py:77` dựng danh sách frame bằng:

```python
labels_dir = scene_dir / "object_labels" / "lidar"
if not labels_dir.is_dir():
    return []          # ← 171 scene rơi vào đây
```

Nên `data/sspp_infos_*.pkl` **chỉ chứa 36 scene**. Phase 4 phải **mở rộng**
infos, không chỉ thêm box vào infos có sẵn.

Hệ quả cho T18: hiện `data/sspp_split.json` có `scene_counts = {train:16, val:8,
test:12}` = 36 scene. Sau Phase 4 phải thành 207. **Không** sửa
`build_sspp_split.py` (nó có invariant `EXPECTED_SCENES = 36` để bảo vệ split
đang dùng cho metric); viết script mới.

## Việc phải làm

### A. `scripts/build_sspp_pseudo_boxes.py`

Chép nguyên hằng số từ `.scratch/roadspray-cal/tmp/pseudo/constants.json` — đã
fit và validate held-out 3-fold (BEV IoU p5 0,844 / p50 0,929; 3D p50 0,872):

```
Car: dims [4.2503, 2.0215, 1.5006]  dx 0.1268  dy 0.0194
Van: dims [6.8288, 2.4186, 2.6206]  dx 0.1864  dy 0.0762
```

**Không fit lại.** Bốn hàm, code dưới đây đã chạy thử — 3 test của plan pass
(`dài 4.2503 / rộng 2.0215 / cao 1.5006 / z_đáy −0.4000`):

```python
CLASS_CONSTANTS = {
    "Car": dict(size_x=4.2503, size_y=2.0215, size_z=1.5006, dx=0.1268, dy=0.0194),
    "Van": dict(size_x=6.8288, size_y=2.4186, size_z=2.6206, dx=0.1864, dy=0.0762),
}
VEHICLE_LABEL = 1
ROAD_LABEL = 0
DBSCAN_EPS_M = 0.7
DBSCAN_MIN_SAMPLES = 8
MIN_PRIMARY_POINTS = 50
MIN_PURITY = 0.7


def _largest_cluster(points_xyz: np.ndarray) -> np.ndarray:
    from sklearn.cluster import DBSCAN

    if points_xyz.shape[0] < DBSCAN_MIN_SAMPLES:
        return points_xyz
    labels = DBSCAN(eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(points_xyz)
    keep = labels >= 0
    if not keep.any():
        return points_xyz
    values, counts = np.unique(labels[keep], return_counts=True)
    best = values[int(np.argmax(counts))]
    return points_xyz[labels == best]


def _ground_z(x: float, y: float, road_points) -> float | None:
    if road_points is None or road_points.shape[0] < 30:
        return None
    design = np.column_stack([np.ones(len(road_points)), road_points[:, 0], road_points[:, 1]])
    solution, *_ = np.linalg.lstsq(design, road_points[:, 2], rcond=None)
    residual = road_points[:, 2] - design @ solution
    keep = np.abs(residual - np.median(residual)) < 0.35
    if keep.sum() >= 20:
        solution, *_ = np.linalg.lstsq(design[keep], road_points[keep, 2], rcond=None)
    return float(solution[0] + solution[1] * x + solution[2] * y)


def build_pseudo_box(points, labels, vehicle_class, road_points=None):
    """Một box ``[x, y, z_đáy, dài, rộng, cao, yaw, 0, 0]`` hoặc ``None`` khi gate loại."""
    constants = CLASS_CONSTANTS[vehicle_class]
    mask = labels == VEHICLE_LABEL
    n_primary_total = int(mask.sum())
    if n_primary_total < MIN_PRIMARY_POINTS:
        return None
    xyz = np.asarray(points[mask][:, :3], dtype=np.float64)
    cluster = _largest_cluster(xyz)
    purity = cluster.shape[0] / float(n_primary_total)
    if cluster.shape[0] < MIN_PRIMARY_POINTS or purity < MIN_PURITY:
        return None

    rear_x = float(np.percentile(cluster[:, 0], 2.0))
    center_x = rear_x - constants["dx"] + constants["size_x"] / 2.0
    center_y = float(np.median(cluster[:, 1])) + constants["dy"]

    ground = _ground_z(center_x, center_y, road_points)
    if ground is None:
        ground = float(np.percentile(cluster[:, 2], 2.0)) - 0.35
    return np.array(
        [[center_x, center_y, ground, constants["size_x"], constants["size_y"],
          constants["size_z"], 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
```

`sklearn` có sẵn (1.2.2). **Không** thêm dependency khác.

#### Phân lớp Car/Van — plan không nói, phải tự quyết theo metadata

`metadata.txt` của mỗi scene ghi `object_name`:

```
file_name,object_name,object_velocity,...,distance_to_object,...
2021-09-08-14-50-58_0.bag,Crafter,60,1,60,20.0,...
```

Tên thư mục cũng mang thông tin: `Crafter_dynamic/…`, `Golf_dynamic/…`.
Nhưng `object_name` là nguồn chuẩn (`Crafter` ⇒ Van, `Golf` ⇒ Car). Viết hàm:

```python
def vehicle_class_for_scene(scene_dir: pathlib.Path) -> str:
    """``"Van"`` cho Crafter, ``"Car"`` cho Golf — đọc ``metadata.txt``, không đoán theo tên thư mục."""
```

Đọc dòng thứ hai của `metadata.txt`, lấy trường `object_name`. Giá trị lạ ⇒
`ValueError` nêu tên scene và object_name.

#### CLI

Hai lệnh con:

**`build`** — mở rộng infos:

```bash
$PY scripts/build_sspp_pseudo_boxes.py build \
  --dataset-root data/SemanticSprayDataset \
  --infos-dir data --splits train val test
```

Với mỗi split: nạp `sspp_infos_<split>.pkl` (36 scene). Duyệt **cả 207 scene**
trên đĩa. Scene đã có trong infos ⇒ giữ nguyên. Scene chưa có ⇒ dựng info mới
từ `metadata.txt` + `velodyne/` + `labels/`, gọi `build_pseudo_box`, gán
`gt_boxes`/`gt_names`/`num_lidar_pts` + ba khoá `pseudo=True`, `purity`,
`n_primary`.

Split của scene mới lấy từ `object_velocity` trong `metadata.txt` theo luật
ADR-0005: `train={60,80,100,120}`, `val={70,110}`, `test={50,90,130}`.

Ghi `data/sspp_infos_<split>_pseudo.pkl`. In một dòng mỗi split:

```
PSEUDO_BOX split=<s> frames=<n> built=<k> dropped=<d> pure_p50=<p>
```

**`validate`** — kiểm payoff trên 36 scene có box human:

```bash
$PY scripts/build_sspp_pseudo_boxes.py validate \
  --dataset-root data/SemanticSprayDataset --max-frames 600
```

Dựng pseudo box cho frame có human box rồi so BEV IoU + 3D IoU. In:

```
PSEUDO_VALIDATE frames=<n> bev_iou_p50=<x> iou3d_p50=<x> ge07=<frac>
```

Ngưỡng chặn: **BEV p50 ≥ 0,90 và 3D p50 ≥ 0,85**. Thấp hơn ⇒ builder sai,
**dừng, báo PM** — đừng ghi file.

### B. `scripts/build_sspp_folds.py` + `data/sspp_folds.json`

Quy tắc ADR-0006 D1: `fold = rank(speed) mod 3 + 1` trên 9 tốc độ đã sort
(50…130). Test speeds thành ra:

```
fold 1: [50, 80, 110]    fold 2: [60, 90, 120]    fold 3: [70, 100, 130]
```

Mỗi fold: `train.human_scenes == 24`, `test.human_scenes == 12`,
`test.scenes` cộng lại = **207** (không trùng), `test.frames` cộng lại = **17.419**.

**Vì sao 24/12 khớp tuyệt đối** — đã đếm trên đĩa: mỗi tốc độ có đúng **4 scene
human**, 9 tốc độ × 4 = 36. Mỗi fold test 3 tốc độ ⇒ 12 scene test, 24 train.
Không fold nào lệch:

```
human scene theo tốc độ: {50:4, 60:4, 70:4, 80:4, 90:4, 100:4, 110:4, 120:4, 130:4}
fold1 test {50,80,110} → 12 test / 24 train
fold2 test {60,90,120} → 12 test / 24 train
fold3 test {70,100,130} → 12 test / 24 train
```

Frame human theo tốc độ cũng đã đếm, dùng được để cross-check `frames`:

```
{50:374, 60:319, 70:304, 80:307, 90:332, 100:256, 110:205, 120:242, 130:248}
                                                              tổng 2.587
```

Quy tắc fold đã kiểm bằng code: `rank(speed) mod 3 + 1` cho đúng ba bộ trên.

Ghi `data/sspp_folds.json`, in `SSPP_FOLDS folds=3 test_scenes=207 test_frames=17419`.

## Test phải viết

### `tests/test_pseudo_boxes.py` — 6 test

Ba test của plan (đã chạy thử, pass) + ba test cho phần plan thiếu:

| # | test | khẳng định |
|---|---|---|
| 1 | `test_pseudo_box_matches_a_clean_vehicle_cloud` | dài 4.2503 / rộng 2.0215 / cao 1.5006 / yaw 0 / `z_đáy ≈ −0.40 ±0.20` |
| 2 | `test_gate_rejects_a_spray_dominated_cluster` | 500 điểm spray + 40 điểm xe ⇒ `None` |
| 3 | `test_too_few_points_returns_none` | 5 điểm ⇒ `None` |
| 4 | `test_van_uses_the_crafter_constants` | `CLASS_CONSTANTS["Van"]["size_x"] == 6.8288`; box dựng với `"Van"` có `box[0,3] ≈ 6.8288` |
| 5 | `test_vehicle_class_comes_from_metadata_not_the_folder_name` | `metadata.txt` ghi `Crafter` trong thư mục tên bất kỳ ⇒ `"Van"`; ghi `Golf` ⇒ `"Car"` |
| 6 | `test_unknown_object_name_raises` | `object_name = "Unimog"` ⇒ `ValueError` |

Test 5 phải dùng `tmp_path`, tự ghi `metadata.txt` hai dòng (header + dữ liệu).

### `tests/test_sspp_folds.py` — 3 test

Ba test của plan (dòng 1651–1672). Chúng dùng `scene_rows` — một list
`{"scene": str, "speed": float, "frames": int, "human": bool}`. Hàm
`build_folds(scene_rows)` phải nhận được list đó, để test không cần đọc đĩa.

## Thứ tự làm

1. `scripts/__init__.py` **đã có** (ticket 07) — không tạo lại.
2. Viết `tests/test_pseudo_boxes.py` + `tests/test_sspp_folds.py` (9 test) trước.
3. Chạy: phải đỏ bằng `ModuleNotFoundError`.
4. Viết hai script.
5. Chạy tới **9 passed**.
6. Chạy toàn repo.
7. Chạy `build` thật trên 3 split, rồi `validate --max-frames 600`.

## Cách chạy Python (bắt buộc)

`python` / `python3` / `pytest` / `pip` / `conda` trần **hỏng** — trỏ vào conda
23.9.0 và chết bằng `An unexpected error has occurred.`

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

`timeout` **không có** trên macOS. **Baseline: 250 passed.** Số khác ⇒ DỪNG.

Kỳ vọng sau khi xong: **259 passed** (250 + 9).

## Ràng buộc

- **KHÔNG** sửa `scripts/build_sspp_split.py` — nó có invariant
  `EXPECTED_SCENES = 36` bảo vệ split đang dùng cho metric.
- **KHÔNG** sửa `spray/plume*.py`, `raycast`, `beam_model`, `sspp_adapter`.
- **KHÔNG** sửa `mit/bevfusion/`.
- **KHÔNG** sửa test cũ.
- **KHÔNG** ghi đè `data/sspp_infos_{train,val,test}.pkl` — chỉ ghi file
  `_pseudo.pkl` mới.
- **KHÔNG** dùng pseudo box cho val/test/metric. Pseudo box **chỉ cho train**:
  3D IoU p50 0,872 nghĩa là metric sẽ bị chính label noise chi phối; và pseudo
  scene là `itr_after_water` 2…6 (khô hơn) trong khi 36 scene human đều `itr=1`
  ⇒ đổi cả phân bố spray, không chỉ đổi nhãn.
- Không `git commit`.

## Xong khi

1. `... -m pytest tests/test_pseudo_boxes.py tests/test_sspp_folds.py -q` →
   **9 passed**.
2. `... -m pytest -q` toàn repo → **259 passed**, 0 failed, 0 skipped.
3. Chạy thật và ghi số vào câu trả lời:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \
  scripts/build_sspp_pseudo_boxes.py build \
  --dataset-root data/SemanticSprayDataset --infos-dir data --splits train val test \
  2>&1 | grep PSEUDO_BOX

CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \
  scripts/build_sspp_pseudo_boxes.py validate \
  --dataset-root data/SemanticSprayDataset --max-frames 600 2>&1 | grep PSEUDO_VALIDATE

CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \
  scripts/build_sspp_folds.py --dataset-root data/SemanticSprayDataset \
  --out data/sspp_folds.json 2>&1 | grep SSPP_FOLDS
```

Mốc phải khớp, sai là **dừng và báo PM**:

| dòng | kỳ vọng |
|---|---|
| `PSEUDO_BOX … built=` | cộng 3 split **≥ 14.600** (≥ 98 % của 14.832) |
| `PSEUDO_BOX … pure_p50=` | **≥ 0,95** |
| `PSEUDO_VALIDATE … bev_iou_p50=` | **≥ 0,90** |
| `PSEUDO_VALIDATE … iou3d_p50=` | **≥ 0,85** |
| `SSPP_FOLDS … test_scenes=` | **207** |
| `SSPP_FOLDS … test_frames=` | **17419** |

4. Kiểm ba file mới tồn tại và đúng cỡ:

```bash
ls -la data/sspp_infos_*_pseudo.pkl data/sspp_folds.json
```

5. Ghi vào câu trả lời: số `passed` trước/sau, cả ba dòng marker, và output
   `ls` ở mục 4.

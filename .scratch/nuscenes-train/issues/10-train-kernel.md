# Ticket 10 — Phase 5b: kernel Kaggle `kaggle/train_nuscenes/`

**Skill:** không
**PHỤ THUỘC:** ticket 09 đã commit (`1709df2`).
`git status` phải sạch ngoài `.scratch/`.

## Mục tiêu (một câu)

Dựng kernel Kaggle train **một** arm (A hoặc B) theo `--arm`, dùng lại chuỗi cài
+ compile CUDA đã chạy thật của gate C, và **chứng minh plume vào được model**
bằng số đếm điểm — không tin log "train xong".

## Bối cảnh — ba điều phải biết trước khi viết

### 1. `bootstrap` không có trong repo — nó nằm trong dataset Kaggle

Plan `T20` ghi "chép từ `kaggle/gate_c/kernel.py` dòng 315–340". **Sai.** Đoạn
đó chỉ là 4 dòng **gọi**:

```python
bootstrap.install_env()
toolchain = bootstrap.choose_toolchain()
ops_ok, ops_report = bootstrap.build_ops(toolchain)
stack_ok, probe = bootstrap.verify_stack()
```

Module thật được nạp động (`kernel.py:153-159`):

```python
spec = importlib.util.spec_from_file_location("gate_c_e2e_bootstrap", path)
```

`path` trỏ tới `kaggle/e2e/main.py` **trong dataset `nguynhuy9669/sspp-gate-c-code`**.
Repo này **không có** `kaggle/e2e/` — chỉ có `gate_c/`, `gate_c_full/`,
`gate_c_verify5/`.

Đã tải dataset về `~/.hermes/drafts/spray-pilot/gate_c_code/` và đọc file thật
(**791 dòng**). Bản sao để đối chiếu:

```
~/.hermes/drafts/spray-pilot/gate_c_code/kaggle/e2e/main.py
```

**Việc phải làm:** copy file đó vào `kaggle/train_nuscenes/bootstrap.py` và ghi
đầu file xuất xứ. Đừng import từ dataset — nếu Kaggle xoá/đổi dataset thì mất.

### 2. Chuỗi cài đặt thật (`main.py:405-471`), đừng đoán

```
Python 3.8.20   qua `uv python install 3.8.20` (KHÔNG phải apt, không cần root)
venv            scratch/env, python = venv/bin/python

setuptools   setuptools==59.5.0  wheel  packaging==21.3  ninja
torch        torch==1.10.1+cu113  torchvision==0.11.2+cu113  numpy==1.22.4
             index: https://download.pytorch.org/whl/cu113
mmcv-full    mmcv-full==1.4.0
             index: -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
mmdet        mmdet==2.20.0  matplotlib  terminaltables  pycocotools  six
             scipy  pyyaml  numpy==1.22.4  numba==0.58.1
pytest       pytest
```

Cổng kiểm bắt buộc (`main.py:462-471`):

```
probe phải == "1.10.1+cu113 1.4.0 2.20.0"   (torch mmcv mmdet)
lệch => fail("env", ...)
```

Pin repo BEVFusion:

```
PIN_FULL  = da93b27d0fe4563eecd46604e6cc5ddf1c5bd1ea
REPO_URL  = https://github.com/mit-han-lab/bevfusion.git
```

Các hàm cần giữ nguyên: `extract_code`, `clone_pin`, `uv_prefix`,
`pip_into_env`, `install_env`, `nvcc_release`, `discover_toolkits`,
`install_cuda_11_8`, `cuda_11_candidates`, `choose_toolchain`, `build_ops`,
`verify_stack`.

**Chỉ đổi bước cuối:** `gate_c/kernel.py:243` định nghĩa `run_gate_c(checkpoint)`
— hàm đó **nằm trong `gate_c/kernel.py`, KHÔNG nằm trong `e2e/main.py`** (đã kiểm:
`grep 'def run_gate_c' kaggle/e2e/main.py` → rỗng). Vậy `bootstrap.py` copy về
**không có** `run_gate_c` từ đầu, `grep` sạch là chuyện đương nhiên.

Nghĩa là: `bootstrap.py` chỉ là **thư viện hạ tầng** (extract → clone → install →
toolchain → build_ops → verify_stack). Nó không biết gì về gate C hay train.
`main.py` mới là nơi gọi chuỗi đó rồi chạy việc của mình — giống `gate_c/kernel.py`
gọi `bootstrap.*` rồi `run_gate_c`.

**Ghi đầu `bootstrap.py`:**

```python
"""Ported verbatim from kaggle/e2e/main.py in dataset
nguynhuy9669/sspp-gate-c-code (verified GATE_C_KERNEL_OK frames=954).

That file is NOT in this repo — it shipped only inside the Kaggle dataset.
Copied here so the build chain survives the dataset being deleted.

Nothing removed: this module is infrastructure only (extract / clone / install
/ toolchain / build_ops / verify_stack). It never contained run_gate_c — that
lives in kaggle/gate_c/kernel.py:243. The caller decides what to run after
verify_stack().
"""
```

`bootstrap.main()` cuối file gọi `run_tests()` rồi in `E2E_OK`. **Bỏ hoặc để
nguyên đều được**, vì `main.py` của kernel này không gọi `bootstrap.main()` —
nó gọi từng hàm. Nhưng nếu để, thêm ghi chú rằng nó là entry point cũ không dùng.

### 3. Chặn thật: **không có dữ liệu nuScenes ở đâu cả**

Đã kiểm cả ba nơi:

```
máy này          data/ chỉ có roadspray 18G, SemanticSprayDataset 16G, sspp_infos_*.pkl
                 KHÔNG có nuscenes/, KHÔNG có v1.0-mini/, KHÔNG có nuscenes_infos_*.pkl
Kaggle user      chỉ có bevfusion-spray-pilot-code, bevfusion-spray-ckpt,
                 sspp-gate-c-code, sspp-gate-c-data, falling-note-source
                 KHÔNG có dataset nuScenes nào
repo             checkpoints/ rỗng (ngoài data/lidar-only-det.pth 32 MB)
```

Plan giả định "có `nuscenes_infos_*.pkl`" nhưng **không nói lấy từ đâu**. Đây
là chặn thật, không phải chi tiết nhỏ.

**Nên kernel phải làm được hai việc:**

1. **Fail sớm và rõ** nếu thiếu dữ liệu — in ra *đúng* cái gì thiếu, chứ không
   `FileNotFoundError` sâu trong dataloader ở bước 1500.
2. **Chạy được ở chế độ `--dry-run`**: dựng model + pipeline + dataloader thật,
   lấy **một batch thật** nếu có dữ liệu, hoặc một batch **tổng hợp** nếu không,
   rồi in số điểm. Chế độ này chứng minh code đúng mà không cần dữ liệu — và đó
   là thứ chạy được ngay hôm nay.

## Files phải tạo

```
kaggle/train_nuscenes/kernel-metadata.json
kaggle/train_nuscenes/bootstrap.py       # copy từ dataset, sửa 1 bước cuối
kaggle/train_nuscenes/main.py            # train 1 arm; --dry-run để tự kiểm
kaggle/train_nuscenes/task_args.txt
tests/test_train_kernel.py               # 9 test, chạy local, không cần GPU
```

### `kernel-metadata.json`

```json
{
  "id": "nguynhuy9669/bevfusion-spray-train-nuscenes",
  "title": "BEVFusion spray train nuscenes A/B",
  "code_file": "main.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": true,
  "keywords": [],
  "dataset_sources": [
    "nguynhuy9669/bevfusion-spray-pilot-code",
    "nguynhuy9669/sspp-gate-c-code"
  ],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
```

### `task_args.txt`

```
--arm=B --max-iters=2000 --seed=0 --out=/kaggle/working/arm_b.pth
```

### `main.py` — bốn assert bắt buộc (plan T20), cộng ba cái tôi thêm

Plan yêu cầu:

1. In `AB_INFO arm=<A|B> steps=<n> batch=<n> lr=<x> plume_cache=<path|none> n_tokens=<k>`
2. Mỗi 50 bước in `n_points_min` / `n_points_max` **của batch** — arm B phải
   **lớn hơn** arm A trên cùng frame chỉ số; bằng nhau ⇒ plume không vào, dừng
3. `checkpoint` phải đúng **33.362.653 byte** trước khi load (sai ⇒ `SystemExit`)
4. Kết thúc in `AB_TRAIN_OK arm=<X> steps=<n> ckpt=<path> size=<bytes>`

Thêm (vì thiếu thì lỗi im lặng):

5. **`--dry-run`**: dựng config + model + dataloader, lấy 1 batch, in
   `DRY_RUN_OK arm=<X> n_points=<n> pipeline_steps=<n>` rồi thoát 0. Không có
   dữ liệu thì dùng batch tổng hợp `torch.randn` đúng shape và in
   `DRY_RUN_SYNTHETIC` — vẫn chứng minh được code import + build model được.
6. **Fail sớm nếu thiếu dữ liệu**: trước khi vào vòng train, kiểm
   `ann_file`, `data_root`, `plume_cache` (nếu arm B). Thiếu ⇒ in
   `MISSING_DATA <tên> <đường dẫn>` cho **từng** thứ thiếu, rồi `SystemExit(2)`.
   Không để lỗi nổ ở bước 1500.
7. **Arm B phải có cache thật**: `PlumeCache.get(token)` cho mọi token trong
   dataset phải không raise. Đếm `n_tokens` và `empty`; `empty > 0` ⇒
   `SystemExit(3)` vì plume rỗng nghĩa là arm B = arm A.

**Spec lấy từ `spray.ab_config.TRAIN_SPEC`** — không hard-code lại. Import:

```python
from spray.ab_config import TRAIN_SPEC, PLUME_STEP, build_cfg
```

`main.py` phải **assert** `TRAIN_SPEC` khớp với những gì nó sẽ chạy, và in ra.
Nếu Kaggle code dataset là bản cũ (thiếu `ab_config`), fail ngay với
`CODE_STALE` — đây là bẫy "upload không bump version" mà plan đã ghi.

## Test phải viết — `tests/test_train_kernel.py`, 9 test

Chạy local, **không cần GPU, không cần mmcv**. Test cấu trúc + logic thuần.

| # | test | khẳng định |
|---|---|---|
| 1 | `test_kernel_metadata_is_valid` | `id` bắt đầu `nguynhuy9669/`; `enable_gpu is True`; `code_file == "main.py"`; `language == "python"` |
| 2 | `test_kernel_metadata_cites_sources` | `dataset_sources` chứa cả `bevfusion-spray-pilot-code` và `sspp-gate-c-code` |
| 3 | `test_task_args_parse` | đọc `task_args.txt`, split, chứa `--arm=B`, `--max-iters=2000`, `--seed=0`; `--arm` ∈ {A,B} |
| 4 | `test_bootstrap_records_provenance` | `bootstrap.py` có chuỗi `kaggle/e2e/main.py` và `sspp-gate-c-code` trong 40 dòng đầu — chứng minh xuất xứ được ghi |
| 5 | `test_bootstrap_has_pinned_versions` | `bootstrap.py` chứa `mmcv-full==1.4.0`, `mmdet==2.20.0`, `torch==1.10.1+cu113`, `da93b27d0fe4563eecd46604e6cc5ddf1c5bd1ea` |
| 6 | `test_bootstrap_keeps_the_full_infrastructure` | `bootstrap.py` định nghĩa đủ **12** hàm hạ tầng: `extract_code`, `clone_pin`, `uv_prefix`, `pip_into_env`, `install_env`, `nvcc_release`, `discover_toolkits`, `install_cuda_11_8`, `cuda_11_candidates`, `choose_toolchain`, `build_ops`, `verify_stack`. Thiếu hàm nào ⇒ chép thiếu, build sẽ nổ trên Kaggle. (File gốc có 22 hàm; 10 còn lại là helper logging/`run_tests`/`main` — không bắt buộc) |
| 7 | `test_main_imports_train_spec_from_ab_config` | `main.py` chứa `from spray.ab_config import`; **không** chứa `grad_clip=5.0` hay `grad_clip = 5.0` (bắt tái phát lỗi cũ) |
| 8 | `test_main_has_the_four_plan_markers` | `main.py` chứa cả 4 chuỗi marker `AB_INFO`, `AB_TRAIN_OK`, `n_points_min`, `MISSING_DATA` |
| 9 | `test_main_py_compiles` | `py_compile.compile("kaggle/train_nuscenes/main.py", doraise=True)` và file `bootstrap.py`; cả hai qua |

Test 6 và 7 là hai cái quan trọng nhất — chúng khoá đúng hai lỗi đã trả giá:
chép nhầm file, và hard-code hyperparameter.

## Thứ tự làm

1. Tạo `kaggle/train_nuscenes/` + copy `bootstrap.py` từ
   `~/.hermes/drafts/spray-pilot/gate_c_code/kaggle/e2e/main.py`.
2. Sửa bước cuối của `bootstrap.py`: đổi `run_gate_c` → `run_train` (hoặc bỏ
   hẳn `run_gate_c` và để `main.py` gọi). Ghi khối provenance.
3. Viết `tests/test_train_kernel.py` (9 test) — **trước**.
4. Chạy: phải đỏ (`FileNotFoundError` hoặc `AssertionError`) vì chưa có
   `main.py`/metadata.
5. Viết `kernel-metadata.json`, `task_args.txt`, `main.py`.
6. Chạy tới **9 passed**.
7. Chạy toàn repo.

## Cách chạy Python (bắt buộc)

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

`python`/`python3`/`pytest`/`pip`/`conda` trần **hỏng** (conda 23.9.0 plugin).
`timeout` không có trên macOS.

**Baseline: 269 passed.** Số khác ⇒ DỪNG, báo PM.

Kỳ vọng sau khi xong: **278 passed** (269 + 9).

## Ràng buộc

- **KHÔNG** sửa `mit/bevfusion/` (kể cả `configs/`).
- **KHÔNG** sửa `spray/`, `scripts/`, `tests/` cũ (trừ file test mới).
- **KHÔNG** thêm dependency vào repo — kernel chạy trên Kaggle, không chạy ở đây.
- **KHÔNG** gọi Kaggle API, không push kernel, không upload dataset.
- **KHÔNG** commit.
- `bootstrap.py` là **bản copy có sửa**, không phải import từ dataset — và phải
  ghi rõ xuất xứ trong 40 dòng đầu.

## Xong khi

1. `... -m pytest tests/test_train_kernel.py -q` → **9 passed**.
2. `... -m pytest -q` → **278 passed**, 0 failed, 0 skipped.
3. Ba invariant còn đúng:

```bash
grep -nE 'MAX_AGE_FACTOR =|RADIUS_MAX_M =' spray/plume_state.py
grep -c sample_wfh_mm spray/plume.py
grep -rn diffusion_alpha spray/ | wc -l
```

4. Chứng minh bằng số — chạy và in:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -c "
import json, pathlib, py_compile
m = json.load(open('kaggle/train_nuscenes/kernel-metadata.json'))
print('id =', m['id'])
print('gpu =', m['enable_gpu'], '| sources =', len(m['dataset_sources']))
print('args =', pathlib.Path('kaggle/train_nuscenes/task_args.txt').read_text().strip())
b = pathlib.Path('kaggle/train_nuscenes/bootstrap.py').read_text()
print('bootstrap dong =', b.count(chr(10))+1)
print('co run_gate_c?', 'def run_gate_c' in b)
for s in ('mmcv-full==1.4.0','mmdet==2.20.0','torch==1.10.1+cu113','da93b27d0fe4563eecd46604e6cc5ddf1c5bd1ea'):
    print(' pin', s, '=', s in b)
mm = pathlib.Path('kaggle/train_nuscenes/main.py').read_text()
for s in ('AB_INFO','AB_TRAIN_OK','n_points_min','MISSING_DATA','DRY_RUN_OK'):
    print(' marker', s, '=', s in mm)
py_compile.compile('kaggle/train_nuscenes/main.py', doraise=True)
py_compile.compile('kaggle/train_nuscenes/bootstrap.py', doraise=True)
print('COMPILE_OK')
"
```

5. Ghi vào câu trả lời: số `passed` trước/sau, ba lệnh invariant, toàn bộ output
   mục 4, và **nêu rõ** dữ liệu nuScenes đang thiếu ở đâu nên chưa chạy thật được.

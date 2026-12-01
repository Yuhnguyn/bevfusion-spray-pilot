# Ticket 02b — Bảng tia HDL-32E cho nuScenes

## Bối cảnh

Generator plume hiện dùng `spray/beam_model.py::load_beam_table()` — lưới **30 ring**
trên FOV **−4,06…+5,88°**, azimuth `0,197307°` (1.825 cột) = 54.750 tia. Bảng đó
dựng để khớp **SSPP / RoadSpray** và đúng cho SSPP: đo 477.620 điểm thật của
`Crafter_dynamic` + `Golf_dynamic` cho thấy dải repo bao **~97 %** điểm.

nuScenes dùng cảm biến khác — **Velodyne HDL-32E**. Đo trực tiếp 4 file
`samples/LIDAR_TOP/*.pcd.bin` của bản Kaggle `babydriver1233/lephyjepa-nuscenes-mini-lidar-dataset-v-1-0`:

```
32 ring, elevation -30,66° … +10,68°, bước dọc 1,333°
azimuth step 0,3195°  ->  1.127 tia/vòng
tổng 36.064 tia
dao động elevation giữa 4 frame: p50 0,066° · max 0,271°
lệch tối đa so với lưới ĐỀU -30,67 + 1,333·k : 0,092°  (6,9 % bước)
```

**Hệ quả nếu dùng bảng cũ cho nuScenes** — cùng một cụm bụi (sau bánh xe, cao 0,5 m,
cảm biến cao 1,84 m, bán kính 0,3 m), đếm tia trúng:

```
khoảng cách   góc ngẩng   bảng cũ 30-ring   bảng HDL-32E
     5 m        -15,0°          0                85
     7 m        -10,8°          0                69
    10 m         -7,6°          0                40
    15 m         -5,1°         57                19
    20 m         -3,8°         65                11
```

Tức bảng cũ **mù hoàn toàn** với bụi gần (bụi nằm dưới sàn −4,06°), và **dày ~6×**
với bụi xa. Đo trên 404 frame Mini: **89,6 %** (60/67) frame sinh được bụi có
`lead_x ≤ 15 m` — đúng vùng bảng cũ mù. Số tia trúng tỉ lệ với `P_det` ⇒ mật độ bụi sai.

Thêm một lỗi đã đo: **6,2 %** điểm nuScenes có `ring ≥ 30`, mà
`spray/raycast.py:455` lọc `valid = rings < elevation_count` ⇒ những điểm đó bị bỏ
qua **âm thầm**.

Quyết định của user: **dựng bảng HDL-32E riêng** (hướng 1). Không sửa bảng SSPP.

## Việc phải làm

### 1. Thêm bảng HDL-32E vào `spray/beam_model.py`

Thêm hằng số + loader, **không sửa** bất kỳ hằng số hiện có:

```python
# [ĐO] nuScenes LIDAR_TOP = Velodyne HDL-32E, đo trên 4 frame
# (samples/LIDAR_TOP/*.pcd.bin, babydriver1233 Mini). Lưới đều lệch tối đa
# 0,092° so với bảng đo được (6,9 % bước) => dùng lưới đều là đủ.
NUSCENES_ELEVATION_MIN_DEG = -30.67
NUSCENES_ELEVATION_MAX_DEG = 10.67
NUSCENES_ELEVATION_STEP_DEG = 1.333   # = 4/3, cho đúng 32 ring
NUSCENES_AZIMUTH_STEP_DEG = 0.3195    # đo được, 360/0.3195 = 1.127 cột
```

```python
def load_nuscenes_beam_table() -> BeamTable:
    """Bảng HDL-32E của nuScenes — 32 ring × 1.127 cột = 36.064 tia."""
```

Yêu cầu kỹ thuật:
- `np.arange(NUSCENES_ELEVATION_MIN_DEG, NUSCENES_ELEVATION_MAX_DEG + 1e-9, 4/3)`
  phải ra **đúng 32** phần tử. Dùng `1e-9` để bao điểm cuối; nếu ra 31 hoặc 33 thì
  assert và báo lỗi, **đừng** tự đổi step.
- `int(round(360.0 / NUSCENES_AZIMUTH_STEP_DEG))` phải ra **1.127**. Nếu ra 1126
  hoặc 1128, assert và báo — đừng tự làm tròn step.
- Thêm cả hai vào `__all__`.
- Docstring phải ghi `[ĐO]` + nguồn (4 frame Mini) + lệch 0,092° so với lưới đều.

### 2. Sửa `omega_tia_sr` để dùng bảng, không dùng hằng số toàn cục

Hiện tại `spray/beam_model.py:128`:

```python
elevation_step = np.radians(ELEVATION_STEP_DEG)   # ← BỎ QUA table
```

Hàm nhận `table` nhưng tính `omega` bằng hằng số của SSPP. Với bảng HDL-32E nó sẽ
trả **sai**. Sửa thành bước dọc suy từ chính bảng:

```python
def omega_tia_sr(table: BeamTable) -> float:
    """Solid angle of one beam cell, ``Δaz · Δel`` in steradians.

    ``Δel`` is taken from ``table`` (median gap when it has ≥2 rings), not from
    the module-level SSPP constant — the nuScenes table has a different step.
    """
    elevation = np.asarray(table.elevation_deg, dtype=np.float64)
    if elevation.size >= 2:
        elevation_step_deg = float(np.median(np.diff(elevation)))
    else:
        elevation_step_deg = ELEVATION_STEP_DEG
    return float(np.radians(table.azimuth_step_deg) * np.radians(elevation_step_deg))
```

Với bảng SSPP hiện tại hàm này **phải giữ nguyên kết quả** `2,003e-5` (test
`tests/test_beam_model.py:63` khoá số này, `rel=1e-2`).

`omega_tia_sr` **không** nằm trên đường `raycast.py` (raycast đếm tia trúng thật,
không dùng `omega`), nhưng các script đo dùng nó ⇒ phải đúng.

### 3. Truyền bảng vào generator

`spray/plume_transform.py:133` đang hard-code `table=load_beam_table()`. Thêm tham
số ctor `beam_table: BeamTable | None = None`, mặc định `load_beam_table()` để
**không đổi hành vi cũ**. Tương tự cho bất kỳ entry point nào khác mà
`scripts/build_plume_cache.py` sẽ gọi (file đó chưa tồn tại, ticket khác làm).

### 4. Test mới trong `tests/test_beam_model.py`

Thêm đúng 6 test, **không sửa** test cũ:

| tên | khẳng định |
|---|---|
| `test_nuscenes_table_has_32_rings` | `len(...elevation_deg) == 32` |
| `test_nuscenes_table_spans_hdl32e_fov` | ring đầu `-30.67` ± 0,01; ring cuối `10.67` ± 0,01 |
| `test_nuscenes_azimuth_count_is_1127` | `round(360 / step) == 1127` |
| `test_nuscenes_table_differs_from_sspp` | `load_nuscenes_beam_table() != load_beam_table()` và số ring khác |
| `test_omega_uses_the_table_not_the_global_constant` | `omega_tia_sr(nuscenes) != omega_tia_sr(sspp)`, và `omega(nuscenes) == radians(0.3195)*radians(4/3)` ± 1e-4 tương đối |
| `test_sspp_omega_unchanged` | `omega_tia_sr(load_beam_table()) == pytest.approx(2.003e-5, rel=1e-2)` |

### 5. Script đo — `scripts/measure_hdl32e_vs_sspp_beams.py`

Xuất bảng đếm tia trúng cho báo cáo, **chạy trên laptop, không cần GPU**:

- hai bảng: `load_beam_table()` và `load_nuscenes_beam_table()`
- khoảng cách `5,7,10,15,20,25,30,40,50 m`; cụm cao 0,5 m, cảm biến 1,84 m,
  bán kính `0,3` và `0,6` m
- in bảng markdown ra stdout, mỗi dòng: `dist | goc_ngang | n_sspp | n_hdl32e | ratio`
- kèm một dòng tổng kết: tổng số tia mỗi bảng, và số khoảng cách mà `n_sspp == 0`

Ghi kết quả vào `docs/measurements/hdl32e-beam-table.md` (tạo mới) — bảng trên,
cộng 2 dòng kết luận, cộng câu "bảng SSPP giữ nguyên cho SSPP".

## Cách chạy Python trong repo này (đọc trước, đừng đoán)

`python` trong PATH trỏ vào conda và **hỏng** vì lỗi plugin:

```
An unexpected error has occurred. Conda has prepared the above report.
```

Đừng chạy `python`, `python3`, `conda activate`, `pip install`. Luôn dùng đúng
lệnh này (đã kiểm, chạy được, baseline **201 passed**):

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

Đọc file / chạy script cũng dùng `/opt/anaconda3/bin/python` với hai biến môi
trường đó. Không cần cài gì thêm: numpy + pytest đã có sẵn.

## Ràng buộc

- **KHÔNG** sửa `ELEVATION_MIN_DEG`, `ELEVATION_MAX_DEG`, `ELEVATION_STEP_DEG`,
  `AZIMUTH_STEP_DEG`. SSPP đang dùng và đã kiểm 97 % điểm thật.
- **KHÔNG** sửa `load_beam_table()` hay số ring 30 (`tests/test_beam_model.py:31`
  assert `elevation.size == 30`).
- **KHÔNG** sửa `spray/raycast.py`, `spray/plume.py`, `spray/plume_state.py`.
- **KHÔNG** đổi `PAPER_P_DET_MU/SIGMA` hay bất kỳ tham số `P_det` nào.
- **KHÔNG** dùng cột `ring` của SSPP để dựng bảng — đã đo là rác
  (15 ring liên tiếp đều quanh 0°, xem `docs/adr/decision-log.md` ticket 28b/29c).
- Không thêm dependency mới. Chỉ numpy + pytest.
- Không commit. Để working tree cho parent review.

## Xong khi

1. `pytest tests/test_beam_model.py -q` → **tất cả pass**, gồm 6 test mới.
2. `pytest -q` (toàn repo) → **không test nào fail**. Baseline hiện tại: ghi lại
   số `passed` **trước** khi sửa bằng `pytest -q 2>&1 | tail -3`, rồi so sau.
3. `python -c "from spray.beam_model import load_nuscenes_beam_table as f; t=f(); print(len(t.elevation_deg), round(360/t.azimuth_step_deg))"`
   in ra đúng `32 1127`.
4. `scripts/measure_hdl32e_vs_sspp_beams.py` chạy xong, in bảng, và bảng đó khớp
   với các số đã ghi ở phần Bối cảnh (5 m: 0 vs 85; 10 m: 0 vs 40; 20 m: 65 vs 11).
5. `docs/measurements/hdl32e-beam-table.md` tồn tại và có bảng.
6. Ghi vào cuối câu trả lời: số `passed` trước/sau, output của lệnh ở mục 3,
   và bảng của mục 4.

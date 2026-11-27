# Bảng tia HDL-32E cho nuScenes (đo 2026-11-27)

Trả lời câu: **có dùng bảng tia của SSPP để dựng plume cho nuScenes được không?**
Không. Tài liệu này ghi số đo và lý do.

Mọi số đọc từ file thật, không chép tài liệu.

## 1. Ba cảm biến khác nhau bị gọi lẫn

| | VLP-32C (RoadSpray) | `load_beam_table()` | HDL-32E (nuScenes) |
|---|---|---|---|
| số tia dọc | 32 | **30** | 32 |
| FOV dọc | −25°…+15° | **−4,06°…+5,60°** | −30,67°…+10,67° |
| bước dọc | 0,33° giữa, thưa rìa | **0,333° đều** | 1,333° đều |
| tia ngang | ~1.800 | **1.825** (0,197307°) | **1.127** (0,3195°) |
| tổng tia | – | **54.750** | **36.064** |
| góc khối 1 ô | – | **2,00e-5 sr** | **1,30e-4 sr** |

`32` là số tia của phần cứng; `30` là số dòng của bảng. Hai số khác thứ.
Kiểm số học: `arange(−4,06, 5,88, 0,333)` = 30 ring. Muốn 32 ring trên cùng dải
9,94° thì bước phải là `9,94/31 = 0,3206°`, không phải 0,333°.

## 2. Dải hẹp là ĐÚNG cho SSPP

Đo 8 file `velodyne/*.bin` mỗi cảm biến (477.620 điểm):

```
Crafter_dynamic  233.980 điểm   elev p1 = −4,69°   p99 = +2,88°   trong dải repo: 96,86 %
Golf_dynamic     243.640 điểm   elev p1 = −4,70°   p99 = +1,62°   trong dải repo: 97,09 %
```

Dải repo **bao 97 %** điểm thật. Cảm biến SSPP gắn nhìn mặt đường phía trước nên
chỉ thấy ngần ấy góc. Quyết định đã khai ở `docs/adr/decision-log.md` (ticket
28b/29c) và `a3-parameter-provenance.md` (`[CHỌN]`: áp bước 0,333° của paper —
paper chỉ nói 0,333° ở *central FOV* — lên cả dải).

**Lỗi không nằm ở dải, mà ở chỗ bê nguyên sang nuScenes.**

## 3. Bảng HDL-32E đo được `[ĐO]`

4 frame `samples/LIDAR_TOP/*.pcd.bin` (bản Kaggle
`babydriver1233/lephyjepa-nuscenes-mini-lidar-dataset-v-1-0`):

```
32 ring, elevation −30,66° … +10,68°
bước dọc đo được      p50 1,334°   min 1,187°   max 1,615°
azimuth step          0,3195°      → 1.127 tia/vòng
dao động giữa 4 frame p50 0,066°   max 0,271°
lệch tối đa so với lưới ĐỀU −30,67 + (4/3)·k :  0,092°  = 6,9 % bước
```

Vì lệch tối đa dưới 7 % bước, dùng **lưới đều** là đủ — không cần bảng đo được.
Đó là `load_nuscenes_beam_table()`: `−30,67 + (4/3)·k`, 32 ring × 1.127 = 36.064 tia.

Đo được 20/32 ring ở `d > 8 m` vì ring thấp chỉ có điểm sát cảm biến (ring 22–31 có
`d` trung vị **0,2 m** khi lọc `far`; elevation của chúng lấy từ toàn bộ điểm).

## 4. Hệ quả: cùng một cụm bụi, đếm tia trúng

Cụm sau bánh xe, cảm biến cao 1,84 m, cụm cao 0,5 m, bán kính **0,3 m**:

```
dist   góc ngẩng   sspp_dis   nusc_dis   ratio_dis   sspp_ana   nusc_ana   ratio_ana
   5      −15,00°          0         85        0,00      527,7       81,4        6,48
   7      −10,84°          0         69        0,00      278,2       42,9        6,48
  10       −7,63°          0         40        0,00      138,8       21,4        6,48
  15       −5,10°         57         18        3,17       62,3        9,6        6,48
  20       −3,83°         65         11        5,91       35,2        5,4        6,48
  25       −3,07°         48          7        6,86       22,5        3,5        6,48
  30       −2,56°         33          7        4,71       15,7        2,4        6,48
  40       −1,92°         18          0         inf        8,8        1,4        6,48
  50       −1,54°         12          4        3,00        5,6        0,9        6,48
```

`_dis` = dựng lưới tia rồi đếm tia cắt quả cầu — **đúng cách generator đếm**, tôn
trọng FOV. `_ana` = góc khối quả cầu / góc khối 1 ô tia — không biết FOV, chỉ để
thấy **mật độ tia** chênh bao nhiêu.

Đọc bảng:

- **`ratio_ana` hằng số 6,48×** — 1 ô tia SSPP dày hơn 6,5 lần. Đó là chênh mật
  độ thuần tuý, không phụ thuộc khoảng cách.
- **`sspp_dis = 0` ở 5–10 m**: cụm nằm dưới sàn FOV −4,06° ⇒ bảng SSPP **mù hoàn
  toàn**. HDL-32E vẫn thấy 40–85 tia.
- **15–30 m ngược lại**: bảng SSPP cho nhiều tia hơn 3–7 lần, vì nó dồn 1.825 cột
  ngang + 30 ring vào dải 10°.
- **40 m: `nusc_dis = 0`** còn `sspp_dis = 18`. Cụm cao 0,6 m ở 40 m chỉ chiếm
  0,86°, rơi vào khe giữa hai ring 1,333°. Lấy mẫu thưa ⇒ **lỗ đen ngẫu nhiên**
  theo khoảng cách. Cảm biến thật cũng vậy, nhưng nếu thấy số điểm nhảy loạn giữa
  các frame thì đây là lý do, không phải lỗi code.

Bán kính 0,6 m: `sspp_dis = 0` chỉ còn 2/9 khoảng cách (5 và 7 m), vì cụm to hơn
nên phần trên của nó vượt sàn −4,06°.

## 5. Vì sao điều này quan trọng với nuScenes

Đo trên 404 keyframe Mini:

```
spawnable (lead_x ≥ 6,49 m)     67/323 train (20,7 %)   20/81 val (24,7 %)
trong đó lead_x ≤ 15 m          60/67 = 89,6 %          19/20 = 95,0 %
```

**89,6 %** frame sinh được bụi có xe dẫn trong 15 m — đúng vùng bảng SSPP mù.
Nếu dùng bảng SSPP cho nuScenes thì phần lớn plume sinh ra **0 điểm**, hoặc sinh
rất ít vì cụm chỉ chạm mép sàn FOV. Cộng với lỗi `dt` (0,5 s keyframe vs 0,1 s mặc
định ⇒ cụm sống 5× quá lâu), mật độ sai khoảng 28 lần.

Thêm: **6,2 %** điểm nuScenes có `ring ≥ 30`, mà `spray/raycast.py:455` lọc
`valid = rings < elevation_count` ⇒ bị bỏ qua **âm thầm**.

## 6. Quyết định

Dựng bảng HDL-32E riêng (`load_nuscenes_beam_table()`), **không** sửa bảng SSPP.
Thay đổi trong `spray/beam_model.py`:

- thêm `NUSCENES_ELEVATION_{MIN,MAX,STEP}_DEG` + `NUSCENES_AZIMUTH_STEP_DEG`
- thêm `load_nuscenes_beam_table()`, assert 32 ring và 1.127 cột
- `omega_tia_sr(table)` lấy bước dọc **từ bảng** thay vì hằng số toàn cục
  (`omega_tia_sr` không nằm trên đường `raycast.py`, nhưng script đo dùng nó)

`spray/plume_transform.py` nhận `beam_table` qua ctor, mặc định
`load_beam_table()` để không đổi hành vi cũ.

**Bảng SSPP giữ nguyên cho SSPP** — nó đúng ở đó (bao 97 % điểm thật) và
`tests/test_beam_model.py` khoá 30 ring.

## 7. Cách tái lập

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= \
    /opt/anaconda3/bin/python scripts/measure_hdl32e_vs_sspp_beams.py
```

Bảng ở §4 là output của lệnh trên.

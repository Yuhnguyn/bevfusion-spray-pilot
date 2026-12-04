# Generator vs spray thật @ cửa sổ cal 18–38 m — Crafter, 9 tốc độ (rate mới ADR-0008)

Ngày: 2026-12-03 · Cửa sổ: car centre 18–38 m · itr_after_water = 1 (khớp wfh = 1,0 mm vế sinh) · Δ = 1,0 m · hộp 20 m sau đuôi, rộng 3,4 m, cao (0,15; 1,5] m · cùng toán tử hai vế (DBSCAN góc 0,7°/minPts 3).

> ⚠️ **Bảng dưới đây (2026-12-03) đã lỗi thời.** Cột "cụm/frame sinh" đo bằng
> DBSCAN chạy **lần hai** trên detections của generator (sai — xem §9) và trên
> plume non (không pre-roll). Số đúng ở **§8**.

| km/h |       cụm/frame thật |       cụm/frame sinh |       det/frame thật |       det/frame sinh | tỉ lệ cpf sinh/thật | frame thật (bag) |
| ---: | -------------------: | -------------------: | -------------------: | -------------------: | ------------------: | ---------------: |
|   50 |  10.22 [5.75; 14.47] |    3.12 [2.78; 3.56] | 260.7 [213.9; 307.2] |    54.6 [42.0; 81.9] |               0.31× |           46 (3) |
|   60 | 23.79 [21.15; 25.62] |    4.77 [3.26; 7.53] | 352.2 [329.7; 371.6] |    66.2 [48.4; 97.7] |               0.20× |           38 (3) |
|   70 | 30.57 [21.67; 36.89] |    6.10 [3.21; 9.50] | 443.2 [348.8; 497.6] |  100.1 [66.5; 147.3] |               0.20× |           28 (3) |
|   80 | 37.59 [37.00; 38.43] |   7.73 [4.64; 10.65] | 458.5 [441.7; 472.0] |  119.4 [56.2; 196.3] |               0.21× |           22 (3) |
|   90 | 36.04 [26.75; 42.14] |   8.88 [6.60; 10.88] | 462.2 [369.2; 537.9] |  160.8 [79.5; 221.9] |               0.25× |           23 (3) |
|  100 | 37.23 [33.67; 40.70] |  11.38 [7.21; 16.08] | 590.9 [460.5; 658.1] | 186.8 [133.9; 231.7] |               0.31× |           22 (3) |
|  110 | 43.00 [33.80; 55.62] |  11.62 [8.84; 13.72] | 630.6 [499.4; 772.0] | 197.0 [124.8; 293.6] |               0.27× |           19 (3) |
|  120 | 20.86 [10.75; 25.40] | 12.82 [11.07; 15.70] | 371.4 [219.8; 474.2] | 230.2 [195.9; 290.4] |               0.61× |           14 (3) |
|  130 | 30.38 [23.75; 37.00] | 13.88 [10.84; 18.61] | 477.9 [337.0; 598.2] | 247.6 [154.5; 358.0] |               0.46× |           13 (3) |

## Caveat

1. **Mẫu mỏng**: cửa sổ 18–38 m chỉ có 13–46 frame thật/tốc độ (3 bag receding itr=1/tốc độ); sinh 8 seed/frame ⇒ CI95 rộng.
2. **Độ phân giải góc**: DBSCAN 0,7° ở cự ly xa + mật độ điểm giảm theo r² ⇒ cụm dễ gộp/rớt minPts — ảnh hưởng **cả hai vế như nhau** (cùng toán tử).
3. **Kịch bản**: thật = ego đỗ, xe chạy qua (plume nhìn từ sau/bên); sinh = static QĐ14 tương đương hình học (ego đứng yên, xe rời xa).

## Tái lập

```bash
# vế thật (~13 phút):
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
  scripts/roadspray_static_plume_box.py --zip <Crafter_static.zip> \
  --xlsx <meta_data_measurement.xlsx> --meta <meta_data_dataset.json> \
  --out .scratch/roadspray-cal/tmp/plume_crafter_v7_50m.jsonl
# vế sinh:
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
  scripts/measure_gen_50m.py --window 18,38 \
  --out .scratch/roadspray-cal/tmp/gen_18_38.json
# aggregate + chart:
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
  scripts/plot_gen_vs_real_50m.py --window 18,38 \
  --gen .scratch/roadspray-cal/tmp/gen_18_38.json --out-md docs/measurements/gen-vs-real-18-38.md --out-png docs/measurements/gen-vs-real-18-38.png
```

---

# Vì sao cpf sinh vẫn thấp dù rate đã sửa — chuỗi tổn thất đo được (2026-12-03)

Câu hỏi: ngân sách cụm đã khép vòng (`rate × K_box = bảng`) nhưng cpf sinh vẫn
chỉ 0,20–0,61× thật — cụm mất ở tầng nào? Đo trực tiếp một frame bão hoà
@100 km/h (car 50 m, seed 0, cùng pipeline đo):

| Tầng                     |      Số đo | Ghi chú                                                       |
| ------------------------ | ---------: | ------------------------------------------------------------- |
| Quả cầu sống (state)     |     **68** | đúng ngân sách `rate × K_full` = 72 ✓ — tầng sinh KHÔNG thiếu |
| Tia chạm cầu             |        554 | 54.750 tia VLP-32C; cầu bán kính ~0,3 m @50 m chặn ~6 tia/cầu |
| Qua `P_det` → detections | **91–116** | `P_det ≈ 0,16` — chỉ ~16 % điểm chạm được giữ                 |
| Điểm mỗi cầu             |   **~1,3** | ✗ **dưới `minPts = 3`** của DBSCAN                            |
| Cụm DBSCAN đếm được      |       11,4 | chỉ những cầu đậm/giáp nhau sống sót qua ngưỡng               |

Đối chiếu vế thật: **590,9 det/frame ÷ 37,23 cụm = 15,9 det/cụm** — khớp paper
(14,3). Nghĩa là spray thật đậm ~10× ở tầng điểm; vế sinh thì 2/3 số cầu
**vô hình với detector** (không đủ 3 điểm ⇒ DBSCAN xếp vào noise).

## Kết luận

- **Generator KHÔNG sinh thiếu cụm** — sửa rate (ADR-0008) đã đúng; bấm
  `spawn_scale` tiếp sẽ vô ích: cầu thêm cũng chỉ ~1,3 det/cầu, vẫn dưới
  minPts.
- **Lever tiếp theo là tầng raycast**: nâng `P_det0` (~0,16 → ~0,5) hoặc bán
  kính cầu — đưa det/cụm về ~4–5, khi đó cpf sinh sẽ tiến về thật. Căn cứ đo
  P_det hiện tại: `docs/measurements/pdet-vs-range.md` (mức hiện tại được
  hiệu chỉnh theo tiêu chí khác, không phải theo det/cụm).

---

# 8. CẬP NHẬT 2026-12-04 — bảng cal lọc itr=1, ghim wfh, hai lỗi thể tích

Ba phát hiện làm bảng §1 không còn dùng được. **Không phải lỗi generator**; hai
lỗi ở phép đo, một ở nguồn bảng.

## 8.1 Bảng cũ trộn mức ẩm

`plume_crafter_v5.jsonl` **không lọc `itr_after_water`**: mỗi tốc độ trộn gần đều
itr 1/3/5 (ví dụ @100: 22 frame itr=1, 18 itr=3, 18 itr=5). Nhưng generator neo
`rate` tại `wfh = 1,0 mm` (`WFH_REF_MM`), tương ứng **itr = 1**. Hai bên không
cùng điều kiện ẩm.

Số đo lại, chỉ frame `itr_after_water == 1`, Δ=1,0, hộp 18–38 m (81 bag
`Crafter_static`):

| km/h | bảng cũ (trộn itr) | **itr=1** | CI95 (frame)   |      lệch | frame (bag) |
| ---: | -----------------: | --------: | -------------- | --------: | ----------: |
|   50 |               9,04 | **10,22** | [8,70; 11,87]  |     +13 % |      46 (3) |
|   60 |              14,40 | **23,79** | [21,68; 25,82] | **+65 %** |      38 (3) |
|   70 |              19,77 | **30,57** | [26,61; 34,57] | **+55 %** |      28 (3) |
|   80 |              25,13 | **37,59** | [32,77; 42,45] | **+50 %** |      22 (3) |
|   90 |              30,50 | **36,04** | [30,39; 41,96] |     +18 % |      23 (3) |
|  100 |              35,86 | **37,23** | [32,91; 41,14] |      +4 % |      22 (3) |
|  110 |              34,93 | **43,00** | [35,63; 50,26] |     +23 % |      19 (3) |
|  120 |              34,01 | **20,86** | [15,57; 26,14] |     −39 % |      14 (3) |
|  130 |              33,08 | **30,38** | [25,07; 35,62] |      −8 % |      13 (3) |

Bảng mới đã vào `spray/plume.py` theo **ADR-0009** (golf giữ nguyên — chưa đo lại).

## 8.2 Phép đo generator không ghim wfh

`inject_plume_stateful` mặc định `sample_water_film=True`; nếu caller không
truyền `water_film_mm`, nó tự bốc wfh theo scene (log `PLUME_WFH sampled=1.2`).
Các lần đo 2026-12-03 vì vậy chạy ở wfh ngẫu nhiên, không phải 1,0 mm.

Ghim `sample_water_film=False, water_film_mm=1.0`:

| 70 km/h                | target `rate×K_box` | sampled (lỗi) | ghim 1,0 |
| ---------------------- | ------------------: | ------------: | -------: |
| cụm trong hộp (1 seed) |                30,6 |          26,5 | **29,9** |

Đây cũng là lỗi mà `viz_gen.py` đã tránh bằng cách truyền cờ tường minh.

## 8.3 Hộp đo cắt chiều cao, hụt ~10 %

Hộp cal cao `0,15–1,5 m`, khối sinh cụm cao tới ~2,4 m. Đếm cùng seed, cùng
wfh=1,0:

| km/h | target | đếm z ∈ (0,15; 1,5] | đếm full z |
| ---: | -----: | ------------------: | ---------: |
|   70 |   30,6 |                27,5 |   **28,3** |
|  100 |   37,2 |                33,4 |   **35,9** |
|  130 |   30,4 |                27,8 |   **30,8** |

⇒ `rate` hiệu chuẩn cho _toàn bộ_ cụm sinh, nhưng bảng thật chỉ đếm cụm nằm
trong hộp 1,5 m ⇒ hụt hệ thống. Ngoài ra `K_box` tính slab cuối là đầy
(`n = ⌊20/d_step⌋`) ⇒ thừa ~5–7 %.

## 8.4 Nghiệm thu generator (16 seed, pre-roll `v·T + 20 m`)

Điều kiện: static, `select_alive()`, `load_beam_table()` (30 ring),
`max_distance = 50 m`, **wfh ghim 1,0**, Δ=1,0.

| km/h | sinh [CI]         |    tỉ | thật itr=1 [CI]     | trong CI? |
| ---: | ----------------- | ----: | ------------------- | --------- |
|   50 | 8,7 [8,2; 9,4]    | 0,85× | 10,2 [8,70; 11,87]  | ✗         |
|   60 | 20,0 [19,2; 20,7] | 0,84× | 23,8 [21,68; 25,82] | ✗         |
|   70 | 27,2 [24,5; 28,6] | 0,89× | 30,6 [26,61; 34,57] | ✓         |
|   80 | 32,2 [31,7; 33,2] | 0,86× | 37,6 [32,77; 42,45] | ✗         |
|   90 | 31,4 [29,4; 32,4] | 0,87× | 36,0 [30,39; 41,96] | ✓         |
|  100 | 33,7 [32,0; 34,5] | 0,90× | 37,2 [32,91; 41,14] | ✓         |
|  110 | 40,8 [39,2; 43,3] | 0,95× | 43,0 [35,63; 50,26] | ✓         |
|  120 | 21,1 [19,7; 22,8] | 1,01× | 20,9 [15,57; 26,14] | ✓         |
|  130 | 27,3 [26,2; 28,8] | 0,90× | 30,4 [25,07; 35,62] | ✓         |

6/9 đạt; ba mốc trượt đều ở ~0,85× ⇒ đúng hệ số thể tích của §8.3, không phải
ngẫu nhiên. **Chưa đạt tiêu chí ADR-0009.**

`det` trong hộp giờ ổn định hơn hẳn (CI 51–60 @50 · 270–372 @130) sau khi ghim
wfh + pre-roll + `select_alive`; nhưng vẫn là đại lượng tranh chấp tia, chỉ báo
median + CI, không so trực tiếp với "điểm thật" trừ khi cùng hộp.

## 8.5 Cấu trúc mẫu — không thể tăng bag itr=1

Metadata liệt kê **5 bag** mỗi (tốc độ, itr) nhưng `Crafter_static.zip` chỉ có
**3**. Hai bag "thừa" là ngày 2021-09-08, đo ở khoảng cách **cố định 20/30 m**,
không có trong zip (release khác). Zip: 3 bag × 6 itr = 18 bag/tốc độ; phép đo
dùng 9 (itr 1/3/5).

⇒ Với wfh = 1,0 mm chỉ có **3 bag/tốc độ**; không thể tăng mẫu mà giữ đúng
điều kiện ẩm.

## 8.6 Cú tụt 120 km/h là thật trong bộ dữ liệu này

| km/h | cpf từng bag           | mean | bootstrap 95 % (theo bag) |
| ---: | ---------------------- | ---: | ------------------------- |
|  110 | 33,8 · 33,8 · 55,6     | 41,1 | [33,8; 55,6]              |
|  120 | **10,8 · 24,4 · 25,4** | 20,2 | **[10,8; 25,4]**          |
|  130 | 37,0 · 23,8 · 30,4     | 30,4 | [23,8; 37,0]              |

Cả 3 bag ở 120 đều thấp; CI không chồng 110. Dip còn tái lập ở bảng trộn itr
(29,8 vs 40,5 @110) ⇒ **không nội suy** — nội suy sẽ xoá hiệu ứng có thật.
Hệ quả: `rate` @120 kém chắc (±20 %), phải ghi CI khi trích dẫn.

## 8.7 Việc còn lại trước khi bảng đạt

1. **Thể tích**: hoặc đo lại vế thật với hộp cao bằng khối sinh (0,15–2,4 m),
   hoặc nhân `rate` thêm `1/f_z(v)` (f_z đo được 0,90–0,97). Chọn xong mới
   nghiệm thu lại.
2. **Golf**: bảng vẫn trộn itr ⇒ cùng loại lỗi; cần đo itr=1 riêng.
3. **120/130**: mẫu 3 bag; nếu cần chắc hơn thì đo thêm itr 2/4/6 như kiểm tra
   độ bền (không dùng để hiệu chuẩn).
4. **Production**: bảng đổi ⇒ `build_plume_cache.py` phải chạy lại trước khi
   train; cache cũ mang mật độ của bảng trộn itr.

## 8.8 Script

- Đo generator: `.scratch/tmp/remeasure_9speed_static.py` (16 seed, pre-roll,
  wfh ghim) → `.scratch/tmp/remeasure_9speed_static.json`.
- Vế thật itr=1: `.scratch/roadspray-cal/tmp/plume_crafter_v5.jsonl` lọc
  `itr_after_water == 1`, Δ=1,0.

---

## 8.9 Nghiệm thu bảng 26–30 m + mô hình bão hoà (ADR-0009, 2026-12-04)

Cửa sổ nghiệm thu: **`26 ≤ car_range < 30` m**, 16 seed, `wfh` ghim 1,0,
pre-roll `v·T + 20 m`, `select_alive()`, raycast `max_distance = 50 m`,
hộp 20 m × 3,4 m × 0,15–1,5 m.

### 8.9.1 Bảng fit (trước sửa low-speed)

| km/h | median sinh [CI seed] | target `rate×K_box` | CI bag       |       tỉ | đạt? |
| ---: | --------------------- | ------------------: | ------------ | -------: | ---- |
|   50 | 10,0 [8,3; 11,3]      |                11,1 | [6,7; 14,3]  |     0,90 | ✓    |
|   60 | 23,8 [21,0; 25,0]     |                28,9 | [24,8; 33,0] | **0,82** | ✗    |
|   70 | 32,2 [28,0; 36,0]     |                38,1 | [33,9; 41,7] | **0,85** | ✗    |
|   80 | 37,5 [37,0; 39,5]     |                42,9 | [39,5; 45,5] | **0,87** | ✗    |
|   90 | 41,5 [40,5; 45,0]     |                45,3 | [41,8; 47,4] | **0,92** | ✗    |
|  100 | 44,2 [41,5; 46,0]     |                46,6 | [42,3; 48,7] |     0,95 | ✓    |
|  110 | 47,8 [46,0; 49,5]     |                47,3 | [42,5; 49,9] |     1,01 | ✓    |
|  120 | 50,0 [46,0; 54,5]     |    47,6 `[MÔ HÌNH]` | [42,7; 51,0] |     1,05 | ✓    |
|  130 | 48,5 [47,0; 50,0]     |    47,8 `[MÔ HÌNH]` | [42,8; 51,7] |     1,01 | ✓    |

**5/9 đạt với bảng fit.** Bốn mốc trượt (60/70/80/90) thấp 8–18 %, cùng dấu với
hệ số thể tích §8.3 (`f_z` 0,90–0,97 + `K_box` slab cuối thừa 5–7 %) — **không
phải lỗi bảng**. Không refit (ADR-0009).

### 8.9.2 Bảng hiện tại (sau sửa low-speed)

50/60 **không còn dùng fit**; lấy từ paper Fig. 4 (rate sinh mỗi scan 0 / 3,0
→ `N` 0 / 12,9). 70–110 giữ fit; 120/130 giữ `[MÔ HÌNH]`.

| km/h | N hiện tại |     rate | nguồn            |
| ---: | ---------: | -------: | ---------------- |
|   50 |      **0** |    **0** | `[PAPER]` Fig. 4 |
|   60 |  **12,90** | **3,00** | `[PAPER]` Fig. 4 |
|   70 |      38,12 |     6,97 | `[ĐO]`           |
|   80 |      42,88 |     7,06 | `[ĐO]`           |
|   90 |      45,34 |     7,27 | `[ĐO]`           |
|  100 |      46,62 |     7,66 | `[ĐO]`           |
|  110 |      47,27 |     8,28 | `[ĐO]`           |
|  120 |      47,61 |     9,22 | `[MÔ HÌNH]`      |
|  130 |      47,79 |     9,11 | `[MÔ HÌNH]`      |

Radius cap: **1,937 m** (p99, QĐ15) — cắt đuôi 2–3,4 m không có trong dữ liệu
thật (max 1,787 m).

- Nghiệm thu **50/60 theo bảng fit không còn hiệu lực** (đích khác đại lượng);
  nghiệm thu 70–130 giữ kết quả §8.9.1.
- @120/@130 là kiểm tra **tự nhất quán**, không phải kiểm chứng độc lập.
- Muốn đạt đủ 70–130 phải xử lý thể tích trước (§8.7 mục 1).
- Script nghiệm thu: `CAL_LO, CAL_HI = 26.0, 30.0`; kết quả
  `.scratch/tmp/remeasure_9speed_static.json`.
- Tái lập bảng: `scripts/derive_cal_table_26_30.py` (in bảng đo, fit, bootstrap,
  LOO và bảng chốt).

### 8.9.3 Visualize 20 m / 30 m

Clip `viz_gen.py` (production path, wfh ghim) — dùng để kiểm tra hình dạng, không
phải nghiệm thu số:

| clip    | scene |  wfh | gen/frame | cụm sống |
| ------- | ----- | ---: | --------: | -------: |
| 60 @20  | 0012  |  1,0 |      64,3 |     15,1 |
| 60 @30  | 0018  |  1,0 |      29,4 |     15,1 |
| 120 @20 | 0088  |  1,0 |    1517,1 |    117,5 |
| 120 @30 | 0090  |  1,0 |    1039,8 |    128,8 |
| 130 @20 | 0098  | 0,75 |    1201,7 |    101,2 |
| 130 @30 | 0104  | 0,75 |     993,6 |    106,1 |

Ở 60 km/h dùng rate 3,0 (Fig. 4) cho plume thưa, khớp cảm nhận thị giác; 130 wfh
0,75 cho trail ngắn hơn wfh 1,0 (`T` = 1,4 s thay vì 1,8 s).

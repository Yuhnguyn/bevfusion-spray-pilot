# Plan: generator plume **không trạng thái** (nhánh `nuscenes-stateless`)

Ngày 2026-12-03 · nhánh `nuscenes-stateless` (tách từ `nuscenes-train` @ `6963fe6`)
Trạng thái: **chờ duyệt — chưa viết code**
Thay thế bản nháp trước của chính file này: bản đó lấy đích từ `*_static`, sai cảnh.

---

## 1. Vì sao bỏ trạng thái

Detection **không** dùng thời gian. Một frame LiDAR là input độc lập:
`forward()` không có `Δt`, không có vận tốc, không có ego motion. Vậy mà
generator hiện tại phải có `PlumeState` — cụm sinh ra, `advance()` mỗi 0,1 s,
tan dần theo `exp(−age/T)`.

Cái giá của trạng thái — đo được, không phải giả định:

| Hệ quả | Bằng chứng |
|---|---|
| Không song song hoá được | `build_plume_cache.py` buộc một vòng lặp tuần tự, sort `timestamp` trong từng scene |
| Dataloader nhiều worker làm hụt mật độ **~40×** mà **không báo lỗi** | mỗi worker một `PlumeState` riêng |
| Đổi tham số ⇒ rebuild toàn bộ cache | cache keyed theo token |
| **Đã hỏng thật** | cache hiện có 17,61 điểm/frame; đích §3 là 53–1362 tuỳ tốc độ |

Ba dòng đầu là thiết kế. Dòng cuối là lý do phải làm lại.

---

## 2. Điều quan trọng nhất: `*_static` và `*_dynamic` là **hai cảnh khác nhau**

Đọc `data/roadspray/meta_data_measurement.xlsx`, 549 bag:

```
ego_velocity = 0    → 333 bag   (*_static)
ego_velocity ≠ 0    → 216 bag   (*_dynamic)
```

**`*_static`** — xe ego **đứng yên**, xe dẫn lái ngang qua:
```
distance_to_object : không có giá trị
object_direction   : −1 ra xa 167 bag  |  +1 lại gần 166 bag
```
(cột `object_direction` ở chiến dịch `static` **đúng là hướng**; chỉ ở
`dynamic` nó mới bị alias sang mức nước — xem §3.4)

**`*_dynamic`** — cả hai **cùng chạy**, xe dẫn bám đuôi:
```
distance_to_object : chỉ 20,0 m hoặc 30,0 m
object_velocity == ego_velocity   (50/50, 60/60, … 130/130)
object_direction   : BẰNG itr_after_water parity, không phải hướng (xem §3.4)
```

Cảnh train là **`*_dynamic`**. Mọi đích calibration phải đo trên `dynamic`.

Bản nháp trước của plan này lấy `roadspray-static-depth-targets.json` — đo trên
`*_static` — nên đích sai. Đã bỏ.

---

## 3. Đích đo được trên `*_dynamic` (nhãn tay)

Nguồn: `scripts/measure_dynamic_spray_depth.py --json
docs/measurements/roadspray-dynamic-depth-targets.json`, chạy trên 12 scene
`Crafter_dynamic` mỗi tốc độ (108 scene). Lớp 1 = xe dẫn (nhãn tay), lớp 2 =
spray (nhãn tay). Độ sâu = `x_đuôi_xe_dẫn − x_spray`, hệ ego, trục x hướng tới.

### 3.1 Định nghĩa "frame hoạt động" — bắt buộc, không phải tuỳ chọn

Mỗi scene được bơm **một lượng nước gần như cố định**, nhưng bag tốc độ cao
chạy lâu hơn. Tổng spray trên cả 12 scene của mỗi tốc độ:

```
100 km/h   727746 điểm        110   631512
120        720032             130   726193
```

Phẳng trong ±13 % (bình quân 52626–60646 điểm/scene). Nhưng số frame thì không
phẳng:

```
100 km/h   742 frame (62/scene)     120   1186 (99/scene)
110       1425 (119/scene)          130   1093 (91/scene)
```

120/130 có thêm 40–50 frame cuối **đã hết nước**. Đếm trung bình toàn scene thì
mẫu số phình ra: 727746 ÷ 742 = 981 điểm/frame ở 100 km/h, nhưng
720032 ÷ 1186 = 607 ở 120 km/h — đúng 0,62×, tức cái "tụt 31 %" trong bản đo
cũ chỉ là hệ số 1,60 của phép chia.

Nên mọi con số dưới đây tính trên **frame hoạt động**:
`n_spray(frame) > 0,10 × max(n_spray trong scene)`.

Ngưỡng 0,10 không quyết định kết luận: ở mọi mốc 0,05 / 0,10 / 0,20 / 0,30,
120/130 đều **cao hơn** 100. Chỉ hệ số thay đổi.

### 3.2 Bảng đích

```
km/h  scene  frame  h.động  spray/fr  nước/scene  đuôi xe  p50 sâu  p90 sâu  mass≤20
  50     12   1009     998      53,5        5206      24,5     24,7     36,8    28,2 %
  60     12    880     705     148,7        9198      23,8     29,5     36,5     9,3 %
  70     12    830     582     371,1       18613      23,9     29,3     39,3     3,9 %
  80     12    985     653     692,4       39154      24,5     23,4     37,5    42,3 %
  90     12    780     674     830,5       47671      24,2     24,8     38,3    33,4 %
 100     12    742     550    1290,4       60646      23,8     25,0     37,1    33,7 %
 110     12   1425     468    1292,5       52626      24,2     26,1     38,3    29,4 %
 120     12   1186     546    1143,7       60003      24,3     26,1     38,4    29,5 %
 130     12   1093     467    1362,2       60516      23,7     26,9     38,0    26,1 %
```

`spray/fr` = tổng spray trên frame hoạt động ÷ số frame hoạt động. `nước/scene` =
tổng spray ÷ số scene, **giữ để test bảo toàn** (S4), không phải để chọn `N_v`.

### 3.3 Bốn điều đọc ra

1. **Xe dẫn luôn ở ~24 m** bất kể tốc độ — đúng thiết kế thí nghiệm
   (`distance_to_object` 20 hoặc 30 m, cộng chiều dài thân xe).
2. **`spray/frame` tăng theo tốc độ rồi bão hoà 1144–1362 từ 100 km/h.**
   Không tụt ở 120/130 — con số tụt trong bản đo cũ là artifact của phép chia
   cho frame chết (mục 3.1).
3. **p50 độ sâu 23–30 m, p90 37–39 m ở mọi tốc độ.** Vệt **không dài ra** theo
   tốc độ như trực giác; nó dồn vào một dải hẹp quanh xe dẫn. (p50 đỉnh ở 60–70
   km/h với 29,3–29,5 m, rồi giảm về 23–27 m từ 80 km/h.)
4. **`mass≤20 m` dao động 4–42 %** không theo quy luật tốc độ — nhiễu giữa các
   lần lấy nước (cột `itr_after_water`). Trần chính xác của tiêu chí này chỉ
   ~±15 %. Đừng đặt ngưỡng ±5 %.

Điểm 2 và 4 là lý do **không thể dùng một profile chung** cho mọi tốc độ.

### 3.4 `object_direction` KHÔNG phải hướng — nó trùng khít mức nước

Cột `object_direction` trong metadata của dataset này là **alias của
`itr_after_water`**, không phải hướng xe dẫn:

```
    dir = +1  <=>  itr_after_water lẻ  (1, 3, 5)
    dir = −1  <=>  itr_after_water chẵn (2, 4, 6)
```

Đúng từng scene, không có ngoại lệ: Crafter 108/108, Golf 99/99
(`scripts/check_direction_semantics.py`). Cột `distance_to_object` thì **độc
lập** — mỗi tốc độ có 27 scene × 20 m và 27 × 30 m chia đều cho cả hai giá trị
`direction`.

Hệ quả: chênh lệch 1,48× giữa `dir=+1` và `dir=−1` **là hiệu ứng mức nước**,
không phải hướng. Đọc thẳng theo `itr_after_water` thì thấy rõ — spray/frame
giảm đơn điệu khi nước cạn dần:

```
km/h    itr1   itr2   itr3   itr4   itr5   itr6
  70     703    495    330    299    236    181
 100    1978   1453   1742    844   1034    664
 130    1924   1386   1518   1062   1446    903
```

`itr1` (vừa lấy nước) → `itr6` (cạn) giảm 1,7–4,0×, trung vị 3,0×. Bảng 3.2 trộn đều 6 mức
nước ở mỗi tốc độ (do mỗi tốc độ có đủ 6 `itr` × 2 cự ly), nên **trung bình đã
đại diện cho cả chu kỳ nước** — đúng thứ cần cho training, vì nuScenes không có
khái niệm "vừa lấy nước".

Bản nháp trước của mục này viết "+1 = lại gần, cho nhiều spray hơn" — **sai**.
Tôi suy ra chiều từ chênh lệch nước, không kiểm nguồn. Không được dùng
`object_direction` làm gì trong generator: nó không mang thông tin hướng.

Muốn so sánh chéo tốc độ thì phải giữ `itr_after_water` cố định. Nhưng vì mỗi
tốc độ đều có đủ 6 mức, trung bình theo tốc độ đã cân bằng; không cần tách.

Hai cảnh báo về mẫu ở 110 km/h: có 1 scene **0 điểm spray** (bị loại khỏi
`itr6`, nên ô đó chỉ còn 1 scene) và 1 scene `0082_2021-09-08-17-25-45_0` chỉ
**4 điểm/frame** (nước đã cạn). CI95 của 110 là [876, 1672], rộng nhất 9 tốc độ.

---

## 4. Cách làm

Ý chính: **vệt không cần lịch sử, chỉ cần phân bố độ sâu đúng.**

```
stateful:  sinh cụm ở đuôi → advance() N lần → tan dần → tích tụ ở xa
stateless: sinh cụm ở độ sâu  d ~ profile_do(v)
```

Profile độ sâu đo được **chính là** phân bố tích luỹ của vị trí cụm sau khi đã
tính mọi hiệu ứng trôi và tan. Không cần mô phỏng lại — đo thẳng.

### 4.1 ADR-0008 đổi mẫu số của rate — và tạo ra một lỗi đơn vị

`docs/adr/0008-calibration-box-factor.md` (2026-12-03) sửa
`cluster_rate_for_speed`: mẫu số đổi từ `K_full` sang `K_box`, vì bảng
`_CLUSTER_VISIBLE_BY_SPEED` đếm cụm **trong hộp 20 m**, không phải toàn trail.
Rate mới: 5,89 @100 (cũ 2,87), 6,30 @130 (cũ 1,79), 3,56 @50 **không đổi**.

Sửa đó đúng cho đường stateful. Nhưng nó làm lộ một lỗi đơn vị mà plan này phải
chốt trước khi viết S1: **bảng cụm là tồn kho hộp 20 m, còn plan §3 sinh cụm
trải 0–60 m.**

```
km/h   cụm/hộp20m   mass≤20   cụm/hộp ÷ mass≤20   alive full trail
  50            9     28,2 %                    32                 9
  80           25     42,3 %                    59                35
 100           36     33,7 %                   107                74
 130           33     26,1 %                   126               117
```

Cột 4 *không* phải `N_v`: nó giả định 1 cụm = 1 điểm, và nó bị `mass≤20` làm
nhiễu nặng — ở 70 km/h `mass≤20` chỉ 3,9 % nên công thức cho 513 cụm, gấp 4× ở
130. Đó là artifact của mẫu nhỏ (12 scene/tốc độ, 6 mức nước) chứ không phải vật
lý. `scripts/check_cluster_unit_bridge.py` in đủ 9 tốc độ để thấy chỗ vô lý.

Bốn hệ quả cụ thể cho S1/S2:

1. **`N_v` phải tính từ điểm, không từ bảng cụm.** `N_v = spray/fr ÷ điểm/cụm`,
   với `điểm/cụm` đo trên raycast. Bảng cụm chỉ dùng để **kiểm chéo**: sau
   raycast, đếm cụm trong hộp 20 m phải ra 9…36 — nếu không, profile hoặc raycast
   sai.
2. **Không dùng `visible_cluster_count_for_speed` để chọn `N_v`.** Hàm đó trả
   tồn kho hộp 20 m. Dùng nó ở đây chính là lỗi lệch thước mà ADR-0008 vừa sửa,
   chỉ đổi chiều: nạp 9…36 làm `N_v` thì `spray/fr` ra **2,4–16,8 %** đích.
3. **`alive` toàn trail > bảng ở tốc độ cao** (2,0× @100, 3,5× @130) là đúng
   vật lý — trail thật 33–65 m, bảng chỉ đếm 20 m đầu. Plan này không dùng đại
   lượng đó; ghi lại để không ai "sửa" profile cho khớp `alive`.
4. **`mass≤20` là chỉ số nhiễu nhất trong cả bảng** (3,9–42,3 %). Đừng suy bất kỳ
   đại lượng nào từ nó; chỉ dùng làm tiêu chí nghiệm thu với ngưỡng ±15 %.

### 4.2 Bốn bước cho mỗi frame

```
1. số cụm   n ~ Poisson(N_v)            N_v = spray/fr ÷ điểm/cụm (§4.1)
2. độ sâu   d ~ Categorical(profile_v)  bốc 1 bin 2 m, rồi d = bin_left + U(0,2)
3. vị trí   x = x_đuôi_xe_dẫn − d        y ~ N(0, σ_v), σ_v fit từ |y| đo được
4. raycast  raycast_frame(...)          GIỮ NGUYÊN, không sửa một dòng
```

`N_v` và `profile_v` lấy từ **cột `spray/fr` và `profile_share` của bảng §3.2**,
tức đã tính trên frame hoạt động. Dùng `nước/scene` để chọn `N_v` là lặp lại
đúng lỗi đo cũ: nó chia cho frame chết.

Bước 4 quan trọng: chỉ thay **cách sinh cụm**, không thay cách chiếu tia. Mọi
hiệu chỉnh `p_det`, beam table, `mean_attenuation_per_m` giữ nguyên giá trị đã
calibrate. Sửa cả raycast thì không còn biết công lao thuộc về đâu.

Raycast là **cùng một hàm** cho cả hai đường. Nếu nó sinh ít điểm hơn kỳ vọng
thì phải sửa `N_v`, không sửa raycast.


### `road_z` phải là tham số per-frame

Stateless **bắt buộc** nhận `road_z_m` của từng frame (trung vị đáy box của chính
frame đó), không phải hằng số. Khác biệt cấu trúc so với `build_plume_cache.py`,
nơi `--road-z-m` là một hằng cho cả lần chạy.

Số đo (`scripts/measure_nuscenes_road_z.py`, `nuscenes_prepared/
nuscenes_dbinfos_train.pkl`, 14 024 box trên 156 frame nuScenes-mini có GT):

```
trung vị đáy box mỗi frame
  p1  −3,035    p5  −2,186    p50  −1,760    p95  −1,040    p99  −0,190
```

Hằng số đang dùng là `−1,84`, nằm ở **p36** của phân bố; **64,1 % frame**
(100/156) có mặt đường **cao hơn** hằng số. Sai dải p1→p95 là **2,0 m** — lớn
hơn chiều cao plume (≤1,5 m), nên một hằng số làm plume lơ lửng ở frame này và
chìm ở frame khác.

Giới hạn: chỉ 156/323 frame mini có box GT, nên đây là mẫu con, không phải toàn
bộ keyframe. Đo lại trên full `v1.0-trainval` trước khi train thật.


---

## 5. Việc phải làm

| # | Việc | File | Nghiệm thu | GPU? |
|---|---|---|---|---|
| S1 | `StatelessPlumeConfig` + loader đọc bảng §3 | `spray/plume_stateless.py` | sai khoá ⇒ lỗi rõ, không fallback im lặng; nạp từ `docs/measurements/roadspray-dynamic-depth-targets.json`, kiểm `n_scene`, `bin_m`, `active_frac` khớp | không |
| S2 | `inject_plume_stateless(points, boxes, *, seed, token, config, road_z_m)` | cùng file | trả `(N,5)`; `M=0` khi không có xe dẫn | không |
| S3 | Test phân bố độ sâu khớp profile ±10 %/bin | `tests/test_plume_stateless.py` | 8 seed, CI95 ≤ 25 % | không |
| S4 | Test 4 tiêu chí §3.2 ở 9 tốc độ | cùng file | `spray/fr`, `p50`, `p90`, `mass≤20` khớp đồng thời; **thêm** bảo toàn: tổng điểm/frame × số frame ≈ `nước/scene` ±15 % | không |
| S4b | Kiểm chéo đơn vị cụm với ADR-0008 | cùng file | đếm cụm trong hộp 20 m sau raycast ⇒ 9/14/20/25/31/36/35/34/33 (Crafter, ±20 %). Lệch ⇒ profile hoặc `N_v` sai đơn vị (§4.1) | không |
| S5 | `PlumeStatelessTransform` cho mmdet3d | `spray/plume_stateless_transform.py` | không đọc cache; `shuffle=True` vô hại | không |
| S6 | Kernel train dùng transform mới, bỏ cache | `kaggle/train_nuscenes/main.py` | smoke 40 bước không nan; `plume_points` 53–1362 theo tốc độ | **có** |
| S7 | `docs/measurements/plume-stateless-density.md` | mới | mỗi số kèm script sinh ra nó; có cột `điểm/cụm` |

S1–S5 chạy trên máy. Chỉ S6 cần Kaggle.

S4b là **cổng đơn vị**: nó bắt đúng loại lỗi mà ADR-0008 vừa sửa, nhưng ở chiều
ngược. Nếu `N_v` được nạp từ bảng cụm (9…36) thay vì suy từ `spray/fr`,
`spray/fr` sẽ ra chỉ **2,4–16,8 %** đích (thấp nhất ở 120–130, cao nhất ở 50), và
S4b bắt được ngay. Không có S4b thì lỗi này im lặng, đúng kiểu bug mà §1 đang cố
loại bỏ.

Nghiệm thu S4 phải kiểm **cả bốn** tiêu chí cùng lúc, không phải từng cái riêng.
Lý do: profile và `N_v` có thể khớp từng cái nhưng sai tương quan — ví dụ nhân
đôi `N_v` rồi thu hẹp profile thì `spray/fr` vẫn khớp nhưng `p90` lệch.

Ngưỡng S4 theo từng tiêu chí (không dùng một ngưỡng chung):

```
spray/fr      ±20 %   — CI95 giữa scene đã rộng 30–40 %
p50 độ sâu    ±2 m
p90 độ sâu    ±3 m
mass≤20       ±15 %  — nhiễu giữa lần lấy nước, xem §3.3 điểm 4
tổng nước     ±15 %  — bảo toàn
```

---

## 6. Không làm

- **Không sửa `raycast_frame`** — đã calibrate, sửa là mở lại toàn bộ Gate B.
- **Không sửa `PlumeConfig`** — đường stateful vẫn còn cho nhánh `sspp`.
- **Không xoá `plume_state.py`** — dùng làm tham chiếu đối chiếu phân bố.
- **Không dùng `*_static`** để lấy đích — cảnh khác (ego đỗ).
- **Không commit** artifact: cache `.npz`, checkpoint `.pth`.

---

## 7. Rủi ro

1. **Profile là marginal, không phải joint.** Hai cụm cùng frame có thể chồng
   nhau ở chỗ stateful không cho phép. Kiểm bằng `points/cụm` median + max; nếu
   max vượt xa đích thì thêm ràng buộc không chồng lấn.
2. **Bỏ state ⇒ mất nhất quán giữa frame liên tiếp.** Với detection thì không
   sao. Nếu sau này cần tracking thì phải quay lại — ghi vào ADR.
3. **`mass≤20 m` dao động 4–42 %** giữa các lần lấy nước trong cùng một tốc độ.
   Trần chính xác của tiêu chí này chỉ ~±15 %. Đừng đặt ngưỡng ±5 %.
4. **Crafter và Golf khác nhau.** Bảng §3 mới đo Crafter (108 scene). Golf 99
   scene có thể khác (xe nhỏ hơn) — phải đo riêng hoặc ghi rõ giới hạn.
5. **`itr_after_water` (mức nước) chưa được mô hình hoá.** Đây là biến thật sự
   chi phối biên độ: từ `itr1` (vừa lấy nước) đến `itr6` (cạn) giảm 1,7–4,0×
   (§3.4). Bảng 3.2 trộn đều 6 mức nên là trung bình chu kỳ — đúng cho training.
   Nếu sau này muốn tách "mưa to / mưa nhỏ", phải thêm chiều này vào config.
6. **110 km/h có mẫu xấu.** 1 scene 0 điểm spray, 1 scene 4 điểm/frame. CI95 của
   110 là [876, 1672], rộng nhất 9 tốc độ. Nếu S4 trượt ở 110 thì kiểm mẫu
   trước khi sửa generator.
7. **Định nghĩa "frame hoạt động" là lựa chọn, không phải chân lý.** Nó sửa một
   lỗi đo (mẫu số phình), nhưng làm `spray/fr` phụ thuộc ngưỡng `active_frac`.
   Ghi ngưỡng vào JSON và vào S1 để mọi lần chạy dùng cùng một định nghĩa.
8. **`object_direction` trong `dynamic` không dùng được làm filter.** Repo đã có
   ghi chú cũ (`scripts/roadspray_static_plume_box.py:24`, ADR 0006) nói "+1 =
   cùng chiều", nhưng cột này alias với `itr_after_water` trong metadata. Đừng
   thêm lại filter theo hướng cho `dynamic` — nó sẽ loại đúng một nửa số mức nước.
9. **ADR-0008 vừa đổi mẫu số của rate, plan này phải theo.** `K_full → K_box`
   làm rate @100 đi 2,87 → 5,89 và `alive` toàn trail 2,0× bảng hộp 20 m @100,
   3,5× @130. Không đụng đích §3 (đo từ dữ liệu thật), nhưng tạo ra bẫy đơn vị
   ở §4.1: bảng cụm là tồn kho hộp 20 m, plan sinh cụm 0–60 m. S4b là cổng chặn.
10. **ADR-0008 nói rõ "nuScenes stateless đang chạy dở ở worktree khác dùng
    config cũ — cần đánh giá lại khi hợp nhất".** Ở nhánh này generator stateful
    đã mang rate mới; kernel train `nuscenes-train` thì chưa. Hai bên sẽ lệch mật
    độ 2,0× @100 đến khi hợp nhất. Ghi vào S6: kiểm `rate` trước khi chạy smoke.


---

## 8. Câu cần chốt trước khi code

1. **Tốc độ lấy từ đâu?** Detection không có vận tốc input. Stateful random mỗi
   *scene*. Stateless không có scene ⇒ chọn: random **mỗi frame**, hay gắn cố
   định vào metadata ảnh. Ảnh hưởng tính nhất quán của dataset.
2. **Có đo Golf nữa không?** Bảng hiện chỉ có Crafter. Golf 99 scene có thể khác
   — đo thêm hay ghi rõ giới hạn?
3. **Giữ đường stateful song song bao lâu?** Đến khi stateless khớp đích, hay
   chuyển hẳn rồi xoá?
4. **`active_frac` chốt ở 0,10?** Đây là ngưỡng biến "frame hoạt động" từ khái
   niệm thành số. Nó đổi `spray/fr` **1,18–1,80×** giữa 0,05 và 0,30 (nhạy nhất
   ở 120–130, nơi có nhiều frame nửa sống). Đề xuất giữ 0,10 và đóng băng trong
   JSON; đổi ngưỡng sau này phải đo lại toàn bộ.
5. **Mức nước có đưa vào generator?** Hiện bảng trộn đều 6 mức nên mặc định
   "mưa trung bình cả chu kỳ" là đúng cho nuScenes. Chỉ tách nếu muốn mô phỏng
   mưa to / mưa nhỏ riêng.
6. **`object_direction` không dùng.** Đã kiểm: alias của `itr_after_water` trong
   `dynamic` (§3.4). Không đưa vào config, không làm filter.
7. **`K_box` hay `K_full` cho stateless?** Không cái nào — stateless không có
   "tồn kho", nó sinh thẳng theo profile. Hai hệ số đó chỉ dùng để kiểm chéo
   (S4b) và đã được ADR-0008 chốt cho đường stateful. Đừng mang chúng vào S1.

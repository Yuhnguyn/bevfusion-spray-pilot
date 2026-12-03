# Plan: generator plume **không trạng thái** (nhánh `nuscenes-stateless`)

Ngày 2026-12-03 · nhánh `nuscenes-stateless` (tách từ `nuscenes-train` @ `6963fe6`)
Trạng thái: **chờ duyệt — chưa viết code**

## 0. Mục tiêu — đọc trước, nó quyết định mọi thứ phía dưới

**Đích của plan này là một đường ống chạy được từ đầu đến cuối, không phải một
kết quả đẹp.**

Nghĩa là: sinh điểm không trạng thái → đưa vào detector → loss giảm được → chạy
hết một lượt train không lỗi. Nếu đường ống thông, plan thành công, kể cả khi
phân bố chưa khớp dữ liệu thật hoàn hảo.

Điều này đổi cách nghiệm thu. §3 (bảng đo trên dữ liệu thật) là **bối cảnh để
chọn tham số**, không phải tiêu chí bắt buộc. Nghiệm thu thật ở §5: chạy hết
không lỗi, có điểm ra, không `nan`.

Vì sao vẫn giữ §3: để tham số không phải số bịa. Không có nó thì "random một
mức độ sâu nào đó" cũng được, và đường ống chạy nhưng vô nghĩa.

Bản nháp trước của file này lấy đích từ `*_static` — sai cảnh. Đã bỏ.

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
| **Phải rebuild cache trước mỗi lần đổi tham số** | cache hiện có 17,61 điểm/frame, đích §3 là 53–1362 |

Ba dòng đầu là lý do **kỹ thuật** phải làm lại: chúng chặn đường ống. Dòng cuối
là lý do **chất lượng** — nó không chặn thông luồng, chỉ nói cache hiện tại sinh
quá ít nước.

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

Mục đích của mục này là **chọn tham số có nguồn**, không phải để chứng minh
generator đúng. Nếu deadline gấp, A1–A5 dùng được bảng này mà không cần làm hết
nhóm B.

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
tổng spray ÷ số scene, **giữ để test bảo toàn** (B4), không phải để chọn `N_v`.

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
chốt trước khi viết A1: **bảng cụm là tồn kho hộp 20 m, còn plan §3 sinh cụm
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

Bốn hệ quả cụ thể cho A1/A2:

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

## 5. Việc phải làm — thứ tự để thông luồng nhanh nhất

Nguyên tắc: **đường ống trước, độ chính xác sau.** Làm A1–A5 trước để có một
lượt train chạy hết. Chỉ khi đó mới làm B1–B5 để siết phân bố.

### Nhóm A — thông luồng (làm trước, đây là nghiệm thu thật)

| # | Việc | File | Nghiệm thu (chạy được = xong) | GPU? |
|---|---|---|---|---|
| A1 | `StatelessPlumeConfig` + loader | `spray/plume_stateless.py` | nạp JSON, in ra 9 tốc độ; sai khoá ⇒ lỗi rõ | không |
| A2 | `inject_plume_stateless(...)` | cùng file | trả `(N,5)`; không có xe dẫn ⇒ `(0,5)`; **điểm > 0 ở cả 9 tốc độ** | không |
| A3 | `PlumeStatelessTransform` | `spray/plume_stateless_transform.py` | trả `data_dict` có `points`; không đọc cache, không đọc đĩa | không |
| A4 | Nối vào kernel, bỏ cache | `kaggle/train_nuscenes/main.py` | **smoke 40 bước: loss hữu hạn, không `nan`, `plume_points > 0`** | **có** |
| A5 | Ghi runbook chạy lại | `docs/measurements/plume-stateless-runbook.md` | copy-paste 3 lệnh là ra một lượt train | không |

**A4 là nghiệm thu duy nhất của plan.** Xong A4 = đường ống thông.

### Nhóm B — siết phân bố (làm sau, không chặn A)

| # | Việc | Nghiệm thu | GPU? |
|---|---|---|---|
| B1 | Test phân bố độ sâu ±10 %/bin | 8 seed, CI95 ≤ 25 % | không |
| B2 | Test 4 tiêu chí × 9 tốc độ | `spray/fr`, `p50`, `p90`, `mass≤20` khớp đồng thời | không |
| B3 | Kiểm chéo đơn vị cụm (ADR-0008) | cụm trong hộp 20 m ⇒ 9…36, ±20 % | không |
| B4 | Bảo toàn nước | tổng điểm/frame × số frame ≈ `nước/scene` ±15 % | không |
| B5 | `road_z` per-frame | dùng trung vị đáy box của frame, không hằng | không |

B1–B5 là **chất lượng**, không phải điều kiện thông luồng. Nếu deadline gấp thì
A1–A5 xong là đủ để chạy; B làm sau, hoặc chuyển thành ticket riêng.

### Nghiệm thu A4 nói chính xác cái gì

```
PASS khi:
  - smoke 40 bước chạy hết, exit 0
  - loss_cls / loss_bbox / loss_dir hữu hạn ở mọi bước (không nan, không inf)
  - plume_points trung bình > 0  (có nước thật sự được chèn)
  - 9 tốc độ đều sinh được điểm khi gọi trực tiếp

KHÔNG cần cho A4:
  - phân bố khớp §3
  - mAP cải thiện
  - so sánh A/B
```

Ba dòng cuối quan trọng: plan này **không** hứa augmentation có tác dụng. Nó hứa
đường ống chạy. Đo tác dụng là việc của một plan khác, trên dữ liệu khác.


---

## 6. Không làm

- **Không sửa `raycast_frame`** — đã calibrate, sửa là mở lại toàn bộ Gate B.
- **Không sửa `PlumeConfig`** — đường stateful vẫn còn cho nhánh `sspp`.
- **Không xoá `plume_state.py`** — dùng làm tham chiếu đối chiếu phân bố.
- **Không dùng `*_static`** để lấy đích — cảnh khác (ego đỗ).
- **Không commit** artifact: cache `.npz`, checkpoint `.pth`.

---

## 7. Rủi ro — chỉ những cái chặn thông luồng

Chặn A4 (phải xử lý trước khi chạy smoke):

1. **ADR-0008 vừa đổi mẫu số rate, kernel `nuscenes-train` chưa theo.** Ở nhánh
   này rate @100 là 5,89 (cũ 2,87). Kernel cũ ⇒ lệch 2,0× @100 khi hợp nhất.
   Kiểm `rate` trước khi chạy smoke.
2. **Bẫy đơn vị ở §4.1.** Bảng cụm 9…36 đếm trong hộp 20 m; plan sinh cụm 0–60 m.
   Nạp nhầm ⇒ `spray/fr` còn 2,4–16,8 % đích, và đường ống **vẫn chạy** (không
   lỗi) nên không ai phát hiện. B3 là cổng chặn.
3. **`road_z` hằng số làm plume chìm hoặc lơ lửng.** Dải p1→p95 rộng 2,0 m, lớn
   hơn chiều cao plume 1,5 m. Không gây lỗi, chỉ làm augmentation vô dụng.

Không chặn A4 (ghi để biết, làm ở nhóm B):

4. Profile là marginal chứ không joint — hai cụm cùng frame có thể chồng nhau.
5. Bỏ state ⇒ mất nhất quán giữa frame liên tiếp. Với detection thì không sao;
   nếu sau này cần tracking thì phải quay lại.
6. `mass≤20` là chỉ số nhiễu nhất (3,9–42,3 %). Đừng suy gì từ nó.
7. 110 km/h có mẫu xấu: 1 scene 0 điểm spray, 1 scene 4 điểm/frame.
8. `active_frac = 0,10` là lựa chọn, không phải chân lý. Đổi ngưỡng ⇒ `spray/fr`
   đổi 1,18–1,80×. Đóng băng trong JSON.
9. `object_direction` trong `dynamic` là alias của `itr_after_water`, không phải
   hướng. Không dùng làm filter.
10. Golf chưa đo — bảng chỉ có Crafter.



---

## 8. Đã chốt / còn treo

**Đã chốt — không bàn lại:**

```
velocity   random đều trên 9 mốc đo 50…130 km/h, rút mỗi SCENE
           (spray/nuscenes_context.py:sample_augmented_speed_kmh — đã có)
wfh        Exp(mean=1.0) trên [0,1; 1,2] mm, clip, rút mỗi SCENE
           (spray/plume_context.py:sample_wfh_mm — đã có, [PAPER §V])
mục tiêu   đường ống chạy được, không phải mAP (§0)
active_frac 0,10, đóng băng trong JSON
object_direction  không dùng — alias của mức nước
K_box / K_full    không mang vào stateless
```

Random 50–130 là quyết định **có chủ ý**, không phải mô phỏng thực tế. Tốc độ ego
thật của nuScenes-mini có p50 = 17,9 km/h và chỉ 5,3 % frame ≥ 50 km/h
(`.scratch/nuscenes-train/logs/prep_v2/.../nuscenes_infos_train.pkl`, 322 cặp
frame). Generator vì thế chèn nước của xe cao tốc vào ảnh xe chạy phố. Đó là
upper-bound augmentation — chấp nhận được cho mục tiêu thông luồng, nhưng **không
được dùng để tuyên bố augmentation có tác dụng**.

**Còn treo — chỉ một câu, và nó không chặn A:**

Giữ đường stateful (`plume_state.py`, cache) song song bao lâu? Đề xuất: giữ đến
khi A4 xanh, sau đó quyết định riêng có xoá hay không. Không xoá gì trong plan này.

Cần đo Golf không? Không cần cho thông luồng. Đo khi nào làm nhóm B và cần siết
phân bố thật.


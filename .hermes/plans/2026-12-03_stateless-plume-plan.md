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
| **Đã hỏng thật** | cache hiện có 17,61 điểm/frame; generator trên RoadSpray 126 |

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
object_direction   : −1 (ra xa) 167 bag  |  +1 (lại gần) 166 bag
```

**`*_dynamic`** — cả hai **cùng chạy**, xe dẫn bám đuôi:
```
distance_to_object : chỉ 20,0 m hoặc 30,0 m
object_velocity == ego_velocity   (50/50, 60/60, … 130/130)
```

Cảnh train là **`*_dynamic`**. Mọi đích calibration phải đo trên `dynamic`.

Bản nháp trước của plan này lấy `roadspray-static-depth-targets.json` — đo trên
`*_static` — nên đích sai. Đã bỏ.

---

## 3. Đích đo được trên `*_dynamic` (nhãn tay)

Nguồn: `scripts/measure_dynamic_spray_depth.py`, chạy trên 108 scene
`Crafter_dynamic`. Lớp 1 = xe dẫn (nhãn tay), lớp 2 = spray (nhãn tay).
Độ sâu = `x_đuôi_xe_dẫn − x_spray`, hệ ego, trục x hướng tới.

```
km/h   frame   spray/frame   đuôi xe (m)   p50 sâu   p90 sâu   mass≤20 m
  50    1009        53,1        24,5        24,7      36,8      28,1 %
  60     880       122,8        24,0        29,4      36,5      10,9 %
  70     828       268,6        24,0        29,3      39,3       4,9 %
  80     963       484,6        25,5        23,2      37,6      43,1 %
  90     774       735,9        24,3        24,7      38,3      33,5 %
 100     740       980,5        24,1        24,8      37,1      34,4 %
 110     619      1009,8        24,4        26,0      38,3      29,9 %
 120    1186       598,5        25,2        25,5      37,9      29,9 %
 130    1093       657,9        24,8        25,9      37,5      28,0 %
```

Bốn điều đọc ra từ bảng:

1. **Xe dẫn luôn ở ~24,5 m** bất kể tốc độ — đúng thiết kế thí nghiệm
   (`distance_to_object` 20 hoặc 30 m, cộng chiều dài thân xe).
2. **Số điểm tăng theo tốc độ rồi bão hoà ~1010 ở 110 km/h**, sau đó **giảm**
   còn ~600–660 ở 120–130. Không đơn điệu ⇒ phải dùng bảng, không dùng công thức.
3. **p50 độ sâu 23–29 m, p90 37–39 m ở mọi tốc độ.** Vệt **không dài ra** theo
   tốc độ như trực giác; nó dồn vào một dải hẹp quanh xe dẫn.
4. **`mass≤20 m` dao động 5–43 %** không theo quy luật tốc độ — nhiễu giữa các
   lần lấy nước (cột `itr_after_water`).

Điểm 2 và 4 là lý do **không thể dùng một profile chung** cho mọi tốc độ.

---

## 4. Cách làm

Ý chính: **vệt không cần lịch sử, chỉ cần phân bố độ sâu đúng.**

```
stateful:  sinh cụm ở đuôi → advance() N lần → tan dần → tích tụ ở xa
stateless: sinh cụm ở độ sâu  d ~ profile_do(v)
```

Profile độ sâu đo được **chính là** phân bố tích luỹ của vị trí cụm sau khi đã
tính mọi hiệu ứng trôi và tan. Không cần mô phỏng lại — đo thẳng.

### Bốn bước cho mỗi frame

```
1. số cụm   n ~ Poisson(N_v)            N_v chọn để tổng điểm khớp "spray/frame"
2. độ sâu   d ~ Categorical(profile_v)  bốc 1 bin 2 m, rồi d = bin_left + U(0,2)
3. vị trí   x = x_đuôi_xe_dẫn − d        y ~ N(0, σ_v), σ_v fit từ |y| đo được
4. raycast  raycast_frame(...)          GIỮ NGUYÊN, không sửa một dòng
```

Bước 4 quan trọng: chỉ thay **cách sinh cụm**, không thay cách chiếu tia. Mọi
hiệu chỉnh `p_det`, beam table, `mean_attenuation_per_m` giữ nguyên giá trị đã
calibrate. Sửa cả raycast thì không còn biết công lao thuộc về đâu.

### `road_z` phải là tham số per-frame

Stateless **bắt buộc** nhận `road_z_m` của từng frame (median đáy box của chính
frame đó), không phải hằng số. Khác biệt cấu trúc so với `build_plume_cache.py`,
nơi `--road-z-m` là một hằng cho cả lần chạy.

Số đo cho thấy hằng số đó sai: trên 323 frame nuScenes-mini, `road_z` thật có
`p50 = −1,075`, `p95 = −0,334`, còn hằng đang dùng là `−1,84` — nằm ở **p1,2**.
319/323 frame (98,8 %) có mặt đường **cao hơn** hằng số.

---

## 5. Việc phải làm

| # | Việc | File | Nghiệm thu | GPU? |
|---|---|---|---|---|
| S1 | `StatelessPlumeConfig` + loader đọc bảng §3 | `spray/plume_stateless.py` | sai khoá ⇒ lỗi rõ, không fallback im lặng | không |
| S2 | `inject_plume_stateless(points, boxes, *, seed, token, config, road_z_m)` | cùng file | trả `(N,5)`; `M=0` khi không có xe dẫn | không |
| S3 | Test phân bố độ sâu khớp profile ±10 %/bin | `tests/test_plume_stateless.py` | 8 seed, CI95 ≤ 25 % | không |
| S4 | Test 4 tiêu chí §3 ở 9 tốc độ | cùng file | `spray/frame`, `p50`, `p90`, `mass≤20` khớp đồng thời | không |
| S5 | `PlumeStatelessTransform` cho mmdet3d | `spray/plume_stateless_transform.py` | không đọc cache; `shuffle=True` vô hại | không |
| S6 | Kernel train dùng transform mới, bỏ cache | `kaggle/train_nuscenes/main.py` | smoke 40 bước không nan; `plume_points` 53–1010 theo tốc độ | **có** |
| S7 | `docs/measurements/plume-stateless-density.md` | mới | mỗi số kèm script sinh ra nó | không |

S1–S5 chạy trên máy. Chỉ S6 cần Kaggle.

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
3. **`mass≤20 m` dao động 5–43 %** giữa các lần lấy nước trong cùng một tốc độ.
   Trần chính xác của tiêu chí này chỉ ~±15 %. Đừng đặt ngưỡng ±5 %.
4. **Crafter và Golf khác nhau.** Bảng §3 mới đo Crafter (108 scene). Golf 99
   scene có thể khác (xe nhỏ hơn) — phải đo riêng hoặc ghi rõ giới hạn.

---

## 8. Câu cần chốt trước khi code

1. **Tốc độ lấy từ đâu?** Detection không có vận tốc input. Stateful random mỗi
   *scene*. Stateless không có scene ⇒ chọn: random **mỗi frame**, hay gắn cố
   định vào metadata ảnh. Ảnh hưởng tính nhất quán của dataset.
2. **Có đo Golf nữa không?** Bảng hiện chỉ có Crafter. Golf 99 scene có thể khác
   — đo thêm hay ghi rõ giới hạn?
3. **Giữ đường stateful song song bao lâu?** Đến khi stateless khớp đích, hay
   chuyển hẳn rồi xoá?

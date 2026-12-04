# ADR-0009: Bảng cụm/frame itr = 1 tại 26–30 m, low-speed theo Fig. 4, mô hình bão hoà 120/130

Ngày: 2026-12-04 · Trạng thái: Accepted · Người chốt: lead

## Bối cảnh

`_CLUSTER_VISIBLE_BY_SPEED` được đo trên `plume_crafter_v5.jsonl` nhưng **không lọc
`itr_after_water`**: mỗi tốc độ trộn gần đều ba mức 1 / 3 / 5 (ví dụ @100: 22 frame
itr=1, 18 itr=3, 18 itr=5). Trong khi đó generator neo `rate` tại **wfh = 1,0 mm**
(`WFH_REF_MM`), tương ứng **itr = 1**. Hai bên vì vậy không cùng điều kiện ẩm.

Bản nháp đầu tiên đo lại itr = 1 trên dải **18–38 m** và cho bảng 10,22 … 30,38.
Nhưng dải đó **trộn thành phần cự ly** giữa các tốc độ: 120/130 chỉ có frame ở
30–38 m, còn 50–110 có cả frame gần. Vì `cpf` giảm mạnh theo cự ly, mean của
120/130 bị kéo xuống. Ở **cùng dải 30–34 m**:

| km/h | cpf 30–34 m |
|---:|---:|
| 110 | 39,9 |
| 120 | 24,0 |
| 130 | 36,7 |

⇒ **130 không hụt**; phần lớn "cú tụt 120/130" là artifact thành phần cự ly, không
phải vật lý spray. Paper A (Linnhoff et al. 2022, arXiv 2212.08558 §II-A) hiệu
chuẩn với vật ở **25 m** (*"An object distance of 25 m from the sensor is chosen"*),
nơi chùm tia đủ góc để tách cụm ổn định. Vì vậy bảng cuối phải đo quanh mốc 25 m.

## Hình học hộp (đọc trước khi đổi chiều dài)

Hộp calibration nằm **giữa ego và xe đích**, không phải phía sau xa: `depth` tính
từ mặt đuôi xe **về phía cảm biến** (`scripts/roadspray_static_plume_box.py`,
`depth = rear − along`). Paper cũng vậy — plume hướng về ego, nên vùng đo là
`0–25 m` tính từ cảm biến.

Với `car_range` 26–30 m và `half_length` Crafter 3,5 m:

| | giá trị |
|---|---|
| đuôi xe (`car_range − 3,5`) | 22,5 – 26,5 m |
| hộp **20 m** phủ | **2,5 – 26,5 m** |
| hộp **25 m** phủ | **−2,5 – 26,5 m** ← vượt qua cảm biến |

- Đầu **gần xe** của hộp 20 m nằm ở 22,5–26,5 m ≈ mốc 25 m của paper.
- Đầu **gần cảm biến** nằm ở 2,5–6,5 m, vừa chạm `min_range_m = 2.5`.
- Hộp 25 m sẽ có một đoạn nằm **sau cảm biến** (không có điểm để đếm) và dưới
  `min_range` — vừa vô nghĩa hình học vừa ra ngoài miền model.

⇒ **20 m là chiều dài lớn nhất còn hợp lệ** cho dải 26–30 m. Không tăng lên 25 m.
Giữ `CALIBRATION_BOX_LENGTH_M = 20.0` và dùng **cùng hộp** cho tử số (bảng) lẫn
mẫu số (`K_box`) — quy tắc ADR-0008.

## Quyết định

1. **Dải hiệu chuẩn**: `26 ≤ car_range < 30` m, chỉ frame `itr_after_water == 1`.
2. **Hộp**: 20 m sau đuôi, rộng 3,4 m, cao 0,15–1,5 m; DBSCAN Δ = 1,0 m
   (`eps = 0,7°`, `minPts = 3`).
3. **70–110** lấy từ phép đo 26–30 m (7 tốc độ có frame). **50/60** lấy từ paper
   Fig. 4 — *rate sinh mỗi scan* — không lấy từ stock hộp 20 m.
4. **70–110**: mô hình hoá `N_visible(v)` bằng hàm bão hoà mũ, fit có trọng số.
   **120/130**: ngoại suy từ fit, nhãn `[MÔ HÌNH]`.
5. Bảng giữ dạng `N_visible`; `rate = N / K_box` (ADR-0008).

### Mô hình

```
N(v) = N0 + (N∞ − N0) · (1 − e^(−(v−50)/τ))        v ≥ 50
```

Dạng này là nghiệm của giả định *"độ dốc tỉ lệ với khoảng cách còn lại tới trần"*:
`dN/dv = (N∞ − N)/τ`, `N(50) = N0`. Nó thoả 5 yêu cầu đặt trước:

| # | yêu cầu | lý do |
|---|---|---|
| R1 | `N(50) = N0` hữu hạn, khác 0 | 50 km/h là ngưỡng kích hoạt |
| R2 | tăng đơn điệu | nhanh hơn → nhiều spray hơn trong miền hợp lệ |
| R3 | bị chặn trên | từ ~100 km/h `v·T > 20 m`: hộp đầy trước khi cụm chết |
| R4 | ≤ 3 tham số | chỉ có 7 điểm đo |
| R5 | ngoại suy "hiền" | 120/130 không có dữ liệu, không được bùng nổ |

Fit **weighted least squares**, trọng số `∝ n_frame` (`σ = 1/√n`), `v0 = 50` cố định:

| tham số | nghĩa | fit ± SE |
|---|---|---:|
| `N0` | giá trị tại 50 km/h | 11,13 ± 4,64 |
| `N∞` | trần khi `v → ∞` | 47,98 ± 5,18 |
| `τ` | km/h để đóng 63 % khoảng cách còn lại | 15,17 ± 6,96 |

`RMSE = 3,84` · `R² = 0,914`. So mô hình (cùng trọng số): bão hoà **AIC 24,8** <
bậc 2 (28,4) < tuyến tính (31,1).

> `τ` ở đây là **thang tốc độ** (km/h) của mô hình bão hoà, khác `τ` ngưỡng score
> của thí nghiệm detection (`GLOSSARY.md`).

### Bảng chốt

| km/h | đo 26–30 m (tham khảo) | **N bảng** | CI95 bag-level | nguồn |
|---:|---:|---:|---|---|
| 50 | 11,7 (10) | **0** | — | **[PAPER] Fig. 4** |
| 60 | 27,4 (7) | **12,9** | — | **[PAPER] Fig. 4** |
| 70 | 35,7 (12) | **38,1** | [33,9; 41,7] | [ĐO] |
| 80 | 47,5 (11) | **42,9** | [39,5; 45,5] | [ĐO] |
| 90 | 49,2 (9) | **45,3** | [41,8; 47,4] | [ĐO] |
| 100 | 40,0 (9) | **46,6** | [42,3; 48,7] | [ĐO] |
| 110 | 51,0 (2) | **47,3** | [42,5; 49,9] | [ĐO] |
| 120 | — (0) | **47,6** | [42,7; 51,0] | **[MÔ HÌNH]** |
| 130 | — (0) | **47,8** | [42,8; 51,7] | **[MÔ HÌNH]** |

> **Sửa low-speed 2026-12-04 (sau khi xem Fig. 4 của paper).** 50/60 **không**
> lấy từ fit 26–30 m nữa. Fit cho `N(50)=11,1`, `N(60)=28,9`, nhưng đó là
> **tồn kho hộp 20 m** (cộng 8–14 lát 1 m), không phải số cụm **sinh mỗi scan**.
> Paper Fig. 4 — *"clusters generated during one scan"*, đường đứt là linear
> approximation dùng để hiệu chuẩn — cho `rate(50) ≈ 0`, `rate(60) ≈ 3,0`.
> Rate của mình là 4,4 / 6,7 ⇒ **2–4× quá cao**, visualize @60 dày hơn hẳn spray
> thật. Lấy `N = rate × K_box`:

| km/h | rate Fig. 4 | `K_box` | **N mới** |
|---:|---:|---:|---:|
| 50 | 0 | 2,540 | **0** |
| 60 | 3,0 | 4,296 | **12,9** |

> 70+ giữ nguyên fit 26–30 m. Hệ quả: generator không sinh cụm @50, @60 giảm
> ~2,2×; nghiệm thu 26–30 m @50/60 sẽ trượt — **chấp nhận**, vì đích low-speed
> là Fig. 4, không phải stock hộp 20 m.

Dư so với đo (70–110): ≤ 6 % ở 70/110, +11 % @80, +9 % @90, **−14 % @100**.
Cú tụt 100 = 40,0 bị fit coi là nhiễu (xem "Độ bền").

### Estimator — pre-registered

- Tái lập: `scripts/derive_cal_table_26_30.py` (đọc `plume_crafter_v5.jsonl`,
  in bảng đo, fit, AIC, bootstrap bag, LOO và bảng chốt).
- Đơn vị mẫu: **frame**; mean theo tốc độ; trọng số `σ = 1/√n_frame`.
- **Bootstrap theo bag** (3 bag/tốc độ), 4.000 lần, refit cùng trọng số → CI95
  dự đoán ở bảng trên.
- **Leave-one-speed-out** để kiểm tra độ bền.
- Không dùng DBSCAN lần hai cho chart/visualize; không nội suy tay; không chọn
  tay "3 mốc chắc nhất".

### Độ bền

LOO trên fit 50–110 (trước sửa low-speed): `N∞` nằm trong 45,8–47,4 khi bỏ 50/60/70/80/90/110,
nhưng **58,4 khi bỏ 100** (N(120) = 55,8). Tức mô hình dựa một phần vào việc coi
cú tụt 100 = 40,0 là nhiễu. Nếu cú tụt đó là thật, trần thật cao hơn ~58.

Sensitivity: fit **không trọng số** cho `N∞ = 49,4`, bảng 120/130 là 48,9/49,1
(+1,3 cụm so với bảng chốt), vẫn nằm trong CI bag. ADR chốt bản **có trọng số**;
bản không trọng số chỉ là kiểm tra độ bền, không dùng làm bảng.

## Hệ quả

`rate = N / K_box` theo ADR-0008; `K_box` và `CALIBRATION_BOX_LENGTH_M` **không đổi**.

So với bảng **trộn itr đang commit**:

| km/h | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 | 130 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rate cũ | 3,56 | 3,35 | 3,61 | 4,14 | 4,89 | 5,89 | 6,12 | 6,59 | 6,31 |
| **rate mới** | **0** | **3,00** | **6,97** | **7,06** | **7,27** | **7,66** | **8,28** | **9,22** | **9,11** |
| Δ | **−100 %** | −10 % | **+93 %** | +71 % | +49 % | +30 % | +35 % | +40 % | +44 % |

⇒ 50 km/h **không sinh cụm**; 60 giảm nhẹ so với bảng cũ nhưng giảm mạnh so với fit
26–30 m (28,9 → 12,9). 70–130 tăng 30–93 % so với bảng trộn itr.

- Radius cap **1,937 m** (QĐ15) áp cho toàn bộ cụm sinh — không thuộc bảng cal.
- `build_plume_cache.py` **phải chạy lại**: cache cũ mang bảng trộn itr + radius chưa cap.
- Bảng **golf giữ nguyên** (chưa đo itr = 1; vẫn là Δ = 2,5 cũ, không cùng chuẩn).

## Nghiệm thu

Cửa sổ **`26 ≤ car_range < 30`**, 16 seed, `wfh` ghim 1,0, pre-roll `v·T + 20 m`,
`select_alive()`, `max_distance = 50 m`. Điều kiện đạt: **median sinh nằm trong CI
bag-level** cho **70–130** (50/60 đã lấy từ Fig. 4, không còn so với stock 26–30 m).

Kết quả **với bảng fit** (trước khi sửa low-speed, 2026-12-04): **5/9 đạt**.
60/70/80/90 thấp 8–18 %, cùng dấu và cùng độ lớn với hệ số thể tích §8.3 (hộp
0,15–1,5 m cắt phần trên của khối sinh cao ~2,4 m) — **không phải lỗi bảng**.
Chi tiết: `docs/measurements/gen-vs-real-18-38.md` §8.9.

Sau khi sửa low-speed: 50/60 **không còn so với stock 26–30 m**; 70–130 giữ kết
quả trên. Muốn đạt đủ phải xử lý thể tích trước (đo lại vế thật với hộp cao
2,4 m, hoặc nhân `rate` thêm `1/f_z`).

Nếu trượt: báo số, **không refit bảng cho khớp nghiệm thu**.

## Không được làm

- Không nội suy tuyến tính 120/130 từ 110 (hoặc từ 50/70/110) — sẽ nối vào đuôi
  tuyến tính, vi phạm R3/R5.
- Không quay lại dải 18–38 hoặc 30–38 m (trộn thành phần cự ly).
- Không đổi hộp 20 m mà không đổi đồng thời `K_box` **và** đo lại vế thật.
- Không chọn tay các mốc "chắc nhất" rồi nội suy phần còn lại.
- Khi có frame thật ở 120/130 trong 26–30 m: đối chiếu với CI `[42,7; 51,0]` /
  `[42,8; 51,7]`; lệch nhiều thì mô hình sai và phải xem lại, không được refit
  cho khớp.

# Plan: generator plume **stateless** cho nhánh `nuscenes-stateless`

Ngày: 2026-12-03 · Nhánh: `nuscenes-stateless` (tách từ `nuscenes-train` @ `6963fe6`)
Trạng thái: **chờ duyệt — chưa viết code**

## 1. Vấn đề

Detection **không** cần timestamp. Một frame LiDAR là input độc lập: `forward()`
không có `Δt`, không có vận tốc, không có ego motion.

Nhưng generator plume hiện tại **có trạng thái**: cụm sống qua frame, trôi
(`advance()`), tan (`exp(-age/T)`). Trạng thái đó kéo theo ba hệ quả:

1. Phải build cache tuần tự theo scene, sort `timestamp` — `build_plume_cache.py`
   phải là một vòng lặp có thứ tự, không song song được.
2. Mỗi dataloader worker giữ `PlumeState` riêng ⇒ mật độ plume hụt **~40×** mà
   không báo lỗi (skill `spray-pilot-ops` bẫy 13b).
3. Đổi bất kỳ tham số plume nào ⇒ phải rebuild toàn bộ cache.

Và trên thực tế nó **đã hỏng**: cache nuScenes hiện có
(`.hermes/drafts/spray-pilot/prep_npz/npz/f01.npz`) cho **17,61 điểm/frame**
trong khi generator chạy trên RoadSpray thật cho **126 det/frame** — thiếu 7×.
Nguyên nhân chưa xác định, nhưng ba nghi phạm đều là hệ quả của thiết kế
stateful + hằng số `road_z = -1,84` áp cho 98,8 % frame có mặt đường thật cao
hơn (`docs/measurements/plume-density-2026-12-03.md`).

## 2. Mục tiêu

Một generator **không trạng thái**, mỗi frame sinh độc lập, cho ra phân bố điểm
**khớp đích đo được** trên RoadSpray — không cần cache, không cần thứ tự frame,
không cần scene.

Nói cách khác: bỏ `PlumeState`, giữ nguyên phân bố điểm.

## 3. Cái gì phải khớp — đích đo được

Nguồn: `docs/measurements/roadspray-static-depth-targets.json` (`[ĐO]`,
582 + 906 frame RoadSpray `*_static`, bin 2 m, 0–60 m sau đuôi xe).

```
km/h    điểm/frame    trail90    mass ≤ 20 m
  50        85,1         5,6 m       99,5 %
 100       202,6        43,5 m       53,8 %
 130       208,9        51,4 m       25,7 %
```

Đây là **ba** con số phải khớp đồng thời. Khớp một mà lệch hai là hỏng: generator
cũ từng khớp `điểm/frame` nhưng trail chỉ 2 m ở 50 km/h (quá ngắn) và 30 m ở
130 (thiếu 2×).

## 4. Cách làm — thay thời gian bằng phân bố độ sâu

Điểm mấu chốt: **vệt dài không cần lịch sử, chỉ cần phân bố độ sâu đúng**.

Stateful sinh vệt bằng cách cho cụm trôi rồi tan. Stateless làm điều tương đương
bằng cách **lấy mẫu trực tiếp độ sâu sau đuôi xe** theo profile đo được:

```
thay vì:  sinh cụm ở đuôi → advance() N lần → tan dần → tích tụ ở xa
làm:      sinh cụm ở độ sâu d ~ profile_do(v)
```

Profile `depth_profile_per_frame` (30 bin × 2 m) chính là **phân bố tích luỹ của
vị trí cụm theo độ sâu** sau khi đã tính mọi hiệu ứng trôi/tan. Nó đã đo sẵn,
không cần mô phỏng lại.

### Bốn bước mỗi frame

1. **Số cụm**: `n ~ Poisson(N_v)` với `N_v` sao cho tổng điểm kỳ vọng = `điểm/frame(v)`
   của đích. Không dùng `cluster_count_for_speed_abs` (bảng đó là *visible
   clusters*, đo cho stateful).
2. **Độ sâu**: `d ~ Categorical(depth_profile(v) / sum)` — mỗi cụm bốc một bin,
   rồi `d = bin_left + U(0, 2)`.
3. **Vị trí ngang/dọc**: `y ~ N(0, σ_v)` với `σ_v` fit từ `p95|y|` đo được;
   `x = -d` (sau đuôi xe, hệ ego).
4. **Raycast**: **giữ nguyên** `raycast_frame` — nó đã calibrate
   (`pdet-vs-range.md`, `mean_attenuation_per_m`), không đụng.

Bước 4 quan trọng: chỉ thay **cách sinh cụm**, không thay cách chiếu tia. Mọi
hiệu chỉnh `p_det`, beam table, attenuation giữ nguyên giá trị.

### `road_z` per-frame

Stateless **bắt buộc** `road_z` là tham số per-frame (median đáy box của chính
frame đó), không phải hằng số. Đây là khác biệt cấu trúc so với
`build_plume_cache.py` (nhận một `--road-z-m` cho cả lần chạy). Không có lý do
dùng hằng số khi mỗi frame tự tính được.

## 5. Việc phải làm, theo thứ tự

| # | Việc | File | Nghiệm thu |
|---|---|---|---|
| S1 | `PlumeConfig` không đổi; thêm dataclass `StatelessPlumeConfig(depth_profile, p95_y, points_per_frame)` | `spray/plume_config.py` (mới) | đọc JSON targets bằng 1 hàm, sai khóa ⇒ lỗi rõ |
| S2 | `inject_plume_stateless(points, boxes, *, seed, token, config, road_z_m)` | `spray/plume_stateless.py` (mới) | trả `(N,5)`; `M=0` khi không có xe dẫn |
| S3 | Test đơn vị: phân bố độ sâu khớp profile trong ±10 % mỗi bin | `tests/test_plume_stateless.py` (mới) | 8 seed, CI95 ≤ 25 % |
| S4 | Test tích hợp: `điểm/frame`, `trail90`, `mass≤20m` khớp đích ở 50/100/130 | cùng file | 3 tiêu chí §3 đạt đồng thời |
| S5 | `PlumeStatelessTransform` cho pipeline mmdet3d | `spray/plume_stateless_transform.py` (mới) | không đọc cache; `shuffle=True` vô hại |
| S6 | Kernel train dùng transform mới, bỏ cache | `kaggle/train_nuscenes/main.py` | smoke 40 bước không nan, `plume_points` ≈ 85–209/frame |
| S7 | Ghi `docs/measurements/plume-stateless-density.md` | mới | số + script sinh ra nó |

S1–S4 làm được **trên máy**, không cần GPU, không cần Kaggle. Chỉ S6 cần kernel.

## 6. Không làm

- **Không đổi `raycast_frame`.** Đã calibrate; đổi là mở lại toàn bộ Gate B.
- **Không đổi `PlumeConfig` hiện có.** Đường stateful vẫn còn cho `sspp` branch.
- **Không xoá `plume_state.py`.** Nó là tham chiếu để đối chiếu phân bố.
- **Không sửa `build_plume_cache.py`.** Nhánh này không dùng cache.
- **Không commit artifact.** Cache `.npz`, checkpoint `.pth` để ngoài git.

## 7. Rủi ro

1. **Profile đo trên `*_static`** (xe lại gần), không phải cảnh xe chạy song song.
   Ở 50 km/h, `*_static` cho trail 5,6 m — có thể ngắn hơn cảnh thật. Ghi nhãn
   `[ĐO, *static]`, không giả vờ là cảnh động.
2. **Bỏ state ⇒ mất tính nhất quán giữa frame liên tiếp.** Với detection thì
   không sao (input độc lập), nhưng nếu sau này cần tracking thì phải quay lại.
   Ghi vào ADR.
3. **Phân bố độ sâu là marginal, không phải joint.** Hai cụm cùng frame có thể
   chồng nhau ở chỗ stateful không cho phép. Kiểm bằng `points/cluster` median
   và `max` — nếu max vượt xa đích thì phải thêm ràng buộc không chồng lấn.

## 8. Câu hỏi cần chốt trước khi code

1. **`*_static` có đủ đại diện không?** Hay phải đo lại profile trên
   `*_dynamic` (cảnh xe chạy)? Tôi nghiêng đo lại trên `dynamic` vì đó mới là
   cảnh train thật — nhưng nó cần lọc đuôi xe, phức tạp hơn.
2. **Tốc độ lấy từ đâu?** Detection không có vận tốc input. Stateful hiện
   `sample_augmented_speed_kmh` (random 50–130 mỗi scene). Stateless không có
   scene nên phải random **mỗi frame** — hoặc mỗi ảnh một tốc độ, hoặc gắn tốc
   độ vào metadata. Ảnh hưởng tới tính nhất quán của dataset.
3. **Giữ đường stateful song song bao lâu?** Đến khi stateless khớp đích, hay
   chuyển hẳn?

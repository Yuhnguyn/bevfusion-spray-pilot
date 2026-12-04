# ADR-0008: Hiệu chỉnh rate theo K_box — tử số và mẫu số cùng một hộp

Ngày: 2026-12-03 · Trạng thái: Accepted · Người chốt: lead (sau buổi so sánh gen↔thật @50 m)

> **Cập nhật 2026-12-04:** công thức `K_box` và quy tắc "tử số và mẫu số cùng một hộp"
> vẫn đúng. Các con số ví dụ bên dưới (35,86 @100, 9,04 @50, …) là **bảng trộn itr cũ**;
> bảng hiện tại xem ADR-0009.

## Bối cảnh

Chuỗi hiệu chỉnh số cụm của generator (`spray/plume.py`) có **lệch thước đo** giữa tử số và mẫu số:

- **Tử số** — bảng `_CLUSTER_VISIBLE_BY_SPEED` (35,86 @100 km/h): số cụm/frame đếm được trong
  **hộp 20 m** sau đuôi xe trên RoadSpray static (ADR-0006 D2) — *tồn kho hộp 20 m*.
- **Mẫu số** — `K_full = 1/(1−exp(−Δt/T))` (12,28 @100 km/h): hệ số tích luỹ trên **toàn bộ tuổi
  thọ/trail** `v·T` (33,3 m @100 km/h) — *tồn kho full trail*.

`rate = tử số / mẫu số` = tồn kho hộp 20 m ÷ số lần quét full trail ⇒ **rate bị nạp thấp**:
0,50× @100, 0,29× @130 km/h (tính chi tiết: `tests/test_plume_box_calibration.py` docstring).
Hệ quả quan sát được trong `docs/measurements/generator-vs-spray.md` §2: cột "sống trong hộp
20 m" sụp ở ≥90 km/h (17,5 thay vì 35,9 @100) — khớp gần tuyệt đối `rate × K_box` — tức phần
"sụp" là hệ quả tất định của lệch thước, không phải lỗi mô phỏng.

## Quyết định

Đổi mẫu số sang **`K_box`** — số lần quét mà **cùng hộp 20 m** giữ được cụm:

$$K_{\text{box}} = \sum_{k=0}^{\lfloor L_{\text{box}}/d_{\text{step}}\rfloor} p^k
= \frac{1-p^{\,n+1}}{1-p},\qquad p = e^{-\Delta t/T},\quad n = \lfloor 20/d_{\text{step}}\rfloor$$

- Cụm sinh k scan trước nằm cách đuôi `k·d_step` (đứng nguyên trên đường, xe lùi ra xa) ⇒ hộp
  20 m chỉ chứa cụm trẻ hơn `20/d_step` scan; xác suất sống đến tuổi k đã nằm trong `p^k`
  (prune xác suất, QĐ12) — **không** thêm cap `4T` (cap làm lệch 1,2 % @50).
- Hai chế độ tự chuyển: @50 km/h trail (2,8 m) < hộp ⇒ `K_box ≈ K_full` (giới hạn tuổi thọ,
  rate không đổi 3,56/scan); @≥100 km/h hộp đầy trước ⇒ `K_box < K_full` (giới hạn quá cảnh).
- Công thức hình học thuần của paper (`L/d_step`, không tính chết mũ) chỉ đúng chế độ sau —
  @50 km/h sẽ sai 5,7× (0,63/scan thay vì 3,56).

Bảng rate mới: **3,56 @50 (không đổi) · 5,89 @100 · 6,30 @130** (mốc đo; 6 mốc giữa nội suy qua
bảng có sẵn). Hàm `visible_cluster_count_for_speed` / `cluster_count_for_speed_abs` nhân
`K_box` — tiếp tục trả đúng bảng (tồn kho hộp). `alive` toàn trail giờ LỚN HƠN bảng ở tốc độ
cao (2,0× @100, 3,5× @130) — đúng vật lý: bảng chỉ đếm 20 m đầu, plume thật kéo 44–52 m
(`roadspray-static-depth-profile.md`).

## Hệ quả

- Test cập nhật theo ngữ nghĩa mới: `test_plume_cluster_budget` (ngân sách trail =
  `rate × K_full × spawn_scale`, dung sai ±15 %), `test_spawn_rate_is_consistent_*` (đóng bằng
  `K_box`), `test_rate_is_closed_*` (đóng bằng `K_box`), `test_plume_lifetime` (wfh 0,001 mm
  @130 → 15), `test_plume_substeps` (target = ngân sách trail, lớp golf).
- Bảng 7b trong `generator-vs-spray.md` (tỉ lệ sinh/thật 0,15–0,36× @≥90) cần đọc lại: phần
  thiếu hụt ở tầng stock là do lệch thước này; phần còn lại (~0,3–0,5×) thuộc tầng toán tử
  DBSCAN/occlusion — cần đo lại sau khi generator chạy với rate mới.
- Khuyến cáo cũ §5.3 của doc đó ("nhân spawn_scale không sửa được tốc độ cao") đứng trên
  K sai — với `K_box`, stock trong hộp tỉ lệ tuyến tính với rate.
- NuScenes stateless đang chạy dở ở worktree khác dùng config cũ — cần đánh giá lại khi hợp nhất.

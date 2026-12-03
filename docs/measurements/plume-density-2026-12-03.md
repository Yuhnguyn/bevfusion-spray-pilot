# Mật độ plume: đo lại 2026-12-03

Thay thế mọi con số mật độ trong `plume-a3-diagnosis.md`. File đó có **hai bảng
mâu thuẫn** (`masked đ/frame` ở §7.5 và `đích T4-final` ở §7.6) và không nói
bảng nào dùng. Mọi trích dẫn từ đó đã bị rút khỏi các kết luận.

Ba phép đo dưới đây chạy được trên máy, không cần GPU, không cần Kaggle.

## 1. Cache plume nuScenes (artifact arm B đã train)

Nguồn: `~/.hermes/drafts/spray-pilot/prep_npz/npz/f01.npz`
(tải từ kernel `bevfusion-prepare-nuscenes-infos-and-plume-cache`, keys
`tokens`/`offsets`/`points`).

```
frame                  323
tổng điểm plume       2518
frame có plume         143 / 323  = 44,3 %
điểm/frame (có plume)  mean 17,61 · p50 11 · p90 46 · max 98
điểm/frame (tất cả)    7,80
```

## 2. Ground truth RoadSpray (nhãn tay, lớp 2 = spray)

Nguồn: `data/SemanticSprayDataset/{Crafter,Golf}_dynamic`, đọc
`velodyne/*.bin` + `labels/*.label` (uint32, mỗi điểm một nhãn).

```
Crafter_dynamic   8930 frame   mean 475,2 · p50 146 · p90 1460 · max 5135
Golf_dynamic      8489 frame   mean 267,1 · p50 108 · p90  797 · max 2256
```

Lớp 2 chiếm 2,60 % (Crafter) và 1,44 % (Golf) tổng điểm. Tính cả lớp 1:
799,1 và 427,3 điểm/frame.

## 3. Generator của mình, chạy trên chính RoadSpray

Nguồn: `scripts/smoke_sspp_paperpath.py` — đúng chuỗi paper
(clean → wet ground → stateful clusters → raycast), beam table VLP-32C.

```
scenes 4 · frames 40 · total_det 5044
det/frame   54 .. 219   (trung bình 126)
alive       22 .. 29 cụm/frame
```

## Kết luận

```
cache nuScenes / generator      =  14,0 %
cache nuScenes / Crafter thật   =   3,7 %
```

Generator **không** hỏng: chạy trên dữ liệu thật cho 126 det/frame, cùng bậc
với ground truth 475 (khác biệt giải thích được bằng beam table VLP-32C so với
HDL-32E của RoadSpray và mật độ cảnh).

Cache nuScenes thấp hơn generator **7×**. Cùng một `inject_plume_stateful`,
cùng `PlumeConfig`, nên khác biệt nằm ở **đầu vào**, không ở generator.

## Giả thuyết còn mở

1. `substeps=5` — nuScenes keyframe dài 0,5 s; prepare kernel khai
   `SUBSTEPS = 5` (`kaggle/prepare_nuscenes/main.py:59`). Nếu lần chạy thật
   dùng ít hơn, cụm tan nhanh hơn ~5× và mật độ sụp đúng cỡ này.
2. `load_nuscenes_beam_table()` (32 elevation, −30,67°..+10,66°, 36 064 beam)
   so với VLP-32C của harness (−25°..+15°). Cần đo riêng.
3. `road_z_m = −1,84` cố định cho mọi frame — bộ lọc
   `dist·sin(elev) > road_z_m` có thể cắt nhiều hơn trên địa hình Mini.

Chưa cái nào được xác nhận. Muốn tách biến thì phải chạy lại prepare trên
Kaggle với từng biến đổi riêng — LiDAR nuScenes không có ở máy.

## Hệ quả cho arm B

Arm B đã train trên augmentation 17,6 điểm/frame = 0,0072 % tín hiệu. Δ(A,B)
từ hai checkpoint hiện có sẽ không phân định được "augmentation vô dụng" với
"augmentation quá nhỏ". Cần sửa đầu vào rồi train lại, hoặc chuyển sang SSPP
làm thước đo như plan đã định.

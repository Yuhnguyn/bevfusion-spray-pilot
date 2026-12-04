# Generator vs spray thật @ cự ly 50 m — Crafter, 9 tốc độ

> ⚠️ **Tài liệu lịch sử — không còn là trạng thái hiện tại (2026-12-04).**
> Bảng dưới đây đo bằng **bảng rate trộn itr** trước ADR-0009, chưa có radius cap.
> Hiện tại: 50/60 lấy paper Fig. 4, 70–110 từ 26–30 m `itr=1`, 120/130 mô hình,
> radius cap 1,937 m. Xem ADR-0009 + `docs/measurements/gen-vs-real-18-38.md` §8.9.
> Không dùng các số dưới đây để so trực tiếp Fig. 11b (paper đo ở 50 m; pipeline
> này chưa tái lập được — xem caveat bên dưới).
>
> **2026-12-04:** bảng dưới dùng hộp **20 m**, cắt cụt vệt ở cự ly 50 m.
> Đo lại với **hộp 50 m** ở `docs/measurements/gen-vs-real-at-50m-box50.md`.

Ngày: 2026-12-03 · Cửa sổ: car centre 45–55 m · itr_after_water = 1 (khớp wfh = 1,0 mm vế sinh) · Δ = 1,0 m · hộp 20 m sau đuôi, rộng 3,4 m, cao (0,15; 1,5] m · cùng toán tử hai vế (DBSCAN góc 0,7°/minPts 3).

| km/h | cụm/frame thật | cụm/frame sinh | det/frame thật | det/frame sinh | tỉ lệ cpf sinh/thật | frame thật (bag) |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 1.33 [1.00; 2.00] | 1.46 [1.02; 1.98] | 45.4 [39.1; 50.5] | 15.7 [8.1; 23.1] | 1.10× | 24 (3) |
| 60 | 1.89 [1.17; 2.67] | 1.56 [0.62; 2.28] | 44.1 [30.7; 58.5] | 13.9 [8.6; 18.0] | 0.83× | 18 (3) |
| 70 | 2.73 [2.20; 3.40] | 2.23 [1.30; 2.96] | 60.1 [55.8; 64.8] | 26.4 [19.0; 40.2] | 0.81× | 15 (3) |
| 80 | 3.47 [2.20; 5.40] | 3.38 [2.50; 4.29] | 46.7 [29.2; 60.4] | 35.1 [20.3; 51.3] | 0.97× | 15 (3) |
| 90 | 2.92 [2.50; 3.25] | 4.88 [3.04; 7.71] | 48.8 [45.2; 51.8] | 54.2 [33.8; 84.9] | 1.67× | 12 (3) |
| 100 | 2.44 [1.00; 4.33] | 6.54 [1.58; 10.98] | 41.4 [20.0; 62.7] | 75.7 [30.6; 111.5] | 2.68× | 9 (3) |
| 110 | 2.60 [0.75; 5.00] | 6.58 [4.62; 8.77] | 45.2 [28.8; 58.0] | 74.7 [55.2; 102.0] | 2.53× | 10 (3) |
| 120 | 1.00 [0.67; 1.50] | 7.62 [4.68; 11.26] | 35.6 [26.7; 49.0] | 90.7 [71.4; 106.7] | 7.62× | 8 (3) |
| 130 | 2.38 [2.00; 3.00] | 7.00 [3.02; 9.91] | 46.4 [37.5; 58.7] | 91.0 [57.9; 115.7] | 2.95× | 8 (3) |

## Caveat

1. **Mẫu mỏng**: cửa sổ 45–55 m chỉ có 8–24 frame thật/tốc độ (3 bag receding itr=1/tốc độ); sinh 8 seed/frame ⇒ CI95 rộng.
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
  scripts/measure_gen_50m.py --window 45,55 \
  --out .scratch/roadspray-cal/tmp/gen_50m.json
# aggregate + chart:
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
  scripts/plot_gen_vs_real_50m.py --window 45,55 \
  --gen .scratch/roadspray-cal/tmp/gen_50m.json --out-md docs/measurements/gen-vs-real-at-50m.md --out-png docs/measurements/gen-vs-real-at-50m.png
```

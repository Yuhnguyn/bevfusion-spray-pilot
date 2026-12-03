# Generator vs spray thật @ cự ly 50 m — Crafter, 9 tốc độ

Ngày: 2026-12-03 · Cửa sổ: car centre 45–55 m · itr_after_water = 1 (khớp wfh = 1,0 mm vế sinh) · Δ = 1,0 m · hộp 20 m sau đuôi, rộng 3,4 m, cao (0,15; 1,5] m · cùng toán tử hai vế (DBSCAN góc 0,7°/minPts 3).

| km/h | cụm/frame thật | cụm/frame sinh | det/frame thật | det/frame sinh | tỉ lệ cpf sinh/thật | frame thật (bag) |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 1.33 [1.00; 2.00] | 1.45 [0.93; 1.83] | 45.4 [39.1; 50.5] | 15.8 [8.2; 22.6] | 1.08× | 24 (3) |
| 60 | 1.89 [1.17; 2.67] | 1.44 [0.42; 2.83] | 44.1 [30.7; 58.5] | 19.6 [6.6; 31.8] | 0.76× | 18 (3) |
| 70 | 2.73 [2.20; 3.40] | 1.95 [1.20; 3.56] | 60.1 [55.8; 64.8] | 20.1 [9.9; 35.2] | 0.71× | 15 (3) |
| 80 | 3.47 [2.20; 5.40] | 2.75 [1.83; 3.73] | 46.7 [29.2; 60.4] | 32.0 [18.0; 49.8] | 0.79× | 15 (3) |
| 90 | 2.69 [2.50; 3.00] | 3.19 [2.29; 3.91] | 45.0 [41.4; 49.2] | 33.9 [27.6; 42.3] | 1.18× | 13 (3) |
| 100 | 2.44 [1.00; 4.33] | 3.29 [1.45; 4.94] | 41.4 [20.0; 62.7] | 39.7 [26.3; 61.2] | 1.35× | 9 (3) |
| 110 | 2.60 [0.75; 5.00] | 2.58 [1.33; 4.16] | 45.2 [28.8; 58.0] | 24.0 [17.1; 31.6] | 0.99× | 10 (3) |
| 120 | 1.00 [0.67; 1.50] | 2.54 [0.78; 3.94] | 35.6 [26.7; 49.0] | 32.1 [12.9; 52.5] | 2.54× | 8 (3) |
| 130 | 2.38 [2.00; 3.00] | 1.88 [0.09; 4.24] | 46.4 [37.5; 58.7] | 26.2 [10.7; 53.5] | 0.79× | 8 (3) |

## Caveat

1. **Mẫu mỏng**: cửa sổ 45–55 m chỉ có 8–24 frame thật/tốc độ (3 bag receding itr=1/tốc độ); sinh 8 seed × 2–10 frame/tốc độ ⇒ CI95 rộng hơn bảng 18–38 m (9 bag, 25–69 frame).
2. **Độ phân giải góc**: DBSCAN 0,7° @50 m ≈ 0,61 m ngang (vs 0,24 m @20 m) + mật độ điểm giảm theo r² ⇒ cụm dễ gộp/rớt minPts — ảnh hưởng **cả hai vế như nhau** (cùng toán tử).
3. **Kịch bản**: thật = ego đỗ, xe chạy qua (plume nhìn từ sau/bên); sinh = static QĐ14 tương đương hình học (ego đứng yên, xe rời xa).

## Tái lập

```bash
# vế thật (~13 phút):
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
  scripts/roadspray_static_plume_box.py --zip <Crafter_static.zip> \
  --xlsx <meta_data_measurement.xlsx> --meta <meta_data_dataset.json> \
  --out .scratch/roadspray-cal/tmp/plume_crafter_v7_50m.jsonl
# vế sinh (~10–30 phút):
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
  scripts/measure_gen_50m.py
# aggregate + chart:
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
  scripts/plot_gen_vs_real_50m.py
```

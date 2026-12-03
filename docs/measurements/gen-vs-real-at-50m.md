# Generator vs spray thật @ cự ly 50 m — Crafter, 9 tốc độ

Ngày: 2026-12-03 · Cửa sổ: car centre 45–55 m · Δ = 1,0 m · hộp 20 m sau đuôi, rộng 3,4 m, cao (0,15; 1,5] m · cùng toán tử hai vế (DBSCAN góc 0,7°/minPts 3).

| km/h | cụm/frame thật | cụm/frame sinh | det/frame thật | det/frame sinh | tỉ lệ cpf sinh/thật | frame thật (bag) |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 1.33 [1.00; 1.66] | 1.45 [0.93; 1.83] | 44.3 [40.9; 47.3] | 15.8 [8.2; 22.6] | 1.08× | 69 (9) |
| 60 | 1.64 [1.39; 1.95] | 1.44 [0.42; 2.83] | 45.7 [39.2; 51.5] | 19.6 [6.6; 31.8] | 0.88× | 55 (9) |
| 70 | 1.87 [1.27; 2.41] | 1.95 [1.20; 3.56] | 45.7 [35.6; 54.1] | 20.1 [9.9; 35.2] | 1.04× | 46 (9) |
| 80 | 2.68 [1.95; 3.50] | 2.75 [1.83; 3.73] | 47.4 [38.3; 55.8] | 32.0 [18.0; 49.8] | 1.03× | 44 (9) |
| 90 | 2.49 [2.03; 2.86] | 3.19 [2.29; 3.91] | 48.2 [44.1; 53.8] | 33.9 [27.6; 42.3] | 1.28× | 37 (9) |
| 100 | 2.58 [1.96; 3.22] | 3.29 [1.45; 4.94] | 51.2 [42.6; 57.6] | 39.7 [26.3; 61.2] | 1.28× | 31 (9) |
| 110 | 3.14 [2.03; 4.33] | 2.58 [1.33; 4.16] | 53.9 [44.9; 63.7] | 24.0 [17.1; 31.6] | 0.82× | 29 (9) |
| 120 | 3.46 [2.04; 4.93] | 2.54 [0.78; 3.94] | 59.0 [45.9; 72.0] | 32.1 [12.9; 52.5] | 0.73× | 26 (9) |
| 130 | 3.04 [2.50; 3.78] | 1.88 [0.09; 4.24] | 51.5 [45.3; 58.5] | 26.2 [10.7; 53.5] | 0.62× | 25 (9) |

## Caveat

1. **Mẫu mỏng**: cửa sổ 45–55 m chỉ có 25–69 frame thật/tốc độ (9 bag receding); sinh 8 seed × 2–10 frame/tốc độ ⇒ CI95 rộng hơn bảng 18–38 m.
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

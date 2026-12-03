# Generator vs spray thật @ cửa sổ cal 18–38 m — Crafter, 9 tốc độ (rate mới ADR-0008)

Ngày: 2026-12-03 · Cửa sổ: car centre 18–38 m · itr_after_water = 1 (khớp wfh = 1,0 mm vế sinh) · Δ = 1,0 m · hộp 20 m sau đuôi, rộng 3,4 m, cao (0,15; 1,5] m · cùng toán tử hai vế (DBSCAN góc 0,7°/minPts 3).

| km/h | cụm/frame thật | cụm/frame sinh | det/frame thật | det/frame sinh | tỉ lệ cpf sinh/thật | frame thật (bag) |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 10.22 [5.75; 14.47] | 3.12 [2.78; 3.56] | 260.7 [213.9; 307.2] | 54.6 [42.0; 81.9] | 0.31× | 46 (3) |
| 60 | 23.79 [21.15; 25.62] | 4.77 [3.26; 7.53] | 352.2 [329.7; 371.6] | 66.2 [48.4; 97.7] | 0.20× | 38 (3) |
| 70 | 30.57 [21.67; 36.89] | 6.10 [3.21; 9.50] | 443.2 [348.8; 497.6] | 100.1 [66.5; 147.3] | 0.20× | 28 (3) |
| 80 | 37.59 [37.00; 38.43] | 7.73 [4.64; 10.65] | 458.5 [441.7; 472.0] | 119.4 [56.2; 196.3] | 0.21× | 22 (3) |
| 90 | 36.04 [26.75; 42.14] | 8.88 [6.60; 10.88] | 462.2 [369.2; 537.9] | 160.8 [79.5; 221.9] | 0.25× | 23 (3) |
| 100 | 37.23 [33.67; 40.70] | 11.38 [7.21; 16.08] | 590.9 [460.5; 658.1] | 186.8 [133.9; 231.7] | 0.31× | 22 (3) |
| 110 | 43.00 [33.80; 55.62] | 11.62 [8.84; 13.72] | 630.6 [499.4; 772.0] | 197.0 [124.8; 293.6] | 0.27× | 19 (3) |
| 120 | 20.86 [10.75; 25.40] | 12.82 [11.07; 15.70] | 371.4 [219.8; 474.2] | 230.2 [195.9; 290.4] | 0.61× | 14 (3) |
| 130 | 30.38 [23.75; 37.00] | 13.88 [10.84; 18.61] | 477.9 [337.0; 598.2] | 247.6 [154.5; 358.0] | 0.46× | 13 (3) |

## Caveat

1. **Mẫu mỏng**: cửa sổ 18–38 m chỉ có 13–46 frame thật/tốc độ (3 bag receding itr=1/tốc độ); sinh 8 seed/frame ⇒ CI95 rộng.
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
  scripts/measure_gen_50m.py --window 18,38 \
  --out .scratch/roadspray-cal/tmp/gen_18_38.json
# aggregate + chart:
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
  scripts/plot_gen_vs_real_50m.py --window 18,38 \
  --gen .scratch/roadspray-cal/tmp/gen_18_38.json --out-md docs/measurements/gen-vs-real-18-38.md --out-png docs/measurements/gen-vs-real-18-38.png
```

---

# Vì sao cpf sinh vẫn thấp dù rate đã sửa — chuỗi tổn thất đo được (2026-12-03)

Câu hỏi: ngân sách cụm đã khép vòng (`rate × K_box = bảng`) nhưng cpf sinh vẫn
chỉ 0,20–0,61× thật — cụm mất ở tầng nào? Đo trực tiếp một frame bão hoà
@100 km/h (car 50 m, seed 0, cùng pipeline đo):

| Tầng | Số đo | Ghi chú |
|---|---:|---|
| Quả cầu sống (state) | **68** | đúng ngân sách `rate × K_full` = 72 ✓ — tầng sinh KHÔNG thiếu |
| Tia chạm cầu | 554 | 54.750 tia VLP-32C; cầu bán kính ~0,3 m @50 m chặn ~6 tia/cầu |
| Qua `P_det` → detections | **91–116** | `P_det ≈ 0,16` — chỉ ~16 % điểm chạm được giữ |
| Điểm mỗi cầu | **~1,3** | ✗ **dưới `minPts = 3`** của DBSCAN |
| Cụm DBSCAN đếm được | 11,4 | chỉ những cầu đậm/giáp nhau sống sót qua ngưỡng |

Đối chiếu vế thật: **590,9 det/frame ÷ 37,23 cụm = 15,9 det/cụm** — khớp paper
(14,3). Nghĩa là spray thật đậm ~10× ở tầng điểm; vế sinh thì 2/3 số cầu
**vô hình với detector** (không đủ 3 điểm ⇒ DBSCAN xếp vào noise).

## Kết luận

- **Generator KHÔNG sinh thiếu cụm** — sửa rate (ADR-0008) đã đúng; bấm
  `spawn_scale` tiếp sẽ vô ích: cầu thêm cũng chỉ ~1,3 det/cầu, vẫn dưới
  minPts.
- **Lever tiếp theo là tầng raycast**: nâng `P_det0` (~0,16 → ~0,5) hoặc bán
  kính cầu — đưa det/cụm về ~4–5, khi đó cpf sinh sẽ tiến về thật. Căn cứ đo
  P_det hiện tại: `docs/measurements/pdet-vs-range.md` (mức hiện tại được
  hiệu chỉnh theo tiêu chí khác, không phải theo det/cụm).

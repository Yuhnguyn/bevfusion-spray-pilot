# Generator vs spray thật @ 50 m — hộp 50 m (Crafter, static, 9 tốc độ)

Ngày: 2026-12-04 · Cửa sổ: car centre 45–55 m · hộp **50 m** sau mặt đuôi, rộng
3,4 m, cao (0,15; 1,5] m · ego đỗ · `itr_after_water = 1` · DBSCAN góc
`eps = 0,7°`, `minPts = 3`, elevation snap `0,333°`.

## Vì sao đổi từ hộp 20 m sang hộp 50 m

Paper A đo Fig. 11b ở **object distance 50 m**, ego đỗ, đếm cụm trong
“spray filter region behind the vehicle”. Paper **không ghi kích thước vùng**;
Fig. 3b chỉ vẽ vùng dài cỡ 2–3 lần chiều dài xe và ghi rõ *không theo tỉ lệ*.
Ở 50 m, vệt spray kéo từ đuôi xe về phía ego gần 50 m, nên hộp 20 m **cắt cụt
plume**: đo thử 3 bag @100 km/h cho 1,1 cụm/frame và 41 det/frame, trong khi
hộp 50 m cho 11,3 cụm/frame và 276 det/frame.

Hộp 50 m là bản gần nhất với “toàn bộ vệt nhìn thấy” trong dữ liệu static.
Không có nghĩa là tái lập tuyệt đối Fig. 11b: paper đếm trên toàn điểm trong
vùng (không lọc residual như repo), và vùng paper không có kích thước công bố.

## Cách đo

- **Thật**: `Crafter_static.zip`, bag receding, `itr_after_water = 1`,
  `45 ≤ car_range ≤ 55 m`, frame có `n_behind ≥ 1`; hộp 50 m sau mặt đuôi.
- **Sinh**: cùng kịch bản static (ego đỗ, xe chạy ra xa), 8 seed × 9 tốc độ,
  `production_table()` 54.750 tia, `wfh = 1,0 mm`, hộp 50 m neo theo `car_x`.
- **CI95**: thật = bootstrap mức bag (B = 2000, seed 42); sinh = percentile
  2,5–97,5 trên mean từng seed.
- Không sửa `spray/`; không tune tham số generator.

## Kết quả

| km/h | cụm/frame thật | sinh | tỉ | det/frame thật | sinh | tỉ | paper cụm |
|---:|---|---:|---:|---:|---:|---:|---:|
| 50 | 1.00 [1.00; 1.00] | 0.00 [0.00; 0.00] | 0.00× | 45.4 [39.1; 50.5] | 0.0 [0.0; 0.0] | 0.00× |  |
| 60 | 1.44 [1.33; 1.67] | 0.98 [0.53; 1.33] | 0.68× | 48.9 [35.5; 60.0] | 14.7 [6.4; 32.7] | 0.30× |  |
| 70 | 3.13 [1.40; 4.80] | 1.15 [1.00; 1.53] | 0.37× | 95.3 [61.2; 129.0] | 44.8 [36.6; 59.1] | 0.47× |  |
| 80 | 5.00 [4.40; 5.40] | 1.10 [1.00; 1.20] | 0.22× | 123.0 [86.4; 149.4] | 58.9 [42.7; 74.2] | 0.48× | 20 |
| 90 | 6.54 [5.25; 8.60] | 1.06 [1.00; 1.25] | 0.16× | 176.0 [123.5; 233.8] | 75.2 [59.4; 99.4] | 0.43× |  |
| 100 | 11.22 [10.00; 12.00] | 1.08 [1.00; 1.33] | 0.10× | 275.8 [241.7; 317.0] | 84.1 [65.2; 116.3] | 0.30× | 43 |
| 110 | 13.20 [11.67; 14.67] | 1.12 [1.00; 1.33] | 0.09× | 408.7 [319.2; 573.0] | 108.2 [74.7; 144.7] | 0.26× |  |
| 120 | 11.88 [6.00; 17.50] | 1.04 [1.00; 1.27] | 0.09× | 320.4 [138.7; 524.5] | 146.7 [93.3; 188.2] | 0.46× |  |
| 130 | 16.00 [14.67; 17.50] | 1.06 [1.00; 1.41] | 0.07× | 417.8 [237.3; 632.3] | 141.6 [107.9; 168.3] | 0.34× | 70 |

**Đọc bảng.**

- **Vế thật tăng đúng theo tốc độ** khi hộp đủ dài: cụm/frame 1,00 → 16,00 và
  det/frame 45 → 418 (50 → 130 km/h). Hộp 20 m cũ chỉ thấy 1–3 cụm và det ~45
  vì cắt cụt vệt.
- **Generator không ngoại suy được**: cụm/frame ~1,0 ở mọi tốc độ vì DBSCAN
  trên toàn hộp 50 m gộp cả vệt thành một chuỗi; det/frame 0 → 142. @100 km/h:
  thật 11,22 cụm / 275,8 det · sinh 1,08 / 84,1 · paper 43 / 1.000.
- **Vẫn thấp hơn paper 3–4× ở vế thật** dù đã dùng hộp 50 m: paper không công
  bố kích thước vùng, và repo lọc residual + hộp rộng 3,4 m (paper có thể rộng
  hơn). Vì vậy 50 m chỉ dùng để **chẩn đoán**, không làm target.


## Caveat

1. Mẫu mỏng: 3 bag/tốc độ, 8–24 frame/tốc độ ở cửa sổ 45–55 m ⇒ CI rộng.
2. Paper đếm **toàn điểm** trong vùng; repo lọc residual/background và bỏ điểm
   thấp hơn mặt đường 0,15 m ⇒ vế thật có thể thấp hơn paper.
3. Paper không công bố kích thước spray filter region; hộp 50 m là `[CHỌN]`
   của repo, không phải con số của paper.
4. Paper Fig. 11b: **20 / 43 / 70 cụm** ở **80 / 100 / 130 km/h** (đo, mặt
   đường ướt đẫm). Dùng làm mốc tham chiếu, không phải target calibration.

## Tái lập

```bash
# vế thật, hộp 50 m (~25 phút)
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python - <<'PY'
import scripts.roadspray_static_plume_box as m
m.BOX_LENGTHS_M = (50.0,)
m.MAX_BOX_LENGTH_M = 50.0
m.SLICE_WIDTHS_M = (50.0,)
import sys
sys.argv = ["x", "--zip", "data/roadspray/Crafter_static.zip",
            "--out", ".scratch/roadspray-cal/tmp/plume_crafter_v8_box50.jsonl"]
m.main()
PY

# vế sinh, hộp 50 m (~10–30 phút)
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python - <<'PY'
import scripts.measure_gen_50m as g
import sys
g.BOX_LENGTH_M = 50.0
g.SLICE_WIDTH_M = 50.0
sys.argv = ["x", "--out", ".scratch/roadspray-cal/tmp/gen_50m_box50.json"]
g.main()
PY
```

## Fig. 10 — một scan thật vs mô phỏng (100 km/h, ~40 m)

Ảnh trong deck: `.scratch/spray-presentation/fig10-static-100kmh-40m.png`.

- Bag: `Crafter_static/2021-09-09-11-23-21_0.bag`, `itr=1`, frame 28, car centre
  **40,6 m**.
- Trái: scan thật. Phải: cùng nền tĩnh + plume generator warm-start 20 frame
  (ngoại suy lùi từ ~12 m), raycast 54.750 tia (30 ring) → **216 det**.
- Panel phải không giữ spray thật trong hộp sau đuôi; chỉ giữ nền tĩnh và
  plume sinh. Panel trái chỉ tô cam spray trong hộp 20 m sau đuôi; điểm
  0–10 m là thân ego/ground nên để xanh, không phải spray.
- Tái lập: `python scripts/visualize_static_fig10.py`.

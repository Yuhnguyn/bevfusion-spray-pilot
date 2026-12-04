# Generator vs spray thật — vì sao vế sinh ít và PHẲNG cụm/frame (2026-11-30)

> ⚠️ **Lịch sử (2026-11-30):** dùng bảng rate **trộn itr** và cửa sổ 18–38 m; đã
> bị ADR-0009 thay. Bảng hiện tại: 50/60 paper Fig. 4, 70–110 26–30 m `itr=1`,
> 120/130 mô hình, radius cap 1,937 m. Xem
> `docs/measurements/gen-vs-real-18-38.md` §8.9.

Người đo: agent (phiên 2026-11-30), yêu cầu của lead sau bảng **7b** — Mở rộng đủ
9 tốc độ với `Δ = d_step` chính xác (đo 2026-11-29).

Nguồn:
- **Thật**: 81 bag receding `Crafter_static`, đo bằng
  `scripts/roadspray_static_plume_box.py` với `--slice-widths` gồm 9 giá trị
  `d_step = |v|·0,1 s` chính xác (1,389…3,611 m) + 1,5/2,5/4,0 để kiểm chéo
  → `.scratch/roadspray-cal/tmp/plume_crafter_v6_dstep.jsonl` (đo 2026-11-29).
- **Sinh**: 8 seed × 9 tốc độ, cùng logic/seed với §3 của báo cáo 7b
  → `.scratch/tmp/features_delta_dstep_gen9.json` (đo 2026-11-29, đã mất theo
  `.gitignore` — chạy lại được từ harness).
- **Chẩn đoán của doc này**: mô phỏng `PlumeState` bão hoà bằng chính các module
  repo, đo từng tầng tổn thất `[ĐO-sim]` — script `.scratch/tmp/diag_cpf_stages.py`
  và `.scratch/tmp/diag_death_position.py`.

Nhãn: `[ĐO]` đo trên dữ liệu thật · `[ĐO-sim]` đo trên mô phỏng `PlumeState` ·
`[PAPER]` paper nói · `[CHỌN]` tự chọn.

---

## 1. Hiện tượng cần giải thích

Bảng 7b (Δ = `d_step = |v|·0,1 s` chính xác, cửa sổ cal 18–38 m):

| km/h | thật | sinh | CI95 (sinh) | tỉ lệ |
|---:|---:|---:|---|---:|
| 50 | 8,15 | 2,93 | [2,47; 3,39] | 0,36× |
| 60 | 15,67 | 4,12 | [3,17; 5,43] | 0,26× |
| 70 | 21,47 | 4,36 | [3,67; 5,04] | 0,20× |
| 80 | 27,50 | 4,61 | [3,75; 5,38] | 0,17× |
| 90 | 24,86 | 5,02 | [4,21; 6,05] | 0,20× |
| 100 | 24,71 | 5,44 | [4,79; 6,12] | 0,22× |
| 110 | 27,25 | 3,96 | [3,50; 4,33] | 0,15× |
| 120 | 18,36 | 4,28 | [3,38; 5,28] | 0,23× |
| 130 | 18,92 | 4,28 | [4,03; 4,50] | 0,23× |

Hai câu hỏi: (a) vì sao **thấp** hơn thật 3–7×; (b) vì sao **phẳng** trong khi
lý thuyết paper bảo số cụm tăng theo tốc độ?

## 2. Tách tầng tổn thất — cụm mất ở đâu? `[ĐO-sim]`

Mô phỏng `PlumeState` ở trạng thái bão hoà (warm start 400 chu kỳ, hệ xe —
tương đương hình học static ego-đỗ/xe-rời-xa ở rear = 28 m giữa cửa sổ
18–38 m), đo cụm qua TỪNG tầng:

| km/h | đích bảng | rate /chu kỳ | alive tổng | **sống trong hộp 20 m** | cpf Δ=1,0 | cpf Δ=d_step |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 9,0 | 3,56 | 9,2 | **9,0** | 2,6 | 2,5 |
| 60 | 14,4 | 3,19 | 14,1 | 13,0 | 4,7 | 3,5 |
| 70 | 19,8 | 3,04 | 17,7 | 15,9 | 6,3 | 6,2 |
| 80 | 25,1 | 2,95 | 24,6 | **17,5** | 7,0 | 6,4 |
| 90 | 30,5 | 2,90 | 28,5 | **18,5** | 12,0 | 10,6 |
| 100 | 35,9 | 2,87 | 31,6 | **17,5** | 8,1 | 7,6 |
| 110 | 34,9 | 2,41 | 28,5 | **14,8** | 14,8 | 12,8 |
| 120 | 34,0 | 2,06 | 24,9 | **11,1** | 9,1 | 6,9 |
| 130 | 33,1 | 1,79 | 22,1 | **9,4** | 6,9 | 5,9 |

Đọc bảng:

- **Tầng sinh KHÔNG thiếu** ở 50–80 km/h: `alive tổng` khớp bảng đích
  (9,2/9,0 @50; 24,6/25,1 @80). Stateful accumulation hoạt động.
- Mất mát lớn nằm **sau** tầng sinh: sống-trong-hộp 20 m sụp ở ≥90 km/h
  (18,5/17,5/14,8/11,1/9,4 thay vì 30,5–35,9), và toán tử DBSCAN gộp tiếp.

## 3. Tầng 2 kỹ: trần quá cảnh — cụm chết NGOÀI hộp 20 m

### 3.1 Cơ chế chuyển động

Cụm sinh ngay sau đuôi xe mang **vận tốc mặt đất = vận tốc xe**; drag
`C = −0,15 [PAPER]` triệt tiêu nó: `v(t) = w + (v₀−w)/(1 + 0,15·(v₀−w)·t)`
(với gió `w = 2 m/s`). @100 km/h: 27,8 → 13,9 m/s chỉ sau **0,26 s**.

Trong hệ xe, hộp đo 20 m gắn vào đuôi xe, còn cụm — sau khi drag giết vận tốc
riêng — gần như **đứng yên trên đường** trong khi xe lùi ra xa. Khoảng cách
cụm↔đuôi xe tại lúc chết ≈ `v·T − ∫v_cluster dt`, tăng từ ~1 m @50 lên hàng
chục m @130.

### 3.2 Đo vế chết của từng cụm (bão hoà, wfh = 1 mm)

| km/h | T (s) | v·T (m) | chết cách đuôi p10 / p50 / p90 (m) | % chết <5 m | **% chết NGOÀI hộp 20 m** |
|---:|---:|---:|---:|---:|---:|
| 50 | 0,20 | 2,8 | 0,6 / **1,5** / 3,7 | **95 %** | 0 % |
| 60 | 0,40 | 6,7 | 1,0 / 2,7 / 9,0 | 73 % | 1 % |
| 70 | 0,60 | 11,7 | 1,5 / 5,9 / 19,0 | 45 % | 9 % |
| 80 | 0,80 | 17,8 | 2,1 / 8,4 / 32,8 | 35 % | 21 % |
| 90 | 1,00 | 25,0 | 3,0 / 12,2 / 42,3 | 22 % | **31 %** |
| 100 | 1,20 | 33,3 | 3,5 / 15,7 / 61,3 | 17 % | **43 %** |
| 110 | 1,40 | 42,8 | 4,7 / 23,0 / 83,6 | 11 % | **55 %** |
| 120 | 1,60 | 53,3 | 5,9 / 31,5 / 104,5 | 8 % | **65 %** |
| 130 | 1,80 | 65,0 | 7,1 / **38,1** / 136,2 | 5 % | **71 %** |

Ba điều đọc được:

1. **Tuổi chết đúng luật mũ** — median tuổi chết = `T·ln2` (0,10 s @50 khi
   T = 0,2; 1,20 s @130 khi T = 1,8) ✓ — `prune()` hoạt động đúng paper
   Eq. 1. Tổn thất KHÔNG nằm ở tầng xác suất tan.
2. **Không có ngưỡng gắt ở 80–90 km/h — có một cái RÒ RỂ dần.** Phần trăm cụm
   chết ngoài hộp tăng liên tục 0 → 1 → 9 → 21 → 31 → 43 → 55 → 65 → 71 %.
   Phân bố khoảng cách chết rất rộng (p90 @80 = 32,8 m dù trung bình
   v·T = 17,8 m) vì tuổi chết là mũ × vận tốc có spread. Ngay cả @80 — nơi
   `v·T = 17,8 < 20` — vẫn 21 % cụm chết ngoài hộp.
3. **Đầu thấp bị ép theo chiều ngược lại:** @50, 95 % cụm chết trong 5 m đầu
   hộp (median 1,5 m) — mặt trái của cùng cơ chế: `T = 0,2 s [CODE]` quá ngắn
   (thật đòi ~1,0 s — HANDOFF §1.1), nên toàn bộ cụm sống nhồi vào 1–2 lát cắt
   đầu hộp.

### 3.3 Mô hình tối giản khớp số đo

Số cụm sống trong hộp xấp xỉ `rate × min(K, chu kỳ quá cảnh)` với
`chu kỳ quá cảnh = 20/(v·Δt)`:

| km/h | K | chu kỳ quá cảnh | min | dự đoán `rate×min` | đo in-box (sim) |
|---:|---:|---:|---:|---:|---:|
| 50 | 2,54 | 14,4 | 2,54 (K chặn) | 9,0 | 9,0 |
| 70 | 6,51 | 10,3 | 6,51 (K chặn) | 19,8 | 15,9 |
| 90 | 10,51 | 8,0 | 8,0 (hộp chặn) | 23,2 | 18,5 |
| 110 | 14,51 | 6,5 | 6,5 (hộp chặn) | 15,7 | 14,8 |
| 130 | 18,50 | 5,5 | 5,5 (hộp chặn) | 9,9 | 9,4 |

Từ ~110 km/h trở lên mô hình tối giản khớp gần tuyệt đối. Phần chênh ở
70–100 là do rò rỉ bắt đầu từ 70–80 km/h chứ không đợi 90 (phân bố tuổi chết
là mũ × vận tốc có spread — p90 @80 = 32,8 m dù trung bình v·T = 17,8 m).

## 4. Trả lời câu hỏi lý thuyết — "paper nói số cụm tăng theo tốc độ"

**Đúng cơ chế, sai điều kiện biên.** Theo paper: `N_visible = rate × K` với
rate phẳng (~2,5–4,1/chu kỳ, suy từ Fig. 11b) và `K` tăng theo tốc độ qua
`T`. Repo cài **đúng** cơ chế đó (`rate = visible/K`), và ở trạng thái bão
hoà `alive tổng` đạt gần bảng (9,2/9,0 @50; 24,6/25,1 @80).

Nhưng `K` chỉ tích luỹ được khi cụm **ở lại trong vùng đo suốt đời**. Hộp 20 m
chỉ giữ cụm trẻ hơn `20/v` giây; từ ~90 km/h trở lên `20/v < T` ⇒ tăng tốc độ
chỉ đẩy chỗ cụm chết ra xa ngoài hộp, không thêm cụm nhìn thấy.

⇒ Kỳ vọng "tăng đơn điệu tới 130" cần đọc lại thành: **tăng trong miền
`v·T ≲ 20 m` (50→80–100 km/h), bão hoà rồi giảm khi `v·T > 20 m`**. Chính dữ
liệu thật của ta có hình dạng này (8,15 → đỉnh 27,50 @80 → 18,92 @130); bảng
cal nội suy tuyến tính 35,86 → 33,08 @100→130 cũng đã mã hoá sẵn cái bẻ chiều
này (3 mốc đo là 9,04/35,86/33,08).

## 5. Kết luận + hệ quả

1. **Vế sinh KHÔNG thiếu ở tầng sinh** — stateful accumulation đạt gần bảng ở
   50–80 km/h. Thiếu hụt nằm ở: (a) lifetime `[CODE]` sai ở tốc độ thấp
   (T = 0,2 s @50 vs thật ~1,0 s — limitation đã ghi ở HANDOFF §1.1, không
   sửa); (b) trần quá cảnh 20/v tại tốc độ cao; (c) gộp cụm ở tầng toán tử.
2. **Hình dáng của generator ở tầng alive-trong-hộp ĐÚNG** (đỉnh @90, giảm
   @120–130 — khớp hình thật). Vấn đề là **mức (level)**: thấp hơn thật
   ~0,3–0,5× tại tầng này.
3. **Nhân `spawn_scale` để "bù số cụm" sẽ không sửa được tốc độ cao có kiểm
   soát** — cụm sinh thêm cũng rò ra ngoài hộp đúng tỉ lệ 20/v; nó chỉ đậm
   hơn ở đầu thấp (nơi đã dư). Muốn đổi số cụm nhìn thấy ở tốc độ cao phải
   tác động vào `T` hoặc độ dài hộp — và độ dài hộp là một phần của toán tử
   đo, đổi nó là đổi cả vế thật, phải pre-register.
4. Cũng là lời giải cho "nhiễu giữa các tốc độ kề nhau" ở bảng 7b: đường thật
   không đơn điệu vì trần quá cảnh tác động dần (0 → 71 %), cộng nhiễu mẫu
   CI95 ±3–5 cụm — không phải bảng cal nội suy sai.

## 6. Hạ tầng + lệnh tái lập

```bash
CONDA_NO_PLUGINS=true env -u PYTHONPATH /opt/anaconda3/bin/python \
    .scratch/tmp/diag_cpf_stages.py         # tách tầng tổn thất (bảng §2)
CONDA_NO_PLUGINS=true env -u PYTHONPATH /opt/anaconda3/bin/python \
    .scratch/tmp/diag_death_position.py     # số phận từng cụm (bảng §2/vế chết)
```

Lưu ý: hai script nằm trong `.scratch/tmp/` (gitignored); bản trong doc này là
bản ghi duy nhất nếu thư mục bị dọn.

---

# 7. CẬP NHẬT 2026-12-03 — đo lại sau ADR-0008 (rate = cpf/K_box)

## 7.0 Phát hiện lệch thước của chính doc này

Bảng 7b ở §1 (và phép hiệu chỉnh sinh `rate = cpf/K_full` đứng sau nó) **lệch thước**:
tử số là tồn kho đếm trong **hộp 20 m**, mẫu số `K_full = 1/(1−exp(−Δt/T))` lại là
hệ số tích luỹ **full trail** `v·T` (33,3 m @100 km/h) — stock-20m ÷ K-fulltrail ⇒
rate bị nạp thấp 0,50× @100 và 0,29× @130. Chi tiết + số liệu chứng minh (cột
"sống trong hộp" §2 khớp `rate × K_box` gần tuyệt đối): `docs/adr/0008-calibration-box-factor.md`.
Kết luận §5.3 ("nhân spawn_scale không sửa được tốc độ cao") đứng trên K sai — bỏ.

## 7.1 Phép đo mới — cùng thước hai vế, itr=1

Cửa sổ cal 18–38 m, **Δ = 1,0 m** (chuẩn A3; DBSCAN 0,7°/minPts 3), hộp 20 m sau
đuôi, **itr_after_water = 1** (khớp wfh = 1,0 mm vế sinh, đúng điều kiện eval —
gộp 1/3/5 làm generator trông tốt hơn thực tế), 3 bag receding/tốc độ vế thật,
8 seed × 9 tốc độ vế sinh, **rate mới (K_box)**. **Frame hoạt động**: chỉ giữ
frame có spray (`n_behind ≥ 1`) — frame hết spray kéo cpf thật xuống theo hướng
thiện lợi cho generator; đã kiểm: itr=1 không có frame nào như vậy trong cửa sổ
(0/226 frame @18–38, 1/121 @45–55) nên bảng không đổi, filter giữ làm bảo chứng.
Đầy đủ: `docs/measurements/gen-vs-real-18-38.md` (+PNG); phiên bản cửa sổ
45–55 m: `docs/measurements/gen-vs-real-at-50m.md`.

| km/h | cpf thật | cpf sinh (Δ=1,0) | tỉ lệ | cpf sinh (Δ=d_step) | det/frame thật | det/frame sinh |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 10,22 | 3,12 | 0,31× | 3,01 | 260,7 | 54,6 |
| 60 | 23,79 | 4,77 | 0,20× | 3,95 | 352,2 | 66,2 |
| 70 | 30,57 | 6,10 | 0,20× | 4,50 | 443,2 | 100,1 |
| 80 | 37,59 | 7,73 | 0,21× | 5,34 | 458,5 | 119,4 |
| 90 | 36,04 | 8,88 | 0,25× | 5,71 | 462,2 | 160,8 |
| 100 | 37,23 | 11,38 | 0,31× | 5,21 | 590,9 | 186,8 |
| 110 | 43,00 | 11,62 | 0,27× | 5,77 | 630,6 | 197,0 |
| 120 | 20,86 | 12,82 | 0,61× | 4,70 | 371,4 | 230,2 |
| 130 | 30,38 | 13,88 | 0,46× | 5,28 | 477,9 | 247,6 |

 cpf thật @50–90 của bảng này cao hơn bảng §4 (6,0–26,7) vì cùng pipeline nhưng
itr=1 (nhiều nước hơn trung bình gộp) và hộp neo per-frame.

## 7.2 Đọc kết quả sau sửa rate

1. **Tầng ngân sách cụm ĐÃ ĐỨNG**: `alive` tổng khớp `rate × K_full` (test ngân
   sách ±15 %), và stock trong hộp khép vòng `rate × K_box = bảng` — generator
   không còn bị "bảo sinh ít" do lệch thước.
2. **Tỉ lệ cpf sinh/thật cải thiện ở tốc độ cao**: @120: 0,23× → **0,61×**;
   @130: 0,23× → **0,46×**; @100: 0,22× → 0,31×. Đúng dự đoán của việc sửa K.
3. **Phần thiếu hụt còn lại (0,2–0,5×) thuộc tầng DETECTION, không phải tầng
   sinh**: det/frame sinh chỉ 0,21–0,52× thật — mổ xẻ trực tiếp cho thấy
   68 cầu sống @100 km/h chỉ trả về ~91–116 det (P_det ≈ 0,16 ⇒ ~1,3 det/cầu,
   dưới `minPts = 3`) — chi tiết: `gen-vs-real-18-38.md`. Lever tiếp theo:
   `P_det0` / bán kính cầu ở tầng raycast.
4. **Hình dáng theo tốc độ của vế sinh giờ TĂNG ĐƠN ĐIỆU** (3,12 → 13,88) —
   hết cái "phẳng" của bảng 7b; đường thật vẫn có đỉnh @110 và dip @120 (nhiễu
   mẫu 3 bag/tốc độ — CI thật @120 [10,75; 25,40] rất rộng).

# Scorecard — generator plume vs đích calibration RoadSpray `*_static`

Người đo: lead. Ngày: **2026-11-28**, commit `1eb1f7f`, working tree có `M spray/plume.py` (ticket 03
đang chạy ở phiên khác — **không** phải sửa của phép đo này; `inject_plume_stateful` chỉ thêm tham số
`substeps` với default `1`, đo lại sau khi ticket 03 xong nếu muốn chốt).

Trả lời câu hỏi: *generator hiện tại đang có bao nhiêu đặc trưng của spray thật?*

Nhãn: `[ĐO]` đo trên máy này · `[CHỌN]` chốt của repo.

---

## 0. TL;DR

**Generator hiện tại đạt 0/3 tiêu chí (a) và 0/3 tiêu chí (b') ở cả ba tốc độ.** Nó thiếu khối lượng
**5–7 lần** và đặt khối lượng sai chỗ: ở 50 km/h dồn **93 % điểm vào 2 m đầu** sau đuôi xe (thật: 39 %),
ở 100/130 km/h thì đuôi quá ngắn (20/38 m so với 44/52 m) trong khi vẫn thừa điểm ở 0–2 m.

Chỉ tiêu chí (c) — độ ổn định qua seed — là đạt, và **không đạt ở 130 km/h** (CI95 ±35,7 %), nên riêng
130 km/h phải đọc là `NHIỄU`, không kết luận được từ một lượt đo.

---

## 1. Ba tiêu chí và nguồn đích

Tiêu chí lấy nguyên văn từ Gate B đã đăng ký trước (`.scratch/roadspray-cal/tasks/R3-verification.md` §0,
`docs/adr/0006-detection-protocol-and-calibration-source.md`) — **không đổi ngưỡng**:

| # | tiêu chí | ngưỡng |
|---|---|---|
| **(a)** | điểm/frame, sinh ÷ thật | `[0,7 ; 1,5]` |
| **(b')** | profile độ sâu 2 m/bin: `max_k │share_sinh − share_thật│ / share_thật` trên các bin chứa **90 % mass THẬT**; **và** `trail90` | dev ≤ **0,30** · trail90 trong **±25 %** |
| **(c)** | CI95 half-width của (a) qua seed | ≤ **25 %**; vượt ⇒ in `NHIỄU` |

Đích đọc từ `docs/measurements/roadspray-static-depth-targets.json` (dựng lại bằng
`scripts/roadspray_static_depth_profile.py --mode aggregate` trên raw JSONL `depth_geom50.jsonl` +
`depth_geom100_130.jsonl`, **không** chép số từ doc):

| km/h | frame | bag | điểm/frame | trail90 (biên phải) | %mass ≤20 m |
|---:|---:|---:|---:|---:|---:|
| 50 | 582 | 10 | **85,09** | **6 m** | 99,55 % |
| 100 | 449 | 10 | **202,56** | **44 m** | 53,76 % |
| 130 | 457 | 10 | **208,86** | **52 m** | 25,73 % |

Vùng đo hai vế **giống nhau**: dải 0–60 m sau mặt đuôi xe, bin 2 m, mask ngang ±5 m, cao 0,15–3,0 m tính
từ mặt đường; đã bỏ mọi điểm nằm trong hộp 3D thân xe (biến thể `geom` của
`docs/measurements/roadspray-static-depth-profile.md` §5b).

---

## 2. Kết quả `[ĐO]`

Generator: `scripts/measure_plume_size_tail.py --seeds 8 --frames 120`, params default hiện tại
(`spawn_scale=1,0 · radius_sigma=0,80 · streak_scale=0,0 · p_det_scale=1,0`).

| km/h | điểm/frame (sinh / thật) | (a) | trail90 (sinh / thật) | (b') trail | profile: bin tệ nhất | (b') shape | CI95 | (c) |
|---:|---|---:|---|---:|---|---:|---:|---|
| 50 | 13,3 / 85,09 = **0,16×** | **FAIL** | 2,5 / 6 m = **0,42×** | **FAIL** | 0–2 m: sinh **93,3 %** vs thật **39,2 %** (+138 %) | **FAIL** | ±14,3 % | PASS |
| 100 | 31,0 / 202,56 = **0,15×** | **FAIL** | 20,2 / 44 m = **0,46×** | **FAIL** | 0–2 m: sinh **20,4 %** vs thật **1,9 %** (+1 007 %) | **FAIL** | ±21,6 % | PASS |
| 130 | 39,2 / 208,86 = **0,19×** | **FAIL** | 38,2 / 52 m = **0,74×** | **FAIL** | 0–2 m: sinh **7,3 %** vs thật **0,4 %** (+1 961 %) | **FAIL** | ±35,7 % | **NHIỄU** |

**Đếm máy: (a) 0/3 đạt · (b') 0/3 đạt · (c) 2/3 đạt.** Ở đây 130 km/h hỏng cả (b') lẫn (c), nên kết luận
chắc chắn nhất về nó là "det chỉ còn ~1/5, phân bố sai chỗ", không phải một con số chính xác.

### Số bin sai trên toàn vùng 90 % mass

| km/h | số bin trong vùng | bin lệch >30 % | ghi chú |
|---:|---:|---:|---|
| 50 | 2 | **2** | vùng hẹp: thật chỉ có 3 bin mang ≥19 % mass |
| 100 | 21 | **21** | sai ở **mọi** bin, không phải một chỗ |
| 130 | 25 | **20** | sai gần khắp vùng |

---

## 3. Hai kiểu sai khác nhau — đừng gộp thành một ticket

**(i) 50 km/h — khối lượng dồn vào sát đuôi xe.** Thật trải 39 / 35 / 19 % trên ba bin 0–2 / 2–4 / 4–6 m;
generator nhét 93 % vào bin đầu và gần như trắng từ 4 m trở đi. Khớp với cơ chế đã đo ở
`references/gen-vs-real-measurement.md`: khối sinh là slab dài `|v|·Δt` = **1,4 m** ở 50 km/h, cộng drag
`C = −0,15 m⁻¹` giết vận tốc trong ~1 s nên cụm đứng yên ngay sau đuôi. Plume thật ở tốc độ thấp vẫn
trải 6 m.

**(ii) 100/130 km/h — đuôi quá ngắn.** `trail90` 20,2 / 38,2 m so với 44 / 52 m. Nhưng không phải "thiếu
đuôi" đơn thuần: bin 0–2 m **thừa theo số tuyệt đối** (sinh 6,31 vs thật 4,25 điểm/frame ở 100 km/h =
**1,49×**; 2,71 vs 0,82 ở 130 = **3,31×**) và **thừa theo tỉ lệ 11× / 21×**, tức điểm bị tiêu ở vỏ gần rồi
không còn gì để trải ra xa. Đây đúng là hiện tượng "điểm có, nhưng tiêu vào chỗ thật không có" đã ghi
trong `references/gen-vs-real-measurement.md` (vỏ cự ly + `T` dài ⇒ ego/khung toạ độ vượt qua cụm).

(Khác với 50 km/h: ở đó bin 0–2 m chỉ bằng **0,36×** thật về số tuyệt đối — generator thiếu ở **mọi** bin,
chỉ là thiếu ít ở gần nên tỉ lệ trông dồn về gần.)

⇒ Sửa một chỗ (ví dụ kéo dài `T`) sẽ **không** đồng thời sửa hai kiểu: (i) là vấn đề **bề dày khối sinh
ở tốc độ thấp**, (ii) là vấn đề **phân bố vận tốc/tuổi cụm ở tốc độ cao**. Hai nguyên nhân, hai vé.

---

## 4. Cảnh báo phương pháp — đọc trước khi trích số

1. **Mean che phân bố lưỡng đỉnh.** Det/frame theo từng frame là lưỡng đỉnh (130 km/h: p50 0,28 nhưng
   min 0,04 · max 27,4). Scorecard này báo mean qua 8 seed kèm CI95 — nó trả lời "thiếu bao nhiêu khối
   lượng", **không** trả lời "bao nhiêu frame có blob". Muốn câu thứ hai phải chạy phân rã theo frame.
2. **`trail90` hai vế cùng định nghĩa** — biên phải bin tại cumulative 90 % (`_trail_edges` trong
   `roadspray_static_depth_profile.py`; `_depth_at` trong `measure_plume_size_tail.py` cùng quy ước).
   Đã đối chiếu nên không có lệch toán tử ở cột này.
3. **Bất định của đích là ±30–40 %** do định nghĩa vùng (bề dày lát 1,0 → 6,0 m), không phải do mẫu:
   `docs/measurements/roadspray-static-clusters-by-speed.md` §6. Vì vậy dải đạt `[0,7; 1,5]` **không thể**
   siết chặt hơn — nhưng 0,15–0,19× nằm ngoài dải **rất xa**, nên kết luận FAIL không bị ảnh hưởng bởi
   bất định này.
4. **Không dùng đặc trưng cụm** (`cụm/frame`, `r50`, `rsig`, `share≥50đ`). Lý do đã đo: toán tử DBSCAN
   góc đo cầu rời thấp hơn chuỗi thật 0,57–0,88× (`R3-verification.md` §0) ⇒ không so được sphere-vs-chain.
   Bảng đích có các cột đó nhưng **không** vào PASS/FAIL.
5. **Kịch bản**: ego đứng yên, xe chạy 18 → 200 m (QĐ14) — đúng kịch bản của phép đo static, không phải
   kịch bản following. Số frame đo được: 120 / 66 / 51 (giới hạn bởi quãng 200 m, không phải cắt tay).

---

## 5. Tái lập

```bash
# đích (đã commit, không cần chạy lại)
cat docs/measurements/roadspray-static-depth-targets.json

# vế generator — đo hiện tại
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
  scripts/measure_plume_size_tail.py --seeds 8 --frames 120 \
  --profile-out .scratch/tmp/scorecard_gen_2026-11-28.json
```

Script scorecard gộp hai vế + chấm 3 tiêu chí: `scripts/scorecard_plume_vs_static.py`
(brief: `.scratch/nuscenes-train/issues/04-scorecard-vs-static.md`).

## 6. File

- `docs/measurements/roadspray-static-depth-targets.json` — đích 3 tốc độ + profile 30 bin + ngưỡng.
- `.scratch/tmp/scorecard_gen_2026-11-28.json` — vế sinh, 8 seed, params đã dùng.
- `.scratch/tmp/scorecard_gen_2026-11-28.log` — bảng in của `measure_plume_size_tail.py`.
- `scripts/roadspray_static_depth_profile.py` — dựng lại đích từ raw JSONL.

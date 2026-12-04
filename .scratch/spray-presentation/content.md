# Nội dung slide — Road Spray Augmentation cho BEVFusion (20 slide)

> **Cách dùng bản này:** nguồn chữ duy nhất của bộ slide. Sửa thẳng vào các mục
> **Tiêu đề / Lead / Bullet / Công thức / Bảng / Chú thích**, sau đó apply vào
> `.scratch/spray-presentation/presentation.html`.
> Phần `[HÌNH CỐ ĐỊNH]` (SVG artwork, ảnh, video) là media — không sửa chữ trong đó.
>
> **Thay đổi đợt này (theo review 2026-11-30):**
>
> - ✱ S4 — wet pavement **không dùng**; thay bằng wfh random 0,1–1,2 mm
> - ✱ S5 — thêm **bảng đo đích** 9 mốc + giải thích vì sao có công thức rate
> - ✱ S10 — đối chiếu **generator vs spray thật** bằng line chart từ bảng đo scorecard
> - ✚ S11 — slide mới: **video clip generator**
> - ✱ S12–S19 — phần train sắp lại theo plan `2026-11-26_164632`: **train trên nuScenes,
>   eval zero-shot trên SSPP**; bỏ hết số liệu Gate C cũ
> - ✂ Bỏ slide Gate C (kết quả cũ) và slide Kết luận cũ — deck kết thúc ở slide metric

---

## SLIDE 1 — Bìa (layout: cover) — giữ nguyên

- **Kicker:** 3D object detection · LiDAR augmentation
- **Tiêu đề lớn:** Road Spray Augmentation cho BEVFusion
- **Lead:** Mô phỏng road spray theo method của paper, áp vào pipeline nuScenes, rồi đo tác dụng bằng detector LiDAR-only.
- **Chips (4):** Paper arXiv 2212.08558 · BEVFusion · LiDAR-only · nuScenes → SSPP
- **Mục lục bên phải:**
  - 01 — Bài toán và hướng lựa chọn
  - 02 — Method của paper, từng bước
  - 03 — Train trên nuScenes, đo trên SSPP
- **Header:** BEVFusion × Road Spray — Báo cáo thực hiện · 2026
- **Footer:** Road Spray Augmentation · BEVFusion
- `[HÌNH CỐ ĐỊNH]` SVG dotfield góc phải.

---

## SLIDE 2 — Bài toán 3DOD (layout: problem) — giữ nguyên

- **Kicker:** 3D object detection
- **Tiêu đề:** Bài toán 3DOD
- **Lead:** Road spray tạo cụm điểm giả trên LiDAR và làm detector mất tự tin. Hướng chọn: mô phỏng spray để augment dữ liệu train.
- **3 thẻ ảnh + caption:**
  1. `[IMG problem-paper.png]` — Paper: mô hình road spray cho LiDAR, không cần mô phỏng động lực học chất lỏng.
  2. `[IMG problem-table.png]` — Kết quả tham khảo trên STF: spray augmentation cải thiện AP ở vùng 0–50 m.
  3. `[IMG problem-dataset.png]` — Dataset spray thật: 207 scene, 9 mức tốc độ 50–130 km/h.
- **Takeaway:** Câu hỏi: BEVFusion LiDAR-only có học được đặc trưng road spray không?

---

## SLIDE 3 — Sáu khối của paper (layout: method overview) — giữ nguyên

- **Kicker:** Paper · Fig. 2
- **Tiêu đề:** Sáu khối của paper
- **Lead:** Đúng logic Fig. 2. Repo giữ nguyên cơ chế, khác ở nguồn tham số và hệ toạ độ — slide đối chiếu ở cuối phần.
- `[IMG method-flow.png]` (bên trái)
- **6 hàng:**
  - 01 — Wet pavement — Mặt đường ướt — điều kiện để có spray
  - 02 — Cluster generation — Sinh cụm sau đuôi xe theo số đo
  - 03 — Append global vector — Lưu cụm sống qua nhiều frame
  - 04 — Update cluster params — Trôi, giãn, tan theo thời gian
  - 05 — Generate spray detections — Tia LiDAR cắt quả cầu
  - 06 — Apply attenuation — Suy hao và giữ echo mạnh nhất

---

## SLIDE 4 — Bước 1 · Wet pavement → wfh (layout: step) — ✱ SỬA

- **Kicker:** 01 · Wet pavement
- **Tiêu đề:** Mặt đường ướt
- **Lead:** Paper làm mất điểm ground do phản xạ gương. Repo **không dùng** bước này — mặt đường ướt chỉ đi vào generator qua **wfh** (water film height).
- **Bullets (4):**
  - Paper: wet ground model của paper tuyết [9] — ground returns biến mất
  - Repo: `apply_wet_ground` chỉ tính `wet_stats`; point cloud đầu ra **không đổi**
  - Điều kiện ướt thực chất là **wfh**: bốc ngẫu nhiên **theo scene**, `wfh = 0,1 + Exp(mean 1,0)` mm, clip **[0,1; 1,2] mm**
  - wfh tác động duy nhất qua **tuổi thọ cụm** `T` — không đổi mật độ spawn
- **Công thức:**
  ```
  wfh = 0,1 + Exp(mean = 1,0) mm,  clip [0,1; 1,2]      # 1 wfh / scene
  T = 0,02 · wfh_mm · (v_kmh − 50) + 0,2  [s]
  points_out = points_clean   # không mất điểm ground
  ```
- **Nguồn:** spray/plume_context.py:224 · spray/plume.py:371 · spray/wet_ground.py:140
- `[HÌNH CỐ ĐỊNH]` SVG: sensor — ground returns — wfh → T.

---

## SLIDE 5 — Bước 2 · Cluster generation (layout: step + bảng đo) — ✱ SỬA

- **Kicker:** 02 · Cluster generation
- **Tiêu đề:** Sinh cụm — neo vào bảng đo
- **Lead:** Số cụm **nhìn thấy trong một frame** (hộp 20 m): 70–110 đo RoadSpray static ở 26–30 m, `itr=1`; 50/60 lấy paper Fig. 4; 120/130 mô hình. Vị trí rải đều trong slab sau đuôi xe; bán kính lognormal, cap p99 **1,937 m**.
- **Bảng đo đích (crafter, cụm/frame) [ĐO]:**

| km/h      |  50 |   60 |   70 |   80 |   90 |  100 |  110 |  120 |  130 |
| --------- | --: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cụm/frame | 0,0 | 12,9 | 38,1 | 42,9 | 45,3 | 46,6 | 47,3 | 47,6 | 47,8 |

_(50/60 paper Fig. 4; 70–110 đo tại 26–30 m, itr=1; 120/130 mô hình. Hộp 20 m, wfh 1,0. Dải bất định ±30–40% theo định nghĩa vùng.)_

- **Vì sao có công thức rate (giải thích):** bảng đo là **tồn kho trong hộp 20 m** (trạng thái dừng), còn generator sinh cụm theo **nhịp mỗi chu kỳ 0,1 s**. Cụm sống trung bình `T` giây, mỗi chu kỳ tan với xác suất `1 − e^(−Δt/T)`; hộp 20 m chỉ giữ được `n = ⌊20/d_step⌋` scan ⇒ tồn kho = `rate × K_box` [ADR-0008]. Muốn khớp bảng ⇒ sinh `rate = N_visible(v) / K_box` cụm mỗi chu kỳ.
  _Ví dụ @100 km/h, wfh = 1 mm: `T = 1,2 s`, `K_box ≈ 6,09` ⇒ `rate ≈ 46,6 / 6,09 ≈ 7,7` cụm/chu kỳ._
- **Bullets (3):**
  - `rate` neo tại wfh tham chiếu **1 mm** — không phụ thuộc wfh của frame; wfh chỉ đổi `T`
  - `rate` giữ **phân số**, cộng dồn phần lẻ (`_spawn_credit`) — làm tròn lệch 30–44% ở tốc độ thấp
  - Slab dài |v|·Δt (1,4 m @50 · 2,8 @100 · 3,6 @130), rộng 3,4 m, cao 1,5 m
- **Công thức:**
  ```
  rate = N_visible(v) / K_box
  K_box = (1 − p^(n+1)) / (1 − p),  p = e^(−Δt/T),  n = ⌊20/d_step⌋
  r ~ min(0,3012 · e^(0,8·Z), 1,937),  Z ~ N(0,1)
  p ~ Uniform(slab sau đuôi xe)
  ```
- **Nguồn:** spray/plume.py:26 (bảng) · :190 · spray/plume_state.py:225
- `[HÌNH CỐ ĐỊNH]` SVG: spawn slab, L = |v|·Δt, ego.

---

## SLIDE 6 — Bước 3 · Append global vector (layout: step) — giữ nguyên

- **Kicker:** 03 · Append global vector
- **Tiêu đề:** Kho cụm
- **Lead:** Cụm sống qua nhiều frame trong một kho, khóa theo scene và object.
- **Bullets (4):**
  - Khóa: (scene_token, object_id)
  - Reset khi scene_token đổi
  - Warm start chạy trước frame đầu
  - Tuổi bắt đầu −Δt nên cụm không nổ ngay
- **Công thức:**
  ```
  state[(scene, obj)] += spawned_clusters
  needs_warm_start(scene) → chạy max_age · T / Δt chu kỳ giả
  pos hệ ego · vel hệ mặt đất
  ```
- **Nguồn:** spray/plume_state.py:291 · :314 · :356
- `[HÌNH CỐ ĐỊNH]` SVG: frame t → t+1 → t+2 → t+3.

---

## SLIDE 7 — Bước 4 · Update cluster params (layout: step) — giữ nguyên

- **Kicker:** 04 · Update cluster params
- **Tiêu đề:** Cập nhật cụm
- **Lead:** Mỗi 0,1 s: cập nhật vận tốc, vị trí, tuổi, rồi cho cụm tan theo xác suất.
- **Bullets (4):**
  - Gió 2 m/s từ 208°
  - Drag C = −0,15 m⁻¹
  - Vị trí cập nhật trong hệ ego
  - Tan: P = e^(−Δt/T), trần 12·T
- **Công thức:**
  ```
  v_air = v_cl − v_wind
  v_cl ← v_cl + C · (v_air/|v_air|) · |v_air|² · Δt
  p ← p + (v_cl − v_ego) · Δt
  P_survive = e^(−Δt/T)
  ```
- **Nguồn:** spray/plume_state.py:499 · :538
- `[HÌNH CỐ ĐỊNH]` SVG: v_cluster, v_wind, v_air, sau Δt.

---

## SLIDE 8 — Bước 5 · Generate spray detections (layout: step) — giữ nguyên

- **Kicker:** 05 · Generate spray detections
- **Tiêu đề:** Sinh detection
- **Lead:** Tia LiDAR cắt quả cầu; mỗi tia sinh detection theo xác suất.
- **Bullets (4):**
  - Ray–sphere: giải phương trình bậc hai
  - P_det0 lognormal theo từng cụm
  - Mỗi tia giữ echo mạnh nhất
  - SSPP 54.750 tia · nuScenes 36.064 tia
- **Công thức:**
  ```
  ‖t·d − c‖² = r²
  P_hit = min(1, P_det0 · scale) · e^(−age/T)
  ln P_det0 ~ N(−2,3; 1,09²)
  ```
- **Nguồn:** spray/raycast.py:166 · spray/beam_model.py:68
- `[HÌNH CỐ ĐỊNH]` SVG: LiDAR, miss, miss, hit.

---

## SLIDE 9 — Bước 6 · Apply attenuation (layout: step) — giữ nguyên

- **Kicker:** 06 · Apply attenuation
- **Tiêu đề:** Suy hao và ghép
- **Lead:** Suy hao theo quãng đường trong plume; giữ echo mạnh nhất trên mỗi tia.
- **Bullets (4):**
  - μ = 0,02 m⁻¹
  - Áp cho điểm thật phía sau plume
  - Điểm spray có cường độ 0
  - Output = real + detections
- **Công thức:**
  ```
  I ← I · e^(−2·μ·L),  μ = 0,02 m⁻¹
  keep = argmax(score) trên mỗi tia
  points_out = real_remaining + detections
  ```
- **Nguồn:** spray/raycast.py:314 · :600 · spray/plume_transform.py:140
- `[HÌNH CỐ ĐỊNH]` SVG: LiDAR, cường độ giảm theo L, L₁, L₂, real return.

---

## SLIDE 10 — Đối chiếu: số cụm theo tốc độ (layout: 1 chart lớn + thẻ tỉ) — ✱ SỬA

- **Kicker:** Generator vs spray thật · nghiệm thu 04/12 · cửa sổ 26–30 m
- **Tiêu đề:** Đối chiếu: số cụm theo tốc độ
- **Lead (1 dòng):** Crafter · itr=1 · wfh ghim 1,0 mm · 16 seed · cùng hộp 20 m × 3,4 m × (0,15; 1,5] m. 70–130 so trực tiếp; 50/60 theo paper Fig. 4.
- **Chart:** `[IMG chart-26-30.png]` — đường liền = đích bảng cal (thật, itr=1); nét đứt = generator 16 seed + CI; 120–130 là mốc mô hình bão hoà.
- **Thẻ tỉ sinh/đích:**
  - 70–90: **0,85 · 0,87 · 0,92×** — thiếu 8–15%
  - 100–110: **0,95 · 1,01×** — đạt, trong CI
  - 120–130: **1,05 · 1,01×** — mô hình, tự nhất quán
  - 50 / 60: **0 / 12,9** — paper Fig. 4
- **Takeaway (1 dòng):** Sinh bám đích 0,85–1,05×. Ba mốc 70–90 thiếu 8–15% — đúng hệ số thể tích (f_z 0,90–0,97 + K_box slab cuối thừa 5–7%), không phải lỗi bảng.
- **Footer:** Phần 2 · Đối chiếu (1/2)
- **Nguồn:** `docs/measurements/gen-vs-real-18-38.md` §8.9 · `.scratch/tmp/remeasure_9speed_static.json` · ADR-0009

---

## SLIDE 11 — Đối chiếu 50 m — giới hạn ngoại suy (layout: 1 chart đôi + takeaway) — ✱ SỬA

- **Kicker:** Generator vs spray thật · Fig. 11b · cửa sổ 45–55 m · hộp 50 m
- **Tiêu đề:** Đối chiếu 50 m — giới hạn ngoại suy
- **Lead (1 dòng):** Crafter · itr=1 · ego đỗ · hộp **50 m** sau đuôi (phủ hết vệt) · DBSCAN góc 0,7°/minPts 3 · 3 bag/tốc độ. Paper Fig. 11b đo object 50 m, vùng spray không ghi kích thước.
- **Chart:** `[IMG chart-50m-box50.png]` — trái cụm/frame (thật 1,0→16,0; sinh ~1,0); phải det/frame (thật 45→418; sinh 0→142). Paper: 20 / 43 / 70 cụm @80/100/130.
- **Takeaway (1 dòng):** Hộp 50 m sửa được vệt thật, nhưng generator không ngoại suy được. @100 km/h: thật 11,2 cụm / 276 det; sinh 1,1 / 84; paper 43 / 1.000. 50 m chỉ để chẩn đoán, không phải target calibration.
- **Footer:** Phần 2 · Đối chiếu (2/2)
- **Nguồn:** `docs/measurements/gen-vs-real-at-50m-box50.md` · `.scratch/roadspray-cal/tmp/plume_crafter_v8_box50.jsonl` · `gen_50m_box50.json`

---

## SLIDE 12 — Một scan: thật vs mô phỏng (layout: ảnh 2 panel + facts) — ✚ MỚI

- **Kicker:** Visualize · Paper Fig. 10 · static
- **Tiêu đề:** Một scan: thật vs mô phỏng
- **Lead:** VW Crafter · 100 km/h · ego đỗ · xe ở ~40,6 m · wfh 1,0 mm. Trái: scan thật từ `Crafter_static`. Phải: cùng nền + plume generator sau raycast.
- **Ảnh:** `[IMG fig10-static-100kmh-40m.png]` — cam = spray trong vùng 20 m sau đuôi; xanh = nền / ego; hộp nét đứt = box Crafter.
- **Facts:**
  - Thật: scan 100 km/h, itr=1, car centre **40,6 m**; ego đứng yên.
  - Mô phỏng: cùng nền, generator warm-start 20 frame (từ ~12 m), raycast 54.750 tia → **216 det**.
  - Khác biệt: vệt thật dày và liền; plume sinh thưa hơn, bám sát đuôi xe.
- **Nguồn:** `Crafter_static` · `.scratch/spray-presentation/fig10-static-100kmh-40m.png`
- **Footer:** Phần 2 · Visualize · Fig. 10

---

## SLIDE 13 — Generator trong chuyển động (layout: 3 video clip) — ✱ SỬA

- **Kicker:** Visualize
- **Tiêu đề:** Generator trong chuyển động
- **Lead:** Ba clip 30 m render từ chính code `spray/` — cửa sổ cal mới: 60 km/h thưa theo paper Fig. 4; 120 km/h bão hoà; 130 km/h wfh 0,75 cho trail ngắn (T = 1,4 s).
- **3 video:**
  1. `[VIDEO gen_60kmh_30m.mp4]` — Generator, 60 km/h @30 m — rate 3,0 theo Fig. 4 · 29,4 det/frame, 15,1 cụm sống.
  2. `[VIDEO gen_120kmh_30m.mp4]` — Generator, 120 km/h @30 m — bão hoà · 1.039,8 det/frame, 128,8 cụm sống.
  3. `[VIDEO gen_130kmh_wfh075_30m.mp4]` — Generator, 130 km/h @30 m — wfh 0,75 mm · 993,6 det/frame, 106,1 cụm sống.
- **Note:** Clip 30 m khớp cửa sổ cal 26–30 m; 60 km/h cố ý thưa theo paper, 120–130 cho thấy trạng thái bão hoà của plume.

---

## SLIDE 14 — Train trên nuScenes · đo trên SSPP (layout: metro, 7 trạm) — ✱ SỬA

- **Kicker:** Training pipeline
- **Tiêu đề:** Train trên nuScenes · đo trên SSPP
- **Lead:** Fine-tune BEVFusion LiDAR-only với plume augmentation trên nuScenes; thước đo là eval zero-shot trên SSPP, paired A/B theo scene.
- **7 trạm:**
  1. Dữ liệu — train nuScenes · eval SSPP
  2. Chuẩn hoá — context + chọn 1 xe dẫn
  3. Cache — plume offline, tuần tự
  4. A/B — khác đúng 1 bước
  5. Kaggle — boot gate + kernel
  6. Train — 2.000 iter × 2 arm
  7. Chấm — paired theo scene
- **Note:** Nguồn: docs/train-pipeline-graph.html · 25 node, 26 edge. Mini run đã chứng minh luồng thông; full nuScenes chỉ cần tài nguyên.

---

## SLIDE 15 — Chuẩn hoá nuScenes → plume context (layout: 5 bước) — giữ nguyên

- **Kicker:** nuScenes → plume context
- **Tiêu đề:** Năm bước chuẩn hoá
- **Lead:** Mỗi frame phải thành một context đúng quy ước của generator.
- **5 bước:**
  - 01 Scene — Vá scene_token từ scene_map; thiếu thì raise, không rơi về token frame.
  - 02 Box — z tâm → z đáy; đổi w↔l; lọc car và truck.
  - 03 Tốc độ — Bốc 1 trong 9 mốc đo theo scene, không dùng ego speed thật.
  - 04 Lead — x > 0, x ≤ 50, |y| ≤ 5; gần nhất thắng ⇒ 0 hoặc 1 nguồn phun mỗi frame.
  - 05 Context — ego/object speed, wfh, road_z, box, velocity.
- **Biểu đồ đổi hệ (2 cột):**
  - nuScenes: `[x, y, z_tâm, w, l, h, yaw]` → `z − h/2`, `w ↔ l`
  - Generator: `[x, y, z_đáy, length, width, height, yaw, vx, vy]`
- **Callout:** Vì sao bốc tốc độ: nuScenes đô thị có p50 18,4 km/h, dưới ngưỡng 50 km/h của bảng cụm (generator trả 0 cụm dưới mốc đó). Vận tốc không nằm trong đầu vào của detector, nên plume dùng một tốc độ trong miền hiệu chuẩn 50–130 km/h — phải khai rõ đây không phải tốc độ của frame.
- **Nguồn:** spray/nuscenes_context.py:60 · :137 · :207 · :264
- `[HÌNH CỐ ĐỊNH]` SVG: ego, lead ✓ x = 50 m, |y| ≤ 5 m, |y| > 5 quá xa.

---

## SLIDE 16 — Sinh plume trước khi train (layout: cache) — giữ nguyên

- **Kicker:** Offline · một lần
- **Tiêu đề:** Sinh plume trước khi train
- **4 thẻ:**
  1. **Tuần tự theo (scene, timestamp)** — Generator có trạng thái; chạy song song sẽ làm mật độ sụp mà không báo lỗi.
  2. **Chu kỳ 0,1 s · substeps = 5** — Keyframe nuScenes cách 0,5 s; dt = 0,5 một bước làm cụm thưa còn 0,23–0,51× (prune dùng e^(−Δt/T)). Lặp 5 bước 0,1 s khôi phục đích ±10%.
  3. **Deterministic** — Cùng token → cùng đám mây ở mọi epoch; dataloader nhiều worker an toàn.
  4. **Entry rỗng vẫn ghi** — Dataloader tra token nào cũng thấy, kể cả frame không có xe dẫn.
- **Nguồn:** scripts/build_plume_cache.py:230 · spray/plume_cache_transform.py:28
- `[HÌNH CỐ ĐỊNH]` SVG: keyframe 0,5 s → 5 substeps; advance → prune → spawn; cache.npz (tokens · offsets · points).

---

## SLIDE 17 — Hai arm · một biến (layout: A/B) — ✱ chỉnh nhẹ

- **Kicker:** Hai arm · một biến
- **Tiêu đề:** Khác đúng một bước
- **Lead:** Cùng ngân sách, cùng pipeline; arm B chèn đúng một transform. Pipeline dùng leaf `mini_lidar` — đã bỏ 7 bước camera/map và tắt `use_camera` (checkpoint lidar-only có 0 key `encoders.camera`).
- **ARM A:** Load Points · MultiSweeps · Anno → ... → Rot → Flip → Range → Format → ...
- **ARM B:** Load Points · MultiSweeps · Anno → **Plume** → ... → Rot → Flip → Range → Format → ...
- **Chú thích giữa:** `PlumeCacheTransform` chèn ngay sau `LoadAnnotations3D`; augmentation hình học (Rot/Flip/Trans) chạy sau plume phải biến đổi cả plume cùng points — GT đã nạp từ trước.
- **TRAIN_SPEC (8 ô):**
  - seed 0
  - max_iters 2.000
  - AdamW 1e−4
  - batch 4
  - grad_clip 35
  - warmup 0
  - eval_every 500
  - weight_decay 0,01
- **Callout:** Bất biến: diff_paths(A, B) phải trả đúng 1 đường. So theo chuỗi type, không theo index — chèn 1 bước làm lệch toàn bộ index phía sau.
- **Nguồn:** spray/ab_config.py:16 · :65 · :82

---

## SLIDE 18 — Boot gate trước khi đốt GPU (layout: chain, 6 node) — giữ nguyên

- **Kicker:** Fail sớm
- **Tiêu đề:** Boot gate trước khi đốt GPU
- **Lead:** Tầng boot chạy bằng Python hệ thống, trước 25 phút build venv.
- **6 node:**
  1. **Code và pin** — Extract code dataset; clone BEVFusion đúng pin da93b27; assert commit thật sự là pin đó. — sai pin → fail
  2. **Checkpoint** — LiDAR-only phải đúng 33.362.653 byte; bản fusion 163.715.701 byte bị từ chối. — sai byte → fail
  3. **Dữ liệu** — Đủ ann_file, data_root, dbinfos, maps, plume_cache trước khi build. — thiếu → fail
  4. **Cache** — Đếm token rỗng; mọi frame phải có entry, kể cả frame không có xe dẫn. — empty > 0 → exit 3
  5. **Venv** — Python 3.8 · torch 1.10.1+cu113 · mmcv-full 1.4.0, cài đúng pin. — lệch pin → fail
  6. **Build** — Compile CUDA ops; re-exec ở tầng train sau khi venv xong. — ops lỗi → fail
- **Callout:** Cái bẫy: checkpoint fusion 163.715.701 byte vẫn "load thành công" với `strict=False`, nhưng model chỉ được khởi tạo một nửa. Vì vậy phải kiểm tra số byte.
- **Nguồn:** kaggle/train_nuscenes/main.py:59 · :195 · :368 · :414

---

## SLIDE 19 — Vòng train có kiểm chứng plume (layout: vòng lặp) — giữ nguyên

- **Kicker:** 2.000 iteration
- **Tiêu đề:** Vòng train có kiểm chứng plume
- **4 thẻ:**
  1. **Checkpoint khớp kiến trúc** — strict=False nhưng missing và unexpected phải rỗng.
  2. **Plume vào được model** — Mọi token trong batch phải có cache > 0 điểm; nếu không, dừng với `AB_FAILED plume_empty`.
  3. **Loss hữu hạn** — Loss không hữu hạn → `AB_FAILED`, không tin log suông.
  4. **Log AB_STEP** — Ghi n_points_min/max/sum; arm B phải > arm A trên cùng frame.
- **Nguồn:** kaggle/train_nuscenes/main.py:479 · :616 · :698 · :723
- `[HÌNH CỐ ĐỊNH]` SVG: batch → forward → loss → backward → step, lặp 2.000 lần.

---

## SLIDE 20 — Eval zero-shot trên SSPP (layout: lanes) — ✱ SỬA theo plan + ticket 14

- **Kicker:** SSPP · 3-fold leave-speed-out
- **Tiêu đề:** Eval zero-shot trên SSPP
- **Lead:** Model chỉ train trên nuScenes — SSPP thuần eval. Chấm 3 checkpoint (Model 0 / A / B) trên cùng frame, paired theo scene.
- **4 số liệu lớn:**
  - 207 scene · 17.419 frame
  - 36 scene human box · 2.587 frame (đều itr = 1)
  - 171 scene pseudo box · 14.832 frame (itr 2…6)
  - Pooled out-of-fold · mỗi scene test đúng 1 lần

- **3 fold (fold = rank mod 3 + 1):**
  - FOLD 1 — Test 50 · 80 · 110 — 6.707 frame
  - FOLD 2 — Test 60 · 90 · 120 — 5.338 frame
  - FOLD 3 — Test 70 · 100 · 130 — 5.374 frame
- **2 thẻ hàng chấm:**
  - **QUYẾT ĐỊNH — human n=36:** MDE 0,90 det/frame · paired theo scene
  - **PHỤ — +pseudo n=207:** MDE 0,38 · chỉ tin khi rank-check `match=1`
- **3 chip pseudo:** `1 box/frame` · `nhãn = hàm của point cloud` · `thưa gấp 2,2×`
- **1 chip rank-check:** `RANK human / pseudo → match=1` (mismatch ⇒ chỉ còn human n=36)
- **Gate pseudo (1 dòng):** BEV p50 0,929–0,931 (gate ≥ 0,90) · 3D p50 0,872 (gate ≥ 0,85)

---

## SLIDE 21 — Định nghĩa metric (layout: 3 khối + ma trận nhãn) — giữ nguyên

- **Kicker:** Định nghĩa
- **Tiêu đề:** Đo cái gì, khớp thế nào
- **Lead:** Khớp label-agnostic với mọi xe; mỗi frame có thể có 1–2 box.
- **Khối 01 · KHỚP — Một quy tắc:** Dự đoán và GT khớp khi BEV IoU ≥ 0,5, score ≥ τ = 0,20, range ≤ 54 m.
  - `IoU_bev ≥ 0,5` · `score ≥ τ` · `‖xy‖ ≤ 54 m`
- **Khối 02 · ĐẾM — TP · FP · FN:** Mỗi GT khớp tối đa một dự đoán; dự đoán thừa là FP, GT bỏ sót là FN.
  - `recall = TP / (TP + FN)` · `precision = TP / (TP + FP)` · `FP/frame = FP / n_frames`
- **Khối 03 · KẾT LUẬN — Paired theo scene:** Tính Δ cho từng scene, rồi bootstrap percentile 20.000 lần (T23).
  - `Δ_scene = metric(B) − metric(A)` · `CI95 = percentile(bootstrap)` · claim khi cận dưới CI ≥ X
- **Ma trận nhãn:**
  - GT + : **TP** — khớp, vào recall · **FN** — xe thật bị bỏ
  - GT − : **FP** — spray bị đoán thành xe · **TN** — không dùng trong metric
- **2 chú thích:**
  - Không pass/fail nhị phân: báo effect size + CI95; primary metric là FP/frame và recall.
  - Đơn vị bootstrap: scene, không phải frame — frame trong cùng scene không độc lập.
- **Nguồn:** proxy_eval/matcher.py:33 · scripts/sspp_infer.py:750 · :860 · ADR-0006 D3

---

## ✂ ĐÃ BỎ khỏi deck cũ

- **Slide "Gate C — Trạng thái đo được"** (bảng Clean/Plume/Real, Δrecall −0,2188...):
  kết quả của dây stateful cũ trên SSPP, superseded bởi plan nuscenes-train — không
  liên quan pipeline train nuScenes.
- **Slide "Bước tiếp theo"** (FULL NUSCENES / HIỆU CHỈNH / BÁO CÁO): gắn với Gate C cũ.
  Nếu cần slide kết, viết lại từ trạng thái plan (Mini smoke xong, chờ full nuScenes).

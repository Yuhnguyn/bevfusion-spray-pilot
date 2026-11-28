# Generator vs spray thật — bảng số

Đo **2026-11-28**, worktree `bevfusion-scorecard`, nhánh `scorecard-paper`.
Nhãn: `[ĐO]` đo trong repo · `[PAPER]` nguyên văn paper · `[CHỌN]` lựa chọn của repo.

---

## 1. Điều kiện đo

| | |
|---|---|
| Vế thật | RoadSpray `Crafter_static`, `.scratch/roadspray-cal/tmp/plume_crafter_v5.jsonl` (3858 frame) |
| Vế sinh | generator hiện tại, `PlumeConfig()` mặc định, 12 seed |
| Hộp đo | sau mặt đuôi xe, **L = 20 m**, rộng 3,4 m, cao 0,15–1,5 m `[CHỌN]` |
| Gom cụm | lát **Δ = 1,0 m** theo độ sâu, DBSCAN góc 0,7° / minPts 3 `[PAPER]` §III-A |

Hai vế dùng **cùng** toán tử. Bán kính cụm = khoảng cách xa nhất từ tâm tới điểm thành viên `[PAPER]` §III-B.

---

## 2. Đặc trưng từng cụm — cửa sổ 18–38 m

| đại lượng | 50 km/h | | | 100 km/h | | | 130 km/h | | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | thật | sinh | tỉ | thật | sinh | tỉ | thật | sinh | tỉ |
| bán kính p50 (m) | 0,349 | 0,334 | **1,04×** | 0,292 | 0,378 | 0,77× | 0,311 | 0,385 | 0,81× |
| điểm/cụm p50 | 5,0 | 6,0 | 0,83× | 6,0 | 6,0 | **1,00×** | 5,0 | 6,0 | 0,83× |
| điểm/cụm p95 | **172,3** | **44,3** | 3,89× | 43,0 | 31,0 | 1,39× | 36,0 | 56,3 | 0,64× |

**Chú thích.** Trung vị khớp. Sai lệch nằm ở **đuôi**: thật có cụm rất lớn (172 điểm/cụm @50 km/h)
mà generator không tạo được (44). Đây là giới hạn của `r_cl` lognormal `[PAPER]` Fig. 5.

![Bán kính và số điểm mỗi cụm](../figs/fig1_features.png)

![Phân bố điểm/cụm — đuôi p95](../figs/fig2_distribution.png)

---

## 3. Số cụm/frame — bảng chính

Cửa sổ **18–38 m** là cửa sổ dựng `_CLUSTER_VISIBLE_BY_SPEED` nên so trực tiếp với bảng cal.
12 seed, bootstrap CI95. `[ĐO]` `.scratch/tmp/score_novarm.py`, `score_carframe.py`.

| km/h | bảng cal | không warm start | | warm start **hệ-xe** | |
|---|---:|---:|---|---:|---|
| | | sinh | tỉ | sinh | tỉ |
| 50 | 9,04 | 2,56 [2,3; 2,9] | **0,28×** | 3,06 [2,7; 3,4] | **0,34×** |
| 100 | 35,86 | 3,50 [3,0; 4,0] | **0,10×** | 6,54 [5,8; 7,3] | **0,18×** |
| 130 | 33,08 | 2,12 [1,6; 2,6] | **0,06×** | 6,12 [4,8; 7,7] | **0,18×** |

Cửa sổ **45–55 m**, nơi plume đã tích luỹ 7–24 frame:

| km/h | thật | không warm | tỉ | warm hệ-xe | tỉ |
|---|---:|---:|---:|---:|---:|
| 50 | 1,33 | 1,20 [1,0; 1,4] | **0,90×** | 1,14 [0,9; 1,4] | **0,86×** |
| 100 | 2,58 | 2,92 [2,3; 3,6] | **1,13×** | 3,61 [3,1; 4,1] | **1,40×** |
| 130 | 3,04 | 2,62 [1,9; 3,3] | **0,86×** | 1,92 [1,4; 2,5] | 0,63× |

**Chú thích.** Ở 45–55 m generator khớp (0,86–1,40×) vì plume đã tích luỹ. Ở 18–38 m chỉ đạt
0,06–0,34× vì cửa sổ đó chỉ chứa **frame 0–12** — plume chưa kịp tích luỹ. Generator không
thiếu tốc độ sinh cụm; nó thiếu **trạng thái đầu**.

![Số cụm/frame ở 50 m — cự ly paper Fig. 11](../figs/fig3_cpf_50m.png)

---

## 4. Cụm mất ở tầng nào

`[ĐO]` cửa sổ 26–34 m, warm start như hiện tại, 6 seed, `.scratch/tmp/stage_trace.py`.

| tầng | 50 km/h | 100 km/h | 130 km/h |
|---|---:|---:|---:|
| T2 generator giữ trong bộ nhớ (`alive`) | 9,4 | 29,8 | 26,6 |
| — trong đó nằm trong hộp | 8,1 (86 %) | 16,1 (54 %) | 9,8 (37 %) |
| T4 điểm lidar trong hộp | 40,4 | 95,4 | 102,1 |
| T5 cụm sau DBSCAN | 2,53 | 7,17 | 6,56 |
| **thật — điểm trong hộp** | 189,9 | 514,7 | 495,4 |
| **thật — cụm sau DBSCAN** | 8,38 | 39,87 | 39,05 |
| điểm/cụm — sinh | **5,0** | **5,9** | **10,4** |
| điểm/cụm — thật | **22,7** | **12,9** | **12,7** |

**Chú thích.** Ba nguyên nhân khác nhau theo tốc độ:

- **50 km/h** — cụm đặt đúng chỗ (86 % trong hộp), số cụm gần khớp (9,4 vs 8,38).
  Thiếu **mật độ điểm**: 5,0 so với 22,7 điểm/cụm.
- **100 km/h** — thiếu cả hai.
- **130 km/h** — mật độ điểm gần khớp (10,4 vs 12,7), thiếu **vị trí** (37 % trong hộp).

![Truy vết cụm mất ở tầng nào](../figs/fig5_stage_trace.png)

---

## 5. Warm start — nguyên nhân cụm sai vị trí

`[ĐO]` ngay sau `warm_start`, frame 0, 100 km/h:

| tuổi cụm (s) | depth (m) | vị trí |
|---:|---:|---|
| −0,10 (mới sinh) | 0,15 → 2,52 | sau đuôi xe — đúng |
| 0,00 | −0,12 → −1,57 | trong thân xe |
| 0,40 | −5,49 | sâu trong thân xe |
| 1,50 | −11,21 | xa phía trước |

**Nguyên nhân.** `warm_start` lặp 145 chu kỳ (14,5 s @100 km/h) với **hộp sinh đứng yên** và
`ego_speed_mps = 0`. Cụm mang vận tốc mặt đất `v` bay `+x`, không bị trừ ego ⇒ vượt qua xe
không di chuyển. Thực tế xe nhanh hơn cụm (cụm bị drag) nên cụm tụt lại, không bao giờ vào thân xe.

Tỉ lệ `depth < 0`: **49 % @100 km/h, 62 % @130 km/h, 0 % @50 km/h**.

**Sửa bằng hệ quy chiếu của xe** (`ego_speed_mps = v`, `object_velocity_ego_mps = 0`) giảm tỉ lệ
này xuống **0,5–2,0 %** và tăng số cụm 1,2–2,9× (§3). Nhưng cần sửa `spray/plume_state.py` —
ảnh hưởng mọi lần chạy generator kể cả training, nên **chưa áp dụng**.

---

## 6. Limitation

1. **Warm start hiện tại sinh cụm vào thân xe** — 49–62 % @100–130 km/h. Chưa sửa vì đụng code
   production. Mọi số ở §3 đo với warm start tắt hoặc warm start đã sửa hệ quy chiếu.
2. **Cửa sổ 18–38 m chỉ có frame 0–12** khi không warm start ⇒ plume non, số cụm thấp giả tạo.
   Số ở cửa sổ cal không phản ánh năng lực generator.
3. **Hộp L = 20 m cắt mất plume ở tốc độ cao.** Ở 100/130 km/h có 18,8 % và 22,4 % cụm nằm sát
   biên 18–20 m, và bin cuối dày nhất ⇒ plume còn tiếp ra ngoài. Giá trị tuyệt đối là chặn dưới;
   tỉ lệ vẫn dùng được vì hai vế bị cắt y hệt.
4. **Số cụm không bất biến theo L** — đổi L từ 2 m lên 20 m làm số cụm biến thiên tới 9,5×. Không
   được trích số cụm mà bỏ điều kiện `L = 20 m`.
5. **Ở 50 m cả hai vế bão hoà phân giải** — hộp 3,4 m chỉ trải 3,89° trên lưới 0,4°, `cpf` chỉ
   còn 1,6–3,0. Số ở 50 m (Fig. 11) dùng để so hình dạng, không dùng để kết luận tỉ lệ.
6. **`pdet_range_exponent = 0`** — generator không mô phỏng suy giảm điểm theo cự ly.

![Mật độ cụm theo độ sâu — cam là bin chạm biên hộp](../figs/fig4_rho_depth.png)

---

## 7. Ghi chú lỗi đã phát hiện trong quá trình đo

| lỗi | ảnh hưởng | xử lý |
|---|---|---|
| Cột "bỏ warm start" trong `warm_fix_check.py` không thật sự tắt warm start (`_scene_token` chỉ đặt khi mode khác) | báo số cao gần 2× so với thật | thay bằng `score_novarm.py`, đặt `_scene_token` ngay khi tạo state |
| So `mean` điểm/cụm của thật với `p50` của generator | kết luận sai "generator thiếu 10–20×" | dùng cùng thống kê (p50), phân bố đuôi dài nên p50≠mean |
| So `extent` (bbox) của thật với `std` của generator cho `ex/ey/ez` | so hai đại lượng khác đơn vị | bỏ, dùng bán kính theo định nghĩa paper |
| Báo "lỗi làn xe" (xe thật ở y≈3,3 m, generator ở y=0) | không phải lỗi — hai vế cùng neo hộp theo tâm xe | rút lại |
| Cho xe chạy về phía ego để tránh cold-start | phá hình học plume, số không so được với bảng cal | bỏ cách đó |

---

## 8. Cách chạy lại

```bash
P="CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=."
$P /opt/anaconda3/bin/python .scratch/tmp/features_compare.py    # §2
$P /opt/anaconda3/bin/python .scratch/tmp/score_novarm.py 12     # §3 (không warm)
$P /opt/anaconda3/bin/python .scratch/tmp/score_carframe.py 12   # §3 (warm hệ-xe)
$P /opt/anaconda3/bin/python .scratch/tmp/stage_trace.py         # §4
```

Artifact: `.scratch/tmp/{features_compare,score_novarm,score_carframe,stage_trace}.json`.

Không sửa file nào trong `spray/` hay `scripts/` cho phép đo này.

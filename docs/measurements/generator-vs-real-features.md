# Generator vs spray thật — so sánh đặc trưng

Đo ngày **2026-11-28**. Nhánh `scorecard-paper`, worktree `/Users/huynguyen/projects/bevfusion-scorecard`.

Trả lời một câu: **generator hiện tại có bao nhiêu đặc trưng của spray thật, và thiếu ở đâu.**

Nhãn bằng chứng: `[ĐO]` đo được trong repo này · `[PAPER]` nguyên văn paper ·
`[PAPER-graph]` đọc đồ thị · `[CHỌN]` lựa chọn của repo không có nguồn ngoài.

---

## 1. Điều kiện so sánh

| | |
|---|---|
| Vế thật | RoadSpray `Crafter_static`, artifact `.scratch/roadspray-cal/tmp/plume_crafter_v5.jsonl` (3858 frame) |
| Vế sinh | generator hiện tại, `PlumeConfig()` mặc định, 3–12 seed |
| Hộp đo | sau mặt đuôi xe, dài **L = 20 m**, rộng 3,4 m, cao 0,15–1,5 m trên mặt đường `[CHỌN]` |
| Gom cụm | cắt lát **Δ = 1,0 m** theo độ sâu, DBSCAN góc 0,7° / minPts 3 mỗi lát `[PAPER]` §III-A |
| Cửa sổ xe | 2 cự ly, ghi rõ ở từng bảng |

Bán kính cụm = khoảng cách xa nhất từ tâm cụm tới điểm thành viên `[PAPER]` §III-B
nguyên văn: *"the radii r_cl are set to the maximum distance of detections to the respective cluster center"*.

Hai vế dùng **cùng** toán tử. Vế sinh không được đo bằng toán tử riêng.

---

## 2. Đặc trưng từng cụm — cửa sổ 18–38 m

Cửa sổ này là cửa sổ dựng bảng hiệu chỉnh `_CLUSTER_VISIBLE_BY_SPEED`.

| đại lượng | km/h | THẬT | SINH | tỉ lệ |
|---|---:|---:|---:|---:|
| bán kính p50 (m) | 50 | 0,349 | 0,334 | **1,04×** |
| | 100 | 0,292 | 0,378 | 0,77× |
| | 130 | 0,311 | 0,385 | 0,81× |
| điểm/cụm p50 | 50 | 5,0 | 6,0 | 0,83× |
| | 100 | 6,0 | 6,0 | **1,00×** |
| | 130 | 5,0 | 6,0 | 0,83× |
| điểm/cụm mean | 50 | 25,4 | 12,9 | 1,97× |
| | 100 | 13,3 | 10,8 | **1,24×** |
| | 130 | 12,3 | 13,0 | **0,95×** |

**Đọc:** bán kính và số điểm/cụm trung vị khớp. Sai lệch còn lại nằm ở **đuôi phân bố** —
ở 50 km/h, `p95` điểm/cụm của thật là **172,4** còn generator chỉ **44,3** (`3,89×`).
Thật có những cụm rất lớn mà generator không tạo được.

`[ĐO]` 2026-11-28, `scripts` đo trong `.scratch/tmp/features_compare.py`.

![Bán kính và số điểm mỗi cụm](../figs/fig1_features.png)

![Phân bố điểm/cụm — đuôi p95 là chỗ generator thiếu](../figs/fig2_distribution.png)

---

## 3. Số cụm/frame — cự ly 50 m

Cự ly này là điều kiện của paper Fig. 11 `[PAPER]`: *"numbers of detections and numbers of
clusters in the spray plume from a Crafter at **50 m** distance"*. Cả hai vế đều ở trạng thái
plume đã phát triển — vế thật vì bag bắt đầu khi xe đã chạy, vế sinh vì xe đã chạy 50 m từ lúc khởi động.

| km/h | THẬT | n_frame | SINH | n_frame | min–max | sinh/thật |
|---|---:|---:|---:|---:|---:|---:|
| 50 | 1,33 | 69 | 1,19 | 84 | 0–5 | **0,89×** |
| 100 | 2,58 | 31 | 3,39 | 36 | 0–9 | **1,31×** |
| 130 | 3,04 | 25 | 2,12 | 24 | 0–6 | **0,70×** |

12 seed. Cửa sổ `45–55 m`, hộp và lát như §1. `[ĐO]` `.scratch/tmp/cpf_at_50m.py`.

![Số cụm/frame ở 50 m và tỉ lệ](../figs/fig3_cpf_50m.png)

Generator khớp trong dải **0,70–1,31×** — cùng bậc với độ bất định định nghĩa vùng mà
`docs/measurements/roadspray-static-clusters-by-speed.md` §6 đã ghi (±30–40 %).

**Phải đọc kèm cột `min–max`**: mỗi frame dao động 0–9 cụm, nên trung bình không đại diện
cho một frame đơn lẻ.

---

## 4. Ba giới hạn của phép so này

### 4.1 Hộp L = 20 m cắt mất plume ở tốc độ cao

`[ĐO]` phân bố độ sâu của cụm thật, cửa sổ 45–55 m:

| km/h | depth max (m) | % cụm ở 19–20 m | % cụm ở 18–20 m | bin cuối 18–20 có dày nhất? |
|---|---:|---:|---:|---|
| 50 | 5,32 | 0,0 % | 0,0 % | không áp dụng — không có cụm nào quá 10 m |
| 100 | 19,82 | 10,0 % | **18,8 %** | **có** (15 cụm, dày nhất) |
| 130 | 19,88 | 14,5 % | **22,4 %** | **có** (17 cụm, dày nhất) |

Nếu plume tự hết thì bin cuối phải thưa. Nó dày nhất nghĩa là plume còn tiếp tục ra ngoài
20 m và bị cắt ngang. **Hệ quả:** ở 100 và 130 km/h, giá trị **tuyệt đối** của số cụm là
chặn dưới. Tỉ lệ `sinh/thật` vẫn dùng được vì hai vế bị cắt y hệt nhau.

![Mật độ cụm theo độ sâu — cam là bin chạm biên hộp](../figs/fig4_rho_depth.png)

Ở 50 km/h không bị cắt: plume tan hết ở 5,3 m, hộp 20 m dư.

### 4.2 Số cụm phụ thuộc hộp L, không bất biến

`[ĐO]` số cụm/frame với cùng dữ liệu, chỉ đổi L:

| L (m) | 50 km/h | 100 km/h | 130 km/h |
|---|---:|---:|---:|
| 2 | 1,80 | 1,99 | 1,81 |
| 5 | 1,76 | 2,04 | 1,92 |
| 10 | 1,23 | 2,89 | 3,15 |
| 15 | 0,84 | 4,04 | 4,66 |
| 20 | 0,63 | 4,98 | 5,97 |

(số trong bảng là `N_region ÷ (L/d_step)` theo công thức paper §III-B; nếu phép chuẩn hoá
của paper đúng thì cột phải phẳng — nó không phẳng, biến thiên tới **9,5×**.)

Nguyên nhân: mật độ cụm **không phân bố đều** trong vùng sau xe, nên phép chia tuyến tính
theo `L` không bù được. `docs/measurements/roadspray-static-clusters-by-speed.md` §7 đã tự ghi
*"chưa quét độ nhạy L"*.

⇒ Số cụm ở §3 chỉ có nghĩa **khi nêu kèm điều kiện L = 20 m**. Không được trích riêng.

### 4.3 Ở cửa sổ 18–38 m, vế sinh bị cold-start

`[ĐO]` ở 100 km/h, cửa sổ 18–38 m chỉ có **6 frame**, và đó là frame 0–5 — state plume
khởi động rỗng. Bằng chứng: `depth p50` của cụm sống tăng đều qua từng frame

    0,00 → 2,35 → 4,59 → 5,81 → 7,33 → 9,18 (m)

tức plume đang tích luỹ, chưa ở trạng thái dừng. Số `cpf = 8,25` ở cửa sổ này là **chặn dưới**,
không phải năng lực của generator. Vì vậy §3 mới đo ở 50 m thay vì 18–38 m.

Đối chứng nội tại: ở cùng 100 km/h, số cụm **đang tồn tại** (`alive`) là **27,2**, so với bảng
hiệu chỉnh 35,86 — đạt 76 %. Nếu generator thật sự chỉ sinh 1/4 số cụm thì `alive` cũng phải
thấp; nó không thấp. Phần hao hụt nằm ở khâu **alive → detection-cluster**, không phải khâu sinh.

---

## 5. Kết luận

| đặc trưng | đạt? | ghi chú |
|---|---|---|
| bán kính cụm | **đạt** | p50 lệch 0,77–1,04×; đuôi p95 của thật dài hơn |
| điểm/cụm (trung vị) | **đạt** | p50 lệch 0,83–1,00× |
| điểm/cụm (đuôi) | **không đạt** | p95 @50 km/h: thật 172,4 vs sinh 44,3 |
| số cụm/frame @50 m | **đạt trong ±30 %** | 0,70–1,31×, 12 seed |
| số điểm/frame | **không đạt** | xem `plume-scorecard-vs-static.md` |

Generator **khớp phân bố bán kính và trung vị điểm/cụm** — hai đại lượng lấy trực tiếp từ paper
(`r_cl` lognormal µ=−1,2 σ=0,8 `[PAPER]` Fig. 5; `P_det` µ=−2,3 σ=1,1 `[PAPER]` Fig. 7).
Generator **không tạo được cụm lớn** như thật, và **không mô phỏng suy giảm theo cự ly**
(`pdet_range_exponent` đang bằng 0).

---

## 6. Cách chạy lại

```bash
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
    .scratch/tmp/features_compare.py      # §2
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
    .scratch/tmp/cpf_at_50m.py 12         # §3
```

Artifact: `.scratch/tmp/features_compare.json`, `.scratch/tmp/cpf_at_50m.json`.

Không sửa file nào trong `spray/` hay `scripts/` cho phép đo này.

---

## 7. Điều KHÔNG được trích từ doc này

- Không trích **số cụm/frame** mà bỏ điều kiện `L = 20 m` và cự ly.
- Không dùng **`mean` điểm/cụm** thay cho `p50` (phân bố đuôi dài, hai thống kê chênh 5×).
- Không kết luận generator "thiếu cụm" từ cửa sổ 18–38 m — đó là cold-start (§4.3).
- Không so `alive` với số cụm hiệu chỉnh — hai tầng khác nhau (`alive` trước raycast,
  bảng hiệu chỉnh đo sau DBSCAN).

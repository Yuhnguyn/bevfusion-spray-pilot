# Ticket 05 — Scorecard theo **3 tiêu chí Paper A** (Fig. 11a, Fig. 12, Fig. 11b)

**Skill:** không
**PHỤ THUỘC:** ticket 03 đã xong và đã commit (`69b32ca`).

## MÔI TRƯỜNG — làm việc trong worktree riêng, KHÔNG phải repo chính

```
thư mục làm việc : /Users/huynguyen/projects/bevfusion-scorecard
nhánh            : scorecard-paper   (cắt từ nuscenes-train @ b166a52)
repo chính       : /Users/huynguyen/projects/bevfusion-spray-pilot  ← KHÔNG sửa, KHÔNG cd sang
```

`data/` và `.scratch/tmp` trong worktree là **symlink** sang repo chính — đọc bình thường, nhưng
**không** commit chúng, không `rm -rf` chúng, không ghi file mới vào `.scratch/tmp` bằng cách
`rm` thư mục (sẽ xoá dữ liệu thật của repo chính).

Mọi lệnh git chạy trong `/Users/huynguyen/projects/bevfusion-scorecard`. Commit ở đó, nhánh
`scorecard-paper`. **Không** merge vào `nuscenes-train` — PM làm việc đó sau khi nghiệm thu.

Baseline test trong worktree (`2026-11-28`, đo rồi): **211 passed**.

## Mục tiêu (một câu)

Dựng script in bảng so sánh generator vs spray thật theo **đúng 3 tiêu chí validation của paper
Linnhoff 2022 §V-A**, ở **cùng điều kiện hình học paper** (xe ở 50 m, ego đứng yên) — trả lời câu
"generator đang có bao nhiêu đặc trưng của spray thật, theo thước của paper".

## Bối cảnh — đọc kỹ, đây là chỗ dễ làm sai nhất

Paper (arXiv 2212.08558, text local `~/.hermes/cache/scratch/a.txt`) §V-A "A. Validation of the
Simulation" dùng đúng **3** tiêu chí:

| # | Paper | Nguyên văn | Đại lượng |
|---|---|---|---|
| **P1** | Fig. 11a | *"the total number of detections is evaluated and illustrated in Fig. 11a … detections lie within the spread of the measurements"* | **tổng số detection của plume** trong một scan, theo tốc độ xe (50–130), tách 2 mức nước |
| **P2** | Fig. 12 | *"Cumulative distribution of number of detections over range … The origin of these plots is the origin of the sensor"* | **CDF(range)** 0–50 m, trục x = khoảng cách từ **gốc cảm biến**, mỗi tốc độ một đường |
| **P3** | Fig. 11b | *"the inhomogeneity is evaluated with a clustering algorithm … similar range of cluster counts with an upwards trend over object speed"* | **số cụm/frame** (DBSCAN) theo tốc độ |

**Hình học của paper** (nguyên văn §IV-A): *"the ego vehicle is **stationary** on the right lane and an
object vehicle is **passing** on the left lane"*, các figure ghi *"from a Crafter **at 50 m distance**"*.
⇒ Kịch bản đúng = **ego đứng yên, xe ở 50 m**. RoadSpray `*_static` là ego đứng yên, xe chạy **ra xa**
qua ego ⇒ trùng khớp ở đúng những frame `rear_range`/`car_range` ≈ 50 m.

**Paper KHÔNG cho ngưỡng.** Không có con số PASS/FAIL nào. Vì vậy bảng của ticket này **không** được
in chữ PASS/FAIL. Nó in số + tỉ lệ + độ lệch, và một cột `khớp paper?` chỉ được ghi khi paper có phát
biểu định tính tương ứng (P1: *"within the spread"*; P3: *"similar range"*) — còn P2 paper **tự nhận
có lệch** ở 80–110 km/h.

## Việc phải làm

### 1. Mốc neo 50 m — chốt bằng số, không chọn mò

Có hai cách neo "xe ở 50 m": `car_range` (tâm xe) và `rear_range` (mặt đuôi). Paper không nói rõ.
**Phải in CẢ HAI** mốc (`car_range ≈ 50±5` và `rear_range ≈ 50±5`) và nói trong cột ghi chú rằng
paper không phân biệt. Không được chọn một cái rồi bỏ cái kia.

Dung sai: `±5 m`. Ghi thêm số frame mỗi ô — ô nào < 10 frame thì in `n=?` và **không** kết luận.

### 2. P1 — tổng detection, đọc từ artifact CÓ SẴN

Không chạy lại generator cho P1 ở static. Nguồn đã đo sẵn (2026-11-19, script
`scripts/measure_cdf_over_range.py`):

```
.scratch/tmp/cdf/real_static.jsonl   # 2523 frame; key n_spray, car_range, rear_range, itr_after_water
.scratch/tmp/cdf/gen_static.jsonl    # 2163 frame; key n_det,   car_range, rear_range
```

**CẢNH BÁO — hai artifact này CŨ.** `gen_static.jsonl` đo 2026-11-19, **trước** ticket 02b (`a0be065`,
2026-11-27: `RADIUS_SIGMA` 0,72→0,8, `RADIUS_MAX_M` 2,0→`inf`) và trước A10. Vì vậy:

- P1/P2 **phải chạy lại** vế sinh bằng code hiện tại, không dùng `gen_static.jsonl`.
  Dùng `scripts/measure_cdf_over_range.py --mode gen-static` (mode đã có, không sửa script), cờ ghi
  file là **`--gen-static-jsonl`** (KHÔNG phải `--out`; xem `--help`), ghi ra
  `.scratch/tmp/cdf/gen_static_NEW.jsonl`, rồi so số mới với số cũ và **in cả hai** trong báo
  cáo — chênh lệch chính là tác động của ticket 02b, thông tin có giá trị.
  (`--seeds` default 4; `--speeds` default đủ 9 tốc độ 50–130.)

  ⚠️ Trong `.scratch/tmp/cdf/` có sẵn `gen_static_2026-11-28.jsonl` (10:35 hôm nay) — **nguồn gốc
  chưa xác định**, không ai ghi lại nó chạy bằng code nào. **Không dùng file đó.** Chạy lại và ghi
  thành tên khác; nếu muốn đối chiếu thì ghi chú "khớp/không khớp với file mồ côi kia" như một quan
  sát, không phải nguồn số.

  Số đã biết để kiểm tra sức khoẻ (đo sơ bằng tay, chỉ để phát hiện làm sai, **không** phải đích):
  bản CŨ 19/11 cho det/frame ≈ 17,4 / 178,5 / 1052,7 ở `car_range` 50±5 m cho 50/80/130 km/h;
  bản MỚI sửa bởi ticket 02b rơi xuống ≈ 22,2 / 70,0 / 75,2. Nếu số của bạn rơi vào bậc 10³ thì
  đang dùng code cũ hoặc nhầm file.
- Vế thật (`real_static.jsonl`) đo trên dữ liệu RoadSpray, không phụ thuộc code generator ⇒ dùng lại
  được, nhưng phải nói rõ nó đo ngày 2026-11-19.

**Mức nước**: paper tách `wet` (ướt đẫm) và `moist` (ẩm). RoadSpray static có `itr_after_water` 1/3/5
(1 = ướt nhất). In **hai cột**: `itr=1` và `gộp 1+3+5`, nhãn rõ — đừng trộn rồi gọi là "wet".

### 3. P2 — CDF range 0–50 m

Cùng hai artifact ở §2. Đại lượng: `range = |p|` từ **gốc cảm biến**, `range_hist` đã có sẵn trong
JSONL (250 bin 1 m). CDF chuẩn hoá trong 0–50 m; phần >50 m báo riêng (`n_beyond_hist`), không bỏ
im lặng.

In `CDF(10)`, `CDF(20)`, `CDF(30)`, `KS` (Kolmogorov–Smirnov max |ΔCDF| trên 0–50 m) và vị trí KS.
Thêm ground truth để đọc được: paper **tự nhận** ở 80–110 km/h *"detections in the simulation are
visible at a greater distance"* (sinh **xa hơn** thật) ⇒ nếu ta ra chiều ngược thì đó là phát hiện
mới, phải nói rõ, không được im.

### 4. P3 — số cụm/frame

Nguồn: `.scratch/roadspray-cal/tmp/plume_crafter_v5.jsonl` (3858 frame, **chỉ Crafter** — đúng như
paper, paper chỉ định lượng Crafter). Đọc `rear_by_width["1.0"]` (lát Δ=1,0 m, cột chuẩn thức).

**Recipe chốt của repo** (`docs/measurements/roadspray-static-clusters-by-speed.md` §9.1) — tái lập
được chính xác tuyệt đối, đã validate ngược:

```
lọc: 18 <= car_range <= 38 m
cpf = mean(len(frame["rear_by_width"]["1.0"]))            # @50 → 9,04 · @100 → 35,86 · @130 → 33,08
r50 = median(radius của mọi cụm)                          # @50 → 0,349 · @100 → 0,292 · @130 → 0,311
rsig = std(log(radius), ddof=0)                           # @50 → 0,754 · @100 → 0,727 · @130 → 0,714
```

Ba số `cpf` này **phải** ra đúng 9,04 / 35,86 / 33,08 (±0,01) — nếu không, recipe đã sai, DỪNG và báo PM.

**Vế sinh cho P3 phải chạy mới** (cùng lý do §2): dùng đúng toán tử
`static_slice_cluster_sizes()` trong `scripts/measure_plume_size_tail.py` (lát Δ=1,0, DBSCAN 0,7°/minPts
3, hộp 3,4 × 1,5 m, sâu 20 m). Đo ở kịch bản QĐ14 (ego đứng yên, xe 18→200 m), 8 seed × 120 frame —
tức chạy `scripts/measure_plume_size_tail.py --seeds 8 --frames 120` và đọc các key `n_cluster_slice`,
`r50_slice`, `rsig_slice`. **Không sửa script đó.**

⚠️ **Ô 50 km/h của P3 là 18–38 m, không phải 50 m** — vì dữ liệu RoadSpray ở 50 km/h có plume tan
trước khi xe tới 50 m. Paper Fig. 11b là của 50 m. Phải ghi rõ trong cột ghi chú rằng ô 50 km/h lệch
điều kiện cự ly so với paper, và **không** so nó với Fig. 11b.

Ngoài ra in thêm bảng "cụm/frame ở đúng 50 m" (`50±5 m`) để thấy recipe §9.1 lệch bao nhiêu — đo được
là 1,6 cụm/frame @100 km/h so với 35,86 khi lọc 18–38 m. Chênh này là do **cửa sổ cự ly**, phải nói.

### 5. Script mới: `scripts/scorecard_paper_3criteria.py`

- `--json-out` default `.scratch/tmp/scorecard_paper_<YYYY-MM-DD>.json`, `--md-out` default rỗng.
- Ba khối in: `P1` / `P2` / `P3`, mỗi khối một bảng ASCII, kèm `n` mỗi ô.
- Mỗi khối có một dòng `NGUỒN:` ghi đường dẫn artifact + ngày đo + có-chạy-lại-không.
- Đầu output in một khối `ĐIỀU KIỆN` nêu: ego đứng yên, xe 50±5 m, hai mốc neo, mức nước, và câu
  **"paper không cho ngưỡng PASS/FAIL"**.
- Ghi JSON: mọi số + `git rev-parse HEAD` + `params` của generator.

### 6. Test: `tests/test_scorecard_paper_3criteria.py`

Bốn test, không chạy generator:

1. **Recipe P3 tái lập**: từ `plume_crafter_v5.jsonl` (nếu file tồn tại; nếu không thì `pytest.skip`)
   tính cpf @50/100/130 và assert 9,04 / 35,86 / 33,08 ±0,01.
2. **CDF là hàm thuần**: histogram giả một bin ⇒ CDF đúng; histogram rỗng ⇒ trả NaN, không chia 0.
3. **KS đối xứng**: `ks(a,b) == ks(b,a)` và `ks(a,a) == 0`.
4. **Ô < 10 frame bị đánh dấu**: hàm chấm nhận `n=5` phải trả cờ `insufficient`, không trả số.

## Ràng buộc

- **KHÔNG sửa** `spray/`, `scripts/measure_plume_size_tail.py`, `scripts/measure_cdf_over_range.py`,
  `scripts/roadspray_static_depth_profile.py`.
- **KHÔNG** in chữ PASS/FAIL cho bất kỳ tiêu chí nào — paper không có ngưỡng.
- **KHÔNG** đổi recipe P3 (18–38 m, Δ=1,0) để "cho khớp paper". Paper ở 50 m; ta ghi rõ lệch điều kiện.
- **KHÔNG** dùng `gen_static.jsonl` cho P1/P2 — nó là số cũ trước ticket 02b.
- Không `git commit`.

## Cách chạy Python trong repo này (bắt buộc)

`python` / `python3` / `pytest` trần **hỏng** (conda plugin crash). Dùng đúng:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
    scripts/scorecard_paper_3criteria.py
```

**KHÔNG dùng** `python`, `python3`, `pip`, `conda`. Baseline test tại **2026-11-28**: **211 passed**.
Số thật khác ⇒ DỪNG, báo PM.

Thời gian ước: P1/P2 chạy lại vế sinh ≈ 3–4 phút (9 tốc độ × 3 seed); P3 ≈ 5 phút (8 seed × 120 frame).

## Xong khi

1. `scripts/scorecard_paper_3criteria.py` chạy default, in 3 khối bảng + khối ĐIỀU KIỆN.
2. Số P3 khớp 9,04 / 35,86 / 33,08 (test 1 xanh).
3. `pytest -q` toàn repo xanh, ghi số đếm được vào báo cáo.
4. Báo cáo PM (<50 dòng): 3 bảng thu gọn, **so sánh `gen_static` cũ vs mới** (chênh = tác động 02b),
   và 3 câu trả lời cho 3 tiêu chí kèm số — không dùng chữ PASS/FAIL.

Commit message đề xuất: `feat(scorecard): 3 tiêu chí validation của paper, cùng hình học 50 m (ticket 05)`

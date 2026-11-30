# Ticket 14 — kiểm thứ hạng pseudo trước khi tin nó

**Skill:** không
**PHỤ THUỘC:** T23 (`scripts/ab_eval.py`) đã commit. Ticket này **mở rộng** T23,
không viết lại.

## Vấn đề, phát biểu bằng số

Ở ticket 08 tôi chốt pseudo box "train-only, không dùng cho test" với lý do:
*"pseudo scene `itr_after_water` 2…6 (khô hơn) ⇒ đổi cả phân bố spray"*.

**Lý do đó sai.** Đo lại `spray/plume_context.py:220-243`:

```python
WFH_MIN_MM = 0.1
WFH_MAX_MM = 1.2
value = WFH_MIN_MM + rng.exponential(1.0)          # clip [0.1, 1.2]
payload = f"wfh:{scene_token}:{epoch}:{base_seed}"  # rút THEO SCENE
```

Generator rút `wfh` **mù theo scene**, không đọc `itr_after_water`. Arm A và arm B
nhận **cùng** một `wfh` trên cùng frame ⇒ paired A/B tự khử biến đó. "Scene khô
hơn" chỉ chặn việc **so số tuyệt đối với paper**, không chặn việc **so Δ(A,B)**.

Nên pseudo **dùng được** để so A/B. Nhưng còn một đường thiên lệch **có hướng**
chưa loại trừ, và đó là lý do ticket này tồn tại.

## Ba lý do pseudo KHÔNG làm hàng quyết định (đo được)

**1. Mỗi frame đúng một box.**

```
human  : frames=2587   box/frame p50=1  mean=1.00  tổng=2587
pseudo : frames=14763  box/frame p50=1  mean=1.00  tổng=14763
```

`scripts/build_sspp_pseudo_boxes.py:512` cũng chỉ so `boxes[0]` với box pseudo.
Bài toán là "tìm chiếc xe dẫn đường", không phải detect mọi vật. mAP trên
1 box/frame là thống kê thô: một frame trượt làm recall nhảy `1/N`.

**2. Nhãn là hàm của chính point cloud.**

```python
labels = DBSCAN(eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(points_xyz)
best = cluster đông điểm nhất   # _largest_cluster
```

Chấm trên nhãn này là đo "mạng có tái tạo được quy tắc gom cụm hình học", không
phải "mạng có nhìn ra xe". Hai thứ khác nhau, và cái thứ nhất dễ đạt hơn.

**3. Số tuyệt đối không so được với paper.**

```
36 human scene     itr = 1     264 điểm/frame @50–70 m
171 pseudo scene   itr 2…6     122 điểm/frame @50–70 m     ← gấp 2,2× thưa hơn
```

(`docs/measurements/following-scenario-density.md:75`.) Khác **độ khó**, không
khác nhãn. So số tuyệt đối là so hai bài khác nhau.

## Việc phải làm: kiểm thứ hạng

**Giả thuyết cần loại trừ** (chưa đo, đây là lý do làm ticket): arm B được train để
**tách điểm xe ra khỏi nhiễu spray**. Pseudo label được sinh bằng DBSCAN — cũng là
bài toán tách cụm. Nên arm B có thể **trông** tốt hơn trên pseudo vì khớp đúng kỹ
năng đó, không phải vì giỏi hơn thật. Thiên lệch **có hướng** ⇒ paired A/B **không**
tự khử (paired khử biến gây nhiễu *đối xứng*, không khử ưu thế một phía).

**Phép kiểm:** chấm cùng hai checkpoint trên hai bộ test, so **thứ hạng**.

```
        test human (954 fr)   test pseudo (6012 fr)
arm A          ?                     ?
arm B          ?                     ?
```

- hai cột **cùng chiều** ⇒ pseudo dùng được làm chỉ báo sớm (CI hẹp, chạy nhanh);
- hai cột **ngược chiều** ⇒ pseudo thiên vị, **không** được báo số pseudo cho thí
  nghiệm này, chỉ còn hàng human n=36.

## Yêu cầu kỹ thuật

Thêm vào `scripts/ab_eval.py` (đã có ở T23), **không** tạo script mới.

### 1. Chế độ chạy cả hai bộ trong một lần

Thêm cờ:

```bash
--rank-check    # chấm cả human và pseudo, in RANK, và CHẶN nếu lệch
```

Khi bật, script:

1. chấm mọi `--checkpoint` trên `--human-only` (36 scene, 954 frame test);
2. chấm lại trên pseudo (`--allow-pseudo-eval`, 207 scene, 6012 frame test);
3. tính metric chính cho từng arm trên từng bộ;
4. in `RANK` và trả mã thoát.

### 2. Định nghĩa "thắng" phải cố định, không tuỳ nghi

Metric chính: **`recall` pooled**, tie-break bằng **`fp_per_frame`** (thấp hơn
thắng). Viết thành hàm để test được:

```python
def arm_winner(scores: dict[str, dict]) -> str:
    """Tên arm thắng theo (recall desc, fp_per_frame asc, tên asc).

    Tie-break theo tên để kết quả **tất định** — không phụ thuộc thứ tự dict.
    """
```

`--checkpoint` được đặt tên qua `--checkpoint-name` song song (hoặc suy từ stem:
`arm_a.pth` → `A`). Không tự bịa thứ tự.

### 3. Marker in ra

```
RANK human=A>B pseudo=B>A match=0
RANK human=A>B pseudo=A>B match=1
RANK_DETAIL arm=A human_recall=0.4120 pseudo_recall=0.5080
RANK_DETAIL arm=B human_recall=0.4310 pseudo_recall=0.5020
```

- `match=0` ⇒ **in thêm** `RANK_MISMATCH` và `SystemExit(3)`. Không được im lặng
  đi tiếp rồi để người đọc báo cáo nhầm.
- Chỉ so **A với B**. Model 0 (baseline) chấm được nhưng không tham gia so thứ hạng
  — nó không phải một arm của thí nghiệm.

### 4. Dòng chặn trong báo cáo

`--rank-check` bật mà `match=0` ⇒ ghi vào `--out` JSON một khoá
`"pseudo_usable": false` + `"reason": "rank mismatch"`. Bất kỳ script nào đọc JSON
đó để làm bảng báo cáo phải đọc khoá này trước.

## Test — `tests/test_ab_eval.py`, thêm 3 test (≥ 8 tổng)

| # | test | khẳng định |
|---|---|---|
| 1 | `test_arm_winner_uses_recall_then_fp` | recall cao thắng; hoà recall thì fp thấp thắng |
| 2 | `test_arm_winner_is_deterministic_on_ties` | hoà cả hai ⇒ tên nhỏ hơn thắng, gọi 2 lần cùng kết quả |
| 3 | `test_rank_mismatch_blocks_pseudo_reporting` | `match=0` ⇒ `SystemExit(3)` + `pseudo_usable=False` trong JSON |

Test 3 phải chạy **không** cần checkpoint thật: cho hàm nhận sẵn dict score.

## Thứ tự làm

1. Viết 3 test (đỏ).
2. Thêm `arm_winner` + in `RANK` + chặn `match=0`.
3. `pytest tests/test_ab_eval.py -q` → **≥ 8 passed**.
4. `pytest -q` toàn repo → **382 + 3 = 385 passed**.

## Cách chạy Python (bắt buộc)

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
```

`python`/`python3`/`pytest`/`pip`/`conda` trần **hỏng** (conda 23.9.0 plugin).

**Baseline: 382 passed.**

## Ràng buộc

- **KHÔNG** sửa `mit/bevfusion/` (pin, ADR 0001).
- **KHÔNG** sửa `tests/test_ab_config.py`, `tests/test_patch_dbinfos.py`.
- **KHÔNG** đổi định nghĩa metric của T23 — chỉ **thêm** `RANK`.
- Không `git commit`.

## Xong khi

1. `pytest tests/test_ab_eval.py -q` → **≥ 8 passed**
2. `pytest -q` → **385 passed**, 0 failed
3. `git status --short mit/` → rỗng
4. Trả lời có kèm: output của 3 test mới, và một lần chạy `--rank-check` giả
   (dùng score bịa) in đúng `RANK ... match=0` rồi `SystemExit(3)`.

## Ghi chú cho người viết báo cáo

Nếu `match=1`: vẫn **không** báo số tuyệt đối từ pseudo. Thứ hạng khớp chỉ nói
pseudo **xếp hạng đúng**, không nói pseudo **đo đúng độ lớn**. Câu được phép viết:
*"trên hàng phụ 207 scene, arm B cao hơn arm A về recall, cùng chiều với hàng human
36 scene; độ lớn tuyệt đối không so được với paper vì pseudo scene `itr 2…6`."*

Nếu `match=0`: viết đúng một câu — *"pseudo không dùng được làm chỉ báo: thứ hạng
A/B ngược chiều giữa hai bộ test; kết luận chỉ dựa trên 36 scene human
(MDE 0,90 det/frame)."*

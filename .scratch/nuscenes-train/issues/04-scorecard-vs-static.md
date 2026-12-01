# Ticket 04 — Scorecard 3 tiêu chí: generator plume vs đích calibration RoadSpray static

**Skill:** không
**PHỤ THUỘC:** ticket 03 (`substeps`) phải xong + đã commit. Nếu `git status` còn `M spray/plume.py` hoặc
`M spray/plume_state.py` ⇒ **DỪNG, báo PM**. Không dispatch song song vì cùng ghi `spray/`.

## Mục tiêu (một câu)

Dựng **một** script tái lập được in bảng "generator đang có bao nhiêu đặc trưng của spray thật", chấm
đúng **3 tiêu chí Gate B** đã đăng ký trước, đọc đích từ file JSON có sẵn — không chép số vào code.

## Bối cảnh

Dự án kiểm chứng augmentation plume spray cho detector 3DOD (BEVFusion LiDAR-only) trên SSPP.
Generator `spray/` lấy tham số từ paper Linnhoff 2022 + đo trên RoadSpray `*_static` (ADR-0006 D2).

Người dùng hỏi: *"generator hiện tại đang có bao nhiêu điểm đặc trưng của spray thật"*.
Câu trả lời phải là bảng 3 dòng × 3 tiêu chí, không phải văn xuôi.

**Ba tiêu chí Gate B** (đã đăng ký trước, KHÔNG được thêm/bớt/đổi ngưỡng):

| # | tiêu chí | ngưỡng |
|---|---|---|
| (a) | điểm/frame, sinh ÷ thật | `[0,7 ; 1,5]` |
| (b') | profile độ sâu 2 m/bin: `max_k |share_sinh(k) − share_thật(k)| / share_thật(k)` trên các bin chứa **90 % mass THẬT**, **và** `trail90` | dev ≤ **0,30**; trail90 trong **±25 %** |
| (c) | CI95 half-width của (a) qua seed | ≤ **25 %**; vượt ⇒ in `NHIỄU`, không kết luận |

## Việc phải làm

### 1. Đọc đích từ file, không hard-code

File đích đã có, **đã commit**: `docs/measurements/roadspray-static-depth-targets.json`

Cấu trúc (đọc đúng key, đừng suy):

```
targets["50"|"100"|"130"] = {
  points_per_frame: float,          # 85.09 / 202.56 / 208.86
  trail90_right_m: float,           # 6.0 / 44.0 / 52.0
  trail90_left_m: float,
  mass_le_20m_pct: float,           # 99.55 / 53.76 / 25.73
  depth_profile_per_frame: float[30],
  n_frames: int, n_bags: int
}
bin_edges_m = [0,2,4,...,60]        # 31 biên, 30 bin
criteria = {a:..., b:..., c:...}     # ngưỡng, đọc từ đây — không viết số vào code
```

Nguồn: `.scratch/roadspray-cal/tmp/depth_geom50.jsonl` + `depth_geom100_130.jsonl`, gộp bằng
`scripts/roadspray_static_depth_profile.py --mode aggregate`. Tài liệu:
`docs/measurements/roadspray-static-depth-profile.md` §5b (bộ `geom` là target chốt).

**KHÔNG** đọc md bằng regex để lấy số (cách cũ của `.scratch/tmp/a3_eval.py`). Đọc JSON.

### 2. Đo vế generator — **tái dùng**, không viết lại dụng cụ

`scripts/measure_plume_size_tail.py` đã có đúng kịch bản cần (QĐ14: ego đứng yên, xe chạy 18→200 m,
profile 0–60 m bin 2 m, mask ±5 m / 0,15–3,0 m, bỏ hộp 3D thân xe). Tái dùng qua import:

```python
import measure_plume_size_tail as m   # sys.path có "scripts"
table  = m.production_table()
run    = m.measure_speed(speed_kmh=100.0, seed=seed, table=table)
prof   = run["depth_profile_masked"]        # list[30] điểm/frame mỗi bin
det    = run["det_masked_frame"]            # điểm/frame
trail  = run["depth_trail90_masked_m"]      # mét
```

Chữ ký đã kiểm: `measure_speed(speed_kmh, seed, table, spawn_scale=None, radius_sigma=None,
streak_scale=None, p_det_scale=1.0, class_name='crafter')`. Không truyền `spawn_scale`/`radius_sigma`/
`streak_scale` ⇒ dùng default của `PlumeStateConfig` (đó là cái cần đo).

**Không sửa `scripts/measure_plume_size_tail.py`.** Nếu cần thứ nó không trả, thêm hàm vào script mới.

### 3. Script mới: `scripts/scorecard_plume_vs_static.py`

Yêu cầu:

- `--seeds` (default **8**), `--frames` (default 120 — như nghiệm thu A3), `--speeds` (default `50,100,130`),
  `--targets` (default `docs/measurements/roadspray-static-depth-targets.json`),
  `--json-out` (default `.scratch/tmp/scorecard_<YYYY-MM-DD>.json`), `--md-out` (default rỗng = không ghi).
- Chấm đúng 3 tiêu chí ở trên, in bảng ASCII:

```
km/h  điểm/f (sinh/thật)   trail90 (sinh/thật)   profile max|Δ|  CI95   (a)   (b')  (c)
  50   13.3 / 85.1 = 0.16x    2.5 / 6.0 = 0.42x        138%        ±14%  FAIL  FAIL  PASS
```

- Với (b') in **thêm** bin tệ nhất: `0-2m: sinh 93.3% vs thật 39.2%`.
- Dòng tổng: `KẾT LUẬN: đạt (a) 0/3 · (b') 0/3 · (c) 2/3` — đếm máy, không viết tay.
- `(c)` tính bootstrap theo seed, **cùng cách** `measure_plume_size_tail.main()` đang làm
  (`np.random.default_rng(12345)`, 2000 lần, half-width = 0,5·(p97,5 − p2,5)).
- Ghi JSON: mọi số đo + mọi ngưỡng + `targets_path` + `git rev-parse HEAD` + params đã dùng.

### 4. Test: `tests/test_scorecard_plume_vs_static.py`

Bốn test, **không** chạy generator (nhanh, không seed):

1. **Đọc đích**: `points_per_frame` của 3 tốc độ khớp 85.09 / 202.56 / 208.86 (±0,01) và
   `len(depth_profile_per_frame) == 30 == len(bin_edges_m)-1`.
2. **Tiêu chí (a) là hàm thuần**: cho `(gen=85.09, real=85.09)` ⇒ PASS; `(gen=60, real=85.09)` ⇒ FAIL
   (0,70× nằm đúng biên — dùng `59.5` để chắc chắn ngoài dải; ghi rõ trong test).
3. **Tiêu chí (b') profile**: profile giả **bằng hệt** thật ⇒ dev = 0 ⇒ PASS; đổi **một** bin trong
   vùng 90 % mass lên 2× ⇒ FAIL, và test khẳng định bin tệ nhất trả về đúng index đó.
4. **Vùng 90 % mass là của THẬT, không của sinh**: profile thật dồn 99,5 % vào 2 bin đầu (50 km/h);
   profile sinh dồn vào 2 bin **cuối** ⇒ test khẳng định vùng được chọn theo thật (2 bin đầu), nên
   dev phải bắt được lệch ở đó.

## Ràng buộc

- **KHÔNG sửa** `spray/`, `scripts/measure_plume_size_tail.py`, `scripts/roadspray_static_depth_profile.py`,
  `docs/measurements/roadspray-static-depth-targets.json`.
- **KHÔNG** thêm đặc trưng nào khác vào kết luận. `cụm/frame`, `r50`, `rsig`, `share≥50đ` **không**
  dùng: lệch toán tử cầu-vs-chuỗi 0,57–0,88× (R3 §0, `.scratch/roadspray-cal/tasks/R3-verification.md`).
  Nếu muốn in kèm thì in ở mục "chẩn đoán", **không** vào cột PASS/FAIL.
- Không đổi ngưỡng, không đổi cách tính trail90 (biên phải bin tại cumulative 90 %).
- Không `git commit`. Không xoá file ngoài `scripts/`, `tests/`, `.scratch/tmp/`.

## Cách chạy Python trong repo này (bắt buộc)

`python` / `python3` / `pytest` trần trong PATH **hỏng** (conda plugin crash). Dùng đúng:

```bash
CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python -m pytest -q
CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
    scripts/scorecard_plume_vs_static.py --seeds 8 --frames 120
```

**KHÔNG dùng** `python`, `python3`, `pip`, `conda`. Baseline test tại **2026-11-28**: `207 passed`
(sẽ là 211 nếu ticket 03 đã xong). Nếu số thật khác số này: **DỪNG, báo PM**.

Thời gian: 8 seed × 3 tốc độ × 120 frame ≈ 4–6 phút máy rảnh. Chạy `--seeds 2 --frames 60` để smoke
trước, nhưng **không kết luận** từ lượt smoke.

## Xong khi

1. `scripts/scorecard_plume_vs_static.py` chạy được với default, in bảng 3 tốc độ + dòng kết luận.
2. `tests/test_scorecard_plume_vs_static.py` có 4 test trên, **tất cả xanh**; và chứng minh test (2)/(3)
   bắt được lỗi: tạm đổi ngưỡng (a) thành `[0,05; 20]` ⇒ test (2) phải **đỏ**; hoàn lại.
3. `pytest -q` toàn repo xanh, đếm số và ghi vào báo cáo.
4. Báo cáo cho PM (<40 dòng): bảng 3 dòng kết quả thật, số test, đường dẫn JSON đã ghi, và
   **bin tệ nhất của từng tốc độ** kèm `sinh% vs thật%`.

Commit message đề xuất: `feat(scorecard): bảng 3 tiêu chí Gate B generator vs RoadSpray static (ticket 04)`

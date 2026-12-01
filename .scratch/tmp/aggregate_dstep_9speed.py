"""Ghép vế thật (v6, Δ = d_step chính xác) + vế sinh (9 tốc độ) -> bảng so sánh.

Đầu vào:
  .scratch/roadspray-cal/tmp/plume_crafter_v6_dstep.jsonl  — vế thật, 81 bag
    receding Crafter_static, 11 slice widths (9 giá trị d_step + 1.5/4.0 để kiểm
    chéo anchor với v5).
  .scratch/tmp/features_delta_dstep_gen9.json             — vế sinh, 8 seed × 9 tốc độ.

Đầu ra:
  .scratch/tmp/features_dstep_9speed.json  — số thô ghép.
  stdout — bảng markdown sẵn để đưa vào docs/measurements/generator-vs-real-features.md.

Kiểm chéo: cpf v6 @width 1.5/2.5/4.0 phải bằng cpf v5 cùng (bag, frame, width)
tại 50/100/130 km/h (pipeline không đổi, chỉ thêm widths).

  $env:PYTHONPATH=".;D:/VF/bevfusion-spray-pilot/.venv/Lib/site-packages"
  python .scratch/tmp/aggregate_dstep_9speed.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REAL_V5 = REPO / ".scratch/roadspray-cal/tmp/plume_crafter_v5.jsonl"
REAL_V6 = REPO / ".scratch/roadspray-cal/tmp/plume_crafter_v6_dstep.jsonl"
GEN = REPO / ".scratch/tmp/features_delta_dstep_gen9.json"
OUT = REPO / ".scratch/tmp/features_dstep_9speed.json"

CAL_LO, CAL_HI = 18.0, 38.0
SPEEDS = [50, 60, 70, 80, 90, 100, 110, 120, 130]
# Δ cũ (làm tròn) từng dùng cho 3 mốc — để định lượng khác biệt exact-vs-rounded
OLD_DELTA = {50: 1.5, 100: 2.5, 130: 4.0}
ANCHOR_WIDTHS = ("1.5", "2.5", "4.0")


def dstep(speed_kmh: float, dt: float = 0.1) -> float:
    return round(speed_kmh / 3.6 * dt, 4)


def boot(values: np.ndarray, rng: np.random.Generator, n: int = 2000) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if values.size < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, values.size, (n, values.size))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def p_from_list(values: list[float], q: float) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, q)) if arr.size else float("nan")


def main() -> None:
    gen = json.loads(GEN.read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261129)

    # --- kiểm chéo anchor: v6 phải tái lập v5 tại cùng width -----------------
    v5, v6 = {}, {}
    for line in REAL_V5.open(encoding="utf-8"):
        r = json.loads(line)
        if CAL_LO <= r["car_range"] <= CAL_HI:
            v5[(r["bag"], r["frame"])] = r
    for line in REAL_V6.open(encoding="utf-8"):
        r = json.loads(line)
        if CAL_LO <= r["car_range"] <= CAL_HI:
            v6[(r["bag"], r["frame"])] = r
    same = diff = 0
    for k, r6 in v6.items():
        r5 = v5.get(k)
        if r5 is None:
            continue
        for w in ANCHOR_WIDTHS:
            if r5["rear_by_width"].get(w) == r6["rear_by_width"].get(w):
                same += 1
            else:
                diff += 1
    anchor = f"kiểm chéo v6↔v5 (cùng width {ANCHOR_WIDTHS}): {same} khớp / {diff} khác"

    # --- bảng chính -----------------------------------------------------------
    rows, out = [], {"anchor_check": anchor, "cal_window_m": [CAL_LO, CAL_HI], "speeds": {}}
    for speed in SPEEDS:
        delta = dstep(speed)
        key = str(delta)
        # vế thật
        sel = [r for r in v6.values() if r["speed_kmh"] == speed]
        per_frame = [len(r["rear_by_width"][key]) for r in sel if key in r["rear_by_width"]]
        clusters = [c for r in sel for c in r["rear_by_width"].get(key, [])]
        real_cpf = float(np.mean(per_frame)) if per_frame else float("nan")
        real_n = [c["n"] for c in clusters]
        real_r = [c["radius"] for c in clusters]
        # vế thật với Δ cũ (chỉ 3 mốc) — định lượng khác biệt exact-vs-rounded
        old_cpf = None
        if speed in OLD_DELTA and OLD_DELTA[speed] != delta:
            ow = str(OLD_DELTA[speed])
            opf = [len(r["rear_by_width"][ow]) for r in sel if ow in r["rear_by_width"]]
            old_cpf = float(np.mean(opf)) if opf else None
        # vế sinh
        g = gen["speeds"][str(speed)]
        cpf_seed = np.asarray(g["cpf_per_seed"], dtype=np.float64)
        lo, hi = boot(cpf_seed, rng)
        gen_n = g["n_pts_per_cluster_list"]
        gen_r = g["radius_list"]
        gen_cpf = float(np.mean(cpf_seed))
        ratio = gen_cpf / real_cpf if real_cpf else float("nan")
        rows.append({
            "speed": speed, "delta": delta,
            "real_cpf": real_cpf, "gen_cpf": gen_cpf, "gen_ci": [lo, hi],
            "ratio": ratio, "old_delta_cpf": old_cpf,
            "real_n_p50": p_from_list(real_n, 50), "gen_n_p50": p_from_list(gen_n, 50),
            "real_n_p95": p_from_list(real_n, 95), "gen_n_p95": p_from_list(gen_n, 95),
            "real_n_max": p_from_list(real_n, 100), "gen_n_max": p_from_list(gen_n, 100),
            "real_r_p50": p_from_list(real_r, 50), "gen_r_p50": p_from_list(gen_r, 50),
            "real_n_frame": len(per_frame), "gen_n_seed": int(cpf_seed.size),
        })
        out["speeds"][str(speed)] = rows[-1]

    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    # --- markdown -------------------------------------------------------------
    print(anchor + "\n")
    print("## Số cụm/frame — Δ = d_step chính xác (bảng chính)\n")
    print("| km/h | Δ = \\|v\\|·0,1s (m) | thật | sinh | CI95 | tỉ |")
    print("|---:|---:|---:|---:|---|---:|")
    for r in rows:
        old = (f" (Δ cũ {OLD_DELTA[r['speed']]}: {r['old_delta_cpf']:.2f})"
               if r["old_delta_cpf"] else "")
        print(f"| {r['speed']} | {r['delta']:.3f} | {r['real_cpf']:.2f}{old} | "
              f"{r['gen_cpf']:.2f} | [{r['gen_ci'][0]:.2f}; {r['gen_ci'][1]:.2f}] | "
              f"**{r['ratio']:.2f}×** |")

    print("\n## Đặc trưng mỗi cụm (pooled mọi frame)\n")
    print("| km/h | điểm/cụm p50 thật | sinh | r p50 thật (m) | sinh | "
          "điểm/cụm p95 thật | sinh | max thật | sinh |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['speed']} | {r['real_n_p50']:.1f} | {r['gen_n_p50']:.1f} | "
              f"{r['real_r_p50']:.3f} | {r['gen_r_p50']:.3f} | "
              f"{r['real_n_p95']:.1f} | {r['gen_n_p95']:.1f} | "
              f"{r['real_n_max']:.0f} | {r['gen_n_max']:.0f} |")

    print(f"\nlưu {OUT}")


if __name__ == "__main__":
    main()

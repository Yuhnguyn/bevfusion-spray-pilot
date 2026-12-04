#!/usr/bin/env python3
"""Tái lập bảng calibration hiện tại (ADR-0009) từ `plume_crafter_v5.jsonl`.

Nguồn: RoadSpray `*_static`, hộp 20 m sau đuôi, DBSCAN Δ = 1,0 m.
Điều kiện: ``itr_after_water == 1`` (wfh = 1,0 mm), ``26 <= car_range < 30`` m.

Các bước in ra:
  1. N trung bình/frame theo tốc độ (đo trực tiếp 70–110; 50/60 không dùng).
  2. Fit bão hoà ``N(v) = N0 + (N∞−N0)(1−e^(−(v−50)/τ))``, weighted LS 1/√n,
     so AIC với tuyến tính/bậc 2.
  3. Bootstrap bag-level + leave-one-speed-out.
  4. Bảng chốt: 50/60 từ paper Fig. 4 (rate 0 / 3,0), 70–110 từ fit,
     120/130 ngoại suy; ``rate = N / K_box``.

Chạy::

    CONDA_NO_PLUGINS=true env -u PYTHONPATH /opt/anaconda3/bin/python \
        scripts/derive_cal_table_26_30.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from spray.plume import box_steady_state_factor  # noqa: E402

DEFAULT_JSONL = REPO / ".scratch/roadspray-cal/tmp/plume_crafter_v5.jsonl"
CAL_LO, CAL_HI = 26.0, 30.0
ITR = 1
V0 = 50.0
# Paper Fig. 4, fully covered: linear approximation (dashed) dùng để hiệu chuẩn.
PAPER_RATE = {50: 0.0, 60: 3.0}


def sat(v, n0, ninf, tau):
    return n0 + (ninf - n0) * (1.0 - np.exp(-(v - V0) / tau))


def load(path: Path):
    frames: dict[int, list[int]] = defaultdict(list)
    bags: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for line in path.open():
        rec = json.loads(line)
        if rec.get("itr_after_water") != ITR:
            continue
        if not (CAL_LO <= rec["car_range"] < CAL_HI):
            continue
        speed = int(round(rec["speed_kmh"]))
        count = len(rec["rear_by_width"].get("1.0", []))
        frames[speed].append(count)
        bags[speed][rec["bag"]].append(count)
    return frames, bags


def fit(x, y, n):
    return curve_fit(
        sat, x, y, p0=[11, 48, 15],
        sigma=1.0 / np.sqrt(n), absolute_sigma=False, maxfev=50_000,
    )[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    ap.add_argument("--bootstrap", type=int, default=4000)
    args = ap.parse_args()

    if not args.jsonl.is_file():
        raise SystemExit(f"không thấy {args.jsonl}")

    frames, bags = load(args.jsonl)
    speeds = np.array(sorted(frames), float)
    y = np.array([np.mean(frames[int(v)]) for v in speeds])
    n = np.array([len(frames[int(v)]) for v in speeds])

    print("\n## 1. Đo trực tiếp (26–30 m, itr=1)\n")
    print("| km/h | N (cụm/frame) | n frame |")
    print("|---:|---:|---:|")
    for v in speeds:
        print(f"| {int(v)} | {np.mean(frames[int(v)]):.1f} | {len(frames[int(v)])} |")

    p = fit(speeds, y, n)
    pred = sat(speeds, *p)
    res = y - pred
    rmse = float(np.sqrt(np.mean(res ** 2)))
    r2 = float(1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2))
    print("\n## 2. Fit bão hoà (weighted LS, v0=50)\n")
    print(f"N0 = {p[0]:.2f} · N∞ = {p[1]:.2f} · τ = {p[2]:.2f} km/h")
    print(f"RMSE = {rmse:.2f} · R² = {r2:.3f}")

    def aic(fn, p0):
        q = curve_fit(fn, speeds, y, p0=p0, sigma=1 / np.sqrt(n),
                      maxfev=50_000)[0]
        r = y - fn(speeds, *q)
        return len(speeds) * np.log(np.sum(r ** 2) / len(speeds)) + 2 * len(q)

    print("\n| mô hình | AIC |")
    print("|---|---:|")
    print("| tuyến tính | %.1f |" % aic(lambda v, a, b: a + b * (v - V0), [11, 0.5]))
    print("| bậc 2 | %.1f |" % aic(
        lambda v, a, b, c: a + b * (v - V0) + c * (v - V0) ** 2, [11, 0.5, 0]))
    print("| bão hoà | %.1f |" % aic(sat, p))

    rng = np.random.default_rng(42)
    boot = []
    for _ in range(args.bootstrap):
        yy = []
        for v in speeds:
            keys = list(bags[int(v)])
            pick = rng.choice(keys, len(keys), replace=True)
            yy.append(np.mean([c for k in pick for c in bags[int(v)][k]]))
        try:
            q = fit(speeds, np.array(yy), n)
            boot.append([sat(v, *q) for v in range(50, 131, 10)])
        except Exception:
            pass
    boot = np.array(boot)
    print("\n## 3. Bootstrap bag-level + LOO\n")
    print("| km/h | fit | CI95 bag |")
    print("|---:|---:|---|")
    for i, v in enumerate(range(50, 131, 10)):
        lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
        print(f"| {v} | {sat(v, *p):.1f} | [{lo:.1f}; {hi:.1f}] |")

    print("\nLOO (bỏ từng tốc độ):")
    for i, v in enumerate(speeds):
        keep = np.ones(len(speeds), bool)
        keep[i] = False
        q = fit(speeds[keep], y[keep], n[keep])
        print(f"  bỏ {int(v):>3}: N∞ = {q[1]:.1f} · N(120) = {sat(120, *q):.1f}"
              f" · N(130) = {sat(130, *q):.1f}")

    print("\n## 4. Bảng chốt (ADR-0009)\n")
    print("| km/h | N | K_box | rate | nguồn |")
    print("|---:|---:|---:|---:|---|")
    for v in range(50, 131, 10):
        if v <= 60:
            rate = PAPER_RATE[v]
            source = "[PAPER] Fig. 4"
        else:
            rate = None
            source = "[ĐO] (fit)" if v <= 110 else "[MÔ HÌNH]"
        n_value = rate * box_steady_state_factor(float(v)) if rate is not None else sat(v, *p)
        rate_out = n_value / box_steady_state_factor(float(v))
        print(f"| {v} | {n_value:.2f} | {box_steady_state_factor(float(v)):.3f} "
              f"| {rate_out:.3f} | {source} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Kiem cheo DON VI cum: bang `_CLUSTER_VISIBLE_BY_SPEED` vs dich do duoc.

Boi canh (ADR-0008 + plan stateless §4.1): hai dai luong khac don vi, rat de lan:

  A. bang cum `_CLUSTER_VISIBLE_BY_SPEED` = so cum SONG TRONG HOP 20 m sau
     duoi xe (Crafter). Day la ton kho cua mot cua so 20 m.
  B. plan §3 'spray/fr' = so DIEM spray tren frame hoat dong, trai 0-60 m.

Khong the so truc tiep. Muon kiem cheo phai qua `mass_le_20m` (phan khoi luong
spray nam trong 20 m dau) va qua `diem/cum` cua raycast.

Script in:
 1. bang A vs dich B (de thay chenh lech 2,4-16,8% neu nap nham don vi)
 2. so cum suy ra = A / mass_le_20m  (so cum phai sinh de phu ca 0-60 m)
 3. so cum 'alive full trail' theo ADR-0008 = rate x K_full
 4. ty le A / diem B  -- "neu dung bang A lam N_v thi spray/fr ra bao nhieu"

Chay: python scripts/check_cluster_unit_bridge.py
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, ".")
from spray.plume import (  # noqa: E402
    cluster_rate_for_speed,
    steady_state_alive_factor,
    visible_cluster_count_for_speed,
)

TARGETS = pathlib.Path("docs/measurements/roadspray-dynamic-depth-targets.json")


def main() -> None:
    if not TARGETS.exists():
        print(f"[thieu] {TARGETS} — chay scripts/measure_dynamic_spray_depth.py --json truoc")
        return
    d = json.loads(TARGETS.read_text())["by_speed"]
    speeds = sorted(d, key=int)

    print("1. bang cum (hop 20 m) vs dich §3 (diem/frame, 0-60 m)")
    print(f"{'km/h':>5} {'cum/hop20m':>11} {'diem/fr dich':>13} {'ti le A/B':>10}")
    ratios = []
    for k in speeds:
        sp = int(k)
        a = visible_cluster_count_for_speed(float(sp), None, "crafter")
        b = d[k]["spray_per_frame_active"]
        r = a / b
        ratios.append(r)
        print(f"{sp:>5} {a:>11} {b:>13.0f} {r:>10.4f}")
    print(f"  => dai ti le {min(ratios):.4f} .. {max(ratios):.4f}")
    print("     (neu nap bang A lam N_v thi spray/fr chi ra dung dai nay)")

    print("\n2. so cum phai sinh de phu 0-60 m = A / mass_le_20m")
    print(f"{'km/h':>5} {'cum/hop20m':>11} {'mass<=20':>9} {'cum 0-60m':>10}")
    for k in speeds:
        sp = int(k)
        a = visible_cluster_count_for_speed(float(sp), None, "crafter")
        m20 = d[k]["mass_le_20m"]
        est = a / m20 if m20 > 0 else float("nan")
        print(f"{sp:>5} {a:>11} {m20*100:>8.1f}% {est:>10.0f}")

    print("\n3. cum 'alive full trail' theo ADR-0008 = rate x K_full")
    print(f"{'km/h':>5} {'rate':>7} {'K_full':>7} {'alive':>7} {'A/alive':>8}")
    for k in speeds:
        sp = int(k)
        rate = cluster_rate_for_speed(float(sp))
        kfull = steady_state_alive_factor(float(sp))
        alive = rate * kfull
        a = visible_cluster_count_for_speed(float(sp), None, "crafter")
        print(f"{sp:>5} {rate:>7.2f} {kfull:>7.2f} {alive:>7.1f} {a/alive:>8.2f}")

    print("\n=> Ket luan: A (cum/hop 20 m) KHONG duoc dung lam N_v.")
    print("   N_v = spray/fr ÷ diem/cum, voi diem/cum do tren raycast.")
    print("   A chi dung de kiem cheo sau raycast (nghiem thu S4b).")


if __name__ == "__main__":
    main()

"""Hieu ung MUC NUOC (itr_after_water) len mat do spray, Crafter_dynamic.

Thay cho ban cu `measure_dynamic_direction_split.py` — ban do chia theo
`object_direction`, ma cot nay trong dataset la alias cua `itr_after_water`
(xem scripts/check_direction_semantics.py).

Dinh nghia frame hoat dong giong scripts/measure_dynamic_spray_depth.py:
    n_spray(frame) > 10% max(scene)

In:
 1. spray/frame theo (toc do, itr)
 2. ti le itr1 / itr6 (bien do chu ky nuoc)
 3. gop: itr le vs chan  -- de doi chieu con so 1,48 trong plan §3.4
"""

import collections
import csv
import pathlib

import numpy as np

ROOT = pathlib.Path("data/SemanticSprayDataset/Crafter_dynamic")
ACTIVE_FRAC = 0.10


def main() -> None:
    G = collections.defaultdict(list)
    for S in sorted(ROOT.iterdir()):
        meta = S / "metadata.txt"
        if not meta.exists():
            continue
        with meta.open() as fh:
            m = next(csv.DictReader(fh))
        sp = int(float(m["object_velocity"]))
        itr = int(float(m["itr_after_water"]))
        a = []
        for bf in sorted((S / "velodyne").glob("*.bin")):
            lf = S / "labels" / (bf.stem + ".label")
            if not lf.exists():
                continue
            lab = np.fromfile(lf, dtype=np.int32)
            a.append(int((lab == 2).sum()))
        a = np.array(a, float)
        keep = a > ACTIVE_FRAC * a.max()
        if keep.any():
            G[(sp, itr)].append(float(a[keep].mean()))

    print("1. spray/frame tren frame hoat dong, theo muc nuoc itr_after_water")
    print(f"{'km/h':>5}" + "".join(f"{'itr' + str(i):>9}" for i in range(1, 7)))
    for sp in sorted({k[0] for k in G}):
        row = f"{sp:>5}"
        for i in range(1, 7):
            v = G.get((sp, i), [])
            row += f"{np.mean(v):>9.0f}" if v else f"{'--':>9}"
        print(row)

    print("\n2. bien do chu ky nuoc: itr1 (vua lay) / itr6 (can)")
    print(f"{'km/h':>5} {'itr1':>8} {'itr6':>8} {'ti le':>6}")
    ratios = []
    for sp in sorted({k[0] for k in G}):
        a = G.get((sp, 1), [])
        b = G.get((sp, 6), [])
        if a and b:
            r = float(np.mean(a) / np.mean(b))
            ratios.append(r)
            print(f"{sp:>5} {np.mean(a):>8.0f} {np.mean(b):>8.0f} {r:>6.1f}x")
    print(f"  dai bien do: {min(ratios):.1f}x .. {max(ratios):.1f}x")

    print("\n3. gop le vs chan (chi de doi chieu: day la muc nuoc, khong phai huong)")
    odd = [x for k in G if k[1] % 2 == 1 for x in G[k]]
    even = [x for k in G if k[1] % 2 == 0 for x in G[k]]
    print(f"  itr le  (object_direction=+1): n={len(odd):>3}  TB {np.mean(odd):7.0f}")
    print(f"  itr chan(object_direction=-1): n={len(even):>3}  TB {np.mean(even):7.0f}")
    print(f"  ti le le/chan: {np.mean(odd)/np.mean(even):.2f}")


if __name__ == "__main__":
    main()

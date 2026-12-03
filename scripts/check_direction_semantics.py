"""Kiem ngu nghia cot `object_direction` trong SemanticSprayDataset.

PHAT HIEN: trong metadata cua dataset nay, `object_direction` TRUNG KHIT voi
tinh chan/le cua `itr_after_water`:
    object_direction = +1  <=>  itr_after_water le  (1, 3, 5)
    object_direction = -1  <=>  itr_after_water chan (2, 4, 6)
Dung cho ca Crafter_dynamic (108/108 scene) va Golf_dynamic (99/99 scene).

He qua: KHONG duoc doc cot nay nhu "xe dan lai gan / ra xa". No khong do huong
vat ly trong bo du lieu nay, va khong the kiem soat doc lap voi muc nuoc.
Chenh lech spray/frame 1,5x giua hai gia tri la hieu ung MUC NUOC, khong phai
huong.

Script nay:
 1. in cross-tab direction x itr  (bang chung alias)
 2. in spray/frame theo itr, tach tung toc do (hieu ung muc nuoc that)
 3. kiem cot khac co bi alias khong (distance_to_object)
 4. in he so le/chan tong hop de doi chieu con so 1,48 trong plan

Chay: python scripts/check_direction_semantics.py
"""

import collections
import csv
import pathlib

import numpy as np

DATASET = pathlib.Path("data/SemanticSprayDataset")
ACTIVE_FRAC = 0.10


def scene_rows(group: pathlib.Path):
    for S in sorted(group.iterdir()):
        f = S / "metadata.txt"
        if not f.exists():
            continue
        with f.open() as fh:
            m = next(csv.DictReader(fh))
        a = []
        for bf in sorted((S / "velodyne").glob("*.bin")):
            lf = S / "labels" / (bf.stem + ".label")
            if not lf.exists():
                continue
            lab = np.fromfile(lf, dtype=np.int32)
            a.append(int((lab == 2).sum()))
        yield S.name, m, np.array(a, float) if a else np.zeros(1)


def main() -> None:
    for group in ("Crafter_dynamic", "Golf_dynamic"):
        root = DATASET / group
        if not root.exists():
            print(f"[bo qua] {root} khong co")
            continue
        print(f"\n{'=' * 70}\n{group}\n{'=' * 70}")
        ct = collections.Counter()
        ct_dist = collections.Counter()
        n = 0
        for _, m, _ in scene_rows(root):
            n += 1
            d = int(float(m["object_direction"]))
            itr = int(float(m["itr_after_water"]))
            ct[(d, itr)] += 1
            ct_dist[(d, m["distance_to_object"])] += 1

        print(f"\n1. direction x itr_after_water ({n} scene)")
        print("   dir\\itr " + "".join(f"{i:>5}" for i in range(1, 7)))
        for d in sorted({k[0] for k in ct}):
            cells = "".join(f"{ct[(d, i)]:>5}" for i in range(1, 7))
            parity = "le  (1,3,5)" if d > 0 else "chan(2,4,6)"
            print(f"   {d:>+3d}     {cells}   <- {parity}")
        odd = sum(v for k, v in ct.items() if k[1] % 2 == 1)
        even = sum(v for k, v in ct.items() if k[1] % 2 == 0)
        plus_on_odd = sum(v for k, v in ct.items() if k[1] % 2 == 1 and k[0] > 0)
        minus_on_even = sum(v for k, v in ct.items() if k[1] % 2 == 0 and k[0] < 0)
        print(f"   itr le: {odd} scene (= dir +1: {plus_on_odd})")
        print(f"   itr chan: {even} scene (= dir -1: {minus_on_even})")
        print(f"   => alias hoan toan: {'DUNG' if odd == plus_on_odd and even == minus_on_even else 'KHONG'}")

        print("\n2. distance_to_object x direction (co doc lap khong?)")
        for d in sorted({k[0] for k in ct_dist}):
            cells = ", ".join(f"dist={k[1]}: {v}" for k, v in sorted(ct_dist.items())
                              if k[0] == d)
            print(f"   dir={d:+d}  {cells}")

        print("\n3. spray/frame tren frame hoat dong, theo itr (hieu ung muc nuoc)")
        G = collections.defaultdict(list)
        for _, m, a in scene_rows(root):
            keep = a > ACTIVE_FRAC * a.max()
            if not keep.any():
                continue
            G[(int(float(m["object_velocity"])), int(float(m["itr_after_water"])))].append(
                float(a[keep].mean()))
        print(f"   {'km/h':>5}" + "".join(f"{'itr' + str(i):>9}" for i in range(1, 7)))
        for sp in sorted({k[0] for k in G}):
            row = f"   {sp:>5}"
            for i in range(1, 7):
                v = G.get((sp, i), [])
                row += f"{np.mean(v):>9.0f}" if v else f"{'--':>9}"
            print(row)

        odd_v = [x for k in G if k[1] % 2 == 1 for x in G[k]]
        even_v = [x for k in G if k[1] % 2 == 0 for x in G[k]]
        print(f"\n   itr le  (dir=+1): n={len(odd_v):>3}  TB {np.mean(odd_v):7.0f}")
        print(f"   itr chan(dir=-1): n={len(even_v):>3}  TB {np.mean(even_v):7.0f}")
        print(f"   ti le le/chan: {np.mean(odd_v)/np.mean(even_v):.2f}"
              f"   <- day la hieu ung muc nuoc, KHONG phai huong")


if __name__ == "__main__":
    main()

"""Do `road_z` THAT cua nuScenes-mini tu dbinfos, de chon gia tri per-frame.

Truoc day plan dung hang so `road_z_m = -1,84`. Script nay kiem gia tri do co
dung khong.

Cach do: voi moi frame (group_id), lay TRUNG VI cua day box (z_center - h/2)
tren moi box GT cua frame do. Day la uoc luong mat duong cua frame, khong dung
hang so.

Nguon: nuscenes_prepared/nuscenes_dbinfos_train.pkl (nuScenes-mini, 10 scene).

Chay: python scripts/measure_nuscenes_road_z.py
"""

import collections
import pickle
import pathlib

import numpy as np

PKL = pathlib.Path("nuscenes_prepared/nuscenes_dbinfos_train.pkl")
CURRENT_CONST = -1.84


def main() -> None:
    if not PKL.exists():
        print(f"[thieu] {PKL}")
        return
    with PKL.open("rb") as fh:
        dbinfos = pickle.load(fh)

    per_frame = collections.defaultdict(list)
    per_box = []
    n_box = 0
    for cls, samples in dbinfos.items():
        for b in samples:
            bl = np.asarray(b["box3d_lidar"], dtype=float)
            bottom = float(bl[2] - bl[5] / 2.0)   # z_center - h/2
            per_frame[b["group_id"]].append(bottom)
            per_box.append(bottom)
            n_box += 1

    med = np.array([np.median(v) for v in per_frame.values()])
    per_box = np.array(per_box)

    print(f"nguon: {PKL}  (nuScenes-mini)")
    print(f"box GT: {n_box}  ·  frame co GT: {med.size}\n")

    print("road_z uoc luong = trung vi day box trong tung frame")
    for p in (1, 2, 5, 50, 95, 99):
        print(f"  p{p:<2}: {np.percentile(med, p):+8.3f} m")
    print(f"  p50 = {np.median(med):+8.3f} m")

    print(f"\nhang so dang dung trong build_plume_cache: {CURRENT_CONST:+.3f}")
    print(f"  percentile cua no: {(med < CURRENT_CONST).mean()*100:.1f}")
    print(f"  so frame co mat duong CAO HON hang so: "
          f"{(med > CURRENT_CONST).sum()}/{med.size} = "
          f"{(med > CURRENT_CONST).mean()*100:.1f} %")

    print("\nneu do theo tung BOX (khong gop frame):")
    for p in (1, 50, 95):
        print(f"  p{p:<2}: {np.percentile(per_box, p):+8.3f} m")
    print(f"  ti le box co day cao hon {CURRENT_CONST}: "
          f"{(per_box > CURRENT_CONST).mean()*100:.1f} %")

    print("\n=> khong the dung hang so: phan tan giua cac frame lon hon "
          "sai so cho phep cua plume (cao <= 1,5 m).")


if __name__ == "__main__":
    main()

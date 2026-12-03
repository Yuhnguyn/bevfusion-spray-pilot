"""Do phan bo do sau spray THAT tren Crafter_dynamic, tach theo toc do.

Nguon: data/SemanticSprayDataset/Crafter_dynamic, nhan tay lop 2 = spray,
lop 1 = xe dan. Do sau = x_mep_sau_xe_dan - x_spray  (he ego, x huong toi).

DINH NGHIA "FRAME HOAT DONG" — bat buoc, xem plan §3:

  Mot scene duoc bom mot luong nuoc gan nhu co dinh (tong spray/scene phang
  ~60k diem tu 100 km/h tro len), nhung bag toc do cao chay LAU HON nen co
  them 40-50 frame cuoi da het nuoc. Dem trung binh toan scene thi mau so
  phinh ra va 120/130 bi understate ~40%.

  => frame hoat dong = n_spray(frame) > ACTIVE_FRAC * max(n_spray trong scene)
     Moi con so trong bang tong hop chi tinh tren frame hoat dong.
     Cot "tong nuoc" giu de kiem bao toan (test S4).

Do nhay nguong: ACTIVE_FRAC = 0,05 / 0,10 / 0,20 / 0,30 deu cho ket luan
"120/130 khong thap hon 100", chi khac he so. 0,10 la mac dinh.

Metadata moi scene 1 dong -> toc do co dinh cho ca scene.
"""

import argparse
import collections
import csv
import json
import pathlib

import numpy as np

ROOT = pathlib.Path("data/SemanticSprayDataset/Crafter_dynamic")
BIN_M = 2.0
MAX_DEPTH_M = 60.0
N_BINS = int(MAX_DEPTH_M / BIN_M)
ACTIVE_FRAC = 0.10


def scene_meta(root: pathlib.Path) -> dict:
    out = {}
    for S in sorted(root.iterdir()):
        f = S / "metadata.txt"
        if not f.exists():
            continue
        with f.open() as fh:
            row = next(csv.DictReader(fh))
        out[S.name] = dict(
            speed=int(float(row["object_velocity"])),
            direction=int(float(row["object_direction"])),
            dist=row.get("distance_to_object", ""),
            itr=row.get("itr_after_water", ""),
        )
    return out


def frame_spray_counts(S: pathlib.Path) -> list:
    """[(bin_path, n_spray)] cho moi frame co label, sap theo ten file."""
    out = []
    for binf in sorted((S / "velodyne").glob("*.bin")):
        lf = S / "labels" / (binf.stem + ".label")
        if not lf.exists():
            continue
        lab = np.fromfile(lf, dtype=np.int32)
        out.append((binf, int((lab == 2).sum())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, default=ROOT)
    ap.add_argument("--active-frac", type=float, default=ACTIVE_FRAC,
                    help="nguong frame hoat dong, ti le cua max(spray trong scene)")
    ap.add_argument("--json", type=pathlib.Path, default=None,
                    help="ghi bang dich + profile ra JSON cho loader S1")
    args = ap.parse_args()

    metas = scene_meta(args.root)
    acc = collections.defaultdict(
        lambda: {
            "hist": np.zeros(N_BINS),
            "absy": np.zeros(N_BINS),
            "egox": np.zeros(N_BINS),
            "n_scene": 0,
            "n_frame": 0,       # tong frame trong bag
            "n_active": 0,      # frame hoat dong co nhan hop le
            "spray_total": 0,   # tong spray ca scene (bao toan)
            "spray_active": 0,  # tong spray tren frame hoat dong
            "tail": [],
        }
    )

    for name in sorted(metas):
        S = args.root / name
        sp = metas[name]["speed"]
        frames = frame_spray_counts(S)
        if not frames:
            continue
        mx = max(n for _, n in frames)
        thr = args.active_frac * mx
        acc[sp]["n_scene"] += 1
        acc[sp]["n_frame"] += len(frames)
        for binf, nsp in frames:
            acc[sp]["spray_total"] += nsp
            if nsp <= thr:
                continue
            pts = np.fromfile(binf, dtype=np.float32).reshape(-1, 5)
            lab = np.fromfile(S / "labels" / (binf.stem + ".label"), dtype=np.int32)
            spray = pts[lab == 2]
            lead = pts[lab == 1]
            if spray.shape[0] == 0 or lead.shape[0] < 20:
                continue
            tail = float(lead[:, 0].min())
            depth = tail - spray[:, 0]
            keep = (depth >= 0.0) & (depth <= MAX_DEPTH_M)
            if not keep.any():
                continue
            depth = depth[keep]
            spray = spray[keep]
            bins = np.clip((depth / BIN_M).astype(int), 0, N_BINS - 1)
            acc[sp]["hist"] += np.bincount(bins, minlength=N_BINS)
            acc[sp]["absy"] += np.bincount(bins, weights=np.abs(spray[:, 1]), minlength=N_BINS)
            acc[sp]["egox"] += np.bincount(bins, weights=spray[:, 0], minlength=N_BINS)
            acc[sp]["n_active"] += 1
            acc[sp]["spray_active"] += int(keep.sum())
            acc[sp]["tail"].append(tail)

    print(f"# frame hoat dong = n_spray > {args.active_frac:g} * max(scene)")
    print(f"{'km/h':>5} {'scene':>6} {'frame':>6} {'hoat dong':>10} {'spray/fr':>9} "
          f"{'tong nuoc':>10} {'tail_x':>7} {'p50d':>6} {'p90d':>6} {'mass<=20':>9}")

    table = {}
    for sp in sorted(acc):
        a = acc[sp]
        h = a["hist"]
        total = h.sum()
        if total == 0:
            continue
        centres = (np.arange(N_BINS) + 0.5) * BIN_M
        cum = np.cumsum(h) / total
        p50 = float(np.interp(0.50, cum, centres))
        p90 = float(np.interp(0.90, cum, centres))
        mass20 = float(h[: int(20 / BIN_M)].sum() / total)
        spf = a["spray_active"] / max(a["n_active"], 1)
        tail_x = float(np.mean(a["tail"])) if a["tail"] else float("nan")
        print(f"{sp:>5} {a['n_scene']:>6} {a['n_frame']:>6} {a['n_active']:>10} "
              f"{spf:>9.1f} {a['spray_total']:>10} {tail_x:>7.1f} {p50:>6.1f} "
              f"{p90:>6.1f} {mass20 * 100:>8.1f}%")
        table[sp] = dict(
            speed_kmh=sp,
            n_scene=a["n_scene"],
            n_frame=a["n_frame"],
            n_frame_active=a["n_active"],
            spray_per_frame_active=round(spf, 1),
            spray_total_per_scene=round(a["spray_total"] / a["n_scene"], 1),
            tail_x_m=round(tail_x, 2),
            depth_p50_m=round(p50, 1),
            depth_p90_m=round(p90, 1),
            mass_le_20m=round(mass20, 4),
            profile_share=[round(v, 6) for v in (h / total).tolist()],
            sigma_y_by_bin=[
                round(float(a["absy"][i] / h[i]), 3) if h[i] > 0 else None
                for i in range(N_BINS)
            ],
        )

    print("\n=== profile share theo bin 2 m (%, chi frame hoat dong) ===")
    for sp in sorted(acc):
        h = acc[sp]["hist"]
        if h.sum() == 0:
            continue
        share = h / h.sum()
        print(f"\n{sp} km/h (n_frame_active={acc[sp]['n_active']}):")
        for i in range(0, N_BINS, 5):
            row = " ".join(f"{share[j]*100:5.2f}" for j in range(i, min(i + 5, N_BINS)))
            print(f"  {i*2:>2}-{min(i*2+10,60):>2} m: {row}")

    print("\n=== |y| trung binh va x trung binh theo bin (de sinh cum dung cho) ===")
    print(f"{'km/h':>5} {'bin_m':>9} {'|y|_mean':>9} {'x_mean':>8} {'n_bin':>7}")
    for sp in sorted(acc):
        h = acc[sp]["hist"]
        if h.sum() == 0:
            continue
        absy = acc[sp]["absy"]
        egox = acc[sp]["egox"]
        for i in range(N_BINS):
            if h[i] < 200:  # bo bin qua thua
                continue
            print(f"{sp:>5} {i*2:>3}-{i*2+2:<3}m {absy[i]/h[i]:>9.2f} "
                  f"{egox[i]/h[i]:>8.2f} {int(h[i]):>7}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            source="data/SemanticSprayDataset/Crafter_dynamic "
                   "(nhan tay: lop 1 = xe dan, lop 2 = spray)",
            generator="scripts/measure_dynamic_spray_depth.py",
            definition=f"frame hoat dong: n_spray > {args.active_frac:g} * max(scene)",
            active_frac=args.active_frac,
            bin_m=BIN_M,
            by_speed={str(k): v for k, v in table.items()},
        )
        args.json.write_text(json.dumps(payload, indent=2))
        print(f"\nJSON: {args.json}")


if __name__ == "__main__":
    main()

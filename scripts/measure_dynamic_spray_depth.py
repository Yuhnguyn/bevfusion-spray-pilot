"""Do phan bo do sau spray THAT tren Crafter_dynamic, tach theo toc do.

Nguon: data/SemanticSprayDataset/Crafter_dynamic, nhan tay lop 2 = spray,
lop 1 = xe dan. Do sau = x_mep_sau_xe_dan - x_spray  (he ego, x huong toi).

Metadata moi scene 1 dong -> toc do co dinh cho ca scene.
"""

import collections
import csv
import pathlib

import numpy as np

ROOT = pathlib.Path("data/SemanticSprayDataset/Crafter_dynamic")
BIN_M = 2.0
MAX_DEPTH_M = 60.0
N_BINS = int(MAX_DEPTH_M / BIN_M)


def speed_of_scene() -> dict:
    out = {}
    for S in sorted(ROOT.iterdir()):
        f = S / "metadata.txt"
        if not f.exists():
            continue
        with f.open() as fh:
            for r in csv.DictReader(fh):
                out[S.name] = int(float(r["object_velocity"]))
    return out


def main() -> None:
    speeds = speed_of_scene()
    acc = collections.defaultdict(
        lambda: {
            "hist": np.zeros(N_BINS),
            "n": [],
            "tail": [],
            "absy": np.zeros(N_BINS),
            "egox": np.zeros(N_BINS),
        }
    )

    for S in sorted(ROOT.iterdir()):
        sp = speeds.get(S.name)
        if sp is None:
            continue
        for binf in sorted((S / "velodyne").glob("*.bin")):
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
            acc[sp]["n"].append(int(spray.shape[0]))
            acc[sp]["tail"].append(tail)

    print(f"{'km/h':>5} {'frame':>6} {'spray/fr':>9} {'tail_x':>7} "
          f"{'p50d':>6} {'p90d':>6} {'mass<=20':>9} {'bin0-2%':>8}")
    for sp in sorted(acc):
        h = acc[sp]["hist"]
        n = np.array(acc[sp]["n"])
        tail = np.array(acc[sp]["tail"])
        total = h.sum()
        if total == 0:
            continue
        centres = (np.arange(N_BINS) + 0.5) * BIN_M
        p50 = float(np.interp(0.50, np.cumsum(h) / total, centres))
        p90 = float(np.interp(0.90, np.cumsum(h) / total, centres))
        mass20 = float(h[: int(20 / BIN_M)].sum() / total)
        print(f"{sp:>5} {n.size:>6} {n.mean():>9.1f} {tail.mean():>7.1f} "
              f"{p50:>6.1f} {p90:>6.1f} {mass20 * 100:>8.1f}% {h[0] / total * 100:>7.1f}%")

    print("\n=== profile share theo bin 2 m (0-60 m sau duoi xe) ===")
    for sp in sorted(acc):
        h = acc[sp]["hist"]
        if h.sum() == 0:
            continue
        share = h / h.sum()
        print(f"\n{sp} km/h (n_frame={len(acc[sp]['n'])}):")
        for i in range(0, N_BINS, 5):
            row = " ".join(f"{share[j]*100:5.2f}" for j in range(i, min(i + 5, N_BINS)))
            print(f"  {i*2:>2}-{min(i*2+10,60):>2} m: {row}")

    print("\n=== |y| trung binh va x trung binh theo bin (de sinh cum dung cho) ===")
    print(f"{'km/h':>5} {'bin_m':>9} {'|y|_mean':>9} {'x_mean':>8}")
    for sp in sorted(acc):
        h = acc[sp]["hist"]
        if h.sum() == 0:
            continue
        absy = acc[sp]["absy"]
        egox = acc[sp]["egox"]
        for i in range(N_BINS):
            if h[i] < 200:  # bo bin qua thua
                continue
            print(f"{sp:>5} {i*2:>3}-{i*2+2:<3}m {absy[i]/h[i]:>9.2f} {egox[i]/h[i]:>8.2f}")


if __name__ == "__main__":
    main()

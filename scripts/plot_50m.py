#!/usr/bin/env python3
"""Vẽ 2 chart đối chiếu 50 m: cụm/frame và det/frame (hộp 50 m sau đuôi).

Hai vế, cùng cửa sổ `car_range` 45–55 m và cùng hộp 50 m sau mặt đuôi:

- **thật** — `plume_crafter_v9_box50_slice1.jsonl`: `roadspray_static_plume_box.py`
  với `BOX_LENGTHS_M = (50.0,)`, `SLICE_WIDTHS_M = (1.0,)`, `itr_after_water = 1`.
  Cụm = `len(rear_by_width["1.0"])` (DBSCAN góc `eps 0,7°` / `minPts 3` trên từng
  lát Δ = 1,0 m — ADR-0006 D2), det = `n_behind`.
- **sinh** — `gen_50m_defaults_warm.json`: `measure_gen_50m.py` với default hiện
  hành (hộp suy từ cửa sổ, `--start-m 2.0`, `--warm-start`), 8 seed × 9 tốc độ.
  Cụm = `cpf_1.0` (DBSCAN cùng toán tử), det = `n_behind`.

Đường cụm **không** dùng `n_state` (cụm vật lý trong `PlumeState`): một cụm vật
lý hiện ở nhiều lát nên khác đơn vị đo; xem bảng `docs/measurements/gen-vs-real-at-50m-box50.md`.

CI95 hai vế tính khác nhau: thật = bootstrap mức bag (B = 2000, seed 42);
sinh = percentile 2,5–97,5 trên mean từng seed (8 giá trị).

Chạy:
    CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. \\
        /opt/anaconda3/bin/python scripts/plot_50m.py

Output:
    `.scratch/spray-presentation/chart-50m-warm-clusters.png`
    `.scratch/spray-presentation/chart-50m-warm-det.png`
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

WINDOW_LO_M = 45.0
WINDOW_HI_M = 55.0
SPEEDS = (50, 60, 70, 80, 90, 100, 110, 120, 130)
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 42

# Dữ liệu lớn nằm ở worktree gốc; đường dẫn tuyệt đối như plot_gen_vs_real_50m.py.
OLD_TMP = Path("/Users/huynguyen/projects/bevfusion-spray-pilot/"
               ".scratch/roadspray-cal/tmp")
REAL_JSONL = Path(".scratch/roadspray-cal/tmp/plume_crafter_v9_box50_slice1.jsonl")
RECEDING_JSONL = OLD_TMP / "plume_crafter_v5.jsonl"
GEN_JSON = Path(".scratch/roadspray-cal/tmp/gen_50m_defaults_warm.json")
OUT_DIR = Path(".scratch/spray-presentation")
OUT_CLUSTERS = OUT_DIR / "chart-50m-warm-clusters.png"
OUT_DET = OUT_DIR / "chart-50m-warm-det.png"


def aggregate_real(
    real_jsonl: Path,
    receding_jsonl: Path,
    itr: int = 1,
    lo_m: float = WINDOW_LO_M,
    hi_m: float = WINDOW_HI_M,
) -> dict[float, dict]:
    """Per tốc độ: mean cụm/det + CI95 bootstrap mức bag.

    ``itr = 1`` là điều kiện eval (wfh 1,0 mm); gộp mức nước khác sẽ hạ det/frame
    thật và đẩy tỉ lệ sinh/thật lên theo hướng thiện lợi cho generator.
    """
    receding = {json.loads(line)["bag"] for line in open(receding_jsonl)}
    per_bag: dict[float, dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list))
    for line in open(real_jsonl):
        r = json.loads(line)
        if not (lo_m <= r["car_range"] <= hi_m):
            continue
        if r["bag"] not in receding:
            continue
        if r.get("itr_after_water", 1) != itr:
            continue
        if r.get("n_behind", 0) < 1:
            continue
        per_bag[float(r["speed_kmh"])][r["bag"]].append(
            (float(len(r["rear_by_width"]["1.0"])), float(r["n_behind"])))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out: dict[float, dict] = {}
    for speed, frames in per_bag.items():
        bags = sorted(frames)
        flat = [pair for bag in bags for pair in frames[bag]]
        boot_c: list[float] = []
        boot_d: list[float] = []
        for _ in range(BOOTSTRAP_B):
            pick = rng.choice(len(bags), size=len(bags), replace=True)
            rows = [pair for i in pick for pair in frames[bags[i]]]
            boot_c.append(float(np.mean([p[0] for p in rows])))
            boot_d.append(float(np.mean([p[1] for p in rows])))
        out[speed] = {
            "cpf": float(np.mean([p[0] for p in flat])),
            "det": float(np.mean([p[1] for p in flat])),
            "cpf_ci": (float(np.percentile(boot_c, 2.5)),
                       float(np.percentile(boot_c, 97.5))),
            "det_ci": (float(np.percentile(boot_d, 2.5)),
                       float(np.percentile(boot_d, 97.5))),
            "n_frames": len(flat),
            "n_bags": len(bags),
        }
    return out


def aggregate_gen(gen_json: Path, cpf_key: str = "cpf_1.0") -> dict[float, dict]:
    """Per tốc độ: mean + CI95 = percentile trên mean từng seed."""
    data = json.loads(gen_json.read_text())
    out: dict[float, dict] = {}
    for speed, seeds in data.items():
        cpf_means = [float(np.mean([f[cpf_key] for f in frames]))
                     for frames in seeds.values() if frames]
        det_means = [float(np.mean([f["n_behind"] for f in frames]))
                     for frames in seeds.values() if frames]
        if not cpf_means:
            continue
        out[float(speed)] = {
            "cpf": float(np.mean(cpf_means)),
            "det": float(np.mean(det_means)),
            "cpf_ci": (float(np.percentile(cpf_means, 2.5)),
                       float(np.percentile(cpf_means, 97.5))),
            "det_ci": (float(np.percentile(det_means, 2.5)),
                       float(np.percentile(det_means, 97.5))),
            "n_seeds": len(cpf_means),
        }
    return out


def make_chart(real: dict, gen: dict, path: Path, metric: str, ylabel: str,
               title: str) -> None:
    """Một chart: thật (nét liền) vs sinh (nét gạch), kèm dải CI95."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for data, style, marker, label, color in (
        (real, "-", "o", "thật", "tab:blue"),
        (gen, "--", "s", "sinh", "tab:orange"),
    ):
        xs = [s for s in SPEEDS if s in data]
        ys = [data[s][metric] for s in xs]
        lo = [data[s][f"{metric}_ci"][0] for s in xs]
        hi = [data[s][f"{metric}_ci"][1] for s in xs]
        ax.plot(xs, ys, style, marker=marker, label=label, color=color)
        ax.fill_between(xs, lo, hi, alpha=0.18, color=color)
    ax.set_xlabel("tốc độ (km/h)")
    ax.set_xticks(SPEEDS)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"-> {path}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default=str(REAL_JSONL))
    parser.add_argument("--receding", default=str(RECEDING_JSONL))
    parser.add_argument("--gen", default=str(GEN_JSON))
    parser.add_argument("--window", default=f"{WINDOW_LO_M:.0f},{WINDOW_HI_M:.0f}")
    parser.add_argument("--distance-m", type=float, default=50.0,
                        help="cự ly hiển thị trên tiêu đề chart (m)")
    parser.add_argument("--out-clusters", default=str(OUT_CLUSTERS))
    parser.add_argument("--out-det", default=str(OUT_DET))
    args = parser.parse_args()
    lo_m, hi_m = (float(v) for v in args.window.split(","))

    real = aggregate_real(Path(args.real), Path(args.receding), lo_m=lo_m,
                          hi_m=hi_m)
    gen = aggregate_gen(Path(args.gen))
    missing_real = [s for s in SPEEDS if float(s) not in real]
    missing_gen = [s for s in SPEEDS if float(s) not in gen]
    if missing_real or missing_gen:
        print(f"CẢNH BÁO tốc độ thiếu frame — thật: {missing_real}, "
              f"sinh: {missing_gen}")

    Path(args.out_clusters).parent.mkdir(parents=True, exist_ok=True)
    make_chart(real, gen, Path(args.out_clusters), "cpf", "cụm/frame",
               f"Cụm/frame @ {args.distance_m:.0f} m")
    make_chart(real, gen, Path(args.out_det), "det", "det/frame",
               f"det/frame @ {args.distance_m:.0f} m")

    print(f"{'km/h':>5} | {'thật cụm':>9} {'sinh cụm':>9} | "
          f"{'thật det':>9} {'sinh det':>9}")
    for speed in SPEEDS:
        key = float(speed)
        if key not in real or key not in gen:
            continue
        print(f"{speed:5d} | {real[key]['cpf']:9.2f} {gen[key]['cpf']:9.2f} | "
              f"{real[key]['det']:9.1f} {gen[key]['det']:9.1f}")


if __name__ == "__main__":
    main()

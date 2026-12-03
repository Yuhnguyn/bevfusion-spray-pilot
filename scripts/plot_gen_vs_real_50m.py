#!/usr/bin/env python3
"""Aggregate + line chart: generator vs spray thật ở cự ly 50 m (45–55 m).

Vế thật: `.scratch/roadspray-cal/tmp/plume_crafter_v7_50m.jsonl` (output của
`roadspray_static_plume_box.py` với trường `n_behind`), chỉ giữ bag **receding**
(= tập bag trong `plume_crafter_v5.jsonl`, đã lọc xe rời xa + track ≥ 10 mẫu).
Vế sinh: `.scratch/roadspray-cal/tmp/gen_50m.json` (output của
`measure_gen_50m.py`, 8 seed × 9 tốc độ).

CI95:
- thật = bootstrap **mức bag** (resample 9–10 bag, giữ nguyên frame của bag),
  B = 2000, seed 42;
- sinh = percentile 2,5–97,5 trên **mean từng seed** (8 giá trị).

Output: `docs/measurements/gen-vs-real-at-50m.md` + `.png`.

Chạy:
    CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. \\
        /opt/anaconda3/bin/python scripts/plot_gen_vs_real_50m.py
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

# Dữ liệu lớn nằm ở worktree gốc (nuscenes-stateless); đường dẫn tuyệt đối.
OLD_TMP = Path("/Users/huynguyen/projects/bevfusion-spray-pilot/"
               ".scratch/roadspray-cal/tmp")
REAL_JSONL = Path(".scratch/roadspray-cal/tmp/plume_crafter_v7_50m.jsonl")
RECEDING_JSONL = OLD_TMP / "plume_crafter_v5.jsonl"
GEN_JSON = Path(".scratch/roadspray-cal/tmp/gen_50m.json")
OUT_MD = Path("docs/measurements/gen-vs-real-at-50m.md")
OUT_PNG = Path("docs/measurements/gen-vs-real-at-50m.png")


def aggregate_real(
    records: list[dict],
    receding_bags: set[str],
    itr: int | None = 1,
    lo_m: float = WINDOW_LO_M,
    hi_m: float = WINDOW_HI_M,
    min_active: int = 1,
) -> dict:
    """Per tốc độ: mean cpf/det + CI95 bootstrap mức bag. Bỏ tốc độ rỗng.

    ``itr`` lọc mức nước ``itr_after_water``: mặc định **1** — cùng wfh = 1,0 mm
    với vế sinh và đúng điều kiện eval (gộp 1/3/5 sẽ hạ det/frame thật ⇒ đẩy tỉ
    lệ sinh/thật lên, generator trông tốt hơn thực tế).
    ``lo_m/hi_m``: cửa sổ cự ly xe (mặc định 45–55 m; truyền 18,38 để tái lập
    cửa sổ cal của bảng 7b).
    ``min_active``: chỉ giữ frame **có spray** (``n_behind >= min_active``) —
    frame hết spray (xe hết nước/spray đã tan) kéo cpf thật xuống ⇒ đẩy tỉ lệ
    sinh/thật lên theo hướng thiện lợi cho generator. Vế sinh lúc nào cũng
    đang phun nên vế thật phải đặt cùng điều kiện. Mặc định 1 = bỏ frame
    trống; đặt 0 để giữ nguyên mọi frame.
    """
    by_speed: dict[float, dict[str, list[float]]] = defaultdict(
        lambda: {"cpf": [], "det": []})
    for r in records:
        if not (lo_m <= r["car_range"] <= hi_m):
            continue
        if r["bag"] not in receding_bags:
            continue
        if itr is not None and r.get("itr_after_water", 1) != itr:
            continue
        if r.get("n_behind", 0) < min_active:
            continue
        speed = float(r["speed_kmh"])
        by_speed[speed]["cpf"].append(len(r["rear_by_width"]["1.0"]))
        by_speed[speed]["det"].append(float(r["n_behind"]))

    frames_by_bag: dict[float, dict[str, list[tuple[float, float]]]] = (
        defaultdict(lambda: defaultdict(list)))
    for r in records:
        if not (lo_m <= r["car_range"] <= hi_m):
            continue
        if r["bag"] not in receding_bags:
            continue
        if itr is not None and r.get("itr_after_water", 1) != itr:
            continue
        if r.get("n_behind", 0) < min_active:
            continue
        speed = float(r["speed_kmh"])
        frames_by_bag[speed][r["bag"]].append(
            (float(len(r["rear_by_width"]["1.0"])), float(r["n_behind"])))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out: dict[float, dict] = {}
    for speed, frames in frames_by_bag.items():
        bags = sorted(frames)
        cpf_mean = float(np.mean([c for b in bags for c, _ in frames[b]]))
        det_mean = float(np.mean([d for b in bags for _, d in frames[b]]))
        boot_cpf: list[float] = []
        boot_det: list[float] = []
        for _ in range(BOOTSTRAP_B):
            pick = rng.choice(len(bags), size=len(bags), replace=True)
            sample = [frames[bags[i]] for i in pick]
            flat = [pair for bag_frames in sample for pair in bag_frames]
            boot_cpf.append(float(np.mean([p[0] for p in flat])))
            boot_det.append(float(np.mean([p[1] for p in flat])))
        out[speed] = {
            "cpf": cpf_mean,
            "det": det_mean,
            "cpf_ci": (float(np.percentile(boot_cpf, 2.5)),
                       float(np.percentile(boot_cpf, 97.5))),
            "det_ci": (float(np.percentile(boot_det, 2.5)),
                       float(np.percentile(boot_det, 97.5))),
            "n_frames": sum(len(v) for v in frames.values()),
            "n_bags": len(bags),
        }
    return out


def aggregate_gen(gen_json: dict, cpf_key: str = "cpf_1.0") -> dict:
    """Per tốc độ: mean + CI95 = percentile trên mean từng seed. Bỏ rỗng.

    ``cpf_key`` chọn cột lát: ``cpf_1.0`` (chuẩn A3) hoặc ``cpf_dstep`` (lát
    đúng slab sinh, đối chiếu bảng 7b).
    """
    out: dict[float, dict] = {}
    for speed, seeds in gen_json.items():
        seed_means = [
            (float(np.mean([f[cpf_key] for f in frames])) if frames else None,
             float(np.mean([f["n_behind"] for f in frames])) if frames else None)
            for frames in seeds.values()
        ]
        cpfs = [m[0] for m in seed_means if m[0] is not None]
        dets = [m[1] for m in seed_means if m[1] is not None]
        if not cpfs:
            continue
        out[float(speed)] = {
            "cpf": float(np.mean(cpfs)),
            "det": float(np.mean(dets)),
            "cpf_ci": (float(np.percentile(cpfs, 2.5)),
                       float(np.percentile(cpfs, 97.5))),
            "det_ci": (float(np.percentile(dets, 2.5)),
                       float(np.percentile(dets, 97.5))),
            "n_seeds": len(cpfs),
        }
    return out


def make_chart(real: dict, gen: dict, png_path: Path,
               title: str = "Generator vs spray thật — Crafter @ cự ly 50 m "
                            "(45–55 m), hộp 20 m sau đuôi",
               window: tuple[float, float] = (45.0, 55.0)) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    speeds = [s for s in SPEEDS if s in real or s in gen]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, key in ((axes[0], "cpf"), (axes[1], "det")):
        for data, style, label in ((real, "-", "thật"), (gen, "--", "sinh")):
            xs = [s for s in speeds if s in data]
            ys = [data[s][key] for s in xs]
            lo = [data[s][f"{key}_ci"][0] for s in xs]
            hi = [data[s][f"{key}_ci"][1] for s in xs]
            ax.plot(xs, ys, style, marker="o" if style == "-" else "s",
                    label=label, color="tab:blue" if style == "-" else
                    "tab:orange")
            ax.fill_between(xs, lo, hi, alpha=0.2,
                            color="tab:blue" if style == "-" else "tab:orange")
        ax.set_xlabel("tốc độ (km/h)")
        ax.set_xticks(speeds)
        ax.legend()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cụm/frame (Δ = 1,0 m)")
    axes[1].set_ylabel("det/frame")
    fig.suptitle(title)
    lo_m, hi_m = window
    caveat = (f"Caveat: (1) mẫu mỏng — cửa sổ {lo_m:.0f}–{hi_m:.0f} m, itr=1; "
              "(2) DBSCAN 0,7° ở cự ly xa + mật độ điểm ↓ r² → cụm dễ gộp "
              "(ảnh hưởng đều 2 vế); (3) thật = ego đỗ, xe chạy qua (QĐ14 "
              "tương đương hình học), không phải kịch bản following.")
    fig.text(0.01, 0.01, caveat, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--window", default="45,55",
                        help="cửa sổ cự ly xe (m), dạng lo,hi")
    parser.add_argument("--gen", default=str(GEN_JSON))
    parser.add_argument("--out-md", default=str(OUT_MD))
    parser.add_argument("--out-png", default=str(OUT_PNG))
    parser.add_argument("--title",
                        default="Generator vs spray thật @ cự ly 50 m — "
                                "Crafter, 9 tốc độ")
    args = parser.parse_args()
    lo_m, hi_m = (float(v) for v in args.window.split(","))

    receding_bags = {
        json.loads(line)["bag"]
        for line in open(RECEDING_JSONL)
    }
    records = [json.loads(line) for line in open(REAL_JSONL)]
    gen_json = json.loads(Path(args.gen).read_text())

    real = aggregate_real(records, receding_bags, lo_m=lo_m, hi_m=hi_m)
    gen = aggregate_gen(gen_json)
    missing_real = [s for s in SPEEDS if float(s) not in real]
    missing_gen = [s for s in SPEEDS if float(s) not in gen]
    if missing_real or missing_gen:
        print(f"CẢNH BÁO tốc độ thiếu frame — thật: {missing_real}, "
              f"sinh: {missing_gen}")

    make_chart(real, gen, Path(args.out_png), title=args.title,
               window=(lo_m, hi_m))

    n_frames = [r["n_frames"] for r in real.values()]
    n_bags = sorted({r["n_bags"] for r in real.values()})
    lines = [
        f"# {args.title}",
        "",
        f"Ngày: 2026-12-03 · Cửa sổ: car centre {lo_m:.0f}–{hi_m:.0f} m · "
        "itr_after_water = 1 (khớp wfh = 1,0 mm vế sinh) · Δ = 1,0 m · "
        "hộp 20 m sau đuôi, rộng 3,4 m, cao (0,15; 1,5] m · cùng toán tử "
        "hai vế (DBSCAN góc 0,7°/minPts 3).",
        "",
        "| km/h | cụm/frame thật | cụm/frame sinh | det/frame thật | "
        "det/frame sinh | tỉ lệ cpf sinh/thật | frame thật (bag) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in SPEEDS:
        r, g = real.get(float(s)), gen.get(float(s))
        if not r and not g:
            continue
        cpf_r = f"{r['cpf']:.2f} [{r['cpf_ci'][0]:.2f}; {r['cpf_ci'][1]:.2f}]" if r else "—"
        cpf_g = f"{g['cpf']:.2f} [{g['cpf_ci'][0]:.2f}; {g['cpf_ci'][1]:.2f}]" if g else "—"
        det_r = f"{r['det']:.1f} [{r['det_ci'][0]:.1f}; {r['det_ci'][1]:.1f}]" if r else "—"
        det_g = f"{g['det']:.1f} [{g['det_ci'][0]:.1f}; {g['det_ci'][1]:.1f}]" if g else "—"
        ratio = f"{g['cpf'] / r['cpf']:.2f}×" if r and g and r["cpf"] > 0 else "—"
        frames = f"{r['n_frames']} ({r['n_bags']})" if r else "—"
        lines.append(f"| {s} | {cpf_r} | {cpf_g} | {det_r} | {det_g} | "
                     f"{ratio} | {frames} |")
    lines += [
        "",
        "## Caveat",
        "",
        f"1. **Mẫu mỏng**: cửa sổ {lo_m:.0f}–{hi_m:.0f} m chỉ có "
        f"{min(n_frames)}–{max(n_frames)} frame thật/tốc độ "
        f"({n_bags[0]} bag receding itr=1/tốc độ); sinh 8 seed/frame ⇒ CI95 "
        "rộng.",
        "2. **Độ phân giải góc**: DBSCAN 0,7° ở cự ly xa + mật độ điểm giảm "
        "theo r² ⇒ cụm dễ gộp/rớt minPts — ảnh hưởng **cả hai vế như nhau** "
        "(cùng toán tử).",
        "3. **Kịch bản**: thật = ego đỗ, xe chạy qua (plume nhìn từ sau/bên); "
        "sinh = static QĐ14 tương đương hình học (ego đứng yên, xe rời xa).",
        "",
        "## Tái lập",
        "",
        "```bash",
        "# vế thật (~13 phút):",
        "CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \\",
        "  scripts/roadspray_static_plume_box.py --zip <Crafter_static.zip> \\",
        "  --xlsx <meta_data_measurement.xlsx> --meta <meta_data_dataset.json> \\",
        "  --out .scratch/roadspray-cal/tmp/plume_crafter_v7_50m.jsonl",
        "# vế sinh:",
        "CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \\",
        f"  scripts/measure_gen_50m.py --window {lo_m:.0f},{hi_m:.0f} \\",
        f"  --out {args.gen}",
        "# aggregate + chart:",
        "CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \\",
        f"  scripts/plot_gen_vs_real_50m.py --window {lo_m:.0f},{hi_m:.0f} \\",
        f"  --gen {args.gen} --out-md {args.out_md} --out-png {args.out_png}",
        "```",
    ]
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    print(f"xong -> {out_md} + {args.out_png}")


if __name__ == "__main__":
    main()

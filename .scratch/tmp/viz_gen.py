#!/usr/bin/env python3
"""Clip generator hiện tại cho MỘT scene SSPP, wfh mặc định 1 mm (đổi bằng ``--wfh``).

Viết lại từ `.scratch/paper-faithful/viz_dump_ab.py` + `viz_clip.py` (bản đã tạo
`clip_generator.mp4` hôm 26/11). Giữ nguyên bố cục và bảng màu của bản đó, sửa
ba chỗ mà các script `.scratch/tmp/viz_side.py` và `scripts/visualize_plume_vs_real.py`
đang làm SAI so với đường production:

  1. Beam table: `load_beam_table()` → 30 ring, bước az 0,197307°.
     Viz cũ tự dựng `np.linspace(-4.06, 5.88, 32)` với bước az 0,2° ⇒ sai số tia
     ~8 % ⇒ sai số điểm. Đây là lỗi lớn nhất.
  2. `raycast_frame(res.points, ...)` — truyền **toàn bộ** point cloud đã chèn
     plume, không phải `res.points_clean`. `points_clean` là point cloud đã BỎ
     spray thật (đầu vào của augment), nên raycast trên nó không có occlusion
     bởi điểm thật ⇒ detections sai.
  3. `RaycastConfig(max_distance_m=50.0)` tường minh, khớp miền paper.

wfh mặc định 1 mm (= fully covered; `--wfh 0.75` = partially covered). Luôn
`sample_water_film=False` để so sánh chéo tốc độ công bằng — không lấy mẫu theo scene.

Bố cục mỗi frame (giống clip_generator.mp4):
  trên  — BEV (x,y): nền xám, chấm ĐEN = spray thật, chấm XANH = spray generator
  dưới  — nhìn ngang (x,z): cùng hai lớp, thấy độ cao

Chạy:
  CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. /opt/anaconda3/bin/python \
    .scratch/tmp/viz_gen.py \
    --scene Crafter_dynamic/0096_2021-09-08-17-49-24_0 \
    --frames 50 --out .scratch/clips/gen_130kmh.mp4

  # partially covered, scene 30 m
  CONDA_NO_PLUGINS=true env -u PYTHONPATH /opt/anaconda3/bin/python \
    .scratch/tmp/viz_gen.py \
    --scene Crafter_dynamic/0104_2021-09-08-18-01-09_0 \
    --frames 50 --wfh 0.75 --out .scratch/clips/gen_130kmh_wfh075_30m.mp4
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from spray.beam_model import load_beam_table
from spray.plume import PlumeConfig, inject_plume_stateful
from spray.plume_context import PlumeContext
from spray.plume_state import PlumeState
from spray.raycast import RaycastConfig, raycast_frame
from spray.sspp_adapter import _boxes_to_arrays, read_frame_boxes

SPRAY, VEH, BG = 2, 1, 0
SEED = 20261119
WFH_MM = 1.0
CLASS_DIMS = {"crafter": (6.829, 2.419, 2.621), "golf": (4.250, 2.020, 1.501)}
COL = {"real": "#202124", "gen": "#1e8e3e", "bg": "#c2c8ce", "veh": "#1a73e8", "box": "#f9ab00"}
XMAX, YMAX, ZLO, ZHI = 55.0, 14.0, -1.0, 3.0


def read_meta(scene_dir: Path) -> dict:
    import csv
    with (scene_dir / "metadata.txt").open(newline="", encoding="utf-8") as h:
        return next(csv.DictReader(h))


def draw_bev(ax, real, gen, bg, veh, boxes, title):
    ax.scatter(bg[:, 0], bg[:, 1], s=0.25, c=COL["bg"], alpha=0.30, linewidths=0)
    if len(real):
        ax.scatter(real[:, 0], real[:, 1], s=6.0, c=COL["real"], alpha=0.55,
                   linewidths=0, marker="o")
    if len(veh):
        ax.scatter(veh[:, 0], veh[:, 1], s=2.0, c=COL["veh"], alpha=0.95, linewidths=0)
    if len(gen):
        ax.scatter(gen[:, 0], gen[:, 1], s=7.0, c=COL["gen"], alpha=0.95,
                   linewidths=0, marker="o")
    for box in boxes[:1]:
        x, y, _, L, W, _, yaw = (float(v) for v in box[:7])
        pts = [(x + sx * L / 2 * np.cos(yaw) - sy * W / 2 * np.sin(yaw),
                y + sx * L / 2 * np.sin(yaw) + sy * W / 2 * np.cos(yaw))
               for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        pts.append(pts[0])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL["box"], lw=1.6)
    ax.axvline(0.0, color="#d93025", lw=0.7, ls=":", alpha=0.9)
    for r in (10, 20, 30, 40, 50):
        ax.plot([r, r], [-0.35, 0.35], color="#9aa0a6", lw=0.8)
        ax.text(r, 0.9, f"{r}", color="#8a9096", fontsize=6, ha="center")
    ax.set_xlim(0, XMAX)
    ax.set_ylim(-YMAX, YMAX)
    ax.set_aspect("equal")
    ax.set_facecolor("#fbfcfd")
    ax.set_title(title, fontsize=11, color="#202124", loc="left", pad=7)
    ax.set_ylabel("y (m)", color="#3c4043", fontsize=8)
    ax.tick_params(colors="#3c4043", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#dadce0")


def draw_side(ax, real, gen, bg, road_z):
    m = (bg[:, 2] > road_z - 1.5) & (bg[:, 2] < road_z + 4.5)
    ax.scatter(bg[m, 0], bg[m, 2] - road_z, s=0.25, c=COL["bg"], alpha=0.22, linewidths=0)
    for p, c, s, a in ((real, COL["real"], 3.6, 0.5), (gen, COL["gen"], 4.2, 0.95)):
        if len(p):
            ax.scatter(p[:, 0], p[:, 2] - road_z, s=s, c=c, alpha=a, linewidths=0)
    ax.axhline(0.0, color="#80868b", lw=0.8)
    ax.set_xlim(0, XMAX)
    ax.set_ylim(ZLO, ZHI)
    ax.set_aspect("equal")
    ax.set_facecolor("#fbfcfd")
    ax.set_xlabel("x (m) — nhìn ngang", color="#3c4043", fontsize=8)
    ax.set_ylabel("z (m)", color="#3c4043", fontsize=8)
    ax.tick_params(colors="#3c4043", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#dadce0")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--wfh", type=float, default=WFH_MM,
                    help="water film height (mm); default 1.0 = fully covered")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-png", action="store_true")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sc = REPO / "data" / "SemanticSprayDataset" / args.scene
    if not sc.is_dir():
        raise SystemExit(f"không thấy scene: {sc}")
    meta = read_meta(sc)
    obj_kmh = float(meta["object_velocity"])
    ego_kmh = float(meta.get("ego_velocity") or obj_kmh)
    obj_v, ego_v = obj_kmh / 3.6, ego_kmh / 3.6
    cls = "crafter" if "Crafter" in args.scene else "golf"
    if "Crafter" not in args.scene and "Golf" not in args.scene:
        cls = "crafter"

    scans = sorted(p.stem for p in (sc / "velodyne").glob("*.bin"))
    selected = scans[args.start:args.start + args.frames]

    # [PRODUCTION] beam table thật: 30 ring, az 0.197307°
    table = load_beam_table()
    cfg = PlumeConfig()
    state = PlumeState()
    ray_cfg = RaycastConfig(max_distance_m=50.0)

    print(f"scene {args.scene}: {len(selected)} frame · object {obj_kmh:.0f} km/h · "
          f"ego {ego_kmh:.0f} km/h · itr={meta.get('itr_after_water')} "
          f"dist={meta.get('distance_to_object')} · class={cls}", flush=True)
    print(f"  beam table: {len(table.elevation_deg)} ring · az {table.azimuth_step_deg:.6f}° "
          f"· wfh FIXED {args.wfh} mm · max_distance {ray_cfg.max_distance_m} m", flush=True)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".frames_{out.stem}"
    tmp.mkdir(exist_ok=True)
    for old in tmp.glob("*.png"):
        old.unlink()

    n_gen, n_real, n_alive, rng_p50 = [], [], [], []
    for pos, sid in enumerate(selected):
        pts = np.fromfile(sc / "velodyne" / f"{sid}.bin", dtype=np.float32).reshape(-1, 5)
        lab = np.fromfile(sc / "labels" / f"{sid}.label", dtype=np.uint32)
        if lab.size != pts.shape[0]:
            lab = np.zeros(pts.shape[0], dtype=np.uint32)

        bp = sc / "object_labels" / "lidar" / f"{sid}.json"
        if bp.is_file():
            boxes, _, _ = _boxes_to_arrays(read_frame_boxes(bp), obj_v)
            road_z = float(np.median(boxes[:, 2])) if len(boxes) else 0.0
        else:
            xyz = pts[lab == VEH][:, :3]
            if xyz.shape[0] < 10:
                continue
            L, W, H = CLASS_DIMS[cls]
            rear = float(np.percentile(xyz[:, 0], 2.0))
            boxes = np.array([[rear + L / 2, float(np.median(xyz[:, 1])),
                               float(np.percentile(xyz[:, 2], 2.0)), L, W, H, 0, 0, 0]],
                             dtype=np.float32)
            road_z = float(np.percentile(pts[:, 2], 5.0))

        clean = pts[lab != SPRAY].astype(np.float32)
        ctx = PlumeContext(
            scene_token=args.scene, frame_index=pos, epoch=0,
            sensor_origin=np.zeros(3), ego_speed_mps=ego_v,
            object_speed_mps=obj_v, road_z_m=road_z, wfh_mm=args.wfh,
        )
        res = inject_plume_stateful(
            clean, boxes, ctx, state, seed=SEED, token=f"viz/gen/{pos}",
            config=cfg, vehicle_class=cls,
            sample_water_film=False, water_film_mm=args.wfh,
        )
        alive = state.select_alive()
        # [PRODUCTION] khớp spray/plume_transform.py:126-137 — raycast trên
        # `result.points_clean` (đầu vào augment), KHÔNG phải bản đã chèn plume.
        rc = raycast_frame(res.points_clean, alive, table=table, road_z_m=road_z,
                           rng=np.random.default_rng(SEED), config=ray_cfg)
        det = rc.detections[:, :3] if len(rc.detections) else np.zeros((0, 3))

        real = pts[lab == SPRAY][:, :3]
        bg = clean[:, :3][::3]
        veh = clean[:, :3][lab[lab != SPRAY] == VEH]
        n_gen.append(len(det))
        n_real.append(len(real))
        n_alive.append(len(alive))
        if len(det):
            rng_p50.append(float(np.median(np.linalg.norm(det, axis=1))))

        fig = plt.figure(figsize=(9.6, 7.4), facecolor="#ffffff")
        gs = fig.add_gridspec(2, 1, height_ratios=[2.85, 1.0], hspace=0.13)
        ax = fig.add_subplot(gs[0])
        draw_bev(ax, real, det, bg, veh, boxes,
                 f"generator hiện tại · {obj_kmh:.0f} km/h · wfh {args.wfh:.2f} mm")
        ax = fig.add_subplot(gs[1])
        draw_side(ax, real, det, bg, road_z)

        fig.text(0.5, 0.945,
                 f"frame {pos + 1}/{len(selected)}   ·   generator {len(det):3d} điểm   "
                 f"·   spray thật {len(real):3d}   ·   cụm sống {len(alive):2d}",
                 ha="center", fontsize=10.5, color="#202124")
        fig.text(0.5, 0.016,
                 "chấm đen = spray thật (nhãn tay)   ·   chấm xanh = spray generator sinh",
                 ha="center", fontsize=8.5, color="#5f6368")
        fig.savefig(tmp / f"f_{pos:04d}.png", dpi=100, facecolor="#ffffff",
                    bbox_inches="tight")
        plt.close(fig)
        if pos % 10 == 0 or pos == len(selected) - 1:
            print(f"  [{pos + 1}/{len(selected)}] gen {len(det):4d} real {len(real):4d} "
                  f"alive {len(alive):3d}", flush=True)

    n = len(n_gen)
    print(f"\nTổng hợp {n} frame: gen/frame mean {np.mean(n_gen):.1f} (min {min(n_gen)} "
          f"max {max(n_gen)}) · real/frame mean {np.mean(n_real):.1f} · "
          f"cụm sống mean {np.mean(n_alive):.1f} · cự ly det p50 "
          f"{np.median(rng_p50):.2f} m")

    ff = shutil.which("ffmpeg")
    if ff is None:
        print(f"không có ffmpeg; PNG ở {tmp}")
        return 1
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(args.fps),
                    "-i", str(tmp / "f_%04d.png"),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
                   check=True)
    if not args.keep_png:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"xong: {out} ({out.stat().st_size / 1e6:.1f} MB, {n} frame @ {args.fps} fps "
          f"= {n / args.fps:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

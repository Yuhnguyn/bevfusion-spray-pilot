"""Vế SINH cho bảng so sánh thật-vs-sinh 9 tốc độ — Δ = d_step ĐÚNG NGHĨA.

Kế thừa `.scratch/tmp/features_delta_dstep.py` (50/100/130, Δ làm tròn tới giá trị
có sẵn 1.5/2.5/4.0) nhưng:
- đủ **9 tốc độ** 50–130 km/h bước 10;
- Δ = |v|·Δt **chính xác** (không làm tròn tới giá trị có sẵn nữa), Δt = 0,1 s
  `[PAPER]` "∆t = 100 ms" — vế thật đo lại cùng Δ trong
  `.scratch/roadspray-cal/tmp/plume_crafter_v6_dstep.jsonl`
  (scripts/roadspray_static_plume_box.py --slice-widths ...);
- gen-side RIÊNG, không đọc JSONL thật (chạy song song với phép đo thật);
  ghép ở bước aggregate riêng.

Logic gen_side giữ NGUYÊN từ features_delta_dstep.py (cùng seed, cùng config)
để 3 mốc 50/100/130 tái lập được bảng §3 của `docs/measurements/generator-vs-real-features.md`.

Chạy (máy Windows, PYTHONPATH sang .venv để có rosbags):
  $env:PYTHONPATH=".;D:/VF/bevfusion-spray-pilot/.venv/Lib/site-packages"
  python .scratch/tmp/gen_delta_dstep_9speed.py [n_seed]
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import measure_plume_size_tail as m  # noqa: E402
from spray.plume import PlumeConfig, inject_plume_stateful  # noqa: E402
from spray.plume_state import PlumeState, PlumeStateConfig  # noqa: E402
from spray.raycast import RaycastConfig, raycast_frame  # noqa: E402
from spray.semantic_stats import ANGULAR_EPS_DEG, MIN_PTS, cluster_angular  # noqa: E402

OUT = REPO / ".scratch/tmp/features_delta_dstep_gen9.json"

BOX_LEN, BOX_HALF_W, BOX_H, H_ABOVE = 20.0, 3.4 / 2.0, 1.5, 0.15
CAL_LO, CAL_HI = 18.0, 38.0
DT_STEP_S = 0.1                       # paper: ∆t = 100 ms
N_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 8
SPEEDS = [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0]
# Δ = d_step CHÍNH XÁC (không làm tròn tới giá trị có sẵn như bản 3 tốc độ)
DELTA_BY_SPEED = {v: round(v / 3.6 * DT_STEP_S, 4) for v in SPEEDS}


def cluster_stats(points: np.ndarray, depth: np.ndarray) -> dict:
    centroid = points.mean(axis=0)
    return {
        "radius": float(np.linalg.norm(points - centroid, axis=1).max()),
        "n": int(points.shape[0]),
        "depth": float(depth.mean()),
        "h": float(points[:, 2].mean()),
    }


def gen_frame_clusters(detections: np.ndarray, car_x: float, delta: float) -> list[dict]:
    if detections.shape[0] < MIN_PTS:
        return []
    pos = detections[:, :3].astype(np.float64)
    rear_x = car_x - m.VEHICLE_BOX_LENGTH_M / 2.0
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2] - m.ROAD_Z_M
    depth = rear_x - x
    mask = ((depth >= 0) & (depth <= BOX_LEN) & (np.abs(y) <= BOX_HALF_W)
            & (z >= H_ABOVE) & (z <= BOX_H))
    sel, dep = pos[mask], depth[mask]
    if sel.shape[0] < MIN_PTS:
        return []
    out = []
    edges = np.arange(0.0, BOX_LEN + delta, delta)
    for a, b in zip(edges[:-1], edges[1:]):
        member = (dep >= a) & (dep < b)
        chunk, cdep = sel[member], dep[member]
        if chunk.shape[0] < MIN_PTS:
            continue
        labels = cluster_angular(chunk, eps_deg=ANGULAR_EPS_DEG, min_pts=MIN_PTS)
        for label in np.unique(labels[labels >= 0]):
            take = labels == label
            out.append(cluster_stats(chunk[take], cdep[take]))
    return out


def gen_side(speed: float, delta: float, seed: int) -> dict:
    table = m.production_table()
    state = PlumeState(PlumeStateConfig())
    config = PlumeConfig(point_cloud_range=(-60.0, -20.0, -6.0, 220.0, 20.0, 6.0))
    speed_mps = speed / 3.6
    step = m.STATIC_DT_S * speed_mps
    start_x = m.STATIC_MIN_TAIL_RANGE_M + step + 0.5
    n_steps = int(np.ceil((m.STATIC_END_X_M - start_x) / step)) + 1

    rng_bg = np.random.default_rng(seed)
    bg = np.zeros((m.BACKGROUND_POINTS, 5), dtype=np.float32)
    bg[:, 0] = rng_bg.uniform(-27, 27, m.BACKGROUND_POINTS)
    bg[:, 1] = rng_bg.uniform(-27, 27, m.BACKGROUND_POINTS)
    bg[:, 2] = m.ROAD_Z_M

    clusters, cpf = [], []
    with contextlib.redirect_stdout(io.StringIO()):
        for index in range(n_steps):
            car_x = start_x + step * index
            result = inject_plume_stateful(
                bg, m._static_box(car_x, speed_mps),
                m._static_context(speed, index), state,
                seed=seed * 100_000 + index, token=f"d/{index}", config=config,
            )
            ray = raycast_frame(result.points_clean, state.all_alive(), table=table,
                                road_z_m=m.ROAD_Z_M,
                                rng=np.random.default_rng(seed * 777 + index),
                                config=RaycastConfig(p_det_scale=1.0))
            frame_cl = gen_frame_clusters(ray.detections, car_x, delta)
            if CAL_LO <= car_x <= CAL_HI:
                clusters.extend(frame_cl)
                cpf.append(len(frame_cl))
    return {"cpf": float(np.mean(cpf)) if cpf else float("nan"),
            "n_frame": len(cpf), "clusters": clusters}


def main() -> None:
    t0 = time.time()
    out: dict = {"delta_by_speed": DELTA_BY_SPEED, "n_seed": N_SEED,
                 "cal_window_m": [CAL_LO, CAL_HI], "box_m": [BOX_LEN, BOX_HALF_W * 2, BOX_H],
                 "speeds": {}}
    print(f"Δ = d_step chính xác = |v|·{DT_STEP_S}s: "
          f"{ {int(k): v for k, v in DELTA_BY_SPEED.items()} }", flush=True)
    for speed in SPEEDS:
        delta = DELTA_BY_SPEED[speed]
        cpf_per_seed, clusters = [], []
        for seed in range(1, N_SEED + 1):
            g = gen_side(speed, delta, seed)
            cpf_per_seed.append(g["cpf"])
            clusters.extend(g["clusters"])
            print(f"  {speed:.0f} km/h seed {seed}/{N_SEED} "
                  f"cpf={g['cpf']:.2f} (n_frame={g['n_frame']}) "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
        out["speeds"][str(int(speed))] = {
            "delta_m": delta, "d_step_m": speed / 3.6 * DT_STEP_S,
            "cpf_per_seed": cpf_per_seed,
            "n_pts_per_cluster_list": [c["n"] for c in clusters],
            "radius_list": [c["radius"] for c in clusters],
            "depth_list": [c["depth"] for c in clusters],
        }
        OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"xong trong {time.time() - t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()

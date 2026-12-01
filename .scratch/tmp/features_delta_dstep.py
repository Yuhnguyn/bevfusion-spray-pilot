"""So sánh thật vs sinh với Δ = d_step (quãng xe đi trong 1 scan) — phương án A.

Δ = |v| × Δt, Δt = 0,1 s (paper: "∆t = 100 ms").
  50 km/h → 1,39 m, làm tròn lên giá trị có sẵn 1,5 m
  100 km/h → 2,78 m → 2,5 m
  130 km/h → 3,61 m → 4,0 m

Đây là cách đọc thẳng định nghĩa paper:
"divided by the length ratio of the spray region to the distance the object
 traveled during one scan of the sensor" — mỗi lát = một bước quét, nên số cụm
mỗi lát chính là số cụm mỗi bước thời gian, không cần chuẩn hoá thêm.

Vế THẬT dùng sẵn 5 giá trị Δ trong JSONL (không phải chạy lại 13 phút).
Vế SINH cắt lát theo cùng Δ.

  CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. \
    /opt/anaconda3/bin/python .scratch/tmp/features_delta_dstep.py [n_seed]
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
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

REAL = REPO / ".scratch/roadspray-cal/tmp/plume_crafter_v5.jsonl"
OUT = REPO / ".scratch/tmp/features_delta_dstep.json"

BOX_LEN, BOX_HALF_W, BOX_H, H_ABOVE = 20.0, 3.4 / 2.0, 1.5, 0.15
CAL_LO, CAL_HI = 18.0, 38.0
DT_STEP_S = 0.1                       # paper: ∆t = 100 ms
N_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 8

# Δ theo tốc độ: giá trị có sẵn trong JSONL gần nhất với |v|·Δt
DELTA_BY_SPEED = {50.0: 1.5, 100.0: 2.5, 130.0: 4.0}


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


def real_side(speed: float, delta: float) -> dict:
    key = str(delta)
    rows = [json.loads(line) for line in REAL.open(encoding="utf-8")]
    sel = [r for r in rows
           if abs(r["speed_kmh"] - speed) < 10 and CAL_LO <= r["car_range"] <= CAL_HI]
    per_frame = [len(r["rear_by_width"][key]) for r in sel]
    clusters = [c for r in sel for c in r["rear_by_width"][key]]
    return {"n_frame": len(sel), "cpf": float(np.mean(per_frame)) if per_frame else np.nan,
            "clusters": clusters}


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
    return {"cpf": float(np.mean(cpf)) if cpf else np.nan, "clusters": clusters}


def boot(values: np.ndarray, rng, n=2000) -> tuple[float, float]:
    if values.size < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, values.size, (n, values.size))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    rng = np.random.default_rng(20261128)
    out: dict = {"delta_by_speed": DELTA_BY_SPEED, "n_seed": N_SEED, "speeds": {}}
    print(f"Δ theo tốc độ = |v|·Δt: {DELTA_BY_SPEED}\n")
    print(f"{'km/h':>5} {'Δ':>5} {'THẬT':>8} {'SINH':>8} {'CI95':>16} {'tỉ':>7}  "
          f"{'điểm/cụm thật':>13} {'sinh':>7}  {'r50 thật':>8} {'r50 sinh':>8}")
    for speed, delta in DELTA_BY_SPEED.items():
        real = real_side(speed, delta)
        cpf_gen = []
        cl_gen = []
        for seed in range(N_SEED):
            g = gen_side(speed, delta, seed + 1)
            if not np.isnan(g["cpf"]):
                cpf_gen.append(g["cpf"])
                cl_gen.extend(g["clusters"])
        arr = np.asarray(cpf_gen)
        lo, hi = boot(arr, rng)
        ratio = float(arr.mean() / real["cpf"]) if real["cpf"] else np.nan
        n_real = np.median([c["n"] for c in real["clusters"]]) if real["clusters"] else np.nan
        n_gen = np.median([c["n"] for c in cl_gen]) if cl_gen else np.nan
        r_real = [c["radius"] for c in real["clusters"]]
        r_gen = [c["radius"] for c in cl_gen]
        npc_real = [c["n"] for c in real["clusters"]]
        npc_gen = [c["n"] for c in cl_gen]
        print(f"{speed:5.0f} {delta:5.1f} {real['cpf']:8.2f} {arr.mean():8.2f} "
              f"[{lo:5.2f};{hi:6.2f}] {ratio:7.2f}×  {n_real:13.1f} {n_gen:7.1f} "
              f"{np.median(r_real) if r_real else float('nan'):7.3f} "
              f"{np.median(r_gen) if r_gen else float('nan'):7.3f}")
        out["speeds"][str(int(speed))] = {
            "delta_m": delta, "d_step_m": speed / 3.6 * DT_STEP_S,
            "real": {"cpf": real["cpf"], "n_frame": real["n_frame"],
                     "n_pts_per_cluster_p50": float(n_real),
                     "radius_p50": float(np.median(r_real)) if r_real else float("nan"),
                     "n_per_cluster_list": npc_real, "radius_list": r_real},
            "gen": {"cpf_mean": float(arr.mean()), "cpf_ci95": [lo, hi],
                    "n_seed": int(arr.size),
                    "n_pts_per_cluster_p50": float(n_gen),
                    "radius_p50": float(np.median(r_gen)) if r_gen else float("nan"),
                    "n_per_cluster_list": npc_gen, "radius_list": r_gen},
            "ratio": ratio,
        }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\nlưu {OUT}")


if __name__ == "__main__":
    main()

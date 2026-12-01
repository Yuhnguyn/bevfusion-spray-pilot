"""Tách bạch tổn thất cụm qua từng tầng của generator — 9 tốc độ.

Câu hỏi 7b: sinh chỉ 2,9–5,4 cụm/frame (phẳng) trong khi thật 8,15→27,50→18,92
và bảng đích 9,04→35,86→33,08 (Δ=1,0 m). Cụm mất ở tầng nào? Vì sao phẳng?

Các tầng đo:
  T0  bảng đích visible(v)              [Δ=1,0 m, hộp 20 m sau đuôi]
  T1  rate = visible / K(T_ref)          [cụm sinh mỗi chu kỳ 0,1 s]
  T2  alive TỔNG (state bão hoà)
  T3  alive trong hộp 20 m sau đuôi xe
  T4  detections (raycast) trong hộp
  T5  DBSCAN lát Δ=1,0 m trên det        [đơn vị bảng đích]
  T6  DBSCAN lát Δ=d_step trên det       [đơn vị bảng 7b]

Kịch bản: hệ XE (ego bám theo = cùng hình học tương đối cụm↔xe với static
ego-đỗ/xe-chạy-ra-xa), rear cố định 28 m, warm start 400 chu kỳ ⇒ bão hoà.
wfh CỐ ĐỊNH 1,0 mm (tắt sample) để tách biến — không để nhiễu wfh làm mờ kết quả.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from spray.beam_model import BeamTable, ELEVATION_MAX_DEG, ELEVATION_MIN_DEG
from spray.plume import (
    PlumeConfig,
    cluster_rate_for_speed,
    lifetime_time_constant,
    steady_state_alive_factor,
    inject_plume_stateful,
)
from spray.plume_context import PlumeContext
from spray.plume_state import PlumeState
from spray.raycast import raycast_frame
from spray.semantic_stats import ANGULAR_EPS_DEG, MIN_PTS, cluster_angular

DT = 0.1
SPEEDS = [50, 60, 70, 80, 90, 100, 110, 120, 130]
WARMUP = 400
MEASURE = 30
REAR_X = 28.0
CAR_LEN = 6.8
BOX_LEN = 20.0
BOX_HALF_W = 1.7
BOX_H = 1.5
ROAD_Z = 0.0


def vlp32c_table():
    elevation = np.linspace(ELEVATION_MIN_DEG, ELEVATION_MAX_DEG, 32, dtype=np.float64)
    return BeamTable(elevation_deg=tuple(float(v) for v in elevation), azimuth_step_deg=0.2)


def clusters_in_slabs(gen: np.ndarray, rear_x: float, delta: float) -> int:
    x, y, z = gen[:, 0], gen[:, 1], gen[:, 2] - ROAD_Z
    inside = ((x <= rear_x) & (x >= rear_x - BOX_LEN)
              & (np.abs(y) <= BOX_HALF_W) & (z >= 0.0) & (z <= BOX_H))
    sel = gen[inside]
    if sel.shape[0] < MIN_PTS:
        return 0
    total = 0
    edges = np.arange(rear_x - BOX_LEN, rear_x + delta, delta)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (sel[:, 0] >= a) & (sel[:, 0] < b)
        chunk = sel[m]
        if chunk.shape[0] < MIN_PTS:
            continue
        labels = cluster_angular(chunk, eps_deg=ANGULAR_EPS_DEG, min_pts=MIN_PTS)
        ids = labels[labels >= 0]
        if ids.size:
            total += int(np.unique(ids).size)
    return total


def in_box_mask(pos: np.ndarray) -> np.ndarray:
    return ((pos[:, 0] <= REAR_X) & (pos[:, 0] >= REAR_X - BOX_LEN)
            & (np.abs(pos[:, 1]) <= BOX_HALF_W)
            & (pos[:, 2] - ROAD_Z >= 0.0) & (pos[:, 2] - ROAD_Z <= BOX_H))


def simulate(kmh: float, fixed_wfh: bool = True) -> dict:
    speed = kmh / 3.6
    cfg = PlumeConfig(water_film_mm=1.0 if fixed_wfh else None)
    state = PlumeState()
    table = vlp32c_table()
    rng = np.random.default_rng(7)

    T = lifetime_time_constant(kmh, cfg)
    K = steady_state_alive_factor(kmh, cfg)
    rate = cluster_rate_for_speed(kmh, cfg, "crafter")

    def make_ctx(i: int) -> PlumeContext:
        return PlumeContext(
            scene_token="diag9", frame_index=i, epoch=0,
            sensor_origin=np.zeros(3), ego_speed_mps=speed,
            object_speed_mps=speed, wfh_mm=1.0, road_z_m=ROAD_Z,
        )

    def spawn_step(ctx, i: int) -> None:
        state.advance(DT, ego_velocity=np.array([speed, 0.0, 0.0]))
        state.prune(dt=DT, rng=rng)
        slab = speed * DT
        center = np.array([REAR_X - slab / 2.0, 0.0, ROAD_Z + BOX_H / 2.0])
        extents = np.array([slab / 2.0, 1.7, BOX_H / 2.0])
        state.spawn(ctx, object_id=0, rng=rng, dt=DT, center=center,
                    extents=extents, vehicle_class="crafter",
                    direction=np.array([1.0, 0.0, 0.0]))

    for i in range(WARMUP):
        spawn_step(make_ctx(i), i)

    acc = {"alive_total": [], "alive_box": [], "det_box": [], "cpf_1m": [], "cpf_dstep": []}
    for i in range(MEASURE):
        ctx = make_ctx(WARMUP + i)
        boxes = np.array([[REAR_X + CAR_LEN / 2.0, 0.0, ROAD_Z,
                           CAR_LEN, 2.4, 2.6, 0.0]], dtype=np.float64)
        empty = np.zeros((0, 5), dtype=np.float32)
        result = inject_plume_stateful(empty, boxes, ctx, state,
                                       seed=1000 + i, token="diag9", config=cfg)
        alive_pos = np.array([c.pos for c in state.select_alive()]) \
            if state.select_alive() else np.zeros((0, 3))
        acc["alive_total"].append(len(state.select_alive()))
        acc["alive_box"].append(int(in_box_mask(alive_pos).sum()) if len(alive_pos) else 0)

        ray = raycast_frame(result.points_clean, state.select_alive(), table=table,
                            road_z_m=ROAD_Z, rng=np.random.default_rng(555 + i))
        det = ray.detections[:, :3] if len(ray.detections) else np.zeros((0, 3))
        m = in_box_mask(det) if len(det) else np.zeros(len(det), dtype=bool)
        det_box = det[m]
        acc["det_box"].append(int(m.sum()))
        acc["cpf_1m"].append(clusters_in_slabs(det_box, REAR_X, 1.0) if m.any() else 0)
        acc["cpf_dstep"].append(clusters_in_slabs(det_box, REAR_X, speed * DT) if m.any() else 0)

    mean = {k: float(np.mean(v)) for k, v in acc.items()}
    mean.update({"kmh": kmh, "T": T, "K": K, "rate": rate,
                 "visible": rate * K, "dstep": speed * DT})
    return mean


def main() -> None:
    print("Hệ xe (ego bám theo), rear=28 m, wfh cố định 1 mm, warm start 400 chu kỳ")
    print(f"{'km/h':>5} {'T':>5} {'K':>6} {'rate':>5} | {'đích':>6} {'alive':>6} {'hộp20m':>7} "
          f"{'det/hộp':>8} | {'cpf Δ=1m':>9} {'cpf Δ=dstep':>12} | {'dstep':>6}")
    for kmh in SPEEDS:
        s = simulate(float(kmh))
        print(f"{kmh:>5} {s['T']:5.2f} {s['K']:6.2f} {s['rate']:5.2f} | "
              f"{s['visible']:6.1f} {s['alive_total']:6.1f} {s['alive_box']:7.1f} "
              f"{s['det_box']:8.1f} | {s['cpf_1m']:9.1f} {s['cpf_dstep']:12.1f} | {s['dstep']:6.2f}")


if __name__ == "__main__":
    main()

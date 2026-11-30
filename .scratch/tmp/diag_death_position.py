"""Theo dõi VỆ CHẾT của từng cụm — bằng chứng trực tiếp cho "trần quá cảnh".

Mỗi cụm sinh ra sau đuôi xe, giữ vận tốc mặt đất = vận tốc xe, drag C=−0,15
triệt tiêu nó. Xe lùi ra xa ⇒ khoảng cách cụm↔đuôi xe tăng dần. Cụm chết ở:
  - cách đuôi xe d_death (m)  — nếu > 20 m thì chết NGOÀI hộp đo
  - tuổi t_death (s)          — so với T lý thuyết
Đo phân bố của cả hai theo 9 tốc độ, ở trạng thái bão hoà.

Kịch bản giống diag_cpf_stages.py: hệ xe (ego bám theo), rear cố định 28 m,
wfh = 1 mm, warm start 400 chu kỳ, quan sát 300 chu kỳ.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from spray.plume import (
    PlumeConfig,
    cluster_rate_for_speed,
    lifetime_time_constant,
)
from spray.plume_context import PlumeContext
from spray.plume_state import PlumeState

DT = 0.1
SPEEDS = [50, 60, 70, 80, 90, 100, 110, 120, 130]
WARMUP = 400
OBSERVE = 300
REAR_X = 28.0
CAR_LEN = 6.8
BOX_LEN = 20.0
ROAD_Z = 0.0


def run(kmh: float) -> dict:
    speed = kmh / 3.6
    cfg = PlumeConfig(water_film_mm=1.0)
    state = PlumeState()
    rng = np.random.default_rng(11)

    T = lifetime_time_constant(kmh, cfg)
    rate = cluster_rate_for_speed(kmh, cfg, "crafter")

    def ctx(i: int) -> PlumeContext:
        return PlumeContext(
            scene_token="death", frame_index=i, epoch=0,
            sensor_origin=np.zeros(3), ego_speed_mps=speed,
            object_speed_mps=speed, wfh_mm=1.0, road_z_m=ROAD_Z,
        )

    def spawn_one(c: PlumeContext) -> None:
        state.advance(DT, ego_velocity=np.array([speed, 0.0, 0.0]))
        state.prune(dt=DT, rng=rng)
        slab = speed * DT
        center = np.array([REAR_X - slab / 2.0, 0.0, ROAD_Z + 0.75])
        extents = np.array([slab / 2.0, 1.7, 0.75])
        state.spawn(c, object_id=0, rng=rng, dt=DT, center=center,
                    extents=extents, vehicle_class="crafter",
                    direction=np.array([1.0, 0.0, 0.0]))

    for i in range(WARMUP):
        spawn_one(ctx(i))

    # Theo dõi cụm theo cluster_id: ghi vị trí lúc sinh (khoảng cách sau đuôi),
    # rồi đối chiếu lúc chết qua các cụm biến mất.
    births: dict[int, float] = {}     # id -> khoảng cách sau đuôi lúc sinh (m)
    deaths: dict[int, tuple[float, float]] = {}  # id -> (d_death, age_death)
    prev_ids: set[int] = set()
    for _ in state.all_alive():
        prev_ids.add(_.cluster_id)
        births[_.cluster_id] = REAR_X - float(_.pos[0])

    for i in range(OBSERVE):
        spawn_one(ctx(WARMUP + i))
        cur = {c.cluster_id: c for c in state.all_alive()}
        # cụm biến mất = chết (prune) hoặc bị cull ở 50 m — ghi dấu
        for cid in prev_ids - set(cur):
            if cid not in deaths:
                deaths[cid] = (float("nan"), float("nan"))  # cull, không phải chết tự nhiên
        for cid, c in cur.items():
            births.setdefault(cid, REAR_X - float(c.pos[0]))
        prev_ids = set(cur)

        # bắt sự kiện chết: chạy lại prune thủ công để biết cụm nào vừa tan
        # (đơn giản hơn: so alive trước/sau spawn_one đã phía trên)

    # Đo chính xác hơn: chạy lại quan sát, mỗi chu kỳ so tập sống trước/sau prune
    births2: dict[int, float] = {}
    deaths2: dict[int, tuple[float, float]] = {}
    state2 = PlumeState()
    rng2 = np.random.default_rng(11)

    def ctx2(i: int) -> PlumeContext:
        return PlumeContext(
            scene_token="death2", frame_index=i, epoch=0,
            sensor_origin=np.zeros(3), ego_speed_mps=speed,
            object_speed_mps=speed, wfh_mm=1.0, road_z_m=ROAD_Z,
        )

    for i in range(WARMUP + OBSERVE):
        c = ctx2(i)
        state2.advance(DT, ego_velocity=np.array([speed, 0.0, 0.0]))
        alive_before = {cl.cluster_id: cl for cl in state2.all_alive()}
        state2.prune(dt=DT, rng=rng2)
        alive_after = {cl.cluster_id: cl for cl in state2.all_alive()}
        for cid in alive_before:
            d = REAR_X - float(alive_before[cid].pos[0])
            if cid not in births2:
                births2[cid] = d
            if cid not in alive_after and i >= WARMUP:
                cl = alive_before[cid]
                deaths2[cid] = (d, float(cl.age))
        slab = speed * DT
        center = np.array([REAR_X - slab / 2.0, 0.0, ROAD_Z + 0.75])
        extents = np.array([slab / 2.0, 1.7, 0.75])
        state2.spawn(c, object_id=0, rng=rng2, dt=DT, center=center,
                     extents=extents, vehicle_class="crafter",
                     direction=np.array([1.0, 0.0, 0.0]))

    dd = np.array([v[0] for v in deaths2.values()])
    aa = np.array([v[1] for v in deaths2.values()])
    return {
        "kmh": kmh, "T": T, "rate": rate,
        "n_chet": len(dd),
        "d_chet_p50": float(np.median(dd)),
        "d_chet_p10": float(np.percentile(dd, 10)),
        "d_chet_p90": float(np.percentile(dd, 90)),
        "phan_tram_chet_ngoai_hop": float((dd > BOX_LEN).mean() * 100),
        "phan_tram_chet_truoc_5m": float((dd < 5.0).mean() * 100),
        "age_chet_p50": float(np.median(aa)),
        "vT": speed * T,
    }


def main() -> None:
    print("Vế chết của cụm (warm start 400 chu kỳ, quan sát 300 chu kỳ, wfh=1 mm)")
    print(f"{'km/h':>5} {'T(s)':>5} {'v·T(m)':>7} | {'d_chết p10':>10} {'p50':>6} {'p90':>6} | "
          f"{'% chết <5m':>10} {'% chết >20m (ngoài hộp)':>24} | {'tuổi chết p50':>13}")
    for kmh in SPEEDS:
        s = run(float(kmh))
        print(f"{s['kmh']:>5} {s['T']:5.2f} {s['vT']:7.1f} | "
              f"{s['d_chet_p10']:10.1f} {s['d_chet_p50']:6.1f} {s['d_chet_p90']:6.1f} | "
              f"{s['phan_tram_chet_truoc_5m']:10.0f} {s['phan_tram_chet_ngoai_hop']:24.0f} | "
              f"{s['age_chet_p50']:13.2f}")


if __name__ == "__main__":
    main()

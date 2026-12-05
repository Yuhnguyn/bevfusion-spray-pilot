#!/usr/bin/env python3
"""Đo vế SINH ở cửa sổ cự ly 45–55 m — đối chiếu vế thật `plume_crafter_v7_50m.jsonl`.

Cùng kịch bản static QĐ14 với `measure_speed` (ego ĐỨNG YÊN, xe chạy ra xa,
`production_table()` 54 750 tia, KHÔNG tune tham số) nhưng:
- quỹ đạo dừng ở ~56 m (không chạy tới 200 m — cửa sổ chỉ 45–55 m);
- không cắt `MEASURE_FRAMES` — state tích luỹ tự nhiên dọc quỹ đạo, đúng hình
  học thật (plume lúc xe @50 m mang cả lịch sử xe đi qua 18–45 m);
- hộp đo **neo theo `car_x` hiện tại** (bản `static_slice_cluster_sizes` neo
  cứng `BOX_CENTRE_X_M = 20` — chỉ đúng cho cửa sổ cũ).

Hộp đo: dài `WINDOW_HI_M − VEHICLE_BOX_LENGTH_M/2` ≈ 51,6 m (đủ với từ mặt
đuôi ở mép xa của cửa sổ về tới ego), rộng 3,4 m, cao (0,15; 1,5] m. Hằng
số import từ script cal là 20 m — hộp của phép đo 18–38 m cũ; dùng nó ở đây
sẽ cắt cụt vệt. Đổi bằng `--box`.

Quỹ đạo bắt đầu ở 2 m (`--start-m`): vệt chỉ phủ được quãng xe ĐÃ chạy, nên
khởi động ở 18,5 m để trống vùng sát ego (đo được depth_max 21,4 m so với
38,4 m khi chạy từ 2 m). Warm start mặc định TẮT vì nó nhồi trạng thái dừng
ở một điểm rồi chết dần — bật bằng `--warm-start` khi so với clip SSPP.

Toán tử cụm: DBSCAN góc `eps = 0,7°` / `minPts = 3` cho `cpf_*`; `n_state`
đếm thẳng `PlumeState` (không DBSCAN) vì generator đã có nhãn cụm.

Chạy (~10–30 phút):
    CONDA_NO_PLUGINS=true env -u PYTHONPATH PYTHONPATH=. \\
        /opt/anaconda3/bin/python scripts/measure_gen_50m.py
Output: `.scratch/roadspray-cal/tmp/gen_50m.json` — mỗi frame
`{car_x, n_behind, n_state, cpf_1.0, cpf_dstep}` (`cpf_1.0` là tên cũ của
capsule rộng, giữ nguyên để không phá artifact đã đo).
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

from scripts.measure_plume_size_tail import (  # noqa: E402
    BOX_HEIGHT_M,
    BOX_LENGTH_M,
    BOX_WIDTH_M,
    H_ABOVE_M,
    ROAD_Z_M,
    SLICE_WIDTH_M,
    STATIC_DT_S,
    STATIC_MIN_TAIL_RANGE_M,
    VEHICLE_BOX_LENGTH_M,
    _static_box,
    _static_context,
    production_table,
)
from spray.plume import PlumeConfig, inject_plume_stateful  # noqa: E402
from spray.plume_state import PlumeState, PlumeStateConfig  # noqa: E402
from spray.raycast import RaycastConfig, raycast_frame  # noqa: E402
from spray.semantic_stats import (  # noqa: E402
    ANGULAR_EPS_DEG,
    MIN_PTS,
    cluster_angular,
)

WINDOW_LO_M = 45.0
WINDOW_HI_M = 55.0
# Hộp mặc định suy từ cửa sổ: từ mặt đuôi ở mép xa về tới ego.
BOX_LENGTH_M = WINDOW_HI_M - VEHICLE_BOX_LENGTH_M / 2.0
SPEEDS_KMH = (50, 60, 70, 80, 90, 100, 110, 120, 130)
SEEDS = 8
BACKGROUND_POINTS = 30_000
OUT_PATH = Path(".scratch/roadspray-cal/tmp/gen_50m.json")


def box_metrics_at(
    detections: np.ndarray,
    car_x: float,
    slice_widths: tuple[float, ...] = (SLICE_WIDTH_M,),
) -> dict:
    """Điểm trong hộp sau đuôi + kích thước cụm theo TỪNG bề dày lát.

    Hộp neo theo ``car_x``; mỗi width cho một cột cpf (lát dày hơn gộp mạnh
    hơn — DBSCAN không có chiều cự ly). Trả ``{"n_behind": int, "cpf":
    {str(width): int}}``.
    """
    if detections.shape[0] == 0:
        return {"n_behind": 0, "cpf": {str(w): 0 for w in slice_widths}}
    pos = detections[:, :3].astype(np.float64)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    depth = (car_x - VEHICLE_BOX_LENGTH_M / 2.0) - x
    height = z - ROAD_Z_M
    base = (
        (np.abs(y) <= BOX_WIDTH_M / 2.0)
        & (height > H_ABOVE_M)
        & (height <= BOX_HEIGHT_M)
    )
    behind = base & (depth >= 0.0) & (depth <= BOX_LENGTH_M)
    n_behind = int(behind.sum())
    cpf: dict[str, int] = {str(w): 0 for w in slice_widths}
    if n_behind < MIN_PTS:
        return {"n_behind": n_behind, "cpf": cpf}
    points = pos[behind]
    depths = depth[behind]
    for width in slice_widths:
        count = 0
        capsules = np.floor(depths / width).astype(np.int64)
        for capsule in np.unique(capsules):
            members = points[capsules == capsule]
            if members.shape[0] < MIN_PTS:
                continue
            labels = cluster_angular(members, eps_deg=ANGULAR_EPS_DEG,
                                     min_pts=MIN_PTS)
            count += int(np.unique(labels[labels >= 0]).size)
        cpf[str(width)] = count
    return {"n_behind": n_behind, "cpf": cpf}


def state_clusters_in_box(state, car_x: float) -> int:
    """Số cụm ĐANG SỐNG trong hộp sau đuôi — đếm thẳng state, KHÔNG DBSCAN.

    Generator đã có ``SprayCluster`` nên chạy DBSCAN lên detection của nó là
    double clustering: ở 50 m hai cụm cách nhau ~0,34° < ``eps = 0,7°`` nên bị
    nối thành một chuỗi, trả về "1 cụm" vô nghĩa.
    """
    alive = state.select_alive()
    if not alive:
        return 0
    pos = np.array([cluster.pos for cluster in alive], dtype=np.float64)
    depth = (car_x - VEHICLE_BOX_LENGTH_M / 2.0) - pos[:, 0]
    height = pos[:, 2] - ROAD_Z_M
    inside = (
        (np.abs(pos[:, 1]) <= BOX_WIDTH_M / 2.0)
        & (height > H_ABOVE_M)
        & (height <= BOX_HEIGHT_M)
        & (depth >= 0.0)
        & (depth <= BOX_LENGTH_M)
    )
    return int(inside.sum())


def measure_speed_window(
    speed_kmh: float,
    seed: int,
    table,
    lo_m: float = WINDOW_LO_M,
    hi_m: float = WINDOW_HI_M,
    warm_start: bool = False,
    start_m: float | None = None,
) -> list[dict]:
    """Chạy quỹ đạo static, trả các frame có xe trong cửa sổ ``[lo_m; hi_m]``."""
    config = PlumeConfig(
        point_cloud_range=(-60.0, -20.0, -6.0, 220.0, 20.0, 6.0),
        sample_water_film=False,
        water_film_mm=1.0,
    )
    state = PlumeState(PlumeStateConfig())
    speed_mps = speed_kmh / 3.6
    step_m = speed_mps * STATIC_DT_S
    # start_m lùi điểm xuất phát để plume có đủ lịch sử: ở 45–55 m vệt chỉ
    # phủ được quãng xe đã chạy, nên khởi động ở 21,8 m sẽ để trống 0–22 m.
    start_x = (
        start_m if start_m is not None
        else STATIC_MIN_TAIL_RANGE_M + step_m + 0.5
    )
    end_x = hi_m + VEHICLE_BOX_LENGTH_M / 2.0 + step_m
    n_steps = max(int(np.ceil((end_x - start_x) / step_m)) + 1, 1)
    rng_background = np.random.default_rng(seed)
    background = np.zeros((BACKGROUND_POINTS, 5), dtype=np.float32)
    background[:, 0] = rng_background.uniform(-27, 27, BACKGROUND_POINTS)
    background[:, 1] = rng_background.uniform(-27, 27, BACKGROUND_POINTS)
    background[:, 2] = ROAD_Z_M

    frames: list[dict] = []
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        for index in range(n_steps):
            car_x = start_x + step_m * index
            result = inject_plume_stateful(
                background,
                _static_box(car_x, speed_mps),
                _static_context(speed_kmh, index),
                state,
                seed=seed * 100_000 + index,
                token=f"tail/{index}",
                config=config,
                warm_start=warm_start,
            )
            ray = raycast_frame(
                result.points_clean,
                state.all_alive(),
                table=table,
                road_z_m=ROAD_Z_M,
                rng=np.random.default_rng(seed * 777 + index),
                config=RaycastConfig(),
            )
            if not (lo_m <= car_x <= hi_m):
                continue
            d_step = speed_mps * STATIC_DT_S
            metrics = box_metrics_at(
                ray.detections, car_x, slice_widths=(SLICE_WIDTH_M, d_step)
            )
            frames.append(
                {"car_x": round(car_x, 3), "n_behind": metrics["n_behind"],
                 "n_state": state_clusters_in_box(state, car_x),
                 "cpf_1.0": metrics["cpf"][str(SLICE_WIDTH_M)],
                 "cpf_dstep": metrics["cpf"][str(d_step)]}
            )
    return frames


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--window", default="45,55",
                        help="cửa sổ cự ly xe (m), dạng lo,hi")
    parser.add_argument("--out", default=str(OUT_PATH))
    parser.add_argument("--warm-start", action="store_true",
                        help="nhồi trạng thái dừng ở frame đầu (mặc định TẮT)")
    parser.add_argument("--start-m", type=float, default=2.0,
                        help="car_x lúc bắt đầu quỹ đạo (m); mặc định 2,0 "
                             "để vệt có đủ lịch sử")
    parser.add_argument("--box", type=float, default=None,
                        help="chiều dài hộp sau đuôi (m); mặc định suy từ "
                             "cửa sổ, WINDOW_HI_M - 6,8/2")
    args = parser.parse_args()
    lo_m, hi_m = (float(v) for v in args.window.split(","))
    if args.box is not None:
        global BOX_LENGTH_M
        BOX_LENGTH_M = float(args.box)
    table = production_table()
    out: dict[str, dict[str, list[dict]]] = {}
    for speed in SPEEDS_KMH:
        out[str(float(speed))] = {}
        for seed in range(SEEDS):
            frames = measure_speed_window(
                float(speed), seed, table, lo_m, hi_m,
                warm_start=args.warm_start, start_m=args.start_m,
            )
            out[str(float(speed))][f"seed_{seed}"] = frames
            print(f"{speed} km/h seed {seed}: {len(frames)} frame trong cửa sổ",
                  flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print(f"xong -> {out_path}")


if __name__ == "__main__":
    main()

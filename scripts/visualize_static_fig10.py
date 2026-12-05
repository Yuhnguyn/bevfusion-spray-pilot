"""Fig. 10 kiểu paper: point cloud thật vs mô phỏng, static, 100 km/h, ~40 m.

Trái: scan thật từ Crafter_static (ego đỗ). Phải: cùng nền tĩnh + plume generator
(raycast) ở cùng vị trí xe, wfh = 1,0 mm, ego đứng yên.
"""

from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from roadspray_static_clusters import (  # noqa: E402
    AZ_BIN_DEG, H_ABOVE_M, MAX_RANGE_M, MIN_BG_OBS, RANGE_TOL_FRAC,
    RANGE_TOL_M, angular_coords, background_lookup, fit_ground_plane,
    height_above_plane, measurement_meta,
)
from roadspray_static_plume_box import (  # noqa: E402
    OBJECT_HALF_LENGTH_M, car_track, read_lidar, sensor_to_velodyne,
)
from spray.beam_model import load_beam_table  # noqa: E402
from spray.plume import PlumeConfig, inject_plume_stateful  # noqa: E402
from spray.plume_context import PlumeContext  # noqa: E402
from spray.plume_state import PlumeState  # noqa: E402
from spray.raycast import RaycastConfig, raycast_frame  # noqa: E402

OUT = REPO / ".scratch/spray-presentation/fig10-static-100kmh-40m.png"
ZIP = REPO / "data/roadspray/Crafter_static.zip"
XLSX = REPO / "data/roadspray/meta_data_measurement.xlsx"
META = REPO / "data/roadspray/meta_data_dataset.json"
SPEED = 100
WFH = 1.0
TARGET_M = 40.0
MIN_CAR_RANGE_M = 2.0
DT_S = 0.1
CLS = "crafter"
DIMS = {"length": 6.829, "width": 2.419, "height": 2.621}


def pick_bag(archive: zipfile.ZipFile, meta: dict) -> str:
    for name in sorted(n for n in archive.namelist() if n.endswith(".bag")):
        info = meta.get(Path(name).name, {})
        if info.get("speed_kmh") == SPEED and info.get("itr_after_water") == 1 \
                and info.get("object_name", "").lower() == CLS:
            return name
    raise SystemExit("không thấy bag static 100 km/h itr=1")


def residual_mask(cloud: np.ndarray, lut_median, lut_obs, coef) -> np.ndarray:
    height = height_above_plane(cloud, coef)
    az, _ = angular_coords(cloud)
    ranges = np.linalg.norm(cloud[:, :3], axis=1)
    key = cloud[:, 3].astype(np.int64) * 1024 + np.floor(
        (az + 180.0) / AZ_BIN_DEG).astype(np.int64)
    tol = np.maximum(RANGE_TOL_M, RANGE_TOL_FRAC * ranges)
    residual = (ranges <= MAX_RANGE_M) & (
        (lut_obs[key] < MIN_BG_OBS)
        | (np.abs(ranges - lut_median[key]) > tol))
    return residual & (height > H_ABOVE_M)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = measurement_meta(XLSX)
    archive = zipfile.ZipFile(ZIP)
    name = pick_bag(archive, meta)
    info = meta[Path(name).name]
    print("bag", name, info.get("object_name"), info.get("speed_kmh"))
    with tempfile.TemporaryDirectory(prefix="fig10-") as td:
        bag = Path(td) / Path(name).name
        bag.write_bytes(archive.read(name))
        clouds, stamps = read_lidar(str(bag))
        to_v = sensor_to_velodyne(META)
        track = car_track(str(bag), to_v, info.get("speed_kmh"))

    motion = track[-1, 1:3] - track[0, 1:3]
    motion = motion / np.linalg.norm(motion)
    lateral = np.array([-motion[1], motion[0]])
    yaw = float(np.arctan2(motion[1], motion[0]))

    # Track của ibeo chỉ bắt đầu khi xe đã ở ~29,8 m; các frame trước đó vẫn
    # phải có box để generator có lịch sử plume. Ngoại suy lùi theo tốc độ,
    # chỉ dùng khi xe còn cách ego >= 12 m (tránh box nằm sau cảm biến).
    speed_mps = SPEED / 3.6
    first = track[0]
    frames = []
    for i, cloud in enumerate(clouds):
        nearest = int(np.argmin(np.abs(track[:, 0] - stamps[i])))
        if abs(track[nearest, 0] - stamps[i]) <= 0.30:
            centre = track[nearest, 1:4].copy()
        else:
            dt = first[0] - stamps[i]
            centre = first[1:4].copy()
            centre[:2] -= motion * speed_mps * dt
        rng = float(np.hypot(centre[0], centre[1]))
        if rng < MIN_CAR_RANGE_M:
            continue
        frames.append((i, centre, rng))
    # Bag bắt đầu khi xe đã ở ~12 m nên không có frame thật nào gần hơn:
    # dựng thêm quỹ đạo tổng hợp từ MIN_CAR_RANGE_M để cụm có lịch sử từ 2 m.
    first_idx, first_centre, first_rng = frames[0]
    steps_back = int(np.ceil((first_rng - MIN_CAR_RANGE_M) / (speed_mps * DT_S)))
    pre: list[tuple[int, np.ndarray, float]] = []
    for k in range(steps_back, 0, -1):
        centre_pre = first_centre.copy()
        centre_pre[:2] -= motion * speed_mps * (k * DT_S)
        pre.append((-k, centre_pre, float(np.hypot(centre_pre[0],
                                                   centre_pre[1]))))
    frames = pre + frames

    target_i, centre, target_r = min(frames, key=lambda f: abs(f[2] - TARGET_M))
    print(f"target frame {target_i}: car {target_r:.1f} m, {len(frames)} frame")

    lut_median, lut_obs, _ = background_lookup(clouds)
    coef = fit_ground_plane(clouds[len(clouds) // 2], np.random.default_rng(20261204))
    cloud = clouds[target_i]
    residual = residual_mask(cloud, lut_median, lut_obs, coef)
    road_z = float(np.median(cloud[~residual, 2]))

    def ego_xy(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        along = points[:, :2] @ motion
        lat = points[:, :2] @ lateral
        return lat, along

    # box ở frame đích, quy ước box[2] = đáy
    box = np.array([[centre[0], centre[1], centre[2] - DIMS["height"] / 2,
                     DIMS["length"], DIMS["width"], DIMS["height"], yaw]],
                   dtype=np.float64)

    state = PlumeState()
    cfg = PlumeConfig(water_film_mm=WFH, sample_water_film=False)
    clean = cloud[~residual]
    height = height_above_plane(cloud, coef)
    along_all = cloud[:, :2] @ motion
    lat_all = cloud[:, :2] @ lateral
    rear = float(centre[:2] @ motion) - DIMS["length"] / 2.0
    centre_t = float(centre[:2] @ lateral)
    behind_box = (
        (along_all <= rear)
        & (np.abs(lat_all - centre_t) <= DIMS["width"] / 2.0)
        & (height > H_ABOVE_M) & (height <= 1.5)
    )
    spray_real = residual & behind_box
    for j, (idx, c, _r) in enumerate(frames):
        if idx > target_i:
            break
        b = np.array([[c[0], c[1], c[2] - DIMS["height"] / 2,
                       DIMS["length"], DIMS["width"], DIMS["height"], yaw]],
                     dtype=np.float64)
        ctx = PlumeContext(
            scene_token=Path(name).stem, frame_index=j, epoch=0,
            sensor_origin=np.zeros(3), ego_speed_mps=0.0,
            object_speed_mps=SPEED / 3.6, wfh_mm=WFH, road_z_m=road_z,
            object_velocity_ego_mps=np.array([motion[0], motion[1], 0.0]) * (SPEED / 3.6),
        )
        inject_plume_stateful(
            clean.astype(np.float32), b, ctx, state,
            seed=20261204 + j, token=f"fig10/{j}", config=cfg,
            sample_water_film=False, water_film_mm=WFH, vehicle_class=CLS,
        )
    clean5 = clean[:, [0, 1, 2, 4, 3]].astype(np.float32)
    ray = raycast_frame(clean5, state.select_alive(), table=load_beam_table(),
                        road_z_m=road_z, rng=np.random.default_rng(4242),
                        config=RaycastConfig(max_distance_m=50.0))
    sim = ray.detections
    print("sim det", len(sim), "alive", len(state.select_alive()), "warm frames", sum(1 for f in frames if f[0] <= target_i))

    real_lat, real_along = ego_xy(cloud)
    res_lat, res_along = ego_xy(cloud[spray_real])
    sim_lat, sim_along = ego_xy(sim)
    print("sim along p0/25/50/75/100", np.percentile(sim_along, [0, 25, 50, 75, 100]).round(1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 5.6), facecolor="white")
    for ax, title in ((ax1, "(a) Measured point cloud"),
                      (ax2, "(b) Simulated point cloud")):
        ax.set_facecolor("white")
        ax.set_xlim(-12, 12)
        ax.set_ylim(0, 46)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(title, fontsize=12, loc="left", pad=8)
        ax.grid(color="#e6e6e6", linewidth=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    ax1.scatter(real_lat, real_along, s=2.4, c="#5666c8", alpha=0.55,
                linewidths=0)
    ax1.scatter(res_lat, res_along, s=7.0, c="#d9480f", alpha=0.9,
                linewidths=0, label="real spray")
    ax1.legend(loc="upper left", fontsize=7.5, frameon=False)
    car_along = float(centre[:2] @ motion)
    car_lat = float(centre[:2] @ lateral)
    for ax in (ax1, ax2):
        ax.plot([car_lat - DIMS["width"] / 2, car_lat + DIMS["width"] / 2,
                 car_lat + DIMS["width"] / 2, car_lat - DIMS["width"] / 2,
                 car_lat - DIMS["width"] / 2],
                [car_along - DIMS["length"] / 2, car_along - DIMS["length"] / 2,
                 car_along + DIMS["length"] / 2, car_along + DIMS["length"] / 2,
                 car_along - DIMS["length"] / 2],
                color="#f08c00", linewidth=1.1, linestyle="--")

    bg_lat, bg_along = ego_xy(clean)
    ax2.scatter(bg_lat, bg_along, s=2.4, c="#5666c8", alpha=0.45,
                linewidths=0)
    ax2.scatter(sim_lat, sim_along, s=7.0, c="#d9480f", alpha=0.9,
                linewidths=0, label="simulated returns")
    ax2.legend(loc="upper left", fontsize=7.5, frameon=False)

    fig.text(0.5, 0.015,
             f"VW Crafter · {SPEED} km/h · ego stationary · car at ~{target_r:.0f} m · "
             f"wfh {WFH:g} mm · x = lateral, y = forward",
             ha="center", fontsize=8.5, color="#333")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("đã vẽ", OUT)


if __name__ == "__main__":
    main()

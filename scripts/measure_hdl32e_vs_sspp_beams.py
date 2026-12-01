"""Đếm tia trúng của bảng beam SSPP vs bảng HDL-32E của nuScenes.

Mục đích: định lượng vì sao **không** dùng được bảng tia SSPP cho nuScenes.
Cùng một cụm bụi (sau bánh xe), đếm số tia cắt nó dưới mỗi bảng. Số tia trúng
tỉ lệ với ``P_det`` của mô hình paper, nên chênh lệch này là chênh lệch mật độ
plume sinh ra.

Hai cách đếm, in cạnh nhau vì chúng trả lời hai câu khác nhau:

- ``discrete`` — dựng lưới tia thật rồi đếm tia cắt quả cầu. Đây là **thứ
  generator làm**; tôn trọng FOV, nên bảng nào không phủ tới góc đó thì ra 0.
- ``analytic`` — góc khối của quả cầu chia góc khối một ô tia
  (``beams_intersecting_sphere``). Không biết FOV, nên chỉ dùng để thấy
  **mật độ tia** khác nhau bao nhiêu lần ở cùng một chỗ.

Hình học: cảm biến cao 1,84 m, cụm bụi cao 0,5 m trên mặt đường. Góc ngẩng của
cụm vì thế giảm khi cụm tới gần — chính chỗ làm bảng SSPP (sàn −4,06°) mù.

Chạy (laptop, CPU, không cần GPU)::

    CONDA_NO_PLUGINS=true PYTHONPATH= \
        /opt/anaconda3/bin/python scripts/measure_hdl32e_vs_sspp_beams.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spray.beam_model import (  # noqa: E402
    BeamTable,
    beams_intersecting_sphere,
    build_beams,
    load_beam_table,
    load_nuscenes_beam_table,
    omega_tia_sr,
)

SENSOR_HEIGHT_M = 1.84
CLUSTER_HEIGHT_M = 0.5
DISTANCES_M = (5, 7, 10, 15, 20, 25, 30, 40, 50)
RADII_M = (0.3, 0.6)


def sensor_to_cluster(dist_m: float) -> np.ndarray:
    """Véc-tơ từ cảm biến tới tâm cụm, trong khung cảm biến.

    Cụm ở ``+x`` cách ``dist_m``, cao ``CLUSTER_HEIGHT_M`` trên mặt đường; cảm
    biến cao ``SENSOR_HEIGHT_M``. Chỉ lệch theo trục ``z``.
    """
    return np.array([float(dist_m), 0.0, CLUSTER_HEIGHT_M - SENSOR_HEIGHT_M])


def count_discrete(table: BeamTable, center: np.ndarray, radius_m: float) -> int:
    """Số tia của ``table`` cắt quả cầu — đúng cách generator đếm.

    Dựng toàn bộ lưới tia, tính khoảng cách vuông góc từ tâm tới từng tia, đếm
    số tia có khoảng cách ``<= radius``. FOV được tôn trọng: tia không tồn tại
    thì không đếm.
    """
    elevation_deg, azimuth_deg = build_beams(table)
    elevation = np.radians(elevation_deg)
    azimuth = np.radians(azimuth_deg)
    directions = np.stack(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ],
        axis=-1,
    )
    # Khoảng cách vuông góc từ tâm tới tia đi qua gốc: |c|² − (c·v)².
    projection = directions @ center
    perpendicular_sq = float(center @ center) - projection * projection
    return int((perpendicular_sq <= radius_m * radius_m).sum())


def count_analytic(table: BeamTable, center: np.ndarray, radius_m: float) -> float:
    """Góc khối quả cầu / góc khối một ô tia. Không biết FOV."""
    return beams_intersecting_sphere(
        radius_m=radius_m,
        distance_m=float(np.linalg.norm(center)),
        omega_sr=omega_tia_sr(table),
    )


def elevation_of(center: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(center[2], np.hypot(center[0], center[1]))))


def main() -> int:
    sspp = load_beam_table()
    nuscenes = load_nuscenes_beam_table()

    def table_line(name: str, table: BeamTable) -> str:
        rings = len(table.elevation_deg)
        columns = int(round(360.0 / table.azimuth_step_deg))
        return (
            f"  {name:22s} {rings:3d} ring × {columns:5d} tia = "
            f"{rings * columns:6d} tia   omega {omega_tia_sr(table):.4e} sr"
        )

    print("Bảng tia")
    print(table_line("SSPP / RoadSpray", sspp))
    print(table_line("nuScenes HDL-32E", nuscenes))
    print(
        f"  ratio omega sspp/nuscenes = "
        f"{omega_tia_sr(sspp) / omega_tia_sr(nuscenes):.2f}× "
        f"(1 ô tia SSPP nhỏ hơn ⇒ dày hơn)"
    )
    print()

    for radius_m in RADII_M:
        print(f"Bán kính cụm {radius_m:.1f} m")
        header = (
            f"{'dist':>5s} {'goc':>8s} "
            f"{'sspp_dis':>9s} {'nusc_dis':>9s} {'ratio_dis':>10s} "
            f"{'sspp_ana':>9s} {'nusc_ana':>9s} {'ratio_ana':>10s}"
        )
        print(header)
        print("-" * len(header))
        zero_rows = 0
        ratios = []
        for dist_m in DISTANCES_M:
            center = sensor_to_cluster(dist_m)
            elevation = elevation_of(center)
            sspp_discrete = count_discrete(sspp, center, radius_m)
            nusc_discrete = count_discrete(nuscenes, center, radius_m)
            sspp_analytic = count_analytic(sspp, center, radius_m)
            nusc_analytic = count_analytic(nuscenes, center, radius_m)
            ratio_discrete = (
                "inf" if nusc_discrete == 0
                else f"{sspp_discrete / nusc_discrete:.2f}"
            )
            ratio_analytic = sspp_analytic / nusc_analytic
            ratios.append(ratio_analytic)
            if sspp_discrete == 0 and nusc_discrete > 0:
                zero_rows += 1
            print(
                f"{dist_m:5d} {elevation:7.2f}° "
                f"{sspp_discrete:9d} {nusc_discrete:9d} {ratio_discrete:>10s} "
                f"{sspp_analytic:9.1f} {nusc_analytic:9.1f} {ratio_analytic:10.2f}"
            )
        print()
        print(
            f"  ratio_ana hằng số {np.mean(ratios):.2f}× — 1 ô tia SSPP dày hơn "
            f"{np.mean(ratios):.1f} lần nên tại cùng một chỗ nó cho nhiều tia hơn."
        )
        print(
            f"  sspp_dis = 0 tại {zero_rows}/{len(DISTANCES_M)} khoảng cách: "
            "cụm nằm dưới sàn FOV −4,06° ⇒ bảng SSPP mù hoàn toàn."
        )
        print()

    print("Kết luận")
    print(
        "  • Bảng SSPP dày hơn ~6,5× theo góc khối, nhưng chỉ phủ −4,06…+5,60°."
    )
    print(
        "  • Bụi gần (≤10 m, góc ≤ −7,6°) rơi **dưới** sàn đó ⇒ bảng SSPP cho 0 tia,"
        " HDL-32E vẫn thấy."
    )
    print(
        "  • Bụi xa (15–30 m) thì ngược lại: bảng SSPP dày hơn ~6× vì dồn tia vào dải hẹp."
    )
    print(
        "  • ⇒ Không dùng bảng SSPP để dựng plume cho nuScenes. Bảng SSPP giữ nguyên"
        " cho SSPP."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

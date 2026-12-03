"""``inject_plume_stateful`` phải chạy đúng số chu kỳ 0,1 s, không phụ thuộc ``dt``."""

import numpy as np
import pytest

from spray.plume import (
    PlumeConfig,
    inject_plume_stateful,
    visible_cluster_count_for_speed,
)
from spray.plume_context import PlumeContext
from spray.plume import steady_state_alive_factor
from spray.plume_state import (
    PlumeState,
    PlumeStateConfig,
    cluster_spawn_rate_for_speed_abs,
)

BOX = np.array([[20.0, 0.0, 0.0, 4.25, 2.02, 1.50, 0.0, 0.0, 0.0]], dtype=np.float32)


def _context(speed_kmh, frame_index):
    return PlumeContext(
        scene_token="scene-substeps",
        frame_index=frame_index,
        epoch=0,
        sensor_origin=np.zeros(3, dtype=np.float64),
        # ego đứng yên: cô lập hiệu ứng ``dt`` khỏi hiệu ứng cụm bị đẩy quá 50 m.
        ego_speed_mps=0.0,
        object_speed_mps=speed_kmh / 3.6,
        wfh_mm=1.0,
        road_z_m=-0.36,
    )


def _state():
    # Tắt lọc range: ở 100 km/h cụm bay tới ~47 m sau 8 s, chạm trần 50 m
    # và bị ``select_alive`` loại — đó là hành vi khác, không phải lỗi ``dt``.
    return PlumeState(PlumeStateConfig(min_range_m=0.0, max_range_m=float("inf")))


def _steady_alive(speed_kmh, dt, substeps, frames, seed=0):
    state = _state()
    clean = np.zeros((10, 5), dtype=np.float32)
    seen = []
    for index in range(frames):
        inject_plume_stateful(
            clean,
            BOX,
            _context(speed_kmh, index),
            state,
            # ``_rng(seed, token)`` dựng lại RNG từ ``(seed, token)`` MỖI call, nên
            # seed cố định ⇒ mọi frame dùng CHUNG một chuỗi ngẫu nhiên; ``prune``
            # khi đó luôn giết đúng cụm ở cùng vị trí danh sách, làm số cụm sụp
            # xuống ~2 ở 60 km/h. Cộng ``index`` để mỗi frame có chuỗi riêng —
            # đúng như production (``seed_for`` đổi theo frame).
            seed=seed + index,
            config=PlumeConfig(),
            dt=dt,
            substeps=substeps,
            vehicle_class="golf",
            # ``target`` = ``visible_cluster_count_for_speed`` tính tại wfh = 1,0 mm
            # (default ``water_film_height_m``). Để phép so là cùng điều kiện, dùng
            # đúng ``wfh_mm = 1,0`` của ``_context`` thay vì lấy mẫu theo scene
            # (scene này lấy mẫu 0,77 mm ⇒ T ngắn hơn ⇒ thiếu cụm, nhất là 100 km/h).
            sample_water_film=False,
        )
        seen.append(len(state.select_alive()))
    return float(np.mean(seen[-5:]))


@pytest.mark.parametrize("speed_kmh", [60.0, 100.0, 130.0])
def test_substeps_recover_the_paper_cycle(speed_kmh):
    """``dt=0.1, substeps=5`` phải khớp ``dt=0.1, substeps=1`` — cùng tổng thời gian."""
    # Ngân sách trail ĐẦY ĐỦ (ADR-0008): state.all_alive() đếm toàn trail =
    # rate × K_full, lớn hơn bảng hộp 20 m ở ≥100 km/h (trail v·T > 20 m).
    target = (
        cluster_spawn_rate_for_speed_abs(speed_kmh, "golf")
        * steady_state_alive_factor(speed_kmh)
    )
    assert target > 0
    # 16 frame × 0,5 s = 80 frame × 0,1 s = 8 s
    reference = _steady_alive(speed_kmh, 0.1, 1, frames=80)
    long_frame = _steady_alive(speed_kmh, 0.1, 5, frames=16)
    assert reference == pytest.approx(target, rel=0.35)
    assert long_frame == pytest.approx(reference, rel=0.20)


def test_single_step_long_frame_thins_out():
    """Chứng minh lỗi cũ: ``dt=0,5`` một bước làm cụm THƯA đi, không dày lên.

    Đo thật (ego đứng yên, 8 s): 100 km/h cho 12,8 cụm thay vì 19,0 ⇒ 0,67×.
    Dùng ngưỡng rộng ``< 0,85 ×`` để test không giòn; điều cần khẳng định là
    **thưa hơn**, không phải một tỉ lệ chính xác.
    """
    reference = _steady_alive(100.0, 0.1, 1, frames=80)
    broken = _steady_alive(100.0, 0.5, 1, frames=16)
    assert broken < 0.85 * reference

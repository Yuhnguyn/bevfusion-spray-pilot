"""Hiệu chỉnh đúng thước: rate = cpf (hộp 20 m) / K_box (cùng hộp 20 m).

Bối cảnh (ADR-0008): bảng `_CLUSTER_VISIBLE_BY_SPEED` là **tồn kho trong hộp
20 m** sau đuôi xe; `cluster_rate_for_speed` đang chia cho `K_full`
(`1/(1−exp(−Δt/T))` — tích luỹ trên TOÀN bộ tuổi thọ/trail v·T). Tử số hộp
20 m ÷ mẫu số full-trail ⇒ rate thiếu 0,50× @100 và 0,29× @130 km/h.

Quy tắc: **tử số và mẫu số cùng một hộp** — `K_box = Σ_{k=0}^{n} exp(−k·Δt/T)`
với `n = min(4T/Δt, ⌊20/d_step⌋)`:
- @≥100 km/h (trail > hộp): hộp giữ cụm theo QUÁ CẢNH ⇒ K_box < K_full;
- @50 km/h (trail 2,8 m < hộp): hộp không đầy, giới hạn là TUỔI THỌ ⇒
  K_box = K_full tự động (công thức hình học thuần của paper sẽ sai 5,7×).
"""

from __future__ import annotations

import numpy as np
import pytest

from spray.plume import (
    box_steady_state_factor,
    cluster_rate_for_speed,
    cluster_visible_target_for_speed,
    steady_state_alive_factor,
)

DT = 0.1


def test_box_factor_equals_full_factor_when_trail_fits_in_box():
    # @50 km/h: v·T = 2,8 m < 20 m ⇒ hộp không đầy, K_box ≈ K_full (2,5415).
    # Chênh 0,055 % là do tổng hữu hạn cắt đuôi sau ⌊20/1,39⌋ = 14 scan.
    assert box_steady_state_factor(50.0) == pytest.approx(
        steady_state_alive_factor(50.0), rel=1e-3
    )


def test_box_factor_transit_limited_at_high_speed():
    # @100: T = 1,2 s; d_step = 2,778 m; n = ⌊20/2,778⌋ = 7
    # K_box = (1 − exp(−8·Δt/T)) / (1 − exp(−Δt/T)) = 6,086
    assert box_steady_state_factor(100.0) == pytest.approx(6.086, rel=1e-3)
    # @130: T = 1,8 s; d_step = 3,611 m; n = 5 ⇒ K_box = 5,249
    assert box_steady_state_factor(130.0) == pytest.approx(5.249, rel=1e-3)


def test_rate_uses_the_box_factor():
    # rate mới = cpf / K_box: 3,557 @50 (không đổi) · 5,893 @100 · 6,302 @130
    assert cluster_rate_for_speed(50.0) == pytest.approx(9.04 / 2.5415, rel=1e-3)
    assert cluster_rate_for_speed(100.0) == pytest.approx(5.893, rel=1e-3)
    assert cluster_rate_for_speed(130.0) == pytest.approx(6.302, rel=1e-3)


def test_rate_times_box_factor_recovers_the_table():
    """Phép đổi phải đóng: rate × K_box trả lại đúng bảng tồn kho hộp 20 m."""
    for v in (50.0, 60.0, 80.0, 100.0, 120.0, 130.0):
        recovered = cluster_rate_for_speed(v) * box_steady_state_factor(v)
        assert recovered == pytest.approx(
            cluster_visible_target_for_speed(v), rel=1e-6
        )


def test_visible_count_still_reports_the_table():
    """`cluster_count_for_speed` là số cụm trong hộp — không đổi sau sửa."""
    from spray.plume import cluster_count_for_speed

    assert cluster_count_for_speed(50.0) == 9
    assert cluster_count_for_speed(80.0) == 25
    assert cluster_count_for_speed(100.0) == 36
    assert cluster_count_for_speed(39.0) == 0


def test_alive_total_exceeds_box_stock_at_high_speed():
    """Hệ quả vật lý: alive TỔNG = rate × K_full > tồn kho hộp @≥100 km/h.

    Trail thật @100 = 33 m > hộp 20 m ⇒ tổng cụm sống (~72) phải lớn hơn tồn
    kho hộp (35,86) — generator giờ mô phỏng đúng plume dài, không nhồi cả
    trail vào hộp.
    """
    for v in (100.0, 130.0):
        alive_total = cluster_rate_for_speed(v) * steady_state_alive_factor(v)
        assert alive_total > cluster_visible_target_for_speed(v)

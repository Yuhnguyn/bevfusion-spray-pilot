"""Calibrate the plume output against RoadSpray ``*_static`` (ADR-0006 D2).

Bảng SSPP ``cal`` cũ đã bị thay: ``cal`` chứa 6/12 scene test (V2). Nguồn mới
không leak vì RoadSpray static không nằm trong tập đánh giá; dải bất định
±30-40 % ghi trong docs/measurements/roadspray-static-clusters-by-speed.md.
"""

import numpy as np
import pytest

from spray import plume
from spray.plume import (
    PlumeConfig,
    cluster_count_for_speed,
    cluster_rate_for_speed,
    visible_cluster_count_for_speed,
)

# ADR-0009: 50/60 lấy từ paper Fig. 4 (rate sinh mỗi scan 0 / 3,0);
# 70–110 đo tại dải 26–30 m; 120/130 là [MÔ HÌNH].
CAL_CLUSTERS_PER_FRAME = {
    "crafter": {
        50: 0.0,
        60: 12.90,
        70: 38.12,
        80: 42.88,
        90: 45.34,
        100: 46.62,
        110: 47.27,
        120: 47.61,
        130: 47.79,
    },
    "golf": {
        50: 4.73,
        60: 8.79,
        70: 13.19,
        80: 17.80,
        90: 20.88,
        100: 22.56,
        110: 21.95,
        120: 25.75,
        130: 25.18,
    },
}


def test_visible_cluster_count_matches_the_cal_table_for_both_classes():
    for vehicle_class, rows in CAL_CLUSTERS_PER_FRAME.items():
        for speed_kmh, expected in rows.items():
            got = visible_cluster_count_for_speed(
                float(speed_kmh), vehicle_class=vehicle_class
            )
            assert abs(got - expected) <= 0.20 * expected, (
                vehicle_class,
                speed_kmh,
                got,
                expected,
            )


def test_default_class_is_crafter_and_golf_is_not_derived_from_it():
    for speed_kmh, expected in CAL_CLUSTERS_PER_FRAME["crafter"].items():
        assert (
            cluster_count_for_speed(float(speed_kmh))
            == visible_cluster_count_for_speed(
                float(speed_kmh), vehicle_class="crafter"
            )
        )
    assert cluster_count_for_speed(100.0, vehicle_class="golf") == 23
    assert cluster_count_for_speed(100.0, vehicle_class="crafter") == 47  # Δ=1,0, itr=1


def test_unknown_vehicle_class_is_rejected():
    with pytest.raises(ValueError):
        visible_cluster_count_for_speed(100.0, vehicle_class="sedan")


def test_rate_does_not_contain_water_film_height():
    dry = cluster_rate_for_speed(100.0, PlumeConfig(water_film_height_m=0.001))
    wetter = cluster_rate_for_speed(100.0, PlumeConfig(water_film_height_m=0.0012))

    assert dry == pytest.approx(wetter)


def test_rate_is_closed_at_the_one_millimetre_reference():
    # Ticket 29e-c: WFH_REF_MM = 1.0. `rate` is the reference visible count
    # divided by the BOX steady-state factor at 1 mm (ADR-0008: tử số hộp 20 m
    # ⇒ mẫu số cũng hộp 20 m), so at wfh = 1 mm it reproduces the table exactly.
    assert plume.WFH_REF_MM == 1.0
    for speed_kmh, expected in CAL_CLUSTERS_PER_FRAME["crafter"].items():
        rate = cluster_rate_for_speed(float(speed_kmh))
        config = PlumeConfig(water_film_height_m=1.0 / 1000.0)
        visible = rate * plume.box_steady_state_factor(float(speed_kmh), config)
        assert visible == pytest.approx(expected, rel=0.05)


def test_no_clusters_below_the_first_cal_row():
    assert cluster_count_for_speed(49.9) == 0
    assert cluster_count_for_speed(50.0) == 0  # [PAPER] Fig. 4: rate 0

"""Test đo gen ở cửa sổ 45–55 m — hộp neo theo car_x, đúng toán tử static."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.measure_gen_50m as measure_gen_50m
from scripts.measure_gen_50m import (
    VEHICLE_BOX_LENGTH_M,
    WINDOW_HI_M,
    WINDOW_LO_M,
    box_metrics_at,
)


def test_window_constants():
    assert (WINDOW_LO_M, WINDOW_HI_M) == (45.0, 55.0)


def test_default_box_covers_ego_to_tail():
    # hộp mặc định = từ mặt đuôi ở mép xa của cửa sổ về tới ego
    assert measure_gen_50m.BOX_LENGTH_M == (
        WINDOW_HI_M - VEHICLE_BOX_LENGTH_M / 2.0
    )


def test_box_anchored_at_car_x():
    # cụm 5 điểm đặt depth 4,5 m (giữa lát) SAU mặt đuôi của xe @car_x = 50
    rear = 50.0 - 3.4
    r = rear - 4.5  # tọa độ x của cụm
    pts = np.array([[r + d, 0.0, -1.6 + 0.8, 0, 0] for d in (0.0, 0.1, 0.2, 0.3, 0.4)], dtype=np.float64)
    out = box_metrics_at(pts, 50.0)
    assert out["n_behind"] == 5
    assert out["cpf"]["1.0"] == 1


def test_box_excludes_other_depth(monkeypatch):
    # điểm ở depth 25 m (ngoài hộp 20 m) và depth -2 m (trước mặt đuôi) bị loại
    monkeypatch.setattr(measure_gen_50m, "BOX_LENGTH_M", 20.0)
    rear = 50.0 - 3.4
    pts = np.array([
        [rear - 25.0, 0.0, -0.8, 0, 0],
        [rear + 2.0, 0.0, -0.8, 0, 0],
    ], dtype=np.float64)
    out = box_metrics_at(pts, 50.0)
    assert out["n_behind"] == 0 and out["cpf"]["1.0"] == 0


def test_box_excludes_height_and_width():
    rear = 50.0 - 3.4
    r = rear - 5.0
    pts = np.array([
        [r, 0.0, -1.6 + 0.10, 0, 0],   # dưới H_ABOVE 0,15
        [r, 0.0, -1.6 + 1.60, 0, 0],   # trên đỉnh hộp 1,5
        [r, 1.8, -1.6 + 0.80, 0, 0],   # ngang > 1,7
    ], dtype=np.float64)
    out = box_metrics_at(pts, 50.0)
    assert out["n_behind"] == 0


def test_thicker_slice_merges_chain():
    """Lát dày gộp chuỗi dọc tia: 8 điểm trải depth 0–8 m — Δ=6,0 gộp ít nhất 2 cụm.

    DBSCAN không có chiều cự ly nên trong MỘT lát dày, các đám cách nhau dọc
    tia bị nối thành chuỗi; lát mỏng tách rời. Đây là lý do Δ=1,0 là cột chuẩn
    (ADR-0006 D2) và Δ=d_step là cột đối chiếu sinh.
    """
    rear = 50.0 - 3.4
    # 2 đám, mỗi đám 4 điểm, cách nhau 3 m dọc depth — CÙNG lát Δ=6,0
    rows = []
    for base_depth in (2.5, 5.5):
        r = rear - base_depth
        rows += [[r + d, 0.0, -1.6 + 0.8, 0, 0] for d in (0.0, 0.1, 0.2, 0.3)]
    pts = np.array(rows, dtype=np.float64)
    out = box_metrics_at(pts, 50.0, slice_widths=(1.0, 6.0))
    assert out["n_behind"] == 8
    assert out["cpf"]["1.0"] == 2          # lát mỏng: 2 cụm rời
    assert out["cpf"]["6.0"] == 1          # lát dày: chain dọc tia gộp thành 1

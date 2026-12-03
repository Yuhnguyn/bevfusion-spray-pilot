"""Test aggregate vế thật/sinh cho chart gen-vs-thật @50 m."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.plot_gen_vs_real_50m import aggregate_gen, aggregate_real


def _rec(bag, speed, n_behind, n_clusters, car_range=50.0, itr=1):
    return {"bag": bag, "speed_kmh": speed, "car_range": car_range,
            "itr_after_water": itr,
            "n_behind": n_behind,
            "rear_by_width": {"1.0": [{"n": 1}] * n_clusters}}


def test_aggregate_real_filters_window_and_bags():
    recs = [
        _rec("a", 50.0, 100, 3),            # trong cửa sổ, bag receding
        _rec("a", 50.0, 60, 2),             # bag a, frame 2
        _rec("a", 50.0, 10, 1, itr=3),      # itr=3 -> bị lọc (mặc định itr=1)
        _rec("b", 50.0, 10, 1),             # bag b KHÔNG receding -> bị loại
        _rec("a", 50.0, 100, 3, car_range=56.0),  # ngoài cửa sổ -> bị loại
    ]
    out = aggregate_real(recs, {"a"})
    assert 50.0 in out
    assert out[50.0]["n_frames"] == 2 and out[50.0]["n_bags"] == 1
    assert out[50.0]["det"] == 80.0 and out[50.0]["cpf"] == 2.5


def test_aggregate_real_nan_when_empty():
    out = aggregate_real([_rec("a", 130.0, 5, 1, itr=1)], set())  # không bag receding
    assert out == {}


def test_aggregate_real_itr_filter():
    # chỉ giữ itr chỉ định; None = không lọc (gộp mọi mức nước)
    recs = [_rec("a", 50.0, 10, 1, itr=1), _rec("a", 50.0, 10, 1, itr=5)]
    only1 = aggregate_real(recs, {"a"}, itr=1)
    assert only1[50.0]["n_frames"] == 1
    pooled = aggregate_real(recs, {"a"}, itr=None)
    assert pooled[50.0]["n_frames"] == 2


def test_aggregate_real_drops_inactive_frames():
    # frame hết spray (n_behind = 0) bị bỏ: kéo cpf thật xuống ⇒ thiên lợi
    # cho generator (ADR: "tử số và mẫu số cùng điều kiện")
    recs = [_rec("a", 50.0, 10, 2), _rec("a", 50.0, 0, 0)]
    active_only = aggregate_real(recs, {"a"})
    assert active_only[50.0]["n_frames"] == 1
    assert active_only[50.0]["cpf"] == 2.0
    keep_all = aggregate_real(recs, {"a"}, min_active=0)
    assert keep_all[50.0]["n_frames"] == 2
    assert keep_all[50.0]["cpf"] == 1.0


def test_aggregate_gen_ci_over_seeds():
    gen = {"80.0": {f"seed_{k}": [{"cpf_1.0": 5.0 + k, "n_behind": 100.0 + k}]
                    for k in range(8)}}
    out = aggregate_gen(gen)
    assert out[80.0]["cpf"] == 8.5  # mean của 5..12
    lo, hi = out[80.0]["cpf_ci"]
    assert lo <= 8.5 <= hi


def test_aggregate_gen_dstep_column():
    gen = {"80.0": {f"seed_{k}": [{"cpf_1.0": 10.0, "cpf_dstep": 5.0 + k,
                                   "n_behind": 100.0}]
                    for k in range(8)}}
    out = aggregate_gen(gen, cpf_key="cpf_dstep")
    assert out[80.0]["cpf"] == 8.5


def test_aggregate_gen_skips_empty_speed():
    out = aggregate_gen({"50.0": {"seed_0": []}})
    assert out == {}

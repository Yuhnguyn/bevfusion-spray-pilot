"""`scripts/patch_dbinfos.py` — sinh `dbinfos` + `gt_database` mà không cần vendor.

Vì sao có script này: `create_data.py nuscenes` của pin `da93b27` **không chạy
được end-to-end**. `create_gt_database.py:274` đọc `example["sample_idx"]`, nhưng
`NuScenesDataset.get_data_info` (`nuscenes_dataset.py:209-260`) không trả field
đó — chỉ `Custom3DDataset` (`custom_3d.py:111`) mới có. Hai file cùng một commit
mâu thuẫn nhau.

Vì sao **không** patch vendor: `mit/bevfusion/` là pin cố định (ADR 0001).
`bootstrap.clone_pin()` git-clone lại trên Kaggle, nên mọi sửa trong đó sẽ biến
mất và pin không còn là pin.

**Ràng buộc số học — script này phải giống vendor TỪNG BIT, kể cả khi vendor
sai.** Lý do: `num_points_in_gt` được `DataBaseSampler` dùng để lọc box khi
sample. Nếu ta "sửa cho đúng" thì phân bố box được sample khác bản MIT công bố,
và A/B không còn so sánh được với checkpoint `lidar-only-det.pth` (train bằng
đúng code MIT). Hai chỗ dễ "sửa cho đúng" nhất được khoá bằng test riêng:
`test_points_in_rbbox_uses_box_bottom_not_center` và
`test_gt_points_are_centered_on_the_box`.
"""

import pathlib
import pickle
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.patch_dbinfos import (  # noqa: E402
    boxes_to_corners_3d,
    load_infos,
    points_in_rbbox,
    write_gt_database,
)

#: Bảng góc tính tay cho box `w=2, l=4, h=1.5, yaw=0`, tâm ở gốc, `origin=(0.5, 0.5, 0)`.
#: Đây là kết quả của `corners_norm[[0,1,3,2,4,5,7,6]]` trên
#: `unravel_index(arange(8), [2,2,2])` — thứ tự của vendor, KHÔNG tự đặt.
EXPECTED_CORNERS = np.array(
    [
        [-1.0, -2.0, 0.0],
        [-1.0, -2.0, 1.5],
        [-1.0, 2.0, 1.5],
        [-1.0, 2.0, 0.0],
        [1.0, -2.0, 0.0],
        [1.0, -2.0, 1.5],
        [1.0, 2.0, 1.5],
        [1.0, 2.0, 0.0],
    ],
    dtype=np.float32,
)


def _box(w=2.0, l=4.0, h=1.5, yaw=0.0, center=(0.0, 0.0, 0.0)):
    """Box `[x, y, z, w, l, h, yaw]` — format của infos nuScenes."""
    return np.array(
        [[center[0], center[1], center[2], w, l, h, yaw]], dtype=np.float32
    )


def _lidar_file(path, points, extra_cols=2):
    """Ghi `.bin` raw float32 đúng cách vendor: `tofile`, KHÔNG `np.save`."""
    raw = np.hstack(
        [points[:, :3], np.ones((len(points), extra_cols), dtype=np.float32)]
    ).astype(np.float32)
    path.write_bytes(raw.tobytes())
    return raw


# --- 1 -------------------------------------------------------------------
def test_boxes_to_corners_matches_vendor_order():
    """Thứ tự góc phải đúng bảng của vendor, không chỉ đúng `shape`.

    Sai thứ tự thì mặt phẳng box bị đảo, `points_in_rbbox` trả mask sai, và
    `bev_iou` giữa box gốc với box lấy từ dbinfos lệch — `ObjectPaste` không báo
    gì, chỉ làm arm B dở hơn mà không biết tại sao.
    """
    corners = boxes_to_corners_3d(_box())

    assert corners.shape == (1, 8, 3)
    np.testing.assert_allclose(corners[0], EXPECTED_CORNERS, atol=1e-6)


# --- 2 -------------------------------------------------------------------
def test_points_in_rbbox_selects_only_inside():
    # Box w=2, l=4 ⇒ x ∈ [-1, 1], y ∈ [-2, 2]
    points = np.array(
        [[0.0, 0.0, 0.5], [0.9, 0.0, 0.5], [1.1, 0.0, 0.5], [0.0, 0.9, 0.5]],
        dtype=np.float32,
    )

    mask = points_in_rbbox(points, _box())

    assert mask.shape == (4, 1)
    assert mask.dtype == np.bool_
    assert mask[:, 0].tolist() == [True, True, False, True]


# --- 3 -------------------------------------------------------------------
def test_points_in_rbbox_respects_yaw():
    """Box xoay 90°: trục trước (w=2) thành trục y, trục ngang (l=4) thành x."""
    box = _box(yaw=np.pi / 2)
    # w=2 ⇒ bán kính 1 theo y; l=4 ⇒ bán kính 2 theo x
    points = np.array(
        [
            [0.0, 0.9, 0.5],  # trong theo y (< 1)
            [0.0, 1.1, 0.5],  # ngoài theo y (> 1)
            [1.9, 0.0, 0.5],  # trong theo x (< 2)
            [2.1, 0.0, 0.5],  # ngoài theo x (> 2)
        ],
        dtype=np.float32,
    )

    mask = points_in_rbbox(points, box)[:, 0].tolist()

    assert mask == [True, False, True, False]


# --- 4 -------------------------------------------------------------------
def test_points_in_rbbox_uses_box_bottom_not_center():
    """`origin=(0.5, 0.5, 0)` ⇒ z là ĐÁY box, không phải tâm.

    Vendor gọi `points_in_rbbox(points, gt_boxes_3d)` với mặc định
    (`box_np_ops.py:430`). Với `origin` z = 0, `corners_nd` cho z ∈ {0, h} rồi
    cộng `z_center`, nên box chiếm **`z ∈ [z_center, z_center + h]`**. Với
    `z=0, h=1.5` ⇒ `[0, 1.5]`.

    Điểm phân biệt hai cách hiểu là `z = h/2 + 0.1 = 0.85`:
    - hiểu z là **tâm** ⇒ box `[-0.75, 0.75]` ⇒ 0.85 **ngoài**
    - hiểu z là **đáy** ⇒ box `[0, 1.5]` ⇒ 0.85 **trong**  ← vendor làm vậy

    Đây là chỗ dễ "sửa cho đúng" nhất, và **phải giữ nguyên**: `num_points_in_gt`
    khoá phân bố box mà `DataBaseSampler` sample, và checkpoint
    `lidar-only-det.pth` train bằng đúng code MIT.

    Số liệu dưới đây đối chiếu trực tiếp với vendor thật (`box_np_ops.points_in_rbbox`
    chạy bằng numba 0.59.0 trên pin `da93b27`), không suy luận:

        VENDOR [0, 0, 0, 0, 1, 1, 0, 0]
                    z0  x1.9 x2.1 y0.9 z0.7 z0.8 z1.6 z-0.1

    Lưu ý: `z=0.8` là **TRONG** — brief ticket 13 viết "0.8 phải NGOÀI" là nhầm
    (lập luận `h/2 = 0.75` chỉ đúng nếu z là tâm, tức phủ định chính kết luận
    "z là đáy"). Điểm ngoài theo trục z là `z > 1.5` hoặc `z < 0`.
    """
    points = np.array(
        [[0.0, 0.0, 0.7], [0.0, 0.0, 0.8], [0.0, 0.0, 1.6], [0.0, 0.0, -0.1]],
        dtype=np.float32,
    )

    mask = points_in_rbbox(points, _box(h=1.5))[:, 0].tolist()

    assert mask == [True, True, False, False]


# --- 5 -------------------------------------------------------------------
def test_write_gt_database_creates_bin_per_box(tmp_path):
    infos, _raw = _two_box_info(tmp_path)

    summary = write_gt_database(infos, tmp_path, tmp_path / "out", "nuscenes")

    files = sorted(p.name for p in (tmp_path / "out" / "nuscenes_gt_database").iterdir())
    assert len(files) == 2
    assert all(name.endswith(".bin") for name in files), files
    assert summary["files"] == 2


# --- 6 -------------------------------------------------------------------
def test_bin_file_is_raw_float32_readable_by_fromfile(tmp_path):
    """`np.fromfile` phải đọc ra đúng `số điểm × số cột`.

    Nếu ai đó đổi sang `np.save`, file có header 128 byte và `np.fromfile` đọc ra
    rác — `DataBaseSampler` không báo lỗi, chỉ paste điểm sai.
    """
    infos, raw = _two_box_info(tmp_path)

    write_gt_database(infos, tmp_path, tmp_path / "out", "nuscenes")
    name = sorted(p.name for p in (tmp_path / "out" / "nuscenes_gt_database").iterdir())[0]
    saved = np.fromfile(tmp_path / "out" / "nuscenes_gt_database" / name, dtype=np.float32)

    assert saved.size % raw.shape[1] == 0
    assert saved.reshape(-1, raw.shape[1]).shape[1] == raw.shape[1]
    assert saved.size > 0


# --- 7 -------------------------------------------------------------------
def test_gt_points_are_centered_on_the_box(tmp_path):
    """`gt_points[:, :3] -= gt_boxes_3d[i, :3]` — TRỪ TÂM BOX.

    Vendor làm vậy để `ObjectPaste` cộng tâm mới vào lúc paste. Quên bước trừ
    thì box dán ra chỗ khác hoàn toàn, và arm B "tệ hơn" vì lý do kỹ thuật chứ
    không phải vì plume.
    """
    box = _box(center=(10.0, 5.0, 0.0))
    points = np.array(
        [[10.0, 5.0, 0.5], [10.5, 5.0, 0.5], [9.5, 5.0, 0.5]], dtype=np.float32
    )
    info = {"token": "tok1", "lidar_path": "a.bin", "gt_boxes": box,
            "gt_names": np.array(["car"])}
    raw = _lidar_file(tmp_path / "a.bin", points)

    write_gt_database([info], tmp_path, tmp_path / "out", "nuscenes")
    pkl = pickle.load((tmp_path / "out" / "nuscenes_dbinfos_train.pkl").open("rb"))
    rel = pkl["car"][0]["path"]
    # Số cột phải là số cột THẬT trong file (5: x, y, z, intensity, ring),
    # không phải 3 — reshape(-1, 3) trên dữ liệu 5 cột sẽ đọc lệch.
    saved = np.fromfile(tmp_path / "out" / rel, dtype=np.float32).reshape(-1, raw.shape[1])

    # Cả 3 điểm nằm trong box (x ∈ [-1, 1] sau khi trừ tâm 10, y = 0)
    assert saved.shape[0] == 3
    # Trung bình toạ độ phải gần 0 (đã trừ tâm 10, 5)
    np.testing.assert_allclose(saved[:, :2].mean(axis=0), [0.0, 0.0], atol=1e-5)
    # Và tuyệt đối không còn dính toạ độ tuyệt đối
    assert saved[:, 0].max() < 1.0


# --- 8 -------------------------------------------------------------------
def test_write_gt_database_records_num_points(tmp_path):
    infos, _raw = _two_box_info(tmp_path)

    write_gt_database(infos, tmp_path, tmp_path / "out", "nuscenes")
    pkl = pickle.load((tmp_path / "out" / "nuscenes_dbinfos_train.pkl").open("rb"))
    counts = {row["gt_idx"]: row["num_points_in_gt"] for row in pkl["car"]}

    for gt_idx, count in counts.items():
        rel = next(r["path"] for r in pkl["car"] if r["gt_idx"] == gt_idx)
        saved = np.fromfile(tmp_path / "out" / rel, dtype=np.float32)
        assert saved.size // 3 >= count  # ít nhất đủ cột
        assert count > 0, "box phải có ít nhất một điểm"


# --- 9 -------------------------------------------------------------------
def test_dbinfos_grouped_by_class_name(tmp_path):
    points = np.array(
        [[0.0, 0.0, 0.5], [5.0, 0.0, 0.5], [5.4, 0.0, 0.5]], dtype=np.float32
    )
    boxes = np.vstack([_box(center=(0.0, 0.0, 0.0)), _box(center=(5.0, 0.0, 0.0))])
    info = {"token": "tok2", "lidar_path": "b.bin", "gt_boxes": boxes,
            "gt_names": np.array(["car", "truck"])}
    _lidar_file(tmp_path / "b.bin", points)

    write_gt_database([info], tmp_path, tmp_path / "out", "nuscenes")
    pkl = pickle.load((tmp_path / "out" / "nuscenes_dbinfos_train.pkl").open("rb"))

    assert sorted(pkl) == ["car", "truck"]
    assert pkl["car"][0]["name"] == "car"
    assert pkl["truck"][0]["name"] == "truck"


# --- 10 ------------------------------------------------------------------
def test_path_is_relative_to_out_dir(tmp_path):
    """`DataBaseSampler` join `data_root` với `path`; path tuyệt đối sẽ hỏng."""
    infos, _raw = _two_box_info(tmp_path)

    write_gt_database(infos, tmp_path, tmp_path / "out", "nuscenes")
    pkl = pickle.load((tmp_path / "out" / "nuscenes_dbinfos_train.pkl").open("rb"))

    for row in pkl["car"]:
        assert not pathlib.Path(row["path"]).is_absolute(), row["path"]
        assert row["path"].startswith("nuscenes_gt_database/"), row["path"]
        assert (tmp_path / "out" / row["path"]).is_file(), row["path"]


# --- 11 ------------------------------------------------------------------
def test_skips_infos_without_boxes_and_empty_raises(tmp_path):
    """Info rỗng bị bỏ qua; TOÀN BỘ rỗng ⇒ `SystemExit` có `DBINFOS_EMPTY`.

    Chạy tiếp với dbinfos rỗng sẽ làm `ObjectPaste` nổ ở epoch 0 với lỗi khó
    đọc — dừng sớm với marker rõ ràng thì debug được.
    """
    empty = np.zeros((0, 7), dtype=np.float32)
    infos = [
        {"token": "empty1", "lidar_path": "c.bin", "gt_boxes": empty,
         "gt_names": np.array([], dtype="<U16")},
    ]
    _lidar_file(tmp_path / "c.bin", np.zeros((1, 3), dtype=np.float32))

    with pytest.raises(SystemExit, match="DBINFOS_EMPTY"):
        write_gt_database(infos, tmp_path, tmp_path / "out", "nuscenes")


def _two_box_info(tmp_path):
    """Hai box mỗi box ít nhất một điểm, cùng một file lidar."""
    points = np.array(
        [[0.0, 0.0, 0.5], [5.0, 0.0, 0.5], [5.4, 0.0, 0.5]],
        dtype=np.float32,
    )
    boxes = np.vstack([_box(center=(0.0, 0.0, 0.0)), _box(center=(5.0, 0.0, 0.0))])
    raw = _lidar_file(tmp_path / "a.bin", points)
    return (
        [
            {
                "token": "tok1",
                "lidar_path": "a.bin",
                "gt_boxes": boxes,
                "gt_names": np.array(["car", "car"]),
            }
        ],
        raw,
    )


# --- 12 ------------------------------------------------------------------
def test_matches_the_vendored_box_np_ops_bit_for_bit():
    """Cổng chống drift: so trực tiếp với `box_np_ops` của pin.

    Vendor cần numba nhưng pin có sẵn module; nếu môi trường không cài thì bỏ
    qua. Đây là test mạnh nhất trong file — nó không kiểm "hành vi tôi nghĩ là
    đúng" mà kiểm "hành vi vendor thật", nên nó không thể cùng sai với code.
    """
    import importlib.util

    vendor_path = REPO / "mit/bevfusion/mmdet3d/core/bbox/box_np_ops.py"
    if not vendor_path.is_file():
        pytest.skip("vendor tree chưa clone")
    pytest.importorskip("numba")

    spec = importlib.util.spec_from_file_location("_vendor_box_np_ops", vendor_path)
    vendor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vendor)

    rng = np.random.default_rng(0)
    # Box ngẫu nhiên trong vùng lidar, kích thước/yaw đa dạng
    boxes = np.zeros((6, 7), dtype=np.float32)
    boxes[:, :3] = (rng.random((6, 3)) - 0.5) * np.array([20, 20, 2], dtype=np.float32)
    boxes[:, 3:6] = rng.random((6, 3)) * 3 + 0.5
    boxes[:, 6] = rng.random(6) * 2 * np.pi

    points = np.zeros((500, 5), dtype=np.float32)
    points[:, :3] = (rng.random((500, 3)) - 0.5) * np.array([30, 30, 5], dtype=np.float32)

    theirs = vendor.points_in_rbbox(points, boxes)
    ours = points_in_rbbox(points, boxes)

    assert ours.shape == theirs.shape
    assert (ours == theirs).all(), (
        f"{int((ours != theirs).sum())} điểm lệch so với vendor — "
        "phải giống từng bit, xem docstring points_in_rbbox"
    )
    # Cùng một bộ góc, không chỉ cùng mask
    np.testing.assert_allclose(
        boxes_to_corners_3d(boxes),
        vendor.center_to_corner_box3d(
            boxes[:, :3], boxes[:, 3:6], boxes[:, 6], origin=(0.5, 0.5, 0), axis=2
        ),
        atol=1e-5,
    )


# --- 13 ------------------------------------------------------------------
def test_load_infos_accepts_the_nuscenes_dict_wrapper(tmp_path):
    """nuScenes ghi ``dict(infos=[...], metadata=...)``, SSPP ghi thẳng list.

    Vendor ``nuscenes_converter.py:105,114`` dùng ``dict(infos=..., metadata=...)``.
    Lặp qua dict đó sẽ nhận **khoá dạng chuỗi** thay vì info dict, và lỗi hiện ra
    là ``AttributeError: 'str' object has no attribute 'get'``.

    Đây đúng là lỗi đã làm kernel prepare v2 chết (2026-11-30,
    ``patch_dbinfos.py:203``), và test cục bộ **không** bắt được vì nó dựng list
    trực tiếp.
    """
    box = _box()
    info = {"token": "t1", "lidar_path": "a.bin", "gt_boxes": box,
            "gt_names": np.array(["car"])}
    wrapped = tmp_path / "wrapped.pkl"
    plain = tmp_path / "plain.pkl"
    with wrapped.open("wb") as handle:
        pickle.dump({"infos": [info], "metadata": {"version": "v1.0-mini"}}, handle)
    with plain.open("wb") as handle:
        pickle.dump([info], handle)

    got_wrapped = load_infos(wrapped)
    got_plain = load_infos(plain)
    # So từng trường, không so cả dict: `gt_boxes` là numpy array nên `==` trên
    # dict cho ValueError ("truth value ... ambiguous").
    for got in (got_wrapped, got_plain):
        assert len(got) == 1
        assert got[0]["token"] == "t1"
        assert got[0]["lidar_path"] == "a.bin"
        np.testing.assert_array_equal(got[0]["gt_boxes"], box)
        assert got[0]["gt_names"].tolist() == ["car"]


def test_load_infos_rejects_a_dict_without_infos_key(tmp_path):
    """Dict lạ phải dừng với marker grep được, không đi tiếp rồi nổ khó hiểu."""
    bad = tmp_path / "bad.pkl"
    with bad.open("wb") as handle:
        pickle.dump({"metadata": {"version": "v1.0-mini"}}, handle)

    with pytest.raises(SystemExit, match="DBINFOS_BAD_INFOS"):
        load_infos(bad)


# --- 14 ------------------------------------------------------------------
def test_main_runs_end_to_end_on_a_nuscenes_style_pickle(tmp_path, capsys):
    """Chạy qua ``main()`` với pickle dạng nuScenes — đúng đường kernel đi.

    Test 5-11 gọi ``write_gt_database`` trực tiếp nên **không** đi qua bước đọc
    file. Lỗi ``'str' object has no attribute 'get'`` chỉ lộ ở đây, và chỉ khi
    pickle là dict dạng nuScenes. Đây là bài học từ kernel v2.
    """
    from scripts.patch_dbinfos import main as patch_main

    box = _box(center=(0.0, 0.0, 0.0))
    points = np.array([[0.0, 0.0, 0.5], [0.2, 0.1, 0.5]], dtype=np.float32)
    _lidar_file(tmp_path / "a.bin", points)
    infos_path = tmp_path / "nuscenes_infos_train.pkl"
    with infos_path.open("wb") as handle:
        pickle.dump(
            {
                "infos": [
                    {"token": "tok9", "lidar_path": "a.bin", "gt_boxes": box,
                     "gt_names": np.array(["car"])}
                ],
                "metadata": {"version": "v1.0-mini"},
            },
            handle,
        )

    rc = patch_main([
        "--infos", str(infos_path),
        "--dataset-root", str(tmp_path),
        "--out-dir", str(tmp_path / "out"),
        "--extra-tag", "nuscenes",
    ])

    assert rc == 0
    assert (tmp_path / "out" / "nuscenes_dbinfos_train.pkl").is_file()
    out = capsys.readouterr().out
    assert "DBINFOS_OK" in out
    assert "classes=1" in out
    assert "points=2" in out


# --- box3d_lidar phai 9 cot, khong phai 7 — do 2026-12-01, kernel v11 -----
def test_box3d_lidar_has_velocity_columns(tmp_path):
    """``box3d_lidar`` phải 9 cột ``[x,y,z,w,l,h,yaw,vx,vy]``.

    Vendor ``create_gt_database.py:276`` lấy
    ``gt_boxes_3d = annos["gt_bboxes_3d"].tensor.numpy()``, tức output của
    ``NuScenesDataset.get_ann_info`` — hàm đó ghép velocity vào
    (``nuscenes_dataset.py:304-307``, ``with_velocity=True`` mặc định dòng 133).

    Bản trước của ``patch_dbinfos`` chỉ lưu ``info["gt_boxes"]`` (7 cột), nên
    ``ObjectPaste`` nổ khi ghép với box 9 cột của dataset:

        ValueError: all the input array dimensions for the concatenation axis
        must match exactly, but along dimension 1, the array at index 0 has
        size 9 and the array at index 1 has size 7
          dbsampler.py:304  boxes = np.concatenate([gt_bboxes, sp_boxes])

    Khớp ``code_size = 10`` của head (7 box + 2 velocity + 1 label).
    """
    import numpy as np

    from scripts.patch_dbinfos import write_gt_database

    raw = tmp_path / "raw"
    raw.mkdir()
    points = np.array(
        [[1.0, 0.0, 0.5, 0.1], [2.0, 0.0, 0.5, 0.1], [9.0, 9.0, 9.0, 0.1]],
        dtype=np.float32,
    )
    points.tofile(raw / "a.bin")

    box = np.array([[1.5, 0.0, 0.5, 2.0, 4.0, 1.5, 0.0]], dtype=np.float32)
    velocity = np.array([[12.5, -1.25]], dtype=np.float32)
    info = {
        "token": "tok9",
        "lidar_path": "a.bin",
        "gt_boxes": box,
        "gt_names": np.array(["car"]),
        "gt_velocity": velocity,
    }

    out = tmp_path / "out"
    out.mkdir()
    write_gt_database([info], raw, out, "nuscenes")

    import pickle

    with (out / "nuscenes_dbinfos_train.pkl").open("rb") as handle:
        database = pickle.load(handle)
    stored = np.asarray(database["car"][0]["box3d_lidar"])
    assert stored.shape == (9,), f"kỳ vọng 9 cột, thực tế {stored.shape}"
    np.testing.assert_allclose(stored[:7], box[0])
    np.testing.assert_allclose(stored[7:9], velocity[0], err_msg="velocity phải ở cột 7,8")


def test_box3d_lidar_zero_fills_missing_velocity(tmp_path):
    """Không có ``gt_velocity`` ⇒ 2 cột cuối bằng 0, không phải bỏ cột."""
    import numpy as np

    from scripts.patch_dbinfos import write_gt_database

    raw = tmp_path / "raw"
    raw.mkdir()
    np.array([[1.0, 0.0, 0.5, 0.1]], dtype=np.float32).tofile(raw / "a.bin")

    box = np.array([[1.5, 0.0, 0.5, 2.0, 4.0, 1.5, 0.0]], dtype=np.float32)
    info = {"token": "tokA", "lidar_path": "a.bin", "gt_boxes": box,
            "gt_names": np.array(["car"])}

    out = tmp_path / "out"
    out.mkdir()
    write_gt_database([info], raw, out, "nuscenes")

    import pickle

    with (out / "nuscenes_dbinfos_train.pkl").open("rb") as handle:
        stored = np.asarray(pickle.load(handle)["car"][0]["box3d_lidar"])

    assert stored.shape == (9,), stored.shape
    np.testing.assert_allclose(stored[7:9], [0.0, 0.0])


def test_box3d_lidar_replaces_nan_velocity_with_zero(tmp_path):
    """``nan`` velocity → 0,0 — vendor cũng làm thế (``nan_mask``, dòng 306-307)."""
    import numpy as np

    from scripts.patch_dbinfos import write_gt_database

    raw = tmp_path / "raw"
    raw.mkdir()
    np.array([[1.0, 0.0, 0.5, 0.1]], dtype=np.float32).tofile(raw / "a.bin")

    box = np.array([[1.5, 0.0, 0.5, 2.0, 4.0, 1.5, 0.0]], dtype=np.float32)
    velocity = np.array([[np.nan, 3.0]], dtype=np.float32)
    info = {"token": "tokN", "lidar_path": "a.bin", "gt_boxes": box,
            "gt_names": np.array(["car"]), "gt_velocity": velocity}

    out = tmp_path / "out"
    out.mkdir()
    write_gt_database([info], raw, out, "nuscenes")

    import pickle

    with (out / "nuscenes_dbinfos_train.pkl").open("rb") as handle:
        stored = np.asarray(pickle.load(handle)["car"][0]["box3d_lidar"])

    assert stored.shape == (9,), stored.shape
    np.testing.assert_allclose(stored[7:9], [0.0, 0.0])


def test_logs_box_shape_so_a_gpu_round_is_enough(tmp_path, capsys):
    """``DBINFOS_OK`` phải in ``box_shape``.

    Prepare v6 sinh dbinfos đúng 9 cột nhưng log không nói gì về số cột —
    phải tải pkl 2,5 MB về máy rồi ``pickle.load`` mới biết. Thêm ``box_shape``
    để một lượt GPU là đủ.
    """
    import numpy as np

    from scripts.patch_dbinfos import write_gt_database

    raw = tmp_path / "raw"
    raw.mkdir()
    np.array([[1.0, 0.0, 0.5, 0.1]], dtype=np.float32).tofile(raw / "a.bin")

    info = {
        "token": "tokS",
        "lidar_path": "a.bin",
        "gt_boxes": np.array([[1.5, 0.0, 0.5, 2.0, 4.0, 1.5, 0.0]], dtype=np.float32),
        "gt_names": np.array(["car"]),
        "gt_velocity": np.array([[1.0, 2.0]], dtype=np.float32),
    }

    out = tmp_path / "out"
    out.mkdir()
    write_gt_database([info], raw, out, "nuscenes")

    captured = capsys.readouterr().out
    assert "DBINFOS_OK" in captured, captured
    assert "box_shape=[(9,)]" in captured, captured

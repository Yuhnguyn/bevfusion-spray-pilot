"""`configs/mini_lidar.yaml` — dây train LiDAR-only cho nuScenes Mini.

Vì sao có file config riêng thay vì sửa `nuscenes/default.yaml`: file gốc là dây
**đầy đủ** (camera + map + ObjectPaste) và phải giữ nguyên làm mẫu. Checkpoint
`lidar-only-det.pth` có **0** key `encoders.camera`, `use_camera: true` ở config
gốc, và Mini chỉ có 4 `maps/*.png` không có `maps/expansion/*.json` — chạy
nguyên config gốc thì chết ở frame đầu.

Vì sao file nằm ở `configs/` chứ không trong `mit/bevfusion/configs/`:
`mit/bevfusion/` là **pin** `da93b27` (ADR 0001) và `bootstrap.clone_pin()`
git-clone sạch nó trên máy Kaggle. File thêm vào đó sẽ **biến mất** trên Kaggle
— đúng loại lỗi chỉ lộ sau 20 phút cài môi trường.
"""

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.sspp_infer import CONFIG_BASES, CONFIG_LEAVES, load_config  # noqa: E402

#: 17 bước của `nuscenes/default.yaml` trừ 6 bước camera/map, cộng `PlumeCacheTransform`
#: khi arm B chèn vào (ở đây chỉ base, chưa chèn plume).
EXPECTED_TRAIN_STEPS = [
    "LoadPointsFromFile",
    "LoadPointsFromMultiSweeps",
    "LoadAnnotations3D",
    "ObjectPaste",
    "GlobalRotScaleTrans",
    "RandomFlip3D",
    "PointsRangeFilter",
    "ObjectRangeFilter",
    "ObjectNameFilter",
    "PointShuffle",
    "DefaultFormatBundle3D",
    "Collect3D",
]

#: Sáu bước phải biến mất. `Collect3D` giữ lại nhưng bỏ khoá `img`/`gt_masks_bev`.
DROPPED = (
    "LoadMultiViewImageFromFiles",
    "ImageAug3D",
    "LoadBEVSegmentation",
    "ImageNormalize",
    "GridMask",
)


@pytest.fixture(scope="module")
def cfg():
    config, _files = load_config("mini_lidar")
    return config


def test_leaf_is_registered_and_lives_in_this_repo():
    """Leaf phải nằm ngoài `mit/` — trong pin thì Kaggle sẽ xoá mất."""
    path = CONFIG_LEAVES["mini_lidar"]

    assert not path.startswith("mit/"), "config thí nghiệm không được nằm trong pin"
    assert (REPO / path).is_file()


def test_leaf_declares_a_base_chain():
    """Leaf ngoài vendor tree không gom được `default.yaml` vendor bằng `_chain`."""
    assert CONFIG_BASES["mini_lidar"] == "model0"


def test_merge_includes_the_whole_vendor_chain(cfg):
    _config, files = load_config("mini_lidar")

    assert len(files) == 8, files
    assert files[0] == "mit/bevfusion/configs/default.yaml"
    assert files[-1] == "configs/mini_lidar.yaml"
    assert any("voxelnet_0p075" in name for name in files)


def test_train_pipeline_drops_every_camera_and_map_step(cfg):
    types = [step["type"] for step in cfg["train_pipeline"]]

    for dropped in DROPPED:
        assert dropped not in types, f"{dropped} must be dropped"
    assert types == EXPECTED_TRAIN_STEPS


def test_use_camera_is_off(cfg):
    """`nuscenes/default.yaml:50` đặt `use_camera: true`; phải ghi đè."""
    assert cfg["use_camera"] is False
    assert cfg["input_modality"]["use_camera"] is False
    assert cfg["input_modality"]["use_lidar"] is True


def test_camera_encoder_stays_null(cfg):
    assert cfg["model"]["encoders"]["camera"] is None


def test_collect3d_no_longer_asks_for_images_or_bev_masks(cfg):
    collect = next(step for step in cfg["train_pipeline"] if step["type"] == "Collect3D")

    assert "img" not in collect["keys"]
    assert "gt_masks_bev" not in collect["keys"]
    assert "points" in collect["keys"]


def test_test_pipeline_is_also_lidar_only(cfg):
    """`data.val.pipeline: ${test_pipeline}` — nếu còn ảnh thì eval chết."""
    types = [step["type"] for step in cfg["test_pipeline"]]

    for dropped in DROPPED:
        assert dropped not in types
    assert "LoadPointsFromFile" in types
    assert "Collect3D" in types


def test_backbone_and_geometry_come_from_model0(cfg):
    """Không được vô tình đổi hình học checkpoint phụ thuộc."""
    assert cfg["point_cloud_range"] == [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
    assert cfg["voxel_size"] == [0.075, 0.075, 0.2]
    assert cfg["model"]["encoders"]["lidar"]["backbone"]["sparse_shape"] == [1440, 1440, 41]


def test_object_paste_is_kept_with_its_stop_epoch(cfg):
    """`gt_paste_stop_epoch: 15` ở nhánh LiDAR ⇒ ObjectPaste chạy epoch 0–14.

    Nếu ai đó bỏ bước này mà để `stop_epoch: 15`, `DataBaseSampler` dựng ngay
    lúc build transform và chết vì thiếu `dbinfos`. Bỏ hẳn thì phải đặt
    `stop_epoch: 0` — test này khoá trạng thái đã chốt.
    """
    paste = next(step for step in cfg["train_pipeline"] if step["type"] == "ObjectPaste")

    assert cfg["gt_paste_stop_epoch"] == 15
    assert paste["stop_epoch"] == 15
    assert "db_sampler" in paste
    assert paste["db_sampler"]["info_path"].endswith("nuscenes_dbinfos_train.pkl")


def test_collect3d_never_puts_a_string_into_meta_keys(cfg):
    """``meta_keys`` phải toàn số; ``location`` là chuỗi nên thuộc ``meta_lis_keys``.

    ``Collect3D.__call__`` (``mit/bevfusion/mmdet3d/datasets/pipelines/
    formating.py:188-194``) gọi ``to_tensor(np.array(results[key]))`` cho **mọi**
    key trong ``meta_keys``. ``location`` là ``np.array("singapore-onenorth")``,
    dtype ``<U18`` ⇒ nổ ngay batch đầu:

        TypeError: can't convert np.ndarray of type numpy.str_. The only
        supported types are: float64, float32, float16, complex64, complex128,
        int64, int32, int16, int8, uint8, and bool.

    Đây đúng lỗi kernel v12 (2026-12-01), sau khi ``ObjectPaste`` đã qua.
    ``meta_lis_keys`` thì đi qua ``DC(metas, cpu_only=True)`` (dòng 201), không
    qua tensor.
    """
    known_strings = {"location", "filename", "token", "box_mode_3d", "box_type_3d"}

    for split, steps in (("train", cfg["train_pipeline"]),
                         ("test", cfg["test_pipeline"])):
        for i, step in enumerate(steps):
            if step.get("type") != "Collect3D":
                continue
            meta_keys = set(step.get("meta_keys") or [])
            overlap = meta_keys & known_strings
            assert not overlap, (
                f"{split}_pipeline[{i}] Collect3D.meta_keys chứa key chuỗi {overlap} "
                f"⇒ to_tensor() sẽ nổ"
            )


def test_location_is_collected_as_a_meta_list_key(cfg):
    """``location`` phải có mặt ở ``meta_lis_keys`` để còn mang sang eval."""
    for split, steps in (("train", cfg["train_pipeline"]),
                         ("test", cfg["test_pipeline"])):
        collect = [s for s in steps if s.get("type") == "Collect3D"]
        assert len(collect) == 1, f"{split}: kỳ vọng đúng 1 Collect3D"
        assert "location" in (collect[0].get("meta_lis_keys") or []), (
            f"{split}: Collect3D.meta_lis_keys thiếu 'location'"
        )


def test_existing_leaves_still_load():
    """Thêm `mini_lidar` không được làm hỏng `model0` và `pointpillars`."""
    expected = {
        "model0": "SparseEncoder",
        "pointpillars": "PointPillarsEncoder",
    }
    for name, encoder in expected.items():
        config, files = load_config(name)
        assert config["model"]["encoders"]["lidar"]["backbone"]["type"] == encoder
        assert len(files) >= 6, files

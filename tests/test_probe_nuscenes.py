"""Kernel ``probe_nuscenes`` phải trả lời đúng bốn câu **trước** khi đốt 40 phút GPU.

Kernel ``prepare_nuscenes`` cài venv (~20 phút) rồi mới chạm dữ liệu. Nếu
dataset public thiếu ``v1.0-mini/sample.json`` thì nó chết ở bước 2 sau khi đã
đốt xong phần đắt nhất. Kernel probe chạy ~90 giây, CPU, không internet — nên
phải đúng, và phải **fail to** ở đúng chỗ.

Năm kịch bản dưới đây là năm kiểu hỏng đã gặp hoặc đoán được.
"""

import importlib.util
import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
MAIN = REPO / "kaggle" / "probe_nuscenes" / "main.py"
METADATA = REPO / "kaggle" / "probe_nuscenes" / "kernel-metadata.json"


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("probe_nuscenes_main", MAIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_tree(
    base,
    *,
    n_samples=404,
    n_scenes=10,
    n_lidar=404,
    n_bins=404,
    with_scene_token=True,
    with_maps=True,
):
    """Dựng cây thư mục giống ``/kaggle/input/nuscenes-mini``."""
    root = pathlib.Path(base) / "nuscenes-mini"
    version = root / "v1.0-mini"
    version.mkdir(parents=True)
    (root / "samples" / "LIDAR_TOP").mkdir(parents=True)
    if with_maps:
        (root / "maps").mkdir()

    def write(name, payload):
        (version / name).write_text(json.dumps(payload))

    samples = [
        {
            "token": "s%d" % i,
            "timestamp": i,
            "prev": "",
            "next": "",
            "scene_token": "sc%d" % (i % n_scenes),
        }
        for i in range(n_samples)
    ]
    if not with_scene_token:
        samples = [{k: v for k, v in r.items() if k != "scene_token"} for r in samples]
    write("sample.json", samples)
    write("scene.json", [{"token": "sc%d" % i} for i in range(n_scenes)])
    write(
        "sample_data.json",
        [
            {
                "token": "d%d" % i,
                "sample_token": "s%d" % i,
                "is_key_frame": True,
                "filename": "samples/LIDAR_TOP/x.bin",
            }
            for i in range(n_lidar)
        ],
    )
    for name in ("ego_pose", "calibrated_sensor", "sensor"):
        write(name + ".json", [{"token": "x"}])
    for i in range(n_bins):
        (root / "samples" / "LIDAR_TOP" / ("%d.bin" % i)).write_bytes(b"")
    if with_maps:
        (root / "maps" / "x.png").write_bytes(b"")
    return root


def run(probe, base):
    """Chạy ``main`` và thu lại stdout để assert marker."""
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = probe.main(pathlib.Path(base))
    return code, buffer.getvalue()


def test_happy_path_reports_the_real_counts(tmp_path, probe):
    build_tree(tmp_path)

    code, out = run(probe, tmp_path)

    assert code == 0
    assert "PROBE_NUSC root=" in out
    assert "PROBE_COUNTS samples=404 scenes=10 sample_data=404 lidar_keyframes=404" in out
    assert "PROBE_SCENE_TOKEN present=1" in out
    assert "PROBE_VERDICT ok=1" in out


def test_missing_sample_json_fails_and_lists_what_exists(tmp_path, probe):
    """Không có ``v1.0-mini`` ⇒ phải nêu những gì thật sự có, để chẩn đoán."""
    root = tmp_path / "nuscenes-mini"
    (root / "samples").mkdir(parents=True)
    (root / "maps").mkdir()

    code, out = run(probe, tmp_path)

    assert code == 2
    assert "PROBE_FAILED no_sample_json" in out
    assert "maps/" in out, "must list the dirs that DO exist"
    assert "samples/" in out


def test_missing_scene_token_is_a_hard_failure(tmp_path, probe):
    """``scene_token`` là khoá của scene_map — thiếu thì ticket 12 vô dụng."""
    build_tree(tmp_path, with_scene_token=False)

    code, out = run(probe, tmp_path)

    assert code == 4
    assert "PROBE_SCENE_TOKEN present=0" in out
    assert "PROBE_FAILED sample_json_has_no_scene_token" in out


def test_too_few_lidar_frames_is_a_hard_failure(tmp_path, probe):
    """200 keyframe nghĩa là dataset không phải Mini chuẩn — dừng."""
    build_tree(tmp_path, n_samples=200, n_lidar=200, n_bins=200)

    code, out = run(probe, tmp_path)

    assert code == 6
    assert "PROBE_WARN lidar_keyframes=200" in out
    assert "PROBE_FAILED lidar_bin_files=200" in out


def test_missing_bin_files_is_a_hard_failure(tmp_path, probe):
    """Metadata nói 404 nhưng đĩa chỉ có 50 file .bin ⇒ create_data.py sẽ nổ."""
    build_tree(tmp_path, n_bins=50)

    code, out = run(probe, tmp_path)

    assert code == 6
    assert "PROBE_FAILED lidar_bin_files=50" in out


def test_missing_maps_warns_but_does_not_block(tmp_path, probe):
    """``maps/`` cần cho bev_segmentation, nhưng thiếu thì vẫn đi tiếp được."""
    build_tree(tmp_path, with_maps=False)

    code, out = run(probe, tmp_path)

    assert code == 0
    assert "PROBE_MAPS dir=" in out and "png=0" in out
    assert "PROBE_VERDICT ok=1" in out


def test_metadata_uses_no_gpu_and_no_internet():
    """Kernel này phải rẻ: chạy CPU, không internet.

    ``id`` phải là **slug của title**, không phải tên tuỳ ý — Kaggle trả 400
    ``title does not resolve to the specified id`` khi hai cái lệch nhau, và
    push lần đầu đã hỏng đúng vì thế.
    """
    meta = json.loads(METADATA.read_text())

    assert meta["id"] == "nguynhuy9669/bevfusion-probe-nuscenes-dataset-no-gpu-no-install"
    assert meta["id"].split("/")[1] == meta["title"].lower().replace(" ", "-")
    assert meta["enable_gpu"] is False
    assert meta["enable_internet"] is False
    assert meta["code_file"] == "main.py"
    assert "aadimator/nuscenes-mini" in meta["dataset_sources"]


def test_main_compiles():
    import py_compile

    py_compile.compile(str(MAIN), doraise=True)

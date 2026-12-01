"""``kaggle/prepare_nuscenes/``: kernel chuẩn bị infos + plume cache cho nuScenes.

Ticket 12. Bốn file là thứ được push lên Kaggle nên test khoá **hợp đồng của
file**, không chạy pipeline: máy này không có mmcv/mmdet3d, không có nuScenes,
không gọi Kaggle API.

Test 5 là test quan trọng nhất. Nó khoá đúng hai hằng số dễ bị "sửa cho tốt
hơn": version dataset (``v1.0-mini``, không phải ``v1.0-trainval``) và
``road_z = -1.84`` kèm caveat ``per_frame_variation_up_to_1.45m``. ``-1,84`` là
p50 đo được nhưng **sai cho từng frame** ở scene có bãi đỗ/cầu
(``docs/measurements/nuscenes-mini-census.md:145``); caveat phải ở trong file để
người đọc log không tưởng nó là hằng số đúng cho mọi frame.
"""

import ast
import json
import pathlib
import py_compile

ROOT = pathlib.Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kaggle" / "prepare_nuscenes"
METADATA = KERNEL / "kernel-metadata.json"
TASK_ARGS = KERNEL / "task_args.txt"
MAIN = KERNEL / "main.py"


def _metadata():
    return json.loads(METADATA.read_text(encoding="utf-8"))


def test_kernel_metadata_valid():
    metadata = _metadata()

    assert metadata["id"].startswith("nguynhuy9669/")
    assert isinstance(metadata["enable_gpu"], bool)
    assert metadata["code_file"] == "main.py"
    assert metadata["language"] == "python"
    assert metadata["kernel_type"] == "script"


def test_metadata_cites_the_public_nuscenes_dataset():
    assert "aadimator/nuscenes-mini" in _metadata()["dataset_sources"]


def test_task_args_parse():
    tokens = []
    for line in TASK_ARGS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens.extend(token for token in line.split() if token)

    assert any(token.startswith("--out=") for token in tokens)


def test_main_has_the_four_step_markers():
    text = MAIN.read_text(encoding="utf-8")

    for marker in (
        "STEP 1/4",
        "STEP 2/4",
        "STEP 3/4",
        "STEP 4/4",
        "PREPARE_OK",
        "STEP_FAILED",
        "ROAD_Z",
    ):
        assert marker in text, marker


def test_main_uses_v1_0_mini_and_documented_road_z():
    """Khoá version và **ba** hằng số của dòng ``ROAD_Z assumed=.. source=.. caveat=..``.

    ``-1,84`` chỉ đúng cho p50: ``nuscenes-mini-census.md:145`` cảnh báo Mini có
    bãi đỗ/cầu nên cao độ mặt đường đổi theo frame (lệch tới 1,45 m). ``source``
    và ``caveat`` phải đi cùng con số, nếu không người đọc log sẽ tưởng nó là
    hằng số đúng cho mọi frame.
    """
    text = MAIN.read_text(encoding="utf-8")

    assert "v1.0-mini" in text
    assert "-1.84" in text
    assert "source=mini_p50" in text
    assert "per_frame_variation_up_to_1.45m" in text
    assert "v1.0-trainval" not in text


def test_main_py_compiles():
    """``main.py`` chạy thật trên Kaggle nên chỉ cần biên dịch được — và không
    được kéo thư viện nặng vào top-level (máy này không có mmcv/mmdet3d).

    ``compileall``-style check này bắt cả lỗi cú pháp lẫn lỗi biểu thức; một
    bản nháp của file đã dính ``path / "x" % tag`` (``/`` chặt hơn ``%``) và chỉ
    nổ lúc chạy thật, đúng sau 25 phút build trên Kaggle.
    """
    py_compile.compile(str(MAIN), doraise=True)

    tree = ast.parse(MAIN.read_text(encoding="utf-8"))
    top_level = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
    assert not top_level & {"mmcv", "mmdet", "mmdet3d", "torch", "numpy"}, (
        "main.py imported a heavy dependency at top level; py_compile must pass "
        "on a laptop without them"
    )

"""Kernel Kaggle train nuScenes: metadata, task args, bootstrap, main.

Ticket 10. Bốn file dưới ``kaggle/train_nuscenes/`` là thứ được push lên Kaggle,
nên test ở đây khoá **hợp đồng của file**, không chạy model: máy này không có
mmcv/mmdet3d, không có GPU, không có nuScenes.

Hai test quan trọng nhất là 6 và 7. Chúng khoá đúng hai lỗi đã trả giá: (a) chép
thiếu hàm hạ tầng từ ``kaggle/e2e/main.py`` — build sẽ nổ sau 25 phút trên
Kaggle; (b) hard-code hyperparameter thay vì đọc ``spray.ab_config.TRAIN_SPEC``
— hai arm lệch nhau một thứ không phải plume và phép A/B mất nghĩa.
"""

import json
import pathlib
import py_compile
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kaggle" / "train_nuscenes"
METADATA = KERNEL / "kernel-metadata.json"
TASK_ARGS = KERNEL / "task_args.txt"
BOOTSTRAP = KERNEL / "bootstrap.py"
MAIN = KERNEL / "main.py"

INFRASTRUCTURE = (
    "extract_code",
    "clone_pin",
    "uv_prefix",
    "pip_into_env",
    "install_env",
    "nvcc_release",
    "discover_toolkits",
    "install_cuda_11_8",
    "cuda_11_candidates",
    "choose_toolchain",
    "build_ops",
    "verify_stack",
)


def _metadata():
    return json.loads(METADATA.read_text(encoding="utf-8"))


def _tokens():
    text = TASK_ARGS.read_text(encoding="utf-8")
    tokens = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens.extend(token for token in line.split() if token)
    return tokens


def _flag(tokens, name):
    """Value of ``--name=v`` (or ``--name v``) in ``tokens``, else ``None``."""
    for index, token in enumerate(tokens):
        if token.startswith(name + "="):
            return token[len(name) + 1 :]
        if token == name and index + 1 < len(tokens):
            return tokens[index + 1]
    return None


def test_kernel_metadata_is_valid():
    metadata = _metadata()

    assert metadata["id"].startswith("nguynhuy9669/")
    assert metadata["enable_gpu"] is True
    assert metadata["code_file"] == "main.py"
    assert metadata["language"] == "python"


def test_kernel_metadata_cites_sources():
    metadata = _metadata()
    sources = metadata["dataset_sources"]

    assert "nguynhuy9669/bevfusion-spray-pilot-code" in sources
    assert "nguynhuy9669/sspp-gate-c-code" in sources
    # nuScenes gốc: `info["lidar_path"]` là đường dẫn tương đối, dataloader cần
    # dataset này để đọc `.bin`.
    assert "aadimator/nuscenes-mini" in sources
    # Bốn artifact prepare (infos, dbinfos, scene_map, plume_cache) sống trong
    # output của kernel prepare, mount qua `kernel_sources` — không có nó thì
    # `data_paths` không tìm được gì và kernel dừng ở MISSING_DATA.
    assert metadata["kernel_sources"] == [
        "nguynhuy9669/bevfusion-prepare-nuscenes-infos-and-plume-cache"
    ]


def test_task_args_parse():
    tokens = _tokens()

    assert "--arm=B" in tokens
    assert "--max-iters=2000" in tokens
    assert "--seed=0" in tokens
    assert _flag(tokens, "--arm") in {"A", "B"}


def test_bootstrap_records_provenance():
    head = "\n".join(BOOTSTRAP.read_text(encoding="utf-8").splitlines()[:40])

    assert "kaggle/e2e/main.py" in head
    assert "sspp-gate-c-code" in head


def test_bootstrap_has_pinned_versions():
    text = BOOTSTRAP.read_text(encoding="utf-8")

    for pin in (
        "mmcv-full==1.4.0",
        "mmdet==2.20.0",
        "torch==1.10.1+cu113",
        "da93b27d0fe4563eecd46604e6cc5ddf1c5bd1ea",
    ):
        assert pin in text, pin


def test_bootstrap_keeps_the_full_infrastructure():
    text = BOOTSTRAP.read_text(encoding="utf-8")
    defined = set(re.findall(r"^def (\w+)\(", text, re.MULTILINE))

    missing = [name for name in INFRASTRUCTURE if name not in defined]
    assert not missing, (
        "bootstrap.py thiếu hàm hạ tầng %s — chép thiếu từ kaggle/e2e/main.py, "
        "build sẽ nổ trên Kaggle" % missing
    )
    assert len(INFRASTRUCTURE) == 12
    assert "def run_gate_c" not in text


def test_main_imports_train_spec_from_ab_config():
    text = MAIN.read_text(encoding="utf-8")

    assert "from spray.ab_config import" in text
    assert "grad_clip=5.0" not in text
    assert "grad_clip = 5.0" not in text


def test_main_has_the_four_plan_markers():
    text = MAIN.read_text(encoding="utf-8")

    for marker in ("AB_INFO", "AB_TRAIN_OK", "n_points_min", "MISSING_DATA"):
        assert marker in text, marker


def test_main_py_compiles():
    py_compile.compile(str(MAIN), doraise=True)
    py_compile.compile(str(BOOTSTRAP), doraise=True)


# --- ticket 13 follow-up: plume rỗng là bình thường, không phải lỗi ---------
def test_empty_plume_does_not_abort_the_run():
    """``empty > 0`` không được là điều kiện dừng.

    Đo được trên nuScenes Mini (kernel prepare v4, 2026-11-30):
    ``PLUME_CACHE tokens=323 points=2518 empty=180``. 180/323 frame (56%) không
    có xe chạy trước trong 50 m nên plume rỗng — đó là **đặc tính dữ liệu**,
    không phải cache hỏng. Bản trước của kernel thoát với ``SystemExit(3)`` khi
    ``empty > 0``, nên không train được trên Mini.

    Hợp đồng mới: chỉ ``empty == tokens`` (toàn bộ rỗng ⇒ cache hỏng thật) mới
    dừng. Test bằng AST để khẳng định **cấu trúc** điều kiện, vì máy này không
    import được ``main.py`` (cần mmcv/mmdet3d).
    """
    import ast

    tree = ast.parse(MAIN.read_text())
    guards = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        text = ast.unparse(node.test)
        if "report" in text and "empty" in text:
            guards.append((text, ast.unparse(node.body[0]) if node.body else ""))
    assert guards, "không tìm thấy điều kiện nào của report['empty']"
    # Phải có đúng một guard, và nó phải so empty với tokens
    assert len(guards) == 1, guards
    condition, body = guards[0]
    assert "tokens" in condition, (
        "guard phải so empty với tokens (toàn bộ rỗng), không phải 'empty > 0'; "
        f"đang là: {condition}"
    )
    assert "SystemExit" in body


def test_plume_coverage_is_reported():
    """Phải in tỉ lệ phủ plume — con số quyết định công suất thí nghiệm."""
    text = MAIN.read_text()
    assert "AB_POWER" in text, "thiếu AB_POWER: người đọc không biết % frame có plume"
    assert "AB_PLUME_COVERAGE" in text, "thiếu AB_PLUME_COVERAGE: không đo được lúc train"
    # Và phải nói rõ rỗng là bình thường, để lần sau không ai "sửa" lại thành lỗi
    assert "180/323" in text, (
        "docstring phải ghi con số đo được, nếu không người sau lại tưởng empty>0 là bug"
    )

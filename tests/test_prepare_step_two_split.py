"""Bước 2 của `kaggle/prepare_nuscenes/main.py`: tách infos khỏi dbinfos.

Vì sao phải tách: `tools/create_data.py nuscenes` ở pin `da93b27` chạy tới 90 %
rồi chết ở `create_groundtruth_database` với `KeyError: 'sample_idx'`
(`create_gt_database.py:274` đọc field mà `NuScenesDataset.get_data_info` không
trả). Bỏ hẳn `create_data.py`, gọi thẳng `create_nuscenes_infos` — hàm
`create_data.py:34` gọi, và nó chỉ sinh infos.

Test ở đây kiểm **cấu trúc** của `main.py` (chuỗi trong nguồn), không chạy
kernel — kernel cần GPU/Kaggle, chạy nó ở đây là không khả thi.

Nhóm test: ticket 13.
"""

import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
MAIN = REPO / "kaggle" / "prepare_nuscenes" / "main.py"
sys.path.insert(0, str(REPO))


def _source():
    return MAIN.read_text()


def _function_body(name, *, code_only=False):
    """Lấy thân một hàm top-level bằng cách cắt theo `def`, đủ cho test cấu trúc.

    ``code_only=True`` bỏ docstring và dòng comment — cần vì docstring **giải
    thích** vì sao không dùng `create_data.py`, nên chuỗi đó xuất hiện trong
    nguồn dù code không gọi nó.
    """
    text = _source()
    match = re.search(rf"^def {name}\(", text, re.MULTILINE)
    assert match, f"không tìm thấy def {name} trong {MAIN}"
    rest = text[match.start():]
    nxt = re.search(r"^(?:def |class )", rest[1:], re.MULTILINE)
    body = rest[: nxt.start() + 1] if nxt else rest
    if code_only:
        body = re.sub(r'""".*?"""', "", body, flags=re.DOTALL)
        body = re.sub(r"#.*$", "", body, flags=re.MULTILINE)
    return body


# --- 1 -------------------------------------------------------------------
def test_step_two_calls_converter_not_create_data():
    """Phải gọi `create_nuscenes_infos`, KHÔNG gọi `create_data.py`.

    Gọi `create_data.py` ở pin này là chắc chắn chết ở
    `create_groundtruth_database` — xem docstring module.
    """
    body = _function_body("run_create_data", code_only=True)

    assert "create_nuscenes_infos" in body
    assert "create_data.py" not in body
    assert "create_groundtruth_database" not in body


# --- 2 -------------------------------------------------------------------
def test_step_two_calls_patch_dbinfos():
    """`step_create_data` phải gọi `patch_dbinfos` — nguồn duy nhất của dbinfos."""
    body = _function_body("step_create_data")

    assert "run_patch_dbinfos" in body
    # Và hàm đó trỏ đúng script của ta, trong repo chứ không trong `mit/`
    patch = _function_body("run_patch_dbinfos")
    assert "patch_dbinfos.py" in patch
    assert '"scripts"' in patch
    # Không được gọi lại vendor
    assert "create_data.py" not in patch
    assert (REPO / "scripts" / "patch_dbinfos.py").is_file()


# --- 3 -------------------------------------------------------------------
def test_step_two_copies_dbinfos_and_gt_database():
    """Cả hai phải được copy sang `out` — `ObjectPaste` cần cả hai.

    `DataBaseSampler` đọc pkl rồi mở từng file điểm theo `path` tương đối; thiếu
    thư mục thì nổ ở epoch 0 với lỗi khó đọc.
    """
    body = _function_body("step_create_data")

    assert "dbinfos" in body and "shutil.copy2" in body
    assert "gt_database" in body and "copytree" in body
    # Path tương đối trong dbinfos trỏ vào `<extra_tag>_gt_database/...`
    assert "_gt_database" in _source()


# --- 4 -------------------------------------------------------------------
def test_missing_dbinfos_fails_loudly():
    """Thiếu dbinfos sau patch ⇒ `SystemExit` nêu `DBINFOS_MISSING`.

    Trước đây copy có điều kiện `if dbinfos.is_file():` — thiếu file thì im lặng
    đi tiếp và nổ ở epoch 0. Giờ phải dừng ngay với marker grep được.
    """
    body = _function_body("step_create_data")

    assert "DBINFOS_MISSING" in body
    assert re.search(r"if not dbinfos\.is_file\(\):\s*\n\s*raise SystemExit", body), (
        "phải raise khi thiếu dbinfos, không copy có điều kiện"
    )
    # Không còn kiểu copy im lặng
    assert not re.search(r"if dbinfos\.is_file\(\):\s*\n\s*shutil\.copy2", body)

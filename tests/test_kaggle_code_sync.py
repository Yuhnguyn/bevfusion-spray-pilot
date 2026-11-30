"""``scripts/kaggle_code_sync.py`` phải đóng gói đủ code, và **không** đóng gói dữ liệu.

Dataset code 50 GB là mất hàng giờ upload; dataset thiếu ``spray/`` thì kernel
chết ở ``require_code()`` với thông điệp ``CODE_STALE`` — tức người đọc log
tưởng code cũ chứ không tưởng thiếu file. Hai chiều hỏng đó là lý do có test này.
"""

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.kaggle_code_sync import (  # noqa: E402
    ALLOWED_MIT,
    collect,
    copy,
    is_excluded,
    total_bytes,
    verify,
)


def test_real_repo_contains_plume_and_not_data():
    """Harness thật: có ``spray/plume.py``, không có ``data/`` hay ``*.pth``."""
    files = collect(REPO)
    names = {str(f) for f in files}

    assert "spray/plume.py" in names
    assert not any(n.startswith("data/") for n in names), "data/ must be excluded"
    assert not any(n.endswith(".pth") for n in names), "checkpoints must be excluded"
    assert not any("__pycache__" in n for n in names)


def test_real_repo_keeps_only_the_pin_marker_from_mit():
    files = collect(REPO)
    mit = [str(f) for f in files if str(f).startswith("mit/")]

    assert mit == [ALLOWED_MIT], f"mit/ must be reduced to {ALLOWED_MIT}, got {mit[:5]}"


def test_real_repo_fits_the_size_budget():
    """< 5 MB. Ra hàng trăm MB nghĩa là bộ lọc sai — phải dừng trước khi upload."""
    size = total_bytes(collect(REPO), REPO)

    assert size < 5 * 1024 * 1024, f"{size} bytes: filter is probably wrong"
    assert size > 100 * 1024, f"{size} bytes: too small, code is missing"


def test_verify_passes_on_the_real_repo():
    assert verify(collect(REPO)) == []


def test_verify_reports_a_missing_required_directory():
    files = [f for f in collect(REPO) if f.parts[0] != "kaggle"]

    problems = verify(files)

    assert any("kaggle/" in p for p in problems), problems


def test_verify_reports_a_directory_without_python():
    """Loại **mọi** ``.py`` của ``kaggle/`` (kể cả trong thư mục con)."""
    files = [
        f for f in collect(REPO)
        if not (f.parts[0] == "kaggle" and f.suffix == ".py")
    ]

    problems = verify(files)

    assert any("no .py file: kaggle/" in p for p in problems), problems


def test_verify_reports_a_missing_pin_marker():
    files = [f for f in collect(REPO) if str(f) != ALLOWED_MIT]

    problems = verify(files)

    assert any("pin marker" in p for p in problems), problems


@pytest.mark.parametrize(
    "relative",
    [
        "data/roadspray/x.bin",
        "data/nuscenes/v1.0-mini/sample.json",
        "results/phase-b1/summary.json",
        ".scratch/nuscenes-train/logs/12.log",
        "checkpoints/lidar-only-det.pth",
        "spray/__pycache__/plume.cpython-311.pyc",
        "mit/bevfusion/configs/nuscenes/default.yaml",
        "nested/deep/data/x.bin",
        "archive.tar.gz",
        ".DS_Store",
    ],
)
def test_excluded_paths(relative):
    assert is_excluded(pathlib.PurePath(relative)) is True


@pytest.mark.parametrize(
    "relative",
    [
        "spray/plume.py",
        "scripts/build_plume_cache.py",
        "kaggle/train_nuscenes/main.py",
        "proxy_eval/bootstrap.py",
        "mit/PIN.md",
        "pytest.ini",
        "AGENTS.md",
    ],
)
def test_kept_paths(relative):
    assert is_excluded(pathlib.PurePath(relative)) is False


def test_copy_writes_the_same_set_of_files(tmp_path):
    files = collect(REPO)
    out = copy(files, tmp_path / "dataset", REPO)

    written = sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())

    assert written == files
    assert (out / "spray" / "plume.py").is_file()
    assert not (out / "data").exists()


def test_copy_replaces_previous_contents(tmp_path):
    """Chạy lại phải sạch, không để file cũ sót lại (bẫy: dataset bẩn)."""
    out = tmp_path / "dataset"
    out.mkdir()
    (out / "stale_file.py").write_text("old")

    copy(collect(REPO), out, REPO)

    assert not (out / "stale_file.py").exists()


def test_copy_keeps_the_kaggle_dataset_metadata(tmp_path):
    """``dataset-metadata.json`` phải sống sót qua mỗi lần sync.

    Nó không thuộc repo nên ``collect()`` không trả về. ``copy()`` xoá sạch thư
    mục đích, nên trước đây mỗi lần sync xong là mất file này. Hệ quả: lần
    ``kaggle datasets version`` kế tiếp không thấy ``id``, Kaggle dùng ``title``
    làm slug ⇒ **tạo dataset mới** thay vì version mới, và kernel vẫn đọc bản cũ.

    Đây là loại lỗi đã xảy ra thật (2026-11-30), nên khoá bằng test.
    """
    out = tmp_path / "dataset"
    out.mkdir()
    payload = '{"id": "nguynhuy9669/bevfusion-spray-pilot-code"}'
    (out / "dataset-metadata.json").write_text(payload)

    copy(collect(REPO), out, REPO)

    kept = out / "dataset-metadata.json"
    assert kept.is_file()
    assert kept.read_text() == payload
    # Và nó không lẫn vào danh sách file của repo
    assert "dataset-metadata.json" not in collect(REPO)


def test_main_keeps_the_metadata_end_to_end(tmp_path, capsys):
    """Test qua ``_main``, không chỉ ``copy()``.

    Bản trước của test trên gọi ``copy()`` trực tiếp nên **không** bắt được lỗi
    thật: ``_main`` có thêm một ``shutil.rmtree(out)`` *trước* ``copy()``, nên
    metadata vẫn bị xoá dù ``copy()`` đã biết giữ nó. Test xanh mà lỗi vẫn còn —
    đúng loại test vô dụng. Đây là lý do phải đi qua entry point thật.
    """
    import scripts.kaggle_code_sync as sync

    out = tmp_path / "dataset"
    out.mkdir()
    payload = '{"id": "nguynhuy9669/bevfusion-spray-pilot-code"}'
    (out / "dataset-metadata.json").write_text(payload)

    rc = sync._main(["--out", str(out)])

    assert rc == 0
    kept = out / "dataset-metadata.json"
    assert kept.is_file(), "_main đã xoá mất metadata (rmtree thừa trước copy)"
    assert kept.read_text() == payload
    assert "CODE_SYNC" in capsys.readouterr().out

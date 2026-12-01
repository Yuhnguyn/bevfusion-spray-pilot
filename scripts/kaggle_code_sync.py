#!/usr/bin/env python3
"""Đóng gói code của repo thành một thư mục để upload làm Kaggle dataset.

Kernel Kaggle **không** đọc code từ repo này — nó đọc từ dataset
``nguynhuy9669/bevfusion-spray-pilot-code``. Script này dựng thư mục đó.

Vì sao phải lọc: ``data/`` là 50 GB (roadspray 18 GB, SemanticSpray 16 GB,
tar 16 GB). Đóng gói nhầm một thư mục là vượt hạn mức dataset của Kaggle và
mất hàng giờ upload. Bộ lọc mặc định loại ``data/``, ``results/``,
``.scratch/``, ``*.pth``, ``__pycache__`` — và **bắt buộc** phải có
``spray/``, ``scripts/``, ``proxy_eval/``, ``kaggle/``; thiếu thư mục nào thì
kernel chạy trên Kaggle sẽ ``ImportError`` ở dòng đầu.

``mit/bevfusion/`` KHÔNG được đóng gói (20 MB, và không được git track):
``bootstrap.clone_pin()`` git-clone repo ``mit-han-lab/bevfusion`` ở đúng pin
``da93b27`` trên chính máy Kaggle. Chỉ ``mit/PIN.md`` được giữ lại để đánh dấu
pin nào đang dùng.

Chạy::

    CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \\
        scripts/kaggle_code_sync.py --dry-run

    CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \\
        scripts/kaggle_code_sync.py --out ~/.hermes/drafts/spray-pilot/code_dataset

Marker để grep: ``CODE_SYNC files=<n> bytes=<b> out=<path>``.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

#: Thư mục bắt buộc phải có trong dataset — kernel import từ đây.
REQUIRED_DIRS = ("spray", "scripts", "proxy_eval", "kaggle")

#: Thư mục bắt buộc phải có ít nhất một ``.py`` — kernel nạp ``main.py`` từ đây.
REQUIRED_NON_EMPTY = ("spray", "scripts", "proxy_eval", "kaggle")

#: Tên thư mục bị loại ở **mọi** độ sâu.
EXCLUDED_DIR_NAMES = frozenset({
    "data", "results", "checkpoints", ".scratch", "__pycache__",
    ".git", ".venv", "venv", "env", "node_modules", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".commandcode", ".hermes", ".superpowers",
    "out", ".ipynb_checkpoints", "dist",
})

#: Đuôi file bị loại.
EXCLUDED_SUFFIXES = frozenset({
    ".pth", ".pt", ".ckpt", ".bin", ".npz", ".npy", ".pkl", ".tar",
    ".tar.gz", ".zip", ".jpg", ".jpeg", ".png", ".gif", ".mp4", ".avi",
    ".pyc", ".pyo", ".so", ".dylib", ".dll",
})

#: File bị loại theo tên chính xác.
EXCLUDED_NAMES = frozenset({".DS_Store", "PIN.md.lock"})

#: Đường dẫn **được phép** dù đuôi nằm trong danh sách loại.
#: ``mit/PIN.md`` là markdown nên không bị loại, nhưng khai báo ở đây để rõ
#: rằng ``mit/`` chỉ giữ đúng file này — repo vendor do Kaggle tự clone.
ALLOWED_MIT = "mit/PIN.md"


def is_excluded(relative: pathlib.PurePath) -> bool:
    """``True`` nếu ``relative`` không được vào dataset.

    Phải trả ``True`` cho **file** bị loại, và cho **thư mục** cần cắt cả nhánh
    (``data``, ``.git``…). ``mit`` là ngoại lệ: nó phải được **đi vào** để lấy
    ``mit/PIN.md``, nên không được coi là thư mục bị loại — chỉ các file con của
    nó bị loại (xem nhánh ``parts[0] == "mit"`` bên dưới).
    """
    if any(part in EXCLUDED_DIR_NAMES for part in relative.parts[:-1]):
        return True
    if relative.name in EXCLUDED_NAMES:
        return True
    name = relative.name
    if name.endswith(".tar.gz"):
        return True
    if relative.suffix in EXCLUDED_SUFFIXES:
        return True
    # mit/: chỉ giữ PIN.md, bỏ toàn bộ vendor tree (20 MB, Kaggle tự clone).
    # Đây là luật cho *file*; thư mục "mit" phải được đi vào.
    parts = relative.parts
    if parts and parts[0] == "mit" and len(parts) > 1:
        return str(relative) != ALLOWED_MIT
    return False


def collect(root=REPO) -> list[pathlib.Path]:
    """Đường dẫn **tương đối** của mọi file sẽ đóng gói, đã sort.

    Dùng ``os.walk`` và **cắt** thư mục bị loại ở ``dirs[:]`` chứ không lọc sau
    khi đi: ``rglob`` đi vào ``data/`` (50 GB, 112.708 file) rồi mới loại — đo
    được là treo quá 300 s. Cắt trước thì còn ~1 s.
    """
    root = pathlib.Path(root)
    keep = []
    for current, dirs, names in os.walk(root):
        here = pathlib.Path(current)
        relative_dir = here.relative_to(root)
        # Cắt tại chỗ: đừng đi vào thư mục bị loại.
        dirs[:] = sorted(d for d in dirs if not is_excluded(relative_dir / d))
        for name in sorted(names):
            relative = (relative_dir / name) if relative_dir != pathlib.Path(".") else pathlib.Path(name)
            if is_excluded(relative):
                continue
            keep.append(relative)
    return sorted(keep)


def verify(files) -> list[str]:
    """Danh sách lỗi cấu trúc. Rỗng = đóng gói được.

    Đây là cổng thật: dataset thiếu ``spray/`` thì kernel chết ngay
    ``require_code()`` với thông điệp ``CODE_STALE``, và người đọc log sẽ
    tưởng code cũ chứ không tưởng thiếu file.
    """
    problems = []
    present = {f.parts[0] for f in files if len(f.parts) > 1}
    for name in REQUIRED_DIRS:
        if name not in present:
            problems.append(f"missing required directory: {name}/")
    for name in REQUIRED_NON_EMPTY:
        has_py = any(f.parts[0] == name and f.suffix == ".py" for f in files)
        if not has_py:
            problems.append(f"required directory has no .py file: {name}/")
    if ALLOWED_MIT not in {str(f) for f in files}:
        problems.append(f"missing pin marker: {ALLOWED_MIT}")
    return problems


def total_bytes(files, root=REPO) -> int:
    root = pathlib.Path(root)
    return sum((root / f).stat().st_size for f in files)


#: File do `kaggle datasets` cần nhưng KHÔNG thuộc repo. `copy()` xoá sạch
#: thư mục đích nên phải giữ lại, nếu không mỗi lần sync xong là phải tạo lại
#: bằng tay — và quên thì `datasets version` tạo dataset MỚI thay vì version mới
#: (vì thiếu `id`, Kaggle dùng `title` làm slug).
KEEP_ON_COPY = ("dataset-metadata.json",)


def copy(files, out, root=REPO) -> pathlib.Path:
    """Chép ``files`` sang ``out``, **xoá nội dung cũ trước**. Trả ``out``.

    Phải xoá: dataset Kaggle giữ file của lần upload trước, nên một file đã xoá
    khỏi repo mà còn sót trong dataset sẽ được kernel import — lỗi im lặng đúng
    kiểu "upload không bump version".

    Ngoại lệ: ``KEEP_ON_COPY`` được đọc vào bộ nhớ trước khi xoá rồi ghi lại.
    Chúng thuộc Kaggle chứ không thuộc repo, nên ``collect()`` không bao giờ trả
    về chúng.
    """
    root = pathlib.Path(root)
    out = pathlib.Path(out)
    kept = {}
    if out.is_dir():
        for name in KEEP_ON_COPY:
            candidate = out / name
            if candidate.is_file():
                kept[name] = candidate.read_bytes()
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, payload in kept.items():
        (out / name).write_bytes(payload)
    for relative in files:
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, destination)
    return out


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", default=str(REPO / "dist" / "code_dataset"),
        help="thư mục đích (mặc định dist/code_dataset)",
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="chỉ in danh sách + tổng byte, không ghi gì")
    parser.add_argument("--limit", type=int, default=0,
                        help="chỉ in N file đầu (0 = không giới hạn)")
    parser.add_argument("--allow-missing", action="store_true",
                        help="vẫn chép dù thiếu thư mục bắt buộc (để debug)")
    args = parser.parse_args(argv)

    files = collect(REPO)
    size = total_bytes(files, REPO)

    if args.dry_run:
        shown = files if args.limit <= 0 else files[: args.limit]
        for relative in shown:
            print(f"  {relative}")
        if args.limit > 0 and len(files) > args.limit:
            print(f"  ... (+{len(files) - args.limit} more)")

    problems = verify(files)
    for problem in problems:
        print(f"CODE_SYNC_PROBLEM {problem}", flush=True)
    if problems and not args.allow_missing:
        print("CODE_SYNC_FAILED — fix the problems above", flush=True)
        return 2

    marker = "CODE_SYNC" + (" files=%d bytes=%d out=%s" % (len(files), size, args.out))
    if not args.dry_run:
        out = pathlib.Path(args.out)
        # KHÔNG rmtree ở đây: ``copy()`` đã xoá nội dung cũ **và** giữ lại
        # ``KEEP_ON_COPY``. Xoá thêm một lần nữa sẽ ném mất
        # ``dataset-metadata.json`` vừa được ``copy()`` bảo toàn — đúng lỗi đã
        # xảy ra 2026-11-30 (sync xong mất metadata ⇒ `datasets version` tạo
        # dataset mới thay vì version mới).
        copy(files, out, REPO)
        marker += " written=1"
    else:
        marker += " written=0"
    print(marker, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(_main())

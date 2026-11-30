#!/usr/bin/env python3
"""Kernel Kaggle: chuẩn bị dữ liệu nuScenes Mini (infos + scene_map + plume cache).

Một lần push sinh ra **toàn bộ** chuỗi chuẩn bị dữ liệu mà kernel train cần:

1. tìm nuScenes root trong ``/kaggle/input`` (một tầng lồng),
2. chạy vendor ``tools/create_data.py`` trong venv pin (mmcv/mmdet3d/devkit),
3. sinh ``scene_map.pkl`` (``token -> scene_token``) từ ``sample.json``,
4. chạy ``scripts/build_plume_cache.py`` để sinh plume cache.

Bốn bước, mỗi bước một marker để grep log: ``STEP n/4``, ``CREATE_DATA_OK``,
``SCENE_MAP``, ``PLUME_CACHE``/``PLUME_LEAD``, ``PREPARE_OK``. Bước nào fail
cũng in ``STEP_FAILED n/4 <chi tiết>`` và thoát — không nuốt exception.

Vì sao phải có ``scene_map``: ``nuscenes_infos_*.pkl`` do converter vendor sinh
ra **không** chứa ``scene_token`` (nó chỉ là biến cục bộ rồi bị bỏ). Không có
map thì ``PlumeState`` reset mỗi frame, mật độ plume sụp mà không có lỗi nào.

``road_z = -1.84`` là **p50 đo được** trên nuScenes Mini, **không phải** hằng số
đúng cho từng frame: Mini có nhiều cao độ (bãi đỗ, cầu), lệch tới ~1,45 m. Vì
thế kernel in ``ROAD_Z assumed=... source=mini_p50 caveat=...`` trước bước 4 và
``ROAD_Z_SUSPECT`` sau bước 4 (đếm frame ``PLUME_RAYCAST`` có ``hit=0``). Đây là
kiểm tra **báo**, không chặn.

Tầng boot (bước 2) cần mmcv/mmdet3d nên dùng ``bootstrap.py`` của ticket 10;
bước 3 và 4 chỉ cần stdlib + numpy nên chạy bằng python hệ thống của Kaggle.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import pickle
import shutil
import subprocess
import sys
import traceback

KERNEL_DIR = pathlib.Path(__file__).resolve().parent
TASK_ARGS = KERNEL_DIR / "task_args.txt"

WORK = pathlib.Path("/kaggle/working")
REPO = WORK / "repo"
SCRATCH = pathlib.Path("/root/prepare_nuscenes")
STAGING = SCRATCH / "nuscenes_root"
INPUT = pathlib.Path("/kaggle/input")

VERSION = "v1.0-mini"
EXTRA_TAG = "nuscenes"

# [ĐO] p50 cao độ mặt đường nuScenes Mini — docs/measurements/nuscenes-mini-census.md:105.
# Dòng 145 cùng file cảnh báo: phải là hằng số đo được cho từng frame, không phải
# -1,84 lấy từ doc, vì Mini có bãi đỗ/cầu. Giữ p50 làm mặc định, in caveat.
ROAD_Z_M = -1.84
ROAD_Z_CAVEAT = "per_frame_variation_up_to_1.45m"
SUBSTEPS = 5
MIN_INFOS = 300  # Mini có 404 keyframe; dưới 300 là sinh thiếu.

# ``sample.json`` nằm sâu thêm một tầng ``v1.0-mini`` dưới dataroot, nên với
# mount ``/kaggle/input/datasets/<owner>/<slug>/v1.0-mini/sample.json`` cần 4 tầng
# glob; 6 là trần an toàn. Hữu hạn, không phải đệ quy vô hạn.
MAX_SEARCH_DEPTH = 6

STEP_TOTAL = 4
STEP_LABELS = {
    1: "STEP 1/4 Tìm nuScenes root trong /kaggle/input (một tầng lồng)",
    2: "STEP 2/4 tools/create_data.py nuscenes --version v1.0-mini",
    3: "STEP 3/4 scripts/nuscenes_scene_map.py",
    4: "STEP 4/4 scripts/build_plume_cache.py",
}


def log(*parts):
    print(*parts, flush=True)


def read_task_args(path=TASK_ARGS):
    """Token từ ``task_args.txt`` — Kaggle gọi script kernel không kèm argv."""
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    tokens = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens.extend(token for token in line.split() if token)
    return tokens


def parse_args(argv):
    parser = argparse.ArgumentParser(description="prepare nuscenes infos + plume cache")
    parser.add_argument("--out", default=str(WORK / "nuscenes_prepared"))
    parser.add_argument(
        "--steps", default="1,2,3,4",
        help="các bước cần chạy, ví dụ '1,2' (mặc định '1,2,3,4')",
    )
    parser.add_argument(
        "--skip-ops", action="store_true",
        help="bỏ compile CUDA op — create_data.py không cần mmdet3d.ops",
    )
    return parser.parse_args(argv)


def parse_steps(text):
    """``'1,2'`` → ``{1, 2}``. Kiểm hợp lệ để gõ sai không im lặng bỏ bước."""
    steps = set()
    for token in str(text).replace(" ", "").split(","):
        if not token:
            continue
        try:
            number = int(token)
        except ValueError:
            raise SystemExit("--steps: %r is not an integer" % token)
        if not 1 <= number <= STEP_TOTAL:
            raise SystemExit("--steps: %d outside 1..%d" % (number, STEP_TOTAL))
        steps.add(number)
    if not steps:
        raise SystemExit("--steps: empty")
    return steps


def apply_task_args(args, argv=None):
    """Áp ``task_args.txt`` **chỉ khi** ``argv`` không tự nêu ``--out``.

    Phải kiểm ``argv`` chứ không phải ``sys.argv``: ``main(argv)`` được gọi với
    argv tường minh (test, hoặc gọi từ code khác) thì ``sys.argv`` không liên
    quan, và đọc nhầm ``sys.argv`` sẽ **ghi đè** ``--out`` mà người gọi vừa đưa.
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    if any(argument == "--out" or argument.startswith("--out=") for argument in argv):
        return args
    tokens = read_task_args()
    if not tokens:
        return args
    extra = parse_args(tokens)
    args.out = extra.out
    args.steps = extra.steps
    args.skip_ops = extra.skip_ops
    return args


def run_step(number, function):
    """Chạy một bước, in ``STEP_FAILED`` nếu nổ, không nuốt exception."""
    log("")
    log(STEP_LABELS[number])
    try:
        return function()
    except SystemExit as exc:
        log("STEP_FAILED %d/%d %s" % (number, STEP_TOTAL, exc))
        raise
    except Exception as exc:  # noqa: BLE001 - đây là cổng báo lỗi
        traceback.print_exc()
        log("STEP_FAILED %d/%d %r" % (number, STEP_TOTAL, exc))
        raise SystemExit(1)


# ------------------------------------------------------------- step 1: locate
def find_nuscenes_root(search=INPUT):
    """Dataroot chứa ``v1.0-mini/sample.json``; trả ``(root, đã_tìm)``.

    Kaggle mount dữ liệu ở nhiều độ sâu, và ``sample.json`` thật sự nằm sâu
    thêm một tầng ``v1.0-mini``::

        /kaggle/input/<slug>/v1.0-mini/sample.json                        (2)
        /kaggle/input/datasets/<owner>/<slug>/v1.0-mini/sample.json       (4)

    nên quét tới 6 tầng — vẫn là hữu hạn, không phải đệ quy vô hạn. Ứng viên chỉ
    được nhận khi ``<root>/v1.0-mini/sample.json`` có thật: devkit luôn đọc
    ``<dataroot>/<version>/*.json``, nên root nhận nhầm chỉ làm bước 2 nổ sau khi
    đã build xong venv.
    """
    candidates, seen = [], []
    for depth in range(0, MAX_SEARCH_DEPTH + 1):
        pattern = "/".join(["*"] * depth + ["sample.json"]) if depth else "sample.json"
        for sample in sorted(search.glob(pattern)):
            seen.append(str(sample))
            parent = sample.parent
            root = parent.parent if parent.name == VERSION else parent
            if (root / VERSION / "sample.json").is_file() and root not in candidates:
                candidates.append(root)
    if not candidates:
        return None, seen
    return candidates[0], seen


def link_tree(source, target):
    """Dựng cây ghi được bằng symlink tới mount read-only.

    ``create_data.py`` ghi infos và dbinfos vào ``--root-path``, mà mount Kaggle
    read-only. Symlink từng entry giữ nguyên 4,2 GB dữ liệu tại chỗ, không copy.
    """
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for entry in sorted(source.iterdir()):
        os.symlink(entry, target / entry.name)
    return target


def step_find_root(search=INPUT):
    root, seen = find_nuscenes_root(search)
    if root is None:
        log("MISSING_DATA nuscenes_root searched=%s" % (seen or "nothing under /kaggle/input"))
        raise SystemExit("MISSING_DATA nuscenes_root — no v1.0-mini/sample.json found")
    log("NUSC_ROOT %s" % root)
    log("NUSC_STAGING %s" % link_tree(root, STAGING))
    return STAGING


# ------------------------------------------------------- step 2: vendor infos
def load_bootstrap():
    """``bootstrap.py`` của ticket 10, tìm cạnh kernel hoặc trong code dataset.

    Phải nạp được **trước** khi ``extract_code()`` dựng ``REPO``, nên đường dẫn
    trong code dataset mount được quét ở nhiều độ sâu: Kaggle đã dùng cả
    ``/kaggle/input/<slug>`` lẫn ``/kaggle/input/datasets/<owner>/<slug>``.
    """
    candidates = [KERNEL_DIR / "bootstrap.py"]
    for depth in range(1, 7):
        pattern = "/".join(["*"] * depth + ["kaggle", "train_nuscenes", "bootstrap.py"])
        candidates += sorted(INPUT.glob(pattern))
    candidates.append(REPO / "kaggle" / "train_nuscenes" / "bootstrap.py")
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        raise SystemExit("bootstrap.py missing — looked in %s" % [str(item) for item in candidates])

    spec = importlib.util.spec_from_file_location("prepare_nuscenes_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.REPO = REPO
    module.WORK = WORK
    module.MIT = REPO / "mit" / "bevfusion"
    module.SCRATCH = SCRATCH / "e2e"
    module.VENV = module.SCRATCH / "env"
    module.PY = module.VENV / "bin" / "python"
    module.LOGS = module.SCRATCH / "logs"
    log("BOOTSTRAP %s" % path)
    return module


def install_devkit(bootstrap):
    """devkit + shim ``numba.errors`` — cả hai bắt buộc để ``create_data`` import.

    ``mmdet3d.datasets.nuscenes_dataset`` import ``nuscenes.utils.data_classes``
    ở top-level, còn ``mmdet3d/datasets/pipelines/utils.py`` gọi
    ``from numba.errors import ...`` trong khi numba 0.58.1 đã chuyển sang
    ``numba.core.errors``. Sửa vendor tree là phá pin, nên viết shim.
    """
    for version in ("1.1.11", "1.1.10"):
        rc, _ = bootstrap.pip_into_env(
            "nuscenes-devkit==%s" % version,
            "numpy==1.22.4",
            "opencv-python==4.8.1.78",
        )
        if rc != 0:
            log("PREPARE_DEVKIT install_failed version=%s" % version)
            continue
        probe = bootstrap.capture(
            [str(bootstrap.PY), "-c",
             "from nuscenes.utils import splits;"
             "from nuscenes.nuscenes import NuScenes;"
             "print('DEVKIT_OK val=%d' % len(splits.val))"]
        )
        if "DEVKIT_OK val=150" not in probe:
            log("PREPARE_DEVKIT verify_failed version=%s" % version)
            continue
        log("PREPARE_DEVKIT_OK version=%s" % version)
        break
    else:
        raise SystemExit("devkit — nuscenes-devkit did not install/verify")

    shim = bootstrap.VENV / "lib" / "python3.8" / "site-packages" / "numba" / "errors.py"
    if not shim.parent.is_dir():
        raise SystemExit("numba shim — %s missing" % shim.parent)
    shim.write_text(
        '"""Shim: numba moved these to numba.core.errors (numba >= 0.49)."""\n'
        "from numba.core.errors import *  # noqa: F401,F403\n",
        encoding="utf-8",
    )
    probe = bootstrap.capture(
        [str(bootstrap.PY), "-c",
         "import numba.errors, mmdet3d.datasets;"
         "print('NUMBA_SHIM_OK', numba.__version__)"]
    )
    if "NUMBA_SHIM_OK" not in probe:
        raise SystemExit("numba shim\n%s" % probe[-2000:])


def build_pinned_env(bootstrap, skip_ops=False):
    """extract code → clone pin → venv pin → toolchain → (ops) → verify → devkit.

    ``skip_ops``: ``create_data.py`` chỉ import ``mmcv``, ``mmdet3d.core.bbox``
    và ``mmdet3d.datasets`` — đo bằng ``grep`` trên ba file của vendor, không có
    ``mmdet3d.ops`` nào (``mmdet3d/__init__.py`` rỗng, ``datasets/`` không chạm
    ``ops``/``spconv``). Nên bước compile 12 CUDA op (~10 phút) là **thừa** cho
    việc sinh infos, và bỏ nó là cách rẻ nhất để thử bước 2 trước.
    """
    bootstrap.extract_code()
    os.chdir(str(REPO))
    bootstrap.clone_pin()
    bootstrap.install_env()
    toolchain = bootstrap.choose_toolchain()
    if skip_ops:
        log("OPS_SKIPPED reason=create_data_does_not_import_mmdet3d_ops")
    else:
        ops_ok, report = bootstrap.build_ops(toolchain)
        log("build report:", json.dumps(report))
        if not ops_ok:
            raise SystemExit("ops build failed")
    stack_ok, probe = bootstrap.verify_stack()
    if not stack_ok:
        raise SystemExit("stack %s" % probe[-2000:])
    install_devkit(bootstrap)


def run_create_data(bootstrap, root):
    """Sinh **infos** bằng cách gọi thẳng converter của pin.

    **Không** gọi ``tools/create_data.py`` nữa: ở pin ``da93b27`` lệnh đó chạy
    tới 90 % rồi chết ở ``create_groundtruth_database`` với
    ``KeyError: 'sample_idx'`` — ``create_gt_database.py:274`` đọc
    ``example["sample_idx"]`` nhưng ``NuScenesDataset.get_data_info``
    (``nuscenes_dataset.py:209-260``) không trả field đó (chỉ ``Custom3DDataset``
    ở ``custom_3d.py:111`` mới có). Upstream hỏng, không phải repo ta.

    ``nuscenes_converter.create_nuscenes_infos`` chính là hàm mà
    ``create_data.py:34`` gọi, và nó **chỉ** sinh infos — không chạm
    ``create_groundtruth_database``. dbinfos do ``scripts/patch_dbinfos.py``
    sinh ở bước sau.

    ``cwd`` là root, **không phải** ``mit/bevfusion``: converter cắt tiền tố
    ``os.getcwd()`` khỏi ``lidar_path``/``data_path`` (``nuscenes_converter.py:147``
    và ``:319``), nên cwd = root cho ra ``samples/LIDAR_TOP/...`` — đúng quy ước
    ``dataset_root / info["lidar_path"]`` của repo. Chạy ở cwd khác thì infos giữ
    đường dẫn tuyệt đối ``/root/...`` mà Kaggle **không** lưu, và file infos xuất
    ra thành vô dụng cho lần chạy sau.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(bootstrap.MIT)
    env["MPLBACKEND"] = "Agg"
    code = (
        "import sys;"
        "from tools.data_converter import nuscenes_converter;"
        "nuscenes_converter.create_nuscenes_infos(%r, %r, version=%r, max_sweeps=10)"
        % (str(root), EXTRA_TAG, VERSION)
    )
    rc, text = bootstrap.stream(
        [str(bootstrap.PY), "-c", code],
        cwd=root,
        env=env,
        timeout=5400,
        log_name="create_infos.log",
    )
    if rc != 0:
        raise SystemExit(
            "create_nuscenes_infos rc=%d\n%s" % (rc, "\n".join(text.splitlines()[-40:]))
        )
    return root


def run_patch_dbinfos(bootstrap, root):
    """Sinh ``dbinfos`` + ``gt_database`` bằng script của ta (không cần vendor).

    Chạy bằng ``bootstrap.PY`` — venv đã cài numpy, và script chỉ cần
    stdlib + numpy nên không phụ thuộc mmcv/mmdet3d/numba.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(bootstrap.MIT)
    env["MPLBACKEND"] = "Agg"
    infos = root / ("%s_infos_train.pkl" % EXTRA_TAG)
    if not infos.is_file():
        raise SystemExit("DBINFOS_MISSING_INFOS %s" % infos)
    cmd = [
        str(bootstrap.PY),
        str(bootstrap.REPO / "scripts" / "patch_dbinfos.py"),
        "--infos", str(infos),
        "--dataset-root", str(root),
        "--out-dir", str(root),
        "--extra-tag", EXTRA_TAG,
    ]
    rc, text = bootstrap.stream(
        cmd, cwd=root, env=env, timeout=3600, log_name="patch_dbinfos.log"
    )
    if rc != 0:
        raise SystemExit(
            "patch_dbinfos rc=%d\n%s" % (rc, "\n".join(text.splitlines()[-40:]))
        )
    return text


def count_infos(path):
    with pathlib.Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    infos = payload["infos"] if isinstance(payload, dict) else payload
    return len(infos)


def step_create_data(staging, out, skip_ops=False):
    bootstrap = load_bootstrap()
    build_pinned_env(bootstrap, skip_ops=skip_ops)
    out.mkdir(parents=True, exist_ok=True)
    run_create_data(bootstrap, staging)

    produced = staging / ("%s_infos_train.pkl" % EXTRA_TAG)
    if not produced.is_file():
        raise SystemExit("create_data wrote no %s" % produced)
    infos_path = out / produced.name
    shutil.copy2(produced, infos_path)
    val_path = staging / ("%s_infos_val.pkl" % EXTRA_TAG)
    if val_path.is_file():
        shutil.copy2(val_path, out / val_path.name)

    # dbinfos + gt_database: vendor hỏng ở pin này, sinh bằng script của ta.
    run_patch_dbinfos(bootstrap, staging)

    # ``ObjectPaste`` dựng ``DataBaseSampler`` từ dbinfos **và** đọc từng file
    # điểm trong ``<extra_tag>_gt_database/``. Copy cả hai, nếu không dbinfos
    # trỏ tới thư mục không tồn tại ở chỗ kernel train tìm.
    dbinfos = staging / ("%s_dbinfos_train.pkl" % EXTRA_TAG)
    gt_database = staging / ("%s_gt_database" % EXTRA_TAG)
    dbinfos_path = out / dbinfos.name
    if not dbinfos.is_file():
        raise SystemExit(
            "DBINFOS_MISSING %s — patch_dbinfos không sinh ra file; "
            "ObjectPaste sẽ nổ ở epoch 0 nếu chạy tiếp" % dbinfos
        )
    shutil.copy2(dbinfos, dbinfos_path)
    if not gt_database.is_dir():
        raise SystemExit("DBINFOS_MISSING_GT_DB %s" % gt_database)
    target = out / gt_database.name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(gt_database, target)

    infos = count_infos(infos_path)
    log(
        "CREATE_DATA_OK infos=%d dbinfos=%s size=%d"
        % (infos, dbinfos_path, dbinfos_path.stat().st_size)
    )
    if infos <= MIN_INFOS:
        raise SystemExit(
            "infos=%d is not > %d — create_data produced too few Mini keyframes"
            % (infos, MIN_INFOS)
        )
    return infos_path


# -------------------------------------------------------- step 3: scene_map
def step_scene_map(staging, infos_path, out):
    scene_map_path = out / "scene_map.pkl"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    rc, text = run(
        [
            sys.executable,
            str(REPO / "scripts" / "nuscenes_scene_map.py"),
            "--dataroot", str(staging),
            "--out", str(scene_map_path),
            "--infos", str(infos_path),
        ],
        cwd=REPO,
        env=env,
    )
    if rc != 0:
        raise SystemExit("scene_map rc=%d\n%s" % (rc, "\n".join(text.splitlines()[-30:])))

    with scene_map_path.open("rb") as handle:
        scene_map = pickle.load(handle)
    scenes = len(set(scene_map.values()))
    if scenes <= 1:
        raise SystemExit(
            "scene_map has %d scene(s) — wrong join key, plume would collapse" % scenes
        )
    return scene_map_path, scene_map


# ------------------------------------------------------ step 4: plume cache
def run(command, cwd=None, env=None):
    """Chạy xong mới trả output — cần đọc marker số học của bước 4."""
    log("$ " + " ".join(str(part) for part in command))
    done = subprocess.run(
        [str(part) for part in command],
        cwd=None if cwd is None else str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in done.stdout.splitlines():
        print(line, flush=True)
    return done.returncode, done.stdout


def parse_marker(text, name):
    """``key=value`` của dòng marker ``name`` **cuối cùng** trong ``text``.

    ``build_plume_cache`` in ``PLUME_CACHE``/``PLUME_LEAD`` đúng một lần mỗi
    lần chạy, nhưng đọc dòng cuối cùng thì chịu được log bị nối thêm.
    """
    for line in reversed(text.splitlines()):
        if line.startswith(name + " "):
            return parse_fields(line)
    return {}


def parse_fields(line):
    """``key=value`` của một dòng marker (``PLUME_CACHE ...``, ``PLUME_RAYCAST ...``)."""
    fields = {}
    for token in line.split()[1:]:
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return fields


def step_plume_cache(staging, infos_path, scene_map_path, out):
    cache_path = out / "plume_cache" / ("%s_train.npz" % EXTRA_TAG)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    rc, text = run(
        [
            sys.executable,
            str(REPO / "scripts" / "build_plume_cache.py"),
            "--infos", str(infos_path),
            "--dataset-root", str(staging),
            "--out", str(cache_path),
            "--box-convention", "nuscenes",
            "--scene-map", str(scene_map_path),
            "--road-z-m", str(ROAD_Z_M),
            "--substeps", str(SUBSTEPS),
        ],
        cwd=REPO,
        env=env,
    )
    if rc != 0:
        raise SystemExit("plume cache rc=%d\n%s" % (rc, "\n".join(text.splitlines()[-40:])))

    summary = parse_marker(text, "PLUME_CACHE")
    lead = parse_marker(text, "PLUME_LEAD")
    if not summary:
        raise SystemExit("plume cache printed no PLUME_CACHE marker")
    tokens = int(summary.get("tokens", 0))
    points = int(summary.get("points", 0))
    empty = int(summary.get("empty", 0))
    if tokens == 0 or empty == tokens:
        raise SystemExit(
            "every cached frame is empty (empty=%d tokens=%d) — plume cannot be "
            "generated; PLUME_LEAD %s (no_box high means Mini has no lead vehicle "
            "close enough)" % (empty, tokens, lead)
        )

    # ``road_z`` sai cho một scene ⇒ tia cả frame không chạm cụm nào. Chỉ báo,
    # không chặn: -1,84 là p50, một phần frame có mặt đường khác.
    cast = [parse_fields(line) for line in text.splitlines()
            if line.startswith("PLUME_RAYCAST ")]
    zero_hit = sum(1 for fields in cast if fields.get("hit") == "0")
    log("ROAD_Z_SUSPECT frames_zero_hit=%d/%d" % (zero_hit, len(cast)))
    return cache_path, {"tokens": tokens, "points": points, "empty": empty, "lead": lead}


def main(argv=None, search=None, staging_override=None):
    """``search``/``staging_override`` chỉ để test — trên Kaggle dùng mặc định."""
    argv = sys.argv[1:] if argv is None else list(argv)
    args = apply_task_args(parse_args(argv), argv)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    steps = parse_steps(args.steps)
    log(
        "PREPARE_ARGS out=%s version=%s road_z=%s steps=%s skip_ops=%d"
        % (out, VERSION, ROAD_Z_M, ",".join(str(s) for s in sorted(steps)), args.skip_ops)
    )

    # Bước 1 luôn chạy: nó rẻ (symlink) và mọi bước sau cần ``staging``.
    if staging_override is None:
        staging = run_step(1, lambda: step_find_root(INPUT if search is None else search))
    else:
        staging = pathlib.Path(staging_override)
        log("STEP 1/4 skipped — staging=%s" % staging)

    infos_path = out / ("%s_infos_train.pkl" % EXTRA_TAG)
    scene_map_path = out / "scene_map.pkl"
    scene_map = None

    if 2 in steps:
        infos_path = run_step(
            2, lambda: step_create_data(staging, out, skip_ops=args.skip_ops)
        )
    elif 3 in steps or 4 in steps:
        # Chạy bước 3/4 mà không sinh lại infos: phải có sẵn từ lần trước.
        if not infos_path.is_file():
            raise SystemExit(
                "STEP_NEEDS_INFOS %s missing — run --steps=1,2 first" % infos_path
            )
        log("REUSE_INFOS %s" % infos_path)

    if 3 in steps:
        scene_map_path, scene_map = run_step(
            3, lambda: step_scene_map(staging, infos_path, out)
        )
    elif 4 in steps:
        if not scene_map_path.is_file():
            raise SystemExit(
                "STEP_NEEDS_SCENE_MAP %s missing — run --steps=1,2,3 first"
                % scene_map_path
            )
        scene_map = pickle.load(scene_map_path.open("rb"))
        log("REUSE_SCENE_MAP %s scenes=%d" % (scene_map_path, len(set(scene_map.values()))))

    if 4 in steps:
        log(
            "ROAD_Z assumed=%s source=mini_p50 caveat=%s"
            % (ROAD_Z_M, ROAD_Z_CAVEAT)
        )
        cache_path, summary = run_step(
            4, lambda: step_plume_cache(staging, infos_path, scene_map_path, out)
        )
    else:
        summary = None
        cache_path = None

    log("")
    if summary is None:
        log(
            "PREPARE_PARTIAL steps=%s infos=%s scene_map=%s out=%s"
            % (
                ",".join(str(s) for s in sorted(steps)),
                count_infos(infos_path) if infos_path.is_file() else "missing",
                "present" if scene_map_path.is_file() else "missing",
                out,
            )
        )
        return 0

    log(
        "PREPARE_OK infos=%d cache_tokens=%d cache_points=%d empty=%d out=%s"
        % (
            count_infos(infos_path),
            summary["tokens"],
            summary["points"],
            summary["empty"],
            out,
        )
    )
    log(
        "PREPARE_PATHS infos=%s scene_map=%s scenes=%d cache=%s"
        % (
            infos_path,
            scene_map_path,
            len(set(scene_map.values())) if scene_map else 0,
            cache_path,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        log("STEP_FAILED unhandled")
        sys.exit(1)

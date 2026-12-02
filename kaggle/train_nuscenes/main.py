#!/usr/bin/env python3
"""Kernel Kaggle train **một** arm (A hoặc B) cho nuScenes theo ``TRAIN_SPEC``.

Bootstrap (extract code dataset / clone đúng pin / venv Python 3.8 / CUDA
toolchain / build ops / verify stack) **không viết lại ở đây**: nó là
``bootstrap.py`` nằm cạnh file này — bản copy có ghi xuất xứ từ
``kaggle/e2e/main.py`` của dataset ``sspp-gate-c-code``.

Hai tầng chạy, vì hai thứ khác nhau cần hai môi trường khác nhau:

1. **tầng boot** (python hệ thống của Kaggle, không cần mmcv): đọc
   ``task_args.txt``, extract code dataset, clone đúng pin, kiểm checkpoint và
   dữ liệu, rồi dựng venv pin. Mọi thứ "có thật hay không" phải fail ở đây,
   **trước** 25 phút build.
2. **tầng train** (chạy lại chính file này bằng ``venv/bin/python``): dựng
   config arm → model → dataloader, rồi ``--dry-run`` (một batch, in số điểm)
   hoặc vòng train thật.

Marker để grep trong log:

* ``AB_INFO arm=<A|B> steps=<n> batch=<n> lr=<x> plume_cache=<path|none> n_tokens=<k>``
* ``AB_STEP ... n_points_min=<n> n_points_max=<n>`` mỗi ``--log-every`` bước
* ``AB_TRAIN_OK arm=<X> steps=<n> ckpt=<path> size=<bytes>``
* ``DRY_RUN_OK ...`` / ``DRY_RUN_SYNTHETIC ...``
* ``MISSING_DATA <tên> <đường dẫn>`` cho từng thứ thiếu, rồi ``SystemExit(2)``
* ``CODE_STALE <chi tiết>`` khi code dataset là bản cũ, thiếu ``spray.ab_config``
* ``AB_CACHE ... empty=<e>``; chỉ ``e == tokens`` (toàn bộ rỗng) mới
  ``SystemExit`` — cache hỏng thì plume không vào được model. ``0 < e < tokens``
  là **bình thường** trên Mini: phần lớn frame là đường trống, không có xe chạy
  trước trong 50 m nên không có gì để bơm. Đo được: 180/323 frame rỗng (2026-11-30)
* ``AB_POWER plume_frames=<k>/<n> ratio=<r>`` — arm B nhận augmentation trên bao
  nhiêu phần trăm frame. Con số này phải vào báo cáo: ``r`` thấp nghĩa là công
  suất thí nghiệm thấp, **không** phải thí nghiệm sai
* ``AB_PLUME_COVERAGE steps=<n> batches_partial=<k> ratio=<r>`` — cùng thông tin
  nhưng đo trong lúc train, theo batch

Đây là kernel **một arm**: phép so sánh A/B là so hai lần push (cùng seed, cùng
ngân sách — ``TRAIN_SPEC``). Bằng chứng "plume vào được model" nằm trong lần chạy
này: ``AB_POWER`` cho biết bao nhiêu frame có plume thật, và ``AB_STEP`` in số
điểm plume của batch đầu tiên để đối chiếu với lần push của arm kia.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import pathlib
import pickle
import subprocess
import sys
import time
import traceback

KERNEL_DIR = pathlib.Path(__file__).resolve().parent
TASK_ARGS = KERNEL_DIR / "task_args.txt"
BOOTSTRAP_PATH = KERNEL_DIR / "bootstrap.py"

WORK = pathlib.Path("/kaggle/working")
REPO = WORK / "repo"

# [ĐO] 2026-11-19 trên data/lidar-only-det.pth (baseline LiDAR-only đã publish).
# Bản fusion là 163.715.701 byte; load nhầm bản đó với strict=False thì model
# nửa khởi tạo mà không báo gì.
CHECKPOINT_BYTES = 33362653
CHECKPOINT_NAMES = (
    "checkpoints/lidar-only-det.pth",
    "data/lidar-only-det.pth",
    "lidar-only-det.pth",
)

# Schedule/optimizer là của ``spray.ab_config.TRAIN_SPEC``; chỉ những khoá này
# được kernel tiêu thụ. Khoá lạ ⇒ lần đổi spec không tới được vòng train.
CONSUMED_SPEC_KEYS = (
    "seed",
    "max_iters",
    "eval_every",
    "optimizer",
    "lr",
    "weight_decay",
    "grad_clip",
    "warmup_iters",
    "batch_size",
)


def log(*parts):
    print(*parts, flush=True)


# --------------------------------------------------------------------- args
def read_task_args(path=TASK_ARGS):
    """Token từ ``task_args.txt``.

    Kaggle khởi động script kernel **không có argv**, và script kernel không
    đặt được biến môi trường, nên cây source được push là kênh duy nhất.

    NHƯNG Kaggle **chỉ** upload ``code_file`` (``main.py``) vào ``/kaggle/src/``
    — ``task_args.txt`` đi cùng thư mục trong repo nhưng không được push, y hệt
    ``bootstrap.py``. Đã nổ thật ở kernel v17/v18: ``--smoke`` trong file
    không bao giờ tới được vòng train, nên ``--smoke`` chạy 33 bước rồi chết
    ``loss=nan`` thay vì dừng ở bước 2.

    ``task_args.txt`` **có** trong dataset ``bevfusion-spray-pilot-code``
    (``kaggle/train_nuscenes/task_args.txt``), nên quét ``/kaggle/input`` với
    nhiều độ sâu như ``load_bootstrap`` đã làm.
    """
    candidates = [pathlib.Path(path)]
    for depth in range(1, 7):
        for layout in (
            ["kaggle", "train_nuscenes", "task_args.txt"],
            ["repo", "kaggle", "train_nuscenes", "task_args.txt"],
        ):
            pattern = "/".join(["*"] * depth + layout)
            candidates += sorted(pathlib.Path("/kaggle/input").glob(pattern))

    text = None
    for candidate in candidates:
        try:
            text = candidate.read_text(encoding="utf-8")
            break
        except (FileNotFoundError, NotADirectoryError, OSError):
            continue
    if text is None:
        return []
    tokens = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens.extend(token for token in line.split() if token)
    return tokens


def parse_args(argv):
    parser = argparse.ArgumentParser(description="train one A/B arm on Kaggle")
    parser.add_argument("--arm", choices=("A", "B"), default="B")
    parser.add_argument("--max-iters", type=int, default=None,
                        help="phải bằng TRAIN_SPEC['max_iters']")
    parser.add_argument("--seed", type=int, default=None,
                        help="phải bằng TRAIN_SPEC['seed']")
    parser.add_argument("--out", default=str(WORK / "arm.pth"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="chạy thật 2 iteration (forward+backward+optimizer) rồi thoát",
    )
    parser.add_argument("--stage", choices=("boot", "train"), default="boot")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--ann-file", default=None)
    parser.add_argument("--plume-cache", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false",
        help=(
            "tắt AMP. Mặc định BẬT: chain config có `fp16` "
            "(configs/default.yaml:20) nên dây chính thức của vendor chạy "
            "Fp16OptimizerHook (mmdet3d/apis/train.py:75-86). Tắt đi thì "
            "activation giữ float32, VRAM gấp đôi — kernel v16 OOM vì thế."
        ),
    )
    parser.set_defaults(amp=True)
    return parser.parse_args(argv)


def apply_task_args(args):
    """Đọc ``task_args.txt`` khi Kaggle gọi không kèm argv."""
    if "--stage" in sys.argv:
        return args
    tokens = read_task_args()
    if not tokens:
        return args
    extra = parse_args(tokens)
    for name in ("arm", "max_iters", "seed", "out", "log_every", "workers",
                 "data_root", "ann_file", "plume_cache", "checkpoint"):
        if getattr(extra, name, None) is not None:
            setattr(args, name, getattr(extra, name))
    args.dry_run = args.dry_run or extra.dry_run
    args.smoke = getattr(args, "smoke", False) or extra.smoke
    return args


# ----------------------------------------------------------------- boot tier
def load_bootstrap(path=None):
    """Nạp ``bootstrap.py``, quét ``/kaggle/input`` nếu nó không nằm cạnh ``main.py``.

    Kaggle **chỉ** upload ``code_file`` (``main.py``) vào ``/kaggle/src/`` —
    ``bootstrap.py`` đi cùng thư mục trong repo nhưng **không** được push, nên
    ``KERNEL_DIR / "bootstrap.py"`` không tồn tại trên Kaggle. Đã nổ thật:

        FileNotFoundError: '/kaggle/src/bootstrap.py'
        AB_FAILED step=unhandled

    Bản ``bootstrap.py`` thì **có** trong dataset ``bevfusion-spray-pilot-code``
    (``kaggle/train_nuscenes/bootstrap.py``), nên quét ``/kaggle/input`` như
    ``kaggle/prepare_nuscenes/main.py:224-231`` đã làm. Độ sâu mount khác nhau
    giữa các lần Kaggle đổi layout, nên thử 1..6 tầng thay vì đoán một đường.
    """
    if path is not None:
        candidates = [pathlib.Path(path)]
    else:
        candidates = [BOOTSTRAP_PATH]
        for depth in range(1, 7):
            for layout in (
                ["kaggle", "train_nuscenes", "bootstrap.py"],
                ["repo", "kaggle", "train_nuscenes", "bootstrap.py"],
            ):
                pattern = "/".join(["*"] * depth + layout)
                candidates += sorted(pathlib.Path("/kaggle/input").glob(pattern))
        candidates.append(REPO / "kaggle" / "train_nuscenes" / "bootstrap.py")

    found = next((item for item in candidates if item.is_file()), None)
    if found is None:
        raise SystemExit(
            "AB_FAILED bootstrap missing — looked in %s"
            % [str(item) for item in candidates]
        )
    log("BOOTSTRAP %s" % found)

    spec = importlib.util.spec_from_file_location("train_nuscenes_bootstrap", found)
    if spec is None or spec.loader is None:
        raise SystemExit("AB_FAILED bootstrap unloadable: %s" % found)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch_bootstrap(bootstrap):
    """Trỏ bootstrap vào đường dẫn của kernel này (mặc định đã gần đúng)."""
    bootstrap.REPO = REPO
    bootstrap.WORK = WORK
    bootstrap.MIT = REPO / "mit" / "bevfusion"
    bootstrap.SCRATCH = pathlib.Path("/root/bevfusion_train")
    bootstrap.VENV = bootstrap.SCRATCH / "env"
    bootstrap.PY = bootstrap.VENV / "bin" / "python"
    bootstrap.LOGS = bootstrap.SCRATCH / "logs"
    return bootstrap


def require_code(repo=REPO):
    """Fail ngay nếu code dataset là bản cũ (bẫy "upload không bump version")."""
    module = repo / "spray" / "ab_config.py"
    if not module.is_file():
        raise SystemExit(
            "CODE_STALE %s missing — code dataset is an old build; "
            "re-upload bevfusion-spray-pilot-code" % module
        )
    text = module.read_text(encoding="utf-8")
    for symbol in ("TRAIN_SPEC", "PLUME_STEP", "def build_cfg"):
        if symbol not in text:
            raise SystemExit(
                "CODE_STALE %s lacks %r — code dataset is stale" % (module, symbol)
            )


def resolve_checkpoint(explicit, repo=REPO):
    """Đường dẫn checkpoint, **đã** kiểm đúng số byte trước khi ai đó load.

    Checkpoint sống trong dataset ``sspp-gate-c-code`` (như cổng C), không phải
    trong cây repo của dataset ``bevfusion-spray-pilot-code``, nên ngoài ``repo``
    còn quét ``/kaggle/input`` — hai dataset đều được mount.
    """
    candidates = [pathlib.Path(explicit)] if explicit else []
    candidates += [repo / name for name in CHECKPOINT_NAMES]
    found = next((path for path in candidates if path.is_file()), None)
    if found is None:
        for candidate in sorted(pathlib.Path("/kaggle/input").rglob("lidar-only-det.pth")):
            found = candidate
            break
    if found is None:
        raise SystemExit(
            "MISSING_DATA checkpoint %s\n"
            "one dataset must ship lidar-only-det.pth" % (explicit or repo / CHECKPOINT_NAMES[0])
        )
    size = found.stat().st_size
    if size != CHECKPOINT_BYTES:
        raise SystemExit(
            "AB_FAILED checkpoint_size %s size=%d expected=%d\n"
            "the fusion checkpoint is %d bytes; loading it with strict=False "
            "leaves the model half-initialised"
            % (found, size, CHECKPOINT_BYTES, 163715701)
        )
    log("AB_CHECKPOINT %s size=%d" % (found, size))
    return found


def data_paths(args, repo=REPO):
    """``ann_file`` / ``data_root`` / đường dẫn cache, theo config vendor.

    Bốn artifact của bước prepare (``nuscenes_infos_train.pkl``, ``dbinfos``,
    ``scene_map.pkl``, ``plume_cache/``) nằm trong **output của kernel prepare**,
    không nằm trong cây repo. Kernel này khai báo kernel đó ở ``kernel_sources``,
    nên Kaggle mount nó dưới ``/kaggle/input/<slug>/``. Vì vậy ngoài ``repo``
    phải quét ``/kaggle/input`` — cùng lý do với ``resolve_checkpoint``.

    Quét theo tên file cụ thể chứ không theo thư mục: ``/kaggle/input`` còn chứa
    nuScenes gốc (``v1.0-mini/``) và code dataset, nên ``rglob("nuscenes_*")``
    sẽ bắt nhầm. Điều kiện là file infos phải **nằm cạnh** ``dbinfos`` — hai thứ
    đó luôn được sinh cùng một lần chạy prepare.
    """
    from spray.ab_config import DEFAULT_CACHE_PATH  # numpy+yaml, không cần mmcv

    def prepared_dirs():
        """Thư mục có cả infos train lẫn dbinfos, ưu tiên ``repo/data``."""
        for base in (repo / "data" / "nuscenes", pathlib.Path("/kaggle/input")):
            if not base.is_dir():
                continue
            for infos in sorted(base.rglob("nuscenes_infos_train.pkl")):
                directory = infos.parent
                if (directory / "nuscenes_dbinfos_train.pkl").is_file():
                    yield directory

    if args.data_root:
        root = pathlib.Path(args.data_root)
    elif args.ann_file:
        root = pathlib.Path(args.ann_file).parent
    else:
        root = next(prepared_dirs(), repo / "data" / "nuscenes")

    # nuScenes gốc: thư mục **chứa** ``samples/LIDAR_TOP/``. Khác prepared dir
    # — cái sau chứa infos/dbinfos/cache do kernel prepare sinh ra. Tìm bằng
    # chính file ``.bin`` đầu tiên, vì layout mount của Kaggle đổi giữa các lần
    # (``/kaggle/input/<slug>/`` vs ``/kaggle/input/datasets/<owner>/<slug>/``)
    # và dataset nuScenes-mini trên Kaggle bọc thêm tầng tên riêng.
    raw_root = None
    for base in (pathlib.Path("/kaggle/input"), repo / "data"):
        if not base.is_dir():
            continue
        hit = next(iter(sorted(base.rglob("samples/LIDAR_TOP/*.bin"))), None)
        if hit is not None:
            # hit = <nuscenes_root>/samples/LIDAR_TOP/x.bin ⇒ lên 3 tầng
            raw_root = hit.parent.parent.parent
            break
    if raw_root is None:
        raw_root = root
    log("AB_RAW_ROOT %s" % raw_root)

    ann = pathlib.Path(args.ann_file) if args.ann_file else root / "nuscenes_infos_train.pkl"
    if args.plume_cache:
        cache = pathlib.Path(args.plume_cache)
    else:
        # Cache đi kèm thư mục prepared; ``DEFAULT_CACHE_PATH`` chỉ là mặc định
        # trong repo, dùng khi không tìm thấy bản mount từ kernel prepare.
        mounted = root / "plume_cache" / "nuscenes_train.npz"
        cache = mounted if mounted.is_file() else repo / DEFAULT_CACHE_PATH
    return root, ann, cache, raw_root


def preflight_infos(ann_file, sample=0, check_cams=None):
    """Kiểm **mọi** đường dẫn file mà dataloader sẽ mở, trước khi vào dataloader.

    Vì sao cần: mỗi lần chạy thật trên Kaggle tốn ~10 phút build môi trường rồi
    chết ở đường dẫn đầu tiên sai — và chỉ lộ một lỗi mỗi lượt. Đã mất 4 lượt
    cho cùng một lớp lỗi:

        v4/v6  ObjectPaste → dbinfos              'data/nuscenes/...'
        v7     LoadPointsFromFile → lidar_path     (vá xong)
               LoadPointsFromMultiSweeps → sweep   'sweeps/LIDAR_TOP/...'

    Vendor **không** join ``dataset_root`` vào bất kỳ đường dẫn file nào
    (``nuscenes_dataset.py:214`` cho keyframe, ``loading.py:209`` cho sweep), nên
    mọi đường dẫn phải tuyệt đối đúng trên máy đang chạy.

    **Phải gọi SAU ``absolutise_lidar_paths``**, trên file đã vá. Kernel v9 gọi
    trước bản vá nên báo hỏng 323/323 lidar, 3150 sweep, 1938 cams rồi tự chặn —
    dù chính lượt đó đã vá được 3473 đường dẫn. Đo thật, đừng đoán thứ tự.

    ``check_cams``: ``None`` = tự suy từ pipeline (chỉ kiểm ảnh khi có bước
    ``LoadMultiViewImageFromFiles``). ``mini_lidar`` không có bước đó, nên 1938
    ảnh của Mini — vốn không tồn tại trên mount — không phải lỗi.

    ``sample`` > 0 giới hạn số info để kiểm (dùng khi infos lớn).
    """
    payload = pickle.load(open(ann_file, "rb"))
    infos = payload["infos"] if isinstance(payload, dict) else payload
    if sample:
        infos = infos[:sample]

    if check_cams is None:
        # Chỉ kiểm ảnh khi pipeline thật sự có bước đọc ảnh. ``mini_lidar`` bỏ
        # hết bước ảnh, mà Mini chỉ có 4 file maps/*.png — 1938 đường dẫn
        # ``cams`` trong infos trỏ tới ảnh KHÔNG được mount. Chặn vì chúng là
        # sai: arm A lẫn arm B đều không đọc.
        try:
            from spray.ab_config import load_base_pipeline

            check_cams = any(
                step["type"] == "LoadMultiViewImageFromFiles"
                for step in load_base_pipeline()
            )
        except Exception:  # không có mmcv ⇒ suy luận thất bại, kiểm cho chắc
            check_cams = True

    kinds = ["lidar_path", "sweeps"] + (["cams"] if check_cams else [])
    checked = {kind: 0 for kind in kinds}
    missing = {kind: [] for kind in kinds}

    def note(kind, text):
        if not text:
            missing[kind].append("<empty>")
            return
        checked[kind] += 1
        if not pathlib.Path(text).is_file():
            missing[kind].append(text)

    for info in infos:
        note("lidar_path", str(info.get("lidar_path", "")))
        for sweep in info.get("sweeps") or ():
            note("sweeps", str(sweep.get("data_path", "")))
        if check_cams:
            for camera in (info.get("cams") or {}).values():
                note("cams", str(camera.get("data_path", "")))

    log(
        "AB_PREFLIGHT infos=%d %s cams_checked=%s"
        % (
            len(infos),
            " ".join("%s=%d" % (kind, checked[kind]) for kind in kinds),
            check_cams,
        )
    )
    problems = []
    for kind in kinds:
        bad = missing[kind]
        if not bad:
            continue
        log(
            "AB_PREFLIGHT_MISSING kind=%s n=%d first=%s"
            % (kind, len(bad), bad[0][:140])
        )
        problems.append((kind, bad))
    if not problems:
        log("AB_PREFLIGHT_OK every file path in infos exists")
    return problems


def missing_data(args, root, ann, cache):
    """Danh sách ``(tên, đường dẫn)`` còn thiếu — in hết, không dừng ở cái đầu.

    Hai asset ngoài ``ann_file``/``data_root`` cũng được kiểm vì chúng chỉ nổ
    **bên trong** dataloader, đúng kiểu lỗi muộn mà ``--dry-run`` sinh ra để
    tránh: ``ObjectPaste`` dựng ``DataBaseSampler`` từ ``dbinfos`` ngay lúc
    build transform, và ``LoadBEVSegmentation`` dựng ``NuScenesMap``.

    ``dbinfos``/``maps`` chỉ bắt buộc khi pipeline vendor có bước tương ứng;
    config nào bỏ hai bước đó thì không cần.
    """
    from spray.ab_config import load_base_pipeline

    missing = []
    if not pathlib.Path(ann).is_file():
        missing.append(("ann_file", ann))
    if not pathlib.Path(root).is_dir():
        missing.append(("data_root", root))
    if args.arm == "B" and not pathlib.Path(cache).is_file():
        missing.append(("plume_cache", cache))

    step_types = {step["type"] for step in load_base_pipeline()}
    if "ObjectPaste" in step_types:
        dbinfos = pathlib.Path(root) / "nuscenes_dbinfos_train.pkl"
        if not dbinfos.is_file():
            missing.append(("dbinfos", dbinfos))
    if "LoadBEVSegmentation" in step_types:
        maps = pathlib.Path(root) / "maps"
        if not maps.is_dir():
            missing.append(("maps", maps))
    return missing


def check_plume_cache(args, ann, cache):
    """``PlumeCache.get`` cho **mọi** token của dataset; đếm token rỗng.

    Token rỗng nghĩa là frame đó không có plume, tức là arm B = arm A trên frame
    ấy. Trên Mini chuyện này là **bình thường**: 180/323 frame không có xe chạy
    trước trong 50 m nên không có gì để bơm. Vì thế ``empty > 0`` **không** phải
    điều kiện dừng — chỉ ``empty == tokens`` mới là (cache hỏng hoàn toàn).

    Cái phải báo là **tỉ lệ**: bao nhiêu phần trăm frame thật sự nhận
    augmentation. Con số đó quyết định công suất thí nghiệm, và phải vào báo cáo.
    """
    if args.arm != "B":
        return {"tokens": 0, "in_cache": 0, "empty": 0, "path": "none"}
    if not pathlib.Path(ann).is_file() or not pathlib.Path(cache).is_file():
        return {"tokens": 0, "in_cache": 0, "empty": 0, "path": str(cache)}

    sys.path.insert(0, str(REPO))
    from spray.plume_cache_transform import PlumeCache

    with pathlib.Path(ann).open("rb") as handle:
        payload = pickle.load(handle)
    infos = payload["infos"] if isinstance(payload, dict) else payload
    tokens = [str(info["token"]) for info in infos]

    table = PlumeCache(cache)
    empty, in_cache = 0, 0
    for token in tokens:
        try:
            points = table.get(token)  # noqa: F841 — get() raise là điều đang kiểm
        except KeyError:
            empty += 1
            continue
        in_cache += 1
        if points.size == 0:
            empty += 1
    report = {"tokens": len(tokens), "in_cache": in_cache, "empty": empty,
              "path": str(cache)}
    log("AB_CACHE path=%s tokens=%d in_cache=%d empty=%d"
        % (report["path"], report["tokens"], report["in_cache"], report["empty"]))
    return report


def spec_and_report(args):
    """In ``AB_INFO`` và ép CLI khớp ``TRAIN_SPEC`` (không hard-code lại số)."""
    from spray.ab_config import TRAIN_SPEC

    unknown = sorted(set(TRAIN_SPEC) - set(CONSUMED_SPEC_KEYS))
    if unknown:
        raise SystemExit(
            "AB_FAILED spec_keys %s — kernel does not consume them; update "
            "CONSUMED_SPEC_KEYS when TRAIN_SPEC grows" % unknown
        )
    if args.max_iters is not None and args.max_iters != TRAIN_SPEC["max_iters"]:
        raise SystemExit(
            "AB_FAILED spec_drift max_iters cli=%d spec=%d"
            % (args.max_iters, TRAIN_SPEC["max_iters"])
        )
    if args.seed is not None and args.seed != TRAIN_SPEC["seed"]:
        raise SystemExit(
            "AB_FAILED spec_drift seed cli=%d spec=%d"
            % (args.seed, TRAIN_SPEC["seed"])
        )
    return TRAIN_SPEC


def install_train_extras(bootstrap):
    """Hai thứ chuỗi của cổng C không cần nhưng train cần — đã trả giá rồi.

    1. ``nuscenes-devkit``: ``mmdet3d.datasets.nuscenes_dataset`` import
       ``nuscenes.utils.data_classes`` ở top-level, nên thiếu nó thì
       ``import mmdet3d.datasets`` nổ ngay.
    2. ``numba.errors``: ``da93b27`` gọi ``from numba.errors import ...`` còn
       numba 0.58.1 đã chuyển sang ``numba.core.errors``. Sửa vendor tree là
       phá pin, nên viết shim một dòng vào site-packages của venv.

    numpy/opencv giữ pin: devkit khai báo numpy lỏng, để resolver nâng cấp sẽ
    phá cặp torch 1.10 / numba 0.58.1.
    """
    for version in ("1.1.11", "1.1.10"):
        rc, _ = bootstrap.pip_into_env(
            "nuscenes-devkit==%s" % version,
            "numpy==1.22.4",
            "opencv-python==4.8.1.78",
        )
        if rc != 0:
            log("AB_DEVKIT install_failed version=%s" % version)
            continue
        probe = bootstrap.capture(
            [str(bootstrap.PY), "-c",
             "from nuscenes.utils import splits;"
             "from nuscenes.nuscenes import NuScenes;"
             "print('DEVKIT_OK val=%d' % len(splits.val))"]
        )
        log(probe[-2000:])
        if "DEVKIT_OK val=150" not in probe:
            log("AB_DEVKIT verify_failed version=%s" % version)
            continue
        log("AB_DEVKIT_OK version=%s" % version)
        break
    else:
        raise SystemExit("AB_FAILED devkit — nuscenes-devkit did not install/verify")

    shim = bootstrap.VENV / "lib" / "python3.8" / "site-packages" / "numba" / "errors.py"
    if not shim.parent.is_dir():
        raise SystemExit("AB_FAILED numba_shim — %s missing" % shim.parent)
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
    log(probe[-2000:])
    if "NUMBA_SHIM_OK" not in probe:
        raise SystemExit("AB_FAILED numba_shim\n%s" % probe[-2000:])


def boot(args):
    started = time.time()
    bootstrap = patch_bootstrap(load_bootstrap())
    log("AB_BOOT stage=boot repo=%s scratch=%s" % (REPO, bootstrap.SCRATCH))

    bootstrap.extract_code()
    # PHẢI sau extract_code: REPO = /kaggle/working/repo chưa tồn tại trước đó,
    # mà `sys.path.insert` không kiểm tra thư mục có thật — chèn sớm thì entry
    # vô dụng và `import spray` nổ. Đã nổ thật trên kernel v3:
    #   File "/kaggle/src/script.py", line 265, in data_paths
    #   ModuleNotFoundError: No module named 'spray'
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    require_code()
    # Cấu hình vendor tham chiếu ``mit/bevfusion/...`` bằng đường dẫn tương đối,
    # nên ``spray.ab_config.load_base_pipeline`` chỉ đúng khi cwd là REPO.
    os.chdir(str(REPO))
    bootstrap.clone_pin()
    checkpoint = resolve_checkpoint(args.checkpoint)

    root, ann, cache, raw_root = data_paths(args)
    spec = spec_and_report(args)
    missing = missing_data(args, root, ann, cache)
    for name, path in missing:
        log("MISSING_DATA %s %s" % (name, path))
    if missing and not args.dry_run:
        raise SystemExit(2)

    report = check_plume_cache(args, ann, cache)
    log(
        "AB_INFO arm=%s steps=%d batch=%d lr=%g plume_cache=%s n_tokens=%d"
        % (
            args.arm,
            spec["max_iters"],
            spec["batch_size"],
            spec["lr"],
            report["path"] if args.arm == "B" else "none",
            report["tokens"],
        )
    )
    log(
        "AB_SPEC seed=%d optimizer=%s weight_decay=%g grad_clip=%g warmup=%d "
        "eval=deferred reason=no_val_loader"
        % (
            spec["seed"],
            spec["optimizer"],
            spec["weight_decay"],
            spec["grad_clip"],
            spec["warmup_iters"],
        )
    )
    if not args.dry_run and report["tokens"] > 0 and report["empty"] == report["tokens"]:
        raise SystemExit(
            "AB_CACHE_ALL_EMPTY tokens=%d — every frame has an empty plume; "
            "cache is broken, not merely sparse" % report["tokens"]
        )
    if report["tokens"]:
        plume_frames = report["tokens"] - report["empty"]
        log(
            "AB_POWER plume_frames=%d/%d ratio=%.3f — arm B receives augmentation "
            "on this share of frames; the rest are arm A by construction"
            % (plume_frames, report["tokens"], plume_frames / report["tokens"])
        )

    bootstrap.install_env()
    toolchain = bootstrap.choose_toolchain()
    ops_ok, ops_report = bootstrap.build_ops(toolchain)
    log("build report:", json.dumps(ops_report))
    if not ops_ok:
        raise SystemExit("AB_FAILED ops build")
    stack_ok, probe = bootstrap.verify_stack()
    if not stack_ok:
        raise SystemExit("AB_FAILED stack %s" % probe[-2000:])
    install_train_extras(bootstrap)

    argv = [
        str(bootstrap.PY),
        str(pathlib.Path(__file__).resolve()),
        "--stage", "train",
        "--arm", args.arm,
        "--out", args.out,
        "--log-every", str(args.log_every),
        "--workers", str(args.workers),
        "--checkpoint", str(checkpoint),
        "--data-root", str(root),
        "--ann-file", str(ann),
    ]
    # Mọi cờ mang NGỮ NGHĨA THÍ NGHIỆM phải được chuyển sang tiến trình con.
    # Bản trước bỏ sót, nên kernel v17 log `AB_INFO arm=B steps=2000` và chạy
    # tới bước 9 dù `task_args.txt` có `--smoke`:
    #
    #   - `--smoke`   ⇒ mất, tiến trình con chạy total_iters = max_iters = 2000
    #   - `--max-iters`, `--seed` ⇒ mất, tiến trình con dùng default của
    #     TRAIN_SPEC, nên `task_args.txt` ghi gì cũng không tới được vòng lặp
    #   - `--no-amp` ⇒ mất
    #
    # `apply_task_args` còn bị chặn sớm bởi `if "--stage" in sys.argv: return`
    # (dòng 151), nên tiến trình con KHÔNG tự đọc lại task_args.txt để bù.
    if args.smoke:
        argv.append("--smoke")
    if args.dry_run:
        argv.append("--dry-run")
    if args.max_iters is not None:
        argv += ["--max-iters", str(args.max_iters)]
    if args.seed is not None:
        argv += ["--seed", str(args.seed)]
    if not getattr(args, "amp", True):
        argv.append("--no-amp")
    if args.arm == "B":
        argv += ["--plume-cache", str(cache)]

    log("AB_BOOT re-exec in pinned venv (elapsed_s=%.0f)" % (time.time() - started))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    rc = subprocess.call(argv, cwd=str(REPO), env=env)
    if rc != 0:
        raise SystemExit("AB_FAILED train_stage rc=%d" % rc)
    return 0


# ---------------------------------------------------------------- train tier
def load_config(config_name="mini_lidar"):
    """Chuỗi config, resolve ``${...}`` như ``scripts/sspp_infer.py``.

    Dùng lại resolver đã chạy thật ở cổng C thay vì viết lại: file trong
    ``configs/`` là fragment, ``mmcv.Config.fromfile`` đọc lẻ sẽ sai.

    ``mini_lidar`` chứ không ``model0``: leaf này kế thừa **nguyên** chain
    ``model0`` (model, optimizer, point_cloud_range, voxel_size đều giống hệt —
    đo rồi, xem test) rồi ghi đè phần nuScenes Mini không có:

        train pipeline  17 -> 12 bước   (bỏ LoadMultiViewImageFromFiles,
                                          ImageAug3D, LoadBEVSegmentation,
                                          ImageNormalize, GridMask)
        val   pipeline  11 ->  5 bước
        modality.use_camera         true -> false

    Đây là điều kiện để chạy được, không phải lựa chọn thẩm mỹ: checkpoint
    ``lidar-only-det.pth`` có 0 key ``encoders.camera``, và Mini chỉ có 4
    ``maps/*.png`` (không có ``maps/expansion/*.json`` mà
    ``LoadBEVSegmentation`` cần). Bản trước của kernel dùng ``model0`` nên
    pipeline train sẽ chết ở ``LoadMultiViewImageFromFiles`` (bước 0) — đúng
    như ``configs/mini_lidar.yaml`` đã ghi.

    Model KHÔNG đổi: ``encoders.camera`` là ``None`` ở cả hai chain, nên
    checkpoint vẫn load khít (kernel v4 log: ``AB_MODEL params=174 missing=0``).
    """
    import copy

    from mmcv import ConfigDict
    from scripts.sspp_infer import load_config as resolve

    cfg, chain = resolve(config_name)

    def to_config_dict(node):
        if isinstance(node, dict):
            return ConfigDict((key, to_config_dict(value)) for key, value in node.items())
        if isinstance(node, list):
            return [to_config_dict(value) for value in node]
        return node

    return to_config_dict(copy.deepcopy(cfg)), chain


def build_arm_model(cfg, checkpoint, device):
    """Model của chain checkpoint, load đủ tham số (không chấp nhận nửa vời)."""
    import torch
    from mmdet3d.models import build_model

    model = build_model(cfg["model"])
    ckpt = torch.load(str(checkpoint), map_location="cpu")
    state = ckpt.get("state_dict", ckpt.get("model", ckpt))
    if all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}

    result = model.load_state_dict(state, strict=False)

    def parameter_like(key):
        return not (key.startswith("_") or key.endswith("num_batches_tracked"))

    missing = sorted(key for key in result.missing_keys if parameter_like(key))
    unexpected = sorted(key for key in result.unexpected_keys if parameter_like(key))
    log("AB_MODEL params=%d missing=%d unexpected=%d"
        % (sum(1 for _ in model.parameters()), len(missing), len(unexpected)))
    if missing or unexpected:
        raise SystemExit(
            "AB_FAILED checkpoint_mismatch missing=%s unexpected=%s"
            % (missing[:8], unexpected[:8])
        )
    model.to(device)
    return model


def pipeline_types(pipeline):
    return [step["type"] for step in pipeline]


def build_dataset_config(cfg, arm, args, cache):
    """``data.train.dataset`` của config, pipeline = đúng arm này.

    Điều quan trọng đã đo: ``build_cfg(arm)`` trả pipeline **đã resolve hết**
    ``${...}``, không phải nguyên văn YAML. ``load_base_pipeline()`` gọi
    ``scripts.sspp_infer.load_config`` (dòng 51) nên mọi interpolation đã chạy
    với ``dataset_root`` mặc định của vendor:

        ObjectPaste.db_sampler.dataset_root = 'data/nuscenes/'
        ObjectPaste.db_sampler.info_path    = 'data/nuscenes/nuscenes_dbinfos_train.pkl'
        '${' in info_path                   = False

    Vì thế ``_resolve`` lần nữa là **no-op**, và mọi cách đặt ``namespace`` đều
    vô hiệu — đã nổ thật trên kernel v4 và v6 (cùng một lỗi, vì bản vá v4 chỉ
    đổi namespace chứ không ghi đè giá trị đã resolve):

        FileNotFoundError: ObjectPaste: DataBaseSampler:
        'data/nuscenes/nuscenes_dbinfos_train.pkl'

    Cách đúng: **ghi đè trực tiếp** những khoá đã thành literal. Những gì còn
    ``${`` thì resolve nốt (dự phòng khi leaf sau này khai lại bằng tham chiếu),
    nhưng không dựa vào nó.

    Vẫn giữ ``_resolve`` để xử lý trường hợp còn sót — rẻ và vô hại khi không
    còn gì để làm.
    """
    from scripts.sspp_infer import _resolve, _wrap
    from spray.ab_config import build_cfg

    arm_cfg = build_cfg(arm, cache_path=str(cache))
    root = str(args.data_root)
    # YAML vendor nối CHUỖI (`${dataset_root + "nuscenes_dbinfos_train.pkl"}`,
    # configs/nuscenes/default.yaml:85), không dùng os.path.join ⇒ cần "/" cuối.
    rooted = root if root.endswith(os.sep) else root + os.sep

    namespace = copy.deepcopy(cfg)
    namespace["dataset_root"] = rooted
    pipeline = _resolve(arm_cfg["train_pipeline"], _wrap(namespace))

    # Ghi đè các khoá đã resolve sẵn thành literal — đây là bản vá thật.
    patched = 0
    for step in pipeline:
        if step.get("type") != "ObjectPaste":
            continue
        db = step.get("db_sampler") or {}
        if "dataset_root" in db:
            db["dataset_root"] = rooted
            patched += 1
        if "info_path" in db:
            db["info_path"] = rooted + "nuscenes_dbinfos_train.pkl"
            patched += 1
    if patched:
        log("AB_DBSAMPLER patched=%d dataset_root=%s" % (patched, rooted))

    dataset_cfg = copy.deepcopy(cfg["data"]["train"]["dataset"])
    dataset_cfg["ann_file"] = str(args.ann_file)
    dataset_cfg["dataset_root"] = rooted
    dataset_cfg["pipeline"] = pipeline
    dataset_cfg["test_mode"] = False
    return dataset_cfg, pipeline


def absolutise_lidar_paths(infos_path, raw_root, out_path=None):
    """Trả bản infos đã trỏ ``lidar_path`` **và** ``sweeps[].data_path`` về máy này.

    Vendor phiên bản này **không** join ``dataset_root`` vào đường dẫn file:

    - keyframe: ``NuScenesDataset.get_data_info`` copy thẳng
      ``lidar_path=info["lidar_path"]`` (``nuscenes_dataset.py:214``), rồi
      ``LoadPointsFromFile`` mở đúng chuỗi đó (``loading.py:392``).
    - sweep: ``LoadPointsFromMultiSweeps`` gọi
      ``self._load_points(sweep["data_path"])`` (``loading.py:209``) — cùng
      cách, không join gì.

    Nên cả hai phải là đường dẫn **tuyệt đối đúng trên máy đang chạy**.

    Đo được trên output kernel prepare (2026-11-30, 323 info):

        lidar_path  = '/root/prepare_nuscenes/nuscenes_root/samples/LIDAR_TOP/n015-...bin'
                      323/323 tuyệt đối, nhưng /root/prepare_nuscenes/ chỉ tồn
                      tại trong kernel prepare
        sweeps[].data_path = 'sweeps/LIDAR_TOP/n015-...bin'   (TƯƠNG ĐỐI)

    Kernel v7 nổ đúng ở sweeps, sau khi ``lidar_path`` đã vá xong:

        FileNotFoundError: file "sweeps/LIDAR_TOP/n015-...pcd.bin" does not exist

    Nên **không** được bỏ qua đường dẫn tuyệt đối, và **không** được chỉ xử lý
    ``lidar_path``. Cách làm: nhận diện qua đuôi ``samples/LIDAR_TOP/`` hoặc
    ``sweeps/LIDAR_TOP/``, ghép lại theo ``raw_root``; nếu bản ghép không tồn
    tại thì thử biến thể ``samples`` ↔ ``sweeps``, vì tên thư mục khác nhau
    giữa hai bản converter.

    Trả ``(path, n_changed)``. Ghi ra ``out_path`` vì ``/kaggle/input`` chỉ đọc.
    """
    payload = pickle.load(open(infos_path, "rb"))
    wrapped = isinstance(payload, dict)
    infos = payload["infos"] if wrapped else payload
    raw = pathlib.Path(raw_root)
    changed = 0

    def relocate(current):
        """Đổi một đường dẫn cũ sang ``raw_root`` của máy này, hoặc None.

        Thử nguyên chuỗi trước (trường hợp thường), rồi mới thử ``sweeps`` ↔
        ``samples``: hai bản converter đặt sweep ở chỗ khác nhau, và log v7 cho
        thấy ``sweeps/LIDAR_TOP/...`` nhưng ``lidar_path`` keyframe lại nằm
        dưới ``samples/LIDAR_TOP/`` — nên cả hai tên đều tồn tại trên đĩa và
        chỉ cần thử đúng cái nào có.
        """
        if not current:
            return None
        variants = [current]
        if "sweeps/LIDAR_TOP/" in current:
            variants.append(current.replace("sweeps/LIDAR_TOP/", "samples/LIDAR_TOP/", 1))
        elif "samples/LIDAR_TOP/" in current:
            variants.append(current.replace("samples/LIDAR_TOP/", "sweeps/LIDAR_TOP/", 1))
        for text in variants:
            for marker in ("samples/LIDAR_TOP/", "sweeps/LIDAR_TOP/"):
                index = text.find(marker)
                if index < 0:
                    continue
                candidate = raw / text[index:]
                if candidate.is_file():
                    return str(candidate) if str(candidate) != current else None
        return None

    for info in infos:
        moved = relocate(str(info.get("lidar_path", "")).strip())
        if moved is not None:
            info["lidar_path"] = moved
            changed += 1
        for sweep in info.get("sweeps") or ():
            moved = relocate(str(sweep.get("data_path", "")).strip())
            if moved is not None:
                sweep["data_path"] = moved
                changed += 1
    if not changed:
        return infos_path, 0
    out = pathlib.Path(out_path) if out_path else pathlib.Path(
        "/kaggle/working/nuscenes_infos_train_abs.pkl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as handle:
        pickle.dump(payload if wrapped else infos, handle)
    return out, changed


def tokens_in_batch(metas):
    """Token của từng mẫu. ``metas`` là DataContainer (list dict) sau collate."""
    data = getattr(metas, "data", metas)
    flat = []
    for entry in data:
        flat.extend(entry if isinstance(entry, list) else [entry])
    return [str(item["token"]) for item in flat if isinstance(item, dict) and "token" in item]


def _unwrap(value):
    """Bóc ``mmcv.DataContainer`` (collate bọc list tensor vào ``.data``)."""
    return getattr(value, "data", value)


def point_counts(points):
    """Số điểm từng mẫu, chịu được DataContainer / list lồng / tensor stack.

    Đo 2026-12-02 (kernel v14): sau ``collate_fn``, ``batch["points"]`` không
    phải ``list[tensor]`` mà là **list lồng** — ``mmcv.parallel.collate`` bọc
    mỗi mẫu thành ``DC`` rồi gom tiếp, nên duyệt một tầng là chưa đủ:

        AttributeError: 'list' object has no attribute 'shape'
          main.py:911  counts.append(int(tensor.shape[-2]))

    Bản cũ chỉ bóc một tầng (``getattr(item, "tensor", item)`` rồi
    ``_unwrap``), đủ cho ``--smoke`` chạy synthetic nhưng không đủ cho
    dataloader thật. Duyệt đệ quy tới khi gặp tensor.
    """
    import torch

    counts = []

    def walk(node):
        node = getattr(node, "tensor", node)
        node = getattr(node, "data", node)
        if isinstance(node, torch.Tensor):
            # ``(..., N, C)`` sau stack: số điểm là chiều áp chót.
            counts.append(int(node.shape[-2]) if node.dim() >= 2 else int(node.shape[0]))
            return
        if isinstance(node, (list, tuple)):
            for child in node:
                walk(child)

    walk(points)
    return counts


def synthetic_batch(spec_cfg, device, n_points=40000):
    """Batch tổng hợp đúng shape khi chưa có dữ liệu nuScenes."""
    import torch

    pcr = spec_cfg["point_cloud_range"]
    points = torch.rand(n_points, 5, device=device, dtype=torch.float32)
    points[:, 0] = points[:, 0] * (pcr[3] - pcr[0]) + pcr[0]
    points[:, 1] = points[:, 1] * (pcr[4] - pcr[1]) + pcr[1]
    points[:, 2] = points[:, 2] * (pcr[5] - pcr[2]) + pcr[2]
    points[:, 3] = 0.5
    points[:, 4] = 0.0
    return points


def dry_run(args, cfg, model, dataset, cache):
    """Một batch → số điểm vào model. Có dữ liệu thì thật, không thì tổng hợp."""
    import torch
    from mmdet3d.core.bbox import LiDARInstance3DBoxes

    device = torch.device("cuda")
    model.eval()
    if dataset is not None:
        batch = next(iter(build_loader(dataset, args, shuffle=False)))
        points = _unwrap(batch["points"])
        tokens = tokens_in_batch(batch.get("metas"))
        counts = point_counts(points)
        injected = [int(cache.get(token).shape[0]) for token in tokens] if cache else []
        marker = "DRY_RUN_OK"
        source = "dataset"
    else:
        synthetic = synthetic_batch(cfg, device)
        points = [synthetic]
        tokens, injected = [], []
        counts = [int(synthetic.shape[0])]
        marker = "DRY_RUN_SYNTHETIC"
        source = "synthetic"

    import mmdet3d.datasets  # noqa: F401 - nạp registry PIPELINES
    import spray.plume_cache_transform  # noqa: F401 - đăng ký PlumeCacheTransform
    from mmdet.datasets.builder import PIPELINES

    if args.arm == "B":
        if "PlumeCacheTransform" not in PIPELINES:
            raise SystemExit(
                "AB_FAILED plume_not_registered — PlumeCacheTransform is missing "
                "from mmdet PIPELINES, so arm B would train without plume"
            )

    with torch.no_grad():
        feature = model.extract_lidar_features([item.to(device) for item in points])
    log(
        "AB_FEATURE shape=%s finite=%s"
        % (list(feature.shape), bool(torch.isfinite(feature).all()))
    )
    log(
        "AB_STEP arm=%s i=1 n_points_min=%d n_points_max=%d n_points_sum=%d "
        "plume_points=%s source=%s"
        % (args.arm, min(counts), max(counts), sum(counts),
           sum(injected) if injected else "n/a", source)
    )
    log(
        "%s arm=%s n_points=%d pipeline_steps=%d tokens=%d"
        % (marker, args.arm, sum(counts), len(pipeline_types(cfg["train_pipeline"])),
           len(tokens))
    )
    return 0


def build_loader(dataset, args, shuffle):
    from mmdet3d.datasets import build_dataloader

    return build_dataloader(
        dataset,
        samples_per_gpu=dataset.spec["batch_size"] if hasattr(dataset, "spec") else 4,
        workers_per_gpu=args.workers,
        dist=False,
        shuffle=shuffle,
        seed=dataset.spec["seed"] if hasattr(dataset, "spec") else 0,
    )


def loss_terms(losses):
    """Lan toả head trả ``loss/object/loss_*``; cộng nhầm cả tổng lẫn phần là sai."""
    import torch

    keys = ["loss"] if "loss" in losses else sorted(
        name for name in losses if "loss" in name
    )
    return [losses[name] for name in keys if torch.is_tensor(losses[name])]


def install_loss_diagnostics(model, log_fn):
    """Bọc loss module của head ``object`` để log INPUT khi output nan.

    Kernel v19 chỉ ra đúng term nhưng chưa đủ để biết vì sao:

        AB_FAILED non_finite step=17 loss=nan
        terms=[layer_-1_loss_bbox=1.8538, layer_-1_loss_cls=nan,
               loss_heatmap=1.1974]

    ``loss_bbox`` (L1) và ``loss_heatmap`` (GaussianFocal) hữu hạn, chỉ
    ``loss_cls`` (``FocalLoss(use_sigmoid=True, gamma=2, alpha=0.25)`` —
    ``configs/nuscenes/det/transfusion/default.yaml:64-70``) nan.

    Hai nghi phạm, phép đo này phân biệt được ngay trong một vòng GPU:

    (a) **fp16 tràn sigmoid.** ``float16`` có spacing 0,000977 tại 1,0, nên
        ``sigmoid(logit)`` làm tròn thành đúng 1,0 khi logit ≳ 10 (đo được:
        logit=10 → sigmoid_fp32=0.99995 → fp16=1.0). Khi đó ``log(1-p) = -inf``
        và focal loss thành nan.

    (b) **dữ liệu/logic.** Logit vẫn nhỏ, input hữu hạn.

    Log ``sigmoid_eq1`` (bao nhiêu phần tử sigmoid ra đúng 1,0 sau khi cast về
    fp16) và ``input_max``. Nếu ``sigmoid_eq1 > 0`` và ``input_max ≥ 10`` thì
    đúng là (a).
    """
    import torch

    # ``model.heads`` là ``nn.ModuleDict`` (``bevfusion.py:64``), KHÔNG phải
    # dict thường — nó không có ``.get()``. Kernel v20 chết ở đúng dòng này:
    #
    #   File "/kaggle/src/script.py", line 1108, in install_loss_diagnostics
    #     head = getattr(model, "heads", {}).get("object") if hasattr(...)
    #   AttributeError: 'ModuleDict' object has no attribute 'get'
    #
    # ``ModuleDict.__getitem__`` ném ``KeyError``, và nhánh ``__getattr__`` của
    # ``nn.Module`` cũng ném ``AttributeError`` cho thuộc tính lạ, nên phải
    # kiểm bằng ``"object" in heads`` trước.
    heads = getattr(model, "heads", None)
    if heads is None or "object" not in heads:
        return
    head = heads["object"]
    if head is None:
        return
    budget = {"left": 6}

    for attr in ("loss_cls", "loss_heatmap", "loss_bbox"):
        module = getattr(head, attr, None)
        if module is None:
            continue
        original = module.forward

        def make(orig, name):
            def forward(*args, **kwargs):
                out = orig(*args, **kwargs)
                if budget["left"] <= 0:
                    return out
                try:
                    if bool(torch.isfinite(out).all()):
                        return out
                except Exception:
                    return out
                budget["left"] -= 1

                pred = args[0] if args else kwargs.get("pred")
                target = args[1] if len(args) > 1 else kwargs.get("target")
                weight = args[2] if len(args) > 2 else kwargs.get("weight")
                avg_factor = kwargs.get("avg_factor")
                parts = []
                if isinstance(pred, torch.Tensor):
                    raw = pred.detach().float()
                    parts.append("pred_shape=%s" % (tuple(pred.shape),))
                    parts.append(
                        "pred_min=%.6g pred_max=%.6g pred_nonfinite=%d"
                        % (float(raw.min()), float(raw.max()),
                           int((~torch.isfinite(raw)).sum()))
                    )
                    sig = raw.sigmoid()
                    sig16 = sig.half().float()
                    parts.append("sigmoid_fp16_eq1=%d/%d"
                                 % (int((sig16 >= 1.0).sum()), sig16.numel()))
                if isinstance(target, torch.Tensor):
                    tg = target.detach().float()
                    parts.append("target_shape=%s" % (tuple(target.shape),))
                    parts.append(
                        "target_min=%.6g target_max=%.6g target_nonfinite=%d"
                        % (float(tg.min()), float(tg.max()),
                           int((~torch.isfinite(tg)).sum()))
                    )
                if isinstance(weight, torch.Tensor):
                    wt = weight.detach().float()
                    parts.append("weight_min=%.6g weight_max=%.6g"
                                 % (float(wt.min()), float(wt.max())))
                parts.append("avg_factor=%r" % (avg_factor,))
                log_fn("AB_LOSS_NAN fn=%s out=%r %s" % (name, float(out), " ".join(parts)))

                # PHEP DO QUYET DINH: chay lai DUNG loss do o float32, ngoai
                # autocast, tren CUNG tensor.
                #   fp32 huu han  => loi la PRECISION (fp16/autocast)
                #   fp32 van nan  => loi la DU LIEU/LOGIC, khong lien quan AMP
                try:
                    with torch.cuda.amp.autocast(enabled=False):
                        # CHỈ cast tensor float. `target` của FocalLoss là
                        # nhãn int64: cast sang float làm nó rơi vào nhánh py
                        # `F.one_hot(target, ...)` và ném
                        # `AssertionError` (rỗng) — đúng như log v22:
                        #   AB_LOSS_NAN_RETRY fn=loss_cls error=AssertionError:
                        def _f32(a):
                            if isinstance(a, torch.Tensor) and a.is_floating_point():
                                return a.float()
                            return a

                        arguments = [_f32(a) for a in args]
                        kwargs32 = {k: _f32(v) for k, v in kwargs.items()}
                        try:
                            reference = orig(*arguments, **kwargs32)
                        except AssertionError as inner:
                            # Kernel CUDA assert input.size(1)==weight.size(0);
                            # trên CPU đi nhánh py và cần target đúng dtype.
                            reference = orig(*args, **kwargs)
                            log_fn("AB_LOSS_NAN_RETRY fn=%s path=cpu_py_fallback" % name)
                            raise inner
                    verdict = "FINITE" if bool(torch.isfinite(reference).all()) else "NAN"
                    log_fn("AB_LOSS_NAN_RETRY fn=%s fp32=%r verdict=%s"
                           % (name, float(reference), verdict))
                except AssertionError:
                    log_fn("AB_LOSS_NAN_RETRY fn=%s note=assert_kernel_vs_py_path" % name)
                except Exception as exc:  # noqa: BLE001 — chan doan, khong duoc chet
                    log_fn("AB_LOSS_NAN_RETRY fn=%s error=%s: %s"
                           % (name, type(exc).__name__, exc))
                return out

            return forward

        module.forward = make(original, attr)


def train(args, spec, cfg, model, loader, arm_cfg, cache, device):
    import torch
    from mmcv.parallel import scatter

    model.train()
    # Bọc loss module TRƯỚC vòng lặp: khi một term thành nan, log input của nó
    # (xem install_loss_diagnostics — kernel v19 chỉ nói được term NÀO nan,
    # không nói được VÌ SAO).
    install_loss_diagnostics(model, log)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise SystemExit("AB_FAILED optimizer — arm %s has no trainable parameter" % args.arm)
    optimizer = torch.optim.AdamW(
        params, lr=spec["lr"], weight_decay=spec["weight_decay"]
    )
    if spec["warmup_iters"]:
        raise SystemExit(
            "AB_FAILED warmup — TRAIN_SPEC['warmup_iters']=%d but this kernel "
            "implements no warmup; implement it before changing the spec"
            % spec["warmup_iters"]
        )

    # AMP: config có `fp16` thì vendor bật `Fp16OptimizerHook`. Kernel v16 chết
    # CUDA OOM vì không bật — xem ghi chú ở `loss.backward()` phía dưới.
    # Ở torch 1.10 (T4 image), `torch.cuda.amp.GradScaler` có `enabled` và
    # `torch.cuda.amp.autocast` nhận `enabled` từ torch 1.10 trở lên.
    amp_enabled = bool(args.amp) and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled) if amp_enabled else None
    # Bật cờ fp16_enabled cho MỌI module — điều kiện để `@force_fp32` của vendor
    # thực sự chạy. Không có bước này thì `TransFusionHead.loss` (đã trang bị
    # @force_fp32 ở transfusion.py:587) trả về ngay đường fp16, và
    # `sigmoid_focal_loss` của mmcv sinh nan vì `(half)FLT_MIN` underflow = 0
    # ⇒ `log(max(p, 0)) = log(0) = -inf` khi logit < -16.6355.
    #
    # Phải gọi TRƯỚC khi model.train() chạy iteration đầu, và chỉ một lần.
    if scaler is not None:
        try:
            from mmcv.runner import wrap_fp16_model

            wrap_fp16_model(model)
            log("AB_AMP wrapped=wrap_fp16_model fp16_enabled=True")
        except Exception as exc:  # noqa: BLE001 — thiếu mmcv thì báo rõ
            log("AB_AMP wrap_failed=%s: %s" % (type(exc).__name__, exc))
    log("AB_AMP enabled=%s fp16_cfg=%s" % (amp_enabled, cfg.get("fp16") is not None))

    device_index = torch.cuda.current_device()
    torch.cuda.reset_peak_memory_stats()
    iterator = iter(loader)
    done = 0
    # ``--smoke``: 2 iteration là đủ để đi hết đường ống mà 10 lượt kernel vừa
    # rồi không đi hết — dataloader → transform → model forward → loss →
    # backward → clip → optimizer.step. Lỗi ``np.asarray(BasePoints)`` chỉ lộ ra
    # ở đây, không lộ ở ``--dry-run`` (chỉ forward, không backward).
    # ``--smoke``: 2 iteration đủ để đi hết đường ống (dataloader → transform →
    # forward → loss → backward → clip → optimizer.step), nhưng KHÔNG đủ để lộ
    # nan: kernel v18 chạy 32 bước hữu hạn rồi mới nổ ``loss=nan`` ở bước 33.
    # Với 2 bước, một lỗi kiểu "gradient tràn sau ~30 bước" sẽ luôn đi qua.
    # Đặt 40 để vượt ngưỡng đã quan sát, vẫn rẻ (2,05 s/bước ⇒ ~82 s).
    SMOKE_ITERS = 40
    total_iters = SMOKE_ITERS if args.smoke else spec["max_iters"]
    if args.smoke:
        log(
            "AB_SMOKE begin iters=%d arm=%s batch=%d — sẽ thoát, KHÔNG lưu checkpoint"
            % (total_iters, args.arm, spec["batch_size"])
        )
    # Đếm độ phủ plume trong lúc train: ``empty > 0`` KHÔNG phải lỗi trên Mini
    # (phần lớn frame là đường trống), nhưng người đọc kết quả phải biết arm B
    # thực sự nhận augmentation trên bao nhiêu phần trăm batch.
    plume_steps = 0
    plume_partial = 0
    plume_points_seen = 0
    plume_frames_hit = 0
    plume_frames_total = 0
    for step in range(total_iters):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        tokens = tokens_in_batch(batch.get("metas"))
        counts = point_counts(batch["points"])
        injected = None
        if args.arm == "B" and cache is not None:
            injected = [int(cache.get(token).shape[0]) for token in tokens]
            # Frame không có plume là **hợp lệ**: Mini phần lớn là đường trống,
            # không có xe chạy trước trong 50 m nên không có gì để bơm.
            #
            # Guard "cả batch rỗng ⇒ fail" là SAI về mặt xác suất và đã nổ ở
            # kernel v17 bước 9. Đo được `AB_POWER plume_frames=143/323`
            # ⇒ 180/323 = 55,7 % frame rỗng, nên
            #
            #     P(cả 4 frame trong batch đều rỗng) = 0,557^4 ≈ 9,6 %
            #
            # tức cứ ~10 batch lại có một batch rỗng hoàn toàn — chuyện bình
            # thường của Mini, không phải cache hỏng. Guard đúng phải là guard
            # TÍCH LUỸ: nếu đã xem đủ nhiều frame mà chưa từng thấy plume nào
            # thì mới kết luận đường ống hỏng.
            empty_in_batch = sum(1 for value in injected if value == 0)
            plume_steps += 1
            plume_frames_total += len(injected)
            plume_frames_hit += len(injected) - empty_in_batch
            if empty_in_batch:
                plume_partial += 1
            plume_points_seen += sum(injected)
            if plume_frames_total >= 100 and plume_frames_hit == 0:
                raise SystemExit(
                    "AB_FAILED plume_dead step=%d frames_total=%d frames_hit=0 — "
                    "đã xem %d frame mà không frame nào có plume; cache hoặc "
                    "PlumeCacheTransform hỏng (AB_POWER kỳ vọng ~44%% frame có plume)"
                    % (step + 1, plume_frames_total, plume_frames_total)
                )

        batch = scatter(batch, [device_index])[0]
        started = time.perf_counter()
        # ``BEVFusion.forward`` (mit/bevfusion/mmdet3d/models/fusion_models/
        # bevfusion.py:149-165) khai báo CỨNG 8 tham số camera, không có default:
        #
        #     def forward(self, img, points, camera2ego, lidar2ego, lidar2camera,
        #                 lidar2image, camera_intrinsics, img_aug_matrix,
        #                 lidar_aug_matrix, metas, ...)
        #
        # nhưng chúng chỉ được dùng trong nhánh ``if sensor == "camera"``
        # (dòng 168-180). Với ``encoders.camera = None`` (mini_lidar), vòng lặp
        # ``for sensor in self.encoders`` chỉ thấy ``"lidar"`` nên 8 giá trị đó
        # không bao giờ bị đọc — nhưng vẫn phải truyền, nếu không Python báo:
        #
        #     TypeError: forward() missing 7 required positional arguments:
        #     'img', 'camera2ego', 'lidar2ego', 'lidar2camera', 'lidar2image',
        #     'camera_intrinsics', and 'img_aug_matrix'
        #       main.py:1092  losses = model(return_loss=True, **batch)
        #
        # ``scripts/sspp_infer.py:745-756`` đã giải đúng bài này từ trước bằng
        # cách truyền ``None`` tường minh — chép lại y hệt để hai đường suy luận
        # dùng chung một hợp đồng.
        camera_args = {
            "img": None,
            "camera2ego": None,
            "lidar2ego": None,
            "lidar2camera": None,
            "lidar2image": None,
            "camera_intrinsics": None,
            "img_aug_matrix": None,
            # `lidar_aug_matrix` cũng là tham số BẮT BUỘC của forward (dòng 159)
            # và cũng không có trong pipeline lidar-only — vendor sinh nó ở
            # `GlobalRotScaleTrans`/`RandomFlip3D` khi có camera. Đo: không có
            # key này trong infos lẫn trong results sau pipeline.
            "lidar_aug_matrix": None,
        }
        for key, value in camera_args.items():
            # Chỉ điền khi pipeline không sinh ra (không có bước camera nào).
            # Nếu có thì tôn trọng giá trị thật từ dataloader.
            if key not in batch:
                batch[key] = value
        with torch.cuda.amp.autocast(enabled=bool(scaler is not None)):
            losses = model(return_loss=True, **batch)
        terms = loss_terms(losses)
        if not terms:
            raise SystemExit(
                "AB_FAILED no_loss step=%d keys=%s" % (step + 1, sorted(losses))
            )
        loss = sum(terms)
        if not torch.isfinite(loss):
            # Kernel v18: ``AB_FAILED non_finite step=33 loss=nan``. 32 bước đầu
            # chạy bình thường (loss 5,64 → giảm), nên đây là nan PHÁT SINH
            # trong forward/backward chứ không phải dữ liệu hỏng từ đầu.
            #
            # Đã kiểm trên artifact thật và loại trừ:
            #   - infos: 323/323 frame đều có box trong point_cloud_range
            #     (min 4, p50 23, max 152), 0 box suy biến/không hữu hạn
            #   - dbinfos: 14 024 box, 0 box dim<=0 hoặc không hữu hạn
            #
            # Còn lại hai nghi phạm cần log mới phân biệt được:
            #   (a) một term riêng lẻ thành nan/inf (vd heatmap loss khi một
            #       class không có box dương nào trong batch)
            #   (b) gradient nổ dù loss hữu hạn ⇒ AMP scaler phải bỏ bước
            #
            # In từng term + grad_norm để lượt sau đọc log là biết ngay, không
            # phải đoán thêm một vòng GPU nữa.
            detail = ", ".join(
                "%s=%r" % (name, float(value)) for name, value in zip(
                    sorted(losses), [float(v) for v in terms]
                )
            )
            raise SystemExit(
                "AB_FAILED non_finite step=%d loss=%r terms=[%s] — 32 bước đầu "
                "hữu hạn, nên nan phát sinh trong batch này chứ không phải dữ "
                "liệu hỏng" % (step + 1, float(loss), detail)
            )

        # AMP — kernel v16 chết vì CUDA OOM ở đúng dòng này:
        #
        #   RuntimeError: CUDA out of memory. Tried to allocate 792.00 MiB
        #   (GPU 0; 14.56 GiB total; 8.29 GiB already allocated; 386.81 MiB free)
        #     main.py:1141  loss.backward()
        #
        # Nguyên nhân gốc KHÔNG phải batch quá lớn: chain config có `fp16`
        # (`configs/default.yaml:20`, `{'loss_scale': {'growth_interval': 2000}}`)
        # nhưng `main.py` không hề dùng. Vendor dùng nó qua
        # `Fp16OptimizerHook` (`mmdet3d/apis/train.py:75-86`). Không bật AMP thì
        # activation giữ float32 ⇒ gấp đôi VRAM so với dây chính thức.
        #
        # Dùng `torch.cuda.amp` thay `Fp16OptimizerHook` vì ta tự viết vòng lặp
        # (không qua `train_detector` của mmdet) — cùng ngữ nghĩa: forward dưới
        # autocast, backward qua GradScaler, và scaler lo cả việc bỏ bước khi
        # gradient không hữu hạn (thay cho `clip_grad_norm_` vô điều kiện).
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"])
            optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        done += 1

        if (step + 1) % args.log_every == 0 or step == 0 or step < 40:
            # 40 bước đầu log MỌI bước: kernel v18 chết ở bước 33 với loss=nan,
            # mà ``--log-every 50`` nghĩa là log chỉ có bước 1. Không thấy được
            # loss tiến hoá ra sao trước khi nổ (5,64 → giảm đều → nan đột ngột,
            # hay tăng dần rồi tràn). Đây là dữ liệu để chẩn đoán, không phải
            # để trang trí — 40 dòng log rẻ hơn một vòng GPU 25 phút.
            log(
                "AB_STEP arm=%s i=%d loss=%.6f n_points_min=%d n_points_max=%d "
                "n_points_sum=%d s=%.4f"
                % (args.arm, step + 1, float(loss.item()), min(counts), max(counts),
                   sum(counts), time.perf_counter() - started)
            )

    if args.smoke:
        log(
            "AB_SMOKE_OK arm=%s iters=%d peak_gb=%.2f plume_steps=%d "
            "plume_frames=%d/%d plume_partial=%d plume_points=%d — "
            "toàn bộ đường ống chạy được"
            % (
                args.arm,
                done,
                torch.cuda.max_memory_allocated() / float(1 << 30),
                plume_steps,
                plume_frames_hit,
                plume_frames_total,
                plume_partial,
                plume_points_seen,
            )
        )
        return 0

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arm": args.arm,
            "steps": done,
            "spec": dict(spec),
            "pipeline": pipeline_types(arm_cfg),
        },
        str(out),
    )
    log("peak_gb=%.2f" % (torch.cuda.max_memory_allocated() / float(1 << 30)))
    if plume_steps:
        log(
            "AB_PLUME_COVERAGE steps=%d frames_total=%d frames_hit=%d "
            "frame_ratio=%.3f batches_partial=%d plume_points_total=%d — "
            "%d/%d frame thực sự nhận plume (AB_POWER kỳ vọng ~0.44)"
            % (
                plume_steps,
                plume_frames_total,
                plume_frames_hit,
                plume_frames_hit / plume_frames_total if plume_frames_total else 0.0,
                plume_partial,
                plume_points_seen,
                plume_frames_hit,
                plume_frames_total,
            )
        )
    log(
        "AB_TRAIN_OK arm=%s steps=%d ckpt=%s size=%d"
        % (args.arm, done, out, out.stat().st_size)
    )
    return 0


def train_main(args):
    import torch

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import mmdet3d.datasets  # noqa: F401 - nạp registry PIPELINES/NuScenesDataset
    import spray.plume_cache_transform  # noqa: F401 - đăng ký PlumeCacheTransform
    from mmdet3d.datasets import build_dataset
    from spray.ab_config import TRAIN_SPEC, assert_one_difference, build_cfg
    from spray.plume_cache_transform import PlumeCache

    require_code()
    if not torch.cuda.is_available():
        raise SystemExit("AB_FAILED device — torch.cuda.is_available() is false")
    device = torch.device("cuda")
    log("AB_DEVICE %s torch=%s" % (torch.cuda.get_device_name(0), torch.__version__))

    assert_one_difference(build_cfg("A"), build_cfg("B"))
    inserted = [
        step["type"]
        for step in build_cfg("B")["train_pipeline"]
        if step["type"] == "PlumeCacheTransform"
    ]
    log("AB_ARM_DIFF ok — hai arm khác đúng một bước %s" % inserted[0])

    # Gọi một lần, dùng cho cả ba đường dẫn lẫn ``raw_root`` (nuScenes gốc để
    # tuyệt đối hoá ``lidar_path``). Gọi hai lần ở hai nhánh là thừa và dễ lệch.
    root, ann, cache_path, raw_root = data_paths(args)
    args.data_root = args.data_root or str(root)
    args.ann_file = args.ann_file or str(ann)
    if args.plume_cache is None:
        args.plume_cache = str(cache_path)

    # `data_root` trỏ prepared dir (ObjectPaste tìm dbinfos ở đó), nhưng
    # `lidar_path` là đường dẫn tương đối mà vendor dataset **không** join
    # data_root (nuscenes_dataset.py:214). Phải tuyệt đối hoá theo nuScenes gốc.
    patched_ann, changed = absolutise_lidar_paths(
        args.ann_file, raw_root, out_path="/kaggle/working/nuscenes_infos_train_abs.pkl"
    )
    if changed:
        log("AB_LIDAR_PATH patched=%d raw_root=%s -> %s"
            % (changed, raw_root, patched_ann))
        args.ann_file = str(patched_ann)
    else:
        log("AB_LIDAR_PATH patched=0 raw_root=%s — lidar_path already absolute or "
            "not found" % raw_root)

    # Preflight PHẢI sau bản vá trên ``args.ann_file`` (đã trỏ file tuyệt đối
    # hoá). Kernel v9 gọi nó trong ``boot()`` trên bản gốc chưa vá, nên báo
    # hỏng 323/323 lidar + 3150 sweep + 1938 cams rồi tự chặn — trong khi chính
    # lượt đó đã vá được 3473 đường dẫn. Thứ tự sai, không phải dữ liệu sai.
    path_problems = preflight_infos(args.ann_file)
    if path_problems and not args.dry_run:
        raise SystemExit(
            "AB_PREFLIGHT_FAILED kinds=%s — file paths in infos do not exist on "
            "this machine" % [kind for kind, _ in path_problems]
        )

    cfg, chain = load_config("mini_lidar")
    log("AB_CONFIG chain=%s" % ",".join(chain))
    dataset_cfg, arm_cfg = build_dataset_config(cfg, args.arm, args, args.plume_cache)
    model = build_arm_model(cfg, pathlib.Path(args.checkpoint), device)

    cache = PlumeCache(args.plume_cache) if args.arm == "B" else None

    missing = missing_data(args, args.data_root, args.ann_file, args.plume_cache)
    dataset = None
    if not missing:
        dataset = build_dataset(dataset_cfg)
        dataset.spec = TRAIN_SPEC
        log("AB_DATASET n=%d" % len(dataset))
    elif not args.dry_run:
        for name, path in missing:
            log("MISSING_DATA %s %s" % (name, path))
        raise SystemExit(2)
    else:
        for name, path in missing:
            log("MISSING_DATA %s %s" % (name, path))

    if args.dry_run:
        return dry_run(
            args,
            {"point_cloud_range": cfg["point_cloud_range"], "train_pipeline": arm_cfg},
            model,
            dataset,
            cache,
        )

    loader = build_loader(dataset, args, shuffle=True)
    log("AB_PIPELINE steps=%d %s" % (len(arm_cfg), ",".join(pipeline_types(arm_cfg))))
    return train(args, TRAIN_SPEC, cfg, model, loader, arm_cfg, cache, device)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    args = apply_task_args(args)
    if args.stage == "train":
        return train_main(args)
    return boot(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        log("AB_FAILED step=unhandled")
        sys.exit(1)

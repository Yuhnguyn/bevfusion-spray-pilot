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
import os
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


# --- lidar_path: vendor dataset KHONG join dataset_root -------------------
def test_lidar_paths_are_absolutised_before_the_dataset_is_built():
    """``data_root`` không dùng để tìm ``.bin`` — chỉ ``lidar_path`` quyết định.

    ``NuScenesDataset.get_data_info`` (``nuscenes_dataset.py:203-214``) truyền
    ``lidar_path=info["lidar_path"]`` mà **không** join ``dataset_root``, còn
    converter ghi đường dẫn tương đối ``samples/LIDAR_TOP/...``
    (``nuscenes_converter.py:147``). Trên Kaggle cwd là ``/kaggle/working`` nên
    đường dẫn đó trỏ vào hư không và ``mmcv.check_file_exist`` nổ ở batch đầu.

    Lỗi này không thể tái hiện ở máy này (không có nuScenes), nên test khoá
    **sự tồn tại của bước vá** và thứ tự gọi: phải vá trước khi build dataset.
    """
    text = MAIN.read_text()
    assert "absolutise_lidar_paths" in text, "thiếu bước tuyệt đối hoá lidar_path"
    assert "AB_LIDAR_PATH" in text, "thiếu marker để biết bước vá có chạy"

    # Thứ tự: lời gọi `absolutise_lidar_paths` phải đứng trước `build_dataset`.
    # Dùng AST chứ không grep chuỗi: lời gọi trải nhiều dòng nên so khớp văn bản
    # phụ thuộc định dạng, và sẽ vỡ mỗi lần black bẻ dòng.
    import ast

    tree = ast.parse(text)
    lines = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name in ("absolutise_lidar_paths", "build_dataset"):
                lines[name] = node.lineno
    assert "absolutise_lidar_paths" in lines, "không thấy lời gọi absolutise_lidar_paths"
    assert "build_dataset" in lines, "không thấy lời gọi build_dataset"
    assert lines["absolutise_lidar_paths"] < lines["build_dataset"], (
        "phải tuyệt đối hoá lidar_path TRƯỚC khi build_dataset; "
        f"thứ tự hiện tại: absolutise={lines['absolutise_lidar_paths']}, "
        f"build_dataset={lines['build_dataset']}"
    )


def test_absolutise_function_rewrites_only_relative_paths(tmp_path):
    """Hàm vá: đổi đường dẫn tương đối đúng, bỏ qua tuyệt đối, giữ wrapper dict."""
    import pickle
    import sys

    import numpy as np

    sys.path.insert(0, str(ROOT))
    source = MAIN.read_text()
    # Chỉ lấy hàm cần test — `main.py` import mmcv/mmdet3d ở module level.
    tree = __import__("ast").parse(source)
    node = next(
        n for n in tree.body
        if isinstance(n, __import__("ast").FunctionDef)
        and n.name == "absolutise_lidar_paths"
    )
    namespace = {"pickle": pickle, "os": __import__("os"), "pathlib": pathlib}
    exec(compile(__import__("ast").Module(body=[node], type_ignores=[]),
                 "<absolutise>", "exec"), namespace)
    absolutise = namespace["absolutise_lidar_paths"]

    raw = tmp_path / "raw"
    (raw / "samples" / "LIDAR_TOP").mkdir(parents=True)
    (raw / "samples" / "LIDAR_TOP" / "a.bin").write_bytes(b"\0" * 8)

    raw_sweeps = raw / "sweeps" / "LIDAR_TOP"
    raw_sweeps.mkdir(parents=True)
    (raw_sweeps / "s.bin").write_bytes(b"\0" * 8)

    infos = [
        # tương đối — bản cũ xử lý được
        {"token": "t1", "lidar_path": "samples/LIDAR_TOP/a.bin"},
        # TUYỆT ĐỐI nhưng trỏ vào kernel prepare — đây là trường hợp thật
        # (`/root/prepare_nuscenes/nuscenes_root/samples/LIDAR_TOP/a.bin`).
        # Bản trước bỏ qua vì `os.path.isabs` ⇒ patched=0 ⇒ nổ ở batch đầu.
        {"token": "t2", "lidar_path": "/root/prepare_nuscenes/nuscenes_root/samples/LIDAR_TOP/a.bin"},
        # không có `samples/LIDAR_TOP/` ⇒ không đụng
        {"token": "t3", "lidar_path": "/somewhere/else/x.bin"},
        # SWEEP: tương đối, dưới `sweeps/`. `loading.py:209` gọi thẳng
        # `_load_points(sweep["data_path"])` ⇒ nổ nếu không vá. Kernel v7 chết
        # đúng ở đây: file "sweeps/LIDAR_TOP/n015-...pcd.bin" does not exist
        {
            "token": "t4",
            "lidar_path": "samples/LIDAR_TOP/a.bin",
            "sweeps": [{"data_path": "sweeps/LIDAR_TOP/s.bin"}],
        },
    ]
    source_pkl = tmp_path / "infos.pkl"
    with source_pkl.open("wb") as handle:
        pickle.dump({"infos": infos, "metadata": {"version": "v1.0-mini"}}, handle)

    out, changed = absolutise(source_pkl, raw, str(tmp_path / "abs.pkl"))

    # t1, t2 (lidar_path), t4 (lidar_path + sweep) = 4 lần đổi
    assert changed == 4, f"kỳ vọng 4 lần đổi, thực tế {changed}"
    payload = pickle.load(open(out, "rb"))
    assert isinstance(payload, dict) and "infos" in payload
    got = payload["infos"]
    assert got[0]["lidar_path"] == str(raw / "samples/LIDAR_TOP/a.bin")
    # Đường dẫn tuyệt đối sai máy PHẢI được viết lại, không được bỏ qua
    assert got[1]["lidar_path"] == str(raw / "samples/LIDAR_TOP/a.bin"), (
        "lidar_path tuyệt đối trỏ kernel prepare phải được trỏ lại raw_root"
    )
    assert got[2]["lidar_path"] == "/somewhere/else/x.bin"
    assert got[3]["sweeps"][0]["data_path"] == str(raw_sweeps / "s.bin"), (
        "sweeps[].data_path phải được vá — loading.py:209 mở thẳng nó"
    )


# --- bootstrap.py khong duoc push cung main.py ----------------------------
def test_load_bootstrap_searches_kaggle_input():
    """``bootstrap.py`` phải được tìm trong ``/kaggle/input``, không chỉ cạnh main.py.

    Kaggle chỉ upload ``code_file`` (``main.py``) vào ``/kaggle/src/``;
    ``bootstrap.py`` nằm cùng thư mục trong repo nhưng **không** được push. Đã
    nổ thật trên kernel v2:

        FileNotFoundError: '/kaggle/src/bootstrap.py'
        AB_FAILED step=unhandled

    Bản ``bootstrap.py`` **có** trong dataset ``bevfusion-spray-pilot-code``
    (``kaggle/train_nuscenes/bootstrap.py`` — đã xác nhận qua
    ``dataset_list_files``), nên chỉ cần quét ``/kaggle/input`` như
    ``kaggle/prepare_nuscenes/main.py:224`` đã làm.
    """
    text = MAIN.read_text()
    start = text.index("def load_bootstrap")
    end = text.index(chr(10) + "def ", start + 10)
    body = text[start:end]
    assert "/kaggle/input" in body, (
        "load_bootstrap phải quét /kaggle/input; KERNEL_DIR/bootstrap.py không "
        "tồn tại trên Kaggle"
    )
    assert "AB_FAILED bootstrap missing" in body, "phải in marker khi không tìm thấy"
    # Đường dẫn trong dataset là `kaggle/train_nuscenes/bootstrap.py`, tức phải
    # khớp layout đó ở một độ sâu bất kỳ
    assert "train_nuscenes" in body
    assert "range(1, 7)" in body, "phải thử nhiều độ sâu mount"


def test_bootstrap_ships_inside_the_code_dataset():
    """File phải có trong repo để dataset chứa nó — nếu không thì quét cũng vô ích."""
    assert BOOTSTRAP.is_file(), f"{BOOTSTRAP} không tồn tại trong repo"
    assert BOOTSTRAP.stat().st_size > 1000, "bootstrap.py rỗng?"


# --- sys.path phai chen SAU extract_code --------------------------------
def test_sys_path_is_inserted_after_extract_code():
    """``sys.path.insert(REPO)`` phải đứng **sau** ``extract_code()``.

    ``REPO`` là ``/kaggle/working/repo`` — chưa tồn tại trước khi
    ``extract_code()`` giải nén code dataset. ``sys.path.insert`` **không** kiểm
    tra thư mục có thật, nên chèn sớm thì entry đó vô dụng và ``import spray``
    nổ. Đã nổ thật trên kernel v3, ngay sau khi bootstrap qua được:

        File "/kaggle/src/script.py", line 265, in data_paths
        ModuleNotFoundError: No module named 'spray'

    Kiểm bằng AST thứ tự lời gọi trong ``boot``, không grep chuỗi.
    """
    import ast

    tree = ast.parse(MAIN.read_text())
    boot = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "boot"
    )
    calls = {}
    for node in ast.walk(boot):
        if isinstance(node, ast.Call):
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name in ("extract_code", "insert", "require_code"):
                calls.setdefault(name, node.lineno)

    assert "extract_code" in calls, "boot() không gọi extract_code"
    assert "insert" in calls, "boot() không chèn sys.path"
    assert "require_code" in calls, "boot() không kiểm code dataset"
    assert calls["extract_code"] < calls["insert"], (
        f"phải extract_code() trước sys.path.insert(); thứ tự hiện tại: "
        f"extract_code={calls['extract_code']}, insert={calls['insert']}"
    )
    assert calls["insert"] < calls["require_code"], (
        "sys.path.insert phải trước require_code() — require_code đọc "
        "spray/ab_config.py qua đường dẫn REPO"
    )


def test_every_data_paths_call_unpacks_four_values():
    """Mọi lời gọi ``data_paths`` phải unpack đủ 4 giá trị.

    ``data_paths`` trả ``(root, ann, cache, raw_root)`` — thêm ``raw_root`` để
    tuyệt đối hoá ``lidar_path``. Chỗ gọi cũ còn ``root, ann, cache = ...`` sẽ
    nổ ``ValueError: too many values to unpack`` ngay khi chạy, mà không test
    nào ở máy này chạm tới vì ``boot()`` cần GPU + Kaggle.

    Đã có thật trong bản trước khi sửa: ``boot()`` dòng 483 vẫn unpack 3.
    """
    import ast

    tree = ast.parse(MAIN.read_text())
    found = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id == "data_paths"):
            continue
        found += 1
        target = node.targets[0]
        assert isinstance(target, ast.Tuple), "phải unpack dạng tuple"
        assert len(target.elts) == 4, (
            f"dòng {node.lineno}: unpack {len(target.elts)} giá trị, "
            "data_paths trả 4 (root, ann, cache, raw_root)"
        )
    assert found >= 2, f"chỉ thấy {found} lời gọi data_paths, kỳ vọng >= 2"


def test_infos_from_prepare_have_absolute_paths_to_the_prepare_kernel():
    """Ghi lại dữ kiện đo được, để không ai "sửa" hàm thành bỏ qua path tuyệt đối.

    Đo trực tiếp file infos của output kernel prepare (2026-11-30, 323 info):

        '/root/prepare_nuscenes/nuscenes_root/samples/LIDAR_TOP/n015-...bin'
        323/323 là đường dẫn tuyệt đối

    ``/root/prepare_nuscenes/`` chỉ tồn tại trong kernel prepare. Nếu
    ``absolutise_lidar_paths`` bỏ qua path tuyệt đối (như bản đầu của tôi) thì
    ``patched=0`` và ``LoadPointsFromFile`` nổ ngay batch đầu.
    """
    text = MAIN.read_text()
    start = text.index("def absolutise_lidar_paths")
    body = text[start:text.index(chr(10) + "def ", start + 10)]
    assert "os.path.isabs" not in body, (
        "không được bỏ qua đường dẫn tuyệt đối — infos từ kernel prepare trỏ "
        "vào /root/prepare_nuscenes/, không tồn tại trên kernel train"
    )
    assert "samples/LIDAR_TOP/" in body, "phải nhận diện qua đuôi samples/LIDAR_TOP/"
    assert "323/323" in body, "docstring phải ghi con số đo được"


def test_dataset_root_keeps_a_trailing_separator(tmp_path):
    """``dataset_root`` phải có "/" cuối — YAML vendor nối **chuỗi**, không join.

    ``configs/nuscenes/default.yaml:85``:
        info_path: ${dataset_root + "nuscenes_dbinfos_train.pkl"}

    Thiếu "/" thì ra ``/x/nuscenes_preparednuscenes_dbinfos_train.pkl``.

    Kiểm bằng cách CHẠY hàm với đường dẫn không có "/", rồi đọc giá trị ra.
    Bản trước của test này đếm chuỗi ``endswith(os.sep)`` trong source — nó vỡ
    ngay khi gộp hai phép gán thành một biến ``rooted``, mà hành vi vẫn đúng.
    Đo hành vi, không đo văn bản.
    """
    module = _load_main_module()

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    ann = tmp_path / "infos.pkl"
    ann.write_bytes(b"x")

    args = type("Args", (), {})()
    args.data_root = str(prepared).rstrip(os.sep)  # cố tình không có "/"
    args.ann_file = str(ann)

    cfg = {"point_cloud_range": [-54, -54, -5, 54, 54, 3],
           "data": {"train": {"dataset": {"type": "NuScenesDataset"}}}}

    dataset_cfg, pipeline = module.build_dataset_config(cfg, "A", args, str(ann))

    assert dataset_cfg["dataset_root"].endswith(os.sep), (
        f"dataset_root thiếu '/' cuối: {dataset_cfg['dataset_root']!r}"
    )
    db = next(s for s in pipeline if s.get("type") == "ObjectPaste")["db_sampler"]
    assert db["dataset_root"].endswith(os.sep), db["dataset_root"]
    assert db["info_path"].endswith(os.sep + "nuscenes_dbinfos_train.pkl"), db["info_path"]


def test_build_dataset_config_does_not_mutate_the_incoming_cfg(tmp_path):
    """Hàm không được sửa ``cfg`` dùng chung — mỗi arm build từ cùng một cfg.

    Nếu mutate, lần build arm B sau arm A sẽ thấy ``dataset_root`` đã bị đổi
    và hai arm lệch nhau ở chỗ không liên quan tới plume.
    """
    import json

    module = _load_main_module()

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    ann = tmp_path / "infos.pkl"
    ann.write_bytes(b"x")

    args = type("Args", (), {})()
    args.data_root = str(prepared)
    args.ann_file = str(ann)

    cfg = {"point_cloud_range": [-54, -54, -5, 54, 54, 3],
           "data": {"train": {"dataset": {"type": "NuScenesDataset"}}}}
    before = json.dumps(cfg, sort_keys=True, default=str)

    module.build_dataset_config(cfg, "A", args, str(ann))

    after = json.dumps(cfg, sort_keys=True, default=str)
    assert before == after, "build_dataset_config đã mutate cfg đầu vào"



# --- train kernel phai dung config mini_lidar, khong phai model0 ---------
def _resolve_config(name):
    """Resolve chain config như `scripts/sspp_infer.load_config` (không cần mmcv)."""
    import os as _os
    import sys

    _os.chdir(str(ROOT))
    sys.path.insert(0, str(ROOT))
    from scripts.sspp_infer import load_config

    return load_config(name)[0]


def test_train_kernel_builds_from_mini_lidar_not_model0():
    """``train_main`` phải load chain ``mini_lidar``.

    Đã đo sự khác nhau giữa hai chain (2026-11-30):

        model0 : train 17 bước (bước 0 = LoadMultiViewImageFromFiles),
                 val 11 bước, modality.use_camera = True
        mini   : train 12 bước (bước 0 = LoadPointsFromFile),
                 val  5 bước, modality.use_camera = False
        model / optimizer / point_cloud_range / voxel_size: GIỐNG HỆT

    ``model0`` sẽ chết ngay frame đầu vì Mini không có ảnh và checkpoint
    ``lidar-only-det.pth`` không có ``encoders.camera``.

    Vì model giống nhau nên đổi chain **không** làm lệch checkpoint: kernel v4
    log ``AB_MODEL params=174 missing=0``.
    """
    import ast

    tree = ast.parse(MAIN.read_text())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "load_config" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    found.append(arg.value)
    assert "model0" not in found, (
        f"train kernel không được load chain model0 (thấy {found}); "
        "model0 có LoadMultiViewImageFromFiles + use_camera=True"
    )
    assert "mini_lidar" in found, f"không thấy load_config('mini_lidar') trong {found}"


def test_mini_lidar_chain_has_no_camera_steps():
    """Chain ``mini_lidar`` thật sự không có bước nào cần ảnh.

    Khẳng định trên config đã resolve, không phải trên YAML — để nếu ai sửa
    merge/ghi đè thì test nổ.
    """
    cfg = _resolve_config("mini_lidar")
    train_steps = [step["type"] for step in cfg["data"]["train"]["dataset"]["pipeline"]]
    val_steps = [step["type"] for step in cfg["data"]["val"]["pipeline"]]
    assert len(train_steps) == 12, train_steps
    for banned in (
        "LoadMultiViewImageFromFiles",
        "ImageAug3D",
        "LoadBEVSegmentation",
        "ImageNormalize",
        "GridMask",
    ):
        assert banned not in train_steps, f"{banned} vẫn còn trong train pipeline"
        assert banned not in val_steps, f"{banned} vẫn còn trong val pipeline"
    assert cfg["data"]["train"]["dataset"]["modality"]["use_camera"] is False


def test_mini_lidar_keeps_model_and_optimizer_of_model0():
    """Đổi chain không được đổi model/optimizer — checkpoint phải load khít."""
    import json

    a = _resolve_config("model0")
    b = _resolve_config("mini_lidar")

    def canon(node):
        return json.dumps(node, sort_keys=True, default=str)

    assert canon(a["model"]) == canon(b["model"]), "model khác nhau — checkpoint sẽ lệch"
    assert canon(a["optimizer"]) == canon(b["optimizer"]), "optimizer khác nhau"
    assert a["point_cloud_range"] == b["point_cloud_range"]
    assert a["voxel_size"] == b["voxel_size"]
    assert a["model"]["encoders"]["camera"] is None
    assert b["model"]["encoders"]["camera"] is None


# --- build_dataset_config: phai GHI DE gia tri da resolve, khong chi namespace
def _load_main_module():
    """Nạp ``main.py`` với đồ giả cho mmcv/mmdet3d (máy này không có).

    LƯU Ý: hàm này cài module **giả** tên ``torch`` vào ``sys.modules`` để
    ``import torch`` trong ``main.py`` chạy được. Máy này CÓ torch thật, nên
    test nào cần torch thật (``nn.ModuleDict``, tensor ops) phải gọi
    ``_restore_real_torch()`` sau đó — nếu không sẽ gặp::

        ModuleNotFoundError: No module named 'torch.nn'; 'torch' is not a package
    """
    import sys
    import types

    for name in ("mmcv", "mmdet3d", "mmdet3d.datasets", "torch"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)

    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location("train_nuscenes_main_under_test", MAIN)
    module = _ilu.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _restore_real_torch():
    """Gỡ ``torch`` giả khỏi ``sys.modules`` để dùng torch thật.

    ``_load_main_module`` nhét ``types.ModuleType("torch")`` vào
    ``sys.modules``; để nguyên thì ``import torch.nn`` báo
    ``'torch' is not a package``. Test nào cần tensor/``nn`` thật phải gọi
    hàm này ngay sau ``_load_main_module()``.
    """
    import sys

    fake = sys.modules.get("torch")
    if fake is not None and not hasattr(fake, "__path__"):
        del sys.modules["torch"]
    for key in [k for k in sys.modules if k.startswith("torch.")]:
        mod = sys.modules[key]
        if getattr(mod, "__spec__", None) is None:
            del sys.modules[key]
    import torch  # noqa: F401  (nạp bản thật, ghi đè sys.modules)

    return torch


def test_build_dataset_config_overrides_the_resolved_dbinfos_path(tmp_path):
    """``info_path`` đã resolve sẵn thành literal ⇒ phải GHI ĐÈ, không resolve lại.

    Đo được (2026-11-30) bằng cách gọi thẳng ``build_cfg("B")``:

        ObjectPaste.db_sampler.dataset_root = 'data/nuscenes/'
        ObjectPaste.db_sampler.info_path    = 'data/nuscenes/nuscenes_dbinfos_train.pkl'
        '${' in info_path                   = False

    ``load_base_pipeline()`` gọi ``scripts.sspp_infer.load_config`` nên mọi
    ``${...}`` đã chạy với mặc định của vendor **trước** khi hàm này thấy
    pipeline. Vì thế đặt ``namespace`` rồi ``_resolve`` là no-op.

    Kernel v6 nổ đúng vì lý do đó:

        FileNotFoundError: ObjectPaste: DataBaseSampler:
        'data/nuscenes/nuscenes_dbinfos_train.pkl'

    Test này chạy hàm thật với cfg tối thiểu, không suy luận từ văn bản.
    """
    module = _load_main_module()

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    ann = tmp_path / "infos.pkl"
    ann.write_bytes(b"x")

    args = type("Args", (), {})()
    args.data_root = str(prepared)
    args.ann_file = str(ann)

    cfg = {"point_cloud_range": [-54, -54, -5, 54, 54, 3],
           "data": {"train": {"dataset": {"type": "NuScenesDataset"}}}}

    _dataset_cfg, pipeline = module.build_dataset_config(cfg, "A", args, str(ann))

    roots = [s for s in pipeline if s.get("type") == "ObjectPaste"]
    assert roots, "pipeline phải có ObjectPaste (arm A vẫn giữ, stop_epoch=15)"
    db = roots[0]["db_sampler"]
    expected_root = str(prepared) + os.sep
    assert db["dataset_root"] == expected_root, db["dataset_root"]
    assert db["info_path"] == expected_root + "nuscenes_dbinfos_train.pkl", db["info_path"]
    assert not db["info_path"].startswith("data/nuscenes"), (
        "info_path còn trỏ mặc định vendor — ObjectPaste sẽ FileNotFoundError"
    )


def test_absolutise_covers_sweeps_not_just_lidar_path():
    """Phải vá cả ``sweeps[].data_path``, không chỉ ``lidar_path``.

    ``LoadPointsFromMultiSweeps`` gọi ``self._load_points(sweep["data_path"])``
    (``loading.py:209``) — không join ``dataset_root``, đúng như keyframe. Kernel
    v7 vá xong ``lidar_path`` (``patched=323``) rồi chết ở sweep đầu tiên:

        FileNotFoundError: file "sweeps/LIDAR_TOP/n015-2018-11-21...
        __LIDAR_TOP__1542800381747808.pcd.bin" does not exist

    Đây là lần thứ tư trong session mắc cùng một kiểu: sửa một chỗ đọc file mà
    không rà hết các chỗ khác cũng đọc file.
    """
    text = MAIN.read_text()
    start = text.index("def absolutise_lidar_paths")
    body = text[start:text.index(chr(10) + "def ", start + 10)]
    assert "sweeps" in body, "không thấy xử lý sweeps"
    assert 'sweep.get("data_path"' in body or "sweep[\"data_path\"]" in body, (
        "phải đọc và ghi data_path của từng sweep"
    )
    assert "does not exist" in body, "docstring phải ghi lỗi đã gặp thật"


# --- preflight: bat het duong dan hong trong MOT luot --------------------
def test_preflight_catches_missing_sweeps_paths(tmp_path):
    """Preflight phải bắt ``sweeps[].data_path`` hỏng, không chỉ ``lidar_path``.

    Vì sao: mỗi lượt Kaggle tốn ~10 phút build rồi chết ở đường dẫn đầu tiên
    sai. Đã mất 4 lượt cho cùng một lớp lỗi (dbinfos → lidar_path → sweeps).
    Preflight đếm **hết** trong một lượt.

    Đo trên infos thật của kernel prepare (323 info):
        lidar_path          323/323 tuyệt đối trỏ /root/prepare_nuscenes/
        sweeps[].data_path  3150 cái, 100% TƯƠNG ĐỐI
                            297 dưới samples/LIDAR_TOP/
                            2853 dưới sweeps/LIDAR_TOP/
    Tức hai dạng tồn tại lẫn nhau trong cùng một file infos.
    """
    import pickle

    module = _load_main_module()

    good = tmp_path / "good.bin"
    good.write_bytes(b"\0" * 8)

    infos = [
        {"lidar_path": str(good), "sweeps": []},
        {"lidar_path": str(good), "sweeps": [{"data_path": "sweeps/LIDAR_TOP/missing.bin"}]},
        {"lidar_path": str(tmp_path / "nope.bin"), "sweeps": []},
    ]
    ann = tmp_path / "infos.pkl"
    with ann.open("wb") as handle:
        pickle.dump({"infos": infos}, handle)

    problems = module.preflight_infos(ann, check_cams=True)

    kinds = {kind for kind, _ in problems}
    assert "sweeps" in kinds, "không bắt được sweep hỏng"
    assert "lidar_path" in kinds, "không bắt được lidar_path hỏng"

    by_kind = dict(problems)
    assert by_kind["sweeps"] == ["sweeps/LIDAR_TOP/missing.bin"]
    assert by_kind["lidar_path"] == [str(tmp_path / "nope.bin")]


def test_preflight_passes_when_every_path_exists(tmp_path):
    """Không có đường dẫn hỏng ⇒ trả list rỗng (để boot() không chặn nhầm)."""
    import pickle

    module = _load_main_module()

    good = tmp_path / "good.bin"
    good.write_bytes(b"\0" * 8)
    infos = [{"lidar_path": str(good), "sweeps": [{"data_path": str(good)}]}]
    ann = tmp_path / "infos.pkl"
    with ann.open("wb") as handle:
        pickle.dump({"infos": infos}, handle)

    assert module.preflight_infos(ann, check_cams=True) == []


def test_preflight_runs_after_the_path_rewrite_not_before():
    """``preflight_infos`` phải gọi **sau** ``absolutise_lidar_paths``.

    Kernel v9 gọi nó trong ``boot()``, trên ``ann`` gốc chưa vá, và tự chặn:

        AB_PREFLIGHT infos=323 lidar=323 sweeps=3150 cams=1938
        AB_PREFLIGHT_MISSING kind=lidar_path n=323 first=/root/prepare_nuscenes/...
        AB_PREFLIGHT_MISSING kind=sweeps     n=3150 first=sweeps/LIDAR_TOP/...
        AB_PREFLIGHT_MISSING kind=cams       n=1938 first=samples/CAM_FRONT/...
        AB_PREFLIGHT_FAILED

    Trong khi chính lượt đó đã vá được 3473 đường dẫn. Đọc code thì thấy, nhưng
    chỉ log mới cho biết tôi đã đặt sai thứ tự.

    Dùng AST ``lineno``: so vị trí hai lời gọi trong ``train_main``.
    """
    import ast

    tree = ast.parse(MAIN.read_text())
    main_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_main"
    )

    lines = {}
    for node in ast.walk(main_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("absolutise_lidar_paths", "preflight_infos"):
                lines.setdefault(node.func.id, node.lineno)

    assert "absolutise_lidar_paths" in lines, "train_main không vá đường dẫn"
    assert "preflight_infos" in lines, "train_main không gọi preflight"
    assert lines["preflight_infos"] > lines["absolutise_lidar_paths"], (
        "preflight phải chạy SAU bản vá, không phải trước "
        f"(absolutise={lines['absolutise_lidar_paths']}, "
        f"preflight={lines['preflight_infos']})"
    )


def test_preflight_skips_cams_when_pipeline_has_no_image_step():
    """``mini_lidar`` không đọc ảnh ⇒ 1938 đường dẫn ``cams`` không phải lỗi.

    Mini chỉ có 4 file ``maps/*.png``; ảnh camera không được mount. Nếu
    preflight kiểm chúng, arm A lẫn arm B đều bị chặn vì một thứ không ai đọc.
    """
    import pickle

    module = _load_main_module()

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        import pathlib as _pl

        good = _pl.Path(tmp) / "good.bin"
        good.write_bytes(b"\0" * 8)

        infos = [
            {
                "lidar_path": str(good),
                "sweeps": [],
                "cams": {"CAM_FRONT": {"data_path": "samples/CAM_FRONT/nope.jpg"}},
            }
        ]
        ann = _pl.Path(tmp) / "infos.pkl"
        with ann.open("wb") as handle:
            pickle.dump({"infos": infos}, handle)

        assert module.preflight_infos(ann, check_cams=False) == [], (
            "không được chặn vì ảnh camera khi pipeline không đọc ảnh"
        )
        # Còn khi pipeline CÓ bước ảnh thì phải bắt
        problems = module.preflight_infos(ann, check_cams=True)
        assert [kind for kind, _ in problems] == ["cams"]


# --- --smoke: chay that 2 iteration thay vi mo tiep ----------------------
def test_smoke_flag_exists_and_runs_two_iterations():
    """``--smoke`` phải là cờ riêng, chạy 2 iteration, và KHÔNG lưu checkpoint.

    Vì sao cần: ``--dry-run`` chỉ forward một batch, không ``backward``. Lỗi
    ``np.asarray(BasePoints)`` ở ``plume_cache_transform.py`` lộ ra ngay khi
    transform chạy trong dataloader thật — nhưng mười lượt kernel vừa rồi đều
    phải build lại môi trường (mmdet3d 368 s + ops + devkit ≈ 10 phút) rồi chết
    ở lỗi đầu tiên. Mỗi lượt chỉ thấy một lỗi.

    ``--smoke`` đi hết đường ống — dataloader → transform → forward → loss →
    backward → clip → optimizer.step — trong 2 iteration, rồi in
    ``AB_SMOKE_OK`` và thoát. Một lượt thay vì N.
    """
    import ast

    tree = ast.parse(MAIN.read_text())

    # 1. cờ tồn tại trong parse_args
    flags = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if arg.value.startswith("--"):
                        flags.add(arg.value)
    assert "--smoke" in flags, f"không có cờ --smoke trong {sorted(flags)}"

    # 2. train() dùng total_iters = 2 khi smoke, và có marker
    train_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train"
    )
    body_names = set()
    for node in ast.walk(train_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            body_names.add(node.func.id)
        if isinstance(node, ast.Attribute):
            body_names.add(node.attr)

    text = ast.get_source_segment(MAIN.read_text(), train_fn)
    assert "args.smoke" in text, "train() không đọc args.smoke"
    # Số iteration của smoke KHÔNG còn cố định 2: kernel v18 chạy 32 bước hữu
    # hạn rồi mới nan ở bước 33, nên smoke 2 bước luôn lọt lớp lỗi đó. Giờ là
    # hằng SMOKE_ITERS (xem test_smoke_runs_enough_iters_to_expose_late_nan).
    assert "SMOKE_ITERS if args.smoke else" in text, (
        "smoke phải giới hạn bằng SMOKE_ITERS"
    )
    assert "AB_SMOKE_OK" in text, "thiếu marker AB_SMOKE_OK"
    assert "AB_SMOKE begin" in text, "thiếu marker bắt đầu"


def test_point_counts_walks_nested_lists_from_the_real_collate():
    """``point_counts`` phải duyệt được cấu trúc LỒNG mà ``collate_fn`` sinh ra.

    Đo 2026-12-02 (kernel v14). Lỗi thật:

        File "/kaggle/src/script.py", line 1052, in train
          counts = point_counts(batch["points"])
        File "/kaggle/src/script.py", line 911, in point_counts
          counts.append(int(tensor.shape[-2]))
        AttributeError: 'list' object has no attribute 'shape'

    Bản cũ bóc đúng **một** tầng (``getattr(item, "tensor", item)``) nên chỉ
    chạy được với batch synthetic của ``--smoke``, không chạy với dataloader
    thật: ``mmcv.parallel.collate`` bọc mỗi mẫu thành ``DC`` rồi gom tiếp
    thành list lồng.

    Test dựng đúng cấu trúc đó: ``[[DC(tensor)], DC(tensor)]`` — một tầng
    list thừa, để bản cũ chắc chắn nổ.
    """
    import types

    class _FakeTensor:
        def __init__(self, shape):
            self.shape = shape

        def dim(self):
            return len(self.shape)

        def __len__(self):
            return self.shape[0]

    module = _load_main_module()

    # Chèn torch giả để isinstance(node, torch.Tensor) đúng.
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    real_torch = getattr(module, "torch", None)
    module.__dict__.setdefault("torch", fake_torch)

    class _DC:
        def __init__(self, data):
            self.data = data

    # (N=40000, C=5) sau stack; và (N=38123, C=5) cho mẫu thứ hai.
    batch_points = [[_DC(_FakeTensor((40000, 5)))], _DC(_FakeTensor((38123, 5)))]

    import builtins

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            return fake_torch
        return original_import(name, *args, **kwargs)

    builtins.__import__ = fake_import
    try:
        counts = module.point_counts(batch_points)
    finally:
        builtins.__import__ = original_import

    assert counts == [40000, 38123], counts


def test_train_passes_none_for_camera_args_when_pipeline_has_none():
    """``model(return_loss=True, **batch)`` phải điền ``None`` cho 8 arg camera.

    ``BEVFusion.forward`` (``mit/bevfusion/mmdet3d/models/fusion_models/
    bevfusion.py:149-165``) khai báo cứng, **không có default**:

        def forward(self, img, points, camera2ego, lidar2ego, lidar2camera,
                    lidar2image, camera_intrinsics, img_aug_matrix,
                    lidar_aug_matrix, metas, ...)

    nhưng chúng chỉ bị đọc trong nhánh ``if sensor == "camera"`` (dòng 168-180).
    Với ``encoders.camera = None``, vòng lặp chỉ thấy ``"lidar"`` nên 8 giá trị
    đó không bao giờ được dùng — **nhưng vẫn phải truyền**. Kernel v15 nổ:

        TypeError: forward() missing 7 required positional arguments:
        'img', 'camera2ego', 'lidar2ego', 'lidar2camera', 'lidar2image',
        'camera_intrinsics', and 'img_aug_matrix'
          main.py:1092  losses = model(return_loss=True, **batch)

    ``scripts/sspp_infer.py:745-756`` đã giải đúng bằng cách truyền ``None``
    tường minh. Test này khoá để hai đường không lệch nhau lần nữa.
    """
    import ast

    text = MAIN.read_text()
    tree = ast.parse(text)

    required = [
        "img",
        "camera2ego",
        "lidar2ego",
        "lidar2camera",
        "lidar2image",
        "camera_intrinsics",
        "img_aug_matrix",
        "lidar_aug_matrix",
    ]

    # Tìm dict literal gán cho `camera_args` trong train()
    found = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "camera_args":
                    if isinstance(node.value, ast.Dict):
                        found = node.value
    assert found is not None, "không thấy `camera_args = {...}` trong main.py"

    keys = [k.value for k in found.keys if isinstance(k, ast.Constant)]
    for name in required:
        assert name in keys, (
            f"camera_args thiếu '{name}' — forward() sẽ nổ TypeError "
            f"missing required positional argument"
        )

    # Và phải được dùng trước khi gọi model
    model_calls = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "model"
    ]
    assert model_calls, "không thấy lời gọi model(...)"
    assert found.lineno < min(model_calls), (
        f"camera_args (dòng {found.lineno}) phải khai TRƯỚC lời gọi model "
        f"(dòng {min(model_calls)})"
    )


def test_training_uses_amp_because_config_declares_fp16():
    """``train()`` phải bật AMP — config có ``fp16`` nên vendor cũng bật.

    Kernel v16 chết:

        RuntimeError: CUDA out of memory. Tried to allocate 792.00 MiB
        (GPU 0; 14.56 GiB total; 8.29 GiB already allocated; 386.81 MiB free)
          main.py:1141  loss.backward()

    Không phải batch quá lớn: ``configs/default.yaml:20`` có ``fp16``
    (``{'loss_scale': {'growth_interval': 2000}}``) và vendor dùng nó qua
    ``Fp16OptimizerHook`` (``mmdet3d/apis/train.py:75-86``). ``main.py`` tự
    viết vòng lặp nên phải tự bật ``torch.cuda.amp``; bỏ qua thì activation
    giữ float32 ⇒ VRAM gấp đôi.
    """
    text = MAIN.read_text()

    assert "GradScaler" in text, "thiếu GradScaler — AMP chưa bật"
    assert "autocast" in text, "thiếu autocast — forward vẫn float32"
    assert "scaler.scale(loss)" in text, "backward phải qua scaler.scale() để scale loss"
    assert "scaler.unscale_(optimizer)" in text, (
        "phải unscale_ TRƯỚC clip_grad_norm_, nếu không clip áp lên gradient đã scale"
    )
    assert "scaler.step(optimizer)" in text and "scaler.update()" in text

    # --no-amp phải tồn tại để tắt được khi cần đối chứng
    assert "--no-amp" in text, "thiếu cờ --no-amp để tắt AMP khi cần"


def test_plume_guard_is_cumulative_not_per_batch():
    """Guard plume phải tích luỹ — guard theo batch đã nổ ở kernel v17.

    Với ``AB_POWER plume_frames=143/323``, tỉ lệ frame RỖNG là 180/323 = 55,7 %.
    Batch 4 nên:

        P(cả 4 frame đều rỗng) = 0,557 ^ 4 = 0,096  (9,6 %)

    tức cứ ~10 batch lại có một batch rỗng hoàn toàn. Guard cũ:

        if empty_in_batch == len(injected):
            raise SystemExit("AB_FAILED plume_empty step=%d ...")

    nổ ở bước 9 của kernel v17 — đúng xác suất, không phải cache hỏng. Trên
    chạy thật 2000 bước thì nó chắc chắn nổ, nên guard này vô dụng.

    Guard đúng: đếm TÍCH LUỸ, chỉ fail khi đã xem đủ mẫu mà chưa từng thấy
    plume — lúc đó mới là đường ống hỏng.
    """
    text = MAIN.read_text()

    assert "AB_FAILED plume_empty" not in text, (
        "guard theo-batch đã bị bỏ — nó nổ 9,6 % số batch và không phát hiện được gì"
    )
    assert "plume_frames_total" in text and "plume_frames_hit" in text, (
        "phải đếm tích luỹ frames_total / frames_hit"
    )
    assert "plume_dead" in text, "phải có guard tích luỹ (plume_dead)"

    # Ngưỡng phải đủ lớn để không bắt nhầm giai đoạn đầu.
    import re

    m = re.search(r"plume_frames_total\s*>=\s*(\d+)", text)
    assert m, "không thấy ngưỡng `plume_frames_total >= N`"
    threshold = int(m.group(1))
    assert threshold >= 40, (
        f"ngưỡng {threshold} frame quá nhỏ — với tỉ lệ rỗng 55,7 %% thì "
        f"vẫn có xác suất đáng kể chưa gặp plume nào một cách tình cờ"
    )


def test_boot_forwards_experiment_flags_to_the_reexec_child():
    """``boot()`` phải chuyển ``--smoke``/``--max-iters``/``--seed`` sang con.

    Kernel v17 chạy tới bước 9 rồi chết vì guard plume, NHƯNG log ghi
    ``AB_INFO arm=B steps=2000`` dù ``task_args.txt`` có ``--smoke``. Nghĩa là
    ``--smoke`` chưa bao giờ có hiệu lực — và mọi lượt kernel từ trước cũng vậy.

    Cơ chế: ``boot()`` build ``argv`` cho tiến trình con (re-exec trong venv
    pinned) rồi ``subprocess.call``. Bản cũ chỉ chuyển ``--arm``, ``--out``,
    ``--log-every``, ``--workers``, ``--checkpoint``, ``--data-root``,
    ``--ann-file``, ``--dry-run``, ``--plume-cache``.

    ``apply_task_args`` KHÔNG cứu được: dòng 151 là

        if "--stage" in sys.argv:
            return args

    nên tiến trình con (luôn có ``--stage train``) bỏ qua task_args.txt hoàn
    toàn. Cờ nào không được boot() chuyển thì mất hẳn.
    """
    import ast

    tree = ast.parse(MAIN.read_text())

    # Tìm hàm boot()
    boot_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "boot":
            boot_fn = node
    assert boot_fn is not None, "không thấy hàm boot()"

    # Tìm list literal gán cho argv
    argv_node = None
    for node in ast.walk(boot_fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "argv":
                    if isinstance(node.value, ast.List):
                        argv_node = node.value
    assert argv_node is not None, "không thấy `argv = [...]` trong boot()"

    flags = {
        elt.value
        for elt in argv_node.elts
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
    }

    # Các cờ mang ngữ nghĩa thí nghiệm phải có mặt trong argv tĩnh
    # (hoặc được append có điều kiện — kiểm bằng text cho các cờ có điều kiện).
    boot_src = ast.get_source_segment(MAIN.read_text(), boot_fn) or ""
    for flag in ("--smoke", "--max-iters", "--seed"):
        assert flag in flags or f'"{flag}"' in boot_src, (
            f"boot() không chuyển '{flag}' sang tiến trình con ⇒ cờ này mất "
            f"tác dụng (apply_task_args bị chặn bởi `--stage` trong sys.argv)"
        )


def test_smoke_runs_enough_iters_to_expose_late_nan():
    """``--smoke`` phải chạy >32 bước — nan của v18 xuất hiện ở bước 33.

    v18: 32 bước hữu hạn (loss 5,639726 ở bước 1) rồi ``loss=nan`` ở bước 33.
    Nếu smoke chỉ chạy 2 bước thì lớp lỗi "gradient tràn sau ~30 bước" luôn
    lọt qua — đúng như 4 lượt kernel vừa rồi lọt.
    """
    import re

    text = MAIN.read_text()
    m = re.search(r"SMOKE_ITERS\s*=\s*(\d+)", text)
    assert m, "không thấy hằng SMOKE_ITERS"
    iters = int(m.group(1))
    assert iters > 32, (
        f"SMOKE_ITERS={iters} ≤ 32 — không vượt được điểm nan đã quan sát ở "
        f"bước 33 của kernel v18"
    )
    assert iters <= 200, f"SMOKE_ITERS={iters} quá lớn, smoke phải rẻ"


def test_non_finite_failure_prints_every_loss_term():
    """Khi loss nan, phải in TỪNG term để lượt sau khỏi đoán.

    Chỉ báo ``loss=nan`` (v18) không nói được term nào hỏng. Bản mới in
    ``terms=[loss_heatmap=nan, loss_bbox=...]`` để phân biệt:
      (a) một term riêng lẻ nan (vd heatmap không có positive box)
      (b) mọi term hữu hạn nhưng tổng nan (không xảy ra về mặt toán, nhưng
          gặp thì biết ngay là do cộng dồn)
    """
    text = MAIN.read_text()
    assert "terms=[" in text, "AB_FAILED non_finite phải in danh sách term"
    assert "AB_FAILED non_finite step=%d loss=%r terms=[" in text


def test_read_task_args_falls_back_to_the_code_dataset():
    """``task_args.txt`` không nằm cạnh ``main.py`` trên Kaggle.

    Kaggle **chỉ** upload ``code_file`` (``main.py``) vào ``/kaggle/src/``.
    ``task_args.txt`` có trong repo và trong dataset
    ``bevfusion-spray-pilot-code`` nhưng KHÔNG ở ``KERNEL_DIR`` — nên
    ``TASK_ARGS.read_text()`` ném ``FileNotFoundError`` và mọi cờ trong file
    mất tác dụng.

    Đây là lý do kernel v17/v18 chạy 2000 bước (và 33 bước rồi nan) dù
    ``task_args.txt`` có ``--smoke``.
    """
    import re

    text = MAIN.read_text()

    # read_task_args phải quét /kaggle/input chứ không chỉ đọc một đường dẫn.
    fn = None
    import ast

    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "read_task_args":
            fn = node
    assert fn is not None, "không thấy read_task_args()"

    body = ast.get_source_segment(text, fn) or ""
    assert "/kaggle/input" in body, (
        "read_task_args phải quét /kaggle/input — task_args.txt không nằm "
        "cạnh main.py trên Kaggle"
    )
    assert "glob" in body, "phải glob nhiều độ sâu như load_bootstrap()"
    assert "task_args.txt" in body


def test_loss_diagnostics_works_with_a_real_module_dict():
    """Chạy THẬT ``install_loss_diagnostics`` trên ``nn.ModuleDict``.

    Kernel v20 chết ngay khi cài diagnostics:

        File "/kaggle/src/script.py", line 1108, in install_loss_diagnostics
          head = getattr(model, "heads", {}).get("object") if hasattr(model, "heads") else None
        AttributeError: 'ModuleDict' object has no attribute 'get'

    ``model.heads`` là ``nn.ModuleDict`` (``bevfusion.py:64``), không có
    ``.get()``. Test cũ chỉ đọc text bằng AST nên **không bắt được** lỗi này —
    đó là lý do phải chạy thật.
    """
    module = _load_main_module()
    torch = _restore_real_torch()
    import torch.nn as nn

    module.__dict__["torch"] = torch

    class _FakeLoss(nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, pred, target=None, weight=None, **kw):
            return torch.tensor(float(self.out), device=pred.device)

    class _FakeHead(nn.Module):
        def __init__(self, out_cls, out_heat, out_bbox):
            super().__init__()
            self.loss_cls = _FakeLoss(out_cls)
            self.loss_heatmap = _FakeLoss(out_heat)
            self.loss_bbox = _FakeLoss(out_bbox)

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = nn.ModuleDict({"object": _FakeHead(float("nan"), 1.0, 1.0)})

    lines = []
    model = _FakeModel()

    # Phải KHÔNG ném AttributeError (đó chính là lỗi v20).
    module.install_loss_diagnostics(model, lines.append)

    # Và phải log được input khi output nan.
    head = model.heads["object"]
    logits = torch.tensor([[0.0, 11.5, -3.0]])  # 11.5 > ngưỡng tràn fp16
    head.loss_cls(logits, torch.tensor([0.0, 1.0, 0.0]))

    joined = "\n".join(lines)
    assert "AB_LOSS_NAN" in joined, f"không log gì khi loss nan: {lines}"
    assert "fn=loss_cls" in joined, joined
    assert "pred_max=" in joined, joined
    # sigmoid(11.5) = 0.99999... -> fp16 làm tròn thành đúng 1.0
    assert "sigmoid_fp16_eq1=" in joined, joined
    # Phép đo quyết định phải chạy được: fp32 retry trên cùng tensor.
    assert "AB_LOSS_NAN_RETRY" in joined, joined
    assert "verdict=" in joined, joined


def test_loss_diagnostics_is_quiet_when_losses_are_finite():
    """Loss hữu hạn thì không log gì — tránh ngập log 2000 bước."""
    module = _load_main_module()
    torch = _restore_real_torch()
    import torch.nn as nn

    module.__dict__["torch"] = torch

    class _Loss(nn.Module):
        def forward(self, pred, target=None, weight=None, **kw):
            return torch.tensor(1.5)

    class _Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.loss_cls = _Loss()
            self.loss_heatmap = _Loss()
            self.loss_bbox = _Loss()

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = nn.ModuleDict({"object": _Head()})

    lines = []
    model = _Model()
    module.install_loss_diagnostics(model, lines.append)
    model.heads["object"].loss_cls(torch.zeros(3, 4))
    assert lines == [], f"không được log khi loss hữu hạn: {lines}"


def test_fp16_flt_min_underflows_so_the_clamp_is_a_no_op():
    """Ghi lại NGUYÊN NHÂN GỐC của loss_cls=nan, đo được bằng số.

    mmcv v1.7.1, `sigmoid_focal_loss_cuda_kernel.cuh`::

        T term_p = pow(1 - p, gamma) * log(max(p, (T)FLT_MIN));

    `FLT_MIN` = 1.1754944e-38 là hằng số **float32**. Với T = half,
    `(T)FLT_MIN` underflow thành đúng 0.0, nên `max(p, 0.0) == p` — clamp
    chống log(0) mất tác dụng. Rồi `sigmoid(logit)` dưới half underflow về 0
    khi logit < -16.6355, và `log(0) = -inf` ⇒ loss = nan.

    Khớp log kernel v21/v22:  input_min=-17.7031, pred_min=-17.8281.
    Đây là UNDERFLOW ở logit rất ÂM, không phải tràn ở logit dương
    (pred_max chỉ 4.08) — giả thuyết "tràn sigmoid" trước đó là sai.
    """
    import torch

    torch = _restore_real_torch()

    # (T)FLT_MIN với T=half -> 0.0, clamp thành no-op
    flt_min = torch.finfo(torch.float32).tiny
    assert float(torch.tensor(flt_min, dtype=torch.float16)) == 0.0

    # Ngưỡng underflow ĐO ĐƯỢC: half min subnormal = 5.9604645e-08; sigmoid
    # làm tròn về 0 khi giá trị < nửa min subnormal (2.98e-08), tức
    # logit < -17.3287.  (Không phải -16.6355 như suy luận ban đầu — đo mới
    # đúng, vì half còn biểu diễn được subnormal.)
    for logit, expect_zero in (
        (-16.0, False),
        (-17.0, False),   # 5.96e-08 — vẫn còn subnormal
        (-17.3, False),   # 5.96e-08
        (-17.4, True),    # đã về 0
        (-17.83, True),   # khớp pred_min của kernel v22
    ):
        p = torch.tensor([logit], dtype=torch.float16).sigmoid()
        assert (float(p) == 0.0) is expect_zero, (
            f"logit={logit}: sigmoid(half)={float(p)!r}, mong đợi zero={expect_zero}"
        )

    # Term nền (flag_p=0, flag_n=1) với p underflow -> log(max(0,0)) = -inf
    p = torch.tensor([-17.83], dtype=torch.float16).sigmoid()
    fmin_half = torch.tensor(flt_min, dtype=torch.float16)
    term_n = (p ** 2.0) * torch.log(
        torch.maximum(torch.tensor(1.0, dtype=torch.float16) - p, fmin_half)
    )
    assert torch.isfinite(term_n).all(), "term_n của nhãn nền phải hữu hạn"
    term_p = ((1 - p) ** 2.0) * torch.log(torch.maximum(p, fmin_half))
    assert not torch.isfinite(term_p).all(), (
        "term_p phải là -inf khi p underflow — đó chính là nan của loss_cls"
    )

    # Đối chứng: float32 KHÔNG underflow ở cùng logit đó.
    p32 = torch.tensor([-17.83], dtype=torch.float32).sigmoid()
    term_p32 = ((1 - p32) ** 2.0) * torch.log(
        torch.maximum(p32, torch.tensor([flt_min], dtype=torch.float32))
    )
    assert torch.isfinite(term_p32).all(), (
        "fp32 phải hữu hạn — đây là lý do cần @force_fp32 cho loss"
    )


def test_wrap_fp16_model_is_called_before_the_training_loop():
    """Phải bật ``fp16_enabled`` để ``@force_fp32`` của vendor có tác dụng.

    `TransFusionHead.loss` có ``@force_fp32(apply_to=("preds_dicts"))``
    (transfusion.py:587), nhưng mmcv's ``force_fp32`` mở đầu bằng::

        if not (hasattr(args[0], 'fp16_enabled') and args[0].fp16_enabled):
            return old_func(*args, **kwargs)      # <- chạy fp16, nan

    Cờ đó do ``wrap_fp16_model()`` đặt. Dùng ``torch.cuda.amp.autocast``
    không đặt cờ, nên @force_fp32 thành no-op và loss chạy trong half.
    """
    import ast

    text = MAIN.read_text()
    tree = ast.parse(text)
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "train"
    )
    body = ast.get_source_segment(text, fn) or ""

    assert "wrap_fp16_model" in body, (
        "train() phải gọi wrap_fp16_model(model) để bật fp16_enabled"
    )
    # Và phải gọi trước vòng lặp for, không phải trong mỗi iteration.
    wrap_pos = body.find("wrap_fp16_model")
    loop_pos = body.find("for step in")
    assert wrap_pos != -1 and loop_pos != -1
    assert wrap_pos < loop_pos, (
        "wrap_fp16_model phải được gọi TRƯỚC vòng lặp (một lần), không phải "
        "trong mỗi iteration"
    )


def test_smoke_does_not_write_a_checkpoint():
    """Smoke thoát TRƯỚC ``torch.save`` — không được ghi đè checkpoint thật."""
    import ast

    text = MAIN.read_text()
    tree = ast.parse(text)
    train_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train"
    )

    saves = [n.lineno for n in ast.walk(train_fn)
             if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "save"]
    smoke_exits = [n.lineno for n in ast.walk(train_fn)
                   if isinstance(n, ast.If)
                   and "args.smoke" in (ast.get_source_segment(text, n.test) or "")]
    assert saves, "không thấy torch.save trong train()"
    assert smoke_exits, "không thấy nhánh if args.smoke"
    # nhánh smoke phải nằm TRƯỚC torch.save đầu tiên
    assert min(smoke_exits) < min(saves), (
        f"if args.smoke (dòng {min(smoke_exits)}) phải trước "
        f"torch.save (dòng {min(saves)})"
    )

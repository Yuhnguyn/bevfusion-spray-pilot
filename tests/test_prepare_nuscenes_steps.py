"""Chế độ chạy từng bước của kernel ``prepare_nuscenes``.

Lý do có ``--steps``: kernel đầy đủ tốn ~40–50 phút GPU, trong đó ~20 phút là
cài venv + ~10 phút compile 12 CUDA op. Nếu ``create_data.py`` sai
``PYTHONPATH`` thì mất đúng chừng đó mới biết. Chạy ``--steps=1`` trước (2 giây)
hoặc ``--steps=1,2`` (không compile op) cho câu trả lời rẻ hơn nhiều.

Đo được: ``create_data.py`` chỉ import ``mmcv``, ``mmdet3d.core.bbox`` và
``mmdet3d.datasets`` — **không** có ``mmdet3d.ops`` (``mmdet3d/__init__.py``
rỗng, ``datasets/`` không chạm ``ops``/``spconv``). Nên ``--skip-ops`` là đúng,
không phải mẹo liều.
"""

import importlib.util
import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
MAIN = REPO / "kaggle" / "prepare_nuscenes" / "main.py"
TASK_ARGS = REPO / "kaggle" / "prepare_nuscenes" / "task_args.txt"


@pytest.fixture(scope="module")
def prep():
    spec = importlib.util.spec_from_file_location("prepare_nuscenes_main", MAIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ parse_steps
def test_parse_steps_accepts_lists_and_whitespace(prep):
    assert prep.parse_steps("1,2,3,4") == {1, 2, 3, 4}
    assert prep.parse_steps("1") == {1}
    assert prep.parse_steps("2  ,  3") == {2, 3}


def test_parse_steps_dedupes(prep):
    assert prep.parse_steps("1,1,2") == {1, 2}


@pytest.mark.parametrize("bad", ["0", "5", "-1", "x", "", "1,,x"])
def test_parse_steps_rejects_bad_input(prep, bad):
    """Gõ sai phải nổ, không được im lặng bỏ bước."""
    with pytest.raises(SystemExit):
        prep.parse_steps(bad)


# --------------------------------------------------------------------- defaults
def test_default_runs_all_four_steps_with_ops(prep):
    args = prep.parse_args([])

    assert args.steps == "1,2,3,4"
    assert args.skip_ops is False


def test_task_args_file_still_only_names_out():
    tokens = TASK_ARGS.read_text().split()

    assert any(t.startswith("--out=") for t in tokens)


# --------------------------------------------------- apply_task_args must not clobber
def test_apply_task_args_respects_explicit_argv(prep, monkeypatch):
    """``main(argv)`` với ``--out`` tường minh **không** được bị ghi đè.

    Đây là lỗi thật đã xảy ra: bản đầu đọc ``sys.argv`` thay vì ``argv``, nên
    gọi từ test (hoặc từ code khác) bị ``task_args.txt`` đè ``--out`` và ghi vào
    ``/kaggle/working`` — trên laptop là ``Read-only file system``.
    """
    monkeypatch.setattr(
        prep, "read_task_args", lambda path=None: ["--out=/kaggle/working/other"]
    )
    args = prep.parse_args(["--out=/tmp/mine"])

    result = prep.apply_task_args(args, ["--out=/tmp/mine"])

    assert result.out == "/tmp/mine"


def test_apply_task_args_applies_file_when_argv_is_silent(prep, monkeypatch):
    monkeypatch.setattr(
        prep, "read_task_args", lambda path=None: ["--out=/kaggle/working/from_file"]
    )
    args = prep.parse_args([])

    result = prep.apply_task_args(args, [])

    assert result.out == "/kaggle/working/from_file"


def test_apply_task_args_does_not_clobber_steps(prep, monkeypatch):
    """``--steps`` cũng phải giữ nguyên khi đã nêu tường minh."""
    monkeypatch.setattr(
        prep, "read_task_args", lambda path=None: ["--out=/kaggle/working/x", "--steps=1"]
    )
    args = prep.parse_args(["--out=/tmp/mine", "--steps=1,2"])

    result = prep.apply_task_args(args, ["--out=/tmp/mine", "--steps=1,2"])

    assert result.steps == "1,2"


# ------------------------------------------------------------ guard: missing inputs
def test_step_three_without_infos_fails_with_a_named_error(prep, tmp_path):
    """Chạy bước 3 mà chưa có infos ⇒ ``STEP_NEEDS_INFOS``, không traceback khó hiểu."""
    staging = tmp_path / "staging"
    staging.mkdir()

    with pytest.raises(SystemExit) as excinfo:
        prep.main(
            ["--steps=3", "--out=" + str(tmp_path / "out")],
            search=tmp_path,
            staging_override=staging,
        )

    assert "STEP_NEEDS_INFOS" in str(excinfo.value)


def test_step_four_without_scene_map_fails_with_a_named_error(prep, tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    # infos có, scene_map không.
    (out / "nuscenes_infos_train.pkl").write_bytes(b"\x80\x04N.")

    with pytest.raises(SystemExit) as excinfo:
        prep.main(
            ["--steps=4", "--out=" + str(out)],
            search=tmp_path,
            staging_override=staging,
        )

    assert "STEP_NEEDS_SCENE_MAP" in str(excinfo.value)


# ---------------------------------------------------------------- skip-ops plumbing
def test_skip_ops_is_forwarded_to_build_pinned_env(prep, monkeypatch, tmp_path):
    """``--skip-ops`` phải đi tới ``build_pinned_env``, không chỉ được parse."""
    captured = {}

    def fake_build(bootstrap, skip_ops=False):
        captured["skip_ops"] = skip_ops

    monkeypatch.setattr(prep, "build_pinned_env", fake_build)
    monkeypatch.setattr(prep, "load_bootstrap", lambda: object())
    monkeypatch.setattr(prep, "run_create_data", lambda bootstrap, root: root)
    # dbinfos + gt_database giờ do `run_patch_dbinfos` sinh; fake nó để test này
    # chỉ kiểm `--skip-ops`, và tạo file giả để nhánh copy/raise đi qua.
    monkeypatch.setattr(prep, "run_patch_dbinfos", lambda bootstrap, root: "")
    monkeypatch.setattr(prep, "count_infos", lambda path: 404)

    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "nuscenes_infos_train.pkl").write_bytes(b"\x80\x04N.")
    (staging / "nuscenes_dbinfos_train.pkl").write_bytes(b"\x80\x04N.")
    (staging / "nuscenes_gt_database").mkdir()

    prep.step_create_data(staging, tmp_path / "out", skip_ops=True)

    assert captured.get("skip_ops") is True


def test_metadata_is_wired_for_the_prepare_kernel():
    meta = json.loads((MAIN.parent / "kernel-metadata.json").read_text())

    assert meta["code_file"] == "main.py"
    assert meta["enable_internet"] is True
    assert "aadimator/nuscenes-mini" in meta["dataset_sources"]


def test_kernel_id_matches_the_title_slug():
    """``id`` phải là slug của ``title``, nếu không ``kaggle kernels push`` trả 400.

    Lỗi thật: ``title="BEVFusion probe nuscenes dataset (no GPU, no install)"``
    với ``id=".../bevfusion-probe-nuscenes"`` → ``400 Bad Request: Your kernel
    title does not resolve to the specified id``. Dấu ``+``, ``-``, ngoặc và chữ
    hoa đều làm slug lệch.
    """
    meta = json.loads((MAIN.parent / "kernel-metadata.json").read_text())
    slug = meta["title"].lower().replace(" ", "-")

    assert meta["id"].split("/")[1] == slug


def test_main_compiles():
    import py_compile

    py_compile.compile(str(MAIN), doraise=True)

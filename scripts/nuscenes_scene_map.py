#!/usr/bin/env python3
"""Sinh ``scene_map.pkl`` (``token -> scene_token``) từ ``sample.json`` của nuScenes.

Vì sao cần: ``nuscenes_infos_*.pkl`` do ``tools/create_data.py`` sinh ra **không**
có ``scene_token`` — vendor converter chỉ dùng nó làm biến cục bộ rồi bỏ
(``nuscenes_converter.py:138``). ``spray/nuscenes_context.scene_token_for`` vá
chỗ thiếu bằng dict này. Không có map thì ``build_plume_cache.py --scene-map``
không chạy được, và nếu ai đó lặng lẽ rơi về ``token`` thì mỗi frame thành một
scene riêng: ``PlumeState`` reset mỗi frame, mật độ plume sụp mà không có lỗi.

Vì sao nối thẳng được: ``nuscenes_converter.py:195`` ghi ``info["token"] =
sample["token"]``, và ``sample.json`` có ``scene_token`` — nên phép nối là đúng
khoá, không cần ``scene.json``, không cần devkit.

Cross-check ``--infos`` là cổng thật (chống nối sai khoá): nếu token trong infos
là loại khác (ví dụ sample_data token thay vì sample token) thì map không phủ và
script dừng ngay, trước khi plume chạy sai âm thầm.

Chạy với::

    CONDA_NO_PLUGINS=true PYTHONPATH= /opt/anaconda3/bin/python \
        scripts/nuscenes_scene_map.py \
        --dataroot data/nuscenes/v1.0-mini \
        --out data/nuscenes/scene_map.pkl \
        --infos data/nuscenes/nuscenes_infos_train.pkl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle

SAMPLE_JSON = "sample.json"
EXAMPLE_LIMIT = 3


def find_sample_json(dataroot) -> pathlib.Path:
    """``<dataroot>/sample.json`` hoặc một tầng con ``<dataroot>/*/sample.json``.

    Kaggle mount nuScenes ở nhiều độ sâu khác nhau (``/kaggle/input/<dataset>``
    chứa ``v1.0-mini``), nên chấp nhận cả hai dạng. Chỉ **một** tầng: đệ quy vô
    hạn sẽ bắt nhầm ``sample.json`` của dataset khác.
    """
    root = pathlib.Path(dataroot)
    direct = root / SAMPLE_JSON
    if direct.is_file():
        return direct
    if root.is_dir():
        nested = sorted(path for path in root.glob("*/" + SAMPLE_JSON) if path.is_file())
        if nested:
            return nested[0]
    raise SystemExit(
        f"sample.json not found at {direct} or one level below {root} "
        f"({root}/*/sample.json)"
    )


def _require(record: dict, key: str, index: int, path: pathlib.Path) -> str:
    value = record.get(key)
    if not value:
        raise ValueError(
            f"{path}: record at index {index} has no {key!r} "
            f"(keys={sorted(record)})"
        )
    return str(value)


def build_scene_map(dataroot) -> dict[str, str]:
    """Map ``token -> scene_token`` từ ``<dataroot>/sample.json``.

    Thiếu file ⇒ ``SystemExit`` nêu đường dẫn đã tìm. Record thiếu ``token`` hoặc
    ``scene_token`` ⇒ ``ValueError`` nêu index — im lặng bỏ qua record sẽ làm map
    thiếu khoá, và lỗi chỉ lộ ra ở bước cross-check với infos.
    """
    path = find_sample_json(dataroot)
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a JSON list, got {type(records).__name__}")

    scene_map: dict[str, str] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                f"{path}: record at index {index} is {type(record).__name__}, not an object"
            )
        token = _require(record, "token", index, path)
        scene_map[token] = _require(record, "scene_token", index, path)
    return scene_map


def write_scene_map(scene_map: dict[str, str], path) -> None:
    """Ghi pickle dict, tạo thư mục cha."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(dict(scene_map), handle)


def load_infos(path) -> list[dict]:
    """``infos`` từ pickle; chấp nhận cả list trần và dict có khoá ``infos``."""
    with pathlib.Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    if isinstance(payload, dict):
        payload = payload.get("infos", [])
    return list(payload)


def check_against_infos(scene_map: dict[str, str], infos) -> list[str]:
    """Token của ``infos`` không có trong map — danh sách, không raise.

    Rỗng nghĩa là map phủ hết: khoá nối đúng. Danh sách khác rỗng nghĩa là
    ``info["token"]`` là loại token khác với ``sample["token"]`` của map.
    """
    return sorted({str(info["token"]) for info in infos} - set(scene_map))


def assert_covers(scene_map: dict[str, str], infos) -> None:
    """Cổng thật: thiếu token nào ⇒ ``SystemExit`` nêu số thiếu và 3 ví dụ."""
    missing = check_against_infos(scene_map, infos)
    if missing:
        examples = missing[:EXAMPLE_LIMIT]
        raise SystemExit(
            f"scene_map does not cover {len(missing)}/{len(infos)} info tokens "
            f"(map has {len(scene_map)}). Examples: {examples}. "
            "The join key is wrong — nuScenes infos must carry sample tokens, "
            "not sample_data tokens."
        )


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataroot", required=True, help="gốc nuScenes (chứa sample.json)")
    parser.add_argument("--out", required=True, help="đường dẫn .pkl đầu ra")
    parser.add_argument(
        "--infos",
        default=None,
        help="pickle infos để cross-check: mọi info['token'] phải có trong map",
    )
    args = parser.parse_args(argv)

    scene_map = build_scene_map(args.dataroot)
    infos = load_infos(args.infos) if args.infos else None
    if infos is not None:
        assert_covers(scene_map, infos)
    write_scene_map(scene_map, args.out)

    print(
        f"SCENE_MAP samples={len(scene_map)} "
        f"scenes={len(set(scene_map.values()))} out={args.out}",
        flush=True,
    )
    if infos is not None:
        print(
            f"SCENE_MAP_CHECK infos={len(infos)} missing=0",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

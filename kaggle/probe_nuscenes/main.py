#!/usr/bin/env python3
"""Kernel kiểm tra dữ liệu nuScenes trên Kaggle — **không** cài môi trường, **không** GPU.

Vì sao có kernel này: kernel ``prepare_nuscenes`` tốn ~40–50 phút GPU (cài venv
+ compile 12 CUDA op). Nếu dataset ``aadimator/nuscenes-mini`` thiếu
``v1.0-mini/*.json`` (chỉ có ``samples/`` và ``maps/``) thì kernel đó chết ở
bước 2 **sau khi** đã đốt xong 20 phút cài đặt.

Kernel này trả lời bốn câu, trong ~90 giây, bằng CPU:

1. ``sample.json`` có thật không, ở đường dẫn nào
2. có đủ 6 file metadata nuScenes không (sample, scene, sample_data, ego_pose,
   calibrated_sensor, sensor)
3. ``sample.json`` có field ``scene_token`` không (khoá của ``scene_map``)
4. bao nhiêu sample / scene / sample_data, và có bao nhiêu keyframe LIDAR

Marker để grep::

    PROBE_NUSC root=<path>
    PROBE_META <tên>.json present=1 records=<n>
    PROBE_SCENE_TOKEN present=1
    PROBE_COUNTS samples=<n> scenes=<m> sample_data=<k> lidar_keyframes=<j>
    PROBE_VERDICT ok=1
    PROBE_FAILED <lý do>
"""

from __future__ import annotations

import json
import os
import pathlib

INPUT = pathlib.Path("/kaggle/input")
VERSION = "v1.0-mini"
MAX_SEARCH_DEPTH = 6

#: File metadata devkit cần. Thiếu ``sample.json`` ⇒ không làm gì được.
#: Thiếu các file khác ⇒ ``nuscenes-devkit`` nổ khi khởi tạo.
REQUIRED_META = (
    "sample.json",
    "scene.json",
    "sample_data.json",
    "ego_pose.json",
    "calibrated_sensor.json",
    "sensor.json",
)


def log(message):
    print(message, flush=True)


def find_version_dir(search=INPUT):
    """Thư mục ``v1.0-mini`` chứa ``sample.json``; trả ``(dir, đã_tìm)``."""
    seen = []
    for depth in range(0, MAX_SEARCH_DEPTH + 1):
        pattern = "/".join(["*"] * depth + ["sample.json"]) if depth else "sample.json"
        for sample in sorted(search.glob(pattern)):
            seen.append(str(sample))
            if sample.parent.name == VERSION:
                return sample.parent, seen
    return None, seen


def count_records(path):
    """Số record trong file JSON list. Lỗi ⇒ ``-1`` để phân biệt với rỗng."""
    try:
        records = json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001 - chẩn đoán, không phải logic
        log("PROBE_WARN unreadable=%s error=%s" % (path.name, type(exc).__name__))
        return -1
    return len(records) if isinstance(records, list) else -1


def main(search=INPUT):
    version_dir, seen = find_version_dir(search)
    if version_dir is None:
        log("PROBE_FAILED no_sample_json searched=%d dirs" % len(seen))
        for path in seen[:12]:
            log("  seen: %s" % path)
        # Liệt kê những gì thật sự có, để biết dataset chứa gì.
        for entry in sorted(search.iterdir())[:10]:
            log("  input: %s %s" % (entry.name, "DIR" if entry.is_dir() else "file"))
            if entry.is_dir():
                for child in sorted(entry.iterdir())[:8]:
                    log("    - %s%s" % (child.name, "/" if child.is_dir() else ""))
        return 2

    log("PROBE_NUSC root=%s" % version_dir.parent)

    # 1. Đủ metadata chưa.
    missing = []
    for name in REQUIRED_META:
        path = version_dir / name
        if not path.is_file():
            missing.append(name)
            log("PROBE_META %s present=0" % name)
            continue
        log("PROBE_META %s present=1 records=%d" % (name, count_records(path)))
    if missing:
        log("PROBE_FAILED missing_meta=%s" % ",".join(missing))
        return 3

    # 2. sample.json có scene_token? Đây là khoá của scene_map (ticket 12).
    samples = json.loads((version_dir / "sample.json").read_text())
    first = samples[0] if samples else {}
    has_scene_token = "scene_token" in first
    log("PROBE_SCENE_TOKEN present=%d fields=%s"
        % (has_scene_token, ",".join(sorted(first)[:8])))
    if not has_scene_token:
        log("PROBE_FAILED sample_json_has_no_scene_token")
        return 4

    # 3. Đếm, và đếm riêng keyframe LIDAR — thứ plume cache thật sự dùng.
    scenes = json.loads((version_dir / "scene.json").read_text())
    sample_data = json.loads((version_dir / "sample_data.json").read_text())
    lidar_keyframes = [
        record for record in sample_data
        if record.get("is_key_frame")
        and "LIDAR" in str(record.get("filename", "")).upper()
    ]
    log("PROBE_COUNTS samples=%d scenes=%d sample_data=%d lidar_keyframes=%d"
        % (len(samples), len(scenes), len(sample_data), len(lidar_keyframes)))

    # 4. Đối chiếu: create_data.py sinh infos từ keyframe LIDAR, nên 404 keyframe
    #    (Mini) là con số phải thấy. Lệch nhiều ⇒ dataset không phải Mini chuẩn.
    problems = []
    if not (300 <= len(lidar_keyframes) <= 500):
        problems.append("lidar_keyframes=%d (Mini chuan la 404)" % len(lidar_keyframes))
    if len(scenes) < 10:
        problems.append("scenes=%d (Mini chuan la 10)" % len(scenes))
    if problems:
        for problem in problems:
            log("PROBE_WARN %s" % problem)

    # 5. Đường dẫn samples/ có thật? create_data.py đọc file .bin theo filename.
    sample_dir = version_dir.parent / "samples"
    if not sample_dir.is_dir():
        log("PROBE_FAILED no_samples_dir expected=%s" % sample_dir)
        return 5
    lidar_dir = sample_dir / "LIDAR_TOP"
    bin_count = len(list(lidar_dir.glob("*.bin"))) if lidar_dir.is_dir() else 0
    log("PROBE_BIN dir=%s files=%d" % (lidar_dir, bin_count))
    if bin_count < 300:
        log("PROBE_FAILED lidar_bin_files=%d expected>=300" % bin_count)
        return 6

    # 6. maps/ — BEVFusion cần maps cho bev_segmentation. Thiếu thì cảnh báo, không chặn.
    maps_dir = version_dir.parent / "maps"
    png = sorted(maps_dir.glob("*.png")) if maps_dir.is_dir() else []
    log("PROBE_MAPS dir=%s png=%d" % (maps_dir, len(png)))

    log("PROBE_VERDICT ok=1 samples=%d scenes=%d lidar_keyframes=%d bins=%d maps=%d"
        % (len(samples), len(scenes), len(lidar_keyframes), bin_count, len(png)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

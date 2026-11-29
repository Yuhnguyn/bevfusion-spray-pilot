#!/usr/bin/env python3
"""Build the interactive TRAIN-pipeline graph (nuscenes-train) — cùng format
``docs/pipeline-graph.html`` nhưng cho dây train: mỗi node bấm vào xem mô tả +
code trích verbatim từ nhánh ``nuscenes-train``.

Tái dùng engine của ``build_pipeline_graph.py`` (template HTML, layout, routing,
panel). Thiết kế 7 cột mỏng, dòng chính trái → phải, edge THỦ CÔNG (không auto
extract) để graph đọc được::

    python scripts/build_train_pipeline_graph.py

Đầu ra: ``docs/train-pipeline-graph.json`` + ``docs/train-pipeline-graph.html``.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

SCRIPTS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import build_pipeline_graph as base  # noqa: E402

ROOT = base.ROOT  # gốc worktree nuscenes-train (script nằm cùng chỗ)

# ---------------------------------------------------------------- nguồn "map"
# build_payload đọc MARKDOWN để tách công thức \[..\]; graph này không có công
# thức — ghi file nguồn không chứa cặp ngoặc vuông nào.
SOURCE_MD = ROOT / ".scratch/nuscenes-train/train-graph-source.md"

JSON_OUT = ROOT / "docs" / "train-pipeline-graph.json"
HTML_OUT = ROOT / "docs" / "train-pipeline-graph.html"

GROUPS = [
    {
        "id": "input",
        "title": "Dữ liệu vào",
        "color": "#4a7c94",
        "soft": "#eaf1f5",
        "note": "Hai nguồn: nuScenes làm NỀN train (không có nhãn spray — nền sạch); "
        "SSPP làm THƯỚC ĐO chấm chuyển domain.",
    },
    {
        "id": "normalize",
        "title": "Chuẩn hoá nuScenes",
        "color": "#126782",
        "soft": "#e3eef3",
        "note": "Ba khác biệt nuScenes ↔ SSPP phải xử lý trước khi vào generator: "
        "thiếu scene_token, quy ước box, và tốc độ.",
    },
    {
        "id": "lead",
        "title": "Chọn nguồn phun",
        "color": "#147d70",
        "soft": "#e4f2ef",
        "note": "Mỗi frame chỉ 0 hoặc 1 nguồn phun — đúng vật lý và né crash lớp lạ.",
    },
    {
        "id": "cachegen",
        "title": "Sinh cache offline",
        "color": "#a3752c",
        "soft": "#f6efe2",
        "note": "Generator CÓ TRẠNG THÁI ⇒ chạy tuần tự đúng thứ tự thời gian, chu kỳ "
        "0,1 s × substeps=5; raycast trả tiền MỘT lần ở đây.",
    },
    {
        "id": "abcfg",
        "title": "Cấu hình A/B",
        "color": "#7a6a9b",
        "soft": "#f0edf6",
        "note": "Hai arm khác ĐÚNG MỘT bước pipeline; train đọc cache thay vì tự sinh.",
    },
    {
        "id": "kernel",
        "title": "Kernel Kaggle",
        "color": "#6b5b95",
        "soft": "#efecf6",
        "note": "Một arm / một lần push; mọi thứ 'có thật hay không' phải fail ở tầng "
        "boot trước 25 phút build venv.",
    },
    {
        "id": "eval",
        "title": "Chấm chuyển domain",
        "color": "#b05c42",
        "soft": "#f8ece7",
        "note": "Chấm Model 0 / Arm A / Arm B trên SSPP thật, paired theo scene, báo "
        "effect size + CI95 (ADR-0006 D3) — không pass/fail.",
    },
]
GROUP_INDEX = {group["id"]: index for index, group in enumerate(GROUPS)}
GROUP_BY_ID = {group["id"]: group for group in GROUPS}

NODE_SPECS = [
    # a. Dữ liệu vào
    {
        "id": "_InfoDataset",
        "group": "input",
        "file": "scripts/build_plume_cache.py",
        "qualname": None,
        "start_line": 349,
        "end_line": 366,
        "label": "nuscenes_infos_train.pkl",
        "owner": "build_plume_cache",
        "description": "Nguồn train: pickle infos do create_data.py sinh. Info CHỈ có "
        "lidar_path/token/sweeps/ego2global — không có scene_token (vendor converter "
        "bỏ ở nuscenes_converter.py:138) ⇒ phải vá bằng scene_map, nếu không "
        "PlumeState reset mỗi frame và mật độ plume sụp im lặng.",
        "highlight_all": True,
    },
    {
        "id": "sspp_dataset",
        "group": "input",
        "file": "scripts/sspp_infer.py",
        "qualname": None,
        "start_line": 448,
        "end_line": 455,
        "label": "SSPP 207 scene",
        "owner": "sspp_infer.py",
        "description": "Nguồn eval: 207 scene / 17.419 frame — 36 scene human box "
        "(2.587 frame, đủ 9 tốc độ 50–130, mỗi tốc độ 4 scene) + 171 scene không box. "
        "Thiếu file ⇒ GATE_C_FAILED ngay, không infer nửa chừng.",
        "highlight_all": True,
    },
    # b. Chuẩn hoá nuScenes
    {
        "id": "scene_token_for",
        "group": "normalize",
        "file": "spray/nuscenes_context.py",
        "qualname": "scene_token_for",
        "description": "Khắc phục infos nuScenes không có scene_token: RAISE thay vì "
        "lặng lẽ rơi về token frame — nếu rơi, mỗi frame thành một scene riêng ⇒ "
        "plume reset mỗi frame, mật độ sụp không báo lỗi. scene_map (token→"
        "scene_token, sinh từ sample.json — ticket 12) vá phần thiếu.",
        "patterns": [r"scene_map\.get", r"raise KeyError"],
    },
    {
        "id": "nuscenes_boxes_to_plume",
        "group": "normalize",
        "file": "spray/nuscenes_context.py",
        "qualname": "nuscenes_boxes_to_plume",
        "description": "Đổi [x,y,z_TÂM,w,l,h,yaw] của nuScenes sang 9 cột của "
        "generator: z hạ xuống ĐÁY box (z−h/2), đảo w↔l (nuScenes lưu wlh, generator "
        "đọc length trước). Sai chỗ nào plume phun sai chỗ đó — vào thân xe, lơ lửng "
        "0,87 m — không có lỗi nào bật ra. Lọc lớp car/truck cũng tại đây.",
        "patterns": [r"out\[:, 2\]", r"out\[:, 3\]", r"_plume_class_indices"],
    },
    {
        "id": "sample_augmented_speed_kmh",
        "group": "normalize",
        "file": "spray/nuscenes_context.py",
        "qualname": "sample_augmented_speed_kmh",
        "description": "Tốc độ plume LẤY MẪU trong 9 mốc đo được 50–130 km/h (mỗi mốc "
        "có số cụm/frame đo phía sau), quyết định bởi blake2b(scene_token, epoch, "
        "base_seed) — KHÔNG dùng ego speed thật: nuScenes đô thị p50 18,4 km/h mà "
        "generator sinh 0 cụm dưới 50 km/h ⇒ dùng thật = augmentation trống. Lấy mẫu "
        "theo scene để cụm không đổi tốc độ mỗi frame.",
        "patterns": [r"hashlib\.blake2b", r"MEASURED_SPEEDS_KMH"],
    },
    # c. Chọn nguồn phun
    {
        "id": "select_lead_box",
        "group": "lead",
        "file": "spray/nuscenes_context.py",
        "qualname": "select_lead_box",
        "description": "Chọn ĐÚNG 1 xe dẫn phía trước trong miền spray của paper: "
        "x>0, x≤50 m, |y|≤5 m; gần nhất thắng, hoà chọn |y| nhỏ. Kết quả mỗi frame 0 "
        "HOẶC 1 nguồn phun — đúng vật lý (spray chỉ có sau ô tô), né crash lớp lạ "
        "(bảng cụm chỉ có crafter/golf — pedestrian ⇒ ValueError), raycast ~25 ms.",
        "patterns": [r"_lead_index", r"zeros"],
    },
    {
        "id": "build_nuscenes_context",
        "group": "lead",
        "file": "spray/nuscenes_context.py",
        "qualname": "build_nuscenes_context",
        "description": "Lắp (context, lead box, vehicle_class) cho một frame: tốc độ "
        "lấy mẫu gán cho CẢ ego_speed và object_speed (advance trừ ego, spawn cộng "
        "object — lệch nhau ⇒ plume trôi ngược qua sensor), wfh lấy mẫu theo scene, "
        "car→golf / truck→crafter.",
        "patterns": [
            r"scene_token_for\(",
            r"sample_augmented_speed_kmh\(",
            r"select_lead_box\(",
            r"sample_wfh_mm\(",
        ],
    },
    # d. Sinh cache offline
    {
        "id": "build_cache",
        "group": "cachegen",
        "file": "scripts/build_plume_cache.py",
        "qualname": "build_cache",
        "description": "Vòng lặp chính: duyệt MỌI frame theo thứ tự (scene, "
        "timestamp) — bắt buộc vì generator có trạng thái: MỘT PlumeState xuyên "
        "suốt, tự reset khi scene_token đổi; substeps=5 vì keyframe nuScenes cách "
        "0,5 s mà chu kỳ generator là 0,1 s (nhét dt=0.5 một bước ⇒ cụm thưa "
        "0,2–0,7×). Frame không có xe dẫn vẫn ghi entry rỗng (0,5) — dataloader tra "
        "token nào cũng thấy.",
        "patterns": [
            r"sorted\(",
            r"PlumeState\(\)",
            r"inject_plume_stateful\(",
            r"raycast_frame\(",
            r"zeros\(\(0, 5\)",
        ],
    },
    {
        "id": "inject_plume_stateful",
        "group": "cachegen",
        "file": "spray/plume.py",
        "qualname": "inject_plume_stateful",
        "description": "Một chu kỳ generator (0,1 s): advance (trôi + drag + gió) → "
        "prune (tan theo exp(−Δt/T)) → warm start khi sang scene → spawn cụm mới "
        "trong slab |v|·Δt sau đuôi xe. Bảng cụm/frame chỉ hiệu chuẩn 50–130 km/h — "
        "nguyên nhân của bước lấy mẫu tốc độ ở cột trước.",
        "patterns": [r"state\.advance", r"needs_warm_start", r"state\.spawn", r"substeps"],
    },
    {
        "id": "raycast_frame",
        "group": "cachegen",
        "file": "spray/raycast.py",
        "qualname": "raycast_frame",
        "description": "Bước TẠO ĐIỂM: bắn lưới tia qua cầu cụm. nuScenes dùng bảng "
        "riêng 32 ring × 1.127 cột = 36.064 tia (SSPP là 30 ring — hai bảng KHÁC "
        "nhau, ticket 02b). Mỗi tia giữ echo mạnh nhất; điểm spray ra cường độ 0. "
        "Tốn 25–200 ms tuỳ số cụm — trả một lần offline, không phải mỗi bước train.",
        "patterns": [r"build_beams\(", r"_keep_strongest_per_beam\(", r"probability"],
    },
    {
        "id": "write_cache",
        "group": "cachegen",
        "file": "scripts/build_plume_cache.py",
        "qualname": "write_cache",
        "description": "Ghi (tokens, offsets, points) nén .npz — hợp đồng với "
        "PlumeCache: tra token → lát (M,5). Cache cố định ⇒ mọi epoch cùng một đám "
        "mây (deterministic), dataloader nhiều worker an toàn tuyệt đối.",
        "patterns": [r"np\.savez_compressed"],
    },
    # e. Cấu hình A/B
    {
        "id": "TRAIN_SPEC",
        "group": "abcfg",
        "file": "spray/ab_config.py",
        "qualname": None,
        "start_line": 21,
        "end_line": 31,
        "label": "TRAIN_SPEC",
        "owner": "ab_config.py",
        "description": "Ngân sách train CHUNG cho hai arm: seed 0, 2000 iters, AdamW "
        "1e-4, batch 4, grad_clip 35, không warmup. So sánh A/B chỉ có nghĩa khi hai "
        "arm cùng ngân sách và khác duy nhất pipeline.",
        "highlight_all": True,
    },
    {
        "id": "build_cfg",
        "group": "abcfg",
        "file": "spray/ab_config.py",
        "qualname": "build_cfg",
        "description": "build_cfg('A'|'B'): chép nguyên 17 bước train_pipeline từ "
        "YAML vendor của BEVFusion; arm B chèn {'type':'PlumeCacheTransform'} ngay "
        "SAU LoadAnnotations3D (gt đã nạp) và TRƯỚC GlobalRotScaleTrans/RandomFlip3D "
        "(aug hình học phải biến đổi cả plume cùng points).",
        "patterns": [r"pipeline\.insert", r"PLUME_ANCHOR", r"deepcopy"],
    },
    {
        "id": "diff_paths",
        "group": "abcfg",
        "file": "spray/ab_config.py",
        "qualname": "diff_paths",
        "description": "Invariant được test khoá: diff_paths(A,B) phải trả đúng 1 "
        "đường. So theo CHUỖI type chứ không theo index — chèn 1 bước làm lệch toàn "
        "bộ index phía sau (so index báo trăm đường khác nhau cho đúng một lần "
        "chèn). Ai lỡ tay sửa thêm thứ gì khác vào một arm ⇒ đỏ ngay.",
        "patterns": [r"extra =", r"length differs"],
    },
    {
        "id": "PlumeCacheTransform",
        "group": "abcfg",
        "file": "spray/plume_cache_transform.py",
        "qualname": "PlumeCacheTransform",
        "description": "Transform KHÔNG TRẠNG THÁI trong dataloader: tra token → nối "
        "điểm plume vào points, giữ points_clean nguyên bản. Hai bẫy đã chặn: (1) "
        "phải giữ type BasePoints — các bước vendor gọi .rotate/.flip/.in_range_3d, "
        "trả ndarray ⇒ arm B crash im lặng; (2) gốc rễ của cả tầng cache: generator "
        "stateful chạy trong dataloader nhiều worker = mỗi worker một PlumeState ⇒ "
        "mật độ sai không báo lỗi.",
        "patterns": [r"results\[.points_clean.\]", r"np\.concatenate", r"_like\(original"],
    },
    # f. Kernel Kaggle
    {
        "id": "boot",
        "group": "kernel",
        "file": "kaggle/train_nuscenes/main.py",
        "qualname": "boot",
        "description": "Tầng boot (python hệ thống Kaggle, trước 25 phút build venv): "
        "extract code dataset, clone BEVFusion đúng pin, verify checkpoint (đúng "
        "byte), liệt kê HẾT dữ liệu thiếu (ann/data_root/dbinfos/maps), đếm token "
        "rỗng trong cache — empty>0 ⇒ SystemExit(3) vì arm B sẽ trùng arm A — rồi "
        "mới dựng venv Python 3.8 + torch 1.10.1+cu113 + mmcv 1.4.0 và re-exec chính "
        "nó ở tầng train.",
        "patterns": [r"resolve_checkpoint\(", r"check_plume_cache\(", r"SystemExit\(3\)"],
    },
    {
        "id": "resolve_checkpoint",
        "group": "kernel",
        "file": "kaggle/train_nuscenes/main.py",
        "qualname": None,
        "start_line": 178,
        "end_line": 206,
        "label": "lidar-only-det.pth",
        "owner": "main.py",
        "description": "Checkpoint baseline (Model 0) phải đúng 33.362.653 byte — nhầm "
        "bản fusion (163.715.701 byte) thì strict=False vẫn 'load thành công' nhưng "
        "model nửa khởi tạo. Kernel quét cả /kaggle/input vì checkpoint nằm ở dataset "
        "Kaggle khác, không nằm trong cây code.",
        "highlight_all": True,
    },
    {
        "id": "build_arm_model",
        "group": "kernel",
        "file": "kaggle/train_nuscenes/main.py",
        "qualname": "build_arm_model",
        "description": "build_model từ config vendor + load checkpoint strict=False "
        "NHƯNG assert missing/unexpected keys phải rỗng — 'nửa vời' bị chặn bằng số "
        "(AB_FAILED checkpoint_mismatch), khác với load lặng lẽ.",
        "patterns": [r"load_state_dict", r"AB_FAILED checkpoint_mismatch"],
    },
    {
        "id": "train",
        "group": "kernel",
        "file": "kaggle/train_nuscenes/main.py",
        "qualname": "train",
        "description": "Vòng train 2000 iters theo TRAIN_SPEC. Kiểm chứng 'plume vào "
        "được model' ngay trong vòng: arm B assert MỌI token của batch có cache > 0 "
        "điểm (AB_FAILED plume_empty ⇒ dừng, không tin log suông); log AB_STEP "
        "n_points mỗi mốc để đối chiếu với lần push arm A. Loss phi hữu hạn ⇒ "
        "AB_FAILED.",
        "patterns": [r"AB_FAILED plume_empty", r"clip_grad_norm_", r"optimizer\.step"],
    },
    # g. Chấm chuyển domain
    {
        "id": "build_pseudo_box",
        "group": "eval",
        "file": "scripts/build_sspp_pseudo_boxes.py",
        "qualname": "build_pseudo_box",
        "description": "Pseudo box cho 171 scene SSPP không người gán: cụm điểm lớn "
        "nhất quanh tâm dự kiến → box, road_z đo từ điểm mặt đất. Mở khoá eval toàn "
        "bộ 207 scene — công suất gấp ~2,4 lần so với 36 scene human (MDE 0,90 → "
        "0,38 det/frame).",
        "patterns": [r"cluster", r"_box_from_cluster"],
    },
    {
        "id": "run_validate",
        "group": "eval",
        "file": "scripts/build_sspp_pseudo_boxes.py",
        "qualname": "run_validate",
        "description": "Gate tự kiểm trước khi dùng: so pseudo vs human box trên "
        "scene held-out bằng BEV IoU + IoU 3D; p50 dưới ngưỡng (0,90 / 0,85) ⇒ thoát "
        "khác 0 — pseudo không được vào eval nếu không qua gate. Đo thật: BEV IoU "
        "p50 0,929–0,931.",
        "patterns": [r"MIN_BEV_IOU_P50", r"_bev_iou\(", r"_iou_3d\("],
    },
    {
        "id": "fold_for_speed",
        "group": "eval",
        "file": "scripts/build_sspp_folds.py",
        "qualname": "fold_for_speed",
        "description": "Chia 9 tốc độ thành 3 fold leave-speed-out theo ADR-0006 D1: "
        "fold = rank(tốc độ) mod 3 + 1 (fold1 test [50,80,110], fold2 [60,90,120], "
        "fold3 [70,100,130]) — test luôn thấy tốc độ CHƯA train. Mỗi fold: 24 human "
        "+ ~115 pseudo scene train; gộp 3 fold = đủ 36 human scene.",
        "patterns": [r"SPEEDS_KMH\.index", r"rank % 3"],
    },
    {
        "id": "run",
        "group": "eval",
        "file": "scripts/sspp_infer.py",
        "qualname": "run",
        "description": "Chấm checkpoint trên SSPP: --checkpoint nhận file ngoài "
        "(arm_a/arm_b) bên cạnh Model 0; ba arms clean/plume/real — clean là nền, "
        "plume cháy generator, real đọc spray thật label==2. "
        "config_facts/checkpoint_facts chặn lệch kiến trúc trước khi infer; "
        "--dry-run in ước lượng phút trước khi tốn GPU.",
        "patterns": [r"ARMS", r"checkpoint_facts", r"summarize\("],
    },
    {
        "id": "_paired",
        "group": "eval",
        "file": "scripts/sspp_infer.py",
        "qualname": "_paired",
        "description": "So sánh PAIRED: chỉ giữ frame/scene có mặt ở cả hai arm, "
        "delta tính per-scene (fp, recall) rồi gộp; cộng thêm n_real_removed để đo "
        "'điểm thật bị xoá'. Dưới 2 scene ⇒ error, không báo số ảo.",
        "patterns": [r"common = sorted", r"scene_bootstrap\(", r"delta_plume_minus_clean"],
    },
    {
        "id": "scene_bootstrap",
        "group": "eval",
        "file": "proxy_eval/bootstrap.py",
        "qualname": "scene_bootstrap",
        "description": "CI95 bằng percentile bootstrap theo SCENE (2000 lần, seed cố "
        "định): đơn vị lấy mẫu là scene chứ không phải frame — frame trong một "
        "scene tương quan mạnh. Trả mean/lo/hi + n_scenes; báo cáo effect size + "
        "CI, không pass/fail (ADR-0006 D3).",
        "patterns": [r"rng\.integers", r"np\.percentile"],
    },
]

# Edge THỦ CÔNG — dòng chính trái → phải, mỗi cạnh gắn nhãn nghĩa. Nét đứt
# ("flow") = luồng dữ liệu / thứ tự chạy; nét liền ("call") = gọi hàm thật.
EDGES = [
    # input → chuẩn hoá / cache / eval
    ("_InfoDataset", "scene_token_for", "flow"),
    ("_InfoDataset", "build_cache", "flow"),
    # chuẩn hoá → lắp context
    ("scene_token_for", "build_nuscenes_context", "flow"),
    ("nuscenes_boxes_to_plume", "build_nuscenes_context", "flow"),
    ("sample_augmented_speed_kmh", "build_nuscenes_context", "flow"),
    ("select_lead_box", "build_nuscenes_context", "flow"),
    # context → cache (thứ tự chạy trong một vòng lặp)
    ("build_nuscenes_context", "build_cache", "flow"),
    ("build_cache", "inject_plume_stateful", "flow"),
    ("inject_plume_stateful", "raycast_frame", "flow"),
    ("raycast_frame", "write_cache", "flow"),
    # cache → cấu hình A/B → kernel
    ("write_cache", "PlumeCacheTransform", "flow"),
    ("TRAIN_SPEC", "build_cfg", "call"),
    ("build_cfg", "diff_paths", "flow"),
    ("build_cfg", "boot", "flow"),
    ("TRAIN_SPEC", "boot", "flow"),
    ("PlumeCacheTransform", "train", "flow"),
    ("boot", "resolve_checkpoint", "call"),
    ("resolve_checkpoint", "build_arm_model", "flow"),
    ("build_arm_model", "train", "call"),
    # checkpoint → eval
    ("train", "run", "flow"),
    ("sspp_dataset", "build_pseudo_box", "flow"),
    ("build_pseudo_box", "run_validate", "flow"),
    ("fold_for_speed", "run", "flow"),
    ("sspp_dataset", "run", "flow"),
    ("run", "_paired", "flow"),
    ("_paired", "scene_bootstrap", "call"),
]


def build_edges(nodes: dict[str, dict]) -> list[dict]:
    """Edge thủ công, sắp theo cột nguồn → cột đích."""
    ordered = sorted(
        EDGES,
        key=lambda item: (
            GROUP_INDEX[nodes[item[0]]["group"]],
            GROUP_INDEX[nodes[item[1]]["group"]],
            item[0],
            item[1],
        ),
    )
    return [{"source": s, "target": t, "kind": kind} for s, t, kind in ordered]


def main() -> None:
    # Công thức: graph này không có — trỏ sang nguồn markdown sạch (không có cặp
    # ngoặc vuông) để read_formulas trả list rỗng thay vì SystemExit đếm lệch.
    SOURCE_MD.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_MD.write_text(
        "# Nguồn nội dung graph train\n\n"
        "Plan .hermes/plans/2026-11-26_164632-nuscenes-train-plume-ab.md, "
        "tickets 06-12 trong .scratch/nuscenes-train/issues/, code nhánh "
        "nuscenes-train. Graph này không có công thức.\n",
        encoding="utf-8",
    )

    base.MARKDOWN = SOURCE_MD
    base.FORMULA_TARGETS = []
    base.GROUPS = GROUPS
    base.GROUP_INDEX = GROUP_INDEX
    base.GROUP_BY_ID = GROUP_BY_ID
    base.NODE_SPECS = NODE_SPECS
    # build_payload gọi build_edges theo tên module-global — trỏ sang bản của
    # dây train (edge thủ công, không có edge cứng của graph spray).
    base.build_edges = build_edges
    base.JSON_OUT = JSON_OUT
    base.HTML_OUT = HTML_OUT
    # Vá chữ hardcode của graph spray trong template:
    base.PAGE = base.PAGE.replace(
        "Pipeline spray · graph", "Pipeline train nuScenes · graph"
    ).replace(
        "<span>Nhóm dữ liệu gọi từ evaluator; <code>PlumeTransform</code> không tự "
        "đọc file — thiếu <code>plume_context</code> thì raise.</span>",
        "<span>Cột 1–4: chuẩn bị dữ liệu + sinh cache offline; cột 5–6: kernel train "
        "một arm/push; cột 7: chấm trên SSPP thật.</span>",
    )

    payload = base.build_payload()
    payload["title"] = "Pipeline train nuScenes — graph tương tác"
    payload["generated_from"] = (
        "plan .hermes/plans/2026-11-26_164632-nuscenes-train-plume-ab.md, "
        "nhánh nuscenes-train"
    )

    base.verify_sources(payload)
    JSON_OUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    HTML_OUT.write_text(base.build_html(payload), encoding="utf-8")

    page = HTML_OUT.read_text(encoding="utf-8")
    offline = page.replace("http://www.w3.org/2000/svg", "")
    if "http://" in offline or "https://" in offline:
        raise SystemExit("HTML must not reference the network")
    if re.search(r"<(?:script|link|img)[^>]+(?:src|href)=", page):
        raise SystemExit("HTML must not load external assets")
    print(f"Wrote {JSON_OUT.relative_to(ROOT)} ({JSON_OUT.stat().st_size} bytes)")
    print(f"Wrote {HTML_OUT.relative_to(ROOT)} ({HTML_OUT.stat().st_size} bytes)")
    print(f"nodes={len(payload['nodes'])} edges={len(payload['edges'])}")
    counts: dict[str, int] = {}
    for node in payload["nodes"]:
        counts[node["group"]] = counts.get(node["group"], 0) + 1
    print("groups: " + ", ".join(f"{g['id']}={counts.get(g['id'], 0)}" for g in GROUPS))


if __name__ == "__main__":
    main()

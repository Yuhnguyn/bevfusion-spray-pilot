from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from spray.plume_context import sample_wfh_mm
from spray.wet_ground import WetGroundConfig, apply_wet_ground

# Cụm/frame: 70–110 đo trên RoadSpray `*_static` ([ĐO], ADR-0006 D2); 50/60 lấy
# paper Fig. 4; 120/130 mô hình. DBSCAN 0,7° / minPts 3, lát Δ = 1,0 m.
#
# Đơn vị = số cụm **nhìn thấy** trong một frame; `rate` = bảng / K (xem
# cluster_rate_for_speed). ADR-0009: 70–110 đo trên frame `itr_after_water = 1`
# tại dải 26–30 m; 50/60 lấy từ paper Fig. 4 (rate sinh mỗi scan); 120/130 là
# [MÔ HÌNH]. Lý do tách low-speed: xem ADR-0009 §"Sửa low-speed".
#
# Dải bất định **±30–40 %** do định nghĩa vùng (Δ từ 1,0 → 6,0 m), không phải do mẫu —
# cổng B phải đọc cùng dải này.
#
# Golf: chưa có phép đo static Δ=1,0 tương ứng; các giá trị dưới đây là Δ=2,5 cũ, nên
# **không cùng chuẩn** với Crafter. Lý do + toàn bộ lịch sử đổi nguồn: `docs/adr/decision-log.md`
# (ADR-0006 D2).
_CLUSTER_VISIBLE_BY_SPEED: dict[str, tuple[tuple[float, float], ...]] = {
    "crafter": (
        # Đích cụm/frame, lát Δ=1,0 m [ĐO] — ADR-0009: chỉ frame itr_after_water = 1
        # (khớp wfh neo 1,0 mm), 81 bag Crafter_static, dải 26–30 m (paper đo ở 25 m).
        # 70–110 là [ĐO] từ dải 26–30 m; 50/60 lấy từ paper Fig. 4 — rate sinh
        # mỗi scan (0 / 3,0) — vì fit hộp 20 m phồng ở low speed (ADR-0009).
        # Mô hình bão hoà cho 70–130: N0=11,13 · N∞=47,98 · τ=15,17 km/h.
        (50.0, 0.0),      # [PAPER] Fig. 4: rate 0
        (60.0, 12.90),    # [PAPER] Fig. 4: rate 3,0 × K_box 4,296
        (70.0, 38.12),
        (80.0, 42.88),
        (90.0, 45.34),
        (100.0, 46.62),
        (110.0, 47.27),
        (120.0, 47.61),  # [MÔ HÌNH]
        (130.0, 47.79),  # [MÔ HÌNH]
    ),
    "golf": (
        (50.0, 4.73),
        (60.0, 8.79),
        (70.0, 13.19),
        (80.0, 17.80),
        (90.0, 20.88),
        (100.0, 22.56),
        (110.0, 21.95),
        (120.0, 25.75),
        (130.0, 25.18),
    ),
}

# [CHỌN] Mức ẩm chuẩn 1 mm — neo để tách `alive = rate × K` thành hai thừa số.
# `rate` tính tại mức này nên không phụ thuộc `wfh` của frame; `wfh` chỉ tác động
# qua `T`. Vì sao phải neo + bất nhất với bảng: `docs/adr/decision-log.md` (29e-c).
WFH_REF_MM = 1.0

# [CHỌN] Hộp đo calibration — stock trong bảng `_CLUSTER_VISIBLE_BY_SPEED` đếm
# trong hộp 20 m sau đuôi xe (ADR-0006 D2). `K_box` phải dùng CÙNG hộp này:
# quy tắc "tử số và mẫu số cùng một hộp" (ADR-0008).
CALIBRATION_BOX_LENGTH_M = 20.0

# Vùng **SINH** cụm: slab ngay sau đuôi xe, dài = |v|·Δt (1,4 m @50 · 2,8 @100 ·
# 3,6 @130), rộng 3,4 m, cao 1,5 m tính từ mặt đường. Paper chỉ nói phân bố đều
# "in the region behind every moving object", không cho kích thước ⇒ lấy từ
# `define_spray_volumes()` của code tác giả + hộp đo calibration static.
SPAWN_BOX_WIDTH_M = 3.4
SPAWN_BOX_HEIGHT_M = 1.5
_REFERENCE_WATER_FILM_M = WFH_REF_MM / 1000.0

# [CODE] profile VLP-32 `update_cycle_time` = 0,1 s — chu kỳ sinh cụm, cũng là `Δt`
# trong `K = 1/(1−exp(−Δt/T))`.
_UPDATE_CYCLE_TIME_S = 0.1


@dataclass(frozen=True)
class PlumeConfig:
    """Tham số sinh plume.

    Xem docs/history/plume-model-provenance.md

    Hai nhóm giá trị, phân biệt rõ nguồn (xem docs/measurements/semantic-spray-stats.md,
    docs/adr/0003):

    - Cơ chế port từ code tham chiếu của Linnhoff et al. 2022
      (openMSL/sl-1-2, MPL-2.0): kích hoạt trên 40 km/h, lifetime
      `T = 0,02·wfh_mm·(v_kmh − 50) + 0,2`. Số cụm lấy từ bảng đo
      `_CLUSTER_VISIBLE_BY_SPEED`, không từ công thức.
    - Lựa chọn của repo, không có nguồn ngoài: `water_film_height_m` mặc định
      1 mm (dataset không khai báo độ ướt), bù hình học, biên an toàn.
    """

    point_cloud_range: tuple[float, float, float, float, float, float] = (
        -54.0,
        -54.0,
        -5.0,
        54.0,
        54.0,
        3.0,
    )
    # [CODE] DetectionEnvironmentalEffects.cpp:502,:554 — spray chỉ kích hoạt khi
    # object_velocity > 40/3.6 m/s VÀ water_film_height > 0. Đây là ngưỡng KÍCH HOẠT,
    # không phải offset của công thức số cụm (offset là 50 km/h, xem dưới).
    min_speed_kmh: float = 40.0
    # [CHỌN] OSI không cho default, dataset không khai báo độ ướt. Giả định 1 mm
    # (mặt đường ướt đều) — phải ghi rõ ở mọi báo cáo dùng generator.
    water_film_height_m: float = 0.001
    # Mức ẩm truyền xuống `inject_plume_stateful` khi đi qua ``PlumeTransform``:
    # transform chỉ chuyển tiếp ``PlumeConfig``, không có kênh tham số riêng.
    #   ``water_film_mm`` khác None ⇒ cố định số đó, không lấy mẫu;
    #   ``sample_water_film = False`` ⇒ giữ ``wfh_mm`` của caller.
    sample_water_film: bool = True
    water_film_mm: float | None = None
    # [CODE] profile num_clusters_velocity_offset_kmh = 50.0. Bảng đo `cal` bắt đầu
    # ở mốc 50 km/h; dưới mốc đó không có số đo nên giữ 0 cụm, KHÔNG thêm sàn.
    cluster_count_velocity_offset_kmh: float = 50.0
    # [CODE] dee.cpp:530 — time_constant = wfh*0.02*(v_kmh - 50) + 0.2 (giây).
    lifetime_water_film_coeff: float = 0.02
    lifetime_base_s: float = 0.2
    # Trần **SỐ HỌC** 12·T, không phải mô hình: paper Eq. 1 cho cụm tan theo xác
    # suất P(age) = exp(−age/T); exp(−12) = 6e−6 nên trần này chỉ cắt phần đuôi
    # không còn ý nghĩa (< 1 cụm trên 10⁵).
    lifetime_max_age_factor: float = 12.0
    # ClassVar: ba hằng số dưới đây KHÔNG phải field của dataclass nên không đi
    # qua `PlumeConfig(...)` hay `asdict()`. Chúng giữ lại vì
    # `scripts/diag_verify_conventions.py` và 2 test đọc qua
    # `PlumeConfig.<name>`. Đường production đọc `SPAWN_BOX_*` ở đầu module.
    water_film_height_mm: ClassVar[float] = 1.0
    tail_block_width_m: ClassVar[float] = 3.4
    tail_block_height_frac: ClassVar[tuple[float, float]] = (0.05, 0.92)


@dataclass
class PlumeStats:
    eligible_boxes: int = 0
    skipped_no_velocity: int = 0
    skipped_low_speed: int = 0
    clusters_spawned: int = 0
    # Giữ field cho tương thích; luôn 0 — suy giảm nằm trong hệ số `K`.
    clusters_dropped_lifetime: int = 0
    clusters: int = 0
    wet_points_in: int = 0
    wet_mean_ratio: float = 0.0
    # Ray-casting counters, filled by ``PlumeTransform`` from ``RaycastStats``.
    det: int = 0
    beams_hit: int = 0
    att_m_total: float = 0.0
    att_real_points: int = 0


@dataclass
class PlumeResult:
    points_clean: np.ndarray
    stats: PlumeStats


def _visible_table(vehicle_class: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        rows = _CLUSTER_VISIBLE_BY_SPEED[vehicle_class.lower()]
    except KeyError as exc:
        known = ", ".join(sorted(_CLUSTER_VISIBLE_BY_SPEED))
        raise ValueError(
            f"unknown vehicle class {vehicle_class!r}; expected one of {known}"
        ) from exc
    speeds = np.asarray([row[0] for row in rows], dtype=np.float64)
    visible = np.asarray([row[1] for row in rows], dtype=np.float64)
    return speeds, visible


def cluster_visible_target_for_speed(
    speed_kmh: float, vehicle_class: str = "crafter"
) -> float:
    """Cụm/frame **nhìn thấy** trong hộp 20 m, nội suy tuyến tính theo tốc độ.

    Bảng ``_CLUSTER_VISIBLE_BY_SPEED`` (ADR-0009): 70–110 là ``[ĐO]`` tại dải
    26–30 m; 50/60 lấy từ paper Fig. 4 (rate sinh mỗi scan); 120/130 là
    ``[MÔ HÌNH]`` từ fit bão hoà. Chỉ nội suy giữa các mốc 10 km/h, không fit
    lại tại đây. Dưới mốc 50 km/h không có số đo ⇒ 0; trên 130 km/h giữ giá trị
    mốc cuối.
    """
    speeds, visible = _visible_table(vehicle_class)
    if speed_kmh < speeds[0]:
        return 0.0
    return float(np.interp(float(speed_kmh), speeds, visible))


def cluster_rate_for_speed(
    speed_kmh: float,
    config: PlumeConfig | None = None,
    vehicle_class: str = "crafter",
) -> float:
    """Số cụm **sinh mỗi chu kỳ** ``Δt = 0,1 s`` để khớp số cụm/frame đo được.

    ``rate(v) = visible_ref(v) / K_box(v)`` với ``K_box`` = số lần quét mà
    **hộp 20 m** giữ được cụm (ADR-0008): tử số là tồn kho hộp 20 m nên mẫu số
    phải cùng hộp — chia ``K_full`` (full trail ``v·T``) là lệch thước, thiếu
    0,50× @100 và 0,29× @130 km/h.

    ``K_box`` **không** chứa ``wfh``; độ ẩm chỉ tác động qua ``T`` khi caller
    tính số cụm hiển thị. ``T_ref`` lấy tại ``WFH_REF_MM`` (1 mm) để ``rate``
    không đổi khi caller đổi ``wfh`` — lý do phải neo: xem
    `docs/adr/decision-log.md` (29e-c).
    """
    cfg = config or PlumeConfig()
    visible_ref = cluster_visible_target_for_speed(speed_kmh, vehicle_class)
    if visible_ref <= 0.0:
        return 0.0
    reference = replace(cfg, water_film_height_m=_REFERENCE_WATER_FILM_M)
    k_ref = box_steady_state_factor(speed_kmh, reference)
    return visible_ref / k_ref


def visible_cluster_count_for_speed(
    speed_kmh: float,
    config: PlumeConfig | None = None,
    vehicle_class: str = "crafter",
) -> int:
    """Số cụm **nhìn thấy trong hộp 20 m một frame** = ``round(rate × K_box)``.

    Hệ số nhân :func:`box_steady_state_factor` = số lần quét hộp 20 m giữ được
    cụm (ADR-0008) — cùng hộp với bảng ``_CLUSTER_VISIBLE_BY_SPEED`` nên kết
    quả luôn trả lại đúng bảng. Tổng cụm sống toàn trail (lớn hơn ở ≥100 km/h)
    là ``rate × steady_state_alive_factor`` — đại lượng khác, đừng dùng để so
    bảng.
    """
    cfg = config or PlumeConfig()
    if speed_kmh <= cfg.min_speed_kmh or cfg.water_film_height_m <= 0.0:
        return 0
    rate = cluster_rate_for_speed(speed_kmh, cfg, vehicle_class)
    if rate <= 0.0:
        return 0
    visible = rate * box_steady_state_factor(speed_kmh, cfg)
    return int(np.floor(visible + 0.5))


def cluster_count_for_speed(
    speed_kmh: float,
    config: PlumeConfig | None = None,
    vehicle_class: str = "crafter",
) -> int:
    """Số cụm nhìn thấy trong một frame cho một box, đọc từ bảng cụm/frame.

    Giữ tên cũ cho caller hiện có. Mặc định lớp ``Crafter`` (lớp duy nhất paper
    định lượng); ``Golf`` có bảng riêng và phải chọn tường minh.
    """
    return visible_cluster_count_for_speed(speed_kmh, config, vehicle_class)


def lifetime_time_constant(
    speed_kmh: float, config: PlumeConfig | None = None
) -> float:
    """[CODE] dee.cpp:530 — hằng số thời gian ``T`` (giây) của cụm.

    ``T = 0,02·wfh_mm·(v − 50) + 0,2``. ``water_film_height_m`` is stored in
    metres (``0.001`` = 1 mm); the reference formula is in millimetres, so the
    field is converted here. (Dùng như milimét sẽ làm ``T`` sập về 0,2 s.)
    were millimetres, which made ``T`` collapse to ``0.2 s`` at every speed.
    """
    cfg = config or PlumeConfig()
    wfh_mm = 1000.0 * cfg.water_film_height_m
    return (
        cfg.lifetime_water_film_coeff
        * wfh_mm
        * (speed_kmh - cfg.cluster_count_velocity_offset_kmh)
        + cfg.lifetime_base_s
    )


def steady_state_factor(
    time_constant: float,
    *,
    dt: float = _UPDATE_CYCLE_TIME_S,
) -> float:
    """``K = Σ_{k≥0} exp(−k·Δt/T) = 1 / (1 − exp(−Δt/T))`` [PAPER] Eq. 1.

    Cụm tan theo **xác suất** ``P = exp(−Δt/T)`` mỗi bước, nên hệ số tích luỹ là
    tổng cấp số nhân **vô hạn**; ``max_age_factor`` không xuất hiện trong công
    thức (trần số học ``12·T`` chỉ chặn đuôi, ảnh hưởng < 1e−5).
    """
    if time_constant <= 0.0:
        return 0.0
    return float(1.0 / (1.0 - np.exp(-dt / time_constant)))


def steady_state_cluster_factor(
    speed_kmh: float, config: PlumeConfig | None = None
) -> float:
    """Hệ số tích luỹ ``K = Σ exp(−k·Δt/T) = 1/(1−exp(−Δt/T))`` [PAPER] Eq. 1.

    ``T = lifetime_time_constant(v)`` `[CODE]`, ``Δt = 0,1 s``. Với ``T = 0,2 s``
    ⇒ ``K ≈ 2,51``. ``alive = arrival × K``.

    Giá trị **bằng** :func:`steady_state_alive_factor`; hai tên giữ lại vì caller
    cũ dùng cả hai.
    """
    cfg = config or PlumeConfig()
    return steady_state_factor(lifetime_time_constant(speed_kmh, cfg))


def steady_state_alive_factor(
    speed_kmh: float, config: PlumeConfig | None = None
) -> float:
    """Số frame kỳ vọng một cụm còn sống = ``K = 1/(1−exp(−Δt/T))``.

    ``prune()`` cho cụm tan với xác suất ``P = exp(−Δt/T)`` mỗi bước [PAPER]
    Eq. 1 ⇒ tuổi kỳ vọng ``T/Δt`` frame, chính là tổng cấp số nhân ``K``.

    Hệ số đổi ``visible`` (số cụm/frame đo được) ↔ ``rate`` (số cụm sinh mỗi chu
    kỳ): ``arrival = visible / K``, ``alive = arrival × K = visible``.
    """
    cfg = config or PlumeConfig()
    return steady_state_factor(lifetime_time_constant(speed_kmh, cfg))


def box_steady_state_factor(
    speed_kmh: float, config: PlumeConfig | None = None
) -> float:
    """Số lần quét mà **hộp calibration 20 m** giữ được cụm (ADR-0008).

    ``K_box = Σ_{k=0}^{n} exp(−k·Δt/T) = (1 − p^{n+1})/(1 − p)`` với
    ``p = exp(−Δt/T)``, ``n = ⌊L_box/d_step⌋``:

    - cụm sinh k scan trước nằm cách đuôi ``k·d_step`` (đứng nguyên trên đường,
      xe lùi ra xa) ⇒ hộp 20 m chỉ chứa cụm trẻ hơn ``20/d_step`` scan;
    - xác suất sống đến tuổi k đã nằm trong ``p^k`` (prune xác suất, QĐ12)
      nên KHÔNG thêm cap ``4T`` — cap đó làm lệch 1,2 % @50 km/h.

    Hai chế độ tự chuyển: @50 km/h trail (2,8 m) < hộp ⇒ ``K_box ≈ K_full``
    (giới hạn tuổi thọ); @≥100 km/h hộp đầy trước ⇒ ``K_box < K_full`` (giới
    hạn quá cảnh). Công thức hình học thuần của paper (``L/d_step``) chỉ đúng
    chế độ sau — @50 km/h sai 5,7×.
    """
    cfg = config or PlumeConfig()
    time_constant = lifetime_time_constant(speed_kmh, cfg)
    if time_constant <= 0.0:
        return steady_state_factor(time_constant)
    speed_mps = abs(float(speed_kmh)) / 3.6
    d_step = speed_mps * _UPDATE_CYCLE_TIME_S
    if d_step <= 0.0:
        return steady_state_factor(time_constant)
    n = int(CALIBRATION_BOX_LENGTH_M / d_step)
    p = float(np.exp(-_UPDATE_CYCLE_TIME_S / time_constant))
    return (1.0 - p ** (n + 1)) / (1.0 - p)


def replace_context_wfh(context, wfh_mm: float):
    """``PlumeContext`` với ``wfh_mm`` khác — frozen nên phải dựng lại."""
    return replace(context, wfh_mm=float(wfh_mm))


def inject_plume_stateful(
    points: np.ndarray,
    boxes: np.ndarray,
    context,
    state,
    *,
    seed: int,
    token: str = "",
    config: PlumeConfig | None = None,
    dt: float = _UPDATE_CYCLE_TIME_S,
    substeps: int = 1,
    wet_ground: WetGroundConfig | None = None,
    vehicle_class: str = "crafter",
    sample_water_film: bool = True,
    water_film_mm: float | None = None,
    warm_start: bool = True,
) -> PlumeResult:
    """Thêm plume có cụm SỐNG qua nhiều frame — đường production.

    Mỗi call: ``advance()`` + ``prune()`` cụm đang sống một lần, rồi sinh cụm
    của frame này trong khối sau mỗi box.

    - Cụm mang vận tốc **hệ mặt đất**, nên ``advance`` nhận
      ``[ego_speed_mps, 0, 0]`` và chỉ phần tích phân vị trí chạy trong hệ ego.
    - Khối sinh: dài ``|v_abs| · dt``, rộng 3,4 m, cao 1,5 m tính từ **mặt
      đường** (không theo chiều cao box). Tâm khối đặt ngay sau mặt đuôi.
    - Không có trần chiều cao và không có ``vz`` ban đầu [PAPER], nên chiều cao
      plume đến **thuần** từ vị trí khối sinh.
    - Cụm tan theo xác suất ``exp(−Δt/T)`` [PAPER] Eq. 1, trần số học ``12·T``.
    - Không có clamp ngang.
    - Mức ẩm: ``water_film_mm`` khác ``None`` ⇒ dùng số đó, không lấy mẫu;
      ngược lại ``sample_water_film`` ⇒ lấy mẫu theo scene [PAPER §V]; tắt ⇒ giữ
      ``wfh_mm`` của caller.
    - ``warm_start=False``: không nhồi trạng thái dừng ở frame đầu scene; state
      bắt đầu RỖNG và chỉ tích luỹ theo quỹ đạo. Dùng khi so với dữ liệu thật mà
      vệt plume phải tự dựng từ đầu bag.
    - ``substeps``: số chu kỳ ``dt`` gộp trong một lần gọi. ``dt`` là độ dài
      **một** chu kỳ; tổng thời gian là ``dt * substeps``. Frame 0,1 s (SSPP)
      dùng ``substeps = 1``; keyframe 0,5 s (nuScenes) dùng ``dt = 0.1,
      substeps = 5``. Không đổi mô hình — chỉ chạy đúng số chu kỳ.

    Box theo quy ước adapter (``spray/sspp_adapter.py:117,141``): ``box[2]`` là
    **đáy** box (không phải tâm), ``box[3]`` dài dọc yaw, ``box[4]`` rộng ngang
    yaw.

    Hàm chỉ sinh/giữ cụm hình cầu; detector đọc cụm qua ``points_clean`` + raycast
    (``spray/raycast.py``), không qua điểm vật chất hoá. Marker ``PLUME_STATE``
    in một dòng mỗi call.
    """
    cfg = config or PlumeConfig()
    # PlumeTransform chỉ chuyển tiếp PlumeConfig nên hai núm này đọc thêm từ cfg.
    if water_film_mm is None:
        water_film_mm = cfg.water_film_mm
    sample_water_film = bool(sample_water_film) and bool(cfg.sample_water_film)
    clean = _as_five_columns(points)
    if wet_ground is not None and wet_ground.enabled:
        _, wet_stats = apply_wet_ground(
            clean,
            road_z_m=context.road_z_m,
            wfh_mm=context.wfh_mm,
            config=wet_ground,
        )
    else:
        wet_stats = None
    box_arr = _as_boxes(boxes)
    rng = _rng(seed, token or context.scene_token)
    stats = PlumeStats()

    # [PAPER §V] mức ẩm: ``water_film_mm`` khác ``None`` ⇒ dùng số đó (đường tái
    # lập số cũ, vd 1.0), không lấy mẫu. Ngược lại ``sample_water_film`` ⇒ lấy mẫu
    # theo SCENE (không theo frame) — xem sample_wfh_mm. Tắt ⇒ giữ ``wfh_mm`` của
    # caller.
    if water_film_mm is not None:
        context = replace_context_wfh(context, float(water_film_mm))
        wfh_marker = f"fixed={float(water_film_mm):g}"
    elif sample_water_film:
        context = replace_context_wfh(context, sample_wfh_mm(
            context.scene_token, context.epoch, seed
        ))
        wfh_marker = f"sampled={context.wfh_mm:g}"
    else:
        wfh_marker = f"caller={context.wfh_mm:g}"

    steps = max(1, int(substeps))
    spawned = 0
    assumed = False
    expired = 0
    for step in range(steps):
        state.advance(
            dt, ego_velocity=np.array([context.ego_speed_mps, 0.0, 0.0])
        )
        expired += state.prune(dt=dt, rng=rng)

        # Mỗi bước đều sinh: ``steps`` bước × ``rate`` credit = ``rate × steps``
        # credit cho một frame, đúng bằng ``rate`` của ``steps`` chu kỳ 0,1 s.
        # ([ĐO] 2026-11-27: 16 call × substeps=5 sinh 157 cụm; 80 call ×
        # substeps=1 sinh 144 — cùng 8 s, chênh do cộng dồn phần lẻ.)
        for index, box in enumerate(box_arr):
            if not np.isfinite(box[:7]).all():
                continue
            if not _in_range(box[:3], cfg.point_cloud_range):
                continue

            # 9 cột theo spray/sspp_adapter.py:117,141: box[2] = ĐÁY box (không phải
            # tâm), box[3] = dài (dọc yaw), box[4] = rộng (ngang yaw), box[5] = cao.
            x, y, z = (float(value) for value in box[:3])
            length, _, _, yaw = (float(value) for value in box[3:7])
            # Khối sinh = slab |v|·Δt ngay sau đuôi xe (SPAWN_BOX_* ở đầu module).
            forward = np.array([np.cos(yaw), np.sin(yaw), 0.0],
                               dtype=np.float64)
            rear = np.array([x, y, z], dtype=np.float64) - forward * (length / 2.0)
            slab_length = abs(float(context.object_speed_mps)) * dt
            center = np.array(
                [
                    rear[0] - forward[0] * slab_length / 2.0,
                    rear[1] - forward[1] * slab_length / 2.0,
                    float(context.road_z_m) + SPAWN_BOX_HEIGHT_M / 2.0,
                ],
                dtype=np.float64,
            )
            extents = np.array(
                [
                    slab_length / 2.0,
                    SPAWN_BOX_WIDTH_M / 2.0,
                    SPAWN_BOX_HEIGHT_M / 2.0,
                ],
                dtype=np.float64,
            )

            if warm_start and state.needs_warm_start(context.scene_token):
                state.warm_start(
                    context,
                    object_id=index,
                    rng=rng,
                    dt=dt,
                    center=center,
                    extents=extents,
                    vehicle_class=vehicle_class,
                    direction=np.array([np.cos(yaw), np.sin(yaw), 0.0]),
                )
            created = state.spawn(
                context,
                object_id=index,
                rng=rng,
                dt=dt,
                center=center,
                extents=extents,
                vehicle_class=vehicle_class,
                direction=np.array([np.cos(yaw), np.sin(yaw), 0.0]),
            )
            if created:
                stats.eligible_boxes += 1
                stats.clusters_spawned += len(created)
                spawned += len(created)
                assumed = assumed or any(
                    cluster.velocity_assumed for cluster in created
                )

    stats.clusters = len(state.select_alive())
    if wet_stats is not None:
        stats.wet_points_in = wet_stats.points_in
        stats.wet_mean_ratio = wet_stats.mean_ratio

    print(
        "PLUME_STATE "
        f"scene={token or context.scene_token} "
        f"frame={context.frame_index} "
        f"substeps={steps} "
        f"spawned={spawned} "
        f"alive={state.counters.alive} "
        f"expired={expired} "
        f"assumed={1 if assumed else 0}"
    )
    print(f"PLUME_WFH {wfh_marker}")

    return PlumeResult(points_clean=clean.copy(), stats=stats)


def _as_five_columns(points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points)
    if arr.ndim != 2 or arr.shape[1] not in (4, 5):
        raise ValueError("points must have shape (N, 4) or (N, 5)")
    if arr.shape[1] == 4:
        arr = np.concatenate(
            [arr, np.zeros((arr.shape[0], 1), dtype=arr.dtype)], axis=1
        )
    return arr.astype(np.float32, copy=True)


def _as_boxes(boxes: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape(0, 9)
    if arr.ndim != 2 or arr.shape[1] < 7:
        raise ValueError("boxes must have shape (M, >=7)")
    return arr


def _rng(seed: int, token: str) -> np.random.Generator:
    digest = hashlib.blake2b(
        f"{token}:{seed}".encode("utf-8"), digest_size=8
    ).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def _in_range(
    point: np.ndarray,
    bounds: tuple[float, float, float, float, float, float],
) -> bool:
    x_min, y_min, z_min, x_max, y_max, z_max = bounds
    return (
        x_min <= point[0] <= x_max
        and y_min <= point[1] <= y_max
        and z_min <= point[2] <= z_max
    )
